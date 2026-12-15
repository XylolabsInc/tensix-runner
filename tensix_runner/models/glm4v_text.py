# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GLM-4.6V-Flash's text decoder with partial M-RoPE and grouped-query attention."""

import math

import torch

from .. import ops, rope
from ..export import ExportError
from ..kv import PagedKV
from .llama_memory import LlamaMemory
from .qwen2 import Qwen2Layer, _tensor
from .qwen3 import TILE, Config, Qwen3, head_logits
from .qwen35 import head_perm, permute_heads

QKV = tuple(f"self_attn.{role}_proj" for role in "qkv")
GATE_UP = "mlp.gate_up_proj"
DOWN = "mlp.down_proj"
NORMS = (
    "input_layernorm",
    "post_self_attn_layernorm",
    "post_attention_layernorm",
    "post_mlp_layernorm",
)
MLP_CHUNK_ROWS = 1024


def _projection_format(export, layer, proj):
    try:
        return export.formats[layer, proj]
    except KeyError as exc:
        raise ExportError(f"layer {layer}: missing format for {proj}") from exc


class Glm4vConfig(Config):
    def __init__(self, tc):
        super().__init__(
            {
                **tc,
                "num_key_value_heads": tc.get("num_key_value_heads") or tc["num_attention_heads"],
            }
        )
        self.qk_norm = False
        self.pad_id = tc.get("pad_token_id") or 0
        if (
            self.head_dim not in (32, 64, 96, 128)
            or not 0 < self.heads <= TILE
            or self.heads * self.head_dim != self.dim
            or self.kv_heads <= 0
            or self.heads % self.kv_heads
            or not self.intermediate
            or self.intermediate % TILE
        ):
            raise NotImplementedError("GLM4V requires tile-aligned grouped-query and SwiGLU widths")
        if tc.get("hidden_act", "silu") != "silu" or tc.get("sliding_window"):
            raise NotImplementedError("GLM4V requires SiLU and full causal attention")

    def _rope_config(self, tc, llama):
        params = {
            **(tc.get("rope_scaling") or {}),
            **(tc.get("rope_parameters") or {}),
        }
        if params.get("rope_type", params.get("type", "default")) != "default":
            raise NotImplementedError("GLM4V requires default RoPE frequencies")
        theta = params.get("rope_theta", tc.get("rope_theta", 1e4))
        if type(theta) not in (int, float) or not 0 < theta < math.inf:
            raise ExportError("GLM4V rope_theta must be positive and finite")
        partial = params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0))
        if type(partial) not in (int, float) or not 0 < partial <= 1:
            raise ExportError("GLM4V partial_rotary_factor must be in (0, 1]")
        self.rotary_dim = int(self.head_dim * partial)
        sections = params.get("mrope_section", [8, 12, 12])
        if (
            not isinstance(sections, (list, tuple))
            or len(sections) != 3
            or any(type(n) is not int or n <= 0 for n in sections)
            or sum(sections) * 2 != self.rotary_dim
        ):
            raise ExportError("GLM4V mrope_section must account for every rotated channel pair")

        return theta, None


def adjacent_pair_rotation():
    """A tile that maps (..., even, odd, ...) to (..., -odd, even, ...)."""
    rotation = torch.zeros(TILE, TILE, dtype=torch.bfloat16)
    even = torch.arange(0, TILE, 2)
    rotation[even + 1, even] = -1
    rotation[even, even + 1] = 1
    return rotation.reshape(1, 1, TILE, TILE)


def legacy_qk(export, layer, proj):
    """The published BFP4 Q/K weights declare blocks in a different channel order."""
    record = export.glm4v_projections.get((layer, proj), {})
    return proj in QKV[:2] and str(record.get("block_rows", "")).startswith("device order")


def legacy_qk_order(cfg):
    """Deinterleave GLM's pairs, then move whole tiles for full-width rotate_half."""
    d, r = cfg.head_dim, cfg.rotary_dim
    if d % (2 * TILE) or r % (2 * TILE):
        raise ExportError("GLM4V device-order Q/K blocks need tile-aligned RoPE halves")
    split_halves = [*range(0, r, 2), *range(1, r, 2), *range(r, d)]
    return [split_halves[i] for i in head_perm(d, r)]


def rotary_angles(device, cfg, max_seq, order):
    """Make FP32 phases on device. All three M-RoPE axes share the text position IDs."""
    import ttnn

    def tiled(vector, shape):
        return ttnn.to_layout(ttnn.reshape(vector, shape), ttnn.TILE_LAYOUT)

    if order is None:
        channels = ttnn.arange(0, cfg.head_dim, 1, dtype=ttnn.float32, device=device)
    else:
        channels = ttnn.from_torch(torch.tensor(order, dtype=torch.float32), device=device)
    channels = tiled(channels, (1, 1, 1, cfg.head_dim))
    pairs = ttnn.floor(ttnn.multiply(channels, 0.5))
    power = ttnn.multiply(pairs, 2 / cfg.rotary_dim)
    periods = ttnn.pow(float(cfg.theta), power)
    freq = ttnn.where(ttnn.lt(channels, cfg.rotary_dim), ttnn.reciprocal(periods), 0.0)
    positions = ttnn.arange(0, max_seq, 1, dtype=ttnn.float32, device=device)
    positions = tiled(positions, (1, 1, max_seq, 1))
    return ttnn.multiply(positions, freq)


class Glm4vRope(rope.HfRope):
    def __init__(self, device, cfg, max_seq, order=None):
        import ttnn

        self.device, self.head_dim, self.max_seq = device, cfg.head_dim, max_seq
        angles = rotary_angles(device, cfg, max_seq, order)
        self.cos_tile = ttnn.typecast(ttnn.cos(angles), ttnn.bfloat16)
        self.sin_tile = ttnn.typecast(ttnn.sin(angles), ttnn.bfloat16)
        ttnn.deallocate(angles)

        def rows(table):
            return ttnn.reshape(
                ttnn.to_layout(table, ttnn.ROW_MAJOR_LAYOUT), (max_seq, cfg.head_dim)
            )

        self.cos_rows, self.sin_rows = rows(self.cos_tile), rows(self.sin_tile)
        self.transform = None
        if order is not None:
            return
        self.transform = ttnn.from_torch(
            adjacent_pair_rotation(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        mc = ttnn.create_sharded_memory_config(
            shape=(TILE, TILE),
            core_grid=ops.user_grid(device, 1),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.decode_transform = ttnn.interleaved_to_sharded(self.transform, mc)
        self.compute = ops.compute_config("hifi4", matmul=True, device=device)

    def rotate(self, x, cos, sin, decode):
        import ttnn

        if self.transform is None:
            out = ttnn.experimental.rotary_embedding_hf(x, cos, sin, is_decode_mode=decode)
        else:
            out = ttnn.experimental.rotary_embedding_llama(
                x,
                cos,
                sin,
                self.decode_transform if decode else self.transform,
                is_decode_mode=decode,
                compute_kernel_config=self.compute,
            )
        ttnn.deallocate(x)
        return out


def norm_weight(device, weight):
    import ttnn

    return ttnn.as_tensor(
        weight.to(torch.bfloat16).reshape(1, 1, 1, -1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def rms_norm(x, weight, eps):
    """Apply gamma after rounding the normalized row to BF16, as GLM4V does."""
    import ttnn

    normalized = ops.rms_norm(x, None, eps)
    out = ttnn.multiply(normalized, weight)
    ttnn.deallocate(normalized)
    return out


class Glm4vMemory(LlamaMemory):
    """Per-bank DRAM for the selected GLM4V layers, context and prompt workspace."""

    @classmethod
    def for_load(cls, device, export, cfg, max_seq, ids, head):
        import ttnn

        view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        memory = cls(cfg, max_seq, len(ids), head, view.num_banks, ttnn.get_dram_alignment())
        memory.check_load(device, export, ids)
        return memory

    def weight_buffers(self, export, ids):
        c = self.cfg
        qkv = c.dim + 2 * c.kv_heads * c.head_dim
        norm = self._tile(TILE, c.dim)
        for i in ids:
            formats = {_projection_format(export, i, proj) for proj in QKV}
            if len(formats) != 1:
                raise ExportError(f"layer {i}: GLM4V Q, K and V must share a format")
            yield self._tile(c.dim, qkv, formats.pop())
            yield self._tile(c.dim, c.dim, _projection_format(export, i, "self_attn.o_proj"))
            yield self._tile(c.dim, 2 * c.intermediate, _projection_format(export, i, GATE_UP))
            yield self._tile(c.intermediate, c.dim, _projection_format(export, i, DOWN))
            yield self._tile(TILE, qkv)
            yield from (norm,) * len(NORMS)
        if self.head:
            yield self._pages(c.vocab, 2 * c.dim)
            yield self._tile(c.dim, c.vocab, export.head_format)
            yield norm

    def _step_buffers(self, rows, layers, head):
        c = self.cfg
        hidden = self._tile(rows, c.dim)
        if layers:
            query = self._tile(rows * c.heads, c.head_dim)
            key = self._tile(rows * c.kv_heads, c.head_dim)
            qkv = self._tile(rows, (c.heads + 2 * c.kv_heads) * c.head_dim)
            rotary = (self._tile(rows, c.head_dim),) * 2
            chunk = min(rows, MLP_CHUNK_ROWS)
            small = self._tile(chunk, c.dim)
            gate = self._tile(chunk, c.intermediate)
            yield (hidden, hidden, qkv, *rotary)
            yield (hidden, query, key, key, qkv, *rotary)
            yield (hidden, query, query, key, key, *rotary)
            yield (hidden, hidden, hidden, *rotary)
            yield (
                hidden,
                hidden,
                small,
                self._tile(chunk, 2 * c.intermediate),
                gate,
                gate,
                *rotary,
            )
        if head:
            logits = self._tile(TILE, c.vocab)
            yield (hidden, self._tile(TILE, c.dim), logits, self._pages(TILE, 2 * c.vocab))
        yield (hidden, self._pages(1, 4 * rows))


class Glm4vLayer(Qwen2Layer):
    """Biased QKV, fused SwiGLU and RMSNorm on both sides of each residual branch."""

    def __init__(self, model, i):
        self.model, self.i = model, i
        ex, dev, c = model.export, model.device, model.cfg
        prefix = f"{ex.prefix}layers.{i}."

        def fmt(proj):
            return _projection_format(ex, i, proj)

        self.wqkv = self._load_qkv(prefix, fmt)
        self.o_fmt, self.gate_up_fmt, self.down_fmt = map(fmt, ("self_attn.o_proj", GATE_UP, DOWN))
        self.wo = self._pack(prefix, "self_attn.o_proj", (c.dim, c.dim), self.o_fmt)
        self.w_gate_up = self._pack(prefix, GATE_UP, (2 * c.intermediate, c.dim), self.gate_up_fmt)
        self.w_down = self._pack(prefix, DOWN, (c.dim, c.intermediate), self.down_fmt)
        self.attn_norm, self.attn_out_norm, self.mlp_norm, self.mlp_out_norm = (
            norm_weight(dev, _tensor(ex, f"{prefix}{name}.weight", (c.dim,))) for name in NORMS
        )
        self.kv = PagedKV(dev, c.kv_heads, c.head_dim, model.max_seq)

    def _pack(self, prefix, proj, shape, fmt):
        model = self.model
        return ops.matrix(
            model.device, _tensor(model.export, f"{prefix}{proj}.weight", shape), fmt, kernel=False
        )

    def _load_qkv(self, prefix, fmt):
        import ttnn

        ex, dev, c = self.model.export, self.model.device, self.model.cfg
        kv = c.kv_heads * c.head_dim
        widths = (c.dim, kv, kv)
        weights = [
            _tensor(ex, f"{prefix}{proj}.weight", (width, c.dim))
            for proj, width in zip(QKV, widths, strict=True)
        ]
        biases = [
            _tensor(ex, f"{prefix}{proj}.bias", (width,), torch.bfloat16)
            for proj, width in zip(QKV, widths, strict=True)
        ]
        if self.model.qk_order is not None:
            order = self.model.qk_order
            for i in range(2):
                weights[i] = permute_heads(weights[i], c.head_dim, order)
                biases[i] = permute_heads(biases[i], c.head_dim, order).flatten()
        self.bqkv = ttnn.from_torch(
            torch.cat(biases).reshape(1, 1, 1, -1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
        )
        return ops.matrix(dev, torch.cat(weights), fmt(QKV[0]), kernel=False)

    def _rotate(self, x, cos, sin, decode):
        return self.model.rope.rotate(x, cos, sin, decode)

    def _input_norm(self, x):
        return rms_norm(x, self.attn_norm, self.model.cfg.eps)

    def _rest(self, x, o, *, next_norm=None):
        import ttnn

        c = self.model.cfg
        n = x.shape[-2]
        a = ops.rows(ops.linear(o, self.wo, ops.fidelity_for(self.o_fmt)), n)
        ttnn.deallocate(o)
        a_norm = rms_norm(a, self.attn_out_norm, c.eps)
        ttnn.deallocate(a)
        mixed = ttnn.add(x, a_norm)
        ttnn.deallocate(a_norm)
        ttnn.deallocate(x)
        if n <= MLP_CHUNK_ROWS:
            out = self._mlp_rows(mixed)
            ttnn.deallocate(mixed)
            return out
        chunks = []
        for start in range(0, n, MLP_CHUNK_ROWS):
            stop = min(start + MLP_CHUNK_ROWS, n)
            residual = mixed[:, :, start:stop, :]
            chunks.append(self._mlp_rows(residual))
            ttnn.deallocate(residual)
        ttnn.deallocate(mixed)
        out = ttnn.concat(chunks, dim=2)
        for chunk in chunks:
            ttnn.deallocate(chunk)
        return out

    def _mlp_rows(self, mixed):
        import ttnn

        c = self.model.cfg
        h = rms_norm(mixed, self.mlp_norm, c.eps)
        both = ops.linear(h, self.w_gate_up, ops.fidelity_for(self.gate_up_fmt))
        ttnn.deallocate(h)
        gate = both[..., : c.intermediate]
        up = both[..., c.intermediate :]
        ttnn.deallocate(both)
        gated = ttnn.multiply(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
        ttnn.deallocate(gate)
        ttnn.deallocate(up)
        m = ops.rows(
            ops.linear(gated, self.w_down, ops.fidelity_for(self.down_fmt)), mixed.shape[-2]
        )
        ttnn.deallocate(gated)
        m_norm = rms_norm(m, self.mlp_out_norm, c.eps)
        ttnn.deallocate(m)
        out = ttnn.add(mixed, m_norm)
        ttnn.deallocate(m_norm)
        return out


def _top_scores(logits):
    """Find the largest 32 scores without asking a single top-k to span the vocabulary."""
    import ttnn

    block = 2048
    vocab = logits.shape[-1]
    count = -(-vocab // block)
    width = count * block if count > 1 else max(2 * TILE, vocab)
    rows = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
    if width != vocab:
        rows = ttnn.pad(rows, [(0, 0)] * 3 + [(0, width - vocab)], -math.inf)
    rows = ttnn.to_layout(ttnn.reshape(rows, (1, 1, count, width // count)), ttnn.TILE_LAYOUT)
    values, _ = ttnn.topk(rows, k=TILE, dim=-1)
    if count > 1:
        values = ttnn.reshape(
            ttnn.to_layout(values, ttnn.ROW_MAJOR_LAYOUT), (1, 1, 1, count * TILE)
        )
        values, _ = ttnn.topk(ttnn.to_layout(values, ttnn.TILE_LAYOUT), k=TILE, dim=-1)
    return ttnn.typecast(values, ttnn.float32)


def _reduce_columns(operation, tensor):
    return operation(
        tensor, dim=-1, keepdim=True, compute_kernel_config=ops.compute_config("hifi4")
    )


def sampling_probabilities(logits, sampling):
    """Apply GLM4V top-k and nucleus filtering in FP32, retaining cutoff ties."""
    import ttnn

    dev, vocab = logits.device(), logits.shape[-1]
    best = _top_scores(logits)
    rank = ttnn.from_torch(
        torch.tensor([[[[min(sampling.top_k, vocab) - 1]]]], dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
    )
    cutoff = ttnn.gather(best, -1, rank)
    peak = best[..., :1]
    scores = ttnn.typecast(logits, ttnn.float32)
    inverse = min(1.0 / sampling.temperature, torch.finfo(torch.float32).max)

    def weights(values):
        shifted = ttnn.multiply(ttnn.subtract(values, peak), inverse)
        return ttnn.exp(shifted, fast_and_approximate_mode=False)

    eligible = ttnn.ge(scores, cutoff)
    mass = ttnn.where(eligible, weights(scores), 0.0)
    total = _reduce_columns(ttnn.sum, mass)
    probs = ttnn.div(mass, total, fast_and_approximate_mode=False)
    if sampling.top_p == 1:
        return probs

    # Every score strictly above the top-k cutoff is in the shortlist. Account for
    # the entire cutoff tie before scanning the shortlist in ascending score order.
    limit = 1.0 - sampling.top_p
    ascending, _ = ttnn.sort(best, dim=-1)
    strict = ttnn.gt(ascending, cutoff)
    short_probs = ttnn.div(weights(ascending), total, fast_and_approximate_mode=False)
    cutoff_mass = _reduce_columns(ttnn.sum, ttnn.where(ttnn.eq(scores, cutoff), probs, 0.0))
    cumulative = ttnn.add(cutoff_mass, ttnn.cumsum(ttnn.where(strict, short_probs, 0.0), dim=-1))
    kept = ttnn.logical_and(strict, ttnn.gt(cumulative, limit))
    pivot = _reduce_columns(ttnn.min, ttnn.where(kept, ascending, math.inf))
    pivot = ttnn.where(ttnn.gt(cutoff_mass, limit), cutoff, pivot)

    # For equal scores, scan token IDs in ascending order. The last maximum is
    # always retained, including when 1 - top_p rounds to 1 in FP32.
    below = _reduce_columns(ttnn.sum, ttnn.where(ttnn.lt(scores, pivot), probs, 0.0))
    tied = ttnn.eq(scores, pivot)
    tie_count = ttnn.cumsum(tied, dim=-1)
    through_tie = ttnn.add(below, ttnn.multiply(tie_count, probs))
    keep = ttnn.logical_or(
        ttnn.gt(scores, pivot), ttnn.logical_and(tied, ttnn.gt(through_tie, limit))
    )
    ids = ttnn.arange(0, vocab, 1, dtype=ttnn.float32, device=dev)
    ids = ttnn.to_layout(ttnn.reshape(ids, (1, 1, 1, vocab)), ttnn.TILE_LAYOUT)
    last_max = _reduce_columns(ttnn.max, ttnn.where(ttnn.eq(scores, peak), ids, -1.0))
    return ttnn.where(ttnn.logical_or(keep, ttnn.eq(ids, last_max)), probs, 0.0)


def sample_id(probs, uniform):
    """Draw from an unnormalized FP32 distribution and return the device token ID."""
    import ttnn

    cdf = ttnn.cumsum(probs, dim=-1)
    threshold = ttnn.multiply(cdf[..., -1:], uniform)
    above = ttnn.to_layout(ttnn.gt(cdf, threshold), ttnn.ROW_MAJOR_LAYOUT)
    return ttnn.argmax(above, dim=-1)


class Glm4vText(Qwen3):
    _layer_type = Glm4vLayer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        if trace:
            raise NotImplementedError("GLM4V requires eager decode")
        c = Glm4vConfig(export.text_config)
        c.check_max_seq(max_seq)
        ids = range(c.layers) if layers is None else tuple(dict.fromkeys(layers))
        layouts = {legacy_qk(export, i, proj) for i in ids for proj in QKV[:2]}
        if len(layouts) > 1:
            raise ExportError("GLM4V Q and K must use one rotary channel layout across the decoder")
        self.qk_order = legacy_qk_order(c) if True in layouts else None
        self._memory = Glm4vMemory.for_load(device, export, c, max_seq, ids, head)
        self._rng_state = None
        self._load(export, device, max_seq, ids, head, trace, c)

    def _load_rope(self, inv):
        return Glm4vRope(self.device, self.cfg, self.max_seq, self.qk_order)

    def _load_head(self):
        ex, c = self.export, self.cfg
        w = _tensor(ex, ex.head_name, (c.vocab, c.dim))
        return ops.matrix(self.device, w, ex.head_format, kernel=False), None

    def _load_final_norm(self, weight):
        return norm_weight(self.device, weight)

    def _norm_final(self, x):
        return rms_norm(x, self.final_norm, self.cfg.eps)

    def _uniform(self, seed):
        """One uniform draw. Seeded draws use TT-NN's runtime RNG seed."""
        import ttnn

        def random(seed=0):
            return ttnn.rand((1, 1, 1, 1), device=self.device, dtype=ttnn.float32, seed=seed)

        if seed is not None:
            return random(seed)
        state = self._rng_state
        if state is None:
            state = ttnn.typecast(ttnn.add(ttnn.multiply(random(), 2**24), 1), ttnn.uint32)
        # xorshift32 keeps its nonzero state on the device across requests.
        state = ttnn.bitwise_xor(state, ttnn.bitwise_left_shift(state, 13))
        state = ttnn.bitwise_xor(state, ttnn.bitwise_right_shift(state, 17))
        self._rng_state = ttnn.bitwise_xor(state, ttnn.bitwise_left_shift(state, 5))
        high = ttnn.bitwise_right_shift(self._rng_state, 8)
        return ttnn.multiply(ttnn.typecast(high, ttnn.float32), 2**-24)

    def _sample(self, x, sampling, step):
        import ttnn

        h = self._norm_final(x)
        logits = head_logits(self, h)
        ttnn.deallocate(h)
        probs = sampling_probabilities(logits, sampling)
        ttnn.deallocate(logits)
        chosen = sample_id(probs, self._uniform(sampling.seed_at(step)))
        ttnn.deallocate(probs)
        out = int(ttnn.to_torch(chosen).item())
        ttnn.deallocate(chosen)
        return out

    def prefill_sampled(self, tokens, sampling):
        import ttnn

        self._memory.check_prefill(self.device, len(tokens))
        hidden = self.prefill_layers(self.embed(self.ids(tokens)))
        row = hidden[:, :, len(tokens) - 1 : len(tokens), :]
        out = self._sample(row, sampling, 0)
        ttnn.deallocate(hidden)
        return out

    def decode_sampled(self, token, pos, sampling, step):
        import ttnn

        hidden = self.decode_layers(self.embed(self.ids([token]), rows=1), pos)
        out = self._sample(hidden, sampling, step)
        ttnn.deallocate(hidden)
        return out
