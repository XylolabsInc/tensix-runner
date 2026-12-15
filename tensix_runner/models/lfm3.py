# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""LFM3 text with causal short convolution, full attention and sliding attention."""

import math

import torch

from .. import ops
from ..device import info
from ..export import ExportError
from ..kv import PagedKV, SlidingKV
from .qwen3 import Qwen3, Qwen3Layer, head_logits

CONV, FULL, SLIDING = "conv", "full_attention", "sliding_attention"
TILE = ops.TILE


class Config:
    def __init__(self, tc):
        self.types = tuple(tc["layer_types"])
        self.layers = tc["num_hidden_layers"]
        if len(self.types) != self.layers or set(self.types) - {CONV, FULL, SLIDING}:
            raise ExportError("LFM3 layer_types must name every decoder layer")
        self.dim = tc["hidden_size"]
        self.intermediate = tc["intermediate_size"]
        self.heads = tc["num_attention_heads"]
        self.kv_heads = tc["num_key_value_heads"]
        self.head_dim = tc["head_dim"]
        self.eps = tc["norm_eps"]
        self.pad_id = tc.get("pad_token_id") or 0
        self.vocab = tc["vocab_size"]
        self.max_positions = tc["max_position_embeddings"]
        self.window = tc["sliding_window"]
        self.taps = tc["conv_L_cache"]
        self.sandwich = tc.get("use_sandwich_norm", True)
        self.qk_norm = True
        self.attention_scale = self.head_dim**-0.5
        if self.dim % TILE or self.head_dim % TILE or not 1 <= self.kv_heads <= self.heads <= TILE:
            raise ExportError("LFM3 needs tile-aligned channels and at most 32 query heads")
        if self.heads % self.kv_heads or self.taps < 1 or SLIDING in self.types and self.window < 1:
            raise ExportError("invalid LFM3 attention groups, sliding window or convolution width")
        if (
            tc.get("conv_bias")
            or tc.get("attention_bias")
            or not tc.get("use_attention_gate", True)
        ):
            raise NotImplementedError("LFM3 requires bias-free mixers and per-head attention gates")
        self.rope = {
            kind: self._rope_parameters(kind, tc["rope_parameters"][kind])
            for kind in dict.fromkeys(self.types)
            if kind != CONV
        }

    def _rope_parameters(self, kind, rope):
        """The checkpoint uses a full-width frequency progression with an unrotated tail."""
        if rope["rope_type"] not in ("default", "proportional"):
            raise NotImplementedError(f"LFM3 RoPE type {rope['rope_type']!r}")
        factor = rope.get("partial_rotary_factor", 1.0)
        theta = rope["rope_theta"]
        if not 0 < factor <= 1 or not 0 < theta < math.inf or rope.get("factor", 1.0) != 1.0:
            raise ExportError(f"invalid LFM3 RoPE parameters for {kind}")
        return theta, int(factor * self.head_dim) // 2


class Rotary:
    """Generate the requested absolute RoPE rows on the device."""

    def __init__(self, device, head_dim, theta, rotated):
        import ttnn

        self.device = device
        self.half = head_dim // 2
        columns = ttnn.arange(0, head_dim, 2, dtype=ttnn.float32, device=device)
        columns = ttnn.to_layout(ttnn.reshape(columns, (1, 1, 1, self.half)), ttnn.TILE_LAYOUT)
        freq = ttnn.reciprocal(ttnn.pow(float(theta), columns * (1.0 / head_dim)))
        self.freq = ttnn.where(ttnn.lt(columns, 2 * rotated), freq, 0.0)

    def rows(self, start, n):
        import ttnn

        positions = ttnn.arange(start, start + n, dtype=ttnn.float32, device=self.device)
        positions = ttnn.reshape(positions, (1, 1, 1, n))
        positions = ttnn.transpose(ttnn.to_layout(positions, ttnn.TILE_LAYOUT), -2, -1)
        angles = ttnn.multiply(positions, self.freq)
        cos = ttnn.typecast(ttnn.cos(angles), ttnn.bfloat16)
        sin = ttnn.typecast(ttnn.sin(angles), ttnn.bfloat16)
        return ttnn.concat([cos, cos], dim=-1), ttnn.concat([sin, sin], dim=-1)


def _rotate(x, cos, sin):
    import ttnn

    half = x.shape[-1] // 2
    x = ttnn.typecast(x, ttnn.float32)
    turned = ttnn.concat([ttnn.neg(x[..., half:]), x[..., :half]], dim=-1)
    straight = ttnn.multiply(x, ttnn.typecast(cos, ttnn.float32))
    cross = ttnn.multiply(turned, ttnn.typecast(sin, ttnn.float32))
    return ttnn.typecast(ttnn.add(straight, cross), ttnn.bfloat16)


def _norm_weight(device, w):
    import ttnn

    return ttnn.as_tensor(
        w.to(torch.bfloat16).reshape(1, 1, 1, -1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _norm(x, gamma, eps, mc=None):
    import ttnn

    # The normalized activation rounds to BF16 before it is multiplied by gamma.
    return ttnn.multiply(ops.rms_norm(x, None, eps, mc), gamma, memory_config=mc)


def suppressed_ids(config):
    """Omni's text mode masks media placeholders and tokens that initiate speech."""
    if config.get("model_type") != "lfm3_omni":
        return ()
    return tuple(
        config[key]
        for key in (
            "image_token_id",
            "video_token_id",
            "audio_token_id",
            "audio_out_token_id",
            "audio_start_token_id",
            "mixed_start_token_id",
        )
        if key in config
    )


class ShortConv:
    def __init__(self, model, layer, prefix):
        import ttnn

        ex, dev, cfg = model.export, model.device, model.cfg
        self.dim = cfg.dim
        self.fmt_in = ex.formats[layer, "conv.in_proj"]
        self.fmt_out = ex.formats[layer, "conv.out_proj"]
        self.in_proj = ops.matrix(dev, ex.get(prefix + "conv.in_proj.weight"), self.fmt_in)
        self.out_proj = ops.matrix(dev, ex.get(prefix + "conv.out_proj.weight"), self.fmt_out)
        taps = ex.get(prefix + "conv.conv.weight").reshape(cfg.dim, cfg.taps).T
        self.taps = [
            ttnn.as_tensor(
                tap.reshape(1, 1, 1, cfg.dim).contiguous(),
                dtype=ttnn.float32,
                device=dev,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for tap in taps.to(torch.bfloat16)
        ]
        self.history = None
        self.pad = (
            ttnn.zeros(
                (1, 1, cfg.taps - 1, cfg.dim),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
            )
            if cfg.taps > 1
            else None
        )

    def _step(self, h, real_rows, history):
        import ttnn

        n, d = h.shape[-2], self.dim
        projected = ops.linear(h, self.in_proj, ops.fidelity_for(self.fmt_in))
        b, c, x = (projected[..., start : start + d] for start in (0, d, 2 * d))
        u = ttnn.to_layout(ttnn.multiply(b, x), ttnn.ROW_MAJOR_LAYOUT)
        source = u if history is None else ttnn.concat([history, u], dim=2)
        acc = None
        for j, tap in enumerate(self.taps):
            rows = ttnn.to_layout(source[..., j : j + n, :], ttnn.TILE_LAYOUT)
            term = ttnn.multiply(ttnn.typecast(rows, ttnn.float32), tap)
            acc = term if acc is None else ttnn.add(acc, term)
        # Store the last K-1 projected B*x rows, excluding right padding from the prompt.
        if self.pad is not None:
            self.history = source[..., real_rows : real_rows + len(self.taps) - 1, :]
        mixed = ttnn.multiply(c, ttnn.typecast(acc, ttnn.bfloat16))
        return ops.linear(mixed, self.out_proj, ops.fidelity_for(self.fmt_out))

    def prefill(self, h, n, rotary):
        return self._step(h, n, self.pad)

    def decode(self, h, pos, rotary, mcs):
        return self._step(h, 1, self.history if self.history is not None else self.pad)


class Attention(Qwen3Layer):
    def __init__(self, model, layer, prefix):
        ex, dev, cfg = model.export, model.device, model.cfg
        self.model, self.i = model, layer

        def fmt(name):
            return ex.formats[layer, name]

        self.wqkv = self._load_qkv(prefix, fmt)
        self.o_fmt = fmt("self_attn.o_proj")
        self.wo = ops.matrix(dev, ex.get(prefix + "self_attn.o_proj.weight"), self.o_fmt)
        gate = "self_attn.gate_proj"
        if prefix + gate + ".weight" not in ex.weight_map:
            gate = "self_attn.g_proj"
        self.gate = ops.matrix(dev, ex.get(prefix + gate + ".weight"), fmt(gate), kernel=False)
        self.q_norm = _norm_weight(dev, ex.get(prefix + "self_attn.q_norm.weight"))
        self.k_norm = _norm_weight(dev, ex.get(prefix + "self_attn.k_norm.weight"))
        cache_args = (dev, cfg.kv_heads, cfg.head_dim, model.max_seq)
        self.kv = (
            PagedKV(*cache_args) if self.window is None else SlidingKV(*cache_args, self.window)
        )

    @property
    def window(self):
        cfg = self.model.cfg
        return cfg.window if cfg.types[self.i] == SLIDING else None

    def _project_out(self, h, joined):
        import ttnn

        gate = ttnn.sigmoid(ops.linear(h, self.gate))
        gate = ttnn.repeat_interleave(gate, self.model.cfg.head_dim, dim=-1)
        return ops.linear(ttnn.multiply(joined, gate), self.wo, ops.fidelity_for(self.o_fmt))

    def _head_norm(self, x, w, decode):
        import ttnn

        mc = ttnn.L1_MEMORY_CONFIG if decode else ttnn.DRAM_MEMORY_CONFIG
        return _norm(ttnn.to_memory_config(x, mc), w, self.model.cfg.eps, mc)

    def _rotate(self, x, cos, sin, decode):
        # Explicit FP32 products and sum, rounded together as in Liquid's reference.
        return _rotate(x, cos, sin)

    def prefill(self, h, n, rotary):
        cfg = self.model.cfg
        qkv = self._project_qkv(h)
        q, k, v = ops.split_qkv(qkv, cfg.heads, cfg.kv_heads)
        q, k = self._rotate_qk(q, k, *rotary, False)
        if self.window is None:
            self.kv.fill(k, v)
        else:
            self.kv.fill(k, v, n)
        a = self._sdpa(q, k, v)
        return self._project_out(h, ops.join_heads(a))

    def decode(self, h, pos, rotary, mcs):
        import ttnn

        cfg = self.model.cfg
        qkv = ops.rows(self._project_qkv(h, decode=True), 1)
        q, k, v = ops.split_qkv(qkv, cfg.heads, cfg.kv_heads, mcs["heads"])
        q, k = self._rotate_qk(q, k, *rotary, True)
        q = ttnn.to_memory_config(q, mcs["heads"])
        k = ttnn.to_memory_config(k, mcs["heads"])
        pos, pages = (pos, None) if self.window is None else self.kv.decode_position(pos)
        cur = ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), device=self.model.device)
        self.kv.update(k, v, cur, page_table=pages)
        a = self.kv.attend(
            q, cur, cfg.attention_scale, ops.compute_config(), window=self.window, page_table=pages
        )
        joined = ops.join_heads(ttnn.to_memory_config(a, mcs["sdpa_out"]), cfg.heads)
        joined = ops.rows(ttnn.to_memory_config(joined, ttnn.DRAM_MEMORY_CONFIG), 1)
        return self._project_out(h, joined)


class Layer:
    def __init__(self, model, i):
        ex, dev, cfg = model.export, model.device, model.cfg
        self.kind = cfg.types[i]
        self.eps = cfg.eps
        prefix = f"{ex.prefix}layers.{i}."
        self.mixer = (ShortConv if self.kind == CONV else Attention)(model, i, prefix)
        self.operator_norm = _norm_weight(dev, ex.get(prefix + "operator_norm.weight"))
        self.ffn_norm = _norm_weight(dev, ex.get(prefix + "ffn_norm.weight"))
        self.post_operator = self.post_ffn = None
        if cfg.sandwich:
            self.post_operator = _norm_weight(dev, ex.get(prefix + "post_operator_norm.weight"))
            self.post_ffn = _norm_weight(dev, ex.get(prefix + "post_ffn_norm.weight"))
        names = [f"feed_forward.w{j}" for j in (1, 3, 2)]
        self.ffn = ops.SwiGLU(
            dev,
            *(ex.get(prefix + name + ".weight") for name in names),
            [ex.formats[i, name] for name in names],
        )

    def _run(self, x, mix, *args, record_mixer=None):
        import ttnn

        a = mix(_norm(x, self.operator_norm, self.eps), *args)
        if record_mixer is not None:
            record_mixer(a)
        if self.post_operator is not None:
            a = _norm(a, self.post_operator, self.eps)
        mid = ttnn.add(x, a)
        f = self.ffn(_norm(mid, self.ffn_norm, self.eps))
        if self.post_ffn is not None:
            f = _norm(f, self.post_ffn, self.eps)
        return ttnn.add(mid, f)

    def prefill(self, x, n, rotary, *, record_mixer=None):
        return self._run(x, self.mixer.prefill, n, rotary, record_mixer=record_mixer)

    def decode(self, x, pos, rotary, mcs, *, record_mixer=None):
        return self._run(x, self.mixer.decode, pos, rotary, mcs, record_mixer=record_mixer)


class Lfm3(Qwen3):
    def __init__(
        self, export, device, max_seq=1024, layers=None, head=True, trace=False, window=None
    ):
        import ttnn

        if trace:
            raise NotImplementedError("LFM3 uses eager decode")
        self.cfg = cfg = Config(export.text_config)
        if window is not None:
            if type(window) is not int or window < 1:
                raise ValueError("LFM3 sliding window must be a positive integer")
            cfg.window = window
        if type(max_seq) is not int or not 0 < max_seq <= cfg.max_positions or max_seq % TILE:
            raise ValueError(
                f"LFM3 max_seq must be a multiple of {TILE} within {cfg.max_positions}"
            )
        self.export, self.device, self.max_seq = export, device, max_seq
        self.trace, self._trace = False, None
        ids = range(cfg.layers) if layers is None else sorted(set(layers))
        self.layers = {i: Layer(self, i) for i in ids}
        self.ropes = {
            kind: Rotary(device, cfg.head_dim, *rope)
            for kind, rope in cfg.rope.items()
            if any(layer.kind == kind for layer in self.layers.values())
        }
        self._mcs = {}
        self.mcs = self.decode_configs()
        self.head = self.khead = self.allowed = None
        self.seen = None
        if head:
            self.embedding = ttnn.as_tensor(
                export.get(export.embed_name).to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.final_norm = _norm_weight(
                device, export.get(f"{export.prefix}embedding_norm.weight")
            )
            self.head = ops.matrix(
                device, export.get(export.head_name), export.head_format, kernel=False
            )
            banned = suppressed_ids(export.config)
            if banned:
                allowed = torch.ones((1, 1, 1, cfg.vocab), dtype=torch.bfloat16)
                allowed[..., list(banned)] = 0
                self.allowed = ttnn.as_tensor(
                    allowed,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )

    def check_context(self, positions):
        if positions > self.max_seq:
            raise ValueError(f"{positions} LFM3 positions exceed max_seq {self.max_seq}")

    def _check_prefill(self, n, kinds):
        """Check the live allocator before creating padded prompt intermediates."""
        import ttnn

        self.check_context(n)
        cfg = self.cfg
        rows = -(-n // TILE) * TILE
        banks = info(self.device).dram_banks

        def tile_bytes(width, *, length=rows, element_bytes=2):
            row_tiles = (length + TILE - 1) // TILE
            col_tiles = (width + TILE - 1) // TILE
            bank_tiles = (row_tiles * col_tiles + banks - 1) // banks
            return bank_tiles * TILE * TILE * element_bytes

        h = tile_bytes(cfg.dim)
        rope = tile_bytes(cfg.head_dim)
        rope_rows = (rope,) * (2 * len(kinds - {CONV}))
        mlp = tile_bytes(cfg.intermediate)
        phases = [(h,)]
        if kinds:
            phases.append((h, h, h, mlp, mlp, mlp, *rope_rows))
        if CONV in kinds:
            padded = tile_bytes(cfg.dim, length=rows + cfg.taps - 1)
            phases.append(
                (h, h, 3 * h, h, h, h, padded, padded, h, 2 * h, 2 * h, 2 * h, 2 * h, *rope_rows)
            )
        if kinds - {CONV}:
            q, k = tile_bytes(cfg.heads * cfg.head_dim), tile_bytes(cfg.kv_heads * cfg.head_dim)
            phases.append(
                (
                    h,
                    h,
                    q + 2 * k,
                    q,
                    k,
                    k,
                    2 * q,
                    2 * q,
                    2 * q,
                    2 * q,
                    2 * rope,
                    2 * rope,
                    *rope_rows,
                )
            )
        if self.head is not None:
            phases.append((h, tile_bytes(cfg.vocab, length=1), tile_bytes(cfg.vocab, length=1)))
        view = ttnn.get_memory_view(self.device, ttnn.BufferType.DRAM)
        required = max(map(sum, phases))
        largest = max(map(max, phases))
        free = view.total_bytes_free_per_bank
        contiguous = view.largest_contiguous_bytes_free_per_bank
        if required > free or largest > contiguous:
            raise ValueError(
                f"LFM3 prefill of {n} positions needs {required * banks} bytes of DRAM workspace, "
                f"{free * banks} bytes available ({largest} bytes required for one buffer per bank, "
                f"{contiguous} contiguous bytes available per bank)"
            )

    def prefill_layers(self, x, n=None):
        rows = x.shape[-2]
        n = rows if n is None else n
        rotary = {kind: rope.rows(0, rows) for kind, rope in self.ropes.items()}
        for layer in self.layers.values():
            x = layer.prefill(x, n, rotary.get(layer.kind))
        return x

    def decode_layers(self, x, pos):
        rotary = {kind: rope.rows(pos, 1) for kind, rope in self.ropes.items()}
        for layer in self.layers.values():
            x = layer.decode(x, pos, rotary.get(layer.kind), self.mcs)
        return x

    def check_prefill(self, i, x, tokens, *, record_mixer=None):
        layer = self.layers[i]
        self._check_prefill(len(tokens), {layer.kind})
        rope = self.ropes.get(layer.kind)
        rotary = None if rope is None else rope.rows(0, x.shape[-2])
        return layer.prefill(x, len(tokens), rotary, record_mixer=record_mixer)

    def check_decode(self, i, x, token, p, *, record_mixer=None):
        layer = self.layers[i]
        rope = self.ropes.get(layer.kind)
        rotary = None if rope is None else rope.rows(p, 1)
        return layer.decode(x, p, rotary, self.mcs, record_mixer=record_mixer)

    def _pick(self, x, sampling, position):
        import ttnn

        logits = head_logits(self, _norm(x, self.final_norm, self.cfg.eps))
        if self.allowed is not None:
            logits = ttnn.where(self.allowed, logits, float("-inf"))
        if sampling is not None:
            from ..generate import sample_logits

            logits = sample_logits(logits, sampling, position, seen=self.seen)
        top = ttnn.argmax(ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT), dim=3)
        return int(ttnn.to_torch(top).reshape(-1)[0])

    def prefill(self, tokens, *, sampling=None):
        import ttnn

        n = len(tokens)
        self._check_prefill(n, {layer.kind for layer in self.layers.values()})
        self.seen = None
        if sampling is not None and sampling.repetition_penalty != 1.0:
            from ..generate import mark_seen

            mask = ttnn.zeros(
                (1, 1, 1, self.cfg.vocab),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
            )
            self.seen = mark_seen(mask, tokens)
        x = self.prefill_layers(self.embed(self.ids(tokens)), n)
        return self._pick(x[..., n - 1 : n, :], sampling, n - 1)

    def decode(self, token, pos, *, sampling=None):
        if self.seen is not None:
            from ..generate import mark_seen

            self.seen = mark_seen(self.seen, [token])
        x = self.decode_layers(self.embed(self.ids([token]), rows=1), pos)
        return self._pick(x, sampling, pos)
