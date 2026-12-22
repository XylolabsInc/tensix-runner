# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""MobileLLM-R2-2.5B and its base model (`mobilellm_r2`, 32 layers) on one chip.

Each decoder layer: RMSNorm, attention with grouped KV heads and an output gate per channel, then
RMSNorm and a SwiGLU. qkv_proj holds [q | k | v | gate] along its output. q and k take an RMSNorm
without a scale over each head, then RoPE on interleaved pairs; q also takes the fixed factor
scale_query_base / sqrt(head_dim), which is folded into the attention's scale here. The attention
output takes an RMSNorm over each head before the gate. Each branch is normalized again (the MLP's
after a learned factor per channel) and joins the stream as x = alpha x + beta branch, with
beta = sigmoid(gate / temperature) and alpha = sqrt(1 - beta^2) per channel. Stored norm weights are
offsets from one, except the final norm's. The embedding rows take an RMSNorm without a scale, the
head is the embedding, and the logits are cap tanh(m z / cap).

The fixed query scale lets attention scores reach about 44, where bf16 values are 0.25 apart.
ttnn's SDPA keeps them in float32 for a prompt, but its decode op stores them in bf16, so a decode
step here multiplies, masks and normalizes the scores in float32 with separate ops (attend).

The host validates the export and budgets DRAM before any weight moves, tokenizes, schedules and
copies token ids; everything else runs on the device."""

import math
from itertools import pairwise
from math import ceil

import torch

from .. import kernels, ops
from ..device import planned_decode
from ..export import ExportError
from ..rope import HfRope, inv_freq
from .minicpm5 import MiniCPM5
from .qwen3 import TILE
from .qwen3 import Config as Qwen3Config

TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
SPAN = 256  # a decode step reads the cache up to a multiple of this many positions
MLP = ("w1", "w3", "w2")  # gate, up, down


class Config(Qwen3Config):
    """The checkpoint's config, refused where it leaves what this runner implements."""

    def __init__(self, tc):
        for key, value in (
            ("use_rope", True),
            ("every_n_layers_nope", None),
            ("use_qk_norm", True),
            ("use_attn_o_gate", True),
            ("use_attn_o_norm", True),
            ("use_residual_gate", True),
            ("use_ffn_learnable_scales", True),
            ("post_norm_affine", False),
            ("norm_zero_centered_gamma", True),
            ("normalize_tok_embeddings", True),
            ("tie_word_embeddings", True),
        ):
            if tc.get(key, value) != value:
                raise NotImplementedError(f"mobilellm_r2: {key}={tc[key]!r}, expected {value!r}")
        self.dim, self.layers, self.vocab = tc["dim"], tc["n_layers"], tc["vocab_size"]
        self.heads, self.kv_heads, self.head_dim = tc["n_heads"], tc["n_kv_heads"], tc["head_dim"]
        for key, value in (
            ("hidden_size", self.dim),
            ("num_hidden_layers", self.layers),
            ("num_attention_heads", self.heads),
            ("num_key_value_heads", self.kv_heads),
        ):
            if tc.get(key, value) != value:
                raise NotImplementedError(f"mobilellm_r2: {key}={tc[key]!r} differs from {value}")
        hidden, step = tc.get("hidden_dim"), tc.get("multiple_of", 2048)
        if hidden is None:
            hidden = ceil(int(tc.get("ffn_dim_multiplier", 4.0) * self.dim) / step) * step
        self.hidden = hidden
        self.eps, self.post_eps = tc.get("norm_eps", 1e-5), tc.get("post_norm_eps", 1e-5)
        self.theta = float(tc.get("rope_theta", 1e7))
        self.temperature = tc.get("residual_gate_temperature", 0.3)
        self.gate_eps = tc.get("residual_gate_eps", 1e-3)
        self.query_scale = tc.get("scale_query_base", 43.7840518911) / math.sqrt(self.head_dim)
        self.final_offset = float(tc.get("output_norm_gain_center", 0.0))
        self.cap = tc.get("output_soft_cap_temp", 20.0)
        self.multiplier = float(tc.get("output_multiplier", 1.0))
        self.max_positions = tc.get("max_position_embeddings", 16384)
        self.pad_id = int(tc.get("pad_token_id") or 0)
        for key, value in (("dim", self.dim), ("head_dim", self.head_dim), ("ffn", self.hidden)):
            if type(value) is not int or value < TILE or value % TILE:
                raise NotImplementedError(f"mobilellm_r2: {key}={value!r}, not a multiple of 32")
        if self.heads % self.kv_heads or self.heads // self.kv_heads > TILE:
            raise NotImplementedError(
                f"mobilellm_r2: {self.heads} query heads over {self.kv_heads} KV heads"
            )
        if self.cap is not None and not self.cap > 0 or not self.multiplier > 0:
            raise NotImplementedError(
                f"mobilellm_r2: output_soft_cap_temp={self.cap!r}, "
                f"output_multiplier={self.multiplier!r}"
            )

    @property
    def attention_scale(self):
        """1 / sqrt(head_dim) times the fixed query scale."""
        return self.query_scale / math.sqrt(self.head_dim)

    @property
    def qkv(self):
        """The output channels of q, k and v in qkv_proj; the gate's follow."""
        return (self.heads + 2 * self.kv_heads) * self.head_dim


def layer_shapes(c):
    """{name after `layers.{i}.`: shape} of one layer's tensors."""
    q = c.heads * c.head_dim
    return {
        "attention.qkv_proj.weight": (c.qkv + q, c.dim),
        "attention.o_proj.weight": (c.dim, q),
        "feed_forward.w1.weight": (c.hidden, c.dim),
        "feed_forward.w3.weight": (c.hidden, c.dim),
        "feed_forward.w2.weight": (c.dim, c.hidden),
        "attention.qkv_proj_norm.weight": (c.dim,),
        "feed_forward.norm.weight": (c.dim,),
        "post_ffn_norm.weight": (c.dim,),
        "add_attn.gate": (c.dim,),
        "add_ffn.gate": (c.dim,),
    }


def validate(export, c, layers, head):
    """Check the selected tensors' names, shapes and formats before any allocation."""

    def check(name, shape):
        if name not in export.weight_map:
            raise ExportError(f"missing tensor {name}")
        got = tuple(export.shape(name))
        if got != shape:
            raise ExportError(f"{name}: expected {shape}, found {got}")

    shapes = layer_shapes(c)
    wanted = {n.removesuffix(".weight") for n, shape in shapes.items() if len(shape) == 2}
    for i in layers:
        if not 0 <= i < c.layers:
            raise ValueError(f"mobilellm_r2: layer {i} outside 0..{c.layers - 1}")
        prefix = f"{export.prefix}layers.{i}."
        for name, shape in shapes.items():
            check(prefix + name, shape)
        extra = {n for n in export.weight_map if n.startswith(prefix)} - {
            prefix + n for n in shapes
        }
        if extra:
            raise ExportError(f"{min(extra)}: unexpected tensor")
        listed = {proj for layer, proj in export.formats if layer == i}
        if listed != wanted:
            raise ExportError(f"layer {i}: formats for {sorted(listed)}, expected {sorted(wanted)}")
    if head:
        if export.head_name != export.embed_name:
            raise ExportError(f"mobilellm_r2: a separate head {export.head_name}")
        check(export.embed_name, (c.vocab, c.dim))
        check(f"{export.prefix}output_norm.weight", (c.dim,))


def dram_plan(c, fmt, layers, head, max_seq, banks):
    """(resident bytes per bank, peak scratch bytes per bank, largest allocation per bank) of a
    load: fmt(layer, projection) gives each matrix's format (the head's for layer None).
    Interleaved tensors round their pages up per bank. Scratch covers a prompt of max_seq rows."""
    sizes = []

    def pages(count, size):
        sizes.append(ceil(count / banks) * size)

    def tiles(rows, cols, f):
        pages(ceil(rows / TILE) * ceil(cols / TILE), TILE_BYTES[f])

    seq, q = ceil(max_seq / TILE) * TILE, c.heads * c.head_dim
    for i in layers:
        for name, shape in layer_shapes(c).items():
            if len(shape) == 2:
                tiles(shape[1], shape[0], fmt(i, name.removesuffix(".weight")))
        pages(2, c.dim * 2)  # two norms, row-major sticks
        pages(5 * c.dim // TILE, 4096)  # two pairs of residual weights and the MLP's factor
        for _ in "kv":
            tiles(c.kv_heads * seq, c.head_dim, "bf16")
    if layers:
        for _ in range(4):  # RoPE: cos and sin, tiled and row major
            pages(seq * c.head_dim // 1024, 2048)
        pages(seq // TILE + (c.head_dim // TILE) ** 2, 4096)  # positions, the pair rotation
    if head:
        pages(c.vocab, c.dim * 2)  # embedding, row major
        tiles(c.dim, c.vocab, fmt(None, "lm_head"))
        pages(1, c.dim * 2)
    stream = [seq * c.dim * 2] * 2
    phases = [
        # the projections, their heads, the rotation in float32 and the attention output
        stream + [seq * c.qkv * 2] * 2 + [seq * q * 2] * 5 + [seq * q * 4] * 5,
        stream + [seq * c.hidden * 2] * 3,
        stream + [seq * c.dim * 4] * 5,
    ]
    if head:
        phases.append(stream + [TILE * c.vocab * 4] * 4)
    peak, largest = 0, max(sizes, default=0)
    for phase in phases:
        per_bank = [ceil(n / (4096 * banks)) * 4096 for n in phase]
        peak = max(peak, sum(per_bank))
        largest = max(largest, *per_bank)
    return sum(sizes), peak, largest


def card_budget(c, fmt, max_seq, card_bytes, banks=8):
    """(bytes the whole model needs, the card's bytes, whether it fits) for a card of card_bytes
    in `banks` DRAM banks."""
    resident, peak, _ = dram_plan(c, fmt, range(c.layers), True, max_seq, banks)
    need = (resident + peak) * banks
    return need, card_bytes, need <= card_bytes


def require_capacity(device, export, c, layers, head, max_seq):
    """Refuse before uploading weights when DRAM or its largest free block cannot hold the load."""
    import ttnn

    from ..device import info

    def fmt(layer, proj):
        return export.head_format if layer is None else export.formats[(layer, proj)]

    banks = info(device).dram_banks
    resident, peak, block = dram_plan(c, fmt, layers, head, max_seq, banks)
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    free, largest = view.total_bytes_free_per_bank, view.largest_contiguous_bytes_free_per_bank
    if resident + peak > free or block > largest:
        raise MemoryError(
            f"mobilellm_r2: {len(layers)} layers, head={head}, max_seq={max_seq} need "
            f"{(resident + peak) * banks:,} DRAM bytes, {free * banks:,} free across {banks} banks "
            f"(largest allocation {block:,} bytes a bank, {largest:,} contiguous)"
        )


def residual_weights(gate, temperature, eps):
    """(alpha, beta) per channel: beta = sigmoid(gate / temperature), alpha = sqrt(1 - beta^2)."""
    w = gate.double() / temperature
    beta = torch.sigmoid(w)
    alpha = (torch.sigmoid(-w) * (1 + beta)).clamp(min=eps).sqrt()
    return alpha.float(), beta.float()


def pair_rotation(width):
    """The [width, width] matrix that takes each pair (a, b) of a row to (-b, a)."""
    t = torch.zeros(width, width)
    even = torch.arange(0, width, 2)
    t[even, even + 1], t[even + 1, even] = 1.0, -1.0
    return t


def fp32(x):
    import ttnn

    return ttnn.typecast(x, ttnn.float32)


def upload(device, t):
    """A float32 tile tensor in DRAM."""
    import ttnn

    return ttnn.as_tensor(
        t.float().contiguous(),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class Rope(HfRope):
    """cos and sin with each pair's angle on both of its channels, and the rotation in float32."""

    def __init__(self, device, head_dim, max_seq, theta):
        angles = torch.outer(torch.arange(max_seq).float(), inv_freq(head_dim, theta))
        angles = angles.repeat_interleave(2, 1)
        self._load_tables(device, angles.cos(), angles.sin())
        self.turn = upload(device, pair_rotation(head_dim)[None, None])

    def decode(self, pos, shard_mc=None):
        """cos and sin [1, 1, 1, head_dim] of the position in pos (uint32 [1, 1])."""
        import ttnn

        return [
            ttnn.unsqueeze_to_4D(ttnn.embedding(pos, table, layout=ttnn.TILE_LAYOUT))
            for table in (self.cos_rows, self.sin_rows)
        ]

    def rotate(self, x, cos, sin):
        """bf16 x [1, heads, rows, head_dim] turned by cos and sin [1, 1, rows or 1, head_dim]."""
        import ttnn

        x = fp32(x)
        turned = ttnn.matmul(
            x,
            self.turn,
            dtype=ttnn.float32,
            compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=self.device),
        )
        y = ttnn.add(ttnn.multiply(x, fp32(cos)), ttnn.multiply(turned, fp32(sin)))
        return ttnn.typecast(y, ttnn.bfloat16)


def attend(q, k, v, scale, mask):
    """softmax(scale q k^T + mask) v with float32 scores: q [1, KV heads, query heads per KV head,
    head_dim], k and v [1, KV heads, positions, head_dim], mask [1, 1, 1, positions]."""
    import ttnn

    config = ops.compute_config("hifi4", matmul=True, device=q.device())
    scores = ttnn.matmul(q, k, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=config)
    scores = ttnn.add(ttnn.multiply(scores, scale), mask)
    weights = ttnn.softmax(
        scores, dim=-1, numeric_stable=True, compute_kernel_config=ops.compute_config("hifi4")
    )
    return ttnn.matmul(weights, v, dtype=ttnn.bfloat16, compute_kernel_config=config)


class Layer:
    def __init__(self, model, i):
        import ttnn

        self.model, self.i = model, i
        ex, dev, c = model.export, model.device, model.cfg
        p = f"{ex.prefix}layers.{i}."

        def fmt(proj):
            return ex.formats[(i, proj)]

        w = ex.get(p + "attention.qkv_proj.weight")
        # split along the output at a tile boundary: the same blocks as the stored matrix
        self.wqkv = ops.matrix(dev, w[: c.qkv].contiguous(), fmt("attention.qkv_proj"))
        self.wgate = ops.matrix(dev, w[c.qkv :].contiguous(), fmt("attention.qkv_proj"))
        self.wo = ops.matrix(dev, ex.get(p + "attention.o_proj.weight"), fmt("attention.o_proj"))
        self.mlp = ops.SwiGLU(
            dev,
            *(ex.get(f"{p}feed_forward.{n}.weight") for n in MLP),
            [fmt(f"feed_forward.{n}") for n in MLP],
        )
        self.attn_norm = ops.norm_weight(dev, ex.get(p + "attention.qkv_proj_norm.weight"), 1.0)
        self.mlp_norm = ops.norm_weight(dev, ex.get(p + "feed_forward.norm.weight"), 1.0)
        self.mlp_factor = upload(
            dev, (ex.get(p + "post_ffn_norm.weight").float() + 1.0)[None, None, None]
        )
        self.add_attn, self.add_mlp = (
            [
                upload(dev, t[None, None, None])
                for t in residual_weights(ex.get(f"{p}{n}.gate"), c.temperature, c.gate_eps)
            ]
            for n in ("add_attn", "add_ffn")
        )
        self.k, self.v = (
            ttnn.zeros(
                [1, c.kv_heads, model.max_seq, c.head_dim],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for _ in "kv"
        )

    def _project(self, x):
        """[q | k | v] of the normed rows x and the sigmoid of their output gate."""
        import ttnn

        n = x.shape[-2]
        h = ops.rows(ops.rms_norm(x, self.attn_norm, self.model.cfg.eps), n)
        fidelity = ops.fidelity_for(self.model.export.formats[(self.i, "attention.qkv_proj")])
        gate = ttnn.sigmoid(ops.rows(ops.linear(h, self.wgate, fidelity), n))
        return ops.rows(ops.linear(h, self.wqkv, fidelity), n), gate

    def _norm_rotate(self, x, cos, sin):
        """q or k [1, heads, rows, head_dim]: each head normalized, then rotated."""
        return self.model.rope.rotate(ops.rms_norm(x, None, self.model.cfg.eps), cos, sin)

    def _branch(self, kind, y, n):
        """A branch's n rows normalized, as they join the stream; pcc records them by kind."""
        return ops.rows(ops.rms_norm(y, None, self.model.cfg.post_eps), n)

    def _residual(self, x, y, weights):
        """alpha x + beta y in float32, rounded to bf16."""
        import ttnn

        alpha, beta = weights
        y = fp32(y)
        out = ttnn.add(ttnn.multiply(fp32(x), alpha), ttnn.multiply(y, beta))
        return ttnn.typecast(out, ttnn.bfloat16)

    def _rest(self, x, o, gate):
        """The output gate and projection, the MLP and both residual adds, from the attention's
        normalized and joined heads o."""
        import ttnn

        n = x.shape[-2]
        o = ttnn.multiply(ops.rows(o, n), gate)
        y = self._branch("attention", ops.rows(ops.linear(o, self.wo), n), n)
        x = self._residual(x, y, self.add_attn)
        h = ops.rows(ops.rms_norm(x, self.mlp_norm, self.model.cfg.eps), n)
        f = ttnn.multiply(fp32(ops.rows(self.mlp(h), n)), self.mlp_factor)
        y = self._branch("mlp", ttnn.typecast(f, ttnn.bfloat16), n)
        return self._residual(x, y, self.add_mlp)

    def prefill(self, x, cos, sin):
        """x [1, 1, T, dim] from position 0; fills the cache's first T positions."""
        import ttnn

        c = self.model.cfg
        qkv, gate = self._project(x)
        q, k, v = ops.split_qkv(qkv, c.heads, c.kv_heads)
        ttnn.deallocate(qkv)
        q, k = (self._norm_rotate(t, cos, sin) for t in (q, k))
        ttnn.fill_cache(self.k, k, 0)
        ttnn.fill_cache(self.v, v, 0)
        a = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=c.attention_scale,
            compute_kernel_config=ops.compute_config("hifi4"),
            program_config=self.model.sdpa,
        )
        del q, k, v
        return self._rest(x, ops.join_heads(ops.rms_norm(a, None, c.eps)), gate)

    def decode(self, x, cos, sin, pos, mcs=None):
        """x [1, 1, 1, dim], the row at position pos (an int)."""
        import ttnn

        c = self.model.cfg
        qkv, gate = self._project(x)
        ends = (0, c.heads, c.heads + c.kv_heads, c.heads + 2 * c.kv_heads)
        q, k, v = (
            ttnn.reshape(
                ttnn.slice(qkv, [0, 0, 0, a * c.head_dim], [1, 1, 1, b * c.head_dim]),
                (1, c.kv_heads, (b - a) // c.kv_heads, c.head_dim),
            )
            for a, b in pairwise(ends)
        )
        q, k = (self._norm_rotate(t, cos, sin) for t in (q, k))
        mask = self.model.mask(pos)
        cached = []
        for cache, row in ((self.k, k), (self.v, v)):
            ttnn.update_cache(cache, row, pos)
            end = [1, c.kv_heads, mask.shape[-1], c.head_dim]
            cached.append(ttnn.slice(cache, [0, 0, 0, 0], end))
        a = ops.rms_norm(attend(q, *cached, c.attention_scale, mask), None, c.eps)
        return self._rest(x, ttnn.reshape(a, (1, 1, 1, c.heads * c.head_dim)), gate)


class MobileLLMR2(MiniCPM5):
    """MobileLLM-R2 on one chip: Qwen3's interface (prefill, decode, pcc's layer access) with
    MiniCPM5's float32 head and sampler."""

    _layer_type = Layer
    _final_norm_name = "output_norm.weight"

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        from ..device import chips

        if trace:
            raise NotImplementedError("mobilellm_r2: trace")
        if kernels.enabled():
            raise NotImplementedError("mobilellm_r2: --kernels")
        if chips(device) != 1:
            raise NotImplementedError("mobilellm_r2: more than one chip")
        c = Config(export.text_config)
        c.check_max_seq(max_seq)
        ids = list(range(c.layers) if layers is None else sorted(set(layers)))
        validate(export, c, ids, head)
        require_capacity(device, export, c, ids, head, max_seq)
        self.sdpa = ops.sdpa_config(device)
        self.positions = upload(device, torch.arange(max_seq)[None, None, None])
        self._mask = None
        self._load(export, device, max_seq, ids, head, trace, c)
        self._ranks = {}

    def _load_rope(self, inv, *, amplitude=None):
        return Rope(self.device, self.cfg.head_dim, self.max_seq, self.cfg.theta)

    def _load_final_norm(self, weight):
        return ops.norm_weight(self.device, weight, self.cfg.final_offset)

    def embed(self, ids, rows=None):
        """The normalized embedding rows of the token ids."""
        x = super().embed(ids, rows=rows)
        return ops.rows(ops.rms_norm(x, None, self.cfg.eps), x.shape[-2])

    def position(self, pos, device=True):
        """The decode position on the host (the cache's row and span) and for the RoPE gather."""
        return pos, super().position(pos, device)[1]

    def mask(self, pos):
        """float32 [1, 1, 1, S]: 0 up to position pos and -inf after it, over the first S cached
        positions, S the next multiple of SPAN. Kept for the step's other layers."""
        import ttnn

        if self._mask is None or self._mask[0] != pos:
            end = min((pos // SPAN + 1) * SPAN, self.max_seq)
            row = ttnn.slice(self.positions, [0, 0, 0, 0], [1, 1, 1, end])
            self._mask = pos, ttnn.where(ttnn.gt(row, float(pos)), float("-inf"), 0.0)
        return self._mask[1]

    def _decode_layers(self, x, pos, idx, users=1):
        cos, sin = self.rope.decode(idx)
        for i in sorted(self.layers):
            x = self.layers[i].decode(x, cos, sin, pos)
        return x

    @planned_decode
    def decode(self, token, pos, *, sample=None):
        if not 0 <= pos < self.max_seq:
            raise ValueError(f"mobilellm_r2: position {pos} outside 0..{self.max_seq - 1}")
        return super().decode(token, pos, sample=sample)

    def logits(self, h):
        """The soft-capped float32 logits of normed rows h."""
        import ttnn

        z, c = super().logits(h), self.cfg
        if c.cap is None:
            return ops.scale(z, c.multiplier)
        return ttnn.multiply(ttnn.tanh(ttnn.multiply(z, c.multiplier / c.cap)), c.cap)

    def _head_top1(self, h):
        """The argmax ids of h's rows over the logits before the cap, which keeps their order."""
        import ttnn

        rm = ttnn.to_layout(super().logits(h), ttnn.ROW_MAJOR_LAYOUT)
        top = ttnn.argmax(rm, dim=3)
        ttnn.deallocate(rm)
        return top

    def verify(self, tokens, pos):
        raise NotImplementedError("mobilellm_r2: speculative verification")
