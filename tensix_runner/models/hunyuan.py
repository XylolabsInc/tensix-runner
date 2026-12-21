# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Hunyuan dense v1 on the shared Qwen3 decoder.

Hy-MT3 builds fixed-alpha NTK RoPE tables on the host and applies the per-head Q/K norms after
rotation. Its tied BF16 embedding head uses tiled argmax over the logical vocabulary.
"""

import math
from types import MappingProxyType

from .. import kernels, ops
from ..device import info as device_info
from ..export import FORMATS, ExportError
from ..rope import inv_freq
from .qwen3 import TILE, Config, Qwen3, Qwen3Layer

QKV = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
_QK_NORMS = ("self_attn.query_layernorm", "self_attn.key_layernorm")


def _hunyuan_rope(tc, head_dim):
    """Check the dense causal decoder config and return theta and fixed NTK alpha."""
    for key in (
        "attention_bias",
        "mlp_bias",
        "add_classification_head",
        "use_cla",
        "share_kv",
        "num_kv_shared_layers",
        "use_sliding_window",
        "is_encoder_decoder",
        "add_cross_attention",
        "use_bidirectional_attention",
        "use_moe",
        "num_experts",
        "num_local_experts",
        "num_shared_experts",
        "num_experts_per_tok",
        "use_recurrent",
    ):
        if tc.get(key):
            raise NotImplementedError(f"Hunyuan does not support {key}")
    for key, expected in (
        ("hidden_act", "silu"),
        ("norm_type", "rms"),
        ("use_rotary_pos_emb", True),
        ("use_qk_norm", True),
        ("pretraining_tp", 1),
        ("is_causal", True),
        ("sliding_window", None),
    ):
        if tc.get(key, expected) != expected:
            raise NotImplementedError(f"Hunyuan requires {key}={expected!r}")
    if any(kind != "full_attention" for kind in tc.get("layer_types") or ()):
        raise NotImplementedError("Hunyuan requires full_attention in every layer")

    rope = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
    kind = rope.get("rope_type", rope.get("type"))
    if kind != "dynamic":
        raise NotImplementedError(f"Hunyuan requires rope_type 'dynamic', got {kind!r}")
    if (
        tc.get("partial_rotary_factor", 1.0) != 1.0
        or rope.get("partial_rotary_factor", 1.0) != 1.0
        or tc.get("rotary_dim", head_dim) != head_dim
    ):
        raise NotImplementedError("Hunyuan requires full-width RoPE")
    alpha = rope.get("alpha")
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise NotImplementedError(f"Hunyuan requires finite positive RoPE alpha, got {alpha!r}")
    theta = rope.get("rope_theta", tc.get("rope_theta", 10000.0))
    if type(theta) not in (int, float) or not math.isfinite(theta) or theta <= 0:
        raise ExportError(f"Hunyuan requires finite positive rope_theta, got {theta!r}")
    return theta, alpha


class HunyuanConfig(Config):
    """Dense causal attention with full-width fixed-alpha NTK RoPE."""

    def __init__(self, tc):
        head_dim = tc.get("head_dim") or tc.get("attention_head_dim")
        super().__init__({**tc, "head_dim": head_dim})
        self.intermediate = tc["intermediate_size"]
        self.max_positions = tc.get("max_position_embeddings")
        self.pad_id = tc.get("pad_token_id") or 0
        if (
            any(n <= 0 or n % TILE for n in (self.dim, self.intermediate, self.head_dim))
            or not 0 < self.kv_heads <= self.heads <= TILE
            or self.heads % self.kv_heads
            or tc.get("attention_head_dim", self.head_dim) != self.head_dim
        ):
            raise ExportError("Hunyuan needs tile-aligned widths and compatible GQA heads")

    def _rope_config(self, tc, llama):
        theta, self.alpha = _hunyuan_rope(tc, self.head_dim)
        return theta, None

    def inv_freq(self):
        """Inverse frequencies from the fixed-alpha NTK base."""
        base = self.theta * self.alpha ** (self.head_dim / (self.head_dim - 2))
        return inv_freq(self.head_dim, base)


def _hunyuan_layout(ex, c, ids, head, seq):
    """Validate stored BF16 tensor shapes and return the planned tiled and row-major buffers."""
    if not ex.tied or ex.head_format != "bf16" or ex.head_name != ex.embed_name:
        raise NotImplementedError("Hunyuan requires the tied BF16 embedding head")

    def require(name, shape, *, embedding=False):
        part = ex.part(name)
        actual = tuple(part.get_shape())
        if actual != shape:
            raise ExportError(f"{name}: shape {actual}, expected {shape}")
        dtype = part.get_dtype()
        if dtype != "BF16":
            if embedding:
                raise NotImplementedError("Hunyuan requires the tied BF16 embedding head")
            raise ExportError(f"{name}: dtype {dtype}, expected BF16")

    d, dim, mid = c.head_dim, c.dim, c.intermediate
    q, kv = c.heads * d, c.kv_heads * d
    sizes = dict(
        zip(
            QKV + ("self_attn.o_proj",) + MLP,
            (
                (q, dim),
                (kv, dim),
                (kv, dim),
                (dim, q),
                (mid, dim),
                (mid, dim),
                (dim, mid),
            ),
        )
    )
    require(ex.embed_name, (c.vocab, dim), embedding=True)
    tiled = [("bf16", seq, d)] * 2
    rows = [(seq, d)] * 2
    if head:
        require(f"{ex.prefix}norm.weight", (dim,))
        tiled.append(("bf16", dim, c.vocab))
        rows.extend(((c.vocab, dim), (dim // TILE, TILE)))
    for i in ids:
        for proj, shape in sizes.items():
            require(ex.name(i, proj), shape)
        for norm, width in (
            ("input_layernorm", dim),
            ("post_attention_layernorm", dim),
            (_QK_NORMS[0], d),
            (_QK_NORMS[1], d),
        ):
            require(ex.name(i, norm), (width,))
            rows.append((width // TILE, TILE))
    for i in ids:
        fmts = {proj: ex.formats.get((i, proj)) for proj in sizes}
        for proj, fmt in fmts.items():
            if fmt not in FORMATS:
                raise ExportError(f"layer {i} {proj}: missing or invalid format {fmt!r}")
        if len({fmts[proj] for proj in QKV}) != 1:
            raise NotImplementedError(f"Hunyuan layer {i}: Q, K and V must have the same format")
        tiled.append((fmts[QKV[0]], dim, q + 2 * kv))
        tiled.extend((fmts[proj], *sizes[proj]) for proj in ("self_attn.o_proj", *MLP))
        tiled.extend([("bf16", c.kv_heads * seq, d)] * 2)
        rows.append((1, seq // TILE * 2))  # one int32 page table entry per KV block
    return tiled, rows


def _check_dram(device, bank_count, tiled, rows):
    """Compare resident buffers with the allocator's available bytes per DRAM bank."""
    import ttnn

    def ceil_div(size, step):
        return -(-size // step)

    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    tile_bytes = {"bf16": 2048, "bfp4": 576, "bfp8": 1088}
    buffers = [
        ceil_div(ceil_div(h, TILE) * ceil_div(w, TILE), bank_count) * tile_bytes[fmt]
        for fmt, h, w in tiled
    ]
    buffers.extend(ceil_div(h, bank_count) * w * 2 for h, w in rows)
    needed, available = sum(buffers), view.total_bytes_free_per_bank
    largest, contiguous = max(buffers), view.largest_contiguous_bytes_free_per_bank
    if needed > available or largest > contiguous:
        raise MemoryError(
            f"Hunyuan DRAM allocation needs {needed} bytes per bank (largest buffer {largest}), "
            f"with {available} free and {contiguous} contiguous"
        )


def _widen(x, mc=None):
    """Promote a residual tensor to float32, releasing the input when converted."""
    import ttnn

    if x.dtype == ttnn.float32:
        return x
    out = (
        ttnn.typecast(x, ttnn.float32, memory_config=mc)
        if mc is not None
        else ttnn.typecast(x, ttnn.float32)
    )
    ttnn.deallocate(x)
    return out


def _norm(x, weight, eps, *, mc=None):
    """Apply RMSNorm to a float32 or bfloat16 residual stream, returning bfloat16."""
    import ttnn

    if (
        kernels.enabled()
        and x.dtype == ttnn.float32
        and x.shape[-2] == 1
        and math.prod(tuple(x.shape)[:-1]) == 1
        and not x.is_sharded()
        and x.layout == ttnn.TILE_LAYOUT
    ):
        fr = kernels.fast_rmsnorm_mod()
        if fr is not None:
            return fr.rms_norm(x, weight, eps, memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
    if x.dtype == ttnn.float32:
        narrow = (
            ttnn.typecast(x, ttnn.bfloat16, memory_config=mc)
            if mc is not None
            else ttnn.typecast(x, ttnn.bfloat16)
        )
        out = (
            ops.rms_norm(narrow, weight, eps, mc)
            if mc is not None
            else ops.rms_norm(narrow, weight, eps)
        )
        ttnn.deallocate(narrow)
        return out
    return ops.rms_norm(x, weight, eps, mc) if mc is not None else ops.rms_norm(x, weight, eps)


class HunyuanLayer(Qwen3Layer):
    """Q/K normalization after rotation and FP32 residuals on the shared Qwen3 decoder."""

    _pack_options = MappingProxyType({})
    _qk_norm_names = _QK_NORMS
    _norm_after_rope = True

    def _input_norm(self, x):
        import ttnn

        mc = ttnn.L1_MEMORY_CONFIG if (x.shape[-2] == 1 and kernels.enabled()) else None
        return _norm(x, self.attn_norm, self.model.cfg.eps, mc=mc)

    def _rest(self, x, o, *, next_norm=None):
        """Accumulate the attention and MLP residual updates in float32."""
        import ttnn

        c = self.model.cfg
        n = x.shape[-2]
        use_l1 = n == 1 and kernels.enabled()
        mc = ttnn.L1_MEMORY_CONFIG if use_l1 else None
        y = (
            ops.linear(o, self.wo, ops.fidelity_for(self.o_fmt), mc)
            if use_l1
            else ops.linear(o, self.wo, ops.fidelity_for(self.o_fmt))
        )
        y = ops.rows(ops.scale(y, c.residual_multiplier), n)
        ttnn.deallocate(o)
        if self.attn_scale is not None:
            y = (
                ttnn.multiply(y, self.attn_scale, memory_config=mc)
                if use_l1
                else ttnn.multiply(y, self.attn_scale)
            )
        x32, y32 = _widen(x, mc), _widen(y, mc)
        s = ttnn.add(x32, y32, memory_config=mc) if use_l1 else ttnn.add(x32, y32)
        ttnn.deallocate(y32)
        ttnn.deallocate(x32)
        h = _norm(s, self.mlp_norm, c.eps, mc=mc)
        m_raw = self.mlp(h, mc=mc) if use_l1 else self.mlp(h)
        m = ops.rows(ops.scale(m_raw, c.residual_multiplier), n)
        ttnn.deallocate(h)
        if self.mlp_scale is not None:
            m = (
                ttnn.multiply(m, self.mlp_scale, memory_config=mc)
                if use_l1
                else ttnn.multiply(m, self.mlp_scale)
            )
        m32 = _widen(m, mc)
        out = ttnn.add(s, m32, memory_config=mc) if use_l1 else ttnn.add(s, m32)
        ttnn.deallocate(m32)
        ttnn.deallocate(s)
        return out


class Hunyuan(Qwen3):
    """One sequence and one chip, with a capacity check for the selected weights and cache."""

    _layer_type = HunyuanLayer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        c = HunyuanConfig(export.text_config)
        if c.max_positions is not None and max_seq > c.max_positions:
            raise ValueError(f"max_seq {max_seq} exceeds max_position_embeddings {c.max_positions}")
        if max_seq <= 0 or max_seq % TILE:
            raise ValueError(f"max_seq {max_seq} is not a positive multiple of {TILE}")
        hardware = device_info(device)
        if c.dim >= 5120 and hardware.arch != "blackhole":
            raise NotImplementedError(f"Hunyuan hidden_size {c.dim} requires Blackhole")
        ids = range(c.layers) if layers is None else tuple(layers)
        _check_dram(device, hardware.dram_banks, *_hunyuan_layout(export, c, ids, head, max_seq))
        self._load(export, device, max_seq, ids, head, trace, c, inv=c.inv_freq())

    def _load_head(self):
        ex = self.export
        return ops.matrix(self.device, ex.get(ex.embed_name), "bf16", kernel=False), None

    def _norm_final(self, x):
        return _norm(x, self.final_norm, self.cfg.eps)

    def _head_top1(self, h):
        """Select from the logical vocabulary width of the tiled head output."""
        import ttnn

        logits = ops.linear(h, self.head, ops.fidelity_for(self.export.head_format))
        rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        top = ttnn.argmax(rm, dim=3)
        ttnn.deallocate(rm)
        return top
