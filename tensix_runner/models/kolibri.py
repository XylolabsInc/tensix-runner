# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Kolibri-1.1 (Bienenelfe-1.1, `model_type` `kolibri1_1` or `bienenelfe1_1`).

A mixture-of-experts model with 384 experts, grouped-query attention, and four norms per layer.
Three kinds of layers share one KV cache class (`kv.PagedKV`): sliding-window layers with RoPE, and
indexed layers without positions, some of which use the keys and values of an earlier layer.

- Attention, routing (`sigmoid_logit_add`), experts, norms and the choice of the token run on the
  chips. BFP8 and BFP4 experts load, also mixed by layer, on 1, 2 or 4 Blackhole chips.
- Up to `dense_limit = index_topk + index_num_local_tokens + index_num_sink_tokens` tokens (2,184)
  the indexed layers attend to every earlier token, so they run as dense causal attention. Longer
  contexts are refused; the largest `max_seq` in whole tiles is 2,176.
- The keys and values of the indexed layers are rounded to NVFP4 before they enter the cache, as
  the model was trained.
"""

from __future__ import annotations

import os
from math import ceil

import torch

from .. import kernels, ops
from ..device import chips, info, planned_decode, worker_grid
from ..export import ExportError
from ..kv import PagedKV
from . import minicpm5_moe as moe
from .minicpm5 import MiniCPM5
from .qwen3 import TILE, Qwen3
from .qwen3 import Config as Qwen3Config

MODEL_TYPES = ("kolibri1_1", "bienenelfe1_1")
SLIDING = "sliding_attention"
SPARSE_LAYER_TYPES = ("indexed_attention", "full_attention")
GLU = moe.GLU
TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
LAYER_NORMS = (
    "input_layernorm",
    "post_attn_norm",
    "post_attention_layernorm",
    "post_ffn_norm",
)
COMPACT_EXPERTS = tuple(f"mlp.experts.{proj}" for proj in GLU)
# E2M1 thresholds over the block's scale, whether a tie goes up (to the even code), and the step up.
E2M1 = (
    (0.25, False, 0.5),
    (0.75, True, 0.5),
    (1.25, False, 0.5),
    (1.75, True, 0.5),
    (2.5, False, 1.0),
    (3.5, True, 1.0),
    (5.0, False, 2.0),
)


def nvfp4_round(x):
    """bf16 rows rounded to NVFP4 and back, as transformers' `nvfp4_fake_quantize`: E2M1 values with one
    E4M3 scale per 16 consecutive values of the last dimension, ties to even. Every value compared or
    returned is exact in bf16; only the scale, the largest magnitude / 6, is rounded in fp32."""
    import ttnn

    shape = list(x.shape)
    blocks = ttnn.reshape(x, (1, 1, torch.Size(shape).numel() // 16, 16))
    size = ttnn.abs(blocks)
    top = ttnn.typecast(ttnn.max(size, dim=-1, keepdim=True), ttnn.float32)
    top = ttnn.clamp(ttnn.multiply(top, 1 / 6), min=2.0**-9, max=448.0)
    # Four significant bits by Veltkamp's splitting; below 2^-6 E4M3 has steps of 2^-9.
    wide = ttnn.multiply(top, 2.0**20 + 1)
    normal = ttnn.subtract(wide, ttnn.subtract(wide, top))
    small = ttnn.subtract(ttnn.add(top, 24576.0), 24576.0)
    scale = ttnn.typecast(ttnn.where(ttnn.lt(top, 2.0**-6), small, normal), ttnn.bfloat16)
    code = None
    for limit, tie_up, step in E2M1:
        above = (ttnn.ge if tie_up else ttnn.gt)(size, ttnn.multiply(scale, limit))
        above = ttnn.multiply(above, step)
        code = above if code is None else ttnn.add(code, above)
    y = ttnn.multiply(code, scale)
    return ttnn.reshape(ttnn.where(ttnn.lt(blocks, 0.0), ttnn.neg(y), y), shape)


def complete_formats(formats, tc):
    """Expand compact `mlp.experts.{gate,up,down}_proj` manifest entries per expert."""
    num_experts = tc.get("num_experts")
    if type(num_experts) is not int or num_experts <= 0:
        return formats
    out = {}
    for (layer, proj), fmt in formats.items():
        if proj in COMPACT_EXPERTS:
            suffix = proj.removeprefix("mlp.experts.")
            for e in range(num_experts):
                out[(layer, f"mlp.experts.{e}.{suffix}")] = fmt
        else:
            out[(layer, proj)] = fmt
    return out


class Config(Qwen3Config):
    """The configuration of Kolibri-1.1 (Bienenelfe-1.1), checked for what this loader supports."""

    def __init__(self, tc):
        mt = tc.get("model_type")
        if mt is not None and mt not in MODEL_TYPES:
            raise NotImplementedError(f"kolibri1_1: unsupported model_type {mt!r}")
        for key, value in (
            ("hidden_act", "silu"),
            ("attention_bias", False),
            ("tie_word_embeddings", False),
            ("use_sliding_window", True),
        ):
            if tc.get(key, value) != value:
                raise NotImplementedError(f"kolibri1_1: {key}={tc[key]!r}, expected {value!r}")
        rope = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        if not isinstance(rope, dict) or rope.get("rope_type", rope.get("type", "default")) not in (
            "default",
            None,
        ):
            raise NotImplementedError(f"kolibri1_1: unsupported RoPE config {rope!r}")
        if rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1)) != 1:
            raise NotImplementedError("kolibri1_1: partial rotary embeddings are unsupported")

        super().__init__(tc)
        self.theta = float(rope.get("rope_theta", tc.get("rope_theta", 10000.0)))
        self.pad_id = int(tc.get("pad_token_id") or 0)
        self.window = tc.get("sliding_window", 513)
        if type(self.window) is not int or self.window < 1:
            raise NotImplementedError(f"kolibri1_1: sliding_window={self.window!r}")

        types = tc.get("layer_types")
        if not isinstance(types, list) or len(types) != self.layers:
            raise ExportError(f"kolibri1_1: layer_types must name all {self.layers} layers")
        allowed_types = {SLIDING, *SPARSE_LAYER_TYPES}
        if set(types) - allowed_types:
            raise NotImplementedError(f"kolibri1_1: unsupported layer_types {sorted(set(types))}")
        self.layer_types = list(types)

        kv_sources = tc.get("kv_source_layers")
        if not isinstance(kv_sources, list) or len(kv_sources) != self.layers:
            raise ExportError(f"kolibri1_1: kv_source_layers must have {self.layers} entries")
        for i, src in enumerate(kv_sources):
            if type(src) is not int or not 0 <= src <= i:
                raise ExportError(f"kolibri1_1: invalid kv_source_layers[{i}]={src!r}")
            if kv_sources[src] != src:
                raise ExportError(
                    f"kolibri1_1: kv_source_layers[{i}]={src} points to a non-owning layer"
                )
            if src != i and not (self.is_sparse_attn(i) and self.is_sparse_attn(src)):
                raise ExportError(
                    f"kolibri1_1: KV sharing ({i} -> {src}) is only valid between sparse layers"
                )
        self.kv_sources = list(kv_sources)

        sparse_attn_layers = [i for i in range(self.layers) if self.is_sparse_attn(i)]
        index_layers = tc.get("index_layers")
        if (
            sparse_attn_layers
            and index_layers is not None
            and (
                not isinstance(index_layers, list)
                or not index_layers
                or any(type(x) is not int for x in index_layers)
                or sorted(set(index_layers)) != index_layers
                or not set(index_layers) <= set(sparse_attn_layers)
                or index_layers[0] != sparse_attn_layers[0]
            )
        ):
            raise ExportError(
                f"kolibri1_1: index_layers {index_layers!r} must be ascending sparse layers "
                f"starting at {sparse_attn_layers[0]}"
            )
        self.index_layers = list(index_layers or ())

        self.index_topk = int(tc.get("index_topk", 2048))
        self.index_pool_size = int(tc.get("index_pool_size", 16384))
        self.index_compression = int(tc.get("index_compression", 16))
        self.index_num_local_tokens = int(tc.get("index_num_local_tokens", 128))
        self.index_num_sink_tokens = int(tc.get("index_num_sink_tokens", 8))
        if (
            self.index_topk <= 0
            or self.index_num_local_tokens < 0
            or self.index_num_sink_tokens < 0
        ):
            raise ExportError("kolibri1_1: invalid index attention token counts")
        self.dense_limit = (
            self.index_topk + self.index_num_local_tokens + self.index_num_sink_tokens
        )

        self.mlp_only = set(tc.get("mlp_only_layers") or ())
        self.dense = tc.get("mlp_only_intermediate_size", tc.get("intermediate_size"))
        self.experts = tc.get("num_experts", 384)
        self.k = tc.get("num_experts_per_tok", 6)
        self.expert = tc.get("moe_intermediate_size", 512)
        self.shared = tc.get("shared_expert_intermediate_size", 512)
        self.norm = tc.get("norm_topk_prob", False)
        if type(self.norm) is not bool:
            raise NotImplementedError(f"kolibri1_1: norm_topk_prob={self.norm!r}")
        self.scale = 1.0
        self.groups = None
        self.round_kv = bool(tc.get("kv_cache_qat", True))

        widths = {
            "hidden_size": self.dim,
            "head_dim": self.head_dim,
            "moe_intermediate_size": self.expert,
            "shared_expert_intermediate_size": self.shared,
            "num_experts": self.experts,
        }
        if self.mlp_only:
            widths["mlp_only_intermediate_size"] = self.dense
        for key, value in widths.items():
            if type(value) is not int or value < TILE or value % TILE:
                raise NotImplementedError(f"kolibri1_1: {key}={value!r}, not a multiple of 32")
        if self.heads % self.kv_heads:
            raise NotImplementedError("kolibri1_1: num_attention_heads must divide by kv heads")
        if type(self.k) is not int or not 1 <= self.k <= min(16, self.experts):
            raise NotImplementedError(f"kolibri1_1: num_experts_per_tok={self.k!r}, 1 to 16")
        if self.heads // self.kv_heads > TILE:
            raise NotImplementedError("kolibri1_1: more than 32 query heads per kv head")

    def is_sparse_attn(self, i):
        return self.layer_types[i] in SPARSE_LAYER_TYPES

    def is_dense_mlp(self, i):
        return i in self.mlp_only

    def kv_source(self, i):
        return self.kv_sources[i]

    def check_max_seq(self, max_seq):
        """Refuse non-tile-aligned contexts and contexts past the dense indexed-attention limit."""
        if type(max_seq) is not int or max_seq <= 0 or max_seq % TILE:
            raise ValueError(f"max_seq {max_seq!r} must be a positive multiple of {TILE}")
        if max_seq > self.dense_limit:
            raise NotImplementedError(
                f"Kolibri-1.1 runs with a max_seq of up to {self.dense_limit // TILE * TILE} "
                f"tokens, prompt and answer together, got {max_seq}."
            )
        if self.max_positions is not None and max_seq > self.max_positions:
            raise ValueError(
                f"max_seq {max_seq} exceeds max_position_embeddings {self.max_positions}"
            )


def layer_shapes(c, i):
    """{name: (shape, stored dtype)} for layer i, relative to `{prefix}layers.{i}.`."""
    h, q, kv = c.dim, c.heads * c.head_dim, c.kv_heads * c.head_dim
    out = {f"{norm}.weight": ((h,), None) for norm in LAYER_NORMS}
    out["self_attn.q_proj.weight"] = ((q, h), "BF16")
    out["self_attn.o_proj.weight"] = ((h, q), "BF16")
    out["self_attn.q_norm.weight"] = ((c.head_dim,), None)
    if c.kv_source(i) == i:
        out["self_attn.k_proj.weight"] = ((kv, h), "BF16")
        out["self_attn.v_proj.weight"] = ((kv, h), "BF16")
        out["self_attn.k_norm.weight"] = ((c.head_dim,), None)

    def glu(prefix, width):
        for proj in GLU:
            shape = (h, width) if proj == "down_proj" else (width, h)
            out[f"{prefix}.{proj}.weight"] = (shape, "BF16")

    if c.is_dense_mlp(i):
        glu("mlp", c.dense)
        return out
    out["mlp.gate.weight"] = ((c.experts, h), "BF16")
    out["moe.router.expert_bias"] = ((c.experts,), "F32")
    glu("mlp.shared_experts", c.shared)
    for e in range(c.experts):
        glu(f"mlp.experts.{e}", c.expert)
    return out


def projections(c, i):
    """Quantized matrix names (without `.weight`) that quant4.json must declare for layer i."""
    return [
        name.removesuffix(".weight")
        for name, (shape, _) in layer_shapes(c, i).items()
        if len(shape) == 2 and name != "mlp.gate.weight"
    ]


def validate(export, c, layers, head):
    """Check selected tensors' shapes, dtypes, and manifest formats before allocating on device."""
    from safetensors import SafetensorError

    layer_set = set(layers)

    def check(name, shape, dtype):
        if name not in export.weight_map:
            raise ExportError(f"missing tensor {name}")
        try:
            part = export.part(name)
            got, stored = tuple(part.get_shape()), part.get_dtype()
        except (OSError, SafetensorError) as err:
            raise ExportError(f"{name}: {err}") from err
        if got != shape or (dtype is not None and stored != dtype):
            raise ExportError(f"{name}: expected {shape} {dtype or ''}, found {got} {stored}")

    for i in layers:
        if not 0 <= i < c.layers:
            raise ValueError(f"kolibri1_1: layer {i} outside 0..{c.layers - 1}")
        src = c.kv_source(i)
        if src != i and src not in layer_set:
            raise ValueError(
                f"kolibri1_1: layer {i} borrows KV from layer {src}, which is not in layers"
            )
        prefix = f"{export.prefix}layers.{i}."
        shapes = layer_shapes(c, i)
        for name, (shape, dtype) in shapes.items():
            check(prefix + name, shape, dtype)
        expected = {prefix + name for name in shapes}
        extra = sorted(n for n in export.weight_map if n.startswith(prefix) and n not in expected)
        if extra:
            if extra[0].endswith(".bias"):
                raise NotImplementedError(f"{extra[0]}: projection biases are unsupported")
            raise ExportError(f"{extra[0]}: unexpected tensor")
        wanted = set(projections(c, i))
        listed = {proj for layer, proj in export.formats if layer == i}
        if missing := wanted - listed:
            raise ExportError(f"layer {i} {min(missing)}: no format in quant4.json")
        if unknown := listed - wanted:
            raise ExportError(f"layer {i} {min(unknown)}: not a projection of this layer")
        if src == i:
            qkv = {export.formats[(i, f"self_attn.{n}_proj")] for n in ("q", "k", "v")}
            if len(qkv) != 1:
                raise NotImplementedError(f"layer {i}: q, k and v in different formats {qkv}")
        if not c.is_dense_mlp(i):
            for proj in GLU:
                moe.expert_format(export, i, proj, c)
    if head:
        if export.head_name != "lm_head.weight":
            raise ExportError(
                f"kolibri1_1: expected the untied lm_head.weight, not {export.head_name}"
            )
        check(export.head_name, (c.vocab, c.dim), "BF16")
        check(export.embed_name, (c.vocab, c.dim), "BF16")
        check(f"{export.prefix}norm.weight", (c.dim,), None)
        _ = export.head_format


def dram_plan(c, fmt, layers, head, max_seq, banks, *, n_chips=1, use_kernels=False):
    """(resident bytes/bank, peak scratch bytes/bank, largest alloc/bank) per chip on a 1 x n_chips mesh."""
    sizes = []

    def pages(count, size):
        sizes.append(ceil(count / banks) * size)

    def tiles(rows, cols, f):
        pages(ceil(rows / TILE) * ceil(cols / TILE), TILE_BYTES[f])

    def shard_dim(width):
        if n_chips > 1 and width % (TILE * n_chips) == 0:
            return width // n_chips
        return width

    seq = ceil(max_seq / TILE) * TILE
    plan = ops.tp_head_plan(c.heads, c.kv_heads, c.head_dim, n_chips)
    lh = plan[0] if plan is not None else c.heads
    lkv = plan[1] if plan is not None else c.kv_heads
    q_loc, kv_loc = lh * c.head_dim, lkv * c.head_dim

    for i in layers:
        qf = fmt(i, "self_attn.q_proj")
        owns_kv = c.kv_source(i) == i
        tiles(c.dim, q_loc + (2 * kv_loc if owns_kv else 0), qf)
        tiles(q_loc, c.dim, fmt(i, "self_attn.o_proj"))
        pages(4, c.dim * 2)  # 4 layer norms
        pages(2 if owns_kv else 1, c.head_dim * 2)  # q_norm (+ k_norm if owns_kv)
        if owns_kv:
            for _ in range(2):  # K and V paged cache: [blocks, lkv, 32, head_dim]
                pages((seq // TILE) * lkv * (c.head_dim // TILE), 2048)
            pages(1, ceil((seq // TILE) * 4 / 64) * 64)
        if c.is_dense_mlp(i):
            d_loc = shard_dim(c.dense)
            for proj in GLU:
                rows, cols = (d_loc, c.dim) if proj == "down_proj" else (c.dim, d_loc)
                tiles(rows, cols, fmt(i, f"mlp.{proj}"))
            continue
        tiles(c.dim, c.experts, "bf16")  # replicated router
        pages(1, ceil(c.experts / TILE) * 4096)  # replicated float32 bias
        s_loc = shard_dim(c.shared)
        for proj in GLU:
            rows, cols = (s_loc, c.dim) if proj == "down_proj" else (c.dim, s_loc)
            tiles(rows, cols, fmt(i, f"mlp.shared_experts.{proj}"))
        e_loc = shard_dim(c.expert)
        exp_fmts = {fmt(i, f"mlp.experts.0.{proj}") for proj in GLU}
        if use_kernels and len(exp_fmts) == 1 and next(iter(exp_fmts)) in ("bfp4", "bfp8"):
            # moe8._pack_host stripes each expert's I_loc/32 gate/up tile pairs across banks via
            # gu_pairs(e, b, banks, it) with variable per-expert byte offsets in gu_table (zero
            # padding when it < banks: banks with 0 pairs for an expert store 0 bytes).
            tb = TILE_BYTES[next(iter(exp_fmts))]
            ht, it = c.dim // TILE, e_loc // TILE
            whole, extra = divmod(it, banks)
            cycles, rest = divmod(c.experts, banks)
            pairs = whole * c.experts + cycles * extra + min(rest, extra)
            gu_bytes = ceil(2 * ht * pairs * tb / 64) * 64
            dn_bytes = c.experts * it * ceil(ht / banks) * tb
            if n_chips > 1:
                for raw in (gu_bytes, dn_bytes):
                    page_w = 16384 if raw >= 16384 else 64
                    sizes.append(ceil(raw / page_w) * page_w)
            else:
                sizes.extend([gu_bytes, dn_bytes])
            pages(c.experts, 64)  # gu_table: [E, 16] uint32 offsets interleaved across banks
        else:
            for proj in GLU:
                rows, cols = (e_loc, c.dim) if proj == "down_proj" else (c.dim, e_loc)
                pages(
                    c.experts * (rows // TILE) * (cols // TILE),
                    TILE_BYTES[fmt(i, f"mlp.experts.0.{proj}")],
                )
        if not use_kernels:
            pages(ceil(c.experts / TILE), 4096)  # StockExperts numbers vector

    if layers:
        for _ in range(4):  # RoPE cos/sin tiled and row-major
            pages(seq * c.head_dim // 1024, 2048)
    if head:
        pages(c.vocab, c.dim * 2)  # replicated embedding
        tiles(c.dim, shard_dim(c.vocab), fmt(None, "lm_head"))
        pages(1, c.dim * 2)  # final norm

    # Peak scratch across phases (chunked up to seq rows).
    stream = [seq * c.dim * 2] * 4
    phases = [stream + [seq * w * 2 for w in (q_loc + 2 * kv_loc, q_loc, q_loc, 2 * kv_loc)]]
    if any(c.is_dense_mlp(i) for i in layers):
        d_loc = shard_dim(c.dense)
        phases.append(stream + [seq * d_loc * 2] * 3)
    if any(not c.is_dense_mlp(i) for i in layers):
        s_loc = shard_dim(c.shared)
        e_loc = shard_dim(c.expert)
        if use_kernels:
            u = min(c.experts, TILE * c.k)
            routed = [TILE * u * e_loc * 2, TILE * c.experts * 4, seq * s_loc * 2]
        else:
            routed = [TILE * c.experts * e_loc * 2] * 3 + [TILE * c.experts * c.dim * 2]
            routed += [TILE * c.experts * c.dim * 4] * 2 + [seq * s_loc * 2] * 3
        phases.append(stream + routed)
    if head:
        v_loc = shard_dim(c.vocab)
        phases.append(stream + [TILE * v_loc * 2] * 2 + [TILE * v_loc * 4] * 2)
    peak = 0
    largest = max(sizes, default=0)
    for phase in phases:
        per_bank = [ceil(n / (4096 * banks)) * 4096 for n in phase]
        peak = max(peak, sum(per_bank))
        largest = max(largest, *per_bank)
    return sum(sizes), peak, largest


def export_format(export):
    def fmt(layer, proj):
        return export.head_format if layer is None else export.formats[(layer, proj)]

    return fmt


def require_capacity(device, export, c, layers, head, max_seq):
    """Refuse before weight upload if per-chip DRAM cannot hold the resident weights + scratch."""
    import ttnn

    n_chips = chips(device)
    banks = info(device).dram_banks
    use_kernels = kernels.enabled()
    resident, peak, block = dram_plan(
        c,
        export_format(export),
        layers,
        head,
        max_seq,
        banks,
        n_chips=n_chips,
        use_kernels=use_kernels,
    )
    view_fn = getattr(ttnn, "get_memory_view", None)
    if view_fn is None:
        return
    try:
        view = view_fn(device, ttnn.BufferType.DRAM)
    except (TypeError, RuntimeError):
        sub = device.get_devices()[0] if hasattr(device, "get_devices") else None
        if sub is None:
            return
        view = view_fn(sub, ttnn.BufferType.DRAM)
    free, largest = view.total_bytes_free_per_bank, view.largest_contiguous_bytes_free_per_bank
    if resident + peak > free or block > largest:
        raise ValueError(
            f"kolibri1_1: {len(layers)} layers on {n_chips} chip(s), head={head}, "
            f"max_seq={max_seq} need {(resident + peak) * banks:,} DRAM bytes/chip, "
            f"{free * banks:,} free across {banks} banks "
            f"(largest allocation {block:,} bytes/bank, {largest:,} contiguous)"
        )


def stock_sigmoid_logit_add_route(logits, bias, c):
    """On-device `sigmoid_logit_add` routing using stock TT-NN ops:
    top-k on `logits + bias` (ties to lower id), weights = unbiased `sigmoid(logits)`.
    """
    import ttnn

    scores = ttnn.add(logits, bias)
    _, ids = ttnn.topk(scores, c.k, dim=-1, stable=True)
    ttnn.deallocate(scores)
    chosen_logits = ttnn.gather(logits, 3, ids)
    w = ttnn.sigmoid(chosen_logits)
    ttnn.deallocate(chosen_logits)
    if c.norm:
        total = ttnn.add(ttnn.sum(w, dim=3, keepdim=True), 1e-20)
        w = ttnn.div(w, total)
        ttnn.deallocate(total)
    return ids, w


class KolibriKernelExperts(moe.KernelExperts):
    """Routed experts packed via glm47_moe.pack_experts (BFP8/BFP4, 1/2/4 chips TP along I)
    with `sigmoid_logit_add` routing via moe8.route."""

    def __init__(self, model, layer, bias):
        super().__init__(model, layer, bias)
        self.fast = None
        if (
            isinstance(self.pack, dict)
            and not self.pack.get("kblock", False)
            and not self.pack.get("dn8", False)
            and not self.pack.get("gu_bias", False)
            and 1 <= self.cfg.k <= 16
        ):
            try:
                from moe import moe_fast
            except ImportError:
                return
            if hasattr(moe_fast, "gate_up_fast") and hasattr(moe_fast, "down_fast"):
                self.fast = moe_fast

    def route(self, logits):
        import ttnn

        c, rows = self.cfg, logits.shape[-2]
        mc = (
            getattr(ttnn, "L1_MEMORY_CONFIG", ttnn.DRAM_MEMORY_CONFIG)
            if rows == 1
            else ttnn.DRAM_MEMORY_CONFIG
        )

        def slots(dtype):
            return ttnn.empty(
                [1, 1, rows, c.k],
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=mc,
            )

        ids, w = slots(ttnn.uint16), slots(ttnn.bfloat16)
        self.moe8.route(
            logits,
            ids,
            w,
            c.k,
            kind="sigmoid_logit_add",
            experts=c.experts,
            bias=self.bias,
            norm=c.norm,
            scale=c.scale,
        )
        return ids, w

    def __call__(self, x, ids, w, *, mc=None, return_local=False, dense_out=False):
        import ttnn

        c, rows = self.cfg, x.shape[-2]
        mesh_tp = bool(isinstance(self.pack, dict) and self.pack.get("mesh_tp", False))
        if dense_out and not (rows == 1 and mesh_tp and return_local and self.fast is not None):
            raise ValueError("packed expert output requires a local fast TP decode row")
        options = {"fidelity": "hifi4", "memory_config": ttnn.DRAM_MEMORY_CONFIG}
        if rows == 1:
            mf = self.fast
            if mf is not None:
                kt = self.pack["H"] // TILE
                it = self.pack["I"] // TILE
                kw_gu = max(v for v in (8, 4, 2, 1) if kt % v == 0)
                kw_dn = max(v for v in (8, 4, 2, 1) if it % v == 0)
                g_grid = worker_grid(self.device)
                max_cpb = max(1, (g_grid.x * g_grid.y) // self.pack["banks"])
                if g_grid.x * g_grid.y >= 100 and c.k >= 4:
                    max_units = -(-c.k // max_cpb)
                    cpb_gu = -(-c.k // max_units)
                else:
                    cpb_gu = self.pack["cpb"]
                g_cnt = self.moe8.gu_groups(it, self.pack["banks"])[0]
                fast_fid = "hifi4" if getattr(self, "fmt", "bfp8") == "bfp8" else "hifi3"
                h = mf.gate_up_fast(
                    x,
                    self.pack,
                    ids,
                    w,
                    c.k,
                    cpb=cpb_gu,
                    kw=kw_gu,
                    ring=1,
                    fidelity=fast_fid,
                    act="silu",
                    compact=(g_cnt == 1),
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
                out_mc = (
                    ttnn.L1_MEMORY_CONFIG
                    if mesh_tp
                    else (mc if mc is not None else ttnn.DRAM_MEMORY_CONFIG)
                )
                out = mf.down_fast(
                    h,
                    self.pack,
                    ids,
                    c.k,
                    kw=kw_dn,
                    ring=2,
                    fidelity=fast_fid,
                    compact=True,
                    memory_config=out_mc,
                    dense_out=dense_out,
                )
                ttnn.deallocate(h)
                if mesh_tp:
                    if return_local:
                        return out if dense_out else ops.rows(out, 1)
                    return ops.all_reduce_fast(ops.rows(out, 1), mc=mc or ttnn.L1_MEMORY_CONFIG)
                return out
            h = self.moe8.gate_up(x, self.pack, ids, w, c.k, act="silu", **options)
            out = self.moe8.down(h, self.pack, ids, c.k, **options)
            ttnn.deallocate(h)
            if mesh_tp:
                if return_local:
                    return ops.rows(out, 1)
                return ops.all_reduce_fast(ops.rows(out, 1), mc=mc or ttnn.DRAM_MEMORY_CONFIG)
            return out
        h = self.moe8.gate_up_rows(x, self.pack, ids, w, c.k, rows, act="silu", **options)
        out = self.moe8.down_rows(h, self.pack, ids, c.k, rows, **options)
        ttnn.deallocate(h)
        return ops.all_reduce_fast(out, mc=ttnn.DRAM_MEMORY_CONFIG) if mesh_tp else out


class KolibriSparseMLP:
    """Kolibri-1.1 sparse MoE block: sigmoid_logit_add router + 384 routed experts + 1 shared expert."""

    def __init__(self, model, layer):
        import ttnn

        c, ex, dev = model.cfg, model.export, model.device
        self.cfg, self.device = c, dev
        lp = f"{ex.prefix}layers.{layer}."
        fast_router = bool(kernels.enabled() and kernels.fast_linear_mod() is not None)
        router_w = ex.get(lp + "mlp.gate.weight")
        # Replicate router and float32 expert bias across all mesh chips.
        if chips(dev) > 1 and not fast_router:
            self.router = ttnn.as_tensor(
                router_w.T.contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
            )
        else:
            self.router = ops.matrix(dev, router_w, "bf16", kernel=fast_router, mesh_axis="none")
        del router_w
        bias = ex.get(lp + "moe.router.expert_bias").float().reshape(1, 1, 1, c.experts)
        self.bias = ttnn.as_tensor(
            bias,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        s = f"{lp}mlp.shared_experts."
        self.shared = ops.SwiGLU(
            dev,
            *(ex.get(s + proj + ".weight") for proj in GLU),
            [ex.formats[(layer, f"mlp.shared_experts.{proj}")] for proj in GLU],
        )
        if moe.uses_kernels(ex, layer, c):
            self.experts, self.kernel = KolibriKernelExperts(model, layer, self.bias), True
        else:
            self.experts, self.kernel = moe.StockExperts(model, layer), False

    def logits(self, x):
        if self.kernel and x.shape[-2] == 1 and isinstance(self.router, kernels.Weight):
            import ttnn

            return self.router(x, "hifi4", ttnn.L1_MEMORY_CONFIG, out32=True)
        return moe.router_logits(x, self.router, self.cfg)

    def select(self, x):
        """Device routing returning (ids [1, 1, R, k], weights [1, 1, R, k])."""
        logits = ops.rows(self.logits(x), x.shape[-2])
        if self.kernel:
            return self.experts.route(logits)
        return stock_sigmoid_logit_add_route(logits, self.bias, self.cfg)

    def _routed(self, x, *, mc=None):
        ids, w = self.select(x)
        if self.kernel:
            return self.experts(x, ids, w, mc=mc)
        return self.experts(x, ids, w)

    def __call__(self, x, *, mc=None):
        """Run routed experts + ungated shared expert (pre-post_ffn_norm)."""
        import ttnn

        n, width = x.shape[-2], x.shape[-1]
        mesh_tp = bool(
            self.kernel
            and isinstance(self.experts.pack, dict)
            and self.experts.pack.get("mesh_tp", False)
        )
        # Both fast writers pack tile t's row zero into row t % 32 of tile t // 32.
        # Keep the local BF16 add before the cross-chip sum, even when packed.
        if n == 1 and mesh_tp and self.shared.can_call_local_row():
            l1 = ttnn.L1_MEMORY_CONFIG
            down = self.shared.down
            frn = kernels.fast_rmsnorm_mod()
            packed = (
                mc == l1
                and self.experts.fast is not None
                and getattr(down, "_fast", None) is not None
                and down._fast.get("mesh_chips") == 2
                and width == down.n == self.experts.pack["H"]
                and width % TILE == 0
                and hasattr(frn, "reduce2_unpack")
                and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
            )
            if packed:
                sh_loc = self.shared(x, mc=l1, reduce=False, dense_out=True)
            else:
                sh_loc = ops.rows(self.shared.call_local(x, mc=l1), 1)
            ids, w = self.select(x)
            rt_loc = self.experts(x, ids, w, mc=l1, return_local=True, dense_out=packed)
            ttnn.deallocate(ids)
            ttnn.deallocate(w)
            y_loc = ttnn.add(sh_loc, rt_loc, memory_config=l1)
            ttnn.deallocate(sh_loc)
            ttnn.deallocate(rt_loc)
            if packed:
                y_all = ops.all_gather(y_loc, dim=3, memory_config=l1, **ops._ccl_kwargs(ttnn))
                ttnn.deallocate(y_loc)
                y = frn.reduce2_unpack(y_all, kt=width // TILE, memory_config=l1)
                ttnn.deallocate(y_all)
                return y
            return ops.all_reduce_fast(y_loc, mc=mc or l1)

        blocks = []
        for start in range(0, n, TILE):
            rows = min(TILE, n - start)
            block = x if rows == n else ttnn.slice(x, [0, 0, start, 0], [1, 1, start + rows, width])
            blocks.append(ops.rows(self._routed(block, mc=(mc if rows == 1 else None)), rows))
        routed = blocks[0] if len(blocks) == 1 else ttnn.concat(blocks, dim=2)
        shared = ops.rows(self.shared(x, mc=mc), n)
        kw = {"memory_config": mc} if mc is not None else {}
        out = ttnn.add(routed, shared, **kw)
        ttnn.deallocate(shared)
        ttnn.deallocate(routed)
        return out


class KolibriLayer:
    """Kolibri-1.1 decoder layer: 4-norm sandwich, sliding or dense-stage indexed attention,
    optional cross-layer KV sharing, and dense or sparse MoE MLP."""

    def __init__(self, model, i):
        ex, dev, c = model.export, model.device, model.cfg
        self.model, self.i = model, i
        self.is_sparse_attn = c.is_sparse_attn(i)
        self.src = c.kv_source(i)
        self.owns_kv = self.src == i
        # Trained with NVFP4 keys and values in the sparse layers; only sparse layers share them, so
        # rounding once, on the way into the cache, serves every reader.
        self.round_kv = c.round_kv and self.is_sparse_attn and self.owns_kv
        self.hd = c.head_dim
        self.scale = c.attention_scale
        self.window = None if self.is_sparse_attn else c.window
        self.rotary = not self.is_sparse_attn

        p = f"{ex.prefix}layers.{i}."

        def g(name):
            return ex.get(f"{p}{name}.weight")

        n_chips = chips(dev)
        self.attn_prep_k = None
        self.q_norm_tile = self.k_norm_tile = None
        _aprep = None
        if (
            kernels.enabled()
            and 1 <= c.heads <= 64
            and 1 <= c.kv_heads <= 32
            and self.hd % (2 * TILE) == 0
        ):
            try:
                from attention import prep as _aprep_mod

                if hasattr(_aprep_mod, "attention_prep") and hasattr(_aprep_mod, "gated_join"):
                    _aprep = _aprep_mod
            except ImportError:
                _aprep = None

        plan = (
            ops.tp_head_plan(c.heads, c.kv_heads, self.hd, n_chips)
            if (
                n_chips > 1
                and kernels.enabled()
                and kernels.fast_linear_mod() is not None
                and os.environ.get("TENSIX_MESH_HEAD_SHARD", "1") != "0"
            )
            else None
        )
        self.head_sharded = plan is not None
        if self.head_sharded:
            self.local_heads, self.local_kv_heads, self._kv_slices = plan
        else:
            self.local_heads, self.local_kv_heads, self._kv_slices = c.heads, c.kv_heads, None

        self.q_fmt = ex.formats[(i, "self_attn.q_proj")]
        if self.owns_kv:
            q_w, k_w, v_w = g("self_attn.q_proj"), g("self_attn.k_proj"), g("self_attn.v_proj")
            if self.head_sharded:
                q_chunks = q_w.chunk(n_chips, dim=0)
                k_chunks = [k_w[s0 * self.hd : s1 * self.hd] for s0, s1 in self._kv_slices]
                v_chunks = [v_w[s0 * self.hd : s1 * self.hd] for s0, s1 in self._kv_slices]
                qkv_w = torch.cat(
                    [
                        torch.cat([q_chunks[r], k_chunks[r], v_chunks[r]], dim=0)
                        for r in range(n_chips)
                    ],
                    dim=0,
                )
            else:
                qkv_w = torch.cat([q_w, k_w, v_w], dim=0)
            self.wq = ops.matrix(dev, qkv_w, self.q_fmt)
            del q_w, k_w, v_w, qkv_w
            kn_raw = g("self_attn.k_norm")
            self.k_norm = ops.norm_weight(dev, kn_raw)
            self.kv = PagedKV(dev, self.local_kv_heads, self.hd, model.max_seq)
        else:
            q_w = g("self_attn.q_proj")
            self.wq = ops.matrix(dev, q_w, self.q_fmt)
            del q_w
            kn_raw = None
            self.k_norm = None
            self.kv = None

        qn_raw = g("self_attn.q_norm")
        self.q_norm = ops.norm_weight(dev, qn_raw)
        if _aprep is not None:
            import ttnn

            self.attn_prep_k = _aprep
            self.q_norm_tile = ttnn.as_tensor(
                qn_raw.to(torch.bfloat16).reshape(1, 1, 1, self.hd).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            if kn_raw is not None:
                self.k_norm_tile = ttnn.as_tensor(
                    kn_raw.to(torch.bfloat16).reshape(1, 1, 1, self.hd).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )

        self.o_fmt = ex.formats[(i, "self_attn.o_proj")]
        o_w = g("self_attn.o_proj")
        if self.head_sharded:
            self.wo = kernels.Weight(dev, o_w, self.o_fmt, interleaved=False, mesh_axis="row")
        else:
            self.wo = ops.matrix(dev, o_w, self.o_fmt)
        del o_w

        self.norms = {name: ops.norm_weight(dev, g(name)) for name in LAYER_NORMS}
        if c.is_dense_mlp(i):
            self.mlp = ops.SwiGLU(
                dev,
                *(g(f"mlp.{proj}") for proj in GLU),
                [ex.formats[(i, f"mlp.{proj}")] for proj in GLU],
            )
        else:
            self.mlp = KolibriSparseMLP(model, i)

    def _project_qkv(self, h, mc=None):
        import ttnn

        if self.head_sharded:
            return self.wq(h, ops.fidelity_for(self.q_fmt), mc or ttnn.DRAM_MEMORY_CONFIG)
        return ops.linear(h, self.wq, ops.fidelity_for(self.q_fmt), mc)

    def _head_norm(self, x, w, decode):
        import ttnn

        eps = self.model.cfg.eps
        if not decode:
            return ops.rms_norm(x, w, eps)
        mc = x.memory_config()
        y = ops.rms_norm(
            ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG), w, eps, ttnn.L1_MEMORY_CONFIG
        )
        return ttnn.to_memory_config(y, mc)

    def _write_rounded(self, k, v, pos, users, mcs):
        """Round one step's interleaved K and V [1, users, heads or 32, head_dim] and write them."""
        import ttnn

        n = self.local_kv_heads
        both = ttnn.concat(
            [ttnn.slice(t, [0, 0, 0, 0], [1, users, n, self.hd]) for t in (k, v)], dim=2
        )
        both = nvfp4_round(both)
        rows = [
            ttnn.interleaved_to_sharded(
                ttnn.slice(both, [0, 0, a, 0], [1, users, a + n, self.hd]), mcs["heads"]
            )
            for a in (0, n)
        ]
        self.kv.update(*rows, pos, users)
        for t in rows:
            ttnn.deallocate(t)

    def prefill(self, x, cos, sin):
        """Prefill rows x [1, 1, T, dim] from position 0."""
        import ttnn

        m, c = self.model, self.model.cfg
        h = ops.rms_norm(x, self.norms["input_layernorm"], c.eps)
        qkv = self._project_qkv(h)
        ttnn.deallocate(h)

        if self.kv is not None:
            q, k, v = ops.split_qkv(qkv, self.local_heads, self.local_kv_heads)
            k = self._head_norm(k, self.k_norm, False)
            if self.rotary:
                k = ttnn.experimental.rotary_embedding_hf(k, cos, sin, is_decode_mode=False)
            if self.round_kv:
                k, v = nvfp4_round(k), nvfp4_round(v)
            self.kv.fill(k, v)
            if self.i in m.kv_consumers:
                for t in m.prefill_kv.pop(self.i, ()):
                    ttnn.deallocate(t)
                m.prefill_kv[self.i] = (k, v)
        else:
            T = qkv.shape[-2]
            q = ttnn.transpose(ttnn.reshape(qkv, (1, T, self.local_heads, self.hd)), 1, 2)
            k, v = m.prefill_kv[self.src]
        ttnn.deallocate(qkv)

        q = self._head_norm(q, self.q_norm, False)
        if self.rotary:
            q = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=False)

        a = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=self.scale,
            sliding_window_size=self.window,
            compute_kernel_config=ops.compute_config("hifi4"),
            program_config=ops.sdpa_config(m.device),
        )
        ttnn.deallocate(q)
        if self.kv is not None and self.i not in m.kv_consumers:
            ttnn.deallocate(k)
            ttnn.deallocate(v)
        elif not self.owns_kv and m.kv_last_consumer.get(self.src) == self.i:
            for t in m.prefill_kv.pop(self.src, ()):
                ttnn.deallocate(t)

        o = ops.join_heads(a)
        ttnn.deallocate(a)
        return self._rest(x, o)

    def decode(self, x, cos, sin, pos, mcs):
        """Decode single-step rows x [1, 1, users, dim] at device position `pos`."""
        import ttnn

        c = self.model.cfg
        users = mcs["users"]
        use_l1 = users == 1 and isinstance(self.wq, kernels.Weight)
        h = ops.rows(
            ops.rms_norm(
                x, self.norms["input_layernorm"], c.eps, ttnn.L1_MEMORY_CONFIG if use_l1 else None
            ),
            users,
        )

        if self.attn_prep_k is not None and users == 1:
            qkv = self._project_qkv(h, ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(h)
            cos_i = sin_i = None
            if self.rotary:
                cos_i = (
                    ttnn.sharded_to_interleaved(cos, ttnn.DRAM_MEMORY_CONFIG)
                    if cos.memory_config().is_sharded()
                    else cos
                )
                sin_i = (
                    ttnn.sharded_to_interleaved(sin, ttnn.DRAM_MEMORY_CONFIG)
                    if sin.memory_config().is_sharded()
                    else sin
                )
            cache = (
                {"k": self.kv.k, "v": self.kv.v, "pos": pos, "page_table": self.kv.table(1)}
                if self.kv is not None and not self.round_kv
                else None
            )
            lh = self.local_heads
            lkv = self.local_kv_heads if self.kv is not None else 0
            sdpa_mod = None
            try:
                from attention import sdpa_sink as _ss

                if hasattr(_ss, "paged_sdpa_sink_decode"):
                    sdpa_mod = _ss
            except ImportError:
                sdpa_mod = None
            q_mc = ttnn.L1_MEMORY_CONFIG if sdpa_mod is not None else ttnn.DRAM_MEMORY_CONFIG
            rot_dim = self.hd if self.rotary else 0
            hpc = kernels.attn_hpc(qkv.device(), lh, lkv, self.hd)
            cs = kernels.attn_col_split(qkv.device(), lh, lkv, self.hd, rotary_dim=rot_dim, hpc=hpc)
            q_dram, k, v, _ = self.attn_prep_k.attention_prep(
                ops.rows(qkv, 1),
                cos_i,
                sin_i,
                self.q_norm_tile,
                self.k_norm_tile if self.kv is not None else None,
                heads=lh,
                kv_heads=lkv,
                head_dim=self.hd,
                rotary_dim=rot_dim,
                gate="none",
                q_norm=True,
                k_norm=self.kv is not None,
                v_norm=False,
                eps=c.eps,
                memory_config=q_mc,
                cache=cache,
                heads_per_core=hpc,
                col_split=cs,
            )
            ttnn.deallocate(qkv)
            if self.round_kv:
                self._write_rounded(k, v, pos, users, mcs)
            if cos_i is not None and cos_i is not cos:
                ttnn.deallocate(cos_i)
            if sin_i is not None and sin_i is not sin:
                ttnn.deallocate(sin_i)
            kv = self.kv if self.kv is not None else self.model.layers[self.src].kv
            o_mc = (
                ttnn.L1_MEMORY_CONFIG
                if isinstance(self.wo, kernels.Weight)
                else ttnn.DRAM_MEMORY_CONFIG
            )
            if sdpa_mod is not None:
                lkv_src = (
                    self.local_kv_heads
                    if self.kv is not None
                    else self.model.layers[self.src].local_kv_heads
                )
                win = int(self.window or 0)
                g_dev = worker_grid(q_dram.device())
                max_sp = max(1, (g_dev.x * g_dev.y) // lkv_src)
                splits = min(4 if win > 0 else 16, max_sp)
                o = sdpa_mod.paged_sdpa_sink_decode(
                    q_dram,
                    kv.k,
                    kv.v,
                    pos,
                    kv.table(1),
                    heads=lh,
                    kv_heads=lkv_src,
                    head_dim=self.hd,
                    scale=self.scale,
                    sinks=None,
                    sliding_window=win,
                    splits=splits,
                    memory_config=o_mc,
                )
                ttnn.deallocate(q_dram)
            else:
                a = kv.attend(q_dram, pos, self.scale, ops.compute_config("hifi4"), 1, self.window)
                ttnn.deallocate(q_dram)
                o = self.attn_prep_k.gated_join(
                    a, None, heads=lh, head_dim=self.hd, memory_config=o_mc
                )
                ttnn.deallocate(a)
            return self._rest(x, o)

        # Stock TT-NN decode fallback.
        qkv = self._project_qkv(h, ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(h)
        w = qkv.shape[-1]
        qkv = ttnn.reshape(qkv, (1, 1, users, w), (1, 1, TILE, w))
        if self.kv is not None:
            q, k, v = ops.split_qkv(qkv, self.local_heads, self.local_kv_heads, mcs["heads"])
            ttnn.deallocate(qkv)
            k = self._head_norm(k, self.k_norm, True)
            if self.rotary:
                k = ttnn.experimental.rotary_embedding_hf(k, cos, sin, is_decode_mode=True)
            if self.round_kv:
                k, v = (ttnn.sharded_to_interleaved(t, ttnn.L1_MEMORY_CONFIG) for t in (k, v))
                self._write_rounded(k, v, pos, users, mcs)
            else:
                self.kv.update(k, v, pos, users)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            kv = self.kv
        else:
            q = ttnn.interleaved_to_sharded(
                ttnn.reshape(qkv, (1, users, self.local_heads, self.hd)), mcs["heads"]
            )
            ttnn.deallocate(qkv)
            kv = self.model.layers[self.src].kv
        q = self._head_norm(q, self.q_norm, True)
        if self.rotary:
            q = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=True)
        a = kv.attend(q, pos, self.scale, ops.compute_config("hifi4"), users, self.window)
        ttnn.deallocate(q)
        a = ttnn.to_memory_config(a, mcs["sdpa_out"])
        o = ops.join_heads(a, self.local_heads)
        ttnn.deallocate(a)
        o_mc = (
            ttnn.L1_MEMORY_CONFIG
            if (users == 1 and isinstance(self.wo, kernels.Weight))
            else ttnn.DRAM_MEMORY_CONFIG
        )
        o = ops.rows(ttnn.to_memory_config(o, o_mc), users)
        return self._rest(x, o)

    def _post_add(self, x, y, weight, mc):
        """Consume x and y, preserving BF16 rounding between the post-norm and add."""
        import ttnn

        eps = self.model.cfg.eps
        frn = kernels.fast_rmsnorm_mod() if mc is not None else None
        if (
            frn is not None
            and x.shape[-1] % TILE == 0
            and tuple(x.shape) == tuple(y.shape) == (1, 1, 1, x.shape[-1])
            and x.dtype == y.dtype == ttnn.bfloat16
            and x.layout == y.layout == ttnn.TILE_LAYOUT
            and x.memory_config() == y.memory_config() == ttnn.L1_MEMORY_CONFIG
        ):
            out = frn.rms_norm(y, weight, eps, residual=x, memory_config=mc)
            ttnn.deallocate(y)
        else:
            normed = ops.rms_norm(y, weight, eps, mc)
            ttnn.deallocate(y)
            out = ttnn.add(x, normed, **({"memory_config": mc} if mc is not None else {}))
            ttnn.deallocate(normed)
        ttnn.deallocate(x)
        return out

    def _rest(self, x, o):
        """Sandwich norm residual wiring:
        mid = x + post_attn_norm(o_proj(o))
        out = mid + post_ffn_norm(mlp(post_attention_layernorm(mid)))
        """
        import ttnn

        c = self.model.cfg
        n = x.shape[-2]
        use_l1 = n == 1 and isinstance(self.wo, kernels.Weight)
        mc = ttnn.L1_MEMORY_CONFIG if use_l1 else None

        y_attn = ops.rows(ops.linear(o, self.wo, ops.fidelity_for(self.o_fmt), mc), n)
        ttnn.deallocate(o)
        mid = self._post_add(x, y_attn, self.norms["post_attn_norm"], mc)

        h_mlp = ops.rms_norm(mid, self.norms["post_attention_layernorm"], c.eps, mc)
        y_mlp = ops.rows(self.mlp(h_mlp, mc=mc), n)
        ttnn.deallocate(h_mlp)
        return self._post_add(mid, y_mlp, self.norms["post_ffn_norm"], mc)


class Kolibri(MiniCPM5):
    """Kolibri-1.1 (Bienenelfe-1.1), with dense attention in the indexed layers."""

    _layer_type = KolibriLayer
    # logits() gathers the entire vocabulary before the FP32 argmax on each chip.
    _trace_replicated_pick = True

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        c = Config(export.text_config)
        c.check_max_seq(max_seq)
        ids = list(range(c.layers) if layers is None else sorted(set(layers)))
        validate(export, c, ids, head)
        require_capacity(device, export, c, ids, head, max_seq)

        # Track KV donors that have downstream consumers in this load.
        self.prefill_kv = {}
        self.kv_consumers = set()
        self.kv_last_consumer = {}
        for i in ids:
            src = c.kv_source(i)
            if src != i:
                self.kv_consumers.add(src)
                self.kv_last_consumer[src] = i

        Qwen3._load(self, export, device, max_seq, ids, head, trace, c, inv=c.inv_freq(max_seq))
        self._ranks = {}

    def kv_source(self, i):
        """Layer index that owns the KV cache for layer `i`."""
        return self.cfg.kv_source(i)

    def logits(self, h):
        """float32 logits of normed rows h, all-gathered across TP chips when lm_head is sharded."""
        import ttnn

        if isinstance(self.head, kernels.Weight):
            local = self.head(h, "hifi4", ttnn.DRAM_MEMORY_CONFIG, out32=True)
            if getattr(self.head, "mesh_split", False):
                out = ops.all_gather(
                    local,
                    dim=3,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    **ops._ccl_kwargs(
                        ttnn, op="all_gather", n_chips=self.n_chips, device=self.device
                    ),
                )
                ttnn.deallocate(local)
                # Keep padding rows out of the scalar argmax even if a collective exposes them.
                return ops.rows(out, 1) if h.shape[-2] == 1 and out.shape[-2] != 1 else out
            return local
        local = ttnn.linear(
            h,
            self.head,
            dtype=ttnn.float32,
            compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=self.device),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if id(self.head) in ops._COLUMN_SPLIT:
            out = ops.all_gather(
                local,
                dim=3,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                **ops._ccl_kwargs(ttnn, op="all_gather", n_chips=self.n_chips, device=self.device),
            )
            ttnn.deallocate(local)
            return out
        return local

    def prefill_layers(self, x):
        """Run all loaded layers on a prompt embedding tensor x [1, 1, T, dim]."""
        import ttnn

        self.prefill_kv.clear()
        n = x.shape[-2]
        if n > self.max_seq:
            raise ValueError(f"prompt length {n} exceeds max_seq {self.max_seq}")
        cos, sin = self.rope.prefill(0, n)
        try:
            for i in sorted(self.layers):
                x = self.layers[i].prefill(x, cos, sin)
        finally:
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
            for tensors in self.prefill_kv.values():
                for t in tensors:
                    ttnn.deallocate(t)
            self.prefill_kv.clear()
        return x

    def _decode_layers(self, x, cur, idx, users=1):
        """Run all loaded layers for one decode step at device position `(cur, idx)`."""
        import ttnn

        if (
            users == 1
            and kernels.enabled()
            and hasattr(ttnn, "to_memory_config")
            and hasattr(ttnn, "L1_MEMORY_CONFIG")
            and x.memory_config() != ttnn.L1_MEMORY_CONFIG
        ):
            x_l1 = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(x)
            x = x_l1
        mcs = self.decode_configs(users)
        # idx gathers the current RoPE rows. The paged writers and SDPA read cur
        # directly, including the moving left edge. Within check_max_seq's limit
        # the indexed selection is exactly [0, cur] (window 0 in sdpa_sink).
        cos, sin = self._decode_rotary(idx, mcs)
        try:
            for i in sorted(self.layers):
                x = self.layers[i].decode(x, cos, sin, cur, mcs)
        finally:
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
        return x

    @planned_decode
    def decode_layers(self, x, pos):
        """Run all loaded layers for a single decode step at integer position `pos`."""
        import ttnn

        if not 0 <= pos < self.max_seq:
            raise ValueError(f"decode position {pos} outside [0, {self.max_seq})")
        if self._trace is not None:
            self.release_trace()
        cur, idx = self.position(pos)
        try:
            return self._decode_layers(x, cur, idx, users=1)
        finally:
            ttnn.deallocate(cur)
            ttnn.deallocate(idx)

    def prefill(self, tokens, *, sample=None):
        """Prefill prompt tokens and return the next token id (greedy or sampled on device)."""
        if len(tokens) > self.max_seq:
            raise ValueError(f"prompt length {len(tokens)} exceeds max_seq {self.max_seq}")
        return super().prefill(tokens, sample=sample)

    @planned_decode
    def decode(self, token, pos, *, sample=None):
        """Decode one token at `pos` and return the next token id (greedy or sampled on device)."""
        if not 0 <= pos < self.max_seq:
            raise ValueError(f"decode position {pos} outside [0, {self.max_seq})")
        if not self.trace and self._trace is not None:
            self.release_trace()
        return super().decode(token, pos, sample=sample)


def load(export, device, **kw):
    """Load a Kolibri-1.1 / Bienenelfe-1.1 model onto `device`."""
    return Kolibri(export, device, **kw)
