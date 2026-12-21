# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tencent HY-V3 MoE (`hy_v3`, Hy-MT3-30B-A3B) on one chip.

Each decoder layer: RMSNorm, grouped-query attention with a per-head RMSNorm on q and k before
HF-style RoPE (Qwen3's attention), then RMSNorm and an MLP, each with its residual add. The layers
`mlp_layer_types` marks dense have a SwiGLU; the sparse ones a router over the routed experts and
one shared SwiGLU expert, whose bf16 outputs are added in bf16 (transformers' HYV3MoE with
enable_moe_fp32_combine false).

The router is MiniCPM5's (minicpm5_moe.py): float32 logits of the normed rows and the stored BF16
router, experts chosen by sigmoid(logit) + expert_bias (the top k), weighted by their uncorrected
sigmoids over the sum (plus 1e-20) times router_scaling_factor. The routed experts run through
MiniCPM5's stock sparse_matmul path at each projection's stored format (gate, up and down may
differ), or moe8 with --kernels where all three share BFP4 or BFP8.

The host validates the export and budgets DRAM before any weight moves, tokenizes, schedules and
copies token ids; the embedding, RoPE rows, every matrix, the router and its top k, the head and
its argmax run on the device."""

import math
from math import ceil

from .. import kernels, ops
from ..export import ExportError
from ..kv import PagedKV
from .minicpm5 import MiniCPM5, export_format
from .minicpm5_moe import GLU, expert_format
from .minicpm5_moe import SparseMLP as MiniCPM5SparseMLP
from .qwen3 import TILE, Qwen3Layer
from .qwen3 import Config as Qwen3Config

TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
ROUTER = "mlp.router.gate"
BIAS = "mlp.expert_bias"
SHARED = "shared_mlp"


class Config(Qwen3Config):
    """The HY-V3 text config, refused where it leaves what this runner implements."""

    def __init__(self, tc):
        # transformers' HYV3 always routes by sigmoid with the expert bias and normalized weights
        # and always has q/k norms, so those keys may only confirm it; an absent key means
        # transformers' default.
        for key, value in (
            ("hidden_act", "silu"),
            ("attention_bias", False),
            ("mlp_bias", False),
            ("tie_word_embeddings", False),
            ("qk_norm", True),
            ("moe_router_use_sigmoid", True),
            ("moe_router_enable_expert_bias", True),
            ("route_norm", True),
            ("enable_attention_fp32_softmax", False),
            ("sliding_window", None),
            ("use_sliding_window", False),
        ):
            if tc.get(key, value) != value:
                raise NotImplementedError(f"hy_v3: {key}={tc[key]!r}, expected {value!r}")
        if tc.get("enable_moe_fp32_combine", True) is not False:
            raise NotImplementedError("hy_v3: enable_moe_fp32_combine must be false (a bf16 add)")
        super().__init__(tc, llama=False)
        self.experts = tc.get("num_experts")
        self.k = tc.get("num_experts_per_tok")
        self.expert = tc.get("moe_intermediate_size")
        shared = tc.get("num_shared_experts", 1)
        if type(shared) is not int or shared < 1:
            raise NotImplementedError(f"hy_v3: num_shared_experts={shared!r}, at least 1")
        if tc.get("expert_hidden_dim", self.expert) != self.expert:
            raise NotImplementedError(
                f"hy_v3: expert_hidden_dim {tc['expert_hidden_dim']!r} differs from "
                f"moe_intermediate_size {self.expert!r}"
            )
        self.shared = self.expert * shared if type(self.expert) is int else None
        self.dense = tc.get("intermediate_size")
        self.scale = tc.get("router_scaling_factor")
        self.norm, self.groups = True, (1, 1)
        types = tc.get("mlp_layer_types")
        if types is None:
            # transformers: layer 0 dense, the rest sparse (first_k_dense_replace is not read)
            if tc.get("first_k_dense_replace", 1) != 1:
                raise NotImplementedError(
                    "hy_v3: first_k_dense_replace other than 1 without mlp_layer_types"
                )
            types = ["dense"] * min(1, self.layers) + ["sparse"] * max(self.layers - 1, 0)
        if (
            not isinstance(types, list)
            or len(types) != self.layers
            or set(types) - {"dense", "sparse"}
        ):
            raise NotImplementedError(f"hy_v3: mlp_layer_types {types!r}")
        self.types = list(types)
        widths = {
            "hidden_size": self.dim,
            "intermediate_size": self.dense,
            "moe_intermediate_size": self.expert,
            "num_experts": self.experts,
            "head_dim": self.head_dim,
        }
        for key, value in widths.items():
            if type(value) is not int or value < TILE or value % TILE:
                raise NotImplementedError(f"hy_v3: {key}={value!r}, not a multiple of 32")
        if self.heads % self.kv_heads:
            raise NotImplementedError("hy_v3: heads must be a multiple of kv heads")
        if type(self.k) is not int or not 1 <= self.k <= min(16, self.experts):
            raise NotImplementedError(f"hy_v3: num_experts_per_tok={self.k!r}, 1 to 16")
        if type(self.scale) not in (int, float) or not 0 < self.scale < 4:
            raise NotImplementedError(f"hy_v3: router_scaling_factor={self.scale!r}")

    def _rope_config(self, tc, llama):
        """Default (unscaled) RoPE over the whole head, as transformers' HYV3RotaryEmbedding."""
        rope = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        if not isinstance(rope, dict):
            raise NotImplementedError(f"hy_v3: rope_parameters {rope!r}")
        kind = rope.get("rope_type", rope.get("type", "default"))
        if kind != "default" or set(rope) - {"rope_type", "type", "rope_theta"}:
            raise NotImplementedError(f"hy_v3: rope_parameters {rope!r}, only default RoPE")
        if tc.get("partial_rotary_factor", 1.0) != 1.0:
            raise NotImplementedError("hy_v3: partial_rotary_factor other than 1")
        theta = rope.get("rope_theta", tc.get("rope_theta"))
        if type(theta) not in (int, float) or not 0 < theta < math.inf:
            raise NotImplementedError(f"hy_v3: rope_theta {theta!r}")
        return theta, None


class SparseMLP(MiniCPM5SparseMLP):
    """MiniCPM5's sparse MLP over HY-V3's tensor names."""

    router_name = "router.gate.weight"
    bias_name = "expert_bias"
    shared_name = SHARED


def layer_shapes(c, i):
    """{name: (shape, stored dtypes)} of decoder layer i's tensors, names after `layers.{i}.`;
    None accepts any dtype."""
    h, q, kv = c.dim, c.heads * c.head_dim, c.kv_heads * c.head_dim
    bf16 = ("BF16",)
    out = {
        "input_layernorm.weight": ((h,), None),
        "post_attention_layernorm.weight": ((h,), None),
        "self_attn.q_norm.weight": ((c.head_dim,), None),
        "self_attn.k_norm.weight": ((c.head_dim,), None),
        "self_attn.q_proj.weight": ((q, h), bf16),
        "self_attn.k_proj.weight": ((kv, h), bf16),
        "self_attn.v_proj.weight": ((kv, h), bf16),
        "self_attn.o_proj.weight": ((h, q), bf16),
    }

    def glu(prefix, width):
        for proj in GLU:
            shape = (h, width) if proj == "down_proj" else (width, h)
            out[f"{prefix}.{proj}.weight"] = (shape, bf16)

    if c.types[i] == "dense":
        glu("mlp", c.dense)
        return out
    out[ROUTER + ".weight"] = ((c.experts, h), bf16)
    out[BIAS] = ((c.experts,), ("F32", "BF16"))  # bf16 values are exact in float32
    glu(f"mlp.{SHARED}", c.shared)
    for e in range(c.experts):
        glu(f"mlp.experts.{e}", c.expert)
    return out


def projections(c, i):
    """The matrices that need a format in layer i (names without `.weight`); the router is packed
    at bf16, its stored dtype."""
    return [
        name.removesuffix(".weight")
        for name, (shape, _) in layer_shapes(c, i).items()
        if len(shape) == 2 and name != ROUTER + ".weight"
    ]


def validate(export, c, layers, head):
    """Check the selected tensors' shapes, dtypes and formats before any device allocation."""
    from safetensors import SafetensorError

    def check(name, shape, dtypes):
        if name not in export.weight_map:
            raise ExportError(f"missing tensor {name}")
        try:
            got, stored = tuple(export.shape(name)), export.dtype(name)
        except (OSError, SafetensorError) as err:
            raise ExportError(f"{name}: {err}") from err
        if got != shape or (dtypes is not None and stored not in dtypes):
            want = "/".join(dtypes or ())
            raise ExportError(f"{name}: expected {shape} {want}, found {got} {stored}")

    for i in layers:
        if not 0 <= i < c.layers:
            raise ValueError(f"hy_v3: layer {i} outside 0..{c.layers - 1}")
        prefix = f"{export.prefix}layers.{i}."
        shapes = layer_shapes(c, i)
        for name, (shape, dtypes) in shapes.items():
            check(prefix + name, shape, dtypes)
        expected = {prefix + name for name in shapes}
        extra = sorted(n for n in export.weight_map if n.startswith(prefix) and n not in expected)
        if extra:
            if extra[0].endswith(".bias"):
                raise NotImplementedError(f"{extra[0]}: projection biases are unsupported")
            raise ExportError(f"{extra[0]}: unexpected tensor")
        wanted = set(projections(c, i))
        listed = {proj for layer, proj in export.formats if layer == i} - {ROUTER}
        if missing := wanted - listed:
            raise ExportError(f"layer {i} {min(missing)}: no format")
        if unknown := listed - wanted:
            raise ExportError(f"layer {i} {min(unknown)}: not a projection of this layer")
        qkv = {export.formats[(i, f"self_attn.{n}")] for n in ATTENTION[:3]}
        if len(qkv) != 1:
            raise NotImplementedError(f"layer {i}: q, k and v in different formats {qkv}")
        if c.types[i] == "sparse":
            for proj in GLU:
                expert_format(export, i, proj, c)
    if head:
        if export.head_name != "lm_head.weight":
            raise ExportError(f"hy_v3: expected the untied lm_head.weight, not {export.head_name}")
        check(export.head_name, (c.vocab, c.dim), ("BF16",))
        check(export.embed_name, (c.vocab, c.dim), ("BF16",))
        check(f"{export.prefix}norm.weight", (c.dim,), None)
        _ = export.head_format


def dram_plan(c, fmt, layers, head, max_seq, banks, use_kernels=False):
    """(resident bytes per bank, peak scratch bytes per bank, largest allocation per bank) of a
    load: fmt(layer, projection) gives each matrix's format. Interleaved tensors round their pages
    up per bank; a matrix packs [in, out] in whole tiles. Scratch covers a prompt of max_seq rows:
    the attention's expanded tensors, a dense MLP's widest product, and one tile of rows through
    the routed experts (every expert active)."""
    sizes = []

    def pages(count, size):
        sizes.append(ceil(count / banks) * size)

    def tiles(rows, cols, f):
        pages(ceil(rows / TILE) * ceil(cols / TILE), TILE_BYTES[f])

    seq = ceil(max_seq / TILE) * TILE
    q, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
    for i in layers:
        tiles(c.dim, q + 2 * kv, fmt(i, "self_attn.q_proj"))
        tiles(q, c.dim, fmt(i, "self_attn.o_proj"))
        pages(2, c.dim * 2)  # the two norms, one row-major stick each
        pages(2, ceil(c.head_dim / TILE) * TILE * 2)  # q_norm and k_norm
        for _ in range(2):  # K and V, [blocks, kv_heads, 32, head_dim] in tiles
            pages(seq // TILE * c.kv_heads * c.head_dim // TILE, 2048)
        pages(1, ceil(seq // TILE * 4 / 64) * 64)  # the page table
        if c.types[i] == "dense":
            for proj in GLU:
                rows, cols = (c.dense, c.dim) if proj == "down_proj" else (c.dim, c.dense)
                tiles(rows, cols, fmt(i, f"mlp.{proj}"))
            continue
        tiles(c.dim, c.experts, "bf16")  # router
        pages(1, ceil(c.experts / TILE) * 4096)  # bias, float32
        expert_fmts = {fmt(i, f"mlp.experts.0.{proj}") for proj in GLU}
        moe8 = use_kernels and len(expert_fmts) == 1 and expert_fmts <= {"bfp4", "bfp8"}
        for proj in GLU:
            rows, cols = (c.shared, c.dim) if proj == "down_proj" else (c.dim, c.shared)
            tiles(rows, cols, fmt(i, f"mlp.{SHARED}.{proj}"))
            rows, cols = (c.expert, c.dim) if proj == "down_proj" else (c.dim, c.expert)
            f = fmt(i, f"mlp.experts.0.{proj}")
            if moe8:
                # moe8 stripes each expert's tiles over the banks (up to a tile row a bank)
                count = c.experts * ceil(rows / TILE) * ceil(cols / (TILE * banks))
                sizes.append(count * TILE_BYTES[f])
            else:
                pages(c.experts * (rows // TILE) * (cols // TILE), TILE_BYTES[f])
        pages(ceil(c.experts / TILE), 4096)  # expert numbers, float32
    if layers:
        for _ in range(4):  # RoPE: cos and sin, tiled and row major
            pages(seq * c.head_dim // 1024, 2048)
    if head:
        pages(c.vocab, c.dim * 2)  # embedding, row major
        tiles(c.dim, c.vocab, fmt(None, "lm_head"))
        pages(1, c.dim * 2)  # final norm
    # Scratch, one phase at a time: the residual stream and its norms coexist with each phase.
    stream = [seq * c.dim * 2] * 4
    phases = [stream + [seq * w * 2 for w in (q + 2 * kv, q, q, 2 * kv, q)]]
    if any(c.types[i] == "dense" for i in layers):
        phases.append(stream + [seq * c.dense * 2] * 3)
    if any(c.types[i] == "sparse" for i in layers):
        routed = [TILE * c.experts * c.expert * 2] * 3 + [TILE * c.experts * c.dim * 2]
        routed += [TILE * c.experts * c.dim * 4] * 2 + [seq * c.shared * 2] * 3
        routed += [TILE * c.experts * 4 * (c.k + 2), seq * c.dim * 4]
        phases.append(stream + routed)
    if head:
        phases.append(stream + [TILE * c.vocab * 2] * 2 + [TILE * c.vocab * 4] * 3)
    peak = 0
    largest = max(sizes, default=0)
    for phase in phases:
        per_bank = [ceil(n / (4096 * banks)) * 4096 for n in phase]
        peak = max(peak, sum(per_bank))
        largest = max(largest, *per_bank)
    return sum(sizes), peak, largest


def card_budget(c, fmt, max_seq, card_bytes, banks=8, use_kernels=False):
    """(bytes the whole model needs, the card's bytes, whether it fits) for a card of card_bytes
    in `banks` DRAM banks."""
    resident, peak, _ = dram_plan(c, fmt, range(c.layers), True, max_seq, banks, use_kernels)
    need = (resident + peak) * banks
    return need, card_bytes, need <= card_bytes


def require_capacity(device, export, c, layers, head, max_seq):
    """Refuse before uploading weights when DRAM or its largest free block cannot hold the load."""
    import ttnn

    from ..device import info

    banks = info(device).dram_banks
    resident, peak, block = dram_plan(
        c, export_format(export), layers, head, max_seq, banks, kernels.enabled()
    )
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    free, largest = view.total_bytes_free_per_bank, view.largest_contiguous_bytes_free_per_bank
    if resident + peak > free or block > largest:
        raise ValueError(
            f"hy_v3: {len(layers)} layers, head={head}, max_seq={max_seq} need "
            f"{(resident + peak) * banks:,} DRAM bytes, {free * banks:,} free across {banks} banks "
            f"(largest allocation {block:,} bytes a bank, {largest:,} contiguous)"
        )


class HyV3Layer(Qwen3Layer):
    """Qwen3's decoder layer (q/k norms before RoPE) with a dense or sparse MLP."""

    def __init__(self, model, i):
        ex, dev, c = model.export, model.device, model.cfg
        self.model, self.i = model, i
        self.head_sharded = False
        self.local_heads, self.local_kv_heads, self._kv_slices = c.heads, c.kv_heads, None
        p = f"{ex.prefix}layers.{i}."
        g = ex.get

        def fmt(proj):
            return ex.formats[(i, proj)]

        self.wqkv = self._load_qkv(p, fmt)
        self.o_fmt = fmt("self_attn.o_proj")
        self.wo = ops.matrix(dev, g(p + "self_attn.o_proj.weight"), self.o_fmt)
        self.attn_norm = ops.norm_weight(dev, g(p + "input_layernorm.weight"))
        self.mlp_norm = ops.norm_weight(dev, g(p + "post_attention_layernorm.weight"))
        self.q_norm = ops.norm_weight(dev, g(p + "self_attn.q_norm.weight"))
        self.k_norm = ops.norm_weight(dev, g(p + "self_attn.k_norm.weight"))
        self.q_norm_tile = self.k_norm_tile = None
        if c.types[i] == "dense":
            self.mlp = ops.SwiGLU(
                dev,
                *(g(f"{p}mlp.{proj}.weight") for proj in GLU),
                [fmt(f"mlp.{proj}") for proj in GLU],
            )
        else:
            self.mlp = SparseMLP(model, i)
        self.kv = PagedKV(dev, c.kv_heads, c.head_dim, model.max_seq)
        self.attn_prep_k = None


class HyV3(MiniCPM5):
    """HY-V3 MoE on one chip: MiniCPM5's model (float32 device logits, the router check, device
    sampling) over HY-V3's layers. Eager prefill and decode; no trace."""

    _layer_type = HyV3Layer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        if trace:
            raise NotImplementedError("hy_v3: trace")
        c = Config(export.text_config)
        c.check_max_seq(max_seq)
        ids = list(range(c.layers) if layers is None else sorted(set(layers)))
        validate(export, c, ids, head)
        require_capacity(device, export, c, ids, head, max_seq)
        self._load(export, device, max_seq, ids, head, False, c, inv=c.inv_freq(max_seq))
        self._ranks = {}
