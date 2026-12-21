# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""flint (`flint`, flint and flint-v1.1, 49 layers) on one chip.

Each decoder layer: RMSNorm, grouped-query attention with q_norm and k_norm over each head and a
learned sink per query head (an extra softmax logit, as in GPT-OSS), then RMSNorm and an MLP, each
with its residual add. Sliding-window layers rotate q and k (HF-style RoPE) and attend over the
last `sliding_window` positions; full-attention layers use no positional encoding. The layers in
`mlp_only_layers` have a dense SwiGLU; the others a sparse MLP: a float32 router, the top k of
sigmoid(logits) with ties to the lower id, their sigmoids over their sum (norm_topk_prob), and an
ungated shared SwiGLU expert at unit weight.

The export stores each expert's gate, up and down matrices and the sinks as `softmax_offset`;
quant4.json declares one format for every expert's gate and up (`mlp.experts.gate_up_proj`) and
one for every down (`mlp.experts.down_proj`), which the export expands per expert.

Prefill attends with ttnn's SDPA and its attention sink. Decode attends one KV group at a time,
each group with its own one-head paged cache and its own sink column, as GPT-OSS's stock path
does. The routed experts run through ttnn.sparse_matmul a tile of rows at a time
(minicpm5_moe.StockExperts). The host validates the export and budgets DRAM before any weight
moves, tokenizes, schedules and copies token ids; the embedding, RoPE rows, every matrix, the
router, its top k and weights, the sinks, the head and the argmax run on the device."""

import math
from math import ceil

import torch

from .. import kernels, ops
from ..export import EXPERT_DOWN, EXPERT_GU, ExportError
from ..kv import PagedKV
from . import minicpm5_moe as moe
from .gpt_oss_moe import tile_tensor
from .minicpm5 import MiniCPM5
from .qwen3 import TILE, Qwen3Layer
from .qwen3 import Config as Qwen3Config

SLIDING, FULL = "sliding_attention", "full_attention"
GLU = moe.GLU
TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
SINK_NAMES = ("self_attn.softmax_offset", "self_attn.sinks")


class Config(Qwen3Config):
    """The flint text config, refused where it leaves what this runner implements."""

    def __init__(self, tc):
        for key, value in (
            ("hidden_act", "silu"),
            ("attention_bias", False),
            ("tie_word_embeddings", False),
            ("router_score_function", "sigmoid"),
            ("softmax_type", "learnable"),
            ("use_sliding_window", True),
        ):
            if tc.get(key, value) != value:
                raise NotImplementedError(f"flint: {key}={tc[key]!r}, expected {value!r}")
        rope = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        if not isinstance(rope, dict) or rope.get("rope_type", rope.get("type", "default")) not in (
            "default",
            None,
        ):
            raise NotImplementedError(f"flint: RoPE {rope!r}")
        if rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1)) != 1:
            raise NotImplementedError("flint: partial rotary embeddings")
        super().__init__(tc)
        self.theta = float(rope.get("rope_theta", tc.get("rope_theta", 10000.0)))
        self.pad_id = int(tc.get("pad_token_id") or 0)
        self.experts = tc.get("num_experts", 256)
        self.k = tc.get("num_experts_per_tok", 6)
        self.expert = tc.get("moe_intermediate_size", 512)
        self.shared = tc.get("shared_expert_intermediate_size", 1024)
        self.dense = tc.get("intermediate_size", 6144)
        self.norm = tc.get("norm_topk_prob", True)
        self.scale, self.groups = 1.0, (1, 1)
        self.window = tc.get("sliding_window", 513)
        types = tc.get("layer_types")
        if not isinstance(types, list) or len(types) != self.layers:
            raise ExportError(f"flint: layer_types must name all {self.layers} layers")
        if set(types) - {SLIDING, FULL}:
            raise NotImplementedError(f"flint: layer_types {sorted(set(types))}")
        self.types = list(types)
        nope = tc.get("no_rope_layer_indices")
        if nope is not None and sorted(nope) != [i for i, t in enumerate(types) if t == FULL]:
            # transformers rotates exactly the sliding layers; another split is not flint's
            raise NotImplementedError("flint: no_rope_layer_indices differ from the full layers")
        dense = tc.get("mlp_only_layers")
        self.mlp_only = set(range(2) if dense is None else dense)
        step = tc.get("decoder_sparse_step", 1)
        if type(step) is not int or step < 1:
            raise NotImplementedError(f"flint: decoder_sparse_step={step!r}")
        self.sparse = [
            i not in self.mlp_only and self.experts > 0 and (i + 1) % step == 0
            for i in range(self.layers)
        ]
        if type(self.norm) is not bool:
            raise NotImplementedError(f"flint: norm_topk_prob={self.norm!r}")
        if type(self.window) is not int or self.window < 1:
            raise NotImplementedError(f"flint: sliding_window={self.window!r}")
        widths = {
            "hidden_size": self.dim,
            "intermediate_size": self.dense,
            "moe_intermediate_size": self.expert,
            "shared_expert_intermediate_size": self.shared,
            "num_experts": self.experts,
            "head_dim": self.head_dim,
        }
        for key, value in widths.items():
            if type(value) is not int or value < TILE or value % TILE:
                raise NotImplementedError(f"flint: {key}={value!r}, not a multiple of 32")
        if self.heads % self.kv_heads:
            raise NotImplementedError("flint: heads must be a multiple of kv heads")
        if type(self.k) is not int or not 1 <= self.k <= min(16, self.experts):
            raise NotImplementedError(f"flint: num_experts_per_tok={self.k!r}, 1 to 16")
        if self.heads // self.kv_heads > TILE:
            raise NotImplementedError("flint: more than 32 query heads per kv head")

    def is_sparse(self, i):
        """Whether layer i has the routed experts (else the dense MLP)."""
        return self.sparse[i]


def expert_formats(formats, tc):
    """quant4.json's formats with every expert's gate and up (mlp.experts.gate_up_proj) and down
    (mlp.experts.down_proj) declared per expert, the names the export's tensors carry."""
    experts = tc.get("num_experts", 256)
    out = {}

    def put(key, fmt):
        if out.get(key, fmt) != fmt:
            raise ExportError(f"layer {key[0]} {key[1]}: two formats ({out[key]}, {fmt})")
        out[key] = fmt

    for (layer, proj), fmt in sorted(formats.items()):
        if proj == EXPERT_GU:
            for e in range(experts):
                put((layer, f"mlp.experts.{e}.gate_proj"), fmt)
                put((layer, f"mlp.experts.{e}.up_proj"), fmt)
        elif proj == EXPERT_DOWN:
            for e in range(experts):
                put((layer, f"mlp.experts.{e}.down_proj"), fmt)
        else:
            put((layer, proj), fmt)
    return out


def sink_name(export, i):
    """Layer i's sink tensor: `softmax_offset` as flint stores it, or transformers' `sinks`."""
    hits = [n for n in SINK_NAMES if f"{export.prefix}layers.{i}.{n}" in export.weight_map]
    if len(hits) != 1:
        raise ExportError(f"layer {i}: expected one of {SINK_NAMES}, found {hits}")
    return f"{export.prefix}layers.{i}.{hits[0]}"


def layer_shapes(c, i):
    """{name: shape} of decoder layer i's tensors, names after `layers.{i}.` (sinks apart)."""
    h, q, kv = c.dim, c.heads * c.head_dim, c.kv_heads * c.head_dim
    out = {
        "input_layernorm.weight": (h,),
        "post_attention_layernorm.weight": (h,),
        "self_attn.q_proj.weight": (q, h),
        "self_attn.k_proj.weight": (kv, h),
        "self_attn.v_proj.weight": (kv, h),
        "self_attn.o_proj.weight": (h, q),
        "self_attn.q_norm.weight": (c.head_dim,),
        "self_attn.k_norm.weight": (c.head_dim,),
    }

    def glu(prefix, width):
        for proj in GLU:
            out[f"{prefix}.{proj}.weight"] = (h, width) if proj == "down_proj" else (width, h)

    if not c.is_sparse(i):
        glu("mlp", c.dense)
        return out
    out["mlp.gate.weight"] = (c.experts, h)
    glu("mlp.shared_expert", c.shared)
    for e in range(c.experts):
        glu(f"mlp.experts.{e}", c.expert)
    return out


def projections(c, i):
    """The matrices layer i packs at a quant4.json format (names without `.weight`)."""
    return [
        name.removesuffix(".weight")
        for name, shape in layer_shapes(c, i).items()
        if len(shape) == 2 and name != "mlp.gate.weight"
    ]


def validate(export, c, layers, head):
    """Check the selected tensors' shapes, dtypes and formats before any device allocation."""

    def check(name, shape, dtype="BF16"):
        if name not in export.weight_map:
            raise ExportError(f"missing tensor {name}")
        got, stored = tuple(export.shape(name)), export.dtype(name)
        if got != shape or (dtype is not None and stored != dtype):
            raise ExportError(f"{name}: expected {shape} {dtype or ''}, found {got} {stored}")

    records = getattr(export, "records", None) or {}
    for i in layers:
        if not 0 <= i < c.layers:
            raise ValueError(f"flint: layer {i} outside 0..{c.layers - 1}")
        prefix = f"{export.prefix}layers.{i}."
        shapes = layer_shapes(c, i)
        for name, shape in shapes.items():
            check(prefix + name, shape, "BF16" if len(shape) == 2 else None)
        sinks = sink_name(export, i)
        check(sinks, (c.heads,), None)
        expected = {prefix + name for name in shapes} | {sinks}
        extra = sorted(n for n in export.weight_map if n.startswith(prefix) and n not in expected)
        if extra:
            if extra[0].endswith(".bias"):
                raise NotImplementedError(f"{extra[0]}: biases are unsupported")
            raise ExportError(f"{extra[0]}: unexpected tensor")
        wanted = set(projections(c, i))
        listed = {proj for layer, proj in export.formats if layer == i} - {"mlp.gate"}
        if missing := wanted - listed:
            raise ExportError(f"layer {i} {min(missing)}: no format in quant4.json")
        if unknown := listed - wanted:
            raise ExportError(f"layer {i} {min(unknown)}: not a projection of this layer")
        router = export.formats.get((i, "mlp.gate"), "bf16")
        if router != "bf16":
            raise NotImplementedError(f"layer {i} mlp.gate: the router packs at bf16, not {router}")
        qkv = {export.formats[(i, f"self_attn.{n}_proj")] for n in "qkv"}
        if len(qkv) != 1:
            raise NotImplementedError(f"layer {i}: q, k and v in different formats {qkv}")
        for proj in wanted:
            rec = records.get(f"{prefix}{proj}.weight")
            if rec is not None and rec["format"] != export.formats[(i, proj)]:
                raise ExportError(
                    f"layer {i} {proj}: tensix_pack.json packs {rec['format']}, quant4.json "
                    f"declares {export.formats[(i, proj)]}"
                )
        if c.is_sparse(i):
            for proj in GLU:
                moe.expert_format(export, i, proj, c)
    if head:
        if export.head_name != "lm_head.weight":
            raise ExportError(f"flint: expected the untied lm_head.weight, not {export.head_name}")
        check(export.head_name, (c.vocab, c.dim), None)
        check(export.embed_name, (c.vocab, c.dim), None)
        check(f"{export.prefix}norm.weight", (c.dim,), None)
        _ = export.head_format


def dram_plan(c, fmt, layers, head, max_seq, banks):
    """(resident bytes per bank, peak scratch bytes per bank, largest allocation per bank) of a
    load: fmt(layer, projection) gives each matrix's format (the head's for layer None).
    Interleaved tensors round their pages up per bank; a matrix packs [in, out] in whole tiles.
    Scratch covers a prompt of max_seq rows: the attention's expanded tensors, a dense MLP's
    widest product, and one tile of rows through the routed experts (every expert active)."""
    sizes = []

    def pages(count, size):
        sizes.append(ceil(count / banks) * size)

    def tiles(rows, cols, f):
        pages(ceil(rows / TILE) * ceil(cols / TILE), TILE_BYTES[f])

    seq = ceil(max_seq / TILE) * TILE
    q, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
    gqa = c.heads // c.kv_heads
    for i in layers:
        tiles(c.dim, q + 2 * kv, fmt(i, "self_attn.q_proj"))
        tiles(q, c.dim, fmt(i, "self_attn.o_proj"))
        pages(2, c.dim * 2)  # the two norms, row-major sticks
        pages(2, c.head_dim * 2)  # q_norm and k_norm
        pages(c.heads, 2048)  # the prefill sinks, one tile a head
        pages(c.kv_heads * ceil(gqa / TILE), 2048)  # the decode sink columns
        for _ in range(2 * c.kv_heads):  # K and V of each group's one-head cache
            pages(seq // TILE * c.head_dim // TILE, 2048)
        pages(1, ceil(seq // TILE * 4 / 64) * 64)  # the page table
        if not c.is_sparse(i):
            for proj in GLU:
                rows, cols = (c.dense, c.dim) if proj == "down_proj" else (c.dim, c.dense)
                tiles(rows, cols, fmt(i, f"mlp.{proj}"))
            continue
        tiles(c.dim, c.experts, "bf16")  # router
        for proj in GLU:
            rows, cols = (c.shared, c.dim) if proj == "down_proj" else (c.dim, c.shared)
            tiles(rows, cols, fmt(i, f"mlp.shared_expert.{proj}"))
            rows, cols = (c.expert, c.dim) if proj == "down_proj" else (c.dim, c.expert)
            pages(
                c.experts * (rows // TILE) * (cols // TILE),
                TILE_BYTES[fmt(i, f"mlp.experts.0.{proj}")],
            )
        pages(ceil(c.experts / TILE), 4096)  # expert numbers, float32
    if layers:
        for _ in range(4):  # RoPE: cos and sin, tiled and row major
            pages(seq * c.head_dim // 1024, 2048)
    if head:
        pages(c.vocab, c.dim * 2)  # embedding, row major
        tiles(c.dim, c.vocab, fmt(None, "lm_head"))
        pages(1, c.dim * 2)  # final norm
    stream = [seq * c.dim * 2] * 4
    phases = [stream + [seq * w * 2 for w in (q + 2 * kv, q, q, q, 2 * kv, q)]]
    if any(not c.is_sparse(i) for i in layers):
        phases.append(stream + [seq * c.dense * 2] * 3)
    if any(c.is_sparse(i) for i in layers):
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


def export_format(export):
    """fmt(layer, projection) over the export's formats, the head's format for layer None."""

    def fmt(layer, proj):
        return export.head_format if layer is None else export.formats[(layer, proj)]

    return fmt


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

    banks = info(device).dram_banks
    resident, peak, block = dram_plan(c, export_format(export), layers, head, max_seq, banks)
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    free, largest = view.total_bytes_free_per_bank, view.largest_contiguous_bytes_free_per_bank
    if resident + peak > free or block > largest:
        raise MemoryError(
            f"flint: {len(layers)} layers, head={head}, max_seq={max_seq} need "
            f"{(resident + peak) * banks:,} DRAM bytes, {free * banks:,} free across {banks} banks "
            f"(largest allocation {block:,} bytes a bank, {largest:,} contiguous)"
        )


def route(logits, cfg):
    """(ids [1, 1, R, k], float32 weights [1, 1, R, k]) of float32 logits [1, 1, R, E] on the
    device: the top k sigmoids (ties to the lower id), over their sum when norm_topk_prob."""
    import ttnn

    scores = ttnn.sigmoid(logits)
    _, ids = ttnn.topk(scores, cfg.k, dim=-1, stable=True)
    chosen = ttnn.gather(scores, 3, ids)
    ttnn.deallocate(scores)
    if cfg.norm:
        total = ttnn.sum(chosen, dim=3, keepdim=True)
        chosen = ttnn.div(chosen, total)
        ttnn.deallocate(total)
    return ids, chosen


class SparseMLP(moe.SparseMLP):
    """flint's routed experts (sigmoid top k without a bias) and its ungated shared expert, on
    MiniCPM5's stock path: both read the same normed rows."""

    def __init__(self, model, layer):
        c, ex, dev = model.cfg, model.export, model.device
        self.cfg, self.device, self.bias = c, dev, None
        p = f"{ex.prefix}layers.{layer}.mlp."
        self.router = ops.matrix(dev, ex.get(p + "gate.weight"), "bf16", kernel=False)
        s = p + "shared_expert."
        self.shared = ops.SwiGLU(
            dev,
            *(ex.get(s + proj + ".weight") for proj in GLU),
            [ex.formats[(layer, f"mlp.shared_expert.{proj}")] for proj in GLU],
        )
        self.experts, self.kernel = moe.StockExperts(model, layer), False

    def select(self, x):
        """The chosen expert ids [1, 1, R, k] of rows x (R <= 32) and their weights."""
        return route(ops.rows(self.logits(x), x.shape[-2]), self.cfg)


class FlintLayer(Qwen3Layer):
    """Qwen3's attention with sinks, RoPE on sliding layers only and a window there, and a dense
    or sparse MLP; Qwen3's _rest (o_proj, residual adds, MLP)."""

    def __init__(self, model, i):
        import ttnn

        ex, dev, c = model.export, model.device, model.cfg
        self.model, self.i = model, i
        self.kind = c.types[i]
        self.head_sharded, self.attn_prep_k = False, None
        self.local_heads, self.local_kv_heads, self._kv_slices = c.heads, c.kv_heads, None
        p = f"{ex.prefix}layers.{i}."
        g = ex.get
        self.wqkv = self._load_qkv(p, lambda proj: ex.formats[(i, proj)])
        self.o_fmt = ex.formats[(i, "self_attn.o_proj")]
        self.wo = ops.matrix(dev, g(p + "self_attn.o_proj.weight"), self.o_fmt)
        self.attn_norm = ops.norm_weight(dev, g(p + "input_layernorm.weight"))
        self.mlp_norm = ops.norm_weight(dev, g(p + "post_attention_layernorm.weight"))
        self.q_norm = ops.norm_weight(dev, g(p + "self_attn.q_norm.weight"))
        self.k_norm = ops.norm_weight(dev, g(p + "self_attn.k_norm.weight"))
        self.q_norm_tile = self.k_norm_tile = None
        if c.is_sparse(i):
            self.mlp = SparseMLP(model, i)
        else:
            self.mlp = ops.SwiGLU(
                dev,
                *(g(f"{p}mlp.{proj}.weight") for proj in GLU),
                [ex.formats[(i, f"mlp.{proj}")] for proj in GLU],
            )
        self.scale = 1 / math.sqrt(c.head_dim)
        sinks = g(sink_name(ex, i))
        # ttnn's SDPA scales the sink logit with the scores: store sink / scale on the device
        self.sink = ttnn.multiply(tile_tensor(dev, sinks.reshape(1, c.heads, 1, 1)), 1 / self.scale)
        gqa = c.heads // c.kv_heads
        rows = ceil(gqa / TILE) * TILE
        self.decode_sinks = []
        for group in range(c.kv_heads):
            cols = torch.zeros(rows, TILE, dtype=sinks.dtype)
            cols[:gqa, 0] = sinks[group * gqa : (group + 1) * gqa]
            self.decode_sinks.append(ttnn.multiply(tile_tensor(dev, cols), 1 / self.scale))
        # one one-head cache per KV group, so each group's decode reads its own sinks
        self.kvs = [PagedKV(dev, 1, c.head_dim, model.max_seq) for _ in range(c.kv_heads)]
        self._kv_table = self.kvs[0].table()
        self.kv = self.kvs[0]

    @property
    def window(self):
        """The sliding layers' window (read from the config, so pcc's --window reaches it)."""
        return self.model.cfg.window if self.kind == SLIDING else None

    def _attend_args(self):
        import ttnn

        return {
            "scale": self.scale,
            "sliding_window_size": self.window,
            "compute_kernel_config": ops.compute_config("hifi4"),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        }

    def prefill(self, x, cos, sin, q_scale=None):
        """x [1, 1, T, dim] from position 0; fills each group's cache's first T rows."""
        import ttnn

        assert q_scale is None
        c = self.model.cfg
        h = self._input_norm(x)
        qkv = self._project_qkv(h)
        ttnn.deallocate(h)
        q, k, v = ops.split_qkv(qkv, c.heads, c.kv_heads)
        ttnn.deallocate(qkv)
        q = self._head_norm(q, self.q_norm, False)
        k = self._head_norm(k, self.k_norm, False)
        if self.window is not None:
            q = self._rotate(q, cos, sin, False)
            k = self._rotate(k, cos, sin, False)
        for group, kv in enumerate(self.kvs):
            kv.fill(
                k[:, group : group + 1, :, :],
                v[:, group : group + 1, :, :],
                page_table=self._kv_table,
            )
        a = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            attention_sink=self.sink,
            program_config=self.model.sdpa,
            **self._attend_args(),
        )
        for t in (q, k, v):
            ttnn.deallocate(t)
        o = ops.join_heads(a)
        ttnn.deallocate(a)
        return self._rest(x, o)

    def decode(self, x, cos, sin, pos, mcs, q_scale=None, *, h_in=None, h_pre=None, next_norm=None):
        """x [1, 1, 1, dim] at the position in pos (int32 [1] on the device), one KV group at a
        time: its q heads, k and v, their norms and rotation, its cache row, its sinks."""
        import ttnn

        if mcs["users"] != 1 or q_scale is not None or h_in is not None or h_pre is not None:
            raise NotImplementedError("flint decodes one row at a time")
        c = self.model.cfg
        l1 = ttnn.L1_MEMORY_CONFIG
        h = ops.rows(self._input_norm(x), 1)
        qkv = ops.rows(self._project_qkv(h, decode=True), 1)
        ttnn.deallocate(h)
        gqa, hd = c.heads // c.kv_heads, c.head_dim
        q_all, kv_all = c.heads * hd, c.kv_heads * hd
        opts = self._attend_args()
        outs = []
        for group, kv in enumerate(self.kvs):
            parts = [
                ttnn.slice(qkv, [0, 0, 0, a], [1, 1, 1, b], memory_config=l1)
                for a, b in (
                    (group * gqa * hd, (group + 1) * gqa * hd),
                    (q_all + group * hd, q_all + (group + 1) * hd),
                    (q_all + kv_all + group * hd, q_all + kv_all + (group + 1) * hd),
                )
            ]
            qkv_g = ttnn.concat(parts, dim=3, memory_config=l1)
            for t in parts:
                ttnn.deallocate(t)
            qg, kg, vg = ttnn.experimental.nlp_create_qkv_heads_decode(
                qkv_g, num_heads=gqa, num_kv_heads=1, memory_config=mcs["heads"]
            )
            ttnn.deallocate(qkv_g)
            qg = self._head_norm(qg, self.q_norm, True)
            kg = self._head_norm(kg, self.k_norm, True)
            if self.window is not None:
                qg = self._rotate(qg, cos, sin, True)
                kg = self._rotate(kg, cos, sin, True)
            kv.update(kg, vg, pos, page_table=self._kv_table)
            ttnn.deallocate(kg)
            ttnn.deallocate(vg)
            ag = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                qg,
                kv.k,
                kv.v,
                page_table_tensor=self._kv_table,
                cur_pos_tensor=pos,
                attention_sink=self.decode_sinks[group],
                program_config=kv._sdpa,
                **opts,
            )
            ttnn.deallocate(qg)
            ag_sh = ttnn.to_memory_config(ag, mcs["group_sdpa_out"])
            ttnn.deallocate(ag)
            og = ttnn.experimental.nlp_concat_heads_decode(ag_sh, num_heads=gqa)
            ttnn.deallocate(ag_sh)
            outs.append(ops.rows(ttnn.to_memory_config(og, l1), 1))
            ttnn.deallocate(og)
        ttnn.deallocate(qkv)
        o = ttnn.concat(outs, dim=3, memory_config=l1)
        for t in outs:
            ttnn.deallocate(t)
        return self._rest(x, o, next_norm=next_norm)


class Flint(MiniCPM5):
    """flint on one chip: Qwen3's interface (prefill, decode, pcc's layer access) with MiniCPM5's
    float32 head, device sampler and router check."""

    _layer_type = FlintLayer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        if trace:
            raise NotImplementedError("flint: trace")
        if kernels.enabled():
            raise NotImplementedError("flint: --kernels")
        c = Config(export.text_config)
        c.check_max_seq(max_seq)
        ids = list(range(c.layers) if layers is None else sorted(set(layers)))
        validate(export, c, ids, head)
        require_capacity(device, export, c, ids, head, max_seq)
        self.sdpa = ops.sdpa_config(device)
        self._load(export, device, max_seq, ids, head, trace, c)
        self._ranks = {}

    def decode_configs(self, users=1):
        mcs = super().decode_configs(users)
        if "group_sdpa_out" not in mcs:
            import ttnn

            c = self.cfg
            mcs["group_sdpa_out"] = ttnn.create_sharded_memory_config(
                shape=(ceil(c.heads // c.kv_heads / TILE) * TILE, c.head_dim),
                core_grid=ops.user_grid(self.device, users),
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
        return mcs
