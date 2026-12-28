# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3-Omni-MoE text decoder (`qwen3_omni_moe` / `qwen3_omni_moe_text`, e.g. dots.scribe) on one
chip, for text prompts only. The audio tower and any vision tower stay unloaded.

Each decoder layer: RMSNorm, grouped-query attention with per-head RMSNorm on q and k before
HF-style RoPE (Qwen3's attention; no attention biases, no sliding window), then RMSNorm and an MLP,
each with its residual add. Its rotary embedding interleaves three position axes across each head's
frequencies; on text prompts all three axes carry the same token position, reducing it to plain
RoPE. Sparse layers route with a float32 product-and-sum router over all experts (softmax, top k
with ties to the lower id, normalized over the chosen weights when norm_topk_prob), with no router
bias and no shared expert; layers in mlp_only_layers use a dense SwiGLU.

The export stores each expert's gate, up and down matrices; quant4.json declares one format for
every expert's gate and up (`mlp.experts.gate_up_proj`) and one for every down
(`mlp.experts.down_proj`), which Export expands per expert. Routed experts run through
ttnn.sparse_matmul a tile of rows at a time (minicpm5_moe.StockExperts). The host validates the
export and budgets DRAM before any weight moves, tokenizes, schedules and copies token ids;
everything else runs on the device."""

import math
from math import ceil

from .. import kernels, ops
from ..export import ExportError
from ..kv import PagedKV
from . import minicpm5_moe as moe
from .ling3 import SparseMLP as Ling3SparseMLP
from .minicpm5 import MiniCPM5, export_format
from .qwen3 import TILE, Qwen3Layer
from .qwen3 import Config as Qwen3Config

GLU = moe.GLU
TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
ARCHITECTURES = (
    "Qwen3OmniMoeForConditionalGeneration",
    "Qwen3OmniMoeThinkerForConditionalGeneration",
)
_ROPE_KEYS = {
    "type",
    "rope_type",
    "rope_theta",
    "mrope_section",
    "mrope_interleaved",
    "interleaved",
    "partial_rotary_factor",
}


class Config(Qwen3Config):
    """The Qwen3-Omni-MoE text config, refused by name where it leaves what this runner runs."""

    def __init__(self, tc):
        for key, value in (
            ("hidden_act", "silu"),
            ("attention_bias", False),
            ("mlp_bias", False),
            ("o_proj_bias", False),
            ("use_qk_norm", True),
            ("use_sliding_window", False),
            ("sliding_window", None),
            ("tie_word_embeddings", False),
            ("router_score_function", "softmax"),
            ("scoring_func", "softmax"),
            ("routed_scaling_factor", 1.0),
            ("embedding_multiplier", 1.0),
            ("residual_multiplier", 1.0),
            ("logits_scaling", 1.0),
            ("output_multiplier", 1.0),
            ("attention_multiplier", None),
            ("attn_logit_softcapping", None),
            ("final_logit_softcapping", None),
            ("output_soft_cap_temp", None),
        ):
            got = tc.get(key, value)
            if got != value or (type(value) is float and type(got) not in (int, float)):
                raise NotImplementedError(f"qwen3_omni_moe: {key}={got!r}, expected {value!r}")
        for key in (
            "shared_expert_intermediate_size",
            "num_shared_experts",
            "n_shared_experts",
            "pruned_heads",
        ):
            if tc.get(key):
                raise NotImplementedError(f"qwen3_omni_moe: {key}={tc[key]!r}")
        if any(kind != "full_attention" for kind in tc.get("layer_types") or ()):
            raise NotImplementedError("qwen3_omni_moe: layer_types must all be full_attention")
        super().__init__(tc, llama=False)
        self.pad_id = int(tc.get("pad_token_id") or 0)
        self.experts = tc.get("num_experts")
        self.k = tc.get("num_experts_per_tok")
        self.expert = tc.get("moe_intermediate_size")
        self.dense = tc.get("intermediate_size")
        self.norm = tc.get("norm_topk_prob", True)
        self.scale, self.groups = 1.0, (1, 1)
        if type(self.norm) is not bool:
            raise NotImplementedError(f"qwen3_omni_moe: norm_topk_prob={self.norm!r}")
        step = tc.get("decoder_sparse_step", 1)
        if type(step) is not int or step < 1:
            raise NotImplementedError(f"qwen3_omni_moe: decoder_sparse_step={step!r}")
        self.sparse_step = step
        dense = tc.get("mlp_only_layers")
        if dense is None:
            dense = []
        if not isinstance(dense, list) or any(type(i) is not int for i in dense):
            raise NotImplementedError(f"qwen3_omni_moe: mlp_only_layers={dense!r}")
        self.mlp_only = set(dense)
        if type(self.experts) is not int or self.experts < TILE or self.experts % TILE:
            raise NotImplementedError(
                f"qwen3_omni_moe: num_experts={self.experts!r}, not a multiple of 32"
            )
        self.sparse = [
            i not in self.mlp_only and (i + 1) % self.sparse_step == 0 for i in range(self.layers)
        ]
        widths = {
            "hidden_size": self.dim,
            "head_dim": self.head_dim,
            "moe_intermediate_size": self.expert,
        }
        if not all(self.sparse):
            widths["intermediate_size"] = self.dense
        for key, value in widths.items():
            if type(value) is not int or value < TILE or value % TILE:
                raise NotImplementedError(f"qwen3_omni_moe: {key}={value!r}, not a multiple of 32")
        if self.kv_heads <= 0 or self.heads <= 0 or self.heads % self.kv_heads:
            raise NotImplementedError("qwen3_omni_moe: heads must be a multiple of kv heads")
        if self.heads // self.kv_heads > TILE:
            raise NotImplementedError("qwen3_omni_moe: more than 32 query heads per kv head")
        if type(self.k) is not int or not 1 <= self.k <= min(16, self.experts):
            raise NotImplementedError(f"qwen3_omni_moe: num_experts_per_tok={self.k!r}, 1 to 16")

    def _rope_config(self, tc, llama):
        """Default full-width RoPE or interleaved/contiguous M-RoPE (plain RoPE on text)."""
        if tc.get("partial_rotary_factor") not in (None, 1, 1.0):
            raise NotImplementedError(
                f"qwen3_omni_moe: partial_rotary_factor={tc['partial_rotary_factor']!r}"
            )
        rope = {}
        for field in ("rope_scaling", "rope_parameters"):
            spec = tc.get(field)
            if spec is None:
                continue
            if not isinstance(spec, dict):
                raise NotImplementedError(f"qwen3_omni_moe: {field}={spec!r}")
            extra = set(spec) - _ROPE_KEYS
            if extra:
                raise NotImplementedError(f"qwen3_omni_moe: {field}.{min(extra)}")
            if spec.get("partial_rotary_factor") not in (None, 1, 1.0):
                raise NotImplementedError(
                    f"qwen3_omni_moe: {field}.partial_rotary_factor="
                    f"{spec['partial_rotary_factor']!r}"
                )
            for key in ("type", "rope_type"):
                if spec.get(key, "default") != "default":
                    raise NotImplementedError(f"qwen3_omni_moe: {field}.{key}={spec[key]!r}")
            rope.update(spec)
        if tc.get("rope_type", "default") != "default":
            raise NotImplementedError(f"qwen3_omni_moe: rope_type={tc['rope_type']!r}")
        sections = rope.get("mrope_section")
        if sections is not None:
            half = self.head_dim // 2
            interleaved = bool(rope.get("mrope_interleaved") or rope.get("interleaved"))
            if (
                not isinstance(sections, (list, tuple))
                or len(sections) != 3
                or any(type(n) is not int or n < 0 for n in sections)
                or sum(sections) != half
                or (
                    interleaved
                    and any(
                        n and 3 * (n - 1) + axis >= half for axis, n in enumerate(sections) if axis
                    )
                )
            ):
                raise NotImplementedError(
                    f"qwen3_omni_moe: mrope_section={sections!r} for head_dim={self.head_dim}"
                )
        theta = rope.get("rope_theta", tc.get("rope_theta", 1e6))
        if type(theta) not in (int, float) or not 0 < theta < math.inf:
            raise NotImplementedError(f"qwen3_omni_moe: rope_theta={theta!r}")
        return float(theta), None

    def is_sparse(self, i):
        """Whether layer i has the routed experts (else a dense SwiGLU)."""
        return self.sparse[i]


def layer_shapes(c, i):
    """{name: shape} of decoder layer i's tensors, names after `layers.{i}.`."""
    h, q, kv = c.dim, c.heads * c.head_dim, c.kv_heads * c.head_dim
    out = {
        "input_layernorm.weight": (h,),
        "post_attention_layernorm.weight": (h,),
        "self_attn.q_norm.weight": (c.head_dim,),
        "self_attn.k_norm.weight": (c.head_dim,),
        "self_attn.q_proj.weight": (q, h),
        "self_attn.k_proj.weight": (kv, h),
        "self_attn.v_proj.weight": (kv, h),
        "self_attn.o_proj.weight": (h, q),
    }

    def glu(prefix, width):
        for proj in GLU:
            out[f"{prefix}.{proj}.weight"] = (h, width) if proj == "down_proj" else (width, h)

    if not c.is_sparse(i):
        glu("mlp", c.dense)
        return out
    out["mlp.gate.weight"] = (c.experts, h)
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
    """Check the selected text decoder tensors' shapes, dtypes and formats before any upload."""
    if export.manifest.get("online_signs") is not None or export.manifest.get("online_block", 0):
        raise NotImplementedError("qwen3_omni_moe: online weight rotation is unsupported")
    names = export.config.get("architectures") or []
    if any(name not in ARCHITECTURES for name in names):
        raise NotImplementedError(f"qwen3_omni_moe: unsupported architectures {names}")

    def check(name, shape, dtype="BF16"):
        if name not in export.weight_map:
            raise ExportError(f"missing tensor {name}")
        got, stored = tuple(export.shape(name)), export.dtype(name)
        if got != shape or (dtype is not None and stored != dtype):
            raise ExportError(f"{name}: expected {shape} {dtype or ''}, found {got} {stored}")

    records = getattr(export, "records", None) or {}
    for i in layers:
        if not 0 <= i < c.layers:
            raise ValueError(f"qwen3_omni_moe: layer {i} outside 0..{c.layers - 1}")
        prefix = f"{export.prefix}layers.{i}."
        shapes = layer_shapes(c, i)
        for name, shape in shapes.items():
            check(prefix + name, shape, "BF16" if len(shape) == 2 else None)
        expected = {prefix + name for name in shapes}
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
        qkv = {export.formats[(i, f"self_attn.{n}")] for n in ATTENTION[:3]}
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
        if export.head_name == export.embed_name:
            raise NotImplementedError("qwen3_omni_moe: tied LM head is unsupported")
        check(export.head_name, (c.vocab, c.dim), "BF16")
        check(export.embed_name, (c.vocab, c.dim), "BF16")
        check(f"{export.prefix}norm.weight", (c.dim,), None)
        _ = export.head_format


def dram_plan(c, fmt, layers, head, max_seq, banks):
    """(resident bytes per bank, peak scratch bytes per bank, largest allocation per bank) of a
    load: fmt(layer, projection) gives each matrix's format (the head's for layer None)."""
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
        pages(2, c.dim * 2)  # input and post-attention norms
        pages(2, ceil(c.head_dim / TILE) * TILE * 2)  # q_norm and k_norm
        for _ in range(2):  # paged K and V caches
            pages(seq // TILE * c.kv_heads * c.head_dim // TILE, 2048)
        pages(1, ceil(seq // TILE * 4 / 64) * 64)  # page table
        if not c.is_sparse(i):
            for proj in GLU:
                rows, cols = (c.dense, c.dim) if proj == "down_proj" else (c.dim, c.dense)
                tiles(rows, cols, fmt(i, f"mlp.{proj}"))
            continue
        pages((c.experts // TILE) * (c.dim // TILE), 4096)  # router, float32
        for proj in GLU:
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
    phases = [stream + [seq * w * 2 for w in (q + 2 * kv, q, q, 2 * kv, q)]]
    if any(not c.is_sparse(i) for i in layers):
        phases.append(stream + [seq * c.dense * 2] * 3)
    if any(c.is_sparse(i) for i in layers):
        routed = [TILE * c.experts * c.expert * 2] * 3 + [TILE * c.experts * c.dim * 2]
        routed += [TILE * c.experts * c.dim * 4] * 2
        routed += [TILE * c.experts * 4 * (c.k + 2), seq * c.dim * 4]
        routed += [TILE * c.experts * c.dim * 4]  # float32 router products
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
            f"qwen3_omni_moe: {len(layers)} layers, head={head}, max_seq={max_seq} need "
            f"{(resident + peak) * banks:,} DRAM bytes, {free * banks:,} free across {banks} banks "
            f"(largest allocation {block:,} bytes a bank, {largest:,} contiguous)"
        )


def route(logits, cfg):
    """(ids [1, 1, R, k], float32 weights [1, 1, R, k]) of float32 logits [1, 1, R, E] on the
    device: softmax over all experts, top k (ties to the lower id), normalized when
    norm_topk_prob."""
    import ttnn

    probs = ttnn.softmax(
        logits, dim=-1, numeric_stable=True, compute_kernel_config=ops.compute_config("hifi4")
    )
    _, ids = ttnn.topk(logits, cfg.k, dim=-1, stable=True)
    chosen = ttnn.gather(probs, 3, ids)
    ttnn.deallocate(probs)
    if cfg.norm:
        total = ttnn.sum(chosen, dim=3, keepdim=True)
        normed = ttnn.div(chosen, total)
        ttnn.deallocate(chosen)
        ttnn.deallocate(total)
        chosen = normed
    return ids, chosen


class SparseMLP:
    """Routed SwiGLU experts (no shared expert, no router bias) on MiniCPM5's stock path with
    Ling-3.0's float32 product-and-sum router logits."""

    def __init__(self, model, layer):
        import ttnn

        c, ex, dev = model.cfg, model.export, model.device
        self.cfg, self.device = c, dev
        p = f"{ex.prefix}layers.{layer}.mlp."
        stored = ops.matrix(dev, ex.get(p + "gate.weight"), "bf16", kernel=False)
        w = ttnn.typecast(ttnn.transpose(stored, -1, -2), ttnn.float32)
        self.router = ttnn.reshape(w, (1, 1, c.experts, c.dim))
        ttnn.deallocate(stored)
        self.experts = moe.StockExperts(model, layer)

    def logits(self, x):
        """float32 logits [1, 1, R, E] of bf16 rows x: float32 products and an accurate sum."""
        return Ling3SparseMLP.logits(self, x)

    def select(self, x):
        """The chosen expert ids [1, 1, R, k] of rows x (R <= 32) and their weights."""
        import ttnn

        logits = ops.rows(self.logits(x), x.shape[-2])
        ids, w = route(logits, self.cfg)
        ttnn.deallocate(logits)
        return ids, w

    def __call__(self, x, *, residual=None, mc=None):
        """x [1, 1, T, dim]: the routed experts a tile of rows at a time."""
        import ttnn

        n, width = x.shape[-2], x.shape[-1]
        blocks = []
        for start in range(0, n, TILE):
            rows = min(TILE, n - start)
            block = x if rows == n else ttnn.slice(x, [0, 0, start, 0], [1, 1, start + rows, width])
            ids, w = self.select(block)
            y = ops.rows(self.experts(block, ids, w), rows)
            ttnn.deallocate(ids)
            ttnn.deallocate(w)
            if block is not x:
                ttnn.deallocate(block)
            blocks.append(y)
        out = blocks[0] if len(blocks) == 1 else ttnn.concat(blocks, dim=2)
        if len(blocks) > 1:
            for b in blocks:
                ttnn.deallocate(b)
        if residual is not None:
            added = ttnn.add(residual, out)
            ttnn.deallocate(out)
            out = added
        if mc is not None and out.memory_config() != mc:
            moved = ttnn.to_memory_config(out, mc)
            ttnn.deallocate(out)
            out = moved
        return out


class Qwen3OmniMoeLayer(Qwen3Layer):
    """Qwen3's attention (q/k norms before RoPE, no biases) with a sparse or dense MLP."""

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
        if c.is_sparse(i):
            self.mlp = SparseMLP(model, i)
        else:
            self.mlp = ops.SwiGLU(
                dev,
                *(g(f"{p}mlp.{proj}.weight") for proj in GLU),
                [fmt(f"mlp.{proj}") for proj in GLU],
            )
        self.kv = PagedKV(dev, c.kv_heads, c.head_dim, model.max_seq)
        self.attn_prep_k = None


class Qwen3OmniMoe(MiniCPM5):
    """Qwen3-Omni-MoE text decoder on one chip: Qwen3's attention and interface with MiniCPM5's
    float32 head and router check. Eager prefill and decode; no trace or --kernels."""

    _layer_type = Qwen3OmniMoeLayer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        from ..device import chips

        if trace:
            raise NotImplementedError("qwen3_omni_moe: trace")
        if kernels.enabled():
            raise NotImplementedError("qwen3_omni_moe: --kernels")
        if chips(device) != 1:
            raise NotImplementedError("qwen3_omni_moe: more than one chip")
        c = Config(export.text_config)
        c.check_max_seq(max_seq)
        ids = list(range(c.layers) if layers is None else sorted(set(layers)))
        validate(export, c, ids, head)
        require_capacity(device, export, c, ids, head, max_seq)
        self._load(export, device, max_seq, ids, head, False, c, inv=c.inv_freq(max_seq))
        self._ranks = {}

    def verify(self, tokens, pos):
        raise NotImplementedError("qwen3_omni_moe: speculative verification")
