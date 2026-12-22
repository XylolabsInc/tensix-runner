# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Ling-3.0-tiny (`bailing_hybrid`, 24 layers) on one chip.

Each decoder layer: RMSNorm and a mixer, then RMSNorm and an MLP, each with its residual add. The
last layer of every `layer_group_size` uses multi-head latent attention (MLA), the others Kimi
Delta Attention (KDA, kda.py). The first `first_k_dense_replace` layers have a dense SwiGLU, the
others 128 routed experts beside one shared expert.

MLA is GLM-4.7-Flash's (glm47.py: a cache of normalized latents and one rotary key per position,
absorbed in decode) with values narrower than the keys and a sigmoid gate per head on the attention
output. Upstream rotates interleaved pairs. The export keeps upstream's row order, but its BFP
blocks were formed with the rotary rows of q_b_proj (each head's last 64) and kv_a_proj_with_mqa
(the last 64) in the order even rows, then odd rows. Loading applies that order, so the blocks pack
exactly and the pairs become the halves that ttnn's HF-style rotary embedding expects.

The router adds the expert bias to sigmoid(logits), keeps the 4 of 8 expert groups with the largest
sum of two best scores, and takes the top 8 experts in them. Their weights are the unbiased
sigmoids over their sum, times 2.5. The experts run through ttnn.sparse_matmul a tile of rows at a
time (minicpm5_moe.StockExperts).

The host validates the export and budgets DRAM before any weight moves, tokenizes, schedules and
copies token ids; everything else runs on the device."""

from copy import copy
from math import ceil

import torch

from .. import kernels, ops
from ..device import planned_decode
from ..export import ExportError
from ..rope import HfRope
from . import glm47
from . import minicpm5_moe as moe
from .glm47_export import BLOCK_ROWS
from .kda import KDA, SEGMENT, Masks
from .minicpm5 import MiniCPM5
from .qwen3 import TILE
from .qwen3 import Config as Qwen3Config

GLU = moe.GLU
TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
KDA_PROJ = ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj", "b_proj", "o_proj")
MLA_PROJ = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "g_proj", "dense")
REORDERED = ("attention.q_b_proj", "attention.kv_a_proj_with_mqa")


class Config(Qwen3Config):
    """The Ling-3.0 text config, refused where it leaves what this runner implements."""

    def __init__(self, tc):
        for key, value in (
            ("hidden_act", "silu"),
            ("use_bias", False),
            ("use_qkv_bias", False),
            ("tie_word_embeddings", False),
            ("no_kda_lora", True),
            ("use_kda_lora", False),
            ("kda_safe_gate", True),
            ("num_kv_heads_for_linear_attn", 0),
            ("short_conv_kernel_size", 4),
            ("group_norm_size", 1),
            ("gated_attention_proj_granularity_type", "head_wise"),
            ("rope_interleave", True),
            ("rope_scaling", None),
            ("use_mla_nope", False),
            ("use_nGPT", False),
            ("value_norm", False),
            ("up_proj_norm", False),
            ("score_function", "sigmoid"),
            ("topk_method", "noaux_tc"),
            ("moe_router_enable_expert_bias", True),
            ("scale_router_input", False),
            ("norm_topk_prob", True),
            ("num_shared_experts", 1),
            ("expert_swiglu_limit_list", None),
            ("share_expert_swiglu_limit_list", None),
            ("num_nextn_predict_layers", 0),
        ):
            if tc.get(key, value) != value:
                raise NotImplementedError(f"bailing_hybrid: {key}={tc[key]!r}, expected {value!r}")
        self.dim, self.layers, self.vocab = (
            tc[k] for k in ("hidden_size", "num_hidden_layers", "vocab_size")
        )
        self.heads, self.head_dim = tc["num_attention_heads"], tc["head_dim"]
        self.kv_heads = self.heads
        self.eps, self.theta = tc["rms_norm_eps"], float(tc["rope_theta"])
        self.max_positions = tc["max_position_embeddings"]
        self.pad_id = int(tc.get("pad_token_id") or 0)
        self.period, self.dense_layers = tc["layer_group_size"], tc["first_k_dense_replace"]
        self.dense, self.expert = tc["intermediate_size"], tc["moe_intermediate_size"]
        self.shared = tc["moe_shared_expert_intermediate_size"]
        self.experts, self.k = tc["num_experts"], tc["num_experts_per_tok"]
        self.scale, self.norm = tc["routed_scaling_factor"], True
        self.groups = (tc["n_group"], tc["topk_group"])
        self.conv, self.lower_bound = 4, tc["kda_lower_bound"]
        self.content, self.rotary = tc["qk_nope_head_dim"], tc["qk_rope_head_dim"]
        self.value = tc["v_head_dim"]
        self.q_rank, self.kv_rank = tc["q_lora_rank"], tc["kv_lora_rank"]
        self.cache_dim = None if self.kv_rank is None else self.kv_rank + self.rotary
        widths = {
            "hidden_size": self.dim,
            "head_dim": self.head_dim,
            "intermediate_size": self.dense,
            "moe_intermediate_size": self.expert,
            "moe_shared_expert_intermediate_size": self.shared,
            "num_experts": self.experts,
            "qk_nope_head_dim": self.content,
            "qk_rope_head_dim": self.rotary,
            "v_head_dim": self.value,
            "q_lora_rank": self.q_rank,
            "kv_lora_rank": self.kv_rank,
        }
        for key, value in widths.items():
            if type(value) is not int or value < TILE or value % TILE:
                raise NotImplementedError(f"bailing_hybrid: {key}={value!r}, not a multiple of 32")
        if tc["num_key_value_heads"] != self.heads:
            raise NotImplementedError("bailing_hybrid: num_key_value_heads != num_attention_heads")
        if type(self.heads) is not int or self.heads < 16 or self.heads % 16:
            raise NotImplementedError(f"bailing_hybrid: {self.heads!r} heads, not a multiple of 16")
        if tc.get("rotary_dim", self.rotary) != self.rotary:
            raise NotImplementedError("bailing_hybrid: rotary_dim != qk_rope_head_dim")
        if self.value > self.content + self.rotary:
            raise NotImplementedError("bailing_hybrid: values wider than the keys")
        if not -5 <= self.lower_bound < 0:  # kda.py's chunks hold e^(16 * 5) in float32
            raise NotImplementedError(f"bailing_hybrid: kda_lower_bound={self.lower_bound!r}")
        groups, keep = self.groups
        if groups < 1 or self.experts % groups or not 1 <= keep <= groups:
            raise NotImplementedError(f"bailing_hybrid: expert groups {self.groups}")
        if not 2 <= self.k <= min(16, keep * (self.experts // groups)):
            raise NotImplementedError(f"bailing_hybrid: num_experts_per_tok={self.k!r}")
        if type(self.period) is not int or self.period < 1:
            raise NotImplementedError(f"bailing_hybrid: layer_group_size={self.period!r}")
        # glm47.Layer names the whole query width head_dim
        self.mla = copy(self)
        self.mla.head_dim = self.content + self.rotary

    def is_mla(self, i):
        """Whether layer i attends over latents (else KDA), as upstream's decoder layer picks."""
        return (i + 1) % self.period == 0 or i >= self.layers // self.period * self.period

    def is_sparse(self, i):
        """Whether layer i has the routed experts (else the dense MLP)."""
        return i >= self.dense_layers


def rotary_order(start, width):
    """Channel numbers 0..start - 1, then the even and the odd channels of the last `width`."""
    tail = torch.arange(start, start + width)
    return torch.cat([torch.arange(start), tail[::2], tail[1::2]])


def device_rows(c, proj, w):
    """A stored [out, in] matrix in the row order its BFP blocks were formed in, which is also the
    order the device computes in: rotary pairs as halves."""
    if proj == "attention.q_b_proj":
        order = rotary_order(c.content, c.rotary)
        return w.reshape(c.heads, len(order), -1)[:, order].reshape(w.shape).contiguous()
    if proj == "attention.kv_a_proj_with_mqa":
        return w[rotary_order(c.kv_rank, c.rotary)].contiguous()
    return w


def layer_shapes(c, i):
    """{name: (shape, stored dtype or None)} of layer i's tensors, names after `layers.{i}.`."""
    h, q = c.dim, c.heads * c.head_dim
    out = {
        "input_layernorm.weight": ((h,), None),
        "post_attention_layernorm.weight": ((h,), None),
    }

    def put(name, *shape, dtype="BF16"):
        out[name] = (shape, dtype)

    if c.is_mla(i):
        put("attention.q_a_proj.weight", c.q_rank, h)
        put("attention.q_a_layernorm.weight", c.q_rank, dtype=None)
        put("attention.q_b_proj.weight", c.heads * (c.content + c.rotary), c.q_rank)
        put("attention.kv_a_proj_with_mqa.weight", c.kv_rank + c.rotary, h)
        put("attention.kv_a_layernorm.weight", c.kv_rank, dtype=None)
        put("attention.kv_b_proj.weight", c.heads * (c.content + c.value), c.kv_rank)
        put("attention.g_proj.weight", c.heads, h)
        put("attention.dense.weight", h, c.heads * c.value)
    else:
        for proj in KDA_PROJ:
            if proj == "o_proj":
                put("attention.o_proj.weight", h, q)
            else:
                put(f"attention.{proj}.weight", c.heads if proj == "b_proj" else q, h)
        for proj in "qkv":
            put(f"attention.{proj}_conv1d.weight", q, 1, c.conv, dtype=None)
        put("attention.A_log", c.heads, dtype=None)
        put("attention.dt_bias", q, dtype=None)
        put("attention.o_norm.weight", c.head_dim, dtype=None)

    def glu(prefix, width):
        for proj in GLU:
            put(f"{prefix}.{proj}.weight", *((h, width) if proj == "down_proj" else (width, h)))

    if not c.is_sparse(i):
        glu("mlp", c.dense)
        return out
    put("mlp.gate.weight", c.experts, h)
    put("mlp.gate.expert_bias", c.experts, dtype=None)
    glu("mlp.shared_experts", c.shared)
    for e in range(c.experts):
        glu(f"mlp.experts.{e}", c.expert)
    return out


def projections(c, i):
    """The matrices layer i packs at a quant4.json format (names without `.weight`)."""
    return [
        name.removesuffix(".weight")
        for name, (shape, _) in layer_shapes(c, i).items()
        if len(shape) == 2 and name != "mlp.gate.weight"
    ]


def validate(export, c, layers, head):
    """Check the selected tensors' shapes, dtypes, formats and row orders before any allocation."""

    def check(name, shape, dtype):
        if name not in export.weight_map:
            raise ExportError(f"missing tensor {name}")
        got, stored = tuple(export.shape(name)), export.dtype(name)
        if got != shape or (dtype is not None and stored != dtype):
            raise ExportError(f"{name}: expected {shape} {dtype or ''}, found {got} {stored}")

    for i in layers:
        if not 0 <= i < c.layers:
            raise ValueError(f"bailing_hybrid: layer {i} outside 0..{c.layers - 1}")
        prefix = f"{export.prefix}layers.{i}."
        shapes = layer_shapes(c, i)
        for name, (shape, dtype) in shapes.items():
            check(prefix + name, shape, dtype)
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
        if c.is_mla(i):
            declared = export.manifest["layers"][str(i)]
            for proj in REORDERED:
                info = declared[proj]
                rows = info.get("block_rows") if isinstance(info, dict) else None
                if export.formats[(i, proj)] != "bf16" and rows != BLOCK_ROWS:
                    raise ExportError(f"layer {i} {proj}: unknown BFP block order {rows!r}")
        else:
            for group in (KDA_PROJ[:3], KDA_PROJ[3:6]):  # each packs as one matrix
                fmts = {export.formats[(i, f"attention.{proj}")] for proj in group}
                if len(fmts) != 1:
                    raise NotImplementedError(f"layer {i}: {group} in different formats {fmts}")
        if c.is_sparse(i):
            for proj in GLU:
                moe.expert_format(export, i, proj, c)
    if head:
        if export.head_name != "lm_head.weight":
            raise ExportError(f"bailing_hybrid: expected lm_head.weight, not {export.head_name}")
        check(export.head_name, (c.vocab, c.dim), None)
        check(export.embed_name, (c.vocab, c.dim), None)
        check(f"{export.prefix}norm.weight", (c.dim,), None)
        _ = export.head_format


def dram_plan(c, fmt, layers, head, max_seq, banks):
    """(resident bytes per bank, peak scratch bytes per bank, largest allocation per bank) of a
    load: fmt(layer, projection) gives each matrix's format (the head's for layer None).
    Interleaved tensors round their pages up per bank; a matrix packs [in, out] in whole tiles.
    Scratch covers a prompt of max_seq rows: each mixer's expanded tensors, a dense MLP's widest
    product, and one tile of rows through the routed experts (every expert active)."""
    sizes = []

    def pages(count, size):
        sizes.append(ceil(count / banks) * size)

    def tiles(rows, cols, f):
        pages(ceil(rows / TILE) * ceil(cols / TILE), TILE_BYTES[f])

    def matrices(i, names, shapes):
        for proj in names:
            out, inputs = shapes[f"{proj}.weight"][0]
            tiles(inputs, out, fmt(i, proj))

    seq = ceil(max_seq / TILE) * TILE
    q = c.heads * c.head_dim
    qk = c.heads * (c.content + c.rotary)
    kv = c.heads * (c.content + c.value)
    for i in layers:
        shapes = layer_shapes(c, i)
        pages(2, c.dim * 2)  # the two norms, row-major sticks
        if c.is_mla(i):
            matrices(i, [f"attention.{proj}" for proj in MLA_PROJ], shapes)
            tiles(c.heads * c.content, c.kv_rank, "bf16")  # the absorbed kv_b, twice
            tiles(c.heads * c.kv_rank, c.value, "bf16")
            pages(2, max(c.q_rank, c.kv_rank) * 2)
            tiles(seq, c.cache_dim, "bf16")  # the latent cache
        else:
            matrices(i, [f"attention.{proj}" for proj in KDA_PROJ], shapes)
            pages((c.conv + c.conv - 1) * 3 * q // TILE, 4096)  # taps and history, float32
            pages(c.heads * (c.head_dim // TILE) ** 2, 4096)  # the state, float32
            pages(2 * c.heads * c.head_dim // TILE, 4096)  # decay scale and bias, float32
            pages(1, c.head_dim * 2)
        if not c.is_sparse(i):
            matrices(i, [f"mlp.{proj}" for proj in GLU], shapes)
            continue
        pages(ceil(c.experts / TILE) * (c.dim // TILE), 4096)  # router, float32
        pages(2 * ceil(c.experts / TILE), 4096)  # bias and expert numbers, float32
        matrices(i, [f"mlp.shared_experts.{proj}" for proj in GLU], shapes)
        for proj in GLU:
            pages(
                c.experts * (c.expert // TILE) * (c.dim // TILE),
                TILE_BYTES[fmt(i, f"mlp.experts.0.{proj}")],
            )
    if layers:
        for _ in range(4):  # RoPE: cos and sin, tiled and row major
            pages(seq * c.rotary // 1024, 2048)
        tiles(c.heads, c.heads * c.value, "bf16")  # MLA's gate spread
        pages(64, 4096)  # KDA's masks
    if head:
        pages(c.vocab, c.dim * 2)  # embedding, row major
        tiles(c.dim, c.vocab, fmt(None, "lm_head"))
        pages(1, c.dim * 2)  # final norm
    stream = [seq * c.dim * 2] * 4
    phases = []
    if any(not c.is_mla(i) for i in layers):
        # projections, the convolution's shifted copies and sum, the heads, the joined output,
        # and one tile of rows in float32 beside two copies of the state
        block = [TILE * 5 * q * 4] * 4 + [c.heads * c.head_dim**2 * 4] * 4
        part = min(seq, SEGMENT)
        phases.append(stream + [part * 3 * q * 4] * 5 + [part * 5 * q * 4] * 3 + block)
    if any(c.is_mla(i) for i in layers):
        phases.append(stream + [seq * w * 2 for w in (qk, qk, qk, kv, kv, qk, qk, qk, qk)])
    if any(not c.is_sparse(i) for i in layers):
        phases.append(stream + [seq * c.dense * 2] * 3)
    if any(c.is_sparse(i) for i in layers):
        routed = [TILE * c.experts * c.expert * 2] * 3 + [TILE * c.experts * c.dim * 2]
        routed += [TILE * c.experts * c.dim * 4] * 2 + [seq * c.shared * 2] * 3
        routed += [TILE * c.experts * 4 * (c.k + 6), seq * c.dim * 4]
        routed += [TILE * c.experts * c.dim * 4]  # the router's products
        phases.append(stream + routed)
    if head:
        phases.append(stream + [TILE * c.vocab * 2] * 2 + [TILE * c.vocab * 4] * 3)
    peak, largest = 0, max(sizes, default=0)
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
            f"bailing_hybrid: {len(layers)} layers, head={head}, max_seq={max_seq} need "
            f"{(resident + peak) * banks:,} DRAM bytes, {free * banks:,} free across {banks} banks "
            f"(largest allocation {block:,} bytes a bank, {largest:,} contiguous)"
        )


def route(logits, bias, cfg):
    """(ids [1, 1, R, k], float32 weights [1, 1, R, k]) of float32 logits [1, 1, R, E] on the
    device. A group's score is the sum of its two best biased scores; the topk_group best groups
    stay (a group tied with the last of them stays too), and the top k biased scores in them are
    the experts, ties to the lower id."""
    import ttnn

    rows, (groups, keep) = logits.shape[-2], cfg.groups
    each = cfg.experts // groups
    scores = ttnn.sigmoid(logits)
    biased = ttnn.add(scores, bias)
    grouped = ttnn.reshape(biased, (1, rows, groups, each))
    best = ttnn.max(grouped, dim=-1, keepdim=True)
    is_best = ttnn.eq(grouped, best)
    # the second best equals the best where two experts share it
    rest = ttnn.max(ttnn.where(is_best, float("-inf"), grouped), dim=-1, keepdim=True)
    shared = ttnn.gt(ttnn.sum(is_best, dim=-1, keepdim=True), 1.5)
    group = ttnn.add(best, ttnn.where(shared, best, rest))  # [1, R, G, 1]
    across = ttnn.repeat(ttnn.transpose(group, 2, 3), (1, 1, groups, 1))
    above = ttnn.sum(ttnn.gt(across, ttnn.repeat(group, (1, 1, 1, groups))), dim=-1, keepdim=True)
    kept = ttnn.repeat(ttnn.lt(above, float(keep)), (1, 1, 1, each))
    kept = ttnn.reshape(kept, (1, 1, rows, cfg.experts))
    _, ids = ttnn.topk(ttnn.where(kept, biased, float("-inf")), cfg.k, dim=-1, stable=True)
    chosen = ttnn.gather(scores, 3, ids)
    total = ttnn.add(ttnn.sum(chosen, dim=3, keepdim=True), 1e-20)
    return ids, ttnn.multiply(ttnn.div(chosen, total), cfg.scale)


class SparseMLP(moe.SparseMLP):
    """MiniCPM5's routed and shared experts behind Ling's group-limited router."""

    bias_name = "gate.expert_bias"

    def __init__(self, model, layer):
        import ttnn

        super().__init__(model, layer)
        c, stored = self.cfg, self.router
        w = ttnn.typecast(ttnn.transpose(stored, -1, -2), ttnn.float32)
        self.router = ttnn.reshape(w, (1, 1, c.experts, c.dim))
        ttnn.deallocate(stored)

    def logits(self, x):
        """float32 logits [1, 1, R, E] of the bf16 rows x: float32 products and an accurate sum.
        A matmul's sums were off by up to 1.4e-3 on ttsim, enough to swap experts whose scores
        nearly tie."""
        import ttnn

        rows = ttnn.transpose(ttnn.typecast(x, ttnn.float32), 1, 2)  # [1, R, 1, dim]
        dots = ttnn.sum(
            ttnn.multiply(rows, self.router),
            dim=3,
            keepdim=True,
            compute_kernel_config=ops.compute_config("hifi4"),
            fast_and_approximate_mode=False,
        )
        return ttnn.transpose(ttnn.transpose(dots, 2, 3), 1, 2)

    def select(self, x):
        """The chosen expert ids [1, 1, R, k] of rows x (R <= 32) and their weights."""
        return route(ops.rows(self.logits(x), x.shape[-2]), self.bias, self.cfg)


class _Block:
    """The norms and the MLP of both layer kinds."""

    def _load_block(self, model, i):
        ex, dev, c = model.export, model.device, model.cfg
        p = f"{ex.prefix}layers.{i}."
        self.model, self.i = model, i
        self.attn_norm = ops.norm_weight(dev, ex.get(p + "input_layernorm.weight"))
        self.mlp_norm = ops.norm_weight(dev, ex.get(p + "post_attention_layernorm.weight"))
        if c.is_sparse(i):
            self.mlp = SparseMLP(model, i)
        else:
            self.mlp = ops.SwiGLU(
                dev,
                *(ex.get(f"{p}mlp.{proj}.weight") for proj in GLU),
                [ex.formats[(i, f"mlp.{proj}")] for proj in GLU],
            )

    def _matrix(self, proj):
        """One attention projection at its format, its rows in device order."""
        m = self.model
        w = m.export.get(f"{m.export.prefix}layers.{self.i}.{proj}.weight")
        return ops.matrix(m.device, device_rows(m.cfg, proj, w), m.export.formats[(self.i, proj)])

    def _add(self, x, y):
        """x + the mixer's output y, then the MLP and its residual add."""
        import ttnn

        n, eps = x.shape[-2], self.model.cfg.eps
        x = ttnn.add(x, ops.rows(y, n))
        h = ops.rows(ops.rms_norm(x, self.mlp_norm, eps), n)
        return ttnn.add(x, ops.rows(self.mlp(h), n))


class KDALayer(_Block):
    def __init__(self, model, i):
        self._load_block(model, i)
        self.mix = KDA(model, i)

    def prefill(self, x, cos, sin, valid=None):
        """x [1, 1, T, dim] from position 0, of which the first `valid` rows are the prompt."""
        n = x.shape[-2]
        h = ops.rows(ops.rms_norm(x, self.attn_norm, self.model.cfg.eps), n)
        return self._add(x, self.mix.prefill(h, n if valid is None else valid))

    def decode(self, x, cos, sin, pos, mcs):
        """x [1, 1, 1, dim]: the step after the last one this layer ran."""
        h = ops.rows(ops.rms_norm(x, self.attn_norm, self.model.cfg.eps), 1)
        return self._add(x, self.mix.decode(h))


def require_paged_mla():
    """Latent decode has no other path here; a prompt runs without the op."""
    import ttnn

    if not hasattr(ttnn.transformer, "paged_flash_multi_latent_attention_decode"):
        raise NotImplementedError("latent attention needs TT-NN's paged flash MLA decode")


class MLALayer(_Block, glm47.Layer):
    def __init__(self, model, i):
        self._load_block(model, i)
        self.cfg = model.cfg.mla
        p = f"{model.export.prefix}layers.{i}.attention."
        self._load_latent(p, [f"attention.{proj}" for proj in MLA_PROJ])

    def _load_latent(self, p, names):
        """The latent norms, the six matrices in MLA_PROJ's order and the absorbed kv_b."""
        import ttnn

        c, ex, dev = self.cfg, self.model.export, self.model.device
        self.q_norm = ops.norm_weight(dev, ex.get(p + "q_a_layernorm.weight"))
        self.kv_norm = ops.norm_weight(dev, ex.get(p + "kv_a_layernorm.weight"))
        self.q_a, self.q_b, self.kv_a, self.kv_b, self.w_gate, self.o_proj = (
            self._matrix(name) for name in names
        )
        kv_b = ex.get(p + "kv_b_proj.weight").reshape(c.heads, c.content + c.value, c.kv_rank)

        def put(w):
            return ttnn.as_tensor(
                w.unsqueeze(0).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.w_uk, self.w_uv = put(kv_b[:, : c.content]), put(kv_b[:, c.content :].mT)
        self.cache = glm47.LatentCache(self.model)
        self._gate = None

    def _normed(self, x, **kw):
        """The normed rows; their output gate is kept for finish."""
        h = super()._normed(x, **kw)
        self._gate = self._output_gate(h)
        return h

    def _output_gate(self, h):
        """Each head's sigmoid gate on all of its channels: [1, 1, n, heads * value]."""
        import ttnn

        gate = ttnn.sigmoid(ops.linear(h, self.w_gate))  # [1, 1, n, heads]
        return ttnn.matmul(
            gate, self.model.spread, compute_kernel_config=ops.compute_config("hifi4")
        )

    def prefill(self, x, cos, sin, valid=None):
        """Attend causally from position zero, overwriting the old prompt's pages. ttnn's SDPA
        takes values as wide as the keys, so the values carry zero channels through it."""
        import ttnn

        c, n = self.cfg, x.shape[-2]
        q, latent, kr = self.project(x, cos, sin, False)
        self.cache.fill(ttnn.concat([latent, kr], dim=3))
        k, v = self.expand(latent, kr)
        if c.value < c.head_dim:
            v = ttnn.pad(v, [(0, 0), (0, 0), (0, 0), (0, c.head_dim - c.value)], 0.0)
        a = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=c.head_dim**-0.5,
            compute_kernel_config=ops.compute_config("hifi4"),
            program_config=self.model.sdpa,
        )
        if c.value < c.head_dim:
            a = ttnn.slice(a, [0, 0, 0, 0], [1, c.heads, n, c.value])
        o = ops.join_heads(a)
        del q, k, v, a, latent, kr
        return self.finish(x, o, n, False)

    def decode(self, x, cos, sin, pos, mcs):
        require_paged_mla()
        return super().decode(x, cos, sin, pos)

    def finish(self, x, o, valid, decode):
        import ttnn

        n = x.shape[-2]
        y = ttnn.multiply(ops.rows(o, n), ops.rows(self._gate, n))
        self._gate = None
        return self._add(x, ops.linear(y, self.o_proj))


class Ling3(MiniCPM5):
    """Ling-3.0-tiny on one chip: Qwen3's interface (prefill, decode, pcc's layer access) with
    MiniCPM5's float32 head and router check. A decode step advances KDA's states, so steps run
    in order from the prompt's end."""

    @staticmethod
    def _layer_type(model, i):
        return (MLALayer if model.cfg.is_mla(i) else KDALayer)(model, i)

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        import ttnn

        from ..device import chips

        if trace:
            raise NotImplementedError("bailing_hybrid: trace")
        if kernels.enabled():
            raise NotImplementedError("bailing_hybrid: --kernels")
        if chips(device) != 1:
            raise NotImplementedError("bailing_hybrid: more than one chip")
        c = Config(export.text_config)
        c.check_max_seq(max_seq)
        ids = list(range(c.layers) if layers is None else sorted(set(layers)))
        validate(export, c, ids, head)
        require_capacity(device, export, c, ids, head, max_seq)
        self.table = ttnn.from_torch(
            torch.arange(max_seq // TILE, dtype=torch.int32)[None], dtype=ttnn.int32, device=device
        )
        self.rope_shard = glm47.height_shard(device, c.rotary)
        self.cache_shard = glm47.height_shard(device, c.cache_dim)
        self.sdpa = ops.sdpa_config(device)
        self.masks = Masks(device)
        self.spread = ttnn.as_tensor(
            torch.eye(c.heads).repeat_interleave(c.value, 1)[None, None].to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._next = None  # the one position the next decode step may take
        self._load(export, device, max_seq, ids, head, trace, c)
        self._ranks = {}

    def _load_rope(self, inv, *, amplitude=None):
        return HfRope(self.device, self.cfg.rotary, self.max_seq, self.cfg.theta)

    def _decode_position(self, idx, shard_mc):
        return self.rope.decode(idx, self.rope_shard)

    def check_prefill(self, i, x, tokens):
        return self.layers[i].prefill(x, *self.rope.prefill(0, x.shape[-2]), len(tokens))

    def prefill_layers(self, x, valid=None):
        cos, sin = self.rope.prefill(0, x.shape[-2])
        for i in sorted(self.layers):
            x = self.layers[i].prefill(x, cos, sin, valid)
        return x

    def prefill(self, tokens, *, sample=None):
        """The prompt's caches and states and the token after it: greedy, or drawn by sample."""
        import ttnn

        n = len(tokens)
        self._next = None
        x = self.prefill_layers(self.embed(self.ids(tokens)), n)
        row = ttnn.slice(x, [0, 0, n - 1, 0], [1, 1, n, self.cfg.dim])
        out = self.greedy(row, 1)[0] if sample is None else sample(row)
        ttnn.deallocate(x)
        self._next = n
        return out

    @planned_decode
    def decode(self, token, pos, *, sample=None):
        if pos != self._next:
            raise ValueError(f"bailing_hybrid: decode at {pos}, KDA's states stand at {self._next}")
        out = super().decode(token, pos, sample=sample)
        self._next = pos + 1
        return out

    def verify(self, tokens, pos):
        raise NotImplementedError("bailing_hybrid: speculative verification")
