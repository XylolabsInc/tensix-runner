# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""MiniCPM5 MoE (`minicpm5_moe`, MiniCPM5-15B-A2.5B) on one chip.

Each decoder layer: RMSNorm, grouped-query attention with HF-style RoPE over the whole head (no
q/k norm), its output scaled channel by channel by sigmoid(gate) before o_proj, then RMSNorm and
an MLP, each with its residual add. The first `first_k_dense_replace` layers have a dense SwiGLU;
the others a sparse MLP of routed experts and one shared expert (minicpm5_moe.py).

q_proj holds, per head, its head_dim query rows and then its head_dim gate rows (transformers
renames it q_gate_proj and splits it by chunk(2) per head). At load the rows are split by whole
heads into the query matrix, packed with k and v as one [q | k | v] matrix, and the gate matrix.
Each piece is whole BFP blocks and tiles of the stored matrix, so packing moves no value.

The host validates the export and budgets DRAM before any weight moves, tokenizes, schedules and
copies token ids and the sampler's seed; the embedding, RoPE rows, every matrix, the router and
its top k, the head and the token choice (argmax, or temperature, top-k, top-p and the draw) run on
the device."""

import secrets
from math import ceil

import torch

from .. import kernels, ops
from ..device import planned_decode
from ..export import ExportError, check_text_prompt
from ..kv import PagedKV
from .minicpm5_moe import GLU, SparseMLP, expert_format
from .qwen3 import TILE, Qwen3, Qwen3Layer
from .qwen3 import Config as Qwen3Config

TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")


class Config(Qwen3Config):
    """The MiniCPM5 MoE text config, refused where it leaves what this runner implements."""

    def __init__(self, tc):
        for key, value in (
            ("hidden_act", "silu"),
            ("use_gated_attention", True),
            ("attention_bias", False),
            ("mlp_bias", False),
            ("tie_word_embeddings", False),
            ("n_group", 1),
            ("topk_group", 1),
            ("norm_topk_prob", True),
            ("scoring_func", "sigmoid"),
            ("topk_method", "noaux_tc"),
        ):
            if tc.get(key, value) != value:
                raise NotImplementedError(f"minicpm5_moe: {key}={tc[key]!r}, expected {value!r}")
        super().__init__(tc, llama=True)
        self.experts = tc["n_routed_experts"]
        self.k = tc["num_experts_per_tok"]
        self.expert = tc["moe_intermediate_size"]
        self.shared = tc["moe_intermediate_size"] * tc.get("n_shared_experts", 1)
        self.dense = tc["intermediate_size"]
        self.scale = tc["routed_scaling_factor"]
        self.norm, self.groups = True, (1, 1)
        types = tc.get("mlp_layer_types")
        if types is None:
            dense = tc.get("first_k_dense_replace", 1)
            types = ["dense" if i < dense else "sparse" for i in range(self.layers)]
        if len(types) != self.layers or set(types) - {"dense", "sparse"}:
            raise NotImplementedError(f"minicpm5_moe: mlp_layer_types {types!r}")
        self.types = list(types)
        widths = {
            "hidden_size": self.dim,
            "intermediate_size": self.dense,
            "moe_intermediate_size": self.expert,
            "n_routed_experts": self.experts,
            "head_dim": self.head_dim,
        }
        for key, value in widths.items():
            if type(value) is not int or value < TILE or value % TILE:
                raise NotImplementedError(f"minicpm5_moe: {key}={value!r}, not a multiple of 32")
        if self.heads % self.kv_heads:
            raise NotImplementedError("minicpm5_moe: heads must be a multiple of kv heads")
        if type(self.k) is not int or not 1 <= self.k <= min(16, self.experts):
            raise NotImplementedError(f"minicpm5_moe: num_experts_per_tok={self.k!r}, 1 to 16")
        if not 0 < self.scale < 4:
            raise NotImplementedError(f"minicpm5_moe: routed_scaling_factor={self.scale!r}")


def split_query_gate(w, heads, head_dim):
    """The stored q_proj [heads * 2 * head_dim, in] as (query rows, gate rows), each
    [heads * head_dim, in]: per head, the first head_dim rows and the next head_dim rows."""
    qg = w.reshape(heads, 2, head_dim, -1)
    return (
        qg[:, 0].reshape(heads * head_dim, -1).contiguous(),
        qg[:, 1].reshape(heads * head_dim, -1).contiguous(),
    )


def layer_shapes(c, i):
    """{name: (shape, stored dtype)} of decoder layer i's tensors, names after `layers.{i}.`."""
    h, q, kv = c.dim, c.heads * c.head_dim, c.kv_heads * c.head_dim
    out = {
        "input_layernorm.weight": ((h,), None),
        "post_attention_layernorm.weight": ((h,), None),
        "self_attn.q_proj.weight": ((2 * q, h), "BF16"),
        "self_attn.k_proj.weight": ((kv, h), "BF16"),
        "self_attn.v_proj.weight": ((kv, h), "BF16"),
        "self_attn.o_proj.weight": ((h, q), "BF16"),
    }

    def glu(prefix, width):
        for proj in GLU:
            shape = (h, width) if proj == "down_proj" else (width, h)
            out[f"{prefix}.{proj}.weight"] = (shape, "BF16")

    if c.types[i] == "dense":
        glu("mlp", c.dense)
        return out
    out["mlp.gate.weight"] = ((c.experts, h), "BF16")
    out["mlp.gate.e_score_correction_bias"] = ((c.experts,), "F32")
    glu("mlp.shared_experts", c.shared)
    for e in range(c.experts):
        glu(f"mlp.experts.{e}", c.expert)
    return out


def projections(c, i):
    """The matrices quant4.json must give a format for in layer i (names without `.weight`)."""
    return [
        name.removesuffix(".weight")
        for name, (shape, _) in layer_shapes(c, i).items()
        if len(shape) == 2 and name != "mlp.gate.weight"
    ]


def validate(export, c, layers, head):
    """Check the selected tensors' shapes, dtypes and formats before any device allocation."""
    from safetensors import SafetensorError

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
            raise ValueError(f"minicpm5_moe: layer {i} outside 0..{c.layers - 1}")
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
        qkv = {export.formats[(i, f"self_attn.{n}")] for n in ATTENTION[:3]}
        if len(qkv) != 1:
            raise NotImplementedError(f"layer {i}: q, k and v in different formats {qkv}")
        if c.types[i] == "sparse":
            for proj in GLU:
                expert_format(export, i, proj, c)
    if head:
        if export.head_name != "lm_head.weight":
            raise ExportError(
                f"minicpm5_moe: expected the untied lm_head.weight, not {export.head_name}"
            )
        check(export.head_name, (c.vocab, c.dim), "BF16")
        check(export.embed_name, (c.vocab, c.dim), "BF16")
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
    for i in layers:
        q, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
        f = fmt(i, "self_attn.q_proj")
        tiles(c.dim, q + 2 * kv, f)
        tiles(c.dim, q, f)
        tiles(q, c.dim, fmt(i, "self_attn.o_proj"))
        pages(2, c.dim * 2)  # the two norms, one row-major stick each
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
        for proj in GLU:
            rows, cols = (c.shared, c.dim) if proj == "down_proj" else (c.dim, c.shared)
            tiles(rows, cols, fmt(i, f"mlp.shared_experts.{proj}"))
            rows, cols = (c.expert, c.dim) if proj == "down_proj" else (c.dim, c.expert)
            f = fmt(i, f"mlp.experts.0.{proj}")
            if use_kernels and f == "bfp4":
                # moe8 stripes each expert's tiles over the banks (up to a tile row a bank)
                sizes.append(c.experts * ceil(rows / TILE) * ceil(cols / (TILE * banks)) * 576)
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
    q, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
    stream = [seq * c.dim * 2] * 4
    phases = [stream + [seq * w * 2 for w in (q + 2 * kv, q, q, q, 2 * kv, q)]]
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


def export_format(export):
    """fmt(layer, projection) over quant4.json, the head's format for layer None."""

    def fmt(layer, proj):
        return export.head_format if layer is None else export.formats[(layer, proj)]

    return fmt


def require_capacity(device, export, c, layers, head, max_seq):
    """Refuse before uploading weights when DRAM or its largest free block cannot hold the load."""
    import ttnn

    from ..device import info

    banks = info(device).dram_banks
    use_kernels = kernels.enabled()
    resident, peak, block = dram_plan(
        c, export_format(export), layers, head, max_seq, banks, use_kernels
    )
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    free, largest = view.total_bytes_free_per_bank, view.largest_contiguous_bytes_free_per_bank
    if resident + peak > free or block > largest:
        raise ValueError(
            f"minicpm5_moe: {len(layers)} layers, head={head}, max_seq={max_seq} need "
            f"{(resident + peak) * banks:,} DRAM bytes, {free * banks:,} free across {banks} banks "
            f"(largest allocation {block:,} bytes a bank, {largest:,} contiguous)"
        )


class MiniCPM5Layer(Qwen3Layer):
    """Qwen3's decoder layer with the output gate, without q/k norms, and a dense or sparse MLP."""

    _l1_input_norm = True

    def __init__(self, model, i):
        ex, dev, c = model.export, model.device, model.cfg
        self.model, self.i = model, i
        p = f"{ex.prefix}layers.{i}."
        g = ex.get
        self.qkv_fmt = ex.formats[(i, "self_attn.q_proj")]
        query, gate = split_query_gate(g(p + "self_attn.q_proj.weight"), c.heads, c.head_dim)
        qkv = torch.cat([query, g(p + "self_attn.k_proj.weight"), g(p + "self_attn.v_proj.weight")])
        self.wqkv = ops.matrix(dev, qkv, self.qkv_fmt)
        self.wgate = ops.matrix(dev, gate, self.qkv_fmt)
        del query, gate, qkv
        self.o_fmt = ex.formats[(i, "self_attn.o_proj")]
        self.wo = ops.matrix(dev, g(p + "self_attn.o_proj.weight"), self.o_fmt)
        self.attn_norm = ops.norm_weight(dev, g(p + "input_layernorm.weight"))
        self.mlp_norm = ops.norm_weight(dev, g(p + "post_attention_layernorm.weight"))
        if c.types[i] == "dense":
            self.mlp = ops.SwiGLU(
                dev,
                *(g(f"{p}mlp.{proj}.weight") for proj in GLU),
                [ex.formats[(i, f"mlp.{proj}")] for proj in GLU],
            )
        else:
            self.mlp = SparseMLP(model, i)
        self.kv = PagedKV(dev, c.kv_heads, c.head_dim, model.max_seq)
        self.attn_prep_k = None
        if (
            kernels.enabled()
            and isinstance(self.wqkv, kernels.Weight)
            and 1 <= c.heads <= 64
            and 1 <= c.kv_heads <= 32
            and c.head_dim % (2 * TILE) == 0
        ):
            try:
                from attention import prep as _aprep
            except ImportError:
                _aprep = None
            if (
                _aprep is not None
                and hasattr(_aprep, "attention_prep")
                and hasattr(_aprep, "gated_join")
            ):
                self.attn_prep_k = _aprep
        self._gate = None

    def _project_qkv(self, x, decode=False):
        """q, k and v of the normed rows; their output gate is kept for _rest."""
        import ttnn

        mc = (
            ttnn.L1_MEMORY_CONFIG
            if decode and getattr(self, "attn_prep_k", None) is not None
            else None
        )
        self._gate = ops.linear(x, self.wgate, ops.fidelity_for(self.qkv_fmt), mc)
        return super()._project_qkv(x, decode)

    def _rest(self, x, o, next_norm=None):
        """o * sigmoid(gate), then Qwen3's o_proj, residual adds and MLP."""
        import ttnn

        mc_fn = getattr(o, "memory_config", None)
        kw = (
            {"memory_config": o.memory_config()}
            if mc_fn is not None and o.memory_config().buffer_type == ttnn.BufferType.L1
            else {}
        )
        gated = ttnn.multiply(
            self._gate, o, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID], **kw
        )
        ttnn.deallocate(self._gate)
        ttnn.deallocate(o)
        self._gate = None
        return super()._rest(x, gated, next_norm=next_norm)


class MiniCPM5(Qwen3):
    """MiniCPM5 MoE on one chip; Qwen3's interface (prefill, decode, pcc's layer access) with
    device sampling (sampler)."""

    _layer_type = MiniCPM5Layer
    _trace_history_rows = 32
    _trace_scalar_pick = True

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        c = Config(export.text_config)
        c.check_max_seq(max_seq)
        ids = list(range(c.layers) if layers is None else sorted(set(layers)))
        validate(export, c, ids, head)
        require_capacity(device, export, c, ids, head, max_seq)
        self._load(export, device, max_seq, ids, head, trace, c, inv=c.inv_freq(max_seq))
        self._ranks = {}

    def embed(self, ids, rows=None, *, multiplier=1.0):
        import ttnn

        mc = ttnn.L1_MEMORY_CONFIG if rows == 1 and kernels.enabled() else None
        return super().embed(ids, rows=rows, multiplier=multiplier, mc=mc)

    def _decode_layers(self, x, cur, idx, users=1):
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
        return super()._decode_layers(x, cur, idx, users=users)

    def _load_head(self):
        """The head as a fast_linear or ttnn matrix at its format: greedy and sampling both read
        exact float32 logits on the device."""
        ex = self.export
        use_fast = bool(kernels.enabled() and kernels.fast_linear_mod() is not None)
        return ops.matrix(self.device, ex.get(ex.head_name), ex.head_format, kernel=use_fast), None

    def logits(self, h):
        """float32 logits of normed rows h: the head's matmul writes its float32 sums, so close
        logits are not merged by a bf16 rounding before the argmax or the sampler sees them."""
        import ttnn

        if isinstance(self.head, kernels.Weight):
            return self.head(h, "hifi4", ttnn.DRAM_MEMORY_CONFIG, out32=True)
        return ttnn.linear(
            h,
            self.head,
            dtype=ttnn.float32,
            compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=self.device),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _head_top1(self, h):
        """The argmax ids of h's rows (normed) over float32 logits, on the device."""
        import ttnn

        logits = self.logits(h)
        rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        top = ttnn.argmax(rm, dim=3)
        ttnn.deallocate(rm)
        return top

    def router_ids(self, i, x):
        """Layer i's chosen experts for the normed rows x [1, 1, R, dim] (R <= 32), on the device
        and read back as R sorted lists: pcc's router check."""
        import ttnn

        ids, _ = self.layers[i].mlp.select(x)
        rows = x.shape[-2]
        got = ttnn.to_torch(ttnn.typecast(ids, ttnn.uint32)).reshape(-1, self.cfg.k)[:rows]
        return [sorted(int(e) for e in row) for row in got]

    def _rank_row(self, width):
        """float32 [1, 1, 1, width] holding 0, 1, ..., width - 1 on the device."""
        import ttnn

        if width not in self._ranks:
            ranks = torch.arange(width, dtype=torch.float32).reshape(1, 1, 1, width)
            self._ranks[width] = ttnn.as_tensor(
                ranks,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return self._ranks[width]

    def sampler(self, settings):
        """A request's token selector over the last row's logits, on the device: temperature, then
        top-k (ttnn.topk over whole tiles, the ranks past k masked; 0 keeps the vocabulary through
        ttnn.sort), then top-p over the kept tokens in decreasing order (a token stays while the
        tokens before it hold less than top_p), then a seeded uniform draw against their
        cumulative sum. Only the chosen id comes back."""
        import ttnn

        seed = settings.seed if settings.seed is not None else secrets.randbits(32)
        vocab = self.cfg.vocab
        k = min(settings.top_k or vocab, vocab)
        width = min(-(-k // TILE) * TILE, vocab)
        draws = 0

        def select(x):
            nonlocal draws
            h = ops.rms_norm(x, self.final_norm, self.cfg.eps)
            logits = ops.rows(self.logits(h), 1)
            ttnn.deallocate(h)
            scores = ttnn.multiply(logits, 1.0 / max(settings.temperature, 1e-30))
            ttnn.deallocate(logits)
            if width < vocab:
                kept, ids = ttnn.topk(scores, width, dim=-1, largest=True, sorted=True, stable=True)
            else:
                kept, ids = ttnn.sort(scores, dim=-1, descending=True, stable=True)
            ttnn.deallocate(scores)
            if k < width:
                kept = ttnn.where(ttnn.lt(self._rank_row(width), float(k)), kept, float("-inf"))
            probs = ttnn.softmax(kept, dim=-1, numeric_stable=True)
            if settings.top_p < 1:
                before = ttnn.subtract(ttnn.cumsum(probs, 3), probs)
                probs = ttnn.where(ttnn.lt(before, float(settings.top_p)), probs, 0.0)
            cdf = ttnn.cumsum(probs, 3)
            total = ttnn.slice(cdf, [0, 0, 0, width - 1], [1, 1, 1, width])
            u = ttnn.rand(
                (1, 1, 1, 1), self.device, dtype=ttnn.float32, seed=(seed + draws) % 4294967295 + 1
            )
            draws += 1
            above = ttnn.typecast(ttnn.gt(cdf, ttnn.multiply(u, total)), ttnn.float32)
            rank = ttnn.argmax(ttnn.to_layout(above, ttnn.ROW_MAJOR_LAYOUT), dim=3, keepdim=True)
            rank = ttnn.typecast(ttnn.to_layout(rank, ttnn.TILE_LAYOUT), ttnn.uint32)
            token = ttnn.gather(ttnn.typecast(ids, ttnn.uint32), 3, rank)
            return int(ttnn.to_torch(token).reshape(-1)[0])

        return select

    def prefill(self, tokens, *, sample=None):
        """The prompt's KV rows and the token after it: greedy, or drawn by sample."""
        if sample is None:
            return super().prefill(tokens)
        check_text_prompt(getattr(self, "export", None), tokens)
        import ttnn

        self.release_trace()
        x = self.prefill_layers(self.embed(self.ids(tokens)))
        last = len(tokens) - 1
        row = ttnn.slice(x, [0, 0, last, 0], [1, 1, last + 1, self.cfg.dim])
        out = sample(row)
        ttnn.deallocate(x)
        return out

    @planned_decode
    def decode(self, token, pos, *, sample=None):
        """The token after token at pos: greedy, or drawn by sample."""
        import ttnn

        if sample is None:
            return super().decode(token, pos)
        if getattr(self, "_trace", None) is not None:
            self.release_trace()
        x = self._decode_layers(self.embed(self.ids([token]), rows=1), *self.position(pos))
        out = sample(x)
        ttnn.deallocate(x)
        return out


def card_budget(c, fmt, max_seq, card_bytes, banks=8, use_kernels=False):
    """(bytes the whole model needs, the card's bytes, whether it fits) for a card of card_bytes
    in `banks` DRAM banks: the host-side count behind the README's DRAM figures."""
    resident, peak, _ = dram_plan(c, fmt, range(c.layers), True, max_seq, banks, use_kernels)
    need = (resident + peak) * banks
    return need, card_bytes, need <= card_bytes


def recipe(variant):
    """fmt(layer, projection) of a variant: "bfp8" (everything bfloat8_b) or "bfp4" (routed
    experts bfloat4_b, the rest bfloat8_b), as tensix-bfp-gptq's minicpm5 config writes them."""

    def fmt(layer, proj):
        if variant == "bfp4" and proj.startswith("mlp.experts."):
            return "bfp4"
        return "bfp8"

    if variant not in ("bfp8", "bfp4"):
        raise ValueError(f"variant {variant!r}: bfp8 or bfp4")
    return fmt
