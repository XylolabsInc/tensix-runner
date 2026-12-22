# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Raon-1-nano (`raon1_nano`, 24 layers) and Raon-1-mini (`raon1_mini`, 25 layers) on one chip.

The residual is four streams. Around each branch (the mixer, then the MLP) a Raon_mHC site reads
all four, picks the branch's input as their weighted sum, and afterwards mixes the streams with a
4 x 4 matrix per token and adds the branch's output to each at its own weight (StreamMix). In nano
a per-layer input, from an embedding table and a projection of the token's embedding, is then gated
by the streams' mean and added to all four (LayerInput). The streams' mean feeds the final norm.

Mixers: Raon Delta Attention (RDA) is Kimi Delta Attention (kda.py) with a low-rank decay input
and a separate write gate; every fourth layer has multi-head latent attention (glm47.py's cache
and absorbed decode) without position encoding and with a sigmoid gate per output channel.

MLPs: nano's are SwiGLUs. Mini gates with SiTU (Situ), and all its layers but the first route each
token to 6 of 128 experts by sigmoid(logit) + bias, beside one shared expert
(minicpm5_moe.StockExperts). In the layers its config lists, the MoE's output gets a constant
vector scaled for the reasoning effort (Raon1.set_reasoning_effort).

The host validates the export and budgets DRAM before any weight moves, tokenizes, schedules and
copies token ids; everything else runs on the device."""

from copy import copy
from math import ceil

import torch

from .. import kernels, ops
from ..bfp import on_grid
from ..device import planned_decode
from ..export import ExportError
from . import glm47, kda, ling3
from . import minicpm5_moe as moe
from .minicpm5 import MiniCPM5
from .qwen3 import TILE
from .qwen3 import Config as Qwen3Config

GLU = ("gate_proj", "up_proj", "down_proj")
TILE_BYTES = ling3.TILE_BYTES
RDA_PROJ = (*(f"{n}_proj" for n in ("q", "k", "v", "f_a", "f_b", "g", "b", "rda_w", "o")),)
RDA_GATES = ("self_attn.b_proj", "self_attn.rda_w_proj")
MLA_PROJ = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "g_proj", "o_proj")
SITES = ("self_attn_raon_mhc", "mlp_raon_mhc")
STREAMS = 4
GATE, PROJECTION = "per_layer_input_gate.gate", "per_layer_input_gate.projection"
INPUTS = "per_layer_inputs."
NO_THINKING = 0.1  # mini's effort scale with thinking off (upstream's NO_THINKING_ALPHA)
THINKING_OFF = "<think></think>\n\n"  # how the chat template ends such a prompt


def prompt_effort(export, tokens):
    """The reasoning effort a prompt runs at: "none" when the chat template turned thinking off,
    which upstream asks its callers to pass along, else export.reasoning_effort (None: the
    config's default)."""
    if (export.root / "tokenizer.json").is_file():
        tail = _tokenizer(export).decode(list(tokens[-16:]), skip_special_tokens=False)
        if tail.endswith(THINKING_OFF):
            return "none"
    return getattr(export, "reasoning_effort", None)


def _tokenizer(export):
    from ..generate import tokenizer

    if getattr(export, "_effort_tokenizer", None) is None:
        export._effort_tokenizer = tokenizer(export)
    return export._effort_tokenizer


class Config(Qwen3Config):
    """The Raon-1-nano or -mini config, refused where it leaves what this runner implements."""

    moe_module = "moe"

    def __init__(self, tc):
        name = tc.get("model_type")
        mini = name == "raon1_mini"
        for key, value in (
            ("hidden_act", "situ" if mini else "silu"),
            ("mla_use_nope", True),
            ("mla_use_output_gate", True),
            ("raon_mhc_streams", STREAMS),
            ("mla_latent_norm_eps", 1e-6),
            ("per_layer_embedding_layout_version", 2),
            ("moe_router_activation_func", "sigmoid"),
            ("moe_renormalize", True),
            ("num_shared_experts", 1),
        ):
            got = tc.get(key)
            if got is not None and got != value:
                raise NotImplementedError(f"{name}: {key}={got!r}, expected {value!r}")
        self.dim, self.layers, self.vocab = (
            tc[k] for k in ("hidden_size", "num_hidden_layers", "vocab_size")
        )
        rda = tc["rda_config"]
        for key, value in (("conv_kernel_size", 4), ("full_rank_gate", True)):
            if rda.get(key, value) != value:
                raise NotImplementedError(f"{name}: rda_config {key}={rda[key]!r}")
        self.heads, self.head_dim = rda["num_heads"], rda["head_dim"]
        self.kv_heads, self.conv = self.heads, 4
        self.lower_bound = rda.get("gate_lower_bound", -5.0)
        self.decay_rank = tc.get("rda_decay_rank", 128)
        self.eps = tc["rms_norm_eps"]
        self.max_positions = tc["max_position_embeddings"]
        self.pad_id = int(tc.get("pad_token_id") or 0)
        self.dense = tc["intermediate_size"]
        self.layer_dim = 0 if mini else tc["per_layer_embedding_dim"]
        self.experts = tc["num_experts"] if mini else 0
        eps, post = tc.get("raon_mhc_selector_eps"), tc.get("raon_mhc_post_factor")
        self.selector_eps = 1e-5 if eps is None else eps
        self.post = 2.0 if post is None else post
        self.content, self.rotary = tc["qk_nope_head_dim"], tc["qk_rope_head_dim"]
        self.value = tc["v_head_dim"]
        self.q_rank, self.kv_rank = tc["q_lora_rank"], tc["kv_lora_rank"]
        self.cache_dim = self.kv_rank + self.rotary
        widths = {
            "hidden_size": self.dim,
            "rda_config head_dim": self.head_dim,
            "rda_decay_rank": self.decay_rank,
            "intermediate_size": self.dense,
            "qk_nope_head_dim": self.content,
            "qk_rope_head_dim": self.rotary,
            "v_head_dim": self.value,
            "q_lora_rank": self.q_rank,
            "kv_lora_rank": self.kv_rank,
        }
        if mini:
            self._read_moe(tc)
            widths |= {"num_experts": self.experts, "moe_intermediate_size": self.expert}
        else:
            widths["per_layer_embedding_dim"] = self.layer_dim
        for key, value in widths.items():
            if type(value) is not int or value < TILE or value % TILE:
                raise NotImplementedError(f"{name}: {key}={value!r}, not a multiple of 32")
        if self.lower_bound is None or not -5 <= self.lower_bound < 0:
            raise NotImplementedError(f"{name}: gate_lower_bound={self.lower_bound!r}")
        if self.value > self.content + self.rotary:
            raise NotImplementedError(f"{name}: values wider than the keys")
        # upstream numbers the layers from 1
        delta, latent = set(rda["rda_layers"]), set(rda["mla_layers"])
        if delta & latent or not set(range(1, self.layers + 1)) <= delta | latent:
            raise ExportError(f"{name}: rda_layers and mla_layers must split the layers")
        self.latent = {i - 1 for i in latent}
        # glm47.Layer reads its own head count, and calls the whole query width head_dim
        self.mla = copy(self)
        self.mla.heads, self.mla.head_dim = tc["num_attention_heads"], self.content + self.rotary

    def _read_moe(self, tc):
        self.k, self.expert = tc["num_experts_per_token"], tc["moe_intermediate_size"]
        self.shared, self.norm = self.expert, True
        self.scale = tc["routed_scaling_factor"]
        self.situ = (tc["activation_situ_beta"], tc["activation_situ_linear_beta"])
        self.first_sparse, self.every = tc["first_k_dense_replace"], tc["moe_layer_freq"]
        if type(self.k) is not int or not 1 <= self.k <= min(16, self.experts or 0):
            raise NotImplementedError(f"raon1_mini: num_experts_per_token={self.k!r}, 1 to 16")
        stored = tc.get("quantization_config") or {}
        for key, value in (("quant_method", "mxfp8"), ("weight_block_size", [1, 32])):
            if stored.get(key, value) != value:
                raise NotImplementedError(f"raon1_mini: quantization_config {key}={stored[key]!r}")
        self.steering = tc.get("reasoning_effort_steering") or {}
        self.steered = set(self.steering.get("layers", ()))

    def effort_scale(self, effort=None):
        """The reasoning-effort vector's scale, as upstream's set_reasoning_effort picks it: for
        None the config's default effort, for "none" (thinking off) the config's own value if
        above 0, else 0.1, otherwise the named effort's."""
        scales = {k: v for k, v in self.steering.get("alpha", {}).items() if k != "none"}
        default = self.steering.get("default")
        if default == "none":
            raise ValueError("reasoning_effort_steering default cannot be none")
        effort = default if effort is None else effort
        if effort not in (None, "none", *scales):
            raise ValueError(f"reasoning effort {effort!r}: one of {', '.join(['none', *scales])}")
        if not self.steering or effort is None:
            return 0.0
        if effort == "none":
            return float(self.steering.get("alpha", {}).get("none", 0) or NO_THINKING)
        return float(scales[effort])

    def is_mla(self, i):
        """Whether layer i attends over latents (else RDA)."""
        return i in self.latent

    def is_sparse(self, i):
        """Whether layer i has the routed experts (else a dense MLP)."""
        return bool(self.experts) and i >= self.first_sparse and i % self.every == 0

    def is_steered(self, i):
        """Whether layer i's MoE output gets the reasoning-effort vector."""
        return self.is_sparse(i) and i in self.steered


def layer_shapes(c, i):
    """{name: stored shape} of layer i's tensors, names after `layers.{i}.`."""
    h, q, n = c.dim, c.heads * c.head_dim, STREAMS
    out = {"input_layernorm.weight": (h,), "post_attention_layernorm.weight": (h,)}
    for site in SITES:
        out |= {f"{site}.{side}_{end}": () for side in ("alpha",) for end in ("pre", "post")}
        out |= {f"{site}.b_{end}": (n,) for end in ("pre", "post")}
        out |= {f"{site}.phi_{end}": (n, n * h) for end in ("pre", "post")}
        m = (n - 1) ** 2
        out |= {f"{site}.res.alpha_z": (), f"{site}.res.eta": (), f"{site}.res.b_z": (m,)}
        out[f"{site}.res.phi_z"] = (m, n * h)

    def put(name, *shape):
        out[f"self_attn.{name}"] = shape

    if c.is_mla(i):
        heads = c.mla.heads
        put("q_a_proj.weight", c.q_rank, h)
        put("q_a_layernorm.weight", c.q_rank)
        put("q_b_proj.weight", heads * (c.content + c.rotary), c.q_rank)
        put("kv_a_proj_with_mqa.weight", c.kv_rank + c.rotary, h)
        put("kv_a_layernorm.weight", c.kv_rank)
        put("kv_b_proj.weight", heads * (c.content + c.value), c.kv_rank)
        put("g_proj.weight", heads * c.value, h)
        put("o_proj.weight", h, heads * c.value)
    else:
        for name in "qkvg":
            put(f"{name}_proj.weight", q, h)
        for name in "qkv":
            put(f"{name}_conv1d.weight", q, c.conv)
        put("f_a_proj.weight", c.decay_rank, h)
        put("f_b_proj.weight", q, c.decay_rank)
        put("b_proj.weight", c.heads, h)
        put("rda_w_proj.weight", c.heads, h)
        put("o_proj.weight", h, q)
        put("A_log", c.heads)
        put("dt_bias", q)
        put("o_norm.weight", c.head_dim)

    def glu(prefix, width):
        for proj in GLU:
            out[f"{prefix}.{proj}.weight"] = (h, width) if proj == "down_proj" else (width, h)

    if c.is_sparse(i):
        out["moe.gate.weight"] = (c.experts, h)
        out["moe.gate.e_score_correction_bias"] = (c.experts,)
        glu("moe.shared_experts", c.shared)
        for e in range(c.experts):
            glu(f"moe.experts.{e}", c.expert)
        if c.is_steered(i):
            out["moe.reasoning_effort_steering"] = (h,)
    else:
        glu("mlp", c.dense)
    if c.layer_dim:
        out[GATE], out[PROJECTION] = (c.layer_dim, h), (h, c.layer_dim)
        out["per_layer_input_gate.output_norm.weight"] = (h,)
    return out


def projections(c, i):
    """The matrices of layer i that pack at a quant4.json format (names without `.weight`)."""
    return [
        name.removesuffix(".weight")
        for name, shape in layer_shapes(c, i).items()
        if len(shape) == 2
        and "raon_mhc" not in name
        and "conv1d" not in name
        and name != "moe.gate.weight"
    ]


def complete_formats(formats, tc):
    """quant4.json's formats, with one declaration for every expert (`moe.experts.gate_up_proj`,
    `moe.experts.down_proj`) spelled out per expert, and bf16 for the projections it leaves out
    (nano's kv_b_proj)."""
    c, out = Config(tc), {}
    for (i, proj), fmt in formats.items():
        kind = proj.removeprefix("moe.experts.")
        if kind in ("gate_up_proj", *GLU) and kind != proj:
            for name in ("gate_proj", "up_proj") if kind == "gate_up_proj" else (kind,):
                out |= {(i, f"moe.experts.{e}.{name}"): fmt for e in range(c.experts)}
        else:
            out[i, proj] = fmt
    return {(i, proj): "bf16" for i in range(c.layers) for proj in projections(c, i)} | out


def extra_format(export, name):
    """The format of a matrix outside the layers and the head."""
    info = (export.manifest.get("extra") or {}).get(name) or "bf16"
    return info["format"] if isinstance(info, dict) else info


def validate(export, c, layers, head):
    """Check the selected tensors' shapes and formats before any device allocation."""

    def check(name, shape):
        if name not in export.weight_map:
            raise ExportError(f"missing tensor {name}")
        if (got := tuple(export.shape(name))) != shape:
            raise ExportError(f"{name}: expected {shape}, found {got}")

    for i in layers:
        if not 0 <= i < c.layers:
            raise ValueError(f"{export.model_type}: layer {i} outside 0..{c.layers - 1}")
        prefix = f"{export.prefix}layers.{i}."
        shapes = layer_shapes(c, i)
        for name, shape in shapes.items():
            check(prefix + name, shape)
        expected = {prefix + name for name in shapes}
        expected |= {f"{name}_scale_inv" for name in expected if ".moe.experts." in name}
        for name in sorted(export.weight_map):
            if name.startswith(prefix) and name not in expected:
                raise ExportError(f"{name}: unexpected tensor")
        listed = {proj for layer, proj in export.formats if layer == i}
        if unknown := listed - set(projections(c, i)):
            raise ExportError(f"layer {i} {min(unknown)}: not a projection of this layer")
        for group in () if c.is_mla(i) else (("q", "k", "v"), ("b", "rda_w")):
            fmts = {export.formats[(i, f"self_attn.{proj}_proj")] for proj in group}
            if len(fmts) != 1:  # each group packs as one matrix
                raise NotImplementedError(f"layer {i}: {group} in different formats {fmts}")
        for proj in GLU if c.is_sparse(i) else ():
            moe.expert_format(export, i, proj, c)
    if layers and c.layer_dim:
        check(f"{export.prefix}{INPUTS}table", (c.vocab, c.layers * c.layer_dim))
        check(f"{export.prefix}{INPUTS}embedding_projection", (c.layers * c.layer_dim, c.dim))
        check(f"{export.prefix}{INPUTS}projection_norm.weight", (c.layer_dim,))
    if head:
        check(export.head_name, (c.vocab, c.dim))
        check(f"{export.prefix}norm.weight", (c.dim,))
        _ = export.head_format
    if head or c.layer_dim:
        check(export.embed_name, (c.vocab, c.dim))


def dram_plan(c, fmt, layers, head, max_seq, banks):
    """(resident bytes per bank, peak scratch bytes per bank, largest allocation per bank) of a
    load: fmt(layer, projection) gives each matrix's format, the head's for (None, "lm_head") and
    the per-layer projection's for (None, "inputs"). Interleaved tensors round their pages up per
    bank. Scratch covers a prompt of max_seq rows."""
    sizes = []

    def pages(count, size):
        sizes.append(ceil(count / banks) * size)

    def tiles(rows, cols, f):
        pages(ceil(rows / TILE) * ceil(cols / TILE), TILE_BYTES[f])

    seq = ceil(max_seq / TILE) * TILE
    q, heads = c.heads * c.head_dim, c.mla.heads
    for i in layers:
        shapes = layer_shapes(c, i)
        for proj in projections(c, i):
            out, inputs = shapes[proj if proj in shapes else f"{proj}.weight"]
            if proj.startswith("moe.experts.0."):  # stacked: the experts share their pages
                pages(c.experts * (out // TILE) * (inputs // TILE), TILE_BYTES[fmt(i, proj)])
            elif not proj.startswith("moe.experts."):
                tiles(inputs, out, fmt(i, proj))
        if c.is_sparse(i):  # router, bias, expert numbers and the effort vector, float32
            pages(ceil(c.experts / TILE) * (c.dim // TILE), 4096)
            pages(2 * ceil(c.experts / TILE) + c.dim // TILE, 4096)
        pages(3, c.dim * 2)  # the norms, row-major sticks
        for _ in SITES:
            tiles(STREAMS * c.dim, TILE, "bf16")
            pages(6, 4096)  # the selector's constants
        if c.layer_dim:
            pages(c.vocab, c.layer_dim * 2)  # this layer's embedding rows
            tiles(c.dim, c.layer_dim, fmt(None, "inputs"))
            pages(1, c.layer_dim * 2)
        if c.is_mla(i):
            tiles(heads * c.content, c.kv_rank, "bf16")  # the absorbed kv_b
            tiles(heads * c.kv_rank, c.value, "bf16")
            pages(2, max(c.q_rank, c.kv_rank) * 2)
            tiles(seq, c.cache_dim, "bf16")  # the latent cache
            pages(64, 4096)  # its page table, and what allocation rounds up (measured)
        else:
            pages((2 * c.conv - 1) * 3 * q // TILE, 4096)  # taps and history, float32
            pages(c.heads * (c.head_dim // TILE) ** 2, 4096)  # the state
            pages(2 * c.heads * c.head_dim // TILE, 4096)  # decay scale and bias
            pages(1, c.head_dim * 2)
    pages(c.vocab, c.dim * 2)  # embedding, row major
    if layers:
        pages(64, 4096)  # the recurrence's masks
    if head:
        tiles(c.dim, c.vocab, fmt(None, "lm_head"))
        pages(1, c.dim * 2)
    rows = seq * c.dim
    part = min(seq, kda.SEGMENT)  # the rows a branch and the mixing run at once
    # the streams (bf16) before and after a site, the token embeddings, the branch's in and output
    stream = [STREAMS * rows * 2] * 2 + [rows * 2] * 3
    phases = [stream + [STREAMS * rows * 4] * 3]  # reading: float32 streams, squares, products
    # mixing: every stream at every weight in float32, then the sums and the branch's share
    band = part * c.dim * 4
    phases.append(stream + [STREAMS * rows * 2, STREAMS**2 * band] + [STREAMS * band] * 4)
    if any(not c.is_sparse(i) for i in layers):
        phases.append(stream + [part * c.dense * w for w in ((4,) * 5 if c.experts else (2,) * 3)])
    if any(c.is_sparse(i) for i in layers):  # one tile of rows through every expert
        routed = [TILE * c.experts * c.expert * 4] * 6 + [TILE * c.experts * c.dim * 4] * 4
        routed += [TILE * c.experts * 4 * (c.k + 6), rows * 4] + [part * c.shared * 4] * 5
        phases.append(stream + routed)
    if any(not c.is_mla(i) for i in layers):
        block = [TILE * 5 * q * 4] * 4 + [c.heads * c.head_dim**2 * 4] * 4
        phases.append(stream + [part * 3 * q * 4] * 5 + [part * 5 * q * 4] * 3 + block)
    if any(c.is_mla(i) for i in layers):
        qk, kv = heads * (c.content + c.rotary), heads * (c.content + c.value)
        phases.append(stream + [seq * w * 2 for w in (qk, qk, qk, kv, kv, qk, qk, qk, qk)])
    if head:
        phases.append(stream + [TILE * c.vocab * 2] * 2 + [TILE * c.vocab * 4] * 3)
    peak, largest = 0, max(sizes, default=0)
    for phase in phases:
        per_bank = [ceil(n / (4096 * banks)) * 4096 for n in phase]
        peak = max(peak, sum(per_bank))
        largest = max(largest, *per_bank)
    return sum(sizes), peak, largest


def export_format(export):
    """dram_plan's fmt over the export's formats."""

    def fmt(layer, proj):
        if layer is not None:
            return export.formats[(layer, proj)]
        if proj == "lm_head":
            return export.head_format
        return extra_format(export, f"{export.prefix}{INPUTS}embedding_projection")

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
            f"{export.model_type}: {len(layers)} layers, head={head}, max_seq={max_seq} need "
            f"{(resident + peak) * banks:,} DRAM bytes, {free * banks:,} free across {banks} banks "
            f"(largest allocation {block:,} bytes a bank, {largest:,} contiguous)"
        )


def _put(device, t, dtype):
    """A host tensor in tiles in the device's DRAM."""
    import ttnn

    return ttnn.as_tensor(
        t.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _sum(x, dim):
    """An accurate float32 sum over one dimension, kept."""
    import ttnn

    return ttnn.sum(
        x,
        dim=dim,
        keepdim=True,
        compute_kernel_config=ops.compute_config("hifi4"),
        fast_and_approximate_mode=False,
    )


def _banded(f, rows, *tensors):
    """f over kda.SEGMENT rows of the tensors at a time, its results joined along the rows."""
    import ttnn

    def band(t, start):
        a, b, _, d = t.shape
        return ttnn.slice(t, [0, 0, start, 0], [a, b, min(start + kda.SEGMENT, rows), d])

    parts = [f(*(band(t, start) for t in tensors)) for start in range(0, rows, kda.SEGMENT)]
    return ttnn.concat(parts, dim=2) if len(parts) > 1 else parts[0]


def chart_constants():
    """(K [9, 16], B [16], I [16]): the row z maps to the flat E = Q Z Q^T = z @ K for the 4 x 3
    Helmert basis Q, and B = (I + 11^T / 4) / 2."""
    n = STREAMS
    q = torch.zeros(n, n - 1, dtype=torch.float64)
    for k in range(1, n):
        q[:k, k - 1], q[k, k - 1] = 1.0, -float(k)
        q[:, k - 1] /= (k * (k + 1)) ** 0.5
    eye = torch.eye(n, dtype=torch.float64)
    chart = torch.einsum("im,jk->mkij", q, q).reshape((n - 1) ** 2, n * n)
    return chart.float(), (0.5 * (eye + 1 / n)).reshape(-1).float(), eye.reshape(-1).float()


class StreamMix:
    """One Raon_mHC site over streams [1, 4, T, dim] (bf16); its coefficients are float32.

    With z the 4 + 4 + 9 selector outputs of all four streams over their joint RMS: the branch
    reads sum_n sigmoid(pre_n) s_n, and stream i becomes sum_j H_ij s_j + 2 sigmoid(post_i) y,
    where H = (1 - gamma) I + gamma (B + E / (1 + rho)), E = Q Z Q^T and
    rho = max(0, max(-E / B)), which keeps every entry of B + E / (1 + rho) positive."""

    def __init__(self, model, prefix):
        import ttnn

        ex, dev, c = model.export, model.device, model.cfg
        self.cfg, n = c, STREAMS

        def get(name):
            return ex.get(prefix + name)

        w = torch.cat([get("phi_pre"), get("phi_post"), get("res.phi_z")])
        used, m = len(w), len(w) - 2 * n
        # one [dim, 32] matrix per stream; the unused columns are zero
        w = torch.cat([w, w.new_zeros(TILE - used, w.shape[1])]).to(torch.bfloat16)
        self.w = _put(dev, w.view(TILE, n, c.dim).permute(1, 2, 0)[None], ttnn.bfloat16)

        def row(*parts):
            t = torch.cat([p.float().reshape(-1) for p in parts])
            return _put(dev, torch.cat([t, t.new_zeros(TILE - len(t))])[None, None, None], fp32)

        fp32 = ttnn.float32
        alphas = [get(k).float() for k in ("alpha_pre", "alpha_post", "res.alpha_z")]
        self.slope = row(*(a.expand(k) for a, k in zip(alphas, (n, n, m), strict=True)))
        self.shift = row(get("b_pre"), get("b_post"), get("res.b_z"))
        chart, base, eye = chart_constants()
        gamma = get("res.eta").float().sigmoid()
        full = torch.zeros(TILE, TILE)
        full[2 * n : used, : n * n] = chart
        self.chart = _put(dev, full[None, None], fp32)
        self.inverse = row(-1 / base)
        self.fixed = row((1 - gamma) * eye + gamma * base)
        self.gamma = float(gamma)

    def route(self, s):
        """(pre [1, 4, T, 1], post [1, 4, T, 1], mix [4, 4, T, 1]) of the streams."""
        import ttnn

        c, n = self.cfg, STREAMS
        rows = s.shape[-2]
        square = _sum(_sum(ttnn.square(ttnn.typecast(s, ttnn.float32)), 3), 1)
        scale = ttnn.rsqrt(
            ttnn.add(ttnn.multiply(square, 1 / (n * c.dim)), c.selector_eps),
            fast_and_approximate_mode=False,
        )
        z = ttnn.matmul(
            s,
            self.w,
            dtype=ttnn.float32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=s.device()),
        )
        z = ttnn.multiply(_sum(z, 1), scale)
        t = ttnn.add(ttnn.multiply(z, self.slope), self.shift)  # [1, 1, T, 32]
        gates = ttnn.sigmoid(ttnn.slice(t, [0, 0, 0, 0], [1, 1, rows, 2 * n]))
        gates = ttnn.permute(gates, (0, 3, 2, 1))
        pre = ttnn.slice(gates, [0, 0, 0, 0], [1, n, rows, 1])
        post = ttnn.multiply(ttnn.slice(gates, [0, n, 0, 0], [1, 2 * n, rows, 1]), c.post)
        e = kda._matmul(t, self.chart)
        rho = ttnn.relu(ttnn.max(ttnn.multiply(e, self.inverse), dim=-1, keepdim=True))
        e = ttnn.multiply(e, ttnn.multiply(ttnn.reciprocal(ttnn.add(rho, 1.0)), self.gamma))
        mix = ttnn.slice(ttnn.add(e, self.fixed), [0, 0, 0, 0], [1, 1, rows, n * n])
        mix = ttnn.permute(mix, (0, 3, 2, 1))  # [1, 16, T, 1], stream i's weights at 4 i
        return pre, post, ttnn.reshape(mix, (n, n, rows, 1))

    def read(self, s, pre):
        """The branch's input [1, 1, T, dim] (bf16)."""
        import ttnn

        x = _sum(ttnn.multiply(ttnn.typecast(s, ttnn.float32), pre), 1)
        return ttnn.typecast(x, ttnn.bfloat16)

    def write(self, s, y, post, mix):
        """The mixed streams plus the branch's output y [1, 1, T, dim], rounded once to bf16."""
        import ttnn

        rows, dim = s.shape[-2], s.shape[-1]
        if rows > kda.SEGMENT:  # a long prompt's 16 weighted streams would take the most DRAM
            return _banded(self.write, rows, s, y, post, mix)
        s = _sum(ttnn.multiply(ttnn.typecast(s, ttnn.float32), mix), 1)  # [4, 1, T, dim]
        s = ttnn.reshape(s, (1, STREAMS, rows, dim))
        y = ttnn.multiply(ttnn.typecast(y, ttnn.float32), post)
        return ttnn.typecast(ttnn.add(s, y), ttnn.bfloat16)


def clamped_unit(x):
    """x / max(|x|, 1e-6) over the last dimension, float32 (torch's normalize)."""
    import ttnn

    total = ttnn.maximum(_sum(ttnn.square(x), -1), 1e-12)
    return ttnn.multiply(x, ttnn.rsqrt(total, fast_and_approximate_mode=False))


def write_ratio(b, w):
    """sigmoid(b + w) / sigmoid(b), float32, from their logarithms as upstream takes it: finite
    also where both sigmoids underflow."""
    import ttnn

    def minus_log_sigmoid(x):
        return ttnn.softplus(ttnn.neg(x))

    return ttnn.exp(ttnn.subtract(minus_log_sigmoid(b), minus_log_sigmoid(ttnn.add(b, w))))


def pad_gate(w):
    """Zero-fill the last exponent group and any remaining rows of the gate's output tile."""
    return torch.nn.functional.pad(w, (0, 0, 0, -w.shape[0] % TILE))


class RDA(kda.KDA):
    """KDA with the decay input f_b(f_a(x)) and values scaled by the write gate sigmoid(b + w)
    over the erase gate sigmoid(b), which alone scales the state's own part of each update."""

    module = "self_attn"
    unit = staticmethod(clamped_unit)

    def _load_sides(self, ex, i):
        import ttnn

        gamma = ex.get(f"{ex.prefix}layers.{i}.self_attn.o_norm.weight").float()
        self.gamma = _put(self.device, gamma[None, None, None], ttnn.float32)
        self.wfa, self.wfb, self.wg = (self._fused(ex, i, [n]) for n in ("f_a", "f_b", "g"))
        fmt = ex.formats[i, RDA_GATES[0]]
        gates = []
        for proj in RDA_GATES:
            name = ex.name(i, proj)
            gate = pad_gate(ex.get(name))
            if fmt != "bf16" and not on_grid(gate, fmt):
                raise ExportError(f"{name}: values are off the {fmt} grid")
            gates.append(gate)
        self.gate_tiles = gates[0].shape[0]
        self.wbw = ops.matrix(self.device, torch.cat(gates), fmt)

    def _sides(self, h):
        """[f | g | b | w] of the normed rows h; b starts at a whole tile, and so does w."""
        import ttnn

        n = h.shape[-2]
        f = kda._project(kda._project(h, self.wfa), self.wfb)
        parts = [f, kda._project(h, self.wg), kda._project(h, self.wbw)]
        return ttnn.concat([ops.rows(t, n) for t in parts], dim=3)

    def _gate_columns(self, sides, n):
        """b, then w: [1, 2 H, n, 1]."""
        import ttnn

        h, start = self.cfg.heads, 2 * self.width
        b, w = (
            ttnn.slice(sides, [0, 0, 0, a], [1, 1, n, a + h])
            for a in (start, start + self.gate_tiles)
        )
        return ttnn.concat([ttnn.permute(t, (0, 3, 2, 1)) for t in (b, w)], dim=1)

    def _output(self, o, g):
        """KDA's gated norm and projection with the norm and the gate multiplied in float32, as
        upstream does: on nano's layer 0 that takes a fifth off the mixer's error."""
        import ttnn

        mean = ttnn.multiply(_sum(ttnn.square(o), -1), 1 / o.shape[-1])
        scale = ttnn.rsqrt(ttnn.add(mean, self.cfg.eps), fast_and_approximate_mode=False)
        y = ttnn.multiply(ttnn.multiply(ttnn.multiply(o, scale), self.gamma), ttnn.sigmoid(g))
        return ops.linear(ops.join_heads(ttnn.typecast(y, ttnn.bfloat16)), self.wo)

    def _update(self, bw, v, gate):
        import ttnn

        b, w = gate(bw, 0), gate(bw, self.cfg.heads)
        return ttnn.multiply(v, write_ratio(b, w)), ttnn.sigmoid(b)


class RDAMixer:
    def __init__(self, model, i):
        self.eps = model.cfg.eps
        name = f"{model.export.prefix}layers.{i}.input_layernorm.weight"
        self.norm = ops.norm_weight(model.device, model.export.get(name))
        self.rda = RDA(model, i)

    def prefill(self, x, valid):
        return self.rda.prefill(ops.rows(ops.rms_norm(x, self.norm, self.eps), x.shape[-2]), valid)

    def decode(self, x, pos):
        return self.rda.decode(ops.rows(ops.rms_norm(x, self.norm, self.eps), 1))


class LatentMixer(ling3.MLALayer):
    """Latent attention without position encoding: the 64 channels beside the latent join each
    head's key as they are. finish returns the gated output's projection alone."""

    def __init__(self, model, i):
        ex, dev = model.export, model.device
        self.model, self.i, self.cfg = model, i, model.cfg.mla
        p = f"{ex.prefix}layers.{i}."
        self.attn_norm = ops.norm_weight(dev, ex.get(p + "input_layernorm.weight"))
        ling3.require_paged_mla()
        self._load_latent(p + "self_attn.", [f"self_attn.{proj}" for proj in MLA_PROJ])

    def _output_gate(self, h):
        import ttnn

        return ttnn.sigmoid(ops.linear(h, self.w_gate))

    def _rotate(self, t, cos, sin, decode):
        return t

    def _add(self, x, y):
        return ops.rows(y, x.shape[-2])

    def prefill(self, x, valid):
        return super().prefill(x, None, None)

    def decode(self, x, pos):
        return super().decode(x, None, None, pos, None)


class Situ:
    """SiTU gating in float32: a tanh(g / a) sigmoid(g) * b tanh(u / b), rounded to bf16."""

    situ = None  # (a, b), set by _situ

    def _gated(self, g, u):
        import ttnn

        a, b = self.situ
        g, u = ttnn.typecast(g, ttnn.float32), ttnn.typecast(u, ttnn.float32)
        soft = ttnn.multiply(ttnn.tanh(ttnn.multiply(g, 1 / a)), ttnn.sigmoid(g))
        value = ttnn.multiply(ttnn.tanh(ttnn.multiply(u, 1 / b)), a * b)
        return ttnn.typecast(ttnn.multiply(soft, value), ttnn.bfloat16)


def situ_mlps(c):
    """(gated MLP class, routed experts class) with the config's SiTU constants."""
    constants = {"situ": c.situ}
    return (
        type("SituMLP", (Situ, ops.SwiGLU), constants),
        type("SituExperts", (Situ, moe.StockExperts), constants),
    )


class SparseMoe(ling3.SparseMLP):
    """Ling's float32 router logits and MiniCPM5's routing (one group) and experts, with SiTU and
    the reasoning-effort vector."""

    bias_name = "gate.e_score_correction_bias"

    def __init__(self, model, i):
        import ttnn

        c = model.cfg
        self.glu, self.stock = situ_mlps(c)
        super().__init__(model, i)
        self.steer, self.effort = None, c.effort_scale()
        if c.is_steered(i):
            v = model.export.get(f"{model.export.prefix}layers.{i}.moe.reasoning_effort_steering")
            self.steer = _put(model.device, v.float()[None, None, None], ttnn.float32)

    def select(self, x):
        return moe.route(ops.rows(self.logits(x), x.shape[-2]), self.bias, self.cfg)

    def __call__(self, x):
        import ttnn

        y = super().__call__(x)
        if self.steer is None or not self.effort:
            return y
        steer = ttnn.multiply(self.steer, self.effort)
        return ttnn.typecast(ttnn.add(ttnn.typecast(y, ttnn.float32), steer), ttnn.bfloat16)


class LayerInput:
    """The per-layer input p = (RMSNorm(W e) + 16 T[token]) / sqrt(2) of one layer (e the token's
    embedding, T this layer's rows of the table) and its gated write to every stream."""

    def __init__(self, model, i):
        import ttnn

        ex, dev, c = model.export, model.device, model.cfg
        self.cfg, p = c, f"{ex.prefix}layers.{i}.per_layer_input_gate."
        a, b = i * c.layer_dim, (i + 1) * c.layer_dim
        whole = f"{ex.prefix}{INPUTS}"
        self.table = ttnn.as_tensor(
            ex.part(whole + "table")[:, a:b].to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        name = whole + "embedding_projection"
        self.w = ops.matrix(dev, model.input_projection()[a:b], extra_format(ex, name))
        self.w_norm = ops.norm_weight(dev, ex.get(whole + "projection_norm.weight"))
        self.gate = ops.matrix(dev, ex.get(p + "gate"), ex.formats[(i, GATE)])
        self.out = ops.matrix(dev, ex.get(p + "projection"), ex.formats[(i, PROJECTION)])
        self.norm = ops.norm_weight(dev, ex.get(p + "output_norm.weight"))

    def rows(self, ids, e):
        """p [1, 1, T, layer_dim] for ids [1, 32 * tiles] and their embeddings e [1, 1, T, dim]."""
        import ttnn

        n, d = e.shape[-2], self.cfg.layer_dim
        x = ops.rows(ops.rms_norm(ops.linear(e, self.w), self.w_norm, self.cfg.eps), n)
        t = ttnn.embedding(ids, self.table, layout=ttnn.TILE_LAYOUT)
        t = ttnn.reshape(t, (1, 1, n, d), (1, 1, ceil(n / TILE) * TILE, d))
        t = ttnn.multiply(ttnn.typecast(t, ttnn.float32), d**0.5)
        x = ttnn.multiply(ttnn.add(ttnn.typecast(x, ttnn.float32), t), 0.5**0.5)
        return ttnn.typecast(x, ttnn.bfloat16)

    def __call__(self, s, p):
        import ttnn

        n = s.shape[-2]
        g = ops.gelu_tanh(ops.rows(ops.linear(stream_mean(s), self.gate), n))
        y = ops.rows(ops.linear(ttnn.multiply(g, p), self.out), n)
        return ttnn.add(s, ops.rows(ops.rms_norm(y, self.norm, self.cfg.eps), n))


def stream_mean(s):
    """The mean of the streams [1, 4, T, dim]: [1, 1, T, dim] bf16."""
    import ttnn

    total = _sum(ttnn.typecast(s, ttnn.float32), 1)
    return ttnn.typecast(ttnn.multiply(total, 1 / STREAMS), ttnn.bfloat16)


class Layer:
    """A decoder layer over the streams s [1, 4, T, dim] and, in nano, its per-layer input p.
    probe, when set, sees each branch's output as ("mixer" or "mlp", [1, 1, T, dim])."""

    def __init__(self, model, i):
        self.probe = None
        ex, dev, c = model.export, model.device, model.cfg
        p = f"{ex.prefix}layers.{i}."
        self.eps = c.eps
        self.mix = (LatentMixer if model.cfg.is_mla(i) else RDAMixer)(model, i)
        self.around_mix, self.around_mlp = (StreamMix(model, f"{p}{site}.") for site in SITES)
        self.mlp_norm = ops.norm_weight(dev, ex.get(p + "post_attention_layernorm.weight"))
        if c.is_sparse(i):
            self.mlp = SparseMoe(model, i)
        else:
            self.mlp = (situ_mlps(c)[0] if c.experts else ops.SwiGLU)(
                dev,
                *(ex.get(f"{p}mlp.{proj}.weight") for proj in GLU),
                [ex.formats[(i, f"mlp.{proj}")] for proj in GLU],
            )
        self.input = LayerInput(model, i) if c.layer_dim else None

    def _mlp(self, h):
        return ops.rows(self.mlp(h), h.shape[-2])

    def _run(self, s, p, mixer):
        n = s.shape[-2]
        pre, post, mix = self.around_mix.route(s)
        y = mixer(ops.rows(self.around_mix.read(s, pre), n))
        if self.probe is not None:
            self.probe("mixer", y)
        s = self.around_mix.write(s, ops.rows(y, n), post, mix)
        pre, post, mix = self.around_mlp.route(s)
        h = ops.rms_norm(ops.rows(self.around_mlp.read(s, pre), n), self.mlp_norm, self.eps)
        y = _banded(self._mlp, n, ops.rows(h, n))
        if self.probe is not None:
            self.probe("mlp", y)
        s = self.around_mlp.write(s, y, post, mix)
        return s if self.input is None else self.input(s, p)

    def prefill(self, s, p, valid):
        """s from position 0, of which the first `valid` rows are the prompt."""
        return self._run(s, p, lambda x: self.mix.prefill(x, valid))

    def decode(self, s, p, pos):
        """One row: the step after the last one this layer ran."""
        return self._run(s, p, lambda x: self.mix.decode(x, pos))


class Raon1(MiniCPM5):
    """Raon-1-nano or -mini on one chip: Qwen3's interface with MiniCPM5's float32 head. A decode step
    advances RDA's states, so steps run in order from the prompt's end."""

    _layer_type = Layer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        import ttnn

        from ..device import chips

        name = export.model_type
        if trace:
            raise NotImplementedError(f"{name}: trace")
        if kernels.enabled():
            raise NotImplementedError(f"{name}: --kernels")
        if chips(device) != 1:
            raise NotImplementedError(f"{name}: more than one chip")
        c = Config(export.text_config)
        c.check_max_seq(max_seq)
        ids = list(range(c.layers) if layers is None else sorted(set(layers)))
        validate(export, c, ids, head)
        require_capacity(device, export, c, ids, head, max_seq)
        self.table = ttnn.from_torch(
            torch.arange(max_seq // TILE, dtype=torch.int32)[None], dtype=ttnn.int32, device=device
        )
        self.cache_shard = glm47.height_shard(device, c.cache_dim)
        self.sdpa = ops.sdpa_config(device)
        self.masks = kda.Masks(device)
        self._next, self._projection = None, None
        self._load(export, device, max_seq, ids, head, False, c)
        self._projection, self._ranks = None, {}
        if not head and c.layer_dim:  # the per-layer inputs read the token embeddings
            self.embedding = ttnn.as_tensor(
                export.get(export.embed_name).to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

    def _load_rope(self, inv, *, amplitude=None):
        return None

    def set_reasoning_effort(self, effort=None):
        """Mini's reasoning effort: a name in the config, "none" for thinking off, or None for
        the config's default. A prompt with thinking off runs at "none" whatever is set here
        (prompt_effort). pcc's reference follows both."""
        self._scale_effort(effort)
        self.export.reasoning_effort = effort

    def set_prompt_effort(self, tokens):
        """Apply this prompt's effort to the layers for prefill and the following decode."""
        if self.cfg.experts:
            self._scale_effort(prompt_effort(self.export, tokens))

    def _scale_effort(self, effort):
        if not self.cfg.experts:
            if effort not in (None, "none"):
                raise NotImplementedError(f"{self.export.model_type}: reasoning effort {effort!r}")
            return
        scale = self.cfg.effort_scale(effort)
        for i, layer in self.layers.items():
            if self.cfg.is_steered(i):
                layer.mlp.effort = scale

    def input_projection(self):
        """The host's copy of the per-layer projection, decoded once per load."""
        if self._projection is None:
            name = f"{self.export.prefix}{INPUTS}embedding_projection"
            self._projection = self.export.get(name)
        return self._projection

    def _input(self, i, ids, e):
        """Layer i's per-layer input (None in mini)."""
        layer = self.layers[i]
        return None if layer.input is None else layer.input.rows(ids, e)

    def _streams(self, x):
        import ttnn

        return ttnn.repeat(x, ttnn.Shape([1, STREAMS, 1, 1]))

    def stream_rows(self, s):
        """Streams [1, 4, T, dim] as pcc's rows [1, 1, T, 4 dim]."""
        import ttnn

        n, d = s.shape[-2], s.shape[-1]
        parts = [ttnn.slice(s, [0, k, 0, 0], [1, k + 1, n, d]) for k in range(STREAMS)]
        return ttnn.concat(parts, dim=3)

    def _from_rows(self, x):
        import ttnn

        n, d = x.shape[-2], self.cfg.dim
        parts = [ttnn.slice(x, [0, 0, 0, k * d], [1, 1, n, (k + 1) * d]) for k in range(STREAMS)]
        return ttnn.concat(parts, dim=1)

    def per_layer_input(self, i, tokens):
        """Layer i's per-layer input for tokens, read back as [n, layer_dim] float32: pcc's check."""
        import ttnn

        ids = self.ids(tokens)
        p = ttnn.to_torch(self.layers[i].input.rows(ids, self.embed(ids))).float()
        return p.reshape(-1, self.cfg.layer_dim)[: len(tokens)]

    def check_prefill(self, i, x, tokens):
        p = None
        if self.cfg.layer_dim:
            ids = self.ids(tokens)
            p = self._input(i, ids, self.embed(ids))
        return self.stream_rows(self.layers[i].prefill(self._from_rows(x), p, len(tokens)))

    @planned_decode
    def check_decode(self, i, x, token, p):
        e = None
        if self.cfg.layer_dim:
            ids = self.ids([token])
            e = self._input(i, ids, self.embed(ids, rows=1))
        return self.stream_rows(self.layers[i].decode(self._from_rows(x), e, self.position(p)[0]))

    def prefill(self, tokens, *, sample=None):
        """The prompt's caches and states and the token after it: greedy, or drawn by sample."""
        import ttnn

        n, ids = len(tokens), self.ids(tokens)
        self._next = None
        self.set_prompt_effort(tokens)
        e = self.embed(ids)
        s = self._streams(e)
        for i in sorted(self.layers):
            s = self.layers[i].prefill(s, self._input(i, ids, e), n)
        row = ttnn.slice(stream_mean(s), [0, 0, n - 1, 0], [1, 1, n, self.cfg.dim])
        out = self.greedy(row, 1)[0] if sample is None else sample(row)
        self._next = n
        return out

    @planned_decode
    def decode(self, token, pos, *, sample=None):
        if pos != self._next:
            raise ValueError(
                f"{self.export.model_type}: decode at {pos}, RDA's states stand at {self._next}"
            )
        ids, cur = self.ids([token]), self.position(pos)[0]
        e = self.embed(ids, rows=1)
        s = self._streams(e)
        for i in sorted(self.layers):
            s = self.layers[i].decode(s, self._input(i, ids, e), cur)
        row = ops.rows(stream_mean(s), 1)
        out = self.greedy(row, 1)[0] if sample is None else sample(row)
        self._next = pos + 1
        return out

    def verify(self, tokens, pos):
        raise NotImplementedError(f"{self.export.model_type}: speculative verification")
