# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Unlimited-SVG's text decoder on one chip.

The non-MLA path uses Llama attention with full-head RoPE and a causal KV cache. Sparse layers
add a shared SwiGLU to the routed SwiGLUs, weighted by the selected values of the full softmax.
"""

import hashlib
import math

from .. import kernels, ops
from ..device import chips, info
from ..export import ExportError
from ..kv import PagedKV
from .flint import export_format
from .ling3 import SparseMLP as LingSparseMLP
from .minicpm5 import ATTENTION, TILE_BYTES, MiniCPM5
from .minicpm5_moe import GLU, StockExperts, expert_format
from .qwen3 import TILE, Qwen3Layer
from .qwen3 import Config as Qwen3Config

UPSTREAM_MODEL_SHA256 = "fb290a754c1d7723114597a1b8f3401f5c10e07e0d8cfe590a91b707dd576597"


class Config(Qwen3Config):
    """The outer config is passed to DeepseekV2Model. Check the repeated language fields too."""

    def __init__(self, tc):
        tc = {"rms_norm_eps": 1e-6, "max_position_embeddings": 2048, **tc}
        nested = tc.get("language_config", {})
        if not isinstance(nested, dict):
            raise NotImplementedError("unlimited_svg: language_config must be a mapping")
        metadata = {
            "architectures",
            "auto_map",
            "model_type",
            "torch_dtype",
            "transformers_version",
        }
        for key in sorted((tc.keys() & nested.keys()) - metadata):
            if tc[key] != nested[key]:
                raise NotImplementedError(
                    f"unlimited_svg: language_config.{key} disagrees with {key}"
                )
        if tc.get("use_mla", True) is not False:
            raise NotImplementedError("unlimited_svg: use_mla must be false")
        if tc.get("topk_method") != "greedy":
            raise NotImplementedError("unlimited_svg: topk_method must be greedy")
        for key, want in (
            ("q_lora_rank", None),
            ("kv_lora_rank", None),
            ("qk_nope_head_dim", 0),
            ("qk_rope_head_dim", 0),
            ("v_head_dim", 0),
            ("scoring_func", "softmax"),
            ("norm_topk_prob", False),
            ("routed_scaling_factor", 1.0),
            ("ep_size", 1),
            ("n_group", 1),
            ("topk_group", 1),
            ("hidden_act", "silu"),
            ("attention_bias", False),
            ("attention_dropout", 0.0),
            ("mlp_bias", False),
            ("use_bias", False),
            ("qk_norm", False),
            ("use_qk_norm", False),
            ("pretraining_tp", 1),
            ("rope_scaling", None),
            ("rope_parameters", None),
            ("rope_type", "default"),
            ("partial_rotary_factor", 1.0),
            ("rope_interleaved", False),
            ("sliding_window", None),
            ("use_sliding_window", False),
            ("tie_word_embeddings", False),
            ("lm_head", True),
            ("rm_head", False),
            ("use_cache", True),
            ("embedding_multiplier", 1.0),
            ("residual_multiplier", 1.0),
            ("logits_scaling", 1.0),
            ("output_multiplier", 1.0),
            ("attention_multiplier", None),
            ("attn_logit_softcapping", None),
            ("final_logit_softcapping", None),
            ("output_soft_cap_temp", None),
        ):
            got = tc.get(key, nested.get(key, want))
            if got != want or (type(want) is float and type(got) not in (int, float)):
                raise NotImplementedError(f"unlimited_svg: {key}={got!r}, expected {want!r}")
        for key in ("attn_implementation", "_attn_implementation"):
            if tc.get(key, nested.get(key)) not in (None, "eager"):
                raise NotImplementedError(f"unlimited_svg: {key} requires eager MHA")
        for key in (
            "hidden_size",
            "num_attention_heads",
            "num_hidden_layers",
            "vocab_size",
            "max_position_embeddings",
        ):
            if type(tc.get(key)) is not int or tc[key] < 1:
                raise NotImplementedError(f"unlimited_svg: {key} must be a positive integer")
        if any(kind != "full_attention" for kind in tc.get("layer_types") or ()):
            raise NotImplementedError("unlimited_svg: layer_types requires full_attention")
        width, rest = divmod(tc["hidden_size"], tc["num_attention_heads"])
        if rest or width % TILE or tc.get("head_dim", width) != width:
            raise NotImplementedError(
                "unlimited_svg: head_dim must be hidden_size / num_attention_heads in whole tiles"
            )
        kv_heads = tc.get("num_key_value_heads")
        if type(kv_heads) is not int or kv_heads != tc["num_attention_heads"]:
            raise NotImplementedError(
                "unlimited_svg: num_key_value_heads must equal num_attention_heads"
            )
        eps = tc["rms_norm_eps"]
        if type(eps) not in (int, float) or not 0 < eps < math.inf:
            raise NotImplementedError(f"unlimited_svg: rms_norm_eps={eps!r}")
        super().__init__(tc, llama=True)
        self.experts = tc.get("n_routed_experts")
        self.expert = tc.get("moe_intermediate_size")
        self.k = tc.get("num_experts_per_tok")
        self.dense = self.intermediate
        for key, value in (
            ("n_routed_experts", self.experts),
            ("moe_intermediate_size", self.expert),
            ("intermediate_size", self.dense),
        ):
            if type(value) is not int or value < TILE or value % TILE:
                raise NotImplementedError(
                    f"unlimited_svg: {key} must be a positive multiple of {TILE}"
                )
        if type(self.k) is not int or not 1 <= self.k <= self.experts:
            raise NotImplementedError(f"unlimited_svg: num_experts_per_tok={self.k!r}")
        shared = tc.get("n_shared_experts")
        if type(shared) is not int or shared < 1:
            raise NotImplementedError(f"unlimited_svg: n_shared_experts={shared!r}")
        self.shared = self.expert * shared
        self.first_sparse = tc.get("first_k_dense_replace", 0)
        self.frequency = tc.get("moe_layer_freq", 1)
        if type(self.first_sparse) is not int or self.first_sparse < 0:
            raise NotImplementedError(f"unlimited_svg: first_k_dense_replace={self.first_sparse!r}")
        if type(self.frequency) is not int or self.frequency < 1:
            raise NotImplementedError(f"unlimited_svg: moe_layer_freq={self.frequency!r}")

    def _rope_config(self, tc, llama):
        theta = tc.get("rope_theta", 10000.0)
        if type(theta) not in (float, int) or not 0 < theta < math.inf:
            raise NotImplementedError(f"unlimited_svg: rope_theta={theta!r}")
        return theta, None

    def is_sparse(self, i):
        return i >= self.first_sparse and i % self.frequency == 0


def layer_shapes(c, i):
    """The expected PyTorch parameter shapes in one text layer."""
    dim = c.dim
    shapes = {f"self_attn.{proj}.weight": (dim, dim) for proj in ATTENTION}
    shapes.update({f"{norm}.weight": (dim,) for norm in Qwen3Layer._norm_names})

    def glu(stem, width):
        shapes.update({f"{stem}.{proj}.weight": (width, dim) for proj in GLU[:2]})
        shapes[f"{stem}.down_proj.weight"] = (dim, width)

    if c.is_sparse(i):
        shapes["mlp.gate.weight"] = (c.experts, dim)
        glu("mlp.shared_experts", c.shared)
        for e in range(c.experts):
            glu(f"mlp.experts.{e}", c.expert)
    else:
        glu("mlp", c.dense)
    return shapes


def validate(export, c, layers, head=True):
    """Validate the text tensors using their headers, before packing or uploading them."""
    if export.prefix != "model.":
        raise ExportError(
            f"unlimited_svg: expected text tensors under model., got {export.prefix!r}"
        )

    def check(name, want):
        part = export.part(name)
        got, dtype = tuple(part.get_shape()), part.get_dtype()
        if got != want or dtype != "BF16":
            raise ExportError(f"{name}: expected {want} BF16, found {got} {dtype}")

    for i in layers:
        if not 0 <= i < c.layers:
            raise ValueError(f"unlimited_svg: layer {i} outside 0..{c.layers - 1}")
        prefix = f"model.layers.{i}."
        shapes = layer_shapes(c, i)
        for name, shape in shapes.items():
            check(prefix + name, shape)
        for name in export.weight_map:
            if name.startswith(prefix) and name.removeprefix(prefix) not in shapes:
                if name.endswith(".bias"):
                    raise NotImplementedError(f"{name}: bias")
                raise ExportError(f"{name}: unexpected text tensor")
    if head:
        if export.head_name != "lm_head.weight":
            raise ExportError("unlimited_svg: expected a separate lm_head.weight")
        check("lm_head.weight", (c.vocab, c.dim))
        check("model.embed_tokens.weight", (c.vocab, c.dim))
        check("model.norm.weight", (c.dim,))
        if "lm_head.bias" in export.weight_map:
            raise NotImplementedError("unlimited_svg: lm_head.bias")

    fmts = export.formats
    for i in layers:
        for name, shape in layer_shapes(c, i).items():
            if len(shape) == 2 and (i, name.removesuffix(".weight")) not in fmts:
                raise ExportError(f"model.layers.{i}.{name}: missing projection format")
        qkv = {fmts[i, f"self_attn.{proj}"] for proj in ATTENTION[:3]}
        if len(qkv) != 1:
            raise NotImplementedError(
                f"unlimited_svg: layer {i} has mixed QKV formats {sorted(qkv)}"
            )
        if c.is_sparse(i):
            for proj in GLU:
                expert_format(export, i, proj, c)


def dram_plan(c, fmt, layers, head, max_seq, banks):
    """Per-bank resident bytes, peak workspace, and largest allocation for an aligned context."""
    resident = []

    def pages(n, size):
        return (n + banks - 1) // banks * size

    def tiles(rows, cols, kind, copies=1):
        count = copies * math.ceil(rows / TILE) * math.ceil(cols / TILE)
        resident.append(pages(count, TILE_BYTES[kind]))

    def glu(i, stem, width, copies=1):
        for proj in GLU:
            tiles(c.dim, width, fmt(i, f"{stem}.{proj}"), copies)

    dim = c.dim  # Q, K and V each have dim columns in MHA
    sparse = [i for i in layers if c.is_sparse(i)]
    for i in layers:
        tiles(dim, 3 * dim, fmt(i, "self_attn.q_proj"))
        tiles(dim, dim, fmt(i, "self_attn.o_proj"))
        resident += [pages(dim // TILE, 64)] * 2  # norm sticks
        for _ in range(2):
            tiles(max_seq, dim, "bf16")  # paged K and V
        resident.append(pages(1, math.ceil(max_seq // TILE * 4 / 64) * 64))
        if c.is_sparse(i):
            resident.extend(pages(n, 4096) for n in (c.experts * dim // 1024, c.experts // TILE))
            glu(i, "mlp.shared_experts", c.shared)
            glu(i, "mlp.experts.0", c.expert, copies=c.experts)
        else:
            glu(i, "mlp", c.dense)
    for _ in range(2):
        tiles(max_seq, c.head_dim, "bf16")  # tiled cos and sin
        resident.append(pages(max_seq, c.head_dim * 2))  # the decode gather's row-major copy
    if head:
        resident.extend((pages(c.vocab, dim * 2), pages(dim // TILE, 64)))
        tiles(dim, c.vocab, fmt(None, "lm_head"))

    # Allow the full prompt's activations and one tile through all routed experts at once.
    stream = [max_seq * dim * 2] * 4
    phases = [stream + [max_seq * dim * 2] * 10]
    if len(layers) > len(sparse):
        phases.append(stream + [max_seq * c.dense * 2] * 3)
    if sparse:
        rows = TILE * c.experts
        phases.append(
            stream
            + [max_seq * c.shared * 2] * 3
            + [max_seq * dim * 2]
            + [rows * c.expert * 2] * 3
            + [rows * dim * 4] * 3
            + [rows * max(TILE, c.k) * 4] * 3
        )
    if head:
        phases.append(stream + [TILE * math.ceil(c.vocab / TILE) * TILE * 4] * 2)
    scratch = [[pages(math.ceil(n / 4096), 4096) for n in phase] for phase in phases]
    return sum(resident), max(map(sum, scratch)), max(*resident, *(max(p) for p in scratch))


def require_capacity(device, export, c, layers, head, max_seq):
    import ttnn

    banks = info(device).dram_banks
    resident, peak, block = dram_plan(c, export_format(export), layers, head, max_seq, banks)
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    free, contiguous = view.total_bytes_free_per_bank, view.largest_contiguous_bytes_free_per_bank
    if resident + peak > free or block > contiguous:
        raise MemoryError(
            f"unlimited_svg: max_seq={max_seq} needs {(resident + peak) * banks:,} DRAM bytes, "
            f"{free * banks:,} free across {banks} banks "
            f"(largest allocation {block:,} bytes per bank, {contiguous:,} contiguous)"
        )


def swiglu(model, i, stem):
    ex = model.export
    base = f"{ex.prefix}layers.{i}.{stem}."
    return ops.SwiGLU(
        model.device,
        *(ex.get(base + p + ".weight") for p in GLU),
        [ex.formats[i, f"{stem}.{p}"] for p in GLU],
    )


class SparseMLP(LingSparseMLP):
    """Stock experts behind the bias-free greedy softmax router."""

    def __init__(self, model, i):
        import ttnn

        c, ex, dev = model.cfg, model.export, model.device
        self.cfg, self.device, self.kernel = c, dev, False
        w = ex.get(f"{ex.prefix}layers.{i}.mlp.gate.weight").float()
        self.router = ttnn.as_tensor(
            w.reshape(1, 1, c.experts, c.dim),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.shared = swiglu(model, i, "mlp.shared_experts")
        self.experts = StockExperts(model, i)

    def select(self, x):
        import ttnn

        # Rank by the logits: softmax keeps their order, but TT-NN's softmax rounds near ties away.
        logits = ops.rows(self.logits(x), x.shape[-2])
        _, ids = ttnn.topk(logits, self.cfg.k, dim=-1, stable=True)
        scores = ttnn.softmax(
            logits,
            dim=-1,
            numeric_stable=True,
            compute_kernel_config=ops.compute_config("hifi4"),
        )
        ttnn.deallocate(logits)
        values = ttnn.gather(scores, 3, ids)
        ttnn.deallocate(scores)
        return ids, values


class Layer(Qwen3Layer):
    def __init__(self, model, i):
        ex, dev, c = model.export, model.device, model.cfg
        self.model, self.i = model, i
        self.head_sharded, self.attn_prep_k = False, None
        self.local_heads, self.local_kv_heads = c.heads, c.kv_heads
        p = f"{ex.prefix}layers.{i}."
        self.wqkv = self._load_qkv(p, lambda proj: ex.formats[i, proj])
        self.o_fmt = ex.formats[i, "self_attn.o_proj"]
        self.wo = ops.matrix(dev, ex.get(p + "self_attn.o_proj.weight"), self.o_fmt)
        self.attn_norm = ops.norm_weight(dev, ex.get(p + "input_layernorm.weight"))
        self.mlp_norm = ops.norm_weight(dev, ex.get(p + "post_attention_layernorm.weight"))
        self.mlp = SparseMLP(model, i) if c.is_sparse(i) else swiglu(model, i, "mlp")
        self.kv = PagedKV(dev, c.kv_heads, c.head_dim, model.max_seq)


class UnlimitedSVG(MiniCPM5):
    _layer_type = Layer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        if trace:
            raise NotImplementedError("unlimited_svg: --trace")
        if kernels.enabled():
            raise NotImplementedError("unlimited_svg: --kernels")
        if chips(device) != 1:
            raise NotImplementedError("unlimited_svg: --chips must be 1")
        c = Config(export.text_config)
        c.check_max_seq(max_seq)
        ids = list(range(c.layers) if layers is None else sorted(set(layers)))
        validate(export, c, ids, head)
        require_capacity(device, export, c, ids, head, max_seq)
        self._load(export, device, max_seq, ids, head, trace, c)
        self._ranks = {}


def _upstream_layers(root, attention):
    """Load the upstream decoder and MoE definitions without the old FlashAttention imports."""
    import ast
    import warnings
    from typing import Optional

    import numpy as np
    import torch
    from transformers import LlamaConfig
    from transformers.activations import ACT2FN

    path = root / "modeling_deepseekv2.py"
    if not path.is_file():
        raise ExportError(f"unlimited_svg PCC needs the upstream file {path}")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != UPSTREAM_MODEL_SHA256:
        raise ExportError(f"{path}: unlimited_svg PCC requires the published modeling code")
    names = {
        "DeepseekV2RMSNorm",
        "DeepseekV2MLP",
        "MoEGate",
        "AddAuxiliaryLoss",
        "DeepseekV2MoE",
        "DeepseekV2DecoderLayer",
    }
    tree = ast.parse(source, filename=str(path))
    tree.body = [
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names
    ]
    if {node.name for node in tree.body} != names:
        raise ExportError(f"{path}: missing upstream text decoder definitions")
    scope = {
        "__name__": __name__,
        "torch": torch,
        "nn": torch.nn,
        "F": torch.nn.functional,
        "dist": torch.distributed,
        "np": np,
        "math": math,
        "warnings": warnings,
        "Optional": Optional,
        "Tuple": tuple,
        "ACT2FN": ACT2FN,
        "DeepseekV2Config": LlamaConfig,
        "ATTENTION_CLASSES": {"mha_eager": attention},
    }
    exec(compile(tree, str(path), "exec"), scope)  # noqa: S102 (code of an export the user trusts)
    return scope["DeepseekV2DecoderLayer"], scope["DeepseekV2RMSNorm"]


def load_reference(export, layers=None):
    """Upstream DeepseekV2DecoderLayer and LlamaAttention in FP32 on the CPU.

    Transformers' Llama supplies the causal mask, position embeddings, cache and LM head.
    The adapters bridge the argument and return conventions of the upstream decoder layer.
    Parameter names are the upstream modules' state dict names.
    """
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.models.llama.modeling_llama import LlamaAttention, LlamaRotaryEmbedding

    from ..pcc import guard_reference_prompt

    class Attention(LlamaAttention):
        def forward(
            self,
            hidden_states,
            attention_mask,
            past_key_value,
            position_ids,
            use_cache,
            output_attentions,
            **kwargs,
        ):
            out, weights = super().forward(
                hidden_states, attention_mask=attention_mask, cache=past_key_value, **kwargs
            )
            return out, weights, past_key_value

    decoder_layer, rms_norm = _upstream_layers(export.root, Attention)

    class DecoderLayer(decoder_layer):
        def forward(self, hidden_states, cache=None, **kwargs):
            return super().forward(hidden_states, past_key_value=cache, **kwargs)[0]

    tc = export.text_config
    cfg = LlamaConfig(
        vocab_size=tc["vocab_size"],
        hidden_size=tc["hidden_size"],
        intermediate_size=tc["intermediate_size"],
        num_hidden_layers=max(layers) + 1 if layers else tc["num_hidden_layers"],
        num_attention_heads=tc["num_attention_heads"],
        num_key_value_heads=tc["num_key_value_heads"],
        max_position_embeddings=tc.get("max_position_embeddings", 2048),
        rms_norm_eps=tc.get("rms_norm_eps", 1e-6),
        rope_parameters={"rope_type": "default", "rope_theta": tc.get("rope_theta", 10000.0)},
        hidden_act=tc.get("hidden_act", "silu"),
        bos_token_id=tc.get("bos_token_id", 100000),
        eos_token_id=tc.get("eos_token_id", 100001),
        pad_token_id=tc.get("pad_token_id"),
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    # The fields read by upstream's layer, MoE and gate, with DeepseekV2Config's defaults.
    for key, value in {
        "use_mla": True,
        "n_routed_experts": None,
        "n_shared_experts": None,
        "num_experts_per_tok": None,
        "moe_intermediate_size": 1407,
        "moe_layer_freq": 1,
        "first_k_dense_replace": 0,
        "ep_size": 1,
        "routed_scaling_factor": 1.0,
        "scoring_func": "softmax",
        "topk_method": "gready",
        "norm_topk_prob": False,
        "n_group": None,
        "topk_group": None,
        "aux_loss_alpha": 0.001,
        "seq_aux": True,
    }.items():
        setattr(cfg, key, tc.get(key, value))

    with torch.device("meta"):
        model = LlamaForCausalLM(cfg)
        model.model.layers = torch.nn.ModuleList(
            DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)
        )
        model.model.norm = rms_norm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    model.model.rotary_emb = LlamaRotaryEmbedding(cfg)
    target, prefix = (model.model, "model.") if layers else (model, "")
    state = {name: export.get(prefix + name).float() for name in target.state_dict()}
    target.load_state_dict(state, strict=True, assign=True)
    guard_reference_prompt(model.model, export)
    return model.eval()
