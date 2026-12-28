# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Layer and model checks against transformers on the same export (the `ref` extra).

The reference runs the export on the CPU and records every decoder layer's input and
output at every position. For each checked layer, the device layer gets the reference's input rows:
a prefill over the first T positions, then one decode step per later position on the KV rows the
prefill wrote. Each output is compared with the reference's by the Pearson correlation (PCC) and
the largest absolute difference. The whole-model check compares greedy tokens step by step, the
device decoding transformers' tokens."""

import json
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

from .export import check_text_prompt
from .models import FAMILIES

RAON = ("raon1_nano", "raon1_mini")


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))


def prompt_tokens(export, n, explicit=None):
    """The first n tokens of a fixed English text, from the export's tokenizer, after the BOS token
    where the chat template starts with one (Gemma)."""
    if explicit is not None:
        try:
            ids = (
                json.loads(Path(explicit[1:]).read_text())
                if explicit.startswith("@")
                else [int(token) for token in explicit.split(",")]
            )
        except (OSError, ValueError) as e:
            raise ValueError(f"--prompt-ids: {e}") from e
        vocab = export.text_config["vocab_size"]
        if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < vocab for i in ids):
            raise ValueError(f"--prompt-ids must contain token IDs in 0..{vocab - 1}")
        if len(ids) < n:
            raise ValueError(f"--prompt-ids contains {len(ids)} tokens, need {n}")
        prompt = ids[:n]
        check_text_prompt(export, prompt)
        return prompt

    from . import generate

    tok = generate.tokenizer(export)
    text = (
        "The Tensix core pairs five small RISC-V processors with a matrix engine and a vector "
        "engine. Data moves between cores over two networks on chip, and each core keeps its "
        "working set in about one and a half megabytes of local SRAM. Large models stream their "
        "weights from DRAM for every token, so decode speed is set by memory bandwidth."
    )
    bos = generate.template_bos(export, tok)
    passage = tok.encode(text, add_special_tokens=False).ids
    model_type = getattr(export, "model_type", None)
    if (model_type in ("lfm2", "lfm3") or FAMILIES.get(model_type) == "pebble") and passage:
        passage *= max(1, -(-(n - len(bos)) // len(passage)))
    ids = bos + passage
    assert len(ids) >= n, f"the text has {len(ids)} tokens, fewer than {n}"
    prompt = ids[:n]
    check_text_prompt(export, prompt)
    return prompt


def reference_overrides(model, overrides=None):
    """Fix both Transformers LongRoPE regimes to the runner's allocated context."""
    cfg = getattr(model, "cfg", None)
    if getattr(cfg, "rope_type", None) != "longrope":
        return overrides
    factors = cfg.longrope_factors(model.max_seq)
    rope = {
        **cfg.rope_scaling,
        "rope_theta": cfg.theta,
        "short_factor": list(factors),
        "long_factor": list(factors),
        "attention_factor": cfg.rope_gain,
    }
    out = {**(overrides or {}), "rope_parameters": rope}
    if model.export.tied and model.export.head_name != model.export.embed_name:
        out["tie_word_embeddings"] = False
    return out


def _nemotron_reference(export, last=None):
    """Load the native CPU model, or its backbone through layer last for a layer check.

    The index holds one matrix per expert. Native transformers stores a single parameter per
    direction, with experts on axis zero. Fill that parameter directly in numeric order.
    """
    from transformers import NemotronHConfig, NemotronHForCausalLM

    from .export import ExportError

    raw = dict(export.text_config)
    raw.pop("hybrid_override_pattern", None)
    raw.pop("layer_types", None)
    native = {
        "attention": "full_attention",
        "mamba": "linear_attention",
        "moe": "moe",
        "mlp": "mlp",
    }
    schedule = export.layout.cfg.types
    raw["layers_block_type"] = [native[k] for k in schedule[: None if last is None else last + 1]]
    raw["num_hidden_layers"] = len(raw["layers_block_type"])
    cfg = NemotronHConfig.from_dict(raw)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        model = NemotronHForCausalLM(cfg)
    target = model if last is None else model.model
    state = {}
    for key, parameter in target.state_dict().items():
        relative = key.removeprefix("model.")
        name = key if key == "lm_head.weight" else export.prefix + relative
        if ".mixer.experts." in name:
            prefix, direction = name.rsplit(".", 1)
            value = torch.empty(parameter.shape, dtype=torch.float32)
            for e, dest in enumerate(value.unbind()):
                dest.copy_(export.get(f"{prefix}.{e}.{direction}.weight"))
        else:
            if name not in export.weight_map:
                raise ExportError(f"missing native reference weight {name}")
            value = export.get(name).float()
        state[key] = value
    target.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def _lfm3_reference(export, overrides=None, layers=None):
    try:
        import transformers
    except ImportError as e:
        raise ImportError("LFM3 PCC requires transformers>=5.25.0") from e
    from packaging.version import Version

    if Version(transformers.__version__) < Version("5.25.0"):
        raise ImportError("LFM3 PCC requires transformers>=5.25.0")
    from transformers import Lfm3Config, Lfm3ForCausalLM
    from transformers.models.lfm3.modeling_lfm3 import Lfm3RotaryEmbedding

    from .models.lfm3 import suppressed_ids

    raw = {**export.text_config, **(overrides or {})}
    # Liquid's default partial RoPE uses the same zero-tail layout as proportional RoPE.
    raw["rope_parameters"] = {kind: dict(rope) for kind, rope in raw["rope_parameters"].items()}
    for rope in raw["rope_parameters"].values():
        if rope["rope_type"] == "default" and rope.get("partial_rotary_factor", 1.0) != 1:
            rope["rope_type"] = "proportional"
    if layers:
        depth = max(layers) + 1
        raw.update(num_hidden_layers=depth, layer_types=raw["layer_types"][:depth])
    cfg = Lfm3Config.from_dict(raw)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Lfm3ForCausalLM(cfg)
    model.model.rotary_emb = Lfm3RotaryEmbedding(cfg)
    target = model.model if layers else model
    state = {}
    for key in target.state_dict():
        if key == "lm_head.weight":
            name = export.head_name
        else:
            name = export.prefix + key.removeprefix("model.")
            if ".self_attn.g_proj." in name and name not in export.weight_map:
                name = name.replace(".self_attn.g_proj.", ".self_attn.gate_proj.")
        state[key] = export.get(name).float()
    target.load_state_dict(state, strict=True, assign=True)
    model._tensix_suppressed_ids = suppressed_ids(export.config)
    return model.eval()


def _lfm2_reference(export, overrides=None, layers=None):
    """LFM2 in transformers' native class. KV1's export keeps the same weights and sets
    kv1_enabled false, so its own class runs this plain full-precision cache too."""
    from transformers import Lfm2Config, Lfm2ForCausalLM
    from transformers.models.lfm2.modeling_lfm2 import Lfm2RotaryEmbedding

    from .models.lfm3 import _lfm2_types

    raw = {**export.text_config, **(overrides or {})}
    if raw.get("kv1_enabled") and raw.get("kv_cache_quant"):
        raise NotImplementedError("LFM2 PCC: KV1's 2-bit KV cache (kv1_enabled) is not modeled")
    if layers:
        depth = max(layers) + 1
        raw.update(num_hidden_layers=depth, layer_types=list(_lfm2_types(raw))[:depth])
        raw.pop("full_attn_idxs", None)
    cfg = Lfm2Config.from_dict(raw)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Lfm2ForCausalLM(cfg)
    model.model.rotary_emb = Lfm2RotaryEmbedding(cfg)
    target = model.model if layers else model
    state = {}
    for key in target.state_dict():
        if key == "lm_head.weight":
            name = export.head_name
        else:
            name = export.prefix + key.removeprefix("model.")
        state[key] = export.get(name).float()
    target.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def _kormo_reference(export, overrides=None, layers=None):
    """KORMo's text model as transformers' Llama in FP32: the same decoder with its norms renamed.
    KORMo multiplies by the norm weight before casting back, which FP32 makes the same."""
    from .models.kormo import check_config

    tc = {**export.text_config, **(overrides or {})}
    check_config(export.config, tc)
    renames = {
        ".input_layernorm.": ".pre_attention_layernorm.",
        ".post_attention_layernorm.": ".pre_mlp_layernorm.",
    }
    return _llama_reference(export, tc, layers, renames)


def _paddleocr_reference(export, overrides=None, layers=None):
    """PaddleOCR-VL's text decoder as transformers' Llama in FP32; on text its three-axis RoPE is plain RoPE."""
    from .models.paddleocr_vl import checked_config

    tc = {**export.text_config, **(overrides or {})}
    checked_config(tc)
    return _llama_reference(export, tc, layers, {})


def guard_reference_prompt(model, export):
    """Check prompt IDs before a Transformers text surrogate embeds them."""

    def check(_module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        cache = kwargs.get("cache", kwargs.get("past_key_values"))
        if ids is not None and (cache is None or cache.get_seq_length() == 0):
            check_text_prompt(export, ids.flatten().tolist())

    model.register_forward_pre_hook(check, with_kwargs=True)


def _qwen3_omni_moe_reference(export, overrides=None, layers=None):
    """Qwen3-Omni-MoE's text decoder (dots.scribe) as transformers' Qwen3MoeForCausalLM in FP32
    with eager attention and experts, through the last checked layer: on text prompts its
    interleaved M-RoPE has three equal position axes and reduces to plain RoPE. Transformers'
    checkpoint converter fuses the export's per-expert matrices."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from .export import ExportError
    from .models.qwen3_omni_moe import Config, layer_shapes

    tc = {**export.text_config, **(overrides or {})}
    c = Config(tc)
    depth = max(layers) + 1 if layers else c.layers
    cfg = Qwen3MoeConfig(
        vocab_size=c.vocab,
        hidden_size=c.dim,
        intermediate_size=c.dense or c.expert,
        num_hidden_layers=depth,
        num_attention_heads=c.heads,
        num_key_value_heads=c.kv_heads,
        head_dim=c.head_dim,
        hidden_act="silu",
        max_position_embeddings=c.max_positions,
        rms_norm_eps=c.eps,
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": float(c.theta)},
        attention_bias=False,
        use_sliding_window=False,
        sliding_window=None,
        decoder_sparse_step=c.sparse_step,
        moe_intermediate_size=c.expert,
        num_experts_per_tok=c.k,
        num_experts=c.experts,
        norm_topk_prob=c.norm,
        mlp_only_layers=sorted(i for i in c.mlp_only if i < depth),
    )
    state = {
        "model.embed_tokens.weight": export.get(export.embed_name),
        "model.norm.weight": export.get(f"{export.prefix}norm.weight"),
        "lm_head.weight": export.get(export.head_name),
    }
    for i in range(depth):
        src = f"{export.prefix}layers.{i}."
        dst = f"model.layers.{i}."
        for name in layer_shapes(c, i):
            state[dst + name] = export.get(src + name)
    model, info = Qwen3MoeForCausalLM.from_pretrained(
        None,
        config=cfg,
        state_dict=state,
        dtype=torch.float32,
        attn_implementation="eager",
        experts_implementation="eager",
        local_files_only=True,
        output_loading_info=True,
    )
    if any(info.values()):
        raise ExportError(f"qwen3_omni_moe: Transformers weight conversion: {info}")
    guard_reference_prompt(model.model, export)
    return model.eval()


def _granite_text_reference(export, overrides=None, layers=None):
    """The text decoder of Granite Docling or Granite Vision as transformers' Granite in FP32: the same attention,
    residual, embedding and logit scales, without the image features that a text prompt has none of."""
    from transformers import GraniteConfig, GraniteForCausalLM

    from .models.granite import GraniteConfig as Checked

    tc = {**export.text_config, **(overrides or {})}
    Checked(tc)
    if layers:
        tc["num_hidden_layers"] = max(layers) + 1
    skip = ("model_type", "architectures", "dtype", "torch_dtype", "tie_word_embeddings")
    cfg = GraniteConfig(**{k: v for k, v in tc.items() if k not in skip}, tie_word_embeddings=False)
    return _renamed_reference(export, GraniteForCausalLM, cfg, layers, {})


def _llama_reference(export, tc, layers, renames):
    """transformers' Llama with the export's text config and tensors, its norms renamed."""
    from transformers import LlamaConfig, LlamaForCausalLM

    rope = tc.get("rope_parameters") or {}
    cfg = LlamaConfig(
        vocab_size=tc["vocab_size"],
        hidden_size=tc["hidden_size"],
        intermediate_size=tc["intermediate_size"],
        num_hidden_layers=max(layers) + 1 if layers else tc["num_hidden_layers"],
        num_attention_heads=tc["num_attention_heads"],
        num_key_value_heads=tc["num_key_value_heads"],
        head_dim=tc.get("head_dim"),
        hidden_act=tc.get("hidden_act", "silu"),
        max_position_embeddings=tc["max_position_embeddings"],
        rms_norm_eps=tc["rms_norm_eps"],
        rope_parameters={
            "rope_type": rope.get("rope_type", "default"),
            "rope_theta": rope.get("rope_theta", tc.get("rope_theta")),
        },
        tie_word_embeddings=False,
        attention_bias=False,
        mlp_bias=False,
    )
    return _renamed_reference(export, LlamaForCausalLM, cfg, layers, renames)


def _renamed_reference(export, cls, cfg, layers, renames):
    """cls(cfg) in FP32 with the export's text tensors, through the last checked layer or whole with its head."""
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = cls(cfg)
    model.model.rotary_emb = type(model.model.rotary_emb)(cfg)
    target = model.model if layers else model
    state = {}
    for key in target.state_dict():
        if key == "lm_head.weight":
            name = export.head_name
        else:
            name = export.prefix + key.removeprefix("model.")
            for ours, theirs in renames.items():
                name = name.replace(ours, theirs)
        state[key] = export.get(name).float()
    target.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def _flint_reference(export, overrides=None, layers=None):
    """transformers' FlintForCausalLM in FP32 with eager attention and experts, through the last
    checked layer, from the export's tensors as transformers converts the checkpoint: each
    layer's experts stacked, gate before up, into gate_up_proj [E, 2I, dim] and down_proj
    [E, dim, I], and softmax_offset as the sinks. Only the decoder through that layer, the final
    norm and the head are read."""
    from transformers import AutoConfig, FlintForCausalLM
    from transformers.models.flint.modeling_flint import FlintRotaryEmbedding

    from .models.flint import Config, sink_name

    cfg = AutoConfig.from_pretrained(str(export.root), local_files_only=True)
    for k, v in (overrides or {}).items():
        setattr(cfg, k, v)
    if layers:
        depth = max(layers) + 1
        cfg.num_hidden_layers = depth
        cfg.layer_types = list(cfg.layer_types[:depth])
    Config({**export.text_config, **(overrides or {})})  # what the runner refuses, refused here
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        model = FlintForCausalLM(cfg)
    model.model.rotary_emb = FlintRotaryEmbedding(cfg)
    experts = cfg.num_experts
    state = {}
    for key, param in model.state_dict().items():
        if key == "lm_head.weight":
            state[key] = export.get(export.head_name).float()
            continue
        stem, _, leaf = key.rpartition(".")
        if leaf == "sinks":
            state[key] = export.get(sink_name(export, int(key.split(".")[2]))).float()
            continue
        if stem.endswith(".mlp.experts") and leaf in ("gate_up_proj", "down_proj"):
            out = torch.empty(param.shape, dtype=torch.float32)
            base = export.prefix + stem.removeprefix("model.")
            for e in range(experts):
                if leaf == "gate_up_proj":
                    gate = export.get(f"{base}.{e}.gate_proj.weight")
                    out[e, : gate.shape[0]] = gate
                    out[e, gate.shape[0] :] = export.get(f"{base}.{e}.up_proj.weight")
                else:
                    out[e] = export.get(f"{base}.{e}.down_proj.weight")
            state[key] = out
            continue
        state[key] = export.get(export.prefix + key.removeprefix("model.")).float()
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def _glm4v_text_reference(export, overrides, layers):
    """Load the native text decoder and head in BF16 to exercise GLM4V's RMSNorm cast."""
    from transformers.models.glm4v.configuration_glm4v import Glm4vTextConfig
    from transformers.models.glm4v.modeling_glm4v import Glm4vTextModel, Glm4vTextRotaryEmbedding

    config = {**export.text_config, **(overrides or {})}
    if layers:
        config["num_hidden_layers"] = max(layers) + 1
    cfg = Glm4vTextConfig.from_dict(config)
    cfg._attn_implementation = "sdpa"

    class Glm4vTextReference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            with torch.device("meta"):
                self.model = Glm4vTextModel(cfg)
            with torch.device("cpu"):
                self.model.rotary_emb = Glm4vTextRotaryEmbedding(cfg)
            self.model.load_state_dict(
                {
                    key: export.get(export.prefix + key).bfloat16()
                    for key in self.model.state_dict()
                },
                assign=True,
            )
            self.head = None if layers else export.get(export.head_name).bfloat16()

        def forward(self, input_ids, past_key_values=None, use_cache=False):
            out = self.model(
                input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache
            )
            logits = (
                None
                if self.head is None
                else torch.nn.functional.linear(out.last_hidden_state[:, -1:], self.head)
            )
            return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)

    return Glm4vTextReference().eval()


def _maxwell_reference(export, layers=None):
    """Upstream's modeling code, which the export ships beside config.json (trust_remote_code),
    float32 on the CPU, without the MTP layer; for a layer check, the decoder through the last
    checked layer."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(str(export.root), trust_remote_code=True)
    cfg.mtp_num_layers = 0
    if layers:
        depth = max(layers) + 1
        cfg.num_hidden_layers = depth
        cfg.block_sparse_gqa_layer_freq = [1] * depth
    return AutoModelForCausalLM.from_pretrained(
        str(export.root),
        config=cfg,
        trust_remote_code=True,
        dtype=torch.float32,
        attn_implementation="eager",
    )


def router_reference(export, tokens, layers):
    """{layer: (MoE input [n, dim], expert ids [n, k], smallest gap)} from Maxwell's reference:
    the routed experts are the top k of sigmoid(logits) + expert_bias; the gap is the smallest
    margin between the k-th and the next biased score over the tokens."""
    m = _maxwell_reference(export, layers).eval()
    k = m.config.num_experts_per_tok
    rec = {}

    def hook(i):
        def f(mod, args, out):
            x = args[0].reshape(-1, args[0].shape[-1]).detach().clone()
            biased = torch.sigmoid(out[1].float()) + mod.expert_bias.float()
            top = biased.topk(k + 1, dim=-1)
            gap = float((top.values[:, k - 1] - top.values[:, k]).min())
            rec[i] = (x, top.indices[:, :k].clone(), gap)

        return f

    hs = [m.model.layers[i].block_sparse_moe.register_forward_hook(hook(i)) for i in layers]
    with torch.no_grad():
        m(input_ids=torch.tensor([tokens]), use_cache=False)
    for h in hs:
        h.remove()
    return rec


def check_router(model, tokens, layers, log=print):
    """The device router on the reference's MoE inputs: {(layer, "router ids"): (1.0 when every
    token's expert set equals the reference's else 0.0, the number of tokens that differ)}."""
    out = {}
    for i, (x, want, gap) in router_reference(model.export, tokens, layers).items():
        got = model.router_ids(i, x)
        bad = [t for t, (a, b) in enumerate(zip(got, want)) if set(a.tolist()) != set(b.tolist())]
        out[(i, "router ids")] = (float(not bad), len(bad))
        log(
            f"layer {i} router ids: {len(want) - len(bad)} of {len(want)} tokens exact "
            f"(smallest k-th margin {gap:.3g}){f', differ at {bad}' if bad else ''}"
        )
    return out


def _nanbeige_reference(export, layers=None):
    """Upstream Nanbeige modeling code shipped beside config.json (trust_remote_code), float32 on
    the CPU, supporting both unpacked and tile-packed exports."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cfg = AutoConfig.from_pretrained(
        str(export.root), trust_remote_code=True, local_files_only=True
    )
    cfg._attn_implementation = "eager"
    if getattr(export, "records", None) is None:
        return AutoModelForCausalLM.from_pretrained(
            str(export.root),
            config=cfg,
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
        )
    auto_map = getattr(cfg, "auto_map", None) or {}
    cls_ref = auto_map.get("AutoModelForCausalLM")
    if not cls_ref:
        raise NotImplementedError("nanbeige packed export requires auto_map.AutoModelForCausalLM")
    cls = get_class_from_dynamic_module(cls_ref, str(export.root), local_files_only=True)
    return from_export(cls, export, str(export.root), config=cfg, dtype=torch.float32)


def _aion_reference(export, overrides=None, layers=None):
    """The modeling code the export ships beside config.json (trust_remote_code), float32 on the
    CPU; for a layer check, the decoder through the last checked layer."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    root = str(export.root)
    cfg = AutoConfig.from_pretrained(root, trust_remote_code=True, local_files_only=True)
    for key, value in (overrides or {}).items():
        setattr(cfg, key, value)
    if layers:
        depth = max(layers) + 1
        cfg.num_hidden_layers = depth
        cfg.layer_types = list(cfg.layer_types[:depth])
    cfg._attn_implementation = "eager"
    if getattr(export, "records", None) is None:
        return AutoModelForCausalLM.from_pretrained(
            root,
            config=cfg,
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
        )
    cls_ref = (getattr(cfg, "auto_map", None) or {}).get("AutoModelForCausalLM")
    if not cls_ref:
        raise NotImplementedError("aion_instruct: a packed export needs auto_map's model class")
    cls = get_class_from_dynamic_module(cls_ref, root, local_files_only=True)
    return from_export(cls, export, root, config=cfg, dtype=torch.float32)


def _mobilellm_r2_reference(export, overrides=None, layers=None):
    """The modeling code the export ships beside config.json (trust_remote_code), float32 on the
    CPU with its float32 attention scores; for a layer check, the decoder through the last checked
    layer."""
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    root = str(export.root)
    cfg = AutoConfig.from_pretrained(root, trust_remote_code=True, local_files_only=True)
    for key, value in (overrides or {}).items():
        setattr(cfg, key, value)
    depth = max(layers) + 1 if layers else cfg.n_layers
    cfg.n_layers = cfg.num_hidden_layers = depth
    cls = get_class_from_dynamic_module(
        cfg.auto_map["AutoModelForCausalLM"], root, local_files_only=True
    )
    state = {name: export.get(name) for name in _names_below(export, depth)}
    model, info = cls.from_pretrained(
        None,
        config=cfg,
        state_dict=state,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(info.values()):
        raise RuntimeError(f"mobilellm_r2: the reference did not load every tensor: {info}")
    return model


def _hf_model(export, overrides=None, layers=None, *, multimodal=False):
    """The export in transformers, float32 on the CPU; overrides: text config values to change."""
    model_type = getattr(export, "model_type", None)
    if model_type == "aion_instruct":
        return _aion_reference(export, overrides, layers)
    if model_type == "maxwell_moe":
        if overrides:
            raise NotImplementedError("maxwell_moe: reference overrides")
        return _maxwell_reference(export, layers)
    if model_type == "nanbeige":
        if overrides:
            raise NotImplementedError("nanbeige: reference overrides")
        return _nanbeige_reference(export, layers)
    if model_type == "nemotron_h":
        return _nemotron_reference(export, None if layers is None else max(layers))
    if FAMILIES.get(model_type) == "pebble":
        from .models.pebble_pcc import load_reference

        if overrides:
            raise NotImplementedError(f"Pebble PCC config overrides: {', '.join(overrides)}")
        return load_reference(export, layers)
    if model_type == "lfm3":
        return _lfm3_reference(export, overrides, layers)
    if model_type == "lfm2":
        return _lfm2_reference(export, overrides, layers)
    if model_type == "kormo":
        return _kormo_reference(export, overrides, layers)
    if model_type == "paddleocr_vl":
        return _paddleocr_reference(export, overrides, layers)
    if model_type in ("qwen3_omni_moe", "qwen3_omni_moe_text"):
        return _qwen3_omni_moe_reference(export, overrides, layers)
    if model_type == "unlimited_svg":
        from .models.unlimited_svg import load_reference

        if overrides:
            raise NotImplementedError(f"unlimited_svg PCC: {', '.join(overrides)}")
        return load_reference(export, layers)
    if model_type in ("granite_docling_text", "granite4_vision_text"):
        return _granite_text_reference(export, overrides, layers)
    if model_type == "flint":
        return _flint_reference(export, overrides, layers)
    if model_type in ("raon1_nano", "raon1_mini"):
        from .models.raon1_pcc import load_reference

        return load_reference(export, overrides, layers)
    if model_type == "bailing_hybrid":
        from .models.ling3_pcc import load_reference

        return load_reference(export, overrides, layers)
    if model_type in ("kanana2_o", "kanana2_o_text"):
        from .models.kanana2_o_pcc import load_reference

        return load_reference(export, overrides, layers)
    if model_type == "mobilellm_r2":
        return _mobilellm_r2_reference(export, overrides, layers)
    if model_type == "gigachat4":
        from .models.gigachat4_pcc import load_reference

        return load_reference(export, layers)
    if model_type in ("glm4v", "glm4v_text"):
        return _glm4v_text_reference(export, overrides, layers)
    from transformers import AutoConfig, AutoModelForCausalLM

    kw = {}
    gpt_oss = model_type == "gpt_oss"
    qwen4_moe = getattr(export, "is_qwen4_moe", False)
    minicpm5 = model_type == "minicpm5_moe"
    hy_v3 = model_type == "hy_v3"
    if gpt_oss or qwen4_moe or minicpm5 or hy_v3 or model_type == "mixtral":
        kw.update(attn_implementation="eager", experts_implementation="eager")
    if layers and (minicpm5 or hy_v3):
        # Later decoder blocks cannot affect the selected layers' inputs or outputs.
        depth = max(layers) + 1
        types = export.text_config.get("mlp_layer_types")
        if types is None:
            dense = export.text_config.get("first_k_dense_replace", 1)
            types = ["dense" if i < dense else "sparse" for i in range(depth)]
        overrides = dict(overrides or {}, num_hidden_layers=depth, mlp_layer_types=types[:depth])
        if hy_v3:  # a packed export decodes only the tensors the truncated model holds
            kw["names"] = _names_below(export, depth)
    if layers and (
        gpt_oss
        or getattr(export, "is_qwen35_moe", False)
        or qwen4_moe
        or model_type in ("muse_glimmer", "muse_glimmer_text")
    ):
        # Later decoder blocks cannot affect the selected layers' inputs or outputs.
        depth = max(layers) + 1
        extra = {
            "num_hidden_layers": depth,
            "layer_types": export.text_config["layer_types"][:depth],
        }
        if model_type in ("muse_glimmer", "muse_glimmer_text"):
            thetas = export.text_config.get("layer_rope_theta")
            if thetas is not None:
                extra["layer_rope_theta"] = thetas[:depth]
        if qwen4_moe:
            extra["layer_types"] = [
                "indexed_attention" if t == "full_attention" else t for t in extra["layer_types"]
            ]
            ple_ids = export.text_config.get("ple_layer_ids") or []
            extra["ple_layer_ids"] = [lid for lid in ple_ids if lid <= depth]
        overrides = dict(overrides or {}, **extra)
    if overrides:
        cfg = AutoConfig.from_pretrained(str(export.root))
        tc = getattr(cfg, "text_config", cfg)
        for k, v in overrides.items():
            setattr(tc, k, v)
        kw["config"] = cfg
    cls = AutoModelForCausalLM
    if multimodal and export.config.get("model_type") == "qwen3_5":
        from transformers import Qwen3_5ForConditionalGeneration

        cls = Qwen3_5ForConditionalGeneration
    elif multimodal and export.config.get("model_type") in ("gemma4", "gemma4_unified"):
        from transformers import Gemma4ForConditionalGeneration

        cls = Gemma4ForConditionalGeneration
    elif export.config.get("model_type") == "qwen3_5_moe":
        from transformers import Qwen3_5MoeForConditionalGeneration

        cls = Qwen3_5MoeForConditionalGeneration
    elif export.config.get("model_type") == "qwen4_moe":
        from transformers import Qwen4MoeForConditionalGeneration

        cls = Qwen4MoeForConditionalGeneration
    elif qwen4_moe:
        from transformers import Qwen4MoeForCausalLM

        cls = Qwen4MoeForCausalLM
    elif model_type in ("qwen3_vl", "qwen3_vl_text"):
        from transformers import Qwen3VLForConditionalGeneration

        cls = Qwen3VLForConditionalGeneration
    elif export.config.get("model_type") == "muse_glimmer" or model_type in (
        "muse_glimmer",
        "muse_glimmer_text",
    ):
        from transformers import MuseGlimmerForConditionalGeneration

        cls = MuseGlimmerForConditionalGeneration
    return from_export(cls, export, str(export.root), dtype=torch.float32, **kw)


def _names_below(export, depth):
    """The export's tensor names outside the decoder layers or in layers 0 to depth - 1."""
    prefix = f"{export.prefix}layers."
    out = []
    for name in export.weight_map:
        if name.startswith(prefix):
            layer = name.removeprefix(prefix).split(".", 1)[0]
            if layer.isdecimal() and int(layer) >= depth:
                continue
        out.append(name)
    return out


def from_export(cls, export, path, *, names=None, **kw):
    """cls.from_pretrained(path, **kw), or for a packed export (tile bytes in the shards) the same
    model built from the decoded bf16 tensors `export.get` returns (only `names` where given: a
    truncated model's tensors). That load has no path, so an Auto class gives way to the config's
    own model class: Auto*.from_pretrained looks at the path for remote code and fails on None."""
    if getattr(export, "records", None) is None:
        return cls.from_pretrained(path, **kw)
    trust_remote_code = bool(kw.get("trust_remote_code", False))
    if "config" not in kw:
        from transformers import AutoConfig

        cfg_kw = {"local_files_only": True}
        if "trust_remote_code" in kw:
            cfg_kw["trust_remote_code"] = kw["trust_remote_code"]
        kw["config"] = AutoConfig.from_pretrained(path, **cfg_kw)
    kw.setdefault("local_files_only", True)
    cls, kw["config"] = model_class(
        cls, kw["config"], path=path, trust_remote_code=trust_remote_code
    )
    state = {name: export.get(name) for name in (export.weight_map if names is None else names)}
    return cls.from_pretrained(None, state_dict=state, **kw)


def model_class(cls, config, *, path=None, trust_remote_code=False):
    """(model class, config) for loading without a path, as Auto*.from_pretrained resolves them:
    an Auto class gives way to the config's own model class, and a text-only class takes the text
    part of a composite config (Qwen3.5's Qwen3_5Config keeps vocab_size in text_config)."""
    mapping = getattr(cls, "_model_mapping", None)
    if mapping is None:
        return cls, config
    if type(config) not in mapping:
        auto_map = getattr(config, "auto_map", None) or {}
        class_ref = auto_map.get(cls.__name__)
        if class_ref and path is not None and trust_remote_code:
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            cls = get_class_from_dynamic_module(class_ref, str(path), local_files_only=True)
        else:
            raise NotImplementedError(
                f"{type(config).__name__}: a packed export needs a transformers model class"
            )
    else:
        cls = mapping[type(config)]
    text = getattr(config, "sub_configs", {}).get("text_config")
    if text is not None and getattr(cls, "config_class", None) is text:
        config = config.get_text_config()
    return cls, config


def _glm_reference(export, tokens, layers):
    """Run the FP32 Transformers blocks through the last comparison, loading one block at a time.
    Its sparse parameters group all gates before all ups for each expert, in numeric ID order.
    """
    from transformers import AutoConfig, Glm4MoeLiteModel
    from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteRotaryEmbedding

    from .export import ExportError

    cfg = AutoConfig.from_pretrained(str(export.root), local_files_only=True)
    types = cfg.mlp_layer_types
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    embedding = export.get(export.embed_name)[tokens]
    x = embedding.float().unsqueeze(0)
    pos = torch.arange(len(tokens))[None]
    rope = Glm4MoeLiteRotaryEmbedding(cfg)(x, pos)
    mask = torch.full((len(tokens), len(tokens)), float("-inf")).triu(1)[None, None]
    # Use the native model class so Transformers dispatches its registered checkpoint converter.
    # The forward below calls only its decoder block. The embedding can be limited to this prompt.
    cfg.num_hidden_layers, cfg.vocab_size, cfg.pad_token_id = 1, len(tokens), None
    norm = export.get("model.norm.weight")

    def load_block(i):
        cfg.mlp_layer_types = [types[i]]
        state = {
            "layers.0." + key: export.get(spec.name) for key, spec in export.glm47.layer(i).items()
        }
        state.update({"embed_tokens.weight": embedding, "norm.weight": norm})
        model, info = Glm4MoeLiteModel.from_pretrained(
            None,
            config=cfg,
            state_dict=state,
            dtype=torch.float32,
            local_files_only=True,
            output_loading_info=True,
        )
        if any(info.values()):
            raise ExportError(f"model.layers.{i}: Transformers weight conversion: {info}")
        block = model.layers[0]
        if i:
            experts = block.mlp.experts
            gates, ups = experts.gate_up_proj.chunk(2, dim=1)
            for e in range(cfg.n_routed_experts):
                for proj, fused in (("gate", gates), ("up", ups), ("down", experts.down_proj)):
                    key = f"mlp.experts.{e}.{proj}_proj.weight"
                    if not torch.equal(fused[e], state["layers.0." + key]):
                        raise ExportError(
                            f"model.layers.{i}.{key}: Transformers expert conversion differs"
                        )
        return block

    result = {}
    with torch.no_grad():
        for i in range(max(layers) + 1):
            y = load_block(i)(x, attention_mask=mask, position_embeddings=rope, position_ids=pos)
            if i in layers:
                result[i] = (x[0], y[0], None)
            x = y
    return result


def _hook_branches(block, i, rec):
    """Record what each branch of a MobileLLM-R2 block adds to the stream, before its weight."""

    def hook(kind):
        def f(module, args, out):
            rec[i, kind] = out[0].detach().clone()

        return f

    return [
        block.post_attn_norm.register_forward_hook(hook("attention")),
        block.post_ffn_norm.register_forward_hook(hook("mlp")),
    ]


def reference(
    export,
    tokens,
    layers,
    overrides=None,
    *,
    mixers=None,
    attention=None,
    branches=None,
    prefill_n=None,
):
    """{layer: (input [n, dim], output [n, dim], per-layer input [n, d] or None)} from
    Transformers on the CPU. Overrides are text config values to change (pcc's --window).
    For Mini, prefill_n marks the end of the prompt when tokens also include decode rows."""
    check_text_prompt(export, tokens)
    model_type = getattr(export, "model_type", None)
    if model_type == "glm4_moe_lite":
        return _glm_reference(export, tokens, layers)
    m = _hf_model(export, overrides, layers=layers)
    if model_type == "raon1_mini":
        from .models.raon1 import prompt_effort

        m.set_reasoning_effort(prompt_effort(export, tokens[:prefill_n]))
    m.eval()
    if attention is not None:
        attention.attach_reference(m)
    rec = {}
    # the decoder layers: model.layers (text models) or model.language_model.layers (multimodal)
    inner = getattr(m, "model", m)
    if FAMILIES.get(model_type) == "pebble":
        blocks = m.blocks
    else:
        blocks = inner.layers if hasattr(inner, "layers") else inner.language_model.layers

    def hook(i):
        def f(mod, args, kwargs, out):
            x = kwargs.get("hidden_states", args[0] if args else None)
            # Gemma 4's layers take their per-layer input second
            ple = args[1] if len(args) > 1 and torch.is_tensor(args[1]) else None
            if ple is not None and ple.is_complex():  # MobileLLM-R2's rotary table
                ple = None
            ple = kwargs.get("per_layer_input", ple)
            y = out[0] if isinstance(out, tuple) else out
            if x.dim() == 4:  # Raon-1's residual streams [batch, T, streams, dim]: one row a token
                x, y = x.flatten(2), y.flatten(2)
            if i not in rec:
                rec[i] = (
                    x[0].detach().clone(),
                    y[0].detach().clone(),
                    None if ple is None else ple[0].detach().clone(),
                )

        return f

    hs = [blocks[i].register_forward_hook(hook(i), with_kwargs=True) for i in layers]
    if branches is not None:
        if model_type in RAON:
            from .models.raon1_pcc import record_branches

            hs += record_branches(m, layers, branches)
        else:
            for i in layers:
                hs += _hook_branches(blocks[i], i, branches)
    if mixers is not None:

        def capture(i):
            def hook_mixer(module, args, out):
                y = out[0] if isinstance(out, tuple) else out
                mixers[i] = y[0].detach().clone()

            return hook_mixer

        for i in layers:
            block = blocks[i]
            mixer = block.self_attn if block.is_attention_layer else block.conv
            hs.append(mixer.register_forward_hook(capture(i)))
    with torch.no_grad():
        if model_type in (
            "nemotron_h",
            "lfm2",
            "lfm3",
            "muse_glimmer",
            "muse_glimmer_text",
            "kormo",
            "paddleocr_vl",
            "unlimited_svg",
            "granite_docling_text",
            "granite4_vision_text",
            "flint",
            "bailing_hybrid",
            "kanana2_o",
            "kanana2_o_text",
            "qwen3_omni_moe",
            "qwen3_omni_moe_text",
            "raon1_nano",
            "raon1_mini",
        ):
            m.model(input_ids=torch.tensor([tokens]), use_cache=False)
        else:
            m(input_ids=torch.tensor([tokens]))
    for h in hs:
        h.remove()
    return rec


def export_id(export):
    """A digest of the export's config.json and, per weight shard, its name, size, safetensors
    header and first and last MiB: different weights give a different id at little cost."""
    import hashlib

    h = hashlib.sha256((export.root / "config.json").read_bytes())
    for f in sorted(export.root.glob("*.safetensors")):
        size = f.stat().st_size
        h.update(f"{f.name} {size}".encode())
        with open(f, "rb") as fh:
            head = int.from_bytes(fh.read(8), "little")
            h.update(fh.read(min(head, size)))
            h.update(fh.read(1 << 20))
            fh.seek(max(0, size - (1 << 20)))
            h.update(fh.read())
    return h.hexdigest()


def _reference_key(export, tokens, n, overrides):
    key = {
        "export": export_id(export),
        "tokens": [int(t) for t in tokens],
        "n": int(n),
        "overrides": json.dumps(overrides, sort_keys=True, default=str),
    }
    if getattr(export, "model_type", None) == "raon1_mini":
        from .models.raon1 import prompt_effort

        key["reasoning_effort"] = prompt_effort(export, tokens)
    return key


def greedy_reference(export, tokens, n, overrides=None, cache=None):
    """Transformers' greedy continuation (n tokens) on the CPU, and each step's logits
    [vocab] before any final softcap (Gemma's tanh(x / cap) * cap is undone). Each token is the
    argmax of its own logits row, stepping the model on its KV cache, so an end-of-sequence token
    does not end the generation early and is never masked: exactly n tokens and n logits rows come
    back. cache: a file that holds this reference (read when its export, prompt, step count and
    overrides match, ValueError when they do not), or receives it after it is computed, so a
    model too large for one host's memory can take its reference from another."""
    check_text_prompt(export, tokens)
    key = _reference_key(export, tokens, n, overrides) if cache is not None else None
    if cache is not None and Path(cache).is_file():
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        diff = [k for k, v in key.items() if saved.get(k) != v]
        if diff:
            raise ValueError(f"{cache} holds a reference for a different {', '.join(diff)}")
        return [int(t) for t in saved["want"]], list(saved["logits"].double().unbind(0))
    want, logits = _greedy_reference(export, tokens, n, overrides)
    if cache is not None:
        tmp = Path(f"{cache}.tmp")
        torch.save({**key, "want": want, "logits": torch.stack(logits)}, tmp)
        tmp.replace(cache)
    return want, logits


def _greedy_reference(export, tokens, n, overrides=None):
    m = _hf_model(export, overrides)
    if hasattr(m, "set_reasoning_effort"):
        from .models.raon1 import prompt_effort

        m.set_reasoning_effort(prompt_effort(export, tokens))
    cache_name = getattr(export, "model_type", None) in (
        "nemotron_h",
        "lfm2",
        "lfm3",
        "muse_glimmer",
        "muse_glimmer_text",
        "kormo",
        "unlimited_svg",
    )
    suppressed = getattr(m, "_tensix_suppressed_ids", ())
    pebble = FAMILIES.get(getattr(export, "model_type", None)) == "pebble"
    ids, past, want, rows = torch.tensor([tokens]), None, [], []
    with torch.no_grad():
        for _ in range(n):
            if cache_name:
                r = m(input_ids=ids, cache=past, use_cache=True, logits_to_keep=1)
                past = r.cache
            else:
                r = m(input_ids=ids, past_key_values=past, use_cache=True)
                past = r.past_key_values
            rows.append(r.logits[0, -1])
            if suppressed:
                rows[-1][list(suppressed)] = float("-inf")
            want.append(int(rows[-1].argmax()))
            next_id = torch.tensor([[want[-1]]])
            ids = torch.cat((ids, next_id), dim=-1) if pebble else next_id
    cap = export.text_config.get("final_logit_softcapping")
    if cap is None:
        cap = export.text_config.get("output_soft_cap_temp")
    mult = export.text_config.get("output_multiplier")
    logits = []
    for row in rows:
        x = row.double()
        if cap:
            x = cap * torch.atanh(x / cap)
        if mult:
            x = x / float(mult)
        logits.append(x)
    return want, logits


def bf16_ulp(x):
    """The spacing of bfloat16 values at x (8 significant bits)."""
    e = torch.floor(torch.log2(torch.tensor(abs(float(x)) or 1e-30, dtype=torch.float64)))
    return float(2.0 ** (e - 7))


def compare_greedy(got, want, logits):
    """Step by step, the device's token against transformers' (the device decoding transformers'
    tokens, so one difference does not shift the rest). A difference counts as a tie when the two
    tokens' logits in transformers lie within one bfloat16 step of each other, the device's token
    not above transformers' (a negative or non-finite gap is a difference). Returns
    (equal steps, ties [(step, device, transformers, gap)], other differences [same]). The three
    inputs must have the same length (ValueError)."""
    if not len(got) == len(want) == len(logits):
        raise ValueError(
            f"{len(got)} device tokens, {len(want)} reference tokens and {len(logits)} logits "
            "rows: they must have the same length"
        )
    same, ties, wrong = 0, [], []
    for k, (g, w) in enumerate(zip(got, want)):
        if g == w:
            same += 1
            continue
        gap = float(logits[k][w] - logits[k][g])
        (ties if 0 <= gap <= bf16_ulp(logits[k][w]) else wrong).append((k, g, w, round(gap, 4)))
    return same, ties, wrong


def to_device(device, rows, logical=None, *, fp32=False):
    """Reference rows [n, dim] as a tile tensor [1, 1, n, dim], padded to 32 rows."""
    import ttnn

    n, d = rows.shape
    pad = -(-n // 32) * 32
    t = torch.zeros(1, 1, pad, d)
    t[0, 0, :n] = rows
    data, dtype = (t, ttnn.float32) if fp32 else (t.bfloat16(), ttnn.bfloat16)
    x = ttnn.from_torch(data, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if logical is not None:
        x = ttnn.reshape(x, (1, 1, logical, d), (1, 1, pad, d))
    return x


def lfm3_layer_reference(export, tokens, layers, overrides=None):
    """FP32 inputs, decoder outputs and pre-residual mixer outputs for each LFM3 layer."""
    mixers = {}
    blocks = reference(export, tokens, layers, overrides, mixers=mixers)
    return {i: (x, y, mixers[i]) for i, (x, y, _) in blocks.items()}


def check_lfm3_layers(model, tokens, prefill_n, ref, log=print):
    """Compare LFM3 blocks and their mixers through a possibly unaligned prefill split."""
    import ttnn

    out = {}

    def record(i, step, want, got):
        rows = ttnn.to_torch(got).reshape(-1, want.shape[-1])[: len(want)].float()
        result = pcc(rows, want), float((rows - want).abs().max())
        out[i, step] = result
        log(
            f"layer {i} {model.layers[i].kind} {step}: pcc {result[0]:.8f}, max diff {result[1]:.7g}"
        )

    for i, (x, y, mixer) in sorted(ref.items()):
        got = model.check_prefill(
            i,
            to_device(model.device, x[:prefill_n]),
            tokens[:prefill_n],
            record_mixer=partial(record, i, "mixer prefill", mixer[:prefill_n]),
        )
        record(i, "prefill", y[:prefill_n], got)
        for p in range(prefill_n, len(tokens)):
            got = model.check_decode(
                i,
                to_device(model.device, x[p : p + 1], logical=1),
                tokens[p],
                p,
                record_mixer=partial(record, i, f"mixer decode {p}", mixer[p : p + 1]),
            )
            record(i, p, y[p : p + 1], got)
    return out


def check_layers(model, tokens, prefill_n, layers, log=print, overrides=None, *, attention=None):
    """Check each layer on the reference's inputs, then decode every position past prefill_n.

    A layer that attends over an earlier layer's KV cache runs after that layer. LFM3 accepts
    unaligned prefills and also checks the mixer's output before the post norm and residual.
    Returns a dict from (layer, step) to (PCC, largest difference).
    """
    import ttnn

    if getattr(model.export, "model_type", None) in ("lfm2", "lfm3"):
        ref = lfm3_layer_reference(model.export, tokens, layers, overrides)
        return check_lfm3_layers(model, tokens, prefill_n, ref, log)

    run = sorted(set(layers) | {model.kv_source(i) for i in layers})
    options = {"attention": attention} if attention is not None else {}
    model_type = getattr(model.export, "model_type", None)
    fp32 = FAMILIES.get(model_type) == "pebble"
    branches = {} if model_type in (*RAON, "mobilellm_r2") else None
    if branches is not None:
        options["branches"] = branches
    if model_type == "raon1_mini":
        options["prefill_n"] = prefill_n
        model.set_prompt_effort(tokens[:prefill_n])
    ref = reference(model.export, tokens, run, reference_overrides(model, overrides), **options)
    out = {}

    def record(key, got, want, t0, what):
        out[key] = (pcc(got, want), float((got - want).abs().max()))
        log(
            f"layer {key[0]} {what}: pcc {out[key][0]:.6f}, max diff {out[key][1]:.4g} "
            f"({time.monotonic() - t0:.0f} s)"
        )

    def watch(i, step, a, b):
        """Record layer i's branch outputs for rows a to b - 1 as the device computes them."""
        if branches is None:
            return
        layer = model.layers[i]

        def probe(kind, y):
            want = (branches[i][kind] if model_type in RAON else branches[i, kind])[a:b]
            rows = ttnn.to_torch(y).float().reshape(-1, want.shape[-1])[: b - a]
            record((i, f"{kind} {step}"), rows, want, time.monotonic(), f"{kind} branch {step}")

        def branch(kind, *args):
            y = type(layer)._branch(layer, kind, *args)
            probe(kind, y)
            return y

        if model_type in RAON:
            layer.probe = probe
        else:
            layer._branch = branch

    try:
        for i in run:
            x, y, ple = ref[i]
            track = attention is not None and i in attention.layers
            if ple is not None:
                t0 = time.monotonic()
                got = model.per_layer_input(i, tokens[:prefill_n])
                record((i, "per-layer input"), got, ple[:prefill_n], t0, "per-layer input")
            t0 = time.monotonic()
            ctx = (
                attention.observe(model.layers[i].attn, i, prefill_n - 1)
                if track
                else nullcontext()
            )
            watch(i, f"prefill {prefill_n}", 0, prefill_n)
            with ctx:
                got = model.check_prefill(
                    i, to_device(model.device, x[:prefill_n], fp32=fp32), tokens[:prefill_n]
                )
            got = ttnn.to_torch(got)
            got = got.reshape(-1, got.shape[-1])[:prefill_n].float()
            record((i, "prefill"), got, y[:prefill_n], t0, f"prefill {prefill_n}")
            if track:
                out[i, "prefill attention"] = (attention.compare(i, prefill_n - 1, log), 0.0)
            for p in range(prefill_n, len(tokens)):
                t0 = time.monotonic()
                xd = to_device(model.device, x[p : p + 1], logical=1, fp32=fp32)
                ctx = attention.observe(model.layers[i].attn, i, p) if track else nullcontext()
                watch(i, f"decode at {p}", p, p + 1)
                with ctx:
                    got = ttnn.to_torch(model.check_decode(i, xd, tokens[p], p))
                got = got.reshape(-1, got.shape[-1])[:1].float()
                record((i, p), got, y[p : p + 1], t0, f"decode at {p}")
                if track:
                    out[i, f"decode attention at {p}"] = (attention.compare(i, p, log), 0.0)
    finally:
        for i in run if branches is not None else ():
            if model_type in RAON:
                model.layers[i].probe = None
            else:
                vars(model.layers[i]).pop("_branch", None)  # back to the class's method
    if getattr(model.export, "model_type", None) == "maxwell_moe":
        moe = [i for i in sorted(set(layers)) if model.cfg.is_moe(i)]
        if moe:
            out.update(check_router(model, tokens, moe, log))
    return out


def route_reference(export, tokens, layers, prefill_n=None):
    """{layer: (MLP inputs [n, dim], chosen experts [n sorted lists])} from each reference router
    on its MLP input rounded to bf16. For Raon-1-mini, prefill_n marks the end of the prompt."""
    check_text_prompt(export, tokens)
    model_type = getattr(export, "model_type", None)
    raon = model_type == "raon1_mini"
    svg = model_type == "unlimited_svg"
    omni = model_type in ("qwen3_omni_moe", "qwen3_omni_moe_text")
    m = _hf_model(export, layers=layers)
    if raon:
        from .models.raon1 import prompt_effort

        m.set_reasoning_effort(prompt_effort(export, tokens[:prefill_n]))
    m.eval()
    rec = {}
    hy_v3 = model_type == "hy_v3"

    def hook(i):
        def f(mod, args):
            x = args[0][0].detach().to(torch.bfloat16).float()
            if svg:
                ids, _, _ = mod.gate(x.unsqueeze(0))
            elif omni:
                out = mod.gate(x)
                if isinstance(out, tuple):
                    ids = out[-1]
                else:
                    probs = torch.nn.functional.softmax(out, dim=-1, dtype=torch.float32)
                    _, ids = torch.topk(probs, m.config.num_experts_per_tok, dim=-1)
            else:
                # HY-V3's router takes the block's expert bias as an argument
                out = mod.gate(x, mod.e_score_correction_bias) if hy_v3 else mod.gate(x)
                ids = out[0] if raon else out[2]
            rec[i] = (x, [sorted(int(e) for e in row) for row in ids])

        return f

    blocks = {i: m.model.layers[i].moe if raon else m.model.layers[i].mlp for i in layers}
    hs = [block.register_forward_pre_hook(hook(i)) for i, block in blocks.items()]
    with torch.no_grad():
        input_ids = torch.tensor([tokens])
        if svg:
            m.model(input_ids=input_ids, use_cache=False)
        else:
            # Raon-1's cache cannot be asked for its length before a layer with latent attention
            m(input_ids=input_ids, **({"use_cache": False} if raon else {}))
    for h in hs:
        h.remove()
    return rec


def check_routes(model, tokens, prefill_n, layers, log=print):
    """Each sparse layer's chosen experts on the device against transformers' router on the same
    bf16 MLP inputs, for every token: the first prefill_n rows a tile of 32 at a time (as a prompt
    routes them), each later row alone (as a decode step routes it). Returns {(layer, "routes"):
    (equal tokens, tokens, the first differing (position, device, transformers) or None)}."""
    ref = route_reference(model.export, tokens, layers, prefill_n)
    out = {}
    for i in layers:
        x, want = ref[i]
        t0 = time.monotonic()
        got = []
        for start in range(0, prefill_n, 32):
            got += model.router_ids(i, to_device(model.device, x[start : start + 32]))
        for p in range(prefill_n, len(tokens)):
            got += model.router_ids(i, to_device(model.device, x[p : p + 1], logical=1))
        same = sum(g == w for g, w in zip(got, want, strict=True))
        first = next(
            ((p, g, w) for p, (g, w) in enumerate(zip(got, want, strict=True)) if g != w), None
        )
        out[(i, "routes")] = (same, len(want), first)
        log(
            f"layer {i} routes: {same} of {len(want)} tokens choose transformers' experts"
            + (f", first difference at {first[0]}: {first[1]} vs {first[2]}" if first else "")
            + f" ({time.monotonic() - t0:.0f} s)"
        )
    return out


def check_drift(model, tokens, n, log=print, overrides=None):
    """The whole model's prefill of the first n tokens (a multiple of 32), each layer on the
    previous device layer's output: every layer's output against transformers' at the same layer,
    so that the drift through the depth shows. Returns {layer: (pcc, largest difference)}."""
    import ttnn

    ref = reference(
        model.export, tokens[:n], sorted(model.layers), reference_overrides(model, overrides)
    )
    got = {}
    for i, layer in model.layers.items():

        def wrap(*args, _i=i, _f=layer.prefill, **kw):
            y = _f(*args, **kw)
            rows = model.stream_rows(y) if hasattr(model, "stream_rows") else y
            t = ttnn.to_torch(rows).float()
            got[_i] = t.reshape(-1, t.shape[-1])[:n]
            return y

        layer.prefill = wrap
    t0 = time.monotonic()
    try:
        model.prefill(tokens[:n])
    finally:
        for layer in model.layers.values():
            del layer.prefill  # back to the class's method
    out = {}
    for i in sorted(got):
        y = ref[i][1][:n]
        out[i] = (pcc(got[i], y), float((got[i] - y).abs().max()))
        log(f"layer {i} in the whole prefill: pcc {out[i][0]:.6f}, max diff {out[i][1]:.4g}")
    log(f"({time.monotonic() - t0:.0f} s)")
    return out


def mtp_reference(export, tokens, n):
    """Qwen3.5's MTP built from transformers' parts, float32 on the CPU (transformers does not run
    the MTP itself, so this follows vLLM's Qwen3-Next MTP): the model's last-layer rows H for
    tokens[:n] (before its final norm); fc over [norm_e(embedding of tokens[1 : n + 1]);
    norm_h(final_norm(H))]; one Qwen3_5DecoderLayer of full attention
    holding the export's mtp.layers.0 weights, at the positions and with the RoPE the model used;
    mtp.norm; the model's head. Returns (H [n, dim], the normed MTP rows [n, dim], logits [n, vocab])."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm

    m = _hf_model(export)
    m.eval()
    inner = m.model
    lm = inner.language_model if hasattr(inner, "language_model") else inner
    tc = lm.config
    full = tc.layer_types.index("full_attention")
    rec = {}

    def keep_rope(mod, args, kwargs):
        rec["rope"] = kwargs["position_embeddings"]

    def keep_last(mod, args, kwargs, out):
        rec["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    hs = [
        lm.layers[full].register_forward_pre_hook(keep_rope, with_kwargs=True),
        lm.layers[-1].register_forward_hook(keep_last, with_kwargs=True),
    ]
    with torch.no_grad():
        m(input_ids=torch.tensor([tokens[:n]]))
    for h in hs:
        h.remove()

    def get(name):
        return export.get(name).float()

    layer = Qwen3_5DecoderLayer(tc, full).float().eval()
    pre = "mtp.layers.0."
    names = [k for k in export.weight_map if k.startswith(pre)]
    layer.load_state_dict({k[len(pre) :]: get(k) for k in names}, strict=True)
    norms = {}
    for key in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
        norms[key] = Qwen3_5RMSNorm(tc.hidden_size, eps=tc.rms_norm_eps).float()
        norms[key].weight.data = get(f"mtp.{key}.weight")
    with torch.no_grad():
        hidden = rec["h"]
        e = lm.embed_tokens(torch.tensor([tokens[1 : n + 1]]))
        x = torch.cat(
            [norms["pre_fc_norm_embedding"](e), norms["pre_fc_norm_hidden"](lm.norm(hidden))],
            dim=-1,
        )
        x = x @ get("mtp.fc.weight").T
        y = layer(x, position_embeddings=rec["rope"], position_ids=torch.arange(n)[None])
        y = norms["norm"](y)
        logits = m.lm_head(y)
    return hidden[0], y[0], logits[0]


def check_mtp(model, mtp, tokens, n, log=print):
    """The device MTP (mtp.rows, a prompt of n rows from position 0) on transformers' last-layer
    rows against mtp_reference: the normed rows' PCC and every row's draft against the reference's
    argmax, a difference within one bfloat16 step counting as a tie. Returns (pcc, largest
    difference, equal rows, ties, other differences)."""
    import ttnn

    assert 1 < n <= (8 if model.khead is not None else 32) and n + 1 <= len(tokens)
    h, want_y, logits = mtp_reference(model.export, tokens, n)
    t0 = time.monotonic()
    y, _ = mtp.rows(to_device(model.device, h), tokens[1 : n + 1], 0)
    got_y = ttnn.to_torch(y).float().reshape(-1, h.shape[-1])[:n]
    got = model.greedy_normed(y, n)
    ttnn.deallocate(y)
    want = logits.argmax(-1).tolist()
    same, ties, wrong = compare_greedy(got, want, [row.double() for row in logits])
    r = (pcc(got_y, want_y), float((got_y - want_y).abs().max()))
    log(
        f"mtp rows 0-{n - 1}: pcc {r[0]:.6f}, max diff {r[1]:.4g}; drafts {same} of {n} equal, "
        f"{len(ties)} ties {ties}, {len(wrong)} other differences {wrong} "
        f"({time.monotonic() - t0:.0f} s)"
    )
    return (*r, same, ties, wrong)


def check_verify(model, tokens, n, T, keep=2, log=print):
    """A verify of T teacher-forced rows against T decode steps, on the same prompt: the greedy
    ids must agree row for row, and after commit(keep) the next decode step must give the
    sequential run's id at that position. Before the verify, a verify of other tokens fills the
    same KV rows, so a row the real verify fails to write shows. Returns (verify ids, sequential
    ids, id after commit)."""
    assert n + T <= len(tokens) and 0 < keep < T
    rows = tokens[n : n + T]
    t0 = time.monotonic()
    model.prefill(tokens[:n])
    model.verify([tokens[0]] * T, n)  # other K and V in rows n .. n + T - 1, not committed
    model.prefill(tokens[:n])
    ver, _ = model.verify(rows, n)
    model.commit(keep)
    after = model.decode(rows[keep], n + keep)
    log(f"verify: {ver}, after commit({keep}): {after} ({time.monotonic() - t0:.0f} s)")
    t0 = time.monotonic()
    model.prefill(tokens[:n])
    seq = [model.decode(t, n + j) for j, t in enumerate(rows)]
    log(f"sequential: {seq} ({time.monotonic() - t0:.0f} s)")
    return ver, seq, after
