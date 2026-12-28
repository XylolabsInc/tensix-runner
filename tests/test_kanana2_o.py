# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Kanana-2-O text decoder: config checks, M-RoPE reduction, upstream equivalence against
modeling_text.py in KANANA2_O_DIR when set, sensitivity of the 0.99 PCC bar,
chat template, and device prefill/decode checks past the sliding window."""

import copy
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from conftest import write_export

from tensix_runner import generate, pcc, rope
from tensix_runner.bfp import bfp
from tensix_runner.export import Export, ExportError
from tensix_runner.kv import BLOCK, PagedKV
from tensix_runner.models import FAMILIES, check_modes, kanana2_o, load
from tensix_runner.models.kanana2_o import FULL, SLIDING, Kanana2OConfig

UPSTREAM = Path(os.environ.get("KANANA2_O_DIR", "kanana-2-o-1.3b"))

PUBLISHED = {
    "architectures": ["Kanana2OForConditionalGeneration"],
    "model_type": "kanana2_o",
    "image_token_id": 128020,
    "video_token_id": 128021,
    "audio_token_id": 128036,
    "tie_word_embeddings": True,
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 128000,
        "eos_token_id": 128010,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 1280,
        "intermediate_size": 5760,
        "layer_types": [SLIDING, SLIDING, SLIDING, FULL] * 8,
        "max_position_embeddings": 32768,
        "model_type": "kanana2_o_text",
        "mrope_interleaved": True,
        "mrope_section": [24, 20, 20],
        "num_attention_heads": 32,
        "num_hidden_layers": 32,
        "num_key_value_heads": 8,
        "pad_token_id": 128001,
        "partial_rotary_factor": 1.0,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            FULL: {
                "factor": 40.0,
                "original_max_position_embeddings": 4096,
                "rope_theta": 10000,
                "rope_type": "yarn",
            },
            SLIDING: {
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
        },
        "rope_theta": 10000,
        "sliding_window": 1024,
        "tie_word_embeddings": True,
        "use_cache": True,
        "use_sliding_window": True,
        "vocab_size": 128263,
    },
    "vision_config": {
        "gated_attention": "elementwise",
        "head_dim": 128,
        "hidden_size": 512,
        "model_type": "kanana2_o_vision",
    },
    "audio_config": {
        "d_model": 512,
        "gated_attention": "elementwise",
        "head_dim": 128,
        "model_type": "kanana2_o_audio",
    },
    "audio_projector_config": {
        "encoder_hidden_size": 512,
        "hidden_size": 1024,
        "model_type": "kanana2_o_audio_projector",
        "output_hidden_size": 1280,
    },
}

TINY_TEXT = {
    **copy.deepcopy(PUBLISHED["text_config"]),
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
    "head_dim": 64,
    "hidden_size": 64,
    "intermediate_size": 96,
    "layer_types": [SLIDING, FULL],
    "max_position_embeddings": 256,
    "mrope_section": [12, 10, 10],
    "num_attention_heads": 4,  # 4 * 64 = 256 > hidden_size 64, as published (4096 > 1280)
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "sliding_window": 16,
    "vocab_size": 77,  # not a multiple of 32, like published 128263
}
TINY = {
    **copy.deepcopy(PUBLISHED),
    "text_config": TINY_TEXT,
}


def _load_upstream():
    """Load upstream configuration.py, rope.py and modeling_text.py from KANANA2_O_DIR."""
    files = ("configuration.py", "rope.py", "modeling_text.py")
    if not all((UPSTREAM / name).is_file() for name in files):
        pytest.skip(f"{UPSTREAM} holds no upstream Kanana-2-O modeling files")
    pytest.importorskip("transformers")
    pkg_name = "_kanana2_o_port_ref"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(UPSTREAM)]
        pkg.__package__ = pkg_name
        sys.modules[pkg_name] = pkg
    mods = {}
    for name in ("configuration", "rope", "modeling_text"):
        full = f"{pkg_name}.{name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, UPSTREAM / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            mod.__package__ = pkg_name
            sys.modules[full] = mod
            spec.loader.exec_module(mod)
        mods[name] = sys.modules[full]
    return mods["configuration"], mods["rope"], mods["modeling_text"]


def _build_export(path, *, with_layer_prefix=True, extra_tensors=None, text_changes=None):
    cfg = copy.deepcopy(TINY)
    if text_changes:
        cfg["text_config"].update(text_changes)
    tc = cfg["text_config"]
    dim, inter = tc["hidden_size"], tc["intermediate_size"]
    heads, kv, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    vocab = tc["vocab_size"]
    prefix = "model.language_model."
    rng = torch.Generator().manual_seed(919)

    tensors = {
        prefix + "embed_tokens.weight": (torch.randn(vocab, dim, generator=rng) * 0.8).bfloat16(),
        prefix + "norm.weight": (1 + 0.15 * torch.randn(dim, generator=rng)).bfloat16(),
    }
    layers = {}

    def put(name, shape, fmt, std):
        w = bfp(
            (torch.randn(shape, generator=rng) * std).T.contiguous(),
            {"bfp4": 3, "bfp8": 7}[fmt],
        )
        tensors[name + ".weight"] = w.T.contiguous().bfloat16()

    for i in range(tc["num_hidden_layers"]):
        stem = f"{prefix}layers.{i}."
        layers[str(i)] = {}
        # Scales chosen so both attention and MLP branches, the sliding window, YaRN scaling,
        # q/k norms and gate-vs-up asymmetry each shift layer outputs well past the 0.99 bar.
        for proj, shape, fmt, std in (
            ("self_attn.q_proj", (heads * hd, dim), "bfp8", 0.25),
            ("self_attn.k_proj", (kv * hd, dim), "bfp8", 0.25),
            ("self_attn.v_proj", (kv * hd, dim), "bfp8", 0.25),
            ("self_attn.o_proj", (dim, heads * hd), "bfp8", 0.16),
            ("mlp.gate_proj", (inter, dim), "bfp4", 0.25),
            ("mlp.up_proj", (inter, dim), "bfp4", 0.25),
            ("mlp.down_proj", (dim, inter), "bfp4", 0.11),
        ):
            put(stem + proj, shape, fmt, std)
            layers[str(i)][proj] = {"format": fmt, "online": False}
        for norm in ("input_layernorm", "post_attention_layernorm"):
            tensors[f"{stem}{norm}.weight"] = (
                1 + 0.15 * torch.randn(dim, generator=rng)
            ).bfloat16()
        for norm in ("self_attn.q_norm", "self_attn.k_norm"):
            tensors[f"{stem}{norm}.weight"] = (
                1.5 + 0.3 * torch.randn(hd, generator=rng)
            ).bfloat16()

    # Multimodal towers and projectors that must stay unloaded; notice both towers also have
    # layers.0.mlp.down_proj.weight and self_attn.attn_gate_proj.weight, as published.
    for tower in ("model.visual.layers.0.", "model.audio_tower.encoder.layers.0."):
        tensors[tower + "mlp.down_proj.weight"] = torch.zeros(32, 32, dtype=torch.bfloat16)
        tensors[tower + "self_attn.attn_gate_proj.weight"] = torch.zeros(
            64, 32, dtype=torch.bfloat16
        )
    tensors["model.audio_tower.projector.readout.0.weight"] = torch.zeros(
        dim, 32, dtype=torch.bfloat16
    )
    tensors["model.visual.merger.linear_fc2.weight"] = torch.zeros(dim, 32, dtype=torch.bfloat16)
    if extra_tensors:
        tensors.update(extra_tensors)

    manifest = {"lm_head_tensor": prefix + "embed_tokens.weight"}
    if with_layer_prefix:
        manifest["layer_prefix"] = prefix + "layers."
    return write_export(path, tensors, layers, cfg, **manifest)


@pytest.fixture
def tiny_kanana(tmp_path):
    ex = Export(_build_export(tmp_path / "kanana2_o"))
    yield ex
    ex.close()


def _with_text(**changes):
    tc = copy.deepcopy(PUBLISHED["text_config"])
    tc.update(changes)
    return tc


def test_export_reads_the_text_decoder_only(tmp_path):
    for name, with_prefix in (("declared", True), ("inferred", False)):
        ex = Export(_build_export(tmp_path / name, with_layer_prefix=with_prefix))
        try:
            assert ex.model_type == "kanana2_o_text"
            assert FAMILIES[ex.model_type] == "kanana2_o"
            assert ex.prefix == "model.language_model."
            assert ex.head_name == ex.embed_name == "model.language_model.embed_tokens.weight"
            assert ex.head_format == "bf16"
            projections = [f"self_attn.{p}_proj" for p in "qkvo"] + [
                f"mlp.{p}_proj" for p in ("gate", "up", "down")
            ]
            assert set(ex.formats) == {(i, p) for i in range(2) for p in projections}
            assert ex.formats[0, "self_attn.q_proj"] == "bfp8"
            assert ex.formats[1, "mlp.down_proj"] == "bfp4"
            check_modes(ex, trace=True)
            with pytest.raises(NotImplementedError, match="speculative"):
                check_modes(ex, speculative=True)
        finally:
            ex.close()


def test_published_config_is_accepted():
    c = kanana2_o.checked_config(PUBLISHED["text_config"], PUBLISHED)
    assert (c.dim, c.layers, c.heads, c.kv_heads, c.head_dim, c.intermediate) == (
        1280,
        32,
        32,
        8,
        128,
        5760,
    )
    assert c.qk_norm and c.window == 1024 and c.attention_scale == 128**-0.5
    assert c.rope[SLIDING] == (10000.0, None, 1.0)
    assert c.rope[FULL] == (10000.0, (40.0, 4096), 0.1 * math.log(40.0) + 1.0)
    assert torch.equal(c.inv_freq(SLIDING), rope.inv_freq(128, 10000.0))


@pytest.mark.parametrize(
    "changes, error, match",
    [
        ({"hidden_act": "gelu"}, NotImplementedError, "hidden_act"),
        ({"attention_bias": True}, NotImplementedError, "attention_bias"),
        ({"mlp_bias": True}, NotImplementedError, "mlp_bias"),
        ({"use_bias": True}, NotImplementedError, "use_bias"),
        ({"gated_attention": "elementwise"}, NotImplementedError, "gated_attention"),
        ({"attention_dropout": 0.1}, NotImplementedError, "attention_dropout"),
        ({"partial_rotary_factor": 0.5}, NotImplementedError, "partial_rotary_factor"),
        ({"mrope_interleaved": False}, NotImplementedError, "mrope_interleaved"),
        ({"mrope_section": [24, 20, 19]}, NotImplementedError, "mrope_section"),
        ({"mrope_section": [20, 22, 22]}, NotImplementedError, "mrope_section"),
        ({"mrope_section": [32, 32]}, NotImplementedError, "mrope_section"),
        ({"use_sliding_window": False}, NotImplementedError, "use_sliding_window"),
        ({"tie_word_embeddings": False}, NotImplementedError, "tie_word_embeddings"),
        ({"sliding_window": None}, NotImplementedError, "sliding_window"),
        ({"sliding_window": 0}, NotImplementedError, "sliding_window"),
        (
            {"layer_types": [SLIDING] * 31 + ["chunked_attention"]},
            NotImplementedError,
            "layer_types",
        ),
        ({"layer_types": [SLIDING, FULL]}, ExportError, "all 32 layers"),
        (
            {"rope_scaling": {"rope_type": "linear", "factor": 2.0}},
            NotImplementedError,
            "rope_scaling",
        ),
        (
            {"rope_parameters": {**PUBLISHED["text_config"]["rope_parameters"], "extra": {}}},
            NotImplementedError,
            "rope_parameters",
        ),
        (
            {
                "rope_parameters": {
                    FULL: {"rope_type": "linear", "rope_theta": 10000, "factor": 2.0},
                    SLIDING: {"rope_type": "default", "rope_theta": 10000},
                }
            },
            NotImplementedError,
            "rope_type",
        ),
        (
            {
                "rope_parameters": {
                    FULL: {
                        **PUBLISHED["text_config"]["rope_parameters"][FULL],
                        "beta_fast": 16.0,
                    },
                    SLIDING: PUBLISHED["text_config"]["rope_parameters"][SLIDING],
                }
            },
            NotImplementedError,
            "beta_fast",
        ),
        (
            {
                "rope_parameters": {
                    FULL: {
                        **PUBLISHED["text_config"]["rope_parameters"][FULL],
                        "attention_factor": 1.2,
                    },
                    SLIDING: PUBLISHED["text_config"]["rope_parameters"][SLIDING],
                }
            },
            NotImplementedError,
            "attention_factor",
        ),
        (
            {
                "rope_parameters": {
                    FULL: {**PUBLISHED["text_config"]["rope_parameters"][FULL], "factor": 0.5},
                    SLIDING: PUBLISHED["text_config"]["rope_parameters"][SLIDING],
                }
            },
            NotImplementedError,
            "factor",
        ),
        ({"num_experts": 4}, NotImplementedError, "num_experts"),
        ({"logits_scaling": 2.0}, NotImplementedError, "logits_scaling"),
        ({"embedding_multiplier": 2.0}, NotImplementedError, "embedding_multiplier"),
        ({"residual_multiplier": 0.5}, NotImplementedError, "residual_multiplier"),
        ({"output_multiplier": 2.0}, NotImplementedError, "output_multiplier"),
        ({"output_multiplier": True}, NotImplementedError, "output_multiplier"),
        ({"attention_multiplier": 0.1}, NotImplementedError, "attention_multiplier"),
        ({"final_logit_softcapping": 30.0}, NotImplementedError, "final_logit_softcapping"),
        ({"output_soft_cap_temp": 30.0}, NotImplementedError, "output_soft_cap_temp"),
        ({"hidden_size": 1296}, NotImplementedError, "hidden_size"),
        ({"intermediate_size": 5776}, NotImplementedError, "intermediate_size"),
        ({"head_dim": 80, "mrope_section": [16, 12, 12]}, NotImplementedError, "head_dim"),
    ],
)
def test_refuses_unsupported_variants(changes, error, match):
    with pytest.raises(error, match=match):
        Kanana2OConfig(_with_text(**changes), PUBLISHED)


def test_refuses_outer_architecture_and_unexpected_text_tensors(tmp_path):
    with pytest.raises(NotImplementedError, match="architectures"):
        Kanana2OConfig(PUBLISHED["text_config"], {**PUBLISHED, "architectures": ["Other"]})
    with pytest.raises(NotImplementedError, match="tie_word_embeddings"):
        Kanana2OConfig(PUBLISHED["text_config"], {**PUBLISHED, "tie_word_embeddings": False})
    for name, extra, match in (
        (
            "biased",
            {"model.language_model.layers.0.self_attn.q_proj.bias": torch.zeros(256).bfloat16()},
            "biased",
        ),
        (
            "gated",
            {
                "model.language_model.layers.0.self_attn.attn_gate_proj.weight": torch.zeros(
                    256, 64
                ).bfloat16()
            },
            "gated",
        ),
    ):
        ex = Export(_build_export(tmp_path / name, extra_tensors=extra))
        try:
            with pytest.raises(NotImplementedError, match=match):
                load(ex, None, max_seq=64)
        finally:
            ex.close()


def test_load_refuses_bad_layers_and_context(tiny_kanana):
    with pytest.raises(ValueError, match="layers 0 to 1"):
        load(tiny_kanana, None, max_seq=64, layers=[2])
    with pytest.raises(ValueError, match="multiple of 32"):
        load(tiny_kanana, None, max_seq=40)
    with pytest.raises(ValueError, match="exceeds max_position_embeddings"):
        load(tiny_kanana, None, max_seq=512)


def test_mrope_reduces_to_plain_rope_for_text():
    """For text prompts, all three M-RoPE axes carry the same position index, so interleaved M-RoPE
    with mrope_section [24, 20, 20] reduces bit-for-bit to plain RoPE (default on sliding layers,
    YaRN factor 40 with attention factor on full layers). Also verified against upstream's own
    Kanana2OTextRotaryEmbedding when KANANA2_O_DIR is set."""
    tc = PUBLISHED["text_config"]
    c = Kanana2OConfig(tc, PUBLISHED)
    seq, hd, sections = 64, tc["head_dim"], tc["mrope_section"]
    pos3 = torch.arange(seq).view(1, 1, -1).expand(3, 1, -1)

    for kind in (SLIDING, FULL):
        params = tc["rope_parameters"][kind]
        base = params["rope_theta"]
        pos_freqs = base ** (torch.arange(0, hd, 2, dtype=torch.int64).float() / hd)
        if params["rope_type"] == "default":
            inv, scale = 1.0 / pos_freqs, 1.0
        else:
            factor = params["factor"]
            orig = params["original_max_position_embeddings"]
            scale = 0.1 * math.log(factor) + 1.0
            lo = max(math.floor(hd * math.log(orig / (32 * 2 * math.pi)) / (2 * math.log(base))), 0)
            hi = min(math.ceil(hd * math.log(orig / (2 * math.pi)) / (2 * math.log(base))), hd - 1)
            ramp = torch.clamp((torch.arange(hd // 2, dtype=torch.float32) - lo) / (hi - lo), 0, 1)
            ext = 1 - ramp
            inv = (1.0 / (factor * pos_freqs)) * (1 - ext) + (1.0 / pos_freqs) * ext

        inv_exp = inv[None, None, :, None].expand(3, 1, -1, 1)
        freqs = (inv_exp @ pos3[:, :, None, :].float()).transpose(2, 3)
        interleaved = freqs[0].clone()
        for axis in (1, 2):
            idx = slice(axis, sections[axis] * 3, 3)
            interleaved[..., idx] = freqs[axis, ..., idx]
        emb = torch.cat((interleaved, interleaved), dim=-1)
        want_cos, want_sin = emb.cos()[0] * scale, emb.sin()[0] * scale

        got_inv = c.inv_freq(kind)
        assert torch.equal(got_inv, inv)
        assert c.gain(kind) == scale
        got_cos, got_sin = rope.tables(hd, seq, None, got_inv, gain=c.gain(kind))
        assert torch.equal(got_cos, want_cos)
        assert torch.equal(got_sin, want_sin)

    if (UPSTREAM / "modeling_text.py").is_file() and (UPSTREAM / "rope.py").is_file():
        _, up_rope, up_text = _load_upstream()
        dummy = torch.empty(1, seq, tc["hidden_size"], dtype=torch.float32)
        for kind in (SLIDING, FULL):
            params = tc["rope_parameters"][kind]
            inv_up, scale_up = up_rope.rope_inverse_frequencies(params, hd)
            assert torch.equal(c.inv_freq(kind), inv_up)
            assert c.gain(kind) == scale_up
            rot = up_text.Kanana2OTextRotaryEmbedding(params, hd, sections)
            cos_up, sin_up = rot(dummy, pos3)
            got_cos, got_sin = rope.tables(hd, seq, None, c.inv_freq(kind), gain=c.gain(kind))
            torch.testing.assert_close(got_cos, cos_up[0], atol=1e-6, rtol=0)
            torch.testing.assert_close(got_sin, sin_up[0], atol=1e-6, rtol=0)


def _upstream_text_model(ex):
    """Instantiate upstream Kanana2OTextModel from KANANA2_O_DIR with ex's text weights in FP32."""
    up_cfg, _, up_text = _load_upstream()
    tc = {k: v for k, v in ex.text_config.items() if k != "model_type"}
    cfg = up_cfg.Kanana2OTextConfig(**tc)
    model = up_text.Kanana2OTextModel(cfg)
    state = {key: ex.get(ex.prefix + key).float() for key in model.state_dict()}
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def test_restatement_matches_upstream_modeling_text(tiny_kanana):
    """Prove kanana2_o_pcc.load_reference matches upstream Kanana2OTextModel on prefill and
    cached decode over a prompt longer than sliding_window=16."""
    up = _upstream_text_model(tiny_kanana)
    ref = pcc._hf_model(tiny_kanana)

    prompt = list(range(1, 41))  # 40 > sliding_window 16
    ids = torch.tensor([prompt])
    pos = torch.arange(len(prompt)).view(1, 1, -1).expand(3, 1, -1)

    up_layers, ref_layers = {}, {}
    hooks = []
    for i in range(2):
        hooks.append(
            up.layers[i].register_forward_hook(
                lambda m, a, o, _i=i: up_layers.update({_i: o[0].detach().clone()})
            )
        )
        hooks.append(
            ref.model.layers[i].register_forward_hook(
                lambda m, a, o, _i=i: ref_layers.update({_i: o[0][0].detach().clone()})
            )
        )

    with torch.inference_mode():
        up_hidden, up_cache = up(up.embed_tokens(ids), pos, use_cache=True)
        up_logits = F.linear(up_hidden, up.embed_tokens.weight)
        ref_out = ref(input_ids=ids, use_cache=True)
    for h in hooks:
        h.remove()

    for i in range(2):
        torch.testing.assert_close(ref_layers[i], up_layers[i], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ref_out.logits, up_logits, rtol=1e-5, atol=1e-5)

    # Cached decode for 4 tokens past position 40 (well past sliding_window=16).
    ref_cache = ref_out.past_key_values
    next_tok = int(up_logits[0, -1].argmax())
    with torch.inference_mode():
        for step in range(4):
            step_ids = torch.tensor([[next_tok]])
            step_pos = torch.tensor([[[len(prompt) + step]]]).expand(3, 1, 1)
            up_h, up_cache = up(
                up.embed_tokens(step_ids), step_pos, past_key_values=up_cache, use_cache=True
            )
            up_step_logits = F.linear(up_h, up.embed_tokens.weight)
            ref_step = ref(input_ids=step_ids, past_key_values=ref_cache, use_cache=True)
            ref_cache = ref_step.past_key_values
            torch.testing.assert_close(ref_step.logits, up_step_logits, rtol=1e-5, atol=1e-5)
            next_tok = int(up_step_logits[0, -1].argmax())


def test_the_bar_notices_a_wrong_decoder(tiny_kanana):
    """Random weights must make every branch, gate/up order, window and scale matter: skipping
    either branch, swapping gate and up, changing attention scale, disabling the sliding window or
    changing YaRN scaling must each fall below the 0.99 bar."""
    tokens = list(range(1, 41))  # 40 > sliding_window 16
    right = pcc.reference(tiny_kanana, tokens, [0, 1])

    for i, (x, y, _) in right.items():
        assert pcc.pcc(x, y) < 0.95, f"layer {i} barely changes its input"

    def run_layer(i, mutate):
        m = pcc._hf_model(tiny_kanana, layers=[0, 1])
        layer = m.model.layers[i]
        with torch.no_grad():
            mutate(layer)
        x = right[i][0][None]
        pos = torch.arange(len(tokens)).view(1, 1, -1).expand(3, 1, -1)
        pe = m.model.rotary_emb[layer.attention_type](x, pos)
        with torch.inference_mode():
            y, _ = layer(x, pe, 0)
        return y[0]

    def swap_gate_up(layer):
        g = layer.mlp.gate_proj.weight.clone()
        layer.mlp.gate_proj.weight.copy_(layer.mlp.up_proj.weight)
        layer.mlp.up_proj.weight.copy_(g)

    for i in (0, 1):
        want = right[i][1]
        # Skipped attention branch
        y = run_layer(i, lambda layer: layer.self_attn.o_proj.weight.zero_())
        assert pcc.pcc(y, want) < 0.99, f"layer {i}: skipped attention"
        # Skipped MLP branch
        y = run_layer(i, lambda layer: layer.mlp.down_proj.weight.zero_())
        assert pcc.pcc(y, want) < 0.99, f"layer {i}: skipped MLP"
        # Swapped gate_proj and up_proj
        y = run_layer(i, swap_gate_up)
        assert pcc.pcc(y, want) < 0.99, f"layer {i}: swapped gate/up"
        # Wrong attention scale (1.0 instead of head_dim**-0.5)
        y = run_layer(i, lambda layer: setattr(layer.self_attn, "scaling", 1.0))
        assert pcc.pcc(y, want) < 0.99, f"layer {i}: wrong attention scale"
        # Wrong q_norm scale
        y = run_layer(i, lambda layer: layer.self_attn.q_norm.weight.mul_(0.1))
        assert pcc.pcc(y, want) < 0.99, f"layer {i}: wrong q_norm scale"

    # Sliding window on layer 0: widening past 40 leaves 0..15 equal and moves 16..39 below 0.99
    wide = pcc.reference(tiny_kanana, tokens, [0], {"sliding_window": 64})
    assert torch.equal(wide[0][1][:16], right[0][1][:16])
    assert pcc.pcc(wide[0][1][16:], right[0][1][16:]) < 0.99
    assert pcc.pcc(wide[0][1], right[0][1]) < 0.99

    # YaRN on layer 1: replacing YaRN (factor 40, gain 1.37) with default RoPE falls below 0.99
    no_yarn = {
        "rope_parameters": {
            FULL: {"rope_type": "default", "rope_theta": 10000.0},
            SLIDING: {"rope_type": "default", "rope_theta": 10000.0},
        }
    }
    wrong_rope = pcc.reference(tiny_kanana, tokens, [0, 1], no_yarn)
    assert torch.equal(wrong_rope[0][1], right[0][1])
    assert pcc.pcc(wrong_rope[1][1], right[1][1]) < 0.99


def test_reference_uses_the_export(tiny_kanana, monkeypatch):
    tokens = list(range(1, 25))  # 24 > sliding_window 16
    recorded = pcc.reference(tiny_kanana, tokens, [0, 1])
    assert [data[1].shape for data in recorded.values()] == [(24, 64)] * 2
    model = pcc._hf_model(tiny_kanana)
    for proj in ("self_attn.q_proj", "mlp.gate_proj", "mlp.up_proj"):
        got = model.get_submodule(f"model.layers.1.{proj}").weight
        want_w = tiny_kanana.get(f"model.language_model.layers.1.{proj}.weight").float()
        assert torch.equal(got, want_w)
    assert torch.equal(model.lm_head.weight, tiny_kanana.get(tiny_kanana.head_name).float())
    with monkeypatch.context() as patch:
        patch.setitem(tiny_kanana.config, "video_token_id", 76)
        with pytest.raises(ValueError, match="video_token_id=76"):
            model(input_ids=torch.tensor([[7, 76]]))

    greedy, logits = pcc.greedy_reference(tiny_kanana, tokens, 4)
    for step, row in enumerate(logits):
        with torch.inference_mode():
            direct = model(torch.tensor([tokens + greedy[:step]]), use_cache=False)
        torch.testing.assert_close(row, direct.logits[0, -1].double(), rtol=2e-4, atol=2e-5)


def test_window_boundary_and_cache_reuse(monkeypatch):
    """Zero queries and keys make attention the mean of the visible values."""
    from tensix_runner.models.kanana2_o_pcc import _attention_mask

    def fill(cache, rows, table, *, batch_idx):
        pages = rows.shape[-2] // BLOCK
        cache[table[batch_idx, :pages].long()] = rows.reshape(pages, 1, BLOCK, 1)

    def update(cache, row, *, update_idxs_tensor, page_table):
        page, offset = divmod(int(update_idxs_tensor[0]), BLOCK)
        cache[page_table[0, page], 0, offset] = row.flatten()

    def prefill_attend(q, k, v, *, is_causal, sliding_window_size=None, **kwargs):
        assert is_causal
        positions = torch.arange(q.shape[-2])
        distance = positions[:, None] - positions
        visible = distance >= 0
        if sliding_window_size is not None:
            visible &= distance < sliding_window_size
        return F.scaled_dot_product_attention(q, k, v, attn_mask=visible)

    def decode_attend(q, k, v, *, cur_pos_tensor, page_table_tensor, sliding_window_size, **kw):
        end = int(cur_pos_tensor[0]) + 1
        start = max(0, end - sliding_window_size) if sliding_window_size is not None else 0
        pages = page_table_tensor[0].long()
        return v[pages].reshape(-1)[start:end].mean()

    fake = types.SimpleNamespace(
        bfloat16=torch.bfloat16,
        int32=torch.int32,
        TILE_LAYOUT=None,
        ROW_MAJOR_LAYOUT=None,
        DRAM_MEMORY_CONFIG=None,
        zeros=lambda shape, **kwargs: torch.zeros(shape),
        from_torch=lambda x, **kwargs: x,
        deallocate=lambda x: None,
        experimental=types.SimpleNamespace(paged_fill_cache=fill, paged_update_cache=update),
        transformer=types.SimpleNamespace(
            scaled_dot_product_attention=prefill_attend,
            paged_scaled_dot_product_attention_decode=decode_attend,
        ),
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    monkeypatch.setattr(kanana2_o.ops, "compute_config", lambda *args: None)
    monkeypatch.setattr(kanana2_o.ops, "sdpa_config", lambda *args: None)
    cfg = Kanana2OConfig(PUBLISHED["text_config"], PUBLISHED)
    layer = object.__new__(kanana2_o.Kanana2OLayer)
    layer.model = types.SimpleNamespace(cfg=cfg, device=None)
    layer.i, layer.kv = 0, PagedKV(None, 1, 1, 1056)

    def prefill(values):
        zeros = torch.zeros_like(values)
        return layer._prefill_attention(zeros, zeros, values).flatten()

    def decode(pos, value):
        row = torch.tensor([[[[float(value)]]]])
        zeros = torch.zeros_like(row)
        return layer._decode_attention(zeros, zeros, row, torch.tensor([pos]), 1).item()

    long = torch.zeros(1, 1, 1056, 1)
    long[..., 0, :] = 1024
    long[..., 1025, :] = 4096
    assert prefill(long)[1023:1025].tolist() == pytest.approx([1.0, 0.0])
    mask, _ = _attention_mask(0, 1056, 1056, True, cfg.window, long.device)
    assert mask[0, 0, 1023:1025, 0].tolist() == [True, False]

    prompt = long[..., :1024, :]
    prefill(prompt)
    assert decode(1023, 0) == pytest.approx(1.0)
    prefill(prompt)
    assert decode(1024, 2048) == pytest.approx(2.0)
    mask, _ = _attention_mask(1024, 1, 1025, True, cfg.window, long.device)
    assert mask[0, 0, 0, :2].tolist() == [False, True]

    short = torch.full((1, 1, 32, 1), 4096.0)  # three real rows followed by padding
    short[..., :3, 0] = torch.tensor([2.0, 4.0, 8.0])
    assert prefill(short)[:3].tolist() == pytest.approx([2.0, 3.0, 14.0 / 3.0])
    assert decode(3, 10) == pytest.approx(6.0)


def test_chat_template_supports_thinking_mode(tmp_path):
    path = _build_export(tmp_path / "chat")
    tpl = UPSTREAM / "chat_template.jinja"
    if tpl.is_file():
        (path / "chat_template.jinja").write_text(tpl.read_text())
    else:
        (path / "chat_template.jinja").write_text(
            "{% set mode = 'think' if thinking_mode is true else 'no_think' %}"
            "{% for m in messages %}"
            "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
            "{% endfor %}"
            "<|im_start|>assistant\n"
            "{% if mode == 'think' %}<think>\n"
            "{% else %}<think>\n\n</think>\n\n{% endif %}"
        )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|begin_of_text|>", "eos_token": "<|im_end|>"})
    )
    ex = Export(path)
    try:
        plain = generate.chat_prompt(ex, [{"role": "user", "content": "hello"}], thinking=False)
        think = generate.chat_prompt(ex, [{"role": "user", "content": "hello"}], thinking=True)
        assert plain == (
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        assert think == "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n"
    finally:
        ex.close()


@pytest.mark.device
def test_device_layers_match_reference(tiny_kanana, device):
    """Both layer kinds on device: 32-token prefill + 4 decode steps, all past sliding_window=16,
    plus exact fused QKV weight check."""
    import ttnn

    model = load(tiny_kanana, device, max_seq=128, layers=[0, 1], head=False)
    assert sorted(model.ropes) == [FULL, SLIDING]
    assert [model.layers[i].window for i in (0, 1)] == [16, None]
    stem = "model.language_model.layers.1.self_attn."
    stored = torch.cat([tiny_kanana.get(f"{stem}{p}_proj.weight") for p in "qkv"])
    assert torch.equal(ttnn.to_torch(model.layers[1].wqkv), stored.T)

    tokens = torch.randint(1, 77, (36,), generator=torch.Generator().manual_seed(7)).tolist()
    result = pcc.check_layers(model, tokens, 32, [0, 1], log=print)
    assert set(result) == {(i, s) for i in (0, 1) for s in ("prefill", 32, 33, 34, 35)}
    assert all(value >= 0.99 for value, _ in result.values()), result


@pytest.mark.device
def test_device_layer_pcc_detects_a_skipped_mlp(tiny_kanana, device, monkeypatch):
    import ttnn

    tokens = list(range(1, 41))
    model = load(tiny_kanana, device, max_seq=64, layers=[0], head=False)
    correct = pcc.check_layers(model, tokens, len(tokens), [0])[0, "prefill"][0]
    assert correct >= 0.99

    monkeypatch.setattr(model.layers[0], "mlp", ttnn.zeros_like)
    skipped = pcc.check_layers(model, tokens, len(tokens), [0])[0, "prefill"][0]
    assert skipped < 0.99


@pytest.mark.device
def test_device_logits_and_tokens_match_reference(tiny_kanana, device):
    """Whole model with tied head over vocab 77 (not a multiple of 32), prompt of 24 tokens
    (> sliding_window 16), then 4 teacher-forced decode steps."""
    import ttnn

    from tensix_runner.models.qwen3 import head_logits

    prompt = torch.randint(1, 77, (24,), generator=torch.Generator().manual_seed(11)).tolist()
    model = load(tiny_kanana, device, max_seq=128)
    want, rows = pcc.greedy_reference(tiny_kanana, prompt, 5)
    h = model._norm_final(model.prefill_layers(model.embed(model.ids(prompt))))
    got = ttnn.to_torch(head_logits(model, h)).float()
    got = got.reshape(-1, got.shape[-1])[: len(prompt), :77]
    hidden = ttnn.to_torch(h).float().reshape(-1, model.cfg.dim)[: len(prompt)]
    expected = F.linear(hidden, tiny_kanana.get(tiny_kanana.head_name).float())
    torch.testing.assert_close(got, expected, rtol=0.02, atol=0.01)
    with torch.inference_mode():
        full = pcc._hf_model(tiny_kanana)(torch.tensor([prompt])).logits[0]
    assert min(pcc.pcc(a, b) for a, b in zip(got, full, strict=True)) >= 0.999
    error = float((got - full).abs().max() / full.abs().max())

    ids = [model.prefill(prompt)]
    for k in range(4):
        ids.append(model.decode(want[k], len(prompt) + k))
    for step, (g, w, row) in enumerate(zip(ids, want, rows, strict=True)):
        limit = 0.03 if step else 2 * error
        assert g == w or row[w] - row[g] <= limit * row.abs().max(), (step, ids, want, error)
