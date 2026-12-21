# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""LFM2 (KV1) on the LFM3 blocks: full attention without gates, a three-layer synthetic export."""

import json

import pytest
import torch
from conftest import write_export
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from tensix_runner import generate, pcc
from tensix_runner.bfp import bfp, on_grid
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, check_modes, lfm3, load

KV1_TEXT = {
    "model_type": "lfm2",
    "hidden_size": 2048,
    "intermediate_size": 12288,
    "block_auto_adjust_ff_dim": True,
    "block_ffn_dim_multiplier": 1.0,
    "block_multiple_of": 256,
    "num_hidden_layers": 4,
    "layer_types": ["conv", "conv", "full_attention", "conv"],
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 65536,
    "norm_eps": 1e-5,
    "conv_L_cache": 3,
    "conv_bias": False,
    "max_position_embeddings": 128000,
    "rope_parameters": {"rope_theta": 1e6, "rope_type": "default"},
    "kv1_enabled": False,
    "kv_cache_quant": {"bits": 2, "levels": 4, "hadamard": True},
}


def _tiny_config():
    return {
        "architectures": ["Lfm2ForCausalLM"],
        "model_type": "lfm2",
        "hidden_size": 64,
        "intermediate_size": 144,
        "block_auto_adjust_ff_dim": True,
        "block_ffn_dim_multiplier": 1.0,
        "block_multiple_of": 32,
        "num_hidden_layers": 3,
        "layer_types": ["conv", "full_attention", "conv"],
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": 64,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 63,
        "norm_eps": 1e-5,
        "conv_L_cache": 3,
        "conv_bias": False,
        "max_position_embeddings": 128,
        "tie_word_embeddings": True,
        "rope_parameters": {"rope_theta": 1e6, "rope_type": "default"},
        "kv1_enabled": False,
        "kv_cache_quant": {"bits": 2, "levels": 4, "hadamard": True},
    }


@pytest.fixture
def tiny_lfm2(tmp_path):
    config = _tiny_config()
    rng = torch.Generator().manual_seed(2024)
    prefix = "model."
    embed = prefix + "embed_tokens.weight"
    tensors = {
        embed: torch.randn(64, 64, generator=rng).bfloat16(),
        prefix + "embedding_norm.weight": (1 + 0.1 * torch.randn(64, generator=rng)).bfloat16(),
    }
    attention = {
        "self_attn.q_proj": (64, 64),
        "self_attn.k_proj": (32, 64),
        "self_attn.v_proj": (32, 64),
        "self_attn.out_proj": (64, 64),
    }
    layers = {}
    for i, kind in enumerate(config["layer_types"]):
        p = f"{prefix}layers.{i}."
        mlp = {
            "feed_forward.w1": (96, 64),
            "feed_forward.w3": (96, 64),
            "feed_forward.w2": (64, 96),
        }
        conv = {"conv.in_proj": (192, 64), "conv.out_proj": (64, 64)}
        mixer = conv if kind == "conv" else attention
        layers[str(i)] = dict.fromkeys(mixer | mlp, "bfp8")
        for name, shape in (mixer | mlp).items():
            raw = torch.randn(shape, generator=rng) * 0.05
            tensors[p + name + ".weight"] = bfp(raw.T.contiguous(), 7).T.contiguous().bfloat16()
        for norm in ("operator_norm", "ffn_norm"):
            tensors[p + norm + ".weight"] = (1 + 0.1 * torch.randn(64, generator=rng)).bfloat16()
        if kind == "conv":
            tensors[p + "conv.conv.weight"] = (
                0.5 * torch.randn(64, 1, 3, generator=rng)
            ).bfloat16()
        else:
            for norm in ("q_layernorm", "k_layernorm"):
                weight = 1 + 0.1 * torch.randn(32, generator=rng)
                tensors[p + f"self_attn.{norm}.weight"] = weight.bfloat16()
    path = write_export(tmp_path / "lfm2", tensors, layers, config, lm_head_tensor=embed)
    tokenizer = Tokenizer(WordLevel({"<unk>": 0, "hello": 2, "there": 3}, unk_token="<unk>"))
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text("{}")
    (path / "chat_template.jinja").write_text("{{ messages[0].content }}")
    return path


def test_kv1_config():
    cfg = lfm3.Config(KV1_TEXT)
    assert cfg.lfm2 and not cfg.gate and not cfg.sandwich
    assert (cfg.head_dim, cfg.intermediate, cfg.taps, cfg.window) == (64, 8192, 3, None)
    assert cfg.rope == {lfm3.FULL: (1e6, 32)}
    assert cfg.types == ("conv", "conv", "full_attention", "conv")


def test_lfm2_layer_types_from_full_attn_idxs():
    tc = {**KV1_TEXT, "layer_types": None, "full_attn_idxs": [1, 3]}
    assert lfm3.Config(tc).types == ("conv", "full_attention", "conv", "full_attention")
    with pytest.raises(ExportError, match="layer_types or full_attn_idxs"):
        lfm3.Config({**KV1_TEXT, "layer_types": None})


@pytest.mark.parametrize(
    "change, match",
    [
        ({"kv1_enabled": True}, "2-bit KV cache"),
        ({"conv_bias": True}, "bias-free"),
        ({"layer_types": ["conv", "sliding_attention", "conv", "conv"]}, "layer_types"),
        ({"rope_parameters": {"rope_theta": 1e6, "rope_type": "yarn"}}, "RoPE type"),
    ],
)
def test_lfm2_refuses_what_it_does_not_run(change, match):
    with pytest.raises((NotImplementedError, ExportError), match=match):
        lfm3.Config({**KV1_TEXT, **change})


def test_lfm2_export(tiny_lfm2):
    ex = Export(tiny_lfm2)
    try:
        assert FAMILIES[ex.model_type] == "lfm3"
        assert ex.prefix == "model."
        assert ex.head_name == ex.embed_name == "model.embed_tokens.weight"
        assert all(on_grid(ex.get(name), fmt) for _, _, fmt, name in ex.matrices())
        assert ex.formats[1, "self_attn.out_proj"] == "bfp8"
        check_modes(ex, trace=True)
        with pytest.raises(NotImplementedError, match="speculative"):
            check_modes(ex, speculative=True)
        assert generate.sampling_options(ex, temperature=0.7, top_k=8, seed=3).top_k == 8
    finally:
        ex.close()


def test_lfm2_export_without_manifest(tiny_lfm2, monkeypatch, tmp_path):
    # KV1's published export has no quant4.json: the formats come from the weights' grids.
    monkeypatch.setenv("TENSIX_RUNNER_CACHE_DIR", str(tmp_path / "cache"))
    (tiny_lfm2 / "quant4.json").unlink()
    ex = Export(tiny_lfm2)
    try:
        assert ex.formats[0, "conv.in_proj"] == "bfp8"
        assert ex.formats[1, "self_attn.out_proj"] == "bfp8"
        assert (0, "conv.conv") not in ex.formats
    finally:
        ex.close()


def test_lfm2_transformers_reference(tiny_lfm2):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Lfm2ForCausalLM"):
        pytest.skip("requires Transformers with native LFM2")
    ex = Export(tiny_lfm2)
    tokens = list(range(1, 14))
    try:
        recorded = pcc.reference(ex, tokens, [0, 1, 2])
        assert [data[1].shape for data in recorded.values()] == [(13, 64)] * 3
        layers = pcc.lfm3_layer_reference(ex, tokens, [0, 1])
        for i, (x, y, mixer) in layers.items():
            torch.testing.assert_close(x, recorded[i][0])
            torch.testing.assert_close(y, recorded[i][1])
            assert mixer.shape == y.shape and not torch.equal(mixer, y)
        greedy, logits = pcc.greedy_reference(ex, tokens, 2)
        model = pcc._hf_model(ex)
        for step, row in enumerate(logits):
            with torch.inference_mode():
                direct = model(torch.tensor([tokens + greedy[:step]]), use_cache=False)
            torch.testing.assert_close(row, direct.logits[0, -1].double(), rtol=2e-4, atol=2e-5)
    finally:
        ex.close()


def test_lfm2_reference_matches_kv1_class_with_quantization_off(tiny_lfm2):
    """The export's own KV1 class with kv1_enabled false is transformers' LFM2."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Lfm2ForCausalLM"):
        pytest.skip("requires Transformers with native LFM2")
    from transformers.models.lfm2.modeling_lfm2 import Lfm2Attention

    ex = Export(tiny_lfm2)
    try:
        model = pcc._hf_model(ex)
        assert type(model).__name__ == "Lfm2ForCausalLM"
        assert all(
            type(layer.self_attn) is Lfm2Attention
            for layer in model.model.layers
            if layer.is_attention_layer
        )
        assert json.loads((tiny_lfm2 / "config.json").read_text())["kv1_enabled"] is False
    finally:
        ex.close()


@pytest.mark.device
def test_lfm2_layers_match_transformers(tiny_lfm2, device):
    import ttnn

    pytest.importorskip("transformers")
    ex = Export(tiny_lfm2)
    try:
        model = load(ex, device, max_seq=32, layers=[0, 1, 2], head=False)
        attention = model.layers[1].mixer
        assert attention.gate is None
        stem = "model.layers.1.self_attn."
        assert torch.equal(ttnn.to_torch(attention.wo), ex.get(stem + "out_proj.weight").T)
        tokens = list(range(1, 9))
        result = pcc.check_layers(model, tokens, 5, [0, 1, 2], log=print)
        assert result and all(value >= 0.99 for value, _ in result.values()), result
    finally:
        ex.close()


@pytest.mark.device
def test_lfm2_greedy_matches_transformers(tiny_lfm2, device):
    pytest.importorskip("transformers")
    ex = Export(tiny_lfm2)
    try:
        model = load(ex, device, max_seq=32)
        tokens = list(range(1, 9))
        want, _ = pcc.greedy_reference(ex, tokens, 4)
        got = [model.prefill(tokens)]
        for step in range(3):
            got.append(model.decode(got[-1], len(tokens) + step))
        assert got == want
    finally:
        ex.close()
