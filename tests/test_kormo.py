# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""KORMo's text decoder inside a LLaVA-OneVision checkpoint, with a two-layer synthetic export."""

import pytest
import torch
from conftest import write_export
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from tensix_runner import pcc
from tensix_runner.bfp import bfp
from tensix_runner.export import Export
from tensix_runner.models import FAMILIES, check_modes, kormo, load

TEXT = {
    "architectures": ["KORMoForCausalLM"],
    "model_type": "kormo",
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "hidden_act": "silu",
    "vocab_size": 64,
    "rms_norm_eps": 1e-5,
    "max_position_embeddings": 128,
    "rope_parameters": {"rope_theta": 8e6, "rope_type": "default"},
    "rope_theta": 8e6,
    "mask_type": None,
    "pretraining_tp": 1,
    "pretrain_tp": 1,
    "tie_word_embeddings": False,
    "attention_bias": False,
    "mlp_bias": False,
    "bos_token_id": 1,
    "eos_token_id": 63,
    "pad_token_id": 0,
}


@pytest.fixture
def tiny_kormo(tmp_path):
    config = {
        "architectures": ["LlavaOnevisionForConditionalGeneration"],
        "model_type": "llava_onevision",
        "text_config": TEXT,
        "vision_config": {"model_type": "siglip_vision_model", "hidden_size": 32},
        "tie_word_embeddings": False,
    }
    rng = torch.Generator().manual_seed(808)
    lm = "language_model."
    prefix = lm + "model."
    tensors = {
        prefix + "embed_tokens.weight": torch.randn(64, 64, generator=rng).bfloat16(),
        prefix + "norm.weight": (1 + 0.1 * torch.randn(64, generator=rng)).bfloat16(),
        lm + "lm_head.weight": (0.1 * torch.randn(64, 64, generator=rng)).bfloat16(),
        # the vision tower and projector stay in the checkpoint and are not loaded
        "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight": torch.randn(
            32, 32, generator=rng
        ).bfloat16(),
        "multi_modal_projector.linear_1.weight": torch.randn(64, 32, generator=rng).bfloat16(),
    }
    shapes = {
        "self_attn.q_proj": (64, 64),
        "self_attn.k_proj": (32, 64),
        "self_attn.v_proj": (32, 64),
        "self_attn.o_proj": (64, 64),
        "mlp.gate_proj": (96, 64),
        "mlp.up_proj": (96, 64),
        "mlp.down_proj": (64, 96),
    }
    layers = {}
    for i in range(2):
        p = f"{prefix}layers.{i}."
        layers[str(i)] = dict.fromkeys(shapes, "bfp8")
        for name, shape in shapes.items():
            raw = torch.randn(shape, generator=rng) * 0.05
            tensors[p + name + ".weight"] = bfp(raw.T.contiguous(), 7).T.contiguous().bfloat16()
        for norm in ("pre_attention_layernorm", "pre_mlp_layernorm"):
            tensors[p + norm + ".weight"] = (1 + 0.1 * torch.randn(64, generator=rng)).bfloat16()
    path = write_export(tmp_path / "kormo", tensors, layers, config)
    (path / "quant4.json").unlink()  # as published: formats come from the weights' grids
    tokenizer = Tokenizer(WordLevel({"<unk>": 0, "hello": 2, "there": 3}, unk_token="<unk>"))
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text("{}")
    (path / "chat_template.jinja").write_text("{{ messages[0].content }}")
    return path


@pytest.fixture(autouse=True)
def _format_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TENSIX_RUNNER_CACHE_DIR", str(tmp_path / "cache"))


def test_kormo_export(tiny_kormo):
    ex = Export(tiny_kormo)
    try:
        assert ex.model_type == "kormo" and FAMILIES["kormo"] == "kormo"
        assert ex.prefix == "language_model.model."
        assert ex.head_name == "language_model.lm_head.weight"
        assert ex.formats[0, "self_attn.q_proj"] == "bfp8"
        assert {layer for layer, _ in ex.formats} == {0, 1}
        check_modes(ex, trace=True)
        with pytest.raises(NotImplementedError, match="speculative"):
            check_modes(ex, speculative=True)
    finally:
        ex.close()


@pytest.mark.parametrize(
    "change, match",
    [
        ({"mask_type": "sliding"}, "mask_type"),
        ({"pretraining_tp": 2}, "pretraining_tp"),
        ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "rope_scaling"),
        ({"architectures": ["KORMoMoeForCausalLM"]}, "architectures"),
    ],
)
def test_kormo_refuses_other_variants(change, match):
    with pytest.raises(NotImplementedError, match=match):
        kormo.check_config({}, {**TEXT, **change})


def test_kormo_reference(tiny_kormo):
    pytest.importorskip("transformers")
    ex = Export(tiny_kormo)
    tokens = list(range(1, 12))
    try:
        recorded = pcc.reference(ex, tokens, [0, 1])
        assert [data[1].shape for data in recorded.values()] == [(11, 64)] * 2
        model = pcc._hf_model(ex)
        layer = model.model.layers[1]
        stem = "language_model.model.layers.1."
        assert torch.equal(
            layer.input_layernorm.weight, ex.get(stem + "pre_attention_layernorm.weight").float()
        )
        assert torch.equal(
            layer.post_attention_layernorm.weight, ex.get(stem + "pre_mlp_layernorm.weight").float()
        )
        assert torch.equal(model.lm_head.weight, ex.get("language_model.lm_head.weight").float())
        greedy, logits = pcc.greedy_reference(ex, tokens, 3)
        for step, row in enumerate(logits):
            with torch.inference_mode():
                direct = model(torch.tensor([tokens + greedy[:step]]), use_cache=False)
            torch.testing.assert_close(row, direct.logits[0, -1].double(), rtol=2e-4, atol=2e-5)
    finally:
        ex.close()


@pytest.mark.device
def test_kormo_layers_match_reference(tiny_kormo, device):
    pytest.importorskip("transformers")
    ex = Export(tiny_kormo)
    try:
        model = load(ex, device, max_seq=64, layers=[0, 1], head=False)
        import ttnn

        from tensix_runner.models.qwen3 import Qwen3Layer

        assert type(model.layers[0]) is Qwen3Layer
        norm = ttnn.to_torch(model.layers[1].mlp_norm).reshape(-1)[:64]
        want = ex.get("language_model.model.layers.1.pre_mlp_layernorm.weight")
        assert torch.equal(norm.bfloat16(), want)
        tokens = list(range(1, 41))
        result = pcc.check_layers(model, tokens, 32, [0, 1], log=print)
        assert result and all(value >= 0.99 for value, _ in result.values()), result
    finally:
        ex.close()


@pytest.mark.device
def test_kormo_greedy_matches_reference(tiny_kormo, device):
    pytest.importorskip("transformers")
    ex = Export(tiny_kormo)
    try:
        model = load(ex, device, max_seq=64)
        tokens = list(range(1, 9))
        want, _ = pcc.greedy_reference(ex, tokens, 4)
        got = [model.prefill(tokens)]
        for step in range(3):
            got.append(model.decode(got[-1], len(tokens) + step))
        assert got == want
    finally:
        ex.close()
