# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Llama family loading, config refusals and RoPE frequencies on the host. With a Qwen3 export
in TENSIX_RUNNER_EXPORT, check layer 0 on a card or ttsim against transformers: a prefill of 32
positions and one decode step, each at PCC 0.99 or better."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensix_runner import ops
from tensix_runner.export import Export
from tensix_runner.models import FAMILIES, load
from tensix_runner.models.qwen3 import Config

MISTRAL = {
    "hidden_size": 4096,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "intermediate_size": 14336,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-5,
    "rope_theta": 1e6,
    "sliding_window": None,
    "vocab_size": 32768,
}
LLAMA = {
    **MISTRAL,
    "vocab_size": 128256,
    "attention_bias": False,
    "mlp_bias": False,
    "max_position_embeddings": 131072,
    "rope_theta": 500000,
    "rope_scaling": {
        "rope_type": "llama3",
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192,
    },
}


@pytest.mark.parametrize("rope_field", ["rope_scaling", "rope_parameters"])
def test_llama_rope_matches_transformers(rope_field):
    hf = pytest.importorskip("transformers.models.llama.modeling_llama")
    tc = dict(LLAMA)
    if rope_field == "rope_parameters":
        tc[rope_field] = {"rope_theta": tc.pop("rope_theta"), **tc.pop("rope_scaling")}
    got = Config(tc, llama=True).inv_freq()
    want = hf.LlamaRotaryEmbedding(hf.LlamaConfig(**tc)).inv_freq
    torch.testing.assert_close(got, want, atol=0, rtol=1e-6)


def test_mistral_rope_matches_transformers():
    hf = pytest.importorskip("transformers.models.mistral.modeling_mistral")
    got = Config(MISTRAL, llama=True).inv_freq()
    want = hf.MistralRotaryEmbedding(hf.MistralConfig(**MISTRAL)).inv_freq
    assert torch.equal(got, want)


@pytest.mark.parametrize(
    "key, value, error",
    [
        ("sliding_window", 4096, "sliding_window"),
        ("attention_bias", True, "attention_bias"),
        ("mlp_bias", True, "mlp_bias"),
        ("hidden_act", "gelu", "hidden_act"),
        ("rope_scaling", {"rope_type": "linear"}, "rope_type"),
        ("rope_parameters", {"rope_type": "dynamic"}, "rope_type"),
    ],
)
def test_llama_unsupported_config(key, value, error):
    with pytest.raises(NotImplementedError, match=error):
        Config({**MISTRAL, key: value}, llama=True)


@pytest.mark.parametrize(
    "model_type, tc, head_format", [("llama", LLAMA, "bfp8"), ("mistral", MISTRAL, "bf16")]
)
def test_llama_loads_without_head_norms(model_type, tc, head_format, monkeypatch):
    """Load one layer and the untied head from a stub with the Llama family tensor names."""
    prefix = "model."
    layer = prefix + "layers.0."
    shapes = {
        "self_attn.q_proj": (64, 64),
        "self_attn.k_proj": (32, 64),
        "self_attn.v_proj": (32, 64),
        "self_attn.o_proj": (64, 64),
        "mlp.gate_proj": (96, 64),
        "mlp.up_proj": (96, 64),
        "mlp.down_proj": (64, 96),
    }
    tensors = {
        f"{layer}{name}.weight": torch.full(shape, float(i))
        for i, (name, shape) in enumerate(shapes.items(), 1)
    }
    tensors[layer + "input_layernorm.weight"] = torch.ones(64)
    tensors[layer + "post_attention_layernorm.weight"] = torch.ones(64)
    tensors[prefix + "embed_tokens.weight"] = torch.zeros(64, 64)
    tensors[prefix + "norm.weight"] = torch.ones(64)
    tensors["lm_head.weight"] = torch.ones(64, 64)
    config = {
        **tc,
        "model_type": model_type,
        "hidden_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 1,
        "intermediate_size": 96,
        "vocab_size": 64,
    }
    export = SimpleNamespace(
        model_type=model_type,
        text_config=config,
        prefix=prefix,
        embed_name=prefix + "embed_tokens.weight",
        head_name="lm_head.weight",
        head_format=head_format,
        formats=dict.fromkeys(((0, name) for name in shapes), "bfp4"),
        get=tensors.__getitem__,
    )
    device = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=1, y=1))
    monkeypatch.setitem(sys.modules, "ttnn", MagicMock())
    monkeypatch.setattr(ops, "matrix", lambda dev, w, fmt, kernel=True: (w, fmt))
    model = load(export, device, max_seq=32)

    assert FAMILIES[model_type] == "llama"
    assert not model.cfg.qk_norm
    w, fmt = model.layers[0].wqkv
    assert fmt == "bfp4"
    assert torch.equal(w, torch.cat([tensors[layer + f"self_attn.{n}_proj.weight"] for n in "qkv"]))
    assert model.head[0] is tensors["lm_head.weight"]
    assert model.head[1] == head_format


@pytest.mark.device
@pytest.mark.export
def test_layer0(export_dir, device):
    pytest.importorskip("transformers")
    from tensix_runner import pcc

    ex = Export(export_dir)
    if ex.model_type != "qwen3":
        pytest.skip(f"{ex.model_type} is not a Qwen3 export")
    model = load(ex, device, max_seq=256, layers=[0], head=False)
    res = pcc.check_layers(model, pcc.prompt_tokens(ex, 33), 32, [0], log=lambda s: None)
    assert set(res) == {(0, "prefill"), (0, 32)}
    assert all(r >= 0.99 for r, _ in res.values()), res
