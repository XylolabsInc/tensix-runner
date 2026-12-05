# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Gemma 4 on the host: which layer's KV cache each layer reads, the RoPE frequencies of both
layer types (against transformers where it is installed), and gemma-4-12B's KV heads, keys as values
and loading without per-layer inputs. The device tests pack gemma-4-12B's fused q, k and k matrices
exactly, and run a KV-sharing layer and the layer it reads on a Gemma 4 export
(TENSIX_RUNNER_EXPORT), each at PCC 0.99 or better."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensix_runner import ops, weights
from tensix_runner.models import FAMILIES, load
from tensix_runner.models.gemma4 import FULL, SLIDING, Config

# gemma-4-E2B's text config, the values the runner reads
E2B = {
    "hidden_size": 1536,
    "num_hidden_layers": 35,
    "layer_types": [FULL if i % 5 == 4 else SLIDING for i in range(35)],
    "num_attention_heads": 8,
    "num_key_value_heads": 1,
    "head_dim": 256,
    "global_head_dim": 512,
    "rms_norm_eps": 1e-6,
    "vocab_size": 262144,
    "sliding_window": 512,
    "num_kv_shared_layers": 20,
    "hidden_size_per_layer_input": 256,
    "final_logit_softcapping": 30.0,
    "hidden_activation": "gelu_pytorch_tanh",
    "attention_k_eq_v": False,
    "enable_moe_block": False,
    "rope_parameters": {
        FULL: {"partial_rotary_factor": 0.25, "rope_theta": 1e6, "rope_type": "proportional"},
        SLIDING: {"rope_theta": 1e4, "rope_type": "default"},
    },
}

# gemma-4-12B's text config with one layer of each attention type.
GEMMA_12B = {
    "hidden_size": 3840,
    "num_hidden_layers": 2,
    "layer_types": [SLIDING, FULL],
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "num_global_key_value_heads": 1,
    "head_dim": 256,
    "global_head_dim": 512,
    "rms_norm_eps": 1e-6,
    "vocab_size": 262144,
    "sliding_window": 1024,
    "num_kv_shared_layers": 0,
    "hidden_size_per_layer_input": 0,
    "final_logit_softcapping": 30.0,
    "hidden_activation": "gelu_pytorch_tanh",
    "attention_k_eq_v": True,
    "use_bidirectional_attention": "vision",
    "enable_moe_block": False,
    "rope_parameters": E2B["rope_parameters"],
}


def test_kv_sources():
    c = Config(E2B)
    assert c.first_shared == 15
    assert [c.source(i) for i in range(15)] == list(range(15))
    # the last sliding layer before 15 is 13, the last full one 14
    assert all(c.source(i) == (14 if i % 5 == 4 else 13) for i in range(15, 35))


def test_rope_frequencies():
    c = Config(E2B)
    f = c.inv_freq(FULL)
    assert f.shape == (256,)
    want = 1.0 / (1e6 ** (torch.arange(0, 128, 2).float() / 512))
    assert torch.equal(f[:64], want) and torch.equal(f[64:], torch.zeros(192))
    s = c.inv_freq(SLIDING)
    assert torch.allclose(s, 1.0 / (1e4 ** (torch.arange(0, 256, 2).float() / 256)))


def test_rope_frequencies_match_transformers():
    pytest.importorskip("transformers")
    from transformers import Gemma4TextConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    hf = Gemma4TextConfig(**E2B)
    c = Config(E2B)
    got, _ = ROPE_INIT_FUNCTIONS["proportional"](hf, "cpu", layer_type=FULL)
    assert torch.allclose(c.inv_freq(FULL), got.float())


def test_unsupported_variants():
    for key, value in (
        ("enable_moe_block", True),
        ("attention_bias", True),
        ("hidden_activation", "silu"),
    ):
        with pytest.raises(NotImplementedError, match=key):
            Config({**E2B, key: value})


def test_unified_head_counts():
    c = Config(GEMMA_12B)
    assert c.heads == 16
    assert (c.kv_heads_of(SLIDING), c.head_dim_of(SLIDING)) == (8, 256)
    assert (c.kv_heads_of(FULL), c.head_dim_of(FULL)) == (1, 512)
    assert Config({**GEMMA_12B, "attention_k_eq_v": False}).kv_heads_of(FULL) == 8
    assert Config({**GEMMA_12B, "num_global_key_value_heads": None}).kv_heads_of(FULL) == 8


@pytest.mark.parametrize("value", [None, False, "vision"])
def test_unified_text_attention(value):
    Config({**GEMMA_12B, "use_bidirectional_attention": value})


@pytest.mark.parametrize("value", ["all", True])
def test_unified_bidirectional_attention_refused(value):
    with pytest.raises(NotImplementedError, match="bidirectional attention"):
        Config({**GEMMA_12B, "use_bidirectional_attention": value})


def test_unified_rope_matches_transformers():
    pytest.importorskip("transformers")
    hf = pytest.importorskip("transformers.models.gemma4_unified.modeling_gemma4_unified")
    rope = hf.Gemma4UnifiedTextRotaryEmbedding(hf.Gemma4UnifiedTextConfig(**GEMMA_12B))
    c = Config(GEMMA_12B)
    for kind in (SLIDING, FULL):
        assert torch.allclose(c.inv_freq(kind), getattr(rope, f"{kind}_inv_freq").float())


@pytest.fixture(params=["bfp4", "bfp8"])
def unified_model(request, monkeypatch):
    """Load a stub export with the 12B tensor names and small, tile-aligned weights."""
    fmt = request.param
    tc = {**GEMMA_12B, "hidden_size": 32, "vocab_size": 32}
    prefix = "model.language_model."
    embed_name = prefix + "embed_tokens.weight"
    tensors = {embed_name: torch.ones(32, 32)}
    formats = {}
    for i, (hd, kv_heads) in enumerate(((256, 8), (512, 1))):
        p = f"{prefix}layers.{i}."
        projs = {
            "self_attn.q_proj": (16 * hd, 32, 0.5),
            "self_attn.k_proj": (kv_heads * hd, 32, -0.75),
            "self_attn.o_proj": (32, 16 * hd, 1.0),
            "mlp.gate_proj": (32, 32, 1.0),
            "mlp.up_proj": (32, 32, 1.0),
            "mlp.down_proj": (32, 32, 1.0),
        }
        if i == 0:
            projs["self_attn.v_proj"] = (kv_heads * hd, 32, 0.25)
        for name, (out_dim, in_dim, value) in projs.items():
            tensors[p + name + ".weight"] = torch.full((out_dim, in_dim), value)
            formats[i, name] = fmt
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            tensors[p + name + ".weight"] = torch.ones(32)
        tensors[p + "self_attn.q_norm.weight"] = torch.ones(hd)
        tensors[p + "self_attn.k_norm.weight"] = torch.ones(hd)
        tensors[p + "layer_scalar"] = torch.ones(1)
    export = SimpleNamespace(
        model_type="gemma4_unified_text",
        text_config=tc,
        prefix=prefix,
        embed_name=embed_name,
        formats=formats,
        name=lambda i, proj: (
            prefix + f"layers.{i}.{proj}" + ("" if proj == "layer_scalar" else ".weight")
        ),
        get=tensors.__getitem__,
        part=tensors.__getitem__,
    )
    device = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=1, y=1))
    with monkeypatch.context() as stubs:
        ttnn = MagicMock()
        ttnn.zeros.side_effect = lambda shape, **kw: SimpleNamespace(shape=shape)
        stubs.setitem(sys.modules, "ttnn", ttnn)
        stubs.setattr(ops, "matrix", lambda dev, w, fmt: (w, fmt))
        model = load(export, device, max_seq=32, head=False)
    return model, tensors


def test_unified_loads_without_per_layer_inputs(unified_model):
    model, tensors = unified_model
    assert FAMILIES["gemma4_unified"] == "gemma4"
    assert model.cfg.ple_dim == 0
    tc = dict(GEMMA_12B)
    del tc["hidden_size_per_layer_input"]
    assert Config(tc).ple_dim == 0
    assert model.per_layer_input(0, [0]) is None
    assert model.layers[0].kv.k.shape == [1, 8, 32, 256]
    assert model.layers[1].kv.k.shape == [1, 1, 32, 512]
    for i, names in enumerate(("qkv", "qkk")):
        p = f"{model.export.prefix}layers.{i}.self_attn."
        w, fmt = model.layers[i].wq
        assert fmt == model.export.formats[i, "self_attn.q_proj"]
        assert torch.equal(w, torch.cat([tensors[f"{p}{n}_proj.weight"] for n in names]))


@pytest.mark.device
def test_unified_attention_weights_pack_exact(unified_model, device):
    model, _ = unified_model
    for layer in model.layers.values():
        w, fmt = layer.wq
        assert weights.check(w, fmt, device)


@pytest.mark.device
@pytest.mark.export
def test_shared_layer(export_dir, device):
    pytest.importorskip("transformers")
    from tensix_runner import pcc
    from tensix_runner.export import Export

    ex = Export(export_dir)
    if not ex.model_type.startswith("gemma4"):
        pytest.skip(f"{ex.model_type} is not a Gemma 4 export")
    c = Config(ex.text_config)
    i = c.first_shared
    if i == c.layers:
        pytest.skip("the export has no KV-sharing layers")
    model = load(ex, device, max_seq=256, layers=[i], head=False)
    res = pcc.check_layers(model, pcc.prompt_tokens(ex, 33), 32, [i], log=lambda s: None)
    assert {k[0] for k in res} == {c.source(i), i}
    assert all(r >= 0.99 for r, _ in res.values()), res
