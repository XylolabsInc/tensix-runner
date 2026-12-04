# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Granite's config, selected loads, and device operations through the shared dense decoder."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from tensix_runner import ops, weights
from tensix_runner.bfp import bfp
from tensix_runner.device import DeviceInfo
from tensix_runner.export import Export
from tensix_runner.kv import PagedKV
from tensix_runner.models import FAMILIES, granite, load
from tensix_runner.models.gemma4 import Gemma4
from tensix_runner.models.granite import Granite, GraniteConfig, _payload_bytes
from tensix_runner.models.qwen3 import Qwen3Layer
from tensix_runner.models.qwen35 import Qwen35

CONFIG = {
    "model_type": "granite",
    "architectures": ["GraniteForCausalLM"],
    "hidden_size": 4096,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "num_hidden_layers": 40,
    "intermediate_size": 12800,
    "rms_norm_eps": 1e-5,
    "hidden_act": "silu",
    "attention_bias": False,
    "mlp_bias": False,
    "rope_scaling": None,
    "rope_theta": 10000,
    "max_position_embeddings": 4096,
    "vocab_size": 49152,
    "use_cache": True,
}
SCALED = {
    "embedding_multiplier": 12.0,
    "residual_multiplier": 0.22,
    "attention_multiplier": 0.0078125,
    "logits_scaling": 16.0,
}
SMALL = {
    **CONFIG,
    "hidden_size": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "num_hidden_layers": 2,
    "intermediate_size": 96,
    "vocab_size": 64,
}
PROJECTIONS = {
    "self_attn.q_proj": (64, 64),
    "self_attn.k_proj": (32, 64),
    "self_attn.v_proj": (32, 64),
    "self_attn.o_proj": (64, 64),
    "mlp.gate_proj": (96, 64),
    "mlp.up_proj": (96, 64),
    "mlp.down_proj": (64, 96),
}


@pytest.fixture(
    params=[
        pytest.param((49152, 10000, 4096, 0.1, 40, 12800, True), id="3.0-8b-base"),
        pytest.param((49155, 10000, 4096, 0.1, 40, 12800, True), id="3.0-8b-instruct"),
        pytest.param((49152, 10000000, 131072, 0, 40, 12800, True), id="3.3-8b-base"),
        pytest.param((49159, 10000000, 131072, 0, 40, 12800, True), id="3.3-8b-instruct"),
        pytest.param((100352, 10000000, 131072, 0, 40, 12800, False), id="4.2-8b"),
        pytest.param((100352, 50000000, 131072, 0, 64, 32768, False), id="4.2-30b"),
    ],
)
def text_config(request):
    vocab, theta, context, dropout, layers, intermediate, tied = request.param
    tc = {
        **CONFIG,
        "vocab_size": vocab,
        "rope_theta": theta,
        "max_position_embeddings": context,
        "attention_dropout": dropout,
        "num_hidden_layers": layers,
        "intermediate_size": intermediate,
        "tie_word_embeddings": tied,
        **(SCALED if tied else dict.fromkeys(SCALED, 1.0)),
        "attention_multiplier": 0.0078125,
    }
    if not tied:
        tc["rope_parameters"] = {"rope_type": "default", "rope_theta": theta}
    return tc


def test_config_shapes_and_scalars(text_config):
    c = GraniteConfig(text_config)
    assert (c.dim, c.heads, c.kv_heads, c.head_dim) == (4096, 32, 8, 128)
    assert (c.layers, c.intermediate, c.vocab) == (
        text_config["num_hidden_layers"],
        text_config["intermediate_size"],
        text_config["vocab_size"],
    )
    assert c.eps == 1e-5
    assert c.theta == text_config["rope_theta"]
    assert not c.qk_norm
    assert {name: getattr(c, name) for name in SCALED} == {
        name: text_config[name] for name in SCALED
    }


def test_default_rope_matches_transformers(text_config):
    hf = pytest.importorskip("transformers.models.granite.modeling_granite")
    c = GraniteConfig(text_config)
    want = hf.GraniteRotaryEmbedding(hf.GraniteConfig(**text_config)).inv_freq
    torch.testing.assert_close(c.inv_freq(), want, atol=0, rtol=1e-6)


def test_scalar_defaults_and_rope_theta_precedence():
    c = GraniteConfig({**CONFIG, "rope_parameters": {"rope_theta": 50000000}})
    assert c.theta == 50000000
    assert all(getattr(c, name) == 1.0 for name in SCALED)


@pytest.mark.parametrize(
    "fields, error",
    [
        ({"sliding_window": 4096}, "sliding_window"),
        ({"attention_bias": True}, "attention_bias"),
        ({"mlp_bias": True}, "mlp_bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"rope_scaling": {"type": "linear"}}, "full-head default RoPE"),
        ({"rope_parameters": {"rope_type": "llama3"}}, "full-head default RoPE"),
        ({"rope_parameters": {"partial_rotary_factor": 0.5}}, "full-head default RoPE"),
        ({"partial_rotary_factor": 0.5}, "full-head default RoPE"),
        ({"model_type": "granitemoe"}, "dense decoder"),
        ({"architectures": ["GraniteMoeHybridForCausalLM"]}, "dense decoder"),
        ({"num_local_experts": 8}, "dense decoder"),
        ({"layer_types": ["full_attention", "mamba"]}, "dense decoder"),
        ({"head_dim": 33}, "tile-aligned QKV"),
        ({"embedding_multiplier": float("inf")}, "embedding_multiplier"),
        ({"residual_multiplier": float("-inf")}, "residual_multiplier"),
        ({"attention_multiplier": float("nan")}, "attention_multiplier"),
        ({"logits_scaling": float("inf")}, "logits_scaling"),
        ({"logits_scaling": 0}, "logits_scaling"),
        ({"logits_scaling": -1}, "logits_scaling"),
    ],
)
def test_unsupported_config(fields, error):
    with pytest.raises(NotImplementedError, match=error):
        GraniteConfig({**CONFIG, **fields})


def stub_export(*, declared=None, tied=True, vocab=64):
    """An in-memory export with both head tensors and two layers on their declared grids."""
    ex = Export.__new__(Export)
    ex.root = "granite stub"
    ex.config = {**SMALL, **SCALED, "tie_word_embeddings": tied, "vocab_size": vocab}
    ex.manifest = {
        "lm_head": "bf16",
        "layers": {
            str(i): dict.fromkeys(PROJECTIONS, fmt) for i, fmt in enumerate(("bfp4", "bfp8"))
        },
    }
    if declared is not None:
        ex.manifest["lm_head_tensor"] = declared
    g = torch.Generator().manual_seed(0)
    tensors = {
        "model.embed_tokens.weight": torch.randn(vocab, 64, generator=g).to(torch.bfloat16),
        "model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(vocab, 64, generator=g).to(torch.bfloat16),
    }
    for i, bits in enumerate((3, 7)):
        prefix = f"model.layers.{i}."
        for name, shape in PROJECTIONS.items():
            w = torch.randn(shape, generator=g)
            tensors[prefix + name + ".weight"] = bfp(w.T.contiguous(), bits).T.to(torch.bfloat16)
        for name in ("input_layernorm", "post_attention_layernorm"):
            tensors[prefix + name + ".weight"] = torch.ones(64, dtype=torch.bfloat16)
    ex.weight_map = dict.fromkeys(tensors, "stub.safetensors")
    ex.formats = ex._formats()
    ex.prefix = ex._prefix()
    ex.get = Mock(side_effect=tensors.__getitem__)
    return ex, tensors


@pytest.fixture
def fake_ttnn(monkeypatch):
    ttnn = MagicMock()
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(
        granite, "device_info", lambda _: DeviceInfo("blackhole", (1, 1), 8, 0, True)
    )
    monkeypatch.setattr(ops, "compute_config", Mock())
    monkeypatch.setattr(ops, "sdpa_config", Mock())
    ttnn.get_memory_view.return_value = SimpleNamespace(
        num_banks=8, total_bytes_free_per_bank=2**30
    )
    return ttnn


@pytest.mark.parametrize(
    "declared, tied, expected",
    [
        ("model.embed_tokens.weight", True, "model.embed_tokens.weight"),
        (None, True, "lm_head.weight"),  # Granite 3.0 Instruct BFP4
        (None, False, "lm_head.weight"),  # Granite 4.2 8B BFP4
        ("lm_head.weight", False, "lm_head.weight"),
    ],
)
def test_dispatch_and_head_resolution(declared, tied, expected, fake_ttnn, monkeypatch):
    ex, tensors = stub_export(declared=declared, tied=tied)
    monkeypatch.setattr(ops, "matrix", lambda device, w, fmt, kernel=True: (w, fmt))
    device = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=1, y=1))
    model = load(ex, device, max_seq=32, layers=[0])

    assert FAMILIES[ex.model_type] == "granite"
    assert isinstance(model, Granite)
    assert set(model.layers) == {0}
    assert model.head[0] is tensors[expected]
    assert model.head[1] == "bf16"
    assert not any("q_norm" in c.args[0] or "k_norm" in c.args[0] for c in ex.get.call_args_list)
    w, fmt = model.layers[0].wqkv
    assert fmt == "bfp4"
    assert torch.equal(
        w, torch.cat([tensors[ex.name(0, f"self_attn.{qkv}_proj")] for qkv in "qkv"])
    )


def test_layer_only_load_skips_embedding_norm_and_head(fake_ttnn):
    ex, _ = stub_export()
    device = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=1, y=1))
    model = load(ex, device, max_seq=32, layers=[1], head=False)
    assert set(model.layers) == {1}
    assert model.head is None
    assert {c.args[0] for c in ex.get.call_args_list} == {
        *(ex.name(1, proj) for proj in PROJECTIONS),
        "model.layers.1.input_layernorm.weight",
        "model.layers.1.post_attention_layernorm.weight",
    }


@pytest.mark.parametrize(
    "vocab, layers, intermediate, fmt, full_weight, selected_weight",
    [
        (49155, 40, 12800, "bfp4", 5_288_919_040, 224_165_888),
        (49159, 40, 12800, "bfp8", 9_273_540_608, 423_395_328),
        (100352, 64, 32768, "bfp4", 17_650_688_000, 500_203_520),
    ],
)
def test_dram_payload(vocab, layers, intermediate, fmt, full_weight, selected_weight):
    c = GraniteConfig(
        {
            **CONFIG,
            "vocab_size": vocab,
            "num_hidden_layers": layers,
            "intermediate_size": intermediate,
        }
    )
    ex = SimpleNamespace(
        formats=dict.fromkeys(((i, name) for i in range(layers) for name in PROJECTIONS), fmt),
        head_format="bf16",
    )
    assert _payload_bytes(c, ex, range(layers), 4096, True) == (full_weight, layers * 16_777_216)
    assert _payload_bytes(c, ex, (0, layers - 1), 256, False) == (selected_weight, 2_097_152)


def test_full_30b_wormhole_capacity_error_before_loading(fake_ttnn, monkeypatch):
    ex = SimpleNamespace(
        text_config={
            **CONFIG,
            "num_hidden_layers": 64,
            "intermediate_size": 32768,
            "vocab_size": 100352,
        },
        formats=dict.fromkeys(((i, name) for i in range(64) for name in PROJECTIONS), "bfp4"),
        head_format="bf16",
        get=Mock(),
    )
    device = object()
    monkeypatch.setattr(
        granite, "device_info", lambda _: DeviceInfo("wormhole_b0", (1, 1), 6, 0, True)
    )
    fake_ttnn.get_memory_view.return_value = SimpleNamespace(
        num_banks=6, total_bytes_free_per_bank=2**31
    )
    with pytest.raises(ValueError, match="DRAM .*wormhole_b0"):
        Granite(ex, device, max_seq=32)
    fake_ttnn.get_memory_view.assert_called_once_with(device, fake_ttnn.BufferType.DRAM)
    fake_ttnn.as_tensor.assert_not_called()
    ex.get.assert_not_called()


def test_mixed_qkv_refused_before_loading_any_layer():
    ex, _ = stub_export()
    ex.formats[1, "self_attn.k_proj"] = "bfp4"
    with pytest.raises(NotImplementedError, match="layer 1 has mixed QKV formats"):
        load(ex, None, max_seq=32)
    ex.get.assert_not_called()


def test_kernels_refused_before_loading(monkeypatch):
    monkeypatch.setattr(granite.kernels, "enabled", lambda: True)
    with pytest.raises(NotImplementedError, match="kernels"):
        Granite(None, None)


@pytest.mark.parametrize("rows", [None, 1])
@pytest.mark.parametrize("multiplier", [1.0, 12.0])
def test_embedding_scales_once(fake_ttnn, rows, multiplier):
    model = Granite.__new__(Granite)
    model.cfg = GraniteConfig({**SMALL, "embedding_multiplier": multiplier})
    model.embedding = object()
    ids = object()
    gathered, scaled = (SimpleNamespace(shape=(1, 32, 64)) for _ in range(2))
    fake_ttnn.embedding.return_value = gathered
    fake_ttnn.multiply.return_value = scaled
    assert model.embed(ids, rows) is fake_ttnn.reshape.return_value
    fake_ttnn.embedding.assert_called_once_with(ids, model.embedding, layout=fake_ttnn.TILE_LAYOUT)
    if multiplier == 1.0:
        fake_ttnn.multiply.assert_not_called()
    else:
        fake_ttnn.multiply.assert_called_once_with(gathered, multiplier)
        fake_ttnn.deallocate.assert_called_once_with(gathered)
    tensor = gathered if multiplier == 1.0 else scaled
    shape = (1, 1, 32, 64)
    args = (shape,) if rows is None else ((1, 1, rows, 64), shape)
    fake_ttnn.reshape.assert_called_once_with(tensor, *args)


def test_gemma4_embedding_keeps_its_scale(fake_ttnn):
    model = Gemma4.__new__(Gemma4)
    model.cfg = SimpleNamespace(dim=64)
    model.embedding = object()
    model.per_layer_inputs = Mock()
    fake_ttnn.embedding.return_value = SimpleNamespace(shape=(1, 32, 64))
    ids = object()
    assert model.embed(ids, rows=1) is fake_ttnn.multiply.return_value
    fake_ttnn.multiply.assert_called_once_with(fake_ttnn.reshape.return_value, 8.0)
    model.per_layer_inputs.assert_called_once_with(ids, fake_ttnn.multiply.return_value, 1)


def test_qwen35_borrowed_embedding_and_head(fake_ttnn, monkeypatch):
    model = Qwen35.__new__(Qwen35)
    model.cfg = SimpleNamespace(dim=64)
    model.embedding, model.head = object(), object()
    model.export = SimpleNamespace(head_format="bf16")
    fake_ttnn.embedding.return_value = SimpleNamespace(shape=(1, 32, 64))
    raw = object()
    monkeypatch.setattr(ops, "linear", Mock(return_value=raw))
    h = model.embed(object(), rows=1)
    assert h is fake_ttnn.reshape.return_value
    fake_ttnn.multiply.assert_not_called()
    assert model._head_top1(h) is fake_ttnn.argmax.return_value
    fake_ttnn.to_layout.assert_called_once_with(raw, fake_ttnn.ROW_MAJOR_LAYOUT)
    fake_ttnn.argmax.assert_called_once_with(fake_ttnn.to_layout.return_value, dim=3)


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("residual", [0.22, 1.0])
def test_attention_and_residual_scales(fake_ttnn, monkeypatch, decode, residual):
    c = GraniteConfig({**SMALL, **SCALED, "residual_multiplier": residual})
    layer = Qwen3Layer.__new__(Qwen3Layer)
    layer.model = SimpleNamespace(cfg=c, device=object())
    layer.attn_norm, layer.mlp_norm = object(), object()
    layer.wo, layer.wqkv = object(), object()
    layer.o_fmt = layer.qkv_fmt = "bfp4"

    n = 1 if decode else 32
    x = torch.ones(1, 1, n, 64)
    qkv = torch.zeros(1, 1, 32, 128)
    attention = torch.full((1, 1, 32, 64), 2.0)
    mlp = torch.full_like(attention, 3.0)
    layer.mlp = Mock(return_value=mlp)
    monkeypatch.setattr(ops, "linear", Mock(side_effect=[qkv, attention]))
    monkeypatch.setattr(ops, "rms_norm", Mock(side_effect=lambda t, *_: t.clone()))
    layer.kv = PagedKV.__new__(PagedKV)
    layer.kv.k, layer.kv.v, layer.kv._sdpa = object(), object(), object()
    layer.kv.fill, layer.kv.update, layer.kv.table = Mock(), Mock(), Mock()

    heads = (object(), object(), object())
    fake_ttnn.experimental.nlp_create_qkv_heads.return_value = heads
    fake_ttnn.experimental.nlp_create_qkv_heads_decode.return_value = heads
    fake_ttnn.experimental.rotary_embedding_hf.side_effect = lambda t, *args, **kw: t
    fake_ttnn.experimental.nlp_concat_heads_decode.return_value = attention
    fake_ttnn.reshape.side_effect = lambda t, shape, *_: t[..., : shape[-2], :].reshape(shape)
    fake_ttnn.multiply.side_effect = torch.mul
    fake_ttnn.add.side_effect = torch.add

    if decode:
        out = layer.decode(x, None, None, object(), {"heads": None, "sdpa_out": None, "users": 1})
        sdpa = fake_ttnn.transformer.paged_scaled_dot_product_attention_decode
    else:
        out = layer.prefill(x, None, None)
        sdpa = fake_ttnn.transformer.scaled_dot_product_attention
        assert sdpa.call_args.kwargs["is_causal"] is True
    sdpa.assert_called_once()
    assert sdpa.call_args.kwargs["scale"] == 0.0078125
    if residual == 1.0:
        fake_ttnn.multiply.assert_not_called()
    else:
        a, m = fake_ttnn.multiply.call_args_list
        assert a.args[0] is attention and a.args[1] == residual
        assert m.args[0] is mlp and m.args[1] == residual
    assert all(
        a.shape == b.shape == x.shape for a, b in (c.args for c in fake_ttnn.add.call_args_list)
    )
    torch.testing.assert_close(out, torch.full_like(x, 1.0 + 2.0 * residual + 3.0 * residual))


@pytest.mark.parametrize("vocab", [64, 49155, 49159])
def test_head_scaling_and_argmax_layout(fake_ttnn, monkeypatch, vocab):
    model = Granite.__new__(Granite)
    model.cfg = GraniteConfig({**SMALL, **SCALED, "vocab_size": vocab})
    model.head = object()
    model.export = SimpleNamespace(head_format="bf16")
    raw, h = object(), object()
    monkeypatch.setattr(ops, "linear", Mock(return_value=raw))
    assert model._head_top1(h) is fake_ttnn.argmax.return_value
    fake_ttnn.multiply.assert_not_called()
    if vocab % 32:
        fake_ttnn.to_layout.assert_not_called()
        fake_ttnn.argmax.assert_called_once_with(raw, dim=3)
    else:
        fake_ttnn.to_layout.assert_called_once_with(raw, fake_ttnn.ROW_MAJOR_LAYOUT)
        fake_ttnn.argmax.assert_called_once_with(fake_ttnn.to_layout.return_value, dim=3)
    assert model._head_logits(h, scaled=True) is fake_ttnn.multiply.return_value
    fake_ttnn.multiply.assert_called_once_with(raw, 1.0 / 16.0)


@pytest.mark.device
def test_packed_weights_and_scaled_embedding(device):
    import ttnn

    ex, tensors = stub_export()
    model = load(ex, device, max_seq=32)
    for i, layer in model.layers.items():
        w = torch.cat([tensors[ex.name(i, f"self_attn.{qkv}_proj")] for qkv in "qkv"])
        assert torch.equal(weights.unpack(layer.wqkv), w.T.float())
    assert torch.equal(weights.unpack(model.head), tensors["lm_head.weight"].T.float())
    assert torch.equal(ttnn.to_torch(model.embedding), tensors[ex.embed_name])

    tokens = [3, 5, 7]
    prompt = model.embed(model.ids(tokens))
    decode = model.embed(model.ids(tokens[:1]), rows=1)
    want = (tensors[ex.embed_name][tokens].float() * 12.0).to(torch.bfloat16)
    assert tuple(prompt.shape) == (1, 1, 32, 64)
    assert tuple(decode.shape) == (1, 1, 1, 64)
    assert torch.equal(ttnn.to_torch(prompt)[0, 0, : len(tokens)], want)
    assert torch.equal(ttnn.to_torch(decode)[0, 0], want[:1])


@pytest.mark.device
@pytest.mark.parametrize("vocab", [49155, 49159])
def test_odd_vocab_argmax_excludes_tile_padding(device, vocab):
    import ttnn

    model = Granite.__new__(Granite)
    model.cfg = GraniteConfig({**SMALL, "vocab_size": vocab})
    model.export = SimpleNamespace(head_format="bf16")
    w = torch.full((vocab, 64), -2.0, dtype=torch.bfloat16)
    w[-1, :] = -1.0
    model.head = ops.matrix(device, w, "bf16", kernel=False)
    h = ttnn.from_torch(
        torch.ones(1, 1, 1, 64, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device
    )
    logits = model._head_logits(h)
    assert tuple(logits.shape) == (1, 1, 1, vocab)
    assert logits.padded_shape[-1] == 49184
    ttnn.deallocate(logits)
    top = model._head_top1(h)
    assert ttnn.to_torch(top).item() == vocab - 1
