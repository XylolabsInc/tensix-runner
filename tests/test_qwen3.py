# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Dense family loading, config refusals, rotary positions and device checks against transformers."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensix_runner import cli, kernels, ops
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, load
from tensix_runner.models.ministral3 import Ministral3, Ministral3Config, _ministral3_payload
from tensix_runner.models.qwen3 import Config, Qwen3
from tensix_runner.rope import HfRope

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
MINISTRAL3 = {
    "model_type": "ministral3",
    "hidden_size": 5120,
    "intermediate_size": 16384,
    "num_hidden_layers": 40,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-5,
    "sliding_window": None,
    "vocab_size": 131072,
    "tie_word_embeddings": False,
    "max_position_embeddings": 262144,
    "rope_parameters": {
        "rope_type": "yarn",
        "type": "yarn",
        "rope_theta": 1e9,
        "factor": 16.0,
        "original_max_position_embeddings": 16384,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "llama_4_scaling_beta": 0.1,
    },
}
ATTENTION = tuple(f"self_attn.{n}_proj" for n in "qkvo")
MLP = tuple(f"mlp.{n}_proj" for n in ("gate", "up", "down"))


def _ministral3_stub(root, variant):
    """Write either manifest and the indexed names without materializing the shards."""
    root = root / variant
    root.mkdir()
    (root / "config.json").write_text(json.dumps(MINISTRAL3))
    projs = {
        proj: {
            "format": "bfp8" if proj in ATTENTION else variant.removeprefix("text-"),
            "online": False,
        }
        for proj in ATTENTION + MLP
    }
    layers = {str(i): projs for i in range(40)}
    manifest = {"layers": layers, "lm_head": "bf16"}
    if variant == "text-bfp8":
        manifest["lm_head_tensor"] = "lm_head.weight"
    index = {
        f"model.layers.{i}.{name}.weight": f"layers-{i:02d}.safetensors"
        for i in range(40)
        for name in (*projs, "input_layernorm", "post_attention_layernorm")
    }
    index.update(
        {
            "model.embed_tokens.weight": "rest.safetensors",
            "model.norm.weight": "head.safetensors",
            "lm_head.weight": "head.safetensors",
        }
    )
    (root / "quant4.json").write_text(json.dumps(manifest))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    return Export(root)


@pytest.fixture
def ministral3_export(tmp_path):
    return _ministral3_stub(tmp_path, "text-bfp4")


@pytest.fixture
def ministral3_device_stub(monkeypatch):
    """Record packing calls with a device stub and a mutable free DRAM count."""
    ttnn = MagicMock()
    view = SimpleNamespace(num_banks=8, total_bytes_free_per_bank=2 << 30)
    ttnn.device.get_memory_view.return_value = view
    ttnn.get_memory_view.return_value = SimpleNamespace(
        total_bytes_per_bank=1400000, block_table=[]
    )
    ttnn.get_allocator_base_address.return_value = 0
    ttnn.get_dram_alignment.return_value = 64
    ttnn.device.get_max_worker_l1_unreserved_size.return_value = 1499136
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(ops, "matrix", lambda dev, w, fmt, kernel=True: (w.T, fmt))
    device = SimpleNamespace(
        arch=lambda: ttnn.device.Arch.BLACKHOLE,
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
    )
    return device, view, ttnn


@pytest.mark.parametrize(
    "variant, weights_bytes", [("text-bfp4", 10_575_718_400), ("text-bfp8", 15_608_883_200)]
)
def test_ministral3_loads_indexed_text(tmp_path, variant, weights_bytes, ministral3_device_stub):
    ex = _ministral3_stub(tmp_path, variant)
    device, _, ttnn = ministral3_device_stub
    assert FAMILIES[ex.model_type] == "llama"
    assert len(ex.weight_map) == 363 and len(set(ex.weight_map.values())) == 42
    assert ex.prefix == "model." and not ex.tied and ex.head_name == "lm_head.weight"
    cfg = Ministral3Config(ex.text_config)
    assert not cfg.qk_norm and cfg.head_dim == 128
    assert _ministral3_payload(ex, cfg, range(40), True, 2048) == (
        weights_bytes + 320 * 2**20 + 3 * 2**20
    )

    shapes = [(4096, 5120), (1024, 5120), (1024, 5120), (5120, 4096)]
    shapes += [(16384, 5120), (16384, 5120), (5120, 16384)]
    tensors = {
        ex.name(0, proj): torch.tensor(i, dtype=torch.bfloat16).expand(shape)
        for i, (proj, shape) in enumerate(zip(ATTENTION + MLP, shapes), 1)
    }
    for name in (
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.norm.weight",
    ):
        tensors[name] = torch.ones(5120, dtype=torch.bfloat16)
    tensors[ex.embed_name] = torch.zeros((), dtype=torch.bfloat16).expand(131072, 5120)
    tensors[ex.head_name] = torch.ones((), dtype=torch.bfloat16).expand(131072, 5120)
    requested = []

    def get(name):
        assert name in ex.weight_map
        requested.append(name)
        return tensors[name]

    ex.get = get
    model = load(ex, device, max_seq=32, layers=[0])
    assert isinstance(model, Ministral3)
    layer = model.layers[0]
    assert sorted(requested) == sorted(tensors)
    assert set(model.layers) == {0}
    qkv, fmt = layer.wqkv
    assert qkv.shape == (5120, 6144) and fmt == "bfp8"
    assert [part[0].unique().tolist() for part in qkv.split((4096, 1024, 1024), dim=1)] == [
        [1.0],
        [2.0],
        [3.0],
    ]
    assert layer.wo[0].shape == (4096, 5120) and layer.wo[1] == "bfp8"
    assert layer.mlp.fmts == [variant.removeprefix("text-")] * 3
    assert model.head[0].shape == (5120, 131072) and model.head[1] == "bf16"
    embed = next(
        call for call in ttnn.as_tensor.call_args_list if call.args[0] is tensors[ex.embed_name]
    )
    assert embed.kwargs["layout"] == ttnn.ROW_MAJOR_LAYOUT


@pytest.mark.parametrize(
    "key, value",
    [
        ("sliding_window", 4096),
        ("layer_types", ["full_attention"] * 40),
        ("attention_schedule", [None] * 40),
        ("attention_bias", True),
        ("mlp_bias", True),
        ("hidden_act", "gelu"),
        ("tie_word_embeddings", True),
    ],
)
def test_ministral3_refuses_decoder_options(ministral3_export, key, value):
    ministral3_export.config[key] = value
    match = "untied" if key == "tie_word_embeddings" else key
    with pytest.raises(NotImplementedError, match=match):
        load(ministral3_export, None, max_seq=32, layers=[0])


@pytest.mark.parametrize(
    "key, value, match",
    [
        ("rope_type", "default", "rope_type"),
        ("type", "default", "type alias"),
        ("partial_rotary_factor", 0.5, "partial_rotary_factor"),
        ("truncate", False, "truncation"),
        ("attention_factor", 1.0, "attention_factor"),
    ],
)
def test_ministral3_refuses_rope_options(ministral3_export, key, value, match):
    ministral3_export.config["rope_parameters"][key] = value
    with pytest.raises(NotImplementedError, match=match):
        load(ministral3_export, None, max_seq=32, layers=[0])


@pytest.mark.parametrize("nested", [False, True])
def test_ministral3_refuses_multimodal_wrapper(ministral3_export, nested):
    tc = ministral3_export.text_config
    ministral3_export.config = {"model_type": "mistral3"}
    if nested:
        ministral3_export.config["text_config"] = tc
    with pytest.raises(NotImplementedError, match="mistral3 wrapper"):
        load(ministral3_export, None)


def test_ministral3_refuses_pcc_window(ministral3_export, ministral3_device_stub):
    with pytest.raises(NotImplementedError, match="--window"):
        cli.main(["pcc", str(ministral3_export.root), "--layers", "0", "--window", "32"])


def test_ministral3_refuses_kernels(ministral3_export, monkeypatch):
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    with pytest.raises(NotImplementedError, match="--kernels"):
        load(ministral3_export, None, max_seq=32, layers=[0])


def test_ministral3_refuses_indexed_projection_bias(ministral3_export):
    ministral3_export.weight_map["model.layers.0.self_attn.q_proj.bias"] = "layers-00.safetensors"
    with pytest.raises(NotImplementedError, match="projection biases"):
        load(ministral3_export, None, max_seq=32, layers=[0])


@pytest.mark.parametrize("key, value", [("format", "unknown"), ("online", True)])
def test_ministral3_invalid_manifest(ministral3_export, key, value):
    ex = ministral3_export
    ex.manifest["layers"]["0"][ATTENTION[0]][key] = value
    (ex.root / "quant4.json").write_text(json.dumps(ex.manifest))
    with pytest.raises(ExportError, match=ATTENTION[0]):
        Export(ex.root)


@pytest.mark.parametrize("max_seq", [0, -32, 31, 262176])
def test_ministral3_cache_length(ministral3_export, max_seq, ministral3_device_stub):
    device, _, ttnn = ministral3_device_stub
    with pytest.raises(ValueError, match="max_seq"):
        load(ministral3_export, device, max_seq=max_seq)
    ttnn.device.get_memory_view.assert_not_called()


def test_ministral3_wide_rows_require_blackhole(ministral3_export, ministral3_device_stub):
    device, _, ttnn = ministral3_device_stub
    device.arch = lambda: ttnn.device.Arch.WORMHOLE_B0
    with pytest.raises(NotImplementedError, match="hidden size 5120 requires Blackhole"):
        load(ministral3_export, device, max_seq=32, layers=[0], head=False)
    ttnn.device.get_memory_view.assert_not_called()
    ttnn.as_tensor.assert_not_called()


def test_ministral3_preflights_free_dram(ministral3_export, ministral3_device_stub, monkeypatch):
    device, view, ttnn = ministral3_device_stub
    view.total_bytes_free_per_bank = 0
    monkeypatch.setattr(ministral3_export, "get", MagicMock())
    with pytest.raises(MemoryError, match="text-bfp4 max_seq=262144.*device DRAM"):
        load(ministral3_export, device, max_seq=262144)
    ministral3_export.get.assert_not_called()
    ttnn.device.get_memory_view.assert_called_once_with(device, ttnn.BufferType.DRAM)


def test_ministral3_allocation_failure_names_variant_and_cache(
    ministral3_export, ministral3_device_stub, monkeypatch
):
    device, _, _ = ministral3_device_stub
    monkeypatch.setattr(Qwen3, "_load", MagicMock(side_effect=RuntimeError("Out of Memory")))
    with pytest.raises(MemoryError, match="text-bfp4 max_seq=2048.*Out of Memory"):
        load(ministral3_export, device, max_seq=2048, layers=[0], head=False)


@pytest.mark.parametrize("mscale_all_dim", [1.0, 0.5])
def test_ministral3_host_tables_match_transformers(
    ministral3_export, ministral3_device_stub, mscale_all_dim
):
    """Compare the host frequencies and uploaded BF16 tables with transformers."""
    hf = pytest.importorskip("transformers.models.ministral3.modeling_ministral3")
    ex = ministral3_export
    params = ex.config["rope_parameters"]
    params["mscale_all_dim"] = mscale_all_dim
    cfg = hf.Ministral3Config(**{**ex.config, "rope_parameters": params.copy()})
    reference = hf.Ministral3RotaryEmbedding(cfg)

    device, _, ttnn = ministral3_device_stub
    ttnn.as_tensor.side_effect = lambda tensor, **kw: tensor
    model = load(ex, device, max_seq=32800, layers=[], head=False)
    assert isinstance(model.rope, HfRope)
    got = model.cfg.inv_freq()
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, reference.inv_freq, atol=0, rtol=0)

    positions = torch.tensor([[0, 16383, 16384, 32767, 32768]])
    cos, sin = reference(torch.empty(0, dtype=torch.bfloat16), positions)
    scale = hf.get_llama_4_attn_scale(
        positions, params["llama_4_scaling_beta"], params["original_max_position_embeddings"]
    ).to(torch.bfloat16)
    scale = scale.reshape(1, -1, 1).expand_as(cos)
    tables = (
        (model.rope.cos_tile, model.rope.cos_rows, cos),
        (model.rope.sin_tile, model.rope.sin_rows, sin),
        (model._query_scale_tile, model._query_scale_rows, scale),
    )
    for (tile, rows, want), atol in zip(tables, (0.01, 0.01, 0)):
        assert torch.equal(tile[0, 0], rows)
        torch.testing.assert_close(rows[positions], want, atol=atol, rtol=0)


@pytest.mark.device
def test_ministral3_fused_weights_head_and_query_scale(device, ministral3_export, monkeypatch):
    """Check the fused matrices, wide argmax, and query-only scaling in a small text model."""
    import ttnn

    ex = ministral3_export
    ex.config.update(
        hidden_size=32, intermediate_size=32, num_attention_heads=4, num_key_value_heads=1
    )
    ex.config["rope_parameters"]["original_max_position_embeddings"] = 32
    tensors = {}
    for i, proj in enumerate(ATTENTION[:3]):
        w = torch.zeros((512 if i == 0 else 128, 32), dtype=torch.bfloat16)
        w[::128, i] = 1
        tensors[ex.name(0, proj)] = w
    tensors[ex.name(0, ATTENTION[3])] = torch.zeros((32, 512), dtype=torch.bfloat16)
    for proj in MLP:
        tensors[ex.name(0, proj)] = torch.zeros((32, 32), dtype=torch.bfloat16)
    for name in (
        "model.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
    ):
        tensors[name] = torch.ones(32, dtype=torch.bfloat16)
    tensors[ex.embed_name] = torch.zeros((131072, 32), dtype=torch.bfloat16)
    tensors[ex.embed_name][1, 0] = -1
    tensors[ex.embed_name][70002, 0] = 1
    tensors[ex.head_name] = torch.zeros_like(tensors[ex.embed_name])
    tensors[ex.head_name][70001, 0] = 1
    monkeypatch.setattr(ex, "get", tensors.__getitem__)
    model = load(ex, device, max_seq=96, layers=[0])
    layer = model.layers[0]

    for proj, packed in zip(ATTENTION[:3], ttnn.to_torch(layer.wqkv).split((512, 128, 128), dim=1)):
        assert torch.equal(packed, tensors[ex.name(0, proj)].T)
    assert model.embedding.dtype == model.head.dtype == ttnn.bfloat16
    assert model.embedding.layout == ttnn.ROW_MAJOR_LAYOUT and model.head.layout == ttnn.TILE_LAYOUT
    assert torch.equal(ttnn.to_torch(model.embedding), tensors[ex.embed_name])
    assert torch.equal(ttnn.to_torch(model.head), tensors[ex.head_name].T)
    assert model.prefill([1, 70002]) == 70001

    queries = []

    def record(attend):
        def call(q, *args, **kwargs):
            queries.append(ttnn.to_torch(q))
            return attend(q, *args, **kwargs)

        return call

    monkeypatch.setattr(layer, "_rest", lambda x, attended: attended)
    monkeypatch.setattr(layer.kv, "attend", record(layer.kv.attend))
    monkeypatch.setattr(
        ttnn.transformer,
        "scaled_dot_product_attention",
        record(ttnn.transformer.scaled_dot_product_attention),
    )

    def compare(step, rotary):
        cos, sin, scale = rotary
        plain = ttnn.to_torch(step(cos, sin))
        cache = [ttnn.to_torch(t) for t in (layer.kv.k, layer.kv.v)]
        scaled = ttnn.to_torch(step(cos, sin, scale))
        assert not torch.equal(plain, scaled)
        before, after = queries[-2:]
        assert not torch.equal(before, after)
        torch.testing.assert_close(after, before * ttnn.to_torch(scale), atol=0.02, rtol=0)
        for want, got in zip(cache, (layer.kv.k, layer.kv.v)):
            assert torch.equal(ttnn.to_torch(got), want)

    def put(x):
        return ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)

    x = torch.zeros((1, 1, 64, 32), dtype=torch.bfloat16)
    x[..., 0] = 1
    x[..., 1] = torch.arange(64) % 2 * 2 - 1  # Different dot products across keys.
    x[..., 2] = -x[..., 1]
    compare(lambda *rows: layer.prefill(put(x), *rows), model._prefill_position(64))

    cur, idx = model.position(64)
    compare(
        lambda cos, sin, scale=None: layer.decode(
            put(x[:, :, :1]), cos, sin, cur, model.mcs, scale
        ),
        model._decode_position(idx, model.mcs["rope"]),
    )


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


@pytest.mark.parametrize(
    "yarn",
    [
        {"factor": 40.0, "original_max_position_embeddings": 4096},  # kanana-2-3b-instruct
        {"factor": 4.0, "original_max_position_embeddings": 32768, "beta_fast": 24, "beta_slow": 2},
        {"factor": 2.0, "original_max_position_embeddings": 64, "attention_factor": 1.5},
        {"factor": 8.0},
    ],
)
@pytest.mark.parametrize("field", ["rope_parameters", "rope_scaling"])
def test_dense_qwen3_yarn_matches_transformers(field, yarn):
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    from tensix_runner.models.qwen3 import Config
    from tensix_runner.rope import tables

    base = {
        "hidden_size": 2560,
        "num_hidden_layers": 1,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 64,
        "rms_norm_eps": 1e-6,
        "vocab_size": 32,
        "max_position_embeddings": 32768,
    }
    spec = {"rope_type": "yarn", **yarn}
    cfg = Config({**base, "rope_theta": 10000, field: dict(spec)})
    want = Qwen3RotaryEmbedding(Qwen3Config(**base, rope_parameters={"rope_theta": 10000, **spec}))
    pos = torch.arange(6000)[None]
    cos, sin = want(torch.zeros(1, 1, 1, 1), pos)
    got = tables(cfg.head_dim, 6000, cfg.theta, cfg.inv_freq(6016), gain=cfg.rope_gain)
    torch.testing.assert_close(got[0], cos[0], rtol=0, atol=2e-6)
    torch.testing.assert_close(got[1], sin[0], rtol=0, atol=2e-6)


def test_dense_qwen3_loads_yarn_frequencies_and_gain(monkeypatch):
    """The one position table of prefill and decode gets the YaRN frequencies and the gain, once."""
    from types import SimpleNamespace

    from tensix_runner.models import qwen3
    from tensix_runner.rope import yarn_gain, yarn_inv_freq

    seen = []
    monkeypatch.setattr(qwen3, "HfRope", lambda *args, **kw: seen.append((args, kw)))

    def load(self, export, device, max_seq, layers, head, trace, config, inv=None):
        self.device, self.max_seq, self.cfg = device, max_seq, config
        self._load_rope(inv)

    monkeypatch.setattr(Qwen3, "_load", load)
    yarn = {"rope_type": "yarn", "factor": 40.0, "original_max_position_embeddings": 4096}
    tc = dict(MISTRAL, model_type="qwen3", rope_theta=10000, rope_scaling=yarn)
    Qwen3(SimpleNamespace(text_config=tc), None)
    ((_, kw),) = seen
    assert torch.equal(kw["inv"], yarn_inv_freq(128, 10000, 40.0, 4096))
    assert kw["amplitude"] == yarn_gain(40.0) != 1.0


@pytest.mark.parametrize("field,tag", [("rope_parameters", "rope_type"), ("rope_scaling", "type")])
def test_dense_qwen3_uses_declared_linear_frequencies(monkeypatch, field, tag):
    from types import SimpleNamespace

    from tensix_runner.rope import inv_freq

    tc = dict(MISTRAL, model_type="qwen3")
    tc[field] = {tag: "linear", "factor": 3.5, "rope_theta": 500000}
    seen = []
    monkeypatch.setattr(Qwen3, "_load", lambda self, *args, inv: seen.append(inv))
    Qwen3(SimpleNamespace(text_config=tc), None)
    assert torch.equal(seen[0], inv_freq(128, 500000) / 3.5)
    tc[field] = {tag: "default", "rope_theta": 500000}
    assert Config(tc).theta == 500000 and Config(tc).rope_scaling is None


@pytest.mark.parametrize(
    "spec,err",
    [
        ({"partial_rotary_factor": 0.5}, NotImplementedError),
        ({"rope_parameters": []}, TypeError),
        ({"rope_parameters": {"partial_rotary_factor": 0.25}}, NotImplementedError),
        ({"rope_scaling": {"type": "dynamic"}}, NotImplementedError),
        ({"rope_parameters": {"rope_type": "linear", "factor": 0}}, ValueError),
        (
            {"rope_parameters": {"rope_type": "linear", "factor": 2, "beta_fast": 32}},
            NotImplementedError,
        ),
        ({"rope_parameters": {"rope_type": "yarn"}}, ValueError),
        ({"rope_parameters": {"rope_type": "yarn", "factor": 0.5}}, ValueError),
        ({"rope_parameters": {"rope_type": "yarn", "factor": 2, "beta_slow": 0}}, ValueError),
        ({"rope_parameters": {"rope_type": "yarn", "factor": 2, "mscale": 1}}, NotImplementedError),
        (
            {
                "rope_scaling": {
                    "rope_type": "yarn",
                    "factor": 2,
                    "original_max_position_embeddings": 4096.0,
                }
            },
            ValueError,
        ),
        ({"rope_parameters": {"rope_theta": 10}, "rope_scaling": {"rope_theta": 20}}, ValueError),
    ],
)
def test_dense_qwen3_refuses_incompatible_rope_before_load(spec, err):
    with pytest.raises(err, match="Qwen3"):
        Config(dict(MISTRAL, **spec))
