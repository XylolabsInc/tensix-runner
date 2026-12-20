# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen2 export validation, loading, and the biased attention path."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensix_runner import cli, ops
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, load, qwen2, qwen3
from tensix_runner.models.qwen2 import Qwen2, Qwen2Config

SHAPES = {
    7: (3584, 18944, 28, 28, 4),
    14: (5120, 13824, 48, 40, 8),
}
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
PREFIX = "model."
LAYER = PREFIX + "layers.0."
EMBED = PREFIX + "embed_tokens.weight"
HEAD = "lm_head.weight"


def config(size, eps=1e-6, theta=1e6, limit=32768):
    d, m, layers, heads, kv = SHAPES[size]
    return {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": d,
        "intermediate_size": m,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv,
        "vocab_size": 152064,
        "hidden_act": "silu",
        "attention_dropout": 0.0,
        "rms_norm_eps": eps,
        "rope_theta": theta,
        "max_position_embeddings": limit,
        "tie_word_embeddings": False,
        "use_sliding_window": False,
        "use_cache": True,
    }


def formats(size, folder):
    return [
        "bfp8"
        if proj.startswith("self_attn.") or (size == 14 and proj == "mlp.down_proj")
        else folder
        for proj in PROJECTIONS
    ]


@pytest.mark.parametrize("folder", ["bfp4", "bfp8"])
@pytest.mark.parametrize(
    "size, variant, eps, theta, limit, window, window_layers, eos",
    [
        (7, "base", 1e-6, 1e6, 131072, 131072, 28, 151643),
        (7, "instruct", 1e-6, 1e6, 32768, 131072, 28, 151645),
        (7, "1m", 1e-5, 1e7, 1010000, 32768, 28, 151645),
        (14, "base", 1e-5, 1e6, 131072, 131072, 48, 151643),
        (14, "instruct", 1e-6, 1e6, 32768, 131072, 70, 151645),
        (14, "1m", 1e-5, 1e7, 1010000, 1010000, 48, 151645),
    ],
)
def test_qwen2_export_configs(
    tmp_path, size, variant, eps, theta, limit, window, window_layers, eos, folder
):
    """Read the model and manifest layouts from small metadata-only exports."""
    tc = {
        **config(size, eps, theta, limit),
        "sliding_window": window,
        "max_window_layers": window_layers,
        "eos_token_id": eos,
    }
    if variant == "1m":
        tc["dual_chunk_attention_config"] = {
            "chunk_size": 262144,
            "local_size": 8192,
            "original_max_position_embeddings": 262144,
        }
        tc["rope_scaling"] = None
    if size == 7 and variant == "base":
        tc["use_mrope"] = False
    manifest = {
        "layers": {
            "0": {
                p: {"format": f, "online": False}
                for p, f in zip(PROJECTIONS, formats(size, folder))
            }
        },
        "lm_head": "bf16",
    }
    if (variant, folder) != ("instruct", "bfp4"):
        manifest["lm_head_tensor"] = HEAD
    index = dict.fromkeys(
        [EMBED, PREFIX + "norm.weight", HEAD]
        + [LAYER + p + ".weight" for p in PROJECTIONS]
        + [LAYER + p + ".bias" for p in PROJECTIONS[:3]],
        "model-00001-of-00001.safetensors",
    )
    for name, value in (
        ("config.json", tc),
        ("quant4.json", manifest),
        ("model.safetensors.index.json", {"weight_map": index}),
    ):
        (tmp_path / name).write_text(json.dumps(value))
    ex = Export(tmp_path)
    assert FAMILIES[ex.model_type] == "qwen2"
    assert not ex.tied and ex.head_name == HEAD and ex.head_format == "bf16"
    assert [ex.formats[0, p] for p in PROJECTIONS] == formats(size, folder)
    cfg = Qwen2Config(ex.text_config)
    assert (cfg.dim, cfg.intermediate, cfg.layers, cfg.heads, cfg.kv_heads) == SHAPES[size]
    assert cfg.head_dim == 128 and cfg.vocab == 152064
    assert (cfg.q_width, cfg.kv_width) == (cfg.dim, 128 * cfg.kv_heads)
    assert cfg.eps == eps and cfg.theta == theta and cfg.max_position_embeddings == limit
    assert cfg.rope_scaling is None and not cfg.qk_norm
    if variant == "1m":
        assert cfg.dca.stride == 253952 and cfg.dca.groups(limit) == 4
    else:
        assert cfg.dca is None


@pytest.fixture
def stub_export():
    tc = {
        **config(7),
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": 64,
    }
    shapes = ((256, 256), (128, 256), (128, 256)) + ((256, 256),) * 4
    tensors = {
        LAYER + name + ".weight": torch.full(shape, i / 8, dtype=torch.bfloat16)
        for i, (name, shape) in enumerate(zip(PROJECTIONS, shapes), 1)
    }
    for name, shape, bias in zip(PROJECTIONS, shapes, (0.25, -0.5, 0.75)):
        tensors[LAYER + name + ".bias"] = torch.full((shape[0],), bias, dtype=torch.bfloat16)
    for name in (LAYER + "input_layernorm", LAYER + "post_attention_layernorm", PREFIX + "norm"):
        tensors[name + ".weight"] = torch.ones(256, dtype=torch.bfloat16)
    tensors[EMBED] = torch.zeros((64, 256), dtype=torch.bfloat16)
    tensors[HEAD] = torch.ones((64, 256), dtype=torch.bfloat16)
    ex = SimpleNamespace(
        model_type="qwen2",
        text_config=tc,
        prefix=PREFIX,
        embed_name=EMBED,
        head_name=HEAD,
        head_format="bf16",
        manifest={"lm_head_tensor": HEAD},
        formats={(0, p): f for p, f in zip(PROJECTIONS, formats(7, "bfp4"))},
        weight_map=dict.fromkeys(tensors),
        get=MagicMock(side_effect=tensors.__getitem__),
    )
    return ex, tensors


@pytest.fixture
def stub_ttnn(monkeypatch):
    ttnn = MagicMock()
    ttnn.get_memory_view.return_value = SimpleNamespace(
        num_banks=12, total_bytes_free_per_bank=1 << 30
    )
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(qwen3, "HfRope", MagicMock())
    return ttnn


@pytest.mark.parametrize("long_config", [False, True])
def test_qwen2_loads_stored_biases(stub_export, stub_ttnn, monkeypatch, long_config):
    ex, tensors = stub_export
    if long_config:
        ex.text_config.update(
            max_position_embeddings=1010000,
            rope_theta=1e7,
            dual_chunk_attention_config={
                "chunk_size": 262144,
                "local_size": 8192,
                "original_max_position_embeddings": 262144,
            },
        )
    dev = MagicMock()
    dev.compute_with_storage_grid_size.return_value = SimpleNamespace(x=1, y=1)
    ttnn = stub_ttnn
    matrix = MagicMock(side_effect=lambda dev, w, fmt, kernel=True: w)
    compute = MagicMock()
    monkeypatch.setattr(ops, "matrix", matrix)
    monkeypatch.setattr(ops, "compute_config", compute)

    model = load(ex, dev, max_seq=32)
    assert isinstance(model, Qwen2)
    layer = model.layers[0]
    assert type(layer) is qwen2.Qwen2Layer
    names = [call.args[0] for call in ex.get.call_args_list]
    assert {name for name in names if name.endswith(".bias")} == {
        LAYER + p + ".bias" for p in PROJECTIONS[:3]
    }
    assert all(names.count(LAYER + p + ".bias") == 1 for p in PROJECTIONS[:3])
    assert not any(name.endswith(("q_norm.weight", "k_norm.weight")) for name in names)
    assert torch.equal(
        layer.wqkv, torch.cat([tensors[LAYER + p + ".weight"] for p in PROJECTIONS[:3]])
    )
    assert matrix.call_args_list[0].args[2] == "bfp8"
    assert matrix.call_args_list[0].kwargs == {"kernel": False}
    assert all(not call.kwargs for call in matrix.call_args_list[1:5])
    assert matrix.call_args_list[-1].args[2] == "bf16"
    assert matrix.call_args_list[-1].kwargs == {"kernel": False}
    assert model.head is tensors[HEAD] and model.khead is None

    (bias,) = [
        call for call in ttnn.as_tensor.call_args_list if call.kwargs["layout"] is ttnn.TILE_LAYOUT
    ]
    want = torch.cat([tensors[LAYER + p + ".bias"] for p in PROJECTIONS[:3]])
    assert torch.equal(bias.args[0], want.reshape(1, 1, 1, -1))
    assert bias.kwargs == {
        "dtype": ttnn.bfloat16,
        "layout": ttnn.TILE_LAYOUT,
        "device": dev,
        "memory_config": ttnn.DRAM_MEMORY_CONFIG,
    }
    embed = next(
        call for call in ttnn.as_tensor.call_args_list if call.args[0].shape == tensors[EMBED].shape
    )
    assert embed.kwargs["layout"] is ttnn.ROW_MAJOR_LAYOUT
    assert torch.equal(embed.args[0], tensors[EMBED])

    for decode in (False, True):
        rows = object()
        layer._project_qkv(rows, decode=decode)
        compute.assert_called_with("hifi4", matmul=True, device=dev)
        ttnn.linear.assert_called_with(
            rows,
            layer.wqkv,
            bias=layer.bqkv,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=compute.return_value,
        )


@pytest.mark.parametrize(
    "projection, field, invalid",
    [
        ("q", "bias", None),
        ("k", "bias", torch.zeros(128)),
        ("v", "bias", torch.zeros(1, 128, dtype=torch.bfloat16)),
        ("q", "weight", torch.zeros(128, 256, dtype=torch.bfloat16)),
        ("k", "weight", None),
    ],
)
def test_qwen2_bad_qkv_tensors(stub_export, stub_ttnn, projection, field, invalid):
    ex, tensors = stub_export
    name = LAYER + f"self_attn.{projection}_proj.{field}"
    if invalid is None:
        del tensors[name]
        del ex.weight_map[name]
    else:
        tensors[name] = invalid
    with pytest.raises(ExportError, match=name):
        load(ex, None, max_seq=32, head=False)
    stub_ttnn.as_tensor.assert_not_called()
    stub_ttnn.zeros.assert_not_called()


@pytest.mark.parametrize(
    "key, value, error",
    [
        ("dual_chunk_attention_config", {}, "dual_chunk_attention_config"),
        ("use_sliding_window", True, "use_sliding_window"),
        ("layer_types", ["sliding_attention"], "layer_types"),
        ("hidden_act", "gelu", "hidden_act"),
        ("use_mrope", True, "use_mrope"),
        ("rope_scaling", {"type": "yarn"}, "rope_type"),
        ("rope_parameters", {"rope_type": "llama3"}, "rope_type"),
        ("rope_parameters", {"rope_type": "default", "partial_rotary_factor": 0.5}, "partial"),
        ("partial_rotary_factor", 0.75, "partial"),
        ("mlp_bias", True, "mlp_bias"),
        ("head_dim", 48, "tile-aligned"),
    ],
)
def test_qwen2_refuses_config_before_allocation(stub_export, stub_ttnn, key, value, error):
    ex, _ = stub_export
    ex.text_config.update(rope_scaling=None)
    ex.text_config[key] = value
    with pytest.raises(NotImplementedError, match=error):
        load(ex, None, max_seq=32, head=False)
    stub_ttnn.get_memory_view.assert_not_called()
    ex.get.assert_not_called()


def test_qwen2_explicit_default_rope_and_inactive_window():
    tc = config(7)
    del tc["use_sliding_window"]
    tc.update(
        rope_parameters={"rope_type": "default", "rope_theta": 1234.0},
        rope_scaling=None,
        layer_types=["full_attention"] * 28,
        sliding_window=8192,
        max_window_layers=20,
    )
    assert Qwen2Config(tc).theta == 1234.0


@pytest.mark.parametrize(
    "name", [LAYER + "self_attn.o_proj.bias", LAYER + "mlp.up_proj.bias", "lm_head.bias"]
)
def test_qwen2_other_biases_refused(stub_export, stub_ttnn, name):
    ex, _ = stub_export
    ex.weight_map[name] = None
    with pytest.raises(NotImplementedError, match=name):
        load(ex, None, max_seq=32, head=False)
    stub_ttnn.get_memory_view.assert_not_called()


def test_qwen2_mixed_qkv_formats_refused(stub_export, stub_ttnn):
    ex, _ = stub_export
    ex.formats[0, "self_attn.k_proj"] = "bfp4"
    with pytest.raises(NotImplementedError, match="share a format"):
        load(ex, None, max_seq=32, head=False)
    stub_ttnn.get_memory_view.assert_not_called()
    ex.get.assert_not_called()


def test_pcc_qwen2_rejects_window_before_opening_device(stub_export, stub_ttnn, monkeypatch):
    ex, _ = stub_export
    monkeypatch.setattr("tensix_runner.export.Export", lambda root: ex)
    ex.close = MagicMock()
    with pytest.raises(NotImplementedError, match="pcc --window"):
        cli.main(["pcc", ".", "--layers", "0", "--window", "32"])
    stub_ttnn.open_device.assert_not_called()


@pytest.mark.parametrize("max_seq", [-32, 0, 33, 32768 + 32])
@pytest.mark.parametrize("layers, head", [(None, True), ([0], False)])
def test_qwen2_cache_size_bounds(stub_export, stub_ttnn, max_seq, layers, head):
    ex, _ = stub_export
    with pytest.raises(ValueError, match=f"max_seq={max_seq}"):
        load(ex, None, layers=layers, head=head, max_seq=max_seq)
    stub_ttnn.get_memory_view.assert_not_called()


@pytest.mark.parametrize(
    "size, folder, full_bytes, layer_bytes",
    [
        (7, "bfp4", 6_389_716_992, 302_641_664),
        (7, "bfp8", 9_241_319_424, 506_327_552),
        (14, "bfp4", 14_182_471_680, 463_184_384),
        (14, "bfp8", 17_579_857_920, 604_742_144),
    ],
)
def test_qwen2_dram_budget(
    stub_export, stub_ttnn, monkeypatch, size, folder, full_bytes, layer_bytes
):
    """Use the DRAM view and reject a full or layer-only load one bank-byte short."""
    ex, _ = stub_export
    ex.text_config = tc = config(size)
    ex.formats = {
        (i, p): f
        for i in range(tc["num_hidden_layers"])
        for p, f in zip(PROJECTIONS, formats(size, folder))
    }
    dev = MagicMock()
    view = stub_ttnn.get_memory_view.return_value
    view.num_banks = 8
    init = MagicMock()
    monkeypatch.setattr(Qwen2, "_load", init)
    monkeypatch.setattr(qwen2, "info", lambda dev: SimpleNamespace(arch="blackhole"))

    for layers, head, budget in (
        (None, True, full_bytes),
        ([0, tc["num_hidden_layers"] - 1], False, layer_bytes),
    ):
        init.reset_mock()
        view.total_bytes_free_per_bank = budget // view.num_banks - 1
        with pytest.raises(MemoryError, match=f"max_seq=2048: {budget} bytes"):
            load(ex, dev, layers=layers, head=head, max_seq=2048)
        init.assert_not_called()
        view.total_bytes_free_per_bank += 1
        assert isinstance(load(ex, dev, layers=layers, head=head, max_seq=2048), Qwen2)
        init.assert_called_once()
    stub_ttnn.get_memory_view.assert_called_with(dev, stub_ttnn.BufferType.DRAM)
    ex.get.assert_not_called()


def test_qwen2_14b_requires_blackhole_for_layer_only_load(stub_export, stub_ttnn, monkeypatch):
    ex, _ = stub_export
    ex.text_config = config(14)
    ex.formats = {(0, p): f for p, f in zip(PROJECTIONS, formats(14, "bfp4"))}
    monkeypatch.setattr(qwen2, "info", lambda dev: SimpleNamespace(arch="wormhole_b0"))
    with pytest.raises(NotImplementedError, match="14B requires Blackhole"):
        load(ex, None, max_seq=32, layers=[0], head=False)
    stub_ttnn.as_tensor.assert_not_called()
    ex.get.assert_not_called()


def test_qwen2_allocator_error_includes_cache_size(stub_export, stub_ttnn, monkeypatch):
    ex, _ = stub_export
    monkeypatch.setattr(Qwen2, "_load", MagicMock(side_effect=RuntimeError("Out of Memory")))
    with pytest.raises(MemoryError, match="max_seq=256"):
        load(ex, None, max_seq=256, head=False)


def test_qwen2_rope_theta_reads_rope_scaling_and_rejects_conflicts():
    tc = config(7)
    tc.pop("rope_theta")
    tc["rope_scaling"] = {"rope_type": "default", "rope_theta": 500000.0}
    assert Qwen2Config(tc).theta == 500000.0

    tc_conflict = config(7)
    tc_conflict["rope_scaling"] = {"rope_type": "default", "rope_theta": 500000.0}
    tc_conflict["rope_parameters"] = {"rope_type": "default", "rope_theta": 1000000.0}
    with pytest.raises(ExportError, match="conflicting rope_theta"):
        Qwen2Config(tc_conflict)


def test_qwen2_multichip_qkv_bias_sharding(stub_export, monkeypatch):
    """Multi-chip Qwen2 interleaves and shards QKV biases identically to QKV weights."""
    ex, tensors = stub_export
    c = Qwen2Config(ex.text_config)
    seen = []

    class FakeMesh:
        def get_num_devices(self):
            return 2

    def fake_as_tensor(t, **kw):
        seen.append((t.clone(), kw.get("mesh_mapper")))
        return SimpleNamespace(tensor=t, mapper=kw.get("mesh_mapper"))

    def fake_linear(x, w, bias=None, **kw):
        seen.append(("linear", w.mapper, bias.mapper))
        return SimpleNamespace(shape=(1, 1, 32, w.tensor.shape[-1]))

    def fake_all_gather(y, **kw):
        seen.append(("all_gather", kw.get("dim")))
        return y

    fake_ttnn = SimpleNamespace(
        bfloat16="bf16",
        bfloat8_b="bfp8",
        bfloat4_b="bfp4",
        TILE_LAYOUT="tile",
        DRAM_MEMORY_CONFIG="dram",
        ShardTensorToMesh=lambda dev, dim: ("shard", dim),
        ReplicateTensorToMesh=lambda dev: ("replicate",),
        as_tensor=fake_as_tensor,
        linear=fake_linear,
        all_gather=fake_all_gather,
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    monkeypatch.setattr(ops, "compute_config", lambda *a, **k: "cfg")
    monkeypatch.setattr(ops, "_ccl_kwargs", lambda *a, **k: {})

    dev = FakeMesh()
    layer = object.__new__(qwen2.Qwen2Layer)
    layer.model = SimpleNamespace(export=ex, device=dev, cfg=c)
    layer.head_sharded = True
    layer._kv_slices = [(0, 1), (0, 1)]  # kv_heads=1 replicates K,V across both ranks
    layer.wqkv = layer._load_qkv(LAYER, lambda _: "bfp8")

    w_sent, w_map = seen[0]
    b_sent, b_map = seen[1]
    assert w_map == ("shard", -1)
    assert b_map == ("shard", -1)
    qb, kb, vb = [tensors[LAYER + p + ".bias"] for p in PROJECTIONS[:3]]
    hd = c.head_dim
    expected_b = torch.cat([qb[:hd], kb, vb, qb[hd:], kb, vb])
    assert torch.equal(b_sent.flatten().view(torch.int16), expected_b.view(torch.int16))
    assert w_sent.shape[-1] == expected_b.numel()

    layer._project_qkv("x")
    assert seen[2] == ("linear", ("shard", -1), ("shard", -1))
    assert len(seen) == 3  # head_sharded keeps local shard without all_gather

    seen.clear()
    layer.head_sharded = False
    layer.wqkv = layer._load_qkv(LAYER, lambda _: "bfp8")
    _, b_map2 = seen[1]
    assert b_map2 == ("shard", -1)
    layer._project_qkv("x")
    assert seen[2] == ("linear", ("shard", -1), ("shard", -1))
    assert seen[3] == ("all_gather", 3)


@pytest.mark.device
@pytest.mark.export
def test_qwen2_fused_projection_round_trip(device, export_dir):
    """Read the fused matrix and bias back from DRAM and compare with their stored components."""
    import ttnn

    with_export = Export(export_dir)
    try:
        if with_export.model_type != "qwen2":
            pytest.skip("requires a Qwen2 export")
        layer = load(with_export, device, max_seq=32, layers=[0], head=False).layers[0]
        prefix = with_export.prefix + "layers.0."
        weights = [with_export.get(prefix + p + ".weight").T for p in PROJECTIONS[:3]]
        biases = [with_export.get(prefix + p + ".bias") for p in PROJECTIONS[:3]]
        assert torch.equal(ttnn.to_torch(layer.wqkv).float(), torch.cat(weights, dim=1).float())
        got = ttnn.to_torch(layer.bqkv).flatten().view(torch.int16)
        assert torch.equal(got, torch.cat(biases).view(torch.int16))
    finally:
        with_export.close()


@pytest.mark.device
def test_qwen2_device_bias_broadcast(device, stub_export):
    """Check that the projection adds each stored bias exactly once to zero input."""
    import ttnn

    ex, tensors = stub_export
    layer = load(ex, device, max_seq=32, head=False).layers[0]
    bias = torch.cat([tensors[LAYER + p + ".bias"] for p in PROJECTIONS[:3]])
    for rows in (32, 1):
        x = ttnn.zeros(
            (1, 1, rows, 256), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        got = ttnn.to_torch(layer._project_qkv(x, decode=rows == 1)).reshape(rows, -1)
        assert torch.equal(got.view(torch.int16), bias.repeat(rows, 1).view(torch.int16))


@pytest.mark.parametrize("size", [7, 14])
@pytest.mark.parametrize("limit", [262144, 262176, 1009984])
def test_qwen2_dca_load_boundary(stub_export, stub_ttnn, monkeypatch, size, limit):
    ex, _ = stub_export
    ex.text_config = config(size, eps=1e-5, theta=1e7, limit=1010000)
    ex.text_config["dual_chunk_attention_config"] = {
        "chunk_size": 262144,
        "local_size": 8192,
        "original_max_position_embeddings": 262144,
    }
    cfg = Qwen2Config(ex.text_config)
    resident = qwen2._resident_bytes(ex, cfg, [0], limit, False)
    view = stub_ttnn.get_memory_view.return_value
    view.num_banks = 1
    view.total_bytes_free_per_bank = resident
    init = MagicMock()
    monkeypatch.setattr(Qwen2, "_load", init)
    monkeypatch.setattr(qwen2, "info", lambda dev: SimpleNamespace(arch="blackhole"))
    if limit > 262144:
        extra = cfg.dca.workspace_bytes(cfg, limit)
        view.total_bytes_free_per_bank += extra - 1
        with pytest.raises(MemoryError, match="DCA workspace"):
            load(ex, None, layers=[0], head=False, max_seq=limit)
        init.assert_not_called()
        view.total_bytes_free_per_bank += 1
    model = load(ex, None, layers=[0], head=False, max_seq=limit)
    assert (model._layer_type is qwen2._DualChunkLayer) == (limit > 262144)
    init.assert_called_once()
    with pytest.raises(ValueError, match="max_seq=1010016"):
        load(ex, None, layers=[0], head=False, max_seq=1010016)
