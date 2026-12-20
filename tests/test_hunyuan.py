# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Hunyuan export discovery, decoder inputs and chat on the host, plus device round trips."""

import json
import sys
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from conftest import write_export

from tensix_runner import bfp, cli, generate, kernels, ops, pcc, weights
from tensix_runner.export import Export, ExportError
from tensix_runner.models import hunyuan, load, qwen3
from tensix_runner.rope import tables

CONFIG = {
    "model_type": "hunyuan_v1_dense",
    "hidden_size": 128,
    "intermediate_size": 96,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 64,
    "attention_head_dim": 64,
    "vocab_size": 33,
    "max_position_embeddings": 2048,
    "rms_norm_eps": 1e-5,
    "tie_word_embeddings": True,
    "use_qk_norm": True,
    "use_rotary_pos_emb": True,
    "rope_parameters": {"rope_type": "dynamic", "rope_theta": 10000.0, "alpha": 1000.0},
}
SHAPES = {
    "self_attn.q_proj": (256, 128),
    "self_attn.k_proj": (64, 128),
    "self_attn.v_proj": (64, 128),
    "self_attn.o_proj": (128, 256),
    "mlp.gate_proj": (96, 128),
    "mlp.up_proj": (96, 128),
    "mlp.down_proj": (128, 96),
}


@pytest.fixture(autouse=True)
def format_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("TENSIX_RUNNER_CACHE_DIR", str(cache))
    return cache / "formats"


def checkpoint(root, variant="bfp4", *, index=True, declared=False, changes=None):
    """Write a small dense checkpoint with distinguishable weights on each format's grid."""
    layers, tensors = {}, {}
    for i in range(CONFIG["num_hidden_layers"]):
        p = f"model.layers.{i}."
        layers[str(i)] = {}
        for n, (proj, (out, inputs)) in enumerate(SHAPES.items()):
            fmt = variant if proj.startswith("mlp.") else "bfp8"
            layers[str(i)][proj] = fmt
            quantum = 0.25 if fmt == "bfp4" else 1 / 64
            w = 1 + quantum * ((torch.arange(out) + n + i) % 4)
            tensors[f"{p}{proj}.weight"] = w[:, None].repeat(1, inputs).bfloat16()
        for norm, width in (
            ("input_layernorm", 128),
            ("post_attention_layernorm", 128),
            ("self_attn.query_layernorm", 64),
            ("self_attn.key_layernorm", 64),
        ):
            tensors[f"{p}{norm}.weight"] = torch.linspace(0.5, 1.5, width).bfloat16()
    tensors["model.norm.weight"] = torch.ones(128, dtype=torch.bfloat16)
    tensors["model.embed_tokens.weight"] = torch.full((33, 128), -2.0, dtype=torch.bfloat16)
    tensors["model.embed_tokens.weight"][-1] = -1
    tensors.update(changes or {})
    path = write_export(root, tensors, layers, CONFIG, index=index)
    if not declared:
        (path / "quant4.json").unlink()
    return path, tensors, layers


@pytest.mark.parametrize("size,index", [("1.8B", False), ("7B", True)])
@pytest.mark.parametrize("variant", ["bfp4", "bfp8"])
def test_download_and_formats(tmp_path, monkeypatch, size, index, variant):
    import huggingface_hub

    model = f"Hy-MT3-{size}-Tenstorrent-Tensix"
    snapshot = tmp_path / model
    root, tensors, formats = checkpoint(snapshot / variant, variant, index=index)
    if index:
        (root / "MANIFEST").write_text("checkpoint file hashes")
    files = [f"{variant}/{p.name}" for p in root.iterdir()]
    other = "bfp8" if variant == "bfp4" else "bfp4"
    files += [f"{other}/config.json", f"{other}/model.safetensors"]
    api = Mock()
    api.list_repo_files.return_value = files
    download = Mock(return_value=str(snapshot))
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)

    args = Namespace(name=model, repo=None, dir=str(snapshot), variant=variant)
    assert cli.cmd_download(args) == 0
    api.list_repo_files.assert_called_once_with(f"Xylolabs/{model}")
    download.assert_called_once_with(
        f"Xylolabs/{model}",
        local_dir=snapshot,
        allow_patterns=sorted(name for name in files if name.startswith(f"{variant}/")),
    )
    ex = Export(root)
    assert ex.head_name == "model.embed_tokens.weight"
    assert ex.head_format == "bf16"
    assert ex.formats == {
        (int(i), p): fmt for i, projs in formats.items() for p, fmt in projs.items()
    }
    for _, _, fmt, name in ex.matrices():
        assert torch.equal(ex.get(name), tensors[name])
        assert bfp.on_grid(tensors[name], fmt)
    assert not (root / "quant4.json").exists()


def test_unknown_and_incomplete_download(tmp_path, monkeypatch):
    import huggingface_hub

    root, _, _ = checkpoint(tmp_path / "bfp4")
    listed = sorted(f"bfp4/{p.name}" for p in root.iterdir())
    (root / "b.safetensors").unlink()
    monkeypatch.setattr(
        huggingface_hub, "HfApi", lambda: Mock(list_repo_files=Mock(return_value=listed))
    )
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    args = Namespace(name="model", repo=None, dir=str(tmp_path), variant="unknown")
    with pytest.raises(SystemExit, match="Unknown variant"):
        cli.cmd_download(args)
    download.assert_not_called()
    args.variant = "bfp4"
    with pytest.raises(ExportError, match="missing weight shard b.safetensors"):
        cli.cmd_download(args)
    with pytest.raises(SystemExit, match="No export found"):
        cli._download_layout(["README.md"], None)


def test_derived_table_retry_reuse_and_shard_replacement(tmp_path, format_cache, monkeypatch):
    directory = tmp_path / "checkpoint"
    root, _, _ = checkpoint(directory)
    ex = Export(root)
    on_grid = bfp.on_grid
    calls = 0

    def interrupted(w, fmt):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("interrupted")
        return on_grid(w, fmt)

    with monkeypatch.context() as patch:
        patch.setattr(bfp, "on_grid", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            _ = ex.formats
    assert not list(format_cache.glob("*.json"))
    old_formats = ex.formats
    (cached,) = format_cache.iterdir()
    assert cached.name.startswith(ex.sha1)
    with monkeypatch.context() as patch:
        patch.setattr(bfp, "on_grid", Mock(side_effect=AssertionError("already cached")))
        assert Export(root).formats == old_formats
    ex.close()

    checkpoint(directory, "bfp8")
    replacement = Export(root)
    assert replacement.sha1 == ex.sha1
    assert set(replacement.formats.values()) == {"bfp8"}
    assert replacement.formats != old_formats


def test_declared_format_wins_and_off_grid_weight_stays_bf16(tmp_path):
    proj = "mlp.up_proj"
    w = torch.full(SHAPES[proj], 1.0078125, dtype=torch.bfloat16)
    changes = {f"model.layers.0.{proj}.weight": w}
    root, _, _ = checkpoint(tmp_path / "inferred", changes=changes)
    assert Export(root).formats[0, proj] == "bf16"
    root, _, _ = checkpoint(tmp_path / "declared", declared=True, changes=changes)
    assert Export(root).formats[0, proj] == "bfp4"
    assert cli.main(["check", str(root), "--host"]) == 1


@pytest.fixture
def fake_device(monkeypatch):
    dev = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=2, y=2))
    mem = SimpleNamespace(
        total_bytes_free_per_bank=10**8, largest_contiguous_bytes_free_per_bank=10**8
    )
    ttnn = Mock(get_memory_view=Mock(return_value=mem))
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    hardware = SimpleNamespace(arch="wormhole_b0", dram_banks=4)
    monkeypatch.setattr(hunyuan, "device_info", Mock(return_value=hardware))
    monkeypatch.setattr(qwen3, "HfRope", Mock())
    monkeypatch.setattr(ops, "matrix", Mock(side_effect=lambda dev, w, fmt, **kw: (w, fmt)))
    monkeypatch.setattr(ops, "norm_weight", Mock(side_effect=lambda dev, w: w))
    return dev, ttnn, mem


@pytest.mark.parametrize("head", [False, True])
def test_load_hunyuan_selected_weights(tmp_path, monkeypatch, fake_device, head):
    dev, ttnn, _ = fake_device
    root, stored, _ = checkpoint(tmp_path / "checkpoint", declared=True)
    ex = Export(root)
    monkeypatch.setattr(ex, "get", Mock(wraps=ex.get))
    model = load(ex, dev, max_seq=32, layers=[1], head=head)

    assert set(model.layers) == {1}
    assert isinstance(model, hunyuan.Hunyuan) and model.cfg.qk_norm
    assert isinstance(model.layers[1], hunyuan.HunyuanLayer)
    qwen3.HfRope.assert_called_once()
    assert qwen3.HfRope.call_args.args == (dev, 64, 32, 10000.0)
    torch.testing.assert_close(
        qwen3.HfRope.call_args.kwargs["inv"], model.cfg.inv_freq(), rtol=0, atol=0
    )
    ttnn.get_memory_view.assert_called_once_with(dev, ttnn.BufferType.DRAM)
    names = {call.args[0] for call in ex.get.call_args_list}
    want = {p for p in stored if p.startswith("model.layers.1.")}
    if head:
        want |= {"model.norm.weight", "model.embed_tokens.weight"}
        assert model.khead is None and model.head[1] == "bf16"
        assert torch.equal(model.head[0], stored[ex.embed_name])
        assert ops.matrix.call_args.kwargs == {"kernel": False}
    assert names == want
    assert ops.matrix.call_count == 5 + head
    assert all(call.kwargs == {} for call in ops.matrix.call_args_list[:5])
    w, fmt = model.layers[1].wqkv
    assert fmt == "bfp8"
    assert torch.equal(
        w, torch.cat([stored[f"model.layers.1.self_attn.{x}_proj.weight"] for x in "qkv"])
    )
    assert torch.equal(
        model.layers[1].q_norm, stored["model.layers.1.self_attn.query_layernorm.weight"]
    )
    assert torch.equal(
        model.layers[1].k_norm, stored["model.layers.1.self_attn.key_layernorm.weight"]
    )


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("rope_parameters", {"rope_type": "linear"}, "rope_type"),
        ("rope_parameters", {"rope_type": "dynamic"}, "alpha"),
        ("rope_parameters", {"rope_type": "dynamic", "alpha": -1}, "alpha"),
        ("rope_parameters", {"rope_type": "dynamic", "alpha": float("inf")}, "alpha"),
        ("rope_parameters", {"rope_type": "dynamic", "alpha": float("nan")}, "alpha"),
        ("partial_rotary_factor", 0.5, "full-width"),
        ("use_rotary_pos_emb", False, "use_rotary_pos_emb"),
        ("use_qk_norm", False, "use_qk_norm"),
        ("attention_bias", True, "attention_bias"),
        ("mlp_bias", True, "mlp_bias"),
        ("hidden_act", "gelu", "hidden_act"),
        ("norm_type", "layernorm", "norm_type"),
        ("add_classification_head", True, "add_classification_head"),
        ("use_cla", True, "use_cla"),
        ("num_kv_shared_layers", 1, "num_kv_shared_layers"),
        ("sliding_window", 128, "sliding_window"),
        ("is_causal", False, "is_causal"),
        ("num_local_experts", 4, "num_local_experts"),
        ("layer_types", ["full_attention", "linear_attention"], "full_attention"),
        ("pretraining_tp", 2, "pretraining_tp"),
    ],
)
def test_hunyuan_config_refuses_unsupported_features(key, value, match):
    with pytest.raises(NotImplementedError, match=match):
        hunyuan.HunyuanConfig({**CONFIG, key: value})


@pytest.mark.parametrize(
    ("problem", "exc", "match"),
    [
        ("untied", NotImplementedError, "tied BF16"),
        ("head_format", NotImplementedError, "tied BF16"),
        ("qkv_formats", NotImplementedError, "same format"),
        ("shape", ExportError, "shape"),
        ("dtype", ExportError, "dtype"),
        ("missing", ExportError, "no tensor"),
        ("length", ValueError, "max_seq"),
        ("memory", MemoryError, "DRAM allocation"),
        ("wide_rows", NotImplementedError, "hidden_size 5120 requires Blackhole"),
    ],
)
def test_load_refuses_before_packing(tmp_path, fake_device, problem, exc, match):
    dev, _, memory = fake_device
    changes = {}
    name = "model.layers.1.self_attn.k_proj.weight"
    if problem == "shape":
        changes[name] = torch.ones(32, 128, dtype=torch.bfloat16)
    if problem == "dtype":
        changes[name] = torch.ones(64, 128)
    root, _, _ = checkpoint(tmp_path / "checkpoint", declared=True, changes=changes)
    ex = Export(root)
    if problem == "untied":
        ex.config["tie_word_embeddings"] = False
    if problem == "head_format":
        ex.manifest["lm_head"] = "bfp8"
    if problem == "qkv_formats":
        ex.formats[1, "self_attn.k_proj"] = "bfp4"
    if problem == "missing":
        del ex.weight_map[name]
    if problem == "memory":
        memory.total_bytes_free_per_bank = 1
    if problem == "wide_rows":
        ex.config["hidden_size"] = 5120

    with pytest.raises(exc, match=match):
        load(ex, dev, max_seq=2080 if problem == "length" else 32, head=False)
    ops.matrix.assert_not_called()
    qwen3.HfRope.assert_not_called()


@pytest.mark.parametrize("legacy", [False, True])
def test_ntk_host_tables_match_transformers(legacy):
    hf = pytest.importorskip("transformers.models.hunyuan_v1_dense.modeling_hunyuan_v1_dense")
    cfg = {**CONFIG, "head_dim": 128, "attention_head_dim": 128}
    rope = {
        **cfg["rope_parameters"],
        "factor": 2.0,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 3.0,
        "mscale_all_dim": 2.0,
    }
    if legacy:
        del cfg["rope_parameters"]
        cfg["rope_theta"] = rope.pop("rope_theta")
        rope["type"] = rope.pop("rope_type")
        cfg["rope_scaling"] = rope
    else:
        cfg["rope_parameters"] = rope
    runner = hunyuan.HunyuanConfig(cfg)
    ref = hf.HunYuanDenseV1RotaryEmbedding(hf.HunYuanDenseV1Config(**cfg))
    inv = runner.inv_freq()
    torch.testing.assert_close(inv, ref.inv_freq, rtol=0, atol=0)
    assert ref.attention_scaling == 1.0
    positions = torch.tensor([0, 31, 32, 257, 2047])
    actual = tables(runner.head_dim, cfg["max_position_embeddings"], runner.theta, inv=inv)
    expected = ref(torch.empty((), dtype=torch.float32), positions[None, :])
    for actual_table, expected_rows in zip(actual, expected):
        torch.testing.assert_close(actual_table[positions], expected_rows[0], rtol=0, atol=0)


@pytest.mark.parametrize("decode", [False, True])
def test_nonuniform_head_norm_after_rotation(monkeypatch, decode):
    cfg = hunyuan.HunyuanConfig(CONFIG)
    cos, sin = (x[7] for x in tables(cfg.head_dim, 8, cfg.theta, cfg.inv_freq()))

    def rotate(x, c, s, *, is_decode_mode):
        assert is_decode_mode is decode
        a, b = x.chunk(2, dim=-1)
        return x * c + torch.cat((-b, a), dim=-1) * s

    def norm(x, gamma, is_decode_mode):
        assert is_decode_mode is decode
        return x * gamma * (x.square().mean(-1, keepdim=True) + cfg.eps).rsqrt()

    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        SimpleNamespace(experimental=SimpleNamespace(rotary_embedding_hf=rotate)),
    )
    layer = object.__new__(hunyuan.HunyuanLayer)
    layer.model = SimpleNamespace(cfg=cfg)
    layer.q_norm = torch.linspace(0.5, 1.5, cfg.head_dim)
    layer.k_norm = layer.q_norm.flip(0)
    layer._head_norm = norm
    x = torch.arange(1.0, cfg.head_dim + 1)
    for got, z, gamma in zip(
        layer._rotate_qk(x, x.flip(0), cos, sin, decode),
        (x, x.flip(0)),
        (layer.q_norm, layer.k_norm),
    ):
        torch.testing.assert_close(
            got, norm(rotate(z, cos, sin, is_decode_mode=decode), gamma, decode)
        )
        assert not torch.allclose(
            got, rotate(norm(z, gamma, decode), cos, sin, is_decode_mode=decode)
        )


def test_hunyuan_fp32_residual_accumulation_and_norm(monkeypatch):
    class FakeTensor:
        def __init__(self, data, dtype, *, layout="TILE", sharded=False):
            self.data = data.to(torch.float32 if dtype == "fp32" else torch.bfloat16)
            self.dtype = dtype
            self.layout = layout
            self._sharded = sharded
            self.shape = tuple(self.data.shape)
            self.freed = False

        def is_sharded(self):
            return self._sharded

    def typecast(t, dtype, *, memory_config=None):
        assert not t.freed
        return FakeTensor(t.data, dtype, layout=t.layout, sharded=t._sharded)

    def add(a, b, *, memory_config=None):
        assert not a.freed and not b.freed
        assert a.dtype == b.dtype == "fp32"
        return FakeTensor(a.data + b.data, "fp32")

    def deallocate(t):
        t.freed = True

    fake_ttnn = SimpleNamespace(
        float32="fp32",
        bfloat16="bf16",
        TILE_LAYOUT="TILE",
        DRAM_MEMORY_CONFIG="DRAM",
        L1_MEMORY_CONFIG="L1",
        typecast=typecast,
        add=add,
        deallocate=deallocate,
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    monkeypatch.setattr(kernels, "enabled", lambda: False)
    monkeypatch.setattr(ops, "fidelity_for", lambda fmt: "hifi4")
    monkeypatch.setattr(ops, "scale", lambda t, m: t)
    monkeypatch.setattr(ops, "rows", lambda t, n: t)
    monkeypatch.setattr(ops, "linear", lambda o, w, fid: FakeTensor(o.data, "bf16"))

    norm_inputs = []

    def fake_rms_norm(x, w, eps, mc=None):
        assert not x.freed and x.dtype == "bf16"
        norm_inputs.append((x, w, eps))
        return FakeTensor(x.data * 0.5, "bf16")

    monkeypatch.setattr(ops, "rms_norm", fake_rms_norm)

    layer = object.__new__(hunyuan.HunyuanLayer)
    layer.model = SimpleNamespace(cfg=SimpleNamespace(eps=1e-5, residual_multiplier=1.0))
    layer.attn_norm = "attn_w"
    layer.mlp_norm = "mlp_w"
    layer.wo = "wo"
    layer.o_fmt = "bfp8"
    layer.attn_scale = None
    layer.mlp_scale = None
    layer.mlp = lambda h: FakeTensor(torch.full_like(h.data, 2**-10), "bf16")

    x0 = FakeTensor(torch.ones((1, 1, 1, 32)), "bf16")
    o0 = FakeTensor(torch.full((1, 1, 1, 32), 2**-10), "bf16")
    out0 = layer._rest(x0, o0, next_norm="ignored")
    assert out0.dtype == "fp32" and not out0.freed
    assert x0.freed and o0.freed
    # Two small updates (each below BF16's 1.0 ULP = 2^-7) survive in FP32.
    torch.testing.assert_close(out0.data, torch.full((1, 1, 1, 32), 1.0 + 2**-9), rtol=0, atol=0)
    assert len(norm_inputs) == 1 and norm_inputs[0][0].freed and norm_inputs[0][1] == "mlp_w"

    h_in = layer._input_norm(out0)
    assert h_in.dtype == "bf16" and not out0.freed
    assert norm_inputs[-1][0].freed and norm_inputs[-1][1] == "attn_w"

    model = object.__new__(hunyuan.Hunyuan)
    model.cfg = layer.model.cfg
    model.final_norm = "final_w"
    h_fin = model._norm_final(out0)
    assert h_fin.dtype == "bf16" and not out0.freed
    assert norm_inputs[-1][0].freed and norm_inputs[-1][1] == "final_w"

    # With kernels enabled, single-row FP32 norms dispatch directly to fast_rmsnorm.
    fast_calls = []
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(
        kernels,
        "fast_rmsnorm_mod",
        lambda: SimpleNamespace(
            rms_norm=lambda x, w, eps, memory_config=None: (
                fast_calls.append((x.dtype, w, eps, memory_config)) or FakeTensor(x.data, "bf16")
            )
        ),
    )
    h_fast = model._norm_final(out0)
    assert h_fast.dtype == "bf16" and not out0.freed
    assert fast_calls == [("fp32", "final_w", 1e-5, "DRAM")]

    # With kernels enabled, single-row decode layer norms and residuals stay in L1.
    h_in_l1 = layer._input_norm(out0)
    assert h_in_l1.dtype == "bf16" and not out0.freed
    assert fast_calls[-1] == ("fp32", "attn_w", 1e-5, "L1")
    lin_mcs = []
    mlp_mcs = []
    monkeypatch.setattr(
        ops,
        "linear",
        lambda o, w, fid, mc=None: (lin_mcs.append(mc) or FakeTensor(o.data, "bf16")),
    )
    layer.mlp = lambda h, mc=None: (
        mlp_mcs.append(mc) or FakeTensor(torch.full_like(h.data, 2**-10), "bf16")
    )
    x1 = FakeTensor(torch.ones((1, 1, 1, 32)), "bf16")
    o1 = FakeTensor(torch.full((1, 1, 1, 32), 2**-10), "bf16")
    out1 = layer._rest(x1, o1, next_norm="ignored")
    assert out1.dtype == "fp32" and not out1.freed
    assert lin_mcs == ["L1"] and mlp_mcs == ["L1"]
    assert fast_calls[-1] == ("fp32", "mlp_w", 1e-5, "L1")
    torch.testing.assert_close(out1.data, torch.full((1, 1, 1, 32), 1.0 + 2**-9), rtol=0, atol=0)


@pytest.mark.parametrize("small", [True, False], ids=["1.8B", "7B"])
def test_chat_text_ids_and_stops_match_transformers(tmp_path, small):
    hf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    user = {"role": "user", "content": "Translate hello"}
    system = {"role": "system", "content": "Use French"}
    empty = {"role": "system", "content": ""}
    answer = {"role": "assistant", "content": "Bonjour"}
    again = {"role": "user", "content": "Now German"}
    if small:
        start, stop, pad = (
            "<｜hy_begin▁of▁sentence｜>",
            "<｜hy_place▁holder▁no▁2｜>",
            "<｜hy_▁pad▁｜>",
        )
        hu, ha, hs = "<｜hy_User｜>", "<｜hy_Assistant｜>", "<｜hy_place▁holder▁no▁3｜>"
        markers = {start: 120000, stop: 120020, pad: 120002, hu: 120006, ha: 120007, hs: 120021}
        template = (
            "{{ bos_token }}{% for m in messages %}"
            "{% if m.role == 'system' and loop.first %}{{ m.content }}"
            + hs
            + "{% elif m.role == 'user' %}"
            + hu
            + "{{ m.content }}"
            "{% elif m.role == 'assistant' %}" + ha + "{{ m.content }}{{ eos_token }}"
            "{% endif %}{% endfor %}{% if add_generation_prompt %}" + ha + "{% endif %}"
        )
        stopped = 120020
        one = hu + user["content"]
        with_system = start + system["content"] + hs + one
        expected = (
            start + one + ha,
            with_system + ha,
            start + hs + one + ha,
            with_system + ha + answer["content"] + stop + hu + again["content"] + ha,
        )
    else:
        start, stop, pad = "<|startoftext|>", "<|eos|>", "<|pad|>"
        hs, hu, second_stop = "<|extra_4|>", "<|extra_0|>", "<|extra_5|>"
        markers = {
            start: 127958,
            stop: 127960,
            pad: 127961,
            hs: 127966,
            hu: 127962,
            second_stop: 127967,
        }
        template = (
            "{% for m in messages %}"
            "{% if m.role == 'system' and loop.first and m.content %}{{ bos_token }}{{ m.content }}"
            + hs
            + "{% elif m.role == 'user' %}"
            "{% if loop.index0 != 1 or not messages[0].content %}{{ bos_token }}{% endif %}"
            "{{ m.content }}"
            + hu
            + "{% elif m.role == 'assistant' %}{{ m.content }}{{ eos_token }}"
            "{% endif %}{% endfor %}"
        )
        stopped = [127960, 127967]
        one = user["content"] + hu
        with_system = start + system["content"] + hs + one
        expected = (
            start + one,
            with_system,
            start + one,
            with_system + answer["content"] + stop + start + again["content"] + hu,
        )

    vocab = {
        f"unused_{id}": id for id in range(max(markers.values()) + 1) if id not in markers.values()
    }
    vocab.update(markers)
    vocab["[UNK]"] = vocab.pop("unused_0")
    words = ("Translate", "hello", "Use", "French", "Bonjour", "Now", "German")
    for token_id, word in enumerate(words, 1):
        vocab[word] = vocab.pop(f"unused_{token_id}")
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(list(markers))
    tok.save(str(tmp_path / "tokenizer.json"))
    cfg = {"bos_token": start, "eos_token": stop, "pad_token": pad}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(cfg))
    (tmp_path / "chat_template.jinja").write_text(template)
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": stopped}))
    export = SimpleNamespace(root=tmp_path, text_config={"eos_token_id": markers[stop]})
    reference = hf.PreTrainedTokenizerFast(tokenizer_object=tok, chat_template=template, **cfg)
    tok = generate.tokenizer(export)
    prompts = ([user], [system, user], [empty, user], [system, user, answer, again])
    for messages, want in zip(prompts, expected):
        rendered = generate.chat_prompt(export, messages)
        assert (
            rendered
            == want
            == reference.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
        ids = tok.encode(rendered, add_special_tokens=False).ids
        assert ids == reference.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        assert ids[0] == markers[start]
    assert generate.template_bos(export, tok) == [markers[start]]
    assert pcc.prompt_tokens(export, 2)[0] == markers[start]
    assert tok.token_to_id(pad) == (120002 if small else 127961)
    assert generate.stop_ids(export) == ({120020} if small else {127960, 127967})


@pytest.mark.device
@pytest.mark.parametrize("dense_reader", [False, True])
def test_device_fused_weights_and_odd_vocab(tmp_path, device, dense_reader):
    import ttnn

    if dense_reader and not kernels.enable():
        pytest.skip("TENSIX_KERNELS names no dense-reader checkout")
    try:
        root, stored, _ = checkpoint(tmp_path / "checkpoint")
        model = load(Export(root), device, max_seq=32, layers=[0])
        layer = model.layers[0]
        packed = layer.wqkv.t if dense_reader else layer.wqkv
        want = torch.cat([stored[f"model.layers.0.self_attn.{x}_proj.weight"] for x in "qkv"]).T
        torch.testing.assert_close(
            weights.unpack(packed).reshape(want.shape), want.float(), atol=0, rtol=0
        )
        for packed, name in (
            (layer.attn_norm, "model.layers.0.input_layernorm.weight"),
            (layer.mlp_norm, "model.layers.0.post_attention_layernorm.weight"),
            (layer.q_norm, "model.layers.0.self_attn.query_layernorm.weight"),
            (layer.k_norm, "model.layers.0.self_attn.key_layernorm.weight"),
            (model.final_norm, "model.norm.weight"),
        ):
            assert torch.equal(ttnn.to_torch(packed).flatten(), stored[name])
        w = stored["model.embed_tokens.weight"]
        assert torch.equal(ttnn.to_torch(model.embedding), w)
        assert torch.equal(ttnn.to_torch(model.head), w.T)
        h = ttnn.ones(
            [1, 1, 1, CONFIG["hidden_size"]],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )
        assert model.greedy_normed(h, 1) == [32]  # all real logits are negative
    finally:
        kernels.disable()


@pytest.mark.parametrize("fmt", ["bfp4", "bfp8"])
def test_hy_mt3_prefill_dispatch(monkeypatch, fmt):
    """Send all 512 rows of each projection to the launcher's own blocking planner."""
    calls = []
    t = SimpleNamespace(
        bfloat4_b="bfp4",
        bfloat8_b="bfp8",
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        DRAM_MEMORY_CONFIG="dram",
        deallocate=lambda x: None,
        reshape=lambda x, shape, padded: x.reshape(shape),
        add=torch.add,
        typecast=lambda x, dtype: x.to(dtype),
    )

    def pack(dev, w, dtype, glu_up=None):
        assert dtype == fmt
        if glu_up is not None:
            assert glu_up.shape == w.shape
        return {"w": w, "glu": glu_up is not None}

    def dispatch(x, packed, *, fidelity, memory_config, glu_act=None, **kw):
        n, k = packed["w"].shape
        assert x.shape == (1, 1, 512, k)
        assert memory_config == "dram" and fidelity == "hifi4"
        assert packed["glu"] == (glu_act == 0)
        assert "cpb" not in kw and "prefill_cpb" not in kw
        calls.append((k, n, packed["glu"]))
        return x.new_empty(1, 1, 512, n)

    launcher = SimpleNamespace(pack_weight=pack, matmul=dispatch)
    monkeypatch.setitem(sys.modules, "ttnn", t)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(kernels, "fast_linear_mod", lambda: launcher)
    monkeypatch.setattr(ops, "rms_norm", lambda x, w, eps: x)
    monkeypatch.setattr(ops, "split_qkv", lambda x, h, kv: x.split((2048, 512, 512), dim=-1))
    monkeypatch.setattr(ops, "join_heads", lambda x: x)
    layer = hunyuan.HunyuanLayer.__new__(hunyuan.HunyuanLayer)
    layer.model = SimpleNamespace(
        cfg=SimpleNamespace(heads=16, kv_heads=4, eps=1e-6, residual_multiplier=1.0)
    )
    layer.attn_norm = layer.mlp_norm = layer.attn_scale = layer.mlp_scale = None
    layer._rotate_qk = lambda q, k, *args: (q, k)
    layer._prefill_attention = lambda q, k, v: q
    layer.qkv_fmt = layer.o_fmt = fmt
    dev = object()
    with torch.device("meta"):
        layer.wqkv = ops.matrix(dev, torch.empty(3072, 2048), fmt)
        layer.wo = ops.matrix(dev, torch.empty(2048, 2048), fmt)
        layer.mlp = ops.SwiGLU(
            dev,
            torch.empty(6144, 2048),
            torch.empty(6144, 2048),
            torch.empty(2048, 6144),
            (fmt,) * 3,
        )
        x = torch.empty(1, 1, 512, 2048, dtype=torch.bfloat16)
        assert layer.prefill(x, None, None).shape == x.shape
    assert calls == [
        (2048, 3072, False),
        (2048, 2048, False),
        (2048, 6144, True),
        (6144, 2048, False),
    ]
