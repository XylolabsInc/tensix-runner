# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Phi-4 export loading, fixed LongRoPE, and DRAM budgets for the Llama decoder."""

import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.request import urlopen

import pytest
import torch

from tensix_runner import generate, ops, pcc, rope, weights
from tensix_runner.export import Export, ExportError
from tensix_runner.models import llama_memory, load, qwen3
from tensix_runner.models.llama_memory import LlamaMemory

MODELS = {
    # (maximum context, theta, stock weight bytes before bank padding)
    "phi-4": (16384, 250000, 11584471040),
    "Phi-4-reasoning": (32768, 500000, 11060183040),
    "Phi-4-reasoning-plus": (32768, 500000, 11060183040),
    "Phi-4-mini-instruct": (131072, 10000.0, 4685758464),
    "Phi-4-mini-reasoning": (131072, 10000.0, 4685758464),
}
MINIS = ("Phi-4-mini-instruct", "Phi-4-mini-reasoning")


def phi_config(name):
    """The Phi-4 layouts with representative LongRoPE lists ending in the exported 1e30 tail."""
    limit, theta, _ = MODELS[name]
    mini = name in MINIS
    parameters = {"rope_type": "default", "rope_theta": theta, "partial_rotary_factor": 1.0}
    if mini:
        short, long = 1.0491397291363098, 1.173274646909616
        if name == "Phi-4-mini-reasoning":
            short = long
        parameters = {
            "rope_type": "longrope",
            "rope_theta": theta,
            "original_max_position_embeddings": 4096,
            "attention_factor": 1.0,
            "short_factor": [short**i for i in range(48)] + [1e30] * 16,
            "long_factor": [long**i for i in range(48)] + [1e30] * 16,
        }
    return {
        "model_type": "llama",
        "hidden_size": 3072 if mini else 5120,
        "intermediate_size": 8192 if mini else 17920,
        "num_hidden_layers": 32 if mini else 40,
        "num_attention_heads": 24 if mini else 40,
        "num_key_value_heads": 8 if mini else 10,
        "head_dim": 128,
        "vocab_size": 200064 if mini else 100352,
        "max_position_embeddings": limit,
        "tie_word_embeddings": mini,
        "rms_norm_eps": 1e-5,
        "rope_parameters": parameters,
    }


def phi_export(root, name):
    """An index and manifest with the real layer and head names, without the shards."""
    config = phi_config(name)
    attn, down = ("bfp4", "bfp8") if name == "phi-4" else ("bfp8", "bfp4")
    formats = {
        **{f"self_attn.{p}_proj": attn for p in "qkvo"},
        "mlp.gate_proj": "bfp4",
        "mlp.up_proj": "bfp4",
        "mlp.down_proj": down,
    }
    layer_formats = {p: {"format": fmt, "online": False} for p, fmt in formats.items()}
    manifest = {
        "layers": dict.fromkeys(map(str, range(config["num_hidden_layers"])), layer_formats),
        "lm_head": "bf16",
    }
    if name == "phi-4":
        manifest["lm_head_tensor"] = "lm_head.weight"
    tensors = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    for i in range(config["num_hidden_layers"]):
        tensors.extend(
            f"model.layers.{i}.{p}.weight"
            for p in (*formats, "input_layernorm", "post_attention_layernorm")
        )
    (root / "config.json").write_text(json.dumps(config))
    (root / "quant4.json").write_text(json.dumps(manifest))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )
    return Export(root)


@pytest.mark.parametrize("name", MODELS)
def test_phi4_loads_through_llama(tmp_path, name, monkeypatch):
    ex = phi_export(tmp_path, name)
    width, head_dim = ex.config["hidden_size"], ex.config["head_dim"]
    kv = ex.config["num_key_value_heads"] * head_dim
    intermediate = ex.config["intermediate_size"]
    tensors = {
        ex.name(0, f"self_attn.{p}_proj"): torch.empty(out, width, device="meta")
        for p, out in zip("qkvo", (width, kv, kv, width))
    }
    tensors.update(
        {
            ex.name(0, "mlp.gate_proj"): torch.empty(intermediate, width, device="meta"),
            ex.name(0, "mlp.up_proj"): torch.empty(intermediate, width, device="meta"),
            ex.name(0, "mlp.down_proj"): torch.empty(width, intermediate, device="meta"),
            ex.name(0, "input_layernorm"): torch.ones(width),
            ex.name(0, "post_attention_layernorm"): torch.ones(width),
            "model.norm.weight": torch.ones(width),
            ex.embed_name: torch.zeros(2, width),
            "lm_head.weight": torch.ones(2, width),
        }
    )
    monkeypatch.setattr(ex, "get", tensors.__getitem__)
    ttnn = MagicMock()
    ttnn.device.get_dram_alignment.return_value = 64
    ttnn.get_memory_view.return_value = SimpleNamespace(
        total_bytes_free_per_bank=1 << 32, largest_contiguous_bytes_free_per_bank=1 << 32
    )
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(
        llama_memory, "info", lambda dev: SimpleNamespace(arch="blackhole", dram_banks=8)
    )
    rope_init = MagicMock()
    monkeypatch.setattr(qwen3, "HfRope", rope_init)
    monkeypatch.setattr(ops, "matrix", lambda dev, w, fmt, kernel=True: (w.T, fmt))
    dev = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=1, y=1))
    model = load(ex, dev, max_seq=4128, layers=[0])

    assert not model.cfg.qk_norm
    assert model.layers[0].wqkv[0].shape == (width, width + 2 * kv)
    assert model.layers[0].wqkv[1] == ("bfp4" if name == "phi-4" else "bfp8")
    assert model.layers[0].mlp.down[1] == ("bfp8" if name == "phi-4" else "bfp4")
    assert ex.head_name == "lm_head.weight"
    assert torch.equal(model.head[0], tensors["lm_head.weight"].T)
    assert model.head[1] == "bf16"
    assert rope_init.call_count == 1
    assert rope_init.call_args.args == (dev, 128, 4128, MODELS[name][1])
    assert rope_init.call_args.kwargs["amplitude"] == 1.0
    assert torch.equal(rope_init.call_args.kwargs["inv"], model.cfg.inv_freq(4128))


@pytest.mark.parametrize("name", MODELS)
def test_phi4_capacity_math(tmp_path, name):
    ex = phi_export(tmp_path, name)
    c = qwen3.Config(ex.text_config, llama=True)
    n, d, s = c.layers, c.head_dim, 2048
    full = LlamaMemory(c, s, n, True, banks=1, alignment=1)
    total = sum(full.weight_buffers(ex, range(n)))
    assert total == MODELS[name][2]
    assert sum(full.context_buffers(s)) == (4 * n * c.kv_heads * d + 8 * d) * s + n * s // 8
    selected = LlamaMemory(c, s, 2, False, banks=1, alignment=1)
    two_layers = sum(selected.weight_buffers(ex, [0, n - 1]))
    assert (total - 4 * c.vocab * c.dim - 64 * c.dim) * 2 == two_layers * n
    assert sum(selected.context_buffers(s)) == (8 * c.kv_heads * d + 8 * d) * s + s // 4
    padded = LlamaMemory(c, s, 2, False, banks=7, alignment=128)
    assert sum(padded.weight_buffers(ex, [0, n - 1])) * 7 > two_layers
    with pytest.raises(ValueError, match=r"max_seq 2048.*requires \d+ bytes, \d+ bytes available"):
        padded.check_context(2049)


def test_dram_checks_total_and_contiguous_space(tmp_path, monkeypatch):
    ex = phi_export(tmp_path, MINIS[0])
    cfg = qwen3.Config(ex.config, llama=True)
    planner = LlamaMemory(cfg, 4128, 1, False, banks=8, alignment=64)
    ttnn = MagicMock()
    view = ttnn.get_memory_view.return_value
    view.total_bytes_free_per_bank = 2**32
    view.largest_contiguous_bytes_free_per_bank = 2**32
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    planner.check_load(None, ex, [0])
    view.largest_contiguous_bytes_free_per_bank = 64
    with pytest.raises(ValueError, match=r"load at max_seq 4128.*64 contiguous bytes available"):
        planner.check_load(None, ex, [0])
    view.total_bytes_free_per_bank = 1024
    view.largest_contiguous_bytes_free_per_bank = 1024
    with pytest.raises(ValueError, match=r"prefill of 33 positions.*8192 bytes available"):
        planner.check_prefill(None, 33)
    ttnn.get_memory_view.assert_called_with(None, ttnn.BufferType.DRAM)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("max_seq", [4096, 4128])
def test_phi4_frequencies_and_tables_against_transformers(name, max_seq):
    hf = pytest.importorskip("transformers.models.llama.modeling_llama")
    tc = phi_config(name)
    c = qwen3.Config(tc, llama=True)
    overrides = pcc.reference_overrides(
        SimpleNamespace(
            cfg=c,
            max_seq=max_seq,
            export=SimpleNamespace(
                tied=name in MINIS, head_name="lm_head.weight", embed_name="emb"
            ),
        )
    )
    ref = hf.LlamaRotaryEmbedding(hf.LlamaConfig(**{**tc, **(overrides or {})}))
    if name in MINIS:
        parameters = overrides["rope_parameters"]
        expected = tc["rope_parameters"]["short_factor" if max_seq == 4096 else "long_factor"]
        assert parameters["short_factor"] == parameters["long_factor"] == expected
        assert parameters["short_factor"] is not expected
        assert overrides["tie_word_embeddings"] is False
    f = c.inv_freq(max_seq)
    torch.testing.assert_close(f, ref.inv_freq, atol=0, rtol=0)
    assert c.rope_gain == ref.attention_scaling
    # Probe both ends of the original context and the first and last extended positions.
    positions = [0, 1, 4095] if max_seq == 4096 else [0, 1, 4095, 4096, 4127]
    reference = ref(torch.empty(1, dtype=torch.bfloat16), torch.tensor([positions]))
    tables = rope.tables(c.head_dim, max_seq, c.theta, f, gain=c.rope_gain)
    for got, want in zip(tables, reference):
        torch.testing.assert_close(got[positions].bfloat16(), want[0], atol=0, rtol=0)
    if name in MINIS:
        cos, sin = tables
        for tail in (slice(48, 64), slice(112, 128)):
            assert (cos[positions, tail].bfloat16() == 1).all()
            assert sin[positions, tail].abs().max() < 1e-24


@pytest.mark.parametrize(
    "parameters", [{"attention_factor": 1.25}, {"factor": 8}, {}, {"factor": 1}]
)
def test_longrope_gain_against_transformers(parameters, monkeypatch):
    hf = pytest.importorskip("transformers.models.llama.modeling_llama")
    tc = phi_config(MINIS[0])
    tc["rope_parameters"].pop("attention_factor")
    tc["rope_parameters"].update(parameters)
    c = qwen3.Config(tc, llama=True)
    ref = hf.LlamaRotaryEmbedding(hf.LlamaConfig(**tc))
    assert c.rope_gain == pytest.approx(ref.attention_scaling)
    ttnn = MagicMock()
    ttnn.as_tensor.side_effect = lambda tensor, **kwargs: tensor
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    uploaded = rope.HfRope(None, c.head_dim, 32, c.theta, inv=c.inv_freq(32), amplitude=c.rope_gain)
    want_cos, want_sin = ref(torch.empty(1, dtype=torch.bfloat16), torch.arange(32)[None])
    for tile, rows, want in (
        (uploaded.cos_tile, uploaded.cos_rows, want_cos),
        (uploaded.sin_tile, uploaded.sin_rows, want_sin),
    ):
        torch.testing.assert_close(tile, want[None], atol=0, rtol=0)
        torch.testing.assert_close(rows, want[0], atol=0, rtol=0)
    assert [call.kwargs["layout"] for call in ttnn.as_tensor.call_args_list] == [
        ttnn.TILE_LAYOUT,
        ttnn.TILE_LAYOUT,
        ttnn.ROW_MAJOR_LAYOUT,
        ttnn.ROW_MAJOR_LAYOUT,
    ]


def test_phi4_rope_parameter_precedence():
    tc = {
        **phi_config("phi-4"),
        "rope_scaling": {"rope_type": "dynamic", "rope_theta": 10.0},
        "rope_theta": 100.0,
    }
    assert qwen3.Config(tc, llama=True).theta == 250000
    del tc["rope_parameters"]["rope_theta"]
    assert qwen3.Config(tc, llama=True).theta == 10.0
    del tc["rope_scaling"]["rope_theta"]
    assert qwen3.Config(tc, llama=True).theta == 100.0


@pytest.mark.parametrize(
    "key, value",
    [
        ("short_factor", None),
        ("short_factor", [1.0] * 63),
        ("short_factor", [1.0] * 63 + [0]),
        ("long_factor", [1.0] * 63 + [math.inf]),
        ("long_factor", [1.0] * 63 + [math.nan]),
        ("long_factor", [1.0] * 63 + [True]),
        ("original_max_position_embeddings", 0),
        ("original_max_position_embeddings", 4096.0),
        ("original_max_position_embeddings", True),
        ("attention_factor", math.inf),
        ("attention_factor", 0),
        ("attention_factor", None),
        ("factor", -1),
    ],
)
def test_invalid_longrope_params(key, value):
    tc = phi_config(MINIS[0])
    tc["rope_parameters"][key] = value
    with pytest.raises(ValueError, match=key):
        qwen3.Config(tc, llama=True)


def test_longrope_gain_cannot_be_derived_at_original_length_one():
    tc = phi_config(MINIS[0])
    tc["rope_parameters"]["original_max_position_embeddings"] = 1
    del tc["rope_parameters"]["attention_factor"]
    with pytest.raises(ValueError, match="original_max_position_embeddings > 1"):
        qwen3.Config(tc, llama=True)


def test_phi4_refuses_bad_layouts_and_bounds(tmp_path, monkeypatch):
    ex = phi_export(tmp_path, "phi-4")
    monkeypatch.setitem(sys.modules, "ttnn", MagicMock())
    for max_seq in (-32, 0, 33, 16416):
        with pytest.raises(ValueError, match="max_seq"):
            load(ex, None, max_seq=max_seq, layers=[0], head=False)
    ex.config["rope_parameters"]["partial_rotary_factor"] = 0.75
    with pytest.raises(NotImplementedError, match="partial_rotary_factor"):
        load(ex, None, layers=[0], head=False)
    ex.config["rope_parameters"]["partial_rotary_factor"] = 1.0
    ex.formats[0, "self_attn.v_proj"] = "bfp8"
    with pytest.raises(NotImplementedError, match="different formats"):
        load(ex, None, layers=[0], head=False)
    ex.manifest["layers"]["0"]["self_attn.v_proj"]["online"] = True
    (ex.root / "quant4.json").write_text(json.dumps(ex.manifest))
    with pytest.raises(ExportError, match="online rotation"):
        Export(ex.root)


@pytest.mark.export
@pytest.mark.parametrize("name", MODELS)
def test_phi4_public_tokenizer(name, monkeypatch):
    """Compare the public tokenizer and template without downloading model weights."""
    if not os.environ.get("TENSIX_RUNNER_PHI4_HUB_TESTS"):
        pytest.skip("set TENSIX_RUNNER_PHI4_HUB_TESTS=1 for the public tokenizer checks")
    from tokenizers import AddedToken, Tokenizer

    transformers = pytest.importorskip("transformers")
    base = f"https://huggingface.co/Xylolabs/{name}-Tenstorrent-Tensix/resolve/main/bfp4"

    def read(file):
        with urlopen(f"{base}/{file}", timeout=60) as response:
            return response.read().decode("utf-8")

    root = Path(name) / "bfp4"
    files = {root / f: read(f) for f in ("tokenizer_config.json", "generation_config.json")}
    original_read, original_exists = Path.read_text, Path.exists
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *args, **kwargs: (
            files[path] if path in files else original_read(path, *args, **kwargs)
        ),
    )
    monkeypatch.setattr(Path, "exists", lambda path: path in files or original_exists(path))
    export = SimpleNamespace(root=root, config={}, text_config={})
    config = json.loads(files[root / "tokenizer_config.json"])
    config["added_tokens_decoder"] = {
        int(i): AddedToken(**token) for i, token in config["added_tokens_decoder"].items()
    }
    tokenizer_json = read("tokenizer.json")
    runner = Tokenizer.from_str(tokenizer_json)
    reference = transformers.PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(tokenizer_json), **config
    )
    messages = [
        {"role": "system", "content": " System text ", "tools": "a tool"},
        {"role": "user", "content": " Question\n"},
        {"role": "assistant", "content": "\nEarlier answer "},
        {"role": "user", "content": " Follow-up "},
    ]
    text = generate.chat_prompt(export, messages)
    assert text == reference.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    assert runner.encode(text, add_special_tokens=False).ids == reference.apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=True
    )
    assert "\nEarlier answer " in text
    assert generate.template_bos(export, runner) == []
    assert runner.encode("Raw prompt", add_special_tokens=False).ids == reference.encode(
        "Raw prompt", add_special_tokens=False
    )
    if name in MINIS:
        assert text.endswith("<|assistant|>")
        assert "<|tool|>a tool<|/tool|>" in text
        assert generate.stop_ids(export) == {200020, 199999}
    else:
        assert text.endswith("<|im_start|>assistant<|im_sep|>")
        assert generate.stop_ids(export) == ({100257, 100265} if name == "phi-4" else {100265})


@pytest.mark.device
@pytest.mark.export
def test_phi4_fused_qkv_readback(export_dir, device):
    ex = Export(export_dir)
    if ex.model_type != "llama" or not qwen3.Config(ex.text_config, llama=True).phi4:
        pytest.skip("requires a Phi-4 layout")
    layers = [0, ex.text_config["num_hidden_layers"] - 1]
    model = load(ex, device, max_seq=32, layers=layers, head=False)
    for i in layers:
        want = torch.cat([ex.get(ex.name(i, f"self_attn.{p}_proj")) for p in "qkv"]).T
        assert torch.equal(weights.unpack(model.layers[i].wqkv), want.float())
