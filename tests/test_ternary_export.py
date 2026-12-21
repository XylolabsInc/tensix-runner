# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for ternary (tq2) export loading, grouped int8 decoding, and fidelity defaults."""

import json

import pytest

from tensix_runner import export as exp
from tensix_runner import ops


def _pack_trits(trits):
    import torch

    codes = torch.where(trits > 0, 1, torch.where(trits < 0, 3, 0)).to(torch.uint8)
    n, k = codes.shape
    c4 = codes.reshape(n, k // 4, 4)
    return (c4[..., 0] | (c4[..., 1] << 2) | (c4[..., 2] << 4) | (c4[..., 3] << 6)).contiguous()


def _write_ternary_dir(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")

    cfg = {
        "model_type": "qwen3_5",
        "hidden_size": 32,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "vocab_size": 64,
        "tie_word_embeddings": False,
        "layer_types": ["full_attention"],
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))

    trits = torch.tensor(
        [[-1, 0, 1, -1] * 8 for _ in range(32)],
        dtype=torch.int8,
    )
    scales = torch.full((32, 1), 0.25, dtype=torch.float16)
    emb_q = torch.arange(-16, 16, dtype=torch.int8).repeat(64, 1)
    emb_s = torch.full((64, 1), 0.125, dtype=torch.float16)

    tensors = {
        "model.embed_tokens.weight.int8": emb_q,
        "model.embed_tokens.weight.scale": emb_s,
        "lm_head.weight.int8": emb_q,
        "lm_head.weight.scale": emb_s,
        "model.layers.0.self_attn.q_proj.weight.trits": _pack_trits(trits),
        "model.layers.0.self_attn.q_proj.weight.scale": scales,
        "model.layers.0.self_attn.k_proj.weight.trits": _pack_trits(trits),
        "model.layers.0.self_attn.k_proj.weight.scale": scales,
        "model.layers.0.self_attn.v_proj.weight.trits": _pack_trits(trits),
        "model.layers.0.self_attn.v_proj.weight.scale": scales,
        "model.layers.0.self_attn.o_proj.weight.trits": _pack_trits(trits),
        "model.layers.0.self_attn.o_proj.weight.scale": scales,
        "model.layers.0.mlp.gate_proj.weight.trits": _pack_trits(trits),
        "model.layers.0.mlp.gate_proj.weight.scale": scales,
        "model.layers.0.mlp.up_proj.weight.trits": _pack_trits(trits),
        "model.layers.0.mlp.up_proj.weight.scale": scales,
        "model.layers.0.mlp.down_proj.weight.trits": _pack_trits(trits),
        "model.layers.0.mlp.down_proj.weight.scale": scales,
        "model.layers.0.input_layernorm.weight": torch.zeros(32, dtype=torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.zeros(32, dtype=torch.bfloat16),
        "model.norm.weight": torch.zeros(32, dtype=torch.bfloat16),
    }
    st.save_file({k: v.clone() for k, v in tensors.items()}, str(tmp_path / "model.safetensors"))

    manifest = {
        "format": "ternary",
        "ternary": {"group_size": 32, "fmt": "bfp2c", "hadamard_block": 1024},
        "layers": {
            "0": {
                "self_attn.q_proj": {"format": "tq2"},
                "self_attn.k_proj": {"format": "tq2"},
                "self_attn.v_proj": {"format": "tq2"},
                "self_attn.o_proj": {"format": "tq2"},
                "mlp.gate_proj": {"format": "tq2"},
                "mlp.up_proj": {"format": "tq2"},
                "mlp.down_proj": {"format": "tq2"},
            }
        },
        "head": {"format": "bfp8"},
        "embed": {"format": "bfp8"},
    }
    (tmp_path / "quant4.json").write_text(json.dumps(manifest))
    return trits, scales, emb_q, emb_s


def test_ternary_export_roundtrip_and_grouped_int8(tmp_path):
    torch = pytest.importorskip("torch")
    trits, scales, emb_q, emb_s = _write_ternary_dir(tmp_path)

    ex = exp.Export(tmp_path)
    assert ex.is_ternary is True
    assert ex.ternary_config["group_size"] == 32
    assert ex.formats[(0, "self_attn.q_proj")] == "tq2"
    assert ex.head_name == "lm_head.weight"

    got_t, got_s = ex.get_ternary("model.layers.0.self_attn.q_proj.weight")
    assert torch.equal(got_t, trits)
    assert torch.equal(got_s, scales)

    deq = ex.get("model.layers.0.self_attn.q_proj.weight")
    expected = (trits.float() * 0.25).to(torch.bfloat16)
    assert torch.equal(deq, expected)

    emb = ex.get("model.embed_tokens.weight")
    expected_emb = (emb_q.float() * emb_s.float()).to(torch.bfloat16)
    assert torch.equal(emb, expected_emb)


def test_non_ternary_rejects_tq2(tmp_path):
    _write_ternary_dir(tmp_path)
    manifest = json.loads((tmp_path / "quant4.json").read_text())
    manifest["format"] = "bfp4"
    (tmp_path / "quant4.json").write_text(json.dumps(manifest))

    with pytest.raises(exp.ExportError):
        exp.Export(tmp_path)


def test_tq2_fidelity_defaults_hifi2_and_honors_env(monkeypatch):
    monkeypatch.delenv("TENSIX_TERNARY_FIDELITY", raising=False)
    assert ops.fidelity_for("tq2") == "hifi2"
    assert ops.fidelity_for("bfp8") == "hifi4"
    monkeypatch.setenv("TENSIX_TERNARY_FIDELITY", "hifi4")
    assert ops.fidelity_for("tq2") == "hifi4"


def test_qwen35_layer_takes_the_ternary_mlp_on_one_chip(monkeypatch):
    """A tq2 MLP on one chip builds SwiGLU.ternary; the check reads the model's tp_chips (the
    model has no tp attribute, so reading one raised AttributeError for every tq2 export)."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from tensix_runner import kernels, ops
    from tensix_runner.models import qwen35

    monkeypatch.setattr(qwen35, "GatedAttention", MagicMock(name="GatedAttention"))
    monkeypatch.setattr(kernels, "ternary_mod", lambda: object())
    ternary = MagicMock(name="SwiGLU.ternary")
    monkeypatch.setattr(ops.SwiGLU, "ternary", ternary)
    formats = {(0, f"mlp.{n}_proj"): "tq2" for n in ("gate", "up", "down")}
    export = SimpleNamespace(
        prefix="model.",
        formats=formats,
        get=lambda name: name,
        get_ternary=lambda name: name,
        ternary_config={"group_size": 32, "fmt": "bfp2c", "hadamard_block": 1024},
    )
    model = SimpleNamespace(
        export=export,
        device=None,
        cfg=SimpleNamespace(types=[qwen35.ATTN], moe=False),
        offset_norm=lambda w: w,
        tp_chips=1,
    )
    layer = qwen35.Qwen35Layer(model, 0)
    assert layer.mlp is ternary.return_value
    assert ternary.call_args.kwargs == {"g": 32, "fmt": "bfp2c", "hadamard_block": 1024}
