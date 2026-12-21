# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Unit tests for the Muse Glimmer text decoder (Muse-Glimmer-30B and 1.5-30B)."""

import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from tensix_runner import kernels, ops, pcc
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, check_modes
from tensix_runner.models.muse_glimmer import FULL, SLIDING, Config, MuseGlimmerLayer


def _text_config(*, max_pos=1_048_576, pad_id=200018, layers=4):
    types_list = [SLIDING if (i + 1) % 4 else FULL for i in range(layers)]
    thetas = [500000.0 if t == SLIDING else 0 for t in types_list]
    return {
        "model_type": "muse_glimmer_text",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": layers,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "hidden_activation": "silu",
        "attention_bias": False,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.19611613513818404,
        "final_logit_softcapping": 20.0,
        "sliding_window": 2048,
        "max_position_embeddings": max_pos,
        "pad_token_id": pad_id,
        "vocab_size": 512,
        "layer_types": types_list,
        "layer_rope_theta": thetas,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    }


def test_config_v1_and_v15_variants():
    c10 = Config(_text_config(max_pos=131072, pad_id=None, layers=4))
    c15 = Config(_text_config(max_pos=1_048_576, pad_id=200018, layers=4))
    assert c10.pad_id == 0
    assert c15.pad_id == 200018
    assert c15.max_positions == 1_048_576
    assert c15.types == [SLIDING, SLIDING, SLIDING, FULL]
    assert c15.layer_rope_theta == [500000.0, 500000.0, 500000.0, 0.0]
    assert c15.eps == pytest.approx(1e-5)
    assert c15.post_norm_eps == pytest.approx(1e-8)
    assert c15.attention_scale == pytest.approx(3.87 / math.sqrt(64))
    assert c15.softcap == 20.0


def test_config_rejects_bad_lengths_and_options():
    bad = _text_config(layers=4)
    bad["layer_types"] = [SLIDING, FULL]
    with pytest.raises(ExportError, match="layer_types"):
        Config(bad)

    bad_act = _text_config(layers=4)
    bad_act["hidden_activation"] = "gelu"
    with pytest.raises(NotImplementedError, match="hidden_activation"):
        Config(bad_act)

    bad_theta = _text_config(layers=4)
    bad_theta["layer_rope_theta"] = [500000.0, 10000.0, 500000.0, 0.0]
    with pytest.raises(NotImplementedError, match="multiple nonzero RoPE"):
        Config(bad_theta)


def test_family_registration_and_modes():
    assert FAMILIES["muse_glimmer"] == "muse_glimmer"
    assert FAMILIES["muse_glimmer_text"] == "muse_glimmer"
    ex = SimpleNamespace(model_type="muse_glimmer_text")
    check_modes(ex, trace=True, speculative=False)
    with pytest.raises(NotImplementedError, match="speculative"):
        check_modes(ex, trace=False, speculative=True)


def test_export_reads_muse_glimmer_quant4(tmp_path: Path):
    tc = _text_config(layers=2)
    cfg = {"model_type": "muse_glimmer", "text_config": tc}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    projs = {
        "self_attn.q_proj": {"format": "bfp4", "online": False},
        "self_attn.k_proj": {"format": "bfp4", "online": False},
        "self_attn.v_proj": {"format": "bfp4", "online": False},
        "self_attn.gate_proj": {"format": "bfp4", "online": False},
        "self_attn.o_proj": {"format": "bfp4", "online": False},
        "mlp.gate_proj": {"format": "bfp4", "online": False},
        "mlp.up_proj": {"format": "bfp4", "online": False},
        "mlp.down_proj": {"format": "bfp4", "online": False},
    }
    manifest = {
        "layers": {"0": projs, "1": projs},
        "lm_head": "bf16",
        "lm_head_tensor": "lm_head.weight",
    }
    (tmp_path / "quant4.json").write_text(json.dumps(manifest))
    tensors = {
        "model.language_model.embed_tokens.weight": torch.zeros(512, 128, dtype=torch.bfloat16),
        "model.language_model.norm.weight": torch.ones(128, dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros(512, 128, dtype=torch.bfloat16),
    }
    for i in range(2):
        p = f"model.language_model.layers.{i}."
        tensors[p + "input_layernorm.weight"] = torch.zeros(128, dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.zeros(128, dtype=torch.bfloat16)
        tensors[p + "pre_feedforward_layernorm.weight"] = torch.zeros(128, dtype=torch.bfloat16)
        tensors[p + "post_feedforward_layernorm.weight"] = torch.zeros(128, dtype=torch.bfloat16)
        tensors[p + "self_attn.q_proj.weight"] = torch.zeros(512, 128, dtype=torch.bfloat16)
        tensors[p + "self_attn.gate_proj.weight"] = torch.zeros(512, 128, dtype=torch.bfloat16)
        tensors[p + "self_attn.k_proj.weight"] = torch.zeros(128, 128, dtype=torch.bfloat16)
        tensors[p + "self_attn.v_proj.weight"] = torch.zeros(128, 128, dtype=torch.bfloat16)
        tensors[p + "self_attn.o_proj.weight"] = torch.zeros(128, 512, dtype=torch.bfloat16)
        tensors[p + "mlp.gate_proj.weight"] = torch.zeros(256, 128, dtype=torch.bfloat16)
        tensors[p + "mlp.up_proj.weight"] = torch.zeros(256, 128, dtype=torch.bfloat16)
        tensors[p + "mlp.down_proj.weight"] = torch.zeros(128, 256, dtype=torch.bfloat16)
    save_file(tensors, str(tmp_path / "model.safetensors"))

    ex = Export(tmp_path)
    assert ex.model_type == "muse_glimmer_text"
    assert ex.prefix == "model.language_model."
    assert ex.formats[(0, "self_attn.gate_proj")] == "bfp4"
    assert ex.formats[(1, "mlp.down_proj")] == "bfp4"
    assert ex.embed_name == "model.language_model.embed_tokens.weight"
    assert ex.head_name == "lm_head.weight"


def test_tp4_layer_shards_heads_replicates_kv_and_centers_norms(monkeypatch):
    tc = _text_config(layers=4)
    c = Config(tc)
    d, h, kv, dim, inter = c.head_dim, c.heads, c.kv_heads, c.dim, c.intermediate
    q_w = torch.arange(h * d * dim, dtype=torch.float32).reshape(h * d, dim)
    g_w = -torch.arange(h * d * dim, dtype=torch.float32).reshape(h * d, dim)
    k_w = torch.arange(kv * d * dim, dtype=torch.float32).reshape(kv * d, dim) + 1000.0
    v_w = torch.arange(kv * d * dim, dtype=torch.float32).reshape(kv * d, dim) + 2000.0
    o_w = torch.ones(dim, h * d, dtype=torch.float32)

    weights = {
        "model.language_model.layers.3.self_attn.q_proj.weight": q_w,
        "model.language_model.layers.3.self_attn.gate_proj.weight": g_w,
        "model.language_model.layers.3.self_attn.k_proj.weight": k_w,
        "model.language_model.layers.3.self_attn.v_proj.weight": v_w,
        "model.language_model.layers.3.self_attn.o_proj.weight": o_w,
        "model.language_model.layers.3.input_layernorm.weight": torch.full((dim,), 0.25),
        "model.language_model.layers.3.post_attention_layernorm.weight": torch.full((dim,), -0.1),
        "model.language_model.layers.3.pre_feedforward_layernorm.weight": torch.full((dim,), 0.5),
        "model.language_model.layers.3.post_feedforward_layernorm.weight": torch.full((dim,), 0.0),
        "model.language_model.layers.3.mlp.gate_proj.weight": torch.zeros(inter, dim),
        "model.language_model.layers.3.mlp.up_proj.weight": torch.zeros(inter, dim),
        "model.language_model.layers.3.mlp.down_proj.weight": torch.zeros(dim, inter),
    }
    formats = {
        (3, k): "bfp4"
        for k in (
            "self_attn.q_proj",
            "self_attn.gate_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    }
    ex = SimpleNamespace(prefix="model.language_model.", formats=formats, get=weights.__getitem__)
    recorded_matrices = []
    recorded_norms = []
    recorded_kv = []

    def fake_matrix(dev, w, fmt, **kw):
        recorded_matrices.append((tuple(w.shape), fmt, kw, w.clone()))
        return ("mat", tuple(w.shape), kw)

    def fake_norm_weight(dev, w, offset=0.0):
        recorded_norms.append((float(w[0]), offset))
        return ("norm", offset)

    fake_attn_pkg = types.ModuleType("attention")
    fake_prep = types.ModuleType("attention.prep")
    fake_prep.attention_prep = lambda *a, **kw: None
    fake_prep.gated_join = lambda *a, **kw: None
    fake_attn_pkg.prep = fake_prep
    monkeypatch.setitem(sys.modules, "attention", fake_attn_pkg)
    monkeypatch.setitem(sys.modules, "attention.prep", fake_prep)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(ops, "matrix", fake_matrix)
    monkeypatch.setattr(ops, "norm_weight", fake_norm_weight)
    monkeypatch.setattr(ops, "SwiGLU", lambda *a, **kw: "swiglu")
    monkeypatch.setattr(
        "tensix_runner.models.muse_glimmer.PagedKV",
        lambda dev, lkv, hd, ms: recorded_kv.append((lkv, hd, ms)) or "kv",
    )

    model = SimpleNamespace(export=ex, device="fake-4chip", cfg=c, tp_chips=4, max_seq=256)
    layer = MuseGlimmerLayer(model, 3)

    assert layer.kind == FULL
    assert layer.window is None
    assert layer.use_rope is False
    assert layer.tp == 4
    assert layer.local_heads == 2
    assert layer.local_kv_heads == 1
    assert recorded_kv == [(1, 64, 256)]
    # Fused [q_r | gate_r | k_r | v_r] across 4 chips: each chip gets (2+2+1+1)*64 = 384 rows -> 1536 total.
    fused_shape, fused_fmt, fused_kw, fused_w = recorded_matrices[0]
    assert fused_shape == (4 * (2 + 2 + 1 + 1) * d, dim)
    assert fused_fmt == "bfp4"
    assert fused_kw == {"mesh_axis": "col"}
    # Chips 0 & 1 both get KV head 0; chips 2 & 3 both get KV head 1.
    chunk = 6 * d
    assert torch.equal(fused_w[4 * d : 5 * d], k_w[0:d])
    assert torch.equal(fused_w[chunk + 4 * d : chunk + 5 * d], k_w[0:d])
    assert torch.equal(fused_w[2 * chunk + 4 * d : 2 * chunk + 5 * d], k_w[d : 2 * d])
    assert torch.equal(fused_w[3 * chunk + 4 * d : 3 * chunk + 5 * d], k_w[d : 2 * d])
    # o_proj is row-sharded on TP4.
    assert recorded_matrices[1][2] == {"mesh_axis": "row"}
    # All 4 layer norms are centered (offset=1.0).
    assert [off for _, off in recorded_norms] == [1.0, 1.0, 1.0, 1.0]


def test_pcc_greedy_reference_undoes_softcap_and_output_multiplier(monkeypatch):
    raw_logits = torch.tensor([1.5, -2.0, 4.25, 0.0], dtype=torch.float32)
    mult = 0.19611613513818404
    cap = 20.0
    softcapped = cap * torch.tanh(raw_logits * mult / cap)

    class DummyModel:
        def __call__(self, *, input_ids, cache=None, use_cache=True, logits_to_keep=1):
            return SimpleNamespace(logits=softcapped.reshape(1, 1, -1), cache="c1")

    ex = SimpleNamespace(
        model_type="muse_glimmer_text",
        text_config={"final_logit_softcapping": cap, "output_multiplier": mult},
    )
    monkeypatch.setattr(pcc, "_hf_model", lambda export, overrides: DummyModel())
    want, logits = pcc._greedy_reference(ex, [1, 2], 1)
    assert want == [2]
    assert torch.allclose(logits[0].float(), raw_logits, atol=1e-4)


def test_tp4_fast_head_pads_non_multiple_vocab_with_leading_tiles(monkeypatch):
    from tensix_runner.models.muse_glimmer import MuseGlimmer

    # Mimic Muse-Glimmer's vocab % 128 == 64 (e.g. 192 = 6 * 32 -> pads to 256 = 4 * 64)
    torch.manual_seed(7)
    w = torch.randn(192, 64, dtype=torch.bfloat16)
    seen = {}

    class FakeFastHead:
        def __init__(self, dev, weight, table, fmt):
            seen["weight"] = weight.clone()
            seen["fmt"] = fmt

    monkeypatch.setattr("tensix_runner.device.chips", lambda dev: 4)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(kernels, "FastHead", FakeFastHead)

    ex = SimpleNamespace(head_name="lm_head.weight", head_format="bf16", get=lambda name: w)
    m = object.__new__(MuseGlimmer)
    m.export = ex
    m.device = "fake-4chip"
    head, khead = m._load_head()
    assert head is None and isinstance(khead, FakeFastHead)
    wp = seen["weight"]
    assert wp.shape == (256, 64)
    assert torch.equal(wp[:192], w)
    assert torch.equal(wp[192:], w[:64])
    # Verify tie-break invariant: lowest global ID wins, so padded rows >= 192 can never win argmax.
    for h in (torch.randn(64), -w[0].float() * 10.0, w[0].float()):
        scores = wp.float() @ h.float()
        # Pick highest score, lowest index on exact tie (matches merge_shard_picks / tok_merge_advance)
        best = max(range(wp.shape[0]), key=lambda i: (float(scores[i]), -i))
        assert best < 192
        ref = max(range(192), key=lambda i: (float(scores[i]), -i))
        assert best == ref
