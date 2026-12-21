# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only unit tests for Wave 5 multi-chip FastHead, Qwen3 head sharding, and CCL helpers."""

from types import SimpleNamespace

import torch


def test_ccl_kwargs_parsing(monkeypatch):
    from tensix_runner import ops

    fake_ttnn = SimpleNamespace(Topology=SimpleNamespace(Linear="LIN", Ring="RNG"))
    monkeypatch.delenv("TENSIX_CCL_LINKS", raising=False)
    monkeypatch.delenv("TENSIX_CCL_TOPOLOGY", raising=False)
    assert ops._ccl_kwargs(fake_ttnn) == {}

    monkeypatch.setenv("TENSIX_CCL_LINKS", "2")
    monkeypatch.setenv("TENSIX_CCL_TOPOLOGY", "linear")
    assert ops._ccl_kwargs(fake_ttnn) == {"num_links": 2, "topology": "LIN"}

    monkeypatch.setenv("TENSIX_CCL_TOPOLOGY", "ring")
    assert ops._ccl_kwargs(fake_ttnn) == {"num_links": 2, "topology": "RNG"}


def test_qwen3_head_for_mesh_uses_fast_head(monkeypatch):
    from tensix_runner.models import qwen3

    created = []

    class FakeFastHead:
        def __init__(self, device, w, table, fmt="bfp4"):
            created.append((device.get_num_devices(), tuple(w.shape), table, fmt))
            self.n_chips = device.get_num_devices()

    monkeypatch.setattr(qwen3.kernels, "enabled", lambda: True)
    monkeypatch.setattr(qwen3.kernels, "FastHead", FakeFastHead)
    monkeypatch.setenv("TENSIX_MESH_FAST_HEAD", "1")

    dev = SimpleNamespace(get_num_devices=lambda: 2)
    ex = SimpleNamespace(
        head_name="lm_head.weight",
        embed_name="embed.weight",
        head_format="bfp8",
        get=lambda name: torch.zeros((256, 64), dtype=torch.bfloat16),
    )
    head, khead = qwen3.head_for(SimpleNamespace(embedding=None), ex, dev)
    assert head is None
    assert isinstance(khead, FakeFastHead)
    assert created == [(2, (256, 64), None, "bfp8")]

    # Disabled toggle falls back to ops.matrix
    monkeypatch.setenv("TENSIX_MESH_FAST_HEAD", "0")
    monkeypatch.setattr(qwen3.ops, "matrix", lambda d, w, f, **kw: ("MATRIX", tuple(w.shape), f))
    head2, khead2 = qwen3.head_for(SimpleNamespace(embedding=None), ex, dev)
    assert khead2 is None
    assert head2 == ("MATRIX", (256, 64), "bfp8")


def test_qwen3_layer_head_sharded_qkv_order(monkeypatch):
    from tensix_runner.models import qwen3

    captured = []

    def fake_matrix(dev, w, fmt, **kw):
        captured.append((w.clone(), fmt, kw))
        return ("MAT", tuple(w.shape), kw)

    monkeypatch.setattr(qwen3.ops, "matrix", fake_matrix)
    monkeypatch.setattr(qwen3.ops, "norm_weight", lambda d, w: w)
    monkeypatch.setattr(qwen3.ops, "SwiGLU", lambda *a, **kw: "MLP")
    monkeypatch.setattr(qwen3.kernels, "enabled", lambda: True)
    monkeypatch.setattr(qwen3.kernels, "fast_linear_mod", lambda: object())
    monkeypatch.setattr(
        qwen3.kernels,
        "Weight",
        lambda d, w, f, **kw: captured.append((w.clone(), f, kw)) or ("WEIGHT", tuple(w.shape), kw),
    )
    monkeypatch.setenv("TENSIX_MESH_HEAD_SHARD", "1")

    # 2 chips: heads=8 (4/chip), kv_heads=4 (2/chip), head_dim=32 -> q=256, k=128, v=128
    q_w = torch.arange(256 * 64, dtype=torch.bfloat16).reshape(256, 64)
    k_w = torch.arange(128 * 64, dtype=torch.bfloat16).reshape(128, 64) + 1000
    v_w = torch.arange(128 * 64, dtype=torch.bfloat16).reshape(128, 64) + 2000
    o_w = torch.zeros((64, 256), dtype=torch.bfloat16)
    tensors = {
        "model.layers.0.self_attn.q_proj.weight": q_w,
        "model.layers.0.self_attn.k_proj.weight": k_w,
        "model.layers.0.self_attn.v_proj.weight": v_w,
        "model.layers.0.self_attn.o_proj.weight": o_w,
        "model.layers.0.input_layernorm.weight": torch.ones(64),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(64),
        "model.layers.0.mlp.gate_proj.weight": torch.zeros((128, 64)),
        "model.layers.0.mlp.up_proj.weight": torch.zeros((128, 64)),
        "model.layers.0.mlp.down_proj.weight": torch.zeros((64, 128)),
    }
    fmts = {
        (0, p): "bfp4"
        for p in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    }
    dev = SimpleNamespace(get_num_devices=lambda: 2)
    cfg = SimpleNamespace(heads=8, kv_heads=4, head_dim=32, qk_norm=False, phi4=False, eps=1e-6)
    ex = SimpleNamespace(prefix="model.", formats=fmts, get=lambda n: tensors[n])
    model = SimpleNamespace(export=ex, device=dev, cfg=cfg, max_seq=128, _embedding_only=True)

    layer = qwen3.Qwen3Layer(model, 0)
    assert layer.head_sharded is True
    assert (layer.local_heads, layer.local_kv_heads) == (4, 2)
    # First matrix call is wqkv: [q0|k0|v0|q1|k1|v1]
    wqkv_mat, _, _wqkv_kw = captured[0]
    expected_qkv = torch.cat([q_w[:128], k_w[:64], v_w[:64], q_w[128:], k_w[64:], v_w[64:]], dim=0)
    assert torch.equal(wqkv_mat, expected_qkv)
    # Second matrix call is wo with mesh_axis="row"
    _, _, wo_kw = captured[1]
    assert wo_kw.get("mesh_axis") == "row"
