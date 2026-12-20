# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3.5's partial RoPE through the channel permutation, on the host: rotate_half over the whole
permuted head with tables() equals transformers' rotation of the first rotary channels, and the
permutation moves whole tiles of 32 channels (so permuted BFP weights stay exact)."""

import sys
import types

import pytest
import torch

from tensix_runner.models.qwen35 import Qwen35, Qwen35Rope, head_perm, permute_heads, tables
from tensix_runner.rope import inv_freq


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def hf_partial(x, pos, d, r, theta):
    """transformers' apply_rotary_pos_emb for one head: rotate the first r channels only."""
    f = inv_freq(d, theta, r)
    ang = torch.outer(pos.float(), f)
    emb = torch.cat([ang, ang], -1)
    cos, sin = emb.cos(), emb.sin()
    rot, rest = x[..., :r], x[..., r:]
    return torch.cat([rot * cos + rotate_half(rot) * sin, rest], -1)


def test_partial_rope_by_permutation():
    d, r, theta = 256, 64, 1e7
    perm = head_perm(d, r)
    assert sorted(perm) == list(range(d))
    pos = torch.tensor([0, 1, 7, 300, 4095])
    x = torch.randn(len(pos), d, dtype=torch.float64)
    want = hf_partial(x.float(), pos, d, r, theta)
    cos, sin = tables(d, r, theta, 4096)
    xp = x.float()[:, perm]
    got_p = xp * cos[pos] + rotate_half(xp) * sin[pos]
    got = torch.empty_like(got_p)
    got[:, perm] = got_p  # back to the checkpoint's order
    assert torch.allclose(got, want, atol=1e-5)


def test_dot_products_unchanged():
    d, r = 256, 64
    perm = head_perm(d, r)
    q, k = torch.randn(5, d), torch.randn(7, d)
    assert torch.allclose(q[:, perm] @ k[:, perm].T, q @ k.T, atol=1e-5)


def test_permutation_moves_whole_tiles():
    d, r = 256, 64
    perm = head_perm(d, r)
    for t in range(0, d, 32):
        block = perm[t : t + 32]
        assert block[0] % 32 == 0 and block == list(range(block[0], block[0] + 32)), (t, block[:3])
    w = torch.arange(2 * d * 3, dtype=torch.float32).reshape(2 * d, 3)
    p = permute_heads(w, d, perm)
    assert torch.equal(p[:d], w[:d][perm]) and torch.equal(p[d:], w[d:][perm])


def test_decode_rope_gathers_users_in_dram(monkeypatch):
    ttnn = types.ModuleType("ttnn")
    ttnn.TILE_LAYOUT = object()
    ttnn.DRAM_MEMORY_CONFIG = object()

    def embedding(pos, table, *, layout, memory_config):
        assert layout is ttnn.TILE_LAYOUT
        assert memory_config is ttnn.DRAM_MEMORY_CONFIG
        return table[pos]

    ttnn.embedding = embedding
    ttnn.unsqueeze_to_4D = lambda t: t.unsqueeze(0)
    ttnn.transpose = torch.transpose
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    rope = Qwen35Rope.__new__(Qwen35Rope)
    rope.cos_rows = torch.arange(4 * 32).reshape(4, 32)
    rope.sin_rows = -rope.cos_rows
    pos = torch.tensor([[3, 1]])
    cos, sin = rope.decode(pos, object())
    assert torch.equal(cos, rope.cos_rows[pos].unsqueeze(2))
    assert torch.equal(sin, rope.sin_rows[pos].unsqueeze(2))


def test_traced_decode_is_accepted_before_device_setup(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", types.ModuleType("ttnn"))
    with pytest.raises(AttributeError, match="arch"):
        Qwen35(None, None, trace=True)


def test_eager_constructor_reaches_device_check(monkeypatch):
    ttnn = types.ModuleType("ttnn")
    ttnn.device = types.SimpleNamespace(Arch=types.SimpleNamespace(BLACKHOLE="blackhole"))
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    device = types.SimpleNamespace(arch=lambda: "wormhole")
    with pytest.raises(NotImplementedError, match="Blackhole"):
        Qwen35(None, device, trace=False)


def test_greedy_norms_with_the_borrowed_final_norm(monkeypatch):
    """Qwen35 borrows Qwen3.greedy, which norms through _norm_final: borrowed too (missing, every Qwen3.5
    prefill stopped with an AttributeError)."""
    from tensix_runner import ops

    ttnn = types.SimpleNamespace(deallocate=lambda t: None)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(ops, "rms_norm", lambda x, w, eps: ("normed", x, w, eps))
    m = Qwen35.__new__(Qwen35)
    m.final_norm, m.cfg = "w", types.SimpleNamespace(eps=1e-6)
    m.greedy_normed = lambda h, rows: [h, rows]
    assert m.greedy("x", 1) == [("normed", "x", "w", 1e-6), 1]


def test_gdn_defaults_unquantized_in_proj_ab_to_bf16(monkeypatch):
    """Exports that keep linear_attn.in_proj_a/b in BF16 omit them from quant4.json."""
    from tensix_runner import kernels, ops
    from tensix_runner.models.qwen35 import GatedDeltaNet

    ttnn = types.SimpleNamespace(
        bfloat16="bf16",
        float32="fp32",
        TILE_LAYOUT="tile",
        DRAM_MEMORY_CONFIG="dram",
        as_tensor=lambda t, **kw: (t, kw),
        zeros=lambda *a, **kw: ("zeros", a, kw),
    )
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(kernels, "enabled", lambda: False)
    monkeypatch.setattr(ops, "norm_weight", lambda dev, w: w)

    dim, k_heads, v_heads, k_dim, v_dim, conv = 64, 2, 4, 32, 32, 4
    conv_dim = 2 * k_heads * k_dim + v_heads * v_dim
    tensors = {
        "model.layers.0.linear_attn.in_proj_qkv.weight": torch.zeros(conv_dim, dim),
        "model.layers.0.linear_attn.in_proj_z.weight": torch.zeros(v_heads * v_dim, dim),
        "model.layers.0.linear_attn.in_proj_a.weight": torch.zeros(v_heads, dim),
        "model.layers.0.linear_attn.in_proj_b.weight": torch.zeros(v_heads, dim),
        "model.layers.0.linear_attn.out_proj.weight": torch.zeros(dim, v_heads * v_dim),
        "model.layers.0.linear_attn.norm.weight": torch.ones(v_dim),
        "model.layers.0.linear_attn.conv1d.weight": torch.zeros(conv_dim, 1, conv),
        "model.layers.0.linear_attn.A_log": torch.zeros(v_heads),
        "model.layers.0.linear_attn.dt_bias": torch.zeros(v_heads),
    }
    seen_fmts = []
    ex = types.SimpleNamespace(
        prefix="model.",
        formats={
            (0, "linear_attn.in_proj_qkv"): "bfp4",
            (0, "linear_attn.in_proj_z"): "bfp4",
            (0, "linear_attn.out_proj"): "bfp4",
        },
        get=tensors.__getitem__,
    )
    cfg = types.SimpleNamespace(
        k_heads=k_heads, v_heads=v_heads, k_dim=k_dim, v_dim=v_dim, conv=conv, moe=False
    )

    def matrix(dev, w, fmt, **kw):
        seen_fmts.append((tuple(w.shape), fmt))
        return ("mat", tuple(w.shape), fmt)

    model = types.SimpleNamespace(export=ex, device="dev", cfg=cfg, tp_chips=1, matrix=matrix)
    gdn = GatedDeltaNet(model, 0)
    assert gdn.ab_fmt == "bf16"
    assert gdn.b_fmt == "bf16"
    assert ((v_heads, dim), "bf16") in seen_fmts

