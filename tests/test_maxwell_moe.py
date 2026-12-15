# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Maxwell MoE host tests: config refusals, the export's compact expert formats, exact expert
packing, the Sinkhorn group-sum tables against the direct formulas, and the DRAM budget."""

import math
from types import SimpleNamespace

import pytest
import torch
from conftest import write_export

from tensix_runner.bfp import bfp
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, check_modes
from tensix_runner.models import maxwell_moe as mx

H, HEADS, KV, HD, E, W, SW, FF, L, V, N = 64, 4, 2, 32, 4, 32, 32, 96, 3, 96, 4


def config(**kw):
    cfg = {
        "model_type": "maxwell_moe",
        "hidden_size": H,
        "num_hidden_layers": L,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV,
        "attention_head_size": HD,
        "intermediate_size": FF,
        "moe_intermediate_size": W,
        "shared_expert_intermediate_size": SW,
        "num_experts": E,
        "num_experts_per_tok": 2,
        "mlp_only_layers": [0],
        "vocab_size": V,
        "rms_norm_eps": 1e-6,
        "rope_theta": 20000000,
        "max_position_embeddings": 4096,
        "hidden_act": "silu",
        "num_residual_streams": N,
        "mhc_sinkhorn_iterations": 20,
        "enable_hyper_connections": True,
        "router_score_function": "sigmoid",
        "moe_router_enable_expert_bias": True,
        "qk_layernorm": True,
        "attention_variant": "block_sparse_gqa",
        "block_sparse_gqa_block_size": 128,
        "block_sparse_gqa_prefix_window_size": 1024,
        "block_sparse_gqa_local_window_size": 1024,
        "pad_token_id": 3,
    }
    cfg.update(kw)
    return cfg


def make_export(root, fmt="bfp8", bias_dtype=torch.float32, drop=None):
    g = torch.Generator().manual_seed(0)

    def on(out_dim, in_dim, f=fmt):
        w = torch.randn(out_dim, in_dim, generator=g) * 0.05
        if f != "bf16":
            w = bfp(w.T.contiguous(), {"bfp4": 3, "bfp8": 7}[f]).T.contiguous()
        return w.to(torch.bfloat16)

    def vec(n, dtype=torch.bfloat16):
        return torch.randn(n, generator=g).to(dtype)

    t = {
        "model.embed_tokens.weight": on(V, H, "bf16"),
        "lm_head.weight": on(V, H),
        "model.norm.weight": vec(H),
        "model.hc_head.hc_head_fn": on(N, N * H, "bf16"),
        "model.hc_head.hc_head_base": vec(N),
        "model.hc_head.hc_head_scale": vec(1),
    }
    layers = {}
    for i in range(L):
        p = f"model.layers.{i}."
        fmts = {}
        for proj, (o, k) in {
            "self_attn.q_proj": (HEADS * HD, H),
            "self_attn.k_proj": (KV * HD, H),
            "self_attn.v_proj": (KV * HD, H),
            "self_attn.o_proj": (H, HEADS * HD),
        }.items():
            t[p + proj + ".weight"] = on(o, k)
            fmts[proj] = fmt
        for n in ("input_layernorm", "post_attention_layernorm"):
            t[f"{p}{n}.weight"] = vec(H)
        for n in ("q_layernorm", "k_layernorm"):
            t[f"{p}self_attn.{n}.weight"] = vec(HD)
        for site in ("self_attn", "mlp"):
            q = f"{p}{site}_hyper_connection."
            t[q + "mapping_proj.weight"] = on(N * N + 2 * N, N * H, "bf16")
            t[q + "bias"] = vec(N * N + 2 * N)
            for a in ("alpha_pre", "alpha_post", "alpha_res"):
                t[q + a] = vec(1)
        if i == 0:
            for w, shape in (("w1", (FF, H)), ("w3", (FF, H)), ("w2", (H, FF))):
                t[f"{p}block_sparse_moe.{w}.weight"] = on(*shape)
                fmts[f"block_sparse_moe.{w}"] = fmt
        else:
            t[p + "block_sparse_moe.gate.weight"] = on(E, H, "bf16")
            t[p + "block_sparse_moe.expert_bias"] = vec(E, bias_dtype)
            for w, shape in (("w1", (SW, H)), ("w3", (SW, H)), ("w2", (H, SW))):
                t[f"{p}block_sparse_moe.shared_expert.{w}.weight"] = on(*shape)
                fmts[f"block_sparse_moe.shared_expert.{w}"] = fmt
            for e in range(E):
                for w, shape in (("w1", (W, H)), ("w3", (W, H)), ("w2", (H, W))):
                    t[f"{p}block_sparse_moe.experts.{e}.{w}.weight"] = on(*shape)
            for w in ("w1", "w2", "w3"):
                fmts[f"block_sparse_moe.experts.{w}"] = {"format": fmt, "online": False}
        layers[str(i)] = fmts
    if drop:
        t.pop(drop)
    write_export(root, t, layers, config(), lm_head=fmt, lm_head_tensor="lm_head.weight")
    return t


def test_family_and_modes(tmp_path):
    assert FAMILIES["maxwell_moe"] == "maxwell_moe"
    make_export(tmp_path / "x")
    ex = Export(tmp_path / "x")
    for kw in ({"trace": True}, {"speculative": True}):
        with pytest.raises(NotImplementedError, match="maxwell_moe"):
            check_modes(ex, **kw)


@pytest.mark.parametrize(
    "key, value",
    [
        ("router_score_function", "softmax"),
        ("moe_router_enable_expert_bias", False),
        ("enable_hyper_connections", False),
        ("use_shared_expert_gate", True),
        ("hidden_act", "gelu"),
        ("rope_scaling", {"rope_type": "yarn", "factor": 4.0}),
        ("hidden_size", 72),
    ],
)
def test_unsupported_config(key, value):
    with pytest.raises(NotImplementedError):
        mx.Config(config(**{key: value}))


def test_config_and_context_limit():
    c = mx.Config(config())
    assert (c.dim, c.head_dim, c.streams, c.sinkhorn, c.dense_limit) == (H, HD, N, 20, 2048)
    assert not c.is_moe(0) and c.is_moe(1) and c.pad_id == 3
    assert c.attention_scale == pytest.approx(1 / math.sqrt(HD))
    c.check_max_seq(2048)
    with pytest.raises(NotImplementedError, match="indexer"):
        c.check_max_seq(2080)
    with pytest.raises(ValueError):
        c.check_max_seq(100)


def test_export_formats_and_matrices(tmp_path):
    t = make_export(tmp_path / "x")
    ex = Export(tmp_path / "x")
    c = mx.Config(ex.text_config)
    assert ex.prefix == "model." and ex.head_name == "lm_head.weight"
    assert ex.formats[(1, "block_sparse_moe.experts.w2")] == "bfp8"
    mx.validate_weights(ex, c, range(L), head=True)
    names = [name for layer, _, _, name in ex.matrices([1])]
    for e in range(E):
        assert f"model.layers.1.block_sparse_moe.experts.{e}.w3.weight" in names
    assert "model.layers.1.self_attn.q_proj.weight" in names
    assert set(names) <= set(t)


@pytest.mark.parametrize(
    "drop, bias_dtype, match",
    [
        ("model.layers.2.block_sparse_moe.experts.3.w2.weight", torch.float32, "missing"),
        ("model.layers.1.mlp_hyper_connection.bias", torch.float32, "missing"),
        ("model.hc_head.hc_head_fn", torch.float32, "missing"),
        (None, torch.bfloat16, "dtype"),
    ],
)
def test_validate_weights_refusals(tmp_path, drop, bias_dtype, match):
    make_export(tmp_path / "x", bias_dtype=bias_dtype, drop=drop)
    ex = Export(tmp_path / "x")
    with pytest.raises(ExportError, match=match):
        mx.validate_weights(ex, mx.Config(ex.text_config), range(L), head=True)


def test_quant4_is_required(tmp_path):
    make_export(tmp_path / "x")
    (tmp_path / "x" / "quant4.json").unlink()
    with pytest.raises(ExportError, match="quant4.json"):
        Export(tmp_path / "x")


def test_expert_packing_is_exact(tmp_path):
    """gate|up joined along the output at W (whole tiles) and down, transposed: every packed
    value is the stored one, and each BFP block of 16 outputs stays within one matrix."""
    t = make_export(tmp_path / "x")
    ex = Export(tmp_path / "x")
    c = mx.Config(ex.text_config)
    gu, down = mx.pack_experts(ex, 2, c)
    assert gu.shape == (1, E, H, 2 * W) and down.shape == (1, E, W, H) and W % 32 == 0
    for e in range(E):
        p = f"model.layers.2.block_sparse_moe.experts.{e}."
        assert torch.equal(gu[0, e, :, :W], t[p + "w1.weight"].T)
        assert torch.equal(gu[0, e, :, W:], t[p + "w3.weight"].T)
        assert torch.equal(down[0, e], t[p + "w2.weight"].T)
        joined = gu[0, e].float()
        assert torch.equal(bfp(joined, 7), joined)  # still on the bfloat8_b grid


def _sinkhorn_direct(logits, n, iters, eps=1e-6):
    m = torch.softmax(logits.view(-1, n, n), dim=-1) + eps
    m = m / (m.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        m = m / (m.sum(-1, keepdim=True) + eps)
        m = m / (m.sum(-2, keepdim=True) + eps)
    return m.reshape(-1, n * n)


def _sinkhorn_tables(logits, n, iters, eps=1e-6):
    """The device's formulation: group sums as products with the 0/1 tables, on [R, n * n]."""
    rows, cols = (x.to(logits.dtype) for x in mx.group_tables(n))
    per_row = logits.view(-1, n, n).amax(-1, keepdim=True).expand(-1, n, n).reshape(-1, n * n)
    e = torch.exp(logits - per_row)
    m = e / (e @ rows) + eps
    m = m / (m @ cols + eps)
    for _ in range(iters - 1):
        m = m / (m @ rows + eps)
        m = m / (m @ cols + eps)
    return m


def test_sinkhorn_tables_match_direct_formulas():
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(37, N * N, generator=g, dtype=torch.float64) * 3
    want = _sinkhorn_direct(logits, N, 20)
    got = _sinkhorn_tables(logits, N, 20)
    assert torch.allclose(got, want, rtol=1e-12, atol=1e-14)
    sums = got.view(-1, N, N)
    assert torch.allclose(sums.sum(-2), torch.ones(37, N, dtype=torch.float64), atol=1e-5)


def test_sinkhorn_survives_a_row_far_below_the_token_maximum():
    """A row 120 below the token's maximum underflows to zeros in float32 under one shift per
    token (its sum is 0, so the softmax divides 0 by 0); the per-row shift keeps it exact."""
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(8, N * N, generator=g, dtype=torch.float32)
    logits[:, N : 2 * N] -= 120.0
    rows = mx.group_tables(N)[0].float()
    e = torch.exp(logits - logits.amax(-1, keepdim=True))
    assert torch.isnan(e / (e @ rows)).any()  # the old shift
    got = _sinkhorn_tables(logits, N, 20)
    assert torch.isfinite(got).all()
    want = _sinkhorn_direct(logits.double(), N, 20)
    torch.testing.assert_close(got.double(), want, atol=1e-5, rtol=1e-4)


@pytest.mark.device
def test_device_sinkhorn_matches_the_direct_formula(device):
    import ttnn

    model = mx.MaxwellMoe.__new__(mx.MaxwellMoe)
    model.cfg = SimpleNamespace(streams=N, sinkhorn=20)
    model.sum_rows, model.sum_cols = (
        ttnn.as_tensor(
            t.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for t in mx.group_tables(N)
    )
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(32, N * N, generator=g, dtype=torch.float32) * 3
    logits[::3, N : 2 * N] -= 120.0
    x = ttnn.from_torch(
        logits.reshape(1, 1, 32, N * N), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
    )
    got = ttnn.to_torch(model.sinkhorn(x)).reshape(32, -1)[:, : N * N].double()
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, _sinkhorn_direct(logits.double(), N, 20), atol=2e-3, rtol=2e-3)


def test_dram_budget_matches_the_card():
    """The full model at BFP4 experts fits a 32 GB card; at BFP8 experts it does not."""
    tc = config(
        hidden_size=2048,
        num_hidden_layers=45,
        num_attention_heads=32,
        num_key_value_heads=4,
        attention_head_size=128,
        intermediate_size=6144,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=1024,
        num_experts=256,
        num_experts_per_tok=12,
        mlp_only_layers=[0, 1, 2],
        vocab_size=200704,
    )
    c = mx.Config(tc)

    class Ex:
        head_format = "bfp8"

        def __init__(self, experts):
            self.formats = {}
            for i in range(c.layers):
                for proj in mx.matrix_shapes(c, i):
                    self.formats[i, proj] = experts if ".experts." in proj else "bfp8"

    gib = 1 << 30
    assert mx.dram_bytes(Ex("bfp4"), c, range(45), True, 2048) < 30 * gib
    assert mx.dram_bytes(Ex("bfp8"), c, range(45), True, 2048) > 32 * gib
