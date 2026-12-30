# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GLM's routing coefficients, expert order and bank-striped BFP4 tiles."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

from tensix_runner import ops
from tensix_runner.export import ExportError
from tensix_runner.models.glm47_export import TensorSpec
from tensix_runner.models.glm47_moe import (
    SparseMLP,
    expert_values,
    stock_route,
    unstripe,
    verify_stripes,
)


@pytest.fixture
def moe8(monkeypatch):
    if path := os.environ.get("TENSIX_KERNELS"):
        monkeypatch.syspath_prepend(path)
    return pytest.importorskip(
        "moe.moe8", reason="needs the optional public tensix-kernels checkout"
    )


def expert_fixture():
    """Make on-grid matrices with distinct values per expert, projection and tile."""
    c = SimpleNamespace(dim=96, expert=352, experts=5)
    g = torch.Generator().manual_seed(203)
    values, specs = {}, {}
    for e in range(c.experts):
        for proj in ("gate", "up", "down"):
            shape = (c.dim, c.expert) if proj == "down" else (c.expert, c.dim)
            key = f"mlp.experts.{e}.{proj}_proj.weight"
            specs[key] = TensorSpec("model.layers.1." + key, shape, "bfp4")
            values[specs[key].name] = torch.randint(-7, 8, shape, generator=g).bfloat16()
    return c, specs, values


def test_canonical_gate_up_order():
    c, specs, values = expert_fixture()
    gu, down = expert_values(SimpleNamespace(get=values.__getitem__), specs, c)
    for e in range(c.experts):
        for name, found in zip(
            ("gate", "up", "down"),
            (gu[e, :, c.expert :], gu[e, :, : c.expert], down[e]),
            strict=True,
        ):
            assert torch.equal(found.T, values[specs[f"mlp.experts.{e}.{name}_proj.weight"].name])


def test_bank_and_core_stripes(moe8):
    c, specs, values = expert_fixture()
    gu, down = expert_values(SimpleNamespace(get=values.__getitem__), specs, c)
    host = moe8.pack_host(gu, down, 2, cores_per_bank=2, kblock=False)
    for e, proj, actual in unstripe(host):
        key = specs[f"mlp.experts.{e}.{proj}.weight"].name
        assert torch.equal(actual.T, values[key])


@pytest.mark.device
def test_unstripe_every_bank_against_ttnn(device, moe8):
    c, specs, values = expert_fixture()
    gu, down = expert_values(SimpleNamespace(get=values.__getitem__), specs, c)
    host = moe8.pack_host(gu, down, 2, cores_per_bank=2, kblock=False)
    verify_stripes(host, gu, down, specs)
    # Byte 64 is the first pair of mantissas in a tile after its exponents.
    host["dn_data"][0, 64] ^= 1
    with pytest.raises(ExportError, match="mlp.experts.0.down_proj"):
        verify_stripes(host, gu, down, specs)


def router_ops(monkeypatch):
    tt = SimpleNamespace(
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        uint16=torch.uint16,
        TILE_LAYOUT=1,
        DRAM_MEMORY_CONFIG=0,
        add=torch.add,
        multiply=torch.mul,
        sum=torch.sum,
        eq=torch.eq,
        sigmoid=torch.sigmoid,
        div=torch.div,
        topk=torch.topk,
        gather=lambda x, d, idx: torch.gather(x, d, idx.long()),
        typecast=lambda x, t: x.to(t),
        zeros=lambda shape, dtype, **kw: torch.zeros(shape, dtype=dtype),
        empty=lambda shape, dtype, **kw: torch.empty(shape, dtype=dtype),
        slice=lambda x, a, b: x[tuple(slice(lo, hi) for lo, hi in zip(a, b, strict=True))],
        concat=torch.cat,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(ops, "rows", lambda x, n: x[:, :, :n])


def test_stock_router_uses_original_sigmoid(monkeypatch):
    tr = pytest.importorskip("transformers.models.glm4_moe_lite.modeling_glm4_moe_lite")
    router_ops(monkeypatch)
    c = SimpleNamespace(k=4, norm=True, scale=1.8)
    cfg = tr.Glm4MoeLiteConfig(hidden_size=64)
    ref = tr.Glm4MoeLiteTopkRouter(cfg)
    logits = torch.linspace(-2, 2, 64)
    with torch.no_grad():
        ref.weight.copy_(torch.eye(64))
        ref.e_score_correction_bias[4] = 1
        _, rw, rid = ref(logits.reshape(1, 64))
    biased = ref.e_score_correction_bias.reshape(1, 1, 1, 64)
    ids, w = stock_route(logits.reshape(1, 1, 1, 64), biased, c)
    assert set(ids.flatten().tolist()) == {4, 61, 62, 63}
    assert set(rid.flatten().tolist()) == set(ids.flatten().tolist())
    torch.testing.assert_close(
        w.flatten()[ids.flatten().argsort()], rw.flatten()[rid.flatten().argsort()]
    )
    assert abs(float(w.bfloat16().float().sum()) - 1.8) < 0.005


@pytest.mark.parametrize("rows", [1, 13])
def test_stock_and_moe8_row_paths(rows, moe8, monkeypatch):
    c = SimpleNamespace(k=4, norm=True, scale=1.8, experts=64, dim=32, groups=(1, 1))
    model = SparseMLP.__new__(SparseMLP)
    model.cfg, model.device, model.pack = c, None, None
    # Distinct gate, up and down matrices. The inputs and weights give exactly representable
    # small outputs, so a coefficient applied twice is easy to distinguish from BF16 rounding.
    eye = torch.eye(c.dim)
    gu = torch.stack([torch.cat((eye, eye * (1 + i % 3)), dim=1) for i in range(c.experts)])
    down = torch.stack([eye * (i + 1) / 64 for i in range(c.experts)])
    x = torch.linspace(-1, 1, rows * c.dim).reshape(1, 1, rows, -1)
    logits = torch.linspace(-3, 3, c.experts).repeat(rows, 1)
    logits[0, -1] = logits[0, -2]
    bias = torch.zeros(c.experts)
    bias[9] = 1
    ids, weights = moe8.route_reference(
        logits, c.k, kind="sigmoid", bias=bias, groups=c.groups, norm=c.norm, scale=c.scale
    )
    assert ids[0].tolist().index(62) < ids[0].tolist().index(63)
    assert 9 in ids[0]
    expected = (
        moe8.reference_rows(x.reshape(rows, -1), gu, down, ids, weights).float().reshape(x.shape)
    )
    router_ops(monkeypatch)
    model.logits = lambda block: logits.reshape(1, 1, rows, -1)
    model.bias = bias.reshape(1, 1, 1, -1)
    model.shared = lambda x, *a: x * 2

    def expert(e):
        return lambda h: (
            (torch.nn.functional.silu(h @ gu[e, :, c.dim :]) * (h @ gu[e, :, : c.dim])) @ down[e]
        )

    model.experts = [expert(e) for e in range(c.experts)]
    shared = model.shared(x)
    want = shared + expected
    stock = model(x, rows, rows == 1)
    torch.testing.assert_close(stock, want, atol=0.005, rtol=0.004)
    model.experts = [lambda h: h * 0] * c.experts
    assert torch.equal(model(x, rows, rows == 1), shared)

    def route(lg, ids_out, w_out, k, **kw):
        assert kw.keys() == {"experts", "kind", "bias", "groups", "norm", "scale"}
        assert kw.pop("experts") == c.experts
        choices, factors = moe8.route_reference(lg.reshape(rows, -1), k, **kw)
        ids_out.copy_(choices)
        w_out.copy_(factors)

    def gate(h, pack, choices, factors, k, *tail, act, fidelity, memory_config):
        assert act == "silu" and fidelity == "hifi4"
        assert tail == (() if rows == 1 else (rows,))
        return (
            moe8.reference_rows(
                h.reshape(rows, -1),
                gu,
                down,
                choices.reshape(rows, -1).long(),
                factors.reshape(rows, -1),
            )
            .float()
            .reshape(x.shape)
        )

    def project(h, pack, choices, k, *tail, fidelity, memory_config):
        assert fidelity == "hifi4" and tail == (() if rows == 1 else (rows,))
        return h.bfloat16()

    model.pack = object()
    monkeypatch.setattr(moe8, "route", route)
    monkeypatch.setattr(moe8, "gate_up" if rows == 1 else "gate_up_rows", gate)
    monkeypatch.setattr(moe8, "down" if rows == 1 else "down_rows", project)
    torch.testing.assert_close(model(x, rows, rows == 1), stock, atol=0.005, rtol=0.004)


@pytest.mark.device
@pytest.mark.export
def test_stock_and_kernel_experts_on_device(device, export_dir, moe8):
    """Compare both resident expert implementations on one decode row and a partial prompt tile."""
    import ttnn

    from tensix_runner import kernels, pcc
    from tensix_runner.export import Export

    ex = Export(export_dir)
    if ex.model_type != "glm4_moe_lite" or not os.environ.get("TENSIX_KERNELS"):
        pytest.skip("needs the GLM bfp4 export and TENSIX_KERNELS")
    prev = kernels.where()
    try:
        model = SimpleNamespace(cfg=ex.glm47.cfg, device=device, export=ex)
        specs = ex.glm47.layer(1)
        kernels.disable()
        stock = SparseMLP(model, specs)
        kernels.enable()
        optimized = SparseMLP(model, specs)
        c = model.cfg
        ties = ttnn.zeros(
            (1, 1, 1, c.experts), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
        )
        optimized.bias = ties
        ids, scales = optimized.kernel_route(ties)
        assert ttnn.to_torch(ids).flatten().tolist() == [0, 1, 2, 3]
        torch.testing.assert_close(
            ttnn.to_torch(scales).flatten(), torch.full((4,), 1.8 / 4, dtype=torch.bfloat16)
        )
        # Away from the fourth-pick boundary the small representations of the weights in the
        # two routers can be compared separately from a change in selected expert.
        bias = torch.zeros(1, 1, 1, c.experts)
        bias[..., [1, 5, 11, 41]] = 1.5
        stock.bias = optimized.bias = ttnn.from_torch(
            bias, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
        )
        g = torch.Generator().manual_seed(122)
        for rows in (1, 13):
            x = pcc.to_device(device, torch.randn(rows, c.dim, generator=g), logical=rows)
            want = ttnn.to_torch(stock(x, rows, rows == 1)).float()
            got = ttnn.to_torch(optimized(x, rows, rows == 1)).float()
            assert pcc.pcc(want, got) >= 0.99
    finally:
        kernels.disable()
        if prev:
            kernels.enable(prev)
        ex.close()


def test_router_stays_replicated_on_mesh(monkeypatch):
    """MoE router weights must replicate across TP chips (mesh_axis='none'), not column-shard."""
    import sys

    from tensix_runner import device as dev_mod
    from tensix_runner import kernels
    from tensix_runner.models import glm47_moe

    calls = []

    class FakeFastLinear:
        def pack_weight(self, device, w, dtype, **kw):
            calls.append((tuple(w.shape), kw))
            return {"w": w, "mesh_split": False, "mesh_axis": "none"}

    fake_ttnn = SimpleNamespace(
        bfloat16="bf16",
        bfloat8_b="bfp8",
        bfloat4_b="bfp4",
        float32="fp32",
        TILE_LAYOUT="tile",
        DRAM_MEMORY_CONFIG="dram",
        as_tensor=lambda t, **kw: t,
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    monkeypatch.setattr(dev_mod, "chips", lambda dev: 2)
    monkeypatch.setattr(kernels, "fast_linear_mod", lambda: FakeFastLinear())
    w = kernels.Weight(object(), torch.zeros(64, 128), "bf16", mesh_axis="none")
    assert w.mesh_split is False
    assert calls == [((64, 128), {})]

    seen_axis = []

    class FakeSpec:
        def __init__(self, name):
            self.name = name

        def matrix(self, ex, dev, *, mesh_axis="col"):
            seen_axis.append((self.name, mesh_axis))
            return "router"

    fake_ex = SimpleNamespace(get=lambda name: torch.zeros(64))
    fake_model = SimpleNamespace(cfg=SimpleNamespace(experts=64), device=object(), export=fake_ex)
    specs = {
        "mlp.gate.weight": FakeSpec("mlp.gate.weight"),
        "mlp.gate.e_score_correction_bias": FakeSpec("mlp.gate.e_score_correction_bias"),
    }
    monkeypatch.setattr(glm47_moe, "load_glu", lambda *a, **kw: "shared")
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(glm47_moe, "pack_experts", lambda *a, **kw: {"ok": True})
    mlp = SparseMLP(fake_model, specs, layer=1)
    assert mlp.router == "router"
    assert seen_axis == [("mlp.gate.weight", "none")]


def test_glm_decode_local_router_and_single_reduce(monkeypatch):
    from tensix_runner.models import glm47_moe as g

    tt = SimpleNamespace(
        L1_MEMORY_CONFIG="l1",
        DRAM_MEMORY_CONFIG="dram",
        add=lambda a, b, **kw: a + b,
        deallocate=lambda _: None,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(g.ops, "rows", lambda t, _: t)
    mlp = object.__new__(g.SparseMLP)
    mlp.pack, mlp.folded = {"mesh_tp": True}, False
    mlp.router = lambda x, fid, mc, out32: (fid, mc, out32)
    row = torch.linspace(-1, 1, 64, dtype=torch.bfloat16).reshape(1, 1, 1, -1)
    assert mlp.logits(row) == ("hifi4", "dram", True)
    monkeypatch.setattr(g, "decode_planned", lambda: True)
    assert mlp.logits(row) == ("hifi4", "l1", True)
    assert mlp.logits(row.expand(1, 1, 32, 64)) == ("hifi4", "dram", True)
    mlp.shared = SimpleNamespace(
        can_call_local_row=lambda: True, call_local=lambda x, mc: x * 0.375
    )
    mlp.routed = lambda x, n, decode, *, return_local: (
        x * 1.25 if return_local else pytest.fail("gather")
    )
    calls = []

    def reduce(part, residual, mc):
        calls.append(mc)
        return (part + part) + residual

    monkeypatch.setattr(g.ops, "all_reduce_fast", reduce)
    expected = row * 0.375 + row * 1.25
    assert torch.equal(mlp(row, 1, True, residual=row), (expected + expected) + row)
    assert calls == ["l1"]


def test_glm_fast_path_selection(monkeypatch, tmp_path):
    from tensix_runner import kernels
    from tensix_runner.models import glm47

    ops = SimpleNamespace(flash_mla_prefill=1, paged_flash_multi_latent_attention_decode=1)
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(transformer=ops))
    monkeypatch.setattr(kernels, "where", lambda: str(tmp_path))
    monkeypatch.setattr(kernels, "fast_linear_mod", lambda: object())
    monkeypatch.setattr(kernels, "fast_rmsnorm_mod", lambda: object())
    assert "v0.5.3" in glm47.fast_missing(1)  # older kernels keep the earlier path
    (tmp_path / "attention").mkdir()
    (tmp_path / "attention" / "mla_decode.py").touch()
    assert glm47.fast_missing(1) is None and glm47.fast_missing(2) is None
    monkeypatch.setenv("TENSIX_MESH_MOE_TP", "0")
    assert glm47.fast_missing(1) is None and "layout" in glm47.fast_missing(2)
