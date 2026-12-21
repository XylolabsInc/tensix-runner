# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host checks for one-row dispatch and prompt history initialization."""

import sys
from types import SimpleNamespace

import pytest
import torch

from tensix_runner import kernels, ops
from tensix_runner.models.qwen4_moe import Qwen4Moe, SigmoidGatedDeltaNet
from tensix_runner.models.qwen35 import GatedDeltaNet, Qwen35
from tensix_runner.models.qwen35_moe import SparseMLP


def forbidden(*args, **kwargs):
    pytest.fail("unexpected host read or device query")


@pytest.mark.parametrize("folded,fast", [(True, True), (False, True), (True, False)])
def test_routing_keeps_expert_order_and_the_shared_slot(monkeypatch, folded, fast):
    allocations, released = [], []
    dev = SimpleNamespace(compute_with_storage_grid_size=forbidden)
    x = SimpleNamespace(device=lambda: dev, shape=(1, 1, 1, 64))
    l1, dram = object(), object()

    def alloc(shape, dtype, layout, device, mc):
        assert device is dev and layout == "tile" and shape == (1, 1, 1, 5)
        allocations.append((dtype, mc))
        return torch.empty(shape, dtype=dtype)

    tt = SimpleNamespace(
        L1_MEMORY_CONFIG=l1,
        DRAM_MEMORY_CONFIG=dram,
        TILE_LAYOUT="tile",
        Shape=tuple,
        reshape=lambda x, shape, pad: x.reshape(shape),
        allocate_tensor_on_device=alloc,
        uint16=torch.uint16,
        bfloat16=torch.bfloat16,
        deallocate=lambda t: released.append(id(t)),
        get_memory_view=forbidden,
        to_torch=forbidden,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    logits = torch.tensor([-2.0, 1.0, -3.0, 0.5, 2.0, 0.0, 4.0, 3.0])
    top, idx = logits.topk(4)
    scales = torch.cat((top.softmax(0), torch.tensor([0.25]))).bfloat16()
    selected = torch.cat((idx, torch.tensor([8])))
    experts = torch.arange(9 * 32).reshape(9, 32).bfloat16()
    outputs = []

    def router(source, weights, ids, coeff, *, e, k, slot_id, banks, cores_per_bank):
        assert source is x and (e, k, slot_id, banks, cores_per_bank) == (8, 4, 8, 8, 2)
        ids.copy_(selected)
        coeff.copy_(scales)
        outputs.append((id(ids), id(coeff)))

    mlp = object.__new__(SparseMLP)
    mlp.cfg = SimpleNamespace(k=4, experts=8)
    mlp.grid, mlp.gu_cpb = (11, 10), ""
    mlp.pack = {"I": 256, "H": 512, "banks": 8, "cpb": 2}
    mlp.mesh_tp, mlp.shared_folded = False, folded
    mlp.fused_router = SimpleNamespace(moe_router_fused=router)
    mlp.router_sk, mlp.router_banks, mlp.router_cpb = object(), 8, 2
    mlp.moe8 = SimpleNamespace(gu_groups=lambda it, banks: (1, 1))
    mlp.moe_fast_fid = "hifi4"

    def gate(source, pack, ids, coeff, k, **kw):
        assert kw["cpb"] == k == 5 and kw["fidelity"] == "hifi4"
        assert kw["memory_config"] is l1
        return experts[ids.long().flatten()] * coeff.flatten()[:, None]

    def down(h, pack, ids, k, **kw):
        assert kw["fidelity"] == "hifi4" and k == 5
        assert kw["memory_config"] is l1
        return h.sum(0).view(1, 1, 1, -1)

    mlp.moe_fast = SimpleNamespace(gate_up_fast=gate, down_fast=down) if fast else None
    if folded and fast:
        expected = (experts[selected] * scales[:, None]).sum(0)
        for call in (mlp.call_local, mlp._chunk):
            assert torch.equal(call(x).flatten().view(torch.int16), expected.view(torch.int16))
            assert released[-2:] == list(outputs[-1])
    else:
        ids, coeff = mlp._route_decode(x)
        assert torch.equal(ids.flatten().long(), selected)
        assert torch.equal(coeff.flatten().view(torch.int16), scales.view(torch.int16))
    mc = l1 if fast else dram
    assert allocations == [(torch.uint16, mc), (torch.bfloat16, mc)] * len(outputs)


@pytest.mark.parametrize(
    "family,mixer,moe,gate",
    [
        (Qwen35, GatedDeltaNet, True, "silu"),
        (Qwen35, GatedDeltaNet, False, "silu"),
        (Qwen4Moe, SigmoidGatedDeltaNet, True, "sigmoid"),
    ],
)
def test_folded_gdn_uses_loaded_weights_and_only_required_histories(
    monkeypatch, family, mixer, moe, gate
):
    copied, prepared = [], []
    rng = torch.Generator().manual_seed(42)
    width = 128
    weights = torch.randn(width, 4, generator=rng)
    model = object.__new__(family)
    model.cfg = SimpleNamespace(k_heads=1, v_heads=2, k_dim=32, v_dim=32, conv=4, moe=moe, eps=1e-6)
    model.device = SimpleNamespace(
        get_num_devices=forbidden, compute_with_storage_grid_size=forbidden
    )
    model._decode_plan = SimpleNamespace(l1=SimpleNamespace(ordinary=980000))
    model.matrix = lambda dev, w, fmt: w
    model.export = SimpleNamespace(
        prefix="",
        formats={
            (0, "linear_attn." + key): "bf16" for key in ("in_proj_qkv", "in_proj_z", "out_proj")
        },
        get=lambda key: (
            weights
            if key.endswith("conv1d.weight")
            else (torch.ones(2) if key.endswith(("A_log", "dt_bias")) else torch.ones(32))
        ),
    )
    sentinel = object()

    def prepare(dev, state, hist, w, *, num_heads, mesh_chips):
        assert num_heads == mesh_chips == 1
        assert torch.equal(w, weights)
        prepared.append((state, hist))
        return sentinel

    def launch(qkv, a, b, state, *, output_gate_type, **kw):
        assert state is prepared[0][0] and kw["conv"] is sentinel
        assert kw["decode_l1_bytes"] == 980000 and kw["cols"] == (0, 1, 2)
        assert kw["gate"] is qkv and kw["gate_col"] == 4
        assert output_gate_type == gate
        return qkv[..., 64:128]

    gd = SimpleNamespace(prepare_folded_decode=prepare, gated_delta_decode=launch)
    monkeypatch.setitem(sys.modules, "gated_delta", SimpleNamespace(gdn_decode=gd))
    tt = SimpleNamespace(
        L1_MEMORY_CONFIG="L1",
        DRAM_MEMORY_CONFIG="DRAM",
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="row",
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        as_tensor=lambda t, **kw: t.to(kw["dtype"]),
        zeros=lambda shape, **kw: torch.zeros(shape, dtype=kw["dtype"]),
        zeros_like=torch.zeros_like,
        exp=torch.exp,
        neg=torch.neg,
        deallocate=lambda x: None,
        reshape=torch.reshape,
        slice=lambda t, lo, hi: (t if isinstance(t, torch.Tensor) else t.data)[:, :, lo[2] : hi[2]],
        concat=torch.cat,
        to_layout=lambda t, layout: t,
        copy=lambda src, dest: copied.append(id(dest)) or dest.copy_(src),
        get_memory_view=forbidden,
        to_torch=forbidden,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(ops, "norm_weight", lambda d, t: t)
    monkeypatch.setattr(ops, "linear", lambda x, *a, **kw: x)
    monkeypatch.setattr(ops, "rows", lambda x, n: x)
    mix = mixer(model, 0)
    assert len(mix.conv_state) == (0 if moe else 3)
    assert len(prepared) == 1 and prepared[0][1] is mix.conv_state_k
    tt.as_tensor = forbidden
    for n in (33, 1, 32, 2, 3, 31):
        copied.clear()
        data = torch.randn(1, 1, 64, width, generator=rng).bfloat16()
        data[:, :, n:] = torch.nan
        mix._seed_history(SimpleNamespace(data=data, device=lambda: model.device), n)
        ref = torch.nn.functional.pad(data[0, :, :n], (0, 0, max(3 - n, 0), 0))[:, -3:]
        assert torch.equal(mix.conv_state_k, ref)
        assert len(copied) == (1 if moe else 4)
        if not moe:
            assert torch.equal(torch.cat(mix.conv_state, dim=2)[0], ref)
        h = torch.randn(1, 1, 1, 192, generator=rng).bfloat16()
        assert torch.equal(mix._decode_fused_kernel(h), h[..., 64:128])
    assert len(prepared) == 1


def test_verify_returns_rows_and_commit_keeps_only_accepted_history(monkeypatch):
    from tensix_runner.models import qwen35 as q

    def recurrence(q, k, v, g, beta, *, initial_state, output_per_token_state):
        assert output_per_token_state and initial_state.item() == 11
        return v, torch.tensor([12, 13]).reshape(1, 2, 1, 1, 1)

    tt = SimpleNamespace(
        ROW_MAJOR_LAYOUT=0,
        TILE_LAYOUT=1,
        bfloat16=torch.bfloat16,
        to_layout=lambda t, layout: t,
        deallocate=lambda t: None,
        typecast=lambda t, dt: t.to(dt),
        reshape=torch.reshape,
        concat=torch.cat,
        multiply=torch.mul,
        add=torch.add,
        silu=torch.nn.functional.silu,
        slice=lambda t, lo, hi: t[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))],
        copy=lambda src, dst: dst.copy_(src),
        transformer=SimpleNamespace(fused_recurrent_gated_delta_rule=recurrence),
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(q.ops, "rows", lambda t, n: t)
    gdn = object.__new__(q.GatedDeltaNet)
    gdn.model = SimpleNamespace(cfg=SimpleNamespace(conv=2, v_heads=1, k_heads=1, k_dim=1, v_dim=1))
    gdn.conv_dim, gdn.kd = 3, 1
    gdn.state = torch.full((1, 1, 1, 1), 11)
    gdn.conv_state = [torch.zeros(1, 1, 1, 3)]
    gdn.taps = [0.0, 1.0]
    gdn._gates = lambda h, n: (None, None)
    gdn._l2 = lambda x, heads, rows: x
    gdn._out = lambda o, z: o + z
    monkeypatch.setattr(q.GatedDeltaNet, "_proj_qkv_z", lambda self, x: (x, x[..., :1].bfloat16()))
    rows = torch.arange(6).float().reshape(1, 1, 2, 3)
    out = gdn.decode(rows, None, None, None, {"users": 2})
    assert torch.equal(
        out.flatten(),
        torch.nn.functional.silu(rows[..., 2]).bfloat16().flatten()
        + torch.tensor([0, 3]).bfloat16(),
    )
    assert gdn.state.item() == 11 and gdn._pending is not None
    gdn.commit(1)
    assert gdn.state.item() == 12 and gdn._pending is None
    assert torch.equal(gdn.conv_state[0], rows[:, :, :1])
