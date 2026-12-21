# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Freeze L1 planning at model load and exercise the production decode boundary."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tensix_runner import device, kernels
from tensix_runner.models.qwen3 import Qwen3


def test_planning_uses_low_frontier_and_restores_after_errors(monkeypatch):
    reads, scopes = [], []
    bank = SimpleNamespace(
        total_bytes_per_bank=1400000,
        block_table=[
            {"allocated": "no", "address": 128},
            {"allocated": "yes", "address": 1000000},
        ],
    )
    small = SimpleNamespace(total_bytes_per_bank=32000, block_table=[])
    tt = SimpleNamespace(
        BufferType=SimpleNamespace(L1=0, L1_SMALL=1),
        get_allocator_base_address=lambda d, kind: 32,
        get_dram_alignment=lambda: 64,
        get_memory_view=lambda d, k: reads.append(k) or (bank, small)[k],
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    tt.Topology = SimpleNamespace(Ring="ring", Linear="linear")
    monkeypatch.delenv("TENSIX_CCL_LINKS", raising=False)
    monkeypatch.delenv("TENSIX_CCL_TOPOLOGY", raising=False)
    worker = SimpleNamespace(grid=(11, 10), l1_bytes=1500000, arch="blackhole")
    monkeypatch.setattr(device, "info", lambda d: worker)

    @contextmanager
    def scope(span):
        scopes.append(span)
        try:
            yield
        finally:
            scopes.append(None)

    monkeypatch.setattr(kernels, "decode_scope", lambda d: scope)
    model = object.__new__(Qwen3)
    model.cfg = SimpleNamespace(head_dim=128, dim=4096)
    model.device = SimpleNamespace(
        get_num_devices=lambda: 4,
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10),
        arch=lambda: "blackhole",
    )
    model._decode_plan = plan = device.prepare_decode(model)
    assert plan.l1.ordinary == 1000000 - 32 - 8 * (8192 + 4096)
    assert reads == [0, 1]
    block = device.prepare_decode(model, rows=128)
    assert block.l1.ordinary == 1000000 - 32 - 8 * (8192 + 5 * 2048)
    with pytest.raises(ValueError, match="decode rows"):
        device.prepare_decode(model, rows=0)
    model.device.get_num_devices = lambda: pytest.fail("live mesh size")
    tt.get_memory_view = lambda *a: pytest.fail("live allocator")
    model.device.compute_with_storage_grid_size = lambda: pytest.fail("live worker grid")
    model.device.arch = lambda: pytest.fail("live architecture")
    monkeypatch.setenv("TENSIX_CCL_LINKS", "7")
    model.trace = True

    @device.planned_decode
    def nested(model, token, pos):
        from tensix_runner import ops

        assert device.chips(model.device) == 4
        assert kernels.attn_hpc(model.device, 20, 1, 256) == 1
        assert kernels.attn_col_split(model.device, 20, 1, 256) == 4
        assert ops._ccl_kwargs(tt) == {"num_links": 2, "topology": "ring"}
        assert ops._ccl_kwargs(tt, op="all_reduce", n_chips=4) == {
            "num_links": 2,
            "topology": "linear",
        }
        assert device.program_l1(model.device) is plan.l1
        if pos == 9:
            raise RuntimeError("capture failed")
        return token

    model.decode_traced = lambda token, pos: nested(model, token, pos)
    for pos in (7, 8):
        assert model.decode(13, pos) == 13
    with pytest.raises(RuntimeError, match="capture failed"):
        model.decode(13, 9)
    assert scopes == [plan.l1.ordinary, None] * 3
    assert device._active.get() is None
    tt.get_memory_view = lambda d, k: (small, small)[k]
    with pytest.raises(ValueError, match="decode needs"):
        device.prepare_decode(model)


def test_decode_norm_uses_reservation_without_output_probe(monkeypatch):
    import torch

    from tensix_runner import ops

    x = SimpleNamespace(
        shape=(1, 1, 1, 64),
        padded_shape=(1, 1, 32, 64),
        layout="tile",
        device=lambda: dev,
        is_sharded=lambda: False,
    )
    data = torch.arange(64, dtype=torch.bfloat16)
    l1 = SimpleNamespace(buffer_type="l1", is_sharded=lambda: False)

    def rms(tensor, *, epsilon, weight, compute_kernel_config, memory_config):
        assert tensor is x and weight is None and memory_config is l1
        assert compute_kernel_config == "hifi4"
        return torch.nn.functional.rms_norm(data, (64,), eps=epsilon)

    tt = SimpleNamespace(
        TILE_LAYOUT="tile",
        BufferType=SimpleNamespace(L1="l1", L1_SMALL="small"),
        rms_norm=rms,
        empty_like=lambda *a, **kw: pytest.fail("output probe in capture"),
        get_memory_view=lambda *a: pytest.fail("allocator query in capture"),
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(ops, "compute_config", lambda fidelity: fidelity)
    monkeypatch.setattr(kernels, "enabled", lambda: False)
    dev = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    model = SimpleNamespace(device=dev, cfg=SimpleNamespace(head_dim=128, dim=2048))
    budget = device.ProgramL1(1200000, 1200000, 1140000, 64, (11, 10), "blackhole")
    monkeypatch.setattr(device, "program_l1", lambda d: budget)
    model._decode_plan = device.prepare_decode(model)

    @device.planned_decode
    def step(model):
        return ops.rms_norm(x, None, 1e-6, mc=l1)

    assert torch.equal(step(model), torch.nn.functional.rms_norm(data, (64,), eps=1e-6))
