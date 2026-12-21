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
    worker = SimpleNamespace(grid=(11, 10), l1_bytes=1500000, arch="blackhole")
    monkeypatch.setattr(device, "info", lambda d: worker)

    @contextmanager
    def scope(span):
        scopes.append(span)
        try:
            yield
        finally:
            scopes.append(None)

    monkeypatch.setattr(kernels, "decode_scope", lambda: scope)
    model = object.__new__(Qwen3)
    model.cfg = SimpleNamespace(head_dim=128, dim=4096)
    model.device = SimpleNamespace(get_num_devices=lambda: 4)
    model._decode_plan = plan = device.prepare_decode(model)
    assert plan.l1.ordinary == 1000000 - 32 - 8 * (8192 + 4096)
    assert reads == [0, 1]
    model.device.get_num_devices = lambda: pytest.fail("live mesh size")
    tt.get_memory_view = lambda *a: pytest.fail("live allocator")
    model.trace = True

    @device.planned_decode
    def nested(model, token, pos):
        assert device.chips(model.device) == 4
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
