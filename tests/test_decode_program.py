# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""ops.decode_program: the 1D multicast program for one tile row against an interleaved DRAM matrix."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tensix_runner import ops


@pytest.fixture
def tt(monkeypatch):
    t = MagicMock(name="ttnn")
    t.TensorMemoryLayout.INTERLEAVED = "interleaved"
    t.BufferType.DRAM = "dram"
    t.MatmulMultiCoreReuseMultiCast1DProgramConfig = lambda **kw: SimpleNamespace(**kw)
    t.CoreCoord = lambda x, y: (x, y)
    monkeypatch.setitem(sys.modules, "ttnn", t)
    monkeypatch.setattr(ops, "_DECODE_PROGRAMS", {})
    monkeypatch.setattr(ops, "DECODE_PROGRAM", True)
    return t


def _mc(layout="interleaved", buffer="dram"):
    return SimpleNamespace(memory_layout=layout, buffer_type=buffer)


def _operands(rows, k, n, x_mc=None, w_mc=None):
    device = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    x = SimpleNamespace(
        padded_shape=(1, 1, rows, k), memory_config=lambda: x_mc or _mc(), device=lambda: device
    )
    w = SimpleNamespace(shape=(k, n), memory_config=lambda: w_mc or _mc())
    return x, w


@pytest.mark.parametrize(
    "k, n, width, cores, block",
    [
        (9728, 2560, 2, 40, 8),  # Qwen3-4B down: 80 output tiles on 40 cores
        (4096, 2560, 2, 40, 8),  # o
        (2560, 6144, 6, 32, 8),  # fused q, k and v: 192 tiles, widening
        (14336, 4096, 4, 32, 8),  # Llama-3.1-8B down
        (25600, 5120, 5, 32, 8),  # Qwen3-32B down
        (15360, 3840, 4, 30, 8),  # gemma-4-12B down
        (1024, 3072, 3, 32, 8),  # Qwen3-0.6B gate: 96 tiles
        (3072, 96, 1, 3, 8),
    ],
)
def test_decode_rows_get_a_narrow_1d_program(tt, k, n, width, cores, block):
    x, w = _operands(32, k, n)
    p = ops.decode_program(x, w, _mc())
    assert (p.per_core_N, p.in0_block_w, p.per_core_M) == (width, block, 1)
    assert -(-(n // 32) // width) == cores
    assert p.compute_with_storage_grid_size == (11, -(-cores // 11))
    assert p.mcast_in0 and p.fuse_batch
    assert ops.decode_program(x, w, _mc()) is p  # made once per shape and grid


@pytest.mark.parametrize("nt, width", [(32, 1), (80, 2), (120, 4), (160, 5), (84, 3), (97, 4)])
def test_width_splits_evenly_over_32_to_48_cores(nt, width):
    assert ops.decode_width(nt) == width


def test_k_block_divides_k(tt):
    x, w = _operands(32, 32 * 76, 2560)  # 76 K tiles: blocks of 4
    assert ops.decode_program(x, w, _mc()).in0_block_w == 4


def test_off_unless_asked_for(tt, monkeypatch):
    monkeypatch.setattr(ops, "DECODE_PROGRAM", False)
    x, w = _operands(32, 9728, 2560)
    assert ops.decode_program(x, w, _mc()) is None


@pytest.mark.parametrize(
    "case",
    ["prefill", "sharded input", "sharded output", "l1 weight", "unaligned", "wide gate", "head"],
)
def test_other_cases_keep_ttnn_default(tt, case):
    rows, k, n, x_mc, w_mc, out = 32, 2560, 9728, None, None, _mc()
    if case == "prefill":
        rows = 64
    elif case == "sharded input":
        x_mc = _mc("width_sharded", "l1")
    elif case == "sharded output":
        out = _mc("height_sharded", "l1")
    elif case == "l1 weight":
        w_mc = _mc("interleaved", "l1")
    elif case == "unaligned":
        n = 9720
    elif case == "wide gate":
        n = 6176  # widening past 192 tiles: TT-NN's default is as fast
    else:
        n = 151936  # an LM head
    x, w = _operands(rows, k, n, x_mc, w_mc)
    assert ops.decode_program(x, w, out) is None


@pytest.mark.device
def test_decode_program_matches_ttnn_default_on_device(monkeypatch):
    ttnn = pytest.importorskip("ttnn")
    monkeypatch.setattr(ops, "DECODE_PROGRAM", True)
    import torch

    from tensix_runner.device import open_device

    dev = open_device()
    try:
        torch.manual_seed(0)
        for k, n in ((9728, 2560), (2560, 6144)):
            x = ttnn.from_torch(
                torch.randn(1, 1, 32, k).to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
            )
            w = ttnn.from_torch(
                (torch.randn(k, n) * 0.02).to(torch.bfloat16),
                dtype=ttnn.bfloat4_b,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
            )
            cfg = ops.compute_config("hifi4", matmul=True, device=dev)
            program = ops.decode_program(x, w, ttnn.DRAM_MEMORY_CONFIG)
            assert program is not None
            mine = ttnn.to_torch(
                ttnn.linear(x, w, program_config=program, compute_kernel_config=cfg)
            )
            stock = ttnn.to_torch(ttnn.linear(x, w, compute_kernel_config=cfg))
            assert float((mine.float() - stock.float()).norm() / stock.float().norm()) < 1e-4
    finally:
        ttnn.close_device(dev)
