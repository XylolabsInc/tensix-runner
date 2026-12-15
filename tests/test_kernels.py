# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The optional tensix-kernels path: a checkout is found or refused on the host; on the device
(TENSIX_KERNELS a tensix-kernels checkout), the dense reader's matmul against ttnn.linear on a
matrix already on its BFP grid, at 1 and 32 rows and with an out dimension that does not divide
over the banks."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensix_runner import kernels


def test_enable_refuses_other_directories(tmp_path):
    with pytest.raises(FileNotFoundError):
        kernels.enable(str(tmp_path))


def test_enable_is_off_without_a_path(monkeypatch):
    monkeypatch.delenv("TENSIX_KERNELS", raising=False)
    assert kernels.enable(None) is False


@pytest.mark.parametrize("tiles,banks,cores_per_bank", [(2, 2, 1), (17, 8, 2), (90, 8, 3)])
def test_moe_pack_uses_nonempty_down_shards(monkeypatch, tiles, banks, cores_per_bank):
    device, gate_up = object(), object()
    down = SimpleNamespace(shape=(32, 96, tiles * 32))
    pack = Mock()
    moe8 = SimpleNamespace(TILE=32, resolve_banks=lambda _: 8, pack=pack)
    monkeypatch.setitem(sys.modules, "moe", SimpleNamespace(moe8=moe8))

    assert kernels.pack_moe(device, gate_up, down, kblock=True) is pack.return_value
    pack.assert_called_once_with(
        device, gate_up, down, banks=banks, cores_per_bank=cores_per_bank, kblock=True
    )


@pytest.mark.parametrize(
    "fmt, env_scan, rescore, want_dtype, want_fid",
    [
        ("bf16", "0", True, "BFP8", "hifi4"),
        ("bfp8", "0", True, "BFP8", "hifi4"),
        ("bfp4", "0", True, "BFP4", "lofi"),
        ("bf16", "1", True, "BFP4", "lofi"),
        ("bf16", "1", False, "BFP8", "hifi4"),
    ],
)
def test_fast_head_scan_dtype_honors_bf16_and_env_override(
    monkeypatch, fmt, env_scan, rescore, want_dtype, want_fid
):
    captured = {}

    class StubFastDeviceHead:
        n_chips = 1

        def __init__(self, device, w, **kw):
            captured.update(kw)

    monkeypatch.setenv("TENSIX_FAST_HEAD_BFP4_SCAN", env_scan)
    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        SimpleNamespace(bfloat4_b="BFP4", bfloat8_b="BFP8"),
    )
    monkeypatch.setitem(
        sys.modules,
        "lm_head_topk.fast_head",
        SimpleNamespace(FastDeviceHead=StubFastDeviceHead),
    )
    dev = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
    )
    kernels.FastHead(dev, torch.zeros((64, 64), dtype=torch.bfloat16), fmt=fmt, rescore=rescore)
    assert captured["dtype"] == want_dtype
    assert captured["fidelity"] == want_fid


@pytest.mark.device
@pytest.mark.parametrize("fmt, out_dim", [("bfp4", 1024), ("bfp8", 1024), ("bf16", 96)])
@pytest.mark.parametrize("rows", [1, 32])
def test_dense_reader_matches_linear(device, monkeypatch, fmt, out_dim, rows):
    import os

    import ttnn

    from tensix_runner import ops
    from tensix_runner.bfp import bfp
    from tensix_runner.pcc import pcc

    if not os.environ.get("TENSIX_KERNELS"):
        pytest.skip("TENSIX_KERNELS names no tensix-kernels checkout")
    g = torch.Generator().manual_seed(rows)
    w = torch.randn(out_dim, 512, generator=g) * 0.05
    if fmt != "bf16":  # on the format's grid, as an export's matrix is
        w = bfp(w.T.contiguous(), {"bfp4": 3, "bfp8": 7}[fmt]).T.contiguous()
    w = w.to(torch.bfloat16)
    x = ttnn.from_torch(
        (torch.randn(1, 1, 32, 512, generator=g) * 0.5).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    plain = ops.matrix(device, w, fmt, kernel=False)
    want = ttnn.to_torch(ops.linear(x, plain)).float()[0, 0, :rows]
    monkeypatch.setitem(kernels._STATE, "dr", None)  # restored after the test: the path stays off
    monkeypatch.setitem(kernels._STATE, "path", None)
    assert kernels.enable()
    dense = ops.matrix(device, w, fmt)
    assert isinstance(dense, kernels.Weight)
    got = ttnn.to_torch(ops.linear(x, dense)).float().reshape(-1, out_dim)[:rows]
    assert got.shape == want.shape
    if device.arch() == ttnn.device.Arch.BLACKHOLE:  # both accumulate in fp32 at HiFi4
        assert torch.equal(got, want)
    else:  # ttnn.linear accumulates in bf16 on the Wormhole here
        assert pcc(got, want) > 0.9999
