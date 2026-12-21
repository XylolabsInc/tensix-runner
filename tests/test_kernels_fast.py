# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only unit tests for Blackhole kernel helpers (attn_hpc, fast_linear/fast_rmsnorm toggles)."""

from types import SimpleNamespace

from tensix_runner import kernels


class _FakeDev:
    def __init__(self, x, y):
        self._g = SimpleNamespace(x=x, y=y)

    def compute_with_storage_grid_size(self):
        return self._g


def test_attn_hpc_blackhole_and_wormhole():
    bh = _FakeDev(11, 10)  # 110 cores
    wh = _FakeDev(8, 8)  # 64 cores
    assert kernels.attn_hpc(bh, heads=32, kv_heads=8, head_dim=128) == 1
    assert kernels.attn_hpc(bh, heads=16, kv_heads=4, head_dim=256, gate="blocked") == 1
    assert kernels.attn_hpc(wh, heads=32, kv_heads=8, head_dim=128) == 1
    assert kernels.attn_hpc(wh, heads=64, kv_heads=8, head_dim=64) == 2
    # Very small grid falls back cleanly without exceeding grid capacity
    assert kernels.attn_hpc(_FakeDev(2, 2), heads=32, kv_heads=8, head_dim=128) == 16
    assert kernels.attn_hpc(_FakeDev(3, 1), heads=32, kv_heads=8, head_dim=128) == 32


def test_fast_rmsnorm_mod_returns_module(tmp_path, monkeypatch):
    import sys
    import types

    (tmp_path / "dense_reader").mkdir()
    (tmp_path / "dense_reader" / "fast_rmsnorm.py").write_text("")
    fake_pkg = types.ModuleType("dense_reader")
    fake_mod = types.ModuleType("dense_reader.fast_rmsnorm")
    fake_pkg.fast_rmsnorm = fake_mod
    monkeypatch.setitem(sys.modules, "dense_reader", fake_pkg)
    monkeypatch.setitem(sys.modules, "dense_reader.fast_rmsnorm", fake_mod)
    monkeypatch.setitem(kernels._STATE, "path", tmp_path)
    monkeypatch.delenv("TENSIX_FAST_RMSNORM", raising=False)
    assert kernels.fast_rmsnorm_mod() is fake_mod


def test_attn_col_split():
    bh = _FakeDev(11, 10)  # 110 cores
    assert (
        kernels.attn_col_split(bh, heads=16, kv_heads=2, head_dim=256, rotary_dim=256, hpc=1) == 4
    )
    assert kernels.attn_col_split(bh, heads=8, kv_heads=1, head_dim=512, rotary_dim=512, hpc=1) == 8
    assert (
        kernels.attn_col_split(bh, heads=16, kv_heads=2, head_dim=512, rotary_dim=512, hpc=1) == 4
    )
    assert (
        kernels.attn_col_split(bh, heads=16, kv_heads=8, head_dim=256, rotary_dim=256, hpc=1) == 2
    )
    assert kernels.attn_col_split(bh, heads=32, kv_heads=4, head_dim=64, rotary_dim=64, hpc=1) == 1
    assert kernels.attn_col_split(bh, heads=16, kv_heads=1, head_dim=128, rotary_dim=0, hpc=1) == 4
