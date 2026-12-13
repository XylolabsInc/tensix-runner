# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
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
