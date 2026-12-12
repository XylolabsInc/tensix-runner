# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Host-only unit tests for Wave 4 runner changes:
- gpt-oss bfp8 banked MoE eligibility & fidelity selection
- Nemotron-H grouped relu2 prefill & unary relu2 shared_up dispatch
- Multi-chip fast_linear Weight sharding, all_gather, and SwiGLU mesh path
"""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensix_runner import kernels, ops


def test_weight_can_relu2_and_mesh_split_disables_fused_residual(monkeypatch):
    fl = MagicMock(name="fast_linear")
    fl.pack_weight.return_value = {"w": MagicMock(name="w_dev"), "glu": False, "mesh_split": True}
    fl.matmul.return_value = MagicMock(name="out")
    monkeypatch.setattr(kernels, "fast_linear_mod", lambda: fl)

    mesh = SimpleNamespace(get_num_devices=lambda: 2)
    w = kernels.Weight(mesh, torch.zeros(128, 64, dtype=torch.bfloat16), "bfp4")
    assert w.mesh_split is True
    fl.pack_weight.assert_called_once()
    assert fl.pack_weight.call_args.kwargs["mesh_chips"] == 2

    x = SimpleNamespace(shape=(1, 1, 1, 64))
    assert w.can_relu2(x) is True
    assert w.can_relu2(SimpleNamespace(shape=(1, 1, 32, 64))) is False
    w.call_relu2(x, "hifi3", "L1")
    assert fl.matmul.call_args.kwargs["glu_act"] == 2

    # mesh_split weight must not fuse residual before all_gather
    res = MagicMock()
    assert w.can_residual(x, res) is False


def test_ops_matrix_linear_and_swiglu_mesh_fast_linear(monkeypatch):
    t = MagicMock(name="ttnn")
    t.DRAM_MEMORY_CONFIG = "DRAM"
    t.L1_MEMORY_CONFIG = "L1"
    t.bfloat4_b = "bfp4"
    t.bfloat8_b = "bfp8"
    t.bfloat16 = "bf16"
    y_local = SimpleNamespace(shape=(1, 1, 1, 64))
    y_gathered = MagicMock(name="y_gathered")
    y_reduced = MagicMock(name="y_reduced")
    t.all_gather.return_value = y_gathered
    t.all_reduce.return_value = y_reduced
    monkeypatch.setitem(sys.modules, "ttnn", t)

    fl = MagicMock(name="fast_linear")
    fl.pack_weight.side_effect = lambda dev, w, dt, glu_up=None, mesh_chips=1, mesh_axis="col": {
        "w": MagicMock(name="w_dev"),
        "glu": glu_up is not None,
        "mesh_split": mesh_chips > 1 and ((w.shape[1] if mesh_axis == "row" else w.shape[0]) % (32 * mesh_chips) == 0),
        "mesh_axis": mesh_axis if mesh_chips > 1 else "none",
    }
    fl.matmul.return_value = y_local
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(kernels, "fast_linear_mod", lambda: fl)

    mesh = SimpleNamespace(get_num_devices=lambda: 2)
    w = ops.matrix(mesh, torch.zeros(128, 64, dtype=torch.bfloat16), "bfp4")
    assert isinstance(w, kernels.Weight) and w.mesh_split is True

    x = SimpleNamespace(shape=(1, 1, 1, 64))
    y = ops.linear(x, w)
    assert y is y_gathered
    t.all_gather.assert_called_once_with(y_local, dim=3, memory_config="DRAM")

    # SwiGLU on 2-chip mesh uses fused _glu_weight + all_gather + down fast_linear + all_gather
    t.all_gather.reset_mock()
    mlp = ops.SwiGLU(
        mesh,
        torch.zeros(128, 64, dtype=torch.bfloat16),
        torch.zeros(128, 64, dtype=torch.bfloat16),
        torch.zeros(64, 128, dtype=torch.bfloat16),
        ("bfp4", "bfp4", "bfp4"),
    )
    assert mlp._glu_weight is not None and mlp._glu_weight.mesh_split is True
    assert isinstance(mlp.down, kernels.Weight) and mlp.down.mesh_split is True
    out = mlp(x)
    assert mlp.down.mesh_axis == "row"
    assert out is y_reduced
    assert t.all_gather.call_count == 0
    assert t.all_reduce.call_count == 1


def test_gpt_oss_budget_includes_bfp8_kernel_pack():
    from tensix_runner.models import gpt_oss

    c = SimpleNamespace(
        dim=2880,
        intermediate=2880,
        experts=32,
        head_dim=64,
        heads=64,
        kv_heads=8,
        vocab=201088,
    )
    tot_k, mx_k = gpt_oss.dram_budget(c, ["bfp8"] * 24, 4352, head=True, banks=8, kernel=True)
    tot_4, _ = gpt_oss.dram_budget(c, ["bfp4"] * 24, 4352, head=True, banks=8, kernel=True)
    assert tot_k > tot_4 and mx_k > 0
    # 24-layer gpt-oss-20b bfp8-packed fits cleanly in a 4 GiB DRAM bank
    assert tot_k < 4 * (1024**3)
