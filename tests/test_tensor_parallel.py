# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tensor parallel over a 1 x N mesh (--chips N): ops.matrix splits each matrix by its output columns, ops.linear
gathers the products, and a host read of a replicated tensor takes the first chip's copy."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensix_runner import device as device_mod
from tensix_runner import ops


def test_chips_counts_a_mesh_and_a_chip():
    assert device_mod.chips(SimpleNamespace(get_num_devices=lambda: 2)) == 2
    assert device_mod.chips(object()) == 1


def test_matrix_splits_whole_tiles_and_linear_gathers(monkeypatch):
    t = MagicMock(name="ttnn")
    t.as_tensor.side_effect = lambda *a, **k: MagicMock(name="matrix")  # a new tensor per call
    monkeypatch.setitem(sys.modules, "ttnn", t)
    monkeypatch.setattr(ops, "compute_config", MagicMock())  # its cache must not keep mock configs
    mesh = SimpleNamespace(get_num_devices=lambda: 2)
    w = ops.matrix(mesh, torch.zeros(128, 64), "bfp8")  # 128 output columns: 2 tiles a chip
    assert t.as_tensor.call_args.kwargs["mesh_mapper"] is t.ShardTensorToMesh.return_value
    t.ShardTensorToMesh.assert_called_once_with(mesh, dim=-1)
    assert w is not None
    x = MagicMock(name="x")
    y = ops.linear(x, w)
    assert y is t.all_gather.return_value
    assert t.all_gather.call_args.kwargs["dim"] == 3 or t.all_gather.call_args.args[1:] == (3,)
    odd = ops.matrix(mesh, torch.zeros(96, 64), "bfp8")  # 3 tiles do not split in two: kept whole
    assert t.as_tensor.call_args.kwargs["mesh_mapper"] is t.ReplicateTensorToMesh.return_value
    t.all_gather.reset_mock()
    ops.linear(x, odd)
    t.all_gather.assert_not_called()


@pytest.mark.device
def test_two_chip_linear_equals_one_chip():
    ttnn = pytest.importorskip("ttnn")
    try:
        mesh = device_mod.open_device(chips=2)
    except RuntimeError as e:
        pytest.skip(f"no 1 x 2 mesh here: {str(e).splitlines()[0]}")
    try:
        torch.manual_seed(0)
        w = (torch.randn(256, 512) * 0.05).to(torch.bfloat16)  # [out, in]
        x = torch.randn(1, 1, 32, 512).to(torch.bfloat16)
        wt = ops.matrix(mesh, w, "bfp8")
        xt = ttnn.from_torch(
            x,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        got = ttnn.to_torch(ops.linear(xt, wt)).float()
        packed = ttnn.to_torch(
            ttnn.from_torch(w.T.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
        ).float()
        want = x.float() @ packed
        assert got.shape[-1] == 256
        assert float((got - want).norm() / want.norm()) < 0.01
    finally:
        ttnn.close_device(mesh)


def test_gemma4_budget_counts_each_chips_columns():
    from tensix_runner.models.gemma4_memory import Budget

    one, two = Budget(8, 64), Budget(8, 64, chips=2)
    for b in (one, two):
        b.matrix(5376, 21504, "bfp8", split=True)  # a 31B gate: 672 tiles split 336 + 336
        b.matrix(5376, 96, "bfp8", split=True)  # 3 tiles stay whole on every chip
        b.matrix(4096, 512, "bf16", copies=2)  # KV cache: replicated
    whole = Budget(8, 64)
    whole.matrix(5376, 96, "bfp8")
    whole.matrix(4096, 512, "bf16", copies=2)
    assert two.resident - whole.resident == (one.resident - whole.resident) // 2
