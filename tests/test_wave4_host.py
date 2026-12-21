# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only unit tests for Wave 4 runner changes:
- gpt-oss bfp8 banked MoE eligibility & fidelity selection
- Nemotron-H grouped relu2 prefill & unary relu2 shared_up dispatch
- Multi-chip fast_linear Weight sharding, all_gather, and SwiGLU mesh path
"""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from tensix_runner import kernels, ops


def test_weight_can_relu2_and_mesh_split_disables_fused_residual(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "ttnn", SimpleNamespace(bfloat4_b="bfp4", bfloat8_b="bfp8", bfloat16="bf16")
    )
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
        "mesh_split": mesh_chips > 1
        and ((w.shape[1] if mesh_axis == "row" else w.shape[0]) % (32 * mesh_chips) == 0),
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


def test_swiglu_mesh_gathers_the_gate_when_down_is_column_split(monkeypatch):
    """With row-parallel down off, the fused GLU output is gathered across the mesh before the
    column-split down projection, and the gather is sized by the device's chip count."""
    t = MagicMock(name="ttnn")
    t.DRAM_MEMORY_CONFIG = "DRAM"
    t.L1_MEMORY_CONFIG = "L1"
    t.bfloat4_b = "bfp4"
    t.bfloat8_b = "bfp8"
    t.bfloat16 = "bf16"
    monkeypatch.setitem(sys.modules, "ttnn", t)
    monkeypatch.setenv("TENSIX_MESH_ROW_DOWN", "0")
    mesh = SimpleNamespace(get_num_devices=lambda: 2)
    a_local = SimpleNamespace(shape=(1, 1, 1, 64), device=lambda: mesh)
    gathered = SimpleNamespace(shape=(1, 1, 1, 128), device=lambda: mesh)
    t.all_gather.side_effect = [gathered, MagicMock(name="y")]

    fl = MagicMock(name="fast_linear")
    fl.pack_weight.side_effect = lambda dev, w, dt, glu_up=None, mesh_chips=1, mesh_axis="col": {
        "w": MagicMock(name="w_dev"),
        "glu": glu_up is not None,
        "mesh_split": mesh_chips > 1 and w.shape[0] % (32 * mesh_chips) == 0,
        "mesh_axis": mesh_axis if mesh_chips > 1 else "none",
    }
    fl.matmul.return_value = a_local
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(kernels, "fast_linear_mod", lambda: fl)
    sizes = []
    real_kwargs = ops._ccl_kwargs

    def ccl_kwargs(ttnn, **kw):
        sizes.append(kw["n_chips"])
        return real_kwargs(ttnn, **kw)

    monkeypatch.setattr(ops, "_ccl_kwargs", ccl_kwargs)

    mlp = ops.SwiGLU(
        mesh,
        torch.zeros(128, 64, dtype=torch.bfloat16),
        torch.zeros(128, 64, dtype=torch.bfloat16),
        torch.zeros(64, 128, dtype=torch.bfloat16),
        ("bfp4", "bfp4", "bfp4"),
    )
    assert mlp._glu_weight.mesh_split and mlp.down.mesh_axis == "col"
    mlp(SimpleNamespace(shape=(1, 1, 1, 64)))
    assert t.all_gather.call_args_list[0].args == (a_local,)
    assert t.all_gather.call_args_list[0].kwargs["dim"] == 3
    assert sizes and sizes[0] == 2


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


def test_qwen3_mesh_local_head_top1(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import torch

    from tensix_runner.models.qwen3 import Qwen3

    t = MagicMock(name="ttnn")
    t.DRAM_MEMORY_CONFIG = "DRAM"
    t.ROW_MAJOR_LAYOUT = "RM"
    c0_v, c1_v = MagicMock(name="c0_v"), MagicMock(name="c1_v")
    c0_i, c1_i = MagicMock(name="c0_i"), MagicMock(name="c1_i")
    max_v, idx_l = MagicMock(name="max_v"), MagicMock(name="idx_l")
    t.max.return_value = max_v
    t.argmax.return_value = idx_l
    t.get_device_tensors.side_effect = lambda x: [c0_v, c1_v] if x is max_v else [c0_i, c1_i]
    t.to_torch.side_effect = lambda x: {
        c0_v: torch.tensor([1.5]),
        c1_v: torch.tensor([3.2]),
        c0_i: torch.tensor([7]),
        c1_i: torch.tensor([42]),
    }[x]
    monkeypatch.setitem(sys.modules, "ttnn", t)

    m = Qwen3.__new__(Qwen3)
    m.khead = None
    m.export = SimpleNamespace(head_format="bf16")
    y_local = MagicMock(name="y_local")
    head = MagicMock(name="head", return_value=y_local)
    head.mesh_split = True
    head.mesh_axis = "col"
    head._fast = {"n_out": 131072}
    m.head = head

    h = SimpleNamespace(shape=(1, 1, 1, 5376))
    top = m._head_top1(h)
    assert isinstance(top, tuple) and top == (max_v, idx_l)
    tok = m._read_top1(top)
    assert tok == 131072 + 42
    t.all_gather.assert_not_called()


def test_fast_head_bfp4_scan_and_balanced_share(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import torch

    from tensix_runner import kernels

    fake_ttnn = MagicMock(name="ttnn")
    fake_ttnn.bfloat4_b = "BFP4"
    fake_ttnn.bfloat8_b = "BFP8"
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    captured = {}

    class DummyFDH:
        def __init__(self, device, w, **kw):
            captured["kw"] = kw

    fake_fh_mod = SimpleNamespace(FastDeviceHead=DummyFDH)
    monkeypatch.setitem(sys.modules, "lm_head_topk.fast_head", fake_fh_mod)

    dev = MagicMock()
    dev.compute_with_storage_grid_size.return_value = SimpleNamespace(x=11, y=10)
    dev.dram_grid_size.return_value = SimpleNamespace(x=8, y=1)
    w = torch.zeros(256, 2048, dtype=torch.bfloat16)

    monkeypatch.delenv("TENSIX_FAST_HEAD_BFP4_SCAN", raising=False)
    kernels.FastHead(dev, w, None, fmt="bfp8", rescore=True)
    assert captured["kw"]["dtype"] == "BFP4"
    assert captured["kw"]["fidelity"] == "lofi"
    assert captured["kw"]["top"] == 16
    assert captured["kw"]["share"] == 0.50

    monkeypatch.setenv("TENSIX_FAST_HEAD_BFP4_SCAN", "0")
    kernels.FastHead(dev, w, None, fmt="bfp8", rescore=True)
    assert captured["kw"]["dtype"] == "BFP8"
    assert captured["kw"]["fidelity"] == "hifi4"
    assert captured["kw"]["share"] == 0.50


def test_qwen4_mhc_mega_l1_hyper_and_live_out(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from tensix_runner.models.qwen4_moe import HyperConnection

    fake_ttnn = MagicMock(name="ttnn")
    fake_ttnn.L1_MEMORY_CONFIG = "L1"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    monkeypatch.delenv("TENSIX_MHC_L1_HYPER", raising=False)
    monkeypatch.delenv("TENSIX_MHC_LIVE_OUT", raising=False)

    hc = object.__new__(HyperConnection)
    hc.model = SimpleNamespace(cfg=SimpleNamespace(moe=SimpleNamespace(experts=256, k=8)))
    hc.mega_router = None
    hc.mega_gamma = hc.mega_w_down = hc.mega_w_up = "W"
    hc.use_combine = True
    hc.eps = 1e-6
    hc.lowrank = 256
    hc.mega_banks, hc.mega_cpb = 8, 2
    calls = []
    hc.mega_k = SimpleNamespace(mhc_mega_op=lambda *a, **kw: calls.append(kw) or ("m", "i", "h"))

    hc.decode_mega("H", next_is_mega=True)
    assert calls[-1]["out_mem"] == "L1"
    assert calls[-1]["hyper_mem"] == "L1"
    assert calls[-1]["live_out"] is True

    hc.decode_mega("H", next_is_mega=False)
    assert calls[-1]["out_mem"] == "L1"
    assert calls[-1]["hyper_mem"] == "DRAM"
    assert calls[-1]["live_out"] is False
