# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host unit tests for 4-chip TP4 head planning, fabric ring config, and CCL dispatch."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from tensix_runner import device, kernels, ops


def test_tp_head_plan_divisible_and_group_matched():
    # gemma-4-31B sliding (32/16) and global (32/4) on 4 chips
    assert ops.tp_head_plan(32, 16, 256, 4) == (8, 4, [(0, 4), (4, 8), (8, 12), (12, 16)])
    assert ops.tp_head_plan(32, 4, 512, 4) == (8, 1, [(0, 1), (1, 2), (2, 3), (3, 4)])
    # gemma-4-12B global (16/1) -> every chip owns KV head 0
    assert ops.tp_head_plan(16, 1, 512, 4) == (4, 1, [(0, 1), (0, 1), (0, 1), (0, 1)])
    # medgemma-2-26B / Qwen4-35B (16/2) -> chips 0,1 share KV 0; chips 2,3 share KV 1
    assert ops.tp_head_plan(16, 2, 512, 4) == (4, 1, [(0, 1), (0, 1), (1, 2), (1, 2)])
    # Nemotron-3-Nano (32/2, hd=128) -> chips 0,1 share KV 0; chips 2,3 share KV 1
    assert ops.tp_head_plan(32, 2, 128, 4) == (8, 1, [(0, 1), (0, 1), (1, 2), (1, 2)])
    # gpt-oss-20b (64/8, hd=64)
    assert ops.tp_head_plan(64, 8, 64, 4) == (16, 2, [(0, 2), (2, 4), (4, 6), (6, 8)])
    # phi-4 (40/10) on 4 chips -> incompatible GQA group boundary, returns None cleanly
    assert ops.tp_head_plan(40, 10, 128, 4) is None
    # single chip -> None
    assert ops.tp_head_plan(32, 8, 128, 1) is None


def test_ccl_kwargs_4chip_defaults_and_ring_guard():
    fake = SimpleNamespace(Topology=SimpleNamespace(Linear="LINEAR", Ring="RING"))
    bh_dev = SimpleNamespace(arch=lambda: "Arch.BLACKHOLE")
    wh_dev = SimpleNamespace(arch=lambda: "Arch.WORMHOLE_B0")
    with patch.dict(os.environ, {"TENSIX_CCL_LINKS": "", "TENSIX_CCL_TOPOLOGY": ""}, clear=False):
        assert ops._ccl_kwargs(fake, op="all_gather", n_chips=4, device=bh_dev) == {
            "num_links": 2,
            "topology": "RING",
        }
        assert ops._ccl_kwargs(fake, op="all_reduce", n_chips=4, device=bh_dev) == {
            "num_links": 2,
            "topology": "LINEAR",
        }
        assert ops._ccl_kwargs(fake, op="all_gather", n_chips=4, device=wh_dev) == {
            "topology": "RING",
        }
        assert ops._ccl_kwargs(fake, op="all_reduce", n_chips=4) == {
            "num_links": 2,
            "topology": "LINEAR",
        }
        assert ops._ccl_kwargs(fake, op="all_gather", n_chips=2) == {}
    with patch.dict(
        os.environ, {"TENSIX_CCL_LINKS": "2", "TENSIX_CCL_TOPOLOGY": "ring"}, clear=False
    ):
        # all_gather allows Ring if requested, all_reduce clamps Ring -> Linear
        assert ops._ccl_kwargs(fake, op="all_gather", n_chips=4) == {
            "num_links": 2,
            "topology": "RING",
        }
        assert ops._ccl_kwargs(fake, op="all_reduce", n_chips=4) == {
            "num_links": 2,
            "topology": "LINEAR",
        }


def test_open_device_4chip_ring_with_kernels():
    t = MagicMock()
    rcfg_inst = MagicMock()
    t.FabricRouterConfig.return_value = rcfg_inst
    with (
        patch.dict(sys.modules, ttnn=t),
        patch.object(kernels, "enabled", return_value=True),
        patch.dict(os.environ, {"TENSIX_FABRIC_CONFIG": "", "TENSIX_FABRIC_PKT": ""}, clear=False),
    ):
        os.environ.pop("TENSIX_FABRIC_CONFIG", None)
        os.environ.pop("TENSIX_FABRIC_PKT", None)
        device.open_device(chips=4, trace_region_size=4096)
    assert rcfg_inst.max_packet_payload_size_bytes == 8192
    t.set_fabric_config.assert_called_once_with(
        t.FabricConfig.FABRIC_1D_RING, router_config=rcfg_inst
    )


def test_glm47_export_require_capacity_scales_with_mesh():
    from tensix_runner.models import glm47_export

    fake_view = SimpleNamespace(
        total_bytes_free_per_bank=1_000_000,
        largest_contiguous_bytes_free_per_bank=500_000,
    )
    fake_ttnn = SimpleNamespace(
        BufferType=SimpleNamespace(DRAM="DRAM"),
        get_memory_view=lambda dev, bt: fake_view,
    )
    fake_dev = SimpleNamespace(get_num_devices=lambda: 4)
    fake_info = SimpleNamespace(dram_banks=12)
    with (
        patch.dict(sys.modules, {"ttnn": fake_ttnn}),
        patch("tensix_runner.device.info", return_value=fake_info),
        patch("tensix_runner.device.chips", return_value=4),
        patch("tensix_runner.models.glm47_export.dram_budget", return_value=(2_500_000, 1_200_000)),
    ):
        # 2.5M / 4 * 1.25 = 781,250 <= 1,000,000 and 1.2M / 4 * 1.25 = 375,000 <= 500,000 -> fits!
        glm47_export.require_capacity(fake_dev, None, (0,), True, 1024)


def test_reduce_add_rmsnorm_fast_invokes_ring_all_gather_and_v2():
    from tensix_runner import kernels, ops

    calls = {}

    class _Buf:
        L1 = "L1"
        DRAM = "DRAM"

    class _MC:
        def __init__(self, bt):
            self.buffer_type = bt

    class _T:
        def __init__(self, shape, dev):
            self.shape = shape
            self._dev = dev
            self.dtype = "BF16"
            self.layout = "TILE"

        def device(self):
            return self._dev

        def memory_config(self):
            return _MC(_Buf.L1)

    dev = SimpleNamespace(get_num_devices=lambda: 4, arch=lambda: "Arch.BLACKHOLE")
    y_loc = _T((1, 1, 1, 2048), dev)
    x_res = _T((1, 1, 1, 2048), dev)
    w_norm = SimpleNamespace(shape=(1, 1, 64, 32), dtype="BF16", layout="RM")

    def fake_all_gather(t, *, dim, memory_config, **kw):
        calls["ag_kw"] = kw
        return _T((1, 1, 1, 8192), dev)

    fake_ttnn = SimpleNamespace(
        bfloat16="BF16",
        TILE_LAYOUT="TILE",
        ROW_MAJOR_LAYOUT="RM",
        BufferType=_Buf,
        L1_MEMORY_CONFIG=_MC(_Buf.L1),
        Topology=SimpleNamespace(Linear="LINEAR", Ring="RING"),
        all_gather=fake_all_gather,
        deallocate=lambda t: None,
        to_memory_config=lambda t, mc: t,
    )
    fake_fa = SimpleNamespace(
        reduce_add_rmsnorm_v2=lambda y_all, x_l1, w, eps, memory_config=None: ("S_OUT", "H_OUT")
    )
    with (
        patch.dict(sys.modules, {"ttnn": fake_ttnn}),
        patch.dict(os.environ, {"TENSIX_CCL_LINKS": "", "TENSIX_CCL_TOPOLOGY": ""}, clear=False),
        patch.object(kernels, "bh_fast_aux_mod", return_value=fake_fa),
    ):
        s, h = ops.reduce_add_rmsnorm_fast(y_loc, x_res, w_norm, 1e-6)
    assert (s, h) == ("S_OUT", "H_OUT")
    assert calls["ag_kw"] == {"num_links": 2, "topology": "RING"}


def test_strata_separate_eager_and_capture_try_blocks():
    from tensix_runner.strata import glm53_runner, ling32_runner, qwen38_runner

    class _FakeTTNN:
        def begin_trace_capture(self, dev, cq_id=0):
            return 77

        def end_trace_capture(self, dev, tid, cq_id=0):
            pass

        def deallocate(self, t):
            pass

    fake_ttnn = _FakeTTNN()

    # 1. Eager failure must raise immediately without double-running _decode_body
    for mod, cls_name, fn_name in (
        (qwen38_runner, "Qwen38StageHost", "decode_stage"),
        (ling32_runner, "Ling32StageHost", "decode_stage"),
        (glm53_runner, "Glm53StageHost", "step"),
    ):
        cls = getattr(mod, cls_name)
        s = cls.__new__(cls)
        s.use_trace = True
        s._trace_failed = False
        s._trace = None
        s._trace_in = None
        s._trace_out = None
        s.device = object()
        s.layer_ids = [0]
        s.chips = 4
        s.max_seq = 128
        calls = {"body": 0, "rel": 0}
        s._decode_inputs = lambda *a, **kw: [object()]

        def _boom(*a, calls=calls, **kw):
            calls["body"] += 1
            raise RuntimeError("eager boom")

        s._decode_body = _boom
        s.release_trace = lambda calls=calls: calls.__setitem__("rel", calls["rel"] + 1)
        with patch.dict(sys.modules, {"ttnn": fake_ttnn}):
            try:
                getattr(s, fn_name)(1, 0, None)
                assert False, f"{cls_name}.{fn_name} should have raised"
            except RuntimeError as e:
                assert "eager boom" in str(e)
        assert calls["body"] == 1, f"{cls_name} double-called _decode_body!"
        assert calls["rel"] == 1

    # 2. Capture failure returns eager result when strict_trace=False, raises when strict_trace=True
    for mod, cls_name, fn_name, read_name in (
        (qwen38_runner, "Qwen38StageHost", "decode_stage", "_decode_read_out"),
        (ling32_runner, "Ling32StageHost", "decode_stage", "_read_out"),
        (glm53_runner, "Glm53StageHost", "step", "_read_out"),
    ):
        for strict in (False, True):
            cls = getattr(mod, cls_name)
            s = cls.__new__(cls)
            s.use_trace = True
            s.strict_trace = strict
            s._trace_failed = False
            s._trace = None
            s._trace_in = None
            s._trace_out = None
            s.device = object()
            s.layer_ids = [0]
            s.chips = 4
            s.max_seq = 128
            calls = {"body": 0}
            s._decode_inputs = lambda *a, **kw: [object()]

            def _cap_boom(*a, calls=calls, **kw):
                calls["body"] += 1
                if calls["body"] == 2:
                    raise RuntimeError("capture boom")
                return object()

            s._decode_body = _cap_boom
            setattr(s, read_name, lambda o: 42)
            s.release_trace = lambda s=s: setattr(s, "_trace", None)
            with patch.dict(sys.modules, {"ttnn": fake_ttnn}):
                if strict:
                    try:
                        getattr(s, fn_name)(1, 0, None)
                        assert False, "strict_trace should raise"
                    except RuntimeError as e:
                        assert "capture boom" in str(e)
                else:
                    out = getattr(s, fn_name)(1, 0, None)
                    tok = out[0] if isinstance(out, tuple) else out
                    assert tok == 42
                    assert s._trace_failed is True


def test_strata_bounds_and_partial_addend_guards():
    from tensix_runner.strata import bh_tp4_ops, glm53_runner, ling32_runner

    for mod, cls_name, step_fn in (
        (ling32_runner, "Ling32StageHost", "decode_stage"),
        (glm53_runner, "Glm53StageHost", "step"),
    ):
        cls = getattr(mod, cls_name)
        s = cls.__new__(cls)
        s.max_seq = 16
        with patch.dict(sys.modules, {"ttnn": SimpleNamespace()}):
            try:
                s.prefill_stage([1] * 17, None)
                assert False
            except ValueError:
                pass
            try:
                getattr(s, step_fn)(1, 16, None)
                assert False
            except ValueError:
                pass

    m = bh_tp4_ops.MegatronSwiGLU.__new__(bh_tp4_ops.MegatronSwiGLU)
    try:
        m.forward_partial(None, partial_addend=object(), residual=object())
        assert False
    except ValueError:
        pass


def test_tp4_merge_and_moe_mixer_guards():
    from pathlib import Path

    models = Path(__file__).resolve().parents[1] / "tensix_runner" / "models"

    # GPT-OSS TP4 MoE checks self.mesh_chips (not nonexistent self.model)
    gpt_moe_src = (models / "gpt_oss_moe.py").read_text()
    assert 'getattr(self, "mesh_chips", 0) == 4' in gpt_moe_src
    assert 'getattr(self.model, "n_chips"' not in gpt_moe_src

    # Qwen3.5/Qwen3.6/Qwen4 MoE mixers allow TP4 head sharding (tp_head_plan)
    q35_src = (models / "qwen35.py").read_text()
    assert "if (tp_cand > 1 and not c.moe" not in q35_src
    assert "self.n_chips > 1 and kernels.enabled() and not c.moe" not in q35_src
    q4_src = (models / "qwen4_moe.py").read_text()
    assert "ops.tp_head_plan(c.heads, c.kv_heads, c.head_dim, n_chips) is not None" in q4_src

    # Qwen3.5 MoE prefill (>TILE) reduces routed exactly once; decode uses all_reduce_fast
    q35_moe_src = (models / "qwen35_moe.py").read_text()
    chunk_src = q35_moe_src.split("def _chunk(self, x):")[1].split("def __call__")[0]
    assert chunk_src.count("ttnn.all_reduce(") == 0
    assert chunk_src.count("ops.all_reduce_fast(") == 2

    # Nemotron-H _chunk_banked honors reduce=False when n_sh > 0 and reduces rows>1 once
    nem_src = (models / "nemotron_h.py").read_text()
    cb_src = nem_src.split("def _chunk_banked(")[1].split("def _chunk(")[0]
    assert cb_src.index("if mesh_tp and not reduce:") < cb_src.index("ops.all_reduce_fast(")
    after_down = cb_src.split("moe8.down_rows(")[1]
    # Add the routed and shared partials locally. The common helper owns the one reduction.
    assert "ttnn.all_reduce(" not in after_down
    assert after_down.count("ops.all_reduce_fast(") == 1
    assert after_down.index("reduce=False") < after_down.index("out_part = ttnn.add(")
    assert after_down.index("out_part = ttnn.add(") < after_down.index(
        "ops.all_reduce_fast(out_part,"
    )
