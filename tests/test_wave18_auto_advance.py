# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host unit tests for Wave 18 device-side traced decode auto-advance."""

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensix_runner.models.lfm3 import SLIDING, Lfm3
from tensix_runner.models.nanbeige import Nanbeige
from tensix_runner.models.qwen3 import Qwen3
from tensix_runner.models.qwen4_moe import Qwen4Moe
from tensix_runner.models.spark2_5 import Spark2_5


def _make_fake_ttnn():
    t = MagicMock(name="ttnn")
    t.uint32 = "uint32"
    t.int32 = "int32"
    t.ROW_MAJOR_LAYOUT = "RM"
    t.DRAM_MEMORY_CONFIG = "DRAM"

    def _from_torch(arr, dtype=None, layout=None, device=None, memory_config=None):
        return SimpleNamespace(
            data=arr.clone(), dtype=dtype, layout=layout, device_obj=device, mc=memory_config
        )

    t.from_torch.side_effect = _from_torch
    t.to_device.side_effect = lambda h, dev: SimpleNamespace(
        data=h.data.clone(), dtype=h.dtype, layout=h.layout, device_obj=dev
    )
    t.copy_host_to_device_tensor.side_effect = lambda h, d: d.data.copy_(h.data)
    t.begin_trace_capture.return_value = 7
    t.get_device_tensors.side_effect = lambda x: [x, x]
    t.to_torch.side_effect = lambda x: x.data
    t.all_gather.side_effect = lambda x, **kw: SimpleNamespace(
        data=torch.cat([x.data, x.data], dim=-1), dtype=t.uint32, layout="RM"
    )
    return t


@pytest.mark.parametrize("family", [Qwen3, Qwen4Moe, Nanbeige, Spark2_5, Lfm3])
def test_traced_auto_advance_single_and_teacher_forced(monkeypatch, family):
    t = _make_fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", t)

    adv_calls = []
    fake_tr = types.ModuleType("ple.tok_ring")
    fake_tr.history = lambda dev, rows: SimpleNamespace(dtype=t.uint32, data=torch.zeros(rows, 8, dtype=torch.int32))
    fake_tr.advance = lambda cur, idx, ids, hist, limit, *, pick=None: adv_calls.append((cur, idx, ids, limit, pick))
    fake_ple = types.ModuleType("ple")
    fake_ple.tok_ring = fake_tr
    monkeypatch.setitem(sys.modules, "ple", fake_ple)
    monkeypatch.setitem(sys.modules, "ple.tok_ring", fake_tr)

    m = object.__new__(family)
    m.device = object()
    m.n_chips = 1
    m.max_seq = 128
    m.cfg = SimpleNamespace(pad_id=0)
    m._trace = None
    seq = iter([101, 102, 103, 104])
    pick_buf = SimpleNamespace(dtype=t.uint32, data=torch.zeros(32, 32, dtype=torch.int32))
    m.khead = SimpleNamespace(pick_device=lambda h, r: pick_buf, read_pick=lambda p, r: [next(seq)])
    if family is Lfm3:
        m.ropes = {}
        m.layers = {0: SimpleNamespace(kind=SLIDING, mixer=SimpleNamespace(kv=SimpleNamespace(blocks=4)))}

        def step(ids, idx, cur, slide):
            assert cur is slide and idx.dtype == t.uint32 and cur.dtype == t.int32
            return pick_buf

        m._decode_step_traced = step
    else:
        m._decode_step = lambda ids, cur, idx: pick_buf

    # Step 0: warmup + capture
    out0 = m.decode_traced(10, 5)
    assert out0 == 101
    assert m._trace_aa == "single"
    assert m._trace_next == (101, 6)
    assert len(adv_calls) == 2  # warmup + capture
    assert t.copy_host_to_device_tensor.call_count == 0

    # Step 1: sequential -> ZERO H2D copies!
    out1 = m.decode_traced(101, 6)
    assert out1 == 102
    assert t.copy_host_to_device_tensor.call_count == 0
    assert t.execute_trace.call_count == 1

    # Step 2: teacher-forced mismatch -> triggers 3 H2D copies!
    out2 = m.decode_traced(999, 7)
    assert out2 == 103
    assert t.copy_host_to_device_tensor.call_count == 3
    assert m._trace_next == (103, 8)

    # Step 3: back to sequential -> ZERO additional H2D copies!
    out3 = m.decode_traced(103, 8)
    assert out3 == 104
    assert t.copy_host_to_device_tensor.call_count == 3

    m.release_trace()
    assert m._trace is None and m._trace_aa is None and m._trace_next is None and m._trace_hist is None


def test_traced_auto_advance_skips_custom_position_subclass(monkeypatch):
    t = _make_fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", t)

    class CustomPosModel(Qwen3):
        def position(self, pos, device=True, *, rope_pos=None):
            return Qwen3.position(self, pos, device=device, rope_pos=pos + 3)

    fake_tr = types.ModuleType("ple.tok_ring")
    fake_tr.history = lambda dev, rows: SimpleNamespace(dtype=t.uint32)
    fake_tr.advance = MagicMock()
    fake_ple = types.ModuleType("ple")
    fake_ple.tok_ring = fake_tr
    monkeypatch.setitem(sys.modules, "ple", fake_ple)
    monkeypatch.setitem(sys.modules, "ple.tok_ring", fake_tr)

    m = CustomPosModel.__new__(CustomPosModel)
    m.device = object()
    m.n_chips = 1
    m.max_seq = 128
    m.cfg = SimpleNamespace(pad_id=0)
    m._trace = None
    pick_buf = SimpleNamespace(dtype=t.uint32, data=torch.zeros(32, 32, dtype=torch.int32))
    m.khead = SimpleNamespace(pick_device=lambda h, r: pick_buf, read_pick=lambda p, r: [42])
    m._decode_step = lambda ids, cur, idx: pick_buf

    assert m.decode_traced(10, 5) == 42
    assert m._trace_aa is None
    assert fake_tr.advance.call_count == 0


@pytest.mark.parametrize("chips,links", [(2, None), (4, 2), (4, 1)])
def test_traced_auto_advance_mesh(monkeypatch, chips, links):
    monkeypatch.delenv("TENSIX_CCL_LINKS", raising=False)
    monkeypatch.delenv("TENSIX_CCL_TOPOLOGY", raising=False)
    if links == 1:
        monkeypatch.setenv("TENSIX_CCL_LINKS", "1")
        monkeypatch.setenv("TENSIX_CCL_TOPOLOGY", "linear")
    t = _make_fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", t)

    merge_calls = []
    wins = iter([5001, 5002, 5003])

    def _merge(cur, idx, ids, hist, limit, pick_all, shard_v, *, out=None, do_advance=True):
        assert pick_all.data.shape[-1] == 32 * chips
        merge_calls.append((shard_v, limit))
        if len(merge_calls) == 1:
            out.data[0, 0] = next(wins)

    fake_tr = types.ModuleType("ple.tok_ring")
    fake_tr.history = lambda dev, rows: SimpleNamespace(dtype=t.uint32, data=torch.zeros(rows, 8, dtype=torch.int32))
    fake_tr.merge_advance = _merge
    fake_ple = types.ModuleType("ple")
    fake_ple.tok_ring = fake_tr
    monkeypatch.setitem(sys.modules, "ple", fake_ple)
    monkeypatch.setitem(sys.modules, "ple.tok_ring", fake_tr)

    m = Qwen3.__new__(Qwen3)
    m.device = SimpleNamespace(get_num_devices=lambda: chips, arch=lambda: "blackhole")
    t.Topology = SimpleNamespace(Ring="ring", Linear="linear")
    t.all_gather.side_effect = lambda x, **kw: SimpleNamespace(
        data=torch.cat([x.data] * chips, dim=-1), dtype=t.uint32, layout="RM"
    )
    t.get_memory_view.side_effect = AssertionError("allocator in capture")
    # Intentionally omit m.n_chips (like subclasses that don't set it) to prove _chips(device) is used!
    m.max_seq = 128
    m.cfg = SimpleNamespace(pad_id=0)
    m._trace = None
    pick_buf = SimpleNamespace(dtype=t.uint32, data=torch.zeros(1, 1, 32, 32, dtype=torch.int32))
    m.khead = SimpleNamespace(
        n_chips=chips,
        pick_device=lambda h, r: pick_buf,
        read_pick=lambda p, r: [0],
        head=SimpleNamespace(shard_vocab=65536),
    )
    m._decode_step = lambda ids, cur, idx: pick_buf

    def _exec(dev, tid, **kw):
        m._trace_out.data[0, 0] = next(wins)

    t.execute_trace.side_effect = _exec

    assert m.decode_traced(10, 5) == 5001
    assert m._trace_aa == "mesh"
    opts = {"num_links": links, "topology": "ring" if links == 2 else "linear"} if links else {}
    assert [call.kwargs for call in t.all_gather.call_args_list] == [
        {"dim": 3, "memory_config": t.DRAM_MEMORY_CONFIG, **opts}
    ] * 2
    assert m._trace_next == (5001, 6)
    assert t.copy_host_to_device_tensor.call_count == 0

    assert m.decode_traced(5001, 6) == 5002
    assert t.copy_host_to_device_tensor.call_count == 0

    assert m.decode_traced(5002, 7) == 5003
    assert t.copy_host_to_device_tensor.call_count == 0
    m.release_trace()
    assert m._trace_merged_out is None
