# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host unit tests for Wave 18 device-side traced decode auto-advance."""

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensix_runner import generate, kernels
from tensix_runner.models.glm47 import Glm47
from tensix_runner.models.lfm3 import SLIDING, Lfm3
from tensix_runner.models.minicpm5 import MiniCPM5
from tensix_runner.models.muse_glimmer import MuseGlimmer
from tensix_runner.models.nanbeige import Nanbeige
from tensix_runner.models.qwen3 import Qwen3
from tensix_runner.models.qwen4_moe import Qwen4Moe
from tensix_runner.models.qwen35 import Qwen35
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


@pytest.mark.parametrize(
    "family", [Qwen3, Qwen4Moe, Nanbeige, Spark2_5, Lfm3, MuseGlimmer, Glm47, Qwen35]
)
def test_traced_auto_advance_single_and_teacher_forced(monkeypatch, family):
    t = _make_fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", t)

    adv_calls = []
    fake_tr = types.ModuleType("ple.tok_ring")
    fake_tr.history = lambda dev, rows: SimpleNamespace(
        dtype=t.uint32, data=torch.zeros(rows, 8, dtype=torch.int32)
    )
    fake_tr.advance = lambda cur, idx, ids, hist, limit, *, pick=None: adv_calls.append(
        (cur, idx, ids, limit, pick)
    )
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
        m.layers = {
            0: SimpleNamespace(kind=SLIDING, mixer=SimpleNamespace(kv=SimpleNamespace(blocks=4)))
        }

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
    assert (
        m._trace is None and m._trace_aa is None and m._trace_next is None and m._trace_hist is None
    )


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
    fake_tr.history = lambda dev, rows: SimpleNamespace(
        dtype=t.uint32, data=torch.zeros(rows, 8, dtype=torch.int32)
    )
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


@pytest.mark.parametrize(
    "family,chips",
    [(MiniCPM5, 1), (Glm47, 4), (Qwen35, 2), (MuseGlimmer, 1), (MuseGlimmer, 4)],
)
def test_fixed_decode_wraps_ring_and_resumes_teacher_forcing(monkeypatch, family, chips):
    t = _make_fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", t)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.delenv("TENSIX_TRACED_AUTO_ADVANCE", raising=False)
    monkeypatch.delenv("TENSIX_TRACED_MESH_ADVANCE", raising=False)
    m = object.__new__(family)
    m.device = SimpleNamespace(get_num_devices=lambda: chips, arch=lambda: "blackhole")
    m.cfg = SimpleNamespace(pad_id=0)
    m.trace, m._trace, m.max_seq = True, None, 128
    m.khead = (
        None
        if family is MiniCPM5
        else SimpleNamespace(
            n_chips=chips,
            head=SimpleNamespace(shard_vocab=128),
            pick_device=object(),
            read_pick=lambda top, rows: [int(t.to_torch(top).flatten()[0])],
        )
    )
    t.all_gather.side_effect = lambda x, **kw: SimpleNamespace(data=torch.cat([x.data] * chips, -1))
    mc = SimpleNamespace(
        buffer_type=t.BufferType.DRAM, memory_layout=t.TensorMemoryLayout.INTERLEAVED
    )
    captures = []
    t.begin_trace_capture.side_effect = lambda *a, **kw: captures.append(True) or 7

    def step(ids, cur, idx):
        shape = (1, 1, 1, 1) if m.khead is None else (1, 1, 32, 32)
        return SimpleNamespace(
            dtype=t.uint32,
            layout=t.ROW_MAJOR_LAYOUT,
            shape=shape,
            memory_config=lambda: mc,
            data=torch.zeros(shape, dtype=torch.int32),
        )

    def history(dev, rows):
        assert rows == 32
        return SimpleNamespace(shape=(rows, 8), data=torch.full((rows, 8), -1, dtype=torch.int32))

    def advance(cur, idx, ids, hist, limit, *, pick):
        if captures:
            return
        p, token = int(cur.data[0]), int(ids.data[0, 0])
        assert p == idx.data.item() and p < limit
        token = (token * 7 + p) % 113
        cur.data.fill_(p + 1)
        idx.data.fill_(p + 1)
        ids.data[0, 0] = hist.data[(p + 1) % 32, 0] = token
        pick.data.view(-1)[0] = token

    def merge(cur, idx, ids, hist, limit, gathered, shard_vocab, *, out):
        assert gathered.data.shape[-1] == 32 * chips and shard_vocab == 128
        advance(cur, idx, ids, hist, limit, pick=out)

    ring = SimpleNamespace(history=history, advance=advance, merge_advance=merge)
    monkeypatch.setitem(sys.modules, "ple", SimpleNamespace(tok_ring=ring))

    # The first step is run before capture and must return the actual first pick.
    def warm(ids, cur, idx):
        top = step(ids, cur, idx)
        top.data.view(-1)[0] = (int(ids.data[0, 0]) * 7 + int(cur.data[0])) % 113
        return top

    def replay(dev, tid, *, cq_id, blocking):
        assert (dev, tid, cq_id, blocking) == (m.device, 7, 0, False)
        captures.clear()
        ids, cur, idx = m._trace_in
        advance(cur, idx, ids, m._trace_hist, m.max_seq, pick=m._trace_out)

    m._decode_step = warm
    t.execute_trace.side_effect = replay

    def expected(token, start, count):
        result = []
        for p in range(start, start + count):
            token = (token * 7 + p) % 113
            result.append(token)
        return result

    got = generate.decode_fixed(m, 10, 29, 71)
    assert got == expected(10, 29, 71)
    assert m._trace_aa == ("mesh" if chips > 1 else "single")
    assert m._trace_next == (got[-1], 100)
    assert t.execute_trace.call_count == 70 and t.copy_host_to_device_tensor.call_count == 0
    assert t.to_torch.call_count == 4  # warmup and three reads for 32 + 32 + 6
    assert t.all_gather.call_count == (2 if chips > 1 else 0)
    assert generate.decode_fixed(m, 999, 100, 28) == expected(999, 100, 28)
    assert t.copy_host_to_device_tensor.call_count == 3 and m._trace_next[1] == m.max_seq
    with pytest.raises(ValueError, match="context"):
        generate.decode_fixed(m, 123, 128, 1)
    assert t.execute_trace.call_count == 98
    m.release_trace()
    assert m._trace_hist is None and m._trace_next is None


@pytest.mark.parametrize("reason", ["tile", "multi", "l1", "delta", "disabled", "last", "stock"])
def test_minicpm_scalar_feedback_guards(monkeypatch, reason):
    t = _make_fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", t)
    monkeypatch.setattr(kernels, "enabled", lambda: reason != "stock")
    if reason == "disabled":
        monkeypatch.setenv("TENSIX_TRACED_AUTO_ADVANCE", "0")
    m = object.__new__(MiniCPM5)
    m.device, m.cfg, m.max_seq = object(), SimpleNamespace(pad_id=0), 128
    m.trace, m.khead, m._trace, m.delta = True, None, None, int(reason == "delta")
    mc = SimpleNamespace(
        buffer_type=t.BufferType.L1 if reason == "l1" else t.BufferType.DRAM,
        memory_layout=t.TensorMemoryLayout.INTERLEAVED,
    )
    top = SimpleNamespace(
        dtype=t.uint32,
        layout="tile" if reason == "tile" else t.ROW_MAJOR_LAYOUT,
        shape=(2 if reason == "multi" else 1,),
        data=torch.tensor([17]),
        memory_config=lambda: mc,
    )
    m._decode_step = lambda *a: top
    advance = MagicMock()
    monkeypatch.setitem(
        sys.modules, "ple", SimpleNamespace(tok_ring=SimpleNamespace(advance=advance))
    )
    assert m.decode(1, 127 if reason == "last" else 3) == 17
    assert m._trace_aa is None and not advance.called


def test_fixed_decode_excludes_stops_sampling_and_streaming(monkeypatch):
    m = object.__new__(MiniCPM5)
    m.trace, m.max_seq = True, 128
    m.prefill = lambda tokens, **kw: 1
    m.decode = lambda token, pos, **kw: token + 1
    m.sampler = lambda settings: object()
    bulk = MagicMock(return_value=[2, 3, 4])
    monkeypatch.setattr(generate, "decode_fixed", bulk)
    streamed = []
    assert generate.generate(m, [7], 4, stop=(2,))[0] == [1, 2]
    assert generate.generate(m, [7], 4, on_token=streamed.append)[0] == streamed == [1, 2, 3, 4]
    assert generate.generate(m, [7], 4, sampling=object())[0] == [1, 2, 3, 4]
    assert not bulk.called
    assert generate.generate(m, [7], 4)[0] == [1, 2, 3, 4]
    bulk.assert_called_once_with(m, 1, 1, 3)
