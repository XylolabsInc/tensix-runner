# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for admission, excluded requests, and traced decode ownership."""

import hashlib
import json
import re
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from textwrap import dedent
from threading import Event
from types import ModuleType, SimpleNamespace

import pytest

from tensix_runner import (
    cli,
    device,
    generate,
    kernels,
    models,
    serve_worker,
    tp4_dense,
    tp4_exports,
)
from tensix_runner.models import check_batch_support
from tensix_runner.models.muse_glimmer import MuseGlimmer
from tensix_runner.models.qwen3 import Qwen3
from tensix_runner.models.qwen35 import Qwen35
from tensix_runner.tp4_exports import BFP8_EXPORTS, PackedExport

PROMPT_LENGTHS = (31, 32, 33, 127, 128, 129, 511, 512, 513, 4095, 4096, 4097)


class RankMesh:
    shape = (1, 4)

    def arch(self):
        return "blackhole"

    def get_device_ids(self):
        return [0, 1, 2, 3]

    def get_submeshes(self):
        return []

    def get_view(self):
        return SimpleNamespace(is_local=lambda c: True)

    def get_fabric_node_id(self, coord):
        return coord[1]

    def dram_grid_size(self):
        return SimpleNamespace(x=8, y=1)

    def lowest_occupied_compute_l1_address(self):
        return 544


def mock_route():
    return SimpleNamespace(
        device=SimpleNamespace(Arch=SimpleNamespace(BLACKHOLE="blackhole")),
        FabricConfig=SimpleNamespace(FABRIC_1D_RING="ring"),
        Topology=SimpleNamespace(Ring="ring"),
        MeshCoordinate=lambda x, y: (x, y),
        get_fabric_config=lambda mesh: "ring",
        get_num_links=lambda mesh, axis: 2,
        get_forwarding_link_indices=lambda mesh, src, dst: [0, 1],
    )


def test_checks_every_ring_edge_and_the_fabric():
    mesh = RankMesh()
    ttnn = mock_route()
    model = SimpleNamespace(device=mesh)
    plan = SimpleNamespace(gather=(("topology", "ring"), ("num_links", 2)))
    assert tp4_dense._route(ttnn, model, plan)
    ttnn.get_forwarding_link_indices = lambda mesh, src, dst: (
        [0] if (src, dst) == (3, 0) else [0, 1]
    )
    assert not tp4_dense._route(ttnn, model, plan)
    ttnn.get_forwarding_link_indices = lambda *_: [0, 1]
    ttnn.get_fabric_config = lambda _: "linear"
    assert not tp4_dense._route(ttnn, model, plan)


def test_per_rank_l1_and_locked_step_budget(monkeypatch):
    mesh = RankMesh()
    l1 = device.ProgramL1(1024, 1024, 970, 32, (11, 10), "blackhole")
    ttnn = mock_route()
    ttnn.BufferType = SimpleNamespace(L1="L1")
    ttnn.get_allocator_base_address = lambda *a: 32
    ttnn.device.experimental_get_l1_occupied_ranges = lambda mesh, c: (
        {0: [(544, 608)]} if c[1] == 2 else {}
    )
    assert tp4_dense.rank_free_l1(ttnn, mesh, l1) == (1024, 1024, 512, 1024)

    def no_rank_ranges(*_):
        raise RuntimeError("requires AllocatorMode::HYBRID")

    ttnn.device.experimental_get_l1_occupied_ranges = no_rank_ranges
    assert tp4_dense.rank_free_l1(ttnn, mesh, l1) == (512,) * 4

    def not_asked(*_):
        raise AssertionError("asked for ranges of a lockstep mesh")

    ttnn.device.experimental_get_l1_occupied_ranges = not_asked
    mesh.id = lambda: 7
    monkeypatch.setattr(tp4_dense, "LOCKSTEP_MESHES", {7})
    assert tp4_dense.rank_free_l1(ttnn, mesh, l1) == (512,) * 4


def test_export_identity_checks_all_metadata_and_shards(tmp_path):
    blobs = []
    names = ("config.json", "quant4.json", "tensix_pack.json", "model.safetensors.index.json")
    for name in names:
        data = name.encode()
        (tmp_path / name).write_bytes(data)
        blobs.append(hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest())
    spec = PackedExport("example/model", "ref", tuple(blobs), (10, 15))
    for i, size in enumerate(spec.shard_sizes, 1):
        (tmp_path / f"model-{i:05d}-of-00002.safetensors").write_bytes(b"0" * size)
    ex = SimpleNamespace(root=tmp_path, records={"weight": object()})
    assert spec.matches(ex)
    (tmp_path / "config.json").write_bytes(b"config.jsoX")
    assert not spec.matches(ex)
    (tmp_path / "config.json").write_bytes(b"config.json")
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"0" * 14)
    assert not spec.matches(ex)


@pytest.mark.parametrize("exports, bits", [(tp4_exports.BFP4_EXPORTS, 4), (BFP8_EXPORTS, 8)])
def test_listed_exports_are_the_documented_ones(exports, bits):
    text = " ".join((Path(__file__).parents[1] / "docs" / "dense-tp4.md").read_text().split())
    sentence = text[text.index("`bfp4-packed` exports") : text.index("Use TT-NN 0.83.0")]
    part = sentence.split("the `bfp8-packed` export")[0 if bits == 4 else 1]
    names = {
        e.repo.removeprefix("Xylolabs/").removesuffix("-Tenstorrent-Tensix")
        for e in exports.values()
    }
    assert names == set(re.findall(r"(?:Qwen|Muse-Glimmer)[\w.-]*\w", part))
    for e in exports.values():
        assert len(e.revision) == 40 and all(len(b) == 40 for b in e.blob_ids)


def admitted_model(monkeypatch, kind="qwen3_5", ranks=4):
    real = device.ProgramL1(1024, 1024, 970, 32, (11, 10), "blackhole")
    fake_plan = device.DecodePlan(real, ranks, nullcontext, None, (), ())
    model = SimpleNamespace(
        n_chips=ranks,
        export=object(),
        trace=False,
        layers={0: object(), 1: object()},
        final_norm=object(),
        khead=SimpleNamespace(n_chips=4, pick_device=lambda *_: None),
        cfg=SimpleNamespace(dim=5120, layers=2),
        device=RankMesh(),
        _decode_plan=fake_plan,
        _dense_tp4_layers=lambda: True,
        _pack_tp4_weights=lambda _: None,
        _drop_tp4_weights=lambda: None,
    )
    ttnn = mock_route()
    ttnn.synchronize_device = lambda _: None
    ttnn.BufferType = SimpleNamespace(TRACE="trace")
    ttnn.get_memory_view = lambda *a: SimpleNamespace(total_bytes_per_bank=0)
    ttnn.experimental = SimpleNamespace(prepare_generic_op=lambda *_a, **_kw: None)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(device, "program_l1", lambda _: real)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(device, "prepare_decode", lambda m, l1: replace(fake_plan, l1=l1))
    monkeypatch.setattr(tp4_dense, "_route", lambda *a: True)
    monkeypatch.setattr(tp4_dense, "rank_free_l1", lambda *a: (1000,) * 4)
    monkeypatch.setattr(tp4_dense, "_prepare_norms", lambda *a, **k: (960,) * 4)
    monkeypatch.setattr(
        kernels,
        "fast_rmsnorm_mod",
        lambda: SimpleNamespace(tp4_dense_decode_l1_bytes=lambda *a, **k: 640),
    )
    monkeypatch.setattr(
        kernels, "fast_linear_mod", lambda: SimpleNamespace(tp4_decode_scope=lambda: nullcontext)
    )
    monkeypatch.setitem(tp4_exports.BFP4_EXPORTS, kind, SimpleNamespace(matches=lambda _e: True))
    monkeypatch.delenv("TENSIX_TP4_DENSE_CCL", raising=False)
    return model


@pytest.mark.parametrize("kind", ["qwen3_5", "muse_glimmer"])
def test_default_on_and_path_reserved_at_admission(monkeypatch, kind):
    m = admitted_model(monkeypatch, kind)
    tp4_dense.admit(m, kind, post_pre=kind == "muse_glimmer")
    first = tp4_dense.selected(m)
    assert isinstance(first, tp4_dense.Admission)
    monkeypatch.setenv("TENSIX_TP4_DENSE_CCL", "0")
    monkeypatch.setenv("TENSIX_CCL_TOPOLOGY", "linear")
    assert tp4_dense.selected(m) is first
    fresh = admitted_model(monkeypatch, kind)
    monkeypatch.setenv("TENSIX_TP4_DENSE_CCL", "0")
    tp4_dense.admit(fresh, kind, post_pre=kind == "muse_glimmer")
    assert tp4_dense.selected(fresh) is None


@pytest.mark.parametrize("ranks", [1, 2])
def test_fewer_ranks_take_stock_decode(monkeypatch, ranks):
    m = admitted_model(monkeypatch, ranks=ranks)
    tp4_dense.admit(m, "qwen3_5")
    model = object.__new__(Qwen35)
    assert not hasattr(m, "_tp4_reason")
    model.n_chips = ranks
    monkeypatch.setattr(kernels, "enabled", lambda: False)
    monkeypatch.setattr(Qwen3, "_decode_step", lambda *a: "stock")
    assert Qwen35._decode_step(model, 3, 4, 5) == "stock"


@pytest.mark.parametrize("kind", ["qwen3_5", "muse_glimmer"])
def test_other_export_of_same_family_stays_stock(monkeypatch, kind):
    m = admitted_model(monkeypatch, kind)
    monkeypatch.setitem(tp4_exports.BFP4_EXPORTS, kind, SimpleNamespace(matches=lambda _e: False))
    tp4_dense.admit(m, kind, post_pre=kind == "muse_glimmer")
    assert not tp4_dense.admitted(m)
    assert tp4_dense.load_status(m).startswith("DECODE_PATH=stock ")
    assert "not on the list" in tp4_dense.load_status(m)


def test_the_bfp8_export_is_admitted_too(monkeypatch):
    m = admitted_model(monkeypatch, "muse_glimmer")
    monkeypatch.setitem(
        tp4_exports.BFP4_EXPORTS, "muse_glimmer", SimpleNamespace(matches=lambda _e: False)
    )
    monkeypatch.setitem(BFP8_EXPORTS, "muse_glimmer", SimpleNamespace(matches=lambda _e: True))
    tp4_dense.admit(m, "muse_glimmer", post_pre=True)
    assert tp4_dense.admitted(m)


def test_rejects_one_exhausted_rank_and_preserves_stock(monkeypatch):
    m = admitted_model(monkeypatch)
    monkeypatch.setattr(tp4_dense, "rank_free_l1", lambda *a: (1000, 1000, 1000, 608))
    tp4_dense.admit(m, "qwen3_5")
    assert not tp4_dense.admitted(m)
    assert "608" in m._tp4_reason


def test_admission_needs_a_plan_and_recognizes_compile_capacity(monkeypatch):
    m = admitted_model(monkeypatch)
    model_plan, m._decode_plan = m._decode_plan, None
    tp4_dense.admit(m, "qwen3_5")
    assert not tp4_dense.admitted(m)
    m._decode_plan = model_plan

    def overflow(*_a, **_kw):
        raise RuntimeError("Program size (99999) too large for kernel config buffer")

    monkeypatch.setattr(tp4_dense, "_prepare_norms", overflow)
    tp4_dense.admit(m, "qwen3_5")
    assert not tp4_dense.admitted(m)
    assert "99999" in m._tp4_reason


def mark_admitted(model):
    model._tp4 = tp4_dense.Admission(object(), None, (), False, False)
    model._tp4_state = "ready"
    model._tp4_stock_request = False
    return model


def test_image_inputs_release_text_trace_before_vision_allocation(monkeypatch):
    model = mark_admitted(object.__new__(Qwen35))
    model.max_seq, model.n_chips = 64, 4
    model.vision_cfg, model.tower = object(), None
    model._check_mrope = lambda: None
    model.export = SimpleNamespace(config={})
    calls = []
    model.release_trace = lambda: calls.append("release")
    model.embedding = object()
    image = SimpleNamespace(
        start=0, validate=lambda *_: calls.append("validate"), positions=lambda _: (0, 0)
    )
    model.embed, model.ids = lambda x: x, lambda x: x
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    from tensix_runner.models import qwen35

    def vision(*_args, **_kwargs):
        assert tp4_dense.selected(model) is None
        calls.append("vision")
        return lambda *args: (None, [])

    model.device = object()
    monkeypatch.setattr(qwen35, "VisionTower", vision)
    monkeypatch.setattr(qwen35, "splice", lambda *args: None)
    monkeypatch.setattr(qwen35, "image_rope", lambda *args: None)
    model.image_inputs([1, 2], image)
    assert calls == ["validate", "release", "vision"]


def test_speculative_verification_selects_stock(monkeypatch):
    model = mark_admitted(object.__new__(Qwen35))
    model.cfg = SimpleNamespace(moe=False)
    model.release_trace = lambda: None
    monkeypatch.setattr(Qwen3, "verify", lambda m, t, p: (tp4_dense.selected(m), t, p))
    assert model.verify([1, 2, 3], 31) == (None, [1, 2, 3], 31)


def test_batch_does_not_delegate_to_fused_decode(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    model = mark_admitted(object.__new__(MuseGlimmer))
    model.release_trace = lambda: None
    model._validate_batch_args = lambda *_: (1, (0,))
    model.decode = lambda *_: 5 if tp4_dense.selected(model) is None else 99
    assert model.decode_batch([2], [7]) == [5]
    for kind in ("qwen3_5", "muse_glimmer"):
        with pytest.raises(NotImplementedError, match="max_users"):
            check_batch_support(SimpleNamespace(model_type=kind))


@pytest.mark.parametrize("failure", ["body", "end", None])
def test_one_owner_for_each_trace(failure):
    actions = []

    def end(_, i, cq_id):
        actions.append(("end", i))
        if failure == "end":
            raise RuntimeError("end failed")

    ttnn = SimpleNamespace(
        begin_trace_capture=lambda *_a, **_kw: 5,
        end_trace_capture=end,
        release_trace=lambda _, i: actions.append(("release", i)),
    )

    def run():
        with tp4_dense.capture_trace(ttnn, SimpleNamespace(device=None), dense=True) as trace:
            assert trace == 5
            if failure == "body":
                raise RuntimeError("body failed")

    if failure:
        with pytest.raises(RuntimeError, match=failure):
            run()
        assert actions == [("end", 5), ("release", 5)]
    else:
        run()
        assert actions == [("end", 5)]


@pytest.mark.parametrize("n", PROMPT_LENGTHS)
def test_first_traced_step_after_prompt_and_first_replay(monkeypatch, n):
    events = []
    ttnn = ModuleType("ttnn")
    ttnn.to_device = lambda value, dev: value
    ttnn.begin_trace_capture = lambda *_a, **_kw: 71
    ttnn.end_trace_capture = lambda _d, tid, **kw: events.append(("end", tid))
    ttnn.copy_host_to_device_tensor = lambda s, d: events.append(("copy", s))
    ttnn.slice = lambda *args: None
    ttnn.deallocate = lambda *_: None
    ttnn.execute_trace = lambda _d, tid, **kw: events.append(("replay", tid))
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    model = object.__new__(Qwen35)
    model._trace = None
    model.khead = SimpleNamespace(pick_device=lambda *_: None)
    model.device, model.max_seq, model.trace = object(), 4224, True
    mark_admitted(model)
    model.vision_cfg = None
    model.cfg = SimpleNamespace(dim=32)
    model.embed = lambda ids: ids
    model.prefill_layers = lambda x, n: events.append(("prefill", n))
    model.greedy = lambda row, n: [10]
    model.ids = lambda tokens, **kw: tokens[0]
    model.position = lambda pos, **kw: (pos, pos)

    def decode(tok, cur, idx):
        events.append(("decode", tok, cur, idx))
        return 17

    model._decode_step = decode
    model._read_top1 = int
    assert model.prefill([1] * n) == 10
    assert model.decode(10, n) == 17
    assert model._trace == 71
    assert events == [("prefill", n), ("decode", 10, n, n), ("decode", 10, n, n), ("end", 71)]
    assert model.decode(17, n + 1) == 17
    assert events[-4:] == [("copy", 17), ("copy", n + 1), ("copy", n + 1), ("replay", 71)]


@pytest.mark.parametrize(
    ("interrupt_at", "interrupt"),
    [(None, None), ("end", KeyboardInterrupt()), ("release", SystemExit(19))],
)
def test_admitted_stock_mode_owns_unpublished_trace(monkeypatch, interrupt_at, interrupt):
    events = []

    def cleanup_trace(action, tid):
        events.append((action, tid))
        if interrupt_at == action:
            raise interrupt

    ttnn = SimpleNamespace(
        to_device=lambda value, dev: value,
        begin_trace_capture=lambda *_a, **_kw: 71,
        end_trace_capture=lambda _d, tid, **_kw: cleanup_trace("end", tid),
        release_trace=lambda _d, tid: cleanup_trace("release", tid),
        close_device=lambda _: events.append("close"),
        deallocate=lambda _: None,
    )
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setenv("TENSIX_TRACED_AUTO_ADVANCE", "0")
    model = mark_admitted(object.__new__(Qwen35))
    model._tp4_stock_request = True
    model._trace, model.device, model.max_seq, model.trace = None, object(), 64, True
    model.export = SimpleNamespace(close=lambda: None)
    model.khead = SimpleNamespace(pick_device=lambda *_: None)
    model.ids = lambda tokens, **kw: tokens[0]
    model.position = lambda pos, **kw: (pos, pos)
    model._read_top1 = int
    steps = iter([17])

    def step(*args):
        try:
            return next(steps)
        except StopIteration as error:
            raise RuntimeError("capture failed") from error

    model._decode_step = step
    expected = tp4_dense.DenseDecodeError if interrupt is None else type(interrupt)
    with pytest.raises(expected) as raised:
        model.decode(10, 31)
    if interrupt is None:
        assert "capture failed" in str(raised.value)
    else:
        assert raised.value is interrupt and "unusable" in raised.value.__notes__[-1]
    assert events == [("end", 71), ("release", 71), "close"]
    assert model._trace is None and model._tp4_state == "failed"


def cleanup_fixture(monkeypatch, *, fail_at=None):
    calls = []

    def action(name):
        calls.append(name)
        if fail_at == name:
            raise RuntimeError(f"{name} failed")

    ttnn = SimpleNamespace(
        close_device=lambda _: action("mesh"),
        release_trace=lambda *_: action("trace"),
    )
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    model = mark_admitted(object.__new__(Qwen35))
    model._trace, model.device, model.max_seq = 19, object(), 64
    model.export = SimpleNamespace(close=lambda: action("export"))
    return model, calls


@pytest.mark.parametrize("fail_at", ["mesh", "trace"])
def test_failed_close_stays_failed(monkeypatch, fail_at):
    model, calls = cleanup_fixture(monkeypatch, fail_at=fail_at)
    close = model.release_trace if fail_at == "trace" else model.close
    for _ in range(2):
        with pytest.raises(tp4_dense.DenseDecodeError, match=f"{fail_at}.*failed"):
            close()
    with pytest.raises(tp4_dense.DenseDecodeError, match="unusable"):
        model.close()
    cli._close_generation(model.export, model.device, model)
    assert model._tp4_state == "failed"
    assert calls == ["trace", "mesh", "export"]


def test_close_after_success_is_idempotent(monkeypatch):
    model, calls = cleanup_fixture(monkeypatch)
    model.close()
    model.close()
    assert model._tp4_state == "closed"
    assert calls == ["trace", "mesh", "export"]


def test_interrupt_during_native_close_preserves_system_exit(monkeypatch):
    model, calls = cleanup_fixture(monkeypatch)
    exit_now = SystemExit(23)

    def interrupted(*_):
        calls.append("mesh")
        raise exit_now

    sys.modules["ttnn"].close_device = interrupted
    with pytest.raises(SystemExit) as raised:
        model.close()
    assert raised.value is exit_now and model._tp4_state == "failed"
    assert calls == ["trace", "mesh", "export"]


@pytest.mark.parametrize("error", [RuntimeError("capacity"), KeyboardInterrupt(), SystemExit(17)])
def test_dispatched_failure_and_interrupt_end_admitted_use(monkeypatch, error):
    model, calls = cleanup_fixture(monkeypatch)

    @tp4_dense.decode
    def dispatched(m, token, pos):
        calls.append("dispatch")
        raise error

    expected = tp4_dense.DenseDecodeError if isinstance(error, Exception) else type(error)
    with pytest.raises(expected) as raised:
        dispatched(model, 1, 2)
    if not isinstance(error, Exception):
        assert raised.value is error
        assert any("unusable" in note for note in raised.value.__notes__)
    else:
        assert raised.value.__cause__ is error
    assert calls == ["dispatch", "trace", "mesh", "export"]
    with pytest.raises(tp4_dense.DenseDecodeError, match="unusable"):
        dispatched(model, 1, 2)
    assert model._tp4_state == "failed"
    assert calls == ["dispatch", "trace", "mesh", "export"]


@pytest.mark.parametrize("operation", ["draft", "commit"])
@pytest.mark.parametrize("interrupt", [False, True])
def test_speculative_device_failure_disposes_admitted_model(monkeypatch, operation, interrupt):
    model, calls = cleanup_fixture(monkeypatch)
    model._tp4_stock_request = True
    model.prefill_hidden = lambda _: (3, object())
    sys.modules["ttnn"].deallocate = lambda _: None
    error = KeyboardInterrupt() if interrupt else RuntimeError(f"{operation} failed")

    def draft(*args):
        if operation == "draft":
            raise error
        return [4]

    def commit(*args):
        raise error

    model.verify = lambda *_: ([4, 5], object())
    model.commit = commit
    with pytest.raises(KeyboardInterrupt if interrupt else tp4_dense.DenseDecodeError):
        generate.speculate(model, SimpleNamespace(draft=draft), [1], 3, k=1)
    assert calls == ["trace", "mesh", "export"] and model._tp4_state == "failed"


@pytest.mark.parametrize("speculative", [False, True])
def test_host_callback_error_leaves_admitted_model_ready(monkeypatch, speculative):
    model, calls = cleanup_fixture(monkeypatch)
    model._tp4_stock_request = True
    model.prefill = lambda *_a, **_kw: 3
    model.decode = lambda *_a, **_kw: 4
    model.prefill_hidden = lambda _: (3, object())
    model.verify = lambda *_: ([4, 5], object())
    model.commit = lambda n: calls.append(("commit", n))
    sys.modules["ttnn"].deallocate = lambda _: None

    def receive(token):
        calls.append(("token", token))
        if token == 4:
            raise LookupError("host callback failed")

    with pytest.raises(LookupError, match="host callback failed"):
        if speculative:
            mtp = SimpleNamespace(draft=lambda *_: [4])
            generate.speculate(model, mtp, [1], 2, k=1, on_token=receive)
        else:
            generate.generate(model, [1], 2, on_token=receive)
    expected = (
        [("token", 3), ("commit", 1), ("token", 4)] if speculative else [("token", 3), ("token", 4)]
    )
    assert calls == expected and model._tp4_state == "ready"


def test_invalid_requests_leave_admitted_model_ready(monkeypatch):
    model, calls = cleanup_fixture(monkeypatch)
    with pytest.raises(ValueError, match="prompt"):
        model.prefill([])
    with pytest.raises(ValueError, match="prompt"):
        generate.generate(model, [], 0)
    with pytest.raises(ValueError, match="prompt"):
        generate.speculate(model, None, [], 0)
    with pytest.raises(ValueError, match="number of new tokens"):
        generate.generate(model, [2], -1)
    with pytest.raises(ValueError, match="number of new tokens"):
        generate.speculate(model, None, [2], -1)
    for invalid in (-1, True, 2.5):
        with pytest.raises(ValueError):
            generate.decode_fixed(model, 1, 4, invalid)
    with pytest.raises(ValueError, match="interval"):
        generate.decode_fixed(model, 1, 63, 2)
    assert generate.decode_fixed(model, 1, 4, 0) == []
    assert calls == [] and model._trace == 19 and model._tp4_state == "ready"


def test_first_paged_decode_at_prompt_boundaries(device):
    import torch
    import ttnn

    from tensix_runner import ops
    from tensix_runner.kv import PagedKV

    cache = PagedKV(device, 1, 32, 4224)
    sharded = ttnn.create_sharded_memory_config(
        shape=(32, 32),
        core_grid=ttnn.CoreGrid(y=1, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    def tensor(data, mc=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(
            data.bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=mc,
            device=device,
        )

    row = tensor(torch.zeros(1, 1, 1, 32), sharded)
    for n in PROMPT_LENGTHS:
        t = ((n + 2 + 31) // 32) * 32
        values = torch.zeros(1, 1, t, 32)
        values[:, :, n:] = 8
        q = tensor(torch.zeros_like(values))
        v = tensor(values)
        cache.fill(q, v)
        pos = ttnn.from_torch(torch.tensor([n], dtype=torch.int32), device=device)
        cache.update(row, row, pos)
        stored = ttnn.to_torch(cache.v)[:, 0].reshape(-1, 32).contiguous().view(torch.int16)
        target = values.reshape(-1, 32).bfloat16().view(torch.int16)
        target[n] = 0
        assert torch.equal(stored[:t], target), n
        out = cache.attend(row, pos, 32**-0.5, ops.compute_config("hifi4", device=device))
        assert tuple(out.shape) == (1, 1, 1, 32)
        result = ttnn.to_torch(out).contiguous().view(torch.int16)
        assert torch.equal(result, torch.zeros_like(result)), n
        for buffer in (q, v, pos, out):
            ttnn.deallocate(buffer)


@pytest.mark.parametrize("cls", [Qwen35, MuseGlimmer])
@pytest.mark.parametrize("ranks", [1, 2])
def test_stock_model_close_leaves_caller_device_open(monkeypatch, cls, ranks):
    model = object.__new__(cls)
    model.n_chips = ranks
    model.device = object()
    model._trace = 32
    calls = []
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_device=calls.append))
    model.close()
    assert calls == [] and model._trace == 32


@pytest.mark.parametrize("family", ["qwen3", "llama", "mistral"])
def test_stock_release_retries_the_same_trace_id(monkeypatch, family):
    events = []
    model = object.__new__(Qwen3)
    model._trace, model.device = 48, object()

    def release(_, tid):
        events.append(tid)
        if len(events) == 1:
            raise RuntimeError("release failed")

    def stock_load(m, export, device, **kw):
        assert kw["llama"] is (family != "qwen3")

    monkeypatch.setattr(Qwen3, "__init__", stock_load)
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(release_trace=release))
    loaded = models.load(SimpleNamespace(model_type=family), object())
    loaded._trace, loaded.device = model._trace, model.device
    with pytest.raises(RuntimeError, match="release failed"):
        loaded.release_trace()
    assert loaded._trace == 48
    loaded.release_trace()
    assert events == [48, 48] and loaded._trace is None


def test_stock_loads_on_disjoint_devices_do_not_wait(monkeypatch):
    entered, second, release = Event(), Event(), Event()
    export = SimpleNamespace(model_type="qwen3")
    one = SimpleNamespace(get_device_ids=lambda: [0])
    two = SimpleNamespace(get_device_ids=lambda: [1, 2])

    def stock_load(model, ex, dev, **kw):
        if dev is one:
            entered.set()
            assert release.wait(3)
        else:
            second.set()

    monkeypatch.setattr(Qwen3, "__init__", stock_load)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(models.load, export, one)
        assert entered.wait(3)
        other = pool.submit(models.load, export, two)
        try:
            assert second.wait(1)
        finally:
            release.set()
        first.result(timeout=3)
        other.result(timeout=3)


@pytest.mark.parametrize(
    ("command", "family", "chips", "image", "override", "state", "trace_mb"),
    [
        ("run", "qwen3_5", 4, False, None, "enabled", 96),
        ("chat", "muse_glimmer", 4, False, None, "enabled", 96),
        ("bench", "qwen3_5_text", 4, False, None, "enabled", 96),
        ("run", "qwen3_5", 4, False, 64, "enabled", 64),
        ("run", "qwen3_5", 4, False, 112, "enabled", 112),
        ("run", "qwen3_5", 4, False, 0, "enabled", 0),
        ("run", "qwen3_5", 4, True, None, "enabled", 64),
        ("run", "qwen3_5", 4, False, None, "opted out", 64),
        ("run", "muse_glimmer", 4, False, None, "no kernels", 64),
        ("run", "qwen3_5", 4, False, None, "other revision", 64),
        ("run", "qwen3_5", 2, False, None, "enabled", 64),
        ("run", "muse_glimmer", 1, False, None, "enabled", 64),
        ("run", "llama", 4, False, None, "enabled", 64),
    ],
)
def test_public_trace_region_and_image_start(
    monkeypatch, capsys, command, family, chips, image, override, state, trace_mb
):
    mesh = object()
    export = SimpleNamespace(model_type=family, root=SimpleNamespace(name="fixture"))
    loaded = SimpleNamespace()

    def open_mesh(device_id, **kw):
        assert device_id == 0
        assert kw.pop("chips", 1) == chips
        assert kw == {"trace_region_size": trace_mb << 20}
        return mesh

    def load_model(ex, dev, *, max_seq, trace, **opts):
        assert ex is export and dev is mesh and trace
        assert opts == ({"tp4_text": False} if image else {})
        return loaded

    monkeypatch.setattr(device, "open_device", open_mesh)
    monkeypatch.setattr(device, "info", lambda _: "device")
    monkeypatch.setattr(models, "load", load_model)
    monkeypatch.setattr(kernels, "enable", lambda _: None)
    monkeypatch.setattr(kernels, "enabled", lambda: state != "no kernels")
    monkeypatch.setattr(kernels, "where", lambda: "kernels")
    monkeypatch.delenv("TENSIX_KERNELS", raising=False)
    monkeypatch.setenv("TENSIX_TP4_DENSE_CCL", "0" if state == "opted out" else "1")
    for kind in ("qwen3_5", "muse_glimmer"):
        monkeypatch.setitem(
            tp4_exports.BFP4_EXPORTS,
            kind,
            SimpleNamespace(matches=lambda _: state != "other revision"),
        )
    monkeypatch.setattr(cli, "is_chronos3", lambda _: False)
    monkeypatch.setattr(cli, "_text_only", lambda _: None)
    monkeypatch.setattr(cli, f"cmd_{command}", lambda a: cli._open_model(a, export))
    args = [command, "FOLDER", "--chips", str(chips), "--trace"]
    if command == "run":
        args.insert(2, "Write one sentence.")
    if state != "no kernels":
        args += ["--kernels", "PATH"]
    if override is not None:
        args += ["--trace-mb", str(override)]
    if image:
        args += ["--image", "picture.png"]
    assert cli.main(args) == (export, mesh, loaded)
    assert "DECODE_PATH" not in capsys.readouterr().out


@pytest.mark.parametrize("override", [None, 64, 128])
def test_public_serve_passes_trace_defaults_to_worker(monkeypatch, capsys, override):
    recorded = []

    def serve(load, *, kernels_path):
        recorded.append((load, kernels_path))
        return 0

    monkeypatch.setattr(serve_worker, "main", serve)
    args = ["serve", "FOLDER", "--chips", "4", "--kernels", "PATH", "--trace"]
    if override is not None:
        args += ["--trace-mb", str(override)]
    assert cli.main(args) == 0
    load, path = recorded[0]
    assert path == "PATH" and load["dir"] == "FOLDER"
    assert load["chips"] == 4 and load["trace"] is True and load["kernels"] is True
    assert load.get("trace_mb") == override
    assert capsys.readouterr().out == ""


def test_stock_worker_still_requires_trace_mb():
    load = {
        "type": "load",
        "dir": "FOLDER",
        "max_seq": 128,
        "device_id": 0,
        "kernels": False,
        "trace": True,
    }
    status, error = serve_worker._parse_request(json.dumps(load).encode())
    assert status == "error" and error["msg"] == "invalid or missing trace_mb"
    load["trace_mb"] = 64
    assert serve_worker._parse_request(json.dumps(load).encode()) == ("request", load)


@pytest.mark.parametrize("kind", ["qwen3_5", "muse_glimmer"])
@pytest.mark.parametrize(
    ("override", "switch", "expected"), [(None, "1", 96), (64, "1", 64), (None, "0", 64)]
)
def test_worker_load_four_chip_trace_region(monkeypatch, capsys, kind, override, switch, expected):
    from tensix_runner import export as export_module

    export = SimpleNamespace(
        model_type=kind,
        text_config={"vocab_size": 1024},
        close=lambda: None,
    )
    model = SimpleNamespace(max_seq=128)
    mesh = object()

    def open_mesh(dev, **opts):
        assert dev == 0 and opts == {"trace_region_size": expected << 20, "chips": 4}
        return mesh

    def load_model(ex, dev, **opts):
        assert ex is export and dev is mesh
        assert opts == {"max_seq": 128, "trace": True}
        model._tp4_reason = "admitted" if expected == 96 else "stock selection"
        model._tp4_admission_seconds = 0.5
        if expected == 96:
            mark_admitted(model)
        return model

    monkeypatch.setattr(export_module, "Export", lambda _: export)
    monkeypatch.setattr(serve_worker.image_api, "is_image_export", lambda _: False)
    monkeypatch.setattr(serve_worker, "is_chronos3", lambda _: False)
    monkeypatch.setattr(serve_worker, "check_modes", lambda *a, **kw: None)
    monkeypatch.setattr(kernels, "enable", lambda path: path == "PATH")
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(tp4_dense, "matches_export", lambda ex: ex is export)
    monkeypatch.setenv("TENSIX_TP4_DENSE_CCL", switch)
    monkeypatch.setattr(device, "open_device", open_mesh)
    monkeypatch.setattr(
        device,
        "info",
        lambda _: SimpleNamespace(
            arch="blackhole",
            grid=(10, 9),
            dram_banks=8,
            l1_bytes=1024,
            simulator=True,
        ),
    )
    monkeypatch.setattr(models, "load", load_model)
    load = {
        "type": "load",
        "dir": "FOLDER",
        "max_seq": 128,
        "chips": 4,
        "device_id": 0,
        "kernels": True,
        "trace": True,
    }
    if override is not None:
        load["trace_mb"] = override
    status, request = serve_worker._parse_request(json.dumps(load).encode())
    assert status == "request"
    worker = serve_worker._Worker(None, kernels_path="PATH")
    reply = worker._load(request)
    assert reply["type"] == "loaded" and worker.model is model
    output = capsys.readouterr()
    assert output.out == ""
    assert f"DECODE_PATH={'tp4-dense' if expected == 96 else 'stock'}" in output.err


def test_serve_cli_preloads_and_replies_to_hello():
    script = dedent("""\
        import sys
        from types import SimpleNamespace
        from tensix_runner import cli, device, export, kernels, models, serve_worker, tp4_dense

        ex = SimpleNamespace(model_type="qwen3_5", text_config={"vocab_size": 100}, close=lambda: None)
        export.Export = lambda path: ex
        serve_worker.image_api.is_image_export = lambda path: False
        serve_worker.is_chronos3 = lambda path: False
        serve_worker.check_modes = lambda *args, **kw: None
        kernels.enable = lambda path: path == "PATH"
        kernels.enabled = lambda: True
        tp4_dense.requested = lambda: True
        tp4_dense.matches_export = lambda value: value is ex
        mesh = object()

        def open_device(device_id, **kw):
            assert device_id == 0 and kw == {"trace_region_size": 96 << 20, "chips": 4}
            return mesh

        def load_model(ex, dev, **kw):
            assert dev is mesh and kw == {"max_seq": 2048, "trace": True}
            return SimpleNamespace(max_seq=2048, _tp4=tp4_dense.Admission(None, None, (), True, True),
                _tp4_state="ready", _tp4_reason="admitted", _tp4_admission_seconds=0.5,
                device=mesh, export=ex)

        device.open_device = open_device
        device.info = lambda dev: SimpleNamespace(arch="blackhole", grid=(10, 9), dram_banks=8,
            l1_bytes=1024, simulator=True)
        models.load = load_model
        sys.modules["ttnn"] = SimpleNamespace(close_device=lambda dev: None)
        raise SystemExit(cli.main(["serve", "FOLDER", "--chips", "4", "--kernels", "PATH", "--trace"]))
        """)

    def frame(request):
        payload = json.dumps(request).encode()
        return struct.pack("<I", len(payload)) + payload

    result = subprocess.run(
        [sys.executable, "-c", script],
        input=frame({"type": "hello", "proto": 1}) + frame({"type": "exit"}),
        capture_output=True,
        timeout=20,
        check=True,
    )
    size = struct.unpack("<I", result.stdout[:4])[0]
    reply = json.loads(result.stdout[4:])
    assert len(result.stdout) == size + 4
    assert reply["type"] == "hello" and reply["device"]["arch"] == "blackhole"
    assert b"DECODE_PATH=tp4-dense" in result.stderr


@pytest.mark.parametrize("missing", ["prepare_generic_op", "allocator", "runtime"])
def test_admission_declines_before_dispatch(monkeypatch, missing):
    model = admitted_model(monkeypatch)

    def broken(*args, **kwargs):
        raise RuntimeError(f"{missing} unavailable")

    if missing == "prepare_generic_op":
        del sys.modules["ttnn"].experimental.prepare_generic_op
    elif missing == "allocator":
        monkeypatch.setattr(tp4_dense, "rank_free_l1", broken)
    else:
        monkeypatch.setattr(tp4_dense, "_prepare_norms", broken)
    tp4_dense.admit(model, "qwen3_5")
    assert not tp4_dense.admitted(model)
    assert missing in model._tp4_reason


@pytest.mark.parametrize(
    ("fixed_mb", "accepted"), [(0, True), (64, False), (96, True), (112, True)]
)
def test_python_admission_reads_the_open_trace_region(monkeypatch, fixed_mb, accepted):
    model = admitted_model(monkeypatch)
    model.trace = True
    ttnn = sys.modules["ttnn"]
    ttnn.get_memory_view = lambda mesh, kind: SimpleNamespace(total_bytes_per_bank=fixed_mb << 17)
    tp4_dense.admit(model, "qwen3_5")
    assert tp4_dense.admitted(model) is accepted
    if not accepted:
        assert "96 MiB" in model._tp4_reason


@pytest.mark.parametrize("cause", ["no-kernels", "partial", "no-head"])
def test_non_candidates_name_no_decode_path(monkeypatch, capsys, cause):
    model = admitted_model(monkeypatch)
    if cause == "no-kernels":
        monkeypatch.setattr(kernels, "enabled", lambda: False)
    elif cause == "partial":
        model.layers.pop(1)
    else:
        model.final_norm = model.khead = None
    tp4_dense.admit(model, "qwen3_5")
    cli._report_kernels(model)
    assert not tp4_dense.admitted(model) and not hasattr(model, "_tp4_reason")
    output = capsys.readouterr().out
    assert output.startswith("KERNELS=") and "DECODE_PATH" not in output


def test_fallback_to_stock_lm_head_reports_reason(monkeypatch, capsys):
    model = admitted_model(monkeypatch)
    model.head, model.khead = object(), None
    tp4_dense.admit(model, "qwen3_5")
    cli._report_kernels(model)
    assert not tp4_dense.admitted(model)
    output = capsys.readouterr().out
    assert "DECODE_PATH=stock" in output and "needs the four-rank device LM head" in output


def test_admitted_sdpa_allocation_failure_is_not_retried(monkeypatch):
    from tensix_runner.kv import PagedKV

    cache = object.__new__(PagedKV)
    cache.k, cache.v, cache._sdpa = object(), object(), None
    cache.table = lambda users: None
    mem = []
    failure = (
        "Statically allocated circular buffers in program 7 clash with L1 buffers on core range 0."
    )

    def attend(*a, **kw):
        mem.append(kw["memory_config"])
        if kw["memory_config"] == "l1":
            raise RuntimeError(failure)
        return "stock DRAM"

    fake = SimpleNamespace(
        transformer=SimpleNamespace(paged_scaled_dot_product_attention_decode=attend),
        L1_MEMORY_CONFIG="l1",
        DRAM_MEMORY_CONFIG="dram",
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    l1 = device.ProgramL1(1024, 1024, 970, 32, (11, 10), "blackhole")
    plan = device.DecodePlan(l1, 4, None, None, (), (), fast_linear=object())
    token = device._active.set(plan)
    try:
        with pytest.raises(RuntimeError, match="clash"):
            cache.attend(None, None, 1.0, None, prefer_l1=True)
    finally:
        device._active.reset(token)
    assert mem == ["l1"]
    assert cache.attend(None, None, 1.0, None, prefer_l1=True) == "stock DRAM"
    assert mem[-2:] == ["l1", "dram"]
