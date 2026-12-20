# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Exercise text requests on upload-grid exports with a CPU implementation of TT-NN primitives."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from test_inkling_forward import VOCAB, _export, _reference, device_double  # noqa: F401

from tensix_runner import cli, device, serve_worker
from tensix_runner.export import Export


@pytest.mark.parametrize("variant", ["inkling", "tess"])
def test_upload_grid_discovery_and_slices(tmp_path, variant):
    top, layers = _export(tmp_path, variant)
    files = sorted(p.name for p in tmp_path.iterdir())
    assert cli._download_layout(files, None) == (files, None)
    nested = [f"bfp4/{f}" for f in files]
    assert cli._download_layout(nested, None) == (nested, "bfp4")
    ex = Export(tmp_path)
    try:
        assert ex.shape(ex.head_name) == list(top["unembed.weight"].shape)
        assert ex.dtype(ex.head_name) == "BF16"
        for proj in ("mlp.experts.gate_up", "mlp.experts.down"):
            banks = layers[0][proj]
            parts = ex.projection_parts(0, proj, f"layers.0.{proj}")
            for (_, weight), stored in zip(parts, banks, strict=True):
                assert torch.equal(weight.float().T, stored)
    finally:
        ex.close()


def _dispatch(worker, **request):
    kind, parsed = serve_worker._parse_request(json.dumps(request).encode())
    assert kind == "request", parsed
    if parsed["type"] == "generate":
        worker.queued_ids[parsed["id"]] = 1
    return worker._dispatch(parsed)


@pytest.mark.parametrize("variant", ["inkling", "tess"])
def test_loop_worker_two_prompts(tmp_path, monkeypatch, device_double, variant):  # noqa: F811
    weights = _export(tmp_path, variant)
    monkeypatch.setattr(device, "open_device", lambda *a, **kw: device_double)
    info = device.DeviceInfo("blackhole", (8, 8), 8, 1_499_136, False)
    monkeypatch.setattr(device, "info", lambda _: info)
    lifecycle = []
    monkeypatch.setattr(
        sys.modules["ttnn"], "close_device", lambda _: lifecycle.append("close"), raising=False
    )
    worker = serve_worker._Worker(None)
    replies = []
    monkeypatch.setattr(worker, "_send", replies.append)
    reply = _dispatch(
        worker,
        type="load",
        dir=str(tmp_path),
        max_seq=32,
        device_id=0,
        kernels=False,
        trace=False,
        trace_mb=0,
        passes=3,
    )
    assert reply["type"] == "loaded", reply
    assert (reply["family"], reply["max_seq"]) == ("inkling2_loop", 32)
    assert worker.vocab_size == VOCAB
    options = {"type": "generate", "id": "request", "max_new": 2, "stop_ids": []}
    invalid = _dispatch(worker, tokens=[VOCAB], **options)
    assert invalid["type"] == "error" and "vocabulary" in invalid["msg"]
    for tokens in ([2, 4, 11, 23, 9], [31, 7]):
        replies.clear()
        first = _reference(weights, tokens)[0][-1].argmax().item()
        second = _reference(weights, tokens + [first])[0][-1].argmax().item()
        summary = _dispatch(worker, tokens=tokens, **options)
        assert summary["type"] == "done", summary
        assert [row["t"] for row in replies] == [first, second]
    monkeypatch.setattr(worker.model, "release_trace", lambda: lifecycle.append("release"))
    assert _dispatch(worker, type="unload") == {"type": "unloaded"}
    assert lifecycle == ["release", "close"]


def test_generation_cleanup_on_release_error(monkeypatch):
    calls = []

    def release():
        raise RuntimeError("release failed")

    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_device=calls.append))
    export = SimpleNamespace(close=lambda: calls.append("export"))
    with pytest.raises(RuntimeError, match="release failed"):
        cli._close_generation(export, "device", SimpleNamespace(release_trace=release))
    assert calls == ["device", "export"]


def test_inkling_min_trace_mb_scales_loop_trace_region():
    from tensix_runner.models import min_trace_mb

    assert min_trace_mb(SimpleNamespace(model_type="inkling2_loop")) == 256
    assert min_trace_mb(SimpleNamespace(model_type="inkling2_loop_text")) == 256
    assert min_trace_mb(SimpleNamespace(model_type="qwen3")) == 0
