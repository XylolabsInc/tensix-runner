# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for Chronos-3 forecasting over the protocol 1 worker."""

import json
import math
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import save_file

from tensix_runner import device, models, serve_worker
from tensix_runner.models import chronos3_export as layout


def _chronos3_config(dimensions):
    return {
        **dict(zip(("num_layers", "d_model", "d_ff", "num_heads"), dimensions, strict=True)),
        "model_type": "chronos3",
        "architectures": ["Chronos3Model"],
        "chronos_pipeline_class": "Chronos3Pipeline",
        "dtype": "bfloat16",
        "d_kv": 64,
        "dropout_rate": 0.0,
        "layer_norm_epsilon": 1e-6,
        "rope_theta": 10000.0,
        "logn_ref_time": 129,
        "logn_ref_group": 16,
        "use_aggregation_head": True,
        "aggregation_head_num_layers": 2,
        "chronos_config": {
            "context_length": 32768,
            "input_patch_size": 16,
            "input_patch_stride": 16,
            "output_patch_size": 16,
            "max_output_patches": 64,
            "time_encoding_scale": 8192,
            "use_arcsinh": True,
            "use_reg_token": True,
            "quantiles": list(layout.QUANTILES),
        },
        "text_config": {
            "embed_dim": 1024,
            "embedding_model_id": "Qwen/Qwen3-Embedding-0.6B",
            "max_position_row_tokens": 7,
            "max_series_tokens": 41,
            "num_row_tags": 11,
            "scale_hint_distance": 10.0,
            "text_version": 1,
        },
    }


@pytest.fixture
def chronos3_export(tmp_path, monkeypatch):
    dimensions = (1, 32, 64, 1)
    monkeypatch.setitem(layout.SIZES, dimensions, "tiny")
    cfg = _chronos3_config(dimensions)
    shards = {}
    for name, shape in layout._shapes(layout.Config.read(cfg)).items():
        shards.setdefault(layout._shard(name), {})[name] = torch.ones(shape, dtype=torch.bfloat16)
    weights = {}
    for shard, tensors in shards.items():
        save_file(tensors, tmp_path / shard)
        weights.update(dict.fromkeys(tensors, shard))
    manifest = {
        "family": "chronos3",
        "model": "chronos-3-tiny",
        "source_model": "amazon/chronos-3-tiny",
        "source_revision": "1" * 40,
        "variant": "bfp4",
        "rounding": {
            "method": "exp",
            "formats": ["bfp4"],
            "exponent_offsets": [-1, 0],
            "damp": 0.1,
        },
        "calibration": {**layout.CALIBRATION, "applied": True},
        "quantile_increment_scale": layout._scales(),
        "layers": {
            "0": {
                name: {"format": "bfp8" if name in layout.ATTENTION else "bfp4", "online": False}
                for name in layout.ATTENTION + layout.MLP
            }
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "quant4.json").write_text(json.dumps(manifest))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"quant4": "bfp4"}, "weight_map": weights})
    )
    return tmp_path


@pytest.fixture
def stub_device(monkeypatch):
    closed = []
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_device=closed.append))
    opened = []

    def open_device(device_id, trace_region_size=0):
        handle = SimpleNamespace(device_id=device_id, trace_region_size=trace_region_size)
        opened.append(handle)
        return handle

    monkeypatch.setattr(device, "open_device", open_device)
    monkeypatch.setattr(
        device,
        "info",
        lambda handle: SimpleNamespace(
            arch="blackhole", grid=(8, 8), dram_banks=8, l1_bytes=1572864, simulator=True
        ),
    )
    return SimpleNamespace(opened=opened, closed=closed)


def _send_request(worker, request):
    payload = json.dumps(request).encode("utf-8") if isinstance(request, dict) else request
    action, parsed = serve_worker._parse_request(payload)
    if action == "error":
        return parsed
    if parsed["type"] in ("generate", "forecast"):
        worker.queued_ids[parsed["id"]] = worker.queued_ids.get(parsed["id"], 0) + 1
    return worker._dispatch(parsed)


def _load_chronos3(worker, path, *, trace=False, kernels=False):
    return _send_request(
        worker,
        {
            "type": "load",
            "dir": str(path),
            "max_seq": 1024,
            "trace": trace,
            "trace_mb": 0,
            "device_id": 0,
            "kernels": kernels,
        },
    )


def test_worker_hello_advertises_forecast_before_load():
    worker = serve_worker._Worker(None)
    hello = _send_request(worker, {"type": "hello", "proto": 1})
    assert hello["type"] == "hello"
    assert hello["features"] == [
        "image",
        "image_generation",
        "forecast",
        "embed",
        "transcribe",
        "speech",
        "audio_start",
    ]
    assert hello["device"] is None


def test_worker_loads_and_unloads_chronos3(chronos3_export, stub_device, monkeypatch):
    load_model = MagicMock(side_effect=AssertionError("models.load should not run during load"))
    monkeypatch.setattr(models, "load", load_model)
    worker = serve_worker._Worker(None)
    reply = _load_chronos3(worker, chronos3_export)
    assert reply["type"] == "loaded"
    assert reply["family"] == "chronos3"
    assert reply["max_seq"] == 8192
    assert reply["seconds"] >= 0.0
    assert reply["device"] == {
        "arch": "blackhole",
        "grid": [8, 8],
        "dram_banks": 8,
        "l1_bytes": 1572864,
        "simulator": True,
    }
    assert len(stub_device.opened) == 1
    assert stub_device.opened[0].trace_region_size == 0
    load_model.assert_not_called()

    hello = _send_request(worker, {"type": "hello", "proto": 1})
    assert hello["device"] == reply["device"]

    assert _send_request(worker, {"type": "unload"}) == {"type": "unloaded"}
    assert len(stub_device.closed) == 1
    assert _send_request(worker, {"type": "hello", "proto": 1})["device"] is None


@pytest.mark.parametrize("trace,kernels", [(True, False), (False, True), (True, True)])
def test_worker_load_chronos3_refuses_trace_and_kernels(
    chronos3_export, stub_device, trace, kernels
):
    worker = serve_worker._Worker(None)
    reply = _load_chronos3(worker, chronos3_export, trace=trace, kernels=kernels)
    assert reply["type"] == "error" and reply["kind"] == "load"
    assert stub_device.opened == []
    assert worker.export is None and worker.device_handle is None


def test_worker_forecast_reply_shape_and_reuse(chronos3_export, stub_device, monkeypatch):
    calls = []

    class StubChronos:
        def __init__(self, horizon):
            self.horizon = horizon

        def forecast(self, histories):
            calls.append(("forecast", histories))
            out = []
            for idx, row in enumerate(histories):
                base = float(row[-1]) + idx
                q = torch.full((len(layout.QUANTILES), self.horizon), base, dtype=torch.float32)
                m = torch.full((self.horizon,), base + 0.5, dtype=torch.float32)
                out.append((q, m))
            return out

    def fake_load(export, dev, *, lengths, horizon):
        calls.append(("load", export.model_type, lengths, horizon))
        return StubChronos(horizon)

    monkeypatch.setattr(models, "load", fake_load)
    worker = serve_worker._Worker(None)
    assert _load_chronos3(worker, chronos3_export)["type"] == "loaded"

    reply = _send_request(
        worker,
        {"type": "forecast", "id": "f1", "series": [[1, 2.5], [-3.0, 0.0, 4.0]], "horizon": 3},
    )
    assert reply["type"] == "forecast_result"
    assert reply["id"] == "f1"
    assert reply["levels"] == list(layout.QUANTILES)
    assert len(reply["quantiles"]) == 2
    assert len(reply["quantiles"][0]) == len(layout.QUANTILES)
    assert len(reply["quantiles"][0][0]) == 3
    assert reply["quantiles"][0][0] == [2.5, 2.5, 2.5]
    assert reply["quantiles"][1][0] == [5.0, 5.0, 5.0]
    assert reply["mean"] == [[3.0, 3.0, 3.0], [5.5, 5.5, 5.5]]
    assert reply["seconds"] >= 0.0
    json.dumps(reply, allow_nan=False)
    assert calls == [
        ("load", "chronos3", [2, 3], 3),
        ("forecast", [[1, 2.5], [-3.0, 0.0, 4.0]]),
    ]

    second = _send_request(
        worker, {"type": "forecast", "id": "f2", "series": [[7.0]], "horizon": 1}
    )
    assert second["type"] == "forecast_result" and second["id"] == "f2"
    assert second["mean"] == [[7.5]]


def test_worker_forecast_null_values_become_nan(chronos3_export, stub_device, monkeypatch):
    seen = []

    class StubChronos:
        def __init__(self, horizon):
            self.horizon = horizon

        def forecast(self, histories):
            seen.append(("forecast", histories))
            return [
                (
                    torch.zeros((len(layout.QUANTILES), self.horizon), dtype=torch.float32),
                    torch.zeros((self.horizon,), dtype=torch.float32),
                )
                for _ in histories
            ]

    def fake_load(export, dev, *, lengths, horizon):
        seen.append(("load", lengths, horizon))
        return StubChronos(horizon)

    monkeypatch.setattr(models, "load", fake_load)
    worker = serve_worker._Worker(None)
    assert _load_chronos3(worker, chronos3_export)["type"] == "loaded"

    reply = _send_request(
        worker,
        {"type": "forecast", "id": "f1", "series": [[None, 2.5, None], [1, None]], "horizon": 2},
    )
    assert reply["type"] == "forecast_result"
    assert reply["id"] == "f1"
    json.dumps(reply, allow_nan=False)
    assert seen[0] == ("load", [3, 2], 2)
    histories = seen[1][1]
    assert len(histories) == 2
    assert math.isnan(histories[0][0]) and histories[0][1] == 2.5 and math.isnan(histories[0][2])
    assert histories[1][0] == 1.0 and math.isnan(histories[1][1])


@pytest.mark.parametrize(
    "payload,expected_id,match",
    [
        ({"type": "forecast", "series": [[1.0]], "horizon": 2}, None, "id"),
        ({"type": "forecast", "id": 123, "series": [[1.0]], "horizon": 2}, None, "id"),
        ({"type": "forecast", "id": "f1", "horizon": 2}, "f1", "series"),
        ({"type": "forecast", "id": "f1", "series": {}, "horizon": 2}, "f1", "series"),
        ({"type": "forecast", "id": "f1", "series": [], "horizon": 2}, "f1", "series"),
        ({"type": "forecast", "id": "f1", "series": [[1.0]] * 1025, "horizon": 2}, "f1", "series"),
        ({"type": "forecast", "id": "f1", "series": [1.0], "horizon": 2}, "f1", "series"),
        ({"type": "forecast", "id": "f1", "series": [[]], "horizon": 2}, "f1", "series"),
        ({"type": "forecast", "id": "f1", "series": [[1.0] * 8193], "horizon": 2}, "f1", "series"),
        ({"type": "forecast", "id": "f1", "series": [[True]], "horizon": 2}, "f1", "series"),
        ({"type": "forecast", "id": "f1", "series": [["1.0"]], "horizon": 2}, "f1", "series"),
        ({"type": "forecast", "id": "f1", "series": [[None]], "horizon": 2}, "f1", "series"),
        ({"type": "forecast", "id": "f1", "series": [[None, None]], "horizon": 2}, "f1", "series"),
        (
            {"type": "forecast", "id": "f1", "series": [[1.0], [None, None]], "horizon": 2},
            "f1",
            "series",
        ),
        ({"type": "forecast", "id": "f1", "series": [[None, True]], "horizon": 2}, "f1", "series"),
        ({"type": "forecast", "id": "f1", "series": [[None, "1.0"]], "horizon": 2}, "f1", "series"),
        ({"type": "forecast", "id": "f1", "series": [[None, 1e40]], "horizon": 2}, "f1", "series"),
        (
            {"type": "forecast", "id": "f1", "series": [[None] * 8192 + [1.0]], "horizon": 2},
            "f1",
            "series",
        ),
        ({"type": "forecast", "id": "f1", "series": [[1e40]], "horizon": 2}, "f1", "series"),
        ({"type": "forecast", "id": "f1", "series": [[1.0]]}, "f1", "horizon"),
        ({"type": "forecast", "id": "f1", "series": [[1.0]], "horizon": True}, "f1", "horizon"),
        ({"type": "forecast", "id": "f1", "series": [[1.0]], "horizon": 1.5}, "f1", "horizon"),
        ({"type": "forecast", "id": "f1", "series": [[1.0]], "horizon": 0}, "f1", "horizon"),
        ({"type": "forecast", "id": "f1", "series": [[1.0]], "horizon": -4}, "f1", "horizon"),
        ({"type": "forecast", "id": "f1", "series": [[1.0]], "horizon": 1025}, "f1", "horizon"),
        (b'{"type":"forecast","id":"f1","series":[[NaN]],"horizon":2}', None, "JSON"),
        (b'{"type":"forecast","id":"f1","series":[[Infinity]],"horizon":2}', None, "JSON"),
        (b'{"type":"forecast","id":"f1","series":[[-Infinity]],"horizon":2}', None, "JSON"),
        (b'{"type":"forecast","id":"f1","series":[[1e309]],"horizon":2}', "f1", "series"),
    ],
)
def test_worker_forecast_validation(payload, expected_id, match):
    worker = serve_worker._Worker(None)
    reply = _send_request(worker, payload)
    assert reply["type"] == "error"
    assert reply["kind"] == "protocol"
    assert reply.get("id") == expected_id
    assert match in reply["msg"]


def test_worker_forecast_requires_loaded_chronos3(stub_device):
    worker = serve_worker._Worker(None)
    unloaded = _send_request(
        worker, {"type": "forecast", "id": "f0", "series": [[1.0]], "horizon": 2}
    )
    assert (unloaded["type"], unloaded["kind"], unloaded["id"]) == ("error", "state", "f0")

    text_model = SimpleNamespace(max_seq=64)
    worker.export = SimpleNamespace(model_type="qwen3", close=lambda: None)
    worker.model = text_model
    worker.vocab_size = 16
    wrong = _send_request(worker, {"type": "forecast", "id": "f1", "series": [[1.0]], "horizon": 2})
    assert (wrong["type"], wrong["kind"], wrong["id"]) == ("error", "forecast", "f1")
    assert worker.model is text_model


def test_worker_generate_on_chronos3_keeps_it_loaded(chronos3_export, stub_device, monkeypatch):
    worker = serve_worker._Worker(None)
    assert _load_chronos3(worker, chronos3_export)["type"] == "loaded"
    export, handle = worker.export, worker.device_handle

    reply = _send_request(
        worker,
        {"type": "generate", "id": "g1", "tokens": [1, 2], "max_new": 4, "stop_ids": []},
    )
    assert (reply["type"], reply["kind"], reply["id"]) == ("error", "generate", "g1")
    assert worker.export is export and worker.device_handle is handle
    assert stub_device.closed == []

    enc = _send_request(worker, {"type": "encode", "text": "hi"})
    assert enc["type"] == "error" and worker.export is export

    stub = SimpleNamespace(
        forecast=lambda histories: [
            (torch.zeros((len(layout.QUANTILES), 2)), torch.zeros(2)) for _ in histories
        ]
    )
    monkeypatch.setattr(models, "load", lambda *a, **kw: stub)
    ok = _send_request(worker, {"type": "forecast", "id": "f1", "series": [[1.0]], "horizon": 2})
    assert ok["type"] == "forecast_result" and ok["id"] == "f1"


def test_worker_forecast_cancel_queued_and_inflight(chronos3_export, stub_device, monkeypatch):
    worker = serve_worker._Worker(None)
    assert _load_chronos3(worker, chronos3_export)["type"] == "loaded"
    export, handle = worker.export, worker.device_handle

    load_spy = MagicMock()
    monkeypatch.setattr(models, "load", load_spy)
    worker.pending_cancels.add("f-queued")
    queued = _send_request(
        worker, {"type": "forecast", "id": "f-queued", "series": [[1.0]], "horizon": 2}
    )
    assert (queued["type"], queued["kind"], queued["id"]) == ("error", "cancel", "f-queued")
    load_spy.assert_not_called()
    assert worker.export is export and worker.device_handle is handle

    forecast_spy = MagicMock()

    def cancel_during_load(*args, **kwargs):
        with worker.cancel_lock:
            worker.canceled = True
        return SimpleNamespace(forecast=forecast_spy)

    monkeypatch.setattr(models, "load", cancel_during_load)
    mid = _send_request(
        worker, {"type": "forecast", "id": "f-load", "series": [[1.0]], "horizon": 2}
    )
    assert (mid["type"], mid["kind"], mid["id"]) == ("error", "cancel", "f-load")
    forecast_spy.assert_not_called()
    assert worker.export is export and worker.device_handle is handle

    def cancel_during_forecast(histories):
        with worker.cancel_lock:
            worker.canceled = True
        return [(torch.zeros((len(layout.QUANTILES), 2)), torch.zeros(2)) for _ in histories]

    monkeypatch.setattr(
        models, "load", lambda *a, **kw: SimpleNamespace(forecast=cancel_during_forecast)
    )
    running = _send_request(
        worker, {"type": "forecast", "id": "f-run", "series": [[1.0]], "horizon": 2}
    )
    assert (running["type"], running["kind"], running["id"]) == ("error", "cancel", "f-run")
    assert worker.export is export and worker.device_handle is handle


def test_worker_forecast_error_recovery(chronos3_export, stub_device, monkeypatch):
    worker = serve_worker._Worker(None)
    assert _load_chronos3(worker, chronos3_export)["type"] == "loaded"
    export = worker.export

    def reject_dram(*args, **kwargs):
        raise ValueError("Chronos-3 history length 8192 does not fit in DRAM at batch one")

    monkeypatch.setattr(models, "load", reject_dram)
    dram = _send_request(
        worker, {"type": "forecast", "id": "f-dram", "series": [[1.0]], "horizon": 2}
    )
    assert (dram["type"], dram["kind"], dram["id"]) == ("error", "forecast", "f-dram")
    assert worker.export is export and stub_device.closed == []

    nan_output = [(torch.full((len(layout.QUANTILES), 2), float("nan")), torch.zeros(2))]
    monkeypatch.setattr(
        models, "load", lambda *a, **kw: SimpleNamespace(forecast=lambda h: nan_output)
    )
    nan_reply = _send_request(
        worker, {"type": "forecast", "id": "f-nan", "series": [[1.0]], "horizon": 2}
    )
    assert (nan_reply["type"], nan_reply["kind"], nan_reply["id"]) == ("error", "forecast", "f-nan")
    assert worker.export is export

    def fail_oom(*args, **kwargs):
        raise RuntimeError("device out of memory")

    monkeypatch.setattr(models, "load", fail_oom)
    oom = _send_request(
        worker, {"type": "forecast", "id": "f-oom", "series": [[1.0]], "horizon": 2}
    )
    assert (oom["type"], oom["kind"], oom["id"]) == ("error", "oom", "f-oom")
    assert worker.export is None and len(stub_device.closed) == 1
