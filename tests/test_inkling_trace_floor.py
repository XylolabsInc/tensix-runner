# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Stop both entry points at the device boundary and inspect the reservation."""

from types import SimpleNamespace

import pytest

from tensix_runner import cli, device, export, models, serve_worker


@pytest.mark.parametrize("family", ["inkling2_loop", "inkling2_loop_text", "qwen3"])
def test_trace_region_at_open(monkeypatch, tmp_path, family):
    ex = SimpleNamespace(model_type=family, text_config={"vocab_size": 8192}, close=lambda: None)
    loop = family.startswith("inkling2_loop")
    if loop and not hasattr(models, "min_trace_mb"):
        # The export-only runner has no looped forward.
        with pytest.raises(NotImplementedError, match="trace"):
            models.check_modes(ex, trace=True)
        return

    class StopAtOpen(Exception):
        pass

    sizes = []

    def capture(device_id, *, trace_region_size):
        sizes.append(trace_region_size)
        raise StopAtOpen

    monkeypatch.setattr(export, "Export", lambda path: ex)
    monkeypatch.setattr(device, "open_device", capture)
    for trace, requested, expected in [
        (True, 64, 256 if loop else 64),
        (True, 512, 512),
        (False, 64, 0),
    ]:
        args = {
            "device_id": 0,
            "trace": trace,
            "trace_mb": requested,
            "kernels": False,
            "dir": str(tmp_path),
        }
        with pytest.raises(StopAtOpen):
            cli._open_model(SimpleNamespace(**args), ex)
        reply = serve_worker._Worker(None)._load(args)
        assert reply["type"] == "error"
        assert sizes == [expected << 20] * 2
        sizes.clear()
