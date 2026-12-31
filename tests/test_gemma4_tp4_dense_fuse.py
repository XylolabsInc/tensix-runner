# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Gemma 4 31B fused-norm decode step on four chips, without ttnn."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

from tensix_runner.models.gemma4 import FULL, SLIDING, Gemma4, Gemma4Layer, _tp4_dense_fuse_enabled


def test_switch_on_by_default_and_off_delegates(monkeypatch):
    monkeypatch.delenv("TENSIX_GEMMA4_TP4_DENSE_FUSE", raising=False)
    assert _tp4_dense_fuse_enabled() is True
    monkeypatch.setenv("TENSIX_GEMMA4_TP4_DENSE_FUSE", "0")
    assert _tp4_dense_fuse_enabled() is False
    monkeypatch.setenv("TENSIX_GEMMA4_TP4_DENSE_FUSE", "1")
    assert _tp4_dense_fuse_enabled() is True

    called = []
    monkeypatch.setattr(
        "tensix_runner.models.qwen3.Qwen3._decode_step",
        lambda self, ids, cur, idx: (called.append((ids, cur, idx)), "stock_top")[1],
    )
    model = object.__new__(Gemma4)
    model._tp4_dense_fuse = False
    assert model._decode_step("ids", "cur", "idx") == "stock_top"
    assert called == [("ids", "cur", "idx")]


def test_gemma4_decode_step_fused_is_trace_safe_no_host_read(monkeypatch):
    """Verify _decode_step chains next_norm -> final_norm with zero host reads and frees temps."""
    deallocated = []
    fake_ttnn = MagicMock()
    fake_ttnn.L1_MEMORY_CONFIG = "L1"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.float32 = "fp32"
    fake_ttnn.deallocate.side_effect = deallocated.append
    fake_ttnn.to_torch.side_effect = AssertionError("host read forbidden in traced step")
    fake_ttnn.unsqueeze_to_4D.side_effect = lambda t: ("4d", t)
    fake_ttnn.embedding.side_effect = lambda idx, tab, **kw: ("emb", tab, kw.get("memory_config"))
    fake_ttnn.typecast.side_effect = lambda t, dt, **kw: ("fp32_x", t, kw.get("memory_config"))
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    monkeypatch.setattr("tensix_runner.ops.rows", lambda t, n: t)

    seen_next = []

    def fake_layer(kind, name):
        lyr = object.__new__(Gemma4Layer)
        lyr.type = kind
        lyr.norms = {"input_layernorm": name}
        lyr._norm = lambda x, n, mc: ("h0", n, mc)
        lyr.decode = lambda x, cos, sin, cur, mcs, ple, *, h_in=None, next_norm=None: (
            seen_next.append((h_in, next_norm, cos[1][2])),
            (("x_out", name), ("h_out", next_norm)),
        )[1]
        return lyr

    model = object.__new__(Gemma4)
    model._tp4_dense_fuse = True
    model.embed = lambda ids, rows=1: "x0_bf16"
    model.decode_configs = lambda users=1: {"users": users}
    model.ropes = {
        SLIDING: SimpleNamespace(cos_rows="s_cos", sin_rows="s_sin"),
        FULL: SimpleNamespace(cos_rows="f_cos", sin_rows="f_sin"),
    }
    model.layers = {0: fake_layer(SLIDING, "in0"), 1: fake_layer(FULL, "in1")}
    model.final_norm = "final_w"
    model._head_top1 = lambda h: ("top", h)

    out = model._decode_step("ids", "cur", "idx")
    assert out == ("top", ("h_out", "final_w"))
    assert [s[1] for s in seen_next] == ["in1", "final_w"]
    assert all(s[2] == "L1" for s in seen_next)
    assert "x0_bf16" in deallocated and ("h_out", "final_w") in deallocated
