# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from tensix_runner import batch_bench, device, export, generate, kernels
from tensix_runner.models import load
from tensix_runner.models.qwen3 import LlamaMemory, Qwen3

TEXT_CONFIG = {
    "hidden_size": 256,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "rms_norm_eps": 1e-6,
    "vocab_size": 256,
}


def text_export(model_type="qwen3", **config):
    return SimpleNamespace(model_type=model_type, config={}, text_config=TEXT_CONFIG | config)


def test_old_head_is_rejected_before_load(monkeypatch):
    old_head = type("FastDeviceHead", (), {})
    monkeypatch.setitem(
        sys.modules, "lm_head_topk.fast_head", SimpleNamespace(FastDeviceHead=old_head)
    )
    monkeypatch.setitem(kernels._STATE, "dr", object())
    allocate = Mock()
    monkeypatch.setattr(Qwen3, "_load", allocate)
    ex = text_export()

    assert load(ex, None).max_users == 1
    allocate.assert_called_once()
    allocate.reset_mock()
    with pytest.raises(RuntimeError, match="tensix-kernels.*FastDeviceHead API v2"):
        load(ex, None, max_users=2)
    allocate.assert_not_called()

    old_head.API_VERSION = 2
    assert load(ex, None, max_users=32).max_users == 32
    allocate.assert_called_once()


@pytest.mark.parametrize(
    "model_type", ["nanbeige", "kormo", "paddleocr_vl", "qwen2", "granite", "qwen3_5", "ministral3"]
)
def test_load_refuses_unsupported_batch(model_type, monkeypatch):
    allocate = Mock(side_effect=AssertionError("model allocation started"))
    monkeypatch.setattr(Qwen3, "_load", allocate)
    config = {}
    if model_type == "paddleocr_vl":
        config["rope_scaling"] = {"type": "mrope", "mrope_section": [8, 8, 16]}
    with pytest.raises(NotImplementedError, match=rf"{model_type}.*max_users > 1"):
        load(text_export(model_type, **config), None, max_users=2)
    allocate.assert_not_called()


def test_load_refuses_phi4_alias_before_model_construction(monkeypatch):
    ex = text_export("llama", num_attention_heads=40, num_key_value_heads=10)
    preflight = Mock()
    monkeypatch.setattr(LlamaMemory, "for_load", preflight)
    monkeypatch.setattr(Qwen3, "_load", Mock())
    assert load(ex, None, max_seq=64).max_users == 1
    preflight.assert_called_once()

    construct = Mock(side_effect=AssertionError("model constructor called"))
    monkeypatch.setattr(Qwen3, "__init__", construct)
    with pytest.raises(NotImplementedError, match="Phi-4.*max_users > 1"):
        load(ex, None, max_seq=64, max_users=2)
    construct.assert_not_called()
    preflight.assert_called_once()


@pytest.mark.parametrize("step_fails", [False, True])
def test_batch_capture_preserves_first_error_and_clears_buffers(monkeypatch, step_fails):
    model = Qwen3.__new__(Qwen3)
    model.device, model.max_seq, model.max_users = object(), 64, 2
    model.khead = None
    model.ids = Mock(return_value="ids")
    model.positions = Mock(return_value=("pos", "rope"))
    original = RuntimeError("capture step failed" if step_fails else "end capture failed")
    end_error = RuntimeError("end capture failed as well") if step_fails else original
    capture = original if step_fails else ("out-0", "out-1")
    model._decode_batch_step = Mock(side_effect=["warmup", capture])
    model._read_topn = Mock(return_value=[11, 22])
    ttnn = SimpleNamespace(
        to_device=lambda tensor, dev: tensor,
        begin_trace_capture=Mock(return_value=19),
        end_trace_capture=Mock(side_effect=end_error),
        release_trace=Mock(side_effect=RuntimeError("release failed")),
        deallocate=Mock(
            side_effect=[None, None, RuntimeError("deallocate failed"), None, None, None]
        ),
    )
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)

    with pytest.raises(RuntimeError, match=str(original)) as raised:
        model.decode_batch_traced([7, 8], [1, 1])
    assert raised.value is original
    assert any("release failed" in note for note in original.__notes__)
    assert all(
        getattr(model, attr) is None
        for attr in ("_batch_trace", "_batch_trace_key", "_batch_trace_in", "_batch_trace_out")
    )
    ttnn.end_trace_capture.assert_called_once_with(model.device, 19, cq_id=0)
    ttnn.release_trace.assert_called_once_with(model.device, 19)
    freed = [call("warmup"), call("ids"), call("pos"), call("rope")]
    if not step_fails:
        freed += [call("out-0"), call("out-1")]
    assert ttnn.deallocate.call_args_list == freed


@pytest.mark.parametrize("traced", [False, True])
def test_parity_context_is_checked_before_device_open(monkeypatch, traced):
    no_device = Mock(side_effect=AssertionError("device opened"))
    monkeypatch.setattr(device, "open_device", no_device)
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    ex = text_export()
    ex.close = Mock()
    monkeypatch.setattr(export, "Export", Mock(return_value=ex))
    tokenizer = SimpleNamespace(encode=Mock(return_value=SimpleNamespace(ids=list(range(512)))))
    monkeypatch.setattr(generate, "tokenizer", Mock(return_value=tokenizer))
    args = ["example", "--batch", "4", "--depth", "0", "--max-seq", "32", "--tg", "8"]
    if traced:
        args.append("--trace")
    with pytest.raises(SystemExit, match=r"parity.*45 positions.*--max-seq 32"):
        batch_bench.main([*args, "--check-parity"])
    no_device.assert_not_called()
    assert not batch_bench.parse_args(args).check_parity
    clamped = batch_bench.parse_args(
        [
            "example",
            "--batch",
            "2",
            "--depth",
            "0",
            "--max-seq",
            "32",
            "--tg",
            "8",
            "--check-parity",
            "--parity-batch",
            "32",
            "--parity-steps",
            "9",
        ]
    )
    assert clamped.parity_batch == 2
