# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Prompt validation and head values for the text-only ports."""

import sys
from types import SimpleNamespace

import pytest
import torch

from tensix_runner import cli, device, export, generate, ops, pcc
from tensix_runner.models.kanana2_o import Kanana2O
from tensix_runner.models.qwen3 import head_logits
from tensix_runner.models.qwen3_omni_moe import Qwen3OmniMoe
from tensix_runner.models.unlimited_svg import UnlimitedSVG
from tensix_runner.serve_worker import _Worker


@pytest.fixture(
    params=[
        (Kanana2O, {"image_token_id": 128020, "audio_token_id": 128036, "video_token_id": 128021}),
        (
            Qwen3OmniMoe,
            {"image_token_id": 151655, "audio_token_id": 151675, "video_token_id": 151656},
        ),
        (UnlimitedSVG, {"image_token_id": 128815}),
    ],
    ids=["kanana", "dots", "svg"],
)
def text_port(request):
    cls, media = request.param
    if cls is Kanana2O:
        tc = {"model_type": "kanana2_o_text", "vocab_size": 128263}
        cfg = {"model_type": "kanana2_o", "text_config": tc, **media}
    elif cls is Qwen3OmniMoe:
        tc = {"model_type": "qwen3_omni_moe_text", "vocab_size": 152064}
        cfg = {"model_type": "qwen3_omni_moe", "thinker_config": {"text_config": tc, **media}}
    else:
        cfg = tc = {"model_type": "unlimited_svg", "vocab_size": 129280}
    ex = SimpleNamespace(
        model_type=tc["model_type"], config=cfg, text_config=tc, close=lambda: None
    )
    return cls, ex, media


def test_device_prefill_and_pcc_reference_refuse_named_media(text_port, monkeypatch):
    cls, ex, media = text_port
    model = object.__new__(cls)
    model.export = ex
    assert pcc.prompt_tokens(ex, 2, "7,8") == [7, 8]

    def load_reference(*args, **kwargs):
        pytest.fail("loaded reference weights for a media prompt")

    monkeypatch.setattr(pcc, "_hf_model", load_reference)
    for name, token in media.items():
        ids = [7, token]
        match = f"{name}={token}"
        with pytest.raises(ValueError, match=match):
            model.prefill(ids)
        if cls is not Kanana2O:
            with pytest.raises(ValueError, match=match):
                model.prefill(ids, sample=lambda x: 1)
        with pytest.raises(ValueError, match=match):
            pcc.prompt_tokens(ex, 2, f"7,{token}")
        with pytest.raises(ValueError, match=match):
            pcc.reference(ex, ids, [0])
        with pytest.raises(ValueError, match=match):
            pcc.greedy_reference(ex, ids, 1)
        with pytest.raises(ValueError, match=match):
            pcc.route_reference(ex, ids, [0])


@pytest.mark.parametrize("command", ["run", "chat", "bench", "pcc"])
def test_cli_refuses_named_media(text_port, command, tmp_path, monkeypatch):
    _, ex, media = text_port
    name, token = next(reversed(media.items()))
    monkeypatch.setattr(export, "Export", lambda _: ex)
    monkeypatch.setattr(generate, "chat_template", lambda _: "")
    monkeypatch.setattr(generate, "chat_prompt", lambda *args, **kwargs: "prompt")
    monkeypatch.setattr(generate, "stop_ids", lambda *args: set())
    tok = SimpleNamespace(encode=lambda *args, **kwargs: SimpleNamespace(ids=[token]))
    monkeypatch.setattr(generate, "tokenizer", lambda _: tok)

    def unexpected(*args, **kwargs):
        pytest.fail("started generation or opened a device for a media prompt")

    monkeypatch.setattr(generate, "generate", unexpected)
    monkeypatch.setattr(device, "open_device", unexpected)
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    if command == "chat":
        monkeypatch.setattr(cli, "_open_model", lambda a, ex: (ex, None, object()))
        monkeypatch.setattr(cli, "_close_generation", lambda *args: None)
        monkeypatch.setattr("builtins.input", lambda _: "prompt")
    else:
        monkeypatch.setattr(cli, "_open_model", unexpected)
    options = {
        "run": ["prompt", "--max-new", "0"],
        "chat": [],
        "bench": ["--pp", "1"],
        "pcc": ["--prefill", "1", "--decode", "0", "--greedy", "1", "--prompt-ids", str(token)],
    }
    with pytest.raises(ValueError, match=f"{name}={token}"):
        cli.main([command, str(tmp_path), *options[command]])


def test_worker_rejects_media_and_keeps_the_model_loaded(text_port, monkeypatch):
    _, ex, media = text_port
    worker = _Worker(-1)
    worker.model = model = SimpleNamespace(max_seq=32)
    worker.export, worker.vocab_size = ex, ex.text_config["vocab_size"]

    def unexpected(*args, **kwargs):
        pytest.fail("started generation for a media prompt")

    monkeypatch.setattr(generate, "generate", unexpected)
    for name, token in media.items():
        worker.queued_ids["prompt"] = 1
        reply = worker._dispatch(
            {"type": "generate", "id": "prompt", "tokens": [7, token], "max_new": 1, "stop_ids": []}
        )
        assert reply["type"] == "error" and reply["param"] == "tokens"
        assert f"{name}={token}" in reply["msg"]
        assert worker.model is model


def test_head_values_detect_doubled_logits(text_port, monkeypatch):
    cls, _, _ = text_port
    model = object.__new__(cls)
    model.export = SimpleNamespace(head_format="bf16")
    model.device = None
    model.head = torch.tensor([[2.0, 1.0, -4.0], [-1.0, 3.0, 2.0]])

    def linear(x, w, *args, **kwargs):
        return x @ w

    fake = SimpleNamespace(linear=linear, float32=torch.float32, DRAM_MEMORY_CONFIG=None)
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    monkeypatch.setattr(ops, "linear", linear)
    monkeypatch.setattr(ops, "compute_config", lambda *args, **kwargs: None)
    project = head_logits if cls is Kanana2O else cls.logits
    hidden = torch.tensor([[3.0, -2.0]])
    expected = torch.tensor([[8.0, -3.0, -16.0]])
    torch.testing.assert_close(project(model, hidden), expected)

    model.head *= 2
    doubled = project(model, hidden)
    assert doubled.argmax().item() == expected.argmax().item()
    assert pcc.pcc(doubled, expected) == pytest.approx(1.0)
    with pytest.raises(AssertionError, match="not close"):
        torch.testing.assert_close(doubled, expected)
