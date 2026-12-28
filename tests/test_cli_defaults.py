# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for v0.4.1 CLI defaults: trace-by-default, answer length, quiet logs and first run."""

import inspect
import json
import os
import sys
import time
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import save_file

from tensix_runner import (
    batch_bench,
    cli,
    device,
    export,
    forecast,
    generate,
    kernels,
    models,
    serve_worker,
    tp4_dense,
    tp4_exports,
)
from tensix_runner.models import qwen3, qwen3_tts


@pytest.fixture(autouse=True)
def clean_cli_env(monkeypatch):
    for var in (
        "TENSIX_KERNELS",
        "TT_METAL_SIMULATOR",
        "TT_METAL_SLOW_DISPATCH_MODE",
        "TT_METAL_LOGGER_LEVEL",
        "TT_LOGGER_LEVEL",
    ):
        monkeypatch.delenv(var, raising=False)


def _fake_ttnn(monkeypatch):
    t = SimpleNamespace(close_device=lambda dev: None)
    monkeypatch.setitem(sys.modules, "ttnn", t)
    return t


def _stub_tok(tokens=(10, 11, 12)):
    class Tok:
        def encode(self, text, add_special_tokens=True):
            return SimpleNamespace(ids=list(tokens))

        def decode(self, ids, skip_special_tokens=True):
            return "".join(f"w{i}" for i in ids)

        def token_to_id(self, name):
            return {"<eos>": 99}.get(name)

    return Tok()


def _text_export(tmp_path, *, model_type="qwen3", template=None, eos=99):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    tok_cfg = {"eos_token": "<eos>"}
    if template is not None:
        tok_cfg["chat_template"] = template
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(tok_cfg))
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": eos}))
    return SimpleNamespace(
        root=tmp_path,
        model_type=model_type,
        config={"model_type": model_type},
        text_config={"model_type": model_type, "eos_token_id": eos, "vocab_size": 1024},
        embedding=None,
        close=lambda: None,
    )


# 1. Trace on by default across commands, switches, non-tracing families, and chip counts --------


@pytest.mark.parametrize("command", ["run", "chat", "bench"])
@pytest.mark.parametrize(
    ("flag", "want_trace", "want_mb"),
    [(None, True, 64), ("--trace", True, 64), ("--no-trace", False, 0)],
)
@pytest.mark.parametrize("chips", [1, 2, 4])
def test_text_commands_trace_default_and_switches(
    tmp_path, monkeypatch, capsys, command, flag, want_trace, want_mb, chips
):
    _fake_ttnn(monkeypatch)
    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}<assistant>"
    ex = _text_export(tmp_path, model_type="qwen3", template=tpl)
    opened, loaded = [], []

    def open_dev(device_id, **kw):
        opened.append((device_id, kw))
        return "dev"

    def load_model(e, d, **kw):
        loaded.append(kw)
        return SimpleNamespace(
            max_seq=kw["max_seq"],
            prefill=lambda ids, **k: 99,
            decode=lambda tok, pos, **k: 99,
        )

    monkeypatch.setattr(export, "Export", lambda p: ex)
    monkeypatch.setattr(device, "open_device", open_dev)
    monkeypatch.setattr(device, "info", lambda d: "fake")
    monkeypatch.setattr(models, "load", load_model)
    monkeypatch.setattr(generate, "tokenizer", lambda e: _stub_tok([1, 2] * 400))
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=["hello", EOFError()]))

    argv = [command, str(tmp_path), "--chips", str(chips)]
    if command == "run":
        argv.insert(2, "hello")
    elif command == "bench":
        argv += ["--pp", "32", "--tg", "2", "--repeat", "1"]
    if flag:
        argv.append(flag)

    assert cli.main(argv) == 0
    expected_kw = {"trace_region_size": want_mb << 20}
    if chips > 1:
        expected_kw["chips"] = chips
    assert opened == [(0, expected_kw)]
    assert loaded[0]["trace"] is want_trace
    out = capsys.readouterr()
    assert out.err == ""
    if command == "bench":
        want_label = "traced decode; one user" if want_trace else "eager (no trace); one user"
        assert want_label in out.out
    else:
        assert ("traced decode" if want_trace else "eager, no trace") in out.out


@pytest.mark.parametrize(
    ("family", "chips", "use_kernels", "override", "want_mb"),
    [
        ("gpt_oss", 1, False, None, 256),
        ("inkling2_loop", 2, False, None, 256),
        ("qwen3_5", 4, True, None, 96),
        ("qwen3_5", 4, True, 128, 128),
        ("qwen3", 2, False, 80, 80),
    ],
)
def test_default_trace_region_sizing_across_chips(
    tmp_path, monkeypatch, family, chips, use_kernels, override, want_mb
):
    _fake_ttnn(monkeypatch)
    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}<assistant>"
    ex = _text_export(tmp_path, model_type=family, template=tpl)
    opened = []

    monkeypatch.setattr(export, "Export", lambda p: ex)
    monkeypatch.setattr(device, "open_device", lambda idx, **kw: opened.append(kw) or "dev")
    monkeypatch.setattr(device, "info", lambda d: "fake")
    monkeypatch.setattr(
        models,
        "load",
        lambda e, d, **kw: SimpleNamespace(
            max_seq=kw["max_seq"], prefill=lambda ids, **k: 99, decode=lambda t, p, **k: 99
        ),
    )
    monkeypatch.setattr(generate, "tokenizer", lambda e: _stub_tok([1, 2]))
    monkeypatch.setattr(kernels, "enable", lambda p: True)
    monkeypatch.setattr(kernels, "enabled", lambda: use_kernels)
    monkeypatch.setattr(kernels, "where", lambda: "PATH")
    monkeypatch.setattr(tp4_dense, "requested", lambda: True)
    monkeypatch.setattr(tp4_dense, "matches_export", lambda e: family == "qwen3_5")
    monkeypatch.setitem(
        tp4_exports.BFP4_EXPORTS, "qwen3_5", SimpleNamespace(matches=lambda e: family == "qwen3_5")
    )

    argv = ["run", str(tmp_path), "hi", "--chips", str(chips)]
    if use_kernels:
        argv += ["--kernels", "PATH"]
    if override is not None:
        argv += ["--trace-mb", str(override)]
    assert cli.main(argv) == 0
    assert opened[0]["trace_region_size"] == want_mb << 20


@pytest.mark.parametrize("command", ["run", "chat", "bench"])
@pytest.mark.parametrize("family", ["flint", "bailing_hybrid", "raon1_nano", "gigachat4", "hy_v3"])
def test_non_tracing_family_defaults_to_eager_and_insists_with_trace(
    tmp_path, monkeypatch, capsys, command, family
):
    _fake_ttnn(monkeypatch)
    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}<assistant>"
    ex = _text_export(tmp_path, model_type=family, template=tpl)
    opened, loaded = [], []

    monkeypatch.setattr(export, "Export", lambda p: ex)
    monkeypatch.setattr(device, "open_device", lambda idx, **kw: opened.append(kw) or "dev")
    monkeypatch.setattr(device, "info", lambda d: "fake")
    monkeypatch.setattr(
        models,
        "load",
        lambda e, d, **kw: (
            loaded.append(kw)
            or SimpleNamespace(
                max_seq=kw["max_seq"], prefill=lambda ids, **k: 99, decode=lambda t, p, **k: 99
            )
        ),
    )
    monkeypatch.setattr(generate, "tokenizer", lambda e: _stub_tok([1, 2] * 400))
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=["hello", EOFError()]))

    base = [command, str(tmp_path)]
    if command == "run":
        base.append("hello")
    elif command == "bench":
        base += ["--pp", "32", "--tg", "2", "--repeat", "1"]

    # Default: runs eager and prints one line on stderr.
    assert cli.main(base) == 0
    assert opened == [{"trace_region_size": 0}]
    assert loaded[0]["trace"] is False
    io = capsys.readouterr()
    assert len(io.err.strip().splitlines()) == 1
    assert "eager" in io.err and family in io.err
    if command == "bench":
        assert "eager (no trace); one user" in io.out

    # --no-trace: runs eager silently (no fallback line).
    opened.clear()
    loaded.clear()
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=["hello", EOFError()]))
    assert cli.main([*base, "--no-trace"]) == 0
    assert opened == [{"trace_region_size": 0}] and loaded[0]["trace"] is False
    assert capsys.readouterr().err == ""

    # --trace: insists and stops with today's NotImplementedError before opening the device.
    opened.clear()
    with pytest.raises(NotImplementedError, match=f"{family}: trace"):
        cli.main([*base, "--trace"])
    assert opened == []


@pytest.mark.parametrize(
    ("flag", "chips", "use_kernels", "model_type", "want_trace", "want_notice"),
    [
        (None, 1, False, "qwen3", True, False),
        ("--trace", 1, False, "qwen3", True, False),
        ("--no-trace", 1, False, "qwen3", False, False),
        (None, 4, True, "qwen3_5", True, False),
        ("--no-trace", 4, True, "qwen3_5", False, False),
        (None, 1, True, "qwen3", False, True),
        ("--trace", 1, True, "qwen3", True, False),
        (None, 1, False, "flint", False, True),
        (None, 1, False, "whisper", False, True),
        (None, 1, False, "chronos3", False, True),
        (None, 1, False, "z_image_turbo", False, True),
    ],
)
def test_serve_trace_default_and_switches(
    tmp_path, monkeypatch, capsys, flag, chips, use_kernels, model_type, want_trace, want_notice
):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    recorded = []
    monkeypatch.setattr(
        serve_worker,
        "main",
        lambda load, *, kernels_path: recorded.append((load, kernels_path)) or 0,
    )
    argv = ["serve", str(tmp_path), "--chips", str(chips)]
    if use_kernels:
        argv += ["--kernels", "PATH"]
    if flag:
        argv.append(flag)
    assert cli.main(argv) == 0
    load, _ = recorded[0]
    assert load["trace"] is want_trace
    if chips == 1:
        assert load["trace_mb"] == (64 if want_trace else 0)
    io = capsys.readouterr()
    assert io.out == ""  # stdout stays reserved for binary worker frames
    assert bool(io.err.strip()) is want_notice


@pytest.mark.parametrize(
    ("flag", "chips", "want_trace", "expect_err"),
    [
        (None, 1, True, False),
        ("--trace", 1, True, False),
        ("--no-trace", 1, False, False),
        (None, 2, False, False),
        ("--trace", 2, True, True),
        (None, 4, False, False),
    ],
)
def test_speak_trace_default_switches_and_chips(
    tmp_path, monkeypatch, capsys, flag, chips, want_trace, expect_err
):
    ex = SimpleNamespace(root=tmp_path, model_type="qwen3_tts", close=lambda: None)
    seen = []
    monkeypatch.setattr(export, "Export", lambda p: ex)
    monkeypatch.setattr(qwen3_tts, "speak", lambda e, a: seen.append(a.trace) or 0)
    argv = [
        "speak",
        str(tmp_path),
        "hello",
        "--out",
        str(tmp_path / "a.wav"),
        "--chips",
        str(chips),
    ]
    if flag:
        argv.append(flag)
    if expect_err:
        with pytest.raises(NotImplementedError, match="trace requires 1 chip"):
            cli.main(argv)
        assert seen == []
    else:
        assert cli.main(argv) == 0
        assert seen == [want_trace]
        io = capsys.readouterr()
        assert bool(io.err.strip()) is (flag is None and chips > 1)


@pytest.mark.parametrize(
    ("model_type", "eagle", "flag", "want_trace", "expect_err"),
    [
        ("Gr00tN1d7", False, None, True, False),
        ("Gr00tN1d7", False, "--trace", True, False),
        ("Gr00tN1d7", False, "--no-trace", False, False),
        ("gr00t_n1", True, None, False, False),
        ("gr00t_n1", True, "--no-trace", False, False),
        ("gr00t_n1", True, "--trace", True, True),
    ],
)
def test_act_trace_default_and_switches(
    tmp_path, monkeypatch, capsys, model_type, eagle, flag, want_trace, expect_err
):
    _fake_ttnn(monkeypatch)
    obs_path = tmp_path / "obs.safetensors"
    save_file(
        {
            "state": torch.zeros(1, 1, 32),
            "init_noise": torch.zeros(1, 16, 32),
            "backbone_features": torch.zeros(1, 96, 32),
        },
        obs_path,
    )
    out_path = tmp_path / "out.safetensors"
    ex = SimpleNamespace(root=tmp_path, model_type=model_type, gr00t_formats={}, close=lambda: None)
    if eagle:
        ex.gr00t_spec = SimpleNamespace(vocab_size=100)
    called, opened = [], []

    class FakePolicy:
        def _put(self, tensor, dtype, row_major=False):
            return tensor

        def forward(self, *a, **kw):
            called.append("eager")
            return torch.zeros(1, 16, 32)

        def forward_traced(self, *a, **kw):
            called.append("traced")
            return torch.zeros(1, 16, 32)

        def release_trace(self):
            pass

    monkeypatch.setattr(export, "Export", lambda p: ex)
    monkeypatch.setattr(device, "open_device", lambda idx, **kw: opened.append(kw) or "dev")
    monkeypatch.setattr(device, "info", lambda d: "fake")
    monkeypatch.setattr(models, "load", lambda *a, **kw: FakePolicy())
    tt = SimpleNamespace(
        float32="f32",
        uint32="u32",
        to_torch=lambda x: x,
        close_device=lambda d: None,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)

    argv = ["act", str(tmp_path), str(obs_path), str(out_path)]
    if flag:
        argv.append(flag)
    if expect_err:
        with pytest.raises(NotImplementedError, match="eager execution"):
            cli.main(argv)
        assert opened == []
    else:
        assert cli.main(argv) == 0
        assert called == (["traced"] if want_trace else ["eager"])
        assert opened[0]["trace_region_size"] == ((64 << 20) if want_trace else 0)
        io = capsys.readouterr()
        assert bool(io.err.strip()) is (eagle and flag is None)


def test_forecast_trace_default_and_switches(tmp_path, monkeypatch, capsys):
    seen = []

    def fake_command(args):
        if args.trace:
            raise NotImplementedError("Chronos-3 forecast --trace")
        seen.append(args.trace)
        return 0

    monkeypatch.setattr(forecast, "command", fake_command)
    base = ["forecast", str(tmp_path), "--input", "in.csv", "--horizon", "4"]

    assert cli.main(base) == 0
    assert seen == [False]
    io = capsys.readouterr()
    assert io.out == "" and "eager" in io.err

    seen.clear()
    assert cli.main([*base, "--no-trace"]) == 0
    assert seen == [False] and capsys.readouterr().err == ""

    with pytest.raises(NotImplementedError, match="Chronos-3 forecast --trace"):
        cli.main([*base, "--trace"])


@pytest.mark.parametrize(
    ("flag", "chips", "want_trace"),
    [
        (None, 1, True),
        ("--trace", 1, True),
        ("--no-trace", 1, False),
        (None, 2, True),
        (None, 4, True),
    ],
)
def test_batch_bench_trace_default_switches_and_label(
    tmp_path, monkeypatch, capsys, flag, chips, want_trace
):
    _fake_ttnn(monkeypatch)
    ex = _text_export(tmp_path, model_type="qwen3")
    opened, loaded = [], []

    class FakeModel:
        def __init__(self, trace):
            self.trace = trace
            self.max_seq = 64

        def prefill(self, p, slot=0):
            return 1

        def decode_batch(self, toks, pos, slots=()):
            return [2 for _ in toks]

        def release_trace(self):
            pass

    monkeypatch.setattr(export, "Export", lambda p: ex)
    monkeypatch.setattr(device, "open_device", lambda idx, **kw: opened.append(kw) or "dev")
    monkeypatch.setattr(device, "info", lambda d: "fake")
    monkeypatch.setattr(
        models,
        "load",
        lambda e, d, **kw: loaded.append(kw) or FakeModel(kw["trace"]),
    )
    monkeypatch.setattr(generate, "tokenizer", lambda e: _stub_tok(list(range(200))))

    argv = [
        str(tmp_path),
        "--batch",
        "1",
        "--depth",
        "0",
        "--tg",
        "2",
        "--repeat",
        "1",
        "--max-seq",
        "64",
        "--chips",
        str(chips),
    ]
    if flag:
        argv.append(flag)
    assert batch_bench.main(argv) == 0
    assert loaded[0]["trace"] is want_trace
    assert opened[0]["trace_region_size"] == ((64 << 20) if want_trace else 0)
    if chips > 1:
        assert opened[0]["chips"] == chips
    out = capsys.readouterr().out
    assert ("traced batch decode" if want_trace else "eager batch decode (no trace)") in out


def test_slow_dispatch_falls_back_by_default_but_trace_insists(tmp_path, monkeypatch, capsys):
    _fake_ttnn(monkeypatch)
    monkeypatch.setenv("TT_METAL_SIMULATOR", "/fake/libttsim_bh.so")
    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}<assistant>"
    ex = _text_export(tmp_path, model_type="qwen3", template=tpl)
    loaded = []
    monkeypatch.setattr(export, "Export", lambda p: ex)
    monkeypatch.setattr(device, "open_device", lambda idx, **kw: "dev")
    monkeypatch.setattr(device, "info", lambda d: "sim")
    monkeypatch.setattr(
        models,
        "load",
        lambda e, d, **kw: (
            loaded.append(kw)
            or SimpleNamespace(max_seq=kw["max_seq"], prefill=lambda *a: 99, decode=lambda *a: 99)
        ),
    )
    monkeypatch.setattr(generate, "tokenizer", lambda e: _stub_tok([1, 2]))

    assert cli.main(["run", str(tmp_path), "hi"]) == 0
    assert loaded[-1]["trace"] is False
    assert "TT_METAL_SIMULATOR" in capsys.readouterr().err

    assert cli.main(["run", str(tmp_path), "hi", "--trace"]) == 0
    assert loaded[-1]["trace"] is True


def test_dram_oom_with_trace_hints_no_trace_and_does_not_fallback(tmp_path, monkeypatch):
    _fake_ttnn(monkeypatch)
    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}<assistant>"
    ex = _text_export(tmp_path, model_type="qwen3", template=tpl)
    calls = []

    def oom(e, d, **kw):
        calls.append(kw["trace"])
        raise MemoryError("needs 9 GiB/bank, only 4 GiB/bank free in DRAM")

    monkeypatch.setattr(export, "Export", lambda p: ex)
    monkeypatch.setattr(device, "open_device", lambda idx, **kw: "dev")
    monkeypatch.setattr(device, "info", lambda d: "fake")
    monkeypatch.setattr(models, "load", oom)
    monkeypatch.setattr(generate, "tokenizer", lambda e: _stub_tok([1, 2]))

    with pytest.raises(MemoryError, match="--no-trace"):
        cli.main(["run", str(tmp_path), "hi"])
    assert calls == [True]  # never retried eager

    calls.clear()
    with pytest.raises(MemoryError) as exc_info:
        cli.main(["run", str(tmp_path), "hi", "--no-trace"])
    assert "--no-trace" not in str(exc_info.value)
    assert calls == [False]


# 2. Answer length, thinking-block detection, context capping and truncation notice --------------


@pytest.mark.parametrize(
    ("template", "extra", "max_seq", "prompt_len", "want_limit"),
    [
        # Plain template: 2,048 default
        ("{% for m in messages %}{{ m.content }}{% endfor %}<assistant>", [], 4096, 10, 2048),
        # Unclosed <think> opened by template: 8,192 default
        (
            "{% for m in messages %}{{ m.content }}{% endfor %}<assistant><think>\n",
            [],
            16384,
            10,
            8192,
        ),
        # Qwen3 style: closed <think></think> when off -> 2,048; with --think -> 8,192
        (
            (
                "{% for m in messages %}{{ m.content }}{% endfor %}<assistant>"
                "{% if not enable_thinking %}<think>\n\n</think>\n\n{% endif %}"
            ),
            [],
            16384,
            10,
            2048,
        ),
        (
            (
                "{% for m in messages %}{{ m.content }}{% endfor %}<assistant>"
                "{% if not enable_thinking %}<think>\n\n</think>\n\n{% endif %}"
            ),
            ["--think"],
            16384,
            10,
            8192,
        ),
        # Gemma 4 style open thought channel -> 8,192
        (
            "{% for m in messages %}{{ m.content }}{% endfor %}<|turn>model\n<|channel>thought\n",
            [],
            16384,
            10,
            8192,
        ),
        # Short context caps the default to remaining context (max_seq - prompt + 1)
        ("{% for m in messages %}{{ m.content }}{% endfor %}<assistant>", [], 64, 10, 55),
        # Thinking template with default max_seq=2048 follows the KV cache
        (
            "{% for m in messages %}{{ m.content }}{% endfor %}<assistant><think>\n",
            [],
            2048,
            10,
            2039,
        ),
        # --raw skips chat template -> 2,048 (capped by max_seq)
        (
            "{% for m in messages %}{{ m.content }}{% endfor %}<assistant><think>\n",
            ["--raw"],
            16384,
            10,
            2048,
        ),
    ],
)
def test_default_max_new_and_context_capping(
    tmp_path, monkeypatch, template, extra, max_seq, prompt_len, want_limit
):
    _fake_ttnn(monkeypatch)
    ex = _text_export(tmp_path, model_type="qwen3", template=template)
    seen_limits = []

    def fake_gen(model, ids, max_new, stop=(), on_token=None, **kw):
        seen_limits.append(max_new)
        if on_token:
            on_token(99)
        return [99], 0.0, 0.0

    monkeypatch.setattr(export, "Export", lambda p: ex)
    monkeypatch.setattr(device, "open_device", lambda idx, **kw: "dev")
    monkeypatch.setattr(device, "info", lambda d: "fake")
    monkeypatch.setattr(models, "load", lambda e, d, **kw: SimpleNamespace(max_seq=kw["max_seq"]))
    monkeypatch.setattr(generate, "tokenizer", lambda e: _stub_tok([1] * prompt_len))
    monkeypatch.setattr(generate, "generate", fake_gen)

    # Literal tag in user text must not fool non-thinking templates.
    prompt = "explain <think> tags"
    argv = ["run", str(tmp_path), prompt, "--max-seq", str(max_seq), "--no-trace", *extra]
    assert cli.main(argv) == 0
    assert seen_limits == [want_limit]


def test_truncation_notice_only_when_cut_at_limit(tmp_path, monkeypatch, capsys):
    _fake_ttnn(monkeypatch)
    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}<assistant>"
    ex = _text_export(tmp_path, model_type="qwen3", template=tpl)
    monkeypatch.setattr(export, "Export", lambda p: ex)
    monkeypatch.setattr(device, "open_device", lambda idx, **kw: "dev")
    monkeypatch.setattr(device, "info", lambda d: "fake")
    monkeypatch.setattr(models, "load", lambda e, d, **kw: SimpleNamespace(max_seq=kw["max_seq"]))
    monkeypatch.setattr(generate, "tokenizer", lambda e: _stub_tok([1] * 10))

    # Case 1: hits context limit without stop token -> prints one truncation line
    monkeypatch.setattr(
        generate,
        "generate",
        lambda m, ids, max_new, stop=(), on_token=None, **kw: ([7] * max_new, 0.0, 0.0),
    )
    assert cli.main(["run", str(tmp_path), "hi", "--max-seq", "32", "--no-trace"]) == 0
    out = capsys.readouterr().out
    assert "stopped at 23 tokens: context limit (--max-seq 32) reached" in out

    # Case 2: hits explicit --max-new without stop token -> prints limit line
    assert cli.main(["run", str(tmp_path), "hi", "--max-new", "5", "--no-trace"]) == 0
    assert "stopped at the 5-token limit" in capsys.readouterr().out

    # Case 3: stops on EOS token (even right on token max_new) -> no truncation line
    monkeypatch.setattr(
        generate,
        "generate",
        lambda m, ids, max_new, stop=(), on_token=None, **kw: ([7, 7, 99], 0.0, 0.0),
    )
    assert cli.main(["run", str(tmp_path), "hi", "--max-new", "3", "--no-trace"]) == 0
    assert "stopped at" not in capsys.readouterr().out


def test_chat_caps_each_turn_to_remaining_context(tmp_path, monkeypatch):
    _fake_ttnn(monkeypatch)
    tpl = "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}assistant:"
    ex = _text_export(tmp_path, model_type="qwen3", template=tpl)
    limits = []

    class LenTok:
        def encode(self, text, add_special_tokens=True):
            return SimpleNamespace(ids=list(range(len(text))))

        def decode(self, ids, skip_special_tokens=True):
            return "a" * len(ids)

        def token_to_id(self, name):
            return {"<eos>": 99}.get(name)

    def fake_gen(model, ids, max_new, stop=(), on_token=None, **kw):
        limits.append((len(ids), max_new))
        for t in (1, 2, 99):
            on_token(t)
        return [1, 2, 99], 0.0, 0.0

    monkeypatch.setattr(export, "Export", lambda p: ex)
    monkeypatch.setattr(device, "open_device", lambda idx, **kw: "dev")
    monkeypatch.setattr(device, "info", lambda d: "fake")
    monkeypatch.setattr(models, "load", lambda e, d, **kw: SimpleNamespace(max_seq=kw["max_seq"]))
    monkeypatch.setattr(generate, "tokenizer", lambda e: LenTok())
    monkeypatch.setattr(generate, "generate", fake_gen)
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=["hi", "more", EOFError()]))

    assert cli.main(["chat", str(tmp_path), "--max-seq", "64", "--no-trace"]) == 0
    assert len(limits) == 2
    assert limits[0][1] == 64 - limits[0][0] + 1
    assert limits[1][0] > limits[0][0]
    assert limits[1][1] == 64 - limits[1][0] + 1


# 3. Quiet TT-Metal / TT-NN logs, --verbose, user env vars, and Python warnings ------------------


def test_quiet_logs_default_verbose_and_user_overrides(monkeypatch):
    seen_env = []

    def fake_info(a):
        seen_env.append(
            (os.environ.get("TT_METAL_LOGGER_LEVEL"), os.environ.get("TT_LOGGER_LEVEL"))
        )
        return 0

    monkeypatch.setattr(cli, "cmd_info", fake_info)

    # Default: sets both to ERROR
    assert cli.main(["info"]) == 0
    assert seen_env[-1] == ("ERROR", "ERROR")

    # --verbose after subcommand: leaves both unset
    monkeypatch.delenv("TT_METAL_LOGGER_LEVEL", raising=False)
    monkeypatch.delenv("TT_LOGGER_LEVEL", raising=False)
    assert cli.main(["info", "--verbose"]) == 0
    assert seen_env[-1] == (None, None)

    # --verbose before subcommand: leaves both unset
    assert cli.main(["--verbose", "info"]) == 0
    assert seen_env[-1] == (None, None)

    # User set TT_METAL_LOGGER_LEVEL: leave both untouched
    monkeypatch.setenv("TT_METAL_LOGGER_LEVEL", "INFO")
    monkeypatch.delenv("TT_LOGGER_LEVEL", raising=False)
    assert cli.main(["info"]) == 0
    assert seen_env[-1] == ("INFO", None)

    # User set TT_LOGGER_LEVEL: leave both untouched
    monkeypatch.delenv("TT_METAL_LOGGER_LEVEL", raising=False)
    monkeypatch.setenv("TT_LOGGER_LEVEL", "WARNING")
    assert cli.main(["info"]) == 0
    assert seen_env[-1] == (None, "WARNING")


def test_transcribe_non_tracing_families_and_whisper_switches(tmp_path, monkeypatch, capsys):
    _fake_ttnn(monkeypatch)
    # Granite Speech refuses trace: default falls back to eager, --trace insists, --no-trace quiet.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "granite_speech"}))
    ex = SimpleNamespace(root=tmp_path, model_type="granite_speech", close=lambda: None)
    monkeypatch.setattr(export, "Export", lambda p: ex)
    monkeypatch.setattr(device, "open_device", lambda idx, **kw: "dev")
    monkeypatch.setattr(models, "load", lambda e, d, **kw: object())
    monkeypatch.setattr(generate, "tokenizer", lambda e: _stub_tok())
    from tensix_runner.models import granite_speech

    monkeypatch.setattr(granite_speech, "transcribe", lambda *a, **kw: None)
    base = ["transcribe", str(tmp_path), "clip.wav"]
    cli.main(base)
    assert "granite_speech: trace" in capsys.readouterr().err
    cli.main([*base, "--no-trace"])
    assert capsys.readouterr().err == ""
    with pytest.raises(NotImplementedError, match="granite_speech: trace"):
        cli.main([*base, "--trace"])

    # Parakeet TDT refuses trace: --trace insists, --no-trace is silent.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "parakeet_tdt"}))
    with pytest.raises(NotImplementedError, match="parakeet_tdt: trace"):
        cli.main([*base, "--trace"])

    # Whisper on >1 chip: default falls back to eager, --trace insists with NotImplementedError.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "whisper"}))
    ex_w = SimpleNamespace(
        root=tmp_path,
        model_type="whisper",
        speech_config=SimpleNamespace(vocab=100),
        close=lambda: None,
    )
    monkeypatch.setattr(export, "Export", lambda p: ex_w)
    with pytest.raises(NotImplementedError, match="trace requires 1 chip"):
        cli.main([*base, "--chips", "2", "--trace"])


def test_batch_bench_quiet_logs_before_ttnn_import(tmp_path, monkeypatch):
    seen_env = []
    ex = _text_export(tmp_path, model_type="qwen3")

    def fake_open(idx, **kw):
        seen_env.append(
            (os.environ.get("TT_METAL_LOGGER_LEVEL"), os.environ.get("TT_LOGGER_LEVEL"))
        )
        raise RuntimeError("stop")

    _fake_ttnn(monkeypatch)
    monkeypatch.setattr(export, "Export", lambda p: ex)
    monkeypatch.setattr(device, "open_device", fake_open)
    monkeypatch.setattr(generate, "tokenizer", lambda e: _stub_tok(list(range(200))))

    base = [str(tmp_path), "--batch", "1", "--depth", "0", "--tg", "2", "--max-seq", "64"]
    with pytest.raises(RuntimeError, match="stop"):
        batch_bench.main(base)
    assert seen_env[-1] == ("ERROR", "ERROR")

    monkeypatch.delenv("TT_METAL_LOGGER_LEVEL", raising=False)
    monkeypatch.delenv("TT_LOGGER_LEVEL", raising=False)
    with pytest.raises(RuntimeError, match="stop"):
        batch_bench.main([*base, "--verbose"])
    assert seen_env[-1] == (None, None)

    monkeypatch.setenv("TT_METAL_LOGGER_LEVEL", "INFO")
    with pytest.raises(RuntimeError, match="stop"):
        batch_bench.main(base)
    assert seen_env[-1] == ("INFO", None)


def test_quiet_logs_do_not_hide_python_warnings(monkeypatch):
    def emit_warning(a):
        warnings.warn("external warning", UserWarning, stacklevel=1)
        return 0

    monkeypatch.setattr(cli, "cmd_info", emit_warning)
    with pytest.warns(UserWarning, match="external warning"):
        assert cli.main(["info"]) == 0


def test_strata_runners_defer_ttnn_and_default_trace(monkeypatch):
    from tensix_runner.strata import glm53_runner, ling32_runner, qwen38_runner

    assert qwen38_runner.MD_DIR == ""
    assert ling32_runner.MD_DIR == ""
    assert glm53_runner.MD_DIR == ""

    captured = []
    monkeypatch.setattr(qwen38_runner, "run_4chip", lambda args: captured.append(args))
    qwen38_runner.main([])
    assert captured[-1].trace is True
    assert os.environ.get("TT_METAL_LOGGER_LEVEL") == "ERROR"

    monkeypatch.delenv("TT_METAL_LOGGER_LEVEL", raising=False)
    monkeypatch.delenv("TT_LOGGER_LEVEL", raising=False)
    qwen38_runner.main(["--no-trace", "--verbose"])
    assert captured[-1].trace is False
    assert os.environ.get("TT_METAL_LOGGER_LEVEL") is None


# 4. First-run kernel compile notice -------------------------------------------------------------


def test_first_run_notice_fires_on_slow_build_and_stays_quiet_on_warm_cache(capsys, monkeypatch):
    notice = cli.FirstRunNotice(delay=0.05)
    with notice.watch():
        time.sleep(0.005)
    assert capsys.readouterr().err == ""

    with notice.watch():
        time.sleep(0.12)
    assert capsys.readouterr().err == f"{cli.FIRST_RUN_MESSAGE}\n"

    # Fires at most once even if another slow step occurs.
    with notice.watch():
        time.sleep(0.12)
    assert capsys.readouterr().err == ""

    # wrap_tokens ignores long decode loops after token 2 (no false positive on warm cache).
    warm = cli.FirstRunNotice(delay=0.05)
    cb = warm.wrap_tokens(lambda t: None)
    warm.start()
    try:
        cb(1)  # fast prefill
        cb(2)  # fast first decode step
        time.sleep(0.12)  # long subsequent generation
        cb(3)
    finally:
        warm.stop()
    assert capsys.readouterr().err == ""

    # Simulator suppresses the message.
    monkeypatch.setenv("TT_METAL_SIMULATOR", "/fake/libttsim.so")
    sim_notice = cli.FirstRunNotice(delay=0.03)
    with sim_notice.watch():
        time.sleep(0.08)
    assert capsys.readouterr().err == ""


# 5. Python API defaults remain unchanged --------------------------------------------------------


def test_python_api_defaults_unchanged():
    assert inspect.signature(qwen3.Qwen3.__init__).parameters["trace"].default is False
    assert inspect.signature(device.open_device).parameters["trace_region_size"].default == 0
    assert inspect.signature(models.check_modes).parameters["trace"].default is False


HARMONY = ["<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>", "<|call|>"]


class HarmonyTok:
    """One ID a word; decode drops the marks, as the export's tokenizer does."""

    def __init__(self):
        self.words = list(HARMONY)

    def token_to_id(self, mark):
        return HARMONY.index(mark)

    def ids(self, text):
        import re

        out = []
        for word in re.findall(r"<\|\w+\|>|\s*[^\s<]+|\s+", text):
            if word not in self.words:
                self.words.append(word)
            out.append(self.words.index(word))
        return out

    def decode(self, ids):
        return "".join(self.words[i] for i in ids if i >= len(HARMONY))


@pytest.mark.parametrize(
    "text, want",
    [
        (
            "<|channel|>analysis<|message|>Easy one.<|end|>"
            "<|start|>assistant<|channel|>final<|message|>Paris.<|return|>",
            "<think>\nEasy one.\n</think>\n\nParis.",
        ),
        ("<|channel|>final<|message|>The final analysis.<|return|>", "The final analysis."),
        ("<|channel|>analysis<|message|>Cut off", "<think>\nCut off\n</think>"),
        (
            "<|channel|>commentary to=functions.time<|message|>{}<|call|>",
            "{}",
        ),
        ("plain text", "plain text"),
    ],
)
def test_gpt_oss_channels_are_printed_without_their_headers(text, want, capsys):
    tok = HarmonyTok()
    stream = cli._stream(SimpleNamespace(model_type="gpt_oss"), tok, stop={4, 5})
    for t in tok.ids(text):
        stream(t)
    stream.finish()
    assert capsys.readouterr().out == want
    assert stream.shown == want
    assert type(cli._stream(SimpleNamespace(model_type="qwen3"), tok, {4})) is cli.Stream
