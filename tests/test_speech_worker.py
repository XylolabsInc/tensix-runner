# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for Whisper and Qwen3-TTS over the protocol 1 worker."""

import json
import shutil
import struct
import sys
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import test_forecast_worker
import test_qwen3_tts
import torch
from test_whisper import GENERATION
from test_whisper import fixture as whisper_fixture

from tensix_runner import cli, generate, kernels, models, serve_worker, whisper_audio
from tensix_runner.models import qwen3_tts, speech_audio
from tensix_runner.models.whisper_config import Generation
from tensix_runner.whisper_audio import RATE, WINDOW

stub_device = test_forecast_worker.stub_device
tt = test_qwen3_tts.tt


@pytest.fixture
def worker(stub_device):
    worker = serve_worker._Worker(None)
    yield worker
    worker._unload()


@pytest.fixture
def whisper_export(tmp_path, monkeypatch):
    root = tmp_path / "whisper"
    root.mkdir()
    whisper_fixture(root, 4, monkeypatch)
    return root


@pytest.fixture
def whisper_model(monkeypatch):
    model = SimpleNamespace(
        generation=Generation(GENERATION), free_tokens=MagicMock(return_value=[11, 50257])
    )
    monkeypatch.setattr(models, "load", lambda export, device, **kw: model)

    def decode(ids, *, skip_special_tokens):
        assert skip_special_tokens
        return {(11,): "  First\nline  ", (12,): "\n", (13,): "Third"}[tuple(ids)]

    monkeypatch.setattr(generate, "tokenizer", lambda export: SimpleNamespace(decode=decode))
    return model


@pytest.fixture
def tts_export(tmp_path, monkeypatch, request):
    root = tmp_path / "bfp4"
    root.mkdir()
    test_qwen3_tts.fixture_export(root, "0b6", getattr(request, "param", "custom_voice"), "bfp4")
    config_path = root / "config.json"
    config = json.loads(config_path.read_bytes())
    config["talker_config"]["max_position_embeddings"] = 512
    config_path.write_text(json.dumps(config))
    (root / "generation_config.json").write_text('{"max_new_tokens": 4}')
    monkeypatch.setattr(qwen3_tts, "validate_config", MagicMock())
    monkeypatch.setattr(generate, "tokenizer", lambda export: test_qwen3_tts.Tokenizer())
    return root


@pytest.fixture
def tts_model(monkeypatch, stub_device, tt):
    tt.close_device = stub_device.closed.append
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    generator_class = qwen3_tts.Generator
    row = torch.ones(1, 1, 1, 1)

    def frame(hidden, first):
        return first.expand(1, 1, 1, 16), row

    residuals = MagicMock(side_effect=frame)
    sampler = MagicMock()
    sampler.return_value.pick.side_effect = lambda logits, step: torch.full_like(
        row, 2150 if step == 2 else 7 + step
    )
    build_prompt = MagicMock(return_value=(row, None, row))

    def generator(export, device, context, sampler, *, trace=False):
        model = object.__new__(generator_class)
        model.tc, model.sampler, model.trace = export.text_config, sampler, trace
        model.talker = SimpleNamespace(
            max_seq=context, prompt=lambda x: x, step=lambda x, pos: x, layers={}
        )
        model.predictor = SimpleNamespace(layers={})
        model.head = lambda x: x
        model.build_prompt, model.residuals = build_prompt, residuals
        return model

    pcm = b"\x00\x80\x00\x00\xff\x7f"
    vocoder = MagicMock(
        return_value=SimpleNamespace(
            stack=SimpleNamespace(layers={}), waveforms=lambda frames, drop: [pcm]
        )
    )
    monkeypatch.setattr(qwen3_tts, "Generator", generator)
    monkeypatch.setattr(qwen3_tts, "Sampler", sampler)
    monkeypatch.setattr(qwen3_tts, "memory_budget", MagicMock())
    monkeypatch.setattr(speech_audio, "Vocoder", vocoder)
    monkeypatch.setattr(speech_audio, "pcm_bytes", lambda waveform: waveform)
    return SimpleNamespace(
        sampler=sampler, residuals=residuals, build_prompt=build_prompt, vocoder=vocoder, pcm=pcm
    )


def _send_requests(worker, monkeypatch, *requests):
    payloads = iter(json.dumps(request).encode() for request in requests)
    with monkeypatch.context() as patch:
        patch.setattr(serve_worker, "_read_frame", lambda: next(payloads, None))
        worker._read_requests()
    queued = list(iter(worker.requests.get_nowait, ("exit", None)))
    return [
        worker._dispatch(payload) if action == "request" else payload for action, payload in queued
    ]


def _request(worker, monkeypatch, kind, **fields):
    (reply,) = _send_requests(worker, monkeypatch, {"type": kind, **fields})
    return reply


def _load(worker, monkeypatch, path, *, trace=False, kernels=False):
    return _request(
        worker,
        monkeypatch,
        "load",
        dir=str(path),
        max_seq=32,
        trace=trace,
        trace_mb=0,
        device_id=0,
        kernels=kernels,
    )


def _wav(path, rate=RATE, frames=1):
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, rate, frames, "NONE", "not compressed"))
        file.writeframes(b"\0\0" * frames)
    return path


def _assert_error(reply, kind, request_id):
    assert reply == {"type": "error", "kind": kind, "id": request_id, "msg": reply["msg"]}


@pytest.mark.parametrize(
    "kind,field,value",
    [
        ("transcribe", "id", 42),
        ("transcribe", "audio", None),
        ("transcribe", "audio", "relative.wav"),
        ("transcribe", "language", 1),
        ("speak", "id", None),
        ("speak", "text", None),
        ("speak", "out", None),
        ("speak", "out", "relative.wav"),
        ("speak", "speaker", False),
        ("speak", "language", None),
        ("speak", "instruct", ["quiet"]),
        ("speak", "ref_audio", "relative.wav"),
        ("speak", "ref_text", 0),
        ("speak", "x_vector_only", 0),
        ("speak", "seed", True),
        ("speak", "greedy", 1),
    ],
)
def test_worker_audio_validation(worker, monkeypatch, kind, field, value):
    fields = {"audio": "/clip.wav"} if kind == "transcribe" else {"text": "Hi", "out": "/out.wav"}
    fields["id"] = "a1"
    fields[field] = value
    reply = _request(worker, monkeypatch, kind, **fields)
    assert (reply["type"], reply["kind"]) == ("error", "protocol")
    assert reply.get("id") == (None if field == "id" else "a1")
    assert field in reply["msg"]


@pytest.mark.parametrize("export_fixture", ["whisper_export", "tts_export"])
@pytest.mark.parametrize("trace,use_kernels", [(True, False), (False, True), (True, True)])
def test_worker_load_refuses_audio_modes(
    worker, stub_device, monkeypatch, request, export_fixture, trace, use_kernels
):
    root = request.getfixturevalue(export_fixture)
    enable = MagicMock()
    monkeypatch.setattr(kernels, "enable", enable)
    reply = _load(worker, monkeypatch, root, trace=trace, kernels=use_kernels)
    assert (reply["type"], reply["kind"]) == ("error", "load")
    assert ("trace" if trace else "kernels") in reply["msg"]
    assert stub_device.opened == []
    enable.assert_not_called()


def test_worker_transcript_formats_scripted_segments_like_cli(
    worker, whisper_export, whisper_model, tmp_path, monkeypatch, capsys
):
    loaded = _load(worker, monkeypatch, whisper_export)
    assert (loaded["type"], loaded["family"], loaded["max_seq"]) == ("loaded", "whisper", 448)
    rate, frames = 8000, 60 * 8000 + 1
    path = _wav(tmp_path / "clip.wav", rate, frames)
    whisper_model.free_tokens.side_effect = ([11, 50400, 50257], [12], [13, 50257]) * 2

    def send_start(frame):
        assert frame == {"type": "audio_start", "id": "asr"}
        whisper_model.free_tokens.assert_not_called()

    send = MagicMock(side_effect=send_start)
    monkeypatch.setattr(worker, "_send", send)
    reply = _request(
        worker,
        monkeypatch,
        "transcribe",
        id="asr",
        audio=str(path),
        language="en",
        notify_start=True,
    )
    send.assert_called_once()
    assert reply.pop("seconds") >= 0.0
    assert reply == {
        "type": "transcript",
        "id": "asr",
        "segments": ["First line", "Third"],
        "audio_seconds": frames / rate,
    }
    assert capsys.readouterr().out == ""
    assert cli.main(["transcribe", str(whisper_export), str(path), "--language", "en"]) == 0
    assert capsys.readouterr().out == "First line\nThird\n"
    assert [
        (window.shape, language)
        for window, language in (call.args for call in whisper_model.free_tokens.call_args_list)
    ] == [((WINDOW, 1), "en")] * 6
    assert path.is_file()


def test_worker_speech_forwards_options_and_writes_stub_pcm(
    worker, tts_export, tts_model, tmp_path, monkeypatch, capsys
):
    loaded = _load(worker, monkeypatch, tts_export)
    assert (loaded["type"], loaded["family"], loaded["max_seq"]) == ("loaded", "qwen3_tts", 512)
    out = tmp_path / "worker.wav"

    def send_start(frame):
        assert frame == {"type": "audio_start", "id": "tts"}
        tts_model.sampler.assert_not_called()
        assert not out.exists()

    send = MagicMock(side_effect=send_start)
    monkeypatch.setattr(worker, "_send", send)
    reply = _request(
        worker,
        monkeypatch,
        "speak",
        id="tts",
        text="Hello",
        out=str(out),
        speaker="RYAN",
        language="English",
        greedy=True,
        seed=-4,
        notify_start=True,
    )
    send.assert_called_once()
    assert reply.pop("seconds") >= 0.0
    assert reply == {"type": "speech_result", "id": "tts", "samples": 3, "sample_rate": 24000}
    with wave.open(str(out), "rb") as file:
        assert file.getparams()[:4] == (1, 2, 24000, 3)
        assert file.readframes(3) == tts_model.pcm
    assert tts_model.sampler.call_args.args[2:] == (True, -4)
    turn = tts_model.build_prompt.call_args.args[0]
    assert turn.speaker == 3061 and 2050 in turn.codec_prefix
    assert capsys.readouterr().out == ""
    cli_wav = tmp_path / "cli.wav"
    assert (
        cli.main(
            [
                "speak",
                str(tts_export),
                "Hello",
                "--out",
                str(cli_wav),
                "--speaker",
                "RYAN",
                "--language",
                "English",
                "--greedy",
                "--seed",
                "-4",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == f"{cli_wav}: 3 samples, mono 24000 Hz PCM16\n"
    assert out.read_bytes() == cli_wav.read_bytes()


def test_worker_speak_keeps_loaded_files_after_export_removal(
    worker, tts_export, tts_model, tmp_path, monkeypatch
):
    assert _load(worker, monkeypatch, tts_export)["type"] == "loaded"
    shutil.rmtree(tts_export)
    tokenizer = MagicMock(side_effect=AssertionError("tokenizer reopened after load"))
    monkeypatch.setattr(generate, "tokenizer", tokenizer)
    for part in (worker.export, worker.export.codec):
        assert part.get(next(iter(part.weight_map))).shape == (32, 32)
    out = tmp_path / "out.wav"
    reply = _request(worker, monkeypatch, "speak", id="tts", text="Hello", out=str(out))
    assert reply["type"] == "speech_result" and out.is_file()
    tokenizer.assert_not_called()


@pytest.mark.parametrize("tts_export", ["base"], indirect=True)
def test_worker_speak_errors_keep_export_and_device(
    worker, tts_export, tts_model, tmp_path, monkeypatch
):
    assert _load(worker, monkeypatch, tts_export)["type"] == "loaded"
    export, device = worker.export, worker.device_handle
    out, ref = tmp_path / "out.wav", tmp_path / "ref.wav"
    fields = {"text": "Hello", "out": str(out), "id": "tts"}
    _assert_error(_request(worker, monkeypatch, "speak", **fields), "speak", "tts")
    fields.update(ref_audio=str(ref), x_vector_only=True)
    _assert_error(_request(worker, monkeypatch, "speak", **fields), "audio", "tts")
    _wav(ref, rate=RATE)
    _assert_error(_request(worker, monkeypatch, "speak", **fields), "audio", "tts")
    _wav(ref, rate=24000, frames=1279)
    too_short = _request(worker, monkeypatch, "speak", **fields)
    _assert_error(too_short, "audio", "tts")
    assert "at least 1280 samples" in too_short["msg"]
    assert not out.exists()
    ref_bytes = _wav(ref, rate=24000, frames=1280).read_bytes()
    monkeypatch.setattr(speech_audio, "samples_on_device", lambda device, samples: samples)
    monkeypatch.setattr(speech_audio, "SpeakerEncoder", lambda *args: lambda audio: object())
    _assert_error(
        _request(worker, monkeypatch, "speak", **(fields | {"out": str(tmp_path)})),
        "internal",
        "tts",
    )
    assert _request(worker, monkeypatch, "speak", **fields)["type"] == "speech_result"
    assert worker.export is export and worker.device_handle is device
    assert ref.read_bytes() == ref_bytes


def test_worker_transcribe_errors_keep_model(
    worker, whisper_export, whisper_model, tmp_path, monkeypatch
):
    assert _load(worker, monkeypatch, whisper_export)["type"] == "loaded"
    tokenizer = MagicMock(side_effect=AssertionError("tokenizer reopened after load"))
    monkeypatch.setattr(generate, "tokenizer", tokenizer)
    path = tmp_path / "clip.wav"
    fields = {"id": "asr", "audio": str(path)}
    _assert_error(_request(worker, monkeypatch, "transcribe", **fields), "audio", "asr")
    path.write_bytes(b"not a WAV")
    _assert_error(_request(worker, monkeypatch, "transcribe", **fields), "audio", "asr")
    _wav(path)
    reply = _request(worker, monkeypatch, "transcribe", **fields, language="xx")
    _assert_error(reply, "transcribe", "asr")
    assert "language" in reply["msg"]
    whisper_model.free_tokens.assert_not_called()
    assert _request(worker, monkeypatch, "transcribe", **fields)["type"] == "transcript"
    assert worker.model is whisper_model
    assert whisper_model.free_tokens.call_args.args[1] is None
    tokenizer.assert_not_called()


@pytest.mark.parametrize("reader", [whisper_audio.read_wav, speech_audio.read_wav])
def test_wav_readers_require_complete_chunks_and_padding(tmp_path, reader):
    path = _wav(tmp_path / "clip.wav", rate=24000, frames=1280)
    body = path.read_bytes()[8:]
    odd_chunk = b"JUNK" + struct.pack("<I", 1) + b"x"
    for trailer in (b"JUN", odd_chunk):
        path.write_bytes(b"RIFF" + struct.pack("<I", len(body + trailer)) + body + trailer)
        with pytest.raises(ValueError, match="chunk"):
            reader(path)
    padded = body + odd_chunk + b"\0"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(padded)) + padded)
    reader(path)


@pytest.mark.parametrize(
    "rate,frames,reason", [(1_000_003, 1, "filter taps"), (1, 4200, "host sample limit")]
)
def test_worker_rejects_oversized_resampling_allocations(
    worker, whisper_export, whisper_model, tmp_path, monkeypatch, rate, frames, reason
):
    assert _load(worker, monkeypatch, whisper_export)["type"] == "loaded"
    path = _wav(tmp_path / "clip.wav", rate, frames)
    reply = _request(worker, monkeypatch, "transcribe", id="asr", audio=str(path))
    _assert_error(reply, "audio", "asr")
    assert reason in reply["msg"]
    whisper_model.free_tokens.assert_not_called()


@pytest.mark.parametrize(
    "export_fixture,kind", [("whisper_export", "transcribe"), ("tts_export", "speak")]
)
def test_worker_generate_refuses_speech(
    worker, whisper_model, monkeypatch, request, export_fixture, kind
):
    assert _load(worker, monkeypatch, request.getfixturevalue(export_fixture))["type"] == "loaded"
    export, device = worker.export, worker.device_handle
    reply = _request(worker, monkeypatch, "generate", id="g", tokens=[1], stop_ids=[], max_new=2)
    _assert_error(reply, kind, "g")
    assert worker.export is export and worker.device_handle is device


@pytest.mark.parametrize(
    "kind,fields",
    [("transcribe", {"audio": "/in.wav"}), ("speak", {"text": "Hi", "out": "/out.wav"})],
)
def test_worker_audio_requires_the_right_model(worker, monkeypatch, kind, fields):
    _assert_error(_request(worker, monkeypatch, kind, id="a1", **fields), "state", "a1")
    worker.export = SimpleNamespace(model_type="qwen3", close=lambda: None)
    text_model = worker.model = SimpleNamespace(max_seq=32)
    _assert_error(_request(worker, monkeypatch, kind, id="a2", **fields), kind, "a2")
    assert worker.model is text_model


def test_worker_transcribe_cancel_at_window(
    worker, whisper_export, whisper_model, tmp_path, monkeypatch
):
    assert _load(worker, monkeypatch, whisper_export)["type"] == "loaded"
    path = _wav(tmp_path / "clip.wav", frames=WINDOW + 1)
    request = {"type": "transcribe", "id": "asr", "audio": str(path)}
    cancel = {"type": "cancel", "id": "asr"}
    (queued,) = _send_requests(worker, monkeypatch, request, cancel)
    _assert_error(queued, "cancel", "asr")
    whisper_model.free_tokens.assert_not_called()

    def free_tokens(window, language):
        assert worker.running_id == "asr"
        assert _send_requests(worker, monkeypatch, cancel) == []
        return [11, 50257]

    whisper_model.free_tokens.side_effect = free_tokens
    (running,) = _send_requests(worker, monkeypatch, request)
    _assert_error(running, "cancel", "asr")
    whisper_model.free_tokens.assert_called_once()
    assert worker.model is whisper_model and path.is_file()
    whisper_model.free_tokens.side_effect = None
    (reply,) = _send_requests(worker, monkeypatch, request)
    assert reply["segments"] == ["First line", "First line"]


def test_worker_transcribe_cancels_between_resampling_blocks(
    worker, whisper_export, whisper_model, tmp_path, monkeypatch
):
    assert _load(worker, monkeypatch, whisper_export)["type"] == "loaded"
    path = _wav(tmp_path / "clip.wav", rate=8000, frames=4096)
    einsum = whisper_audio.np.einsum

    def resample_block(*args):
        assert _send_requests(worker, monkeypatch, {"type": "cancel", "id": "asr"}) == []
        return einsum(*args)

    block = MagicMock(side_effect=resample_block)
    monkeypatch.setattr(whisper_audio.np, "einsum", block)
    reply = _request(worker, monkeypatch, "transcribe", id="asr", audio=str(path))
    _assert_error(reply, "cancel", "asr")
    block.assert_called_once()
    whisper_model.free_tokens.assert_not_called()


def test_worker_speak_cancel_at_frame(worker, tts_export, tts_model, tmp_path, monkeypatch):
    assert _load(worker, monkeypatch, tts_export)["type"] == "loaded"
    export, device = worker.export, worker.device_handle
    out = tmp_path / "out.wav"
    out.write_bytes(b"client file")
    request = {"type": "speak", "id": "tts", "text": "Hi", "out": str(out)}
    cancel = {"type": "cancel", "id": "tts"}
    (queued,) = _send_requests(worker, monkeypatch, request, cancel)
    _assert_error(queued, "cancel", "tts")
    tts_model.sampler.assert_not_called()
    synthesize_frame = tts_model.residuals.side_effect

    def frame(hidden, first):
        assert worker.running_id == "tts"
        assert _send_requests(worker, monkeypatch, cancel) == []
        return synthesize_frame(hidden, first)

    tts_model.residuals.side_effect = frame
    (running,) = _send_requests(worker, monkeypatch, request)
    _assert_error(running, "cancel", "tts")
    tts_model.residuals.assert_called_once()
    tts_model.vocoder.assert_not_called()
    assert out.read_bytes() == b"client file"
    assert worker.export is export and worker.device_handle is device
    tts_model.residuals.side_effect = synthesize_frame
    (reply,) = _send_requests(worker, monkeypatch, request)
    assert reply["type"] == "speech_result"
