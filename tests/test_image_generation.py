# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host coverage for the image CLI and the worker's framed image requests."""

import base64
import errno
import json
import math
import os
import select
import signal
import struct
import subprocess
import sys
import threading
import zlib
from io import BytesIO
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import pytest
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing

from tensix_runner import cli, device, image_api, models, serve_worker

FRAME_LIMIT = 16_777_216
PNG_LIMIT = 8_388_608
UINT32_MAX = 4_294_967_295
HELLO = {"type": "hello", "proto": 1}
DEVICE = device.DeviceInfo("stub", (1, 1), 1, 0, False)


def image_request(**fields):
    return {
        "type": "image_generate",
        "id": "r17",
        "prompt": "  a red cube on a table\n",
        "negative_prompt": None,
        "width": 256,
        "height": 256,
        "steps": 2,
        "guidance": 0,
        "seed": 42,
        "n": 1,
    } | fields


def load_request(path, **fields):
    return {
        "type": "load",
        "dir": str(path),
        "max_seq": 512,
        "trace": False,
        "trace_mb": 0,
        "kernels": False,
        "device_id": 0,
    } | fields


def frame_bytes(frame):
    payload = frame if isinstance(frame, bytes) else json.dumps(frame).encode()
    return struct.pack("<I", len(payload)) + payload


def rgb_bytes(width, height, seed):
    return bytes((seed & 255, 41, 7, 9, 3, 247)) * (width * height // 2)


class FakePipeline:
    """A templated tokenizer and deterministic RGB bytes with controllable boundaries."""

    def __init__(self, root, device_id):
        config = json.loads((root / "config.json").read_text())
        self.supported_shapes = {tuple(shape) for shape in config["supported_shapes"]}
        self.device_info = DEVICE
        self.device_id = device_id
        self.tokenizer_root = root / "tokenizer"
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_root / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.calls = []
        self.boundaries = []
        self.closed = 0
        self.at_boundary = lambda _stage: None

    @classmethod
    def load(cls, export_root, *, device_id):
        return cls(export_root, device_id)

    def prompt_token_count(self, prompt):
        from tensix_runner.models.z_image.caption import prompt_ids

        return len(prompt_ids(self.tokenizer_root, prompt, tokenizer=self.tokenizer))

    def generate(self, prompt, width, height, steps, seed, on_progress, cancelled):
        self.calls.append((prompt, width, height, steps, seed))

        def boundary(stage):
            self.boundaries.append(stage)
            self.at_boundary(stage)
            if cancelled():
                raise image_api.ImageCanceled("canceled by test")

        boundary("text")
        for step in range(1, steps):
            boundary(f"denoise:{step}")
            on_progress(step)
        boundary("vae")
        return rgb_bytes(width, height, seed)

    def close(self):
        self.closed += 1


@pytest.fixture
def image_export(tmp_path, monkeypatch):
    root = tmp_path / "zimage"
    assets = root / "tokenizer"
    assets.mkdir(parents=True)
    config = {
        "model_type": "z_image_turbo",
        "supported_shapes": [[256, 256], [1024, 1024], [1536, 1024], [1024, 256]],
    }
    (root / "config.json").write_text(json.dumps(config))
    vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer.post_processor = TemplateProcessing(
        single="[BOS] $A [EOS]", special_tokens=[("[BOS]", 1), ("[EOS]", 2)]
    )
    tokenizer.enable_truncation(max_length=16)
    tokenizer.save(str(assets / "tokenizer.json"))
    (assets / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": "user {{ messages[0].content }} "
                "{% if add_generation_prompt and enable_thinking %}assistant{% endif %}",
            }
        )
    )
    opened = []

    class TrackingPipeline(FakePipeline):
        @classmethod
        def load(cls, export_root, *, device_id):
            pipeline = super().load(export_root, device_id=device_id)
            opened.append(pipeline)
            return pipeline

    monkeypatch.setitem(
        sys.modules,
        "tensix_runner.models.z_image.pipeline",
        SimpleNamespace(ZImagePipeline=TrackingPipeline),
    )
    return SimpleNamespace(root=root, opened=opened)


@pytest.fixture
def wire(monkeypatch):
    stdin, tx = os.pipe()
    rx, stdout = os.pipe()
    monkeypatch.setattr(
        serve_worker,
        "os",
        SimpleNamespace(
            read=lambda _fd, size: os.read(stdin, size),
            write=os.write,
            path=os.path,
            set_blocking=os.set_blocking,
        ),
    )
    worker = serve_worker._Worker(stdout)
    cancels = Queue()
    cancel_request = worker._cancel_request

    def observe_cancel(request_id):
        cancel_request(request_id)
        cancels.put(request_id)

    monkeypatch.setattr(worker, "_cancel_request", observe_cancel)
    statuses = []
    runner = threading.Thread(target=lambda: statuses.append(worker.run()), daemon=True)
    runner.start()

    def write_raw(raw):
        remaining = memoryview(raw)
        while remaining:
            remaining = remaining[os.write(tx, remaining) :]

    def write(frame):
        write_raw(frame_bytes(frame))

    def read_exact(size):
        data = bytearray()
        while len(data) < size:
            assert select.select([rx], [], [], 5)[0], "timed out waiting for a worker reply"
            chunk = os.read(rx, size - len(data))
            assert chunk, "worker closed its reply pipe inside a frame"
            data.extend(chunk)
        return bytes(data)

    def read_payload():
        (size,) = struct.unpack("<I", read_exact(4))
        assert 0 < size <= FRAME_LIMIT
        return read_exact(size)

    def read():
        return json.loads(read_payload())

    def send(frame):
        write(frame)
        return read()

    def cancel(request_id):
        write({"type": "cancel", "id": request_id})
        wait_cancel(request_id)

    def wait_cancel(request_id):
        assert cancels.get(timeout=5) == request_id

    def close_input():
        nonlocal tx
        if tx is not None:
            os.close(tx)
            tx = None

    wire = SimpleNamespace(
        write=write,
        write_raw=write_raw,
        read=read,
        read_exact=read_exact,
        read_payload=read_payload,
        send=send,
        cancel=cancel,
        wait_cancel=wait_cancel,
        close_input=close_input,
        status=0,
        reply_fd=stdout,
    )
    try:
        yield wire
    finally:
        close_input()
        runner.join(6)
        for fd in (stdin, rx, stdout):
            os.close(fd)
        assert statuses == [wire.status]


def progress(request_id, completed, total):
    return {
        "type": "image_progress",
        "id": request_id,
        "stage": "denoise" if completed else "start",
        "completed": completed,
        "total": total,
    }


def read_job(wire, request):
    total = request["steps"] - 1
    wire.write(request)
    for step in range(total + 1):
        assert wire.read() == progress(request["id"], step, total)
    return wire.read_payload()


def decode_result(payload, request):
    reply = json.loads(payload)
    assert set(reply) == {"type", "id", "format", "width", "height", "seed", "png_b64", "seconds"}
    assert reply["type"] == "image_result" and reply["format"] == "png"
    assert all(reply[key] == request[key] for key in ("id", "width", "height", "seed"))
    assert math.isfinite(reply["seconds"]) and reply["seconds"] >= 0
    packed = reply["png_b64"].encode("ascii")
    assert len(packed) <= 11_184_812 and len(payload) - len(packed) <= 2048
    assert b'"png_b64":"' + packed + b'"' in payload
    png = base64.b64decode(packed, validate=True)
    assert base64.b64encode(png) == packed and len(png) <= PNG_LIMIT
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and png.endswith(b"IEND\xaeB`\x82")
    with Image.open(BytesIO(png)) as image:
        width, height, seed = (request[key] for key in ("width", "height", "seed"))
        assert (image.format, image.mode, image.size) == ("PNG", "RGB", (width, height))
        assert image.tobytes() == rgb_bytes(width, height, seed)
    return png


def test_worker_entry_point_framing(image_export):
    launcher = """
import sys
from types import SimpleNamespace
from test_image_generation import FakePipeline
from tensix_runner.serve_worker import main

class WorkerPipeline(FakePipeline):
    def prompt_token_count(self, prompt):
        return 1

sys.modules['tensix_runner.models.z_image.pipeline'] = SimpleNamespace(ZImagePipeline=WorkerPipeline)
raise SystemExit(main())
"""
    request = image_request()
    tests = Path(__file__).resolve().parent
    env = os.environ | {"PYTHONPATH": os.pathsep.join((str(tests), str(tests.parent)))}
    incoming = [HELLO, load_request(image_export.root), request, {"type": "exit"}]
    run = subprocess.run(
        [sys.executable, "-c", launcher],
        input=b"".join(map(frame_bytes, incoming)),
        env=env,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert run.returncode == 0, run.stderr.decode(errors="replace")
    stdout = BytesIO(run.stdout)

    def read_frame():
        (count,) = struct.unpack("<I", stdout.read(4))
        payload = stdout.read(count)
        assert len(payload) == count <= FRAME_LIMIT
        return payload

    assert "image_generation" in json.loads(read_frame())["features"]
    assert json.loads(read_frame())["family"] == "z_image_turbo"
    assert json.loads(read_frame()) == progress("r17", 0, 1)
    assert json.loads(read_frame()) == progress("r17", 1, 1)
    decode_result(read_frame(), request)
    assert not stdout.read()


def test_worker_image_protocol_and_cli_parity(wire, image_export, tmp_path, monkeypatch, capsys):
    hello = wire.send(HELLO)
    assert hello["type"] == "hello" and hello["proto"] == 1 and hello["device"] is None
    assert {"image", "image_generation"} <= set(hello["features"])
    assert wire.send(image_request())["kind"] == "state"
    loaded = wire.send(load_request(image_export.root, device_id=3))
    assert (loaded["type"], loaded["family"], loaded["max_seq"]) == ("loaded", "z_image_turbo", 512)
    assert loaded["device"] == {
        "arch": "stub",
        "grid": [1, 1],
        "dram_banks": 1,
        "l1_bytes": 0,
        "simulator": False,
    }
    assert loaded["seconds"] >= 0 and wire.send(HELLO)["device"] == loaded["device"]

    def unexpected_rng(_bits):
        pytest.fail("an explicit seed must bypass host RNG")

    monkeypatch.setattr(image_api.secrets, "randbits", unexpected_rng)
    request = image_request(id="🌈" * 32, width=1024, height=256, steps=9, seed=UINT32_MAX)
    png = decode_result(read_job(wire, request), request)
    out = tmp_path / "photo.png"
    out.write_bytes(b"previous image")
    assert (
        cli.main(
            [
                "image",
                str(image_export.root),
                request["prompt"],
                "--out",
                str(out),
                "--size",
                "1024x256",
                "--steps",
                "9",
                "--seed",
                str(UINT32_MAX),
                "--guidance",
                "0.0",
                "--device-id",
                "3",
            ]
        )
        == 0
    )
    assert out.read_bytes() == png
    assert capsys.readouterr() == ("", f"Seed: {UINT32_MAX}\n")
    worker_pipeline, cli_pipeline = image_export.opened
    assert worker_pipeline.device_id == cli_pipeline.device_id == 3
    assert (
        worker_pipeline.calls
        == cli_pipeline.calls
        == [(request["prompt"], 1024, 256, 9, UINT32_MAX)]
    )
    assert worker_pipeline.closed == 0 and cli_pipeline.closed == 1
    assert wire.send({"type": "unload"}) == {"type": "unloaded"}
    assert worker_pipeline.closed == 1 and wire.send(HELLO)["device"] is None
    assert wire.send(image_request())["kind"] == "state"


@pytest.mark.parametrize("field", list(image_request()))
def test_image_required_worker_fields(field):
    request = image_request()
    del request[field]
    action, error = serve_worker._parse_request(json.dumps(request).encode())
    assert action == "error" and error["kind"] == "protocol"
    assert error.get("id") == (None if field in ("id", "type") else "r17")


@pytest.mark.parametrize(
    "fields",
    [
        {"width": True},
        {"height": False},
        {"steps": 2.0},
        {"steps": True},
        {"seed": False},
        {"seed": None},
        {"n": True},
        {"n": "1"},
        {"guidance": False},
        {"guidance": None},
        {"guidance": "0"},
        {"prompt": []},
        {"negative_prompt": 0},
    ],
)
def test_mistyped_image_fields_are_protocol_errors(fields):
    action, error = serve_worker._parse_request(json.dumps(image_request(**fields)).encode())
    assert action == "error" and error["kind"] == "protocol" and error["id"] == "r17"


@pytest.mark.parametrize("invalid", ["", "🟩" * 33, "a" * 129, "\ud800", 17])
def test_image_id_limits_use_utf8_bytes(invalid):
    action, error = serve_worker._parse_request(json.dumps(image_request(id=invalid)).encode())
    assert action == "error" and error["kind"] == "protocol" and "id" not in error


def test_worker_semantic_errors_preserve_the_model(wire, image_export):
    assert wire.send(load_request(image_export.root, max_seq=32, trace_mb=2))["max_seq"] == 512
    (pipeline,) = image_export.opened
    cases = [
        ({"prompt": " \t\u2003"}, "prompt"),
        ({"prompt": "😀" * 32_001}, "prompt"),
        ({"prompt": "\ud800"}, "prompt"),
        ({"prompt": "a " * 509}, "prompt"),
        ({"width": 255}, "size"),
        ({"height": 1568}, "size"),
        ({"height": 257}, "size"),
        ({"width": 1536, "height": 1056}, "size"),
        ({"width": 256, "height": 1024}, "size"),
        ({"steps": 1}, "steps"),
        ({"steps": 101}, "steps"),
        ({"n": 0}, "n"),
        ({"n": 2}, "n"),
        ({"guidance": 0.1}, "guidance"),
        ({"guidance": -1}, "guidance"),
        ({"seed": -1}, "seed"),
        ({"seed": UINT32_MAX + 1}, "seed"),
        ({"negative_prompt": ""}, "negative_prompt"),
        ({"quality": "high"}, "quality"),
    ]
    for fields, param in cases:
        error = wire.send(image_request(**fields))
        assert (error["type"], error["kind"], error["id"], error["param"]) == (
            "error",
            "image",
            "r17",
            param,
        )
        assert error["msg"] and len(error["msg"]) <= 240
    for number in (b"1e-400", b"-1e-400", b"1e400"):
        body = json.dumps(image_request(guidance="literal")).encode().replace(b'"literal"', number)
        assert wire.send(body)["param"] == "guidance"
    assert not pipeline.calls and pipeline.closed == 0
    for request in (
        image_request(prompt="a " * 508, seed=0),
        image_request(prompt="😀" * 32_000, width=1536, height=1024, steps=100),
    ):
        decode_result(read_job(wire, request), request)
    assert [call[0] for call in pipeline.calls] == ["a " * 508, "😀" * 32_000]


def test_worker_load_modes_and_wrong_models(wire, image_export, tiny_export, monkeypatch):
    for fields in ({"max_seq": 0}, {"max_seq": 511}, {"max_seq": True}):
        assert wire.send(load_request(image_export.root, **fields))["kind"] == "protocol"
    for fields in ({"trace": True}, {"kernels": True}):
        assert wire.send(load_request(image_export.root, **fields))["kind"] == "load"
    assert not image_export.opened
    assert wire.send(load_request(image_export.root))["type"] == "loaded"
    for request, kind in (
        ({"type": "encode", "text": "test"}, "image"),
        ({"type": "render", "messages": [], "think": False}, "image"),
        (
            {"type": "generate", "id": "text", "tokens": [1], "max_new": 1, "stop_ids": []},
            "generate",
        ),
        ({"type": "transcribe", "id": "asr", "audio": "/fake.wav"}, "transcribe"),
        ({"type": "speak", "id": "tts", "text": "test", "out": "/out.wav"}, "speak"),
        (
            {
                "type": "embed",
                "id": "embed",
                "inputs": ["test"],
                "pooling": "model",
                "normalize": True,
                "truncate": False,
                "dimensions": None,
                "max_tokens": 32,
                "dtype": "f32",
            },
            "embed",
        ),
        ({"type": "forecast", "id": "forecast", "series": [[1]], "horizon": 1}, "forecast"),
    ):
        error = wire.send(request)
        assert (error["kind"], error.get("id")) == (kind, request.get("id"))
    (pipeline,) = image_export.opened
    assert not pipeline.calls and pipeline.closed == 0

    closed = []
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_device=closed.append))
    handle = object()
    monkeypatch.setattr(device, "open_device", lambda *_args, **_kw: handle)
    monkeypatch.setattr(device, "info", lambda _handle: DEVICE)
    monkeypatch.setattr(models, "load", lambda *_args, **kw: SimpleNamespace(max_seq=kw["max_seq"]))
    config = tiny_export / "config.json"
    config.write_text(json.dumps(json.loads(config.read_text()) | {"vocab_size": 64}))
    reply = wire.send(load_request(tiny_export))
    assert reply.get("family") == "qwen3", reply
    assert pipeline.closed == 1
    error = wire.send(image_request())
    assert (error["kind"], error["id"], error["param"]) == ("image", "r17", "model")
    assert not closed
    assert wire.send(load_request(image_export.root))["family"] == "z_image_turbo"
    assert closed == [handle]


def padded_png(png, size):
    ancillary = b"npAd" + bytes(size - len(png) - 12)
    chunk = (
        struct.pack(">I", len(ancillary) - 4) + ancillary + struct.pack(">I", zlib.crc32(ancillary))
    )
    return png[:-12] + chunk + png[-12:]


def test_image_png_limit_and_recovery(wire, image_export, monkeypatch):
    assert wire.send(load_request(image_export.root))["type"] == "loaded"
    request = image_request()
    encode = image_api.encode_png
    size = PNG_LIMIT
    monkeypatch.setattr(image_api, "encode_png", lambda *args: padded_png(encode(*args), size))
    assert len(decode_result(read_job(wire, request), request)) == PNG_LIMIT
    size += 1
    error = json.loads(read_job(wire, request))
    assert (error["kind"], error["id"], error["reason"]) == ("internal", "r17", "reply_too_large")
    monkeypatch.setattr(image_api, "encode_png", encode)
    decode_result(read_job(wire, request), request)
    assert len(image_export.opened) == 1 and image_export.opened[0].closed == 0


@pytest.mark.parametrize(
    "module,constant,cap",
    [
        (image_api, "MAX_METADATA_BYTES", 80),
        (serve_worker, "_MAX_PAYLOAD", 512),
    ],
)
def test_image_metadata_and_actual_frame_limits(
    wire, image_export, monkeypatch, module, constant, cap
):
    assert wire.send(load_request(image_export.root))["type"] == "loaded"
    request = image_request()
    with monkeypatch.context() as patch:
        patch.setattr(module, constant, cap)
        error = json.loads(read_job(wire, request))
        assert (error["kind"], error["id"], error["reason"]) == (
            "internal",
            "r17",
            "reply_too_large",
        )
    assert image_export.opened[0].closed == 0
    decode_result(read_job(wire, request), request)


@pytest.mark.parametrize("malformed", ["oversized", "truncated"])
def test_image_worker_frame_limit_and_fatal_input(wire, image_export, malformed):
    assert wire.send(load_request(image_export.root))["type"] == "loaded"
    hello = json.dumps(HELLO).encode().ljust(FRAME_LIMIT, b" ")
    assert wire.send(hello)["type"] == "hello"
    wire.status = 1
    if malformed == "oversized":
        wire.write_raw(struct.pack("<I", FRAME_LIMIT + 1))
    else:
        wire.write_raw(struct.pack("<I", 60) + b'{"type":"image_generate"')
        wire.close_input()
    error = wire.read()
    assert error["kind"] == "protocol" and "id" not in error


@pytest.mark.parametrize("stage", ["text", "denoise:2", "vae"])
def test_active_image_cancel_at_each_boundary(wire, image_export, stage):
    assert wire.send(load_request(image_export.root))["type"] == "loaded"
    (pipeline,) = image_export.opened
    entered, resume = threading.Event(), threading.Event()

    def pause(label):
        if label == stage:
            entered.set()
            assert resume.wait(5)

    pipeline.at_boundary = pause
    request = image_request(steps=3)
    assert wire.send(request) == progress("r17", 0, 2)
    assert entered.wait(5)
    wire.cancel("r17")
    resume.set()
    reply = wire.read()
    while reply["type"] == "image_progress":
        reply = wire.read()
    assert (reply["type"], reply["kind"], reply["id"]) == ("error", "cancel", "r17")
    assert pipeline.boundaries[-1] == stage and pipeline.closed == 0
    decode_result(read_job(wire, request), request)


def test_queued_image_cancel_is_immediate_and_releases_id(wire, image_export):
    assert wire.send(load_request(image_export.root))["type"] == "loaded"
    (pipeline,) = image_export.opened
    entered, resume = threading.Event(), threading.Event()

    def pause(label):
        if label == "text":
            entered.set()
            assert resume.wait(5)

    pipeline.at_boundary = pause
    active = image_request()
    assert wire.send(active) == progress("r17", 0, 1)
    assert entered.wait(5)
    queued = image_request(id="queued", seed=0)
    wire.write(queued)
    wire.cancel("queued")
    reply = wire.read()
    assert (reply["type"], reply["kind"], reply["id"]) == ("error", "cancel", "queued")
    assert len(pipeline.calls) == 1
    wire.cancel("unknown")
    wire.write(queued)
    wire.write(queued)
    wire.write(image_request(seed=None))
    wire.cancel("unknown")
    resume.set()
    assert wire.read() == progress("r17", 1, 1)
    decode_result(wire.read_payload(), active)
    assert wire.read() == progress("queued", 0, 1)
    assert wire.read() == progress("queued", 1, 1)
    decode_result(wire.read_payload(), queued)
    duplicate = {"type": "error", "kind": "protocol", "msg": "duplicate in-flight id"}
    assert wire.read() == duplicate and wire.read() == duplicate
    assert wire.send(HELLO)["type"] == "hello"
    assert [call[-1] for call in pipeline.calls] == [42, 0]


def test_worker_flushes_start_before_inference(wire, image_export, monkeypatch):
    assert wire.send(load_request(image_export.root))["type"] == "loaded"
    (pipeline,) = image_export.opened
    entered, resume = threading.Event(), threading.Event()

    def partial_start(fd, data):
        if fd == wire.reply_fd and b'"stage":"start"' in bytes(data) and not entered.is_set():
            written = os.write(fd, data[:5])
            entered.set()
            assert resume.wait(5)
            return written
        return os.write(fd, data)

    monkeypatch.setattr(serve_worker.os, "write", partial_start)
    request = image_request()
    wire.write(request)
    assert entered.wait(5)
    assert not pipeline.calls
    resume.set()
    assert wire.read() == progress("r17", 0, 1)
    assert wire.read() == progress("r17", 1, 1)
    decode_result(wire.read_payload(), request)


def test_queued_cancel_keeps_reader_live_with_a_full_reply_pipe(wire, image_export, monkeypatch):
    assert wire.send(load_request(image_export.root))["type"] == "loaded"
    (pipeline,) = image_export.opened
    entered, resume, backpressured = (threading.Event() for _ in range(3))

    def pause(_stage):
        entered.set()
        assert resume.wait(10)

    def observe_write(fd, data):
        try:
            return os.write(fd, data)
        except BlockingIOError:
            if b'"id":"queued"' in data.tobytes():
                backpressured.set()
            raise

    pipeline.at_boundary = pause
    monkeypatch.setattr(serve_worker.os, "write", observe_write)
    assert wire.send(image_request()) == progress("r17", 0, 1)
    assert entered.wait(5)

    padding = 0
    try:
        # Fill the real nonblocking pipe while the active request is between writes.
        for chunk in (bytes(select.PIPE_BUF), b"\0"):
            while True:
                try:
                    padding += os.write(wire.reply_fd, chunk)
                except BlockingIOError:
                    break
        wire.write(image_request(id="queued"))
        wire.write({"type": "cancel", "id": "queued"})
        assert backpressured.wait(5)
        wire.write(image_request(id="queued"))
        wire.write({"type": "cancel", "id": "r17"})
        wire.wait_cancel("queued")
        wire.wait_cancel("r17")
    finally:
        resume.set()
        assert wire.read_exact(padding) == bytes(padding)

    replies = [wire.read(), wire.read(), wire.read()]
    assert {(r["type"], r["kind"], r.get("id")) for r in replies} == {
        ("error", "cancel", "queued"),
        ("error", "cancel", "r17"),
        ("error", "protocol", None),
    }
    assert pipeline.boundaries == ["text"] and pipeline.closed == 0
    assert wire.send(HELLO)["device"] is not None


@pytest.mark.parametrize("committed", [False, True])
def test_image_terminal_commit_wins_only_after_selection(
    wire, image_export, monkeypatch, committed
):
    assert wire.send(load_request(image_export.root))["type"] == "loaded"
    entered, resume = threading.Event(), threading.Event()
    write_frame = serve_worker._write_frame
    encode_png = image_api.encode_png

    def pause():
        entered.set()
        assert resume.wait(5)

    def hold_write(fd, reply, **kw):
        if reply["type"] == "image_result":
            pause()
        return write_frame(fd, reply, **kw)

    def hold_encode(*args):
        pause()
        return encode_png(*args)

    if committed:
        monkeypatch.setattr(serve_worker, "_write_frame", hold_write)
    else:
        monkeypatch.setattr(image_api, "encode_png", hold_encode)
    request = image_request()
    assert wire.send(request) == progress("r17", 0, 1)
    assert wire.read() == progress("r17", 1, 1)
    assert entered.wait(5)
    wire.cancel("r17")
    resume.set()
    if committed:
        decode_result(wire.read_payload(), request)
    else:
        assert wire.read()["kind"] == "cancel"
    assert wire.send(HELLO)["device"] is not None
    assert image_export.opened[0].closed == 0


@pytest.mark.parametrize(
    "failure,kind",
    [
        (RuntimeError("backend failed"), "internal"),
        (MemoryError(), "oom"),
        (OSError(errno.ENOMEM, "alloc failed"), "oom"),
        (RuntimeError("Out of memory"), "oom"),
    ],
)
def test_image_execution_failure_evicts_model(wire, image_export, failure, kind):
    assert wire.send(load_request(image_export.root))["type"] == "loaded"
    (pipeline,) = image_export.opened

    def fail(_stage):
        raise failure

    pipeline.at_boundary = fail
    assert wire.send(image_request()) == progress("r17", 0, 1)
    reply = wire.read()
    assert (reply["type"], reply["kind"], reply["id"]) == ("error", kind, "r17")
    assert pipeline.closed == 1
    assert wire.send(image_request())["kind"] == "state"
    assert wire.send(load_request(image_export.root))["type"] == "loaded"
    decode_result(read_job(wire, image_request()), image_request())


@pytest.mark.parametrize("bad_progress", [True, 0, 2, 1, None])
def test_invalid_pipeline_progress_or_rgb_is_an_execution_error(wire, image_export, bad_progress):
    assert wire.send(load_request(image_export.root))["type"] == "loaded"
    (pipeline,) = image_export.opened

    def broken(_prompt, _width, _height, _steps, _seed, on_progress, _cancelled):
        if bad_progress is not None:
            on_progress(bad_progress)
            on_progress(bad_progress)
        return b"incomplete RGB"

    pipeline.generate = broken
    assert wire.send(image_request()) == progress("r17", 0, 1)
    if type(bad_progress) is int and bad_progress == 1:
        assert wire.read() == progress("r17", 1, 1)
    reply = wire.read()
    assert (reply["type"], reply["kind"], reply["id"]) == ("error", "internal", "r17")
    assert pipeline.closed == 1


def test_cli_defaults_resolve_one_seed(image_export, tmp_path, monkeypatch, capsys):
    draws = []

    def randbits(bits):
        draws.append(bits)
        return 314159

    monkeypatch.setattr(image_api.secrets, "randbits", randbits)
    out = tmp_path / "output.png"
    assert cli.main(["image", str(image_export.root), "cube", "--out", str(out)]) == 0
    assert capsys.readouterr() == ("", "Seed: 314159\n")
    (pipeline,) = image_export.opened
    assert draws == [32] and pipeline.calls == [("cube", 1024, 1024, 9, 314159)]
    assert pipeline.closed == 1
    with Image.open(out) as image:
        assert image.mode == "RGB" and image.size == (1024, 1024)
        assert image.tobytes() == rgb_bytes(1024, 1024, 314159)
    assert sorted(tmp_path.iterdir()) == [out, image_export.root]


@pytest.mark.parametrize(
    "option",
    [
        ("--steps", "1"),
        ("--device-id", "-1"),
        ("--seed", "-1"),
        ("--seed", "4294967296"),
        ("--guidance", "1e-400"),
        ("--guidance", "1"),
        ("--size", "256x1024"),
        ("--size", "255x256"),
    ],
)
def test_cli_refuses_invalid_values(image_export, tmp_path, option):
    out = tmp_path / "output.png"
    argv = ["image", str(image_export.root), "cube", "--out", str(out), *option]
    assert cli.main(argv) == 1
    assert not out.exists() and sorted(tmp_path.iterdir()) == [image_export.root]
    for pipeline in image_export.opened:
        assert not pipeline.calls and pipeline.closed == 1


def test_cli_refuses_malformed_size_and_wrong_model(image_export, tiny_export, tmp_path, capsys):
    out = tmp_path / "output.png"
    argv = ["image", str(tiny_export), "cube", "--out", str(out), "--seed", "0"]
    with pytest.raises(SystemExit) as error:
        cli.main([*argv, "--size", "256X256"])
    assert error.value.code == 2
    capsys.readouterr()
    assert cli.main(argv) == 1
    assert "Seed: 0\n" in capsys.readouterr().err
    assert not image_export.opened and not out.exists()


@pytest.mark.parametrize("failure", ["device", "write", "ctrl-c-device", "ctrl-c-write", "replace"])
def test_cli_atomic_output_failure_and_interrupt(
    image_export, tmp_path, monkeypatch, capsys, failure
):
    out = tmp_path / "output.png"
    out.write_bytes(b"existing output")
    previous = signal.getsignal(signal.SIGINT)
    generate = FakePipeline.generate
    temporary_file = image_api.NamedTemporaryFile

    def device_work(self, *args):
        if failure == "device":
            raise RuntimeError("test device failure")
        if failure == "ctrl-c-device":
            self.at_boundary = lambda _stage: signal.raise_signal(signal.SIGINT)
        return generate(self, *args)

    def open_staging_file(**kwargs):
        staged = temporary_file(**kwargs)
        write = staged.write

        def write_file(data):
            if failure == "write":
                write(data[:4])
                raise OSError("test write failure")
            written = write(data)
            if failure == "ctrl-c-write":
                signal.raise_signal(signal.SIGINT)
            return written

        staged.write = write_file
        return staged

    def fail_replace(_path, _target):
        raise OSError("test replace failure")

    monkeypatch.setattr(FakePipeline, "generate", device_work)
    monkeypatch.setattr(image_api, "NamedTemporaryFile", open_staging_file)
    if failure == "replace":
        monkeypatch.setattr(Path, "replace", fail_replace)
    argv = [
        "image",
        str(image_export.root),
        "cube",
        "--out",
        str(out),
        "--seed",
        "42",
        "--size",
        "256x256",
    ]
    status = cli.main(argv)
    assert status == (130 if failure.startswith("ctrl-c") else 1)
    assert capsys.readouterr().err.startswith("Seed: 42\n")
    assert signal.getsignal(signal.SIGINT) == previous
    assert out.read_bytes() == b"existing output"
    assert sorted(tmp_path.iterdir()) == [out, image_export.root]
    assert image_export.opened[0].closed == 1


@pytest.mark.parametrize("committing", [False, True])
def test_cli_sigint_at_rename_boundary(image_export, tmp_path, monkeypatch, committing):
    out = tmp_path / "output.png"
    out.write_bytes(b"existing output")
    previous = signal.getsignal(signal.SIGINT)
    sigmask, replace = signal.pthread_sigmask, Path.replace
    renames = []
    interrupts = []
    pending_signals = []

    def enter_commit(how, mask):
        if how == signal.SIG_BLOCK and signal.SIGINT in mask and not committing:
            interrupts.append("before commit")
            signal.raise_signal(signal.SIGINT)
        return sigmask(how, mask)

    def at_rename(path, target):
        renames.append(path)
        if committing:
            interrupts.append("in commit")
            signal.raise_signal(signal.SIGINT)
            pending_signals.append(signal.SIGINT in signal.sigpending())
        return replace(path, target)

    monkeypatch.setattr(signal, "pthread_sigmask", enter_commit)
    monkeypatch.setattr(Path, "replace", at_rename)
    status = cli.main(
        ["image", str(image_export.root), "cube", "--out", str(out), "--size", "256x256"]
    )
    if committing:
        assert status == 0 and len(renames) == 1
        assert interrupts == ["in commit"]
        assert pending_signals == [True]
        assert renames[0].parent == out.parent
        with Image.open(out) as image:
            assert image.size == (256, 256)
    else:
        assert status == 130 and not renames
        assert interrupts == ["before commit"]
        assert out.read_bytes() == b"existing output"
    assert sorted(tmp_path.iterdir()) == [out, image_export.root]
    assert signal.getsignal(signal.SIGINT) == previous
