# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host checks for embedding metadata, tokenization, framing, and CLI output."""

import base64
import fcntl
import json
import math
import os
import resource
import select
import struct
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing

from tensix_runner import cli, device, embedding, models, ops, serve_worker
from tensix_runner.export import Export, ExportError
from tensix_runner.models.qwen3 import Config, Qwen3

METADATA = {
    "version": 1,
    "pooling": "last_token",
    "dimensions": 64,
    "min_dimensions": 32,
    "reduction": "prefix",
}


@pytest.fixture
def export_dir(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "hidden_size": 64,
                "max_position_embeddings": 63,
                "vocab_size": 6,
            }
        )
    )
    (tmp_path / "embedding.json").write_text(json.dumps(METADATA))
    (tmp_path / "quant4.json").write_text(
        json.dumps({"layers": {"0": {"self_attn.q_proj": "bf16"}}})
    )
    save_file(
        {"model.layers.0.self_attn.q_proj.weight": torch.zeros(64, 64, dtype=torch.bfloat16)},
        tmp_path / "model.safetensors",
    )
    tok = Tokenizer(WordLevel({"?": 0, "[S]": 1, "[E]": 2, "a": 3, "b": 4, "한글": 5}, "?"))
    tok.pre_tokenizer = WhitespaceSplit()
    tok.post_processor = TemplateProcessing(
        single="[S] $A [E]", special_tokens=[("[S]", 1), ("[E]", 2)]
    )
    tok.enable_padding(length=8)
    tok.enable_truncation(max_length=3, direction="left")
    tok.save(str(tmp_path / "tokenizer.json"))
    return tmp_path


@pytest.mark.parametrize(
    "patch",
    [
        {"version": True},
        {"version": 2},
        {"pooling": "mean"},
        {"dimensions": 32},
        {"dimensions": 16_385},
        {"dimensions": 64.0},
        {"min_dimensions": False},
        {"min_dimensions": 65},
        {"reduction": "none"},
        {"reduction": "other"},
    ],
)
def test_metadata_validation(export_dir, patch):
    (export_dir / "embedding.json").write_text(json.dumps(METADATA | patch))
    with pytest.raises(ExportError, match="embedding.json"):
        Export(export_dir)


def test_metadata_native_only_and_missing(export_dir):
    ex = Export(export_dir)
    assert ex.embedding == METADATA
    ex.close()
    path = export_dir / "embedding.json"
    native_only = METADATA | {"reduction": "none", "min_dimensions": 64}
    path.write_text(json.dumps(native_only))
    ex = Export(export_dir)
    assert ex.embedding == native_only
    assert embedding.dimensions_for(ex.embedding, None) == 64
    with pytest.raises(embedding.EmbeddingError, match="invalid dimensions"):
        embedding.dimensions_for(ex.embedding, 63)
    ex.close()
    path.write_text('{"version":1,"version":1}')
    with pytest.raises(ExportError, match="duplicate"):
        Export(export_dir)
    path.unlink()
    ex = Export(export_dir)
    assert ex.embedding is None
    ex.close()


@pytest.mark.parametrize("patch", [{"model_type": "qwen2"}, {"use_sliding_window": True}])
def test_metadata_rejects_unsupported_decoder(export_dir, patch):
    path = export_dir / "config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | patch))
    with pytest.raises(ExportError, match="embedding.json"):
        Export(export_dir)


def test_null_rope_parameters_use_default(export_dir):
    path = export_dir / "config.json"
    config = json.loads(path.read_text()) | {
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_parameters": None,
    }
    path.write_text(json.dumps(config))
    export = Export(export_dir)
    try:
        assert Config(export.text_config).theta == 1e6
    finally:
        export.close()


@pytest.mark.parametrize("magnitude", [1e20, 1e-25])
def test_embedding_normalizes_fp32_prefix(monkeypatch, magnitude):
    def slice_tensor(x, start, end):
        return x[tuple(slice(lo, hi) for lo, hi in zip(start, end, strict=True))]

    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        SimpleNamespace(
            abs=torch.abs,
            deallocate=lambda _: None,
            div=lambda x, scale, **_: torch.div(x, scale),
            fill_implicit_tile_padding=lambda x, _: x,
            float32=torch.float32,
            max=lambda x, *, dim, keepdim, **_: torch.amax(x, dim=dim, keepdim=keepdim),
            multiply=torch.multiply,
            rsqrt=lambda x, **_: torch.rsqrt(x),
            slice=slice_tensor,
            square=torch.square,
            sum=lambda x, *, dim, keepdim, **_: torch.sum(x, dim=dim, keepdim=keepdim),
            to_torch=lambda x: x,
            typecast=lambda x, dtype: x.to(dtype),
        ),
    )
    monkeypatch.setattr(ops, "rms_norm", lambda x, *_: x)
    monkeypatch.setattr(ops, "compute_config", lambda *_: None)
    model = SimpleNamespace(
        cfg=SimpleNamespace(dim=3, eps=1e-6),
        final_norm=None,
        ids=lambda tokens: tokens,
        embed=lambda _: torch.tensor([[[[1, 0, 0], [-4 * magnitude, -3 * magnitude, 1e30]]]]),
        prefill_layers=lambda x: x,
    )
    assert Qwen3.text_embedding(model, [3, 4], 2) == pytest.approx([-0.8, -0.6])


def test_tokenizer_truncates_content_before_specials(export_dir, monkeypatch):
    tok = embedding.tokenizer(SimpleNamespace(root=export_dir))
    assert embedding.prepare(tok, ["a b a"], 4, True) == ([[1, 3, 4, 2]], 4)
    assert embedding.prepare(tok, ["a b a"], 2, True) == ([[1, 2]], 2)
    with pytest.raises(embedding.EmbeddingError, match="max_tokens"):
        embedding.prepare(tok, ["a b a"], 1, True)
    with pytest.raises(embedding.EmbeddingError, match="max_tokens"):
        embedding.prepare(tok, ["a", "a b a"], 4, False)

    monkeypatch.setattr(embedding, "MAX_BATCH_TOKENS", 6)
    assert embedding.prepare(tok, ["a b a", " b a b "], 3, True) == ([[1, 3, 2], [1, 4, 2]], 6)
    with pytest.raises(embedding.EmbeddingError, match="batch exceeds"):
        embedding.prepare(tok, ["a b", "b a"], 4, False)
    tok.post_processor = None
    with pytest.raises(embedding.EmbeddingError, match="no tokens"):
        embedding.prepare(tok, ["  "], 4, False)


def test_truncate_repeated_template_discards_overflows(export_dir):
    tok = embedding.tokenizer(SimpleNamespace(root=export_dir))
    tok.post_processor = TemplateProcessing(single=" ".join(["$A"] * 16))
    assert embedding.prepare(tok, ["a b " * 32], 64, True) == ([[3, 4] * 32], 64)


def test_little_endian_packing_and_maximum_result():
    assert embedding.pack([1.0, -0.0, 0.5]) == "AACAPwAAAIAAAAA/"
    largest = embedding.pack([1.0] + [0.0] * 16_383)
    assert len(largest) * 64 == 5_592_576
    assert base64.b64decode(largest, validate=True)[:8] == b"\0\0\x80?\0\0\0\0"


def request(**fields):
    return {
        "type": "embed",
        "id": "r17",
        "inputs": ["a", "한글"],
        "pooling": "model",
        "normalize": True,
        "truncate": False,
        "dimensions": None,
        "max_tokens": 32,
        "dtype": "f32",
    } | fields


@pytest.mark.parametrize(
    "fields",
    [
        {"dimensions": True},
        {"inputs": [1]},
        {"normalize": 1},
        {"max_tokens": False},
        {"dtype": None},
    ],
)
def test_mistyped_fields_keep_valid_id(fields):
    action, error = serve_worker._parse_request(json.dumps(request(**fields)).encode())
    assert action == "error" and error["kind"] == "protocol" and error["id"] == "r17"


def test_required_dimensions_and_id_bytes():
    missing = request()
    del missing["dimensions"]
    assert serve_worker._parse_request(json.dumps(missing).encode())[1]["id"] == "r17"
    for invalid in ("", "한" * 43, "\ud800", 1):
        action, error = serve_worker._parse_request(json.dumps(request(id=invalid)).encode())
        assert action == "error" and error["kind"] == "protocol" and "id" not in error
    assert (
        serve_worker._parse_request(json.dumps(request(id="한" * 42 + "ab")).encode())[0]
        == "request"
    )


@pytest.fixture
def stub_device(monkeypatch):
    closed = []
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_device=closed.append))
    monkeypatch.setattr(device, "open_device", lambda device_id, **_: device_id)
    monkeypatch.setattr(
        device, "info", lambda _: device.DeviceInfo("blackhole", (8, 8), 8, 1024, False)
    )
    calls = []

    def infer(tokens, dimensions):
        calls.append((tokens, dimensions))
        return ([1.0, 0.0] if tokens[1] == 3 else [0.0, 1.0]) + [0.0] * (dimensions - 2)

    state = SimpleNamespace(calls=calls, closed=closed, infer=infer, loads=[])

    def load(export, dev, **options):
        state.loads.append((dev, options))
        return SimpleNamespace(
            max_seq=options["max_seq"], text_embedding=lambda *a: state.infer(*a)
        )

    monkeypatch.setattr(models, "load", load)
    return state


@pytest.fixture
def wire(monkeypatch, stub_device):
    request_read, request_write = os.pipe()
    reply_read, reply_write = os.pipe()
    monkeypatch.setattr(
        serve_worker,
        "os",
        SimpleNamespace(
            read=lambda _, count: os.read(request_read, count),
            write=os.write,
            set_blocking=os.set_blocking,
        ),
    )
    worker = serve_worker._Worker(reply_write)
    statuses = []
    thread = threading.Thread(target=lambda: statuses.append(worker.run()), daemon=True)
    thread.start()

    def write(frame):
        serve_worker._write_frame(request_write, frame)

    def read_exact(size):
        data = bytearray()
        while len(data) < size:
            assert select.select([reply_read], [], [], 5)[0], "timed out waiting for worker"
            chunk = os.read(reply_read, size - len(data))
            assert chunk, "worker closed its reply pipe"
            data.extend(chunk)
        return data

    def read():
        return json.loads(read_exact(int.from_bytes(read_exact(4), "little")))

    def send(frame):
        write(frame)
        return read()

    try:
        yield SimpleNamespace(write=write, read=read, send=send, device=stub_device)
    finally:
        os.close(request_write)
        thread.join(6)
        for fd in (request_read, reply_read, reply_write):
            os.close(fd)
        assert statuses == [0]


def load_request(export_dir, **options):
    return {
        "type": "load",
        "dir": str(export_dir),
        "max_seq": 64,
        "trace": False,
        "trace_mb": 0,
        "kernels": False,
        "device_id": 0,
    } | options


def test_embed_frames_and_recoverable_errors(wire, export_dir):
    assert "embed" in wire.send({"type": "hello", "proto": 1})["features"]
    assert wire.send(request())["kind"] == "state"
    assert wire.send(load_request(export_dir, trace_mb=1))["kind"] == "load"
    assert not wire.device.loads
    loaded = wire.send(load_request(export_dir))
    assert (loaded["type"], loaded["max_seq"], loaded["embedding"]) == ("loaded", 64, METADATA)
    assert wire.device.loads == [(0, {"max_seq": 64, "trace": False, "embedding_only": True})]
    wrong = wire.send({"type": "generate", "id": "g", "tokens": [3], "stop_ids": [], "max_new": 1})
    assert (wrong["kind"], wrong["param"]) == ("generate", "model")
    for fields, param in [
        ({"dimensions": 31}, "dimensions"),
        ({"pooling": "last_token"}, "pooling"),
        ({"normalize": False}, "normalize"),
        ({"dtype": "f16"}, "dtype"),
        ({"max_tokens": 64}, "max_tokens"),
        ({"max_tokens": 2}, "inputs"),
        ({"inputs": [""]}, "inputs"),
        ({"inputs": ["a"] * 65}, "inputs"),
        ({"inputs": ["한" * 350_000]}, "inputs"),
    ]:
        error = wire.send(request(**fields))
        assert (error["type"], error["id"], error["kind"], error["param"]) == (
            "error",
            "r17",
            "embed",
            param,
        )
    assert wire.device.calls == [] and wire.device.closed == []

    assert wire.send(request(dimensions=33)) == {"type": "embed_start", "id": "r17"}
    reply = wire.read()
    assert reply["type"] == "embed_result" and reply["id"] == "r17"
    assert (reply["dtype"], reply["encoding"], reply["dimensions"], reply["prompt_tokens"]) == (
        "f32",
        "base64",
        33,
        6,
    )
    assert math.isfinite(reply["seconds"]) and reply["seconds"] >= 0
    vectors = [
        struct.unpack("<33f", base64.b64decode(v, validate=True)) for v in reply["embeddings"]
    ]
    assert vectors == [(1.0, 0.0) + (0.0,) * 31, (0.0, 1.0) + (0.0,) * 31]
    assert wire.device.calls == [([1, 3, 2], 33), ([1, 5, 2], 33)]
    assert wire.send({"type": "hello", "proto": 1})["type"] == "hello"

    (export_dir / "embedding.json").unlink()
    assert "embedding" not in wire.send(load_request(export_dir, passes=2))
    assert wire.device.loads[-1] == (0, {"max_seq": 64, "trace": False, "passes": 2})
    assert wire.send(request())["param"] == "model"


@pytest.mark.parametrize("truncate", [False, True])
def test_embed_post_processes_once_and_checks_final_ids(wire, export_dir, truncate):
    path = export_dir / "tokenizer.json"
    tok = Tokenizer.from_file(str(path))
    tok.post_processor = TemplateProcessing(single="$A $A")
    tok.save(str(path))
    assert wire.send(load_request(export_dir))["type"] == "loaded"
    assert (
        wire.send(request(inputs=["a"], max_tokens=3, truncate=truncate))["type"] == "embed_start"
    )
    assert wire.read()["prompt_tokens"] == 2
    assert wire.device.calls == [([3, 3], 64)]

    reply = wire.send(request(inputs=["a b"], max_tokens=3, truncate=truncate))
    if truncate:
        assert reply["type"] == "embed_start"
        assert wire.read()["prompt_tokens"] == 2
        assert wire.device.calls == [([3, 3], 64)] * 2
    else:
        assert (reply["type"], reply["kind"], reply["param"]) == ("error", "embed", "inputs")
        assert len(wire.device.calls) == 1


def test_frame_write_waits_on_high_reply_fd(monkeypatch):
    minimum_fd = 1024
    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard_limit != resource.RLIM_INFINITY and hard_limit <= minimum_fd:
        pytest.skip("the descriptor limit does not allow an fd outside select()'s range")

    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as reader, os.fdopen(write_fd, "wb") as writer:
        raise_limit = soft_limit != resource.RLIM_INFINITY and soft_limit <= minimum_fd
        if raise_limit:
            resource.setrlimit(resource.RLIMIT_NOFILE, (minimum_fd + 1, hard_limit))
        try:
            reply_fd = fcntl.fcntl(writer.fileno(), fcntl.F_DUPFD, minimum_fd)
        finally:
            if raise_limit:
                resource.setrlimit(resource.RLIMIT_NOFILE, (soft_limit, hard_limit))

        blocked = False

        def write_with_backpressure(fd, data):
            nonlocal blocked
            if not blocked:
                blocked = True
                raise BlockingIOError
            return os.write(fd, data)

        with os.fdopen(reply_fd, "wb") as reply:
            monkeypatch.setattr(serve_worker, "os", SimpleNamespace(write=write_with_backpressure))
            serve_worker._write_frame(reply.fileno(), {"type": "unloaded"})
        payload = b'{"type":"unloaded"}'
        assert reader.read(4 + len(payload)) == len(payload).to_bytes(4, "little") + payload


@pytest.mark.parametrize("terminal", ["result", "malformed", "oversized"])
def test_embed_reserves_id_until_terminal_write_finishes(wire, export_dir, monkeypatch, terminal):
    assert wire.send(load_request(export_dir))["type"] == "loaded"
    if terminal == "oversized":
        monkeypatch.setattr(serve_worker, "_MAX_PAYLOAD", 512)
    writing = threading.Event()
    duplicates_read = threading.Event()
    reuse_read = threading.Event()
    send = serve_worker._Worker._send
    read_frame = serve_worker._read_frame

    def blocked_send(worker, reply, *, on_written=None):
        first_terminal = (
            reply.get("id") == "r17"
            and reply["type"] != "embed_start"
            and (terminal != "oversized" or reply.get("reason") == "reply_too_large")
            and not writing.is_set()
        )
        if first_terminal:
            writing.set()
            assert duplicates_read.wait(5)
        send(worker, reply, on_written=on_written)
        if first_terminal:
            assert reuse_read.wait(5)

    def read_with_barrier():
        payload = read_frame()
        if payload:
            barrier = json.loads(payload).get("barrier")
            if barrier == "duplicates":
                duplicates_read.set()
            elif barrier == "reuse":
                reuse_read.set()
        return payload

    monkeypatch.setattr(serve_worker._Worker, "_send", blocked_send)
    monkeypatch.setattr(serve_worker, "_read_frame", read_with_barrier)
    if terminal == "malformed":
        wire.write(request(truncate="false"))
    else:
        assert wire.send(request())["type"] == "embed_start"
    assert writing.wait(5)
    wire.write(request(truncate="false"))
    wire.write(request())
    wire.write({"type": "hello", "proto": 1, "barrier": "duplicates"})
    assert wire.read()["id"] == "r17"
    wire.write(request(truncate="false"))
    wire.write({"type": "hello", "proto": 1, "barrier": "reuse"})
    duplicate = {"type": "error", "kind": "protocol", "msg": "duplicate in-flight id"}
    assert [wire.read() for _ in range(2)] == [duplicate] * 2
    assert wire.read()["type"] == "hello"
    assert wire.read()["id"] == "r17"
    assert wire.read()["type"] == "hello"


def test_embed_cancel_queue_and_active_then_reuse(wire, export_dir, monkeypatch):
    assert wire.send(load_request(export_dir))["type"] == "loaded"
    entered = threading.Event()
    resume = threading.Event()
    read_frame = serve_worker._read_frame

    def read_with_barrier():
        payload = read_frame()
        if payload and json.loads(payload).get("barrier"):
            resume.set()
        return payload

    monkeypatch.setattr(serve_worker, "_read_frame", read_with_barrier)
    infer = wire.device.infer

    def blocked_infer(*args):
        entered.set()
        assert resume.wait(5), "reader did not handle cancel"
        return infer(*args)

    wire.device.infer = blocked_infer
    assert wire.send(request())["type"] == "embed_start"
    assert entered.wait(5), "embedding backend did not start"
    wire.write(request(id="queued"))
    wire.write(request(id="queued"))
    wire.write(request(id="queued", truncate="false"))
    wire.write(request(truncate="false"))
    wire.write(request(id="malformed", truncate="false"))
    wire.write(request(id="malformed"))
    wire.write({"type": "cancel", "id": "unknown"})
    wire.write({"type": "cancel", "id": "queued"})
    wire.write({"type": "cancel", "id": "r17"})
    wire.write({"type": "hello", "proto": 1, "barrier": True})
    for request_id in ("r17", "queued"):
        reply = wire.read()
        assert (reply["type"], reply["kind"], reply["id"]) == ("error", "cancel", request_id)
    duplicate = {"type": "error", "kind": "protocol", "msg": "duplicate in-flight id"}
    assert [wire.read() for _ in range(3)] == [duplicate] * 3
    assert wire.read()["id"] == "malformed"
    assert wire.read() == duplicate
    assert wire.read()["type"] == "hello"
    assert len(wire.device.calls) == 1 and wire.device.closed == []
    assert wire.send(request())["type"] == "embed_start"
    assert wire.read()["type"] == "embed_result"
    wire.write({"type": "cancel", "id": "r17"})
    assert wire.send(request())["type"] == "embed_start"
    assert wire.read()["type"] == "embed_result"


def test_embed_oversize_reply_keeps_model_loaded(wire, export_dir, monkeypatch):
    assert wire.send(load_request(export_dir))["type"] == "loaded"
    monkeypatch.setattr(serve_worker, "_MAX_PAYLOAD", 512)
    assert wire.send(request())["type"] == "embed_start"
    reply = wire.read()
    assert (reply["kind"], reply["reason"], reply["id"]) == ("internal", "reply_too_large", "r17")
    assert wire.device.closed == []
    assert wire.send(request(inputs=["a"], dimensions=32))["type"] == "embed_start"
    assert wire.read()["type"] == "embed_result"


@pytest.mark.parametrize("invalid", [0.0, 2.0, math.nan, math.inf])
def test_invalid_device_vector_unloads(wire, export_dir, invalid):
    assert wire.send(load_request(export_dir))["type"] == "loaded"
    wire.device.infer = lambda tokens, dim: [invalid] + [0.0] * (dim - 1)
    assert wire.send(request())["type"] == "embed_start"
    assert wire.read()["kind"] == "internal"
    assert wire.device.closed == [0]
    assert wire.send(request())["kind"] == "state"


def test_cli_flags_and_execution(export_dir, stub_device, monkeypatch):
    monkeypatch.setattr(cli, "cmd_embed", embedding._command_vectors)
    values = cli.main(
        [
            "embed",
            "--device-id",
            "2",
            "--max-seq",
            "3",
            "--dimensions",
            "33",
            "--truncate",
            str(export_dir),
            "a b",
            "--",
            "-a",
        ]
    )
    assert stub_device.loads == [(2, {"max_seq": 32, "embedding_only": True})]
    assert stub_device.calls == [([1, 3, 2], 33), ([1, 0, 2], 33)]
    assert len(values) == 2 and all(len(value) == 33 for value in values)
    assert stub_device.closed == [2]


@pytest.mark.parametrize("interrupt", [False, True])
def test_cli_stdout_and_interrupt(interrupt):
    code = """
import atexit
import os
import sys
from tensix_runner import cli, embedding

atexit.register(os.write, 1, b'native shutdown\\n')
def vectors(args):
    os.write(1, b'native output\\n')
    if sys.argv[1] == 'True':
        raise KeyboardInterrupt
    assert (args.device_id, args.max_seq, args.dimensions, args.truncate) == (0, 4096, None, False)
    return [[1.0, 0.0]]
embedding._command_vectors = vectors
raise SystemExit(cli.main(['embed', 'export', 'hello']))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(interrupt)], check=False, capture_output=True, timeout=15
    )
    assert (result.returncode, result.stdout) == (
        (130, b"") if interrupt else (0, b"[[1.0,0.0]]\n")
    )
    assert b"native output\n" in result.stderr and b"native shutdown\n" in result.stderr
