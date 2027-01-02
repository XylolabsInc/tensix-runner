# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only checks for both TinyASR variants, including the TTNN graph over Torch."""

import json
import os
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import test_forecast_worker
import test_parakeet_tdt
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from test_speech_worker import _load, _request

from tensix_runner import cli, device, models, serve_worker
from tensix_runner.export import Export, ExportError, checkpoint_model_type
from tensix_runner.models import tinyasr as asr
from tensix_runner.models import tinyasr_device as chip
from tensix_runner.tinyasr_pcc import Reference, stages

host_ttnn = test_parakeet_tdt.host_ttnn
stub_device = test_forecast_worker.stub_device


@pytest.fixture
def emulated(host_ttnn):
    host_ttnn.abs = torch.abs
    host_ttnn.expand = lambda x, shape: x.expand(shape)
    host_ttnn.gather = torch.gather
    host_ttnn.transpose = torch.transpose
    host_ttnn.softplus = F.softplus
    host_ttnn.clamp = torch.clamp
    return host_ttnn


@pytest.mark.parametrize("length", [0, 1, 119, 120, 7119, 7120, 7319, 7320, 17453, 32480])
def test_packet_boundaries(length):
    samples = np.arange(length, dtype=np.float32)
    buf = asr.PCM()
    actual = []
    for start in range(0, length, 97):
        actual.extend(buf.feed(samples[start : start + 97]))
        assert len(buf.tail) < asr.SPAN
    actual.extend(buf.feed([], finish=True))
    frames = (length + asr.RATE + 80) // 160
    count = 1 + (frames - 45) // 32 if length else 0
    assert len(actual) == count
    for i, (a, b) in enumerate(zip(actual, asr.windows(samples), strict=True)):
        np.testing.assert_array_equal(a, b)
        if i:
            np.testing.assert_array_equal(actual[i - 1][asr.STEP :], a[: -asr.STEP])
    with pytest.raises(ValueError, match="finished"):
        list(buf.feed([]))


def test_lookahead():
    x = np.arange(7320, dtype=np.float32)
    buf = asr.PCM()
    assert not list(buf.feed(x[:-1]))
    [first] = buf.feed(x[-1:])
    np.testing.assert_array_equal(first[:120], x[:120][::-1])
    np.testing.assert_array_equal(first[120:], x)


def test_frontend(emulated):
    model = chip.TinyASR.__new__(chip.TinyASR)
    model.device = None
    model.tt = emulated
    model.reshape = torch.reshape
    model.precise = True
    model.zeros_cache = {}
    model.fft = chip.split(chip.dft())
    model.mel = asr.mel_filters()
    ref = Reference(SimpleNamespace(tinyasr_config=None, weight_map={}))
    for x in [
        np.zeros(asr.SPAN, dtype=np.float32),
        np.random.default_rng(2).standard_normal(asr.SPAN, dtype=np.float32),
    ]:
        torch.testing.assert_close(model.features(x), ref.features(x), atol=0.003, rtol=0.0005)


def test_patch_offsets():
    x = torch.arange(5 * 6 * 3).float().reshape(5, 6, 3)
    table = torch.cat([x.view(-1, 3), torch.zeros(1, 3)])
    ids = chip.patches(5, 6, 3, (2, 1), 1)
    y = table[ids.long()].flatten(2)
    expected = F.unfold(x.permute(2, 0, 1)[None], 3, padding=(0, 1), stride=(2, 1))
    expected = expected[0].T.reshape(2, 6, 3, 9).transpose(-1, -2).flatten(2)
    torch.testing.assert_close(y, expected)


@pytest.mark.parametrize("k", [2, 3])
def test_grouped_conv(k):
    w = torch.randn(512, 4, k)
    x = torch.randn(6, 512)
    y = x.unfold(0, k, 1).transpose(1, 2).flatten(1) @ chip.grouped_weight(w)
    torch.testing.assert_close(y, F.conv1d(x.T, w, groups=128).T)


def test_position():
    for t in (2, 4, 8, 16):
        for zap in (True, False):
            b = asr.basis(zap, t)
            assert b.shape == (10 * t - 1, 128 if zap else 48)
            assert torch.isfinite(b).all()
            if zap:
                torch.testing.assert_close(b[9 * t - 1, :64], torch.ones(64))
                torch.testing.assert_close(b[9 * t - 1, 64:], torch.zeros(64))


class Scripted:
    def __init__(self, zap=True):
        self.cfg = asr.Config("ko" if zap else "en", (), (), (), (), (), ("<blk>", "▁a", "b"))
        self.calls = []

    def encode(self, pcm, state, chunks, observe):
        assert state.get("chunks", 0) == chunks
        state["chunks"] = chunks + 1
        return chunks

    def predict(self, context):
        return context

    def join(self, enc, frame, pred, observe):
        self.calls.append((enc, frame, pred[-1]))
        if frame == 0 and enc == 0:
            return (1, 3) if self.cfg.zap else (1, 0)
        return (0, 3) if self.cfg.zap else (0, 1)


def test_interleaved_duration_and_context():
    model = Scripted()
    a, b = asr.Stream(model), asr.Stream(model)
    x = np.zeros(asr.SPAN, dtype=np.float32)
    assert a.step(x) == b.step(x) == [1]
    assert a.skip == b.skip == 1
    assert a.step(x) == []
    assert (1, 1, 1) in model.calls
    assert b.chunks == 1 and a.chunks == 2
    assert a.context is not b.context
    with pytest.raises(ValueError):
        a.step(x[:-1])


def test_rnnt_limit():
    m = Scripted(False)
    s = asr.Stream(m)
    assert s.step(np.zeros(asr.SPAN)) == [1, 1, 1]
    assert s.skip == 0
    assert m.calls[3] == (0, 1, 1)


def test_tdt_zero_duration_limit():
    m = Scripted()
    m.join = lambda *a: (2, 0)
    s = asr.Stream(m)
    assert len(s.step(np.zeros(asr.SPAN))) == 40


@pytest.fixture
def fixture(tmp_path):
    c = {
        "n_langs": 1,
        "shared": 3104,
        "lang_size": 0,
        "context": 6,
        "chunk": 16,
        "left_context": 128,
        "n_stacks": 4,
        "dec_conv2_k": 4,
        "output_downsampling_factor": 2,
    }
    for i in range(4):
        for name, value in {
            "encoder_dim": [256, 384, 512, 384][i],
            "num_encoder_layers": [3, 4, 12, 4][i],
            "downsampling_factor": [1, 2, 4, 2][i],
            "num_heads": 4,
            "query_head_dim": 48,
            "value_head_dim": 64,
            "pos_head_dim": 4,
            "cnn_module_kernel": [31, 31, 0, 31][i],
        }.items():
            c[f"{name}.{i}"] = value
    config = {
        "format": "TZF7",
        "architecture": "zapformer",
        "text_config": {"lang.0": "ko"},
        "runtime_config": c,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "tokens.json").write_text(json.dumps(["<blk>"] + ["▁a"] * 3103))
    save_file({"decoder.conv.weight": torch.randn(512, 4, 3)}, tmp_path / "model.safetensors")
    with wave.open(str(tmp_path / "clip.wav"), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(16000))
    return tmp_path


def test_type_and_tokens(fixture):
    assert checkpoint_model_type(fixture) == "tinyasr"
    ex = Export(fixture)
    assert ex.tinyasr_config.text([1, 1]) == "a a"
    assert chip.check_weights(ex, True, None) == 1
    ex.close()
    (fixture / "tokens.json").write_text("[]")
    with pytest.raises(ExportError, match="tokens"):
        Export(fixture)


def test_cli(fixture, monkeypatch, capsys):
    monkeypatch.setattr(device, "open_device", lambda index: "chip")
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_device=lambda dev: None))
    monkeypatch.setattr(models, "load", lambda *a: Scripted())
    args = ["transcribe", str(fixture), str(fixture / "clip.wav")]
    assert cli.main(args) == 0
    assert capsys.readouterr().out == "a\n"
    with pytest.raises(ValueError, match="language"):
        cli.main([*args, "--language", "en"])
    with pytest.raises(NotImplementedError, match="TinyASR"):
        cli.main([*args, "--do-sample"])


def test_protocol(fixture, stub_device, monkeypatch):
    monkeypatch.setattr(models, "load", lambda *a: Scripted())
    worker = serve_worker._Worker(None)
    try:
        loaded = _load(worker, monkeypatch, fixture)
        assert loaded["family"] == "tinyasr"
        reply = _request(worker, monkeypatch, "transcribe", id="a", audio=str(fixture / "clip.wav"))
        assert reply["segments"] == ["a"] and reply["audio_seconds"] == 0.5
    finally:
        worker._unload()


def test_softmax_retains_fp32_when_simulated_matmul_does_not(fixture, emulated, monkeypatch):
    # Reproduce Wormhole simulation's matmul-only accumulation restriction.
    monkeypatch.setattr(
        chip.ops,
        "compute_config",
        lambda *a, matmul=False, **kw: SimpleNamespace(fp32_dest_acc_en=not matmul),
    )

    def softmax(x, *, dim, compute_kernel_config, **kw):
        assert compute_kernel_config.fp32_dest_acc_en
        return x.softmax(dim)

    def matmul(x, w, *, compute_kernel_config, **kw):
        assert not compute_kernel_config.fp32_dest_acc_en
        return x @ w

    monkeypatch.setattr(emulated, "softmax", softmax)
    monkeypatch.setattr(emulated, "matmul", matmul)
    ex = Export(fixture)
    try:
        model = chip.TinyASR(ex, None)
        x = torch.tensor([[1.0, 2.0]])
        torch.testing.assert_close(model.softmax(x), x.softmax(-1))
        torch.testing.assert_close(model.mm(x, x.T), x @ x.T)
        assert model.compute.fp32_dest_acc_en  # Relative softmax uses this too.
    finally:
        ex.close()


@pytest.mark.parametrize("pack", ["ko", "en-es-it-pt"])
def test_full_graph(emulated, pack):
    path = os.environ.get("TINYASR_FLOAT32")
    if not path:
        pytest.skip("set TINYASR_FLOAT32 to the upstream float32 folder")
    ex = Export(Path(path) / pack)
    try:
        m = models.load(ex, None, precise=True)
        ref = Reference(ex)
        assert chip.check_weights(ex, False, None) > 0
        samples = np.random.default_rng(42).normal(0, 0.1, 51200).astype(np.float32)
        scores = stages(ref, m, samples)
        assert min(scores.values()) > 0.999, scores
    finally:
        ex.close()


@pytest.mark.parametrize("thin", [False, True])
def test_bundle_with_http_wheels(tmp_path, monkeypatch, thin):
    import runpy

    folder = Path(__file__).resolve().parents[1] / "tools/tinyasr"
    monkeypatch.syspath_prepend(str(folder))
    builder = runpy.run_path(str(folder / "build.py"))
    pack = "en-es-it-pt"
    source = tmp_path / "source"
    weights = source / "checkpoints/float32" / pack
    weights.mkdir(parents=True)
    (source / "LICENSE").write_text("fixture")
    (source / "NOTICE").write_text("upstream attribution\n")
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("torch==2.16.0\n")
    for name in ("config.json", "tokens.json", "model.safetensors"):
        (weights / name).write_bytes(b"fixture")
    sha = builder["digest"](weights / "model.safetensors")
    monkeypatch.setitem(builder["SHA"], pack, sha)
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    for key in builder["WHEELS"]:
        (wheels / f"{key}-py3-none-any.whl").write_bytes(b"fixture")
        monkeypatch.setitem(builder["WHEELS"], key, sha)
    kernels = tmp_path / "kernels"
    (kernels / "tensix_kernels").mkdir(parents=True)
    for name in ("LICENSE", "NOTICE"):
        (kernels / name).write_text("fixture")
    args = SimpleNamespace(
        source=source,
        output=tmp_path / "output",
        kernels=kernels,
        results=tmp_path,
        wheels=wheels,
        metrics_only=False,
        thin=thin,
        constraints=constraints,
    )
    builder["build"](args, pack)
    root = args.output / "tinyasr-en-tt-model"
    manifest = json.loads((root / "tt_kernel_manifest.json").read_text())
    config = json.loads((root / "bundle_config.json").read_text())
    assert manifest["name"] == root.name == config["bundle_name"] == config["served_model_name"]
    assert (root / "weights").exists() is not thin
    assert json.loads((root / "weight_hashes.json").read_text())["model.safetensors"] == sha
    assert (root / "NOTICE.upstream").read_bytes() == (source / "NOTICE").read_bytes()
    assert (root / "constraints.txt").read_bytes() == constraints.read_bytes()
    deps = manifest["deps"]
    assert (deps["kind"], deps["app"]) == ("tt-dit-server", "app:app")
    assert deps["wheels"] and all((root / p).is_file() for p in deps["wheels"])
    assert pack in (root / "app.py").read_text()
    assert json.loads((root / "measurements.json").read_text()) == {}
    (tmp_path / f"{pack}.pcc.json").write_text('{"scores":{}}')
    args.metrics_only = True
    builder["build"](args, pack)
    assert json.loads((root / "measurements.json").read_text()) == {"pcc": {"scores": {}}}


def test_audio_bytes(fixture):
    from tensix_runner.whisper_audio import decode_wav

    path = fixture / "clip.wav"
    np.testing.assert_array_equal(asr.audio(path.read_bytes(), decode_wav), asr.audio(path))
    with pytest.raises(ValueError):
        asr.audio(b"bad", decode_wav)


def test_http_transcribe(fixture, monkeypatch):
    import asyncio
    import runpy
    import subprocess

    source = Path(__file__).resolve().parents[1] / "tools/tinyasr/bundle/app.py"
    monkeypatch.setenv("LD_PRELOAD", "/manager/ttnn/build/lib/_ttnncpp.so")
    app = runpy.run_path(str(source))["app"]
    # Compiler/linker children must start without the manager's TTNN preload.
    inherited = subprocess.check_output(
        [sys.executable, "-c", 'import os; print(os.environ.get("LD_PRELOAD", ""))'],
        text=True,
    )
    assert inherited.strip() == ""

    async def request(method, path, data=b""):
        messages = iter(
            [
                {"type": "http.request", "body": data[:33], "more_body": True},
                {"type": "http.request", "body": data[33:], "more_body": False},
            ]
        )
        sent = []

        async def receive():
            return next(messages)

        async def send(msg):
            sent.append(msg)

        await app({"type": "http", "method": method, "path": path}, receive, send)
        start, body = sent
        return start["status"], json.loads(body["body"])

    wav = (fixture / "clip.wav").read_bytes()
    assert asyncio.run(request("GET", "/health")) == (503, {"error": "model offline"})
    app.model = Scripted()
    assert asyncio.run(request("GET", "/health")) == (200, {"status": "ok"})
    route = "/v1/audio/transcriptions"
    assert asyncio.run(request("POST", route, b"bad"))[0] == 400
    assert asyncio.run(request("POST", route, wav)) == (200, {"text": "a"})


@pytest.mark.skipif(sys.platform != "linux", reason="Linux GIL-holding sleep")
def test_http_progress_while_python_thread_is_blocked(capfd):
    import ctypes
    import runpy

    source = Path(__file__).resolve().parents[1] / "tools/tinyasr/bundle/app.py"
    progress = runpy.run_path(str(source))["progress"]
    # PyDLL keeps the GIL, like a long native compiler call can do.
    libc = ctypes.PyDLL(None)
    with progress("Compiling test kernels", interval=0.02):
        libc.usleep(200_000)
    stderr = capfd.readouterr().err
    assert "Compiling test kernels" in stderr
    assert "still working" in stderr
    assert "complete" in stderr
