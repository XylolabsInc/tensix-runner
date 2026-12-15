# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Parakeet TDT on a tiny synthetic checkpoint: the family's device code run over torch against
transformers' ParakeetForTDT, exact packing, and the transcribe entry points."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import test_forecast_worker
import torch
import torch.nn.functional as F
from test_speech_worker import _load, _request

from tensix_runner import cli, generate, models, ops, serve_worker
from tensix_runner.export import Export
from tensix_runner.models import parakeet_tdt as pk

stub_device = test_forecast_worker.stub_device

ENCODER = {
    "hidden_size": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "conv_kernel_size": 9,
    "num_mel_bins": 16,
    "subsampling_conv_channels": 8,
    "subsampling_factor": 8,
    "scale_input": False,
    "attention_bias": False,
    "convolution_bias": False,
}
CONFIG = {
    "model_type": "parakeet_tdt",
    "architectures": ["ParakeetForTDT"],
    "encoder_config": ENCODER,
    "decoder_hidden_size": 32,
    "num_decoder_layers": 2,
    "vocab_size": 40,
    "blank_token_id": 39,
    "pad_token_id": 2,
    "durations": [0, 1, 2, 3, 4],
    "hidden_act": "relu",
    "max_symbols_per_step": 10,
}


def tiny(root, seed=0):
    """A random ParakeetForTDT saved as an export; its joint is sharpened so greedy emits text."""
    tf = pytest.importorskip("transformers")
    torch.manual_seed(seed)
    model = tf.ParakeetForTDT(tf.ParakeetTDTConfig(**CONFIG)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.3 / max(1, p.shape[-1]) ** 0.5)
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.running_mean.normal_(0, 0.1)
                m.running_var.uniform_(0.5, 1.5)
        model.joint.head.weight.mul_(8)
    # As the upstream checkpoint's: start on blank, stop on EOS 3, never pick a duration as a token.
    blank, width = CONFIG["blank_token_id"], CONFIG["vocab_size"] + len(CONFIG["durations"])
    model.generation_config = tf.GenerationConfig(
        decoder_start_token_id=blank,
        eos_token_id=3,
        pad_token_id=2,
        suppress_tokens=list(range(blank + 1, width)),
    )
    model.save_pretrained(root)
    return model


def tone(seconds=1.3, rate=pk.RATE):
    t = np.arange(int(seconds * rate)) / rate
    g = np.random.default_rng(1)
    x = 0.3 * np.sin(2 * np.pi * 440 * t) * np.sin(2 * np.pi * 3 * t) + 0.05 * g.standard_normal(
        len(t)
    )
    return x.astype(np.float32)[:, None]


def _slice(x, begins, ends, steps=None):
    steps = steps or [1] * len(begins)
    return x[tuple(slice(b, e, s) for b, e, s in zip(begins, ends, steps, strict=True))]


@pytest.fixture
def host_ttnn(monkeypatch):
    """The ttnn calls of the family, executed by torch in float32 on the host."""
    dtypes = {"float32": torch.float32, "bfloat16": torch.bfloat16, "int32": torch.int32}

    def linear(x, w, bias=None, **kw):
        y = x.float() @ w.float()
        return y if bias is None else y + bias

    def matmul(a, b, transpose_b=False, **kw):
        return a.float() @ (b.float().transpose(-1, -2) if transpose_b else b.float())

    backend = SimpleNamespace(
        **dtypes,
        uint32=torch.int64,
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="row",
        DRAM_MEMORY_CONFIG=None,
        from_torch=lambda x, dtype, **kw: x.to(dtype),
        as_tensor=lambda x, dtype, **kw: x.to(dtype),
        to_device=lambda t, *a, **kw: t,
        from_device=lambda t: t,
        to_torch=lambda t: t,
        to_layout=lambda x, layout: x,
        typecast=lambda x, dtype: x.to(dtype),
        reshape=lambda x, shape: x.reshape(shape),
        permute=torch.permute,
        slice=_slice,
        pad=lambda x, padding, value: F.pad(
            x, [n for p in reversed(padding) for n in p], value=value
        ),
        concat=lambda xs, dim: torch.cat(xs, dim),
        linear=linear,
        matmul=matmul,
        add=torch.add,
        subtract=torch.subtract,
        multiply=torch.multiply,
        divide=torch.divide,
        neg=torch.neg,
        sigmoid=torch.sigmoid,
        tanh=torch.tanh,
        silu=F.silu,
        relu=torch.relu,
        sin=torch.sin,
        cos=torch.cos,
        exp=torch.exp,
        log=torch.log,
        sqrt=torch.sqrt,
        rsqrt=torch.rsqrt,
        reciprocal=torch.reciprocal,
        remainder=torch.remainder,
        ge=torch.ge,
        lt=torch.lt,
        le=torch.le,
        logical_and=torch.logical_and,
        where=torch.where,
        maximum=lambda a, b: torch.maximum(a, torch.as_tensor(b)),
        minimum=torch.minimum,
        sum=lambda x, dim, keepdim: x.sum(dim, keepdim=keepdim),
        mean=lambda x, dim, keepdim: x.mean(dim, keepdim=keepdim),
        softmax=lambda x, dim, **kw: x.softmax(dim),
        layer_norm=lambda x, epsilon, weight, bias, **kw: F.layer_norm(
            x, x.shape[-1:], weight.flatten(), bias.flatten(), epsilon
        ),
        argmax=lambda x, dim: x.argmax(dim),
        zeros=lambda shape, dtype, **kw: torch.zeros(shape, dtype=dtype),
        ones=lambda shape, dtype, **kw: torch.ones(shape, dtype=dtype),
        moreh_arange=lambda a, b, step, dev, dtype: torch.arange(a, b, step, dtype=dtype),
    )
    monkeypatch.setitem(sys.modules, "ttnn", backend)
    monkeypatch.setattr(ops, "compute_config", lambda *a, **kw: None)
    return backend


@pytest.mark.parametrize("n", [320, 321, 479, 480, 20_800, 93_680])
def test_lengths_match_transformers(n):
    tf = pytest.importorskip("transformers")
    cfg = pk.Config.read(CONFIG)
    frames, valid, rows, valid_rows = pk.lengths(n, cfg)
    extractor = tf.ParakeetFeatureExtractor(feature_size=16, sampling_rate=pk.RATE)
    inputs = extractor(np.zeros(n, np.float32), sampling_rate=pk.RATE, return_tensors="pt")
    assert (frames, valid) == (inputs.input_features.shape[1], int(inputs.attention_mask.sum()))
    model = tf.ParakeetForTDT(tf.ParakeetTDTConfig(**CONFIG))
    want = model.encoder._get_subsampling_output_length(torch.tensor([frames, valid])).tolist()
    assert [rows, valid_rows] == want


@pytest.mark.parametrize(
    "change",
    [
        {"model_type": "parakeet_ctc"},
        {"hidden_act": "tanh"},
        {"encoder_config": {**ENCODER, "num_key_value_heads": 1}},
        {"encoder_config": {**ENCODER, "attention_bias": True}},
        {"encoder_config": {**ENCODER, "subsampling_factor": 6}},
    ],
)
def test_config_refusals(change):
    with pytest.raises(pk.ParakeetError):
        pk.Config.read({**CONFIG, **change})


def test_device_code_matches_transformers(tmp_path, host_ttnn):
    """Features, every encoder row and the greedy TDT ids of the family against ParakeetForTDT."""
    tf = pytest.importorskip("transformers")
    ref = tiny(tmp_path)
    samples = tone()
    extractor = tf.ParakeetFeatureExtractor(feature_size=16, sampling_rate=pk.RATE)
    inputs = extractor(samples[:, 0], sampling_rate=pk.RATE, return_tensors="pt")
    with torch.no_grad():
        enc = ref.get_audio_features(
            input_features=inputs.input_features, attention_mask=inputs.attention_mask
        )
        want = ref.generate(**inputs, return_dict_in_generate=True)
    export = Export(tmp_path)
    model = pk.Parakeet(export, None)
    torch.testing.assert_close(
        model.features(samples), inputs.input_features[0], atol=1e-3, rtol=1e-3
    )
    projected, rows, valid = model.encode(samples)
    assert (rows, valid) == (enc.pooler_output.shape[1], int(enc.attention_mask.sum()))
    torch.testing.assert_close(
        projected[:valid], enc.pooler_output[0, :valid], atol=1e-4, rtol=1e-3
    )
    ids, steps = model.greedy(projected, rows, valid)
    assert ids == want.sequences[0, 1:].tolist() and steps == want.durations[0, 1:].tolist()
    assert len(pk.text_ids(ids, model.cfg)) >= 3  # the path emits text, not only blanks


def test_relative_shift_matches_transformers(host_ttnn):
    tf = pytest.importorskip("transformers")
    scores = torch.randn(1, 3, 7, 13)
    attention = tf.models.parakeet.modeling_parakeet.ParakeetEncoderAttention
    want = attention._rel_shift(None, scores.clone())[..., :7]
    assert torch.equal(pk.relative_shift(scores, 3, 7), want)


def test_matrices_pack_exactly(tmp_path, host_ttnn):
    """Every matrix the loader packs is packed at its stored dtype, its values unmoved."""
    tiny(tmp_path)
    export = Export(tmp_path)
    count, moved = pk.check_matrices(export, None, host=False, device=None)
    assert moved == [] and count == len(pk.matrix_names(export.parakeet_config))
    assert all(name in export.weight_map for name in pk.matrix_names(export.parakeet_config))
    w = export.get("joint.head.weight")
    assert pk.pack(w).dtype == torch.float32 and torch.equal(pk.pack(w), w.T)


def _wav_file(path, samples, rate=pk.RATE):
    import wave

    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, len(pcm), "NONE", "not compressed"))
        f.writeframes(pcm.tobytes())
    return path


@pytest.fixture
def scripted(tmp_path, monkeypatch):
    """A tiny export whose model returns scripted ids per window, and a scripted tokenizer."""
    tiny(tmp_path)
    cfg = pk.Config.read(CONFIG)
    windows = []

    def transcribe_window(samples, limit=None, check_canceled=None):
        windows.append(samples.shape)
        return [39, 5, 39, 6, 2] if len(windows) % 2 else [39, 39]

    model = SimpleNamespace(cfg=cfg, transcribe_window=transcribe_window)
    monkeypatch.setattr(models, "load", lambda export, device: model)
    tok = SimpleNamespace(
        decode=lambda ids, skip_special_tokens: " ".join(map(str, ids)), token_to_id=lambda t: 2
    )
    monkeypatch.setattr(generate, "tokenizer", lambda export: tok)
    return SimpleNamespace(root=tmp_path, model=model, windows=windows)


def test_transcribe_cli(scripted, monkeypatch, capsys):
    from tensix_runner import device

    monkeypatch.setattr(device, "open_device", lambda index: "chip")
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_device=lambda dev: None))
    path = _wav_file(scripted.root / "clip.wav", np.zeros(pk.WINDOW + 4000, np.float32))
    assert cli.main(["transcribe", str(scripted.root), str(path)]) == 0
    assert capsys.readouterr().out == "5 6\n"  # the second window holds only blanks
    assert scripted.windows == [(pk.WINDOW, 1), (4000, 1)]
    for extra in (["--language", "en"], ["--do-sample"], ["--num-beams", "2"]):
        with pytest.raises(NotImplementedError, match="Parakeet"):
            cli.main(["transcribe", str(scripted.root), str(path), *extra])
    for command in (["run", "hello"], ["chat"]):
        with pytest.raises(NotImplementedError, match="transcribe"):
            cli.main([command[0], str(scripted.root), *command[1:]])


def test_worker_transcribe(scripted, stub_device, monkeypatch, tmp_path):
    worker = serve_worker._Worker(None)
    try:
        loaded = _load(worker, monkeypatch, scripted.root)
        assert (loaded["type"], loaded["family"]) == ("loaded", "parakeet_tdt")
        path = _wav_file(tmp_path / "clip.wav", np.zeros(8000, np.float32))
        reply = _request(worker, monkeypatch, "transcribe", id="asr", audio=str(path))
        assert reply["segments"] == ["5 6"] and reply["audio_seconds"] == 0.5
        reply = _request(worker, monkeypatch, "transcribe", id="x", audio=str(path), language="en")
        assert reply["type"] == "error" and "language" in reply["msg"]
        assert worker.model is scripted.model
    finally:
        worker._unload()


def test_short_window_is_silent(host_ttnn):
    model = pk.Parakeet.__new__(pk.Parakeet)
    model.encode = MagicMock()
    assert model.transcribe_window(np.zeros((300, 1), np.float32)) == []
    model.encode.assert_not_called()
