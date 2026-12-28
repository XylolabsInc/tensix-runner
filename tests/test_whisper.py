# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Whisper manifests, audio windows, log-mel features, projection layouts and window caches."""

import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tensix_runner import cli, ops
from tensix_runner import whisper_audio as audio
from tensix_runner.bfp import bfp, on_grid
from tensix_runner.export import Export, ExportError
from tensix_runner.models import whisper
from tensix_runner.models.whisper_config import (
    FRONTEND,
    TOKEN_TABLE,
    Config,
    Generation,
    parameters,
)
from tensix_runner.pcc import pcc

FIELDS = {
    "model_type": "whisper",
    "architectures": ["WhisperForConditionalGeneration"],
    "is_encoder_decoder": True,
    "d_model": 1280,
    "encoder_layers": 32,
    "decoder_layers": 32,
    "num_hidden_layers": 32,
    "encoder_attention_heads": 20,
    "decoder_attention_heads": 20,
    "encoder_ffn_dim": 5120,
    "decoder_ffn_dim": 5120,
    "num_mel_bins": 128,
    "max_source_positions": 1500,
    "max_target_positions": 448,
    "activation_function": "gelu",
    "vocab_size": 51866,
    "tie_word_embeddings": True,
    "scale_embedding": False,
    "use_cache": True,
    "apply_spec_augment": False,
}
GENERATION = {
    "decoder_start_token_id": 50258,
    "eos_token_id": 50257,
    "lang_to_id": {"<|en|>": 50259, "<|ko|>": 50264},
    "no_timestamps_token_id": 50364,
    "task_to_id": {"transcribe": 50360},
    "suppress_tokens": [1, 28],
    "begin_suppress_tokens": [220, 50257],
}


def fixture(root, depth, monkeypatch):
    """Describe full-sized shards without allocating their payloads in host tests."""
    fields = {**FIELDS, "decoder_layers": depth}
    shapes, extra, layers = {}, {}, {}
    for name, shape, sub in parameters(Config.read(fields)):
        shapes[name] = shape
        if sub:
            fmt = "bfp4" if name.startswith("model.encoder.") and sub in ("fc1", "fc2") else "bfp8"
            record = {"format": fmt, "online": False}
            if sub.startswith("encoder_attn."):
                layers.setdefault(name.split(".")[3], {})[sub] = record
            else:
                extra[name] = record
    meta = {
        "layers": layers,
        "extra": extra,
        "online_block": 0,
        "online_signs": None,
        "lm_head": "bf16",
        "lm_head_tensor": TOKEN_TABLE,
    }

    def header(ex, name):
        return SimpleNamespace(get_shape=lambda: shapes[name], get_dtype=lambda: "BF16")

    monkeypatch.setattr(Export, "part", header)
    for filename, content in (
        ("config.json", fields),
        ("quant4.json", meta),
        ("preprocessor_config.json", FRONTEND),
        ("generation_config.json", GENERATION),
        (
            "model.safetensors.index.json",
            {"weight_map": dict.fromkeys(shapes, "model.safetensors")},
        ),
    ):
        (root / filename).write_text(json.dumps(content))
    return meta


@pytest.mark.parametrize("depth,count", [(32, 512), (4, 232)])
def test_names_and_formats(tmp_path, monkeypatch, depth, count):
    fixture(tmp_path, depth, monkeypatch)
    ex = Export(tmp_path)
    assert (
        ex.prefix == "model.decoder." and ex.tied and ex.head_name == ex.embed_name == TOKEN_TABLE
    )
    actual = {name: fmt for _, _, fmt, name in ex.matrices()}
    assert len(list(ex.matrices())) == len(actual) == count
    assert len(ex.weight_map) == 11 + 15 * 32 + 24 * depth
    assert len(list(ex.matrices({0}))) == 16
    assert actual["model.encoder.layers.0.fc1.weight"] == "bfp4"
    assert actual["model.decoder.layers.0.fc1.weight"] == "bfp8"
    assert "proj_out.weight" not in ex.weight_map
    assert ex.speech_config.select("decoder", [depth - 1]) == (depth - 1,)
    with pytest.raises(ValueError, match="decoder layer"):
        ex.speech_config.select("decoder", [depth])


@pytest.mark.parametrize(
    "bad", ["absent", "duplicate", "format", "online", "head", "weight", "frontend"]
)
def test_refusals(tmp_path, monkeypatch, bad):
    man = fixture(tmp_path, 4, monkeypatch)
    name = "model.encoder.layers.0.fc2.weight"
    if bad == "absent":
        del man["extra"][name]
    elif bad == "format":
        man["extra"][name]["format"] = "bfp8"
    elif bad == "online":
        man["extra"][name]["online"] = True
    elif bad == "duplicate":
        name = "model.decoder.layers.0.encoder_attn.q_proj.weight"
        man["extra"][name] = man["layers"]["0"]["encoder_attn.q_proj"]
    elif bad == "head":
        name = "lm_head_tensor"
        man[name] = "proj_out.weight"
    elif bad == "weight":
        path = tmp_path / "model.safetensors.index.json"
        index = json.loads(path.read_text())
        name = "model.encoder.layers.0.self_attn.q_proj.bias"
        del index["weight_map"][name]
        path.write_text(json.dumps(index))
    else:
        (tmp_path / "preprocessor_config.json").write_text(
            json.dumps({**FRONTEND, "hop_length": 80})
        )
        with pytest.raises(NotImplementedError, match="hop_length"):
            Export(tmp_path)
        return
    (tmp_path / "quant4.json").write_text(json.dumps(man))
    with pytest.raises(ExportError, match=name):
        Export(tmp_path)


@pytest.mark.parametrize(
    "changed",
    [
        {"tie_word_embeddings": False},
        {"activation_function": "relu"},
        {"scale_embedding": True},
        {"decoder_attention_heads": 16},
    ],
)
def test_architecture(changed):
    with pytest.raises(NotImplementedError, match=next(iter(changed))):
        Config.read({**FIELDS, **changed})


def test_prompt_and_masks():
    with pytest.raises(ExportError, match="lang_to_id"):
        Generation({**GENERATION, "lang_to_id": {"<|en|>": 51866}})
    g = Generation(GENERATION)
    assert g.prompt(g.language("en")) == [50258, 50259, 50360, 50364]
    assert g.allowed("language").nonzero().flatten().tolist() == [50259, 50264]
    for mode in ("begin", "later"):
        mask = g.allowed(mode)
        assert not mask[[1, 28]].any() and not mask[51866:].any()
        assert bool(mask[220]) == bool(mask[50257]) == (mode == "later")
        assert mask[51865]
    for field, value in (
        ("num_beams", 2),
        ("do_sample", True),
        ("return_timestamps", True),
        ("task", "translate"),
        ("condition_on_prev_tokens", True),
    ):
        with pytest.raises(NotImplementedError, match=field):
            Generation({**GENERATION, field: value})


@pytest.mark.parametrize(
    "args",
    [
        ["--task", "translate"],
        ["--spec"],
        ["--timestamps"],
        ["--condition-on-prev-tokens"],
        ["--do-sample"],
        ["--num-beams", "2"],
    ],
)
def test_unsupported_cli(args):
    with pytest.raises(NotImplementedError, match="greedy"):
        cli.main(["transcribe", "model", "file.wav", *args])


def wav(path, code, bits, channels, rate, payload):
    align = channels * (bits // 8)
    fmt = struct.pack("<HHIIHH", code, channels, rate, rate * align, align, bits)
    body = (
        b"WAVEfmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(payload))
        + payload
    )
    if len(payload) % 2:
        body += b"\0"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


@pytest.mark.parametrize("frames,count", [(0, 0), (audio.WINDOW, 1), (audio.WINDOW + 1, 2)])
def test_windows(tmp_path, frames, count):
    samples = np.zeros((frames, 2), dtype="<i2")
    if frames:
        samples[-1] = [-32768, 16384]
    path = wav(tmp_path / "stereo.wav", 1, 16, 2, 16000, samples.tobytes())
    chunks = list(audio.windows(path))
    assert len(chunks) == count
    if chunks:
        assert chunks[-1].shape == (audio.WINDOW, 2)
        assert chunks[-1][(frames - 1) % audio.WINDOW].tolist() == [-1, 0.5]
        assert not chunks[-1][(frames - 1) % audio.WINDOW + 1 :].any()


@pytest.mark.parametrize(
    "bits,code,payload,values",
    [
        (8, 1, bytes([0, 128, 255]), [-1, 0, 127 / 128]),
        (24, 1, bytes.fromhex("000080ffff7f"), [-1, 1 - 2**-23]),
        (32, 1, struct.pack("<ii", -(2**31), 2**30), [-1, 0.5]),
        (32, 3, struct.pack("<ff", 1.25, -0.25), [1.25, -0.25]),
        (64, 3, struct.pack("<dd", -0.125, 0.75), [-0.125, 0.75]),
    ],
)
def test_wav_formats(tmp_path, bits, code, payload, values):
    data, rate = audio.read_wav(wav(tmp_path / "wave.wav", code, bits, 1, 44100, payload))
    assert rate == 44100 and data.dtype == np.float32 and data[:, 0].tolist() == values


@pytest.mark.parametrize("rate,at,peak", [(48000, 60, 20), (8000, 20, 40), (44100, 441, 160)])
def test_resample_delay_and_channels(rate, at, peak):
    x = np.zeros((at * 2 + 1, 2), dtype=np.float32)
    x[at] = [1, -0.5]
    y = audio.resample(x, rate)
    assert len(y) == (len(x) * audio.RATE + rate - 1) // rate
    assert y[:, 0].argmax() == peak and np.array_equal(y[:, 1], -0.5 * y[:, 0])
    assert y[peak, 0] == pytest.approx(min(1, audio.RATE / rate), abs=0.002)


@pytest.fixture
def host_ops(monkeypatch):
    """Execute the front end's array operations in torch for comparison with an independent FFT."""
    backend = SimpleNamespace(
        int32=torch.int32,
        uint32=torch.int64,
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="row",
        reshape=torch.reshape,
        to_layout=lambda x, layout: x,
        pad=lambda x, padding, value: F.pad(
            x, [n for pair in reversed(padding) for n in pair], value=value
        ),
        neg=torch.neg,
        abs=torch.abs,
        cos=torch.cos,
        sin=torch.sin,
        where=torch.where,
        le=torch.le,
        exp=torch.exp,
        reciprocal=torch.reciprocal,
        remainder=torch.remainder,
        minimum=torch.minimum,
        add=torch.add,
        mean=torch.mean,
        maximum=lambda a, b: torch.maximum(a, torch.as_tensor(b)),
        subtract=lambda a, b: a - b,
        max=torch.amax,
        log10=torch.log10,
        concat=torch.cat,
        gather=torch.gather,
        typecast=lambda x, d: x.to(d),
        from_torch=lambda x, **kw: x.to(kw["dtype"]),
        moreh_arange=lambda a, b, step, dev, dtype: torch.arange(a, b, step, dtype=dtype),
        zeros=lambda shape, **kw: torch.zeros(shape, dtype=kw["dtype"]),
        repeat=lambda x, shape: x.repeat(shape),
        gelu=lambda x, variant: F.gelu(x),
        GeluVariant=SimpleNamespace(Accurate="erf"),
    )
    monkeypatch.setitem(sys.modules, "ttnn", backend)
    monkeypatch.setattr(audio, "fp32_product", torch.matmul)
    return backend


@pytest.mark.parametrize("mel_bins", [80, 128])
@pytest.mark.parametrize("signal", ["silence", "edges", "tone"])
def test_features_match_fft(host_ops, mel_bins, signal):
    tf = pytest.importorskip("transformers")

    def gather_frames(source, dim, indices):
        assert indices.shape[1] <= 1920  # TT-NN 0.81.1's whole-row gather limit
        frames_per_row = indices.shape[1] // 400
        assert source.shape[1] <= (frames_per_row + 3) * 160
        return torch.gather(source, dim, indices)

    host_ops.gather = gather_frames
    x = np.zeros((audio.WINDOW, 2), dtype=np.float32)
    if signal == "edges":
        x[1, 0], x[-2, 1] = 1, -0.7
        x[4 * 160 - 1, 1], x[384 * 160 + 1, 0] = -0.6, 0.8
    if signal == "tone":
        x[:, 1] = np.sin(2 * np.pi * 437 * np.arange(audio.WINDOW) / audio.RATE)
    expected = (
        tf.WhisperFeatureExtractor(feature_size=mel_bins)(
            x.mean(1), sampling_rate=16000, return_tensors="pt"
        )
        .input_features[0]
        .T
    )
    got = audio.Features(None, 384, mel_bins=mel_bins)(x)
    assert got.shape == expected.shape == (3000, mel_bins)
    if signal == "silence":
        torch.testing.assert_close(got, torch.full_like(got, -1.5))
    else:
        assert pcc(got, expected) > 0.9999
        boundary = [0, 1, 3, 4, 383, 384, 2998, 2999]
        torch.testing.assert_close(got[boundary], expected[boundary], atol=0.002, rtol=0.001)


@pytest.mark.parametrize(
    "dim,heads,enc,dec,mel,vocab",
    [
        (384, 6, 4, 4, 80, 51865),
        (512, 8, 6, 6, 80, 51865),
        (768, 12, 12, 12, 80, 51865),
        (1024, 16, 24, 24, 80, 51865),
    ],
)
def test_small_whisper_configs(tmp_path, monkeypatch, dim, heads, enc, dec, mel, vocab):
    fields = {
        **FIELDS,
        "d_model": dim,
        "encoder_attention_heads": heads,
        "decoder_attention_heads": heads,
        "encoder_ffn_dim": 4 * dim,
        "decoder_ffn_dim": 4 * dim,
        "encoder_layers": enc,
        "decoder_layers": dec,
        "num_mel_bins": mel,
        "vocab_size": vocab,
    }
    fields.pop("tie_word_embeddings")
    fields.pop("apply_spec_augment")
    cfg = Config.read(fields)
    assert cfg.dim == dim and cfg.heads == heads and cfg.mel_bins == mel and cfg.vocab == vocab
    shapes = {n: s for n, s, _ in parameters(cfg)}
    assert shapes["model.encoder.conv1.weight"] == (dim, mel, 3)
    assert shapes[TOKEN_TABLE] == (vocab, dim)


@pytest.mark.parametrize("stride", [1, 2])
def test_conv_layout_and_bias(host_ops, monkeypatch, stride):
    source = torch.arange(14, dtype=torch.float32).reshape(7, 2) * 0.01
    stored = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3) * 0.125
    bias = torch.tensor([-1.5, -0.5, 0.5, 1.5])
    expected = F.gelu(F.conv1d(source.T[None], stored, bias, stride=stride, padding=1)).squeeze(0).T
    monkeypatch.setattr(ops, "linear", torch.matmul)
    source = source.to(torch.bfloat16)
    frontend = audio.AudioEncoderInput.__new__(audio.AudioEncoderInput)
    frontend.device, frontend.chunk = None, 3
    weight = stored.flatten(1).bfloat16()
    got = frontend._convolve(source, weight.T, bias.bfloat16().reshape(1, 1, 1, -1), stride)
    assert on_grid(weight, "bf16")
    torch.testing.assert_close(got.float(), expected, atol=0.015, rtol=0.01)


def test_qkv_pack_and_bias(host_ops, monkeypatch):
    monkeypatch.setattr(whisper, "_tile", lambda dev, w: w)
    monkeypatch.setattr(ops, "rows", lambda x, n: x)
    monkeypatch.setattr(ops, "matrix", lambda dev, w, fmt: w.T.contiguous())
    monkeypatch.setattr(ops, "linear", torch.matmul)
    data = {}
    for i, name in enumerate(("q", "k", "v")):
        w = bfp(torch.randn(32, 32), 7).T.contiguous()
        data[name + ".weight"] = w
        if name != "k":
            data[name + ".bias"] = torch.arange(32) + 100 * i
    export = SimpleNamespace(
        get=data.__getitem__,
        weight_map=data,
        speech_formats=dict.fromkeys((n for n in data if n.endswith(".weight")), "bfp8"),
    )
    proj = whisper.Projection(SimpleNamespace(export=export, device=None), "", ["q", "k", "v"])
    assert on_grid(proj.weight.T, "bfp8")
    x = torch.ones(1, 1, 3, 32)
    want = torch.cat([x @ data[n + ".weight"].T + data.get(n + ".bias", 0) for n in "qkv"], dim=-1)
    torch.testing.assert_close(proj(x), want)


def test_two_windows_reuse_cross_kv_only_within_a_window(host_ops, monkeypatch):
    monkeypatch.setattr(whisper, "_pad_rows", lambda x: x)
    monkeypatch.setattr(whisper, "_normalize", lambda x, affine: x + 1)
    monkeypatch.setattr(whisper, "PagedKV", lambda *args: [])
    host_ops.split = torch.split

    def model():
        m = whisper.Whisper.__new__(whisper.Whisper)
        m.cfg = SimpleNamespace(dim=2, heads=1, head_dim=2, target=448)
        m.device, m.encoder_norm, m.positions = None, (), torch.tensor(2)
        m.generation = Generation(GENERATION)
        m.audio = lambda x: x
        m.encoder = {0: lambda x: x * 3}
        m.decoder = {}
        for i in range(2):
            b = whisper.Block.__new__(whisper.Block)
            b.model = m
            b.calls = []

            def project(x, history=b.calls):
                history.append(x.clone())
                return torch.cat((x, x + 10), dim=3)

            b.cross_kv, b._heads = project, lambda x: x
            m.decoder[i] = b

        def hidden(ids, start=0):
            state = 0
            for block in m.decoder.values():
                block.pages.append((tuple(ids), start))
                state += int(block.memory[0].sum()) + len(block.pages)
            return state

        def pick(state, row, mode):
            if mode == "language":
                return 50259
            return state if mode == "begin" else m.generation.eos

        m.hidden = hidden
        m.pick = pick
        return m

    m = model()
    a, b = torch.ones(1, 1, 1, 2), torch.zeros(1, 1, 1, 2)
    assert m.free_tokens(a) == [44, 50257]
    assert m.free_tokens(b) == model().free_tokens(b) == [32, 50257]
    for layer in m.decoder.values():
        assert len(layer.calls) == 2
        assert torch.equal(layer.memory[0], (b + 2) * 3 + 1)
        assert layer.pages == [((50258,), 0), ((50258, 50259, 50360, 50364), 0), ((32,), 4)]


@pytest.mark.device
@pytest.mark.export
def test_device_features(device, export_dir):
    """On the pinned held-out clip, compare all device log-mel cells with HF before conv1."""
    import ttnn
    from transformers import WhisperFeatureExtractor

    path = os.environ.get("TENSIX_WHISPER_CLIP")
    if not path or Export(export_dir).model_type != "whisper":
        pytest.skip("set TENSIX_WHISPER_CLIP and TENSIX_RUNNER_EXPORT for Whisper")
    assert (
        hashlib.sha256(Path(path).read_bytes()).hexdigest()
        == "fa6bd05511fb87f55287f7a0581681f2def3c11fffdf2f75bb4f4abac0824519"
    )
    clip = next(audio.windows(path))
    features = audio.Features(device, 256)
    reference = WhisperFeatureExtractor.from_pretrained(export_dir, local_files_only=True)
    want = reference(clip[:, 0], sampling_rate=audio.RATE, return_tensors="pt").input_features[0].T
    assert pcc(ttnn.to_torch(features(clip)), want) >= 0.999
    assert (ttnn.to_torch(features(np.zeros_like(clip))) + 1.5).abs().max() <= 0.01


def test_head_masks_before_argmax(host_ops, monkeypatch):
    """Negative real scores compete with zero physical padding and ties across allowed IDs."""
    monkeypatch.setattr(audio, "fp32_product", lambda x, w, linear: x @ w)
    host_ops.slice = lambda x, start, end: x[
        tuple(slice(a, b) for a, b in zip(start, end, strict=True))
    ]
    host_ops.pad = lambda x, pad, value: F.pad(x, (0, pad[-1][1]), value=value)
    host_ops.to_torch = lambda x: x
    host_ops.to_layout = lambda x, layout: x
    host_ops.ROW_MAJOR_LAYOUT = "row"
    host_ops.argmax = torch.argmax
    g = Generation(
        {
            **GENERATION,
            "decoder_start_token_id": 9,
            "eos_token_id": 10,
            "task_to_id": {"transcribe": 11},
            "no_timestamps_token_id": 12,
            "lang_to_id": {"<|en|>": 6, "<|ko|>": 8},
            "suppress_tokens": [0, 1],
            "begin_suppress_tokens": [2],
        },
        vocab=33,
    )
    m = whisper.Whisper.__new__(whisper.Whisper)
    m.cfg = SimpleNamespace(dim=32, vocab=33)
    m.eligible = {
        mode: g.allowed(mode).reshape(1, 1, 1, -1) for mode in ("language", "begin", "later")
    }
    m.head = -torch.ones(32, 33)
    hidden = torch.zeros(1, 1, 2, 32)
    hidden[:, :, 1, :] = 1
    assert m.pick(hidden, 1, "language") == 6
    assert m.pick(hidden, 1, "begin") == 3
    assert m.pick(hidden, 1, "later") == 2


def test_transcribe_entry_point(tmp_path, monkeypatch, capsys):
    from tensix_runner import device, generate, models

    monkeypatch.delenv("TT_METAL_SIMULATOR", raising=False)
    monkeypatch.delenv("TT_METAL_SLOW_DISPATCH_MODE", raising=False)
    fixture(tmp_path, 4, monkeypatch)
    backend = SimpleNamespace(close_device=lambda dev: closed.append(dev))
    monkeypatch.setitem(sys.modules, "ttnn", backend)
    seen, closed, opened, load_kw = [], [], [], []

    def free(window, language):
        seen.append((window.shape, language))
        return [23, 50400, 50257] if len(seen) == 1 else [24, 50257]

    tok = SimpleNamespace(decode=lambda ids, skip_special_tokens: " ".join(map(str, ids)))
    monkeypatch.setattr(generate, "tokenizer", lambda ex: tok)
    monkeypatch.setattr(
        device,
        "open_device",
        lambda index, **kw: opened.append((index, kw)) or "chip",
    )
    monkeypatch.setattr(
        models,
        "load",
        lambda ex, dev, **kw: load_kw.append(kw) or SimpleNamespace(free_tokens=free),
    )
    path = wav(tmp_path / "clip.wav", 1, 8, 1, 16000, b"")
    argv = ["transcribe", str(tmp_path), str(path), "--language", "en"]
    assert cli.main(argv) == 0 and not closed and not capsys.readouterr().out
    wav(path, 1, 8, 1, 16000, bytes(audio.WINDOW + 1))
    assert cli.main(argv) == 0
    assert seen == [((audio.WINDOW, 1), "en")] * 2 and closed == ["chip"]
    assert opened == [(0, {"trace_region_size": 64 << 20})]
    assert load_kw == [{"trace": True}]
    assert capsys.readouterr().out == "23\n24\n"


@pytest.mark.parametrize("command", [["run", "hello"], ["chat"], ["bench"]])
def test_text_commands_refuse_speech(tmp_path, monkeypatch, command):
    from tensix_runner import device

    fixture(tmp_path, 4, monkeypatch)
    monkeypatch.setattr(device, "open_device", lambda *args, **kw: pytest.fail("opened a device"))
    with pytest.raises(NotImplementedError, match="transcribe"):
        cli.main([command[0], str(tmp_path), *command[1:]])


def test_source_mask_keeps_all_logical_audio_rows(monkeypatch):
    m = whisper.Whisper.__new__(whisper.Whisper)
    m.cfg, m.masks, m.device = Config(4), {}, None
    monkeypatch.setattr(whisper, "_tile", lambda device, x: x)
    for n in (32, 1504):
        mask = m.source_mask(n)
        assert mask.shape == (1, 1, n, 1504)
        assert (mask[:, :, :, :1500] == 0).all() and mask[:, :, :, 1500:].isneginf().all()
        assert m.source_mask(n) is mask
