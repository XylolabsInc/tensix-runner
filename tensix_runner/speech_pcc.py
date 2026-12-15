# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare each selected speech layer on the offline oracle's rows, retaining its prefill KV."""

import math
import os
import subprocess
import sys

import torch
from safetensors.torch import load

from . import pcc
from .device import open_device
from .models.qwen3_tts import SpeechStack, data_tensor, padded, tile, validate_config
from .speech_reference import fingerprint


def oracle(ex, args, component, layers, prefill, decode):
    """Obtain a binary trace and verify its weight fingerprint before opening a device."""
    if os.environ.get("TENSIX_SPEECH_ORACLE_STDIN") == "1":
        record = load(sys.stdin.buffer.read())
    else:
        python = os.environ.get("TENSIX_SPEECH_ORACLE_PYTHON", sys.executable)
        raw = subprocess.check_output(
            [
                python,
                "-m",
                "tensix_runner.speech_reference",
                str(ex.root),
                component,
                ",".join(map(str, layers)),
                str(prefill),
                str(decode),
                *(["--ref-audio", args.ref_audio] if args.ref_audio else []),
                *(["--ref-text", args.ref_text] if args.ref_text else []),
                *(["--x-vector-only"] if args.x_vector_only else []),
            ],
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
        record = load(raw)
    if not torch.equal(record["export_sha256"], fingerprint(ex)) or record["lengths"].tolist() != [
        prefill,
        decode,
    ]:
        raise ValueError("oracle trace comes from a different export or sequence length")
    return record


def compare_waveform(samples, reference, label, bar):
    """Compare aligned mono samples at their original scale, including the final PCM encoding."""
    if samples.shape != reference.shape:
        print(f"{label}: device {samples.numel()} samples, oracle {reference.numel()}", flush=True)
        return False
    if not samples.numel():
        print(f"{label}: both waveforms are empty", flush=True)
        return True
    if not torch.isfinite(samples).all() or not torch.isfinite(reference).all():
        print(f"{label}: nonfinite waveform", flush=True)
        return False
    if samples.abs().max() > 1 or reference.abs().max() > 1:
        print(f"{label}: samples exceed the unit amplitude range", flush=True)
        return False
    score = pcc.pcc(samples, reference)
    error = (samples - reference).abs().max().item()
    print(
        f"{label}: {len(samples)} samples, pcc {score:.6f}, max abs error {error:.6g}",
        flush=True,
    )
    return math.isfinite(score) and score >= bar


def greedy(ex, args):
    """Compare the device's own greedy frames and their decoded WAV against the offline oracle."""
    import ttnn

    from .generate import tokenizer
    from .models.qwen3_tts import (
        Generator,
        Sampler,
        generation_config,
        memory_budget,
        prompt_length,
        turns,
    )
    from .models.speech_audio import (
        ReferenceEncoder,
        SpeakerEncoder,
        Vocoder,
        pcm_bytes,
        read_wav,
        samples_on_device,
        write_wav,
    )

    wanted = oracle(ex, args, "greedy", [], 0, args.greedy)
    expected = wanted["frames"]
    t = turns(
        ex.config,
        tokenizer(ex),
        "The blue door is open.",
        language="English",
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        x_vector_only=args.x_vector_only,
    )
    raw = read_wav(args.ref_audio) if args.ref_audio else None
    nref = (len(raw) + 1919) // 1920 if t.reference else 0
    cap = args.greedy + 1
    context = tile(prompt_length(t, nref, speaker_vector=raw is not None) + cap - 1)
    if context > ex.text_config["max_position_embeddings"]:
        raise ValueError("greedy PCC exceeds the talker position limit")
    dev = open_device(args.device_id)
    bad = False
    try:
        memory_budget(ex, dev, context, 0 if raw is None else len(raw), cap - 1)
        speaker = ref = None
        if raw is not None:
            samples = samples_on_device(dev, raw)
            speaker = SpeakerEncoder(ex, dev)(samples)
            score = pcc.pcc(ttnn.to_torch(speaker).float().flatten(), wanted["speaker"])
            print(f"speaker pcc {score:.6f}", flush=True)
            bad = not math.isfinite(score) or score < args.bar
            if nref:
                ref = ReferenceEncoder(ex.codec, dev)(samples)
                bad |= not torch.equal(
                    ttnn.to_torch(ref).reshape(-1, 16).long(), wanted["reference_codes"]
                )
        model = Generator(
            ex,
            dev,
            context,
            Sampler(dev, generation_config(ex, {}), greedy=True),
            check_heads=bool(args.kernels),
        )
        try:
            result = model.generate(t, cap, speaker, ref)
            actual = (
                ttnn.to_torch(result).long().reshape(-1, 16)
                if result is not None
                else torch.empty(0, 16, dtype=torch.long)
            )
        finally:
            model.close()
            del model
        common = min(len(actual), len(expected))
        unequal = torch.nonzero(actual[:common] != expected[:common])
        if len(unequal):
            i, j = unequal[0].tolist()
            got, want = actual[i, j].item(), expected[i, j].item()
            logits = wanted[f"scores.{j}"][i]
            gap = (logits[want] - logits[got]).item()
            print(
                f"frame {i} group {j}: device {got}, oracle {want}, oracle logit gap {gap:.6g}",
                flush=True,
            )
            bad = True
        if len(actual) != len(expected):
            print(
                f"frame {common} group 0: device length {len(actual)}, oracle length {len(expected)}"
            )
            bad = True
        if not len(unequal) and len(actual) == len(expected):
            print(f"{len(expected)} complete frames, {expected.numel()} IDs exact", flush=True)

        waves, pcm = [], bytearray()
        if result is not None:
            joined = ttnn.concat([ref, result], dim=2) if ref is not None else result
            decoder = Vocoder(ex, dev)
            for wave in decoder.waveforms(joined, drop=nref):
                waves.append(ttnn.to_torch(wave).float().flatten())
                pcm.extend(pcm_bytes(wave))
        if path := getattr(args, "out", None):
            write_wav(path, pcm)
            print(f"{path}: {len(pcm) // 2} samples, mono 24000 Hz PCM16", flush=True)
        samples = torch.cat(waves) if waves else torch.empty(0)
        final = torch.frombuffer(pcm, dtype=torch.int16).float() / 32768 if pcm else torch.empty(0)
        if len(wanted["wave"]) != expected.shape[0] * ex.codec.config["decode_upsample_rate"]:
            raise ValueError("incorrect oracle waveform length for the completed frames")
        reference = wanted["wave"]
        reference_pcm = (reference * 32768).round().clamp(-32768, 32767) / 32768
        bad |= not compare_waveform(samples, reference, "device waveform", args.bar)
        bad |= not compare_waveform(final, reference_pcm, "device PCM16 WAV", args.bar)
    finally:
        ttnn.close_device(dev)
    return int(bad)


def waveform_checks(ex, dev, record, compare):
    """Check all decoder stages, aligned samples, the attention window and the overlap seam."""
    import io
    import wave

    import ttnn

    from .models.speech_audio import Vocoder, pcm_bytes

    decoder = Vocoder(ex, dev)
    try:
        ids = data_tensor(dev, record["codes"].reshape(1, 1, 8, 16).int(), dtype=ttnn.uint32)

        def stage(name, value):
            compare("codec", name, value, record[name])

        wav = decoder.chunk(ids, observe=stage)
        if tuple(wav.shape) != (1, 1, 15360, 1):
            raise ValueError(f"codec waveform shape {wav.shape}")
        samples = ttnn.to_torch(wav).float()
        if not torch.isfinite(samples).all() or samples.abs().max() > 1:
            raise ValueError("invalid codec waveform amplitude")
        compare("codec", "waveform", wav, record["wave"].reshape(-1, 1))
        from .models.speech_audio import write_wav

        buf = io.BytesIO()
        write_wav(buf, pcm_bytes(wav))
        buf.seek(0)
        with wave.open(buf, "rb") as reader:
            if reader.getparams()[:4] != (1, 2, 24000, 15360):
                raise ValueError("incorrect codec WAV header")
        for n in (73, 300, 301):
            codes = (37 * torch.arange(n)[:, None] + 101 * torch.arange(16)[None, :] + 7) % 2048
            result = decoder.decode(
                data_tensor(dev, codes.reshape(1, 1, n, 16).int(), dtype=ttnn.uint32)
            )
            if result.shape[2] != n * 1920:
                raise ValueError("incorrect chunked waveform length")
            compare("codec", f"{n} frames", result, record[f"chunked.{n}"].reshape(-1, 1))
    finally:
        decoder.stack.layers.clear()


def check(ex, args):
    import ttnn

    component = args.component or "talker"
    validate_config(ex)
    if any((args.mtp, args.drift, args.window, args.verify, args.spec)):
        raise NotImplementedError("unsupported speech PCC mode")
    layers = sorted({int(i) for i in (args.layers or "").split(",") if i})
    if not layers:
        if args.greedy:
            return greedy(ex, args)
        raise ValueError("speech layer PCC requires --layers")
    codec = component == "codec-decoder"
    prefill, decode = (8, 0) if codec else (args.prefill, args.decode)
    if component == "code-predictor" and (prefill != 2 or decode > 14):
        raise ValueError("predictor PCC requires two prefix rows and at most 14 decode rows")
    record = oracle(ex, args, component, layers, prefill, decode)
    dev = open_device(args.device_id)
    bad = []

    def compare(layer, phase, got, want):
        got = ttnn.to_torch(got).float().reshape(-1, want.shape[-1])[: len(want)]
        score = pcc.pcc(got, want)
        error = (got - want).abs().max().item()
        print(f"layer {layer} {phase}: pcc {score:.6f}, max abs error {error:.6g}", flush=True)
        if not math.isfinite(score) or score < args.bar:
            bad.append((layer, phase))

    try:
        stack = SpeechStack(ex, dev, component, tile(prefill + decode), layers)

        def device_rows(value):
            return data_tensor(dev, value.reshape(1, 1, *value.shape), dtype=stack.activation_dtype)

        for i in layers:
            x, y = (record[f"{component}.{i}.{key}"] for key in ("in", "out"))
            cos, sin = stack.rope.valid(prefill)
            got = stack.layers[i].prefill(padded(device_rows(x[:prefill])), cos, sin)
            compare(i, f"prefill {prefill}", got, y[:prefill])
            for pos in range(prefill, prefill + decode):
                got = stack.check_decode(i, device_rows(x[pos : pos + 1]), None, pos)
                compare(i, f"decode at {pos}", got, y[pos : pos + 1])
        stack.layers.clear()
        if component == "code-predictor" and 0 in layers:
            from .models.qwen3_tts import Sampler, generation_config

            scores = torch.full((1, 1, 1, 2048), float("-inf"))
            scores[..., :50] = 0
            sampler = Sampler(
                dev, generation_config(ex, {"subtalker_top_k": 50, "subtalker_top_p": 1.0})
            )
            choice = sampler.pick(data_tensor(dev, scores, dtype=ttnn.float32), draw=0.99)
            rank = int(ttnn.to_torch(choice).item()) + 1
            print(f"predictor sampler rank {rank} of 50", flush=True)
            if rank != 50:
                bad.append("predictor sampler")
        if codec and {0, 4, 7}.issubset(layers):
            waveform_checks(ex, dev, record, compare)
    finally:
        ttnn.close_device(dev)
    if args.greedy and greedy(ex, args):
        bad.append("greedy")
    print(f"{len(bad)} below the bar {args.bar}", flush=True)
    return int(bool(bad))
