# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare Granite Speech's front end, Conformer blocks, CTC branch, Q-Former layers, projector and
decoder layers with transformers in float32 on the same export, and its greedy transcript.

The reference runs in the oracle's Python (granite_speech_reference.py); each device part gets the
reference's own inputs."""

import math
import os
import subprocess
import sys
import time

import torch
from safetensors.torch import load

from .pcc import pcc, to_device


def oracle(ex, wav, llm_layers, decode, greedy, prompt):
    from .granite_speech_reference import fingerprint_one

    python = os.environ.get("TENSIX_SPEECH_ORACLE_PYTHON", sys.executable)
    raw = subprocess.check_output(
        [
            python,
            "-m",
            "tensix_runner.granite_speech_reference",
            str(ex.root),
            str(wav),
            "--llm-layers",
            ",".join(map(str, llm_layers)),
            "--decode",
            str(decode),
            "--greedy",
            str(greedy),
            "--prompt",
            prompt,
        ],
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    )
    record = load(raw)
    if not torch.equal(record["export_sha256"], fingerprint_one(ex)):
        raise ValueError("oracle trace comes from a different export")
    return record


def _values(out, rows, width):
    import ttnn

    return ttnn.to_torch(out).float().reshape(-1, out.shape[-1])[:rows, :width]


def check(ex, args):
    """--stack encoder (features, blocks, CTC branch), projector or decoder; --greedy N ids."""
    import ttnn

    from .device import open_device
    from .generate import tokenizer
    from .models.granite_speech import (
        PROMPT,
        GraniteSpeech,
        SpeechConfig,
        padded,
        prompt_ids,
        transcribe_window,
    )

    stack = args.stack or "encoder"
    layers = sorted({int(n) for n in args.layers.split(",") if n}) if args.layers else []
    if args.spec or args.verify or args.mtp or args.window or args.drift or args.language:
        raise NotImplementedError("Granite Speech pcc supports --stack, --layers and --greedy")
    if args.prefill not in (None, 4) or not 0 <= args.decode or not math.isfinite(args.bar):
        raise ValueError("Granite Speech pcc takes the whole prompt, --decode >= 0, a finite --bar")
    if not layers and not args.greedy and stack != "projector":
        raise ValueError("Granite Speech pcc requires --layers, --stack projector or --greedy")
    prompt = getattr(args, "prompt", None) or PROMPT
    llm = layers if stack == "decoder" else []
    record = oracle(ex, args.audio, llm, args.decode, args.greedy, prompt)
    tok = tokenizer(ex)
    want_ids = record["prompt_ids"].tolist()
    samples = record["samples"].numpy().reshape(-1, 1)
    count = GraniteSpeech.audio_count(len(samples), SpeechConfig.read(ex.config))
    got_ids, _ = prompt_ids(ex, tok, count, prompt)
    bad = int(got_ids != want_ids)
    print(f"prompt ids {'match' if not bad else 'differ'} ({len(want_ids)} tokens)", flush=True)
    if record["processor_ids"].tolist() != want_ids:
        print(
            "note: the transformers processor's GPT-2 pre-tokenizer splits the prompt differently"
        )
    if args.greedy:
        audio = True
    elif stack == "encoder":
        audio = {"encoder": layers, "features": True}
    elif stack == "projector":
        audio = {"projector": True}
    else:
        audio = False
    device = open_device(args.device_id)
    try:
        model = GraniteSpeech(
            ex,
            device,
            max_seq=padded(len(want_ids) + max(args.decode, args.greedy) + 1),
            layers=None if args.greedy else llm,
            head=bool(args.greedy),
            audio=audio,
        )

        def report(label, got, want):
            nonlocal bad
            score = pcc(got, want)
            diff = float((got - want).abs().max())
            print(f"{label}: pcc {score:.6f} max|diff| {diff:.4g}", flush=True)
            bad += int(not math.isfinite(score) or score < args.bar)

        if stack == "encoder" and not args.greedy:
            want = record["features"]
            report("features", _values(model.features(samples), *want.shape), want)
            for i in layers:
                x, want = record[f"enc.{i}.in"], record[f"enc.{i}.out"]
                out = model.encoder.blocks[i](to_device(device, x, logical=len(x)))
                report(f"encoder block {i}", _values(out, *want.shape), want)
            if model.encoder.ctc is not None:
                x, want = record["mid.in"], record["mid.out"]
                out = model.encoder.feedback(to_device(device, x, logical=len(x)))
                report("encoder ctc branch", _values(out, *want.shape), want)
        if stack == "projector" and not args.greedy:
            c, proj = model.speech, model.projector
            for i, layer in enumerate(proj.layers):
                memory, want = record[f"q.{i}.memory"], record[f"q.{i}.out"]
                windows = memory.shape[0]
                x = record[f"q.{i}.in"].expand(windows, -1, -1).reshape(-1, c.q_dim)
                frames = memory.reshape(-1, c.q_dim)
                keys = torch.zeros(padded(len(frames)), c.q_dim)
                keys[: len(frames)] = frames
                out = layer(
                    to_device(device, x, logical=len(x)),
                    to_device(device, keys),
                    proj.masks(windows),
                )
                want = want.reshape(-1, c.q_dim)
                report(f"q-former layer {i}", _values(out, *want.shape), want)
            x, want = record["proj.in"], record["proj.out"]
            out = proj(to_device(device, x, logical=len(x)))
            report("projector", _values(out, *want.shape), want)
        if stack == "decoder" and not args.greedy:
            for i in layers:
                x, want = record[f"lm.{i}.0.in"], record[f"lm.{i}.0.out"]
                out = model.check_prefill(i, to_device(device, x), want_ids)
                report(f"decoder layer {i} prefill {len(x)}", _values(out, *want.shape), want)
                for step in range(1, args.decode + 1):
                    key = f"lm.{i}.{step}"
                    if key + ".in" not in record:
                        break
                    x, want = record[key + ".in"], record[key + ".out"]
                    pos = len(want_ids) + step - 1
                    out = model.check_decode(i, to_device(device, x, logical=1), None, pos)
                    report(f"decoder layer {i} decode at {pos}", _values(out, *want.shape), want)
        if args.greedy:
            want = record["greedy"].tolist()
            began = time.monotonic()

            def step(label):
                print(f"{time.monotonic() - began:8.1f} s  {label}", flush=True)

            got, _ = transcribe_window(
                model, tok, samples, prompt=prompt, max_new=args.greedy, on_step=step
            )
            same = got == want
            print(f"greedy device {got}", flush=True)
            print(f"greedy reference {want}", flush=True)
            if not same:
                first = next(
                    (i for i, (a, b) in enumerate(zip(got, want)) if a != b),
                    min(len(got), len(want)),
                )
                print(f"greedy mismatch at {first}", flush=True)
                bad += 1
            else:
                print(f"greedy match ({len(want)} tokens): {tok.decode(want)!r}", flush=True)
    finally:
        ttnn.close_device(device)
    print(f"{bad} below the bar {args.bar}", flush=True)
    return int(bool(bad))
