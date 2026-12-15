# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare Parakeet TDT's layer kinds and greedy ids with transformers on the same export.

Each layer kind takes transformers' input on the device, so a score measures that kind alone: the
features (from the audio), the subsampling (from the reference features), each selected Conformer
block (from the reference block input, valid rows), the encoder projection, and the predictor and
joint along transformers' own greedy path (teacher-forced tokens and frames)."""

import math

import torch

from .models.parakeet_tdt import HOP, RATE, Config, lengths
from .pcc import from_export, pcc

STACKS = ("frontend", "encoder", "decoder")


def _mono(path):
    from .whisper_audio import read_wav, resample

    samples, rate = read_wav(path)
    samples = resample(samples, rate)
    if len(samples) // HOP < 2:
        raise ValueError("Parakeet pcc --audio needs at least two 10 ms frames")
    return samples


@torch.inference_mode()
def reference(export, samples, layers):
    """transformers' features, subsampling output, block inputs and outputs, encoder output,
    projection, and greedy ids and durations."""
    from transformers import ParakeetFeatureExtractor, ParakeetForTDT

    cfg = Config.of(export)
    extractor = ParakeetFeatureExtractor(feature_size=cfg.mels, sampling_rate=RATE)
    inputs = extractor(samples.mean(1), sampling_rate=RATE, return_tensors="pt")
    model = from_export(
        ParakeetForTDT, export, export.root, dtype=torch.float32, local_files_only=True
    ).eval()
    captured = {"blocks": {i: None for i in layers}}
    hooks = [
        model.encoder.subsampling.register_forward_hook(
            lambda m, a, r: captured.__setitem__("subsampling", r[0].detach())
        )
    ]
    for i in layers:

        def save(module, args, result, i=i):
            out = result[0] if isinstance(result, tuple) else result
            captured["blocks"][i] = (args[0][0].detach(), out[0].detach())

        hooks.append(model.encoder.layers[i].register_forward_hook(save))
    try:
        enc = model.get_audio_features(
            input_features=inputs.input_features, attention_mask=inputs.attention_mask
        )
    finally:
        for h in hooks:
            h.remove()
    generated = model.generate(
        input_features=inputs.input_features,
        attention_mask=inputs.attention_mask,
        return_dict_in_generate=True,
    )
    captured.update(
        model=model,
        features=inputs.input_features[0],
        encoder=enc.last_hidden_state[0],
        projected=enc.pooler_output[0],
        ids=generated.sequences[0, 1:].tolist(),
        durations=generated.durations[0, 1:].tolist(),
    )
    return captured


@torch.inference_mode()
def teacher_forced(model, cfg, projected, ids, durations):
    """transformers' predictor outputs and joint logits at each step of its greedy path, with the
    predictor input token and encoder row of each step."""
    from transformers.models.parakeet.generation_parakeet import ParakeetRNNTDecoderCache

    cache = ParakeetRNNTDecoderCache(model.config)
    rows = projected.shape[0]
    frame, last, steps = 0, cfg.blank, []
    for token, duration in zip(ids, durations, strict=True):
        ran = not cache.is_initialized or last != cfg.blank
        out = model.decoder(torch.tensor([[last]]), cache=cache)[0, -1]
        row = min(frame, rows - 1)
        logits = model.joint(
            decoder_hidden_states=out.reshape(1, 1, 1, -1),
            encoder_hidden_states=projected[row].reshape(1, 1, 1, -1),
        ).flatten()
        steps.append({"input": last, "ran": ran, "row": row, "out": out.clone(), "logits": logits})
        frame += duration
        last = token
    return steps


def check(export, args):
    """Score each requested layer kind; with --greedy, compare the device's greedy ids."""
    import ttnn

    from .device import open_device
    from .models.parakeet_tdt import Parakeet, _device_tensor

    for flag in ("spec", "verify", "mtp", "window", "drift", "image"):
        if getattr(args, flag, None):
            raise NotImplementedError(f"Parakeet pcc does not support --{flag.replace('_', '-')}")
    if not args.audio:
        raise NotImplementedError("Parakeet pcc requires --audio")
    if args.language:
        raise NotImplementedError("Parakeet TDT detects the language; --language is unsupported")
    if not math.isfinite(args.bar):
        raise ValueError("--bar must be finite")
    cfg = Config.of(export)
    stack = args.stack
    layers = sorted({int(n) for n in args.layers.split(",") if n}) if args.layers else []
    if layers and stack not in (None, "encoder"):
        raise ValueError("--layers selects encoder blocks")
    for i in layers:
        if not 0 <= i < cfg.layers:
            raise ValueError(f"encoder layer {i} is not in 0..{cfg.layers - 1}")
    if stack == "encoder" and not layers:
        raise ValueError("--stack encoder requires --layers")
    if not (layers or stack or args.greedy):
        raise ValueError("Parakeet pcc requires --layers, --stack or --greedy")
    samples = _mono(args.audio)
    ref = reference(export, samples, layers)
    frames, valid, rows, valid_rows = lengths(len(samples), cfg)
    bad = 0

    def report(label, got, want):
        nonlocal bad
        score = pcc(got.float(), want.float())
        err = float((got.float() - want.float()).abs().max())
        print(f"{label}: pcc {score:.6f} max_abs {err:.6g}", flush=True)
        bad += int(not math.isfinite(score) or score < args.bar)

    def rows_of(t, n=None):
        x = ttnn.to_torch(t).float()
        x = x.reshape(-1, x.shape[-1])
        return x if n is None else x[:n]

    device = open_device(args.device_id)
    try:
        if args.greedy:
            model = Parakeet(export, device)
        else:
            parts = {"frontend": stack == "frontend", "decoder": stack == "decoder"}
            model = Parakeet(export, device, layers=layers, **parts)
        if stack == "frontend":
            report(f"features {frames} frames", rows_of(model.features(samples)), ref["features"])
            x = _device_tensor(device, ref["features"])
            out = model.subsampling(x, valid)
            report(f"subsampling {rows} rows", rows_of(out), ref["subsampling"])
        ctx = model.context(rows, valid_rows) if layers else None
        for i in layers:
            source, target = ref["blocks"][i]
            out = model.blocks[i](_device_tensor(device, source), ctx)
            report(
                f"encoder layer {i} ({valid_rows} of {rows} rows)",
                rows_of(out, valid_rows),
                target[:valid_rows],
            )
        if stack == "decoder":
            enc = _device_tensor(device, ref["encoder"])
            projected = ttnn.linear(
                enc,
                model.projector,
                bias=model.projector_bias,
                compute_kernel_config=model.mm,
                dtype=ttnn.float32,
            )
            report(
                "encoder projection", rows_of(projected, valid_rows), ref["projected"][:valid_rows]
            )
            steps = teacher_forced(
                ref["model"], cfg, ref["projected"], ref["ids"], ref["durations"]
            )
            table = _device_tensor(device, ref["projected"])
            state, out = model.initial_state()
            outs, want_outs, logits, want_logits, picks = [], [], [], [], 0
            for step in steps:
                if step["ran"]:
                    state, out = model.predict(step["input"], state)
                    outs.append(rows_of(out))
                    want_outs.append(step["out"].reshape(1, -1))
                got = model.logits(table, step["row"], out)
                logits.append(rows_of(got))
                want_logits.append(step["logits"].reshape(1, -1))
                token, index = model.pick(got)
                w = step["logits"]
                picks += int(
                    token == int(w[: cfg.vocab].argmax()) and index == int(w[cfg.vocab :].argmax())
                )
            report(f"predictor {len(outs)} steps", torch.cat(outs), torch.cat(want_outs))
            report(f"joint {len(steps)} steps", torch.cat(logits), torch.cat(want_logits))
            print(f"joint picks equal at {picks} of {len(steps)} steps", flush=True)
            bad += int(picks != len(steps))
        if args.greedy:
            got = model.transcribe_window(samples, limit=args.greedy)
            want = ref["ids"][: args.greedy]
            same = sum(a == b for a, b in zip(got, want))
            print(f"greedy device {got}", flush=True)
            print(f"greedy transformers {want}", flush=True)
            if got != want:
                mismatch = next(
                    (i for i, (a, b) in enumerate(zip(got, want)) if a != b),
                    min(len(got), len(want)),
                )
                print(
                    f"greedy mismatch at step {mismatch} ({same} of {len(want)} equal)", flush=True
                )
                bad += 1
            else:
                print(f"greedy ids equal: {len(want)} of {len(want)}", flush=True)
    finally:
        ttnn.close_device(device)
    print(f"{bad} below the bar {args.bar}", flush=True)
    return int(bool(bad))
