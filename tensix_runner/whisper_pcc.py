# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare isolated Whisper blocks to their float32 HF residuals on the same exported weights."""

import math
from contextlib import ExitStack

import torch

from .models.whisper_config import Generation, settings
from .pcc import from_export, pcc, to_device
from .whisper_audio import RATE, windows


@torch.inference_mode()
def reference(export, waveform, language, stack, layers, decode, greedy=0):
    """Capture block inputs and residuals before each final norm, and normalized encoder memory."""
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

    model = from_export(
        WhisperForConditionalGeneration,
        export,
        export.root,
        dtype=torch.float32,
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    extractor = WhisperFeatureExtractor.from_pretrained(export.root, local_files_only=True)
    features = extractor(waveform.mean(1), sampling_rate=RATE, return_tensors="pt").input_features
    g = Generation(settings(export.root, "generation_config.json"), export.speech_config.vocab)
    blocks = getattr(model.model, stack).layers
    captured = {i: [] for i in layers}

    def hook(i):
        def save(module, args, result):
            value = result[0] if isinstance(result, tuple) else result
            captured[i].append((args[0][0].detach(), value[0].detach()))

        return save

    with ExitStack() as hooks:
        for i in layers:
            handle = blocks[i].register_forward_hook(hook(i))
            hooks.callback(handle.remove)
        memory = model.model.encoder(features).last_hidden_state
        if stack == "decoder" and layers:
            if language is None:
                start = model.model.decoder(
                    input_ids=torch.tensor([[g.start]]),
                    encoder_hidden_states=memory,
                    use_cache=False,
                )
                logits = model.proj_out(start.last_hidden_state)[0, -1].masked_fill(
                    ~g.allowed("language")[: g.vocab], -torch.inf
                )
                lang = int(logits.argmax())
                for rows in captured.values():
                    rows.clear()
            else:
                lang = g.language(language)
            ids = torch.tensor([g.prompt(lang)])
            cache = None
            for step in range(decode + 1):
                result = model.model.decoder(
                    input_ids=ids,
                    encoder_hidden_states=memory,
                    use_cache=True,
                    cache=cache,
                )
                cache = result.cache
                logits = model.proj_out(result.last_hidden_state[:, -1:])[0, 0]
                allowed = g.allowed("begin" if step == 0 else "later")[: g.vocab]
                ids = logits.masked_fill(~allowed, -torch.inf).argmax().reshape(1, 1)
    want = []
    if greedy:
        generated = model.generate(
            features,
            language=language,
            task="transcribe",
            return_timestamps=False,
            do_sample=False,
            num_beams=1,
            max_new_tokens=greedy,
            return_dict_in_generate=True,
            temperature=0.0,
            condition_on_prev_tokens=False,
        )
        sequence = generated.sequences[0].tolist()
        if len(sequence) < 4 or sequence[1] not in g.languages.values():
            raise ValueError(f"unexpected Whisper reference prompt {sequence[:4]}")
        expected_prompt = g.prompt(g.language(language) if language else sequence[1])
        if sequence[:4] != expected_prompt:
            raise ValueError(
                f"Whisper reference prompt {sequence[:4]} differs from {expected_prompt}"
            )
        want = sequence[4:]
        if not want or (len(want) != greedy and want[-1] != g.eos):
            raise ValueError(f"Whisper reference returned {len(want)} free IDs for {greedy} steps")
    return captured, memory[0], want


def check(export, args):
    """Check logical encoder frames or the decoder prefix and each teacher-forced step."""
    import ttnn

    from .device import open_device
    from .models import load

    if export.model_type != "whisper":
        raise NotImplementedError("--audio requires a Whisper export")
    if args.spec or args.verify or args.mtp or args.window or args.drift:
        raise NotImplementedError("Whisper pcc supports --layers and --greedy")
    if not args.audio:
        raise NotImplementedError("Whisper pcc requires --audio")
    stack = args.stack or "encoder"
    layers = sorted({int(n) for n in args.layers.split(",") if n}) if args.layers else []
    export.speech_config.select(stack, layers)
    if (
        args.prefill != 4
        or not 0 <= args.decode <= 444
        or not 0 <= args.greedy <= 444
        or not math.isfinite(args.bar)
    ):
        raise ValueError("Whisper pcc requires --prefill 4, counts in 0..444 and a finite --bar")
    if not layers and not args.greedy:
        raise ValueError("Whisper pcc requires --layers or --greedy")
    audio = iter(windows(args.audio))
    waveform = next(audio, None)
    if waveform is None or next(audio, None) is not None:
        raise ValueError("Whisper pcc --audio must contain exactly one nonempty window")
    captured, memory, want = reference(
        export, waveform, args.language, stack, layers, args.decode, args.greedy
    )
    device = open_device(args.device_id)
    bad = 0
    try:
        model = load(
            export,
            device,
            stack=None if args.greedy else stack,
            layers=None if args.greedy else layers,
        )
        encoder = to_device(device, memory) if stack == "decoder" and layers else None
        for i in layers:
            block = getattr(model, stack)[i]
            if encoder is not None:
                block.set_memory(encoder)
            for step, (source, target) in enumerate(captured[i]):
                x = to_device(device, source, logical=1 if step else None)
                out = block(x, model.position(3 + step) if step else None)
                values = ttnn.to_torch(out).reshape(-1, target.shape[-1])[: len(target)].float()
                score = pcc(values, target)
                where = f"decode at {3 + step}" if step else f"{stack} prefill {len(target)}"
                print(f"layer {i} {where}: pcc {score:.6f}", flush=True)
                bad += int(not math.isfinite(score) or score < args.bar)
        if args.greedy:
            got = model.free_tokens(waveform, args.language, args.greedy)
            if got != want:
                mismatch = next(
                    (i for i, (a, b) in enumerate(zip(got, want)) if a != b),
                    min(len(got), len(want)),
                )
                print(f"greedy mismatch at {mismatch}: device {got}, reference {want}")
                bad += 1
    finally:
        ttnn.close_device(device)
    print(f"{bad} below the bar {args.bar}", flush=True)
    return int(bool(bad))
