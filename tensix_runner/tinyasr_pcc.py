# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""End-to-end stage PCC for TinyASR with teacher forcing for the transducer."""

import math
from itertools import islice

import torch

from .models.tinyasr import Stream, audio, windows
from .pcc import pcc
from .tinyasr_reference import Reference


@torch.inference_mode()
def stages(ref, model, samples, chunks=9):
    """Score full streaming states from PCM through the first cache rollover."""
    import ttnn

    reference = Stream(ref)
    state = {}
    scores = {}
    for i, pcm in enumerate(islice(windows(samples), chunks)):
        expected = {}

        def record(name, x):
            if name not in expected:
                expected[name] = x

        def compare(name, x):
            value = ttnn.to_torch(x).float()
            target = expected[name]
            if value.shape != target.shape:
                raise ValueError(f"{name}: {value.shape} != {target.shape}")
            score = 1.0 if torch.equal(target, value) else pcc(target, value)
            if not math.isfinite(score):
                raise ValueError(f"non-finite PCC at chunk {i}, {name}")
            scores[name] = min(scores.get(name, 1.0), score)

        context = reference.context.copy()
        frame = reference.skip
        reference.step(pcm, record)
        encoded = model.encode(pcm, state, i, compare)
        pred = model.predict(context)
        compare("predictor", pred)
        model.join(encoded, frame, pred, compare)
    if not scores:
        raise ValueError("empty audio")
    return scores


def greedy(model, samples):
    stream = Stream(model)
    for pcm in windows(samples):
        stream.step(pcm)
    return stream.ids


def check(ex, args):
    import ttnn

    from .device import open_device
    from .models import load

    if not args.audio or not math.isfinite(args.bar):
        raise ValueError("TinyASR pcc requires --audio and a finite --bar")
    if args.language not in (None, ex.tinyasr_config.language):
        raise ValueError("wrong TinyASR language")
    if args.layers or args.stack or getattr(args, "chips", 1) != 1:
        raise NotImplementedError("TinyASR pcc compares all stacks on one chip")
    samples = audio(args.audio)
    ref = Reference(ex)
    device = open_device(args.device_id)
    try:
        model = load(ex, device)
        scores = stages(ref, model, samples)
        for name, value in scores.items():
            print(f"{name} {value:.7f}")
        bad = min(scores.values()) < args.bar
        if args.greedy:
            same = greedy(ref, samples) == greedy(model, samples)
            print(f"greedy ids equal: {same}")
            bad |= not same
        return int(bad)
    finally:
        ttnn.close_device(device)
