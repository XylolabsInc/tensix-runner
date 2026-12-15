# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""FLUNG-8B on the device against the export's own FlungModel (transformers, float32, CPU, same weights).

FLUNG denoises 128-token blocks instead of decoding token by token, so greedy decoding does not apply. The check
follows the export's sampler (generation_flung.py) on the CPU for the first reply block and records every step's
input: the noisy state x, its noise level t, the next level t_ref and the self-conditioning hint. The device then
runs the same steps on those recorded inputs (teacher-forced, after its own prompt prefill), and each step's
logits are compared: the argmax at every one of the 128 positions (a difference within one bfloat16 step of the
reference logits is a tie) and the PCC of the whole logits block. With --greedy 64 (all steps), the block the
device's own sampler commits is also compared with the reference sampler's block, and the check passes when that
block is equal and every step's logits PCC reaches --bar; with fewer steps it passes when every position is equal
or a tie and every PCC reaches --bar.
"""

import importlib
import time

import torch

BLOCK = 128


def bench_prompt(tok, n):
    text = " ".join(["The quick brown fox jumps over the lazy dog."] * max(8, n // 8 + 2))
    return tok.encode(text, add_special_tokens=False).ids[:n]


def reference_model(ex):
    """The export's FlungModel in float32 and its generation module (the export's own code)."""
    from transformers import AutoModel

    from .pcc import from_export

    m = from_export(AutoModel, ex, str(ex.root), dtype=torch.float32, trust_remote_code=True)
    m.eval()
    gen = importlib.import_module(type(m).__module__.rsplit(".", 1)[0] + ".generation_flung")
    return m, gen


def reference_steps(m, g, tokens, steps, n, seed, temperature, top_p):
    """The first reply block's first n steps of the export's sampler: [(x, t, t_ref, hint, logits)] and, when
    n == steps, the committed ids of sample_block itself."""
    prompt = torch.tensor(tokens, dtype=torch.long)
    pad = -prompt.numel() % BLOCK
    start = pad + prompt.numel()
    positions = torch.arange(start, start + BLOCK)[None]
    with torch.no_grad():
        caches = g.prefill(m, prompt, pad)
        gen = torch.Generator().manual_seed(seed)
        x = g.noise(torch.empty(1, BLOCK, m.embed_rep_dim), gen)
        hint = torch.zeros_like(x)
        ts = g.time_grid(steps, x.device)
        rec = []
        for i in range(n):
            t, t_next = ts[i], ts[i + 1]
            if float(t) > g.EPS_MIN:
                x, t = g.sde_backtrack(x, t, t_next, gen)
            sigma = torch.full(x.shape[:2], float(t), dtype=torch.float32)
            logits, _, r = m(
                x,
                sigma,
                self_cond=hint if m.self_conditioning else None,
                position_ids=positions,
                decode_caches=caches,
                t_ref=torch.full_like(sigma, float(t_next)),
                return_flow=True,
            )
            rec.append((x.clone(), float(t), float(t_next), hint.clone(), logits[0].double()))
            x0 = hint = g.clean_estimate(m, logits, temperature, top_p)
            if float(t_next) > g.EPS_MIN:
                x = (1.0 - t_next) * x0 + t_next * g.noise(x, gen)
            else:
                x = x + ((x - x0) / t.clamp(min=g.EPS_MIN) + g.FLOW_RESIDUAL_SCALE * r.float()) * (
                    t_next - t
                )
        block = None
        if n == steps:
            gen = torch.Generator().manual_seed(seed)
            ids, _ = g.sample_block(
                m,
                caches,
                positions,
                gen,
                steps=steps,
                temperature=temperature,
                top_p=top_p,
                stable_stop=0,
            )
            block = ids[0].tolist()
    return rec, start, block


def compare_step(dev_ids, want, diffs=None):
    """(equal, ties, other) over the 128 positions; a tie is a device token whose reference logit lies within
    one bfloat16 step below the reference maximum. diffs, when given, collects (position, device token, reference
    token, gap) for the other differences."""
    from .pcc import bf16_ulp

    ref_ids = want.argmax(-1)
    eq = ties = other = 0
    for k in range(want.shape[0]):
        d, w = int(dev_ids[k]), int(ref_ids[k])
        if d == w:
            eq += 1
            continue
        gap = float(want[k, w] - want[k, d])
        if 0 <= gap <= bf16_ulp(want[k, w]):
            ties += 1
        else:
            other += 1
            if diffs is not None:
                diffs.append((k, d, w, round(gap, 4)))
    return eq, ties, other


def pcc(a, b):
    a, b = a.reshape(-1).double(), b.reshape(-1).double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def check(ex, a):
    import ttnn

    from . import generate as gmod
    from .device import info, open_device
    from .models import load

    if a.layers:
        raise NotImplementedError(
            "FLUNG pcc compares denoising steps: use --greedy N (steps of the first block)"
        )
    defaults = ex.config.get("generation_defaults", {})
    steps = int(defaults.get("steps", 64))
    n = steps if a.greedy >= steps else (a.greedy or 16)
    seed = int(defaults.get("seed", 1973))
    temperature, top_p = float(defaults.get("temperature", 0.3)), float(defaults.get("top_p", 0.9))
    tok = gmod.tokenizer(ex)
    tokens = bench_prompt(tok, a.prefill or 32)
    t0 = time.monotonic()
    m, g = reference_model(ex)
    rec, start, ref_block = reference_steps(m, g, tokens, steps, n, seed, temperature, top_p)
    del m
    print(
        f"reference: {n} of {steps} steps of the first block in {time.monotonic() - t0:.0f} s",
        flush=True,
    )
    dev = open_device(a.device_id)
    try:
        print(f"device: {info(dev)}", flush=True)
        model = load(ex, dev, max_seq=max(4 * BLOCK, start + BLOCK))
        model.prefill_prompt(tokens)
        if model._prefix_len != start:
            raise AssertionError(
                f"device block starts at {model._prefix_len}, the reference at {start}"
            )
        pos = torch.arange(start, start + BLOCK, dtype=torch.float32)
        tot_eq = tot_ties = tot_other = 0
        worst, same = 1.0, None

        def dev_tensor(x):
            return ttnn.as_tensor(
                x.reshape(1, 1, BLOCK, -1).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        for i, (x, t, t_ref, hint, want) in enumerate(rec):
            logits, _, _ = model.forward_block(
                dev_tensor(x),
                torch.full((BLOCK,), t),
                pos,
                self_cond=dev_tensor(hint),
                caches=model._caches,
                t_ref=torch.full((BLOCK,), t_ref),
                return_flow=True,
            )
            ids = ttnn.to_torch(
                ttnn.argmax(ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT), dim=-1)
            ).reshape(-1)
            got = ttnn.to_torch(logits).reshape(BLOCK, -1)[:, : want.shape[-1]].double()
            diffs = []
            eq, ties, other = compare_step(ids, want, diffs)
            p = pcc(got, want)
            worst = min(worst, p)
            tot_eq, tot_ties, tot_other = tot_eq + eq, tot_ties + ties, tot_other + other
            print(
                f"step {i}: t {t:.4f}, {eq} of {BLOCK} positions equal, {ties} ties, logits pcc {p:.6f}"
                + (
                    f", other differences (position, device, reference, gap) {diffs}"
                    if diffs
                    else ""
                ),
                flush=True,
            )
        total = BLOCK * len(rec)
        print(
            f"flung denoise: {tot_eq} of {total} positions equal, {tot_ties} ties; logits pcc min {worst:.6f} "
            f"({len(rec)} steps teacher-forced against transformers)",
            flush=True,
        )
        if ref_block is not None:
            model.prefill_prompt(tokens)
            model._rng_step = 0
            got_block = model.denoise_block(
                steps=steps, stable_stop=0, temperature=temperature, seed=seed
            )
            same = sum(int(x == y) for x, y in zip(got_block, ref_block))
            print(
                f"flung block: {same} of {BLOCK} committed tokens equal to the export's sampler (seed {seed}, "
                f"{steps} steps, no early stop)",
                flush=True,
            )
    finally:
        ttnn.close_device(dev)
    bar = getattr(a, "bar", 0.99)
    if (
        ref_block is not None
    ):  # all steps: the committed block decides, with every step's logits PCC at the bar
        ok = same == BLOCK and worst >= bar
    else:
        ok = tot_other == 0 and worst >= bar
    print(f"flung check: {'pass' if ok else 'FAIL'} (logits pcc bar {bar})", flush=True)
    return 0 if ok else 1
