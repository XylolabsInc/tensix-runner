# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Multi-user single-tile (MT = 1) batch decode parity check and throughput benchmark.

Usage:
    python -m tensix_runner.batch_bench EXPORT \
        --batch 1,4,8,16 --depth 0,512,4096 --tg 128 --max-seq 4256 \
        --trace --kernels /path/to/tensix-kernels --check-parity
"""

import argparse
import os
import statistics
import time

_SINGLE_USER_MODEL_TYPES = ("qwen3", "llama", "mistral", "kormo")


def check_supported_model(export, *, max_users=2):
    """Validate that `export` maps to a Qwen3-family model supporting max_users / decode_batch."""
    if max_users > 1:
        from .models import check_batch_support

        check_batch_support(export)
        return
    mt = getattr(export, "model_type", None)
    if mt not in _SINGLE_USER_MODEL_TYPES:
        raise NotImplementedError(
            f"batch_bench supports model_type in {_SINGLE_USER_MODEL_TYPES}, got {mt!r} "
            "(hybrid/subclass families such as qwen3_5, nanbeige, ministral3, qwen2 are not supported)"
        )


def _parse_int_list(raw):
    vals = [int(x.strip()) for x in raw.split(",") if x.strip() != ""]
    if not vals:
        raise ValueError(f"expected at least one integer in {raw!r}")
    return vals


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m tensix_runner.batch_bench",
        description="Single-tile multi-user (B = 1..32) decode parity and throughput benchmark.",
    )
    p.add_argument("export", help="Path to a tensix-runner export directory.")
    p.add_argument("--batch", default="1,4,8,16", help="Comma-separated batch sizes in 1..32.")
    p.add_argument("--depth", default="0,512", help="Comma-separated prompt depths (>= 0).")
    p.add_argument("--tg", type=int, default=128, help="Decode steps per user per timed run.")
    p.add_argument("--repeat", type=int, default=3, help="Timed repeats per (batch, depth).")
    p.add_argument(
        "--max-seq", type=int, default=1024, help="KV cache length per user (multiple of 32)."
    )
    p.add_argument(
        "--device-id", type=int, default=0, help="Device id (must be 0 when --chips > 1)."
    )
    p.add_argument(
        "--chips", type=int, default=1, choices=(1, 2, 4), help="1xN tensor-parallel mesh size."
    )
    p.add_argument(
        "--kernels",
        metavar="PATH",
        default=os.environ.get("TENSIX_KERNELS"),
        help="Path to a tensix-kernels checkout (default: $TENSIX_KERNELS).",
    )
    trace = p.add_mutually_exclusive_group()
    trace.add_argument(
        "--trace",
        dest="trace",
        action="store_true",
        default=None,
        help="Require traced decode (fail if the setup cannot trace).",
    )
    trace.add_argument(
        "--no-trace",
        dest="trace",
        action="store_false",
        help="Run eager without a device trace.",
    )
    p.add_argument(
        "--trace-mb",
        type=int,
        default=None,
        help="Device trace region size in MiB (default: 64, or family minimum).",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Show TT-Metal and TT-NN info and warning logs.",
    )
    p.add_argument(
        "--check-parity",
        action="store_true",
        help="Verify bit-equal token-ID parity between B independent B=1 runs and decode_batch.",
    )
    p.add_argument(
        "--parity-batch",
        type=int,
        default=4,
        help="Batch size used by --check-parity (clamped to max(--batch)).",
    )
    p.add_argument(
        "--parity-steps",
        type=int,
        default=8,
        help="Greedy decode steps checked per user in --check-parity.",
    )
    a = p.parse_args(argv)
    a.batches = sorted(set(_parse_int_list(a.batch)))
    a.depths = sorted(set(_parse_int_list(a.depth)))
    for b in a.batches:
        if not 1 <= b <= 32:
            raise SystemExit(f"--batch {b}: must be in 1..32")
    from .cli import _slow_dispatch

    extra = 0 if (a.trace is False or (a.trace is None and _slow_dispatch())) else 1
    for d in a.depths:
        if d < 0:
            raise SystemExit(f"--depth {d}: must be >= 0")
        if max(d, 1) + a.tg + extra > a.max_seq:
            raise SystemExit(
                f"--depth {d} with --tg {a.tg} needs {max(d, 1) + a.tg + extra} positions > --max-seq {a.max_seq}"
            )
    if a.tg < 1 or a.repeat < 1 or a.parity_steps < 1:
        raise SystemExit("--tg, --repeat and --parity-steps must be >= 1")
    if not 1 <= a.parity_batch <= 32:
        raise SystemExit("--parity-batch must be in 1..32")
    if a.max_seq <= 0 or a.max_seq % 32 != 0:
        raise SystemExit(f"--max-seq {a.max_seq}: must be a positive multiple of 32")
    if a.check_parity:
        a.parity_batch = min(a.parity_batch, max(a.batches))
        needed = _parity_prompt_length(a.parity_batch - 1) + a.parity_steps
        if needed > a.max_seq:
            raise SystemExit(
                f"--check-parity with batch {a.parity_batch} and {a.parity_steps} steps "
                f"needs {needed} positions > --max-seq {a.max_seq}"
            )
    return a


def _parity_prompt_length(user):
    return 16 + user * 7


def make_prompts(token_pool, batch_size, depth, *, heterogeneous=False):
    """Build `batch_size` distinct prompts from `token_pool`."""
    n_pool = len(token_pool)
    prompts = []
    for u in range(batch_size):
        length = _parity_prompt_length(u) if heterogeneous else max(depth, 1)
        start = (u * 13) % max(1, n_pool - length)
        if start + length > n_pool:
            raise ValueError(
                f"token_pool ({n_pool}) too short for user {u} length {length} at start {start}"
            )
        prompts.append(list(token_pool[start : start + length]))
    return prompts


def check_parity(model, token_pool, batch_size, steps):
    """Verify exact token-ID parity between `batch_size` single-user runs and `decode_batch`.

    Uses heterogeneous prompt lengths across users so each user sits at a different KV position
    and RoPE index on every step. Returns (matched_tokens, total_tokens, mismatches)."""
    prompts = make_prompts(token_pool, batch_size, depth=0, heterogeneous=True)
    max_len = max(len(p) for p in prompts)
    if max_len + steps > model.max_seq:
        raise ValueError(
            f"parity prompts (max {max_len}) + steps ({steps}) exceed max_seq {model.max_seq}"
        )

    saved_trace = model.trace
    ref_prefill = []
    ref_seqs = []
    try:
        model.trace = False
        model.release_trace()
        for p in prompts:
            tok = model.prefill(p, slot=0)
            ref_prefill.append(tok)
            seq = []
            pos = len(p)
            for _ in range(steps):
                tok = model.decode(tok, pos)
                seq.append(tok)
                pos += 1
            ref_seqs.append(seq)

        model.trace = saved_trace
        slots = tuple(range(batch_size))
        cur_toks = [model.prefill(p, slot=u) for u, p in enumerate(prompts)]
        for u, (want, got) in enumerate(zip(ref_prefill, cur_toks)):
            if want != got:
                return 0, batch_size * steps, [(u, -1, want, got)]
        cur_pos = [len(p) for p in prompts]
        got_seqs = [[] for _ in cur_toks]
        for _ in range(steps):
            nxt = model.decode_batch(cur_toks, cur_pos, slots=slots)
            for u in range(batch_size):
                got_seqs[u].append(nxt[u])
                cur_pos[u] += 1
            cur_toks = nxt
    finally:
        model.trace = saved_trace

    mismatches = []
    matched = 0
    total = batch_size * steps
    for u in range(batch_size):
        for s in range(steps):
            if ref_seqs[u][s] == got_seqs[u][s]:
                matched += 1
            else:
                mismatches.append((u, s, ref_seqs[u][s], got_seqs[u][s]))
    return matched, total, mismatches


def bench_batch(model, token_pool, batches, depths, tg, repeat, *, notice=None):
    """Benchmark aggregate and per-user decode throughput for each (batch, depth) pair."""
    rows = []
    for b in batches:
        slots = tuple(range(b))
        # Untimed warmup (compiles kernels and captures trace for this batch size)
        warm_prompts = make_prompts(token_pool, b, max(depths[0], 1))
        toks = []
        for u, p in enumerate(warm_prompts):
            if notice is not None:
                with notice.watch():
                    toks.append(model.prefill(p, slot=u))
            else:
                toks.append(model.prefill(p, slot=u))
        pos = [len(p) for p in warm_prompts]
        if notice is not None:
            with notice.watch():
                model.decode_batch(toks, pos, slots=slots)
        else:
            model.decode_batch(toks, pos, slots=slots)
        for d in depths:
            prompts = make_prompts(token_pool, b, d)
            agg_rates = []
            step_ms_list = []
            for _ in range(repeat):
                toks = [model.prefill(p, slot=u) for u, p in enumerate(prompts)]
                pos = [len(p) for p in prompts]
                # Prime one untimed step so trace capture (if enabled) is excluded from timing.
                if model.trace:
                    toks = model.decode_batch(toks, pos, slots=slots)
                    pos = [p + 1 for p in pos]
                t0 = time.perf_counter()
                for _ in range(tg):
                    toks = model.decode_batch(toks, pos, slots=slots)
                    pos = [p + 1 for p in pos]
                dt = time.perf_counter() - t0
                agg_rates.append((b * tg) / dt)
                step_ms_list.append((dt / tg) * 1000.0)
            agg = statistics.mean(agg_rates)
            rows.append(
                {
                    "batch": b,
                    "depth": d,
                    "agg_tok_s": agg,
                    "user_tok_s": agg / b,
                    "step_ms": statistics.mean(step_ms_list),
                    "repeat": repeat,
                }
            )
    return rows


def format_table(rows, *, traced=False):
    lines = [
        "| batch | depth | agg tok/s | user tok/s | step ms | runs |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['batch']} | {r['depth']} | {r['agg_tok_s']:.2f} | "
            f"{r['user_tok_s']:.2f} | {r['step_ms']:.2f} | {r['repeat']} |"
        )
    lines.append("traced batch decode" if traced else "eager batch decode (no trace)")
    return "\n".join(lines)


def main(argv=None):
    from .cli import (
        FirstRunNotice,
        _raise_with_trace_oom_hint,
        _resolve_trace,
        configure_tt_logging,
    )

    a = parse_args(argv)
    configure_tt_logging(verbose=a.verbose)
    import ttnn

    from . import generate as g
    from . import kernels
    from .device import info, open_device
    from .export import Export
    from .models import load, trace_region_mb

    if a.kernels:
        kernels.enable(a.kernels)

    ex = Export(a.export)
    dev = None
    model = None
    try:
        max_b = max(a.batches)
        check_supported_model(ex, max_users=max_b)
        trace = _resolve_trace(a, ex)
        a.trace = trace
        tok = g.tokenizer(ex)
        longest = max(a.depths) + max(a.batches) * 16 + a.parity_steps + 64
        text = " ".join(
            ["The quick brown fox jumps over the lazy dog."] * max(400, longest // 8 + 2)
        )
        pool = tok.encode(text, add_special_tokens=False).ids

        trace_mb = trace_region_mb(ex, a.trace_mb, chips=a.chips) if trace else 0
        mesh_kw = {"chips": a.chips} if a.chips > 1 else {}
        dev = open_device(a.device_id, trace_region_size=trace_mb << 20, **mesh_kw)
        print(f"device: {info(dev)}", flush=True)

        t0 = time.monotonic()
        try:
            model = load(ex, dev, max_seq=a.max_seq, trace=trace, max_users=max_b)
        except (MemoryError, RuntimeError, ValueError) as exc:
            _raise_with_trace_oom_hint(exc, trace_mb)
        print(
            f"{ex.root.name} loaded (max_users={max_b}) in {time.monotonic() - t0:.1f} s",
            flush=True,
        )

        notice = FirstRunNotice()
        if a.check_parity:
            pb = a.parity_batch
            matched, total, mismatches = check_parity(model, pool, pb, a.parity_steps)
            print(f"parity (B={pb}, steps={a.parity_steps}): {matched}/{total}", flush=True)
            if mismatches:
                u, s, exp, got = mismatches[0]
                print(
                    f"FAIL: first mismatch user={u} step={s} expected={exp} got={got}",
                    flush=True,
                )
                return 1

        rows = bench_batch(model, pool, a.batches, a.depths, a.tg, a.repeat, notice=notice)
        print(format_table(rows, traced=trace), flush=True)
    finally:
        try:
            if model is not None and hasattr(model, "release_trace"):
                model.release_trace()
        finally:
            try:
                if dev is not None:
                    ttnn.close_device(dev)
            finally:
                ex.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
