# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device preprocessing for independent Chronos-3 histories and forecast positions."""

import math
from dataclasses import dataclass

from .. import ops
from .chronos3_export import CONTEXT, PATCH, tile

BF16_MIN = -float.fromhex("0x1.fep127")


def section(x, axis, start, end):
    """Slice one logical axis of a TT-NN tensor."""
    import ttnn

    axis %= len(x.shape)
    first, last = [0] * len(x.shape), list(x.shape)
    first[axis], last[axis] = start, end
    return ttnn.slice(x, first, last)


def row_major(x):
    import ttnn

    return ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)


def tiled(x):
    import ttnn

    return ttnn.to_layout(x, ttnn.TILE_LAYOUT)


def _join_rows(rows):
    """Join short FP32 rows through their height so each input can have an unaligned width."""
    import ttnn

    batch = rows[0].shape[0]
    columns = [ttnn.reshape(row_major(x), (batch, 1, x.shape[-1], 1)) for x in rows]
    joined = ttnn.concat(columns, dim=2)
    return ttnn.reshape(joined, (batch, 1, 1, joined.shape[2]))


def range_row(device, start, stop, step=1):
    """An FP32 device arange with one logical row."""
    import ttnn

    x = ttnn.arange(start, stop, step, dtype=ttnn.float32, device=device)
    return ttnn.reshape(x, (1, 1, 1, len(range(start, stop, step))))


def full(device, shape, value, *, row=False):
    import ttnn

    return ttnn.full(
        shape,
        value,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT if row else ttnn.TILE_LAYOUT,
    )


def reduce_sum(x):
    import ttnn

    return ttnn.sum(x, dim=-1, keepdim=True, compute_kernel_config=ops.compute_config())


def _moments(x, observed):
    import ttnn

    count = reduce_sum(observed)
    divisor = ttnn.maximum(count, 1.0)
    mean = ttnn.div(reduce_sum(ttnn.where(observed, x, 0.0)), divisor)
    dev = ttnn.where(observed, ttnn.subtract(x, mean), 0.0)
    sd = ttnn.sqrt(ttnn.div(reduce_sum(ttnn.square(dev)), divisor))
    return mean, sd, count


def _quantile(sorted_values, last, p):
    import ttnn

    rank = ttnn.multiply(last, p)
    floor = ttnn.floor(rank)
    low = ttnn.typecast(floor, ttnn.uint32)
    high = ttnn.typecast(ttnn.minimum(ttnn.add(floor, 1.0), last), ttnn.uint32)
    lo = ttnn.gather(sorted_values, -1, low)
    hi = ttnn.gather(sorted_values, -1, high)
    return ttnn.add(lo, ttnn.multiply(ttnn.subtract(hi, lo), ttnn.subtract(rank, floor)))


def _frame(x, observed, loc, scale):
    """FP32 statistics over the observed span, with quartiles interpolated on device."""
    import ttnn

    s = ttnn.maximum(scale, 1e-3)
    features = [
        ttnn.asinh(ttnn.div(loc, s)),
        ttnn.multiply(ttnn.sign(loc), ttnn.log1p(ttnn.abs(loc))),
        ttnn.log(s),
        ttnn.lt(scale, 1e-3),
    ]
    length = x.shape[-1]
    from_end = tiled(range_row(x.device(), length, 0, -1))
    span = ttnn.max(ttnn.where(observed, from_end, 0.0), dim=-1, keepdim=True)
    for divisor in (1, 2, 4, 8):
        start = length - math.ceil(length / divisor)
        tail = section(x, -1, start, length)
        ends = section(from_end, -1, start, length)
        window = ttnn.le(ends, ttnn.floor(ttnn.multiply(span, 1 / divisor)))
        keep = ttnn.multiply(section(observed, -1, start, length), window)
        _, sd, count = _moments(tail, keep)
        enough = ttnn.ge(count, 2.0)
        if divisor > 1:
            features.append(ttnn.where(enough, sd, 0.0))
        ranked_input = ttnn.where(keep, tail, math.inf)
        ordered, indices = ttnn.sort(ranked_input, dim=-1)
        del indices, ranked_input
        ordered = ttnn.where(enough, ordered, 0.0)
        last = ttnn.maximum(ttnn.subtract(count, 1.0), 0.0)
        features.append(
            ttnn.subtract(_quantile(ordered, last, 0.75), _quantile(ordered, last, 0.25))
        )
    scaled = [ttnn.log(ttnn.maximum(ttnn.div(f, s), 1e-3)) for f in features[4:]]
    return _join_rows((*features[:4], *scaled))


@dataclass(frozen=True)
class Inputs:
    """Projected-input ingredients, unscale statistics and an encoder's shared attention data."""

    patches: object
    frame: object
    keep: object
    mask: object
    cos: object
    sin: object
    length_factor: object
    loc: object
    scale: object
    context: int
    future: int

    @property
    def rows(self):
        return self.context + self.future + 4


def encode_inputs(device, histories, horizon):
    """Stage equal-length histories, then compute all patch, frame and attention inputs on chip."""
    import torch
    import ttnn

    raw = torch.tensor([row[-CONTEXT:] for row in histories], dtype=torch.float32)
    b, length = raw.shape
    n, m = math.ceil(length / PATCH), math.ceil(horizon / PATCH)
    padded = n * PATCH
    source = ttnn.as_tensor(
        raw.reshape(b, 1, 1, length),
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    if padded != length:
        source = ttnn.pad(source, ((0, 0), (0, 0), (0, 0), (padded - length, 0)), math.nan)
    x = tiled(source)
    observed = ttnn.isfinite(x)
    loc, scale, count = _moments(x, observed)
    hi = ttnn.max(ttnn.where(observed, x, -math.inf), dim=-1, keepdim=True)
    lo = ttnn.min(ttnn.where(observed, x, math.inf), dim=-1, keepdim=True)
    constant = ttnn.eq(hi, lo)
    loc = ttnn.where(constant, hi, loc)
    scale = ttnn.where(
        ttnn.eq(count, 0.0),
        1.0,
        ttnn.where(constant, 1e-5, ttnn.where(ttnn.eq(scale, 0.0), 1e-5, scale)),
    )
    frame = _frame(x, observed, loc, scale)
    scaled = ttnn.where(observed, ttnn.asinh(ttnn.div(ttnn.subtract(x, loc), scale)), 0.0)
    scaled = ttnn.reshape(row_major(scaled), (b, 1, n, PATCH))
    observed = ttnn.reshape(row_major(observed), (b, 1, n, PATCH))
    patch_keep = ttnn.gt(reduce_sum(tiled(observed)), 0.0)
    patch_keep = ttnn.reshape(row_major(patch_keep), (b, 1, 1, n))
    future_zero = full(device, (b, 1, m, PATCH), 0.0, row=True)
    times = ttnn.multiply(tiled(range_row(device, -padded, m * PATCH)), 1 / 8192)
    times = ttnn.reshape(row_major(times), (1, 1, n + m, PATCH))
    times = ttnn.repeat(times, (b, 1, 1, 1))
    patches = ttnn.concat(
        (
            times,
            ttnn.concat((scaled, future_zero), dim=2),
            ttnn.concat((observed, future_zero), dim=2),
        ),
        dim=-1,
    )

    position = range_row(device, 0, n + m + 1)
    context_position = section(position, -1, 0, n)
    first = ttnn.min(
        ttnn.where(tiled(patch_keep), tiled(context_position), float(n - 1)), dim=-1, keepdim=True
    )
    anchor = row_major(ttnn.subtract(first, 1.0))
    positions = _join_rows((anchor, anchor, anchor, ttnn.repeat(position, (b, 1, 1, 1))))
    kept = _join_rows(
        (
            full(device, (b, 1, 1, 3), 1.0, row=True),
            patch_keep,
            full(device, (b, 1, 1, m + 1), 1.0, row=True),
        )
    )
    t = n + m + 4
    pad = ((0, 0), (0, 0), (0, 0), (0, tile(t) - t))
    positions = ttnn.transpose(tiled(ttnn.pad(positions, pad, 0.0)), -2, -1)
    keys = tiled(ttnn.pad(kept, pad, 0.0))
    mask = ttnn.typecast(ttnn.where(keys, 0.0, BF16_MIN), ttnn.bfloat16)
    mask = ttnn.repeat(mask, (1, 1, tile(t), 1))
    pairs = tiled(range_row(device, 0, 32))
    even = ttnn.eq(ttnn.remainder(pairs, 2.0), 0.0)
    speeds = ttnn.where(even, ttnn.exp(ttnn.multiply(pairs, -math.log(10000) / 32)), 0.0)
    angles = ttnn.multiply(positions, speeds)
    seen = ttnn.add(reduce_sum(tiled(patch_keep)), 4.0)
    factor = ttnn.add(ttnn.multiply(ttnn.log(ttnn.multiply(seen, 1 / 129)), 1 / math.log(129)), 1.0)
    return Inputs(
        patches, frame, kept, mask, ttnn.cos(angles), ttnn.sin(angles), factor, loc, scale, n, m
    )
