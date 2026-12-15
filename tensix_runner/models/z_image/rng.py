# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Index-addressed Philox4x32-10 noise for a linear NCHW latent."""

import math

from ._metal import launch, sticks

_UINT32 = 1 << 32


def _check_range(seed, offset, count, limit):
    if type(seed) is not int or not 0 <= seed < _UINT32:
        raise ValueError("seed must be a uint32 integer")
    if type(offset) is not int or type(count) is not int or offset < 0 or count <= 0:
        raise ValueError("offset must be nonnegative and count must be positive")
    if offset + count > limit:
        raise ValueError("stream range exceeds the uint32 counter")


def _flat_slice(tensor, first, count):
    import ttnn

    flat = ttnn.reshape(tensor, (1, math.prod(tensor.shape)))
    if first or count != flat.shape[-1]:
        flat = ttnn.slice(flat, [0, first], [1, first + count])
    return flat


def philox_words(device, seed: int, first_counter: int, count: int):
    """Return ROW_MAJOR uint32 [count, 4], beginning at the requested counter."""
    import ttnn

    _check_range(seed, first_counter, count, _UINT32)
    pages = (count + 7) // 8
    words = sticks((pages, 32), ttnn.uint32, device)
    launch(
        "philox",
        (words,),
        pages,
        scratch_bytes=128,
        args=(seed, first_counter, pages),
        constants=(0,),
    )
    return ttnn.reshape(_flat_slice(words, 0, count * 4), (count, 4))


def normal_stream(device, seed: int, count: int, *, offset: int = 0):
    """Return a ROW_MAJOR FP32 vector for linear latent indices [offset, offset + count)."""
    import ttnn

    _check_range(seed, offset, count, 4 * _UINT32)
    first_counter, lane = divmod(offset, 4)
    pages = (lane + count + 63) // 64
    uniforms = sticks((2, pages, 32), ttnn.float32, device)
    launch(
        "philox",
        (uniforms,),
        pages,
        scratch_bytes=256,
        args=(seed, first_counter, pages),
        constants=(1,),
    )
    radii = ttnn.to_layout(ttnn.slice(uniforms, [0, 0, 0], [1, pages, 32]), ttnn.TILE_LAYOUT)
    angles = ttnn.to_layout(ttnn.slice(uniforms, [1, 0, 0], [2, pages, 32]), ttnn.TILE_LAYOUT)
    radii = ttnn.sqrt(ttnn.multiply(ttnn.log(radii), -2.0))
    angles = ttnn.multiply(angles, math.tau)
    cosine = ttnn.multiply(radii, ttnn.cos(angles))
    sine = ttnn.multiply(radii, ttnn.sin(angles))
    pairs = ttnn.concat([cosine, sine], dim=0)
    pairs = ttnn.permute(ttnn.to_layout(pairs, ttnn.ROW_MAJOR_LAYOUT), (1, 2, 0))
    return ttnn.reshape(_flat_slice(pairs, lane, count), (count,))


def latent_noise(device, seed: int, shape):
    """Generate the initial tiled FP32 NCHW latent."""
    import ttnn

    if len(shape) != 4 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("latent shape must be positive NCHW")
    return ttnn.to_layout(
        ttnn.reshape(normal_stream(device, seed, math.prod(shape)), shape), ttnn.TILE_LAYOUT
    )
