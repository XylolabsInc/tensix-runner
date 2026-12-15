# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-side settings for the VAE's height-sliced convolutions."""

STRIP_ROWS = 32


def admission_rows(size):
    """Return the strip heights to profile for a supported output size."""
    # This is the complete 1024 profile checked on Blackhole; do not silently
    # admit other strip heights until their convolution results have been checked.
    return (8,) if size == 1024 else (STRIP_ROWS, 16, 8, 4, 2, 1)


def conv_plan(side, in_channels, max_rows):
    """Return the strip height, slice count and activation block-height override."""
    strip_rows = min(max_rows, STRIP_ROWS * 128 * 512 // (side * in_channels))
    if strip_rows < 1:
        raise ValueError("VAE convolution strip must contain at least one row")
    slices = -(-side // strip_rows)
    # Let TT-NN choose the block height for the wider 1024-only maps.
    wide = side * in_channels > 128 * 512
    block_h = 32 if strip_rows < STRIP_ROWS and not wide else 0
    return strip_rows, slices, block_h
