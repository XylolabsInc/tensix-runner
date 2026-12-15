# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Patch rows and learned inner padding for the batch-one DiT."""

from .positions import padded_rows


def _grid(shape):
    if len(shape) != 5:
        raise ValueError("expected a batch-one BCFHW latent")
    batch, channels, frames, height, width = shape
    if (
        batch != 1
        or channels < 1
        or frames < 1
        or min(height, width) < 2
        or height % 2
        or width % 2
    ):
        raise ValueError("expected a nonempty, batch-one BCFHW latent with even spatial sides")
    return channels, frames * (height // 2), height, width


def patchify(latent):
    """BCFHW -> tiled [1, 1, F*H/2*W/2, 4*C], with channel fastest within a patch."""
    import ttnn

    channels, bands, _, width = _grid(latent.shape)
    sticks = ttnn.to_layout(latent, ttnn.ROW_MAJOR_LAYOUT)
    blocks = ttnn.reshape(sticks, (channels, bands, 2, width))
    blocks = ttnn.permute(blocks, (1, 2, 3, 0))
    blocks = ttnn.reshape(blocks, (bands, 2, width // 2, 2 * channels))
    rows = ttnn.permute(blocks, (0, 2, 1, 3))
    rows = ttnn.reshape(rows, (1, 1, bands * (width // 2), 4 * channels))
    return ttnn.to_layout(rows, ttnn.TILE_LAYOUT)


def unpatchify(rows, shape):
    """Device patch rows -> tiled BCFHW, dropping all rows beyond the real image grid."""
    import ttnn

    channels, bands, _, width = _grid(shape)
    count = bands * (width // 2)
    if rows.shape[-1] != 4 * channels or rows.shape[-2] < count:
        raise ValueError("patch rows do not contain the specified image grid")
    rows = ttnn.slice(rows, [0, 0, 0, 0], [1, 1, count, 4 * channels])
    blocks = ttnn.to_layout(rows, ttnn.ROW_MAJOR_LAYOUT)
    blocks = ttnn.reshape(blocks, (bands, width // 2, 2, 2 * channels))
    blocks = ttnn.permute(blocks, (0, 2, 1, 3))
    blocks = ttnn.reshape(blocks, (bands, 2, width, channels))
    latent = ttnn.permute(blocks, (3, 0, 1, 2))
    return ttnn.to_layout(ttnn.reshape(latent, shape), ttnn.TILE_LAYOUT)


def pad_projected_rows(rows, learned_pad):
    """Append the learned [1, 1, 1, D] row up to a multiple of 32."""
    import ttnn

    count = rows.shape[-2]
    extra = padded_rows(count) - count
    if not extra:
        return rows
    row = ttnn.to_layout(learned_pad, ttnn.ROW_MAJOR_LAYOUT)
    pads = ttnn.repeat(row, (1, 1, extra, 1))
    out = ttnn.concat([ttnn.to_layout(rows, ttnn.ROW_MAJOR_LAYOUT), pads], dim=2)
    return ttnn.to_layout(out, ttnn.TILE_LAYOUT)
