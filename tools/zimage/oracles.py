# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""CPU oracles for the Z-Image-Turbo export and device boundary tests."""

import math

import numpy as np
import torch

AXIS_WIDTHS = (32, 48, 48)
AXIS_LENGTHS = (1536, 512, 512)
ROPE_THETA = 256.0
UINT32_MAX = (1 << 32) - 1


def philox_words(seed: int, first_counter: int, count: int) -> np.ndarray:
    """Return [count, 4] uint32 words with key (seed, 0) and only counter lane 0 set."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= UINT32_MAX:
        raise ValueError("seed must be a uint32 integer")
    if first_counter < 0 or count < 0 or first_counter + count > UINT32_MAX + 1:
        raise ValueError("counter range must fit in one uint32 lane")

    c0 = np.arange(first_counter, first_counter + count, dtype=np.uint64)
    c1 = np.zeros_like(c0)
    c2 = np.zeros_like(c0)
    c3 = np.zeros_like(c0)
    k0, k1 = seed, 0
    for _ in range(10):
        left = c0 * 0xD2511F53
        right = c2 * 0xCD9E8D57
        c0, c1, c2, c3 = (
            (right >> 32) ^ c1 ^ k0,
            right & UINT32_MAX,
            (left >> 32) ^ c3 ^ k1,
            left & UINT32_MAX,
        )
        k0 = (k0 + 0x9E3779B9) & UINT32_MAX
        k1 = (k1 + 0xBB67AE85) & UINT32_MAX
    return np.stack((c0, c1, c2, c3), axis=-1).astype(np.uint32)


def normal_stream(seed: int, count: int, *, offset: int = 0) -> torch.Tensor:
    """Return FP32 normals for linear NCHW indices [offset, offset + count)."""
    if count < 0 or offset < 0:
        raise ValueError("normal stream offset and count must be nonnegative")
    first_counter, first_lane = divmod(offset, 4)
    counter_count = (first_lane + count + 3) // 4
    words = philox_words(seed, first_counter, counter_count)
    uniforms = ((words >> 9).astype(np.float32) + np.float32(0.5)) * np.float32(2**-23)
    radius = np.sqrt(np.float32(-2) * np.log(uniforms[:, 0::2]))
    angle = np.float32(math.tau) * uniforms[:, 1::2]
    normals = np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=-1).reshape(-1)
    return torch.from_numpy(normals[first_lane : first_lane + count])


def schedule(steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return K FP32 sigma nodes (including zero) and their normalized times."""
    if steps < 2:
        raise ValueError("at least two nodes are required")
    u = torch.arange(steps - 1, -1, -1, dtype=torch.float32, device="cpu") / (steps - 1)
    sigma = 3 * u / (1 + 2 * u)
    tau = (1000 - 1000 * sigma) / 1000
    return sigma, tau


def euler(
    latent: torch.Tensor, velocity: torch.Tensor, sigma: torch.Tensor, sigma_next: torch.Tensor
) -> torch.Tensor:
    """Advance the FP32 state with the raw, unpatchified DiT velocity."""
    return latent.float() + (sigma_next - sigma) * (-velocity.float())


def patchify(latent: torch.Tensor) -> torch.Tensor:
    """CFHW to real patch rows, with (patch_y, patch_x, channel) inside each row."""
    channels, frames, height, width = latent.shape
    if height % 2 or width % 2:
        raise ValueError("latent sides must be divisible by the spatial patch size (2)")
    blocks = latent.reshape(channels, frames, height // 2, 2, width // 2, 2)
    return blocks.permute(1, 2, 4, 3, 5, 0).reshape(-1, 4 * channels)


def unpatchify(rows: torch.Tensor, shape: tuple[int, int, int, int]) -> torch.Tensor:
    """Invert patchify, dropping any image pad rows after the real patch grid."""
    channels, frames, height, width = shape
    if height % 2 or width % 2:
        raise ValueError("latent sides must be divisible by the spatial patch size (2)")
    count = frames * (height // 2) * (width // 2)
    blocks = rows[:count].reshape(frames, height // 2, width // 2, 2, 2, channels)
    return blocks.permute(5, 0, 1, 3, 2, 4).reshape(shape)


def tile_padding(length: int) -> int:
    return (-length) % 32


def pad_projected_rows(rows: torch.Tensor, learned_pad: torch.Tensor) -> torch.Tensor:
    """Append learned inner padding to real projected rows."""
    extra = learned_pad.reshape(1, -1).expand(tile_padding(len(rows)), -1)
    return torch.cat((rows, extra), dim=0)


def positions(
    caption_length: int, patch_grid: tuple[int, int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return image and caption int32 positions, including inner padding."""
    caption_rows = caption_length + tile_padding(caption_length)
    caption = torch.zeros((caption_rows, 3), dtype=torch.int32, device="cpu")
    caption[:, 0] = torch.arange(1, caption_rows + 1, dtype=torch.int32, device="cpu")

    axes = [torch.arange(n, dtype=torch.int32, device="cpu") for n in patch_grid]
    axes[0] += caption_rows + 1
    image = torch.cartesian_prod(*axes)
    image_pad = image.new_zeros((tile_padding(len(image)), 3))
    return torch.cat((image, image_pad), dim=0), caption


def rotary_tables() -> tuple[torch.Tensor, ...]:
    """Return [position, pair, (cos, sin)] FP32 tables, one per axis."""
    tables = []
    for width, length in zip(AXIS_WIDTHS, AXIS_LENGTHS, strict=True):
        # Diffusers rounds the phase once before the FP32 complex exponential.
        exponents = -torch.arange(width // 2, dtype=torch.float64, device="cpu") / (width // 2)
        frequencies = ROPE_THETA**exponents
        positions = torch.arange(length, dtype=torch.float64, device="cpu")
        phase = (positions[:, None] * frequencies[None, :]).float()
        tables.append(torch.view_as_real(torch.polar(torch.ones_like(phase), phase)))
    return tuple(tables)


def rotary_rows(ids: torch.Tensor, tables: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Gather the 16, 24 and 24 adjacent-pair phases in axis order."""
    return torch.cat([table[ids[:, axis]] for axis, table in enumerate(tables)], dim=1)
