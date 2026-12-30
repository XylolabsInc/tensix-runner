# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Rotary position embedding in Hugging Face's layout (rotate_half: the first and second halves of
each head pair up), for ttnn.experimental.rotary_embedding_hf.

The cos and sin tables are computed on the host at load and kept on the device: a tile copy for
prefill and a row-major copy that decode gathers rows from with ttnn.embedding. Per token only
the position id crosses to the device."""

import math

import torch


def longrope_gain(rope, head_dim, max_positions):
    """Validate both LongRoPE regimes and resolve their shared attention gain."""

    def positive(value):
        return type(value) in (float, int) and 0 < value < math.inf

    for name in ("short_factor", "long_factor"):
        factors = rope.get(name)
        if (
            not isinstance(factors, list)
            or len(factors) != head_dim // 2
            or not all(positive(value) for value in factors)
        ):
            raise ValueError(f"LongRoPE {name} must list {head_dim // 2} finite positive numbers")
    original = rope.get("original_max_position_embeddings")
    if type(original) is not int or original < 1:
        raise ValueError("LongRoPE original_max_position_embeddings must be a positive integer")
    ratio = rope.get("factor")
    if "factor" in rope and not positive(ratio):
        raise ValueError("LongRoPE factor must be a finite positive number")
    if "attention_factor" in rope:
        gain = rope["attention_factor"]
        if not positive(gain):
            raise ValueError("LongRoPE attention_factor must be a finite positive number")
        return gain
    if ratio is None:
        if not positive(max_positions):
            raise ValueError("LongRoPE needs max_position_embeddings to derive attention_factor")
        ratio = max_positions / original
    if ratio <= 1:
        return 1.0
    if original == 1:
        raise ValueError("LongRoPE needs original_max_position_embeddings > 1 to derive the gain")
    return math.sqrt(1 + math.log(ratio) / math.log(original))


def inv_freq(head_dim, theta, rotary_dim=None, *, factor=1.0, factors=None):
    """HF's inverse frequencies with optional position interpolation and per-pair scaling."""
    d = rotary_dim or head_dim
    periods = theta ** (torch.arange(0, d, 2, dtype=torch.int64).float() / d)
    if factors is not None:
        periods = torch.tensor(factors, dtype=torch.float32) * periods
    return 1.0 / (factor * periods)


def yarn_gain(factor, mscale=1.0):
    """YaRN's cos and sin scale for a context stretched by factor (1 when it is not stretched)."""
    return 1.0 if factor <= 1 else 0.1 * mscale * math.log(factor) + 1.0


def yarn_inv_freq(head_dim, theta, factor, original, beta_fast=32, beta_slow=1, *, truncate=True):
    """HF's YaRN inverse frequencies: the interpolated (factor) and original ones, blended over the
    pairs between beta_fast and beta_slow rotations in the original context. truncate rounds the
    ends of that range outward, as transformers does by default."""

    def correction(rotations):
        return head_dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(theta))

    lo, hi = correction(beta_fast), correction(beta_slow)
    if truncate:
        lo, hi = math.floor(lo), math.ceil(hi)
    lo, hi = max(lo, 0), min(hi, head_dim - 1)
    if lo == hi:
        hi += 0.001
    ramp = ((torch.arange(head_dim // 2, dtype=torch.float32) - lo) / (hi - lo)).clamp(0, 1)
    keep = 1 - ramp
    return inv_freq(head_dim, theta, factor=factor) * (1 - keep) + inv_freq(head_dim, theta) * keep


def tables(head_dim, max_seq, theta, inv=None, *, gain=1.0):
    """Float32 cos and sin [max_seq, head_dim] in HF's layout from the given or default inverse
    frequencies. Apply the model's attention gain before rounding the tables for the device."""
    f = inv_freq(head_dim, theta) if inv is None else inv
    t = torch.arange(max_seq, dtype=torch.int64).float()
    ang = torch.outer(t, f)
    emb = torch.cat([ang, ang], dim=-1)
    cos, sin = emb.cos(), emb.sin()
    if gain != 1.0:
        cos.mul_(gain)
        sin.mul_(gain)
    return cos, sin


class HfRope:
    def __init__(self, device, head_dim, max_seq, theta, inv=None, *, amplitude=1.0):
        self._load_tables(device, *tables(head_dim, max_seq, theta, inv, gain=amplitude))

    def _load_tables(self, device, cos, sin):
        import ttnn

        max_seq, head_dim = cos.shape
        self.device, self.head_dim, self.max_seq = device, head_dim, max_seq
        dram = ttnn.DRAM_MEMORY_CONFIG

        def put(t, layout, shape):
            return ttnn.as_tensor(
                t.to(torch.bfloat16).reshape(shape),
                dtype=ttnn.bfloat16,
                layout=layout,
                device=device,
                memory_config=dram,
            )

        self.cos_tile = put(cos, ttnn.TILE_LAYOUT, (1, 1, max_seq, head_dim))
        self.sin_tile = put(sin, ttnn.TILE_LAYOUT, (1, 1, max_seq, head_dim))
        self.cos_rows = put(cos, ttnn.ROW_MAJOR_LAYOUT, (max_seq, head_dim))
        self.sin_rows = put(sin, ttnn.ROW_MAJOR_LAYOUT, (max_seq, head_dim))

    def prefill(self, start, n):
        """cos and sin [1, 1, n, head_dim] for positions start .. start + n - 1 (tile aligned)."""
        import ttnn

        assert start % 32 == 0 and n % 32 == 0 and start + n <= self.max_seq, (start, n)
        if n == self.max_seq:
            # A slice of the whole table is the table itself, and callers free what they get here.
            return ttnn.clone(self.cos_tile), ttnn.clone(self.sin_tile)
        end = [1, 1, start + n, self.head_dim]
        return (
            ttnn.slice(self.cos_tile, [0, 0, start, 0], end),
            ttnn.slice(self.sin_tile, [0, 0, start, 0], end),
        )

    def decode(self, pos, shard_mc):
        """cos and sin [1, batch, 1, head_dim] for the positions pos (uint32 [1, batch] on the
        device), height sharded like the decode heads (shard_mc)."""
        import ttnn

        out = []
        for table in (self.cos_rows, self.sin_rows):
            r = ttnn.embedding(pos, table, layout=ttnn.TILE_LAYOUT)  # [1, batch, head_dim]
            r = ttnn.transpose(ttnn.unsqueeze_to_4D(r), 1, 2)  # [1, batch, 1 (32), head_dim]
            out.append(ttnn.interleaved_to_sharded(r, shard_mc))
        return out
