# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Prepare one still image and its logical prompt rows for Qwen3-VL, Qwen3.5 and Qwen4."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import generate

MODEL_TYPES = (
    "qwen3_vl",
    "qwen3_vl_text",
    "qwen3_5",
    "qwen3_5_text",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "qwen4_moe",
    "qwen4_moe_text",
)
VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".avi", ".mkv", ".mpeg", ".m4v"}
AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".aac", ".ogg", ".m4a"}


def resized_shape(height, width, min_area=65536, max_area=16777216):
    """Round to whole patch groups and enforce the processor's limits on pixel area."""
    if min(height, width) < 1 or max(height, width) > 200 * min(height, width):
        raise ValueError(f"invalid image size {width} x {height} (maximum aspect ratio 200)")
    sides = (height, width)
    rounded = tuple(max(32, round(n / 32) * 32) for n in sides)
    if math.prod(rounded) > max_area:
        scale = math.sqrt(max_area / (height * width))
        return tuple(max(32, 32 * math.floor(n * scale / 32)) for n in sides)
    if math.prod(rounded) < min_area:
        scale = math.sqrt(min_area / (height * width))
        return tuple(32 * math.ceil(n * scale / 32) for n in sides)
    return rounded


def patch_rows(image):
    """Convert to RGB, resize unsigned bytes and pack [channel, time, y, x] within each patch."""
    if getattr(image, "n_frames", 1) != 1:
        raise NotImplementedError("Qwen3-VL supports one still image")
    h, w = resized_shape(image.height, image.width)
    rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)[None]
    pixels = F.interpolate(rgb, (h, w), mode="bicubic", align_corners=False, antialias=True)
    pixels = (pixels.float() - 127.5) / 127.5
    gh, gw = h // 16, w // 16
    # Each pair of group coordinates precedes the two coordinates within that group.
    blocks = pixels.reshape(3, gh // 2, 2, 16, gw // 2, 2, 16)
    blocks = blocks.permute(1, 4, 2, 5, 0, 3, 6).unsqueeze(-3)
    return blocks.expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(gh * gw, 1536).bfloat16(), (
        1,
        gh,
        gw,
    )


@dataclass(frozen=True)
class ImagePrompt:
    """The pixels, unmerged grid and first expanded image-token row of one request."""

    pixels: torch.Tensor
    grid: tuple[int, int, int]
    start: int

    @property
    def count(self):
        return self.grid[1] * self.grid[2] // 4

    def token_types(self, length):
        return [0] * self.start + [1] * self.count + [0] * (length - self.start - self.count)

    def positions(self, length):
        """The three position streams over real rows, and the offset from the next KV row."""
        _, h, w = self.grid
        rows, cols = h // 2, w // 2
        end = self.start + self.count
        delta = max(rows, cols) - self.count
        streams = torch.arange(length).repeat(3, 1)
        raster = torch.arange(self.count)
        streams[0, self.start : end] = self.start
        streams[1, self.start : end] = self.start + raster // cols
        streams[2, self.start : end] = self.start + raster % cols
        streams[:, end:] += delta
        return streams, delta

    def validate(self, config, tokens):
        """Check real pixel rows, both delimiters and the complete contiguous placeholder span."""
        t, h, w = self.grid
        if t != 1:
            raise NotImplementedError("Qwen3-VL supports one still image")
        if min(h, w) < 2 or h % 2 or w % 2:
            raise ValueError(f"invalid image_grid_thw {self.grid}")
        if self.pixels.shape != (h * w, 1536) or self.pixels.dtype != torch.bfloat16:
            raise ValueError(f"pixel_values must be bf16 [{h * w},1536]")
        start, end = self.start, self.start + self.count
        pad, left, right = (
            config[k] for k in ("image_token_id", "vision_start_token_id", "vision_end_token_id")
        )
        if config.get("video_token_id") in tokens:
            raise NotImplementedError("video is unsupported")
        if (
            not 0 < start < end < len(tokens)
            or tokens[start - 1] != left
            or tokens[end] != right
            or tokens.count(left) != 1
            or tokens.count(right) != 1
            or tokens.count(pad) != self.count
            or tokens[start:end] != [pad] * self.count
        ):
            raise ValueError("image grid and delimited image-token span do not agree")


def image_prompt(export, prompt, files, *, raw=False, thinking=False):
    """Render the export's template (or a raw wrapper) and expand its one image placeholder."""
    if export.model_type not in MODEL_TYPES:
        raise NotImplementedError(f"{export.model_type} does not support image input")
    if (
        export.model_type not in ("qwen3_vl", "qwen3_vl_text")
        and (
            not export.config.get("vision_config")
            or export.config.get("language_model_only") is True
            or (
                hasattr(export, "weight_map")
                and "model.visual.patch_embed.proj.weight" not in export.weight_map
            )
        )
    ):
        raise NotImplementedError(f"{export.model_type} export has no vision tower")
    if len(files) != 1:
        raise NotImplementedError("Qwen vision supports exactly one image")
    items = [{"type": "image"}, {"type": "text", "text": prompt}]
    text = (
        prompt
        if raw
        else generate.chat_prompt(export, [{"role": "user", "content": items}], thinking=thinking)
    )
    tokens = generate.tokenizer(export).encode(text, add_special_tokens=False).ids
    if "<|audio_pad|>" in text:
        raise NotImplementedError("video and audio inputs are unsupported")
    return image_prompt_from_ids(export, tokens, files[0])


def image_prompt_from_ids(export, tokens, path):
    """Read one still image and replace the wrapped pad in the caller's encoded prompt."""
    processor_file = export.root / "preprocessor_config.json"
    if processor_file.is_file():
        processor = json.loads(processor_file.read_text())
        for field, expected in {
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "size": {"shortest_edge": 65536, "longest_edge": 16777216},
            "image_mean": [0.5] * 3,
            "image_std": [0.5] * 3,
            "do_resize": True,
            "do_rescale": True,
            "do_normalize": True,
            "rescale_factor": 1 / 255,
            "resample": Image.Resampling.BICUBIC,
        }.items():
            if processor.get(field, expected) != expected:
                raise NotImplementedError(f"unsupported image processor {field}")
    path = Path(path)
    if path.suffix.lower() in VIDEO_SUFFIXES | AUDIO_SUFFIXES:
        raise NotImplementedError("video and audio inputs are unsupported")
    config = export.config
    pad = config["image_token_id"]
    if config.get("video_token_id") in tokens:
        raise NotImplementedError("video and audio inputs are unsupported")
    if tokens.count(config["vision_start_token_id"]) > 1 and tokens.count(pad) > 1:
        raise NotImplementedError("Qwen3-VL supports exactly one image")
    if tokens.count(pad) != 1:
        raise ValueError("expected one wrapped <|image_pad|> placeholder")
    with Image.open(path) as image:
        pixels, grid = patch_rows(image)
    request = ImagePrompt(pixels, grid, tokens.index(pad))
    expanded = tokens[: request.start] + [pad] * request.count + tokens[request.start + 1 :]
    request.validate(config, expanded)
    return expanded, request
