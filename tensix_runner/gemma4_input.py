# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Prepare still-image and audio inputs and expanded prompts for Gemma 4 multimodal exports."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import generate
from .qwen3_vl_input import AUDIO_SUFFIXES, VIDEO_SUFFIXES
from .whisper_audio import read_wav, resample

GEMMA4_TYPES = ("gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text")
SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)
AUDIO_RATE = 16000
AUDIO_MAX_SAMPLES = 480_000
AUDIO_PAD_MULTIPLE = 128
AUDIO_FRAME_LENGTH = 320
AUDIO_HOP_LENGTH = 160
AUDIO_MAX_TOKENS = 750


def aspect_ratio_preserving_size(height, width, patch_size, max_patches, pooling_kernel_size):
    """Largest (H, W) fitting within max_patches and divisible by pooling_kernel_size * patch_size."""
    if min(height, width) < 1:
        raise ValueError(f"invalid image size {width} x {height}")
    total_px = height * width
    target_px = max_patches * (patch_size**2)
    factor = math.sqrt(target_px / total_px)
    side_mult = pooling_kernel_size * patch_size
    target_h = math.floor((factor * height) / side_mult) * side_mult
    target_w = math.floor((factor * width) / side_mult) * side_mult
    if target_h == 0 and target_w == 0:
        raise ValueError(
            f"image {width} x {height} collapses to 0 x 0 under side multiple {side_mult}"
        )
    max_side = (max_patches // pooling_kernel_size**2) * side_mult
    if target_h == 0:
        target_h = side_mult
        target_w = min(math.floor(width / height) * side_mult, max_side)
    elif target_w == 0:
        target_w = side_mult
        target_h = min(math.floor(height / width) * side_mult, max_side)
    if target_h * target_w > target_px:
        raise ValueError(
            f"resized image {target_w} x {target_h} exceeds {max_patches} patches of {patch_size}"
        )
    return target_h, target_w


def gemma4_image_patches(image, *, patch_size=16, pooling_kernel_size=3, max_soft_tokens=280):
    """Convert to RGB, bicubic resize, rescale to [0, 1], and pack channel-last patches + (x, y)."""
    if getattr(image, "n_frames", 1) != 1:
        raise NotImplementedError("Gemma 4 vision supports one still image")
    if max_soft_tokens not in SUPPORTED_SOFT_TOKENS:
        raise ValueError(
            f"max_soft_tokens must be one of {SUPPORTED_SOFT_TOKENS}, got {max_soft_tokens}"
        )
    max_patches = max_soft_tokens * pooling_kernel_size**2
    rgb = image.convert("RGB")
    target_h, target_w = aspect_ratio_preserving_size(
        rgb.height, rgb.width, patch_size, max_patches, pooling_kernel_size
    )
    if (rgb.height, rgb.width) != (target_h, target_w):
        rgb = rgb.resize((target_w, target_h), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) * (1.0 / 255.0)
    ph, pw = target_h // patch_size, target_w // patch_size
    patches = (
        arr.reshape(ph, patch_size, pw, patch_size, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(ph * pw, patch_size * patch_size * 3)
    )
    grid_x, grid_y = np.meshgrid(np.arange(pw), np.arange(ph), indexing="xy")
    positions = np.stack([grid_x, grid_y], axis=-1).reshape(ph * pw, 2).astype(np.int32)
    return (
        torch.from_numpy(np.ascontiguousarray(patches)),
        torch.from_numpy(np.ascontiguousarray(positions)),
        (ph, pw),
    )


def audio_frame_counts(
    orig_samples, *, max_length=AUDIO_MAX_SAMPLES, pad_multiple=AUDIO_PAD_MULTIPLE
):
    """Return (padded_samples, mel_frames, valid_mel_frames, t2_frames, valid_t2) matching HF."""
    n = min(orig_samples, max_length)
    if n <= AUDIO_HOP_LENGTH:
        raise ValueError(
            f"Gemma 4 audio requires more than {AUDIO_HOP_LENGTH} samples at 16 kHz, got {n}"
        )
    padded_samples = ((n + pad_multiple - 1) // pad_multiple) * pad_multiple
    unfold_size = AUDIO_FRAME_LENGTH + 1
    pad_left = AUDIO_FRAME_LENGTH // 2
    mel_frames = (padded_samples + pad_left - unfold_size) // AUDIO_HOP_LENGTH + 1
    valid_mel_frames = (n + pad_left - unfold_size) // AUDIO_HOP_LENGTH + 1
    t = mel_frames
    valid = valid_mel_frames
    for _ in range(2):
        t = (t + 2 - 3) // 2 + 1
        valid = (valid + 1) // 2
    return padded_samples, mel_frames, valid_mel_frames, t, valid


def gemma4_audio_waveform(
    path,
    *,
    max_length=AUDIO_MAX_SAMPLES,
    pad_multiple=AUDIO_PAD_MULTIPLE,
    max_tokens=AUDIO_MAX_TOKENS,
):
    """Read a WAV, resample to 16 kHz, truncate to 30 s, and right-pad to a multiple of 128."""
    samples, rate = read_wav(path)
    resampled = resample(samples, rate)
    orig = min(len(resampled), max_length)
    padded_len, mel_frames, valid_mel, t2, valid_t2 = audio_frame_counts(
        orig, max_length=max_length, pad_multiple=pad_multiple
    )
    if valid_t2 > max_tokens:
        raise ValueError(
            f"audio produces {valid_t2} tokens, exceeding audio_seq_length {max_tokens}"
        )
    trimmed = np.ascontiguousarray(resampled[:orig], dtype=np.float32)
    if padded_len > orig:
        trimmed = np.pad(trimmed, ((0, padded_len - orig), (0, 0)), mode="constant")
    return trimmed, orig, mel_frames, valid_mel, t2, valid_t2


@dataclass(frozen=True)
class Gemma4ImagePrompt:
    """Real image patches, 2D patch coordinates, patch grid and expanded placeholder span."""

    pixels: torch.Tensor
    positions: torch.Tensor
    grid: tuple[int, int]
    pool_k: int
    start: int

    @property
    def count(self):
        return (self.grid[0] // self.pool_k) * (self.grid[1] // self.pool_k)

    def validate(self, config, tokens):
        ph, pw = self.grid
        if ph < self.pool_k or pw < self.pool_k or ph % self.pool_k or pw % self.pool_k:
            raise ValueError(f"invalid Gemma 4 patch grid {self.grid} for pool {self.pool_k}")
        n = ph * pw
        vc = config.get("vision_config") or {}
        p = vc.get("patch_size", 16)
        if self.pixels.shape != (n, 3 * p * p):
            raise ValueError(f"Gemma 4 pixel_values must be [{n}, {3 * p * p}]")
        if self.positions.shape != (n, 2):
            raise ValueError(f"Gemma 4 pixel_position_ids must be [{n}, 2]")
        start, end = self.start, self.start + self.count
        boi = config["boi_token_id"]
        eoi = config["eoi_token_id"]
        img = config["image_token_id"]
        if config.get("video_token_id") in tokens:
            raise NotImplementedError("video is unsupported")
        if (
            not 0 < start < end < len(tokens)
            or tokens[start - 1] != boi
            or tokens[end] != eoi
            or tokens.count(boi) != 1
            or tokens.count(eoi) != 1
            or tokens.count(img) != self.count
            or tokens[start:end] != [img] * self.count
        ):
            raise ValueError("Gemma 4 image grid and delimited image-token span do not agree")


@dataclass(frozen=True)
class Gemma4AudioPrompt:
    """Resampled 16 kHz padded waveform, mel/subsampled counts and expanded audio span."""

    waveform: np.ndarray
    orig_samples: int
    mel_frames: int
    valid_mel_frames: int
    t2_frames: int
    count: int
    start: int

    def validate(self, config, tokens):
        if self.waveform.ndim != 2 or self.waveform.shape[0] < self.orig_samples:
            raise ValueError("Gemma 4 audio waveform must be 2D [samples, channels]")
        if self.count < 1 or self.count > self.t2_frames:
            raise ValueError(f"invalid Gemma 4 audio token count {self.count}")
        start, end = self.start, self.start + self.count
        boa = config["boa_token_id"]
        eoa = config["eoa_token_id"]
        aud = config["audio_token_id"]
        if (
            not 0 < start < end < len(tokens)
            or tokens[start - 1] != boa
            or tokens[end] != eoa
            or tokens.count(boa) != 1
            or tokens.count(eoa) != 1
            or tokens.count(aud) != self.count
            or tokens[start:end] != [aud] * self.count
        ):
            raise ValueError("Gemma 4 audio duration and delimited audio-token span do not agree")


def _processor_settings(export):
    """Read image and audio processor parameters from processor_config.json / config.json."""
    proc_file = Path(export.root) / "processor_config.json"
    proc = json.loads(proc_file.read_text()) if proc_file.is_file() else {}
    ip = proc.get("image_processor") or {}
    fe = proc.get("feature_extractor") or {}
    vc = export.config.get("vision_config") or {}
    patch_size = int(ip.get("patch_size", vc.get("patch_size", 16)))
    pool_k = int(ip.get("pooling_kernel_size", vc.get("pooling_kernel_size", 3)))
    max_soft = int(
        ip.get(
            "max_soft_tokens",
            proc.get("image_seq_length", vc.get("default_output_length", 280)),
        )
    )
    audio_seq_length = int(proc.get("audio_seq_length", AUDIO_MAX_TOKENS))
    if fe:
        for key, expected in (
            ("sampling_rate", AUDIO_RATE),
            ("feature_size", 128),
            ("frame_length", AUDIO_FRAME_LENGTH),
            ("hop_length", AUDIO_HOP_LENGTH),
            ("fft_length", 512),
            ("preemphasis", 0.0),
            ("mel_floor", 0.001),
            ("min_frequency", 0.0),
            ("max_frequency", 8000.0),
        ):
            val = fe.get(key, expected)
            if val != expected:
                raise NotImplementedError(
                    f"unsupported Gemma 4 audio feature extractor {key}={val!r}"
                )
        if fe.get("per_bin_mean") is not None or fe.get("per_bin_stddev") is not None:
            raise NotImplementedError("Gemma 4 audio per-bin normalization is unsupported")
    return patch_size, pool_k, max_soft, audio_seq_length


def _has_vision(export):
    if not export.config.get("vision_config"):
        return False
    if hasattr(export, "weight_map"):
        return "model.vision_tower.patch_embedder.input_proj.weight" in export.weight_map
    return True


def _has_audio(export):
    if not export.config.get("audio_config"):
        return False
    if hasattr(export, "weight_map"):
        return "model.audio_tower.subsample_conv_projection.layer0.conv.weight" in export.weight_map
    return True


def _expand_span(tokens, token_id, start_id, end_id, count, label):
    """Expand one bare or delimited placeholder token into [start_id] + [token_id]*count + [end_id]."""
    if tokens.count(token_id) != 1:
        raise ValueError(f"expected one {label} placeholder token")
    idx = tokens.index(token_id)
    wrapped = (
        idx > 0
        and idx + 1 < len(tokens)
        and tokens[idx - 1] == start_id
        and tokens[idx + 1] == end_id
    )
    if wrapped:
        expanded = tokens[:idx] + [token_id] * count + tokens[idx + 1 :]
        return expanded, idx
    expanded = tokens[:idx] + [start_id] + [token_id] * count + [end_id] + tokens[idx + 1 :]
    return expanded, idx + 1


def gemma4_multimodal_prompt(export, prompt, images=(), audios=(), *, raw=False, thinking=False):
    """Render Gemma 4's chat template (or raw text) and expand image and/or audio placeholders."""
    if export.model_type not in GEMMA4_TYPES:
        raise NotImplementedError(f"{export.model_type} is not a Gemma 4 export")
    images = tuple(images or ())
    audios = tuple(audios or ())
    if not images and not audios:
        raise ValueError("expected at least one image or audio input")
    if len(images) > 1:
        raise NotImplementedError("Gemma 4 vision supports at most one image")
    if len(audios) > 1:
        raise NotImplementedError("Gemma 4 audio supports at most one audio clip")
    if images and not _has_vision(export):
        raise NotImplementedError(f"{export.model_type} export has no vision tower")
    if audios and not _has_audio(export):
        raise NotImplementedError(f"{export.model_type} export has no audio tower")

    items = []
    if images:
        items.append({"type": "image"})
    if audios:
        items.append({"type": "audio"})
    items.append({"type": "text", "text": prompt})
    text = (
        prompt
        if raw
        else generate.chat_prompt(export, [{"role": "user", "content": items}], thinking=thinking)
    )
    tokens = generate.tokenizer(export).encode(text, add_special_tokens=False).ids
    return gemma4_multimodal_from_ids(
        export,
        tokens,
        image_path=images[0] if images else None,
        audio_path=audios[0] if audios else None,
    )


def gemma4_multimodal_from_ids(export, tokens, *, image_path=None, audio_path=None):
    """Read image and/or audio files and expand their placeholder tokens in the encoded prompt."""
    if export.model_type not in GEMMA4_TYPES:
        raise NotImplementedError(f"{export.model_type} is not a Gemma 4 export")
    if image_path is None and audio_path is None:
        raise ValueError("expected at least one of image_path or audio_path")
    config = export.config
    if config.get("video_token_id") in tokens:
        raise NotImplementedError("video inputs are unsupported")
    patch_size, pool_k, max_soft, audio_seq_length = _processor_settings(export)

    expanded = list(tokens)
    img_data = None
    aud_data = None

    if image_path is not None:
        if not _has_vision(export):
            raise NotImplementedError(f"{export.model_type} export has no vision tower")
        path = Path(image_path)
        if path.suffix.lower() in VIDEO_SUFFIXES | AUDIO_SUFFIXES:
            raise NotImplementedError("image input cannot be a video or audio file")
        with Image.open(path) as img:
            pixels, positions, grid = gemma4_image_patches(
                img,
                patch_size=patch_size,
                pooling_kernel_size=pool_k,
                max_soft_tokens=max_soft,
            )
        img_count = (grid[0] // pool_k) * (grid[1] // pool_k)
        expanded, _ = _expand_span(
            expanded,
            config["image_token_id"],
            config["boi_token_id"],
            config["eoi_token_id"],
            img_count,
            "<|image|>",
        )
        img_data = (pixels, positions, grid)

    if audio_path is not None:
        if not _has_audio(export):
            raise NotImplementedError(f"{export.model_type} export has no audio tower")
        path = Path(audio_path)
        if path.suffix.lower() in VIDEO_SUFFIXES:
            raise NotImplementedError("video inputs are unsupported")
        waveform, orig, mel_frames, valid_mel, t2, valid_t2 = gemma4_audio_waveform(
            path, max_tokens=audio_seq_length
        )
        expanded, _ = _expand_span(
            expanded,
            config["audio_token_id"],
            config["boa_token_id"],
            config["eoa_token_id"],
            valid_t2,
            "<|audio|>",
        )
        aud_data = (waveform, orig, mel_frames, valid_mel, t2, valid_t2)

    image_req = None
    if img_data is not None:
        pixels, positions, grid = img_data
        img_start = expanded.index(config["image_token_id"])
        image_req = Gemma4ImagePrompt(pixels, positions, grid, pool_k, img_start)
        image_req.validate(config, expanded)

    audio_req = None
    if aud_data is not None:
        waveform, orig, mel_frames, valid_mel, t2, valid_t2 = aud_data
        aud_start = expanded.index(config["audio_token_id"])
        audio_req = Gemma4AudioPrompt(
            waveform, orig, mel_frames, valid_mel, t2, valid_t2, aud_start
        )
        audio_req.validate(config, expanded)

    return expanded, image_req, audio_req
