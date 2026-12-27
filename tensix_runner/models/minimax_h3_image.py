# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""MiniMax-H3-Image pruned DiT (rank-8 curve AdaLN + 6-step PDD) and 24L ViT VAE on Tensix.

Supports native `tensix-bfp-tiles` v1 exports (`bfp8/` and `bfp4-mixed/` from
`Xylolabs/MiniMax-H3-Image-Tenstorrent-Tensix`) via bounded streaming through `Export.get`,
executing either on a Tenstorrent device (`ttnn`, imported lazily) or in a pure PyTorch
reference mode on the host.
"""

from __future__ import annotations

import gc
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from ..export import FORMATS, Export, ExportError
from ..host_memory import safe_open

MODEL_TYPES = ("minimax_h3_image_pruned_dit", "minimax_h3_image")
MAT_PROJS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
TILE = 32
TILE_BYTES = {"bfp4": 576, "bfp8": 1088, "bf16": 2048, "fp32": 4096}
BLACKHOLE_P300C_DRAM_GIB = 32.0
BFP8_BUDGET_CEILING_GIB = 22.0
BFP4_MIXED_BUDGET_CEILING_GIB = 20.3

PDD_SIGMAS = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)
DEFAULT_LATENT_MEAN = (0.0,) * 24
DEFAULT_LATENT_STD = (1.0,) * 24


def pad_to_tile(n: int, tile: int = TILE) -> int:
    """Round a positive extent up to a multiple of `tile` (32)."""
    return ((n + tile - 1) // tile) * tile


@dataclass(frozen=True)
class MiniMaxH3ImageConfig:
    """Validated configuration for the pruned MiniMax-H3-Image DiT."""

    hidden_size: int = 5376
    num_heads: int = 56
    num_kv_heads: int = 56
    head_dim: int = 128
    ffn_dim: int = 14336
    num_layers: int = 50
    num_refiner_layers: int = 2
    text_dim: int = 5120
    latent_channels: int = 24
    patch_size: int = 2
    adaln_rank: int = 8
    adaln_grid_size: int = 1025
    pdd_steps: int = 6
    pdd_sigmas: tuple[float, ...] = PDD_SIGMAS
    rope_inv_freq_len: int = 16
    eps: float = 1e-5
    qkv_layout: str = "contiguous_qkv"
    precision_recipe: str = "bfp8"
    source_model: str = "MiniMaxAI/MiniMax-H3-Image"
    source_revision: str = ""

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.hidden_size % TILE != 0:
            raise ValueError(f"hidden_size must be a positive multiple of {TILE}")
        if self.num_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError("num_heads and num_kv_heads must be positive")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads "
                f"({self.num_kv_heads})"
            )
        if self.head_dim <= 0 or self.head_dim % TILE != 0:
            raise ValueError(f"head_dim must be a positive multiple of {TILE}")
        if self.ffn_dim <= 0 or self.ffn_dim % TILE != 0:
            raise ValueError(f"ffn_dim must be a positive multiple of {TILE}")
        if self.num_layers <= 0 or self.num_refiner_layers < 0:
            raise ValueError("num_layers must be positive and num_refiner_layers nonnegative")
        if self.adaln_rank <= 0 or self.adaln_grid_size < 2:
            raise ValueError("adaln_rank must be positive and adaln_grid_size >= 2")
        if self.pdd_steps <= 0 or len(self.pdd_sigmas) != self.pdd_steps + 1:
            raise ValueError("len(pdd_sigmas) must equal pdd_steps + 1")
        if self.rotary_dim > self.head_dim:
            raise ValueError(
                f"3D rotary_dim ({self.rotary_dim}) exceeds head_dim ({self.head_dim})"
            )
        if self.qkv_layout != "contiguous_qkv":
            raise ValueError(f"unsupported qkv_layout {self.qkv_layout!r}")

    @property
    def inner_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def qkv_dim(self) -> int:
        return self.inner_dim + 2 * self.kv_dim

    @property
    def patch_dim(self) -> int:
        return self.latent_channels * self.patch_size * self.patch_size

    @property
    def rotary_half(self) -> int:
        return 3 * self.rope_inv_freq_len

    @property
    def rotary_dim(self) -> int:
        return 2 * self.rotary_half

    @property
    def expected_packed_count(self) -> int:
        return 4 * (self.num_layers + self.num_refiner_layers)

    @property
    def expected_tensor_count(self) -> int:
        # 12 non-block tensors + 8 per refiner block + 10 per main block (528 for 50+2).
        return 12 + 8 * self.num_refiner_layers + 10 * self.num_layers

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> MiniMaxH3ImageConfig:
        mt = cfg.get("model_type")
        if mt not in MODEL_TYPES:
            raise ExportError(f"expected model_type in {MODEL_TYPES}, got {mt!r}")
        num_heads = int(cfg.get("num_heads", 56))
        head_dim = int(cfg.get("head_dim", 128))
        default_inv = 16 if head_dim >= 128 else max(2, head_dim // 8)
        sigmas_raw = cfg.get("pdd_sigmas", PDD_SIGMAS)
        return cls(
            hidden_size=int(cfg.get("hidden_size", 5376)),
            num_heads=num_heads,
            num_kv_heads=int(cfg.get("num_kv_heads", num_heads)),
            head_dim=head_dim,
            ffn_dim=int(cfg.get("ffn_dim", 14336)),
            num_layers=int(cfg.get("num_layers", 50)),
            num_refiner_layers=int(cfg.get("num_refiner_layers", 2)),
            text_dim=int(cfg.get("text_dim", 5120)),
            latent_channels=int(cfg.get("latent_channels", 24)),
            patch_size=int(cfg.get("patch_size", 2)),
            adaln_rank=int(cfg.get("adaln_rank", 8)),
            adaln_grid_size=int(cfg.get("adaln_grid_size", 1025)),
            pdd_steps=int(cfg.get("pdd_steps", len(sigmas_raw) - 1)),
            pdd_sigmas=tuple(float(v) for v in sigmas_raw),
            rope_inv_freq_len=int(cfg.get("rope_inv_freq_len", default_inv)),
            eps=float(cfg.get("eps", 1e-5)),
            qkv_layout=str(cfg.get("qkv_layout", "contiguous_qkv")),
            precision_recipe=str(cfg.get("precision_recipe", "bfp8")),
            source_model=str(cfg.get("source_model", "MiniMaxAI/MiniMax-H3-Image")),
            source_revision=str(cfg.get("source_revision", "")),
        )


def tensor_name_for(kind: str, layer_idx: int, proj: str) -> str:
    """Resolve the checkpoint weight key for a block or token_refiner linear projection."""
    return f"{kind}.{layer_idx}.{proj}.weight"


def parse_manifest_formats(
    manifest: dict[str, Any],
    records: dict[str, dict[str, Any]] | None = None,
) -> dict[tuple[str, int, str], str]:
    """Parse MiniMax-H3-Image `quant4.json` formats and verify consistency with `tensix_pack.json`.

    Supports both `"0".."49"` main blocks and `"token_refiner.0".."1"` refiner blocks, with
    entries encoded as either `{"format": "bfp8"}` or `"bfp8"`.
    """
    layers = manifest.get("layers")
    if not isinstance(layers, dict) or not layers:
        raise ExportError("MiniMax-H3-Image quant4.json requires a non-empty 'layers' object")
    out: dict[tuple[str, int, str], str] = {}
    for layer_key, projs in layers.items():
        if not isinstance(projs, dict) or not projs:
            raise ExportError(f"MiniMax-H3-Image quant4.json: invalid layer entry {layer_key!r}")
        if layer_key.isdecimal():
            kind, idx = "blocks", int(layer_key)
        elif (
            layer_key.startswith("token_refiner.")
            and layer_key.removeprefix("token_refiner.").isdecimal()
        ):
            kind = "token_refiner.blocks"
            idx = int(layer_key.removeprefix("token_refiner."))
        else:
            raise ExportError(f"MiniMax-H3-Image quant4.json: unrecognized layer key {layer_key!r}")
        for proj_raw, info in projs.items():
            proj = proj_raw.removesuffix(".weight")
            if proj not in MAT_PROJS:
                raise ExportError(
                    f"MiniMax-H3-Image quant4.json {layer_key}: unknown projection {proj_raw!r}"
                )
            fmt = info.get("format") if isinstance(info, dict) else info
            if fmt not in FORMATS:
                raise ExportError(
                    f"MiniMax-H3-Image quant4.json {layer_key}.{proj}: invalid format {fmt!r}"
                )
            key = (kind, idx, proj)
            if key in out:
                raise ExportError(f"MiniMax-H3-Image quant4.json: duplicate entry {key!r}")
            out[key] = fmt

    if records is not None:
        expected_names = {tensor_name_for(k, i, p): fmt for (k, i, p), fmt in out.items()}
        for name, rec in records.items():
            if name not in expected_names:
                raise ExportError(
                    f"tensix_pack.json lists {name!r}, which is absent from quant4.json"
                )
            if rec.get("format") != expected_names[name]:
                raise ExportError(
                    f"{name}: tensix_pack.json ({rec.get('format')!r}) disagrees with "
                    f"quant4.json ({expected_names[name]!r})"
                )
    return out


def expected_tensor_shapes(cfg: MiniMaxH3ImageConfig) -> dict[str, tuple[int, ...]]:
    """Return exact logical tensor shapes for every tensor in a pruned DiT checkpoint."""
    h = cfg.hidden_size
    shapes: dict[str, tuple[int, ...]] = {
        "adaln_t_table": (cfg.adaln_grid_size, cfg.adaln_rank),
        "condition_proj.weight": (h, cfg.text_dim),
        "condition_proj.bias": (h,),
        "video_patch_proj.weight": (h, cfg.patch_dim),
        "video_patch_proj.bias": (h,),
        "rope.inv_freq": (cfg.rope_inv_freq_len,),
        "token_refiner.final_norm.weight": (h,),
        "final_layer.adaln_proj.linear.weight": (2 * h, cfg.adaln_rank),
        "final_layer.adaln_proj.linear.bias": (2 * h,),
        "final_layer.norm.weight": (h,),
        "final_layer.video_out.weight": (cfg.pdd_steps * cfg.patch_dim, h),
        "final_layer.video_out.bias": (cfg.pdd_steps * cfg.patch_dim,),
    }
    for i in range(cfg.num_refiner_layers):
        p = f"token_refiner.blocks.{i}"
        shapes[f"{p}.norm1.weight"] = (h,)
        shapes[f"{p}.norm2.weight"] = (h,)
        shapes[f"{p}.attn.q_norm.weight"] = (cfg.head_dim,)
        shapes[f"{p}.attn.k_norm.weight"] = (cfg.head_dim,)
        shapes[f"{p}.attn.qkv_proj.weight"] = (cfg.qkv_dim, h)
        shapes[f"{p}.attn.out_proj.weight"] = (h, cfg.inner_dim)
        shapes[f"{p}.mlp.fc1.weight"] = (2 * cfg.ffn_dim, h)
        shapes[f"{p}.mlp.fc2.weight"] = (h, cfg.ffn_dim)
    for i in range(cfg.num_layers):
        p = f"blocks.{i}"
        shapes[f"{p}.norm1.weight"] = (h,)
        shapes[f"{p}.norm2.weight"] = (h,)
        shapes[f"{p}.attn.q_norm.weight"] = (cfg.head_dim,)
        shapes[f"{p}.attn.k_norm.weight"] = (cfg.head_dim,)
        shapes[f"{p}.attn.qkv_proj.weight"] = (cfg.qkv_dim, h)
        shapes[f"{p}.attn.out_proj.weight"] = (h, cfg.inner_dim)
        shapes[f"{p}.mlp.fc1.weight"] = (2 * cfg.ffn_dim, h)
        shapes[f"{p}.mlp.fc2.weight"] = (h, cfg.ffn_dim)
        shapes[f"{p}.adaln_proj.linear.weight"] = (18 * h, cfg.adaln_rank)
        shapes[f"{p}.adaln_proj.linear.bias"] = (18 * h,)
    return shapes


def validate_export_layout(export: Export) -> MiniMaxH3ImageConfig:
    """Validate config, quant4.json, tensix_pack.json, and all logical tensor names/shapes."""
    cfg = MiniMaxH3ImageConfig.from_dict(export.config)
    formats = getattr(export, "minimax_formats", None)
    if formats is None:
        formats = parse_manifest_formats(export.manifest, export.records)
    want_shapes = expected_tensor_shapes(cfg)
    missing = sorted(set(want_shapes) - set(export.weight_map))
    if missing:
        raise ExportError(f"{export.root}: missing {len(missing)} tensors (first: {missing[0]!r})")
    for name, want in want_shapes.items():
        got = tuple(export.shape(name))
        if got != want:
            raise ExportError(f"{export.root}: {name} shape {got} != expected {want}")
    if len(formats) != cfg.expected_packed_count:
        raise ExportError(
            f"{export.root}: quant4.json declares {len(formats)} matrices, "
            f"expected {cfg.expected_packed_count}"
        )
    return cfg


# --- Single-chip Blackhole p300c DRAM budget calculator ------------------------------------------


@dataclass(frozen=True)
class DramBudget:
    """Single-chip Blackhole p300c DRAM breakdown for MiniMax-H3-Image."""

    variant: str
    height: int
    width: int
    text_len: int
    packed_weight_bytes: int
    unpacked_weight_bytes: int
    device_adaln_pad_bytes: int
    activation_bytes: int
    vae_tiled_bytes: int
    text_encoder_peak_bytes: int
    device_dram_gib: float = BLACKHOLE_P300C_DRAM_GIB

    @property
    def total_dit_bytes(self) -> int:
        return (
            self.packed_weight_bytes
            + self.unpacked_weight_bytes
            + self.device_adaln_pad_bytes
            + self.activation_bytes
        )

    @property
    def total_dit_gib(self) -> float:
        return self.total_dit_bytes / (1024**3)

    @property
    def weight_gib(self) -> float:
        return (self.packed_weight_bytes + self.unpacked_weight_bytes) / (1024**3)

    @property
    def activation_gib(self) -> float:
        return self.activation_bytes / (1024**3)

    @property
    def vae_tiled_gib(self) -> float:
        return self.vae_tiled_bytes / (1024**3)

    @property
    def text_encoder_peak_gib(self) -> float:
        return self.text_encoder_peak_bytes / (1024**3)

    @property
    def ceiling_gib(self) -> float:
        return (
            BFP4_MIXED_BUDGET_CEILING_GIB
            if self.variant == "bfp4-mixed"
            else BFP8_BUDGET_CEILING_GIB
        )

    @property
    def fits_target_budget(self) -> bool:
        return self.total_dit_gib <= self.ceiling_gib

    @property
    def fits_single_chip(self) -> bool:
        return (
            self.total_dit_gib <= self.device_dram_gib
            and self.vae_tiled_gib <= self.device_dram_gib
            and self.text_encoder_peak_gib <= self.device_dram_gib
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "height": self.height,
            "width": self.width,
            "text_len": self.text_len,
            "packed_weight_gib": round(self.packed_weight_bytes / (1024**3), 4),
            "unpacked_weight_gib": round(self.unpacked_weight_bytes / (1024**3), 4),
            "device_adaln_pad_gib": round(self.device_adaln_pad_bytes / (1024**3), 4),
            "weight_total_gib": round(self.weight_gib, 4),
            "activation_gib": round(self.activation_gib, 4),
            "dit_total_gib": round(self.total_dit_gib, 4),
            "target_ceiling_gib": self.ceiling_gib,
            "fits_target_budget": self.fits_target_budget,
            "vae_tiled_gib": round(self.vae_tiled_gib, 4),
            "text_encoder_peak_gib": round(self.text_encoder_peak_gib, 4),
            "device_dram_gib": self.device_dram_gib,
            "fits_single_chip": self.fits_single_chip,
        }


def _matrix_tile_bytes(out_dim: int, in_dim: int, fmt: str) -> int:
    tiles = (pad_to_tile(in_dim) // TILE) * (pad_to_tile(out_dim) // TILE)
    return tiles * TILE_BYTES[fmt]


def estimate_dram_budget(
    cfg: MiniMaxH3ImageConfig,
    *,
    variant: str | None = None,
    height: int = 1024,
    width: int = 1024,
    text_len: int = 128,
    formats: dict[tuple[str, int, str], str] | None = None,
    device_dram_gib: float = BLACKHOLE_P300C_DRAM_GIB,
) -> DramBudget:
    """Compute single-chip Blackhole p300c DRAM footprint for DiT, VAE, and streamed TE."""
    if height <= 0 or width <= 0 or height % 32 != 0 or width % 32 != 0:
        raise ValueError(f"height ({height}) and width ({width}) must be positive multiples of 32")
    if text_len <= 0:
        raise ValueError("text_len must be positive")
    recipe = variant or cfg.precision_recipe
    if formats is None:
        formats = {}
        for i in range(cfg.num_refiner_layers):
            for proj in MAT_PROJS:
                formats[("token_refiner.blocks", i, proj)] = "bfp8"
        for i in range(cfg.num_layers):
            for proj in MAT_PROJS:
                fmt = "bfp4" if (recipe == "bfp4-mixed" and proj == "mlp.fc2") else "bfp8"
                formats[("blocks", i, proj)] = fmt

    proj_dims = {
        "attn.qkv_proj": (cfg.qkv_dim, cfg.hidden_size),
        "attn.out_proj": (cfg.hidden_size, cfg.inner_dim),
        "mlp.fc1": (2 * cfg.ffn_dim, cfg.hidden_size),
        "mlp.fc2": (cfg.hidden_size, cfg.ffn_dim),
    }
    packed_bytes = sum(
        _matrix_tile_bytes(*proj_dims[proj], fmt) for (_kind, _idx, proj), fmt in formats.items()
    )

    # Unpacked tensors stored on device: F32 for patch/video_out/table/rope, F16/BF16 for others.
    h = cfg.hidden_size
    unpacked_bytes = 0
    unpacked_bytes += cfg.adaln_grid_size * cfg.adaln_rank * 4  # adaln_t_table F32
    unpacked_bytes += (h * cfg.text_dim + h) * 2  # condition_proj BF16
    unpacked_bytes += (h * cfg.patch_dim + h) * 4  # video_patch_proj F32
    unpacked_bytes += cfg.rope_inv_freq_len * 4  # rope.inv_freq F32
    unpacked_bytes += h * 2  # token_refiner.final_norm BF16
    unpacked_bytes += 2 * h * cfg.adaln_rank * 2 + 2 * h * 2  # final_layer.adaln_proj F16/BF16
    unpacked_bytes += h * 2  # final_layer.norm BF16
    unpacked_bytes += (cfg.pdd_steps * cfg.patch_dim * h + cfg.pdd_steps * cfg.patch_dim) * 4
    unpacked_bytes += cfg.num_refiner_layers * (2 * h + 2 * cfg.head_dim) * 2
    unpacked_bytes += cfg.num_layers * (
        (2 * h + 2 * cfg.head_dim) * 2 + 18 * h * cfg.adaln_rank * 2 + 18 * h * 2
    )

    # Runtime activations for sequence S = pad32(text_len + (H/32)*(W/32)):
    # residual stream + norm + QKV/MLP workspace + RoPE cos/sin + SDPA + AdaLN modulation buffers.
    n_img = (height // 32) * (width // 32)
    seq_pad = pad_to_tile(text_len + n_img)
    seq_bytes = seq_pad * h * 2  # one [S, H] BF16 stream
    mlp_bytes = seq_pad * (2 * cfg.ffn_dim) * 2  # peak FC1 [S, 2*ffn_dim]
    qkv_bytes = seq_pad * cfg.qkv_dim * 2  # peak QKV [S, qkv_dim]
    rope_bytes = seq_pad * cfg.rotary_dim * 2 * 2  # cos + sin BF16
    # Peak transient is max(attention workspace, MLP workspace) + 3 residual/norm streams + masks.
    mask_bytes = seq_pad * seq_pad * 2 if (text_len + n_img) % TILE != 0 else 0
    adaln_scratch = 18 * h * 4  # FP32 modulation vectors for active block
    activation_bytes = (
        3 * seq_bytes + max(qkv_bytes + mask_bytes, mlp_bytes) + rope_bytes + adaln_scratch
    )

    # On-device FP32 tile-padding delta for rank-k AdaLN weights (rank -> pad_to_tile(rank)).
    rank_pad = pad_to_tile(cfg.adaln_rank)
    adaln_pad_per_row = rank_pad * 4 - cfg.adaln_rank * 2
    device_adaln_pad_bytes = (cfg.num_layers * 18 * h + 2 * h) * adaln_pad_per_row

    # 24L ViT VAE decoder (FP32 weights ~1.50 GiB + 1 active 256px tile ~0.23 GiB).
    vae_tiled_bytes = int(1.73 * (1024**3))
    # 50-layer streamed Qwen3-VL-32B text encoder peak (embedding join ~2.96 GiB, 0 KV).
    text_encoder_peak_bytes = int(2.96 * (1024**3))

    return DramBudget(
        variant=recipe,
        height=height,
        width=width,
        text_len=text_len,
        packed_weight_bytes=packed_bytes,
        unpacked_weight_bytes=unpacked_bytes,
        device_adaln_pad_bytes=device_adaln_pad_bytes,
        activation_bytes=activation_bytes,
        vae_tiled_bytes=vae_tiled_bytes,
        text_encoder_peak_bytes=text_encoder_peak_bytes,
        device_dram_gib=device_dram_gib,
    )


# --- Pure PyTorch math primitives ----------------------------------------------------------------


def rms_norm_torch(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-5) -> torch.Tensor:
    """FP32-accumulated RMSNorm returning `x.dtype`."""
    orig = x.dtype
    xf = x.float()
    r = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        r = r * weight.float()
    return r.to(orig)


def patchify_image(latent: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    """Convert `[1, C, H_lat, W_lat]` latent to `[ph * pw, C * patch_size * patch_size]`."""
    b, c, h, w = latent.shape
    if b != 1 or h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(
            f"latent shape {tuple(latent.shape)} requires batch=1 and H, W divisible by {patch_size}"
        )
    ph, pw = h // patch_size, w // patch_size
    x = latent.reshape(1, c, 1, 1, ph, patch_size, pw, patch_size)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(ph * pw, c * patch_size * patch_size)


def unpatchify_image(
    rows: torch.Tensor,
    ph: int,
    pw: int,
    latent_channels: int = 24,
    patch_size: int = 2,
) -> torch.Tensor:
    """Convert `[ph * pw, C * patch_size * patch_size]` back to `[1, C, ph * p, pw * p]`."""
    x = rows.reshape(1, 1, ph, pw, latent_channels, 1, patch_size, patch_size)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(1, latent_channels, ph * patch_size, pw * patch_size)


def build_t2i_positions(text_len: int, lat_h: int, lat_w: int, patch_size: int = 2) -> torch.Tensor:
    """Build `[text_len + ph * pw, 3]` float64 `(t, h, w)` coordinates for T2I DiT 3D RoPE."""
    g_text = torch.zeros(text_len, 3, dtype=torch.float64)
    g_text[:, 0] = torch.arange(text_len, dtype=torch.float64)

    area = math.sqrt(lat_h * lat_w)
    ph, pw = lat_h // patch_size, lat_w // patch_size
    rh, rw = lat_h / area, lat_w / area
    hs = (torch.arange(ph, dtype=torch.float64) * (rh / ph) + (1.0 - rh) / 2.0) * 32.0
    ws = (torch.arange(pw, dtype=torch.float64) * (rw / pw) + (1.0 - rw) / 2.0) * 32.0
    hh, ww = torch.meshgrid(hs, ws, indexing="ij")
    g_img = torch.empty(ph * pw, 3, dtype=torch.float64)
    g_img[:, 0] = float(text_len)
    g_img[:, 1] = hh.reshape(-1)
    g_img[:, 2] = ww.reshape(-1)
    return torch.cat([g_text, g_img], dim=0)


def build_dit_rope(
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(cos_half, sin_half)` each `[S, 3 * len(inv_freq)]` in float32."""
    pos = position_ids.to(dtype=torch.float32, device=device)
    inv = inv_freq.to(dtype=torch.float32, device=device)
    per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
    half = torch.cat(per_axis.unbind(dim=1), dim=-1)
    return torch.cos(half), torch.sin(half)


def apply_dit_rope(x: torch.Tensor, cos_h: torch.Tensor, sin_h: torch.Tensor) -> torch.Tensor:
    """Apply partial split-half 3D RoPE on `x [S, H, D]` (first `2 * cos_h.shape[-1]` dims)."""
    orig = x.dtype
    xf = x.float()
    half = cos_h.shape[-1]
    rot = 2 * half
    c = cos_h[:, None, :]
    s = sin_h[:, None, :]
    x1 = xf[..., :half]
    x2 = xf[..., half:rot]
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    if rot < xf.shape[-1]:
        return torch.cat([y1, y2, xf[..., rot:]], dim=-1).to(orig)
    return torch.cat([y1, y2], dim=-1).to(orig)


def derive_adaln_curve_svd(
    e_grid: torch.Tensor, rank: int = 8
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Factorize timestep embedding curve `E [G, D]` into rank-k table `[G, k]` and basis `[D, k]`.

    Returns `(adaln_t_table, v_basis, residual_energy_ratio)`.
    """
    if e_grid.ndim != 2 or rank <= 0 or rank > min(e_grid.shape):
        raise ValueError(f"invalid rank {rank} for grid shape {tuple(e_grid.shape)}")
    u, s, vh = torch.linalg.svd(e_grid.double(), full_matrices=False)
    v_basis = vh[:rank, :].T.float().contiguous()
    table = (u[:, :rank] * s[:rank]).float().contiguous()
    denom = s.square().sum().clamp(min=1e-30)
    resid = float((s[rank:].square().sum() / denom).sqrt().item()) if rank < s.numel() else 0.0
    return table, v_basis, resid


def eval_adaln_t_curve(adaln_t_table: torch.Tensor, t_val: float) -> torch.Tensor:
    """Linearly interpolate `[grid, rank]` curve table at `t_val` in `[0, 1]` -> `[1, rank]` F32."""
    table = adaln_t_table.float()
    t_clamped = max(0.0, min(1.0, float(t_val)))
    pos = t_clamped * (table.shape[0] - 1)
    i0 = min(int(math.floor(pos)), table.shape[0] - 2)  # noqa: RUF046
    frac = pos - i0
    return (table[i0] * (1.0 - frac) + table[i0 + 1] * frac).unsqueeze(0)


def pdd_head_weights(
    sigma: float, sigma_next: float, sigmas: tuple[float, ...] = PDD_SIGMAS
) -> tuple[float, ...]:
    """Compute 6-step PDD head blend weights matching the delta-encoded `video_out` contract."""
    n_heads = len(sigmas) - 1

    def nearest(value: float) -> int:
        return min(range(len(sigmas)), key=lambda i: abs(sigmas[i] - value))

    start = min(nearest(sigma), len(sigmas) - 2)
    stop = max(nearest(sigma_next), start + 1)
    denom = sigmas[start] - sigmas[stop]
    weights = [0.0] * n_heads
    if denom <= 0.0:
        weights[start] = 1.0
        return tuple(weights)
    for i in range(start, stop):
        weights[i] = (sigmas[i] - sigmas[i + 1]) / denom
    return tuple(weights)


def resolve_pdd_head(
    video_out_w: torch.Tensor,
    video_out_b: torch.Tensor,
    *,
    step_idx: int | None = None,
    head_weights: tuple[float, ...] | None = None,
    pdd_steps: int = 6,
    patch_dim: int = 96,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct effective `(weight [patch_dim, H], bias [patch_dim])` from delta-encoded PDD."""
    vw = video_out_w.float().view(pdd_steps, patch_dim, -1)
    vb = video_out_b.float().view(pdd_steps, patch_dim)
    if head_weights is None:
        if step_idx is None or not 0 <= step_idx < pdd_steps:
            raise ValueError(f"step_idx must be in 0..{pdd_steps - 1}, got {step_idx}")
        if step_idx == 0:
            return vw[0], vb[0]
        return vw[0] + vw[step_idx], vb[0] + vb[step_idx]
    if len(head_weights) != pdd_steps:
        raise ValueError(f"expected {pdd_steps} PDD head weights, got {len(head_weights)}")
    w = vw[0].clone()
    b = vb[0].clone()
    for i in range(1, pdd_steps):
        wi = float(head_weights[i])
        if wi != 0.0:
            w = w + wi * vw[i]
            b = b + wi * vb[i]
    return w, b


# --- Text tap loader and optional Qwen3-VL-32B 50-layer tap extractor ----------------------------


def load_text_taps(path: str | Path, *, expected_dim: int = 5120) -> torch.Tensor:
    """Load precomputed Qwen3-VL-32B layer-50 text embeddings as `[1, T, text_dim]`."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"text taps file not found: {p}")
    suffix = p.suffix.lower()
    tensor: torch.Tensor | None = None
    if suffix == ".safetensors":
        with safe_open(p, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            for cand in ("layer50", "hidden_states", "embeddings", "text_embeds"):
                if cand in keys:
                    tensor = f.get_tensor(cand)
                    break
            if tensor is None and len(keys) == 1:
                tensor = f.get_tensor(keys[0])
            if tensor is None:
                raise ValueError(
                    f"{p}: expected 'layer50' or 'hidden_states' tensor, found {sorted(keys)}"
                )
    elif suffix in (".pt", ".pth"):
        obj = torch.load(p, map_location="cpu", weights_only=True)
        if isinstance(obj, torch.Tensor):
            tensor = obj
        elif isinstance(obj, dict):
            for cand in ("layer50", "hidden_states", "embeddings", "text_embeds"):
                if cand in obj and isinstance(obj[cand], torch.Tensor):
                    tensor = obj[cand]
                    break
            if tensor is None:
                raise ValueError(f"{p}: dict missing 'layer50'/'hidden_states' tensor")
        else:
            raise ValueError(f"{p}: unsupported payload type {type(obj).__name__}")
    elif suffix == ".npy":
        tensor = torch.from_numpy(np.load(p))
    else:
        raise ValueError(f"{p}: unsupported taps extension {suffix!r} (.safetensors, .pt, .npy)")

    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 3 or tensor.shape[0] != 1 or tensor.shape[-1] != expected_dim:
        raise ValueError(
            f"{p}: expected shape [1, T, {expected_dim}] (or [T, {expected_dim}]), "
            f"got {tuple(tensor.shape)}"
        )
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{p}: text taps contain NaN or Inf")
    return tensor.contiguous()


def extract_qwen3_vl_layer50_taps(
    text_encoder_dir: str | Path,
    prompt: str,
    *,
    tokenizer_dir: str | Path | None = None,
    tap_layer: int = 50,
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Compute raw `hidden_states[50]` from a local Qwen3-VL-32B text encoder directory.

    Streams layers `0..tap_layer-1` one layer at a time to keep host and accelerator memory
    bounded. Requires `transformers` and local `text_encoder/` shards (never downloads).
    """
    te_root = Path(text_encoder_dir).expanduser()
    tok_root = Path(tokenizer_dir).expanduser() if tokenizer_dir else te_root
    if not te_root.is_dir():
        raise FileNotFoundError(f"text encoder directory not found: {te_root}")
    cfg_path = te_root / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing {cfg_path}")
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Computing text taps from --prompt requires `transformers`; "
            "pass precomputed --taps FILE instead."
        ) from exc

    tok = AutoTokenizer.from_pretrained(str(tok_root), local_files_only=True)
    enc = tok(prompt, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    model = AutoModel.from_pretrained(
        str(te_root),
        dtype=dtype,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    try:
        with torch.inference_mode():
            out = model(input_ids=input_ids, output_hidden_states=True)
            states = out.hidden_states
            if len(states) <= tap_layer:
                raise ValueError(
                    f"text encoder returned {len(states)} hidden states, need index {tap_layer}"
                )
            return states[tap_layer].detach().cpu().contiguous()
    finally:
        del model
        gc.collect()


# --- 24-layer ViT Image VAE Decoder (PyTorch reference + TT-NN device) ---------------------------


@dataclass(frozen=True)
class MiniMaxH3VAEConfig:
    """Configuration for the 24-layer ViT Image VAE decoder."""

    num_layers: int = 24
    width: int = 1024
    heads: int = 16
    head_dim: int = 64
    ffn_dim: int = 4096
    latent_channels: int = 24
    patch_size: int = 16
    tile_patches: int = 16
    min_overlap: int = 4
    num_register_tokens: int = 4
    eps: float = 1e-5
    latents_mean: tuple[float, ...] = DEFAULT_LATENT_MEAN
    latents_std: tuple[float, ...] = DEFAULT_LATENT_STD

    @property
    def rotary_half(self) -> int:
        # 2D RoPE rotates half of head_dim (split evenly across y and x).
        return self.head_dim // 4

    @property
    def rotary_dim(self) -> int:
        return 2 * self.rotary_half

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> MiniMaxH3VAEConfig:
        dec = cfg.get("vit_decoder_kwargs", {})
        c = int(cfg.get("latent_channels", len(cfg.get("latents_mean", DEFAULT_LATENT_MEAN))))
        mean = tuple(float(v) for v in cfg.get("latents_mean", (0.0,) * c))
        std = tuple(float(v) for v in cfg.get("latents_std", (1.0,) * c))
        width = int(dec.get("hidden_size", cfg.get("width", 1024)))
        heads = int(dec.get("num_attention_heads", cfg.get("heads", 16)))
        head_dim = int(dec.get("head_dim", width // heads))
        return cls(
            num_layers=int(dec.get("num_layers", cfg.get("num_layers", 24))),
            width=width,
            heads=heads,
            head_dim=head_dim,
            ffn_dim=int(dec.get("intermediate_size", cfg.get("ffn_dim", 4 * width))),
            latent_channels=c,
            patch_size=int(dec.get("patch_size", cfg.get("patch_size", 16))),
            tile_patches=int(cfg.get("tile_patches", 16)),
            min_overlap=int(cfg.get("min_overlap", 4)),
            num_register_tokens=int(dec.get("num_register_tokens", 4)),
            eps=float(dec.get("eps", cfg.get("eps", 1e-5))),
            latents_mean=mean,
            latents_std=std,
        )


def _vae_split_axis(
    length: int, tile_patches: int, min_overlap: int
) -> tuple[list[int], int, list[int]]:
    if length <= tile_patches:
        return [0], length, []
    stride = tile_patches - min_overlap
    intervals = (length - tile_patches + stride - 1) // stride
    slack = tile_patches + intervals * stride - length
    extra, rem = divmod(slack, intervals)
    overlaps = [min_overlap + extra + (i < rem) for i in range(intervals)]
    starts = [0]
    for ov in overlaps:
        starts.append(starts[-1] + tile_patches - ov)
    return starts, tile_patches, overlaps


def _vae_rope_2d(
    h: int,
    w: int,
    *,
    num_extra: int,
    inv_freq: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    patches = h * w
    valid = patches + num_extra
    idx = torch.arange(valid, dtype=torch.float32, device=device)
    y = torch.floor(idx / w)
    x = idx - y * w
    spatial = (idx < patches).float()
    ny = ((y + 0.5) * (2.0 / h) - 1.0) * spatial * (2.0 * math.pi)
    nx = ((x + 0.5) * (2.0 / w) - 1.0) * spatial * (2.0 * math.pi)
    ang_y = ny[:, None] * inv_freq[None, :]
    ang_x = nx[:, None] * inv_freq[None, :]
    ang_half = torch.cat([ang_y, ang_x], dim=-1)
    return torch.cos(ang_half), torch.sin(ang_half)


def _apply_vae_rope(t: torch.Tensor, cos_h: torch.Tensor, sin_h: torch.Tensor) -> torch.Tensor:
    half = cos_h.shape[-1]
    rot = 2 * half
    c = cos_h[:, None, :]
    s = sin_h[:, None, :]
    a, b = t[..., :half], t[..., half:rot]
    return torch.cat([a * c - b * s, a * s + b * c, t[..., rot:]], dim=-1)


def _blend_tiles_to_rgb8(
    latent: torch.Tensor,
    cfg: MiniMaxH3VAEConfig,
    decode_tile_fn,
) -> torch.Tensor:
    """Decode a latent `[1, C, H_lat, W_lat]` in 256px feathered tiles to `[H, W, 3]` RGB8."""
    _, _, h, w = latent.shape
    ys, th, y_ovs = _vae_split_axis(h, cfg.tile_patches, cfg.min_overlap)
    xs, tw, x_ovs = _vae_split_axis(w, cfg.tile_patches, cfg.min_overlap)
    py, px = th * cfg.patch_size, tw * cfg.patch_size
    y_ov_px = [o * cfg.patch_size for o in y_ovs] + [0]
    x_ov_px = [o * cfg.patch_size for o in x_ovs] + [0]
    bottoms: list[torch.Tensor | None] = [None] * len(xs)
    bands = []
    for i, top in enumerate(ys):
        left: torch.Tensor | None = None
        pieces = []
        keep_h = py - y_ov_px[i]
        for j, start in enumerate(xs):
            raw = decode_tile_fn(latent[:, :, top : top + th, start : start + tw]).float().cpu()
            keep_w = px - x_ov_px[j]
            above = bottoms[j]
            bottoms[j] = raw[:, keep_h:py, :].clone() if y_ov_px[i] else None
            right = raw[:, :, keep_w:px].clone() if x_ov_px[j] else None
            tile = raw
            if above is not None:
                ext = y_ov_px[i - 1]
                ramp = (torch.arange(ext, dtype=torch.float32) / ext).view(1, ext, 1)
                tile = torch.cat(
                    [above * (1.0 - ramp) + tile[:, :ext, :] * ramp, tile[:, ext:, :]], dim=1
                )
            if left is not None:
                ext = x_ov_px[j - 1]
                ramp = (torch.arange(ext, dtype=torch.float32) / ext).view(1, 1, ext)
                tile = torch.cat(
                    [left * (1.0 - ramp) + tile[:, :, :ext] * ramp, tile[:, :, ext:]], dim=2
                )
            left = right
            pieces.append(tile[:, :keep_h, :keep_w])
        bands.append(torch.cat(pieces, dim=2))
    img = torch.cat(bands, dim=1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    rgb = (img * std + mean).clamp(0.0, 1.0) * 255.0
    return rgb.trunc().to(torch.uint8).permute(1, 2, 0).contiguous()


def load_vae_state_dict(
    vae_dir: str | Path,
) -> tuple[dict[str, torch.Tensor], MiniMaxH3VAEConfig]:
    """Load MiniMax-H3-Image ViT VAE decoder weights and config from a local directory or file."""
    root = Path(vae_dir).expanduser()
    if root.is_file():
        st_path = root
        cfg_path = root.parent / "config.json"
    else:
        cfg_path = root / "config.json"
        candidates = (
            root / "diffusion_pytorch_model.safetensors",
            root / "image_vae.safetensors",
            root / "model.safetensors",
        )
        st_path = next((p for p in candidates if p.is_file()), None)
        if st_path is None:
            raise FileNotFoundError(f"no VAE safetensors found in {root}")
    cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    sd: dict[str, torch.Tensor] = {}
    with safe_open(st_path, framework="pt", device="cpu") as f:
        for k in f.keys():  # noqa: SIM118
            if k.startswith(("decoder.", "post_quant_conv.", "latents_")):
                sd[k] = f.get_tensor(k)
    if "latents_mean" in sd and "latents_mean" not in cfg_dict:
        cfg_dict["latents_mean"] = sd.pop("latents_mean").float().tolist()
    if "latents_std" in sd and "latents_std" not in cfg_dict:
        cfg_dict["latents_std"] = sd.pop("latents_std").float().tolist()
    return sd, MiniMaxH3VAEConfig.from_dict(cfg_dict)


class MiniMaxH3VAEDecoderRef:
    """Exact FP32 24-layer ViT Image VAE decoder reference in PyTorch."""

    def __init__(
        self,
        vae_sd: dict[str, torch.Tensor],
        cfg: MiniMaxH3VAEConfig,
        device: torch.device | str = "cpu",
    ):
        self.cfg = cfg
        self.device = torch.device(device)
        self.lat_std = torch.tensor(cfg.latents_std, dtype=torch.float32, device=self.device).view(
            1, cfg.latent_channels, 1, 1
        )
        self.lat_mean = torch.tensor(
            cfg.latents_mean, dtype=torch.float32, device=self.device
        ).view(1, cfg.latent_channels, 1, 1)
        self.sd = {
            k: v.to(device=self.device, dtype=torch.float32)
            for k, v in vae_sd.items()
            if k.startswith(("decoder.", "post_quant_conv."))
        }
        axis_freqs = cfg.rotary_half // 2
        self.inv_freq = torch.exp(
            -math.log(100.0)
            * torch.arange(axis_freqs, dtype=torch.float32, device=self.device)
            / float(axis_freqs)
        )

    def _decode_tile(self, lat_tile: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        _, _, th, tw = lat_tile.shape
        x = lat_tile.to(device=self.device, dtype=torch.float32) * self.lat_std + self.lat_mean
        x = F.conv2d(x, self.sd["post_quant_conv.weight"], self.sd["post_quant_conv.bias"])
        x = x.permute(0, 2, 3, 1).reshape(th * tw, c.latent_channels)
        x = F.linear(x, self.sd["decoder.x_embedder.weight"], self.sd["decoder.x_embedder.bias"])
        regs = self.sd["decoder.register_tokens"].reshape(c.num_register_tokens, c.width)
        zero = torch.zeros((1, c.width), dtype=torch.float32, device=self.device)
        x = torch.cat([x, regs, zero], dim=0)
        valid = x.shape[0]
        cos_h, sin_h = _vae_rope_2d(
            th,
            tw,
            num_extra=c.num_register_tokens + 1,
            inv_freq=self.inv_freq,
            device=self.device,
        )

        for i in range(c.num_layers):
            p = f"decoder.transformer_blocks.{i}"
            h = rms_norm_torch(x, self.sd[f"{p}.norm1.weight"], c.eps)
            qkv = F.linear(h, self.sd[f"{p}.attn.to_qkv.weight"], self.sd[f"{p}.attn.to_qkv.bias"])
            qkv = qkv.view(valid, c.heads, 3, c.head_dim)
            q, k, v = qkv[:, :, 0, :], qkv[:, :, 1, :], qkv[:, :, 2, :]
            q = _apply_vae_rope(rms_norm_torch(q, None, c.eps), cos_h, sin_h)
            k = _apply_vae_rope(rms_norm_torch(k, None, c.eps), cos_h, sin_h)
            att = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
            )
            att = att.squeeze(0).transpose(0, 1).contiguous().view(valid, c.width)
            att_out = F.linear(
                att, self.sd[f"{p}.attn.to_out.weight"], self.sd[f"{p}.attn.to_out.bias"]
            )
            x = x + att_out * self.sd[f"{p}.scale1"]

            h2 = rms_norm_torch(x, self.sd[f"{p}.norm2.weight"], c.eps)
            w1 = F.linear(h2, self.sd[f"{p}.ff.w1.weight"], self.sd[f"{p}.ff.w1.bias"])
            gate, up = w1.chunk(2, dim=-1)
            ff_out = F.linear(
                F.silu(gate) * up, self.sd[f"{p}.ff.w2.weight"], self.sd[f"{p}.ff.w2.bias"]
            )
            x = x + ff_out * self.sd[f"{p}.scale2"]

        x = x[: th * tw]
        x = F.layer_norm(
            x,
            (c.width,),
            self.sd["decoder.norm_out.weight"],
            self.sd["decoder.norm_out.bias"],
            eps=c.eps,
        )
        pix = F.linear(x, self.sd["decoder.proj_out.weight"], self.sd["decoder.proj_out.bias"])
        pix = pix.view(th, tw, 3, c.patch_size, c.patch_size).permute(2, 0, 3, 1, 4).contiguous()
        return pix.view(3, th * c.patch_size, tw * c.patch_size)

    @torch.inference_mode()
    def decode_rgb8(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode `[1, C, H_lat, W_lat]` latent to `[H_px, W_px, 3]` RGB8 uint8 CPU tensor."""
        return _blend_tiles_to_rgb8(latent, self.cfg, self._decode_tile)


def _permute_vae_qkv_to_contiguous(
    weight: torch.Tensor, bias: torch.Tensor, heads: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reorder native VAE `[heads, 3, head_dim]` QKV projections to contiguous `[3, heads, D]`."""
    w = weight.view(heads, 3, head_dim, -1).permute(1, 0, 2, 3).reshape(3 * heads * head_dim, -1)
    b = bias.view(heads, 3, head_dim).permute(1, 0, 2).reshape(3 * heads * head_dim)
    return w.contiguous(), b.contiguous()


def _rotate_half_matrix(dim: int) -> torch.Tensor:
    """Return `[dim, dim]` signed permutation matrix `R` with `x @ R == [-x2, x1]`."""
    half = dim // 2
    r = torch.zeros((dim, dim), dtype=torch.float32)
    idx = torch.arange(half)
    r[half + idx, idx] = -1.0
    r[idx, half + idx] = 1.0
    return r


class MiniMaxH3VAEDecoderTT:
    """24-layer ViT Image VAE decoder executing transformer blocks on a Tensix device."""

    def __init__(
        self,
        vae_sd: dict[str, torch.Tensor],
        cfg: MiniMaxH3VAEConfig,
        device: Any,
        *,
        dtype_name: str = "fp32",
        ttnn_mod: Any = None,
    ):
        if ttnn_mod is None:
            import ttnn as ttnn_mod

        self.ttnn = ttnn_mod
        self.device = device
        self.cfg = cfg
        self.dram = ttnn_mod.DRAM_MEMORY_CONFIG
        self.dtype = ttnn_mod.float32 if dtype_name == "fp32" else ttnn_mod.bfloat16
        self.torch_dtype = torch.float32 if dtype_name == "fp32" else torch.bfloat16
        self.kc = ttnn_mod.WormholeComputeKernelConfig(
            math_fidelity=ttnn_mod.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.lat_std = torch.tensor(cfg.latents_std, dtype=torch.float32).view(
            1, cfg.latent_channels, 1, 1
        )
        self.lat_mean = torch.tensor(cfg.latents_mean, dtype=torch.float32).view(
            1, cfg.latent_channels, 1, 1
        )
        # Keep 1x1 post_quant_conv and 24->1024 x_embedder as fused channel projection on device.
        self.pqc_w = (
            vae_sd["post_quant_conv.weight"]
            .float()
            .reshape(cfg.latent_channels, cfg.latent_channels)
        )
        self.pqc_b = vae_sd["post_quant_conv.bias"].float()
        self.x_emb_w = self._up_mat(vae_sd["decoder.x_embedder.weight"])
        self.x_emb_b = self._up_row(vae_sd["decoder.x_embedder.bias"])
        self.register_tokens = (
            vae_sd["decoder.register_tokens"].float().reshape(cfg.num_register_tokens, cfg.width)
        )
        self.norm_out_w = self._up_row(vae_sd["decoder.norm_out.weight"])
        self.norm_out_b = self._up_row(vae_sd["decoder.norm_out.bias"])
        self.proj_out_w = self._up_mat(vae_sd["decoder.proj_out.weight"])
        self.proj_out_b = self._up_row(vae_sd["decoder.proj_out.bias"])
        self._allocated: list[Any] = [
            self.x_emb_w,
            self.x_emb_b,
            self.norm_out_w,
            self.norm_out_b,
            self.proj_out_w,
            self.proj_out_b,
        ]
        self.blocks: list[dict[str, Any]] = []
        for i in range(cfg.num_layers):
            p = f"decoder.transformer_blocks.{i}"
            qw, qb = _permute_vae_qkv_to_contiguous(
                vae_sd[f"{p}.attn.to_qkv.weight"],
                vae_sd[f"{p}.attn.to_qkv.bias"],
                cfg.heads,
                cfg.head_dim,
            )
            blk = {
                "norm1": self._up_row(vae_sd[f"{p}.norm1.weight"]),
                "qkv_w": self._up_mat(qw),
                "qkv_b": self._up_row(qb),
                "out_w": self._up_mat(vae_sd[f"{p}.attn.to_out.weight"]),
                "out_b": self._up_row(vae_sd[f"{p}.attn.to_out.bias"]),
                "scale1": self._up_row(vae_sd[f"{p}.scale1"]),
                "norm2": self._up_row(vae_sd[f"{p}.norm2.weight"]),
                "w1_w": self._up_mat(vae_sd[f"{p}.ff.w1.weight"]),
                "w1_b": self._up_row(vae_sd[f"{p}.ff.w1.bias"]),
                "w2_w": self._up_mat(vae_sd[f"{p}.ff.w2.weight"]),
                "w2_b": self._up_row(vae_sd[f"{p}.ff.w2.bias"]),
                "scale2": self._up_row(vae_sd[f"{p}.scale2"]),
            }
            self._allocated.extend(blk.values())
            self.blocks.append(blk)
        axis_freqs = cfg.rotary_half // 2
        self.inv_freq = torch.exp(
            -math.log(100.0) * torch.arange(axis_freqs, dtype=torch.float32) / float(axis_freqs)
        )
        self._rot_half_w = (
            self._up(_rotate_half_matrix(cfg.rotary_dim))
            if cfg.rotary_dim != TILE and cfg.rotary_dim % (TILE * 2) != 0
            else None
        )
        if self._rot_half_w is not None:
            self._allocated.append(self._rot_half_w)

    def _free(self, *tensors: Any) -> None:
        dealloc = getattr(self.ttnn, "deallocate", None)
        if dealloc is None:
            return
        for t in tensors:
            if t is not None:
                dealloc(t)

    def _up(self, t: torch.Tensor, layout: Any = None) -> Any:
        ttnn = self.ttnn
        return ttnn.from_torch(
            t.to(self.torch_dtype).contiguous(),
            dtype=self.dtype,
            layout=layout or ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=self.dram,
        )

    def _up_mat(self, w: torch.Tensor) -> Any:
        return self._up(w.T.contiguous())

    def _up_row(self, v: torch.Tensor) -> Any:
        return self._up(v.reshape(1, 1, 1, -1))

    def _apply_partial_rope(self, x: Any, cos_full: Any, sin_full: Any, valid: int) -> Any:
        ttnn, c = self.ttnn, self.cfg
        x_rot = ttnn.slice(x, [0, 0, 0, 0], [1, c.heads, valid, c.rotary_dim])
        x_pass = ttnn.slice(x, [0, 0, 0, c.rotary_dim], [1, c.heads, valid, c.head_dim])
        if self._rot_half_w is not None:
            x_rh = ttnn.linear(
                x_rot,
                self._rot_half_w,
                compute_kernel_config=self.kc,
                dtype=self.dtype,
                memory_config=self.dram,
            )
            t1 = ttnn.multiply(x_rot, cos_full, memory_config=self.dram)
            t2 = ttnn.multiply(x_rh, sin_full, memory_config=self.dram)
            rot = ttnn.add(t1, t2, memory_config=self.dram)
            self._free(x_rh, t1, t2)
        else:
            rot = ttnn.experimental.rotary_embedding_hf(
                x_rot, cos_full, sin_full, is_decode_mode=False
            )
        out = ttnn.concat([rot, x_pass], dim=-1)
        self._free(x_rot, x_pass, rot)
        return out

    def _concat_rows(self, d_first: Any, second_host: torch.Tensor, first_rows: int) -> Any:
        """Concatenate `[1,1,first_rows,W]` device tensor with `[second_rows,W]` host tensor."""
        ttnn = self.ttnn
        second_rows, width = second_host.shape
        if first_rows % TILE == 0 and second_rows % TILE == 0:
            d_second = self._up(second_host.reshape(1, 1, second_rows, width))
            out = ttnn.concat([d_first, d_second], dim=2)
            self._free(d_first, d_second)
            return out
        # Tiny non-tile-multiple test tile: concat in ROW_MAJOR then re-tile.
        rm = ttnn.to_layout(d_first, ttnn.ROW_MAJOR_LAYOUT)
        self._free(d_first)
        d_second = self._up(
            second_host.reshape(1, 1, second_rows, width), layout=ttnn.ROW_MAJOR_LAYOUT
        )
        cat_rm = ttnn.concat([rm, d_second], dim=2)
        self._free(rm, d_second)
        out = ttnn.to_layout(cat_rm, ttnn.TILE_LAYOUT)
        self._free(cat_rm)
        return out

    def _decode_tile(self, lat_tile: torch.Tensor) -> torch.Tensor:
        ttnn, c = self.ttnn, self.cfg
        _, _, th, tw = lat_tile.shape
        n_spatial = th * tw
        x = lat_tile.float().cpu() * self.lat_std + self.lat_mean
        x = x.permute(0, 2, 3, 1).reshape(n_spatial, c.latent_channels)
        x = F.linear(x, self.pqc_w, self.pqc_b)
        d_in = self._up(x.reshape(1, 1, n_spatial, c.latent_channels))
        d_x = ttnn.linear(
            d_in,
            self.x_emb_w,
            bias=self.x_emb_b,
            compute_kernel_config=self.kc,
            memory_config=self.dram,
        )
        self._free(d_in)
        extra = torch.cat([self.register_tokens, torch.zeros((1, c.width))], dim=0)
        valid = n_spatial + c.num_register_tokens + 1
        valid_pad = pad_to_tile(valid)
        if valid_pad > valid:
            extra_pad = F.pad(extra, (0, 0, 0, valid_pad - valid))
            mask = torch.zeros((1, 1, valid_pad, valid_pad), dtype=torch.float32)
            mask[..., valid:] = -1e4
            d_mask = self._up(mask)
        else:
            extra_pad = extra
            d_mask = None
        d_x = self._concat_rows(d_x, extra_pad, n_spatial)

        cos_h, sin_h = _vae_rope_2d(
            th,
            tw,
            num_extra=c.num_register_tokens + 1,
            inv_freq=self.inv_freq,
            device=torch.device("cpu"),
        )
        if valid_pad > valid:
            cos_h = F.pad(cos_h, (0, 0, 0, valid_pad - valid), value=1.0)
            sin_h = F.pad(sin_h, (0, 0, 0, valid_pad - valid), value=0.0)
        cos_full = self._up(
            torch.cat([cos_h, cos_h], dim=-1).reshape(1, 1, valid_pad, c.rotary_dim)
        )
        sin_full = self._up(
            torch.cat([sin_h, sin_h], dim=-1).reshape(1, 1, valid_pad, c.rotary_dim)
        )
        sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.device.compute_with_storage_grid_size(),
            q_chunk_size=32,
            k_chunk_size=32,
            exp_approx_mode=False,
        )

        for blk in self.blocks:
            h_raw = ttnn.rms_norm(
                d_x,
                epsilon=c.eps,
                compute_kernel_config=self.kc,
                memory_config=self.dram,
            )
            h = ttnn.multiply(h_raw, blk["norm1"], memory_config=self.dram)
            self._free(h_raw)
            qkv = ttnn.linear(
                h,
                blk["qkv_w"],
                bias=blk["qkv_b"],
                compute_kernel_config=self.kc,
                memory_config=self.dram,
            )
            self._free(h)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv,
                num_heads=c.heads,
                num_kv_heads=c.heads,
                transpose_k_heads=False,
                memory_config=self.dram,
            )
            self._free(qkv)
            qn = ttnn.rms_norm(
                q, epsilon=c.eps, compute_kernel_config=self.kc, memory_config=self.dram
            )
            kn = ttnn.rms_norm(
                k, epsilon=c.eps, compute_kernel_config=self.kc, memory_config=self.dram
            )
            self._free(q, k)
            q = self._apply_partial_rope(qn, cos_full, sin_full, valid_pad)
            k = self._apply_partial_rope(kn, cos_full, sin_full, valid_pad)
            self._free(qn, kn)
            sdpa_kw = {"attn_mask": d_mask} if d_mask is not None else {}
            att = ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=False,
                scale=c.head_dim**-0.5,
                program_config=sdpa_cfg,
                compute_kernel_config=self.kc,
                memory_config=self.dram,
                **sdpa_kw,
            )
            self._free(q, k, v)
            att_cat = ttnn.experimental.nlp_concat_heads(att, memory_config=self.dram)
            self._free(att)
            att_out = ttnn.linear(
                att_cat,
                blk["out_w"],
                bias=blk["out_b"],
                compute_kernel_config=self.kc,
                memory_config=self.dram,
            )
            self._free(att_cat)
            att_s = ttnn.multiply(att_out, blk["scale1"], memory_config=self.dram)
            self._free(att_out)
            d_next = ttnn.add(d_x, att_s, memory_config=self.dram)
            self._free(d_x, att_s)
            d_x = d_next

            h2_raw = ttnn.rms_norm(
                d_x,
                epsilon=c.eps,
                compute_kernel_config=self.kc,
                memory_config=self.dram,
            )
            h2 = ttnn.multiply(h2_raw, blk["norm2"], memory_config=self.dram)
            self._free(h2_raw)
            w1 = ttnn.linear(
                h2,
                blk["w1_w"],
                bias=blk["w1_b"],
                compute_kernel_config=self.kc,
                memory_config=self.dram,
            )
            self._free(h2)
            gate = ttnn.slice(w1, [0, 0, 0, 0], [1, 1, valid_pad, c.ffn_dim])
            up = ttnn.slice(w1, [0, 0, 0, c.ffn_dim], [1, 1, valid_pad, 2 * c.ffn_dim])
            self._free(w1)
            sg = ttnn.silu(gate)
            self._free(gate)
            act = ttnn.multiply(sg, up, memory_config=self.dram)
            self._free(sg, up)
            ff_out = ttnn.linear(
                act,
                blk["w2_w"],
                bias=blk["w2_b"],
                compute_kernel_config=self.kc,
                memory_config=self.dram,
            )
            self._free(act)
            ff_s = ttnn.multiply(ff_out, blk["scale2"], memory_config=self.dram)
            self._free(ff_out)
            d_next = ttnn.add(d_x, ff_s, memory_config=self.dram)
            self._free(d_x, ff_s)
            d_x = d_next

        self._free(cos_full, sin_full, d_mask)
        d_spatial = ttnn.slice(d_x, [0, 0, 0, 0], [1, 1, n_spatial, c.width])
        self._free(d_x)
        d_ln = ttnn.layer_norm(
            d_spatial,
            epsilon=c.eps,
            compute_kernel_config=self.kc,
            memory_config=self.dram,
        )
        self._free(d_spatial)
        d_ln_s = ttnn.multiply(d_ln, self.norm_out_w, memory_config=self.dram)
        self._free(d_ln)
        d_ln_b = ttnn.add(d_ln_s, self.norm_out_b, memory_config=self.dram)
        self._free(d_ln_s)
        d_pix = ttnn.linear(
            d_ln_b,
            self.proj_out_w,
            bias=self.proj_out_b,
            compute_kernel_config=self.kc,
            memory_config=self.dram,
        )
        self._free(d_ln_b)
        pix = ttnn.to_torch(d_pix).float().reshape(th, tw, 3, c.patch_size, c.patch_size)
        self._free(d_pix)
        pix = pix.permute(2, 0, 3, 1, 4).contiguous()
        return pix.view(3, th * c.patch_size, tw * c.patch_size)

    def close(self) -> None:
        """Release all device-resident VAE weight tensors."""
        self._free(*self._allocated)
        self._allocated.clear()

    def decode_rgb8(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode `[1, C, H_lat, W_lat]` latent to `[H_px, W_px, 3]` RGB8 uint8 CPU tensor."""
        return _blend_tiles_to_rgb8(latent, self.cfg, self._decode_tile)


# --- PyTorch Reference DiT Runner (bounded streaming from Export or in-memory state dict) --------


class MiniMaxH3ImageDiTRef:
    """Reference PyTorch runner for the 528-tensor pruned MiniMax-H3-Image DiT.

    Accepts either a `tensix_runner.export.Export` (streaming tensors one at a time, including
    packed `tensix_pack.json` tile records) or an in-memory `dict[str, torch.Tensor]`.
    """

    def __init__(
        self,
        source: Export | dict[str, torch.Tensor],
        cfg: MiniMaxH3ImageConfig | None = None,
        *,
        device: torch.device | str = "cpu",
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        self.source = source
        self.device = torch.device(device)
        self.compute_dtype = compute_dtype
        if isinstance(source, Export):
            self.cfg = cfg or validate_export_layout(source)
        else:
            if cfg is None:
                raise ValueError("cfg is required when constructing from an in-memory state dict")
            self.cfg = cfg

    def _get(self, name: str, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        t = self.source.get(name) if isinstance(self.source, Export) else self.source[name]
        if dtype is not None:
            return t.to(device=self.device, dtype=dtype)
        return t.to(device=self.device)

    def _linear(
        self,
        name: str,
        x: torch.Tensor,
        *,
        bias_name: str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        dt = dtype or self.compute_dtype
        w = self._get(name, dtype=dt)
        b = self._get(bias_name, dtype=dt) if bias_name else None
        out = F.linear(x.to(dt), w, b)
        del w, b
        return out

    def _run_attn(
        self,
        prefix: str,
        x: torch.Tensor,
        cos_h: torch.Tensor | None,
        sin_h: torch.Tensor | None,
    ) -> torch.Tensor:
        c = self.cfg
        s = x.shape[0]
        dt = self.compute_dtype
        qkv = self._linear(f"{prefix}.attn.qkv_proj.weight", x)
        q, k, v = qkv.split([c.inner_dim, c.kv_dim, c.kv_dim], dim=-1)
        q = q.view(s, c.num_heads, c.head_dim)
        k = k.view(s, c.num_kv_heads, c.head_dim)
        v = v.view(s, c.num_kv_heads, c.head_dim)
        q = rms_norm_torch(q, self._get(f"{prefix}.attn.q_norm.weight"), c.eps)
        k = rms_norm_torch(k, self._get(f"{prefix}.attn.k_norm.weight"), c.eps)
        if cos_h is not None and sin_h is not None:
            q = apply_dit_rope(q, cos_h, sin_h)
            k = apply_dit_rope(k, cos_h, sin_h)
        if c.num_kv_heads != c.num_heads:
            rep = c.num_heads // c.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0).to(dt),
            k.transpose(0, 1).unsqueeze(0).to(dt),
            v.transpose(0, 1).unsqueeze(0).to(dt),
        )
        out = out.squeeze(0).transpose(0, 1).contiguous().view(s, c.inner_dim)
        return self._linear(f"{prefix}.attn.out_proj.weight", out)

    def _run_mlp(self, prefix: str, x: torch.Tensor) -> torch.Tensor:
        fc1 = self._linear(f"{prefix}.mlp.fc1.weight", x)
        gate, up = fc1.chunk(2, dim=-1)
        act = F.silu(gate.float()) * up.float()
        return self._linear(f"{prefix}.mlp.fc2.weight", act.to(self.compute_dtype))

    @torch.inference_mode()
    def refine_text(self, raw_layer50: torch.Tensor) -> torch.Tensor:
        """Project and refine `[1, T, text_dim]` text taps -> `[T, hidden_size]`."""
        c = self.cfg
        dt = self.compute_dtype
        x = raw_layer50[0].to(device=self.device, dtype=dt)
        x = self._linear("condition_proj.weight", x, bias_name="condition_proj.bias", dtype=dt)
        for i in range(c.num_refiner_layers):
            p = f"token_refiner.blocks.{i}"
            x = x + self._run_attn(
                p, rms_norm_torch(x, self._get(f"{p}.norm1.weight"), c.eps), None, None
            )
            x = x + self._run_mlp(p, rms_norm_torch(x, self._get(f"{p}.norm2.weight"), c.eps))
        return rms_norm_torch(x, self._get("token_refiner.final_norm.weight"), c.eps)

    @torch.inference_mode()
    def forward_step(
        self,
        latent_img: torch.Tensor,
        refined_text: torch.Tensor,
        step_idx: int,
        *,
        sigma: float | None = None,
        sigma_next: float | None = None,
    ) -> torch.Tensor:
        """Run one PDD step: `[1, C, H_lat, W_lat]` FP32 -> velocity `[1, C, H_lat, W_lat]` FP32."""
        c = self.cfg
        dt = self.compute_dtype
        _, _, lat_h, lat_w = latent_img.shape
        ph, pw = lat_h // c.patch_size, lat_w // c.patch_size
        text_len = refined_text.shape[0]
        sig = c.pdd_sigmas[step_idx] if sigma is None else float(sigma)
        t_val = 1.0 - sig

        vid_rows = patchify_image(
            latent_img.to(device=self.device, dtype=torch.float32), c.patch_size
        )
        vid_emb = self._linear(
            "video_patch_proj.weight",
            vid_rows,
            bias_name="video_patch_proj.bias",
            dtype=torch.float32,
        ).to(dt)
        h = torch.cat([refined_text.to(device=self.device, dtype=dt), vid_emb], dim=0)

        pos_ids = build_t2i_positions(text_len, lat_h, lat_w, c.patch_size)
        cos_h, sin_h = build_dit_rope(pos_ids, self._get("rope.inv_freq"), self.device)
        t_emb = eval_adaln_t_curve(self._get("adaln_t_table"), t_val).to(self.device)

        for i in range(c.num_layers):
            p = f"blocks.{i}"
            aw = self._get(f"{p}.adaln_proj.linear.weight", dtype=torch.float32)
            ab = self._get(f"{p}.adaln_proj.linear.bias", dtype=torch.float32)
            mods = F.linear(t_emb, aw, ab).view(3, 6, c.hidden_size)
            del aw, ab

            hn = rms_norm_torch(h, self._get(f"{p}.norm1.weight"), c.eps)
            hn_mod = torch.empty_like(hn)
            hn_mod[:text_len] = hn[:text_len] * (1.0 + mods[1, 1].to(dt)) + mods[1, 0].to(dt)
            hn_mod[text_len:] = hn[text_len:] * (1.0 + mods[0, 1].to(dt)) + mods[0, 0].to(dt)
            attn_out = self._run_attn(p, hn_mod, cos_h, sin_h)
            h_res = torch.empty_like(h)
            h_res[:text_len] = h[:text_len] + attn_out[:text_len] * mods[1, 2].to(dt)
            h_res[text_len:] = h[text_len:] + attn_out[text_len:] * mods[0, 2].to(dt)
            h = h_res

            hn2 = rms_norm_torch(h, self._get(f"{p}.norm2.weight"), c.eps)
            hn2_mod = torch.empty_like(hn2)
            hn2_mod[:text_len] = hn2[:text_len] * (1.0 + mods[1, 4].to(dt)) + mods[1, 3].to(dt)
            hn2_mod[text_len:] = hn2[text_len:] * (1.0 + mods[0, 4].to(dt)) + mods[0, 3].to(dt)
            mlp_out = self._run_mlp(p, hn2_mod)
            h_res2 = torch.empty_like(h)
            h_res2[:text_len] = h[:text_len] + mlp_out[:text_len] * mods[1, 5].to(dt)
            h_res2[text_len:] = h[text_len:] + mlp_out[text_len:] * mods[0, 5].to(dt)
            h = h_res2

        faw = self._get("final_layer.adaln_proj.linear.weight", dtype=torch.float32)
        fab = self._get("final_layer.adaln_proj.linear.bias", dtype=torch.float32)
        fmods = F.linear(t_emb, faw, fab).view(2, c.hidden_size)
        img_h = rms_norm_torch(h[text_len:], self._get("final_layer.norm.weight"), c.eps).float()
        img_h = img_h * (1.0 + fmods[1]) + fmods[0]

        weights = (
            pdd_head_weights(sig, sigma_next, c.pdd_sigmas)
            if sigma is not None and sigma_next is not None
            else None
        )
        hw, hb = resolve_pdd_head(
            self._get("final_layer.video_out.weight"),
            self._get("final_layer.video_out.bias"),
            step_idx=None if weights is not None else step_idx,
            head_weights=weights,
            pdd_steps=c.pdd_steps,
            patch_dim=c.patch_dim,
        )
        vel_rows = F.linear(img_h, hw, hb)
        return unpatchify_image(vel_rows, ph, pw, c.latent_channels, c.patch_size)

    @torch.inference_mode()
    def generate_latent(
        self,
        raw_layer50: torch.Tensor,
        height: int,
        width: int,
        *,
        seed: int = 42,
        steps: int | None = None,
    ) -> torch.Tensor:
        """Run the 6-step PDD Euler schedule and return the denoised FP32 CPU latent."""
        c = self.cfg
        n_steps = c.pdd_steps if steps is None else int(steps)
        if not 1 <= n_steps <= c.pdd_steps:
            raise ValueError(f"steps must be in 1..{c.pdd_steps}, got {n_steps}")
        if height % 32 != 0 or width % 32 != 0:
            raise ValueError(f"height ({height}) and width ({width}) must be multiples of 32")
        lat_h, lat_w = height // 16, width // 16
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        latent = torch.randn(
            (1, c.latent_channels, lat_h, lat_w), generator=gen, dtype=torch.float32
        )
        latent = latent.to(self.device)
        refined = self.refine_text(raw_layer50)
        sigmas = c.pdd_sigmas
        for step_idx in range(n_steps):
            sigma, sigma_next = sigmas[step_idx], sigmas[step_idx + 1]
            vel = self.forward_step(latent, refined, step_idx)
            latent = latent + (sigma - sigma_next) * vel
        return latent.cpu()


# --- Tenstorrent TT-NN Device DiT Runner ---------------------------------------------------------


class MiniMaxH3ImageDiT:
    """Pruned MiniMax-H3-Image DiT executing on a Tenstorrent Tensix chip via `ttnn`.

    Streams packed `tensix_pack.json` (`bfp8` / `bfp4-mixed`) or plain BF16 weights one tensor at
    a time from `Export` straight into device DRAM at their exact declared formats. Keeps host
    work strictly to scheduling and I/O.
    """

    def __init__(
        self,
        export: Export,
        device: Any,
        *,
        fidelity: str = "hifi4",
        layers: set[int] | None = None,
        ttnn_mod: Any = None,
    ):
        self._use_ops = ttnn_mod is None
        if ttnn_mod is None:
            import ttnn as ttnn_mod

        self.ttnn = ttnn_mod
        self.export = export
        self.device = device
        self.cfg = validate_export_layout(export)
        self.formats = getattr(export, "minimax_formats", None) or parse_manifest_formats(
            export.manifest, export.records
        )
        self.dram = ttnn_mod.DRAM_MEMORY_CONFIG
        self.grid = device.compute_with_storage_grid_size()
        self.kc_exact = ttnn_mod.WormholeComputeKernelConfig(
            math_fidelity=ttnn_mod.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        fid_map = {
            "lofi": ttnn_mod.MathFidelity.LoFi,
            "hifi2": ttnn_mod.MathFidelity.HiFi2,
            "hifi4": ttnn_mod.MathFidelity.HiFi4,
        }
        if fidelity not in fid_map:
            raise ValueError(f"unsupported fidelity {fidelity!r}")
        self.kc = ttnn_mod.WormholeComputeKernelConfig(
            math_fidelity=fid_map[fidelity],
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.active_layers = (
            range(self.cfg.num_layers) if layers is None else sorted(int(i) for i in layers)
        )
        self.rank_pad = pad_to_tile(self.cfg.adaln_rank)
        self._allocated: list[Any] = []
        self._rot_half_w = (
            self._up(_rotate_half_matrix(self.cfg.rotary_dim), fmt="bf16")
            if self.cfg.rotary_dim != TILE and self.cfg.rotary_dim % (TILE * 2) != 0
            else None
        )
        self._load_weights()

    def _track(self, tensor: Any) -> Any:
        self._allocated.append(tensor)
        return tensor

    def _free(self, *tensors: Any) -> None:
        dealloc = getattr(self.ttnn, "deallocate", None)
        if dealloc is None:
            return
        for t in tensors:
            if t is not None:
                dealloc(t)

    def _ttnn_dtype(self, fmt: str) -> Any:
        ttnn = self.ttnn
        return {
            "bf16": ttnn.bfloat16,
            "bfp8": ttnn.bfloat8_b,
            "bfp4": ttnn.bfloat4_b,
            "fp32": ttnn.float32,
        }[fmt]

    def _up(self, t: torch.Tensor, *, fmt: str = "bf16", layout: Any = None) -> Any:
        ttnn = self.ttnn
        src = t.float() if fmt == "fp32" else t.to(torch.bfloat16)
        return self._track(
            ttnn.from_torch(
                src.contiguous(),
                dtype=self._ttnn_dtype(fmt),
                layout=layout or ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=self.dram,
            )
        )

    def _up_matrix(self, w: torch.Tensor, fmt: str) -> Any:
        if fmt == "fp32":
            return self._up(w.T.contiguous(), fmt="fp32")
        if self._use_ops:
            from .. import ops

            return self._track(ops.matrix(self.device, w, fmt, kernel=False))
        ttnn = self.ttnn
        return self._track(
            ttnn.as_tensor(
                w.T.contiguous(),
                dtype=self._ttnn_dtype(fmt),
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=self.dram,
            )
        )

    def _up_norm(self, w: torch.Tensor) -> Any:
        if self._use_ops:
            from .. import ops

            return self._track(ops.norm_weight(self.device, w))
        ttnn = self.ttnn
        dim = w.numel()
        return self._track(
            ttnn.from_torch(
                w.to(torch.bfloat16).reshape(1, 1, pad_to_tile(dim) // TILE, TILE).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
                memory_config=self.dram,
            )
        )

    def _up_row(self, v: torch.Tensor, *, fmt: str = "bf16") -> Any:
        return self._up(v.reshape(1, 1, 1, -1), fmt=fmt)

    def _up_adaln_weight(self, w: torch.Tensor) -> Any:
        # w is [out_dim, rank]; transpose to [rank, out_dim] and zero-pad rows to rank_pad (32).
        wt = w.float().T.contiguous()
        if wt.shape[0] < self.rank_pad:
            wt = F.pad(wt, (0, 0, 0, self.rank_pad - wt.shape[0]))
        return self._up(wt, fmt="fp32")

    def _rms_norm(self, x: Any, weight: Any) -> Any:
        if self._use_ops:
            from .. import ops

            return ops.rms_norm(x, weight, self.cfg.eps)
        return self.ttnn.rms_norm(
            x,
            epsilon=self.cfg.eps,
            weight=weight,
            compute_kernel_config=self.kc_exact,
            memory_config=self.dram,
        )

    def _load_weights(self) -> None:
        ex, c = self.export, self.cfg
        # Stream non-block tensors (each host tensor freed immediately after upload).
        self.adaln_t_table = ex.get("adaln_t_table").float().contiguous()
        self.rope_inv_freq = ex.get("rope.inv_freq").float().contiguous()
        self.cond_w = self._up_matrix(ex.get("condition_proj.weight"), "bf16")
        self.cond_b = self._up_row(ex.get("condition_proj.bias"), fmt="bf16")
        self.patch_w = self._up_matrix(ex.get("video_patch_proj.weight").float(), "fp32")
        self.patch_b = self._up_row(ex.get("video_patch_proj.bias").float(), fmt="fp32")
        self.refiner_final_norm = self._up_norm(ex.get("token_refiner.final_norm.weight"))

        self.final_adaln_w = self._up_adaln_weight(ex.get("final_layer.adaln_proj.linear.weight"))
        self.final_adaln_b = self._up_row(ex.get("final_layer.adaln_proj.linear.bias"), fmt="fp32")
        self.final_norm = self._up_norm(ex.get("final_layer.norm.weight"))
        # Pre-materialize the 6 delta-decoded PDD heads on device in FP32 (6 * 96 * 5376 ~ 12 MB).
        vout_w = ex.get("final_layer.video_out.weight").float()
        vout_b = ex.get("final_layer.video_out.bias").float()
        self.pdd_heads: list[tuple[Any, Any]] = []
        for s in range(c.pdd_steps):
            hw, hb = resolve_pdd_head(
                vout_w, vout_b, step_idx=s, pdd_steps=c.pdd_steps, patch_dim=c.patch_dim
            )
            self.pdd_heads.append(
                (self._up(hw.T.contiguous(), fmt="fp32"), self._up_row(hb, fmt="fp32"))
            )
        del vout_w, vout_b

        self.refiner_blocks: list[dict[str, Any]] = []
        for i in range(c.num_refiner_layers):
            self.refiner_blocks.append(self._load_block("token_refiner.blocks", i, has_adaln=False))

        self.blocks: dict[int, dict[str, Any]] = {}
        for i in self.active_layers:
            self.blocks[i] = self._load_block("blocks", i, has_adaln=True)

    def _load_block(self, kind: str, idx: int, *, has_adaln: bool) -> dict[str, Any]:
        ex = self.export
        p = f"{kind}.{idx}"
        blk: dict[str, Any] = {
            "norm1": self._up_norm(ex.get(f"{p}.norm1.weight")),
            "norm2": self._up_norm(ex.get(f"{p}.norm2.weight")),
            "q_norm": self._up_norm(ex.get(f"{p}.attn.q_norm.weight")),
            "k_norm": self._up_norm(ex.get(f"{p}.attn.k_norm.weight")),
        }
        for proj, slot in (
            ("attn.qkv_proj", "qkv_w"),
            ("attn.out_proj", "out_w"),
            ("mlp.fc1", "fc1_w"),
            ("mlp.fc2", "fc2_w"),
        ):
            fmt = self.formats[(kind, idx, proj)]
            w = ex.get(f"{p}.{proj}.weight")
            blk[slot] = self._up_matrix(w, fmt)
            del w
        if has_adaln:
            aw = ex.get(f"{p}.adaln_proj.linear.weight")
            ab = ex.get(f"{p}.adaln_proj.linear.bias")
            blk["adaln_w"] = self._up_adaln_weight(aw)
            blk["adaln_b"] = self._up_row(ab, fmt="fp32")
            del aw, ab
        return blk

    def _sdpa_cfg(self, seq_pad: int) -> Any:
        k_chunk = next((v for v in (128, 64, 32) if seq_pad % v == 0), 32)
        q_chunk = 64 if seq_pad % 64 == 0 else 32
        return self.ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid,
            q_chunk_size=q_chunk,
            k_chunk_size=k_chunk,
            exp_approx_mode=False,
        )

    def _apply_partial_rope(
        self, x: Any, cos_full: Any, sin_full: Any, heads: int, seq_pad: int
    ) -> Any:
        ttnn, c = self.ttnn, self.cfg
        x_rot = ttnn.slice(x, [0, 0, 0, 0], [1, heads, seq_pad, c.rotary_dim])
        if self._rot_half_w is not None:
            x_rh = ttnn.linear(
                x_rot,
                self._rot_half_w,
                compute_kernel_config=self.kc_exact,
                dtype=ttnn.bfloat16,
                memory_config=self.dram,
            )
            t1 = ttnn.multiply(x_rot, cos_full, memory_config=self.dram)
            t2 = ttnn.multiply(x_rh, sin_full, memory_config=self.dram)
            rot = ttnn.add(t1, t2, memory_config=self.dram)
            self._free(x_rh, t1, t2)
        else:
            rot = ttnn.experimental.rotary_embedding_hf(
                x_rot, cos_full, sin_full, is_decode_mode=False
            )
        self._free(x_rot)
        if c.rotary_dim < c.head_dim:
            x_pass = ttnn.slice(x, [0, 0, 0, c.rotary_dim], [1, heads, seq_pad, c.head_dim])
            out = ttnn.concat([rot, x_pass], dim=-1)
            self._free(rot, x_pass)
            return out
        return rot

    def _run_attn(
        self,
        blk: dict[str, Any],
        x: Any,
        seq_pad: int,
        cos_full: Any = None,
        sin_full: Any = None,
        attn_mask: Any = None,
    ) -> Any:
        ttnn, c = self.ttnn, self.cfg
        qkv = ttnn.linear(
            x,
            blk["qkv_w"],
            compute_kernel_config=self.kc,
            dtype=ttnn.bfloat16,
            memory_config=self.dram,
        )
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=c.num_heads,
            num_kv_heads=c.num_kv_heads,
            transpose_k_heads=False,
            memory_config=self.dram,
        )
        self._free(qkv)
        qn = self._rms_norm(q, blk["q_norm"])
        kn = self._rms_norm(k, blk["k_norm"])
        self._free(q, k)
        if cos_full is not None and sin_full is not None:
            q = self._apply_partial_rope(qn, cos_full, sin_full, c.num_heads, seq_pad)
            k = self._apply_partial_rope(kn, cos_full, sin_full, c.num_kv_heads, seq_pad)
            self._free(qn, kn)
        else:
            q, k = qn, kn
        if c.num_kv_heads != c.num_heads:
            rep = c.num_heads // c.num_kv_heads
            k_rep = ttnn.repeat_interleave(k, rep, dim=1)
            v_rep = ttnn.repeat_interleave(v, rep, dim=1)
            self._free(k, v)
            k, v = k_rep, v_rep
        sdpa_kw = {"attn_mask": attn_mask} if attn_mask is not None else {}
        att = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            scale=c.head_dim**-0.5,
            program_config=self._sdpa_cfg(seq_pad),
            compute_kernel_config=self.kc_exact,
            memory_config=self.dram,
            **sdpa_kw,
        )
        self._free(q, k, v)
        cat = ttnn.experimental.nlp_concat_heads(att, memory_config=self.dram)
        self._free(att)
        out = ttnn.linear(
            cat,
            blk["out_w"],
            compute_kernel_config=self.kc,
            dtype=ttnn.bfloat16,
            memory_config=self.dram,
        )
        self._free(cat)
        return out

    def _run_mlp(self, blk: dict[str, Any], x: Any, seq_pad: int) -> Any:
        ttnn, c = self.ttnn, self.cfg
        fc1 = ttnn.linear(
            x,
            blk["fc1_w"],
            compute_kernel_config=self.kc,
            dtype=ttnn.bfloat16,
            memory_config=self.dram,
        )
        gate = ttnn.slice(fc1, [0, 0, 0, 0], [1, 1, seq_pad, c.ffn_dim])
        up = ttnn.slice(fc1, [0, 0, 0, c.ffn_dim], [1, 1, seq_pad, 2 * c.ffn_dim])
        self._free(fc1)
        sg = ttnn.silu(gate)
        self._free(gate)
        act = ttnn.multiply(sg, up, memory_config=self.dram)
        self._free(sg, up)
        out = ttnn.linear(
            act,
            blk["fc2_w"],
            compute_kernel_config=self.kc,
            dtype=ttnn.bfloat16,
            memory_config=self.dram,
        )
        self._free(act)
        return out

    def _temp_up(self, t: torch.Tensor, *, fmt: str = "bf16") -> Any:
        ttnn = self.ttnn
        src = t.float() if fmt == "fp32" else t.to(torch.bfloat16)
        return ttnn.from_torch(
            src.contiguous(),
            dtype=self._ttnn_dtype(fmt),
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=self.dram,
        )

    def _eval_t_emb_device(self, t_val: float) -> Any:
        t_emb = eval_adaln_t_curve(self.adaln_t_table, t_val)  # [1, rank]
        if t_emb.shape[-1] < self.rank_pad:
            t_emb = F.pad(t_emb, (0, self.rank_pad - t_emb.shape[-1]))
        return self._temp_up(t_emb.reshape(1, 1, 1, self.rank_pad), fmt="fp32")

    def refine_text(self, raw_layer50: torch.Tensor) -> torch.Tensor:
        """Run `condition_proj` + 2 `token_refiner` blocks on device -> `[T, hidden_size]` BF16."""
        ttnn, c = self.ttnn, self.cfg
        text_len = raw_layer50.shape[1]
        seq_pad = pad_to_tile(text_len)
        x_host = raw_layer50[0].to(torch.bfloat16)
        if seq_pad > text_len:
            x_host = F.pad(x_host, (0, 0, 0, seq_pad - text_len))
            mask = torch.zeros((1, 1, seq_pad, seq_pad), dtype=torch.bfloat16)
            mask[..., text_len:] = -1e4
            d_mask = self._temp_up(mask, fmt="bf16")
        else:
            d_mask = None
        d_x_in = self._temp_up(x_host.reshape(1, 1, seq_pad, c.text_dim), fmt="bf16")
        d_x = ttnn.linear(
            d_x_in,
            self.cond_w,
            bias=self.cond_b,
            compute_kernel_config=self.kc_exact,
            dtype=ttnn.bfloat16,
            memory_config=self.dram,
        )
        self._free(d_x_in)
        for blk in self.refiner_blocks:
            n1 = self._rms_norm(d_x, blk["norm1"])
            att = self._run_attn(blk, n1, seq_pad, attn_mask=d_mask)
            self._free(n1)
            d_next = ttnn.add(d_x, att, memory_config=self.dram)
            self._free(d_x, att)
            d_x = d_next

            n2 = self._rms_norm(d_x, blk["norm2"])
            mlp = self._run_mlp(blk, n2, seq_pad)
            self._free(n2)
            d_next = ttnn.add(d_x, mlp, memory_config=self.dram)
            self._free(d_x, mlp)
            d_x = d_next
        self._free(d_mask)
        d_out = self._rms_norm(d_x, self.refiner_final_norm)
        self._free(d_x)
        out = ttnn.to_torch(d_out).reshape(seq_pad, c.hidden_size)[:text_len].to(torch.bfloat16)
        self._free(d_out)
        return out.contiguous()

    def forward_step(
        self,
        latent_img: torch.Tensor,
        refined_text: torch.Tensor,
        step_idx: int,
    ) -> torch.Tensor:
        """Execute one PDD denoising step on device -> FP32 velocity `[1, C, H_lat, W_lat]`."""
        ttnn, c = self.ttnn, self.cfg
        _, _, lat_h, lat_w = latent_img.shape
        ph, pw = lat_h // c.patch_size, lat_w // c.patch_size
        n_img = ph * pw
        text_len = refined_text.shape[0]
        seq_valid = n_img + text_len
        seq_pad = pad_to_tile(seq_valid)
        sigma = c.pdd_sigmas[step_idx]
        t_val = 1.0 - sigma

        # Place image patches first [0:n_img] so the final image slice is tile-aligned at row 0.
        vid_rows = patchify_image(latent_img.float(), c.patch_size)
        d_vid_in = self._temp_up(vid_rows.reshape(1, 1, n_img, c.patch_dim), fmt="fp32")
        d_vid = ttnn.linear(
            d_vid_in,
            self.patch_w,
            bias=self.patch_b,
            compute_kernel_config=self.kc_exact,
            dtype=ttnn.bfloat16,
            memory_config=self.dram,
        )
        self._free(d_vid_in)
        txt_rows = refined_text.to(torch.bfloat16)
        if seq_pad > seq_valid:
            txt_rows = F.pad(txt_rows, (0, 0, 0, seq_pad - seq_valid))
        n_txt_pad = txt_rows.shape[0]
        if n_img % TILE == 0 and n_txt_pad % TILE == 0:
            d_txt = self._temp_up(txt_rows.reshape(1, 1, n_txt_pad, c.hidden_size), fmt="bf16")
            d_h = ttnn.concat([d_vid, d_txt], dim=2)
            self._free(d_vid, d_txt)
        else:
            d_vid_rm = ttnn.to_layout(d_vid, ttnn.ROW_MAJOR_LAYOUT)
            self._free(d_vid)
            d_txt_rm = ttnn.from_torch(
                txt_rows.reshape(1, 1, n_txt_pad, c.hidden_size).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
                memory_config=self.dram,
            )
            d_h_rm = ttnn.concat([d_vid_rm, d_txt_rm], dim=2)
            self._free(d_vid_rm, d_txt_rm)
            d_h = ttnn.to_layout(d_h_rm, ttnn.TILE_LAYOUT)
            self._free(d_h_rm)

        # Build [video, text, pad] positions matching exact (t, h, w) coordinates.
        pos_orig = build_t2i_positions(text_len, lat_h, lat_w, c.patch_size)
        pos_reordered = torch.cat([pos_orig[text_len:], pos_orig[:text_len]], dim=0)
        cos_h, sin_h = build_dit_rope(pos_reordered, self.rope_inv_freq)
        if seq_pad > seq_valid:
            cos_h = F.pad(cos_h, (0, 0, 0, seq_pad - seq_valid), value=1.0)
            sin_h = F.pad(sin_h, (0, 0, 0, seq_pad - seq_valid), value=0.0)
            mask = torch.zeros((1, 1, seq_pad, seq_pad), dtype=torch.bfloat16)
            mask[..., seq_valid:] = -1e4
            d_mask = self._temp_up(mask, fmt="bf16")
        else:
            d_mask = None
        d_cos = self._temp_up(
            torch.cat([cos_h, cos_h], dim=-1).reshape(1, 1, seq_pad, c.rotary_dim), fmt="bf16"
        )
        d_sin = self._temp_up(
            torch.cat([sin_h, sin_h], dim=-1).reshape(1, 1, seq_pad, c.rotary_dim), fmt="bf16"
        )

        # Tag masks: tag 0 (video) on [0:n_img], tag 1 (text) on [n_img:n_img+text_len].
        m_vid = torch.zeros((1, 1, seq_pad, 1), dtype=torch.bfloat16)
        m_txt = torch.zeros((1, 1, seq_pad, 1), dtype=torch.bfloat16)
        m_vid[:, :, :n_img, :] = 1.0
        m_txt[:, :, n_img:seq_valid, :] = 1.0
        d_mvid = self._temp_up(m_vid, fmt="bf16")
        d_mtxt = self._temp_up(m_txt, fmt="bf16")

        d_temb = self._eval_t_emb_device(t_val)
        h_dim = c.hidden_size

        def _mod_slice(mods: Any, tag: int, vec: int) -> Any:
            s0 = (tag * 6 + vec) * h_dim
            v = ttnn.slice(mods, [0, 0, 0, s0], [1, 1, 1, s0 + h_dim])
            out = ttnn.typecast(v, ttnn.bfloat16)
            self._free(v)
            return out

        def _combine(v_vid: Any, v_txt: Any) -> Any:
            p_vid = ttnn.multiply(d_mvid, v_vid, memory_config=self.dram)
            p_txt = ttnn.multiply(d_mtxt, v_txt, memory_config=self.dram)
            out = ttnn.add(p_vid, p_txt, memory_config=self.dram)
            self._free(v_vid, v_txt, p_vid, p_txt)
            return out

        for i in self.active_layers:
            blk = self.blocks[i]
            mods = ttnn.linear(
                d_temb,
                blk["adaln_w"],
                bias=blk["adaln_b"],
                compute_kernel_config=self.kc_exact,
                dtype=ttnn.float32,
                memory_config=self.dram,
            )
            shift_a = _combine(_mod_slice(mods, 0, 0), _mod_slice(mods, 1, 0))
            sv_a, st_a = _mod_slice(mods, 0, 1), _mod_slice(mods, 1, 1)
            scale_a = _combine(ttnn.add(sv_a, 1.0), ttnn.add(st_a, 1.0))
            self._free(sv_a, st_a)
            gate_a = _combine(_mod_slice(mods, 0, 2), _mod_slice(mods, 1, 2))
            hn = self._rms_norm(d_h, blk["norm1"])
            hn_s = ttnn.multiply(hn, scale_a, memory_config=self.dram)
            hn_mod = ttnn.add(hn_s, shift_a, memory_config=self.dram)
            self._free(hn, hn_s, scale_a, shift_a)
            attn_out = self._run_attn(blk, hn_mod, seq_pad, d_cos, d_sin, d_mask)
            self._free(hn_mod)
            attn_g = ttnn.multiply(attn_out, gate_a, memory_config=self.dram)
            d_h_next = ttnn.add(d_h, attn_g, memory_config=self.dram)
            self._free(d_h, attn_out, attn_g, gate_a)
            d_h = d_h_next

            shift_m = _combine(_mod_slice(mods, 0, 3), _mod_slice(mods, 1, 3))
            sv_m, st_m = _mod_slice(mods, 0, 4), _mod_slice(mods, 1, 4)
            scale_m = _combine(ttnn.add(sv_m, 1.0), ttnn.add(st_m, 1.0))
            self._free(sv_m, st_m)
            gate_m = _combine(_mod_slice(mods, 0, 5), _mod_slice(mods, 1, 5))
            self._free(mods)
            hn2 = self._rms_norm(d_h, blk["norm2"])
            hn2_s = ttnn.multiply(hn2, scale_m, memory_config=self.dram)
            hn2_mod = ttnn.add(hn2_s, shift_m, memory_config=self.dram)
            self._free(hn2, hn2_s, scale_m, shift_m)
            mlp_out = self._run_mlp(blk, hn2_mod, seq_pad)
            self._free(hn2_mod)
            mlp_g = ttnn.multiply(mlp_out, gate_m, memory_config=self.dram)
            d_h_next = ttnn.add(d_h, mlp_g, memory_config=self.dram)
            self._free(d_h, mlp_out, mlp_g, gate_m)
            d_h = d_h_next

        self._free(d_cos, d_sin, d_mask, d_mvid, d_mtxt)

        # Final AdaLN + PDD fused output head on [0:n_img].
        d_img_raw = ttnn.slice(d_h, [0, 0, 0, 0], [1, 1, n_img, h_dim])
        self._free(d_h)
        d_img_n = self._rms_norm(d_img_raw, self.final_norm)
        self._free(d_img_raw)
        d_img = ttnn.typecast(d_img_n, ttnn.float32)
        self._free(d_img_n)
        fmods = ttnn.linear(
            d_temb,
            self.final_adaln_w,
            bias=self.final_adaln_b,
            compute_kernel_config=self.kc_exact,
            dtype=ttnn.float32,
            memory_config=self.dram,
        )
        self._free(d_temb)
        f_shift = ttnn.slice(fmods, [0, 0, 0, 0], [1, 1, 1, h_dim])
        f_scale_raw = ttnn.slice(fmods, [0, 0, 0, h_dim], [1, 1, 1, 2 * h_dim])
        f_scale = ttnn.add(f_scale_raw, 1.0)
        self._free(fmods, f_scale_raw)
        d_img_s = ttnn.multiply(d_img, f_scale, memory_config=self.dram)
        d_img_mod = ttnn.add(d_img_s, f_shift, memory_config=self.dram)
        self._free(d_img, d_img_s, f_scale, f_shift)

        head_w, head_b = self.pdd_heads[step_idx]
        d_vel = ttnn.linear(
            d_img_mod,
            head_w,
            bias=head_b,
            compute_kernel_config=self.kc_exact,
            dtype=ttnn.float32,
            memory_config=self.dram,
        )
        self._free(d_img_mod)
        vel_rows = ttnn.to_torch(d_vel).float().reshape(n_img, c.patch_dim)
        self._free(d_vel)
        return unpatchify_image(vel_rows, ph, pw, c.latent_channels, c.patch_size)

    def generate_latent(
        self,
        raw_layer50: torch.Tensor,
        height: int,
        width: int,
        *,
        seed: int = 42,
        steps: int | None = None,
    ) -> torch.Tensor:
        """Run the 6-step PDD Euler schedule on device and return the FP32 latent."""
        c = self.cfg
        n_steps = c.pdd_steps if steps is None else int(steps)
        if not 1 <= n_steps <= c.pdd_steps:
            raise ValueError(f"steps must be in 1..{c.pdd_steps}, got {n_steps}")
        if height % 32 != 0 or width % 32 != 0:
            raise ValueError(f"height ({height}) and width ({width}) must be multiples of 32")
        lat_h, lat_w = height // 16, width // 16
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        latent = torch.randn(
            (1, c.latent_channels, lat_h, lat_w), generator=gen, dtype=torch.float32
        )
        refined = self.refine_text(raw_layer50)
        sigmas = c.pdd_sigmas
        for step_idx in range(n_steps):
            sigma, sigma_next = sigmas[step_idx], sigmas[step_idx + 1]
            vel = self.forward_step(latent, refined, step_idx)
            latent = latent + (sigma - sigma_next) * vel
        return latent

    def close(self) -> None:
        """Release all device-resident weight tensors."""
        dealloc = getattr(self.ttnn, "deallocate", None)
        if dealloc is not None:
            for tensor in self._allocated:
                try:
                    dealloc(tensor)
                except Exception:  # noqa: BLE001, S110
                    pass
        self._allocated.clear()


# --- CLI entry point for `tensix-runner minimax-h3-image` ----------------------------------------


def run_cli(args: Any) -> int:
    """Execute `tensix-runner minimax-h3-image` (dry-run/budget, host torch, or Tensix device)."""
    from .. import image_api

    ex = Export(args.export)
    dev = None
    dit = None
    vae_runner: Any = None
    try:
        cfg = validate_export_layout(ex)
        budget = estimate_dram_budget(
            cfg,
            variant=ex.manifest.get("variant") or cfg.precision_recipe,
            height=args.height,
            width=args.width,
            text_len=args.text_len,
            formats=getattr(ex, "minimax_formats", None),
        )
        if args.budget or args.dry_run:
            summary = {
                "export": str(ex.root),
                "model_type": ex.model_type,
                "precision_recipe": budget.variant,
                "tensors": len(ex.weight_map),
                "packed_matrices": len(ex.records) if ex.records else 0,
                "layers": cfg.num_layers,
                "refiner_layers": cfg.num_refiner_layers,
                "pdd_steps": cfg.pdd_steps,
                "adaln_rank": cfg.adaln_rank,
                "dram_budget": budget.to_dict(),
            }
            print(json.dumps(summary, indent=2))
            return 0 if budget.fits_single_chip else 1

        if not args.taps and not (args.prompt and args.text_encoder):
            raise SystemExit(
                "Provide --taps FILE (precomputed layer-50 embeddings) or both "
                "--prompt TEXT and --text-encoder DIR."
            )
        if not args.out and not args.out_latent:
            raise SystemExit("Provide --out FILE.png and/or --out-latent FILE.safetensors.")
        if args.out and not args.vae:
            raise SystemExit("Writing --out FILE.png requires --vae DIR (24L ViT Image VAE).")

        taps = (
            load_text_taps(args.taps, expected_dim=cfg.text_dim)
            if args.taps
            else extract_qwen3_vl_layer50_taps(args.text_encoder, args.prompt)
        )

        if args.backend == "torch":
            ref_dit = MiniMaxH3ImageDiTRef(ex, cfg, device="cpu", compute_dtype=torch.bfloat16)
            latent = ref_dit.generate_latent(
                taps, args.height, args.width, seed=args.seed, steps=args.steps
            )
            if args.out:
                vae_sd, vae_cfg = load_vae_state_dict(args.vae)
                vae_runner = MiniMaxH3VAEDecoderRef(vae_sd, vae_cfg, device="cpu")
        else:
            from ..device import info, open_device

            dev = open_device(args.device_id)
            print(f"device: {info(dev)}", flush=True)
            dit = MiniMaxH3ImageDiT(ex, dev)
            latent = dit.generate_latent(
                taps, args.height, args.width, seed=args.seed, steps=args.steps
            )
            if args.out:
                # Release DiT DRAM (~19-21 GiB) before loading the FP32 VAE (~1.7 GiB) on 1 chip.
                dit.close()
                dit = None
                vae_sd, vae_cfg = load_vae_state_dict(args.vae)
                vae_runner = MiniMaxH3VAEDecoderTT(vae_sd, vae_cfg, dev)

        if args.out_latent:
            save_file({"latent": latent.float().contiguous()}, args.out_latent)
            print(f"wrote latent {tuple(latent.shape)} -> {args.out_latent}", flush=True)
        if args.out and vae_runner is not None:
            rgb = vae_runner.decode_rgb8(latent)
            png = image_api.encode_png(bytes(rgb.numpy().tobytes()), args.width, args.height)
            image_api.write_png_atomic(args.out, png, cancelled=lambda: False)
            print(f"wrote PNG {args.width}x{args.height} -> {args.out}", flush=True)
        return 0
    finally:
        try:
            if vae_runner is not None and hasattr(vae_runner, "close"):
                vae_runner.close()
            if dit is not None:
                dit.close()
            if dev is not None:
                import ttnn

                ttnn.close_device(dev)
        finally:
            ex.close()
