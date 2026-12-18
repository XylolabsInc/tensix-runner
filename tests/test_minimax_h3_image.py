# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host unit and mock-TTNN parity tests for MiniMax-H3-Image pruned DiT and 24L ViT VAE."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file

from tensix_runner import cli, models
from tensix_runner.bfp import bfp
from tensix_runner.export import Export, ExportError
from tensix_runner.models import minimax_h3_image as mmx

# --- Exact tensix-bfp-tiles v1 encoder (self-contained for host tests) ---------------------------


def _encode_bfp_tiles(w_out_in: torch.Tensor, fmt: str) -> tuple[torch.Tensor, dict]:
    """Encode a 2D [out, in] matrix into transposed tensix-bfp-tiles v1 U8 bytes + record."""
    from tensix_runner import packed_export

    k = 7 if fmt == "bfp8" else 3
    m_t = bfp(w_out_in.T.contiguous().float(), k)  # [in, out] on exact BFP grid
    r, c = m_t.shape
    faces = (
        m_t.reshape(r // 32, 2, 16, c // 32, 2, 16)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(-1, 4, 16, 16)
        .contiguous()
    )
    bits = faces.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    shared = exp.amax(-1, keepdim=True)
    m = ((bits & 0x7FFFFF) | 0x800000) >> (shared - exp).clamp(max=31)
    shift = 24 - k
    rest = m & ((1 << shift) - 1)
    m = m >> shift
    tie = 1 << (shift - 1)
    m = m + ((rest > tie) | ((rest == tie) & ((m & 1) == 1))).to(torch.int32)
    m = m.clamp(max=(1 << k) - 1)
    m = torch.where(exp == 0, torch.zeros_like(m), m)
    sign = ((bits < 0) & (m != 0)).to(torch.int32)
    codes = ((sign << k) | m).to(torch.uint8).reshape(faces.shape[0], 1024)
    if k == 3:
        codes = codes[:, 0::2] | (codes[:, 1::2] << 4)
    tile_bytes = torch.cat([shared.squeeze(-1).to(torch.uint8).reshape(-1, 64), codes], dim=1)
    tile_bytes = tile_bytes.contiguous()
    decoded = packed_export._matrix(tile_bytes, fmt, [r, c]).T.contiguous()
    digest = hashlib.sha256(decoded.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
    rec = {
        "format": fmt,
        "stored_shape": list(w_out_in.shape),
        "orientation": "transposed",
        "packed_shape": [r, c],
        "tiles": [r // 32, c // 32],
        "bytes": tile_bytes.numel(),
        "bf16_sha256": digest,
    }
    return tile_bytes, rec


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().float().reshape(-1)
    bf = b.detach().cpu().float().reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = (af.norm() * bf.norm()).clamp(min=1e-12)
    return float((af @ bf / denom).item())


# --- Faithful mock TT-NN backend for host end-to-end parity tests --------------------------------


class _MockTensor:
    def __init__(self, data: torch.Tensor, dtype_tag: str = "bf16", layout: str = "TILE"):
        self.data = data.contiguous()
        self.dtype_tag = dtype_tag
        self.layout = layout
        self.shape = tuple(data.shape)


class _MockTTNN:
    """Pure-PyTorch mock implementing the ttnn surface used by MiniMaxH3ImageDiT/VAE."""

    DRAM_MEMORY_CONFIG = "DRAM"
    TILE_LAYOUT = "TILE"
    ROW_MAJOR_LAYOUT = "ROW_MAJOR"
    bfloat16 = "bf16"
    bfloat8_b = "bfp8"
    bfloat4_b = "bfp4"
    float32 = "fp32"
    MathFidelity = SimpleNamespace(LoFi="lofi", HiFi2="hifi2", HiFi4="hifi4")

    def __init__(self) -> None:
        self.deallocated = 0
        self.experimental = SimpleNamespace(
            nlp_create_qkv_heads=self._nlp_create_qkv_heads,
            nlp_concat_heads=self._nlp_concat_heads,
            rotary_embedding_hf=self._rotary_embedding_hf,
        )
        self.transformer = SimpleNamespace(
            scaled_dot_product_attention=self._sdpa,
        )

    @staticmethod
    def WormholeComputeKernelConfig(**kw):
        return SimpleNamespace(**kw)

    @staticmethod
    def SDPAProgramConfig(**kw):
        return SimpleNamespace(**kw)

    def _cast(self, t: torch.Tensor, dtype: str) -> torch.Tensor:
        if dtype == "fp32":
            return t.float()
        if dtype == "bf16":
            return t.to(torch.bfloat16)
        if dtype == "bfp8":
            return bfp(t.float(), 7).to(torch.bfloat16)
        if dtype == "bfp4":
            return bfp(t.float(), 3).to(torch.bfloat16)
        raise ValueError(dtype)

    def from_torch(
        self, tensor: torch.Tensor, *, dtype="bf16", layout="TILE", **_kw
    ) -> _MockTensor:
        return _MockTensor(self._cast(tensor, dtype), dtype, layout)

    def as_tensor(self, tensor: torch.Tensor, *, dtype="bf16", layout="TILE", **_kw) -> _MockTensor:
        return _MockTensor(self._cast(tensor, dtype), dtype, layout)

    def to_layout(self, tensor: _MockTensor, layout: str) -> _MockTensor:
        return _MockTensor(tensor.data.clone(), tensor.dtype_tag, layout)

    def to_torch(self, tensor: _MockTensor) -> torch.Tensor:
        return tensor.data.clone()

    def deallocate(self, _tensor: _MockTensor) -> None:
        self.deallocated += 1

    def typecast(self, x: _MockTensor, dtype: str) -> _MockTensor:
        return _MockTensor(self._cast(x.data, dtype), dtype)

    def linear(self, x: _MockTensor, w: _MockTensor, *, bias=None, dtype=None, **_kw):
        out_dt = dtype or x.dtype_tag
        res = x.data.float() @ w.data.float()
        if bias is not None:
            res = res + bias.data.float()
        return _MockTensor(self._cast(res, out_dt), out_dt)

    def add(self, a: _MockTensor, b, **_kw) -> _MockTensor:
        bv = b.data.float() if isinstance(b, _MockTensor) else float(b)
        return _MockTensor(self._cast(a.data.float() + bv, a.dtype_tag), a.dtype_tag)

    def multiply(self, a: _MockTensor, b, **_kw) -> _MockTensor:
        bv = b.data.float() if isinstance(b, _MockTensor) else float(b)
        return _MockTensor(self._cast(a.data.float() * bv, a.dtype_tag), a.dtype_tag)

    def silu(self, x: _MockTensor) -> _MockTensor:
        return _MockTensor(self._cast(F.silu(x.data.float()), x.dtype_tag), x.dtype_tag)

    def rms_norm(self, x: _MockTensor, *, epsilon=1e-5, weight=None, **_kw) -> _MockTensor:
        w = weight.data.reshape(-1) if weight is not None else None
        out = mmx.rms_norm_torch(x.data, w, epsilon)
        return _MockTensor(self._cast(out, x.dtype_tag), x.dtype_tag)

    def layer_norm(
        self, x: _MockTensor, *, epsilon=1e-5, weight=None, bias=None, **_kw
    ) -> _MockTensor:
        w = weight.data.float().reshape(-1) if weight is not None else None
        b = bias.data.float().reshape(-1) if bias is not None else None
        out = F.layer_norm(x.data.float(), (x.data.shape[-1],), w, b, eps=epsilon)
        return _MockTensor(self._cast(out, x.dtype_tag), x.dtype_tag)

    def slice(self, x: _MockTensor, starts, ends) -> _MockTensor:
        idx = tuple(slice(s, e) for s, e in zip(starts, ends, strict=True))
        return _MockTensor(x.data[idx].contiguous(), x.dtype_tag)

    def concat(self, tensors, dim=0) -> _MockTensor:
        layouts = {t.layout for t in tensors}
        assert len(layouts) == 1, f"concat layout mismatch: {layouts}"
        layout = next(iter(layouts))
        if layout == self.TILE_LAYOUT and dim in (2, -2, 3, -1):
            for t in tensors:
                assert t.data.shape[dim] % mmx.TILE == 0, (
                    f"TILE_LAYOUT concat on dim={dim} requires multiples of {mmx.TILE}, "
                    f"got {t.shape}"
                )
        dt = tensors[0].dtype_tag
        return _MockTensor(torch.cat([t.data for t in tensors], dim=dim), dt, layout)

    def repeat_interleave(self, x: _MockTensor, repeats: int, dim: int = 1) -> _MockTensor:
        return _MockTensor(x.data.repeat_interleave(repeats, dim=dim), x.dtype_tag)

    def _nlp_create_qkv_heads(self, qkv: _MockTensor, *, num_heads, num_kv_heads, **_kw):
        # qkv: [1, 1, S, (num_heads + 2*num_kv_heads) * D]
        s = qkv.data.shape[2]
        d = qkv.data.shape[3] // (num_heads + 2 * num_kv_heads)
        q, k, v = qkv.data.split([num_heads * d, num_kv_heads * d, num_kv_heads * d], dim=-1)
        q = q.reshape(1, s, num_heads, d).transpose(1, 2).contiguous()
        k = k.reshape(1, s, num_kv_heads, d).transpose(1, 2).contiguous()
        v = v.reshape(1, s, num_kv_heads, d).transpose(1, 2).contiguous()
        return (
            _MockTensor(q, qkv.dtype_tag),
            _MockTensor(k, qkv.dtype_tag),
            _MockTensor(v, qkv.dtype_tag),
        )

    def _nlp_concat_heads(self, att: _MockTensor, **_kw) -> _MockTensor:
        # att: [1, H, S, D] -> [1, 1, S, H*D]
        b, h, s, d = att.data.shape
        out = att.data.transpose(1, 2).contiguous().reshape(b, 1, s, h * d)
        return _MockTensor(out, att.dtype_tag)

    def _rotary_embedding_hf(self, x: _MockTensor, cos: _MockTensor, sin: _MockTensor, **_kw):
        xf = x.data.float()
        half = xf.shape[-1] // 2
        rot_half = torch.cat([-xf[..., half:], xf[..., :half]], dim=-1)
        out = xf * cos.data.float() + rot_half * sin.data.float()
        return _MockTensor(self._cast(out, x.dtype_tag), x.dtype_tag)

    def _sdpa(
        self, q: _MockTensor, k: _MockTensor, v: _MockTensor, *, attn_mask=None, scale=None, **_kw
    ):
        mask = attn_mask.data.float() if attn_mask is not None else None
        out = F.scaled_dot_product_attention(
            q.data.float(), k.data.float(), v.data.float(), attn_mask=mask, scale=scale
        )
        return _MockTensor(self._cast(out, q.dtype_tag), q.dtype_tag)


# --- Synthetic export & VAE fixtures -------------------------------------------------------------


def _build_synthetic_dit_export(
    root: Path,
    *,
    variant: str = "bfp4-mixed",
    packed: bool = True,
    hidden_size: int = 128,
    num_heads: int = 2,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    ffn_dim: int = 256,
    num_layers: int = 2,
    num_refiner_layers: int = 1,
    text_dim: int = 96,
    latent_channels: int = 24,
    pdd_steps: int = 6,
    seed: int = 17,
) -> tuple[Path, mmx.MiniMaxH3ImageConfig]:
    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    cfg_dict = {
        "model_type": "minimax_h3_image_pruned_dit",
        "source_model": "MiniMaxAI/MiniMax-H3-Image",
        "source_revision": "8ced60068623def5b74b4d10558117cb61d6482d",
        "precision_recipe": variant,
        "hidden_size": hidden_size,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "ffn_dim": ffn_dim,
        "num_layers": num_layers,
        "num_refiner_layers": num_refiner_layers,
        "text_dim": text_dim,
        "latent_channels": latent_channels,
        "patch_size": 2,
        "pdd_steps": pdd_steps,
        "pdd_sigmas": list(mmx.PDD_SIGMAS),
        "adaln_rank": 8,
        "adaln_grid_size": 1025,
        "rope_inv_freq_len": 16,
        "qkv_layout": "contiguous_qkv",
    }
    cfg = mmx.MiniMaxH3ImageConfig.from_dict(cfg_dict)
    (root / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    def rand(shape, dtype=torch.bfloat16, scale=0.05):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype)

    shapes = mmx.expected_tensor_shapes(cfg)
    layers_man: dict[str, dict[str, dict[str, str]]] = {}
    pack_records: dict[str, dict] = {}
    shard_tensors: dict[str, torch.Tensor] = {}

    for i in range(num_refiner_layers):
        layers_man[f"token_refiner.{i}"] = {p: {"format": "bfp8"} for p in mmx.MAT_PROJS}
    for i in range(num_layers):
        layers_man[str(i)] = {
            p: {"format": "bfp4" if (variant == "bfp4-mixed" and p == "mlp.fc2") else "bfp8"}
            for p in mmx.MAT_PROJS
        }
    manifest = {
        "family": "minimax_h3_image_pruned",
        "variant": variant,
        "default_format": "bf16",
        "rounding": {"method": "rtn" if variant == "bfp8" else "sequential_teacher_student_obs_cd"},
        "source_revision": "8ced60068623def5b74b4d10558117cb61d6482d",
        "layers": layers_man,
    }
    (root / "quant4.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    fmt_map = mmx.parse_manifest_formats(manifest)
    packed_fmt_by_name = {mmx.tensor_name_for(k, i, p): f for (k, i, p), f in fmt_map.items()}

    for name, shape in shapes.items():
        if name in packed_fmt_by_name:
            fmt = packed_fmt_by_name[name]
            raw = rand(shape, dtype=torch.float32, scale=0.08)
            if packed:
                tiles, rec = _encode_bfp_tiles(raw, fmt)
                shard_tensors[name] = tiles
                pack_records[name] = rec
            else:
                k = 7 if fmt == "bfp8" else 3
                shard_tensors[name] = bfp(raw.T.contiguous(), k).T.contiguous().to(torch.bfloat16)
        elif name == "rope.inv_freq":
            shard_tensors[name] = torch.exp(
                -math.log(10000.0)
                * torch.arange(cfg.rope_inv_freq_len, dtype=torch.float32)
                / cfg.rope_inv_freq_len
            )
        elif name in (
            "adaln_t_table",
            "video_patch_proj.weight",
            "video_patch_proj.bias",
            "final_layer.video_out.weight",
            "final_layer.video_out.bias",
        ):
            shard_tensors[name] = rand(shape, dtype=torch.float32, scale=0.05)
        elif name.endswith(".adaln_proj.linear.weight"):
            shard_tensors[name] = rand(shape, dtype=torch.float16, scale=0.02)
        elif (
            name.endswith("norm.weight")
            or name.endswith("norm1.weight")
            or name.endswith("norm2.weight")
        ):
            shard_tensors[name] = torch.ones(shape, dtype=torch.bfloat16) + rand(shape, scale=0.02)
        else:
            shard_tensors[name] = rand(shape, dtype=torch.bfloat16, scale=0.02)

    shard_name = "model-00001-of-00001.safetensors"
    save_file(shard_tensors, root / shard_name)
    total_size = sum(t.numel() * t.element_size() for t in shard_tensors.values())
    index = {
        "metadata": {"total_size": total_size},
        "weight_map": {k: shard_name for k in sorted(shard_tensors)},
    }
    (root / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )
    if packed:
        pack_json = {
            "format": "tensix-bfp-tiles",
            "format_version": 1,
            "tile": [32, 32],
            "face": [16, 16],
            "tensors": pack_records,
        }
        (root / "tensix_pack.json").write_text(json.dumps(pack_json, indent=2), encoding="utf-8")
    return root, cfg


def _build_synthetic_vae(
    root: Path,
    *,
    num_layers: int = 2,
    width: int = 128,
    heads: int = 2,
    head_dim: int = 64,
    ffn_dim: int = 256,
    latent_channels: int = 24,
    patch_size: int = 16,
    tile_patches: int = 4,
    min_overlap: int = 1,
    seed: int = 23,
) -> tuple[Path, mmx.MiniMaxH3VAEConfig, dict[str, torch.Tensor]]:
    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    cfg_dict = {
        "latent_channels": latent_channels,
        "latents_mean": [0.05 * (i % 5 - 2) for i in range(latent_channels)],
        "latents_std": [0.8 + 0.05 * (i % 4) for i in range(latent_channels)],
        "tile_patches": tile_patches,
        "min_overlap": min_overlap,
        "vit_decoder_kwargs": {
            "num_layers": num_layers,
            "hidden_size": width,
            "num_attention_heads": heads,
            "head_dim": head_dim,
            "intermediate_size": ffn_dim,
            "patch_size": patch_size,
            "num_register_tokens": 4,
            "eps": 1e-5,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    def r(shape, scale=0.05):
        return torch.randn(shape, generator=gen, dtype=torch.float32) * scale

    sd: dict[str, torch.Tensor] = {
        "post_quant_conv.weight": r((latent_channels, latent_channels, 1, 1), 0.1),
        "post_quant_conv.bias": r((latent_channels,), 0.02),
        "decoder.x_embedder.weight": r((width, latent_channels), 0.08),
        "decoder.x_embedder.bias": r((width,), 0.02),
        "decoder.register_tokens": r((1, 4, width), 0.05),
        "decoder.norm_out.weight": torch.ones(width, dtype=torch.float32),
        "decoder.norm_out.bias": torch.zeros(width, dtype=torch.float32),
        "decoder.proj_out.weight": r((3 * patch_size * patch_size, width), 0.08),
        "decoder.proj_out.bias": r((3 * patch_size * patch_size,), 0.02),
    }
    for i in range(num_layers):
        p = f"decoder.transformer_blocks.{i}"
        sd[f"{p}.norm1.weight"] = torch.ones(width, dtype=torch.float32)
        sd[f"{p}.attn.to_qkv.weight"] = r((3 * width, width), 0.05)
        sd[f"{p}.attn.to_qkv.bias"] = r((3 * width,), 0.01)
        sd[f"{p}.attn.to_out.weight"] = r((width, width), 0.05)
        sd[f"{p}.attn.to_out.bias"] = r((width,), 0.01)
        sd[f"{p}.scale1"] = torch.full((width,), 0.25, dtype=torch.float32)
        sd[f"{p}.norm2.weight"] = torch.ones(width, dtype=torch.float32)
        sd[f"{p}.ff.w1.weight"] = r((2 * ffn_dim, width), 0.05)
        sd[f"{p}.ff.w1.bias"] = r((2 * ffn_dim,), 0.01)
        sd[f"{p}.ff.w2.weight"] = r((width, ffn_dim), 0.05)
        sd[f"{p}.ff.w2.bias"] = r((width,), 0.01)
        sd[f"{p}.scale2"] = torch.full((width,), 0.25, dtype=torch.float32)

    save_file(sd, root / "diffusion_pytorch_model.safetensors")
    return root, mmx.MiniMaxH3VAEConfig.from_dict(cfg_dict), sd


# --- Tests ---------------------------------------------------------------------------------------


def test_zero_ttnn_import_at_module_load():
    """Importing minimax_h3_image, export, models, and cli must never touch ttnn."""
    code = (
        "import sys\n"
        "sys.modules['ttnn'] = None\n"
        "from tensix_runner import cli, export, models\n"
        "from tensix_runner.models import minimax_h3_image as mmx\n"
        "cfg = mmx.MiniMaxH3ImageConfig()\n"
        "b = mmx.estimate_dram_budget(cfg, variant='bfp8')\n"
        "assert b.fits_target_budget and b.fits_single_chip\n"
        "assert sys.modules['ttnn'] is None\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_rank8_adaln_curve_reconstruction_accuracy():
    """Rank-8 SVD curve factorization reconstructs smooth sinusoidal SiLU time_embedder to <1e-3."""
    gen = torch.Generator().manual_seed(0)
    w_in = torch.randn((512, 256), generator=gen, dtype=torch.float32) * (256**-0.5)
    b_in = torch.randn((512,), generator=gen, dtype=torch.float32) * 0.02
    w_out = torch.randn((2688, 512), generator=gen, dtype=torch.float32) * (512**-0.5)
    b_out = torch.randn((2688,), generator=gen, dtype=torch.float32) * 0.02
    w_proj = torch.randn((384, 2688), generator=gen, dtype=torch.float32) * (2688**-0.5)

    def eval_temb(t: torch.Tensor) -> torch.Tensor:
        half = 128
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return F.silu(F.linear(F.silu(F.linear(emb, w_in, b_in)), w_out, b_out))

    t_grid = torch.linspace(0.0, 1.0, 1025, dtype=torch.float32)
    e_grid = eval_temb(t_grid)
    table, v8, resid = mmx.derive_adaln_curve_svd(e_grid, rank=8)
    assert table.shape == (1025, 8) and v8.shape == (2688, 8)
    assert resid < 1e-3

    w_rank8_f16 = (w_proj @ v8).to(torch.float16)
    test_ts = [1.0 - s for s in mmx.PDD_SIGMAS[:-1]] + [0.999]
    max_rel = 0.0
    for tv in test_ts:
        y_ref = eval_temb(torch.tensor([tv])) @ w_proj.T
        c_t = mmx.eval_adaln_t_curve(table, tv)
        y_hat = c_t @ w_rank8_f16.float().T
        rel = float(((y_hat - y_ref).norm() / y_ref.norm().clamp(min=1e-12)).item())
        max_rel = max(max_rel, rel)
    assert max_rel < 1e-3


def test_published_hf_manifest_compatibility_and_exact_sizes():
    """Exact tensor names, shapes, counts, and byte totals match Xylolabs/MiniMax-H3-Image-Tenstorrent-Tensix."""
    cfg_bfp8 = mmx.MiniMaxH3ImageConfig.from_dict(
        {
            "model_type": "minimax_h3_image_pruned_dit",
            "source_model": "MiniMaxAI/MiniMax-H3-Image",
            "source_revision": "8ced60068623def5b74b4d10558117cb61d6482d",
            "precision_recipe": "bfp8",
            "hidden_size": 5376,
            "num_heads": 56,
            "head_dim": 128,
            "ffn_dim": 14336,
            "num_layers": 50,
            "num_refiner_layers": 2,
            "pdd_steps": 6,
            "pdd_sigmas": list(mmx.PDD_SIGMAS),
            "adaln_rank": 8,
            "qkv_layout": "contiguous_qkv",
        }
    )
    shapes = mmx.expected_tensor_shapes(cfg_bfp8)
    assert len(shapes) == 528
    assert cfg_bfp8.expected_packed_count == 208
    assert shapes["adaln_t_table"] == (1025, 8)
    assert shapes["blocks.0.adaln_proj.linear.weight"] == (96768, 8)
    assert shapes["final_layer.adaln_proj.linear.weight"] == (10752, 8)
    assert shapes["final_layer.video_out.weight"] == (576, 5376)
    assert shapes["blocks.0.attn.qkv_proj.weight"] == (21504, 5376)
    assert shapes["blocks.0.attn.out_proj.weight"] == (5376, 7168)
    assert shapes["blocks.0.mlp.fc1.weight"] == (28672, 5376)
    assert shapes["blocks.0.mlp.fc2.weight"] == (5376, 14336)

    # Exact published safetensors byte counts from Xylolabs/MiniMax-H3-Image-Tenstorrent-Tensix@0926bf76.
    b8 = mmx.estimate_dram_budget(cfg_bfp8, variant="bfp8", height=1024, width=1024, text_len=128)
    b4 = mmx.estimate_dram_budget(
        cfg_bfp8, variant="bfp4-mixed", height=1024, width=1024, text_len=128
    )
    assert b8.packed_weight_bytes + b8.unpacked_weight_bytes == 21_448_699_744
    assert b4.packed_weight_bytes + b4.unpacked_weight_bytes == 19_521_941_344
    assert b8.total_dit_gib <= mmx.BFP8_BUDGET_CEILING_GIB
    assert b4.total_dit_gib <= mmx.BFP4_MIXED_BUDGET_CEILING_GIB
    assert b8.fits_target_budget and b8.fits_single_chip
    assert b4.fits_target_budget and b4.fits_single_chip

    # Verify 2048x2048 also fits single Blackhole p300c 32 GiB chip.
    b8_2k = mmx.estimate_dram_budget(
        cfg_bfp8, variant="bfp8", height=2048, width=2048, text_len=128
    )
    b4_2k = mmx.estimate_dram_budget(
        cfg_bfp8, variant="bfp4-mixed", height=2048, width=2048, text_len=128
    )
    assert b8_2k.total_dit_gib <= mmx.BFP8_BUDGET_CEILING_GIB
    assert b4_2k.total_dit_gib <= mmx.BFP4_MIXED_BUDGET_CEILING_GIB
    assert b8_2k.fits_single_chip and b4_2k.fits_single_chip

    # Verify _download_layout selects bfp8 and bfp4-mixed from the exact HF repo file set.
    hf_files = {
        "README.md",
        "BENCHMARKS.md",
        "packed.py",
        "bfp8/config.json",
        "bfp8/quant4.json",
        "bfp8/tensix_pack.json",
        "bfp8/model.safetensors.index.json",
        "bfp8/model-00001-of-00005.safetensors",
        "bfp4-mixed/config.json",
        "bfp4-mixed/quant4.json",
        "bfp4-mixed/tensix_pack.json",
        "bfp4-mixed/model.safetensors.index.json",
        "bfp4-mixed/model-00001-of-00005.safetensors",
    }
    sel8, folder8 = cli._download_layout(hf_files, "bfp8")
    sel4, folder4 = cli._download_layout(hf_files, "bfp4-mixed")
    assert folder8 == "bfp8" and all(f.startswith("bfp8/") for f in sel8)
    assert folder4 == "bfp4-mixed" and all(f.startswith("bfp4-mixed/") for f in sel4)


@pytest.mark.parametrize("variant", ["bfp8", "bfp4-mixed"])
def test_packed_export_load_check_and_negative_guards(tmp_path, variant):
    """Packed tensix_pack.json exports open via Export, pass validate_export_layout and check --host."""
    root, cfg = _build_synthetic_dit_export(tmp_path / variant, variant=variant, packed=True)
    ex = Export(root)
    try:
        assert ex.model_type == "minimax_h3_image_pruned_dit"
        assert ex.records is not None and len(ex.records) == cfg.expected_packed_count
        validated = mmx.validate_export_layout(ex)
        assert validated == cfg
        mats = list(ex.matrices())
        assert len(mats) == cfg.expected_packed_count
        with pytest.raises(NotImplementedError):
            _ = ex.head_name
        with pytest.raises(NotImplementedError):
            _ = ex.head_format
    finally:
        ex.close()

    assert cli.main(["check", str(root), "--host"]) == 0
    assert cli.main(["check", str(root), "--host", "--layers", "0"]) == 0

    # Format mismatch between tensix_pack.json and quant4.json must be refused.
    q4_path = root / "quant4.json"
    q4 = json.loads(q4_path.read_text(encoding="utf-8"))
    q4["layers"]["0"]["mlp.fc2"]["format"] = "bfp8" if variant == "bfp4-mixed" else "bfp4"
    q4_path.write_text(json.dumps(q4), encoding="utf-8")
    with pytest.raises(ExportError, match="disagrees"):
        Export(root)


@pytest.mark.parametrize(
    ("text_len", "num_heads", "num_kv_heads", "variant"),
    [
        (32, 2, 2, "bfp8"),
        (13, 2, 2, "bfp4-mixed"),  # non-tile-aligned text length (like 70/80 prompt tokens)
        (16, 4, 2, "bfp8"),  # GQA compatibility check
    ],
)
def test_mock_ttnn_vs_pytorch_dit_and_pdd_parity(
    tmp_path, text_len, num_heads, num_kv_heads, variant
):
    """Mock-TTNN device path matches PyTorch reference across refine_text, step, and 6-step PDD (PCC >= 0.9999)."""
    root, cfg = _build_synthetic_dit_export(
        tmp_path / f"dit_{text_len}_{num_heads}_{num_kv_heads}_{variant}",
        variant=variant,
        packed=True,
        hidden_size=128,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        ffn_dim=256,
        num_layers=2,
        num_refiner_layers=1,
        text_dim=96,
    )
    gen = torch.Generator().manual_seed(99)
    raw_taps = torch.randn((1, text_len, cfg.text_dim), generator=gen, dtype=torch.bfloat16) * 0.2
    latent_in = torch.randn((1, cfg.latent_channels, 4, 4), generator=gen, dtype=torch.float32)

    mock_ttnn = _MockTTNN()
    fake_dev = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8))
    ex = Export(root)
    try:
        ref = mmx.MiniMaxH3ImageDiTRef(ex, cfg, device="cpu", compute_dtype=torch.bfloat16)
        dev_dit = mmx.MiniMaxH3ImageDiT(ex, fake_dev, ttnn_mod=mock_ttnn)
        try:
            ref_txt = ref.refine_text(raw_taps)
            dev_txt = dev_dit.refine_text(raw_taps)
            assert _pcc(dev_txt, ref_txt) >= 0.9999

            ref_vel = ref.forward_step(latent_in, ref_txt, step_idx=2)
            dev_vel = dev_dit.forward_step(latent_in, dev_txt, step_idx=2)
            assert dev_vel.shape == ref_vel.shape == latent_in.shape
            assert _pcc(dev_vel, ref_vel) >= 0.9999

            # Full 6-step PDD Euler schedule parity
            ref_lat = ref.generate_latent(raw_taps, height=64, width=64, seed=42, steps=6)
            dev_lat = dev_dit.generate_latent(raw_taps, height=64, width=64, seed=42, steps=6)
            assert dev_lat.shape == (1, cfg.latent_channels, 4, 4)
            assert _pcc(dev_lat, ref_lat) >= 0.9999
        finally:
            dev_dit.close()
            assert mock_ttnn.deallocated > 0
    finally:
        ex.close()


def test_mock_ttnn_vs_pytorch_vit_vae_tiled_parity(tmp_path):
    """Tiled 24L-style ViT VAE decoder matches PyTorch FP32 reference across 2x2 overlapping tiles."""
    vae_dir, vae_cfg, vae_sd = _build_synthetic_vae(
        tmp_path / "vae", tile_patches=4, min_overlap=1, patch_size=16
    )
    loaded_sd, loaded_cfg = mmx.load_vae_state_dict(vae_dir)
    assert loaded_cfg == vae_cfg
    assert set(loaded_sd) == set(vae_sd)

    gen = torch.Generator().manual_seed(7)
    # 6x6 latent with tile_patches=4, min_overlap=1 exercises multi-tile vertical+horizontal feathering.
    latent = torch.randn((1, vae_cfg.latent_channels, 6, 6), generator=gen, dtype=torch.float32)

    mock_ttnn = _MockTTNN()
    fake_dev = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8))
    ref_vae = mmx.MiniMaxH3VAEDecoderRef(loaded_sd, loaded_cfg, device="cpu")
    tt_vae = mmx.MiniMaxH3VAEDecoderTT(loaded_sd, loaded_cfg, fake_dev, ttnn_mod=mock_ttnn)

    rgb_ref = ref_vae.decode_rgb8(latent)
    rgb_tt = tt_vae.decode_rgb8(latent)
    assert rgb_ref.shape == (6 * 16, 6 * 16, 3) and rgb_ref.dtype == torch.uint8
    assert rgb_tt.shape == rgb_ref.shape and rgb_tt.dtype == torch.uint8
    assert _pcc(rgb_tt.float(), rgb_ref.float()) >= 0.9999
    assert int((rgb_tt.int() - rgb_ref.int()).abs().max().item()) <= 1


def test_taps_loader_and_pdd_head_weights(tmp_path):
    """load_text_taps accepts safetensors, pt, and npy; pdd_head_weights is one-hot on PDD grid."""
    t = torch.randn((1, 12, 64), dtype=torch.bfloat16)
    st_path = tmp_path / "scene.safetensors"
    pt_path = tmp_path / "scene.pt"
    npy_path = tmp_path / "scene.npy"
    save_file({"layer50": t, "input_ids": torch.zeros((1, 12), dtype=torch.int64)}, st_path)
    torch.save({"hidden_states": t[0]}, pt_path)
    np.save(npy_path, t.float().numpy())

    assert torch.equal(mmx.load_text_taps(st_path, expected_dim=64), t)
    assert torch.equal(mmx.load_text_taps(pt_path, expected_dim=64), t)
    assert mmx.load_text_taps(npy_path, expected_dim=64).shape == (1, 12, 64)

    for step in range(6):
        w = mmx.pdd_head_weights(mmx.PDD_SIGMAS[step], mmx.PDD_SIGMAS[step + 1])
        assert len(w) == 6
        assert w[step] == pytest.approx(1.0)
        assert sum(w) == pytest.approx(1.0)


def test_cli_families_guards_dry_run_and_torch_end_to_end(tmp_path, capsys):
    """CLI --help, --dry-run, --budget, family guards, and --backend torch end-to-end PNG output."""
    assert models.FAMILIES["minimax_h3_image_pruned_dit"] == "minimax_h3_image"
    assert models.FAMILIES["minimax_h3_image"] == "minimax_h3_image"
    for kw in ({"trace": True}, {"speculative": True}):
        with pytest.raises(NotImplementedError):
            models.check_modes(SimpleNamespace(model_type="minimax_h3_image_pruned_dit"), **kw)

    with pytest.raises(SystemExit) as exc:
        cli.main(["minimax-h3-image", "--help"])
    assert exc.value.code == 0
    help_out = capsys.readouterr().out
    assert "--taps" in help_out and "--budget" in help_out and "--dry-run" in help_out

    dit_dir, cfg = _build_synthetic_dit_export(tmp_path / "dit", variant="bfp4-mixed", packed=True)
    vae_dir, _, _ = _build_synthetic_vae(tmp_path / "vae", tile_patches=4, min_overlap=1)
    taps_path = tmp_path / "taps.safetensors"
    save_file(
        {"layer50": torch.randn((1, 10, cfg.text_dim), dtype=torch.bfloat16) * 0.1}, taps_path
    )

    # --dry-run and --budget emit valid JSON budget summary without touching any device.
    assert (
        cli.main(["minimax-h3-image", str(dit_dir), "--dry-run", "--width", "64", "--height", "64"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["model_type"] == "minimax_h3_image_pruned_dit"
    assert payload["packed_matrices"] == cfg.expected_packed_count
    assert payload["dram_budget"]["fits_single_chip"] is True

    # End-to-end --backend torch writes valid latent safetensors + RGB8 PNG.
    out_png = tmp_path / "out.png"
    out_lat = tmp_path / "out_latent.safetensors"
    rc = cli.main(
        [
            "minimax-h3-image",
            str(dit_dir),
            "--taps",
            str(taps_path),
            "--vae",
            str(vae_dir),
            "--backend",
            "torch",
            "--width",
            "64",
            "--height",
            "64",
            "--steps",
            "2",
            "--seed",
            "42",
            "--out",
            str(out_png),
            "--out-latent",
            str(out_lat),
        ]
    )
    assert rc == 0
    assert out_png.is_file() and out_lat.is_file()
    with Image.open(out_png) as img:
        assert img.size == (64, 64) and img.mode == "RGB"


def test_rotate_half_matrix_96_matches_reference():
    r = mmx._rotate_half_matrix(96)
    x = torch.randn(1, 4, 32, 96, dtype=torch.float32)
    half = 48
    expected = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    assert torch.allclose(x @ r, expected, atol=1e-6)
    cos_h = torch.randn(1, 1, 32, half)
    sin_h = torch.randn(1, 1, 32, half)
    cos_f = torch.cat([cos_h, cos_h], dim=-1)
    sin_f = torch.cat([sin_h, sin_h], dim=-1)
    rope_mat = x * cos_f + (x @ r) * sin_f
    rope_ref = torch.cat(
        [x[..., :half] * cos_h - x[..., half:] * sin_h, x[..., half:] * cos_h + x[..., :half] * sin_h],
        dim=-1,
    )
    assert torch.allclose(rope_mat, rope_ref, atol=1e-5)
