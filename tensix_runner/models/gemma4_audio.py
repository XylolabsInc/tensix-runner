# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Gemma 4's USM Conformer audio encoder, on-device log-mel frontend and audio embedder."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from .. import ops
from ..gemma4_input import AUDIO_FRAME_LENGTH, AUDIO_HOP_LENGTH, AUDIO_RATE
from ..whisper_audio import fp32_product
from .gemma4_vision import (
    ClippableLinear,
    _checked_tensor,
    _clamp_tensor,
    _pack_matrix,
    _tile,
)
from .qwen3_vl_vision import aligned, matrix_format

NFFT = 512
NMELS = 128
MEL_FLOOR = 0.001
BF16_MAX = float(torch.finfo(torch.bfloat16).max)


def _clamp_grad(x, limit):
    return _clamp_tensor(x, -limit, limit)


def _htk_mel_filters(n_fft=NFFT, n_mels=NMELS, sample_rate=AUDIO_RATE, f_min=0.0, f_max=8000.0):
    """HTK triangular mel filterbank matching transformers.audio_utils.mel_filter_bank(norm=None)."""
    n_bins = n_fft // 2 + 1
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_bins, dtype=torch.float64)
    mel_min = 2595.0 * math.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * math.log10(1.0 + f_max / 700.0)
    mel_pts = torch.linspace(mel_min, mel_max, n_mels + 2, dtype=torch.float64)
    hz_pts = 700.0 * (torch.pow(10.0, mel_pts / 2595.0) - 1.0)
    f_diff = hz_pts[1:] - hz_pts[:-1]
    slopes = hz_pts.unsqueeze(0) - fft_freqs.unsqueeze(1)
    down = -slopes[:, :-2] / f_diff[:-1].unsqueeze(0)
    up = slopes[:, 2:] / f_diff[1:].unsqueeze(0)
    return torch.clamp(torch.minimum(down, up), min=0.0).float()


class Gemma4AudioConfig:
    """Validated Gemma 4 USM Conformer audio-encoder configuration (E2B/E4B)."""

    def __init__(self, ac, text_dim):
        self.dim = int(ac["hidden_size"])
        self.layers = int(ac["num_hidden_layers"])
        self.heads = int(ac["num_attention_heads"])
        self.head_dim = self.dim // self.heads if self.heads > 0 else 0
        self.chunk_size = int(ac.get("attention_chunk_size", 12))
        self.context_left = int(ac.get("attention_context_left", 13))
        self.context_right = int(ac.get("attention_context_right", 0))
        self.max_past = self.context_left - 1
        self.max_future = self.context_right
        self.context_size = self.chunk_size + self.max_past + self.max_future
        self.logit_cap = float(ac.get("attention_logit_cap", 50.0))
        self.invalid_value = float(ac.get("attention_invalid_logits_value", -1e9))
        self.conv_kernel = int(ac.get("conv_kernel_size", 5))
        self.residual_weight = float(ac.get("residual_weight", 0.5))
        self.output_proj_dims = int(ac.get("output_proj_dims", 1536))
        self.subsampling_channels = tuple(
            int(c) for c in ac.get("subsampling_conv_channels", (128, 32))
        )
        self.eps = float(ac.get("rms_norm_eps", 1e-6))
        self.gradient_clipping = min(float(ac.get("gradient_clipping", 1e10)), BF16_MAX)
        self.clipped = bool(ac.get("use_clipped_linears", True))
        self.text_dim = int(text_dim)

        if ac.get("hidden_act", "silu") != "silu":
            raise NotImplementedError(f"Gemma 4 audio hidden_act={ac.get('hidden_act')!r}")
        if self.dim != self.heads * self.head_dim or self.dim % 32 or self.head_dim % 32:
            raise NotImplementedError("Gemma 4 audio requires tile-aligned hidden and head dims")
        if len(self.subsampling_channels) != 2 or any(c % 32 for c in self.subsampling_channels):
            raise NotImplementedError(
                f"Gemma 4 audio requires two tile-aligned subsampling channels, got {self.subsampling_channels}"
            )
        if self.output_proj_dims % 32 or self.text_dim % 32:
            raise NotImplementedError(
                "Gemma 4 audio output_proj_dims and text_dim must be tile-aligned"
            )
        if self.chunk_size < 1 or self.max_past < 0 or self.max_future < 0:
            raise ValueError("invalid Gemma 4 audio chunk/context settings")


class Gemma4AudioFeatures:
    """On-device 16 kHz semicausal 128-bin HTK log-mel spectrogram matching HF."""

    def __init__(self, device, chunk=256):
        import ttnn

        self.device, self.chunk = device, chunk
        n_bins = NFFT // 2 + 1
        pad_bins = aligned(n_bins)
        n = torch.arange(AUDIO_FRAME_LENGTH, dtype=torch.float64).unsqueeze(1)
        k = torch.arange(n_bins, dtype=torch.float64).unsqueeze(0)
        window = 0.5 - 0.5 * torch.cos(n * (math.tau / AUDIO_FRAME_LENGTH))
        angle = (n * k) * (math.tau / NFFT)
        real = F.pad((window * torch.cos(angle)).float(), (0, pad_bins - n_bins))
        imag = F.pad((-window * torch.sin(angle)).float(), (0, pad_bins - n_bins))
        filters = F.pad(_htk_mel_filters(), (0, 0, 0, pad_bins - n_bins))
        self.real = _tile(device, real, ttnn.float32)
        self.imag = _tile(device, imag, ttnn.float32)
        self.filters = _tile(device, filters, ttnn.float32)

    def __call__(self, waveform, mel_frames, valid_mel_frames):
        """[padded_len, channels] float32 -> [mel_frames, 128] bf16 ROW_MAJOR with invalid rows 0."""
        import ttnn

        padded_len, channels = waveform.shape
        host = torch.from_numpy(np.ascontiguousarray(waveform.T)).reshape(
            channels, padded_len // 32, 32
        )
        sig = ttnn.from_torch(host, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        if channels > 1:
            mono = ttnn.mean(sig, dim=0, keepdim=True)
            ttnn.deallocate(sig)
            sig = mono
        sig_rm = ttnn.reshape(ttnn.to_layout(sig, ttnn.ROW_MAJOR_LAYOUT), (1, padded_len))
        ttnn.deallocate(sig)
        pad_left = AUDIO_FRAME_LENGTH // 2
        padded = ttnn.pad(sig_rm, [(0, 0), (pad_left, 0)], 0.0)
        ttnn.deallocate(sig_rm)
        need = (mel_frames + 1) * AUDIO_HOP_LENGTH
        hops = ttnn.reshape(
            ttnn.slice(padded, [0, 0], [1, need]), (mel_frames + 1, AUDIO_HOP_LENGTH)
        )
        ttnn.deallocate(padded)
        h0 = ttnn.slice(hops, [0, 0], [mel_frames, AUDIO_HOP_LENGTH])
        h1 = ttnn.slice(hops, [1, 0], [mel_frames + 1, AUDIO_HOP_LENGTH])
        ttnn.deallocate(hops)
        framed = ttnn.concat([h0, h1], dim=1)
        ttnn.deallocate(h0)
        ttnn.deallocate(h1)

        parts = []
        for start in range(0, mel_frames, self.chunk):
            end = min(mel_frames, start + self.chunk)
            sub = ttnn.to_layout(
                ttnn.slice(framed, [start, 0], [end, AUDIO_FRAME_LENGTH]), ttnn.TILE_LAYOUT
            )
            re = fp32_product(sub, self.real)
            im = fp32_product(sub, self.imag)
            ttnn.deallocate(sub)
            power = ttnn.add(ttnn.multiply(re, re), ttnn.multiply(im, im))
            ttnn.deallocate(re)
            ttnn.deallocate(im)
            mag = ttnn.sqrt(power)
            ttnn.deallocate(power)
            mel = fp32_product(mag, self.filters)
            ttnn.deallocate(mag)
            log_mel = ttnn.log(ttnn.add(mel, MEL_FLOOR))
            ttnn.deallocate(mel)
            parts.append(ttnn.to_layout(log_mel, ttnn.ROW_MAJOR_LAYOUT))
            ttnn.deallocate(log_mel)
        ttnn.deallocate(framed)
        full = ttnn.concat(parts, dim=0) if len(parts) > 1 else parts[0]
        if len(parts) > 1:
            for p in parts:
                ttnn.deallocate(p)
        if valid_mel_frames < mel_frames:
            valid = ttnn.slice(full, [0, 0], [valid_mel_frames, NMELS])
            ttnn.deallocate(full)
            full = ttnn.pad(valid, [(0, mel_frames - valid_mel_frames), (0, 0)], 0.0)
            ttnn.deallocate(valid)
        out_t = ttnn.typecast(ttnn.to_layout(full, ttnn.TILE_LAYOUT), ttnn.bfloat16)
        ttnn.deallocate(full)
        out_rm = ttnn.to_layout(out_t, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(out_t)
        return out_rm


class SubSampleConvProjection:
    """Two stride-2 3x3 Conv2d + bias-free LayerNorm + ReLU layers and input_proj_linear."""

    def __init__(self, export, device, cfg):
        import ttnn

        self.device, self.cfg = device, cfg
        c0, c1 = cfg.subsampling_channels
        base = "model.audio_tower.subsample_conv_projection."

        # Layer 0: in_c=1, F=128 -> F1=64, out_c=c0 (128). Fold each time tap dt in {0,1,2}
        # into a tile-aligned [128, 64 * c0] matrix so no C=1 ROW_MAJOR tensor is ever created.
        p0 = base + "layer0."
        w0 = _checked_tensor(export, p0 + "conv.weight", (c0, 1, 3, 3))
        f1 = NMELS // 2
        self.l0_fmt = matrix_format(export, p0 + "conv.weight")
        self.l0_mats = []
        for dt in range(3):
            mat = torch.zeros((f1 * c0, NMELS), dtype=w0.dtype)
            for fo in range(f1):
                for df in range(3):
                    fi = 2 * fo + df - 1
                    if 0 <= fi < NMELS:
                        mat[fo * c0 : (fo + 1) * c0, fi] = w0[:, 0, dt, df]
            self.l0_mats.append(_pack_matrix(device, mat, self.l0_fmt))
        nw0 = _checked_tensor(export, p0 + "norm.weight", (c0,))
        self.l0_norm = _tile(device, nw0.to(torch.bfloat16).reshape(1, 1, 1, c0), ttnn.bfloat16)

        # Layer 1: in_c=c0 (128), F1=64 -> F2=32, out_c=c1 (32). Every slice is 256-byte aligned.
        p1 = base + "layer1."
        w1 = _checked_tensor(export, p1 + "conv.weight", (c1, c0, 3, 3))
        w1_flat = w1.reshape(c1, c0, 9).permute(0, 2, 1).reshape(c1, 9 * c0)
        self.l1_pad_in = aligned(9 * c0)
        if w1_flat.shape[1] != self.l1_pad_in:
            w1_flat = F.pad(w1_flat, (0, self.l1_pad_in - w1_flat.shape[1]))
        self.l1_fmt = matrix_format(export, p1 + "conv.weight")
        self.l1_mat = _pack_matrix(device, w1_flat, self.l1_fmt)
        nw1 = _checked_tensor(export, p1 + "norm.weight", (c1,))
        self.l1_norm = _tile(device, nw1.to(torch.bfloat16).reshape(1, 1, 1, c1), ttnn.bfloat16)

        proj_in = (c0 // 4) * c1
        proj_name = base + "input_proj_linear.weight"
        proj_w = _checked_tensor(export, proj_name, (cfg.dim, proj_in))
        self.proj_fmt = matrix_format(export, proj_name)
        self.proj = _pack_matrix(device, proj_w, self.proj_fmt)

    def _layer0(self, mel_rm, valid_mel):
        """mel_rm: [T, 128] bf16 ROW_MAJOR -> [T1, 64, c0] bf16 ROW_MAJOR."""
        import ttnn

        c0 = self.cfg.subsampling_channels[0]
        t_len, f_len = mel_rm.shape
        if valid_mel < t_len:
            keep = ttnn.slice(mel_rm, [0, 0], [valid_mel, f_len])
            mel_rm = ttnn.pad(keep, [(0, t_len - valid_mel), (0, 0)], 0.0)
            ttnn.deallocate(keep)
        t1 = (t_len + 1) // 2
        f1 = f_len // 2
        pad_t_right = 2 * t1 + 1 - t_len
        src = ttnn.pad(mel_rm, [(1, pad_t_right), (0, 0)], 0.0)
        acc = None
        for dt, mat in enumerate(self.l0_mats):
            band = ttnn.slice(src, [dt, 0], [dt + 2 * t1, f_len])
            strided = ttnn.slice(ttnn.reshape(band, (t1, 2, f_len)), [0, 0, 0], [t1, 1, f_len])
            ttnn.deallocate(band)
            x_t = ttnn.to_layout(ttnn.reshape(strided, (1, 1, t1, f_len)), ttnn.TILE_LAYOUT)
            ttnn.deallocate(strided)
            term = ops.rows(ops.linear(x_t, mat, ops.fidelity_for(self.l0_fmt)), t1)
            ttnn.deallocate(x_t)
            if acc is None:
                acc = term
            else:
                nxt = ttnn.add(acc, term)
                ttnn.deallocate(acc)
                ttnn.deallocate(term)
                acc = nxt
        ttnn.deallocate(src)
        acc_rm = ttnn.to_layout(acc, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(acc)
        y = ttnn.to_layout(ttnn.reshape(acc_rm, (1, 1, t1 * f1, c0)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(acc_rm)
        y_ln = ttnn.multiply(
            ttnn.layer_norm(y, epsilon=self.cfg.eps, compute_kernel_config=ops.compute_config()),
            self.l0_norm,
        )
        ttnn.deallocate(y)
        y_act = ttnn.relu(y_ln)
        ttnn.deallocate(y_ln)
        y_rm = ttnn.reshape(ttnn.to_layout(y_act, ttnn.ROW_MAJOR_LAYOUT), (t1, f1, c0))
        ttnn.deallocate(y_act)
        return y_rm, (valid_mel + 1) // 2

    def _layer1(self, x_rm, valid_t1):
        """x_rm: [T1, 64, c0] bf16 ROW_MAJOR -> [T2, 32, c1] bf16 ROW_MAJOR."""
        import ttnn

        c0, c1 = self.cfg.subsampling_channels
        t_len, f_len, _ = x_rm.shape
        if valid_t1 < t_len:
            keep = ttnn.slice(x_rm, [0, 0, 0], [valid_t1, f_len, c0])
            x_rm = ttnn.pad(keep, [(0, t_len - valid_t1), (0, 0), (0, 0)], 0.0)
            ttnn.deallocate(keep)
        t2 = (t_len + 1) // 2
        f2 = (f_len + 1) // 2
        pad_t_right = 2 * t2 + 1 - t_len
        pad_f_right = 2 * f2 + 1 - f_len
        src = ttnn.pad(x_rm, [(1, pad_t_right), (1, pad_f_right), (0, 0)], 0.0)
        f_pad = src.shape[1]
        taps = []
        for dt in range(3):
            t_band = ttnn.slice(src, [dt, 0, 0], [dt + 2 * t2, f_pad, c0])
            t_strided = ttnn.slice(
                ttnn.reshape(t_band, (t2, 2, f_pad, c0)),
                [0, 0, 0, 0],
                [t2, 1, f_pad, c0],
            )
            ttnn.deallocate(t_band)
            t_strided = ttnn.reshape(t_strided, (t2, f_pad, c0))
            for df in range(3):
                f_band = ttnn.slice(t_strided, [0, df, 0], [t2, df + 2 * f2, c0])
                f_strided = ttnn.slice(
                    ttnn.reshape(f_band, (t2, f2, 2, c0)),
                    [0, 0, 0, 0],
                    [t2, f2, 1, c0],
                )
                ttnn.deallocate(f_band)
                taps.append(ttnn.reshape(f_strided, (1, 1, t2 * f2, c0)))
            ttnn.deallocate(t_strided)
        ttnn.deallocate(src)
        cols = ttnn.concat(taps, dim=3)
        for tap in taps:
            ttnn.deallocate(tap)
        if self.l1_pad_in != 9 * c0:
            padded = ttnn.pad(cols, [(0, 0), (0, 0), (0, 0), (0, self.l1_pad_in - 9 * c0)], 0.0)
            ttnn.deallocate(cols)
            cols = padded
        cols_t = ttnn.to_layout(cols, ttnn.TILE_LAYOUT)
        ttnn.deallocate(cols)
        y = ops.rows(ops.linear(cols_t, self.l1_mat, ops.fidelity_for(self.l1_fmt)), t2 * f2)
        ttnn.deallocate(cols_t)
        y_ln = ttnn.multiply(
            ttnn.layer_norm(y, epsilon=self.cfg.eps, compute_kernel_config=ops.compute_config()),
            self.l1_norm,
        )
        ttnn.deallocate(y)
        y_act = ttnn.relu(y_ln)
        ttnn.deallocate(y_ln)
        y_rm = ttnn.reshape(ttnn.to_layout(y_act, ttnn.ROW_MAJOR_LAYOUT), (t2, f2, c1))
        ttnn.deallocate(y_act)
        return y_rm, (valid_t1 + 1) // 2

    def __call__(self, mel_rm, valid_mel):
        import ttnn

        h1, valid_t1 = self._layer0(mel_rm, valid_mel)
        h2, valid_t2 = self._layer1(h1, valid_t1)
        ttnn.deallocate(h1)
        t2, f2, c1 = h2.shape
        flat_t = ttnn.to_layout(ttnn.reshape(h2, (1, 1, t2, f2 * c1)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(h2)
        out = ops.rows(ops.linear(flat_t, self.proj, ops.fidelity_for(self.proj_fmt)), t2)
        ttnn.deallocate(flat_t)
        return out, valid_t2


def _rel_pos_table(cfg):
    """Sinusoidal relative positional embeddings [context_size // 2 + 1, dim] in float32."""
    num_timescales = cfg.dim // 2
    log_inc = math.log(10000.0) / max(num_timescales - 1, 1)
    inv_t = torch.exp(torch.arange(num_timescales, dtype=torch.float32) * -log_inc)
    pos = torch.arange(cfg.context_size // 2, -1, -1, dtype=torch.float32).unsqueeze(1)
    scaled = pos * inv_t.unsqueeze(0)
    return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)


def _audio_block_masks(device, cfg, seq_len, valid_t2):
    """Build [B, H, chunk_size, context_size] (keep, fill) fp32 TILE masks for blocked local attn."""
    import ttnn

    c = cfg.chunk_size
    past, future = cfg.max_past, cfg.max_future
    ctx = cfg.context_size
    num_blocks = (seq_len + c - 1) // c
    keep = torch.zeros((num_blocks, 1, c, ctx), dtype=torch.float32)
    for b in range(num_blocks):
        base = b * c
        for q_off in range(c):
            q_idx = base + q_off
            if q_idx >= valid_t2:
                continue
            for k_off in range(ctx):
                k_idx = base - past + k_off
                if 0 <= k_idx < valid_t2 and (q_idx - past) <= k_idx <= (q_idx + future):
                    keep[b, 0, q_off, k_off] = 1.0
    keep = keep.expand(num_blocks, cfg.heads, c, ctx).contiguous()
    fill = (1.0 - keep) * cfg.invalid_value
    return _tile(device, keep, ttnn.float32), _tile(device, fill, ttnn.float32)


class Gemma4AudioBlock:
    """One USM Conformer block: FF1 -> chunked local relative attn -> LConv1d -> FF2 -> norm."""

    def __init__(self, export, device, cfg, i, pos_embed):
        import ttnn

        self.device, self.cfg = device, cfg
        p = f"model.audio_tower.layers.{i}."
        dim, h, d = cfg.dim, cfg.heads, cfg.head_dim

        def make_ff(name):
            fp = p + name + "."
            return (
                ops.norm_weight(
                    device, _checked_tensor(export, fp + "pre_layer_norm.weight", (dim,))
                ),
                ClippableLinear(
                    export, device, fp + "ffw_layer_1", 4 * dim, dim, clipped=cfg.clipped
                ),
                ClippableLinear(
                    export, device, fp + "ffw_layer_2", dim, 4 * dim, clipped=cfg.clipped
                ),
                ops.norm_weight(
                    device, _checked_tensor(export, fp + "post_layer_norm.weight", (dim,))
                ),
            )

        self.ff1 = make_ff("feed_forward1")
        self.ff2 = make_ff("feed_forward2")

        self.norm_pre_attn = ops.norm_weight(
            device, _checked_tensor(export, p + "norm_pre_attn.weight", (dim,))
        )
        self.norm_post_attn = ops.norm_weight(
            device, _checked_tensor(export, p + "norm_post_attn.weight", (dim,))
        )
        self.norm_out = ops.norm_weight(
            device, _checked_tensor(export, p + "norm_out.weight", (dim,))
        )

        ap = p + "self_attn."
        self.q_proj = ClippableLinear(export, device, ap + "q_proj", dim, dim, clipped=cfg.clipped)
        self.k_proj = ClippableLinear(export, device, ap + "k_proj", dim, dim, clipped=cfg.clipped)
        self.v_proj = ClippableLinear(export, device, ap + "v_proj", dim, dim, clipped=cfg.clipped)
        self.post = ClippableLinear(export, device, ap + "post", dim, dim, clipped=cfg.clipped)

        per_dim = _checked_tensor(export, ap + "per_dim_scale", (d,)).float()
        q_scale = (d**-0.5) / math.log(2.0) * F.softplus(per_dim)
        self.q_scale_vec = _tile(device, q_scale.reshape(1, 1, 1, d), ttnn.float32)
        self.k_scale = math.log(1.0 + math.e) / math.log(2.0)

        rel_w = _checked_tensor(export, ap + "relative_k_proj.weight", (dim, dim))
        # Constant across inputs: precompute [1, H, D, pos_len] on host or device once at load time.
        # Compute on device so no weight matmul runs on host.
        rel_mat = _pack_matrix(device, rel_w, matrix_format(export, ap + "relative_k_proj.weight"))
        pos_dev = _tile(device, pos_embed.to(torch.bfloat16).reshape(1, 1, -1, dim), ttnn.bfloat16)
        pos_len = pos_embed.shape[0]
        rk = ops.rows(ops.linear(pos_dev, rel_mat, ops.fidelity_for("bf16")), pos_len)
        ttnn.deallocate(pos_dev)
        ttnn.deallocate(rel_mat)
        rk_rm = ttnn.to_layout(ttnn.typecast(rk, ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(rk)
        rk_4d = ttnn.permute(ttnn.reshape(rk_rm, (1, pos_len, h, d)), (0, 2, 3, 1))
        ttnn.deallocate(rk_rm)
        self.rel_k_t = ttnn.to_layout(rk_4d, ttnn.TILE_LAYOUT)
        ttnn.deallocate(rk_4d)
        self.pos_len = pos_len

        cp = p + "lconv1d."
        self.conv_pre_norm = ops.norm_weight(
            device, _checked_tensor(export, cp + "pre_layer_norm.weight", (dim,))
        )
        self.linear_start = ClippableLinear(
            export, device, cp + "linear_start", 2 * dim, dim, clipped=cfg.clipped
        )
        self.linear_end = ClippableLinear(
            export, device, cp + "linear_end", dim, dim, clipped=cfg.clipped
        )
        dw = _checked_tensor(
            export, cp + "depthwise_conv1d.weight", (dim, 1, cfg.conv_kernel)
        ).reshape(dim, cfg.conv_kernel)
        self.conv_taps = [
            _tile(device, dw[:, j].float().reshape(1, 1, 1, dim), ttnn.float32)
            for j in range(cfg.conv_kernel)
        ]
        self.conv_norm = ops.norm_weight(
            device, _checked_tensor(export, cp + "conv_norm.weight", (dim,))
        )

    def _feed_forward(self, x, ff):
        import ttnn

        pre_n, w1, w2, post_n = ff
        c = self.cfg
        h = ops.rms_norm(_clamp_grad(x, c.gradient_clipping), pre_n, c.eps)
        h = w2(ttnn.silu(w1(h)))
        h = ops.rms_norm(_clamp_grad(h, c.gradient_clipping), post_n, c.eps)
        return ttnn.add(x, ttnn.multiply(h, c.residual_weight))

    def _extract_context(self, t_rm, num_blocks, seq_len):
        """t_rm: [1, seq_len, H, D] fp32 ROW_MAJOR -> [num_blocks, H, context_size, D] TILE."""
        import ttnn

        c = self.cfg
        cs, past, future, ctx = c.chunk_size, c.max_past, c.max_future, c.context_size
        h, d = c.heads, c.head_dim
        pad_tail = num_blocks * cs - seq_len
        if past == cs and future == 0:
            padded = (
                ttnn.pad(t_rm, [(0, 0), (0, pad_tail), (0, 0), (0, 0)], 0.0) if pad_tail else t_rm
            )
            blk = ttnn.transpose(ttnn.reshape(padded, (num_blocks, cs, h, d)), 1, 2)
            if padded is not t_rm:
                ttnn.deallocate(padded)
            zero = ttnn.zeros(
                (1, h, cs, d), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
            )
            if num_blocks == 1:
                prev = zero
            else:
                prev = ttnn.concat(
                    [zero, ttnn.slice(blk, [0, 0, 0, 0], [num_blocks - 1, h, cs, d])], dim=0
                )
                ttnn.deallocate(zero)
            out_rm = ttnn.concat([prev, blk], dim=2)
            ttnn.deallocate(prev)
            ttnn.deallocate(blk)
            out = ttnn.to_layout(out_rm, ttnn.TILE_LAYOUT)
            ttnn.deallocate(out_rm)
            return out

        padded = ttnn.pad(t_rm, [(0, 0), (past, future + pad_tail), (0, 0), (0, 0)], 0.0)
        parts = [
            ttnn.slice(padded, [0, b * cs, 0, 0], [1, b * cs + ctx, h, d])
            for b in range(num_blocks)
        ]
        ttnn.deallocate(padded)
        cat = ttnn.concat(parts, dim=0) if len(parts) > 1 else parts[0]
        if len(parts) > 1:
            for part in parts:
                ttnn.deallocate(part)
        out_rm = ttnn.transpose(cat, 1, 2)
        ttnn.deallocate(cat)
        out = ttnn.to_layout(out_rm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(out_rm)
        return out

    def _rel_shift(self, bd, num_blocks):
        """[B, H, C, pos_len] fp32 TILE -> [B, H, C, context_size] fp32 TILE."""
        import ttnn

        c = self.cfg
        cs, ctx = c.chunk_size, c.context_size
        h = c.heads
        rm = ttnn.to_layout(bd, ttnn.ROW_MAJOR_LAYOUT)
        pad_r = ctx + 1 - self.pos_len
        if pad_r:
            padded = ttnn.pad(rm, [(0, 0), (0, 0), (0, 0), (0, pad_r)], 0.0)
            ttnn.deallocate(rm)
            rm = padded
        flat = ttnn.reshape(rm, (num_blocks, h, 1, cs * (ctx + 1)))
        sliced = ttnn.slice(flat, [0, 0, 0, 0], [num_blocks, h, 1, cs * ctx])
        ttnn.deallocate(flat)
        shifted = ttnn.reshape(sliced, (num_blocks, h, cs, ctx))
        out = ttnn.to_layout(shifted, ttnn.TILE_LAYOUT)
        ttnn.deallocate(shifted)
        return out

    def _attention(self, x, mask_keep, mask_fill):
        import ttnn

        c = self.cfg
        seq_len, h, d = x.shape[-2], c.heads, c.head_dim
        cs = c.chunk_size
        num_blocks = (seq_len + cs - 1) // cs
        pad_tail = num_blocks * cs - seq_len
        compute = ops.compute_config("hifi4", matmul=True, device=self.device)

        pre = ops.rms_norm(_clamp_grad(x, c.gradient_clipping), self.norm_pre_attn, c.eps)
        q32 = ttnn.typecast(self.q_proj(pre), ttnn.float32)
        k32 = ttnn.typecast(self.k_proj(pre), ttnn.float32)
        v32 = ttnn.typecast(self.v_proj(pre), ttnn.float32)
        ttnn.deallocate(pre)

        def to_4d_rm(t):
            rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(t)
            return ttnn.reshape(rm, (1, seq_len, h, d))

        q_rm = to_4d_rm(q32)
        k_rm = to_4d_rm(k32)
        v_rm = to_4d_rm(v32)

        q_pad = ttnn.pad(q_rm, [(0, 0), (0, pad_tail), (0, 0), (0, 0)], 0.0) if pad_tail else q_rm
        q_blk_rm = ttnn.transpose(ttnn.reshape(q_pad, (num_blocks, cs, h, d)), 1, 2)
        if q_pad is not q_rm:
            ttnn.deallocate(q_pad)
        ttnn.deallocate(q_rm)
        q_blk = ttnn.multiply(ttnn.to_layout(q_blk_rm, ttnn.TILE_LAYOUT), self.q_scale_vec)
        ttnn.deallocate(q_blk_rm)

        k_ctx = ttnn.multiply(self._extract_context(k_rm, num_blocks, seq_len), self.k_scale)
        ttnn.deallocate(k_rm)
        v_ctx = self._extract_context(v_rm, num_blocks, seq_len)
        ttnn.deallocate(v_rm)

        ac = ttnn.matmul(q_blk, k_ctx, transpose_b=True, compute_kernel_config=compute)
        ttnn.deallocate(k_ctx)
        bd_raw = ttnn.matmul(q_blk, self.rel_k_t, compute_kernel_config=compute)
        ttnn.deallocate(q_blk)
        bd = self._rel_shift(bd_raw, num_blocks)
        ttnn.deallocate(bd_raw)

        scores = ttnn.add(ac, bd)
        ttnn.deallocate(ac)
        ttnn.deallocate(bd)
        capped = ttnn.multiply(ttnn.tanh(ttnn.multiply(scores, 1.0 / c.logit_cap)), c.logit_cap)
        ttnn.deallocate(scores)
        masked = ttnn.add(ttnn.multiply(capped, mask_keep), mask_fill)
        ttnn.deallocate(capped)
        probs = ttnn.softmax(masked, dim=-1)
        ttnn.deallocate(masked)
        ctx_out = ttnn.matmul(probs, v_ctx, compute_kernel_config=compute)
        ttnn.deallocate(probs)
        ttnn.deallocate(v_ctx)

        out_rm = ttnn.transpose(ttnn.to_layout(ctx_out, ttnn.ROW_MAJOR_LAYOUT), 1, 2)
        ttnn.deallocate(ctx_out)
        flat = ttnn.reshape(out_rm, (1, 1, num_blocks * cs, c.dim))
        if pad_tail:
            trimmed = ttnn.slice(flat, [0, 0, 0, 0], [1, 1, seq_len, c.dim])
            ttnn.deallocate(flat)
            flat = trimmed
        flat_bf16 = ttnn.typecast(ttnn.to_layout(flat, ttnn.TILE_LAYOUT), ttnn.bfloat16)
        ttnn.deallocate(flat)
        post = self.post(flat_bf16)
        ttnn.deallocate(flat_bf16)
        normed = ops.rms_norm(_clamp_grad(post, c.gradient_clipping), self.norm_post_attn, c.eps)
        ttnn.deallocate(post)
        return ttnn.add(x, normed)

    def _lconv1d(self, x):
        import ttnn

        c = self.cfg
        seq_len, dim = x.shape[-2], c.dim
        h = self.linear_start(ops.rms_norm(x, self.conv_pre_norm, c.eps))
        a = h[:, :, :, :dim]
        b = h[:, :, :, dim:]
        glu = ttnn.multiply(a, ttnn.sigmoid(b))
        ttnn.deallocate(h)

        rm = ttnn.reshape(
            ttnn.to_layout(ttnn.typecast(glu, ttnn.float32), ttnn.ROW_MAJOR_LAYOUT), (seq_len, dim)
        )
        ttnn.deallocate(glu)
        left_pad = c.conv_kernel - 1
        source = ttnn.pad(rm, [(left_pad, 0), (0, 0)], 0.0)
        ttnn.deallocate(rm)
        acc = None
        for j, tap in enumerate(self.conv_taps):
            part = ttnn.slice(source, [j, 0], [j + seq_len, dim])
            part_t = ttnn.to_layout(ttnn.reshape(part, (1, 1, seq_len, dim)), ttnn.TILE_LAYOUT)
            ttnn.deallocate(part)
            term = ttnn.multiply(part_t, tap)
            ttnn.deallocate(part_t)
            if acc is None:
                acc = term
            else:
                nxt = ttnn.add(acc, term)
                ttnn.deallocate(acc)
                ttnn.deallocate(term)
                acc = nxt
        ttnn.deallocate(source)
        conv_bf16 = ttnn.typecast(acc, ttnn.bfloat16)
        ttnn.deallocate(acc)
        normed = ops.rms_norm(_clamp_grad(conv_bf16, c.gradient_clipping), self.conv_norm, c.eps)
        ttnn.deallocate(conv_bf16)
        out = self.linear_end(ttnn.silu(normed))
        ttnn.deallocate(normed)
        return ttnn.add(x, out)

    def __call__(self, x, mask_keep, mask_fill):
        c = self.cfg
        x = self._feed_forward(x, self.ff1)
        x = self._attention(x, mask_keep, mask_fill)
        x = self._lconv1d(x)
        x = self._feed_forward(x, self.ff2)
        return ops.rms_norm(_clamp_grad(x, c.gradient_clipping), self.norm_out, c.eps)


class Gemma4AudioTower:
    """Log-mel frontend, 2x Conv2d subsampling, 12 USM Conformer layers, output_proj and embed_audio."""

    def __init__(self, export, device, cfg):
        import ttnn

        self.device, self.cfg = device, cfg
        self.features = Gemma4AudioFeatures(device)
        self.subsample = SubSampleConvProjection(export, device, cfg)
        pos_embed = _rel_pos_table(cfg)
        self.blocks = [
            Gemma4AudioBlock(export, device, cfg, i, pos_embed) for i in range(cfg.layers)
        ]

        out_w_name = "model.audio_tower.output_proj.weight"
        out_b_name = "model.audio_tower.output_proj.bias"
        out_w = _checked_tensor(export, out_w_name, (cfg.output_proj_dims, cfg.dim))
        out_b = _checked_tensor(export, out_b_name, (cfg.output_proj_dims,))
        self.out_fmt = matrix_format(export, out_w_name)
        self.out_w = _pack_matrix(device, out_w, self.out_fmt)
        self.out_b = _tile(
            device, out_b.to(torch.bfloat16).reshape(1, 1, 1, cfg.output_proj_dims), ttnn.bfloat16
        )

        emb_name = "model.embed_audio.embedding_projection.weight"
        emb_w = _checked_tensor(export, emb_name, (cfg.text_dim, cfg.output_proj_dims))
        self.emb_fmt = matrix_format(export, emb_name)
        self.embed_proj = _pack_matrix(device, emb_w, self.emb_fmt)

    def __call__(self, audio, observe=None):
        """Encode one Gemma4AudioPrompt -> [1, 1, audio.count, text_dim] bf16 embeddings on device."""
        import ttnn

        c = self.cfg
        mel_rm = self.features(audio.waveform, audio.mel_frames, audio.valid_mel_frames)
        if observe:
            observe("audio features", ttnn.to_layout(mel_rm, ttnn.TILE_LAYOUT))
        x, valid_t2 = self.subsample(mel_rm, audio.valid_mel_frames)
        ttnn.deallocate(mel_rm)
        if valid_t2 != audio.count:
            raise ValueError(
                f"Gemma 4 audio valid token count {valid_t2} disagrees with prompt count {audio.count}"
            )
        if observe:
            observe("audio subsample", x)

        seq_len = x.shape[-2]
        mask_keep, mask_fill = _audio_block_masks(self.device, c, seq_len, valid_t2)
        for i, block in enumerate(self.blocks):
            x = block(x, mask_keep, mask_fill)
            if observe:
                observe(f"audio block {i}", x)
        ttnn.deallocate(mask_keep)
        ttnn.deallocate(mask_fill)

        out = ttnn.add(
            ops.rows(ops.linear(x, self.out_w, ops.fidelity_for(self.out_fmt)), seq_len), self.out_b
        )
        ttnn.deallocate(x)
        if valid_t2 < seq_len:
            valid = out[:, :, :valid_t2, :]
            ttnn.deallocate(out)
            out = valid
        if observe:
            observe("audio encoder", out)

        normed = ops.rms_norm(out, None, c.eps)
        ttnn.deallocate(out)
        proj = ops.rows(
            ops.linear(normed, self.embed_proj, ops.fidelity_for(self.emb_fmt)), valid_t2
        )
        ttnn.deallocate(normed)
        if observe:
            observe("audio projected", proj)
        return proj
