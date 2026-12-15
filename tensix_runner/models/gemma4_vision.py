# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Gemma 4's bidirectional vision encoder, spatial pooler and multimodal projector on one chip."""

import math

import torch
import torch.nn.functional as F

from .. import kernels, ops
from ..export import ExportError
from .qwen3_vl_vision import aligned, matrix_format


def _tile(device, host, dtype):
    import ttnn

    return ttnn.from_torch(
        host.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _pack_matrix(device, weight, fmt):
    """Pack a 2D [out, in] matrix into interleaved DRAM (avoiding dense-reader bank padding)."""
    if kernels.enabled():
        return ops.matrix(device, weight, fmt, kernel=False)
    return ops.matrix(device, weight, fmt)


def _checked_tensor(export, name, shape=None):
    if name not in export.weight_map:
        raise ExportError(f"missing tensor {name}")
    value = export.get(name)
    if shape is not None and tuple(value.shape) != tuple(shape):
        raise ExportError(f"{name}: expected {tuple(shape)}, got {tuple(value.shape)}")
    return value


def _clamp_tensor(x, lo, hi):
    import ttnn

    has_lo = lo is not None and math.isfinite(lo)
    has_hi = hi is not None and math.isfinite(hi)
    if has_lo and has_hi:
        return ttnn.clamp(x, min=lo, max=hi)
    if has_lo:
        return ttnn.maximum(x, lo)
    if has_hi:
        return ttnn.minimum(x, hi)
    return x


class ClippableLinear:
    """Gemma 4's bias-free linear projection with optional input/output clamping and tile padding."""

    def __init__(self, export, device, prefix, out_dim, in_dim, *, clipped):
        weight_name = prefix + ".linear.weight"
        w = _checked_tensor(export, weight_name, (out_dim, in_dim))
        self.out_dim, self.in_dim = out_dim, in_dim
        self.pad_out, self.pad_in = aligned(out_dim), aligned(in_dim)
        if w.shape != (self.pad_out, self.pad_in):
            w = F.pad(w, (0, self.pad_in - in_dim, 0, self.pad_out - out_dim))
        self.fmt = matrix_format(export, weight_name)
        self.weight = _pack_matrix(device, w, self.fmt)
        self.in_min = self.in_max = self.out_min = self.out_max = None
        if clipped:
            self.in_min = self._scalar(export, prefix + ".input_min")
            self.in_max = self._scalar(export, prefix + ".input_max")
            self.out_min = self._scalar(export, prefix + ".output_min")
            self.out_max = self._scalar(export, prefix + ".output_max")

    @staticmethod
    def _scalar(export, name):
        if name not in export.weight_map:
            return None
        return float(export.get(name).float().reshape(-1)[0].item())

    def __call__(self, x):
        import ttnn

        rows = x.shape[-2]
        h = _clamp_tensor(x, self.in_min, self.in_max)
        if self.pad_in != self.in_dim:
            h = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT)
            h = ttnn.pad(h, [(0, 0), (0, 0), (0, 0), (0, self.pad_in - self.in_dim)], 0.0)
            h = ttnn.to_layout(h, ttnn.TILE_LAYOUT)
        y = ops.linear(h, self.weight, ops.fidelity_for(self.fmt))
        if y.shape[-2] != rows or y.shape[-1] != self.out_dim:
            y = y[:, :, :rows, : self.out_dim]
        return _clamp_tensor(y, self.out_min, self.out_max)


class Gemma4VisionConfig:
    """Validated Gemma 4 vision-encoder configuration (E2B/E4B and 26B/31B/MedGemma-2)."""

    def __init__(self, vc, text_dim):
        self.width = vc["hidden_size"]
        self.intermediate = vc["intermediate_size"]
        self.layers = vc["num_hidden_layers"]
        self.heads = vc["num_attention_heads"]
        self.kv_heads = vc.get("num_key_value_heads", self.heads)
        self.d = vc.get("head_dim") or (self.width // self.heads if self.heads > 0 else 0)
        self.patch_size = vc.get("patch_size", 16)
        self.pool_k = vc.get("pooling_kernel_size", 3)
        self.pos_size = vc.get("position_embedding_size", 10240)
        self.eps = float(vc.get("rms_norm_eps", 1e-6))
        self.standardize = bool(vc.get("standardize", False))
        self.clipped = bool(vc.get("use_clipped_linears", False))
        self.default_output_length = int(vc.get("default_output_length", 280))
        self.text_dim = text_dim

        if vc.get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
            raise NotImplementedError(
                f"Gemma 4 vision hidden_activation={vc.get('hidden_activation')!r}"
            )
        if vc.get("attention_bias", False):
            raise NotImplementedError("Gemma 4 vision attention_bias is unsupported")
        if self.patch_size != 16:
            raise NotImplementedError(
                f"Gemma 4 vision requires patch_size=16, got {self.patch_size}"
            )
        if self.pool_k < 1:
            raise ValueError(f"invalid Gemma 4 vision pooling_kernel_size {self.pool_k}")
        if self.width != self.heads * self.d or self.kv_heads != self.heads:
            raise NotImplementedError("Gemma 4 vision requires MHA with width == heads * head_dim")
        if self.width % 32 or self.d % 4 or self.d <= 0:
            raise NotImplementedError(
                f"Gemma 4 vision requires tile-aligned width and head_dim%4==0, got {self.width}, {self.d}"
            )
        rope = vc.get("rope_parameters") or {}
        rope_type = rope.get("rope_type", "axial")
        if rope_type not in ("default", "axial"):
            raise NotImplementedError(f"Gemma 4 vision rope_type={rope_type!r}")
        self.rope_theta = float(rope.get("rope_theta", 100.0))
        if self.rope_theta <= 0:
            raise ValueError(f"Gemma 4 vision rope_theta must be positive, got {self.rope_theta}")


def _head_rms_norm(x, weight, eps, head_dim):
    """Per-head RMSNorm over head_dim; handles non-tile-aligned head_dim (e.g. 72) exactly."""
    import ttnn

    if head_dim % 32 == 0:
        return ops.rms_norm(x, weight, eps)
    x32 = ttnn.typecast(x, ttnn.float32)
    sq = ttnn.multiply(x32, x32)
    mean_sq = ttnn.multiply(ttnn.sum(sq, dim=-1, keepdim=True), 1.0 / float(head_dim))
    ttnn.deallocate(sq)
    inv = ttnn.rsqrt(ttnn.add(mean_sq, eps))
    ttnn.deallocate(mean_sq)
    y = ttnn.multiply(x32, inv)
    ttnn.deallocate(x32)
    ttnn.deallocate(inv)
    if weight is not None:
        yw = ttnn.multiply(y, weight)
        ttnn.deallocate(y)
        y = yw
    out = ttnn.typecast(y, ttnn.bfloat16)
    ttnn.deallocate(y)
    return out


def _apply_2d_rope(x, cos_xy, sin_xy):
    """Apply Gemma 4's independent [x, y] half-head 2D axial RoPE in float32."""
    import ttnn

    d = x.shape[-1]
    half = d // 2
    qtr = half // 2
    x32 = ttnn.typecast(x, ttnn.float32)
    neg_x32 = ttnn.neg(x32)
    rm = ttnn.to_layout(x32, ttnn.ROW_MAJOR_LAYOUT)
    neg_rm = ttnn.to_layout(neg_x32, ttnn.ROW_MAJOR_LAYOUT)
    ttnn.deallocate(neg_x32)
    swapped_rm = ttnn.concat(
        [
            neg_rm[..., qtr:half],
            rm[..., :qtr],
            neg_rm[..., half + qtr :],
            rm[..., half : half + qtr],
        ],
        -1,
    )
    ttnn.deallocate(rm)
    ttnn.deallocate(neg_rm)
    swapped = ttnn.to_layout(swapped_rm, ttnn.TILE_LAYOUT)
    ttnn.deallocate(swapped_rm)
    rotated = ttnn.add(ttnn.multiply(x32, cos_xy), ttnn.multiply(swapped, sin_xy))
    ttnn.deallocate(x32)
    ttnn.deallocate(swapped)
    out = ttnn.typecast(rotated, ttnn.bfloat16)
    ttnn.deallocate(rotated)
    return out


class Gemma4VisionBlock:
    def __init__(self, export, device, cfg, i):
        p = f"model.vision_tower.encoder.layers.{i}."
        w, inter, d = cfg.width, cfg.intermediate, cfg.d
        self.cfg, self.device = cfg, device
        self.q_proj = ClippableLinear(
            export, device, p + "self_attn.q_proj", w, w, clipped=cfg.clipped
        )
        self.k_proj = ClippableLinear(
            export, device, p + "self_attn.k_proj", w, w, clipped=cfg.clipped
        )
        self.v_proj = ClippableLinear(
            export, device, p + "self_attn.v_proj", w, w, clipped=cfg.clipped
        )
        self.o_proj = ClippableLinear(
            export, device, p + "self_attn.o_proj", w, w, clipped=cfg.clipped
        )
        if d % 32 == 0:
            self.q_norm = ops.norm_weight(
                device, _checked_tensor(export, p + "self_attn.q_norm.weight", (d,))
            )
            self.k_norm = ops.norm_weight(
                device, _checked_tensor(export, p + "self_attn.k_norm.weight", (d,))
            )
        else:
            self.q_norm = _tile(
                device,
                _checked_tensor(export, p + "self_attn.q_norm.weight", (d,))
                .float()
                .reshape(1, 1, 1, d),
                ttnn_f32(),
            )
            self.k_norm = _tile(
                device,
                _checked_tensor(export, p + "self_attn.k_norm.weight", (d,))
                .float()
                .reshape(1, 1, 1, d),
                ttnn_f32(),
            )
        self.input_norm = ops.norm_weight(
            device, _checked_tensor(export, p + "input_layernorm.weight", (w,))
        )
        self.post_attn_norm = ops.norm_weight(
            device, _checked_tensor(export, p + "post_attention_layernorm.weight", (w,))
        )
        self.pre_ff_norm = ops.norm_weight(
            device, _checked_tensor(export, p + "pre_feedforward_layernorm.weight", (w,))
        )
        self.post_ff_norm = ops.norm_weight(
            device, _checked_tensor(export, p + "post_feedforward_layernorm.weight", (w,))
        )
        self.gate_proj = ClippableLinear(
            export, device, p + "mlp.gate_proj", inter, w, clipped=cfg.clipped
        )
        self.up_proj = ClippableLinear(
            export, device, p + "mlp.up_proj", inter, w, clipped=cfg.clipped
        )
        self.down_proj = ClippableLinear(
            export, device, p + "mlp.down_proj", w, inter, clipped=cfg.clipped
        )

    def _split_heads(self, t, rows):
        import ttnn

        c = self.cfg
        rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
        h = ttnn.transpose(ttnn.reshape(rm, (1, rows, c.heads, c.d)), 1, 2)
        return ttnn.to_layout(h, ttnn.TILE_LAYOUT)

    def _pad_head(self, t):
        import ttnn

        d = self.cfg.d
        if d == aligned(d):
            return t
        rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
        padded = ttnn.pad(rm, [(0, 0), (0, 0), (0, 0), (0, aligned(d) - d)], 0.0)
        ttnn.deallocate(rm)
        return ttnn.to_layout(padded, ttnn.TILE_LAYOUT)

    def __call__(self, x, cos_xy, sin_xy):
        import ttnn

        c, rows = self.cfg, x.shape[-2]
        h = ops.rms_norm(x, self.input_norm, c.eps)
        q = self._split_heads(self.q_proj(h), rows)
        k = self._split_heads(self.k_proj(h), rows)
        v = self._split_heads(self.v_proj(h), rows)
        ttnn.deallocate(h)

        q = _apply_2d_rope(_head_rms_norm(q, self.q_norm, c.eps, c.d), cos_xy, sin_xy)
        k = _apply_2d_rope(_head_rms_norm(k, self.k_norm, c.eps, c.d), cos_xy, sin_xy)
        v = _head_rms_norm(v, None, c.eps, c.d)

        q_in, k_in, v_in = self._pad_head(q), self._pad_head(k), self._pad_head(v)
        a = ttnn.transformer.scaled_dot_product_attention(
            q_in,
            k_in,
            v_in,
            is_causal=False,
            scale=1.0,
            program_config=ops.sdpa_config(self.device),
            compute_kernel_config=ops.compute_config(),
        )
        ttnn.deallocate(q_in)
        ttnn.deallocate(k_in)
        ttnn.deallocate(v_in)
        a = ttnn.to_layout(a[..., :rows, : c.d], ttnn.ROW_MAJOR_LAYOUT)
        merged = ttnn.to_layout(
            ttnn.reshape(ttnn.transpose(a, 1, 2), (1, 1, rows, c.width)), ttnn.TILE_LAYOUT
        )
        ttnn.deallocate(a)
        o = ops.rms_norm(self.o_proj(merged), self.post_attn_norm, c.eps)
        ttnn.deallocate(merged)
        x = ttnn.add(x, o)
        ttnn.deallocate(o)

        h = ops.rms_norm(x, self.pre_ff_norm, c.eps)
        gate = ops.gelu_tanh(self.gate_proj(h))
        up = self.up_proj(h)
        ttnn.deallocate(h)
        m = self.down_proj(ttnn.multiply(gate, up))
        ttnn.deallocate(gate)
        ttnn.deallocate(up)
        m = ops.rms_norm(m, self.post_ff_norm, c.eps)
        out = ttnn.add(x, m)
        ttnn.deallocate(m)
        return out


def ttnn_f32():
    import ttnn

    return ttnn.float32


class Gemma4VisionTower:
    """Patch embedder, 2D axial RoPE ViT blocks, 3x3 spatial pooler and embed_vision projector."""

    def __init__(self, export, device, cfg):
        import ttnn

        self.device, self.cfg = device, cfg
        patch_dim = 3 * cfg.patch_size * cfg.patch_size
        in_name = "model.vision_tower.patch_embedder.input_proj.weight"
        in_w = _checked_tensor(export, in_name, (cfg.width, patch_dim))
        self.input_proj_fmt = matrix_format(export, in_name)
        self.input_proj = _pack_matrix(device, in_w, self.input_proj_fmt)

        pos_table = _checked_tensor(
            export,
            "model.vision_tower.patch_embedder.position_embedding_table",
            (2, cfg.pos_size, cfg.width),
        )
        self.pos_x = ttnn.as_tensor(
            pos_table[0].to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.pos_y = ttnn.as_tensor(
            pos_table[1].to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        spatial_dim = cfg.d // 2
        inv_f = 1.0 / (
            cfg.rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)
        )
        self.inv_freq = _tile(device, inv_f.reshape(1, 1, 1, spatial_dim // 2), ttnn.float32)

        self.blocks = [Gemma4VisionBlock(export, device, cfg, i) for i in range(cfg.layers)]

        self.std_bias = self.std_scale = None
        if cfg.standardize:
            self.std_bias = _tile(
                device,
                _checked_tensor(export, "model.vision_tower.std_bias", (cfg.width,))
                .float()
                .reshape(1, 1, 1, cfg.width),
                ttnn.float32,
            )
            self.std_scale = _tile(
                device,
                _checked_tensor(export, "model.vision_tower.std_scale", (cfg.width,))
                .float()
                .reshape(1, 1, 1, cfg.width),
                ttnn.float32,
            )

        proj_name = "model.embed_vision.embedding_projection.weight"
        proj_w = _checked_tensor(export, proj_name, (cfg.text_dim, cfg.width))
        self.proj_fmt = matrix_format(export, proj_name)
        self.embed_proj = _pack_matrix(device, proj_w, self.proj_fmt)

    def _rotary(self, positions):
        """Compute device-side 2D [x, x, y, y] cos/sin tables [1, 1, N, d] in float32."""
        import ttnn

        n = positions.shape[0]
        px = _tile(self.device, positions[:, 0].float().reshape(1, 1, n, 1), ttnn.float32)
        py = _tile(self.device, positions[:, 1].float().reshape(1, 1, n, 1), ttnn.float32)
        fx = ttnn.multiply(px, self.inv_freq)
        fy = ttnn.multiply(py, self.inv_freq)
        ttnn.deallocate(px)
        ttnn.deallocate(py)
        cx = ttnn.to_layout(ttnn.cos(fx), ttnn.ROW_MAJOR_LAYOUT)
        sx = ttnn.to_layout(ttnn.sin(fx), ttnn.ROW_MAJOR_LAYOUT)
        cy = ttnn.to_layout(ttnn.cos(fy), ttnn.ROW_MAJOR_LAYOUT)
        sy = ttnn.to_layout(ttnn.sin(fy), ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(fx)
        ttnn.deallocate(fy)
        cos_rm = ttnn.concat([cx, cx, cy, cy], -1)
        sin_rm = ttnn.concat([sx, sx, sy, sy], -1)
        ttnn.deallocate(cx)
        ttnn.deallocate(sx)
        ttnn.deallocate(cy)
        ttnn.deallocate(sy)
        cos_xy = ttnn.to_layout(cos_rm, ttnn.TILE_LAYOUT)
        sin_xy = ttnn.to_layout(sin_rm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(cos_rm)
        ttnn.deallocate(sin_rm)
        return cos_xy, sin_xy

    def _pool(self, x, ph, pw):
        """2D spatial k x k average pooling and sqrt(width) scaling in float32."""
        import ttnn

        c = self.cfg
        k = c.pool_k
        x32 = ttnn.typecast(x, ttnn.float32)
        if k > 1:
            rm = ttnn.to_layout(x32, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(x32)
            grid_w = ttnn.reshape(rm, (ph, pw // k, k, c.width))
            rows_w = ph * (pw // k)
            acc_w = None
            for j in range(k):
                part = ttnn.slice(grid_w, [0, 0, j, 0], [ph, pw // k, j + 1, c.width])
                part_t = ttnn.to_layout(
                    ttnn.reshape(part, (1, 1, rows_w, c.width)), ttnn.TILE_LAYOUT
                )
                ttnn.deallocate(part)
                if acc_w is None:
                    acc_w = part_t
                else:
                    nxt = ttnn.add(acc_w, part_t)
                    ttnn.deallocate(acc_w)
                    ttnn.deallocate(part_t)
                    acc_w = nxt
            ttnn.deallocate(grid_w)
            acc_w_rm = ttnn.to_layout(acc_w, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(acc_w)
            grid_h = ttnn.reshape(acc_w_rm, (ph // k, k, pw // k, c.width))
            count = (ph // k) * (pw // k)
            acc_h = None
            for j in range(k):
                part = ttnn.slice(grid_h, [0, j, 0, 0], [ph // k, j + 1, pw // k, c.width])
                part_t = ttnn.to_layout(
                    ttnn.reshape(part, (1, 1, count, c.width)), ttnn.TILE_LAYOUT
                )
                ttnn.deallocate(part)
                if acc_h is None:
                    acc_h = part_t
                else:
                    nxt = ttnn.add(acc_h, part_t)
                    ttnn.deallocate(acc_h)
                    ttnn.deallocate(part_t)
                    acc_h = nxt
            ttnn.deallocate(grid_h)
            x32 = acc_h
            scale = math.sqrt(c.width) / float(k * k)
        else:
            scale = math.sqrt(c.width)
        scaled = ttnn.multiply(x32, scale)
        ttnn.deallocate(x32)
        if c.standardize:
            centered = ttnn.subtract(scaled, self.std_bias)
            ttnn.deallocate(scaled)
            scaled = ttnn.multiply(centered, self.std_scale)
            ttnn.deallocate(centered)
        out = ttnn.typecast(scaled, ttnn.bfloat16)
        ttnn.deallocate(scaled)
        return out

    def __call__(self, image, observe=None):
        """Encode one Gemma4ImagePrompt -> [1, 1, count, text_dim] bf16 embeddings on device."""
        import ttnn

        c = self.cfg
        ph, pw = image.grid
        n = ph * pw
        raw_px = _tile(self.device, image.pixels.float().reshape(1, 1, n, -1), ttnn.float32)
        scaled_px = ttnn.typecast(ttnn.multiply(ttnn.subtract(raw_px, 0.5), 2.0), ttnn.bfloat16)
        ttnn.deallocate(raw_px)
        x = ops.rows(
            ops.linear(scaled_px, self.input_proj, ops.fidelity_for(self.input_proj_fmt)), n
        )
        ttnn.deallocate(scaled_px)

        idx_x = ttnn.from_torch(
            image.positions[:, 0].to(torch.int32).reshape(1, n).contiguous(),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
        )
        idx_y = ttnn.from_torch(
            image.positions[:, 1].to(torch.int32).reshape(1, n).contiguous(),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
        )
        ex = ttnn.reshape(
            ttnn.embedding(idx_x, self.pos_x, layout=ttnn.TILE_LAYOUT), (1, 1, n, c.width)
        )
        ey = ttnn.reshape(
            ttnn.embedding(idx_y, self.pos_y, layout=ttnn.TILE_LAYOUT), (1, 1, n, c.width)
        )
        ttnn.deallocate(idx_x)
        ttnn.deallocate(idx_y)
        x = ttnn.add(x, ttnn.add(ex, ey))
        ttnn.deallocate(ex)
        ttnn.deallocate(ey)
        if observe:
            observe("vision patch_embed", x)

        cos_xy, sin_xy = self._rotary(image.positions)
        for i, block in enumerate(self.blocks):
            x = block(x, cos_xy, sin_xy)
            if observe:
                observe(f"vision block {i}", x)
        ttnn.deallocate(cos_xy)
        ttnn.deallocate(sin_xy)

        pooled = self._pool(x, ph, pw)
        ttnn.deallocate(x)
        if observe:
            observe("vision pooled", pooled)

        normed = ops.rms_norm(pooled, None, c.eps)
        ttnn.deallocate(pooled)
        proj = ops.rows(
            ops.linear(normed, self.embed_proj, ops.fidelity_for(self.proj_fmt)), image.count
        )
        ttnn.deallocate(normed)
        if observe:
            observe("vision projected", proj)
        return proj
