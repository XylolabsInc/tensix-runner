# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""SigLIP vision tower and image-token connector for the GR00T Eagle policies."""

from math import isqrt

from .. import ops


class Vision:
    """Load one patch grid, its full-attention encoder, and the variant's mlp1 connector."""

    def __init__(self, model):
        self.model = model
        self.spec = s = model.spec
        self.tt = model.tt
        width = s.vis_hidden
        if width != s.vis_heads * s.vis_head_dim or s.vis_head_dim_pad < s.vis_head_dim:
            raise ValueError("Inconsistent SigLIP attention dimensions")
        self.side = isqrt(s.vis_patches)
        if s.pixel_shuffle_mode == "none":
            if s.mlp1_kind != "lin" or s.vis_tokens != s.vis_patches:
                raise ValueError("Expected one linear projection per vision patch")
        elif s.pixel_shuffle_mode in ("internvl_v2", "pixel_unshuffle"):
            if (
                s.mlp1_kind != "ln_lin_gelu_lin"
                or self.side**2 != s.vis_patches
                or self.side % 2
                or 4 * s.vis_tokens != s.vis_patches
            ):
                raise ValueError("Expected a square grid of 2x2 patch groups")
        else:
            raise ValueError(f"Unknown patch ordering {s.pixel_shuffle_mode!r}")

        tower = s.backbone_prefix + "vision_model.vision_model."
        patch = tower + "embeddings.patch_embedding"
        patch_shape = (width, s.vis_patch_dim)
        if s.vis_patch_is_conv:
            size = isqrt(s.vis_patch_dim // 3)
            if 3 * size**2 != s.vis_patch_dim:
                raise ValueError("Expected square RGB patches")
            patch_shape = (width, 3, size, size)
        self.patch = self._linear(patch, patch_shape)
        position = self._get(tower + "embeddings.position_embedding.weight", (s.vis_patches, width))
        self.position = model._put(position.unsqueeze(0), self.tt.float32)
        self.blocks = []
        for i in range(s.vis_layers):
            layer = f"{tower}encoder.layers.{i}."
            attn = layer + "self_attn."
            self.blocks.append(
                (
                    self._norm(layer + "layer_norm1", width),
                    tuple(self._linear(attn + p + "_proj", (width, width)) for p in "qkv"),
                    self._linear(attn + "out_proj", (width, width)),
                    self._norm(layer + "layer_norm2", width),
                    self._linear(layer + "mlp.fc1", (s.vis_mlp, width)),
                    self._linear(layer + "mlp.fc2", (width, s.vis_mlp)),
                )
            )
        self.post = self._norm(tower + "post_layernorm", width)
        connector = s.backbone_prefix + "mlp1."
        if s.mlp1_kind == "lin":
            self.fc = self._linear(connector + "0", (s.lm_hidden, width))
        else:
            self.pre = self._norm(connector + "0", 4 * width)
            self.fc = self._linear(connector + "1", (s.lm_hidden, 4 * width))
            self.out = self._linear(connector + "3", (s.lm_hidden, s.lm_hidden))

    def _get(self, key, shape):
        value = self.model.export.get(key)
        if tuple(value.shape) != shape:
            raise ValueError(f"{key}: expected {shape}, got {tuple(value.shape)}")
        return value

    def _vector(self, key, width):
        return self.model._put(self._get(key, (width,)).reshape(1, 1, width))

    def _norm(self, name, width):
        return self._vector(name + ".weight", width), self._vector(name + ".bias", width)

    def _linear(self, name, shape):
        key = name + ".weight"
        weight = self._get(key, shape)
        fmt = "bf16" if weight.ndim == 4 else self.model._fmt(key)
        matrix = self.model._put_matrix(weight.flatten(1).T, fmt)
        return matrix, self._vector(name + ".bias", shape[0])

    def _project(self, x, params):
        return self.model._matmul(x, *params, hi_lo=True)

    def _normalize(self, x, params, eps):
        """Keep the centered activations and variance in FP32 through all 27 blocks."""
        t = self.tt
        weight, bias = (t.typecast(v, t.float32) for v in params)
        center = t.subtract(x, t.mean(x, dim=-1, keepdim=True))
        variance = t.mean(t.square(center), dim=-1, keepdim=True)
        unit = t.multiply(center, t.rsqrt(t.add(variance, eps)))
        return t.add(t.multiply(unit, weight), bias)

    def _attention_product(self, x, y):
        # The shared matmul splits its left operand. The right operand here is an
        # activation too, so preserve its residual in a third BF16 product.
        t = self.tt
        hi = t.typecast(y, t.bfloat16)
        lo = t.typecast(t.subtract(y, t.typecast(hi, t.float32)), t.bfloat16)
        return t.add(
            self.model._matmul(x, hi, hi_lo=True, out_dtype=t.float32),
            self.model._matmul(x, lo, hi_lo=False, out_dtype=t.float32),
        )

    def _attention(self, q, k, v):
        t = self.tt
        logits = self._attention_product(q, t.transpose(k, -2, -1))
        logits = t.multiply(logits, self.spec.vis_head_dim**-0.5)
        logits = t.subtract(logits, t.max(logits, dim=-1, keepdim=True))
        exp = t.exp(logits, fast_and_approximate_mode=False)
        total = t.sum(exp, dim=-1, keepdim=True, compute_kernel_config=ops.compute_config("hifi4"))
        return self._attention_product(t.multiply(exp, t.reciprocal(total)), v)

    def _heads(self, x):
        # A 72-channel boundary bisects a BFP block. Pad the projected activations
        # so the stored projection never needs new block exponents.
        t, s = self.tt, self.spec
        h = t.to_layout(x, t.ROW_MAJOR_LAYOUT)
        h = t.reshape(h, (1, s.vis_patches, s.vis_heads, s.vis_head_dim))
        pad = s.vis_head_dim_pad - s.vis_head_dim
        if pad:
            h = t.pad(h, [(0, 0), (0, 0), (0, 0), (0, pad)], 0)
        return t.to_layout(t.transpose(h, 1, 2), t.TILE_LAYOUT)

    def _merge(self, a):
        t, s = self.tt, self.spec
        a = t.to_layout(a, t.ROW_MAJOR_LAYOUT)
        a = t.transpose(a, 1, 2)[..., : s.vis_head_dim]
        return t.to_layout(t.reshape(a, (1, s.vis_patches, s.vis_hidden)), t.TILE_LAYOUT)

    def _group(self, x):
        """Gather neighbors in raster order. N1.6 interleaves offsets within each channel."""
        t, s = self.tt, self.spec
        side, width = self.side // 2, s.vis_hidden
        x = t.to_layout(x, t.ROW_MAJOR_LAYOUT)
        x = t.reshape(x, (side, 2, side, 2 * width))
        x = t.transpose(x, 1, 2)
        if s.pixel_shuffle_mode == "pixel_unshuffle":
            x = t.transpose(t.reshape(x, (1, s.vis_tokens, 4, width)), 2, 3)
        return t.to_layout(t.reshape(x, (1, s.vis_tokens, 4 * width)), t.TILE_LAYOUT)

    def __call__(self, pixel_values):
        """Encode [1, patches, patch_dim] device rows (HWC for N1.6, CHW for the convs)."""
        s, t = self.spec, self.tt
        expected = (1, s.vis_patches, s.vis_patch_dim)
        if tuple(pixel_values.shape) != expected:
            raise ValueError(f"Expected pixel_values {expected}, got {tuple(pixel_values.shape)}")
        x = t.add(self._project(pixel_values, self.patch), self.position)
        for norm1, qkv, out, norm2, fc1, fc2 in self.blocks:
            h = self._normalize(x, norm1, s.vis_ln_eps)
            q, k, v = (self._heads(self._project(h, p)) for p in qkv)
            a = self._attention(q, k, v)
            x = t.add(x, self._project(self._merge(a), out))
            h = self._normalize(x, norm2, s.vis_ln_eps)
            h = t.gelu(self._project(h, fc1), variant=t.GeluVariant.Tanh)
            x = t.add(x, self._project(h, fc2))
        x = self._normalize(x, self.post, s.vis_ln_eps)
        if s.mlp1_kind == "lin":
            return self._project(x, self.fc)
        x = self._normalize(self._group(x), self.pre, 1e-5)
        x = t.gelu(self._project(x, self.fc), variant=t.GeluVariant.Accurate)
        return self._project(x, self.out)
