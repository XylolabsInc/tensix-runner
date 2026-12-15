# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Ming-Image's Qwen-Image VAE decoder for one frame, BF16, in flattened NHWC on the device.

One frame decoded from an empty causal cache reduces every 3x3x3 convolution to its last
temporal tap (stored by the export) and skips the temporal up-sampling. Normalization is the
VAE's channel RMS norm: L2-normalize each pixel's channels, times sqrt(C) and the gain.
The decoder emits four channels (RGBA), clamped to [-1, 1] by the byte packer.
"""

import os
from functools import cached_property
from itertools import pairwise

from ... import ops
from ..z_image.dit import _BiasedLinear
from ..z_image.pixels import pack_rgb
from ..z_image.vae import STRIP_ROWS, _Conv, _ShortcutProjection, _time_stage
from .bundle import vae_widths

EPSILON = 1e-12


def _matrix(read):
    def flat(name):
        value = read(name)
        return value.flatten(1) if name.endswith(".weight") else value

    return flat


class _Norm:
    def __init__(self, device, read, name):
        self.gain = ops.norm_weight(device, read(name + ".gamma"))

    def __call__(self, x):
        # x / sqrt(mean(x^2)) is x * sqrt(C) / ||x||: F.normalize times sqrt(C).
        return ops.rms_norm(x, self.gain, EPSILON)


class _Shortcut(_ShortcutProjection):
    """Z-Image's bounded 1x1 matmul with an input block width that divides K."""

    def __init__(self, device, read, name, side, *, max_rows=STRIP_ROWS):
        import ttnn

        super().__init__(device, read, name, side, max_rows=max_rows)
        k_tiles = self.weight.shape[-2] // 32
        width = next(w for w in (4, 3, 2, 1) if k_tiles % w == 0)
        p = self.program
        self.program = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=p.compute_with_storage_grid_size,
            in0_block_w=width,
            out_subblock_h=p.out_subblock_h,
            out_subblock_w=p.out_subblock_w,
            out_block_h=p.out_block_h,
            per_core_M=p.per_core_M,
            per_core_N=p.per_core_N,
            fuse_batch=True,
            mcast_in0=False,
        )


class ResNet:
    def __init__(self, device, read, name, side, in_dim, out_dim, max_rows):
        self.norm1, self.norm2 = (
            _Norm(device, read, name + ".norm1"),
            _Norm(device, read, name + ".norm2"),
        )
        self.conv1 = _Conv(device, read, name + ".conv1", side, max_rows=max_rows)
        self.conv2 = _Conv(device, read, name + ".conv2", side, max_rows=max_rows)
        self.shortcut = None
        if in_dim != out_dim:
            projection = _Shortcut if side > 256 else _Conv
            self.shortcut = projection(
                device, read, name + ".conv_shortcut", side, max_rows=max_rows
            )

    def __call__(self, x):
        import ttnn

        skip = x if self.shortcut is None else self.shortcut(x)
        x = self.conv1(ttnn.silu(self.norm1(x)))
        x = self.conv2(ttnn.silu(self.norm2(x)))
        return ttnn.add(x, skip)


class Attention:
    """Single-head attention over all pixels with 1x1 Q/K/V and output projections."""

    def __init__(self, device, read, name, width):
        self.width = width
        self.norm = _Norm(device, read, name + "norm")
        self.qkv = _BiasedLinear(device, _matrix(read), name + "to_qkv")
        self.proj = _BiasedLinear(device, _matrix(read), name + "proj")
        self.program = ops.sdpa_config(device)

    def __call__(self, x):
        import ttnn

        qkv = self.qkv(self.norm(x))
        n, c = qkv.shape[-2], self.width
        q, k, v = (ttnn.slice(qkv, [0, 0, 0, i * c], [1, 1, n, (i + 1) * c]) for i in range(3))
        out = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            scale=c**-0.5,
            program_config=self.program,
            compute_kernel_config=ops.compute_config(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return ttnn.add(x, self.proj(out))


class Upsample:
    def __init__(self, device, read, name, side, max_rows):
        self.side = side
        self.conv = _Conv(device, read, name, 2 * side, row_major=True, max_rows=max_rows)

    def __call__(self, x):
        import ttnn

        side, channels = self.side, x.shape[-1]
        image = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (1, side, side, channels))
        return self.conv(
            ttnn.upsample(image, 2, mode="nearest", memory_config=ttnn.DRAM_MEMORY_CONFIG)
        )


class DecoderLayers:
    def __init__(self, device, read, config, size, max_rows=STRIP_ROWS):
        dims = vae_widths(config)
        side = size // 8
        self.scale = float(config["scaling_factor"])
        self.post_quant = _BiasedLinear(device, _matrix(read), "decoder.post_quant_conv")
        self.stem = _Conv(device, read, "decoder.conv_in", side, max_rows=max_rows)
        mid = "decoder.mid_block."
        self.middle = (
            ResNet(device, read, mid + "resnets.0", side, dims[0], dims[0], max_rows),
            Attention(device, read, mid + "attentions.0.", dims[0]),
            ResNet(device, read, mid + "resnets.1", side, dims[0], dims[0], max_rows),
        )
        self.up = []
        for i, (in_dim, out_dim) in enumerate(pairwise(dims)):
            width = in_dim // 2 if i > 0 else in_dim
            layers = []
            for j in range(3):
                name = f"decoder.up_blocks.{i}.resnets.{j}"
                layers.append(ResNet(device, read, name, side, width, out_dim, max_rows))
                width = out_dim
            if i < len(dims) - 2:
                name = f"decoder.up_blocks.{i}.upsamplers.0.resample.1"
                layers.append(Upsample(device, read, name, side, max_rows))
                side *= 2
            self.up.append(layers)
        self.norm_out = _Norm(device, read, "decoder.norm_out")
        self.conv_out = _Conv(device, read, "decoder.conv_out", side, max_rows=max_rows)

    def latent_rows(self, latent):
        """FP32 NCHW latent to BF16, divided by the scaling factor, as flattened NHWC rows."""
        import ttnn

        _, channels, h, w = latent.shape
        x = ttnn.typecast(ttnn.to_layout(latent, ttnn.TILE_LAYOUT), ttnn.bfloat16)
        x = ttnn.typecast(ttnn.divide(ttnn.typecast(x, ttnn.float32), self.scale), ttnn.bfloat16)
        x = ttnn.permute(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (0, 2, 3, 1))
        return ttnn.to_layout(ttnn.reshape(x, (1, 1, h * w, channels)), ttnn.TILE_LAYOUT)

    def stages(self, latent, timing_device=None):
        """Yield (name, rows) after each stage, ending with the four output channels."""
        import ttnn

        with _time_stage(timing_device, "stem"):
            x = self.stem(self.post_quant(self.latent_rows(latent)))
        yield "stem", x
        with _time_stage(timing_device, "middle"):
            for layer in self.middle:
                x = layer(x)
        yield "middle", x
        for i, block in enumerate(self.up):
            with _time_stage(timing_device, f"up{i}"):
                for layer in block:
                    x = layer(x)
            yield f"up{i}", x
        with _time_stage(timing_device, "rgba"):
            x = self.conv_out(ttnn.silu(self.norm_out(x)))
        yield "output", x

    def __call__(self, latent, timing_device=None):
        for _, x in self.stages(latent, timing_device):
            pass
        return x


class VAEDecoder:
    """Decode a final NCHW latent to RGBA bytes on the device."""

    def __init__(self, device, component, size):
        self.device, self.component, self.size = device, component, size
        side = size // 8
        # Bound each convolution strip like Z-Image's 1024 px decode once maps grow wide.
        self.max_rows = STRIP_ROWS if size <= 1024 else 8
        self.side = side

    @cached_property
    def layers(self):
        return DecoderLayers(
            self.device, self.component.get, self.component.config, self.size, self.max_rows
        )

    def __call__(self, latent):
        side = self.side
        if tuple(latent.shape) != (1, 16, side, side):
            raise ValueError(f"expected a (1,16,{side},{side}) latent")
        timing = self.device if os.environ.get("MING_VAE_TIMING") == "1" else None
        rgba = self.layers(latent, timing)
        return pack_rgb(rgba, self.size, self.size, channels=4)
