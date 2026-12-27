# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Batch-one Z-Image projections, time conditioning and bidirectional DiT blocks."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from ... import ops
from ...host_memory import safe_open
from ._metal import fp32_indices
from .bundle import JOINT_LAYERS, REFINER_LAYERS, PackedSwiGLU, TransformerComponent
from .patch import pad_projected_rows, patchify, unpatchify
from .positions import RotaryTables, padded_rows, position_ids

WIDTH = 3840
HEADS = 30
HEAD_DIM = 128
EPS = 1e-5
TIME_WIDTH = 256


class OriginalDiTWeights:
    """Load original transformer tensors at the BF16 precision used by the fixture."""

    def __init__(self, checkpoint):
        self.root = Path(checkpoint) / "transformer"
        index = self.root / "diffusion_pytorch_model.safetensors.index.json"
        self.shards = json.loads(index.read_text())["weight_map"]

    def __call__(self, name):
        with safe_open(self.root / self.shards[name], framework="pt", device="cpu") as shard:
            value = shard.get_tensor(name)
        if value.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"{name} must have FP32 or BF16 checkpoint storage")
        return value.to(torch.bfloat16)

    def rotate_half_weight(self, name, heads):
        return _half_order(self(name), heads)


def _row(device, value):
    import ttnn

    return ttnn.as_tensor(
        value.reshape(1, 1, 1, -1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class _BiasedLinear:
    def __init__(self, device, read, name):
        self.weight = ops.matrix(device, read(name + ".weight"), "bf16", kernel=False)
        self.bias = _row(device, read(name + ".bias"))

    def __call__(self, x):
        import ttnn

        return ttnn.linear(
            x,
            self.weight,
            bias=self.bias,
            compute_kernel_config=ops.compute_config(matmul=True, device=x.device()),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )


class InputProjections:
    """Project real image/caption rows and then append the corresponding learned row."""

    def __init__(self, device, read):
        self.image_linear = _BiasedLinear(device, read, "all_x_embedder.2-1")
        self.caption_linear = _BiasedLinear(device, read, "cap_embedder.1")
        self.caption_norm = ops.norm_weight(device, read("cap_embedder.0.weight"))
        self.image_pad = _row(device, read("x_pad_token"))
        self.caption_pad = _row(device, read("cap_pad_token"))

    def image(self, latent):
        return pad_projected_rows(self.image_linear(patchify(latent)), self.image_pad)

    def caption(self, rows):
        return pad_projected_rows(
            self.caption_linear(ops.rms_norm(rows, self.caption_norm, EPS)), self.caption_pad
        )


class TimeEmbedding:
    """FP32 Fourier features of the normalized time, then BF16 256→1024→256 SiLU MLP."""

    def __init__(self, device, read):
        import ttnn

        half = TIME_WIDTH // 2
        indices = fp32_indices(device, half)
        self.frequencies = ttnn.exp(ttnn.multiply(indices, -math.log(10000.0) / half))
        self.up = _BiasedLinear(device, read, "t_embedder.mlp.0")
        self.down = _BiasedLinear(device, read, "t_embedder.mlp.2")

    def features(self, tau):
        import ttnn

        phase = ttnn.multiply(self.frequencies, ttnn.multiply(tau, 1000.0))
        return ttnn.concat([ttnn.cos(phase), ttnn.sin(phase)], dim=-1)

    def __call__(self, tau):
        import ttnn

        features = ttnn.typecast(self.features(tau), ttnn.bfloat16)
        return self.down(ttnn.silu(self.up(features)))


@dataclass(frozen=True)
class Modulation:
    attn_scale: object
    attn_gate: object
    ffn_scale: object
    ffn_gate: object


class BlockModulation:
    """One biased projection of time, with independent scale and gate for each residual."""

    def __init__(self, device, read, name):
        self.linear = _BiasedLinear(device, read, name + ".adaLN_modulation.0")

    def __call__(self, time):
        import ttnn

        raw = self.linear(time)
        attn_scale, attn_gate, ffn_scale, ffn_gate = (
            ttnn.slice(raw, [0, 0, 0, i * WIDTH], [1, 1, 1, (i + 1) * WIDTH]) for i in range(4)
        )
        return Modulation(
            ttnn.add(attn_scale, 1.0),
            ttnn.tanh(attn_gate),
            ttnn.add(ffn_scale, 1.0),
            ttnn.tanh(ffn_gate),
        )


def _half_order(value, heads):
    """Reorder the output lanes of a Q/K matrix or norm gain for rotate-half."""
    head_dim = value.shape[0] // heads
    lanes = value.reshape(heads, head_dim, *value.shape[1:])
    return torch.cat((lanes[:, ::2], lanes[:, 1::2]), dim=1).reshape(value.shape)


class DiTBlock:
    """One noise refiner, caption refiner or joint block with 32-row full SDPA chunks."""

    def __init__(self, device, weights, name):
        # Another family's component class can declare the same reads with native_dit_component.
        if isinstance(weights, TransformerComponent) or (
            getattr(type(weights), "native_dit_component", False) is True
        ):
            read = weights.get
            refiners = weights.config["n_refiner_layers"]
            layers = weights.config["n_layers"]
        elif isinstance(weights, OriginalDiTWeights):
            read = weights
            refiners, layers = REFINER_LAYERS, JOINT_LAYERS
        else:
            raise TypeError("DiT blocks require a transformer component or original checkpoint")
        kind, _, index = name.partition(".")
        limit = {
            "noise_refiner": refiners,
            "context_refiner": refiners,
            "layers": layers,
        }.get(kind, 0)
        if not index.isdecimal() or not 0 <= int(index) < limit:
            raise ValueError(f"unknown Z-Image block {name!r}")
        self.sdpa = ops.sdpa_config(device)

        def weight_name(key):
            return f"{name}.{key}.weight"

        def weight(key):
            return read(weight_name(key))

        def norm(key):
            return ops.norm_weight(device, weight(key))

        q, k, v = ("attention.to_q", "attention.to_k", "attention.to_v")
        mlp = ("feed_forward.w1", "feed_forward.w3", "feed_forward.w2")
        if isinstance(weights, OriginalDiTWeights):
            qkv = torch.cat(
                (
                    weights.rotate_half_weight(weight_name(q), HEADS),
                    weights.rotate_half_weight(weight_name(k), HEADS),
                    weight(v),
                )
            )
            self.qkv = ops.matrix(device, qkv, "bf16", kernel=False)
            del qkv
            self.out = ops.matrix(device, weight("attention.to_out.0"), "bf16", kernel=False)
            self.ffn = ops.SwiGLU(device, *(weight(key) for key in mlp), ("bf16",) * 3)
            q_gain = weights.rotate_half_weight(weight_name("attention.norm_q"), 1)
            k_gain = weights.rotate_half_weight(weight_name("attention.norm_k"), 1)
        else:
            self.qkv = weights.fused_qkv(device, [weight_name(key) for key in (q, k, v)])
            self.out = weights.matrix(device, weight_name("attention.to_out.0"))
            self.ffn = PackedSwiGLU(weights, device, [weight_name(key) for key in mlp])
            q_gain, k_gain = weight("attention.norm_q"), weight("attention.norm_k")
        self.q_norm, self.k_norm = ops.norm_weight(device, q_gain), ops.norm_weight(device, k_gain)
        self.attn_in, self.attn_out = norm("attention_norm1"), norm("attention_norm2")
        self.ffn_in, self.ffn_out = norm("ffn_norm1"), norm("ffn_norm2")
        self.modulate = None if kind == "context_refiner" else BlockModulation(device, read, name)

    def _attention(self, rows, cos, sin, windows=None):
        import ttnn

        q, k, v = ops.split_qkv(ops.linear(rows, self.qkv), HEADS, HEADS)
        q = ttnn.experimental.rotary_embedding_hf(
            ops.rms_norm(q, self.q_norm, EPS), cos, sin, is_decode_mode=False
        )
        k = ttnn.experimental.rotary_embedding_hf(
            ops.rms_norm(k, self.k_norm, EPS), cos, sin, is_decode_mode=False
        )
        # windows, when given, are cumulative row boundaries that confine attention to blocks.
        extra = {} if windows is None else {"cu_window_seqlens": windows}
        joined = ops.join_heads(
            ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=False,
                scale=HEAD_DIM**-0.5,
                program_config=self.sdpa,
                compute_kernel_config=ops.compute_config(),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                **extra,
            )
        )
        return ops.linear(joined, self.out)

    def __call__(self, rows, rotary, time=None, windows=None):
        """Consume tiled [1,1,S,3840] rows and matching device cos/sin tensors."""
        import ttnn

        if (time is None) != (self.modulate is None):
            raise ValueError("time is required for noise and joint blocks only")
        cos, sin = rotary
        attn_in = ops.rms_norm(rows, self.attn_in, EPS)
        if self.modulate is not None:
            mod = self.modulate(time)
            attn_in = ttnn.multiply(attn_in, mod.attn_scale)
        attention = ops.rms_norm(self._attention(attn_in, cos, sin, windows), self.attn_out, EPS)
        if self.modulate is not None:
            attention = ttnn.multiply(attention, mod.attn_gate)
        rows = ttnn.add(rows, attention)

        ffn_in = ops.rms_norm(rows, self.ffn_in, EPS)
        if self.modulate is not None:
            ffn_in = ttnn.multiply(ffn_in, mod.ffn_scale)
        ffn = ops.rms_norm(self.ffn(ffn_in), self.ffn_out, EPS)
        if self.modulate is not None:
            ffn = ttnn.multiply(ffn, mod.ffn_gate)
        return ttnn.add(rows, ffn)


class FinalProjection:
    """Read the real image prefix of the joint stream and produce BCFHW velocity."""

    def __init__(self, device, read):
        self.scale = _BiasedLinear(device, read, "all_final_layer.2-1.adaLN_modulation.1")
        self.linear = _BiasedLinear(device, read, "all_final_layer.2-1.linear")

    def __call__(self, rows, time, shape):
        import ttnn

        _, _, frames, height, width = shape
        count = frames * (height // 2) * (width // 2)
        rows = ttnn.slice(rows, [0, 0, 0, 0], [1, 1, count, WIDTH])
        scale = ttnn.add(self.scale(ttnn.silu(time)), 1.0)
        rows = ttnn.layer_norm(rows, epsilon=1e-6, compute_kernel_config=ops.compute_config())
        return unpatchify(self.linear(ttnn.multiply(rows, scale)), shape)


@dataclass(frozen=True)
class DiTRotary:
    image: tuple
    caption: tuple
    joint: tuple


class DiT:
    """Device stages of the batch-one Z-Image-Turbo transformer."""

    def __init__(self, device, component):
        expected = {
            "dim": WIDTH,
            "n_heads": HEADS,
            "cap_feat_dim": 2560,
            "in_channels": 16,
        }
        if any(component.config[key] != value for key, value in expected.items()):
            raise ValueError("unsupported Z-Image-Turbo transformer dimensions")
        if (
            component.config.get("norm_eps", EPS) != EPS
            or component.config.get("t_scale", 1000) != 1000
        ):
            raise ValueError("unsupported Z-Image-Turbo normalization epsilon or time scale")
        self.device, self.component = device, component
        self.refiner_layers = component.config["n_refiner_layers"]
        self.joint_layers = component.config["n_layers"]
        self.inputs = InputProjections(device, component.get)
        self.time = TimeEmbedding(device, component.get)
        self.final = FinalProjection(device, component.get)
        self.rotary = RotaryTables(device, (component.rotary[f"axis{i}"] for i in range(3)))
        self._blocks = {}

    def block(self, name):
        """Load and fuse a block once, then retain its matrices across denoise steps."""
        if name not in self._blocks:
            self._blocks[name] = DiTBlock(self.device, self.component, name)
        return self._blocks[name]

    def load_blocks(self):
        for group, count in (
            ("context_refiner", self.refiner_layers),
            ("noise_refiner", self.refiner_layers),
            ("layers", self.joint_layers),
        ):
            for i in range(count):
                self.block(f"{group}.{i}")

    def position_rows(self, caption_length, latent_shape):
        import ttnn

        _, _, h, w = latent_shape
        image_ids, caption_ids = position_ids(self.device, caption_length, (1, h // 2, w // 2))
        image = self.rotary.gather(image_ids).for_attention()
        caption = self.rotary.gather(caption_ids).for_attention()
        joint = tuple(ttnn.concat([x, c], dim=2) for x, c in zip(image, caption, strict=True))
        return DiTRotary(image, caption, joint)

    def refine_caption(self, rows, rotary):
        """Project [1,L,2560] caption rows, append learned padding and refine."""
        import ttnn

        _, length, width = rows.shape
        rows = ttnn.reshape(rows, (1, 1, length, width), (1, 1, padded_rows(length), width))
        rows = self.inputs.caption(rows)
        for i in range(self.refiner_layers):
            rows = self.block(f"context_refiner.{i}")(rows, rotary)
        return rows

    def refine_image(self, latent, rotary, tau):
        """Embed time, project BF16 image patches and refine."""
        import ttnn

        time = self.time(tau)
        batch, channels, h, w = latent.shape
        image = ttnn.reshape(ttnn.typecast(latent, ttnn.bfloat16), (batch, channels, 1, h, w))
        image = self.inputs.image(image)
        for i in range(self.refiner_layers):
            image = self.block(f"noise_refiner.{i}")(image, rotary, time)
        return image, time

    def joint_input(self, latent, caption, rotary, tau):
        """Start the joint stream from refined image rows followed by refined caption rows."""
        import ttnn

        image, time = self.refine_image(latent, rotary.image, tau)
        return ttnn.concat([image, caption], dim=2), time

    def velocity(self, rows, time, latent_shape):
        """Project and unpatchify the image prefix to raw NCHW velocity."""
        import ttnn

        batch, channels, h, w = latent_shape
        return ttnn.reshape(self.final(rows, time, (batch, channels, 1, h, w)), latent_shape)
