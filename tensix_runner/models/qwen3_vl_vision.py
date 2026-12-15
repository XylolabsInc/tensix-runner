# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3-VL's bidirectional vision transformer and four patch mergers on one chip."""

import math

import torch
import torch.nn.functional as F

from .. import kernels, ops, weights
from ..export import ExportError
from ..rope import inv_freq


def aligned(n, multiple=32):
    return -(-n // multiple) * multiple


class VisionConfig:
    """The patch layout, full-attention blocks, axial rotation and optional DeepStack taps."""

    def __init__(self, vc, text_width, *, require_deepstack=True):
        for key, expected in {
            "in_channels": 3,
            "temporal_patch_size": 2,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "hidden_act": "gelu_pytorch_tanh",
            "out_hidden_size": text_width,
        }.items():
            if vc.get(key) != expected:
                raise NotImplementedError(f"vision {key} must be {expected!r}")
        if vc.get("window_size") or vc.get("sliding_window") or vc.get("use_sliding_window"):
            raise NotImplementedError("windowed vision attention is unsupported")
        self.depth = vc["depth"]
        full = vc.get("fullatt_block_indexes")
        if full is not None and sorted(full) != list(range(self.depth)):
            raise NotImplementedError("all vision blocks must use full attention")
        rope = vc.get("rope_parameters") or vc.get("rope_scaling") or {}
        if (
            any(rope.get(key, "axial") != "axial" for key in ("type", "rope_type"))
            or vc.get("rope_type", "axial") != "axial"
            or set(rope) - {"type", "rope_type", "rope_theta", "partial_rotary_factor"}
            or rope.get("rope_theta", vc.get("rope_theta", 10000)) != 10000
            or rope.get("partial_rotary_factor", 1) != 1
            or vc.get("partial_rotary_factor", 1) != 1
        ):
            raise NotImplementedError("vision requires full axial RoPE with base 10000")
        if vc.get("interpolation_mode", "bilinear") != "bilinear" or not vc.get(
            "interpolation_align_corners", True
        ):
            raise NotImplementedError(
                "vision positions require bilinear interpolation with aligned corners"
            )
        if vc.get("merger_hidden_act", "gelu") != "gelu" or vc.get("merger_type", "mlp") != "mlp":
            raise NotImplementedError("vision requires the GELU patch merger")
        self.width, self.heads = vc["hidden_size"], vc["num_heads"]
        self.d = self.width // self.heads if self.heads > 0 else 0
        if (
            self.width != self.d * self.heads
            or self.d not in (64, 72)
            or self.width % 32
            or vc.get("head_dim", self.d) not in (None, self.d)
        ):
            raise NotImplementedError("vision requires whole heads of width 64 or 72")
        self.hidden, self.output = vc["intermediate_size"], text_width
        indexes = vc.get("deepstack_visual_indexes")
        self.taps = tuple(indexes) if isinstance(indexes, (list, tuple)) else ()
        bad_taps = len(self.taps) != 3 if require_deepstack else len(self.taps) not in (0, 3)
        if (
            bad_taps
            or any(type(i) is not int for i in self.taps)
            or tuple(sorted(set(self.taps))) != self.taps
            or (self.taps and (self.taps[0] < 0 or self.taps[-1] >= self.depth))
        ):
            raise NotImplementedError(
                "vision requires three distinct increasing DeepStack taps within the tower"
                if require_deepstack
                else "vision DeepStack taps must be empty or three distinct increasing indexes"
            )
        self.positions = vc["num_position_embeddings"]
        self.side = math.isqrt(self.positions)
        if not self.side or self.side**2 != self.positions:
            raise ValueError("vision position table must be a square grid")


def parameters(c):
    """Yield each visual tensor's relative name, stored shape and device layout in tower order."""

    def linear(prefix, out_shape, in_shape):
        yield prefix + ".weight", (out_shape, *in_shape), "matrix"
        yield prefix + ".bias", (out_shape,), "tiled_vector"

    def norm(prefix, width, layout="norm"):
        for field in ("weight", "bias"):
            yield f"{prefix}.{field}", (width,), layout

    v = c.width
    yield from linear("patch_embed.proj", v, (3, 2, 16, 16))
    yield "pos_embed.weight", (c.positions, v), "table"
    for i in range(c.depth):
        base = f"blocks.{i}."
        yield from norm(base + "norm1", v)
        yield from linear(base + "attn.qkv", 3 * v, (v,))
        yield from linear(base + "attn.proj", v, (v,))
        yield from norm(base + "norm2", v)
        yield from linear(base + "mlp.linear_fc1", c.hidden, (v,))
        yield from linear(base + "mlp.linear_fc2", v, (c.hidden,))
    for name in ("merger", *(f"deepstack_merger_list.{j}" for j in range(len(c.taps)))):
        # The streaming LayerNorm kernel reads a wide group's scale and bias as tiled rows.
        if name == "merger":
            yield from norm(name + ".norm", v)
        else:
            yield from norm(name + ".norm", 4 * v, "tiled_vector")
        yield from linear(name + ".linear_fc1", 4 * v, (4 * v,))
        yield from linear(name + ".linear_fc2", c.output, (4 * v,))


def storage_shape(shape, kind):
    """Physical weight dimensions, including the zero rows and columns of the 4304-wide MLP."""
    if kind == "matrix":
        return (aligned(shape[0]), aligned(math.prod(shape[1:])))
    if kind == "tiled_vector":
        return (1, 1, 1, aligned(shape[0]))
    if kind == "norm":
        return (1, 1, shape[0] // 32, 32)
    return shape


def parameter_layout(value, shape, kind):
    """Flatten and zero-pad the stored tensor for its matrix, vector or table loader."""
    target = storage_shape(shape, kind)
    if kind == "matrix":
        w = value.flatten(1)
        if w.shape != target:
            w = F.pad(w, (0, target[1] - w.shape[1], 0, target[0] - w.shape[0]))
        return w
    if kind == "tiled_vector" and shape[0] != target[-1]:
        value = F.pad(value, (0, target[-1] - shape[0]))
    return value.reshape(target)


def matrix_format(export, name):
    """Return the packed BFP format of a visual matrix when listed in tensix_pack.json, else bf16."""
    records = getattr(export, "records", None)
    if isinstance(records, dict) and name in records:
        fmt = records[name].get("format", "bf16")
        if fmt in ("bf16", "bfp8", "bfp4"):
            return fmt
    return "bf16"


def pack_parameter(device, value, shape, kind, fmt="bf16", *, kernel=True):
    """The same format conversion for loading and checking, including the flattened patch kernel."""
    import ttnn

    layout = parameter_layout(value, shape, kind)
    if kind == "matrix":
        if device is None:
            return weights.pack(layout, fmt)
        if kernel:
            return ops.matrix(device, layout, fmt)
        return ops.matrix(device, layout, fmt, kernel=False)
    return ttnn.as_tensor(
        layout,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT if kind == "tiled_vector" else ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG if device is not None else None,
    )


def checked_value(export, name, shape):
    """Read one indexed bf16 tensor and check its stored dimensions."""
    if name not in export.weight_map:
        raise ExportError(f"missing tensor {name}")
    value = export.get(name)
    if tuple(value.shape) != shape or value.dtype != torch.bfloat16:
        raise ExportError(f"{name}: expected bf16 {shape}, got {value.dtype} {tuple(value.shape)}")
    return value


def unpack_matrix(packed):
    """Recover [out,in] rows from stock TT-NN or the dense reader's bank-padded matrix."""
    import ttnn

    if isinstance(packed, kernels.Weight):
        packed = ttnn.to_memory_config(packed.t, ttnn.DRAM_MEMORY_CONFIG)
    return ttnn.to_torch(packed).reshape(-1, packed.shape[-1]).T


def patch_coordinates(h, w):
    """Unmerged patch row and column numbers in the order consumed by all four mergers."""
    group = torch.arange(h * w) // 4
    inner = torch.arange(h * w) % 4
    return group // (w // 2) * 2 + inner // 2, group % (w // 2) * 2 + inner % 2


def axial_tables(length, head_dim):
    """One spatial axis of the vision cos/sin tables, before any head padding, in float32."""
    angles = torch.outer(torch.arange(length).float(), inv_freq(head_dim // 2, 10000))
    return angles.cos(), angles.sin()


def _tile(device, host, dtype):
    import ttnn

    return ttnn.from_torch(host.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


class VisionGrid:
    """Device coordinates shared by the position-table interpolation and all vision blocks."""

    def __init__(self, device, h, w, c):
        import ttnn

        self.device, self.h, self.w, self.side = device, h, w, c.side
        coords = patch_coordinates(h, w)
        self.axes = [_tile(device, a.float().reshape(-1, 1), ttnn.float32) for a in coords]
        # embedding accepts bf16 weights only. gather keeps every bit of these fp32 frequencies.
        indices = [ttnn.expand(ttnn.typecast(a, ttnn.uint32), [h * w, c.d // 4]) for a in self.axes]
        self.rotary = []
        for host in axial_tables(max(h, w), c.d):
            table = _tile(device, host, ttnn.float32)
            half = ttnn.concat([ttnn.gather(table, 0, index) for index in indices], -1)
            full = ttnn.concat([half, half], -1)
            self.rotary.append(ttnn.reshape(full, (1, 1, h * w, c.d)))

    def learned_positions(self, table):
        """Interpolate four neighboring rows of the learned grid in float32."""
        import ttnn

        axes = []
        for coord, length in zip(self.axes, (self.h, self.w)):
            at = ttnn.multiply(coord, (self.side - 1) / max(1, length - 1))
            lo = ttnn.floor(at)
            hi = ttnn.clamp(ttnn.add(lo, 1.0), max=self.side - 1)
            fract = ttnn.subtract(at, lo)
            axes.append(((lo, ttnn.rsub(fract, 1.0)), (hi, fract)))
        total = None
        rows = self.h * self.w
        for y, wy in axes[0]:
            for x, wx in axes[1]:
                idx = ttnn.typecast(ttnn.add(ttnn.multiply(y, self.side), x), ttnn.uint32)
                idx = ttnn.reshape(ttnn.to_layout(idx, ttnn.ROW_MAJOR_LAYOUT), (1, rows))
                values = ttnn.embedding(idx, table, layout=ttnn.TILE_LAYOUT)
                values = ttnn.reshape(values, (rows, table.shape[-1]))
                term = ttnn.multiply(ttnn.typecast(values, ttnn.float32), ttnn.multiply(wy, wx))
                total = term if total is None else ttnn.add(total, term)
        return ttnn.reshape(ttnn.typecast(total, ttnn.bfloat16), (1, 1, rows, table.shape[-1]))


def _rotate(x, cos, sin):
    """Rotate the true halves in float32, including the 36-channel halves of an 8B head."""
    import ttnn

    x = ttnn.typecast(x, ttnn.float32)
    half = x.shape[-1] // 2
    swapped = ttnn.concat([ttnn.neg(x[..., half:]), x[..., :half]], -1)
    return ttnn.typecast(
        ttnn.add(ttnn.multiply(x, cos), ttnn.multiply(swapped, sin)), ttnn.bfloat16
    )


class VisionTower:
    """The patch projection, position table, numbered blocks and patch merger(s)."""

    def __init__(self, export, device, config, *, kernel=True):
        self.device, self.cfg = device, config
        self.weights = {}
        self.formats = {}
        for name, shape, kind in parameters(config):
            full = "model.visual." + name
            value = checked_value(export, full, shape)
            fmt = matrix_format(export, full) if kind == "matrix" else "bf16"
            self.formats[name] = fmt
            self.weights[name] = pack_parameter(device, value, shape, kind, fmt, kernel=kernel)

    def linear(self, x, name):
        import ttnn

        result = ops.linear(x, self.weights[name + ".weight"])
        return ttnn.add(ops.rows(result, x.shape[-2]), self.weights[name + ".bias"])

    def norm(self, x, name):
        import ttnn

        return ttnn.layer_norm(
            x,
            epsilon=1e-6,
            weight=self.weights[name + ".weight"],
            bias=self.weights[name + ".bias"],
            compute_kernel_config=ops.compute_config(),
        )

    def block(self, x, name, rotary):
        """Full attention over real patch rows, then the biased two-linear tanh GELU block."""
        import ttnn

        c, rows = self.cfg, x.shape[-2]
        qkv = self.linear(self.norm(x, name + ".norm1"), name + ".attn.qkv")
        qkv = ttnn.to_layout(qkv, ttnn.ROW_MAJOR_LAYOUT)
        heads = []
        for j in range(3):
            part = qkv[..., j * c.width : (j + 1) * c.width]
            part = ttnn.reshape(part, (1, rows, c.heads, c.d))
            part = ttnn.to_layout(ttnn.transpose(part, 1, 2), ttnn.TILE_LAYOUT)
            if j < 2:
                part = _rotate(part, *rotary)
            if c.d != aligned(c.d):
                # Specify the logical zeros explicitly before exposing them to attention.
                part = ttnn.pad(
                    ttnn.to_layout(part, ttnn.ROW_MAJOR_LAYOUT),
                    [(0, 0), (0, 0), (0, 0), (0, aligned(c.d) - c.d)],
                    0,
                )
                part = ttnn.to_layout(part, ttnn.TILE_LAYOUT)
            heads.append(part)
        attended = ttnn.transformer.scaled_dot_product_attention(
            *heads,
            is_causal=False,
            scale=c.d**-0.5,
            program_config=ops.sdpa_config(self.device),
            compute_kernel_config=ops.compute_config(),
        )
        attended = ttnn.to_layout(attended[..., :rows, : c.d], ttnn.ROW_MAJOR_LAYOUT)
        merged = ttnn.reshape(ttnn.transpose(attended, 1, 2), (1, 1, rows, c.width))
        merged = ttnn.to_layout(merged, ttnn.TILE_LAYOUT)
        x = ttnn.add(x, self.linear(merged, name + ".attn.proj"))
        hidden = self.linear(self.norm(x, name + ".norm2"), name + ".mlp.linear_fc1")
        return ttnn.add(x, self.linear(ops.gelu_tanh(hidden), name + ".mlp.linear_fc2"))

    def merge(self, x, name, after_group):
        import ttnn

        if not after_group:
            x = self.norm(x, name + ".norm")
        groups = (1, 1, x.shape[-2] // 4, 4 * self.cfg.width)
        x = ttnn.to_layout(
            ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), groups), ttnn.TILE_LAYOUT
        )
        if after_group:
            x = self.norm(x, name + ".norm")
        x = self.linear(x, name + ".linear_fc1")
        return self.linear(ttnn.gelu(x, variant=ttnn.GeluVariant.Accurate), name + ".linear_fc2")

    def __call__(self, image, observe=None):
        """Encode one image once. A PCC observer can read each named intermediate's real rows."""
        import ttnn

        _, h, w = image.grid
        grid = VisionGrid(self.device, h, w, self.cfg)
        pixels = _tile(self.device, image.pixels.reshape(1, 1, h * w, -1), ttnn.bfloat16)
        x = self.linear(pixels, "patch_embed.proj")
        if observe:
            observe("patch projection", x)
        x = ttnn.add(x, grid.learned_positions(self.weights["pos_embed.weight"]))
        if observe:
            observe("positioned patches", x)
        features = []
        for i in range(self.cfg.depth):
            x = self.block(x, f"blocks.{i}", grid.rotary)
            if observe:
                observe(f"vision block {i}", x)
            if i in self.cfg.taps:
                j = len(features)
                features.append(self.merge(x, f"deepstack_merger_list.{j}", True))
                if observe:
                    observe(f"tap {j}", features[-1])
        final = self.merge(x, "merger", False)
        if observe:
            observe("final merger", final)
        return final, features
