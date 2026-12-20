# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3-VL on one chip. Text uses Qwen3's decoder. One still image supplies a span of
embeddings, three DeepStack additions and three interleaved rotary position streams."""

import math

import torch

from .. import kernels
from ..device import info
from ..export import ExportError
from .qwen3 import Config, Qwen3
from .qwen3_vl_vision import (
    VisionConfig,
    VisionTower,
    aligned,
    matrix_format,
    parameters,
    storage_shape,
)


class TextConfig(Config):
    """Check the dense Qwen3 decoder and the default, full-width interleaved M-RoPE layout."""

    def __init__(self, tc):
        if any(
            tc.get(key) is not None and not isinstance(tc[key], dict)
            for key in ("rope_scaling", "rope_parameters")
        ):
            raise NotImplementedError("Qwen3-VL requires interleaved text RoPE parameters")
        super().__init__(tc)
        rope = {**(tc.get("rope_scaling") or {}), **(tc.get("rope_parameters") or {})}
        if (
            any(rope.get(k, "default") != "default" for k in ("type", "rope_type"))
            or tc.get("rope_type", "default") != "default"
            or set(rope)
            - {
                "type",
                "rope_type",
                "rope_theta",
                "mrope_section",
                "mrope_interleaved",
                "partial_rotary_factor",
            }
            or rope.get("mrope_interleaved") is not True
            or tc.get("partial_rotary_factor", 1) != 1
            or rope.get("partial_rotary_factor", 1) != 1
        ):
            raise NotImplementedError("Qwen3-VL requires default interleaved full-width RoPE")
        self.theta = rope.get("rope_theta", self.theta)
        self.sections = rope.get("mrope_section")
        half = self.head_dim // 2
        if (
            not isinstance(self.sections, (tuple, list))
            or len(self.sections) != 3
            or any(type(n) is not int or n < 0 for n in self.sections)
            or sum(self.sections) != half
            or any(n and 3 * (n - 1) + axis >= half for axis, n in enumerate(self.sections) if axis)
        ):
            raise NotImplementedError("unsupported mrope_section for the text head width")
        if tc.get("hidden_act", "silu") != "silu":
            raise NotImplementedError("Qwen3-VL requires a silu gated MLP")
        if any(
            tc.get(k)
            for k in (
                "attention_bias",
                "qkv_bias",
                "mlp_bias",
                "o_proj_bias",
                "lm_head_bias",
                "attention_dropout",
            )
        ):
            raise NotImplementedError("Qwen3-VL requires bias-free text attention and MLPs")
        if (
            tc.get("sliding_window")
            or tc.get("use_sliding_window")
            or any(k != "full_attention" for k in tc.get("layer_types") or ())
        ):
            raise NotImplementedError("sliding text attention is unsupported")
        self.max_positions = min(262144, tc["max_position_embeddings"])
        self.intermediate = tc["intermediate_size"]
        if (
            self.head_dim != 128
            or self.kv_heads <= 0
            or self.heads % self.kv_heads
            or self.heads <= 0
            or self.dim % 32
            or self.intermediate % 32
        ):
            raise NotImplementedError("unsupported Qwen3-VL text head or projection layout")
        if not math.isfinite(self.theta) or self.theta <= 0:
            raise ValueError("text rope_theta must be positive and finite")

    def shapes(self):
        """Stored dimensions of the seven matrices and four RMSNorm vectors of a text block."""
        d, m = self.dim, self.intermediate
        q, kv = self.head_dim * self.heads, self.head_dim * self.kv_heads
        return {
            "self_attn.q_proj": (q, d),
            "self_attn.k_proj": (kv, d),
            "self_attn.v_proj": (kv, d),
            "self_attn.o_proj": (d, q),
            "mlp.gate_proj": (m, d),
            "mlp.up_proj": (m, d),
            "mlp.down_proj": (d, m),
            "input_layernorm": (d,),
            "post_attention_layernorm": (d,),
            "self_attn.q_norm": (self.head_dim,),
            "self_attn.k_norm": (self.head_dim,),
        }


def _check_shape(export, name, shape):
    if name not in export.weight_map:
        raise ExportError(f"missing tensor {name}")
    part = export.part(name)
    if tuple(part.get_shape()) != shape or part.get_dtype() != "BF16":
        raise ExportError(
            f"{name}: expected bf16 {shape}, got {part.get_dtype()} {part.get_shape()}"
        )


def text_storage(export, c, layers, max_seq, head, banks):
    """Validate the selected text tensors and count their tile- and bank-padded DRAM layouts."""
    if export.head_format != "bf16":
        raise ExportError("Qwen3-VL requires a bf16 head")
    if any(
        name.endswith(".bias") and (name.startswith(export.prefix) or name.endswith("lm_head.bias"))
        for name in export.weight_map
    ):
        raise NotImplementedError("biases in the text decoder are unsupported")
    per_tile = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
    total = 8 * max_seq * c.head_dim  # both HfRope layouts, sin and cos
    for i in layers:
        qkv = []
        for proj, shape in c.shapes().items():
            name = export.name(i, proj)
            _check_shape(export, name, shape)
            if len(shape) == 1:
                total += 2 * shape[0]
                continue
            fmt = export.formats.get((i, proj))
            if fmt not in per_tile:
                raise ExportError(f"missing or unsupported format for {name}")
            if proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                qkv.append(fmt)
            else:
                total += aligned(shape[0], 32 * banks) * shape[1] // 1024 * per_tile[fmt]
        if len(set(qkv)) != 1:
            raise NotImplementedError("fused text Q, K and V must share one format")
        qkv_width = (c.heads + 2 * c.kv_heads) * c.head_dim
        total += aligned(qkv_width, 32 * banks) * c.dim // 1024 * per_tile[qkv[0]]
        total += 4 * c.kv_heads * c.head_dim * max_seq + 4 * (max_seq // 32)
    if head:
        shape = (c.vocab, c.dim)
        _check_shape(export, export.embed_name, shape)
        _check_shape(export, export.head_name, shape)
        _check_shape(export, export.prefix + "norm.weight", (c.dim,))
        total += 2 * c.vocab * c.dim + 2 * c.dim
        if kernels.enabled():
            block = aligned(math.ceil(c.vocab / 16))
            total += 2 * 16 * aligned(block, 32 * banks) * c.dim
            if export.head_name != export.embed_name or 16 * block != c.vocab:
                total += 2 * 16 * block * c.dim
        else:
            total += 2 * aligned(c.vocab) * c.dim
    return total


def vision_storage(c, banks, export=None):
    """Resident bytes of the visual shard including padded MLP, tiled biases and bank padding."""
    per_tile = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
    total = 0
    for name, shape, kind in parameters(c):
        dims = storage_shape(shape, kind)
        if kind == "matrix":
            fmt = matrix_format(export, "model.visual." + name) if export is not None else "bf16"
            total += aligned(dims[0], banks * 32) * dims[1] // 1024 * per_tile[fmt]
        elif kind == "tiled_vector":
            total += 2 * 32 * dims[-1]
        else:
            total += 2 * math.prod(dims)
    return total


def _require_dram(device, amount):
    import ttnn

    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    free = view.num_banks * view.total_bytes_free_per_bank
    if amount > free:
        raise MemoryError(
            f"Qwen3-VL needs {amount} bytes, {free} bytes of DRAM free on {info(device)}"
        )


def rotary_axes(head_dim, sections):
    """The source stream of each frequency in one half of an interleaved text head."""
    axes = torch.zeros(head_dim // 2, dtype=torch.int32)
    for axis in (1, 2):
        axes[axis : 3 * sections[axis] : 3] = axis
    return axes


def image_rope(model, streams):
    """Gather the three scalar text tables, select frequencies, and duplicate the selected half."""
    import ttnn

    indices = [model.ids(axis.tolist()) for axis in streams]
    half = model.cfg.head_dim // 2
    axes = rotary_axes(model.cfg.head_dim, model.cfg.sections)
    masks = [
        ttnn.from_torch(
            (axes == axis).bfloat16().reshape(1, 1, half),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=model.device,
        )
        for axis in (1, 2)
    ]
    result = []
    for table in (model.rope.cos_rows, model.rope.sin_rows):
        t, h, w = [
            ttnn.embedding(idx, table, layout=ttnn.TILE_LAYOUT)[..., :half] for idx in indices
        ]
        chosen = ttnn.where(masks[1], w, ttnn.where(masks[0], h, t))
        result.append(
            ttnn.reshape(ttnn.concat([chosen, chosen], -1), (1, 1, indices[0].shape[-1], 2 * half))
        )
    return result


def splice(x, features, start, *, add=False):
    """Replace or add just the image rows, preserving both text slices and their padding."""
    import ttnn

    end = start + features.shape[-2]
    middle = ttnn.add(x[:, :, start:end, :], features) if add else features
    parts = []
    if start:
        parts.append(x[:, :, :start, :])
    parts.append(middle)
    if end < x.shape[-2]:
        parts.append(x[:, :, end:, :])
    return ttnn.concat(parts, 2) if len(parts) > 1 else middle


class Qwen3VL(Qwen3):
    """The shared Qwen3 decoder, with a lazily loaded vision tower and request-local RoPE offset."""

    _dense_l1_decode = True

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        c = TextConfig(export.text_config)
        self.vision_cfg = VisionConfig(export.config["vision_config"], c.dim)
        if type(max_seq) is not int or not 0 < max_seq <= c.max_positions:
            raise ValueError(f"max_seq must be between 1 and {c.max_positions}, got {max_seq}")
        ids = tuple(range(c.layers) if layers is None else layers)
        self.banks = info(device).dram_banks if kernels.enabled() else 1
        resident = text_storage(export, c, ids, aligned(max_seq), head, self.banks)
        _require_dram(device, resident)
        self.tower, self.delta = None, 0
        self._load(export, device, aligned(max_seq), ids, head, trace, c)
        self.max_seq = max_seq

    def position(self, pos, device=True):
        if not self.delta:
            return super().position(pos, device)
        return super().position(pos, device, rope_pos=pos + self.delta)

    def _text_peak(self, length):
        """Bytes for concurrent prefill activations and the decoder's head row."""
        c = self.cfg
        width = max(4 * c.intermediate + 2 * c.dim, 4 * (c.heads + 2 * c.kv_heads) * c.head_dim)
        return 2 * aligned(length) * width + 2 * 32 * aligned(c.vocab)

    def image_inputs(self, tokens, image, observe=None):
        """Encode the image once, splice the token embeddings and gather shared RoPE rows."""
        import ttnn

        image.validate(self.export.config, tokens)
        if len(tokens) > self.max_seq:
            raise ValueError("expanded image prompt exceeds max_seq")
        c = self.vision_cfg
        needs_table = not hasattr(self, "embedding")
        resident = vision_storage(c, self.banks) if self.tower is None else 0
        if needs_table:
            resident += 2 * self.cfg.vocab * self.cfg.dim
        patches = aligned(image.grid[1] * image.grid[2])
        # Four fp32 interpolation neighbors or fp32 rotated heads, bf16 residuals and merger taps.
        vision_peak = patches * max(32 * c.width, 8 * aligned(c.hidden), 4 * 1536)
        feature_bytes = 4 * 2 * aligned(image.count) * c.output
        _require_dram(
            self.device, resident + feature_bytes + max(vision_peak, self._text_peak(len(tokens)))
        )
        if self.tower is None:
            self.tower = VisionTower(self.export, self.device, c)
        if needs_table:
            _check_shape(self.export, self.export.embed_name, (self.cfg.vocab, self.cfg.dim))
            self.embedding = ttnn.as_tensor(
                self.export.get(self.export.embed_name),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        final, taps = self.tower(image, observe)
        x = splice(self.embed(self.ids(tokens)), final, image.start)
        del final
        if observe:
            observe("text splice", x)
        positions, delta = image.positions(len(tokens))
        return x, taps, image_rope(self, positions), delta

    def prefill(self, tokens, *, image=None):
        """Start a new prompt. Save its decode offset after a successful image prefill."""
        self.release_trace()  # the prefill allocates: a live decode trace could overwrite it
        self.delta = 0
        if not tokens or len(tokens) > self.max_seq:
            raise ValueError("prompt must contain 1..max_seq tokens")
        if image is None:
            cfg = self.export.config
            if cfg.get("video_token_id") in tokens:
                raise NotImplementedError("video is unsupported")
            if any(
                cfg.get(k) in tokens
                for k in ("image_token_id", "vision_start_token_id", "vision_end_token_id")
            ):
                raise ValueError("vision placeholders require an image")
            _require_dram(self.device, self._text_peak(len(tokens)))
            return super().prefill(tokens)
        return self.finish_image_prefill(tokens, image, *self.image_inputs(tokens, image))

    def finish_image_prefill(self, tokens, image, x, taps, rotary, delta):
        """Run the text blocks on the prepared features and select the first generated token."""
        import ttnn

        for i in sorted(self.layers):
            x = self.layers[i].prefill(x, *rotary)
            if i < len(taps):
                x = splice(x, taps[i], image.start, add=True)
                taps[i] = None
        last = len(tokens) - 1
        out = self.greedy(x[:, :, last : last + 1, :], 1)[0]
        ttnn.deallocate(x)
        self.delta = delta
        return out
