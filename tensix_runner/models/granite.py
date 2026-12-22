# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Granite dense (3.0, 3.3 and 4.2) on one chip, using the shared Llama decoder.

The text decoders of Granite Docling v2 and Granite Vision 5.0 are the same model; their vision, projector and MTP
tensors are not loaded. Granite Vision adds image features inside some layers, which a text prompt has none of.

The embedding multiplier scales gathered rows. The attention multiplier sets the full score
scale for causal attention. The residual multiplier scales both branch outputs before their
adds. Numerical logits divide by logits_scaling, and greedy decoding uses the raw head output.
"""

import math

from .. import kernels, ops
from ..device import info as device_info
from .qwen3 import TILE, Config, Qwen3, _checked_rope, head_logits

TEXT_TYPES = ("granite", "granite_docling_text", "granite4_vision_text")
_TILE_BYTES = {"bfp4": 576, "bfp8": 1088, "bf16": 2048}


class GraniteConfig(Config):
    """The dense decoder's shapes, full-head RoPE and four inference scalars."""

    def __init__(self, tc):
        if (
            tc.get("model_type", "granite") not in TEXT_TYPES
            or any(a != "GraniteForCausalLM" for a in tc.get("architectures") or ())
            or any(tc.get(k) for k in ("num_local_experts", "num_experts", "num_experts_per_tok"))
            or any(kind != "full_attention" for kind in tc.get("layer_types") or ())
        ):
            raise NotImplementedError("Granite requires a dense decoder")
        super().__init__(tc, llama=True)
        if any(heads * self.head_dim % TILE for heads in (self.heads, self.kv_heads)):
            raise NotImplementedError("Granite requires tile-aligned QKV widths")
        self.intermediate = tc["intermediate_size"]
        for name in (
            "embedding_multiplier",
            "residual_multiplier",
            "attention_multiplier",
            "logits_scaling",
        ):
            value = tc.get(name, 1.0)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise NotImplementedError(f"Granite's {name} must be finite, got {value!r}")
            setattr(self, name, float(value))
        if self.logits_scaling <= 0:
            raise NotImplementedError("Granite's logits_scaling must be positive")

    def _rope_config(self, tc, llama):
        """Use default RoPE over the entire head."""
        rope = _checked_rope(tc, "Granite")
        kind = rope.get("rope_type", rope.get("type", "default"))
        fraction = rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0))
        if kind != "default" or fraction != 1.0:
            raise NotImplementedError("Granite requires full-head default RoPE (rope_type)")
        modern_theta = (tc.get("rope_parameters") or {}).get("rope_theta")
        return modern_theta or tc.get("rope_theta") or 10000.0, None


def _matrix_bytes(in_dim, out_dim, fmt):
    in_tiles = (in_dim + TILE - 1) // TILE
    out_tiles = (out_dim + TILE - 1) // TILE
    return in_tiles * out_tiles * _TILE_BYTES[fmt]


def _payload_bytes(c, export, layers, max_seq, head):
    """Weight and BF16 KV payload bytes for the layers and head being loaded."""
    q, k = c.heads * c.head_dim, c.kv_heads * c.head_dim
    weight = 0
    for i in layers:
        qkv = {export.formats[i, f"self_attn.{name}_proj"] for name in "qkv"}
        if len(qkv) != 1:
            raise NotImplementedError(f"Granite layer {i} has mixed QKV formats {sorted(qkv)}")
        weight += _matrix_bytes(c.dim, q + 2 * k, qkv.pop())
        weight += _matrix_bytes(c.dim, q, export.formats[i, "self_attn.o_proj"])
        for proj in ("gate", "up", "down"):
            weight += _matrix_bytes(c.dim, c.intermediate, export.formats[i, f"mlp.{proj}_proj"])
    weight += 2 * c.dim * (2 * len(layers) + int(head))
    if head:
        weight += 2 * c.dim * c.vocab + _matrix_bytes(c.dim, c.vocab, export.head_format)
    return weight, 4 * len(layers) * k * max_seq


class Granite(Qwen3):
    """Load Granite through the shared decoder after checking formats and available DRAM."""

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        if kernels.enabled():
            raise NotImplementedError("Granite requires stock TT-NN (disable --kernels)")
        c = GraniteConfig(export.text_config)
        assert max_seq % TILE == 0
        ids = range(c.layers) if layers is None else tuple(dict.fromkeys(layers))
        weight, kv = _payload_bytes(c, export, ids, max_seq, head)

        import ttnn

        info = device_info(device)
        dram = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        free = dram.num_banks * dram.total_bytes_free_per_bank
        if weight + kv > free:
            raise ValueError(
                f"Granite requires {weight + kv:,} bytes of DRAM ({weight:,} weights, "
                f"{kv:,} KV) but only {free:,} bytes are free on {info}"
            )
        self._load(export, device, max_seq, ids, head, trace, c)

    def embed(self, ids, rows=None):
        """Gather the tiled embedding rows and apply Granite's embedding multiplier."""
        return super().embed(ids, rows, multiplier=self.cfg.embedding_multiplier)

    def _head_logits(self, h, *, scaled=False):
        """The head output for normed rows, with numerical logit scaling when requested."""
        logits = head_logits(self, h)
        return ops.scale(logits, 1.0 / self.cfg.logits_scaling) if scaled else logits

    def _head_top1(self, h):
        """For odd vocabularies, reduce tiled logits over their logical width."""
        if self.cfg.vocab % TILE == 0:
            return super()._head_top1(h)

        import ttnn

        logits = self._head_logits(h)
        rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        top = ttnn.argmax(rm, dim=3)
        ttnn.deallocate(rm)
        return top
