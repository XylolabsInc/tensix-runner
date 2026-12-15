# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Ministral 3 14B text on the shared Llama decoder, using host-built YaRN tables.

Both text-bfp4 and text-bfp8 exports use bias-free attention and an untied BF16 head.
The position-dependent multiplier applies to Q after rotation. The 5120-wide decoder
requires Blackhole, with enough free DRAM for the selected weights and cache length.
"""

import math

import torch

from .. import kernels
from ..export import ExportError
from .qwen3 import TILE, Config, Qwen3, Qwen3Layer, _check_llama_decoder


class Ministral3Config(Config):
    """The bias-free decoder's explicit head width and full-head YaRN parameters."""

    def __init__(self, tc):
        super().__init__(tc, llama=True)
        self.head_dim = tc["head_dim"]
        self.max_positions = tc["max_position_embeddings"]
        q_width, kv_width = self.heads * self.head_dim, self.kv_heads * self.head_dim
        intermediate = tc["intermediate_size"]
        self.projection_shapes = {
            "self_attn.q_proj": (q_width, self.dim),
            "self_attn.k_proj": (kv_width, self.dim),
            "self_attn.v_proj": (kv_width, self.dim),
            "self_attn.o_proj": (self.dim, q_width),
            "mlp.gate_proj": (intermediate, self.dim),
            "mlp.up_proj": (intermediate, self.dim),
            "mlp.down_proj": (self.dim, intermediate),
        }

    def _rope_config(self, tc, llama):
        _check_llama_decoder(tc)
        for key in ("layer_types", "attention_schedule"):
            if tc.get(key) is not None:
                raise NotImplementedError(f"ministral3 does not support {key}")
        rope = tc.get("rope_parameters") or {}
        if rope.get("rope_type") != "yarn" or rope.get("type", "yarn") != "yarn":
            raise NotImplementedError(
                "ministral3 requires rope_type 'yarn' and a matching type alias"
            )
        if rope.get("partial_rotary_factor", 1.0) != 1.0:
            raise NotImplementedError("ministral3 does not support partial_rotary_factor")
        if rope.get("truncate", True) is not True:
            raise NotImplementedError("ministral3 requires the default YaRN truncation")
        if rope.get("attention_factor") is not None:
            raise NotImplementedError("ministral3 does not support a custom attention_factor")
        self.yarn = rope
        return rope["rope_theta"], None

    def inv_freq(self):
        """Blend the default and stretched FP32 frequencies over YaRN's correction interval."""
        unscaled = super().inv_freq()
        rope, d = self.yarn, self.head_dim
        original = rope["original_max_position_embeddings"]
        log_theta = math.log(self.theta)

        def boundary(rotations):
            return d * math.log(original / (math.tau * rotations)) / (2 * log_theta)

        lo = max(0, math.floor(boundary(rope.get("beta_fast") or 32.0)))
        hi = min(d - 1, math.ceil(boundary(rope.get("beta_slow") or 1.0)))
        if hi == lo:
            hi += 0.001
        j = torch.arange(d // 2, dtype=torch.float32)
        keep = 1.0 - ((j - lo) / (hi - lo)).clamp(0.0, 1.0)
        return (1.0 - keep) * (unscaled / rope["factor"]) + keep * unscaled

    def rope_amplitude(self):
        """The scale applied to both rotary tables before conversion to BF16."""
        rope = self.yarn
        factor = rope["factor"]
        if factor <= 1.0:
            return 1.0
        log_factor = math.log(factor)
        scale, all_dim = rope.get("mscale"), rope.get("mscale_all_dim")
        if scale and all_dim:
            return (1.0 + 0.1 * scale * log_factor) / (1.0 + 0.1 * all_dim * log_factor)
        return 1.0 + 0.1 * log_factor


def _ministral3_payload(ex, c, ids, head, max_seq):
    """Check the indexed text tensors and count their packed weights, KV and position tables."""
    if kernels.enabled():
        raise NotImplementedError("ministral3 does not support --kernels")
    if (
        ex.tied
        or ex.text_config.get("tie_word_embeddings") is True
        or ex.manifest.get("lm_head_tensor") == ex.embed_name
    ):
        raise NotImplementedError("ministral3 requires an untied head")
    if ex.prefix != "model.":
        raise ExportError("ministral3 requires standalone text weights under model.")
    if any(
        name.startswith(f"{ex.prefix}layers.") and name.endswith("_proj.bias")
        for name in ex.weight_map
    ):
        raise NotImplementedError("ministral3 does not support projection biases")

    def require(name):
        if name not in ex.weight_map:
            raise ExportError(f"{ex.root}: missing indexed tensor {name}")

    kv_width = c.kv_heads * c.head_dim
    tile_bytes = {"bfp4": 576, "bfp8": 1088, "bf16": 2048}
    payload = 2 * 3 * max_seq * c.head_dim * 2  # tiled and row-major cos, sin and scale in BF16
    for i in ids:
        qkv_fmts = set()
        for proj, (out_width, in_width) in c.projection_shapes.items():
            fmt = ex.formats.get((i, proj))
            if fmt is None:
                raise ExportError(f"{ex.root}: layer {i} {proj} has no format in quant4.json")
            require(ex.name(i, proj))
            payload += out_width * in_width // (TILE * TILE) * tile_bytes[fmt]
            if proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                qkv_fmts.add(fmt)
        if len(qkv_fmts) != 1:
            raise ExportError(f"{ex.root}: layer {i} q, k and v must have the same format")
        for norm in ("input_layernorm", "post_attention_layernorm"):
            require(f"{ex.prefix}layers.{i}.{norm}.weight")
        payload += 2 * c.dim * 2 + 2 * max_seq * kv_width * 2  # BF16 norms and K/V
    if head:
        if ex.head_format != "bf16":
            raise ExportError(f"{ex.root}: ministral3 requires a BF16 head")
        for name in (ex.embed_name, ex.head_name, f"{ex.prefix}norm.weight"):
            require(name)
        payload += (2 * c.vocab * c.dim + c.dim) * 2  # BF16 embedding, head and final norm
    return payload


def _check_ministral3_load(ex, device, c, ids, head, max_seq):
    """Check the cache length, device support and free DRAM before packing an export."""
    if not isinstance(max_seq, int) or not 0 < max_seq <= c.max_positions or max_seq % TILE:
        raise ValueError(
            f"ministral3 max_seq={max_seq!r}: expected a positive multiple of {TILE} "
            f"up to {c.max_positions}"
        )
    payload = _ministral3_payload(ex, c, ids, head, max_seq)

    import ttnn

    if c.dim >= 5120 and device.arch() != ttnn.device.Arch.BLACKHOLE:
        raise NotImplementedError(f"ministral3 hidden size {c.dim} requires Blackhole")
    view = ttnn.device.get_memory_view(device, ttnn.BufferType.DRAM)
    free = view.num_banks * view.total_bytes_free_per_bank
    if payload > free:
        raise MemoryError(
            f"{ex.root.name} max_seq={max_seq}: needs {payload:,} bytes of device DRAM "
            f"for resident tensors, with {free:,} bytes free"
        )


class Ministral3Layer(Qwen3Layer):
    """Check projection shapes with the export's distinct residual and attention widths."""

    def _projection_weight(self, prefix, proj):
        w = super()._projection_weight(prefix, proj)
        shape = self.model.cfg.projection_shapes[proj]
        if w.shape != shape:
            raise ExportError(f"{prefix}{proj}.weight: shape {tuple(w.shape)}, expected {shape}")
        return w


class Ministral3(Qwen3):
    """The standalone Ministral 3 text model on one chip."""

    _layer_type = Ministral3Layer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        c = Ministral3Config(export.text_config)
        ids = range(c.layers) if layers is None else tuple(layers)
        _check_ministral3_load(export, device, c, ids, head, max_seq)
        try:
            self._load(export, device, max_seq, ids, head, trace, c, inv=c.inv_freq())
        except (MemoryError, RuntimeError) as exc:
            if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
                raise MemoryError(f"{export.root.name} max_seq={max_seq}: {exc}") from exc
            raise

    def _load_rope(self, inv):
        """Upload the shared rotary tables and the BF16 per-position query multiplier."""
        import ttnn

        rotary = super()._load_rope(inv, amplitude=self.cfg.rope_amplitude())
        rope = self.cfg.yarn
        positions = torch.arange(self.max_seq, dtype=torch.float32)
        block = (positions / rope["original_max_position_embeddings"]).floor()
        scale = 1.0 + rope["llama_4_scaling_beta"] * (1.0 + block).log()
        rows = scale.to(torch.bfloat16)[:, None].expand(-1, self.cfg.head_dim).contiguous()
        kw = {
            "dtype": ttnn.bfloat16,
            "device": self.device,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        }
        self._query_scale_tile = ttnn.as_tensor(rows[None, None], layout=ttnn.TILE_LAYOUT, **kw)
        self._query_scale_rows = ttnn.as_tensor(rows, layout=ttnn.ROW_MAJOR_LAYOUT, **kw)
        return rotary

    def _prefill_position(self, n):
        """Slice the rotary rows and query scale for the prompt."""
        import ttnn

        cos, sin = super()._prefill_position(n)
        scale = ttnn.slice(self._query_scale_tile, [0, 0, 0, 0], [1, 1, n, self.cfg.head_dim])
        return cos, sin, scale

    def _decode_position(self, idx, shard_mc):
        """Gather the rotary rows and interleaved L1 query scale for the decode step."""
        import ttnn

        cos, sin = super()._decode_position(idx, shard_mc)
        scale = ttnn.embedding(
            idx,
            self._query_scale_rows,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        scale = ttnn.transpose(ttnn.unsqueeze_to_4D(scale), 1, 2)
        return cos, sin, scale
