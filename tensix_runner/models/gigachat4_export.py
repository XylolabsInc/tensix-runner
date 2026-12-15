# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Checkpoint layout and DRAM accounting for GigaChat4's hybrid decoder."""

import math
from dataclasses import dataclass

from ..export import ExportError

TILE = 32
TILE_BYTES = {"bfp4": 576, "bfp8": 1088, "bf16": 2048, "fp32": 4096}
GLU = ("gate_proj", "up_proj", "down_proj")
NORMS = (
    "input_layernorm",
    "post_self_attn_layernorm",
    "post_attention_layernorm",
    "post_feedforward_layernorm",
)


class Config:
    def __init__(self, tc):
        def integer(name, minimum=1):
            value = tc.get(name)
            if type(value) is not int or value < minimum:
                raise ExportError(f"gigachat4: {name} must be an integer >= {minimum}")
            return value

        self.dim, self.vocab = integer("hidden_size"), integer("vocab_size")
        self.pad_id = tc.get("pad_token_id") or 0
        self.layers, self.max_positions = (
            integer("num_hidden_layers"),
            integer("max_position_embeddings"),
        )
        self.dense, self.expert = integer("intermediate_size"), integer("moe_intermediate_size")
        self.experts, self.k = integer("n_routed_experts"), integer("num_experts_per_tok")
        self.dense_layers = integer("first_k_dense_replace", 0)
        self.shared = self.expert * integer("n_shared_experts")
        self.norm = tc.get("norm_topk_prob", True)
        self.scale = tc.get("routed_scaling_factor", 1.0)
        self.limit = tc.get("swiglu_limit") or 0.0
        self.eps = tc.get("rms_norm_eps", 1e-6)
        self.norm_scale = tc.get("layernorm_gating_weight", 2.0)
        self.softcap = tc.get("final_logit_softcapping")
        self.heads = integer("num_attention_heads")
        self.q_rank, self.kv_rank = integer("q_lora_rank"), integer("kv_lora_rank")
        self.rotary, self.content, self.value = (
            integer("qk_rope_head_dim"),
            integer("qk_nope_head_dim"),
            integer("v_head_dim"),
        )
        self.head_dim = self.content + self.rotary
        self.cache_dim = self.kv_rank + self.rotary
        self.gated_attention = tc.get("gated_attention", False)
        self.alpha_q = (
            math.sqrt(self.dim / self.q_rank) if tc.get("use_mla_scaling_factor") else 1.0
        )
        self.alpha_kv = (
            math.sqrt(self.dim / self.kv_rank) if tc.get("use_mla_scaling_factor") else 1.0
        )
        self.interleave = tc.get("rope_interleave", False)
        self.rope = tc.get("rope_scaling") or {}
        self.theta = tc.get("rope_theta", 10000.0)
        self.index_topk = integer("index_topk") if tc.get("index_topk") is not None else None
        self.index_heads = integer("index_n_heads") if self.index_topk else 0
        self.index_dim = integer("index_head_dim") if self.index_topk else 0
        self.index_eps = tc.get("indexer_norm_eps") or 1e-6
        self.k_heads, self.v_heads = (
            integer("linear_num_key_heads"),
            integer("linear_num_value_heads"),
        )
        self.k_dim, self.v_dim = integer("linear_key_head_dim"), integer("linear_value_head_dim")
        self.conv = integer("linear_conv_kernel_dim", 2)
        self.gdn_scale = tc.get("linear_sigmoid_gate_scale", 1.0)
        self.gdn_eps = tc.get("linear_attn_o_norm_eps") or self.eps
        self.kd, self.vd = self.k_heads * self.k_dim, self.v_heads * self.v_dim
        self.conv_dim = 2 * self.kd + self.vd
        self.moe = True  # The shared Qwen3.5 GDN path builds its padding mask on the device.

        def schedule(name):
            values = tc.get(name, [])
            if (
                not isinstance(values, list)
                or any(type(i) is not int or not 0 <= i < self.layers for i in values)
                or len(set(values)) != len(values)
            ):
                raise ExportError(f"gigachat4: invalid {name}")
            return frozenset(values)

        self.mla = schedule("full_attention_layers")
        dense_attn = schedule("dense_attention_layers")
        self.dsa = self.mla - dense_attn if self.index_topk else frozenset()
        required = {
            "norm_type": "GatedNorm",
            "layernorm_type": "pre_post",
            "hidden_act": "silu",
            "linear_attention_type": "GigaChat4GatedDeltaNet",
            "linear_gating_type": "gated_rmsnorm_sigmoid",
            "linear_use_short_conv": True,
            "n_group": 1,
            "topk_group": 1,
            "num_key_value_heads": self.heads,
            "num_krope_heads": 1,
            "attention_bias": False,
            "use_shared_expert_sigmoid": False,
            "tie_word_embeddings": False,
        }
        for key, expected in required.items():
            if tc.get(key, expected) != expected:
                raise ExportError(f"gigachat4: {key} must be {expected!r}")
        if (
            not dense_attn <= self.mla
            or self.k > self.experts
            or self.dense_layers > self.layers
            or self.value > self.head_dim
            or self.v_heads % self.k_heads
            or self.experts % TILE
            or any(
                n % TILE
                for n in (
                    self.dim,
                    self.dense,
                    self.expert,
                    self.k_dim,
                    self.v_dim,
                    self.q_rank,
                    self.kv_rank,
                    self.rotary,
                    self.content,
                    self.value,
                    self.index_dim,
                )
            )
            or self.dsa
            and (self.index_dim <= self.rotary or self.index_topk > 2048)
        ):
            raise ExportError("gigachat4: unsupported head, expert, tile or layer dimensions")
        if self.dsa and (tc.get("indexer_norm_type") or "LlamaRMSNorm") != "LlamaRMSNorm":
            raise ExportError("gigachat4: the DSA indexer requires LlamaRMSNorm")
        if self.rope.get("rope_type", self.rope.get("type", "default")) not in ("default", "yarn"):
            raise ExportError("gigachat4: expected default or YaRN RoPE")


def norm_shapes(name, width):
    return {
        f"{name}.weight": (width,),
        f"{name}.gate_up_projection.weight": (16, width),
        f"{name}.gate_down_projection.weight": (width, 16),
    }


def glu_shapes(prefix, dim, width):
    return dict(
        zip(
            (f"{prefix}.{p}" for p in GLU),
            ((width, dim), (width, dim), (dim, width)),
            strict=True,
        )
    )


def layer_shapes(c, i):
    """Manifest projections and the unquantized tensors read by a decoder layer."""
    aux = {key: shape for name in NORMS for key, shape in norm_shapes(name, c.dim).items()}
    if i in c.mla:
        matrices = {
            "self_attn.q_a_proj": (c.q_rank, c.dim),
            "self_attn.q_b_proj": (c.heads * c.head_dim, c.q_rank),
            "self_attn.kv_a_proj_with_mqa": (c.cache_dim, c.dim),
            "self_attn.kv_b_proj": (c.heads * (c.content + c.value), c.kv_rank),
            "self_attn.o_proj": (c.dim, c.heads * c.value),
        }
        if c.gated_attention:
            matrices["self_attn.gate_proj"] = (c.heads * c.value, c.dim)
        aux.update(norm_shapes("self_attn.q_a_layernorm", c.q_rank))
        aux.update(norm_shapes("self_attn.kv_a_layernorm", c.kv_rank))
        if i in c.dsa:
            aux.update(
                {
                    "self_attn.indexer.wq_b.weight": (c.index_heads * c.index_dim, c.q_rank),
                    "self_attn.indexer.wk.weight": (c.index_dim, c.dim),
                    "self_attn.indexer.weights_proj.weight": (c.index_heads, c.dim),
                    "self_attn.indexer.k_norm.weight": (c.index_dim,),
                }
            )
    else:
        matrices = {
            "self_attn.in_proj_qkvz": (c.conv_dim + c.vd, c.dim),
            "self_attn.out_proj": (c.dim, c.vd),
        }
        aux.update(
            {
                "self_attn.in_proj_ba.weight": (2 * c.v_heads, c.dim),
                "self_attn.conv1d.weight": (c.conv_dim, 1, c.conv),
                "self_attn.A_log": (c.v_heads,),
                "self_attn.dt_bias": (c.v_heads,),
                "self_attn.norm.weight": (c.v_dim,),
            }
        )
    if i < c.dense_layers:
        matrices.update(glu_shapes("mlp", c.dim, c.dense))
    else:
        matrices.update(glu_shapes("mlp.shared_experts", c.dim, c.shared))
        for e in range(c.experts):
            matrices.update(glu_shapes(f"mlp.experts.{e}", c.dim, c.expert))
        aux.update(
            {
                "mlp.gate.weight": (c.experts, c.dim),
                "mlp.gate.e_score_correction_bias": (c.experts,),
            }
        )
    return matrices, aux


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple
    fmt: str = "bf16"

    def validate(self, ex):
        record = (ex.records or {}).get(self.name)
        if record is not None:
            self.validate_record(record)
            part = ex._stored_part(self.name)
            cols, rows = self.shape
            shape = (rows * cols // (TILE * TILE), TILE_BYTES[self.fmt])
            if tuple(part.get_shape()) != shape or part.get_dtype() != "U8":
                raise ExportError(f"{self.name}: expected packed {shape} U8")
            return
        part = ex.part(self.name)
        dtype = ("BF16", "F32") if self.fmt == "fp32" else ("BF16",)
        if tuple(part.get_shape()) != self.shape or part.get_dtype() not in dtype:
            raise ExportError(
                f"{self.name}: expected {self.shape} {dtype}, got {part.get_shape()} {part.get_dtype()}"
            )

    def validate_record(self, record):
        if record["format"] != self.fmt or tuple(record["stored_shape"]) != self.shape:
            raise ExportError(f"{self.name}: packed record disagrees with the logical tensor spec")
        cols, rows = self.shape
        count = rows * cols // (TILE * TILE)
        if (
            record.get("packed_shape") != [rows, cols]
            or record.get("tiles") != [rows // TILE, cols // TILE]
            or record.get("bytes") != count * TILE_BYTES[self.fmt]
        ):
            raise ExportError(f"{self.name}: invalid physical tile record")


class Layout:
    def __init__(self, ex):
        self.cfg = c = Config(ex.text_config)
        if (
            ex.head_name != "lm_head.weight"
            or ex.manifest.get("online_block")
            or ex.manifest.get("online_signs") is not None
        ):
            raise ExportError("gigachat4: expected an untied lm_head without online rotation")
        self.head = (
            TensorSpec(ex.embed_name, (c.vocab, c.dim)),
            TensorSpec(ex.head_name, (c.vocab, c.dim), ex.head_format),
            *(TensorSpec(name, shape) for name, shape in norm_shapes("model.norm", c.dim).items()),
        )
        expected = set()
        self.layers = {}
        for i in range(c.layers):
            matrices, auxiliary = layer_shapes(c, i)
            prefix = f"model.layers.{i}."
            specs = {}
            for key, shape in matrices.items():
                if (i, key) not in ex.formats:
                    raise ExportError(f"{prefix}{key}: missing projection format")
                expected.add((i, key))
                specs[key + ".weight"] = TensorSpec(
                    prefix + key + ".weight", shape, ex.formats[i, key]
                )
            for key, shape in auxiliary.items():
                wide = key.endswith(("A_log", "dt_bias", "e_score_correction_bias"))
                specs[key] = TensorSpec(prefix + key, shape, "fp32" if wide else "bf16")
            self.layers[i] = specs
            if i >= c.dense_layers:
                for proj in GLU:
                    formats = {
                        specs[f"mlp.experts.{e}.{proj}.weight"].fmt for e in range(c.experts)
                    }
                    if len(formats) != 1:
                        raise ExportError(f"{prefix}mlp.experts: mixed formats for {proj}")
        if extra := ex.formats.keys() - expected:
            raise ExportError(f"gigachat4: unexpected manifest projection {min(extra)}")
        if ex.records:
            specs = {spec.name: spec for spec in self.selected(self.layers, head=True)}
            for name, record in ex.records.items():
                if name not in specs:
                    raise ExportError(f"{name}: no logical tensor spec for packed record")
                specs[name].validate_record(record)

    def selected(self, layers, head):
        for i in layers:
            yield from self.layers[i].values()
        if head:
            yield from self.head


def dram_budget(layout, layers, head, max_seq, banks, *, experts=None):
    """Conservative per-bank bytes for resident tiles and temporary activation buffers."""
    c = layout.cfg
    n = math.ceil(max_seq / TILE) * TILE
    resident = []

    def tiles(rows, cols, fmt="bf16", copies=1, batch=1):
        count = batch * math.ceil(rows / TILE) * math.ceil(cols / TILE)
        return math.ceil(count / banks) * TILE_BYTES[fmt] * copies

    for spec in layout.selected(layers, head):
        if spec.name == "model.embed_tokens.weight":
            resident.append(math.ceil(c.vocab / banks) * c.dim * 2)
        elif len(spec.shape) == 3:  # depthwise taps, one device row per tap
            resident.append(tiles(1, spec.shape[0], "fp32", copies=c.conv))
        elif len(spec.shape) == 1:
            resident.append(tiles(1, spec.shape[0], spec.fmt))
        elif ".mlp.experts." in spec.name:
            if ".mlp.experts.0." in spec.name:
                resident.append(tiles(*spec.shape, experts or spec.fmt, batch=c.experts))
        else:
            resident.append(tiles(*spec.shape, spec.fmt))
    for i in layers:
        if i in c.mla:
            index_width = c.index_dim if i in c.dsa and max_seq > c.index_topk else 0
            resident.append(tiles(n, c.cache_dim + index_width))
        else:
            resident.extend(
                (
                    tiles(c.k_dim, c.v_dim, "fp32", c.v_heads),
                    tiles(1, c.conv_dim, copies=c.conv - 1),
                )
            )
    rope = tiles(n, c.rotary, copies=4) + math.ceil(n // TILE * 4 / 64) * 64
    resident_bytes = sum(resident) + (rope if c.mla.intersection(layers) else 0)
    scratch = tiles(n, max(c.dim, c.conv_dim, c.dense), copies=8)
    if set(layers) & c.mla:
        keys = n if set(layers) & (c.mla - c.dsa) else min(n, math.ceil(c.index_topk / TILE) * TILE)
        scratch += tiles(keys, c.heads * 2 * c.head_dim, copies=4)
        scratch += tiles(n, c.heads * c.head_dim + c.index_heads * c.index_dim, copies=4)
    if any(i >= c.dense_layers for i in layers):
        scratch += tiles(TILE * c.experts, max(c.dim, 2 * c.expert), "fp32", copies=3)
    if head:
        scratch += tiles(1, c.vocab, "fp32", copies=5)
    return resident_bytes, resident_bytes + scratch, max(resident, default=0)
