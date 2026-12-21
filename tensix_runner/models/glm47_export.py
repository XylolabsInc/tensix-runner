# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The GLM-4.7-Flash decoder's physical tensors and their layouts in the bfp4 export.

The manifest groups the routed experts by projection. The index lists individual matrices.
A TensorSpec identifies one of those matrices in both its stored and device row orders.
"""

import math
from dataclasses import dataclass
from math import ceil, prod

import torch

from .. import kernels, weights
from ..export import ExportError

TILE = 32
BLOCK_ROWS = "device order (spark.qkv_weight, llama=True)"
Q_B = "self_attn.q_b_proj"
KV_A = "self_attn.kv_a_proj_with_mqa"
GLU = ("gate_proj", "up_proj", "down_proj")


class Config:
    """The one supported MLA geometry, dense layer and sigmoid router, from the text config."""

    def __init__(self, tc):
        required = {
            "num_hidden_layers": 47,
            "hidden_size": 2048,
            "vocab_size": 154880,
            "num_attention_heads": 20,
            "num_key_value_heads": 20,
            "q_lora_rank": 768,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1000000,
            "hidden_act": "silu",
            "intermediate_size": 10240,
            "moe_intermediate_size": 1536,
            "first_k_dense_replace": 1,
            "n_routed_experts": 64,
            "n_shared_experts": 1,
            "num_experts_per_tok": 4,
            "n_group": 1,
            "topk_group": 1,
            "topk_method": "noaux_tc",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.8,
        }
        defaults = {
            "attention_bias": False,
            "mlp_bias": False,
            "attention_dropout": 0.0,
            "sliding_window": None,
            "use_sliding_window": False,
            "rope_scaling": None,
            "partial_rotary_factor": 1.0,
            "rope_interleave": True,
            "tie_word_embeddings": False,
            "scoring_func": "sigmoid",
        }
        for key, expected in (required | defaults).items():
            if tc.get(key, defaults.get(key)) != expected:
                raise NotImplementedError(f"glm4_moe_lite: unsupported {key}={tc.get(key)!r}")
        rope = tc.get("rope_parameters") or {}
        for key, expected in (
            ("rope_type", "default"),
            ("rope_theta", 1e6),
            ("partial_rotary_factor", 1.0),
        ):
            if rope.get(key, expected) != expected:
                raise NotImplementedError(f"glm4_moe_lite: unsupported rope_parameters {rope}")
        self.layers, self.dim, self.vocab = (
            tc[k] for k in ("num_hidden_layers", "hidden_size", "vocab_size")
        )
        self.heads = tc["num_attention_heads"]
        self.q_rank, self.kv_rank = tc["q_lora_rank"], tc["kv_lora_rank"]
        self.content, self.rotary, self.value = (
            tc[k] for k in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
        )
        self.head_dim = self.content + self.rotary
        self.cache_dim = self.kv_rank + self.rotary
        self.theta, self.eps = tc["rope_theta"], tc["rms_norm_eps"]
        self.max_positions = tc.get("max_position_embeddings", 202752)
        self.dense, self.expert = tc["intermediate_size"], tc["moe_intermediate_size"]
        self.experts, self.k = tc["n_routed_experts"], tc["num_experts_per_tok"]
        self.groups = (tc["n_group"], tc["topk_group"])
        self.norm, self.scale = tc["norm_topk_prob"], tc["routed_scaling_factor"]
        types = tc.get("mlp_layer_types")
        if types is not None and types != ["dense"] + ["sparse"] * (self.layers - 1):
            raise NotImplementedError(f"glm4_moe_lite: unsupported mlp_layer_types={types!r}")


def rotary_rows(rows, head_width, rotary_width, inverse=False):
    """Permute the rotary suffix of each head between adjacent pairs and two contiguous halves."""
    ids = torch.arange(rows).reshape(-1, head_width)
    content, pairs = ids.split((head_width - rotary_width, rotary_width), dim=1)
    ordered = torch.cat((content, pairs[:, ::2], pairs[:, 1::2]), dim=1).flatten()
    return ordered.argsort() if inverse else ordered


@dataclass(frozen=True)
class TensorSpec:
    """One indexed tensor. A rotary map, when present, acts on output rows before transposition."""

    name: str
    shape: tuple
    fmt: str
    head_width: int = 0
    rotary_width: int = 0

    def order(self, w, inverse=False):
        if not self.head_width:
            return w
        return w[rotary_rows(w.shape[0], self.head_width, self.rotary_width, inverse)]

    def validate(self, export):
        """Check the shard header without reading or converting the stored values."""
        from safetensors import SafetensorError

        try:
            part = export.part(self.name)
            shape, dtype = tuple(part.get_shape()), part.get_dtype()
        except (KeyError, OSError, SafetensorError) as exc:
            raise ExportError(f"{self.name}: {exc}") from exc
        expected = "F32" if self.fmt == "fp32" else "BF16"
        if shape != self.shape or dtype != expected:
            raise ExportError(
                f"{self.name}: expected {self.shape} {expected}, found {shape} {dtype}"
            )

    @property
    def payload(self):
        """Bytes of weight values, before bank and tile padding."""
        if self.fmt == "bfp4":
            return prod(self.shape) // (TILE * TILE) * 576
        return prod(self.shape) * (4 if self.fmt == "fp32" else 2)

    def packed(self, stored, device=None):
        """Pack [in, out], optionally through DRAM, then restore the stored order to compare."""
        import ttnn

        packed = weights.pack(self.order(stored), self.fmt)
        check = packed
        if device is not None:
            check = ttnn.from_device(
                ttnn.to_device(packed, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            )
        if not torch.equal(self.order(weights.unpack(check).T, inverse=True), stored):
            raise ExportError(f"{self.name}: the {self.fmt} pack moved a stored value")
        return packed

    def matrix(self, export, device, *, mesh_axis="col"):
        """Upload the checked pack, with fast_linear / dense_reader bank layout when enabled."""
        import ttnn

        raw = export.get(self.name)
        w = self.packed(raw)
        if kernels.enabled():
            if kernels.fast_linear_mod() is not None and self.shape[1] % TILE == 0:
                return kernels.Weight(device, self.order(raw), self.fmt, mesh_axis=mesh_axis)
            return kernels.Weight.from_packed(device, w)
        return ttnn.to_device(w, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


class Layout:
    """Resolve only the requested decoder layers. Prediction tensors share the embedding shard."""

    def __init__(self, export):
        self.export, self.cfg = export, Config(export.text_config)
        man = export.manifest
        if man.get("online_block", 0) or man.get("online_signs") is not None:
            raise NotImplementedError("glm4_moe_lite: online rotations")
        if export.head_format != "bf16" or man.get("lm_head_tensor") not in (
            None,
            "lm_head.weight",
        ):
            raise ExportError("lm_head: expected the untied BF16 lm_head.weight")
        self.index = {}
        for name in export.weight_map:
            fields = name.split(".", 3)
            if len(fields) == 4 and fields[:2] == ["model", "layers"]:
                self.index.setdefault(fields[2], set()).add(name)
        self._layers = {}

    def head(self):
        c = self.cfg
        return (
            TensorSpec("model.embed_tokens.weight", (c.vocab, c.dim), "bf16"),
            TensorSpec("model.norm.weight", (c.dim,), "bf16"),
            TensorSpec("lm_head.weight", (c.vocab, c.dim), "bf16"),
        )

    def layer(self, i):
        """Physical names in numeric expert order, with formats obtained from the layer manifest."""
        if not 0 <= i < self.cfg.layers:
            raise NotImplementedError(
                f"model.layers.{i}: only decoder layers 0..{self.cfg.layers - 1} are supported"
            )
        if i in self._layers:
            return self._layers[i]
        c, ex = self.cfg, self.export
        prefix = f"model.layers.{i}."
        records = ex.manifest["layers"].get(str(i), {})
        specs, used = {}, set()

        def add(key, shape, fmt="bf16"):
            specs[key] = TensorSpec(prefix + key, shape, fmt)

        def matrix(key, shape, record=None):
            record = record or key
            if record not in records:
                raise ExportError(f"{prefix}{record}: missing manifest record")
            meta = records[record]
            meta = meta if isinstance(meta, dict) else {"format": meta}
            fmt = meta.get("format")
            if fmt != "bfp4":
                raise ExportError(f"{prefix}{record}: expected bfp4, found {fmt!r}")
            width = {Q_B: c.head_dim, KV_A: c.cache_dim}.get(key, 0)
            block_rows = meta.get("block_rows")
            if block_rows != (BLOCK_ROWS if width else None):
                raise NotImplementedError(
                    f"{prefix}{record}: unsupported block_rows={block_rows!r}"
                )
            used.add(record)
            name = key + ".weight"
            specs[name] = TensorSpec(prefix + name, shape, fmt, width, c.rotary if width else 0)

        def glu(key, width, collective=False):
            for proj in GLU:
                record = None
                if collective:
                    record = "mlp.experts." + (
                        "down_proj" if proj == "down_proj" else "gate_up_proj"
                    )
                shape = (c.dim, width) if proj == "down_proj" else (width, c.dim)
                matrix(key + "." + proj, shape, record)

        add("input_layernorm.weight", (c.dim,))
        add("post_attention_layernorm.weight", (c.dim,))
        matrix("self_attn.q_a_proj", (c.q_rank, c.dim))
        add("self_attn.q_a_layernorm.weight", (c.q_rank,))
        matrix(Q_B, (c.heads * c.head_dim, c.q_rank))
        matrix(KV_A, (c.cache_dim, c.dim))
        add("self_attn.kv_a_layernorm.weight", (c.kv_rank,))
        matrix("self_attn.kv_b_proj", (c.heads * (c.content + c.value), c.kv_rank))
        matrix("self_attn.o_proj", (c.dim, c.heads * c.value))
        if i == 0:
            glu("mlp", c.dense)
        else:
            add("mlp.gate.weight", (c.experts, c.dim))
            add("mlp.gate.e_score_correction_bias", (c.experts,), "fp32")
            glu("mlp.shared_experts", c.expert)
            for e in range(c.experts):
                glu(f"mlp.experts.{e}", c.expert, collective=True)
        if unknown := records.keys() - used:
            raise ExportError(f"{prefix}{min(unknown)}: unexpected manifest record")
        expected = {s.name for s in specs.values()}
        actual = self.index.get(str(i), set())
        if missing := expected - actual:
            raise ExportError(f"{min(missing)}: missing indexed tensor")
        if extra := actual - expected:
            name = min(extra)
            if name.endswith(".bias"):
                raise NotImplementedError(f"{name}: projection biases are unsupported")
            raise ExportError(f"{name}: unexpected or duplicate physical tensor")
        self._layers[i] = specs
        return specs

    def selected(self, layers, head):
        """The requested decoder and head tensors, for validation and allocation planning."""
        for i in layers:
            yield from self.layer(i).values()
        if head:
            yield from self.head()

    def check(self, layers, host, device=None):
        """Check headers and each physical matrix against the stored BF16, including the head."""
        from ..bfp import MANTISSA_BITS, bfp

        count = 0
        for spec in self.selected(layers, head=True):
            spec.validate(self.export)
            if len(spec.shape) != 2 or spec.name == self.export.embed_name:
                continue
            w = self.export.get(spec.name)
            if host:
                if spec.fmt != "bf16":
                    grid = bfp(spec.order(w).T, MANTISSA_BITS[spec.fmt])
                    if not torch.equal(spec.order(grid.T, inverse=True), w):
                        raise ExportError(f"{spec.name}: the {spec.fmt} pack moved a stored value")
            else:
                spec.packed(w, device)
            count += 1
        return count


def dram_budget(layout, layers, head, max_seq, banks, use_kernels):
    """Return reserved bytes and the largest single allocation, per DRAM bank.

    Round interleaved allocations to pages per bank and sharded matrix widths to bank stripes.
    Scratch covers a full prompt's expanded attention tensors or its widest SwiGLU, plus the
    resident residuals. Only one layer's expansion and one prompt tile of routed experts coexist.
    """
    c = layout.cfg
    max_seq = ceil(max_seq / TILE) * TILE
    allocations = []

    def pages(count, size):
        allocations.append(ceil(count / banks) * size)

    def tiles(rows, cols, size=2048):
        pages(ceil(rows / TILE) * ceil(cols / TILE), size)

    for i in layers:
        for key, s in layout.layer(i).items():
            if use_kernels and key.startswith("mlp.experts."):
                continue
            if s.fmt == "fp32":
                tiles(1, c.experts, 4096)
            elif len(s.shape) == 1:
                pages(s.shape[0] // TILE, TILE * 2)
            else:
                out, inputs = s.shape
                size = 576 if s.fmt == "bfp4" else 2048
                if use_kernels:
                    allocations.append(inputs // TILE * ceil(out / (TILE * banks)) * size)
                else:
                    tiles(inputs, out, size)
        if i and use_kernels:
            # Gate/up pairs rotate by expert. Down shards pad to the widest bank.
            it, ht = c.expert // TILE, c.dim // TILE
            pairs, rem = divmod(it, banks)
            max_pairs = pairs * c.experts + (c.experts // banks) * rem + min(c.experts % banks, rem)
            allocations.extend((2 * max_pairs * ht * 576, c.experts * it * ceil(ht / banks) * 576))
            pages(c.experts, 64)
        tiles(max_seq, c.cache_dim)
        # Absorbed MLA decode projections W_UK [1, H, content, kv_rank] and W_UV [1, H, kv_rank, value]
        tiles(c.heads * c.content, c.kv_rank)
        tiles(c.heads * c.kv_rank, c.value)
    blocks = ceil(max_seq / TILE)
    pages(1, ceil(blocks * 4 / 64) * 64)  # shared identity page table
    if head:
        pages(c.vocab, c.dim * 2)
        pages(c.dim // TILE, 64)
        if use_kernels:
            chunk = ceil(c.vocab / (16 * TILE)) * TILE
            allocations.extend([c.dim // TILE * ceil(chunk / (TILE * banks)) * 2048] * 16)
            pages(16 * chunk, c.dim * 2)
        else:
            tiles(c.dim, c.vocab)
    for _ in range(2):
        tiles(max_seq, c.rotary)
        pages(max_seq, c.rotary * 2)
    resident, largest = sum(allocations), max(allocations)
    # Compare phases separately: the largest contiguous allocation can belong to a phase
    # that uses fewer total bytes. Round scratch to whole FP32 tiles per bank.
    phases = [[max_seq * c.rotary * 4] * 6]
    if layers:
        expanded = c.heads * (c.content + c.value)
        padded_heads = ceil(c.heads / TILE) * TILE
        attention = [c.dim] * 3 + [c.cache_dim] * 2 + [c.heads * c.head_dim] * 4
        attention += [expanded] * 2 + [padded_heads * (c.content + c.value)]
        phases.append([max_seq * 2 * w for w in attention])
        if 0 in layers:
            phases.append([max_seq * 2 * w for w in [c.dim] * 4 + [c.dense] * 4])
        if any(layers):
            sparse = [max_seq * 2 * w for w in [c.dim] * 5 + [c.expert] * 4]
            if use_kernels:
                sparse.append(TILE * c.experts * c.expert * 2)
            else:
                # The FP32 fallback widens router inputs and reduces one tile of rows at a time.
                sparse.extend([TILE * c.experts * c.dim * 4] * 2)
            phases.append(sparse)
    if head:
        # The greedy head takes one logical row. Both its logits and a layout conversion
        # can occupy a tile of rows. This also bounds the smaller kernel top-k buffers.
        phases.append([TILE * c.vocab * 2] * 2 + [TILE * c.dim * 2] * 2)
    peak = 0
    for phase in phases:
        per_bank = [ceil(n / (4096 * banks)) * 4096 for n in phase]
        peak = max(peak, sum(per_bank))
        largest = max(largest, *per_bank)
    return resident + peak, largest


def require_capacity(device, layout, layers, head, max_seq):
    """Refuse before uploading weights when DRAM or its largest free block cannot hold the load."""
    import ttnn

    from ..device import chips, info

    banks = info(device).dram_banks
    n_chips = max(1, chips(device))
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    need, block = dram_budget(layout, layers, head, max_seq, banks, kernels.enabled())
    if n_chips > 1:
        need = int(math.ceil(need / n_chips * 1.25))  # noqa: RUF046
        block = int(math.ceil(block / n_chips * 1.25))  # noqa: RUF046
    free = view.total_bytes_free_per_bank
    largest = view.largest_contiguous_bytes_free_per_bank
    if need > free or block > largest:
        raise ValueError(
            f"GLM decoder needs {need * banks} bytes, {free * banks} available across {banks} "
            f"DRAM banks. The largest allocation needs {block} bytes per bank, "
            f"{largest} contiguous bytes available"
        )
