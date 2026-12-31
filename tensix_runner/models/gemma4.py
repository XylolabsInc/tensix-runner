# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Gemma 4's text models on one chip, including the dense 31B and the routed 26B-A4B.

The 31B has a 21504-wide dense MLP. The 26B-A4B adds its 2112-wide dense branch to the
normalized sum of eight routed, 704-wide experts. Both sizes use the raw K projection for V
on full-attention layers. Base exports take `run --raw` (stop ID 1). IT exports use the chat
template and its generation stop IDs 1, 106 and 50.

The calculated resident text weights in GiB exclude KV, padding and workspace.

    export / folder              attention   dense   experts   BF16 head       GiB
    31B / bfp4                   BFP8        BFP4              embedding      24.65
    31B-it / bfp4-mlp            BFP8        BFP4              lm_head        24.65
    31B / bfp8                   BFP8        BFP8              embedding      34.34 (31.61 compact)
    26B-A4B base and IT / bfp4   BFP4        BFP4    BFP4      embedding      15.61
    26B-A4B base and IT / bfp8   BFP8        BFP8    BFP8      embedding      27.01

Selected layers fit on a 12 GB Wormhole chip. On Blackhole, budget 28 GB (p100a) or 32 GB
(p150a/b) per chip. The compact 31B BFP8 head and the 26B BFP8 on p100a need a short context
and enough free workspace. The loader checks the actual DRAM banks before allocating.

Layers alternate sliding-window attention (head_dim, RoPE over the whole head) and full attention
(global_head_dim, proportional RoPE: only the first frequencies are nonzero, so rotate_half over
the whole head with cos 1 and sin 0 elsewhere is exact). q, k and v each get an RMSNorm per head
(v's without a weight) and the attention scale is 1. The last num_kv_shared_layers layers have
no k or v projection: each attends over the KV cache of the last earlier layer of its type, which
the KV-sharing layer reads after that layer has written the step's row. gemma-4-12B
(attention_k_eq_v) has no v projection on its full-attention layers: their values are the key
projection's output before k_norm and RoPE, and they have num_global_key_value_heads KV heads.

Each layer: input norm, attention, post-attention norm, residual add; pre-feedforward norm, a GELU
(tanh) gated MLP, post-feedforward norm, residual add; then, with per-layer inputs (not in
gemma-4-12B), gelu(per_layer_input_gate(x)) times the layer's per-layer input,
per_layer_projection, a norm, residual add; the sum scaled by layer_scalar.

A layer's per-layer input: its slice of embed_tokens_per_layer at the token (times
sqrt(hidden_size_per_layer_input)) plus the RMSNorm of its slice of per_layer_model_projection
applied to the scaled embedding (times 1 / sqrt(hidden_size)), the sum times 1 / sqrt(2). Each
layer's slices are device tensors of their own, looked up and multiplied on the device.

The embedding is scaled by sqrt(hidden_size). The head's logit softcap (tanh(x / cap) * cap)
keeps the logits' order, so the greedy argmax runs without it."""

import math
import os

import torch

from .. import kernels, ops
from ..device import planned_decode, prepare_decode, worker_grid
from ..export import ExportError
from ..kv import PagedKV
from ..rope import HfRope, inv_freq
from .gemma4_memory import choose_layout, table_logits, tied_top1
from .gemma4_moe import (
    BRANCH_NORMS,
    DOWN,
    GU,
    GroupedWorkspace,
    RoutedExperts,
    check_experts,
    check_moe_layer,
    check_shape,
    check_vectors,
    validate_grouped_options,
)
from .qwen3 import TILE, Qwen3, head_for

SLIDING, FULL = "sliding_attention", "full_attention"


def _tp4_dense_fuse_enabled():
    """The four-chip decode path of the 31B model with fused post/pre RMSNorm; 0 turns it off."""
    return os.environ.get("TENSIX_GEMMA4_TP4_DENSE_FUSE", "1") != "0"


class Config:
    def __init__(self, tc):
        self.dim = tc["hidden_size"]
        self.layers = tc["num_hidden_layers"]
        self.types = tc["layer_types"]
        self.heads = tc["num_attention_heads"]
        self.kv_heads = tc["num_key_value_heads"]
        self.k_eq_v = tc.get("attention_k_eq_v", False)
        global_kv_heads = tc.get("num_global_key_value_heads") if self.k_eq_v else None
        self.global_kv_heads = self.kv_heads if global_kv_heads is None else global_kv_heads
        self.head_dim = tc["head_dim"]
        self.global_head_dim = tc.get("global_head_dim") or self.head_dim
        self.eps = tc["rms_norm_eps"]
        self.vocab = tc["vocab_size"]
        self.window = tc["sliding_window"]
        self.first_shared = self.layers - (tc.get("num_kv_shared_layers") or 0)
        self.ple_dim = tc.get("hidden_size_per_layer_input") or 0
        self.softcap = tc.get("final_logit_softcapping")
        self.pad_token_id = int(tc.get("pad_token_id", 0))
        self.rope = tc["rope_parameters"]
        self.moe = tc.get("enable_moe_block", False)
        self.intermediate = tc.get("intermediate_size")
        for key, ok in (
            ("attention_bias", False),
            ("mlp_bias", False),
            ("hidden_activation", "gelu_pytorch_tanh"),
        ):
            if tc.get(key, ok) != ok:
                raise NotImplementedError(f"Gemma 4 with {key} = {tc[key]!r}")
        bidirectional = tc.get("use_bidirectional_attention")
        if bidirectional and bidirectional != "vision":
            raise NotImplementedError("Gemma 4 with bidirectional attention")
        self.bidirectional = bidirectional
        if len(self.types) != self.layers:
            raise ExportError("layer_types must name each Gemma 4 decoder layer")
        for kind in set(self.types):
            if kind not in (FULL, SLIDING):
                raise NotImplementedError(f"Gemma 4 attention kind {kind!r}")
            if kind not in self.rope:
                raise ExportError(f"missing RoPE parameters for {kind}")
            how = self.rope[kind].get("rope_type", "default")
            if how not in ("default", "proportional"):
                raise NotImplementedError(f"RoPE type {how!r}")
        if self.moe:
            if self.ple_dim or self.first_shared != self.layers or tc.get("use_double_wide_mlp"):
                raise NotImplementedError(
                    "enable_moe_block with per-layer inputs, shared KV or double-wide MLP"
                )
            self.experts, self.top_k = tc.get("num_experts"), tc.get("top_k_experts")
            self.expert_dim = tc.get("moe_intermediate_size")
            if not all(
                isinstance(d, int) and d > 0 and d % TILE == 0
                for d in (self.dim, self.expert_dim, self.intermediate)
            ):
                raise NotImplementedError(
                    "MoE hidden and intermediate widths must be positive multiples of 32"
                )
            if not (
                isinstance(self.experts, int)
                and isinstance(self.top_k, int)
                and 1 <= self.top_k <= self.experts <= 65536
            ):
                raise NotImplementedError("MoE requires 1 <= top_k_experts <= num_experts <= 65536")
            for key, value in (
                ("router_bias", False),
                ("expert_bias", False),
                ("router_kind", "softmax"),
                ("router_norm", True),
                ("router_groups", None),
                ("router_shared", None),
                ("router_slot", None),
                ("router_scale", 1.0),
                ("scoring_func", "softmax"),
                ("norm_topk_prob", True),
                ("routed_scaling_factor", 1.0),
                ("n_group", 1),
                ("topk_group", 1),
                ("num_shared_experts", 0),
            ):
                if tc.get(key, value) != value:
                    raise NotImplementedError(f"Gemma 4 MoE with {key} = {tc[key]!r}")

    def head_dim_of(self, kind):
        return self.global_head_dim if kind == FULL else self.head_dim

    def kv_heads_of(self, kind):
        return self.global_kv_heads if kind == FULL else self.kv_heads

    def source(self, i):
        """The layer whose KV cache layer i attends over: i itself, or for a KV-sharing layer the
        last layer of its type before the first KV-sharing one (as transformers picks it)."""
        if i < self.first_shared:
            return i
        kind = self.types[i]
        return max(j for j in range(self.first_shared) if self.types[j] == kind)

    def inv_freq(self, kind):
        """The inverse frequencies [head_dim / 2] of a layer type's RoPE, as transformers computes
        them ("default", or "proportional": the first partial_rotary_factor of them, then zeros)."""
        p, d = self.rope[kind], self.head_dim_of(kind)
        theta, how = p["rope_theta"], p.get("rope_type", "default")
        if how == "default":
            return inv_freq(d, theta)
        if how == "proportional":
            n = int(p.get("partial_rotary_factor", 1.0) * d // 2)
            f = 1.0 / (theta ** (torch.arange(0, 2 * n, 2, dtype=torch.int64).float() / d))
            return torch.cat([f, torch.zeros(d // 2 - n)]) / p.get("factor", 1.0)
        raise NotImplementedError(f"RoPE type {how!r}")


def needs_memory_plan(ex):
    """The routed and dense shared-K Gemma text exports use the large-model load planner."""
    tc = ex.text_config
    if tc.get("enable_moe_block"):
        return ex.model_type in ("gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text")
    return (
        ex.model_type in ("gemma4", "gemma4_text")
        and tc.get("attention_k_eq_v")
        and not tc.get("hidden_size_per_layer_input")
    )


def validate_weights(ex, c, ids, head):
    """Check the selected large-model layers and vocabulary tables using their indexed headers."""
    if ex.manifest.get("online_block", 0):
        raise ExportError("Gemma 4 export requests an online rotation")
    if not all(isinstance(d, int) and d > 0 and d % TILE == 0 for d in (c.dim, c.intermediate)):
        raise ExportError("Gemma 4 requires positive tile-aligned hidden and intermediate sizes")
    check_shape(ex, ex.embed_name, (c.vocab, c.dim))
    if head:
        check_shape(ex, ex.head_name, (c.vocab, c.dim))
        check_shape(ex, ex.prefix + "norm.weight", (c.dim,))
    for layer in ids:
        kind = c.types[layer]
        hd = c.head_dim_of(kind)
        q, kv = c.heads * hd, c.kv_heads_of(kind) * hd
        shapes = {
            "self_attn.q_proj": (q, c.dim),
            "self_attn.k_proj": (kv, c.dim),
            "self_attn.o_proj": (c.dim, q),
            "mlp.gate_proj": (c.intermediate, c.dim),
            "mlp.up_proj": (c.intermediate, c.dim),
            "mlp.down_proj": (c.dim, c.intermediate),
        }
        if kind != FULL or not c.k_eq_v:
            shapes["self_attn.v_proj"] = (kv, c.dim)
        for proj, shape in shapes.items():
            if (layer, proj) not in ex.formats:
                raise ExportError(f"layer {layer}: missing format for {proj}")
            check_shape(ex, ex.name(layer, proj), shape)
        fmts = {
            ex.formats[layer, proj]
            for proj in shapes
            if proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
        }
        if len(fmts) != 1:
            raise ExportError(f"layer {layer}: q, k and v in different formats {fmts}")
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            check_shape(ex, ex.name(layer, norm), (c.dim,))
        for proj in ("self_attn.q_norm", "self_attn.k_norm"):
            check_shape(ex, ex.name(layer, proj), (hd,))
        check_shape(ex, ex.name(layer, "layer_scalar"), (1,))
        prefix = f"{ex.prefix}layers.{layer}."
        if any(n.startswith(prefix) and n.endswith(".bias") for n in ex.weight_map):
            raise NotImplementedError(f"layer {layer}: biased Gemma 4 projections")
        if c.moe:
            check_moe_layer(ex, layer, c)


def export_checks(ex, layers, head, check, device, host):
    """Check selected 31B or 26B matrices and return the routed model's separate vector checks."""
    c = Config(ex.text_config)
    ids = sorted(layers) if layers is not None else range(c.layers)
    validate_weights(ex, c, ids, head=True)

    def matrices():
        for layer, proj, fmt, name in ex.matrices(layers):
            if c.moe and proj in (GU, DOWN):
                if proj == DOWN:  # check both banks together in the inference pack's expert order
                    yield from check_experts(ex, layer, c, check, device)
            elif host or fmt != "bf16":
                yield f"layer {layer} {proj}", fmt, check(ex.get(name), fmt)
        if host or ex.head_format != "bf16":
            # These vocabulary tables span several GiB. Check whole output tiles at a time.
            part = ex.part(head)
            exact = all(
                check(part[start : start + 1024, :], ex.head_format)
                for start in range(0, part.get_shape()[0], 1024)
            )
            yield "head", ex.head_format, exact

    return matrices(), check_vectors(ex, ids, host, device) if c.moe else ()


def _norm_shard(device, dim):
    """Split a tile of 31B hidden rows into equal whole-tile widths across a row of cores."""
    import ttnn

    tiles = dim // TILE
    grid = worker_grid(device)
    cores = max(n for n in range(1, min(grid.x, tiles) + 1) if tiles % n == 0)
    return ttnn.create_sharded_memory_config(
        shape=(TILE, dim // cores),
        core_grid=ttnn.CoreGrid(x=cores, y=1),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _concat_prefill_heads(a):
    """Join [batch, heads, rows, width] in head order. TT-NN double-buffers a BF16 tile row
    per core, so join at most 8192 columns (1 MiB of L1) at once, then concatenate in DRAM."""
    import ttnn

    batch, heads, rows, width = a.shape
    heads_per_call = max(1, 8192 // width)
    dram = ttnn.DRAM_MEMORY_CONFIG
    if heads <= heads_per_call:
        return ttnn.experimental.nlp_concat_heads(a, memory_config=dram)
    parts = []
    for start in range(0, heads, heads_per_call):
        end = min(start + heads_per_call, heads)
        group = ttnn.slice(a, [0, start, 0, 0], [batch, end, rows, width])
        parts.append(ttnn.experimental.nlp_concat_heads(group, memory_config=dram))
    return ttnn.concat(parts, dim=-1, memory_config=dram)


class Gemma4Layer:
    def __init__(self, model, i):
        ex, dev, c = model.export, model.device, model.cfg
        self.model, self.i = model, i
        self.bfp4_lofi = getattr(model, "bfp4_lofi", False)
        self.type, self.hd, self.src = c.types[i], c.head_dim_of(c.types[i]), c.source(i)
        self.kv_heads = c.kv_heads_of(self.type)

        def g(proj):
            return ex.get(ex.name(i, proj))

        def fmt(proj):
            return ex.formats.get((i, proj), "bf16")

        from ..device import chips

        n_chips = chips(dev)
        self.attn_prep_k = None
        self.q_norm_tile = self.k_norm_tile = None
        _aprep = None
        if (
            kernels.enabled()
            and 1 <= c.heads <= 64
            and 0 <= self.kv_heads <= 32
            and self.hd % (2 * TILE) == 0
        ):
            try:
                from attention import prep as _aprep_mod

                if hasattr(_aprep_mod, "attention_prep") and hasattr(_aprep_mod, "gated_join"):
                    _aprep = _aprep_mod
            except ImportError:
                _aprep = None

        plan = (
            ops.tp_head_plan(c.heads, self.kv_heads, self.hd, n_chips)
            if (
                n_chips > 1
                and _aprep is not None
                and kernels.fast_linear_mod() is not None
                and os.environ.get("TENSIX_MESH_HEAD_SHARD", "1") != "0"
            )
            else None
        )
        self.head_sharded = plan is not None
        if self.head_sharded:
            self.local_heads, self.local_kv_heads, self._kv_slices = plan
        else:
            self.local_heads, self.local_kv_heads, self._kv_slices = c.heads, self.kv_heads, None

        if self.src == i:
            use_k_for_v = c.k_eq_v and self.type == FULL
            names = "qk" if use_k_for_v else "qkv"
            fmts = {fmt(f"self_attn.{n}_proj") for n in names}
            if len(fmts) != 1:
                raise ExportError(f"layer {i}: q, k and v in different formats {fmts}")
            self.q_fmt = fmts.pop()
            blocks = [g(f"self_attn.{n}_proj") for n in names]
            if use_k_for_v and not model.compact:
                blocks.append(blocks[-1])
            if self.head_sharded:
                q_chunks = blocks[0].chunk(n_chips, dim=0)
                kv_chunks = [
                    [b[s0 * self.hd : s1 * self.hd] for s0, s1 in self._kv_slices]
                    for b in blocks[1:]
                ]
                w = torch.cat(
                    [
                        torch.cat([q_chunks[r], *(kc[r] for kc in kv_chunks)], dim=0)
                        for r in range(n_chips)
                    ],
                    dim=0,
                )
            else:
                w = torch.cat(blocks, dim=0)
            self.k_norm = ops.norm_weight(dev, g("self_attn.k_norm"))
            self.kv = PagedKV(dev, self.local_kv_heads, self.hd, model.max_seq)
        else:  # KV-sharing: q only
            self.q_fmt = fmt("self_attn.q_proj")
            w = g("self_attn.q_proj")
            self.kv = None
        self.wq = ops.matrix(dev, w, self.q_fmt)
        qn_raw = g("self_attn.q_norm")
        self.q_norm = ops.norm_weight(dev, qn_raw)
        if _aprep is not None:
            import ttnn

            self.attn_prep_k = _aprep
            self.q_norm_tile = ttnn.as_tensor(
                qn_raw.to(torch.bfloat16).reshape(1, 1, 1, self.hd).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            if self.kv is not None:
                self.k_norm_tile = ttnn.as_tensor(
                    g("self_attn.k_norm").to(torch.bfloat16).reshape(1, 1, 1, self.hd).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
        self.o_fmt = fmt("self_attn.o_proj")
        if self.head_sharded:
            self.wo = kernels.Weight(
                dev, g("self_attn.o_proj"), self.o_fmt, interleaved=False, mesh_axis="row"
            )
        else:
            self.wo = ops.matrix(dev, g("self_attn.o_proj"), self.o_fmt)
        norms = [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ]
        if c.ple_dim:
            norms.append("post_per_layer_input_norm")
        if c.moe:
            norms.extend(BRANCH_NORMS)
            self.experts = RoutedExperts(
                ex,
                i,
                c,
                dev,
                model.expert_workspace,
                bfp4_lofi=self.bfp4_lofi,
                moe_down_split_share=getattr(model, "moe_down_split_share", None),
                moe_loaders=getattr(model, "moe_loaders", None),
            )
        self.norms = {n: ops.norm_weight(dev, g(n)) for n in norms}
        self.mlp = ops.GeluTanhMLP(
            dev,
            g("mlp.gate_proj"),
            g("mlp.up_proj"),
            g("mlp.down_proj"),
            [fmt(f"mlp.{n}_proj") for n in ("gate", "up", "down")],
            bfp4_lofi=self.bfp4_lofi,
        )
        if c.ple_dim:
            self.ple_fmts = [fmt(n) for n in ("per_layer_input_gate", "per_layer_projection")]
            self.ple_gate = ops.matrix(dev, g("per_layer_input_gate"), self.ple_fmts[0])
            self.ple_proj = ops.matrix(dev, g("per_layer_projection"), self.ple_fmts[1])
        self.scalar = float(g("layer_scalar").float().reshape(-1)[0])

    def _fidelity(self, fmt):
        if getattr(self, "bfp4_lofi", False):
            return ops.fidelity_for(fmt, bfp4_lofi=True)
        return ops.fidelity_for(fmt)

    @property
    def window(self):
        return self.model.cfg.window if self.type == SLIDING else None

    def _norm(self, x, name, mc=None):
        if mc is not None:
            return self.model._hidden_norm(x, self.norms[name], mc=mc)
        return self.model._hidden_norm(x, self.norms[name])

    def _qkv(self, h, mc=None):
        """Project the attention heads. In the compact layout duplicate only the projected raw K."""
        import ttnn

        if getattr(self, "head_sharded", False):
            qkv = self.wq(h, self._fidelity(self.q_fmt), mc or ttnn.DRAM_MEMORY_CONFIG)
        else:
            qkv = ops.linear(h, self.wq, self._fidelity(self.q_fmt), mc)
        if self.model.compact and self.type == FULL and getattr(self, "kv", True) is not None:
            start = getattr(self, "local_heads", self.model.cfg.heads) * self.hd
            raw_k = ttnn.slice(qkv, [0, 0, 0, start], list(qkv.shape))
            qkv = ttnn.concat([qkv, raw_k], dim=-1, memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
        return qkv

    def _head_norm(self, x, w, decode):
        """An RMSNorm over each head's head_dim (w None: without a weight); decode heads are height
        sharded."""
        import ttnn

        eps = self.model.cfg.eps
        if not decode:
            return ops.rms_norm(x, w, eps)
        mc = x.memory_config()
        y = ops.rms_norm(
            ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG), w, eps, ttnn.L1_MEMORY_CONFIG
        )
        return ttnn.to_memory_config(y, mc)

    def prefill(self, x, cos, sin, ple, attn_mask=None):
        """x [1, 1, T, dim] from position 0 and the layer's per-layer input [1, 1, T, ple_dim] (None
        without per-layer inputs); fills the KV cache's first T rows (a layer with its own k and
        v)."""
        import ttnn

        m = self.model
        h = self._norm(x, "input_layernorm")
        qkv = self._qkv(h)
        ttnn.deallocate(h)
        if self.kv is not None:
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv,
                num_heads=self.local_heads,
                num_kv_heads=self.local_kv_heads,
                transpose_k_heads=False,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            k = self._head_norm(k, self.k_norm, False)
            v = self._head_norm(v, None, False)
            k = ttnn.experimental.rotary_embedding_hf(k, cos, sin, is_decode_mode=False)
            self.kv.fill(k, v)
            if self.i in m.kv_sources:  # a later layer attends over these
                for t in m.prefill_kv.pop(self.i, ()):
                    ttnn.deallocate(t)
                m.prefill_kv[self.i] = (k, v)
        else:
            T = qkv.shape[-2]
            q = ttnn.transpose(ttnn.reshape(qkv, (1, T, self.local_heads, self.hd)), 1, 2)
            k, v = m.prefill_kv[self.src]
        ttnn.deallocate(qkv)
        q = self._head_norm(q, self.q_norm, False)
        q = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=False)
        use_mask = attn_mask is not None and self.type == SLIDING
        if use_mask:
            seq = q.shape[-2]
            pad_seq = -(-seq // TILE) * TILE - seq

            def pad_t(t):
                if not pad_seq:
                    return t
                rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
                p = ttnn.pad(rm, [(0, 0), (0, 0), (0, pad_seq), (0, 0)], 0.0)
                ttnn.deallocate(rm)
                out = ttnn.to_layout(p, ttnn.TILE_LAYOUT)
                ttnn.deallocate(p)
                return out

            qp, kp, vp = pad_t(q), pad_t(k), pad_t(v)
            a = ttnn.transformer.scaled_dot_product_attention(
                qp,
                kp,
                vp,
                is_causal=False,
                attn_mask=attn_mask,
                scale=1.0,
                compute_kernel_config=ops.compute_config("hifi4"),
                program_config=ops.sdpa_config(self.model.device),
            )
            if qp is not q:
                ttnn.deallocate(qp)
            if kp is not k:
                ttnn.deallocate(kp)
            if vp is not v:
                ttnn.deallocate(vp)
            if pad_seq:
                trimmed = a[:, :, :seq, :]
                ttnn.deallocate(a)
                a = trimmed
        else:
            a = ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                scale=1.0,
                sliding_window_size=self.window,
                compute_kernel_config=ops.compute_config("hifi4"),
                program_config=ops.sdpa_config(self.model.device),
            )
        ttnn.deallocate(q)
        if self.kv is not None and self.i not in m.kv_sources:
            ttnn.deallocate(k)
            ttnn.deallocate(v)
        o = _concat_prefill_heads(a)
        ttnn.deallocate(a)
        return self._rest(x, o, ple)

    def decode(self, x, cos, sin, pos, mcs, ple, *, h_in=None, next_norm=None):
        """x [1, 1, users, dim] at the positions in pos (int32 [users] on the device), with the
        layer's per-layer input [1, 1, users, ple_dim] (None without per-layer inputs)."""
        import ttnn

        c = self.model.cfg
        users, sh = mcs["users"], mcs[self.hd]
        use_l1 = users == 1 and isinstance(self.wq, kernels.Weight)
        h = (
            h_in
            if h_in is not None
            else ops.rows(
                self._norm(x, "input_layernorm", ttnn.L1_MEMORY_CONFIG if use_l1 else None), users
            )
        )
        if getattr(self, "attn_prep_k", None) is not None and users == 1:
            if getattr(self, "head_sharded", False):
                qkv = self.wq(h, self._fidelity(self.q_fmt), ttnn.L1_MEMORY_CONFIG)
            else:
                qkv = ops.linear(h, self.wq, self._fidelity(self.q_fmt), ttnn.L1_MEMORY_CONFIG)
            if h_in is None:
                ttnn.deallocate(h)
            cos_i = (
                ttnn.sharded_to_interleaved(cos, ttnn.DRAM_MEMORY_CONFIG)
                if cos.memory_config().is_sharded()
                else cos
            )
            sin_i = (
                ttnn.sharded_to_interleaved(sin, ttnn.DRAM_MEMORY_CONFIG)
                if sin.memory_config().is_sharded()
                else sin
            )
            kv_from_k = self.kv is not None and self.model.compact and self.type == FULL
            cache = (
                {"k": self.kv.k, "v": self.kv.v, "pos": pos, "page_table": self.kv.table(1)}
                if self.kv is not None
                else None
            )
            lh = self.local_heads
            lkv = self.local_kv_heads if self.kv is not None else 0
            sdpa_mod = None
            sdpa_mode = os.environ.get("TENSIX_GEMMA4_SDPA_SINK", "full").strip().lower()
            win = int(self.window or 0)
            if sdpa_mode in ("1", "all") or (sdpa_mode == "full" and win == 0):
                try:
                    from attention import sdpa_sink as _ss

                    if hasattr(_ss, "paged_sdpa_sink_decode"):
                        sdpa_mod = _ss
                except ImportError:
                    sdpa_mod = None
            q_mc = ttnn.L1_MEMORY_CONFIG if sdpa_mod is not None else ttnn.DRAM_MEMORY_CONFIG
            hpc = kernels.attn_hpc(qkv.device(), lh, lkv, self.hd)
            cs = kernels.attn_col_split(qkv.device(), lh, lkv, self.hd, rotary_dim=self.hd, hpc=hpc)
            q_dram, _, _, _ = self.attn_prep_k.attention_prep(
                ops.rows(qkv, 1),
                cos_i,
                sin_i,
                self.q_norm_tile,
                self.k_norm_tile if self.kv is not None else None,
                heads=lh,
                kv_heads=lkv,
                head_dim=self.hd,
                rotary_dim=self.hd,
                gate="none",
                q_norm=True,
                k_norm=self.kv is not None,
                v_norm=self.kv is not None,
                kv_from_k=kv_from_k,
                eps=c.eps,
                memory_config=q_mc,
                cache=cache,
                heads_per_core=hpc,
                col_split=cs,
            )
            ttnn.deallocate(qkv)
            if cos_i is not cos:
                ttnn.deallocate(cos_i)
            if sin_i is not sin:
                ttnn.deallocate(sin_i)
            kv = self.kv if self.kv is not None else self.model.layers[self.src].kv
            o_mc = (
                ttnn.L1_MEMORY_CONFIG
                if isinstance(self.wo, kernels.Weight)
                else ttnn.DRAM_MEMORY_CONFIG
            )
            if sdpa_mod is not None:
                lkv_src = (
                    self.local_kv_heads
                    if self.kv is not None
                    else self.model.layers[self.src].local_kv_heads
                )
                win = int(self.window or 0)
                g_dev = worker_grid(q_dram.device())
                max_sp = max(1, (g_dev.x * g_dev.y) // lkv_src)
                if win > 0:
                    splits = min(
                        int(os.environ.get("TENSIX_GEMMA4_SDPA_SLIDE_SPLITS", "") or 0) or 4, max_sp
                    )
                else:
                    splits = min(
                        int(os.environ.get("TENSIX_GEMMA4_SDPA_FULL_SPLITS", "") or 0) or 16, max_sp
                    )
                o = sdpa_mod.paged_sdpa_sink_decode(
                    q_dram,
                    kv.k,
                    kv.v,
                    pos,
                    kv.table(1),
                    heads=lh,
                    kv_heads=lkv_src,
                    head_dim=self.hd,
                    scale=1.0,
                    sinks=None,
                    sliding_window=win,
                    splits=splits,
                    memory_config=o_mc,
                )
                ttnn.deallocate(q_dram)
            else:
                a = kv.attend(q_dram, pos, 1.0, ops.compute_config("hifi4"), 1, self.window)
                ttnn.deallocate(q_dram)
                o = self.attn_prep_k.gated_join(
                    a, None, heads=lh, head_dim=self.hd, memory_config=o_mc
                )
                ttnn.deallocate(a)
            if next_norm is not None:
                return self._rest_tp4_dense_fuse(x, o, next_norm)
            return self._rest(x, o, ple)
        qkv = self._qkv(h, ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(h)
        w = qkv.shape[-1]
        qkv = ttnn.reshape(qkv, (1, 1, users, w), (1, 1, TILE, w))
        if self.kv is not None:
            q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
                qkv,
                num_heads=self.local_heads,
                num_kv_heads=self.local_kv_heads,
                memory_config=sh["heads"],
            )
            ttnn.deallocate(qkv)
            k = self._head_norm(k, self.k_norm, True)
            v = self._head_norm(v, None, True)
            k = ttnn.experimental.rotary_embedding_hf(k, cos, sin, is_decode_mode=True)
            self.kv.update(k, v, pos, users)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            kv = self.kv
        else:  # q only: [1, users, heads, head_dim], sharded as nlp_create_qkv_heads_decode does
            q = ttnn.interleaved_to_sharded(
                ttnn.reshape(qkv, (1, users, self.local_heads, self.hd)), sh["heads"]
            )
            ttnn.deallocate(qkv)
            kv = self.model.layers[self.src].kv
        q = self._head_norm(q, self.q_norm, True)
        q = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=True)
        a = kv.attend(q, pos, 1.0, ops.compute_config("hifi4"), users, self.window)
        ttnn.deallocate(q)
        a = ttnn.to_memory_config(a, sh["sdpa_out"])
        o = ttnn.experimental.nlp_concat_heads_decode(a, num_heads=self.local_heads)
        ttnn.deallocate(a)
        o_mc = (
            ttnn.L1_MEMORY_CONFIG
            if (users == 1 and isinstance(self.wo, kernels.Weight))
            else ttnn.DRAM_MEMORY_CONFIG
        )
        o = ops.rows(ttnn.to_memory_config(o, o_mc), users)
        return self._rest(x, o, ple)

    def _rest_tp4_dense_fuse(self, x, o, next_norm):
        """4-chip dense gather + fused FP32-residual post-norm/scalar/pre-norm for wo and MLP."""
        import ttnn

        fr = kernels.fast_rmsnorm_mod()
        eps = self.model.cfg.eps
        l1 = ttnn.L1_MEMORY_CONFIG
        ccl_kw = ops._ccl_kwargs(ttnn, op="all_gather", n_chips=4, device=o.device())

        part = ops.linear(o, self.wo, self._fidelity(self.o_fmt), l1, reduce=False, dense_out=True)
        ttnn.deallocate(o)
        gathered = ops.all_gather(part, dim=3, memory_config=l1, **ccl_kw)
        ttnn.deallocate(part)
        s, h = fr.reduce4_post_pre_rmsnorm_fp32(
            gathered,
            x,
            self.post_attn_norm_dense,
            eps,
            self.norms["pre_feedforward_layernorm"],
            eps,
            scalar=1.0,
            dense_x_out=True,
            memory_config=l1,
        )
        ttnn.deallocate(gathered)
        ttnn.deallocate(x)

        part = self.mlp(h, mc=l1, reduce=False, dense_out=True)
        ttnn.deallocate(h)
        gathered = ops.all_gather(part, dim=3, memory_config=l1, **ccl_kw)
        ttnn.deallocate(part)
        out_x, h_next = fr.reduce4_post_pre_rmsnorm_fp32(
            gathered,
            s,
            self.post_ffn_norm_dense,
            eps,
            next_norm,
            eps,
            scalar=self.scalar,
            dense_x_out=True,
            memory_config=l1,
        )
        ttnn.deallocate(gathered)
        ttnn.deallocate(s)
        return out_x, h_next

    def _rest(self, x, o, ple):
        """The output projection, the MLP and the per-layer input (where the model has them), each
        normed and added; then layer_scalar."""
        import ttnn

        n = x.shape[-2]  # both sides of each add at x's rows

        def add(a, b):
            out = ttnn.add(a, b)
            ttnn.deallocate(a)
            ttnn.deallocate(b)
            return out

        wide = getattr(self.model, "fp32_residual", False)

        def widen(t):  # the residual stream in float32 (Gemma4.fp32_residual)
            if not wide or t.dtype == ttnn.float32:
                return t
            out = ttnn.typecast(t, ttnn.float32)
            ttnn.deallocate(t)
            return out

        fr = kernels.fast_rmsnorm_mod() if (n == 1 and kernels.enabled()) else None
        eps = self.model.cfg.eps
        if fr is not None:
            l1_env = os.environ.get("TENSIX_GEMMA4_L1_RESIDUAL")
            use_l1_res = (
                (l1_env == "1")
                if l1_env is not None
                else (not (self.model.cfg.moe and self.o_fmt == "bfp8"))
            )
            res_mc = ttnn.L1_MEMORY_CONFIG if use_l1_res else ttnn.DRAM_MEMORY_CONFIG
            use_g4_dccl = (
                hasattr(fr, "reduce2_rmsnorm")
                and getattr(self.wo, "mesh_split", False)
                and getattr(self.wo, "mesh_axis", "col") == "row"
                and getattr(self.wo, "_fast", None) is not None
                and int(self.wo._fast.get("mesh_chips", 0)) == 2
                and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
            )
            use_g4_1c_dense = (
                not use_g4_dccl
                and hasattr(fr, "dense_rmsnorm")
                and not getattr(self.wo, "mesh_split", False)
                and getattr(self.wo, "_fast", None) is not None
                and os.environ.get("TENSIX_1C_DENSE_NORM", "1") != "0"
            )
            xw = widen(x)
            if use_g4_dccl:
                y_part = ops.linear(
                    o,
                    self.wo,
                    self._fidelity(self.o_fmt),
                    ttnn.L1_MEMORY_CONFIG,
                    reduce=False,
                    dense_out=True,
                )
                ttnn.deallocate(o)
                y_all = ops.all_gather(
                    y_part, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG, **ops._ccl_kwargs(ttnn)
                )
                ttnn.deallocate(y_part)
                s = fr.reduce2_rmsnorm(
                    y_all,
                    self.norms["post_attention_layernorm"],
                    eps,
                    residual=xw,
                    memory_config=res_mc,
                )
                ttnn.deallocate(y_all)
                ttnn.deallocate(xw)
            elif use_g4_1c_dense:
                y_d = ops.linear(
                    o, self.wo, self._fidelity(self.o_fmt), ttnn.L1_MEMORY_CONFIG, dense_out=True
                )
                ttnn.deallocate(o)
                s = fr.dense_rmsnorm(
                    y_d,
                    self.norms["post_attention_layernorm"],
                    eps,
                    residual=xw,
                    memory_config=res_mc,
                )
                ttnn.deallocate(y_d)
                ttnn.deallocate(xw)
            else:
                y = ops.rows(
                    ops.linear(o, self.wo, self._fidelity(self.o_fmt), ttnn.L1_MEMORY_CONFIG), n
                )
                ttnn.deallocate(o)
                s = fr.rms_norm(
                    y,
                    self.norms["post_attention_layernorm"],
                    eps,
                    memory_config=res_mc,
                    residual=xw,
                )
                ttnn.deallocate(y)
                ttnn.deallocate(xw)
            if (
                self.model.cfg.moe
                and hasattr(fr, "rms_norm_multi")
                and getattr(self.experts, "router_norm_w", None) is not None
                and s.dtype in (ttnn.bfloat16, ttnn.float32)
                and (
                    isinstance(self.experts.router, kernels.Weight)
                    or getattr(self.experts, "router_sk", None) is not None
                )
                and os.environ.get("TENSIX_GEMMA4_RMSNORM3", "1") != "0"
            ):
                s_in = (
                    ttnn.typecast(s, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
                    if (
                        s.dtype == ttnn.float32
                        and os.environ.get("TENSIX_GEMMA4_FP32_NORM_TC", "0") != "0"
                    )
                    else s
                )
                h, z, rx = fr.rms_norm_multi(
                    s_in,
                    (
                        self.norms["pre_feedforward_layernorm"],
                        self.norms["pre_feedforward_layernorm_2"],
                        self.experts.router_norm_w,
                    ),
                    eps,
                    scalars=(1.0, 1.0, self.model.cfg.dim**-0.5),
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
                if s_in is not s:
                    ttnn.deallocate(s_in)
                fuse_ar = (
                    getattr(self.experts.banks, "mesh_tp", False)
                    and getattr(self.mlp.down, "mesh_axis", "col") == "row"
                    and getattr(self.mlp.down, "mesh_split", False)
                    and os.environ.get("TENSIX_GEMMA4_FUSE_AR", "1") != "0"
                )
                use_ff_dccl = (
                    hasattr(fr, "reduce2_rmsnorm")
                    and getattr(self.experts.banks, "mesh_tp", False)
                    and getattr(self.mlp.down, "mesh_axis", "col") == "row"
                    and getattr(self.mlp.down, "mesh_split", False)
                    and getattr(self.mlp.down, "_fast", None) is not None
                    and int(self.mlp.down._fast.get("mesh_chips", 0)) == 2
                    and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
                )
                use_ff_1c_dense = (
                    not use_ff_dccl
                    and hasattr(fr, "dense_rmsnorm")
                    and not getattr(self.experts.banks, "mesh_tp", False)
                    and not getattr(self.mlp.down, "mesh_split", False)
                    and getattr(self.mlp.down, "_fast", None) is not None
                    and self.experts.banks is not None
                    and getattr(self.experts.banks, "pack", None) is not None
                    and not self.experts.banks.pack.get("dn8", False)
                    and os.environ.get("TENSIX_1C_DENSE_NORM", "1") != "0"
                )
                m_is_dense = False
                if use_ff_dccl:
                    m_part = self.mlp(h, mc=ttnn.L1_MEMORY_CONFIG, reduce=False, dense_out=True)
                    ttnn.deallocate(h)
                    m_all = ops.all_gather(
                        m_part, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG, **ops._ccl_kwargs(ttnn)
                    )
                    ttnn.deallocate(m_part)
                    dense = fr.reduce2_rmsnorm(
                        m_all,
                        self.norms["post_feedforward_layernorm_1"],
                        eps,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                        dense_out=True,
                    )
                    ttnn.deallocate(m_all)
                    r_part = self.experts(s, z, router_x=rx, reduce=False, dense_out=True)
                    ttnn.deallocate(z)
                    ttnn.deallocate(rx)
                    r_all = ops.all_gather(
                        r_part, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG, **ops._ccl_kwargs(ttnn)
                    )
                    ttnn.deallocate(r_part)
                    m_dense_out = not self.model.cfg.ple_dim and hasattr(fr, "dense_rmsnorm")
                    m = fr.reduce2_rmsnorm(
                        r_all,
                        self.norms["post_feedforward_layernorm_2"],
                        eps,
                        residual=dense,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                        dense_out=m_dense_out,
                    )
                    m_is_dense = m_dense_out
                    ttnn.deallocate(r_all)
                    ttnn.deallocate(dense)
                elif use_ff_1c_dense:
                    m_d = self.mlp(h, mc=ttnn.L1_MEMORY_CONFIG, dense_out=True)
                    ttnn.deallocate(h)
                    dense = fr.dense_rmsnorm(
                        m_d,
                        self.norms["post_feedforward_layernorm_1"],
                        eps,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                        dense_out=True,
                    )
                    ttnn.deallocate(m_d)
                    r_d = self.experts(s, z, router_x=rx, dense_out=True)
                    ttnn.deallocate(z)
                    ttnn.deallocate(rx)
                    m_dense_out = not self.model.cfg.ple_dim
                    m = fr.dense_rmsnorm(
                        r_d,
                        self.norms["post_feedforward_layernorm_2"],
                        eps,
                        residual=dense,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                        dense_out=m_dense_out,
                    )
                    m_is_dense = m_dense_out
                    ttnn.deallocate(r_d)
                    ttnn.deallocate(dense)
                else:
                    if fuse_ar:
                        m_part = ops.rows(self.mlp(h, mc=ttnn.L1_MEMORY_CONFIG, reduce=False), n)
                        ttnn.deallocate(h)
                        r_part = self.experts(s, z, router_x=rx, reduce=False)
                        ttnn.deallocate(z)
                        ttnn.deallocate(rx)
                        both = ttnn.concat(
                            [m_part, r_part], dim=3, memory_config=ttnn.L1_MEMORY_CONFIG
                        )
                        ttnn.deallocate(m_part)
                        ttnn.deallocate(r_part)
                        both_sum = ops.all_reduce_fast(both, mc=ttnn.L1_MEMORY_CONFIG)
                        dim = self.model.cfg.dim
                        m = ttnn.slice(
                            both_sum,
                            [0, 0, 0, 0],
                            [1, 1, 1, dim],
                            memory_config=ttnn.L1_MEMORY_CONFIG,
                        )
                        routed = ttnn.slice(
                            both_sum,
                            [0, 0, 0, dim],
                            [1, 1, 1, 2 * dim],
                            memory_config=ttnn.L1_MEMORY_CONFIG,
                        )
                        ttnn.deallocate(both_sum)
                        dense = fr.rms_norm(
                            m,
                            self.norms["post_feedforward_layernorm_1"],
                            eps,
                            memory_config=ttnn.L1_MEMORY_CONFIG,
                        )
                        ttnn.deallocate(m)
                    else:
                        m = ops.rows(self.mlp(h, mc=ttnn.L1_MEMORY_CONFIG), n)
                        ttnn.deallocate(h)
                        dense = fr.rms_norm(
                            m,
                            self.norms["post_feedforward_layernorm_1"],
                            eps,
                            memory_config=ttnn.L1_MEMORY_CONFIG,
                        )
                        ttnn.deallocate(m)
                        routed = self.experts(s, z, router_x=rx)
                        ttnn.deallocate(z)
                        ttnn.deallocate(rx)
                    m = fr.rms_norm(
                        routed,
                        self.norms["post_feedforward_layernorm_2"],
                        eps,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                        residual=dense,
                    )
                    ttnn.deallocate(routed)
                    ttnn.deallocate(dense)
            else:
                m_is_dense = False
                h = self._norm(s, "pre_feedforward_layernorm", ttnn.L1_MEMORY_CONFIG)
                if (
                    not self.model.cfg.moe
                    and not self.model.cfg.ple_dim
                    and getattr(self.mlp.down, "_fast", None) is not None
                    and getattr(self.mlp.down, "mesh_split", False)
                    and getattr(self.mlp.down, "mesh_axis", "col") == "row"
                    and int(self.mlp.down._fast.get("mesh_chips", 0)) == 2
                    and hasattr(fr, "reduce2_rmsnorm")
                    and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
                ):
                    m_part = self.mlp(h, mc=ttnn.L1_MEMORY_CONFIG, reduce=False, dense_out=True)
                    ttnn.deallocate(h)
                    m_all = ops.all_gather(
                        m_part, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG, **ops._ccl_kwargs(ttnn)
                    )
                    ttnn.deallocate(m_part)
                    out = fr.reduce2_rmsnorm(
                        m_all,
                        self.norms["post_feedforward_layernorm"],
                        eps,
                        residual=s,
                        scalar=self.scalar,
                        memory_config=res_mc,
                    )
                    ttnn.deallocate(m_all)
                    ttnn.deallocate(s)
                    return out
                if (
                    not self.model.cfg.moe
                    and not self.model.cfg.ple_dim
                    and getattr(self.mlp.down, "_fast", None) is not None
                    and not getattr(self.mlp.down, "mesh_split", False)
                    and hasattr(fr, "dense_rmsnorm")
                    and os.environ.get("TENSIX_1C_DENSE_NORM", "1") != "0"
                ):
                    m = self.mlp(h, mc=ttnn.L1_MEMORY_CONFIG, dense_out=True)
                    ttnn.deallocate(h)
                    m_is_dense = True
                else:
                    m = ops.rows(self.mlp(h, mc=ttnn.L1_MEMORY_CONFIG), n)
                    ttnn.deallocate(h)
                if self.model.cfg.moe:
                    dense = fr.rms_norm(
                        m,
                        self.norms["post_feedforward_layernorm_1"],
                        eps,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                    ttnn.deallocate(m)
                    z = self._norm(s, "pre_feedforward_layernorm_2", ttnn.L1_MEMORY_CONFIG)
                    routed = self.experts(s, z)
                    ttnn.deallocate(z)
                    m = fr.rms_norm(
                        routed,
                        self.norms["post_feedforward_layernorm_2"],
                        eps,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                        residual=dense,
                    )
                    ttnn.deallocate(routed)
                    ttnn.deallocate(dense)
            if not self.model.cfg.ple_dim:
                if m_is_dense:
                    out = fr.dense_rmsnorm(
                        m,
                        self.norms["post_feedforward_layernorm"],
                        eps,
                        residual=s,
                        scalar=self.scalar,
                        memory_config=res_mc,
                    )
                else:
                    out = fr.rms_norm(
                        m,
                        self.norms["post_feedforward_layernorm"],
                        eps,
                        memory_config=res_mc,
                        residual=s,
                        scalar=self.scalar,
                    )
                ttnn.deallocate(m)
                ttnn.deallocate(s)
                return out
            s_next = fr.rms_norm(
                m,
                self.norms["post_feedforward_layernorm"],
                eps,
                memory_config=res_mc,
                residual=s,
            )
            ttnn.deallocate(m)
            ttnn.deallocate(s)
            s = s_next
            s_nar = self.model._narrow(s)
            gate = ops.rows(
                ops.linear(
                    s_nar, self.ple_gate, self._fidelity(self.ple_fmts[0]), ttnn.L1_MEMORY_CONFIG
                ),
                n,
            )
            if s_nar is not s:
                ttnn.deallocate(s_nar)
            a = ops.gelu_tanh(gate, ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(gate)
            a2 = ttnn.multiply(a, ple, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(a)
            ttnn.deallocate(ple)
            y = ops.rows(
                ops.linear(
                    a2, self.ple_proj, self._fidelity(self.ple_fmts[1]), ttnn.L1_MEMORY_CONFIG
                ),
                n,
            )
            ttnn.deallocate(a2)
            out = fr.rms_norm(
                y,
                self.norms["post_per_layer_input_norm"],
                eps,
                memory_config=res_mc,
                residual=s,
                scalar=self.scalar,
            )
            ttnn.deallocate(y)
            ttnn.deallocate(s)
            return out

        y = ops.rows(ops.linear(o, self.wo, self._fidelity(self.o_fmt)), n)
        ttnn.deallocate(o)
        s = add(widen(x), widen(self._norm_free(y, "post_attention_layernorm")))
        mlp_mc = ttnn.L1_MEMORY_CONFIG if (n == 1 and kernels.enabled()) else None
        h = self._norm(s, "pre_feedforward_layernorm", mlp_mc)
        m = ops.rows(self.mlp(h), n)
        ttnn.deallocate(h)
        if self.model.cfg.moe:
            dense = self._norm_free(m, "post_feedforward_layernorm_1")
            z = self._norm(s, "pre_feedforward_layernorm_2", mlp_mc)
            routed = self.experts(s, z)
            ttnn.deallocate(z)
            m = add(dense, self._norm_free(routed, "post_feedforward_layernorm_2"))
        s = add(s, widen(self._norm_free(m, "post_feedforward_layernorm")))
        if self.model.cfg.ple_dim:
            gate = ops.rows(
                ops.linear(self.model._narrow(s), self.ple_gate, self._fidelity(self.ple_fmts[0])),
                n,
            )
            a = ops.gelu_tanh(gate)
            ttnn.deallocate(gate)
            a2 = ttnn.multiply(a, ple)
            ttnn.deallocate(a)
            ttnn.deallocate(ple)
            y = ops.rows(ops.linear(a2, self.ple_proj, self._fidelity(self.ple_fmts[1])), n)
            ttnn.deallocate(a2)
            s = add(s, widen(self._norm_free(y, "post_per_layer_input_norm")))
        if self.scalar == 1.0:
            return s
        orig_dtype = s.dtype
        if orig_dtype == ttnn.float32:
            out = ttnn.multiply(s, self.scalar)
            ttnn.deallocate(s)
            return out
        s32 = ttnn.typecast(s, ttnn.float32)
        ttnn.deallocate(s)
        scaled = ttnn.multiply(s32, self.scalar)
        ttnn.deallocate(s32)
        out = ttnn.typecast(scaled, orig_dtype)
        ttnn.deallocate(scaled)
        return out

    def _norm_free(self, y, name):
        import ttnn

        out = self._norm(y, name)
        ttnn.deallocate(y)
        return out


def _tok_ring_module():
    """Return tensix-kernels' ple.tok_ring when available, else None."""
    if not kernels.enabled():
        return None
    try:
        from ple import tok_ring
    except ImportError:
        return None
    return tok_ring


class Gemma4(Qwen3):
    """Gemma 4 on one chip; the interface of Qwen3. layers: the decoder layers to load (default
    all), with the layers whose KV caches they attend over; the embedding and the per-layer input
    tables of those layers (where the model has per-layer inputs) always load, the final norm and
    the head with head=True."""

    def __init__(
        self,
        export,
        device,
        max_seq=1024,
        layers=None,
        head=True,
        trace=False,
        *,
        bfp4_lofi=False,
        head_lofi=False,
        topk_swar=False,
        moe_grouped_mb=2,
        moe_grouped_nocs=2,
        moe_grouped_fidelity="auto",
        moe_down_split_share=None,
        moe_loaders=None,
        ring_rows=128,
    ):
        import ttnn

        validate_grouped_options(
            mb=moe_grouped_mb, nocs=moe_grouped_nocs, fidelity=moe_grouped_fidelity
        )
        if isinstance(ring_rows, bool) or not isinstance(ring_rows, int) or ring_rows < 1:
            raise ValueError(f"ring_rows must be a positive integer, got {ring_rows!r}")
        if head and head_lofi and export.head_format != "bfp4":
            raise ValueError(f"head_lofi requires a bfp4 head, got {export.head_format!r}")
        from ..device import chips as _chips

        self.export, self.device, self.max_seq = export, device, max_seq
        self.n_chips = _chips(device)
        self.trace, self._trace = trace, None
        self.bfp4_lofi = bool(bfp4_lofi)
        self.head_lofi = bool(head_lofi)
        self.topk_swar = bool(topk_swar)
        self.moe_grouped_mb = moe_grouped_mb
        self.moe_grouped_nocs = moe_grouped_nocs
        self.moe_down_split_share = moe_down_split_share
        self.moe_loaders = moe_loaders
        self.ring_rows = ring_rows
        self.cfg = c = Config(export.text_config)
        self.vision_cfg = self.audio_cfg = None
        self.vision_tower = self.audio_tower = None
        raw_cfg = getattr(export, "config", None) or {}
        vc = raw_cfg.get("vision_config")
        if (
            vc
            and hasattr(export, "weight_map")
            and "model.vision_tower.patch_embedder.input_proj.weight" in export.weight_map
        ):
            from .gemma4_vision import Gemma4VisionConfig

            self.vision_cfg = Gemma4VisionConfig(vc, c.dim)
        ac = raw_cfg.get("audio_config")
        if (
            ac
            and hasattr(export, "weight_map")
            and "model.audio_tower.subsample_conv_projection.layer0.conv.weight"
            in export.weight_map
        ):
            from .gemma4_audio import Gemma4AudioConfig

            self.audio_cfg = Gemma4AudioConfig(ac, c.dim)
        assert max_seq % TILE == 0
        want = range(c.layers) if layers is None else layers
        ids = sorted(set(want) | {c.source(i) for i in want})
        self.compact = False
        # The residual stream stays in float32 between layers. In bfloat16 its rounding added up over the depth of
        # these large-activation models until greedy decoding left transformers' (gemma-4-12B-it, both formats).
        self.fp32_residual = True
        self.norm_shard = None
        self.expert_workspace = (
            GroupedWorkspace(
                mb=moe_grouped_mb, nocs=moe_grouped_nocs, fidelity=moe_grouped_fidelity
            )
            if c.moe
            else None
        )
        if needs_memory_plan(export):
            validate_weights(export, c, ids, head)
            self.compact = choose_layout(
                export, c, ids, max_seq, head, device, self.expert_workspace
            )
            if not c.moe:
                self.norm_shard = _norm_shard(device, c.dim)
        kinds = {c.types[i] for i in ids}
        self.ropes = {
            k: HfRope(device, c.head_dim_of(k), max_seq, None, c.inv_freq(k)) for k in kinds
        }
        self.kv_sources = {c.source(i) for i in ids if c.source(i) != i}
        self.prefill_kv, self._ple = {}, {}
        self.layers = {i: Gemma4Layer(self, i) for i in ids}
        self._mcs = {}
        self.mcs = self.decode_configs(1)
        ex, p, d = export, export.prefix, c.ple_dim

        def table(w):
            return ttnn.as_tensor(
                w.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.embedding = table(ex.get(ex.embed_name))
        if d:
            tab = ex.part(f"{p}embed_tokens_per_layer.weight")
            proj = ex.part(f"{p}per_layer_model_projection.weight")
            self.ple_tables = {i: table(tab[:, i * d : (i + 1) * d]) for i in ids}
            self.ple_w = {i: ops.matrix(device, proj[i * d : (i + 1) * d], "bf16") for i in ids}
            self.ple_norm = ops.norm_weight(device, ex.get(f"{p}per_layer_projection_norm.weight"))
        self.head = self.khead = None
        if head:
            self.final_norm = ops.norm_weight(device, ex.get(f"{p}norm.weight"))
            if not self.compact:
                if kernels.enabled() and (self.head_lofi or self.topk_swar):
                    w = ex.get(ex.head_name)
                    tied = ex.head_name == ex.embed_name or torch.equal(w, ex.get(ex.embed_name))
                    self.khead = kernels.Head(
                        device,
                        w,
                        self.embedding if tied else None,
                        fmt=ex.head_format,
                        head_lofi=self.head_lofi,
                        topk_swar=self.topk_swar,
                    )
                else:
                    self.head, self.khead = head_for(self, ex, device)

        self._tp4_dense_fuse = False
        if _tp4_dense_fuse_enabled() and self._can_tp4_dense_fuse():
            fr = kernels.fast_rmsnorm_mod()
            for i, layer in self.layers.items():
                layer.post_attn_norm_dense = fr.pack_dense_norm_weight(
                    device, ex.get(ex.name(i, "post_attention_layernorm")), offset=0.0
                )
                layer.post_ffn_norm_dense = fr.pack_dense_norm_weight(
                    device, ex.get(ex.name(i, "post_feedforward_layernorm")), offset=0.0
                )
            self._tp4_dense_fuse = True

        if trace or kernels.enabled() or ops._is_blackhole(device):
            self._decode_plan = prepare_decode(self)

    def _can_tp4_dense_fuse(self):
        fr = kernels.fast_rmsnorm_mod() if kernels.enabled() else None
        if (
            self.n_chips != 4
            or self.cfg.dim != 5376  # measured on the 31B model only
            or fr is None
            or not hasattr(fr, "reduce4_post_pre_rmsnorm_fp32")
            or not hasattr(fr, "pack_dense_norm_weight")
            or self.cfg.moe
            or self.cfg.ple_dim
            or self.compact
            or not self.fp32_residual
            or getattr(self, "final_norm", None) is None
            or getattr(self, "khead", None) is None
            or not hasattr(self.khead, "pick_device")
            or set(self.layers) != set(range(self.cfg.layers))
        ):
            return False
        for layer in self.layers.values():
            for w in (layer.wo, layer.mlp.down):
                if (
                    layer.attn_prep_k is None
                    or not isinstance(w, kernels.Weight)
                    or not getattr(w, "mesh_split", False)
                    or getattr(w, "mesh_axis", "col") != "row"
                    or getattr(w, "_fast", None) is None
                    or int(w._fast.get("mesh_chips", 0)) != 4
                ):
                    return False
        return True

    def _narrow(self, x):
        """A bfloat16 copy of the float32 residual stream (fp32_residual) for a norm or a matmul."""
        import ttnn

        if not getattr(self, "fp32_residual", False) or x.dtype != ttnn.float32:
            return x
        mc_fn = getattr(x, "memory_config", None)
        if callable(mc_fn):
            mc = mc_fn()
            if mc == ttnn.L1_MEMORY_CONFIG:
                return ttnn.typecast(x, ttnn.bfloat16, memory_config=mc)
        return ttnn.typecast(x, ttnn.bfloat16)

    def _hidden_norm(self, x, weight, mc=None):
        """Normalize hidden rows with their stored affine weight. On 31B, split the width so
        RMSNorm's FP32 working buffers fit in L1, including for a single decode row."""
        import ttnn

        out_mc = mc or ttnn.DRAM_MEMORY_CONFIG
        if x.shape[-2] == 1 and kernels.enabled():
            fr = kernels.fast_rmsnorm_mod()
            if fr is not None and x.dtype in (ttnn.bfloat16, ttnn.float32):
                if (
                    x.dtype == ttnn.float32
                    and os.environ.get("TENSIX_GEMMA4_FP32_NORM_TC", "0") != "0"
                ):
                    xb = ttnn.typecast(x, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
                    out = fr.rms_norm(xb, weight, self.cfg.eps, memory_config=out_mc)
                    ttnn.deallocate(xb)
                    return out
                return fr.rms_norm(x, weight, self.cfg.eps, memory_config=out_mc)
        x = self._narrow(x)
        if self.norm_shard is None:
            return (
                ops.rms_norm(x, weight, self.cfg.eps)
                if mc is None
                else ops.rms_norm(x, weight, self.cfg.eps, mc)
            )

        def norm(tile):
            local = ttnn.to_memory_config(tile, self.norm_shard)
            y = ops.rms_norm(local, weight, self.cfg.eps, self.norm_shard)
            return ttnn.to_memory_config(
                y, out_mc if tile.shape[-2] <= TILE else ttnn.DRAM_MEMORY_CONFIG
            )

        rows, width = x.shape[-2], x.shape[-1]
        if rows <= TILE:
            return norm(x)
        chunks = []
        for start in range(0, rows, TILE):
            tile = ttnn.slice(x, [0, 0, start, 0], [1, 1, min(start + TILE, rows), width])
            chunks.append(norm(tile))
        return ttnn.concat(chunks, dim=2)

    def _top1(self, x):
        """Normalize device rows and pick their greedy tokens on the device."""
        import ttnn

        h = self._hidden_norm(x, self.final_norm)
        top = self._head_top1(h)
        ttnn.deallocate(h)
        return top

    def greedy(self, x, rows):
        """Read the greedy token IDs for the first rows after their final RMSNorm."""
        import ttnn

        h = self._hidden_norm(x, self.final_norm)
        ids = self.greedy_normed(h, rows)
        ttnn.deallocate(h)
        return ids

    def _head_top1(self, h):
        if self.compact:
            return tied_top1(h, self.embedding)
        return super()._head_top1(h)

    def logits(self, x):
        """The final norm and softcapped vocabulary logits on device, for a load with a head."""
        import ttnn

        h = self._hidden_norm(x, self.final_norm)
        if self.compact or self.khead is not None:
            table = self.embedding if self.compact else self.khead.head.rows_t
            blocks = [part for _, part in table_logits(h, table)]
            y = blocks[0] if len(blocks) == 1 else ttnn.concat(blocks, dim=-1)
            if not self.compact and getattr(self.khead, "n_chips", 1) > 1:
                y_g = ops.all_gather(y, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(y)
                y = y_g
            if y.shape[-1] != self.cfg.vocab:
                y = ttnn.slice(y, [0, 0, 0, 0], [1, 1, y.shape[-2], self.cfg.vocab])
        else:
            y = ops.linear(h, self.head, ops.fidelity_for(self.export.head_format))
        cap = self.cfg.softcap
        return ttnn.multiply(ttnn.tanh(ttnn.multiply(y, 1.0 / cap)), cap) if cap else y

    def kv_source(self, i):
        return self.cfg.source(i)

    def decode_configs(self, users=1):
        """The decode heads' height-sharded layouts for `users` rows, per head_dim: one core per
        user, as in Qwen3. Made once per user count."""
        import ttnn

        if users in self._mcs:
            return self._mcs[users]
        c = self.cfg
        grid = ops.user_grid(self.device, users)

        def shard(rows, hd):
            return ttnn.create_sharded_memory_config(
                shape=(rows, hd),
                core_grid=grid,
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )

        out = {"users": users}
        for hd in {c.head_dim, c.global_head_dim}:
            out[hd] = {
                "heads": shard(TILE, hd),
                "sdpa_out": shard(math.ceil(c.heads / TILE) * TILE, hd),
            }
        self._mcs[users] = out
        return out

    # the per-layer inputs -----------------------------------------------------------------------

    def per_layer_inputs(self, ids, x0, rows=None, layers=None):
        """{layer: per-layer input [1, 1, n, ple_dim]} from the token ids and the scaled embedding
        x0 [1, 1, n, dim], for the loaded layers (or those in layers); {} without per-layer
        inputs."""
        if not self.cfg.ple_dim:
            return {}
        import ttnn

        c = self.cfg
        n = x0.shape[-2]
        out = {}
        for i in sorted(self.layers) if layers is None else layers:
            t = ttnn.embedding(ids, self.ple_tables[i], layout=ttnn.TILE_LAYOUT)
            m = t.shape[-2]
            t = ttnn.reshape(t, (1, 1, n, c.ple_dim), (1, 1, m, c.ple_dim))
            tok = ttnn.multiply(t, float(c.ple_dim) ** 0.5)
            ttnn.deallocate(t)
            pr = ops.rows(ops.linear(x0, self.ple_w[i], "hifi4"), n)
            pr2 = ttnn.multiply(pr, float(c.dim) ** -0.5)
            ttnn.deallocate(pr)
            pr = ops.rms_norm(pr2, self.ple_norm, c.eps)
            ttnn.deallocate(pr2)
            s = ttnn.add(pr, tok)
            ttnn.deallocate(pr)
            ttnn.deallocate(tok)
            out[i] = ttnn.multiply(s, 2.0**-0.5)
            ttnn.deallocate(s)
        return out

    def embed(self, ids, rows=None):
        """The scaled embedding [1, 1, n, dim]; the loaded layers' per-layer inputs, where the model
        has them, are made from the same ids and kept for the step's layers."""
        import ttnn

        x = Qwen3.embed(self, ids, rows)
        x0 = ttnn.multiply(x, float(self.cfg.dim) ** 0.5)
        ttnn.deallocate(x)
        self._ple = self.per_layer_inputs(ids, x0, rows)
        return x0

    def _layer_input(self, i, tokens, rows=None):
        if not self.cfg.ple_dim:
            return None
        import ttnn

        ids = self.ids(tokens)
        x = Qwen3.embed(self, ids, rows)
        x0 = ttnn.multiply(x, float(self.cfg.dim) ** 0.5)
        ttnn.deallocate(x)
        out = self.per_layer_inputs(ids, x0, rows, [i])[i]
        ttnn.deallocate(x0)
        return out

    # multimodal inputs & layers -----------------------------------------------------------------

    def _vision_sliding_mask(self, tokens):
        """[1, 1, T_pad, T_pad] bf16 TILE mask: AND(sliding_window, OR(causal, blockwise_vision))."""
        import ttnn

        n = len(tokens)
        n_pad = -(-n // TILE) * TILE
        img_id = self.export.config.get("image_token_id")
        vid_id = self.export.config.get("video_token_id")
        groups = []
        gid = -1
        in_vis = False
        for t in tokens:
            vis = (img_id is not None and t == img_id) or (vid_id is not None and t == vid_id)
            if vis and not in_vis:
                gid += 1
            groups.append(gid if vis else -1)
            in_vis = vis
        g = torch.tensor(groups, dtype=torch.int32)
        q_idx = torch.arange(n)[:, None]
        k_idx = torch.arange(n)[None, :]
        causal = k_idx <= q_idx
        blockwise = (g[:, None] >= 0) & (g[:, None] == g[None, :])
        in_win = k_idx > (q_idx - self.cfg.window)
        allowed = in_win & (causal | blockwise)
        mask = torch.full((1, 1, n_pad, n_pad), -1e9, dtype=torch.bfloat16)
        mask[0, 0, :n, :n] = torch.where(
            allowed,
            torch.tensor(0.0, dtype=torch.bfloat16),
            torch.tensor(-1e9, dtype=torch.bfloat16),
        )
        if n_pad > n:
            # Keep padded query rows finite in softmax without exposing padded keys to real queries.
            idx = torch.arange(n, n_pad)
            mask[0, 0, idx, idx] = 0.0
        return ttnn.from_torch(
            mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device
        )

    def multimodal_inputs(self, tokens, *, image=None, audio=None, observe=None):
        """Run vision and/or audio towers on device, splice into scaled text embeddings, and build
        per-layer inputs and optional sliding bidirectional vision mask."""
        import ttnn

        from .qwen3_vl import splice

        if image is not None:
            if self.vision_cfg is None:
                raise NotImplementedError("this Gemma 4 export has no vision tower")
            image.validate(self.export.config, tokens)
            if self.vision_tower is None:
                from .gemma4_vision import Gemma4VisionTower

                self.vision_tower = Gemma4VisionTower(self.export, self.device, self.vision_cfg)
        if audio is not None:
            if self.audio_cfg is None:
                raise NotImplementedError("this Gemma 4 export has no audio tower")
            audio.validate(self.export.config, tokens)
            if self.audio_tower is None:
                from .gemma4_audio import Gemma4AudioTower

                self.audio_tower = Gemma4AudioTower(self.export, self.device, self.audio_cfg)

        mm_ids = {
            self.export.config.get(k)
            for k in ("image_token_id", "audio_token_id", "video_token_id")
            if self.export.config.get(k) is not None
        }
        pad_id = self.cfg.pad_token_id
        llm_tokens = [pad_id if t in mm_ids else t for t in tokens]
        llm_ids = self.ids(llm_tokens)
        base = Qwen3.embed(self, llm_ids)
        x0 = ttnn.multiply(base, float(self.cfg.dim) ** 0.5)
        ttnn.deallocate(base)

        if image is not None:
            vis = self.vision_tower(image, observe)
            spliced = splice(x0, vis, image.start)
            ttnn.deallocate(x0)
            ttnn.deallocate(vis)
            x0 = spliced
        if audio is not None:
            aud = self.audio_tower(audio, observe)
            spliced = splice(x0, aud, audio.start)
            ttnn.deallocate(x0)
            ttnn.deallocate(aud)
            x0 = spliced

        if observe:
            observe("merged embeddings", x0)
        ple = self.per_layer_inputs(llm_ids, x0)
        ttnn.deallocate(llm_ids)
        sliding_mask = (
            self._vision_sliding_mask(tokens)
            if image is not None and self.cfg.bidirectional == "vision"
            else None
        )
        return x0, ple, sliding_mask

    def image_inputs(self, tokens, image, observe=None):
        """Convenience alias matching tensix-runner's VLM interface."""
        return self.multimodal_inputs(tokens, image=image, observe=observe)

    def prefill(self, tokens, *, image=None, audio=None):
        if image is None and audio is None:
            return super().prefill(tokens)
        import ttnn

        self.release_trace()
        x0, ple, sliding_mask = self.multimodal_inputs(tokens, image=image, audio=audio)
        self._ple = ple
        try:
            x = self.prefill_layers(x0, sliding_mask=sliding_mask)
        finally:
            if sliding_mask is not None:
                ttnn.deallocate(sliding_mask)
        last = len(tokens) - 1
        row = ttnn.slice(x, [0, 0, last, 0], [1, 1, last + 1, self.cfg.dim])
        picked = self.greedy(row, 1)[0]
        ttnn.deallocate(x)
        return picked

    def check_multimodal_prefill(self, i, x, ple, sliding_mask):
        """Layer i's prefill on explicit multimodal inputs (for gemma4_pcc)."""
        layer = self.layers[i]
        cos, sin = self.ropes[layer.type].prefill(0, x.shape[-2])
        mask = sliding_mask if layer.type == SLIDING else None
        return layer.prefill(x, cos, sin, ple, attn_mask=mask)

    def prefill_layers(self, x, n=None, *, sliding_mask=None):
        import ttnn

        T = x.shape[-2]
        rope = {k: r.prefill(0, T) for k, r in self.ropes.items()}
        for i in sorted(self.layers):
            layer = self.layers[i]
            mask = sliding_mask if layer.type == SLIDING else None
            x = layer.prefill(x, *rope[layer.type], self._ple.pop(i, None), attn_mask=mask)
        for kv in self.prefill_kv.values():
            for t in kv:
                ttnn.deallocate(t)
        self.prefill_kv.clear()
        return x

    @planned_decode
    def _decode_step(self, ids, cur, idx):
        """Single-user decode step; the four-chip 31B model takes the fused norm path."""
        if not getattr(self, "_tp4_dense_fuse", False):
            return super()._decode_step(ids, cur, idx)
        import ttnn

        l1 = ttnn.L1_MEMORY_CONFIG
        x0 = self.embed(ids, rows=1)
        mcs = self.decode_configs(1)
        rope = {
            k: (
                ttnn.unsqueeze_to_4D(
                    ttnn.embedding(idx, r.cos_rows, layout=ttnn.TILE_LAYOUT, memory_config=l1)
                ),
                ttnn.unsqueeze_to_4D(
                    ttnn.embedding(idx, r.sin_rows, layout=ttnn.TILE_LAYOUT, memory_config=l1)
                ),
            )
            for k, r in self.ropes.items()
        }
        ids_l = sorted(self.layers)
        h = ops.rows(self.layers[ids_l[0]]._norm(x0, "input_layernorm", l1), 1)
        x = ttnn.typecast(x0, ttnn.float32, memory_config=l1)
        ttnn.deallocate(x0)
        for k, i in enumerate(ids_l):
            next_w = (
                self.layers[ids_l[k + 1]].norms["input_layernorm"]
                if k + 1 < len(ids_l)
                else self.final_norm
            )
            x, h_next = self.layers[i].decode(
                x, *rope[self.layers[i].type], cur, mcs, None, h_in=h, next_norm=next_w
            )
            ttnn.deallocate(h)
            h = h_next
        for cos_t, sin_t in rope.values():
            ttnn.deallocate(cos_t)
            ttnn.deallocate(sin_t)
        ttnn.deallocate(x)
        top = self._head_top1(h)
        ttnn.deallocate(h)
        return top

    @planned_decode
    def _decode_layers(self, x, cur, idx, users=1):
        import ttnn

        mcs = self.decode_configs(users)
        if (
            users == 1
            and self.layers
            and all(getattr(self.layers[i], "attn_prep_k", None) is not None for i in self.layers)
        ):
            rope = {
                k: (
                    ttnn.unsqueeze_to_4D(ttnn.embedding(idx, r.cos_rows, layout=ttnn.TILE_LAYOUT)),
                    ttnn.unsqueeze_to_4D(ttnn.embedding(idx, r.sin_rows, layout=ttnn.TILE_LAYOUT)),
                )
                for k, r in self.ropes.items()
            }
        else:
            rope = {k: r.decode(idx, mcs[r.head_dim]["heads"]) for k, r in self.ropes.items()}
        for i in sorted(self.layers):
            layer = self.layers[i]
            x = layer.decode(x, *rope[layer.type], cur, mcs, self._ple.pop(i, None))
        return x

    # pcc's layer access -------------------------------------------------------------------------

    def check_prefill(self, i, x, tokens):
        layer = self.layers[i]
        ple = self._layer_input(i, tokens)
        cos, sin = self.ropes[layer.type].prefill(0, x.shape[-2])
        return layer.prefill(x, cos, sin, ple)

    @planned_decode
    def check_decode(self, i, x, token, p):
        layer = self.layers[i]
        ple = self._layer_input(i, [token], 1)
        cur, idx = self.position(p)
        rope = self.ropes[layer.type]
        cos, sin = rope.decode(idx, self.mcs[rope.head_dim]["heads"])
        return layer.decode(x, cos, sin, cur, self.mcs, ple)

    def per_layer_input(self, i, tokens):
        """Layer i's per-layer input rows [n, ple_dim] for tokens, read back (for pcc); None without
        per-layer inputs."""
        t = self._layer_input(i, tokens)
        if t is None:
            return None
        import ttnn

        out = ttnn.to_torch(t).float().reshape(-1, self.cfg.ple_dim)[: len(tokens)]
        ttnn.deallocate(t)
        return out

    def decode_ring(self, first_token, start_pos, steps, *, stop=(), on_token=None, ring_rows=None):
        """Decode up to `steps` tokens using `ple.tok_ring` when provided by tensix-kernels
        (allocating a persistent device history ring alongside pos, pos_u and tok), falling back
        cleanly to eager decode otherwise."""
        if steps <= 0:
            return []
        tok_ring = _tok_ring_module()
        if tok_ring is None:
            out = []
            tok, pos = first_token, start_pos
            for _ in range(steps):
                tok = self.decode(tok, pos)
                pos += 1
                out.append(tok)
                if on_token is not None:
                    on_token(tok)
                if tok in stop:
                    break
            return out

        import ttnn

        rows = self.ring_rows if ring_rows is None else ring_rows
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
            raise ValueError(f"ring_rows must be a positive integer, got {rows!r}")
        hist = tok_ring.history(self.device, rows)
        pos, pos_u = self.position(start_pos)
        tok = self.ids([first_token])
        limit = start_pos + steps
        out = []
        try:
            cur_pos = start_pos
            remaining = steps
            while remaining > 0:
                chunk = min(remaining, rows)
                chunk_start = cur_pos
                for _ in range(chunk):
                    picked = self._decode_step(tok, pos, pos_u)
                    tok_ring.advance(pos, pos_u, tok, hist, limit, pick=picked)
                    if getattr(self, "khead", None) is None:
                        ttnn.deallocate(picked)
                history = ttnn.to_torch(hist).reshape(rows, 8)
                for j in range(chunk):
                    token_id = int(history[(chunk_start + j + 1) % rows, 0])
                    out.append(token_id)
                    if on_token is not None:
                        on_token(token_id)
                    if token_id in stop:
                        return out
                cur_pos += chunk
                remaining -= chunk
            return out
        finally:
            for tensor in (hist, pos, pos_u, tok):
                ttnn.deallocate(tensor)
