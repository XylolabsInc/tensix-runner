# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Muse Glimmer text decoder (Muse-Glimmer-30B and Muse-Glimmer-1.5-30B) on Tensix.

Dense 52-layer transformer with 3:1 sliding-window attention (RoPE) and full attention (NoPE),
weightless Q/K RMSNorm with scalar query scaling (folded into SDPA scale in FP32), sigmoid-gated
attention output, centered pre/post RMSNorms (1 + w) with separate post-norm epsilon, SwiGLU MLP,
weightless-normed token embeddings, standard final RMSNorm, and softcapped LM head logits."""

import inspect
import math
import os
from contextlib import ExitStack

import torch

from .. import kernels, ops, tp4_dense
from ..device import planned_decode
from ..export import ExportError
from ..kv import PagedKV
from ..rope import HfRope
from .qwen3 import TILE, Qwen3

SLIDING, FULL = "sliding_attention", "full_attention"


class Config:
    """Muse Glimmer text decoder configuration."""

    def __init__(self, tc):
        self.dim = tc["hidden_size"]
        self.intermediate = tc["intermediate_size"]
        self.layers = tc["num_hidden_layers"]
        self.types = list(tc["layer_types"])
        self.heads = tc["num_attention_heads"]
        self.kv_heads = tc["num_key_value_heads"]
        self.head_dim = tc.get("head_dim") or (self.dim // self.heads)
        self.eps = float(tc["rms_norm_eps"])
        self.post_norm_eps = float(tc.get("post_norm_eps", self.eps))
        self.vocab = tc["vocab_size"]
        self.window = tc["sliding_window"]
        self.qk_scale_factor = float(tc.get("qk_scale_factor", 1.0))
        self.output_multiplier = float(tc.get("output_multiplier", 1.0))
        self.softcap = tc.get("final_logit_softcapping")
        self.pad_id = int(tc.get("pad_token_id") or 0)
        self.max_positions = tc.get("max_position_embeddings")
        self.residual_multiplier = 1.0
        self.attention_scale = self.qk_scale_factor / math.sqrt(self.head_dim)
        self.qk_norm = True
        self.phi4 = False

        for key, ok in (
            ("attention_bias", False),
            ("hidden_activation", "silu"),
        ):
            if tc.get(key, ok) != ok:
                raise NotImplementedError(f"Muse Glimmer with {key} = {tc[key]!r}")
        if len(self.types) != self.layers:
            raise ExportError("layer_types must name each Muse Glimmer decoder layer")
        for kind in set(self.types):
            if kind not in (SLIDING, FULL):
                raise NotImplementedError(f"Muse Glimmer attention kind {kind!r}")

        rope = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        if rope.get("rope_type", rope.get("type", "default")) != "default":
            raise NotImplementedError(f"Muse Glimmer RoPE type {rope!r}")
        self.theta = float(rope.get("rope_theta", tc.get("rope_theta", 500000.0)))

        raw_thetas = tc.get("layer_rope_theta")
        if raw_thetas is None:
            self.layer_rope_theta = [self.theta if t == SLIDING else 0.0 for t in self.types]
        else:
            if len(raw_thetas) != self.layers:
                raise ExportError("layer_rope_theta must match num_hidden_layers")
            self.layer_rope_theta = [float(v) for v in raw_thetas]
            nonzero = {v for v in self.layer_rope_theta if v != 0.0}
            if len(nonzero) > 1:
                raise NotImplementedError(
                    f"Muse Glimmer with multiple nonzero RoPE thetas {sorted(nonzero)}"
                )
            if nonzero:
                self.theta = next(iter(nonzero))

        if any(d <= 0 or d % TILE for d in (self.dim, self.intermediate, self.head_dim)):
            raise NotImplementedError("Muse Glimmer widths must be positive multiples of 32")


def _local_linear(x, w, fmt, mc=None):
    """Run a column-sharded fast_linear weight locally without all_gather."""
    import ttnn

    return w(x, ops.fidelity_for(fmt), mc or ttnn.DRAM_MEMORY_CONFIG)


class MuseGlimmerLayer:
    """One Muse Glimmer decoder block (sliding-window RoPE or full-attention NoPE)."""

    def __init__(self, model, i):
        ex, dev, c = model.export, model.device, model.cfg
        self.model, self.i = model, i
        p = f"{ex.prefix}layers.{i}."
        self.kind = c.types[i]
        self.window = c.window if self.kind == SLIDING else None
        self.use_rope = c.layer_rope_theta[i] != 0.0

        def fmt(proj):
            return ex.formats[(i, proj)]

        d = c.head_dim
        tp_cand = model.tp_chips
        plan = (
            ops.tp_head_plan(c.heads, c.kv_heads, d, tp_cand)
            if (tp_cand > 1 and os.environ.get("TENSIX_MESH_HEAD_SHARD", "1") != "0")
            else None
        )
        tp = self.tp = tp_cand if plan is not None else 1
        if plan is not None:
            self.local_heads, self.local_kv_heads, self._kv_slices = plan
        else:
            self.local_heads, self.local_kv_heads, self._kv_slices = c.heads, c.kv_heads, None
        self.head_sharded = tp > 1

        qkv_names = (
            "self_attn.q_proj",
            "self_attn.gate_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
        )
        fmts = [fmt(n) for n in qkv_names]
        self.qkv_fmt = fmts[0]
        self.qkv_fmts = tuple(fmts)
        self.o_fmt = fmt("self_attn.o_proj")

        q_w = ex.get(f"{p}self_attn.q_proj.weight")
        gate_w = ex.get(f"{p}self_attn.gate_proj.weight")
        k_w = ex.get(f"{p}self_attn.k_proj.weight")
        v_w = ex.get(f"{p}self_attn.v_proj.weight")

        self.attn_prep_k = None
        self.wqkv_fused = None
        self.wqkv = self.wgate = None
        if (
            kernels.enabled()
            and len(set(fmts)) == 1
            and 1 <= self.local_heads <= TILE
            and 1 <= self.local_kv_heads <= TILE
            and d % (2 * TILE) == 0
        ):
            try:
                from attention import prep as _aprep
            except ImportError:
                _aprep = None
            if (
                _aprep is not None
                and hasattr(_aprep, "attention_prep")
                and hasattr(_aprep, "gated_join")
            ):
                self.attn_prep_k = _aprep

        if self.attn_prep_k is not None:
            if tp > 1:
                lq = self.local_heads * d
                k_ch = [k_w[s0 * d : s1 * d] for s0, s1 in self._kv_slices]
                v_ch = [v_w[s0 * d : s1 * d] for s0, s1 in self._kv_slices]
                fused_w = torch.cat(
                    [
                        torch.cat(
                            [
                                q_w[r * lq : (r + 1) * lq],
                                gate_w[r * lq : (r + 1) * lq],
                                k_ch[r],
                                v_ch[r],
                            ],
                            dim=0,
                        )
                        for r in range(tp)
                    ],
                    dim=0,
                ).contiguous()
                self.wqkv_fused = ops.matrix(dev, fused_w, self.qkv_fmt, mesh_axis="col")
            else:
                self.wqkv_fused = ops.matrix(
                    dev, torch.cat([q_w, gate_w, k_w, v_w], dim=0), self.qkv_fmt
                )
        else:
            if tp > 1:
                # Without attention_prep, keep attention replicated on stock TT-NN.
                self.tp = 1
                self.head_sharded = False
                self.local_heads, self.local_kv_heads, self._kv_slices = c.heads, c.kv_heads, None
                tp = 1
            if len({fmts[0], fmts[2], fmts[3]}) == 1:
                self.wqkv = ops.matrix(dev, torch.cat([q_w, k_w, v_w], dim=0), fmts[0])
            else:
                self.wqkv = tuple(
                    ops.matrix(dev, w, f)
                    for w, f in ((q_w, fmts[0]), (k_w, fmts[2]), (v_w, fmts[3]))
                )
            self.wgate = ops.matrix(dev, gate_w, fmts[1])

        self.wo = ops.matrix(
            dev,
            ex.get(f"{p}self_attn.o_proj.weight"),
            self.o_fmt,
            **({"mesh_axis": "row"} if tp > 1 else {}),
        )

        # Centered RMSNorms (weight + 1.0): pre-norms use rms_norm_eps, post-norms use post_norm_eps.
        self.in_norm = ops.norm_weight(dev, ex.get(f"{p}input_layernorm.weight"), 1.0)
        self.post_attn_norm = ops.norm_weight(
            dev, ex.get(f"{p}post_attention_layernorm.weight"), 1.0
        )
        self.pre_ffn_norm = ops.norm_weight(
            dev, ex.get(f"{p}pre_feedforward_layernorm.weight"), 1.0
        )
        self.post_ffn_norm = ops.norm_weight(
            dev, ex.get(f"{p}post_feedforward_layernorm.weight"), 1.0
        )

        self.mlp = ops.SwiGLU(
            dev,
            ex.get(f"{p}mlp.gate_proj.weight"),
            ex.get(f"{p}mlp.up_proj.weight"),
            ex.get(f"{p}mlp.down_proj.weight"),
            [fmt(f"mlp.{n}_proj") for n in ("gate", "up", "down")],
        )
        self.kv = PagedKV(dev, self.local_kv_heads, d, model.max_seq)

    def _qkv_stock(self, h, mc=None):
        import ttnn

        if isinstance(self.wqkv, tuple):
            parts = [
                ops.linear(h, w, ops.fidelity_for(f), mc)
                for w, f in zip(
                    self.wqkv, (self.qkv_fmts[0], self.qkv_fmts[2], self.qkv_fmts[3]), strict=True
                )
            ]
            kw = {"memory_config": mc} if mc is not None else {}
            out = ttnn.concat(parts, dim=3, **kw)
            for t in parts:
                ttnn.deallocate(t)
            return out
        return ops.linear(h, self.wqkv, ops.fidelity_for(self.qkv_fmts[0]), mc)

    def _head_norm(self, x, decode):
        import ttnn

        eps = self.model.cfg.eps
        if not decode:
            return ops.rms_norm(x, None, eps)
        mc = x.memory_config()
        y = ops.rms_norm(
            ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG), None, eps, ttnn.L1_MEMORY_CONFIG
        )
        return ttnn.to_memory_config(y, mc)

    def _rest(self, x, o, *, n):
        """o_proj -> post_attention_layernorm + residual -> pre_ffn_norm -> SwiGLU -> post_ffn_norm + residual."""
        import ttnn

        c = self.model.cfg
        fr = kernels.fast_rmsnorm_mod() if (n == 1 and kernels.enabled()) else None
        if fr is not None:
            res_mc = ttnn.L1_MEMORY_CONFIG
            use_dccl = (
                hasattr(fr, "reduce2_rmsnorm")
                and getattr(self.wo, "mesh_split", False)
                and getattr(self.wo, "mesh_axis", "col") == "row"
                and getattr(self.wo, "_fast", None) is not None
                and int(self.wo._fast.get("mesh_chips", 0)) == 2
                and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
            )
            use_1c_dense = (
                not use_dccl
                and hasattr(fr, "dense_rmsnorm")
                and not getattr(self.wo, "mesh_split", False)
                and getattr(self.wo, "_fast", None) is not None
                and os.environ.get("TENSIX_1C_DENSE_NORM", "1") != "0"
            )
            if use_dccl:
                y_part = ops.linear(
                    o,
                    self.wo,
                    ops.fidelity_for(self.o_fmt),
                    ttnn.L1_MEMORY_CONFIG,
                    reduce=False,
                    dense_out=True,
                )
                ttnn.deallocate(o)
                y_all = ttnn.all_gather(
                    y_part, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG, **ops._ccl_kwargs(ttnn)
                )
                ttnn.deallocate(y_part)
                s = fr.reduce2_rmsnorm(
                    y_all, self.post_attn_norm, c.post_norm_eps, residual=x, memory_config=res_mc
                )
                ttnn.deallocate(y_all)
                ttnn.deallocate(x)
            elif use_1c_dense:
                y_d = ops.linear(
                    o, self.wo, ops.fidelity_for(self.o_fmt), ttnn.L1_MEMORY_CONFIG, dense_out=True
                )
                ttnn.deallocate(o)
                s = fr.dense_rmsnorm(
                    y_d, self.post_attn_norm, c.post_norm_eps, residual=x, memory_config=res_mc
                )
                ttnn.deallocate(y_d)
                ttnn.deallocate(x)
            else:
                y = ops.rows(
                    ops.linear(o, self.wo, ops.fidelity_for(self.o_fmt), ttnn.L1_MEMORY_CONFIG), n
                )
                ttnn.deallocate(o)
                s = fr.rms_norm(
                    y, self.post_attn_norm, c.post_norm_eps, memory_config=res_mc, residual=x
                )
                ttnn.deallocate(y)
                ttnn.deallocate(x)

            h = fr.rms_norm(s, self.pre_ffn_norm, c.eps, memory_config=ttnn.L1_MEMORY_CONFIG)
            use_ff_dccl = (
                hasattr(fr, "reduce2_rmsnorm")
                and getattr(self.mlp.down, "mesh_split", False)
                and getattr(self.mlp.down, "mesh_axis", "col") == "row"
                and getattr(self.mlp.down, "_fast", None) is not None
                and int(self.mlp.down._fast.get("mesh_chips", 0)) == 2
                and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
            )
            use_ff_1c_dense = (
                not use_ff_dccl
                and hasattr(fr, "dense_rmsnorm")
                and not getattr(self.mlp.down, "mesh_split", False)
                and getattr(self.mlp.down, "_fast", None) is not None
                and os.environ.get("TENSIX_1C_DENSE_NORM", "1") != "0"
            )
            if use_ff_dccl:
                m_part = self.mlp(h, mc=ttnn.L1_MEMORY_CONFIG, reduce=False, dense_out=True)
                ttnn.deallocate(h)
                m_all = ttnn.all_gather(
                    m_part, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG, **ops._ccl_kwargs(ttnn)
                )
                ttnn.deallocate(m_part)
                out = fr.reduce2_rmsnorm(
                    m_all, self.post_ffn_norm, c.post_norm_eps, residual=s, memory_config=res_mc
                )
                ttnn.deallocate(m_all)
                ttnn.deallocate(s)
                return out
            if use_ff_1c_dense:
                m_d = self.mlp(h, mc=ttnn.L1_MEMORY_CONFIG, dense_out=True)
                ttnn.deallocate(h)
                out = fr.dense_rmsnorm(
                    m_d, self.post_ffn_norm, c.post_norm_eps, residual=s, memory_config=res_mc
                )
                ttnn.deallocate(m_d)
                ttnn.deallocate(s)
                return out
            m = ops.rows(self.mlp(h, mc=ttnn.L1_MEMORY_CONFIG), n)
            ttnn.deallocate(h)
            out = fr.rms_norm(
                m, self.post_ffn_norm, c.post_norm_eps, memory_config=res_mc, residual=s
            )
            ttnn.deallocate(m)
            ttnn.deallocate(s)
            return out

        y = ops.rows(ops.linear(o, self.wo, ops.fidelity_for(self.o_fmt)), n)
        ttnn.deallocate(o)
        yn = ops.rms_norm(y, self.post_attn_norm, c.post_norm_eps)
        ttnn.deallocate(y)
        s = ttnn.add(x, yn)
        ttnn.deallocate(x)
        ttnn.deallocate(yn)
        h = ops.rms_norm(s, self.pre_ffn_norm, c.eps)
        m = ops.rows(self.mlp(h), n)
        ttnn.deallocate(h)
        mn = ops.rms_norm(m, self.post_ffn_norm, c.post_norm_eps)
        ttnn.deallocate(m)
        out = ttnn.add(s, mn)
        ttnn.deallocate(s)
        ttnn.deallocate(mn)
        return out

    def _rest_tp4(self, x, o, next_norm, tp4):
        import ttnn

        c = self.model.cfg
        l1 = ttnn.L1_MEMORY_CONFIG
        gather = dict(tp4.plan.gather)
        norm = tp4.norm.reduce4_post_pre_rmsnorm
        part = ops.linear(
            o, self.wo, ops.fidelity_for(self.o_fmt), l1, reduce=False, dense_out=True
        )
        ttnn.deallocate(o)
        gathered = ttnn.all_gather(part, dim=3, memory_config=l1, **gather)
        s, h = norm(
            gathered, x, self.post_attn_norm_dense, c.post_norm_eps, self.pre_ffn_norm, c.eps
        )
        for buffer in (part, gathered, x):
            ttnn.deallocate(buffer)

        part = self.mlp(h, mc=l1, reduce=False, dense_out=True)
        ttnn.deallocate(h)
        gathered = ttnn.all_gather(part, dim=3, memory_config=l1, **gather)
        out_x, h_next = norm(
            gathered,
            s,
            self.post_ffn_norm_dense,
            c.post_norm_eps,
            next_norm,
            c.eps,
        )
        for buffer in (part, gathered, s):
            ttnn.deallocate(buffer)
        return out_x, h_next

    def prefill(self, x, cos, sin):
        """Prefill [1, 1, T, dim] from position 0 and populate this layer's KV cache."""
        import ttnn

        c = self.model.cfg
        n = x.shape[-2]
        h = ops.rms_norm(x, self.in_norm, c.eps)
        gate_fused = None
        if self.wqkv_fused is not None:
            qd = self.local_heads * c.head_dim
            kvd = self.local_kv_heads * c.head_dim
            raw = (
                _local_linear(h, self.wqkv_fused, self.qkv_fmt)
                if self.tp > 1
                else ops.linear(h, self.wqkv_fused, ops.fidelity_for(self.qkv_fmt))
            )
            q_part = ttnn.slice(raw, [0, 0, 0, 0], [1, 1, n, qd])
            gate_fused = ttnn.slice(raw, [0, 0, 0, qd], [1, 1, n, 2 * qd])
            kv_part = ttnn.slice(raw, [0, 0, 0, 2 * qd], [1, 1, n, 2 * qd + 2 * kvd])
            ttnn.deallocate(raw)
            qkv = ttnn.concat([q_part, kv_part], dim=3)
            ttnn.deallocate(q_part)
            ttnn.deallocate(kv_part)
        else:
            qkv = self._qkv_stock(h)

        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=self.local_heads,
            num_kv_heads=self.local_kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(qkv)
        q = self._head_norm(q, False)
        k = self._head_norm(k, False)
        if self.use_rope:
            q = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=False)
            k = ttnn.experimental.rotary_embedding_hf(k, cos, sin, is_decode_mode=False)
        self.kv.fill(k, v)
        a = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=c.attention_scale,
            compute_kernel_config=ops.compute_config("hifi4"),
            program_config=ops.sdpa_config(self.model.device),
            **({"sliding_window_size": self.window} if self.window is not None else {}),
        )
        for t in (q, k, v):
            ttnn.deallocate(t)
        o = ttnn.experimental.nlp_concat_heads(a, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(a)
        if gate_fused is None:
            gate_fused = ops.linear(h, self.wgate, ops.fidelity_for(self.qkv_fmts[1]))
        ttnn.deallocate(h)
        gated = ttnn.multiply(gate_fused, o, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
        ttnn.deallocate(gate_fused)
        ttnn.deallocate(o)
        return self._rest(x, gated, n=n)

    def decode(self, x, cos, sin, pos, mcs, *, h_in=None, next_norm=None, tp4=None):
        """Decode [1, 1, users, dim] at device position pos."""
        import ttnn

        c = self.model.cfg
        users = mcs["users"]
        use_l1 = users == 1 and isinstance(self.wqkv_fused, kernels.Weight)
        if h_in is not None:
            h = h_in
        else:
            h = ops.rows(
                ops.rms_norm(x, self.in_norm, c.eps, ttnn.L1_MEMORY_CONFIG if use_l1 else None),
                users,
            )
        if self.attn_prep_k is not None and users == 1:
            raw = (
                _local_linear(h, self.wqkv_fused, self.qkv_fmt, ttnn.L1_MEMORY_CONFIG)
                if self.tp > 1
                else ops.linear(
                    h, self.wqkv_fused, ops.fidelity_for(self.qkv_fmt), ttnn.L1_MEMORY_CONFIG
                )
            )
            if h_in is None:
                ttnn.deallocate(h)
            if self.use_rope:
                cos_i = (
                    ttnn.sharded_to_interleaved(cos, ttnn.L1_MEMORY_CONFIG)
                    if cos.memory_config().is_sharded()
                    else cos
                )
                sin_i = (
                    ttnn.sharded_to_interleaved(sin, ttnn.L1_MEMORY_CONFIG)
                    if sin.memory_config().is_sharded()
                    else sin
                )
            else:
                cos_i, sin_i = self.model.nope_cos, self.model.nope_sin
            raw1 = ops.rows(raw, 1)
            skip_gate = getattr(self, "_attn_prep_gate_out", None)
            if skip_gate is None:
                skip_gate = (
                    "gate_out" in inspect.signature(self.attn_prep_k.attention_prep).parameters
                )
                self._attn_prep_gate_out = skip_gate
            prep_kw = {"gate_out": False} if skip_gate else {}
            gate_plan = "none" if skip_gate else "blocked"
            hpc = kernels.attn_hpc(
                raw.device(), self.local_heads, self.local_kv_heads, c.head_dim, gate=gate_plan
            )
            cs = kernels.attn_col_split(
                raw.device(),
                self.local_heads,
                self.local_kv_heads,
                c.head_dim,
                rotary_dim=c.head_dim,
                hpc=hpc,
                gate=gate_plan,
            )
            q_dram, _, _, gate_t = self.attn_prep_k.attention_prep(
                raw1,
                cos_i,
                sin_i,
                self.model.qk_ones_tile,
                self.model.qk_ones_tile,
                heads=self.local_heads,
                kv_heads=self.local_kv_heads,
                head_dim=c.head_dim,
                rotary_dim=c.head_dim,
                gate="blocked",
                eps=c.eps,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache={"k": self.kv.k, "v": self.kv.v, "pos": pos, "page_table": self.kv.table(1)},
                heads_per_core=hpc,
                col_split=cs,
                **prep_kw,
            )
            if not skip_gate:
                ttnn.deallocate(raw)
            if self.use_rope and cos_i is not cos:
                ttnn.deallocate(cos_i)
            if self.use_rope and sin_i is not sin:
                ttnn.deallocate(sin_i)
            a = self.kv.attend(
                q_dram, pos, c.attention_scale, ops.compute_config("hifi4"), 1, self.window
            )
            ttnn.deallocate(q_dram)
            o_mc = (
                ttnn.L1_MEMORY_CONFIG
                if isinstance(self.wo, kernels.Weight)
                else ttnn.DRAM_MEMORY_CONFIG
            )
            y = self.attn_prep_k.gated_join(
                a,
                raw1 if skip_gate else gate_t,
                heads=self.local_heads,
                head_dim=c.head_dim,
                gate_mode="vector",
                gate_offset=self.local_heads * (c.head_dim // TILE) if skip_gate else 0,
                memory_config=o_mc,
            )
            ttnn.deallocate(a)
            ttnn.deallocate(raw if skip_gate else gate_t)
            if tp4 is not None:
                return self._rest_tp4(x, y, next_norm, tp4)
            return self._rest(x, y, n=1)

        qkv = self._qkv_stock(h, ttnn.L1_MEMORY_CONFIG)
        g = ops.linear(h, self.wgate, ops.fidelity_for(self.qkv_fmts[1]), ttnn.L1_MEMORY_CONFIG)
        if h_in is None:
            ttnn.deallocate(h)
        w = qkv.shape[-1]
        qkv = ttnn.reshape(qkv, (1, 1, users, w), (1, 1, TILE, w))
        q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
            qkv,
            num_heads=self.local_heads,
            num_kv_heads=self.local_kv_heads,
            memory_config=mcs["heads"],
        )
        ttnn.deallocate(qkv)
        q = self._head_norm(q, True)
        k = self._head_norm(k, True)
        if self.use_rope:
            q = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=True)
            k = ttnn.experimental.rotary_embedding_hf(k, cos, sin, is_decode_mode=True)
        self.kv.update(k, v, pos, users)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        a = self.kv.attend(
            q, pos, c.attention_scale, ops.compute_config("hifi4"), users, self.window
        )
        ttnn.deallocate(q)
        a = ttnn.to_memory_config(a, mcs["sdpa_out"])
        o = ttnn.experimental.nlp_concat_heads_decode(a, num_heads=self.local_heads)
        ttnn.deallocate(a)
        o_mc = (
            ttnn.L1_MEMORY_CONFIG
            if (users == 1 and isinstance(self.wo, kernels.Weight))
            else ttnn.DRAM_MEMORY_CONFIG
        )
        o = ops.rows(ttnn.to_memory_config(o, o_mc), users)
        g = ops.rows(ttnn.to_memory_config(g, o_mc), users)
        gated = ttnn.multiply(
            g, o, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID], memory_config=o_mc
        )
        ttnn.deallocate(g)
        ttnn.deallocate(o)
        return self._rest(x, gated, n=users)


class MuseGlimmer(Qwen3):
    """Muse Glimmer text decoder (Muse-Glimmer-30B / 1.5-30B); same interface as Qwen3."""

    _layer_type = MuseGlimmerLayer
    _trace_history_rows = 32

    def __init__(
        self,
        export,
        device,
        max_seq=1024,
        layers=None,
        head=True,
        trace=False,
    ):
        import ttnn

        from ..device import chips

        c = Config(export.text_config)
        assert max_seq % TILE == 0
        self.n_chips = chips(device)
        self.tp_chips = (
            self.n_chips
            if (
                self.n_chips > 1
                and kernels.enabled()
                and os.environ.get("TENSIX_MESH_HEAD_SHARD", "1") != "0"
            )
            else 1
        )
        # Constant unit-weight tile for weightless Q/K RMSNorm and identity RoPE for NoPE layers.
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.qk_ones_tile = ttnn.as_tensor(
            torch.ones((1, 1, 1, c.head_dim), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )
        self.nope_cos = ttnn.as_tensor(
            torch.ones((1, 1, 1, c.head_dim), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )
        self.nope_sin = ttnn.as_tensor(
            torch.zeros((1, 1, 1, c.head_dim), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )
        self._load(export, device, max_seq, layers, head, trace, c)
        tp4_dense.admit(self, "muse_glimmer", post_pre=True)

    def close(self):
        """Release the mesh if this model was admitted for dense TP4."""
        tp4_dense.close(self)

    decode = tp4_dense.decode(Qwen3.decode)
    decode_traced = tp4_dense.decode(Qwen3.decode_traced)
    release_trace = tp4_dense.release_trace

    def prefill(self, tokens, *, slot=0):
        if not tp4_dense.admitted(self):
            return super().prefill(tokens, slot=slot)
        if not 1 <= len(tokens) <= self.max_seq:
            raise ValueError("prompt must contain 1..max_seq tokens")
        self._check_slot(slot)
        with tp4_dense.request(self, "prefill"):
            self._tp4_stock_request = False
            return super().prefill(tokens, slot=slot)

    def decode_batch(self, tokens, positions, slots=None):
        if tp4_dense.admitted(self):
            self._validate_batch_args(tokens, positions, slots)
            tp4_dense.stock_request(self)
        return super().decode_batch(tokens, positions, slots)

    def decode_batch_traced(self, tokens, positions, slots=None):
        if tp4_dense.admitted(self):
            self._validate_batch_args(tokens, positions, slots)
            tp4_dense.stock_request(self)
        return super().decode_batch_traced(tokens, positions, slots)

    def _load_rope(self, inv, *, amplitude=None):
        c = self.cfg
        return HfRope(self.device, c.head_dim, self.max_seq, c.theta)

    def _load_head(self):
        from ..device import chips

        ex, dev = self.export, self.device
        n_chips = chips(dev)
        if (
            kernels.enabled()
            and n_chips > 1
            and os.environ.get("TENSIX_MESH_FAST_HEAD", "1") != "0"
        ):
            w = ex.get(ex.head_name)
            align = n_chips * TILE
            if w.shape[-1] % TILE == 0 and w.shape[0] % TILE == 0:
                rem = w.shape[0] % align
                if rem:
                    pad = align - rem
                    # Repeat whole leading tiles so BFP4 scan blocks and BF16 rescore dot products
                    # match real tokens 0..pad-1 bit-for-bit; merge_shard_picks / tok_merge_advance
                    # break ties by lowest global ID, so padded IDs >= vocab can never win argmax.
                    w = torch.cat([w, w[:pad]], dim=0).contiguous()
                try:
                    return None, kernels.FastHead(dev, w, None, fmt=ex.head_format)
                except (ImportError, ValueError, RuntimeError):
                    pass
        return super()._load_head()

    def _dense_tp4_layers(self):
        if (
            getattr(self, "n_chips", 1) != 4
            or not kernels.enabled()
            or not self.layers
            or getattr(self, "final_norm", None) is None
            or not isinstance(self.rope, HfRope)
            or getattr(self.rope, "fp32", False)
        ):
            return False
        frn = kernels.fast_rmsnorm_mod()
        if frn is None or not hasattr(frn, "reduce4_post_pre_rmsnorm"):
            return False
        for layer in self.layers.values():
            if type(layer) is not MuseGlimmerLayer:
                return False
            if (
                layer.attn_prep_k is None
                or getattr(layer, "tp", 1) != 4
                or not isinstance(layer.wo, kernels.Weight)
                or not getattr(layer.wo, "mesh_split", False)
                or getattr(layer.wo, "_fast", None) is None
                or getattr(layer.wo, "mesh_axis", "col") != "row"
                or int(layer.wo._fast.get("mesh_chips", 0)) != 4
                or getattr(layer.mlp, "_glu_weight", None) is None
                or not isinstance(layer.mlp.down, kernels.Weight)
                or not getattr(layer.mlp.down, "mesh_split", False)
                or getattr(layer.mlp.down, "_fast", None) is None
                or getattr(layer.mlp.down, "mesh_axis", "col") != "row"
                or int(layer.mlp.down._fast.get("mesh_chips", 0)) != 4
            ):
                return False
        return True

    def _pack_tp4_weights(self, norm):
        ex = self.export
        for i, layer in self.layers.items():
            p = f"{ex.prefix}layers.{i}."
            layer.post_attn_norm_dense = norm.pack_dense_norm_weight(
                self.device,
                ex.get(p + "post_attention_layernorm.weight"),
                offset=1.0,
            )
            layer.post_ffn_norm_dense = norm.pack_dense_norm_weight(
                self.device,
                ex.get(p + "post_feedforward_layernorm.weight"),
                offset=1.0,
            )

    def _drop_tp4_weights(self):
        import ttnn

        with ExitStack() as buffers:
            for layer in self.layers.values():
                for name in ("post_attn_norm_dense", "post_ffn_norm_dense"):
                    if (weight := getattr(layer, name, None)) is not None:
                        delattr(layer, name)
                        buffers.callback(tp4_dense._free, ttnn, weight)

    @planned_decode
    def _decode_step(self, ids, cur, idx):
        """Decode a token with the admitted TP4 path or the stock path."""
        import ttnn

        tp4 = tp4_dense.selected(self)
        if tp4 is None:
            return super()._decode_step(ids, cur, idx)
        l1 = ttnn.L1_MEMORY_CONFIG
        x = self.embed(ids, rows=1)
        mcs = self.decode_configs(1)
        cos = ttnn.unsqueeze_to_4D(
            ttnn.embedding(idx, self.rope.cos_rows, layout=ttnn.TILE_LAYOUT, memory_config=l1)
        )
        sin = ttnn.unsqueeze_to_4D(
            ttnn.embedding(idx, self.rope.sin_rows, layout=ttnn.TILE_LAYOUT, memory_config=l1)
        )
        ids_l = sorted(self.layers)
        h = ops.rows(ops.rms_norm(x, self.layers[ids_l[0]].in_norm, self.cfg.eps, mc=l1), 1)
        for k, i in enumerate(ids_l):
            next_w = self.layers[ids_l[k + 1]].in_norm if k + 1 < len(ids_l) else self.final_norm
            x, h_next = self.layers[i].decode(
                x, cos, sin, cur, mcs, h_in=h, next_norm=next_w, tp4=tp4
            )
            ttnn.deallocate(h)
            h = h_next
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
        ttnn.deallocate(x)
        top = self._head_top1(h)
        ttnn.deallocate(h)
        return top

    def embed(self, ids, rows=None, *, multiplier=1.0):
        """MuseGlimmerTextNormedEmbedding: token lookup followed by weightless RMSNorm."""
        import ttnn

        mc = ttnn.L1_MEMORY_CONFIG if (rows == 1 and kernels.enabled()) else None
        x = super().embed(ids, rows=rows, multiplier=multiplier, mc=mc)
        out = ops.rms_norm(x, None, self.cfg.eps, mc)
        ttnn.deallocate(x)
        return out
