# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3.5 with Gated DeltaNet and gated attention layers.

The dense Qwen3.5 models use SwiGLU. The qwen3_5_moe and qwen3_5_moe_text exports use routed
experts and a sigmoid-gated shared expert. Load Qwen3.6-35B-A3B from bfp4 or Ornith-1.5-35B-A3B
from text-bfp4 with --kernels PATH or TENSIX_KERNELS pointing to tensix-kernels. For the worker,
set TENSIX_KERNELS and request kernels=true. Both exports support eager text inference.

Gated attention: q_proj's rows hold each head's q and its output gate in turn; at load they are
split by whole heads into q and gate matrices (exact). Only the first quarter of each head
(rotary_dim) is rotated, with HF's rotate_half inside it; q's and k's channels are permuted at load
by whole tiles so that those pairs sit where rotate_half over the full head pairs them, and the
other channels get cos 1 and sin 0 (a dot product of q and k is unchanged by permuting both). The
attention output is scaled by sigmoid(gate) before o_proj. Norms scale by 1 + w.

Gated DeltaNet: in_proj_qkv and in_proj_z as one matrix, a depthwise causal conv of 4 taps with
SiLU on q|k|v, then ttnn's chunked Gated Delta Rule (prefill) or its fused recurrent step (decode)
on a per-layer fp32 state, then RMSNorm per value head gated by silu(z), and out_proj. The decay
g = -exp(A_log) softplus(a + dt_bias) and beta = sigmoid(b) are computed on the device.

ttnn's Gated Delta Rule ops run on Blackhole; ttsim's Wormhole stops in both (fp32 into the source
registers, fence instructions), so this family loads on Blackhole only for now."""

import math
import os

import torch

from .. import kernels, ops, tp4_dense
from ..device import info, planned_decode, prepare_decode
from ..kv import PagedKV
from ..rope import HfRope, inv_freq
from .qwen3 import TILE, head_for
from .qwen3_vl import image_rope, splice, vision_storage
from .qwen3_vl_vision import VisionConfig, VisionTower, aligned
from .qwen35_moe import (
    MoeConfig,
    ShardedWeight,
    SparseMLP,
    kernel_modules,
    prompt_capacity,
    validate_weights,
)

GDN, ATTN = "linear_attention", "full_attention"


class Config:
    def __init__(self, tc, moe=False):
        self.moe = MoeConfig(tc) if moe else None
        self.dim = tc["hidden_size"]
        self.layers = tc["num_hidden_layers"]
        self.types = tc["layer_types"]
        self.heads = tc["num_attention_heads"]
        self.kv_heads = tc["num_key_value_heads"]
        self.head_dim = tc["head_dim"]
        rp = {**(tc.get("rope_scaling") or {}), **(tc.get("rope_parameters") or {})}
        self.theta = rp.get("rope_theta", tc.get("rope_theta", 1e7))
        self.rotary = int(self.head_dim * rp.get("partial_rotary_factor", 1.0))
        self.mrope_interleaved = bool(rp.get("mrope_interleaved", False))
        self.sections = rp.get("mrope_section")
        self.eps = tc["rms_norm_eps"]
        self.vocab = tc["vocab_size"]
        self.k_heads = tc["linear_num_key_heads"]
        self.v_heads = tc["linear_num_value_heads"]
        self.k_dim = tc["linear_key_head_dim"]
        self.v_dim = tc["linear_value_head_dim"]
        self.conv = tc["linear_conv_kernel_dim"]
        assert self.k_dim == self.v_dim, "ttnn's flat Gated Delta Rule takes K == V"
        assert self.rotary % (2 * TILE) == 0 and self.head_dim % (2 * TILE) == 0, (
            "the rotary permutation moves whole tiles"
        )


def head_perm(d, r):
    """The new order of a head's d channels (new index -> old) that puts each rotated pair
    (j, j + r/2), j < r/2, at (j, j + d/2), where rotate_half over all d channels pairs them."""
    h, half = r // 2, d // 2
    return [
        *range(h),
        *range(r, r + half - h),
        *range(h, r),
        *range(r + half - h, d),
    ]


def permute_heads(w, d, perm):
    """Rows of a [heads * d, in] projection reordered within each head by perm."""
    n = w.shape[0] // d
    return w.reshape(n, d, -1)[:, perm].reshape(n * d, -1).contiguous()


def tables(head_dim, rotary, theta, max_seq):
    """cos and sin [max_seq, head_dim] float32 in the permuted channel order (head_perm): the
    rotated pairs at (j, j + head_dim/2) for j < rotary/2, cos 1 and sin 0 elsewhere."""
    h = rotary // 2
    f = inv_freq(head_dim, theta, rotary)  # rotary/2 frequencies, as transformers computes them
    ang = torch.outer(torch.arange(max_seq, dtype=torch.int64).float(), f)
    cos = torch.ones(max_seq, head_dim)
    sin = torch.zeros(max_seq, head_dim)
    for base in (0, head_dim // 2):
        cos[:, base : base + h] = ang.cos()
        sin[:, base : base + h] = ang.sin()
    return cos, sin


class Qwen35Rope(HfRope):
    """HfRope over tables(): the device copies prefill slices and decode gathers rows from."""

    def __init__(self, device, c, max_seq):
        import ttnn

        d = c.head_dim
        cos, sin = tables(d, c.rotary, c.theta, max_seq)
        self.device, self.head_dim, self.max_seq = device, d, max_seq
        dram = ttnn.DRAM_MEMORY_CONFIG

        def put(t, layout, shape):
            return ttnn.as_tensor(
                t.to(torch.bfloat16).reshape(shape),
                dtype=ttnn.bfloat16,
                layout=layout,
                device=device,
                memory_config=dram,
            )

        self.cos_tile = put(cos, ttnn.TILE_LAYOUT, (1, 1, max_seq, d))
        self.sin_tile = put(sin, ttnn.TILE_LAYOUT, (1, 1, max_seq, d))
        self.cos_rows = put(cos, ttnn.ROW_MAJOR_LAYOUT, (max_seq, d))
        self.sin_rows = put(sin, ttnn.ROW_MAJOR_LAYOUT, (max_seq, d))

    def decode(self, pos, shard_mc):
        """cos and sin [1, users, 1 (32), head_dim] for the positions pos, left in DRAM: a gated
        attention layer shards them into shard_mc's layout only for its rotations, so that the
        step's RMSNorms keep the L1 they need (unused here; the shared decode helpers pass it)."""
        import ttnn

        out = []
        for table in (self.cos_rows, self.sin_rows):
            r = ttnn.embedding(
                pos, table, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            out.append(ttnn.transpose(ttnn.unsqueeze_to_4D(r), 1, 2))
        return out


def _make_ternary(model, trits, scales, *, fused_hadamard=True):
    tc = model.export.ternary_config
    g = int(tc.get("group_size", 256))
    fmt = str(tc.get("fmt", "bfp2c"))
    hb = int(tc.get("hadamard_block", 0) or 0)
    mask = kernels.hadamard_ones_mask(model.device, int(trits.shape[1])) if hb else None
    return kernels.TernaryWeight(
        model.device, trits, scales, g=g, fmt=fmt, hadamard=mask, fused_hadamard=fused_hadamard
    )


def _local_linear(x, w, fmt, mc=None):
    """Call a column-sharded fast_linear Weight locally without all_gather."""
    import ttnn

    return w(x, ops.fidelity_for(fmt), mc or ttnn.DRAM_MEMORY_CONFIG)


class GatedAttention:
    def __init__(self, model, i, prefix=None, fmt=None):
        """Layer i's attention, or with prefix (e.g. "mtp.layers.0.") another one whose matrices
        quant4.json does not list, packed at fmt."""
        ex, dev, c = model.export, model.device, model.cfg
        self.model = model
        p = (prefix or f"{ex.prefix}layers.{i}.") + "self_attn."
        if fmt is None:
            fmts = [ex.formats[(i, f"self_attn.{n}_proj")] for n in "qkv"]
            self.qkv_fmt, self.o_fmt = fmts[0], ex.formats[(i, "self_attn.o_proj")]
            self.qkv_fmts = tuple(fmts)
        else:
            self.qkv_fmt = self.o_fmt = fmt
            fmts = [fmt] * 3
            self.qkv_fmts = tuple(fmts)
        d, perm = c.head_dim, model.perm
        tp_cand = getattr(model, "tp_chips", 1)
        plan = (
            ops.tp_head_plan(c.heads, c.kv_heads, d, tp_cand)
            if (tp_cand > 1 and os.environ.get("TENSIX_MESH_HEAD_SHARD", "1") != "0")
            else None
        )
        tp = self.tp = tp_cand if plan is not None else 1
        if plan is not None:
            self.loc_heads, self.loc_kv_heads, self._kv_slices = plan
        else:
            self.loc_heads, self.loc_kv_heads, self._kv_slices = c.heads, c.kv_heads, None
        self.local_heads, self.local_kv_heads = self.loc_heads, self.loc_kv_heads
        self.head_sharded = tp > 1
        is_tq = (
            self.qkv_fmt == "tq2"
            and self.o_fmt == "tq2"
            and tp == 1
            and kernels.ternary_mod() is not None
        )
        if not is_tq:
            qg = ex.get(p + "q_proj.weight").reshape(c.heads, 2, d, -1)
            q = permute_heads(qg[:, 0].reshape(c.heads * d, -1), d, perm)
            gate = qg[:, 1].reshape(c.heads * d, -1).contiguous()
            k = permute_heads(ex.get(p + "k_proj.weight"), d, perm)
            v = ex.get(p + "v_proj.weight")
            qkv = [q, k, v]
        self.attn_prep_k = None
        self.wqkv_fused = None
        self.q_norm_tile = self.k_norm_tile = None
        if (
            kernels.enabled()
            and len(set(fmts)) == 1
            and 1 <= self.loc_heads <= TILE
            and 1 <= self.loc_kv_heads <= TILE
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
        if is_tq:
            import ttnn

            qt_raw, qs_raw = ex.get_ternary(p + "q_proj.weight")
            qgt = qt_raw.reshape(c.heads, 2, d, -1)
            qgs = qs_raw.reshape(c.heads, 2, d, -1)
            qt = permute_heads(qgt[:, 0].reshape(c.heads * d, -1), d, perm)
            qs = permute_heads(qgs[:, 0].reshape(c.heads * d, -1), d, perm)
            gt = qgt[:, 1].reshape(c.heads * d, -1).contiguous()
            gs = qgs[:, 1].reshape(c.heads * d, -1).contiguous()
            kt_raw, ks_raw = ex.get_ternary(p + "k_proj.weight")
            kt = permute_heads(kt_raw, d, perm)
            ks = permute_heads(ks_raw, d, perm)
            vt, vs = ex.get_ternary(p + "v_proj.weight")
            self.wqkv_fused = _make_ternary(
                model,
                torch.cat([qt, gt, kt, vt], dim=0).contiguous(),
                torch.cat([qs, gs, ks, vs], dim=0).contiguous(),
                fused_hadamard=True,
            )
            self.wqkv = self.wgate = None
            qn_raw = ex.get(p + "q_norm.weight")[perm]
            kn_raw = ex.get(p + "k_norm.weight")[perm]
            self.q_norm = model.offset_norm(qn_raw)
            self.k_norm = model.offset_norm(kn_raw)
            if self.attn_prep_k is not None:
                self.q_norm_tile = ttnn.as_tensor(
                    (qn_raw.float() + 1.0).to(torch.bfloat16).reshape(1, 1, 1, d).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                self.k_norm_tile = ttnn.as_tensor(
                    (kn_raw.float() + 1.0).to(torch.bfloat16).reshape(1, 1, 1, d).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            ot, os_ = ex.get_ternary(p + "o_proj.weight")
            self.wo = _make_ternary(model, ot, os_, fused_hadamard=True)
            self.kv = PagedKV(dev, self.loc_kv_heads, d, model.max_seq)
            return
        if self.attn_prep_k is not None:
            import ttnn

            if tp > 1:
                lq = self.loc_heads * d
                k_ch = [k[s0 * d : s1 * d] for s0, s1 in self._kv_slices]
                v_ch = [v[s0 * d : s1 * d] for s0, s1 in self._kv_slices]
                fused_w = torch.cat(
                    [
                        torch.cat(
                            [
                                q[r * lq : (r + 1) * lq],
                                gate[r * lq : (r + 1) * lq],
                                k_ch[r],
                                v_ch[r],
                            ],
                            dim=0,
                        )
                        for r in range(tp)
                    ],
                    dim=0,
                ).contiguous()
                self.wqkv_fused = model.matrix(dev, fused_w, self.qkv_fmt, mesh_axis="col")
            else:
                self.wqkv_fused = model.matrix(
                    dev, torch.cat([q, gate, k, qkv[2]], 0), self.qkv_fmt
                )
            self.wqkv = self.wgate = None
            qn_raw = ex.get(p + "q_norm.weight")[perm]
            kn_raw = ex.get(p + "k_norm.weight")[perm]
            self.q_norm = model.offset_norm(qn_raw)
            self.k_norm = model.offset_norm(kn_raw)
            self.q_norm_tile = ttnn.as_tensor(
                (qn_raw.float() + 1.0).to(torch.bfloat16).reshape(1, 1, 1, d).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.k_norm_tile = ttnn.as_tensor(
                (kn_raw.float() + 1.0).to(torch.bfloat16).reshape(1, 1, 1, d).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        else:
            if len(set(fmts)) == 1:
                self.wqkv = model.matrix(dev, torch.cat(qkv, 0), self.qkv_fmt)
            else:
                self.wqkv = tuple(model.matrix(dev, w, f) for w, f in zip(qkv, fmts, strict=True))
            self.wgate = model.matrix(dev, gate, self.qkv_fmt)
            self.q_norm = model.offset_norm(ex.get(p + "q_norm.weight")[perm])
            self.k_norm = model.offset_norm(ex.get(p + "k_norm.weight")[perm])
        self.wo = model.matrix(
            dev, ex.get(p + "o_proj.weight"), self.o_fmt, **({"mesh_axis": "row"} if tp > 1 else {})
        )
        self.kv = PagedKV(dev, self.loc_kv_heads, d, model.max_seq)

    def _qkv(self, h, mc=None):
        import ttnn

        if isinstance(self.wqkv, tuple):
            parts = [
                ops.linear(h, w, ops.fidelity_for(f), mc)
                for w, f in zip(self.wqkv, self.qkv_fmts, strict=True)
            ]
            kw = {"memory_config": mc} if mc is not None else {}
            out = ttnn.concat(parts, dim=3, **kw)
            for t in parts:
                ttnn.deallocate(t)
            return out
        return ops.linear(h, self.wqkv, ops.fidelity_for(self.qkv_fmt), mc)

    def _head_norm(self, x, w, decode):
        import ttnn

        eps = self.model.cfg.eps
        if not decode:
            return ops.rms_norm(x, w, eps)
        mc = x.memory_config()
        y = ops.rms_norm(
            ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG), w, eps, ttnn.L1_MEMORY_CONFIG
        )
        return ttnn.to_memory_config(y, mc)

    def _gated(self, o, h):
        """o * sigmoid(gate(h)), then o_proj."""
        import ttnn

        g = ops.linear(h, self.wgate, ops.fidelity_for(self.qkv_fmt))
        y = ttnn.multiply(g, o, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
        ttnn.deallocate(g)
        out = ops.linear(y, self.wo, ops.fidelity_for(self.o_fmt))
        ttnn.deallocate(y)
        return out

    def prefill(self, h, cos, sin, n):
        import ttnn

        c = self.model.cfg
        gate_fused = None
        if self.wqkv_fused is not None:
            t = h.shape[-2]
            qd = self.loc_heads * c.head_dim
            kvd = self.loc_kv_heads * c.head_dim
            raw = (
                _local_linear(h, self.wqkv_fused, self.qkv_fmt)
                if getattr(self, "tp", 1) > 1
                else ops.linear(h, self.wqkv_fused, ops.fidelity_for(self.qkv_fmt))
            )
            q_part = ttnn.slice(raw, [0, 0, 0, 0], [1, 1, t, qd])
            gate_fused = ttnn.slice(raw, [0, 0, 0, qd], [1, 1, t, 2 * qd])
            kv_part = ttnn.slice(raw, [0, 0, 0, 2 * qd], [1, 1, t, 2 * qd + 2 * kvd])
            ttnn.deallocate(raw)
            qkv = ttnn.concat([q_part, kv_part], dim=3)
            ttnn.deallocate(q_part)
            ttnn.deallocate(kv_part)
        else:
            qkv = self._qkv(h)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=self.loc_heads,
            num_kv_heads=self.loc_kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(qkv)
        q = ttnn.experimental.rotary_embedding_hf(
            self._head_norm(q, self.q_norm, False), cos, sin, is_decode_mode=False
        )
        k = ttnn.experimental.rotary_embedding_hf(
            self._head_norm(k, self.k_norm, False), cos, sin, is_decode_mode=False
        )
        self.kv.fill(k, v)
        a = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=1.0 / math.sqrt(c.head_dim),
            compute_kernel_config=ops.compute_config("hifi4"),
            program_config=ops.sdpa_config(self.model.device),
        )
        for t in (q, k, v):
            ttnn.deallocate(t)
        o = ttnn.experimental.nlp_concat_heads(a, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(a)
        if gate_fused is not None:
            y = ttnn.multiply(gate_fused, o, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
            ttnn.deallocate(gate_fused)
            ttnn.deallocate(o)
            out = ops.linear(y, self.wo, ops.fidelity_for(self.o_fmt))
            ttnn.deallocate(y)
            return out
        return self._gated(o, h)

    def decode(self, h, cos, sin, pos, mcs, *, dense_branch=False, local_out=False):
        import ttnn

        c = self.model.cfg
        users = mcs["users"]
        if self.attn_prep_k is not None and users == 1:
            raw = (
                _local_linear(h, self.wqkv_fused, self.qkv_fmt, ttnn.L1_MEMORY_CONFIG)
                if getattr(self, "tp", 1) > 1
                else ops.linear(
                    h, self.wqkv_fused, ops.fidelity_for(self.qkv_fmt), ttnn.L1_MEMORY_CONFIG
                )
            )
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
            raw1 = ops.rows(raw, 1)
            skip_gate = getattr(self, "_attn_prep_gate_out", None)
            if skip_gate is None:
                import inspect

                skip_gate = (
                    "gate_out" in inspect.signature(self.attn_prep_k.attention_prep).parameters
                )
                self._attn_prep_gate_out = skip_gate
            prep_kw = {"gate_out": False} if skip_gate else {}
            gate_plan = "none" if skip_gate else "blocked"
            hpc = kernels.attn_hpc(
                raw.device(), self.loc_heads, self.loc_kv_heads, c.head_dim, gate=gate_plan
            )
            cs = kernels.attn_col_split(
                raw.device(),
                self.loc_heads,
                self.loc_kv_heads,
                c.head_dim,
                rotary_dim=c.head_dim,
                hpc=hpc,
                gate=gate_plan,
            )
            q_dram, _, _, gate_t = self.attn_prep_k.attention_prep(
                raw1,
                cos_i,
                sin_i,
                self.q_norm_tile,
                self.k_norm_tile,
                heads=self.loc_heads,
                kv_heads=self.loc_kv_heads,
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
            if cos_i is not cos:
                ttnn.deallocate(cos_i)
            if sin_i is not sin:
                ttnn.deallocate(sin_i)
            a = self.kv.attend(
                q_dram, pos, 1.0 / math.sqrt(c.head_dim), ops.compute_config("hifi4"), 1
            )
            ttnn.deallocate(q_dram)
            y = self.attn_prep_k.gated_join(
                a,
                raw1 if skip_gate else gate_t,
                heads=self.loc_heads,
                head_dim=c.head_dim,
                gate_mode="vector",
                gate_offset=self.loc_heads * (c.head_dim // TILE) if skip_gate else 0,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            ttnn.deallocate(a)
            ttnn.deallocate(raw if skip_gate else gate_t)
            out_mc = (
                ttnn.L1_MEMORY_CONFIG
                if isinstance(self.wo, (kernels.Weight, kernels.TernaryWeight))
                else None
            )
            if (
                dense_branch
                and isinstance(self.wo, kernels.Weight)
                and getattr(self.wo, "_fast", None) is not None
            ):
                tp_w = getattr(self, "tp", 1)
                if tp_w in (2, 4) and getattr(self.wo, "mesh_axis", "col") == "row":
                    y_loc = self.wo(y, ops.fidelity_for(self.o_fmt), out_mc, dense_out=True)
                    ttnn.deallocate(y)
                    if tp_w == 4 and tp4_dense.selected(self.model) is not None:
                        return y_loc, tp_w
                    y_all = ttnn.all_gather(
                        y_loc, dim=3, memory_config=out_mc, **ops._ccl_kwargs(ttnn)
                    )
                    ttnn.deallocate(y_loc)
                    return y_all, tp_w
                if tp_w == 1:
                    y_d = self.wo(y, ops.fidelity_for(self.o_fmt), out_mc, dense_out=True)
                    ttnn.deallocate(y)
                    return y_d, 1
            if (
                local_out
                and getattr(self.wo, "mesh_split", False)
                and getattr(self.wo, "mesh_axis", "col") == "row"
            ):
                out = self.wo(y, ops.fidelity_for(self.o_fmt), ttnn.L1_MEMORY_CONFIG)
            else:
                out = ops.linear(y, self.wo, ops.fidelity_for(self.o_fmt), out_mc)
            ttnn.deallocate(y)
            return (out, 0) if dense_branch else out
        if self.wqkv_fused is not None:
            qd = c.heads * c.head_dim
            kvd = c.kv_heads * c.head_dim
            raw = ops.linear(h, self.wqkv_fused, ops.fidelity_for(self.qkv_fmt))
            q_part = ttnn.slice(raw, [0, 0, 0, 0], [1, 1, users, qd])
            gate_v = ttnn.slice(raw, [0, 0, 0, qd], [1, 1, users, 2 * qd])
            kv_part = ttnn.slice(raw, [0, 0, 0, 2 * qd], [1, 1, users, 2 * qd + 2 * kvd])
            ttnn.deallocate(raw)
            qkv = ttnn.concat([q_part, kv_part], dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(q_part)
            ttnn.deallocate(kv_part)
        else:
            gate_v = None
            qkv = self._qkv(h, ttnn.L1_MEMORY_CONFIG)
        users = mcs["users"]  # one decode row, or a verify's T rows as T users
        qkv = ttnn.reshape(qkv, (1, 1, users, qkv.shape[-1]), (1, 1, TILE, qkv.shape[-1]))
        q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
            qkv, num_heads=c.heads, num_kv_heads=c.kv_heads, memory_config=mcs["heads"]
        )
        ttnn.deallocate(qkv)
        q = self._head_norm(q, self.q_norm, True)
        k = self._head_norm(k, self.k_norm, True)
        cos_l1 = ttnn.interleaved_to_sharded(cos, mcs["rope"])
        sin_l1 = ttnn.interleaved_to_sharded(sin, mcs["rope"])
        q = ttnn.experimental.rotary_embedding_hf(q, cos_l1, sin_l1, is_decode_mode=True)
        k = ttnn.experimental.rotary_embedding_hf(k, cos_l1, sin_l1, is_decode_mode=True)
        ttnn.deallocate(cos_l1)
        ttnn.deallocate(sin_l1)
        self.kv.update(k, v, pos, users)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        a = self.kv.attend(q, pos, 1.0 / math.sqrt(c.head_dim), ops.compute_config("hifi4"), users)
        ttnn.deallocate(q)
        a = ttnn.to_memory_config(a, mcs["sdpa_out"])
        o = ttnn.experimental.nlp_concat_heads_decode(a, num_heads=c.heads)
        ttnn.deallocate(a)
        o = ops.rows(ttnn.to_memory_config(o, ttnn.DRAM_MEMORY_CONFIG), users)
        if gate_v is not None:
            y = ttnn.multiply(gate_v, o, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
            ttnn.deallocate(gate_v)
            ttnn.deallocate(o)
            out = ops.linear(y, self.wo, ops.fidelity_for(self.o_fmt))
            ttnn.deallocate(y)
            return (out, 0) if dense_branch else out
        res = self._gated(o, h)
        return (res, 0) if dense_branch else res


class GatedDeltaNet:
    _gdn_output_gate_type = "silu"

    def _can_prepare_decode(self, gd):
        return isinstance(self.model, Qwen35)

    def __init__(self, model, i):
        import ttnn

        ex, dev, c = model.export, model.device, model.cfg
        self.model = model
        p = f"{ex.prefix}layers.{i}.linear_attn."
        f = ex.formats
        self.qkv_fmt, self.z_fmt = (
            f[(i, "linear_attn.in_proj_qkv")],
            f[(i, "linear_attn.in_proj_z")],
        )
        self.ab_fmt = f.get((i, "linear_attn.in_proj_a"), "bf16")
        b_fmt = f.get((i, "linear_attn.in_proj_b"), "bf16")
        self.b_fmt = b_fmt
        self.out_fmt = f[(i, "linear_attn.out_proj")]
        tp_cand = getattr(model, "tp_chips", 1)
        tp = self.tp = (
            tp_cand
            if (tp_cand > 1 and c.k_heads % tp_cand == 0 and c.v_heads % tp_cand == 0)
            else 1
        )
        self.loc_k_heads = c.k_heads // tp
        self.loc_v_heads = c.v_heads // tp
        self.lk, self.lv = self.loc_k_heads, self.loc_v_heads
        self.head_sharded = tp > 1
        self.kd, self.vd = (
            getattr(self, "loc_k_heads", c.k_heads) * c.k_dim,
            getattr(self, "loc_v_heads", c.v_heads) * c.v_dim,
        )
        self.conv_dim = 2 * self.kd + self.vd
        full_kd, full_vd = c.k_heads * c.k_dim, c.v_heads * c.v_dim
        full_conv = 2 * full_kd + full_vd
        g = ex.get
        can_fuse_qkvz = (
            kernels.enabled()
            and self.qkv_fmt == self.z_fmt
            and self.conv_dim % TILE == 0
            and self.vd % TILE == 0
            and c.k_dim == c.v_dim
            and c.conv == 4
        )
        if tp > 1:
            wqkv_raw = g(p + "in_proj_qkv.weight")
            wz_raw = g(p + "in_proj_z.weight")
            qkvz_parts = [
                torch.cat(
                    [
                        wqkv_raw[r * self.kd : (r + 1) * self.kd],
                        wqkv_raw[full_kd + r * self.kd : full_kd + (r + 1) * self.kd],
                        wqkv_raw[2 * full_kd + r * self.vd : 2 * full_kd + (r + 1) * self.vd],
                        wz_raw[r * self.vd : (r + 1) * self.vd],
                    ],
                    dim=0,
                )
                for r in range(tp)
            ]
            self.wqkvz = model.matrix(
                dev, torch.cat(qkvz_parts, 0).contiguous(), self.qkv_fmt, mesh_axis="col"
            )
            self.wqkv = self.wz = None
            a, b = g(p + "in_proj_a.weight"), g(p + "in_proj_b.weight")
            loc_ab_w = max(TILE, -(-(2 * getattr(self, "loc_v_heads", c.v_heads)) // TILE) * TILE)
            self.loc_ab_w = loc_ab_w
            ab_parts = []
            for r in range(tp):
                ar = a[
                    r * getattr(self, "loc_v_heads", c.v_heads) : (r + 1)
                    * getattr(self, "loc_v_heads", c.v_heads)
                ]
                br = b[
                    r * getattr(self, "loc_v_heads", c.v_heads) : (r + 1)
                    * getattr(self, "loc_v_heads", c.v_heads)
                ]
                pad_n = loc_ab_w - 2 * getattr(self, "loc_v_heads", c.v_heads)
                blk = (
                    torch.cat([ar, br, ar.new_zeros(pad_n, ar.shape[1])], dim=0)
                    if pad_n
                    else torch.cat([ar, br], dim=0)
                )
                ab_parts.append(blk)
            self.wab = model.matrix(
                dev, torch.cat(ab_parts, 0).contiguous(), self.ab_fmt, mesh_axis="col"
            )
            self.wout = model.matrix(dev, g(p + "out_proj.weight"), self.out_fmt, mesh_axis="row")
        elif (
            self.qkv_fmt == "tq2"
            and self.z_fmt == "tq2"
            and self.out_fmt == "tq2"
            and kernels.ternary_mod() is not None
        ):
            self.loc_ab_w = 2 * c.v_heads
            qkvt, qkvs = ex.get_ternary(p + "in_proj_qkv.weight")
            zt, zs = ex.get_ternary(p + "in_proj_z.weight")
            self.wqkvz = _make_ternary(
                model,
                torch.cat([qkvt, zt], dim=0).contiguous(),
                torch.cat([qkvs, zs], dim=0).contiguous(),
                fused_hadamard=True,
            )
            self.wqkv = self.wz = None
            a, b = g(p + "in_proj_a.weight"), g(p + "in_proj_b.weight")
            if b_fmt != self.ab_fmt or c.v_heads % TILE:
                self.wab = (model.matrix(dev, a, self.ab_fmt), model.matrix(dev, b, b_fmt))
            else:
                self.wab = model.matrix(dev, torch.cat([a, b], 0), self.ab_fmt)
            ot, os_ = ex.get_ternary(p + "out_proj.weight")
            self.wout = _make_ternary(model, ot, os_, fused_hadamard=True)
        else:
            self.loc_ab_w = 2 * c.v_heads
            if can_fuse_qkvz:
                self.wqkvz = model.matrix(
                    dev,
                    torch.cat([g(p + "in_proj_qkv.weight"), g(p + "in_proj_z.weight")], 0),
                    self.qkv_fmt,
                )
                self.wqkv = self.wz = None
            else:
                self.wqkvz = None
                self.wqkv = model.matrix(dev, g(p + "in_proj_qkv.weight"), self.qkv_fmt)
                self.wz = model.matrix(dev, g(p + "in_proj_z.weight"), self.z_fmt)
            a, b = g(p + "in_proj_a.weight"), g(p + "in_proj_b.weight")
            if b_fmt != self.ab_fmt or c.v_heads % TILE:
                self.wab = (model.matrix(dev, a, self.ab_fmt), model.matrix(dev, b, b_fmt))
            else:
                self.wab = model.matrix(dev, torch.cat([a, b], 0), self.ab_fmt)
            self.wout = model.matrix(dev, g(p + "out_proj.weight"), self.out_fmt)
        self.norm = ops.norm_weight(dev, g(p + "norm.weight"))

        def row(t, dtype=ttnn.bfloat16, shard_dim=None):
            kw = {
                "dtype": dtype,
                "layout": ttnn.TILE_LAYOUT,
                "device": dev,
                "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            }
            if shard_dim is not None:
                kw["mesh_mapper"] = ttnn.ShardTensorToMesh(dev, dim=shard_dim)
            return ttnn.as_tensor(t.reshape(1, 1, 1, -1).float().contiguous(), **kw)

        w_full = g(p + "conv1d.weight").float().reshape(full_conv, c.conv)  # [C, K] depthwise
        if tp > 1:
            w = torch.cat(
                [
                    torch.cat(
                        [
                            w_full[r * self.kd : (r + 1) * self.kd],
                            w_full[full_kd + r * self.kd : full_kd + (r + 1) * self.kd],
                            w_full[2 * full_kd + r * self.vd : 2 * full_kd + (r + 1) * self.vd],
                        ],
                        dim=0,
                    )
                    for r in range(tp)
                ],
                dim=0,
            ).contiguous()
            self.taps = [row(w[:, j], shard_dim=-1) for j in range(c.conv)]
        else:
            w = w_full
            self.taps = [row(w[:, j]) for j in range(c.conv)]
        log = g(p + "A_log")
        dt_b_raw = g(p + "dt_bias").float()
        if tp > 1:
            loc_vp = max(TILE, -(-getattr(self, "loc_v_heads", c.v_heads) // TILE) * TILE)
            an_f = -log.float().exp()
            an_pad = torch.zeros(tp * loc_vp, dtype=torch.float32)
            dt_pad = torch.zeros(tp * loc_vp, dtype=torch.float32)
            for r in range(tp):
                an_pad[r * loc_vp : r * loc_vp + getattr(self, "loc_v_heads", c.v_heads)] = an_f[
                    r * getattr(self, "loc_v_heads", c.v_heads) : (r + 1)
                    * getattr(self, "loc_v_heads", c.v_heads)
                ]
                dt_pad[r * loc_vp : r * loc_vp + getattr(self, "loc_v_heads", c.v_heads)] = (
                    dt_b_raw[
                        r * getattr(self, "loc_v_heads", c.v_heads) : (r + 1)
                        * getattr(self, "loc_v_heads", c.v_heads)
                    ]
                )
            self.a_neg = row(an_pad, ttnn.float32, shard_dim=-1)
            self.dt_bias = row(dt_pad, ttnn.float32, shard_dim=-1)
        elif c.moe:
            self.a_neg = ttnn.neg(ttnn.exp(row(log, ttnn.float32)))
            self.dt_bias = row(dt_b_raw, ttnn.float32)
        else:
            self.a_neg = row(-log.float().exp(), ttnn.float32)
            self.dt_bias = row(dt_b_raw, ttnn.float32)
        self.folded_decode = None
        self.state = ttnn.zeros(
            [1, getattr(self, "loc_v_heads", c.v_heads), c.k_dim, c.v_dim],
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.gdn_decode_k = None
        self.gate_tensor = None
        if kernels.enabled() and c.k_dim == c.v_dim and c.conv == 4:
            try:
                from gated_delta import gdn_decode as _gd_dec
            except ImportError:
                _gd_dec = None
            if _gd_dec is not None and hasattr(_gd_dec, "gated_delta_decode"):
                self.gdn_decode_k = _gd_dec
                if tp > 1:
                    from gated_delta import gdn_verify as _gv

                    self.gate_tensor = _gv.pack_gate_tensor(
                        dev, -log.float().exp(), dt_b_raw, mesh_chips=tp
                    )
                    self.a_neg_list = self.dt_bias_list = None
                else:
                    self.a_neg_list = (-log.float().exp()).tolist()
                    self.dt_bias_list = dt_b_raw.tolist()
                self.conv_state_k = ttnn.zeros(
                    [1, c.conv - 1, self.conv_dim],
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                if self._can_prepare_decode(_gd_dec):
                    self.folded_decode = _gd_dec.prepare_folded_decode(
                        dev,
                        self.state,
                        self.conv_state_k,
                        w,
                        num_heads=self.loc_k_heads,
                        mesh_chips=tp,
                    )
                else:
                    # Other GDN families still use the general convolution interface.
                    mapper = {"mesh_mapper": ttnn.ShardTensorToMesh(dev, dim=-1)} if tp > 1 else {}
                    self.conv_taps_k = [
                        ttnn.as_tensor(
                            w[:, j].reshape(1, 1, -1).bfloat16().contiguous(),
                            dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,
                            device=dev,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            **mapper,
                        )
                        for j in range(c.conv)
                    ]
                self.norm_tile = ttnn.as_tensor(
                    g(p + "norm.weight").to(torch.bfloat16).reshape(1, 1, 1, c.v_dim).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )

        # Dense verification reads individual rows. MoE only consumes the packed history.
        rows = 0 if self.folded_decode is not None and c.moe else c.conv - 1
        self.conv_state = [
            ttnn.zeros(
                [1, 1, 1, self.conv_dim],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for _ in range(rows)
        ]

    def _gates(self, h, n):
        """g and beta [1, n, v_heads] fp32 from h's rows: a and b in one matmul."""
        import ttnn

        c = self.model.cfg
        rows = n
        if isinstance(self.wab, tuple):
            a, b = (
                ttnn.slice(ops.linear(h, w), [0, 0, 0, 0], [1, 1, rows, c.v_heads])
                for w in self.wab
            )
        else:
            vh = getattr(self, "loc_v_heads", c.v_heads)
            ab = (
                _local_linear(h, self.wab, self.ab_fmt)
                if getattr(self, "tp", 1) > 1
                else ops.linear(h, self.wab, ops.fidelity_for(self.ab_fmt))
            )
            a = ttnn.slice(ab, [0, 0, 0, 0], [1, 1, rows, vh])
            b = ttnn.slice(ab, [0, 0, 0, vh], [1, 1, rows, 2 * vh])
            ttnn.deallocate(ab)
        a = ttnn.typecast(a, ttnn.float32)
        dt_b = (
            ttnn.slice(
                self.dt_bias, [0, 0, 0, 0], [1, 1, 1, getattr(self, "loc_v_heads", c.v_heads)]
            )
            if getattr(self, "tp", 1) > 1
            and int(self.dt_bias.shape[-1]) != getattr(self, "loc_v_heads", c.v_heads)
            else self.dt_bias
        )
        an_t = (
            ttnn.slice(self.a_neg, [0, 0, 0, 0], [1, 1, 1, getattr(self, "loc_v_heads", c.v_heads)])
            if getattr(self, "tp", 1) > 1
            and int(self.a_neg.shape[-1]) != getattr(self, "loc_v_heads", c.v_heads)
            else self.a_neg
        )
        sp = ttnn.softplus(ttnn.add(a, dt_b))
        gdec = ttnn.multiply(sp, an_t)
        beta = ttnn.sigmoid(ttnn.typecast(b, ttnn.float32))
        for t in (a, b, sp):
            ttnn.deallocate(t)
        if dt_b is not self.dt_bias:
            ttnn.deallocate(dt_b)
        if an_t is not self.a_neg:
            ttnn.deallocate(an_t)
        return ttnn.reshape(gdec, (1, rows, getattr(self, "loc_v_heads", c.v_heads))), ttnn.reshape(
            beta, (1, rows, getattr(self, "loc_v_heads", c.v_heads))
        )

    def _out(self, o, z):
        """RMSNorm per value head (weight as stored), times silu(z), then out_proj. o and z are
        [1, rows, v_heads, v_dim] tile tensors."""
        import ttnn

        c = self.model.cfg
        y = ops.rms_norm(o, self.norm, c.eps)
        y = ttnn.multiply(z, y, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
        rows = y.shape[1]
        y = ttnn.reshape(y, (1, 1, rows, self.vd))
        out = ops.linear(y, self.wout, ops.fidelity_for(self.out_fmt))
        ttnn.deallocate(y)
        return out

    def _proj_qkv_z(self, h):
        import ttnn

        if getattr(self, "wqkvz", None) is not None:
            t = h.shape[-2]
            qkvz = (
                _local_linear(h, self.wqkvz, self.qkv_fmt)
                if getattr(self, "tp", 1) > 1
                else ops.linear(h, self.wqkvz, ops.fidelity_for(self.qkv_fmt))
            )
            qkv = ttnn.slice(qkvz, [0, 0, 0, 0], [1, 1, t, self.conv_dim])
            z = ttnn.slice(qkvz, [0, 0, 0, self.conv_dim], [1, 1, t, self.conv_dim + self.vd])
            ttnn.deallocate(qkvz)
            return qkv, z
        return (
            ops.linear(h, self.wqkv, ops.fidelity_for(self.qkv_fmt)),
            ops.linear(h, self.wz, ops.fidelity_for(self.z_fmt)),
        )

    def prefill(self, h, cos, sin, n, *, recurrence=None):
        """h [1, 1, T, dim] from position 0, of which the first n rows are real (T a multiple of
        32). Padded rows get beta 0 and g 0, identity steps of the state."""
        import ttnn

        c = self.model.cfg
        T = h.shape[-2]
        qkv, z = GatedDeltaNet._proj_qkv_z(self, h)
        gdec, beta = self._gates(h, T)
        if n < T:  # padded positions: identity updates
            if c.moe:
                pos = ttnn.moreh_arange(0, T, 1, h.device(), dtype=ttnn.float32)
                m = ttnn.reshape(ttnn.lt(pos, n), (1, T, 1))
            else:
                keep = torch.zeros(1, T, getattr(self, "loc_v_heads", c.v_heads))
                keep[0, :n] = 1.0
                m = ttnn.from_torch(
                    keep, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=h.device()
                )
            gdec, beta = ttnn.multiply(gdec, m), ttnn.multiply(beta, m)
        rm = ttnn.to_layout(qkv, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(qkv)
        GatedDeltaNet._seed_history(self, rm, n)
        x = self._conv_prefill(rm)
        ttnn.deallocate(rm)
        # q and k to unit L2 norm per head, as decode and verify do
        q = self._l2(
            ttnn.slice(x, [0, 0, 0, 0], [1, 1, T, self.kd]),
            getattr(self, "loc_k_heads", c.k_heads),
            T,
        )
        k = self._l2(
            ttnn.slice(x, [0, 0, 0, self.kd], [1, 1, T, 2 * self.kd]),
            getattr(self, "loc_k_heads", c.k_heads),
            T,
        )
        v = ttnn.slice(x, [0, 0, 0, 2 * self.kd], [1, 1, T, self.conv_dim])
        ttnn.deallocate(x)
        if recurrence is None:
            o, st = ttnn.transformer.chunk_gated_delta_rule(
                ttnn.reshape(q, (1, T, self.kd)),
                ttnn.reshape(k, (1, T, self.kd)),
                ttnn.reshape(v, (1, T, self.vd)),
                gdec,
                beta,
                chunk_size=32,
                output_final_state=True,
            )
        else:
            o, st = recurrence(q, k, v, gdec, beta, T, n)
        ttnn.copy(st, self.state)
        ttnn.deallocate(st)
        o = ttnn.to_layout(ttnn.typecast(o, ttnn.bfloat16), ttnn.TILE_LAYOUT)  # [1, T, HV, V]
        z = ttnn.reshape(z, (1, T, getattr(self, "loc_v_heads", c.v_heads), c.v_dim))
        return self._out(o, z)

    def _seed_history(self, rm, n):
        """Copy the last real inputs in order, zero-padding a short prompt on the left."""
        import ttnn

        c = self.model.cfg
        for j, dest in enumerate(self.conv_state):
            r = n - (c.conv - 1) + j
            if r >= 0:
                row = ttnn.slice(rm, [0, 0, r, 0], [1, 1, r + 1, self.conv_dim])
                ttnn.copy(ttnn.to_layout(row, ttnn.TILE_LAYOUT), dest)
            else:
                ttnn.copy(ttnn.zeros_like(dest), dest)
        if getattr(self, "gdn_decode_k", None) is not None:
            k_hist = c.conv - 1
            if n >= k_hist:
                tail = ttnn.slice(rm, [0, 0, n - k_hist, 0], [1, 1, n, self.conv_dim])
            else:
                zpad = ttnn.zeros(
                    [1, 1, k_hist - n, self.conv_dim],
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=rm.device(),
                )
                real_tail = ttnn.slice(rm, [0, 0, 0, 0], [1, 1, n, self.conv_dim])
                tail = ttnn.concat([zpad, real_tail], dim=2)
                ttnn.deallocate(zpad)
                ttnn.deallocate(real_tail)
            tail_tile = ttnn.to_layout(
                ttnn.reshape(tail, (1, k_hist, self.conv_dim)), ttnn.TILE_LAYOUT
            )
            ttnn.copy(tail_tile, self.conv_state_k)
            ttnn.deallocate(tail_tile)
            ttnn.deallocate(tail)

    def _conv_prefill(self, rm):
        """The causal depthwise conv over rm [1, 1, T, C] (row major) from a zero history, then
        SiLU: the sum over taps j of tap_j * rm shifted down by (conv - 1 - j) rows."""
        import ttnn

        c = self.model.cfg
        T, C, k = rm.shape[-2], rm.shape[-1], c.conv
        pad = ttnn.zeros(
            [1, 1, k - 1, C], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=rm.device()
        )
        xp = ttnn.concat([pad, rm], dim=2)
        out = None
        for j in range(k):
            s = ttnn.to_layout(ttnn.slice(xp, [0, 0, j, 0], [1, 1, j + T, C]), ttnn.TILE_LAYOUT)
            term = ttnn.multiply(s, self.taps[j])
            out = term if out is None else ttnn.add(out, term)
        return ttnn.silu(out)

    def _decode_fused_kernel(self, h, *, dense_branch=False, local_out=False):
        import ttnn

        c = self.model.cfg
        if getattr(self, "wqkvz", None) is not None:
            qkv = ops.rows(
                _local_linear(h, self.wqkvz, self.qkv_fmt, ttnn.L1_MEMORY_CONFIG)
                if getattr(self, "tp", 1) > 1
                else ops.linear(
                    h, self.wqkvz, ops.fidelity_for(self.qkv_fmt), ttnn.L1_MEMORY_CONFIG
                ),
                1,
            )
            z = qkv
            gate_col = self.conv_dim // TILE
        else:
            qkv = ops.rows(
                ops.linear(h, self.wqkv, ops.fidelity_for(self.qkv_fmt), ttnn.L1_MEMORY_CONFIG), 1
            )
            z = ops.rows(
                ops.linear(h, self.wz, ops.fidelity_for(self.z_fmt), ttnn.L1_MEMORY_CONFIG), 1
            )
            gate_col = 0
        if isinstance(self.wab, tuple):
            a_t = ops.rows(
                ops.linear(h, self.wab[0], ops.fidelity_for(self.ab_fmt), ttnn.L1_MEMORY_CONFIG), 1
            )
            b_t = ops.rows(
                ops.linear(h, self.wab[1], ops.fidelity_for(self.b_fmt), ttnn.L1_MEMORY_CONFIG), 1
            )
            a_col, b_col = 0, 0
        else:
            a_t = ops.rows(
                _local_linear(h, self.wab, self.ab_fmt, ttnn.L1_MEMORY_CONFIG)
                if getattr(self, "tp", 1) > 1
                else ops.linear(h, self.wab, ops.fidelity_for(self.ab_fmt), ttnn.L1_MEMORY_CONFIG),
                1,
            )
            b_t = a_t
            a_col, b_col = 0, getattr(self, "loc_v_heads", c.v_heads)
        conv_arg = self.folded_decode
        if conv_arg is None:
            conv_arg = (self.conv_state_k, self.conv_taps_k, None, None)
        g_kw = (
            {"gate_tensor": self.gate_tensor}
            if getattr(self, "gate_tensor", None) is not None
            else {"raw_gates": (self.a_neg_list, self.dt_bias_list)}
        )
        if self.folded_decode is not None:
            admitted = tp4_dense.selected(self.model)
            plan = admitted.plan if admitted is not None else self.model._decode_plan
            g_kw["decode_l1_bytes"] = plan.l1.ordinary
        o = self.gdn_decode_k.gated_delta_decode(
            qkv,
            a_t,
            b_t,
            self.state,
            num_heads=getattr(self, "loc_k_heads", c.k_heads),
            num_v_heads=getattr(self, "loc_v_heads", c.v_heads),
            head_k_dim=c.k_dim,
            head_v_dim=c.v_dim,
            cols=(0, self.kd // TILE, (2 * self.kd) // TILE),
            a_col=a_col,
            b_col=b_col,
            gate=z,
            gate_col=gate_col,
            norm_weight=self.norm_tile,
            norm_eps=c.eps,
            conv=conv_arg,
            output_gate_type=self._gdn_output_gate_type,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            **g_kw,
        )
        ttnn.deallocate(qkv)
        if z is not qkv:
            ttnn.deallocate(z)
        ttnn.deallocate(a_t)
        if b_t is not a_t:
            ttnn.deallocate(b_t)
        y = ttnn.reshape(o, (1, 1, 1, self.vd))
        out_mc = (
            ttnn.L1_MEMORY_CONFIG
            if isinstance(self.wout, (kernels.Weight, kernels.TernaryWeight))
            else None
        )
        if (
            dense_branch
            and isinstance(self.wout, kernels.Weight)
            and getattr(self.wout, "_fast", None) is not None
        ):
            tp_w = getattr(self, "tp", 1)
            if tp_w in (2, 4) and getattr(self.wout, "mesh_axis", "col") == "row":
                y_loc = self.wout(y, ops.fidelity_for(self.out_fmt), out_mc, dense_out=True)
                ttnn.deallocate(o)
                if tp_w == 4 and tp4_dense.selected(self.model) is not None:
                    return y_loc, tp_w
                y_all = ttnn.all_gather(y_loc, dim=3, memory_config=out_mc, **ops._ccl_kwargs(ttnn))
                ttnn.deallocate(y_loc)
                return y_all, tp_w
            if tp_w == 1:
                y_d = self.wout(y, ops.fidelity_for(self.out_fmt), out_mc, dense_out=True)
                ttnn.deallocate(o)
                return y_d, 1
        if (
            local_out
            and getattr(self.wout, "mesh_split", False)
            and getattr(self.wout, "mesh_axis", "col") == "row"
        ):
            out = self.wout(y, ops.fidelity_for(self.out_fmt), ttnn.L1_MEMORY_CONFIG)
        else:
            out = ops.linear(y, self.wout, ops.fidelity_for(self.out_fmt), out_mc)
        ttnn.deallocate(o)
        return (out, 0) if dense_branch else out

    def decode(self, h, cos, sin, pos, mcs, *, dense_branch=False, local_out=False):
        """h [1, 1, 1 (32), dim]: one step of the conv and of the recurrent state. More rows (a
        verify's T draft rows) go to _verify, which keeps every row's state until commit()."""
        import ttnn

        if mcs["users"] > 1:
            return self._verify(h, mcs["users"])
        if self.gdn_decode_k is not None:
            return self._decode_fused_kernel(h, dense_branch=dense_branch, local_out=local_out)
        c = self.model.cfg
        qkv, z = GatedDeltaNet._proj_qkv_z(self, h)
        gdec, beta = self._gates(h, 1)
        k = c.conv
        qkv = ops.rows(qkv, 1)
        acc = ttnn.multiply(qkv, self.taps[k - 1])
        for j in range(k - 1):
            acc = ttnn.add(acc, ttnn.multiply(self.conv_state[j], self.taps[j]))
        for j in range(k - 2):
            ttnn.copy(self.conv_state[j + 1], self.conv_state[j])
        ttnn.copy(qkv, self.conv_state[k - 2])
        ttnn.deallocate(qkv)
        x = ttnn.silu(acc)
        q = self._l2(ttnn.slice(x, [0, 0, 0, 0], [1, 1, 1, self.kd]), c.k_heads)
        kk = self._l2(ttnn.slice(x, [0, 0, 0, self.kd], [1, 1, 1, 2 * self.kd]), c.k_heads)
        v = ttnn.reshape(
            ttnn.slice(x, [0, 0, 0, 2 * self.kd], [1, 1, 1, self.conv_dim]),
            (1, 1, c.v_heads, c.v_dim),
        )
        o, st = ttnn.transformer.fused_recurrent_gated_delta_rule(
            q, kk, v, gdec, beta, initial_state=self.state, output_final_state=True
        )
        ttnn.copy(st, self.state)
        ttnn.deallocate(st)
        o = ttnn.to_layout(ttnn.typecast(o, ttnn.bfloat16), ttnn.TILE_LAYOUT)  # [1, 1, HV, V]
        z = ttnn.reshape(z, (1, 1, c.v_heads, c.v_dim))
        res = self._out(o, z)
        return (res, 0) if dense_branch else res

    def _verify(self, h, T):
        """T rows at consecutive positions after the state: the conv over the history and the
        rows, the Gated Delta Rule with the state after every row kept (output_per_token_state);
        self.state and the conv history stay until commit(a) keeps the first a rows."""
        import ttnn

        c = self.model.cfg
        C, k = self.conv_dim, c.conv
        qkv, z = GatedDeltaNet._proj_qkv_z(self, h)
        gdec, beta = self._gates(h, T)
        rm = ttnn.to_layout(ops.rows(qkv, T), ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(qkv)
        hist = [ttnn.to_layout(s, ttnn.ROW_MAJOR_LAYOUT) for s in self.conv_state]
        win = ttnn.concat([*hist, rm], dim=2)  # [1, 1, conv - 1 + T, C], oldest first
        out = None
        for j in range(k):
            s = ttnn.to_layout(ttnn.slice(win, [0, 0, j, 0], [1, 1, j + T, C]), ttnn.TILE_LAYOUT)
            term = ttnn.multiply(s, self.taps[j])
            out = term if out is None else ttnn.add(out, term)
        x = ttnn.silu(out)
        q = self._l2(ttnn.slice(x, [0, 0, 0, 0], [1, 1, T, self.kd]), c.k_heads, T)
        kk = self._l2(ttnn.slice(x, [0, 0, 0, self.kd], [1, 1, T, 2 * self.kd]), c.k_heads, T)
        v = ttnn.reshape(
            ttnn.slice(x, [0, 0, 0, 2 * self.kd], [1, 1, T, C]), (1, T, c.v_heads, c.v_dim)
        )
        o, states = ttnn.transformer.fused_recurrent_gated_delta_rule(
            q, kk, v, gdec, beta, initial_state=self.state, output_per_token_state=True
        )
        self._pending = (win, states)
        o = ttnn.to_layout(ttnn.typecast(o, ttnn.bfloat16), ttnn.TILE_LAYOUT)  # [1, T, HV, V]
        z = ttnn.reshape(z, (1, T, c.v_heads, c.v_dim))
        return self._out(o, z)

    def commit(self, a):
        """Keep the first a rows of the last verify: the state after row a - 1 and the conv's
        history up to it."""
        import ttnn

        c = self.model.cfg
        win, states = self._pending
        T = states.shape[1]
        flat = ttnn.reshape(states, (T, c.v_heads, c.k_dim, c.v_dim))
        ttnn.copy(ttnn.slice(flat, [a - 1, 0, 0, 0], [a, c.v_heads, c.k_dim, c.v_dim]), self.state)
        for j in range(c.conv - 1):  # win's rows a .. a + conv - 2 are the last conv - 1 inputs
            row = ttnn.slice(win, [0, 0, a + j, 0], [1, 1, a + j + 1, self.conv_dim])
            ttnn.copy(ttnn.to_layout(row, ttnn.TILE_LAYOUT), self.conv_state[j])
        ttnn.deallocate(states)
        ttnn.deallocate(win)
        self._pending = None

    def _l2(self, x, heads, rows=1):
        """x [1, 1, rows, heads * K] as [1, rows, heads, K], each head scaled to unit L2 norm
        (HF's l2norm, eps 1e-6): rms_norm with eps / K, divided by sqrt(K)."""
        import ttnn

        kdim = x.shape[-1] // heads
        y = ttnn.reshape(x, (1, rows, heads, kdim))
        y = ttnn.rms_norm(y, epsilon=1e-6 / kdim, compute_kernel_config=ops.compute_config("hifi4"))
        return ttnn.multiply(y, 1.0 / math.sqrt(kdim))


class Qwen35Layer:
    def __init__(self, model, i, prefix=None, fmt=None):
        """Decoder layer i, or with prefix the MTP's attention layer (its matrices at fmt)."""
        ex, dev = model.export, model.device
        p = prefix or f"{ex.prefix}layers.{i}."
        self.model, self.i = model, i
        self.kind = ATTN if prefix else model.cfg.types[i]
        if self.kind == GDN:
            self.mix = GatedDeltaNet(model, i)
        else:
            self.mix = GatedAttention(model, i, prefix, fmt)
        self.attn_norm = model.offset_norm(ex.get(p + "input_layernorm.weight"))
        self.mlp_norm = model.offset_norm(ex.get(p + "post_attention_layernorm.weight"))
        if model.cfg.moe:
            self.mlp = SparseMLP(model, i)
            return
        f = ex.formats
        mlp_fmts = [fmt or f[(i, f"mlp.{n}_proj")] for n in ("gate", "up", "down")]
        if (
            mlp_fmts == ["tq2", "tq2", "tq2"]
            and getattr(model, "tp_chips", 1) == 1
            and kernels.ternary_mod() is not None
        ):
            tc = ex.ternary_config
            self.mlp = ops.SwiGLU.ternary(
                dev,
                ex.get_ternary(p + "mlp.gate_proj.weight"),
                ex.get_ternary(p + "mlp.up_proj.weight"),
                ex.get_ternary(p + "mlp.down_proj.weight"),
                g=int(tc.get("group_size", 256)),
                fmt=str(tc.get("fmt", "bfp2c")),
                hadamard_block=int(tc.get("hadamard_block", 0) or 0),
            )
            return
        self.mlp = ops.SwiGLU(
            dev,
            ex.get(p + "mlp.gate_proj.weight"),
            ex.get(p + "mlp.up_proj.weight"),
            ex.get(p + "mlp.down_proj.weight"),
            [fmt or f[(i, f"mlp.{n}_proj")] for n in ("gate", "up", "down")],
        )

    def _rest(self, x, y, real_rows):
        import ttnn

        c = self.model.cfg
        n = x.shape[-2]  # both sides of each add at x's rows
        row_kw = {"memory_config": ttnn.L1_MEMORY_CONFIG} if n == 1 and kernels.enabled() else {}
        s = ttnn.add(x, ops.rows(y, n), **row_kw)
        ttnn.deallocate(y)
        ttnn.deallocate(x)  # the layer's input, made by the step before it
        if (
            not c.moe
            and n == 1
            and kernels.enabled()
            and isinstance(self.mlp.down, kernels.Weight)
            and s.dtype == ttnn.bfloat16
        ):
            h = ops.rms_norm(s, self.mlp_norm, c.eps, ttnn.L1_MEMORY_CONFIG)
            out = ops.rows(self.mlp(h, residual=s), n)
            ttnn.deallocate(h)
            ttnn.deallocate(s)
            return out
        h_mc = (
            ttnn.L1_MEMORY_CONFIG
            if (
                n == 1
                and kernels.enabled()
                and (not c.moe or getattr(self.mlp, "fused_router", None) is not None)
            )
            else None
        )
        h = ops.rms_norm(s, self.mlp_norm, c.eps, h_mc)
        m = ops.rows(self.mlp(h, real_rows) if c.moe else self.mlp(h), n)
        ttnn.deallocate(h)
        out = ttnn.add(s, m, **row_kw)
        ttnn.deallocate(m)
        ttnn.deallocate(s)
        return out

    def prefill(self, x, cos, sin, n=None):
        import ttnn

        h = ops.rms_norm(x, self.attn_norm, self.model.cfg.eps)
        n = x.shape[-2] if n is None else n
        y = self.mix.prefill(h, cos, sin, n)
        ttnn.deallocate(h)
        return self._rest(x, y, n)

    _supports_rar_v2 = True

    def decode(self, x, cos, sin, pos, mcs, *, h_in=None, h_pre=None, next_norm=None, tp4=None):
        import ttnn

        from ..device import chips

        if tp4 is not None:
            return self._decode_tp4(x, cos, sin, pos, mcs, h_in, next_norm, tp4)
        c = self.model.cfg
        users = mcs["users"]
        mlp_dense_ok = (
            self.mlp.can_decode_local(dense_out=True)
            if c.moe
            else (
                getattr(self.mlp, "_glu_weight", None) is not None
                and isinstance(self.mlp.down, kernels.Weight)
                and getattr(self.mlp.down, "_fast", None) is not None
            )
        )
        if (
            users == 1
            and kernels.enabled()
            and h_in is not None
            and next_norm is not None
            and mlp_dense_ok
        ):
            _frn = kernels.fast_rmsnorm_mod()
            l1 = ttnn.L1_MEMORY_CONFIG
            n_ch = getattr(self.model, "n_chips", 1)
            r2n_c = int(os.environ.get("TENSIX_R2N_CORES", "0") or 0) or None
            mlp_tp2_ok = (
                getattr(self.mlp, "mesh_tp", False)
                if c.moe
                else getattr(self.mlp.down, "mesh_axis", "col") == "row"
            )
            mlp_1c_ok = (
                (not getattr(self.mlp, "mesh_tp", False))
                if c.moe
                else (not getattr(self.mlp.down, "mesh_split", False))
            )
            if (
                _frn is not None
                and n_ch == 2
                and getattr(self.mix, "tp", 1) == 2
                and mlp_tp2_ok
                and hasattr(_frn, "reduce2_add_rmsnorm")
                and os.environ.get("TENSIX_TP2_FUSE_R2N", "1") != "0"
                and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
            ):
                y_all, br = self.mix.decode(h_in, cos, sin, pos, mcs, dense_branch=True)
                if br == 2:
                    s, hm = _frn.reduce2_add_rmsnorm(
                        y_all,
                        x,
                        self.mlp_norm,
                        c.eps,
                        cores=r2n_c,
                        memory_config=l1,
                        dense_in=True,
                        dense_x_out=True,
                    )
                    ttnn.deallocate(y_all)
                    ttnn.deallocate(x)
                    m_part = (
                        self.mlp.call_local(hm, mc=l1, dense_out=True)
                        if c.moe
                        else self.mlp(hm, mc=l1, reduce=False, dense_out=True)
                    )
                    ttnn.deallocate(hm)
                    m_all = ttnn.all_gather(
                        m_part, dim=3, memory_config=l1, **ops._ccl_kwargs(ttnn)
                    )
                    ttnn.deallocate(m_part)
                    x_new, h_next = _frn.reduce2_add_rmsnorm(
                        m_all,
                        s,
                        next_norm,
                        c.eps,
                        cores=r2n_c,
                        memory_config=l1,
                        dense_in=True,
                        dense_x_out=True,
                    )
                    ttnn.deallocate(m_all)
                    ttnn.deallocate(s)
                    return x_new, h_next
                out = self._rest(x, y_all, 1)
                return out, None
            if (
                _frn is not None
                and n_ch == 1
                and getattr(self.mix, "tp", 1) == 1
                and mlp_1c_ok
                and hasattr(_frn, "dense_add_rmsnorm")
                and os.environ.get("TENSIX_1C_DENSE_NORM", "1") != "0"
            ):
                y_d, br = self.mix.decode(h_in, cos, sin, pos, mcs, dense_branch=True)
                if br == 1:
                    s, hm = _frn.dense_add_rmsnorm(
                        y_d,
                        x,
                        self.mlp_norm,
                        c.eps,
                        cores=r2n_c,
                        memory_config=l1,
                        dense_x_out=True,
                    )
                    ttnn.deallocate(y_d)
                    ttnn.deallocate(x)
                    m_d = (
                        self.mlp.call_local(hm, mc=l1, dense_out=True)
                        if c.moe
                        else self.mlp(hm, mc=l1, dense_out=True)
                    )
                    ttnn.deallocate(hm)
                    x_new, h_next = _frn.dense_add_rmsnorm(
                        m_d, s, next_norm, c.eps, cores=r2n_c, memory_config=l1, dense_x_out=True
                    )
                    ttnn.deallocate(m_d)
                    ttnn.deallocate(s)
                    return x_new, h_next
                out = self._rest(x, y_d, 1)
                return out, None
        if (
            users == 1
            and chips(x.device()) == 4
            and getattr(self.mix, "tp", 1) == 4
            and getattr(self.mlp, "can_call_local_row", lambda: False)()
        ):
            l1 = ttnn.L1_MEMORY_CONFIG
            if h_in is not None:
                h = h_in
            elif h_pre is not None:
                h = h_pre
            else:
                h = ops.rows(ops.rms_norm(x, self.attn_norm, c.eps, l1), 1)
            y_att = self.mix.decode(h, cos, sin, pos, mcs, local_out=True)
            if h_in is None:
                ttnn.deallocate(h)
            s, hm = ops.reduce_add_rmsnorm_fast(y_att, x, self.mlp_norm, c.eps, mc=l1)
            ttnn.deallocate(x)
            y_mlp = self.mlp.call_local(hm, mc=l1)
            ttnn.deallocate(hm)
            if next_norm is not None:
                x_next, h_next = ops.reduce_add_rmsnorm_fast(y_mlp, s, next_norm, c.eps, mc=l1)
                ttnn.deallocate(s)
                return x_next, h_next
            out = ops.all_reduce_fast(y_mlp, residual=s, mc=l1)
            ttnn.deallocate(s)
            return out

        h_given = h_in if h_in is not None else h_pre
        h_mc = ttnn.L1_MEMORY_CONFIG if users == 1 and kernels.enabled() else None
        h = (
            h_given
            if h_given is not None
            else ops.rows(ops.rms_norm(x, self.attn_norm, c.eps, mc=h_mc), users)
        )
        y = self.mix.decode(h, cos, sin, pos, mcs)
        if h_in is None:
            ttnn.deallocate(h)
        out = self._rest(x, y, users)
        return (out, None) if next_norm is not None else out

    def _decode_tp4(self, x, cos, sin, pos, mcs, h, next_norm, tp4):
        import ttnn

        eps = self.model.cfg.eps
        l1 = ttnn.L1_MEMORY_CONFIG
        norm = tp4.norm.reduce4_add_rmsnorm
        part, branch = self.mix.decode(h, cos, sin, pos, mcs, dense_branch=True)
        if branch != 4:
            raise tp4_dense.DenseDecodeError(
                "the admitted attention producer did not return four partials"
            )
        gather = dict(tp4.plan.gather)
        gathered = ttnn.all_gather(part, dim=3, memory_config=l1, **gather)
        s, hm = norm(gathered, x, self.mlp_norm, eps, dense_x_out=True)
        for buffer in (part, gathered, x):
            ttnn.deallocate(buffer)
        part = self.mlp(hm, mc=l1, reduce=False, dense_out=True)
        ttnn.deallocate(hm)
        gathered = ttnn.all_gather(part, dim=3, memory_config=l1, **gather)
        out_x, h_next = norm(gathered, s, next_norm, eps, dense_x_out=True)
        for buffer in (part, gathered, s):
            ttnn.deallocate(buffer)
        return out_x, h_next


class Qwen35:
    """Qwen3.5 with the Qwen3 prefill, decode, and layer interfaces."""

    _trace_history_rows = 32

    def __init__(
        self,
        export,
        device,
        max_seq=1024,
        layers=None,
        head=True,
        trace=False,
        *,
        tp4_text=True,
    ):
        import ttnn

        from .qwen3 import Qwen3

        if device.arch() != ttnn.device.Arch.BLACKHOLE:
            raise NotImplementedError(
                "Qwen3.5 needs ttnn's Gated Delta Rule ops, which run on Blackhole only for now"
            )
        from ..device import chips

        self.export, self.device, self.max_seq = export, device, max_seq
        self.n_chips = chips(device)
        self.trace, self._trace = trace, None
        self.tower, self.delta = None, 0
        self.cfg = c = Config(export.text_config, moe=export.is_qwen35_moe)
        vc = export.config.get("vision_config")
        has_vision = (
            isinstance(vc, dict)
            and export.config.get("language_model_only") is not True
            and "model.visual.patch_embed.proj.weight" in getattr(export, "weight_map", ())
        )
        self.vision_cfg = VisionConfig(vc, c.dim, require_deepstack=False) if has_vision else None
        self.tp_chips = (
            self.n_chips
            if (
                self.n_chips > 1
                and kernels.enabled()
                and os.environ.get("TENSIX_MESH_HEAD_SHARD", "1") != "0"
            )
            else 1
        )
        assert max_seq % TILE == 0
        ids = range(c.layers) if layers is None else layers
        self.matrix = ops.matrix
        if c.moe:
            ids = sorted(set(ids))
            self.moe_kernels = kernel_modules()
            validate_weights(export, c, ids, head)
            self.device_info = info(device)
            pc_kw = {"n_chips": self.n_chips} if self.n_chips > 1 else {}
            self.moe_rows = prompt_capacity(
                export,
                c,
                ids,
                head,
                max_seq,
                self.device_info,
                ttnn.get_memory_view(device, ttnn.BufferType.DRAM),
                self.moe_kernels[2],
                **pc_kw,
            )
            self.matrix = ShardedWeight
        self.perm = head_perm(c.head_dim, c.rotary)
        self.rope = Qwen35Rope(device, c, max_seq)
        self.layers = {i: Qwen35Layer(self, i) for i in ids}
        self._mcs = {}
        self.mcs = Qwen3.decode_configs(self, 1)
        self.head = self.khead = None
        if head:
            ex = export
            self.embedding = ttnn.as_tensor(
                ex.get(ex.embed_name).to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.final_norm = self.offset_norm(ex.get(f"{ex.prefix}norm.weight"))
            if c.moe:
                head_w = ex.get(ex.head_name)
                if c.dim % TILE == 0:
                    try:
                        self.khead = kernels.FastHead(device, head_w, fmt=ex.head_format)
                    except (ImportError, ValueError, RuntimeError):
                        self.khead = kernels.Head(device, head_w, fmt=ex.head_format)
                else:
                    self.khead = kernels.Head(device, head_w, fmt=ex.head_format)
            else:
                self.head, self.khead = head_for(self, ex, device)

        if trace or kernels.enabled() or ops._is_blackhole(device):
            self._decode_plan = prepare_decode(self)
        if tp4_text:
            tp4_dense.admit(self, "qwen3_5")

    def offset_norm(self, w):
        """The 1 + stored weight used by the layer, q/k and final RMSNorms."""
        if not self.cfg.moe:
            return ops.norm_weight(self.device, w, 1.0)
        import ttnn

        rows = ttnn.as_tensor(
            w.reshape(1, 1, -1, TILE),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return ttnn.to_layout(
            ttnn.typecast(ttnn.add(rows, 1.0), ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT
        )

    def close(self):
        """Release the mesh if this model was admitted for dense TP4."""
        tp4_dense.close(self)

    def prefill_layers(self, x, n=None):
        cos, sin = self.rope.prefill(0, x.shape[-2])
        for i in sorted(self.layers):
            x = self.layers[i].prefill(x, cos, sin, n)
        return x

    def _check_mrope(self):
        c = self.cfg
        half = c.rotary // 2
        if (
            not c.mrope_interleaved
            or not isinstance(c.sections, (tuple, list))
            or len(c.sections) != 3
            or any(type(n) is not int or n < 0 for n in c.sections)
            or sum(c.sections) != half
            or any(n and 3 * (n - 1) + axis >= half for axis, n in enumerate(c.sections) if axis)
        ):
            raise NotImplementedError("unsupported mrope_section for Qwen3.5 vision input")

    def image_inputs(self, tokens, image, observe=None):
        """Encode one still image, splice its visual tokens and build 3D M-RoPE tables."""
        import ttnn

        if self.vision_cfg is None:
            raise NotImplementedError("this export has no vision tower")
        self._check_mrope()
        image.validate(self.export.config, tokens)
        if len(tokens) > self.max_seq:
            raise ValueError("expanded image prompt exceeds max_seq")
        with tp4_dense.request(self, "image inputs"):
            if tp4_dense.admitted(self):
                self.release_trace()
                self._tp4_stock_request = True
            c = self.vision_cfg
            needs_table = not hasattr(self, "embedding")
            if getattr(self, "n_chips", 1) == 1:
                resident = vision_storage(c, 1, self.export) if self.tower is None else 0
                if needs_table:
                    resident += 2 * self.cfg.vocab * self.cfg.dim
                patches = aligned(image.grid[1] * image.grid[2])
                vision_peak = patches * max(32 * c.width, 8 * aligned(c.hidden), 4 * 1536)
                feature_bytes = 2 * aligned(image.count) * c.output
                view = ttnn.get_memory_view(self.device, ttnn.BufferType.DRAM)
                free = view.num_banks * view.total_bytes_free_per_bank
                need = resident + feature_bytes + vision_peak
                if need > free:
                    raise MemoryError(
                        f"Qwen3.5 vision needs {need} bytes, {free} bytes of DRAM free on "
                        f"{info(self.device)}"
                    )
            if self.tower is None:
                self.tower = VisionTower(self.export, self.device, c, kernel=False)
            if needs_table:
                self.embedding = ttnn.as_tensor(
                    self.export.get(self.export.embed_name).to(torch.bfloat16),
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

    def finish_image_prefill(self, tokens, image, x, taps, rotary, delta):
        """Run all Qwen3.5 layers on spliced image+text embeddings and pick the first token."""
        import ttnn

        with tp4_dense.request(self, "image prefill"):
            tp4_dense.stock_request(self)
            n = len(tokens)
            for i in sorted(self.layers):
                x = self.layers[i].prefill(x, *rotary, n)
                if i < len(taps):
                    x = splice(x, taps[i], image.start, add=True)
                    taps[i] = None
            for t in rotary:
                ttnn.deallocate(t)
            last = n - 1
            row = ttnn.slice(x, [0, 0, last, 0], [1, 1, last + 1, self.cfg.dim])
            out = self.greedy(row, 1)[0]
            ttnn.deallocate(x)
            self.delta = delta
            return out

    def check_image_prefill(self, i, x, rotary, tokens):
        """Run layer `i` image prefill with 3D M-RoPE and exact real-row count for GDN."""
        return self.layers[i].prefill(x, *rotary, len(tokens))

    def prefill_hidden(self, tokens):
        """The prompt's KV rows and states, the greedy token after it, and the last layer's rows
        [1, 1, T, dim] (before the final norm; the caller frees them)."""
        import ttnn

        if tp4_dense.admitted(self) and not 1 <= len(tokens) <= self.max_seq:
            raise ValueError("prompt must contain 1..max_seq tokens")
        with tp4_dense.request(self, "prefill"):
            self.release_trace()  # the prefill allocates: a live decode trace could overwrite it
            self.delta = 0
            x = self.prefill_layers(self.embed(self.ids(tokens)), len(tokens))
            last = len(tokens) - 1
            row = ttnn.slice(x, [0, 0, last, 0], [1, 1, last + 1, self.cfg.dim])
            return self.greedy(row, 1)[0], x

    def prefill(self, tokens, *, image=None):
        import ttnn

        if not tp4_dense.admitted(self):
            self.release_trace()
            self.delta = 0
        if not tokens or len(tokens) > self.max_seq:
            raise ValueError("prompt must contain 1..max_seq tokens")
        if image is not None:
            return self.finish_image_prefill(tokens, image, *self.image_inputs(tokens, image))
        if self.vision_cfg is not None:
            cfg = self.export.config
            if cfg.get("video_token_id") in tokens:
                raise NotImplementedError("video is unsupported")
            if any(
                cfg.get(k) in tokens
                for k in ("image_token_id", "vision_start_token_id", "vision_end_token_id")
            ):
                raise ValueError("vision placeholders require an image")
        with tp4_dense.request(self, "prefill"):
            if tp4_dense.admitted(self):
                self._tp4_stock_request = False
            out, x = self.prefill_hidden(tokens)
            ttnn.deallocate(x)
            return out

    def _can_dense_norm_step(self):
        n_ch = getattr(self, "n_chips", 1)
        if (
            not kernels.enabled()
            or not self.layers
            or getattr(self, "final_norm", None) is None
            or not isinstance(self.rope, HfRope)
            or getattr(self.rope, "fp32", False)
        ):
            return False
        if n_ch == 2:
            if (
                os.environ.get("TENSIX_TP2_FUSE_R2N", "1") == "0"
                or os.environ.get("TENSIX_TP2_DENSE_CCL", "1") == "0"
            ):
                return False
        elif n_ch == 1:
            if os.environ.get("TENSIX_1C_DENSE_NORM", "1") == "0":
                return False
        else:
            return False
        _frn = kernels.fast_rmsnorm_mod()
        if _frn is None:
            return False
        if n_ch == 2 and not hasattr(_frn, "reduce2_add_rmsnorm"):
            return False
        if n_ch == 1 and not hasattr(_frn, "dense_add_rmsnorm"):
            return False
        for l in self.layers.values():
            if type(l) is not Qwen35Layer:
                return False
            if self.cfg.moe:
                if not hasattr(l.mlp, "can_decode_local") or not l.mlp.can_decode_local(
                    dense_out=True
                ):
                    return False
                if n_ch == 2 and not getattr(l.mlp, "mesh_tp", False):
                    return False
                if n_ch == 1 and getattr(l.mlp, "mesh_tp", False):
                    return False
            else:
                if getattr(l.mlp, "_glu_weight", None) is None:
                    return False
                if (
                    not isinstance(l.mlp.down, kernels.Weight)
                    or getattr(l.mlp.down, "_fast", None) is None
                ):
                    return False
                if n_ch == 2 and getattr(l.mlp.down, "mesh_axis", "col") != "row":
                    return False
                if n_ch == 1 and getattr(l.mlp.down, "mesh_split", False):
                    return False
            mix = l.mix
            if isinstance(mix, GatedAttention):
                if (
                    mix.attn_prep_k is None
                    or not isinstance(mix.wo, kernels.Weight)
                    or getattr(mix.wo, "_fast", None) is None
                ):
                    return False
                out_w = mix.wo
            elif isinstance(mix, GatedDeltaNet):
                if (
                    mix.gdn_decode_k is None
                    or not isinstance(mix.wout, kernels.Weight)
                    or getattr(mix.wout, "_fast", None) is None
                ):
                    return False
                out_w = mix.wout
            else:
                return False
            if n_ch == 2:
                if getattr(mix, "tp", 1) != 2 or getattr(out_w, "mesh_axis", "col") != "row":
                    return False
            else:
                if getattr(mix, "tp", 1) != 1 or getattr(out_w, "mesh_split", False):
                    return False
        return True

    def _dense_tp4_layers(self):
        n_ch = getattr(self, "n_chips", 1)
        if (
            not kernels.enabled()
            or not self.layers
            or getattr(self, "final_norm", None) is None
            or not isinstance(self.rope, HfRope)
            or getattr(self.rope, "fp32", False)
        ):
            return False
        if n_ch != 4 or self.cfg.moe:
            return False
        frn = kernels.fast_rmsnorm_mod()
        if frn is None or not hasattr(frn, "reduce4_add_rmsnorm"):
            return False
        for layer in self.layers.values():
            if type(layer) is not Qwen35Layer:
                return False
            if (
                getattr(layer.mlp, "_glu_weight", None) is None
                or not isinstance(layer.mlp.down, kernels.Weight)
                or getattr(layer.mlp.down, "mesh_axis", "col") != "row"
                or not getattr(layer.mlp.down, "_fast", None)
                or layer.mlp.down._fast.get("mesh_chips") != 4
            ):
                return False
            mix = layer.mix
            if isinstance(mix, GatedAttention):
                if (
                    mix.attn_prep_k is None
                    or not isinstance(mix.wo, kernels.Weight)
                    or getattr(mix.wo, "_fast", None) is None
                ):
                    return False
                out_w = mix.wo
            elif isinstance(mix, GatedDeltaNet):
                if (
                    mix.gdn_decode_k is None
                    or not isinstance(mix.wout, kernels.Weight)
                    or getattr(mix.wout, "_fast", None) is None
                ):
                    return False
                out_w = mix.wout
            else:
                return False
            if (
                getattr(mix, "tp", 1) != 4
                or getattr(out_w, "mesh_axis", "col") != "row"
                or out_w._fast.get("mesh_chips") != 4
            ):
                return False
        return True

    @planned_decode
    def _decode_step(self, ids, cur, idx):
        """Decode a token with the admitted TP4 path or the existing single-row paths."""
        import ttnn

        from .qwen3 import Qwen3

        tp4 = tp4_dense.selected(self)
        if tp4 is None and not self._can_dense_norm_step():
            return Qwen3._decode_step(self, ids, cur, idx)
        l1 = ttnn.L1_MEMORY_CONFIG
        x = self.embed(ids, rows=1, mc=l1)
        mcs = self.decode_configs(1)
        cos = ttnn.unsqueeze_to_4D(
            ttnn.embedding(idx, self.rope.cos_rows, layout=ttnn.TILE_LAYOUT, memory_config=l1)
        )
        sin = ttnn.unsqueeze_to_4D(
            ttnn.embedding(idx, self.rope.sin_rows, layout=ttnn.TILE_LAYOUT, memory_config=l1)
        )
        ids_l = sorted(self.layers)
        h = ops.rows(ops.rms_norm(x, self.layers[ids_l[0]].attn_norm, self.cfg.eps, mc=l1), 1)
        for k, i in enumerate(ids_l):
            next_w = self.layers[ids_l[k + 1]].attn_norm if k + 1 < len(ids_l) else self.final_norm
            if tp4 is not None:
                x, h_next = self.layers[i].decode(
                    x, cos, sin, cur, mcs, h_in=h, next_norm=next_w, tp4=tp4
                )
                ttnn.deallocate(h)
                h = h_next
                continue
            res = self.layers[i].decode(x, cos, sin, cur, mcs, h_in=h, next_norm=next_w)
            ttnn.deallocate(h)
            if isinstance(res, tuple) and res[1] is not None:
                x, h = res
            else:
                x = res[0] if isinstance(res, tuple) else res
                h = ops.rows(ops.rms_norm(x, next_w, self.cfg.eps, mc=l1), 1)
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
        ttnn.deallocate(x)
        top = self._head_top1(h)
        ttnn.deallocate(h)
        return top

    def verify(self, tokens, pos):
        """Verify draft tokens using the dense family's recurrent state history."""
        from .qwen3 import Qwen3

        if self.cfg.moe:
            raise NotImplementedError("Qwen3.5 MoE does not support speculative verification")
        if not tp4_dense.admitted(self):
            return Qwen3.verify(self, tokens, pos)
        with tp4_dense.request(self, "speculative verification"):
            tp4_dense.stock_request(self)
            return Qwen3.verify(self, tokens, pos)


class Mtp:
    """Qwen3.5's multi-token prediction module, drafting on the device: fc over
    [pre_fc_norm_embedding(embedding of the next token); pre_fc_norm_hidden(the model's row after
    its final norm)], one gated full-attention layer with its own paged KV cache, mtp.norm, then
    the model's head (not its final norm) and argmax, as vLLM's Qwen3-Next MTP. Its matrices are
    bf16 in the export (quant4.json does not list them) and are packed at fmt (bf16 by default:
    exact)."""

    def __init__(self, model, fmt="bf16"):
        ex, dev = model.export, model.device
        if ex.is_qwen35_moe:
            raise NotImplementedError("MTP drafting is unsupported for Qwen3.5 MoE")
        self.model = model
        self.fc = ops.matrix(dev, ex.get("mtp.fc.weight"), fmt)
        self.norm_e = ops.norm_weight(dev, ex.get("mtp.pre_fc_norm_embedding.weight"), 1.0)
        self.norm_h = ops.norm_weight(dev, ex.get("mtp.pre_fc_norm_hidden.weight"), 1.0)
        self.norm = ops.norm_weight(dev, ex.get("mtp.norm.weight"), 1.0)
        self.layer = Qwen35Layer(model, -1, prefix="mtp.layers.0.", fmt=fmt)

    def rows(self, hidden, tokens, pos, chained=False):
        """hidden [1, 1, n, dim]: the model's last-layer rows (before its final norm, which is
        applied here) at positions pos .. pos + n - 1, or with chained the MTP's own normed rows of
        the step before; tokens: the token after each. The rows go through fc, the MTP layer
        (writing its KV at those positions: a prompt from position 0 as a prefill, at most 8 rows
        later as a decode of n users) and mtp.norm. Returns (the normed rows, the draft id after
        the last row)."""
        import ttnn

        m, c = self.model, self.model.cfg
        n = len(tokens)
        prompt = pos == 0
        e = m.embed(m.ids(tokens), rows=None if prompt else n)
        # the hidden rows after the model's final norm, as vLLM feeds the MTP (KL against
        # the model's next row 0.65 with it, 0.82 without, in transformers on a 69-token text); a
        # chained step's rows are the MTP's own, already normed
        hn = hidden if chained else ops.rms_norm(hidden, m.final_norm, c.eps)
        cat = ttnn.concat(
            [ops.rms_norm(e, self.norm_e, c.eps), ops.rms_norm(hn, self.norm_h, c.eps)], dim=-1
        )
        ttnn.deallocate(e)
        if not chained:
            ttnn.deallocate(hn)
        x = ops.linear(cat, self.fc)
        ttnn.deallocate(cat)
        if prompt:
            cos, sin = m.rope.prefill(0, x.shape[-2])
            y = self.layer.prefill(x, cos, sin, n)
        else:
            mcs = m.decode_configs(n)
            p = torch.arange(pos, pos + n, dtype=torch.int32)
            cur = ttnn.from_torch(p, dtype=ttnn.int32, device=m.device)
            idx = ttnn.from_torch(
                p.reshape(1, n), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m.device
            )
            cos, sin = m.rope.decode(idx, mcs["rope"])
            y = self.layer.decode(x, cos, sin, cur, mcs)
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
        y = ops.rms_norm(y, self.norm, c.eps)
        # the MTP's own norm, then the shared head (not the model's final norm)
        draft = m.greedy_normed(ttnn.slice(y, [0, 0, n - 1, 0], [1, 1, n, c.dim]), 1)[0]
        return y, draft

    def draft(self, hidden, tokens, pos, k):
        """rows(), then k - 1 chained steps, each on the previous call's last normed row and its
        draft: the k draft tokens after tokens[-1]."""
        import ttnn

        y, d = self.rows(hidden, tokens, pos)
        out, p, n = [d], pos + len(tokens), len(tokens)
        for _ in range(k - 1):
            # a slice of the whole tensor may be the tensor itself: y is freed after its use
            last = ttnn.slice(y, [0, 0, n - 1, 0], [1, 1, n, y.shape[-1]])
            y_next, d = self.rows(last, [d], p, chained=True)
            ttnn.deallocate(y)
            y = y_next
            out.append(d)
            p, n = p + 1, 1
        ttnn.deallocate(y)
        return out


def _borrow():
    """Qwen35 takes Qwen3's device-side helpers (ids, embed, positions, decode, head, prefill,
    traces), which only touch the attributes both classes set."""
    from .qwen3 import Qwen3

    for name in (
        "ids",
        "embed",
        "position",
        "decode_layers",
        "_decode_layers",
        "_prefill_position",
        "_decode_position",
        "_top1",
        "_head_top1",
        "_read_top1",
        "_norm_final",
        "greedy",
        "greedy_normed",
        "decode_configs",
        "kv_source",
        "check_prefill",
        "check_decode",
    ):
        setattr(Qwen35, name, getattr(Qwen3, name))
    Qwen35.decode = tp4_dense.decode(Qwen3.decode)
    Qwen35.decode_traced = tp4_dense.decode(Qwen3.decode_traced)
    Qwen35.release_trace = tp4_dense.release_trace

    def commit(self, a):
        """Keep the first a rows of the last verify (the attention layers' rows past them are
        written over later)."""
        for layer in self.layers.values():
            if layer.kind == GDN:
                layer.mix.commit(a)

    Qwen35.commit = commit


_borrow()
