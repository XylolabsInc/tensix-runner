# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3 dense (Qwen3-0.6B to Qwen3-32B) on one chip.

Each decoder layer: RMSNorm, attention with grouped KV heads, a per-head RMSNorm on q and k
(q_norm, k_norm) and HF-style RoPE, then RMSNorm and a SwiGLU MLP, each with its residual add.
q, k and v are one matrix ([q | k | v] along the output, whole tiles: exact). The KV cache is paged
(kv.PagedKV), bf16, one per layer.

The Llama family skips q/k RMSNorm and uses Llama 3 RoPE scaling where the config declares it.
Phi-4 Mini uses LongRoPE on the Llama path, with frequencies chosen once from the allocated
context length (short through 4096 and long from 4128).
Qwen2 uses the same decoder with a biased qkv projection and skips q/k RMSNorm.
Ministral 3 uses YaRN and position-dependent query scaling on the Llama path.

Hunyuan uses the shared decoder with fixed-alpha NTK RoPE and applies q/k RMSNorm after rotation.

Prefill takes the prompt from position 0 in one pass (its length padded to a multiple of 32);
decode takes one token at a position. Both run eagerly here; the embedding lookup, the RoPE rows,
the head and its argmax run on the device, and only token ids and positions cross to it."""

import math
import os
from types import MappingProxyType

import torch

from .. import kernels, ops
from ..device import decode_planned, planned_decode, prepare_decode, worker_grid
from ..kv import PagedKV
from ..rope import HfRope, inv_freq, longrope_gain
from .llama_memory import LlamaMemory

TILE = 32


class Qwen3Layer:
    _pack_options = MappingProxyType({})
    _qk_norm_names = ("self_attn.q_norm", "self_attn.k_norm")
    _norm_names = ("input_layernorm", "post_attention_layernorm")
    _norm_after_rope = False
    # The speech decoder scales each branch before its residual add and bounds its context.
    attn_scale = mlp_scale = window = None

    def __init__(self, model, i):
        ex, dev, c = model.export, model.device, model.cfg
        self.model, self.i = model, i
        p = f"{ex.prefix}layers.{i}."

        def fmt(proj):
            return ex.formats[(i, proj)]

        from ..device import chips

        n_chips = chips(dev)
        plan = (
            ops.tp_head_plan(c.heads, c.kv_heads, c.head_dim, n_chips)
            if (
                n_chips > 1
                and type(self) is Qwen3Layer
                and not self._norm_after_rope
                and self.window is None
                and os.environ.get("TENSIX_MESH_HEAD_SHARD", "1") != "0"
            )
            else None
        )
        self.head_sharded = plan is not None
        if self.head_sharded:
            self.local_heads, self.local_kv_heads, self._kv_slices = plan
        else:
            self.local_heads, self.local_kv_heads, self._kv_slices = c.heads, c.kv_heads, None
        self.wqkv = self._load_qkv(p, fmt)
        self.o_fmt = fmt("self_attn.o_proj")
        g = ex.get
        projection = self._projection_weight
        o_w = projection(p, "self_attn.o_proj")
        if self.head_sharded:
            if kernels.enabled() and kernels.fast_linear_mod() is not None:
                self.wo = kernels.Weight(dev, o_w, self.o_fmt, mesh_axis="row")
            else:
                self.head_sharded = False
                self.local_heads = c.heads
                self.local_kv_heads = c.kv_heads
                self.wqkv = self._load_qkv(p, fmt)
                self.wo = ops.matrix(dev, o_w, self.o_fmt, **self._pack_options)
        else:
            self.wo = ops.matrix(dev, o_w, self.o_fmt, **self._pack_options)
        # A model may rename the two norms and keep this exact layer type (and its fast paths).
        attn_norm, mlp_norm = getattr(model, "layer_norm_names", None) or self._norm_names
        self.attn_norm = ops.norm_weight(dev, g(f"{p}{attn_norm}.weight"))
        self.mlp_norm = ops.norm_weight(dev, g(f"{p}{mlp_norm}.weight"))
        self.q_norm_tile = self.k_norm_tile = None
        if c.qk_norm:
            q_name, k_name = self._qk_norm_names
            qn_raw = g(f"{p}{q_name}.weight")
            kn_raw = g(f"{p}{k_name}.weight")
            self.q_norm = ops.norm_weight(dev, qn_raw)
            self.k_norm = ops.norm_weight(dev, kn_raw)
            if kernels.enabled():
                import ttnn

                self.q_norm_tile = ttnn.as_tensor(
                    qn_raw.to(torch.bfloat16).reshape(1, 1, 1, c.head_dim).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                self.k_norm_tile = ttnn.as_tensor(
                    kn_raw.to(torch.bfloat16).reshape(1, 1, 1, c.head_dim).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
        self.mlp = ops.SwiGLU(
            dev,
            projection(p, "mlp.gate_proj"),
            projection(p, "mlp.up_proj"),
            projection(p, "mlp.down_proj"),
            [fmt(f"mlp.{n}_proj") for n in ("gate", "up", "down")],
            **self._pack_options,
        )
        self.kv = None
        self.attn_prep_k = None
        if not getattr(model, "_embedding_only", False):
            self.kv = PagedKV(dev, self.local_kv_heads, c.head_dim, model.max_seq)
            if c.phi4:
                self.kv.table()
            if (
                type(self) is Qwen3Layer
                and kernels.enabled()
                and not self._norm_after_rope
                and self.window is None
                and isinstance(self.wqkv, kernels.Weight)
                and 1 <= self.local_heads <= 64
                and 1 <= self.local_kv_heads <= 32
                and c.head_dim % (2 * TILE) == 0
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

    def _projection_weight(self, prefix, proj):
        """Read one stored projection before packing it."""
        return self.model.export.get(prefix + proj + ".weight")

    def _load_qkv(self, prefix, fmt):
        """Pack the three projection weights as one matrix at their shared format."""
        from ..device import chips

        i = self.i
        qkv_fmts = {fmt(f"self_attn.{n}_proj") for n in "qkv"}
        assert len(qkv_fmts) == 1, f"layer {i}: q, k and v in different formats {qkv_fmts}"
        self.qkv_fmt = qkv_fmts.pop()
        q_w, k_w, v_w = [self._projection_weight(prefix, f"self_attn.{n}_proj") for n in "qkv"]
        if getattr(self, "head_sharded", False):
            n_chips = chips(self.model.device)
            hd = self.model.cfg.head_dim
            qs = q_w.chunk(n_chips, dim=0)
            ks = [k_w[s0 * hd : s1 * hd] for s0, s1 in self._kv_slices]
            vs = [v_w[s0 * hd : s1 * hd] for s0, s1 in self._kv_slices]
            wqkv = torch.cat(
                [torch.cat((qs[r], ks[r], vs[r]), dim=0) for r in range(n_chips)], dim=0
            )
        else:
            wqkv = torch.cat([q_w, k_w, v_w])
        return ops.matrix(self.model.device, wqkv, self.qkv_fmt, **self._pack_options)

    def _project_qkv(self, x, decode=False):
        """Project the normalized rows before splitting them into heads."""
        import ttnn

        mc = ttnn.L1_MEMORY_CONFIG if decode else None
        if getattr(self, "head_sharded", False):
            fid = ops.fidelity_for(self.qkv_fmt)
            out_mc = mc or ttnn.DRAM_MEMORY_CONFIG
            if isinstance(self.wqkv, kernels.Weight):
                return self.wqkv(x, fid, out_mc)
            return ttnn.linear(
                x,
                self.wqkv,
                compute_kernel_config=ops.compute_config(fid, matmul=True, device=x.device()),
                memory_config=out_mc,
            )
        return ops.linear(x, self.wqkv, ops.fidelity_for(self.qkv_fmt), mc)

    def _head_norm(self, x, w, decode):
        """q_norm or k_norm over each head's head_dim (decode heads are height sharded)."""
        import ttnn

        eps = self.model.cfg.eps
        if not decode:
            return ops.rms_norm(x, w, eps)
        mc = x.memory_config()
        y = ops.rms_norm(
            ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG), w, eps, ttnn.L1_MEMORY_CONFIG
        )
        return ttnn.to_memory_config(y, mc)

    def _rotate(self, x, cos, sin, decode):
        """Rotate the prefill or decode heads using their matching cosine and sine rows."""
        import ttnn

        return ttnn.experimental.rotary_embedding_hf(x, cos, sin, is_decode_mode=decode)

    def _rotate_qk(self, q, k, cos, sin, decode):
        """Rotate Q and K and apply any per-head norms in the checkpoint's order."""
        norm = self.model.cfg.qk_norm
        if norm and not self._norm_after_rope:
            q = self._head_norm(q, self.q_norm, decode)
            k = self._head_norm(k, self.k_norm, decode)
        q = self._rotate(q, cos, sin, decode)
        k = self._rotate(k, cos, sin, decode)
        if norm and self._norm_after_rope:
            q = self._head_norm(q, self.q_norm, decode)
            k = self._head_norm(k, self.k_norm, decode)
        return q, k

    def _sdpa(self, q, k, v):
        """Attend to the causal prefill context, applying this layer's window when configured."""
        import ttnn

        return ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=self.model.cfg.attention_scale,
            compute_kernel_config=ops.compute_config("hifi4"),
            program_config=ops.sdpa_config(self.model.device),
            **({"sliding_window_size": self.window} if self.window is not None else {}),
        )

    def _prefill_attention(self, q, k, v):
        """Save the prefill keys and values for the following decode steps."""
        if self.kv is not None:
            self.kv.fill(k, v)
        return self._sdpa(q, k, v)

    def _decode_attention(self, q, k, v, pos, users):
        """Write the new rows before attending through each user's current position."""
        import ttnn

        self.kv.update(k, v, pos, users)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        return self.kv.attend(
            q, pos, self.model.cfg.attention_scale, ops.compute_config("hifi4"), users
        )

    def _input_norm(self, x):
        return ops.rms_norm(x, self.attn_norm, self.model.cfg.eps)

    def prefill(self, x, cos, sin, q_scale=None):
        """x [1, 1, T, dim] from position 0; fills the KV cache's first T rows."""
        import ttnn

        c = self.model.cfg
        h = self._input_norm(x)
        qkv = self._project_qkv(h)
        ttnn.deallocate(h)
        lh = getattr(self, "local_heads", c.heads)
        lkv = getattr(self, "local_kv_heads", c.kv_heads)
        q, k, v = ops.split_qkv(qkv, lh, lkv)
        ttnn.deallocate(qkv)
        q, k = self._rotate_qk(q, k, cos, sin, False)
        if q_scale is not None:
            q = ttnn.multiply(q, q_scale)
        a = self._prefill_attention(q, k, v)
        for t in (q, k, v):
            ttnn.deallocate(t)
        o = ops.join_heads(a)
        ttnn.deallocate(a)
        return self._rest(x, o)

    def decode(self, x, cos, sin, pos, mcs, q_scale=None, *, h_in=None, h_pre=None, next_norm=None):
        """x [1, 1, 32, dim] (row 0 the token) at the position in pos (int32 [1] on the device)."""
        import ttnn

        c = self.model.cfg
        users = mcs["users"]  # one decode row, or a verify's T rows as T users
        if h_in is not None:
            qkv = self._project_qkv(h_in, decode=True)
        elif h_pre is not None:
            qkv = self._project_qkv(h_pre, decode=True)
            ttnn.deallocate(h_pre)
        else:
            if (
                users == 1
                and isinstance(self.wqkv, kernels.Weight)
                and (type(self) is Qwen3Layer or type(self).__dict__.get("_l1_input_norm", False))
            ):
                h = ops.rows(ops.rms_norm(x, self.attn_norm, c.eps, ttnn.L1_MEMORY_CONFIG), 1)
            else:
                h = ops.rows(self._input_norm(x), users)
            qkv = self._project_qkv(h, decode=True)
            ttnn.deallocate(h)
        if getattr(self, "attn_prep_k", None) is not None and users == 1 and q_scale is None:
            l1 = ttnn.L1_MEMORY_CONFIG
            lh = getattr(self, "local_heads", c.heads)
            lkv = getattr(self, "local_kv_heads", c.kv_heads)
            use_sdpa_sink = (
                type(self) is Qwen3Layer
                and type(self.kv) is PagedKV
                and lkv >= 1
                and lh % lkv == 0
                and lh // lkv <= TILE
                and c.head_dim % TILE == 0
                and os.environ.get("TENSIX_QWEN3_SDPA_SINK", "1") != "0"
            )
            sdpa_mod = None
            if use_sdpa_sink:
                try:
                    from attention import sdpa_sink as _ss

                    if hasattr(_ss, "paged_sdpa_sink_decode"):
                        sdpa_mod = _ss
                except ImportError:
                    sdpa_mod = None
            q_mc = l1 if sdpa_mod is not None else ttnn.DRAM_MEMORY_CONFIG
            cos_i = (
                ttnn.sharded_to_interleaved(cos, q_mc) if cos.memory_config().is_sharded() else cos
            )
            sin_i = (
                ttnn.sharded_to_interleaved(sin, q_mc) if sin.memory_config().is_sharded() else sin
            )
            hpc = kernels.attn_hpc(qkv.device(), lh, lkv, c.head_dim)
            cs = kernels.attn_col_split(
                qkv.device(), lh, lkv, c.head_dim, rotary_dim=c.head_dim, hpc=hpc
            )
            q_out, _, _, _ = self.attn_prep_k.attention_prep(
                ops.rows(qkv, 1),
                cos_i,
                sin_i,
                self.q_norm_tile if c.qk_norm else None,
                self.k_norm_tile if c.qk_norm else None,
                heads=lh,
                kv_heads=lkv,
                head_dim=c.head_dim,
                rotary_dim=c.head_dim,
                gate="none",
                q_norm=c.qk_norm,
                k_norm=c.qk_norm,
                eps=c.eps,
                memory_config=q_mc,
                cache={"k": self.kv.k, "v": self.kv.v, "pos": pos, "page_table": self.kv.table(1)},
                heads_per_core=hpc,
                col_split=cs,
            )
            ttnn.deallocate(qkv)
            if cos_i is not cos:
                ttnn.deallocate(cos_i)
            if sin_i is not sin:
                ttnn.deallocate(sin_i)
            if sdpa_mod is not None:
                grid = worker_grid(self.model.device)
                max_sp = max(1, (grid.x * grid.y) // lkv)
                sp_env = int(os.environ.get("TENSIX_QWEN3_SDPA_SPLITS", "0") or 0)
                splits = min(sp_env if sp_env > 0 else 12, max_sp)
                o = sdpa_mod.paged_sdpa_sink_decode(
                    q_out,
                    self.kv.k,
                    self.kv.v,
                    pos,
                    self.kv.table(1),
                    heads=lh,
                    kv_heads=lkv,
                    head_dim=c.head_dim,
                    scale=c.attention_scale,
                    sinks=None,
                    splits=splits,
                    memory_config=l1,
                )
                ttnn.deallocate(q_out)
                return self._rest(x, o, next_norm=next_norm)
            a = self.kv.attend(q_out, pos, c.attention_scale, ops.compute_config("hifi4"), 1)
            ttnn.deallocate(q_out)
            o = self.attn_prep_k.gated_join(
                a,
                None,
                heads=lh,
                head_dim=c.head_dim,
                memory_config=l1,
            )
            ttnn.deallocate(a)
            return self._rest(x, o, next_norm=next_norm)
        qkv = ttnn.reshape(qkv, (1, 1, users, qkv.shape[-1]), (1, 1, TILE, qkv.shape[-1]))
        lh = getattr(self, "local_heads", c.heads)
        lkv = getattr(self, "local_kv_heads", c.kv_heads)
        q, k, v = ops.split_qkv(qkv, lh, lkv, mcs["heads"])
        ttnn.deallocate(qkv)
        q, k = self._rotate_qk(q, k, cos, sin, True)
        if q_scale is not None:
            mc = q.memory_config()
            q = ttnn.to_memory_config(q, ttnn.L1_MEMORY_CONFIG)
            q = ttnn.multiply(q, q_scale, memory_config=ttnn.L1_MEMORY_CONFIG)
            q = ttnn.to_memory_config(q, mc)
        if (
            users == 1
            and kernels.enabled()
            and type(self)._decode_attention is Qwen3Layer._decode_attention
            and type(self.kv) is PagedKV
            and lkv >= 1
            and lh % lkv == 0
            and lh // lkv <= TILE
            and c.head_dim % TILE == 0
            and os.environ.get("TENSIX_QWEN3_SDPA_SINK", "1") != "0"
        ):
            try:
                from attention import sdpa_sink as _ss
            except ImportError:
                _ss = None
            if _ss is not None and hasattr(_ss, "paged_sdpa_sink_decode"):
                l1 = ttnn.L1_MEMORY_CONFIG
                self.kv.update(k, v, pos, 1)
                ttnn.deallocate(k)
                ttnn.deallocate(v)
                q_l1 = ttnn.sharded_to_interleaved(q, l1) if q.memory_config().is_sharded() else q
                if q_l1 is not q:
                    ttnn.deallocate(q)
                grid = worker_grid(self.model.device)
                max_sp = max(1, (grid.x * grid.y) // lkv)
                sp_env = int(os.environ.get("TENSIX_QWEN3_SDPA_SPLITS", "0") or 0)
                splits = min(sp_env if sp_env > 0 else (1 if self.window else 12), max_sp)
                o = _ss.paged_sdpa_sink_decode(
                    q_l1,
                    self.kv.k,
                    self.kv.v,
                    pos,
                    self.kv.table(1),
                    heads=lh,
                    kv_heads=lkv,
                    head_dim=c.head_dim,
                    scale=c.attention_scale,
                    sinks=None,
                    sliding_window=self.window or 0,
                    splits=splits,
                    memory_config=l1,
                )
                ttnn.deallocate(q_l1)
                return self._rest(x, o, next_norm=next_norm)
        a = self._decode_attention(q, k, v, pos, users)
        ttnn.deallocate(q)
        a = ttnn.to_memory_config(a, mcs["sdpa_out"])
        o = ops.join_heads(a, lh)
        ttnn.deallocate(a)
        o = ops.rows(ttnn.to_memory_config(o, ttnn.DRAM_MEMORY_CONFIG), users)
        return self._rest(x, o, next_norm=next_norm)

    def _rest(self, x, o, *, next_norm=None):
        """The output projection, the residual adds and the MLP."""
        import ttnn

        from ..device import chips

        c = self.model.cfg
        n = x.shape[-2]  # both sides of each add at x's rows
        fuse_res = (
            n <= TILE
            and c.residual_multiplier == 1.0
            and self.attn_scale is None
            and self.mlp_scale is None
            and isinstance(self.wo, kernels.Weight)
            and x.dtype == ttnn.bfloat16
        )
        if (
            fuse_res
            and next_norm is not None
            and x.memory_config().buffer_type == ttnn.BufferType.L1
        ):
            from dense_reader import fast_rmsnorm as _frn

            l1 = ttnn.L1_MEMORY_CONFIG
            n_ch = getattr(self.model, "n_chips", 1)
            r2n_c = int(os.environ.get("TENSIX_R2N_CORES", "0") or 0) or None
            if (
                n_ch == 2
                and getattr(self.wo, "mesh_split", False)
                and getattr(self.wo, "mesh_axis", "col") == "row"
                and getattr(self.wo, "_fast", None) is not None
                and hasattr(_frn, "reduce2_add_rmsnorm")
                and os.environ.get("TENSIX_TP2_FUSE_R2N", "1") != "0"
                and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
            ):
                y_part = ops.linear(
                    o, self.wo, ops.fidelity_for(self.o_fmt), l1, reduce=False, dense_out=True
                )
                ttnn.deallocate(o)
                y_all = ttnn.all_gather(y_part, dim=3, memory_config=l1, **ops._ccl_kwargs(ttnn))
                ttnn.deallocate(y_part)
                s, h = _frn.reduce2_add_rmsnorm(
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
                m_part = self.mlp(h, mc=l1, reduce=False, dense_out=True)
                ttnn.deallocate(h)
                m_all = ttnn.all_gather(m_part, dim=3, memory_config=l1, **ops._ccl_kwargs(ttnn))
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
            if (
                n_ch == 1
                and not getattr(self.wo, "mesh_split", False)
                and getattr(self.wo, "_fast", None) is not None
                and hasattr(_frn, "dense_add_rmsnorm")
                and os.environ.get("TENSIX_1C_DENSE_NORM", "1") != "0"
            ):
                y_d = ops.linear(o, self.wo, ops.fidelity_for(self.o_fmt), l1, dense_out=True)
                ttnn.deallocate(o)
                s, h = _frn.dense_add_rmsnorm(
                    y_d, x, self.mlp_norm, c.eps, cores=r2n_c, memory_config=l1, dense_x_out=True
                )
                ttnn.deallocate(y_d)
                ttnn.deallocate(x)
                m_d = self.mlp(h, mc=l1, dense_out=True)
                ttnn.deallocate(h)
                x_new, h_next = _frn.dense_add_rmsnorm(
                    m_d, s, next_norm, c.eps, cores=r2n_c, memory_config=l1, dense_x_out=True
                )
                ttnn.deallocate(m_d)
                ttnn.deallocate(s)
                return x_new, h_next
        if fuse_res:
            if (
                n == 1
                and chips(x.device()) == 4
                and getattr(self.wo, "mesh_split", False)
                and getattr(self.wo, "mesh_axis", "col") == "row"
            ):
                l1 = ttnn.L1_MEMORY_CONFIG
                y_att = self.wo(o, ops.fidelity_for(self.o_fmt), l1)
                ttnn.deallocate(o)
                s, h = ops.reduce_add_rmsnorm_fast(y_att, x, self.mlp_norm, c.eps, mc=l1)
                ttnn.deallocate(x)
                if next_norm is not None and self.mlp.can_call_local_row():
                    y_mlp = self.mlp.call_local(h, mc=l1)
                    ttnn.deallocate(h)
                    x_next, h_next = ops.reduce_add_rmsnorm_fast(y_mlp, s, next_norm, c.eps, mc=l1)
                    ttnn.deallocate(s)
                    return x_next, h_next
                out_mc = l1 if next_norm is not None else ttnn.DRAM_MEMORY_CONFIG
                out = self.mlp(h, residual=s, mc=out_mc)
                ttnn.deallocate(h)
                ttnn.deallocate(s)
                return (out, None) if next_norm is not None else out
            res_mc = (
                ttnn.L1_MEMORY_CONFIG
                if (n == 1 and x.memory_config().buffer_type == ttnn.BufferType.L1)
                else None
            )
            s = ops.linear(o, self.wo, ops.fidelity_for(self.o_fmt), res_mc, residual=x)
            ttnn.deallocate(o)
            ttnn.deallocate(x)
            h = ops.rms_norm(s, self.mlp_norm, c.eps, ttnn.L1_MEMORY_CONFIG)
            if (
                next_norm is not None
                and n == 1
                and chips(s.device()) == 4
                and self.mlp.can_call_local_row()
            ):
                l1 = ttnn.L1_MEMORY_CONFIG
                y_mlp = self.mlp.call_local(h, mc=l1)
                ttnn.deallocate(h)
                x_next, h_next = ops.reduce_add_rmsnorm_fast(y_mlp, s, next_norm, c.eps, mc=l1)
                ttnn.deallocate(s)
                return x_next, h_next
            out = self.mlp(h, residual=s, mc=res_mc)
            ttnn.deallocate(h)
            ttnn.deallocate(s)
            return (out, None) if next_norm is not None else out
        y = ops.linear(o, self.wo, ops.fidelity_for(self.o_fmt))
        y = ops.rows(ops.scale(y, c.residual_multiplier), n)
        ttnn.deallocate(o)
        if self.attn_scale is not None:
            y = ttnn.multiply(y, self.attn_scale)
        s = ttnn.add(x, y)
        ttnn.deallocate(y)
        ttnn.deallocate(x)  # the layer's input, made by the step before it
        h = ops.rms_norm(s, self.mlp_norm, c.eps)
        m = ops.rows(ops.scale(self.mlp(h), c.residual_multiplier), n)
        ttnn.deallocate(h)
        if self.mlp_scale is not None:
            m = ttnn.multiply(m, self.mlp_scale)
        out = ttnn.add(s, m)
        ttnn.deallocate(m)
        ttnn.deallocate(s)
        return (out, None) if next_norm is not None else out


def _check_llama_decoder(tc, family="the Llama family"):
    """Refuse options the shared dense decoder does not implement."""
    if tc.get("sliding_window") is not None:
        raise NotImplementedError(f"{family} does not support sliding_window")
    for key in ("attention_bias", "mlp_bias"):
        if tc.get(key):
            raise NotImplementedError(f"{family} does not support {key}")
    act = tc.get("hidden_act", "silu")
    if act != "silu":
        raise NotImplementedError(f"{family}'s hidden_act must be silu, got {act!r}")


def _checked_rope(tc, family):
    """Merge the RoPE parameters after checking the shared dense decoder's config."""
    _check_llama_decoder(tc, family)
    return {**(tc.get("rope_scaling") or {}), **(tc.get("rope_parameters") or {})}


def _llama_rope(tc):
    """The Llama family's RoPE base and scaling parameters, after checking the decoder config."""
    rope = _checked_rope(tc, "the Llama family")
    kind = rope.get("rope_type", "default")
    if kind not in ("default", "llama3", "longrope"):
        raise NotImplementedError(f"the Llama family does not support rope_type {kind!r}")
    partial = rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0))
    if type(partial) not in (int, float) or partial != 1.0:
        raise NotImplementedError(
            f"the Llama family does not support partial_rotary_factor {partial!r}"
        )
    return rope.get("rope_theta", tc.get("rope_theta") or 1e6), rope if kind != "default" else None


def _qwen3_rope(tc):
    """Read both text export layouts. Only full-head, fixed frequencies fit these tables."""
    params = {}
    for field in ("rope_scaling", "rope_parameters"):
        spec = tc.get(field)
        if spec is None:
            continue
        if not isinstance(spec, dict):
            raise TypeError(f"Qwen3 requires a mapping for {field}")
        for key, value in spec.items():
            key = "rope_type" if key == "type" else key
            if key not in ("rope_type", "rope_theta", "partial_rotary_factor", "factor"):
                raise NotImplementedError(f"Qwen3 does not support {field}.{key}")
            if key in params and params[key] != value:
                raise ValueError(f"Qwen3 conflicting {key} values")
            params[key] = value
    for source in (tc, params):
        partial = source.get("partial_rotary_factor")
        if partial is not None and (type(partial) not in (int, float) or partial != 1):
            raise NotImplementedError("Qwen3 requires partial_rotary_factor=1")
    theta = params.get("rope_theta", tc.get("rope_theta", 1e6))
    if type(theta) not in (int, float) or not 0 < theta < math.inf:
        raise ValueError("Qwen3 rope_theta must be finite and positive")
    kind = params.get("rope_type", tc.get("rope_type", "default"))
    if kind == "default" and "factor" not in params:
        return theta, None
    if kind != "linear":
        raise NotImplementedError(f"Qwen3 unsupported rope_type or scaling parameters for {kind!r}")
    factor = params.get("factor")
    if type(factor) not in (int, float) or not 0 < factor < math.inf:
        raise ValueError("Qwen3 linear RoPE requires a finite positive factor")
    return theta, {"rope_type": kind, "factor": factor}


class Config:
    attention_multiplier = None
    residual_multiplier = 1.0

    def __init__(self, tc, *, llama=False):
        self.dim = tc["hidden_size"]
        self.layers = tc["num_hidden_layers"]
        self.heads = tc["num_attention_heads"]
        self.kv_heads = tc["num_key_value_heads"]
        self.head_dim = tc.get("head_dim") or self.dim // self.heads
        self.intermediate = tc.get("intermediate_size")
        self.eps = tc["rms_norm_eps"]
        self.vocab = tc["vocab_size"]
        self.max_positions = tc.get("max_position_embeddings")
        self.qk_norm = not llama
        self.theta, self.rope_scaling = self._rope_config(tc, llama)
        self.rope_type = (self.rope_scaling or {}).get("rope_type", "default")
        self.rope_gain = 1.0
        if self.rope_type == "longrope":
            self.rope_gain = longrope_gain(self.rope_scaling, self.head_dim, self.max_positions)
        # The full Phi-4 exports use default RoPE with 40 Q heads and 10 KV heads.
        self.phi4 = llama and (
            self.rope_type == "longrope"
            or self.rope_type == "default"
            and (self.heads, self.kv_heads) == (40, 10)
        )
        if self.phi4 and (type(self.theta) not in (float, int) or not 0 < self.theta < math.inf):
            raise ValueError("rope_theta must be a finite positive number")

    @property
    def attention_scale(self):
        """The configured score scale, or the usual inverse square root of the head width."""
        if self.attention_multiplier is None:
            return 1.0 / math.sqrt(self.head_dim)
        return self.attention_multiplier

    def _rope_config(self, tc, llama):
        if llama:
            return _llama_rope(tc)
        if type(self) is Config:
            return _qwen3_rope(tc)
        rope = tc.get("rope_parameters") or {}
        return tc.get("rope_theta") or rope.get("rope_theta", 1e6), None

    def check_max_seq(self, max_seq):
        """Check the requested Llama context against tile alignment and the export's limit."""
        if type(max_seq) is not int or max_seq <= 0 or max_seq % TILE:
            raise ValueError(f"max_seq {max_seq!r} must be a positive multiple of {TILE}")
        if self.max_positions is not None and max_seq > self.max_positions:
            raise ValueError(
                f"max_seq {max_seq} exceeds max_position_embeddings {self.max_positions}"
            )

    def longrope_factors(self, max_seq):
        """The frequency divisors for the allocated context, if using LongRoPE."""
        if self.rope_type != "longrope":
            return None
        rope = self.rope_scaling
        extend = max_seq is not None and max_seq > rope["original_max_position_embeddings"]
        return rope["long_factor" if extend else "short_factor"]

    def inv_freq(self, max_seq=None):
        """Compute inverse frequencies for fixed RoPE tables."""
        f = inv_freq(self.head_dim, self.theta, factors=self.longrope_factors(max_seq))
        if self.rope_type == "linear":
            return f / self.rope_scaling["factor"]
        if self.rope_type != "llama3":
            return f
        rope = self.rope_scaling
        wavelength = math.tau / f
        low, high = rope["low_freq_factor"], rope["high_freq_factor"]
        blend = (rope["original_max_position_embeddings"] / wavelength - low) / (high - low)
        blend = blend.clamp(0.0, 1.0)
        return (1.0 - blend) * (f / rope["factor"]) + blend * f


def head_for(model, ex, device):
    """(the head as a ttnn matrix, None), or with the kernels on (None, FastHead / Head), which takes
    its rows from the embedding table when the head is the embedding."""
    from ..device import chips

    w = ex.get(ex.head_name)
    if not kernels.enabled():
        return ops.matrix(device, w, ex.head_format, kernel=False), None
    n_chips = chips(device)
    if n_chips > 1:
        if (
            os.environ.get("TENSIX_MESH_FAST_HEAD", "1") != "0"
            and w.shape[0] % (n_chips * TILE) == 0
            and w.shape[-1] % TILE == 0
        ):
            try:
                return None, kernels.FastHead(device, w, None, fmt=ex.head_format)
            except (ImportError, ValueError, RuntimeError):
                pass
        return ops.matrix(device, w, ex.head_format), None
    tied = ex.head_name == ex.embed_name or torch.equal(w, ex.get(ex.embed_name))
    table = model.embedding if tied else None
    if w.shape[-1] % TILE == 0:
        try:
            return None, kernels.FastHead(device, w, table, fmt=ex.head_format)
        except (ImportError, ValueError, RuntimeError):
            pass
    return None, kernels.Head(device, w, table)


def head_logits(model, h):
    """The raw logits of normed rows on the device."""
    return ops.linear(h, model.head, ops.fidelity_for(model.export.head_format))


class Qwen3:
    """The model on one chip. layers: the decoder layers to load (default all); the embedding, the
    final norm and the head load with head=True. Embedding-only prefill needs no head or KV cache."""

    _layer_type = Qwen3Layer
    _dense_l1_decode = True
    _memory = None
    _embedding_only = False
    _final_norm_name = "norm.weight"

    def __init__(
        self,
        export,
        device,
        max_seq=1024,
        layers=None,
        head=True,
        trace=False,
        *,
        llama=False,
        embedding_only=False,
    ):
        self._embedding_only = embedding_only
        c = Config(export.text_config, llama=llama)
        if llama:
            c.check_max_seq(max_seq)
            if c.heads * c.head_dim % TILE or c.kv_heads * c.head_dim % TILE:
                raise NotImplementedError("the fused q/k/v output widths must be tile aligned")
        else:
            assert max_seq % TILE == 0
        if c.phi4:
            layers = range(c.layers) if layers is None else tuple(dict.fromkeys(layers))
            self._memory = LlamaMemory.for_load(device, export, c, max_seq, layers, head)
        inv = c.inv_freq(max_seq) if llama or c.rope_scaling is not None else None
        self._load(export, device, max_seq, layers, head, trace, c, inv=inv)

    def _load(self, export, device, max_seq, layers, head, trace, config, inv=None):
        """Load the selected layers, with the embedding, final norm and head on request."""
        import ttnn

        from ..device import chips as _chips

        self.export, self.device, self.max_seq = export, device, max_seq
        self.n_chips = _chips(device)
        self.trace, self._trace = trace, None
        self.cfg = config
        self.rope = self._load_rope(inv)
        ids = range(config.layers) if layers is None else layers
        self.layers = {i: self._layer_type(self, i) for i in ids}
        self._mcs = {}
        self.mcs = None if self._embedding_only else self.decode_configs(1)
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
            self.final_norm = self._load_final_norm(ex.get(ex.prefix + self._final_norm_name))
            if not self._embedding_only:
                self.head, self.khead = self._load_head()

        if not self._embedding_only and (trace or kernels.enabled() or ops._is_blackhole(device)):
            self._decode_plan = prepare_decode(self)

    def _load_rope(self, inv, *, amplitude=None):
        """Upload the position tables shared by the decoder layers."""
        c = self.cfg
        if amplitude is None:
            amplitude = getattr(c, "rope_gain", 1.0)
        return HfRope(self.device, c.head_dim, self.max_seq, c.theta, inv=inv, amplitude=amplitude)

    def _load_head(self):
        return head_for(self, self.export, self.device)

    def _load_final_norm(self, weight):
        return ops.norm_weight(self.device, weight)

    def _norm_final(self, x):
        # FastDeviceHead otherwise copies this row back into interleaved L1.
        if (
            decode_planned()
            and isinstance(getattr(self, "khead", None), kernels.FastHead)
            and x.shape[-2] == 1
        ):
            import ttnn

            return ops.rms_norm(x, self.final_norm, self.cfg.eps, mc=ttnn.L1_MEMORY_CONFIG)
        return ops.rms_norm(x, self.final_norm, self.cfg.eps)

    def decode_configs(self, users=1):
        """The decode heads' height-sharded layouts for `users` rows (one decode row, or a
        verify's T rows as T users): one core each, as tt-transformers sets them. Made once per
        user count."""
        import ttnn

        if users in self._mcs:
            return self._mcs[users]
        c = self.cfg
        grid = ops.user_grid(self.device, users)

        def shard(rows):
            return ttnn.create_sharded_memory_config(
                shape=(rows, c.head_dim),
                core_grid=grid,
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )

        first = next(iter(self.layers.values()), None) if getattr(self, "layers", None) else None
        sdpa_heads = getattr(first, "local_heads", c.heads) if first is not None else c.heads
        heads = shard(TILE)
        self._mcs[users] = {
            "heads": heads,
            "sdpa_out": shard(math.ceil(sdpa_heads / TILE) * TILE),
            "rope": heads,
            "users": users,
        }
        return self._mcs[users]

    # the device side of one token or one prompt -------------------------------------------------

    def ids(self, tokens, device=True):
        """Tile-padded uint32 token ids [1, n], on the device or on the host for a trace."""
        import ttnn

        n = -(-len(tokens) // TILE) * TILE
        t = torch.full((1, n), getattr(self.cfg, "pad_id", 0), dtype=torch.int32)
        t[0, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
        return ttnn.from_torch(
            t,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device if device else None,
        )

    def embed(self, ids, rows=None, *, multiplier=1.0, mc=None):
        """Gather and scale [1, 1, n, dim] embedding rows on the device.

        With rows=1 (decode), reshape to one logical row in its tile of 32.
        """
        import ttnn

        kw = {} if mc is None else {"memory_config": mc}
        x = ttnn.embedding(ids, self.embedding, layout=ttnn.TILE_LAYOUT, **kw)
        x = ops.scale(x, multiplier)
        n, d = x.shape[-2], x.shape[-1]
        if rows is None:
            return ttnn.reshape(x, (1, 1, n, d))
        return ttnn.reshape(x, (1, 1, rows, d), (1, 1, n, d))

    def position(self, pos, device=True, *, rope_pos=None):
        """The decode position as int32 [1] (the KV cache's row) and uint32 [1, 1] (the RoPE
        gather's index), on the device or (device=False) on the host."""
        import ttnn

        dev = self.device if device else None
        p = torch.tensor([pos], dtype=torch.int32)
        cur = ttnn.from_torch(p, dtype=ttnn.int32, device=dev)
        if rope_pos is None and getattr(self, "delta", 0):
            rope_pos = pos + self.delta
        if rope_pos is not None:
            p = torch.tensor([rope_pos], dtype=torch.int32)
        idx = ttnn.from_torch(
            p.reshape(1, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev
        )
        return cur, idx

    def prefill_layers(self, x):
        rotary = self._prefill_position(x.shape[-2])
        for i in sorted(self.layers):
            x = self.layers[i].prefill(x, *rotary)
        return x

    @planned_decode
    def decode_layers(self, x, pos):
        cur, idx = self.position(pos)
        return self._decode_layers(x, cur, idx)

    def _decode_rotary(self, idx, mcs):
        import ttnn

        if (
            mcs["users"] == 1
            and self.layers
            and isinstance(self.rope, HfRope)
            and not getattr(self.rope, "fp32", False)
            and all(
                getattr(self.layers[i], "attn_prep_k", None) is not None
                or (
                    hasattr(self.layers[i], "mix")
                    and (
                        getattr(self.layers[i].mix, "attn_prep_k", None) is not None
                        or not hasattr(self.layers[i].mix, "kv")
                    )
                )
                for i in self.layers
            )
        ):
            l1_opt = {"memory_config": ttnn.L1_MEMORY_CONFIG} if kernels.enabled() else {}
            cos = ttnn.unsqueeze_to_4D(
                ttnn.embedding(idx, self.rope.cos_rows, layout=ttnn.TILE_LAYOUT, **l1_opt)
            )
            sin = ttnn.unsqueeze_to_4D(
                ttnn.embedding(idx, self.rope.sin_rows, layout=ttnn.TILE_LAYOUT, **l1_opt)
            )
            return cos, sin
        return self._decode_position(idx, mcs["rope"])

    def _decode_layers(self, x, cur, idx, users=1, *, rotary=None):
        from ..device import chips

        mcs = self.decode_configs(users)
        if rotary is None:
            rotary = Qwen3._decode_rotary(self, idx, mcs)
        cos, sin, *scale = rotary
        order = sorted(self.layers)
        if (
            users == 1
            and chips(self.device) == 4
            and not scale
            and order
            and all(
                type(self.layers[i]) is Qwen3Layer
                or getattr(self.layers[i], "_supports_rar_v2", False)
                for i in order
            )
            and os.environ.get("TENSIX_CCL_RAR_V2", "1") != "0"
        ):
            h_pre = None
            for idx_k, i in enumerate(order):
                nxt = self.layers[order[idx_k + 1]].attn_norm if idx_k + 1 < len(order) else None
                res = self.layers[i].decode(x, cos, sin, cur, mcs, h_pre=h_pre, next_norm=nxt)
                if nxt is not None:
                    x, h_pre = res
                else:
                    x, h_pre = res, None
            return x
        for i in order:
            x = self.layers[i].decode(x, cos, sin, cur, mcs, *scale)
        return x

    def _prefill_position(self, n):
        """Position tensors for n prompt rows from position 0."""
        return self.rope.prefill(0, n)

    def _decode_position(self, idx, shard_mc):
        """Position tensors for the device indices of the decode step."""
        return self.rope.decode(idx, shard_mc)

    # pcc's layer access -------------------------------------------------------------------------

    def kv_source(self, i):
        """The layer whose KV cache layer i attends over (here always i)."""
        return i

    def check_prefill(self, i, x, tokens):
        """Layer i's prefill of x [1, 1, T, dim] (the rows of tokens) from position 0."""
        memory = getattr(self, "_memory", None)
        if memory is not None:
            memory.check_prefill(self.device, x.shape[-2], layer_only=True)
        return self.layers[i].prefill(x, *self._prefill_position(x.shape[-2]))

    @planned_decode
    def check_decode(self, i, x, token, p):
        """Layer i's decode step of x [1, 1, 1, dim] (the row of token) at position p."""
        cur, idx = self.position(p)
        cos, sin, *scale = self._decode_position(idx, self.mcs["rope"])
        return self.layers[i].decode(x, cos, sin, cur, self.mcs, *scale)

    def _head_top1(self, h):
        """The argmax ids of h's rows (normed) on the device: the head and argmax there."""
        import ttnn

        if getattr(self, "khead", None) is not None and hasattr(self.khead, "pick_device"):
            return self.khead.pick_device(h, 1)
        if (
            getattr(self.head, "mesh_split", False)
            and getattr(self.head, "mesh_axis", "col") == "col"
            and getattr(self.head, "_fast", None) is not None
            and int(self.head._fast["n_out"]) % TILE == 0
            and h.shape[-2] == 1
            and os.environ.get("TENSIX_MESH_LOCAL_HEAD", "1") != "0"
        ):
            y_local = self.head(
                h, ops.fidelity_for(self.export.head_format), ttnn.DRAM_MEMORY_CONFIG
            )
            max_v = ttnn.max(y_local, dim=3, keepdim=True)
            rm = ttnn.to_layout(y_local, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(y_local)
            idx_l = ttnn.argmax(rm, dim=3)
            ttnn.deallocate(rm)
            return (max_v, idx_l)
        logits = head_logits(self, h)
        rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        top = ttnn.argmax(rm, dim=3)
        ttnn.deallocate(rm)
        return top

    def _read_top1(self, top):
        """Read row 0's greedy token id from _head_top1()'s device output."""
        import ttnn

        if getattr(self, "khead", None) is not None and hasattr(self.khead, "read_pick"):
            return self.khead.read_pick(top, 1)[0]
        if isinstance(top, tuple):
            max_v, idx_l = top
            vs = [float(ttnn.to_torch(t).reshape(-1)[0]) for t in ttnn.get_device_tensors(max_v)]
            ixs = [int(ttnn.to_torch(t).reshape(-1)[0]) for t in ttnn.get_device_tensors(idx_l)]
            best = max(range(len(vs)), key=lambda r: vs[r])
            return best * int(self.head._fast["n_out"]) + ixs[best]
        return int(ttnn.to_torch(top).reshape(-1)[0])

    def _top1(self, x):
        """The argmax ids of x's rows on the device: the final norm, the head and argmax there."""
        import ttnn

        h = self._norm_final(x)
        top = self._head_top1(h)
        ttnn.deallocate(h)
        return top

    def greedy_normed(self, h, rows):
        """The greedy ids of h's first rows (normed), read back: the kernels' head when it is on
        (kernels.Head), else the head and argmax on the device. Only the ids come back."""
        import ttnn

        if self.khead is not None:
            return self.khead(h, rows)
        top = self._head_top1(h)
        if isinstance(top, tuple):
            out = [self._read_top1(top)]
            for t_d in top:
                ttnn.deallocate(t_d)
            return out
        out = ttnn.to_torch(top).reshape(-1)[:rows].tolist()
        ttnn.deallocate(top)
        return out

    def greedy(self, x, rows):
        """The greedy ids of x's first rows: the final norm, then greedy_normed."""
        import ttnn

        h = self._norm_final(x)
        out = self.greedy_normed(h, rows)
        ttnn.deallocate(h)
        return out

    @planned_decode
    def _decode_step(self, ids, cur, idx):
        """One decode step from device inputs to the argmax ids on the device."""
        import ttnn

        n_ch = getattr(self, "n_chips", 1)
        if (
            type(self).__dict__.get("_dense_l1_decode", False)
            and kernels.enabled()
            and self.layers
            and getattr(self, "final_norm", None) is not None
            and self.cfg.residual_multiplier == 1.0
            and isinstance(self.rope, HfRope)
            and not getattr(self.rope, "fp32", False)
            and (
                (
                    n_ch == 2
                    and os.environ.get("TENSIX_TP2_FUSE_R2N", "1") != "0"
                    and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
                )
                or (n_ch == 1 and os.environ.get("TENSIX_1C_DENSE_NORM", "1") != "0")
            )
            and all(
                type(l) is Qwen3Layer
                and l.attn_scale is None
                and l.mlp_scale is None
                and getattr(l, "attn_prep_k", None) is not None
                and isinstance(l.wo, kernels.Weight)
                and getattr(l.wo, "_fast", None) is not None
                and getattr(l.mlp, "_glu_weight", None) is not None
                and isinstance(l.mlp.down, kernels.Weight)
                and getattr(l.mlp.down, "_fast", None) is not None
                and (
                    n_ch == 1
                    or (
                        getattr(l.wo, "mesh_axis", "col") == "row"
                        and getattr(l.mlp.down, "mesh_axis", "col") == "row"
                    )
                )
                for l in self.layers.values()
            )
        ):
            l1 = ttnn.L1_MEMORY_CONFIG
            x = self.embed(ids, rows=1)
            x_l1 = ttnn.to_memory_config(x, l1)
            ttnn.deallocate(x)
            x = x_l1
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
                next_w = (
                    self.layers[ids_l[k + 1]].attn_norm if k + 1 < len(ids_l) else self.final_norm
                )
                res = self.layers[i].decode(x, cos, sin, cur, mcs, h_in=h, next_norm=next_w)
                ttnn.deallocate(h)
                if isinstance(res, tuple):
                    x, h = res
                else:
                    x = res
                    h = ops.rows(ops.rms_norm(x, next_w, self.cfg.eps, mc=l1), 1)
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
            ttnn.deallocate(x)
            top = self._head_top1(h)
            ttnn.deallocate(h)
            return top
        x = self._decode_layers(self.embed(ids, rows=1), cur, idx)
        return self._top1(x)

    def check_context(self, positions):
        """Check the prompt and decode positions against the allocated DRAM context."""
        if self._memory is not None:
            self._memory.check_context(positions)

    def prefill(self, tokens):
        """The prompt's KV rows and the greedy token after it."""
        import ttnn

        if self._memory is not None:
            self._memory.check_prefill(self.device, len(tokens))
        self.release_trace()  # the prefill allocates: a live decode trace could overwrite it
        x = self.prefill_layers(self.embed(self.ids(tokens)))
        last = len(tokens) - 1
        # a slice of the whole tensor may be the tensor itself: x is freed only after the head
        row = ttnn.slice(x, [0, 0, last, 0], [1, 1, last + 1, self.cfg.dim])
        out = self.greedy(row, 1)[0]
        ttnn.deallocate(x)
        return out

    def text_embedding(self, tokens, dimensions):
        """Pool the last real token after the final RMSNorm and return its unit FP32 prefix."""
        import ttnn

        x = self.prefill_layers(self.embed(self.ids(tokens)))
        hidden = ops.rms_norm(x, self.final_norm, self.cfg.eps)
        ttnn.deallocate(x)
        last = len(tokens) - 1
        row = ttnn.slice(hidden, [0, 0, last, 0], [1, 1, last + 1, self.cfg.dim])
        values = ttnn.typecast(row, ttnn.float32)
        if dimensions != self.cfg.dim:
            values = ttnn.slice(values, [0, 0, 0, 0], [1, 1, 1, dimensions])
        if dimensions % TILE:
            values = ttnn.fill_implicit_tile_padding(values, 0.0)
        compute_config = ops.compute_config("hifi4")
        scale = ttnn.max(
            ttnn.abs(values), dim=-1, keepdim=True, compute_kernel_config=compute_config
        )
        scaled = ttnn.div(values, scale, fast_and_approximate_mode=False)
        sum_squares = ttnn.sum(
            ttnn.square(scaled),
            dim=-1,
            keepdim=True,
            compute_kernel_config=compute_config,
            fast_and_approximate_mode=False,
        )
        unit = ttnn.multiply(scaled, ttnn.rsqrt(sum_squares, fast_and_approximate_mode=False))
        return ttnn.to_torch(unit).reshape(-1).tolist()

    @planned_decode
    def decode(self, token, pos):
        """The greedy token after token at pos (eager: ttsim runs only this)."""
        import ttnn

        if self.trace:
            return self.decode_traced(token, pos)
        if self.khead is not None and not hasattr(self.khead, "pick_device"):
            x = self._decode_layers(self.embed(self.ids([token]), rows=1), *self.position(pos))
            out = self.greedy(x, 1)[0]
            ttnn.deallocate(x)
            return out
        top = self._decode_step(self.ids([token]), *self.position(pos))
        out = self._read_top1(top)
        if self.khead is None:
            for t_d in top if isinstance(top, tuple) else (top,):
                ttnn.deallocate(t_d)
        return out

    @planned_decode
    def decode_traced(self, token, pos):
        """decode() replayed from a trace: the first call runs the step eagerly on persistent
        inputs (the token id, the position), then captures the same step; later calls copy the
        new id and position into those inputs and replay. When FastHead and ple.tok_ring are
        available, sequential decode advances (token, pos) on the device inside the trace so
        host H2D copies are skipped unless a caller supplies a non-sequential (token, pos)."""
        import ttnn

        if self.khead is not None and not hasattr(self.khead, "pick_device"):
            raise NotImplementedError("--trace with --kernels: this head does not support trace")
        if self._trace is None:
            host = (self.ids([token], device=False), *self.position(pos, device=False))
            self._trace_in = [ttnn.to_device(h, self.device) for h in host]
            self._trace_aa = None
            self._trace_hist = None
            self._trace_merged_out = None
            self._trace_next = None
            top = self._decode_step(*self._trace_in)

            # MiniCPM5 keeps its exact FP32 logits. Its scalar UINT32 argmax
            # can feed the ring directly when the first word is in DRAM.
            scalar_pick = (
                self.khead is None
                and getattr(self, "_trace_scalar_pick", False)
                and kernels.enabled()
                and getattr(top, "dtype", None) == ttnn.uint32
                and top.layout == ttnn.ROW_MAJOR_LAYOUT
                and math.prod(top.shape) == 1
                and top.memory_config().buffer_type == ttnn.BufferType.DRAM
                and top.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
            )
            history_rows = min(self.max_seq, getattr(self, "_trace_history_rows", 1))
            tok_ring = None
            if (
                os.environ.get("TENSIX_TRACED_AUTO_ADVANCE", "1") != "0"
                and (
                    getattr(type(self), "position", None) is Qwen3.position
                    or type(self).__dict__.get("_dense_l1_decode", False)
                )
                and not getattr(self, "delta", 0)
                and (scalar_pick or hasattr(self.khead, "pick_device"))
                and len(self._trace_in) == 3
                and pos + 1 < self.max_seq
                and hasattr(top, "dtype")
                and top.dtype == ttnn.uint32
            ):
                try:
                    from ple import tok_ring as _tr

                    tok_ring = _tr
                except ImportError:
                    tok_ring = None

            from ..device import chips as _chips

            n_ch = _chips(self.device)
            kh_ch = int(getattr(self.khead, "n_chips", 1)) if self.khead is not None else 1
            if tok_ring is not None and n_ch == 1 and kh_ch == 1 and hasattr(tok_ring, "advance"):
                ids, cur, idx = self._trace_in
                if (
                    ids.dtype == ttnn.uint32
                    and cur.dtype == ttnn.int32
                    and idx.dtype == ttnn.uint32
                ):
                    out = self._read_top1(top)
                    self._trace_hist = tok_ring.history(self.device, history_rows)
                    tok_ring.advance(cur, idx, ids, self._trace_hist, self.max_seq, pick=top)
                    if scalar_pick:
                        ttnn.deallocate(top)
                    tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                    self._trace_out = self._decode_step(*self._trace_in)
                    tok_ring.advance(
                        cur, idx, ids, self._trace_hist, self.max_seq, pick=self._trace_out
                    )
                    ttnn.end_trace_capture(self.device, tid, cq_id=0)
                    self._trace = tid
                    self._trace_aa = "single"
                    self._trace_next = (out, pos + 1)
                    return out

            shard_v = int(getattr(getattr(self.khead, "head", None), "shard_vocab", 0))
            if (
                tok_ring is not None
                and n_ch > 1
                and kh_ch == n_ch
                and shard_v > 0
                and hasattr(tok_ring, "merge_advance")
                and os.environ.get("TENSIX_TRACED_MESH_ADVANCE", "1") != "0"
            ):
                ids, cur, idx = self._trace_in
                if (
                    ids.dtype == ttnn.uint32
                    and cur.dtype == ttnn.int32
                    and idx.dtype == ttnn.uint32
                ):
                    self._trace_hist = tok_ring.history(self.device, history_rows)
                    self._trace_merged_out = ttnn.from_torch(
                        torch.zeros((1, 1, 32, 32), dtype=torch.int32),
                        dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=self.device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    ccl_kw = ops._ccl_kwargs(
                        ttnn, op="all_gather", n_chips=n_ch, device=self.device
                    )
                    pick_all = ttnn.all_gather(
                        top, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG, **ccl_kw
                    )
                    tok_ring.merge_advance(
                        cur,
                        idx,
                        ids,
                        self._trace_hist,
                        self.max_seq,
                        pick_all,
                        shard_v,
                        out=self._trace_merged_out,
                    )
                    ttnn.deallocate(pick_all)
                    s0 = ttnn.get_device_tensors(self._trace_merged_out)[0]
                    out = int(ttnn.to_torch(s0).reshape(32, 32)[0, 0].item()) & 0xFFFFFFFF
                    tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                    local_top = self._decode_step(*self._trace_in)
                    pick_all_t = ttnn.all_gather(
                        local_top, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG, **ccl_kw
                    )
                    tok_ring.merge_advance(
                        cur,
                        idx,
                        ids,
                        self._trace_hist,
                        self.max_seq,
                        pick_all_t,
                        shard_v,
                        out=self._trace_merged_out,
                    )
                    ttnn.deallocate(pick_all_t)
                    ttnn.end_trace_capture(self.device, tid, cq_id=0)
                    self._trace_out = self._trace_merged_out
                    self._trace = tid
                    self._trace_aa = "mesh"
                    self._trace_next = (out, pos + 1)
                    return out

            out = self._read_top1(top)
            if self.khead is None:
                for t_d in top if isinstance(top, tuple) else (top,):
                    ttnn.deallocate(t_d)
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            self._trace_out = self._decode_step(*self._trace_in)
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            self._trace = tid
            return out

        aa = getattr(self, "_trace_aa", None)
        if aa is not None:
            exp = getattr(self, "_trace_next", None)
            if exp is None or token != exp[0] or pos != exp[1]:
                host = (self.ids([token], device=False), *self.position(pos, device=False))
                for h, d in zip(host, self._trace_in):
                    ttnn.copy_host_to_device_tensor(h, d)
            ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
            if aa == "mesh":
                s0 = ttnn.get_device_tensors(self._trace_out)[0]
                out = int(ttnn.to_torch(s0).reshape(32, 32)[0, 0].item()) & 0xFFFFFFFF
            else:
                out = self._read_top1(self._trace_out)
            self._trace_next = (out, pos + 1)
            return out

        host = (self.ids([token], device=False), *self.position(pos, device=False))
        for h, d in zip(host, self._trace_in):
            ttnn.copy_host_to_device_tensor(h, d)
        ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
        return self._read_top1(self._trace_out)

    def verify(self, tokens, pos):
        """The greedy token after each of tokens (T of them, at positions pos .. pos + T - 1) as
        one decode step of T rows; the DeltaNet layers keep every row's state until commit().
        Returns (the T ids, the last layer's rows [1, 1, T, dim] on the device)."""
        import ttnn

        T = len(tokens)
        p = torch.arange(pos, pos + T, dtype=torch.int32)
        cur = ttnn.from_torch(p, dtype=ttnn.int32, device=self.device)
        idx = ttnn.from_torch(
            p.reshape(1, T), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
        )
        x = self._decode_layers(self.embed(self.ids(tokens), rows=T), cur, idx, T)
        return self.greedy(x, T), x

    def commit(self, a):
        """Keep the first a rows of the last verify: nothing to do here (the KV rows past them
        are written over later)."""

    def release_trace(self):
        """Drop the decode trace and its persistent inputs; the next traced decode() captures again.
        A trace keeps the device addresses of the buffers its capture allocated even after they are
        freed, so a buffer allocated while the trace is live (a prefill's) can be overwritten by the
        next replay: prefill() releases the trace first."""
        import ttnn

        if getattr(self, "_trace", None) is not None:
            ttnn.release_trace(self.device, self._trace)
        self._trace = None
        for t in getattr(self, "_trace_in", None) or ():
            ttnn.deallocate(t)
        if getattr(self, "_trace_out", None) is not None and getattr(self, "khead", None) is None:
            for t_d in (
                self._trace_out if isinstance(self._trace_out, tuple) else (self._trace_out,)
            ):
                ttnn.deallocate(t_d)
        for attr in ("_trace_hist", "_trace_posu", "_trace_merged_out"):
            t = getattr(self, attr, None)
            if t is not None:
                ttnn.deallocate(t)
                setattr(self, attr, None)
        self._trace_in = self._trace_out = self._trace_aa = self._trace_next = None
