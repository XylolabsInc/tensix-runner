# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GLM-4.7-Flash on one chip. Each decoder layer keeps normalized KV latents and one rotary
key per position. The first layer has a dense SwiGLU. The others add a shared SwiGLU and four
sigmoid-routed experts. The eager embedding, final norm and greedy head use the Qwen3 interface.
"""

import math
import os

import torch

from .. import kernels, ops
from ..device import planned_decode, prepare_decode
from ..rope import HfRope
from .glm47_export import KV_A, Q_B, TILE, require_capacity
from .glm47_moe import SparseMLP, load_glu
from .qwen3 import Qwen3


def columns(x, start, end):
    """A range of channels in the last dimension, preserving all leading dimensions."""
    import ttnn

    batch, groups, rows, _ = x.shape
    return ttnn.slice(x, [0, 0, 0, start], [batch, groups, rows, end])


def heads(x, count, width, decode=False):
    """Split consecutive groups of output channels. Decode puts its heads in the tile's rows."""
    import ttnn

    rows = x.shape[-2]
    # The 20 heads occupy a partial tile. Reshape packed rows before tiling that dimension.
    rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    h = ttnn.to_layout(ttnn.reshape(rm, (1, rows, count, width)), ttnn.TILE_LAYOUT)
    return h if decode else ttnn.transpose(h, 1, 2)


class LatentRope(HfRope):
    """Create RoPE tables in FP32 on device for the inherited BF16 slice and gather."""

    def __init__(self, device, width, max_seq, theta):
        import ttnn

        self.device, self.head_dim, self.max_seq = device, width, max_seq

        def axis(n):
            a = ttnn.arange(0, n, 1, dtype=ttnn.float32, device=device)
            return ttnn.to_layout(ttnn.reshape(a, (1, 1, 1, n)), ttnn.TILE_LAYOUT)

        pair = axis(width // 2)
        frequency = ttnn.exp(ttnn.multiply(pair, -2 * math.log(theta) / width))
        pos = ttnn.transpose(axis(max_seq), 2, 3)
        half = ttnn.multiply(pos, frequency)
        angles = ttnn.concat([half, half], dim=3)
        self.cos_tile = ttnn.typecast(ttnn.cos(angles), ttnn.bfloat16)
        self.sin_tile = ttnn.typecast(ttnn.sin(angles), ttnn.bfloat16)

        def as_rows(table):
            return ttnn.reshape(ttnn.to_layout(table, ttnn.ROW_MAJOR_LAYOUT), (max_seq, width))

        self.cos_rows, self.sin_rows = as_rows(self.cos_tile), as_rows(self.sin_tile)


def height_shard(device, width):
    """One decode user's tile on one worker of the open device."""
    import ttnn

    return ttnn.create_sharded_memory_config(
        shape=(TILE, width),
        core_grid=ops.user_grid(device, 1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


class LatentCache:
    """Identity-mapped pages of [normalized latent, rotated key], shared by all attention heads."""

    def __init__(self, model):
        import ttnn

        self.model = model
        self.pages = ttnn.zeros(
            (math.ceil(model.max_seq / TILE), 1, TILE, model.cfg.cache_dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=model.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def fill(self, row):
        import ttnn

        ttnn.experimental.paged_fill_cache(self.pages, row, self.model.table, batch_idx=0)

    def update_in_place(self, row, pos):
        """Write one decode row into the paged latent cache without host-dependent slicing."""
        import ttnn

        m = self.model
        shard = ttnn.interleaved_to_sharded(row, m.cache_shard)
        ttnn.experimental.paged_update_cache(
            self.pages, shard, update_idxs_tensor=pos, page_table=m.table
        )
        if hasattr(ttnn, "deallocate"):
            ttnn.deallocate(shard)

    def update(self, row, pos, absolute):
        """Write the row and expose its page and the earlier pages. SDPA masks the unused tail."""
        import ttnn

        m = self.model
        self.update_in_place(row, pos)
        end = (absolute // TILE + 1) * TILE
        seq = ttnn.reshape(self.pages, (1, 1, self.pages.shape[0] * TILE, m.cfg.cache_dim))
        return ttnn.slice(seq, [0, 0, 0, 0], [1, 1, end, m.cfg.cache_dim])


class Layer:
    def __init__(self, model, i):
        self.model, self.cfg = model, model.cfg
        ex, dev = model.export, model.device
        specs = ex.glm47.layer(i)

        def norm(key):
            return ops.norm_weight(dev, ex.get(specs[key + ".weight"].name))

        def matrix(key):
            return specs[key + ".weight"].matrix(ex, dev)

        self.attn_norm, self.mlp_norm = norm("input_layernorm"), norm("post_attention_layernorm")
        self.q_norm, self.kv_norm = (
            norm("self_attn.q_a_layernorm"),
            norm("self_attn.kv_a_layernorm"),
        )
        import ttnn

        from ..device import chips

        n_chips = chips(dev)
        self.head_sharded = bool(
            n_chips > 1
            and self.cfg.heads % n_chips == 0
            and (self.cfg.heads // n_chips) * self.cfg.head_dim % TILE == 0
            and (self.cfg.heads // n_chips) * (self.cfg.content + self.cfg.value) % TILE == 0
            and kernels.enabled()
            and kernels.fast_linear_mod() is not None
            and os.environ.get("TENSIX_MESH_HEAD_SHARD", "1") != "0"
        )
        self.local_heads = self.cfg.heads // n_chips if self.head_sharded else self.cfg.heads

        if getattr(model, "fast", False):
            self.q_b = matrix(Q_B)
            if n_chips == 2 and not self.head_sharded:
                raise ValueError("TENSIX_GLM47_FAST requires head sharding on two chips")
            q_spec = specs["self_attn.q_a_proj.weight"]
            kv_spec = specs[KV_A + ".weight"]
            q_raw, kv_raw = ex.get(q_spec.name), ex.get(kv_spec.name)
            q_spec.packed(q_raw)
            kv_spec.packed(kv_raw)
            self.qkv_a = kernels.Weight(
                dev, torch.cat([q_spec.order(q_raw), kv_spec.order(kv_raw)]),
                q_spec.fmt, mesh_axis="none", replicate_mesh=True,
            )
        else:
            self.q_a, self.q_b = matrix("self_attn.q_a_proj"), matrix(Q_B)
            self.kv_a, self.kv_b = matrix(KV_A), matrix("self_attn.kv_b_proj")
        kv_b_raw = ex.get(specs["self_attn.kv_b_proj.weight"].name)
        if getattr(model, "fast", False):
            # The latent paths use the same stored values via W_UK and W_UV.
            specs["self_attn.kv_b_proj.weight"].packed(kv_b_raw)
        kv_b_3d = kv_b_raw.reshape(
            self.cfg.heads, self.cfg.content + self.cfg.value, self.cfg.kv_rank
        )
        w_uk = kv_b_3d[:, : self.cfg.content, :].unsqueeze(0).contiguous()
        w_uv = kv_b_3d[:, self.cfg.content :, :].transpose(1, 2).unsqueeze(0).contiguous()
        mm_kw = {"mesh_mapper": ttnn.ShardTensorToMesh(dev, dim=1)} if self.head_sharded else {}
        self.w_uk = ttnn.as_tensor(
            w_uk,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **mm_kw,
        )
        self.w_uv = ttnn.as_tensor(
            w_uv,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **mm_kw,
        )
        if self.head_sharded:
            ospec = specs["self_attn.o_proj.weight"]
            o_raw = ex.get(ospec.name)
            ospec.packed(o_raw)
            self.o_proj = kernels.Weight(
                dev, ospec.order(o_raw), ospec.fmt, interleaved=False, mesh_axis="row"
            )
        else:
            self.o_proj = matrix("self_attn.o_proj")
        self.mlp = SparseMLP(model, specs, layer=i) if i else load_glu(model, specs, "mlp")
        self.cache = LatentCache(model)

    def project(self, x, cos, sin, decode):
        """Join query components for prefill and expanded attention."""
        import ttnn

        content, rotary, latent, kr = self._project_parts(x, cos, sin, decode)
        return ttnn.concat([content, rotary], dim=3), latent, kr

    def _normed(self, x, **kw):
        """The input norm of x's rows, which every attention projection reads."""
        return ops.rows(ops.rms_norm(x, self.attn_norm, self.cfg.eps, **kw), x.shape[-2])

    def _rotate(self, t, cos, sin, decode):
        """Rotary embedding of the query's or key's rotary channels."""
        import ttnn

        if decode:
            t = ttnn.interleaved_to_sharded(t, self.model.rope_shard)
        t = ttnn.experimental.rotary_embedding_hf(t, cos, sin, is_decode_mode=decode)
        return ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG) if decode else t

    def _project_parts(self, x, cos, sin, decode):
        """Keep the content and rotary channels separate for absorbed MLA."""
        import ttnn

        c = self.cfg
        n = x.shape[-2]
        # The two low-rank projections consume the same normalized decode row.
        # Keep their inputs and the normalized query local until the head split.
        local = decode and n == 1 and isinstance(self.q_a, kernels.Weight)
        kw = {"mc": ttnn.L1_MEMORY_CONFIG} if local else {}
        h = self._normed(x, **kw)
        q_low = ops.linear(h, self.q_a, **kw)
        q_latent = ops.rows(ops.rms_norm(q_low, self.q_norm, 1e-6, **kw), n)
        del q_low
        if getattr(self, "head_sharded", False) and isinstance(self.q_b, kernels.Weight):
            q_flat = ops.rows(self.q_b(q_latent, "hifi4", ttnn.DRAM_MEMORY_CONFIG), n)
        else:
            q_flat = ops.rows(ops.linear(q_latent, self.q_b), n)
        q = heads(q_flat, getattr(self, "local_heads", c.heads), c.head_dim, decode)
        kv = ops.rows(ops.linear(h, self.kv_a, **kw), n)
        del h, q_latent
        latent = ops.rows(ops.rms_norm(columns(kv, 0, c.kv_rank), self.kv_norm, 1e-6), n)

        qr = self._rotate(columns(q, c.content, c.head_dim), cos, sin, decode)
        kr = self._rotate(columns(kv, c.kv_rank, c.cache_dim), cos, sin, decode)
        return columns(q, 0, c.content), qr, latent, kr

    def expand(self, latent, rotary_key):
        """Expand kv_b's consecutive [content key, value] heads and attach the shared rotary key."""
        import ttnn

        c = self.cfg
        lh = getattr(self, "local_heads", c.heads)
        if getattr(self, "head_sharded", False) and isinstance(self.kv_b, kernels.Weight):
            kv_flat = self.kv_b(latent, "hifi4", ttnn.DRAM_MEMORY_CONFIG)
        else:
            kv_flat = ops.linear(latent, self.kv_b)
        kv = heads(kv_flat, lh, c.content + c.value)
        shared = ttnn.repeat(rotary_key, ttnn.Shape([1, lh, 1, 1]))
        k = ttnn.concat([columns(kv, 0, c.content), shared], dim=3)
        return k, columns(kv, c.content, c.content + c.value)

    def prefill(self, x, cos, sin, valid):
        """Attend causally from position zero, overwriting the old prompt's pages."""
        attention = (
            self._latent_prefill if getattr(self.model, "fast", False) else self._expanded_prefill
        )
        return self.finish(x, attention(x, cos, sin), valid, False)

    def _expanded_prefill(self, x, cos, sin):
        import ttnn

        c = self.cfg
        q, latent, kr = self.project(x, cos, sin, False)
        self.cache.fill(ttnn.concat([latent, kr], dim=3))
        k, v = self.expand(latent, kr)
        a = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=c.head_dim**-0.5,
            compute_kernel_config=ops.compute_config("hifi4"),
            program_config=self.model.sdpa,
        )
        o = ttnn.experimental.nlp_concat_heads(a, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        del q, k, v, a, latent, kr
        return o

    def _latent_prefill(self, x, cos, sin):
        import ttnn

        c = self.cfg
        n = x.shape[-2]
        hifi4 = ops.compute_config("hifi4")
        low = ops.linear(self._normed(x), self.qkv_a)
        q_low = columns(low, 0, c.q_rank)
        kv = columns(low, c.q_rank, c.q_rank + c.cache_dim)
        del low
        q_latent = ops.rows(ops.rms_norm(q_low, self.q_norm, 1e-6), n)
        q = heads(self.q_b(q_latent, "hifi4", ttnn.DRAM_MEMORY_CONFIG), self.local_heads, c.head_dim)
        latent = ops.rows(ops.rms_norm(columns(kv, 0, c.kv_rank), self.kv_norm, 1e-6), n)
        kr = self._rotate(columns(kv, c.kv_rank, c.cache_dim), cos, sin, False)
        qr = self._rotate(columns(q, c.content, c.head_dim), cos, sin, False)
        qa = ttnn.matmul(columns(q, 0, c.content), self.w_uk, compute_kernel_config=hifi4)
        del q, kv, q_low, q_latent
        kv_row = ttnn.concat([latent, kr], dim=3)
        self.cache.fill(kv_row)
        q_row = ttnn.concat([qa, qr], dim=3)
        del qa, qr, latent, kr
        a = ttnn.transformer.flash_mla_prefill(
            q_row, kv_row, head_dim_v=c.kv_rank, is_causal=True,
            scale=c.head_dim**-0.5, program_config=self.model.sdpa,
            compute_kernel_config=hifi4,
        )
        del q_row, kv_row
        v = ttnn.matmul(a, self.w_uv, compute_kernel_config=hifi4)
        o = ttnn.experimental.nlp_concat_heads(v, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        del a, v
        return o

    def fast_decode_attention(self, h, cos, sin, pos):
        import ttnn
        from attention import mla_decode

        q_flat, low, latent = self._fast_decode_projection(h)
        q = self._prepare_mla(q_flat, low, latent, cos, sin, pos)
        del q_flat, low, latent
        a = self._decode_mla(q, pos)
        ttnn.deallocate(q)
        o = mla_decode.expand_value(a, self.w_uv, heads=self.local_heads)
        ttnn.deallocate(a)
        return o

    def _fast_decode_projection(self, h):
        import ttnn

        c = self.cfg
        l1 = ttnn.L1_MEMORY_CONFIG
        low = self.qkv_a(h, "hifi4", l1)
        q_low = columns(low, 0, c.q_rank)
        q_latent = ops.rows(ops.rms_norm(q_low, self.q_norm, 1e-6, mc=l1), 1)
        q_flat = self.q_b(q_latent, "hifi4", l1)
        del q_low, q_latent
        kv_low = columns(low, c.q_rank, c.q_rank + c.kv_rank)
        latent = ops.rows(ops.rms_norm(kv_low, self.kv_norm, 1e-6, mc=l1), 1)
        return q_flat, low, latent

    def _prepare_mla(self, q_flat, low, latent, cos, sin, pos):
        from attention import mla_decode

        c = self.cfg
        return mla_decode.prepare(
            q_flat, self.w_uk, cos, sin, low, latent, self.cache.pages, pos,
            heads=self.local_heads, rotary_col=c.q_rank + c.kv_rank,
        )

    def _decode_mla(self, q, pos):
        import ttnn

        c = self.cfg
        return ttnn.transformer.paged_flash_multi_latent_attention_decode(
            q, self.cache.pages, head_dim_v=c.kv_rank, page_table_tensor=self.model.table,
            cur_pos_tensor=pos, is_causal=True, scale=c.head_dim**-0.5,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            compute_kernel_config=ops.compute_config("hifi4"), program_config=self.model.sdpa,
        )

    def _fast_residual(self, partial, x, norm, *, dense_x_out=True):
        import ttnn

        frn = kernels.fast_rmsnorm_mod()
        l1 = ttnn.L1_MEMORY_CONFIG
        if self.model.n_chips == 1:
            out = frn.dense_add_rmsnorm(
                partial, x, norm, self.cfg.eps, memory_config=l1, dense_x_out=dense_x_out,
            )
            ttnn.deallocate(partial)
            return out
        ccl = ops._ccl_kwargs(ttnn, n_chips=2, device=self.model.device)
        combined = ops.all_gather(partial, dim=3, memory_config=l1, **ccl)
        ttnn.deallocate(partial)
        out = frn.reduce2_add_rmsnorm(
            combined, x, norm, self.cfg.eps, dense_in=True, memory_config=l1,
            dense_x_out=dense_x_out,
        )
        ttnn.deallocate(combined)
        return out

    def fast_decode_finish(self, x, o, next_norm):
        residual, h = self.fast_decode_output(x, o, dense_x_out=next_norm is not None)
        return self.fast_decode_mlp(residual, h, next_norm)

    def fast_decode_output(self, x, o, *, dense_x_out=True):
        import ttnn

        y = self.o_proj(o, "hifi4", ttnn.L1_MEMORY_CONFIG, dense_out=True)
        return self._fast_residual(y, x, self.mlp_norm, dense_x_out=dense_x_out)

    def fast_decode_mlp(self, residual, h, next_norm):
        import ttnn

        l1 = ttnn.L1_MEMORY_CONFIG
        sparse = isinstance(self.mlp, SparseMLP)
        if next_norm is None:
            if sparse:
                out = self.mlp(h, 1, True, residual=residual)
            else:
                out = ttnn.add(residual, self.mlp(h, 1, True), memory_config=l1)
            return out, None
        if sparse:
            y = self.mlp.routed(h, 1, True, dense_out=True)
        else:
            y = self.mlp(h, 1, True, mc=l1, reduce=False, dense_out=True)
        return self._fast_residual(y, residual, next_norm)

    def decode(self, x, cos, sin, pos, absolute=None):
        """Attend to the paged latent cache (absorbed MLA when W_UK/W_UV and flash MLA are available)."""
        return self.finish(x, self._decode_attention(x, cos, sin, pos, absolute), 1, True)

    def _decode_attention(self, x, cos, sin, pos, absolute=None):
        import ttnn

        c = self.cfg
        w_uk = getattr(self, "w_uk", None)
        w_uv = getattr(self, "w_uv", None)
        mla_fn = getattr(ttnn.transformer, "paged_flash_multi_latent_attention_decode", None)
        absorbed = w_uk is not None and w_uv is not None and mla_fn is not None
        if absorbed:
            q_c, q_r, latent, kr = self._project_parts(x, cos, sin, True)
        else:
            q, latent, kr = self.project(x, cos, sin, True)
        dealloc = getattr(ttnn, "deallocate", None)
        row = ttnn.concat([latent, kr], dim=3)
        if dealloc is not None:
            dealloc(latent)
            dealloc(kr)
        if absorbed:
            self.cache.update_in_place(row, pos)
            if dealloc is not None:
                dealloc(row)
            hifi4 = ops.compute_config("hifi4")
            q_ct = ttnn.transpose(q_c, 1, 2)
            if dealloc is not None:
                dealloc(q_c)
            q_ab = ttnn.matmul(q_ct, w_uk, compute_kernel_config=hifi4)
            if dealloc is not None:
                dealloc(q_ct)
            q_abs = ttnn.transpose(q_ab, 1, 2)
            if dealloc is not None:
                dealloc(q_ab)
            q_mla = ttnn.concat([q_abs, q_r], dim=3)
            if dealloc is not None:
                dealloc(q_abs)
                dealloc(q_r)

            def attend(q):
                return mla_fn(
                    q,
                    self.cache.pages,
                    head_dim_v=c.kv_rank,
                    page_table_tensor=self.model.table,
                    cur_pos_tensor=pos,
                    is_causal=True,
                    scale=c.head_dim**-0.5,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    compute_kernel_config=hifi4,
                    program_config=self.model.sdpa,
                )

            if q_mla.shape[-2] <= TILE:
                a = attend(q_mla)
            else:
                # Two tiles of heads overflow a core's L1. The heads share the cache, so a tile
                # of them attends at a time. The last tile's padding rows attend as heads too: with
                # 16 heads or fewer the op takes an approximate exponential.
                whole = ops.rows(q_mla, math.ceil(q_mla.shape[-2] / TILE) * TILE)
                a = ttnn.concat(
                    [
                        attend(ttnn.slice(whole, [0, 0, k, 0], [1, 1, k + TILE, whole.shape[-1]]))
                        for k in range(0, whole.shape[-2], TILE)
                    ],
                    dim=2,
                )
            if dealloc is not None:
                dealloc(q_mla)
            lh = getattr(self, "local_heads", c.heads)
            if a.shape[-2] != lh:
                a_s = ttnn.slice(a, [0, 0, 0, 0], [1, 1, lh, c.kv_rank])
                if dealloc is not None:
                    dealloc(a)
                a = a_s
            at = ttnn.transpose(a, 1, 2)
            if dealloc is not None:
                dealloc(a)
            o_b = ttnn.matmul(at, w_uv, compute_kernel_config=hifi4)
            if dealloc is not None:
                dealloc(at)
            # [1, local_heads, 1, value] has the same logical row order as
            # [1, 1, local_heads, value]. Untilize before flattening the padded rows.
            rm = ttnn.to_layout(o_b, ttnn.ROW_MAJOR_LAYOUT)
            if dealloc is not None:
                dealloc(o_b)
            o = ttnn.to_layout(ttnn.reshape(rm, (1, 1, 1, lh * c.value)), ttnn.TILE_LAYOUT)
            if dealloc is not None:
                dealloc(rm)
            return o

        lh = getattr(self, "local_heads", c.heads)
        rows = self.cache.update(row, pos, absolute)
        k, v = self.expand(columns(rows, 0, c.kv_rank), columns(rows, c.kv_rank, c.cache_dim))
        a = ttnn.transformer.scaled_dot_product_attention_decode(
            q,
            k,
            v,
            cur_pos_tensor=pos,
            is_causal=True,
            scale=c.head_dim**-0.5,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=ops.compute_config("hifi4"),
            program_config=self.model.sdpa,
        )
        rm = ttnn.to_layout(a, ttnn.ROW_MAJOR_LAYOUT)
        o = ttnn.to_layout(ttnn.reshape(rm, (1, 1, 1, lh * c.value)), ttnn.TILE_LAYOUT)
        del q, k, v, a, rm, rows
        return o

    def finish(self, x, o, valid, decode):
        """Add the attention projection, then the dense or routed MLP and its residual."""
        import ttnn

        residual, h = self._output_norm(x, o, decode)
        if isinstance(self.mlp, SparseMLP):
            return self.mlp(h, valid, decode, residual=residual)
        return ttnn.add(residual, ops.rows(self.mlp(h, valid, decode), x.shape[-2]))

    def _output_norm(self, x, o, decode):
        import ttnn

        n = x.shape[-2]
        if (
            decode
            and n == 1
            and isinstance(self.o_proj, kernels.Weight)
            and getattr(self.o_proj, "mesh_axis", "none") == "row"
            and ops.can_reduce_add_rmsnorm_fast(x, x, self.mlp_norm)
        ):
            y_loc = ops.rows(self.o_proj(o, "hifi4", ttnn.L1_MEMORY_CONFIG), 1)
            residual, h = ops.reduce_add_rmsnorm_fast(
                y_loc, x, self.mlp_norm, self.cfg.eps, mc=ttnn.L1_MEMORY_CONFIG
            )
            return residual, h
        if decode and n == 1 and isinstance(self.o_proj, kernels.Weight):
            l1 = ttnn.L1_MEMORY_CONFIG
            residual = ops.linear(o, self.o_proj, mc=l1, residual=x)
            h = ops.rows(ops.rms_norm(residual, self.mlp_norm, self.cfg.eps, mc=l1), n)
        else:
            residual = ttnn.add(x, ops.rows(ops.linear(o, self.o_proj), n))
            h = ops.rows(ops.rms_norm(residual, self.mlp_norm, self.cfg.eps), n)
        return residual, h


def fast_missing(n_chips):
    """What the fused latent-attention path lacks here, or None."""
    import ttnn

    root = kernels.where()
    if root is None or not os.path.isfile(os.path.join(root, "attention", "mla_decode.py")):
        return "tensix-kernels v0.5.3 or later (--kernels)"
    if kernels.fast_linear_mod() is None or kernels.fast_rmsnorm_mod() is None:
        return "the dense reader of tensix-kernels"
    ops_needed = ("flash_mla_prefill", "paged_flash_multi_latent_attention_decode")
    if not all(hasattr(ttnn.transformer, name) for name in ops_needed):
        return "a TT-NN release with flash MLA"
    layout = ("TENSIX_MESH_MOE_TP", "TENSIX_MESH_ROW_DOWN", "TENSIX_MESH_HEAD_SHARD")
    if n_chips == 2 and any(os.environ.get(name, "1") == "0" for name in layout):
        return "the default two-chip tensor parallel layout"
    return None


class Glm47(Qwen3):
    """GLM-4.7-Flash decoder with absorbed paged MLA decode, traced decode, and untied BF16 head."""

    _trace_history_rows = 32

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        layout = export.glm47
        self.cfg = c = layout.cfg
        self.export, self.device, self.max_seq = export, device, max_seq
        self.trace, self._trace = bool(trace), None
        self._memory = None
        self.tp = False
        self.head_format = export.head_format
        if not 0 < max_seq <= c.max_positions:
            raise ValueError(f"max_seq {max_seq} outside 1..{c.max_positions}")
        ids = tuple(range(c.layers) if layers is None else sorted(set(layers)))
        for spec in layout.selected(ids, head):
            spec.validate(export)
        require_capacity(device, layout, ids, head, max_seq)
        import ttnn
        from ..device import chips

        # The fused latent-attention path, on by default where the installed kernels and TT-NN have it.
        # TENSIX_GLM47_FAST=0 selects the earlier path, =1 raises when something is missing.
        want, self.fast = os.environ.get("TENSIX_GLM47_FAST"), False
        if want != "0" and chips(device) in (1, 2) and ops._is_blackhole(device):
            self.n_chips = chips(device)
            missing = fast_missing(self.n_chips)
            if missing and want == "1":
                raise RuntimeError(f"TENSIX_GLM47_FAST needs {missing}")
            self.fast = missing is None

        blocks = math.ceil(max_seq / TILE)
        self.table = ttnn.from_torch(
            torch.arange(blocks, dtype=torch.int32)[None], dtype=ttnn.int32, device=device
        )
        self.rope = LatentRope(device, c.rotary, blocks * TILE, c.theta)
        self.rope_shard = height_shard(device, c.rotary)
        self.cache_shard = height_shard(device, c.cache_dim)
        self.sdpa = ops.sdpa_config(device)
        self.layers = {i: Layer(self, i) for i in ids}
        self.head = self.khead = None
        if head:
            self.embedding = ttnn.as_tensor(
                export.get(export.embed_name),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.final_norm = ops.norm_weight(device, export.get("model.norm.weight"))
            w = export.get(export.head_name)
            if kernels.enabled():
                try:
                    self.khead = kernels.FastHead(device, w, fmt=export.head_format)
                except (ImportError, ValueError, RuntimeError):
                    self.khead = kernels.Head(device, w)
            else:
                self.head = ops.matrix(device, w, export.head_format, kernel=False)

        if trace or kernels.enabled() or ops._is_blackhole(device):
            self._decode_plan = prepare_decode(self)

    def check_prefill(self, i, x, tokens):
        return self.layers[i].prefill(x, *self.rope.prefill(0, x.shape[-2]), len(tokens))

    @planned_decode
    def check_decode(self, i, x, token, p):
        pos, idx = self.position(p)
        if self.fast:
            return self._fast_decode_layers(x, pos, idx, layers=(self.layers[i],))[0]
        return self.layers[i].decode(x, *self.rope.decode(idx, self.rope_shard), pos, p)

    def prefill_layers(self, x, valid=None):
        cos, sin = self.rope.prefill(0, x.shape[-2])
        for layer in self.layers.values():
            x = layer.prefill(x, cos, sin, x.shape[-2] if valid is None else valid)
        return x

    def prefill(self, tokens):
        import ttnn

        self.release_trace()
        n = len(tokens)
        x = self.prefill_layers(self.embed(self.ids(tokens)), n)
        return self.greedy(ttnn.slice(x, [0, 0, n - 1, 0], [1, 1, n, self.cfg.dim]), 1)[0]

    @planned_decode
    def _decode_layers(self, x, cur, idx):
        if self.fast:
            return self._fast_decode_layers(x, cur, idx)[0]
        cos, sin = self.rope.decode(idx, self.rope_shard)
        for layer in self.layers.values():
            x = layer.decode(x, cos, sin, cur)
        return x

    @planned_decode
    def decode_layers(self, x, pos):
        cur, idx = self.position(pos)
        if self.fast:
            return self._fast_decode_layers(x, cur, idx)[0]
        cos, sin = self.rope.decode(idx, self.rope_shard)
        for layer in self.layers.values():
            x = layer.decode(x, cos, sin, cur, pos)
        return x

    def _fast_decode_layers(self, x, cur, idx, *, final_norm=None, layers=None):
        import ttnn

        layers = tuple(self.layers.values()) if layers is None else layers
        l1 = ttnn.L1_MEMORY_CONFIG
        x = ttnn.to_memory_config(x, l1)
        if not layers:
            h = ops.rms_norm(x, final_norm, self.cfg.eps, mc=l1) if final_norm is not None else None
            return x, h
        cos, sin = self._fast_decode_rope(idx)
        h = layers[0]._normed(x, mc=l1)
        for i, layer in enumerate(layers):
            next_norm = layers[i + 1].attn_norm if i + 1 < len(layers) else final_norm
            o = layer.fast_decode_attention(h, cos, sin, cur)
            ttnn.deallocate(h)
            x, h = layer.fast_decode_finish(x, o, next_norm)
            ttnn.deallocate(o)
        return x, h

    def _fast_decode_rope(self, idx):
        import ttnn

        return tuple(
            ttnn.unsqueeze_to_4D(ttnn.embedding(
                idx, table, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG,
            ))
            for table in (self.rope.cos_rows, self.rope.sin_rows)
        )

    @planned_decode
    def _decode_step(self, ids, cur, idx):
        if not self.fast:
            return super()._decode_step(ids, cur, idx)
        import ttnn

        x = self.embed(ids, rows=1, mc=ttnn.L1_MEMORY_CONFIG)
        x, h = self._fast_decode_layers(x, cur, idx, final_norm=self.final_norm)
        ttnn.deallocate(x)
        top = self._head_top1(h)
        ttnn.deallocate(h)
        return top

    @planned_decode
    def decode(self, token, pos):
        if self.trace:
            return self.decode_traced(token, pos)
        return self.greedy(self.decode_layers(self.embed(self.ids([token]), rows=1), pos), 1)[0]

    def verify(self, tokens, pos):
        raise NotImplementedError("glm4_moe_lite: speculative verification is unsupported")
