# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GLM-4.7-Flash on one chip. Each decoder layer keeps normalized KV latents and one rotary
key per position. The first layer has a dense SwiGLU. The others add a shared SwiGLU and four
sigmoid-routed experts. The eager embedding, final norm and greedy head use the Qwen3 interface.
"""

import math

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
        import os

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

        self.q_a, self.q_b = matrix("self_attn.q_a_proj"), matrix(Q_B)
        self.kv_a, self.kv_b = matrix(KV_A), matrix("self_attn.kv_b_proj")
        kv_b_raw = ex.get(specs["self_attn.kv_b_proj.weight"].name)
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
        return self.finish(x, o, valid, False)

    def decode(self, x, cos, sin, pos, absolute=None):
        """Attend to the paged latent cache (absorbed MLA when W_UK/W_UV and flash MLA are available)."""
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
            return self.finish(x, o, 1, True)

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
        return self.finish(x, o, 1, True)

    def finish(self, x, o, valid, decode):
        """Add the attention projection, then the dense or routed MLP and its residual."""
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
            if isinstance(self.mlp, SparseMLP):
                return self.mlp(h, valid, decode, residual=residual)
            return ttnn.add(residual, ops.rows(self.mlp(h, valid, decode), n))
        if decode and n == 1 and isinstance(self.o_proj, kernels.Weight):
            l1 = ttnn.L1_MEMORY_CONFIG
            residual = ops.linear(o, self.o_proj, mc=l1, residual=x)
            h = ops.rows(ops.rms_norm(residual, self.mlp_norm, self.cfg.eps, mc=l1), n)
        else:
            residual = ttnn.add(x, ops.rows(ops.linear(o, self.o_proj), n))
            h = ops.rows(ops.rms_norm(residual, self.mlp_norm, self.cfg.eps), n)
        if isinstance(self.mlp, SparseMLP):
            return self.mlp(h, valid, decode, residual=residual)
        return ttnn.add(residual, ops.rows(self.mlp(h, valid, decode), n))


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
        cos, sin = self.rope.decode(idx, self.rope_shard)
        for layer in self.layers.values():
            x = layer.decode(x, cos, sin, cur)
        return x

    @planned_decode
    def decode_layers(self, x, pos):
        cur, idx = self.position(pos)
        cos, sin = self.rope.decode(idx, self.rope_shard)
        for layer in self.layers.values():
            x = layer.decode(x, cos, sin, cur, pos)
        return x

    @planned_decode
    def decode(self, token, pos):
        if self.trace:
            return self.decode_traced(token, pos)
        return self.greedy(self.decode_layers(self.embed(self.ids([token]), rows=1), pos), 1)[0]

    def verify(self, tokens, pos):
        raise NotImplementedError("glm4_moe_lite: speculative verification is unsupported")
