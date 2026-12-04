# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""GLM-4.7-Flash on one chip. Each decoder layer keeps normalized KV latents and one rotary
key per position. The first layer has a dense SwiGLU. The others add a shared SwiGLU and four
sigmoid-routed experts. The eager embedding, final norm and greedy head use the Qwen3 interface.
"""

import math

import torch

from .. import kernels, ops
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

    def update(self, row, pos, absolute):
        """Write the row and expose its page and the earlier pages. SDPA masks the unused tail."""
        import ttnn

        m = self.model
        shard = ttnn.interleaved_to_sharded(row, m.cache_shard)
        ttnn.experimental.paged_update_cache(
            self.pages, shard, update_idxs_tensor=pos, page_table=m.table
        )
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
        self.q_a, self.q_b = matrix("self_attn.q_a_proj"), matrix(Q_B)
        self.kv_a, self.kv_b = matrix(KV_A), matrix("self_attn.kv_b_proj")
        self.o_proj = matrix("self_attn.o_proj")
        self.mlp = SparseMLP(model, specs) if i else load_glu(model, specs, "mlp")
        self.cache = LatentCache(model)

    def project(self, x, cos, sin, decode):
        """Compute low-rank Q and KV, rotating only the channel suffix of Q and the shared key."""
        import ttnn

        c = self.cfg
        n = x.shape[-2]
        h = ops.rows(ops.rms_norm(x, self.attn_norm, c.eps), n)
        q_latent = ops.rows(ops.rms_norm(ops.linear(h, self.q_a), self.q_norm, 1e-6), n)
        q = heads(ops.rows(ops.linear(q_latent, self.q_b), n), c.heads, c.head_dim, decode)
        kv = ops.rows(ops.linear(h, self.kv_a), n)
        latent = ops.rows(ops.rms_norm(columns(kv, 0, c.kv_rank), self.kv_norm, 1e-6), n)

        def rotate(t):
            if decode:
                t = ttnn.interleaved_to_sharded(t, self.model.rope_shard)
            t = ttnn.experimental.rotary_embedding_hf(t, cos, sin, is_decode_mode=decode)
            return ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG) if decode else t

        qr = rotate(columns(q, c.content, c.head_dim))
        kr = rotate(columns(kv, c.kv_rank, c.cache_dim))
        return ttnn.concat([columns(q, 0, c.content), qr], dim=3), latent, kr

    def expand(self, latent, rotary_key):
        """Expand kv_b's consecutive [content key, value] heads and attach the shared rotary key."""
        import ttnn

        c = self.cfg
        kv = heads(ops.linear(latent, self.kv_b), c.heads, c.content + c.value)
        shared = ttnn.repeat(rotary_key, ttnn.Shape([1, c.heads, 1, 1]))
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

    def decode(self, x, cos, sin, pos, absolute):
        """Attend to the updated cache through absolute, using the same position on the device."""
        import ttnn

        c = self.cfg
        q, latent, kr = self.project(x, cos, sin, True)
        rows = self.cache.update(ttnn.concat([latent, kr], dim=3), pos, absolute)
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
        o = ttnn.to_layout(ttnn.reshape(rm, (1, 1, 1, c.heads * c.value)), ttnn.TILE_LAYOUT)
        del q, k, v, a, rm, rows, latent, kr
        return self.finish(x, o, 1, True)

    def finish(self, x, o, valid, decode):
        """Add the attention projection, then the dense or routed MLP and its residual."""
        import ttnn

        n = x.shape[-2]
        residual = ttnn.add(x, ops.rows(ops.linear(o, self.o_proj), n))
        h = ops.rows(ops.rms_norm(residual, self.mlp_norm, self.cfg.eps), n)
        return ttnn.add(residual, ops.rows(self.mlp(h, valid, decode), n))


class Glm47(Qwen3):
    """Eager GLM decoder with one cache per selected layer and an optional untied BF16 head."""

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        if trace:
            raise NotImplementedError("glm4_moe_lite: traced decode is unsupported")
        layout = export.glm47
        self.cfg = c = layout.cfg
        self.export, self.device, self.max_seq = export, device, max_seq
        self.trace, self._trace = False, None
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
                self.khead = kernels.Head(device, w)
            else:
                self.head = ops.matrix(device, w, export.head_format, kernel=False)

    def check_prefill(self, i, x, tokens):
        return self.layers[i].prefill(x, *self.rope.prefill(0, x.shape[-2]), len(tokens))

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

        n = len(tokens)
        x = self.prefill_layers(self.embed(self.ids(tokens)), n)
        return self.greedy(ttnn.slice(x, [0, 0, n - 1, 0], [1, 1, n, self.cfg.dim]), 1)[0]

    def decode_layers(self, x, pos):
        cur, idx = self.position(pos)
        cos, sin = self.rope.decode(idx, self.rope_shard)
        for layer in self.layers.values():
            x = layer.decode(x, cos, sin, cur, pos)
        return x

    def decode(self, token, pos):
        return self.greedy(self.decode_layers(self.embed(self.ids([token]), rows=1), pos), 1)[0]

    def verify(self, tokens, pos):
        raise NotImplementedError("glm4_moe_lite: speculative verification is unsupported")

    def decode_traced(self, token, pos):
        raise NotImplementedError("glm4_moe_lite: traced decode is unsupported")
