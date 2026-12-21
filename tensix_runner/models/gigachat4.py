# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GigaChat4 generation on one device with short-convolution GDN and gated MLA."""

import math
import secrets
from types import SimpleNamespace

import torch

from .. import ops
from ..device import decode_planned, info, planned_decode
from ..rope import HfRope
from .gigachat4_export import NORMS, TILE, dram_budget
from .gigachat4_moe import MoE, SwiGLU
from .glm47 import LatentCache, LatentRope, columns, heads, height_shard
from .qwen3 import Qwen3, head_logits
from .qwen35 import GatedDeltaNet


def row_range(x, start, stop):
    import ttnn

    b, h, _, d = x.shape
    return ttnn.slice(x, [0, 0, start, 0], [b, h, stop, d])


class LayerWeights:
    def __init__(self, model, i=None):
        self.model, self.device = model, model.device
        layout = model.export.gigachat4
        self.specs = {s.name: s for s in layout.head} if i is None else layout.layers[i]

    def get(self, key):
        return self.model.export.get(self.specs[key].name)

    def matrix(self, key, value=None, fmt=None):
        key += ".weight"
        w = self.get(key) if value is None else value
        return ops.matrix(self.device, w, fmt or self.specs[key].fmt, kernel=False)

    def row(self, key, dtype):
        import ttnn

        return ttnn.as_tensor(
            self.get(key).reshape(1, 1, 1, -1),
            dtype=dtype,
            device=self.device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )


class GatedNorm:
    """Weighted RMSNorm multiplied by the sigmoid of a rank-16 SiLU MLP."""

    def __init__(self, w, key):
        self.eps, self.scale = w.model.cfg.eps, w.model.cfg.norm_scale
        self.weight = ops.norm_weight(w.device, w.get(key + ".weight"))
        self.up = w.matrix(key + ".gate_up_projection")
        self.down = w.matrix(key + ".gate_down_projection")

    def __call__(self, x):
        import ttnn

        rows = x.shape[-2]
        mc = ttnn.L1_MEMORY_CONFIG if rows == 1 and decode_planned() else ttnn.DRAM_MEMORY_CONFIG
        h = ops.rows(ops.rms_norm(x, self.weight, self.eps, mc=mc), rows)
        inner = ops.linear(h, self.up, mc=mc)
        gate = ops.rows(ops.linear(ttnn.silu(inner, memory_config=mc), self.down, mc=mc), rows)
        gate = ttnn.typecast(gate, ttnn.float32, memory_config=mc)
        gate = ttnn.typecast(ttnn.sigmoid(gate, memory_config=mc), ttnn.bfloat16, memory_config=mc)
        scaled = ttnn.multiply(h, self.scale, memory_config=mc)
        return ttnn.multiply(scaled, gate, memory_config=mc)


def split_gdn_weights(c, qkvz, ba):
    """Move whole Q, K, V and Z output tiles out of their checkpoint key-head groups."""
    group_value = c.vd // c.k_heads
    q, k, v, z = qkvz.reshape(c.k_heads, -1, c.dim).split(
        (c.k_dim, c.k_dim, group_value, group_value),
        dim=1,
    )
    b, a = ba.reshape(c.k_heads, -1, c.dim).chunk(2, dim=1)
    return (
        torch.cat([part.reshape(-1, c.dim) for part in (q, k, v)]),
        z.reshape(-1, c.dim),
        torch.cat([part.reshape(-1, c.dim) for part in (a, b)]),
    )


class GigaDeltaNet(GatedDeltaNet):
    def __init__(self, w):
        import ttnn

        self.model = w.model
        c = self.model.cfg
        self.fused_delta = w.device.arch() == ttnn.device.Arch.BLACKHOLE
        self.kd, self.vd, self.conv_dim = c.kd, c.vd, c.conv_dim
        qkvz = "self_attn.in_proj_qkvz"
        ba = "self_attn.in_proj_ba"
        qkv, z, ab = split_gdn_weights(c, w.get(qkvz + ".weight"), w.get(ba + ".weight"))
        self.qkv_fmt = self.z_fmt = w.specs[qkvz + ".weight"].fmt
        self.out_fmt = w.specs["self_attn.out_proj.weight"].fmt
        self.wqkv, self.wz = w.matrix(qkvz, qkv), w.matrix(qkvz, z)
        self.wab = w.matrix(ba, ab)
        self.wout = w.matrix("self_attn.out_proj")
        self.norm = w.row("self_attn.norm.weight", ttnn.float32)
        self.a_neg = ttnn.neg(ttnn.exp(w.row("self_attn.A_log", ttnn.float32)))
        self.dt_bias = w.row("self_attn.dt_bias", ttnn.float32)
        depthwise = w.get("self_attn.conv1d.weight")[:, 0].T
        self.taps = [
            ttnn.as_tensor(
                tap.float().reshape(1, 1, 1, -1),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=w.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for tap in depthwise
        ]
        self.conv_state = [
            ttnn.zeros(
                (1, 1, 1, c.conv_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=w.device
            )
            for _ in range(c.conv - 1)
        ]
        self.state = ttnn.zeros(
            (1, c.v_heads, c.k_dim, c.v_dim),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=w.device,
        )

    def _gates(self, h, n):
        import ttnn

        v = self.model.cfg.v_heads
        ab = ops.linear(h, self.wab)
        a, b = columns(ab, 0, v), columns(ab, v, 2 * v)
        g = self.a_neg * ttnn.softplus(ttnn.typecast(a, ttnn.float32) + self.dt_bias)
        beta = ttnn.typecast(ttnn.sigmoid(b), ttnn.float32)
        return ttnn.reshape(g, (1, n, v)), ttnn.reshape(beta, (1, n, v))

    def _out(self, o, z):
        import ttnn

        c = self.model.cfg
        h = ttnn.typecast(o, ttnn.float32)
        ms = ttnn.mean(ttnn.square(h), dim=-1, keepdim=True)
        h = h * ttnn.rsqrt(ms + c.gdn_eps) * self.norm
        h = ttnn.typecast(h * ttnn.sigmoid(ttnn.typecast(z, ttnn.float32)), ttnn.bfloat16)
        h = ttnn.reshape(h * c.gdn_scale, (1, 1, h.shape[1], self.vd))
        return ops.linear(h, self.wout)

    def _convolve(self, inputs):
        import ttnn

        terms = (
            ttnn.typecast(row, ttnn.float32) * tap
            for row, tap in zip(inputs, self.taps, strict=True)
        )
        acc = next(terms)
        for term in terms:
            acc = acc + term
        return ttnn.silu(ttnn.typecast(acc, ttnn.bfloat16))

    def _conv_prefill(self, rm):
        import ttnn

        k, n = self.model.cfg.conv, rm.shape[-2]
        pad = ttnn.zeros(
            (1, 1, k - 1, self.conv_dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=rm.device(),
        )
        window = ttnn.concat([pad, rm], dim=2)
        return self._convolve(
            ttnn.to_layout(row_range(window, j, j + n), ttnn.TILE_LAYOUT) for j in range(k)
        )

    def _conv_decode(self, qkv):
        # Eager only. Each QKV projection owns its row, so retain it until
        # it ages out of the window. A streamed layer saves this list too.
        out = self._convolve([*self.conv_state, qkv])
        if self.conv_state:
            self.conv_state.pop(0)
            self.conv_state.append(qkv)
        return out

    def _l2(self, x, heads, rows=1):
        """Keep the BF16 square, sum, epsilon, rsqrt and product roundings of the eager L2 norm."""
        import ttnn

        y = ttnn.reshape(x, (1, rows, heads, x.shape[-1] // heads))
        squares = ttnn.typecast(ttnn.square(y), ttnn.float32)
        total = ttnn.typecast(ttnn.sum(squares, dim=-1, keepdim=True), ttnn.bfloat16)
        return y * ttnn.rsqrt(total + 1e-6)

    def _recurrent_step(self, q, k, v, g, beta, state):
        """One FP32 device recurrence for architectures without the fused GDN ops."""
        import ttnn

        c = self.model.cfg
        q, k, v = (ttnn.typecast(ttnn.transpose(x, 1, 2), ttnn.float32) for x in (q, k, v))
        if c.v_heads != c.k_heads:
            repeat = c.v_heads // c.k_heads
            q, k = (ttnn.repeat_interleave(x, repeat, dim=1) for x in (q, k))
        k = ttnn.transpose(k, -2, -1)
        state = state * ttnn.reshape(ttnn.exp(g), (1, c.v_heads, 1, 1))
        old = ttnn.sum(state * k, dim=-2, keepdim=True)
        delta = (v - old) * ttnn.reshape(beta, (1, c.v_heads, 1, 1))
        state = state + k * delta
        q = ttnn.transpose(q, -2, -1) * c.k_dim**-0.5
        out = ttnn.sum(state * q, dim=-2, keepdim=True)
        return ttnn.transpose(out, 1, 2), state

    def prefill(self, h, cos, sin, n):
        recurrence = None if self.fused_delta else self._recurrent_prefill
        return super().prefill(h, cos, sin, n, recurrence=recurrence)

    def _recurrent_prefill(self, q, k, v, g, beta, rows, valid):
        import ttnn

        c = self.model.cfg
        v = ttnn.reshape(v, (1, rows, c.v_heads, c.v_dim))
        state = ttnn.zeros_like(self.state)
        outputs = []
        for p in range(valid):
            inputs = [
                ttnn.slice(x, [0, p, 0, 0], [1, p + 1, x.shape[2], x.shape[3]]) for x in (q, k, v)
            ]
            gates = [ttnn.slice(x, [0, p, 0], [1, p + 1, c.v_heads]) for x in (g, beta)]
            out, state = self._recurrent_step(*inputs, *gates, state)
            outputs.append(ttnn.typecast(out, ttnn.bfloat16))
        if rows > valid:
            outputs.append(
                ttnn.zeros(
                    (1, rows - valid, c.v_heads, c.v_dim),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=v.device(),
                )
            )
        return ttnn.concat(outputs, dim=1) if len(outputs) > 1 else outputs[0], state

    def decode(self, h, _cos, _sin, _pos, _absolute):
        import ttnn

        c = self.model.cfg
        g, beta = self._gates(h, 1)
        x = self._conv_decode(ops.rows(ops.linear(h, self.wqkv), 1))
        q = self._l2(columns(x, 0, self.kd), c.k_heads)
        k = self._l2(columns(x, self.kd, 2 * self.kd), c.k_heads)
        v = ttnn.reshape(columns(x, 2 * self.kd, self.conv_dim), (1, 1, c.v_heads, c.v_dim))
        if self.fused_delta:
            out, state = ttnn.transformer.fused_recurrent_gated_delta_rule(
                q, k, v, g, beta, initial_state=self.state, output_final_state=True
            )
        else:
            out, state = self._recurrent_step(q, k, v, g, beta, self.state)
        if (
            state.shape == self.state.shape
            and state.dtype == self.state.dtype
            and state.layout == self.state.layout
            and state.memory_config() == self.state.memory_config()
        ):
            self.state = state
        else:
            ttnn.copy(state, self.state)
        o = ttnn.to_layout(ttnn.typecast(out, ttnn.bfloat16), ttnn.TILE_LAYOUT)
        z = ttnn.reshape(ops.rows(ops.linear(h, self.wz), 1), (1, 1, c.v_heads, c.v_dim))
        return self._out(o, z)


def yarn_gain(factor, mscale=1.0):
    return 1.0 + 0.1 * mscale * math.log(max(factor, 1.0))


class YarnRope(HfRope):
    """Device-built YaRN tables in the same layouts as GLM's latent rotary tables."""

    def __init__(self, device, c, length):
        import ttnn

        self.device, self.head_dim, self.max_seq = device, c.rotary, length
        rope = c.rope
        original = rope["original_max_position_embeddings"]
        factor = rope.get("factor") or c.max_positions / original
        mscale, all_dims = rope.get("mscale"), rope.get("mscale_all_dim")
        gain = rope.get("attention_factor")
        if gain is None:
            gain = (
                yarn_gain(factor, mscale) / yarn_gain(factor, all_dims)
                if mscale and all_dims
                else yarn_gain(factor)
            )

        def correction(beta):
            return c.rotary * math.log(original / (2 * math.pi * beta)) / (2 * math.log(c.theta))

        low, high = correction(rope.get("beta_fast") or 32), correction(rope.get("beta_slow") or 1)
        if rope.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        low, high = max(0, low), min(c.rotary - 1, high)

        def axis(n, shape):
            values = ttnn.arange(0, n, 1, dtype=ttnn.float32, device=device)
            return ttnn.to_layout(ttnn.reshape(values, shape), ttnn.TILE_LAYOUT)

        pair = axis(c.rotary // 2, (1, 1, 1, c.rotary // 2))
        freq = ttnn.exp(pair * (-2 * math.log(c.theta) / c.rotary))
        ramp = ttnn.clamp((pair - low) * (1 / (high - low or 0.001)), min=0.0, max=1.0)
        freq = freq * (1.0 - ramp) + freq * ramp * (1.0 / factor)
        half = axis(length, (1, 1, length, 1)) * freq
        angles = ttnn.concat([half, half], dim=3)
        self.cos_tile = ttnn.typecast(ttnn.cos(angles) * gain, ttnn.bfloat16)
        self.sin_tile = ttnn.typecast(ttnn.sin(angles) * gain, ttnn.bfloat16)

        def rows(x):
            return ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (length, c.rotary))

        self.cos_rows, self.sin_rows = rows(self.cos_tile), rows(self.sin_tile)


class MLA:
    def __init__(self, w, i):
        import ttnn

        self.model, self.cfg = w.model, w.model.cfg
        c = self.cfg
        self.q_norm = GatedNorm(w, "self_attn.q_a_layernorm")
        self.kv_norm = GatedNorm(w, "self_attn.kv_a_layernorm")
        self.q_a, self.q_b, self.kv_a, self.kv_b, self.out = (
            w.matrix("self_attn." + key)
            for key in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")
        )
        self.gate = w.matrix("self_attn.gate_proj") if c.gated_attention else None
        self.topk = c.index_topk if i in c.dsa else None
        self.run_indexer = self.topk is not None and self.model.max_seq > self.topk
        self.cache_width = c.cache_dim + (c.index_dim if self.run_indexer else 0)
        self.cache = LatentCache(
            SimpleNamespace(
                device=w.device,
                max_seq=self.model.max_seq,
                table=self.model.table,
                cfg=SimpleNamespace(cache_dim=self.cache_width),
                cache_shard=height_shard(w.device, self.cache_width),
            )
        )
        if self.run_indexer:
            self.idx_q, self.idx_k, self.idx_weight = (
                w.matrix("self_attn.indexer." + key) for key in ("wq_b", "wk", "weights_proj")
            )
            self.idx_norm = w.row("self_attn.indexer.k_norm.weight", ttnn.bfloat16)
        gain = yarn_gain(c.rope.get("factor", 1.0), c.rope.get("mscale_all_dim") or 0.0)
        self.scale = gain**2 / math.sqrt(c.head_dim)

    def rotate(self, x, cos, sin, decode, interleave=False):
        import ttnn

        if interleave:
            idx = ttnn.repeat(self.model.pair_order, ttnn.Shape([*tuple(x.shape)[:-1], 1]))
            x = ttnn.gather(x, -1, idx)
        if decode and x.shape[2] > TILE:
            # The indexer has more heads than fit in a decode rotary shard.
            cos, sin = (ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG) for t in (cos, sin))
            half = self.cfg.rotary // 2
            rotated = ttnn.concat(
                [ttnn.neg(columns(x, half, 2 * half)), columns(x, 0, half)], dim=3
            )
            return x * cos + rotated * sin
        if decode:
            x = ttnn.interleaved_to_sharded(x, self.model.rope_shard)
        x = ttnn.experimental.rotary_embedding_hf(x, cos, sin, is_decode_mode=decode)
        return ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG) if decode else x

    def project(self, x, cos, sin, decode):
        import ttnn

        c, n = self.cfg, x.shape[-2]
        q_in = self.q_norm(ops.rows(ops.linear(x, self.q_a), n)) * c.alpha_q
        q = heads(ops.rows(ops.linear(q_in, self.q_b), n), c.heads, c.head_dim, decode)
        qr = self.rotate(columns(q, c.content, c.head_dim), cos, sin, decode, c.interleave)
        q = ttnn.concat([columns(q, 0, c.content), qr], dim=3)
        kv = ops.rows(ops.linear(x, self.kv_a), n)
        latent = self.kv_norm(columns(kv, 0, c.kv_rank)) * c.alpha_kv
        kr = self.rotate(columns(kv, c.kv_rank, c.cache_dim), cos, sin, decode, c.interleave)
        fields = [latent, kr]
        index = None
        if self.run_indexer:
            iq = heads(
                ops.rows(ops.linear(q_in, self.idx_q), n), c.index_heads, c.index_dim, decode
            )
            iq = ttnn.concat(
                [
                    self.rotate(columns(iq, 0, c.rotary), cos, sin, decode),
                    columns(iq, c.rotary, c.index_dim),
                ],
                dim=3,
            )
            ik = ops.rows(ops.rms_norm(ops.linear(x, self.idx_k), None, c.index_eps), n)
            ik = ik * self.idx_norm
            ik = ttnn.concat(
                [
                    self.rotate(columns(ik, 0, c.rotary), cos, sin, decode),
                    columns(ik, c.rotary, c.index_dim),
                ],
                dim=3,
            )
            fields.append(ik)
            weights = ttnn.transpose(ops.rows(ops.linear(x, self.idx_weight), n), 2, 3)
            index = (iq, weights * c.index_heads**-0.5)
        return q, ttnn.concat(fields, dim=3), index

    def expand(self, rows):
        import ttnn

        c = self.cfg
        latent, rotary = columns(rows, 0, c.kv_rank), columns(rows, c.kv_rank, c.cache_dim)
        kv = heads(ops.linear(latent, self.kv_b), c.heads, c.content + c.value)
        rotary = ttnn.repeat(rotary, ttnn.Shape([1, c.heads, 1, 1]))
        return ttnn.concat([columns(kv, 0, c.content), rotary], dim=3), columns(
            kv, c.content, c.content + c.value
        )

    def dense_prefill(self, q, rows):
        import ttnn

        k, v = self.expand(rows)
        y = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            self.pad_value(v),
            is_causal=True,
            scale=self.scale,
            compute_kernel_config=ops.compute_config(),
            program_config=self.model.sdpa,
        )
        return ttnn.experimental.nlp_concat_heads(
            columns(y, 0, self.cfg.value), memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def pad_value(self, v):
        """The stock SDPA kernels use the same physical head width for Q, K and V."""
        import ttnn

        width = self.cfg.head_dim - self.cfg.value
        if not width:
            return v
        b, h, rows, _ = v.shape
        zeros = ttnn.zeros(
            (b, h, rows, width),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=v.device(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return ttnn.concat((v, zeros), dim=-1)

    def select(self, q, weights, rows, n):
        """Find causal top-k index scores in bounded blocks, keeping ids on the device."""
        import ttnn

        c = self.cfg
        best = ids = None
        for start in range(0, n, 4096):
            stop = min(n, start + 4096)
            k = columns(row_range(rows, start, stop), c.cache_dim, self.cache_width)
            dot = ttnn.matmul(
                q, ttnn.transpose(k, -2, -1), compute_kernel_config=self.model.compute
            )
            score = ttnn.sum(
                ttnn.typecast(ttnn.relu(dot), ttnn.float32) * weights, dim=2, keepdim=True
            )
            ordered, order = ttnn.sort(score * c.index_dim**-0.5, descending=True, stable=True)
            take = min(self.topk, stop - start)
            new_best = columns(ordered, 0, take)
            new_ids = ttnn.typecast(columns(order, 0, take), ttnn.float32) + start
            if best is None:
                best, ids = new_best, new_ids
            else:
                best, order = ttnn.sort(
                    ttnn.concat([best, new_best], dim=3), descending=True, stable=True
                )
                best = columns(best, 0, self.topk)
                ids = ttnn.gather(
                    ttnn.concat([ids, new_ids], dim=3), 3, columns(order, 0, self.topk)
                )
        return ids

    def sparse_row(self, q, iq, weights, rows, n):
        import ttnn

        ids = self.select(iq, ttnn.typecast(weights, ttnn.float32), rows, n)
        ids, _ = ttnn.sort(ids, descending=False, stable=True)
        ids = ttnn.typecast(ids, ttnn.uint32)
        ids = ttnn.reshape(ttnn.to_layout(ids, ttnn.ROW_MAJOR_LAYOUT), (1, self.topk))
        shape = (rows.shape[-2], self.cache_width)
        table = ttnn.reshape(ttnn.to_layout(rows, ttnn.ROW_MAJOR_LAYOUT), shape)
        picked = ttnn.reshape(
            ttnn.embedding(ids, table, layout=ttnn.TILE_LAYOUT), (1, 1, self.topk, shape[1])
        )
        k, v = self.expand(picked)
        q = ttnn.transpose(q, 1, 2)
        score = ttnn.matmul(
            q,
            ttnn.transpose(k, -2, -1),
            compute_kernel_config=self.model.compute,
            dtype=ttnn.float32,
        )
        probs = ttnn.typecast(
            ttnn.softmax(
                score * self.scale,
                dim=-1,
                numeric_stable=True,
                compute_kernel_config=ops.compute_config("hifi4"),
            ),
            q.dtype,
        )
        out = ttnn.matmul(probs, v, compute_kernel_config=self.model.compute)
        return self.join_heads(out)

    def join_heads(self, y):
        import ttnn

        rm = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.to_layout(
            ttnn.reshape(rm, (1, 1, 1, self.cfg.heads * self.cfg.value)), ttnn.TILE_LAYOUT
        )

    def finish(self, x, a):
        import ttnn

        if self.gate is not None:
            g = ops.rows(ops.linear(x, self.gate), x.shape[-2])
            a = ttnn.typecast(
                ttnn.typecast(a, ttnn.float32) * ttnn.sigmoid(ttnn.typecast(g, ttnn.float32)),
                ttnn.bfloat16,
            )
        return ops.rows(ops.linear(a, self.out), x.shape[-2])

    def sparse_prefill_row(self, q, iq, weights, rows, position):
        import ttnn

        end = position + 1
        return self.sparse_row(
            ttnn.transpose(row_range(q, position, end), 1, 2),
            ttnn.transpose(row_range(iq, position, end), 1, 2),
            columns(weights, position, end),
            rows,
            end,
        )

    def prefill(self, x, cos, sin, valid):
        import ttnn

        q, rows, index = self.project(x, cos, sin, False)
        self.cache.fill(rows)
        if index is None or valid <= self.topk:
            return self.finish(x, self.dense_prefill(q, rows))

        prefix = math.ceil(self.topk / TILE) * TILE
        dense = self.dense_prefill(row_range(q, 0, prefix), row_range(rows, 0, prefix))
        blocks = [row_range(dense, 0, self.topk)]
        iq, weights = index
        for start in range(self.topk, valid, TILE):
            outputs = [
                self.sparse_prefill_row(q, iq, weights, rows, p)
                for p in range(start, min(valid, start + TILE))
            ]
            blocks.append(ttnn.concat(outputs, dim=2) if len(outputs) > 1 else outputs[0])
        out = ops.rows(ttnn.concat(blocks, dim=2), x.shape[-2])
        return self.finish(x, out)

    def decode(self, x, cos, sin, pos, absolute):
        import ttnn

        q, row, index = self.project(x, cos, sin, True)
        rows = self.cache.update(row, pos, absolute)
        if index is not None and absolute + 1 > self.topk:
            iq, weights = index
            return self.finish(x, self.sparse_row(q, iq, weights, rows, absolute + 1))
        k, v = self.expand(rows)
        y = ttnn.transformer.scaled_dot_product_attention_decode(
            q,
            k,
            self.pad_value(v),
            cur_pos_tensor=pos,
            is_causal=True,
            scale=self.scale,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=ops.compute_config(),
            program_config=self.model.sdpa,
        )
        return self.finish(x, self.join_heads(columns(y, 0, self.cfg.value)))


class Layer:
    def __init__(self, model, i):
        w = LayerWeights(model, i)
        self.attn = MLA(w, i) if i in model.cfg.mla else GigaDeltaNet(w)
        self.pre_attn, self.post_attn, self.pre_mlp, self.post_mlp = (
            GatedNorm(w, key) for key in NORMS
        )
        self.mlp = SwiGLU(w, "mlp") if i < model.cfg.dense_layers else MoE(w)

    def finish(self, x, y, valid):
        import ttnn

        rows = x.shape[-2]
        mc = ttnn.L1_MEMORY_CONFIG if rows == 1 and decode_planned() else ttnn.DRAM_MEMORY_CONFIG
        x = ttnn.add(x, self.post_attn(ops.rows(y, rows)), memory_config=mc)
        h = self.pre_mlp(x)
        y = self.mlp(h, valid) if isinstance(self.mlp, MoE) else self.mlp(h)
        return ttnn.add(x, self.post_mlp(ops.rows(y, rows)), memory_config=mc)

    def prefill(self, x, cos, sin, valid):
        return self.finish(x, self.attn.prefill(self.pre_attn(x), cos, sin, valid), valid)

    def decode(self, x, cos, sin, pos, absolute):
        h = self.pre_attn(x)
        y = self.attn.decode(h, cos, sin, pos, absolute)
        return self.finish(x, y, 1)


class GigaChat4(Qwen3):
    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        import ttnn

        if trace:
            raise NotImplementedError("gigachat4: traced decode")
        self.export, self.device, self.max_seq = export, device, max_seq
        self.trace, self._trace = False, None
        layout = export.gigachat4
        self.cfg = c = layout.cfg
        if type(max_seq) is not int or not 0 < max_seq <= c.max_positions:
            raise ValueError(f"max_seq {max_seq} outside 1..{c.max_positions}")
        ids = tuple(range(c.layers) if layers is None else sorted(set(layers)))
        if any(not 0 <= i < c.layers for i in ids):
            raise ValueError("gigachat4: layer selection outside the decoder")
        self.info = info(device)
        banks = self.info.dram_banks
        _, need, largest = dram_budget(layout, ids, head, max_seq, banks)
        view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        if (
            need > view.total_bytes_free_per_bank
            or largest > view.largest_contiguous_bytes_free_per_bank
        ):
            raise ValueError(
                f"gigachat4: requires {need * banks:,} DRAM bytes ({largest:,} contiguous per bank)"
            )
        for spec in layout.selected(ids, head):
            spec.validate(export)
        self.compute = ops.compute_config(matmul=True, device=device)
        self.rope = None
        if c.mla.intersection(ids):
            blocks = math.ceil(max_seq / TILE)
            self.table = ttnn.reshape(
                ttnn.arange(0, blocks, 1, dtype=ttnn.int32, device=device), (1, blocks)
            )
            self.rope = (
                YarnRope(device, c, blocks * TILE)
                if c.rope.get("rope_type", c.rope.get("type")) == "yarn"
                else LatentRope(device, c.rotary, blocks * TILE, c.theta)
            )
            self.rope_shard = height_shard(device, c.rotary)
            self.sdpa = ops.sdpa_config(device)
            if c.interleave:
                pair = ttnn.arange(0, c.rotary // 2, 1, dtype=ttnn.float32, device=device)
                pair = ttnn.to_layout(ttnn.reshape(pair, (1, 1, 1, -1)), ttnn.TILE_LAYOUT)
                even = pair * 2.0
                self.pair_order = ttnn.typecast(
                    ttnn.concat([even, even + 1.0], dim=-1), ttnn.uint32
                )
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
            w = LayerWeights(self)
            self.final_norm = GatedNorm(w, "model.norm")
            self.head = w.matrix(export.head_name.removesuffix(".weight"))

        # Keep GigaChat4 resident decode in DRAM; L1 decode_plan drifts tokens on Blackhole.

    def _prompt_rope(self, rows):
        return self.rope.prefill(0, rows) if self.rope is not None else (None, None)

    def _position_rope(self, pos):
        if self.rope is None:
            return None, None, None
        cur, idx = self.position(pos)
        return cur, *self.rope.decode(idx, self.rope_shard)

    def check_prefill(self, i, x, tokens):
        return self.layers[i].prefill(x, *self._prompt_rope(x.shape[-2]), len(tokens))

    def check_decode(self, i, x, token, p):
        cur, cos, sin = self._position_rope(p)
        return self.layers[i].decode(x, cos, sin, cur, p)

    def prefill_layers(self, x, valid=None):
        cos, sin = self._prompt_rope(x.shape[-2])
        for layer in self.layers.values():
            x = layer.prefill(x, cos, sin, x.shape[-2] if valid is None else valid)
        return x

    @planned_decode
    def decode_layers(self, x, pos):
        cur, cos, sin = self._position_rope(pos)
        for layer in self.layers.values():
            x = layer.decode(x, cos, sin, cur, pos)
        return x

    def logits(self, x):
        import ttnn

        raw = head_logits(self, self.final_norm(x))
        cap = self.cfg.softcap
        if cap is None:
            return raw
        return ttnn.typecast(ttnn.tanh(ttnn.typecast(raw, ttnn.float32) / cap) * cap, ttnn.bfloat16)

    def greedy(self, x, rows):
        import ttnn

        logits = ttnn.to_layout(self.logits(x), ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.to_torch(ttnn.argmax(logits, dim=3)).reshape(-1)[:rows].tolist()

    def sampler(self, settings):
        """Create a request-local selector. Random draws and all filters run on the device."""
        import ttnn

        seed = settings.seed if settings.seed is not None else secrets.randbits(32)
        vocab = self.cfg.vocab
        k = min(settings.top_k or vocab, vocab)
        draw = 0

        def select(x):
            nonlocal draw
            scores = ttnn.typecast(self.logits(x), ttnn.float32)
            ids = None
            if k < vocab or settings.top_p < 1:
                scores, ids = ttnn.sort(scores, descending=True, stable=True)
            if k < vocab:
                cutoff = columns(scores, k - 1, k)
                scores = ttnn.where(ttnn.lt(scores, cutoff), -math.inf, scores)
            scores = (scores - ttnn.max(scores, dim=-1, keepdim=True)) * (
                1 / max(settings.temperature, 1e-38)
            )
            probs = ttnn.softmax(scores, dim=-1)
            if settings.top_p < 1:
                preceding = ttnn.cumsum(probs, 3) - probs
                probs = ttnn.where(ttnn.lt(preceding, settings.top_p), probs, 0.0)
            cdf = ttnn.cumsum(probs, 3)
            u = ttnn.rand(
                (1, 1, 1, 1), self.device, dtype=ttnn.float32, seed=(seed + draw) % (2**32 - 1) + 1
            )
            draw += 1
            above = ttnn.typecast(ttnn.gt(cdf, u * columns(cdf, vocab - 1, vocab)), ttnn.float32)
            rank = ttnn.argmax(ttnn.to_layout(above, ttnn.ROW_MAJOR_LAYOUT), dim=3, keepdim=True)
            if ids is not None:
                rank = ttnn.gather(ids, 3, ttnn.to_layout(rank, ttnn.TILE_LAYOUT))
            return int(ttnn.to_torch(rank).reshape(-1)[0])

        return select

    def prefill(self, tokens, *, sample=None):
        n = len(tokens)
        h = self.prefill_layers(self.embed(self.ids(tokens)), n)
        row = row_range(h, n - 1, n)
        return self.greedy(row, 1)[0] if sample is None else sample(row)

    @planned_decode
    def decode(self, token, pos, *, sample=None):
        h = self.decode_layers(self.embed(self.ids([token]), rows=1), pos)
        return self.greedy(h, 1)[0] if sample is None else sample(h)
