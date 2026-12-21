# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Spark-X2.6 text decoder. Each attention type has its own rotary width and base."""

import math

import torch

from .. import kernels, ops
from ..bfp import on_grid
from ..export import FORMATS, ExportError
from ..kv import PagedKV
from ..rope import HfRope, inv_freq
from .glm4v_text import adjacent_pair_rotation
from .llama_memory import LlamaMemory
from .qwen2 import _tensor
from .qwen3 import TILE, Config, Qwen3, Qwen3Layer
from .qwen35 import head_perm, permute_heads, tables

SLIDING, FULL = "sliding_attention", "full_attention"
QKV, GATE, OUT = "self_attn.q_k_v_proj", "self_attn.g_proj", "self_attn.out_proj"
MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
DEVICE_ROWS = "device order (spark.qkv_weight, llama=True)"


class SparkConfig(Config):
    def __init__(self, tc):
        super().__init__(tc)
        self.qk_norm = False
        self.pad_id = tc.get("pad_token_id") or 0
        self.types = tuple(tc["layer_types"])
        self.window = tc["sliding_window"]
        if len(self.types) != self.layers or set(self.types) - {SLIDING, FULL}:
            raise ExportError("Spark layer_types must name one attention type per layer")
        if (
            not 0 < self.kv_heads <= self.heads <= TILE
            or self.heads % self.kv_heads
            or not 0 < self.head_dim <= 256
            or self.head_dim % (2 * TILE)
            or any(n <= 0 or n % TILE for n in (self.dim, self.intermediate))
            or type(self.window) is not int
            or self.window < 1
        ):
            raise ExportError("invalid Spark GQA geometry, tile widths or sliding window")
        if (
            tc.get("attention_bias")
            or tc.get("mlp_bias")
            or tc.get("hidden_act") != "gelu"
            or tc.get("headwise_attn_output_gate") is not True
            or tc.get("gate_attn_act_mode") != "sigmoid"
        ):
            raise NotImplementedError("Spark needs bias-free GELU and headwise sigmoid gating")
        self.rope = {}
        for kind in dict.fromkeys(self.types):
            rp = tc["rope_parameters"][kind]
            theta = rp["rope_theta"]
            width = self.head_dim * rp.get("partial_rotary_factor", 1.0)
            if (
                not 0 < theta < math.inf
                or not 0 < width <= self.head_dim
                or width % (2 * TILE)
                or rp.get("rope_type", "default") != "default"
            ):
                raise ExportError(f"invalid Spark RoPE parameters for {kind}")
            self.rope[kind] = (theta, int(width))
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        self.shapes = {
            QKV: (q + 2 * kv, self.dim),
            GATE: (self.heads, self.dim),
            OUT: (self.dim, q),
            MLP[0]: (self.intermediate, self.dim),
            MLP[1]: (self.intermediate, self.dim),
            MLP[2]: (self.dim, self.intermediate),
        }


def _format(ex, i, proj):
    fmt = ex.formats.get((i, proj), "bf16" if proj == GATE else None)
    if fmt not in FORMATS:
        raise ExportError(f"Spark layer {i} missing format for {proj}")
    return fmt


def _qkv(ex, i, c):
    """Put Q and K in a common rotary layout that preserves every stored BFP block."""
    fmt = _format(ex, i, QKV)
    w = _tensor(ex, ex.name(i, QKV), c.shapes[QKV])
    d = c.head_dim
    _, r = c.rope[c.types[i]]
    split = (c.heads + c.kv_heads) * d
    layers = ex.manifest.get("layers", {})
    record = layers.get(str(i), {}) if isinstance(layers, dict) else {}
    entry = record.get(QKV, record.get(QKV + ".weight"))
    layout = entry.get("block_rows") if isinstance(entry, dict) else None
    if layout not in (None, DEVICE_ROWS):
        raise ExportError(f"Spark layer {i} unknown QKV block_rows {layout!r}")

    # The checkpoint always stores the original split-half channels. A device-order
    # export can group adjacent rotary pairs (and optionally adjacent unrotated tail
    # pairs, which stay invariant under identity rotation) in one BFP block. Check
    # the *entire* candidate grid before packing. The V columns have no permutation.
    orders = []
    if layout:
        adj_rot = [j for a in range(r // 2) for j in (a, a + r // 2)]
        orders.append((True, adj_rot + list(range(r, d))))
        if r < d:
            adj_tail = [j for a in range(r, r + (d - r) // 2) for j in (a, a + (d - r) // 2)]
            orders.append((True, adj_rot + adj_tail))
    orders.append((False, head_perm(d, r)))
    for adjacent, order in orders:
        qk = permute_heads(w[:split], d, order)
        candidate = torch.cat((qk, w[split:]))
        if all(on_grid(part, fmt) for part in candidate.split(256, dim=1)):
            return candidate, adjacent
    raise ExportError(f"Spark layer {i} QKV cannot pack exactly as {fmt}")


def qkv_weight(ex, i):
    """Use the same row order for the runner's matrix check and device load."""
    return _qkv(ex, i, SparkConfig(ex.text_config))[0]


class SparkRope(HfRope):
    def __init__(self, device, c, max_seq, kind, adjacent):
        import ttnn

        theta, r = c.rope[kind]
        d = c.head_dim
        self.transform = None
        if not adjacent:
            self._load_tables(device, *tables(d, r, theta, max_seq))
            return
        f = torch.zeros(d)
        f[:r] = inv_freq(d, theta, r).repeat_interleave(2)
        angles = torch.outer(torch.arange(max_seq).float(), f)
        self._load_tables(device, angles.cos(), angles.sin())
        self.transform = ttnn.from_torch(
            adjacent_pair_rotation(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        shard = ttnn.create_sharded_memory_config(
            shape=(TILE, TILE),
            core_grid=ops.user_grid(device, 1),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.decode_transform = ttnn.interleaved_to_sharded(self.transform, shard)

    def rotate(self, x, cos, sin, decode):
        import ttnn

        if self.transform is None:
            return ttnn.experimental.rotary_embedding_hf(x, cos, sin, is_decode_mode=decode)
        # Above 128 channels the Llama rotary op needs BF16 destination registers (its default).
        transform = self.decode_transform if decode else self.transform
        return ttnn.experimental.rotary_embedding_llama(
            x, cos, sin, transform, is_decode_mode=decode
        )


class SparkLayer(Qwen3Layer):
    def __init__(self, model, i):
        self.model, self.i = model, i
        ex, dev, c = model.export, model.device, model.cfg
        kind = c.types[i]
        self.window = c.window if kind == SLIDING else None
        self.qkv_fmt = _format(ex, i, QKV)
        w, adjacent = _qkv(ex, i, c)
        self.wqkv = ops.matrix(dev, w, self.qkv_fmt)
        del w
        self.layout = kind, adjacent
        if self.layout not in model.rope:
            model.rope[self.layout] = SparkRope(dev, c, model.max_seq, *self.layout)

        def matrix(proj):
            w = _tensor(ex, ex.name(i, proj), c.shapes[proj])
            # The per-head gate has fewer output channels than one tile.
            return ops.matrix(dev, w, _format(ex, i, proj), kernel=proj != GATE)

        self.gate, self.wo = matrix(GATE), matrix(OUT)
        self.w_gate, self.w_up, self.w_down = map(matrix, MLP)
        self.attn_norm, self.mlp_norm = (
            ops.norm_weight(dev, _tensor(ex, ex.name(i, name), (c.dim,)))
            for name in ("input_layernorm", "post_attention_layernorm")
        )
        self.kv = PagedKV(dev, c.kv_heads, c.head_dim, model.max_seq)
        self.kv.table()

    def _forward(self, x, cos, sin, pos=None, mcs=None):
        import ttnn

        c = self.model.cfg
        n = x.shape[-2]
        decode = pos is not None
        mc = ttnn.L1_MEMORY_CONFIG if decode and n == 1 and kernels.enabled() else None
        placement = {"memory_config": mc} if mc is not None else {}
        h = ops.rows(ops.rms_norm(x, self.attn_norm, c.eps, mc=mc), n)
        qkv = ops.rows(self._project_qkv(h, decode), n)
        logits = ops.linear(h, self.gate)
        if logits.shape[-2] != n or logits.shape[-1] != c.heads:
            logits = ttnn.slice(logits, [0, 0, 0, 0], [1, 1, n, c.heads])
        ttnn.deallocate(h)
        q, k, v = ops.split_qkv(qkv, c.heads, c.kv_heads, mcs["heads"] if decode else None)
        ttnn.deallocate(qkv)
        rope = self.model.rope[self.layout]
        qr = rope.rotate(q, cos[self.layout], sin[self.layout], decode)
        kr = rope.rotate(k, cos[self.layout], sin[self.layout], decode)
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        if decode:
            self.kv.update(kr, v, pos)
            a = self.kv.attend(qr, pos, c.attention_scale, ops.compute_config(), window=self.window)
        else:
            a = self._prefill_attention(qr, kr, v)
        for t in (qr, kr, v):
            ttnn.deallocate(t)

        # [1,1,T,H] -> [1,H,T,1] for prefill, [1,1,H,1] for decode.
        gate = ttnn.typecast(ttnn.sigmoid(ttnn.typecast(logits, ttnn.float32)), ttnn.bfloat16)
        ttnn.deallocate(logits)
        gated = ttnn.multiply(a, ttnn.transpose(gate, 2 if decode else 1, 3))
        ttnn.deallocate(a)
        ttnn.deallocate(gate)
        if decode:
            sharded = ttnn.to_memory_config(gated, mcs["sdpa_out"])
            joined = ops.join_heads(sharded, c.heads)
            ttnn.deallocate(sharded)
            joined = ops.rows(ttnn.to_memory_config(joined, mc or ttnn.DRAM_MEMORY_CONFIG), n)
        else:
            joined = ops.join_heads(gated)
        ttnn.deallocate(gated)
        y = ops.rows(ops.linear(joined, self.wo, mc=mc), n)
        ttnn.deallocate(joined)
        residual = ttnn.add(x, y, **placement)
        ttnn.deallocate(x)
        ttnn.deallocate(y)
        h = ops.rms_norm(residual, self.mlp_norm, c.eps, mc=mc)
        activated = ttnn.gelu(ops.linear(h, self.w_gate), variant=ttnn.GeluVariant.Accurate)
        up = ops.linear(h, self.w_up)
        ttnn.deallocate(h)
        product = ttnn.multiply(activated, up)
        ttnn.deallocate(activated)
        ttnn.deallocate(up)
        branch = ops.rows(ops.linear(product, self.w_down, mc=mc), n)
        ttnn.deallocate(product)
        out = ttnn.add(residual, branch, **placement)
        ttnn.deallocate(residual)
        ttnn.deallocate(branch)
        return out

    def prefill(self, x, cos, sin):
        return self._forward(x, cos, sin)

    def decode(self, x, cos, sin, pos, mcs):
        if mcs["users"] != 1:
            raise NotImplementedError("Spark supports one decode position at a time")
        return self._forward(x, cos, sin, pos, mcs)


class SparkMemory(LlamaMemory):
    """The selected matrices plus full-position KV pages, also for the windowed layers."""

    def weight_buffers(self, export, ids):
        c = self.cfg
        for i in ids:
            for proj, (out, inp) in c.shapes.items():
                yield self._tile(inp, out, _format(export, i, proj))
            yield from (self._pages(c.dim // TILE, TILE * 2),) * 2
        if self.head:
            yield self._pages(c.vocab, 2 * c.dim)
            yield self._tile(c.dim, c.vocab, export.head_format)
            yield self._pages(c.dim // TILE, TILE * 2)

    def _rope_buffers(self, seq):
        # Each kind can have two layouts when a checkpoint mixes native and device-order rows.
        return (*super()._rope_buffers(seq), self._tile(TILE, TILE)) * (2 * len(self.cfg.rope))


class Spark2_5(Qwen3):
    _layer_type = SparkLayer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        c = SparkConfig(export.text_config)
        c.check_max_seq(max_seq)
        if export.manifest.get("online_block") or export.manifest.get("online_signs"):
            raise ExportError("Spark online rotations are unsupported")
        ids = range(c.layers) if layers is None else tuple(dict.fromkeys(layers))
        import ttnn

        self._memory = SparkMemory(
            c, max_seq, len(ids), head, device.dram_grid_size().x, ttnn.device.get_dram_alignment()
        )
        self._memory.check_load(device, export, ids)
        self._load(export, device, max_seq, ids, head, trace, c)

    def _load_rope(self, inv):
        # Each loaded layer registers its type and row layout once before the first token.
        return {}

    def _positions(self, gather):
        cos, sin = {}, {}
        for key, rope in self.rope.items():
            cos[key], sin[key] = gather(rope)
        return cos, sin

    def _prefill_position(self, n):
        return self._positions(lambda rope: rope.prefill(0, n))

    def _decode_position(self, idx, shard_mc):
        return self._positions(lambda rope: rope.decode(idx, shard_mc))

    def decode(self, token, pos):
        if pos < 0 or pos >= self.max_seq:
            raise ValueError(f"Spark decode position {pos} outside max_seq {self.max_seq}")
        return super().decode(token, pos)
