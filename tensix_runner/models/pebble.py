# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Pebble's Mamba2 and full-attention blocks on stock TT-NN."""

import torch
from torch.nn.functional import pad

from .. import kernels, ops
from ..device import chips
from ..kv import PagedKV
from ..rope import tables
from .kda import _project
from .nemotron_h import Mamba, _join, _rows, _tile
from .pebble_export import MAMBA_EPS, TILE, aligned


def _fp32(device, value):
    import ttnn

    return _tile(device, value, ttnn.float32)


def _norm(x, weight, eps):
    import ttnn

    mean_square = ttnn.mean(ttnn.square(x), dim=-1, keepdim=True)
    unit = ttnn.multiply(x, ttnn.rsqrt(ttnn.add(mean_square, eps)))
    return ttnn.multiply(unit, weight)


class MambaMixer(Mamba):
    """Reuse the stock Nemotron-H scan with Pebble's float32 weights and gate epsilon."""

    def __init__(self, model, i):
        import ttnn

        self.cfg, self.device = c, dev = model.cfg, model.device
        prefix = f"blocks.{i}.mixer."

        def get(suffix):
            return model.export.get(prefix + suffix)

        # [z | x | B | C | dt]. The z, x, B and C spans end on a tile boundary.
        # Only dt needs a zero tail (8 -> 32 or 19 -> 32). It is sliced to its true width.
        w = get("in_proj.weight")
        self.in_proj = ops.matrix(dev, pad(w, (0, 0, 0, -c.in_width % TILE)), "fp32", kernel=False)
        self.out = model.matrix(i, "mixer.out_proj")
        self.taps = [_fp32(dev, tap.reshape(1, 1, 1, -1)) for tap in get("conv1d.weight")[:, 0].T]
        self.bias = _fp32(dev, get("conv1d.bias").reshape(1, 1, 1, -1))
        self.norm = _fp32(dev, get("norm.weight").reshape(1, 1, 1, -1))
        self.a_log = _fp32(dev, get("A_log").reshape(1, 1, -1))
        self.a = ttnn.neg(ttnn.exp(self.a_log))
        self.dt_bias = _fp32(dev, get("dt_bias").reshape(1, 1, -1))
        self.d = _fp32(dev, get("D").reshape(1, -1, 1, 1))

    def reset(self):
        import ttnn

        c = self.cfg
        kw = {
            "device": self.device,
            "dtype": ttnn.float32,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        }
        self.history = ttnn.zeros((1, 1, c.taps - 1, c.conv), layout=ttnn.TILE_LAYOUT, **kw)
        self.state = ttnn.zeros(
            (1, c.ssm_heads, c.state, c.channels), layout=ttnn.TILE_LAYOUT, **kw
        )

    def _conv(self, xd):
        """The window is made of raw x/B/C rows. Its final three rows carry into the next call."""
        import ttnn

        c, n = self.cfg, xd.shape[-2]
        window = ttnn.concat([self.history, xd[..., : c.conv]], dim=-2)
        self.history = _rows(window, n, c.taps - 1)
        out = self.bias
        for j, tap in enumerate(self.taps):
            out = ttnn.add(out, ttnn.multiply(_rows(window, j, n), tap))
        return ttnn.silu(out)

    def __call__(self, x):
        import ttnn

        c = self.cfg
        projected = ops.rows(_project(x, self.in_proj), x.shape[-2])
        z = projected[..., : c.inner]
        xd = projected[..., c.inner : c.in_width]
        limit = TILE - c.taps + 1
        pieces = [
            self._scan(_rows(xd, start, min(limit, x.shape[-2] - start)))
            for start in range(0, x.shape[-2], limit)
        ]
        y = ttnn.unsqueeze_to_4D(_join(pieces))
        gated = ttnn.multiply(y, ttnn.silu(z))
        return ops.rows(_project(_norm(gated, self.norm, MAMBA_EPS), self.out), x.shape[-2])


class MambaBlock:
    def __init__(self, model, i):
        self.eps = model.cfg.eps
        self.norm = model.norm_weight(f"blocks.{i}.ln.weight")
        self.mixer = MambaMixer(model, i)

    def prefill(self, x):
        self.mixer.reset()
        return self.decode(x)

    def decode(self, x, pos=None):
        import ttnn

        return ttnn.add(x, self.mixer(_norm(x, self.norm, self.eps)))


class Rotary:
    def __init__(self, device, cfg, rows):
        import ttnn

        d, h = cfg.head_dim, cfg.head_dim // 2
        cos, sin = tables(d, rows, cfg.theta)
        sin[:, :h].neg_()
        self.cos, self.sin = (
            _fp32(device, pad(values, (0, cfg.tile_head - d))[None, None]) for values in (cos, sin)
        )
        swap = torch.cat((torch.arange(h, d), torch.arange(h), torch.arange(d, cfg.tile_head)))
        self.swap = _tile(device, swap.int().reshape(1, 1, 1, -1), ttnn.uint32)

    def __call__(self, q, k, start):
        import ttnn

        n = q.shape[-2]
        cos, sin = _rows(self.cos, start, n), _rows(self.sin, start, n)
        indices = ttnn.expand(self.swap, list(q.shape))

        def rotate(x):
            other = ttnn.gather(x, 3, indices)
            return ttnn.typecast(
                ttnn.add(ttnn.multiply(x, cos), ttnn.multiply(other, sin)), ttnn.bfloat16
            )

        return rotate(q), rotate(k)


class AttentionBlock:
    def __init__(self, model, i):
        import ttnn

        self.cfg, self.rope = model.cfg, model.rope
        c = self.cfg
        self.wqkv, self.wo, self.fc1, self.fc2 = (
            model.matrix(i, proj) for proj in ("wqkv", "wo", "fc1", "fc2")
        )
        self.ln1, self.ln2 = (model.norm_weight(f"blocks.{i}.ln{j}.weight") for j in (1, 2))
        self.kv = PagedKV(model.device, c.heads, c.tile_head, model.cache_rows, k_chunk=TILE)
        self.shard = ttnn.create_sharded_memory_config(
            shape=(TILE, c.tile_head),
            core_grid=ops.user_grid(model.device, 1),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.scale = c.head_dim**-0.5
        self.compute = ops.compute_config()
        self.sdpa = ops.sdpa_config(model.device)

    def _heads(self, value):
        import ttnn

        c, rows = self.cfg, value.shape[-2]
        sticks = ttnn.to_layout(value, ttnn.ROW_MAJOR_LAYOUT)
        heads = ttnn.transpose(ttnn.reshape(sticks, (1, rows, c.heads, c.head_dim)), 1, 2)
        if c.head_dim != c.tile_head:
            heads = ttnn.pad(heads, [(0, 0)] * 3 + [(0, c.tile_head - c.head_dim)], 0)
        return ttnn.to_layout(heads, ttnn.TILE_LAYOUT)

    def _qkv(self, x, rows, start):
        import ttnn

        d = self.cfg.dim
        qkv = ops.rows(_project(_norm(x, self.ln1, self.cfg.eps), self.wqkv), rows)
        # Split Q, K and V at dim and 2*dim, both tile aligned. Pad each activation head
        # after this split, keeping the stored matrix intact.
        q, k, v = (self._heads(qkv[..., offset : offset + d]) for offset in range(0, 3 * d, d))
        q, k = self.rope(q, k, start)
        return q, k, ttnn.typecast(v, ttnn.bfloat16)

    def _finish(self, x, y):
        import ttnn

        c, n = self.cfg, x.shape[-2]
        y = ttnn.to_layout(y[..., :n, : c.head_dim], ttnn.ROW_MAJOR_LAYOUT)
        y = ttnn.reshape(ttnn.transpose(y, 1, 2), (1, 1, n, c.dim))
        y = ttnn.to_layout(y, ttnn.TILE_LAYOUT)
        x = ttnn.add(x, ops.rows(_project(y, self.wo), n))
        hidden = _project(_norm(x, self.ln2, c.eps), self.fc1)
        mlp = _project(ttnn.gelu(hidden, variant=ttnn.GeluVariant.Accurate), self.fc2)
        return ttnn.add(x, ops.rows(mlp, n))

    def prefill(self, x):
        import ttnn

        q, k, v = self._qkv(x, aligned(x.shape[-2]), 0)
        # Padded future positions cannot affect real prompt queries. Decode overwrites each
        # position before attending through it, including after a shorter second prompt.
        self.kv.fill(k, v)
        y = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=self.scale,
            compute_kernel_config=self.compute,
            program_config=self.sdpa,
        )
        return self._finish(x, y)

    def decode(self, x, pos):
        import ttnn

        q, k, v = self._qkv(x, 1, pos)
        q, k, v = (ttnn.to_memory_config(ttnn.transpose(t, 1, 2), self.shard) for t in (q, k, v))
        cur = ttnn.from_torch(
            torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32, device=q.device()
        )
        self.kv.update(k, v, cur)
        y = self.kv.attend(q, cur, self.scale, self.compute)
        return self._finish(x, ttnn.transpose(y[:, :, : self.cfg.heads, :], 1, 2))


class Pebble:
    trace = False

    def __init__(
        self, export, device, max_seq=None, layers=None, head=True, trace=False, **options
    ):
        self.export, self.device = export, device
        self.cfg = c = export.pebble
        if trace:
            raise NotImplementedError("Pebble --trace")
        if options:
            flags = ", ".join("--" + key.replace("_", "-") for key in sorted(options))
            raise NotImplementedError(f"Pebble {flags}")
        if kernels.enabled() or chips(device) != 1:
            raise NotImplementedError("Pebble --kernels or --chips greater than 1")
        if max_seq is not None and (type(max_seq) is not int or max_seq < 1):
            raise ValueError("Pebble max_seq must be a positive integer")
        self.max_seq = min(max_seq or c.max_positions, c.max_positions)
        self.cache_rows = aligned(self.max_seq)
        ids = range(c.layers) if layers is None else sorted(set(layers))
        if any(i < 0 or i >= c.layers for i in ids):
            raise ValueError("Pebble layers must be in num_hidden_layers")
        self.rope = (
            Rotary(device, c, self.cache_rows) if any(c.schedule[i] == "a" for i in ids) else None
        )
        self.layers = {
            i: (AttentionBlock if c.schedule[i] == "a" else MambaBlock)(self, i) for i in ids
        }
        self.length = 0
        if head:
            self.embedding = ops.matrix(device, export.get(export.embed_name), "fp32", kernel=False)
            self.head = (
                self.embedding
                if c.tied
                else ops.matrix(device, export.get(export.head_name), "fp32", kernel=False)
            )
            self.final_norm = self.norm_weight("lnf.weight")

    def matrix(self, i, proj):
        ex = self.export
        return ops.matrix(self.device, ex.get(ex.name(i, proj)), ex.formats[i, proj], kernel=False)

    def norm_weight(self, name):
        return _fp32(self.device, self.export.get(name).reshape(1, 1, 1, -1))

    def check_context(self, length):
        self.cfg.check_context(length)
        if not 0 < length <= self.max_seq:
            raise ValueError(f"Pebble context length {length} outside 1..{self.max_seq}")

    def embed(self, tokens):
        import ttnn

        if any(type(token) is not int or not 0 <= token < self.cfg.vocab for token in tokens):
            raise ValueError("Pebble token IDs must be in vocab_size")
        # TT-NN's embedding op takes BF16 weights. Gather the float32 table along its vocab axis.
        ids = torch.tensor(tokens, dtype=torch.int32).reshape(1, 1, 1, -1)
        index = _tile(self.device, ids, ttnn.uint32)
        index = ttnn.expand(index, [1, 1, self.cfg.dim, len(tokens)])
        table = ttnn.unsqueeze_to_4D(self.embedding)
        return ttnn.transpose(ttnn.gather(table, 3, index), -1, -2)

    def logits(self, rows):
        h = _norm(rows, self.final_norm, self.cfg.eps)
        return ops.rows(_project(h, self.head), rows.shape[-2])

    def _pick(self, row):
        import ttnn

        logits = ttnn.to_layout(self.logits(row), ttnn.ROW_MAJOR_LAYOUT)
        return int(ttnn.to_torch(ttnn.argmax(logits, dim=-1)).item())

    def _prefill(self, tokens):
        x = self.embed(tokens)
        for layer in self.layers.values():
            x = layer.prefill(x)
        return x

    def _decode(self, token, pos):
        x = self.embed([token])
        for layer in self.layers.values():
            x = layer.decode(x, pos)
        return x

    def prefill(self, tokens, *, sampling=None):
        if sampling is not None:
            raise NotImplementedError("Pebble sampling")
        self.check_context(len(tokens))
        self.length = 0
        x = self._prefill(tokens)
        pick = self._pick(_rows(x, len(tokens) - 1, 1))
        self.length = len(tokens)
        return pick

    def decode(self, token, pos, *, sampling=None):
        if sampling is not None:
            raise NotImplementedError("Pebble sampling")
        self.check_context(pos + 1)
        if pos != self.length or pos < 1:
            raise ValueError(f"Pebble decode position {pos} with sequence length {self.length}")
        self.length = 0
        pick = self._pick(self._decode(token, pos))
        self.length = pos + 1
        return pick

    def prefill_hidden(self, tokens):
        raise NotImplementedError("Pebble MTP drafting")

    def verify(self, tokens, pos):
        raise NotImplementedError("Pebble speculative verification")

    def kv_source(self, i):
        return i

    def check_prefill(self, i, x, tokens):
        import ttnn

        self.check_context(len(tokens))
        return self.layers[i].prefill(ttnn.typecast(ops.rows(x, len(tokens)), ttnn.float32))

    def check_decode(self, i, x, token, pos):
        import ttnn

        self.check_context(pos + 1)
        return self.layers[i].decode(ttnn.typecast(x, ttnn.float32), pos)
