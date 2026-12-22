# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Kimi Delta Attention on stock TT-NN, as Ling-3.0 uses it.

Per head, with q and k at unit L2 norm (eps 1e-6), q also over sqrt(D), a state S [D, D] (key
channels by value channels) and, at step t, a decay g_t = lower_bound * sigmoid(exp(A_log) *
(f_t + dt_bias)) for each key channel and beta_t = sigmoid(b_t):

    S   = exp(g_t)[:, None] * S
    S  += beta_t * k_t[:, None] * (v_t - k_t @ S)
    o_t = q_t @ S

TT-NN's gated-delta ops take one decay per head, so the recurrence is built from batched matmuls.
A decode step runs the three lines above. A prompt runs CHUNK rows at once: with G_t the running
sum of g inside the chunk and S the state before it, the updates d_t (S += k_t[:, None] * d_t)
solve a unit lower-triangular system,

    d_t + beta_t * sum_{i<t} L_ti d_i = beta_t * (v_t - (k_t * exp(G_t)) @ S)
    L_ti = sum_c k_tc k_ic exp(G_tc - G_ic)

The system's inverse is formed by doubling: the inverses of two neighboring diagonal blocks give
the inverse of the block that holds both, so every intermediate is itself an inverse of a part of
the system and stays bounded. A chunk of 16 rows with a decay of at least e^-5 a step keeps
exp(G_t - G_i) within e^80, which float32 holds.

Everything between the normed input and the recurrence's output is float32: the output's RMSNorm
scales each head to unit size, and with it the rounding error of a head whose output is small."""

import math

import torch

from .. import ops

TILE = ops.TILE
CHUNK = 16
SEGMENT = 512  # prompt rows a mixer runs at once


def prefill_segments(rows, valid):
    """The start, stop and valid row count of each segment of a tile-padded prompt."""
    for start in range(0, rows, SEGMENT):
        end = min(start + SEGMENT, rows)
        yield start, end, min(valid, end) - start


class Masks:
    """The constant float32 masks of a tile of rows, and the row masks of a chunk."""

    def __init__(self, device):
        self.device, self._rows = device, {}
        r, c = torch.arange(TILE)[:, None], torch.arange(TILE)[None]
        self.strict = self._put(c < r)
        self.lower = self._put(c <= r)
        self.eye = self._put(c == r)
        # entries that couple the second half of each block of 2 * s rows to its first half
        self.couple = [
            self._put((r // s % 2 == 1) & (c // s == r // s - 1)) for s in (1, 2, 4, CHUNK // 2)
        ]

    def _put(self, mask):
        import ttnn

        return ttnn.as_tensor(
            mask.float()[None, None],
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def rows(self, lo, hi):
        """[1, 1, 32, 1] with ones in rows lo to hi - 1."""
        if (lo, hi) not in self._rows:
            r = torch.arange(TILE)[:, None]
            self._rows[lo, hi] = self._put((lo <= r) & (r < hi))
        return self._rows[lo, hi]


def _matmul(a, b):
    import ttnn

    return ttnn.matmul(
        a,
        b,
        dtype=ttnn.float32,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=a.device()),
    )


def _project(x, w):
    """x @ w with float32 results."""
    import ttnn

    return ttnn.linear(
        x,
        w,
        dtype=ttnn.float32,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=x.device()),
    )


def step(state, q, k, v, g, beta, masks):
    """One recurrence step on row 0 of the float32 tiles q, k, v, g [1, H, 32, D] and beta
    [1, H, 32, 1]: (the output [1, H, 32, D], zero past row 0; the next state [1, H, D, D])."""
    import ttnn

    row = masks.rows(0, 1)
    h, d = g.shape[1], g.shape[3]
    decay = ttnn.exp(ttnn.slice(g, [0, 0, 0, 0], [1, h, 1, d]))
    state = ttnn.multiply(state, ttnn.transpose(decay, 2, 3))
    delta = ttnn.multiply(ttnn.subtract(v, _matmul(k, state)), ttnn.multiply(beta, row))
    state = ttnn.add(state, _matmul(ttnn.transpose(k, 2, 3), delta))
    return ttnn.multiply(_matmul(q, state), row), state


def chunk(state, q, k, v, g, beta, lo, hi, masks):
    """Rows lo to hi - 1 (at most CHUNK, lo a multiple of CHUNK) of the float32 tiles q, k, v, g
    [1, H, 32, D] and beta [1, H, 32, 1]: (the outputs [1, H, 32, D], zero in the other rows; the
    state after them)."""
    import ttnn

    assert lo % CHUNK == 0 and 0 < hi - lo <= CHUNK and hi <= TILE, (lo, hi)
    h, d = g.shape[1], g.shape[3]
    row = masks.rows(lo, hi)
    q, beta = ttnn.multiply(q, row), ttnn.multiply(beta, row)
    total = ttnn.cumsum(ttnn.multiply(g, row), 2, dtype=ttnn.float32)
    last = ttnn.slice(total, [0, 0, TILE - 1, 0], [1, h, TILE, d])
    # around half of the chunk's decay, neither factor of exp(G_t - G_i) leaves e^-40 to e^40
    centered = ttnn.subtract(total, ttnn.multiply(last, 0.5))
    fall, rise = ttnn.exp(centered), ttnn.exp(ttnn.neg(centered))
    source = ttnn.transpose(ttnn.multiply(k, rise), 2, 3)  # [1, H, D, 32]
    couple = _matmul(ttnn.multiply(k, fall), source)
    couple = ttnn.multiply(ttnn.multiply(couple, masks.strict), beta)
    read = ttnn.multiply(_matmul(ttnn.multiply(q, fall), source), masks.lower)
    since = ttnn.exp(total)  # each row's decay from the chunk's start
    rest = ttnn.subtract(v, _matmul(ttnn.multiply(k, since), state))
    rest = ttnn.multiply(rest, beta)
    if hi - lo == 1:
        delta = rest
    else:
        inverse = ttnn.subtract(masks.eye, ttnn.multiply(couple, masks.couple[0]))
        size = 2
        for part in masks.couple[1:]:
            if size >= hi - lo:
                break
            cross = _matmul(_matmul(inverse, ttnn.multiply(couple, part)), inverse)
            inverse = ttnn.subtract(inverse, cross)
            size *= 2
        delta = _matmul(inverse, rest)
    out = ttnn.add(_matmul(ttnn.multiply(q, since), state), _matmul(read, delta))
    until = ttnn.exp(ttnn.subtract(last, total))  # each row's decay to the chunk's end
    update = _matmul(ttnn.transpose(ttnn.multiply(k, until), 2, 3), delta)
    state = ttnn.multiply(state, ttnn.transpose(ttnn.exp(last), 2, 3))
    return out, ttnn.add(state, update)


def unit(x):
    """x / sqrt(sum(x^2) + 1e-6) over the last dimension, float32."""
    import ttnn

    total = ttnn.sum(
        ttnn.square(x),
        dim=-1,
        keepdim=True,
        compute_kernel_config=ops.compute_config("hifi4"),
        fast_and_approximate_mode=False,
    )
    return ttnn.multiply(x, ttnn.rsqrt(ttnn.add(total, 1e-6), fast_and_approximate_mode=False))


def _join(parts):
    """Concatenate tiles of rows, a few at a time."""
    import ttnn

    while len(parts) > 1:
        parts = [
            ttnn.concat(parts[i : i + 16], dim=2) if len(parts[i : i + 16]) > 1 else parts[i]
            for i in range(0, len(parts), 16)
        ]
    return parts[0]


class KDA:
    """One layer's KDA: [q | k | v] and [f | g | b] as one matrix each, the 4-tap causal depthwise
    convolution with SiLU on q, k and v, the recurrence, RMSNorm times sigmoid(g), o_proj."""

    module = "attention"  # the mixer's name in the checkpoint
    unit = staticmethod(unit)

    def __init__(self, model, i):
        import ttnn

        ex, dev, c = model.export, model.device, model.cfg
        self.cfg, self.device, self.masks = c, dev, model.masks
        p = f"{ex.prefix}layers.{i}.{self.module}."
        self.wqkv = self._fused(ex, i, "qkv")
        self._load_sides(ex, i)
        self.wo = self._fused(ex, i, "o")
        self.norm = ops.norm_weight(dev, ex.get(p + "o_norm.weight"))
        self.width = c.heads * c.head_dim

        def put(t, dtype):
            return ttnn.as_tensor(
                t.contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        taps = torch.cat([ex.get(f"{p}{n}_conv1d.weight") for n in "qkv"])
        taps = taps.reshape(1, 1, 3 * self.width, c.conv).float()
        # tap j weighs the input c.conv - 1 - j rows back
        self.taps = [put(taps[..., j : j + 1].mT, ttnn.float32) for j in range(c.conv)]
        scale = ex.get(p + "A_log").float().exp().reshape(1, c.heads, 1, 1)
        self.scale = put(scale.expand(1, c.heads, 1, c.head_dim), ttnn.float32)
        bias = ex.get(p + "dt_bias").float()
        self.bias = put(bias.reshape(1, c.heads, 1, c.head_dim), ttnn.float32)
        self.state, self.history = self._zero_state(), None

    def _fused(self, ex, i, names):
        """The [out, in] matrices `{name}_proj` as one, at the first one's format."""
        p = f"{self.module}."
        w = [ex.get(f"{ex.prefix}layers.{i}.{p}{n}_proj.weight") for n in names]
        return ops.matrix(self.device, torch.cat(w), ex.formats[(i, f"{p}{names[0]}_proj")])

    def _load_sides(self, ex, i):
        # b_proj comes last: its 16 (or 32, ...) outputs pad to whole tiles
        self.wfgb = self._fused(ex, i, "fgb")

    def _sides(self, h):
        """The decay, output gate and update gate inputs [f | g | b] of the normed rows h."""
        return _project(h, self.wfgb)

    def _update(self, b, v, gate):
        """(v, beta) for the recurrence from the update gate's inputs."""
        import ttnn

        return v, ttnn.sigmoid(gate(b, 0))

    def _gate_columns(self, fgb, n):
        """b as [1, H, n, 1]."""
        import ttnn

        c, w = self.cfg, self.width
        b = ttnn.slice(fgb, [0, 0, 0, 2 * w], [1, 1, n, 2 * w + c.heads])
        return ttnn.permute(b, (0, 3, 2, 1))

    def _zero_state(self):
        import ttnn

        c = self.cfg
        return ttnn.zeros(
            (1, c.heads, c.head_dim, c.head_dim),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _convolve(self, rows):
        """SiLU of the taps' weighted sum over rows, one tensor per tap."""
        import ttnn

        out = None
        for x, tap in zip(rows, self.taps, strict=True):
            term = ttnn.multiply(x, tap)
            out = term if out is None else ttnn.add(out, term)
        return ttnn.silu(out)

    def _heads(self, qkv, fgb):
        """([1, 3H, T, D] of q, k and v, f and g [1, H, T, D], b [1, H, T, 1]) of T whole-tile
        rows."""
        import ttnn

        c, n, w = self.cfg, qkv.shape[-2], self.width
        both = ttnn.concat([qkv, ttnn.slice(fgb, [0, 0, 0, 0], [1, 1, n, 2 * w])], dim=3)
        qkv, f, g = ops.split_qkv(both, 3 * c.heads, c.heads)
        return qkv, f, g, self._gate_columns(fgb, n)

    def _inputs(self, qkv, f, b, start):
        """The recurrence's float32 q, k, v, g and beta for the tile of rows at start."""
        import ttnn

        h, d = self.cfg.heads, self.cfg.head_dim

        def part(t, first, width):
            return ttnn.slice(t, [0, first, start, 0], [1, first + h, start + TILE, width])

        q, k, v = (part(qkv, j * h, d) for j in range(3))
        g = ttnn.sigmoid(ttnn.multiply(ttnn.add(part(f, 0, d), self.bias), self.scale))
        v, beta = self._update(b, v, lambda t, first: part(t, first, 1))
        return (
            ttnn.multiply(self.unit(q), 1 / math.sqrt(d)),
            self.unit(k),
            v,
            ttnn.multiply(g, float(self.cfg.lower_bound)),
            beta,
        )

    def _output(self, o, g):
        """The gated norm of float32 outputs o [1, H, T, D] and o_proj: [1, 1, T, dim]."""
        import ttnn

        y = ops.rms_norm(ttnn.typecast(o, ttnn.bfloat16), self.norm, self.cfg.eps)
        y = ttnn.multiply(ttnn.typecast(ttnn.sigmoid(g), ttnn.bfloat16), y)
        return ops.linear(ops.join_heads(y), self.wo)

    def prefill(self, h, valid):
        """The mixer over the normed rows h [1, 1, T, dim] (T whole tiles) from an empty state,
        of which the first `valid` count; leaves the state and history after them. SEGMENT rows
        run at a time, which bounds the float32 scratch of a long prompt."""
        import ttnn

        n, past = h.shape[-2], self.cfg.conv - 1
        assert n % TILE == 0 and n - TILE < valid <= n, (n, valid)
        self.state = self._zero_state()
        before = ttnn.zeros(
            (1, 1, past, 3 * self.width),
            dtype=ttnn.float32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
        )
        outs = []
        for start, end, count in prefill_segments(n, valid):
            part = h if end - start == n else h[:, :, start:end, :]
            y, before = self._segment(ops.rows(part, end - start), count, before)
            outs.append(y)
        return ops.rows(_join(outs), n)

    def _segment(self, h, valid, before):
        """prefill's step over up to SEGMENT rows, on the state and the row-major inputs `before`
        them: (the output, the inputs before the next segment)."""
        import ttnn

        n, w, past = h.shape[-2], 3 * self.width, self.cfg.conv - 1
        rows = ttnn.to_layout(ops.rows(_project(h, self.wqkv), n), ttnn.ROW_MAJOR_LAYOUT)
        rows = ttnn.concat([before, rows], dim=2)

        def taken(start, count):
            return ttnn.slice(rows, [0, 0, start, 0], [1, 1, start + count, w])

        qkv = self._convolve(ttnn.to_layout(taken(j, n), ttnn.TILE_LAYOUT) for j in range(past + 1))
        self.history = [ttnn.to_layout(taken(valid + j, 1), ttnn.TILE_LAYOUT) for j in range(past)]
        qkv, f, g, b = self._heads(qkv, ops.rows(self._sides(h), n))
        outs = []
        for start in range(0, n, TILE):
            parts = self._inputs(qkv, f, b, start)
            out = None
            for lo in range(0, min(TILE, valid - start), CHUNK):
                hi = min(lo + CHUNK, valid - start)
                o, self.state = chunk(self.state, *parts, lo, hi, self.masks)
                out = o if out is None else ttnn.add(out, o)
            outs.append(out)
        return ops.rows(self._output(_join(outs), g), n), taken(n, past)

    def decode(self, h):
        """The mixer on the next normed row h [1, 1, 1, dim]."""
        import ttnn

        if self.history is None:
            raise ValueError("KDA decodes from a prefilled state")

        def whole(t):
            """The row's tile as 32 rows, zero past the first."""
            t = ttnn.fill_implicit_tile_padding(ops.rows(t, 1), 0.0)
            return ttnn.reshape(t, (1, 1, TILE, t.shape[-1]), (1, 1, TILE, t.padded_shape[-1]))

        row = ops.rows(_project(h, self.wqkv), 1)
        qkv = self._convolve([*self.history, row])
        self.history = [*self.history[1:], row]
        qkv, f, g, b = self._heads(whole(qkv), whole(self._sides(h)))
        o, self.state = step(self.state, *self._inputs(qkv, f, b, 0), self.masks)
        return ops.rows(self._output(o, g), 1)
