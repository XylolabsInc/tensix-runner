# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device operations for one token of the looped Inkling text model."""

import math

from .. import ops, weights
from ..export import ExportError
from . import minicpm5_moe as moe


def upload(device, x, dtype=None):
    import ttnn

    return ttnn.as_tensor(
        x.contiguous(),
        dtype=ttnn.float32 if dtype is None else dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def fp32(x):
    import ttnn

    return ttnn.typecast(x, ttnn.float32)


def bf16(x):
    import ttnn

    return ttnn.typecast(x, ttnn.bfloat16)


def reshape(x, shape):
    """Change which channels share a tile without folding the padding into the data."""
    import ttnn

    rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    return ttnn.to_layout(ttnn.reshape(rm, shape), ttnn.TILE_LAYOUT)


def linear(x, w):
    """A single logical row, including for projections with a partial output tile."""
    import ttnn

    y = ops.linear(bf16(x), w)
    if y.shape[-2] != 1:
        y = ttnn.slice(y, [0, 0, 0, 0], [1, 1, 1, y.shape[-1]])
    return y


def rms(x, eps, gamma=None):
    import ttnn

    x = fp32(x)
    total = ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True)
    inv = ttnn.rsqrt(ttnn.add(ttnn.multiply(total, 1.0 / x.shape[-1]), eps))
    y = ttnn.multiply(x, inv)
    return y if gamma is None else ttnn.multiply(y, gamma)


def clipped(x, threshold):
    import ttnn

    x = fp32(x)
    norm = ttnn.sqrt(ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True))
    ratio = ttnn.multiply(ttnn.reciprocal(ttnn.add(norm, 1e-6)), threshold)
    return ttnn.multiply(x, ttnn.clamp(ratio, max=1.0))


def softcap(x, cap):
    import ttnn

    return ttnn.multiply(ttnn.tanh(ttnn.multiply(fp32(x), 1.0 / cap)), cap)


def reduce_blocks(query, states, compute):
    """One row per learned query over the RMS-normalized blocks of the current token."""
    import ttnn

    stack = ttnn.concat(states, dim=2) if len(states) > 1 else states[0]
    scores = ttnn.matmul(query, stack, transpose_b=True, compute_kernel_config=compute)
    scores = ttnn.multiply(scores, 1.0 / math.sqrt(stack.shape[-1]))
    prob = ttnn.softmax(scores, dim=-1, numeric_stable=True)
    result = ttnn.matmul(prob, stack, compute_kernel_config=compute)
    return tuple(
        ttnn.slice(result, [0, 0, i, 0], [1, 1, i + 1, stack.shape[-1]])
        for i in range(query.shape[-2])
    )


def mix_message(x, message, controller, eps):
    import ttnn

    down, forget, gain = controller
    pair = ttnn.concat([rms(x, eps), rms(message, eps)], dim=-1)
    z = linear(pair, down)
    f = ttnn.tanh(fp32(linear(z, forget)))
    g = ttnn.tanh(fp32(linear(z, gain)))
    return ttnn.add(ttnn.subtract(x, ttnn.multiply(f, x)), ttnn.multiply(g, message))


def convolve(x, state, taps, dynamic=None):
    """Taps run oldest first. The three fixed DRAM addresses survive trace replay."""
    import ttnn

    x = fp32(x)
    total = None
    for i, row in enumerate((*state, x)):
        tap = taps[i]
        if dynamic is not None:
            # The dynamic projection is [head, lag] with lag zero at the current token.
            delta = ttnn.slice(dynamic, [0, 0, 0, 3 - i], [1, 1, dynamic.shape[2], 4 - i])
            tap = ttnn.multiply(ttnn.add(tap, delta), 1.0 / 3.0)
        term = ttnn.multiply(row, tap)
        total = term if total is None else ttnn.add(total, term)
    for dst, src in zip(state, (*state[1:], x), strict=True):
        ttnn.copy(src, dst)
    return total


def distances(pos, cache_pos, slots, extent, heads, window):
    """Per-slot distance gather and causal mask, derived from the trace's position inputs."""
    import ttnn

    distance = ttnn.subtract(cache_pos, slots)
    if window:
        wrapped = ttnn.add(distance, float(window))
        distance = ttnn.where(ttnn.lt(distance, 0.0), wrapped, distance)
        valid = ttnn.multiply(ttnn.lt(slots, float(window)), ttnn.ge(pos, distance))
    else:
        valid = ttnn.ge(distance, 0.0)
    mask = ttnn.multiply(ttnn.subtract(fp32(valid), 1.0), 1e30)
    within = ttnn.lt(distance, float(extent))
    index = ttnn.clamp(distance, min=0.0, max=float(extent - 1))
    # A shared index vector for all heads, reused by every layer of this type.
    index = ttnn.expand(index, (1, 1, heads, slots.shape[-1]))
    return ttnn.typecast(index, ttnn.uint32), within, mask


def attend(q, k, v, rel, sink, caches, position, shard, compute):
    """Grouped attention over updated KV rows with a zero-value sink and relative bias.

    Each block shares a running maximum and denominator with the sink. The last
    partial block is masked, so the same graph works at every decode position.
    """
    import ttnn

    update, blocks, scale = position
    keys, values = caches
    for cache, row in ((keys, k), (values, v)):
        src = ttnn.interleaved_to_sharded(bf16(row), shard)
        ttnn.experimental.paged_update_cache(cache, src, update_idxs_tensor=update)

    kv, heads, d = k.shape[2], q.shape[2], q.shape[3]
    groups = heads // kv
    if scale is not None:
        q = ttnn.multiply(q, scale)
        rel = ttnn.multiply(rel, scale)
    q = reshape(bf16(q), (1, kv, groups, d))
    peak = reshape(fp32(sink), (1, kv, groups, 1))
    numerator, denominator = None, 1.0
    for offset, (index, within, mask) in blocks:
        size = index.shape[-1]

        def part(cache, size=size, offset=offset):
            if size == cache.shape[2]:
                return cache
            return ttnn.slice(cache, [0, 0, offset, 0], [1, kv, offset + size, d])

        bias = ttnn.multiply(ttnn.gather(rel, 3, index), within)
        bias = reshape(ttnn.add(bias, mask), (1, kv, groups, size))
        dot = ttnn.matmul(
            q, part(keys), transpose_b=True, dtype=ttnn.float32, compute_kernel_config=compute
        )
        scores = ttnn.add(ttnn.multiply(dot, d**-0.5), bias)
        new_peak = ttnn.maximum(peak, ttnn.max(scores, dim=-1, keepdim=True))
        factor = ttnn.exp(ttnn.subtract(peak, new_peak))
        prob = ttnn.exp(ttnn.subtract(scores, new_peak))
        denominator = ttnn.add(
            ttnn.multiply(factor, denominator), ttnn.sum(prob, dim=-1, keepdim=True)
        )
        weighted = ttnn.matmul(
            bf16(prob), part(values), dtype=ttnn.float32, compute_kernel_config=compute
        )
        if numerator is not None:
            weighted = ttnn.add(weighted, ttnn.multiply(numerator, factor))
        numerator, peak = weighted, new_peak
    return reshape(ttnn.div(numerator, denominator), (1, 1, 1, heads * d))


def sparse_plan(device, width):
    import ttnn

    grid = device.compute_with_storage_grid_size()
    (gx, gy), per_core = moe.sparse_grid(width // ops.TILE, (grid.x, grid.y))
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=1,
        per_core_N=per_core,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )


class Experts:
    """Input-major expert matrices. Only the top-k compact rows enter the down projection."""

    def __init__(self, device, export, cfg, prefix):
        import ttnn

        self.cfg = cfg

        def bank(name, shape):
            name = prefix + "mlp.experts." + name
            w = export.get(name)
            if tuple(w.shape) != shape:
                raise ExportError(f"{name}: expected {shape}, got {tuple(w.shape)}")
            return upload(device, w.unsqueeze(0), weights.dtype(export.precision_of(name)))

        self.gate_up = bank("gate_up", (cfg.experts, cfg.dim, 2 * cfg.intermediate))
        self.down = bank("down", (cfg.experts, cfg.intermediate, cfg.dim))
        router = export.get(prefix + "mlp.gate.weight")
        self.router = upload(device, router.T, ttnn.bfloat16)
        self.bias = upload(device, export.get(prefix + "mlp.gate.bias").reshape(1, 1, 1, -1))

    def __call__(self, x, model):
        import ttnn

        c = self.cfg
        ids, weights_ = moe.route(moe.router_logits(x, self.router, c), self.bias, c)
        # In indexed mode sparse_matmul requires the sparsity operand for its
        # shape but iterates the UINT16 stick directly, in top-k order.
        options = {
            "sparsity": model.sparsity,
            "indices": ttnn.to_layout(ttnn.typecast(ids, ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT),
            "is_input_b_sparse": True,
            "dtype": ttnn.bfloat16,
            "compute_kernel_config": model.compute,
        }
        pair = ttnn.sparse_matmul(
            ops.rows(x, ops.TILE), self.gate_up, program_config=model.up_plan, **options
        )
        pair = ttnn.reshape(pair, (1, c.k, ops.TILE, 2 * c.intermediate))
        # The exports store the up columns first, then the gate columns.
        u = ttnn.slice(pair, [0, 0, 0, 0], [1, c.k, ops.TILE, c.intermediate])
        g = ttnn.slice(pair, [0, 0, 0, c.intermediate], [1, c.k, ops.TILE, 2 * c.intermediate])
        g = fp32(g)
        gate = ttnn.multiply(softcap(g, c.mlp_gate_softcap), ttnn.sigmoid(g))
        hidden = bf16(ttnn.multiply(gate, softcap(u, c.mlp_up_softcap)))
        out = ttnn.sparse_matmul(
            hidden, self.down, program_config=model.down_plan, is_input_a_sparse=True, **options
        )
        out = fp32(ttnn.slice(out, [0, 0, 0, 0], [1, c.k, 1, c.dim]))
        weights_ = ttnn.transpose(weights_, 1, 3)
        return ttnn.sum(ttnn.multiply(out, weights_), dim=1, keepdim=True)
