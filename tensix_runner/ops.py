# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Small building blocks on ttnn shared by the models: compute configs, matrices, norms and the MLP."""

import math
import os
from dataclasses import dataclass

import torch

from . import kernels, weights
from .device import decode_collective, decode_planned, program_l1, worker_grid

TILE = 32
_BF16_TILE = TILE * TILE * 2
_FP32_TILE = TILE * TILE * 4


# ttsim's Wormhole stops on a matmul that reloads fp32 partial sums ("UndefinedBehavior: tensix_unpacr"),
# so matmuls on the simulated Wormhole accumulate in bf16. A Wormhole card keeps fp32 accumulation, as
# tt-metal's own model configs do there; this runner has not been checked on a card yet.
def bf16_matmul(device):
    """Whether matmuls on this device accumulate in bf16 (ttsim's Wormhole)."""
    import ttnn

    simulated = bool(os.environ.get("TT_METAL_SIMULATOR"))
    return simulated and device.arch() == ttnn.device.Arch.WORMHOLE_B0


_CONFIGS = {}


def compute_config(fidelity="hifi4", matmul=False, device=None):
    """A compute config without approximations: fp32 accumulation, except for the matmuls of
    `device` when it is ttsim's Wormhole (see bf16_matmul). Made once per fidelity and
    accumulation mode."""
    import ttnn

    f = {
        "lofi": ttnn.MathFidelity.LoFi,
        "hifi2": ttnn.MathFidelity.HiFi2,
        "hifi4": ttnn.MathFidelity.HiFi4,
    }[fidelity]
    fp32 = not (matmul and device is not None and bf16_matmul(device))
    key = (fidelity, fp32)
    if key not in _CONFIGS:
        _CONFIGS[key] = ttnn.WormholeComputeKernelConfig(
            math_fidelity=f, math_approx_mode=False, fp32_dest_acc_en=fp32, packer_l1_acc=True
        )
    return _CONFIGS[key]


def user_grid(device, users):
    """The cores of `users` decode rows, one core each in row-major order over the device's
    compute grid (read from the device): whole rows first, then the rest of the next row. A
    ValueError when there are more users than cores."""
    import ttnn

    grid = worker_grid(device)
    if users < 1 or users > grid.x * grid.y:
        raise ValueError(f"{users} users do not fit the {grid.x} x {grid.y} compute grid")
    full, rest = divmod(users, grid.x)
    ranges = set()
    if full:
        ranges.add(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, full - 1)))
    if rest:
        ranges.add(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rest - 1, full)))
    return ttnn.CoreRangeSet(ranges)


def sdpa_config(device, k_chunk=32):
    """SDPA's program config with the exact exponential: ttnn's SDPA ops take the approximate one
    unless a program config says otherwise (math_approx_mode does not reach it). Chunks of 32
    query rows and k_chunk key rows; decode passes its own k_chunk, never 0 (with a program config,
    0 leaves the chunk to the kernels, which then misplace a sliding window shorter than the
    cache: PCC 0.5-0.8 against torch for a window of 32 on ttsim)."""
    import ttnn

    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=worker_grid(device),
        q_chunk_size=32,
        k_chunk_size=k_chunk,
        exp_approx_mode=False,
    )


def split_qkv(qkv, heads, kv_heads, decode_memory=None):
    """Split contiguous projected Q, K and V in channel order, with untransposed prefill keys."""
    import ttnn

    if decode_memory is not None:
        return ttnn.experimental.nlp_create_qkv_heads_decode(
            qkv, num_heads=heads, num_kv_heads=kv_heads, memory_config=decode_memory
        )
    return ttnn.experimental.nlp_create_qkv_heads(
        qkv,
        num_heads=heads,
        num_kv_heads=kv_heads,
        transpose_k_heads=False,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def join_heads(attention, decode_heads=None, *, sub_core_grids=None):
    """Restore the projected channel order after sequence attention or a sharded decode step."""
    import ttnn

    if decode_heads is not None:
        kwargs = {"sub_core_grids": sub_core_grids} if sub_core_grids is not None else {}
        return ttnn.experimental.nlp_concat_heads_decode(
            attention, num_heads=decode_heads, **kwargs
        )
    return ttnn.experimental.nlp_concat_heads(attention, memory_config=ttnn.DRAM_MEMORY_CONFIG)


_COLUMN_SPLIT = set()  # ids of matrices split by output columns over a mesh; linear() gathers them


def matrix(device, w, fmt, kernel=True, *, interleaved=False, mesh_axis="col"):
    """A PyTorch [out, in] weight on the device as [in, out] at fmt, in DRAM (packed exactly): a
    dense-reader weight when the tensix-kernels path is on (kernels.py) and kernel is True, else a
    ttnn tensor. On a 1 x N mesh (device.open_device with chips=N) each chip holds 1/N of the
    output columns (whole tiles, so every bfp block packs as on one chip); a width that does not
    split into whole tiles is kept whole on every chip."""
    import ttnn

    from .device import chips

    n = chips(device)
    if n > 1:
        if (
            kernel
            and kernels.enabled()
            and not interleaved
            and kernels.fast_linear_mod() is not None
            and w.ndim == 2
            and w.shape[1] % TILE == 0
            and os.environ.get("TENSIX_MESH_FAST_LINEAR", "1") != "0"
        ):
            return kernels.Weight(device, w, fmt, interleaved=False, mesh_axis=mesh_axis)
        split = w.shape[0] % (TILE * n) == 0
        t = ttnn.as_tensor(
            w.T.contiguous(),
            dtype=weights.dtype(fmt),
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=-1)
            if split
            else ttnn.ReplicateTensorToMesh(device),
        )
        if split:
            _COLUMN_SPLIT.add(id(t))
        return t
    if kernel and kernels.enabled():
        return kernels.Weight(device, w, fmt, interleaved=interleaved)
    return ttnn.to_device(weights.pack(w, fmt), device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


@dataclass(frozen=True)
class _PartialNormWeight:
    """The native sticks and the number of valid scales in them."""

    sticks: object
    width: int


def _round_wormhole_sticks(effective, upload):
    """Narrow IEEE FP32 sticks on the data movers without a TF32 unpack.

    The boundary tables depend only on the two formats. Each boundary is the last FP32
    number in the lower BF16 rounding interval, including an even endpoint at a tie.
    Each device argmax of [boundary, value] selects the next bit of the BF16 index.
    """
    import ttnn

    ranks = torch.arange(1 << 16, dtype=torch.int64)
    # Invert negative encodings and flip the sign bit of nonnegative encodings to order
    # the floats numerically. An inverted FP32 center ends in sixteen ones.
    bits = torch.where(ranks < 0x8000, 0xFFFF - ranks, ranks - 0x8000)
    centers = (ranks << 16) | ((ranks < 0x8000).long() * 0xFFFF)
    ordered = centers - 0x8000 + (bits & 1) - 1
    words = torch.where(ordered < 0x80000000, 0xFFFFFFFF - ordered, ordered ^ 0x80000000)
    edges = words.int().view(torch.float32)
    edges[:0x80] = -math.inf
    edges[0x8000] = -torch.nextafter(torch.tensor(0.0), torch.tensor(1.0))
    edges[0xFF81:] = math.inf
    codes = bits.short().view(torch.bfloat16)
    codes[:0x80] = -math.inf
    codes[0xFF81:] = math.inf
    codes[-1] = torch.tensor(math.nan).bfloat16()

    def table(tensor, dtype):
        return upload(tensor.contiguous().reshape(1, 1, 1, -1), dtype)

    levels = []
    for shift in reversed(range(16)):
        bit = 1 << shift
        levels.append(table(edges[bit :: 2 * bit], ttnn.float32))
    results = table(codes, ttnn.bfloat16)
    pieces = []
    sticks = effective.shape[-2]
    for start in range(0, sticks, TILE):
        end = min(start + TILE, sticks)
        n = (end - start) * TILE
        piece = ttnn.slice(effective, [0, 0, start, 0], [1, 1, end, TILE])
        values = ttnn.reshape(piece, (1, 1, n, 1))
        # Write the two FP32 comparison columns with the data mover. A width-one
        # row-major concat would transpose through a tiled FP32 program on Wormhole.
        columns = torch.zeros((1, 1, n, 1), dtype=torch.int32)
        first = upload(columns, ttnn.int32)
        pairs = ttnn.scatter(
            upload(torch.zeros((1, 1, n, 2)), ttnn.float32),
            -1,
            upload(columns + 1, ttnn.int32),
            values,
        )
        identity = table(torch.arange(n, dtype=torch.int32), ttnn.uint32)
        rank = table(torch.zeros(n, dtype=torch.int32), ttnn.uint32)
        for level in levels:
            boundary = ttnn.reshape(ttnn.gather(level, -1, rank), values.shape)
            pair = ttnn.scatter(pairs, -1, first, boundary)
            upper = ttnn.reshape(ttnn.argmax(pair, dim=-1, keepdim=True), rank.shape)
            rank = ttnn.scatter_add(ttnn.scatter_add(rank, -1, identity, rank), -1, identity, upper)
        rounded = ttnn.gather(results, -1, rank)
        pieces.append(ttnn.reshape(rounded, (1, 1, end - start, TILE)))
    return _pairwise(pieces, lambda a, b: ttnn.concat([a, b], dim=2))


def _partial_norm_sticks(device, raw, offset, tail):
    """Pack a partial gamma with the row-major data mover, which adds in IEEE FP32.

    Exported BF16 weights and the family offsets fit in the BF16 scatter inputs. For a
    higher-precision source, scatter FP32 first and narrow its result on the device.
    """
    import ttnn

    def upload(tensor, dtype):
        return ttnn.as_tensor(
            tensor,
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    raw = torch.nn.functional.pad(raw, (0, TILE - tail)).reshape(1, 1, -1, TILE)
    bf16 = raw.dtype == torch.bfloat16 and float(torch.tensor(offset).bfloat16()) == offset
    dtype = ttnn.bfloat16 if bf16 else ttnn.float32
    effective = upload(raw if bf16 else raw.float(), dtype)
    if offset:
        offsets = torch.full(raw.shape, offset, dtype=torch.float32)
        offsets[..., -1, tail:] = 0
        indices = torch.arange(TILE, dtype=torch.int32).expand_as(raw).contiguous()
        effective = ttnn.scatter_add(
            effective, -1, upload(indices, ttnn.int32), upload(offsets, dtype)
        )
    if bf16:
        return effective
    if program_l1(device).arch == "wormhole_b0":
        return _round_wormhole_sticks(effective, upload)
    return ttnn.typecast(effective, ttnn.bfloat16)


def norm_weight(device, w, offset=0.0):
    """Pack a scale vector in native BF16 ROW_MAJOR DRAM sticks of shape [1, 1, ceil(W/32), 32].
    Existing whole sticks keep their original packing. For a partial last stick, form the
    effective scale (1 + w for Qwen3.5) in FP32 on device, round once, then zero its padding.
    Keep W with those sticks so a different width in the same tile cannot use them."""
    import ttnn

    if w.ndim != 1 or not w.numel():
        raise ValueError(f"expected a nonempty RMSNorm scale vector, got {tuple(w.shape)}")
    dim = w.numel()
    whole, tail = divmod(dim, TILE)
    if tail:
        return _PartialNormWeight(_partial_norm_sticks(device, w, offset, tail), dim)
    return ttnn.as_tensor(
        (w.float() + offset).to(torch.bfloat16).reshape(1, 1, whole, TILE),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _norm_bytes(width, weighted=True):
    """Worker buffers for the pinned interleaved HiFi4, FP32-destination whole-row program."""
    tiles = -(-width // (4 * TILE)) * 4
    bf16 = tiles + 12 + (tiles if weighted else 0)
    fp32 = tiles + 10 + (8 if weighted else 0)
    return bf16 * _BF16_TILE + fp32 * _FP32_TILE


def _tile_extent(shape):
    """Physical shape with ordinary 32-by-32 edge padding, including the single row of a vector."""
    shape = tuple(shape) if len(shape) > 1 else (1, shape[-1])
    return (*shape[:-2], *(-(-n // TILE) * TILE for n in shape[-2:]))


def _clean_norm_padding(x, mc):
    """Clear a private copy for a native norm that reads a partial stick."""
    import ttnn

    private = ttnn.clone(x, memory_config=mc)
    if len(x.shape) == 1:
        private = ttnn.reshape(private, (1, x.shape[-1]))
    private = ttnn.fill_implicit_tile_padding(private, 0.0)
    return ttnn.reshape(private, x.shape, x.padded_shape)


def _block_scratch(tiles, width, weighted, l1):
    """Upper bound per worker for one band. Programs reuse L1 between dispatches.

    A width reduction buffers two read batches, a scaler and two output tiles. The
    Blackhole broadcast has two tiles per operand, two for the expanded operand and two for output.
    Typecast, square, padding fill, tiled slice and pairwise concat all fit in that bound.
    Gamma tilization stages one BF16 input and output row of tiles. Its multicore block
    variant also stages a stick per tile and two alignments. These bounds include the
    row-major stick slice and reshape to one row.
    """
    if l1.arch == "wormhole_b0":
        # One FP32 statistics tile per block. Pre double-buffers the BF16 input and FP32
        # squares. Post holds input, output, optional gamma and its normalized FP32 input,
        # plus the statistics, variance, reciprocal RMS, epsilon and scaler tiles.
        pre = 2 * tiles * (_BF16_TILE + _FP32_TILE) + 2 * _FP32_TILE
        post = tiles * (2 * _BF16_TILE + (_BF16_TILE + _FP32_TILE if weighted else 0))
        post += 3 * _FP32_TILE + 2 * _BF16_TILE
        blocks = -(-width // (tiles * TILE))
        batch = 4 if blocks >= 4 else 1
        reduce = (2 * batch + 3) * _FP32_TILE if blocks > 1 else 0
        return max(pre, post, reduce)
    batch = 4 if tiles >= 4 else 1
    reduce = (2 * batch + 3) * _FP32_TILE
    # Row broadcast can cache four FP32 rows in addition to its tile buffers.
    broadcast = 8 * _FP32_TILE + 4 * TILE * 4
    tilize = 2 * tiles * _BF16_TILE if weighted else 0
    if weighted and tiles > 32 and math.prod(l1.grid) > 1:
        tilize += tiles * TILE * 2 + 2 * l1.alignment
    join = 2 * _BF16_TILE
    return max(reduce, broadcast, tilize, join)


def _block_columns(x, weighted, l1):
    """Largest power-of-two block that fits the ordinary bank, down to one tile."""
    width = x.shape[-1]
    tiles = -(-width // TILE)
    tiles = 1 << (tiles.bit_length() - 1)
    while tiles > 1 and _norm_bytes(tiles * TILE) > l1.ordinary:
        tiles //= 2
    while tiles > 1 and _block_scratch(tiles, width, weighted, l1) > l1.ordinary:
        tiles //= 2
    required = _block_scratch(tiles, width, weighted, l1)
    if required > l1.ordinary:
        raise NotImplementedError(
            f"RMSNorm {tuple(x.shape)} {x.layout}: one block needs {required} bytes, "
            f"{l1.ordinary} available"
        )
    return tiles * TILE


def _pairwise(parts, combine):
    """Combine adjacent tensors at each level, carrying an odd last tensor to the next level.
    Drop each owned handle after use. TT-NN slices and reshapes can share their input buffer."""
    while len(parts) > 1:
        pairs = []
        for i in range(0, len(parts) - 1, 2):
            pairs.append(combine(parts[i], parts[i + 1]))
            parts[i] = parts[i + 1] = None
        if len(parts) % 2:
            pairs.append(parts.pop())
        parts = pairs
    return parts.pop()


def _gamma_block(sticks, start, end):
    """Read contiguous native sticks into a tiled row with only the valid columns exposed."""
    import ttnn

    stop = -(-end // TILE)
    piece = ttnn.slice(sticks, [0, 0, start // TILE, 0], [1, 1, stop, TILE])
    piece = ttnn.reshape(piece, (1, 1, 1, stop * TILE - start))
    piece = ttnn.to_layout(piece, ttnn.TILE_LAYOUT)
    if end % TILE:
        piece = ttnn.slice(piece, [0, 0, 0, 0], [1, 1, 1, end - start])
    return piece


def _fp32_norm_blocks(read, w, eps, width, columns):
    """Use the accurate FP32 width reduction and share its inverse RMS across the band."""
    import ttnn

    starts = range(0, width, columns)

    def widen(start):
        return ttnn.typecast(read(start), ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def sum_squares(start):
        block = widen(start)
        if block.shape[-1] % TILE:
            block = ttnn.fill_implicit_tile_padding(block, 0.0)
        return ttnn.sum(
            ttnn.square(block),
            dim=-1,
            keepdim=True,
            compute_kernel_config=compute_config("hifi4"),
            fast_and_approximate_mode=False,
        )

    total = _pairwise([sum_squares(start) for start in starts], ttnn.add)
    inv = ttnn.rsqrt(
        ttnn.add(ttnn.divide(total, float(width)), eps), fast_and_approximate_mode=False
    )
    del total

    def scale(start, inverse_rms):
        values = ttnn.multiply(widen(start), inverse_rms)
        if w is not None:
            gamma = _gamma_block(w, start, min(start + columns, width))
            values = ttnn.multiply(values, ttnn.typecast(gamma, ttnn.float32))
        return ttnn.typecast(values, ttnn.bfloat16)

    return [scale(start, inv) for start in starts]


def _wormhole_norm_blocks(read, w, eps, width, columns):
    """Normalize BF16 blocks with stock pre/post RMSNorm and one shared statistics tile.

    Pre writes an FP32 sum of squares in column zero, with zeros in the other lanes. The
    Wormhole FPU reads these statistics at TF32 precision and accumulates in FP32. Post
    divides by its input width. Giving every post the same width and a sum scaled by
    span / W makes its denominator the logical row width, including a short last block.
    """
    import ttnn

    config = compute_config("hifi4")
    span = min(columns, width)
    starts = range(0, width, span)
    partials = []
    for start in starts:
        block = read(start)
        if block.shape[-1] % TILE:
            block = ttnn.fill_implicit_tile_padding(ttnn.clone(block), 0.0)
        part = ttnn.rms_norm_pre_all_gather(block, dtype=ttnn.float32, compute_kernel_config=config)
        partials.append(ttnn.reshape(part, part.padded_shape, part.padded_shape))
    if len(partials) == 1:
        stats = partials.pop()
    else:
        joined = _pairwise(partials, lambda a, b: ttnn.concat([a, b], dim=-1))
        total = ttnn.sum(
            joined,
            dim=-1,
            keepdim=True,
            scalar=span / width,
            compute_kernel_config=config,
            fast_and_approximate_mode=True,
        )
        stats = ttnn.reshape(total, total.padded_shape, total.padded_shape)
        del joined, total

    def scale(start):
        block = read(start)
        shape = tuple(block.shape)
        end = start + shape[-1]
        gamma = None
        if w is not None:
            gamma = ttnn.slice(w, [0, 0, start // TILE, 0], [1, 1, -(-end // TILE), TILE])
        if shape[-1] < span:
            block = ttnn.pad(block, (*shape[:-1], span), [0] * 4, 0.0)
            if gamma is not None and gamma.shape[-2] < -(-span // TILE):
                gamma = ttnn.pad(gamma, (1, 1, -(-span // TILE), TILE), [0] * 4, 0.0)
        out = ttnn.rms_norm_post_all_gather(
            block, stats, epsilon=eps, weight=gamma, compute_kernel_config=config
        )
        return out if shape[-1] == span else ttnn.slice(out, [0] * 4, shape)

    return [scale(start) for start in starts]


def _dealloc(ttnn, t):
    fn = getattr(ttnn, "deallocate", None)
    if fn is not None and t is not None:
        fn(t)


def _fp32_gamma(w, width, columns):
    """Build a single FP32 tiled gamma row [1, 1, 1, W] in chunks of at most `columns`."""
    import ttnn

    pieces = [
        _gamma_block(w, start, min(start + columns, width)) for start in range(0, width, columns)
    ]
    joined = None
    if len(pieces) == 1:
        row = pieces.pop()
    else:
        tiled = [ttnn.reshape(p, p.padded_shape, p.padded_shape) for p in pieces]
        joined = _pairwise(tiled, lambda a, b: ttnn.concat([a, b], dim=3))
        row = ttnn.slice(joined, [0, 0, 0, 0], [1, 1, 1, width])
    out = ttnn.typecast(row, ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _dealloc(ttnn, row)
    return out


def _fp32_norm_chunk(chunk, gamma_f32, eps, width):
    """Normalize a multi-row DRAM BF16 TILE chunk [B, 1, H, W] in FP32 without column slicing."""
    import ttnn

    bx = ttnn.typecast(chunk, ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if width % TILE:
        bx = ttnn.fill_implicit_tile_padding(bx, 0.0)
    sq = ttnn.square(bx)
    total = ttnn.sum(
        sq,
        dim=-1,
        keepdim=True,
        compute_kernel_config=compute_config("hifi4"),
        fast_and_approximate_mode=False,
    )
    _dealloc(ttnn, sq)
    mean = ttnn.divide(total, float(width))
    _dealloc(ttnn, total)
    var = ttnn.add(mean, eps)
    _dealloc(ttnn, mean)
    inv = ttnn.rsqrt(var, fast_and_approximate_mode=False)
    _dealloc(ttnn, var)
    values = ttnn.multiply(bx, inv)
    _dealloc(ttnn, bx)
    _dealloc(ttnn, inv)
    if gamma_f32 is not None:
        scaled = ttnn.multiply(values, gamma_f32)
        _dealloc(ttnn, values)
        values = scaled
    out = ttnn.typecast(values, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _dealloc(ttnn, values)
    return out


_FP32_ROW_CHUNK = 512


def _blocked_rms_norm(x, w, eps, mc, l1, columns):
    """Join physical tiles within each row band and leading index, then crop the logical edges."""
    import ttnn

    shape = tuple(x.shape)
    width = shape[-1]
    height = shape[-2] if len(shape) >= 2 else 1
    batches = math.prod(shape[:-2])
    padded = tuple(x.padded_shape)
    tile_extent = _tile_extent(shape)
    if padded != tile_extent:
        # Expose physical tiles before cropping so a leading index retains its storage stride.
        physical = ttnn.reshape(x, padded, padded)
        logical = shape if len(shape) > 1 else (1, width)
        x = ttnn.slice(physical, [0] * len(padded), logical, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    flat = ttnn.reshape(x, (batches, 1, height, width))
    if l1.arch != "wormhole_b0" and columns >= 4 * TILE:
        # Whole-row FP32 reduction fits the 4-tile reduction scratch bound (45,056 B) for any width,
        # while tilizing gamma in <= columns chunks preserves _block_scratch and eliminates the
        # per-32-row slice/concat loop on wide models (e.g. hidden_size=6656..8192 prefill).
        gamma_f32 = _fp32_gamma(w, width, columns) if w is not None else None
        try:
            if height <= _FP32_ROW_CHUNK:
                cropped = _fp32_norm_chunk(flat, gamma_f32, eps, width)
            else:
                chunks = []
                for row in range(0, height, _FP32_ROW_CHUNK):
                    sub = ttnn.slice(
                        flat,
                        [0, 0, row, 0],
                        [batches, 1, min(row + _FP32_ROW_CHUNK, height), width],
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    res = _fp32_norm_chunk(sub, gamma_f32, eps, width)
                    _dealloc(ttnn, sub)
                    chunks.append(ttnn.reshape(res, res.padded_shape, res.padded_shape))
                joined = _pairwise(chunks, lambda a, b: ttnn.concat([a, b], dim=2))
                if tuple(joined.shape) == (batches, 1, height, width):
                    cropped = joined
                else:
                    cropped = ttnn.slice(joined, [0, 0, 0, 0], [batches, 1, height, width])
        finally:
            _dealloc(ttnn, gamma_f32)
        if padded != tile_extent:
            phys_in = ttnn.reshape(cropped, cropped.padded_shape, cropped.padded_shape)
            physical = ttnn.reshape(phys_in, tile_extent, tile_extent)
            physical = ttnn.pad(physical, padded, [0] * len(padded), 0.0)
            return ttnn.to_memory_config(ttnn.reshape(physical, shape, padded), mc)
        reshaped = ttnn.reshape(cropped, shape)
        return reshaped if mc == ttnn.DRAM_MEMORY_CONFIG else ttnn.to_memory_config(reshaped, mc)

    normalize = _wormhole_norm_blocks if l1.arch == "wormhole_b0" else _fp32_norm_blocks

    def band(batch, row):
        def read(start):
            return ttnn.slice(
                flat,
                [batch, 0, row, start],
                [batch + 1, 1, min(row + TILE, height), min(start + columns, width)],
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        blocks = normalize(read, w, eps, width, columns)
        tiles = [ttnn.reshape(b, b.padded_shape, b.padded_shape) for b in blocks]
        return _pairwise(tiles, lambda a, b: ttnn.concat([a, b], dim=3))

    planes = []
    for batch in range(batches):
        bands = [band(batch, row) for row in range(0, height, TILE)]
        planes.append(_pairwise(bands, lambda a, b: ttnn.concat([a, b], dim=2)))
    joined = _pairwise(planes, lambda a, b: ttnn.concat([a, b], dim=0))
    if padded != tile_extent:
        physical = ttnn.reshape(joined, tile_extent, tile_extent)
        physical = ttnn.pad(physical, padded, [0] * len(padded), 0.0)
        return ttnn.to_memory_config(ttnn.reshape(physical, shape, padded), mc)
    cropped = ttnn.slice(joined, [0, 0, 0, 0], [batches, 1, height, width])
    return ttnn.to_memory_config(ttnn.reshape(cropped, shape), mc)


def rms_norm(x, w, eps, mc=None):
    """Normalize each logical row with its family's epsilon and optional native gamma sticks.
    Keep the stock HiFi4 call whenever its whole-row buffers fit below live worker allocations.
    Sharded inputs use their native program. For wider interleaved BF16 TILE rows, Blackhole
    reduces in FP32. Wormhole uses stock pre/post RMSNorm with FP32 statistics read at TF32
    precision. Each row shares one normalization across its blocks and rounds to BF16 after
    scaling. The output uses mc (interleaved DRAM by default). The caller owns x and w."""
    import ttnn

    if not len(x.shape) or x.shape[-1] < 1:
        raise ValueError(f"RMSNorm needs a positive row width, got {tuple(x.shape)}")
    width = x.shape[-1]
    if w is not None:
        if isinstance(w, _PartialNormWeight):
            weight_width, w = w.width, w.sticks
        else:
            weight_width = math.prod(w.shape)
        if weight_width != width or tuple(w.shape) != (1, 1, -(-width // TILE), TILE):
            raise ValueError(
                f"RMSNorm width {width} does not match weight {weight_width} {w.shape}"
            )

    mc = mc or ttnn.DRAM_MEMORY_CONFIG
    if 0 in x.shape:
        return ttnn.empty_like(x, memory_config=mc)
    if (
        kernels.enabled()
        and not x.is_sharded()
        and not mc.is_sharded()
        and x.dtype == ttnn.bfloat16
        and x.layout == ttnn.TILE_LAYOUT
        and width % TILE == 0
        and math.prod(tuple(x.shape)[:-1]) == 1
        and (w is None or (w.dtype == ttnn.bfloat16 and w.layout == ttnn.ROW_MAJOR_LAYOUT))
    ):
        frms = kernels.fast_rmsnorm_mod()
        if frms is not None:
            return frms.rms_norm(x, w, eps, memory_config=mc)
    config = compute_config("hifi4")
    if x.is_sharded():
        if width % TILE:
            x = _clean_norm_padding(x, x.memory_config())
        return ttnn.rms_norm(
            x, epsilon=eps, weight=w, compute_kernel_config=config, memory_config=mc
        )

    l1 = program_l1(x.device())
    required = _norm_bytes(x.padded_shape[-1], w is not None)
    reserved = None
    try:
        output_l1 = l1
        # The decode reservation already includes the output. A probe allocation
        # would return the same bound and record an unnecessary allocation in capture.
        if not decode_planned() and mc.buffer_type in (
            ttnn.BufferType.L1,
            ttnn.BufferType.L1_SMALL,
        ):
            reserved = ttnn.empty_like(x, memory_config=mc)
            output_l1 = program_l1(x.device())
        native = not mc.is_sharded() and required <= output_l1.physical
        # The native gamma and output use the ordinary tile-rounded logical extents.
        if x.layout == ttnn.TILE_LAYOUT:
            native = native and tuple(x.padded_shape) == _tile_extent(x.shape)
        elif width % TILE:
            native = False
        if w is None:
            native = native and required < output_l1.streaming_limit
        if native and width % TILE:
            x = _clean_norm_padding(x, ttnn.DRAM_MEMORY_CONFIG)
    finally:
        if reserved is not None:
            ttnn.deallocate(reserved)
    if native:
        return ttnn.rms_norm(
            x, epsilon=eps, weight=w, compute_kernel_config=config, memory_config=mc
        )
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise NotImplementedError(
            f"blocked RMSNorm {tuple(x.shape)} {x.dtype} {x.layout}: requires BF16 TILE "
            f"(whole row {required} bytes, {output_l1.physical} available)"
        )
    # The general tiled copy double-buffers one page. to_memory_config also checks whether
    # a sharded conversion fits before selecting it: an L1 shard borrows its destination,
    # and a DRAM shard stages one shard per worker. The arithmetic itself stays in DRAM.
    if mc != ttnn.DRAM_MEMORY_CONFIG and output_l1.ordinary < 2 * _BF16_TILE:
        raise NotImplementedError(
            f"RMSNorm {tuple(x.shape)} {x.layout}: output copy needs {2 * _BF16_TILE} bytes, "
            f"{output_l1.ordinary} available"
        )
    return _blocked_rms_norm(x, w, eps, mc, l1, _block_columns(x, w is not None, l1))


def tp_head_plan(heads: int, kv_heads: int, head_dim: int, n_chips: int):
    """Return (local_heads, local_kv_heads, kv_slices) for TP attention head sharding, or None.

    When kv_heads divides evenly across n_chips, each chip owns distinct KV heads.
    When kv_heads < n_chips and n_chips % kv_heads == 0, each chip owns the 1 KV head
    matching its GQA Q-head group so attention runs locally with zero pre-attention CCL.
    """
    if n_chips <= 1 or heads % n_chips != 0:
        return None
    lh = heads // n_chips
    if (lh * head_dim) % TILE != 0:
        return None
    if kv_heads % n_chips == 0:
        lkv = kv_heads // n_chips
        if lkv >= 1 and (lkv * head_dim) % TILE == 0:
            return lh, lkv, [(r * lkv, (r + 1) * lkv) for r in range(n_chips)]
    if kv_heads >= 1 and n_chips % kv_heads == 0:
        rep = n_chips // kv_heads
        lkv = 1
        if (lkv * head_dim) % TILE == 0:
            return lh, lkv, [(r // rep, r // rep + 1) for r in range(n_chips)]
    return None


def _is_blackhole(device) -> bool:
    if device is None:
        return False
    try:
        arch = device.arch()
        return "blackhole" in str(arch).lower()
    except Exception:  # noqa: BLE001
        return False


def _ccl_kwargs(ttnn, *, op="all_gather", n_chips=None, device=None):
    planned = decode_collective(op, n_chips)
    if planned is not None:
        return planned
    kw = {}
    links_s = os.environ.get("TENSIX_CCL_LINKS", "").strip()
    if links_s:
        kw["num_links"] = int(links_s)
    elif n_chips == 4 and (device is None or _is_blackhole(device)):
        kw["num_links"] = 2
    topo_s = os.environ.get("TENSIX_CCL_TOPOLOGY", "").strip().lower()
    if topo_s == "linear" and hasattr(ttnn, "Topology"):
        kw["topology"] = ttnn.Topology.Linear
    elif topo_s == "ring" and hasattr(ttnn, "Topology"):
        kw["topology"] = ttnn.Topology.Ring
    elif n_chips == 4 and hasattr(ttnn, "Topology"):
        # Ring gives 2-hop bidirectional all_gather on FABRIC_1D_RING; keep Linear for all_reduce
        # (multi-row prefill reduce_scatter_minimal_direct requires Linear).
        kw["topology"] = ttnn.Topology.Ring if op == "all_gather" else ttnn.Topology.Linear
    if (
        op == "all_reduce"
        and hasattr(ttnn, "Topology")
        and kw.get("topology") == ttnn.Topology.Ring
    ):
        kw["topology"] = ttnn.Topology.Linear
    return kw


def all_reduce_fast(y_local, *, residual=None, residual2=None, mc=None):
    """Sum-reduce a row-parallel partial tensor across mesh chips (deallocates y_local).

    On 4-chip single-row BF16 TILE decode, uses L1 all_gather + 0-sem FPU reduce4 (optionally
    fusing a BF16 residual add) instead of stock all_reduce.
    """
    import ttnn

    from .device import chips

    dev = y_local.device() if hasattr(y_local, "device") else None
    n_chips = chips(dev) if dev is not None else 2
    out_mc = mc or ttnn.DRAM_MEMORY_CONFIG
    if n_chips <= 1:
        y = y_local if y_local.memory_config() == out_mc else ttnn.to_memory_config(y_local, out_mc)
        if y is not y_local:
            ttnn.deallocate(y_local)
        if residual is not None:
            z = ttnn.add(residual, y, memory_config=out_mc)
            ttnn.deallocate(y)
            y = z
        if residual2 is not None:
            z = ttnn.add(residual2, y, memory_config=out_mc)
            ttnn.deallocate(y)
            return z
        return y

    fa = kernels.bh_fast_aux_mod() if os.environ.get("TENSIX_CCL_FAST_R4", "1") != "0" else None
    is_1row = (
        n_chips == 4
        and fa is not None
        and y_local.dtype == ttnn.bfloat16
        and y_local.layout == ttnn.TILE_LAYOUT
        and math.prod(tuple(y_local.shape)[:-1]) == 1
        and int(y_local.shape[-1]) % TILE == 0
    )
    if is_1row:
        y_all = ttnn.all_gather(
            y_local,
            dim=len(y_local.shape) - 1,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            **_ccl_kwargs(ttnn, op="all_gather", n_chips=n_chips, device=dev),
        )
        ttnn.deallocate(y_local)
        h_dim = int(y_all.shape[-1]) // 4
        nc = 24 if h_dim >= 3840 else 16
        res_fused = (
            residual is not None
            and residual.dtype == ttnn.bfloat16
            and residual.layout == ttnn.TILE_LAYOUT
            and int(residual.shape[-1]) == h_dim
            and math.prod(tuple(residual.shape)[:-1]) == 1
        )
        y = fa.reduce4(
            y_all, x_res=(residual if res_fused else None), cores=nc, memory_config=out_mc
        )
        ttnn.deallocate(y_all)
        if residual is not None and not res_fused:
            z = ttnn.add(residual, y, memory_config=out_mc)
            ttnn.deallocate(y)
            y = z
        if residual2 is not None:
            z = ttnn.add(residual2, y, memory_config=out_mc)
            ttnn.deallocate(y)
            return z
        return y

    ccl_kw = _ccl_kwargs(ttnn, op="all_reduce", n_chips=n_chips, device=dev)
    y = ttnn.all_reduce(y_local, memory_config=out_mc, **ccl_kw)
    ttnn.deallocate(y_local)
    if residual is not None:
        z = ttnn.add(residual, y, memory_config=out_mc)
        ttnn.deallocate(y)
        y = z
    if residual2 is not None:
        z = ttnn.add(residual2, y, memory_config=out_mc)
        ttnn.deallocate(y)
        return z
    return y


def can_reduce_add_rmsnorm_fast(y_local, x_res, w_norm) -> bool:
    """Whether y_local + x_res + rms_norm(w_norm) can run via fused 4-chip all_gather + bh_rar_v2."""
    import ttnn

    from .device import chips

    if os.environ.get("TENSIX_CCL_RAR_V2", "1") == "0":
        return False
    dev = y_local.device() if hasattr(y_local, "device") else None
    if dev is None or chips(dev) != 4:
        return False
    fa = kernels.bh_fast_aux_mod()
    if fa is None or not hasattr(fa, "reduce_add_rmsnorm_v2"):
        return False
    if w_norm is None or isinstance(w_norm, _PartialNormWeight):
        return False
    return (
        y_local.dtype == ttnn.bfloat16
        and y_local.layout == ttnn.TILE_LAYOUT
        and math.prod(tuple(y_local.shape)[:-1]) == 1
        and int(y_local.shape[-1]) % TILE == 0
        and x_res.dtype == ttnn.bfloat16
        and x_res.layout == ttnn.TILE_LAYOUT
        and int(x_res.shape[-1]) == int(y_local.shape[-1])
        and math.prod(tuple(x_res.shape)[:-1]) == 1
        and w_norm.dtype == ttnn.bfloat16
        and w_norm.layout == ttnn.ROW_MAJOR_LAYOUT
    )


def reduce_add_rmsnorm_fast(y_local, x_res, w_norm, eps: float, *, mc=None):
    """Fused 4-chip all_gather + reduce4 + residual add + RMSNorm -> (x_new, h_norm). Deallocates y_local."""
    import ttnn

    out_mc = mc or ttnn.L1_MEMORY_CONFIG
    if can_reduce_add_rmsnorm_fast(y_local, x_res, w_norm):
        fa = kernels.bh_fast_aux_mod()
        l1 = ttnn.L1_MEMORY_CONFIG
        x_l1 = (
            x_res
            if x_res.memory_config().buffer_type == ttnn.BufferType.L1
            else ttnn.to_memory_config(x_res, l1)
        )
        y_all = ttnn.all_gather(
            y_local,
            dim=len(y_local.shape) - 1,
            memory_config=l1,
            **_ccl_kwargs(
                ttnn,
                op="all_gather",
                n_chips=4,
                device=(y_local.device() if hasattr(y_local, "device") else None),
            ),
        )
        ttnn.deallocate(y_local)
        x_new, h_norm = fa.reduce_add_rmsnorm_v2(y_all, x_l1, w_norm, eps, memory_config=out_mc)
        ttnn.deallocate(y_all)
        if x_l1 is not x_res:
            ttnn.deallocate(x_l1)
        return x_new, h_norm
    s = all_reduce_fast(y_local, residual=x_res, mc=out_mc)
    h = rms_norm(s, w_norm, eps, out_mc)
    return s, h


def linear(
    x, w, fidelity="hifi4", mc=None, *, residual=None, residual2=None, reduce=True, dense_out=False
):
    import ttnn

    from .device import chips

    if isinstance(w, kernels.TernaryWeight):
        return w(x, fidelity, mc, residual=residual, residual2=residual2)
    if isinstance(w, kernels.Weight):
        out_mc = mc or ttnn.DRAM_MEMORY_CONFIG
        if getattr(w, "mesh_split", False):
            loc_mc = ttnn.L1_MEMORY_CONFIG if x.shape[-2] <= TILE else ttnn.DRAM_MEMORY_CONFIG
            is_row = getattr(w, "mesh_axis", "col") == "row"
            if (
                reduce
                and is_row
                and not dense_out
                and x.shape[-2] == 1
                and getattr(out_mc, "buffer_type", None)
                == getattr(getattr(ttnn, "BufferType", None), "L1", object())
                and not (callable(getattr(out_mc, "is_sharded", None)) and out_mc.is_sharded())
                and residual is None
                and residual2 is None
                and getattr(w, "_fast", None) is not None
                and int(w._fast.get("mesh_chips", 0)) == 2
                and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
            ):
                frn = kernels.fast_rmsnorm_mod()
                if frn is not None and hasattr(frn, "reduce2_unpack"):
                    y_local = w(x, fidelity, loc_mc, dense_out=True)
                    y_all = ttnn.all_gather(
                        y_local, dim=3, memory_config=loc_mc, **_ccl_kwargs(ttnn)
                    )
                    ttnn.deallocate(y_local)
                    y = frn.reduce2_unpack(y_all, kt=w.n // TILE, memory_config=out_mc)
                    ttnn.deallocate(y_all)
                    return y
            y_local = w(x, fidelity, loc_mc, dense_out=dense_out)
            if not reduce and is_row:
                return y_local
            if is_row:
                return all_reduce_fast(y_local, residual=residual, residual2=residual2, mc=out_mc)
            dev_x = x.device() if hasattr(x, "device") else None
            n_chips = chips(dev_x) if dev_x is not None else 2
            ccl_kw = _ccl_kwargs(ttnn, op="all_gather", n_chips=n_chips, device=dev_x)
            y = ttnn.all_gather(y_local, dim=len(y_local.shape) - 1, memory_config=out_mc, **ccl_kw)
            ttnn.deallocate(y_local)
            if residual is not None:
                z = ttnn.add(residual, y, memory_config=out_mc)
                ttnn.deallocate(y)
                y = z
            if residual2 is not None:
                z = ttnn.add(residual2, y, memory_config=out_mc)
                ttnn.deallocate(y)
                return z
            return y
        if (
            residual is not None
            and residual2 is not None
            and w.can_residual2(x, residual, residual2)
        ):
            return w.residual(x, residual, fidelity, out_mc, residual2=residual2)
        if residual is not None and w.can_residual(x, residual):
            y = w.residual(x, residual, fidelity, out_mc)
            if residual2 is not None:
                z = ttnn.add(residual2, y, memory_config=out_mc)
                ttnn.deallocate(y)
                return z
            return y
        y = w(x, fidelity, out_mc, dense_out=dense_out)
        if residual is not None:
            z = ttnn.add(residual, y, memory_config=out_mc)
            ttnn.deallocate(y)
            y = z
        if residual2 is not None:
            z = ttnn.add(residual2, y, memory_config=out_mc)
            ttnn.deallocate(y)
            return z
        return y
    split = id(w) in _COLUMN_SPLIT  # each chip computes its columns; the gather makes the full row
    out = ttnn.DRAM_MEMORY_CONFIG if split else mc or ttnn.DRAM_MEMORY_CONFIG
    program = decode_program(x, w, out)
    y = ttnn.linear(
        x,
        w,
        compute_kernel_config=compute_config(fidelity, matmul=True, device=x.device()),
        memory_config=out,
        **({"program_config": program} if program is not None else {}),
    )
    if split:
        dev_y = y.device() if hasattr(y, "device") else None
        y = ttnn.all_gather(
            y,
            dim=3,
            memory_config=mc or ttnn.DRAM_MEMORY_CONFIG,
            **_ccl_kwargs(
                ttnn,
                op="all_gather",
                n_chips=(chips(dev_y) if dev_y is not None else 2),
                device=dev_y,
            ),
        )
    if residual is not None:
        z = ttnn.add(residual, y, memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(y)
        return z
    return y


DECODE_K_BLOCK = {"exact": 2, "fast": 8}  # K tiles a core takes per step, at most, in each mode


def decode_mode(value):
    """TENSIX_DECODE_PROGRAM: "exact" takes K in blocks of 2 tiles, as TT-NN's own program does for
    these matrices, so every output bit is the same; "fast" takes up to 8 (faster, in a different
    rounding order); "off" keeps TT-NN's program. Unset ("auto") is "exact" on Blackhole, where
    that equality was checked, and "off" elsewhere. "1" (the opt-in's first spelling) means
    "fast"; any other value is a ValueError."""
    value = (value or "auto").strip().lower()
    value = {"1": "fast", "0": "off"}.get(value, value)
    if value not in ("auto", "exact", "fast", "off"):
        raise ValueError(f"TENSIX_DECODE_PROGRAM={value!r}: use exact, fast or off")
    return value


DECODE_MODE = decode_mode(os.environ.get("TENSIX_DECODE_PROGRAM"))
DECODE_CORES = (32, 48)  # the cores one decode row's matrix is spread over (see decode_program)
DECODE_WIDE = 192  # output tiles above which a widening matrix keeps TT-NN's own program
_DECODE_PROGRAMS = {}


def decode_width(nt, cores=DECODE_CORES):
    """Output tiles per core for a decode row's matrix with nt output tiles: the widest split over
    32 to 48 cores that divides nt evenly, else the split over 32 cores (the last core partial)."""
    low, high = cores
    widths = range(-(-nt // high), -(-nt // low) + 1)
    return max((w for w in widths if nt % w == 0), default=-(-nt // low))


def decode_program(x, w, out_mc):
    """The program for one tile row of activations (a decode step) against an interleaved DRAM
    matrix that narrows the row or keeps its width (N <= K: attention output, MLP down) or widens
    it to at most DECODE_WIDE tiles (fused q/k/v of the smaller models): a 1D multicast of the
    row to 32-48 cores, each holding decode_width output tiles and reading K in blocks of
    DECODE_K_BLOCK[DECODE_MODE] tiles at most. TT-NN's default runs such a matrix on one core per
    output tile, each reading the whole K in blocks of 2 tiles. On a Blackhole p300c chip at HiFi4
    with fp32 accumulation, Qwen3-4B's MLP down projection (9728 x 2560, BFP4) takes 144 us in
    "exact" mode, bit for bit TT-NN's 189 us result, and 54 us in "fast" mode, whose different
    rounding order moved Qwen3-4B BFP4's KL from float32 transformers over 128 teacher-forced
    decode steps from 0.00082 to 0.00092 (and BFP8's from 0.00100 to 0.00098). Wider matrices
    (MLP gate and up, large fused q/k/v, LM heads) are as fast or faster with TT-NN's default.
    None (TT-NN's program) also for more rows, sharded operands or output, unaligned widths, an
    odd number of K tiles in "exact" mode, TENSIX_DECODE_PROGRAM=off, and by default off Blackhole."""
    import ttnn

    mode = DECODE_MODE
    if mode == "auto" and decode_planned():
        mode = "exact" if program_l1(x.device()).arch == "blackhole" else "off"
    elif mode == "auto":
        arch = getattr(x.device(), "arch", None)
        mode = "exact" if arch is not None and "blackhole" in str(arch()).lower() else "off"
    cap = DECODE_K_BLOCK.get(mode)
    if cap is None:
        return None
    rows = getattr(x, "padded_shape", None) or getattr(x, "shape", None)
    dims = tuple(getattr(w, "shape", ()))
    if rows is None or len(dims) < 2:
        return None
    rows = tuple(rows)  # ttnn.Shape takes no slices
    if math.prod(rows[:-1]) > TILE:
        return None
    k, n = dims[-2], dims[-1]
    if k % TILE or n % TILE or rows[-1] != k or (n > k and n > DECODE_WIDE * TILE):
        return None
    for mc in (x.memory_config(), w.memory_config(), out_mc):
        if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            return None
    if w.memory_config().buffer_type != ttnn.BufferType.DRAM:
        return None
    kt = k // TILE
    if mode == "exact" and kt % cap:
        return None  # bit-exactness was checked for K blocks of 2 only
    grid = worker_grid(x.device())
    key = (k, n, grid.x, grid.y, cap)
    if key not in _DECODE_PROGRAMS:
        nt = n // TILE
        width = decode_width(nt)
        cores = -(-nt // width)
        _DECODE_PROGRAMS[key] = (
            None
            if cores > grid.x * grid.y
            else ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, -(-cores // grid.x)),
                in0_block_w=max(b for b in range(1, cap + 1) if kt % b == 0),
                out_subblock_h=1,
                out_subblock_w=1,
                per_core_M=1,
                per_core_N=width,
                fuse_batch=True,
                fused_activation=None,
                mcast_in0=True,
            )
        )
    return _DECODE_PROGRAMS[key]


def fidelity_for(fmt, *, bfp4_lofi=False):
    """The matmul fidelity for a weight format: HiFi4 by default; LoFi only for bfp4 when
    bfp4_lofi is explicitly enabled (holding bfp8, bf16, norms, SDPA and routers at HiFi4)."""
    if fmt == "tq2":
        return os.environ.get("TENSIX_TERNARY_FIDELITY", "hifi2")
    if bfp4_lofi and fmt == "bfp4":
        return "lofi"
    return "hifi4"


class SwiGLU:
    """gate, up and down: down(silu(gate(x)) * up(x))."""

    _glu_act = 0

    def __init__(self, device, gate, up, down, fmts, *, interleaved=False, bfp4_lofi=False):
        from .device import chips

        self.fmts = fmts
        self.bfp4_lofi = bfp4_lofi
        self._glu_weight = None
        layout = {"interleaved": True} if interleaved else {}
        n_chips = chips(device)
        pad_tp = (
            n_chips > 1
            and not interleaved
            and kernels.enabled()
            and kernels.fast_linear_mod() is not None
            and fmts[0] == fmts[1]
            and gate.shape == up.shape
            and gate.shape[0] == down.shape[1]
            and gate.shape[0] % TILE == 0
            and gate.shape[1] % TILE == 0
            and gate.shape[0] % (TILE * n_chips) != 0
            and os.environ.get("TENSIX_MESH_FAST_LINEAR", "1") != "0"
            and os.environ.get("TENSIX_MESH_ROW_DOWN", "1") != "0"
        )
        if pad_tp:
            rem = gate.shape[0] % (TILE * n_chips)
            pad = (TILE * n_chips) - rem
            gate = torch.nn.functional.pad(gate, (0, 0, 0, pad))
            up = torch.nn.functional.pad(up, (0, 0, 0, pad))
            down = torch.nn.functional.pad(down, (0, pad, 0, 0))
        mesh_ok = n_chips == 1 or (
            gate.shape[0] % (TILE * n_chips) == 0
            and os.environ.get("TENSIX_MESH_FAST_LINEAR", "1") != "0"
        )
        if (
            kernels.enabled()
            and not interleaved
            and mesh_ok
            and fmts[0] == fmts[1]
            and gate.shape == up.shape
            and gate.shape[1] % TILE == 0
            and kernels.fast_linear_mod() is not None
        ):
            self._glu_weight = kernels.Weight.glu_fused(device, gate, up, fmts[0])
            self.gate = self.up = None
        else:
            self.gate = matrix(device, gate, fmts[0], **layout)
            self.up = matrix(device, up, fmts[1], **layout)
        if (
            self._glu_weight is not None
            and getattr(self._glu_weight, "mesh_split", False)
            and n_chips > 1
            and down.shape[1] % (TILE * n_chips) == 0
            and os.environ.get("TENSIX_MESH_ROW_DOWN", "1") != "0"
        ):
            self.down = kernels.Weight(device, down, fmts[2], interleaved=False, mesh_axis="row")
        else:
            self.down = matrix(device, down, fmts[2], **layout)

    def _fidelity(self, fmt):
        return fidelity_for(fmt, bfp4_lofi=True) if self.bfp4_lofi else fidelity_for(fmt)

    def can_call_local_row(self) -> bool:
        return (
            self._glu_weight is not None
            and getattr(self._glu_weight, "mesh_split", False)
            and isinstance(self.down, kernels.Weight)
            and getattr(self.down, "mesh_split", False)
            and getattr(self.down, "mesh_axis", "col") == "row"
        )

    def call_local(self, x, *, mc=None):
        """Run sharded GLU + local row-parallel down_proj (before all-reduce)."""
        import ttnn

        out_mc = mc or (ttnn.L1_MEMORY_CONFIG if x.shape[-2] <= TILE else ttnn.DRAM_MEMORY_CONFIG)
        a = self._glu_weight.call_glu(x, self._fidelity(self.fmts[0]), self._glu_act, out_mc)
        y_local = self.down(a, self._fidelity(self.fmts[2]), out_mc)
        ttnn.deallocate(a)
        return y_local

    @classmethod
    def ternary(cls, device, gate_ts, up_ts, down_ts, *, g=256, fmt="bfp2c", hadamard_block=1024):
        obj = cls.__new__(cls)
        obj.fmts = ["tq2", "tq2", "tq2"]
        obj.bfp4_lofi = False
        obj._glu_weight = None
        k_in = int(gate_ts[0].shape[1])
        k_mid = int(down_ts[0].shape[1])
        m_in = kernels.hadamard_ones_mask(device, k_in) if hadamard_block else None
        m_mid = kernels.hadamard_ones_mask(device, k_mid) if hadamard_block else None
        obj.gate = kernels.TernaryWeight(
            device, gate_ts[0], gate_ts[1], g=g, fmt=fmt, hadamard=m_in, fused_hadamard=False
        )
        obj.up = kernels.TernaryWeight(
            device, up_ts[0], up_ts[1], g=g, fmt=fmt, hadamard=m_in, fused_hadamard=False
        )
        obj.down = kernels.TernaryWeight(
            device, down_ts[0], down_ts[1], g=g, fmt=fmt, hadamard=m_mid, fused_hadamard=True
        )
        return obj

    def __call__(self, x, *, residual=None, mc=None, reduce=True, dense_out=False):
        import ttnn

        if isinstance(self.gate, kernels.TernaryWeight) and isinstance(
            self.up, kernels.TernaryWeight
        ):
            t2 = kernels.ternary_mod()
            fid = self._fidelity(self.fmts[0])
            out_mc = ttnn.L1_MEMORY_CONFIG if x.shape[-2] <= TILE else ttnn.DRAM_MEMORY_CONFIG
            if self.gate.hadamard is not None and not self.gate.fused_hadamard:
                xh = (
                    t2.hadamard(x, self.gate.hadamard, memory_config=ttnn.L1_MEMORY_CONFIG)
                    if x.shape[-2] == 1
                    else t2.rotate_rows(x, self.gate.hadamard)
                )
                g = self.gate(xh, fid, out_mc, pre_rotated=True)
                u = self.up(xh, fid, out_mc, pre_rotated=True)
                ttnn.deallocate(xh)
            else:
                g = self.gate(x, fid, out_mc)
                u = self.up(x, fid, out_mc)
            a = self._gated(g, u)
            ttnn.deallocate(g)
            ttnn.deallocate(u)
            kw = {"residual": residual} if residual is not None else {}
            y = linear(a, self.down, self._fidelity(self.fmts[2]), mc, **kw)
            ttnn.deallocate(a)
            return y

        if getattr(self, "_glu_weight", None) is not None:
            out_mc = ttnn.L1_MEMORY_CONFIG if x.shape[-2] <= TILE else ttnn.DRAM_MEMORY_CONFIG
            if getattr(self._glu_weight, "mesh_split", False):
                if getattr(self.down, "mesh_axis", "col") == "row":
                    a = self._glu_weight.call_glu(
                        x, self._fidelity(self.fmts[0]), self._glu_act, out_mc
                    )
                else:
                    from .device import chips

                    a_local = self._glu_weight.call_glu(
                        x, self._fidelity(self.fmts[0]), self._glu_act, out_mc
                    )
                    dev_a = a_local.device() if hasattr(a_local, "device") else None
                    a = ttnn.all_gather(
                        a_local,
                        dim=3,
                        memory_config=out_mc,
                        **_ccl_kwargs(
                            ttnn,
                            op="all_gather",
                            n_chips=(chips(dev_a) if dev_a is not None else 2),
                            device=dev_a,
                        ),
                    )
                    ttnn.deallocate(a_local)
            else:
                a = self._glu_weight.call_glu(
                    x, self._fidelity(self.fmts[0]), self._glu_act, out_mc
                )
            kw = {"residual": residual} if residual is not None else {}
            if not reduce:
                kw["reduce"] = False
            if dense_out:
                kw["dense_out"] = True
            y = linear(a, self.down, self._fidelity(self.fmts[2]), mc, **kw)
            ttnn.deallocate(a)
            return y
        if (
            isinstance(self.gate, kernels.Weight)
            and isinstance(self.up, kernels.Weight)
            and self.fmts[0] == self.fmts[1]
            and x.shape[-2] <= TILE
            and tuple(self.gate.t.padded_shape) == tuple(self.up.t.padded_shape)
            and str(self.gate.t.memory_config()) == str(self.up.t.memory_config())
            and self.gate.t.memory_config().buffer_type == ttnn.BufferType.DRAM
            and self.gate.t.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
        ):
            a = self.gate.glu(
                x,
                self.up,
                self._fidelity(self.fmts[0]),
                self._glu_act,
                ttnn.L1_MEMORY_CONFIG,
            )
            kw = {"residual": residual} if residual is not None else {}
            y = linear(a, self.down, self._fidelity(self.fmts[2]), **kw)
            ttnn.deallocate(a)
            return y
        g = linear(x, self.gate, self._fidelity(self.fmts[0]))
        u = linear(x, self.up, self._fidelity(self.fmts[1]))
        a = self._gated(g, u)
        ttnn.deallocate(g)
        ttnn.deallocate(u)
        kw = {"residual": residual} if residual is not None else {}
        y = linear(a, self.down, self._fidelity(self.fmts[2]), **kw)
        ttnn.deallocate(a)
        return y

    def _gated(self, g, u):
        import ttnn

        return ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])


class GeluTanhMLP(SwiGLU):
    """down(gelu(gate(x)) * up(x)) with GELU's tanh form (transformers' gelu_pytorch_tanh)."""

    _glu_act = 1

    def _gated(self, g, u):
        import ttnn

        a = gelu_tanh(g)
        out = ttnn.multiply(a, u)
        ttnn.deallocate(a)
        return out


def gelu_tanh(x, mc=None):
    """0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), as torch's gelu(approximate="tanh")."""
    import ttnn

    if mc is None:
        return ttnn.gelu(x, variant=ttnn.GeluVariant.Tanh)
    return ttnn.gelu(x, variant=ttnn.GeluVariant.Tanh, memory_config=mc)


def rows(t, n):
    """t [1, 1, *, C] viewed with n logical rows in its tiles (some ops return a partial tile's
    padding rows as logical ones; a residual add then needs both sides at n rows)."""
    import ttnn

    c = t.shape[-1]
    return ttnn.reshape(t, (1, 1, n, c), (1, 1, -(-n // TILE) * TILE, c))


def scale(x, multiplier):
    """Scale an activation on the device, releasing the input if a new tensor is needed."""
    if multiplier == 1.0:
        return x

    import ttnn

    out = ttnn.multiply(x, multiplier)
    ttnn.deallocate(x)
    return out
