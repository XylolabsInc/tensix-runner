# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Read `tensix_pack.json` tile records for every model family and decode them to the bf16 grid.

A packed export lists some matrices (2-D, or 3-D with one matrix per expert) as U8 tile records:
32x32 tiles in row-major tile order, each cut into four 16x16 faces, with 64 shared exponents
followed by one byte (bfp8) or nibble (bfp4) per value. `read_records` validates the directory and
the shard headers before anything is read; `decode` restores one tensor to exactly the bf16 values
and stored shape the unpacked export holds and checks its `bf16_sha256`. An export without
`tensix_pack.json` never reaches this module: `export.py` imports it only when that file
exists."""

import hashlib
import json
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

PACK = "tensix_pack.json"
FORMAT = "tensix-bfp-tiles"
TILE, FACE = 32, 16
BITS = {"bfp4": 3, "bfp8": 7}
TILE_BYTES = {"bfp4": 64 + 512, "bfp8": 64 + 1024}
ORIENTATIONS = ("transposed", "as_stored")
BAND_VALUES = 1 << 22  # values decoded at once: about 100 MiB of float32 intermediates
_HEADER_LIMIT = 1 << 28


def _error(message):
    from .export import ExportError

    return ExportError(message)


def _unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise _error(f"{PACK}: duplicate key {key!r}")
        out[key] = value
    return out


def _plain_int(value):
    return type(value) is int


def _ints(value, want):
    """Whether value is exactly the list of plain ints `want` (no floats or booleans)."""
    return (
        isinstance(value, list)
        and len(value) == len(want)
        and all(_plain_int(v) and v == w for v, w in zip(value, want, strict=True))
    )


def expected(name, rec):
    """The validated geometry of a record: (matrix shape [r, c], tiles, stored U8 shape)."""
    if not isinstance(rec, dict):
        raise _error(f"{name}: invalid packed matrix record")
    fmt, orient, shape = rec.get("format"), rec.get("orientation"), rec.get("stored_shape")
    if fmt not in BITS:
        raise _error(f"{name}: packed format {fmt!r} is neither bfp4 nor bfp8")
    if orient not in ORIENTATIONS:
        raise _error(f"{name}: packed orientation {orient!r} is neither transposed nor as_stored")
    if (
        not isinstance(shape, list)
        or len(shape) not in (2, 3)
        or any(not _plain_int(n) or n <= 0 for n in shape)
    ):
        raise _error(f"{name}: invalid packed stored_shape {shape!r}")
    r, c = shape[-2:] if orient == "as_stored" else shape[:-3:-1]
    if r % TILE or c % TILE:
        raise _error(f"{name}: packed matrix {[r, c]} is not a multiple of {TILE} on both axes")
    tiles = [r // TILE, c // TILE]
    stored = [tiles[0] * tiles[1], TILE_BYTES[fmt]]
    if len(shape) == 3:
        stored = [shape[0], *stored]
    if not _ints(rec.get("packed_shape"), [r, c]) or not _ints(rec.get("tiles"), tiles):
        raise _error(f"{name}: packed_shape or tiles disagree with stored_shape")
    nbytes = rec.get("bytes")
    if not _plain_int(nbytes) or nbytes != torch.Size(stored).numel():
        raise _error(f"{name}: packed byte length disagrees with the tile count")
    if not re.fullmatch(r"[0-9a-f]{64}", str(rec.get("bf16_sha256"))):
        raise _error(f"{name}: bf16_sha256 must be 64 lowercase hex digits")
    return [r, c], tiles, stored


def _header(path):
    """{tensor name: (dtype, shape)} of one safetensors file, read from its header alone."""
    try:
        with open(path, "rb") as f:
            raw = f.read(8)
            (size,) = struct.unpack("<Q", raw)
            if size > _HEADER_LIMIT:
                raise _error(f"{path}: implausible safetensors header")
            header = json.loads(f.read(size))
    except (OSError, struct.error, ValueError) as e:
        raise _error(f"{path}: unreadable safetensors header: {e}") from e
    if not isinstance(header, dict):
        raise _error(f"{path}: invalid safetensors header")
    return {
        k: (v.get("dtype"), v.get("shape"))
        for k, v in header.items()
        if k != "__metadata__" and isinstance(v, dict)
    }


def read_records(root, weight_map):
    """The validated `tensix_pack.json` records of an export directory, or None when it has none.

    Every listed tensor must be indexed, stored as U8 with exactly the tile shape its record
    implies, and no other tensor may be U8."""
    root = Path(root)
    file = root / PACK
    if not file.exists():
        return None
    try:
        metadata = json.loads(file.read_bytes(), object_pairs_hook=_unique)
    except (OSError, ValueError) as e:
        raise _error(f"{file}: unreadable tile directory: {e}") from e
    if (
        not isinstance(metadata, dict)
        or metadata.get("format") != FORMAT
        or not _plain_int(metadata.get("format_version"))
        or metadata.get("format_version") != 1
        or not _ints(metadata.get("tile"), [TILE, TILE])
        or not _ints(metadata.get("face"), [FACE, FACE])
    ):
        raise _error(f"{file}: unsupported tile format")
    records = metadata.get("tensors")
    if not isinstance(records, dict) or records.keys() - weight_map.keys():
        raise _error(f"{file}: invalid packed tensor directory")
    for shard in set(weight_map.values()):  # an index is untrusted input
        if (
            not isinstance(shard, str)
            or Path(shard).name != shard
            or shard in (".", "..")
            or "\\" in shard
            or not shard.endswith(".safetensors")
        ):
            raise _error(f"{file}: shard {shard!r} is not a file name beside it")
    geometry = {name: expected(name, rec) for name, rec in records.items()}
    seen = set()
    for shard in sorted(set(weight_map.values())):
        for name, (dtype, shape) in _header(root / shard).items():
            if weight_map.get(name) != shard:
                continue
            if name in records:
                seen.add(name)
                if dtype != "U8" or shape != geometry[name][2]:
                    raise _error(
                        f"{name}: packed tensor is {dtype} {shape}, the record needs U8 "
                        f"{geometry[name][2]}"
                    )
            elif dtype == "U8":
                raise _error(f"{name}: a U8 tensor that {PACK} does not list")
    if seen != records.keys():
        raise _error(f"{file}: listed tensors missing from their shards")
    return records


def _pow2(power):
    """2^power as exact float32 for integer tensors in [-126, 127], built from the exponent bits."""
    return ((power + 127).to(torch.int32) << 23).view(torch.float32)


_LUTS = {}


def _lut(fmt):
    lut = _LUTS.get(fmt)
    if lut is None:
        k = BITS[fmt]
        n_codes = 1 << (k + 1)
        exps = torch.arange(256, dtype=torch.int32).unsqueeze(1)
        codes = torch.arange(n_codes, dtype=torch.int32).unsqueeze(0)
        mag = (codes & ((1 << k) - 1)).float()
        power = exps - (127 + k - 1)
        low = power.clamp(min=-126)
        vals = mag * _pow2(low) * _pow2(power - low)
        vals = torch.where(((codes >> k) == 1) & (mag != 0), -vals, vals)
        lut = vals.to(torch.bfloat16).reshape(-1).contiguous()
        _LUTS[fmt] = lut
    return lut


def _matrix(tiles, fmt, shape):
    """Packed tiles [n_tiles, tile_bytes] of a [r, c] block, row-major tile order, to bf16 [r, c]."""
    r, c = shape
    k = BITS[fmt]
    count = tiles.shape[0]
    exponents = tiles[:, :64].reshape(count, 4, FACE, 1).to(torch.int32)
    body = tiles[:, 64:]
    if fmt == "bfp4":
        body = torch.stack((body & 15, body >> 4), dim=-1)
    codes = body.reshape(count, 4, FACE, FACE).to(torch.int32)
    idx = ((exponents << (k + 1)) | codes).reshape(-1)
    faces = _lut(fmt).index_select(0, idx).reshape(r // TILE, c // TILE, 2, 2, FACE, FACE)
    return faces.permute(0, 2, 4, 1, 3, 5).reshape(r, c)


def _bytes(tensor):
    return memoryview(tensor.reshape(-1).view(torch.uint8).numpy())


def _check_source(name, src, rec):
    """The record's geometry, once the stored tensor (a torch tensor or a safetensors slice) is
    U8 of exactly the tile shape the record implies."""
    shape, tiles, stored = expected(name, rec)
    if isinstance(src, torch.Tensor):
        dtype, actual = ("U8" if src.dtype == torch.uint8 else str(src.dtype)), list(src.shape)
    else:
        dtype, actual = src.get_dtype(), list(src.get_shape())
    if dtype != "U8" or actual != stored:
        raise _error(f"{name}: packed bytes and record disagree")
    return shape, tiles


def _tiles(src, expert, start, stop):
    """Tile bytes [stop - start, tile_bytes] of one matrix, read from the source alone."""
    if expert is None:
        return src[start:stop]
    return src[expert : expert + 1, start:stop][0]


def _block(src, expert, rec, rows, cols):
    """The bf16 block of tile rows `rows` and tile columns `cols` (ranges) of one packed matrix,
    in packed orientation; only those tiles are read and decoded."""
    per_row = rec["tiles"][1]
    if cols.start == 0 and cols.stop == per_row:
        tiles = _tiles(src, expert, rows.start * per_row, rows.stop * per_row)
    else:
        tiles = torch.cat(
            [_tiles(src, expert, t * per_row + cols.start, t * per_row + cols.stop) for t in rows]
        )
    return _matrix(tiles, rec["format"], [len(rows) * TILE, len(cols) * TILE])


def _fill(out, src, expert, rec):
    """Decode one packed matrix into `out`, its stored-orientation bf16 [r, c] destination, one band
    of at most BAND_VALUES values at a time."""
    n_rows, per_row = rec["tiles"]
    step = max(1, BAND_VALUES // (TILE * TILE * per_row))
    for t0 in range(0, n_rows, step):
        t1 = min(n_rows, t0 + step)
        band = _block(src, expert, rec, range(t0, t1), range(per_row))
        if rec["orientation"] == "transposed":
            out[:, t0 * TILE : t1 * TILE] = band.T
        else:
            out[t0 * TILE : t1 * TILE] = band


def _matrices(name, src, rec, out=None):
    """Each stored-orientation bf16 matrix of a packed tensor, decoded in bands into `out` (the
    whole preallocated tensor) or into one reused buffer when `out` is None."""
    stored = rec["stored_shape"]
    count = stored[0] if len(stored) == 3 else None
    buffer = None
    for e in range(count or 1):
        if out is not None:
            dest = out[e] if count is not None else out
        else:
            if buffer is None:
                buffer = torch.empty(stored[-2:], dtype=torch.bfloat16)
            dest = buffer
        _fill(dest, src, e if count is not None else None, rec)
        yield dest


@lru_cache(maxsize=2)
def _stored_lut(fmt):
    bits = _lut(fmt).view(torch.int16).numpy().view(np.uint16)
    if fmt == "bfp4":
        byte = np.arange(1 << 16)
        low, high = (bits[(byte >> 8 << 4) | (byte >> s & 15)] for s in (0, 4))
        bits = np.stack([low, high], axis=-1).view(np.uint32)[:, 0]
    return bits


def _stored_matrices(src, rec):
    """Decode transposed tiles directly to the stored-order bf16 bytes for hashing."""
    fmt, (r, c) = rec["format"], rec["tiles"]
    bits = _stored_lut(fmt)

    def one(tiles):
        exponents = tiles[:, :, :64].reshape(r, c, 2, 2, FACE, 1).astype(np.uint16) << 8
        codes = tiles[:, :, 64:].reshape(r, c, 2, 2, FACE, -1)
        # [tile row, tile column, face row, face column, row, column] to stored [column, row]
        values = bits[exponents | codes].view(np.uint16)
        return np.ascontiguousarray(values.transpose(1, 3, 5, 0, 2, 4)).data.cast("B")

    if len(rec["stored_shape"]) == 2:
        part = src if isinstance(src, torch.Tensor) else src[:]
        yield one(part.numpy().reshape(r, c, TILE_BYTES[fmt]))
        return
    count = rec["stored_shape"][0]
    workers = min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(workers) as pool:
        for a in range(0, count, 2 * workers):
            part = src[a : a + 2 * workers]
            yield from pool.map(one, part.numpy().reshape(-1, r, c, TILE_BYTES[fmt]))


def verify(name, src, rec):
    """Check a packed tensor against `bf16_sha256`, holding a few decoded matrices at a time."""
    _check_source(name, src, rec)
    digest = hashlib.sha256()
    if rec["orientation"] == "transposed":
        for matrix in _stored_matrices(src, rec):
            digest.update(matrix)
    else:
        for matrix in _matrices(name, src, rec):
            digest.update(_bytes(matrix))
    if digest.hexdigest() != rec["bf16_sha256"]:
        raise _error(f"{name}: decoded values differ from bf16_sha256")


def decode(name, src, rec, check=True):
    """The bf16 tensor, in the record's stored_shape, of a packed tensor (a U8 torch tensor or a
    safetensors slice of one). It is decoded in bands of tile rows into one preallocated output,
    hashed one matrix at a time, and checked against `bf16_sha256` unless `check` is False."""
    _check_source(name, src, rec)
    out = torch.empty(rec["stored_shape"], dtype=torch.bfloat16)
    digest = hashlib.sha256()
    for matrix in _matrices(name, src, rec, out):
        if check:
            digest.update(_bytes(matrix))
    if check and digest.hexdigest() != rec["bf16_sha256"]:
        raise _error(f"{name}: decoded values differ from bf16_sha256")
    return out


def _axis(index, n):
    """(first, stop) of the values an int or a positive-step slice takes on an axis of n, and the
    index relative to `first`; None for any other index."""
    if _plain_int(index):
        if not -n <= index < n:
            raise IndexError(f"index {index} is out of bounds for an axis of size {n}")
        first = index % n
        return first, first + 1, 0
    if isinstance(index, slice):
        values = range(*index.indices(n))
        if values.step <= 0 or not values:
            return None
        first, stop = values[0], values[-1] + 1
        return first, stop, slice(0, stop - first, values.step)
    return None


def _shift(index, offset):
    if isinstance(index, int):
        return index + offset
    return slice(index.start + offset, index.stop + offset, index.step)


class PackedPart:
    """A packed tensor read like a safetensors slice: its stored shape and dtype are known without
    decoding, and an index of ints and positive-step slices reads and decodes only the tiles it
    covers (one expert of a 3-D tensor, a band of rows or columns), after the whole tensor's hash
    was checked once. Each read returns a new contiguous tensor."""

    def __init__(self, ex, name):
        self.ex, self.name = ex, name

    def get_shape(self):
        return list(self.ex.records[self.name]["stored_shape"])

    def get_dtype(self):
        return "BF16"

    def __getitem__(self, index):
        rec = self.ex.records[self.name]
        stored = rec["stored_shape"]
        index = index if isinstance(index, tuple) else (index,)
        if len(index) > len(stored):
            raise IndexError(f"{self.name}: {len(index)} indices for {len(stored)} axes")
        index += (slice(None),) * (len(stored) - len(index))
        axes = [_axis(i, n) for i, n in zip(index, stored, strict=True)]
        if any(a is None for a in axes):  # anything else is read the way a tensor reads it
            return self.ex.get(self.name)[index].clone()
        self.ex.verified(self.name)
        src = self.ex.packed_source(self.name)
        rows, cols = axes[-2:]
        flip = rec["orientation"] == "transposed"
        p_rows, p_cols = (cols, rows) if flip else (rows, cols)
        tile_rows = range(p_rows[0] // TILE, -(-p_rows[1] // TILE))
        tile_cols = range(p_cols[0] // TILE, -(-p_cols[1] // TILE))
        r0 = (tile_cols if flip else tile_rows).start * TILE
        c0 = (tile_rows if flip else tile_cols).start * TILE
        local = tuple(_shift(i, first - at) for (first, _, i), at in ((rows, r0), (cols, c0)))

        def one(expert):
            block = _block(src, expert, rec, tile_rows, tile_cols)
            return (block.T if flip else block)[local]

        if len(stored) == 2:
            return one(None).clone()
        first, stop, i = axes[0]
        if isinstance(i, int):
            return one(first).clone()
        return torch.stack([one(e) for e in range(first, stop)[i]])
