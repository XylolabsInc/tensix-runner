# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""The optional tensix-kernels path: the dense reader (a weight-streaming matmul launched through
ttnn.generic_op) for the model's matrices.

Off unless enabled: `--kernels PATH` on the command line or `TENSIX_KERNELS=PATH` in the
environment, PATH a checkout of https://github.com/XylolabsInc/tensix-kernels. Without it every
matrix is a ttnn tensor and ttnn.linear runs it.

With it, each matrix is stored once, DRAM width-sharded over the device's banks, and the dense
reader runs it for decode and prefill (prefill in its row slices). The values are the export's: a
matrix on its BFP grid is packed without moving a value. The LM head uses lm_head_topk's device head and picks the final token on the device. On ttsim's Blackhole the dense
reader at HiFi4 gives ttnn.linear's output at HiFi4 bit for bit at 1 and 32 rows; on the Wormhole
it accumulates in fp32 where ttnn.linear here accumulates in bf16, so it is the closer of the two."""

import inspect
import os
import sys
from pathlib import Path

HEAD_ROWS = 8  # the head's rows a call (rows * k <= 64 per core, with k = 8)

_STATE = {"dr": None, "path": None}


def bf16_order_key(bits):
    """Map a 16-bit BF16 pattern to a monotonic uint16 order key (-0.0 -> +0.0, NaN -> 0xFFFF)."""
    b = bits & 0xFFFF
    if b == 0x8000:
        b = 0x0000
    elif (b & 0x7F80) == 0x7F80 and (b & 0x007F) != 0:
        b = 0x7FFF
    flip = 0xFFFF if (b >> 15) else 0x8000
    return (b ^ flip) & 0xFFFF


def swar_row_may_exceed(words, floor):
    """Branchless 2-lane SWAR whole-row pre-filter over packed BF16 uint32 words.

    Returns False only when no BF16 lane in words can map to an order key strictly above floor
    (0..0xFFFF), including -0.0, +0.0, +/-inf and +/-NaN.
    """
    if not 0 <= floor <= 0xFFFF:
        raise ValueError(f"SWAR floor {floor!r} is outside 0..0xFFFF")
    acc = 0
    if floor >= 0x8000:
        c2 = (0x7FFF - (floor - 0x8000)) * 0x00010001
        for w in words:
            w &= 0xFFFFFFFF
            mag = w & 0x7FFF7FFF
            nan_bits = mag + 0x007F007F
            acc |= (((mag + c2) & (~w & 0xFFFFFFFF)) | nan_bits) & 0xFFFFFFFF
    else:
        c3 = min(floor + 1, 0x7FFF) * 0x00010001
        for w in words:
            w &= 0xFFFFFFFF
            mag = w & 0x7FFF7FFF
            nan_bits = mag + 0x007F007F
            acc |= ((~(w & (mag + c3)) & 0xFFFFFFFF) | nan_bits) & 0xFFFFFFFF
    return bool(acc & 0x80008000)


def supports_topk_swar():
    """Whether the loaded tensix-kernels dense_reader accepts topk_swar."""
    dr = _STATE["dr"]
    if dr is None:
        return False
    if hasattr(dr, "TOPK_SWAR"):
        return True
    try:
        return "topk_swar" in inspect.signature(dr.matmul).parameters
    except (TypeError, ValueError):
        return False


def flung_ops():
    """Return (flung_kv_write, flung_swiglu_split, flung_mod_split6) when tensix-kernels provides flung."""
    root = _STATE["path"]
    if root is None or not (root / "flung" / "ops.py").is_file():
        return None
    from flung import ops as flung_k

    return (
        flung_k.flung_kv_write,
        flung_k.flung_swiglu_split,
        flung_k.flung_mod_split6,
    )


def enable(path=None):
    """Load the dense reader from a tensix-kernels checkout (path, else TENSIX_KERNELS). Returns
    whether the kernels are on."""
    path = path or os.environ.get("TENSIX_KERNELS")
    if not path:
        return False
    root = Path(path).expanduser().resolve()
    if not (root / "dense_reader" / "linear.py").exists():
        raise FileNotFoundError(
            f"{root}: not a tensix-kernels checkout (no dense_reader/linear.py)"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    gdn_dir = root / "gated_delta"
    if gdn_dir.is_dir() and str(gdn_dir) not in sys.path:
        sys.path.insert(0, str(gdn_dir))
    from dense_reader import linear as dr

    _STATE.update(dr=dr, path=root)
    return True


def disable():
    """Restore the disabled kernel selector."""
    _STATE.update(dr=None, path=None)


def enabled():
    return _STATE["dr"] is not None


def where():
    """The tensix-kernels checkout in use, or None."""
    return _STATE["path"]


def pack_moe(device, gate_up, down, **kwargs):
    """Pack experts with at least one down output tile per worker."""
    from moe import moe8

    tiles = down.shape[-1] // moe8.TILE
    banks = min(tiles, moe8.resolve_banks(device))
    return moe8.pack(
        device, gate_up, down, banks=banks, cores_per_bank=min(3, tiles // banks), **kwargs
    )


class Weight:
    """A PyTorch [out, in] matrix as a dense-reader weight [1, 1, in, out] at fmt, DRAM
    width-sharded by default, or interleaved with the runner's exact packer."""

    def __init__(self, device, w, fmt, *, interleaved=False):
        import ttnn

        self.n = w.shape[0]
        if interleaved:
            from .weights import pack

            packed = ttnn.to_device(pack(w, fmt), device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self.t = ttnn.unsqueeze_to_4D(packed)
        else:
            dtype = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[fmt]
            self.t, _ = _STATE["dr"].native_weight(device, w.float(), dtype)

    @classmethod
    def from_packed(cls, device, packed):
        """Upload a checked host TT-NN pack [in, out] in the dense reader's bank layout."""
        import ttnn
        from common.device import sharded_memcfg

        rows, cols = packed.shape
        weight = cls.__new__(cls)
        weight.n = cols
        weight.t = ttnn.to_device(
            ttnn.reshape(packed, (1, 1, rows, cols)),
            device,
            memory_config=sharded_memcfg(device, rows, cols),
        )
        return weight

    def __call__(self, x, fidelity, mc, *, out32=False):
        import ttnn

        options = {"out32": True} if out32 else {}
        y = _STATE["dr"].matmul(x, self.t, None, fidelity=fidelity, memory_config=mc, **options)
        if y.shape[-1] != self.n:  # padding columns of a bank count that does not divide out
            z = ttnn.slice(y, [0, 0, 0, 0], [1, 1, y.shape[-2], self.n], memory_config=mc)
            ttnn.deallocate(y)
            y = z
        return y


class Head:
    """lm_head_topk's DeviceHead over the export's head: the dense reader's top-k records over
    vocabulary blocks packed at fmt (each core's best 8 of each row), then on the
    device an exact rescore of each row's best 16 candidates (bf16 rows, float32 sums) and the
    pick, the lowest id on ties: the argmax of float32 logits. table: the head's rows already on
    the device in ttnn.embedding's layout (a tied embedding), else the head makes its own copy. Up
    to HEAD_ROWS (8) rows a call."""

    def __init__(
        self,
        device,
        w,
        table=None,
        chunks=16,
        fmt="bf16",
        *,
        pack_blocks=False,
        head_lofi=False,
        topk_swar=False,
    ):
        if head_lofi and fmt != "bfp4":
            raise ValueError(f"head_lofi requires fmt='bfp4', got {fmt!r}")
        import torch
        from lm_head_topk import lmhead

        self.fmt = fmt
        self.head_lofi = bool(head_lofi)
        self.topk_swar = bool(topk_swar and supports_topk_swar())
        vocab, dim = w.shape
        step = -(-vocab // (chunks * 32)) * 32  # vocabulary blocks of whole tiles
        padded = step * chunks
        if padded != vocab:  # pad rows: never candidates (valid)
            w = torch.cat([w, torch.zeros(padded - vocab, dim, dtype=w.dtype)])
            table = None  # the pick checks that a given table has every padded row
        kw = {}
        if self.head_lofi:
            kw["fidelity"] = "lofi"
        if self.topk_swar:
            kw["topk_swar"] = True
        if pack_blocks:
            import ttnn
            from dense_reader.linear import sharded_memcfg

            from .weights import dtype

            # One BF16 rescore table and one tiled copy in output blocks at the export format.
            table = ttnn.as_tensor(
                w,
                device=device,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            mc = sharded_memcfg(device, dim, step)
            block_dtype = dtype(fmt)
            blocks = []
            for block in w.split(step):
                packed = ttnn.as_tensor(
                    block.T.contiguous().reshape(1, 1, dim, step),
                    device=device,
                    dtype=block_dtype,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=mc,
                )
                blocks.append((packed, None))
            kw["blocks"] = blocks
        self.head = lmhead.DeviceHead(
            device,
            w.to(torch.bfloat16),
            fmt=fmt,
            chunks=chunks,
            k=8,  # rows * k <= 64 per core: HEAD_ROWS rows a call (k=4 stops ttsim, b2f72be)
            top=16,
            logits="float32",
            device_pick=True,
            rows=table,
            valid=vocab if padded != vocab else None,
            **kw,
        )
        if self.head_lofi:
            import ttnn

            blocks = getattr(self.head, "blocks", ())
            if not blocks or any(
                blk.dtype != ttnn.bfloat4_b or scale is not None for blk, scale in blocks
            ):
                raise ValueError("head_lofi requires unscaled bfloat4_b vocabulary scan blocks")

    def __call__(self, h, rows):
        """The ids of h's first rows (h normed, [1, 1, >= rows, dim] bf16 TILE), up to HEAD_ROWS."""
        if rows > HEAD_ROWS:
            raise ValueError(f"{rows} rows: the head takes at most {HEAD_ROWS} rows a call")
        return [int(t) for t in self.head(h, rows)]
