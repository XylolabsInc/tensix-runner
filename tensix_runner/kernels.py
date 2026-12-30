# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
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
from functools import cache, partial
from pathlib import Path

from .device import decode_launcher, worker_grid

HEAD_ROWS = 8  # the head's rows a call (rows * k <= 64 per core, with k = 8)
FAST_HEAD_MAX_ROWS = 32  # single-tile FastDeviceHead processes 1..32 rows in one weight read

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

    _dense_launchers.cache_clear()
    _dense_launchers(root)
    _STATE.update(dr=dr, path=root)
    return True


def disable():
    """Restore the disabled kernel selector."""
    _STATE.update(dr=None, path=None)


def enabled():
    return _STATE["dr"] is not None


def require_batch_head():
    """Check the optional head's multi-row API before allocating model tensors."""
    message = (
        "max_users > 1 requires tensix-kernels FastDeviceHead API v2 or newer "
        "(multi-row LM head). Update the tensix-kernels checkout."
    )
    try:
        from lm_head_topk.fast_head import FastDeviceHead
    except ImportError as error:
        raise RuntimeError(message) from error
    if getattr(FastDeviceHead, "API_VERSION", 1) < 2:
        raise RuntimeError(message)


@cache
def _dense_launchers(root):
    return frozenset(
        name
        for name in ("fast_linear", "fast_rmsnorm")
        if (root / "dense_reader" / f"{name}.py").is_file()
    )


def decode_scope(device):
    """Resolve the kernel checkout's per-step budget binding at model load."""
    from contextlib import nullcontext

    if not enabled():
        return nullcontext
    dev = _STATE["dr"].dev
    return partial(dev.decode_l1, topology=dev.decode_topology(device))


def fast_linear_mod():
    """Return dense_reader.fast_linear when enabled and available, else None."""
    if (bound := decode_launcher("fast_linear")) is not None:
        return bound
    root = _STATE["path"]
    if root is None or "fast_linear" not in _dense_launchers(root):
        return None
    if os.environ.get("TENSIX_FAST_LINEAR", "1") == "0":
        return None
    from dense_reader import fast_linear

    return fast_linear


def fast_rmsnorm_mod():
    """Return dense_reader.fast_rmsnorm when enabled and available, else None."""
    if (bound := decode_launcher("fast_rmsnorm")) is not None:
        return bound
    root = _STATE["path"]
    if root is None or "fast_rmsnorm" not in _dense_launchers(root):
        return None
    if os.environ.get("TENSIX_FAST_RMSNORM", "1") == "0":
        return None
    from dense_reader import fast_rmsnorm

    return fast_rmsnorm


_BH_FAST_AUX = None
_HADAMARD_MASKS = {}


def ternary_mod():
    """Return ternary_matmul.t2 when kernels are enabled and available, else None."""
    root = _STATE["path"]
    if root is None or not (root / "ternary_matmul" / "t2.py").is_file():
        return None
    from ternary_matmul import t2

    return t2


def hadamard_ones_mask(device, width: int):
    """Cached identity (+1) Hadamard sign mask for offline-folded explicit-post ternary weights."""
    import torch

    key = (id(device), width)
    mask = _HADAMARD_MASKS.get(key)
    if mask is not None and hasattr(mask, "is_allocated") and not mask.is_allocated():
        mask = None
    if mask is None:
        t2 = ternary_mod()
        if t2 is None:
            raise RuntimeError("ternary_matmul.t2 requires --kernels / TENSIX_KERNELS")
        mask = _HADAMARD_MASKS[key] = t2.hadamard_signs(device, torch.ones(width))
    return mask


class TernaryWeight:
    """A ternary [out, in] weight packed in DRAM via ternary_matmul.t2 (bfp2c + group scales)."""

    def __init__(
        self,
        device,
        trits,
        scales,
        g: int = 256,
        *,
        fmt: str = "bfp2c",
        hadamard=None,
        fused_hadamard: bool = True,
        fidelity: str | None = None,
    ):
        t2 = ternary_mod()
        if t2 is None:
            raise RuntimeError(
                "TernaryWeight requires --kernels / TENSIX_KERNELS with ternary_matmul"
            )
        self.n, self.k = int(trits.shape[0]), int(trits.shape[1])
        self.g = int(g)
        self.fmt = fmt
        self.hadamard = hadamard
        self.fused_hadamard = bool(fused_hadamard)
        self.fidelity = fidelity
        factor = t2.HADAMARD_SCALE if hadamard is not None else 1.0
        self._w = t2.ternary_weight(device, trits, fmt=fmt)
        self._s = t2.group_scales(device, scales, factor=factor)
        self.t = self._w["t"]
        self._fast = None
        self.mesh_split = False
        self.mesh_axis = "none"

    def __call__(
        self,
        x,
        fidelity="hifi4",
        mc=None,
        *,
        pre_rotated=False,
        residual=None,
        residual2=None,
        dense_out=False,
    ):
        import ttnn

        t2 = ternary_mod()
        fid = self.fidelity or os.environ.get("TENSIX_TERNARY_FIDELITY", fidelity or "hifi2")
        had = None if (pre_rotated or not self.fused_hadamard) else self.hadamard
        out_mc = mc or ttnn.DRAM_MEMORY_CONFIG
        y = t2.linear(x, self._w, self._s, self.g, hadamard=had, memory_config=out_mc, fidelity=fid)
        if residual is not None:
            z = ttnn.add(residual, y, memory_config=out_mc)
            ttnn.deallocate(y)
            y = z
        if residual2 is not None:
            z = ttnn.add(residual2, y, memory_config=out_mc)
            ttnn.deallocate(y)
            return z
        return y


def bh_fast_aux_mod():
    """Return strata.bh_fast_aux when kernels are enabled and available, else None."""
    global _BH_FAST_AUX
    if not enabled():
        return None
    if _BH_FAST_AUX is None:
        try:
            from strata import bh_fast_aux as _mod

            _BH_FAST_AUX = _mod if hasattr(_mod, "reduce4") else False
        except ImportError:
            _BH_FAST_AUX = False
    return _BH_FAST_AUX or None


def attn_hpc(device, heads, kv_heads=0, head_dim=128, gate="none"):
    """Smallest heads_per_core >= 1 that fits attention_prep on device (bit-identical output)."""
    import math

    g = worker_grid(device)
    max_cores = g.x * g.y
    nt = max(1, head_dim // 32)
    ng = min(heads * nt, max(1, (heads * nt) // 8)) if gate != "none" else 0
    for hpc in (1, 2, 4, 8, 16, 32):
        need = math.ceil(heads / hpc) + (2 * math.ceil(kv_heads / hpc) if kv_heads else 0) + ng
        if need <= max_cores:
            return hpc
    return 32


def attn_col_split(device, heads, kv_heads=0, head_dim=128, *, rotary_dim=None, hpc=1, gate="none"):
    """Largest power-of-two col_split <= 8 dividing head column units that fits attention_prep."""
    import math

    nt = max(1, head_dim // 32)
    rt = nt if rotary_dim is None else max(0, rotary_dim // 32)
    units = (rt // 2) + (nt - rt)
    if units <= 1:
        return 1
    g = worker_grid(device)
    max_cores = g.x * g.y
    ng = min(heads * nt, max(1, (heads * nt) // 8)) if gate != "none" else 0

    def _groups(n):
        return sum(math.ceil(min(32, n - r) / hpc) for r in range(0, n, 32))

    base = _groups(heads) + (2 * _groups(kv_heads) if kv_heads else 0)
    for cs in (8, 4, 2, 1):
        if cs <= units and units % cs == 0 and nt % cs == 0 and base * cs + ng <= max_cores:
            return cs
    return 1


def where():
    """The tensix-kernels checkout in use, or None."""
    return _STATE["path"]


def summary():
    """One line for the load log: the kernel checkout and which of its packages the model loaded."""
    root = _STATE["path"]
    if root is None:
        return "KERNELS=ttnn (stock operations; --kernels PATH turns on tensix-kernels)"
    used = set()
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if file and Path(file).is_relative_to(root) and "." in name:
            used.add(name)
    return f"KERNELS={root} LOADED={','.join(sorted(used)) or 'none'}"


def pack_moe(device, gate_up, down, **kwargs):
    """Pack experts with at least one down output tile per worker."""
    from moe import moe8

    tiles = down.shape[-1] // moe8.TILE
    banks = min(tiles, moe8.resolve_banks(device))
    cpb = kwargs.pop("cores_per_bank", min(3, max(1, tiles // banks)))
    return moe8.pack(device, gate_up, down, banks=banks, cores_per_bank=cpb, **kwargs)


def _ready_tiles(fl, fmt, n_chips, w, up=None):
    """pack_weight's tiles arguments when w (and up) still are an export's own tiles (Export.get), at fmt
    and for one chip, and the tensix-kernels checkout takes them; else none, and the values are packed."""
    halves = (w,) if up is None else (w, up)
    ready = [getattr(t, "packed_tiles", (None, None, None)) for t in halves]
    if n_chips != 1 or any(f != fmt for f, _, _ in ready):
        return {}
    if any(t._version != v for t, (_, _, v) in zip(halves, ready, strict=True)):
        return {}  # edited in place since it was read
    if "tiles" not in inspect.signature(fl.pack_weight).parameters:
        return {}
    return dict(zip(("tiles", "glu_tiles"), (t for _, t, _ in ready), strict=False))


class Weight:
    """A PyTorch [out, in] matrix as a dense-reader weight [1, 1, in, out] at fmt, DRAM
    width-sharded by default (subblock-major fast_linear when available), or interleaved with the
    runner's exact packer."""

    def __init__(
        self, device, w, fmt, *, interleaved=False, fast=True, mesh_axis="col", replicate_mesh=False
    ):
        import ttnn

        from .device import chips

        self.n = w.shape[0]
        self._fast = None
        self.mesh_split = False
        self.mesh_axis = "none"
        if interleaved:
            from .weights import pack

            packed = ttnn.to_device(pack(w, fmt), device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self.t = ttnn.unsqueeze_to_4D(packed)
        else:
            dtype = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[fmt]
            fl = fast_linear_mod() if fast else None
            if fl is not None and w.ndim == 2 and w.shape[1] % 32 == 0:
                n_chips = 1 if mesh_axis == "none" and not replicate_mesh else chips(device)
                kw = (
                    {
                        "mesh_chips": n_chips,
                        **({"mesh_axis": mesh_axis} if mesh_axis != "col" else {}),
                    }
                    if n_chips > 1
                    else {}
                )
                self._fast = fl.pack_weight(
                    device, w, dtype, **kw, **_ready_tiles(fl, fmt, n_chips, w)
                )
                self.t = self._fast["w"]
                self.mesh_split = bool(self._fast.get("mesh_split", False))
                self.mesh_axis = self._fast.get("mesh_axis", "none")
            else:
                self.t, _ = _STATE["dr"].native_weight(device, w.float(), dtype)

    @classmethod
    def glu_fused(cls, device, gate, up, fmt):
        """Pack [gate | up] into one interleaved subblock-major fast_linear weight."""
        import ttnn

        fl = fast_linear_mod()
        if fl is None:
            raise RuntimeError("fast_linear is not available")
        dtype = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[fmt]
        from .device import chips

        n_chips = chips(device)
        kw = {"mesh_chips": n_chips} if n_chips > 1 else {}
        weight = cls.__new__(cls)
        weight.n = gate.shape[0]
        weight._fast = fl.pack_weight(
            device, gate, dtype, glu_up=up, **kw, **_ready_tiles(fl, fmt, n_chips, gate, up)
        )
        weight.t = weight._fast["w"]
        weight.mesh_split = bool(weight._fast.get("mesh_split", False))
        return weight

    @classmethod
    def from_tiles(cls, device, tiles, fmt, *, mesh_axis="col"):
        """Upload checked [in tiles, out tiles, tile bytes] in the fast linear layout."""
        import ttnn

        from .device import chips

        fl = fast_linear_mod()
        dtype = {"bfp4": ttnn.bfloat4_b, "bfp8": ttnn.bfloat8_b}[fmt]
        weight = cls.__new__(cls)
        weight.n = tiles.shape[1] * 32
        weight._fast = fl.pack_weight_tiles(
            device, tiles, dtype, mesh_chips=chips(device), mesh_axis=mesh_axis
        )
        weight.t = weight._fast["w"]
        weight.mesh_split = weight._fast["mesh_split"]
        weight.mesh_axis = weight._fast["mesh_axis"]
        return weight

    @classmethod
    def from_packed(cls, device, packed):
        """Upload a checked host TT-NN pack [in, out] in the dense reader's bank layout."""
        import ttnn
        from common.device import sharded_memcfg

        rows, cols = packed.shape
        weight = cls.__new__(cls)
        weight.n = cols
        weight._fast = None
        weight.t = ttnn.to_device(
            ttnn.reshape(packed, (1, 1, rows, cols)),
            device,
            memory_config=sharded_memcfg(device, rows, cols),
        )
        return weight

    def __call__(
        self, x, fidelity, mc, *, out32=False, residual=None, residual2=None, dense_out=False
    ):
        import ttnn

        fast = getattr(self, "_fast", None)
        if fast is not None:
            fl = fast_linear_mod()
            return fl.matmul(
                x,
                fast,
                residual=residual,
                residual2=residual2,
                fidelity=fidelity,
                memory_config=mc,
                out32=out32,
                dense_out=dense_out,
            )
        options = {"out32": True} if out32 else {}
        y = _STATE["dr"].matmul(x, self.t, None, fidelity=fidelity, memory_config=mc, **options)
        if y.shape[-1] != self.n:  # padding columns of a bank count that does not divide out
            z = ttnn.slice(y, [0, 0, 0, 0], [1, 1, y.shape[-2], self.n], memory_config=mc)
            ttnn.deallocate(y)
            y = z
        return y

    def call_glu(self, x, fidelity, act, mc, *, scale_tensor=None, scale_col=0):
        fast = getattr(self, "_fast", None)
        if fast is None or not fast.get("glu"):
            raise RuntimeError("call_glu requires a glu_fused Weight")
        fl = fast_linear_mod()
        kw = (
            {"scale_tensor": scale_tensor, "scale_col": scale_col}
            if scale_tensor is not None
            else {}
        )
        return fl.matmul(x, fast, fidelity=fidelity, glu_act=act, memory_config=mc, **kw)

    def can_relu2(self, x):
        return (
            getattr(self, "_fast", None) is not None
            and not self._fast.get("glu")
            and x.shape[-2] == 1
        )

    def call_relu2(self, x, fidelity, mc):
        fl = fast_linear_mod()
        return fl.matmul(x, self._fast, fidelity=fidelity, glu_act=2, memory_config=mc)

    def glu(self, x, up, fidelity, act, mc):
        import ttnn

        y = _STATE["dr"].matmul(
            x,
            self.t,
            None,
            w_up=up.t,
            glu=True,
            glu_act=act,
            fidelity=fidelity,
            memory_config=mc,
        )
        if y.shape[-1] != self.n:
            z = ttnn.slice(y, [0, 0, 0, 0], [1, 1, y.shape[-2], self.n], memory_config=mc)
            ttnn.deallocate(y)
            y = z
        return y

    def can_residual(self, x, res):
        import ttnn

        fast = getattr(self, "_fast", None)
        if fast is not None:
            return (
                not fast.get("glu", False)
                and not getattr(self, "mesh_split", False)
                and res.dtype == ttnn.bfloat16
                and res.layout == ttnn.TILE_LAYOUT
                and res.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
                and tuple(res.shape)[-2:] == (x.shape[-2], self.n)
            )
        return (
            self.t.shape[-1] == self.n
            and res.dtype == ttnn.bfloat16
            and res.layout == ttnn.TILE_LAYOUT
            and res.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
            and tuple(res.shape)[-2:] == (x.shape[-2], self.n)
        )

    def can_residual2(self, x, res, res2):
        fast = getattr(self, "_fast", None)
        return (
            fast is not None
            and x.shape[-2] == 1
            and fast.get("sbw", 8) <= 7
            and self.can_residual(x, res)
            and self.can_residual(x, res2)
        )

    def residual(self, x, res, fidelity, mc, *, residual2=None):
        fast = getattr(self, "_fast", None)
        if fast is not None:
            fl = fast_linear_mod()
            kw = {"residual2": residual2} if residual2 is not None else {}
            return fl.matmul(x, fast, fidelity=fidelity, residual=res, memory_config=mc, **kw)
        return _STATE["dr"].matmul(
            x,
            self.t,
            None,
            residual=res,
            fidelity=fidelity,
            memory_config=mc,
        )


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

    def pick_device(self, h, rows=1):
        """Run the device top-k scan + exact rescore into the persistent pick tensor (trace-safe)."""
        if rows > HEAD_ROWS:
            raise ValueError(f"{rows} rows: the head takes at most {HEAD_ROWS} rows a call")
        self.head.logits_topk(h, rows)
        return self.head.picks[rows]

    def read_pick(self, pick_t, rows=1):
        """Read chosen token ids from a pick_device() output tensor."""
        from lm_head_topk import head_pick

        return [int(t) for t in head_pick.tokens(pick_t, rows)[0]]

    def __call__(self, h, rows):
        """The ids of h's first rows (h normed, [1, 1, >= rows, dim] bf16 TILE), up to HEAD_ROWS."""
        if rows > HEAD_ROWS:
            raise ValueError(f"{rows} rows: the head takes at most {HEAD_ROWS} rows a call")
        return [int(t) for t in self.head(h, rows)]


class FastHead:
    """Single-dispatch BFP4/BFP8 top-k scan + exact BF16/FP32 rescore via lm_head_topk.fast_head.

    Processes 1..32 rows in one DRAM weight pass (one lmhead_topk_op + one head_pick.pick)."""

    def __init__(
        self, device, w, table=None, fmt="bfp4", *, rescore=True, batch=False, bfp4_scan=None
    ):
        import torch
        import ttnn
        from lm_head_topk.fast_head import FastDeviceHead

        vocab, dim = w.shape
        if dim % 32 != 0:
            raise ValueError(f"FastHead requires dim % 32 == 0, got {dim}")
        self.vocab = vocab
        self.dim = dim
        self.fmt = fmt
        self.batch = batch
        g = device.compute_with_storage_grid_size()
        dg = device.dram_grid_size()
        workers = g.x * g.y
        banks = max(1, dg.x * dg.y)
        ring, share = 2, 0.50
        if batch:
            from . import ops

            try:
                from common import device as dev_mod
            except ImportError:
                pass
            else:
                banks = dev_mod.resolve_banks(device, None, None)
            # The pack has a multiple of six subblocks per bank.
            cpb = next(v for v in (6, 3, 2, 1) if v * banks <= workers)
            widths = (9, 8, 6, 5, 4, 3, 2, 1)
            if ops._is_blackhole(device):
                ring = 3 if dim <= 8192 else 2
                share = 0.60
        else:
            cpb = min(6, max(2, workers // banks))
            widths = (2, 3, 4, 5, 6, 8, 9, 1)
        kw = next(v for v in widths if (dim // 32) % v == 0)
        if bfp4_scan is None:
            bfp4_scan = rescore and os.environ.get("TENSIX_FAST_HEAD_BFP4_SCAN", "1") != "0"
        scan_dtype = ttnn.bfloat4_b if (bfp4_scan or fmt == "bfp4") else ttnn.bfloat8_b
        scan_fid = "lofi" if scan_dtype == ttnn.bfloat4_b else "hifi4"
        self.head = FastDeviceHead(
            device,
            w.to(torch.bfloat16),
            rows=table,
            logits="float32",
            top=16,
            device_pick=True,
            rescore=rescore,
            cpb=cpb,
            kw=kw,
            ring=ring,
            share=share,
            xrows=2,
            dtype=scan_dtype,
            fidelity=scan_fid,
        )
        self.n_chips = int(getattr(self.head, "n_chips", 1))

    def pick_device(self, h, rows=1):
        """Run single-dispatch multi-row top-k scan + exact rescore into the persistent pick tensor."""
        if type(rows) is not int or not 1 <= rows <= FAST_HEAD_MAX_ROWS:
            raise ValueError(
                f"FastHead.pick_device supports 1..{FAST_HEAD_MAX_ROWS} rows, got {rows!r}"
            )
        self.head.logits_topk(h, rows)
        return self.head.picks[rows]

    def read_pick(self, pick_t, rows=1):
        if hasattr(self.head, "read_pick"):
            return self.head.read_pick(pick_t, rows)
        from lm_head_topk import head_pick

        return [int(t) for t in head_pick.tokens(pick_t, rows)[0]]

    def __call__(self, h, rows):
        if type(rows) is not int or rows < 1:
            raise ValueError(f"FastHead requires rows >= 1, got {rows!r}")
        step = FAST_HEAD_MAX_ROWS if self.batch else 1
        if rows <= step:
            return [int(t) for t in self.head(h, rows)]
        import ttnn

        out = []
        for r0 in range(0, rows, step):
            cnt = min(step, rows - r0)
            chunk = ttnn.slice(h, [0, 0, r0, 0], [1, 1, r0 + cnt, self.dim])
            out.extend(int(t) for t in self.head(chunk, cnt))
            ttnn.deallocate(chunk)
        return out
