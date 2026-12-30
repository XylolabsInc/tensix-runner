# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Nemotron-H (Nano 30B/4B, Lightning 30B) and Nemotron-H-Puzzle (Bolt-74B-A9B on 4 chips).

Supports:
- Uniform Nemotron-H exports (Nano 30B-A3B, Lightning 30B, dense Nano 4B) on 1-4 chips.
- Heterogeneous Nemotron-H-Puzzle exports (Bolt-74B-A9B) on four chips. Bolt ranks experts by
  sigmoid score plus bias and scales the selected weights by 5.0. It shards the expert
  intermediate width and replicates the latent projections.
"""

import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch

from .. import kernels, ops, weights
from ..device import chips, info
from ..export import expert_cache_dir
from ..kv import PagedKV
from .nemotron_h_export import ATTENTION, MAMBA, MLP, MOE, TILE, expert_proj
from .nemotron_h_prefill import PrefillCapacityError, PromptPrefill, load_kernels, supported_export
from .qwen3 import Qwen3

logger = logging.getLogger(__name__)

_DEFAULT_MAMBA_CHUNK_PREFILL = "1"


def _mamba_chunk_prefill_enabled():
    return os.environ.get("TENSIX_MAMBA_CHUNK_PREFILL", _DEFAULT_MAMBA_CHUNK_PREFILL) == "1"


def _tile(device, data, dtype, *, shard_dim=None):
    import ttnn

    kw = {
        "dtype": dtype,
        "layout": ttnn.TILE_LAYOUT,
        "device": device,
        "memory_config": ttnn.DRAM_MEMORY_CONFIG,
    }
    if shard_dim is not None:
        kw["mesh_mapper"] = ttnn.ShardTensorToMesh(device, dim=shard_dim)
    return ttnn.as_tensor(data.contiguous(), **kw)


def _local_linear(x, matrix, fmt, *, mc=None):
    """Call a column-sharded fast_linear Weight locally without all_gather."""
    import ttnn

    out_mc = mc or ttnn.DRAM_MEMORY_CONFIG
    y = matrix(x, ops.fidelity_for(fmt), out_mc)
    if y.shape[-2] != x.shape[-2]:
        y = ops.rows(y, x.shape[-2])
    if len(y.shape) == len(x.shape):
        return y
    return ttnn.reshape(y, (*tuple(x.shape)[:-1], y.shape[-1]))


def _rows(x, start, count):
    """Slice real token rows from a single-sequence tensor of any rank."""
    return x[..., start : start + count, :]


def _join(rows):
    import ttnn

    return rows[0] if len(rows) == 1 else ttnn.concat(rows, dim=-2)


def _linear(x, matrix, *, router=False, mc=None, residual=None, reduce=True, dense_out=False):
    """Run a dense or fast_linear packed weight with the selected backend, retaining logical rows."""
    import ttnn

    if isinstance(matrix, kernels.Weight):
        x4 = ttnn.unsqueeze_to_4D(x)
        out_mc = mc or ttnn.DRAM_MEMORY_CONFIG
        if router:
            y = matrix(x4, "hifi4", out_mc, out32=True)
            if getattr(matrix, "mesh_split", False):
                from ..device import chips

                dev_x = x4.device() if hasattr(x4, "device") else None
                n_c = chips(dev_x) if dev_x is not None else 2
                y_ag = ops.all_gather(
                    y,
                    dim=len(y.shape) - 1,
                    memory_config=out_mc,
                    **ops._ccl_kwargs(ttnn, op="all_gather", n_chips=n_c, device=dev_x),
                )
                ttnn.deallocate(y)
                y = y_ag
        else:
            y = ops.linear(
                x4, matrix, mc=out_mc, residual=residual, reduce=reduce, dense_out=dense_out
            )
        out_cols = matrix.n
    elif kernels.enabled():
        from dense_reader import linear

        if mc is not None:
            y = linear.matmul(
                ttnn.unsqueeze_to_4D(x),
                matrix,
                None,
                fidelity="hifi4",
                out32=router,
                memory_config=mc,
            )
        else:
            y = linear.matmul(ttnn.unsqueeze_to_4D(x), matrix, None, fidelity="hifi4", out32=router)
        if id(matrix) in ops._COLUMN_SPLIT:
            from ..device import chips

            dev_x = x.device() if hasattr(x, "device") else None
            n_c = chips(dev_x) if dev_x is not None else 2
            y_ag = ops.all_gather(
                y,
                dim=len(y.shape) - 1,
                memory_config=mc or ttnn.DRAM_MEMORY_CONFIG,
                **ops._ccl_kwargs(ttnn, op="all_gather", n_chips=n_c, device=dev_x),
            )
            ttnn.deallocate(y)
            y = y_ag
        if residual is not None:
            z = ttnn.add(residual, y, memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(y)
            y = z
        out_cols = y.shape[-1]
    elif router:
        y = ttnn.linear(x, matrix, dtype=ttnn.float32, compute_kernel_config=ops.compute_config())
        out_cols = matrix.shape[-1]
    else:
        y = ops.linear(x, matrix, mc=mc, residual=residual)
        out_cols = matrix.shape[-1]
    if dense_out:
        return y
    if y.shape[-2] != x.shape[-2]:
        y = ops.rows(y, x.shape[-2])
    if len(y.shape) == len(x.shape):
        return y
    return ttnn.reshape(y, (*tuple(x.shape)[:-1], out_cols))


class LayerWeights:
    """Read and pack each layer's matrices at its declared format, preserving output tiles."""

    def __init__(self, model, i):
        self.ex, self.device, self.i = model.export, model.device, i
        self.prefix = f"{self.ex.prefix}layers.{i}.mixer."

    def get(self, suffix):
        return self.ex.get(self.prefix + suffix)

    def stored_tiles(self, proj, fmt):
        """Verified packed tiles in [in, out] order, when the fast linear path can use them."""
        if (
            not kernels.enabled()
            or not hasattr(kernels.fast_linear_mod(), "pack_weight_tiles")
            or (chips(self.device) > 1 and os.environ.get("TENSIX_MESH_FAST_LINEAR", "1") == "0")
            or not getattr(self.ex, "records", None)
            or self.ex.unpacks_records
        ):
            return None
        name = self.prefix + proj + ".weight"
        rec = self.ex.records.get(name)
        if (
            rec is None
            or rec["format"] != fmt
            or rec["orientation"] != "transposed"
            or len(rec["stored_shape"]) != 2
        ):
            return None
        from ..packed_export import verify

        src = self.ex.packed_source(name)[:]
        verify(name, src, rec)
        return src.reshape(*rec["tiles"], -1)

    def matrix(self, proj, data=None, fmt=None, *, mesh_axis="col", replicate_mesh=False):
        import ttnn

        fmt = fmt or self.ex.formats[self.i, "mixer." + proj]
        if data is None and (mesh_axis != "none" or replicate_mesh):
            tiles = self.stored_tiles(proj, fmt)
            if tiles is not None:
                return kernels.Weight.from_tiles(self.device, tiles, fmt, mesh_axis=mesh_axis)
        w = self.get(proj + ".weight") if data is None else data
        can_pack = (
            kernels.enabled()
            and kernels.fast_linear_mod() is not None
            and w.ndim == 2
            and w.shape[1] % TILE == 0
        )
        if replicate_mesh and mesh_axis == "none" and chips(self.device) > 1:
            if can_pack and os.environ.get("TENSIX_MESH_FAST_LINEAR", "1") != "0":
                return kernels.Weight(
                    self.device, w, fmt, interleaved=False, mesh_axis="none", replicate_mesh=True
                )
            mat = ttnn.as_tensor(
                w.T.contiguous(),
                dtype=weights.dtype(fmt),
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.device),
            )
            return ttnn.reshape(mat, (1, 1, *mat.shape)) if kernels.enabled() else mat
        if can_pack:
            return ops.matrix(self.device, w, fmt, mesh_axis=mesh_axis)
        mat = ops.matrix(self.device, w, fmt, kernel=False)
        return ttnn.reshape(mat, (1, 1, *mat.shape)) if kernels.enabled() else mat

    def experts(self, direction, experts):
        """Transpose experts in numeric order into a single [1,E,in,out] staging tensor."""
        proj = "experts." + direction
        out, inp = self.ex.part(self.prefix + expert_proj(proj, 0) + ".weight").get_shape()
        stack = torch.empty((1, experts, inp, out), dtype=torch.bfloat16)
        for i in range(experts):
            stack[0, i].copy_(self.get(expert_proj(proj, i) + ".weight").T)
        return _tile(self.device, stack, weights.dtype(self.ex.formats[self.i, "mixer." + proj]))


class Mamba:
    """Biased causal convolution and grouped Mamba-2 recurrence with fp32 state."""

    kernel_scan = False
    wide_taps = False
    tp = 1

    @property
    def loc_inner(self):
        return self.cfg.inner // self.tp

    @property
    def loc_groups(self):
        return self.cfg.groups // self.tp

    @property
    def loc_ssm_heads(self):
        return self.cfg.ssm_heads // self.tp

    @property
    def loc_group_state(self):
        return self.cfg.group_state // self.tp

    @property
    def loc_conv(self):
        return self.loc_inner + 2 * self.loc_group_state

    def _load_in_proj(self, w):
        c, tp = self.cfg, self.tp
        proj = "in_proj"
        (out, _) = w.ex.shape(w.prefix + proj + ".weight")
        xd_dim = out - c.inner
        xd_loc = xd_dim // tp
        self.xd_dim = math.ceil(xd_loc / TILE) * TILE if tp > 1 else xd_loc
        pad = self.xd_dim - xd_loc
        li, lgs, lh = self.loc_inner, self.loc_group_state, self.loc_ssm_heads
        fuse = (
            kernels.enabled()
            and c.kernel_scan(True)
            and self.xd_dim % TILE == 0
            and li % TILE == 0
            and os.environ.get("TENSIX_NEMOTRON_FUSE_INPROJ", "1") != "0"
        )
        z_ranges = [(r * li, (r + 1) * li) for r in range(tp)]
        xd_ranges = (
            [[(c.inner, out)]]
            if tp == 1
            else [
                [
                    (start + r * size, start + (r + 1) * size)
                    for start, size in (
                        (c.inner, li),
                        (2 * c.inner, lgs),
                        (2 * c.inner + c.group_state, lgs),
                        (c.inner + c.conv, lh),
                    )
                ]
                for r in range(tp)
            ]
        )
        tiles = None
        if all(lo % TILE == hi % TILE == 0 for spans in xd_ranges for lo, hi in spans):
            tiles = w.stored_tiles(proj, self.in_fmt)
        if tiles is not None:
            z = [tiles[:, lo // TILE : hi // TILE] for lo, hi in z_ranges]
            xd = [[tiles[:, lo // TILE : hi // TILE] for lo, hi in spans] for spans in xd_ranges]
            if pad:
                zeros = tiles.new_zeros((tiles.shape[0], pad // TILE, tiles.shape[2]))
                for parts in xd:
                    parts.append(zeros)

            def matrix(parts):
                data = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
                return kernels.Weight.from_tiles(self.device, data, self.in_fmt)

        else:
            win = w.get(proj + ".weight")
            z = [win[lo:hi] for lo, hi in z_ranges]
            xd = [[win[lo:hi] for lo, hi in spans] for spans in xd_ranges]
            if pad:
                zeros = win.new_zeros((pad, win.shape[1]))
                for parts in xd:
                    parts.append(zeros)

            def matrix(parts):
                data = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                return w.matrix(proj, data)

        if fuse:
            fused = [part for xd_r, z_r in zip(xd, z, strict=True) for part in (*xd_r, z_r)]
            return None, None, matrix(fused)
        return matrix(z), matrix([part for rank in xd for part in rank]), None

    def __init__(self, model, w):
        import ttnn

        self.model = model
        self.cfg, self.device = c, dev = model.cfg, model.device
        tp = self.tp = getattr(model, "tp_chips", 1)
        self.in_fmt = w.ex.formats[w.i, "mixer.in_proj"]
        self.z, self.xd, self.win_fused = self._load_in_proj(w)
        self.out = w.matrix("out_proj", mesh_axis="row" if tp > 1 else "col")
        self.kernel_scan = c.kernel_scan(kernels.enabled())
        # ttsim's Wormhole refuses a bf16 row broadcast into an fp32 product (tensix_movb2d).
        # There the stock convolution multiplies fp32 rows by fp32 taps: the same products.
        self.wide_taps = not self.kernel_scan and dev.arch() == ttnn.device.Arch.WORMHOLE_B0
        tap_dtype = ttnn.float32 if self.wide_taps else ttnn.bfloat16
        conv = w.get("conv1d.weight")[:, 0]
        cbias = w.get("conv1d.bias")
        norm_w = w.get("norm.weight")
        if tp > 1:
            li, lgs = self.loc_inner, self.loc_group_state

            def _reorder_conv(t):
                return torch.cat(
                    [
                        torch.cat(
                            [
                                t[r * li : (r + 1) * li],
                                t[c.inner + r * lgs : c.inner + (r + 1) * lgs],
                                t[
                                    c.inner + c.group_state + r * lgs : c.inner
                                    + c.group_state
                                    + (r + 1) * lgs
                                ],
                            ],
                            dim=0,
                        )
                        for r in range(tp)
                    ],
                    dim=0,
                ).contiguous()

            conv_r = _reorder_conv(conv)
            cbias_r = _reorder_conv(cbias)
            self.taps = [
                _tile(dev, tap.reshape(1, 1, -1), tap_dtype, shard_dim=-1)
                for tap in conv_r.unbind(1)
            ]
            self.bias = _tile(dev, cbias_r.reshape(1, 1, -1), ttnn.bfloat16, shard_dim=-1)
            self.norm = _tile(dev, norm_w.reshape(1, 1, -1), ttnn.bfloat16, shard_dim=-1)
            self.norm4 = _tile(dev, norm_w.reshape(1, 1, 1, -1), ttnn.bfloat16, shard_dim=-1)
        else:
            self.taps = [_tile(dev, tap.reshape(1, 1, -1), tap_dtype) for tap in conv.unbind(1)]
            self.bias = _tile(dev, cbias.reshape(1, 1, -1), ttnn.bfloat16)
            self.norm = _tile(dev, norm_w.reshape(1, 1, -1), ttnn.bfloat16)
            self.norm4 = _tile(dev, norm_w.reshape(1, 1, 1, -1), ttnn.bfloat16)
        dt, d = (w.get(k).float() for k in ("dt_bias", "D"))
        a = ttnn.neg(ttnn.exp(_tile(dev, w.get("A_log").float().reshape(1, 1, -1), ttnn.float32)))
        self.gate_tensor = None
        # tensix-kernels' scan takes tile-wide heads; other head widths use the stock recurrence.
        if self.kernel_scan:
            if tp > 1:
                from gdn_verify import pack_gate_tensor

                a_host = ttnn.to_torch(ttnn.get_device_tensors(a)[0]).flatten()
                self.gate_tensor = pack_gate_tensor(dev, a_host, dt, ssm_d=d, mesh_chips=tp)
                self.gates = None
                self.d = True
            else:
                self.gates = (ttnn.to_torch(a).flatten().tolist(), dt.tolist())
                self.d = d.tolist()
        else:
            self.a = a
            self.dt_bias = _tile(dev, dt.reshape(1, 1, -1), ttnn.float32)
            self.d = _tile(dev, d.reshape(1, -1, 1, 1), ttnn.float32)
        if getattr(model, "_mamba_kernels", None) is not None:
            self._conv_weights = conv.unbind(1), cbias
            self._chunk_gates = (
                self.gates
                if self.kernel_scan
                else (ttnn.to_torch(a).flatten().tolist(), dt.tolist())
            )
            self._chunk_d = self.d if self.kernel_scan else d.tolist()
        self.reset()

    def reset(self):
        """Start a fresh prompt with zero raw convolution rows and zero SSM history."""
        import ttnn

        c = self.cfg
        kw = {
            "device": self.device,
            "layout": ttnn.TILE_LAYOUT,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        }
        self.history = ttnn.zeros((1, c.taps - 1, self.loc_conv), dtype=ttnn.bfloat16, **kw)
        self.state = ttnn.zeros(
            (1, self.loc_ssm_heads, c.state, c.channels), dtype=ttnn.float32, **kw
        )

    def _conv(self, xd):
        """Convolve a chunk against the last three raw rows, oldest tap first."""
        import ttnn

        c = self.cfg
        n = xd.shape[-2]
        window = ttnn.concat([self.history, xd[..., : c.conv]], dim=-2)
        nxt_hist = _rows(window, n, c.taps - 1)
        if hasattr(ttnn, "copy"):
            ttnn.copy(nxt_hist, self.history)
            ttnn.deallocate(nxt_hist)
        else:
            self.history = nxt_hist
        if self.wide_taps:
            window = ttnn.typecast(window, ttnn.float32)
        acc = ttnn.typecast(self.bias, ttnn.float32)
        for j, tap in enumerate(self.taps):
            acc = ttnn.add(ttnn.multiply(_rows(window, j, n), tap, dtype=ttnn.float32), acc)
        return ttnn.typecast(ttnn.silu(acc), ttnn.bfloat16)

    def _step(self, conv, raw):
        """Advance one fp32 state per head and contract the updated state with its group's C."""
        import ttnn

        c = self.cfg
        conv = ttnn.typecast(conv, ttnn.float32)
        x = ttnn.reshape(conv[..., : c.inner], (1, c.ssm_heads, 1, c.channels))

        def group(start):
            vec = ttnn.reshape(conv[..., start : start + c.group_state], (1, c.groups, 1, c.state))
            vec = ttnn.repeat_interleave(vec, c.ssm_heads // c.groups, dim=1)
            return ttnn.transpose(vec, -1, -2)

        b, readout = group(c.inner), group(c.inner + c.group_state)
        dt = ttnn.softplus(ttnn.add(ttnn.typecast(raw, ttnn.float32), self.dt_bias))
        per_head = (1, c.ssm_heads, 1, 1)
        decay = ttnn.reshape(ttnn.exp(ttnn.multiply(dt, self.a)), per_head)
        update = ttnn.multiply(b, ttnn.multiply(x, ttnn.reshape(dt, per_head)))
        nxt_state = ttnn.add(ttnn.multiply(self.state, decay), update)
        if hasattr(ttnn, "copy"):
            ttnn.copy(nxt_state, self.state)
            ttnn.deallocate(nxt_state)
        else:
            self.state = nxt_state
        y = ttnn.sum(ttnn.multiply(self.state, readout), dim=-2, keepdim=True)
        return ttnn.reshape(ttnn.add(y, ttnn.multiply(x, self.d)), (1, 1, c.inner))

    def _scan(self, xd, *, mc=None, x_col=0):
        """Use the package's conv and SSM components, or the stock on-device recurrence."""
        import ttnn

        if self.kernel_scan:
            from gdn_conv import gated_conv_step
            from gdn_verify import gated_delta_verify

            c = self.cfg
            g_kw = (
                {"gate_tensor": self.gate_tensor, "ssm_d": True}
                if getattr(self, "gate_tensor", None) is not None
                else {"raw_gates": self.gates, "ssm_d": self.d}
            )
            cols_loc = ((self.loc_inner + self.loc_group_state) // TILE, self.loc_inner // TILE, 0)
            if (
                x_col == 0
                and xd.shape[-2] <= TILE - c.taps + 1
                and os.environ.get("TENSIX_NEMOTRON_FOLD_CONV", "1") != "0"
            ):
                return gated_delta_verify(
                    xd,
                    xd,
                    xd,
                    self.state,
                    None,
                    num_heads=self.loc_groups,
                    num_v_heads=self.loc_ssm_heads,
                    head_k_dim=c.state,
                    head_v_dim=c.channels,
                    cols=cols_loc,
                    a_col=self.loc_conv,
                    b_col=self.loc_conv,
                    ssm_floor=None,
                    conv=(self.history, self.taps, self.bias, None),
                    memory_config=mc,
                    **g_kw,
                )
            conv = gated_conv_step(
                xd,
                self.history,
                self.taps,
                self.bias,
                channels=self.loc_conv,
                x_col=x_col,
                memory_config=mc,
            )
            y = gated_delta_verify(
                conv,
                xd,
                xd,
                self.state,
                None,
                num_heads=self.loc_groups,
                num_v_heads=self.loc_ssm_heads,
                head_k_dim=c.state,
                head_v_dim=c.channels,
                cols=cols_loc,
                a_col=x_col + self.loc_conv,
                b_col=x_col + self.loc_conv,
                ssm_floor=None,
                memory_config=mc,
                **g_kw,
            )
            if mc is not None:
                ttnn.deallocate(conv)
            return y
        conv = self._conv(xd)
        dt = xd[..., self.cfg.conv :]
        return _join([self._step(_rows(conv, i, 1), _rows(dt, i, 1)) for i in range(xd.shape[-2])])

    def _output(self, y, z, *, residual=None, z_col=0, reduce=True, dense_out=False, prefill=False):
        """Gate before RMS-normalizing each contiguous group, then project a bf16 row."""
        import ttnn

        c = self.cfg
        if (
            not prefill
            and z.shape[-2] == 1
            and kernels.enabled()
            and getattr(self, "norm4", None) is not None
        ):
            l1 = ttnn.L1_MEMORY_CONFIG
            normed = None
            if self.loc_groups > 0 and self.loc_inner % (self.loc_groups * TILE) == 0:
                try:
                    from dense_reader import fast_rmsnorm

                    if hasattr(fast_rmsnorm, "gated_group_rmsnorm"):
                        kw_z = {"z_col": z_col} if z_col else {}
                        normed = fast_rmsnorm.gated_group_rmsnorm(
                            y, z, self.norm4, self.loc_groups, c.eps, memory_config=l1, **kw_z
                        )
                except (ImportError, ValueError, RuntimeError):
                    normed = None
            if normed is None:
                z_use = z[..., z_col * TILE : z_col * TILE + self.loc_inner] if z_col else z
                sz = ttnn.silu(z_use, memory_config=l1)
                if z_use is not z:
                    ttnn.deallocate(z_use)
                gated = ttnn.multiply(y, sz, dtype=ttnn.float32, memory_config=l1)
                ttnn.deallocate(sz)
                groups = ttnn.reshape(
                    gated, (1, 1, self.loc_groups, self.loc_inner // self.loc_groups)
                )
                ttnn.deallocate(gated)
                sq = ttnn.square(groups, memory_config=l1)
                ms = ttnn.mean(sq, dim=-1, keepdim=True, memory_config=l1)
                ttnn.deallocate(sq)
                ms_eps = ttnn.add(ms, c.eps, memory_config=l1)
                ttnn.deallocate(ms)
                inv = ttnn.rsqrt(ms_eps, memory_config=l1)
                ttnn.deallocate(ms_eps)
                unit = ttnn.multiply(groups, inv, memory_config=l1)
                ttnn.deallocate(groups)
                ttnn.deallocate(inv)
                u4 = ttnn.reshape(unit, (1, 1, 1, self.loc_inner))
                ttnn.deallocate(unit)
                normed = ttnn.multiply(u4, self.norm4, dtype=ttnn.bfloat16, memory_config=l1)
                ttnn.deallocate(u4)
            out = _linear(
                normed, self.out, mc=l1, residual=residual, reduce=reduce, dense_out=dense_out
            )
            ttnn.deallocate(normed)
            return out
        dealloc = getattr(ttnn, "deallocate", lambda _t: None)
        sz = ttnn.silu(z)
        gated = ttnn.multiply(y, sz, dtype=ttnn.float32)
        dealloc(sz)
        groups = ttnn.reshape(
            gated, (1, z.shape[-2], self.loc_groups, self.loc_inner // self.loc_groups)
        )
        dealloc(gated)
        sq = ttnn.square(groups)
        ms = ttnn.mean(sq, dim=-1, keepdim=True)
        dealloc(sq)
        ms_eps = ttnn.add(ms, c.eps)
        dealloc(ms)
        inv = ttnn.rsqrt(ms_eps)
        dealloc(ms_eps)
        unit = ttnn.multiply(groups, inv)
        dealloc(groups)
        dealloc(inv)
        u_flat = ttnn.reshape(unit, z.shape)
        dealloc(unit)
        normed = ttnn.multiply(u_flat, self.norm, dtype=ttnn.bfloat16)
        dealloc(u_flat)
        out = _linear(normed, self.out, residual=residual)
        dealloc(normed)
        return out

    def __call__(self, h, pos=None, *, residual=None, reduce=True, dense_out=False, prefill=None):
        import ttnn

        c = self.cfg
        if (
            prefill is None
            and h.shape[-2] == 1
            and kernels.enabled()
            and getattr(self, "norm4", None) is not None
        ):
            l1 = ttnn.L1_MEMORY_CONFIG
            h3 = ttnn.reshape(h, (1, 1, c.dim))
            if getattr(self, "win_fused", None) is not None:
                xdz = (
                    _local_linear(h3, self.win_fused, self.in_fmt, mc=l1)
                    if self.tp > 1
                    else _linear(h3, self.win_fused, mc=l1)
                )
                y = self._scan(xdz, mc=l1)
                out = self._output(
                    y,
                    xdz,
                    residual=residual,
                    z_col=self.xd_dim // TILE,
                    reduce=reduce,
                    dense_out=dense_out,
                )
                ttnn.deallocate(y)
                ttnn.deallocate(xdz)
                return out
            xd = (
                _local_linear(h3, self.xd, self.in_fmt, mc=l1)
                if self.tp > 1
                else _linear(h3, self.xd, mc=l1)
            )
            y = self._scan(xd, mc=l1)
            ttnn.deallocate(xd)
            z = (
                _local_linear(h3, self.z, self.in_fmt, mc=l1)
                if self.tp > 1
                else _linear(h3, self.z, mc=l1)
            )
            out = self._output(y, z, residual=residual, reduce=reduce, dense_out=dense_out)
            ttnn.deallocate(y)
            ttnn.deallocate(z)
            return out
        dealloc = getattr(ttnn, "deallocate", lambda _t: None)
        h = ttnn.reshape(h, (1, h.shape[-2], c.dim))
        if getattr(self, "win_fused", None) is not None:
            xdz_all = (
                _local_linear(h, self.win_fused, self.in_fmt)
                if self.tp > 1
                else _linear(h, self.win_fused)
            )
            z_all = xdz_all[..., self.xd_dim :]
            xd_all = None
        elif self.tp > 1:
            xdz_all = None
            xd_all = _local_linear(h, self.xd, self.in_fmt)
            z_all = _local_linear(h, self.z, self.in_fmt)
        else:
            xdz_all = None
            xd_all = _linear(h, self.xd)
            z_all = _linear(h, self.z)
        staged = None
        if prefill is not None:
            src = xdz_all if xdz_all is not None else xd_all
            y_all, staged = prefill.run(self, src)
            dealloc(src)
        else:
            ys = []
            limit = TILE - c.taps + 1
            for start in range(0, h.shape[-2], limit):
                n_rows = min(limit, h.shape[-2] - start)
                if xdz_all is not None:
                    xd_c = xdz_all[..., start : start + n_rows, : self.xd_dim]
                else:
                    xd_c = _rows(xd_all, start, n_rows)
                ys.append(self._scan(xd_c))
                if xd_c is not xd_all and xd_c is not xdz_all:
                    dealloc(xd_c)
            if xdz_all is not None:
                dealloc(xdz_all)
            if xd_all is not None:
                dealloc(xd_all)
            y_all = _join(ys)
            for t in ys:
                if t is not y_all:
                    dealloc(t)
        if prefill is None:
            out = ttnn.unsqueeze_to_4D(self._output(y_all, z_all))
            dealloc(y_all)
        else:
            out = ttnn.unsqueeze_to_4D(self._output(y_all, z_all, prefill=True))
        dealloc(z_all)
        if residual is not None:
            out = ttnn.add(residual, out, dtype=ttnn.bfloat16)
        if prefill is not None:
            prefill.current[self] = staged
        return out


class Attention:
    """Causal GQA with direct q, k and v projections and a private paged cache."""

    tp = 1

    def __init__(self, model, w):
        from ..device import chips

        c, dev = model.cfg, model.device
        self.model = model

        n_chips = chips(dev)
        self.tp = n_chips
        self.q_fmt = w.ex.formats[w.i, "mixer.q_proj"]
        plan = (
            ops.tp_head_plan(c.heads, c.kv_heads, c.head_dim, n_chips)
            if (
                n_chips > 1
                and kernels.enabled()
                and kernels.fast_linear_mod() is not None
                and os.environ.get("TENSIX_MESH_HEAD_SHARD", "1") != "0"
            )
            else None
        )
        self.head_sharded = plan is not None
        if self.head_sharded:
            self.local_heads, self.local_kv_heads, kv_slices = plan
        else:
            self.local_heads, self.local_kv_heads = c.heads, c.kv_heads
            kv_slices = [(0, c.kv_heads)]
        projections = ("q_proj", "k_proj", "v_proj")

        def fuse_columns(q, k, v, axis, tile_width):
            q_parts = q.chunk(len(kv_slices), dim=axis)
            k, v = k.movedim(axis, 0), v.movedim(axis, 0)
            parts = [
                part
                for q_part, (lo, hi) in zip(q_parts, kv_slices, strict=True)
                for part in (
                    q_part.movedim(axis, 0),
                    k[lo * c.head_dim // tile_width : hi * c.head_dim // tile_width],
                    v[lo * c.head_dim // tile_width : hi * c.head_dim // tile_width],
                )
            ]
            return torch.cat(parts, dim=0).movedim(0, axis)

        tiles = [w.stored_tiles(proj, self.q_fmt) for proj in projections]
        if all(part is not None for part in tiles):
            qkv = fuse_columns(*tiles, axis=1, tile_width=TILE)
            self.qkv = kernels.Weight.from_tiles(dev, qkv, self.q_fmt)
        else:
            data = [w.get(proj + ".weight") for proj in projections]
            self.qkv = w.matrix("q_proj", fuse_columns(*data, axis=0, tile_width=1))
        self.out = w.matrix("o_proj", mesh_axis="row" if self.head_sharded else "col")
        self.loc_heads, self.loc_kv_heads = self.local_heads, self.local_kv_heads
        self.kv = PagedKV(dev, self.local_kv_heads, c.head_dim, model.max_seq)
        self.scale = c.head_dim**-0.5

    def prefill(self, x, start):
        """Install the chunk in its pages. Every query sees its prefix and earlier prompt chunks."""
        import ttnn

        real = x.shape[-2]
        rows = (real + TILE - 1) // TILE * TILE
        # SDPA takes whole tiles. Causality isolates the padding to the right of the final token.
        qkv = (
            _local_linear(ops.rows(x, rows), self.qkv, self.q_fmt)
            if getattr(self, "head_sharded", False)
            else _linear(ops.rows(x, rows), self.qkv)
        )
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=self.local_heads,
            num_kv_heads=self.local_kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        kw = {
            "scale": self.scale,
            "compute_kernel_config": ops.compute_config(),
            "program_config": ops.sdpa_config(self.model.device),
        }
        if start == 0:
            self.kv.fill(k, v)
            a = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=True, **kw)
        else:
            table = self.kv.table()
            tail = table[:, start // TILE :]
            for cache, new in ((self.kv.k, k), (self.kv.v, v)):
                ttnn.experimental.paged_fill_cache(cache, new, tail, batch_idx=0)
            a = ttnn.transformer.chunked_scaled_dot_product_attention(
                q, self.kv.k, self.kv.v, table, chunk_start_idx=start, **kw
            )
        joined = ttnn.experimental.nlp_concat_heads(a, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ops.rows(_linear(joined, self.out), real)

    def __call__(self, x, pos, *, residual=None, reduce=True, dense_out=False):
        """Write the current position, attend through it and reassemble the query heads."""
        import ttnn

        c, mcs = self.model.cfg, self.model.mcs
        l1 = ttnn.L1_MEMORY_CONFIG
        cfg = ops.compute_config()
        if kernels.enabled():
            from attention.prep import attention_prep, gated_join

            lh, lkv = self.local_heads, self.local_kv_heads
            qkv = (
                ops.rows(_local_linear(x, self.qkv, self.q_fmt, mc=l1), 1)
                if getattr(self, "head_sharded", False)
                else _linear(x, self.qkv, mc=l1)
            )
            use_sink = os.environ.get("TENSIX_NEMOTRON_SDPA_SINK", "0") == "1"
            sdpa_mod = None
            if use_sink:
                try:
                    from attention import sdpa_sink as _ss

                    if hasattr(_ss, "paged_sdpa_sink_decode"):
                        sdpa_mod = _ss
                except ImportError:
                    sdpa_mod = None
            hpc = kernels.attn_hpc(qkv.device(), lh, lkv, c.head_dim)
            cs = kernels.attn_col_split(qkv.device(), lh, lkv, c.head_dim, rotary_dim=0, hpc=hpc)
            q, _, _, _ = attention_prep(
                qkv,
                heads=lh,
                kv_heads=lkv,
                head_dim=c.head_dim,
                rotary_dim=0,
                gate="none",
                q_norm=False,
                k_norm=False,
                memory_config=l1 if sdpa_mod is not None else ttnn.DRAM_MEMORY_CONFIG,
                cache={"k": self.kv.k, "v": self.kv.v, "pos": pos, "page_table": self.kv.table()},
                heads_per_core=hpc,
                col_split=cs,
            )
            ttnn.deallocate(qkv)
            if sdpa_mod is not None:
                splits = int(os.environ.get("TENSIX_NEMOTRON_SDPA_SPLITS", "") or 0) or 8
                joined = sdpa_mod.paged_sdpa_sink_decode(
                    q,
                    self.kv.k,
                    self.kv.v,
                    pos,
                    self.kv.table(),
                    heads=lh,
                    kv_heads=lkv,
                    head_dim=c.head_dim,
                    scale=self.scale,
                    sinks=None,
                    sliding_window=0,
                    splits=splits,
                    memory_config=l1,
                )
                ttnn.deallocate(q)
            else:
                a = self.kv.attend(q, pos, self.scale, cfg)
                ttnn.deallocate(q)
                joined = gated_join(a, None, heads=lh, head_dim=c.head_dim, memory_config=l1)
                ttnn.deallocate(a)
            out = _linear(
                joined, self.out, mc=l1, residual=residual, reduce=reduce, dense_out=dense_out
            )
            ttnn.deallocate(joined)
            return out
        qkv = _linear(x, self.qkv)
        qkv = ttnn.to_memory_config(qkv, l1)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
            qkv, num_heads=c.heads, num_kv_heads=c.kv_heads, memory_config=mcs["heads"]
        )
        self.kv.update(k, v, pos)
        a = self.kv.attend(q, pos, self.scale, cfg)
        joined = ttnn.experimental.nlp_concat_heads_decode(
            ttnn.to_memory_config(a, mcs["sdpa_out"]), num_heads=c.heads
        )
        joined = ops.rows(ttnn.to_memory_config(joined, ttnn.DRAM_MEMORY_CONFIG), 1)
        return _linear(joined, self.out, residual=residual)


def _sparse_grid(tiles, grid):
    """Fit one output block per core in a full rectangle for sparse input multicast."""
    for per_core in range(1, tiles + 1):
        blocks = (tiles + per_core - 1) // per_core
        for x in range(min(grid[0], blocks), 0, -1):
            y, remainder = divmod(blocks, x)
            if remainder == 0 and y <= grid[1]:
                return (x, y), per_core
    raise ValueError(f"cannot place {tiles} output tiles on grid {grid}")


def _stored_relu2_experts(w, experts, hidden, width, folded, fmt):
    """Return a lazy stream of the layer's transposed tile pairs, if every split uses whole tiles."""
    if not getattr(w.ex, "records", None) or w.ex.unpacks_records or hidden % TILE or width % TILE:
        return None

    def pair(up, down, cols):
        names = [w.prefix + proj + ".weight" for proj in (up, down)]
        for name, shape in zip(names, ([hidden, cols], [cols, hidden]), strict=True):
            rec = w.ex.records.get(name)
            if (
                rec is None
                or rec["format"] != fmt
                or rec["orientation"] != "transposed"
                or rec["packed_shape"] != shape
                or len(rec["stored_shape"]) != 2
            ):
                return None
        return names

    routed = [
        pair(expert_proj("experts.up_proj", e), expert_proj("experts.down_proj", e), width)
        for e in range(experts)
    ]
    shared = (
        pair("shared_experts.up_proj", "shared_experts.down_proj", width * folded) if folded else None
    )
    if any(names is None for names in routed) or (folded and shared is None):
        return None

    def stream():
        from ..packed_export import verify

        def read(names):
            return [(name, w.ex.packed_source(name)[:]) for name in names]

        def checked(pair):
            tiles = []
            for name, src in pair:
                rec = w.ex.records[name]
                verify(name, src, rec)
                tiles.append(src.numpy().reshape(*rec["tiles"], -1))
            return tiles

        workers = min(8, os.cpu_count() or 1)
        with ThreadPoolExecutor(workers) as pool:
            for start in range(0, experts, workers):
                yield from pool.map(checked, map(read, routed[start : start + workers]))
        if shared is not None:
            up, down = checked(read(shared))
            it = width // TILE
            for s in range(folded):
                lo, hi = s * it, (s + 1) * it
                yield up[:, lo:hi], down[lo:hi]

    return stream()


class MoE:
    """Routed squared-ReLU experts (optionally in latent space) and a unit-weight shared expert."""

    fc1 = None
    fc2 = None
    latent_size = None
    gate_cpb = 1

    @property
    def _picks(self):
        return self.__dict__.get("picks", self.cfg.picks)

    @property
    def _n_experts(self):
        return self.__dict__.get("n_experts", self.cfg.experts)

    @property
    def _routed_width(self):
        return self.__dict__.get("routed_width", self.cfg.routed)

    def __init__(self, model, w):
        import ttnn

        c = self.cfg = model.cfg
        self.n_experts = n_exp = c.layer_experts(w.i)
        self.routed_width = routed_w = c.layer_routed(w.i)
        self.picks = picks = c.layer_picks(w.i)
        self.latent_size = c.latent_size
        exp_dim = self.latent_size or c.dim
        if self.latent_size is not None:
            self.fc1 = w.matrix("fc1_latent_proj", mesh_axis="none", replicate_mesh=True)
            self.fc2 = w.matrix("fc2_latent_proj", mesh_axis="none", replicate_mesh=True)
        else:
            self.fc1 = self.fc2 = None

        gw = w.get("gate.weight")
        kt_r, nt_r = c.dim // TILE, math.ceil(n_exp / TILE)
        ibw = next((d for d in (32, 28, 24, 22, 16, 14, 12, 8, 7, 6, 4, 2, 1) if kt_r % d == 0), 1)
        from ..device import chips as _mesh_chips

        if (
            kernels.enabled()
            and n_exp % TILE == 0
            and 1 <= nt_r <= 8
            and os.environ.get("TENSIX_NEMOTRON_FAST_ROUTER", "1") != "0"
        ):
            if _mesh_chips(model.device) > 1:
                self.gate = ttnn.as_tensor(
                    gw.T.contiguous().reshape(1, 1, gw.shape[1], gw.shape[0]),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=model.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(model.device),
                )
            else:
                self.gate = ops.matrix(model.device, gw, "bf16", kernel=False)
            self.gate_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(nt_r, 1),
                in0_block_w=ibw,
                out_subblock_h=1,
                out_subblock_w=1,
                per_core_M=1,
                per_core_N=1,
                fuse_batch=True,
                fused_activation=None,
                mcast_in0=True,
            )
        else:
            if getattr(c, "puzzle", False):
                self.gate = w.matrix("gate", fmt="bf16", mesh_axis="none", replicate_mesh=True)
            else:
                self.gate = w.matrix("gate", fmt="bf16")
            self.gate_pc = None
        self.gate_sk = None
        self.gate_banks = None
        self.gate_cpb = 1
        if (
            kernels.enabled()
            and 1 <= n_exp <= 512
            and c.dim % TILE == 0
            and os.environ.get("TENSIX_NEMOTRON_FUSED_ROUTER", "1") != "0"
        ):
            try:
                from moe import moe8, router_fused

                if hasattr(router_fused, "pack_router_splitk") and hasattr(
                    router_fused, "moe_router_fused"
                ):
                    rb = moe8.resolve_banks(model.device)
                    cpb_r = max(1, math.ceil(nt_r / rb)) if c.puzzle else 1
                    fits = rb >= nt_r
                    if c.puzzle:
                        grid = model.device.compute_with_storage_grid_size()
                        fits = rb * cpb_r <= grid.x * grid.y
                    if fits:
                        self.gate_sk = router_fused.pack_router_splitk(
                            model.device, gw, banks=rb, cores_per_bank=cpb_r
                        )
                        self.gate_banks = rb
                        self.gate_cpb = cpb_r
            except (ImportError, ValueError, RuntimeError):
                self.gate_sk = None
                self.gate_banks = None
                self.gate_cpb = 1
        self.bias = _tile(
            model.device, w.get("gate.e_score_correction_bias").view(1, 1, 1, -1), ttnn.float32
        )
        self.numbers = _tile(
            model.device, torch.arange(n_exp).float().view(1, 1, 1, -1), ttnn.float32
        )
        self.pack = None
        self.mesh_tp = False
        self.up = self.down = None
        self.shared_folded_n = 0
        exp_up_fmt = w.ex.formats[w.i, "mixer.experts.up_proj"]
        exp_dn_fmt = w.ex.formats[w.i, "mixer.experts.down_proj"]
        self.exp_fmt = exp_up_fmt
        use_banked = (
            kernels.enabled()
            and os.environ.get("TENSIX_MOE_RELU2", "1") != "0"
            and exp_up_fmt in ("bfp4", "bfp8")
            and exp_dn_fmt == exp_up_fmt
        )
        fold_shared = (
            use_banked
            and self.latent_size is None
            and self.gate_sk is not None
            and os.environ.get("TENSIX_NEMOTRON_FOLD_SHARED", "1") != "0"
            and c.shared > 0
            and c.shared % routed_w == 0
            and picks + (c.shared // routed_w) <= 16
            and w.ex.formats.get((w.i, "mixer.shared_experts.up_proj")) == exp_up_fmt
            and w.ex.formats.get((w.i, "mixer.shared_experts.down_proj")) == exp_up_fmt
        )
        shared_folded_n = (c.shared // routed_w) if fold_shared else 0
        e_pack = n_exp + shared_folded_n
        tp = getattr(model, "tp_chips", 1)
        if use_banked:
            try:
                from moe import moe8, moe_relu2

                tiles = exp_dim // TILE
                banks = min(tiles, moe8.resolve_banks(model.device))
                cpb_env = int(os.environ.get("TENSIX_MOE_PACK_CPB", "0") or 0)
                cpb = min(cpb_env or 5, max(1, (tiles + banks - 1) // banks))
                self.mesh_tp = tp > 1
                self.sh_up_fmt = w.ex.formats.get((w.i, "mixer.shared_experts.up_proj"), "bfp4")
                self.sh_dn_fmt = w.ex.formats.get((w.i, "mixer.shared_experts.down_proj"), "bfp4")
                cdir = expert_cache_dir(w.ex, w.i)
                from ..device import chips

                exp_dt = ttnn.bfloat8_b if exp_up_fmt == "bfp8" else ttnn.bfloat4_b
                exp_tb = moe8.DTYPE_TB[exp_dt]
                n_chips = chips(model.device)
                shards = n_chips if self.mesh_tp else 1
                stored = (
                    _stored_relu2_experts(w, n_exp, exp_dim, routed_w, shared_folded_n, exp_up_fmt)
                    if hasattr(moe_relu2, "pack_relu2_host_tiles")
                    else None
                )
                if stored is not None:
                    host_cpb = cpb if shards > 1 else moe8._clamp_cpb(model.device, banks, cpb)
                    try:
                        hosts = moe_relu2.pack_relu2_host_tiles(
                            stored,
                            (e_pack, exp_dim, routed_w),
                            banks,
                            cpb=host_cpb,
                            dtype=exp_dt,
                            shards=shards,
                            cache=cdir / "stored" if cdir is not None else None,
                        )
                    finally:
                        stored.close()
                    self.pack = (
                        moe_relu2.pack_relu2_upload_mesh(model.device, hosts)
                        if shards > 1
                        else moe_relu2.pack_relu2_upload(model.device, hosts[0])
                    )
                    del hosts
                elif self.mesh_tp and n_chips > 1:
                    import json as _json

                    import numpy as _np

                    i_full = routed_w
                    i_pad = ((i_full + n_chips * TILE - 1) // (n_chips * TILE)) * (n_chips * TILE)
                    i_loc = i_pad // n_chips
                    e_pack = n_exp + shared_folded_n
                    shard_dirs = (
                        [cdir / f"tp{n_chips}_s{r}" for r in range(n_chips)]
                        if cdir is not None
                        else None
                    )
                    if shard_dirs is not None and all(
                        (d / "meta.json").is_file() for d in shard_dirs
                    ):
                        from moe import moe8 as _moe8

                        cols = _moe8._split(exp_dim // TILE, banks)
                        dn_core = [_moe8._split(cc, cpb) for _, cc in cols]
                        dn_width = max(cc for _, cc in cols)
                        hosts = []
                        for d in shard_dirs:
                            meta = _json.loads((d / "meta.json").read_text())
                            if (
                                meta.get("banks") != banks
                                or meta.get("cpb") != cpb
                                or meta.get("E") != e_pack
                                or int(meta.get("H", 0)) != exp_dim
                                or int(meta.get("I", 0)) != i_loc
                                or meta.get("dtype", "bfp4") != exp_up_fmt
                            ):
                                hosts = []
                                break
                            hosts.append(
                                {
                                    "version": meta.get("version", moe_relu2.PACK_VERSION),
                                    "E": meta["E"],
                                    "H": meta["H"],
                                    "I": meta["I"],
                                    "banks": banks,
                                    "cpb": cpb,
                                    "dtype": exp_dt,
                                    "tb": exp_tb,
                                    "up_data": _np.load(d / "up.npy", mmap_mode="r"),
                                    "dn_data": _np.load(d / "dn.npy", mmap_mode="r"),
                                    "table": _np.array(_np.load(d / "table.npy", mmap_mode="r")),
                                    "dn_cols": cols,
                                    "dn_core": dn_core,
                                    "dn_width": dn_width,
                                }
                            )
                        if len(hosts) == n_chips:
                            self.pack = moe_relu2.pack_relu2_upload_mesh(model.device, hosts)
                    if self.pack is None:
                        up_t = torch.zeros((e_pack, exp_dim, i_pad), dtype=torch.bfloat16)
                        dn_t = torch.zeros((e_pack, i_pad, exp_dim), dtype=torch.bfloat16)
                        for e in range(n_exp):
                            up_t[e, :, :i_full].copy_(
                                w.get(expert_proj("experts.up_proj", e) + ".weight").T
                            )
                            dn_t[e, :i_full, :].copy_(
                                w.get(expert_proj("experts.down_proj", e) + ".weight").T
                            )
                        if shared_folded_n > 0:
                            sh_up = w.get("shared_experts.up_proj.weight").T
                            sh_dn = w.get("shared_experts.down_proj.weight").T
                            for s_idx in range(shared_folded_n):
                                s0, s1 = s_idx * i_full, (s_idx + 1) * i_full
                                up_t[n_exp + s_idx, :, :i_full].copy_(sh_up[:, s0:s1])
                                dn_t[n_exp + s_idx, :i_full, :].copy_(sh_dn[s0:s1, :])
                        hosts = []
                        for r in range(n_chips):
                            lo, hi = r * i_loc, (r + 1) * i_loc
                            sdir = (cdir / f"tp{n_chips}_s{r}") if cdir is not None else None
                            hosts.append(
                                moe_relu2.pack_relu2_host(
                                    up_t[:, :, lo:hi].contiguous(),
                                    dn_t[:, lo:hi, :].contiguous(),
                                    banks,
                                    cpb=cpb,
                                    cache=sdir,
                                    dtype=exp_dt,
                                )
                            )
                        self.pack = moe_relu2.pack_relu2_upload_mesh(model.device, hosts)
                else:
                    if cdir is not None and (cdir / "meta.json").is_file():
                        try:
                            cand = moe_relu2.pack_relu2_cached(
                                model.device, cdir, cores_per_bank=cpb, banks=banks, verify=True
                            )
                            if (
                                cand.get("E") == e_pack
                                and cand.get("H") == exp_dim
                                and cand.get("I") == routed_w
                                and cand.get("dtype", ttnn.bfloat4_b) == exp_dt
                            ):
                                self.pack = cand
                        except Exception:  # noqa: BLE001
                            self.pack = None
                    if self.pack is None:
                        up_t = torch.empty((e_pack, exp_dim, routed_w), dtype=torch.bfloat16)
                        dn_t = torch.empty((e_pack, routed_w, exp_dim), dtype=torch.bfloat16)
                        for e in range(n_exp):
                            up_t[e].copy_(w.get(expert_proj("experts.up_proj", e) + ".weight").T)
                            dn_t[e].copy_(w.get(expert_proj("experts.down_proj", e) + ".weight").T)
                        if shared_folded_n > 0:
                            sh_up = w.get("shared_experts.up_proj.weight").T
                            sh_dn = w.get("shared_experts.down_proj.weight").T
                            for s_idx in range(shared_folded_n):
                                s0, s1 = s_idx * routed_w, (s_idx + 1) * routed_w
                                up_t[n_exp + s_idx].copy_(sh_up[:, s0:s1])
                                dn_t[n_exp + s_idx].copy_(sh_dn[s0:s1, :])
                        if cdir is not None:
                            cdir.mkdir(parents=True, exist_ok=True)
                        self.pack = moe_relu2.pack_relu2(
                            model.device,
                            up_t,
                            dn_t,
                            cores_per_bank=cpb,
                            banks=banks,
                            cache=cdir,
                            dtype=exp_dt,
                        )
                if self.pack is not None:
                    self.shared_folded_n = shared_folded_n
            except (ImportError, ValueError):
                if c.puzzle and tp > 1:
                    raise
                self.pack = None
        if self.pack is None:
            if c.puzzle and tp > 1:
                raise RuntimeError("Nemotron-H-Puzzle tensor parallelism requires banked expert weights")
            self.up, self.down = (w.experts(d + "_proj", n_exp) for d in ("up", "down"))
        if getattr(self, "mesh_tp", False):
            self.shared_up = w.matrix("shared_experts.up_proj", mesh_axis="col")
            self.shared_down = w.matrix("shared_experts.down_proj", mesh_axis="row")
        else:
            self.shared_up, self.shared_down = (
                w.matrix("shared_experts." + d + "_proj") for d in ("up", "down")
            )

        def plan(width):
            grid, per_core = _sparse_grid(width // TILE, model.info.grid)
            return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(*grid),
                in0_block_w=1,
                per_core_M=1,
                per_core_N=per_core,
                out_subblock_h=1,
                out_subblock_w=1,
                fuse_batch=False,
                fused_activation=None,
                mcast_in0=True,
            )

        self.up_plan, self.down_plan = plan(routed_w), plan(exp_dim)
        self.compute = ops.compute_config(matmul=True, device=model.device)

    def _ids(self, logits, scores):
        """Choose distinct experts by corrected score, preferring the lowest ID on a tie."""
        import ttnn

        c = self.cfg
        n_picks = self._picks
        n_exp = self._n_experts
        if kernels.enabled():
            from moe.moe8 import route

            shape = ttnn.Shape([1, 1, logits.shape[-2], n_picks])

            def buffer(dtype):
                return ttnn.allocate_tensor_on_device(
                    shape, dtype, ttnn.TILE_LAYOUT, logits.device(), ttnn.DRAM_MEMORY_CONFIG
                )

            ids = buffer(ttnn.uint16)
            extra = {"experts": n_exp} if (getattr(c, "puzzle", False) or n_exp % TILE != 0) else {}
            route(
                logits,
                ids,
                buffer(ttnn.bfloat16),
                n_picks,
                kind="sigmoid",
                bias=self.bias,
                norm=True,
                scale=c.scale,
                **extra,
            )
            return ids
        keys = ttnn.add(scores, self.bias)
        picks = []
        for _ in range(n_picks):
            best = ttnn.max(keys, dim=-1, keepdim=True)
            tied = ttnn.eq(keys, best)
            index = ttnn.min(ttnn.where(tied, self.numbers, float(n_exp)), dim=-1, keepdim=True)
            picks.append(index)
            keys = ttnn.where(ttnn.eq(self.numbers, index), float("-inf"), keys)
        return ttnn.typecast(ttnn.concat(picks, dim=-1), ttnn.uint16)

    def _route(self, h):
        """Return per-row fp32 coefficients and the union of selected experts across real rows."""
        import ttnn

        c = self.cfg
        n_picks = self._picks
        logits = _linear(h, self.gate, router=True)
        scores = ttnn.sigmoid(logits)
        ids = self._ids(logits, scores)
        selected = ttnn.gather(scores, -1, ids)
        denom = ttnn.add(ttnn.sum(selected, dim=-1, keepdim=True), 1e-20)
        weights = ttnn.multiply(ttnn.div(selected, denom), c.scale)
        ids = ttnn.typecast(ids, ttnn.float32)
        membership = ttnn.eq(self.numbers, ids[..., :1])
        coefficients = ttnn.multiply(membership, weights[..., :1])
        for j in range(1, n_picks):
            match = ttnn.eq(self.numbers, ids[..., j : j + 1])
            membership = ttnn.add(membership, match)
            coefficients = ttnn.add(coefficients, ttnn.multiply(match, weights[..., j : j + 1]))
        active = ttnn.max(membership, dim=-2, keepdim=True)
        mask = ttnn.to_layout(ttnn.typecast(active, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
        return coefficients, mask

    @staticmethod
    def _activate(x, *, mc=None):
        import ttnn

        if mc is not None:
            r = ttnn.relu(x, memory_config=mc)
            y = ttnn.square(r, memory_config=mc)
            ttnn.deallocate(r)
            return y
        return ttnn.square(ttnn.relu(x))

    @staticmethod
    def _best_kw(tiles):
        return next(v for v in (8, 9, 6, 7, 5, 4, 3, 2, 1) if tiles % v == 0)

    def _chunk_banked(self, h, *, residual=None, reduce=True, dense_out=False):
        import ttnn
        from moe import moe8, moe_fast, moe_relu2

        c, rows = self.cfg, h.shape[-2]
        n_picks, n_exp = self._picks, self._n_experts
        kt_up = self.pack["H"] // TILE
        up_kw_env = int(os.environ.get("TENSIX_MOE_UP_KW", "0") or 0)
        up_kw = up_kw_env if (up_kw_env > 0 and kt_up % up_kw_env == 0) else self._best_kw(kt_up)
        it_dn = self.pack["I"] // TILE
        dn_kw = self._best_kw(it_dn)
        exp_fid = "hifi4" if self.pack.get("dtype", ttnn.bfloat4_b) == ttnn.bfloat8_b else "hifi3"
        if rows == 1:
            l1 = ttnn.L1_MEMORY_CONFIG
            n_sh = (
                getattr(self, "shared_folded_n", 0)
                if getattr(self, "gate_sk", None) is not None
                else 0
            )
            k_tot = n_picks + n_sh
            shape = (1, 1, 1, k_tot)
            opts = {"layout": ttnn.TILE_LAYOUT, "device": h.device(), "memory_config": l1}
            ids = ttnn.empty(shape, dtype=ttnn.uint16, **opts)
            scores = ttnn.empty(shape, dtype=ttnn.bfloat16, **opts)
            if getattr(self, "gate_sk", None) is not None:
                from moe import router_fused

                router_fused.moe_router_fused(
                    h,
                    self.gate_sk,
                    ids,
                    scores,
                    e=n_exp,
                    k=n_picks,
                    kind="sigmoid",
                    score_bias=self.bias,
                    norm=True,
                    scale=c.scale,
                    banks=self.gate_banks,
                    cores_per_bank=self.gate_cpb,
                    fixed_ones=n_sh,
                )
            else:
                if getattr(self, "gate_pc", None) is not None:
                    logits = ttnn.linear(
                        h,
                        self.gate,
                        dtype=ttnn.float32,
                        memory_config=l1,
                        program_config=self.gate_pc,
                        compute_kernel_config=ops.compute_config("hifi4"),
                    )
                else:
                    logits = _linear(h, self.gate, router=True, mc=l1)
                extra = {"experts": n_exp} if (getattr(c, "puzzle", False) or n_exp % TILE != 0) else {}
                moe8.route(
                    logits,
                    ids,
                    scores,
                    n_picks,
                    kind="sigmoid",
                    bias=self.bias,
                    norm=True,
                    scale=c.scale,
                    **extra,
                )
                ttnn.deallocate(logits)
            h_exp = _linear(h, self.fc1, mc=l1) if self.fc1 is not None else h
            g_grid = h.device().compute_with_storage_grid_size()
            max_up_cpb = (g_grid.x * g_grid.y) // self.pack["banks"]
            g_up, _ = moe_relu2.up_groups(it_dn, self.pack["banks"])
            if self.latent_size is not None and g_up == 1:
                default_up_cpb = min(k_tot, max_up_cpb)
            else:
                default_up_cpb = (
                    min(k_tot * g_up, max_up_cpb)
                    if (g_up > 1 and g_grid.x * g_grid.y >= 100)
                    else min(8 if n_sh else 6, k_tot, max_up_cpb)
                )
            up_cpb = int(os.environ.get("TENSIX_MOE_UP_CPB", "0") or 0) or default_up_cpb
            if up_kw_env == 0 and kt_up % 3 == 0 and up_cpb >= 8 and up_kw >= 6:
                up_kw = 3
            act = moe_relu2.up_relu2_fast(
                h_exp,
                self.pack,
                ids,
                scores,
                k_tot,
                cpb=up_cpb,
                kw=up_kw,
                xrows=2,
                fidelity=exp_fid,
                memory_config=l1,
            )
            if h_exp is not h:
                ttnn.deallocate(h_exp)
            ttnn.deallocate(scores)
            dn_kw_env = int(os.environ.get("TENSIX_MOE_DN_KW", "0") or 0)
            dn_kw_eff = (
                min(dn_kw_env, it_dn) if dn_kw_env > 0 else (dn_kw if dn_kw >= 4 else min(4, it_dn))
            )
            dn_ring = int(os.environ.get("TENSIX_MOE_DN_RING", "2") or 2)
            mesh_tp = getattr(self, "mesh_tp", False)
            use_dn_dense = bool(
                dense_out
                and n_sh > 0
                and self.fc2 is None
                and ((mesh_tp and not reduce) or not mesh_tp)
            )
            use_res_in_dn = (
                residual is not None
                and n_sh > 0
                and self.fc2 is None
                and residual.dtype == ttnn.bfloat16
                and residual.layout == ttnn.TILE_LAYOUT
                and not mesh_tp
                and not use_dn_dense
            )
            routed_exp = moe_fast.down_fast(
                act,
                self.pack,
                ids,
                k_tot,
                kw=dn_kw_eff,
                ring=dn_ring,
                share=0.50,
                xrows=2,
                compact=True,
                fidelity=exp_fid,
                memory_config=l1,
                residual=residual if use_res_in_dn else None,
                dense_out=use_dn_dense,
            )
            ttnn.deallocate(act)
            ttnn.deallocate(ids)
            if self.fc2 is not None:
                routed = _linear(routed_exp, self.fc2, mc=l1)
                ttnn.deallocate(routed_exp)
            else:
                routed = routed_exp
            if n_sh > 0:
                if mesh_tp and not reduce:
                    return routed
                if mesh_tp:
                    return ops.all_reduce_fast(
                        ops.rows(routed, 1),
                        residual=(
                            ops.rows(residual, 1)
                            if (residual is not None and not use_res_in_dn)
                            else None
                        ),
                        mc=l1,
                    )
                if residual is not None and not use_res_in_dn:
                    out = ttnn.add(routed, residual, dtype=ttnn.bfloat16, memory_config=l1)
                    ttnn.deallocate(routed)
                    return out
                return routed
            if isinstance(self.shared_up, kernels.Weight) and self.shared_up.can_relu2(h):
                sh_act = self.shared_up.call_relu2(h, ops.fidelity_for(self.sh_up_fmt), l1)
            else:
                sh_up = _linear(h, self.shared_up, mc=l1)
                sh_act = self._activate(sh_up, mc=l1)
                ttnn.deallocate(sh_up)
            sh_fast = (
                isinstance(self.shared_down, kernels.Weight)
                and getattr(self.shared_down, "_fast", None) is not None
            )
            if mesh_tp and sh_fast and getattr(self.shared_down, "mesh_axis", "none") == "row":
                use_sh_dense = bool(dense_out and not reduce)
                partial = self.shared_down(
                    sh_act,
                    ops.fidelity_for(self.sh_dn_fmt),
                    l1,
                    residual=ops.rows(routed, 1),
                    dense_out=use_sh_dense,
                )
                ttnn.deallocate(sh_act)
                ttnn.deallocate(routed)
                if not reduce:
                    return partial
                return ops.all_reduce_fast(
                    ops.rows(partial, 1),
                    residual=(ops.rows(residual, 1) if residual is not None else None),
                    mc=l1,
                )
            if not mesh_tp and dense_out and residual is None and sh_fast:
                out = self.shared_down(
                    sh_act,
                    ops.fidelity_for(self.sh_dn_fmt),
                    l1,
                    residual=ops.rows(routed, 1),
                    dense_out=True,
                )
                ttnn.deallocate(sh_act)
                ttnn.deallocate(routed)
                return out
            if mesh_tp:
                routed = ops.all_reduce_fast(ops.rows(routed, 1), mc=l1)
            if residual is not None and not use_res_in_dn:
                acc = ttnn.add(routed, residual, dtype=ttnn.bfloat16, memory_config=l1)
                ttnn.deallocate(routed)
            else:
                acc = routed
            out = _linear(sh_act, self.shared_down, mc=l1, residual=acc)
            ttnn.deallocate(sh_act)
            ttnn.deallocate(acc)
            return out

        h_pad = h
        if rows < TILE:
            padding = [(0, 0), (0, 0), (0, TILE - rows), (0, 0)]
            h_pad = ttnn.to_layout(
                ttnn.pad(ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT), padding, 0.0), ttnn.TILE_LAYOUT
            )
        logits = _linear(h_pad, self.gate, router=True)
        opts = {
            "layout": ttnn.TILE_LAYOUT,
            "device": h.device(),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        }
        ids = ttnn.zeros((1, 1, TILE, n_picks), dtype=ttnn.uint16, **opts)
        scores = ttnn.zeros((1, 1, TILE, n_picks), dtype=ttnn.bfloat16, **opts)
        extra = {"experts": n_exp} if (getattr(c, "puzzle", False) or n_exp % TILE != 0) else {}
        moe8.route(
            logits,
            ids,
            scores,
            n_picks,
            kind="sigmoid",
            bias=self.bias,
            norm=True,
            scale=c.scale,
            **extra,
        )
        ttnn.deallocate(logits)
        h_exp = _linear(h_pad, self.fc1) if self.fc1 is not None else h_pad
        act = moe_relu2.up_relu2_rows(
            h_exp, self.pack, ids, scores, n_picks, rows, kw=up_kw, fidelity=exp_fid
        )
        if h_exp is not h_pad:
            ttnn.deallocate(h_exp)
        if h_pad is not h:
            ttnn.deallocate(h_pad)
        ttnn.deallocate(scores)
        routed_exp = moe8.down_rows(
            act, self.pack, ids, n_picks, rows, kw=dn_kw, fidelity=exp_fid
        )
        ttnn.deallocate(act)
        ttnn.deallocate(ids)
        if self.fc2 is not None:
            routed = _linear(routed_exp, self.fc2)
            ttnn.deallocate(routed_exp)
        else:
            routed = routed_exp
        if getattr(self, "mesh_tp", False):
            sh_up = _local_linear(h, self.shared_up, self.sh_up_fmt)
            sh_act = self._activate(sh_up)
            ttnn.deallocate(sh_up)
            shared = ops.linear(
                sh_act, self.shared_down, ops.fidelity_for(self.sh_dn_fmt), reduce=False
            )
            ttnn.deallocate(sh_act)
            out_part = ttnn.add(_rows(routed, 0, rows), ops.rows(shared, rows), dtype=ttnn.bfloat16)
            ttnn.deallocate(routed)
            ttnn.deallocate(shared)
            out = ops.all_reduce_fast(out_part, mc=ttnn.DRAM_MEMORY_CONFIG)
            return out
        sh_up = _linear(h, self.shared_up)
        sh_act = self._activate(sh_up)
        ttnn.deallocate(sh_up)
        shared = _linear(sh_act, self.shared_down)
        ttnn.deallocate(sh_act)
        out = ttnn.add(_rows(routed, 0, rows), shared, dtype=ttnn.bfloat16)
        ttnn.deallocate(routed)
        ttnn.deallocate(shared)
        return out

    def _chunk(self, h, *, residual=None, reduce=True, dense_out=False):
        import ttnn

        if getattr(self, "pack", None) is not None:
            return self._chunk_banked(h, residual=residual, reduce=reduce, dense_out=dense_out)
        rows = h.shape[-2]
        n_exp = self._n_experts
        routed_w = self._routed_width
        coefficients, mask = self._route(h)
        h_exp = _linear(h, self.fc1) if self.fc1 is not None else h
        kw = {
            "sparsity": mask,
            "is_input_b_sparse": True,
            "dtype": ttnn.bfloat16,
            "compute_kernel_config": self.compute,
        }
        up = ttnn.sparse_matmul(ops.rows(h_exp, TILE), self.up, program_config=self.up_plan, **kw)
        if h_exp is not h:
            ttnn.deallocate(h_exp)
        activated = self._activate(ttnn.reshape(up, (1, n_exp, TILE, routed_w)))
        down = ttnn.sparse_matmul(
            activated, self.down, program_config=self.down_plan, is_input_a_sparse=True, **kw
        )
        scale = ttnn.reshape(ttnn.transpose(coefficients, -2, -1), (1, n_exp, rows, 1))
        weighted = ttnn.multiply(_rows(down, 0, rows), scale, dtype=ttnn.float32)
        routed_exp = ttnn.sum(weighted, dim=1, keepdim=True)
        routed = routed_exp
        if self.fc2 is not None:
            latent = ttnn.typecast(routed_exp, ttnn.bfloat16)
            ttnn.deallocate(routed_exp)
            routed = _linear(latent, self.fc2)
            ttnn.deallocate(latent)
        shared = _linear(self._activate(_linear(h, self.shared_up)), self.shared_down)
        out = ttnn.add(routed, shared, dtype=ttnn.bfloat16)
        if residual is not None:
            out = ttnn.add(residual, out, dtype=ttnn.bfloat16)
        return out

    def _prefill_grouped(self, h, *, residual=None):
        import ttnn
        from moe import moe_grouped

        c = self.cfg
        logits = _linear(h, self.gate, router=True)
        routed, _ = moe_grouped.moe(
            h,
            self.pack,
            logits,
            self._picks,
            act="relu2",
            route_kw={
                "kind": "sigmoid",
                "bias": self.bias,
                "groups": (1, 1),
                "norm": True,
                "scale": c.scale,
            },
            fidelity="hifi3",
            rows_per_call=512,
            nocs=2,
        )
        ttnn.deallocate(logits)
        if getattr(self, "mesh_tp", False):
            sh_up = _local_linear(h, self.shared_up, self.sh_up_fmt)
            sh_act = self._activate(sh_up)
            ttnn.deallocate(sh_up)
            shared = ops.linear(
                sh_act, self.shared_down, ops.fidelity_for(self.sh_dn_fmt), reduce=False
            )
            ttnn.deallocate(sh_act)
            out_part = ttnn.add(routed, ops.rows(shared, h.shape[-2]), dtype=ttnn.bfloat16)
            ttnn.deallocate(routed)
            ttnn.deallocate(shared)
            out = ops.all_reduce_fast(out_part, mc=ttnn.DRAM_MEMORY_CONFIG)
        else:
            sh_up = _linear(h, self.shared_up)
            sh_act = self._activate(sh_up)
            ttnn.deallocate(sh_up)
            shared = _linear(sh_act, self.shared_down)
            ttnn.deallocate(sh_act)
            out = ttnn.add(routed, shared, dtype=ttnn.bfloat16)
            ttnn.deallocate(routed)
            ttnn.deallocate(shared)
        if residual is not None:
            out2 = ttnn.add(residual, out, dtype=ttnn.bfloat16)
            ttnn.deallocate(out)
            out = out2
        return out

    def __call__(self, h, pos=None, *, residual=None, reduce=True, dense_out=False):
        if h.shape[-2] == 1:
            return self._chunk(h, residual=residual, reduce=reduce, dense_out=dense_out)
        if (
            getattr(self, "pack", None) is not None
            and h.shape[-2] > TILE
            and self._picks <= 8
            and self.latent_size is None
            and os.environ.get("TENSIX_MOE_GROUPED_RELU2", "1") != "0"
        ):
            return self._prefill_grouped(h, residual=residual)
        return _join(
            [
                self._chunk(_rows(h, i, min(TILE, h.shape[-2] - i)))
                for i in range(0, h.shape[-2], TILE)
            ]
        )


class DenseMLP:
    """The dense block: down(relu(up(x))^2), with no gate projection."""

    def __init__(self, model, w):
        self.up, self.down = (w.matrix(d + "_proj") for d in ("up", "down"))

    def __call__(self, h, pos=None, *, residual=None, reduce=True, dense_out=False):
        import ttnn

        if h.shape[-2] == 1 and kernels.enabled():
            l1 = ttnn.L1_MEMORY_CONFIG
            u = _linear(h, self.up, mc=l1)
            r = ttnn.relu(u, memory_config=l1)
            ttnn.deallocate(u)
            a = ttnn.square(r, memory_config=l1)
            ttnn.deallocate(r)
            out = _linear(
                a, self.down, mc=l1, residual=residual, reduce=reduce, dense_out=dense_out
            )
            ttnn.deallocate(a)
            return out
        return _linear(ttnn.square(ttnn.relu(_linear(h, self.up))), self.down, residual=residual)


MIXERS = {MAMBA: Mamba, ATTENTION: Attention, MOE: MoE, MLP: DenseMLP}


class Layer:
    """A pre-normalized block with one mixer and one bf16 residual add."""

    def __init__(self, model, i):
        c, ex = model.cfg, model.export
        self.kind, self.eps = c.types[i], c.eps
        self.norm = ops.norm_weight(model.device, ex.get(f"{ex.prefix}layers.{i}.norm.weight"))
        self.mixer = MIXERS[self.kind](model, LayerWeights(model, i))

    def prefill(self, x, start=0, *, mamba_prefill=None):
        import ttnn

        h = ops.rows(ops.rms_norm(x, self.norm, self.eps), x.shape[-2])
        if self.kind == ATTENTION:
            y = self.mixer.prefill(h, start)
        elif self.kind == MAMBA and mamba_prefill is not None:
            y = self.mixer(h, prefill=mamba_prefill)
        else:
            y = self.mixer(h)
        return ttnn.add(x, y, dtype=ttnn.bfloat16)

    def decode(self, x, pos):
        import ttnn

        h = ops.rows(ops.rms_norm(x, self.norm, self.eps), 1)
        if kernels.enabled():
            out = self.mixer(h, pos, residual=x)
            ttnn.deallocate(h)
            return out
        y = self.mixer(h, pos)
        return ttnn.add(x, y, dtype=ttnn.bfloat16)


class NemotronH(Qwen3):
    """Eager and traced single-sequence runner sharing embedding, head and decode layouts with Qwen3."""

    _mamba_requested = False
    _mamba_kernels = None
    _chunk_prompt = False

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        import ttnn

        self.trace, self._trace = bool(trace), None
        self._trace_in = self._trace_out = None
        self.export, self.device, self.cfg = export, device, export.layout.cfg
        self.max_seq, self.length = max_seq, 0
        if max_seq <= 0 or max_seq % TILE or max_seq > self.cfg.max_seq:
            raise ValueError(f"max_seq={max_seq}: expected whole tiles up to {self.cfg.max_seq}")
        ids = sorted(set(range(self.cfg.layers) if layers is None else layers))
        if any(i < 0 or i >= self.cfg.layers for i in ids):
            raise ValueError(f"layers {ids} outside the configured schedule")
        self.info = info(device)
        self.n_chips = n_chips = chips(device)
        c = self.cfg
        if (
            _mamba_chunk_prefill_enabled()
            and n_chips == 1
            and self.info.arch == "blackhole"
            and head
            and len(ids) == c.layers
            and supported_export(export, c)
            and kernels.enabled()
        ):
            self._mamba_requested = True
            self._mamba_kernels = load_kernels()
            self._mamba_replicas, self._mamba_constants = {}, {}
        routed_tp_ok = (
            all(c.layer_routed(i) % TILE == 0 for i in ids if c.types[i] == MOE)
            if c.puzzle
            else (c.routed == 0 or c.routed % TILE == 0)
        )
        tp_ok = (
            n_chips > 1
            and kernels.enabled()
            and c.groups % n_chips == 0
            and c.ssm_heads % n_chips == 0
            and (
                (c.heads % n_chips == 0 and c.kv_heads % n_chips == 0)
                or ops.tp_head_plan(c.heads, c.kv_heads, c.head_dim, n_chips) is not None
            )
            and routed_tp_ok
            and (c.shared == 0 or (c.shared // TILE) % n_chips == 0)
        )
        if c.puzzle and n_chips > 1 and (
            not tp_ok
            or kernels.fast_linear_mod() is None
            or os.environ.get("TENSIX_MESH_FAST_LINEAR", "1") == "0"
        ):
            raise ValueError("Nemotron-H-Puzzle requires tile-aligned tensor parallel weights and mesh fast_linear")
        self.tp_chips = n_chips if tp_ok else 1
        if n_chips == 1:
            make_plan = export.layout.plan
            if self._mamba_kernels is not None:
                make_plan = export.layout._plan_with_workspace
            plan = make_plan(
                ids,
                head,
                max_seq,
                self.info.dram_banks,
                kernels.enabled(),
                wide_taps=self.info.arch == "wormhole_b0",
            )
            if self._mamba_kernels is not None:
                plan, self._mamba_workspace = plan
            plan.admit(ttnn.get_memory_view(device, ttnn.BufferType.DRAM))
        self._mcs = {}
        self.mcs = self.decode_configs(1)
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
            self.final_norm = ops.norm_weight(device, export.get(export.prefix + "norm_f.weight"))
            w = export.get(export.head_name)
            if kernels.enabled():
                fallback = {"fmt": export.head_format} if c.puzzle else {}
                if w.shape[-1] % TILE == 0:
                    try:
                        fh_kw = {"fmt": export.head_format}
                        if c.puzzle and export.head_format == "bfp8":
                            fh_kw["bfp4_scan"] = False
                        self.khead = kernels.FastHead(device, w, None, **fh_kw)
                    except (ImportError, ValueError, RuntimeError, TypeError):
                        self.khead = kernels.Head(device, w, pack_blocks=True, **fallback)
                else:
                    self.khead = kernels.Head(device, w, pack_blocks=True, **fallback)
            else:
                self.head = ops.matrix(device, w, export.head_format, kernel=False)

    def packed_equal(self, i, proj, name):
        """Compare one indexed matrix against its real resident layout, including fused columns,
        both halves of the Mamba input, latent projections, individual expert batches and the head.
        """
        import ttnn

        part = self.export.part(name)

        def equal(matrix, start=0):
            if isinstance(matrix, kernels.Weight):
                if matrix._fast is not None:
                    from dense_reader import fast_linear

                    values = fast_linear.unpack_weight(matrix._fast)
                else:
                    values = weights.unpack(matrix.t).reshape(-1, matrix.t.shape[-1]).T[: matrix.n]
                return torch.equal(values, part[start : start + len(values)].float())
            values = weights.unpack(matrix).reshape(-1, matrix.shape[-1]).T
            return torch.equal(values, part[start : start + len(values)].float())

        if i is None:
            if self.khead is None:
                return all(
                    equal(self.head[:, j : j + 4096], j) for j in range(0, self.cfg.vocab, 4096)
                )
            head = self.khead.head
            if hasattr(head, "packed"):
                if (  # noqa: SIM103
                    head.rows_t is not None
                    and not torch.equal(
                        ttnn.to_torch(head.rows_t[: self.cfg.vocab]), part[: self.cfg.vocab]
                    )
                ):
                    return False
                return True
            for j, (block, _) in enumerate(head.blocks):
                start = j * head.step
                count = min(head.step, self.cfg.vocab - start)
                if count <= 0:
                    break
                block = ttnn.to_memory_config(block, ttnn.DRAM_MEMORY_CONFIG)
                if not equal(block[..., :count], start):
                    return False
                if not torch.equal(
                    ttnn.to_torch(head.rows_t[start : start + count]), part[start : start + count]
                ):
                    return False
            return True
        layer = self.layers[i]
        mix, c = layer.mixer, self.cfg
        if layer.kind == MAMBA:
            if proj != "mixer.in_proj":
                return equal(mix.out)
            if getattr(mix, "win_fused", None) is not None:
                expected = torch.cat([part[c.inner :], part[: c.inner]], dim=0).float()
                mat = mix.win_fused
                if isinstance(mat, kernels.Weight):
                    if mat._fast is not None:
                        from dense_reader import fast_linear

                        values = fast_linear.unpack_weight(mat._fast)
                    else:
                        values = weights.unpack(mat.t).reshape(-1, mat.t.shape[-1]).T[: mat.n]
                else:
                    values = weights.unpack(mat).reshape(-1, mat.shape[-1]).T
                return torch.equal(values, expected)
            return equal(mix.z) and equal(mix.xd, c.inner)
        if layer.kind == ATTENTION:
            if proj == "mixer.o_proj":
                return equal(mix.out)
            q, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
            lo, hi = {
                "mixer.q_proj": (0, q),
                "mixer.k_proj": (q, q + kv),
                "mixer.v_proj": (q + kv, q + 2 * kv),
            }[proj]
            if isinstance(mix.qkv, kernels.Weight) and mix.qkv._fast is not None:
                from dense_reader import fast_linear

                values = fast_linear.unpack_weight(mix.qkv._fast)[lo:hi]
                return torch.equal(values, part[: len(values)].float())
            return equal(mix.qkv[..., lo:hi])
        if layer.kind == MLP:
            return equal(getattr(mix, proj.removeprefix("mixer.").removesuffix("_proj")))
        if proj == "mixer.fc1_latent_proj":
            return equal(mix.fc1)
        if proj == "mixer.fc2_latent_proj":
            return equal(mix.fc2)
        _, group, *suffix = proj.split(".")
        direction = suffix[-1].removesuffix("_proj")
        if group == "experts":
            e = int(suffix[0])
            if getattr(mix, "pack", None) is not None:
                from moe import moe_relu2

                values = moe_relu2.unpack_relu2_expert(mix.pack, e, direction).T
                return torch.equal(values, part[: len(values)].float())
            return equal(getattr(mix, direction)[:, e : e + 1, :, :])
        return equal(getattr(mix, "shared_" + direction))

    def _reset(self):
        self.length = 0
        for layer in self.layers.values():
            if layer.kind == MAMBA:
                layer.mixer.reset()

    def prefill_layers(self, x, start=0):
        """Pass one prompt chunk through the loaded blocks at its absolute starting position."""
        for layer in self.layers.values():
            x = layer.prefill(x, start)
        return x

    @property
    def last_mamba_prefill(self):
        return getattr(self, "_last_mamba_prefill", {"path": "recurrent", "scan_calls": 0})

    def _admit_mamba_prefill(self, rows):
        if self._mamba_kernels is None:
            reason = "kernel preparation unavailable"
        elif rows < TILE:
            reason = "prompt needs at least one full tile"
        else:
            try:
                return PromptPrefill(self, rows)
            except PrefillCapacityError as exc:
                import ttnn

                reason = str(exc)
                for cache in (self._mamba_replicas, self._mamba_constants):
                    for tensor in cache.values():
                        ttnn.deallocate(tensor)
                    cache.clear()
        self._last_mamba_prefill = {"path": "recurrent", "scan_calls": 0, "reason": reason}
        logger.info("Mamba prefill path recurrent (%s)", reason)
        return None

    def _prefill_rows(self, tokens, plan=None):
        if not 0 < len(tokens) <= self.max_seq:
            raise ValueError(f"prompt length {len(tokens)} outside 1..{self.max_seq}")
        for start in range(0, len(tokens), self.cfg.chunk):
            chunk = tokens[start : start + self.cfg.chunk]
            x = self.embed(self.ids(chunk), rows=len(chunk))
            if plan is None:
                x = self.prefill_layers(x, start)
            else:
                for layer in self.layers.values():
                    if layer.kind == MAMBA:
                        x = layer.prefill(x, start, mamba_prefill=plan)
                    else:
                        x = layer.prefill(x, start)
        return self.greedy(_rows(x, len(chunk) - 1, 1), 1)[0]

    def prefill(self, tokens):
        """Start a new prompt. Only real rows advance history, including in the final chunk."""
        self.release_trace()
        plan = None
        if self._mamba_requested:
            self._chunk_prompt = False
            rows = len(tokens)
            if 0 < rows <= self.max_seq:
                plan = self._admit_mamba_prefill(rows)
        if plan is None:
            self._reset()
            token = self._prefill_rows(tokens)
        else:
            self.length = 0
            self._chunk_prompt = True
            self._last_mamba_prefill = {
                "path": "chunked",
                "scan_calls": 0,
                "admission": plan.admission,
            }
            logger.info("Mamba prefill path chunked")
            try:
                plan.begin()
                token = self._prefill_rows(tokens, plan)
                plan.publish(self)
            except BaseException as error:
                self._discard_prompt()
                try:
                    plan.discard()
                except Exception as cleanup:  # noqa: BLE001 - Keep the first error.
                    error.add_note(f"Mamba prefill buffer cleanup also failed: {cleanup!r}")
                raise
            finally:
                self._last_mamba_prefill["scan_calls"] = plan.scan_calls
        self.length = len(tokens)
        return token

    def _discard_prompt(self):
        self._chunk_prompt = False
        self.length = 0  # Also invalidates every position in the paged KV cache.
        try:
            self.release_trace()
        except Exception:
            logger.exception("Failed to release the discarded decode trace")
        finally:
            self._trace = self._trace_in = self._trace_out = None
            for attr in (
                "_trace_hist",
                "_trace_posu",
                "_trace_merged_out",
                "_trace_aa",
                "_trace_next",
            ):
                setattr(self, attr, None)
            for layer in self.layers.values():
                if layer.kind == MAMBA:
                    layer.mixer.history = layer.mixer.state = None

    def _position(self, pos):
        import ttnn

        return ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), device=self.device)

    def decode_layers(self, x, pos):
        """Advance each loaded mixer by one real token at pos."""
        cur = self._position(pos)
        for layer in self.layers.values():
            x = layer.decode(x, cur)
        return x

    def _can_1c_dense(self):
        return (
            self.tp_chips == 1
            and kernels.enabled()
            and bool(self.layers)
            and getattr(self, "final_norm", None) is not None
            and os.environ.get("TENSIX_1C_DENSE_NORM", "1") != "0"
            and all(
                (
                    l.kind != MOE
                    or getattr(l.mixer, "shared_folded_n", 0) > 0
                    or (
                        getattr(l.mixer, "pack", None) is not None
                        and isinstance(getattr(l.mixer, "shared_down", None), kernels.Weight)
                        and getattr(l.mixer.shared_down, "_fast", None) is not None
                    )
                )
                and (
                    l.kind != MLP
                    or getattr(getattr(l.mixer, "down", None), "_fast", None) is not None
                )
                and (
                    l.kind not in (MAMBA, ATTENTION)
                    or getattr(getattr(l.mixer, "out", None), "_fast", None) is not None
                )
                for l in self.layers.values()
            )
        )

    def _can_tp2_r2n(self):
        return (
            self.tp_chips == 2
            and kernels.enabled()
            and bool(self.layers)
            and getattr(self, "final_norm", None) is not None
            and os.environ.get("TENSIX_TP2_FUSE_R2N", "1") != "0"
            and all(
                (
                    l.kind == MOE
                    and getattr(l.mixer, "mesh_tp", False)
                    and (
                        getattr(l.mixer, "shared_folded_n", 0) > 0
                        or (
                            getattr(l.mixer, "pack", None) is not None
                            and isinstance(getattr(l.mixer, "shared_down", None), kernels.Weight)
                            and getattr(l.mixer.shared_down, "_fast", None) is not None
                            and getattr(l.mixer.shared_down, "mesh_axis", "none") == "row"
                        )
                    )
                )
                or (
                    l.kind in (MAMBA, ATTENTION)
                    and getattr(getattr(l.mixer, "out", None), "mesh_split", False)
                    and getattr(getattr(l.mixer, "out", None), "mesh_axis", "none") == "row"
                )
                or (
                    l.kind == MLP
                    and getattr(getattr(l.mixer, "down", None), "mesh_split", False)
                    and getattr(getattr(l.mixer, "down", None), "mesh_axis", "none") == "row"
                )
                for l in self.layers.values()
            )
        )

    def _can_tp4_rar(self):
        fa = kernels.bh_fast_aux_mod() if kernels.enabled() else None
        return (
            self.tp_chips == 4
            and kernels.enabled()
            and bool(self.layers)
            and getattr(self, "final_norm", None) is not None
            and os.environ.get("TENSIX_CCL_RAR_V2", "1") != "0"
            and fa is not None
            and hasattr(fa, "reduce_add_rmsnorm_v2")
            and all(
                (
                    l.kind == MOE
                    and getattr(l.mixer, "mesh_tp", False)
                    and (
                        getattr(l.mixer, "shared_folded_n", 0) > 0
                        or (
                            getattr(l.mixer, "pack", None) is not None
                            and isinstance(getattr(l.mixer, "shared_down", None), kernels.Weight)
                            and getattr(l.mixer.shared_down, "_fast", None) is not None
                            and getattr(l.mixer.shared_down, "mesh_axis", "none") == "row"
                        )
                    )
                )
                or (
                    l.kind in (MAMBA, ATTENTION)
                    and getattr(getattr(l.mixer, "out", None), "mesh_split", False)
                    and getattr(getattr(l.mixer, "out", None), "mesh_axis", "none") == "row"
                )
                or (
                    l.kind == MLP
                    and getattr(getattr(l.mixer, "down", None), "mesh_split", False)
                    and getattr(getattr(l.mixer, "down", None), "mesh_axis", "none") == "row"
                )
                for l in self.layers.values()
            )
        )

    def _decode_step(self, ids, cur):
        import ttnn

        l1 = ttnn.L1_MEMORY_CONFIG
        x = self.embed(ids, rows=1)
        if kernels.enabled():
            x_l1 = ttnn.to_memory_config(x, l1)
            ttnn.deallocate(x)
            x = x_l1
        if self._can_tp2_r2n():
            from dense_reader import fast_rmsnorm as _frn

            r2n_c = int(os.environ.get("TENSIX_R2N_CORES", "0") or 0) or None
            use_dccl = os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
            layers_l = list(self.layers.values())
            h = ops.rows(ops.rms_norm(x, layers_l[0].norm, self.cfg.eps, mc=l1), 1)
            for idx_k, layer in enumerate(layers_l):
                y_part = layer.mixer(h, cur, reduce=False, dense_out=use_dccl)
                ttnn.deallocate(h)
                y_all = ops.all_gather(y_part, dim=3, memory_config=l1, **ops._ccl_kwargs(ttnn))
                ttnn.deallocate(y_part)
                next_w = layers_l[idx_k + 1].norm if idx_k + 1 < len(layers_l) else self.final_norm
                x_new, h = _frn.reduce2_add_rmsnorm(
                    y_all,
                    x,
                    next_w,
                    self.cfg.eps,
                    cores=r2n_c,
                    memory_config=l1,
                    dense_in=use_dccl,
                    dense_x_out=use_dccl,
                )
                ttnn.deallocate(y_all)
                ttnn.deallocate(x)
                x = x_new
            ttnn.deallocate(x)
            top = self._head_top1(h)
            ttnn.deallocate(h)
            return top
        if self._can_tp4_rar():
            layers_l = list(self.layers.values())
            h = ops.rows(ops.rms_norm(x, layers_l[0].norm, self.cfg.eps, mc=l1), 1)
            for idx_k, layer in enumerate(layers_l):
                y_local = ops.rows(layer.mixer(h, cur, reduce=False), 1)
                ttnn.deallocate(h)
                next_w = layers_l[idx_k + 1].norm if idx_k + 1 < len(layers_l) else self.final_norm
                x_new, h = ops.reduce_add_rmsnorm_fast(y_local, x, next_w, self.cfg.eps, mc=l1)
                ttnn.deallocate(x)
                x = x_new
            ttnn.deallocate(x)
            top = self._head_top1(h)
            ttnn.deallocate(h)
            return top
        if self._can_1c_dense():
            from dense_reader import fast_rmsnorm as _frn

            if hasattr(_frn, "dense_add_rmsnorm"):
                r2n_c = int(os.environ.get("TENSIX_R2N_CORES", "0") or 0) or None
                layers_l = list(self.layers.values())
                h = ops.rows(ops.rms_norm(x, layers_l[0].norm, self.cfg.eps, mc=l1), 1)
                for idx_k, layer in enumerate(layers_l):
                    y_d = layer.mixer(h, cur, dense_out=True)
                    ttnn.deallocate(h)
                    next_w = (
                        layers_l[idx_k + 1].norm if idx_k + 1 < len(layers_l) else self.final_norm
                    )
                    x_new, h = _frn.dense_add_rmsnorm(
                        y_d,
                        x,
                        next_w,
                        self.cfg.eps,
                        cores=r2n_c,
                        memory_config=l1,
                        dense_x_out=True,
                    )
                    ttnn.deallocate(y_d)
                    ttnn.deallocate(x)
                    x = x_new
                ttnn.deallocate(x)
                top = self._head_top1(h)
                ttnn.deallocate(h)
                return top
        for layer in self.layers.values():
            nxt = layer.decode(x, cur)
            ttnn.deallocate(x)
            x = nxt
        top = self._top1(x)
        ttnn.deallocate(x)
        return top

    @contextmanager
    def _capture_decode(self):
        import ttnn

        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
        if self._chunk_prompt:
            self._trace = tid
        try:
            yield tid
        except BaseException as error:
            if self._chunk_prompt:
                try:
                    ttnn.end_trace_capture(self.device, tid, cq_id=0)
                except Exception as cleanup:  # noqa: BLE001 - Keep the first error.
                    error.add_note(f"Ending the discarded decode capture also failed: {cleanup!r}")
            raise
        ttnn.end_trace_capture(self.device, tid, cq_id=0)

    def decode_traced(self, token, pos):
        import ttnn

        if self.khead is not None and not hasattr(self.khead, "pick_device"):
            raise NotImplementedError("--trace with --kernels: this head does not support trace")
        if self._trace is None:
            host = (
                self.ids([token], device=False),
                ttnn.from_torch(torch.tensor([pos], dtype=torch.int32)),
            )
            self._trace_in = [ttnn.to_device(h, self.device) for h in host]
            self._trace_aa = None
            self._trace_hist = None
            self._trace_posu = None
            self._trace_merged_out = None
            self._trace_next = None
            top = self._decode_step(*self._trace_in)

            tok_ring = None
            if (
                os.environ.get("TENSIX_TRACED_AUTO_ADVANCE", "1") != "0"
                and self.khead is not None
                and hasattr(self.khead, "pick_device")
                and len(self._trace_in) == 2
                and pos + 1 < self.max_seq
                and hasattr(top, "dtype")
                and top.dtype == ttnn.uint32
            ):
                try:
                    from ple import tok_ring as _tr

                    tok_ring = _tr
                except ImportError:
                    tok_ring = None

            from ..device import chips as _chips

            n_ch = _chips(self.device)
            kh_ch = int(getattr(self.khead, "n_chips", 1)) if self.khead is not None else 1
            if tok_ring is not None and n_ch == 1 and kh_ch == 1 and hasattr(tok_ring, "advance"):
                ids, cur = self._trace_in
                if ids.dtype == ttnn.uint32 and cur.dtype == ttnn.int32:
                    out = self._read_top1(top)
                    self._trace_hist = tok_ring.history(self.device, 1)
                    self._trace_posu = ttnn.from_torch(
                        torch.tensor([[pos]], dtype=torch.int32),
                        dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=self.device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    tok_ring.advance(
                        cur, self._trace_posu, ids, self._trace_hist, self.max_seq, pick=top
                    )
                    with self._capture_decode() as tid:
                        self._trace_out = self._decode_step(*self._trace_in)
                        tok_ring.advance(
                            cur,
                            self._trace_posu,
                            ids,
                            self._trace_hist,
                            self.max_seq,
                            pick=self._trace_out,
                        )
                    self._trace = tid
                    self._trace_aa = "single"
                    self._trace_next = (out, pos + 1)
                    return out

            shard_v = int(getattr(getattr(self.khead, "head", None), "shard_vocab", 0))
            if (
                tok_ring is not None
                and n_ch > 1
                and kh_ch == n_ch
                and shard_v > 0
                and hasattr(tok_ring, "merge_advance")
                and os.environ.get("TENSIX_TRACED_MESH_ADVANCE", "1") != "0"
            ):
                ids, cur = self._trace_in
                if ids.dtype == ttnn.uint32 and cur.dtype == ttnn.int32:
                    self._trace_hist = tok_ring.history(self.device, 1)
                    self._trace_posu = ttnn.from_torch(
                        torch.tensor([[pos]], dtype=torch.int32),
                        dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=self.device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    self._trace_merged_out = ttnn.from_torch(
                        torch.zeros((1, 1, 32, 32), dtype=torch.int32),
                        dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=self.device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    ccl_kw = ops._ccl_kwargs(ttnn)
                    pick_all = ops.all_gather(
                        top, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG, **ccl_kw
                    )
                    tok_ring.merge_advance(
                        cur,
                        self._trace_posu,
                        ids,
                        self._trace_hist,
                        self.max_seq,
                        pick_all,
                        shard_v,
                        out=self._trace_merged_out,
                    )
                    ttnn.deallocate(pick_all)
                    s0 = ttnn.get_device_tensors(self._trace_merged_out)[0]
                    out = int(ttnn.to_torch(s0).reshape(32, 32)[0, 0].item()) & 0xFFFFFFFF
                    with self._capture_decode() as tid:
                        local_top = self._decode_step(*self._trace_in)
                        pick_all_t = ops.all_gather(
                            local_top, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG, **ccl_kw
                        )
                        tok_ring.merge_advance(
                            cur,
                            self._trace_posu,
                            ids,
                            self._trace_hist,
                            self.max_seq,
                            pick_all_t,
                            shard_v,
                            out=self._trace_merged_out,
                        )
                        ttnn.deallocate(pick_all_t)
                    self._trace_out = self._trace_merged_out
                    self._trace = tid
                    self._trace_aa = "mesh"
                    self._trace_next = (out, pos + 1)
                    return out

            out = self._read_top1(top)
            if self.khead is None:
                ttnn.deallocate(top)
            with self._capture_decode() as tid:
                self._trace_out = self._decode_step(*self._trace_in)
            self._trace = tid
            return out

        aa = getattr(self, "_trace_aa", None)
        if aa is not None:
            exp = getattr(self, "_trace_next", None)
            if exp is None or token != exp[0] or pos != exp[1]:
                host = (
                    self.ids([token], device=False),
                    ttnn.from_torch(torch.tensor([pos], dtype=torch.int32)),
                )
                for h, d in zip(host, self._trace_in):
                    ttnn.copy_host_to_device_tensor(h, d)
            ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
            if aa == "mesh":
                s0 = ttnn.get_device_tensors(self._trace_out)[0]
                out = int(ttnn.to_torch(s0).reshape(32, 32)[0, 0].item()) & 0xFFFFFFFF
            else:
                out = self._read_top1(self._trace_out)
            self._trace_next = (out, pos + 1)
            return out

        host = (
            self.ids([token], device=False),
            ttnn.from_torch(torch.tensor([pos], dtype=torch.int32)),
        )
        for h, d in zip(host, self._trace_in):
            ttnn.copy_host_to_device_tensor(h, d)
        ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
        return self._read_top1(self._trace_out)

    def decode(self, token, pos):
        """Extend the current sequence by one token and read the device's greedy choice."""
        if pos != self.length or not 0 < pos < self.max_seq:
            raise ValueError(f"decode position {pos}, length {self.length}, max_seq {self.max_seq}")
        self.length = 0  # an interrupted step needs a new prefill
        try:
            result = self._decode_one(token, pos)
        except BaseException:
            if self._chunk_prompt:
                self._discard_prompt()
            raise
        self.length = pos + 1
        return result

    def _decode_one(self, token, pos):
        if self.trace:
            result = self.decode_traced(token, pos)
        elif self._can_1c_dense() or self._can_tp2_r2n() or self._can_tp4_rar():
            import ttnn

            ids_t = self.ids([token])
            cur_t = self._position(pos)
            top = self._decode_step(ids_t, cur_t)
            result = self._read_top1(top)
            ttnn.deallocate(ids_t)
            ttnn.deallocate(cur_t)
            if getattr(self, "khead", None) is None:
                ttnn.deallocate(top)
        else:
            x = self.decode_layers(self.embed(self.ids([token]), rows=1), pos)
            result = self.greedy(x, 1)[0]
        return result

    def check_prefill(self, i, x, tokens):
        layer = self.layers[i]
        if layer.kind == MAMBA:
            layer.mixer.reset()
        return _join(
            [
                layer.prefill(_rows(x, start, min(self.cfg.chunk, len(tokens) - start)), start)
                for start in range(0, len(tokens), self.cfg.chunk)
            ]
        )

    def check_decode(self, i, x, token, p):
        return self.layers[i].decode(x, self._position(p))

    def verify(self, tokens, pos):
        raise NotImplementedError("Nemotron-H verify")

    def prefill_hidden(self, tokens):
        raise NotImplementedError("Nemotron-H MTP drafting")

    def commit(self, a):
        raise NotImplementedError("Nemotron-H rollback")
