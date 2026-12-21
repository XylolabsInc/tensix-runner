# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Gemma 4's routed GELU experts. The router compares FP32 logits on device. A BFP4 kernel
pack holds up then gate as tile pairs. Indexed TT-NN matmuls use gate then up at the export's
format. Both read the same folded down weights and return one weighted hidden row per token."""

import inspect
import math
import os
from pathlib import Path

import torch

from .. import kernels, ops, weights
from ..device import worker_grid
from ..export import ROUTER_VECTORS, ExportError

GU, DOWN = "experts.gate_up_proj", "experts.down_proj"
BRANCH_NORMS = (
    "pre_feedforward_layernorm_2",
    "post_feedforward_layernorm_1",
    "post_feedforward_layernorm_2",
)
TILE = ops.TILE
GROUPED_FIDELITIES = ("auto", "lofi", "hifi2", "hifi4")
GROUPED_MBS = (1, 2, 4)
GROUPED_NOCS = (1, 2)


def validate_grouped_options(*, mb=2, nocs=2, fidelity="auto"):
    """Validate grouped MoE prefill options before allocating device buffers."""
    if isinstance(mb, bool) or mb not in GROUPED_MBS:
        raise ValueError(f"GroupedWorkspace: mb must be one of {GROUPED_MBS}, got {mb!r}")
    if isinstance(nocs, bool) or nocs not in GROUPED_NOCS:
        raise ValueError(f"GroupedWorkspace: nocs must be one of {GROUPED_NOCS}, got {nocs!r}")
    if fidelity not in GROUPED_FIDELITIES:
        raise ValueError(
            f"GroupedWorkspace: fidelity must be one of {GROUPED_FIDELITIES}, got {fidelity!r}"
        )


def check_shape(ex, name, shape, *, expert=False):
    """Check the safetensors header without reading the tensor into host memory."""
    part = ex.part(name)
    actual = tuple(part.get_shape())
    if actual != shape:
        error = NotImplementedError if expert else ExportError
        raise error(f"{name}: shape {actual}, expected {shape}")
    if part.get_dtype() != "BF16":
        raise ExportError(f"{name}: expected stored BF16, got {part.get_dtype()}")


def check_moe_layer(ex, layer, c):
    """Validate both expert banks and the router before allocating any device weights."""
    h, e, i = c.dim, c.experts, c.expert_dim
    for proj, shape in ((GU, (e, 2 * i, h)), (DOWN, (e, h, i)), ("router.proj", (e, h))):
        fmt = ex.formats.get((layer, proj))
        if fmt is None:
            raise ExportError(f"layer {layer}: missing format for {proj}")
        if proj == "router.proj" and fmt != "bf16":
            raise NotImplementedError(f"layer {layer}: router projection at {fmt}")
        if proj != "router.proj" and fmt not in ("bfp4", "bfp8"):
            raise NotImplementedError(f"layer {layer}: expert format {fmt}")
        check_shape(ex, ex.name(layer, proj), shape, expert=proj != "router.proj")
    for proj, width in zip(ROUTER_VECTORS, (h, e), strict=True):
        if ex.formats.get((layer, proj), "bf16") != "bf16":
            raise ExportError(f"layer {layer}: {proj} must be bf16")
        check_shape(ex, ex.name(layer, proj), (width,))
    for norm in BRANCH_NORMS:
        check_shape(ex, ex.name(layer, norm), (h,))
    prefix = f"{ex.prefix}layers.{layer}."
    known = {ex.name(layer, proj) for proj in (GU, DOWN, "router.proj", *ROUTER_VECTORS)}
    for name in ex.weight_map:
        if (
            name.startswith((prefix + "experts.", prefix + "router.", prefix + "shared_expert"))
            and name not in known
        ):
            raise NotImplementedError(f"layer {layer}: unsupported MoE parameter {name}")
    scales = ex.get(ex.name(layer, "router.per_expert_scale"))
    entries = ex.manifest["layers"][str(layer)]
    entry = entries.get(
        "router.per_expert_scale", entries.get("router.per_expert_scale.weight", {})
    )
    folded = isinstance(entry, dict) and any(
        k in entry for k in ("folded_into", "written_as", "original")
    )
    if folded:
        target = entry.get("folded_into")
        original = entry.get("original")
        if (
            not isinstance(target, str)
            or target.split(" ", 1)[0] not in (DOWN, ex.name(layer, DOWN))
            or entry.get("written_as") != 1.0
            or not isinstance(original, list)
            or len(original) != e
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in original)
            or not torch.all(scales == 1)
        ):
            raise ExportError(f"layer {layer}: inconsistent folded router.per_expert_scale")
    elif not torch.all(scales == 1):
        raise NotImplementedError(f"layer {layer}: unfolded non-unit expert scales")


def expert_matrices(ex, layer, proj, c):
    """Yield each stored 2D projection in expert order, reading only its slice of the shard."""
    part = ex.part(ex.name(layer, proj))
    for e in range(c.experts):
        if proj == GU:
            yield f"expert {e} gate", part[e, : c.expert_dim, :]
            yield f"expert {e} up", part[e, c.expert_dim :, :]
        else:
            yield f"expert {e} down", part[e, :, :]


def check_vectors(ex, layers, host, device):
    """Check the two BF16 vectors as stored, including a DRAM round trip for a device check."""
    for layer in layers:
        for proj in ROUTER_VECTORS:
            v = ex.get(ex.name(layer, proj))
            if host:
                got = v.bfloat16()
            else:
                import ttnn

                t = ttnn.as_tensor(
                    v.reshape(1, -1),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG if device is not None else None,
                )
                got = ttnn.to_torch(t).reshape(v.shape)
            yield f"layer {layer} {proj}", torch.equal(got, v)


def _bank(ex, layer, proj, c, *, up_first):
    """Transpose each expert independently into the host staging bank for one device upload."""
    h, i = c.dim, c.expert_dim
    shape = (h, 2 * i) if proj == GU else (i, h)
    bank = torch.empty((c.experts, *shape), dtype=torch.bfloat16)
    part = ex.part(ex.name(layer, proj))
    for e in range(c.experts):
        if proj == GU and up_first:
            bank[e, :, :i] = part[e, i:, :].T
            bank[e, :, i:] = part[e, :i, :].T
        else:
            bank[e] = part[e, :, :].T
    return bank


def kernel_route(c):
    """Whether the public row router can represent the selected expert set and its IDs."""
    return kernels.enabled() and c.experts % TILE == 0 and c.experts <= 1024 and c.top_k <= 16


def kernel_pack(ex, layer, c, banks):
    """Use the paired kernel pack for layers whose two banks share BFP4 or BFP8."""
    fmt = ex.formats[layer, GU]
    return (
        kernel_route(c)
        and banks <= 16
        and fmt in ("bfp4", "bfp8")
        and ex.formats[layer, DOWN] == fmt
    )


def _load_host_pack(cdir):
    import json

    import numpy as np

    host = json.loads((cdir / "meta.json").read_text())
    for k in ("gu_data", "dn_data", "table"):
        host[k] = np.load(cdir / f"{k}.npy", mmap_mode="r")
    return host


def _save_host_pack(cdir, host):
    import json

    import numpy as np

    cdir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for k, v in host.items():
        if k in ("gu_data", "dn_data", "table"):
            continue
        if k == "dtype":
            meta[k] = "bfp8" if "BFLOAT8" in str(v) or str(v) == "bfp8" else "bfp4"
        else:
            meta[k] = v
    for k in ("gu_data", "dn_data", "table"):
        np.save(cdir / f"{k}.npy", np.ascontiguousarray(host[k]))
    (cdir / "meta.json").write_text(json.dumps(meta))


class ExpertBanks:
    """The layer's single resident representation, shared by every row and both attention phases."""

    def __init__(self, ex, layer, c, device):
        import ttnn

        from ..device import chips

        self.pack = None
        self.mesh_tp = False
        n_chips = chips(device) if device is not None else 1
        banks = device.dram_grid_size()
        nb = banks.x * banks.y
        if kernel_pack(ex, layer, c, nb):
            fmt = ex.formats[layer, GU]
            dt = ttnn.bfloat8_b if fmt == "bfp8" else ttnn.bfloat4_b
            mc_root = os.environ.get("TENSIX_MOE_CACHE") or os.environ.get("TENSIX_MOE_CACHE_DIR")
            cdir = Path(mc_root) / f"layer_{layer:02d}" if mc_root else None
            kw_dt = {"dtype": dt} if fmt == "bfp8" else {}
            cpb_want = min(
                (int(os.environ.get("TENSIX_MOE_PACK_CPB", "") or 0) or 3),
                ((c.dim // TILE) + nb - 1) // nb,
            )
            if (
                n_chips > 1
                and c.expert_dim % TILE == 0
                and os.environ.get("TENSIX_MESH_MOE_TP", "1") != "0"
            ):
                from moe import moe8

                if hasattr(moe8, "pack_upload_mesh"):
                    shard_dirs = (
                        [cdir / f"tp{n_chips}_s{r}" for r in range(n_chips)]
                        if cdir is not None
                        else None
                    )
                    if shard_dirs is not None and all(
                        (d / "meta.json").is_file() for d in shard_dirs
                    ):
                        hosts = [_load_host_pack(d) for d in shard_dirs]
                    else:
                        gu_full = _bank(ex, layer, GU, c, up_first=True)
                        dn_full = _bank(ex, layer, DOWN, c, up_first=False)
                        i_full = c.expert_dim
                        i_pad = ((i_full + n_chips * TILE - 1) // (n_chips * TILE)) * (
                            n_chips * TILE
                        )
                        if i_pad > i_full:
                            pad = i_pad - i_full
                            up_p = torch.nn.functional.pad(gu_full[:, :, :i_full], (0, pad))
                            gt_p = torch.nn.functional.pad(gu_full[:, :, i_full:], (0, pad))
                            gu_full = torch.cat([up_p, gt_p], dim=2).contiguous()
                            dn_full = torch.nn.functional.pad(dn_full, (0, 0, 0, pad)).contiguous()
                            i_full = i_pad
                        i_loc = i_full // n_chips
                        hosts = []
                        for r in range(n_chips):
                            lo, hi = r * i_loc, (r + 1) * i_loc
                            gu_r = torch.cat(
                                [gu_full[:, :, lo:hi], gu_full[:, :, i_full + lo : i_full + hi]],
                                dim=2,
                            ).contiguous()
                            dn_r = dn_full[:, lo:hi, :].contiguous()
                            h_r = moe8.pack_host(
                                gu_r, dn_r, nb, cores_per_bank=cpb_want, kblock=False, **kw_dt
                            )
                            if shard_dirs is not None:
                                _save_host_pack(shard_dirs[r], h_r)
                            hosts.append(h_r)
                    self.pack = moe8.pack_upload_mesh(device, hosts)
                    self.mesh_tp = True
                    return
            if cdir is not None and (cdir / "meta.json").is_file():
                from moe import moe8

                self.pack = moe8.pack_cached(
                    device, cdir, cores_per_bank=cpb_want, kblock=False, verify=False, **kw_dt
                )
            else:
                self.pack = kernels.pack_moe(
                    device,
                    _bank(ex, layer, GU, c, up_first=True),
                    _bank(ex, layer, DOWN, c, up_first=False),
                    gu_bias=None,
                    kblock=False,
                    cache=cdir,
                    **kw_dt,
                )
        else:

            def upload(proj):
                bank = _bank(ex, layer, proj, c, up_first=False)
                return ttnn.as_tensor(
                    bank.unsqueeze(0),
                    dtype=weights.dtype(ex.formats[layer, proj]),
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )

            self.gu, self.down = upload(GU), upload(DOWN)

    def read_experts(self, c):
        """Read the device representation back in stored [out, in] order for the exactness check."""
        import ttnn

        if self.pack is not None:
            yield from _read_pack(self.pack)
            return
        for e in range(c.experts):
            for bank in (self.gu, self.down):
                rows, cols = bank.shape[-2], bank.shape[-1]
                t = ttnn.slice(bank, [0, e, 0, 0], [1, e + 1, rows, cols])
                w = ttnn.to_torch(t).reshape(rows, cols).T
                if bank is self.gu:
                    yield from w.split(c.expert_dim)
                else:
                    yield w


def _read_pack(pack):
    """Undo the gate/up pair placement and each core's down-column split from the DRAM bytes."""
    import ttnn
    from moe import moe8

    banks, kt, it = pack["banks"], pack["H"] // TILE, pack["I"] // TILE

    def bank_bytes(name):
        rows = ttnn.to_torch(pack[name]).reshape(-1, banks, 64)
        return rows.transpose(0, 1).contiguous().view(banks, -1).numpy()

    tb = int(pack.get("tb", 576))
    val_fn = moe8.bfp8_values if tb == 1088 else moe8.bfp4_values

    def matrix(data, rows, cols):
        tiles = val_fn(data.reshape(rows, cols, tb))
        return torch.from_numpy(tiles.transpose(0, 2, 1, 3).reshape(rows * TILE, cols * TILE))

    gu, down = bank_bytes("gu"), bank_bytes("dn")
    offsets = ttnn.to_torch(pack["gu_table"]).reshape(pack["E"], 16)
    group_width = moe8.gu_groups(it, banks)[1]
    for e in range(pack["E"]):
        gate = torch.empty(pack["H"], pack["I"])
        up, d = torch.empty_like(gate), torch.empty(pack["I"], pack["H"])
        for b in range(banks):
            start, count = moe8.gu_pairs(e, b, banks, it)
            offset = int(offsets[e, b])
            for pair in range(0, count, group_width // 2):
                pairs = min(group_width // 2, count - pair)
                size = kt * pairs * 2 * tb
                values = matrix(gu[b, offset : offset + size], kt, 2 * pairs)
                begin = (start + pair) * TILE
                for j, dest in enumerate((gate, up)):
                    dest[:, begin : begin + pairs * TILE] = values.reshape(
                        pack["H"], pairs, 2, TILE
                    )[:, :, j].reshape(pack["H"], -1)
                offset += size
            first = pack["dn_cols"][b][0]
            for col, width in pack["dn_core"][b]:
                if width:
                    offset = (e * pack["dn_width"] + col) * it * tb
                    values = matrix(down[b, offset : offset + width * it * tb], it, width)
                    d[:, (first + col) * TILE : (first + col + width) * TILE] = values
        yield from (gate.T, up.T, d.T)


def check_experts(ex, layer, c, check, device):
    """Check gate, up and down separately for every expert, in the pack used for inference."""
    gu = expert_matrices(ex, layer, GU, c)
    down = expert_matrices(ex, layer, DOWN, c)
    got = None if device is None else ExpertBanks(ex, layer, c, device).read_experts(c)
    for _ in range(c.experts):
        projections = ((GU, next(gu)), (GU, next(gu)), (DOWN, next(down)))
        for proj, (label, stored) in projections:
            fmt = ex.formats[layer, proj]
            exact = (
                check(stored, fmt)
                if got is None
                else torch.equal(next(got).float(), stored.float())
            )
            yield f"layer {layer} {label}", fmt, exact


def sparse_program(device, width):
    """Spread one token's output tiles over the available multicast grid."""
    import ttnn

    grid = worker_grid(device)
    tiles = width // TILE
    per_core = math.ceil(tiles / (grid.x * grid.y))
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, grid.y),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=1,
        per_core_M=1,
        per_core_N=per_core,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )


def _rows(x, start, stop):
    import ttnn

    return ttnn.slice(x, [0, 0, start, 0], [1, 1, stop, x.shape[-1]])


def stock_route(logits, k):
    """Select by FP32 value and lower ID on ties, then normalize over exactly the k valid slots."""
    import ttnn

    if logits.shape[-1] % TILE:
        logits = ttnn.fill_implicit_tile_padding(logits, -math.inf)
    scores, ids = ttnn.topk(logits, k=k, dim=-1, largest=True, sorted=True, stable=True)
    scores = ttnn.fill_implicit_tile_padding(scores, -math.inf)
    prob = ttnn.softmax(
        scores, dim=-1, numeric_stable=True, compute_kernel_config=ops.compute_config()
    )
    return ttnn.typecast(ids, ttnn.uint16), ttnn.fill_implicit_tile_padding(prob, 0.0)


def _kernel_route(logits, c):
    """Route up to one row tile into the ID and weight buffers consumed by the expert kernels."""
    import ttnn
    from moe import moe8

    shape = [1, 1, logits.shape[-2], c.top_k]

    mc = ttnn.L1_MEMORY_CONFIG if logits.shape[-2] == 1 else ttnn.DRAM_MEMORY_CONFIG

    def buffer(dtype):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, logits.device(), mc
        )

    ids, prob = buffer(ttnn.uint16), buffer(ttnn.bfloat16)
    moe8.route(logits, ids, prob, c.top_k, kind="softmax", norm=True, scale=1.0, experts=c.experts)
    return ids, prob


def _router_linear(x, w, device):
    """Keep the projection and its partial sums FP32, including on simulated Wormhole."""
    import ttnn

    if isinstance(w, kernels.Weight):
        return w(ttnn.typecast(x, ttnn.bfloat16), "hifi4", ttnn.DRAM_MEMORY_CONFIG, out32=True)
    kw = {"dtype": ttnn.float32, "compute_kernel_config": ops.compute_config()}
    if not ops.bf16_matmul(device):
        return ttnn.linear(x, w, **kw)
    total = None
    for start in range(0, x.shape[-1], TILE):
        a = ttnn.slice(x, [0, 0, 0, start], [1, 1, x.shape[-2], start + TILE])
        b = ttnn.slice(w, [start, 0], [start + TILE, w.shape[-1]])
        partial = ttnn.linear(a, b, **kw)
        total = partial if total is None else ttnn.add(total, partial)
    return total


class GroupedWorkspace:
    """Share one padded chunk size and mb across layers and prompts so grouped buffers are reused."""

    def __init__(self, *, mb=2, nocs=2, fidelity="auto", limit=math.inf):
        validate_grouped_options(mb=mb, nocs=nocs, fidelity=fidelity)
        self.mb = mb
        self.nocs = nocs
        self.fidelity = fidelity
        self.limit = limit
        self.rows = None
        self.active_mb = None

    def resolve_fidelity(self, *, bfp4_lofi=False, all_bfp4=False):
        if self.fidelity != "auto":
            return self.fidelity
        return "lofi" if bfp4_lofi and all_bfp4 else "hifi4"

    def _chunks(self, z, logits, pack, c, block, mb, fidelity):
        import ttnn
        from moe import moe_grouped

        def padded(x, start, stop):
            part = _rows(x, start, stop)
            extra = block - (stop - start)
            if extra:
                rm = ttnn.to_layout(part, ttnn.ROW_MAJOR_LAYOUT)
                rm = ttnn.pad(rm, [(0, 0), (0, 0), (0, extra), (0, 0)], 0.0)
                part = ttnn.to_layout(rm, ttnn.TILE_LAYOUT)
            return part

        outputs = []
        for start in range(0, z.shape[-2], block):
            stop = min(start + block, z.shape[-2])
            y, _ = moe_grouped.moe(
                padded(z, start, stop),
                pack,
                padded(logits, start, stop),
                c.top_k,
                mb=mb,
                nh=1,
                act="gelu_tanh",
                fidelity=fidelity,
                nocs=self.nocs,
                rows_per_call=block,
                route_kw={"kind": "softmax", "norm": True, "scale": 1.0, "experts": c.experts},
            )
            outputs.append(_rows(y, 0, stop - start))
        return outputs[0] if len(outputs) == 1 else ttnn.concat(outputs, dim=2)

    def run(self, z, logits, pack, c, device, *, fidelity=None):
        """Return None when no grouped config fits, so the caller can use 32-row tiles."""
        import ttnn
        from moe import moe_grouped

        fid = self.resolve_fidelity() if fidelity is None else fidelity
        if self.rows is not None:
            if not self.rows:
                return None
            return self._chunks(z, logits, pack, c, self.rows, self.active_mb or self.mb, fid)
        dram = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        available = min(self.limit, dram.total_bytes_free_per_bank * dram.num_banks)
        largest = dram.largest_contiguous_bytes_free_per_bank * dram.num_banks
        mb_candidates = [m for m in (4, 2, 1) if m <= self.mb]
        block = math.ceil(z.shape[-2] / TILE) * TILE
        while block >= TILE:
            for mb in mb_candidates:
                gathered = moe_grouped.n_max_rows(block, c.top_k, c.experts, mb)
                partials = 4 * block * c.top_k * c.dim
                gather_bytes = 2 * gathered * c.dim
                # In addition to gathered rows and FP32 partials: plan/route indices and
                # coefficients, BF16 output, and input/logit copies needed to pad the last chunk.
                scratch = (
                    partials
                    + gather_bytes
                    + 16 * gathered
                    + block * (8 * c.dim + 16 * c.experts + 512)
                )
                largest_buffer = max(partials, gather_bytes, 4 * block * c.experts)
                if gathered <= 65536 and scratch <= available and largest_buffer <= largest:
                    try:
                        y = self._chunks(z, logits, pack, c, block, mb, fid)
                    except ValueError as error:
                        if "L1" not in str(error) and "of L1 free" not in str(error):
                            raise
                    else:
                        self.rows = block
                        self.active_mb = mb
                        return y
            block = (block // (2 * TILE)) * TILE
        self.rows = 0
        self.active_mb = None
        return None


def _call_moe8_down(fn, *args, split_share=None, **kw):
    """Invoke moe8.down or moe8.down_rows with optional split_share pass-through."""
    if split_share is None:
        return fn(*args, **kw)
    from moe import moe8

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "split_share" in params:
        return fn(*args, split_share=split_share, **kw)
    if not hasattr(moe8, "SPLIT_SHARE"):
        return fn(*args, **kw)
    prev = moe8.SPLIT_SHARE
    moe8.SPLIT_SHARE = split_share
    try:
        return fn(*args, **kw)
    finally:
        moe8.SPLIT_SHARE = prev


class RoutedExperts:
    """Route the attention residual and run the selected experts on their separately normed rows."""

    def __init__(
        self,
        ex,
        layer,
        c,
        device,
        workspace=None,
        *,
        bfp4_lofi=False,
        moe_down_split_share=None,
        moe_loaders=None,
    ):
        import ttnn

        self.cfg, self.device = c, device
        self.bfp4_lofi = bfp4_lofi
        self.moe_down_split_share = moe_down_split_share
        self.moe_loaders = moe_loaders
        self.all_bfp4 = all(ex.formats[layer, proj] == "bfp4" for proj in (GU, DOWN))
        self.expert_fidelity = (
            ops.fidelity_for("bfp4", bfp4_lofi=True) if bfp4_lofi and self.all_bfp4 else "hifi4"
        )
        self.workspace = workspace if workspace is not None else GroupedWorkspace()
        from ..device import chips

        n_chips = chips(device) if device is not None else 1
        router_w = ex.get(ex.name(layer, "router.proj"))
        if n_chips > 1:
            self.router = ttnn.as_tensor(
                router_w.T.contiguous().reshape(1, 1, c.dim, c.experts),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(device),
            )
        else:
            self.router = ops.matrix(device, router_w, "bf16")
        kt_r, nt_r = c.dim // TILE, c.experts // TILE
        if (
            device is not None
            and nt_r in (4, 8)
            and os.environ.get("TENSIX_GEMMA4_FAST_ROUTER", "0") == "1"
        ):
            self.router_raw = ttnn.as_tensor(
                router_w.T.contiguous().reshape(1, 1, c.dim, c.experts),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ibw = next((d for d in (22, 16, 11, 8, 4, 2, 1) if kt_r % d == 0), 1)
            self.router_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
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
            self.router_raw = None
            self.router_pc = None
        self.router_sk = None
        self.router_banks = None
        if (
            device is not None
            and kernels.enabled()
            and kernel_route(c)
            and c.dim % TILE == 0
            and os.environ.get("TENSIX_GEMMA4_FUSED_ROUTER", "1") != "0"
        ):
            try:
                from moe import moe8, router_fused

                if hasattr(router_fused, "pack_router_splitk") and hasattr(
                    router_fused, "moe_router_fused"
                ):
                    rb = moe8.resolve_banks(device)
                    if rb >= c.experts // TILE:
                        self.router_sk = router_fused.pack_router_splitk(
                            device, router_w, banks=rb, cores_per_bank=1
                        )
                        self.router_banks = rb
            except (ImportError, ValueError, RuntimeError):
                self.router_sk = None
                self.router_banks = None
        scale_raw = ex.get(ex.name(layer, "router.scale"))
        self.scale = ttnn.as_tensor(
            scale_raw.reshape(1, 1, 1, c.dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.router_norm_w = ops.norm_weight(device, scale_raw) if kernels.enabled() else None
        self.banks = ExpertBanks(ex, layer, c, device)
        if self.banks.pack is None:
            self.sparsity = ttnn.zeros(
                [1, 1, 1, c.experts],
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.programs = [sparse_program(device, width) for width in (2 * c.expert_dim, c.dim)]

    def logits(self, residual, *, router_x=None):
        """Normalize and scale the residual before producing a tile of unrounded router scores."""
        import ttnn

        if router_x is not None:
            if self.router_pc is not None:
                out = ttnn.linear(
                    router_x,
                    self.router_raw,
                    dtype=ttnn.float32,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                    program_config=self.router_pc,
                    compute_kernel_config=ops.compute_config("hifi4"),
                )
            else:
                out = self.router(router_x, "hifi4", ttnn.L1_MEMORY_CONFIG, out32=True)
            return ops.rows(out, 1)
        fr = kernels.fast_rmsnorm_mod() if residual.shape[-2] == 1 else None
        if (
            fr is not None
            and self.router_norm_w is not None
            and residual.dtype == ttnn.bfloat16
            and isinstance(self.router, kernels.Weight)
        ):
            x = fr.rms_norm(
                residual,
                self.router_norm_w,
                self.cfg.eps,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                scalar=self.cfg.dim**-0.5,
            )
            if self.router_pc is not None:
                out = ttnn.linear(
                    x,
                    self.router_raw,
                    dtype=ttnn.float32,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                    program_config=self.router_pc,
                    compute_kernel_config=ops.compute_config("hifi4"),
                )
            else:
                out = self.router(x, "hifi4", ttnn.L1_MEMORY_CONFIG, out32=True)
            ttnn.deallocate(x)
            return ops.rows(out, 1)
        x = ops.rms_norm(ttnn.typecast(residual, ttnn.float32), None, self.cfg.eps)
        x = ttnn.multiply(x, ttnn.typecast(self.scale, ttnn.float32))
        x = ttnn.multiply(x, self.cfg.dim**-0.5)
        return ops.rows(_router_linear(x, self.router, self.device), residual.shape[-2])

    def _sparse_row(self, x, ids, prob):
        """Broadcast the input to gate/up and consume compact A for down with the same ID stick."""
        import ttnn

        c = self.cfg
        ids = ttnn.to_layout(ids, ttnn.ROW_MAJOR_LAYOUT)
        fid = self.expert_fidelity

        def project(a, b, compact):
            out = ttnn.sparse_matmul(
                a,
                b,
                sparsity=self.sparsity,
                indices=ids,
                is_input_a_sparse=compact,
                is_input_b_sparse=True,
                program_config=self.programs[int(compact)],
                compute_kernel_config=ops.compute_config(fid, matmul=True, device=self.device),
            )
            return ttnn.reshape(out, (1, c.top_k, 1, b.shape[-1]))

        gu = project(x, self.banks.gu, False)
        g = ttnn.slice(gu, [0, 0, 0, 0], [1, c.top_k, 1, c.expert_dim])
        u = ttnn.slice(gu, [0, 0, 0, c.expert_dim], [1, c.top_k, 1, 2 * c.expert_dim])
        d = project(ttnn.multiply(ops.gelu_tanh(g), u), self.banks.down, True)
        w = ttnn.reshape(ttnn.typecast(prob, ttnn.float32), (1, c.top_k, 1, 1))
        y = ttnn.multiply(ttnn.typecast(d, ttnn.float32), w)
        return ttnn.typecast(ttnn.sum(y, dim=1, keepdim=True), ttnn.bfloat16)

    def _tile(self, z, logits, *, ids_w=None, reduce=True, dense_out=False):
        import ttnn

        c, rows, pack = self.cfg, z.shape[-2], self.banks.pack
        if ids_w is not None:
            ids, w = ids_w
        else:
            ids, w = _kernel_route(logits, c) if kernel_route(c) else stock_route(logits, c.top_k)
        if pack is not None:
            from moe import moe8

            fid = self.expert_fidelity
            extra = {"loaders": self.moe_loaders} if self.moe_loaders is not None else {}
            if rows == 1:
                mf = None
                if (
                    not extra
                    and not pack.get("gu_bias", False)
                    and not pack.get("kblock", False)
                    and not pack.get("dn8", False)
                    and 1 <= c.top_k <= 16
                ):
                    try:
                        from moe import moe_fast as _mf

                        if hasattr(_mf, "gate_up_fast") and hasattr(_mf, "down_fast"):
                            g_cnt, ncmax = moe8.gu_groups(pack["I"] // TILE, pack["banks"])
                            if g_cnt == 1 and ncmax <= 8:
                                mf = _mf
                    except ImportError:
                        mf = None
                if mf is not None:
                    kt = pack["H"] // TILE
                    it = pack["I"] // TILE
                    kw_gu = max(v for v in (8, 4, 2, 1) if kt % v == 0)
                    kw_dn_env = int(os.environ.get("TENSIX_GEMMA4_KW_DN", "0") or 0)
                    kw_dn = (
                        min(kw_dn_env, it)
                        if kw_dn_env > 0
                        else next(v for v in (11, 8, 6, 4, 3, 2, 1) if it % v == 0)
                    )
                    use_compact = os.environ.get("TENSIX_GEMMA4_MOE_COMPACT", "0") == "1"
                    g = worker_grid(self.device)
                    max_cpb = (g.x * g.y) // pack["banks"]
                    cpb_env = os.environ.get("TENSIX_MOE_GU_CPB", "").strip()
                    if cpb_env:
                        cpb = min(int(cpb_env), c.top_k, max_cpb)
                    else:
                        cpb = (
                            min(8, c.top_k, max_cpb)
                            if (g.x * g.y >= 100 and c.top_k >= 4)
                            else pack["cpb"]
                        )
                    split_last = cpb == 2 and (c.top_k % 2 == 1)
                    ffid = "hifi3" if (fid == "hifi4" and int(pack.get("tb", 576)) == 576) else fid
                    h = mf.gate_up_fast(
                        z,
                        pack,
                        ids,
                        w,
                        c.top_k,
                        cpb=cpb,
                        kw=kw_gu,
                        ring=1,
                        xrows=2,
                        fidelity=ffid,
                        act="gelu_tanh",
                        split_last=split_last,
                        compact=use_compact,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                    use_dn_dense = bool(
                        dense_out
                        and (
                            (getattr(self.banks, "mesh_tp", False) and not reduce)
                            or not getattr(self.banks, "mesh_tp", False)
                        )
                    )
                    out = mf.down_fast(
                        h,
                        pack,
                        ids,
                        c.top_k,
                        kw=kw_dn,
                        ring=2,
                        xrows=2,
                        fidelity=ffid,
                        compact=use_compact,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                        dense_out=use_dn_dense,
                    )
                    ttnn.deallocate(h)
                    if use_dn_dense:
                        return out
                    y = ops.rows(out, 1)
                    if reduce and getattr(self.banks, "mesh_tp", False):
                        return ops.all_reduce_fast(y, mc=ttnn.L1_MEMORY_CONFIG)
                    return y
                h = moe8.gate_up(z, pack, ids, w, c.top_k, act="gelu_tanh", fidelity=fid, **extra)
                out = _call_moe8_down(
                    moe8.down,
                    h,
                    pack,
                    ids,
                    c.top_k,
                    fidelity=fid,
                    split_share=self.moe_down_split_share,
                    **extra,
                )
                ttnn.deallocate(h)
                if getattr(self.banks, "mesh_tp", False):
                    return ops.all_reduce_fast(out, mc=ttnn.DRAM_MEMORY_CONFIG)
                return out
            z = ttnn.fill_implicit_tile_padding(z, 0.0)
            h = moe8.gate_up_rows(
                z, pack, ids, w, c.top_k, rows, act="gelu_tanh", fidelity=fid, **extra
            )
            out = _call_moe8_down(
                moe8.down_rows,
                h,
                pack,
                ids,
                c.top_k,
                rows,
                fidelity=fid,
                split_share=self.moe_down_split_share,
                **extra,
            )
            y = _rows(out, 0, rows)
            if getattr(self.banks, "mesh_tp", False):
                return ops.all_reduce_fast(y, mc=ttnn.DRAM_MEMORY_CONFIG)
            return y
        ys = [
            self._sparse_row(_rows(z, r, r + 1), _rows(ids, r, r + 1), _rows(w, r, r + 1))
            for r in range(rows)
        ]
        return ys[0] if rows == 1 else ttnn.concat(ys, dim=2)

    def __call__(self, residual, z, *, router_x=None, reduce=True, dense_out=False):
        import ttnn

        rows, c, pack = z.shape[-2], self.cfg, self.banks.pack
        if rows == 1 and router_x is not None and self.router_sk is not None:
            from moe import router_fused

            l1 = ttnn.L1_MEMORY_CONFIG
            shape = ttnn.Shape([1, 1, 1, c.top_k])
            ids = ttnn.allocate_tensor_on_device(
                shape, ttnn.uint16, ttnn.TILE_LAYOUT, self.device, l1
            )
            w = ttnn.allocate_tensor_on_device(
                shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, l1
            )
            router_fused.moe_router_fused(
                router_x,
                self.router_sk,
                ids,
                w,
                e=c.experts,
                k=c.top_k,
                banks=self.router_banks,
                cores_per_bank=1,
            )
            out = self._tile(z, None, ids_w=(ids, w), reduce=reduce, dense_out=dense_out)
            ttnn.deallocate(ids)
            ttnn.deallocate(w)
            return out
        logits = self.logits(residual, router_x=router_x)
        if rows <= TILE:
            return self._tile(z, logits, reduce=reduce, dense_out=dense_out)
        if pack is not None and c.top_k <= 8:
            fid = self.workspace.resolve_fidelity(bfp4_lofi=self.bfp4_lofi, all_bfp4=self.all_bfp4)
            y = self.workspace.run(z, logits, pack, c, self.device, fidelity=fid)
            if y is not None:
                if getattr(self.banks, "mesh_tp", False):
                    return ops.all_reduce_fast(y, mc=ttnn.DRAM_MEMORY_CONFIG)
                return y
        ys = []
        for start in range(0, rows, TILE):
            stop = min(rows, start + TILE)
            ys.append(self._tile(_rows(z, start, stop), _rows(logits, start, stop)))
        return ttnn.concat(ys, dim=2)
