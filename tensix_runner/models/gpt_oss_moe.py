# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The GPT-OSS router and biased experts. Keep exponent groups and expert IDs intact from
the export through the stock matmuls or the optional banked BFP4 kernel pack."""

import math
import os
import shutil

import torch

from .. import kernels, ops, weights
from ..export import EXPERT_DOWN, EXPERT_GU, ExportError, expert_cache_dir

TILE = 32
PICKS = 4
ROWS_PER_CALL = 32
MOREH_SUM_085 = "TENSIX_085_MOE_MOREH_SUM"
NATIVE_GATHER_085 = "TENSIX_085_MOE_NATIVE_GATHER"


def _reduce_grouped_prompt(y, *, decode):
    """Reduce the four-chip GPT-OSS-20B prompt partials on TT-NN 0.85."""
    import ttnn

    from ..device import chips

    mc = ttnn.DRAM_MEMORY_CONFIG
    moreh = os.environ.get(MOREH_SUM_085, "1") == "1"
    native = os.environ.get(NATIVE_GATHER_085, "1") == "1"
    if (
        decode
        or not (moreh or native)
        or tuple(y.shape) != (1, 1, ROWS_PER_CALL, 2880)
        or y.dtype != ttnn.bfloat16
        or y.layout != ttnn.TILE_LAYOUT
        or y.memory_config() != mc
    ):
        return ops.all_reduce_fast(y, mc=mc)
    dev = y.device()
    if chips(dev) != 4 or not ops._is_blackhole(dev):
        return ops.all_reduce_fast(y, mc=mc)

    shape = tuple(y.shape)
    partial = ttnn.reshape(y, (1, *shape))
    if native:
        gathered = ttnn.all_gather(partial, dim=0, memory_config=mc)
    else:
        kwargs = ops._ccl_kwargs(ttnn, op="all_reduce", n_chips=4, device=dev)
        parts = ttnn.all_broadcast(partial, memory_config=mc, **kwargs)
        gathered = ttnn.concat(parts, dim=0)
        del parts
    del partial
    ttnn.deallocate(y)
    local_sum = ttnn.operations.moreh.sum if moreh else ttnn.sum
    result = local_sum(gathered, dim=0, keepdim=True, memory_config=mc)
    ttnn.deallocate(gathered)
    return ttnn.reshape(result, shape)


def tile_tensor(device, value, dtype=None):
    """An interleaved DRAM tile tensor, bf16 unless the operation requires another dtype."""
    import ttnn

    return ttnn.as_tensor(
        value.contiguous(),
        dtype=dtype or ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def expert_matrices(ex, layer, expert, proj):
    """One expert projection as (name, weight) pairs for weights.pack's [out,in] interface.

    The safetensors slice is already [in,out]. For input blocks the physical tile matrix
    is its transpose. The matmul transposes B while reading it, preserving its exponents.
    """
    w = ex.part(ex.name(layer, proj))[expert]
    logical = (("gate", w[:, ::2]), ("up", w[:, 1::2])) if proj == EXPERT_GU else (("down", w),)
    inputs = ex.manifest["expert_blocks"] == "inputs"
    for name, matrix in logical:
        yield name, matrix if inputs else matrix.T


def canonical(w, fmt, layer, expert, name):
    """The TT-NN host pack, checked before either device path can use a rounded expert."""
    tile = weights.pack(w, fmt)
    if not torch.equal(weights.unpack(tile), w.T):
        raise ExportError(f"layer {layer} expert {expert} {name}: inexact {fmt} pack")
    return tile


def _bank_bytes(t, banks):
    """Undo the 64-byte width shards in a kernel pack read back from DRAM."""
    import ttnn

    return ttnn.to_torch(t).reshape(-1, banks, 64).permute(1, 0, 2).reshape(banks, -1).numpy()


def _verify_kernel_pack(pack, gate_up, down, gu_bias, layer):
    """Invert bank, expert, tile-group and face order, checking the DRAM bytes of each expert."""
    import numpy as np
    import ttnn
    from moe import moe8

    banks = pack["banks"]
    gu, dn = (_bank_bytes(pack[k], banks) for k in ("gu", "dn"))
    offsets = ttnn.to_torch(pack["gu_table"]).int().numpy()
    kt, it = pack["H"] // TILE, pack["I"] // TILE
    _, group_width = moe8.gu_groups(it, banks)
    tb = int(pack.get("tb", 576))
    kblock = bool(pack.get("kblock", True))
    val_fn = moe8.bfp8_values if tb == 1088 else moe8.bfp4_values
    for e in range(pack["E"]):
        pairs = np.empty((kt, it, 2, tb), dtype=np.uint8)
        dtiles = np.empty((it, kt, tb), dtype=np.uint8)
        for b in range(banks):
            first, count = moe8.gu_pairs(e, b, banks, it)
            off = int(offsets[e, b])
            cols = pairs.reshape(kt, 2 * it, tb)
            for start in range(0, 2 * count, group_width):
                n = min(group_width, 2 * count - start)
                size = kt * n * tb
                chunk = gu[b, off : off + size].reshape(kt, n, tb)
                cols[:, 2 * first + start : 2 * first + start + n] = chunk
                off += size
            bias = gu[b, off : off + 2 * count * 64].view(np.int16).reshape(count, 2, TILE)
            expected = (
                gu_bias[e].reshape(2, it, TILE).flip(0)[:, first : first + count].transpose(0, 1)
            )
            if not np.array_equal(bias, expected.contiguous().view(torch.int16).numpy()):
                raise ExportError(
                    f"layer {layer} expert {e} gate_up_proj_bias: inexact banked pack"
                )
            col, _ = pack["dn_cols"][b]
            for first_col, n in pack["dn_core"][b]:
                off = (e * pack["dn_width"] + first_col) * it * tb
                data = dn[b, off : off + it * n * tb].reshape(it, n, tb)
                dtiles[:, col + first_col : col + first_col + n] = data

        u, g = gate_up[e].chunk(2, dim=-1)
        for name, tiles, w in (
            ("gate", pairs[:, :, 0], g),
            ("up", pairs[:, :, 1], u),
            ("down", dtiles, down[e]),
        ):
            got = val_fn(tiles, kblock=kblock).swapaxes(1, 2).reshape(w.shape)
            if not torch.equal(torch.from_numpy(got), w.float()):
                raise ExportError(f"layer {layer} expert {e} {name}: inexact banked pack")


def _load_tp_host(cdir):
    import json

    import numpy as np

    host = json.loads((cdir / "meta.json").read_text())
    for k in ("gu_data", "dn_data", "table"):
        host[k] = np.load(cdir / f"{k}.npy", mmap_mode="r")
    return host


def _save_tp_host(cdir, host):
    import json

    import numpy as np

    cdir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for k, v in host.items():
        if k in ("gu_data", "dn_data", "table"):
            continue
        meta[k] = v
    for k in ("gu_data", "dn_data", "table"):
        np.save(cdir / f"{k}.npy", np.ascontiguousarray(host[k]))
    (cdir / "meta.json").write_text(json.dumps(meta))


def kernel_pack_mesh(ex, layer, c, device, n_chips):
    """Pack one TP-sharded layer (splitting intermediate across n_chips) via moe8.pack_upload_mesh."""
    import ttnn
    from moe import moe8

    name = ex.name(layer, EXPERT_GU)
    fmt = ex.formats[layer, EXPERT_GU]
    kblock = ex.manifest.get("expert_blocks") == "inputs"
    dtype = ttnn.bfloat8_b if fmt == "bfp8" else ttnn.bfloat4_b
    tiles = c.dim // TILE
    banks = min(tiles, moe8.resolve_banks(device))
    cpb_want = min(
        (int(os.environ.get("TENSIX_MOE_PACK_CPB", "") or 0) or 4),
        (tiles + banks - 1) // banks,
    )
    i_loc = math.ceil(c.intermediate / (n_chips * TILE)) * TILE
    down_name = ex.name(layer, EXPERT_DOWN)
    cdir = expert_cache_dir(ex, layer)
    shard_dirs = None
    if cdir is not None:
        # A layer number and a dtype do not identify an export or a bank layout.
        names = (name, name + "_bias", down_name)
        files = [ex.root / ex.weight_map[key] for key in names]
        source = []
        for path in files:
            st = path.stat()
            source.append(
                [path.name, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
            )
        expected = {
            "version": moe8.PACK_VERSION,
            "E": c.experts,
            "H": c.dim,
            "I": i_loc,
            "banks": banks,
            "cpb": cpb_want,
            "gu_bias": True,
            "kblock": kblock,
            "dtype": fmt,
            "source": source,
            "intermediate": c.intermediate,
        }
        shard_dirs = [cdir / f"tp{n_chips}_s{r}" for r in range(n_chips)]
        if all((d / "meta.json").is_file() for d in shard_dirs):
            hosts = [_load_tp_host(d) for d in shard_dirs]
            if all(all(h.get(k) == v for k, v in expected.items()) for h in hosts):
                return moe8.pack_upload_mesh(device, hosts)
            del hosts

    b = ex.get(name + "_bias")
    stored, down_slice = ex.part(name), ex.part(down_name)
    hosts = []
    for r in range(n_chips):
        # Keep the original tile boundaries. Read only this rank's [gate, up]
        # pairs and leave the tail zero in both projections and their biases.
        lo, hi = r * i_loc, min((r + 1) * i_loc, c.intermediate)
        valid = max(0, hi - lo)
        gu_r = torch.zeros((c.experts, c.dim, 2 * i_loc), dtype=torch.bfloat16)
        dn_r = torch.zeros((c.experts, i_loc, c.dim), dtype=torch.bfloat16)
        gb_r = b.new_zeros((c.experts, 2 * i_loc))
        if valid:
            gb_r[:, :valid] = b[:, 2 * lo + 1 : 2 * hi : 2]
            gb_r[:, i_loc : i_loc + valid] = b[:, 2 * lo : 2 * hi : 2]
            for e in range(c.experts):
                pair = stored[e, :, 2 * lo : 2 * hi]
                gu_r[e, :, :valid] = pair[:, 1::2]
                gu_r[e, :, i_loc : i_loc + valid] = pair[:, ::2]
                dn_r[e, :valid] = down_slice[e, lo:hi, :]
        h_r = moe8.pack_host(
            gu_r, dn_r, banks, cores_per_bank=cpb_want, gu_bias=gb_r, kblock=kblock, dtype=dtype
        )
        del gu_r, dn_r, gb_r
        if shard_dirs is not None:
            _save_tp_host(
                shard_dirs[r], dict(h_r, source=source, dtype=fmt, intermediate=c.intermediate)
            )
        hosts.append(h_r)
    return moe8.pack_upload_mesh(device, hosts)


def kernel_pack(ex, layer, c, device):
    """Pack just this layer, putting all up columns before all gates for moe8.pack."""
    import ttnn

    name = ex.name(layer, EXPERT_GU)
    fmt = ex.formats[layer, EXPERT_GU]
    kblock = ex.manifest.get("expert_blocks") == "inputs"
    dtype = ttnn.bfloat8_b if fmt == "bfp8" else ttnn.bfloat4_b
    b = ex.get(name + "_bias")
    gu_bias = torch.cat((b[:, 1::2], b[:, ::2]), dim=-1)
    cdir = expert_cache_dir(ex, layer)
    cache_ok = cdir is not None
    if cdir is not None and (cdir / "meta.json").is_file():
        from moe import moe8

        tiles = c.dim // TILE
        banks = min(tiles, moe8.resolve_banks(device))
        try:
            kw_c = {
                "cores_per_bank": min(
                    (int(os.environ.get("TENSIX_MOE_PACK_CPB", "") or 0) or 4),
                    (tiles + banks - 1) // banks,
                ),
                "banks": banks,
                "kblock": kblock,
                "gu_bias": gu_bias,
                "verify": True,
            }
            if fmt == "bfp8":
                kw_c["dtype"] = dtype
            return moe8.pack_cached(device, cdir, **kw_c)
        except Exception:  # noqa: BLE001
            cache_ok = False
    gu = torch.empty((c.experts, c.dim, 2 * c.intermediate), dtype=torch.bfloat16)
    down = torch.empty((c.experts, c.intermediate, c.dim), dtype=torch.bfloat16)
    stored, down_slice = ex.part(name), ex.part(ex.name(layer, EXPERT_DOWN))
    for e in range(c.experts):
        w = stored[e]
        gu[e, :, : c.intermediate] = w[:, 1::2]
        gu[e, :, c.intermediate :] = w[:, ::2]
        down[e] = down_slice[e]
    tiles = c.dim // TILE
    banks = min(tiles, __import__("moe.moe8", fromlist=["resolve_banks"]).resolve_banks(device))
    kw = {
        "gu_bias": gu_bias,
        "kblock": kblock,
        "cores_per_bank": min(
            (int(os.environ.get("TENSIX_MOE_PACK_CPB", "") or 0) or 4), (tiles + banks - 1) // banks
        ),
    }
    if fmt == "bfp8":
        kw["dtype"] = dtype
    if cache_ok and cdir is not None:
        cdir.mkdir(parents=True, exist_ok=True)
        kw["cache"] = cdir
    pack = kernels.pack_moe(device, gu, down, **kw)
    try:
        _verify_kernel_pack(pack, gu, down, gu_bias, layer)
    except ExportError:
        if "cache" in kw:  # written before the check: the next start packs this layer again
            shutil.rmtree(cdir, ignore_errors=True)
        raise
    return pack


def _best_kw(tiles):
    # Smaller K-chunks (3..6) keep TRID ring overlapped and beat kw=9/10 on Blackhole.
    if tiles >= 60 and tiles % 3 == 0:
        return 3
    return next(v for v in (6, 5, 4, 3, 2, 1) if tiles % v == 0)


def _best_dn_kw(tiles, cpb):
    if cpb == 6 and tiles % 3 == 0:
        return 3
    if tiles >= 60 and tiles % 5 == 0:
        return 5
    return _best_kw(tiles)


def _scatter(logits, ids, scores, *, mc=None):
    """Routing rows [1,1,S,E] with one coefficient at each selected expert."""
    import ttnn

    if mc is not None:
        l_bf = ttnn.typecast(logits, ttnn.bfloat16, memory_config=mc)
        zeros = ttnn.multiply(l_bf, 0.0, memory_config=mc)
        ttnn.deallocate(l_bf)
        ids32 = ttnn.typecast(ids, ttnn.uint32, memory_config=mc)
        sc_bf = ttnn.typecast(scores, ttnn.bfloat16, memory_config=mc)
        out = ttnn.scatter(zeros, -1, ids32, sc_bf, memory_config=mc)
        ttnn.deallocate(zeros)
        ttnn.deallocate(ids32)
        ttnn.deallocate(sc_bf)
        return out
    zeros = ttnn.multiply(ttnn.typecast(logits, ttnn.bfloat16), 0.0)
    return ttnn.scatter(
        zeros, -1, ttnn.typecast(ids, ttnn.uint32), ttnn.typecast(scores, ttnn.bfloat16)
    )


def route(logits):
    """Stable top four in fp32, followed by softmax over only the selected logits."""
    import ttnn

    values, ids = ttnn.topk(logits, k=PICKS, dim=-1, stable=True)
    values = ttnn.fill_implicit_tile_padding(values, float("-inf"))
    scores = ttnn.softmax(values, dim=-1, numeric_stable=True)
    return ids, _scatter(logits, ids, scores)


def activate(g, u):
    """The export's SwiGLU, with an upper limit on gate and symmetric limits on up."""
    import ttnn

    a = ttnn.clamp(g, max=7.0)
    b = ttnn.clamp(u, min=-7.0, max=7.0)
    return ttnn.multiply(ttnn.multiply(a, ttnn.sigmoid(ttnn.multiply(a, 1.702))), ttnn.add(b, 1.0))


def _transpose_program(chip, k, n):
    """One tile of rows, split over output columns. The multicast matmul transposes B internally."""
    import ttnn

    columns = math.ceil(n / (TILE * math.prod(chip.grid)))
    # Double-buffer one row of bf16 activation tiles and its BFP4 weight tiles.
    # Reserve the output columns' bf16 tiles and fp32 partial sums on each worker.
    k_tiles = (chip.l1_bytes - columns * (2048 + 4096)) // (2 * (2048 + 576 * columns))
    if k_tiles < 1:
        raise MemoryError(f"insufficient L1 for the {k} by {n} transposed expert matmul")
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=chip.grid,
        in0_block_w=math.gcd(k // TILE, min(8, k_tiles)),
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=1,
        per_core_N=columns,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


def expert_programs(chip, c, fmt):
    """The two stock input-block programs, shared by layers with the same dimensions."""
    if fmt != "bfp4" or kernels.enabled():
        return None, None
    return _transpose_program(chip, c.dim, c.intermediate), _transpose_program(
        chip, c.intermediate, c.dim
    )


class Experts:
    """One layer's router and a single resident copy of each expert matrix."""

    def __init__(self, ex, layer, device, c, programs):
        import ttnn

        root = f"{ex.prefix}layers.{layer}."
        fmt = ex.formats[layer, EXPERT_GU]
        from ..device import chips as _chips

        _n_chips = _chips(device) if device is not None else 1
        _rw = ex.get(root + "mlp.router.weight")
        if _n_chips > 1:
            self.router = ttnn.as_tensor(
                _rw.T.contiguous().reshape(1, 1, c.dim, c.experts),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(device),
            )
        else:
            self.router = ops.matrix(
                device,
                _rw,
                ex.formats[layer, "mlp.router"],
                kernel=False,
            )
        self.experts_count = c.experts
        self.router_bias = tile_tensor(
            device, ex.get(root + "mlp.router.bias")[None, :], ttnn.float32
        )
        kt_r = c.dim // TILE
        nt_r = c.experts // TILE
        self.fused_router = None
        self.router_sk = None
        self.router_banks = self.router_cpb = None
        if (
            device is not None
            and kernels.enabled()
            and c.experts % TILE == 0
            and c.experts <= 512
            and os.environ.get("TENSIX_GPTOSS_FUSED_ROUTER", "1") != "0"
        ):
            try:
                from moe import moe8 as _m8
                from moe import router_fused as _rf

                max_b = _m8.resolve_banks(device)
                rb = min(max_b, kt_r)
                rcpb = max(1, (nt_r + rb - 1) // rb)
                chosen = (rb, rcpb) if rb * rcpb >= nt_r else None
                if chosen is not None:
                    rb, rcpb = chosen
                    self.router_sk = _rf.pack_router_splitk(
                        device, ex.get(root + "mlp.router.weight"), banks=rb, cores_per_bank=rcpb
                    )
                    self.fused_router = _rf
                    self.router_banks, self.router_cpb = rb, rcpb
            except (ImportError, ValueError, RuntimeError):
                self.fused_router = None
                self.router_sk = None
        ibw = next((d for d in (30, 16, 15, 12, 10, 9, 8, 6, 5, 4, 3, 2, 1) if kt_r % d == 0), 1)
        self.router_pc = (
            ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(1, 1),
                in0_block_w=ibw,
                out_subblock_h=1,
                out_subblock_w=min(nt_r, 4),
                per_core_M=1,
                per_core_N=nt_r,
                fuse_batch=True,
                fused_activation=None,
                mcast_in0=False,
            )
            if (
                device is not None
                and nt_r >= 1
                and nt_r <= 4
                and os.environ.get("TENSIX_GPTOSS_FAST_ROUTER", "1") != "0"
            )
            else None
        )
        from ..device import chips

        n_chips = chips(device) if device is not None else 1
        self.mesh_tp = False
        self.mesh_chips = n_chips
        self.pack = None
        bd = ex.get(root + EXPERT_DOWN + "_bias")
        if kernels.enabled() and fmt in ("bfp4", "bfp8") and ex.formats[layer, EXPERT_DOWN] == fmt:
            if (
                n_chips > 1
                and c.intermediate % TILE == 0
                and os.environ.get("TENSIX_MESH_MOE_TP", "1") != "0"
            ):
                from moe import moe8 as _m8

                if hasattr(_m8, "pack_upload_mesh"):
                    self.pack = kernel_pack_mesh(ex, layer, c, device, n_chips)
                    self.mesh_tp = True
                    bd4 = bd.reshape(1, 1, c.experts, c.dim)
                    self.down_bias_rep = tile_tensor(device, bd4)
                    bd_sh = torch.cat(
                        [bd4, torch.zeros((n_chips - 1, 1, c.experts, c.dim), dtype=bd4.dtype)],
                        dim=0,
                    ).contiguous()
                    self.down_bias = ttnn.as_tensor(
                        bd_sh,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
                    )
                    self.down_bias_w = None
                    return
            self.pack = kernel_pack(ex, layer, c, device)
            self.down_bias = tile_tensor(device, bd.reshape(1, 1, c.experts, c.dim))
            self.down_bias_w = (
                ops.matrix(device, bd.T.contiguous(), "bf16")
                if kernels.fast_linear_mod() is not None
                and c.experts % TILE == 0
                and c.dim % TILE == 0
                else None
            )
            return
        gu = ex.get(root + EXPERT_GU + "_bias")
        self.experts = []
        self.matmul_config = ops.compute_config("hifi4", matmul=True, device=device)
        self.programs = programs
        for e in range(c.experts):
            matrices = []
            for proj in (EXPERT_GU, EXPERT_DOWN):
                for name, w in expert_matrices(ex, layer, e, proj):
                    t = canonical(w, ex.formats[layer, proj], layer, e, name)
                    matrices.append(
                        ttnn.to_device(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    )
            for bias in (gu[e, ::2], gu[e, 1::2], bd[e]):
                matrices.append(tile_tensor(device, bias.reshape(1, 1, 1, -1)))
            self.experts.append(matrices)

    def logits(self, x):
        """Compute router logits and add their bias in fp32 before selecting experts."""
        import ttnn

        is_dec = x.shape[-2] == 1
        mc = ttnn.L1_MEMORY_CONFIG if is_dec else ttnn.DRAM_MEMORY_CONFIG
        pc = getattr(self, "router_pc", None) if is_dec else None
        if pc is not None:
            return ttnn.linear(
                x,
                self.router,
                bias=self.router_bias,
                dtype=ttnn.float32,
                memory_config=mc,
                program_config=pc,
                compute_kernel_config=ops.compute_config("hifi4"),
            )
        y = ttnn.linear(
            x,
            self.router,
            dtype=ttnn.float32,
            memory_config=mc,
            compute_kernel_config=ops.compute_config("hifi4"),
        )
        out = (
            ttnn.add(y, self.router_bias, memory_config=mc)
            if (is_dec and self.router_pc is not None)
            else ttnn.add(y, self.router_bias)
        )
        ttnn.deallocate(y)
        return out

    def _stock(self, x, logits):
        import ttnn

        _, routing = route(logits)

        def project(rows, w, bias, program):
            y = ttnn.matmul(
                rows,
                w,
                transpose_b=program is not None,
                program_config=program,
                compute_kernel_config=self.matmul_config,
            )
            return ttnn.add(y, bias)

        out = ttnn.zeros_like(x, dtype=ttnn.float32)
        gu, dn = self.programs
        for e, (g, u, d, bg, bu, bd) in enumerate(self.experts):
            a = activate(project(x, g, bg, gu), project(x, u, bu, gu))
            y = project(a, d, bd, dn)
            coef = routing[:, :, :, e : e + 1]
            term = ttnn.multiply(ttnn.typecast(y, ttnn.float32), ttnn.typecast(coef, ttnn.float32))
            out = ttnn.add(out, term, output_tensor=out)
            del a, y, coef, term
        return ttnn.typecast(out, ttnn.bfloat16)

    def _kernel(self, x, logits, decode, *, residual=None, next_norm=None, next_eps=None):
        import ttnn
        from moe import moe8, moe_grouped

        if decode:
            shape = (1, 1, 1, PICKS)
            l1 = ttnn.L1_MEMORY_CONFIG
            opts = {"layout": ttnn.TILE_LAYOUT, "device": x.device(), "memory_config": l1}
            ids = ttnn.empty(shape, dtype=ttnn.uint16, **opts)
            scores = ttnn.empty(shape, dtype=ttnn.bfloat16, **opts)
            if logits is None:
                self.fused_router.moe_router_fused(
                    x,
                    self.router_sk,
                    ids,
                    scores,
                    e=self.experts_count,
                    k=PICKS,
                    bias=self.router_bias,
                    banks=self.router_banks,
                    cores_per_bank=self.router_cpb,
                )
            else:
                moe8.route(logits, ids, scores, PICKS, kind="softmax")
            gu_kw = _best_kw(self.pack["H"] // TILE)
            dn_kw = _best_dn_kw(self.pack["I"] // TILE, self.pack["cpb"])
            h = y = None
            fused_bias_res = False
            if os.environ.get("TENSIX_MOE_FAST", "1") != "0":
                try:
                    from moe import moe_fast

                    fid = "hifi4" if int(self.pack.get("tb", 576)) != 576 else "hifi3"
                    gu_groups = moe8.gu_groups(self.pack["I"] // TILE, self.pack["banks"])[0]
                    want_gu_cpb = int(os.environ.get("TENSIX_MOE_GU_CPB", "") or 0) or (
                        PICKS * gu_groups
                    )
                    gu_cpb = moe8._clamp_cpb(x.device(), self.pack["banks"], want_gu_cpb)
                    h = moe_fast.gate_up_fast(
                        x,
                        self.pack,
                        ids,
                        scores,
                        PICKS,
                        cpb=gu_cpb,
                        kw=gu_kw,
                        share=0.50,
                        xrows=2,
                        act="swiglu_oai",
                        fidelity=fid,
                        memory_config=l1,
                    )
                    dn_ring = 2
                    fuse_db = (
                        os.environ.get("TENSIX_MOE_FUSED_DB", "1") != "0"
                        and self.down_bias is not None
                    )
                    mesh_tp = getattr(self, "mesh_tp", False)
                    use_r2n_moe = (
                        mesh_tp
                        and fuse_db
                        and residual is not None
                        and next_norm is not None
                        and next_eps is not None
                        and getattr(self, "mesh_chips", 0) == 2
                        and os.environ.get("TENSIX_TP2_FUSE_R2N", "1") != "0"
                    )
                    use_dccl_moe = (
                        use_r2n_moe and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
                    )
                    use_1c_dn_moe = (
                        not mesh_tp
                        and fuse_db
                        and residual is not None
                        and next_norm is not None
                        and next_eps is not None
                        and os.environ.get("TENSIX_1C_DENSE_NORM", "1") != "0"
                    )
                    y = moe_fast.down_fast(
                        h,
                        self.pack,
                        ids,
                        PICKS,
                        kw=dn_kw,
                        ring=dn_ring,
                        share=0.50,
                        xrows=2,
                        fidelity=fid,
                        memory_config=l1,
                        residual=(
                            None if (mesh_tp or use_1c_dn_moe) else (residual if fuse_db else None)
                        ),
                        down_bias=self.down_bias if fuse_db else None,
                        scores=scores if fuse_db else None,
                        dense_out=(use_dccl_moe or use_1c_dn_moe),
                    )
                    if use_1c_dn_moe:
                        from dense_reader import fast_rmsnorm as _frn

                        r2n_c = int(os.environ.get("TENSIX_R2N_CORES", "0") or 0) or None
                        x_new, h_next = _frn.dense_add_rmsnorm(
                            y,
                            residual,
                            next_norm,
                            next_eps,
                            cores=r2n_c,
                            memory_config=l1,
                            dense_x_out=True,
                        )
                        ttnn.deallocate(y)
                        ttnn.deallocate(h)
                        ttnn.deallocate(ids)
                        ttnn.deallocate(scores)
                        return x_new, h_next
                    if mesh_tp:
                        if use_r2n_moe:
                            from dense_reader import fast_rmsnorm as _frn

                            r2n_c = int(os.environ.get("TENSIX_R2N_CORES", "0") or 0) or None
                            y_all = ops.all_gather(
                                y, dim=3, memory_config=l1, **ops._ccl_kwargs(ttnn)
                            )
                            ttnn.deallocate(y)
                            x_new, h_next = _frn.reduce2_add_rmsnorm(
                                y_all,
                                residual,
                                next_norm,
                                next_eps,
                                cores=r2n_c,
                                memory_config=l1,
                                dense_in=use_dccl_moe,
                                dense_x_out=use_dccl_moe,
                            )
                            ttnn.deallocate(y_all)
                            ttnn.deallocate(h)
                            ttnn.deallocate(ids)
                            ttnn.deallocate(scores)
                            return x_new, h_next
                        if (
                            fuse_db
                            and residual is not None
                            and next_norm is not None
                            and next_eps is not None
                            and getattr(self, "mesh_chips", 0) == 4
                        ):
                            x_new, h_next = ops.reduce_add_rmsnorm_fast(
                                y, residual, next_norm, next_eps, mc=l1
                            )
                            ttnn.deallocate(h)
                            ttnn.deallocate(ids)
                            ttnn.deallocate(scores)
                            return x_new, h_next
                        y = ops.all_reduce_fast(
                            y,
                            residual=(residual if fuse_db else None),
                            mc=l1,
                        )
                    fused_bias_res = fuse_db
                except (ImportError, ValueError, TypeError):
                    if h is not None:
                        ttnn.deallocate(h)
                    h = y = None
                    fused_bias_res = False
            if y is None:
                h = moe8.gate_up(
                    x,
                    self.pack,
                    ids,
                    scores,
                    PICKS,
                    kw=gu_kw,
                    act="swiglu_oai",
                    loaders=2,
                    fidelity="hifi3",
                    memory_config=l1,
                )
                y = moe8.down(h, self.pack, ids, PICKS, kw=dn_kw, fidelity="hifi3")
                if getattr(self, "mesh_tp", False):
                    y = ops.all_reduce_fast(y, mc=l1)
            ttnn.deallocate(h)
            if fused_bias_res:
                ttnn.deallocate(ids)
                ttnn.deallocate(scores)
                return y
            if logits is None:
                logits = self.logits(x)
            coeffs = _scatter(logits, ids, scores, mc=l1)
            ttnn.deallocate(ids)
            ttnn.deallocate(scores)
            db_w = getattr(self, "down_bias_w", None)
            if db_w is not None:
                out = ops.linear(coeffs, db_w, mc=l1, residual=y)
                ttnn.deallocate(coeffs)
                ttnn.deallocate(y)
            else:
                db_t = (
                    getattr(self, "down_bias_rep", self.down_bias)
                    if getattr(self, "mesh_tp", False)
                    else self.down_bias
                )
                bias_y = ops.linear(coeffs, db_t, mc=l1)
                ttnn.deallocate(coeffs)
                out = ttnn.add(y, bias_y, memory_config=l1)
                ttnn.deallocate(y)
                ttnn.deallocate(bias_y)
            if residual is not None:
                res_out = ttnn.add(residual, out, memory_config=l1)
                ttnn.deallocate(out)
                return res_out
            return out

        n = x.shape[-2]
        if n % TILE:
            padding = [(0, 0), (0, 0), (0, TILE - n % TILE), (0, 0)]

            def pad(t):
                rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
                return ttnn.to_layout(ttnn.pad(rm, padding, 0.0), ttnn.TILE_LAYOUT)

            x, logits = pad(x), pad(logits)
        y, buffers = moe_grouped.moe(
            x,
            self.pack,
            logits,
            PICKS,
            route_kw={"kind": "softmax"},
            act="swiglu_oai",
            fidelity="hifi4",
            rows_per_call=ROWS_PER_CALL,
        )
        if getattr(self, "mesh_tp", False):
            y = _reduce_grouped_prompt(y, decode=decode)
        y = moe_grouped.add_down_bias(
            y, buffers, getattr(self, "down_bias_rep", self.down_bias), PICKS
        )
        return y[:, :, :n, :] if n % TILE else y

    def __call__(self, x, decode=False, *, residual=None, next_norm=None, next_eps=None):
        """Bound the stock temporaries and apply each grouped call's own down-bias routes."""
        import ttnn

        if decode and self.pack is not None and x.shape[-2] == 1:
            if (
                getattr(self, "router_sk", None) is not None
                and os.environ.get("TENSIX_MOE_FAST", "1") != "0"
                and os.environ.get("TENSIX_MOE_FUSED_DB", "1") != "0"
                and self.down_bias is not None
            ):
                return self._kernel(
                    x, None, True, residual=residual, next_norm=next_norm, next_eps=next_eps
                )
            logits = self.logits(x)
            out = self._kernel(
                x, logits, True, residual=residual, next_norm=next_norm, next_eps=next_eps
            )
            ttnn.deallocate(logits)
            return out
        ys = []
        rows = x.shape[-2]
        for start in range(0, rows, ROWS_PER_CALL):
            stop = min(start + ROWS_PER_CALL, rows)
            chunk = x if stop - start == rows else x[:, :, start:stop, :]
            logits = self.logits(chunk)
            ys.append(
                self._stock(chunk, logits)
                if self.pack is None
                else self._kernel(chunk, logits, decode)
            )
        return ys[0] if len(ys) == 1 else ttnn.concat(ys, dim=2)
