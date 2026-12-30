# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GLM's dense, shared and routed SwiGLUs. The host lays out weights, and expert selection,
normalization and the weighted sum stay on the device for both TT-NN and moe8.
"""

import math
import os

import torch

from .. import kernels, ops, weights
from ..device import chips, decode_planned, worker_grid
from ..export import ExportError, expert_cache_dir
from .glm47_export import GLU, TILE


class PromptGLU(ops.SwiGLU):
    """Use the dense reader for decode and the exact prefill_glu program where its plan fits."""

    def __init__(self, gate, up, down, fmts, *, glu_weight=None):
        self.gate, self.up, self.down, self.fmts = gate, up, down, fmts
        self._glu_weight = glu_weight
        self.bfp4_lofi = False  # SwiGLU's fidelity choice reads it: GLM keeps HiFi4

    def __call__(self, x, valid=None, decode=False, **kwargs):
        if getattr(self, "_glu_weight", None) is not None:
            return super().__call__(x, **kwargs)
        if decode or not isinstance(self.gate, kernels.Weight):
            return super().__call__(x, **kwargs)
        import ttnn
        from prefill_glu import glu_matmul

        dev, width = x.device(), self.gate.n
        grid = worker_grid(dev)
        per_col = math.ceil(width / (TILE * grid.x))
        per_row = math.ceil(x.shape[-2] / (TILE * grid.y))
        pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            in0_block_w=1,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=per_col,
            per_core_M=per_row,
            per_core_N=per_col,
            transpose_mcast=False,
            fused_activation=None,
        )
        out = ttnn.empty(
            [1, 1, x.shape[-2], width], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev
        )
        options = {
            "act": "silu",
            "mode": "exact",
            "nb": width,
            "program_config": pc,
            "compute_kernel_config": ops.compute_config("hifi4"),
        }
        try:
            glu_matmul.plan(x, self.gate.t, self.up.t, out, **options)
        except ValueError:
            return super().__call__(x)
        glu_matmul.glu_matmul(x, self.gate.t, self.up.t, out, **options)
        return ops.linear(out, self.down)


def load_glu(model, specs, prefix):
    """The three checked matrices of a dense, shared or numbered SwiGLU."""
    projs = [specs[f"{prefix}.{proj}.weight"] for proj in GLU]
    fmts = [s.fmt for s in projs]
    if (
        kernels.enabled()
        and kernels.fast_linear_mod() is not None
        and fmts[0] == fmts[1]
        and projs[0].shape == projs[1].shape
        and projs[0].shape[1] % TILE == 0
    ):
        g_raw, u_raw = model.export.get(projs[0].name), model.export.get(projs[1].name)
        projs[0].packed(g_raw)
        projs[1].packed(u_raw)
        from ..device import chips

        n_chips = chips(model.device)
        glu_w = kernels.Weight.glu_fused(
            model.device, projs[0].order(g_raw), projs[1].order(u_raw), fmts[0]
        )
        if (
            n_chips > 1
            and getattr(glu_w, "mesh_split", False)
            and projs[2].shape[1] % (TILE * n_chips) == 0
            and os.environ.get("TENSIX_MESH_ROW_DOWN", "1") != "0"
        ):
            d_raw = model.export.get(projs[2].name)
            projs[2].packed(d_raw)
            down_w = kernels.Weight(
                model.device, projs[2].order(d_raw), fmts[2], interleaved=False, mesh_axis="row"
            )
        else:
            down_w = projs[2].matrix(model.export, model.device)
        return PromptGLU(None, None, down_w, fmts, glu_weight=glu_w)
    return PromptGLU(*(s.matrix(model.export, model.device) for s in projs), fmts)


def expert_values(export, specs, c):
    """Stage this layer as [up transpose | gate transpose] and down transpose for moe8."""
    gu = torch.empty(c.experts, c.dim, 2 * c.expert, dtype=torch.bfloat16)
    down = torch.empty(c.experts, c.expert, c.dim, dtype=torch.bfloat16)
    for e in range(c.experts):
        for proj, target in zip(
            GLU, (gu[e, :, c.expert :], gu[e, :, : c.expert], down[e]), strict=True
        ):
            target.copy_(export.get(specs[f"mlp.experts.{e}.{proj}.weight"].name).T)
    return gu, down


def unstripe(host):
    """Yield each expert's gate, up and down tiles in logical [in, out] order on the host."""
    import numpy as np
    from moe import moe8

    it, ht = host["I"] // TILE, host["H"] // TILE
    banks = host["banks"]
    _, group_width = moe8.gu_groups(it, banks)
    tile_bytes = int(host.get("tb", moe8.DTYPE_TB.get(host.get("dtype"), moe8.TB)))
    for e in range(host["E"]):
        pairs = np.empty((ht, it, 2, tile_bytes), dtype=np.uint8)
        downs = np.empty((it, ht, tile_bytes), dtype=np.uint8)
        for bank in range(banks):
            first, count = moe8.gu_pairs(e, bank, banks, it)
            offset = int(host["table"][e, bank])
            for begin in range(0, 2 * count, group_width):
                cols = min(group_width, 2 * count - begin)
                size = ht * cols * tile_bytes
                buf = host["gu_data"][bank, offset : offset + size]
                start = first + begin // 2
                pairs[:, start : start + cols // 2] = buf.reshape(ht, cols // 2, 2, tile_bytes)
                offset += size
            col = host["dn_cols"][bank][0]
            base = e * it * host["dn_width"] * tile_bytes
            for first_col, count in host["dn_core"][bank]:
                start = base + it * first_col * tile_bytes
                buf = host["dn_data"][bank, start : start + it * count * tile_bytes]
                downs[:, col + first_col : col + first_col + count] = buf.reshape(
                    it, count, tile_bytes
                )

        unpack_fn = moe8.bfp8_values if tile_bytes == moe8.TB8 else moe8.bfp4_values
        for proj, packed in zip(GLU, (pairs[:, :, 0], pairs[:, :, 1], downs), strict=True):
            tiles = torch.from_numpy(unpack_fn(packed))
            nr, nc = tiles.shape[:2]
            yield e, proj, tiles.transpose(1, 2).reshape(nr * TILE, nc * TILE)


def verify_stripes(host, gu, down, specs, *, shared=False):
    """Compare all striped values to each projection's standalone TT-NN pack and stored values."""
    width = host["I"]
    for e, proj, actual in unstripe(host):
        value = {"up_proj": gu[e, :, :width], "gate_proj": gu[e, :, width:], "down_proj": down[e]}[
            proj
        ]
        prefix = "mlp.shared_experts" if shared and e == host["E"] - 1 else f"mlp.experts.{e}"
        spec = specs[f"{prefix}.{proj}.weight"]
        canonical = weights.unpack(weights.pack(value.T, spec.fmt))
        if not torch.equal(canonical, value) or not torch.equal(actual, canonical):
            raise ExportError(
                f"{spec.name}: striped {spec.fmt.upper()} tiles differ from the TT-NN pack"
            )


def stored_expert_tiles(export, specs, c, fmt, chips=1, *, shared=False):
    """The layer's experts as the pack holds them, one record per matrix, for moe8.pack_host_tiles; None
    when one is not stored as transposed tiles in fmt. The stored bytes are checked against bf16_sha256
    first, eight matrices at a time."""
    records = getattr(export, "records", None)
    if records is None or export.unpacks_records:
        return None
    names = [
        [specs[f"mlp.experts.{e}.{proj}.weight"].name for e in range(c.experts)] for proj in GLU
    ]
    for name in (n for part in names for n in part):
        rec = records.get(name)
        if rec is None or rec["orientation"] != "transposed" or rec["format"] != fmt:
            return None
    from concurrent.futures import ThreadPoolExecutor

    from ..packed_export import verify
    from .qwen35_moe import split_expert_tiles

    def tiles(name, src):
        rec = records[name]
        verify(name, src, rec)  # the bytes in memory, which go to the chip as they are
        return src.numpy().reshape(*rec["tiles"], -1)

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        gate, up, down = (
            list(pool.map(tiles, part, (export.packed_source(name)[:] for name in part)))
            for part in names
        )
    if shared:
        from moe import moe8

        for proj, part in zip(GLU, (gate, up, down), strict=True):
            spec = specs[f"mlp.shared_experts.{proj}.weight"]
            raw = export.get(spec.name)
            canonical = weights.unpack(spec.packed(raw))
            packed = moe8.bfp4_tiles(canonical)
            actual = torch.from_numpy(moe8.bfp4_values(packed))
            actual = actual.transpose(1, 2).reshape(canonical.shape)
            if not torch.equal(actual, canonical):
                raise ExportError(f"{spec.name}: shared stripe moved a stored value")
            part.append(packed)
    return split_expert_tiles(gate, up, down, chips)


def pack_experts(model, specs, layer=None, dtype=None, *, shared=False):
    """Verify moe8's host half of pack before uploading its resident expert pack (1 or N chips)."""
    import ttnn
    from common.device import dram_banks
    from moe import moe8

    dev = model.device
    n_chips = chips(dev)
    banks = dram_banks(dev)
    grid = worker_grid(dev)
    cpb = min(3, max(1, grid.x * grid.y // banks))
    dt = ttnn.bfloat8_b if dtype in ("bfp8", ttnn.bfloat8_b) else ttnn.bfloat4_b
    dt_name = "bfp8" if dt == ttnn.bfloat8_b else "bfp4"
    split = (
        n_chips > 1
        and model.cfg.expert % TILE == 0
        and hasattr(moe8, "pack_upload_mesh")
        and os.environ.get("TENSIX_MESH_MOE_TP", "1") != "0"
    )
    stored = None
    if hasattr(moe8, "pack_host_tiles"):
        parts = n_chips if split else 1
        stored = stored_expert_tiles(model.export, specs, model.cfg, dt_name, parts, shared=shared)
    if stored is not None:
        hosts = [
            moe8.pack_host_tiles(*part, banks, cores_per_bank=cpb, dtype=dt) for part in stored
        ]
        if not split:
            return moe8.pack_upload(dev, hosts[0])
        pack = moe8.pack_upload_mesh(dev, hosts)
        pack["mesh_tp"] = True
        return pack
    if shared:
        # Keep folded packs separate from the baseline cache. Split at the same tile
        # boundaries as the stored-tile path and verify the complete pack before splitting.
        gu, down = expert_values(model.export, specs, model.cfg)
        gate, up, dn = (
            model.export.get(specs[f"mlp.shared_experts.{proj}.weight"].name).T
            for proj in GLU
        )
        gu = torch.cat((gu, torch.cat((up, gate), dim=1)[None]), dim=0)
        down = torch.cat((down, dn[None]), dim=0)
        host = moe8.pack_host(gu, down, banks, cores_per_bank=cpb, dtype=dt)
        verify_stripes(host, gu, down, specs, shared=True)
        if not split:
            return moe8.pack_upload(dev, host)
        # Reuse the verified tile-aligned columns; each projection keeps its BFP blocks.
        del host
        hosts = [
            moe8.pack_host(
                torch.cat((up_part, gate_part), dim=2),
                down_part.contiguous(),
                banks,
                cores_per_bank=cpb,
                dtype=dt,
            )
            for up_part, gate_part, down_part in zip(
                gu[:, :, :model.cfg.expert].chunk(n_chips, dim=2),
                gu[:, :, model.cfg.expert:].chunk(n_chips, dim=2),
                down.chunk(n_chips, dim=1),
                strict=True,
            )
        ]
        pack = moe8.pack_upload_mesh(dev, hosts)
        pack["mesh_tp"] = True
        return pack
    cdir = expert_cache_dir(model.export, layer) if layer is not None else None
    if split:
        shard_dirs = (
            [cdir / f"tp{n_chips}_s{r}" for r in range(n_chips)] if cdir is not None else None
        )
        if shard_dirs is not None and all((d / "meta.json").is_file() for d in shard_dirs):
            import json as _json

            import numpy as _np

            hosts = []
            for d in shard_dirs:
                hp = _json.loads((d / "meta.json").read_text())
                if hp.get("dtype", "bfp4") != dt_name:
                    hosts = []
                    break
                hp["dtype"] = dt
                hp["tb"] = moe8.DTYPE_TB[dt]
                for _k in ("gu_data", "dn_data", "table"):
                    hp[_k] = _np.load(d / f"{_k}.npy", mmap_mode="r")
                hosts.append(hp)
            if len(hosts) == n_chips:
                pack = moe8.pack_upload_mesh(dev, hosts)
                if not isinstance(pack, dict):
                    return pack
                pack["mesh_tp"] = True
                return pack
        gu, down = expert_values(model.export, specs, model.cfg)
        i_full = model.cfg.expert
        i_pad = ((i_full + n_chips * TILE - 1) // (n_chips * TILE)) * (n_chips * TILE)
        if i_pad > i_full:
            pad = i_pad - i_full
            up_p = torch.nn.functional.pad(gu[:, :, :i_full], (0, pad))
            gt_p = torch.nn.functional.pad(gu[:, :, i_full:], (0, pad))
            gu = torch.cat([up_p, gt_p], dim=2).contiguous()
            down = torch.nn.functional.pad(down, (0, 0, 0, pad)).contiguous()
            i_full = i_pad
        i_loc = i_full // n_chips
        hosts = []
        for r in range(n_chips):
            lo, hi = r * i_loc, (r + 1) * i_loc
            gu_r = torch.cat(
                [gu[:, :, lo:hi], gu[:, :, i_full + lo : i_full + hi]], dim=2
            ).contiguous()
            dn_r = down[:, lo:hi, :].contiguous()
            sdir = (cdir / f"tp{n_chips}_s{r}") if cdir is not None else None
            if sdir is not None:
                sdir.mkdir(parents=True, exist_ok=True)
            hp = moe8.pack_host(gu_r, dn_r, banks, cores_per_bank=cpb, kblock=False, dtype=dt)
            if sdir is not None:
                import json as _json

                import numpy as _np

                sdir.mkdir(parents=True, exist_ok=True)
                meta = {k: v for k, v in hp.items() if k not in ("gu_data", "dn_data", "table")}
                if "dtype" in meta:
                    meta["dtype"] = "bfp8" if "BFLOAT8" in str(meta["dtype"]) else "bfp4"
                for _k in ("gu_data", "dn_data", "table"):
                    _np.save(sdir / f"{_k}.npy", _np.ascontiguousarray(hp[_k]))
                (sdir / "meta.json").write_text(_json.dumps(meta))
            hosts.append(hp)
        pack = moe8.pack_upload_mesh(dev, hosts)
        pack["mesh_tp"] = True
        return pack
    if cdir is not None and (cdir / "meta.json").is_file():
        try:
            cand = moe8.pack_cached(
                dev, cdir, cores_per_bank=cpb, banks=banks, kblock=False, verify=True, dtype=dt
            )
            if cand.get("dtype", ttnn.bfloat4_b) == dt:
                return cand
        except Exception:  # noqa: BLE001, S110
            pass
    gu, down = expert_values(model.export, specs, model.cfg)
    kw = {}
    if cdir is not None:
        cdir.mkdir(parents=True, exist_ok=True)
        kw["cache"] = cdir
    host = moe8.pack_host(gu, down, banks, cores_per_bank=cpb, kblock=False, dtype=dt, **kw)
    verify_stripes(host, gu, down, specs)
    return moe8.pack_upload(dev, host)


def stock_route(logits, bias, c):
    """Select by bias-corrected sigmoid, then gather and normalize the uncorrected scores."""
    import ttnn

    scores = ttnn.sigmoid(logits)
    # Config accepts one group with topk_group=1. Its top-two sum always wins the group selection.
    _, ids = ttnn.topk(ttnn.add(scores, bias), c.k, dim=-1)
    selected = ttnn.gather(scores, 3, ids)
    if c.norm:
        total = ttnn.sum(selected, dim=3, keepdim=True)
        selected = ttnn.div(selected, ttnn.add(total, 1e-20))
    return ids, ttnn.multiply(selected, c.scale)


class SparseMLP:
    """One shared expert and four selected experts. Both branches receive the same normed rows."""

    def __init__(self, model, specs, layer=None):
        import ttnn

        self.cfg = c = model.cfg
        self.device = model.device
        ex, dev = model.export, model.device
        self.router = specs["mlp.gate.weight"].matrix(ex, dev, mesh_axis="none")
        self.bias = ttnn.as_tensor(
            ex.get(specs["mlp.gate.e_score_correction_bias"].name).reshape(1, 1, 1, c.experts),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.folded = getattr(model, "fast", False)
        self.shared = None if self.folded else load_glu(model, specs, "mlp.shared_experts")
        self.pack = (
            pack_experts(model, specs, layer=layer, shared=self.folded)
            if kernels.enabled() else None
        )
        if self.pack is None:
            self.experts = [load_glu(model, specs, f"mlp.experts.{e}") for e in range(c.experts)]

    def logits(self, x):
        """FP32 dot products on Blackhole and Wormhole, including simulated Wormhole."""
        import ttnn

        if self.pack is not None:
            mc = (
                ttnn.L1_MEMORY_CONFIG
                if decode_planned() and x.shape[-2] == 1
                else ttnn.DRAM_MEMORY_CONFIG
            )
            return self.router(x, "hifi4", mc, out32=True)
        if ops.bf16_matmul(x.device()):
            c = self.cfg
            w = ttnn.reshape(
                ttnn.typecast(ttnn.transpose(self.router, -1, -2), ttnn.float32),
                (1, 1, c.experts, c.dim),
            )
            inputs = ttnn.transpose(ttnn.typecast(x, ttnn.float32), 1, 2)
            dots = ttnn.sum(ttnn.multiply(inputs, w), dim=3, keepdim=True)
            return ttnn.transpose(ttnn.transpose(dots, 2, 3), 1, 2)
        return ttnn.linear(
            x,
            self.router,
            dtype=ttnn.float32,
            compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=x.device()),
        )

    def route_options(self):
        c = self.cfg
        options = dict(
            kind="sigmoid", experts=c.experts, bias=self.bias, norm=c.norm,
            scale=c.scale, groups=c.groups,
        )
        if self.folded:
            options["slot"] = c.experts
        return options

    def kernel_route(self, logits):
        """Write the chosen expert IDs and scaled weights into moe8's device buffers."""
        import ttnn
        from moe import moe8

        c, rows = self.cfg, logits.shape[-2]
        mc = (
            getattr(ttnn, "L1_MEMORY_CONFIG", ttnn.DRAM_MEMORY_CONFIG)
            if rows == 1
            else ttnn.DRAM_MEMORY_CONFIG
        )

        def slots(dtype):
            return ttnn.empty(
                [1, 1, rows, c.k + self.folded],
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=mc,
            )

        ids, w = slots(ttnn.uint16), slots(ttnn.bfloat16)
        moe8.route(logits, ids, w, c.k, **self.route_options())
        return ids, w

    def routed(self, x, rows, decode, *, return_local=False, dense_out=False):
        import ttnn

        c = self.cfg
        k = c.k + self.folded
        logits = ops.rows(self.logits(x), rows)
        if self.pack is not None:
            from moe import moe8

            ids, w = self.kernel_route(logits)
            options = {"fidelity": "hifi4", "memory_config": ttnn.DRAM_MEMORY_CONFIG}
            if decode:
                try:
                    from moe import moe_fast as mf
                except ImportError:
                    mf = None
                if (
                    mf is not None
                    and hasattr(mf, "down_fast")
                    and isinstance(self.pack, dict)
                    and not self.pack.get("kblock", False)
                    and not self.pack.get("dn8", False)
                    and not self.pack.get("gu_bias", False)
                    and 1 <= k <= 16
                ):
                    kt = self.pack["H"] // TILE
                    it = self.pack["I"] // TILE
                    kw_gu = max(v for v in (8, 4, 2, 1) if kt % v == 0)
                    kw_dn = max(v for v in (8, 4, 2, 1) if it % v == 0)
                    g_grid = worker_grid(self.device)
                    max_cpb = max(1, (g_grid.x * g_grid.y) // self.pack["banks"])
                    cpb_gu = (
                        min(k, max_cpb)
                        if (g_grid.x * g_grid.y >= 100 and k >= 4)
                        else self.pack["cpb"]
                    )
                    g_cnt = moe8.gu_groups(it, self.pack["banks"])[0]
                    if hasattr(mf, "gate_up_fast"):
                        h = mf.gate_up_fast(
                            x,
                            self.pack,
                            ids,
                            w,
                            k,
                            cpb=cpb_gu,
                            kw=kw_gu,
                            ring=1,
                            fidelity="hifi3",
                            act="silu",
                            compact=(g_cnt == 1),
                            memory_config=ttnn.L1_MEMORY_CONFIG,
                        )
                    else:
                        h = moe8.gate_up(
                            x,
                            self.pack,
                            ids,
                            w,
                            k,
                            act="silu",
                            cpb=cpb_gu,
                            fidelity="hifi4",
                            memory_config=ttnn.L1_MEMORY_CONFIG,
                        )
                    mesh_tp = bool(isinstance(self.pack, dict) and self.pack.get("mesh_tp", False))
                    out = mf.down_fast(
                        h,
                        self.pack,
                        ids,
                        k,
                        kw=kw_dn,
                        ring=2,
                        fidelity="hifi3",
                        compact=True,
                        dense_out=dense_out,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                    if hasattr(ttnn, "deallocate"):
                        ttnn.deallocate(h)
                    if dense_out:
                        return out
                    if mesh_tp and return_local:
                        return ops.rows(out, 1)
                    return (
                        ops.all_reduce_fast(ops.rows(out, 1), mc=ttnn.L1_MEMORY_CONFIG)
                        if mesh_tp
                        else out
                    )
                if dense_out:
                    raise RuntimeError("GLM dense residuals require the fast expert down kernel")
                mesh_tp = bool(isinstance(self.pack, dict) and self.pack.get("mesh_tp", False))
                h = moe8.gate_up(x, self.pack, ids, w, k, act="silu", **options)
                out = moe8.down(h, self.pack, ids, k, **options)
                if hasattr(ttnn, "deallocate"):
                    ttnn.deallocate(h)
                return (
                    ops.all_reduce_fast(ops.rows(out, 1), mc=ttnn.DRAM_MEMORY_CONFIG)
                    if mesh_tp
                    else out
                )
            mesh_tp = bool(isinstance(self.pack, dict) and self.pack.get("mesh_tp", False))
            h = moe8.gate_up_rows(x, self.pack, ids, w, k, rows, act="silu", **options)
            out = moe8.down_rows(h, self.pack, ids, k, rows, **options)
            if hasattr(ttnn, "deallocate"):
                ttnn.deallocate(h)
            return ops.all_reduce_fast(out, mc=ttnn.DRAM_MEMORY_CONFIG) if mesh_tp else out

        ids, w = stock_route(logits, self.bias, c)
        ids = ttnn.typecast(ids, ttnn.float32)
        acc = ttnn.zeros(
            [1, 1, rows, c.dim], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device
        )
        for e, expert in enumerate(self.experts):
            coeff = ttnn.sum(ttnn.multiply(ttnn.eq(ids, e), w), dim=3, keepdim=True)
            y = ttnn.typecast(ops.rows(expert(x), rows), ttnn.float32)
            acc = ttnn.add(acc, ttnn.multiply(y, coeff))
        return ttnn.typecast(acc, ttnn.bfloat16)

    def grouped_prompt(self, x, valid):
        """Dispatch one prompt chunk on device and reuse each expert's weights across its rows."""
        import ttnn
        from moe import moe_grouped

        parts = []
        for start in range(0, valid, 512):
            rows = min(512, valid - start)
            block = x if rows == x.shape[-2] else ttnn.slice(
                x, [0, 0, start, 0], [1, 1, start + rows, self.cfg.dim]
            )
            if rows <= TILE:
                out = self.routed(block, rows, False)
            else:
                logits = self.logits(block)
                out, _ = moe_grouped.moe(
                    block, self.pack, logits, self.cfg.k,
                    route_kw=self.route_options(), fidelity="hifi4", rows_per_call=512,
                )
                ttnn.deallocate(logits)
                if self.pack.get("mesh_tp", False):
                    out = ops.all_reduce_fast(out, mc=ttnn.DRAM_MEMORY_CONFIG)
            parts.append(ops.rows(out, rows))
        out = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
        # Attention and the residual use the original tile-rounded prompt length.
        if valid < x.shape[-2]:
            out = ttnn.fill_implicit_tile_padding(out, 0.0)
        return ops.rows(out, x.shape[-2])

    def __call__(self, x, valid, decode, *, residual=None):
        """Run route and experts a tile at a time. Only valid rows of the tail enter moe8."""
        import ttnn

        if self.folded:
            out = self.routed(x, 1, True) if decode else self.grouped_prompt(x, valid)
            if residual is None:
                return out
            mc = ttnn.L1_MEMORY_CONFIG if decode else ttnn.DRAM_MEMORY_CONFIG
            return ttnn.add(residual, out, memory_config=mc)

        if (
            decode
            and valid == 1
            and x.shape[-2] == 1
            and isinstance(self.pack, dict)
            and self.pack.get("mesh_tp", False)
            and hasattr(self.shared, "can_call_local_row")
            and self.shared.can_call_local_row()
        ):
            sh_loc = ops.rows(self.shared.call_local(x, mc=ttnn.L1_MEMORY_CONFIG), 1)
            rt_loc = self.routed(x, 1, True, return_local=True)
            y_loc = ttnn.add(sh_loc, rt_loc, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(sh_loc)
            ttnn.deallocate(rt_loc)
            return ops.all_reduce_fast(y_loc, residual=residual, mc=ttnn.L1_MEMORY_CONFIG)

        shared = ops.rows(self.shared(x, valid, decode), x.shape[-2])
        blocks = []
        for start in range(0, valid, TILE):
            rows = min(TILE, valid - start)
            block = (
                x
                if rows == x.shape[-2]
                else ttnn.slice(x, [0, 0, start, 0], [1, 1, start + rows, self.cfg.dim])
            )
            y = self.routed(block, rows, decode)
            blocks.append(ops.rows(y, min(TILE, x.shape[-2] - start)))
        routed = blocks[0] if len(blocks) == 1 else ttnn.concat(blocks, dim=2)
        kw = (
            {"memory_config": ttnn.L1_MEMORY_CONFIG}
            if decode and valid == 1 and decode_planned()
            else {}
        )
        out = ttnn.add(shared, routed, **kw)
        if residual is not None:
            z = ttnn.add(residual, out, **kw)
            ttnn.deallocate(out)
            return z
        return out
