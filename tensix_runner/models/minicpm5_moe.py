# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""MiniCPM5's sparse MLP: a sigmoid router with a correction bias over the routed experts, the top
k of them weighted, and one shared SwiGLU expert at unit weight.

The router's logits are float32 dot products of the normed rows with the stored BF16 router (on
ttsim's Wormhole, whose matmuls accumulate in bf16, float32 products reduced by a sum). The
experts are chosen by sigmoid(logit) + e_score_correction_bias, the top k with ties to the lower
id; their weights are the chosen experts' uncorrected sigmoids over their sum (plus 1e-20), times
routed_scaling_factor. One group (n_group = topk_group = 1), so the group step selects nothing.

Stock TT-NN path, any expert format: per tile of 32 rows, the union of the rows' experts is the
sparsity mask of ttnn.sparse_matmul, which computes gate, up and down for those experts only (the
others' outputs are zero). Each row's expert outputs are weighted and summed in float32.
Kernel path (--kernels, BFP4 experts): tensix-kernels' moe8 routes on one core and reads only the
chosen experts' packed tiles, one decode row or a tile of prompt rows at a time, as the GLM family
runs it; moe8 applies each weight before its expert's down matrix."""

import torch

from .. import kernels, ops, weights
from ..export import ExportError

TILE = ops.TILE
GLU = ("gate_proj", "up_proj", "down_proj")


def module(cfg):
    """The sparse MLP's name in a decoder layer: `mlp`, or what the family's config names."""
    return getattr(cfg, "moe_module", "mlp")


def router_logits(x, router, cfg):
    """float32 logits [1, 1, R, E] of the bf16 rows x [1, 1, R, dim] and the router [dim, E]."""
    import ttnn

    if isinstance(router, kernels.Weight):
        return router(x, "hifi4", ttnn.DRAM_MEMORY_CONFIG, out32=True)
    device = x.device()
    if ops.bf16_matmul(device):
        w = ttnn.reshape(
            ttnn.typecast(ttnn.transpose(router, -1, -2), ttnn.float32),
            (1, 1, cfg.experts, cfg.dim),
        )
        rows = ttnn.transpose(ttnn.typecast(x, ttnn.float32), 1, 2)  # [1, R, 1, dim]
        dots = ttnn.sum(ttnn.multiply(rows, w), dim=3, keepdim=True)  # [1, R, E, 1]
        return ttnn.transpose(ttnn.transpose(dots, 2, 3), 1, 2)
    return ttnn.linear(
        x,
        router,
        dtype=ttnn.float32,
        compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=device),
    )


def route(logits, bias, cfg):
    """(ids [1, 1, R, k], float32 weights [1, 1, R, k]) of logits [1, 1, R, E] on the device."""
    import ttnn

    scores = ttnn.sigmoid(logits)
    _, ids = ttnn.topk(ttnn.add(scores, bias), cfg.k, dim=-1, stable=True)
    chosen = ttnn.gather(scores, 3, ids)
    total = ttnn.add(ttnn.sum(chosen, dim=3, keepdim=True), 1e-20)
    weights_ = ttnn.multiply(ttnn.div(chosen, total), cfg.scale)
    return ids, weights_


def stacked(export, layer, proj, cfg):
    """One projection of every routed expert as [1, E, in, out] bf16 (each expert's [out, in]
    matrix transposed, in expert order)."""
    name = f"{export.prefix}layers.{layer}.{module(cfg)}.experts.{{}}.{proj}.weight"
    first = export.get(name.format(0))
    out = torch.empty((1, cfg.experts, first.shape[1], first.shape[0]), dtype=torch.bfloat16)
    for e in range(cfg.experts):
        w = first if e == 0 else export.get(name.format(e))
        if w.shape != first.shape:
            raise ExportError(f"{name.format(e)}: shape {tuple(w.shape)} differs from expert 0")
        out[0, e].copy_(w.T)
    return out


def expert_format(export, layer, proj, cfg):
    """The one format quant4.json gives a projection of every routed expert of a layer."""
    name = f"{module(cfg)}.experts"
    fmts = {export.formats.get((layer, f"{name}.{e}.{proj}")) for e in range(cfg.experts)}
    if len(fmts) != 1 or None in fmts:
        raise NotImplementedError(
            f"layer {layer} {name}.*.{proj}: one format for every expert, found {fmts}"
        )
    return fmts.pop()


def pack_stacked(t, fmt):
    """A host ttnn tensor of stacked experts [1, E, in, out] at fmt. Each expert's matrix fills
    whole tiles (in and out multiples of 32), so its BFP blocks hold only its own values."""
    import ttnn

    return ttnn.as_tensor(t, dtype=weights.dtype(fmt), layout=ttnn.TILE_LAYOUT)


def sparse_grid(tiles, grid):
    """A full rectangle of cores, one block of output tiles each, for sparse_matmul's multicast."""
    for per_core in range(1, tiles + 1):
        blocks = -(-tiles // per_core)
        for x in range(min(grid[0], blocks), 0, -1):
            y, rest = divmod(blocks, x)
            if rest == 0 and y <= grid[1]:
                return (x, y), per_core
    raise ValueError(f"cannot place {tiles} output tiles on grid {grid}")


class StockExperts:
    """The routed experts as three stacked device tensors, run by ttnn.sparse_matmul."""

    def __init__(self, model, layer):
        import ttnn

        c, ex, dev = model.cfg, model.export, model.device
        self.cfg = c
        self.fmts = [expert_format(ex, layer, proj, c) for proj in GLU]
        self.gate, self.up, self.down = (
            ttnn.to_device(
                pack_stacked(stacked(ex, layer, proj, c), fmt),
                dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for proj, fmt in zip(GLU, self.fmts, strict=True)
        )
        numbers = torch.arange(c.experts, dtype=torch.float32).reshape(1, 1, 1, c.experts)
        self.numbers = ttnn.as_tensor(
            numbers,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        grid = dev.compute_with_storage_grid_size()

        def plan(width):
            (gx, gy), per_core = sparse_grid(width // TILE, (grid.x, grid.y))
            return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                in0_block_w=1,
                per_core_M=1,
                per_core_N=per_core,
                out_subblock_h=1,
                out_subblock_w=1,
                fuse_batch=False,
                fused_activation=None,
                mcast_in0=True,
            )

        self.up_plan, self.down_plan = plan(c.expert), plan(c.dim)
        self.compute = ops.compute_config("hifi4", matmul=True, device=dev)

    def _gated(self, g, u):
        import ttnn

        return ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])

    def __call__(self, x, ids, w):
        """x [1, 1, R, dim] (R <= 32), ids and float32 weights [1, 1, R, k]: the weighted sum of
        each row's experts [1, 1, R, dim] bf16."""
        import ttnn

        c, rows = self.cfg, x.shape[-2]
        # [1, k, R, 1] against [1, 1, 1, E]: each row's coefficient for every expert
        picks = ttnn.transpose(ttnn.typecast(ids, ttnn.float32), 1, 3)
        chosen = ttnn.eq(self.numbers, picks)  # [1, k, R, E]
        coeff = ttnn.sum(ttnn.multiply(chosen, ttnn.transpose(w, 1, 3)), dim=1, keepdim=True)
        active = ttnn.max(ttnn.max(chosen, dim=1, keepdim=True), dim=2, keepdim=True)
        mask = ttnn.to_layout(ttnn.typecast(active, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
        kw = {
            "sparsity": mask,
            "is_input_b_sparse": True,
            "dtype": ttnn.bfloat16,
            "compute_kernel_config": self.compute,
        }
        padded = ops.rows(x, TILE)
        g = ttnn.sparse_matmul(padded, self.gate, program_config=self.up_plan, **kw)
        u = ttnn.sparse_matmul(padded, self.up, program_config=self.up_plan, **kw)
        h = self._gated(g, u)
        ttnn.deallocate(g)
        ttnn.deallocate(u)
        h = ttnn.reshape(h, (1, c.experts, TILE, c.expert))
        y = ttnn.sparse_matmul(
            h, self.down, program_config=self.down_plan, is_input_a_sparse=True, **kw
        )
        ttnn.deallocate(h)
        y = ttnn.slice(y, [0, 0, 0, 0], [1, c.experts, rows, c.dim])
        scale = ttnn.permute(coeff, (0, 3, 2, 1))  # [1, E, R, 1]
        out = ttnn.sum(ttnn.multiply(y, scale, dtype=ttnn.float32), dim=1, keepdim=True)
        ttnn.deallocate(y)
        return ttnn.typecast(out, ttnn.bfloat16)


class KernelExperts:
    """The routed experts in one moe8 pack (BFP4 or BFP8), routed by moe8 on the device."""

    def __init__(self, model, layer, bias):
        from moe import moe8

        from .glm47_export import TensorSpec
        from .glm47_moe import pack_experts

        c, ex = model.cfg, model.export
        self.cfg, self.bias, self.device, self.moe8 = c, bias, model.device, moe8
        specs = {}
        seen_fmts = set()
        for e in range(c.experts):
            for proj in GLU:
                key = f"mlp.experts.{e}.{proj}.weight"
                fmt = ex.formats[(layer, key.removesuffix(".weight"))]
                if fmt not in ("bfp4", "bfp8"):
                    raise NotImplementedError(
                        f"layer {layer} {key}: moe8 packs bfp4 or bfp8, not {fmt}"
                    )
                seen_fmts.add(fmt)
                name = f"{ex.prefix}layers.{layer}.{key}"
                specs[key] = TensorSpec(name, tuple(ex.shape(name)), fmt)
        if len(seen_fmts) != 1:
            raise NotImplementedError(
                f"layer {layer}: moe8 requires uniform expert format, got {seen_fmts}"
            )
        self.fmt = seen_fmts.pop()
        self.pack = pack_experts(model, specs, layer=layer, dtype=self.fmt)

    def route(self, logits):
        """moe8's ids (uint16) and bf16 weights [1, 1, R, k] of float32 logits [1, 1, R, E]."""
        import ttnn

        c, rows = self.cfg, logits.shape[-2]

        def slots(dtype):
            return ttnn.empty(
                [1, 1, rows, c.k], dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.device
            )

        ids, w = slots(ttnn.uint16), slots(ttnn.bfloat16)
        self.moe8.route(
            logits,
            ids,
            w,
            c.k,
            kind="sigmoid",
            experts=c.experts,
            bias=self.bias,
            norm=c.norm,
            scale=c.scale,
            groups=c.groups,
        )
        return ids, w

    def __call__(self, x, ids, w, *, mc=None):
        """x [1, 1, R, dim] (R <= 32) and moe8's ids and weights: the routed sum [1, 1, R, dim]."""
        import ttnn

        c, rows = self.cfg, x.shape[-2]
        options = {"fidelity": "hifi4", "memory_config": ttnn.DRAM_MEMORY_CONFIG}
        if rows == 1:
            try:
                from moe import moe_fast as mf
            except ImportError:
                mf = None
            if (
                mf is not None
                and hasattr(mf, "gate_up_fast")
                and hasattr(mf, "down_fast")
                and isinstance(self.pack, dict)
                and not self.pack.get("kblock", False)
                and not self.pack.get("dn8", False)
                and not self.pack.get("gu_bias", False)
                and 1 <= c.k <= 16
            ):
                kt = self.pack["H"] // TILE
                it = self.pack["I"] // TILE
                kw_gu = max(v for v in (8, 4, 2, 1) if kt % v == 0)
                kw_dn = max(v for v in (8, 4, 2, 1) if it % v == 0)
                g_grid = self.device.compute_with_storage_grid_size()
                max_cpb = max(1, (g_grid.x * g_grid.y) // self.pack["banks"])
                if g_grid.x * g_grid.y >= 100 and c.k >= 4:
                    max_units = -(-c.k // max_cpb)
                    cpb_gu = -(-c.k // max_units)
                else:
                    cpb_gu = self.pack["cpb"]
                g_cnt = self.moe8.gu_groups(it, self.pack["banks"])[0]
                fast_fid = "hifi4" if getattr(self, "fmt", "bfp4") == "bfp8" else "hifi3"
                h = mf.gate_up_fast(
                    x,
                    self.pack,
                    ids,
                    w,
                    c.k,
                    cpb=cpb_gu,
                    kw=kw_gu,
                    ring=1,
                    fidelity=fast_fid,
                    act="silu",
                    compact=(g_cnt == 1),
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
                out = mf.down_fast(
                    h,
                    self.pack,
                    ids,
                    c.k,
                    kw=kw_dn,
                    ring=2,
                    fidelity=fast_fid,
                    compact=True,
                    memory_config=mc if mc is not None else ttnn.DRAM_MEMORY_CONFIG,
                )
                ttnn.deallocate(h)
                return out
            h = self.moe8.gate_up(x, self.pack, ids, w, c.k, act="silu", **options)
            return self.moe8.down(h, self.pack, ids, c.k, **options)
        h = self.moe8.gate_up_rows(x, self.pack, ids, w, c.k, rows, act="silu", **options)
        return self.moe8.down_rows(h, self.pack, ids, c.k, rows, **options)


def uses_kernels(export, layer, cfg):
    """Whether layer's routed experts run through moe8: --kernels on and uniform BFP4 or BFP8 experts."""
    if not kernels.enabled():
        return False
    fmts = {expert_format(export, layer, proj, cfg) for proj in GLU}
    return len(fmts) == 1 and next(iter(fmts)) in ("bfp4", "bfp8")


class SparseMLP:
    """The routed experts and the shared expert of one layer; both read the same normed rows.
    The class attributes name the router, its bias and the shared expert after `mlp.`."""

    router_name = "gate.weight"
    bias_name = "gate.e_score_correction_bias"
    shared_name = "shared_experts"
    glu, stock = ops.SwiGLU, StockExperts

    def __init__(self, model, layer):
        import ttnn

        c, ex, dev = model.cfg, model.export, model.device
        self.cfg, self.device = c, dev
        p = f"{ex.prefix}layers.{layer}.{module(c)}."
        fast_router = bool(kernels.enabled() and kernels.fast_linear_mod() is not None)
        self.router = ops.matrix(dev, ex.get(p + self.router_name), "bf16", kernel=fast_router)
        bias = ex.get(p + self.bias_name).float().reshape(1, 1, 1, c.experts)
        self.bias = ttnn.as_tensor(
            bias,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        s = f"{p}{self.shared_name}."
        self.shared = self.glu(
            dev,
            *(ex.get(s + proj + ".weight") for proj in GLU),
            [ex.formats[(layer, f"{module(c)}.{self.shared_name}.{proj}")] for proj in GLU],
        )
        if uses_kernels(ex, layer, c):
            self.experts, self.kernel = KernelExperts(model, layer, self.bias), True
        else:
            self.experts, self.kernel = self.stock(model, layer), False

    def logits(self, x):
        return router_logits(x, self.router, self.cfg)

    def select(self, x):
        """The chosen expert ids [1, 1, R, k] of rows x (R <= 32) and their weights, by the
        route this layer runs (moe8's on the kernel path); pcc's router check reads them back."""
        logits = ops.rows(self.logits(x), x.shape[-2])
        if self.kernel:
            return self.experts.route(logits)
        return route(logits, self.bias, self.cfg)

    def _routed(self, x, *, mc=None):
        ids, w = self.select(x)
        if self.kernel:
            return self.experts(x, ids, w, mc=mc)
        return self.experts(x, ids, w)

    def __call__(self, x, *, residual=None, mc=None):
        """x [1, 1, T, dim]: the routed experts a tile of rows at a time, plus the shared expert."""
        import ttnn

        n, width = x.shape[-2], x.shape[-1]
        blocks = []
        for start in range(0, n, TILE):
            rows = min(TILE, n - start)
            block = x if rows == n else ttnn.slice(x, [0, 0, start, 0], [1, 1, start + rows, width])
            blocks.append(ops.rows(self._routed(block, mc=(mc if rows == 1 else None)), rows))
        routed = blocks[0] if len(blocks) == 1 else ttnn.concat(blocks, dim=2)
        shared = ops.rows(self.shared(x, residual=residual, mc=mc), n)
        out = ttnn.add(routed, shared, **({"memory_config": mc} if mc is not None else {}))
        ttnn.deallocate(shared)
        ttnn.deallocate(routed)
        return out
