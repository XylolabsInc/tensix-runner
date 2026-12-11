# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""GLM's dense, shared and routed SwiGLUs. The host lays out weights, and expert selection,
normalization and the weighted sum stay on the device for both TT-NN and moe8.
"""

import math

import torch

from .. import kernels, ops, weights
from ..export import ExportError
from .glm47_export import GLU, TILE


class PromptGLU(ops.SwiGLU):
    """Use the dense reader for decode and the exact prefill_glu program where its plan fits."""

    def __init__(self, gate, up, down, fmts):
        self.gate, self.up, self.down, self.fmts = gate, up, down, fmts
        self.bfp4_lofi = False  # SwiGLU's fidelity choice reads it: GLM keeps HiFi4

    def __call__(self, x, valid=None, decode=False):
        if decode or not isinstance(self.gate, kernels.Weight):
            return super().__call__(x)
        import ttnn
        from prefill_glu import glu_matmul

        dev, width = x.device(), self.gate.n
        grid = dev.compute_with_storage_grid_size()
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
    return PromptGLU(*(s.matrix(model.export, model.device) for s in projs), [s.fmt for s in projs])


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
    tile_bytes = moe8.TB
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

        for proj, packed in zip(GLU, (pairs[:, :, 0], pairs[:, :, 1], downs), strict=True):
            tiles = torch.from_numpy(moe8.bfp4_values(packed))
            nr, nc = tiles.shape[:2]
            yield e, proj, tiles.transpose(1, 2).reshape(nr * TILE, nc * TILE)


def verify_stripes(host, gu, down, specs):
    """Compare all striped values to each projection's standalone TT-NN pack and stored values."""
    width = host["I"]
    for e, proj, actual in unstripe(host):
        value = {"up_proj": gu[e, :, :width], "gate_proj": gu[e, :, width:], "down_proj": down[e]}[
            proj
        ]
        spec = specs[f"mlp.experts.{e}.{proj}.weight"]
        canonical = weights.unpack(weights.pack(value.T, spec.fmt))
        if not torch.equal(canonical, value) or not torch.equal(actual, canonical):
            raise ExportError(f"{spec.name}: striped BFP4 tiles differ from the TT-NN pack")


def pack_experts(model, specs):
    """Verify moe8's host half of pack before uploading its single resident expert pack."""
    from common.device import dram_banks
    from moe import moe8

    dev = model.device
    gu, down = expert_values(model.export, specs, model.cfg)
    banks = dram_banks(dev)
    grid = dev.compute_with_storage_grid_size()
    cpb = min(3, max(1, grid.x * grid.y // banks))
    host = moe8.pack_host(gu, down, banks, cores_per_bank=cpb, kblock=False)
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

    def __init__(self, model, specs):
        import ttnn

        self.cfg = c = model.cfg
        self.device = model.device
        ex, dev = model.export, model.device
        self.router = specs["mlp.gate.weight"].matrix(ex, dev)
        self.bias = ttnn.as_tensor(
            ex.get(specs["mlp.gate.e_score_correction_bias"].name).reshape(1, 1, 1, c.experts),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.shared = load_glu(model, specs, "mlp.shared_experts")
        self.pack = pack_experts(model, specs) if kernels.enabled() else None
        if self.pack is None:
            self.experts = [load_glu(model, specs, f"mlp.experts.{e}") for e in range(c.experts)]

    def logits(self, x):
        """FP32 dot products on Blackhole and Wormhole, including simulated Wormhole."""
        import ttnn

        if self.pack is not None:
            return self.router(x, "hifi4", ttnn.DRAM_MEMORY_CONFIG, out32=True)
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

    def kernel_route(self, logits):
        """Write the chosen expert IDs and scaled weights into moe8's device buffers."""
        import ttnn
        from moe import moe8

        c, rows = self.cfg, logits.shape[-2]

        def slots(dtype):
            return ttnn.empty(
                [1, 1, rows, c.k], dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.device
            )

        ids, w = slots(ttnn.uint16), slots(ttnn.bfloat16)
        moe8.route(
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

    def routed(self, x, rows, decode):
        import ttnn

        c = self.cfg
        logits = ops.rows(self.logits(x), rows)
        if self.pack is not None:
            from moe import moe8

            ids, w = self.kernel_route(logits)
            options = {"fidelity": "hifi4", "memory_config": ttnn.DRAM_MEMORY_CONFIG}
            if decode:
                h = moe8.gate_up(x, self.pack, ids, w, c.k, act="silu", **options)
                return moe8.down(h, self.pack, ids, c.k, **options)
            h = moe8.gate_up_rows(x, self.pack, ids, w, c.k, rows, act="silu", **options)
            return moe8.down_rows(h, self.pack, ids, c.k, rows, **options)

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

    def __call__(self, x, valid, decode):
        """Run route and experts a tile at a time. Only valid rows of the tail enter moe8."""
        import ttnn

        shared = ops.rows(self.shared(x, valid, decode), x.shape[-2])
        blocks = []
        for start in range(0, valid, TILE):
            rows = min(TILE, valid - start)
            block = ttnn.slice(x, [0, 0, start, 0], [1, 1, start + rows, self.cfg.dim])
            y = self.routed(block, rows, decode)
            blocks.append(ops.rows(y, min(TILE, x.shape[-2] - start)))
        routed = blocks[0] if len(blocks) == 1 else ttnn.concat(blocks, dim=2)
        return ttnn.add(shared, routed)
