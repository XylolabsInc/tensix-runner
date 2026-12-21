# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GigaChat4's clipped SwiGLU and one-group sigmoid routing."""

import torch

from .. import ops, weights
from ..device import decode_planned
from .gigachat4_export import GLU, TILE
from .glm47_moe import stock_route
from .nemotron_h import _sparse_grid


def activate(gate, up, limit):
    import ttnn

    if limit > 0:
        gate = ttnn.clamp(gate, max=limit)
        up = ttnn.clamp(up, min=-limit, max=limit)
    return ttnn.multiply(ttnn.silu(gate), up)


class SwiGLU:
    def __init__(self, w, prefix):
        self.gate, self.up, self.down = (w.matrix(f"{prefix}.{name}") for name in GLU)
        self.limit = w.model.cfg.limit

    def __call__(self, x):
        h = activate(ops.linear(x, self.gate), ops.linear(x, self.up), self.limit)
        return ops.linear(h, self.down)


class MoE:
    def __init__(self, w):
        import ttnn

        self.cfg = c = w.model.cfg
        dev = w.device
        self.router = w.matrix("mlp.gate")
        self.bias = w.row("mlp.gate.e_score_correction_bias", ttnn.float32)
        ids = ttnn.arange(0, c.experts, 1, device=dev, dtype=ttnn.float32)
        self.ids = ttnn.to_layout(ttnn.reshape(ids, (1, 1, 1, c.experts)), ttnn.TILE_LAYOUT)
        self.shared = SwiGLU(w, "mlp.shared_experts")

        def experts(proj):
            key = f"mlp.experts.0.{proj}.weight"
            spec = w.specs[key]
            out, inp = spec.shape
            data = torch.empty((1, c.experts, inp, out), dtype=torch.bfloat16)
            for e in range(c.experts):
                data[0, e].copy_(w.get(f"mlp.experts.{e}.{proj}.weight").T)
            return ttnn.as_tensor(
                data,
                dtype=weights.dtype(spec.fmt),
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.gate, self.up, self.down = (experts(proj) for proj in GLU)

        def plan(width):
            grid, per_core = _sparse_grid(width // TILE, w.model.info.grid)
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

        self.up_plan, self.down_plan = plan(c.expert), plan(c.dim)
        self.compute = ops.compute_config(matmul=True, device=dev)

    def route(self, x):
        import ttnn

        c = self.cfg
        if ops.bf16_matmul(x.device()):
            # Wormhole ttsim's FP32 matmul path is unavailable. Reduce the fp32 products directly.
            w = ttnn.typecast(ttnn.transpose(self.router, -1, -2), ttnn.float32)
            dot = ttnn.sum(
                ttnn.transpose(ttnn.typecast(x, ttnn.float32), 1, 2) * w, dim=-1, keepdim=True
            )
            logits = ttnn.permute(dot, (0, 3, 1, 2))
        else:
            mc = ttnn.L1_MEMORY_CONFIG if decode_planned() else ttnn.DRAM_MEMORY_CONFIG
            logits = ttnn.linear(
                x,
                self.router,
                dtype=ttnn.float32,
                compute_kernel_config=self.compute,
                memory_config=mc,
            )
        return stock_route(ops.rows(logits, x.shape[-2]), self.bias, c)

    def _chunk(self, x):
        import ttnn

        c, rows = self.cfg, x.shape[-2]
        ids, weights = self.route(x)
        ids = ttnn.transpose(ttnn.typecast(ids, ttnn.float32), 1, 3)
        weights = ttnn.transpose(weights, 1, 3)
        selected = ttnn.eq(self.ids, ids)
        coeff = ttnn.sum(selected * weights, dim=1, keepdim=True)
        active = ttnn.max(selected, dim=1, keepdim=True)
        if rows > 1:
            active = ttnn.max(active, dim=2, keepdim=True)
        mask = ttnn.to_layout(ttnn.typecast(active, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
        kw = {
            "sparsity": mask,
            "is_input_b_sparse": True,
            "dtype": ttnn.bfloat16,
            "compute_kernel_config": self.compute,
        }
        padded = ops.rows(x, TILE)
        gate, up = (
            ttnn.sparse_matmul(padded, w, program_config=self.up_plan, **kw)
            for w in (self.gate, self.up)
        )
        h = ttnn.reshape(activate(gate, up, c.limit), (1, c.experts, TILE, c.expert))
        down = ttnn.sparse_matmul(
            h, self.down, program_config=self.down_plan, is_input_a_sparse=True, **kw
        )
        if rows < TILE or tuple(down.shape) != (1, c.experts, rows, c.dim):
            down = ttnn.slice(down, [0, 0, 0, 0], [1, c.experts, rows, c.dim])
        scale = ttnn.permute(coeff, (0, 3, 2, 1))
        routed = ttnn.sum(ttnn.multiply(down, scale, dtype=ttnn.float32), dim=1, keepdim=True)
        return ttnn.typecast(routed, ttnn.bfloat16)

    def __call__(self, x, valid):
        import ttnn

        rows, width = x.shape[-2], x.shape[-1]
        blocks = []
        for start in range(0, valid, TILE):
            stop = min(valid, start + TILE)
            block = (
                x if stop - start == rows else ttnn.slice(x, [0, 0, start, 0], [1, 1, stop, width])
            )
            routed = self._chunk(block)
            blocks.append(ops.rows(routed, min(TILE, rows - start)))
        routed = blocks[0] if len(blocks) == 1 else ttnn.concat(blocks, dim=2)
        return ttnn.add(routed, ops.rows(self.shared(x), rows))
