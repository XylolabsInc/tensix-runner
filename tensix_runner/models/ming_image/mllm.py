# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Ming-Image's Bailing MoE v2 conditioning model: one causal prefill on the device.

Attention uses a fused Q/K/V, per-head Q/K RMSNorm and the video RoPE on half of each head (the
export orders the lanes for a 128-lane rotate-half). Layers past `first_k_dense_replace` route
each row to 8 of 256 experts with a sigmoid router, an expert bias for selection and
group-limited top-k (top-2 sums choose 4 of 8 groups); the 256 query rows use the image router
and every other row the text router. Selection, weights, the experts and their weighted sum run
on the device. The host reads the chosen ids back to lay out each expert's rows (a schedule,
like token ids), and the device gathers the rows, runs all experts in one batched matmul per
projection and adds each row's results back with its routing weights.
"""

from dataclasses import dataclass

import torch

from ... import ops
from ..z_image.bundle import TILE, PackedSwiGLU

NEG = -1e30


def padded(n):
    return -(-n // TILE) * TILE


@dataclass(frozen=True)
class Config:
    dim: int
    heads: int
    kv_heads: int
    head_dim: int
    layers: int
    first_dense: int
    experts: int
    k: int
    groups: int
    topk_groups: int
    scale: float
    eps: float
    vocab: int

    @classmethod
    def of(cls, c):
        return cls(
            c["hidden_size"],
            c["num_attention_heads"],
            c["num_key_value_heads"],
            c["head_dim"],
            c["num_hidden_layers"],
            c["first_k_dense_replace"],
            c["num_experts"],
            c["num_experts_per_tok"],
            c["n_group"],
            c["topk_group"],
            float(c["routed_scaling_factor"]),
            float(c["rms_norm_eps"]),
            c["vocab_size"],
        )


def _uint32(device, values, rows):
    import ttnn

    t = torch.zeros((1, rows), dtype=torch.int32)
    t[0, : len(values)] = torch.as_tensor(values, dtype=torch.int32)
    return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


def _row_major_table(device, value, dtype=None):
    import ttnn

    return ttnn.as_tensor(
        value,
        dtype=dtype or ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class VideoRope:
    """Gather BF16 cos/sin rows by position and take the width lanes from the width position."""

    def __init__(self, device, component, offset):
        import ttnn

        rotary = component.rotary
        self.device, self.offset = device, offset
        self.cos = _row_major_table(device, rotary["cos"].to(torch.bfloat16))
        self.sin = _row_major_table(device, rotary["sin"].to(torch.bfloat16))
        lanes = rotary["w_lanes"].to(torch.bfloat16).reshape(1, 1, 1, -1)
        self.w_lanes = ttnn.as_tensor(
            lanes,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.t_lanes = ttnn.as_tensor(
            1 - lanes,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.limit = rotary["cos"].shape[0]

    def rows(self, t_positions, w_positions):
        """[1, 1, S, head_dim] cos and sin for S rows of (t = h, w) positions."""
        import ttnn

        n = padded(len(t_positions))
        ids = [p + self.offset for p in (*t_positions, *w_positions)]
        if min(ids) < 0 or max(ids) >= self.limit:
            raise ValueError("position outside the exported RoPE table")
        t_ids = _uint32(self.device, ids[: len(t_positions)], n)
        w_ids = _uint32(self.device, ids[len(t_positions) :], n)

        def gather(ids, table):
            rows = ttnn.embedding(ids, table, layout=ttnn.TILE_LAYOUT)
            return ttnn.reshape(rows, (1, 1, n, rows.shape[-1]))

        out = []
        for table in (self.cos, self.sin):
            t, w = gather(t_ids, table), gather(w_ids, table)
            # Lane masks are 0 or 1, so the blend selects values exactly.
            out.append(ttnn.add(ttnn.multiply(t, self.t_lanes), ttnn.multiply(w, self.w_lanes)))
        return tuple(out)


class Router:
    """FP32 logits of one router and its bias-corrected group-limited top-k."""

    def __init__(self, device, component, prefix, cfg):
        import ttnn

        self.cfg, self.device = cfg, device
        self.weight = component.matrix(device, prefix + ".weight")
        self.bias = component.row(device, prefix + ".expert_bias", ttnn.float32)

    def logits(self, x):
        import ttnn

        c = self.cfg
        if ops.bf16_matmul(x.device()):
            # Simulated Wormhole accumulates matmuls in BF16: take FP32 products and sums.
            w = ttnn.reshape(
                ttnn.typecast(ttnn.transpose(self.weight, -1, -2), ttnn.float32),
                (1, 1, c.experts, c.dim),
            )
            inputs = ttnn.transpose(ttnn.typecast(x, ttnn.float32), 1, 2)
            dots = ttnn.sum(ttnn.multiply(inputs, w), dim=3, keepdim=True)
            return ttnn.transpose(ttnn.transpose(dots, 2, 3), 1, 2)
        return ttnn.linear(
            x,
            self.weight,
            dtype=ttnn.float32,
            compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=x.device()),
        )


def route(logits, bias, cfg):
    """Return uint16 ids [1, 1, S, k] and FP32 weights [1, 1, S, k] for FP32 logits."""
    import ttnn

    rows, e, g = logits.shape[-2], cfg.experts, cfg.groups
    scores = ttnn.sigmoid(logits)
    biased = ttnn.add(scores, bias)
    # Each group's score is the sum of its two best biased scores.
    grouped = ttnn.reshape(biased, (1, rows, g, e // g))
    best = ttnn.max(grouped, dim=-1, keepdim=True)
    rest = ttnn.subtract(grouped, ttnn.multiply(ttnn.eq(grouped, best), -NEG))
    second = ttnn.max(rest, dim=-1, keepdim=True)
    group = ttnn.add(best, second)  # [1, S, g, 1]
    others = ttnn.repeat(ttnn.reshape(group, (1, rows, 1, g)), (1, 1, g, 1))
    rank = ttnn.sum(ttnn.gt(others, ttnn.repeat(group, (1, 1, 1, g))), dim=-1, keepdim=True)
    keep = ttnn.lt(rank, float(cfg.topk_groups))  # fewer than topk_groups groups score higher
    keep = ttnn.reshape(ttnn.repeat(keep, (1, 1, 1, e // g)), (1, 1, rows, e))
    masked = ttnn.add(biased, ttnn.multiply(ttnn.rsub(keep, 1.0), NEG))
    _, ids = ttnn.topk(masked, cfg.k, dim=-1)
    weights = ttnn.gather(scores, 3, ids)
    total = ttnn.sum(weights, dim=3, keepdim=True)
    weights = ttnn.div(weights, ttnn.add(total, 1e-20))
    return ids, ttnn.multiply(weights, cfg.scale)


class MoE:
    """The shared expert plus 8 routed experts per row, all experts batched in one matmul."""

    def __init__(self, device, component, prefix, cfg):
        import ttnn

        self.cfg, self.device = cfg, device
        self.text = Router(device, component, prefix + "mlp.gate", cfg)
        self.image = Router(device, component, prefix + "mlp.image_gate", cfg)
        projections = ("gate_proj", "up_proj", "down_proj")
        names = [prefix + f"mlp.shared_experts.{p}.weight" for p in projections]
        self.shared = PackedSwiGLU(component, device, names)
        stacked = [
            prefix + f"mlp.experts.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")
        ]
        self.fmts = [component.formats[n] for n in stacked]
        self.gate, self.up, self.down = (component.stacked(device, n) for n in stacked)
        experts = torch.arange(cfg.experts, dtype=torch.float32)
        self.lanes = ttnn.as_tensor(
            experts.reshape(1, 1, 1, -1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.diagonal = ttnn.as_tensor(
            torch.eye(cfg.experts).reshape(cfg.experts, 1, cfg.experts).unsqueeze(0),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.last_ids = None

    def _routes(self, x, image_rows):
        """Ids and weights, the image router on image_rows (start, end) and text elsewhere."""
        import ttnn

        n = x.shape[-2]
        start, end = image_rows
        parts = []
        for router, a, b in ((self.text, 0, start), (self.image, start, end), (self.text, end, n)):
            if b > a:
                parts.append(router.logits(ttnn.slice(x, [0, 0, a, 0], [1, 1, b, self.cfg.dim])))
        logits = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
        bias = (self.text.bias, self.image.bias)
        ids_parts, weight_parts = [], []
        for (a, b), which in (((0, start), 0), ((start, end), 1), ((end, n), 0)):
            if b > a:
                ids, w = route(
                    ttnn.slice(logits, [0, 0, a, 0], [1, 1, b, self.cfg.experts]),
                    bias[which],
                    self.cfg,
                )
                ids_parts.append(ids)
                weight_parts.append(w)
        if len(ids_parts) == 1:
            return ids_parts[0], weight_parts[0]
        return ttnn.concat(ids_parts, dim=2), ttnn.concat(weight_parts, dim=2)

    def __call__(self, x, valid, image_rows):
        """x [1, 1, S, dim] normed rows; valid real rows; image_rows the query rows."""
        import ttnn

        c, n = self.cfg, x.shape[-2]
        shared = self.shared(x)
        ids, weights = self._routes(x, image_rows)
        chosen = ttnn.to_torch(ids).reshape(-1, c.k)[:valid].long()
        self.last_ids = chosen.sort(dim=-1).values
        slots = [[] for _ in range(c.experts)]
        for row, experts in enumerate(chosen.tolist()):
            for e in experts:
                slots[e].append(row)
        width = padded(max(len(s) for s in slots))
        index = [r for s in slots for r in (*s, *[n] * (width - len(s)))]
        total = c.experts * width
        idx = _uint32(self.device, index, total)

        # Coefficient table [S + pad, experts], FP32 kept as BF16 high and low parts.
        coeff = None
        ids32 = ttnn.typecast(ids, ttnn.float32)
        for k in range(c.k):
            hit = ttnn.eq(ttnn.slice(ids32, [0, 0, 0, k], [1, 1, n, k + 1]), self.lanes)
            term = ttnn.multiply(hit, ttnn.slice(weights, [0, 0, 0, k], [1, 1, n, k + 1]))
            coeff = term if coeff is None else ttnn.add(coeff, term)
        high = ttnn.typecast(coeff, ttnn.bfloat16)
        low = ttnn.typecast(ttnn.subtract(coeff, ttnn.typecast(high, ttnn.float32)), ttnn.bfloat16)
        pad = ttnn.zeros(
            (1, 1, TILE, 2 * c.experts),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        table = ttnn.concat([ttnn.concat([high, low], dim=3), pad], dim=2)
        rows_pad = ttnn.zeros(
            (1, 1, TILE, c.dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device
        )
        source = ttnn.concat([x, rows_pad], dim=2)

        def gather(table):
            table = ttnn.reshape(
                ttnn.to_layout(table, ttnn.ROW_MAJOR_LAYOUT), (n + TILE, table.shape[-1])
            )
            out = ttnn.embedding(idx, table, layout=ttnn.TILE_LAYOUT)
            return ttnn.reshape(out, (1, c.experts, width, table.shape[-1]))

        rows = gather(source)
        cfg_mm = ops.compute_config("hifi4", matmul=True, device=self.device)

        def bmm(a, w, fmt):
            return ttnn.matmul(
                a,
                w,
                compute_kernel_config=ops.compute_config(
                    ops.fidelity_for(fmt), matmul=True, device=self.device
                ),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        hidden = ttnn.multiply(
            ttnn.silu(bmm(rows, self.gate, self.fmts[0])), bmm(rows, self.up, self.fmts[1])
        )
        out = ttnn.typecast(bmm(hidden, self.down, self.fmts[2]), ttnn.float32)
        picked = gather(table)  # [1, experts, width, 2 * experts]
        high = ttnn.slice(picked, [0, 0, 0, 0], [1, c.experts, width, c.experts])
        low = ttnn.slice(picked, [0, 0, 0, c.experts], [1, c.experts, width, 2 * c.experts])
        weight = ttnn.add(
            ttnn.sum(
                ttnn.typecast(ttnn.multiply(high, self.diagonal), ttnn.float32), dim=3, keepdim=True
            ),
            ttnn.sum(
                ttnn.typecast(ttnn.multiply(low, self.diagonal), ttnn.float32), dim=3, keepdim=True
            ),
        )
        scaled = ttnn.typecast(ttnn.multiply(out, weight), ttnn.bfloat16)
        scaled = ttnn.reshape(scaled, (1, 1, total, c.dim))
        # Scatter: row r of the sum takes every slot that holds row r (padding slots hold n).
        positions = ttnn.as_tensor(
            torch.arange(n, dtype=torch.float32).reshape(1, 1, n, 1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        slot_rows = ttnn.as_tensor(
            torch.tensor(index, dtype=torch.float32).reshape(1, 1, 1, total),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        scatter = ttnn.typecast(ttnn.eq(positions, slot_rows), ttnn.bfloat16)  # [1, 1, n, total]
        routed = ttnn.matmul(
            scatter, scaled, compute_kernel_config=cfg_mm, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        return ttnn.add(routed, shared)


class Layer:
    def __init__(self, device, component, i, cfg):
        p = f"model.layers.{i}."
        self.cfg, self.device = cfg, device
        self.qkv_fmt = component.formats[p + "attention.query_key_value.weight"]
        self.qkv = component.matrix(device, p + "attention.query_key_value.weight")
        self.dense = component.matrix(device, p + "attention.dense.weight")
        self.q_norm = ops.norm_weight(device, component.get(p + "attention.q_norm.weight"))
        self.k_norm = ops.norm_weight(device, component.get(p + "attention.k_norm.weight"))
        self.in_norm = ops.norm_weight(device, component.get(p + "input_layernorm.weight"))
        self.mlp_norm = ops.norm_weight(
            device, component.get(p + "post_attention_layernorm.weight")
        )
        self.sdpa = ops.sdpa_config(device)
        if i < cfg.first_dense:
            names = [p + f"mlp.{x}.weight" for x in ("gate_proj", "up_proj", "down_proj")]
            self.mlp = PackedSwiGLU(component, device, names)
            self.moe = None
        else:
            self.moe = MoE(device, component, p, cfg)

    def attention(self, x, rope):
        import ttnn

        c = self.cfg
        cos, sin = rope
        q, k, v = ops.split_qkv(ops.linear(x, self.qkv), c.heads, c.kv_heads)
        q = ttnn.experimental.rotary_embedding_hf(
            ops.rms_norm(q, self.q_norm, c.eps), cos, sin, is_decode_mode=False
        )
        k = ttnn.experimental.rotary_embedding_hf(
            ops.rms_norm(k, self.k_norm, c.eps), cos, sin, is_decode_mode=False
        )
        out = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=c.head_dim**-0.5,
            program_config=self.sdpa,
            compute_kernel_config=ops.compute_config(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return ops.linear(ops.join_heads(out), self.dense)

    def __call__(self, x, rope, valid, image_rows):
        import ttnn

        c = self.cfg
        x = ttnn.add(x, self.attention(ops.rms_norm(x, self.in_norm, c.eps), rope))
        h = ops.rms_norm(x, self.mlp_norm, c.eps)
        mlp = self.mlp(h) if self.moe is None else self.moe(h, valid, image_rows)
        return ttnn.add(x, mlp)


class Bailing:
    """The conditioning model's layers, embedding, final norm and video RoPE on one device."""

    def __init__(self, device, component, *, layers=None):
        import ttnn

        self.device, self.component = device, component
        self.cfg = cfg = Config.of(component.config)
        self.embedding = _row_major_table(device, component.get("model.word_embeddings.weight"))
        self.norm = ops.norm_weight(device, component.get("model.norm.weight"))
        self.rope = VideoRope(device, component, 128)
        indices = range(cfg.layers) if layers is None else layers
        self.layers = {i: Layer(device, component, i, cfg) for i in indices}
        self._ttnn = ttnn

    def embed(self, ids):
        import ttnn

        n = padded(len(ids))
        rows = ttnn.embedding(_uint32(self.device, ids, n), self.embedding, layout=ttnn.TILE_LAYOUT)
        return ttnn.reshape(rows, (1, 1, n, self.cfg.dim))

    def forward(self, x, positions, valid, image_rows, keep=()):
        """Run all layers on embedded rows; return the final normed rows and kept inputs.

        keep lists the layer indices whose inputs are returned (HF hidden_states[i]).
        """
        rope = self.rope.rows(*positions)
        kept = {}
        for i in range(self.cfg.layers):
            if i in keep:
                kept[i] = x
            x = self.layers[i](x, rope, valid, image_rows)
        return ops.rms_norm(x, self.norm, self.cfg.eps), kept
