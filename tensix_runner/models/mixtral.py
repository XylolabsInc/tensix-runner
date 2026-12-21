# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Mixtral sparse MoE (`mixtral`) on Tensix (e.g., Speed-2-Decider and Speed-2-Decider-Pro).

Each decoder layer: RMSNorm, grouped-query attention with standard HF RoPE (no q/k norm, no
attention bias), residual add, RMSNorm, and a sparse SwiGLU MoE block with softmax-after-top-k
routing (no shared experts, no router bias). Supports both tied and untied `lm_head`, and both
BFP8 and BFP4 packed 3-D expert tensors (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`)."""

from math import ceil

import torch

from .. import kernels, ops
from ..export import EXPERT_DOWN, EXPERT_GATE_UP, ExportError
from ..kv import PagedKV
from .minicpm5_moe import pack_stacked, router_logits, sparse_grid
from .qwen3 import TILE, Qwen3, Qwen3Layer
from .qwen3 import Config as Qwen3Config

TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
EXPERT_PROJS = (EXPERT_GATE_UP, EXPERT_DOWN)


class Config(Qwen3Config):
    """Validated Mixtral sparse MoE config."""

    def __init__(self, tc):
        for key, value in (
            ("hidden_act", "silu"),
            ("attention_bias", False),
            ("mlp_bias", False),
        ):
            if tc.get(key, value) != value:
                raise NotImplementedError(f"mixtral: {key}={tc[key]!r}, expected {value!r}")
        if tc.get("sliding_window") is not None:
            raise NotImplementedError(f"mixtral: sliding_window={tc['sliding_window']!r}")
        super().__init__(tc, llama=True)
        self.experts = tc["num_local_experts"]
        self.k = tc["num_experts_per_tok"]
        self.expert = tc["intermediate_size"]
        self.scale = 1.0
        widths = {
            "hidden_size": self.dim,
            "intermediate_size": self.expert,
            "num_local_experts": self.experts,
            "head_dim": self.head_dim,
        }
        for key, value in widths.items():
            if type(value) is not int or value < TILE or value % TILE:
                raise NotImplementedError(f"mixtral: {key}={value!r}, not a multiple of 32")
        if self.heads % self.kv_heads:
            raise NotImplementedError("mixtral: heads must be a multiple of kv heads")
        if type(self.k) is not int or not 1 <= self.k <= min(16, self.experts):
            raise NotImplementedError(f"mixtral: num_experts_per_tok={self.k!r}, 1 to 16")


def layer_shapes(c, _i):
    """{name: (shape, stored dtype)} of decoder layer i's tensors, names after `layers.{i}.`."""
    h, q, kv = c.dim, c.heads * c.head_dim, c.kv_heads * c.head_dim
    return {
        "input_layernorm.weight": ((h,), None),
        "post_attention_layernorm.weight": ((h,), None),
        "self_attn.q_proj.weight": ((q, h), "BF16"),
        "self_attn.k_proj.weight": ((kv, h), "BF16"),
        "self_attn.v_proj.weight": ((kv, h), "BF16"),
        "self_attn.o_proj.weight": ((h, q), "BF16"),
        "mlp.gate.weight": ((c.experts, h), "BF16"),
        EXPERT_GATE_UP: ((c.experts, 2 * c.expert, h), "BF16"),
        EXPERT_DOWN: ((c.experts, h, c.expert), "BF16"),
    }


def projections():
    """The quantized projections quant4.json must declare for each Mixtral layer."""
    return [*(f"self_attn.{p}" for p in ATTENTION), *EXPERT_PROJS]


def validate(export, c, layers, head):
    """Check selected tensors' shapes, dtypes and formats before device allocation."""
    from safetensors import SafetensorError

    def check(name, shape, dtype):
        if name not in export.weight_map:
            raise ExportError(f"missing tensor {name}")
        try:
            part = export.part(name)
            got, stored = tuple(part.get_shape()), part.get_dtype()
        except (OSError, SafetensorError) as err:
            raise ExportError(f"{name}: {err}") from err
        if got != shape or (dtype is not None and stored != dtype):
            raise ExportError(f"{name}: expected {shape} {dtype or ''}, found {got} {stored}")

    wanted = set(projections())
    allowed_manifest = wanted | {"mlp.gate"}
    for i in layers:
        if not 0 <= i < c.layers:
            raise ValueError(f"mixtral: layer {i} outside 0..{c.layers - 1}")
        prefix = f"{export.prefix}layers.{i}."
        shapes = layer_shapes(c, i)
        for name, (shape, dtype) in shapes.items():
            check(prefix + name, shape, dtype)
        expected = {prefix + name for name in shapes}
        extra = sorted(n for n in export.weight_map if n.startswith(prefix) and n not in expected)
        if extra:
            if extra[0].endswith(".bias"):
                raise NotImplementedError(f"{extra[0]}: projection biases are unsupported")
            raise ExportError(f"{extra[0]}: unexpected tensor")
        listed = {proj for layer, proj in export.formats if layer == i}
        if missing := wanted - listed:
            raise ExportError(f"layer {i} {min(missing)}: no format in quant4.json")
        if unknown := listed - allowed_manifest:
            raise ExportError(f"layer {i} {min(unknown)}: not a projection of this layer")
        qkv = {export.formats[(i, f"self_attn.{n}")] for n in ATTENTION[:3]}
        if len(qkv) != 1:
            raise NotImplementedError(f"layer {i}: q, k and v in different formats {qkv}")
    if head:
        check(export.head_name, (c.vocab, c.dim), "BF16")
        check(export.embed_name, (c.vocab, c.dim), "BF16")
        check(f"{export.prefix}norm.weight", (c.dim,), None)
        _ = export.head_format


def dram_plan(c, fmt, layers, head, max_seq, banks):
    """(resident bytes per bank, peak scratch bytes per bank, largest allocation per bank)."""
    sizes = []

    def pages(count, size):
        sizes.append(ceil(count / banks) * size)

    def tiles(rows, cols, f):
        pages(ceil(rows / TILE) * ceil(cols / TILE), TILE_BYTES[f])

    seq = ceil(max_seq / TILE) * TILE
    q, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
    for i in layers:
        f_qkv = fmt(i, "self_attn.q_proj")
        tiles(c.dim, q + 2 * kv, f_qkv)
        tiles(q, c.dim, fmt(i, "self_attn.o_proj"))
        pages(2, c.dim * 2)
        for _ in range(2):
            pages(seq // TILE * c.kv_heads * c.head_dim // TILE, 2048)
        pages(1, ceil(seq // TILE * 4 / 64) * 64)
        tiles(c.dim, c.experts, "bf16")
        f_gu = fmt(i, EXPERT_GATE_UP)
        f_dn = fmt(i, EXPERT_DOWN)
        pages(c.experts * (c.dim // TILE) * (c.expert // TILE), TILE_BYTES[f_gu])
        pages(c.experts * (c.dim // TILE) * (c.expert // TILE), TILE_BYTES[f_gu])
        pages(c.experts * (c.expert // TILE) * (c.dim // TILE), TILE_BYTES[f_dn])
        pages(ceil(c.experts / TILE), 4096)
    if layers:
        for _ in range(4):
            pages(seq * c.head_dim // 1024, 2048)
    if head:
        pages(c.vocab, c.dim * 2)
        tiles(c.dim, c.vocab, fmt(None, "lm_head"))
        pages(1, c.dim * 2)

    stream = [seq * c.dim * 2] * 4
    phases = [stream + [seq * w * 2 for w in (q + 2 * kv, q, q, 2 * kv, q)]]
    routed = [TILE * c.experts * c.expert * 2] * 3 + [TILE * c.experts * c.dim * 2]
    routed += [TILE * c.experts * c.dim * 4] * 2
    routed += [TILE * c.experts * 4 * (c.k + 2), seq * c.dim * 4]
    phases.append(stream + routed)
    if head:
        phases.append(stream + [TILE * c.vocab * 2] * 2 + [TILE * c.vocab * 4] * 3)
    peak = 0
    largest = max(sizes, default=0)
    for phase in phases:
        per_bank = [ceil(n / (4096 * banks)) * 4096 for n in phase]
        peak = max(peak, sum(per_bank))
        largest = max(largest, *per_bank)
    return sum(sizes), peak, largest


def _mixtral_route(logits, k):
    """Mixtral softmax-after-top-k routing: (ids [1, 1, R, k], float32 weights [1, 1, R, k])."""
    import ttnn

    topv, ids = ttnn.topk(logits, k, dim=-1, stable=True)
    w = ttnn.softmax(topv, dim=-1)
    ttnn.deallocate(topv)
    return ids, w


class MixtralSparseMLP:
    """Mixtral routed SwiGLU experts (no shared expert) run via ttnn.sparse_matmul."""

    def __init__(self, model, layer):
        import ttnn

        c, ex, dev = model.cfg, model.export, model.device
        self.cfg, self.device = c, dev
        p = f"{ex.prefix}layers.{layer}."
        use_fast = bool(kernels.enabled() and kernels.fast_linear_mod() is not None)
        self.router = ops.matrix(dev, ex.get(p + "mlp.gate.weight"), "bf16", kernel=use_fast)

        gu_fmt = ex.formats[(layer, EXPERT_GATE_UP)]
        dn_fmt = ex.formats[(layer, EXPERT_DOWN)]
        gu_raw = ex.get(p + EXPERT_GATE_UP)  # [E, 2*I, H]
        dn_raw = ex.get(p + EXPERT_DOWN)  # [E, H, I]
        gate_t = (
            gu_raw[:, : c.expert, :].transpose(-1, -2).contiguous().unsqueeze(0)
        )  # [1, E, H, I]
        up_t = gu_raw[:, c.expert :, :].transpose(-1, -2).contiguous().unsqueeze(0)
        down_t = dn_raw.transpose(-1, -2).contiguous().unsqueeze(0)  # [1, E, I, H]
        del gu_raw, dn_raw

        self.gate = ttnn.to_device(
            pack_stacked(gate_t, gu_fmt), dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        self.up = ttnn.to_device(
            pack_stacked(up_t, gu_fmt), dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        self.down = ttnn.to_device(
            pack_stacked(down_t, dn_fmt), dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        del gate_t, up_t, down_t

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

    def _run_chunk(self, x):
        """One tile-sized chunk x [1, 1, R, dim] (R <= 32) -> [1, 1, R, dim] bf16."""
        import ttnn

        c, rows = self.cfg, x.shape[-2]
        logits = router_logits(x, self.router, c)
        ids, w = _mixtral_route(logits, c.k)
        ttnn.deallocate(logits)

        picks = ttnn.transpose(ttnn.typecast(ids, ttnn.float32), 1, 3)
        chosen = ttnn.eq(self.numbers, picks)
        coeff = ttnn.sum(ttnn.multiply(chosen, ttnn.transpose(w, 1, 3)), dim=1, keepdim=True)
        active = ttnn.max(ttnn.max(chosen, dim=1, keepdim=True), dim=2, keepdim=True)
        mask = ttnn.to_layout(ttnn.typecast(active, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(ids)
        ttnn.deallocate(w)
        ttnn.deallocate(picks)
        ttnn.deallocate(chosen)
        ttnn.deallocate(active)

        kw = {
            "sparsity": mask,
            "is_input_b_sparse": True,
            "dtype": ttnn.bfloat16,
            "compute_kernel_config": self.compute,
        }
        padded = ops.rows(x, TILE)
        g = ttnn.sparse_matmul(padded, self.gate, program_config=self.up_plan, **kw)
        u = ttnn.sparse_matmul(padded, self.up, program_config=self.up_plan, **kw)
        if padded is not x:
            ttnn.deallocate(padded)
        h = ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
        ttnn.deallocate(g)
        ttnn.deallocate(u)
        h = ttnn.reshape(h, (1, c.experts, TILE, c.expert))
        y = ttnn.sparse_matmul(
            h, self.down, program_config=self.down_plan, is_input_a_sparse=True, **kw
        )
        ttnn.deallocate(h)
        ttnn.deallocate(mask)
        y = ttnn.slice(y, [0, 0, 0, 0], [1, c.experts, rows, c.dim])
        scale = ttnn.permute(coeff, (0, 3, 2, 1))
        out = ttnn.sum(ttnn.multiply(y, scale, dtype=ttnn.float32), dim=1, keepdim=True)
        ttnn.deallocate(coeff)
        ttnn.deallocate(scale)
        ttnn.deallocate(y)
        return ttnn.typecast(out, ttnn.bfloat16)

    def __call__(self, x, residual=None, mc=None):
        """Routed MoE over x [1, 1, T, dim], tiled in chunks of 32 rows for prefill."""
        import ttnn

        rows = x.shape[-2]
        if rows <= TILE:
            out = self._run_chunk(x)
        else:
            parts = []
            for s in range(0, rows, TILE):
                e = min(s + TILE, rows)
                chunk = ttnn.slice(x, [0, 0, s, 0], [1, 1, e, self.cfg.dim])
                parts.append(self._run_chunk(chunk))
                ttnn.deallocate(chunk)
            out = ttnn.concat(parts, dim=2)
            for p in parts:
                ttnn.deallocate(p)
        if residual is not None:
            added = ttnn.add(residual, out)
            ttnn.deallocate(out)
            out = added
        if mc is not None and out.memory_config() != mc:
            moved = ttnn.to_memory_config(out, mc)
            ttnn.deallocate(out)
            out = moved
        return out


class MixtralKernelMLP:
    """Mixtral routed SwiGLU experts (no shared expert) via moe8 / moe_fast (--kernels, BFP4/BFP8)."""

    def __init__(self, model, layer):
        import ttnn
        from moe import moe8

        c, ex, dev = model.cfg, model.export, model.device
        self.cfg, self.device, self.moe8 = c, dev, moe8
        p = f"{ex.prefix}layers.{layer}."
        use_fast = bool(kernels.enabled() and kernels.fast_linear_mod() is not None)
        self.router = ops.matrix(dev, ex.get(p + "mlp.gate.weight"), "bf16", kernel=use_fast)

        gu_fmt = ex.formats[(layer, EXPERT_GATE_UP)]
        w_dtype = ttnn.bfloat8_b if gu_fmt == "bfp8" else ttnn.bfloat4_b
        self.fid_fast = "hifi4" if gu_fmt == "bfp8" else "hifi3"

        gu_raw = ex.get(p + EXPERT_GATE_UP)  # [E, 2*I, H] (gate, up)
        gate, up = gu_raw.chunk(2, dim=1)
        gu = torch.cat(
            (up.transpose(1, 2), gate.transpose(1, 2)), dim=2
        ).contiguous()  # [E, H, up|gate]
        dn = ex.get(p + EXPERT_DOWN).transpose(1, 2).contiguous()  # [E, I, H]
        del gu_raw, gate, up

        dg = dev.dram_grid_size()
        banks = max(1, dg.x * dg.y)
        cpb = min(3, max(1, (c.dim // TILE) // banks))
        self.pack = moe8.pack(dev, gu, dn, cores_per_bank=cpb, kblock=False, dtype=w_dtype)
        del gu, dn

        self.moe_fast = None
        try:
            from moe import moe_fast as _mf

            if (
                hasattr(_mf, "gate_up_fast")
                and hasattr(_mf, "down_fast")
                and isinstance(self.pack, dict)
                and not self.pack.get("kblock", False)
                and not self.pack.get("dn8", False)
                and not self.pack.get("gu_bias", False)
                and 1 <= c.k <= 16
            ):
                g_cnt, ncmax = moe8.gu_groups(self.pack["I"] // TILE, self.pack["banks"])
                if g_cnt == 1 and ncmax <= 8:
                    self.moe_fast = _mf
        except ImportError:
            self.moe_fast = None

    def _route(self, logits):
        import ttnn

        c, rows = self.cfg, logits.shape[-2]
        ids = ttnn.empty(
            [1, 1, rows, c.k], dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=self.device
        )
        w = ttnn.empty(
            [1, 1, rows, c.k], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device
        )
        self.moe8.route(
            logits,
            ids,
            w,
            c.k,
            kind="softmax",
            experts=c.experts,
            norm=True,
            scale=c.scale,
        )
        return ids, w

    def _run_chunk(self, x, residual=None, mc=None):
        import ttnn

        c, rows = self.cfg, x.shape[-2]
        logits = router_logits(x, self.router, c)
        ids, w = self._route(logits)
        ttnn.deallocate(logits)

        out_mc = mc if mc is not None else ttnn.DRAM_MEMORY_CONFIG
        options = {"fidelity": "hifi4", "memory_config": ttnn.DRAM_MEMORY_CONFIG}
        if rows == 1:
            if self.moe_fast is not None:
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
                h = self.moe_fast.gate_up_fast(
                    x,
                    self.pack,
                    ids,
                    w,
                    c.k,
                    cpb=cpb_gu,
                    kw=kw_gu,
                    ring=1,
                    fidelity=self.fid_fast,
                    act="silu",
                    compact=True,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
                kw_res = {"residual": residual} if residual is not None else {}
                out = self.moe_fast.down_fast(
                    h,
                    self.pack,
                    ids,
                    c.k,
                    kw=kw_dn,
                    ring=2,
                    fidelity=self.fid_fast,
                    compact=True,
                    memory_config=out_mc,
                    **kw_res,
                )
                ttnn.deallocate(h)
                ttnn.deallocate(ids)
                ttnn.deallocate(w)
                return out
            h = self.moe8.gate_up(x, self.pack, ids, w, c.k, act="silu", **options)
            out = self.moe8.down(h, self.pack, ids, c.k, **options)
            ttnn.deallocate(h)
            ttnn.deallocate(ids)
            ttnn.deallocate(w)
        else:
            h = self.moe8.gate_up_rows(x, self.pack, ids, w, c.k, rows, act="silu", **options)
            out = self.moe8.down_rows(h, self.pack, ids, c.k, rows, **options)
            ttnn.deallocate(h)
            ttnn.deallocate(ids)
            ttnn.deallocate(w)
        if residual is not None:
            added = ttnn.add(residual, out)
            ttnn.deallocate(out)
            out = added
        if mc is not None and out.memory_config() != mc:
            moved = ttnn.to_memory_config(out, mc)
            ttnn.deallocate(out)
            out = moved
        return out

    def __call__(self, x, residual=None, mc=None):
        import ttnn

        rows = x.shape[-2]
        if rows <= TILE:
            return self._run_chunk(x, residual=residual, mc=mc)
        parts = []
        for s in range(0, rows, TILE):
            e = min(s + TILE, rows)
            chunk = ttnn.slice(x, [0, 0, s, 0], [1, 1, e, self.cfg.dim])
            parts.append(self._run_chunk(chunk))
            ttnn.deallocate(chunk)
        out = ttnn.concat(parts, dim=2)
        for p in parts:
            ttnn.deallocate(p)
        if residual is not None:
            added = ttnn.add(residual, out)
            ttnn.deallocate(out)
            out = added
        if mc is not None and out.memory_config() != mc:
            moved = ttnn.to_memory_config(out, mc)
            ttnn.deallocate(out)
            out = moved
        return out


class MixtralLayer(Qwen3Layer):
    """Standard GQA (no QK norm) + Mixtral sparse MLP (moe8/moe_fast under --kernels, else stock)."""

    def __init__(self, model, i):
        ex, dev, c = model.export, model.device, model.cfg
        self.model, self.i = model, i
        self._pack_options = {}
        self.head_sharded = False
        self._norm_after_rope = False
        self.window = None
        self.attn_scale = None
        self.mlp_scale = None
        self.local_heads = c.heads
        self.local_kv_heads = c.kv_heads
        self.q_norm_tile = None
        self.k_norm_tile = None
        p = f"{ex.prefix}layers.{i}."

        def fmt(proj):
            return ex.formats[(i, proj)]

        self.wqkv = self._load_qkv(p, fmt)
        self.o_fmt = fmt("self_attn.o_proj")
        self.wo = ops.matrix(dev, ex.get(p + "self_attn.o_proj.weight"), self.o_fmt)
        self.attn_norm = ops.norm_weight(dev, ex.get(p + "input_layernorm.weight"))
        self.mlp_norm = ops.norm_weight(dev, ex.get(p + "post_attention_layernorm.weight"))
        gu_fmt, dn_fmt = fmt(EXPERT_GATE_UP), fmt(EXPERT_DOWN)
        dg = dev.dram_grid_size()
        banks = max(1, dg.x * dg.y)
        if (
            kernels.enabled()
            and gu_fmt == dn_fmt
            and gu_fmt in ("bfp4", "bfp8")
            and (c.dim // TILE) >= banks
        ):
            self.mlp = MixtralKernelMLP(model, i)
        else:
            self.mlp = MixtralSparseMLP(model, i)
        self.kv = PagedKV(dev, c.kv_heads, c.head_dim, model.max_seq)
        self.attn_prep_k = None
        if (
            kernels.enabled()
            and isinstance(self.wqkv, kernels.Weight)
            and 1 <= c.heads <= 64
            and 1 <= c.kv_heads <= 32
            and c.head_dim % (2 * TILE) == 0
        ):
            try:
                from attention import prep as _aprep
            except ImportError:
                _aprep = None
            if (
                _aprep is not None
                and hasattr(_aprep, "attention_prep")
                and hasattr(_aprep, "gated_join")
            ):
                self.attn_prep_k = _aprep


class Mixtral(Qwen3):
    """Mixtral sparse MoE on one Tensix chip (eager and traced decode, --kernels compatible)."""

    _layer_type = MixtralLayer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        from ..device import info

        c = Config(export.text_config)
        c.check_max_seq(max_seq)
        ids = list(range(c.layers) if layers is None else sorted(set(layers)))
        validate(export, c, ids, head)

        def fmt(layer, proj):
            return export.head_format if layer is None else export.formats[(layer, proj)]

        banks = info(device).dram_banks
        resident, peak, block = dram_plan(c, fmt, ids, head, max_seq, banks)
        import ttnn

        view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        free, largest = view.total_bytes_free_per_bank, view.largest_contiguous_bytes_free_per_bank
        if resident + peak > free or block > largest:
            raise ValueError(
                f"mixtral: {len(ids)} layers, head={head}, max_seq={max_seq} need "
                f"{(resident + peak) * banks:,} DRAM bytes, {free * banks:,} free across {banks} banks"
            )
        self._load(export, device, max_seq, ids, head, trace, c, inv=c.inv_freq(max_seq))
