# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Qwen3.5's routed and shared experts on Blackhole, using the public tensix-kernels MoE pack.

The router and shared scalar gate share a BF16 projection. Routing keeps its FP32 result until
the top-k selection. Only the expert coefficients and shared sigmoid are rounded to BF16.
"""

from math import ceil

import torch

from .. import kernels, ops, weights
from ..export import EXPERT_DOWN, EXPERT_GATE_UP, ExportError

TILE = ops.TILE
TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
SHARED = "mlp.shared_expert."


class MoeConfig:
    """Expert dimensions and the routing contract supported by both text exports."""

    def __init__(self, tc):
        for key, value in (
            ("hidden_act", "silu"),
            ("attn_output_gate", True),
            ("attention_bias", False),
            ("mlp_bias", False),
            ("expert_bias", False),
            ("router_bias", False),
            ("norm_topk_prob", True),
            ("scoring_func", "softmax"),
            ("router_score_function", "softmax"),
            ("routed_scaling_factor", 1.0),
            ("n_group", 1),
            ("topk_group", 1),
            ("num_shared_experts", 1),
            ("n_shared_experts", 1),
            ("shared_expert_gate_activation", "sigmoid"),
            ("mamba_ssm_dtype", "float32"),
            ("linear_conv_kernel_dim", 4),
        ):
            if tc.get(key, value) != value:
                raise NotImplementedError(f"{key}={tc[key]!r}: Qwen3.5 MoE requires {value!r}")
        rp = tc.get("rope_parameters") or {}
        if rp.get("rope_type", "default") != "default":
            raise NotImplementedError(f"rope_type={rp['rope_type']!r}: expected default")
        if len(tc["layer_types"]) != tc["num_hidden_layers"]:
            raise ExportError("layer_types length differs from num_hidden_layers")
        for kind in tc["layer_types"]:
            if kind not in ("linear_attention", "full_attention"):
                raise NotImplementedError(f"layer_types: unsupported mixer {kind!r}")
        for field in (
            "hidden_size",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "num_experts",
            "linear_key_head_dim",
            "linear_value_head_dim",
        ):
            value = tc.get(field)
            if type(value) is not int or value < TILE or value % TILE:
                raise NotImplementedError(f"{field}={value!r}: expected a positive multiple of 32")
        self.experts = tc["num_experts"]
        self.k = tc.get("num_experts_per_tok")
        self.width = tc["moe_intermediate_size"]
        self.shared = tc["shared_expert_intermediate_size"]
        if self.experts > 1024:
            raise NotImplementedError(f"num_experts={self.experts}: the router takes at most 1024")
        if type(self.k) is not int or not 1 <= self.k <= min(8, self.experts):
            raise NotImplementedError(f"num_experts_per_tok={self.k}: expected 1 through 8")
        d = tc["head_dim"]
        rotary = int(d * rp.get("partial_rotary_factor", 1.0))
        if not 0 < rotary <= d or rotary % (2 * TILE) or d % (2 * TILE):
            raise NotImplementedError(f"head_dim={d}, rotary width {rotary}: need whole tile pairs")
        if tc["linear_key_head_dim"] != tc["linear_value_head_dim"]:
            raise NotImplementedError("linear_key_head_dim must equal linear_value_head_dim")
        for q, kv in (
            ("num_attention_heads", "num_key_value_heads"),
            ("linear_num_value_heads", "linear_num_key_heads"),
        ):
            if tc[kv] < 1 or tc[q] < 1 or tc[q] % tc[kv]:
                raise NotImplementedError(f"{q} must be a positive multiple of {kv}")


def layer_shapes(c, i):
    """Indexed layer suffixes and their on-disk shapes. Projections include their manifest key."""
    m, h = c.moe, c.dim
    projs = {
        EXPERT_GATE_UP: (m.experts, 2 * m.width, h),
        EXPERT_DOWN: (m.experts, h, m.width),
        "mlp.gate": (m.experts, h),
        "mlp.shared_expert_gate": (1, h),
        SHARED + "gate_proj": (m.shared, h),
        SHARED + "up_proj": (m.shared, h),
        SHARED + "down_proj": (h, m.shared),
    }
    other = {"input_layernorm.weight": (h,), "post_attention_layernorm.weight": (h,)}
    if c.types[i] == "full_attention":
        q, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
        for name, shape in zip("qkvo", [(2 * q, h), (kv, h), (kv, h), (h, q)], strict=True):
            projs[f"self_attn.{name}_proj"] = shape
        other.update(
            dict.fromkeys(("self_attn.q_norm.weight", "self_attn.k_norm.weight"), (c.head_dim,))
        )
    else:
        v = c.v_heads * c.v_dim
        conv = 2 * c.k_heads * c.k_dim + v
        projs.update(
            {
                "linear_attn.in_proj_qkv": (conv, h),
                "linear_attn.in_proj_z": (v, h),
                "linear_attn.in_proj_a": (c.v_heads, h),
                "linear_attn.in_proj_b": (c.v_heads, h),
                "linear_attn.out_proj": (h, v),
            }
        )
        other.update(
            {
                "linear_attn.A_log": (c.v_heads,),
                "linear_attn.dt_bias": (c.v_heads,),
                "linear_attn.conv1d.weight": (conv, 1, c.conv),
                "linear_attn.norm.weight": (c.v_dim,),
            }
        )
    return projs, other


def validate_weights(ex, c, layers, head=False):
    """Check the selected safetensors headers and format entries before any device allocations."""
    from safetensors import SafetensorError

    def check(name, shape, bf16=False):
        if name not in ex.weight_map:
            raise ExportError(f"missing tensor {name}")
        try:
            part = ex.part(name)
        except (OSError, SafetensorError) as err:
            raise ExportError(f"{name} in {ex.weight_map[name]}: {err}") from err
        if tuple(part.get_shape()) != shape:
            raise ExportError(f"{name}: expected {shape}, got {part.get_shape()}")
        if bf16 and part.get_dtype() != "BF16":
            raise ExportError(f"{name}: expected BF16 storage, got {part.get_dtype()}")

    for i in layers:
        prefix = f"{ex.prefix}layers.{i}."
        projs, other = layer_shapes(c, i)
        for name in ex.weight_map:
            if name.startswith((prefix + "mlp.", prefix + "self_attn.")) and name.endswith(
                (".bias", "_bias")
            ):
                raise NotImplementedError(f"{name}: biased projections are unsupported")
        for proj, shape in projs.items():
            name = ex.name(i, proj)
            fmt = ex.formats.get((i, proj))
            if fmt is None:
                raise ExportError(f"{name}: no format in quant4.json")
            required = {
                EXPERT_GATE_UP: "bfp4",
                EXPERT_DOWN: "bfp4",
                "mlp.gate": "bf16",
                "mlp.shared_expert_gate": "bf16",
            }.get(proj)
            if required and fmt != required:
                raise NotImplementedError(f"{name}: requires {required}, got {fmt}")
            check(name, shape, bf16=True)
        for suffix, shape in other.items():
            check(prefix + suffix, shape)
    if head:
        if ex.tied or ex.head_name == ex.embed_name:
            raise NotImplementedError("tie_word_embeddings: Qwen3.5 MoE needs an untied head")
        check(ex.head_name, (c.vocab, c.dim), bf16=True)
        check(ex.embed_name, (c.vocab, c.dim), bf16=True)
        check(ex.prefix + "norm.weight", (c.dim,))
        _ = ex.head_format


def expert_matrices(ex, layer):
    """Stage one layer in moe8.pack's order: [expert, in, up | gate] and [expert, I, H]."""
    gu = ex.get(ex.name(layer, EXPERT_GATE_UP))
    gate, up = gu.chunk(2, dim=1)
    gu = torch.cat((up.transpose(1, 2), gate.transpose(1, 2)), dim=2)
    down = ex.get(ex.name(layer, EXPERT_DOWN))
    return gu, down.transpose(1, 2).contiguous()


def router_matrix(ex, layer):
    """[out, in] BF16 rows for the E experts, the scalar gate, and zeros to the next tile."""
    router = ex.get(ex.name(layer, "mlp.gate"))
    shared = ex.get(ex.name(layer, "mlp.shared_expert_gate"))
    return torch.cat((router, shared, router.new_zeros(TILE - 1, router.shape[1])))


class ShardedWeight(kernels.Weight):
    """A stored [out, in] matrix packed with unit scale in the dense reader's DRAM layout."""

    def __init__(self, device, w, fmt):
        import ttnn
        from common.device import sharded_memcfg

        self.n, dim = w.shape
        self.t = ttnn.as_tensor(
            w.T.contiguous().reshape(1, 1, dim, self.n),
            dtype=weights.dtype(fmt),
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=sharded_memcfg(device, dim, self.n),
        )


def kernel_modules():
    """Require the public packages before the runner uploads any weights."""
    if not kernels.enabled():
        raise NotImplementedError("Qwen3.5 MoE needs --kernels PATH or TENSIX_KERNELS")
    try:
        from dense_reader import linear
        from moe import moe8, moe_grouped
        from prefill_glu import glu_matmul
    except ImportError as err:
        raise NotImplementedError(
            f"missing Qwen3.5 MoE kernels in {kernels.where()}: {err}"
        ) from err
    return linear, moe8, moe_grouped, glu_matmul


def prompt_capacity(ex, c, layers, head, max_seq, info, view, grouped):
    """Budget each bank's padded weights, caches and prompt workspace before loading the model.

    Sizes below are bytes per bank. Sharded matrices reserve the widest shard on every bank.
    The rotated gate/up split can put a different number of pairs on each bank across experts.
    """
    banks, m, h = info.dram_banks, c.moe, c.dim
    if banks < 1 or banks > 16 or banks > info.grid[0] * info.grid[1]:
        raise NotImplementedError(f"MoE pack cannot split {banks} DRAM banks over grid {info.grid}")
    sizes = []

    def pages(n, page_bytes, count=1):
        sizes.extend([ceil(n / banks) * page_bytes] * count)

    def matrix(out_dim, in_dim, fmt, count=1):
        sizes.extend(
            [ceil(out_dim / (TILE * banks)) * ceil(in_dim / TILE) * TILE_BYTES[fmt]] * count
        )

    pages(max_seq * c.head_dim // 1024, 2048, 2)
    pages(max_seq, 2 * c.head_dim, 2)
    it, ht = m.width // TILE, h // TILE
    pack_banks = min(banks, ht)
    whole, extra = divmod(it, pack_banks)
    cycles, rest = divmod(m.experts, pack_banks)
    pairs = whole * m.experts + cycles * extra + min(rest, extra)
    for i in layers:
        sizes.extend([2 * ht * pairs * 576, m.experts * it * ceil(ht / pack_banks) * 576])
        pages(m.experts, 64)
        matrix(m.experts + TILE, h, "bf16")
        for proj in ("gate", "up"):
            matrix(m.shared, h, ex.formats[i, SHARED + proj + "_proj"])
        matrix(h, m.shared, ex.formats[i, SHARED + "down_proj"])
        pages(h // TILE, 64, 2)
        if c.types[i] == "full_attention":
            q, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
            qkv = [ex.formats[i, f"self_attn.{j}_proj"] for j in "qkv"]
            if len(set(qkv)) == 1:
                matrix(q + 2 * kv, h, qkv[0])
            else:
                for out, tag in zip((q, kv, kv), qkv, strict=True):
                    matrix(out, h, tag)
            matrix(q, h, qkv[0])
            matrix(h, q, ex.formats[i, "self_attn.o_proj"])
            pages(max_seq * kv // 1024, 2048, 2)
            pages(1, ceil(max_seq // TILE * 4 / 64) * 64)
            pages(c.head_dim // TILE, 64, 2)
        else:
            v = c.v_heads * c.v_dim
            conv = 2 * c.k_heads * c.k_dim + v
            matrix(conv, h, ex.formats[i, "linear_attn.in_proj_qkv"])
            matrix(v, h, ex.formats[i, "linear_attn.in_proj_z"])
            matrix(h, v, ex.formats[i, "linear_attn.out_proj"])
            a, b = (ex.formats[i, "linear_attn.in_proj_" + j] for j in "ab")
            if a == b and c.v_heads % TILE == 0:
                matrix(2 * c.v_heads, h, a)
            else:
                matrix(c.v_heads, h, a)
                matrix(c.v_heads, h, b)
            pages(conv // TILE, 2048, 2 * c.conv - 1)
            pages(ceil(c.v_heads / TILE), 4096, 2)
            pages(c.v_heads * c.k_dim * c.v_dim // 1024, 4096)
            pages(c.v_dim // TILE, 64)
    if head:
        pages(c.vocab, 2 * h)
        step = ceil(c.vocab / (16 * TILE)) * TILE
        pages(step * 16, 2 * h)
        matrix(step, h, ex.head_format, 16)
        pages(h // TILE, 64)
    # The prompt's mixer temporaries and residuals coexist with the resident weights.
    # Round row-major pages and tile allocations separately, including the largest single span.
    pages(max_seq * h // 1024, 2048, 4)
    if any(c.types[i] == "linear_attention" for i in layers):
        conv = 2 * c.k_heads * c.k_dim + c.v_heads * c.v_dim
        pages(max_seq * conv // 1024, 2048, 4)
        pages(c.v_heads * c.k_dim * c.v_dim // 1024, 4096, 2)
    if any(c.types[i] == "full_attention" for i in layers):
        pages(max_seq * (c.heads + 2 * c.kv_heads) * c.head_dim // 1024, 2048, 2)

    free, span = view.total_bytes_free_per_bank, view.largest_contiguous_bytes_free_per_bank
    # The short-row union may contain every expert, even at just one tile of prompt rows.
    short = ceil(min(m.experts, TILE * m.k) * it / banks) * 2048
    for rows in range(min(1024, max_seq), 0, -TILE):
        gathered = grouped.n_max_rows(rows, m.k, m.experts, 1)
        if gathered > 65536:
            continue
        scratch = [short, ceil(rows / banks) * (4 * (m.experts + TILE) + 2 * (h + m.shared))]
        if rows > TILE:
            # The grouped planner holds three row tables, two indices and a coefficient per
            # gathered row, one word per unit, and two counters per expert on a single core.
            row_tables = 3 * (rows // TILE) * 2048
            plan = row_tables + 10 * gathered + 4 * (gathered // TILE + 1) + 8 * m.experts
            if ceil(plan / 64) * 64 + grouped.L1_MARGIN > info.l1_bytes:
                continue
            scratch.extend(
                [
                    ceil(rows * m.k * h / (1024 * banks)) * 4096,
                    ceil(gathered / banks) * (2 * h + 12),
                ]
            )
        if sum(sizes) + sum(scratch) <= free and max(*sizes, *scratch) <= span:
            return rows
    raise MemoryError(
        f"Qwen3.5 MoE cannot fit {len(layers)} layers, head={head}, max_seq={max_seq}"
        f" in DRAM: {free} bytes free per bank, largest block {span}"
    )


def _alloc(device, rows, width, dtype):
    import ttnn

    return ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, rows, width)), dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )


def _rows(x, start, n):
    """A contiguous run of real rows, keeping the tile layout and the logical width."""
    import ttnn

    if start == 0 and x.shape[-2] == n:
        return x
    return ttnn.slice(x, [0, 0, start, 0], [1, 1, start + n, x.shape[-1]])


class SparseMLP:
    """One resident expert pack, one FP32 router and one independently gated shared MLP."""

    def __init__(self, model, i):
        ex, dev, c = model.export, model.device, model.cfg
        self.dr, self.moe8, self.grouped, self.glu = model.moe_kernels
        self.cfg, self.chunk = c.moe, model.moe_rows
        self.grid = model.device_info.grid
        # The down reader issues a DRAM request on every assigned core. Give each at least
        # one output tile, including on the least populated bank of a narrow fixture or model.
        tiles = c.dim // TILE
        banks = min(tiles, self.moe8.resolve_banks(dev))
        self.pack = self.moe8.pack(
            dev,
            *expert_matrices(ex, i),
            banks=banks,
            cores_per_bank=min(3, tiles // banks),
            kblock=False,
        )
        self.router = ShardedWeight(dev, router_matrix(ex, i), "bf16").t
        self.route_kw = {"experts": self.cfg.experts, "kind": "softmax", "norm": True, "scale": 1}
        gate, up, down = (SHARED + p + "_proj" for p in ("gate", "up", "down"))
        self.fuse = ex.formats[i, gate] == ex.formats[i, up]

        def shared(proj):
            w, fmt = ex.get(ex.name(i, proj)), ex.formats[i, proj]
            if self.fuse:
                return ShardedWeight(dev, w, fmt).t
            return ops.matrix(dev, w, fmt, kernel=False)

        self.gate, self.up = shared(gate), shared(up)
        self.down = ShardedWeight(dev, ex.get(ex.name(i, down)), ex.formats[i, down])

    def _shared_glu(self, x):
        """The short dense-reader GLU or the prompt multicast GLU when its plan fits L1."""
        import ttnn

        n, w = x.shape[-2], self.cfg.shared
        if self.fuse and n <= TILE:
            try:
                return self.dr.linear(
                    x, (self.gate, self.up), None, activation="swiglu", fidelity="hifi4"
                )
            except RuntimeError as err:
                if "no configuration fits" not in str(err):
                    raise
        if self.fuse and n > TILE:
            gx, gy = self.grid
            pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(gx, gy),
                in0_block_w=1,
                out_subblock_h=1,
                out_subblock_w=1,
                per_core_M=ceil(n / (TILE * gy)),
                per_core_N=ceil(w / (TILE * gx)),
                transpose_mcast=False,
                fused_activation=None,
                fuse_batch=True,
            )
            out = _alloc(x.device(), n, w, ttnn.bfloat16)
            kw = {
                "act": "silu",
                "mode": "exact",
                "nb": w,
                "program_config": pc,
                "compute_kernel_config": ops.compute_config("hifi4"),
            }
            try:
                self.glu.plan(x, self.gate, self.up, out, **kw)
            except ValueError:
                ttnn.deallocate(out)
            else:
                return self.glu.glu_matmul(x, self.gate, self.up, out, **kw)
        g, u = (
            ops.linear(x, ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG))
            for t in (self.gate, self.up)
        )
        return ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])

    def _short(self, x, logits):
        """Route real rows and apply each coefficient once, before its expert's down matrix."""
        import ttnn

        n, k = x.shape[-2], self.cfg.k
        ids = _alloc(x.device(), n, k, ttnn.uint16)
        coeff = _alloc(x.device(), n, k, ttnn.bfloat16)
        shared = _alloc(x.device(), n, 1, ttnn.bfloat16)
        self.moe8.route(logits, ids, coeff, k, shared=shared, **self.route_kw)
        kw = {"fidelity": "hifi4", "memory_config": ttnn.DRAM_MEMORY_CONFIG}
        if n == 1:
            h = self.moe8.gate_up(x, self.pack, ids, coeff, k, act="silu", **kw)
            routed = self.moe8.down(h, self.pack, ids, k, **kw)
        else:
            h = self.moe8.gate_up_rows(x, self.pack, ids, coeff, k, n, act="silu", **kw)
            routed = self.moe8.down_rows(h, self.pack, ids, k, n, **kw)
        return _rows(routed, 0, n), shared

    def _chunk(self, x):
        import ttnn

        n = x.shape[-2]
        if n % TILE:
            x = ttnn.fill_implicit_tile_padding(x, 0.0)
        logits = self.dr.matmul(x, self.router, None, fidelity="hifi4", out32=True)
        if n <= TILE:
            routed, gate = self._short(x, logits)
        else:
            routed, buffers = self.grouped.moe(
                x,
                self.pack,
                logits,
                self.cfg.k,
                act="silu",
                nh=1,
                fidelity="hifi4",
                rows_per_call=self.chunk,
                route_kw=dict(self.route_kw, shared=True),
            )
            gate = _rows(buffers["shared"], 0, n)
        shared = ops.linear(self._shared_glu(x), self.down)
        return ttnn.add(routed, ttnn.multiply(shared, gate))

    def __call__(self, x, n):
        """Run real rows in order and zero the unused rows of a partial prompt tile."""
        import ttnn

        parts = [
            self._chunk(_rows(x, start, min(self.chunk, n - start)))
            for start in range(0, n, self.chunk)
        ]
        y = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
        if n < x.shape[-2]:
            y = ttnn.fill_implicit_tile_padding(y, 0.0)
        return ops.rows(y, x.shape[-2])
