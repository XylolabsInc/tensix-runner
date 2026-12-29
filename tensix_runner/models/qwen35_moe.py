# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3.5's routed and shared experts on Blackhole, using the public tensix-kernels MoE pack.

The router and shared scalar gate share a BF16 projection. Routing keeps its FP32 result until
the top-k selection. Only the expert coefficients and shared sigmoid are rounded to BF16.
"""

import os
from math import ceil

import numpy as np
import torch

from .. import kernels, ops, weights
from ..export import EXPERT_DOWN, EXPERT_GATE_UP, ExportError, expert_cache_dir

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


def default_projection_format(proj: str) -> str:
    """Default Qwen3.5 MoE Tensix precision rule when `quant4.json` is absent."""
    if proj in (EXPERT_GATE_UP, EXPERT_DOWN):
        return "bfp4"
    if proj in (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
        SHARED + "gate_proj",
        SHARED + "up_proj",
        SHARED + "down_proj",
    ):
        return "bfp8"
    return "bf16"


def default_formats(ex, c=None):
    """Derive {(layer, projection): format} from Qwen3.5 MoE rules when `quant4.json` is absent."""
    from .qwen35 import Config as Qwen35Config

    cfg = c or Qwen35Config(ex.text_config, moe=True)
    out = {}
    for i in range(cfg.layers):
        projs, _ = layer_shapes(cfg, i)
        for proj in projs:
            out[(i, proj)] = default_projection_format(proj)
    return out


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
            if proj in ("mlp.gate", "mlp.shared_expert_gate") and fmt != "bf16":
                raise NotImplementedError(f"{name}: requires bf16, got {fmt}")
            check(name, shape, bf16=True)
        for suffix, shape in other.items():
            check(prefix + suffix, shape)
        expert_format(ex, i)
    if head:
        if ex.tied or ex.head_name == ex.embed_name:
            raise NotImplementedError("tie_word_embeddings: Qwen3.5 MoE needs an untied head")
        check(ex.head_name, (c.vocab, c.dim), bf16=True)
        check(ex.embed_name, (c.vocab, c.dim), bf16=True)
        check(ex.prefix + "norm.weight", (c.dim,))
        _ = ex.head_format


def expert_format(ex, layer):
    """The one format, bfp4 or bfp8, of this layer's routed experts: a moe8 pack stores both matrices in it."""
    formats = {ex.formats.get((layer, proj)) for proj in (EXPERT_GATE_UP, EXPERT_DOWN)}
    if formats not in ({"bfp4"}, {"bfp8"}):
        raise NotImplementedError(
            f"{ex.name(layer, EXPERT_GATE_UP)} and {EXPERT_DOWN}: both must be bfp4 or both bfp8, "
            f"got {sorted(map(str, formats))}"
        )
    return formats.pop()


def pack_options(moe8, fmt):
    """Keywords of moe8.pack and pack_host for routed experts in fmt; bfp4 is the default of every version."""
    if fmt == "bfp4":
        return {}
    if "bfp8" not in getattr(moe8, "NAME_DTYPE", {}):
        raise NotImplementedError("BFP8 experts need tensix-kernels v0.4.0 or later")
    return {"dtype": fmt}


def cached_pack(directory, fmt):
    """meta.json of a stored expert pack in fmt, or None: no pack there, or one in the other format."""
    import json

    if directory is None or not (directory / "meta.json").is_file():
        return None
    meta = json.loads((directory / "meta.json").read_text())
    return meta if meta.get("dtype", "bfp4") == fmt else None


def expert_matrices(ex, layer):
    """Stage one layer in moe8.pack's order: [expert, in, up | gate] and [expert, I, H]."""
    gu = ex.get(ex.name(layer, EXPERT_GATE_UP))
    gate, up = gu.chunk(2, dim=1)
    gu = torch.cat((up.transpose(1, 2), gate.transpose(1, 2)), dim=2)
    down = ex.get(ex.name(layer, EXPERT_DOWN))
    return gu, down.transpose(1, 2).contiguous()


def split_expert_tiles(gate, up, down, chips=1):
    """Stored tiles of a layer's experts (gate and up [H, I, bytes], down [I, H, bytes], one array each)
    as moe8.pack_host_tiles takes them, per chip: split along the inner width, with zero tiles up to the
    next multiple of `chips`. None when the experts' widths differ."""
    width = gate[0].shape[1]
    if any(a.shape[1] != width for a in (*gate, *up)) or any(a.shape[0] != width for a in down):
        return None
    local = ceil(width / chips)

    def cut(a, axis, r):
        a = a[r * local : (r + 1) * local] if axis == 0 else a[:, r * local : (r + 1) * local]
        if a.shape[axis] == local:
            return a
        pad = [(0, 0)] * a.ndim
        pad[axis] = (0, local - a.shape[axis])
        return np.pad(a, pad)

    return [
        tuple([cut(a, axis, r) for a in part] for part, axis in ((gate, 1), (up, 1), (down, 0)))
        for r in range(chips)
    ]


def stored_expert_tiles(ex, layer, fmt, chips=1, shared=()):
    """The layer's experts as the pack holds them, for moe8.pack_host_tiles: per chip the matrices
    (gate, up, down), one uint8 tile array per expert, split along the inner width with zero tiles up to
    the next multiple of `chips`. `shared` names the shared expert's gate, up and down tensors and appends
    it as the last expert. None when a tensor is not stored as transposed tiles in fmt. The stored bytes
    are checked against bf16_sha256 first."""
    names = [ex.name(layer, EXPERT_GATE_UP), ex.name(layer, EXPERT_DOWN), *shared]
    records = getattr(ex, "records", None)
    if records is None or ex.unpacks_records:
        return None
    from ..packed_export import verify

    for name in names:
        rec = records.get(name)
        if rec is None or rec["orientation"] != "transposed" or rec["format"] != fmt:
            return None

    def tiles(name):
        src, rec = ex.packed_source(name)[:], records[name]
        verify(name, src, rec)  # the bytes in memory, which go to the chip as they are
        return src.numpy().reshape(-1, *rec["tiles"], TILE_BYTES[fmt])

    gu, down, *rest = (tiles(name) for name in names)
    width = gu.shape[2] // 2
    gate, up, down = list(gu[:, :, :width]), list(gu[:, :, width:]), list(down)
    for part, one in zip((gate, up, down), rest, strict=False):
        part.append(one[0])
    return split_expert_tiles(gate, up, down, chips)


def router_matrix(ex, layer):
    """[out, in] BF16 rows for the E experts, the scalar gate, and zeros to the next tile."""
    router = ex.get(ex.name(layer, "mlp.gate"))
    shared = ex.get(ex.name(layer, "mlp.shared_expert_gate"))
    return torch.cat((router, shared, router.new_zeros(TILE - 1, router.shape[1])))


class ShardedWeight(kernels.Weight):
    """A stored [out, in] matrix packed with unit scale in fast_linear or dense_reader DRAM layout."""

    def __init__(self, device, w, fmt, *, fast=True, mesh_axis=None):
        import ttnn
        from common.device import sharded_memcfg

        from ..device import chips

        self.n, dim = w.shape
        self._fast = None
        self.mesh_split = False
        self.mesh_axis = "none"
        fl = kernels.fast_linear_mod() if fast else None
        if fl is not None and w.ndim == 2 and dim % TILE == 0 and self.n % TILE == 0:
            n_chips = chips(device)
            if mesh_axis is not None and n_chips > 1:
                self._fast = fl.pack_weight(
                    device, w, weights.dtype(fmt), mesh_chips=n_chips, mesh_axis=mesh_axis
                )
                self.mesh_split = bool(self._fast.get("mesh_split", False))
                self.mesh_axis = self._fast.get("mesh_axis", "none")
            else:
                self._fast = fl.pack_weight(device, w, weights.dtype(fmt))
            self.t = self._fast["w"]
            return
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


def prompt_capacity(ex, c, layers, head, max_seq, info, view, grouped, *, n_chips: int = 1):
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
    it, ht = ceil(m.width / (TILE * max(1, n_chips))), h // TILE
    pack_banks = min(banks, ht)
    whole, extra = divmod(it, pack_banks)
    cycles, rest = divmod(m.experts, pack_banks)
    pairs = whole * m.experts + cycles * extra + min(rest, extra)
    for i in layers:
        tile = TILE_BYTES[expert_format(ex, i)]
        sizes.extend([2 * ht * pairs * tile, m.experts * it * ceil(ht / pack_banks) * tile])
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


def _alloc(device, rows, width, dtype, *, mc=None):
    import ttnn

    return ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, rows, width)),
        dtype,
        ttnn.TILE_LAYOUT,
        device,
        mc or ttnn.DRAM_MEMORY_CONFIG,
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
        self.gu_cpb = os.environ.get("TENSIX_MOE_GU_CPB", "").strip()
        # The down reader issues a DRAM request on every assigned core. Give each at least
        # one output tile, including on the least populated bank of a narrow fixture or model.
        tiles = c.dim // TILE
        banks = min(tiles, self.moe8.resolve_banks(dev))
        self.route_kw = {"experts": self.cfg.experts, "kind": "softmax", "norm": True, "scale": 1}
        gate, up, down = (SHARED + p + "_proj" for p in ("gate", "up", "down"))
        self.fuse = ex.formats[i, gate] == ex.formats[i, up]
        self.fused_router = None
        self.router_sk = None
        self.router_banks = self.router_cpb = 0
        self.shared_folded = False
        self.moe_fast = None
        fmt = expert_format(ex, i)
        pack_kw = pack_options(self.moe8, fmt)
        self.moe_fast_fid = "hifi3" if fmt == "bfp4" else "hifi4"
        try:
            from moe import moe_fast as _mf

            if hasattr(_mf, "gate_up_fast") and hasattr(_mf, "down_fast"):
                self.moe_fast = _mf
        except ImportError:
            pass
        rf = None
        try:
            from moe import router_fused as _rf

            if hasattr(_rf, "pack_router_splitk") and hasattr(_rf, "moe_router_fused"):
                rf = _rf
        except ImportError:
            pass
        append_shared = getattr(self.moe8, "append_shared_expert", None)
        shared_fmts = [ex.formats[i, SHARED + n + "_proj"] for n in ("gate", "up", "down")]
        can_fold = (
            rf is not None
            and append_shared is not None
            and fmt == "bfp4"
            and all(f == "bfp4" for f in shared_fmts)
            and self.cfg.shared == self.cfg.width
            and self.cfg.k + 1 <= 15
        )
        if rf is not None and self.cfg.experts <= 512 and 1 <= self.cfg.k <= 15:
            kt = c.dim // TILE
            nt = ceil((self.cfg.experts + (1 if can_fold else 0)) / TILE)
            chosen = None
            for b in range(min(banks, kt), 0, -1):
                if kt % b:
                    continue
                per_b = kt // b
                for cpb in (2, 1):
                    if per_b % cpb == 0 and b * cpb >= nt:
                        chosen = (b, cpb)
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                rb, rcpb = chosen
                try:
                    self.router_sk = rf.pack_router_splitk(
                        dev,
                        ex.get(ex.name(i, "mlp.gate")),
                        ex.get(ex.name(i, "mlp.shared_expert_gate")),
                        banks=rb,
                        cores_per_bank=rcpb,
                    )
                except (ValueError, RuntimeError):
                    self.router_sk = None
                else:
                    self.fused_router = rf
                    self.router_banks, self.router_cpb = rb, rcpb

        from ..device import chips

        n_chips = chips(dev)
        self.mesh_tp = False
        fold = bool(can_fold and self.fused_router is not None)
        use_mesh_tp = (
            n_chips > 1
            and self.cfg.width % TILE == 0
            and hasattr(self.moe8, "pack_upload_mesh")
            and os.environ.get("TENSIX_MESH_MOE_TP", "1") != "0"
        )
        stored = None
        if hasattr(self.moe8, "pack_host_tiles"):
            stored = stored_expert_tiles(
                ex,
                i,
                fmt,
                n_chips if use_mesh_tp else 1,
                [ex.name(i, p) for p in (gate, up, down)] if fold else (),
            )
        # Stored tiles need no packing, so nothing is read from or written to the cache then.
        cached_dir = None if stored else expert_cache_dir(ex, i)
        cached = cached_pack(cached_dir, fmt)
        if stored:
            cpb = min(3, tiles // banks)
            if use_mesh_tp:
                cpb = min(
                    int(os.environ.get("TENSIX_MOE_PACK_CPB", "0") or 0) or max(1, cpb),
                    max(1, tiles // banks),
                )
            hosts = [
                self.moe8.pack_host_tiles(*part, banks, cores_per_bank=cpb, **pack_kw)
                for part in stored
            ]
            self.shared_folded, self.mesh_tp = fold, use_mesh_tp
            if use_mesh_tp:
                self.pack = self.moe8.pack_upload_mesh(dev, hosts)
            else:
                self.pack = self.moe8.pack_upload(dev, hosts[0])
            del stored, hosts
        elif use_mesh_tp:
            import json as _json

            import numpy as _np

            fold_now = bool(can_fold and self.fused_router is not None)
            i_full = self.cfg.width
            i_pad = ((i_full + n_chips * TILE - 1) // (n_chips * TILE)) * (n_chips * TILE)
            i_loc = i_pad // n_chips
            cpb_want = min(
                int(os.environ.get("TENSIX_MOE_PACK_CPB", "0") or 0)
                or min(3, max(1, tiles // banks)),
                max(1, tiles // banks),
            )
            shard_dirs = (
                [cached_dir / f"tp{n_chips}_s{r}" for r in range(n_chips)]
                if cached_dir is not None
                else None
            )
            hosts = None
            e_want = self.cfg.experts + (1 if fold_now else 0)
            if shard_dirs is not None and all((d / "meta.json").is_file() for d in shard_dirs):
                try:
                    cand = []
                    for d in shard_dirs:
                        hp = _json.loads((d / "meta.json").read_text())
                        if (
                            int(hp.get("E", 0)) != e_want
                            or int(hp.get("I", 0)) != i_loc
                            or int(hp.get("banks", 0)) != banks
                            or hp.get("dtype", "bfp4") != fmt
                        ):
                            raise ValueError("tp cache mismatch")
                        for _k in ("gu_data", "dn_data", "table"):
                            hp[_k] = _np.load(d / f"{_k}.npy", mmap_mode="r")
                        cand.append(hp)
                    hosts = cand
                    self.shared_folded = int(hosts[0]["E"]) > self.cfg.experts
                except Exception:  # noqa: BLE001
                    hosts = None
            if hosts is None:
                gu_exp, down_exp = expert_matrices(ex, i)
                if i_pad > i_full:
                    pad = i_pad - i_full
                    up_p = torch.nn.functional.pad(gu_exp[:, :, :i_full], (0, pad))
                    gt_p = torch.nn.functional.pad(gu_exp[:, :, i_full:], (0, pad))
                    gu_exp = torch.cat([up_p, gt_p], dim=2).contiguous()
                    down_exp = torch.nn.functional.pad(down_exp, (0, 0, 0, pad)).contiguous()
                    i_full = i_pad
                if fold_now:
                    s_gate = ex.get(ex.name(i, gate)).T
                    s_up = ex.get(ex.name(i, up)).T
                    s_down = ex.get(ex.name(i, down)).T.contiguous()
                    if i_pad > self.cfg.shared:
                        pad = i_pad - self.cfg.shared
                        s_gate = torch.nn.functional.pad(s_gate, (0, pad))
                        s_up = torch.nn.functional.pad(s_up, (0, pad))
                        s_down = torch.nn.functional.pad(s_down, (0, 0, 0, pad))
                hosts = []
                for r in range(n_chips):
                    lo, hi = r * i_loc, (r + 1) * i_loc
                    gu_r = torch.cat(
                        [gu_exp[:, :, lo:hi], gu_exp[:, :, i_full + lo : i_full + hi]], dim=2
                    ).contiguous()
                    dn_r = down_exp[:, lo:hi, :].contiguous()
                    hp = self.moe8.pack_host(
                        gu_r, dn_r, banks, cores_per_bank=cpb_want, kblock=False, **pack_kw
                    )
                    if fold_now:
                        s_gu_r = torch.cat([s_up[:, lo:hi], s_gate[:, lo:hi]], dim=1).contiguous()
                        s_dn_r = s_down[lo:hi, :].contiguous()
                        hp = append_shared(hp, s_gu_r, s_dn_r)
                    if shard_dirs is not None:
                        shard_dirs[r].mkdir(parents=True, exist_ok=True)
                        meta = {
                            k: ("bfp8" if "BFLOAT8" in str(v) else "bfp4") if k == "dtype" else v
                            for k, v in hp.items()
                            if k not in ("gu_data", "dn_data", "table")
                        }
                        for _k in ("gu_data", "dn_data", "table"):
                            _np.save(shard_dirs[r] / f"{_k}.npy", _np.ascontiguousarray(hp[_k]))
                        (shard_dirs[r] / "meta.json").write_text(_json.dumps(meta))
                    hosts.append(hp)
                self.shared_folded = fold_now
            self.pack = self.moe8.pack_upload_mesh(dev, hosts)
            self.mesh_tp = True
        elif can_fold and self.fused_router is not None and cached is not None:
            import numpy as _np

            host_pack = cached
            for _k in ("gu_data", "dn_data", "table"):
                host_pack[_k] = _np.load(cached_dir / f"{_k}.npy", mmap_mode="r")
            self.pack = self.moe8.pack_upload(dev, host_pack)
            self.shared_folded = True
        elif can_fold and self.fused_router is not None:
            gu_exp, down_exp = expert_matrices(ex, i)
            host_pack = self.moe8.pack_host(
                gu_exp, down_exp, banks, cores_per_bank=min(3, tiles // banks), kblock=False
            )
            s_gate = ex.get(ex.name(i, gate)).T
            s_up = ex.get(ex.name(i, up)).T
            s_gu = torch.cat([s_up, s_gate], dim=1).contiguous()
            s_down = ex.get(ex.name(i, down)).T.contiguous()
            host_pack = append_shared(host_pack, s_gu, s_down)
            if cached_dir is not None:
                import json as _json

                import numpy as _np

                cached_dir.mkdir(parents=True, exist_ok=True)
                meta = {
                    k: ("bfp8" if "BFLOAT8" in str(v) else "bfp4") if k == "dtype" else v
                    for k, v in host_pack.items()
                    if k not in ("gu_data", "dn_data", "table")
                }
                for _k in ("gu_data", "dn_data", "table"):
                    _np.save(cached_dir / f"{_k}.npy", _np.ascontiguousarray(host_pack[_k]))
                tmp_meta = cached_dir / f"meta.json.tmp.{os.getpid()}"
                tmp_meta.write_text(_json.dumps(meta))
                os.replace(tmp_meta, cached_dir / "meta.json")
            self.pack = self.moe8.pack_upload(dev, host_pack)
            self.shared_folded = True
        elif cached is not None:
            import numpy as _np

            host_pack = cached
            for _k in ("gu_data", "dn_data", "table"):
                host_pack[_k] = _np.load(cached_dir / f"{_k}.npy", mmap_mode="r")
            if int(host_pack["E"]) > self.cfg.experts:
                e_want = self.cfg.experts
                tbl = _np.array(host_pack["table"], copy=True)
                banks_p = int(host_pack["banks"])
                gu_end = int(tbl[e_want, :banks_p].max())
                gu_sz = -(-gu_end // 64) * 64
                estride = (int(host_pack["I"]) // TILE) * int(host_pack["dn_width"]) * 576
                host_pack["E"] = e_want
                host_pack["table"] = tbl[:e_want]
                host_pack["gu_data"] = _np.ascontiguousarray(host_pack["gu_data"][:, :gu_sz])
                host_pack["dn_data"] = _np.ascontiguousarray(
                    host_pack["dn_data"][:, : e_want * estride]
                )
            self.pack = self.moe8.pack_upload(dev, host_pack)
        else:
            gu_exp, down_exp = expert_matrices(ex, i)
            if cached_dir is not None and hasattr(self.moe8, "pack_host"):
                import json as _json

                import numpy as _np

                host_pack = self.moe8.pack_host(
                    gu_exp,
                    down_exp,
                    banks,
                    cores_per_bank=min(3, tiles // banks),
                    kblock=False,
                    **pack_kw,
                )
                cached_dir.mkdir(parents=True, exist_ok=True)
                meta = {
                    k: ("bfp8" if "BFLOAT8" in str(v) else "bfp4") if k == "dtype" else v
                    for k, v in host_pack.items()
                    if k not in ("gu_data", "dn_data", "table")
                }
                for _k in ("gu_data", "dn_data", "table"):
                    _np.save(cached_dir / f"{_k}.npy", _np.ascontiguousarray(host_pack[_k]))
                tmp_meta = cached_dir / f"meta.json.tmp.{os.getpid()}"
                tmp_meta.write_text(_json.dumps(meta))
                os.replace(tmp_meta, cached_dir / "meta.json")
                self.pack = self.moe8.pack_upload(dev, host_pack)
            else:
                self.pack = self.moe8.pack(
                    dev,
                    gu_exp,
                    down_exp,
                    banks=banks,
                    cores_per_bank=min(3, tiles // banks),
                    kblock=False,
                    **pack_kw,
                )
        self.router = ShardedWeight(dev, router_matrix(ex, i), "bf16", fast=False).t

        def shared(proj):
            w, fmt = ex.get(ex.name(i, proj)), ex.formats[i, proj]
            if self.fuse:
                return ShardedWeight(dev, w, fmt, fast=False).t
            return ops.matrix(dev, w, fmt, kernel=False)

        self.gate, self.up = shared(gate), shared(up)
        self.shared_glu_fast = None
        self.shared_glu_fmt = ex.formats[i, gate]
        if (
            self.fuse
            and not self.shared_folded
            and ex.formats[i, gate] == ex.formats[i, up]
            and kernels.fast_linear_mod() is not None
        ):
            self.shared_glu_fast = kernels.Weight.glu_fused(
                dev, ex.get(ex.name(i, gate)), ex.get(ex.name(i, up)), self.shared_glu_fmt
            )
        down_w = ex.get(ex.name(i, down))
        self.down_fast = None
        if self.shared_glu_fast is not None and down_w.ndim == 2 and down_w.shape[1] % TILE == 0:
            if (
                getattr(self.shared_glu_fast, "mesh_split", False)
                and n_chips > 1
                and down_w.shape[1] % (TILE * n_chips) == 0
            ):
                self.down = kernels.Weight(
                    dev, down_w, ex.formats[i, down], interleaved=False, mesh_axis="row"
                )
                self.down_fast = self.down
            else:
                self.down = kernels.Weight(dev, down_w, ex.formats[i, down])
                self.down_fast = self.down
        else:
            self.down = ShardedWeight(dev, down_w, ex.formats[i, down])

    def _shared_glu(self, x, *, scale_tensor=None, scale_col=0):
        """The short dense-reader GLU or the prompt multicast GLU when its plan fits L1."""
        import ttnn

        n, w = x.shape[-2], self.cfg.shared
        if (n == 1 or self.mesh_tp) and self.shared_glu_fast is not None:
            return self.shared_glu_fast.call_glu(
                x,
                ops.fidelity_for(self.shared_glu_fmt),
                0,
                ttnn.L1_MEMORY_CONFIG if n == 1 else ttnn.DRAM_MEMORY_CONFIG,
                scale_tensor=scale_tensor,
                scale_col=scale_col,
            )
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

    def _can_use_fast_pack(self, k_run):
        mf = self.moe_fast
        if mf is None or self.pack.get("gu_bias", False) or self.pack.get("kblock", False):
            return False
        g_cnt, ncmax = self.moe8.gu_groups(self.pack["I"] // TILE, self.pack["banks"])
        return g_cnt == 1 and ncmax <= 8 and not self.pack.get("dn8", False) and 1 <= k_run <= 16

    def can_decode_local(self, *, dense_out=False):
        if getattr(self, "fused_router", None) is None:
            return False
        if getattr(self, "shared_folded", False):
            return (not dense_out) or self._can_use_fast_pack(self.cfg.k + 1)
        if getattr(self, "shared_glu_fast", None) is None:
            return False
        if not isinstance(self.down, kernels.Weight) or getattr(self.down, "_fast", None) is None:
            return False
        if getattr(self, "mesh_tp", False):
            return bool(
                getattr(self.down, "mesh_split", False)
                and getattr(self.down, "mesh_axis", "col") == "row"
            )
        return not getattr(self.down, "mesh_split", False)

    def can_call_local_row(self):
        return bool(getattr(self, "mesh_tp", False) and self.can_decode_local(dense_out=False))

    def _route_decode(self, x):
        """Keep the two routing tiles local for the TensorAccessor readers."""
        import ttnn

        k_eff = self.cfg.k + 1
        k_run = k_eff if self.shared_folded else self.cfg.k
        mc = ttnn.L1_MEMORY_CONFIG if self._can_use_fast_pack(k_run) else ttnn.DRAM_MEMORY_CONFIG
        ids = _alloc(x.device(), 1, k_eff, ttnn.uint16, mc=mc)
        coeff = _alloc(x.device(), 1, k_eff, ttnn.bfloat16, mc=mc)
        self.fused_router.moe_router_fused(
            x,
            self.router_sk,
            ids,
            coeff,
            e=self.cfg.experts,
            k=self.cfg.k,
            slot_id=self.cfg.experts,
            banks=self.router_banks,
            cores_per_bank=self.router_cpb,
        )
        return ids, coeff

    def call_local(self, x, *, mc=None, dense_out=False):
        """Run fused MoE + shared expert locally in L1 without all-reduce (optionally dense-packed)."""
        import ttnn

        l1 = mc or ttnn.L1_MEMORY_CONFIG
        k_eff = self.cfg.k + 1
        ids, coeff = self._route_decode(x)
        if self.shared_folded:
            out = self._run_decode_pack(
                x, ids, coeff, k_eff, mc=l1, reduce=False, dense_out=dense_out
            )
            ttnn.deallocate(ids)
            ttnn.deallocate(coeff)
            return out
        routed_p = self._run_decode_pack(x, ids, coeff, self.cfg.k, mc=l1, reduce=False)
        ttnn.deallocate(ids)
        sh_mid = self._shared_glu(x, scale_tensor=coeff, scale_col=self.cfg.k)
        ttnn.deallocate(coeff)
        y_part = self.down(
            sh_mid,
            ops.fidelity_for(self.shared_glu_fmt),
            l1,
            residual=routed_p,
            dense_out=dense_out,
        )
        ttnn.deallocate(sh_mid)
        ttnn.deallocate(routed_p)
        return y_part if dense_out else ops.rows(y_part, 1)

    def _run_decode_pack(self, x, ids, coeff, k_run, *, mc=None, reduce=True, dense_out=False):
        import ttnn

        mf = self.moe_fast
        use_fast = self._can_use_fast_pack(k_run)
        if use_fast:
            kt = self.pack["H"] // TILE
            it = self.pack["I"] // TILE
            kw_gu = max(v for v in (8, 4, 2, 1) if kt % v == 0)
            kw_dn = max(v for v in (8, 4, 2, 1) if it % v == 0)
            workers = self.grid[0] * self.grid[1]
            max_cpb = workers // self.pack["banks"]
            if self.gu_cpb:
                cpb = min(int(self.gu_cpb), k_run, max_cpb)
            else:
                cpb = min(k_run, max_cpb) if workers >= 100 and k_run >= 4 else self.pack["cpb"]
            split_last = cpb == 2 and (k_run % 2 == 1)
            fid = self.moe_fast_fid
            h = mf.gate_up_fast(
                x,
                self.pack,
                ids,
                coeff,
                k_run,
                cpb=cpb,
                kw=kw_gu,
                ring=1,
                xrows=2,
                fidelity=fid,
                act="silu",
                split_last=split_last,
                compact=True,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            out = mf.down_fast(
                h,
                self.pack,
                ids,
                k_run,
                kw=kw_dn,
                ring=2,
                xrows=2,
                fidelity=fid,
                compact=True,
                memory_config=mc or ttnn.DRAM_MEMORY_CONFIG,
                dense_out=bool(dense_out),
            )
            ttnn.deallocate(h)
            if dense_out:
                return out
            out1 = ops.rows(out, 1)
            if reduce and getattr(self, "mesh_tp", False):
                return ops.all_reduce_fast(out1, mc=mc or ttnn.L1_MEMORY_CONFIG)
            return out1
        kw = {"fidelity": "hifi4", "memory_config": ttnn.DRAM_MEMORY_CONFIG}
        h = self.moe8.gate_up(x, self.pack, ids, coeff, k_run, act="silu", **kw)
        out = self.moe8.down(h, self.pack, ids, k_run, **kw)
        ttnn.deallocate(h)
        out1 = ops.rows(out, 1)
        if reduce and getattr(self, "mesh_tp", False):
            return ops.all_reduce_fast(out1, mc=mc or ttnn.DRAM_MEMORY_CONFIG)
        return out1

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
            routed = self._run_decode_pack(x, ids, coeff, k)
            ttnn.deallocate(ids)
            ttnn.deallocate(coeff)
            return routed, shared
        h = self.moe8.gate_up_rows(x, self.pack, ids, coeff, k, n, act="silu", **kw)
        routed = self.moe8.down_rows(h, self.pack, ids, k, n, **kw)
        ttnn.deallocate(h)
        ttnn.deallocate(ids)
        ttnn.deallocate(coeff)
        y = _rows(routed, 0, n)
        if getattr(self, "mesh_tp", False):
            y = ops.all_reduce_fast(y, mc=ttnn.DRAM_MEMORY_CONFIG)
        return y, shared

    def _chunk(self, x):
        import ttnn

        n = x.shape[-2]
        if (
            n == 1
            and self.fused_router is not None
            and (
                self.shared_folded
                or (self.shared_glu_fast is not None and isinstance(self.down, kernels.Weight))
            )
        ):
            k_eff = self.cfg.k + 1
            ids, coeff = self._route_decode(x)
            if self.shared_folded:
                out = self._run_decode_pack(x, ids, coeff, k_eff, mc=ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(ids)
                ttnn.deallocate(coeff)
                return out
            l1 = ttnn.L1_MEMORY_CONFIG
            if self.mesh_tp and getattr(self.down, "mesh_split", False):
                routed_p = self._run_decode_pack(x, ids, coeff, self.cfg.k, mc=l1, reduce=False)
                ttnn.deallocate(ids)
                sh_mid = self._shared_glu(x, scale_tensor=coeff, scale_col=self.cfg.k)
                ttnn.deallocate(coeff)
                frn = kernels.fast_rmsnorm_mod()
                use_dccl = (
                    frn is not None
                    and hasattr(frn, "reduce2_unpack")
                    and getattr(self.down, "_fast", None) is not None
                    and int(self.down._fast.get("mesh_chips", 0)) == 2
                    and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
                )
                y_part = self.down(
                    sh_mid,
                    ops.fidelity_for(self.shared_glu_fmt),
                    l1,
                    residual=routed_p,
                    dense_out=use_dccl,
                )
                ttnn.deallocate(sh_mid)
                ttnn.deallocate(routed_p)
                if use_dccl:
                    y_all = ops.all_gather(y_part, dim=3, memory_config=l1, **ops._ccl_kwargs(ttnn))
                    ttnn.deallocate(y_part)
                    out = frn.reduce2_unpack(y_all, kt=self.down.n // TILE, memory_config=l1)
                    ttnn.deallocate(y_all)
                    return out
                return ops.all_reduce_fast(y_part, mc=l1)
            routed = self._run_decode_pack(x, ids, coeff, self.cfg.k, mc=l1)
            ttnn.deallocate(ids)
            sh_mid = self._shared_glu(x, scale_tensor=coeff, scale_col=self.cfg.k)
            ttnn.deallocate(coeff)
            out = ops.linear(sh_mid, self.down, mc=l1, residual=routed)
            ttnn.deallocate(sh_mid)
            ttnn.deallocate(routed)
            return out
        if n % TILE:
            x = ttnn.fill_implicit_tile_padding(x, 0.0)
        logits = self.dr.matmul(x, self.router, None, fidelity="hifi4", out32=True)
        shared_buf = None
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
            if getattr(self, "mesh_tp", False):
                routed = ops.all_reduce_fast(routed, mc=ttnn.DRAM_MEMORY_CONFIG)
            shared_buf = buffers["shared"]
            gate = _rows(shared_buf, 0, n)
        ttnn.deallocate(logits)
        down_w_use = (
            self.down_fast
            if (n == 1 and getattr(self, "down_fast", None) is not None)
            else self.down
        )
        shared = ops.linear(self._shared_glu(x), down_w_use)
        scaled = ttnn.multiply(shared, gate)
        ttnn.deallocate(shared)
        if gate is not shared_buf:
            ttnn.deallocate(gate)
        out = ttnn.add(routed, scaled)
        ttnn.deallocate(routed)
        ttnn.deallocate(scaled)
        return out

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
