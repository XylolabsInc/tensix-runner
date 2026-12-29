# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen4 MoE (`qwen4_moe`) on one Blackhole chip.

Extends Qwen3.5 MoE's hybrid Gated DeltaNet + gated full attention + routed/shared SwiGLU MoE with:
- four-stream manifold Hyper-Connections (mHC, `hc_count=4`) around every mixer and MoE sub-block
  and a final `hyper_connection_mixer` collapse feeding `lm_head` directly,
- sigmoid output gating on Gated DeltaNet (`output_gate_type="sigmoid"`),
- Per-Layer N-Gram Embedding (PLE) on configured 1-indexed layers (layer 2 -> `layers.1.ple.*`)
  with deterministic 64-bit EOS-reset hashing and a 9-slot dilated depthwise conv ring.

Optional `tensix-kernels` v2 packages (`mhc`, `moe.router_fused`, `moe8.append_shared_expert`,
`gated_delta` sigmoid gate, and `ple`) are dispatched automatically when installed, with a clean
generic TT-NN fallback so the model runs both standalone and with the new kernels.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import math
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from functools import partial
from math import ceil
from pathlib import Path

import torch

from .. import kernels, ops, weights
from ..device import chips, info, planned_decode, prepare_decode
from ..export import EXPERT_DOWN, EXPERT_GATE_UP, ExportError
from . import qwen35, qwen35_moe
from .qwen3 import TILE, Qwen3, head_for
from .qwen3_vl import image_rope, splice, vision_storage
from .qwen3_vl_vision import VisionConfig, VisionTower, aligned

GDN, ATTN = qwen35.GDN, qwen35.ATTN
TILE_BYTES = qwen35_moe.TILE_BYTES
SHARED = qwen35_moe.SHARED
HC_SITES = ("attn_hyper_connection", "mlp_hyper_connection")
HC_MIXER = "hyper_connection_mixer"

PLE_PAGE_ROWS = 16
PLE_ROW_DIM = 128
PLE_BLOCK_SIZE = 32
PLE_ROW_CODE_WORDS = 8
PLE_ROW_SCALE_WORDS = 2
PLE_ROW_WORDS = PLE_ROW_CODE_WORDS + PLE_ROW_SCALE_WORDS
PLE_ROW_BYTES = PLE_ROW_WORDS * 4  # 40 B/row
PLE_PAGE_WORDS = PLE_PAGE_ROWS * PLE_ROW_WORDS  # 160 uint32 words
PLE_PAGE_BYTES = PLE_PAGE_ROWS * PLE_ROW_BYTES  # 640 B/page
PLE_PAGES = {2: (16, 640), 4: (8, 576)}  # bits of the n-gram table: rows and bytes of a page
PLE_CHECK_PAGES = 32768  # a table cache with this many empty pages in a row is refused
# Left free in each DRAM bank before the 4-bit table is chosen on its own: the estimate has no prompt buffers and no vision
PLE_RESERVE = 256 * 1024**2
PLE_SIDECAR_BIN = "qwen4_ple_int2_b32_sym.bin"
PLE_SIDECAR_JSON = "qwen4_ple_int2_b32_sym.json"


# --- configuration & format contract ------------------------------------------------------------


def _normalize_layer_types(tc):
    layers = tc["num_hidden_layers"]
    raw = tc.get("layer_types")
    if raw is None:
        interval = tc.get("full_attention_interval", 4)
        return [GDN if (i + 1) % interval else ATTN for i in range(layers)]
    if len(raw) != layers:
        raise ExportError("layer_types length differs from num_hidden_layers")
    out = []
    for kind in raw:
        if kind in (ATTN, "indexed_attention"):
            out.append(ATTN)
        elif kind == GDN:
            out.append(GDN)
        else:
            raise NotImplementedError(f"layer_types: unsupported mixer {kind!r}")
    return out


class Config:
    """Validated Qwen4 MoE text decoder configuration."""

    def __init__(self, tc):
        normalized_types = _normalize_layer_types(tc)
        moe_tc = dict(tc, layer_types=normalized_types)
        moe_tc.setdefault("attn_output_gate", True)
        self.moe = qwen35_moe.MoeConfig(moe_tc)

        self.dim = tc["hidden_size"]
        self.layers = tc["num_hidden_layers"]
        self.types = normalized_types
        self.heads = tc["num_attention_heads"]
        self.kv_heads = tc["num_key_value_heads"]
        self.head_dim = tc["head_dim"]
        rp = {**(tc.get("rope_scaling") or {}), **(tc.get("rope_parameters") or {})}
        self.theta = rp.get("rope_theta", tc.get("rope_theta", 1e7))
        partial = rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0))
        self.rotary = int(self.head_dim * partial)
        self.mrope_interleaved = bool(rp.get("mrope_interleaved", False))
        self.sections = rp.get("mrope_section")
        self.eps = tc["rms_norm_eps"]
        self.vocab = tc["vocab_size"]
        self.k_heads = tc["linear_num_key_heads"]
        self.v_heads = tc["linear_num_value_heads"]
        self.k_dim = tc["linear_key_head_dim"]
        self.v_dim = tc["linear_value_head_dim"]
        self.conv = tc["linear_conv_kernel_dim"]

        gate_type = tc.get("output_gate_type")
        if gate_type != "sigmoid":
            raise NotImplementedError(
                f"output_gate_type={gate_type!r}: Qwen4 MoE requires 'sigmoid'"
            )
        self.output_gate_type = gate_type

        hc_count = tc.get("hc_count", 4)
        if type(hc_count) is not int or hc_count != 4:
            raise NotImplementedError(f"hc_count={hc_count!r}: Qwen4 MoE requires 4")
        self.hc_count = hc_count

        hc_lowrank = tc.get("hc_lowrank", 256)
        if type(hc_lowrank) is not int or hc_lowrank < TILE or hc_lowrank % TILE:
            raise NotImplementedError(
                f"hc_lowrank={hc_lowrank!r}: expected a positive multiple of {TILE}"
            )
        self.hc_lowrank = hc_lowrank

        budget = tc.get("indexer_budget", 2048)
        if type(budget) is not int or budget < TILE:
            raise NotImplementedError(f"indexer_budget={budget!r}: expected integer >= {TILE}")
        self.indexer_budget = budget

        raw_ple = tc.get("ple_layer_ids")
        if raw_ple is None:
            raw_ple = []
        if not isinstance(raw_ple, list) or any(
            type(lid) is not int or not 1 <= lid <= self.layers for lid in raw_ple
        ):
            raise ExportError(
                f"ple_layer_ids={raw_ple!r}: expected 1-indexed ids in 1..{self.layers}"
            )
        self.ple_layer_ids = sorted(set(raw_ple))
        self.ple_layers = frozenset(lid - 1 for lid in self.ple_layer_ids)

        self.ngram_size = tc.get("ngram_size", 3)
        self.heads_per_ngram = tc.get("heads_per_ngram", 8)
        self.ple_conv_kernel_size = tc.get("ple_conv_kernel_size", 4)
        self.ple_embed_dim = tc.get("ple_embed_dim") or self.dim
        self.split_ngram_parts = tc.get("split_ngram_parts", 128)
        eos = tc.get("eos_token_id")
        if isinstance(eos, list):
            eos = eos[0] if eos else None
        self.eos_token_id = eos

        if self.ple_layers:
            if type(self.ngram_size) is not int or self.ngram_size != 3:
                raise NotImplementedError(f"ngram_size={self.ngram_size!r}: Qwen4 MoE requires 3")
            if type(self.ple_conv_kernel_size) is not int or self.ple_conv_kernel_size != 4:
                raise NotImplementedError(
                    f"ple_conv_kernel_size={self.ple_conv_kernel_size!r}: Qwen4 MoE requires 4"
                )
            if type(self.heads_per_ngram) is not int or self.heads_per_ngram < 1:
                raise NotImplementedError(
                    f"heads_per_ngram={self.heads_per_ngram!r}: expected >= 1"
                )
            self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
            if (
                type(self.ple_embed_dim) is not int
                or self.ple_embed_dim < TILE
                or self.ple_embed_dim % TILE
                or self.ple_embed_dim % self.ngram_heads
            ):
                raise NotImplementedError(
                    f"ple_embed_dim={self.ple_embed_dim!r}: must be a multiple of {TILE} and "
                    f"{self.ngram_heads}"
                )
            self.ple_head_dim = self.ple_embed_dim // self.ngram_heads
            if type(self.eos_token_id) is not int or self.eos_token_id < 0:
                raise ExportError("eos_token_id must be a non-negative integer when PLE is enabled")
            self.ple_dilation = self.ngram_size
            self.ple_conv_state_len = (self.ple_conv_kernel_size - 1) * self.ple_dilation
        else:
            self.ngram_heads = 0
            self.ple_head_dim = 0
            self.ple_dilation = 0
            self.ple_conv_state_len = 0


def layer_shapes(c: Config, i: int):
    """Return `(projs, other)` of expected on-disk shapes for decoder layer `i`."""
    m, h, hc = c.moe, c.dim, c.hc_count * c.dim
    projs = {
        EXPERT_GATE_UP: (m.experts, 2 * m.width, h),
        EXPERT_DOWN: (m.experts, h, m.width),
        "mlp.gate": (m.experts, h),
        "mlp.shared_expert_gate": (1, h),
        SHARED + "gate_proj": (m.shared, h),
        SHARED + "up_proj": (m.shared, h),
        SHARED + "down_proj": (h, m.shared),
    }
    other = {}
    for site in HC_SITES:
        projs[f"{site}.input_mix_weight_down"] = (c.hc_lowrank, hc)
        projs[f"{site}.input_mix_weight_up"] = (hc, c.hc_lowrank)
        projs[f"{site}.block_inject_weight"] = (c.hc_count, hc)
        other[f"{site}.hc_norm.weight"] = (hc,)

    if c.types[i] == ATTN:
        q, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
        for name, shape in zip("qkvo", [(2 * q, h), (kv, h), (kv, h), (h, q)], strict=True):
            projs[f"self_attn.{name}_proj"] = shape
        other["self_attn.q_norm.weight"] = (c.head_dim,)
        other["self_attn.k_norm.weight"] = (c.head_dim,)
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

    if i in c.ple_layers:
        projs["ple.key_proj"] = (hc, c.ple_embed_dim)
        projs["ple.value_proj"] = (h, c.ple_embed_dim)
        other.update(
            {
                "ple.norm_key.weight": (hc,),
                "ple.norm_query.weight": (hc,),
                "ple.norm_conv.weight": (hc,),
                "ple.conv1d.weight": (hc, 1, c.ple_conv_kernel_size),
                "ple.ple_embedding.layer_multipliers": (c.ngram_size,),
                "ple.ple_embedding.ngram_heads_vocab_sizes": (c.ngram_heads,),
                "ple.ple_embedding.ngram_heads_offsets": (c.ngram_heads,),
            }
        )
    return projs, other


def default_projection_format(proj: str) -> str:
    """Default Qwen4 Tensix precision rule for a projection when `quant4.json` is absent."""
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


def default_formats(ex, c: Config | None = None) -> dict[tuple[int, str], str]:
    """Derive {(layer, projection): format} from Qwen4 family rules when `quant4.json` is absent."""
    cfg = c or Config(ex.text_config)
    out = {}
    for i in range(cfg.layers):
        projs, _ = layer_shapes(cfg, i)
        for proj in projs:
            out[(i, proj)] = default_projection_format(proj)
    return out


def ple_sidecar_metadata(ex) -> dict | None:
    """Read optional INT2-b32 PLE sidecar metadata from `quant4.json` or JSON sidecar file."""
    meta = (ex.manifest or {}).get("ple_sidecar")
    if isinstance(meta, dict):
        return meta
    sidecar_json = ex.root / PLE_SIDECAR_JSON
    if sidecar_json.is_file():
        data = json.loads(sidecar_json.read_text())
        if isinstance(data, dict):
            return data
    return None


def _save_table(host: torch.Tensor, path: Path):
    """Keep the packed n-gram table for the next start. Where that is not possible, only the file is missing."""
    part = path.with_name(f"{path.name}.{uuid.uuid4().hex[:12]}.part")
    try:
        for old in path.parent.glob(
            f"{path.name}.*.part"
        ):  # left by a start that was ended while it wrote
            with contextlib.suppress(OSError):  # another start may have removed it
                if time.time() - old.stat().st_mtime > 3600:
                    old.unlink()
        if shutil.disk_usage(path.parent).free < host.numel() * 4 + (2 << 30):
            raise OSError("less than 2 GiB would stay free")
        with open(part, "wb") as f:
            host.numpy().tofile(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, path)
        print(f"n-gram table kept for the next start: {path}", flush=True)
    except OSError as error:
        print(f"n-gram table not kept for the next start: {error}", flush=True)
        with contextlib.suppress(OSError):
            part.unlink(missing_ok=True)


def ple_table_info(ex, layer: int, c: Config) -> dict:
    """Locate the PLE n-gram table (INT2-b32 sidecar, sharded safetensors, or single tensor)."""
    prefix = f"{ex.prefix}layers.{layer}.ple.ple_embedding.ngram_embedding."
    meta = ple_sidecar_metadata(ex)
    if meta is not None:
        bin_name = meta.get("file", PLE_SIDECAR_BIN)
        bin_path = Path(bin_name)
        if bin_path.is_absolute() or ".." in bin_path.parts:
            raise ExportError(f"invalid PLE sidecar path {bin_name!r}")
        full_bin = ex.root / bin_path
        if full_bin.is_file():
            total_rows = int(meta["total_rows"])
            page_bytes = int(meta.get("page_bytes", PLE_PAGE_BYTES))
            if page_bytes != PLE_PAGE_BYTES:
                raise ExportError(
                    f"{full_bin}: expected page_bytes={PLE_PAGE_BYTES}, got {page_bytes}"
                )
            expected_bytes = ceil(total_rows / PLE_PAGE_ROWS) * PLE_PAGE_BYTES
            actual_bytes = full_bin.stat().st_size
            if actual_bytes != expected_bytes:
                raise ExportError(
                    f"{full_bin}: expected {expected_bytes} bytes for {total_rows} rows, "
                    f"got {actual_bytes}"
                )
            return {
                "mode": "int2_sidecar",
                "bin_path": full_bin,
                "meta": meta,
                "total_rows": total_rows,
                "head_dim": int(meta.get("row_dim", c.ple_head_dim)),
            }

    single = prefix + "weight"
    if single in ex.weight_map:
        shape = tuple(ex.part(single).get_shape())
        if len(shape) != 2 or shape[1] != c.ple_head_dim:
            raise ExportError(f"{single}: expected (*, {c.ple_head_dim}), got {shape}")
        return {
            "mode": "single",
            "names": [single],
            "total_rows": shape[0],
            "head_dim": shape[1],
        }

    shards = []
    for k in ex.weight_map:
        if k.startswith(prefix + "shard_") and k.endswith(".weight"):
            idx_str = k[len(prefix + "shard_") : -len(".weight")]
            if idx_str.isdecimal():
                shards.append((int(idx_str), k))
    shards.sort()
    if shards:
        indices = [idx for idx, _ in shards]
        if indices != list(range(len(shards))):
            raise ExportError(f"{prefix}: non-contiguous PLE shards {indices[:5]}..{indices[-5:]}")
        total_rows = 0
        names = []
        for _, name in shards:
            shape = tuple(ex.part(name).get_shape())
            if len(shape) != 2 or shape[1] != c.ple_head_dim:
                raise ExportError(f"{name}: expected (*, {c.ple_head_dim}), got {shape}")
            total_rows += shape[0]
            names.append(name)
        return {
            "mode": "sharded",
            "names": names,
            "total_rows": total_rows,
            "head_dim": c.ple_head_dim,
        }
    raise ExportError(f"missing PLE n-gram embedding table under {prefix}")


def validate_weights(ex, c: Config, layers, head: bool = False, *, kernel_experts=False):
    """Validate safetensors headers, shapes, dtypes, and formats before any device allocation."""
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
                raise ExportError(f"{name}: no format in manifest")
            if proj in ("mlp.gate", "mlp.shared_expert_gate") and fmt != "bf16":
                raise NotImplementedError(f"{name}: requires bf16, got {fmt}")
            check(name, shape, bf16=True)
        for suffix, shape in other.items():
            check(prefix + suffix, shape)
        if kernel_experts:
            qwen35_moe.expert_format(ex, i)
        if i in c.ple_layers:
            ple_table_info(ex, i, c)

    if head:
        if ex.tied or ex.head_name == ex.embed_name:
            raise NotImplementedError("tie_word_embeddings: Qwen4 MoE requires an untied head")
        check(ex.head_name, (c.vocab, c.dim), bf16=True)
        check(ex.embed_name, (c.vocab, c.dim), bf16=True)
        hc = c.hc_count * c.dim
        check(f"{ex.prefix}{HC_MIXER}.hc_norm.weight", (hc,))
        check(f"{ex.prefix}{HC_MIXER}.input_mix_weight_down.weight", (c.hc_lowrank, hc), bf16=True)
        check(f"{ex.prefix}{HC_MIXER}.input_mix_weight_up.weight", (hc, c.hc_lowrank), bf16=True)
        _ = ex.head_format


# --- pure-host math, hashing, INT2-b32 PLE packing & reference oracles --------------------------


def ngram_row_ids(
    token_ids,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    *,
    eos_token_id: int,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    prev_context: torch.Tensor | list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic 64-bit n-gram hashing with EOS segment resets.

    Matches upstream `Qwen4MoeTextNGramEmbedding` bit-for-bit across multi-token prefill and
    step-by-step decode when `prev_context` is threaded between calls.

    Returns `(row_ids_i64 [S, ngram_heads], next_prev_i64 [ngram_size - 1])`.
    """
    if ngram_size != 3:
        raise NotImplementedError(f"ngram_size={ngram_size}: expected 3")
    toks = torch.as_tensor(token_ids, dtype=torch.int64).reshape(-1)
    ctx_len = ngram_size - 1
    if prev_context is None:
        prev = torch.full((ctx_len,), int(eos_token_id), dtype=torch.int64)
    else:
        prev = torch.as_tensor(prev_context, dtype=torch.int64).reshape(-1)
        if prev.numel() != ctx_len:
            raise ValueError(f"prev_context length {prev.numel()} != {ctx_len}")

    history = torch.cat([prev, toks], dim=0)
    next_prev = history[-ctx_len:].clone()

    total_len = history.numel()
    positions = torch.arange(total_len, dtype=torch.int64)
    eos_pos = torch.where(history == eos_token_id, positions, torch.full_like(positions, -1))
    prev_eos_incl = torch.cummax(eos_pos, dim=0).values
    prev_eos = torch.cat([torch.tensor([-1], dtype=torch.int64), prev_eos_incl[:-1]], dim=0)
    seg_start = prev_eos + 1
    pos_in_seg = positions - seg_start

    shifted = []
    for shift in range(ngram_size):
        if shift == 0:
            shifted.append(history)
            continue
        src = positions - shift
        gathered = history.gather(0, src.clamp_min(0))
        valid = (pos_in_seg >= shift) & (src >= 0)
        shifted.append(torch.where(valid, gathered, torch.full_like(gathered, eos_token_id)))

    mult = multipliers.to(torch.int64)
    vs = vocab_sizes.to(torch.int64)
    off = offsets.to(torch.int64)

    s0, s1, s2 = (t[-toks.numel() :] for t in shifted)
    mix2 = torch.bitwise_xor(s0 * mult[0], s1 * mult[1])
    mix3 = torch.bitwise_xor(mix2, s2 * mult[2])

    h = heads_per_ngram
    ids2 = torch.remainder(mix2.unsqueeze(-1), vs[:h].unsqueeze(0)) + off[:h].unsqueeze(0)
    ids3 = torch.remainder(mix3.unsqueeze(-1), vs[h : 2 * h].unsqueeze(0)) + off[
        h : 2 * h
    ].unsqueeze(0)
    return torch.cat([ids2, ids3], dim=-1), next_prev


def pack_ple_int2_b32_sym(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack `[rows, 128]` weights into INT2-b32 symmetric codes `[rows, 8]` int32 + `[rows, 4]` BF16.

    Each 128-element row splits into four 32-element blocks. Each block fits a BF16 scale via 3
    alternating least-squares iterations over symmetric codepoints `{-1.5, -0.5, +0.5, +1.5} * s`.
    """
    if w_bf16.ndim != 2 or w_bf16.shape[1] != PLE_ROW_DIM:
        raise ValueError(f"expected shape [rows, {PLE_ROW_DIM}], got {tuple(w_bf16.shape)}")
    rows = w_bf16.shape[0]
    x = w_bf16.float().reshape(rows, 4, PLE_BLOCK_SIZE)
    amax = x.abs().amax(dim=-1, keepdim=True)
    nonzero = amax > 0
    s = (amax / 1.85).clamp_min(1e-8)
    for _ in range(3):
        q = torch.floor(x / s + 2.0).clamp(0.0, 3.0)
        c = q - 1.5
        num = (x * c).sum(dim=-1, keepdim=True)
        den = (c * c).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        s = (num / den).clamp_min(1e-8)
    s = torch.where(nonzero, s, torch.zeros_like(s))
    scales_bf16 = s.squeeze(-1).to(torch.bfloat16)
    s_eff = scales_bf16.float().unsqueeze(-1).clamp_min(1e-8)
    q = torch.floor(x / s_eff + 2.0).clamp(0.0, 3.0).to(torch.int32)
    q = torch.where(nonzero, q, torch.zeros_like(q))

    # Pack 16 little-endian 2-bit codes per int32 word -> [rows, 8] int32.
    q_words = q.reshape(rows, PLE_ROW_CODE_WORDS, 16)
    shifts = (torch.arange(16, device=q.device, dtype=torch.int32) * 2).view(1, 1, 16)
    packed = torch.zeros((rows, PLE_ROW_CODE_WORDS), device=q.device, dtype=torch.int32)
    for j in range(16):
        packed = packed | ((q_words[:, :, j] & 3) << shifts[:, :, j])
    return packed.contiguous(), scales_bf16.contiguous()


def dequant_ple_int2_b32_sym(packed_i32: torch.Tensor, scales_bf16: torch.Tensor) -> torch.Tensor:
    """Dequantize `[rows, 8]` int32 codes and `[rows, 4]` BF16 scales back to `[rows, 128]` BF16."""
    if packed_i32.ndim != 2 or packed_i32.shape[1] != PLE_ROW_CODE_WORDS:
        raise ValueError(f"expected packed shape [rows, {PLE_ROW_CODE_WORDS}]")
    rows = packed_i32.shape[0]
    if tuple(scales_bf16.shape) != (rows, 4):
        raise ValueError(f"expected scales shape ({rows}, 4), got {tuple(scales_bf16.shape)}")
    shifts = (torch.arange(16, device=packed_i32.device, dtype=torch.int32) * 2).view(1, 1, 16)
    q = ((packed_i32.unsqueeze(-1) >> shifts) & 3).reshape(rows, 4, PLE_BLOCK_SIZE)
    vals = (q.float() - 1.5) * scales_bf16.float().unsqueeze(-1)
    return vals.reshape(rows, PLE_ROW_DIM).to(torch.bfloat16)


def pack_ple_int2_pages(packed_i32: torch.Tensor, scales_bf16: torch.Tensor) -> torch.Tensor:
    """Pack `[rows, 8]` int32 codes + `[rows, 4]` BF16 scales into `[pages, 160]` int32 (640 B)."""
    rows = packed_i32.shape[0]
    scale_u16 = scales_bf16.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    scale_words = torch.stack(
        [
            scale_u16[:, 0] | (scale_u16[:, 1] << 16),
            scale_u16[:, 2] | (scale_u16[:, 3] << 16),
        ],
        dim=1,
    )
    row_words = torch.cat([packed_i32.to(torch.int32), scale_words], dim=1)  # [rows, 10]
    pad = (-rows) % PLE_PAGE_ROWS
    if pad:
        row_words = torch.nn.functional.pad(row_words, (0, 0, 0, pad))
    return row_words.reshape(-1, PLE_PAGE_WORDS).contiguous()


def unpack_ple_int2_pages(
    pages_i32: torch.Tensor, total_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of `pack_ple_int2_pages`, slicing the first `total_rows` rows."""
    row_words = pages_i32.reshape(-1, PLE_ROW_WORDS)[:total_rows]
    packed_i32 = row_words[:, :PLE_ROW_CODE_WORDS].contiguous()
    sw = row_words[:, PLE_ROW_CODE_WORDS:]
    s0 = (sw[:, 0] & 0xFFFF).to(torch.int16)
    s1 = ((sw[:, 0] >> 16) & 0xFFFF).to(torch.int16)
    s2 = (sw[:, 1] & 0xFFFF).to(torch.int16)
    s3 = ((sw[:, 1] >> 16) & 0xFFFF).to(torch.int16)
    scales = torch.stack([s0, s1, s2, s3], dim=1).contiguous().view(torch.bfloat16)
    return packed_i32, scales


def ple_table_bytes(total_rows: int, bits: int | None) -> int:
    """Size on the chip of the n-gram table in 2 or 4 bits, or in BF16 (`bits` None)."""
    if bits is None:
        return total_rows * PLE_ROW_DIM * 2
    rows, size = PLE_PAGES[bits]
    return ceil(total_rows / rows) * size


def ple_bit_choices(ple_gather, sidecar: bool) -> tuple[int, ...]:
    """The bits to try for the n-gram table, first choice first. A 2-bit sidecar stays as it is; any other table is held
    in BFP4 where the kernels and the chip's memory allow it. `TENSIX_PLE_BITS` (2 or 4) leaves one choice."""
    if sidecar:
        return (2,)
    can = (4, 2) if hasattr(ple_gather, "pack_ple_bfp4_pages") else (2,)
    want = os.environ.get("TENSIX_PLE_BITS")
    if not want:
        return can
    if want not in ("2", "4"):
        raise ValueError(f"TENSIX_PLE_BITS must be 2 or 4, got {want!r}")
    if int(want) not in can:
        raise NotImplementedError("a 4-bit n-gram table needs a newer tensix-kernels")
    return (int(want),)


def pick_ple_bits(choices, budget) -> int | None:
    """The first of `choices` whose estimate fits. All but the last must also leave `PLE_RESERVE` free."""
    for bits in choices[:-1]:
        try:
            budget(ple_bits=bits, reserve=PLE_RESERVE)
            return bits
        except MemoryError:
            pass
    budget(ple_bits=choices[-1])
    return choices[-1]


def validate_ple_regions(
    total_rows: int, primary_rows: int, overflow_rows: int = 0, overflow_bytes: int = 0
) -> None:
    """Enforce the two-region PLE boundary invariants before device load."""
    if total_rows < 1 or primary_rows < 0 or overflow_rows < 0 or overflow_bytes < 0:
        raise ValueError("PLE region sizes must be non-negative (total_rows >= 1)")
    if primary_rows % PLE_PAGE_ROWS != 0:
        raise ValueError(
            f"primary_rows={primary_rows} must be a multiple of {PLE_PAGE_ROWS} (640 B page)"
        )
    if overflow_rows * PLE_ROW_BYTES > overflow_bytes:
        raise ValueError(
            f"overflow_rows * {PLE_ROW_BYTES} ({overflow_rows * PLE_ROW_BYTES}) "
            f"exceeds overflow_bytes ({overflow_bytes})"
        )
    if primary_rows + overflow_rows < total_rows:
        raise ValueError(
            f"primary_rows + overflow_rows ({primary_rows + overflow_rows}) < "
            f"total_rows ({total_rows})"
        )


def mhc_forward_ref(
    hyper: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None = None,
    *,
    hc_count: int = 4,
    eps: float = 1e-6,
):
    """FP32 reference for `Qwen4MoeTextGatedResidual` over `hyper [..., hc_count * H]`."""
    x = hyper.float()
    h = x.shape[-1] // hc_count
    g = x.unflatten(-1, (hc_count, h))
    normed = (g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + eps)).flatten(-2)
    normed = normed * (1.0 + hc_norm_w.float())
    act = torch.nn.functional.silu(torch.nn.functional.linear(normed, w_down.float()) / hc_count)
    mix_w = torch.sigmoid(torch.nn.functional.linear(act, w_up.float())).unflatten(
        -1, (hc_count, h)
    )
    mixed = (mix_w * normed.unflatten(-1, (hc_count, h))).mean(dim=-2)
    if w_inject is None:
        return mixed
    inject = 2.0 * torch.sigmoid(torch.nn.functional.linear(normed, w_inject.float()) / hc_count)
    return mixed, inject


def ple_forward_ref(
    hyper: torch.Tensor,
    emb: torch.Tensor,
    key_w: torch.Tensor,
    val_w: torch.Tensor,
    norm_k_w: torch.Tensor,
    norm_q_w: torch.Tensor,
    norm_c_w: torch.Tensor,
    conv_w: torch.Tensor,
    *,
    conv_state: torch.Tensor | None = None,
    hc_count: int = 4,
    eps: float = 1e-6,
    dilation: int = 3,
):
    """FP32 reference for `Qwen4MoeTextPLELayer` over `hyper [S, 4*H]` and `emb [S, ple_dim]`."""
    s, hc = hyper.shape
    h = hc // hc_count
    k_size = conv_w.shape[-1]
    state_len = (k_size - 1) * dilation

    def gnorm(t, w):
        g = t.float().unflatten(-1, (hc_count, h))
        n = (g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + eps)).flatten(-2)
        return n * (1.0 + w.float())

    k = gnorm(torch.nn.functional.linear(emb.float(), key_w.float()), norm_k_w).unflatten(
        -1, (hc_count, h)
    )
    v = torch.nn.functional.linear(emb.float(), val_w.float())
    q = gnorm(hyper.float(), norm_q_w).unflatten(-1, (hc_count, h))
    gate = (k * q).sum(dim=-1, keepdim=True) / math.sqrt(h)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated = (torch.sigmoid(gate) * v.unsqueeze(-2)).flatten(-2)
    gn = gnorm(gated, norm_c_w)

    prev = (
        torch.zeros(state_len, hc, dtype=torch.float32)
        if conv_state is None
        else conv_state.float()
    )
    win = torch.cat([prev, gn], dim=0)  # [state_len + S, hc]
    next_state = win[-state_len:].clone()
    w = conv_w.float().reshape(hc, k_size)
    conv_out = torch.zeros(s, hc, dtype=torch.float32)
    for j in range(k_size):
        shift = (k_size - 1 - j) * dilation
        start = state_len - shift
        conv_out = conv_out + win[start : start + s] * w[:, j].unsqueeze(0)
    delta = gated + torch.nn.functional.silu(conv_out)
    return hyper.float() + delta, next_state


# --- optional tensix-kernels v2 discovery -------------------------------------------------------


@dataclass(frozen=True)
class OptionalKernels:
    """Optional `tensix-kernels` packages probed at load time (None when absent)."""

    mhc: object = None
    mhc_mega: object = None
    router_fused: object = None
    moe_fast: object = None
    append_shared_expert: object = None
    attn_prep_kv: object = None
    gdn_scan: object = None
    gdn_decode: object = None
    ple_gather: object = None
    ple_fused: object = None
    fast_head: object = None


def _has_param(fn, name: str) -> bool:
    if fn is None:
        return False
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def probe_optional_kernels() -> OptionalKernels:
    """Detect optional `tensix-kernels` v2 packages without failing when absent."""
    if not kernels.enabled():
        return OptionalKernels()

    mhc_mod = None
    try:
        from mhc import mhc4 as _mhc4

        if all(
            hasattr(_mhc4, attr)
            for attr in (
                "pack_w_down_splitk",
                "pack_w_up_grouped",
                "mhc_pre",
                "mhc_inject_pre",
                "mhc_down_up",
            )
        ):
            mhc_mod = _mhc4
    except ImportError:
        pass

    mhc_mega_mod = None
    try:
        from mhc import mega as _mhc_mega

        if all(
            hasattr(_mhc_mega, attr)
            for attr in (
                "pack_w_down_mega",
                "pack_w_up_mega",
                "pack_gamma_mega",
                "pack_router_mega",
                "mhc_mega_op",
            )
        ):
            mhc_mega_mod = _mhc_mega
    except ImportError:
        pass

    router_fused_mod = None
    try:
        from moe import router_fused as _rf

        if hasattr(_rf, "pack_router_splitk") and hasattr(_rf, "moe_router_fused"):
            router_fused_mod = _rf
    except ImportError:
        pass

    moe_fast_mod = None
    try:
        from moe import moe_fast as _mf

        if hasattr(_mf, "gate_up_fast") and hasattr(_mf, "down_fast"):
            moe_fast_mod = _mf
    except ImportError:
        pass

    append_shared = None
    try:
        from moe import moe8 as _moe8

        append_shared = getattr(_moe8, "append_shared_expert", None)
    except ImportError:
        pass

    attn_prep_kv_mod = None
    try:
        from attention import prep_kv as _pkv

        if hasattr(_pkv, "attn_prep_kv"):
            attn_prep_kv_mod = _pkv
    except ImportError:
        pass

    gdn_scan_mod = gdn_decode_mod = None
    try:
        from gated_delta import gdn_decode as _gd_dec
        from gated_delta import gdn_scan as _gd_scan

        if _has_param(getattr(_gd_scan, "gated_delta_rule", None), "output_gate_type"):
            gdn_scan_mod = _gd_scan
        if _has_param(getattr(_gd_dec, "gated_delta_decode", None), "output_gate_type"):
            gdn_decode_mod = _gd_dec
    except ImportError:
        pass

    ple_gather_mod = ple_fused_mod = None
    try:
        from ple import gather as _pg

        if hasattr(_pg, "PleTable") and hasattr(_pg, "ple_gather_int2"):
            ple_gather_mod = _pg
    except ImportError:
        pass
    try:
        from ple import fused as _pf

        if hasattr(_pf, "ple_gate_fused") and hasattr(_pf, "ple_conv_ring_add_fused"):
            ple_fused_mod = _pf
    except ImportError:
        pass

    fast_head_mod = None
    try:
        from lm_head_topk import fast_head as _fh

        if hasattr(_fh, "pack_lmhead_subblock") and hasattr(_fh, "FastDeviceHead"):
            fast_head_mod = _fh
    except ImportError:
        pass

    return OptionalKernels(
        mhc=mhc_mod,
        mhc_mega=mhc_mega_mod,
        router_fused=router_fused_mod,
        moe_fast=moe_fast_mod,
        append_shared_expert=append_shared,
        attn_prep_kv=attn_prep_kv_mod,
        gdn_scan=gdn_scan_mod,
        gdn_decode=gdn_decode_mod,
        ple_gather=ple_gather_mod,
        ple_fused=ple_fused_mod,
        fast_head=fast_head_mod,
    )


# --- DRAM planning ------------------------------------------------------------------------------


def check_dram_budget(
    ex,
    c: Config,
    layers,
    head,
    max_seq,
    dev_info,
    view,
    *,
    ple_bits: int | None,
    n_chips: int = 1,
    reserve: int = 0,
):
    """Estimate DRAM bytes per bank and fail cleanly before uploading weights if tight; `reserve` bytes stay free."""
    banks = dev_info.dram_banks
    h, hc = c.dim, c.hc_count * c.dim
    total_per_bank = 0

    def add_interleaved(n_bytes):
        nonlocal total_per_bank
        total_per_bank += ceil(n_bytes / banks)

    def add_mat(out_dim, in_dim, fmt):
        nonlocal total_per_bank
        tiles = ceil(out_dim / TILE) * ceil(in_dim / TILE)
        add_interleaved(tiles * TILE_BYTES[fmt])

    for i in layers:
        projs, _ = layer_shapes(c, i)
        for proj, shape in projs.items():
            fmt = ex.formats[i, proj]
            if len(shape) == 3:
                e, out_d, in_d = shape
                add_mat(out_d, in_d, fmt)
                # Multiply by expert count
                total_per_bank += ceil(
                    (e - 1)
                    * ceil(ceil(out_d / TILE) * ceil(in_d / TILE) * TILE_BYTES[fmt] / banks)
                    / max(1, n_chips)
                )
            else:
                add_mat(shape[0], shape[1], fmt)
        if c.types[i] == ATTN:
            add_interleaved(2 * max_seq * c.kv_heads * c.head_dim * 2)
        else:
            add_interleaved(c.v_heads * c.k_dim * c.v_dim * 4)
        if i in c.ple_layers:
            info_ple = ple_table_info(ex, i, c)
            if ple_bits is None:
                add_interleaved(info_ple["total_rows"] * info_ple["head_dim"] * 2)
            else:
                add_interleaved(ple_table_bytes(info_ple["total_rows"], ple_bits))
            add_interleaved(c.ple_conv_state_len * hc * 2)

    if head:
        add_interleaved(c.vocab * h * 2)
        add_mat(c.vocab, h, ex.head_format)
        add_mat(c.hc_lowrank, hc, "bf16")
        add_mat(hc, c.hc_lowrank, "bf16")

    free = view.total_bytes_free_per_bank
    if total_per_bank + reserve > free:
        raise MemoryError(
            f"Qwen4 MoE needs ~{total_per_bank} bytes/bank for {len(layers)} layers "
            f"(head={head}, max_seq={max_seq}, n-gram table bits={ple_bits or 16}), "
            f"only {free} bytes/bank free in DRAM"
        )


# --- device helper ops --------------------------------------------------------------------------


def _as_tile_4h(device, vec_4h: torch.Tensor, offset: float = 1.0):
    """Pack a `[4*H]` norm vector as `[1, 1, 4, H]` BF16 TILE holding `offset + w`."""
    import ttnn

    hc = vec_4h.numel()
    w = (vec_4h.float() + offset).to(torch.bfloat16).reshape(1, 1, 4, hc // 4)
    return ttnn.as_tensor(
        w.contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _split_streams_prefill(x, hc_count: int, dim: int):
    """Split `[1, 1, T, hc_count * H]` TILE into `hc_count` `[1, 1, T, H]` TILE tensors."""
    import ttnn

    t = x.shape[-2]
    return tuple(
        ttnn.slice(x, [0, 0, 0, s * dim], [1, 1, t, (s + 1) * dim]) for s in range(hc_count)
    )


def _flat_decode_to_4h(x, hc_count: int, dim: int):
    """Convert `[1, 1, 1, 4*H]` TILE to `[1, 1, 4, H]` TILE."""
    import ttnn

    rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    rm = ttnn.reshape(rm, (1, 1, hc_count, dim))
    out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT)
    ttnn.deallocate(rm)
    return out


def _4h_to_flat_decode(x, hc_count: int, dim: int):
    """Convert `[1, 1, 4, H]` TILE to `[1, 1, 1, 4*H]` TILE."""
    import ttnn

    rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    rm = ttnn.reshape(rm, (1, 1, 1, hc_count * dim))
    out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT)
    ttnn.deallocate(rm)
    return out


def _outer_4x1_1xh(col_4x1, row_1xh):
    """Compute `[1, 1, 4, 1] @ [1, 1, 1, H] -> [1, 1, 4, H]` cleanly on device."""
    import ttnn

    c = ttnn.fill_implicit_tile_padding(col_4x1, 0.0)
    r = ttnn.fill_implicit_tile_padding(row_1xh, 0.0)
    return ttnn.matmul(
        c,
        r,
        compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=row_1xh.device()),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


# --- four-stream manifold Hyper-Connections (mHC) -----------------------------------------------


def _pick_mega_grid(dram_banks: int, wt: int, lr_t: int, *, use_combine: bool):
    """Pick largest (banks, cpb) <= dram_banks satisfying mhc_mega_op core and tiles/core limits."""
    nt = lr_t + (1 if use_combine else 0)
    if not 2 <= nt <= 16:
        return None
    min_g = max(2 if use_combine else 1, nt)
    best = None
    for b in range(min(dram_banks, wt), 0, -1):
        q_b, r_b = divmod(wt, b)
        b_lens = [q_b + (1 if i < r_b else 0) for i in range(b)]
        for cpb in (4, 3, 2, 1):
            g = b * cpb
            if g < min_g or g > TILE:
                continue
            njs = []
            for nb in b_lens:
                qc, rc = divmod(nb, cpb)
                njs.extend(qc + (1 if i < rc else 0) for i in range(cpb))
            min_nj, max_nj = min(njs), max(njs)
            if min_nj < 1 or max_nj > 6 or (max_nj > 4 and min_nj < 4):
                continue
            want_cpb = os.environ.get("TENSIX_MHC_MEGA_CPB", "").strip()
            if want_cpb and cpb != int(want_cpb):
                continue
            score = (max_nj <= 4, b, -cpb)
            if best is None or score > best[0]:
                best = (score, (b, cpb))
    return None if best is None else best[1]


class HyperConnection:
    """One 4-stream manifold Hyper-Connection site (attn, mlp, or final mixer)."""

    def __init__(
        self,
        model,
        prefix: str,
        fmt_fn,
        *,
        use_combine: bool = True,
        router_host: torch.Tensor | None = None,
        shared_gate_host: torch.Tensor | None = None,
    ):
        ex, dev, c = model.export, model.device, model.cfg
        self.model = model
        self.dim = c.dim
        self.hc_count = c.hc_count
        self.lowrank = c.hc_lowrank
        self.eps = c.eps
        self.use_combine = use_combine

        norm_w = ex.get(prefix + "hc_norm.weight")
        self.stream_norms = [
            model.offset_norm(norm_w[s * c.dim : (s + 1) * c.dim]) for s in range(c.hc_count)
        ]
        self.gamma_4h = _as_tile_4h(dev, norm_w, 1.0)

        w_down_raw = ex.get(prefix + "input_mix_weight_down.weight")
        w_up_raw = ex.get(prefix + "input_mix_weight_up.weight")
        self.down_fmt = fmt_fn("input_mix_weight_down")
        self.up_fmt = fmt_fn("input_mix_weight_up")
        self.w_down = model.matrix(dev, w_down_raw, self.down_fmt)
        self.w_up = model.matrix(dev, w_up_raw, self.up_fmt)

        w_inj_raw = None
        self.inj_fmt = "bf16"
        self.w_inject = None
        if use_combine:
            w_inj_raw = ex.get(prefix + "block_inject_weight.weight")
            self.inj_fmt = fmt_fn("block_inject_weight")
            # Width is hc_count (4 < TILE); keep interleaved DRAM so dense-reader bank width never pads.
            self.w_inject = ops.matrix(dev, w_inj_raw, self.inj_fmt, kernel=False)

        # Optional tensix-kernels single-dispatch mhc.mega (preferred) or mhc.mhc4 decode path.
        self.mega_k = None
        self.mega_supports_dense_branch = False
        self.mega_gamma = self.mega_w_down = self.mega_w_up = self.mega_router = None
        self.mega_banks = self.mega_cpb = None
        self.mhc_k = None
        self.w_down_sk = self.w_up_grp = None
        self.mhc_banks = self.mhc_cpb = None

        mega = model.opt_kernels.mhc_mega
        if mega is not None:
            self._init_mhc_mega(
                mega, dev, norm_w, w_down_raw, w_up_raw, w_inj_raw, router_host, shared_gate_host
            )
        mhc = model.opt_kernels.mhc
        if self.mega_k is None and mhc is not None:
            self._init_mhc_kernels(mhc, dev, w_down_raw, w_up_raw, w_inj_raw)

    def _init_mhc_mega(
        self, mega, dev, norm_w, w_down_raw, w_up_raw, w_inj_raw, router_host, shared_gate_host
    ):
        import ttnn

        wt = self.dim // TILE
        lr_t = self.lowrank // TILE
        chosen = _pick_mega_grid(
            self.model.device_info.dram_banks, wt, lr_t, use_combine=self.use_combine
        )
        if chosen is None:
            return
        b, cpb = chosen
        gamma_4d = (norm_w.float() + 1.0).to(torch.bfloat16).reshape(1, 1, self.hc_count, self.dim)
        w_down_t = w_down_raw.T.contiguous()
        w_up_t = w_up_raw.T.contiguous()
        w_inj_t = w_inj_raw.T.contiguous() if self.use_combine else None
        try:
            self.mega_gamma = mega.pack_gamma_mega(dev, gamma_4d, banks=b, compact=True)
            self.mega_w_down = mega.pack_w_down_mega(
                dev,
                w_down_t,
                w_inj_t,
                dtype=weights.dtype(self.down_fmt),
                banks=b,
                cores_per_bank=cpb,
            )
            self.mega_w_up = mega.pack_w_up_mega(
                dev, w_up_t, dtype=weights.dtype(self.up_fmt), banks=b
            )
        except (ValueError, RuntimeError):
            self.mega_gamma = self.mega_w_down = self.mega_w_up = None
            return

        if router_host is not None and shared_gate_host is not None:
            m = self.model.cfg.moe
            g = b * cpb
            if (
                m.experts % TILE == 0
                and 1 <= m.k <= 15
                and m.experts // TILE + 1 <= g
                and (m.experts // TILE) * 8 * m.k + 4 <= 2048
            ):
                try:
                    self.mega_router = mega.pack_router_mega(
                        dev,
                        router_host,
                        shared_gate_host,
                        dtype=ttnn.bfloat16,
                        banks=b,
                        cores_per_bank=cpb,
                    )
                except (ValueError, RuntimeError):
                    self.mega_router = None

        self.mega_k = mega
        self.mega_supports_dense_branch = (
            "branch_ranks" in inspect.signature(mega.mhc_mega_op).parameters
        )
        self.mega_banks, self.mega_cpb = b, cpb

    def decode_mega(
        self,
        hyper,
        *,
        branch_out=None,
        inject_col=None,
        ids_out=None,
        w_out=None,
        next_is_mega=False,
        branch_ranks=0,
    ):
        """Run single-dispatch mhc_mega_op ([inject+]pre + down_up [+ router])."""
        import ttnn

        m = self.model.cfg.moe
        use_router = self.mega_router is not None and ids_out is not None and w_out is not None
        l1_hyper = bool(next_is_mega and os.environ.get("TENSIX_MHC_L1_HYPER", "1") != "0")
        live_out_env = os.environ.get("TENSIX_MHC_LIVE_OUT")
        live_out = (
            (live_out_env == "1")
            if live_out_env is not None
            else bool(self.use_combine and next_is_mega)
        )
        extra = {"branch_ranks": branch_ranks} if branch_ranks else {}
        return self.mega_k.mhc_mega_op(
            hyper,
            self.mega_gamma,
            self.mega_w_down,
            self.mega_w_up,
            branch_out=branch_out,
            inject_col=inject_col,
            use_combine=self.use_combine,
            eps=self.eps,
            lowrank=self.lowrank,
            out_mem=ttnn.L1_MEMORY_CONFIG,
            hyper_mem=ttnn.L1_MEMORY_CONFIG if l1_hyper else ttnn.DRAM_MEMORY_CONFIG,
            inject_mem=ttnn.L1_MEMORY_CONFIG,
            router_sk=self.mega_router if use_router else None,
            ids_out=ids_out if use_router else None,
            w_out=w_out if use_router else None,
            router_e=m.experts,
            router_k=m.k,
            router_slot_id=m.experts,
            banks=self.mega_banks,
            cores_per_bank=self.mega_cpb,
            pack128=True,
            dual_noc_comm=True,
            fast_topk=2,
            live_face=True,
            local_const=True,
            live_out=live_out,
            **extra,
        )

    def _init_mhc_kernels(self, mhc, dev, w_down_raw, w_up_raw, w_inj_raw):
        wt = self.dim // TILE
        nt = self.lowrank // TILE + (1 if self.use_combine else 0)
        banks = self.model.device_info.dram_banks
        # Pick the largest (banks, cpb) <= device banks dividing wt with banks * cpb >= nt.
        chosen = None
        for b in range(min(banks, wt), 0, -1):
            if wt % b:
                continue
            per_b = wt // b
            for cpb in (2, 1):
                if per_b % cpb == 0 and b * cpb >= nt:
                    chosen = (b, cpb)
                    break
            if chosen is not None:
                break
        if chosen is None:
            return
        b, cpb = chosen
        w_down_t = w_down_raw.T.contiguous()
        if self.use_combine:
            pad_cols = TILE - self.hc_count
            inj_t = w_inj_raw.T.contiguous()
            zeros = inj_t.new_zeros((w_down_t.shape[0], pad_cols))
            w_down_full_t = torch.cat([w_down_t, inj_t, zeros], dim=1).contiguous()
        else:
            w_down_full_t = w_down_t
        w_up_t = w_up_raw.T.contiguous()
        try:
            self.w_down_sk = mhc.pack_w_down_splitk(
                dev, w_down_full_t, weights.dtype(self.down_fmt), banks=b, cores_per_bank=cpb
            )
            self.w_up_grp = mhc.pack_w_up_grouped(dev, w_up_t, weights.dtype(self.up_fmt), banks=b)
        except (ValueError, RuntimeError):
            self.w_down_sk = self.w_up_grp = None
            return
        self.mhc_k = mhc
        self.mhc_banks, self.mhc_cpb = b, cpb

    def prefill(self, streams):
        """Prefill mHC over 4 `[1, 1, T, H]` streams. Returns `(mixed, inj_cols)` or `mixed`."""
        import ttnn

        t = streams[0].shape[-2]
        normed = [ops.rms_norm(streams[s], self.stream_norms[s], self.eps) for s in range(4)]
        normed_flat = ttnn.concat(normed, dim=3)

        d_lr = ops.linear(normed_flat, self.w_down, ops.fidelity_for(self.down_fmt))
        act_lr = ttnn.silu(ttnn.multiply(d_lr, 1.0 / self.hc_count))
        ttnn.deallocate(d_lr)

        up_logits = ops.linear(act_lr, self.w_up, ops.fidelity_for(self.up_fmt))
        ttnn.deallocate(act_lr)
        up = ttnn.sigmoid(up_logits)
        ttnn.deallocate(up_logits)

        mixed = None
        for s in range(self.hc_count):
            u_s = ttnn.slice(up, [0, 0, 0, s * self.dim], [1, 1, t, (s + 1) * self.dim])
            term = ttnn.multiply(u_s, normed[s])
            ttnn.deallocate(u_s)
            ttnn.deallocate(normed[s])
            if mixed is None:
                mixed = term
            else:
                nxt = ttnn.add(mixed, term)
                ttnn.deallocate(mixed)
                ttnn.deallocate(term)
                mixed = nxt
        ttnn.deallocate(up)
        mixed_out = ttnn.multiply(mixed, 1.0 / self.hc_count)
        ttnn.deallocate(mixed)

        if not self.use_combine:
            ttnn.deallocate(normed_flat)
            return mixed_out

        d_inj = ops.linear(normed_flat, self.w_inject, ops.fidelity_for(self.inj_fmt))
        ttnn.deallocate(normed_flat)
        inj = ttnn.multiply(ttnn.sigmoid(ttnn.multiply(d_inj, 1.0 / self.hc_count)), 2.0)
        ttnn.deallocate(d_inj)
        inj_rm = ttnn.to_layout(inj, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(inj)
        inj_cols = []
        for s in range(self.hc_count):
            col_rm = ttnn.slice(inj_rm, [0, 0, 0, s], [1, 1, t, s + 1])
            inj_cols.append(ttnn.to_layout(col_rm, ttnn.TILE_LAYOUT))
            ttnn.deallocate(col_rm)
        ttnn.deallocate(inj_rm)
        return mixed_out, tuple(inj_cols)

    @staticmethod
    def inject_prefill(streams, branch_out, inj_cols):
        """Update the 4 `[1, 1, T, H]` streams with `h_s + branch_out * inj_s`."""
        import ttnn

        t = streams[0].shape[-2]
        branch = ops.rows(branch_out, t)
        out = []
        for s in range(len(streams)):
            scaled = ttnn.multiply(branch, inj_cols[s])
            ttnn.deallocate(inj_cols[s])
            updated = ttnn.add(streams[s], scaled)
            ttnn.deallocate(scaled)
            ttnn.deallocate(streams[s])
            out.append(updated)
        ttnn.deallocate(branch_out)
        return tuple(out)

    def decode_pre(self, hyper):
        """RMSNorm `[1, 1, 4, H]` per stream with `1 + hc_norm.weight`."""
        import ttnn

        if self.mhc_k is not None:
            return self.mhc_k.mhc_pre(hyper, self.gamma_4h, eps=self.eps)
        unit = ops.rms_norm(hyper, None, self.eps)
        normed = ttnn.multiply(unit, self.gamma_4h)
        ttnn.deallocate(unit)
        return normed

    def decode_mix(self, normed):
        """Map `[1, 1, 4, H]` normed streams to `(mixed [1,1,1,H], inject_col [1,1,4,1])`."""
        import ttnn

        if self.mhc_k is not None:
            mixed, inject_col = self.mhc_k.mhc_down_up(
                normed,
                self.w_down_sk,
                self.w_up_grp,
                lowrank=self.lowrank,
                hc_count=self.hc_count,
                use_combine=self.use_combine,
                banks=self.mhc_banks,
                cores_per_bank=self.mhc_cpb,
                out_mem=ttnn.DRAM_MEMORY_CONFIG,
                inject_mem=ttnn.DRAM_MEMORY_CONFIG,
            )
            return (mixed, inject_col) if self.use_combine else mixed

        normed_flat = _4h_to_flat_decode(normed, self.hc_count, self.dim)
        d_lr = ops.linear(normed_flat, self.w_down, ops.fidelity_for(self.down_fmt))
        act_lr = ttnn.silu(ttnn.multiply(d_lr, 1.0 / self.hc_count))
        ttnn.deallocate(d_lr)

        up_logits = ops.linear(act_lr, self.w_up, ops.fidelity_for(self.up_fmt))
        ttnn.deallocate(act_lr)
        up_flat = ttnn.sigmoid(up_logits)
        ttnn.deallocate(up_logits)
        up_4h = _flat_decode_to_4h(up_flat, self.hc_count, self.dim)
        ttnn.deallocate(up_flat)

        prod = ttnn.fill_implicit_tile_padding(ttnn.multiply(up_4h, normed), 0.0)
        ttnn.deallocate(up_4h)
        summed = ttnn.sum(
            prod,
            dim=2,
            keepdim=True,
            compute_kernel_config=ops.compute_config("hifi4"),
            fast_and_approximate_mode=False,
        )
        ttnn.deallocate(prod)
        mixed = ops.rows(ttnn.multiply(summed, 1.0 / self.hc_count), 1)
        ttnn.deallocate(summed)

        if not self.use_combine:
            ttnn.deallocate(normed_flat)
            return mixed

        d_inj = ops.linear(normed_flat, self.w_inject, ops.fidelity_for(self.inj_fmt))
        ttnn.deallocate(normed_flat)
        inj_row = ttnn.multiply(ttnn.sigmoid(ttnn.multiply(d_inj, 1.0 / self.hc_count)), 2.0)
        ttnn.deallocate(d_inj)
        inj_rm = ttnn.to_layout(inj_row, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(inj_row)
        inj_col_rm = ttnn.reshape(
            ttnn.slice(inj_rm, [0, 0, 0, 0], [1, 1, 1, self.hc_count]),
            (1, 1, self.hc_count, 1),
        )
        ttnn.deallocate(inj_rm)
        inject_col = ttnn.to_layout(inj_col_rm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(inj_col_rm)
        return mixed, inject_col

    def inject_decode(self, hyper, branch_out, inject_col, next_hc: HyperConnection | None = None):
        """Apply `hyper + inject_col @ branch_out`, fusing `next_hc.decode_pre` when available."""
        import ttnn

        if next_hc is not None and next_hc.mhc_k is not None:
            h_out, normed_next = next_hc.mhc_k.mhc_inject_pre(
                hyper,
                ops.rows(branch_out, 1),
                inject_col,
                next_hc.gamma_4h,
                eps=next_hc.eps,
                hyper_mem=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(hyper)
            ttnn.deallocate(branch_out)
            ttnn.deallocate(inject_col)
            return h_out, normed_next

        delta = _outer_4x1_1xh(inject_col, ops.rows(branch_out, 1))
        ttnn.deallocate(branch_out)
        ttnn.deallocate(inject_col)
        h_out = ttnn.add(hyper, delta)
        ttnn.deallocate(delta)
        ttnn.deallocate(hyper)
        if next_hc is not None:
            return h_out, next_hc.decode_pre(h_out)
        return h_out


# --- sigmoid Gated DeltaNet ---------------------------------------------------------------------


class SigmoidGatedDeltaNet(qwen35.GatedDeltaNet):
    """Qwen4's Gated DeltaNet: identical to Qwen3.5 except `sigmoid(z)` output gate.

    Dispatches to `tensix-kernels/gated_delta` with `output_gate_type="sigmoid"` when installed
    with matching keyword arguments, falling back to stock TT-NN Gated Delta Rule ops otherwise.
    """

    _gdn_output_gate_type = "sigmoid"

    def _can_prepare_decode(self, gd):
        # An older launcher falls back to the per-row history for sigmoid gating.
        return hasattr(gd, "prepare_folded_decode") and _has_param(
            gd.gated_delta_decode, "output_gate_type"
        )

    def __init__(self, model, i: int):
        super().__init__(model, i)
        import ttnn

        if not hasattr(self, "norm_tile"):
            ex = model.export
            p = f"{ex.prefix}layers.{i}.linear_attn."
            nw = ex.get(p + "norm.weight").bfloat16().reshape(1, 1, 1, model.cfg.v_dim)
            self.norm_tile = ttnn.as_tensor(
                nw,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=model.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        if self.gdn_decode_k is not None and not _has_param(
            getattr(self.gdn_decode_k, "gated_delta_decode", None), "output_gate_type"
        ):
            self.gdn_decode_k = None

    def _out(self, o, z):
        import ttnn

        c = self.model.cfg
        y = ops.rms_norm(o, self.norm, c.eps)
        y = ttnn.multiply(z, y, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
        rows = y.shape[1]
        y = ttnn.reshape(y, (1, 1, rows, self.vd))
        out = ops.linear(y, self.wout, ops.fidelity_for(self.out_fmt))
        ttnn.deallocate(y)
        return out

    def _kernel_decode_sigmoid(self, x, gdec, beta, z):
        """Try `gated_delta.gdn_decode.gated_delta_decode(..., output_gate_type='sigmoid')`."""
        gd = self.model.opt_kernels.gdn_decode
        if gd is None:
            return None
        fn = gd.gated_delta_decode
        params = inspect.signature(fn).parameters
        required = {
            "num_heads",
            "num_v_heads",
            "head_k_dim",
            "head_v_dim",
            "gate",
            "norm_weight",
            "norm_eps",
            "output_gate_type",
        }
        if not required.issubset(params):
            return None
        c = self.model.cfg
        if c.k_dim != c.v_dim:
            return None
        kwargs = {
            "num_heads": self.lk,
            "num_v_heads": self.lv,
            "head_k_dim": c.k_dim,
            "head_v_dim": c.v_dim,
            "cols": (0, self.kd // TILE, (2 * self.kd) // TILE),
            "gate": z,
            "norm_weight": self.norm_tile,
            "norm_eps": c.eps,
            "output_gate_type": "sigmoid",
        }
        if "cold_os" in params:
            kwargs["cold_os"] = True
        return fn(x, gdec, beta, self.state, **kwargs)

    def decode(self, h, cos, sin, pos, mcs, *, dense_branch=False):
        if mcs["users"] == 1 and self.gdn_decode_k is not None:
            return self._decode_fused_kernel(h, dense_branch=dense_branch)
        return super().decode(h, cos, sin, pos, mcs, dense_branch=dense_branch)


# --- fused QKV + single-dispatch attention prep & BFP8 paged KV update --------------------------


class Qwen4GatedAttention(qwen35.GatedAttention):
    """Gated full attention with optional fused [q | gate | k | v] linear + attn_prep_kv."""

    def __init__(self, model, i: int):
        import ttnn

        ex, dev, c = model.export, model.device, model.cfg
        apkv = model.opt_kernels.attn_prep_kv
        fmts = [ex.formats[(i, f"self_attn.{n}_proj")] for n in "qkv"]
        self.prep_kv = None
        self.wqkv_fused = None
        self.q_norm_tile = self.k_norm_tile = None

        # Keep exact BF16 KV cache via qwen35.GatedAttention (which already uses fused
        # attention_prep + gated_join); attn_prep_kv stores BFP8 KV.
        can_fuse = (
            False  # noqa: SIM223
            and apkv is not None
            and len(set(fmts)) == 1
            and 1 <= c.heads <= TILE
            and 1 <= c.kv_heads <= TILE
            and c.head_dim % (2 * TILE) == 0
        )
        if not can_fuse:
            super().__init__(model, i)
            return

        self.model = model
        p = f"{ex.prefix}layers.{i}.self_attn."
        self.qkv_fmt = fmts[0]
        self.o_fmt = ex.formats[(i, "self_attn.o_proj")]
        d, perm = c.head_dim, model.perm
        qg = ex.get(p + "q_proj.weight").reshape(c.heads, 2, d, -1)
        q = qwen35.permute_heads(qg[:, 0].reshape(c.heads * d, -1), d, perm)
        gate = qg[:, 1].reshape(c.heads * d, -1).contiguous()
        k = qwen35.permute_heads(ex.get(p + "k_proj.weight"), d, perm)
        v = ex.get(p + "v_proj.weight")

        # Single fused projection [q | gate | k | v] serves both prefill and single-dispatch decode.
        self.wqkv_fused = model.matrix(dev, torch.cat([q, gate, k, v], 0), self.qkv_fmt)
        self.wo = model.matrix(dev, ex.get(p + "o_proj.weight"), self.o_fmt)
        qn_raw = ex.get(p + "q_norm.weight")[perm]
        kn_raw = ex.get(p + "k_norm.weight")[perm]
        self.q_norm = model.offset_norm(qn_raw)
        self.k_norm = model.offset_norm(kn_raw)
        self.q_norm_tile = ttnn.as_tensor(
            (qn_raw.float() + 1.0).to(torch.bfloat16).reshape(1, 1, 1, d).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.k_norm_tile = ttnn.as_tensor(
            (kn_raw.float() + 1.0).to(torch.bfloat16).reshape(1, 1, 1, d).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.kv = qwen35.PagedKV(dev, c.kv_heads, d, model.max_seq)
        # Switch paged KV cache buffers to bfloat8_b so attn_prep_kv patches rows directly in place.
        k_shape = list(self.kv.k.shape)
        ttnn.deallocate(self.kv.k)
        ttnn.deallocate(self.kv.v)
        self.kv.k = ttnn.zeros(
            k_shape,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.kv.v = ttnn.zeros(
            k_shape,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.prep_kv = apkv

    def prefill(self, h, cos, sin, n):
        if self.prep_kv is None:
            return super().prefill(h, cos, sin, n)
        import ttnn

        c = self.model.cfg
        t = h.shape[-2]
        qd = c.heads * c.head_dim
        kvd = c.kv_heads * c.head_dim
        raw = ops.linear(h, self.wqkv_fused, ops.fidelity_for(self.qkv_fmt))
        q_part = ttnn.slice(raw, [0, 0, 0, 0], [1, 1, t, qd])
        gate = ttnn.slice(raw, [0, 0, 0, qd], [1, 1, t, 2 * qd])
        kv_part = ttnn.slice(raw, [0, 0, 0, 2 * qd], [1, 1, t, 2 * qd + 2 * kvd])
        ttnn.deallocate(raw)
        qkv = ttnn.concat([q_part, kv_part], dim=3)
        ttnn.deallocate(q_part)
        ttnn.deallocate(kv_part)

        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=c.heads,
            num_kv_heads=c.kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(qkv)
        q = ttnn.experimental.rotary_embedding_hf(
            self._head_norm(q, self.q_norm, False), cos, sin, is_decode_mode=False
        )
        k = ttnn.experimental.rotary_embedding_hf(
            self._head_norm(k, self.k_norm, False), cos, sin, is_decode_mode=False
        )
        k8 = ttnn.typecast(k, ttnn.bfloat8_b)
        v8 = ttnn.typecast(v, ttnn.bfloat8_b)
        self.kv.fill(k8, v8)
        ttnn.deallocate(k8)
        ttnn.deallocate(v8)
        a = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=1.0 / math.sqrt(c.head_dim),
            compute_kernel_config=ops.compute_config("hifi4"),
            program_config=ops.sdpa_config(self.model.device),
        )
        for tmp in (q, k, v):
            ttnn.deallocate(tmp)
        o = ttnn.experimental.nlp_concat_heads(a, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(a)
        y = ttnn.multiply(gate, o, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
        ttnn.deallocate(gate)
        ttnn.deallocate(o)
        out = ops.linear(y, self.wo, ops.fidelity_for(self.o_fmt))
        ttnn.deallocate(y)
        return out

    def decode(self, h, cos, sin, pos, mcs, *, dense_branch=False):
        if self.prep_kv is None or mcs["users"] != 1:
            return super().decode(h, cos, sin, pos, mcs, dense_branch=dense_branch)
        import ttnn

        c = self.model.cfg
        raw = ops.linear(h, self.wqkv_fused, ops.fidelity_for(self.qkv_fmt), ttnn.L1_MEMORY_CONFIG)
        q_dram, gate_l1 = self.prep_kv.attn_prep_kv(
            raw,
            self.q_norm_tile,
            self.k_norm_tile,
            cos,
            sin,
            self.kv.k,
            self.kv.v,
            pos,
            self.kv.table(1),
            kv_src=None,
            eps=c.eps,
            heads=c.heads,
            kv_heads=c.kv_heads,
            head_dim=c.head_dim,
            rotary_dim=c.head_dim,
            q_then_gate=True,
            batch4=True,
        )
        ttnn.deallocate(raw)
        a = self.kv.attend(q_dram, pos, 1.0 / math.sqrt(c.head_dim), ops.compute_config("hifi4"), 1)
        ttnn.deallocate(q_dram)
        if (
            getattr(self, "attn_prep_k", None) is not None
            and os.environ.get("TENSIX_QWEN4_GATED_JOIN", "1") != "0"
        ):
            y = self.attn_prep_k.gated_join(
                a,
                gate_l1,
                heads=c.heads,
                head_dim=c.head_dim,
                gate_mode="vector",
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            ttnn.deallocate(a)
            ttnn.deallocate(gate_l1)
            out_mc = (
                ttnn.L1_MEMORY_CONFIG
                if isinstance(self.wo, kernels.Weight)
                else ttnn.DRAM_MEMORY_CONFIG
            )
            out = ops.linear(y, self.wo, ops.fidelity_for(self.o_fmt), out_mc)
            ttnn.deallocate(y)
            return out
        a = ttnn.to_memory_config(a, mcs["sdpa_out"])
        o = ttnn.experimental.nlp_concat_heads_decode(a, num_heads=c.heads)
        ttnn.deallocate(a)
        o = ops.rows(ttnn.to_memory_config(o, ttnn.DRAM_MEMORY_CONFIG), 1)
        gate = ttnn.to_memory_config(gate_l1, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(gate_l1)
        y = ttnn.multiply(gate, o, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
        ttnn.deallocate(gate)
        ttnn.deallocate(o)
        out = ops.linear(y, self.wo, ops.fidelity_for(self.o_fmt))
        ttnn.deallocate(y)
        return out


# --- sparse MoE (v2 kernels, base kernels, and standalone TT-NN fallback) -----------------------


def _sparse_program(device, width: int):
    import ttnn

    grid = device.compute_with_storage_grid_size()
    nt = width // TILE
    # Pick a rectangular core grid (gx, gy) whose core count equals num_cores_with_work
    # (ceil(nt / per_core)) so 1D mcast_in0 satisfies num_cores_with_work == gx * gy.
    best = (1, 1, nt)
    for gx in range(min(nt, grid.x), 0, -1):
        for gy in range(min(grid.y, nt // gx), 0, -1):
            cores = gx * gy
            per_core = ceil(nt / cores)
            if ceil(nt / per_core) == cores and cores > best[0] * best[1]:
                best = (gx, gy, per_core)
                break
    gx, gy, per_core = best
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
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


class Qwen4SparseMLP:
    """Routed + gated shared SwiGLU MoE with v2 kernel, base kernel, and stock TT-NN paths."""

    def __init__(self, model, i: int):
        import ttnn

        ex, dev, c = model.export, model.device, model.cfg
        self.model = model
        self.cfg = m = c.moe
        self.dim = c.dim
        self.device = dev
        self.layer = i
        self.fused_router = None
        self.router_sk = None
        self.router_banks = self.router_cpb = None
        self.shared_folded = False
        self.base_mlp = None
        self.moe_fast = model.opt_kernels.moe_fast
        self.can_use_pre_routed = False

        if kernels.enabled():
            self._init_kernel_path(model, i)
            return

        # Standalone generic TT-NN fallback (exact stored formats, zero host compute).
        self.router = ops.matrix(dev, ex.get(ex.name(i, "mlp.gate")), "bf16", kernel=False)
        self.shared_gate = ops.matrix(
            dev, ex.get(ex.name(i, "mlp.shared_expert_gate")), "bf16", kernel=False
        )
        shared_fmts = [ex.formats[i, SHARED + p + "_proj"] for p in ("gate", "up", "down")]
        self.shared_mlp = ops.SwiGLU(
            dev,
            ex.get(ex.name(i, SHARED + "gate_proj")),
            ex.get(ex.name(i, SHARED + "up_proj")),
            ex.get(ex.name(i, SHARED + "down_proj")),
            shared_fmts,
        )
        gu_raw = ex.get(ex.name(i, EXPERT_GATE_UP))  # [E, 2*I, H]
        down_raw = ex.get(ex.name(i, EXPERT_DOWN))  # [E, H, I]
        gu_fmt = ex.formats[i, EXPERT_GATE_UP]
        down_fmt = ex.formats[i, EXPERT_DOWN]
        self.experts_gu = ttnn.as_tensor(
            gu_raw.transpose(1, 2).contiguous().reshape(1, m.experts, c.dim, 2 * m.width),
            dtype=weights.dtype(gu_fmt),
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.experts_down = ttnn.as_tensor(
            down_raw.transpose(1, 2).contiguous().reshape(1, m.experts, m.width, c.dim),
            dtype=weights.dtype(down_fmt),
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.sparsity = ttnn.zeros(
            [1, 1, 1, m.experts],
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.programs = (
            _sparse_program(dev, 2 * m.width),
            _sparse_program(dev, c.dim),
        )

    def _init_kernel_path(self, model, i: int):
        ex, dev, c = model.export, model.device, model.cfg
        m = c.moe
        self.base_mlp = qwen35_moe.SparseMLP(model, i)

        rf = model.opt_kernels.router_fused
        append_shared = model.opt_kernels.append_shared_expert
        shared_fmts = [ex.formats[i, SHARED + p + "_proj"] for p in ("gate", "up", "down")]
        can_fold_shared = (
            rf is not None
            and append_shared is not None
            and qwen35_moe.expert_format(ex, i) == "bfp4"
            and all(f == "bfp4" for f in shared_fmts)
            and m.shared == m.width
            and m.k + 1 <= 15
        )
        if rf is not None and m.experts <= 512 and 1 <= m.k <= 15:
            kt = c.dim // TILE
            nt = ceil((m.experts + (1 if can_fold_shared else 0)) / TILE)
            banks = model.device_info.dram_banks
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
                b, cpb = chosen
                router_w = ex.get(ex.name(i, "mlp.gate"))
                shared_g = ex.get(ex.name(i, "mlp.shared_expert_gate"))
                try:
                    self.router_sk = rf.pack_router_splitk(
                        dev, router_w, shared_g, banks=b, cores_per_bank=cpb
                    )
                except (ValueError, RuntimeError):
                    self.router_sk = None
                else:
                    self.fused_router = rf
                    self.router_banks, self.router_cpb = b, cpb
                    if can_fold_shared and getattr(self.base_mlp, "shared_folded", False):
                        self.folded_pack = self.base_mlp.pack
                        self.shared_folded = True
                    elif can_fold_shared:
                        moe8 = model.moe_kernels[1]
                        gu, down = qwen35_moe.expert_matrices(ex, i)
                        tiles = c.dim // TILE
                        pb = min(tiles, moe8.resolve_banks(dev))
                        host_pack = moe8.pack_host(
                            gu, down, pb, cores_per_bank=min(3, tiles // pb), kblock=False
                        )
                        s_gate = ex.get(ex.name(i, SHARED + "gate_proj")).T
                        s_up = ex.get(ex.name(i, SHARED + "up_proj")).T
                        s_gu = torch.cat([s_up, s_gate], dim=1).contiguous()
                        s_down = ex.get(ex.name(i, SHARED + "down_proj")).T.contiguous()
                        host_pack = append_shared(host_pack, s_gu, s_down)
                        self.folded_pack = moe8.pack_upload(dev, host_pack)
                        self.shared_folded = True
        self.can_use_pre_routed = True

    def _run_pack_decode(
        self, x, pack, ids, w, k_run: int, *, reduce: bool = True, dense_branch: bool = False
    ):
        import ttnn

        moe8 = self.model.moe_kernels[1]
        mf = self.moe_fast
        use_fast = False
        if mf is not None and not pack.get("gu_bias", False) and not pack.get("kblock", False):
            g_cnt, ncmax = moe8.gu_groups(pack["I"] // TILE, pack["banks"])
            if g_cnt == 1 and ncmax <= 8 and not pack.get("dn8", False) and 1 <= k_run <= 16:
                use_fast = True

        if use_fast:
            kt = pack["H"] // TILE
            it = pack["I"] // TILE
            kw_dn = max(v for v in (4, 2, 1) if it % v == 0)
            workers = math.prod(self.base_mlp.grid)
            max_cpb = workers // pack["banks"]
            cpb_env = self.base_mlp.gu_cpb
            if cpb_env:
                cpb = min(int(cpb_env), k_run, max_cpb)
            else:
                cpb = min(k_run, max_cpb) if (workers >= 100 and k_run >= 4) else pack["cpb"]
            kw_gu = 4 if (cpb >= 8 and kt % 4 == 0) else max(v for v in (8, 4, 2, 1) if kt % v == 0)
            split_last = cpb == 2 and (k_run % 2 == 1)
            fid = "hifi3" if int(pack.get("tb", 576)) == 576 else "hifi4"
            h = mf.gate_up_fast(
                x,
                pack,
                ids,
                w,
                k_run,
                cpb=cpb,
                kw=kw_gu,
                ring=1,
                share=0.50,
                xrows=2,
                fidelity=fid,
                act="silu",
                split_last=split_last,
                compact=True,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            frn = kernels.fast_rmsnorm_mod()
            tp_m = getattr(self.model, "tp_chips", 1)
            is_tp = reduce and getattr(self.base_mlp, "mesh_tp", False)
            if dense_branch and ((not is_tp and tp_m == 1) or (is_tp and tp_m in (2, 4))):
                out = mf.down_fast(
                    h,
                    pack,
                    ids,
                    k_run,
                    kw=kw_dn,
                    ring=2,
                    share=0.50,
                    xrows=2,
                    fidelity=fid,
                    compact=True,
                    dense_out=True,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
                ttnn.deallocate(h)
                if is_tp:
                    y_all = ops.all_gather(
                        out, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG, **ops._ccl_kwargs(ttnn)
                    )
                    ttnn.deallocate(out)
                    return y_all, tp_m
                return out, 1
            use_dccl = (
                is_tp
                and frn is not None
                and hasattr(frn, "reduce2_unpack")
                and tp_m == 2
                and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
            )
            out = mf.down_fast(
                h,
                pack,
                ids,
                k_run,
                kw=kw_dn,
                ring=2,
                share=0.50,
                xrows=2,
                fidelity=fid,
                compact=True,
                dense_out=use_dccl,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            ttnn.deallocate(h)
            if use_dccl:
                y_all = ops.all_gather(
                    out, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG, **ops._ccl_kwargs(ttnn)
                )
                ttnn.deallocate(out)
                y_sum = frn.reduce2_unpack(
                    y_all, kt=pack["H"] // TILE, memory_config=ttnn.L1_MEMORY_CONFIG
                )
                ttnn.deallocate(y_all)
                return (y_sum, 0) if dense_branch else y_sum
            out1 = ops.rows(out, 1)
            if is_tp:
                y_sum = ops.all_reduce_fast(out1, mc=ttnn.L1_MEMORY_CONFIG)
                return (y_sum, 0) if dense_branch else y_sum
            return (out1, 0) if dense_branch else out1

        kw = {"fidelity": "hifi4", "memory_config": ttnn.DRAM_MEMORY_CONFIG}
        h = moe8.gate_up(x, pack, ids, w, k_run, act="silu", **kw)
        out = moe8.down(h, pack, ids, k_run, **kw)
        ttnn.deallocate(h)
        out1 = ops.rows(out, 1)
        if reduce and getattr(self.base_mlp, "mesh_tp", False):
            res = ops.all_reduce_fast(out1, mc=ttnn.DRAM_MEMORY_CONFIG)
        else:
            res = out1
        return (res, 0) if dense_branch else res

    def decode_routed(self, x, ids, w, *, dense_branch: bool = False):
        """Run decode MoE given pre-routed `(ids, w)` tensors (k routed slots + shared gate slot)."""
        import ttnn

        m = self.cfg
        if self.shared_folded:
            return self._run_pack_decode(
                x, self.folded_pack, ids, w, m.k + 1, dense_branch=dense_branch
            )
        down_dec = getattr(self.base_mlp, "down_fast", None) or (
            self.base_mlp.down if isinstance(self.base_mlp.down, kernels.Weight) else None
        )
        from ..device import chips as _q4_chips

        _n_ch = _q4_chips(self.device)
        _default_fss = "0" if _n_ch >= 4 else "1"
        if (
            self.base_mlp.shared_glu_fast is not None
            and isinstance(down_dec, kernels.Weight)
            and os.environ.get("TENSIX_FUSED_SHARED_SCALE", _default_fss) != "0"
        ):
            l1 = ttnn.L1_MEMORY_CONFIG
            if (
                getattr(self.base_mlp, "mesh_tp", False)
                and getattr(down_dec, "mesh_split", False)
                and getattr(down_dec, "mesh_axis", "col") == "row"
            ):
                routed_p = self._run_pack_decode(x, self.base_mlp.pack, ids, w, m.k, reduce=False)
                sh_h = self.base_mlp._shared_glu(x, scale_tensor=w, scale_col=m.k)
                tp_m = getattr(self.model, "tp_chips", 1)
                if dense_branch and tp_m in (2, 4):
                    y_part = self.base_mlp.down(
                        sh_h,
                        ops.fidelity_for(self.base_mlp.shared_glu_fmt),
                        l1,
                        residual=routed_p,
                        dense_out=True,
                    )
                    ttnn.deallocate(sh_h)
                    ttnn.deallocate(routed_p)
                    y_all = ops.all_gather(y_part, dim=3, memory_config=l1, **ops._ccl_kwargs(ttnn))
                    ttnn.deallocate(y_part)
                    return y_all, tp_m
                frn = kernels.fast_rmsnorm_mod()
                use_dccl = (
                    frn is not None
                    and hasattr(frn, "reduce2_unpack")
                    and tp_m == 2
                    and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
                )
                y_part = down_dec(
                    sh_h,
                    ops.fidelity_for(self.base_mlp.shared_glu_fmt),
                    l1,
                    residual=routed_p,
                    dense_out=use_dccl,
                )
                ttnn.deallocate(sh_h)
                ttnn.deallocate(routed_p)
                if use_dccl:
                    y_all = ops.all_gather(y_part, dim=3, memory_config=l1, **ops._ccl_kwargs(ttnn))
                    ttnn.deallocate(y_part)
                    out = frn.reduce2_unpack(y_all, kt=down_dec.n // TILE, memory_config=l1)
                    ttnn.deallocate(y_all)
                    return (out, 0) if dense_branch else out
                out = ops.all_reduce_fast(y_part, mc=l1)
                return (out, 0) if dense_branch else out
            routed = self._run_pack_decode(x, self.base_mlp.pack, ids, w, m.k)
            sh_h = self.base_mlp._shared_glu(x, scale_tensor=w, scale_col=m.k)
            if dense_branch:
                out = self.base_mlp.down(
                    sh_h,
                    ops.fidelity_for(self.base_mlp.shared_glu_fmt),
                    l1,
                    residual=routed,
                    dense_out=True,
                )
                ttnn.deallocate(sh_h)
                ttnn.deallocate(routed)
                return out, 1
            out = ops.linear(
                sh_h,
                down_dec,
                ops.fidelity_for(self.base_mlp.shared_glu_fmt),
                l1,
                residual=routed,
            )
            ttnn.deallocate(sh_h)
            ttnn.deallocate(routed)
            return out
        w_rm = ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT)
        gate_rm = ttnn.slice(w_rm, [0, 0, 0, m.k], [1, 1, 1, m.k + 1])
        gate = ttnn.to_layout(gate_rm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(gate_rm)
        ttnn.deallocate(w_rm)
        l1 = ttnn.L1_MEMORY_CONFIG
        routed = self._run_pack_decode(x, self.base_mlp.pack, ids, w, m.k)
        sh_h = self.base_mlp._shared_glu(x)
        shared = ops.linear(
            sh_h, self.base_mlp.down, ops.fidelity_for(self.base_mlp.shared_glu_fmt), l1
        )
        ttnn.deallocate(sh_h)
        scaled = ttnn.multiply(shared, gate, memory_config=l1)
        ttnn.deallocate(shared)
        ttnn.deallocate(gate)
        out = ttnn.add(routed, scaled, memory_config=l1)
        ttnn.deallocate(routed)
        ttnn.deallocate(scaled)
        return (out, 0) if dense_branch else out

    def _decode_fused_router(self, x):
        import ttnn

        m = self.cfg
        k_eff = m.k + 1
        ids = ttnn.allocate_tensor_on_device(
            ttnn.Shape((1, 1, 1, k_eff)),
            ttnn.uint16,
            ttnn.TILE_LAYOUT,
            self.device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        w = ttnn.allocate_tensor_on_device(
            ttnn.Shape((1, 1, 1, k_eff)),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        self.fused_router.moe_router_fused(
            x,
            self.router_sk,
            ids,
            w,
            e=m.experts,
            k=m.k,
            slot_id=m.experts,
            banks=self.router_banks,
            cores_per_bank=self.router_cpb,
        )
        out = self.decode_routed(x, ids, w)
        ttnn.deallocate(ids)
        ttnn.deallocate(w)
        return out

    def _stock_row(self, x_row, ids_row, prob_row):
        import ttnn

        m = self.cfg
        ids_rm = ttnn.to_layout(ids_row, ttnn.ROW_MAJOR_LAYOUT)

        def project(a, b, compact):
            out = ttnn.sparse_matmul(
                a,
                b,
                sparsity=self.sparsity,
                indices=ids_rm,
                is_input_a_sparse=compact,
                is_input_b_sparse=True,
                program_config=self.programs[int(compact)],
                compute_kernel_config=ops.compute_config(matmul=True, device=self.device),
            )
            return ttnn.reshape(out, (1, m.k, 1, b.shape[-1]))

        gu = project(x_row, self.experts_gu, False)
        g = ttnn.slice(gu, [0, 0, 0, 0], [1, m.k, 1, m.width])
        u = ttnn.slice(gu, [0, 0, 0, m.width], [1, m.k, 1, 2 * m.width])
        ttnn.deallocate(gu)
        act = ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
        ttnn.deallocate(g)
        ttnn.deallocate(u)
        d = project(act, self.experts_down, True)
        ttnn.deallocate(act)
        ttnn.deallocate(ids_rm)
        prob_rm = ttnn.to_layout(prob_row, ttnn.ROW_MAJOR_LAYOUT)
        w = ttnn.to_layout(
            ttnn.reshape(ttnn.typecast(prob_rm, ttnn.float32), (1, m.k, 1, 1)),
            ttnn.TILE_LAYOUT,
        )
        ttnn.deallocate(prob_rm)
        weighted = ttnn.multiply(ttnn.typecast(d, ttnn.float32), w)
        ttnn.deallocate(d)
        ttnn.deallocate(w)
        summed = ttnn.sum(
            weighted,
            dim=1,
            keepdim=True,
            compute_kernel_config=ops.compute_config("hifi4"),
            fast_and_approximate_mode=False,
        )
        ttnn.deallocate(weighted)
        out = ttnn.typecast(summed, ttnn.bfloat16)
        ttnn.deallocate(summed)
        return ops.rows(out, 1)

    def _stock_call(self, x, n: int):
        import ttnn

        m = self.cfg
        x_real = ttnn.slice(x, [0, 0, 0, 0], [1, 1, n, self.dim]) if n < x.shape[-2] else x
        logits = ttnn.linear(
            x_real,
            self.router,
            dtype=ttnn.float32,
            compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=self.device),
        )
        probs = ttnn.softmax(
            logits, dim=-1, numeric_stable=True, compute_kernel_config=ops.compute_config("hifi4")
        )
        ttnn.deallocate(logits)
        top_p, top_ids = ttnn.topk(probs, k=m.k, dim=-1, largest=True, sorted=True, stable=True)
        ttnn.deallocate(probs)
        top_p = ttnn.fill_implicit_tile_padding(top_p, 0.0)
        denom = ttnn.sum(
            top_p,
            dim=-1,
            keepdim=True,
            compute_kernel_config=ops.compute_config("hifi4"),
            fast_and_approximate_mode=False,
        )
        norm_p = ttnn.typecast(ttnn.div(top_p, denom), ttnn.bfloat16)
        ttnn.deallocate(top_p)
        ttnn.deallocate(denom)
        ids_u16 = ttnn.typecast(top_ids, ttnn.uint16)
        ttnn.deallocate(top_ids)

        routed_rows = [
            self._stock_row(
                ttnn.slice(x_real, [0, 0, r, 0], [1, 1, r + 1, self.dim]),
                ttnn.slice(ids_u16, [0, 0, r, 0], [1, 1, r + 1, m.k]),
                ttnn.slice(norm_p, [0, 0, r, 0], [1, 1, r + 1, m.k]),
            )
            for r in range(n)
        ]
        ttnn.deallocate(ids_u16)
        ttnn.deallocate(norm_p)
        routed = routed_rows[0] if n == 1 else ttnn.concat(routed_rows, dim=2)

        shared = self.shared_mlp(x_real)
        sg_raw = ops.linear(x_real, self.shared_gate, "hifi4")
        sg = ttnn.sigmoid(ops.rows(sg_raw, n))
        ttnn.deallocate(sg_raw)
        sg_scaled = ttnn.multiply(ops.rows(shared, n), sg)
        ttnn.deallocate(shared)
        ttnn.deallocate(sg)
        out = ttnn.add(routed, sg_scaled)
        ttnn.deallocate(routed)
        ttnn.deallocate(sg_scaled)
        if n < x.shape[-2]:
            rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(out)
            rm = ttnn.pad(rm, [(0, 0), (0, 0), (0, x.shape[-2] - n), (0, 0)], 0.0)
            out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT)
            ttnn.deallocate(rm)
        return ops.rows(out, x.shape[-2])

    def __call__(self, x, n: int):
        if self.base_mlp is None:
            return self._stock_call(x, n)
        if n == 1 and self.fused_router is not None:
            return self._decode_fused_router(ops.rows(x, 1))
        return self.base_mlp(x, n)


# --- Per-Layer N-Gram Embedding (PLE) -----------------------------------------------------------


class PleLayer:
    """Layer-1 Per-Layer N-Gram Embedding with optional v2 `ple` kernels and stock TT-NN path."""

    def __init__(self, model, i: int):
        import ttnn

        ex, dev, c = model.export, model.device, model.cfg
        self.model = model
        self.device = dev
        self.dim = c.dim
        self.hc_count = c.hc_count
        self.eps = c.eps
        self.eos_token_id = c.eos_token_id
        self.ngram_size = c.ngram_size
        self.heads_per_ngram = c.heads_per_ngram
        self.ngram_heads = c.ngram_heads
        self.ple_embed_dim = c.ple_embed_dim
        self.ple_head_dim = c.ple_head_dim
        self.dilation = c.ple_dilation
        self.kernel_size = c.ple_conv_kernel_size
        self.state_len = c.ple_conv_state_len

        p = f"{ex.prefix}layers.{i}.ple."
        self.key_fmt = ex.formats[i, "ple.key_proj"]
        self.val_fmt = ex.formats[i, "ple.value_proj"]
        self.key_proj = model.matrix(dev, ex.get(p + "key_proj.weight"), self.key_fmt)
        self.value_proj = model.matrix(dev, ex.get(p + "value_proj.weight"), self.val_fmt)

        nk_w = ex.get(p + "norm_key.weight")
        nq_w = ex.get(p + "norm_query.weight")
        nc_w = ex.get(p + "norm_conv.weight")
        self.norm_k_streams = [
            model.offset_norm(nk_w[s * c.dim : (s + 1) * c.dim]) for s in range(c.hc_count)
        ]
        self.norm_q_streams = [
            model.offset_norm(nq_w[s * c.dim : (s + 1) * c.dim]) for s in range(c.hc_count)
        ]
        self.norm_c_streams = [
            model.offset_norm(nc_w[s * c.dim : (s + 1) * c.dim]) for s in range(c.hc_count)
        ]
        self.gamma_key = _as_tile_4h(dev, nk_w, 1.0)
        self.gamma_query = _as_tile_4h(dev, nq_w, 1.0)
        self.gamma_conv = _as_tile_4h(dev, nc_w, 1.0)

        conv_w = ex.get(p + "conv1d.weight").float().reshape(c.hc_count, c.dim, self.kernel_size)
        self.conv_taps_4h = [
            ttnn.as_tensor(
                conv_w[:, :, j].to(torch.bfloat16).reshape(1, 1, c.hc_count, c.dim).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for j in range(self.kernel_size)
        ]
        self.conv_taps_stream = [
            [
                ttnn.as_tensor(
                    conv_w[s, :, j].to(torch.bfloat16).reshape(1, 1, 1, c.dim).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                for j in range(self.kernel_size)
            ]
            for s in range(c.hc_count)
        ]

        ep = p + "ple_embedding."
        self.multipliers = ex.get(ep + "layer_multipliers").to(torch.int64).cpu()
        self.vocab_sizes = ex.get(ep + "ngram_heads_vocab_sizes").to(torch.int64).cpu()
        self.offsets = ex.get(ep + "ngram_heads_offsets").to(torch.int64).cpu()

        self.conv_ring = [
            ttnn.zeros(
                [1, 1, c.hc_count, c.dim],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for _ in range(self.state_len)
        ]
        self.prev_context = torch.full((self.ngram_size - 1,), self.eos_token_id, dtype=torch.int64)

        self.ple_gather_k = model.opt_kernels.ple_gather
        self.ple_fused_k = model.opt_kernels.ple_fused
        self.ple_table_k = None
        self.ple_table_bf16 = None
        self._load_table(ex, dev, i, c)

    def _load_table(self, ex, dev, layer: int, c: Config):
        import ttnn

        tinfo = ple_table_info(ex, layer, c)
        mode = tinfo["mode"]
        if mode == "int2_sidecar":
            if self.ple_gather_k is None:
                raise NotImplementedError(
                    f"INT2-b32 PLE sidecar {tinfo['bin_path'].name} requires tensix-kernels ple"
                )
            raw = torch.from_file(
                str(tinfo["bin_path"]),
                shared=False,
                size=tinfo["bin_path"].stat().st_size // 4,
                dtype=torch.int32,
            ).reshape(-1, PLE_PAGE_WORDS)
            pages = ttnn.as_tensor(
                raw.clone(),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ple_meta = (self.multipliers, self.vocab_sizes, self.offsets)
            self.ple_table_k = self.ple_gather_k.PleTable(
                dev, pages, tinfo["total_rows"], meta=ple_meta, eos_token_id=self.eos_token_id
            )
            return

        if self.ple_gather_k is not None and self.ple_head_dim == PLE_ROW_DIM:
            ple_meta = (self.multipliers, self.vocab_sizes, self.offsets)
            bits = self.model.ple_bits
            page_bytes = PLE_PAGES[bits][1]
            size = ple_table_bytes(tinfo["total_rows"], bits)
            sample = self._sample_table(ex, tinfo, bits)
            named = os.environ.get("TENSIX_PLE_CACHE")
            if named:
                path = Path(named)
            else:
                key = hashlib.sha256(b"".join(rows.numpy().tobytes() for _, rows in sample))
                path = ex.root / f"ngram-table-{bits}bit-{key.hexdigest()[:16]}.bin"
            host = self._kept_table(path, size, page_bytes, sample)
            if host is None and named and path.exists():
                raise ValueError(
                    f"TENSIX_PLE_CACHE={path}: not the table of this export, delete it"
                )
            if host is None:
                host = self._pack_table(ex, tinfo, bits, torch.zeros(size // 4, dtype=torch.int32))
                _save_table(host, path)
            pages = ttnn.as_tensor(
                host,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            more = {"bits": bits} if bits != 2 else {}
            self.ple_table_k = self.ple_gather_k.PleTable(
                dev,
                pages,
                tinfo["total_rows"],
                meta=ple_meta,
                eos_token_id=self.eos_token_id,
                **more,
            )
            return

        # Generic TT-NN fallback: BF16 ROW_MAJOR DRAM table gathered via ttnn.embedding.
        parts = [ex.get(name).to(torch.bfloat16) for name in tinfo["names"]]
        full = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        self.ple_table_bf16 = ttnn.as_tensor(
            full.contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _pack_rows(self, part: torch.Tensor, bits: int) -> torch.Tensor:
        if bits == 4:
            return self.ple_gather_k.pack_ple_bfp4_pages(part)
        return pack_ple_int2_pages(*pack_ple_int2_b32_sym(part))

    def _sample_table(self, ex, tinfo, bits: int) -> list[tuple[int, torch.Tensor]]:
        """64 packed rows at 16 places of every shard, with the row they start at in the table."""
        row_words = PLE_PAGES[bits][1] // 4 // PLE_PAGES[bits][0]
        sample, at = [], 0
        for name in tinfo["names"]:
            shard = ex.part(name)
            rows = shard.get_shape()[0]
            for start in sorted({(rows - 64) * k // 15 if rows > 64 else 0 for k in range(16)}):
                part = shard[start : start + 64]
                packed = self._pack_rows(part, bits).reshape(-1, row_words)[: len(part)]
                sample.append((at + start, packed.clone()))
            at += rows
        return sample

    def _kept_table(self, path: Path, size: int, page_bytes: int, sample) -> torch.Tensor | None:
        """The table that an earlier start left in `path`, or None if it is not this one or has empty parts."""
        try:
            if not path.is_file() or path.stat().st_size != size:
                return None
            flat = torch.from_file(str(path), shared=False, size=size // 4, dtype=torch.int32)
        except (OSError, RuntimeError):
            return None
        host = flat.reshape(-1, page_bytes // 4).clone()
        rows = host.reshape(-1, sample[0][1].shape[1])
        if not all(torch.equal(rows[at : at + len(part)], part) for at, part in sample):
            return None
        for start in range(0, len(host), PLE_CHECK_PAGES):
            if not host[start : start + PLE_CHECK_PAGES].any():
                return None
        return host

    def _pack_table(self, ex, tinfo, bits: int, out: torch.Tensor) -> torch.Tensor:
        """Pack the table's shards into `out`, one flat int32 buffer, and return it as pages."""
        page_bytes = PLE_PAGES[bits][1]
        row_words = page_bytes // 4 // PLE_PAGES[bits][0]
        rows = out.reshape(-1, row_words)
        at = 0
        for name in tinfo["names"]:
            shard = ex.get(name)
            for start in range(0, shard.shape[0], 262144):
                part = shard[start : start + 262144]
                if not part.any():  # full size without content, as a broken download can leave it
                    file = getattr(ex, "weight_map", {}).get(name, "")
                    raise ExportError(
                        f"{file} {name}: only zeros from row {start}, download it again"
                    )
                pages = self._pack_rows(part, bits)
                n = part.shape[0]
                rows[at : at + n] = pages.reshape(-1, row_words)[:n]
                at += n
            del shard
        return out.reshape(-1, page_bytes // 4)

    def _gather(self, row_ids: torch.Tensor, padded_rows: int):
        """Gather `[1, 1, padded_rows, ple_embed_dim]` BF16 TILE embeddings on device."""
        import ttnn

        real_s = row_ids.shape[0]
        if padded_rows > real_s:
            pad = torch.zeros((padded_rows - real_s, self.ngram_heads), dtype=torch.int64)
            ids_pad = torch.cat([row_ids, pad], dim=0)
        else:
            ids_pad = row_ids

        if self.ple_table_k is not None:
            ids_t = ttnn.from_torch(
                ids_pad.to(torch.int32).reshape(1, 1, padded_rows, self.ngram_heads),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
            )
            emb = self.ple_gather_k.ple_gather_int2(
                self.ple_table_k, ids_t, seq_len=padded_rows, hash_mode=False, to_tile=True
            )
            ttnn.deallocate(ids_t)
            return emb

        # Stock TT-NN gather: pad id count to multiple of TILE, gather on device, slice, reshape.
        flat_n = padded_rows * self.ngram_heads
        flat_pad = ceil(flat_n / TILE) * TILE
        flat_ids = torch.zeros((1, flat_pad), dtype=torch.int32)
        flat_ids[0, :flat_n] = ids_pad.to(torch.int32).reshape(-1)
        ids_t = ttnn.from_torch(
            flat_ids,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
        )
        gathered = ttnn.embedding(
            ids_t,
            self.ple_table_bf16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(ids_t)
        trimmed = (
            ttnn.slice(gathered, [0, 0, 0], [1, flat_n, self.ple_head_dim])
            if flat_pad != flat_n
            else gathered
        )
        reshaped = ttnn.reshape(trimmed, (1, 1, padded_rows, self.ple_embed_dim))
        emb = ttnn.to_layout(reshaped, ttnn.TILE_LAYOUT)
        if trimmed is not gathered:
            ttnn.deallocate(trimmed)
        ttnn.deallocate(gathered)
        return emb

    def _conv_prefill_stream(self, gn_rm, s: int, t: int):
        """Causal dilated depthwise 4-tap conv (dilation=3) over one `[1, 1, T, H]` RM stream."""
        import ttnn

        pad = ttnn.zeros(
            [1, 1, self.state_len, self.dim],
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
        )
        xp = ttnn.concat([pad, gn_rm], dim=2)
        ttnn.deallocate(pad)
        out = None
        for j in range(self.kernel_size):
            shift = (self.kernel_size - 1 - j) * self.dilation
            start = self.state_len - shift
            sl = ttnn.to_layout(
                ttnn.slice(xp, [0, 0, start, 0], [1, 1, start + t, self.dim]),
                ttnn.TILE_LAYOUT,
            )
            term = ttnn.multiply(sl, self.conv_taps_stream[s][j])
            ttnn.deallocate(sl)
            if out is None:
                out = term
            else:
                nxt = ttnn.add(out, term)
                ttnn.deallocate(out)
                ttnn.deallocate(term)
                out = nxt
        ttnn.deallocate(xp)
        act = ttnn.silu(out)
        ttnn.deallocate(out)
        return act

    def prefill(self, streams, tokens, real_n: int):
        """Apply PLE to 4 `[1, 1, T, H]` prefill streams and seed the 9-slot conv ring."""
        import ttnn

        t = streams[0].shape[-2]
        row_ids, next_prev = ngram_row_ids(
            tokens[:real_n],
            self.multipliers,
            self.vocab_sizes,
            self.offsets,
            eos_token_id=self.eos_token_id,
            ngram_size=self.ngram_size,
            heads_per_ngram=self.heads_per_ngram,
            prev_context=None,
        )
        self.prev_context = next_prev
        if self.ple_table_k is not None and self.ple_table_k.meta is not None:
            self.ple_table_k.reset_history(self.prev_context)
        emb = self._gather(row_ids, t)

        key_all = ops.linear(emb, self.key_proj, ops.fidelity_for(self.key_fmt))
        val = ops.linear(emb, self.value_proj, ops.fidelity_for(self.val_fmt))
        ttnn.deallocate(emb)

        inv_sqrt_h = 1.0 / math.sqrt(self.dim)
        gn_rm_streams = []
        out_streams = []
        for s in range(self.hc_count):
            k_s = ttnn.slice(key_all, [0, 0, 0, s * self.dim], [1, 1, t, (s + 1) * self.dim])
            kn = ops.rms_norm(k_s, self.norm_k_streams[s], self.eps)
            ttnn.deallocate(k_s)
            qn = ops.rms_norm(streams[s], self.norm_q_streams[s], self.eps)
            prod = ttnn.multiply(kn, qn)
            ttnn.deallocate(kn)
            ttnn.deallocate(qn)
            dot = ttnn.sum(
                prod,
                dim=3,
                keepdim=True,
                compute_kernel_config=ops.compute_config("hifi4"),
                fast_and_approximate_mode=False,
            )
            ttnn.deallocate(prod)
            raw_g = ttnn.multiply(dot, inv_sqrt_h)
            ttnn.deallocate(dot)
            mag = ttnn.sqrt(ttnn.clamp(ttnn.abs(raw_g), min=1e-6))
            sig_g = ttnn.sigmoid(ttnn.multiply(mag, ttnn.sign(raw_g)))
            ttnn.deallocate(raw_g)
            ttnn.deallocate(mag)
            gated = ttnn.multiply(val, sig_g)
            ttnn.deallocate(sig_g)

            gn = ops.rms_norm(gated, self.norm_c_streams[s], self.eps)
            gn_rm = ttnn.to_layout(gn, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(gn)
            gn_rm_streams.append(gn_rm)

            conv_s = self._conv_prefill_stream(gn_rm, s, t)
            delta = ttnn.add(gated, conv_s)
            ttnn.deallocate(gated)
            ttnn.deallocate(conv_s)
            updated = ttnn.add(streams[s], delta)
            ttnn.deallocate(delta)
            ttnn.deallocate(streams[s])
            out_streams.append(updated)

        ttnn.deallocate(key_all)
        ttnn.deallocate(val)

        # Save the last `state_len` (9) real rows into `self.conv_ring` (oldest at index 0).
        for slot in range(self.state_len):
            r = real_n - self.state_len + slot
            if r >= 0:
                rows_4 = [
                    ttnn.slice(gn_rm_streams[s], [0, 0, r, 0], [1, 1, r + 1, self.dim])
                    for s in range(self.hc_count)
                ]
                ring_rm = ttnn.concat(rows_4, dim=2)
                for row_t in rows_4:
                    ttnn.deallocate(row_t)
                ring_tile = ttnn.to_layout(ring_rm, ttnn.TILE_LAYOUT)
                ttnn.deallocate(ring_rm)
                ttnn.copy(ring_tile, self.conv_ring[slot])
                ttnn.deallocate(ring_tile)
            else:
                z = ttnn.zeros_like(self.conv_ring[slot])
                ttnn.copy(z, self.conv_ring[slot])
                ttnn.deallocate(z)

        for gn_rm in gn_rm_streams:
            ttnn.deallocate(gn_rm)
        return tuple(out_streams)

    def decode(self, hyper, token: int | None = None, *, tok_t=None):
        """Apply single-token PLE to `hyper [1, 1, 4, H]` and advance the 9-slot conv ring."""
        import ttnn

        if tok_t is not None and self.ple_table_k is not None and self.ple_table_k.meta is not None:
            emb = ops.rows(
                self.ple_gather_k.ple_gather_int2(
                    self.ple_table_k, tok_t, seq_len=1, hash_mode=True, to_tile=True
                ),
                1,
            )
        else:
            row_ids, next_prev = ngram_row_ids(
                [token],
                self.multipliers,
                self.vocab_sizes,
                self.offsets,
                eos_token_id=self.eos_token_id,
                ngram_size=self.ngram_size,
                heads_per_ngram=self.heads_per_ngram,
                prev_context=self.prev_context,
            )
            self.prev_context = next_prev
            if self.ple_table_k is not None and self.ple_table_k.meta is not None:
                self.ple_table_k.reset_history(self.prev_context)
            emb = ops.rows(self._gather(row_ids, 1), 1)
        mc = ttnn.L1_MEMORY_CONFIG if self.ple_fused_k is not None else ttnn.DRAM_MEMORY_CONFIG
        key_flat = ops.rows(ops.linear(emb, self.key_proj, ops.fidelity_for(self.key_fmt), mc), 1)
        val_row = ops.rows(ops.linear(emb, self.value_proj, ops.fidelity_for(self.val_fmt), mc), 1)
        ttnn.deallocate(emb)

        if self.ple_fused_k is not None:
            sig_g = self.ple_fused_k.ple_gate_fused(
                key_flat, hyper, self.gamma_key, self.gamma_query, eps=self.eps
            )
            ttnn.deallocate(key_flat)
            out = self.ple_fused_k.ple_conv_ring_add_fused(
                hyper,
                val_row,
                sig_g,
                self.gamma_conv,
                self.conv_taps_4h,
                self.conv_ring,
                eps=self.eps,
                out_mem=mc,
            )
            ttnn.deallocate(val_row)
            ttnn.deallocate(sig_g)
            ttnn.deallocate(hyper)
            return out

        key_4h = _flat_decode_to_4h(key_flat, self.hc_count, self.dim)
        ttnn.deallocate(key_flat)
        kn_u = ops.rms_norm(key_4h, None, self.eps)
        ttnn.deallocate(key_4h)
        kn = ttnn.multiply(kn_u, self.gamma_key)
        ttnn.deallocate(kn_u)

        qn_u = ops.rms_norm(hyper, None, self.eps)
        qn = ttnn.multiply(qn_u, self.gamma_query)
        ttnn.deallocate(qn_u)

        prod = ttnn.multiply(kn, qn)
        ttnn.deallocate(kn)
        ttnn.deallocate(qn)
        dot = ttnn.sum(
            prod,
            dim=3,
            keepdim=True,
            compute_kernel_config=ops.compute_config("hifi4"),
            fast_and_approximate_mode=False,
        )
        ttnn.deallocate(prod)
        raw_g = ttnn.multiply(dot, 1.0 / math.sqrt(self.dim))
        ttnn.deallocate(dot)
        mag = ttnn.sqrt(ttnn.clamp(ttnn.abs(raw_g), min=1e-6))
        sig_g = ttnn.sigmoid(ttnn.multiply(mag, ttnn.sign(raw_g)))
        ttnn.deallocate(raw_g)
        ttnn.deallocate(mag)

        gated = _outer_4x1_1xh(sig_g, val_row)
        ttnn.deallocate(sig_g)
        ttnn.deallocate(val_row)

        gn_u = ops.rms_norm(gated, None, self.eps)
        gn = ttnn.multiply(gn_u, self.gamma_conv)
        ttnn.deallocate(gn_u)

        # Dilated 4-tap conv (dilation=3): taps at ring[0], ring[3], ring[6], current gn.
        acc = ttnn.multiply(gn, self.conv_taps_4h[3])
        for tap_idx, ring_idx in ((0, 0), (1, 3), (2, 6)):
            term = ttnn.multiply(self.conv_ring[ring_idx], self.conv_taps_4h[tap_idx])
            nxt = ttnn.add(acc, term)
            ttnn.deallocate(acc)
            ttnn.deallocate(term)
            acc = nxt

        # Shift 9-slot ring in place: ring[0..7] <- ring[1..8], ring[8] <- gn.
        for slot in range(self.state_len - 1):
            ttnn.copy(self.conv_ring[slot + 1], self.conv_ring[slot])
        ttnn.copy(gn, self.conv_ring[self.state_len - 1])
        ttnn.deallocate(gn)

        conv_act = ttnn.silu(acc)
        ttnn.deallocate(acc)
        delta = ttnn.add(gated, conv_act)
        ttnn.deallocate(gated)
        ttnn.deallocate(conv_act)
        out = ttnn.add(hyper, delta)
        ttnn.deallocate(delta)
        ttnn.deallocate(hyper)
        return out


# --- decoder layer & whole model ----------------------------------------------------------------


class Qwen4Layer:
    """One Qwen4 MoE decoder layer: optional PLE, attn mHC + mixer, mlp mHC + sparse MoE."""

    def __init__(self, model, i: int):
        ex, c = model.export, model.cfg
        self.model = model
        self.i = i
        self.kind = c.types[i]
        p = f"{ex.prefix}layers.{i}."

        self.ple = PleLayer(model, i) if i in c.ple_layers else None
        self.attn_hc = HyperConnection(
            model,
            p + "attn_hyper_connection.",
            lambda name: ex.formats[i, f"attn_hyper_connection.{name}"],
            use_combine=True,
        )
        router_w = (
            ex.get(ex.name(i, "mlp.gate"))
            if model.opt_kernels.mhc_mega is not None and kernels.enabled()
            else None
        )
        shared_g = ex.get(ex.name(i, "mlp.shared_expert_gate")) if router_w is not None else None
        self.mlp_hc = HyperConnection(
            model,
            p + "mlp_hyper_connection.",
            lambda name: ex.formats[i, f"mlp_hyper_connection.{name}"],
            use_combine=True,
            router_host=router_w,
            shared_gate_host=shared_g,
        )
        if self.kind == GDN:
            self.mix = SigmoidGatedDeltaNet(model, i)
        else:
            self.mix = Qwen4GatedAttention(model, i)
        self.mlp = Qwen4SparseMLP(model, i)

    def prefill(self, streams, cos, sin, tokens=None, real_n: int | None = None):
        import ttnn

        t = streams[0].shape[-2]
        n = t if real_n is None else real_n
        if self.ple is not None:
            if tokens is None:
                raise ValueError(f"layer {self.i}: PLE prefill requires token ids")
            streams = self.ple.prefill(streams, tokens, n)

        mixed_a, inj_a = self.attn_hc.prefill(streams)
        y_a = self.mix.prefill(mixed_a, cos, sin, n)
        ttnn.deallocate(mixed_a)
        streams = HyperConnection.inject_prefill(streams, y_a, inj_a)

        mixed_m, inj_m = self.mlp_hc.prefill(streams)
        y_m = self.mlp(mixed_m, n)
        ttnn.deallocate(mixed_m)
        return HyperConnection.inject_prefill(streams, y_m, inj_m)

    def decode(
        self,
        hyper,
        cos,
        sin,
        pos,
        mcs,
        token: int | None = None,
        *,
        tok_t=None,
        normed_a=None,
        pending_inject=None,
        defer_inject: bool = False,
    ):
        import ttnn

        if self.ple is not None:
            if token is None and tok_t is None:
                raise ValueError(f"layer {self.i}: PLE decode requires the current token id")
            if pending_inject is not None:
                prev_hc, prev_y, prev_inj = pending_inject[:3]
                hyper = prev_hc.inject_decode(hyper, prev_y, prev_inj)
                pending_inject = None
            if normed_a is not None:
                ttnn.deallocate(normed_a)
                normed_a = None
            hyper = self.ple.decode(hyper, token, tok_t=tok_t)

        if self.attn_hc.mega_k is not None and self.mlp_hc.mega_k is not None and normed_a is None:
            use_db = (
                getattr(self.mlp_hc, "mega_supports_dense_branch", False)
                and os.environ.get("TENSIX_MHC_DENSE_BRANCH", "1") != "0"
            )
            if pending_inject is not None:
                _prev_hc, prev_y, prev_inj = pending_inject[:3]
                prev_br = pending_inject[3] if len(pending_inject) > 3 else 0
                mixed_a, inj_a, h_new = self.attn_hc.decode_mega(
                    hyper,
                    branch_out=prev_y,
                    inject_col=prev_inj,
                    next_is_mega=True,
                    branch_ranks=prev_br,
                )
                ttnn.deallocate(hyper)
                ttnn.deallocate(prev_y)
                ttnn.deallocate(prev_inj)
                hyper = h_new
            else:
                mixed_a, inj_a, _ = self.attn_hc.decode_mega(hyper, next_is_mega=True)

            if use_db:
                y_a, br_a = self.mix.decode(
                    ops.rows(mixed_a, 1), cos, sin, pos, mcs, dense_branch=True
                )
            else:
                y_a = self.mix.decode(ops.rows(mixed_a, 1), cos, sin, pos, mcs)
                br_a = 0
            ttnn.deallocate(mixed_a)

            if self.mlp_hc.mega_router is not None and self.mlp.can_use_pre_routed:
                k_eff = self.model.cfg.moe.k + 1
                ids_t = ttnn.allocate_tensor_on_device(
                    ttnn.Shape((1, 1, 1, k_eff)),
                    ttnn.uint16,
                    ttnn.TILE_LAYOUT,
                    self.model.device,
                    ttnn.L1_MEMORY_CONFIG,
                )
                w_t = ttnn.allocate_tensor_on_device(
                    ttnn.Shape((1, 1, 1, k_eff)),
                    ttnn.bfloat16,
                    ttnn.TILE_LAYOUT,
                    self.model.device,
                    ttnn.L1_MEMORY_CONFIG,
                )
                mixed_m, inj_m, h_new = self.mlp_hc.decode_mega(
                    hyper,
                    branch_out=y_a if br_a else ops.rows(y_a, 1),
                    inject_col=inj_a,
                    ids_out=ids_t,
                    w_out=w_t,
                    next_is_mega=bool(defer_inject),
                    branch_ranks=br_a,
                )
                ttnn.deallocate(hyper)
                ttnn.deallocate(y_a)
                ttnn.deallocate(inj_a)
                hyper = h_new
                if defer_inject and use_db:
                    y_m, br_m = self.mlp.decode_routed(
                        ops.rows(mixed_m, 1), ids_t, w_t, dense_branch=True
                    )
                else:
                    y_m = self.mlp.decode_routed(ops.rows(mixed_m, 1), ids_t, w_t)
                    br_m = 0
                ttnn.deallocate(ids_t)
                ttnn.deallocate(w_t)
                ttnn.deallocate(mixed_m)
            else:
                mixed_m, inj_m, h_new = self.mlp_hc.decode_mega(
                    hyper,
                    branch_out=y_a if br_a else ops.rows(y_a, 1),
                    inject_col=inj_a,
                    next_is_mega=bool(defer_inject),
                    branch_ranks=br_a,
                )
                ttnn.deallocate(hyper)
                ttnn.deallocate(y_a)
                ttnn.deallocate(inj_a)
                hyper = h_new
                y_m = self.mlp(ops.rows(mixed_m, 1), 1)
                br_m = 0
                ttnn.deallocate(mixed_m)

            if defer_inject:
                return hyper, (self.mlp_hc, y_m if br_m else ops.rows(y_m, 1), inj_m, br_m)
            return self.mlp_hc.inject_decode(hyper, y_m, inj_m)

        if pending_inject is not None:
            prev_hc, prev_y, prev_inj = pending_inject[:3]
            hyper = prev_hc.inject_decode(hyper, prev_y, prev_inj)

        if normed_a is None:
            normed_a = self.attn_hc.decode_pre(hyper)
        mixed_a, inj_a = self.attn_hc.decode_mix(normed_a)
        ttnn.deallocate(normed_a)

        y_a = self.mix.decode(ops.rows(mixed_a, 1), cos, sin, pos, mcs)
        ttnn.deallocate(mixed_a)
        hyper, normed_m = self.attn_hc.inject_decode(hyper, y_a, inj_a, next_hc=self.mlp_hc)

        mixed_m, inj_m = self.mlp_hc.decode_mix(normed_m)
        ttnn.deallocate(normed_m)

        y_m = self.mlp(ops.rows(mixed_m, 1), 1)
        ttnn.deallocate(mixed_m)
        if defer_inject:
            return hyper, (self.mlp_hc, ops.rows(y_m, 1), inj_m)
        return self.mlp_hc.inject_decode(hyper, y_m, inj_m)


class _FastHeadAdapter:
    """Adapt `lm_head_topk.fast_head.FastDeviceHead` to return `list[int]` like `kernels.Head`."""

    def __init__(self, inner):
        self._head = inner

    def pick_device(self, x, rows: int = 1):
        self._head.logits_topk(x, rows=rows)
        return self._head.picks[rows]

    def read_pick(self, pick_t, rows: int = 1):
        from lm_head_topk import head_pick

        return [int(t) for t in head_pick.tokens(pick_t, rows)[0]]

    def __call__(self, x, rows: int = 1):
        return [int(v) for v in self._head(x, rows=rows).reshape(-1).tolist()]

    def deallocate(self):
        self._head.deallocate()


class Qwen4Moe:
    """Qwen4 MoE on one Blackhole chip (prefill, decode, and per-layer PCC interface)."""

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        import ttnn

        if device.arch() != ttnn.device.Arch.BLACKHOLE:
            raise NotImplementedError("Qwen4 MoE runs on Blackhole only")

        self.export, self.device, self.max_seq = export, device, max_seq
        self.trace, self._trace = trace, None
        self.tower, self.delta = None, 0
        self.cfg = c = Config(export.text_config)
        vc = export.config.get("vision_config")
        has_vision = (
            isinstance(vc, dict)
            and export.config.get("language_model_only") is not True
            and "model.visual.patch_embed.proj.weight" in getattr(export, "weight_map", ())
        )
        self.vision_cfg = VisionConfig(vc, c.dim, require_deepstack=False) if has_vision else None
        if type(max_seq) is not int or max_seq <= 0 or max_seq % TILE:
            raise ValueError(f"max_seq {max_seq!r} must be a positive multiple of {TILE}")
        if max_seq > c.indexer_budget:
            raise NotImplementedError(
                f"max_seq={max_seq} exceeds indexer_budget={c.indexer_budget}; "
                "sparse QSA indexer attention is not implemented yet"
            )

        ids = list(range(c.layers)) if layers is None else sorted(set(layers))
        self.device_info = info(device)
        self.n_chips = n_chips = chips(device)
        tp_ok = (
            n_chips > 1
            and kernels.enabled()
            and c.k_heads % n_chips == 0
            and c.v_heads % n_chips == 0
            and c.heads % n_chips == 0
            and ops.tp_head_plan(c.heads, c.kv_heads, c.head_dim, n_chips) is not None
            and (c.moe.width // TILE) % n_chips == 0
        )
        self.tp_chips = n_chips if tp_ok else 1
        self.opt_kernels = probe_optional_kernels()
        self.moe_kernels = qwen35_moe.kernel_modules() if kernels.enabled() else None
        validate_weights(export, c, ids, head, kernel_experts=kernels.enabled())

        dram_view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        has_sidecar = any(
            ple_table_info(export, i, c)["mode"] == "int2_sidecar" for i in ids if i in c.ple_layers
        )
        choices: tuple[int | None, ...] = (None,)
        if has_sidecar or (self.opt_kernels.ple_gather and c.ple_head_dim == PLE_ROW_DIM):
            choices = ple_bit_choices(self.opt_kernels.ple_gather, has_sidecar)
        budget = partial(
            check_dram_budget,
            export,
            c,
            ids,
            head,
            max_seq,
            self.device_info,
            dram_view,
            n_chips=n_chips,
        )
        self.ple_bits = pick_ple_bits(choices, budget)

        self.matrix = ops.matrix
        self.moe_rows = min(1024, max_seq)
        if kernels.enabled():
            self.matrix = qwen35_moe.ShardedWeight
            # Choose the largest grouped prompt chunk fitting L1/DRAM.
            grouped = self.moe_kernels[2]
            for rows in range(min(1024, max_seq), 0, -TILE):
                gathered = grouped.n_max_rows(rows, c.moe.k, c.moe.experts, 1)
                if gathered > 65536:
                    continue
                if rows > TILE:
                    row_tables = 3 * (rows // TILE) * 2048
                    plan = (
                        row_tables + 10 * gathered + 4 * (gathered // TILE + 1) + 8 * c.moe.experts
                    )
                    if ceil(plan / 64) * 64 + grouped.L1_MARGIN > self.device_info.l1_bytes:
                        continue
                self.moe_rows = rows
                break

        self.perm = qwen35.head_perm(c.head_dim, c.rotary)
        self.rope = qwen35.Qwen35Rope(device, c, max_seq)
        self.layers = {i: Qwen4Layer(self, i) for i in ids}
        self._mcs = {}
        self.mcs = self.decode_configs(1)
        self.head = self.khead = self.hc_mixer = None
        if head:
            ex = export
            self.embedding = ttnn.as_tensor(
                ex.get(ex.embed_name).to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.hc_mixer = HyperConnection(
                self,
                f"{ex.prefix}{HC_MIXER}.",
                lambda _name: "bf16",
                use_combine=False,
            )
            if kernels.enabled():
                head_w = ex.get(ex.head_name)
                if c.dim % TILE == 0:
                    try:
                        self.khead = kernels.FastHead(device, head_w, fmt=ex.head_format)
                    except (ImportError, ValueError, RuntimeError):
                        self.khead = kernels.Head(device, head_w, fmt=ex.head_format)
                else:
                    self.khead = kernels.Head(device, head_w, fmt=ex.head_format)
            else:
                self.head, self.khead = head_for(self, ex, device)

        self._decode_plan = prepare_decode(self)

    def offset_norm(self, w):
        """Zero-centered `(1 + w)` RMSNorm scale sticks on device."""
        import ttnn

        rows = ttnn.as_tensor(
            w.reshape(1, 1, -1, TILE),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return ttnn.to_layout(
            ttnn.typecast(ttnn.add(rows, 1.0), ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT
        )

    def prefill_layers(self, streams, tokens, real_n=None):
        cos, sin = self.rope.prefill(0, streams[0].shape[-2])
        for i in sorted(self.layers):
            streams = self.layers[i].prefill(streams, cos, sin, tokens=tokens, real_n=real_n)
        return streams

    def _check_mrope(self):
        c = self.cfg
        half = c.rotary // 2
        if (
            not c.mrope_interleaved
            or not isinstance(c.sections, (tuple, list))
            or len(c.sections) != 3
            or any(type(n) is not int or n < 0 for n in c.sections)
            or sum(c.sections) != half
            or any(n and 3 * (n - 1) + axis >= half for axis, n in enumerate(c.sections) if axis)
        ):
            raise NotImplementedError("unsupported mrope_section for Qwen4 MoE vision input")

    def image_inputs(self, tokens, image, observe=None):
        """Encode one still image, splice its visual tokens and build 3D M-RoPE tables."""
        import ttnn

        if self.vision_cfg is None:
            raise NotImplementedError("this export has no vision tower")
        self._check_mrope()
        image.validate(self.export.config, tokens)
        if len(tokens) > self.max_seq:
            raise ValueError("expanded image prompt exceeds max_seq")
        c = self.vision_cfg
        needs_table = not hasattr(self, "embedding")
        if getattr(self, "n_chips", 1) == 1:
            resident = vision_storage(c, 1, self.export) if self.tower is None else 0
            if needs_table:
                resident += 2 * self.cfg.vocab * self.cfg.dim
            patches = aligned(image.grid[1] * image.grid[2])
            vision_peak = patches * max(32 * c.width, 8 * aligned(c.hidden), 4 * 1536)
            feature_bytes = 2 * aligned(image.count) * c.output
            view = ttnn.get_memory_view(self.device, ttnn.BufferType.DRAM)
            free = view.num_banks * view.total_bytes_free_per_bank
            need = resident + feature_bytes + vision_peak
            if need > free:
                raise MemoryError(
                    f"Qwen4 MoE vision needs {need} bytes, {free} bytes of DRAM free on "
                    f"{info(self.device)}"
                )
        if self.tower is None:
            self.tower = VisionTower(self.export, self.device, c, kernel=False)
        if needs_table:
            self.embedding = ttnn.as_tensor(
                self.export.get(self.export.embed_name).to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        final, taps = self.tower(image, observe)
        x = splice(self.embed(self.ids(tokens)), final, image.start)
        del final
        if observe:
            observe("text splice", x)
        positions, delta = image.positions(len(tokens))
        return x, taps, image_rope(self, positions), delta

    def finish_image_prefill(self, tokens, image, x, taps, rotary, delta):
        """Run all Qwen4 MoE layers on spliced image+text embeddings and pick the first token."""
        import ttnn

        n = len(tokens)
        streams = (x, *(ttnn.clone(x) for _ in range(self.cfg.hc_count - 1)))
        for i in sorted(self.layers):
            streams = self.layers[i].prefill(streams, *rotary, tokens=tokens, real_n=n)
        for t in rotary:
            ttnn.deallocate(t)
        mixed = self.hc_mixer.prefill(streams)
        for s in streams:
            ttnn.deallocate(s)
        row = ttnn.slice(mixed, [0, 0, n - 1, 0], [1, 1, n, self.cfg.dim])
        out = self.greedy_normed(row, 1)[0]
        ttnn.deallocate(mixed)
        self.delta = delta
        return out

    def check_image_prefill(self, i, x, rotary, tokens):
        """Run layer `i` image prefill on `[1, 1, T, 4*H]` with 3D M-RoPE."""
        import ttnn

        streams = _split_streams_prefill(x, self.cfg.hc_count, self.cfg.dim)
        out_streams = self.layers[i].prefill(streams, *rotary, tokens=tokens, real_n=len(tokens))
        out = ttnn.concat(list(out_streams), dim=3)
        for s in out_streams:
            ttnn.deallocate(s)
        return out

    def prefill(self, tokens, *, image=None):
        """Prefill prompt tokens (and an optional still image) and return the greedy next token."""
        import ttnn

        self.release_trace()
        self.delta = 0
        if not tokens or len(tokens) > self.max_seq:
            raise ValueError("prompt must contain 1..max_seq tokens")
        if image is not None:
            return self.finish_image_prefill(tokens, image, *self.image_inputs(tokens, image))
        if self.vision_cfg is not None:
            cfg = self.export.config
            if cfg.get("video_token_id") in tokens:
                raise NotImplementedError("video is unsupported")
            if any(
                cfg.get(k) in tokens
                for k in ("image_token_id", "vision_start_token_id", "vision_end_token_id")
            ):
                raise ValueError("vision placeholders require an image")
        n = len(tokens)
        e = self.embed(self.ids(tokens))
        streams = (e, *(ttnn.clone(e) for _ in range(self.cfg.hc_count - 1)))
        streams = self.prefill_layers(streams, tokens, real_n=n)
        mixed = self.hc_mixer.prefill(streams)
        for s in streams:
            ttnn.deallocate(s)
        row = ttnn.slice(mixed, [0, 0, n - 1, 0], [1, 1, n, self.cfg.dim])
        out = self.greedy_normed(row, 1)[0]
        ttnn.deallocate(mixed)
        return out

    def _decode_step(self, ids, cur, idx, *, token: int | None = None):
        """Run one device-only decode step from persistent device inputs to top-1 device tensor."""
        import ttnn

        e = self.embed(ids, rows=1)
        e_rm = ttnn.to_layout(e, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(e)
        h_rm = ttnn.concat([e_rm] * self.cfg.hc_count, dim=2)
        ttnn.deallocate(e_rm)
        hyper = ttnn.to_layout(h_rm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(h_rm)

        if all(
            getattr(self.layers[i].mix, "attn_prep_k", None) is not None
            or getattr(self.layers[i].mix, "prep_kv", None) is not None
            or not hasattr(self.layers[i].mix, "kv")
            for i in self.layers
        ):
            cos = ttnn.unsqueeze_to_4D(
                ttnn.embedding(
                    idx,
                    self.rope.cos_rows,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
            )
            sin = ttnn.unsqueeze_to_4D(
                ttnn.embedding(
                    idx,
                    self.rope.sin_rows,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
            )
        else:
            cos, sin = self.rope.decode(idx, self.mcs["rope"])
        pending = None
        layer_ids = sorted(self.layers)
        for pos_idx, i in enumerate(layer_ids):
            has_next = pos_idx + 1 < len(layer_ids)
            next_can_fuse = (
                (
                    self.layers[layer_ids[pos_idx + 1]].ple is None
                    and self.layers[layer_ids[pos_idx + 1]].attn_hc.mega_k is not None
                )
                if has_next
                else (self.hc_mixer is not None and self.hc_mixer.mega_k is not None)
            )
            if next_can_fuse:
                hyper, pending = self.layers[i].decode(
                    hyper,
                    cos,
                    sin,
                    cur,
                    self.mcs,
                    token=token,
                    tok_t=ids if token is None else None,
                    pending_inject=pending,
                    defer_inject=True,
                )
            else:
                hyper = self.layers[i].decode(
                    hyper,
                    cos,
                    sin,
                    cur,
                    self.mcs,
                    token=token,
                    tok_t=ids if token is None else None,
                    pending_inject=pending,
                    defer_inject=False,
                )
                pending = None
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)

        if self.hc_mixer.mega_k is not None:
            if pending is not None:
                _prev_hc, prev_y, prev_inj = pending[:3]
                prev_br = pending[3] if len(pending) > 3 else 0
                mixed, _, h_new = self.hc_mixer.decode_mega(
                    hyper, branch_out=prev_y, inject_col=prev_inj, branch_ranks=prev_br
                )
                ttnn.deallocate(hyper)
                ttnn.deallocate(prev_y)
                ttnn.deallocate(prev_inj)
                ttnn.deallocate(h_new)
            else:
                mixed, _, _ = self.hc_mixer.decode_mega(hyper)
                ttnn.deallocate(hyper)
        else:
            if pending is not None:
                prev_hc, prev_y, prev_inj = pending[:3]
                hyper = prev_hc.inject_decode(hyper, prev_y, prev_inj)
            normed = self.hc_mixer.decode_pre(hyper)
            ttnn.deallocate(hyper)
            mixed = self.hc_mixer.decode_mix(normed)
            ttnn.deallocate(normed)
        top = self._head_top1(mixed)
        ttnn.deallocate(mixed)
        return top

    @planned_decode
    def decode(self, token, pos):
        """Decode one token at `pos` and return the greedy next token id."""
        import ttnn

        if self.trace:
            return self.decode_traced(token, pos)
        ids = self.ids([token])
        cur, idx = self.position(pos)
        use_dev_ple = any(
            l.ple is not None
            and l.ple.ple_table_k is not None
            and l.ple.ple_table_k.meta is not None
            for l in self.layers.values()
        )
        top = self._decode_step(ids, cur, idx, token=None if use_dev_ple else token)
        out = self._read_top1(top)
        if self.khead is None:
            ttnn.deallocate(top)
        ttnn.deallocate(ids)
        ttnn.deallocate(cur)
        ttnn.deallocate(idx)
        return out

    # pcc.py layer-check hooks -------------------------------------------------------------------

    def check_prefill(self, i, x, tokens):
        """Run layer `i` prefill on `[1, 1, T, 4*H]` and return `[1, 1, T, 4*H]`."""
        import ttnn

        streams = _split_streams_prefill(x, self.cfg.hc_count, self.cfg.dim)
        cos, sin = self.rope.prefill(0, x.shape[-2])
        out_streams = self.layers[i].prefill(streams, cos, sin, tokens=tokens, real_n=len(tokens))
        out = ttnn.concat(list(out_streams), dim=3)
        for s in out_streams:
            ttnn.deallocate(s)
        return out

    def check_decode(self, i, x, token, p):
        """Run layer `i` decode on `[1, 1, 1, 4*H]` at position `p` and return `[1, 1, 1, 4*H]`."""
        import ttnn

        hyper = _flat_decode_to_4h(x, self.cfg.hc_count, self.cfg.dim)
        cur, idx = self.position(p)
        cos, sin = self.rope.decode(idx, self.mcs["rope"])
        hyper_out = self.layers[i].decode(hyper, cos, sin, cur, self.mcs, token=token)
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
        out = _4h_to_flat_decode(hyper_out, self.cfg.hc_count, self.cfg.dim)
        ttnn.deallocate(hyper_out)
        return out

    def verify(self, tokens, pos):
        raise NotImplementedError("Qwen4 MoE does not support speculative verification")


def _borrow():
    for name in (
        "ids",
        "embed",
        "position",
        "_head_top1",
        "_read_top1",
        "greedy_normed",
        "decode_traced",
        "decode_configs",
        "kv_source",
        "release_trace",
    ):
        setattr(Qwen4Moe, name, getattr(Qwen3, name))


_borrow()
