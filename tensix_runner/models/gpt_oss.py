# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GPT-OSS uses four of 32 or 128 resident experts in every sliding or full sink-attention layer.
BFP4 groups 16 inputs per output. BFP8 groups 16 outputs per input after separating gate and up.
The 20B fits Blackhole at short context. A 12 GiB Wormhole can check weights or run selected layers.

Harmony uses the export's dated template. Generation stops on return (200002), endoftext (199999)
or call (200012) and continues across the channel boundary end (200007).
"""

import json
import math
import os

import torch

from .. import kernels, ops
from ..device import info, worker_grid
from ..export import EXPERT_DOWN, EXPERT_GU, FORMATS, ExportError
from ..kv import PagedKV
from ..rope import yarn_inv_freq
from .gpt_oss_moe import Experts, expert_matrices, expert_programs, tile_tensor
from .qwen3 import TILE, Config, Qwen3


def _require(supported, layer, field, value):
    if not supported:
        raise NotImplementedError(f"layer {layer}: unsupported {field} {value!r}")


def read_manifest(raw, path, config):
    """Read GPT-OSS projection declarations and the optional per-expert calibration counts."""
    try:
        manifest = json.loads(raw)
        layers = manifest["layers"]
    except (ValueError, TypeError, KeyError) as exc:
        raise ExportError(f"{path}: malformed manifest ({exc})") from exc
    if not isinstance(layers, dict):
        raise ExportError(f"{path}: expected a layers object")

    def online(record):
        return (
            record.get("online")
            or record.get("online_block")
            or record.get("online_signs") is not None
        )

    valid_layers = {str(i) for i in range(config["num_hidden_layers"])}
    for layer, projs in layers.items():
        if layer not in valid_layers or not isinstance(projs, dict):
            raise ExportError(f"layer {layer}: malformed projection records")
        for proj, record in projs.items():
            if proj == "mlp.experts.routed_tokens":
                if (
                    not isinstance(record, list)
                    or len(record) != config["num_local_experts"]
                    or any(type(n) is not int or n < 0 for n in record)
                ):
                    raise ExportError(f"layer {layer} {proj}: expected one count per expert")
                continue
            record = record if isinstance(record, dict) else {"format": record}
            fmt = record.get("format")
            if isinstance(fmt, str):
                _require(fmt in FORMATS, layer, proj + " format", fmt)
            if online(manifest) or online(record):
                raise NotImplementedError(f"layer {layer} {proj}: online rotation")
    return manifest


class GptOssConfig(Config):
    """Dimensions, attention windows, router and YaRN parameters from the export."""

    def __init__(self, tc, layer=0):
        super().__init__(tc)
        self.intermediate = tc["intermediate_size"]
        self.experts = tc["num_local_experts"]
        self.types = tc["layer_types"]
        if not isinstance(self.types, list) or len(self.types) != self.layers:
            raise ExportError(f"layer_types must name all {self.layers} layers")
        for i, kind in enumerate(self.types):
            _require(kind in ("full_attention", "sliding_attention"), i, "layer_types", kind)
        self.window = tc["sliding_window"]
        _require(
            tc.get("attention_bias") is True, layer, "attention_bias", tc.get("attention_bias")
        )
        if tc.get("num_experts", self.experts) != self.experts:
            raise ExportError(f"layer {layer}: conflicting expert-count aliases")
        _require(self.experts in (32, 128), layer, "num_local_experts", self.experts)
        for name, default, expected in (
            ("hidden_act", "silu", "silu"),
            ("swiglu_alpha", 1.702, 1.702),
            ("swiglu_limit", 7.0, 7.0),
            ("scoring_func", "softmax", "softmax"),
        ):
            _require(tc.get(name, default) == expected, layer, name, tc.get(name, default))
        k = tc.get("num_experts_per_tok", tc.get("experts_per_token"))
        if tc.get("experts_per_token", k) != k:
            raise ExportError(f"layer {layer}: conflicting expert-count aliases")
        _require(k == 4, layer, "num_experts_per_tok", k)
        r = tc.get("rope_scaling") or tc.get("rope_parameters") or {}
        _require(r.get("rope_type") == "yarn", layer, "rope_type", r.get("rope_type"))
        _require(r.get("truncate") is False, layer, "truncate", r.get("truncate"))
        rotary = r.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1))
        _require(rotary == 1, layer, "partial_rotary_factor", rotary)
        self.theta = r.get("rope_theta", self.theta)
        if "factor" not in r or "original_max_position_embeddings" not in r:
            raise NotImplementedError(f"layer {layer}: incomplete rope_scaling {r!r}")
        self.factor = r["factor"]
        self.original = r["original_max_position_embeddings"]
        self.fast, self.slow = r.get("beta_fast", 32), r.get("beta_slow", 1)
        _require(
            self.factor >= 1 and self.theta > 1 and self.original > 0, layer, "rope_scaling", r
        )
        _require(self.fast > self.slow > 0, layer, "beta_fast/beta_slow", (self.fast, self.slow))
        self.gain = 1 + 0.1 * math.log(self.factor)
        _require(
            r.get("attention_factor") in (None, self.gain)
            and r.get("mscale") is None
            and r.get("mscale_all_dim") is None,
            layer,
            "YaRN attention_factor",
            r,
        )
        if self.heads % self.kv_heads or any(
            width % TILE for width in (self.dim, self.intermediate, self.head_dim, self.vocab)
        ):
            raise ExportError(
                f"layer {layer}: invalid head grouping or non-tile-aligned dimensions"
            )

    def inv_freq(self):
        """Blend the original and interpolated frequencies across the fractional YaRN ramp."""
        return yarn_inv_freq(
            self.head_dim,
            self.theta,
            self.factor,
            self.original,
            self.fast,
            self.slow,
            truncate=False,
        )

    def validate(self, ex, layers, head):
        """Check manifest declarations and safetensors headers without reading tensor payloads."""
        from safetensors import SafetensorError

        h, d, e = self.dim, self.intermediate, self.experts
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim

        def shape(name, want):
            if name not in ex.weight_map:
                raise ExportError(f"missing {name}")
            try:
                part = ex.part(name)
            except (OSError, KeyError, SafetensorError) as exc:
                raise ExportError(f"missing {name} in {ex.weight_map[name]}") from exc
            got = tuple(part.get_shape())
            if got != want or part.get_dtype() != "BF16":
                raise ExportError(f"{name}: expected bf16 {want}, got {part.get_dtype()} {got}")

        if "expert_blocks" not in ex.manifest:
            raise ExportError("quant4.json is missing expert_blocks")
        axis = ex.manifest["expert_blocks"]
        for i in layers:
            prefix = f"{ex.prefix}layers.{i}."
            fmts = {p: f for (layer, p), f in ex.formats.items() if layer == i}
            expected = {f"self_attn.{n}_proj": "bfp8" for n in "qkvo"}
            expected["mlp.router"] = "bf16"
            if set(fmts) != set(expected) | {EXPERT_GU, EXPERT_DOWN}:
                raise ExportError(f"layer {i}: malformed projection records {list(fmts)}")
            for proj, fmt in expected.items():
                _require(fmts[proj] == fmt, i, proj + " format", fmts[proj])
            for proj in (EXPERT_GU, EXPERT_DOWN):
                _require(
                    (fmts[proj], axis) in (("bfp4", "inputs"), ("bfp8", "outputs")),
                    i,
                    proj + " format/expert_blocks",
                    (fmts[proj], axis),
                )
            for proj, width, k in (("q", q, h), ("k", kv, h), ("v", kv, h), ("o", h, q)):
                base = prefix + f"self_attn.{proj}_proj."
                shape(base + "weight", (width, k))
                shape(base + "bias", (width,))
            for name, dims in (
                ("input_layernorm.weight", (h,)),
                ("post_attention_layernorm.weight", (h,)),
                ("self_attn.sinks", (self.heads,)),
                ("mlp.router.weight", (e, h)),
                ("mlp.router.bias", (e,)),
                (EXPERT_GU, (e, h, 2 * d)),
                (EXPERT_GU + "_bias", (e, 2 * d)),
                (EXPERT_DOWN, (e, d, h)),
                (EXPERT_DOWN + "_bias", (e, h)),
            ):
                shape(prefix + name, dims)
        if head:
            first = next(iter(layers), 0)
            if "lm_head" not in ex.manifest:
                raise ExportError("quant4.json is missing the lm_head format")
            _require(ex.head_format == "bfp8", first, "lm_head format", ex.head_format)
            if ex.head_name == ex.embed_name or ex.tied:
                raise ExportError("gpt_oss requires an independent lm_head.weight")
            shape(ex.embed_name, (self.vocab, h))
            shape(ex.head_name, (self.vocab, h))
            shape(ex.prefix + "norm.weight", (h,))


def head_chunks(vocab):
    """Equal whole-tile blocks of the real vocabulary for the records-only device head."""
    return next(n for n in range(16, 0, -1) if vocab % (n * TILE) == 0)


def dram_budget(c, fmts, max_seq, head, banks, kernel):
    """Peak bytes per bank and largest allocation, including tile and shard padding."""
    h, d, e, hd = c.dim, c.intermediate, c.experts, c.head_dim
    q, kv = c.heads * hd, c.kv_heads * hd
    pages = []

    def reserve(n, page=2048, count=1):
        pages.append((math.ceil(n / banks) * page, count))

    def matrix(k, n, tile_bytes, sharded=False, count=1):
        kt, nt = math.ceil(k / TILE), math.ceil(n / TILE)
        if sharded:
            nt = math.ceil(nt / banks) * banks
        reserve(kt * nt, tile_bytes, count)

    for fmt in fmts:
        t = 576 if fmt == "bfp4" else 1088
        matrix(h, q + 2 * kv, 1088, kernel)
        matrix(q, h, 1088, kernel)
        matrix(h, e, 2048)
        if kernel and fmt in ("bfp4", "bfp8"):
            # Each pack bank holds at most ceil(I-tiles/pack-banks) gate/up pairs per expert.
            pack_banks = min(banks, h // TILE)
            pairs = math.ceil(d / (TILE * pack_banks))
            pages.append((2 * e * pairs * (h // TILE * t + 64), 1))
            pages.append((e * (d // TILE) * math.ceil(h / (TILE * pack_banks)) * t, 1))
            reserve(e, 64)
            matrix(e, h, 2048)
        else:
            matrix(h, d, t, count=3 * e)
            matrix(1, d, 2048, count=2 * e)
            matrix(1, h, 2048, count=e)
        matrix(1, q + 2 * kv, 2048)
        matrix(1, h, 2048)
        matrix(1, e, 4096)
        reserve(h // TILE, 64, 2)
        reserve(c.heads, 2048)
        reserve(1, max(64, 4 * max_seq // TILE))
        matrix(max_seq, kv, 2048, count=2)
    matrix(max_seq, hd, 2048, count=4)
    if head:
        reserve(c.vocab, h * 2)
        chunks = head_chunks(c.vocab) if kernel else 1
        matrix(h, c.vocab // chunks, 1088, kernel, chunks)
        reserve(h // TILE, 64)
    # Prefill QKV, rotated heads, attention and residuals. Experts work on one tile of rows.
    matrix(max_seq, q + 2 * kv + h, 2048, count=4)
    matrix(TILE, max(h, d, c.vocab if head else 0), 4096, count=8)
    if kernel and any(f in ("bfp4", "bfp8") for f in fmts):
        # Grouped routing may put each expert's few rows in a separate padded tile.
        matrix((e + 4) * TILE, h, 2048, count=3)
    return sum(size * count for size, count in pages), max(size for size, _ in pages)


def check_matrices(ex, layers, ok, host, device):
    """Stream every logical matrix through the checker's ordinary [out,in] interface."""
    ids = sorted(layers) if layers is not None else range(ex.text_config["num_hidden_layers"])
    c = GptOssConfig(ex.text_config, next(iter(ids), 0))
    c.validate(ex, ids, head=True)
    total = bad = 0

    def record(label, exact):
        nonlocal total, bad
        total += 1
        if not exact:
            bad += 1
            print(f"MOVED {label}", flush=True)

    for i in ids:
        for _, proj, fmt, name in ex.matrices({i}):
            if proj in (EXPERT_GU, EXPERT_DOWN):
                for expert in range(c.experts):
                    for kind, w in expert_matrices(ex, i, expert, proj):
                        record(f"layer {i} expert {expert} {kind} ({fmt})", ok(w, fmt))
            else:
                record(f"layer {i} {proj} ({fmt})", ok(ex.get(name), fmt))
        if (
            device is not None
            and kernels.enabled()
            and ex.formats[i, EXPERT_GU] in ("bfp4", "bfp8")
        ):
            from .gpt_oss_moe import kernel_pack

            kernel_pack(ex, i, c, device)
    head = ex.part(ex.head_name)
    exact = True
    for start in range(0, c.vocab, 1024):
        exact &= ok(head[start : start + 1024], ex.head_format)
    record("head", exact)
    how = "torch's grid check" if host else ("ttnn through DRAM" if device else "ttnn's packer")
    print(f"{ex.root.name}: {total - bad} of {total} matrices exact ({how})")
    return int(bool(bad))


class GptOssLayer:
    """A pre-norm residual block with its own paged KV cache and sliding or full sink attention."""

    def __init__(self, model, i):
        import ttnn

        self.model, self.i = model, i
        dev, ex, c = model.device, model.export, model.cfg
        pre = f"{ex.prefix}layers.{i}."

        def get(name):
            return ex.get(pre + name)

        from ..device import chips

        n_chips = chips(dev) if dev is not None else 1
        self.q_fmt = ex.formats[i, "self_attn.q_proj"]
        self.o_fmt = ex.formats[i, "self_attn.o_proj"]
        use_sdpa_sink = False
        if (
            c.kv_heads > 1
            and kernels.enabled()
            and os.environ.get("TENSIX_GPTOSS_SDPA_SINK", "1") != "0"
        ):
            try:
                from attention import sdpa_sink

                use_sdpa_sink = hasattr(sdpa_sink, "paged_sdpa_sink_decode")
            except ImportError:
                use_sdpa_sink = False
        self.head_sharded = bool(
            n_chips > 1
            and (use_sdpa_sink or c.kv_heads > 1)
            and kernels.fast_linear_mod() is not None
            and c.heads % n_chips == 0
            and c.kv_heads % n_chips == 0
            and (c.heads * c.head_dim) % (TILE * n_chips) == 0
            and (c.kv_heads * c.head_dim) % (TILE * n_chips) == 0
            and os.environ.get("TENSIX_MESH_HEAD_SHARD", "1") != "0"
        )
        self.local_heads = c.heads // n_chips if self.head_sharded else c.heads
        self.local_kv_heads = c.kv_heads // n_chips if self.head_sharded else c.kv_heads

        qkv = [get(f"self_attn.{n}_proj.weight") for n in "qkv"]
        bqkv_parts = [get(f"self_attn.{n}_proj.bias") for n in "qkv"]
        if self.head_sharded:
            pc_w = [b.chunk(n_chips, dim=0) for b in qkv]
            w_cat = torch.cat(
                [torch.cat([p[r] for p in pc_w], dim=0) for r in range(n_chips)], dim=0
            )
            pc_b = [b.chunk(n_chips, dim=0) for b in bqkv_parts]
            b_cat = torch.cat(
                [torch.cat([p[r] for p in pc_b], dim=0) for r in range(n_chips)], dim=0
            )
            self.wqkv = ops.matrix(dev, w_cat, self.q_fmt)
            self.wo = kernels.Weight(
                dev, get("self_attn.o_proj.weight"), self.o_fmt, interleaved=False, mesh_axis="row"
            )
            self.bqkv = ttnn.as_tensor(
                b_cat.reshape(1, 1, 1, -1).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=3),
            )
        else:
            self.wqkv = ops.matrix(dev, torch.cat(qkv), self.q_fmt)
            self.wo = ops.matrix(dev, get("self_attn.o_proj.weight"), self.o_fmt)
            self.bqkv = tile_tensor(dev, torch.cat(bqkv_parts)[None, :])
        bo_raw = get("self_attn.o_proj.bias")
        self.bo = tile_tensor(dev, bo_raw[None, :])
        if self.head_sharded:
            bo4 = bo_raw.reshape(1, 1, 1, -1)
            bo_sh = torch.cat(
                [bo4, torch.zeros((n_chips - 1, 1, 1, c.dim), dtype=bo4.dtype)], dim=0
            ).contiguous()
            self.bo_sh = ttnn.as_tensor(
                bo_sh,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
            )
        else:
            self.bo_sh = None
        self.attn_norm = ops.norm_weight(dev, get("input_layernorm.weight"))
        self.mlp_norm = ops.norm_weight(dev, get("post_attention_layernorm.weight"))
        self.scale = 1 / math.sqrt(c.head_dim)
        sinks = get("self_attn.sinks")
        if self.head_sharded:
            s_t = ttnn.as_tensor(
                sinks.reshape(1, c.heads, 1, 1).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=1),
            )
            self.sink = ttnn.multiply(s_t, 1 / self.scale)
        else:
            self.sink = ttnn.multiply(
                tile_tensor(dev, sinks.reshape(1, c.heads, 1, 1)), 1 / self.scale
            )
        self.use_sdpa_sink = use_sdpa_sink
        self.grouped_decode = (c.kv_heads > 1) and not use_sdpa_sink
        self.use_grouped_k = False
        if self.grouped_decode and kernels.enabled():
            try:
                from attention import prep as attn_prep

                self.use_grouped_k = hasattr(attn_prep, "attention_prep_grouped") and hasattr(
                    attn_prep, "gated_join_grouped"
                )
            except ImportError:
                self.use_grouped_k = False
        if self.use_sdpa_sink:
            from attention import sdpa_sink

            self.sink_packed = (
                sdpa_sink.pack_sinks(dev, sinks, c.kv_heads, mesh_shard=True)
                if self.head_sharded
                else sdpa_sink.pack_sinks(dev, sinks, c.kv_heads)
            )
            self.kvs = None
            self._kv_table = None
            self.kv = PagedKV(dev, self.local_kv_heads, c.head_dim, model.max_seq)
        elif self.grouped_decode:
            gqa = c.heads // c.kv_heads
            rows_t = math.ceil(gqa / TILE) * TILE
            self.decode_sinks = []
            if self.head_sharded:
                for g in range(self.local_kv_heads):
                    cols_all = torch.zeros((n_chips * rows_t, TILE), dtype=torch.bfloat16)
                    for r in range(n_chips):
                        gg = r * self.local_kv_heads + g
                        cols_all[r * rows_t : r * rows_t + gqa, 0] = sinks[
                            gg * gqa : (gg + 1) * gqa
                        ]
                    st = ttnn.as_tensor(
                        cols_all.contiguous(),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
                    )
                    self.decode_sinks.append(ttnn.multiply(st, 1 / self.scale))
            else:
                for g in range(c.kv_heads):
                    cols = torch.zeros(rows_t, TILE, dtype=torch.bfloat16)
                    cols[:gqa, 0] = sinks[g * gqa : (g + 1) * gqa]
                    self.decode_sinks.append(ttnn.multiply(tile_tensor(dev, cols), 1 / self.scale))
            self.kvs = [
                PagedKV(dev, 1, c.head_dim, model.max_seq) for _ in range(self.local_kv_heads)
            ]
            self._kv_table = self.kvs[0].table()
            self.kv = self.kvs[0]
        else:
            cols = torch.zeros(math.ceil(c.heads / TILE) * TILE, TILE, dtype=torch.bfloat16)
            cols[: c.heads, 0] = sinks
            self.decode_sink = ttnn.multiply(tile_tensor(dev, cols), 1 / self.scale)
            self.kvs = None
            self._kv_table = None
            self.kv = PagedKV(dev, c.kv_heads, c.head_dim, model.max_seq)
        self.experts = Experts(ex, i, dev, c, model.expert_programs)

    def _attention_args(self):
        import ttnn

        c = self.model.cfg
        return {
            "scale": self.scale,
            "attention_sink": self.sink,
            "sliding_window_size": c.window if c.types[self.i] == "sliding_attention" else None,
            "compute_kernel_config": ops.compute_config("hifi4"),
            "program_config": self.model.sdpa,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        }

    def _qkv(self, x, *, h_in=None, h_pre=None):
        import ttnn

        rows_n = 1 if h_in is not None else x.shape[-2]
        is_dec = rows_n == 1
        mc = ttnn.L1_MEMORY_CONFIG if is_dec else ttnn.DRAM_MEMORY_CONFIG
        h_given = h_in if h_in is not None else h_pre
        h = (
            h_given
            if h_given is not None
            else ops.rms_norm(x, self.attn_norm, self.model.cfg.eps, mc=mc)
        )
        if getattr(self, "head_sharded", False):
            if is_dec and isinstance(self.wqkv, kernels.Weight):
                out = self.wqkv(h, ops.fidelity_for(self.q_fmt), mc, residual=self.bqkv)
                if h_in is None:
                    ttnn.deallocate(h)
                return out
            proj = self.wqkv(h, ops.fidelity_for(self.q_fmt), mc)
            if h_in is None:
                ttnn.deallocate(h)
            out = ops.rows(ttnn.add(proj, self.bqkv, memory_config=mc), rows_n)
            ttnn.deallocate(proj)
            return out
        if is_dec and isinstance(self.wqkv, kernels.Weight):
            out = ops.linear(h, self.wqkv, mc=mc, residual=self.bqkv)
            if h_in is None:
                ttnn.deallocate(h)
            return out
        proj = ops.linear(h, self.wqkv, mc=mc)
        if h_in is None:
            ttnn.deallocate(h)
        out = ops.rows(ttnn.add(proj, self.bqkv, memory_config=mc), rows_n)
        ttnn.deallocate(proj)
        return out

    def prefill(self, x, cos, sin):
        """Rotate Q and K at their prompt positions and fill this layer's own cache."""
        import ttnn

        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            self._qkv(x),
            num_heads=self.local_heads,
            num_kv_heads=self.local_kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        q = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=False)
        k = ttnn.experimental.rotary_embedding_hf(k, cos, sin, is_decode_mode=False)
        if self.grouped_decode:
            for g, kv in enumerate(self.kvs):
                kv.fill(k[:, g : g + 1, :, :], v[:, g : g + 1, :, :], page_table=self._kv_table)
        else:
            self.kv.fill(k, v)
        a = ttnn.transformer.scaled_dot_product_attention(
            q, k, v, is_causal=True, **self._attention_args()
        )
        o = ttnn.experimental.nlp_concat_heads(a, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return self._rest(x, o, False)

    def decode(self, x, cos, sin, cur, mcs=None, *, h_in=None, h_pre=None, next_norm=None):
        """Write the real token's K and V before attending with exact per-head sinks (trace-safe)."""
        import ttnn

        c = self.model.cfg
        mcs = self.model.mcs if mcs is None else mcs
        qkv = self._qkv(x, h_in=h_in) if h_pre is None else self._qkv(x, h_pre=h_pre)
        if qkv.memory_config().buffer_type != ttnn.BufferType.L1:
            qkv_l1 = ttnn.to_memory_config(qkv, ttnn.L1_MEMORY_CONFIG)
            if qkv is not x:
                ttnn.deallocate(qkv)
            qkv = qkv_l1
        opts = self._attention_args()
        if c.types[self.i] == "full_attention":
            opts["program_config"] = self.kv._sdpa
        elif getattr(self.model, "sliding_sdpa", None) is not None:
            opts["program_config"] = self.model.sliding_sdpa
        if getattr(self, "use_sdpa_sink", False):
            from attention import prep as attn_prep
            from attention import sdpa_sink

            l1 = ttnn.L1_MEMORY_CONFIG
            cos_i = (
                ops.rows(ttnn.sharded_to_interleaved(cos, l1), 1)
                if cos.memory_config().is_sharded()
                else (cos if cos.shape[-2] == 1 else ops.rows(cos, 1))
            )
            sin_i = (
                ops.rows(ttnn.sharded_to_interleaved(sin, l1), 1)
                if sin.memory_config().is_sharded()
                else (sin if sin.shape[-2] == 1 else ops.rows(sin, 1))
            )
            lh, lkv = self.local_heads, self.local_kv_heads
            hpc = kernels.attn_hpc(self.model.device, lh, lkv, c.head_dim)
            cs = kernels.attn_col_split(
                self.model.device, lh, lkv, c.head_dim, rotary_dim=c.head_dim, hpc=hpc
            )
            q, _, _, _ = attn_prep.attention_prep(
                ops.rows(qkv, 1),
                cos_i,
                sin_i,
                None,
                None,
                heads=lh,
                kv_heads=lkv,
                head_dim=c.head_dim,
                rotary_dim=c.head_dim,
                q_norm=False,
                k_norm=False,
                heads_per_core=hpc,
                col_split=cs,
                cache={"k": self.kv.k, "v": self.kv.v, "pos": cur, "page_table": self.kv.table()},
                memory_config=l1,
            )
            if qkv is not x:
                ttnn.deallocate(qkv)
            if cos_i is not cos:
                ttnn.deallocate(cos_i)
            if sin_i is not sin:
                ttnn.deallocate(sin_i)
            is_sliding = c.types[self.i] == "sliding_attention"
            req_splits = int(os.environ.get("TENSIX_GPTOSS_SDPA_SPLITS", "") or 0) or 12
            g_dev = worker_grid(q.device())
            if isinstance(getattr(g_dev, "x", None), int) and isinstance(
                getattr(g_dev, "y", None), int
            ):
                full_splits = min(req_splits, max(1, (g_dev.x * g_dev.y) // lkv))
            else:
                full_splits = req_splits
            o = sdpa_sink.paged_sdpa_sink_decode(
                q,
                self.kv.k,
                self.kv.v,
                cur,
                self.kv.table(),
                heads=lh,
                kv_heads=lkv,
                head_dim=c.head_dim,
                scale=self.scale,
                sinks=self.sink_packed,
                sliding_window=c.window if is_sliding else 0,
                splits=1 if is_sliding else full_splits,
                memory_config=l1,
            )
            ttnn.deallocate(q)
            return self._rest(x, o, True, next_norm=next_norm)
        if self.grouped_decode:
            l1 = ttnn.L1_MEMORY_CONFIG
            gqa = c.heads // c.kv_heads
            use_grouped_k = getattr(self, "use_grouped_k", False)
            if use_grouped_k:
                from attention import prep as attn_prep

                cos_i = (
                    ops.rows(ttnn.sharded_to_interleaved(cos, l1), 1)
                    if cos.memory_config().is_sharded()
                    else (cos if cos.shape[-2] == 1 else ops.rows(cos, 1))
                )
                sin_i = (
                    ops.rows(ttnn.sharded_to_interleaved(sin, l1), 1)
                    if sin.memory_config().is_sharded()
                    else (sin if sin.shape[-2] == 1 else ops.rows(sin, 1))
                )
                q_list = attn_prep.attention_prep_grouped(
                    ops.rows(qkv, 1),
                    cos_i,
                    sin_i,
                    heads=self.local_heads,
                    kv_heads=self.local_kv_heads,
                    head_dim=c.head_dim,
                    rotary_dim=c.head_dim,
                    caches=[(kv.k, kv.v) for kv in self.kvs],
                    pos=cur,
                    page_table=self._kv_table,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                if qkv is not x:
                    ttnn.deallocate(qkv)
                if cos_i is not cos:
                    ttnn.deallocate(cos_i)
                if sin_i is not sin:
                    ttnn.deallocate(sin_i)
                ags = []
                for g, kv in enumerate(self.kvs):
                    opts["attention_sink"] = self.decode_sinks[g]
                    ag = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                        q_list[g],
                        kv.k,
                        kv.v,
                        page_table_tensor=self._kv_table,
                        cur_pos_tensor=cur,
                        **opts,
                    )
                    ttnn.deallocate(q_list[g])
                    ags.append(ag)
                o = attn_prep.gated_join_grouped(
                    ags, heads=self.local_heads, head_dim=c.head_dim, memory_config=l1
                )
                for ag in ags:
                    ttnn.deallocate(ag)
            else:
                q_tot, kv_tot = self.local_heads * c.head_dim, self.local_kv_heads * c.head_dim
                q_grp, hd = gqa * c.head_dim, c.head_dim
                g_out_mc = mcs.get("group_sdpa_out", mcs["heads"])
                outs = []
                for g, kv in enumerate(self.kvs):
                    qg_s = ttnn.slice(
                        qkv, [0, 0, 0, g * q_grp], [1, 1, 1, (g + 1) * q_grp], memory_config=l1
                    )
                    kg_s = ttnn.slice(
                        qkv,
                        [0, 0, 0, q_tot + g * hd],
                        [1, 1, 1, q_tot + (g + 1) * hd],
                        memory_config=l1,
                    )
                    vg_s = ttnn.slice(
                        qkv,
                        [0, 0, 0, q_tot + kv_tot + g * hd],
                        [1, 1, 1, q_tot + kv_tot + (g + 1) * hd],
                        memory_config=l1,
                    )
                    qkv_g = ttnn.concat([qg_s, kg_s, vg_s], dim=3, memory_config=l1)
                    ttnn.deallocate(qg_s)
                    ttnn.deallocate(kg_s)
                    ttnn.deallocate(vg_s)
                    qg, kg, vg = ttnn.experimental.nlp_create_qkv_heads_decode(
                        qkv_g, num_heads=gqa, num_kv_heads=1, memory_config=mcs["heads"]
                    )
                    ttnn.deallocate(qkv_g)
                    qg = ttnn.experimental.rotary_embedding_hf(qg, cos, sin, is_decode_mode=True)
                    kg = ttnn.experimental.rotary_embedding_hf(kg, cos, sin, is_decode_mode=True)
                    kv.update(kg, vg, cur, page_table=self._kv_table)
                    ttnn.deallocate(kg)
                    ttnn.deallocate(vg)
                    opts["attention_sink"] = self.decode_sinks[g]
                    ag = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                        qg,
                        kv.k,
                        kv.v,
                        page_table_tensor=self._kv_table,
                        cur_pos_tensor=cur,
                        **opts,
                    )
                    ttnn.deallocate(qg)
                    ag_sh = ttnn.to_memory_config(ag, g_out_mc)
                    ttnn.deallocate(ag)
                    og = ttnn.experimental.nlp_concat_heads_decode(ag_sh, num_heads=gqa)
                    ttnn.deallocate(ag_sh)
                    og_l1 = ops.rows(ttnn.to_memory_config(og, l1), 1)
                    ttnn.deallocate(og)
                    outs.append(og_l1)
                if qkv is not x:
                    ttnn.deallocate(qkv)
                o = ttnn.concat(outs, dim=3, memory_config=l1)
                for og_l1 in outs:
                    ttnn.deallocate(og_l1)
        else:
            q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
                qkv,
                num_heads=c.heads,
                num_kv_heads=c.kv_heads,
                memory_config=mcs["heads"],
            )
            if qkv is not x:
                ttnn.deallocate(qkv)
            q = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=True)
            k = ttnn.experimental.rotary_embedding_hf(k, cos, sin, is_decode_mode=True)
            self.kv.update(k, v, cur)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            opts["attention_sink"] = self.decode_sink
            a = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q,
                self.kv.k,
                self.kv.v,
                page_table_tensor=self.kv.table(),
                cur_pos_tensor=cur,
                **opts,
            )
            ttnn.deallocate(q)
            a_sh = ttnn.to_memory_config(a, mcs["sdpa_out"])
            ttnn.deallocate(a)
            o_sh = ttnn.experimental.nlp_concat_heads_decode(a_sh, num_heads=c.heads)
            ttnn.deallocate(a_sh)
            o = ops.rows(ttnn.to_memory_config(o_sh, ttnn.L1_MEMORY_CONFIG), 1)
            ttnn.deallocate(o_sh)
        return self._rest(x, o, True, next_norm=next_norm)

    def _rest(self, x, o, decode, *, next_norm=None):
        import ttnn

        mc = ttnn.L1_MEMORY_CONFIG if decode else ttnn.DRAM_MEMORY_CONFIG
        h = None
        if (
            decode
            and getattr(self, "head_sharded", False)
            and getattr(self, "bo_sh", None) is not None
            and isinstance(self.wo, kernels.Weight)
        ):
            n_ch = getattr(self.model, "n_chips", 1)
            use_r2n = (
                n_ch == 2
                and x.memory_config().buffer_type == ttnn.BufferType.L1
                and os.environ.get("TENSIX_TP2_FUSE_R2N", "1") != "0"
            )
            use_dccl = use_r2n and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
            y_part = self.wo(
                o, ops.fidelity_for(self.o_fmt), mc, residual=self.bo_sh, dense_out=use_dccl
            )
            ttnn.deallocate(o)
            if use_r2n:
                from dense_reader import fast_rmsnorm as _frn

                r2n_c = int(os.environ.get("TENSIX_R2N_CORES", "0") or 0) or None
                y_all = ttnn.all_gather(y_part, dim=3, memory_config=mc, **ops._ccl_kwargs(ttnn))
                ttnn.deallocate(y_part)
                residual, h = _frn.reduce2_add_rmsnorm(
                    y_all,
                    x,
                    self.mlp_norm,
                    self.model.cfg.eps,
                    cores=r2n_c,
                    memory_config=mc,
                    dense_in=use_dccl,
                    dense_x_out=(use_dccl and next_norm is not None),
                )
                ttnn.deallocate(y_all)
            elif n_ch == 4:
                residual, h = ops.reduce_add_rmsnorm_fast(
                    y_part, x, self.mlp_norm, self.model.cfg.eps, mc=mc
                )
            else:
                residual = ops.all_reduce_fast(y_part, residual=x, mc=mc)
        elif decode and isinstance(self.wo, kernels.Weight):
            from dense_reader import fast_rmsnorm as _frn

            use_1c_dn = (
                getattr(self.model, "n_chips", 1) == 1
                and next_norm is not None
                and x.memory_config().buffer_type == ttnn.BufferType.L1
                and hasattr(_frn, "dense_add_rmsnorm")
                and getattr(self.wo, "_fast", None) is not None
                and os.environ.get("TENSIX_1C_DENSE_NORM", "1") != "0"
            )
            if use_1c_dn:
                r2n_c = int(os.environ.get("TENSIX_R2N_CORES", "0") or 0) or None
                y_d = self.wo(o, ops.fidelity_for(self.o_fmt), mc, residual=self.bo, dense_out=True)
                ttnn.deallocate(o)
                residual, h = _frn.dense_add_rmsnorm(
                    y_d,
                    x,
                    self.mlp_norm,
                    self.model.cfg.eps,
                    cores=r2n_c,
                    memory_config=mc,
                    dense_x_out=True,
                )
                ttnn.deallocate(y_d)
            else:
                residual = ops.linear(o, self.wo, mc=mc, residual=self.bo, residual2=x)
                ttnn.deallocate(o)
        else:
            proj = ops.linear(o, self.wo, mc=mc)
            if decode:
                ttnn.deallocate(o)
            y = ops.rows(ttnn.add(proj, self.bo, memory_config=mc), x.shape[-2])
            ttnn.deallocate(proj)
            residual = ttnn.add(x, y, memory_config=mc)
            ttnn.deallocate(y)
        if h is None:
            h = ops.rms_norm(residual, self.mlp_norm, self.model.cfg.eps, mc=mc)
        if decode and self.experts.pack is not None:
            out = self.experts(
                h,
                decode,
                residual=residual,
                next_norm=next_norm,
                next_eps=self.model.cfg.eps if next_norm is not None else None,
            )
            ttnn.deallocate(h)
            ttnn.deallocate(residual)
            return out
        exp = self.experts(h, decode)
        ttnn.deallocate(h)
        out = ttnn.add(residual, exp, memory_config=mc)
        ttnn.deallocate(residual)
        ttnn.deallocate(exp)
        return out


class GptOss(Qwen3):
    """The single-sequence embedding, layer checks, final norm and greedy interface of Qwen3."""

    _layer_type = GptOssLayer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        import ttnn

        ids = tuple(range(export.text_config["num_hidden_layers"]) if layers is None else layers)
        c = GptOssConfig(export.text_config, next(iter(ids), 0))
        if max_seq <= 0 or max_seq % TILE:
            raise ValueError(f"max_seq {max_seq}: expected a positive multiple of {TILE}")
        c.validate(export, ids, head)
        chip = info(device)
        fmts = [export.formats[i, EXPERT_GU] for i in ids]
        from ..device import chips

        self.n_chips = n_chips = chips(device)
        budget, largest = dram_budget(
            c,
            fmts,
            max_seq,
            head,
            chip.dram_banks,
            kernels.enabled(),
        )
        if n_chips > 1:
            budget = math.ceil(budget / n_chips)
            largest = math.ceil(largest / n_chips)
        memory = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        if (
            budget > memory.total_bytes_free_per_bank
            or largest > memory.largest_contiguous_bytes_free_per_bank
        ):
            raise MemoryError(
                f"gpt_oss: insufficient DRAM for {len(ids)} layers, head={head}: "
                f"need {budget} bytes per bank ({largest} contiguous), "
                f"have {memory.total_bytes_free_per_bank} "
                f"({memory.largest_contiguous_bytes_free_per_bank} contiguous)"
            )
        self.expert_programs = expert_programs(chip, c, fmts[0] if fmts else None)
        self.sdpa = ops.sdpa_config(device)
        self.sliding_sdpa = ops.sdpa_config(device, min(128, c.window & -c.window))
        self._load(export, device, max_seq, ids, head, trace, c, inv=c.inv_freq())

    def _decode_layers(self, x, cur, idx, users=1):
        import ttnn

        mcs = self.decode_configs(users)
        if (
            users == 1
            and kernels.enabled()
            and all(
                getattr(l, "use_grouped_k", False) or getattr(l, "use_sdpa_sink", False)
                for l in self.layers.values()
            )
        ):
            cos = ops.rows(
                ttnn.unsqueeze_to_4D(
                    ttnn.embedding(
                        idx,
                        self.rope.cos_rows,
                        layout=ttnn.TILE_LAYOUT,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                ),
                1,
            )
            sin = ops.rows(
                ttnn.unsqueeze_to_4D(
                    ttnn.embedding(
                        idx,
                        self.rope.sin_rows,
                        layout=ttnn.TILE_LAYOUT,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                ),
                1,
            )
        else:
            cos, sin, *scale = self.rope.decode(idx, mcs["heads"])
            assert not scale
        from ..device import chips

        order = sorted(self.layers)
        use_rar_chain = (
            users == 1
            and chips(self.device) == 4
            and order
            and os.environ.get("TENSIX_CCL_RAR_V2", "1") != "0"
            and all(
                self.layers[i].experts.pack is not None
                and getattr(self.layers[i].experts, "mesh_tp", False)
                for i in order
            )
        )
        if use_rar_chain:
            h_pre = None
            for idx_k, i in enumerate(order):
                nxt = self.layers[order[idx_k + 1]].attn_norm if idx_k + 1 < len(order) else None
                res = self.layers[i].decode(x, cos, sin, cur, mcs, h_pre=h_pre, next_norm=nxt)
                if nxt is not None:
                    if isinstance(res, tuple):
                        x, h_pre = res
                    else:
                        x, h_pre = res, None
                else:
                    x = res
        else:
            for i in order:
                x = self.layers[i].decode(x, cos, sin, cur, mcs)
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
        return x

    def _decode_step(self, ids, cur, idx):
        import ttnn

        use_2c_pipe = (
            getattr(self, "n_chips", 1) == 2
            and kernels.enabled()
            and self.layers
            and getattr(self, "final_norm", None) is not None
            and os.environ.get("TENSIX_TP2_FUSE_R2N", "1") != "0"
            and all(
                getattr(l, "head_sharded", False)
                and l.experts.pack is not None
                and getattr(l.experts, "mesh_tp", False)
                for l in self.layers.values()
            )
        )
        use_1c_pipe = (
            getattr(self, "n_chips", 1) == 1
            and kernels.enabled()
            and self.layers
            and getattr(self, "final_norm", None) is not None
            and os.environ.get("TENSIX_1C_DENSE_NORM", "1") != "0"
            and all(
                isinstance(l.wo, kernels.Weight)
                and getattr(l.wo, "_fast", None) is not None
                and l.experts.pack is not None
                and not l.experts.pack.get("dn8", False)
                and l.experts.down_bias is not None
                for l in self.layers.values()
            )
        )
        if use_2c_pipe or use_1c_pipe:
            l1 = ttnn.L1_MEMORY_CONFIG
            x = self.embed(ids, rows=1)
            x_l1 = ttnn.to_memory_config(x, l1)
            ttnn.deallocate(x)
            x = x_l1
            mcs = self.decode_configs(1)
            if all(
                getattr(l, "use_grouped_k", False) or getattr(l, "use_sdpa_sink", False)
                for l in self.layers.values()
            ):
                cos = ops.rows(
                    ttnn.unsqueeze_to_4D(
                        ttnn.embedding(
                            idx, self.rope.cos_rows, layout=ttnn.TILE_LAYOUT, memory_config=l1
                        )
                    ),
                    1,
                )
                sin = ops.rows(
                    ttnn.unsqueeze_to_4D(
                        ttnn.embedding(
                            idx, self.rope.sin_rows, layout=ttnn.TILE_LAYOUT, memory_config=l1
                        )
                    ),
                    1,
                )
            else:
                cos, sin, *scale = self.rope.decode(idx, mcs["heads"])
                assert not scale
            ids_l = sorted(self.layers)
            h = ops.rms_norm(x, self.layers[ids_l[0]].attn_norm, self.cfg.eps, mc=l1)
            for k, i in enumerate(ids_l):
                next_w = (
                    self.layers[ids_l[k + 1]].attn_norm if k + 1 < len(ids_l) else self.final_norm
                )
                res = self.layers[i].decode(x, cos, sin, cur, mcs, h_in=h, next_norm=next_w)
                ttnn.deallocate(x)
                ttnn.deallocate(h)
                if isinstance(res, tuple):
                    x, h = res
                else:
                    x = res
                    h = ops.rms_norm(x, next_w, self.cfg.eps, mc=l1)
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
            ttnn.deallocate(x)
            top = self._head_top1(h)
            ttnn.deallocate(h)
            return top
        return super()._decode_step(ids, cur, idx)

    def _load_rope(self, inv):
        return super()._load_rope(inv, amplitude=self.cfg.gain)

    def decode_configs(self, users=1):
        mcs = super().decode_configs(users)
        if "group_sdpa_out" not in mcs:
            import ttnn

            c = self.cfg
            gqa = c.heads // c.kv_heads
            grid = ops.user_grid(self.device, users)
            mcs["group_sdpa_out"] = ttnn.create_sharded_memory_config(
                shape=(math.ceil(gqa / TILE) * TILE, c.head_dim),
                core_grid=grid,
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
        return mcs

    def _load_head(self):
        """Load the untied head and configure its 32-bit device pick for the real vocabulary."""
        w = self.export.get(self.export.head_name)
        fmt = self.export.head_format
        if not kernels.enabled():
            return ops.matrix(self.device, w, fmt, kernel=False), None
        if w.shape[-1] % TILE == 0:
            import warnings

            want_rescore = os.environ.get("TENSIX_GPTOSS_FAST_HEAD_RESCORE", "1") != "0"
            for use_rescore in (True, False) if want_rescore else (False,):
                try:
                    return None, kernels.FastHead(
                        self.device, w, None, fmt=fmt, rescore=use_rescore
                    )
                except (ImportError, ValueError, RuntimeError, TypeError, MemoryError) as exc:
                    warnings.warn(
                        f"gpt_oss: FastHead(rescore={use_rescore}) failed ({exc}); falling back",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        from lm_head_topk.lmhead import DeviceHead

        return None, DeviceHead(
            self.device,
            w,
            fmt=fmt,
            device_pick=True,
            rescore=False,
            chunks=head_chunks(self.cfg.vocab),
            logits="float32",
            fidelity=ops.fidelity_for(fmt),
        )

    def greedy_normed(self, h, rows):
        """Return ordinary token IDs for both the stock argmax and the kernel's 32-bit pick."""
        return [int(t) for t in super().greedy_normed(h, rows)]

    @staticmethod
    def chat_answer(tok, ids):
        """The previous assistant's final-channel text for the next Harmony turn.

        Find the channel header and its terminator while the token stream still contains them.
        An interrupted analysis or tool channel contributes no assistant text to the history.
        """
        header = tok.encode("<|channel|>final<|message|>", add_special_tokens=False).ids
        for start in range(len(ids) - len(header), -1, -1):
            if ids[start : start + len(header)] == header:
                content = ids[start + len(header) :]
                ends = {
                    tok.token_to_id(t)
                    for t in ("<|end|>", "<|return|>", "<|call|>", "<|endoftext|>")
                }
                stop = next((i for i, t in enumerate(content) if t in ends), len(content))
                return tok.decode(content[:stop])
        return ""
