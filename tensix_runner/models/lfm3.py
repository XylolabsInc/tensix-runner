# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""LFM3 text with causal short convolution, full attention and sliding attention.

LFM2 checkpoints (model_type lfm2) run on the same blocks: full attention only, no sliding window,
no sandwich norms and no per-head attention gate, with q_layernorm, k_layernorm and out_proj."""

import math

import torch

from .. import kernels, ops
from ..device import decode_planned, info, planned_decode, prepare_decode
from ..export import ExportError
from ..kv import BLOCK, PagedKV, SlidingKV
from .qwen3 import Qwen3, Qwen3Layer, head_for, head_logits

CONV, FULL, SLIDING = "conv", "full_attention", "sliding_attention"
TILE = ops.TILE


def _lfm2_types(tc):
    """LFM2's layer_types, or the kinds its older configs give as full_attn_idxs."""
    if tc.get("layer_types") is not None:
        return tuple(tc["layer_types"])
    idxs = tc.get("full_attn_idxs")
    if idxs is None:
        raise ExportError("LFM2 needs layer_types or full_attn_idxs")
    return tuple(FULL if i in set(idxs) else CONV for i in range(tc["num_hidden_layers"]))


def _lfm2_intermediate(tc):
    """The feed-forward width LFM2 builds from intermediate_size (transformers' Lfm2MLP)."""
    width = tc["intermediate_size"]
    if tc.get("block_auto_adjust_ff_dim", False):
        width = int(2 * width / 3)
        multiplier = tc.get("block_ffn_dim_multiplier")
        if multiplier is not None:
            width = int(multiplier * width)
        multiple = tc["block_multiple_of"]
        width = multiple * ((width + multiple - 1) // multiple)
    return width


class Config:
    def __init__(self, tc):
        self.lfm2 = tc.get("model_type") == "lfm2"
        family = "LFM2" if self.lfm2 else "LFM3"
        self.types = _lfm2_types(tc) if self.lfm2 else tuple(tc["layer_types"])
        self.layers = tc["num_hidden_layers"]
        kinds = {CONV, FULL} if self.lfm2 else {CONV, FULL, SLIDING}
        if len(self.types) != self.layers or set(self.types) - kinds:
            raise ExportError(f"{family} layer_types must name every decoder layer")
        self.dim = tc["hidden_size"]
        self.intermediate = _lfm2_intermediate(tc) if self.lfm2 else tc["intermediate_size"]
        self.heads = tc["num_attention_heads"]
        self.kv_heads = tc["num_key_value_heads"]
        if self.lfm2:
            self.head_dim = tc.get("head_dim") or self.dim // self.heads
        else:
            self.head_dim = tc["head_dim"]
        self.eps = tc["norm_eps"]
        self.pad_id = tc.get("pad_token_id") or 0
        self.vocab = tc["vocab_size"]
        self.max_positions = tc["max_position_embeddings"]
        self.window = tc.get("sliding_window") if self.lfm2 else tc["sliding_window"]
        self.taps = tc["conv_L_cache"]
        self.sandwich = False if self.lfm2 else tc.get("use_sandwich_norm", True)
        # LFM2 projects attention straight out; LFM3 gates each head first.
        self.gate = not self.lfm2
        self.qk_norm = True
        self.attention_scale = self.head_dim**-0.5
        if self.dim % TILE or self.head_dim % TILE or not 1 <= self.kv_heads <= self.heads <= TILE:
            raise ExportError(f"{family} needs tile-aligned channels and at most 32 query heads")
        if self.heads % self.kv_heads or self.taps < 1 or SLIDING in self.types and self.window < 1:
            raise ExportError(
                f"invalid {family} attention groups, sliding window or convolution width"
            )
        if self.lfm2:
            if tc.get("conv_bias") or tc.get("attention_bias") or tc.get("use_sandwich_norm"):
                raise NotImplementedError("LFM2 requires bias-free mixers without sandwich norms")
            if tc.get("kv1_enabled") and tc.get("kv_cache_quant"):
                raise NotImplementedError("LFM2: KV1's 2-bit KV cache is not supported")
            rope = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
            rope = {"rope_type": "default", "rope_theta": tc.get("rope_theta", 1e6), **rope}
            self.rope = {FULL: self._rope_parameters(FULL, rope)} if FULL in self.types else {}
            return
        if (
            tc.get("conv_bias")
            or tc.get("attention_bias")
            or not tc.get("use_attention_gate", True)
        ):
            raise NotImplementedError("LFM3 requires bias-free mixers and per-head attention gates")
        self.rope = {
            kind: self._rope_parameters(kind, tc["rope_parameters"][kind])
            for kind in dict.fromkeys(self.types)
            if kind != CONV
        }

    def _rope_parameters(self, kind, rope):
        """The checkpoint uses a full-width frequency progression with an unrotated tail."""
        kinds = ("default",) if self.lfm2 else ("default", "proportional")
        if rope.get("rope_type", rope.get("type")) not in kinds:
            raise NotImplementedError(f"LFM RoPE type {rope.get('rope_type')!r}")
        factor = rope.get("partial_rotary_factor", 1.0)
        theta = rope["rope_theta"]
        if not 0 < factor <= 1 or not 0 < theta < math.inf or rope.get("factor", 1.0) != 1.0:
            raise ExportError(f"invalid LFM3 RoPE parameters for {kind}")
        return theta, int(factor * self.head_dim) // 2


class Rotary:
    """Generate the requested absolute RoPE rows on the device."""

    def __init__(self, device, head_dim, theta, rotated):
        import ttnn

        self.device = device
        self.half = head_dim // 2
        columns = ttnn.arange(0, head_dim, 2, dtype=ttnn.float32, device=device)
        columns = ttnn.to_layout(ttnn.reshape(columns, (1, 1, 1, self.half)), ttnn.TILE_LAYOUT)
        freq = ttnn.reciprocal(ttnn.pow(float(theta), columns * (1.0 / head_dim)))
        self.freq = ttnn.where(ttnn.lt(columns, 2 * rotated), freq, 0.0)
        self._cos_rows = self._sin_rows = None
        self._table_len = 0

    def rows(self, start, n):
        import ttnn

        positions = ttnn.arange(start, start + n, dtype=ttnn.float32, device=self.device)
        positions = ttnn.reshape(positions, (1, 1, 1, n))
        positions = ttnn.transpose(ttnn.to_layout(positions, ttnn.TILE_LAYOUT), -2, -1)
        angles = ttnn.multiply(positions, self.freq)
        cos = ttnn.typecast(ttnn.cos(angles), ttnn.bfloat16)
        sin = ttnn.typecast(ttnn.sin(angles), ttnn.bfloat16)
        return ttnn.concat([cos, cos], dim=-1), ttnn.concat([sin, sin], dim=-1)

    def prepare_table(self, max_seq):
        """Materialize [max_seq, head_dim] row-major cos/sin tables on the device for tracing."""
        import ttnn

        if self._table_len >= max_seq:
            return
        if self._cos_rows is not None:
            ttnn.deallocate(self._cos_rows)
            ttnn.deallocate(self._sin_rows)
        cos, sin = self.rows(0, max_seq)
        self._cos_rows = ttnn.to_layout(
            ttnn.reshape(cos, (max_seq, 2 * self.half)), ttnn.ROW_MAJOR_LAYOUT
        )
        self._sin_rows = ttnn.to_layout(
            ttnn.reshape(sin, (max_seq, 2 * self.half)), ttnn.ROW_MAJOR_LAYOUT
        )
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
        self._table_len = max_seq

    def lookup(self, idx):
        """Trace-safe row gather for a single device position index [1, 1] uint32."""
        import ttnn

        cos_e = ttnn.embedding(idx, self._cos_rows, layout=ttnn.TILE_LAYOUT)
        sin_e = ttnn.embedding(idx, self._sin_rows, layout=ttnn.TILE_LAYOUT)
        cos = ttnn.unsqueeze_to_4D(cos_e)
        sin = ttnn.unsqueeze_to_4D(sin_e)
        return cos, sin


def _rotate(x, cos, sin):
    import ttnn

    half = x.shape[-1] // 2
    xf = ttnn.typecast(x, ttnn.float32)
    hi = xf[..., half:]
    lo = xf[..., :half]
    neg_hi = ttnn.neg(hi)
    ttnn.deallocate(hi)
    turned = ttnn.concat([neg_hi, lo], dim=-1)
    ttnn.deallocate(neg_hi)
    ttnn.deallocate(lo)
    cf = ttnn.typecast(cos, ttnn.float32)
    sf = ttnn.typecast(sin, ttnn.float32)
    straight = ttnn.multiply(xf, cf)
    ttnn.deallocate(xf)
    ttnn.deallocate(cf)
    cross = ttnn.multiply(turned, sf)
    ttnn.deallocate(turned)
    ttnn.deallocate(sf)
    added = ttnn.add(straight, cross)
    ttnn.deallocate(straight)
    ttnn.deallocate(cross)
    out = ttnn.typecast(added, ttnn.bfloat16)
    ttnn.deallocate(added)
    return out


def _norm_weight(device, w):
    import ttnn

    return ttnn.as_tensor(
        w.to(torch.bfloat16).reshape(1, 1, 1, -1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _norm(x, gamma, eps, mc=None):
    import ttnn

    # The normalized activation rounds to BF16 before it is multiplied by gamma.
    normed = ops.rms_norm(x, None, eps, mc)
    out = ttnn.multiply(normed, gamma, memory_config=mc)
    ttnn.deallocate(normed)
    return out


def suppressed_ids(config):
    """Omni's text mode masks media placeholders and tokens that initiate speech."""
    if config.get("model_type") != "lfm3_omni":
        return ()
    return tuple(
        config[key]
        for key in (
            "image_token_id",
            "video_token_id",
            "audio_token_id",
            "audio_out_token_id",
            "audio_start_token_id",
            "mixed_start_token_id",
        )
        if key in config
    )


class ShortConv:
    def __init__(self, model, layer, prefix):
        import ttnn

        ex, dev, cfg = model.export, model.device, model.cfg
        self.dim = cfg.dim
        self.fmt_in = ex.formats[layer, "conv.in_proj"]
        self.fmt_out = ex.formats[layer, "conv.out_proj"]
        self.in_proj = ops.matrix(dev, ex.get(prefix + "conv.in_proj.weight"), self.fmt_in)
        self.out_proj = ops.matrix(dev, ex.get(prefix + "conv.out_proj.weight"), self.fmt_out)
        taps = ex.get(prefix + "conv.conv.weight").reshape(cfg.dim, cfg.taps).T
        self.taps = [
            ttnn.as_tensor(
                tap.reshape(1, 1, 1, cfg.dim).contiguous(),
                dtype=ttnn.float32,
                device=dev,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for tap in taps.to(torch.bfloat16)
        ]
        self._hist_tiles = [
            ttnn.zeros(
                (1, 1, 1, cfg.dim),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for _ in range(cfg.taps - 1)
        ]
        self._has_history = False
        self.pad = (
            ttnn.zeros(
                (1, 1, cfg.taps - 1, cfg.dim),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
            )
            if cfg.taps > 1
            else None
        )

    @property
    def history(self):
        import ttnn

        if not self._has_history or not self._hist_tiles:
            return None
        rows = [ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT) for t in self._hist_tiles]
        if len(rows) == 1:
            return rows[0]
        out = ttnn.concat(rows, dim=2)
        for r in rows:
            ttnn.deallocate(r)
        return out

    def prefill(self, h, n, rotary):
        import ttnn

        rows, d = h.shape[-2], self.dim
        projected = ops.linear(h, self.in_proj, ops.fidelity_for(self.fmt_in))
        b, c, x = (projected[..., start : start + d] for start in (0, d, 2 * d))
        ttnn.deallocate(projected)
        bx = ttnn.multiply(b, x)
        ttnn.deallocate(b)
        ttnn.deallocate(x)
        u = ttnn.to_layout(bx, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(bx)
        source = u if self.pad is None else ttnn.concat([self.pad, u], dim=2)
        if source is not u:
            ttnn.deallocate(u)
        acc = None
        for j, tap in enumerate(self.taps):
            sl = source[..., j : j + rows, :]
            tile_rows = ttnn.to_layout(sl, ttnn.TILE_LAYOUT)
            ttnn.deallocate(sl)
            rf = ttnn.typecast(tile_rows, ttnn.float32)
            ttnn.deallocate(tile_rows)
            term = ttnn.multiply(rf, tap)
            ttnn.deallocate(rf)
            if acc is None:
                acc = term
            else:
                nxt = ttnn.add(acc, term)
                ttnn.deallocate(acc)
                ttnn.deallocate(term)
                acc = nxt
        # Store the last K-1 projected B*x rows, excluding right padding from the prompt.
        for j, dst in enumerate(self._hist_tiles):
            row = source[..., n + j : n + j + 1, :]
            tile_row = ttnn.to_layout(row, ttnn.TILE_LAYOUT)
            ttnn.deallocate(row)
            ttnn.copy(tile_row, dst)
            ttnn.deallocate(tile_row)
        self._has_history = bool(self._hist_tiles)
        ttnn.deallocate(source)
        acc_bf16 = ttnn.typecast(acc, ttnn.bfloat16)
        ttnn.deallocate(acc)
        mixed = ttnn.multiply(c, acc_bf16)
        ttnn.deallocate(c)
        ttnn.deallocate(acc_bf16)
        out = ops.linear(mixed, self.out_proj, ops.fidelity_for(self.fmt_out))
        ttnn.deallocate(mixed)
        return out

    def decode(self, h, pos, rotary, mcs, *, page_table=None):
        import ttnn

        d = self.dim
        projected = ops.rows(ops.linear(h, self.in_proj, ops.fidelity_for(self.fmt_in)), 1)
        b, c, x = (projected[..., start : start + d] for start in (0, d, 2 * d))
        ttnn.deallocate(projected)
        u = ttnn.multiply(b, x)
        ttnn.deallocate(b)
        ttnn.deallocate(x)
        acc = None
        for j, hist in enumerate(self._hist_tiles):
            hf = ttnn.typecast(hist, ttnn.float32)
            term = ttnn.multiply(hf, self.taps[j])
            ttnn.deallocate(hf)
            if acc is None:
                acc = term
            else:
                nxt = ttnn.add(acc, term)
                ttnn.deallocate(acc)
                ttnn.deallocate(term)
                acc = nxt
        uf = ttnn.typecast(u, ttnn.float32)
        last = ttnn.multiply(uf, self.taps[-1])
        ttnn.deallocate(uf)
        if acc is None:
            acc = last
        else:
            nxt = ttnn.add(acc, last)
            ttnn.deallocate(acc)
            ttnn.deallocate(last)
            acc = nxt
        if self._hist_tiles:
            for j in range(len(self._hist_tiles) - 1):
                ttnn.copy(self._hist_tiles[j + 1], self._hist_tiles[j])
            ttnn.copy(u, self._hist_tiles[-1])
            self._has_history = True
        ttnn.deallocate(u)
        acc_bf16 = ttnn.typecast(acc, ttnn.bfloat16)
        ttnn.deallocate(acc)
        mixed = ttnn.multiply(c, acc_bf16)
        ttnn.deallocate(c)
        ttnn.deallocate(acc_bf16)
        out = ops.rows(ops.linear(mixed, self.out_proj, ops.fidelity_for(self.fmt_out)), 1)
        ttnn.deallocate(mixed)
        return out


class Attention(Qwen3Layer):
    def __init__(self, model, layer, prefix):
        ex, dev, cfg = model.export, model.device, model.cfg
        self.model, self.i = model, layer

        def fmt(name):
            return ex.formats[layer, name]

        self.wqkv = self._load_qkv(prefix, fmt)
        # LFM2 names the output projection out_proj and the head norms q_layernorm, k_layernorm.
        out = "self_attn.out_proj" if cfg.lfm2 else "self_attn.o_proj"
        norms = ("q_layernorm", "k_layernorm") if cfg.lfm2 else ("q_norm", "k_norm")
        self.o_fmt = fmt(out)
        self.wo = ops.matrix(dev, ex.get(prefix + out + ".weight"), self.o_fmt)
        self.gate = None
        if cfg.gate:
            gate = "self_attn.gate_proj"
            if prefix + gate + ".weight" not in ex.weight_map:
                gate = "self_attn.g_proj"
            self.gate = ops.matrix(dev, ex.get(prefix + gate + ".weight"), fmt(gate), kernel=False)
        self.q_norm = _norm_weight(dev, ex.get(prefix + f"self_attn.{norms[0]}.weight"))
        self.k_norm = _norm_weight(dev, ex.get(prefix + f"self_attn.{norms[1]}.weight"))
        cache_args = (dev, cfg.kv_heads, cfg.head_dim, model.max_seq)
        self.kv = (
            PagedKV(*cache_args) if self.window is None else SlidingKV(*cache_args, self.window)
        )

    @property
    def window(self):
        cfg = self.model.cfg
        return cfg.window if cfg.types[self.i] == SLIDING else None

    def _project_out(self, h, joined):
        import ttnn

        if self.gate is None:
            return ops.rows(ops.linear(joined, self.wo, ops.fidelity_for(self.o_fmt)), h.shape[-2])
        g_lin = ops.linear(h, self.gate)
        gate = ttnn.sigmoid(g_lin)
        ttnn.deallocate(g_lin)
        gate_exp = ttnn.repeat_interleave(gate, self.model.cfg.head_dim, dim=-1)
        ttnn.deallocate(gate)
        scaled = ttnn.multiply(joined, gate_exp)
        ttnn.deallocate(gate_exp)
        out = ops.rows(ops.linear(scaled, self.wo, ops.fidelity_for(self.o_fmt)), h.shape[-2])
        ttnn.deallocate(scaled)
        return out

    def _head_norm(self, x, w, decode):
        import ttnn

        if not decode:
            return _norm(x, w, self.model.cfg.eps, ttnn.DRAM_MEMORY_CONFIG)
        x_mc = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
        out = _norm(x_mc, w, self.model.cfg.eps, ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(x_mc)
        return out

    def _rotate(self, x, cos, sin, decode):
        # Explicit FP32 products and sum, rounded together as in Liquid's reference.
        return _rotate(x, cos, sin)

    def prefill(self, h, n, rotary):
        import ttnn

        cfg = self.model.cfg
        qkv = self._project_qkv(h)
        q, k, v = ops.split_qkv(qkv, cfg.heads, cfg.kv_heads)
        ttnn.deallocate(qkv)
        q_rot, k_rot = self._rotate_qk(q, k, *rotary, False)
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        if self.window is None:
            self.kv.fill(k_rot, v)
        else:
            self.kv.fill(k_rot, v, n)
        a = self._sdpa(q_rot, k_rot, v)
        ttnn.deallocate(q_rot)
        ttnn.deallocate(k_rot)
        ttnn.deallocate(v)
        joined = ops.join_heads(a)
        ttnn.deallocate(a)
        out = self._project_out(h, joined)
        ttnn.deallocate(joined)
        return out

    def decode(self, h, pos, rotary, mcs, *, page_table=None):
        import ttnn

        cfg = self.model.cfg
        qkv = ops.rows(self._project_qkv(h, decode=True), 1)
        q, k, v = ops.split_qkv(qkv, cfg.heads, cfg.kv_heads, mcs["heads"])
        ttnn.deallocate(qkv)
        q_n = self._head_norm(q, self.q_norm, True)
        k_n = self._head_norm(k, self.k_norm, True)
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        q_rot = self._rotate(q_n, *rotary, True)
        k_rot = self._rotate(k_n, *rotary, True)
        ttnn.deallocate(q_n)
        ttnn.deallocate(k_n)
        q_sh = ttnn.to_memory_config(q_rot, mcs["heads"])
        k_sh = ttnn.to_memory_config(k_rot, mcs["heads"])
        ttnn.deallocate(q_rot)
        ttnn.deallocate(k_rot)
        if isinstance(pos, int):
            rel, pages = (pos, None) if self.window is None else self.kv.decode_position(pos)
            cur = ttnn.from_torch(torch.tensor([rel], dtype=torch.int32), device=self.model.device)
            own_cur = True
        else:
            cur, pages = pos, page_table
            own_cur = False
        self.kv.update(k_sh, v, cur, page_table=pages)
        ttnn.deallocate(k_sh)
        ttnn.deallocate(v)
        a = self.kv.attend(
            q_sh,
            cur,
            cfg.attention_scale,
            ops.compute_config(),
            window=self.window,
            page_table=pages,
        )
        ttnn.deallocate(q_sh)
        if own_cur:
            ttnn.deallocate(cur)
        a_sdpa = ttnn.to_memory_config(a, mcs["sdpa_out"])
        ttnn.deallocate(a)
        joined_sh = ops.join_heads(a_sdpa, cfg.heads)
        ttnn.deallocate(a_sdpa)
        joined = ops.rows(ttnn.to_memory_config(joined_sh, ttnn.DRAM_MEMORY_CONFIG), 1)
        ttnn.deallocate(joined_sh)
        out = self._project_out(h, joined)
        ttnn.deallocate(joined)
        return out


class Layer:
    def __init__(self, model, i):
        ex, dev, cfg = model.export, model.device, model.cfg
        self.kind = cfg.types[i]
        self.eps = cfg.eps
        prefix = f"{ex.prefix}layers.{i}."
        self.mixer = (ShortConv if self.kind == CONV else Attention)(model, i, prefix)
        self.operator_norm = _norm_weight(dev, ex.get(prefix + "operator_norm.weight"))
        self.ffn_norm = _norm_weight(dev, ex.get(prefix + "ffn_norm.weight"))
        self.post_operator = self.post_ffn = None
        if cfg.sandwich:
            self.post_operator = _norm_weight(dev, ex.get(prefix + "post_operator_norm.weight"))
            self.post_ffn = _norm_weight(dev, ex.get(prefix + "post_ffn_norm.weight"))
        names = [f"feed_forward.w{j}" for j in (1, 3, 2)]
        self.ffn = ops.SwiGLU(
            dev,
            *(ex.get(prefix + name + ".weight") for name in names),
            [ex.formats[i, name] for name in names],
        )

    def _run(self, x, mix, *args, record_mixer=None, **kw):
        import ttnn

        n = x.shape[-2]
        mc = ttnn.L1_MEMORY_CONFIG if n == 1 and decode_planned() and kernels.enabled() else None
        placement = {"memory_config": mc} if mc is not None else {}
        h_op = _norm(x, self.operator_norm, self.eps, mc)
        a = ops.rows(mix(h_op, *args, **kw), n)
        ttnn.deallocate(h_op)
        if record_mixer is not None:
            record_mixer(a)
        if self.post_operator is not None:
            a_post = _norm(a, self.post_operator, self.eps, mc)
            ttnn.deallocate(a)
            a = a_post
        mid = ttnn.add(x, a, **placement)
        ttnn.deallocate(a)
        h_ffn = _norm(mid, self.ffn_norm, self.eps, mc)
        # Preserve the row-parallel reduction and the BF16 boundary before each add.
        down_mc = None if getattr(self.ffn.down, "mesh_axis", None) == "row" else mc
        f = ops.rows(self.ffn(h_ffn, mc=down_mc), n)
        ttnn.deallocate(h_ffn)
        if self.post_ffn is not None:
            f_post = _norm(f, self.post_ffn, self.eps, mc)
            ttnn.deallocate(f)
            f = f_post
        out = ttnn.add(mid, f, **placement)
        ttnn.deallocate(mid)
        ttnn.deallocate(f)
        return out

    def prefill(self, x, n, rotary, *, record_mixer=None):
        return self._run(x, self.mixer.prefill, n, rotary, record_mixer=record_mixer)

    def decode(self, x, pos, rotary, mcs, *, record_mixer=None, page_table=None):
        return self._run(
            x,
            self.mixer.decode,
            pos,
            rotary,
            mcs,
            record_mixer=record_mixer,
            page_table=page_table,
        )


class Lfm3(Qwen3):
    def __init__(
        self, export, device, max_seq=1024, layers=None, head=True, trace=False, window=None
    ):
        import ttnn

        self.cfg = cfg = Config(export.text_config)
        if window is not None:
            if type(window) is not int or window < 1:
                raise ValueError("LFM3 sliding window must be a positive integer")
            cfg.window = window
        if type(max_seq) is not int or not 0 < max_seq <= cfg.max_positions or max_seq % TILE:
            raise ValueError(
                f"LFM3 max_seq must be a multiple of {TILE} within {cfg.max_positions}"
            )
        self.export, self.device, self.max_seq = export, device, max_seq
        self.trace, self._trace = trace, None
        self._trace_slide_phase = None
        ids = range(cfg.layers) if layers is None else sorted(set(layers))
        self.layers = {i: Layer(self, i) for i in ids}
        self.ropes = {
            kind: Rotary(device, cfg.head_dim, *rope)
            for kind, rope in cfg.rope.items()
            if any(layer.kind == kind for layer in self.layers.values())
        }
        if trace:
            for rope in self.ropes.values():
                rope.prepare_table(max_seq)
        self._mcs = {}
        self.mcs = self.decode_configs()
        self.head = self.khead = self.allowed = None
        self.seen = None
        if head:
            self.embedding = ttnn.as_tensor(
                export.get(export.embed_name).to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.final_norm = _norm_weight(
                device, export.get(f"{export.prefix}embedding_norm.weight")
            )
            banned = suppressed_ids(export.config)
            if banned:
                allowed = torch.ones((1, 1, 1, cfg.vocab), dtype=torch.bfloat16)
                allowed[..., list(banned)] = 0
                self.allowed = ttnn.as_tensor(
                    allowed,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            if kernels.enabled() and self.allowed is None:
                self.head, self.khead = head_for(self, export, device)
            else:
                self.head = ops.matrix(
                    device, export.get(export.head_name), export.head_format, kernel=False
                )

        if trace or kernels.enabled() or ops._is_blackhole(device):
            self._decode_plan = prepare_decode(self)

    def check_context(self, positions):
        if positions > self.max_seq:
            raise ValueError(f"{positions} LFM3 positions exceed max_seq {self.max_seq}")

    def _check_prefill(self, n, kinds):
        """Check the live allocator before creating padded prompt intermediates."""
        import ttnn

        self.check_context(n)
        cfg = self.cfg
        rows = -(-n // TILE) * TILE
        banks = info(self.device).dram_banks

        def tile_bytes(width, *, length=rows, element_bytes=2):
            row_tiles = (length + TILE - 1) // TILE
            col_tiles = (width + TILE - 1) // TILE
            bank_tiles = (row_tiles * col_tiles + banks - 1) // banks
            return bank_tiles * TILE * TILE * element_bytes

        h = tile_bytes(cfg.dim)
        rope = tile_bytes(cfg.head_dim)
        rope_rows = (rope,) * (2 * len(kinds - {CONV}))
        mlp = tile_bytes(cfg.intermediate)
        phases = [(h,)]
        if kinds:
            phases.append((h, h, h, mlp, mlp, mlp, *rope_rows))
        if CONV in kinds:
            padded = tile_bytes(cfg.dim, length=rows + cfg.taps - 1)
            phases.append(
                (h, h, 3 * h, h, h, h, padded, padded, h, 2 * h, 2 * h, 2 * h, 2 * h, *rope_rows)
            )
        if kinds - {CONV}:
            q, k = tile_bytes(cfg.heads * cfg.head_dim), tile_bytes(cfg.kv_heads * cfg.head_dim)
            phases.append(
                (
                    h,
                    h,
                    q + 2 * k,
                    q,
                    k,
                    k,
                    2 * q,
                    2 * q,
                    2 * q,
                    2 * q,
                    2 * rope,
                    2 * rope,
                    *rope_rows,
                )
            )
        if self.head is not None or getattr(self, "khead", None) is not None:
            phases.append((h, tile_bytes(cfg.vocab, length=1), tile_bytes(cfg.vocab, length=1)))
        view = ttnn.get_memory_view(self.device, ttnn.BufferType.DRAM)
        required = max(map(sum, phases))
        largest = max(map(max, phases))
        free = view.total_bytes_free_per_bank
        contiguous = view.largest_contiguous_bytes_free_per_bank
        if required > free or largest > contiguous:
            raise ValueError(
                f"LFM3 prefill of {n} positions needs {required * banks} bytes of DRAM workspace, "
                f"{free * banks} bytes available ({largest} bytes required for one buffer per bank, "
                f"{contiguous} contiguous bytes available per bank)"
            )

    def prefill_layers(self, x, n=None):
        rows = x.shape[-2]
        n = rows if n is None else n
        rotary = {kind: rope.rows(0, rows) for kind, rope in self.ropes.items()}
        for layer in self.layers.values():
            x = layer.prefill(x, n, rotary.get(layer.kind))
        return x

    @planned_decode
    def decode_layers(self, x, pos):
        rotary = {kind: rope.rows(pos, 1) for kind, rope in self.ropes.items()}
        for layer in self.layers.values():
            x = layer.decode(x, pos, rotary.get(layer.kind), self.mcs)
        return x

    def check_prefill(self, i, x, tokens, *, record_mixer=None):
        layer = self.layers[i]
        self._check_prefill(len(tokens), {layer.kind})
        rope = self.ropes.get(layer.kind)
        rotary = None if rope is None else rope.rows(0, x.shape[-2])
        return layer.prefill(x, len(tokens), rotary, record_mixer=record_mixer)

    def check_decode(self, i, x, token, p, *, record_mixer=None):
        layer = self.layers[i]
        rope = self.ropes.get(layer.kind)
        rotary = None if rope is None else rope.rows(p, 1)
        return layer.decode(x, p, rotary, self.mcs, record_mixer=record_mixer)

    def _norm_final(self, x):
        return _norm(x, self.final_norm, self.cfg.eps)

    def _top1(self, x):
        import ttnn

        if self.allowed is None:
            return super()._top1(x)
        h = self._norm_final(x)
        logits = head_logits(self, h)
        ttnn.deallocate(h)
        masked = ttnn.where(self.allowed, logits, float("-inf"))
        ttnn.deallocate(logits)
        rm = ttnn.to_layout(masked, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(masked)
        top = ttnn.argmax(rm, dim=3)
        ttnn.deallocate(rm)
        return top

    def _sliding_blocks(self):
        for layer in self.layers.values():
            if layer.kind == SLIDING:
                return layer.mixer.kv.blocks
        return None

    @staticmethod
    def _sliding_position_plan(pos, blocks):
        first = max(0, pos // BLOCK + 1 - blocks)
        rel = pos - first * BLOCK
        phase = first % blocks
        ids = [(phase + i) % blocks for i in range(blocks)]
        return rel, phase, ids

    def _decode_step_traced(self, ids, idx, full_cur, slide_cur=None, slide_table=None):
        import ttnn

        x = self.embed(ids, rows=1)
        rotary = {kind: rope.lookup(idx) for kind, rope in self.ropes.items()}
        for layer in self.layers.values():
            if layer.kind == SLIDING:
                pos_arg, pt_arg = slide_cur, slide_table
            else:
                pos_arg, pt_arg = full_cur, None
            nxt = layer.decode(x, pos_arg, rotary.get(layer.kind), self.mcs, page_table=pt_arg)
            ttnn.deallocate(x)
            x = nxt
        for cos, sin in rotary.values():
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
        top = self._top1(x)
        ttnn.deallocate(x)
        return top

    def _decode_step(self, ids, cur, idx):
        # Without page rotation, sliding and full attention share the same position.
        return self._decode_step_traced(ids, idx, cur, cur)

    @planned_decode
    def decode_traced(self, token, pos):
        """Trace-replayed greedy decode over ShortConv, full attention, and sliding attention."""
        import ttnn

        if self.khead is not None and not hasattr(self.khead, "pick_device"):
            raise NotImplementedError("--trace with --kernels: this head does not support trace")
        for rope in self.ropes.values():
            rope.prepare_table(self.max_seq)
        slide_blocks = self._sliding_blocks()
        if slide_blocks is None or slide_blocks * BLOCK >= self.max_seq:
            return super().decode_traced(token, pos)
        ids_h = self.ids([token], device=False)
        full_cur_h, idx_h = self.position(pos, device=False)
        rel, phase, page_ids = self._sliding_position_plan(pos, slide_blocks)
        slide_cur_h = ttnn.from_torch(torch.tensor([rel], dtype=torch.int32))
        if self._trace is None or phase != self._trace_slide_phase:
            slide_table_h = ttnn.from_torch(
                torch.tensor([page_ids], dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )

        if self._trace is None:
            host = [ids_h, idx_h, full_cur_h, slide_cur_h, slide_table_h]
            self._trace_in = [ttnn.to_device(h, self.device) for h in host]
            self._trace_slide_phase = phase
            top = self._decode_step_traced(*self._trace_in)
            out = self._read_top1(top)
            if self.khead is None:
                ttnn.deallocate(top)
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            self._trace_out = self._decode_step_traced(*self._trace_in)
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            self._trace = tid
            return out

        ttnn.copy_host_to_device_tensor(ids_h, self._trace_in[0])
        ttnn.copy_host_to_device_tensor(idx_h, self._trace_in[1])
        ttnn.copy_host_to_device_tensor(full_cur_h, self._trace_in[2])
        ttnn.copy_host_to_device_tensor(slide_cur_h, self._trace_in[3])
        if phase != self._trace_slide_phase:
            ttnn.copy_host_to_device_tensor(slide_table_h, self._trace_in[4])
            self._trace_slide_phase = phase
        ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
        return self._read_top1(self._trace_out)

    def release_trace(self):
        super().release_trace()
        self._trace_slide_phase = None

    def _pick(self, x, sampling, position):
        import ttnn

        if sampling is None and self.allowed is None and self.khead is not None:
            return self.greedy(x, 1)[0]
        if self.head is None:
            self.head = ops.matrix(
                self.device,
                self.export.get(self.export.head_name),
                self.export.head_format,
                kernel=False,
            )
        h = self._norm_final(x)
        logits = head_logits(self, h)
        ttnn.deallocate(h)
        if self.allowed is not None:
            masked = ttnn.where(self.allowed, logits, float("-inf"))
            ttnn.deallocate(logits)
            logits = masked
        if sampling is not None:
            from ..generate import sample_logits

            logits = sample_logits(logits, sampling, position, seen=self.seen)
        rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        top = ttnn.argmax(rm, dim=3)
        ttnn.deallocate(rm)
        out = int(ttnn.to_torch(top).reshape(-1)[0])
        ttnn.deallocate(top)
        return out

    def prefill(self, tokens, *, sampling=None):
        import ttnn

        self.release_trace()
        n = len(tokens)
        self._check_prefill(n, {layer.kind for layer in self.layers.values()})
        self.seen = None
        if sampling is not None and sampling.repetition_penalty != 1.0:
            from ..generate import mark_seen

            mask = ttnn.zeros(
                (1, 1, 1, self.cfg.vocab),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
            )
            self.seen = mark_seen(mask, tokens)
        x = self.prefill_layers(self.embed(self.ids(tokens)), n)
        row = x[..., n - 1 : n, :]
        out = self._pick(row, sampling, n - 1)
        if row is not x:
            ttnn.deallocate(row)
        ttnn.deallocate(x)
        return out

    @planned_decode
    def decode(self, token, pos, *, sampling=None):
        import ttnn

        if self.trace and sampling is None and self.seen is None:
            return self.decode_traced(token, pos)
        if self._trace is not None:
            self.release_trace()
        if self.seen is not None:
            from ..generate import mark_seen

            self.seen = mark_seen(self.seen, [token])
        x = self.decode_layers(self.embed(self.ids([token]), rows=1), pos)
        out = self._pick(x, sampling, pos)
        ttnn.deallocate(x)
        return out
