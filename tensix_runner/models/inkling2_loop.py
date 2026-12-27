# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Inkling-2-Mini / TML-d24-varloop-research / Tess-4.5-26B-A3B (inkling2_loop) on Blackhole.

Implements unrolled recurrent loop execution (prelude 0..5, P passes of core 6..17, epilogue 18..23),
block attention residuals (attn_res), cross-pass messages and low-rank controllers, static and
dynamic 4-tap causal convolutions, L2-clipped Q/K/rel attention with learned relative bias, sinks
and weightless value RMSNorm, dual-softcapped bias-routed sigmoid MoE, and export.json loading
across all three upload-grid-v1 schemas (inkling, varloop, tess).
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .. import ops
from ..device import info
from ..export import ExportError
from . import inkling_ops as io
from .glm47 import height_shard
from .qwen3 import Qwen3

TILE = 32
UPLOAD_FORMATS = ("inkling-upload-grid-v1", "varloop-upload-grid-v1", "tess-upload-grid-v1")
NEG_INF_BIAS = -1e30


class Inkling2Config:
    """Validated inkling2_loop text configuration with pre-allocation topology refusals."""

    def __init__(self, cfg, *, passes=None):
        tc = cfg.get("text_config", cfg)
        mt = tc.get("model_type") or cfg.get("model_type")
        if mt not in ("inkling2_loop", "inkling2_loop_text"):
            raise ExportError(f"expected inkling2_loop config, got {mt!r}")
        self.dim = int(tc["hidden_size"])
        self.layers = int(tc["num_hidden_layers"])
        self.vocab = int(tc["vocab_size"])
        self.unpadded_vocab = int(tc.get("unpadded_vocab_size", self.vocab))
        self.eos_token_id = int(tc.get("eos_token_id", cfg.get("eos_token_id", 200006)))
        self.eps = float(tc.get("rms_norm_eps", 1e-6))
        self.softcap = float(tc.get("final_logit_softcapping", 30.0))

        self.heads = int(tc["num_attention_heads"])
        self.kv_heads = int(tc["num_key_value_heads"])
        self.head_dim = int(tc["head_dim"])
        self.d_rel = int(tc.get("d_rel", 16))
        self.rel_extent = int(tc.get("rel_extent", 1024))
        self.sliding_window = int(tc.get("sliding_window_size", 1024))
        self.sconv_kernel = int(tc.get("sconv_kernel_size", 4))
        if self.d_rel != 16:
            raise NotImplementedError(f"inkling2_loop requires d_rel=16, got {self.d_rel}")
        if self.sconv_kernel != 4:
            raise NotImplementedError(
                f"inkling2_loop requires sconv_kernel_size=4, got {self.sconv_kernel}"
            )
        self.use_value_norm_no_gamma = bool(tc.get("use_value_norm_no_gamma", True))
        self.qk_l2_clip = float(tc.get("qk_l2_clip_threshold", 16.0 * math.sqrt(2.0)))
        self.rel_l2_clip = float(tc.get("rel_l2_clip_threshold", 8.0))
        self.log_n_floor = int(tc.get("log_scaling_n_floor", 8192))
        self.log_alpha = float(tc.get("log_scaling_alpha", 0.1))

        self.local_layer_ids = frozenset(int(i) for i in tc.get("local_layer_ids", ()))
        self.global_layer_ids = frozenset(range(self.layers)) - self.local_layer_ids
        self.attn_res_block = int(tc.get("n_layers_per_attn_res_block", 6))
        self.attn_res_norm = bool(tc.get("attn_res_normalize_values", True))

        self.experts = int(tc.get("n_routed_experts", 128))
        self.top_k = int(tc.get("num_experts_per_tok", 8))
        self.shared_experts = int(tc.get("n_shared_experts", 0))
        if self.shared_experts > 0:
            raise NotImplementedError(
                f"inkling2_loop with n_shared_experts={self.shared_experts} is unsupported"
            )
        self.intermediate = int(tc.get("intermediate_size", 1152))
        self.mlp_gate_softcap = float(tc.get("mlp_gate_softcap", 4.0))
        self.mlp_up_softcap = float(tc.get("mlp_up_softcap", 25.0))
        self.route_scale = float(tc.get("route_scale", 8.0))
        self.use_gate_bias = bool(tc.get("use_gate_bias", True))

        lc = tc.get("loop_config") or {}
        self.core_start = int(lc.get("core_start", 6))
        self.core_end = int(lc.get("core_end", 18))
        self.num_passes = int(lc.get("num_passes", 3))
        self.gate_rank = int(lc.get("gate_rank", 64))
        self.is_varloop = bool(lc.get("is_varloop", False))
        self.passes = self.resolve_passes(passes)
        self.max_length = int(tc.get("model_max_length", 1048576))
        # The shared sigmoid router applies its scale to the selected weights.
        # Here the convolution taps already include route_scale.
        self.k, self.scale = self.top_k, 1.0
        if not 1 <= self.k <= self.experts <= 65535 or not 0 < self.unpadded_vocab <= self.vocab:
            raise ExportError("invalid routing or vocabulary dimensions")
        if min(self.attn_res_block, self.log_n_floor, self.sliding_window, self.rel_extent) < 1:
            raise ExportError("invalid attention geometry")
        if not 0 < self.core_start < self.core_end <= self.layers or (
            self.core_start % self.attn_res_block or self.core_end % self.attn_res_block
        ):
            raise ExportError("invalid recurrent layer range or residual block alignment")
        if not 0 < self.kv_heads <= TILE or self.heads <= 0 or self.heads % self.kv_heads:
            raise ExportError("invalid grouped-query head counts")
        if any(n <= 0 or n % TILE for n in (self.dim, self.intermediate, self.head_dim)):
            raise ExportError("hidden, expert and head widths must be positive multiples of 32")
        if not (self.attn_res_norm and self.use_value_norm_no_gamma and self.use_gate_bias):
            raise ExportError("expected normalized residuals and values and a biased router")
        if tc.get("q_bias") or tc.get("o_bias"):
            raise ExportError("expected bias-free query and output projections")
        for key in ("head_dim", "num_attention_heads", "num_key_value_heads"):
            if tc.get("swa_" + key, tc[key]) != tc[key]:
                raise ExportError(f"sliding and global {key} must match")

    def resolve_passes(self, passes):
        """Validate requested loop pass count against varloop capability and 1..5 range."""
        p = self.num_passes if passes is None else passes
        if isinstance(p, bool) or not isinstance(p, int):
            raise ValueError(f"passes must be an integer, got {p!r}")  # noqa: TRY004
        if not self.is_varloop and p != self.num_passes:
            raise ValueError(
                f"fixed-loop model requires passes={self.num_passes} (is_varloop=False), got {p}"
            )
        if not 1 <= p <= 5:
            raise NotImplementedError(f"inkling2_loop passes must be in 1..5, got {p}")
        return p

    def is_local(self, layer_idx):
        return layer_idx in self.local_layer_ids

    def is_core(self, layer_idx):
        return self.core_start <= layer_idx < self.core_end


def unroll_schedule(cfg, passes=None):
    """Unroll (layer_idx, pass_idx) applications: prelude -> P core passes -> epilogue."""
    p_count = cfg.passes if passes is None else cfg.resolve_passes(passes)
    apps = [(i, 0) for i in range(cfg.core_start)]
    for p in range(p_count):
        apps.extend((i, p) for i in range(cfg.core_start, cfg.core_end))
    apps.extend((i, 0) for i in range(cfg.core_end, cfg.layers))
    return apps


# --- Export manifest reader (export.json across inkling / varloop / tess schemas) ----------------


class InklingExport:
    """Reader for *-upload-grid-v1 export.json directories (top.safetensors + layers-NN.safetensors)."""

    def __init__(self, root):
        self.root = Path(root).expanduser()
        cfg_path = self.root / "config.json"
        exp_path = self.root / "export.json"
        if not cfg_path.is_file() or not exp_path.is_file():
            raise ExportError(f"{self.root}: inkling2_loop requires config.json and export.json")
        self.config = json.loads(cfg_path.read_text())
        self.manifest = json.loads(exp_path.read_text())
        fmt = self.manifest.get("format")
        if fmt not in UPLOAD_FORMATS:
            raise ExportError(f"{exp_path}: unsupported format {fmt!r} (expected {UPLOAD_FORMATS})")
        self.export_format = fmt
        self.files = {}
        self.tensor_precisions = {}
        self.weight_map = {}
        self._handles = {}
        for entry in self.manifest.get("files", []):
            path = entry["path"]
            self.files[path] = entry
            for name, rec in entry.get("tensors", {}).items():
                key = self._qualified_name(path, name)
                self.weight_map[key] = (path, name)
                self.tensor_precisions[key] = rec.get("precision", "bf16")

    @staticmethod
    def _qualified_name(shard_path, name):
        if shard_path == "top.safetensors":
            return name
        if shard_path.startswith("layers-") and shard_path.endswith(".safetensors"):
            idx = int(shard_path.removeprefix("layers-").removesuffix(".safetensors"))
            return f"layers.{idx}.{name}"
        return name

    @property
    def text_config(self):
        return self.config.get("text_config", self.config)

    @property
    def model_type(self):
        return self.config.get("model_type") or self.text_config.get("model_type")

    def query_placement(self):
        """Return 'top' (inkling-upload-grid-v1) or 'layer' (varloop/tess per-layer attn_q/mlp_q)."""
        if any(k.startswith("attn_res.mlp_queries.") for k in self.weight_map):
            return "top"
        return "layer"

    def attn_query_name(self, layer_idx):
        if self.query_placement() == "top":
            # Layer zero consumes the embedding directly and has no attention query.
            key = f"attn_res.attn_queries.{layer_idx - 1}"
            return key if key in self.weight_map else None
        key = f"layers.{layer_idx}.attn_q"
        return key if key in self.weight_map else None

    def mlp_query_name(self, layer_idx):
        if self.query_placement() == "top":
            return f"attn_res.mlp_queries.{layer_idx}"
        return f"layers.{layer_idx}.mlp_q"

    def _tensor(self, qualified_name):
        from safetensors import safe_open

        from ..host_memory import Shard

        if qualified_name not in self.weight_map:
            raise ExportError(f"{self.root}: missing tensor {qualified_name}")
        shard, raw_name = self.weight_map[qualified_name]
        if shard not in self._handles:
            self._handles[shard] = Shard(safe_open(str(self.root / shard), "pt"))
        return self._handles[shard], raw_name

    def get(self, qualified_name):
        handle, name = self._tensor(qualified_name)
        return handle.get_tensor(name)

    def part(self, qualified_name):
        handle, name = self._tensor(qualified_name)
        return handle.get_slice(name)

    def precision_of(self, qualified_name):
        raw = self.tensor_precisions.get(qualified_name, "bf16")
        return {"bfloat4_b": "bfp4", "bfloat8_b": "bfp8"}.get(raw, raw)

    def close(self):
        self._handles.clear()


# --- Pure PyTorch math primitives (exact behavioral reference + host tests) ----------------------


def rms_norm_no_weight(x, eps=1e-6):
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def attn_res_reduce(query, blocks, partial, eps=1e-6):
    """Block attention residual reduction: softmax(Q @ S^T / sqrt(H)) @ S.

    query: [nq, H] or [H]; blocks: list of [H] (or [B, H]) tensors; partial: [H] (or [B, H]).
    """
    q = query.float()
    squeeze = q.ndim == 1
    if squeeze:
        q = q.unsqueeze(0)
    h_dim = q.shape[-1]
    states = [b.float() for b in blocks] + [rms_norm_no_weight(partial, eps)]
    s = torch.stack(states, dim=-2)  # [..., N, H]
    scores = torch.matmul(q, s.transpose(-2, -1)) / math.sqrt(h_dim)
    weights_attn = F.softmax(scores, dim=-1)
    out = torch.matmul(weights_attn, s)
    return out.squeeze(-2) if squeeze else out


def cross_pass_messages(q_msg, prev_mid_block, prev_end_x, eps=1e-6):
    """Compute cross-pass messages from 2-row previous-pass summary [prev_mid_block, RMSNorm(prev_end_x)]."""
    s_prev = torch.stack([prev_mid_block.float(), rms_norm_no_weight(prev_end_x, eps)], dim=-2)
    h_dim = q_msg.shape[-1]
    scores = torch.matmul(q_msg.float(), s_prev.transpose(-2, -1)) / math.sqrt(h_dim)
    return torch.matmul(F.softmax(scores, dim=-1), s_prev)


def apply_loop_controller(h, m, down_w, forget_w, gain_w, eps=1e-6):
    """Low-rank cross-pass controller: (1 - tanh(forget @ z)) * h + tanh(gain @ z) * m."""
    hf, mf = h.float(), m.float()
    pair = torch.cat([rms_norm_no_weight(hf, eps), rms_norm_no_weight(mf, eps)], dim=-1)
    z = F.linear(pair, down_w.float())
    forget = torch.tanh(F.linear(z, forget_w.float()))
    gain = torch.tanh(F.linear(z, gain_w.float()))
    return (1.0 - forget) * hf + gain * mf


def fold_static_conv4(w, *, route_scale=1.0):
    """Fold causal residual (+1 on tap 3) and 1/sqrt(5) (and optional route_scale) into 4-tap conv."""
    wf = w.float().clone()
    if wf.ndim == 3 and wf.shape[1] == 1:
        wf = wf.squeeze(1)
    if wf.shape[-1] != 4:
        raise ValueError(f"expected 4-tap conv weights, got shape {tuple(w.shape)}")
    inv = 1.0 / math.sqrt(5.0)
    wf = wf * inv
    wf[:, 3] = wf[:, 3] + inv
    if route_scale != 1.0:
        wf = wf * float(route_scale)
    return wf


def run_static_conv4(x_seq, w_folded, state=None):
    """Run folded 4-tap causal depthwise conv over x_seq [T, C] with 3-token state [3, C]."""
    t_len, channels = x_seq.shape
    hist = torch.zeros(3, channels, dtype=torch.float32) if state is None else state.float().clone()
    buf = torch.cat([hist, x_seq.float()], dim=0)  # [T + 3, C]
    out = torch.zeros(t_len, channels, dtype=torch.float32)
    for t in range(t_len):
        window = buf[t : t + 4]  # oldest tap 0 .. current tap 3
        out[t] = (window * w_folded.T).sum(dim=0)
    new_state = buf[-3:].clone()
    return out, new_state


def run_dynamic_conv4(x_seq, h_seq, static_w, weight_proj, kv_heads=8, state=None):
    """Run global-layer dynamic 4-tap causal K/V conv with lag-0 residual +1/3."""
    t_len, channels = x_seq.shape
    head_dim = channels // kv_heads
    hist = torch.zeros(3, channels, dtype=torch.float32) if state is None else state.float().clone()
    buf = torch.cat([hist, x_seq.float()], dim=0)  # [T + 3, C]
    # static_w [4, C] -> [C, 4] -> [kv_heads, head_dim, 4] (lag 0 = current .. lag 3 = oldest)
    sw = static_w.float().T.reshape(kv_heads, head_dim, 4)
    out = torch.zeros(t_len, channels, dtype=torch.float32)
    for t in range(t_len):
        dyn = F.linear(h_seq[t].float(), weight_proj.float()).reshape(kv_heads, 1, 4)
        taps = (sw + dyn) / 3.0
        taps[..., 0] = taps[..., 0] + (1.0 / 3.0)
        # Lag 0 = current (t+3), lag 1 = t+2, lag 2 = t+1, lag 3 = t
        lags = torch.stack([buf[t + 3], buf[t + 2], buf[t + 1], buf[t]], dim=-1).reshape(
            kv_heads, head_dim, 4
        )
        out[t] = (lags * taps).sum(dim=-1).reshape(channels)
    new_state = buf[-3:].clone()
    return out, new_state


def l2_clip(x, threshold, eps=1e-6):
    """Per-head L2 norm clipping: x * min(1, threshold / (||x||_2 + eps))."""
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    scale = (float(threshold) / (norm + eps)).clamp(max=1.0)
    return xf * scale


def log_length_scale(pos, n_floor=8192, alpha=0.1):
    """Dynamic attention query log-length scaling for positions beyond n_floor."""
    length = max(int(pos) + 1, int(n_floor))
    return 1.0 + float(alpha) * math.log(length / float(n_floor))


def build_attention_bias(rel, sink, pos, *, sliding, window=1024, cache_len=None):
    """Build per-slot additive attention bias [heads, slots + 1] including the zero-KV sink slot.

    rel: [heads, rel_extent] (index d = backward distance d in 0..rel_extent-1)
    sink: [heads]
    """
    heads, rel_extent = rel.shape
    n_slots = window if sliding else (cache_len if cache_len is not None else pos + 1)
    # Table: [rel (rel_extent), zero (1), -1e30 (1), sink (1)]
    idx_zero = rel_extent
    idx_mask = rel_extent + 1
    idx_sink = rel_extent + 2
    table = torch.cat(
        [
            rel.float(),
            torch.zeros(heads, 1, dtype=torch.float32),
            torch.full((heads, 1), NEG_INF_BIAS, dtype=torch.float32),
            sink.float().reshape(heads, 1),
        ],
        dim=-1,
    )
    slot_indices = torch.full((n_slots + 1,), idx_mask, dtype=torch.long)
    if sliding:
        valid = min(pos + 1, window)
        for d in range(valid):
            slot = (pos - d) % window
            slot_indices[slot] = d if d < rel_extent else idx_zero
    else:
        for slot in range(min(pos + 1, n_slots)):
            d = pos - slot
            slot_indices[slot] = d if d < rel_extent else idx_zero
    slot_indices[n_slots] = idx_sink
    return table[:, slot_indices]


def sigmoid_bias_route(x, gate_w, gate_bias, top_k=8):
    """Bias-routed sigmoid top-k selection with unbiased normalized routing weights."""
    sc = torch.sigmoid(F.linear(x.float(), gate_w.float()))
    biased = sc + gate_bias.float()
    # Stable descending sort guarantees deterministic lower-ID tie-break
    _, order = torch.sort(biased, dim=-1, descending=True, stable=True)
    ids = order[..., :top_k]
    selected = sc.gather(-1, ids)
    wt = selected / (selected.sum(dim=-1, keepdim=True) + 1e-20)
    return ids, wt


def dual_softcap_swiglu(gg, uu, *, gate_cap=4.0, up_cap=25.0):
    """Dual-softcapped SwiGLU: (4*tanh(gg/4)) * sigmoid(gg) * (25*tanh(uu/25))."""
    gf, uf = gg.float(), uu.float()
    g_act = (gate_cap * torch.tanh(gf / gate_cap)) * torch.sigmoid(gf)
    u_act = up_cap * torch.tanh(uf / up_cap)
    return g_act * u_act


def final_softcap(logits, cap=30.0):
    xf = logits.float()
    return cap * torch.tanh(xf / cap)


def check_inkling_matrices(export, layers=None):
    """Yield (label, fmt, tensor_name) for quantized matrices in an *-upload-grid-v1 export.json."""
    selected = None if layers is None else set(layers)
    for key, (shard, _raw) in sorted(export.weight_map.items()):
        fmt = export.precision_of(key)
        if fmt not in ("bfp4", "bfp8"):
            continue
        if shard.startswith("layers-") and shard.endswith(".safetensors"):
            layer_idx = int(shard.removeprefix("layers-").removesuffix(".safetensors"))
            if selected is not None and layer_idx not in selected:
                continue
        elif selected is not None and key != "unembed.weight":
            continue
        yield key, fmt, key


class Inkling2Layer:
    """One copy of the physical weights, reused at each visit to this layer."""

    def __init__(self, model, i):
        ex, dev, c = model.export, model.device, model.cfg
        self.i = i
        self.local = c.is_local(i)
        p = f"layers.{i}."

        def get(name):
            return ex.get(p + name)

        def matrix(name):
            return ops.matrix(dev, get(name), ex.precision_of(p + name), kernel=False)

        def rows(w, n=1, width=c.dim):
            return io.upload(dev, w.reshape(1, 1, n, width))

        def conv(name, scale=1.0, n=1, width=c.dim):
            taps = fold_static_conv4(get(name + ".weight"), route_scale=scale)
            return tuple(rows(tap, n, width) for tap in taps.T)

        self.attn_q = None
        if i:
            name = ex.attn_query_name(i)
            if not name:
                raise ExportError(f"layer {i}: missing attention residual query")
            self.attn_q = rows(ex.get(name), 1 if self.local else 3)
        self.mlp_q = rows(ex.get(ex.mlp_query_name(i)))
        if self.local:
            self.norms = (rows(get("attn_norm.weight")),) * 3
        else:
            self.norms = tuple(rows(get(f"{role}_input_norm.weight")) for role in "qkv")
        self.mlp_norm = rows(get("mlp_norm.weight"))
        self.q = matrix("attn.wq_du.weight")
        self.o = matrix("attn.wo_ud.weight")
        self.gate = matrix("attn.gate_attn.weight")
        self.relative = matrix("attn.wr_du.weight")
        self.sink = matrix("attn.attn_sink_proj.weight")
        self.q_scale = rows(get("attn.q_l2_clip.scale"), c.heads, c.head_dim)
        self.rel_scale = rows(get("attn.rel_l2_clip.scale"), c.heads, c.d_rel)
        extent = c.sliding_window if self.local else c.rel_extent
        self.bias_bank = rows(get("attn.rel_logits_proj.proj"), c.d_rel, extent)
        self.attn_conv = conv("attn_sconv")
        self.mlp_conv = conv("mlp_sconv", c.route_scale)
        self.kv = {}
        for role in "kv":
            name = f"attn.{role}_sconv"
            if self.local:
                taps = conv(name, n=c.kv_heads, width=c.head_dim)
                dynamic = None
            else:
                # The static part is stored current-first. Fold the residual into lag zero.
                static = get(name + ".static_w").float().clone()
                static[0] += 1.0
                taps = tuple(rows(tap, c.kv_heads, c.head_dim) for tap in static.flip(0))
                dynamic = matrix(name + ".weight_proj")
            self.kv[role] = matrix(f"attn.w{role}_dv.weight"), taps, dynamic

        if c.is_core(i) and c.passes > 1:
            self.controllers = [
                tuple(
                    matrix(f"controllers.{role}.{key}_weight") for key in ("down", "forget", "gain")
                )
                for role in ("attn", "k", "v", "mlp")
            ]
            start = 2 * (i - c.core_start)
            q_m = ex.get("middle_cycle_cross_pass_queries")[start : start + 2]
            kv = ex.get("middle_cycle_cross_pass_kv_queries")[start : start + 2]
            self.message_q = rows(torch.cat([q_m[:1], kv, q_m[1:]]), 4)
        self.experts = io.Experts(dev, ex, c, p)

    def attention(self, model, inputs, cache, states, position):
        import ttnn

        c = model.cfg
        qh, kh, vh = inputs

        def kv(role, h):
            projection, taps, dynamic = self.kv[role]
            raw = io.reshape(io.linear(h, projection), (1, 1, c.kv_heads, c.head_dim))
            if dynamic is not None:
                dynamic = io.reshape(io.fp32(io.linear(h, dynamic)), (1, 1, c.kv_heads, 4))
            return io.convolve(raw, states[role], taps, dynamic)

        k = io.clipped(kv("k", kh), c.qk_l2_clip)
        v = io.rms(kv("v", vh), c.eps)

        def query(weight, scale, threshold):
            raw = io.reshape(io.fp32(io.linear(qh, weight)), tuple(scale.shape))
            return io.clipped(ttnn.multiply(raw, scale), threshold)

        q = query(self.q, self.q_scale, c.qk_l2_clip)
        rel = query(self.relative, self.rel_scale, c.rel_l2_clip)
        rel = ttnn.matmul(rel, self.bias_bank, compute_kernel_config=model.compute)
        sink = io.linear(qh, self.sink)
        context = io.attend(q, k, v, rel, sink, cache, position, model.shard, model.compute)
        gated = ttnn.multiply(context, ttnn.sigmoid(io.fp32(io.linear(qh, self.gate))))
        return io.convolve(io.linear(gated, self.o), states["attn"], self.attn_conv)

    def __call__(self, model, app, x, blocks, previous, position):
        import ttnn

        c = model.cfg
        state = model.conv_states[app]
        messages = None
        if previous is not None:
            messages = io.reduce_blocks(self.message_q, previous, model.compute)

        def norm(h, role, gamma):
            if messages is not None:
                h = io.mix_message(h, messages[role], self.controllers[role], c.eps)
            return io.bf16(io.rms(h, c.eps, gamma))

        partial = io.rms(x, c.eps)
        if self.attn_q is None:
            inputs = (x,)
        else:
            inputs = io.reduce_blocks(self.attn_q, [*blocks, partial], model.compute)
        if len(inputs) == 1 and messages is None:
            inputs = (norm(inputs[0], 0, self.norms[0]),) * 3
        else:
            if len(inputs) == 1:
                inputs = inputs * 3
            inputs = tuple(norm(h, j, self.norms[j]) for j, h in enumerate(inputs))
        out = self.attention(model, inputs, model.kv_caches[app], state, position)
        if self.i % c.attn_res_block == 0:
            blocks.append(partial)
        else:
            out = ttnn.add(x, out)
        (h,) = io.reduce_blocks(self.mlp_q, [*blocks, io.rms(out, c.eps)], model.compute)
        y = self.experts(norm(h, 3, self.mlp_norm), model)
        return ttnn.add(out, io.convolve(y, state["mlp"], self.mlp_conv))


class Inkling2Loop:
    """Streaming Inkling-2-Mini, Varloop and Tess text decoder.

    Dense projections use the runner's column split on a mesh. Routing, expert
    banks, cache rows and the residual stream are replicated on each chip.
    """

    def __init__(
        self, export, device, max_seq=2048, layers=None, head=True, trace=False, *, passes=None
    ):
        if info(device).arch == "wormhole_b0":
            raise NotImplementedError(
                "inkling2_loop weights require Blackhole; Wormhole is unsupported"
            )
        self.export = ex = getattr(export, "inkling", None) or export
        self.cfg = c = Inkling2Config(ex.config, passes=passes)
        if type(max_seq) is not int or not 0 < max_seq <= c.max_length:
            raise ValueError(f"max_seq must be in 1..{c.max_length}")
        self.device, self.max_seq, self.trace = device, max_seq, trace
        self.length = 0
        self._trace = self._trace_in = self._trace_out = None
        self.selected_layers = sorted(range(c.layers) if layers is None else set(layers))
        if not set(self.selected_layers).issubset(range(c.layers)):
            raise ValueError("layer outside the model")
        self.schedule = [app for app in unroll_schedule(c) if app[0] in self.selected_layers]
        self.slots = {
            local: TILE * math.ceil((min(max_seq, c.sliding_window) if local else max_seq) / TILE)
            for local in (False, True)
        }
        self._check_dram(head)

        import ttnn

        self.compute = ops.compute_config("hifi4", matmul=True, device=device)
        self.shard = height_shard(device, c.head_dim)
        self.up_plan = io.sparse_plan(device, 2 * c.intermediate)
        self.down_plan = io.sparse_plan(device, c.dim)
        self.sparsity = ttnn.zeros(
            (1, 1, 1, c.experts), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        )
        self.axes = {}
        for local, n in self.slots.items():
            self.axes[local] = [
                (
                    start,
                    io.upload(
                        device,
                        torch.arange(start, min(n, start + 1024), dtype=torch.float32).reshape(
                            1, 1, 1, -1
                        ),
                    ),
                )
                for start in range(0, n, 1024)
            ]
        self.layers = {i: Inkling2Layer(self, i) for i in self.selected_layers}

        def zeros(rows, width, dtype, count=1, copies=3):
            return [
                ttnn.zeros(
                    (1, count, rows, width),
                    layout=ttnn.TILE_LAYOUT,
                    dtype=dtype,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                for _ in range(copies)
            ]

        self.kv_caches, self.conv_states = {}, {}
        for app in self.schedule:
            slots = self.slots[c.is_local(app[0])]
            self.kv_caches[app] = tuple(
                zeros(slots, c.head_dim, ttnn.bfloat16, c.kv_heads, copies=2)
            )
            self.conv_states[app] = {
                "attn": zeros(1, c.dim, ttnn.float32),
                "mlp": zeros(1, c.dim, ttnn.float32),
                "k": zeros(c.kv_heads, c.head_dim, ttnn.float32),
                "v": zeros(c.kv_heads, c.head_dim, ttnn.float32),
            }
        self.head = None
        if head:
            self.embedding = ttnn.as_tensor(
                ex.get("embed.weight")[: c.unpadded_vocab].contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.embed_norm = io.upload(device, ex.get("embed_norm.weight").reshape(1, 1, 1, c.dim))
            self.final_norm = io.upload(device, ex.get("norm.weight").reshape(1, 1, 1, c.dim))
            self.output_query = io.upload(
                device, ex.get("attn_res.output_query").reshape(1, 1, 1, c.dim)
            )
            self.head = ops.matrix(
                device,
                ex.get("unembed.weight")[: c.unpadded_vocab],
                ex.precision_of("unembed.weight"),
                kernel=False,
            )

    def _check_dram(self, head):
        """Check the weights and per-visit state before staging expert banks in DRAM."""
        import ttnn

        view = ttnn.get_memory_view(self.device, ttnn.BufferType.DRAM)
        free = view.num_banks * view.total_bytes_free_per_bank
        c = self.cfg
        kv = sum(4 * self.slots[c.is_local(i)] * c.kv_heads * c.head_dim for i, _ in self.schedule)
        histories = len(self.schedule) * 3 * 2 * TILE * (c.dim + c.head_dim) * 4
        resident = 0
        if head and len(self.selected_layers) == c.layers:
            resident = int(self.export.manifest.get("packed_weight_bytes", 0))
        if free <= resident + kv + histories * (2 if self.trace else 1):
            raise MemoryError(
                f"inkling2_loop: weights and history exceed {free} free bytes per chip"
            )

    def _inputs(self, token, pos, device=True):
        """The host sends one token and scalar absolute and circular write positions."""
        import ttnn

        if not 0 <= token < self.cfg.unpadded_vocab:
            raise ValueError(f"token {token} outside the unpadded vocabulary")

        def index(n):
            return ttnn.from_torch(
                torch.tensor([n], dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device if device else None,
            )

        return Qwen3.ids(self, [token], device), index(pos), index(pos % self.cfg.sliding_window)

    def _positions(self, absolute, circular):
        import ttnn

        def scalar(t):
            return io.fp32(ttnn.to_layout(ttnn.reshape(t, (1, 1, 1, 1)), ttnn.TILE_LAYOUT))

        c = self.cfg
        pos = scalar(absolute)
        ratio = ttnn.maximum(ttnn.multiply(ttnn.add(pos, 1.0), 1.0 / c.log_n_floor), 1.0)
        scale = ttnn.add(ttnn.multiply(ttnn.log(ratio), c.log_alpha), 1.0)
        positions = {}
        for local, update in ((False, absolute), (True, circular)):
            current = scalar(update) if local else pos
            window = c.sliding_window if local else None
            extent = window or c.rel_extent
            blocks = [
                (start, io.distances(pos, current, slots, extent, c.heads, window))
                for start, slots in self.axes[local]
            ]
            positions[local] = update, blocks, None if local else scale
        return positions

    def _step(self, ids, absolute, circular, *, logits=False, cache_only=False):
        import ttnn

        c = self.cfg
        x = io.rms(Qwen3.embed(self, ids, rows=1), c.eps, self.embed_norm)
        positions = self._positions(absolute, circular)
        blocks, previous = [], None
        for app in self.schedule:
            i, p = app
            if i == c.core_start:
                if not p:
                    entry, prefix = x, blocks.copy()
                else:
                    # Discard the repeated core's entry block. The other completed
                    # core blocks and final partial block supply this pass's messages.
                    previous = [*blocks[len(prefix) + 1 :], io.rms(x, c.eps)]
                    x, blocks = entry, prefix.copy()
            layer = self.layers[i]
            x = layer(self, app, x, blocks, previous if p else None, positions[layer.local])
        if cache_only:
            return None
        (x,) = io.reduce_blocks(self.output_query, [*blocks, io.rms(x, c.eps)], self.compute)
        scores = io.softcap(io.linear(io.rms(x, c.eps, self.final_norm), self.head), c.softcap)
        if logits:
            return scores
        return ttnn.argmax(ttnn.to_layout(scores, ttnn.ROW_MAJOR_LAYOUT), dim=3)

    def _history(self):
        for states in self.conv_states.values():
            for history in states.values():
                yield from history

    def prefill(self, tokens):
        """Stream a prompt using the decode recurrence. Run the head only on its last row."""
        import ttnn

        if self.head is None or len(self.layers) != self.cfg.layers:
            raise ValueError("generation requires all layers and the head")
        if not 0 < len(tokens) <= self.max_seq:
            raise ValueError(f"prompt length must be in 1..{self.max_seq}")
        self.release_trace()
        self.length = 0
        for row in self._history():
            ttnn.copy(ttnn.zeros_like(row), row)
        for p, token in enumerate(tokens):
            top = self._step(*self._inputs(token, p), cache_only=p < len(tokens) - 1)
        result = int(ttnn.to_torch(top).reshape(-1)[0])
        self.length = len(tokens)
        return result

    def decode(self, token, pos):
        """Append exactly one token, invalidating the sequence after an interrupted step."""
        import ttnn

        if pos != self.length or not 0 < pos < self.max_seq:
            raise ValueError(f"decode position {pos}, length {self.length}, max_seq {self.max_seq}")
        inputs = self._inputs(token, pos, device=not self.trace)
        self.length = 0
        if self.trace:
            try:
                top = self._replay(inputs)
            except BaseException:
                self.release_trace()
                raise
        else:
            top = self._step(*inputs)
        result = int(ttnn.to_torch(top).reshape(-1)[0])
        self.length = pos + 1
        return result

    def _replay(self, inputs):
        import ttnn

        if self._trace is None:
            self._trace_in = [ttnn.to_device(t, self.device) for t in inputs]
            # The warm-up shifts each convolution's history. Restore it before
            # replaying the first real step. KV writes address the same slot.
            saved = [(t, ttnn.clone(t)) for t in self._history()]
            self._step(*self._trace_in)
            self._trace = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                self._trace_out = self._step(*self._trace_in)
            finally:
                ttnn.end_trace_capture(self.device, self._trace, cq_id=0)
            for row, copy in saved:
                ttnn.copy(copy, row)
        else:
            for host, persistent in zip(inputs, self._trace_in, strict=True):
                ttnn.copy_host_to_device_tensor(host, persistent)
        ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
        return self._trace_out

    def release_trace(self):
        import ttnn

        if self._trace is not None:
            ttnn.release_trace(self.device, self._trace)
        self._trace = self._trace_in = self._trace_out = None
