# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Inkling-2-Mini / TML-d24-varloop-research / Tess-4.5-26B-A3B (inkling2_loop) on one Blackhole chip.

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
            key = f"attn_res.attn_queries.{layer_idx}"
            return key if key in self.weight_map else None
        key = f"layers.{layer_idx}.attn_q"
        return key if key in self.weight_map else None

    def mlp_query_name(self, layer_idx):
        if self.query_placement() == "top":
            return f"attn_res.mlp_queries.{layer_idx}"
        return f"layers.{layer_idx}.mlp_q"

    def get(self, qualified_name):
        from ..host_memory import safe_open

        if qualified_name not in self.weight_map:
            raise ExportError(f"{self.root}: missing tensor {qualified_name}")
        shard, raw_name = self.weight_map[qualified_name]
        if shard not in self._handles:
            self._handles[shard] = safe_open(str(self.root / shard), "pt")
        return self._handles[shard].get_tensor(raw_name)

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


# --- On-device Inkling2Loop model wrapper --------------------------------------------------------


class Inkling2Layer:
    """One physical inkling2_loop layer (local sliding or global) resident on Blackhole DRAM."""

    def __init__(self, model, i):
        ex, dev, c = model.export, model.device, model.cfg
        self.model, self.i = model, i
        self.is_local = c.is_local(i)
        self.is_core = c.is_core(i)
        p = f"layers.{i}."

        def get_opt(name):
            return ex.get(name) if name in ex.weight_map else None

        def mat_opt(suffix, default_fmt="bfp8"):
            name = p + suffix
            if name not in ex.weight_map:
                return None, default_fmt
            fmt = ex.precision_of(name)
            return ops.matrix(dev, ex.get(name), fmt, kernel=False), fmt

        attn_q_name = ex.attn_query_name(i)
        mlp_q_name = ex.mlp_query_name(i)
        self.attn_q = get_opt(attn_q_name) if attn_q_name else None
        self.mlp_q = get_opt(mlp_q_name) if mlp_q_name else None
        self.wq, self.wq_fmt = mat_opt("wq_du.weight")
        self.wk, self.wk_fmt = mat_opt("wk_dv.weight")
        self.wv, self.wv_fmt = mat_opt("wv_dv.weight")
        self.wo, self.wo_fmt = mat_opt("wo_ud.weight")
        self.gate_attn, _ = mat_opt("gate_attn.weight")
        self.wr, _ = mat_opt("wr_du.weight")
        self.sink_proj, _ = mat_opt("attn_sink_proj.weight")

        attn_sc = get_opt(p + "attn_sconv.weight")
        mlp_sc = get_opt(p + "mlp_sconv.weight")
        self.attn_sconv_w = fold_static_conv4(attn_sc) if attn_sc is not None else None
        self.mlp_sconv_w = (
            fold_static_conv4(mlp_sc, route_scale=c.route_scale) if mlp_sc is not None else None
        )
        if self.is_local:
            k_sc = get_opt(p + "k_sconv.weight")
            v_sc = get_opt(p + "v_sconv.weight")
            self.k_sconv_w = fold_static_conv4(k_sc) if k_sc is not None else None
            self.v_sconv_w = fold_static_conv4(v_sc) if v_sc is not None else None
        else:
            self.k_dyn_static = get_opt(p + "k_sconv.static_w")
            self.k_dyn_proj = get_opt(p + "k_sconv.weight_proj.weight")
            self.v_dyn_static = get_opt(p + "v_sconv.static_w")
            self.v_dyn_proj = get_opt(p + "v_sconv.weight_proj.weight")

        self.controllers = {}
        if self.is_core:
            for role in ("attn", "k", "v", "mlp"):
                cp = f"{p}controllers.{role}."
                if (cp + "down_weight") in ex.weight_map:
                    self.controllers[role] = (
                        ex.get(cp + "down_weight"),
                        ex.get(cp + "forget_weight"),
                        ex.get(cp + "gain_weight"),
                    )


class Inkling2Loop:
    """Inkling-2-Mini / Varloop / Tess text decoder on one Blackhole chip."""

    def __init__(
        self, export, device, max_seq=2048, layers=None, head=True, trace=False, *, passes=None
    ):
        if trace:
            raise NotImplementedError("inkling2_loop does not support traced decode yet")
        dev_info = info(device)
        if dev_info.arch == "wormhole_b0":
            raise NotImplementedError(
                "inkling2_loop weights (~18.7 GiB) require Blackhole; Wormhole is unsupported"
            )
        self.export = getattr(export, "inkling", None) or export
        self.device = device
        self.max_seq = max_seq
        self.trace = False
        self.cfg = c = Inkling2Config(self.export.config, passes=passes)
        self.schedule = unroll_schedule(c, passes=c.passes)
        self._check_dram()
        self.selected_layers = sorted(range(c.layers) if layers is None else layers)
        self.layers = {}
        if hasattr(self.export, "weight_map"):
            for i in self.selected_layers:
                if any(k.startswith(f"layers.{i}.") for k in self.export.weight_map):
                    self.layers[i] = Inkling2Layer(self, i)
        self.head = None
        self.embedding = None
        self.kv_caches = {}
        self.conv_states = {}
        for app in self.schedule:
            layer_idx = app[0]
            if layer_idx in self.selected_layers:
                self.kv_caches[app] = None
                self.conv_states[app] = {}
        if head:
            import ttnn

            self.embedding = ttnn.as_tensor(
                self.export.get("embed.weight").to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.embed_norm = ops.norm_weight(device, self.export.get("embed_norm.weight"))
            self.final_norm = ops.norm_weight(device, self.export.get("norm.weight"))
            self.head = ops.matrix(
                device,
                self.export.get("unembed.weight")[: c.unpadded_vocab],
                self.export.precision_of("unembed.weight"),
                kernel=False,
            )

    def _check_dram(self):
        import ttnn

        view = ttnn.get_memory_view(self.device, ttnn.BufferType.DRAM)
        free = view.num_banks * view.total_bytes_free_per_bank
        if free <= 0:
            raise MemoryError(f"inkling2_loop: no DRAM available on {info(self.device)}")
