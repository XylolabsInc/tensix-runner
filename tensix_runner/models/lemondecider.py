# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""LemonDecider-4B-preview hybrid Gated DeltaNet + bidirectional attention classifier on Tensix.

Prefill-only decision classification architecture (zero KV cache, zero `lm_head`):
  - Hybrid stack of Gated DeltaNet layers and non-causal bidirectional full-attention layers.
  - Ignores unused `backbone.visual.*` tensors, preserves `readout.weight` ([max_options, dim]
    padded to tile width), `embed_tokens`, norms, `conv1d`, `A_log`, and `dt_bias` in BF16/FP32.
  - Keeps GDN `in_proj_a`/`in_proj_b` in BFP8 when main backbone weights run in BFP4.
  - Non-causal full attention applies tile-aligned partial split-half RoPE, explicit right-pad
    key mask (`-1e4` on padded keys `[T:T_pad]`), and sigmoid output gating.
  - Extracts the last real token hidden state (`T - 1`) and projects through `readout.weight` on
    device, returning masked option logits.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .. import ops, weights

TILE = 32


@dataclass(frozen=True)
class LemonDeciderConfig:
    """Validated LemonDecider-4B-preview configuration."""

    dim: int
    num_layers: int
    mlp_hidden: int
    vocab_size: int
    max_options: int
    eps: float
    layer_types: tuple[str, ...]
    attn_heads: int
    attn_kv_heads: int
    attn_head_dim: int
    rotary_dim: int
    rope_theta: float
    gdn_hk: int
    gdn_hv: int
    gdn_dk: int
    gdn_dv: int
    conv_kernel: int = 4
    temperature: float = 1.0

    @property
    def readout_pad(self):
        return ((self.max_options + TILE - 1) // TILE) * TILE

    @property
    def gdn_key_dim(self):
        return self.gdn_hk * self.gdn_dk

    @property
    def gdn_val_dim(self):
        return self.gdn_hv * self.gdn_dv

    @property
    def gdn_qkv_dim(self):
        return 2 * self.gdn_key_dim + self.gdn_val_dim

    @classmethod
    def from_dict(cls, cfg):
        tc = cfg.get("text_config", cfg)
        nl = int(tc["num_hidden_layers"])
        raw_types = tc.get("layer_types") or [
            "full_attention" if i % 4 == 3 else "linear_attention" for i in range(nl)
        ]
        rp = tc.get("rope_parameters") or {}
        hd = int(tc.get("head_dim", 256))
        rotary = int(
            hd * float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
        )
        return cls(
            dim=int(tc["hidden_size"]),
            num_layers=nl,
            mlp_hidden=int(tc["intermediate_size"]),
            vocab_size=int(tc.get("vocab_size", 248320)),
            max_options=int(cfg.get("max_options", 255)),
            eps=float(tc.get("rms_norm_eps", 1e-6)),
            layer_types=tuple(raw_types[:nl]),
            attn_heads=int(tc.get("num_attention_heads", 16)),
            attn_kv_heads=int(tc.get("num_key_value_heads", 4)),
            attn_head_dim=hd,
            rotary_dim=rotary,
            rope_theta=float(rp.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
            gdn_hk=int(tc.get("linear_num_key_heads", 16)),
            gdn_hv=int(tc.get("linear_num_value_heads", 32)),
            gdn_dk=int(tc.get("linear_key_head_dim", 128)),
            gdn_dv=int(tc.get("linear_value_head_dim", 128)),
            conv_kernel=int(tc.get("linear_conv_kernel_dim", 4)),
            temperature=float(cfg.get("temperature", 1.0)),
        )


def pad_to_tile(n, multiple=TILE):
    return ((n + multiple - 1) // multiple) * multiple


def build_split_half_rope(seq_len, rotary_dim=64, theta=10_000_000.0):
    """Float64-derived split-half RoPE cos/sin `[1, 1, seq_len, rotary_dim]` BF16."""
    inv = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / float(rotary_dim)))
    freqs = torch.arange(seq_len, dtype=torch.float64)[:, None] * inv[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    return (
        torch.cos(emb).bfloat16().reshape(1, 1, seq_len, rotary_dim).contiguous(),
        torch.sin(emb).bfloat16().reshape(1, 1, seq_len, rotary_dim).contiguous(),
    )


def mask_option_logits(raw_logits, option_count, temperature=1.0):
    """Mask indices `>= option_count` to `-1e9` and compute option probabilities."""
    v = torch.as_tensor(raw_logits, dtype=torch.float32).reshape(-1)
    if not 1 <= option_count <= int(v.numel()):
        raise ValueError(f"option_count={option_count} outside 1..{int(v.numel())}")
    masked = v.clone()
    masked[option_count:] = -1e9
    valid = v[:option_count]
    probs = F.softmax(valid / float(temperature), dim=-1)
    return masked, probs, int(valid.argmax().item())


class _SafeReader:
    def __init__(self, root):
        self.root = Path(root)
        idx = self.root / "model.safetensors.index.json"
        if idx.is_file():
            self.weight_map = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        else:
            sf = self.root / "model.safetensors"
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                self.weight_map = dict.fromkeys(f.keys(), "model.safetensors")
        self._handles = {}
        from ..packed_export import read_records

        self.records = read_records(self.root, self.weight_map)

    def has(self, name):
        return name in self.weight_map

    def get(self, name):
        shard = self.weight_map[name]
        if shard not in self._handles:
            self._handles[shard] = safe_open(str(self.root / shard), framework="pt", device="cpu")
        tensor = self._handles[shard].get_tensor(name).clone()
        if self.records is not None and name in self.records:
            from ..packed_export import decode

            return decode(name, tensor, self.records[name])
        return tensor


class LemonDecider:
    """Prefill-only LemonDecider-4B hybrid decision classifier on Wormhole / Blackhole (or ttsim)."""

    def __init__(self, root, device, *, num_layers=None, wfmt="bfp8", fidelity="hifi2"):
        import ttnn

        self.ttnn = ttnn
        self.device = device
        self.root = Path(root if isinstance(root, (str, Path)) else root.root)
        cfg_dict = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        self.cfg = LemonDeciderConfig.from_dict(cfg_dict)
        self.num_layers = (
            self.cfg.num_layers if num_layers is None else min(self.cfg.num_layers, num_layers)
        )
        self.wfmt = wfmt
        self.wdt = weights.dtype(wfmt)
        self.dram = ttnn.DRAM_MEMORY_CONFIG
        self.grid = device.compute_with_storage_grid_size()
        self.cg = ttnn.CoreGrid(y=self.grid.y, x=self.grid.x)
        self.kc_lin = ops.compute_config(fidelity)
        self.kc_exact = ops.compute_config("hifi4")
        self._rope_cache = {}
        self._mask_cache = {}

        sf = _SafeReader(self.root)
        self.prefix = (
            "backbone.language_model."
            if sf.has("backbone.language_model.embed_tokens.weight")
            else (
                "model.language_model."
                if sf.has("model.language_model.embed_tokens.weight")
                else "model."
            )
        )
        self._load(sf)

    def _up(self, t, dtype=None, layout=None):
        ttnn = self.ttnn
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype or ttnn.bfloat16,
            layout=layout or ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=self.dram,
        )

    def _up_lin(self, w_out_in, dtype):
        wt = w_out_in.t().contiguous()
        src = wt.float() if dtype != self.ttnn.bfloat16 else wt.bfloat16()
        return self._up(src, dtype=dtype, layout=self.ttnn.TILE_LAYOUT)

    def _up_rmsnorm(self, w_1d, *, zero_centered=True):
        wf = w_1d.float() + (1.0 if zero_centered else 0.0)
        d = int(wf.numel())
        return self._up(
            wf.bfloat16().reshape(1, 1, d // TILE, TILE),
            dtype=self.ttnn.bfloat16,
            layout=self.ttnn.ROW_MAJOR_LAYOUT,
        )

    def _load(self, sf):
        ttnn, c = self.ttnn, self.cfg
        self.embed_w = self._up(
            sf.get(self.prefix + "embed_tokens.weight").bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        self.layers = []
        for li in range(self.num_layers):
            pfx = f"{self.prefix}layers.{li}"
            ltype = c.layer_types[li]
            lw = {
                "type": ltype,
                "in_norm": self._up_rmsnorm(
                    sf.get(f"{pfx}.input_layernorm.weight"), zero_centered=True
                ),
                "post_norm": self._up_rmsnorm(
                    sf.get(f"{pfx}.post_attention_layernorm.weight"), zero_centered=True
                ),
            }
            if ltype == "linear_attention":
                lp = f"{pfx}.linear_attn"
                w_qkv = sf.get(f"{lp}.in_proj_qkv.weight")
                w_a = sf.get(f"{lp}.in_proj_a.weight")
                w_b = sf.get(f"{lp}.in_proj_b.weight")
                w_z = sf.get(f"{lp}.in_proj_z.weight")
                if self.wfmt == "bfp4":
                    lw["w_qkv"] = self._up_lin(w_qkv, self.wdt)
                    lw["w_a"] = self._up_lin(w_a, ttnn.bfloat8_b)
                    lw["w_b"] = self._up_lin(w_b, ttnn.bfloat8_b)
                    lw["w_z"] = self._up_lin(w_z, self.wdt)
                else:
                    lw["w_qkv"] = self._up_lin(w_qkv, self.wdt)
                    lw["w_a"] = self._up_lin(w_a, self.wdt)
                    lw["w_b"] = self._up_lin(w_b, self.wdt)
                    lw["w_z"] = self._up_lin(w_z, self.wdt)
                cw = sf.get(f"{lp}.conv1d.weight").bfloat16().reshape(c.gdn_qkv_dim, c.conv_kernel)
                lw["conv_taps"] = [
                    self._up(cw[:, k].reshape(1, 1, 1, c.gdn_qkv_dim)) for k in range(c.conv_kernel)
                ]
                lw["a_neg"] = self._up(
                    (-torch.exp(sf.get(f"{lp}.A_log").float())).reshape(1, 1, 1, c.gdn_hv),
                    ttnn.float32,
                )
                lw["dt_bias"] = self._up(
                    sf.get(f"{lp}.dt_bias").float().reshape(1, 1, 1, c.gdn_hv), ttnn.float32
                )
                lw["gdn_norm"] = self._up_rmsnorm(sf.get(f"{lp}.norm.weight"), zero_centered=False)
                lw["out_proj"] = self._up_lin(sf.get(f"{lp}.out_proj.weight"), self.wdt)
            else:
                ap = f"{pfx}.self_attn"
                wqg = sf.get(f"{ap}.q_proj.weight").reshape(c.attn_heads, 2, c.attn_head_dim, c.dim)
                wq = wqg[:, 0].reshape(c.attn_heads * c.attn_head_dim, c.dim).contiguous()
                wg = wqg[:, 1].reshape(c.attn_heads * c.attn_head_dim, c.dim).contiguous()
                wkv = torch.cat(
                    [sf.get(f"{ap}.k_proj.weight"), sf.get(f"{ap}.v_proj.weight")], dim=0
                ).contiguous()
                lw["q_only"] = self._up_lin(wq, self.wdt)
                lw["gate_only"] = self._up_lin(wg, self.wdt)
                lw["kv_fused"] = self._up_lin(wkv, self.wdt)
                lw["o_proj"] = self._up_lin(sf.get(f"{ap}.o_proj.weight"), self.wdt)
                lw["q_norm"] = self._up_rmsnorm(sf.get(f"{ap}.q_norm.weight"), zero_centered=True)
                lw["k_norm"] = self._up_rmsnorm(sf.get(f"{ap}.k_norm.weight"), zero_centered=True)
            lw["mlp_gate"] = self._up_lin(sf.get(f"{pfx}.mlp.gate_proj.weight"), self.wdt)
            lw["mlp_up"] = self._up_lin(sf.get(f"{pfx}.mlp.up_proj.weight"), self.wdt)
            lw["mlp_down"] = self._up_lin(sf.get(f"{pfx}.mlp.down_proj.weight"), self.wdt)
            self.layers.append(lw)

        self.final_norm = self._up_rmsnorm(sf.get(self.prefix + "norm.weight"), zero_centered=True)
        rw = sf.get("readout.weight").bfloat16()
        rw_pad = F.pad(rw, (0, 0, 0, c.readout_pad - rw.shape[0]), value=0.0).t().contiguous()
        self.readout_w = self._up(rw_pad, dtype=ttnn.bfloat16)

    def _lin(self, x, w, kc=None):
        ttnn = self.ttnn
        return ttnn.linear(
            x,
            w,
            compute_kernel_config=kc or self.kc_lin,
            core_grid=self.cg,
            dtype=ttnn.bfloat16,
            memory_config=self.dram,
        )

    def _get_rope(self, seq_pad):
        if seq_pad not in self._rope_cache:
            cos, sin = build_split_half_rope(seq_pad, self.cfg.rotary_dim, self.cfg.rope_theta)
            self._rope_cache[seq_pad] = (self._up(cos), self._up(sin))
        return self._rope_cache[seq_pad]

    def _get_bidir_mask(self, seq_real, seq_pad):
        key = (seq_real, seq_pad)
        if key not in self._mask_cache:
            m = torch.zeros((1, 1, seq_pad, seq_pad), dtype=torch.bfloat16)
            if seq_real < seq_pad:
                m[:, :, :, seq_real:] = -1e4
            self._mask_cache[key] = self._up(m)
        return self._mask_cache[key]

    def _apply_partial_rope(self, x_4d, t_cos, t_sin):
        ttnn, rd = self.ttnn, self.cfg.rotary_dim
        _, nh, tp, hd = x_4d.shape
        x_rot = ttnn.slice(x_4d, [0, 0, 0, 0], [1, nh, tp, rd], memory_config=self.dram)
        x_pass = ttnn.slice(x_4d, [0, 0, 0, rd], [1, nh, tp, hd], memory_config=self.dram)
        half = rd // 2
        x0 = ttnn.slice(x_rot, [0, 0, 0, 0], [1, nh, tp, half], memory_config=self.dram)
        x1 = ttnn.slice(x_rot, [0, 0, 0, half], [1, nh, tp, rd], memory_config=self.dram)
        x_half = ttnn.concat(
            [ttnn.neg(x1, memory_config=self.dram), x0], dim=-1, memory_config=self.dram
        )
        rot = ttnn.add(
            ttnn.multiply(x_rot, t_cos, memory_config=self.dram),
            ttnn.multiply(x_half, t_sin, memory_config=self.dram),
            memory_config=self.dram,
        )
        return ttnn.concat([rot, x_pass], dim=-1, memory_config=self.dram)

    def _l2_heads(self, x, n_heads, seq_pad):
        ttnn = self.ttnn
        d = x.shape[-1] // n_heads
        x4 = ttnn.reshape(x, (1, seq_pad, n_heads, d))
        sq = ttnn.sum(
            ttnn.multiply(x4, x4), dim=-1, keepdim=True, compute_kernel_config=self.kc_exact
        )
        inv = ttnn.rsqrt(ttnn.add(sq, 1e-6))
        return ttnn.multiply(x4, inv)

    def _run_gdn(self, h_4d, lw, seq_real, seq_pad):
        ttnn, c = self.ttnn, self.cfg
        qkv = self._lin(h_4d, lw["w_qkv"])
        z = self._lin(h_4d, lw["w_z"])
        a = ttnn.typecast(self._lin(h_4d, lw["w_a"]), ttnn.float32)
        b = ttnn.typecast(self._lin(h_4d, lw["w_b"]), ttnn.float32)
        gdec = ttnn.reshape(
            ttnn.multiply(ttnn.softplus(ttnn.add(a, lw["dt_bias"])), lw["a_neg"]),
            (1, seq_pad, c.gdn_hv),
        )
        beta = ttnn.reshape(ttnn.sigmoid(b), (1, seq_pad, c.gdn_hv))
        if seq_real < seq_pad:
            keep = torch.zeros(1, seq_pad, c.gdn_hv, dtype=torch.float32)
            keep[0, :seq_real] = 1.0
            km = self._up(keep, ttnn.float32)
            gdec, beta = ttnn.multiply(gdec, km), ttnn.multiply(beta, km)

        # Causal depthwise conv1d (k=4) + SiLU in pure TT-NN
        rm = ttnn.to_layout(qkv, ttnn.ROW_MAJOR_LAYOUT)
        pad = ttnn.zeros(
            [1, 1, c.conv_kernel - 1, c.gdn_qkv_dim],
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=self.dram,
        )
        xp = ttnn.concat([pad, rm], dim=2)
        acc = None
        for j in range(c.conv_kernel):
            sl = ttnn.to_layout(
                ttnn.slice(xp, [0, 0, j, 0], [1, 1, j + seq_pad, c.gdn_qkv_dim]), ttnn.TILE_LAYOUT
            )
            term = ttnn.multiply(sl, lw["conv_taps"][j])
            acc = term if acc is None else ttnn.add(acc, term)
        x_conv = ttnn.silu(acc)
        q = self._l2_heads(
            ttnn.slice(x_conv, [0, 0, 0, 0], [1, 1, seq_pad, c.gdn_key_dim]), c.gdn_hk, seq_pad
        )
        k = self._l2_heads(
            ttnn.slice(x_conv, [0, 0, 0, c.gdn_key_dim], [1, 1, seq_pad, 2 * c.gdn_key_dim]),
            c.gdn_hk,
            seq_pad,
        )
        v = ttnn.slice(x_conv, [0, 0, 0, 2 * c.gdn_key_dim], [1, 1, seq_pad, c.gdn_qkv_dim])
        o, _ = ttnn.transformer.chunk_gated_delta_rule(
            ttnn.reshape(q, (1, seq_pad, c.gdn_key_dim)),
            ttnn.reshape(k, (1, seq_pad, c.gdn_key_dim)),
            ttnn.reshape(v, (1, seq_pad, c.gdn_val_dim)),
            gdec,
            beta,
            chunk_size=TILE,
            output_final_state=False,
        )
        o_bf16 = ttnn.to_layout(ttnn.typecast(o, ttnn.bfloat16), ttnn.TILE_LAYOUT)
        y = ops.rms_norm(o_bf16, lw["gdn_norm"], c.eps)
        z_4d = ttnn.reshape(z, (1, seq_pad, c.gdn_hv, c.gdn_dv))
        y = ttnn.multiply(z_4d, y, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
        return self._lin(ttnn.reshape(y, (1, 1, seq_pad, c.gdn_val_dim)), lw["out_proj"])

    def _run_bidir_attn(self, h_4d, lw, seq_real, seq_pad):
        ttnn, c = self.ttnn, self.cfg
        q = self._lin(h_4d, lw["q_only"])
        gate = self._lin(h_4d, lw["gate_only"])
        kv = self._lin(h_4d, lw["kv_fused"])
        qkv = ttnn.concat([q, kv], dim=-1, memory_config=self.dram)
        q4, k4, v4 = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=c.attn_heads,
            num_kv_heads=c.attn_kv_heads,
            transpose_k_heads=False,
            memory_config=self.dram,
        )
        q4 = ops.rms_norm(q4, lw["q_norm"], c.eps)
        k4 = ops.rms_norm(k4, lw["k_norm"], c.eps)
        t_cos, t_sin = self._get_rope(seq_pad)
        q4 = self._apply_partial_rope(q4, t_cos, t_sin)
        k4 = self._apply_partial_rope(k4, t_cos, t_sin)
        mask = self._get_bidir_mask(seq_real, seq_pad)
        q_chunk = 64 if seq_pad % 64 == 0 else TILE
        k_chunk = 128 if seq_pad % 128 == 0 else (64 if seq_pad % 64 == 0 else TILE)
        sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid,
            q_chunk_size=q_chunk,
            k_chunk_size=k_chunk,
            exp_approx_mode=False,
        )
        a = ttnn.transformer.scaled_dot_product_attention(
            q4,
            k4,
            v4,
            attn_mask=mask,
            is_causal=False,
            scale=1.0 / math.sqrt(c.attn_head_dim),
            program_config=sdpa_cfg,
            compute_kernel_config=self.kc_exact,
            memory_config=self.dram,
        )
        o = ttnn.experimental.nlp_concat_heads(a, memory_config=self.dram)
        y = ttnn.multiply(gate, o, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
        return self._lin(y, lw["o_proj"])

    def forward_logits(self, input_ids):
        """Run one prefill pass over `input_ids` and return `[max_options]` float32 logits."""
        ttnn, c = self.ttnn, self.cfg
        ids = [int(v) for v in input_ids]
        seq_real = len(ids)
        if seq_real < 1:
            raise ValueError("input_ids must be non-empty")
        seq_pad = pad_to_tile(seq_real)
        padded = ids + [ids[-1]] * (seq_pad - seq_real)
        id_t = self._up(
            torch.tensor([padded], dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
        )
        x = ttnn.unsqueeze_to_4D(ttnn.embedding(id_t, self.embed_w, layout=ttnn.TILE_LAYOUT))

        for lw in self.layers:
            h = ops.rms_norm(x, lw["in_norm"], c.eps)
            if lw["type"] == "linear_attention":
                y_mix = self._run_gdn(h, lw, seq_real, seq_pad)
            else:
                y_mix = self._run_bidir_attn(h, lw, seq_real, seq_pad)
            x = ttnn.add(x, y_mix, memory_config=self.dram)

            h2 = ops.rms_norm(x, lw["post_norm"], c.eps)
            g = self._lin(h2, lw["mlp_gate"])
            u = self._lin(h2, lw["mlp_up"])
            act = ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
            x = ttnn.add(x, self._lin(act, lw["mlp_down"]), memory_config=self.dram)

        x_norm = ops.rms_norm(x, self.final_norm, c.eps)
        tile_r = ((seq_real - 1) // TILE) * TILE
        last_tile = ttnn.slice(
            x_norm, [0, 0, tile_r, 0], [1, 1, tile_r + TILE, c.dim], memory_config=self.dram
        )
        logits_tile = ttnn.linear(
            last_tile,
            self.readout_w,
            compute_kernel_config=self.kc_exact,
            core_grid=self.cg,
            dtype=ttnn.bfloat16,
            memory_config=self.dram,
        )
        row_off = (seq_real - 1) - tile_r
        out = ttnn.to_torch(logits_tile)[0, 0, row_off, : c.max_options].float().contiguous()
        return out

    def classify(self, input_ids, option_count, *, temperature=None):
        """Return `(best_option, probs, masked_logits)` for `option_count` candidate options."""
        raw = self.forward_logits(input_ids)
        masked, probs, best = mask_option_logits(
            raw, option_count, self.cfg.temperature if temperature is None else temperature
        )
        return best, probs, masked
