# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GR00T-N1.6-3B, GR00T-N1.5-3B, and GR00T-N1-2B Eagle-backbone VLA policies on Tensix.

Parameterized pure-TILE runner covering all three Eagle-backbone NVIDIA GR00T policies alongside
`gr00t_n17.py`:
  - `n1.6-3b` (`nvidia/GR00T-N1.6-3B`): SigLIP2-SO400M 27L + pixel_unshuffle + 2L mlp1 + Qwen3 16L
    + vlln + 32L AlternateVLDiT (4 Euler steps).
  - `n1.5-3b` (`nvidia/GR00T-N1.5-3B`): SigLIP2-SO400M 27L + 1L mlp1 + Qwen3 12L + vlln + 4L VL-SA
    + 32 future_tokens + 16L DiT (4 Euler steps).
  - `n1-2b` (`nvidia/GR00T-N1-2B`): SigLIP-SO400M 27L + pixel_shuffle + 2L mlp1 + Llama 12L
    + backbone.linear + 16L DiT (16 Euler steps).

Load-time head zero-padding (`72 -> 96` in SigLIP, `48 -> 64` in DiT) preserves exact `1/sqrt(d)`
scaling while enabling pure-TILE `nlp_create_qkv_heads` / `nlp_concat_heads` with fused QKV,
precomputed Euler AdaLN modulation, and hoisted cross-attention K/V projections.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from ..host_memory import safe_open

from .. import ops, weights

TILE = 32


def _align(n, mult=TILE):
    return ((n + mult - 1) // mult) * mult


@dataclass(frozen=True)
class Gr00tEagleSpec:
    """Architecture specification for Eagle-backbone GR00T VLA variants."""

    variant: str
    model_name: str
    upstream_repo: str
    backbone_prefix: str
    vis_layers: int
    vis_hidden: int
    vis_heads: int
    vis_head_dim: int
    vis_head_dim_pad: int
    vis_mlp: int
    vis_mlp_pad: int
    vis_patches: int
    vis_patch_dim: int
    vis_patch_dim_pad: int
    vis_patch_is_conv: bool
    vis_ln_eps: float
    pixel_shuffle_mode: str
    mlp1_kind: str
    vis_tokens: int
    lm_kind: str
    lm_layers: int
    lm_hidden: int
    lm_heads: int
    lm_kv_heads: int
    lm_head_dim: int
    lm_mlp: int
    lm_rms_eps: float
    lm_rope_theta: float
    lm_has_qk_norm: bool
    vocab_size: int
    seq_len: int
    vis_start: int
    backbone_linear_out: int | None
    use_vlln: bool
    vl_sa_layers: int
    vl_sa_heads: int
    vl_sa_head_dim: int
    future_tokens: int
    state_dim: int
    action_dim: int
    action_horizon: int
    num_steps: int
    dit_layers: int
    dit_hidden: int
    dit_heads: int
    dit_head_dim: int
    dit_head_dim_pad: int
    dit_cross_dim: int
    dit_out_dim: int
    dit_alternate_vl: bool
    sa_len: int
    sa_pad: int


VARIANT_SPECS: dict[str, Gr00tEagleSpec] = {
    "n1.6-3b": Gr00tEagleSpec(
        variant="n1.6-3b",
        model_name="GR00T-N1.6-3B",
        upstream_repo="nvidia/GR00T-N1.6-3B",
        backbone_prefix="backbone.model.",
        vis_layers=27,
        vis_hidden=1152,
        vis_heads=16,
        vis_head_dim=72,
        vis_head_dim_pad=96,
        vis_mlp=4304,
        vis_mlp_pad=4352,
        vis_patches=256,
        vis_patch_dim=588,
        vis_patch_dim_pad=608,
        vis_patch_is_conv=False,
        vis_ln_eps=1e-6,
        pixel_shuffle_mode="pixel_unshuffle",
        mlp1_kind="ln_lin_gelu_lin",
        vis_tokens=64,
        lm_kind="qwen3",
        lm_layers=16,
        lm_hidden=2048,
        lm_heads=16,
        lm_kv_heads=8,
        lm_head_dim=128,
        lm_mlp=6144,
        lm_rms_eps=1e-6,
        lm_rope_theta=1_000_000.0,
        lm_has_qk_norm=True,
        vocab_size=151680,
        seq_len=96,
        vis_start=16,
        backbone_linear_out=None,
        use_vlln=True,
        vl_sa_layers=0,
        vl_sa_heads=32,
        vl_sa_head_dim=64,
        future_tokens=0,
        state_dim=128,
        action_dim=128,
        action_horizon=50,
        num_steps=4,
        dit_layers=32,
        dit_hidden=1536,
        dit_heads=32,
        dit_head_dim=48,
        dit_head_dim_pad=64,
        dit_cross_dim=2048,
        dit_out_dim=1024,
        dit_alternate_vl=True,
        sa_len=51,
        sa_pad=64,
    ),
    "n1.5-3b": Gr00tEagleSpec(
        variant="n1.5-3b",
        model_name="GR00T-N1.5-3B",
        upstream_repo="nvidia/GR00T-N1.5-3B",
        backbone_prefix="backbone.eagle_model.",
        vis_layers=27,
        vis_hidden=1152,
        vis_heads=16,
        vis_head_dim=72,
        vis_head_dim_pad=96,
        vis_mlp=4304,
        vis_mlp_pad=4352,
        vis_patches=256,
        vis_patch_dim=588,
        vis_patch_dim_pad=608,
        vis_patch_is_conv=True,
        vis_ln_eps=1e-6,
        pixel_shuffle_mode="none",
        mlp1_kind="lin",
        vis_tokens=256,
        lm_kind="qwen3",
        lm_layers=12,
        lm_hidden=2048,
        lm_heads=16,
        lm_kv_heads=8,
        lm_head_dim=128,
        lm_mlp=6144,
        lm_rms_eps=1e-6,
        lm_rope_theta=1_000_000.0,
        lm_has_qk_norm=True,
        vocab_size=151680,
        seq_len=288,
        vis_start=16,
        backbone_linear_out=None,
        use_vlln=True,
        vl_sa_layers=4,
        vl_sa_heads=32,
        vl_sa_head_dim=64,
        future_tokens=32,
        state_dim=64,
        action_dim=32,
        action_horizon=16,
        num_steps=4,
        dit_layers=16,
        dit_hidden=1536,
        dit_heads=32,
        dit_head_dim=48,
        dit_head_dim_pad=64,
        dit_cross_dim=2048,
        dit_out_dim=1024,
        dit_alternate_vl=False,
        sa_len=49,
        sa_pad=64,
    ),
    "n1-2b": Gr00tEagleSpec(
        variant="n1-2b",
        model_name="GR00T-N1-2B",
        upstream_repo="nvidia/GR00T-N1-2B",
        backbone_prefix="backbone.model.",
        vis_layers=27,
        vis_hidden=1152,
        vis_heads=16,
        vis_head_dim=72,
        vis_head_dim_pad=96,
        vis_mlp=4304,
        vis_mlp_pad=4352,
        vis_patches=256,
        vis_patch_dim=588,
        vis_patch_dim_pad=608,
        vis_patch_is_conv=True,
        vis_ln_eps=1e-6,
        pixel_shuffle_mode="internvl_v2",
        mlp1_kind="ln_lin_gelu_lin",
        vis_tokens=64,
        lm_kind="llama",
        lm_layers=12,
        lm_hidden=2048,
        lm_heads=32,
        lm_kv_heads=32,
        lm_head_dim=64,
        lm_mlp=8192,
        lm_rms_eps=1e-5,
        lm_rope_theta=130_000.0,
        lm_has_qk_norm=False,
        vocab_size=49164,
        seq_len=96,
        vis_start=16,
        backbone_linear_out=1536,
        use_vlln=False,
        vl_sa_layers=0,
        vl_sa_heads=32,
        vl_sa_head_dim=64,
        future_tokens=0,
        state_dim=64,
        action_dim=32,
        action_horizon=16,
        num_steps=16,
        dit_layers=16,
        dit_hidden=1536,
        dit_heads=32,
        dit_head_dim=48,
        dit_head_dim_pad=64,
        dit_cross_dim=1536,
        dit_out_dim=1024,
        dit_alternate_vl=False,
        sa_len=17,
        sa_pad=32,
    ),
}

MODEL_TYPE_TO_VARIANT = {
    "Gr00tN1d6": "n1.6-3b",
    "gr00t_n1_6": "n1.6-3b",
    "Gr00tN1d5": "n1.5-3b",
    "gr00t_n1_5": "n1.5-3b",
    "GR00T_N1": "n1-2b",
    "Gr00tN1": "n1-2b",
    "gr00t_n1": "n1-2b",
}


def resolve_spec(cfg):
    """Resolve a `Gr00tEagleSpec` from `config.json` (preset variant or explicit test overrides)."""
    variant = cfg.get("gr00t_variant") or MODEL_TYPE_TO_VARIANT.get(cfg.get("model_type"))
    if variant not in VARIANT_SPECS:
        raise ValueError(
            f"Unsupported GR00T Eagle variant {variant!r}; expected one of {sorted(VARIANT_SPECS)}"
        )
    base = VARIANT_SPECS[variant]
    overrides = cfg.get("eagle_overrides") or {}
    if not overrides:
        return base
    merged = {**base.__dict__, **overrides}
    merged["vis_head_dim_pad"] = _align(int(merged["vis_head_dim"]))
    merged["vis_mlp_pad"] = _align(int(merged["vis_mlp"]))
    merged["vis_patch_dim_pad"] = _align(int(merged["vis_patch_dim"]))
    merged["dit_head_dim_pad"] = _align(int(merged["dit_head_dim"]))
    merged["sa_pad"] = _align(int(merged["sa_len"]))
    return Gr00tEagleSpec(**merged)


def sinusoidal_timestep_embedding(t_val, dim=256, max_period=10000.0):
    """Sinusoidal Euler timestep projection `[1, 1, dim]` float32 matching diffusers Timesteps."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half
    )
    args = float(t_val) * freqs
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1).reshape(1, 1, dim)


def pad_head_out_weight(w, n_heads, d_orig, d_pad):
    """Zero-pad `[n_heads * d_orig, in_dim]` projection rows along `head_dim` to `d_pad`."""
    pad = d_pad - d_orig
    if pad == 0:
        return w.contiguous()
    return F.pad(w.reshape(n_heads, d_orig, -1), (0, 0, 0, pad)).reshape(n_heads * d_pad, -1).contiguous()


def pad_head_in_weight(w, n_heads, d_orig, d_pad):
    """Zero-pad `[out_dim, n_heads * d_orig]` projection columns along `head_dim` to `d_pad`."""
    pad = d_pad - d_orig
    if pad == 0:
        return w.contiguous()
    return F.pad(w.reshape(w.shape[0], n_heads, d_orig), (0, pad)).reshape(w.shape[0], n_heads * d_pad).contiguous()


class _SafetensorsStore:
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

    def get(self, key):
        shard = self.weight_map[key]
        if shard not in self._handles:
            self._handles[shard] = safe_open(str(self.root / shard), framework="pt", device="cpu")
        tensor = self._handles[shard].get_tensor(key)
        if self.records is not None and key in self.records:
            from ..packed_export import decode

            return decode(key, tensor, self.records[key])
        return tensor


class Gr00tEagleDiT:
    """Pure-TILE Eagle-backbone GR00T DiT action head (N1.6, N1.5, N1-2B) on Wormhole / Blackhole."""

    def __init__(self, root, device, *, wfmt="bfp8", fidelity="hifi2"):
        import ttnn

        self.ttnn = ttnn
        self.device = device
        self.root = Path(root if isinstance(root, (str, Path)) else root.root)
        cfg = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        self.spec = resolve_spec(cfg)
        self.wdt = weights.dtype(wfmt)
        self.dram = ttnn.DRAM_MEMORY_CONFIG
        self.grid = device.compute_with_storage_grid_size()
        self.cg = ttnn.CoreGrid(y=self.grid.y, x=self.grid.x)
        self.kc = ops.compute_config(fidelity)
        self.kc_exact = ops.compute_config("hifi4")
        self._load(_SafetensorsStore(self.root))

    def _up(self, t, dtype=None, layout=None):
        ttnn = self.ttnn
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype or ttnn.bfloat16,
            layout=layout or ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=self.dram,
        )

    def _up_lin(self, w_out_in, dtype=None):
        dt = dtype or self.wdt
        wt = w_out_in.t().contiguous()
        src = wt.float() if dt != self.ttnn.bfloat16 else wt.bfloat16()
        return self._up(src, dtype=dt)

    def _up_bias(self, b):
        return self._up(b.float().reshape(1, 1, 1, -1).bfloat16())

    def _lin(self, x, w, b=None, kc=None):
        ttnn = self.ttnn
        return ttnn.linear(
            x,
            w,
            bias=b,
            compute_kernel_config=kc or self.kc,
            core_grid=self.cg,
            dtype=ttnn.bfloat16,
            memory_config=self.dram,
        )

    def _load(self, sf):
        ttnn, s = self.ttnn, self.spec
        ap = "action_head."

        # Precompute per-step AdaLN modulation tensors on device at load time.
        ts1_w = sf.get(ap + "model.timestep_encoder.timestep_embedder.linear_1.weight").float()
        ts1_b = sf.get(ap + "model.timestep_encoder.timestep_embedder.linear_1.bias").float()
        ts2_w = sf.get(ap + "model.timestep_encoder.timestep_embedder.linear_2.weight").float()
        ts2_b = sf.get(ap + "model.timestep_encoder.timestep_embedder.linear_2.bias").float()
        po1_w = sf.get(ap + "model.proj_out_1.weight").float()
        po1_b = sf.get(ap + "model.proj_out_1.bias").float()

        temb_silu = []
        self.out_ada = []
        for step in range(s.num_steps):
            t_val = 1000.0 * (step / float(s.num_steps))
            tp = sinusoidal_timestep_embedding(t_val, ts1_w.shape[1]).reshape(-1)
            h1 = F.silu(tp @ ts1_w.t() + ts1_b)
            ts = F.silu(h1 @ ts2_w.t() + ts2_b)
            temb_silu.append(ts)
            po1 = ts @ po1_w.t() + po1_b
            self.out_ada.append(
                (
                    self._up((po1[s.dit_hidden :] + 1.0).reshape(1, 1, 1, s.dit_hidden).bfloat16()),
                    self._up(po1[: s.dit_hidden].reshape(1, 1, 1, s.dit_hidden).bfloat16()),
                )
            )

        self.proj_out_2_w = self._up_lin(sf.get(ap + "model.proj_out_2.weight"), ttnn.bfloat16)
        self.proj_out_2_b = self._up_bias(sf.get(ap + "model.proj_out_2.bias"))

        self.blocks = []
        for bi in range(s.dit_layers):
            bp = f"{ap}model.transformer_blocks.{bi}."
            ada_w = sf.get(bp + "norm1.linear.weight").float()
            ada_b = sf.get(bp + "norm1.linear.bias").float()
            ada_steps = []
            for ts in temb_silu:
                ada = ts @ ada_w.t() + ada_b
                ada_steps.append(
                    (
                        self._up((ada[: s.dit_hidden] + 1.0).reshape(1, 1, 1, s.dit_hidden).bfloat16()),
                        self._up(ada[s.dit_hidden :].reshape(1, 1, 1, s.dit_hidden).bfloat16()),
                    )
                )
            ow = pad_head_in_weight(
                sf.get(bp + "attn1.to_out.0.weight"), s.dit_heads, s.dit_head_dim, s.dit_head_dim_pad
            )
            blk = {
                "ada_steps": ada_steps,
                "o_w": self._up_lin(ow),
                "o_b": self._up_bias(sf.get(bp + "attn1.to_out.0.bias")),
                "fc1_w": self._up_lin(sf.get(bp + "ff.net.0.proj.weight")),
                "fc1_b": self._up_bias(sf.get(bp + "ff.net.0.proj.bias")),
                "fc2_w": self._up_lin(sf.get(bp + "ff.net.2.weight")),
                "fc2_b": self._up_bias(sf.get(bp + "ff.net.2.bias")),
            }
            qw = pad_head_out_weight(
                sf.get(bp + "attn1.to_q.weight"), s.dit_heads, s.dit_head_dim, s.dit_head_dim_pad
            )
            kw = pad_head_out_weight(
                sf.get(bp + "attn1.to_k.weight"), s.dit_heads, s.dit_head_dim, s.dit_head_dim_pad
            )
            vw = pad_head_out_weight(
                sf.get(bp + "attn1.to_v.weight"), s.dit_heads, s.dit_head_dim, s.dit_head_dim_pad
            )
            qb = F.pad(
                sf.get(bp + "attn1.to_q.bias").float().reshape(s.dit_heads, s.dit_head_dim),
                (0, s.dit_head_dim_pad - s.dit_head_dim),
            ).reshape(-1)
            kb = F.pad(
                sf.get(bp + "attn1.to_k.bias").float().reshape(s.dit_heads, s.dit_head_dim),
                (0, s.dit_head_dim_pad - s.dit_head_dim),
            ).reshape(-1)
            vb = F.pad(
                sf.get(bp + "attn1.to_v.bias").float().reshape(s.dit_heads, s.dit_head_dim),
                (0, s.dit_head_dim_pad - s.dit_head_dim),
            ).reshape(-1)
            if bi % 2 == 1:
                blk["qkv_w"] = self._up_lin(torch.cat([qw, kw, vw], dim=0))
                blk["qkv_b"] = self._up_bias(torch.cat([qb, kb, vb], dim=0))
            else:
                blk["q_w"] = self._up_lin(qw)
                blk["q_b"] = self._up_bias(qb)
                blk["kv_w"] = self._up_lin(torch.cat([kw, vw], dim=0))
                blk["kv_b"] = self._up_bias(torch.cat([kb, vb], dim=0))
            self.blocks.append(blk)

        sa_mask = torch.zeros((1, 1, s.sa_pad, s.sa_pad), dtype=torch.bfloat16)
        if s.sa_len < s.sa_pad:
            sa_mask[:, :, :, s.sa_len :] = -1e4
        self.sa_mask = self._up(sa_mask)

    def hoist_cross_kv(self, vl_hidden):
        """Hoist fused cross-attention `(K, V)` projections out of the Euler loop once per call."""
        ttnn, s = self.ttnn, self.spec
        vl_len = int(vl_hidden.shape[-2])
        hoisted = {}
        for bi, blk in enumerate(self.blocks):
            if bi % 2 == 0:
                kv = self._lin(vl_hidden, blk["kv_w"], blk["kv_b"])
                k = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, vl_len, s.dit_heads * s.dit_head_dim_pad])
                v = ttnn.slice(
                    kv,
                    [0, 0, 0, s.dit_heads * s.dit_head_dim_pad],
                    [1, 1, vl_len, 2 * s.dit_heads * s.dit_head_dim_pad],
                )
                kh = ttnn.permute(ttnn.reshape(k, [1, vl_len, s.dit_heads, s.dit_head_dim_pad]), (0, 2, 1, 3))
                vh = ttnn.permute(ttnn.reshape(v, [1, vl_len, s.dit_heads, s.dit_head_dim_pad]), (0, 2, 1, 3))
                hoisted[bi] = (kh, vh)
        return hoisted

    def forward_step(self, sa_tokens, hoisted_kv, step_idx):
        """Run one pure-TILE DiT Euler step on `[1, 1, sa_pad, dit_hidden]` returning `[1, 1, sa_pad, dit_out_dim]`."""
        ttnn, s = self.ttnn, self.spec
        scale = 1.0 / math.sqrt(float(s.dit_head_dim))
        x = sa_tokens
        for bi, blk in enumerate(self.blocks):
            sc_p1, sh = blk["ada_steps"][step_idx]
            h = ttnn.layer_norm(
                x, epsilon=1e-5, weight=sc_p1, bias=sh, compute_kernel_config=self.kc_exact, memory_config=self.dram
            )
            if bi % 2 == 1:
                qkv = self._lin(h, blk["qkv_w"], blk["qkv_b"])
                q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                    qkv, num_heads=s.dit_heads, num_kv_heads=s.dit_heads, transpose_k_heads=False, memory_config=self.dram
                )
                scores = ttnn.add(
                    ttnn.multiply(ttnn.matmul(q, k, transpose_b=True, compute_kernel_config=self.kc_exact), scale),
                    self.sa_mask,
                )
                att = ttnn.softmax(scores, dim=-1, numeric_stable=True, compute_kernel_config=self.kc_exact)
                a_out = ttnn.experimental.nlp_concat_heads(
                    ttnn.matmul(att, v, compute_kernel_config=self.kc_exact), memory_config=self.dram
                )
            else:
                q_lin = self._lin(h, blk["q_w"], blk["q_b"])
                q = ttnn.permute(ttnn.reshape(q_lin, [1, s.sa_pad, s.dit_heads, s.dit_head_dim_pad]), (0, 2, 1, 3))
                k, v = hoisted_kv[bi]
                scores = ttnn.multiply(ttnn.matmul(q, k, transpose_b=True, compute_kernel_config=self.kc_exact), scale)
                att = ttnn.softmax(scores, dim=-1, numeric_stable=True, compute_kernel_config=self.kc_exact)
                a_out = ttnn.experimental.nlp_concat_heads(
                    ttnn.matmul(att, v, compute_kernel_config=self.kc_exact), memory_config=self.dram
                )
            x = ttnn.add(x, self._lin(a_out, blk["o_w"], blk["o_b"]), memory_config=self.dram)
            h2 = ttnn.layer_norm(x, epsilon=1e-5, compute_kernel_config=self.kc_exact, memory_config=self.dram)
            ff = ttnn.gelu(self._lin(h2, blk["fc1_w"], blk["fc1_b"]), fast_and_approximate_mode=True)
            x = ttnn.add(x, self._lin(ff, blk["fc2_w"], blk["fc2_b"]), memory_config=self.dram)

        out_sc, out_sh = self.out_ada[step_idx]
        x_out = ttnn.layer_norm(
            x, epsilon=1e-5, weight=out_sc, bias=out_sh, compute_kernel_config=self.kc_exact, memory_config=self.dram
        )
        return self._lin(x_out, self.proj_out_2_w, self.proj_out_2_b, kc=self.kc_exact)
