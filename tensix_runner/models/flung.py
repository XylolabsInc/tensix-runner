# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""FLUNG-8B (FlungModel) bidirectional flow-matching Text-DiT on one Tensix chip.

Implements 34 two-stage gated AdaLN FLUX-style blocks (SwiGLU MLP, per-head Q/K RMSNorm, 1-axis
complex-pair RoPE), semi-AR 128-token block KV-cached prefill and denoising, flow-map velocity head,
and SDE backtrack + Euler jump + stable-stop sampling matching upstream modeling_flung.py and
generation_flung.py.
"""

import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .. import kernels, ops
from ..device import decode_planned, info, planned_decode, prepare_decode, worker_grid
from ..export import ExportError

TILE = 32
BLOCK_SIZE = 128
MAX_CONTEXT = 16384
SDE_GAMMA = 5.0
T_MIN = 0.01
EPS_MIN = 0.001
FLOW_RESIDUAL_SCALE = 1.0
EMPTY_THINK = "<think>\n\n</think>\n\n"
END_OF_TURN_ID = 151645
LN_EPS = 1e-6

P2_PARETO_BFP8_LAYERS = frozenset({0, 1, 4, 31, 32, 33})
DENOISE_SCHEDULES = {
    "fast": 15,
    "balanced": 32,
    "default": 64,
}


@dataclass(frozen=True)
class SamplerDefaults:
    steps: int = 64
    stable_stop: int = 4
    temperature: float = 0.3
    top_p: float = 0.9
    max_new_tokens: int = 2048
    seed: int = 1973


class FlungConfig:
    """Validated FLUNG-8B configuration with pre-allocation topology refusals."""

    def __init__(self, cfg, *, max_seq=2048):
        if cfg.get("model_type") != "flung":
            raise ExportError(f"expected model_type='flung', got {cfg.get('model_type')!r}")
        if not cfg.get("flow_map", False):
            raise NotImplementedError("FLUNG requires flow_map=True")
        if cfg.get("mlp_type", "swiglu") != "swiglu":
            raise NotImplementedError(
                f"FLUNG requires mlp_type='swiglu', got {cfg.get('mlp_type')!r}"
            )
        if cfg.get("rep_mode", "embedding") != "embedding":
            raise NotImplementedError(
                f"FLUNG requires rep_mode='embedding', got {cfg.get('rep_mode')!r}"
            )
        self.dim = int(cfg["d_model"])
        self.depth = int(cfg["depth"])
        self.heads = int(cfg["n_heads"])
        if self.heads <= 0 or self.dim % self.heads != 0:
            raise NotImplementedError(
                f"FLUNG d_model={self.dim} must be divisible by n_heads={self.heads}"
            )
        self.head_dim = self.dim // self.heads
        if self.dim % TILE != 0 or self.head_dim % TILE != 0:
            raise NotImplementedError(
                f"FLUNG requires d_model ({self.dim}) and head_dim ({self.head_dim}) multiples of 32"
            )
        if (
            isinstance(max_seq, bool)
            or not isinstance(max_seq, int)
            or not 0 < max_seq <= MAX_CONTEXT
        ):
            raise NotImplementedError(
                f"FLUNG context length {max_seq!r} must be in 1..{MAX_CONTEXT}"
            )
        self.vocab = int(cfg["vocab_size"])
        self.embed_rep_dim = int(cfg.get("embed_rep_dim", self.dim))
        self.embed_scale = float(cfg.get("embed_scale", 1.2))
        self.rope_theta = float(cfg.get("rope_theta", 10000.0))
        self.time_embed_dim = int(cfg.get("time_embed_dim", 256))
        self.swiglu_mult = float(cfg.get("swiglu_mult", 8.0 / 3.0))
        self.mlp_hidden = int(((self.swiglu_mult * self.dim + 63) // 64) * 64)
        self.linear_bias = bool(cfg.get("linear_bias", False))
        self.self_conditioning = bool(cfg.get("self_conditioning", True))
        self.flow_map = True
        self.eos_token_id = int(cfg.get("eos_token_id", 151643))
        self.pad_token_id = int(cfg.get("pad_token_id", 151643))
        gd = cfg.get("generation_defaults") or {}
        self.defaults = SamplerDefaults(
            steps=int(gd.get("steps", 64)),
            stable_stop=int(gd.get("stable_stop", 4)),
            temperature=float(gd.get("temperature", 0.3)),
            top_p=float(gd.get("top_p", 0.9)),
            max_new_tokens=int(gd.get("max_new_tokens", 2048)),
            seed=int(gd.get("seed", 1973)),
        )


def parse_flat_formats(manifest):
    """Parse quant4.json's flat 'formats' dict ('bfloat4_b' -> 'bfp4', 'bfloat8_b' -> 'bfp8')."""
    raw = manifest.get("formats")
    if not isinstance(raw, dict) or not raw:
        raise ExportError("FLUNG quant4.json requires a non-empty 'formats' map")
    mapping = {
        "bfloat4_b": "bfp4",
        "bfloat8_b": "bfp8",
        "bfp4": "bfp4",
        "bfp8": "bfp8",
        "bf16": "bf16",
    }
    out = {}
    for name, fmt in raw.items():
        if fmt not in mapping:
            raise ExportError(f"FLUNG manifest {name}: unsupported format {fmt!r}")
        out[name] = mapping[fmt]
    return out


# --- Pure PyTorch math primitives (matching modeling_flung.py / generation_flung.py) -------------


def paired_rope_cos_sin(positions, head_dim, theta=10000.0):
    """1-axis complex-pair RoPE cos/sin tables [..., head_dim // 2] in float32."""
    scale = torch.arange(0, head_dim, 2, dtype=torch.float64, device=positions.device) / head_dim
    omega = 1.0 / (theta**scale)
    angles = positions.to(torch.float64).unsqueeze(-1) * omega
    return angles.cos().float(), angles.sin().float()


def apply_paired_rope_torch(q, k, positions, theta=10000.0):
    """Apply paired (2j, 2j+1) complex rotation matching modeling_flung.apply_rope."""
    head_dim = q.shape[-1]
    cos, sin = paired_rope_cos_sin(positions, head_dim, theta)
    # Broadcast [B, 1, L, head_dim // 2]
    while cos.ndim < q.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

    def rot(x):
        xf = x.float()
        even, odd = xf[..., 0::2], xf[..., 1::2]
        out_even = even * cos - odd * sin
        out_odd = even * sin + odd * cos
        return torch.stack((out_even, out_odd), dim=-1).reshape_as(xf).to(x.dtype)

    return rot(q), rot(k)


def gated_activation_torch(x):
    """FLUNG GatedActivation('silu'): SiLU(first_half) * second_half."""
    x1, x2 = x.chunk(2, dim=-1)
    return F.silu(x1) * x2


def sinusoidal_time_embedding_torch(t, dim=256):
    """Sinusoidal timestep embedding matching modeling_flung.sinusoidal_time_embedding."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float().unsqueeze(-1) * freqs
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def prompt_pad_offset(prompt_len, block_size=BLOCK_SIZE):
    """Left offset aligning the reply start onto the 128-token semi-AR block grid."""
    return (-prompt_len) % block_size


def block_causal_mask(seq_len, block_size=BLOCK_SIZE):
    """Boolean [seq_len, seq_len] semi-AR mask: bidirectional within each block, causal across blocks."""
    blocks = torch.arange(seq_len) // block_size
    return blocks[:, None] >= blocks[None, :]


def resolve_denoise_steps(steps):
    """Resolve an integer step count or named denoising schedule ('fast'=15, 'balanced'=32, 'default'=64)."""
    if isinstance(steps, str):
        key = steps.strip().lower()
        if key not in DENOISE_SCHEDULES:
            raise ValueError(
                f"unknown FLUNG schedule {steps!r}; choose from {', '.join(DENOISE_SCHEDULES)} or an int >= 2"
            )
        return DENOISE_SCHEDULES[key]
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
        raise ValueError(f"steps must be an int >= 2 or schedule name, got {steps!r}")
    return steps


def time_grid(steps):
    """steps + 1 linear noise levels from t=1.0 down to T_MIN=0.01."""
    steps = resolve_denoise_steps(steps)
    return torch.linspace(1.0, T_MIN, steps + 1, dtype=torch.float32)


def sde_schedule(steps=64):
    """Return [(0.0, None), (s_0, t_next_0), ...] of length steps + 1 with SDE backtrack effective times."""
    ts = time_grid(steps)
    pairs = [(0.0, None)]
    for i in range(len(ts) - 1):
        t = float(ts[i])
        t_next = float(ts[i + 1])
        if t > EPS_MIN:
            a = min(1.0, max(0.0, 1.0 - SDE_GAMMA * max(0.0, t - t_next)))
            t = 1.0 - a * (1.0 - t)
        pairs.append((t, t_next))
    return pairs


def build_sde_coeff_table(steps, dim):
    """Build [steps, 4 * dim] BF16 table packing [a | std | t_next | 1 - t_next] per denoising step."""
    ts = time_grid(steps)
    n = len(ts) - 1
    tbl = torch.empty((n, 4 * dim), dtype=torch.bfloat16)
    for i in range(n):
        t_val = float(ts[i])
        t_next = float(ts[i + 1])
        if t_val > EPS_MIN:
            a = min(1.0, max(0.0, 1.0 - SDE_GAMMA * max(0.0, t_val - t_next)))
            s = 1.0 - a * (1.0 - t_val)
            std = math.sqrt(max(0.0, s * s - (a * t_val) ** 2))
        else:
            a = 1.0
            std = 0.0
        tbl[i, 0 * dim : 1 * dim].fill_(a)
        tbl[i, 1 * dim : 2 * dim].fill_(std)
        tbl[i, 2 * dim : 3 * dim].fill_(t_next)
        tbl[i, 3 * dim : 4 * dim].fill_(1.0 - t_next)
    return tbl.contiguous()


def is_p2_pareto_formats(formats, *, depth=34, bfp8_mlp_layers=P2_PARETO_BFP8_LAYERS):
    """Return True when formats uses P2-Pareto hybrid precision (BFP8 attn + sensitive MLPs, BFP4 remaining MLPs)."""
    has_bfp4_mlp = False
    for i in range(depth):
        qkv = formats.get(f"blocks.{i}.attn.qkv.weight")
        proj = formats.get(f"blocks.{i}.attn.proj.weight")
        m0 = formats.get(f"blocks.{i}.mlp.0.weight")
        m2 = formats.get(f"blocks.{i}.mlp.2.weight")
        if qkv is None and m0 is None:
            continue
        if qkv not in (None, "bfp8") or proj not in (None, "bfp8"):
            return False
        want_mlp = "bfp8" if i in bfp8_mlp_layers else "bfp4"
        if m0 not in (None, want_mlp) or m2 not in (None, want_mlp):
            return False
        if want_mlp == "bfp4" and (m0 == "bfp4" or m2 == "bfp4"):
            has_bfp4_mlp = True
    return has_bfp4_mlp


def sde_backtrack_step(x, t, t_next, z, *, gamma=SDE_GAMMA):
    """Re-noise x_t to s = 1 - a(1 - t) with a = clip(1 - gamma * (t - t_next), 0, 1)."""
    tf, tnf = float(t), float(t_next)
    a = min(1.0, max(0.0, 1.0 - gamma * max(0.0, tf - tnf)))
    s = 1.0 - a * (1.0 - tf)
    std = math.sqrt(max(0.0, s * s - (a * tf) ** 2))
    return a * x + std * z, s


def top_p_filter(logits, top_p):
    """Keep the smallest top-ranked token set whose cumulative probability reaches top_p."""
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
    drop = sorted_logits.softmax(dim=-1).cumsum(dim=-1) > top_p
    drop[..., 1:] = drop[..., :-1].clone()
    drop[..., 0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, sorted_idx, drop)
    return logits.masked_fill(mask, float("-inf"))


def sample_block_deterministic(
    step_fn,
    clean_est_fn,
    shape,
    noise_tensors,
    *,
    steps=64,
    stable_stop=4,
):
    """Deterministic semi-AR block denoiser matching generation_flung.sample_block.

    `noise_tensors` supplies [init_noise, (backtrack_noise_0, fresh_noise_0), ...] so host tests
    can verify bit-for-bit agreement with generation_flung.py given fixed Gaussian draws.
    Returns (committed_ids, forwards_used).
    """
    ts = time_grid(steps)
    noise_iter = iter(noise_tensors)
    x = next(noise_iter).float()
    if tuple(x.shape) != tuple(shape):
        raise ValueError(f"init noise shape {tuple(x.shape)} != expected {tuple(shape)}")
    hint = torch.zeros_like(x)
    prev_ids, unchanged = None, 0
    for i in range(steps):
        t = float(ts[i])
        t_next = float(ts[i + 1])
        if t > EPS_MIN:
            x, t = sde_backtrack_step(x, t, t_next, next(noise_iter).float())
        logits, r = step_fn(x, t, t_next, hint)
        ids = logits.argmax(dim=-1)
        if prev_ids is not None:
            unchanged = unchanged + 1 if bool((ids == prev_ids).all()) else 0
        if i == steps - 1:
            return ids, steps
        prev_ids = ids
        x0 = hint = clean_est_fn(logits)
        if t_next > EPS_MIN:
            x = (1.0 - t_next) * x0 + t_next * next(noise_iter).float()
        else:
            x = x + ((x - x0) / max(t, EPS_MIN) + FLOW_RESIDUAL_SCALE * r.float()) * (t_next - t)
        if stable_stop and unchanged >= stable_stop:
            return ids, i + 1
    raise AssertionError("unreachable")


def strip_empty_think(text):
    """Strip empty think blocks (<think>\n\n</think>\n\n) as generation_flung.py does."""
    return text.replace(EMPTY_THINK, "")


# --- On-device Flung runner ----------------------------------------------------------------------


class FlungBlockDevice:
    """One two-stage gated AdaLN FLUX block on a Tensix device."""

    def __init__(self, model, i):
        ex, dev = model.export, model.device
        self.model, self.i = model, i
        p = f"blocks.{i}."
        fmts = model.tensor_formats

        use_fast = (
            os.environ.get("TENSIX_FLUNG_FAST_LINEAR", "0") == "1"
            and kernels.fast_linear_mod() is not None
        )

        def mat(suffix, *, allow_fast=True):
            name = p + suffix + ".weight"
            fmt = fmts.get(name, "bf16")
            return ops.matrix(dev, ex.get(name), fmt, kernel=(use_fast and allow_fast)), fmt

        self.mod1, self.mod1_fmt = mat("mod1.lin", allow_fast=False)
        self.mod2, self.mod2_fmt = mat("mod2.lin", allow_fast=False)
        self.qkv, self.qkv_fmt = mat("attn.qkv")
        self.proj, self.proj_fmt = mat("attn.proj")
        mlp0_name = p + "mlp.0.weight"
        self.mlp0_fmt = fmts.get(mlp0_name, "bf16")
        mlp0_w = ex.get(mlp0_name)
        mid = model.cfg.mlp_hidden
        if (
            use_fast
            and mlp0_w.shape[0] == 2 * mid
            and mid % TILE == 0
            and mlp0_w.shape[1] % TILE == 0
        ):
            self.mlp0_glu = kernels.Weight.glu_fused(dev, mlp0_w[:mid], mlp0_w[mid:], self.mlp0_fmt)
            self.mlp0 = None
        else:
            self.mlp0_glu = None
            self.mlp0 = ops.matrix(dev, mlp0_w, self.mlp0_fmt, kernel=use_fast)
        self.mlp2, self.mlp2_fmt = mat("mlp.2")
        self.q_norm = ops.norm_weight(dev, ex.get(p + "attn.norm.query_norm.scale"))
        self.k_norm = ops.norm_weight(dev, ex.get(p + "attn.norm.key_norm.scale"))

    def _ln_mod(self, x, scale_p1, shift, mc):
        import ttnn

        if int(scale_p1.shape[-2]) == 1 and int(shift.shape[-2]) == 1:
            return ttnn.layer_norm(
                x,
                epsilon=LN_EPS,
                weight=scale_p1,
                bias=shift,
                compute_kernel_config=ops.compute_config("hifi4"),
                memory_config=mc,
            )
        ln = ttnn.layer_norm(
            x,
            epsilon=LN_EPS,
            compute_kernel_config=ops.compute_config("hifi4"),
            memory_config=mc,
        )
        return ttnn.add(ttnn.multiply(ln, scale_p1, memory_config=mc), shift, memory_config=mc)

    def _res_gate(self, x, y, gate, mc=None):
        import ttnn

        # Keep FLUNG residual-gate outputs in DRAM; L1 addcmul drifts tokens and slows decode on Blackhole.
        return ttnn.addcmul(x, y, gate, value=1.0, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _mod3(self, c_act, w, fmt):
        import ttnn

        out = ops.linear(c_act, w, ops.fidelity_for(fmt))
        d = self.model.cfg.dim
        return (
            out[..., :d],
            ttnn.add(out[..., d : 2 * d], 1.0),
            out[..., 2 * d : 3 * d],
        )

    def _sdpa_cfg(self, sq, sk):
        import ttnn

        q_chunk = 128 if (sq >= 128 and sq % 128 == 0) else 32
        k_chunk = 128 if (sk >= 128 and sk % 128 == 0) else 32
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=worker_grid(self.model.device),
            q_chunk_size=q_chunk,
            k_chunk_size=k_chunk,
            exp_approx_mode=False,
        )

    def forward(
        self,
        x,
        c_act,
        rope_tables,
        *,
        past_kv=None,
        kv_work=None,
        kv_write_offset=0,
        kv_write_only=False,
        step1_tt=None,
        static_step0=False,
        return_kv=False,
    ):
        import ttnn

        heads, hd = self.model.cfg.heads, self.model.cfg.head_dim
        rows = x.shape[-2]
        mc = (
            ttnn.L1_MEMORY_CONFIG
            if decode_planned() and rows <= BLOCK_SIZE
            else ttnn.DRAM_MEMORY_CONFIG
        )
        fops = self.model._flung_ops
        if static_step0 and self.i in self.model._mod_step0:
            shift1, scale1_p1, gate1, shift2, scale2_p1, gate2 = self.model._mod_step0[self.i]
        elif step1_tt is not None and fops is not None and self.i in self.model._mod_luts_rm:
            slot = self.model._mod_scratch[self.i & 1]
            fops[2](step1_tt, self.model._mod_luts_rm[self.i], slot)
            shift1, scale1_p1, gate1, shift2, scale2_p1, gate2 = slot
        else:
            shift1, scale1_p1, gate1 = self._mod3(c_act, self.mod1, self.mod1_fmt)
            shift2 = scale2_p1 = gate2 = None

        h = self._ln_mod(x, scale1_p1, shift1, mc)
        qkv = ops.linear(h, self.qkv, ops.fidelity_for(self.qkv_fmt))
        q, k, v = ops.split_qkv(qkv, heads, heads)
        q = ops.rms_norm(q, self.q_norm, LN_EPS)
        k = ops.rms_norm(k, self.k_norm, LN_EPS)
        q = self.model._apply_paired_rope_device(q, rope_tables)
        k = self.model._apply_paired_rope_device(k, rope_tables)
        cur_kv = (k, v)
        if kv_work is not None and fops is not None:
            fops[0](k, v, kv_work[0], kv_work[1], past_len=kv_write_offset)
            k_all, v_all = (k, v) if kv_write_only else kv_work
        elif past_kv is not None:
            k_all = ttnn.concat([past_kv[0], k], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            v_all = ttnn.concat([past_kv[1], v], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            k_all, v_all = k, v
        sq, sk = int(q.shape[2]), int(k_all.shape[2])
        a = ttnn.transformer.scaled_dot_product_attention(
            q,
            k_all,
            v_all,
            is_causal=False,
            scale=hd**-0.5,
            attn_mask=self.model._key_mask(sq, sk),
            compute_kernel_config=ops.compute_config("hifi4"),
            program_config=self._sdpa_cfg(sq, sk),
        )
        o = ops.join_heads(a)
        proj = ops.linear(o, self.proj, ops.fidelity_for(self.proj_fmt), mc=mc)
        x = self._res_gate(x, proj, gate1, mc)
        del proj, h
        if shift2 is None:
            shift2, scale2_p1, gate2 = self._mod3(c_act, self.mod2, self.mod2_fmt)
        h2 = self._ln_mod(x, scale2_p1, shift2, mc)
        bfp4_lofi = self.model.bfp4_lofi
        if getattr(self, "mlp0_glu", None) is not None:
            act = self.mlp0_glu.call_glu(
                h2, ops.fidelity_for(self.mlp0_fmt, bfp4_lofi=bfp4_lofi), 0, ttnn.DRAM_MEMORY_CONFIG
            )
        else:
            gu = ops.linear(h2, self.mlp0, ops.fidelity_for(self.mlp0_fmt, bfp4_lofi=bfp4_lofi))
            if (
                fops is not None
                and int(gu.shape[-2]) % TILE == 0
                and int(gu.shape[-1]) % (2 * TILE) == 0
            ):
                act = fops[1](gu)
            else:
                mid = self.model.cfg.mlp_hidden
                act = ttnn.multiply(ttnn.silu(gu[..., :mid]), gu[..., mid : 2 * mid])
        m = ops.linear(act, self.mlp2, ops.fidelity_for(self.mlp2_fmt, bfp4_lofi=bfp4_lofi), mc=mc)
        x = self._res_gate(x, m, gate2, mc)
        if rows != x.shape[-2]:
            x = ops.rows(x, rows)
        return (x, cur_kv) if return_kv else x


class Flung:
    """FLUNG-8B semi-AR flow-matching model on one Tensix chip."""

    def __init__(
        self,
        export,
        device,
        max_seq=2048,
        layers=None,
        head=True,
        trace=False,
        *,
        bfp4_lofi=None,
        use_flung_kernels=True,
    ):
        import ttnn

        self.export, self.device, self.max_seq = export, device, max_seq
        self.trace = bool(trace)
        self.cfg = c = FlungConfig(export.config, max_seq=max_seq)
        self.tensor_formats = parse_flat_formats(export.manifest)
        self.bfp4_lofi = (
            is_p2_pareto_formats(self.tensor_formats, depth=c.depth)
            if bfp4_lofi is None
            else bool(bfp4_lofi)
        )
        self._flung_ops = kernels.flung_ops() if use_flung_kernels else None
        self._check_dram()
        ids = range(c.depth) if layers is None else sorted(layers)
        self.layers = {i: FlungBlockDevice(self, i) for i in ids}
        self._mod_luts_rm = {}
        self._mod_step0 = {}
        self._mod_steps = None
        self._mod_scratch = (
            tuple(
                tuple(
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([1, 1, 1, c.dim]),
                        ttnn.bfloat16,
                        ttnn.TILE_LAYOUT,
                        device,
                        ttnn.DRAM_MEMORY_CONFIG,
                    )
                    for _ in range(6)
                )
                for _ in range(2)
            )
            if self._flung_ops is not None
            else ()
        )

        # Paired-RoPE swap indices and alternating signs on device
        hd = c.head_dim
        self._rope_swap = ttnn.as_tensor(
            (torch.arange(hd, dtype=torch.int32) ^ 1).reshape(1, 1, 1, hd),
            dtype=ttnn.uint32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._rope_sign = ttnn.as_tensor(
            torch.tensor([-1.0, 1.0] * (hd // 2), dtype=torch.float32).reshape(1, 1, 1, hd),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        use_fast = False

        # Conditioning modules
        def linear_pair(prefix, *, allow_fast=False):
            wname = prefix + ".weight"
            w = ops.matrix(
                device,
                export.get(wname),
                self.tensor_formats.get(wname, "bf16"),
                kernel=(use_fast and allow_fast),
            )
            b = (
                ttnn.as_tensor(
                    export.get(prefix + ".bias").to(torch.bfloat16).reshape(1, 1, 1, -1),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                if (prefix + ".bias") in export.weight_map
                else None
            )
            return w, b

        self.self_cond = (
            linear_pair("self_cond_proj", allow_fast=True) if c.self_conditioning else None
        )
        self.input_head = (
            linear_pair("input_head.proj", allow_fast=True)
            if "input_head.proj.weight" in export.weight_map
            else None
        )
        self.t_in = linear_pair("time_embed.mlp.in_layer")
        self.t_out = linear_pair("time_embed.mlp.out_layer")
        self.rt_in = linear_pair("ref_time_embed.mlp.in_layer")
        self.rt_out = linear_pair("ref_time_embed.mlp.out_layer")
        self.flow_head = linear_pair("flow_velocity_head", allow_fast=True)

        self.head = self.head_bias = self.embedding = self.embedding_norm_t = None
        if head:
            raw_emb = export.get("embed_table.weight")
            norm_emb = (F.normalize(raw_emb.float(), dim=-1) * c.embed_scale).to(torch.bfloat16)
            self.embedding = ttnn.as_tensor(
                norm_emb.contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.embedding_norm_t = ttnn.as_tensor(
                norm_emb.contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.head = ops.matrix(
                device, export.get("output_head.proj.weight"), "bf16", kernel=use_fast
            )
            self.head_bias = ttnn.as_tensor(
                export.get("output_head.proj.bias").to(torch.bfloat16).reshape(1, 1, 1, -1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        self._caches = None
        self._offset = 0
        self._prompt_len = 0
        self._prefix_len = 0
        self._block_buf = []
        self._rng_step = 0
        self._gen = None
        self._key_masks = {}
        self._top_p_sorts = 0  # denoising steps whose nucleus needed the full sort

        if ops._is_blackhole(device):
            self._decode_plan = prepare_decode(self, rows=BLOCK_SIZE)

    def _key_mask(self, sq, sk):
        """[1, 1, sq, sk] additive mask over the left-pad keys of the prompt, or None without padding.
        generation_flung.py caches only the prompt (its positions start at the pad offset), so no query
        may see the pad rows the device keeps on the 128-token grid. One mask per (sq, sk) is kept."""
        import ttnn

        if not self._offset:
            return None
        key = (sq, sk, self._offset)
        if key not in self._key_masks:
            for old in list(self._key_masks):
                if (
                    old[0] == sq
                ):  # one key length at a time per query length: the context only grows
                    ttnn.deallocate(self._key_masks.pop(old))
            m = torch.zeros(1, 1, sq, sk, dtype=torch.bfloat16)
            m[..., : self._offset] = float("-inf")
            self._key_masks[key] = ttnn.as_tensor(
                m,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return self._key_masks[key]

    def _check_dram(self):
        import ttnn

        view = ttnn.get_memory_view(self.device, ttnn.BufferType.DRAM)
        free = view.num_banks * view.total_bytes_free_per_bank
        if free <= 0:
            raise MemoryError(f"FLUNG-8B: no DRAM available on {info(self.device)}")

    def _mlp_embed(self, t_tensor, in_pair, out_pair):
        import ttnn

        sin_emb = sinusoidal_time_embedding_torch(t_tensor, self.cfg.time_embed_dim)
        x = ttnn.as_tensor(
            sin_emb.to(torch.bfloat16).reshape(1, 1, -1, self.cfg.time_embed_dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        h = ops.linear(x, in_pair[0])
        if in_pair[1] is not None:
            h = ttnn.add(h, in_pair[1])
        h = ttnn.silu(h)
        y = ops.linear(h, out_pair[0])
        if out_pair[1] is not None:
            y = ttnn.add(y, out_pair[1])
        return y

    def _time_cond(self, t_tensor, t_ref_tensor=None):
        import ttnn

        uniform = t_tensor.numel() > 1 and bool((t_tensor == t_tensor.reshape(-1)[0]).all())
        if uniform and (
            t_ref_tensor is None or bool((t_ref_tensor == t_ref_tensor.reshape(-1)[0]).all())
        ):
            t_tensor = t_tensor.reshape(-1)[:1]
            if t_ref_tensor is not None:
                t_ref_tensor = t_ref_tensor.reshape(-1)[:1]
        c = self._mlp_embed(t_tensor, self.t_in, self.t_out)
        if t_ref_tensor is not None:
            mask = ttnn.as_tensor(
                (t_tensor != 0).to(torch.bfloat16).reshape(1, 1, -1, 1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            c = ttnn.add(
                c, ttnn.multiply(self._mlp_embed(t_ref_tensor, self.rt_in, self.rt_out), mask)
            )
        return c

    def _rope_device_tables(self, positions):
        import ttnn

        cos, sin = paired_rope_cos_sin(positions, self.cfg.head_dim, self.cfg.rope_theta)
        cos_full = cos.repeat_interleave(2, dim=-1).reshape(1, 1, -1, self.cfg.head_dim)
        sin_full = sin.repeat_interleave(2, dim=-1).reshape(1, 1, -1, self.cfg.head_dim)
        c_dev = ttnn.as_tensor(
            cos_full,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        s_dev = ttnn.multiply(
            ttnn.as_tensor(
                sin_full,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            self._rope_sign,
        )
        return c_dev, s_dev

    def _apply_paired_rope_device(self, x, rope_tables):
        import ttnn

        cos_dev, sin_signed = rope_tables
        x32 = ttnn.typecast(x, ttnn.float32)
        idx = ttnn.expand(self._rope_swap, list(x32.shape))
        swapped = ttnn.gather(x32, 3, idx)
        rotated = ttnn.add(ttnn.multiply(x32, cos_dev), ttnn.multiply(swapped, sin_signed))
        return ttnn.typecast(rotated, ttnn.bfloat16)

    def _embed_inputs(self, x_t, self_cond):
        import ttnn

        if self.self_cond is not None:
            if self_cond is None:
                self_cond = ttnn.zeros_like(x_t)
            joined = ttnn.concat([x_t, self_cond], dim=-1)
            x_t = ops.linear(joined, self.self_cond[0])
            if self.self_cond[1] is not None:
                x_t = ttnn.add(x_t, self.self_cond[1])
        if self.input_head is not None:
            x_t = ops.linear(x_t, self.input_head[0])
            if self.input_head[1] is not None:
                x_t = ttnn.add(x_t, self.input_head[1])
        return x_t

    def clean_state_from_ids(self, token_ids):
        """Embed token IDs on device into normalized scaled embeddings [1, 1, L, D]."""
        import ttnn

        idx = ttnn.as_tensor(
            torch.as_tensor(token_ids, dtype=torch.int32).reshape(1, -1).contiguous(),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        emb = ttnn.embedding(idx, self.embedding, layout=ttnn.TILE_LAYOUT)
        return ttnn.reshape(emb, (1, 1, len(token_ids), self.cfg.embed_rep_dim))

    def _append_kv(self, caches, cur_kvs):
        import ttnn

        if caches is None:
            return dict(cur_kvs)
        merged = {}
        for i, (k, v) in cur_kvs.items():
            if i in caches and caches[i] is not None:
                pk, pv = caches[i]
                merged[i] = (
                    ttnn.concat([pk, k], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                    ttnn.concat([pv, v], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                )
            else:
                merged[i] = (k, v)
        return merged

    def prefill_prompt(self, prompt_ids):
        """Left-pad prompt onto the 128-token block grid and commit clean KV caches on device."""
        ids = list(prompt_ids)
        offset = prompt_pad_offset(len(ids), BLOCK_SIZE)
        padded = [self.cfg.pad_token_id] * offset + ids
        caches = None
        self._offset = offset  # the pad keys are masked (_key_mask) in every block below
        self._gen = None  # a new request: the next block seeds the noise stream again
        zero_t = torch.zeros(BLOCK_SIZE, dtype=torch.float32)
        for start in range(0, len(padded), BLOCK_SIZE):
            blk_ids = padded[start : start + BLOCK_SIZE]
            x0 = self.clean_state_from_ids(blk_ids)
            pos = torch.arange(start, start + BLOCK_SIZE, dtype=torch.float32)
            # generation_flung.run_clean: clean tokens at t = 0, self-conditioned on themselves
            _, cur_kvs = self.forward_block(x0, zero_t, pos, self_cond=x0, caches=caches)
            caches = self._append_kv(caches, cur_kvs)
        self._caches = caches
        self._prompt_len = len(ids)
        self._prefix_len = len(padded)
        return caches

    TOP_P_CANDIDATES = (
        256  # primary ttnn.topk width; widens to TOP_P_CANDIDATES_WIDE before full sort
    )
    TOP_P_CANDIDATES_WIDE = 2048

    @staticmethod
    def _top_p_device(scaled, top_p, candidates=TOP_P_CANDIDATES):
        """generation_flung.top_p_mask on the device: keep the smallest top-ranked set of tokens whose softmax
        mass reaches top_p (the top token always), -inf elsewhere. A token is kept when the mass ranked above it
        is at most top_p, so the threshold is the smallest kept value of each row (ties at it are kept too).
        Tries ttnn.topk over `candidates` (then TOP_P_CANDIDATES_WIDE) normalized over the whole row before
        falling back to full ttnn.sort, producing identical thresholds without the 100x sort cliff on diffuse
        rows. Returns (masked logits, whether the full sort ran)."""
        import ttnn

        if top_p >= 1.0:
            return scaled, False
        hifi4 = ops.compute_config("hifi4")
        rows = int(scaled.shape[-2])
        vocab = int(scaled.shape[-1])
        s32 = ttnn.typecast(scaled, ttnn.float32)
        tiers = [candidates]
        if Flung.TOP_P_CANDIDATES_WIDE > candidates and Flung.TOP_P_CANDIDATES_WIDE < vocab:
            tiers.append(Flung.TOP_P_CANDIDATES_WIDE)
        top = z = v32 = p = cum = None
        sorted_all = True
        for k_try in tiers:
            vals, _ = ttnn.topk(scaled, k_try, dim=-1)
            v32 = ttnn.typecast(vals, ttnn.float32)
            if top is None:
                top = ttnn.slice(v32, [0, 0, 0, 0], [1, 1, rows, 1])
                z = ttnn.sum(ttnn.exp(ttnn.subtract(s32, top)), dim=-1, keepdim=True)
            p = ttnn.divide(ttnn.exp(ttnn.subtract(v32, top)), z)
            cum = ttnn.cumsum(p, dim=-1)
            held = ttnn.slice(cum, [0, 0, 0, k_try - 1], [1, 1, rows, k_try])
            if float(ttnn.to_torch(ttnn.min(held, dim=-2, keepdim=True)).min()) >= top_p:
                sorted_all = False
                break
        if sorted_all:
            v32, _ = ttnn.sort(s32, dim=-1, descending=True)
            p = ttnn.softmax(v32, dim=-1, compute_kernel_config=hifi4)
            cum = ttnn.cumsum(p, dim=-1)
        above = ttnn.subtract(cum, p)  # the mass ranked above each candidate
        kept = ttnn.where(ttnn.le(above, float(top_p)), v32, float("inf"))
        tau = ttnn.min(kept, dim=-1, keepdim=True)
        keep = ttnn.typecast(ttnn.ge(s32, tau), scaled.dtype)
        return ttnn.where(keep, scaled, float("-inf")), sorted_all

    def _clean_estimate_device(self, logits, temperature, top_p=1.0):
        """The clean embedding estimate on the device, as generation_flung.clean_estimate:
        softmax(top_p(logits / T)) @ the normalized, scaled embedding table."""
        import ttnn

        if temperature > 0.0:
            scaled_in = ttnn.multiply(logits, float(1.0 / temperature))
            if (
                top_p < 1.0
                and self.embedding is not None
                and hasattr(ttnn, "topk")
                and hasattr(ttnn, "embedding")
                and os.environ.get("TENSIX_FLUNG_SPARSE_TOPP", "1") != "0"
            ):
                hifi4 = ops.compute_config("hifi4")
                rows = int(scaled_in.shape[-2])
                vocab = int(scaled_in.shape[-1])
                s32 = ttnn.typecast(scaled_in, ttnn.float32)
                tiers = [
                    t_k
                    for t_k in (32, self.TOP_P_CANDIDATES, self.TOP_P_CANDIDATES_WIDE)
                    if t_k < vocab
                ]
                top = z = v32 = p_k = cum_k = None
                sorted_all = True
                for k_try in tiers:
                    vals, idxs = ttnn.topk(scaled_in, k_try, dim=-1)
                    v32 = ttnn.typecast(vals, ttnn.float32)
                    if top is None:
                        top = ttnn.slice(v32, [0, 0, 0, 0], [1, 1, rows, 1])
                        z = ttnn.sum(ttnn.exp(ttnn.subtract(s32, top)), dim=-1, keepdim=True)
                    p_k = ttnn.divide(ttnn.exp(ttnn.subtract(v32, top)), z)
                    cum_k = ttnn.cumsum(p_k, dim=-1)
                    above_k = ttnn.subtract(cum_k, p_k)
                    if k_try == 32 and rows * k_try < vocab:
                        above_last = ttnn.slice(above_k, [0, 0, 0, k_try - 1], [1, 1, rows, k_try])
                        if (
                            float(ttnn.to_torch(ttnn.min(above_last, dim=-2, keepdim=True)).min())
                            > top_p
                        ):
                            kept_k = ttnn.where(ttnn.le(above_k, float(top_p)), v32, float("inf"))
                            tau_k = ttnn.min(kept_k, dim=-1, keepdim=True)
                            keep_k = ttnn.typecast(ttnn.ge(v32, tau_k), ttnn.float32)
                            w_k = ttnn.multiply(ttnn.exp(ttnn.subtract(v32, top)), keep_k)
                            probs_k = ttnn.typecast(
                                ttnn.divide(w_k, ttnn.sum(w_k, dim=-1, keepdim=True)), ttnn.bfloat16
                            )
                            idxs_rm0 = ttnn.to_layout(idxs, ttnn.ROW_MAJOR_LAYOUT)
                            idxs_rm = ttnn.reshape(idxs_rm0, (1, rows * k_try))
                            emb_0 = ttnn.embedding(idxs_rm, self.embedding, layout=ttnn.TILE_LAYOUT)
                            emb_k = ttnn.reshape(emb_0, (1, rows, k_try, self.cfg.embed_rep_dim))
                            probs_rm0 = ttnn.to_layout(probs_k, ttnn.ROW_MAJOR_LAYOUT)
                            probs_rm = ttnn.reshape(probs_rm0, (1, rows, 1, k_try))
                            probs_4d = ttnn.to_layout(probs_rm, ttnn.TILE_LAYOUT)
                            out_mm = ttnn.matmul(
                                probs_4d,
                                emb_k,
                                compute_kernel_config=ops.compute_config(
                                    "hifi4", matmul=True, device=self.device
                                ),
                            )
                            out_rm0 = ttnn.to_layout(out_mm, ttnn.ROW_MAJOR_LAYOUT)
                            out_rm = ttnn.reshape(out_rm0, (1, 1, rows, self.cfg.embed_rep_dim))
                            out = ttnn.to_layout(out_rm, ttnn.TILE_LAYOUT)
                            for t_d in (
                                scaled_in,
                                s32,
                                vals,
                                idxs,
                                v32,
                                top,
                                z,
                                p_k,
                                cum_k,
                                above_k,
                                above_last,
                                kept_k,
                                tau_k,
                                keep_k,
                                w_k,
                                probs_k,
                                idxs_rm,
                                emb_k,
                                probs_rm,
                                probs_4d,
                                out_mm,
                                out_rm,
                            ):
                                ttnn.deallocate(t_d)
                            return out
                        ttnn.deallocate(above_last)
                    held = ttnn.slice(cum_k, [0, 0, 0, k_try - 1], [1, 1, rows, k_try])
                    if float(ttnn.to_torch(ttnn.min(held, dim=-2, keepdim=True)).min()) >= top_p:
                        ttnn.deallocate(held)
                        ttnn.deallocate(vals)
                        ttnn.deallocate(idxs)
                        sorted_all = False
                        break
                    for t_d in (held, vals, idxs, v32, p_k, cum_k, above_k):
                        ttnn.deallocate(t_d)
                if sorted_all:
                    v32, _ = ttnn.sort(s32, dim=-1, descending=True)
                    p_k = ttnn.softmax(v32, dim=-1, compute_kernel_config=hifi4)
                    cum_k = ttnn.cumsum(p_k, dim=-1)
                    above_k = ttnn.subtract(cum_k, p_k)
                self._top_p_sorts += int(sorted_all)
                kept = ttnn.where(ttnn.le(above_k, float(top_p)), v32, float("inf"))
                tau = ttnn.min(kept, dim=-1, keepdim=True)
                keep = ttnn.typecast(ttnn.ge(s32, tau), scaled_in.dtype)
                scaled = ttnn.where(keep, scaled_in, float("-inf"))
                probs = ttnn.softmax(scaled, dim=-1, compute_kernel_config=hifi4)
                out = ttnn.matmul(
                    ttnn.typecast(probs, ttnn.bfloat16),
                    self.embedding_norm_t,
                    compute_kernel_config=ops.compute_config(
                        "hifi4", matmul=True, device=self.device
                    ),
                )
                for t_d in (
                    scaled_in,
                    s32,
                    top,
                    z,
                    v32,
                    p_k,
                    cum_k,
                    above_k,
                    kept,
                    tau,
                    keep,
                    scaled,
                    probs,
                ):
                    if t_d is not None:
                        ttnn.deallocate(t_d)
                return out
            scaled, sorted_all = self._top_p_device(scaled_in, top_p)
            self._top_p_sorts += int(sorted_all)
            probs = ttnn.softmax(scaled, dim=-1, compute_kernel_config=ops.compute_config("hifi4"))
            return ttnn.matmul(
                ttnn.typecast(probs, ttnn.bfloat16),
                self.embedding_norm_t,
                compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=self.device),
            )
        ids = ttnn.argmax(ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT), dim=-1)
        ids_rm = ttnn.reshape(ttnn.to_layout(ids, ttnn.ROW_MAJOR_LAYOUT), (1, BLOCK_SIZE))
        return ttnn.reshape(
            ttnn.embedding(ids_rm, self.embedding, layout=ttnn.TILE_LAYOUT),
            (1, 1, BLOCK_SIZE, self.cfg.embed_rep_dim),
        )

    def prepare_mod_luts(self, steps):
        """Precompute per-layer [steps + 1, 6, dim] BF16 modulation LUTs (folding scale + 1) and static step-0 slices."""
        import ttnn

        steps = resolve_denoise_steps(steps)
        if self._mod_steps == steps and self._mod_step0:
            return
        sched = sde_schedule(steps)
        t_vals = torch.tensor([t for t, _ in sched], dtype=torch.float32)
        t_ref_vals = torch.tensor(
            [0.0 if tr is None else tr for _, tr in sched], dtype=torch.float32
        )
        c_all = self._time_cond(t_vals, t_ref_vals)
        c_act = ttnn.silu(c_all)
        dim = self.cfg.dim
        n_rows = len(sched)

        self._mod_luts_rm.clear()
        self._mod_step0.clear()
        for i, blk in self.layers.items():
            m1 = ttnn.to_torch(ops.linear(c_act, blk.mod1, ops.fidelity_for(blk.mod1_fmt))).float()
            m2 = ttnn.to_torch(ops.linear(c_act, blk.mod2, ops.fidelity_for(blk.mod2_fmt))).float()
            m1 = m1.reshape(n_rows, 3, dim)
            m2 = m2.reshape(n_rows, 3, dim)
            lut = torch.empty((n_rows, 6, dim), dtype=torch.bfloat16)
            lut[:, 0] = m1[:, 0].to(torch.bfloat16)
            lut[:, 1] = (m1[:, 1] + 1.0).to(torch.bfloat16)
            lut[:, 2] = m1[:, 2].to(torch.bfloat16)
            lut[:, 3] = m2[:, 0].to(torch.bfloat16)
            lut[:, 4] = (m2[:, 1] + 1.0).to(torch.bfloat16)
            lut[:, 5] = m2[:, 2].to(torch.bfloat16)
            self._mod_step0[i] = tuple(
                ttnn.as_tensor(
                    lut[0, j].reshape(1, 1, 1, dim).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                for j in range(6)
            )
            if self._flung_ops is not None:
                self._mod_luts_rm[i] = ttnn.as_tensor(
                    lut.reshape(n_rows * 6, dim).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
        self._mod_steps = steps

    def _alloc_kv_works(self, caches, active_len):
        """Allocate persistent [1, H, past_len + active_len, D] KV buffers and copy committed prefix once."""
        import ttnn

        fops = self._flung_ops
        if fops is None:
            return None, 0
        past_len = 0
        if caches:
            sample = next((v for v in caches.values() if v is not None), None)
            if sample is not None:
                past_len = int(sample[0].shape[2])
        sk = past_len + active_len
        works = {}
        for i in sorted(self.layers):
            kb = ttnn.full(
                [1, self.cfg.heads, sk, self.cfg.head_dim],
                0.0,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            vb = ttnn.full(
                [1, self.cfg.heads, sk, self.cfg.head_dim],
                0.0,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            if caches and i in caches and caches[i] is not None:
                fops[0](caches[i][0], caches[i][1], kb, vb, past_len=0)
            works[i] = (kb, vb)
        return works, past_len

    def denoise_block(
        self,
        start_pos=None,
        *,
        steps=None,
        stable_stop=None,
        temperature=None,
        seed=None,
        top_p=None,
    ):
        """Denoise one 128-token semi-AR block on device and commit its clean KV cache."""
        import ttnn

        d = self.cfg.defaults
        steps = resolve_denoise_steps(d.steps if steps is None else steps)
        stable_stop = d.stable_stop if stable_stop is None else stable_stop
        temperature = d.temperature if temperature is None else temperature
        seed = d.seed if seed is None else seed
        top_p = d.top_p if top_p is None else top_p
        start = self._prefix_len if start_pos is None else start_pos

        if self._flung_ops is not None:
            self.prepare_mod_luts(steps)
        kv_works, kv_offset = self._alloc_kv_works(self._caches, BLOCK_SIZE)

        if self._gen is None:  # generation_flung.generate seeds one generator for the whole reply
            self._gen = torch.Generator().manual_seed(int(seed))
        gen = self._gen
        self._rng_step += 1

        noise_buf = None

        def gaussian(alloc=False):
            nonlocal noise_buf
            z = torch.randn((1, 1, BLOCK_SIZE, self.cfg.embed_rep_dim), generator=gen)
            if (
                alloc
                or not hasattr(ttnn, "copy_host_to_device_tensor")
                or not hasattr(ttnn, "from_torch")
            ):
                return ttnn.as_tensor(
                    z.to(torch.bfloat16).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            z_host = ttnn.from_torch(
                z.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=None,
            )
            if noise_buf is None:
                noise_buf = ttnn.to_device(z_host, self.device)
            else:
                ttnn.copy_host_to_device_tensor(z_host, noise_buf)
            return noise_buf

        ts = time_grid(steps)
        pos = torch.arange(start, start + BLOCK_SIZE, dtype=torch.float32)
        rope = self._rope_device_tables(pos)
        x = gaussian(alloc=True)
        hint = ttnn.zeros_like(x)
        prev_ids, unchanged = None, 0
        committed = None
        use_trace = bool(
            getattr(self, "trace", False)
            and self._flung_ops is not None
            and self._mod_luts_rm
            and kv_works is not None
            and steps > 1
        )
        tid = None
        trace_x = trace_hint = trace_step1 = tr_logits = tr_r = tr_ids = None

        def _step1_host(step_idx):
            return ttnn.from_torch(
                torch.tensor([[step_idx]], dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=None,
            )

        need_step_ids = bool(stable_stop)

        def _run_traced_step():
            lg, _, rv = self._denoise_forward(
                trace_x,
                None,
                pos,
                self_cond=trace_hint,
                caches=None,
                kv_works=kv_works,
                kv_write_offset=kv_offset,
                step1_tt=trace_step1,
                rope_tables=rope,
                return_flow=True,
            )
            ids_d = (
                ttnn.argmax(ttnn.to_layout(lg, ttnn.ROW_MAJOR_LAYOUT), dim=-1)
                if need_step_ids
                else None
            )
            return lg, rv, ids_d

        try:
            if use_trace:
                trace_x = ttnn.allocate_tensor_on_device(
                    x.shape,
                    ttnn.bfloat16,
                    ttnn.TILE_LAYOUT,
                    self.device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
                trace_hint = ttnn.allocate_tensor_on_device(
                    hint.shape,
                    ttnn.bfloat16,
                    ttnn.TILE_LAYOUT,
                    self.device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
                trace_step1 = ttnn.to_device(_step1_host(1), self.device)
            for i in range(steps):
                t = float(ts[i])
                t_next = float(ts[i + 1])
                if t > EPS_MIN:
                    a = min(1.0, max(0.0, 1.0 - SDE_GAMMA * max(0.0, t - t_next)))
                    s = 1.0 - a * (1.0 - t)
                    std = math.sqrt(max(0.0, s * s - (a * t) ** 2))
                    x = ttnn.add(ttnn.multiply(x, float(a)), ttnn.multiply(gaussian(), float(std)))
                    t = s
                eager_outputs = None
                if use_trace:
                    ttnn.copy(x, trace_x)
                    ttnn.copy(hint, trace_hint)
                    if x is not trace_x:
                        ttnn.deallocate(x)
                    if hint is not trace_hint:
                        ttnn.deallocate(hint)
                    x, hint = trace_x, trace_hint
                    ttnn.copy_host_to_device_tensor(_step1_host(i + 1), trace_step1)
                    if tid is None:
                        logits, r, ids_dev = _run_traced_step()
                        eager_outputs = tuple(
                            t_o for t_o in (logits, r, ids_dev) if t_o is not None
                        )
                        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                        tr_logits, tr_r, tr_ids = _run_traced_step()
                        ttnn.end_trace_capture(self.device, tid, cq_id=0)
                        ids = (
                            ttnn.to_torch(ids_dev).reshape(-1).to(torch.int64).tolist()
                            if need_step_ids or i == steps - 1
                            else None
                        )
                    else:
                        ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
                        logits, r = tr_logits, tr_r
                        if need_step_ids:
                            ids = ttnn.to_torch(tr_ids).reshape(-1).to(torch.int64).tolist()
                        elif i == steps - 1:
                            ids_final = ttnn.argmax(
                                ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT), dim=-1
                            )
                            ids = ttnn.to_torch(ids_final).reshape(-1).to(torch.int64).tolist()
                            ttnn.deallocate(ids_final)
                        else:
                            ids = None
                else:
                    step1_tt = (
                        ttnn.as_tensor(
                            torch.tensor([[i + 1]], dtype=torch.int32),
                            dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=self.device,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                        if self._flung_ops is not None and self._mod_luts_rm
                        else None
                    )
                    t_vec = torch.full((BLOCK_SIZE,), t, dtype=torch.float32)
                    t_ref_vec = torch.full((BLOCK_SIZE,), t_next, dtype=torch.float32)
                    logits, _, r = self._denoise_forward(
                        x,
                        t_vec,
                        pos,
                        self_cond=hint,
                        caches=None if kv_works is not None else self._caches,
                        kv_works=kv_works,
                        kv_write_offset=kv_offset,
                        step1_tt=step1_tt,
                        t_ref=t_ref_vec,
                        rope_tables=rope,
                        return_flow=True,
                    )
                    if need_step_ids or i == steps - 1:
                        ids = ttnn.to_torch(
                            ttnn.argmax(ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT), dim=-1)
                        )
                        ids = ids.reshape(-1).to(torch.int64).tolist()
                    else:
                        ids = None
                if need_step_ids and prev_ids is not None:
                    unchanged = unchanged + 1 if ids == prev_ids else 0
                if i == steps - 1:
                    committed = ids
                    if eager_outputs is not None:
                        for t_out in eager_outputs:
                            ttnn.deallocate(t_out)
                    break
                prev_ids = ids
                x0 = hint = self._clean_estimate_device(logits, temperature, top_p)
                if t_next > EPS_MIN:
                    x = ttnn.add(
                        ttnn.multiply(x0, float(1.0 - t_next)),
                        ttnn.multiply(gaussian(), float(t_next)),
                    )
                else:
                    dt = float(t_next - t)
                    inv_t = float(1.0 / max(t, EPS_MIN))
                    vel = ttnn.add(
                        ttnn.multiply(ttnn.subtract(x, x0), inv_t),
                        ttnn.multiply(r, FLOW_RESIDUAL_SCALE),
                    )
                    x = ttnn.add(x, ttnn.multiply(vel, dt))
                if eager_outputs is not None:
                    for t_out in eager_outputs:
                        ttnn.deallocate(t_out)
                if stable_stop and unchanged >= stable_stop:
                    committed = ids
                    break
        finally:
            if tid is not None:
                ttnn.release_trace(self.device, tid)
            for t_buf in (tr_logits, tr_r, tr_ids, trace_x, trace_hint, trace_step1, noise_buf):
                if t_buf is not None:
                    ttnn.deallocate(t_buf)

        # Commit clean (t=0) KV cache for the newly finalized 128-token block
        x_clean = self.clean_state_from_ids(committed)
        _, cur_kvs = self._denoise_forward(
            x_clean,
            torch.zeros(BLOCK_SIZE, dtype=torch.float32),
            pos,
            self_cond=x_clean,
            caches=None if kv_works is not None else self._caches,
            kv_works=kv_works,
            kv_write_offset=kv_offset,
            static_step0=bool(self._mod_step0),
            rope_tables=rope,
        )
        self._caches = kv_works if kv_works is not None else self._append_kv(self._caches, cur_kvs)
        self._prefix_len = start + BLOCK_SIZE
        return committed

    def prefill(self, tokens):
        """Prefill prompt blocks and denoise the first 128-token reply block; return first token."""
        self.prefill_prompt(tokens)
        self._block_buf = list(self.denoise_block())
        return self._block_buf.pop(0)

    def decode(self, token, pos):
        """Return the next token from the committed semi-AR block, denoising a new block when empty."""
        del token, pos
        if not self._block_buf:
            self._block_buf = list(self.denoise_block())
        return self._block_buf.pop(0)

    @planned_decode
    def _denoise_forward(self, *args, **kwargs):
        return self.forward_block(*args, **kwargs)

    def forward_block(
        self,
        x_t,
        t_tensor,
        positions,
        *,
        self_cond=None,
        caches=None,
        kv_works=None,
        kv_write_offset=0,
        kv_write_only=False,
        step1_tt=None,
        static_step0=False,
        t_ref=None,
        rope_tables=None,
        return_flow=False,
    ):
        """Run all loaded FlungBlocks on one block [1, 1, L, D] and return (logits, cur_kvs[, r])."""
        import ttnn

        h = self._embed_inputs(x_t, self_cond)
        use_lut = static_step0 or (
            step1_tt is not None and self._flung_ops is not None and bool(self._mod_luts_rm)
        )
        c_act = None if use_lut else ttnn.silu(self._time_cond(t_tensor, t_ref))
        rope = rope_tables if rope_tables is not None else self._rope_device_tables(positions)
        cur_kvs = {}
        for i in sorted(self.layers):
            past = caches.get(i) if caches is not None else None
            work = kv_works.get(i) if kv_works is not None else None
            h, kv = self.layers[i].forward(
                h,
                c_act,
                rope,
                past_kv=past,
                kv_work=work,
                kv_write_offset=kv_write_offset,
                kv_write_only=kv_write_only,
                step1_tt=step1_tt,
                static_step0=static_step0,
                return_kv=True,
            )
            cur_kvs[i] = kv
        h_norm = ttnn.layer_norm(
            h, epsilon=LN_EPS, compute_kernel_config=ops.compute_config("hifi4")
        )
        out = h_norm
        if self.head is not None:
            h_head = ttnn.layer_norm(
                h_norm, epsilon=LN_EPS, compute_kernel_config=ops.compute_config("hifi4")
            )
            out = ttnn.add(ops.linear(h_head, self.head), self.head_bias)
        if return_flow:
            r = ops.linear(h_norm, self.flow_head[0])
            if self.flow_head[1] is not None:
                r = ttnn.add(r, self.flow_head[1])
            return out, cur_kvs, r
        return out, cur_kvs

    def chat_answer(self, tok, out_ids):
        """Decode reply tokens and strip empty think blocks as generation_flung.py does."""
        text = tok.decode([t for t in out_ids if t != END_OF_TURN_ID], skip_special_tokens=True)
        return strip_empty_think(text).strip()
