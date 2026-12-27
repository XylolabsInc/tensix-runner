# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Kandinsky-ImageSR-2.0 1-step super-resolution visual DiT on one Tensix chip.

Implements the baked visual transformer (`num_visual_blocks` blocks, fused QKV with bias, per-head
Q/K RMSNorm, static 3D RoPE via `rotary_embedding_llama`, non-causal SDPA with explicit zero mask
and HiFi4 FP32 accumulation, exact erf GELU FFN, baked per-timestep visual modulation + zero-text
cross-attention bias tables, pre-permuted `(C, pt, ph, pw) -> (ph, pw, C)` output layer, and
on-device 1-step flow-matching update `(lq - t * pred) / 0.3611`).
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from ..host_memory import safe_open

from .. import ops, weights

PATCH = 2
LATENT_C = 16
PATCH_DIM = PATCH * PATCH * LATENT_C
ROPE_MAX_PERIOD = 10000.0
SCALE_FACTOR_VAE = 0.3611
LN_EPS = 1e-5
RMS_EPS = 1.1920929e-7
SCALE_TIMESTEPS = {"x1": 0.05, "x2": 0.15, "x4": 0.244}


@dataclass(frozen=True)
class KandinskySR2Config:
    """Validated Kandinsky-ImageSR-2.0 transformer configuration."""

    model_dim: int
    ff_dim: int
    num_visual_blocks: int
    axes_dims: tuple[int, int, int]
    baked_timesteps: tuple[float, ...]
    patch_size: int = PATCH
    latent_channels: int = LATENT_C
    vae_scale: float = SCALE_FACTOR_VAE

    @property
    def head_dim(self):
        return sum(self.axes_dims)

    @property
    def num_heads(self):
        return self.model_dim // self.head_dim

    @property
    def patch_dim(self):
        return self.patch_size * self.patch_size * self.latent_channels

    @classmethod
    def from_dict(cls, cfg):
        axes = tuple(int(v) for v in cfg["axes_dims"])
        if len(axes) != 3 or any(a <= 0 or a % 2 != 0 for a in axes):
            raise ValueError(f"axes_dims must be 3 positive even integers, got {axes}")
        dim = int(cfg["model_dim"])
        hd = sum(axes)
        if dim % hd != 0:
            raise ValueError(f"model_dim={dim} must be divisible by sum(axes_dims)={hd}")
        raw_ps = cfg.get("patch_size", PATCH)
        patch_size = int(raw_ps[-1] if isinstance(raw_ps, (list, tuple)) else raw_ps)
        return cls(
            model_dim=dim,
            ff_dim=int(cfg["ff_dim"]),
            num_visual_blocks=int(cfg["num_visual_blocks"]),
            axes_dims=axes,
            baked_timesteps=tuple(float(v) for v in cfg["baked_timesteps"]),
            patch_size=patch_size,
            latent_channels=int(cfg.get("latent_channels", cfg.get("in_visual_dim", LATENT_C))),
            vae_scale=float(cfg.get("vae_scale", SCALE_FACTOR_VAE)),
        )


def build_rope_3d_cos_sin(ht, wt, axes_dims=(32, 48, 48), max_period=ROPE_MAX_PERIOD):
    """Build static 3D RoPE cos/sin `[1, 1, ht*wt, sum(axes_dims)]` in pairwise Llama layout."""
    head_dim = sum(axes_dims)
    freqs = [
        torch.exp(-math.log(max_period) * torch.arange(0, ax // 2, dtype=torch.float32) / (ax // 2))
        for ax in axes_dims
    ]
    pos_t = torch.zeros(1, dtype=torch.float32)
    pos_h = torch.arange(ht, dtype=torch.float32)
    pos_w = torch.arange(wt, dtype=torch.float32)
    args_t = torch.outer(pos_t, freqs[0]).view(1, 1, 1, -1).expand(1, ht, wt, -1)
    args_h = torch.outer(pos_h, freqs[1]).view(1, ht, 1, -1).expand(1, ht, wt, -1)
    args_w = torch.outer(pos_w, freqs[2]).view(1, 1, wt, -1).expand(1, ht, wt, -1)
    args = torch.cat([args_t, args_h, args_w], dim=-1).reshape(ht * wt, head_dim // 2)
    cos = torch.cos(args).repeat_interleave(2, dim=-1).reshape(1, 1, ht * wt, head_dim)
    sin = torch.sin(args).repeat_interleave(2, dim=-1).reshape(1, 1, ht * wt, head_dim)
    return cos, sin


def out_layer_cphw_to_phwc_perm(patch=PATCH, latent_c=LATENT_C):
    """Index permutation converting `(C, pt=1, ph, pw)` output channels to `(ph, pw, C)`."""
    idx = [
        c * (patch * patch) + ph * patch + pw
        for ph in range(patch)
        for pw in range(patch)
        for c in range(latent_c)
    ]
    return torch.tensor(idx, dtype=torch.long)


def resolve_timestep(scale_or_t):
    """Map scale label (`x1`, `x2`, `x4`) or float timestep to a validated float timestep."""
    if isinstance(scale_or_t, str):
        if scale_or_t not in SCALE_TIMESTEPS:
            raise ValueError(f"Expected scale in {sorted(SCALE_TIMESTEPS)}, got {scale_or_t!r}")
        return SCALE_TIMESTEPS[scale_or_t]
    return float(scale_or_t)


class KandinskySR2DiT:
    """Baked 1-step visual super-resolution DiT on Wormhole / Blackhole (or ttsim)."""

    def __init__(
        self,
        root,
        device,
        *,
        wdtype="bfp8",
        fidelity="lofi",
        timesteps=(0.05, 0.15, 0.244),
    ):
        import ttnn

        self.ttnn = ttnn
        self.device = device
        self.root = Path(root if isinstance(root, (str, Path)) else root.root)
        if (self.root / "transformer" / "config.json").is_file() and not (
            self.root / "config.json"
        ).is_file():
            self.root = self.root / "transformer"
        if (self.root / "tensix_pack.json").exists():
            raise NotImplementedError("Kandinsky-SR2 reads bf16-grid weights, not tensix_pack.json")

        self.cfg = KandinskySR2Config.from_dict(
            json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        )
        self.dram = ttnn.DRAM_MEMORY_CONFIG
        self.grid = device.compute_with_storage_grid_size()
        self.cg = ttnn.CoreGrid(y=self.grid.y, x=self.grid.x)
        self.wdtype_name = wdtype
        self.wdtype = weights.dtype(wdtype)
        self.kc = ops.compute_config(fidelity)
        self.kc_exact = ops.compute_config("hifi4")
        self.active_timesteps = tuple(resolve_timestep(v) for v in timesteps)

        self.w = {}
        self._t_mods = {}
        self._ropes = {}
        self._masks = {}

        trans = torch.zeros(1, 1, 32, 32)
        trans[..., torch.arange(0, 32, 2), torch.arange(1, 32, 2)] = 1.0
        trans[..., torch.arange(1, 32, 2), torch.arange(0, 32, 2)] = -1.0
        self.trans = self._up(trans.bfloat16())
        self._load()

    def _up(self, t, dtype=None, layout=None):
        ttnn = self.ttnn
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype or ttnn.bfloat16,
            layout=layout or ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=self.dram,
        )

    def _t_index(self, t_val):
        dists = [abs(t_val - bt) for bt in self.cfg.baked_timesteps]
        idx = min(range(len(dists)), key=lambda i: dists[i])
        if dists[idx] > 1e-5:
            raise ValueError(f"timestep {t_val} not in baked_timesteps={self.cfg.baked_timesteps}")
        return idx

    def _load(self):
        ttnn, c = self.ttnn, self.cfg
        st_path = self.root / "diffusion_pytorch_model.safetensors"
        if not st_path.is_file():
            st_path = self.root / "model.safetensors"
        t_indices = sorted({self._t_index(tv) for tv in self.active_timesteps})
        w_src_f32 = self.wdtype in (ttnn.bfloat8_b, ttnn.bfloat4_b)

        with safe_open(str(st_path), framework="pt", device="cpu") as sf:
            self.w["in.w"] = self._up(
                sf.get_tensor("visual_embeddings.in_layer.weight").t().bfloat16()
            )
            self.w["in.b"] = self._up(
                sf.get_tensor("visual_embeddings.in_layer.bias")
                .reshape(1, 1, 1, c.model_dim)
                .bfloat16()
            )
            perm = out_layer_cphw_to_phwc_perm(c.patch_size, c.latent_channels)
            out_w = sf.get_tensor("out_layer.out_layer.weight")[perm].t().contiguous()
            out_b = sf.get_tensor("out_layer.out_layer.bias")[perm].contiguous()
            self.w["out.w"] = self._up(out_w.bfloat16())
            self.w["out.b"] = self._up(out_b.reshape(1, 1, 1, c.patch_dim).bfloat16())

            time_tbl = sf.get_tensor("time_embed_table").float()
            omod_w = sf.get_tensor("out_layer.modulation.out_layer.weight").float()
            omod_b = sf.get_tensor("out_layer.modulation.out_layer.bias").float()
            for tidx in t_indices:
                om = torch.nn.functional.silu(time_tbl[tidx]) @ omod_w.t() + omod_b
                shift, scale = om[: c.model_dim], om[c.model_dim :] + 1.0
                self._t_mods[("out", tidx)] = (
                    self._up(scale.reshape(1, 1, 1, c.model_dim).bfloat16()),
                    self._up(shift.reshape(1, 1, 1, c.model_dim).bfloat16()),
                )

            for bi in range(c.num_visual_blocks):
                pfx = f"visual_transformer_blocks.{bi}"
                qkv_w = torch.cat(
                    [
                        sf.get_tensor(f"{pfx}.self_attention.to_query.weight"),
                        sf.get_tensor(f"{pfx}.self_attention.to_key.weight"),
                        sf.get_tensor(f"{pfx}.self_attention.to_value.weight"),
                    ],
                    dim=0,
                ).t()
                self.w[f"b{bi}.qkv.w"] = self._up(
                    qkv_w.float() if w_src_f32 else qkv_w.bfloat16(), dtype=self.wdtype
                )
                qkv_b = torch.cat(
                    [
                        sf.get_tensor(f"{pfx}.self_attention.to_query.bias"),
                        sf.get_tensor(f"{pfx}.self_attention.to_key.bias"),
                        sf.get_tensor(f"{pfx}.self_attention.to_value.bias"),
                    ],
                    dim=0,
                ).reshape(1, 1, 1, 3 * c.model_dim)
                self.w[f"b{bi}.qkv.b"] = self._up(qkv_b.bfloat16())
                self.w[f"b{bi}.nq"] = self._up(
                    sf.get_tensor(f"{pfx}.self_attention.query_norm.weight")
                    .reshape(1, 1, -1, 32)
                    .bfloat16(),
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                self.w[f"b{bi}.nk"] = self._up(
                    sf.get_tensor(f"{pfx}.self_attention.key_norm.weight")
                    .reshape(1, 1, -1, 32)
                    .bfloat16(),
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                ow = sf.get_tensor(f"{pfx}.self_attention.out_layer.weight").t()
                self.w[f"b{bi}.out.w"] = self._up(
                    ow.float() if w_src_f32 else ow.bfloat16(), dtype=self.wdtype
                )
                self.w[f"b{bi}.out.b"] = self._up(
                    sf.get_tensor(f"{pfx}.self_attention.out_layer.bias")
                    .reshape(1, 1, 1, c.model_dim)
                    .bfloat16()
                )
                fi = sf.get_tensor(f"{pfx}.feed_forward.in_layer.weight").t()
                fo = sf.get_tensor(f"{pfx}.feed_forward.out_layer.weight").t()
                self.w[f"b{bi}.ff_in.w"] = self._up(
                    fi.float() if w_src_f32 else fi.bfloat16(), dtype=self.wdtype
                )
                self.w[f"b{bi}.ff_out.w"] = self._up(
                    fo.float() if w_src_f32 else fo.bfloat16(), dtype=self.wdtype
                )

                vmod = sf.get_tensor(f"{pfx}.visual_modulation_table").float()
                xbias = sf.get_tensor(f"{pfx}.xattn_bias_table").float()
                for tidx in t_indices:
                    sa, sc_a, ga, sf_sh, sc_f, gf = vmod[tidx].chunk(6, dim=-1)
                    self._t_mods[(bi, tidx)] = (
                        self._up((sc_a + 1.0).reshape(1, 1, 1, c.model_dim).bfloat16()),
                        self._up(sa.reshape(1, 1, 1, c.model_dim).bfloat16()),
                        self._up(ga.reshape(1, 1, 1, c.model_dim).bfloat16()),
                        self._up(xbias[tidx].reshape(1, 1, 1, c.model_dim).bfloat16()),
                        self._up((sc_f + 1.0).reshape(1, 1, 1, c.model_dim).bfloat16()),
                        self._up(sf_sh.reshape(1, 1, 1, c.model_dim).bfloat16()),
                        self._up(gf.reshape(1, 1, 1, c.model_dim).bfloat16()),
                    )

    def _mm(self, x, w, bias=None):
        ttnn = self.ttnn
        return ttnn.linear(
            x,
            w,
            bias=bias,
            compute_kernel_config=self.kc,
            core_grid=self.cg,
            dtype=ttnn.bfloat16,
            memory_config=self.dram,
        )

    def _rope(self, ht, wt):
        key = (ht, wt)
        if key not in self._ropes:
            cos, sin = build_rope_3d_cos_sin(ht, wt, self.cfg.axes_dims)
            self._ropes[key] = (self._up(cos.bfloat16()), self._up(sin.bfloat16()))
        return self._ropes[key]

    def _zero_mask(self, seq_len):
        ttnn = self.ttnn
        if seq_len not in self._masks:
            self._masks[seq_len] = ttnn.full(
                [1, 1, seq_len, seq_len],
                0.0,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=self.dram,
            )
        return self._masks[seq_len]

    def forward_patches(self, lq_patches, scale_or_t, ht, wt):
        """Run 1-step flow-matching super-resolution on `[1, 1, ht*wt, patch_dim]` patches."""
        ttnn, c = self.ttnn, self.cfg
        t_val = resolve_timestep(scale_or_t)
        tidx = self._t_index(t_val)
        s = ht * wt
        cos, sin = self._rope(ht, wt)
        mask = self._zero_mask(s)
        k_chunk = next((v for v in (256, 128, 64, 32) if s % v == 0), 32)
        q_chunk = 64 if s % 64 == 0 else 32
        sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid,
            q_chunk_size=q_chunk,
            k_chunk_size=k_chunk,
            exp_approx_mode=False,
        )

        x = ttnn.linear(
            lq_patches,
            self.w["in.w"],
            bias=self.w["in.b"],
            compute_kernel_config=self.kc_exact,
            dtype=ttnn.bfloat16,
            memory_config=self.dram,
        )

        for bi in range(c.num_visual_blocks):
            scale_a, shift_a, gate_a, xbias, scale_f, shift_f, gate_f = self._t_mods[(bi, tidx)]
            h = ttnn.layer_norm(
                x,
                epsilon=LN_EPS,
                weight=scale_a,
                bias=shift_a,
                compute_kernel_config=self.kc_exact,
                memory_config=self.dram,
            )
            qkv = self._mm(h, self.w[f"b{bi}.qkv.w"], bias=self.w[f"b{bi}.qkv.b"])
            ttnn.deallocate(h)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv,
                num_heads=c.num_heads,
                num_kv_heads=c.num_heads,
                transpose_k_heads=False,
                memory_config=self.dram,
            )
            ttnn.deallocate(qkv)
            q_n = ttnn.rms_norm(
                q,
                epsilon=RMS_EPS,
                weight=self.w[f"b{bi}.nq"],
                compute_kernel_config=self.kc_exact,
                memory_config=self.dram,
            )
            ttnn.deallocate(q)
            q_r = ttnn.experimental.rotary_embedding_llama(
                q_n, cos, sin, self.trans, is_decode_mode=False, compute_kernel_config=self.kc_exact
            )
            ttnn.deallocate(q_n)
            k_n = ttnn.rms_norm(
                k,
                epsilon=RMS_EPS,
                weight=self.w[f"b{bi}.nk"],
                compute_kernel_config=self.kc_exact,
                memory_config=self.dram,
            )
            ttnn.deallocate(k)
            k_r = ttnn.experimental.rotary_embedding_llama(
                k_n, cos, sin, self.trans, is_decode_mode=False, compute_kernel_config=self.kc_exact
            )
            ttnn.deallocate(k_n)

            attn = ttnn.transformer.scaled_dot_product_attention(
                q_r,
                k_r,
                v,
                attn_mask=mask,
                is_causal=False,
                scale=1.0 / math.sqrt(c.head_dim),
                program_config=sdpa_cfg,
                compute_kernel_config=self.kc_exact,
                memory_config=self.dram,
            )
            for t in (q_r, k_r, v):
                ttnn.deallocate(t)
            a_cat = ttnn.experimental.nlp_concat_heads(attn, memory_config=self.dram)
            ttnn.deallocate(attn)
            a_out = self._mm(a_cat, self.w[f"b{bi}.out.w"], bias=self.w[f"b{bi}.out.b"])
            ttnn.deallocate(a_cat)

            a_g = ttnn.multiply(a_out, gate_a, memory_config=self.dram)
            ttnn.deallocate(a_out)
            x1 = ttnn.add(x, a_g, memory_config=self.dram)
            ttnn.deallocate(x)
            ttnn.deallocate(a_g)
            x2 = ttnn.add(x1, xbias, memory_config=self.dram)
            ttnn.deallocate(x1)

            h2 = ttnn.layer_norm(
                x2,
                epsilon=LN_EPS,
                weight=scale_f,
                bias=shift_f,
                compute_kernel_config=self.kc_exact,
                memory_config=self.dram,
            )
            u = self._mm(h2, self.w[f"b{bi}.ff_in.w"])
            ttnn.deallocate(h2)
            g = ttnn.gelu(u, fast_and_approximate_mode=False, memory_config=self.dram)
            ttnn.deallocate(u)
            f_out = self._mm(g, self.w[f"b{bi}.ff_out.w"])
            ttnn.deallocate(g)
            f_g = ttnn.multiply(f_out, gate_f, memory_config=self.dram)
            ttnn.deallocate(f_out)
            x = ttnn.add(x2, f_g, memory_config=self.dram)
            ttnn.deallocate(x2)
            ttnn.deallocate(f_g)

        out_scale, out_shift = self._t_mods[("out", tidx)]
        h_out = ttnn.layer_norm(
            x,
            epsilon=LN_EPS,
            weight=out_scale,
            bias=out_shift,
            compute_kernel_config=self.kc_exact,
            memory_config=self.dram,
        )
        ttnn.deallocate(x)
        pred = ttnn.linear(
            h_out,
            self.w["out.w"],
            bias=self.w["out.b"],
            compute_kernel_config=self.kc_exact,
            dtype=ttnn.bfloat16,
            memory_config=self.dram,
        )
        ttnn.deallocate(h_out)

        step = ttnn.multiply(pred, -float(t_val), memory_config=self.dram)
        ttnn.deallocate(pred)
        corr = ttnn.add(lq_patches, step, memory_config=self.dram)
        ttnn.deallocate(step)
        unscaled = ttnn.multiply(corr, 1.0 / c.vae_scale, memory_config=self.dram)
        ttnn.deallocate(corr)
        return unscaled
