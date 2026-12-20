# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Single-observation GR00T policies with NVIDIA Eagle backbones.

Inputs are normalized patches and token IDs, or stored backbone features. N1.6 alternates
text and image attention, N1.5 inserts learned future tokens, and N1 projects its Llama
features to the action width. All three share the device flow solver with N1.7.
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ..export import FORMATS, Export, ExportError
from .gr00t_n17 import ACTION_HEAD, Gr00tPolicy, _resolve_matrix_fmt, is_quantized_matrix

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
    inferred = MODEL_TYPE_TO_VARIANT.get(cfg.get("model_type"))
    variant = cfg.get("gr00t_variant") or inferred
    if inferred and variant != inferred:
        raise ExportError(f"GR00T variant {variant!r} disagrees with {inferred!r}")
    if variant not in VARIANT_SPECS:
        raise ValueError(
            f"Unsupported GR00T Eagle variant {variant!r}; expected one of {sorted(VARIANT_SPECS)}"
        )
    base = VARIANT_SPECS[variant]
    head = cfg.get("action_head_cfg", cfg)
    dit = head.get("diffusion_model_cfg", {})
    for section, expected in (
        (cfg, {"action_horizon": base.action_horizon}),
        (cfg.get("backbone_cfg", cfg), {"select_layer": base.lm_layers}),
        (
            head,
            {
                "action_horizon": base.action_horizon,
                "max_action_dim": base.action_dim,
                "max_state_dim": base.state_dim,
                "input_embedding_dim": base.dit_hidden,
                "num_target_vision_tokens": base.future_tokens,
                "add_pos_embed": True,
                "use_vlln": base.use_vlln,
                "use_alternate_vl_dit": base.dit_alternate_vl,
            },
        ),
        (
            dit,
            {
                "num_layers": base.dit_layers,
                "num_attention_heads": base.dit_heads,
                "attention_head_dim": base.dit_head_dim,
                "cross_attention_dim": base.dit_cross_dim,
                "output_dim": base.dit_out_dim,
                "interleave_self_attention": True,
                "norm_type": "ada_norm",
            },
        ),
    ):
        for key, value in expected.items():
            if section.get(key, value) != value:
                raise ExportError(f"{variant} requires {key}={value!r}, got {section[key]!r}")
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
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half)
    args = float(t_val) * freqs
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1).reshape(1, 1, dim)


def pad_head_out_weight(w, n_heads, d_orig, d_pad):
    """Zero-pad `[n_heads * d_orig, in_dim]` projection rows along `head_dim` to `d_pad`."""
    pad = d_pad - d_orig
    if pad == 0:
        return w.contiguous()
    return (
        F.pad(w.reshape(n_heads, d_orig, -1), (0, 0, 0, pad))
        .reshape(n_heads * d_pad, -1)
        .contiguous()
    )


def pad_head_in_weight(w, n_heads, d_orig, d_pad):
    """Zero-pad `[out_dim, n_heads * d_orig]` projection columns along `head_dim` to `d_pad`."""
    pad = d_pad - d_orig
    if pad == 0:
        return w.contiguous()
    return (
        F.pad(w.reshape(w.shape[0], n_heads, d_orig), (0, pad))
        .reshape(w.shape[0], n_heads * d_pad)
        .contiguous()
    )


_EAGLE_MATRIX = re.compile(
    r"(?:language_model\.model\.layers\.\d+\.(?:self_attn\.[qkvo]_proj|mlp\.(?:up|gate|down)_proj)"
    r"|vision_model\.vision_model\.(?:encoder\.layers\.\d+\.(?:self_attn\.(?:[qkv]|out)_proj"
    r"|mlp\.fc[12])|head\.(?:attention\.out_proj|mlp\.fc[12])))\.weight"
)


def matrix_formats(export, spec):
    """Choose the exact device layout for transformer and connector matrices."""
    # The original bfp8 folders group 16 input channels. Repacking their transpose
    # as output-channel BFP8 would round a second time. Preserve those values in BF16.
    default = export.manifest.get("variant")
    if default is None:
        default = "bfp4" if export.root.name in ("bfp4", "bfp4-packed") else "bf16"
    if not isinstance(default, str):
        raise ExportError("expected a GR00T variant name")
    default = default.removesuffix("-packed")
    layers = export.manifest.get("layers")
    per_layer = export._formats() if isinstance(layers, dict) and layers else {}
    lm_prefix = export.prefix + "layers."
    connectors = ("0",) if spec.mlp1_kind == "lin" else ("1", "3")
    extra = {spec.backbone_prefix + f"mlp1.{i}.weight" for i in connectors}
    if spec.backbone_linear_out:
        extra.add("backbone.linear.weight")
    formats = {}
    for name in sorted(export.weight_map):
        if not (
            is_quantized_matrix(name)
            or name in extra
            or _EAGLE_MATRIX.fullmatch(name.removeprefix(spec.backbone_prefix))
        ):
            continue
        declared = None
        if name.startswith(lm_prefix):
            layer, projection = name.removeprefix(lm_prefix).removesuffix(".weight").split(".", 1)
            declared = per_layer.get((int(layer), projection))
        fmt = _resolve_matrix_fmt(export, name, declared or default)
        if export.records and name in export.records:
            fmt = export.records[name]["format"]
        if declared and fmt != declared:
            raise ExportError(f"{name}: conflicting GR00T formats {fmt!r} and {declared!r}")
        if fmt not in FORMATS:
            raise ExportError(f"{name}: unknown GR00T format {fmt!r}")
        formats[name] = fmt
    if not formats:
        raise ExportError(f"{export.root}: no GR00T projection weights")
    return formats


class EagleConfig:
    def __init__(self, config):
        self.spec = s = resolve_spec(config)
        head = config.get("action_head_cfg", config)
        self.num_inference_timesteps = head.get("num_inference_timesteps", s.num_steps)
        self.num_timestep_buckets = head.get("num_timestep_buckets", 1000)
        self.max_num_embodiments = head.get("max_num_embodiments", 32)
        for n in (
            self.num_inference_timesteps,
            self.num_timestep_buckets,
            self.max_num_embodiments,
        ):
            if type(n) is not int or n < 1:
                raise ExportError("expected positive integer steps, buckets and embodiment count")
        self.action_horizon = s.action_horizon
        self.future_tokens = s.future_tokens
        self.max_action_dim = s.action_dim
        self.dit_layers = s.dit_layers
        self.dit_width = s.dit_hidden
        self.dit_heads = s.dit_heads
        self.dit_head_dim = s.dit_head_dim
        self.dit_padded_head_dim = s.dit_head_dim_pad
        self.dit_padded_width = s.dit_heads * s.dit_head_dim_pad
        self.vl_layers = s.vl_sa_layers
        self.vl_heads = s.vl_sa_heads
        self.vl_head_dim = s.vl_sa_head_dim
        self.vl_width = s.dit_cross_dim
        self.backbone_dim = s.lm_hidden
        self.select_layer = s.lm_layers
        self.lm_heads = s.lm_heads
        self.lm_kv_heads = s.lm_kv_heads
        self.lm_head_dim = s.lm_head_dim
        self.lm_eps = s.lm_rms_eps
        self.lm_rope_theta = s.lm_rope_theta

    def validate_eid(self, eid):
        if type(eid) is not int or not 0 <= eid < self.max_num_embodiments:
            raise ExportError(f"embodiment id {eid!r} is outside 0..{self.max_num_embodiments - 1}")

    def bucket(self, step):
        return step * self.num_timestep_buckets // self.num_inference_timesteps


def time_table(config, dim, *, action):
    """Action encoders use sin then cos. DiT uses cos then sin and frequency shift 1."""
    steps = torch.tensor([config.bucket(i) for i in range(config.num_inference_timesteps)])
    half = dim // 2
    freq = torch.exp(-math.log(10000) * torch.arange(half) / (half if action else half - 1))
    phase = steps[:, None] * freq
    return torch.cat((phase.sin(), phase.cos()) if action else (phase.cos(), phase.sin()), -1)


class Gr00tEagleDiT(Gr00tPolicy):
    """Run one preprocessed observation or replay stored [1, tokens, width] backbone features."""

    config_cls = EagleConfig

    def __init__(
        self,
        root,
        device,
        *,
        eid=0,
        profile="safe",
        seq_len_vl=None,
        image_token_mask=None,
        backbone_features_only=False,
        wfmt=None,
        fidelity=None,
    ):
        ex = Export(root) if isinstance(root, (str, Path)) else root
        self.spec = s = resolve_spec(ex.config)
        self.features_only = backbone_features_only
        if wfmt is not None and wfmt not in FORMATS:
            raise ExportError(f"unsupported weight format {wfmt!r}")
        if wfmt is not None and any(fmt != wfmt for fmt in ex.gr00t_formats.values()):
            raise ExportError(f"wfmt={wfmt!r} would override the GR00T checkpoint formats")
        if fidelity is not None:
            if fidelity not in ("hifi2", "lofi"):
                raise ExportError(f"unsupported DiT fidelity {fidelity!r}")
            profile = "lofi" if fidelity == "lofi" else "safe"
        length = s.seq_len if seq_len_vl is None else seq_len_vl
        if type(length) is not int or length < 1:
            raise ExportError("expected a positive observation sequence length")
        if image_token_mask is None:
            if length != s.seq_len and (s.dit_alternate_vl or not self.features_only):
                raise ExportError("supply image_token_mask for a nonstandard token sequence")
            image_token_mask = [
                int(s.vis_start <= i < s.vis_start + s.vis_tokens) for i in range(length)
            ]
        if len(image_token_mask) != length or any(v not in (0, 1) for v in image_token_mask):
            raise ExportError("expected one binary image_token_mask entry per token")
        images = sum(image_token_mask)
        if s.dit_alternate_vl and not 0 < images < length:
            raise ExportError("N1.6 needs both image and text tokens")
        if not self.features_only and images != s.vis_tokens:
            raise ExportError(f"{s.variant} needs {s.vis_tokens} image tokens")
        super().__init__(
            ex,
            device,
            eid=eid,
            profile=profile,
            seq_len_vl=length,
            image_token_mask=image_token_mask,
        )

    def _fmt(self, name):
        return self.export.gr00t_formats.get(name, "bf16")

    def _install_static_masks(self, image_token_mask):
        super()._install_static_masks(image_token_mask)
        if not self.spec.dit_alternate_vl:
            both = self.tt.add(self.dit_non_img_keep, self.dit_img_keep)
            self.dit_non_img_keep = self.dit_img_keep = both

    def _load_vision(self):
        if not self.features_only:
            from .gr00t_vision import Vision

            self.vision = Vision(self)

    def _run_vision(self, pixel_values, collect=None):
        if self.features_only or pixel_values is None:
            raise ValueError("provide backbone_features or load the vision and language backbone")
        expected = (1, self.spec.vis_patches, self.spec.vis_patch_dim)
        if tuple(pixel_values.shape) != expected:
            raise ValueError(f"expected pixel_values {expected}")
        image = self.vision(pixel_values)
        if collect is not None:
            collect["image_embeds"] = image
        return image, ()

    def _load_language_backbone(self):
        if self.features_only:
            return
        super()._load_language_backbone(self.export.prefix, qk_norm=self.spec.lm_has_qk_norm)
        if self.spec.backbone_linear_out:
            name = "backbone.linear.weight"
            self.proj = self._put_matrix(self.export.get(name).T, self._fmt(name))
            self.proj_bias = self._put(
                self.export.get("backbone.linear.bias").view(1, 1, -1), self.tt.float32
            )

    def _run_language_backbone(self, input_ids, image_embeds, deepstack, collect=None):
        if input_ids is None or tuple(input_ids.shape) != (1, self.seq_len_vl):
            raise ValueError(f"expected input_ids [1, {self.seq_len_vl}]")
        h = super()._run_language_backbone(input_ids, image_embeds, deepstack, collect)
        if self.spec.backbone_linear_out:
            h = self._matmul(h, self.proj, self.proj_bias, hi_lo=True)
            if collect is not None:
                collect["backbone_features"] = h
        return h

    def _load_vl_self_attention(self):
        if self.spec.use_vlln:
            super()._load_vl_self_attention()

    def _run_vl_self_attention(self, backbone_features, collect=None):
        shape = (1, self.seq_len_vl, self.spec.dit_cross_dim)
        if tuple(backbone_features.shape) != shape:
            raise ValueError(f"expected backbone_features {shape}")
        if self.spec.use_vlln:
            return super()._run_vl_self_attention(backbone_features, collect)
        return backbone_features

    def _load_embodiments_and_precompute(self):
        ex, t, c = self.export, self.tt, self.cfg
        eid = self.default_eid
        pos = ex.part(ACTION_HEAD + "position_embedding.weight")[: c.action_horizon]
        self.act_pos_embed = self._put(pos.unsqueeze(0), t.float32)
        if c.future_tokens:
            future = ex.get(ACTION_HEAD + "future_tokens.weight")
            if tuple(future.shape) != (c.future_tokens, c.dit_width):
                raise ExportError("unexpected GR00T future token dimensions")
            self.future_tokens = self._put(future.unsqueeze(0), t.float32)
        emb = {}
        for short, path in (
            ("se1", "state_encoder.layer1"),
            ("se2", "state_encoder.layer2"),
            ("ae1", "action_encoder.W1"),
            ("ae2", "action_encoder.W2"),
            ("ae3", "action_encoder.W3"),
            ("ad1", "action_decoder.layer1"),
            ("ad2", "action_decoder.layer2"),
        ):
            # Category-specific projections are stored [embodiment, in, out].
            w = ex.part(ACTION_HEAD + path + ".W")[eid]
            b = ex.part(ACTION_HEAD + path + ".b")[eid].reshape(1, 1, -1)
            if short == "ae2":
                if tuple(w.shape) != (2 * c.dit_width, c.dit_width):
                    raise ExportError(f"unexpected action encoder W2 shape {tuple(w.shape)}")
                wa, wt = w.chunk(2, 0)
                emb["ae2_a_w"] = self._put_matrix(wa, "bf16")
                tau = self._put(time_table(c, c.dit_width, action=True).unsqueeze(0), t.float32)
                offsets = self._matmul(
                    tau, self._put_matrix(wt, "bf16"), self._put(b, t.float32), hi_lo=True
                )
                emb["ae2_tau_b"] = [
                    offsets[:, i : i + 1, :] for i in range(c.num_inference_timesteps)
                ]
            else:
                emb[short + "_w"] = self._put_matrix(w, "bf16")
                emb[short + "_b"] = self._put(b, t.float32)
        self.embodiments = {eid: emb}
        self._times = time_table(c, 256, action=False)

    def _dit_time(self, step):
        return self._put(self._times[step].view(1, 1, 256), self.tt.float32)

    def hoist_cross_kv(self, vl_hidden):
        """Project a single [1, 1, sequence, width] feature tensor once for all steps."""
        return self._hoist_dit_cross_kv(
            self.tt.reshape(vl_hidden, (1, self.seq_len_vl, self.cfg.vl_width))
        )

    def forward_step(self, sa_tokens, hoisted_kv, step_idx):
        """Run a DiT step on the padded state and action rows."""
        sa = self.tt.reshape(sa_tokens, (1, self.sa_pad, self.cfg.dit_width))
        out = self._dit_step(sa, hoisted_kv, step_idx)
        return self.tt.reshape(out, (1, 1, self.sa_pad, self.spec.dit_out_dim))

    def forward(self, pixel_values, input_ids, state, init_noise, **kwargs):
        s = self.spec
        if tuple(state.shape) != (1, 1, s.state_dim):
            raise ValueError(f"expected state [1, 1, {s.state_dim}]")
        if tuple(init_noise.shape) != (1, s.action_horizon, s.action_dim):
            raise ValueError(f"expected init_noise [1, {s.action_horizon}, {s.action_dim}]")
        return super().forward(pixel_values, input_ids, state, init_noise, **kwargs)
