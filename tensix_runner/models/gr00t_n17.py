# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""NVIDIA GR00T-N1.7-3B (Gr00tN1d7) vision-language-action policy on one Tensix chip.

Implements all five stages (24-block ViT + 3 deepstack + final merger, 16-layer Qwen3-VL language
backbone, vlln + 4-layer VL self-attention, embodiment state encoder, and 32-layer zero-RM pure-TILE
AlternateVLDiT 4-step Euler flow-matching head) with load-time head_dim 48->64 zero-padding,
persistent 64-row DiT sequence, hoisted cross-attention K/V, precomputed timestep/AdaLN/tau buffers,
selectable precision profiles ("safe", "lofi", "turbo"), and trace-capture parity.
"""

import math
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .. import ops, weights
from ..device import info
from ..export import ExportError
from ..rope import inv_freq
from .qwen3_vl_vision import axial_tables, patch_coordinates

TILE = 32
VISUAL = "backbone.model.model.visual."
LANGUAGE = "backbone.model.model.language_model."
ACTION_HEAD = "action_head."
VL_SA = ACTION_HEAD + "vl_self_attention.transformer_blocks."
DIT = ACTION_HEAD + "model.transformer_blocks."
PROFILES = ("safe", "lofi", "turbo")

_QUANTIZED_PATTERNS = (
    re.compile(
        r"^backbone\.model\.model\.visual\.(?:"
        r"blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12])|"
        r"(?:merger|deepstack_merger_list\.\d+)\.linear_fc[12]"
        r")\.weight$"
    ),
    re.compile(
        r"^backbone\.model\.model\.language_model\.layers\.\d+\.(?:"
        r"self_attn\.[qkvo]_proj|"
        r"mlp\.(?:gate|up|down)_proj"
        r")\.weight$"
    ),
    re.compile(
        r"^action_head\.vl_self_attention\.transformer_blocks\.\d+\.(?:"
        r"attn1\.(?:to_[qkv]|to_out\.0)|"
        r"ff\.net\.(?:0\.proj|2)"
        r")\.weight$"
    ),
    re.compile(
        r"^action_head\.model\.transformer_blocks\.\d+\.(?:"
        r"attn1\.(?:to_[qkv]|to_out\.0)|"
        r"ff\.net\.(?:0\.proj|2)"
        r")\.weight$"
    ),
)


def aligned(n, multiple=TILE):
    return -(-n // multiple) * multiple


def is_quantized_matrix(name):
    """Whether tensor name is one of GR00T-N1.7's 432 quantized 2D transformer linear matrices."""
    return any(pat.match(name) for pat in _QUANTIZED_PATTERNS)


@dataclass(frozen=True)
class ProfileSpec:
    """Fidelity and precision policy for GR00T-N1.7-3B forward execution."""

    name: str
    backbone_fidelity: str
    dit_fidelity: str
    dit_outlier_fc2_fidelity: str
    dit_inter_bf16: bool
    vit_native_ln_gelu: bool


def resolve_profile(profile="safe"):
    """Validate and resolve a GR00T precision profile ('safe', 'lofi', or 'turbo')."""
    if profile == "safe":
        return ProfileSpec("safe", "hifi4", "hifi2", "hifi4", False, False)
    if profile == "lofi":
        return ProfileSpec("lofi", "lofi", "lofi", "lofi", True, False)
    if profile == "turbo":
        return ProfileSpec("turbo", "lofi", "lofi", "lofi", True, True)
    raise ValueError(f"GR00T profile must be one of {PROFILES}, got {profile!r}")


class Gr00tConfig:
    """Validated Gr00tN1d7 configuration across vision, LM, VL self-attention and DiT."""

    def __init__(self, cfg):
        if cfg.get("model_type") != "Gr00tN1d7":
            raise ExportError(f"expected model_type='Gr00tN1d7', got {cfg.get('model_type')!r}")
        self.select_layer = cfg.get("select_layer", 16)
        if self.select_layer != 16:
            raise NotImplementedError(
                f"Gr00tN1d7 requires select_layer=16, got {self.select_layer}"
            )
        if not cfg.get("use_alternate_vl_dit", True):
            raise NotImplementedError("Gr00tN1d7 requires use_alternate_vl_dit=True")
        if cfg.get("use_future_tokens", False):
            raise NotImplementedError("Gr00tN1d7 with use_future_tokens=True is unsupported")
        self.num_inference_timesteps = cfg.get("num_inference_timesteps", 4)
        if (
            isinstance(self.num_inference_timesteps, bool)
            or not isinstance(self.num_inference_timesteps, int)
            or self.num_inference_timesteps < 1
        ):
            raise NotImplementedError(
                f"Gr00tN1d7 requires num_inference_timesteps >= 1, got {self.num_inference_timesteps!r}"
            )
        self.num_timestep_buckets = int(cfg.get("num_timestep_buckets", 1000))
        self.backbone_dim = int(cfg.get("backbone_embedding_dim", 2048))
        self.hidden_size = int(cfg.get("hidden_size", 1024))
        self.max_seq_len = int(cfg.get("max_seq_len", 1024))
        self.action_horizon = int(cfg.get("action_horizon", 40))
        self.max_action_dim = int(cfg.get("max_action_dim", 132))
        self.max_state_dim = int(cfg.get("max_state_dim", 132))
        self.max_num_embodiments = int(cfg.get("max_num_embodiments", 32))
        self.add_pos_embed = bool(cfg.get("add_pos_embed", True))
        self.exclude_state = bool(cfg.get("exclude_state", False))
        self.use_vlln = bool(cfg.get("use_vlln", True))
        self.use_vl_self_attention = bool(cfg.get("use_vl_self_attention", True))

        vl = cfg.get("vl_self_attention_cfg") or {}
        self.vl_layers = int(vl.get("num_layers", 4))
        self.vl_heads = int(vl.get("num_attention_heads", 32))
        self.vl_head_dim = int(vl.get("attention_head_dim", 64))
        self.vl_width = self.vl_heads * self.vl_head_dim

        dit = cfg.get("diffusion_model_cfg") or {}
        self.dit_layers = int(dit.get("num_layers", 32))
        self.dit_heads = int(dit.get("num_attention_heads", 32))
        self.dit_head_dim = int(dit.get("attention_head_dim", 48))
        self.dit_padded_head_dim = aligned(self.dit_head_dim, TILE)
        self.dit_width = self.dit_heads * self.dit_head_dim
        self.dit_padded_width = self.dit_heads * self.dit_padded_head_dim
        self.dit_output_dim = int(dit.get("output_dim", 1024))
        if not dit.get("interleave_self_attention", True):
            raise NotImplementedError("Gr00tN1d7 requires interleave_self_attention=True")
        if dit.get("norm_type", "ada_norm") != "ada_norm":
            raise NotImplementedError(
                f"Gr00tN1d7 requires norm_type='ada_norm', got {dit.get('norm_type')!r}"
            )

        # Cosmos-Reason2-2B / Qwen3-VL vision & LM defaults
        self.vis_depth = int(cfg.get("vision_depth", 24))
        self.vis_dim = int(cfg.get("vision_hidden_size", 1024))
        self.vis_heads = int(cfg.get("vision_num_heads", 16))
        self.vis_head_dim = self.vis_dim // self.vis_heads
        self.vis_deepstack_indexes = tuple(cfg.get("deepstack_visual_indexes", (5, 11, 17)))
        self.lm_heads = int(cfg.get("lm_num_attention_heads", 16))
        self.lm_kv_heads = int(cfg.get("lm_num_key_value_heads", 8))
        self.lm_head_dim = int(cfg.get("lm_head_dim", 128))
        self.lm_eps = float(cfg.get("lm_rms_norm_eps", 1e-6))
        self.lm_rope_theta = float(cfg.get("lm_rope_theta", 5000000.0))
        self.lm_mrope_section = tuple(cfg.get("lm_mrope_section", (24, 20, 20)))

    def validate_eid(self, eid):
        if (
            isinstance(eid, bool)
            or not isinstance(eid, int)
            or not 0 <= eid < self.max_num_embodiments
        ):
            raise NotImplementedError(
                f"embodiment id {eid!r} is outside 0..{self.max_num_embodiments - 1}"
            )


# --- Algebraic helpers (shared by load-time packing and host unit tests) -------------------------


def pad_dit_qkv_weight(w, num_heads=32, head_dim=48, padded_head_dim=64):
    """Zero-pad each DiT attention head output dimension from head_dim to padded_head_dim.

    Takes PyTorch [num_heads * head_dim, in_dim] and returns TT-NN [in_dim, num_heads * padded_head_dim].
    """
    pad = padded_head_dim - head_dim
    in_dim = w.shape[1]
    padded = F.pad(w.reshape(num_heads, head_dim, in_dim), (0, 0, 0, pad))
    return padded.reshape(num_heads * padded_head_dim, in_dim).T.contiguous()


def pad_dit_qkv_bias(b, num_heads=32, head_dim=48, padded_head_dim=64):
    """Zero-pad each DiT attention head bias from head_dim to padded_head_dim -> [1, 1, H * pad_d]."""
    pad = padded_head_dim - head_dim
    padded = F.pad(b.reshape(num_heads, head_dim), (0, pad))
    return padded.reshape(1, 1, num_heads * padded_head_dim).contiguous()


def pad_dit_out_weight(w, num_heads=32, head_dim=48, padded_head_dim=64):
    """Zero-pad DiT to_out.0 input head channels from head_dim to padded_head_dim.

    Takes PyTorch [out_dim, num_heads * head_dim] and returns TT-NN [num_heads * padded_head_dim, out_dim].
    """
    pad = padded_head_dim - head_dim
    out_dim = w.shape[0]
    padded = F.pad(w.reshape(out_dim, num_heads, head_dim), (0, pad))
    return padded.reshape(out_dim, num_heads * padded_head_dim).T.contiguous()


def fuse_dit_self_qkv(wq, bq, wk, bk, wv, bv, num_heads=32, head_dim=48, padded_head_dim=64):
    """Fuse head-padded [W_q, W_k, W_v] for odd DiT self-attention blocks."""
    w = torch.cat(
        [
            pad_dit_qkv_weight(wq, num_heads, head_dim, padded_head_dim),
            pad_dit_qkv_weight(wk, num_heads, head_dim, padded_head_dim),
            pad_dit_qkv_weight(wv, num_heads, head_dim, padded_head_dim),
        ],
        dim=1,
    )
    b = torch.cat(
        [
            pad_dit_qkv_bias(bq, num_heads, head_dim, padded_head_dim),
            pad_dit_qkv_bias(bk, num_heads, head_dim, padded_head_dim),
            pad_dit_qkv_bias(bv, num_heads, head_dim, padded_head_dim),
        ],
        dim=-1,
    )
    return w.contiguous(), b.contiguous()


def fuse_dit_cross_kv(wk, bk, wv, bv, num_heads=32, head_dim=48, padded_head_dim=64):
    """Fuse head-padded [W_k, W_v] for hoisted even DiT cross-attention blocks."""
    w = torch.cat(
        [
            pad_dit_qkv_weight(wk, num_heads, head_dim, padded_head_dim),
            pad_dit_qkv_weight(wv, num_heads, head_dim, padded_head_dim),
        ],
        dim=1,
    )
    b = torch.cat(
        [
            pad_dit_qkv_bias(bk, num_heads, head_dim, padded_head_dim),
            pad_dit_qkv_bias(bv, num_heads, head_dim, padded_head_dim),
        ],
        dim=-1,
    )
    return w.contiguous(), b.contiguous()


def preslice_rope_halves(cos, sin):
    """Pre-slice full-head RoPE tables into (cos_lo, cos_hi, sin_lo, sin_hi)."""
    half = cos.shape[-1] // 2
    return (
        cos[..., :half].contiguous(),
        cos[..., half:].contiguous(),
        sin[..., :half].contiguous(),
        sin[..., half:].contiguous(),
    )


def apply_rope_presliced_torch(x, rope_halves):
    """Apply pre-sliced RoPE halves in float32, bit-exact to x * cos + rotate_half(x) * sin."""
    cos_lo, cos_hi, sin_lo, sin_hi = rope_halves
    half = x.shape[-1] // 2
    x_lo, x_hi = x[..., :half], x[..., half:]
    out_lo = x_lo * cos_lo - x_hi * sin_lo
    out_hi = x_hi * cos_hi + x_lo * sin_hi
    return torch.cat([out_lo, out_hi], dim=-1)


def sinusoidal_embedding(value, dim, max_period=10000.0):
    """Standard half-dim cos/sin sinusoidal timestep projection (FP32)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32) / max(half, 1)
    )
    args = float(value) * freqs
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def split_action_encoder_w2(w2_eid, b2_eid, tau_embs):
    """Split embodiment W2 [2*D, D] into action-half [D, D] and per-step precomputed tau biases."""
    width = w2_eid.shape[1]
    if w2_eid.shape[0] != 2 * width:
        raise ValueError(f"expected W2 shape [2*D, D], got {tuple(w2_eid.shape)}")
    ae2_a_w = w2_eid[:width, :].float().contiguous()
    ae2_t_w = w2_eid[width:, :].float()
    b2 = b2_eid.float().reshape(1, 1, width)
    tau_biases = [
        (tau.float().reshape(1, 1, width) @ ae2_t_w + b2).contiguous() for tau in tau_embs
    ]
    return ae2_a_w, tau_biases


def block_adanorm_params(ada_out):
    """Block AdaNorm norm1.linear split: [0:D] = scale, [D:2D] = shift -> (scale + 1, shift)."""
    scale, shift = ada_out.chunk(2, dim=-1)
    return scale + 1.0, shift


def proj_out_adanorm_params(proj_out_1_out):
    """Output proj_out_1 split (swapped vs block AdaNorm!): [0:D] = shift, [D:2D] = scale."""
    shift, scale = proj_out_1_out.chunk(2, dim=-1)
    return scale + 1.0, shift


def build_dit_masks(seq_len_vl, image_token_mask, action_horizon=40):
    """Build static FP32 keep masks for LM causal, DiT self-attn, and alternating cross-attn."""
    sa_len = 1 + action_horizon
    sa_pad = aligned(sa_len, TILE)
    vl_pad = aligned(seq_len_vl, TILE)
    lm_causal_keep = torch.tril(torch.ones((1, 1, seq_len_vl, seq_len_vl), dtype=torch.float32))
    dit_sa_keep = torch.zeros((1, 1, sa_pad, sa_pad), dtype=torch.float32)
    dit_sa_keep[..., :sa_len] = 1.0
    img_mask = torch.as_tensor(image_token_mask, dtype=torch.float32).reshape(-1)
    if img_mask.numel() != seq_len_vl:
        raise ValueError(
            f"image_token_mask length {img_mask.numel()} does not match seq_len_vl {seq_len_vl}"
        )
    dit_img_keep = torch.zeros((1, 1, sa_pad, vl_pad), dtype=torch.float32)
    dit_non_img_keep = torch.zeros((1, 1, sa_pad, vl_pad), dtype=torch.float32)
    dit_img_keep[..., :seq_len_vl] = img_mask.view(1, 1, 1, seq_len_vl)
    dit_non_img_keep[..., :seq_len_vl] = (1.0 - img_mask).view(1, 1, 1, seq_len_vl)
    return {
        "lm_causal_keep": lm_causal_keep,
        "dit_sa_keep": dit_sa_keep,
        "dit_img_keep": dit_img_keep,
        "dit_non_img_keep": dit_non_img_keep,
    }


def cross_attention_mask_kind(block_index):
    """Return 'self' for odd blocks, 'non_image' for bi % 4 == 0, 'image' for bi % 4 == 2."""
    if block_index % 2 == 1:
        return "self"
    return "non_image" if block_index % 4 == 0 else "image"


def euler_step_update(actions, pred_vel, num_inference_timesteps=4):
    """Advance flow-matching actions by one Euler step: actions + (1 / N) * pred_vel."""
    return actions + (1.0 / float(num_inference_timesteps)) * pred_vel


def interpolate_vis_pos_embed(pos_table, grid_h, grid_w):
    """Bilinearly interpolate learned square ViT position table onto (grid_h, grid_w) in merge order."""
    table = pos_table.float()
    side = math.isqrt(table.shape[0])
    if side * side != table.shape[0]:
        raise ExportError(f"vision pos_embed must be a square grid, got {table.shape[0]} rows")
    rows, cols = patch_coordinates(grid_h, grid_w)
    ry = rows.float() * ((side - 1) / max(1, grid_h - 1))
    rx = cols.float() * ((side - 1) / max(1, grid_w - 1))
    y0, x0 = ry.floor().long(), rx.floor().long()
    y1, x1 = (y0 + 1).clamp(max=side - 1), (x0 + 1).clamp(max=side - 1)
    wy, wx = (ry - y0.float()).unsqueeze(-1), (rx - x0.float()).unsqueeze(-1)
    out = (
        table[y0 * side + x0] * (1.0 - wy) * (1.0 - wx)
        + table[y0 * side + x1] * (1.0 - wy) * wx
        + table[y1 * side + x0] * wy * (1.0 - wx)
        + table[y1 * side + x1] * wy * wx
    )
    return out.reshape(1, grid_h * grid_w, table.shape[-1]).contiguous()


def build_vis_rope_halves(grid_h, grid_w, head_dim):
    """Pre-slice 2D axial vision RoPE tables into (cos_lo, cos_hi, sin_lo, sin_hi) FP32 tensors."""
    rows, cols = patch_coordinates(grid_h, grid_w)
    cos_t, sin_t = axial_tables(max(grid_h, grid_w), head_dim)
    cos_half = torch.cat([cos_t[rows], cos_t[cols]], dim=-1)
    sin_half = torch.cat([sin_t[rows], sin_t[cols]], dim=-1)
    cos = torch.cat([cos_half, cos_half], dim=-1).reshape(1, 1, grid_h * grid_w, head_dim)
    sin = torch.cat([sin_half, sin_half], dim=-1).reshape(1, 1, grid_h * grid_w, head_dim)
    return preslice_rope_halves(cos, sin)


def build_image_scatter(seq_len_vl, image_token_mask):
    """Build static pure-TILE scatter matrix [1, S, N_img] and text keep column [1, S, 1]."""
    mask = [int(v) for v in image_token_mask]
    if len(mask) != seq_len_vl:
        raise ValueError(f"image_token_mask length {len(mask)} != seq_len_vl {seq_len_vl}")
    img_positions = [idx for idx, v in enumerate(mask) if v]
    scatter = torch.zeros((1, seq_len_vl, max(len(img_positions), 1)), dtype=torch.float32)
    for k, pos in enumerate(img_positions):
        scatter[0, pos, k] = 1.0
    txt_keep = torch.tensor([0.0 if v else 1.0 for v in mask], dtype=torch.float32).reshape(
        1, seq_len_vl, 1
    )
    return scatter, txt_keep, len(img_positions)


def quantized_matrices(export):
    """Yield (label, fmt, tensor_name) for all quantized GR00T-N1.7-3B 2D linear matrices."""
    variant = (getattr(export, "manifest", None) or {}).get("variant")
    if variant not in ("bfp4", "bfp8", "bf16"):
        folder = getattr(export, "root", None)
        variant = folder.name if folder is not None and folder.name in ("bfp4", "bfp8") else "bf16"
    for name in sorted(export.weight_map):
        if is_quantized_matrix(name):
            yield name, _resolve_matrix_fmt(export, name, variant), name


def _resolve_matrix_fmt(export, name, default_fmt):
    """Resolve the BFP format of a GR00T matrix from quant4.json or the export folder."""
    manifest = getattr(export, "manifest", None) or {}
    flat = manifest.get("formats")
    if isinstance(flat, dict) and name in flat:
        raw = flat[name]
        return {"bfloat4_b": "bfp4", "bfloat8_b": "bfp8", "bf16": "bf16"}.get(raw, raw)
    gl = manifest.get("global_linears")
    if isinstance(gl, dict) and name in gl:
        entry = gl[name]
        return entry["format"] if isinstance(entry, dict) else entry
    if name.startswith(LANGUAGE + "layers.") and hasattr(export, "formats"):
        rest = name.removeprefix(LANGUAGE + "layers.").removesuffix(".weight")
        layer_str, proj = rest.split(".", 1)
        if (int(layer_str), proj) in export.formats:
            return export.formats[(int(layer_str), proj)]
    if default_fmt in ("bfp4", "bfp8", "bf16"):
        return default_fmt
    return "bf16"


# --- On-device Gr00tN1d7 execution graph ---------------------------------------------------------


class Gr00tPolicy:
    """Device graph shared by the GR00T vision-language backbones and flow heads."""

    config_cls = Gr00tConfig

    def __init__(
        self,
        export,
        device,
        *,
        eid=0,
        embodiments=None,
        profile="safe",
        seq_len_vl=96,
        image_token_mask=None,
        vis_grid_hw=16,
    ):
        import ttnn

        self.tt = ttnn
        self.export = export
        self.device = device
        self.cfg = c = self.config_cls(export.config)
        self.profile = resolve_profile(profile)
        eids = sorted(set(embodiments if embodiments is not None else [eid]))
        for e in eids:
            c.validate_eid(e)
        self.default_eid = eid if eid in eids else eids[0]
        self.loaded_eids = tuple(eids)
        self.seq_len_vl = int(seq_len_vl)
        self.vl_pad = aligned(self.seq_len_vl, TILE)
        self.sa_len = 1 + c.action_horizon + getattr(c, "future_tokens", 0)
        self.sa_pad = aligned(self.sa_len, TILE)
        self.vis_grid_hw = int(vis_grid_hw)
        self._trace_id = None

        grid = device.compute_with_storage_grid_size()
        self.core_grid = ttnn.CoreGrid(y=grid.y, x=grid.x)
        self._check_dram_budget()

        variant = (getattr(export, "manifest", None) or {}).get("variant")
        if variant not in ("bfp4", "bfp8", "bf16"):
            folder = getattr(export, "root", None)
            variant = (
                folder.name if folder is not None and folder.name in ("bfp4", "bfp8") else "bf16"
            )
        self.default_fmt = variant

        self.dit_act_dt = ttnn.float32
        self.dit_inter_dt = ttnn.bfloat16 if self.profile.dit_inter_bf16 else ttnn.float32

        # Static zero buffers and masks for zero-RM pure-TILE DiT execution
        self._zero_sa_pad = self._put(
            torch.zeros((1, self.sa_pad - self.sa_len, c.dit_width), dtype=torch.float32),
            ttnn.float32,
        )
        self._dummy_dit_kv = self._put(
            torch.zeros((1, 1, self.sa_pad, 2 * c.dit_padded_head_dim), dtype=torch.bfloat16),
            ttnn.bfloat16,
        )
        self._dummy_dit_q = self._put(
            torch.zeros((1, 1, self.vl_pad, c.dit_padded_width), dtype=torch.bfloat16),
            ttnn.bfloat16,
        )
        if image_token_mask is None:
            image_token_mask = [1] * min(64, self.seq_len_vl) + [0] * max(0, self.seq_len_vl - 64)
        self.image_token_mask = [int(v) for v in image_token_mask]
        self._install_static_masks(self.image_token_mask)

        # Stream weights subsystem-by-subsystem onto device
        self._load_vision()
        self._load_language_backbone()
        self._load_vl_self_attention()
        self._load_embodiments_and_precompute()
        self._load_dit_and_precompute_adaln()

    def _check_dram_budget(self):
        view = self.tt.get_memory_view(self.device, self.tt.BufferType.DRAM)
        free = view.num_banks * view.total_bytes_free_per_bank
        if free <= 0:
            raise MemoryError(f"GR00T: no DRAM available on {info(self.device)}")

    def _put(self, tensor, dtype=None, *, row_major=False):
        t = self.tt
        dt = dtype or t.bfloat16
        return t.as_tensor(
            tensor.contiguous(),
            dtype=dt,
            layout=t.ROW_MAJOR_LAYOUT if row_major else t.TILE_LAYOUT,
            device=self.device,
            memory_config=t.DRAM_MEMORY_CONFIG,
        )

    def _put_matrix(self, w_in_out, fmt):
        """Upload a [in, out] matrix directly at its declared BFP/BF16 dtype."""
        t = self.tt
        return t.as_tensor(
            w_in_out.contiguous(),
            dtype=weights.dtype(fmt),
            layout=t.TILE_LAYOUT,
            device=self.device,
            memory_config=t.DRAM_MEMORY_CONFIG,
        )

    def _fmt(self, name):
        return _resolve_matrix_fmt(self.export, name, self.default_fmt)

    def _fused_fmt(self, pattern, projections):
        """A single packed tensor cannot represent two declared weight formats."""
        formats = {self._fmt(pattern.format(p)) for p in projections}
        if len(formats) != 1:
            raise ExportError(f"cannot fuse {pattern} with mixed formats {sorted(formats)}")
        return formats.pop()

    def _install_static_masks(self, image_token_mask):
        masks = build_dit_masks(self.seq_len_vl, image_token_mask, self.sa_len - 1)
        self.lm_causal_keep = self._put(masks["lm_causal_keep"], self.tt.float32)
        self.dit_sa_keep = self._put(masks["dit_sa_keep"], self.tt.float32)
        self.dit_img_keep = self._put(masks["dit_img_keep"], self.tt.float32)
        self.dit_non_img_keep = self._put(masks["dit_non_img_keep"], self.tt.float32)
        scatter, txt_keep, n_img = build_image_scatter(self.seq_len_vl, image_token_mask)
        self._img_scatter = self._put(scatter, self.tt.bfloat16)
        self._txt_keep_col = self._put(txt_keep, self.tt.float32)
        self._num_image_tokens = n_img

    # --- Low-level precision-guarded primitives -------------------------------------------------

    def _matmul(self, x, w, bias=None, *, fidelity="hifi4", hi_lo=False, out_dtype=None):
        t = self.tt
        cfg = ops.compute_config(fidelity, matmul=True, device=self.device)
        dt = out_dtype or (t.float32 if hi_lo else x.dtype)
        if hi_lo:
            x32 = x if x.dtype == t.float32 else t.typecast(x, t.float32)
            hi = t.typecast(x32, t.bfloat16)
            lo = t.typecast(t.subtract(x32, t.typecast(hi, t.float32)), t.bfloat16)
            y_hi = t.matmul(
                hi, w, dtype=t.float32, compute_kernel_config=cfg, core_grid=self.core_grid
            )
            y_lo = t.matmul(
                lo, w, dtype=t.float32, compute_kernel_config=cfg, core_grid=self.core_grid
            )
            y = t.add(y_hi, y_lo)
            t.deallocate(hi)
            t.deallocate(lo)
            t.deallocate(y_hi)
            t.deallocate(y_lo)
            if dt != t.float32:
                y_cast = t.typecast(y, dt)
                t.deallocate(y)
                y = y_cast
        else:
            x_in = x if x.dtype == t.bfloat16 else t.typecast(x, t.bfloat16)
            y = t.matmul(x_in, w, dtype=dt, compute_kernel_config=cfg, core_grid=self.core_grid)
        if bias is not None:
            b = bias if bias.dtype == y.dtype else t.typecast(bias, y.dtype)
            y = t.add(y, b)
        return y

    def _layer_norm_exact(self, x, weight=None, bias=None, eps=1e-5):
        t = self.tt
        x32 = x if x.dtype == t.float32 else t.typecast(x, t.float32)
        y = t.layer_norm(
            x32,
            epsilon=eps,
            compute_kernel_config=ops.compute_config("hifi4"),
        )
        if weight is not None:
            w = weight if weight.dtype == t.float32 else t.typecast(weight, t.float32)
            y = t.multiply(y, w)
        if bias is not None:
            b = bias if bias.dtype == t.float32 else t.typecast(bias, t.float32)
            y = t.add(y, b)
        return y

    def _rms_norm_exact(self, x, weight, eps=1e-6):
        t = self.tt
        x32 = x if x.dtype == t.float32 else t.typecast(x, t.float32)
        y = t.rms_norm(
            x32,
            epsilon=eps,
            compute_kernel_config=ops.compute_config("hifi4"),
        )
        if weight is not None:
            w = weight if weight.dtype == t.float32 else t.typecast(weight, t.float32)
            y = t.multiply(y, w)
        return y

    def _apply_rope_presliced(self, x, rope_halves):
        """Apply pre-sliced (cos_lo, cos_hi, sin_lo, sin_hi) FP32 TILE halves on device."""
        t = self.tt
        cos_lo, cos_hi, sin_lo, sin_hi = rope_halves
        x32 = x if x.dtype == t.float32 else t.typecast(x, t.float32)
        half = x32.shape[-1] // 2
        x_lo = x32[..., :half]
        x_hi = x32[..., half:]
        out_lo = t.subtract(t.multiply(x_lo, cos_lo), t.multiply(x_hi, sin_lo))
        out_hi = t.add(t.multiply(x_hi, cos_hi), t.multiply(x_lo, sin_hi))
        return t.concat([out_lo, out_hi], dim=-1)

    def _sdpa_exact(self, q, k_t, v, scale, keep_mask=None, fidelity="hifi4"):
        """Exact FP32 score + HiFi4 softmax + hi_lo prob @ V attention."""
        t = self.tt
        scores = self._matmul(q, k_t, fidelity=fidelity, hi_lo=True, out_dtype=t.float32)
        scores = t.multiply(scores, float(scale))
        if keep_mask is not None:
            penalty = t.multiply(t.subtract(keep_mask, 1.0), 1e30)
            scores = t.add(scores, penalty)
        prob = t.softmax(scores, dim=-1, compute_kernel_config=ops.compute_config("hifi4"))
        return self._matmul(prob, v, fidelity=fidelity, hi_lo=True, out_dtype=t.float32)

    def _sdpa_fast(self, q, k_t, v, scale, keep_mask=None, fidelity="hifi2"):
        """DiT fast SDPA: pre-transposed BF16 K^T, FP32 scores, HiFi4 softmax, BF16 prob @ V."""
        t = self.tt
        scores = self._matmul(q, k_t, fidelity=fidelity, hi_lo=False, out_dtype=t.float32)
        scores = t.multiply(scores, float(scale))
        if keep_mask is not None:
            penalty = t.multiply(t.subtract(keep_mask, 1.0), 1e30)
            scores = t.add(scores, penalty)
        prob = t.softmax(scores, dim=-1, compute_kernel_config=ops.compute_config("hifi4"))
        return self._matmul(
            t.typecast(prob, t.bfloat16),
            v,
            fidelity=fidelity,
            hi_lo=False,
            out_dtype=self.dit_inter_dt,
        )

    # --- Streaming loaders ----------------------------------------------------------------------

    def _load_vision(self):
        ex, c = self.export, self.cfg
        self.vis = {}
        patch_w = ex.get(VISUAL + "patch_embed.proj.weight").flatten(1).T
        self.vis["patch_w"] = self._put_matrix(patch_w, "bf16")
        self.vis["patch_b"] = self._put(ex.get(VISUAL + "patch_embed.proj.bias").reshape(1, 1, -1))
        pos = ex.get(VISUAL + "pos_embed.weight").float()
        self.vis_pos_embed = self._put(
            interpolate_vis_pos_embed(pos, self.vis_grid_hw, self.vis_grid_hw), self.tt.float32
        )
        self.vis_rope_halves = tuple(
            self._put(h, self.tt.float32)
            for h in build_vis_rope_halves(self.vis_grid_hw, self.vis_grid_hw, c.vis_head_dim)
        )
        self.vis["blocks"] = []
        for i in range(c.vis_depth):
            p = f"{VISUAL}blocks.{i}."
            self.vis["blocks"].append(
                {
                    "n1_w": self._put(
                        ex.get(p + "norm1.weight").reshape(1, 1, -1), self.tt.float32
                    ),
                    "n1_b": self._put(ex.get(p + "norm1.bias").reshape(1, 1, -1), self.tt.float32),
                    "qkv_w": self._put_matrix(
                        ex.get(p + "attn.qkv.weight").T, self._fmt(p + "attn.qkv.weight")
                    ),
                    "qkv_b": self._put(ex.get(p + "attn.qkv.bias").reshape(1, 1, -1)),
                    "proj_w": self._put_matrix(
                        ex.get(p + "attn.proj.weight").T, self._fmt(p + "attn.proj.weight")
                    ),
                    "proj_b": self._put(ex.get(p + "attn.proj.bias").reshape(1, 1, -1)),
                    "n2_w": self._put(
                        ex.get(p + "norm2.weight").reshape(1, 1, -1), self.tt.float32
                    ),
                    "n2_b": self._put(ex.get(p + "norm2.bias").reshape(1, 1, -1), self.tt.float32),
                    "fc1_w": self._put_matrix(
                        ex.get(p + "mlp.linear_fc1.weight").T,
                        self._fmt(p + "mlp.linear_fc1.weight"),
                    ),
                    "fc1_b": self._put(ex.get(p + "mlp.linear_fc1.bias").reshape(1, 1, -1)),
                    "fc2_w": self._put_matrix(
                        ex.get(p + "mlp.linear_fc2.weight").T,
                        self._fmt(p + "mlp.linear_fc2.weight"),
                    ),
                    "fc2_b": self._put(ex.get(p + "mlp.linear_fc2.bias").reshape(1, 1, -1)),
                }
            )
        self.vis["deepstack"] = [
            self._load_merger(f"{VISUAL}deepstack_merger_list.{j}.")
            for j in range(len(c.vis_deepstack_indexes))
        ]
        self.vis["merger"] = self._load_merger(VISUAL + "merger.")

    def _load_merger(self, prefix):
        ex = self.export
        return {
            "n_w": self._put(ex.get(prefix + "norm.weight").reshape(1, 1, -1), self.tt.float32),
            "n_b": self._put(ex.get(prefix + "norm.bias").reshape(1, 1, -1), self.tt.float32),
            "fc1_w": self._put_matrix(
                ex.get(prefix + "linear_fc1.weight").T, self._fmt(prefix + "linear_fc1.weight")
            ),
            "fc1_b": self._put(ex.get(prefix + "linear_fc1.bias").reshape(1, 1, -1)),
            "fc2_w": self._put_matrix(
                ex.get(prefix + "linear_fc2.weight").T, self._fmt(prefix + "linear_fc2.weight")
            ),
            "fc2_b": self._put(ex.get(prefix + "linear_fc2.bias").reshape(1, 1, -1)),
        }

    def _load_language_backbone(self, prefix=LANGUAGE, *, qk_norm=True):
        ex, c = self.export, self.cfg
        self.lm_embed = self._put(
            ex.get(prefix + "embed_tokens.weight").to(torch.bfloat16),
            self.tt.bfloat16,
            row_major=True,
        )
        self.lm_norm = self._put(ex.get(prefix + "norm.weight").reshape(1, 1, -1), self.tt.float32)
        self.lm_layers = []
        for i in range(c.select_layer):
            p = f"{prefix}layers.{i}."
            q_w = ex.get(p + "self_attn.q_proj.weight")
            k_w = ex.get(p + "self_attn.k_proj.weight")
            v_w = ex.get(p + "self_attn.v_proj.weight")
            rep = c.lm_heads // c.lm_kv_heads
            if rep > 1:
                k_w = (
                    k_w.reshape(c.lm_kv_heads, c.lm_head_dim, -1)
                    .repeat_interleave(rep, dim=0)
                    .reshape(c.lm_heads * c.lm_head_dim, -1)
                )
                v_w = (
                    v_w.reshape(c.lm_kv_heads, c.lm_head_dim, -1)
                    .repeat_interleave(rep, dim=0)
                    .reshape(c.lm_heads * c.lm_head_dim, -1)
                )
            qkv_fmt = self._fused_fmt(p + "self_attn.{}_proj.weight", "qkv")
            gate_w = ex.get(p + "mlp.gate_proj.weight")
            up_w = ex.get(p + "mlp.up_proj.weight")
            gu_fmt = self._fused_fmt(p + "mlp.{}_proj.weight", ("gate", "up"))
            self.lm_layers.append(
                {
                    "in_norm": self._put(
                        ex.get(p + "input_layernorm.weight").reshape(1, 1, -1), self.tt.float32
                    ),
                    "post_norm": self._put(
                        ex.get(p + "post_attention_layernorm.weight").reshape(1, 1, -1),
                        self.tt.float32,
                    ),
                    "q_norm": self._put(
                        ex.get(p + "self_attn.q_norm.weight").reshape(1, 1, 1, -1), self.tt.float32
                    )
                    if qk_norm
                    else None,
                    "k_norm": self._put(
                        ex.get(p + "self_attn.k_norm.weight").reshape(1, 1, 1, -1), self.tt.float32
                    )
                    if qk_norm
                    else None,
                    "qkv_w": self._put_matrix(torch.cat([q_w, k_w, v_w], dim=0).T, qkv_fmt),
                    "o_w": self._put_matrix(
                        ex.get(p + "self_attn.o_proj.weight").T,
                        self._fmt(p + "self_attn.o_proj.weight"),
                    ),
                    "gate_up_w": self._put_matrix(torch.cat([gate_w, up_w], dim=0).T, gu_fmt),
                    "gate_dim": gate_w.shape[0],
                    "down_w": self._put_matrix(
                        ex.get(p + "mlp.down_proj.weight").T, self._fmt(p + "mlp.down_proj.weight")
                    ),
                }
            )
        # Pre-sliced 1D/3D mRoPE halves for default sequential positions
        pos = torch.arange(self.seq_len_vl, dtype=torch.float32)
        freqs = inv_freq(c.lm_head_dim, c.lm_rope_theta)
        ang = torch.outer(pos, freqs)
        emb = torch.cat([ang, ang], dim=-1).reshape(1, 1, self.seq_len_vl, c.lm_head_dim)
        self.lm_rope_halves = tuple(
            self._put(h, self.tt.float32) for h in preslice_rope_halves(emb.cos(), emb.sin())
        )

    def _load_vl_self_attention(self):
        ex, c = self.export, self.cfg
        self.vlln_w = self._put(
            ex.get(ACTION_HEAD + "vlln.weight").reshape(1, 1, -1), self.tt.float32
        )
        self.vlln_b = self._put(
            ex.get(ACTION_HEAD + "vlln.bias").reshape(1, 1, -1), self.tt.float32
        )
        self.vl_blocks = []
        for i in range(c.vl_layers):
            p = f"{VL_SA}{i}."
            qkv_w = torch.cat(
                [ex.get(p + f"attn1.to_{k}.weight") for k in ("q", "k", "v")], dim=0
            ).T
            qkv_b = torch.cat(
                [ex.get(p + f"attn1.to_{k}.bias") for k in ("q", "k", "v")], dim=0
            ).reshape(1, 1, -1)
            self.vl_blocks.append(
                {
                    "n1_w": self._put(
                        ex.get(p + "norm1.weight").reshape(1, 1, -1), self.tt.float32
                    ),
                    "n1_b": self._put(ex.get(p + "norm1.bias").reshape(1, 1, -1), self.tt.float32),
                    "n3_w": self._put(
                        ex.get(p + "norm3.weight").reshape(1, 1, -1), self.tt.float32
                    ),
                    "n3_b": self._put(ex.get(p + "norm3.bias").reshape(1, 1, -1), self.tt.float32),
                    "qkv_w": self._put_matrix(
                        qkv_w, self._fused_fmt(p + "attn1.to_{}.weight", "qkv")
                    ),
                    "qkv_b": self._put(qkv_b, self.tt.float32),
                    "o_w": self._put_matrix(
                        ex.get(p + "attn1.to_out.0.weight").T,
                        self._fmt(p + "attn1.to_out.0.weight"),
                    ),
                    "o_b": self._put(
                        ex.get(p + "attn1.to_out.0.bias").reshape(1, 1, -1), self.tt.float32
                    ),
                    "fc1_w": self._put_matrix(
                        ex.get(p + "ff.net.0.proj.weight").T, self._fmt(p + "ff.net.0.proj.weight")
                    ),
                    "fc1_b": self._put(
                        ex.get(p + "ff.net.0.proj.bias").reshape(1, 1, -1), self.tt.float32
                    ),
                    "fc2_w": self._put_matrix(
                        ex.get(p + "ff.net.2.weight").T, self._fmt(p + "ff.net.2.weight")
                    ),
                    "fc2_b": self._put(
                        ex.get(p + "ff.net.2.bias").reshape(1, 1, -1), self.tt.float32
                    ),
                }
            )

    def _load_embodiments_and_precompute(self):
        ex, c = self.export, self.cfg
        pos_w = ex.get(ACTION_HEAD + "position_embedding.weight")[: c.action_horizon]
        self.act_pos_embed = self._put(
            pos_w.float().reshape(1, c.action_horizon, -1), self.tt.float32
        )

        # Per-step action sinusoidal tau embeddings (dim = dit_width)
        tau_embs = [
            sinusoidal_embedding(
                (step / c.num_inference_timesteps) * c.num_timestep_buckets, c.dit_width
            )
            for step in range(c.num_inference_timesteps)
        ]

        se1_w = ex.get(ACTION_HEAD + "state_encoder.layer1.W")
        se1_b = ex.get(ACTION_HEAD + "state_encoder.layer1.b")
        se2_w = ex.get(ACTION_HEAD + "state_encoder.layer2.W")
        se2_b = ex.get(ACTION_HEAD + "state_encoder.layer2.b")
        ae1_w = ex.get(ACTION_HEAD + "action_encoder.W1.W")
        ae1_b = ex.get(ACTION_HEAD + "action_encoder.W1.b")
        ae2_w = ex.get(ACTION_HEAD + "action_encoder.W2.W")
        ae2_b = ex.get(ACTION_HEAD + "action_encoder.W2.b")
        ae3_w = ex.get(ACTION_HEAD + "action_encoder.W3.W")
        ae3_b = ex.get(ACTION_HEAD + "action_encoder.W3.b")
        ad1_w = ex.get(ACTION_HEAD + "action_decoder.layer1.W")
        ad1_b = ex.get(ACTION_HEAD + "action_decoder.layer1.b")
        ad2_w = ex.get(ACTION_HEAD + "action_decoder.layer2.W")
        ad2_b = ex.get(ACTION_HEAD + "action_decoder.layer2.b")

        self.embodiments = {}
        for eid in self.loaded_eids:
            ae2_a_w, tau_biases = split_action_encoder_w2(ae2_w[eid], ae2_b[eid], tau_embs)
            self.embodiments[eid] = {
                "se1_w": self._put_matrix(se1_w[eid], "bf16"),
                "se1_b": self._put(se1_b[eid].float().reshape(1, 1, -1), self.tt.float32),
                "se2_w": self._put_matrix(se2_w[eid], "bf16"),
                "se2_b": self._put(se2_b[eid].float().reshape(1, 1, -1), self.tt.float32),
                "ae1_w": self._put_matrix(ae1_w[eid], "bf16"),
                "ae1_b": self._put(ae1_b[eid].float().reshape(1, 1, -1), self.tt.float32),
                "ae2_a_w": self._put_matrix(ae2_a_w.to(torch.bfloat16), "bf16"),
                "ae2_tau_b": [self._put(tb, self.tt.float32) for tb in tau_biases],
                "ae3_w": self._put_matrix(ae3_w[eid], "bf16"),
                "ae3_b": self._put(ae3_b[eid].float().reshape(1, 1, -1), self.tt.float32),
                "ad1_w": self._put_matrix(ad1_w[eid], "bf16"),
                "ad1_b": self._put(ad1_b[eid].float().reshape(1, 1, -1), self.tt.float32),
                "ad2_w": self._put_matrix(ad2_w[eid], "bf16"),
                "ad2_b": self._put(ad2_b[eid].float().reshape(1, 1, -1), self.tt.float32),
            }

    def _dit_time(self, step):
        bucket = (step / self.cfg.num_inference_timesteps) * self.cfg.num_timestep_buckets
        return self._put(sinusoidal_embedding(bucket, 256).reshape(1, 1, 256), self.tt.float32)

    def _load_dit_and_precompute_adaln(self):
        ex, c, t = self.export, self.cfg, self.tt
        # Evaluate timestep_encoder on device in FP32 HiFi4, then deallocate its weights
        ts_p = ACTION_HEAD + "model.timestep_encoder.timestep_embedder."
        ts1_w = self._put_matrix(ex.get(ts_p + "linear_1.weight").T, "bf16")
        ts1_b = self._put(ex.get(ts_p + "linear_1.bias").float().reshape(1, 1, -1), t.float32)
        ts2_w = self._put_matrix(ex.get(ts_p + "linear_2.weight").T, "bf16")
        ts2_b = self._put(ex.get(ts_p + "linear_2.bias").float().reshape(1, 1, -1), t.float32)
        temb_silus = []
        for step in range(c.num_inference_timesteps):
            s_in = self._dit_time(step)
            h = t.silu(self._matmul(s_in, ts1_w, ts1_b, fidelity="hifi4", hi_lo=True))
            temb = self._matmul(h, ts2_w, ts2_b, fidelity="hifi4", hi_lo=True)
            temb_silus.append(t.silu(temb))
            t.deallocate(s_in)
            t.deallocate(h)
            t.deallocate(temb)
        for tmp in (ts1_w, ts1_b, ts2_w, ts2_b):
            t.deallocate(tmp)

        # Precompute output AdaLN (swapped order: shift first, scale second), then deallocate proj_out_1
        po1_w = self._put_matrix(ex.get(ACTION_HEAD + "model.proj_out_1.weight").T, "bf16")
        po1_b = self._put(
            ex.get(ACTION_HEAD + "model.proj_out_1.bias").float().reshape(1, 1, -1), t.float32
        )
        self.out_adaln = []
        for temb_silu in temb_silus:
            po1 = self._matmul(temb_silu, po1_w, po1_b, fidelity="hifi4", hi_lo=True)
            out_shift = po1[..., : c.dit_width]
            out_scale_p1 = t.add(po1[..., c.dit_width :], 1.0)
            self.out_adaln.append((out_scale_p1, out_shift))
            t.deallocate(po1)
        t.deallocate(po1_w)
        t.deallocate(po1_b)
        self.proj_out_2_w = self._put_matrix(
            ex.get(ACTION_HEAD + "model.proj_out_2.weight").T, "bf16"
        )
        self.proj_out_2_b = self._put(
            ex.get(ACTION_HEAD + "model.proj_out_2.bias").float().reshape(1, 1, -1), t.float32
        )

        # Load all 32 DiT blocks with head_dim 48 -> 64 zero-padding and precomputed block AdaLN
        self.dit_blocks = []
        for bi in range(c.dit_layers):
            p = f"{DIT}{bi}."
            ada_w = self._put_matrix(ex.get(p + "norm1.linear.weight").T, "bf16")
            ada_b = self._put(ex.get(p + "norm1.linear.bias").float().reshape(1, 1, -1), t.float32)
            step_adaln = []
            for temb_silu in temb_silus:
                ada = self._matmul(temb_silu, ada_w, ada_b, fidelity="hifi4", hi_lo=True)
                scale_p1 = t.add(ada[..., : c.dit_width], 1.0)
                shift = ada[..., c.dit_width :]
                if self.dit_inter_dt != t.float32:
                    scale_p1 = t.typecast(scale_p1, self.dit_inter_dt)
                    shift = t.typecast(shift, self.dit_inter_dt)
                step_adaln.append((scale_p1, shift))
                t.deallocate(ada)
            t.deallocate(ada_w)
            t.deallocate(ada_b)

            wq, bq = ex.get(p + "attn1.to_q.weight"), ex.get(p + "attn1.to_q.bias")
            wk, bk = ex.get(p + "attn1.to_k.weight"), ex.get(p + "attn1.to_k.bias")
            wv, bv = ex.get(p + "attn1.to_v.weight"), ex.get(p + "attn1.to_v.bias")
            wo, bo = ex.get(p + "attn1.to_out.0.weight"), ex.get(p + "attn1.to_out.0.bias")
            attn_fmt = self._fused_fmt(p + "attn1.to_{}.weight", "qkv" if bi % 2 else "kv")
            o_fmt = self._fmt(p + "attn1.to_out.0.weight")
            blk = {
                "index": bi,
                "adaln": step_adaln,
                "o_w": self._put_matrix(
                    pad_dit_out_weight(wo, c.dit_heads, c.dit_head_dim, c.dit_padded_head_dim),
                    o_fmt,
                ),
                "o_b": self._put(bo.float().reshape(1, 1, -1), t.float32),
                "fc1_w": self._put_matrix(
                    ex.get(p + "ff.net.0.proj.weight").T, self._fmt(p + "ff.net.0.proj.weight")
                ),
                "fc1_b": self._put(
                    ex.get(p + "ff.net.0.proj.bias").float().reshape(1, 1, -1), t.float32
                ),
                "fc2_w": self._put_matrix(
                    ex.get(p + "ff.net.2.weight").T, self._fmt(p + "ff.net.2.weight")
                ),
                "fc2_b": self._put(
                    ex.get(p + "ff.net.2.bias").float().reshape(1, 1, -1), t.float32
                ),
            }
            if bi % 2 == 1:
                qkv_w, qkv_b = fuse_dit_self_qkv(
                    wq, bq, wk, bk, wv, bv, c.dit_heads, c.dit_head_dim, c.dit_padded_head_dim
                )
                blk["qkv_w"] = self._put_matrix(qkv_w, attn_fmt)
                blk["qkv_b"] = self._put(qkv_b, self.dit_inter_dt)
            else:
                blk["q_w"] = self._put_matrix(
                    pad_dit_qkv_weight(wq, c.dit_heads, c.dit_head_dim, c.dit_padded_head_dim),
                    self._fmt(p + "attn1.to_q.weight"),
                )
                blk["q_b"] = self._put(
                    pad_dit_qkv_bias(bq, c.dit_heads, c.dit_head_dim, c.dit_padded_head_dim),
                    self.dit_inter_dt,
                )
                kv_w, kv_b = fuse_dit_cross_kv(
                    wk, bk, wv, bv, c.dit_heads, c.dit_head_dim, c.dit_padded_head_dim
                )
                blk["kv_w"] = self._put_matrix(kv_w, attn_fmt)
                blk["kv_b"] = self._put(kv_b, t.bfloat16)
            self.dit_blocks.append(blk)
        for temb_silu in temb_silus:
            t.deallocate(temb_silu)

    # --- Forward stages -------------------------------------------------------------------------

    def _vit_norm(self, x, weight, bias):
        t = self.tt
        if self.profile.vit_native_ln_gelu:
            return t.layer_norm(
                x,
                weight=weight,
                bias=bias,
                epsilon=1e-6,
                compute_kernel_config=ops.compute_config("hifi4"),
            )
        return self._layer_norm_exact(x, weight, bias, eps=1e-6)

    def _vit_gelu(self, x):
        return self.tt.gelu(x) if self.profile.vit_native_ln_gelu else ops.gelu_tanh(x)

    def _run_merger(self, x, merger, *, postshuffle):
        t, c, fid = self.tt, self.cfg, self.profile.backbone_fidelity
        n_merged = x.shape[-2] // 4
        if postshuffle:
            h = t.reshape(x, (1, n_merged, 4 * c.vis_dim))
            h = self._layer_norm_exact(h, merger["n_w"], merger["n_b"], eps=1e-6)
        else:
            h = self._layer_norm_exact(x, merger["n_w"], merger["n_b"], eps=1e-6)
            h = t.reshape(h, (1, n_merged, 4 * c.vis_dim))
        h = t.gelu(
            self._matmul(h, merger["fc1_w"], merger["fc1_b"], fidelity=fid, hi_lo=True),
            fast_and_approximate_mode=False,
        )
        return self._matmul(h, merger["fc2_w"], merger["fc2_b"], fidelity=fid, hi_lo=True)

    def _run_vision(self, pixel_values, collect=None):
        """Stage 1: 24-block ViT + 3 post-shuffle deepstack mergers + final pre-shuffle merger."""
        t, c, fid = self.tt, self.cfg, self.profile.backbone_fidelity
        x = t.add(
            self._matmul(
                pixel_values, self.vis["patch_w"], self.vis["patch_b"], fidelity=fid, hi_lo=True
            ),
            self.vis_pos_embed,
        )
        n_patch = x.shape[-2]
        scale = c.vis_head_dim**-0.5
        tap_to_idx = {tap: idx for idx, tap in enumerate(c.vis_deepstack_indexes)}
        deepstack = [None] * len(c.vis_deepstack_indexes)
        for i, blk in enumerate(self.vis["blocks"]):
            h = self._vit_norm(x, blk["n1_w"], blk["n1_b"])
            qkv = self._matmul(h, blk["qkv_w"], blk["qkv_b"], fidelity=fid, hi_lo=True)
            qkv4 = t.reshape(t.typecast(qkv, t.bfloat16), (1, 1, n_patch, 3 * c.vis_dim))
            q, k, v = t.experimental.nlp_create_qkv_heads(
                qkv4,
                num_heads=c.vis_heads,
                num_kv_heads=c.vis_heads,
                transpose_k_heads=False,
                memory_config=t.DRAM_MEMORY_CONFIG,
            )
            q = self._apply_rope_presliced(q, self.vis_rope_halves)
            k = self._apply_rope_presliced(k, self.vis_rope_halves)
            a = self._sdpa_exact(q, t.transpose(k, -2, -1), v, scale, fidelity=fid)
            merged = t.reshape(
                t.experimental.nlp_concat_heads(
                    t.typecast(a, t.bfloat16), memory_config=t.DRAM_MEMORY_CONFIG
                ),
                (1, n_patch, c.vis_dim),
            )
            x = t.add(
                x, self._matmul(merged, blk["proj_w"], blk["proj_b"], fidelity=fid, hi_lo=True)
            )
            h2 = self._vit_norm(x, blk["n2_w"], blk["n2_b"])
            ff = self._vit_gelu(
                self._matmul(h2, blk["fc1_w"], blk["fc1_b"], fidelity=fid, hi_lo=True)
            )
            x = t.add(x, self._matmul(ff, blk["fc2_w"], blk["fc2_b"], fidelity=fid, hi_lo=True))
            if i in tap_to_idx:
                j = tap_to_idx[i]
                ds = self._run_merger(x, self.vis["deepstack"][j], postshuffle=True)
                deepstack[j] = ds
                if collect is not None:
                    collect[f"vision_deepstack_{j}"] = ds
        image_embeds = self._run_merger(x, self.vis["merger"], postshuffle=False)
        if collect is not None:
            collect["vision_pooler"] = image_embeds
        return image_embeds, deepstack

    def _run_language_backbone(self, input_ids, image_embeds, deepstack, collect=None):
        """Causal language backbone with optional visual injection at intermediate layers."""
        t, c, fid = self.tt, self.cfg, self.profile.backbone_fidelity
        h = t.embedding(input_ids, self.lm_embed, layout=t.TILE_LAYOUT)
        h = t.reshape(t.typecast(h, t.float32), (1, self.seq_len_vl, c.backbone_dim))
        if self._num_image_tokens > 0 and image_embeds is not None:
            spliced = self._matmul(self._img_scatter, image_embeds, fidelity="hifi4", hi_lo=True)
            h = t.add(t.multiply(h, self._txt_keep_col), spliced)
        scale = c.lm_head_dim**-0.5
        lm_width = c.lm_heads * c.lm_head_dim
        for i, layer in enumerate(self.lm_layers):
            h_norm = self._rms_norm_exact(h, layer["in_norm"], c.lm_eps)
            qkv = self._matmul(h_norm, layer["qkv_w"], fidelity=fid, hi_lo=True)
            qkv4 = t.reshape(t.typecast(qkv, t.bfloat16), (1, 1, self.seq_len_vl, 3 * lm_width))
            q, k, v = t.experimental.nlp_create_qkv_heads(
                qkv4,
                num_heads=c.lm_heads,
                num_kv_heads=c.lm_heads,
                transpose_k_heads=False,
                memory_config=t.DRAM_MEMORY_CONFIG,
            )
            if layer["q_norm"] is not None:
                q = self._rms_norm_exact(q, layer["q_norm"], c.lm_eps)
                k = self._rms_norm_exact(k, layer["k_norm"], c.lm_eps)
            q = self._apply_rope_presliced(q, self.lm_rope_halves)
            k = self._apply_rope_presliced(k, self.lm_rope_halves)
            a = self._sdpa_exact(
                q, t.transpose(k, -2, -1), v, scale, self.lm_causal_keep, fidelity=fid
            )
            merged = t.reshape(
                t.experimental.nlp_concat_heads(
                    t.typecast(a, t.bfloat16), memory_config=t.DRAM_MEMORY_CONFIG
                ),
                (1, self.seq_len_vl, lm_width),
            )
            h = t.add(h, self._matmul(merged, layer["o_w"], fidelity=fid, hi_lo=True))
            h2 = self._rms_norm_exact(h, layer["post_norm"], c.lm_eps)
            gu = self._matmul(h2, layer["gate_up_w"], fidelity=fid, hi_lo=True)
            gd = layer["gate_dim"]
            mlp_act = t.multiply(t.silu(gu[..., :gd]), gu[..., gd:])
            h = t.add(h, self._matmul(mlp_act, layer["down_w"], fidelity=fid, hi_lo=True))
            if (
                self._num_image_tokens > 0
                and deepstack
                and i < len(deepstack)
                and deepstack[i] is not None
            ):
                h = t.add(
                    h, self._matmul(self._img_scatter, deepstack[i], fidelity="hifi4", hi_lo=True)
                )
            if collect is not None:
                collect[f"lm_hs_{i:02d}"] = h
        out = self._rms_norm_exact(h, self.lm_norm, c.lm_eps)
        if collect is not None:
            collect[f"lm_hs_{c.select_layer:02d}"] = out
            collect["backbone_features"] = out
        return out

    def _run_vl_self_attention(self, backbone_features, collect=None):
        t, c, fid = self.tt, self.cfg, self.profile.backbone_fidelity
        vl = self._layer_norm_exact(backbone_features, self.vlln_w, self.vlln_b, eps=1e-5)
        if collect is not None:
            collect["vlln_out"] = vl
        scale = c.vl_head_dim**-0.5
        for i, blk in enumerate(self.vl_blocks):
            h = self._layer_norm_exact(vl, blk["n1_w"], blk["n1_b"], eps=1e-5)
            qkv = self._matmul(h, blk["qkv_w"], blk["qkv_b"], fidelity=fid, hi_lo=True)
            qkv4 = t.reshape(t.typecast(qkv, t.bfloat16), (1, 1, qkv.shape[-2], qkv.shape[-1]))
            q, k_t, v = t.experimental.nlp_create_qkv_heads(
                qkv4,
                num_heads=c.vl_heads,
                num_kv_heads=c.vl_heads,
                transpose_k_heads=True,
                memory_config=t.DRAM_MEMORY_CONFIG,
            )
            a = self._sdpa_exact(q, k_t, v, scale, fidelity=fid)
            merged = t.reshape(
                t.experimental.nlp_concat_heads(
                    t.typecast(a, t.bfloat16), memory_config=t.DRAM_MEMORY_CONFIG
                ),
                (1, vl.shape[-2], c.vl_width),
            )
            vl = t.add(vl, self._matmul(merged, blk["o_w"], blk["o_b"], fidelity=fid, hi_lo=True))
            h2 = self._layer_norm_exact(vl, blk["n3_w"], blk["n3_b"], eps=1e-5)
            ff = ops.gelu_tanh(
                self._matmul(h2, blk["fc1_w"], blk["fc1_b"], fidelity=fid, hi_lo=True)
            )
            vl = t.add(vl, self._matmul(ff, blk["fc2_w"], blk["fc2_b"], fidelity=fid, hi_lo=True))
            if collect is not None:
                collect[f"vl_sa_{i:02d}"] = vl
        return vl

    def _hoist_dit_cross_kv(self, vl):
        """Compute and cache (k_T, v) for the even DiT blocks before the Euler loop."""
        t, c = self.tt, self.cfg
        vl_bf = t.typecast(vl, t.bfloat16)
        if self.vl_pad != self.seq_len_vl:
            pad_z = self._put(
                torch.zeros((1, self.vl_pad - self.seq_len_vl, vl.shape[-1]), dtype=torch.bfloat16),
                t.bfloat16,
            )
            vl_bf = t.concat([vl_bf, pad_z], dim=1)
        hoisted = {}
        for blk in self.dit_blocks:
            bi = blk["index"]
            if bi % 2 != 0:
                continue
            kv = self._matmul(
                vl_bf, blk["kv_w"], blk["kv_b"], fidelity=self.profile.dit_fidelity, hi_lo=False
            )
            kv4 = t.reshape(kv, (1, 1, self.vl_pad, 2 * c.dit_padded_width))
            _, k_t, v = t.experimental.nlp_create_qkv_heads(
                self._dummy_dit_q,
                kv4,
                num_heads=c.dit_heads,
                num_kv_heads=c.dit_heads,
                transpose_k_heads=True,
                memory_config=t.DRAM_MEMORY_CONFIG,
            )
            hoisted[bi] = (k_t, v)
        return hoisted

    def _dit_step(self, sa, hoisted_kv, step, collect=None):
        t, c = self.tt, self.cfg
        attn_scale = c.dit_head_dim**-0.5
        for blk in self.dit_blocks:
            bi = blk["index"]
            scale_p1, shift = blk["adaln"][step]
            sn = t.add(
                t.multiply(
                    self._layer_norm_exact(sa, eps=1e-5),
                    t.typecast(scale_p1, t.float32) if scale_p1.dtype != t.float32 else scale_p1,
                ),
                t.typecast(shift, t.float32) if shift.dtype != t.float32 else shift,
            )
            sn_in = sn if sn.dtype == self.dit_inter_dt else t.typecast(sn, self.dit_inter_dt)
            if bi % 2 == 1:
                qkv = self._matmul(
                    sn_in,
                    blk["qkv_w"],
                    blk["qkv_b"],
                    fidelity=self.profile.dit_fidelity,
                    hi_lo=False,
                    out_dtype=t.bfloat16,
                )
                qkv4 = t.reshape(qkv, (1, 1, self.sa_pad, 3 * c.dit_padded_width))
                q64, k64_t, v64 = t.experimental.nlp_create_qkv_heads(
                    qkv4,
                    num_heads=c.dit_heads,
                    num_kv_heads=c.dit_heads,
                    transpose_k_heads=True,
                    memory_config=t.DRAM_MEMORY_CONFIG,
                )
                a64 = self._sdpa_fast(
                    q64, k64_t, v64, attn_scale, self.dit_sa_keep, self.profile.dit_fidelity
                )
            else:
                q_lin = self._matmul(
                    sn_in,
                    blk["q_w"],
                    blk["q_b"],
                    fidelity=self.profile.dit_fidelity,
                    hi_lo=False,
                    out_dtype=t.bfloat16,
                )
                q4 = t.reshape(q_lin, (1, 1, self.sa_pad, c.dit_padded_width))
                q64, _, _ = t.experimental.nlp_create_qkv_heads(
                    q4,
                    self._dummy_dit_kv,
                    num_heads=c.dit_heads,
                    num_kv_heads=1,
                    transpose_k_heads=False,
                    memory_config=t.DRAM_MEMORY_CONFIG,
                )
                k_t, v = hoisted_kv[bi]
                keep = self.dit_non_img_keep if bi % 4 == 0 else self.dit_img_keep
                a64 = self._sdpa_fast(q64, k_t, v, attn_scale, keep, self.profile.dit_fidelity)
            merged = t.reshape(
                t.experimental.nlp_concat_heads(
                    t.typecast(a64, t.bfloat16), memory_config=t.DRAM_MEMORY_CONFIG
                ),
                (1, self.sa_pad, c.dit_padded_width),
            )
            sa = t.add(
                sa,
                self._matmul(
                    merged,
                    blk["o_w"],
                    blk["o_b"],
                    fidelity=self.profile.dit_fidelity,
                    hi_lo=False,
                    out_dtype=t.float32,
                ),
            )
            fn = self._layer_norm_exact(sa, eps=1e-5)
            outlier = 12 <= bi <= 25
            fc1_dt = t.float32 if outlier else self.dit_inter_dt
            ff = ops.gelu_tanh(
                self._matmul(
                    fn,
                    blk["fc1_w"],
                    blk["fc1_b"],
                    fidelity=self.profile.dit_fidelity,
                    hi_lo=outlier,
                    out_dtype=fc1_dt,
                )
            )
            fc2_fid = (
                self.profile.dit_outlier_fc2_fidelity if outlier else self.profile.dit_fidelity
            )
            sa = t.add(
                sa,
                self._matmul(
                    ff,
                    blk["fc2_w"],
                    blk["fc2_b"],
                    fidelity=fc2_fid,
                    hi_lo=outlier,
                    out_dtype=t.float32,
                ),
            )
            if collect is not None and bi in (0, 7, 15, 23, 31):
                collect[f"step{step}_dit_{bi:02d}"] = sa[:, : self.sa_len, :]

        out_scale_p1, out_shift = self.out_adaln[step]
        sa_out = t.add(t.multiply(self._layer_norm_exact(sa, eps=1e-6), out_scale_p1), out_shift)
        dit_out = self._matmul(
            sa_out, self.proj_out_2_w, self.proj_out_2_b, fidelity="hifi4", hi_lo=True
        )
        return dit_out

    def _run_dit_euler(self, vl, state_features, init_noise, emb, collect=None):
        """Run all num_inference_timesteps Euler steps in pure TILE layout with zero RM transitions."""
        t, c = self.tt, self.cfg
        hoisted_kv = self._hoist_dit_cross_kv(vl)
        actions = init_noise if init_noise.dtype == t.float32 else t.typecast(init_noise, t.float32)

        for step in range(c.num_inference_timesteps):
            a_emb = self._matmul(actions, emb["ae1_w"], emb["ae1_b"], fidelity="hifi4", hi_lo=True)
            a_h = t.silu(
                self._matmul(
                    a_emb, emb["ae2_a_w"], emb["ae2_tau_b"][step], fidelity="hifi4", hi_lo=True
                )
            )
            act_feat = t.add(
                self._matmul(a_h, emb["ae3_w"], emb["ae3_b"], fidelity="hifi4", hi_lo=True),
                self.act_pos_embed,
            )
            if collect is not None:
                collect[f"step{step}_action_enc"] = act_feat
            # Keep the prefix, action rows and masked padding in a single tiled sequence.
            sa = t.concat([state_features, act_feat, self._zero_sa_pad], dim=1)

            dit_out = self._dit_step(sa, hoisted_kv, step, collect)
            dec_h = t.relu(
                self._matmul(dit_out, emb["ad1_w"], emb["ad1_b"], fidelity="hifi4", hi_lo=True)
            )
            pred_rows = self._matmul(
                dec_h, emb["ad2_w"], emb["ad2_b"], fidelity="hifi4", hi_lo=True
            )
            first = self.sa_len - c.action_horizon
            pred_vel = t.slice(pred_rows, [0, first, 0], [1, self.sa_len, c.max_action_dim])
            actions = euler_step_update(actions, pred_vel, c.num_inference_timesteps)
            if collect is not None:
                collect[f"step{step}_dit_out"] = dit_out[:, : self.sa_len, :]
                collect[f"step{step}_pred_vel"] = pred_vel
                collect[f"step{step}_actions"] = actions
        return actions

    def forward(
        self,
        pixel_values,
        input_ids,
        state,
        init_noise,
        *,
        eid=None,
        collect_stages=False,
        backbone_features=None,
    ):
        """Run the policy on device with optional intermediate tensors for comparison."""
        eid = self.default_eid if eid is None else eid
        self.cfg.validate_eid(eid)
        if eid not in self.embodiments:
            raise ValueError(f"embodiment {eid} was not loaded (loaded: {self.loaded_eids})")
        emb = self.embodiments[eid]
        collect = {} if collect_stages else None
        if backbone_features is None:
            image_embeds, deepstack = self._run_vision(pixel_values, collect)
            backbone_features = self._run_language_backbone(
                input_ids, image_embeds, deepstack, collect
            )
        vl = self._run_vl_self_attention(backbone_features, collect)
        st_h = self.tt.relu(
            self._matmul(state, emb["se1_w"], emb["se1_b"], fidelity="hifi4", hi_lo=True)
        )
        state_features = self._matmul(
            st_h, emb["se2_w"], emb["se2_b"], fidelity="hifi4", hi_lo=True
        )
        if collect is not None:
            collect["state_features"] = state_features
        if getattr(self, "future_tokens", None) is not None:
            state_features = self.tt.concat([state_features, self.future_tokens], dim=1)
        actions = self._run_dit_euler(vl, state_features, init_noise, emb, collect)
        if collect is not None:
            return actions, collect
        return actions

    def forward_traced(self, *args, **kwargs):
        """Capture and replay forward() inside one TT-NN trace with exception-safe cleanup."""
        t = self.tt
        if self._trace_id is None:
            tid = t.begin_trace_capture(self.device, cq_id=0)
            try:
                self._trace_out = self.forward(*args, **kwargs)
            except BaseException:
                t.end_trace_capture(self.device, tid, cq_id=0)
                t.release_trace(self.device, tid)
                raise
            t.end_trace_capture(self.device, tid, cq_id=0)
            self._trace_id = tid
            return self._trace_out
        t.execute_trace(self.device, self._trace_id, cq_id=0, blocking=False)
        return self._trace_out

    def release_trace(self):
        if self._trace_id is not None:
            self.tt.release_trace(self.device, self._trace_id)
            self._trace_id = None


class Gr00tN1d7(Gr00tPolicy):
    """GR00T-N1.7-3B with the Qwen3-VL vision and language backbone."""
