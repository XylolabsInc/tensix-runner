# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The Nemotron-H and Nemotron-H-Puzzle export contract and DRAM plans.

Read the schedule, projection formats and shard headers before uploading any weights. Supports:
- Uniform Nemotron-H schedules (Nano 30B, Lightning 30B, dense Nano 4B).
- Heterogeneous Nemotron-H-Puzzle schedules (Bolt-74B-A9B) via `block_configs` with per-layer
  `(n_routed_experts, moe_intermediate_size, num_experts_per_tok)`, latent MoE projections
  (`fc1_latent_proj`, `fc2_latent_proj`) and a routed scale of 5.0.
"""

import math
from dataclasses import dataclass

from ..export import ExportError

TILE = 32
TILE_BYTES = {"bfp4": 576, "bfp8": 1088, "bf16": 2048, "fp32": 4096}
MAMBA, MOE, ATTENTION, MLP = "mamba", "moe", "attention", "mlp"
KINDS = {
    "M": MAMBA,
    "linear_attention": MAMBA,
    MAMBA: MAMBA,
    "E": MOE,
    MOE: MOE,
    "*": ATTENTION,
    "full_attention": ATTENTION,
    ATTENTION: ATTENTION,
    "-": MLP,
    MLP: MLP,
}
PROJECTIONS = {
    MAMBA: ("in_proj", "out_proj"),
    ATTENTION: ("q_proj", "k_proj", "v_proj", "o_proj"),
    MOE: (
        "experts.up_proj",
        "experts.down_proj",
        "shared_experts.up_proj",
        "shared_experts.down_proj",
    ),
    MLP: ("up_proj", "down_proj"),
}
LATENT_MOE_PROJECTIONS = (
    "fc1_latent_proj",
    "fc2_latent_proj",
    "experts.up_proj",
    "experts.down_proj",
    "shared_experts.up_proj",
    "shared_experts.down_proj",
)
MOE_FIELDS = {
    "n_routed_experts": 128,
    "num_experts_per_tok": 6,
    "n_shared_experts": 1,
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "routed_scaling_factor": 2.5,
    "moe_latent_size": None,
}


def _is_inf_limit(val):
    if val is None or val == math.inf:
        return True
    if isinstance(val, str) and val.lower() in ("inf", "infinity", "+inf", "+infinity"):
        return True
    if isinstance(val, dict) and list(val.keys()) == ["__float__"]:
        return str(val["__float__"]).lower() in ("inf", "infinity", "+inf", "+infinity")
    return False


def _valid_time_step_limit(val):
    if val is None:
        return True
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return float(val[0]) == 0.0 and _is_inf_limit(val[1])
    return False


def _puzzle_block_kind(bc):
    if not isinstance(bc, dict):
        raise ExportError(f"unsupported block_config: {bc!r}")
    kind = bc.get("block_type")
    if kind in KINDS:
        return KINDS[kind]
    raise ExportError(f"unsupported block_config (missing/unknown block_type): {bc!r}")


class Config:
    """Normalize uniform Nemotron-H and heterogeneous Puzzle schedules."""

    def __init__(self, tc):
        self.dim = tc["hidden_size"]
        self.vocab = tc["vocab_size"]
        self.puzzle = tc.get("model_type") in ("nemotron_h_puzzle", "nemotron_h_omni") or isinstance(
            tc.get("block_configs"), list
        )

        self.experts_by_layer = {}
        self.routed_by_layer = {}
        self.picks_by_layer = {}

        if self.puzzle:
            bcs = tc.get("block_configs")
            if not isinstance(bcs, list) or not bcs:
                raise ExportError(
                    f"block_configs: expected non-empty list, got {type(bcs).__name__}"
                )
            self.layers = len(bcs)
            if tc.get("num_hidden_layers") is not None and tc["num_hidden_layers"] != self.layers:
                raise ExportError(
                    f"num_hidden_layers={tc['num_hidden_layers']} disagrees with "
                    f"len(block_configs)={self.layers}"
                )
            self.types = tuple(_puzzle_block_kind(bc) for bc in bcs)
            lbt = tc.get("layers_block_type")
            if lbt is not None:
                try:
                    lbt_types = tuple(KINDS[k] for k in lbt)
                except KeyError as err:
                    raise NotImplementedError(
                        f"layers_block_type: unsupported mixer {err.args[0]!r}"
                    ) from err
                if lbt_types != self.types:
                    raise ExportError(
                        "conflicting layer schedules in block_configs and layers_block_type"
                    )
        else:
            self.layers = tc["num_hidden_layers"]
            previous = None
            for field in ("hybrid_override_pattern", "layers_block_type", "layer_types"):
                value = tc.get(field)
                if value is None:
                    continue
                try:
                    schedule = tuple(KINDS[k] for k in value)
                except KeyError as err:
                    raise NotImplementedError(
                        f"{field}: unsupported mixer {err.args[0]!r}"
                    ) from err
                if len(schedule) != self.layers:
                    raise ExportError(f"{field}: {len(schedule)} layers, expected {self.layers}")
                if previous and schedule != self.types:
                    raise ExportError(f"conflicting layer schedules in {field} and {previous}")
                self.types, previous = schedule, field
            if previous is None:
                raise ExportError("missing hybrid_override_pattern or layers_block_type")

        common_required = {
            "n_groups": 8,
            "ssm_state_size": 128,
            "conv_kernel": 4,
            "expand": 2,
            "mamba_hidden_act": "silu",
            "mamba_ssm_cache_dtype": "float32",
            "use_conv_bias": True,
            "use_bias": False,
            "attention_bias": False,
            "mlp_bias": False,
            "mamba_proj_bias": False,
            "n_shared_experts": 1,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "mlp_hidden_act": "relu2",
            "sliding_window": None,
            "residual_in_fp32": False,
            "num_nextn_predict_layers": 0,
            "tie_word_embeddings": False,
            "attention_dropout": 0,
            "hidden_dropout": 0,
        }
        if not self.puzzle:
            common_required.update(MOE_FIELDS)
        for field, want in common_required.items():
            if tc.get(field, want) != want:
                raise NotImplementedError(f"{field}={tc[field]!r}, expected {want!r}")
        for field in (
            "mtp_layers_block_type",
            "mtp_hybrid_override_pattern",
            "moe_gated",
            "gated_mlp",
        ):
            if tc.get(field):
                raise NotImplementedError(f"{field}={tc[field]!r}")
        for field in ("time_step_limit", "mamba_dt_limit"):
            limit = tc.get(field, (0, math.inf))
            valid = _valid_time_step_limit(limit) if self.puzzle else limit in ((0, math.inf), [0, math.inf])
            if not valid:
                raise NotImplementedError(f"{field}={tc[field]!r}")

        self.heads, self.kv_heads, self.head_dim = (
            tc[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim")
        )
        self.ssm_heads, self.channels, self.groups, self.state = (
            tc[k] for k in ("mamba_num_heads", "mamba_head_dim", "n_groups", "ssm_state_size")
        )
        self.inner = self.ssm_heads * self.channels
        self.group_state = self.groups * self.state
        self.conv = self.inner + 2 * self.group_state
        self.taps = tc["conv_kernel"]
        moe = MOE in self.types
        self.latent_size = tc.get("moe_latent_size") if self.puzzle else None
        if self.latent_size is not None:
            self.latent_size = int(self.latent_size)
            if self.latent_size <= 0 or self.latent_size % TILE:
                raise NotImplementedError(
                    f"moe_latent_size={self.latent_size}: expected positive multiple of {TILE}"
                )

        if self.puzzle:
            default_picks = tc.get("num_experts_per_tok")
            default_experts = tc.get("n_routed_experts")
            default_routed = tc.get("moe_intermediate_size")
            self.scale = float(tc.get("routed_scaling_factor", 5.0))
            if not (0.0 < self.scale < 16.0):
                raise NotImplementedError(
                    f"routed_scaling_factor={self.scale}: expected in (0, 16)"
                )
            for i, bc in enumerate(tc["block_configs"]):
                if self.types[i] != MOE:
                    continue
                raw_e = bc.get("n_routed_experts")
                if raw_e is None:
                    raw_e = default_experts
                raw_r = bc.get("moe_intermediate_size")
                if raw_r is None:
                    raw_r = default_routed
                raw_k = bc.get("num_experts_per_tok")
                if raw_k is None:
                    raw_k = default_picks
                if raw_e is None or raw_r is None or raw_k is None:
                    raise ExportError(
                        f"layer {i}: missing n_routed_experts, moe_intermediate_size, "
                        "or num_experts_per_tok in block_configs"
                    )
                e_i, r_i, k_i = int(raw_e), int(raw_r), int(raw_k)
                if e_i <= 0 or e_i > 1024:
                    raise NotImplementedError(f"layer {i}: n_routed_experts={e_i} outside 1..1024")
                if r_i <= 0 or r_i % TILE:
                    raise NotImplementedError(
                        f"layer {i}: moe_intermediate_size={r_i}: expected whole tiles"
                    )
                max_k = min(e_i, 15)
                if not 1 <= k_i <= max_k:
                    raise NotImplementedError(f"layer {i}: num_experts_per_tok={k_i} outside 1..{max_k}")
                self.experts_by_layer[i] = e_i
                self.routed_by_layer[i] = r_i
                self.picks_by_layer[i] = k_i
            self.experts = max(self.experts_by_layer.values(), default=0)
            fallback_picks = int(default_picks) if default_picks is not None else 9
            self.picks = max(self.picks_by_layer.values(), default=fallback_picks)
            self.routed = max(self.routed_by_layer.values(), default=TILE)
            self.shared = int(tc.get("moe_shared_expert_intermediate_size", TILE)) if moe else TILE
        else:
            self.experts = tc.get("n_routed_experts", MOE_FIELDS["n_routed_experts"]) if moe else 0
            self.picks = tc.get("num_experts_per_tok", MOE_FIELDS["num_experts_per_tok"])
            self.scale = tc.get("routed_scaling_factor", MOE_FIELDS["routed_scaling_factor"])
            self.routed = tc["moe_intermediate_size"] if moe else TILE
            self.shared = tc["moe_shared_expert_intermediate_size"] if moe else TILE
        # The validated time step limits are (0, infinity).
        self.dt_floor = None

        self.mlp = TILE
        if MLP in self.types:
            width = tc["intermediate_size"]
            if isinstance(width, list):
                if len(set(width)) != 1:
                    raise NotImplementedError(f"intermediate_size={width!r}: one width per layer")
                width = width[0]
            self.mlp = width
        self.eps = (
            tc.get("layer_norm_epsilon", tc.get("rms_norm_eps", 1e-5))
            if self.puzzle
            else tc["layer_norm_epsilon"]
        )
        if tc.get("norm_eps", self.eps) != self.eps:
            raise ExportError("norm_eps conflicts with layer_norm_epsilon")
        self.max_seq = tc["max_position_embeddings"]
        self.chunk = tc["chunk_size"]
        if MAMBA in self.types:
            if self.ssm_heads <= 0 or self.channels <= 0 or self.ssm_heads % self.groups:
                raise NotImplementedError(
                    f"mamba_num_heads={self.ssm_heads}, mamba_head_dim={self.channels}"
                )
            for field, width in (
                ("mamba_num_heads x mamba_head_dim", self.inner),
                ("mamba_num_heads x mamba_head_dim / n_groups", self.inner // self.groups),
            ):
                if width % TILE:
                    raise NotImplementedError(f"{field}={width}: expected whole tiles")
        if self.chunk <= 0 or self.chunk % TILE:
            raise NotImplementedError(f"chunk_size={self.chunk}: expected whole tiles")
        if not 0 < self.kv_heads <= self.heads <= 64 or self.heads % self.kv_heads:
            raise NotImplementedError(
                f"num_attention_heads={self.heads}, num_key_value_heads={self.kv_heads}"
            )
        for field in ("dim", "vocab", "head_dim", "routed", "shared", "mlp"):
            if getattr(self, field) <= 0 or getattr(self, field) % TILE:
                raise NotImplementedError(f"{field}={getattr(self, field)}: expected whole tiles")

    def layer_experts(self, layer):
        return self.experts_by_layer.get(layer, self.experts)

    def layer_routed(self, layer):
        return self.routed_by_layer.get(layer, self.routed)

    def layer_picks(self, layer):
        return self.picks_by_layer.get(layer, self.picks)

    def kernel_scan(self, kernels):
        """Whether tensix-kernels' conv and SSM scan take this geometry (tile-wide heads)."""
        return bool(kernels) and self.channels % TILE == 0

    def matrices(self, layer):
        """Manifest projection names, physical output/input widths and number of expert batches."""
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        kind = self.types[layer]
        if kind == MOE:
            n_exp = self.layer_experts(layer)
            routed = self.layer_routed(layer)
            exp_in = self.latent_size if self.latent_size is not None else self.dim
            if self.latent_size is not None:
                projs = LATENT_MOE_PROJECTIONS
                shapes = [
                    (exp_in, self.dim),
                    (self.dim, exp_in),
                    (routed, exp_in),
                    (exp_in, routed),
                    (self.shared, self.dim),
                    (self.dim, self.shared),
                ]
            else:
                projs = PROJECTIONS[MOE]
                shapes = [
                    (routed, exp_in),
                    (exp_in, routed),
                    (self.shared, self.dim),
                    (self.dim, self.shared),
                ]
            for proj, shape in zip(projs, shapes, strict=True):
                yield "mixer." + proj, shape, n_exp if proj.startswith("experts.") else 1
            return

        shapes = {
            MAMBA: [(self.inner + self.conv + self.ssm_heads, self.dim), (self.dim, self.inner)],
            ATTENTION: [(q, self.dim), (kv, self.dim), (kv, self.dim), (self.dim, q)],
            MLP: [(self.mlp, self.dim), (self.dim, self.mlp)],
        }
        for proj, shape in zip(PROJECTIONS[kind], shapes[kind], strict=True):
            yield "mixer." + proj, shape, 1

    def auxiliary(self, layer):
        """Layer-relative names, on-disk shapes and allowed safetensors dtypes."""
        yield "norm.weight", (self.dim,), ("BF16",)
        if self.types[layer] == MAMBA:
            yield "mixer.conv1d.weight", (self.conv, 1, self.taps), ("BF16",)
            yield "mixer.conv1d.bias", (self.conv,), ("BF16",)
            yield "mixer.norm.weight", (self.inner,), ("BF16",)
            yield "mixer.dt_bias", (self.ssm_heads,), ("BF16",)
            for name in ("A_log", "D"):
                yield "mixer." + name, (self.ssm_heads,), ("F32", "BF16")
        elif self.types[layer] == MOE:
            n_exp = self.layer_experts(layer)
            yield "mixer.gate.weight", (n_exp, self.dim), ("BF16",)
            yield "mixer.gate.e_score_correction_bias", (n_exp,), ("F32",)


def expert_proj(proj, number):
    """Insert the numeric expert ID before the projection direction."""
    family, direction = proj.rsplit(".", 1)
    return f"{family}.{number}.{direction}"


class Layout:
    """Validated header metadata for the export, including every routed expert in every layer."""

    def __init__(self, ex):
        from safetensors import SafetensorError

        self.cfg = c = Config(ex.text_config)
        self.formats = ex.formats
        self.payload = {}
        seen = set()

        def check(name, shape, allowed, fmt=None):
            if name not in ex.weight_map:
                raise ExportError(f"missing indexed tensor {name}")
            try:
                part = ex.part(name)
                actual, dtype = tuple(part.get_shape()), part.get_dtype()
            except (OSError, KeyError, SafetensorError) as err:
                raise ExportError(f"{name} in {ex.weight_map[name]}: {err}") from err
            if shape != actual or dtype not in allowed:
                raise ExportError(f"{name}: {actual} {dtype}, expected {shape} {allowed}")
            seen.add(name)
            size = math.prod(shape)
            return (
                size // (TILE * TILE) * TILE_BYTES[fmt]
                if fmt
                else size * (4 if dtype == "F32" else 2)
            )

        allowed_head_fmts = ("bf16", "bfp8") if c.puzzle else ("bf16",)
        if ex.head_format not in allowed_head_fmts or ex.head_name != "lm_head.weight":
            raise ExportError(
                f"lm_head must name untied lm_head.weight in {allowed_head_fmts}, "
                f"got {ex.head_name!r} ({ex.head_format!r})"
            )
        if ex.manifest.get("online_signs") is not None or ex.manifest.get("online_block", 0):
            raise ExportError("online_signs / online_block: online rotation")
        head_fmt = ex.head_format if ex.head_format != "bf16" else None
        self.head_bytes = (
            check(ex.embed_name, (c.vocab, c.dim), ("BF16",))
            + check(ex.head_name, (c.vocab, c.dim), ("BF16",), head_fmt)
            + check(ex.prefix + "norm_f.weight", (c.dim,), ("BF16",))
        )
        want = {(i, name) for i in range(c.layers) for name, _, _ in c.matrices(i)}
        if extra := set(ex.formats) - want:
            if any("gate_proj" in p or (not c.puzzle and "latent_proj" in p) for _, p in extra):
                raise NotImplementedError(f"unsupported expert projection {min(extra)}")
            raise ExportError(f"unexpected manifest projection {min(extra)} for the layer schedule")
        if missing := want - set(ex.formats):
            raise ExportError(f"missing manifest projection {min(missing)}")
        for i, kind in enumerate(c.types):
            if kind == ATTENTION and len({ex.formats[i, f"mixer.{a}_proj"] for a in "qkv"}) != 1:
                raise ExportError(f"layer {i}: conflicting mixer.q_proj, k_proj and v_proj formats")
            payload = 0
            for proj, shape, count in c.matrices(i):
                fmt = ex.formats[i, proj]
                if c.puzzle or kind == ATTENTION or proj == "mixer.out_proj":
                    allowed = ("bfp8",)
                else:
                    allowed = ("bfp4", "bfp8")
                if fmt not in allowed:
                    raise ExportError(f"layer {i} {proj}: format {fmt}, expected {allowed}")
                for e in range(count):
                    name = ex.name(i, expert_proj(proj, e) if proj.startswith("mixer.experts.") else proj)
                    payload += check(name, shape, ("BF16",), fmt)
            base = f"{ex.prefix}layers.{i}."
            for name, shape, allowed in c.auxiliary(i):
                payload += check(base + name, shape, allowed)
            self.payload[i] = payload
        if unexpected := ex.weight_map.keys() - seen:
            name = min(unexpected)
            if (
                name.endswith(".bias")
                or "gate_proj" in name
                or (not c.puzzle and "latent_proj" in name)
                or "mtp." in name
            ):
                raise NotImplementedError(f"unsupported tensor {name}")
            raise ExportError(f"unexpected indexed tensor {name}")

    def weight_bytes(self, layers, head):
        """Unpadded packed payload, counting the two independent vocabulary tables once each."""
        return sum(self.payload[i] for i in layers) + (self.head_bytes if head else 0)

    def plan(self, layers, head, max_seq, banks, kernels=False, wide_taps=False):
        """Peak per-bank DRAM, including page rounding, recurrent history and prompt workspaces."""
        plan, _ = self._plan_with_workspace(layers, head, max_seq, banks, kernels, wide_taps)
        return plan

    def _plan_with_workspace(self, layers, head, max_seq, banks, kernels=False, wide_taps=False):
        c = self.cfg
        allocations = []

        def pages(count, width):
            allocations.append(math.ceil(count / banks) * math.ceil(width / 64) * 64)

        def tiled(shape, fmt="bf16"):
            *batch, h, w = shape
            pages(math.prod(batch) * math.ceil(h / TILE) * math.ceil(w / TILE), TILE_BYTES[fmt])

        def norm(width):
            pages(width // TILE, TILE * 2)

        if head:
            pages(c.vocab, 2 * c.dim)
            if kernels:
                pages(c.vocab, 2 * c.dim)
                cols = math.ceil(c.vocab / (16 * TILE * banks)) * banks * TILE
                for _ in range(16):
                    tiled((c.dim, cols))
            else:
                tiled((c.dim, c.vocab))
            norm(c.dim)

        rows = min(max_seq, c.chunk)
        work = [(rows * c.dim * 8, rows * c.dim * 2)]
        if head:
            work.append((TILE * c.vocab * 4, TILE * c.vocab * 2))
        scan = c.kernel_scan(kernels)
        for i in layers:
            kind = c.types[i]
            norm(c.dim)
            for proj, (out, inp), batch in c.matrices(i):
                fmt = self.formats[i, proj]
                if kind == MAMBA and proj == "mixer.in_proj":
                    tiled((inp, c.inner), fmt)
                    tiled((inp, out - c.inner), fmt)
                elif kind == ATTENTION and proj in ("mixer.k_proj", "mixer.v_proj"):
                    continue
                elif kind == ATTENTION and proj == "mixer.q_proj":
                    tiled((inp, out + 2 * c.kv_heads * c.head_dim), fmt)
                else:
                    tiled((batch, inp, out), fmt)
            if kind == MAMBA:
                for j in range(c.taps + 2):
                    tiled((1, c.conv), "fp32" if wide_taps and not scan and j < c.taps else "bf16")
                if scan:
                    tiled((c.taps + 1, TILE, c.conv))
                tiled((c.ssm_heads, c.state, c.channels), "fp32")
                tiled((1, c.inner))
                if not scan:
                    for _ in range(2):
                        tiled((1, c.ssm_heads), "fp32")
                    tiled((c.ssm_heads, 1, 1), "fp32")
                state = c.ssm_heads * c.state * c.channels * 4
                work.append((8 * state + rows * c.conv * 32, max(state, TILE * c.conv * 4)))
            elif kind == ATTENTION:
                for _ in range(2):
                    tiled((c.kv_heads, max_seq, c.head_dim))
                pages(1, max_seq // TILE * 4)
                work.append(
                    (
                        rows * (c.heads + c.kv_heads) * c.head_dim * 16,
                        rows * (c.heads + 2 * c.kv_heads) * c.head_dim * 2,
                    )
                )
            elif kind == MLP:
                work.append((rows * (6 * c.mlp + 8 * c.dim), rows * 2 * c.mlp))
            else:
                n_exp = c.layer_experts(i)
                routed = c.layer_routed(i)
                tiled((c.dim, n_exp))
                tiled((1, n_exp), "fp32")
                tiled((1, n_exp), "fp32")
                work.append(
                    (
                        TILE * n_exp * (4 * routed + 12 * c.dim),
                        TILE * n_exp * max(2 * routed, 4 * c.dim),
                    )
                )
        largest = max(allocations, default=0)

        def per_bank(size):
            return math.ceil(size / (banks * 4096)) * 4096

        workspace = per_bank(max(total for total, _ in work))
        workspace_buffer = per_bank(max(buffer for _, buffer in work))
        plan = MemoryPlan(
            sum(allocations) + max(largest, workspace), max(largest, workspace_buffer)
        )
        return plan, (workspace, workspace_buffer)


@dataclass(frozen=True)
class MemoryPlan:
    required_per_bank: int
    contiguous_per_bank: int

    def admit(self, view):
        free = view.total_bytes_free_per_bank
        contiguous = view.largest_contiguous_bytes_free_per_bank
        if self.required_per_bank > free or self.contiguous_per_bank > contiguous:
            raise MemoryError(
                f"Nemotron-H DRAM per bank: required {self.required_per_bank} bytes, available "
                f"{free} bytes; largest allocation {self.contiguous_per_bank} bytes, "
                f"contiguous available {contiguous} bytes"
            )
