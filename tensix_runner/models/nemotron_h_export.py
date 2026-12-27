# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The Nemotron-H export contract and single-chip DRAM plan.

Read the schedule, projection formats and shard headers before uploading any weights. Expert
numbers are a batch dimension of each projection stack. Dense ReLU-squared MLP blocks ('-') take
one up and one down projection. The memory plan counts the selected
layers, optional vocabulary tables, live prompt rows and the largest upload in device pages.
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


class Config:
    """Normalize the raw Nano and Lightning schedules and validate the supported mixer modes."""

    def __init__(self, tc):
        self.dim = tc["hidden_size"]
        self.vocab = tc["vocab_size"]
        self.layers = tc["num_hidden_layers"]
        previous = None
        for field in ("hybrid_override_pattern", "layers_block_type", "layer_types"):
            value = tc.get(field)
            if value is None:
                continue
            try:
                schedule = tuple(KINDS[k] for k in value)
            except KeyError as err:
                raise NotImplementedError(f"{field}: unsupported mixer {err.args[0]!r}") from err
            if len(schedule) != self.layers:
                raise ExportError(f"{field}: {len(schedule)} layers, expected {self.layers}")
            if previous and schedule != self.types:
                raise ExportError(f"conflicting layer schedules in {field} and {previous}")
            self.types, previous = schedule, field
        if previous is None:
            raise ExportError("missing hybrid_override_pattern or layers_block_type")

        required = {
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
            **MOE_FIELDS,
            "mlp_hidden_act": "relu2",
            "sliding_window": None,
            "residual_in_fp32": False,
            "num_nextn_predict_layers": 0,
            "tie_word_embeddings": False,
            "attention_dropout": 0,
            "hidden_dropout": 0,
        }
        for field, want in required.items():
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
            if tc.get(field, (0, math.inf)) not in ((0, math.inf), [0, math.inf]):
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
        self.experts = tc.get("n_routed_experts", MOE_FIELDS["n_routed_experts"]) if moe else 0
        self.picks = tc.get("num_experts_per_tok", MOE_FIELDS["num_experts_per_tok"])
        self.scale = tc.get("routed_scaling_factor", MOE_FIELDS["routed_scaling_factor"])
        self.routed = tc["moe_intermediate_size"] if moe else TILE
        self.shared = tc["moe_shared_expert_intermediate_size"] if moe else TILE
        self.mlp = TILE
        if MLP in self.types:
            width = tc["intermediate_size"]
            if isinstance(width, list):
                if len(set(width)) != 1:
                    raise NotImplementedError(f"intermediate_size={width!r}: one width per layer")
                width = width[0]
            self.mlp = width
        self.eps = tc["layer_norm_epsilon"]
        if tc.get("norm_eps", self.eps) != self.eps:
            raise ExportError("norm_eps conflicts with layer_norm_epsilon")
        self.max_seq = tc["max_position_embeddings"]
        self.chunk = tc["chunk_size"]
        if MAMBA in self.types:
            # Heads x channels are free as long as every column block below is whole tiles.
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

    def kernel_scan(self, kernels):
        """Whether tensix-kernels' conv and SSM scan take this geometry (tile-wide heads)."""
        return bool(kernels) and self.channels % TILE == 0

    def matrices(self, layer):
        """Manifest projection names, physical output/input widths and number of expert batches."""
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        shapes = {
            MAMBA: [(self.inner + self.conv + self.ssm_heads, self.dim), (self.dim, self.inner)],
            ATTENTION: [(q, self.dim), (kv, self.dim), (kv, self.dim), (self.dim, q)],
            MOE: [
                (self.routed, self.dim),
                (self.dim, self.routed),
                (self.shared, self.dim),
                (self.dim, self.shared),
            ],
            MLP: [(self.mlp, self.dim), (self.dim, self.mlp)],
        }
        kind = self.types[layer]
        for proj, shape in zip(PROJECTIONS[kind], shapes[kind], strict=True):
            yield "mixer." + proj, shape, self.experts if proj.startswith("experts.") else 1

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
            yield "mixer.gate.weight", (self.experts, self.dim), ("BF16",)
            yield "mixer.gate.e_score_correction_bias", (self.experts,), ("F32",)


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

        if ex.head_format != "bf16" or ex.head_name != "lm_head.weight":
            raise ExportError("lm_head must name the untied bf16 lm_head.weight")
        if ex.manifest.get("online_signs") is not None or ex.manifest.get("online_block", 0):
            raise ExportError("online_signs / online_block: online rotation")
        self.head_bytes = sum(
            check(name, shape, ("BF16",))
            for name, shape in (
                (ex.embed_name, (c.vocab, c.dim)),
                (ex.head_name, (c.vocab, c.dim)),
                (ex.prefix + "norm_f.weight", (c.dim,)),
            )
        )
        want = {(i, name) for i in range(c.layers) for name, _, _ in c.matrices(i)}
        if extra := set(ex.formats) - want:
            if any("gate_proj" in p or "latent_proj" in p for _, p in extra):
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
                if kind == ATTENTION or proj == "mixer.out_proj":
                    allowed = ("bfp8",)
                elif count > 1:
                    allowed = ("bfp4", "bfp8")
                else:
                    allowed = ("bfp4", "bfp8")
                if fmt not in allowed:
                    raise ExportError(f"layer {i} {proj}: format {fmt}, expected {allowed}")
                for e in range(count):
                    name = ex.name(i, expert_proj(proj, e) if count > 1 else proj)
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
                or "latent_proj" in name
                or "mtp." in name
            ):
                raise NotImplementedError(f"unsupported tensor {name}")
            raise ExportError(f"unexpected indexed tensor {name}")

    def weight_bytes(self, layers, head):
        """Unpadded packed payload, counting the two independent vocabulary tables once each."""
        return sum(self.payload[i] for i in layers) + (self.head_bytes if head else 0)

    def plan(self, layers, head, max_seq, banks, kernels=False, wide_taps=False):
        """Peak per-bank DRAM, including page rounding, recurrent history and prompt workspaces.
        wide_taps: the stock convolution keeps fp32 taps (Wormhole)."""
        plan, _ = self._plan_with_workspace(layers, head, max_seq, banks, kernels, wide_taps)
        return plan

    def _plan_with_workspace(self, layers, head, max_seq, banks, kernels=False, wide_taps=False):
        c = self.cfg
        allocations = []

        def pages(count, width):
            # Each bank holds whole pages. DRAM buffers and row-major sticks are aligned.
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
                # DeviceHead pads and shards each of its 16 independent vocabulary blocks.
                cols = math.ceil(c.vocab / (16 * TILE * banks)) * banks * TILE
                for _ in range(16):
                    tiled((c.dim, cols))
            else:
                tiled((c.dim, c.vocab))
            norm(c.dim)

        rows = min(max_seq, c.chunk)
        # Peak live bytes and largest individual buffer at each phase of a prompt.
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
                for j in range(c.taps + 2):  # four taps, bias, three logical rows of history
                    tiled((1, c.conv), "fp32" if wide_taps and not scan and j < c.taps else "bf16")
                if scan:  # gdn_conv also packs the taps and bias for its reader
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
                # The bf16 up rows, their squared copy and the fp32 down accumulation.
                work.append((rows * (6 * c.mlp + 8 * c.dim), rows * 2 * c.mlp))
            else:
                tiled((c.dim, c.experts))
                tiled((1, c.experts), "fp32")
                tiled((1, c.experts), "fp32")  # expert ID row
                work.append(
                    (
                        TILE * c.experts * (4 * c.routed + 12 * c.dim),
                        TILE * c.experts * max(2 * c.routed, 4 * c.dim),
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
