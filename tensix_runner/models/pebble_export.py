# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Pebble config and tensor headers. Validation here does not read tensor values."""

import math

from ..export import ExportError

TILE = 32
ARCHITECTURES = {"pebble_10m": "Pebble10MLM", "pebble_25m": "PebbleForCausalLM"}
MAMBA_EPS = 1e-5


def aligned(width):
    return -(-width // TILE) * TILE


def _unsupported(field, value):
    raise NotImplementedError(f"Pebble {field}={value!r}")


def _known(config, keys, prefix=""):
    for key in sorted(config.keys() - set(keys)):
        _unsupported(prefix + key, config[key])


class Config:
    def __init__(self, config):
        _known(
            config,
            (
                "model_type",
                "architectures",
                "auto_map",
                "transformers_version",
                "torch_dtype",
                "dtype",
                "bos_token_id",
                "eos_token_id",
                "pad_token_id",
                "vocab_size",
                "hidden_size",
                "intermediate_size",
                "num_hidden_layers",
                "num_attention_heads",
                "block_pattern",
                "hybrid_ratio",
                "max_position_embeddings",
                "rms_norm_eps",
                "tie_word_embeddings",
                "mamba2",
                "attention",
            ),
        )
        self.model_type = config["model_type"]
        arch = ARCHITECTURES.get(self.model_type)
        if arch is None:
            _unsupported("model_type", self.model_type)
        if config.get("architectures", [arch]) != [arch]:
            _unsupported("architectures", config["architectures"])
        auto_map = config.get("auto_map", {})
        classes = {
            "AutoConfig": "configuration_pebble.PebbleConfig",
            "AutoModelForCausalLM": "modeling_pebble.PebbleForCausalLM",
        }
        if not isinstance(auto_map, dict):
            _unsupported("auto_map", auto_map)
        for key, value in auto_map.items():
            if key not in classes or value != classes[key]:
                _unsupported(f"auto_map.{key}", value)
        for field in ("dtype", "torch_dtype"):
            if config.get(field, "float32") != "float32":
                _unsupported(field, config[field])

        def integer(data, key, default=None, *, prefix="", multiple=1):
            value = data.get(key, default)
            if type(value) is not int or value < 1 or value % multiple:
                _unsupported(prefix + key, value)
            return value

        def positive(data, key, default, prefix=""):
            value = data.get(key, default)
            if type(value) not in (int, float) or not 0 < value < math.inf:
                _unsupported(prefix + key, value)
            return value

        self.dim = integer(config, "hidden_size", multiple=TILE)
        self.intermediate = integer(config, "intermediate_size", multiple=TILE)
        self.layers = integer(config, "num_hidden_layers")
        self.heads = integer(config, "num_attention_heads")
        self.head_dim = self.dim // self.heads
        if self.dim % self.heads or self.head_dim % 2 or self.heads > TILE:
            _unsupported("num_attention_heads", self.heads)
        self.tile_head = aligned(self.head_dim)
        self.vocab = integer(config, "vocab_size", multiple=TILE)
        self.max_positions = integer(config, "max_position_embeddings")
        self.eps = positive(config, "rms_norm_eps", 1e-6)
        self.tied = config.get("tie_word_embeddings", True)
        if type(self.tied) is not bool:
            _unsupported("tie_word_embeddings", self.tied)

        self.schedule = tuple("mmma"[i % 4] for i in range(self.layers))
        pattern = config.get("block_pattern")
        # Upstream uses i % 4. Its default eight-block label also occurs in shortened configs.
        if (
            pattern is not None
            and pattern != "mmma|mmma"
            and (not isinstance(pattern, str) or tuple(pattern.replace("|", "")) != self.schedule)
        ):
            _unsupported("block_pattern", pattern)
        ratio = config.get("hybrid_ratio", "3:1 mamba2:attention")
        if ratio != "3:1 mamba2:attention":
            _unsupported("hybrid_ratio", ratio)

        attention = config.get("attention", {})
        if not isinstance(attention, dict):
            _unsupported("attention", attention)
        _known(attention, ("rope_theta", "is_causal"), "attention.")
        if attention.get("is_causal", True) is not True:
            _unsupported("attention.is_causal", attention["is_causal"])
        self.theta = positive(attention, "rope_theta", 10000.0, "attention.")

        mamba = config.get("mamba2", {})
        if not isinstance(mamba, dict):
            _unsupported("mamba2", mamba)
        _known(mamba, ("d_state", "d_conv", "expand", "headdim", "use_mem_eff_path"), "mamba2.")
        if type(mamba.get("use_mem_eff_path", True)) is not bool:
            _unsupported("mamba2.use_mem_eff_path", mamba["use_mem_eff_path"])
        self.state = integer(mamba, "d_state", 128, prefix="mamba2.", multiple=TILE)
        self.taps = integer(mamba, "d_conv", 4, prefix="mamba2.")
        if self.taps != 4:
            _unsupported("mamba2.d_conv", self.taps)
        self.inner = self.dim * integer(mamba, "expand", 2, prefix="mamba2.")
        default_channels = 96 if self.model_type == "pebble_10m" else 64
        self.channels = integer(mamba, "headdim", default_channels, prefix="mamba2.", multiple=TILE)
        if self.inner % self.channels:
            _unsupported("mamba2.headdim", self.channels)
        self.ssm_heads = self.inner // self.channels
        self.groups = 1  # Mamba2's default ngroups in the upstream constructor
        self.group_state = self.state
        self.conv = self.inner + 2 * self.state
        self.in_width = self.inner + self.conv + self.ssm_heads

    def check_context(self, length):
        if length > self.max_positions:
            raise NotImplementedError(
                f"Pebble max_position_embeddings={self.max_positions}: {length} positions requested"
            )

    def layer_tensors(self, kind):
        d, m = self.dim, self.intermediate
        if kind == "a":
            return (
                ("ln1.weight", (d,), "F32"),
                ("ln2.weight", (d,), "F32"),
                ("wqkv.weight", (3 * d, d), "BF16"),
                ("wo.weight", (d, d), "BF16"),
                ("fc1.weight", (m, d), "BF16"),
                ("fc2.weight", (d, m), "BF16"),
            )
        h = self.ssm_heads
        return (
            ("ln.weight", (d,), "F32"),
            ("mixer.A_log", (h,), "F32"),
            ("mixer.D", (h,), "F32"),
            ("mixer.dt_bias", (h,), "F32"),
            ("mixer.norm.weight", (self.inner,), "F32"),
            ("mixer.conv1d.weight", (self.conv, 1, self.taps), "F32"),
            ("mixer.conv1d.bias", (self.conv,), "F32"),
            ("mixer.in_proj.weight", (self.in_width, d), "F32"),
            ("mixer.out_proj.weight", (d, self.inner), "BF16"),
        )


def validate(export):
    """Check every declared matrix's precision, plus the float32 tensor names and shapes."""
    c = export.pebble
    head = (c.vocab, c.dim)
    specs = {"wte.weight": (head, "F32"), "lnf.weight": ((c.dim,), "F32")}
    if not c.tied or "lm_head.weight" in export.weight_map:
        specs["lm_head.weight"] = (head, "F32")
    formats = {}
    expected = set()
    _known(
        export.manifest,
        ("model", "variant", "method", "quantized_tensors", "formats"),
        "quant4.json.",
    )
    declared = export.manifest.get("formats")
    if not isinstance(declared, dict):
        raise ExportError("Pebble quant4.json requires a formats map")
    for i, kind in enumerate(c.schedule):
        for suffix, shape, dtype in c.layer_tensors(kind):
            name = f"blocks.{i}.{suffix}"
            specs[name] = (shape, dtype)
            if dtype == "BF16":
                expected.add(name)
                fmt = declared.get(name)
                if fmt not in ("bf16", "bfp4", "bfp8"):
                    raise ExportError(f"Pebble quant4.json: {name} has unsupported format {fmt!r}")
                rec = (export.records or {}).get(name)
                if rec and (rec["format"] != fmt or rec["orientation"] != "transposed"):
                    raise ExportError(f"Pebble {name}: packed record disagrees with quant4.json")
                formats[i, suffix.removesuffix(".weight")] = fmt
            elif suffix == "mixer.in_proj.weight":
                formats[i, "mixer.in_proj"] = "fp32"
    extra = (export.weight_map.keys() - specs.keys()) | (declared.keys() - expected)
    if extra:
        raise ExportError(f"Pebble unexpected tensors or formats: {', '.join(sorted(extra))}")
    for name, (shape, dtype) in specs.items():
        if name not in export.weight_map:
            raise ExportError(f"Pebble missing tensor {name}")
        if tuple(export.shape(name)) != shape or export.dtype(name) != dtype:
            raise ExportError(f"Pebble {name}: expected {dtype} {shape}")
    return formats
