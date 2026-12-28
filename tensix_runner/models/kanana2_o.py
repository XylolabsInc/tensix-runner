# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Kanana-2-O's text decoder (`kanana2_o`, `kanana2_o_text`) on one chip, for text prompts only.

The vision tower, audio tower and projectors are not loaded. The text decoder is Qwen3's: grouped
KV heads with explicit head_dim (128, 32 heads on hidden size 1280), per-head q_norm and k_norm
before RoPE, no biases or attention gate, SwiGLU MLP and tied embeddings. Layers alternate
sliding-window attention (default RoPE) and full attention (YaRN with its attention factor). For
text prompts the three M-RoPE position axes are equal, so interleaved M-RoPE reduces exactly to
plain RoPE per attention kind."""

import math

from .. import ops
from ..device import planned_decode
from ..export import ExportError
from ..rope import HfRope, inv_freq, yarn_gain, yarn_inv_freq
from .qwen3 import TILE, Config, Qwen3, Qwen3Layer

FULL, SLIDING = "full_attention", "sliding_attention"
KINDS = (FULL, SLIDING)
ARCHITECTURES = ("Kanana2OForConditionalGeneration",)
REQUIRED = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "rms_norm_eps",
    "vocab_size",
    "max_position_embeddings",
    "layer_types",
    "rope_parameters",
)
DEFAULT_ROPE_KEYS = {"rope_type", "rope_theta"}
YARN_ROPE_KEYS = DEFAULT_ROPE_KEYS | {"factor", "original_max_position_embeddings"}


def _positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def _positive_int(value):
    return type(value) is int and value > 0


def _rope_kind(kind, spec):
    """(theta, (factor, original_max) or None, cos and sin gain) of one attention kind."""
    if not isinstance(spec, dict):
        raise ExportError(f"kanana2_o {kind} RoPE: expected a mapping")
    how = spec.get("rope_type")
    if how not in ("default", "yarn"):
        raise NotImplementedError(f"kanana2_o {kind} RoPE: rope_type {how!r}")
    allowed = YARN_ROPE_KEYS if how == "yarn" else DEFAULT_ROPE_KEYS
    extra = set(spec) - allowed
    if extra:
        raise NotImplementedError(
            f"kanana2_o {kind} RoPE: unsupported keys {', '.join(sorted(extra))}"
        )
    theta = spec.get("rope_theta")
    if not _positive(theta) or theta == 1:
        raise ExportError(f"kanana2_o {kind} RoPE: rope_theta must be positive and not 1")
    if how == "default":
        return float(theta), None, 1.0
    factor = spec.get("factor")
    if not _positive(factor) or factor < 1.0:
        raise NotImplementedError(f"kanana2_o {kind} RoPE: factor must be >= 1, got {factor!r}")
    original = spec.get("original_max_position_embeddings")
    if not _positive_int(original):
        raise NotImplementedError(
            f"kanana2_o {kind} RoPE: original_max_position_embeddings {original!r}"
        )
    return float(theta), (float(factor), original), float(yarn_gain(float(factor)))


def rope_parameters(tc):
    """{kind: (theta, (factor, original_max) or None, gain)} for the kinds in layer_types."""
    if tc.get("rope_scaling") is not None:
        raise NotImplementedError("kanana2_o: rope_scaling is not supported (use rope_parameters)")
    raw = tc.get("rope_parameters")
    if not isinstance(raw, dict):
        raise ExportError("kanana2_o: rope_parameters must be a mapping keyed by layer type")
    extra = set(raw) - set(KINDS)
    if extra:
        raise NotImplementedError(
            f"kanana2_o: unsupported rope_parameters keys {', '.join(sorted(extra))}"
        )
    default_theta = tc.get("rope_theta", 10000.0)
    out = {}
    for kind in sorted(set(tc["layer_types"])):
        if kind not in raw:
            raise ExportError(f"kanana2_o: rope_parameters missing {kind!r}")
        spec = dict(raw[kind])
        spec.setdefault("rope_theta", default_theta)
        out[kind] = _rope_kind(kind, spec)
    return out


class Kanana2OConfig(Config):
    """Dimensions, attention kinds, window and per-kind RoPE of a kanana2_o text decoder."""

    def __init__(self, tc, config=None):
        outer = config or {}
        names = (outer.get("architectures") or []) + (tc.get("architectures") or [])
        if any(name not in ARCHITECTURES for name in names):
            raise NotImplementedError(f"kanana2_o: unsupported architectures {names}")
        if outer.get("tie_word_embeddings", True) is not True:
            raise NotImplementedError("kanana2_o: tie_word_embeddings must be true")
        missing = [key for key in REQUIRED if tc.get(key) is None]
        if missing:
            raise ExportError(f"kanana2_o: text_config must set {', '.join(missing)}")
        for key, want in (
            ("hidden_act", "silu"),
            ("attention_bias", False),
            ("mlp_bias", False),
            ("use_bias", False),
            ("mrope_interleaved", True),
            ("use_sliding_window", True),
            ("tie_word_embeddings", True),
        ):
            got = tc.get(key, want)
            if (isinstance(want, bool) and got is not want) or got != want:
                raise NotImplementedError(f"kanana2_o: unsupported {key}={got!r}")
        for key in (
            "gated_attention",
            "num_experts",
            "num_local_experts",
            "num_experts_per_tok",
        ):
            if tc.get(key):
                raise NotImplementedError(f"kanana2_o: unsupported {key}={tc[key]!r}")
        for key in (
            "attention_multiplier",
            "final_logit_softcapping",
            "attn_logit_softcapping",
            "output_soft_cap_temp",
        ):
            if tc.get(key) is not None:
                raise NotImplementedError(f"kanana2_o: unsupported {key}={tc[key]!r}")
        for key in ("embedding_multiplier", "residual_multiplier", "logits_scaling"):
            val = tc.get(key)
            if val is not None and (type(val) not in (int, float) or val != 1.0):
                raise NotImplementedError(f"kanana2_o: unsupported {key}={val!r}")
        output_multiplier = tc.get("output_multiplier", 1.0)
        if type(output_multiplier) not in (int, float) or output_multiplier != 1.0:
            raise NotImplementedError(
                f"kanana2_o: unsupported output_multiplier={output_multiplier!r}"
            )
        dropout = tc.get("attention_dropout", 0.0)
        if type(dropout) not in (int, float) or dropout != 0.0:
            raise NotImplementedError(f"kanana2_o: unsupported attention_dropout={dropout!r}")
        partial = tc.get("partial_rotary_factor", 1.0)
        if type(partial) not in (int, float) or partial != 1.0:
            raise NotImplementedError(f"kanana2_o: unsupported partial_rotary_factor={partial!r}")
        for key in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "max_position_embeddings",
        ):
            if not _positive_int(tc[key]):
                raise ExportError(f"kanana2_o: {key} must be a positive integer")
        if not _positive(tc["rms_norm_eps"]):
            raise ExportError("kanana2_o: rms_norm_eps must be a finite positive number")
        super().__init__(tc)
        self.attention_multiplier = self.head_dim**-0.5
        self.pad_id = int(tc.get("pad_token_id") or 0)
        if self.heads % self.kv_heads:
            raise ExportError("kanana2_o: num_attention_heads must be a multiple of kv heads")
        for key, width in (
            ("hidden_size", self.dim),
            ("intermediate_size", self.intermediate),
            ("head_dim", self.head_dim),
        ):
            if width % TILE:
                raise NotImplementedError(f"kanana2_o: {key}={width} is not a multiple of {TILE}")
        sections = tc.get("mrope_section")
        half = self.head_dim // 2
        if (
            not isinstance(sections, (list, tuple))
            or len(sections) != 3
            or any(type(s) is not int or s < 0 for s in sections)
            or sum(sections) != half
            or 3 * max(sections[1:]) > half
        ):
            raise NotImplementedError(
                f"kanana2_o: mrope_section {sections!r} does not cover head_dim // 2 ({half})"
            )
        self.mrope_section = list(sections)
        types = tc["layer_types"]
        if not isinstance(types, (list, tuple)) or len(types) != self.layers:
            raise ExportError(f"kanana2_o: layer_types must name all {self.layers} layers")
        unknown = set(types) - set(KINDS)
        if unknown:
            raise NotImplementedError(f"kanana2_o: unsupported layer_types {sorted(unknown)}")
        self.types = list(types)
        self.window = tc.get("sliding_window")
        if SLIDING in self.types and not _positive_int(self.window):
            raise NotImplementedError(
                "kanana2_o: sliding_attention requires a positive sliding_window, "
                f"got {self.window!r}"
            )
        self.rope = rope_parameters(tc)

    def _rope_config(self, tc, llama):
        return None, None  # one table set per attention kind: self.rope

    def inv_freq(self, kind):
        """The inverse frequencies of one attention kind's RoPE (float32, on the host at load)."""
        theta, yarn, _ = self.rope[kind]
        if yarn is None:
            return inv_freq(self.head_dim, theta)
        factor, original = yarn
        return yarn_inv_freq(self.head_dim, theta, factor, original)

    def gain(self, kind):
        """The scale of one kind's cos and sin tables (YaRN's attention factor, else 1)."""
        return self.rope[kind][2]


def checked_config(tc, config=None):
    """Validate and return Kanana-2-O's text decoder configuration."""
    return Kanana2OConfig(tc, config)


class Kanana2OLayer(Qwen3Layer):
    """Qwen3's decoder layer, attending over the last sliding_window positions in a sliding
    layer (prefill and decode) and over the whole context in a full one."""

    @property
    def kind(self):
        return self.model.cfg.types[self.i]

    @property
    def window(self):
        c = self.model.cfg
        return c.window if c.types[self.i] == SLIDING else None

    def _decode_attention(self, q, k, v, pos, users):
        import ttnn

        self.kv.update(k, v, pos, users)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        return self.kv.attend(
            q, pos, self.model.cfg.attention_scale, ops.compute_config("hifi4"), users, self.window
        )


class Kanana2O(Qwen3):
    """Kanana-2-O's text decoder on one chip, with one RoPE table set per attention kind."""

    _layer_type = Kanana2OLayer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        c = Kanana2OConfig(export.text_config, export.config)
        c.check_max_seq(max_seq)
        ids = tuple(range(c.layers) if layers is None else layers)
        bad = [i for i in ids if type(i) is not int or not 0 <= i < c.layers]
        if bad:
            raise ValueError(f"kanana2_o has layers 0 to {c.layers - 1}, not {bad}")
        for i in ids:
            prefix = f"{export.prefix}layers.{i}."
            for name in sorted(export.weight_map):
                if not name.startswith(prefix):
                    continue
                if name.endswith(".bias"):
                    raise NotImplementedError(f"kanana2_o: biased projection {name}")
                if "attn_gate_proj" in name:
                    raise NotImplementedError(f"kanana2_o: gated attention {name}")
        self._kinds = sorted({c.types[i] for i in ids})
        self._load(export, device, max_seq, ids, head, trace, c)

    def _load_rope(self, inv):
        """Upload each loaded attention kind's tables; self.rope stays unused."""
        c = self.cfg
        self.ropes = {
            kind: HfRope(
                self.device,
                c.head_dim,
                self.max_seq,
                c.rope[kind][0],
                c.inv_freq(kind),
                amplitude=c.gain(kind),
            )
            for kind in self._kinds
        }

    def prefill_layers(self, x):
        n = x.shape[-2]
        rotary = {kind: rope.prefill(0, n) for kind, rope in self.ropes.items()}
        for i in sorted(self.layers):
            x = self.layers[i].prefill(x, *rotary[self.layers[i].kind])
        return x

    def _decode_layers(self, x, cur, idx, users=1):
        import ttnn

        mcs = self.decode_configs(users)
        rotary = {kind: rope.decode(idx, mcs["rope"]) for kind, rope in self.ropes.items()}
        for i in sorted(self.layers):
            x = self.layers[i].decode(x, *rotary[self.layers[i].kind], cur, mcs)
        for tables in rotary.values():
            for t in tables:
                ttnn.deallocate(t)
        return x

    def check_prefill(self, i, x, tokens):
        rope = self.ropes[self.layers[i].kind]
        return self.layers[i].prefill(x, *rope.prefill(0, x.shape[-2]))

    @planned_decode
    def check_decode(self, i, x, token, p):
        cur, idx = self.position(p)
        cos, sin = self.ropes[self.layers[i].kind].decode(idx, self.mcs["rope"])
        return self.layers[i].decode(x, cos, sin, cur, self.mcs)
