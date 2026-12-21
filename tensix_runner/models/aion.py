# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Aion Instruct (aion_instruct) on one chip.

The decoder is Qwen3's: grouped KV heads, an RMSNorm on each q and k head before RoPE, a SwiGLU
MLP and tied embeddings. Each layer is a sliding-window or a full attention layer (layer_types),
and each kind has its own RoPE: YaRN for the full layers (its cos and sin scaled by YaRN's
attention factor) and plain RoPE for the sliding ones in the released config. The tables are made
once per kind at load; each layer rotates with its kind's rows and attends over its window."""

import math

from .. import ops
from ..device import planned_decode
from ..export import ExportError
from ..rope import HfRope, inv_freq, yarn_gain, yarn_inv_freq
from .qwen3 import TILE, Config, Qwen3, Qwen3Layer

FULL, SLIDING = "full_attention", "sliding_attention"
KINDS = (FULL, SLIDING)
DEFAULT_THETA = 32000.0
# AionInstructConfig's RoPE when config.json gives none
DEFAULT_ROPE = {
    FULL: {
        "rope_type": "yarn",
        "factor": 16.0,
        "original_max_position_embeddings": 2048,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
    },
    SLIDING: {"rope_type": "default"},
}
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
)
DEFAULT_KEYS = {"rope_type", "type", "rope_theta", "partial_rotary_factor"}
YARN_KEYS = DEFAULT_KEYS | {
    "factor",
    "original_max_position_embeddings",
    "beta_fast",
    "beta_slow",
    "attention_factor",
    "mscale",
    "mscale_all_dim",
    "truncate",
}


def _positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def _number(spec, key, kind):
    value = spec[key]
    if not _positive(value):
        raise ExportError(f"aion_instruct {kind} RoPE: {key} must be a finite positive number")
    return value


def _rope_kind(kind, spec, max_positions):
    """(theta, YaRN parameters or None, cos and sin gain) of one attention kind."""
    how = spec.get("rope_type", spec.get("type", "default"))
    if spec.get("type", how) != how:
        raise ExportError(f"aion_instruct {kind} RoPE: type and rope_type disagree")
    if how not in ("default", "yarn"):
        raise NotImplementedError(f"aion_instruct {kind} RoPE: rope_type {how!r}")
    extra = set(spec) - (YARN_KEYS if how == "yarn" else DEFAULT_KEYS)
    if extra:
        raise NotImplementedError(f"aion_instruct {kind} RoPE: {', '.join(sorted(extra))}")
    if spec.get("partial_rotary_factor", 1) != 1:
        raise NotImplementedError(f"aion_instruct {kind} RoPE: partial_rotary_factor")
    theta = _number(spec, "rope_theta", kind)
    if theta == 1:
        raise ExportError(f"aion_instruct {kind} RoPE: rope_theta must not be 1")
    if how == "default":
        return theta, None, 1.0
    if spec.get("truncate", True) is not True:
        # transformers reads truncate from the top of the per-kind mapping, so it always truncates
        raise NotImplementedError(f"aion_instruct {kind} RoPE: truncate other than true")
    if "factor" not in spec:
        raise ExportError(f"aion_instruct {kind} RoPE: YaRN needs factor")
    spec = dict(spec)
    spec.setdefault("original_max_position_embeddings", max_positions)
    original = spec["original_max_position_embeddings"]
    if type(original) is not int or original < 1:
        raise ExportError(f"aion_instruct {kind} RoPE: original_max_position_embeddings")
    if spec["factor"] is None:
        spec["factor"] = max_positions / original
    factor = _number(spec, "factor", kind)
    fast = spec.get("beta_fast") or 32
    slow = spec.get("beta_slow") or 1
    if not (_positive(fast) and _positive(slow)):
        raise ExportError(f"aion_instruct {kind} RoPE: beta_fast and beta_slow must be positive")
    gain = spec.get("attention_factor")
    if gain is None:
        mscale, all_dims = spec.get("mscale"), spec.get("mscale_all_dim")
        for key, value in (("mscale", mscale), ("mscale_all_dim", all_dims)):
            if value is not None and type(value) not in (int, float):
                raise ExportError(f"aion_instruct {kind} RoPE: {key} must be a number")
        if mscale and all_dims:
            gain = yarn_gain(factor, mscale) / yarn_gain(factor, all_dims)
        else:
            gain = yarn_gain(factor)
    elif not _positive(gain):
        raise ExportError(f"aion_instruct {kind} RoPE: attention_factor must be positive")
    return theta, (factor, original, fast, slow), float(gain)


def rope_parameters(tc):
    """{kind: (theta, YaRN (factor, original context, beta_fast, beta_slow) or None, gain)} for the
    kinds in layer_types, resolved as AionInstructConfig resolves them: a mapping by layer type, or
    one mapping for every kind, rope_theta (default 32000) where a kind gives none, plain RoPE for a
    kind without parameters."""
    raw = tc.get("rope_scaling") or tc.get("rope_parameters")
    theta = tc.get("rope_theta", DEFAULT_THETA)
    if raw is None:
        raw = DEFAULT_ROPE
    elif not isinstance(raw, dict):
        raise ExportError("aion_instruct: rope_parameters must be a mapping")
    elif set(raw).isdisjoint(KINDS):
        raw = dict.fromkeys(KINDS, raw)
    elif set(raw) - set(KINDS):
        extra = ", ".join(sorted(set(raw) - set(KINDS)))
        raise NotImplementedError(f"aion_instruct: rope_parameters beside the layer types: {extra}")
    out = {}
    for kind in sorted(set(tc["layer_types"])):
        spec = raw.get(kind) or {"rope_type": "default"}
        if not isinstance(spec, dict):
            raise ExportError(f"aion_instruct {kind} RoPE: expected a mapping")
        spec = dict(spec)
        spec.setdefault("rope_theta", theta)
        out[kind] = _rope_kind(kind, spec, tc["max_position_embeddings"])
    return out


class AionConfig(Config):
    """Dimensions, attention kinds, window and per-kind RoPE of an aion_instruct export."""

    def __init__(self, tc):
        missing = [key for key in REQUIRED if tc.get(key) is None]
        if missing:
            raise ExportError(f"aion_instruct: config.json must set {', '.join(missing)}")
        for key, want in (("hidden_act", "silu"), ("attention_bias", False), ("mlp_bias", False)):
            got = tc.get(key, want)
            if got != want:
                raise NotImplementedError(f"aion_instruct does not support {key}={got!r}")
        if tc.get("partial_rotary_factor", 1) != 1:
            raise NotImplementedError("aion_instruct does not support partial_rotary_factor")
        super().__init__(tc)
        self.attention_multiplier = self.head_dim**-0.5  # the modeling code's scaling
        self.types = list(tc["layer_types"])
        if len(self.types) != self.layers:
            raise ExportError(f"aion_instruct: layer_types must name all {self.layers} layers")
        unknown = set(self.types) - set(KINDS)
        if unknown:
            raise NotImplementedError(f"aion_instruct layer types {sorted(unknown)}")
        self.window = tc.get("sliding_window")
        if SLIDING in self.types and (type(self.window) is not int or self.window < 1):
            raise ExportError("aion_instruct: sliding layers need a positive sliding_window")
        if self.heads % self.kv_heads:
            raise ExportError("aion_instruct: num_attention_heads must be a multiple of kv heads")
        if any(w % TILE for w in (self.dim, self.intermediate, self.head_dim)):
            raise NotImplementedError("aion_instruct widths must be multiples of 32")
        self.rope = rope_parameters(tc)

    def _rope_config(self, tc, llama):
        return None, None  # one table set per attention kind: self.rope

    def inv_freq(self, kind):
        """The inverse frequencies of one attention kind's RoPE (float32, on the host at load)."""
        theta, yarn, _ = self.rope[kind]
        if yarn is None:
            return inv_freq(self.head_dim, theta)
        return yarn_inv_freq(self.head_dim, theta, *yarn)

    def gain(self, kind):
        """The scale of one kind's cos and sin tables (YaRN's attention factor, else 1)."""
        return self.rope[kind][2]


class AionLayer(Qwen3Layer):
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


class AionInstruct(Qwen3):
    """The model on one chip, with one RoPE table set per attention kind of the loaded layers."""

    _layer_type = AionLayer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        c = AionConfig(export.text_config)
        c.check_max_seq(max_seq)
        ids = tuple(range(c.layers) if layers is None else layers)
        bad = [i for i in ids if type(i) is not int or not 0 <= i < c.layers]
        if bad:
            raise ValueError(f"aion_instruct has layers 0 to {c.layers - 1}, not {bad}")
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
