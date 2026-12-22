# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""PaddleOCR-VL's text decoder (ERNIE 4.5) for text prompts; the vision tower and its projector are not loaded.

It is the Llama decoder with heads wider than hidden_size / heads. Its rotary embedding splits each head's channels
over three position axes. In a text prompt the three positions are equal, which leaves plain RoPE."""

from .qwen3 import Config, Qwen3


def checked_config(tc):
    """The decoder's shapes; refuses variants that are not the plain Llama decoder on text."""
    names = tc.get("architectures") or []
    if any(name != "PaddleOCRVLForConditionalGeneration" for name in names):
        raise NotImplementedError(f"PaddleOCR-VL: unsupported architectures {names}")
    for field in ("use_bias", "attention_bias", "mlp_bias"):
        if tc.get(field):
            raise NotImplementedError(f"PaddleOCR-VL: {field}")
    c = Config(tc, llama=True)
    rope = tc.get("rope_scaling") or {}
    # Upstream's config lets "type" override "rope_type" and reads its "mrope" as "default".
    # The shared Llama code also reads rope_parameters, which must not scale the RoPE either.
    other = tc.get("rope_parameters") or {}
    kinds = [r[key] for r in (rope, other) for key in ("type", "rope_type") if key in r]
    plain = all(kind in ("default", "mrope") for kind in kinds)
    if not plain or "mrope" in (rope.get("rope_type"), other.get("rope_type")):
        raise NotImplementedError(f"PaddleOCR-VL: rope_type {kinds}")
    sections = rope.get("mrope_section")
    if not isinstance(sections, list) or len(sections) != 3 or 2 * sum(sections) != c.head_dim:
        raise NotImplementedError(
            f"PaddleOCR-VL: mrope_section {sections!r} does not cover a head of {c.head_dim}"
        )
    return c


class PaddleOCRVL(Qwen3):
    def __init__(self, export, device, **kw):
        checked_config(export.text_config)
        super().__init__(export, device, llama=True, **kw)
