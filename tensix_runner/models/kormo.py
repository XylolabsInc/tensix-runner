# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""KORMo's text decoder (KORMo-10B, the language model of the LLaVA-OneVision KORMo-Web-11B).

It is the Llama decoder with its two norms named pre_attention_layernorm and pre_mlp_layernorm and
a separate LM head; the multimodal checkpoint keeps it under language_model. The vision tower and
projector are not loaded, so the runner serves its text chat."""

from .qwen3 import Qwen3

ARCHITECTURES = ("KORMoForCausalLM", "LlavaOnevisionForConditionalGeneration")


def check_config(config, tc):
    """Refuse KORMo variants that are not the plain Llama decoder."""
    names = (config.get("architectures") or []) + (tc.get("architectures") or [])
    if any(name not in ARCHITECTURES for name in names):
        raise NotImplementedError(f"KORMo: unsupported architectures {names}")
    if tc.get("pretraining_tp", 1) != 1 or tc.get("pretrain_tp", 1) != 1:
        raise NotImplementedError("KORMo: pretraining_tp must be 1")
    if tc.get("mask_type") is not None:
        raise NotImplementedError(f"KORMo: mask_type {tc['mask_type']!r}")
    if tc.get("rope_scaling"):
        raise NotImplementedError("KORMo: rope_scaling")


class Kormo(Qwen3):
    # Qwen3Layer reads these names, so the layers keep their exact type and fast paths.
    layer_norm_names = ("pre_attention_layernorm", "pre_mlp_layernorm")

    def __init__(self, export, device, **kw):
        check_config(export.config, export.text_config)
        super().__init__(export, device, llama=True, **kw)
