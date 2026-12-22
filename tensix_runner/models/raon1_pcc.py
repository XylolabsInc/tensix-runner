# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Raon-1's PCC reference: the modeling code the export ships beside config.json
(trust_remote_code), float32 on the CPU, filled from the export's tensors by name."""

import torch


def load_reference(export, overrides=None, layers=None):
    """Upstream's causal LM, through the last checked layer. A shorter model takes the first
    layers' columns of the per-layer embedding table and rows of its projection. The head is the
    export's own matrix, also where upstream ties it to the embedding."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    root = str(export.root)
    auto = export.config["auto_map"]

    def get(name):
        return get_class_from_dynamic_module(auto[name], root, local_files_only=True)

    cfg = get("AutoConfig").from_pretrained(root, local_files_only=True)
    for key, value in (overrides or {}).items():
        setattr(cfg, key, value)
    if layers:
        cfg.num_hidden_layers = max(layers) + 1
    cfg.tie_word_embeddings = False
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = get("AutoModelForCausalLM")(cfg)
    modules, state = dict(model.named_modules()), {}
    for key, param in model.state_dict().items():
        name = export.head_name if key == "lm_head.weight" else key
        if key.endswith("per_layer_inputs.table"):  # 1.6 G values: left in bf16, read by row
            state[key] = export.part(name)[:, : param.shape[1]].contiguous()
        elif key.endswith("per_layer_inputs.embedding_projection"):
            state[key] = export.get(name)[: param.shape[0]].float()
        elif f"{name}_scale_inv" in export.weight_map:
            # upstream widens a used expert's E4M3 matrix and scales itself, one call at a time
            state[key] = export.part(name)[:]
            scale = f"{key}_scale_inv"
            modules[key.rpartition(".")[0]].register_buffer(
                scale.rpartition(".")[2], export.part(f"{name}_scale_inv")[:]
            )
            state[scale] = export.part(f"{name}_scale_inv")[:]
        else:
            state[key] = export.get(name).float()
    model.load_state_dict(state, strict=True, assign=True)
    if hasattr(model, "set_reasoning_effort"):
        model.set_reasoning_effort(getattr(export, "reasoning_effort", None))
    return model.eval()


def record_branches(model, layers, into):
    """Hooks that keep each layer's branch outputs, into[i] = {"mixer": [T, dim], "mlp": [T, dim]},
    the MoE's with its reasoning-effort vector as the decoder layer adds it."""

    def keep(i, name, steer=None):
        def hook(module, args, out):
            y = out.detach().flatten(0, 1).clone()
            into.setdefault(i, {})[name] = y if steer is None else y + steer

        return hook

    hooks = []
    for i in layers:
        layer = model.model.layers[i]
        scale = getattr(layer, "effort_alpha", 0.0)
        mlp = layer.moe if getattr(layer, "is_moe", False) else layer.mlp
        steer = scale * mlp.reasoning_effort_steering if scale else None
        hooks.append(layer.self_attn.register_forward_hook(keep(i, "mixer")))
        hooks.append(mlp.register_forward_hook(keep(i, "mlp", steer)))
    return hooks
