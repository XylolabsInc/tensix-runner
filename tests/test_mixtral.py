# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for Mixtral sparse MoE config, validation, DRAM planning, and registration."""

import json

import pytest
import torch
from safetensors.torch import save_file

from tensix_runner.export import EXPERT_DOWN, EXPERT_GATE_UP, Export, ExportError
from tensix_runner.models import FAMILIES, check_modes
from tensix_runner.models.mixtral import Config, dram_plan, layer_shapes, projections, validate


def _cfg(**overrides):
    base = {
        "model_type": "mixtral",
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "num_local_experts": 32,
        "num_experts_per_tok": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "vocab_size": 1024,
        "tie_word_embeddings": True,
        "hidden_act": "silu",
    }
    base.update(overrides)
    return base


def _write_export(tmp_path, *, tied=True, expert_fmt="bfp8", extra_tensor=None, drop_format=None):
    tc = _cfg(tie_word_embeddings=tied)
    c = Config(tc)
    (tmp_path / "config.json").write_text(json.dumps(tc))
    tensors = {
        "model.embed_tokens.weight": torch.zeros((c.vocab, c.dim), dtype=torch.bfloat16),
        "model.norm.weight": torch.ones((c.dim,), dtype=torch.bfloat16),
    }
    if not tied:
        tensors["lm_head.weight"] = torch.zeros((c.vocab, c.dim), dtype=torch.bfloat16)
    layers_meta = {}
    for i in range(c.layers):
        p = f"model.layers.{i}."
        for name, (shape, _) in layer_shapes(c, i).items():
            tensors[p + name] = torch.zeros(shape, dtype=torch.bfloat16)
        lrec = {
            "self_attn.q_proj": {"format": "bfp8"},
            "self_attn.k_proj": {"format": "bfp8"},
            "self_attn.v_proj": {"format": "bfp8"},
            "self_attn.o_proj": {"format": "bfp8"},
            "mlp.gate": {"format": "bf16"},
            EXPERT_GATE_UP: {"format": expert_fmt},
            EXPERT_DOWN: {"format": expert_fmt},
        }
        if drop_format and i == 0:
            lrec.pop(drop_format)
        layers_meta[str(i)] = lrec
    if extra_tensor is not None:
        tensors[extra_tensor] = torch.zeros((c.dim,), dtype=torch.bfloat16)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    q4 = {
        "lm_head": "bf16",
        "lm_head_tensor": "model.embed_tokens.weight" if tied else "lm_head.weight",
        "layers": layers_meta,
    }
    (tmp_path / "quant4.json").write_text(json.dumps(q4))
    return Export(tmp_path), c


def test_mixtral_registered_and_speculative_refused(tmp_path):
    assert FAMILIES["mixtral"] == "mixtral"
    ex, _ = _write_export(tmp_path)
    check_modes(ex, trace=True, speculative=False)
    with pytest.raises(NotImplementedError, match="speculative"):
        check_modes(ex, trace=False, speculative=True)


def test_mixtral_config_validation():
    c = Config(_cfg())
    assert (c.dim, c.expert, c.experts, c.k, c.qk_norm) == (512, 1024, 32, 2, False)
    with pytest.raises(NotImplementedError, match="sliding_window"):
        Config(_cfg(sliding_window=4096))
    with pytest.raises(NotImplementedError, match="hidden_act"):
        Config(_cfg(hidden_act="gelu"))
    with pytest.raises(NotImplementedError, match="multiple of 32"):
        Config(_cfg(num_local_experts=13))


@pytest.mark.parametrize("tied,expert_fmt", [(True, "bfp8"), (False, "bfp4")])
def test_mixtral_validate_tied_and_untied(tmp_path, tied, expert_fmt):
    ex, c = _write_export(tmp_path, tied=tied, expert_fmt=expert_fmt)
    validate(ex, c, list(range(c.layers)), head=True)
    res, peak, largest = dram_plan(
        c, lambda l, p: ex.head_format if l is None else ex.formats[(l, p)], [0, 1], True, 1024, 8
    )
    assert res > 0 and peak > 0 and largest > 0


def test_mixtral_validate_rejects_missing_format_and_bias(tmp_path):
    ex, c = _write_export(tmp_path, drop_format=EXPERT_DOWN)
    with pytest.raises(ExportError, match="no format in quant4.json"):
        validate(ex, c, [0], head=False)
    d2 = tmp_path / "bias"
    d2.mkdir()
    ex2, c2 = _write_export(d2, extra_tensor="model.layers.0.self_attn.q_proj.bias")
    with pytest.raises(NotImplementedError, match="biases are unsupported"):
        validate(ex2, c2, [0], head=False)


def test_mixtral_projections_list():
    assert set(projections()) == {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        EXPERT_GATE_UP,
        EXPERT_DOWN,
    }


def test_bfp_on_grid_3d_expert_tensor():
    from tensix_runner.bfp import MANTISSA_BITS, bfp, on_grid

    g = torch.Generator().manual_seed(0)
    raw = torch.randn((4, 64, 32), generator=g, dtype=torch.float32)
    snapped = bfp(raw.mT.contiguous(), MANTISSA_BITS["bfp4"]).mT.to(torch.bfloat16)
    assert on_grid(snapped, "bfp4")
    assert on_grid(snapped, "bfp8")
