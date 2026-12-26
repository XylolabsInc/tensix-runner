# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensix_runner import kernels
from tensix_runner.device import open_device
from tensix_runner.models import load

USERS = 8
SEPARATOR = 8
FIRST_TOKEN = 16
SECOND_TOKEN = 24


def synthetic_export():
    gen = torch.Generator().manual_seed(667)
    dim, heads, kv_heads, head_dim, inter, vocab = 256, 4, 2, 64, 512, 64
    prefix = "model."
    layer = f"{prefix}layers.0."

    embed, head = f"{prefix}embed_tokens.weight", "lm_head.weight"
    weights = {embed: torch.zeros(vocab, dim), head: torch.zeros(vocab, dim)}
    shapes = {
        "self_attn.q_proj": (heads * head_dim, dim),
        "self_attn.k_proj": (kv_heads * head_dim, dim),
        "self_attn.v_proj": (kv_heads * head_dim, dim),
        "self_attn.o_proj": (dim, heads * head_dim),
        "mlp.gate_proj": (inter, dim),
        "mlp.up_proj": (inter, dim),
        "mlp.down_proj": (dim, inter),
    }
    projections = {name: torch.zeros(shape) for name, shape in shapes.items()}
    for name in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        projections[name].normal_(std=0.001, generator=gen)

    # Uniform attention carries a prompt's marker into its own head-score channel.
    # The common suffix and generated tokens carry only a phase, so greedy IDs
    # depend on the user's cached prompt and alternate between two distinct IDs.
    weights[embed][SEPARATOR, SEPARATOR] = 1
    for user in range(USERS):
        channel = FIRST_TOKEN + user
        first, second = FIRST_TOKEN + user, SECOND_TOKEN + user
        weights[embed][user, user] = 1
        weights[embed][first, SEPARATOR] = -1
        weights[embed][second, SEPARATOR] = 1
        projections["self_attn.v_proj"][user, user] = 1
        projections["self_attn.o_proj"][channel, user] = 0.125
        weights[head][first, channel] = weights[head][second, channel] = 1
        weights[head][first, SEPARATOR] = 0.25
        weights[head][second, SEPARATOR] = -0.25
    for name, weight in projections.items():
        weights[f"{layer}{name}.weight"] = weight.to(torch.bfloat16)
    weights[embed] = weights[embed].to(torch.bfloat16)
    weights[head] = weights[head].to(torch.bfloat16)
    for name in ("input_layernorm", "post_attention_layernorm"):
        weights[f"{layer}{name}.weight"] = torch.ones(dim)
    for name in ("q_norm", "k_norm"):
        weights[f"{layer}self_attn.{name}.weight"] = torch.ones(head_dim)
    weights[f"{prefix}norm.weight"] = torch.ones(dim)

    return SimpleNamespace(
        model_type="qwen3",
        text_config={
            "hidden_size": dim,
            "num_hidden_layers": 1,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "intermediate_size": inter,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
        },
        prefix=prefix,
        embed_name=embed,
        head_name=head,
        head_format="bf16",
        formats=dict.fromkeys(((0, name) for name in shapes), "bf16"),
        get=weights.__getitem__,
    )


@pytest.mark.device
def test_batch_matches_ordinary_decode(monkeypatch):
    ttnn = pytest.importorskip("ttnn")
    if not os.environ.get("TENSIX_KERNELS"):
        pytest.skip("TENSIX_KERNELS must name the optional kernel checkout")
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") == "1":
        pytest.skip("requires fast dispatch for trace replay")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(kernels._STATE, "dr", None)
    monkeypatch.setitem(kernels._STATE, "path", None)
    kernels.enable()
    dev = open_device(trace_region_size=32 << 20)
    ordinary = batch = None
    try:
        ex = synthetic_export()
        ordinary = load(ex, dev, max_seq=96)
        batch = load(ex, dev, max_seq=96, max_users=USERS)
        assert ordinary.max_users == 1 and batch.max_users == USERS
        assert isinstance(ordinary.khead, kernels.FastHead)
        assert isinstance(batch.khead, kernels.FastHead)
        prep = ordinary.layers[0].attn_prep_k
        assert prep is not None and batch.layers[0].attn_prep_k is None
        prompts = [[user] * (15 + 7 * user) + [SEPARATOR] for user in range(USERS)]
        slots = (6, 3, 5, 1, 7, 2, 0, 4)
        steps = 8

        for traced in (False, True):
            ordinary.trace = batch.trace = traced
            with (
                patch.object(ttnn, "execute_trace", wraps=ttnn.execute_trace) as replay,
                patch.object(prep, "attention_prep", wraps=prep.attention_prep) as fused,
            ):
                reference = []
                for user, prompt in enumerate(prompts):
                    tokens = [ordinary.prefill(prompt)]
                    for pos in range(len(prompt), len(prompt) + steps):
                        tokens.append(ordinary.decode(tokens[-1], pos))
                    expected = [
                        user + (FIRST_TOKEN if step % 2 == 0 else SECOND_TOKEN)
                        for step in range(steps + 1)
                    ]
                    assert tokens == expected
                    reference.append(tokens)
                assert fused.call_count > 0
                assert replay.call_count == (len(prompts) * (steps - 1) if traced else 0)
                ordinary.release_trace()
                replay.reset_mock()

                tokens = [batch.prefill(p, slot=s) for p, s in zip(prompts, slots, strict=True)]
                assert tokens == [seq[0] for seq in reference]
                for step in range(steps):
                    positions = [len(p) + step for p in prompts]
                    tokens = batch.decode_batch(tokens, positions, slots)
                    assert tokens == [seq[step + 1] for seq in reference], (traced, step)
                assert replay.call_count == (steps - 1 if traced else 0)
                print(f"batch parity trace={traced}: 8/8 prefill, 64/64 decode IDs")
            batch.release_trace()
    finally:
        try:
            for model in (ordinary, batch):
                if model is not None:
                    model.release_trace()
        finally:
            ttnn.close_device(dev)
