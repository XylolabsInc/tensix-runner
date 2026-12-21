# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Unit tests for Nanbeige looped decoder config and registration."""

from tensix_runner.models import FAMILIES
from tensix_runner.models.nanbeige import _num_loops
from tensix_runner.models.qwen3 import Config


def test_nanbeige_registered():
    assert FAMILIES["nanbeige"] == "nanbeige"


def test_nanbeige_num_loops():
    assert _num_loops({"num_loops": 2, "loop_loss_weights": []}) == 2
    assert _num_loops({"num_loops": 1, "loop_loss_weights": [0.5]}) == 2
    assert _num_loops({}) == 1


def test_nanbeige_43_3b_config():
    tc = {
        "model_type": "nanbeige",
        "hidden_size": 3072,
        "intermediate_size": 10752,
        "num_hidden_layers": 22,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 120000000,
        "vocab_size": 166144,
        "max_position_embeddings": 524288,
        "hidden_act": "silu",
        "attention_bias": False,
        "num_loops": 2,
        "skip_loop_final_norm": False,
    }
    cfg = Config(tc, llama=True)
    assert cfg.dim == 3072
    assert cfg.layers == 22
    assert cfg.heads == 48
    assert cfg.kv_heads == 8
    assert cfg.head_dim == 128
    assert cfg.qk_norm is False
    assert cfg.theta == 120000000


def test_nanbeige_bind_loop_kv_switches_distinct_caches():
    from types import SimpleNamespace

    from tensix_runner.models.nanbeige import Nanbeige

    l0 = SimpleNamespace(kv="loop0_l0")
    l1 = SimpleNamespace(kv="loop0_l1")
    m = object.__new__(Nanbeige)
    m.layers = {0: l0, 1: l1}
    m.loop_kvs = [
        {0: "loop0_l0", 1: "loop0_l1"},
        {0: "loop1_l0", 1: "loop1_l1"},
    ]
    m._bind_loop_kv(1)
    assert l0.kv == "loop1_l0"
    assert l1.kv == "loop1_l1"
    m._bind_loop_kv(0)
    assert l0.kv == "loop0_l0"
    assert l1.kv == "loop0_l1"
