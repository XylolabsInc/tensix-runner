# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host CPU tests for the plain PyTorch FP32 Kolibri-1.1 reference (kolibri_ref.py)."""

import torch

from tensix_runner.models.kolibri_ref import (
    KolibriRefConfig,
    KolibriRefModel,
    index_score,
    rms_norm,
    sigmoid_logit_add_route,
)


def _tiny_config(
    *,
    sliding_window: int = 4,
    index_topk: int = 3,
    index_num_local_tokens: int = 2,
    index_num_sink_tokens: int = 1,
    index_compression: int = 2,
    index_pool_size: int = 8,
) -> KolibriRefConfig:
    """6-layer tiny Kolibri-1.1 config exercising every structural pattern:
    - layer 0: sliding_attention, dense MLP, own KV
    - layer 1: sliding_attention, MoE, own KV
    - layer 2: indexed_attention, MoE, indexer (own pool, own KV, KV donor)
    - layer 3: indexed_attention, MoE, reindexer (pool from 2, KV from 2)
    - layer 4: indexed_attention, MoE, indexer (own pool, own KV)
    - layer 5: indexed_attention, MoE, reindexer (pool from 4, KV from 2: cross-KV reindexer)
    """
    return KolibriRefConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        sliding_window=sliding_window,
        layer_types=(
            "sliding_attention",
            "sliding_attention",
            "indexed_attention",
            "indexed_attention",
            "indexed_attention",
            "indexed_attention",
        ),
        kv_source_layers=(0, 1, 2, 2, 4, 2),
        index_layers=(2, 4),
        mlp_only_layers=(0,),
        mlp_only_intermediate_size=24,
        num_experts=6,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        norm_topk_prob=False,
        index_topk=index_topk,
        index_pool_size=index_pool_size,
        index_compression=index_compression,
        index_num_local_tokens=index_num_local_tokens,
        index_num_sink_tokens=index_num_sink_tokens,
        index_num_heads=2,
        tie_word_embeddings=False,
    )


def _init_random_model(cfg: KolibriRefConfig, seed: int = 7) -> KolibriRefModel:
    torch.manual_seed(seed)
    model = KolibriRefModel(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("_weight"):
                p.copy_(1.0 + 0.05 * torch.randn_like(p))
            elif name.endswith("expert_bias"):
                p.copy_(2.0 * torch.randn_like(p))
            else:
                p.copy_(0.2 * torch.randn_like(p))
    return model


def test_shapes_kv_sharing_and_prefill_matches_decode():
    cfg = _tiny_config()
    model = _init_random_model(cfg, seed=11)
    # KV-sharing layers (3 and 5) omit k_proj, v_proj, k_norm_weight.
    for i in (3, 5):
        attn = model.layers[str(i)].self_attn
        assert attn.k_proj is None and attn.v_proj is None and attn.k_norm_weight is None
    for i in (0, 1, 2, 4):
        attn = model.layers[str(i)].self_attn
        assert (
            attn.k_proj is not None and attn.v_proj is not None and attn.k_norm_weight is not None
        )

    tokens = torch.tensor([1, 5, 9, 2, 14, 3, 7, 11, 4, 6], dtype=torch.long)
    full = model(tokens, return_layer_outputs=True, return_routes=True)
    assert full["hidden"].shape == (10, cfg.hidden_size)
    assert full["logits"].shape == (10, cfg.vocab_size)
    assert set(full["kv_cache"].keys()) == {0, 1, 2, 4}
    assert full["kv_cache"][2][0].shape == (10, cfg.num_key_value_heads, cfg.head_dim)

    # Incremental prefill (first 4 tokens) + 6 single-token decode steps must match full prefill.
    cache = {}
    first = model(tokens[:4], start_pos=0, kv_cache=cache)
    logits_parts = [first["logits"]]
    for step in range(4, len(tokens)):
        out = model(tokens[step : step + 1], start_pos=step, kv_cache=cache)
        logits_parts.append(out["logits"])
    incremental = torch.cat(logits_parts, dim=0)
    assert torch.allclose(incremental, full["logits"], atol=1e-5, rtol=1e-5)


def test_causal_and_sliding_window_masks():
    # Single sliding layer (window=3): query at pos q attends to max(0, q-2) .. q.
    cfg = KolibriRefConfig(
        vocab_size=16,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        sliding_window=3,
        layer_types=("sliding_attention",),
        kv_source_layers=(0,),
        index_layers=(),
        mlp_only_layers=(0,),
        mlp_only_intermediate_size=12,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        shared_expert_intermediate_size=0,
        index_num_heads=2,
    )
    model = _init_random_model(cfg, seed=19)
    seq_a = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    # Change token 0: outside pos=3..5's window (window=3 -> pos=3 sees [1, 2, 3]).
    seq_b = seq_a.clone()
    seq_b[0] = 9
    out_a = model(seq_a)["logits"]
    out_b = model(seq_b)["logits"]
    # Positions 0, 1, 2 see token 0 and must change; positions 3, 4, 5 must be identical.
    assert not torch.allclose(out_a[2], out_b[2], atol=1e-5)
    assert torch.allclose(out_a[3:], out_b[3:], atol=1e-6, rtol=1e-6)

    # Causality: changing token 5 must not affect positions 0..4.
    seq_c = seq_a.clone()
    seq_c[5] = 12
    out_c = model(seq_c)["logits"]
    assert torch.allclose(out_a[:5], out_c[:5], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(out_a[5], out_c[5], atol=1e-5)


def test_switch_between_dense_and_selected_attention():
    # dense_limit = index_topk (2) + local (2) + sinks (1) = 5.
    # Stage-1 pool_size = 8 with compression = 2 (4 summary blocks).
    cfg = _tiny_config(
        sliding_window=4,
        index_topk=2,
        index_num_local_tokens=2,
        index_num_sink_tokens=1,
        index_compression=2,
        index_pool_size=8,
    )
    assert cfg.dense_limit == 5
    model = _init_random_model(cfg, seed=23)

    # Sequence of length 10 covers:
    # - pos 0..4 (hi=1..5 <= dense_limit): dense causal attention
    # - pos 5..7 (hi=6..8 > dense_limit, <= pool_size): Stage-2 selection over identity pool
    # - pos 8..9 (hi=9..10 > pool_size): Stage-1 block-mean pool selection + Stage-2 token selection
    tokens = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.long)
    res = model(tokens, return_routes=True)

    for sparse_layer in (2, 3, 4, 5):
        recs = res["routes"][sparse_layer]
        for t, rec in enumerate(recs):
            hi = t + 1
            if hi <= cfg.dense_limit:
                assert rec["used_sparse"] is False
                assert torch.equal(rec["route"], torch.arange(hi))
            else:
                assert rec["used_sparse"] is True
                route = rec["route"]
                assert route.numel() == cfg.dense_limit
                # Disjoint union: selected (2) + local [hi-2, hi-1] + sink [0].
                assert torch.equal(route[-1:], torch.tensor([0]))
                assert torch.equal(route[-3:-1], torch.tensor([hi - 2, hi - 1]))
                selected = route[: cfg.index_topk]
                assert ((selected >= 1) & (selected < hi - 2)).all()
                assert selected.unique().numel() == cfg.index_topk
                if hi > cfg.index_pool_size:
                    # Pool came from Stage-1 compressed summary blocks (size == pool_size == 8).
                    assert rec["pool"].numel() == cfg.index_pool_size
                    # Every selected middle token must come from the Stage-1 pool.
                    pool_set = set(rec["pool"].tolist())
                    assert all(int(tok) in pool_set for tok in selected.tolist())

    # Index sharing: layer 3 reads layer 2's pool; layer 5 reads layer 4's pool (not layer 2's).
    for t in range(len(tokens)):
        assert torch.equal(res["routes"][3][t]["pool"], res["routes"][2][t]["pool"])
        assert torch.equal(res["routes"][5][t]["pool"], res["routes"][4][t]["pool"])

    # Directly verify dense equivalence at hi == dense_limit and exclusion at hi == dense_limit + 1.
    layer2 = model.layers["2"].self_attn
    k_all, v_all = res["kv_cache"][2]
    q_dummy = torch.randn(cfg.num_attention_heads, cfg.head_dim)
    pool5 = layer2._build_stage1_pool(q_dummy[: cfg.routing_heads], k_all, hi=5)
    route5, sparse5 = layer2._select_stage2_route(q_dummy[: cfg.routing_heads], k_all, pool5, hi=5)
    assert not sparse5
    out_dense = layer2._attend_positions(q_dummy, k_all, v_all, torch.arange(5))
    out_route = layer2._attend_positions(q_dummy, k_all, v_all, route5)
    assert torch.equal(out_dense, out_route)

    # At hi == 6 (dense_limit + 1): middle candidates are {1, 2, 3}, sink={0}, local={4, 5}.
    # Construct k_all so token 2 has zero score while tokens 1 and 3 score positively.
    k_ctrl = torch.zeros(6, cfg.num_key_value_heads, cfg.head_dim)
    v_ctrl = torch.randn(6, cfg.num_key_value_heads, cfg.head_dim)
    q_ctrl = torch.ones(cfg.num_attention_heads, cfg.head_dim)
    k_ctrl[1, 0] = 2.0
    k_ctrl[2, 0] = -5.0  # ReLU clamps negative dot product to 0.0 -> dropped!
    k_ctrl[3, 0] = 1.0
    pool6 = layer2._build_stage1_pool(q_ctrl[: cfg.routing_heads], k_ctrl, hi=6)
    route6, sparse6 = layer2._select_stage2_route(q_ctrl[: cfg.routing_heads], k_ctrl, pool6, hi=6)
    assert sparse6 is True
    assert route6.tolist() == [1, 3, 4, 5, 0]
    out_before = layer2._attend_positions(q_ctrl, k_ctrl, v_ctrl, route6)
    v_ctrl_mod = v_ctrl.clone()
    v_ctrl_mod[2] += 100.0  # unselected token 2 must have zero effect
    out_after = layer2._attend_positions(q_ctrl, k_ctrl, v_ctrl_mod, route6)
    assert torch.equal(out_before, out_after)


def test_sigmoid_logit_add_differs_from_sigmoid_plus_bias():
    # Bias of +10 on expert 1 flips selection relative to sigmoid(logits) + bias.
    logits = torch.tensor([[2.0, -3.0, 0.5, 0.5]])
    bias = torch.tensor([0.0, 10.0, 0.0, 0.0])
    ids, w = sigmoid_logit_add_route(logits, bias, topk=2, norm_topk_prob=False)
    # logits + bias = [2.0, 7.0, 0.5, 0.5] -> picks [1, 0], weighted by unbiased sigmoid([-3.0, 2.0]).
    assert ids[0].tolist() == [1, 0]
    want_w = torch.sigmoid(torch.tensor([-3.0, 2.0]))
    assert torch.allclose(w[0], want_w, atol=1e-6)

    # Ties in logits + bias resolve to the lowest expert index.
    tie_ids, _ = sigmoid_logit_add_route(
        torch.tensor([[1.0, 1.0, 1.0, 1.0]]), torch.zeros(4), topk=2
    )
    assert tie_ids[0].tolist() == [0, 1]


def test_rms_norm_offset_zero_and_index_score_formula():
    x = torch.tensor([[3.0, 4.0]])
    w = torch.ones(2)
    # rms([3, 4]) = sqrt((9 + 16)/2) = sqrt(12.5); offset 0 means multiply by w=1, not 1+w=2.
    y = rms_norm(x, w, eps=0.0)
    assert torch.allclose(y, x / (12.5**0.5), atol=1e-6)

    q_r = torch.tensor([[1.0, 0.0, 0.0, 0.0], [-1.0, 1.0, 0.0, 0.0]])
    keys = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0]])
    # key 0: relu(2) + relu(-2) = 2; key 1: relu(0) + relu(4) = 4; scale = 1 / (2 * sqrt(4)) = 0.25.
    got = index_score(q_r, keys, head_dim=4)
    assert torch.allclose(got, torch.tensor([0.5, 1.0]), atol=1e-6)
