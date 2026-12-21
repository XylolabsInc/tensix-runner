# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""flint on the host: the config's refusals, the per-expert formats, a tiny synthetic export's
layout checks, the router's math and the FP32 reference against transformers, and the DRAM plan
of the published model; on ttsim, the tiny export's layers (full attention with a dense MLP,
sliding attention and full attention with the sparse MLP) and routes against transformers."""

import json

import pytest
import torch
from conftest import write_export

from tensix_runner.bfp import bfp
from tensix_runner.export import EXPERT_DOWN, EXPERT_GU, Export, ExportError
from tensix_runner.models import FAMILIES, check_modes
from tensix_runner.models import flint as F
from tensix_runner.models import minicpm5_moe as moe

FULL, SLIDING = "full_attention", "sliding_attention"
PUBLISHED = {
    "architectures": ["FlintForCausalLM"],
    "model_type": "flint",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 150000,
    "decoder_sparse_step": 1,
    "eos_token_id": [150001, 150003, 150005, 150018],
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "intermediate_size": 6144,
    "layer_types": [FULL, FULL]
    + [FULL if i % 4 == 1 or i == 48 else SLIDING for i in range(2, 49)],
    "max_position_embeddings": 262144,
    "mlp_only_layers": [0, 1],
    "moe_intermediate_size": 512,
    "norm_topk_prob": True,
    "num_attention_heads": 32,
    "num_experts": 256,
    "num_experts_per_tok": 6,
    "num_hidden_layers": 49,
    "num_key_value_heads": 4,
    "no_rope_layer_indices": [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48],
    "output_router_logits": False,
    "pad_token_id": 150001,
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0,
    "router_aux_loss_coef": 0.0005,
    "router_score_function": "sigmoid",
    "shared_expert_intermediate_size": 1024,
    "sliding_window": 513,
    "softmax_type": "learnable",
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "use_cache": True,
    "use_sliding_window": True,
    "vocab_size": 150144,
}
# layer 0: full attention (NoPE) with the dense MLP; 1: sliding (RoPE) and 2: full, both sparse
TINY = {
    **PUBLISHED,
    "hidden_size": 64,
    "intermediate_size": 96,
    "head_dim": 32,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 3,
    "layer_types": [FULL, SLIDING, FULL],
    "no_rope_layer_indices": [0, 2],
    "mlp_only_layers": [0],
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 64,
    "num_experts": 32,
    "sliding_window": 41,
    "vocab_size": 160,
    "max_position_embeddings": 256,
    "bos_token_id": 1,
    "eos_token_id": [2],
    "pad_token_id": 0,
}


def grid(fmt, out_dim, in_dim, g, scale=0.1):
    """A random [out, in] bf16 matrix on fmt's grid (blocks of 16 outputs of one input)."""
    w = torch.randn(out_dim, in_dim, generator=g) * scale
    if fmt == "bf16":
        return w.to(torch.bfloat16)
    return bfp(w.T.contiguous(), {"bfp4": 3, "bfp8": 7}[fmt]).T.contiguous().to(torch.bfloat16)


def tiny_tensors(config, seed=0):
    """{name: tensor} and quant4.json's layers of a tiny flint checkpoint, as the published export
    names them: per-expert matrices, `softmax_offset` sinks, fused expert declarations."""
    c = F.Config(config)
    g = torch.Generator().manual_seed(seed)
    tensors, layers = {}, {}
    record = {"format": "bfp4", "online": False}
    for i in range(c.layers):
        p = f"model.layers.{i}."
        decl = layers[str(i)] = {}
        for name, shape in F.layer_shapes(c, i).items():
            if len(shape) == 1:
                tensors[p + name] = (1 + 0.1 * torch.randn(shape, generator=g)).to(torch.bfloat16)
            elif name == "mlp.gate.weight":
                tensors[p + name] = grid("bf16", *shape, g, scale=0.5)
                decl["mlp.gate"] = {"format": "bf16", "online": False}
            else:
                tensors[p + name] = grid("bfp4", *shape, g)
                if not name.startswith("mlp.experts."):
                    decl[name.removesuffix(".weight")] = dict(record)
        if c.is_sparse(i):
            decl[EXPERT_GU] = dict(record)
            decl[EXPERT_DOWN] = dict(record)
        sinks = torch.randn(c.heads, generator=g)
        sinks[0] = 3.0  # one head whose sink takes most of the attention
        tensors[p + "self_attn.softmax_offset"] = sinks.to(torch.bfloat16)
    tensors["model.embed_tokens.weight"] = grid("bf16", c.vocab, c.dim, g, scale=1.0)
    tensors["model.norm.weight"] = (1 + 0.1 * torch.randn(c.dim, generator=g)).to(torch.bfloat16)
    tensors["lm_head.weight"] = grid("bf16", c.vocab, c.dim, g)
    return tensors, layers


def write_tiny(root, config=TINY, edit=None):
    tensors, layers = tiny_tensors(config)
    if edit is not None:
        edit(tensors, layers)
    root = write_export(root, tensors, layers, config, lm_head="bf16")
    index = root / "model.safetensors.index.json"  # transformers reads the index's metadata
    index.write_text(json.dumps({"metadata": {}, **json.loads(index.read_text())}))
    return root, tensors


@pytest.fixture
def tiny(tmp_path):
    root, tensors = write_tiny(tmp_path / "tiny")
    return root, F.Config(TINY), tensors


def test_family_and_modes():
    assert FAMILIES["flint"] == "flint"
    ex = type("Ex", (), {"model_type": "flint"})()
    check_modes(ex)
    with pytest.raises(NotImplementedError, match="flint: speculative"):
        check_modes(ex, speculative=True)
    with pytest.raises(NotImplementedError, match="flint: trace"):
        check_modes(ex, trace=True)


def test_published_config():
    c = F.Config(PUBLISHED)
    assert (c.dim, c.heads, c.kv_heads, c.head_dim, c.qk_norm) == (2048, 32, 4, 128, True)
    assert (c.experts, c.k, c.expert, c.shared, c.dense) == (256, 6, 512, 1024, 6144)
    assert (c.window, c.theta, c.norm, c.scale) == (513, 10000.0, True, 1.0)
    assert c.sparse == [False, False] + [True] * 47
    assert [i for i, t in enumerate(c.types) if t == FULL] == PUBLISHED["no_rope_layer_indices"]
    assert c.attention_scale == pytest.approx(128**-0.5)
    stepped = F.Config({**PUBLISHED, "decoder_sparse_step": 2})
    assert stepped.sparse[:6] == [False, False, False, True, False, True]


@pytest.mark.parametrize(
    "change,error",
    [
        ({"hidden_act": "gelu"}, NotImplementedError),
        ({"attention_bias": True}, NotImplementedError),
        ({"tie_word_embeddings": True}, NotImplementedError),
        ({"router_score_function": "softmax"}, NotImplementedError),
        ({"softmax_type": "vanilla"}, NotImplementedError),
        ({"use_sliding_window": False}, NotImplementedError),
        ({"rope_parameters": {"rope_type": "yarn", "factor": 4.0}}, NotImplementedError),
        ({"partial_rotary_factor": 0.5}, NotImplementedError),
        ({"no_rope_layer_indices": [0, 1]}, NotImplementedError),
        ({"num_experts_per_tok": 17}, NotImplementedError),
        ({"moe_intermediate_size": 500}, NotImplementedError),
        ({"decoder_sparse_step": 0}, NotImplementedError),
        ({"layer_types": [FULL] * 48 + ["chunked_attention"]}, NotImplementedError),
        ({"layer_types": [FULL] * 48}, ExportError),
    ],
)
def test_config_refusals(change, error):
    with pytest.raises(error):
        F.Config({**PUBLISHED, **change})


def test_expert_formats_expand_per_expert():
    tc = {"num_experts": 3}
    out = F.expert_formats(
        {(2, EXPERT_GU): "bfp4", (2, EXPERT_DOWN): "bfp8", (2, "mlp.gate"): "bf16"}, tc
    )
    assert out[(2, "mlp.experts.2.gate_proj")] == out[(2, "mlp.experts.0.up_proj")] == "bfp4"
    assert out[(2, "mlp.experts.1.down_proj")] == "bfp8" and out[(2, "mlp.gate")] == "bf16"
    assert len(out) == 3 * 3 + 1 and (2, EXPERT_GU) not in out
    with pytest.raises(ExportError, match="two formats"):
        F.expert_formats({(2, EXPERT_GU): "bfp4", (2, "mlp.experts.1.up_proj"): "bfp8"}, tc)


def test_export_layout_and_validation(tiny):
    root, c, tensors = tiny
    ex = Export(root)
    try:
        assert ex.model_type == "flint" and ex.prefix == "model."
        assert ex.head_name == "lm_head.weight" and ex.head_format == "bf16"
        assert ex.formats[(1, "mlp.experts.31.down_proj")] == "bfp4"
        assert (1, EXPERT_GU) not in ex.formats
        assert len([k for k in ex.formats if k[0] == 1]) == 4 + 3 + 1 + 3 * c.experts
        F.validate(ex, c, [0, 1, 2], head=True)
        assert moe.expert_format(ex, 2, "up_proj", c) == "bfp4"
        names = [name for _, _, _, name in ex.matrices()]
        assert all(name in ex.weight_map for name in names)
        assert {proj for layer, proj, _, _ in ex.matrices() if layer == 1} - {"mlp.gate"} == set(
            F.projections(c, 1)
        )
        assert F.sink_name(ex, 2) == "model.layers.2.self_attn.softmax_offset"
        for proj in moe.GLU:
            stacked = moe.stacked(ex, 1, proj, c)
            for e in (0, 13, c.experts - 1):
                assert torch.equal(
                    stacked[0, e], tensors[f"model.layers.1.mlp.experts.{e}.{proj}.weight"].T
                )
    finally:
        ex.close()


def test_validation_refusals(tmp_path):
    c = F.Config(TINY)

    def no_sinks(tensors, layers):
        del tensors["model.layers.1.self_attn.softmax_offset"]

    def biased(tensors, layers):
        tensors["model.layers.0.self_attn.q_proj.bias"] = torch.zeros(128, dtype=torch.bfloat16)

    def gated_shared(tensors, layers):
        tensors["model.layers.1.mlp.shared_expert_gate.weight"] = torch.zeros(
            1, 64, dtype=torch.bfloat16
        )

    def mixed(tensors, layers):
        layers["0"]["self_attn.k_proj"]["format"] = "bfp8"
        tensors["model.layers.0.self_attn.k_proj.weight"] = grid(
            "bfp8", 64, 64, torch.Generator().manual_seed(1)
        )

    def unformatted(tensors, layers):
        del layers["2"][EXPERT_DOWN]

    def quantized_router(tensors, layers):
        layers["1"]["mlp.gate"]["format"] = "bfp8"

    def reshaped(tensors, layers):
        tensors["model.layers.2.mlp.experts.5.up_proj.weight"] = torch.zeros(
            64, 64, dtype=torch.bfloat16
        )

    for name, edit, error in (
        ("no_sinks", no_sinks, ExportError),
        ("biased", biased, NotImplementedError),
        ("gated_shared", gated_shared, ExportError),
        ("mixed", mixed, NotImplementedError),
        ("unformatted", unformatted, ExportError),
        ("quantized_router", quantized_router, NotImplementedError),
        ("reshaped", reshaped, ExportError),
    ):
        root, _ = write_tiny(tmp_path / name, edit=edit)
        ex = Export(root)
        try:
            with pytest.raises(error):
                F.validate(ex, c, [0, 1, 2], head=True)
        finally:
            ex.close()


def router_math(logits, k, norm):
    """What route() runs on the device, in torch: the top k sigmoids (ties to the lower id),
    their sigmoids over their sum."""
    scores = logits.float().sigmoid()
    order = torch.sort(-scores, dim=-1, stable=True).indices[:, :k]
    chosen = scores.gather(-1, order)
    if norm:
        chosen = chosen / chosen.sum(-1, keepdim=True)
    return order, chosen


@pytest.mark.parametrize("norm", [True, False])
def test_router_math_matches_transformers(norm):
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "FlintConfig"):
        pytest.skip("transformers without flint")
    from transformers.models.flint.modeling_flint import FlintTopKRouter

    cfg = tf.FlintConfig(**{k: v for k, v in TINY.items() if k != "architectures"})
    cfg.norm_topk_prob = norm
    router = FlintTopKRouter(cfg)
    g = torch.Generator().manual_seed(5)
    router.weight.data = torch.randn(cfg.num_experts, cfg.hidden_size, generator=g)
    x = torch.randn(40, cfg.hidden_size, generator=g)
    logits, weights, ids = router(x)
    torch.testing.assert_close(logits, x @ router.weight.T)
    want_ids, want_w = router_math(logits, cfg.num_experts_per_tok, norm)
    assert torch.equal(ids.sort(-1).values, want_ids.sort(-1).values)
    torch.testing.assert_close(
        weights.gather(-1, ids.argsort(-1)), want_w.gather(-1, want_ids.argsort(-1))
    )


def _transformers_flint():
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "FlintForCausalLM"):
        pytest.skip("transformers without flint")
    return tf


def test_reference_loads_as_transformers_converts(tiny):
    """pcc's reference reads the export's tensors into FlintForCausalLM (experts stacked, gate
    before up; softmax_offset as the sinks) exactly as transformers' own checkpoint conversion,
    truncated to the checked layers, and runs it."""
    tf = _transformers_flint()
    from tensix_runner import pcc

    root, c, _ = tiny
    ex = Export(root)
    try:
        ref = pcc._hf_model(ex, layers=[1])
        assert ref.config.num_hidden_layers == 2 and ref.config.layer_types == [FULL, SLIDING]
        assert ref.config._attn_implementation == "eager"
        full = tf.FlintForCausalLM.from_pretrained(str(root), dtype=torch.float32)
        mine, theirs = ref.state_dict(), full.state_dict()
        assert set(mine) <= set(theirs)
        for key, value in mine.items():
            assert torch.equal(value, theirs[key]), key
        tokens = [3, 9, 27, 81, 100, 7, 5, 140, 11, 12, 13]
        rec = pcc.reference(ex, tokens, [0, 1, 2])
        assert [rec[i][1].shape for i in range(3)] == [(len(tokens), c.dim)] * 3
        routes = pcc.route_reference(ex, tokens, [1, 2])
        assert all(len(ids) == len(tokens) and len(ids[0]) == c.k for _, ids in routes.values())
    finally:
        ex.close()


def published_recipe(layer, proj):
    """The formats of Xylolabs/flint-Tenstorrent-Tensix's bfp4-packed export."""
    return "bf16" if layer is None or proj == "mlp.gate" else "bfp4"


def test_published_model_fits_a_32_gb_blackhole():
    c = F.Config(PUBLISHED)
    need, card, fits = F.card_budget(c, published_recipe, 4224, 32 * 2**30)
    assert fits, (need, card)
    resident, peak, _ = F.dram_plan(c, published_recipe, range(c.layers), True, 4224, 8)
    assert 21.0 * 2**30 < resident * 8 < 23.5 * 2**30
    assert peak * 8 < 2 * 2**30 and need > resident * 8
    longer = F.dram_plan(c, published_recipe, [2], False, 8192, 8)[0]
    assert longer > F.dram_plan(c, published_recipe, [2], False, 4224, 8)[0]


@pytest.mark.device
def test_device_route_matches_transformers(tiny, device):
    tf = _transformers_flint()
    import ttnn
    from transformers.models.flint.modeling_flint import FlintTopKRouter

    _, c, _ = tiny
    cfg = tf.FlintConfig(**{k: v for k, v in TINY.items() if k != "architectures"})
    router = FlintTopKRouter(cfg)
    g = torch.Generator().manual_seed(9)
    router.weight.data = torch.randn(c.experts, c.dim, generator=g)
    logits, want_w, want_ids = router(torch.randn(32, c.dim, generator=g))
    assert torch.equal(want_ids.sort(-1).values, router_math(logits, c.k, True)[0].sort(-1).values)
    rows = ttnn.from_torch(
        logits.reshape(1, 1, 32, c.experts),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    ids, w = F.route(rows, c)
    got_ids = ttnn.to_torch(ttnn.typecast(ids, ttnn.uint32)).reshape(-1, c.k)[:32].long()
    got_w = ttnn.to_torch(w).reshape(-1, c.k)[:32].float()
    assert torch.equal(got_ids.sort(-1).values, want_ids.sort(-1).values)
    order = got_ids.argsort(-1)
    torch.testing.assert_close(
        got_w.gather(-1, order), want_w.gather(-1, want_ids.argsort(-1)), rtol=2e-3, atol=1e-4
    )


@pytest.mark.device
def test_layers_match_reference(tiny, device):
    """Each layer at PCC 0.99 against transformers: a 64-row prefill (past the 41-row window of
    the sliding layer) and decode steps at 64 and 65, and every token's routes."""
    _transformers_flint()
    from tensix_runner import pcc
    from tensix_runner.models import load

    root, c, _ = tiny
    ex = Export(root)
    try:
        model = load(ex, device, max_seq=96, layers=[0, 1, 2], head=False)
        tokens = [(7 * t + 3) % c.vocab for t in range(66)]
        res = pcc.check_layers(model, tokens, 64, [0, 1, 2], log=print)
        assert res and all(r >= 0.99 for r, _ in res.values()), res
        routes = pcc.check_routes(model, tokens, 64, [1, 2], log=print)
        assert all(same == n for same, n, _ in routes.values()), routes
    finally:
        ex.close()


@pytest.mark.device
def test_greedy_matches_reference(tiny, device):
    _transformers_flint()
    from tensix_runner import pcc
    from tensix_runner.models import load

    root, _, _ = tiny
    ex = Export(root)
    try:
        model = load(ex, device, max_seq=64)
        tokens = [1, 5, 9, 33, 70, 101, 7, 8]
        want, logits = pcc.greedy_reference(ex, tokens, 4)
        got = [model.prefill(tokens)]
        for step in range(3):
            got.append(model.decode(want[step], len(tokens) + step))
        _, _, wrong = pcc.compare_greedy(got, want, logits)
        assert not wrong, (got, want)
    finally:
        ex.close()
