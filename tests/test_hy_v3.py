# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""HY-V3 MoE (Hy-MT3-30B-A3B) on the host: the config's refusals, a tiny synthetic export without
quant4.json (formats from the stored grids, mixed expert formats as the published bfp4m variant
stores them), its layout checks, the DRAM plan of the published model, and transformers' HYV3
router against the routing rule; on a device (or ttsim), the device router on random logits and
each layer of the tiny export against transformers."""

import json
from types import SimpleNamespace

import pytest
import torch
from conftest import write_export

from tensix_runner.bfp import bfp
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, check_modes
from tensix_runner.models import hy_v3 as H
from tensix_runner.models import minicpm5_moe as moe

PUBLISHED = {
    "architectures": ["HYV3ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 120000,
    "dtype": "bfloat16",
    "enable_attention_fp32_softmax": False,
    "enable_lm_head_fp32": True,
    "enable_moe_fp32_combine": False,
    "eod_token_id": 120026,
    "eos_token_id": 120025,
    "expert_hidden_dim": 768,
    "first_k_dense_replace": 1,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 6912,
    "max_position_embeddings": 262144,
    "mlp_bias": False,
    "mlp_layer_types": ["dense"] + ["sparse"] * 47,
    "model_type": "hy_v3",
    "moe_intermediate_size": 768,
    "moe_router_enable_expert_bias": True,
    "moe_router_use_sigmoid": True,
    "num_attention_heads": 32,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 48,
    "num_key_value_heads": 4,
    "num_shared_experts": 1,
    "pad_token_id": 120002,
    "qk_norm": True,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {"rope_theta": 11158840.0, "rope_type": "default"},
    "route_norm": True,
    "router_scaling_factor": 2.826,
    "tie_word_embeddings": False,
    "vocab_size": 120832,
}
TINY = {
    **PUBLISHED,
    "hidden_size": 128,
    "intermediate_size": 192,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 64,
    "num_hidden_layers": 3,
    "mlp_layer_types": ["dense", "sparse", "sparse"],
    "vocab_size": 256,
    "moe_intermediate_size": 64,
    "expert_hidden_dim": 64,
    "num_experts": 32,
    "num_experts_per_tok": 4,
    "max_position_embeddings": 512,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
    "eod_token_id": 3,
}
# The published bfp4m variant: BFP8 experts in layers 1 to 3 and 44 to 47, BFP4 gate and up
# matrices (BFP8 down) in the others; everything else BFP8, the router and head BF16.
BFP8_EXPERTS = {1, 2, 3, 44, 45, 46, 47}


def bfp4m(layer, proj):
    if layer is None:
        return "bf16"
    if proj.startswith("mlp.experts.") and not proj.endswith("down_proj"):
        return "bfp8" if layer in BFP8_EXPERTS else "bfp4"
    return "bfp8"


def grid(fmt, out_dim, in_dim, g, scale=0.1):
    """A random [out, in] bf16 matrix on fmt's grid (blocks of 16 outputs of one input)."""
    w = torch.randn(out_dim, in_dim, generator=g) * scale
    if fmt == "bf16":
        return w.to(torch.bfloat16)
    return bfp(w.T.contiguous(), {"bfp4": 3, "bfp8": 7}[fmt]).T.contiguous().to(torch.bfloat16)


def tiny_tensors(c, seed=0):
    """{name: tensor} of a tiny HY-V3 checkpoint, tensor names as Tencent stores them: layer 1's
    experts BFP4 gate and up with BFP8 down, layer 2's all BFP8, the rest BFP8 and the router
    BF16."""
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for i in range(c.layers):
        p = f"model.layers.{i}."
        for name, (shape, dtypes) in H.layer_shapes(c, i).items():
            if name == H.BIAS:
                tensors[p + name] = torch.randn(shape, generator=g) * 0.05
            elif len(shape) == 1:
                tensors[p + name] = (1 + 0.1 * torch.randn(shape, generator=g)).to(torch.bfloat16)
            elif name == H.ROUTER + ".weight":
                tensors[p + name] = grid("bf16", *shape, g)
            else:
                fmt = "bfp8"
                if name.startswith("mlp.experts.") and not name.endswith("down_proj.weight"):
                    fmt = "bfp4" if i == 1 else "bfp8"
                tensors[p + name] = grid(fmt, *shape, g)
    tensors["model.embed_tokens.weight"] = grid("bf16", c.vocab, c.dim, g, 1.0)
    tensors["model.norm.weight"] = torch.ones(c.dim, dtype=torch.bfloat16)
    tensors["lm_head.weight"] = grid("bf16", c.vocab, c.dim, g)
    return tensors


def write_tiny(root, config=TINY, edit=None):
    """The tiny export as published: safetensors with an index (and its metadata, which
    transformers reads), config.json, no quant4.json."""
    c = H.Config(config)
    tensors = tiny_tensors(c)
    if edit is not None:
        edit(tensors)
    root = write_export(root, tensors, {}, config)
    (root / "quant4.json").unlink()
    index = root / "model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {}, **json.loads(index.read_text())}))
    return root, c, tensors


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setenv("TENSIX_RUNNER_CACHE_DIR", str(tmp_path / "cache"))
    return write_tiny(tmp_path / "tiny")


def test_family_and_modes():
    assert FAMILIES["hy_v3"] == "hy_v3"
    ex = SimpleNamespace(model_type="hy_v3")
    check_modes(ex)
    with pytest.raises(NotImplementedError, match="hy_v3: speculative"):
        check_modes(ex, speculative=True)
    with pytest.raises(NotImplementedError, match="hy_v3: trace"):
        check_modes(ex, trace=True)


def test_published_config():
    c = H.Config(PUBLISHED)
    assert (c.dim, c.layers, c.heads, c.kv_heads, c.head_dim, c.qk_norm) == (
        2048,
        48,
        32,
        4,
        128,
        True,
    )
    assert (c.experts, c.k, c.expert, c.shared, c.dense) == (128, 8, 768, 768, 6912)
    assert c.types == ["dense"] + ["sparse"] * 47
    assert (c.theta, c.rope_scaling, c.scale, c.norm, c.groups) == (
        11158840.0,
        None,
        2.826,
        True,
        (1, 1),
    )
    assert c.eps == 1e-5 and c.attention_scale == pytest.approx(128**-0.5)
    implicit = dict(PUBLISHED)
    del implicit["mlp_layer_types"]
    assert H.Config(implicit).types == c.types  # transformers' default: layer 0 dense
    assert H.Config({**PUBLISHED, "num_shared_experts": 2}).shared == 1536


@pytest.mark.parametrize(
    "change",
    [
        {"moe_router_use_sigmoid": False},
        {"moe_router_enable_expert_bias": False},
        {"route_norm": False},
        {"qk_norm": False},
        {"enable_moe_fp32_combine": True},
        {"enable_moe_fp32_combine": None},
        {"enable_attention_fp32_softmax": True},
        {"attention_bias": True},
        {"mlp_bias": True},
        {"hidden_act": "gelu"},
        {"tie_word_embeddings": True},
        {"sliding_window": 4096},
        {"num_experts_per_tok": 17},
        {"num_experts": 100},
        {"num_shared_experts": 0},
        {"expert_hidden_dim": 1536},
        {"router_scaling_factor": 4.5},
        {"rope_parameters": {"rope_theta": 1e6, "rope_type": "yarn", "factor": 4.0}},
        {"rope_parameters": {"rope_theta": 1e6, "rope_type": "default", "factor": 2.0}},
        {"partial_rotary_factor": 0.5},
        {"mlp_layer_types": ["dense", "moe"] + ["sparse"] * 46},
        {"mlp_layer_types": ["dense"] * 47},
    ],
)
def test_config_refusals(change):
    with pytest.raises(NotImplementedError):
        H.Config({**PUBLISHED, **change})


def test_config_refuses_unread_first_k_dense_replace():
    implicit = {k: v for k, v in PUBLISHED.items() if k != "mlp_layer_types"}
    with pytest.raises(NotImplementedError, match="first_k_dense_replace"):
        H.Config({**implicit, "first_k_dense_replace": 2})


def test_export_formats_from_grids_and_validation(tiny):
    root, c, _ = tiny
    ex = Export(root)
    try:
        assert ex.model_type == "hy_v3" and ex.prefix == "model."
        assert ex.head_name == "lm_head.weight" and ex.head_format == "bf16"
        f = ex.formats
        assert f[(1, "mlp.experts.31.gate_proj")] == "bfp4"
        assert f[(1, "mlp.experts.31.down_proj")] == "bfp8"
        assert f[(2, "mlp.experts.0.up_proj")] == "bfp8"
        assert f[(1, H.ROUTER)] == "bf16"
        assert f[(0, "mlp.gate_proj")] == "bfp8"
        H.validate(ex, c, [0, 1, 2], head=True)
        assert [moe.expert_format(ex, 1, proj, c) for proj in moe.GLU] == ["bfp4", "bfp4", "bfp8"]
        assert set(H.projections(c, 1)) == {p for layer, p in f if layer == 1} - {H.ROUTER}
        assert len(H.projections(c, 1)) == 4 + 3 + 3 * c.experts
        assert set(H.projections(c, 0)) == {p for layer, p in f if layer == 0}
        with pytest.raises(ValueError, match="outside"):
            H.validate(ex, c, [3], head=False)
    finally:
        ex.close()


def test_validation_refusals(tmp_path, monkeypatch):
    monkeypatch.setenv("TENSIX_RUNNER_CACHE_DIR", str(tmp_path / "cache"))

    def missing_expert(t):
        del t["model.layers.1.mlp.experts.3.up_proj.weight"]

    def mixed_experts(t):
        w = t["model.layers.1.mlp.experts.3.up_proj.weight"].float()
        t["model.layers.1.mlp.experts.3.up_proj.weight"] = grid("bfp8", *w.shape, torch.Generator())

    def biased(t):
        t["model.layers.0.self_attn.q_proj.bias"] = torch.zeros(128, dtype=torch.bfloat16)

    def reshaped_router(t):
        t["model.layers.1.mlp.router.gate.weight"] = torch.zeros(31, 128, dtype=torch.bfloat16)

    def no_bias(t):
        del t["model.layers.2.mlp.expert_bias"]

    def int_bias(t):
        t["model.layers.2.mlp.expert_bias"] = torch.zeros(32, dtype=torch.int32)

    def split_qkv(t):
        w = t["model.layers.0.self_attn.k_proj.weight"].float()
        t["model.layers.0.self_attn.k_proj.weight"] = grid("bf16", *w.shape, torch.Generator())

    def tied(t):
        del t["lm_head.weight"]

    for name, edit, error in (
        ("missing_expert", missing_expert, ExportError),
        ("mixed_experts", mixed_experts, NotImplementedError),
        ("biased", biased, NotImplementedError),
        ("reshaped_router", reshaped_router, ExportError),
        ("no_bias", no_bias, ExportError),
        ("int_bias", int_bias, ExportError),
        ("split_qkv", split_qkv, NotImplementedError),
        ("tied", tied, ExportError),
    ):
        root, c, _ = write_tiny(tmp_path / name, edit=edit)
        ex = Export(root)
        try:
            with pytest.raises(error):
                H.validate(ex, c, [0, 1, 2], head=True)
        finally:
            ex.close()


def test_stacked_experts_are_the_stored_ones(tiny):
    root, c, tensors = tiny
    ex = Export(root)
    try:
        for proj in moe.GLU:
            stacked = moe.stacked(ex, 1, proj, c)
            assert stacked.shape == (
                1,
                c.experts,
                *tensors[f"model.layers.1.mlp.experts.0.{proj}.weight"].T.shape,
            )
            for e in (0, 17, c.experts - 1):
                assert torch.equal(
                    stacked[0, e], tensors[f"model.layers.1.mlp.experts.{e}.{proj}.weight"].T
                )
    finally:
        ex.close()


def test_published_model_fits_one_32_gib_chip():
    """Weights, the KV cache at 2048 positions and the peak scratch of the published bfp4m variant
    on 8 DRAM banks (a 32 GiB Blackhole), and on 7 banks of 4 GiB."""
    c = H.Config(PUBLISHED)
    resident, peak, largest = H.dram_plan(c, bfp4m, range(c.layers), True, 2048, 8)
    assert 22.5 * 2**30 < resident * 8 < 23.5 * 2**30
    assert peak * 8 < 2**30 and largest < 2**27
    need, _, fits = H.card_budget(c, bfp4m, 2048, 32 * 2**30)
    assert fits and need > resident * 8
    assert H.card_budget(c, bfp4m, 2048, 28 * 2**30, banks=7)[2]

    # BFP8 experts everywhere would not fit 28 GiB
    def bfp8(layer, proj):
        return "bf16" if layer is None else "bfp8"

    assert not H.card_budget(c, bfp8, 2048, 28 * 2**30, banks=7)[2]


def test_dram_plan_grows_with_layers_and_context():
    c = H.Config(PUBLISHED)
    one = H.dram_plan(c, bfp4m, [4], False, 1024, 8)[0]
    two = H.dram_plan(c, bfp4m, [4, 5], False, 1024, 8)[0]
    longer = H.dram_plan(c, bfp4m, [4], False, 8192, 8)[0]
    wider = H.dram_plan(c, bfp4m, [3], False, 1024, 8)[0]  # BFP8 experts
    assert two > one and longer > one and wider > one
    assert H.dram_plan(c, bfp4m, [0], False, 1024, 8)[0] < one  # the dense layer


def routing_rule(logits, bias, k, scale):
    """The device's route (minicpm5_moe.route) in torch: experts by sigmoid + bias, weights the
    chosen uncorrected sigmoids over their sum (plus 1e-20) times scale."""
    scores = logits.float().sigmoid()
    ids = (scores + bias).topk(k, dim=-1).indices
    chosen = scores.gather(-1, ids)
    return ids, chosen / (chosen.sum(-1, keepdim=True) + 1e-20) * scale


def hf_router(config):
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "HYV3Config"):
        pytest.skip("transformers without HY-V3")
    from transformers.models.hy_v3.modeling_hy_v3 import HYV3TopKRouter

    return HYV3TopKRouter(tf.HYV3Config(**config))


def test_routing_rule_matches_transformers():
    router = hf_router({k: v for k, v in TINY.items() if k not in ("architectures",)})
    c = H.Config(TINY)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        router.weight.copy_(torch.randn(c.experts, c.dim, generator=g) * 0.1)
        x = torch.randn(40, c.dim, generator=g)
        bias = torch.randn(c.experts, generator=g) * 0.1
        logits, w, ids = router(x, bias)
    want_ids, want_w = routing_rule(logits, bias, c.k, c.scale)
    order, want_order = ids.sort(-1), want_ids.sort(-1)
    assert torch.equal(order.values, want_order.values)
    assert torch.allclose(w.gather(-1, order.indices), want_w.gather(-1, want_order.indices))


def test_transformers_reference_on_the_export(tiny):
    """pcc's reference loads the export in transformers (Tencent's tensor names renamed and the
    experts fused by its conversion mapping), truncated to the checked layers, and its router
    reads the stored router and expert bias."""
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "HYV3ForCausalLM"):
        pytest.skip("transformers without HY-V3")
    from tensix_runner import pcc

    root, c, tensors = tiny
    ex = Export(root)
    try:
        model = pcc._hf_model(ex, layers=[1])
        assert model.config.num_hidden_layers == 2
        assert model.config.mlp_layer_types == ["dense", "sparse"]
        mlp = model.model.layers[1].mlp
        assert torch.equal(
            mlp.gate.weight, tensors["model.layers.1.mlp.router.gate.weight"].float()
        )
        assert torch.equal(mlp.e_score_correction_bias, tensors["model.layers.1.mlp.expert_bias"])
        tokens = [3, 9, 27, 81, 100, 7, 5, 140, 200, 11]
        x, ids = pcc.route_reference(ex, tokens, [1])[1]
        assert x.shape == (len(tokens), c.dim) and len(ids) == len(tokens)
        logits = x @ tensors["model.layers.1.mlp.router.gate.weight"].float().T
        want, _ = routing_rule(logits, tensors["model.layers.1.mlp.expert_bias"], c.k, c.scale)
        assert ids == want.sort(-1).values.tolist()
    finally:
        ex.close()


def test_packed_reference_decodes_only_the_truncated_layers(tiny, monkeypatch):
    """A packed export's reference is built from decoded tensors; truncated to layer 1 it reads no
    tensor of layer 2."""
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "HYV3ForCausalLM"):
        pytest.skip("transformers without HY-V3")
    from tensix_runner import pcc

    root, _, _ = tiny
    ex = Export(root)
    try:
        ex.records = {}  # the state-dict path a tile-packed export takes
        read = []
        get = ex.get
        monkeypatch.setattr(ex, "get", lambda name: read.append(name) or get(name))
        model = pcc._hf_model(ex, layers=[1])
        assert model.config.num_hidden_layers == 2
        assert read and not [n for n in read if n.startswith("model.layers.2.")]
        assert "model.layers.1.mlp.experts.31.down_proj.weight" in read
    finally:
        ex.close()


@pytest.mark.device
def test_device_route_matches_the_rule(device):
    """minicpm5_moe.route on the device: the chosen experts and weights of random float32 logits."""
    ttnn = pytest.importorskip("ttnn")
    c = H.Config(TINY)
    g = torch.Generator().manual_seed(2)
    # biased scores 0.02 apart in every row (several bf16 steps), so the top k is unambiguous
    bias = (torch.randint(-5, 6, (1, 1, 1, c.experts), generator=g) * 0.02).float()
    levels = 0.2 + 0.02 * torch.stack([torch.randperm(c.experts, generator=g) for _ in range(32)])
    p = levels.reshape(1, 1, 32, c.experts) - bias
    logits = torch.log(p / (1 - p))

    def put(t):
        return ttnn.as_tensor(
            t,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    ids, w = moe.route(put(logits), put(bias), c)
    got_ids = ttnn.to_torch(ttnn.typecast(ids, ttnn.uint32)).reshape(32, c.k).long()
    got_w = ttnn.to_torch(w).reshape(32, c.k).float()
    want_ids, want_w = routing_rule(logits.reshape(32, -1), bias.reshape(-1), c.k, c.scale)
    assert torch.equal(got_ids.sort(-1).values, want_ids.sort(-1).values)
    order, want_order = got_ids.sort(-1), want_ids.sort(-1)
    assert torch.allclose(
        got_w.gather(-1, order.indices), want_w.gather(-1, want_order.indices), atol=2e-2
    )


@pytest.mark.device
def test_tiny_layers_match_transformers(tiny, device):
    """Each layer of the tiny export (dense, BFP4/BFP8 experts, BFP8 experts) against
    transformers: a 32-row prefill and two decode steps at PCC 0.99 or better."""
    pytest.importorskip("ttnn")
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "HYV3ForCausalLM"):
        pytest.skip("transformers without HY-V3")
    from tensix_runner import pcc
    from tensix_runner.models import load

    root, _, _ = tiny
    ex = Export(root)
    try:
        model = load(ex, device, max_seq=64, layers=[0, 1, 2], head=False)
        tokens = [(7 * t + 3) % 250 + 4 for t in range(34)]
        res = pcc.check_layers(model, tokens, 32, [0, 1, 2], log=print)
        assert set(res) == {(i, s) for i in range(3) for s in ("prefill", 32, 33)}
        assert all(r >= 0.99 for r, _ in res.values()), res
    finally:
        ex.close()
