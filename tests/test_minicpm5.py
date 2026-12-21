# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""MiniCPM5 MoE on the host: the config's refusals, the gated q_proj split, a tiny synthetic
export's layout checks and exact packing, the DRAM plan of the published model, the sampling
settings, and transformers' router on the export (where transformers has MiniCPM5)."""

import json
from types import SimpleNamespace

import pytest
import torch
from conftest import write_export

from tensix_runner import generate, serve_worker
from tensix_runner.bfp import bfp, on_grid
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, check_modes
from tensix_runner.models import minicpm5 as M
from tensix_runner.models import minicpm5_moe as moe

PUBLISHED = {
    "model_type": "minicpm5_moe",
    "architectures": ["MiniCPM5MoEForCausalLM"],
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "max_position_embeddings": 524288,
    "num_attention_heads": 32,
    "num_hidden_layers": 28,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 5000000,
    "tie_word_embeddings": False,
    "vocab_size": 130560,
    "head_dim": 128,
    "moe_intermediate_size": 512,
    "n_routed_experts": 160,
    "n_shared_experts": 1,
    "num_experts_per_tok": 16,
    "first_k_dense_replace": 1,
    "routed_scaling_factor": 3.66,
    "use_gated_attention": True,
    "bos_token_id": 0,
    "eos_token_id": [1, 130073],
    "pad_token_id": 1,
}
TINY = {
    **PUBLISHED,
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "vocab_size": 160,
    "head_dim": 32,
    "moe_intermediate_size": 32,
    "n_routed_experts": 32,
    "num_experts_per_tok": 4,
    "routed_scaling_factor": 2.5,
    "max_position_embeddings": 256,
    "eos_token_id": [1, 2],
}


def grid(fmt, out_dim, in_dim, g):
    """A random [out, in] bf16 matrix on fmt's grid (blocks of 16 outputs of one input)."""
    w = torch.randn(out_dim, in_dim, generator=g) * 0.1
    if fmt == "bf16":
        return w.to(torch.bfloat16)
    return bfp(w.T.contiguous(), {"bfp4": 3, "bfp8": 7}[fmt]).T.contiguous().to(torch.bfloat16)


def tiny_tensors(c, experts_fmt="bfp4", seed=0):
    """{name: tensor} and quant4.json's layers of a tiny MiniCPM5 MoE checkpoint."""
    g = torch.Generator().manual_seed(seed)
    tensors, layers = {}, {}
    for i in range(c.layers):
        p = f"model.layers.{i}."
        layers[str(i)] = {}
        for name, (shape, dtype) in M.layer_shapes(c, i).items():
            if dtype == "F32":
                tensors[p + name] = torch.randn(shape, generator=g) * 0.05
            elif len(shape) == 1:
                tensors[p + name] = (1 + 0.1 * torch.randn(shape, generator=g)).to(torch.bfloat16)
            elif name == "mlp.gate.weight":
                tensors[p + name] = grid("bf16", *shape, g)
            else:
                fmt = experts_fmt if name.startswith("mlp.experts.") else "bfp8"
                tensors[p + name] = grid(fmt, *shape, g)
                layers[str(i)][name.removesuffix(".weight")] = {"format": fmt, "online": False}
    tensors["model.embed_tokens.weight"] = grid("bf16", c.vocab, c.dim, g)
    tensors["model.norm.weight"] = torch.ones(c.dim, dtype=torch.bfloat16)
    tensors["lm_head.weight"] = grid("bfp8", c.vocab, c.dim, g)
    return tensors, layers


@pytest.fixture
def tiny(tmp_path):
    c = M.Config(TINY)
    tensors, layers = tiny_tensors(c)
    root = write_export(
        tmp_path / "tiny", tensors, layers, TINY, lm_head="bfp8", lm_head_tensor="lm_head.weight"
    )
    (root / "generation_config.json").write_text(
        json.dumps({"do_sample": True, "temperature": 1.0, "top_p": 0.95})
    )
    return root, c, tensors


def test_family_and_modes():
    assert FAMILIES["minicpm5_moe"] == "minicpm5"
    ex = SimpleNamespace(model_type="minicpm5_moe")
    check_modes(ex, trace=True)
    with pytest.raises(NotImplementedError, match="minicpm5_moe"):
        check_modes(ex, speculative=True)


def test_published_config():
    c = M.Config(PUBLISHED)
    assert (c.heads, c.kv_heads, c.head_dim, c.qk_norm) == (32, 2, 128, False)
    assert (c.experts, c.k, c.expert, c.shared, c.dense) == (160, 16, 512, 512, 8192)
    assert c.types == ["dense"] + ["sparse"] * 27
    assert (c.theta, c.rope_scaling, c.scale, c.groups) == (5000000, None, 3.66, (1, 1))
    assert c.attention_scale == pytest.approx(128**-0.5)
    explicit = M.Config({**PUBLISHED, "mlp_layer_types": ["dense"] * 2 + ["sparse"] * 26})
    assert explicit.types[:3] == ["dense", "dense", "sparse"]


@pytest.mark.parametrize(
    "change",
    [
        {"use_gated_attention": False},
        {"attention_bias": True},
        {"n_group": 2},
        {"topk_group": 2},
        {"norm_topk_prob": False},
        {"hidden_act": "gelu"},
        {"tie_word_embeddings": True},
        {"num_experts_per_tok": 17},
        {"n_routed_experts": 100},
        {"routed_scaling_factor": 4.5},
        {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
        {"mlp_layer_types": ["dense", "moe"] + ["sparse"] * 26},
    ],
)
def test_config_refusals(change):
    with pytest.raises(NotImplementedError):
        M.Config({**PUBLISHED, **change})


def test_split_query_gate_matches_transformers_chunk():
    heads, d, h = 4, 32, 8
    w = torch.randn(heads * 2 * d, h)
    x = torch.randn(3, h)
    # transformers: q_gate_proj(x).view(..., heads, 2 * d).chunk(2, dim=-1)
    query, gate = (x @ w.T).view(3, heads, 2 * d).chunk(2, dim=-1)
    q_rows, gate_rows = M.split_query_gate(w, heads, d)
    assert torch.equal(x @ q_rows.T, query.reshape(3, -1))
    assert torch.equal(x @ gate_rows.T, gate.reshape(3, -1))


def test_export_layout_and_validation(tiny):
    root, c, _ = tiny
    ex = Export(root)
    try:
        assert ex.model_type == "minicpm5_moe" and ex.prefix == "model."
        assert ex.head_name == "lm_head.weight" and ex.head_format == "bfp8"
        assert ex.formats[(1, "mlp.experts.31.down_proj")] == "bfp4"
        assert len([k for k in ex.formats if k[0] == 1]) == 4 + 3 + 3 * c.experts
        M.validate(ex, c, [0, 1], head=True)
        assert moe.expert_format(ex, 1, "gate_proj", c) == "bfp4"
        assert {proj for layer, proj, _, _ in ex.matrices() if layer == 0} == set(
            M.projections(c, 0)
        )
    finally:
        ex.close()


def test_validation_refusals(tmp_path):
    c = M.Config(TINY)

    def export(name, edit):
        tensors, layers = tiny_tensors(c)
        edit(tensors, layers)
        return Export(write_export(tmp_path / name, tensors, layers, TINY, lm_head="bfp8"))

    def unformatted(tensors, layers):
        del layers["1"]["mlp.experts.3.up_proj"]

    def mixed(tensors, layers):
        layers["1"]["mlp.experts.3.up_proj"]["format"] = "bfp8"

    def biased(tensors, layers):
        tensors["model.layers.0.self_attn.q_proj.bias"] = torch.zeros(256)

    def reshaped(tensors, layers):
        tensors["model.layers.1.mlp.gate.weight"] = torch.zeros(31, 64, dtype=torch.bfloat16)

    def float_router(tensors, layers):
        tensors["model.layers.1.mlp.gate.weight"] = torch.zeros(32, 64)

    for name, edit, error in (
        ("unformatted", unformatted, ExportError),
        ("mixed", mixed, NotImplementedError),
        ("biased", biased, NotImplementedError),
        ("reshaped", reshaped, ExportError),
        ("float_router", float_router, ExportError),
    ):
        ex = export(name, edit)
        try:
            with pytest.raises(error):
                M.validate(ex, c, [0, 1], head=True)
        finally:
            ex.close()
    with pytest.raises(ExportError, match="requires quant4.json"):
        root = tmp_path / "bare"
        tensors, layers = tiny_tensors(c)
        write_export(root, tensors, layers, TINY)
        (root / "quant4.json").unlink()
        Export(root)


def test_load_splits_stay_on_their_grids(tiny):
    """The query, gate and [q | k | v] matrices the loader packs are whole blocks of the stored
    q_proj: on its grid, so packing them moves nothing; the stacked experts are the stored ones."""
    root, c, tensors = tiny
    p = "model.layers.1."
    q, gate = M.split_query_gate(tensors[p + "self_attn.q_proj.weight"], c.heads, c.head_dim)
    qkv = torch.cat(
        [q, tensors[p + "self_attn.k_proj.weight"], tensors[p + "self_attn.v_proj.weight"]]
    )
    for w in (q, gate, qkv):
        assert on_grid(w.float(), "bfp8")
    ex = Export(root)
    try:
        for proj in moe.GLU:
            stacked = moe.stacked(ex, 1, proj, c)
            assert stacked.shape[:2] == (1, c.experts)
            for e in (0, 17, c.experts - 1):
                stored = tensors[f"{p}mlp.experts.{e}.{proj}.weight"]
                assert torch.equal(stacked[0, e], stored.T)
                assert on_grid(stacked[0, e].T.float(), "bfp4")
    finally:
        ex.close()


@pytest.mark.device
def test_packing_is_exact_with_ttnn(tiny, device):  # ttnn 0.83 packs BFP through a cluster
    ttnn = pytest.importorskip("ttnn")
    from tensix_runner import weights

    root, c, tensors = tiny
    ex = Export(root)
    try:
        for proj in moe.GLU:
            stacked = moe.stacked(ex, 1, proj, c)
            packed = moe.pack_stacked(stacked, "bfp4")
            assert torch.equal(ttnn.to_torch(packed).float(), stacked.float())
    finally:
        ex.close()
    p = "model.layers.1."
    q, gate = M.split_query_gate(tensors[p + "self_attn.q_proj.weight"], c.heads, c.head_dim)
    for w in (q, gate):
        assert weights.check(w, "bfp8")


@pytest.mark.parametrize("variant", ["bfp8", "bfp4"])
def test_published_model_fits_a_32_gb_card(variant):
    c = M.Config(PUBLISHED)
    card = 32 * 2**30
    need, _, fits = M.card_budget(c, M.recipe(variant), 4096, card)
    assert fits
    resident, _, _ = M.dram_plan(c, M.recipe(variant), range(c.layers), True, 4096, 8)
    expected = {"bfp8": (14.5, 16.5), "bfp4": (8.0, 9.5)}[variant]
    assert expected[0] * 2**30 < resident * 8 < expected[1] * 2**30
    assert need > resident * 8


def test_dram_plan_grows_with_layers_and_context():
    c = M.Config(PUBLISHED)
    fmt = M.recipe("bfp8")
    one = M.dram_plan(c, fmt, [1], False, 1024, 8)[0]
    two = M.dram_plan(c, fmt, [1, 2], False, 1024, 8)[0]
    longer = M.dram_plan(c, fmt, [1], False, 8192, 8)[0]
    assert two > one and longer > one
    assert M.dram_plan(c, M.recipe("bfp4"), [1], False, 1024, 8)[0] < one
    with pytest.raises(ValueError):
        M.recipe("bf16")


def test_sampling_options(tiny):
    root, _, _ = tiny
    vocab = json.loads((root / "config.json").read_text())["vocab_size"]
    ex = SimpleNamespace(model_type="minicpm5_moe", root=root, text_config={"vocab_size": vocab})
    assert generate.sampling_options(ex) is None
    s = generate.sampling_options(ex, do_sample=True)
    assert (s.temperature, s.top_k, s.top_p) == (1.0, 50, 0.95)
    assert 1 <= s.seed <= generate.MAX_SEED
    s = generate.sampling_options(ex, 0.7, 0, 7)
    assert (s.temperature, s.top_k, s.top_p, s.seed) == (0.7, 0, 0.95, 7)
    assert generate.sampling_options(ex, 0) is None
    for bad in (
        {"temperature": -1},
        {"temperature": 0.7, "top_p": 1.5},
        {"temperature": 0.7, "top_k": -1},
        {"temperature": 0.7, "seed": 2**32},
        {"temperature": 0.7, "seed": 0},
        {"top_k": 5},
    ):
        with pytest.raises(ValueError):
            generate.sampling_options(ex, **bad)
    qwen3 = SimpleNamespace(model_type="qwen3", root=root, text_config={"vocab_size": vocab})
    with pytest.raises(NotImplementedError, match="sampling"):
        generate.sampling_options(qwen3, do_sample=True)


def test_generate_draws_through_the_model_sampler():
    calls = []

    class Model:
        max_seq = 64

        def sampler(self, settings):
            calls.append(settings)
            return "draw"

        def prefill(self, tokens, *, sample=None):
            assert sample == "draw"
            return 10

        def decode(self, token, pos, *, sample=None):
            assert sample == "draw"
            return token + 1

    settings = generate.Sampling(1.0, 50, 3)
    out, _, _ = generate.generate(Model(), [1, 2, 3], 4, stop={12}, sampling=settings)
    assert out == [10, 11, 12] and calls == [settings]


def test_worker_sampling_fields():
    fields = serve_worker._OPTIONAL_FIELDS["generate"]
    assert fields["top_p"](0.9) and not fields["top_p"]("high")
    assert fields["do_sample"](True) and not fields["do_sample"](1)
    assert fields["top_k"](0) and not fields["top_k"](-1)
    assert "sampling" not in fields


def test_transformers_router_on_the_export(tmp_path):
    """pcc's route reference loads the export in transformers, truncated to the checked layers,
    and its router chooses by sigmoid + bias and weights by the normalized uncorrected sigmoids."""
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "MiniCPM5MoeForCausalLM"):
        pytest.skip("transformers without MiniCPM5 MoE")
    from tensix_runner import pcc

    config = {**TINY, "num_hidden_layers": 3}
    c = M.Config(config)
    tensors, layers = tiny_tensors(c)
    root = write_export(
        tmp_path / "ref", tensors, layers, config, lm_head="bfp8", lm_head_tensor="lm_head.weight"
    )
    index = root / "model.safetensors.index.json"  # transformers reads the index's metadata
    index.write_text(json.dumps({"metadata": {}, **json.loads(index.read_text())}))
    ex = Export(root)
    try:
        model = pcc._hf_model(ex, layers=[1])
        assert model.config.num_hidden_layers == 2 and model.config.mlp_layer_types == [
            "dense",
            "sparse",
        ]
        tokens = [3, 9, 27, 81, 100, 7, 5, 140]
        ref = pcc.route_reference(ex, tokens, [1])
        x, ids = ref[1]
        assert x.shape == (len(tokens), c.dim) and len(ids) == len(tokens)
        p = "model.layers.1.mlp.gate."
        logits = x @ tensors[p + "weight"].float().T
        scores = logits.sigmoid()
        keys = scores + tensors[p + "e_score_correction_bias"]
        want = keys.topk(c.k, dim=-1).indices.sort(dim=-1).values.tolist()
        assert ids == want
        gate = model.model.layers[1].mlp.gate
        _, w, chosen = gate(x)
        picked = scores.gather(1, chosen)
        assert torch.allclose(w, picked / (picked.sum(-1, keepdim=True) + 1e-20) * c.scale)
    finally:
        ex.close()


def test_sparse_mlp_accepts_mc_and_layer_rest_accepts_next_norm():
    import inspect

    from tensix_runner.models.minicpm5_moe import SparseMLP

    assert "mc" in inspect.signature(SparseMLP.__call__).parameters
    assert "next_norm" in inspect.signature(M.MiniCPM5Layer._rest).parameters
