# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Ling-3.0 on the host: the config's refusals, the rotary row order, a tiny synthetic export's
layout checks, the FP32 reference's caches and closed form, and the DRAM plan of the published
model; on ttsim, KDA's recurrence, the group-limited router, the tiny export's layers (KDA with a
dense MLP, KDA and MLA with the sparse MLP) and greedy tokens against the reference."""

import json

import pytest
import torch
from conftest import write_export

from tensix_runner import pcc
from tensix_runner.bfp import bfp, on_grid
from tensix_runner.export import EXPERT_DOWN, EXPERT_GU, Export, ExportError
from tensix_runner.models import FAMILIES, check_modes, ling3_pcc
from tensix_runner.models import ling3 as L
from tensix_runner.models.glm47_export import BLOCK_ROWS

PUBLISHED = {
    "architectures": ["BailingMoeV3ForCausalLM"],
    "model_type": "bailing_hybrid",
    "eos_token_id": 156895,
    "expert_swiglu_limit_list": None,
    "first_k_dense_replace": 1,
    "gated_attention_proj_granularity_type": "head_wise",
    "group_norm_size": 1,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 1536,
    "intermediate_size": 4608,
    "kda_lower_bound": -5,
    "kda_safe_gate": True,
    "kv_lora_rank": 512,
    "layer_group_size": 4,
    "linear_silu": True,
    "max_position_embeddings": 131072,
    "moe_intermediate_size": 512,
    "moe_router_enable_expert_bias": True,
    "moe_shared_expert_intermediate_size": 512,
    "n_group": 8,
    "no_kda_lora": True,
    "norm_topk_prob": True,
    "num_attention_heads": 16,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 24,
    "num_key_value_heads": 16,
    "num_kv_heads_for_linear_attn": 0,
    "num_nextn_predict_layers": 0,
    "num_shared_experts": 1,
    "pad_token_id": 156892,
    "q_lora_rank": 256,
    "qk_head_dim": 192,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "rms_norm_eps": 1e-06,
    "rope_interleave": True,
    "rope_scaling": None,
    "rope_theta": 6000000,
    "rotary_dim": 64,
    "routed_scaling_factor": 2.5,
    "scale_router_input": False,
    "score_function": "sigmoid",
    "short_conv_kernel_size": 4,
    "tie_word_embeddings": False,
    "topk_group": 4,
    "topk_method": "noaux_tc",
    "torch_dtype": "bfloat16",
    "use_bias": False,
    "use_kda_lora": False,
    "use_mla_nope": False,
    "use_qkv_bias": False,
    "v_head_dim": 128,
    "vocab_size": 157184,
}
# layer 0: KDA with the dense MLP; 1 and 3: MLA, 2: KDA, all three sparse
TINY = {
    **PUBLISHED,
    "hidden_size": 64,
    "intermediate_size": 96,
    "head_dim": 32,
    "v_head_dim": 32,
    "qk_nope_head_dim": 32,
    "qk_rope_head_dim": 32,
    "qk_head_dim": 64,
    "rotary_dim": 32,
    "q_lora_rank": 32,
    "kv_lora_rank": 64,
    "num_hidden_layers": 4,
    "layer_group_size": 2,
    "moe_intermediate_size": 32,
    "moe_shared_expert_intermediate_size": 64,
    "num_experts": 32,
    "num_experts_per_tok": 4,
    "vocab_size": 160,
    "max_position_embeddings": 256,
    "eos_token_id": 2,
    "pad_token_id": 0,
}


def grid(fmt, out_dim, in_dim, g, scale=0.1):
    """A random [out, in] bf16 matrix on fmt's grid (blocks of 16 outputs of one input)."""
    w = torch.randn(out_dim, in_dim, generator=g) * scale
    if fmt == "bf16":
        return w.to(torch.bfloat16)
    return bfp(w.T.contiguous(), {"bfp4": 3, "bfp8": 7}[fmt]).T.contiguous().to(torch.bfloat16)


def stored_rows(c, proj, w):
    """The inverse of L.device_rows: a matrix on its grid in device order, as the export has it."""
    where = L.device_rows(c, proj, torch.arange(len(w))[:, None].float())[:, 0].long()
    out = torch.empty_like(w)
    out[where] = w
    return out


def tiny_tensors(config, seed=0):
    """{name: tensor} and quant4.json's layers of a tiny checkpoint, named as the published one."""
    c = L.Config(config)
    g = torch.Generator().manual_seed(seed)
    tensors, layers = {}, {}
    record = {"format": "bfp4", "online": False}

    def vector(shape, mean, spread):
        return mean + spread * torch.randn(shape, generator=g)

    for i in range(c.layers):
        p = f"model.layers.{i}."
        decl = layers[str(i)] = {}
        for name, (shape, _) in L.layer_shapes(c, i).items():
            proj = name.removesuffix(".weight")
            if name == "attention.A_log":
                t = vector(shape, 0.5, 0.5)
            elif name in ("attention.dt_bias", "mlp.gate.expert_bias"):
                t = vector(shape, 0.0, 0.1 if "expert" in name else 1.0)
            elif "conv1d" in name:
                t = vector(shape, 0.3, 0.4).to(torch.bfloat16)
            elif len(shape) == 1:
                t = vector(shape, 1.0, 0.1).to(torch.bfloat16)
            elif name == "mlp.gate.weight":
                t = grid("bf16", *shape, g, scale=0.5)
            else:
                t = stored_rows(c, proj, grid("bfp4", *shape, g))
                if not name.startswith("mlp.experts."):
                    decl[proj] = dict(record)
                if proj in L.REORDERED:
                    decl[proj]["block_rows"] = BLOCK_ROWS
            tensors[p + name] = t
        if c.is_sparse(i):
            decl[EXPERT_GU] = dict(record)
            decl[EXPERT_DOWN] = dict(record)
    tensors["model.word_embeddings.weight"] = grid("bf16", c.vocab, c.dim, g, scale=1.0)
    tensors["model.norm.weight"] = vector((c.dim,), 1.0, 0.1).to(torch.bfloat16)
    tensors["lm_head.weight"] = grid("bfp4", c.vocab, c.dim, g)
    return tensors, layers


def write_tiny(root, edit=None):
    tensors, layers = tiny_tensors(TINY)
    if edit is not None:
        edit(tensors, layers)
    return write_export(root, tensors, layers, TINY, lm_head="bfp4"), tensors


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root, tensors = write_tiny(tmp_path_factory.mktemp("ling3") / "tiny")
    ex = Export(root)
    yield ex, L.Config(TINY), tensors
    ex.close()


def steady_routes(tensors, layers):
    """Expert biases 2 apart, more than a sigmoid's range: no two experts can nearly tie, so a
    rounding difference in a row cannot swap its experts."""
    g = torch.Generator().manual_seed(4)
    for name, t in tensors.items():
        if name.endswith("expert_bias"):
            t.copy_(2.0 * torch.randperm(len(t), generator=g))


@pytest.fixture(scope="module")
def steady(tmp_path_factory):
    root, _ = write_tiny(tmp_path_factory.mktemp("ling3") / "steady", steady_routes)
    ex = Export(root)
    yield ex, L.Config(TINY)
    ex.close()


def test_published_config():
    c = L.Config(PUBLISHED)
    assert (c.dim, c.heads, c.head_dim, c.mla.head_dim, c.cache_dim) == (1536, 16, 128, 192, 576)
    assert (c.experts, c.k, c.groups, c.scale, c.lower_bound) == (128, 8, (8, 4), 2.5, -5)
    assert [i for i in range(24) if c.is_mla(i)] == [3, 7, 11, 15, 19, 23]
    assert [c.is_sparse(i) for i in range(24)] == [False] + [True] * 23
    # layers past the last whole group attend, as upstream's decoder layer picks
    assert L.Config({**PUBLISHED, "num_hidden_layers": 26}).is_mla(24)
    assert FAMILIES["bailing_hybrid"] == "ling3"


@pytest.mark.parametrize(
    "change",
    [
        {"hidden_act": "gelu"},
        {"no_kda_lora": False},
        {"kda_safe_gate": False},
        {"kda_lower_bound": -6},
        {"kda_lower_bound": 0},
        {"short_conv_kernel_size": 3},
        {"gated_attention_proj_granularity_type": "element_wise"},
        {"rope_interleave": False},
        {"rope_scaling": {"type": "yarn", "factor": 4.0}},
        {"q_lora_rank": None},
        {"num_key_value_heads": 8},
        {"num_attention_heads": 8, "num_key_value_heads": 8},
        {"v_head_dim": 256},
        {"topk_group": 9},
        {"n_group": 7},
        {"num_experts_per_tok": 17},
        {"num_experts_per_tok": 1},  # upstream does not normalize a single expert's weight
        {"moe_intermediate_size": 500},
        {"norm_topk_prob": False},
        {"expert_swiglu_limit_list": [1.0]},
        {"num_nextn_predict_layers": 1},
        {"tie_word_embeddings": True},
    ],
)
def test_config_refusals(change):
    with pytest.raises(NotImplementedError):
        L.Config({**PUBLISHED, **change})


def test_refused_modes(tiny):
    ex, _, _ = tiny
    check_modes(ex)
    for mode in ({"trace": True}, {"speculative": True}):
        with pytest.raises(NotImplementedError):
            check_modes(ex, **mode)


def test_rotary_order_turns_pairs_into_halves():
    order = L.rotary_order(4, 8)
    assert order.tolist() == [0, 1, 2, 3, 4, 6, 8, 10, 5, 7, 9, 11]
    # rotating the stored pairs equals rotating the reordered halves
    g = torch.Generator().manual_seed(2)
    x, angle = torch.randn(5, 8, generator=g), torch.randn(5, 4, generator=g)
    a, b = x[:, L.rotary_order(0, 8)].chunk(2, -1)
    halves = torch.cat([a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin()], -1)
    torch.testing.assert_close(
        ling3_pcc.interleaved_rotary(x, angle.cos(), angle.sin()), halves, rtol=0, atol=0
    )


def test_export_layout_and_exact_blocks(tiny):
    ex, c, _ = tiny
    assert (ex.model_type, ex.prefix, ex.head_format) == ("bailing_hybrid", "model.", "bfp4")
    assert ex.embed_name == "model.word_embeddings.weight"
    assert (1, EXPERT_GU) not in ex.formats
    assert ex.formats[(1, "mlp.experts.31.down_proj")] == "bfp4"
    L.validate(ex, c, range(c.layers), head=True)
    seen = {i: set() for i in range(c.layers)}
    for layer, proj, fmt, name in ex.matrices():
        seen[layer].add(proj)
        for _, w in ex.projection_parts(layer, proj, name):
            assert on_grid(w, fmt), name
    assert all(seen[i] == set(L.projections(c, i)) for i in seen)
    for proj in L.REORDERED:  # the stored row order is not the order of the blocks
        assert not on_grid(ex.get(f"model.layers.1.{proj}.weight"), "bfp4")


def test_validation_refusals(tmp_path):
    c = L.Config(TINY)

    def no_bias(tensors, layers):
        del tensors["model.layers.1.mlp.gate.expert_bias"]

    def biased(tensors, layers):
        tensors["model.layers.0.attention.q_proj.bias"] = torch.zeros(512, dtype=torch.bfloat16)

    def mixed(tensors, layers):
        layers["0"]["attention.k_proj"]["format"] = "bfp8"

    def unformatted(tensors, layers):
        del layers["2"][EXPERT_DOWN]

    def unordered(tensors, layers):
        del layers["1"]["attention.q_b_proj"]["block_rows"]

    def quantized_router(tensors, layers):
        layers["1"]["mlp.gate"] = {"format": "bfp8", "online": False}

    def reshaped(tensors, layers):
        tensors["model.layers.2.attention.dt_bias"] = torch.zeros(16)

    for edit, error in (
        (no_bias, ExportError),
        (biased, NotImplementedError),
        (mixed, NotImplementedError),
        (unformatted, ExportError),
        (unordered, ExportError),
        (quantized_router, NotImplementedError),
        (reshaped, ExportError),
    ):
        root, _ = write_tiny(tmp_path / edit.__name__, edit)
        ex = Export(root)
        try:
            with pytest.raises(error):
                L.validate(ex, c, range(c.layers), head=True)
        finally:
            ex.close()


def kda_inputs(rows, h, d, seed=0, gate=4.0):
    g = torch.Generator().manual_seed(seed)
    q, k, v, f = (torch.randn(rows, h, d, generator=g) for _ in range(4))
    decay = -5 * torch.sigmoid(gate * f)
    beta = torch.rand(rows, h, generator=g)
    return q, k, v, decay, beta, 0.1 * torch.randn(h, d, d, generator=g)


def test_reference_recurrence_matches_its_closed_form():
    """The stepwise reference against the triangular system in kda.py's docstring, float64."""
    q, k, v, g, beta, state = (t.double() for t in kda_inputs(12, 2, 8))
    want, last = ling3_pcc.kda_recurrence(q, k, v, g, beta, state)
    unit = [t / (t.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt() for t in (q, k)]
    for h in range(2):
        qh, kh, total = unit[0][:, h] / 8**0.5, unit[1][:, h], g[:, h].cumsum(0)
        decay = (total[:, None] - total[None]).exp()  # [t, i, channel]
        couple = torch.einsum("tc,ic,tic->ti", kh, kh, decay).tril(-1) * beta[:, h, None]
        rest = beta[:, h, None] * (v[:, h] - (kh * total.exp()) @ state[h])
        delta = torch.linalg.solve_triangular(
            couple + torch.eye(12).double(), rest, upper=False, unitriangular=True
        )
        read = torch.einsum("tc,ic,tic->ti", qh, kh, decay).tril()
        torch.testing.assert_close((qh * total.exp()) @ state[h] + read @ delta, want[:, h])
        end = total[-1].exp()[:, None] * state[h] + (kh * decay[-1]).T @ delta
        torch.testing.assert_close(end, last[h])


def test_reference_cache_continues_the_prompt(tiny):
    ex, c, _ = tiny
    model = ling3_pcc.load_reference(ex)
    tokens = torch.tensor([[(7 * t + 3) % c.vocab for t in range(12)]])
    with torch.no_grad():
        full = model.model(tokens).last_hidden_state
        out = model.model(tokens[:, :9], use_cache=True)
        rows = [out.last_hidden_state]
        for t in range(9, 12):
            out = model.model(tokens[:, t : t + 1], out.past_key_values, use_cache=True)
            rows.append(out.last_hidden_state)
    torch.testing.assert_close(torch.cat(rows, 1), full, rtol=1e-4, atol=1e-5)


def test_reference_router_stays_in_the_best_groups(tiny):
    ex, c, _ = tiny
    gate = ling3_pcc.Gate(c, ex, "model.layers.1.mlp.gate.")
    x = torch.randn(64, c.dim, generator=torch.Generator().manual_seed(3))
    logits, weights, ids = gate(x)
    biased = logits.sigmoid() + ex.get("model.layers.1.mlp.gate.expert_bias")
    limited = 0
    for row, chosen in zip(biased, ids, strict=True):
        best = [sum(sorted(g.tolist())[-2:]) for g in row.view(8, 4)]
        keep = sorted(range(8), key=lambda g: -best[g])[:4]
        allowed = [e for e in range(32) if e // 4 in keep]
        want = sorted(allowed, key=lambda e: -row[e])[: c.k]
        assert sorted(chosen.tolist()) == sorted(want)
        limited += sorted(want) != sorted(row.topk(c.k).indices.tolist())
    assert limited  # the group limit changes some rows' experts
    torch.testing.assert_close(weights.sum(-1), torch.full((64,), 2.5))


def published_recipe(layer, proj):
    """The formats of Xylolabs/Ling-3.0-tiny-Tenstorrent-Tensix's bfp4 export."""
    return "bfp4"


def test_published_model_fits_one_chip():
    c = L.Config(PUBLISHED)
    resident, peak, _ = L.dram_plan(c, published_recipe, range(c.layers), True, 4096, 8)
    assert 4.794e9 < resident * 8 < 5.2e9  # the packed export is 4.794 GB
    need, card, fits = L.card_budget(c, published_recipe, 4096, 32 * 2**30)
    assert fits and need == (resident + peak) * 8 < card
    assert (
        L.dram_plan(c, published_recipe, [3], False, 8192, 8)[0]
        > (L.dram_plan(c, published_recipe, [3], False, 4096, 8)[0])
    )


def _put(device, t):
    import ttnn

    return ttnn.from_torch(t.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)


def _unit(t):
    return t / (t.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()


@pytest.mark.device
@pytest.mark.parametrize("case", ["random", "repeated", "forgetting", "remembering"])
def test_device_recurrence(device, case):
    """KDA's chunks (32, 21 and 3 rows) and single step against the stepwise reference: random
    decays, nearly equal keys with beta 0.99 and almost no decay, and the two ends of the decay."""
    import ttnn

    from tensix_runner import ops
    from tensix_runner.models import kda

    # ttsim's Wormhole accumulates matmuls in bf16 (ops.bf16_matmul)
    bar = 0.999 if ops.bf16_matmul(device) else 0.9999
    h, d = 16, 32
    q, k, v, g, beta, state = kda_inputs(32, h, d)
    if case == "repeated":
        k = k[:1] + 0.01 * k
        q, g, beta = k, g * 1e-3, torch.full_like(beta, 0.99)
    elif case == "forgetting":
        g = torch.full_like(g, -5.0)
    elif case == "remembering":
        g = torch.zeros_like(g)
    masks = kda.Masks(device)
    tiles = [
        _put(device, t.transpose(0, 1)[None])
        for t in (_unit(q) * d**-0.5, _unit(k), v, g, beta[..., None])
    ]
    for rows in (32, 21, 3):
        want, last = ling3_pcc.kda_recurrence(*(t[:rows] for t in (q, k, v, g, beta)), state)
        s, out = _put(device, state[None]), None
        for lo in range(0, rows, kda.CHUNK):
            o, s = kda.chunk(s, *tiles, lo, min(lo + kda.CHUNK, rows), masks)
            out = o if out is None else ttnn.add(out, o)
        got = ttnn.to_torch(out).float()[0].transpose(0, 1)
        assert not got[rows:].any()
        assert min(pcc.pcc(got[t], want[t]) for t in range(rows)) > bar
        assert pcc.pcc(ttnn.to_torch(s).float()[0], last) > bar
    want, last = ling3_pcc.kda_recurrence(*(t[:1] for t in (q, k, v, g, beta)), state)
    out, s = kda.step(_put(device, state[None]), *tiles, masks)
    got = ttnn.to_torch(out).float()[0].transpose(0, 1)
    assert pcc.pcc(got[0], want[0]) > bar and not got[1:].any()
    assert pcc.pcc(ttnn.to_torch(s).float()[0], last) > bar


@pytest.mark.device
@pytest.mark.parametrize("config", [TINY, PUBLISHED], ids=["tiny", "published"])
def test_device_route_matches_reference(device, config):
    import ttnn

    c = L.Config(config)
    g = torch.Generator().manual_seed(9)
    logits, bias = torch.randn(32, c.experts, generator=g), torch.randn(c.experts, generator=g) / 8
    logits[5, : c.experts // 8] = 1.0  # a group whose best experts share one score
    bias[: c.experts // 8] = 0.01
    gate = ling3_pcc.Gate(c, None, "")
    gate._held = {"weight": torch.eye(c.experts), "expert_bias": bias}
    _, want_w, want_ids = gate(logits)
    for rows in (32, 1):
        x = ttnn.reshape(
            _put(device, logits[None, None]), (1, 1, 32, c.experts), (1, 1, 32, c.experts)
        )
        x = ttnn.slice(x, [0, 0, 0, 0], [1, 1, rows, c.experts])
        ids, w = L.route(x, _put(device, bias.reshape(1, 1, 1, -1)), c)
        ids = ttnn.to_torch(ttnn.typecast(ids, ttnn.uint32)).reshape(-1, c.k)[:rows].long()
        w = ttnn.to_torch(w).reshape(-1, c.k)[:rows].float()
        for t in range(rows):
            if t == 5:  # which of the equal experts is taken is free in torch.topk
                torch.testing.assert_close(
                    w[t].sort().values, want_w[t].sort().values, rtol=1e-4, atol=1e-5
                )
                continue
            assert sorted(ids[t].tolist()) == sorted(want_ids[t].tolist()), t
            torch.testing.assert_close(
                w[t][ids[t].argsort()], want_w[t][want_ids[t].argsort()], rtol=1e-4, atol=1e-5
            )


@pytest.mark.device
def test_layers_match_reference(tiny, device):
    """Each layer at PCC 0.999 against the reference: a 64-row prefill and decode steps at 64 and
    65, and every token's routes."""
    from tensix_runner.models import load

    ex, c, _ = tiny
    model = load(ex, device, max_seq=96, head=False)
    tokens = [(7 * t + 3) % c.vocab for t in range(66)]
    res = pcc.check_layers(model, tokens, 64, [0, 1, 2, 3], log=print)
    assert len(res) == 12 and all(r >= 0.999 for r, _ in res.values()), res
    routes = pcc.check_routes(model, tokens, 64, [1, 2, 3], log=print)
    assert all(same == n for same, n, _ in routes.values()), routes


@pytest.mark.device
@pytest.mark.parametrize("n", [2, 21, 33])
def test_unaligned_prompt_leaves_the_right_states(steady, device, n):
    """A prompt that ends inside a tile: its padding rows must not reach KDA's state or
    convolution history, nor MLA's cache, which the next steps read."""
    import ttnn

    from tensix_runner.models import load

    ex, c = steady
    model = load(ex, device, max_seq=64, head=False)
    tokens = [(11 * t + 5) % c.vocab for t in range(n + 4)]
    ref = pcc.reference(ex, tokens, list(range(c.layers)))
    for i, (x, y, _) in ref.items():
        out = ttnn.to_torch(model.check_prefill(i, pcc.to_device(device, x[:n]), tokens[:n]))
        assert pcc.pcc(out.float().reshape(-1, c.dim)[:n], y[:n]) >= 0.999, i
        for p in range(n, n + 4):
            row = pcc.to_device(device, x[p : p + 1], logical=1)
            out = ttnn.to_torch(model.check_decode(i, row, tokens[p], p))
            assert pcc.pcc(out.float().reshape(-1, c.dim)[0], y[p]) >= 0.999, (i, p)


@pytest.mark.device
def test_greedy_and_sampled_tokens(steady, device):
    from tensix_runner.generate import Sampling
    from tensix_runner.models import load

    ex, _ = steady
    model = load(ex, device, max_seq=64)
    tokens = [1, 5, 9, 33, 70, 101, 7, 8]
    want, logits = pcc.greedy_reference(ex, tokens, 5)
    got = [model.prefill(tokens)]
    got += [model.decode(want[t], len(tokens) + t) for t in range(4)]
    _, _, wrong = pcc.compare_greedy(got, want, logits)
    assert not wrong, (got, want)
    with pytest.raises(ValueError, match="KDA's states"):
        model.decode(want[0], len(tokens))
    # a second prompt starts from empty states; one candidate leaves the sampler no choice
    pick = model.sampler(Sampling(temperature=1.0, top_k=1, seed=3))
    again = [model.prefill(tokens, sample=pick), model.decode(want[0], len(tokens), sample=pick)]
    assert again == got[:2]
    with pytest.raises(NotImplementedError):
        model.verify([1, 2], 9)


@pytest.mark.device
def test_device_refusals(tiny, device, monkeypatch):
    from tensix_runner import kernels

    ex, _, _ = tiny
    with pytest.raises(NotImplementedError, match="trace"):
        L.Ling3(ex, device, max_seq=64, trace=True)
    with pytest.raises(ValueError):
        L.Ling3(ex, device, max_seq=512)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    with pytest.raises(NotImplementedError, match="kernels"):
        L.Ling3(ex, device, max_seq=64)


def test_config_file_is_the_published_one(export_dir):
    config = json.loads((export_dir / "config.json").read_text())
    if config.get("model_type") != "bailing_hybrid":
        pytest.skip("TENSIX_RUNNER_EXPORT is not a Ling-3.0 export")
    assert {k: config[k] for k in PUBLISHED} == PUBLISHED
