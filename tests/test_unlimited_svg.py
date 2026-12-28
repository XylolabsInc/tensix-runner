# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Unlimited-SVG text exports and checks against their upstream decoder code."""

import json
import math
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from conftest import write_export

from tensix_runner import cli, generate, pcc
from tensix_runner.bfp import bfp
from tensix_runner.export import Export
from tensix_runner.models import load
from tensix_runner.models import unlimited_svg as svg

TINY = {
    "hidden_size": 320,
    "num_attention_heads": 10,
    "num_key_value_heads": 10,
    "num_hidden_layers": 2,
    "vocab_size": 128,
    "intermediate_size": 96,
    "moe_intermediate_size": 64,
    "n_routed_experts": 64,
    "num_experts_per_tok": 6,
    "n_shared_experts": 2,
    "first_k_dense_replace": 1,
    "topk_method": "greedy",
    "use_mla": False,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "max_position_embeddings": 128,
    "bos_token_id": 0,
    "eos_token_id": 1,
}
CONFIG = {**TINY, "model_type": "unlimited_svg", "language_config": dict(TINY)}
TOKENS = list(range(3, 39))


@pytest.fixture(scope="module")
def upstream():
    path = Path(os.environ.get("UNLIMITED_SVG_DIR", "Unlimited-SVG"))
    local = os.environ.get("TENSIX_RUNNER_EXPORT")
    if local and (Path(local) / "modeling_deepseekv2.py").is_file():
        cfg = json.loads((Path(local) / "config.json").read_text())
        if cfg.get("model_type") == "unlimited_svg":
            path = Path(local)
    if not (path / "modeling_deepseekv2.py").is_file():
        pytest.skip(
            "set UNLIMITED_SVG_DIR or TENSIX_RUNNER_EXPORT to a folder with the model's code"
        )
    return path


@pytest.fixture
def tiny_path(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers

    monkeypatch.setenv("TENSIX_RUNNER_CACHE_DIR", "")
    rng = torch.Generator().manual_seed(253)

    def rand(*shape):
        return torch.randn(shape, generator=rng)

    dim = TINY["hidden_size"]
    tensors = {
        "model.embed_tokens.weight": (0.15 * rand(TINY["vocab_size"], dim)).bfloat16(),
        "model.norm.weight": (1 + 0.15 * rand(dim)).bfloat16(),
        "lm_head.weight": (rand(TINY["vocab_size"], dim) / math.sqrt(dim)).bfloat16(),
    }

    def matrix(name, out, width, gain=1.0, bits=7):
        w = rand(out, width) * (gain / math.sqrt(width))
        tensors[name + ".weight"] = bfp(w.T, bits).T.contiguous().bfloat16()

    def glu(stem, width, gain, bits=7):
        matrix(stem + ".gate_proj", width, dim, bits=bits)
        matrix(stem + ".up_proj", width, dim, bits=bits)
        matrix(stem + ".down_proj", dim, width, gain=gain, bits=bits)

    for i in range(2):
        p = f"model.layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            tensors[p + norm + ".weight"] = (1 + 0.15 * rand(dim)).bfloat16()
        for proj in "qkvo":
            matrix(p + f"self_attn.{proj}_proj", dim, dim)
    glu("model.layers.0.mlp", 96, gain=0.85, bits=3)
    p = "model.layers.1.mlp."
    tensors[p + "gate.weight"] = (0.6 * rand(64, dim) / math.sqrt(dim)).bfloat16()
    glu(p + "shared_experts", 128, gain=0.9)
    # Individual routed outputs need enough weight to matter after the full 64-way softmax.
    for i in range(64):
        glu(p + f"experts.{i}", 64, gain=6.0)

    matrix("model.vision_model.encoder.layers.0.self_attn.q_proj", 32, 32)
    matrix("model.sam_model.layers.0.attn.qkv", 96, 32)
    matrix("model.projector.layers", 32, 32)
    tensors["model.image_newline"] = rand(dim).bfloat16()
    tensors["model.view_seperator"] = rand(dim).bfloat16()
    root = write_export(tmp_path / "tiny", tensors, {}, CONFIG)
    (root / "quant4.json").unlink()

    tok = Tokenizer(models.WordLevel({"<bos>": 0, "<eos>": 1, "<unk>": 2, "hello": 3}, "<unk>"))
    tok.add_special_tokens(["<bos>", "<eos>"])
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<bos>", "eos_token": "<eos>"})
    )
    return root


@pytest.fixture
def tiny(tiny_path):
    ex = Export(tiny_path)
    yield ex
    ex.close()


@pytest.fixture
def with_reference(tiny, upstream):
    pytest.importorskip("transformers")
    shutil.copyfile(upstream / "modeling_deepseekv2.py", tiny.root / "modeling_deepseekv2.py")
    return tiny


def test_projection_discovery_reads_only_the_text_tensors(tiny_path, monkeypatch):
    index = tiny_path / "model.safetensors.index.json"
    manifest = json.loads(index.read_text())
    for name in manifest["weight_map"]:
        if name.startswith(("model.vision_model.", "model.sam_model.", "model.projector.")):
            manifest["weight_map"][name] = "vision.safetensors"
    index.write_text(json.dumps(manifest))

    def text_only(read):
        def checked(self, name):
            assert name.startswith("model.layers.") or name in (
                "model.embed_tokens.weight",
                "model.norm.weight",
                "lm_head.weight",
            )
            return read(self, name)

        return checked

    monkeypatch.setattr(Export, "part", text_only(Export.part))
    monkeypatch.setattr(Export, "get", text_only(Export.get))
    ex = Export(tiny_path)
    try:
        assert (ex.model_type, ex.prefix, ex.head_name, ex.head_format) == (
            "unlimited_svg",
            "model.",
            "lm_head.weight",
            "bf16",
        )
        assert len(ex.formats) == 7 + 4 + 1 + 3 + 3 * 64
        assert ex.formats[0, "mlp.gate_proj"] == "bfp4"
        assert ex.formats[1, "mlp.gate"] == "bf16"
        for e in range(64):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                key = f"mlp.experts.{e}.{proj}"
                assert ex.formats[1, key] == "bfp8"
                assert ex.name(1, key) == f"model.layers.1.{key}.weight"
        svg.validate(ex, svg.Config(ex.text_config), [0, 1])
    finally:
        ex.close()
    assert cli.main(["check", str(tiny_path), "--host"]) == 0


def test_plain_text_prompt_prepends_bos(tiny):
    tok = generate.tokenizer(tiny)
    prompt = "  hello  "
    assert generate.chat_prompt(tiny, [{"role": "user", "content": prompt}]) == "<bos>hello"
    for raw in (True, False):
        ids, _, _ = cli._text_prompt(
            tiny, tok, SimpleNamespace(prompt=prompt, raw=raw, think=False)
        )
        assert ids == [0, 3]
    assert generate.stop_ids(tiny, tok) == {1}


@pytest.mark.parametrize(
    "key,value",
    [
        ("use_mla", True),
        ("attention_bias", True),
        ("rope_scaling", {"type": "linear", "factor": 2}),
        ("sliding_window", 32),
        ("partial_rotary_factor", 0.5),
        ("hidden_act", "gelu"),
        ("scoring_func", "sigmoid"),
        ("topk_method", "group_limited_greedy"),
        ("norm_topk_prob", True),
        ("routed_scaling_factor", 2.0),
        ("embedding_multiplier", 2.0),
        ("residual_multiplier", 0.5),
        ("logits_scaling", 2.0),
        ("output_multiplier", 2.0),
        ("output_multiplier", True),
        ("attention_multiplier", 0.1),
        ("attn_logit_softcapping", 30.0),
        ("final_logit_softcapping", 30.0),
        ("output_soft_cap_temp", 30.0),
        ("ep_size", 2),
        ("tie_word_embeddings", True),
        ("language_config", {**TINY, "num_attention_heads": 5}),
    ],
)
def test_refuses_other_math_before_opening_weights(tmp_path, key, value):
    (tmp_path / "config.json").write_text(json.dumps({**CONFIG, key: value}))
    match = "num_attention_heads" if key == "language_config" else key
    with pytest.raises(NotImplementedError, match=match):
        Export(tmp_path)


@pytest.mark.parametrize(
    "command,flag,value",
    [
        ("run", "--image", "test.png"),
        ("bench", "--chips", "2"),
        ("pcc", "--window", "32"),
        ("check", "--kernels", "test"),
    ],
)
def test_cli_refuses_unsupported_modes(tmp_path, command, flag, value):
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    args = [command, str(tmp_path)] + (["hello"] if command == "run" else [])
    with pytest.raises(NotImplementedError, match=flag):
        cli.main(args + [flag, value])


@pytest.mark.parametrize("free,contiguous", [(1, 1), (1 << 30, 1)])
def test_dram_refusal_precedes_upload(tiny, monkeypatch, free, contiguous):
    def unexpected_load(*args, **kwargs):
        pytest.fail("called _load before refusing the DRAM budget")

    view = SimpleNamespace(
        total_bytes_free_per_bank=free, largest_contiguous_bytes_free_per_bank=contiguous
    )
    fake = SimpleNamespace(BufferType=SimpleNamespace(DRAM=0), get_memory_view=lambda *_: view)
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    monkeypatch.setattr(svg, "info", lambda _: SimpleNamespace(dram_banks=8))
    monkeypatch.setattr(svg.UnlimitedSVG, "_load", unexpected_load)
    with pytest.raises(MemoryError, match="max_seq=64 needs"):
        load(tiny, object(), max_seq=64)


def test_published_dram_bound(upstream):
    c = svg.Config(json.loads((upstream / "config.json").read_text()))
    assert (c.layers, c.dim, c.heads, c.kv_heads, c.head_dim) == (12, 1280, 10, 10, 128)
    assert (c.dense, c.experts, c.k, c.expert, c.shared) == (6848, 64, 6, 896, 1792)
    assert [i for i in range(c.layers) if not c.is_sparse(i)] == [0]
    banks = 8
    resident, scratch, largest = svg.dram_plan(
        c, lambda *_: "bf16", range(c.layers), True, 4224, banks
    )
    kv = 2 * 2 * c.layers * 4224 * c.kv_heads * c.head_dim
    assert (resident + scratch) * banks < 32_000_000_000
    assert resident * banks >= 5_869_468_160 + kv  # BF16 decoder bytes in TENSORS.txt
    assert 0 < largest <= resident


def test_upstream_router_returns_raw_softmax(with_reference):
    ex = with_reference
    gate = pcc._hf_model(ex, layers=[1]).model.layers[1].mlp.gate
    x = torch.randn(1, 32, 320, generator=torch.Generator().manual_seed(30)).bfloat16()
    with torch.inference_mode():
        ids, weights, _ = gate(x)
        logits = torch.nn.functional.linear(x[0].float(), gate.weight.float())
        scores = logits.softmax(dim=-1)
    torch.testing.assert_close(weights, scores.gather(1, ids), rtol=0, atol=0)
    assert torch.equal(ids.sort(dim=-1).values, scores.topk(6).indices.sort(dim=-1).values)
    assert weights.sum(dim=-1).max() < 0.5


@pytest.mark.parametrize(
    "fault",
    [
        "attention",
        "dense",
        "shared",
        "routed",
        "dense_swap",
        "shared_swap",
        "routed_swap",
        "renormalize",
        "routed_scale",
        "attention_scale",
    ],
)
def test_the_bar_notices_a_wrong_decoder(with_reference, monkeypatch, fault):
    model = pcc._hf_model(with_reference)
    dense, sparse = model.model.layers
    mlp = sparse.mlp
    ids = torch.tensor([TOKENS])
    with torch.inference_mode():
        right = model.model(ids, use_cache=False).last_hidden_state

    def omit(module, inputs, output):
        return torch.zeros_like(output)

    def swap(expert):
        gate, up = expert.gate_proj, expert.up_proj
        monkeypatch.setattr(expert, "gate_proj", up)
        monkeypatch.setattr(expert, "up_proj", gate)

    if fault == "attention":
        sparse.self_attn.register_forward_hook(
            lambda mod, args, out: (torch.zeros_like(out[0]), *out[1:])
        )
    elif fault == "dense":
        dense.mlp.register_forward_hook(omit)
    elif fault == "shared":
        mlp.shared_experts.register_forward_hook(omit)
    elif fault == "routed":
        monkeypatch.setattr(mlp, "moe_infer", lambda rows, *_: torch.zeros_like(rows))
    elif fault == "dense_swap":
        swap(dense.mlp)
    elif fault == "shared_swap":
        swap(mlp.shared_experts)
    elif fault == "routed_swap":
        for expert in mlp.experts:
            swap(expert)
    elif fault == "renormalize":
        monkeypatch.setattr(mlp.gate, "norm_topk_prob", True)
    elif fault == "routed_scale":
        monkeypatch.setattr(mlp.gate, "routed_scaling_factor", 3.0)
    else:
        monkeypatch.setattr(sparse.self_attn, "scaling", sparse.self_attn.scaling / 4)
    with torch.inference_mode():
        wrong = model.model(ids, use_cache=False).last_hidden_state
    assert pcc.pcc(wrong, right) < 0.99, fault


def test_reference_cache_matches_the_full_prefix(with_reference):
    ex = with_reference
    ref = pcc._hf_model(ex)
    assert torch.equal(ref.lm_head.weight, ex.get("lm_head.weight").float())
    assert ref.lm_head.weight.data_ptr() != ref.model.embed_tokens.weight.data_ptr()
    with pytest.raises(ValueError, match="image_token_id=128815"):
        ref(input_ids=torch.tensor([[7, 128815]]))
    prompt = TOKENS[:32]
    want, rows = pcc.greedy_reference(ex, prompt, 3)
    for step, row in enumerate(rows):
        with torch.inference_mode():
            full = ref(input_ids=torch.tensor([prompt + want[:step]]), use_cache=False)
        torch.testing.assert_close(row, full.logits[0, -1].double(), rtol=3e-4, atol=3e-5)


@pytest.mark.device
def test_loaded_banks_and_fused_attention_weights_are_exact(tiny, device):
    import ttnn

    model = load(tiny, device, max_seq=64, layers=[1], head=False)
    layer = model.layers[1]
    base = "model.layers.1."
    want = torch.cat([tiny.get(base + f"self_attn.{p}_proj.weight").T for p in "qkv"], dim=1)
    assert torch.equal(ttnn.to_torch(layer.wqkv).float(), want.float())
    assert torch.equal(
        ttnn.to_torch(layer.mlp.router).reshape(64, 320),
        tiny.get(base + "mlp.gate.weight").float(),
    )
    experts = layer.mlp.experts
    for name in ("gate", "up", "down"):
        want = torch.stack(
            [tiny.get(base + f"mlp.experts.{e}.{name}_proj.weight").T for e in range(64)]
        )[None]
        assert torch.equal(ttnn.to_torch(getattr(experts, name)).float(), want.float())


@pytest.mark.device
def test_device_layers_and_routes_match_upstream(with_reference, device):
    ex = with_reference
    model = load(ex, device, max_seq=64, layers=[0, 1], head=False)
    results = pcc.check_layers(model, TOKENS, 32, [0, 1])
    assert len(results) == 10 and all(score >= 0.99 for score, _ in results.values()), results
    routes = pcc.check_routes(model, TOKENS, 32, [1])
    assert routes[1, "routes"] == (len(TOKENS), len(TOKENS), None), routes


@pytest.mark.device
def test_device_router_weights_match_upstream(with_reference, device):
    import ttnn

    ex = with_reference
    model = load(ex, device, max_seq=64, layers=[1], head=False)
    ref = pcc._hf_model(ex, layers=[1]).model.layers[1].mlp.gate
    rows = torch.randn(32, 320, generator=torch.Generator().manual_seed(310)).bfloat16()
    with torch.inference_mode():
        want_ids, want_weights, _ = ref(rows[None])
    ids, weights = model.layers[1].mlp.select(pcc.to_device(device, rows))
    got_ids = ttnn.to_torch(ttnn.typecast(ids, ttnn.uint32)).reshape(32, 6).long()
    got_weights = ttnn.to_torch(weights).reshape(32, 6).float()
    want_ids, want_order = want_ids.sort(dim=-1)
    got_ids, got_order = got_ids.sort(dim=-1)
    logits = rows.float() @ ref.weight.float().T
    top = logits.topk(7).values
    for row in range(
        32
    ):  # a flip is a near tie of the sixth and seventh expert, within the logits' own rounding
        if not torch.equal(want_ids[row], got_ids[row]):
            gap = float(top[row, 5] - top[row, 6])
            assert gap < 1e-4 * float(logits[row].abs().max()), (
                row,
                gap,
                want_ids[row],
                got_ids[row],
            )
    same = (want_ids == got_ids).all(-1)
    assert same.sum() >= 31
    got_ids, got_order, got_weights = got_ids[same], got_order[same], got_weights[same]
    want_order, want_weights = want_order[same], want_weights[same]
    torch.testing.assert_close(
        got_weights.gather(1, got_order), want_weights.gather(1, want_order), rtol=0.01, atol=1e-5
    )


@pytest.mark.device
def test_device_head_and_generation(with_reference, device):
    import ttnn

    ex = with_reference
    prompt = TOKENS[:32]
    model = load(ex, device, max_seq=64)
    ref = pcc._hf_model(ex)
    gate = ref.model.layers[1].mlp.gate
    seen = {}
    gate.register_forward_pre_hook(lambda _, args: seen.update(x=args[0].reshape(-1, 320).float()))
    select = model.layers[1].mlp.select

    def spy(x):
        ids, weights = select(x)
        seen["ids"] = ttnn.to_torch(ttnn.typecast(ids, ttnn.uint32)).reshape(-1, 6)[:32].long()
        return ids, weights

    model.layers[1].mlp.select = spy
    with torch.no_grad():
        full = ref(input_ids=torch.tensor([prompt]), use_cache=False).logits[0]
        routing = seen["x"] @ gate.weight.float().T
    x = model.prefill_layers(model.embed(model.ids(prompt)))
    h = model._norm_final(x)
    got = ttnn.to_torch(model.logits(h)).reshape(32, 128).float()
    hidden = ttnn.to_torch(h).reshape(32, model.cfg.dim).float()
    expected = hidden @ ex.get(ex.head_name).float().T
    torch.testing.assert_close(got, expected, rtol=0.02, atol=0.01)
    model.layers[1].mlp.select = select
    top = routing.topk(7)
    same = 0
    for row in range(32):
        score = pcc.pcc(got[row], full[row])
        if set(top.indices[row, :6].tolist()) == set(seen["ids"][row].tolist()):
            same += 1
            assert score >= 0.999, (row, score)
        else:  # the sixth and seventh expert nearly tie, and the BFP4 layers before it decide
            gap = top.values[row, 5] - top.values[row, 6]
            assert gap <= 0.01 * routing[row].abs().max() and score >= 0.98, (row, gap, score)
    assert same >= 26

    want, rows = pcc.greedy_reference(ex, prompt, 3)
    ids = [model.prefill(prompt)]
    for step, token in enumerate(want[:-1]):
        ids.append(model.decode(token, len(prompt) + step))
    for g, w, row in zip(ids, want, rows, strict=True):
        assert g == w or row[w] - row[g] <= 0.03 * row.abs().max(), (ids, want)
