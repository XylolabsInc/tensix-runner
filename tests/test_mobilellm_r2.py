# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""MobileLLM-R2 on the host: the config's refusals, a tiny synthetic export's layout checks and
formats, and the DRAM plan of the published model; on ttsim, the float32 decode attention, and the
tiny export's layers and tokens against the export's own modeling code.

The modeling code is not part of this repository: the tests that run it copy
configuration_mobilellm_r2.py and modeling_mobilellm_r2.py from the MobileLLM-R2 export named by
TENSIX_RUNNER_EXPORT and skip without one."""

import json
import shutil

import pytest
import torch
from conftest import write_export

from tensix_runner import pcc
from tensix_runner.bfp import bfp, on_grid
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, check_modes
from tensix_runner.models import mobilellm_r2 as M

CODE = ("configuration_mobilellm_r2.py", "modeling_mobilellm_r2.py")
PUBLISHED = {
    "architectures": ["MobileLLMR2ForCausalLM"],
    "auto_map": {
        "AutoConfig": "configuration_mobilellm_r2.MobileLLMR2Config",
        "AutoModelForCausalLM": "modeling_mobilellm_r2.MobileLLMR2ForCausalLM",
    },
    "bos_token_id": 200000,
    "dim": 2048,
    "eos_token_id": [200001, 200008],
    "every_n_layers_nope": None,
    "ffn_dim_multiplier": 4.0,
    "head_dim": 64,
    "hidden_dim": None,
    "hidden_size": 2048,
    "max_position_embeddings": 32768,
    "model_type": "mobilellm_r2",
    "multiple_of": 2048,
    "n_heads": 32,
    "n_kv_heads": 8,
    "n_layers": 32,
    "nope_no_qk_norm": True,
    "norm_eps": 1e-05,
    "norm_zero_centered_gamma": True,
    "normalize_tok_embeddings": True,
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
    "num_key_value_heads": 8,
    "output_multiplier": 1.0,
    "output_norm_gain_center": 0.0,
    "output_soft_cap_temp": 20.0,
    "pad_token_id": 200018,
    "post_norm_affine": False,
    "post_norm_eps": 1e-05,
    "residual_gate_eps": 0.001,
    "residual_gate_temperature": 0.3,
    "rope_theta": 10000000.0,
    "scale_query_base": 43.7840518911,
    "tie_word_embeddings": True,
    "use_attn_o_gate": True,
    "use_attn_o_norm": True,
    "use_ffn_learnable_scales": True,
    "use_qk_norm": True,
    "use_residual_gate": True,
    "use_rope": True,
    "vocab_size": 202048,
}
# the attention is wider than the model, and the head's multiplier and the final norm's center are
# not the published ones, so that each of them shows
TINY = {
    **PUBLISHED,
    "dim": 128,
    "hidden_size": 128,
    "head_dim": 32,
    "n_heads": 8,
    "num_attention_heads": 8,
    "n_kv_heads": 2,
    "num_key_value_heads": 2,
    "n_layers": 2,
    "num_hidden_layers": 2,
    "multiple_of": 64,
    "ffn_dim_multiplier": 2.25,
    "vocab_size": 320,
    "max_position_embeddings": 512,
    "output_multiplier": 0.5,
    "output_norm_gain_center": 0.25,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
}


def grid(fmt, out_dim, in_dim, g, scale=0.1):
    """A random [out, in] bf16 matrix on fmt's grid (blocks of 16 outputs of one input)."""
    w = torch.randn(out_dim, in_dim, generator=g) * scale
    return bfp(w.T.contiguous(), {"bfp4": 3, "bfp8": 7}[fmt]).T.contiguous().to(torch.bfloat16)


def write_tiny(root, fmt="bfp4", edit=None, manifest=True):
    """A tiny checkpoint named as the published one, with its flat `formats` table."""
    c = M.Config(TINY)
    g = torch.Generator().manual_seed(0)
    tensors, formats = {}, {}
    for i in range(c.layers):
        for name, shape in M.layer_shapes(c).items():
            if len(shape) == 2:
                tensors[f"layers.{i}.{name}"] = grid(fmt, *shape, g)
                formats[f"layers.{i}.{name}"] = fmt
            else:
                spread = 0.4 if name.endswith("gate") else 0.2
                t = spread * torch.randn(shape, generator=g)
                tensors[f"layers.{i}.{name}"] = t.to(torch.bfloat16)
    tensors["output_norm.weight"] = (1 + 0.2 * torch.randn(c.dim, generator=g)).to(torch.bfloat16)
    tensors["tok_embeddings.weight"] = torch.randn(c.vocab, c.dim, generator=g).to(torch.bfloat16)
    if edit is not None:
        edit(tensors, formats)
    root = write_export(root, tensors, {}, TINY)
    if manifest:
        (root / "quant4.json").write_text(json.dumps({"variant": fmt, "formats": formats}))
    else:
        (root / "quant4.json").unlink()
    return root


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    ex = Export(write_tiny(tmp_path_factory.mktemp("mobilellm") / "tiny"))
    yield ex, M.Config(TINY)
    ex.close()


@pytest.fixture
def code(tiny, export_dir):
    """The tiny export with the published modeling code beside its config.json, or a skip."""
    pytest.importorskip("transformers")
    if not all((export_dir / f).is_file() for f in CODE):
        pytest.skip(f"{export_dir} holds no MobileLLM-R2 modeling code")
    for f in CODE:
        shutil.copy(export_dir / f, tiny[0].root / f)
    return tiny


def module(ex):
    """The upstream modeling module of an export."""
    import sys

    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    name = PUBLISHED["auto_map"]["AutoModelForCausalLM"]
    cls = get_class_from_dynamic_module(name, str(ex.root), local_files_only=True)
    return sys.modules[cls.__module__]


def test_published_config():
    c = M.Config(PUBLISHED)
    assert (c.dim, c.layers, c.heads, c.kv_heads, c.head_dim) == (2048, 32, 32, 8, 64)
    assert (c.hidden, c.qkv, c.vocab, c.cap) == (8192, 3072, 202048, 20.0)
    # both normalized heads have squared length head_dim, so a score is at most scale * head_dim
    assert c.attention_scale * c.head_dim == pytest.approx(43.7840518911)
    assert M.Config(TINY).hidden == 320  # 288 rounded up to a multiple of 64
    assert FAMILIES["mobilellm_r2"] == "mobilellm_r2"


@pytest.mark.parametrize(
    "change",
    [
        {"use_rope": False},
        {"every_n_layers_nope": 4},
        {"use_qk_norm": False},
        {"use_attn_o_gate": False},
        {"use_attn_o_norm": False},
        {"use_residual_gate": False},
        {"use_ffn_learnable_scales": False},
        {"post_norm_affine": True},
        {"norm_zero_centered_gamma": False},
        {"normalize_tok_embeddings": False},
        {"tie_word_embeddings": False},
        {"hidden_size": 1024},
        {"num_key_value_heads": 4},
        {"n_kv_heads": 5, "num_key_value_heads": 5},
        {"head_dim": 48},
        {"hidden_dim": 5000},
        {"output_soft_cap_temp": 0.0},
        {"output_multiplier": 0.0},
    ],
)
def test_config_refusals(change):
    with pytest.raises(NotImplementedError):
        M.Config({**PUBLISHED, **change})


def test_refused_modes(tiny):
    check_modes(tiny[0])
    for mode in ({"trace": True}, {"speculative": True}):
        with pytest.raises(NotImplementedError):
            check_modes(tiny[0], **mode)


@pytest.mark.parametrize("fmt", ["bfp4", "bfp8"])
@pytest.mark.parametrize("manifest", [True, False])
def test_export_layout(tmp_path, monkeypatch, fmt, manifest):
    """The flat formats table, and the formats derived from the weights without one."""
    monkeypatch.setenv("TENSIX_RUNNER_CACHE_DIR", str(tmp_path / "cache"))
    ex, c = Export(write_tiny(tmp_path / "x", fmt, manifest=manifest)), M.Config(TINY)
    try:
        assert (ex.prefix, ex.head_format) == ("", "bf16")
        assert ex.head_name == ex.embed_name == "tok_embeddings.weight"
        M.validate(ex, c, range(c.layers), head=True)
        assert len(ex.formats) == 10 and set(ex.formats.values()) == {fmt}
        for layer, proj, f, name in ex.matrices():
            for _, w in ex.projection_parts(layer, proj, name):
                assert on_grid(w, f), name
        # the split of qkv_proj into [q | k | v] and the gate keeps whole blocks
        w = ex.get("layers.1.attention.qkv_proj.weight")
        assert on_grid(w[: c.qkv], fmt) and on_grid(w[c.qkv :], fmt)
    finally:
        ex.close()


def test_other_families_ignore_tok_embeddings(tmp_path):
    """Only this family's decoder is named by tok_embeddings in a flat formats table."""
    g = torch.Generator().manual_seed(0)
    names = [f"{p}layers.0.self_attn.q_proj.weight" for p in ("model.", "aux.")]
    tensors = {names[0]: grid("bfp8", 64, 32, g)}
    tensors["model.embed_tokens.weight"] = torch.zeros(64, 32, dtype=torch.bfloat16)
    tensors["aux.tok_embeddings.weight"] = torch.zeros(64, 32, dtype=torch.bfloat16)
    config = {"model_type": "qwen3", "num_hidden_layers": 1, "tie_word_embeddings": True}
    root = write_export(tmp_path / "x", tensors, {}, config)
    formats = dict(zip(names, ("bfp8", "bfp4"), strict=True))
    (root / "quant4.json").write_text(json.dumps({"formats": formats}))
    ex = Export(root)
    try:
        assert ex.formats == {(0, "self_attn.q_proj"): "bfp8"}
    finally:
        ex.close()


def test_window_is_refused(tiny):
    from tensix_runner import cli

    args = ["pcc", str(tiny[0].root), "--layers", "0", "--window", "32"]
    with pytest.raises(
        (NotImplementedError, SystemExit), match="mobilellm_r2 does not support --window"
    ):
        cli.main(args)


def test_validation_refusals(tmp_path):
    def missing(tensors, formats):
        del tensors["layers.1.add_ffn.gate"]

    def biased(tensors, formats):
        tensors["layers.0.attention.o_proj.bias"] = torch.zeros(128, dtype=torch.bfloat16)

    def reshaped(tensors, formats):
        tensors["layers.1.post_ffn_norm.weight"] = torch.zeros(64, dtype=torch.bfloat16)

    def unformatted(tensors, formats):
        del formats["layers.1.feed_forward.w2.weight"]

    def untied(tensors, formats):
        tensors["lm_head.weight"] = tensors["tok_embeddings.weight"].clone()

    for edit in (missing, biased, reshaped, unformatted, untied):
        ex = Export(write_tiny(tmp_path / edit.__name__, edit=edit))
        try:
            with pytest.raises(ExportError):
                M.validate(ex, M.Config(TINY), range(2), head=True)
        finally:
            ex.close()


def test_published_model_fits_one_chip():
    c = M.Config(PUBLISHED)
    for fmt, stored in (("bfp4", 1.998e9), ("bfp8", 3.06e9)):

        def recipe(layer, proj, fmt=fmt):
            return "bf16" if layer is None else fmt

        need, card, fits = M.card_budget(c, recipe, 4224, 32 * 2**30)
        resident = M.dram_plan(c, recipe, range(c.layers), True, 4224, 8)[0] * 8
        # the stored file, the embedding once more as the head, and the cache
        want = stored + c.vocab * c.dim * 2 + 32 * 2 * 4224 * 512 * 2
        assert fits and need < card / 4 and abs(resident / want - 1) < 0.02


def test_formulas_match_the_modeling_code(code):
    """The residual weights and the rotation of interleaved pairs against upstream's modules."""
    up = module(code[0])
    g = torch.Generator().manual_seed(1)
    res = up.GatedResidual(64, 0.3, 1e-3)
    res.gate.data = 3 * torch.randn(64, generator=g)  # past the clamp at both ends
    x, y = torch.randn(2, 5, 64, generator=g)
    alpha, beta = M.residual_weights(res.gate.data, 0.3, 1e-3)
    torch.testing.assert_close(alpha * x + beta * y, res(x, y).detach(), rtol=1e-5, atol=1e-6)
    h = torch.randn(1, 5, 3, 32, generator=g)
    table = up.precompute_freqs_cis(32, 5, 1e7)
    angles = torch.outer(torch.arange(5).float(), M.inv_freq(32, 1e7)).repeat_interleave(2, 1)
    cos, sin = angles.cos()[None, :, None], angles.sin()[None, :, None]
    got = h * cos + (h @ M.pair_rotation(32)) * sin
    torch.testing.assert_close(got, up.apply_rotary_emb(h, table[None]), rtol=1e-5, atol=1e-6)


def _scores_case(rows=4, heads=8, d=64, s=96, live=70):
    """Normalized q and k whose best scores approach the published ceiling of 43.8, with several
    keys within a few tenths of the best one, where a bf16 score cannot tell them apart."""
    g = torch.Generator().manual_seed(7)

    def unit(t):
        return t / t.pow(2).mean(-1, keepdim=True).sqrt()

    q = unit(torch.randn(1, heads, rows, d, generator=g))
    k = unit(torch.randn(1, heads, s, d, generator=g))
    for j in range(12):
        near = q[:, :, j % rows] + 0.05 * (1 + j / 12) * torch.randn(1, heads, d, generator=g)
        k[:, :, 5 * j] = unit(near)
    v = torch.randn(1, heads, s, d, generator=g)
    q, k, v = (t.to(torch.bfloat16) for t in (q, k, v))
    scale = 43.7840518911 / d
    scores = q.double() @ k.double().mT * scale
    assert scores[..., :live].max() > 42
    scores[..., live:] = float("-inf")
    return q, k, v, scale, live, scores.softmax(-1) @ v.double()


@pytest.mark.device
def test_decode_attention_keeps_float32_scores(device):
    """attend() near the largest scores against float64, and more exact than ttnn's decode op, which
    stores the scores in bf16; keys past the position have no weight."""
    import ttnn

    from tensix_runner import ops
    from tensix_runner.kv import PagedKV

    q, k, v, scale, live, want = _scores_case()

    def put(t):
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    mask = torch.zeros(1, 1, 1, k.shape[-2])
    mask[..., live:] = float("-inf")
    got = M.attend(put(q), put(k), put(v), scale, M.upload(device, mask))
    got = ttnn.to_torch(got).double()
    kv = PagedKV(device, 8, 64, 96)
    kv.fill(put(k), put(v))
    pos = ttnn.from_torch(torch.tensor([live - 1], dtype=torch.int32), device=device)
    stock = kv.attend(put(q.reshape(1, 1, 32, 64)), pos, scale, ops.compute_config("hifi4"))
    stock = ttnn.to_torch(stock).double().reshape(want.shape)
    error, stock_error = (float((t - want).norm() / want.norm()) for t in (got, stock))
    print(f"relative error {error:.5f}, ttnn's decode op {stock_error:.5f}")
    if ops.bf16_matmul(device):  # ttsim's Wormhole accumulates matmuls in bf16
        assert error < 0.1
    else:
        assert error < 0.01 and error < stock_error / 3


@pytest.mark.device
@pytest.mark.parametrize("n", [2, 33, 64])
def test_layers_match_the_modeling_code(code, device, monkeypatch, n):
    """Each layer and what each branch adds at PCC 0.999 for a prompt of n tokens and four decode
    steps. Spans of 32 make the
    steps after 64 tokens read a longer part of the cache."""
    from tensix_runner import ops
    from tensix_runner.models import load

    monkeypatch.setattr(M, "SPAN", 32)
    ex, c = code
    model = load(ex, device, max_seq=96, head=False)
    tokens = [(11 * t + 5) % c.vocab for t in range(n + 4)]
    res = pcc.check_layers(model, tokens, n, [0, 1])
    # the layer, its attention branch and its MLP branch, for the prompt and each step
    assert len(res) == 2 * 3 * 5
    # ttsim's Wormhole accumulates matmuls in bf16, which shows in the branches (0.9985 measured)
    branch_bar = 0.995 if ops.bf16_matmul(device) else 0.999
    for (i, step), (r, _) in res.items():
        branch = str(step).startswith(("attention", "mlp"))
        assert r >= (branch_bar if branch else 0.999), (i, step, r)


@pytest.mark.device
def test_logits_and_tokens_match_the_modeling_code(code, device):
    import ttnn

    from tensix_runner.generate import Sampling
    from tensix_runner.models import load

    ex, c = code
    model = load(ex, device, max_seq=64)
    tokens = [1, 5, 9, 33, 70, 101, 7, 8]
    want, logits = pcc.greedy_reference(ex, tokens, 5)
    got = [model.prefill(tokens)]
    got += [model.decode(want[t], len(tokens) + t) for t in range(4)]
    _, _, wrong = pcc.compare_greedy(got, want, logits)
    assert not wrong, (got, want)
    # the soft-capped logits the sampler sees
    x = model.prefill_layers(model.embed(model.ids(tokens)))
    row = ttnn.slice(x, [0, 0, 7, 0], [1, 1, 8, c.dim])
    capped = ttnn.to_torch(model.logits(model._norm_final(row))).reshape(-1)[: c.vocab]
    m = pcc._hf_model(ex)
    with torch.no_grad():
        ref = m(torch.tensor([tokens])).logits[0, -1]
    # upstream's code in bf16 is up to 0.66 from its own float32 logits on this random model
    assert pcc.pcc(capped, ref) >= 0.999 and float((capped - ref).abs().max()) < 0.7
    pick = model.sampler(Sampling(temperature=1.0, top_k=1, seed=3))
    again = [model.prefill(tokens, sample=pick), model.decode(want[0], len(tokens), sample=pick)]
    assert again == got[:2]
    with pytest.raises(NotImplementedError):
        model.verify([1, 2], 9)
    with pytest.raises(ValueError):
        model.decode(1, 64)


@pytest.mark.device
def test_device_refusals(tiny, device, monkeypatch):
    from tensix_runner import kernels

    with pytest.raises(NotImplementedError, match="trace"):
        M.MobileLLMR2(tiny[0], device, max_seq=64, trace=True)
    with pytest.raises(ValueError):
        M.MobileLLMR2(tiny[0], device, max_seq=1024)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    with pytest.raises(NotImplementedError, match="kernels"):
        M.MobileLLMR2(tiny[0], device, max_seq=64)


def test_config_file_is_the_published_one(export_dir):
    config = json.loads((export_dir / "config.json").read_text())
    if config.get("model_type") != "mobilellm_r2":
        pytest.skip("TENSIX_RUNNER_EXPORT is not a MobileLLM-R2 export")
    same = PUBLISHED.keys() - {"auto_map", "eos_token_id", "max_position_embeddings"}
    assert {k: config[k] for k in same} == {k: PUBLISHED[k] for k in same}
