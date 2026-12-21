# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Aion Instruct: config, per-kind RoPE tables against transformers, registration, and a layer
check of a two-layer synthetic export against the export's own modeling code.

The modeling code is not part of this repository: the tests that run it copy
configuration_aion_instruct.py and modeling_aion_instruct.py from the Aion export named by
TENSIX_RUNNER_EXPORT and skip without one."""

import copy
import math
import shutil
from types import SimpleNamespace

import pytest
import torch
from conftest import write_export

from tensix_runner import pcc, rope
from tensix_runner.bfp import bfp
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, check_modes, load
from tensix_runner.models.aion import FULL, SLIDING, AionConfig

CODE = ("configuration_aion_instruct.py", "modeling_aion_instruct.py")

# The released Aion-1.0-Instruct-2.3B config.json, less its 28-entry layer_types.
RELEASED = {
    "model_type": "aion_instruct",
    "architectures": ["AionInstructForCausalLM"],
    "attention_bias": False,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "max_position_embeddings": 32768,
    "num_attention_heads": 24,
    "num_hidden_layers": 4,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-6,
    "layer_types": [SLIDING, SLIDING, FULL, FULL],
    "rope_parameters": {
        FULL: {
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 16.0,
            "original_max_position_embeddings": 2048,
            "rope_theta": 32000,
            "rope_type": "yarn",
        },
        SLIDING: {"rope_theta": 32000, "rope_type": "default"},
    },
    "sliding_window": 2048,
    "tie_word_embeddings": True,
    "vocab_size": 200029,
}

TINY = {
    "model_type": "aion_instruct",
    "architectures": ["AionInstructForCausalLM"],
    "auto_map": {
        "AutoConfig": "configuration_aion_instruct.AionInstructConfig",
        "AutoModelForCausalLM": "modeling_aion_instruct.AionInstructForCausalLM",
    },
    "attention_bias": False,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 64,
    "intermediate_size": 128,
    "max_position_embeddings": 256,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6,
    "layer_types": [SLIDING, FULL],
    "rope_parameters": {
        FULL: {
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 4.0,
            "original_max_position_embeddings": 64,
            "rope_theta": 10000,
            "rope_type": "yarn",
        },
        SLIDING: {"rope_theta": 10000, "rope_type": "default"},
    },
    "sliding_window": 32,
    "tie_word_embeddings": True,
    "vocab_size": 77,  # like the released 200029, not a multiple of 32
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}


def _tiny_tensors(cfg, seed=2026):
    g = torch.Generator().manual_seed(seed)
    d, f, hd = cfg["hidden_size"], cfg["intermediate_size"], cfg["head_dim"]
    q, kv = cfg["num_attention_heads"] * hd, cfg["num_key_value_heads"] * hd
    shapes = {
        "self_attn.q_proj": (q, d),
        "self_attn.k_proj": (kv, d),
        "self_attn.v_proj": (kv, d),
        "self_attn.o_proj": (d, q),
        "mlp.gate_proj": (f, d),
        "mlp.up_proj": (f, d),
        "mlp.down_proj": (d, f),
    }

    def norm(n):
        return (1 + 0.2 * torch.randn(n, generator=g)).bfloat16()

    tensors, layers = {}, {}
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        layers[str(i)] = dict.fromkeys(shapes, "bfp8")
        for name, shape in shapes.items():
            raw = torch.randn(shape, generator=g) * 0.15
            tensors[p + name + ".weight"] = bfp(raw.T.contiguous(), 7).T.contiguous().bfloat16()
        for name in ("input_layernorm", "post_attention_layernorm"):
            tensors[p + name + ".weight"] = norm(d)
        for name in ("self_attn.q_norm", "self_attn.k_norm"):
            tensors[p + name + ".weight"] = norm(hd)
    tensors["model.embed_tokens.weight"] = torch.randn(cfg["vocab_size"], d, generator=g).bfloat16()
    tensors["model.norm.weight"] = norm(d)
    return tensors, layers


@pytest.fixture
def tiny_aion(tmp_path):
    tensors, layers = _tiny_tensors(TINY)
    return write_export(tmp_path / "aion", tensors, layers, TINY, index=False)


@pytest.fixture
def aion_code(export_dir):
    """The Aion export's modeling code, or a skip."""
    if not all((export_dir / name).is_file() for name in CODE):
        pytest.skip(f"{export_dir} holds no Aion modeling code")
    return export_dir


@pytest.fixture
def tiny_aion_ref(tiny_aion, aion_code):
    """The synthetic export with the Aion modeling code beside its config.json."""
    pytest.importorskip("transformers")
    for name in CODE:
        shutil.copy(aion_code / name, tiny_aion / name)
    return tiny_aion


def _with(**changes):
    tc = copy.deepcopy(RELEASED)
    tc.update(changes)
    return tc


def _hf_yarn(spec, head_dim, max_positions):
    """transformers' YaRN frequencies and gain for one flat rope_parameters mapping."""
    utils = pytest.importorskip("transformers.modeling_rope_utils")
    config = SimpleNamespace(
        rope_parameters=dict(spec),
        head_dim=head_dim,
        hidden_size=head_dim,
        num_attention_heads=1,
        max_position_embeddings=max_positions,
        standardize_rope_params=lambda: None,
    )
    return utils.ROPE_INIT_FUNCTIONS["yarn"](config)


def test_registered(tiny_aion):
    ex = Export(tiny_aion)
    try:
        assert FAMILIES[ex.model_type] == "aion"
        assert ex.head_name == ex.embed_name == "model.embed_tokens.weight"
        check_modes(ex, trace=True)
        with pytest.raises(NotImplementedError, match="speculative"):
            check_modes(ex, speculative=True)
    finally:
        ex.close()


def test_released_config():
    c = AionConfig(RELEASED)
    assert (c.dim, c.heads, c.kv_heads, c.head_dim, c.intermediate) == (2048, 24, 8, 128, 8192)
    assert c.qk_norm and c.types == RELEASED["layer_types"] and c.window == 2048
    assert c.attention_scale == 128**-0.5
    assert c.rope[SLIDING] == (32000, None, 1.0)
    assert c.rope[FULL] == (32000, (16.0, 2048, 32.0, 1.0), 0.1 * math.log(16) + 1)
    assert torch.equal(c.inv_freq(SLIDING), rope.inv_freq(128, 32000))


@pytest.mark.parametrize(
    "spec",
    [
        RELEASED["rope_parameters"][FULL],
        {"rope_type": "yarn", "rope_theta": 10000, "factor": 4.0, "beta_fast": 8, "beta_slow": 2},
        {
            "rope_type": "yarn",
            "rope_theta": 32000,
            "factor": 8.0,
            "original_max_position_embeddings": 4096,
            "mscale": 1.0,
            "mscale_all_dim": 0.5,
        },
        {"rope_type": "yarn", "rope_theta": 1e6, "factor": 2.0, "attention_factor": 1.1},
    ],
)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_yarn_matches_transformers(spec, head_dim):
    tc = _with(head_dim=head_dim, rope_parameters={FULL: spec, SLIDING: {"rope_type": "default"}})
    c = AionConfig(tc)
    want, gain = _hf_yarn(
        {"original_max_position_embeddings": tc["max_position_embeddings"], **spec},
        head_dim,
        tc["max_position_embeddings"],
    )
    got = c.inv_freq(FULL)
    assert got.dtype == torch.float32 and torch.equal(got, want)
    assert c.gain(FULL) == gain
    cos, sin = rope.tables(head_dim, 4096, None, got, gain=c.gain(FULL))
    t = torch.arange(4096, dtype=torch.float32)
    ang = torch.cat([torch.outer(t, want)] * 2, dim=-1)
    assert torch.equal(cos, ang.cos() * gain) and torch.equal(sin, ang.sin() * gain)


def test_rope_layouts():
    # one mapping for every kind
    flat = {"rope_type": "default", "rope_theta": 5e5}
    c = AionConfig(_with(rope_parameters=flat))
    assert c.rope == {FULL: (5e5, None, 1.0), SLIDING: (5e5, None, 1.0)}
    # none: AionInstructConfig's defaults, with the top-level theta
    c = AionConfig(_with(rope_parameters=None, rope_theta=20000))
    assert c.rope[SLIDING] == (20000, None, 1.0)
    assert c.rope[FULL] == (20000, (16.0, 2048, 32.0, 1.0), 0.1 * math.log(16) + 1)
    # a kind without parameters is plain RoPE at the default theta
    c = AionConfig(_with(rope_parameters={FULL: RELEASED["rope_parameters"][FULL]}))
    assert c.rope[SLIDING] == (32000.0, None, 1.0)
    # only the kinds in use; YaRN's context defaults to max_position_embeddings
    yarn = {"rope_type": "yarn", "factor": 2.0, "rope_theta": 32000}
    c = AionConfig(_with(layer_types=[FULL] * 4, rope_parameters={FULL: yarn}))
    assert c.rope == {FULL: (32000, (2.0, 32768, 32, 1), 0.1 * math.log(2) + 1)}


def _rope(**full):
    spec = {**RELEASED["rope_parameters"][FULL], **full}
    return {"rope_parameters": {FULL: spec, SLIDING: RELEASED["rope_parameters"][SLIDING]}}


@pytest.mark.parametrize(
    "changes, error, match",
    [
        ({"hidden_act": "gelu"}, NotImplementedError, "hidden_act"),
        ({"attention_bias": True}, NotImplementedError, "attention_bias"),
        ({"mlp_bias": True}, NotImplementedError, "mlp_bias"),
        ({"partial_rotary_factor": 0.5}, NotImplementedError, "partial_rotary_factor"),
        ({"layer_types": [SLIDING, FULL, "chunked_attention", FULL]}, NotImplementedError, "types"),
        ({"layer_types": [FULL, FULL]}, ExportError, "all 4 layers"),
        ({"sliding_window": None}, ExportError, "sliding_window"),
        ({"head_dim": None}, ExportError, "head_dim"),
        ({"intermediate_size": 8200}, NotImplementedError, "multiples of 32"),
        (_rope(rope_type="linear"), NotImplementedError, "rope_type 'linear'"),
        (_rope(truncate=False), NotImplementedError, "truncate"),
        (_rope(partial_rotary_factor=0.5), NotImplementedError, "partial_rotary_factor"),
        (_rope(low_freq_factor=1.0), NotImplementedError, "low_freq_factor"),
        (_rope(factor=-1.0), ExportError, "factor"),
        (_rope(attention_factor=0), ExportError, "attention_factor"),
        (_rope(type="default"), ExportError, "disagree"),
        (
            {"rope_parameters": {**RELEASED["rope_parameters"], "rope_theta": 1}},
            NotImplementedError,
            "beside the layer types",
        ),
    ],
)
def test_refuses_unsupported(changes, error, match):
    with pytest.raises(error, match=match):
        AionConfig(_with(**changes))


def test_load_refuses_bad_layers_and_context(tiny_aion):
    ex = Export(tiny_aion)
    try:
        with pytest.raises(ValueError, match="layers 0 to 1"):
            load(ex, None, max_seq=64, layers=[2])
        with pytest.raises(ValueError, match="multiple of 32"):
            load(ex, None, max_seq=40)
        with pytest.raises(ValueError, match="exceeds max_position_embeddings"):
            load(ex, None, max_seq=1024)
    finally:
        ex.close()


@pytest.mark.export
def test_tables_match_the_modeling_code(tiny_aion_ref):
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    root = str(tiny_aion_ref)
    cfg = AutoConfig.from_pretrained(root, trust_remote_code=True, local_files_only=True)
    cls = get_class_from_dynamic_module(
        "modeling_aion_instruct.AionInstructRotaryEmbedding", root, local_files_only=True
    )
    reference = cls(cfg)
    c = AionConfig(TINY)
    positions = torch.arange(512)[None]
    for kind in (SLIDING, FULL):
        assert torch.equal(c.inv_freq(kind), getattr(reference, f"{kind}_inv_freq"))
        assert c.gain(kind) == getattr(reference, f"{kind}_attention_scaling")
        want = reference(torch.empty(0), positions, kind)
        got = rope.tables(64, 512, None, c.inv_freq(kind), gain=c.gain(kind))
        for g, w in zip(got, want):
            torch.testing.assert_close(g, w[0], atol=2e-6, rtol=0)


@pytest.mark.export
def test_reference_truncates_layers(tiny_aion_ref):
    ex = Export(tiny_aion_ref)
    try:
        model = pcc._hf_model(ex, layers=[0])
        assert model.config.num_hidden_layers == 1 and model.config.layer_types == [SLIDING]
        assert len(model.model.layers) == 1
        tokens = list(range(3, 40))
        rec = pcc.reference(ex, tokens, [0, 1])
        assert [rec[i][1].shape for i in (0, 1)] == [(37, 64)] * 2
        # the window: rows past it differ from full attention over the same layer
        wide = pcc.reference(ex, tokens, [0], {"sliding_window": 64})
        assert torch.equal(wide[0][1][:32], rec[0][1][:32])
        assert not torch.allclose(wide[0][1][32:], rec[0][1][32:])
    finally:
        ex.close()


@pytest.mark.device
@pytest.mark.export
def test_layer_pcc(tiny_aion_ref, device):
    """Both kinds on the device against the modeling code: a 64-row prefill and two decode steps,
    the sliding layer's window of 32 shorter than the context."""
    import ttnn

    ex = Export(tiny_aion_ref)
    try:
        model = load(ex, device, max_seq=128, layers=[0, 1], head=False)
        assert sorted(model.ropes) == [FULL, SLIDING]
        assert [model.layers[i].window for i in (0, 1)] == [32, None]
        stem = "model.layers.1.self_attn."
        stored = torch.cat([ex.get(f"{stem}{p}_proj.weight") for p in "qkv"])
        assert torch.equal(ttnn.to_torch(model.layers[1].wqkv), stored.T)
        tokens = torch.randint(3, 64, (66,), generator=torch.Generator().manual_seed(7)).tolist()
        res = pcc.check_layers(model, tokens, 64, [0, 1], log=print)
        assert set(res) == {(i, s) for i in (0, 1) for s in ("prefill", 64, 65)}
        assert all(r >= 0.99 for r, _ in res.values()), res
    finally:
        ex.close()


@pytest.mark.device
@pytest.mark.export
def test_whole_model(tiny_aion_ref, device):
    """The whole model (both kinds' tables in one prefill and decode, the tied head over a vocab
    that is not a multiple of 32) against the modeling code: each step's logits, teacher forced,
    then the device's greedy tokens."""
    import ttnn

    from tensix_runner.models.qwen3 import head_logits

    ex = Export(tiny_aion_ref)
    try:
        model = load(ex, device, max_seq=128)
        prompt = torch.randint(3, 77, (40,), generator=torch.Generator().manual_seed(3)).tolist()
        want, logits = pcc.greedy_reference(ex, prompt, 4)

        def head(x, row):
            r = ttnn.slice(x, [0, 0, row, 0], [1, 1, row + 1, x.shape[-1]])
            return ttnn.to_torch(head_logits(model, model._norm_final(r))).double().reshape(-1)

        rows = [head(model.prefill_layers(model.embed(model.ids(prompt))), len(prompt) - 1)]
        for k in range(3):
            x = model.decode_layers(model.embed(model.ids([want[k]]), rows=1), len(prompt) + k)
            rows.append(head(x, 0))
        scores = [pcc.pcc(got, ref) for got, ref in zip(rows, logits, strict=True)]
        got = [model.prefill(prompt)]
        for k in range(3):
            got.append(model.decode(want[k], len(prompt) + k))
        _, ties, wrong = pcc.compare_greedy(got, want, logits)
        print(f"logits pcc {scores}; greedy device {got}, reference {want}, ties {ties}")
        assert all(r >= 0.99 for r in scores), scores
        assert not wrong, (got, want, wrong)
    finally:
        ex.close()
