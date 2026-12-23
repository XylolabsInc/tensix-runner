# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The text decoders of PaddleOCR-VL, Granite Docling v2 and Granite Vision 5.0, with two-layer synthetic exports
that keep the published tensor names, configs and format lists, vision and MTP tensors included."""

import json

import pytest
import torch
from conftest import write_export

from tensix_runner import generate, pcc, rope
from tensix_runner.bfp import bfp
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, check_modes, granite, load, paddleocr_vl

SMALL = {
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "vocab_size": 72,  # not a multiple of 32, like Granite Docling's 133,800
    "max_position_embeddings": 128,
}
PADDLE = {
    "architectures": ["PaddleOCRVLForConditionalGeneration"],
    "model_type": "paddleocr_vl",
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "max_position_embeddings": 131072,
    "num_attention_heads": 16,
    "num_hidden_layers": 18,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {"mrope_section": [16, 24, 24], "rope_type": "default", "type": "default"},
    "rope_theta": 500000,
    "sliding_window": None,
    "tie_word_embeddings": False,
    "use_bias": False,
    "vocab_size": 103424,
    "vision_config": {"model_type": "paddleocr_vl", "hidden_size": 1152},
}
GRANITE = {
    "attention_bias": False,
    "attention_multiplier": 0.0078125,
    "embedding_multiplier": 12,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "logits_scaling": 8,
    "max_position_embeddings": 131072,
    "mlp_bias": False,
    "num_attention_heads": 16,
    "num_hidden_layers": 24,
    "num_key_value_heads": 4,
    "residual_multiplier": 0.22,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
    "tie_word_embeddings": True,
    "vocab_size": 133800,
}
DOCLING = {
    "architectures": ["GraniteDoclingForConditionalGeneration"],
    "model_type": "granite_docling",
    "tie_word_embeddings": True,
    "text_config": {**GRANITE, "model_type": "granite_docling_text", "num_mtp_layers": 3},
    "vision_config": {"hidden_size": 32},
}
VISION = {
    "architectures": ["Granite4VisionForConditionalGeneration"],
    "model_type": "granite4_vision",
    "tie_word_embeddings": True,
    "deepstack_layer_map": [[-19, 9], [-1, 0]],
    "text_config": {
        **GRANITE,
        "model_type": "granite4_vision_text",
        "attention_multiplier": 0.015625,
        "logits_scaling": 10,
    },
    "vision_config": {"hidden_size": 32},
}
CASES = {
    # name: (config, text prefix, has its own head, format list in quant4.json)
    "paddle": (PADDLE, "model.", True, True),
    "docling": (DOCLING, "model.text_model.", True, True),
    "docling-tied": (DOCLING, "model.text_model.", False, True),
    "vision": (VISION, "model.language_model.", False, False),
}


def small(config):
    """The published config at a small size, with every other field as published."""
    config = json.loads(json.dumps(config))
    text = config.get("text_config", config)
    text.update(SMALL)
    if "head_dim" in text:
        text["head_dim"] = 64  # wider than hidden_size / heads, as published
        text["rope_scaling"]["mrope_section"] = [8, 12, 12]
    return config


def build(path, case, **config_changes):
    config, prefix, own_head, flat = CASES[case]
    config = small(config)
    config.update(config_changes)
    text = config.get("text_config", config)
    rng = torch.Generator().manual_seed(808)
    dim, heads, kv = 64, 2, 1
    width = text.get("head_dim") or dim // heads
    embed = torch.randn(72, dim, generator=rng).mul(0.1).bfloat16()
    tensors = {
        prefix + "embed_tokens.weight": embed,
        prefix + "norm.weight": (1 + 0.1 * torch.randn(dim, generator=rng)).bfloat16(),
    }
    if own_head:
        tied = config["tie_word_embeddings"]
        tensors["lm_head.weight"] = (
            embed.clone() if tied else (0.1 * torch.randn(72, dim, generator=rng)).bfloat16()
        )
    formats = {}

    # large enough that both branches of a layer change the stream as much as its input does (see
    # test_the_bar_notices_a_wrong_decoder); Granite scales its embeddings by 12 and its branches by 0.22
    std = 0.12 if case == "paddle" else 0.35

    def matrix(name, *shape, fmt="bfp8"):
        w = bfp(
            (torch.randn(shape, generator=rng) * std).T.contiguous(), {"bfp4": 3, "bfp8": 7}[fmt]
        )
        tensors[name + ".weight"], formats[name + ".weight"] = w.T.contiguous().bfloat16(), fmt

    def decoder(stem, layers, vision=False):
        for i in range(layers):
            for name, shape in {
                "self_attn.q_proj": (heads * width, dim),
                "self_attn.k_proj": (kv * width, dim),
                "self_attn.v_proj": (kv * width, dim),
                "self_attn.o_proj": (dim, heads * width),
                "mlp.gate_proj": (96, dim),
                "mlp.up_proj": (96, dim),
                "mlp.down_proj": (dim, 96),
            }.items():
                matrix(f"{stem}layers.{i}.{name}", *shape, fmt="bfp4" if "mlp" in name else "bfp8")
            for norm in ("input_layernorm", "post_attention_layernorm"):
                tensors[f"{stem}layers.{i}.{norm}.weight"] = (
                    1 + 0.1 * torch.randn(dim, generator=rng)
                ).bfloat16()

    decoder(prefix, 2)
    # what the text runner must leave alone: vision layers, projectors and Granite Docling's MTP layers
    tower = {"paddle": "visual.vision_model.", "vision": "model.vision_tower.vision_model."}
    tower = tower.get(case, "model.vision_model.") + "encoder.layers.0."
    matrix(tower + "self_attn.q_proj", 32, 32)
    matrix(tower + "mlp.fc1", 64, 32)
    if case == "paddle":
        matrix("mlp_AR.linear_1", 64, 64)
    if case.startswith("docling"):
        decoder("mtp.", 1)
        tensors["mtp.embed_tokens.weight"] = (
            embed.clone()
        )  # not published; must not become the decoder
        matrix("mtp.layers.0.eh_proj", 64, 128)
    if case == "vision":
        matrix("model.layerwise_projectors.0.out_linear", 64, 32)
        matrix(
            "model.layerwise_projectors.0.qformer.encoder.layer.0.attention.attention.key", 32, 32
        )
    write_export(path, tensors, {}, config)
    if flat:
        manifest = {
            "model": "upstream/name",
            "variant": "bfp4",
            "method": "rtn",
            "formats": formats,
        }
        (path / "quant4.json").write_text(json.dumps(manifest))
    else:
        (path / "quant4.json").unlink()  # as published: formats come from the weights' grids
    return path


@pytest.fixture(autouse=True)
def _format_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TENSIX_RUNNER_CACHE_DIR", str(tmp_path / "cache"))


@pytest.fixture(params=CASES)
def case(request, tmp_path):
    ex = Export(build(tmp_path / request.param, request.param))
    yield request.param, ex
    ex.close()


def test_export_reads_the_text_decoder_only(case):
    name, ex = case
    config, prefix, own_head, _ = CASES[name]
    text = config.get("text_config", config)
    assert ex.model_type == text["model_type"]
    assert FAMILIES[ex.model_type] == ("paddleocr_vl" if name == "paddle" else "granite")
    assert ex.prefix == prefix
    assert ex.head_name == ("lm_head.weight" if own_head else prefix + "embed_tokens.weight")
    assert ex.head_format == "bf16"
    projections = [f"self_attn.{p}_proj" for p in "qkvo"] + [
        f"mlp.{p}_proj" for p in ("gate", "up", "down")
    ]
    assert set(ex.formats) == {(i, p) for i in range(2) for p in projections}
    assert ex.formats[1, "self_attn.k_proj"] == "bfp8" and ex.formats[0, "mlp.up_proj"] == "bfp4"
    check_modes(ex, trace=True)


def test_format_list_problems_are_named(tmp_path):
    path = build(tmp_path / "x", "docling")
    manifest = json.loads((path / "quant4.json").read_text())
    good = manifest["formats"]
    name = "model.text_model.layers.1.mlp.up_proj.weight"
    for formats, match in (
        ({**good, name: "bfp2"}, "bfp2"),
        ({k: v for k, v in good.items() if "text_model" not in k}, "lists no layers"),
        ({k: v for k, v in good.items() if ".layers.1." not in k}, "layer 1"),
        ([], "formats"),
    ):
        (path / "quant4.json").write_text(json.dumps({**manifest, "formats": formats}))
        with pytest.raises(ExportError, match=match):
            Export(path)


@pytest.mark.parametrize("entry", ["bfp8", "bfloat8_b", {"format": "bfp8"}])
def test_head_listed_by_tensor_name(tmp_path, entry):
    """A manifest that lists every matrix under `formats` can list the head there too."""
    path = build(tmp_path / "x", "paddle")
    manifest = json.loads((path / "quant4.json").read_text())
    for name, table in (("lm_head.weight", "formats"), ("lm_head.weight", "extra")):
        listed = {**manifest, table: {**manifest.get(table, {}), name: entry}}
        (path / "quant4.json").write_text(json.dumps(listed))
        ex = Export(path)
        assert ex.head_name == name and ex.head_format == "bfp8"
        ex.close()
    (path / "quant4.json").write_text(json.dumps({**listed, "lm_head": "bfp4"}))
    ex = Export(path)
    assert ex.head_format == "bfp4"  # the head's own field comes first
    ex.close()


@pytest.mark.parametrize(
    "entry,match",
    [
        ("bfp2", "bfp2"),
        ("", "format ''"),
        ({}, "None"),
        ({"format": ["bfp8"]}, "not a format name"),
        (["bfp8"], "not a format name"),
        ({"format": "bfp8", "online": True}, "online rotation"),
    ],
)
def test_bad_head_entry_is_named(tmp_path, entry, match):
    path = build(tmp_path / "x", "paddle")
    manifest = json.loads((path / "quant4.json").read_text())
    (path / "quant4.json").write_text(json.dumps({**manifest, "extra": {"lm_head.weight": entry}}))
    ex = Export(path)
    with pytest.raises(ExportError, match=match):
        _ = ex.head_format
    ex.close()


def test_tied_head_listed_by_tensor_name(tmp_path):
    path = build(tmp_path / "x", "docling-tied")
    manifest = json.loads((path / "quant4.json").read_text())
    ex = Export(path)
    name = ex.head_name
    ex.close()
    assert name.endswith("embed_tokens.weight")
    manifest["formats"][name] = "bfp8"
    (path / "quant4.json").write_text(json.dumps(manifest))
    ex = Export(path)
    assert ex.head_format == "bfp8"
    ex.close()


def test_published_configs_are_accepted():
    c = paddleocr_vl.checked_config(PADDLE)
    assert (c.dim, c.heads, c.kv_heads, c.head_dim, c.theta) == (1024, 16, 2, 128, 500000)
    assert not c.qk_norm and c.rope_scaling is None
    for config, scaling in ((DOCLING, 8), (VISION, 10)):
        g = granite.GraniteConfig(config["text_config"])
        assert (g.dim, g.head_dim, g.embedding_multiplier, g.residual_multiplier) == (
            2048,
            128,
            12,
            0.22,
        )
        assert g.logits_scaling == scaling and g.attention_scale == g.attention_multiplier


@pytest.mark.parametrize(
    "change, match",
    [
        ({"architectures": ["Other"]}, "architectures"),
        ({"use_bias": True}, "use_bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"sliding_window": 4096}, "sliding_window"),
        ({"rope_scaling": {"mrope_section": [16, 24, 23], "type": "default"}}, "mrope_section"),
        ({"rope_scaling": {"mrope_section": [16, 24, 24], "rope_type": "linear"}}, "rope_type"),
        ({"rope_scaling": {"mrope_section": [16, 24, 24], "type": "linear"}}, "rope_type"),
        (
            {
                "rope_scaling": {
                    "mrope_section": [16, 24, 24],
                    "rope_type": "default",
                    "type": "linear",
                    "factor": 2,
                }
            },
            "rope_type",
        ),
        (
            {
                "rope_scaling": {
                    "mrope_section": [16, 24, 24],
                    "rope_type": "llama3",
                    "type": "mrope",
                    "factor": 8,
                }
            },
            "rope_type",
        ),
        ({"rope_parameters": {"rope_type": "llama3", "factor": 8}}, "rope_type"),
        ({"rope_scaling": None}, "mrope_section"),
    ],
)
def test_paddle_refuses_other_variants(change, match):
    with pytest.raises(NotImplementedError, match=match):
        paddleocr_vl.checked_config({**PADDLE, **change})


@pytest.mark.parametrize("change", [{"model_type": "granite_docling_audio"}, {"num_experts": 4}])
def test_granite_refuses_other_text_models(change):
    with pytest.raises(NotImplementedError, match="dense decoder"):
        granite.GraniteConfig({**DOCLING["text_config"], **change})


def test_paddle_rope_is_plain_for_text():
    """Upstream's rotation (modeling_paddleocr_vl.py: RotaryEmbedding, apply_multimodal_rotary_pos_emb), written out
    here from its formulas, against the runner's own tables and the reference's rotation."""
    llama = pytest.importorskip("transformers.models.llama.modeling_llama")
    dim, theta, sections = 128, 500000.0, [16, 24, 24]
    rng = torch.Generator().manual_seed(3)
    q = torch.randn(1, 2, 50, dim, generator=rng)
    inv = 1.0 / theta ** (torch.arange(0, dim, 2).float() / dim)
    positions = torch.arange(50).view(1, 1, -1).expand(3, 1, -1)  # text: the same on all three axes
    angles = positions[..., None].float() * inv
    table = torch.cat((angles, angles), -1)

    def pick(x):
        parts = x.split(sections * 2, dim=-1)
        return torch.cat([m[i % 3] for i, m in enumerate(parts)], -1)[:, None]

    half = torch.cat((-q[..., dim // 2 :], q[..., : dim // 2]), -1)
    upstream = q * pick(table.cos()) + half * pick(table.sin())
    c = paddleocr_vl.checked_config(PADDLE)
    cos, sin = rope.tables(c.head_dim, 50, c.theta, c.inv_freq())
    torch.testing.assert_close(q * cos + half * sin, upstream)
    got, _ = llama.apply_rotary_pos_emb(q, q, cos[None], sin[None])
    torch.testing.assert_close(got, upstream)


WRONG = {
    "paddle": [{"rope_theta": 100.0}],
    "granite": [
        {"attention_multiplier": 1.0},
        {"residual_multiplier": 1.0},
        {"embedding_multiplier": 1.0},
    ],
}


def test_the_bar_notices_a_wrong_decoder(case):
    """The synthetic weights must make each branch and scale matter: a layer that returns its input, or one with a
    wrong scale, has to fall below the 0.99 the device tests ask for."""
    pytest.importorskip("transformers")
    name, ex = case
    tokens = list(range(1, 41))
    right = pcc.reference(ex, tokens, [0, 1])
    for x, y, _ in right.values():
        assert pcc.pcc(x, y) < 0.95
    for change in WRONG["paddle" if name == "paddle" else "granite"]:
        wrong = pcc.reference(ex, tokens, [0, 1], change)
        assert pcc.pcc(wrong[1][1], right[1][1]) < 0.99, change


def test_reference_uses_the_export(case):
    pytest.importorskip("transformers")
    name, ex = case
    tokens = list(range(1, 12))
    recorded = pcc.reference(ex, tokens, [0, 1])
    assert [data[1].shape for data in recorded.values()] == [(11, 64)] * 2
    model = pcc._hf_model(ex)
    prefix = CASES[name][1]
    for ours, theirs in (("self_attn.q_proj", "q_proj"), ("mlp.up_proj", "up_proj")):
        got = model.get_submodule(f"model.layers.1.{ours}").weight
        assert torch.equal(got, ex.get(f"{prefix}layers.1.{ours}.weight").float()), theirs
    assert torch.equal(model.lm_head.weight, ex.get(ex.head_name).float())
    greedy, logits = pcc.greedy_reference(ex, tokens, 3)
    for step, row in enumerate(logits):
        with torch.inference_mode():
            direct = model(torch.tensor([tokens + greedy[:step]]), use_cache=False)
        torch.testing.assert_close(row, direct.logits[0, -1].double(), rtol=2e-4, atol=2e-5)


def test_paddle_chat_template_takes_text(tmp_path):
    """The template walks a list of content parts and fails on a plain string."""
    path = build(tmp_path / "p", "paddle")
    (path / "chat_template.jinja").write_text(
        '{%- for m in messages -%}User: {% for c in m["content"] -%}{%- if c["type"] == "text" -%}'
        '{{ c["text"] }}{%- endif -%}{%- endfor -%}{%- endfor -%}{{ "\\nAssistant:\\n" }}'
    )
    (path / "tokenizer_config.json").write_text("{}")
    ex = Export(path)
    try:
        prompt = generate.chat_prompt(ex, [{"role": "user", "content": "hello"}])
        assert prompt.startswith("User: hello") and prompt.endswith("Assistant:\n")
    finally:
        ex.close()


@pytest.mark.device
def test_device_layers_match_reference(case, device):
    pytest.importorskip("transformers")
    _, ex = case
    model = load(ex, device, max_seq=64, layers=[0, 1], head=False)
    result = pcc.check_layers(model, list(range(1, 41)), 32, [0, 1], log=print)
    assert result and all(value >= 0.99 for value, _ in result.values()), result


@pytest.mark.device
def test_device_logits_and_tokens_match_reference(case, device):
    """Every prompt position's logits, then greedy tokens. The first token may differ only where the reference's own
    gap is within the logit error just measured. Decode steps get 3 %: with 16 or fewer query heads TT-NN's decode
    attention always uses its approximate exponential, up to about 2 % off per weight."""
    pytest.importorskip("transformers")
    import ttnn

    from tensix_runner.models.qwen3 import head_logits

    _, ex = case
    tokens = [5, 9, 17, 23, 40]
    model = load(ex, device, max_seq=64)
    want, rows = pcc.greedy_reference(ex, tokens, 4)
    h = model._norm_final(model.prefill_layers(model.embed(model.ids(tokens))))
    got = ttnn.to_torch(head_logits(model, h)).float()
    got = got.reshape(-1, got.shape[-1])[: len(tokens), :72]
    scale = getattr(model.cfg, "logits_scaling", 1.0)
    with torch.inference_mode():
        full = pcc._hf_model(ex)(torch.tensor([tokens])).logits[0] * scale
    assert min(pcc.pcc(a, b) for a, b in zip(got, full, strict=True)) >= 0.999
    error = float((got - full).abs().max() / full.abs().max())
    ids = [model.prefill(tokens)]
    for k in range(3):
        ids.append(model.decode(want[k], len(tokens) + k))
    for step, (g, w, row) in enumerate(zip(ids, want, rows, strict=True)):
        limit = 0.03 if step else 2 * error
        assert g == w or row[w] - row[g] <= limit * row.abs().max(), (step, ids, want, error)
