# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""GLM's indexed decoder, physical weight layouts, refusal paths and allocation budget."""

import json
from types import SimpleNamespace

import pytest
import torch

from tensix_runner import generate
from tensix_runner.bfp import on_grid
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, load
from tensix_runner.models.glm47 import Glm47
from tensix_runner.models.glm47_export import BLOCK_ROWS, Config, Layout, TensorSpec, dram_budget

CONFIG = {
    "model_type": "glm4_moe_lite",
    "num_hidden_layers": 47,
    "num_nextn_predict_layers": 1,
    "hidden_size": 2048,
    "vocab_size": 154880,
    "num_attention_heads": 20,
    "num_key_value_heads": 20,
    "q_lora_rank": 768,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "rope_theta": 1000000,
    "rms_norm_eps": 1e-5,
    "hidden_act": "silu",
    "first_k_dense_replace": 1,
    "intermediate_size": 10240,
    "moe_intermediate_size": 1536,
    "n_routed_experts": 64,
    "n_shared_experts": 1,
    "num_experts_per_tok": 4,
    "topk_method": "noaux_tc",
    "norm_topk_prob": True,
    "n_group": 1,
    "topk_group": 1,
    "routed_scaling_factor": 1.8,
    "eos_token_id": [154820, 154827, 154829],
}


@pytest.fixture
def indexed(tmp_path):
    """Independent manifest and index with the full decoder's names, including prediction."""
    records, index = {}, {}
    for layer in range(47):
        prefix = f"model.layers.{layer}."
        attention = [
            f"self_attn.{key}"
            for key in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")
        ]
        mlp = "mlp.shared_experts" if layer else "mlp"
        ordinary = attention + [mlp + "." + p + "_proj" for p in ("down", "gate", "up")]
        quant = {p: {"format": "bfp4", "online": False} for p in ordinary}
        for p in (attention[1], attention[2]):
            quant[p]["block_rows"] = BLOCK_ROWS
        names = [
            p + ".weight"
            for p in ordinary
            + [
                "input_layernorm",
                "post_attention_layernorm",
                "self_attn.q_a_layernorm",
                "self_attn.kv_a_layernorm",
            ]
        ]
        if layer:
            names.extend(("mlp.gate.weight", "mlp.gate.e_score_correction_bias"))
            for e in reversed(range(64)):
                names.extend(
                    f"mlp.experts.{e}.{kind}_proj.weight" for kind in ("down", "up", "gate")
                )
            quant.update(
                {f"mlp.experts.{p}": {"format": "bfp4"} for p in ("gate_up_proj", "down_proj")}
            )
        index.update(
            dict.fromkeys((prefix + key for key in names), f"layers-{layer:02}.safetensors")
        )
        records[str(layer)] = quant
    index.update(
        dict.fromkeys(
            ("model.embed_tokens.weight", "model.layers.47.mlp.experts.0.gate_proj.weight"),
            "rest.safetensors",
        )
    )
    index.update(dict.fromkeys(("lm_head.weight", "model.norm.weight"), "head.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    (tmp_path / "quant4.json").write_text(json.dumps({"layers": records, "lm_head": "bf16"}))
    return Export(tmp_path)


def test_dispatch_names_and_payload(indexed, monkeypatch):
    ex = indexed
    matrices = list(ex.matrices())
    assert len(matrices) == len({name for _, _, _, name in matrices}) == 9208
    assert all(fmt == "bfp4" and name in ex.weight_map and i < 47 for i, _, fmt, name in matrices)
    numbered = [p for _, p, _, _ in ex.matrices([46]) if p.startswith("mlp.experts.")]
    assert numbered == [
        f"mlp.experts.{i}.{p}_proj" for i in range(64) for p in ("gate", "up", "down")
    ]
    tensors = list(ex.glm47.selected(range(47), head=True))
    assert {s.name for s in tensors} == {key for key in ex.weight_map if ".layers.47." not in key}
    assert sum(s.payload for s in tensors) == 17_764_135_936
    assert ex.head_name == "lm_head.weight" and ex.head_name != ex.embed_name
    assert FAMILIES[ex.model_type] == "glm47"
    monkeypatch.setattr(Glm47, "__init__", lambda self, *args, **kw: None)
    assert isinstance(load(ex, None), Glm47)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("q_lora_rank", None),
        ("num_key_value_heads", 1),
        ("qk_nope_head_dim", 128),
        ("v_head_dim", 192),
        ("attention_bias", True),
        ("mlp_bias", True),
        ("attention_dropout", 0.1),
        ("sliding_window", 32),
        ("rope_scaling", {"type": "yarn"}),
        ("rope_parameters", {"rope_type": "linear"}),
        ("partial_rotary_factor", 0.5),
        ("rope_interleave", False),
        ("mlp_layer_types", ["sparse"] * 47),
        ("hidden_act", "gelu"),
        ("scoring_func", "softmax"),
        ("n_routed_experts", 63),
        ("n_shared_experts", 2),
        ("num_experts_per_tok", 3),
        ("topk_method", "greedy"),
        ("n_group", 2),
        ("topk_group", 2),
        ("norm_topk_prob", False),
        ("routed_scaling_factor", 1.0),
        ("tie_word_embeddings", True),
    ],
)
def test_unsupported_config(field, value):
    with pytest.raises(NotImplementedError, match=field):
        Config(CONFIG | {field: value})


def test_missing_duplicate_expert_and_prediction(indexed):
    ex = indexed
    name = "model.layers.1.mlp.experts.9.up_proj.weight"
    del ex.weight_map[name]
    with pytest.raises(ExportError, match=name):
        Layout(ex).layer(1)
    ex.weight_map[name] = "layers-01.safetensors"
    alias = name.replace(".9.", ".09.")
    ex.weight_map[alias] = ex.weight_map[name]
    with pytest.raises(ExportError, match=alias):
        Layout(ex).layer(1)
    path = ex.root / "model.safetensors.index.json"
    path.write_text('{"weight_map":{' + json.dumps(name) + ':"a",' + json.dumps(name) + ':"b"}}')
    with pytest.raises(ExportError, match=name):
        Export(ex.root)
    with pytest.raises(NotImplementedError, match="47"):
        load(ex, None, layers=[47], head=False)
    with pytest.raises(NotImplementedError, match="traced"):
        load(ex, None, trace=True)
    with pytest.raises(NotImplementedError, match="speculative"):
        Glm47.verify(None, [], 0)


def test_manifest_refusals(indexed):
    ex = indexed
    record = ex.manifest["layers"]["1"]
    record["self_attn.q_b_proj"]["block_rows"] = "unknown"
    with pytest.raises(NotImplementedError, match="q_b_proj"):
        Layout(ex).layer(1)
    del record["mlp.experts.down_proj"]
    record["self_attn.q_b_proj"]["block_rows"] = BLOCK_ROWS
    with pytest.raises(ExportError, match="mlp.experts.down_proj"):
        Layout(ex).layer(1)
    ex.manifest["online_block"] = 32
    with pytest.raises(NotImplementedError, match="online"):
        Layout(ex)


@pytest.mark.parametrize(("shape", "dtype"), [((64,), "BF16"), ((1, 64), "F32")])
def test_header_refusals(shape, dtype):
    s = TensorSpec("mlp.gate.e_score_correction_bias", (64,), "fp32")
    header = SimpleNamespace(get_shape=lambda: shape, get_dtype=lambda: dtype)
    with pytest.raises(ExportError, match=s.name):
        s.validate(SimpleNamespace(part=lambda _: header))


def test_capacity_before_upload(indexed, monkeypatch):
    ttnn = pytest.importorskip("ttnn")
    from tensix_runner import device
    from tensix_runner.models import glm47_export

    monkeypatch.setattr(device, "info", lambda dev: SimpleNamespace(dram_banks=6))
    monkeypatch.setattr(TensorSpec, "validate", lambda *args: None)
    monkeypatch.setattr(
        indexed, "get", lambda name: pytest.fail(f"read {name} before checking capacity")
    )
    free = 2 << 30
    view = SimpleNamespace(
        total_bytes_free_per_bank=free, largest_contiguous_bytes_free_per_bank=free
    )
    monkeypatch.setattr(ttnn, "get_memory_view", lambda *args: view)
    with pytest.raises(ValueError, match=r"needs \d+ bytes, 12884901888 available"):
        load(indexed, object())
    subset = dram_budget(indexed.glm47, (0, 1), False, 256, 6, False)
    assert 0 < subset[1] < subset[0] < free
    view.largest_contiguous_bytes_free_per_bank = subset[1] - 1
    with pytest.raises(ValueError, match=f"{subset[1]} bytes per bank"):
        glm47_export.require_capacity(object(), indexed.glm47, (0, 1), False, 256)


def rotary_matrix(head_width, count):
    """A small value beside a large one in stored order; only the deinterleaved rows are on grid."""
    gen = torch.Generator().manual_seed(3)
    canonical = torch.randint(1, 8, (count, head_width, 32), generator=gen).to(torch.bfloat16)
    canonical[:, -64:-32] /= 64
    canonical[:, -32:] *= 16
    stored = canonical.clone()
    stored[:, -64::2] = canonical[:, -64:-32]
    stored[:, -63::2] = canonical[:, -32:]
    spec = TensorSpec("rotary.weight", (count * head_width, 32), "bfp4", head_width, 64)
    return spec, stored.flatten(0, 1), canonical.flatten(0, 1)


@pytest.mark.parametrize(("width", "count"), [(256, 20), (576, 1)])
def test_rotary_pack_and_host_checker(width, count):
    spec, stored, canonical = rotary_matrix(width, count)
    assert not on_grid(stored, "bfp4")
    assert on_grid(spec.order(stored), "bfp4")
    assert torch.equal(spec.order(stored), canonical)
    assert torch.equal(spec.order(canonical, inverse=True), stored)
    # Exercise check's header, grid and error path with the same object a loader would use.
    export = SimpleNamespace(
        embed_name="embed",
        get=lambda name: stored,
        part=lambda name: SimpleNamespace(get_shape=lambda: stored.shape, get_dtype=lambda: "BF16"),
    )
    layout = SimpleNamespace(export=export, selected=lambda layers, head: [spec])
    assert Layout.check(layout, [0], host=True) == 1
    stored[0, 0] = 1 / 256
    with pytest.raises(ExportError, match="rotary.weight"):
        Layout.check(layout, [0], host=True)


@pytest.mark.device
def test_rotary_pack_through_dram(device):
    for width, count in ((256, 2), (576, 1)):
        spec, stored, _ = rotary_matrix(width, count)
        spec.packed(stored, device)
        stored[0, 0] = 1 / 256
        with pytest.raises(ExportError, match="rotary.weight"):
            spec.packed(stored, device)


def test_prompt_and_stop_ids(indexed):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    ex = indexed
    tok = Tokenizer(WordLevel({"?": 0}, unk_token="?"))
    # Preserve the production IDs while keeping the synthetic vocabulary small.
    ids = {"[gMASK]": 154822, "<sop>": 154824}
    tok.add_special_tokens(list(ids))
    (ex.root / "tokenizer_config.json").write_text("{}")
    (ex.root / "chat_template.jinja").write_text("[gMASK]<sop>{{ messages[0].content }}")
    text = generate.chat_prompt(ex, [{"role": "user", "content": "hello"}])
    assert text.count("[gMASK]<sop>") == 1
    assert [ids[s] for s in tok.encode(text, add_special_tokens=False).tokens[:2]] == [
        154822,
        154824,
    ]
    assert generate.template_bos(ex, SimpleNamespace(token_to_id=ids.get)) == [154822, 154824]
    assert generate.stop_ids(ex) == {154820, 154827, 154829}


def test_prompt_glu_decodes_at_hifi4():
    """PromptGLU takes SwiGLU's decode path, whose fidelity choice reads bfp4_lofi (unset before:
    AttributeError on the first BFP4 decode step)."""
    from tensix_runner.models.glm47_moe import PromptGLU

    glu = PromptGLU(object(), object(), object(), ["bfp4", "bfp4", "bfp4"])
    assert glu._fidelity("bfp4") == "hifi4"
