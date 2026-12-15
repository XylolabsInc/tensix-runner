# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Granite-Embedding-748M-Vision-R2: the export, the host geometry and inputs on a tiny synthetic
checkpoint, and one device encode of each input kind."""

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file

from tensix_runner import granite_vision_input as gi
from tensix_runner.bfp import bfp
from tensix_runner.export import GRANITE_VISION, Export, ExportError
from tensix_runner.models import FAMILIES
from tensix_runner.models import granite_vision as gv

T, V, Q, VOCAB, EXTRA = 64, 64, 64, 96, 8


def _config():
    return {
        "model_type": GRANITE_VISION,
        "additional_vocab_size": EXTRA,
        "image_token_id": VOCAB + EXTRA - 1,
        "downsample_rate": "2/4",
        "hidden_size": T,
        "min_num_patches": 16,
        "max_num_patches": 64,
        "projector_pos_embed_grid_size": 4,
        "use_projector_pos_embed": True,
        "use_image_newline": True,
        "qformer_spatial_offset": None,
        "text_config": {
            "model_type": "modernbert",
            "hidden_size": T,
            "num_attention_heads": 1,
            "num_hidden_layers": 3,
            "intermediate_size": 32,
            "layer_types": ["full_attention", "sliding_attention", "sliding_attention"],
            "local_attention": 8,
            "hidden_activation": "gelu",
            "norm_eps": 1e-12,
            "vocab_size": VOCAB,
            "max_position_embeddings": 256,
            "rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 150000.0},
                "sliding_attention": {"rope_type": "default", "rope_theta": 160000.0},
            },
        },
        "vision_config": {
            "model_type": "siglip2_vision_model",
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": V,
            "intermediate_size": 48,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "num_patches": 16,
            "patch_size": 16,
        },
        "qformer_config": {
            "hidden_size": Q,
            "encoder_hidden_size": V,
            "intermediate_size": 32,
            "num_attention_heads": 1,
            "num_hidden_layers": 1,
            "cross_attention_frequency": 1,
            "hidden_act": "gelu",
        },
    }


@pytest.fixture
def tiny(tmp_path):
    cfg = gv.Config.read(_config())
    rng = torch.Generator().manual_seed(1210)

    def r(*shape):
        return (torch.randn(shape, generator=rng) * 0.1).bfloat16()

    tensors = {name: r(*shape) for name, shape in gv.matrices(cfg)}
    fmts = {}
    for name in list(tensors)[::2]:  # every other matrix at bfp8, on its grid
        tensors[name] = bfp(tensors[name].float().T, 7).T.bfloat16().contiguous()
        fmts[name] = "bfp8"
    for name, width in (
        ("text_model.embeddings.norm.weight", T),
        ("text_model.final_norm.weight", T),
        ("vision_model.post_layernorm.weight", V),
        ("vision_model.post_layernorm.bias", V),
        ("vision_model.embeddings.patch_embedding.bias", V),
        ("connector.norm.weight", V),
        ("connector.norm.bias", V),
        ("connector.newline", T),
        ("connector.out_linear.bias", T),
        ("connector.qformer.layernorm.weight", Q),
        ("connector.qformer.layernorm.bias", Q),
    ):
        tensors[name] = r(width)
    for i in range(cfg.layers):
        tensors[f"text_model.layers.{i}.mlp_norm.weight"] = r(T)
        if i:
            tensors[f"text_model.layers.{i}.attn_norm.weight"] = r(T)
    for i in range(cfg.v_layers):
        base = f"vision_model.encoder.layers.{i}."
        for p in ("q_proj", "k_proj", "v_proj", "out_proj", "mlp.fc2"):
            tensors[base + (p if p.startswith("mlp") else f"self_attn.{p}") + ".bias"] = r(V)
        tensors[base + "mlp.fc1.bias"] = r(cfg.v_hidden)
        for n in ("layer_norm1", "layer_norm2"):
            tensors[base + n + ".weight"], tensors[base + n + ".bias"] = r(V), r(V)
    base = "connector.qformer.encoder.layer.0."
    for site in ("attention", "crossattention"):
        for p in ("attention.query", "attention.key", "attention.value", "output.dense"):
            tensors[f"{base}{site}.{p}.bias"] = r(Q)
        tensors[f"{base}{site}.output.LayerNorm.weight"] = r(Q)
        tensors[f"{base}{site}.output.LayerNorm.bias"] = r(Q)
    tensors[base + "intermediate_query.dense.bias"] = r(cfg.q_hidden)
    tensors[base + "output_query.dense.bias"] = r(Q)
    tensors[base + "output_query.LayerNorm.weight"] = r(Q)
    tensors[base + "output_query.LayerNorm.bias"] = r(Q)
    tensors["text_model.embeddings.tok_embeddings.weight"] = r(VOCAB, T)
    tensors["text_model.embeddings.tok_embeddings.additional_embedding.weight"] = r(EXTRA, T)
    tensors["vision_model.embeddings.patch_embedding.weight"] = r(V, 768)
    tensors["vision_model.embeddings.position_embedding.weight"] = r(16, V)
    tensors["connector.pos_embed"] = r(16, T)
    tensors["connector.query"] = r(1, 4, Q)
    tensors["connector.image_positions"] = r(1, 16, V)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "2_Dense").mkdir()
    save_file({"linear.weight": r(32, T)}, str(tmp_path / "2_Dense" / "model.safetensors"))
    dense = {"in_features": T, "out_features": 32, "bias": False}
    dense["activation_function"] = "torch.nn.modules.linear.Identity"
    (tmp_path / "2_Dense" / "config.json").write_text(json.dumps(dense))
    (tmp_path / "config.json").write_text(json.dumps(_config()))
    (tmp_path / "quant4.json").write_text(json.dumps({"family": "granite_vision", "formats": fmts}))
    (tmp_path / "tokenizer.json").write_text("{}")
    meta = {"version": 1, "pooling": "cls", "dimensions": T, "min_dimensions": 32}
    meta.update(reduction="prefix", multi_vector_dimensions=32)
    (tmp_path / "embedding.json").write_text(json.dumps(meta))
    return tmp_path, cfg, fmts


def test_export_reads_formats_and_metadata(tiny):
    root, _, fmts = tiny
    ex = Export(root)
    assert ex.model_type == GRANITE_VISION and FAMILIES[ex.model_type] == "granite_vision"
    assert ex.embedding["pooling"] == "cls" and ex.prefix == "text_model."
    assert {k for k, v in ex.granite_formats.items() if v == "bfp8"} == set(fmts)
    assert ex.formats[(0, "attn.Wqkv")] == fmts.get("text_model.layers.0.attn.Wqkv.weight", "bf16")
    assert gv.check_export(ex, SimpleNamespace(host=True, device=False), None) == 0
    (root / "embedding.json").write_text(json.dumps({**ex.embedding, "pooling": "last_token"}))
    with pytest.raises(ExportError, match="cls pooling"):
        Export(root)


def test_config_refuses_unsupported_towers():
    for path, value in (
        (("vision_config", "rope_scale"), 1.0),
        (("vision_config", "vision_use_head"), True),
        (("text_config", "hidden_activation"), "silu"),
        (("qformer_spatial_offset",), 0),
    ):
        config = _config()
        target = config
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(NotImplementedError):
            gv.Config.read(config)


def test_position_and_pool_geometry_match_torch():
    table = torch.randn(1, 5, 8, 8)
    for h, w in ((4, 12), (12, 4), (20, 36)):
        want = F.interpolate(table, (h, w), mode="bilinear", align_corners=False, antialias=True)
        k = gv.grid_resample(8, h, w, h * w + 3)
        got = k @ table.reshape(5, 64).T
        assert torch.allclose(got[: h * w], want.reshape(5, -1).T, atol=1e-5)
        assert not got[h * w :].any()
    x = torch.randn(8 * 12, 3)
    want = F.interpolate(x.T.reshape(1, 3, 8, 12), (4, 6), mode="area")
    assert torch.allclose(gv.area_pool(8, 12, 24, 96) @ x, want.reshape(3, -1).T, atol=1e-6)


def test_block_masks_reproduce_per_window_attention():
    """One masked attention over all windows equals the upstream per-window Q-Former loop."""
    h, w, side, q_side = 8, 12, 4, 2
    keys = torch.randn(h * w, 16)
    queries = torch.randn((h // 2) * (w // 2), 16)
    q_win, k_win = gv.window_of(h // 2, w // 2, q_side), gv.window_of(h, w, side)
    mask = gv.block_mask(q_win, k_win, 32, 128)[0, 0, :24, :96]
    got = torch.softmax(queries @ keys.T + mask, -1) @ keys
    for win in range(int(k_win.max()) + 1):
        qi, ki = (q_win == win).nonzero()[:, 0], (k_win == win).nonzero()[:, 0]
        want = torch.softmax(queries[qi] @ keys[ki].T, -1) @ keys[ki]
        assert torch.allclose(got[qi], want, atol=1e-5)
    assert (gv.in_window(4, 8, 4)[:9] == torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4])).all()
    full, local = gv.text_masks(70, 96, 8)
    allowed = local[0, 0] == 0
    assert allowed[10, 2] and allowed[10, 18] and not allowed[10, 19] and not allowed[69, 70]
    assert full[0, 0, 0, 69] == 0 and full[0, 0, 0, 70] == gv.MASKED
    assert gv.text_masks(64, 64, 8)[0] is None


def test_newline_and_splice_layouts():
    ph, pw = 2, 3
    pooled = torch.arange(6.0)[:, None]
    sel, marks = gv.newline_layout(ph, pw, 32, 32)
    tokens = (sel[:, :6] @ pooled + marks * 100)[: gv.image_tokens(gv.Config.read(_config()), 4, 6)]
    assert tokens[:, 0].tolist() == [0, 1, 2, 100, 3, 4, 5, 100]
    sel, keep = gv.splice_layout(10, 1, 8, 32, 32)
    assert keep[:10, 0].tolist() == [1] + [0] * 8 + [1] and sel[1:9, :8].equal(torch.eye(8))


def test_inputs_follow_the_upstream_processor():
    assert gi.target_grid(300, 400, 16, 4, 2880, 576) == (24, 32)
    assert gi.target_grid(320, 576, 16, 4, 2880, 576) == (20, 36)
    h, w = gi.target_grid(5000, 1000, 16, 4, 2880, 576)
    assert h % 4 == w % 4 == 0 and h * w <= 2880 and h > 4 * w
    cfg = gv.Config.read(_config())
    patches, grid = gi.image_patches(Image.new("RGB", (64, 64), (255, 0, 128)), cfg)
    assert grid == (4, 4) and patches.shape == (16, 768)
    assert patches[0, :3].tolist() == pytest.approx([1.0, -1.0, 128 / 127.5 - 1], abs=1e-6)
    assert gi.query_text("revenue growth") == "pages about revenue growth"
    assert gi.query_text("東京") == "关于東京的页面"
    assert gi.query_text("ホテル") == "ホテルに関するページ"
    long = "How much did revenue grow in the third quarter?"
    assert gi.query_text(long) == long


@pytest.mark.device
def test_device_encodes_text_and_image(device, tiny):
    root, cfg, _ = tiny
    model = gv.GraniteVision(Export(root), device, max_seq=64)
    vector = model.embed([2, 5, 7, 9], 48)
    assert len(vector) == 48 and abs(sum(v * v for v in vector) - 1) < 1e-3
    patches, grid = gi.image_patches(Image.new("RGB", (64, 96), (10, 200, 30)), cfg)
    count = gv.image_tokens(cfg, *grid)
    tokens = [2, *[cfg.image_token] * count, 7]
    multi = model.embed(tokens, T, (patches, grid), multi_vector=True)
    assert multi.shape == (len(tokens), 32) and multi.isfinite().all()
    assert torch.allclose(multi.norm(dim=-1), torch.ones(len(tokens)), atol=1e-3)
