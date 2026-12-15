# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host unit tests and transformers CPU parity for Qwen3.5 / Qwen4 Vision+Text."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensix_runner import ops, pcc, serve_worker
from tensix_runner.bfp import MANTISSA_BITS, bfp
from tensix_runner.models.qwen3 import Qwen3
from tensix_runner.models.qwen3_vl import image_rope, rotary_axes, splice, vision_storage
from tensix_runner.models.qwen3_vl_vision import VisionConfig, VisionTower, matrix_format
from tensix_runner.models.qwen4_moe import Config as Qwen4Config
from tensix_runner.models.qwen4_moe import Qwen4Moe
from tensix_runner.models.qwen35 import Config as Qwen35Config
from tensix_runner.models.qwen35 import Qwen35, head_perm, tables
from tensix_runner.qwen3_vl_input import ImagePrompt, image_prompt

PNG = Path(__file__).parent / "data/tensor.png"
IDS = {
    "vision_start_token_id": 200,
    "vision_end_token_id": 201,
    "image_token_id": 202,
    "video_token_id": 203,
}
QWEN35_ROPE = {
    "rope_type": "default",
    "rope_theta": 10000000,
    "partial_rotary_factor": 0.25,
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
}
QWEN35_TEXT = {
    "model_type": "qwen3_5_text",
    "hidden_size": 128,
    "intermediate_size": 256,
    "vocab_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 256,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 4096,
    "layer_types": ["linear_attention", "full_attention"],
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 2,
    "linear_key_head_dim": 64,
    "linear_value_head_dim": 64,
    "linear_conv_kernel_dim": 4,
    "rope_parameters": QWEN35_ROPE,
}
QWEN35_VISION_64 = {
    "model_type": "qwen3_5",
    "depth": 2,
    "hidden_size": 256,
    "num_heads": 4,
    "intermediate_size": 512,
    "out_hidden_size": 128,
    "hidden_act": "gelu_pytorch_tanh",
    "spatial_merge_size": 2,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "in_channels": 3,
    "num_position_embeddings": 16,
    "deepstack_visual_indexes": [],
}
QWEN35_VISION_72 = {
    **QWEN35_VISION_64,
    "hidden_size": 288,
    "num_heads": 4,
    "intermediate_size": 304,
}


@pytest.fixture
def fake_ttnn(monkeypatch):
    """Pure-torch stand-ins for ttnn ops used by VisionTower, image_rope and splice."""
    from torch.nn import functional as F

    fake = SimpleNamespace(
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        uint32=torch.int32,
        int32=torch.int32,
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="row",
        DRAM_MEMORY_CONFIG="dram",
        from_torch=lambda x, dtype, **kw: x.to(dtype),
        as_tensor=lambda x, dtype, **kw: x.to(dtype),
        embedding=lambda idx, table, **kw: table[idx.long()],
        where=lambda cond, x, y: torch.where(cond.bool(), x, y),
        concat=torch.cat,
        reshape=lambda x, shape, *args: x.reshape(shape),
        typecast=lambda x, dtype: x.to(dtype),
        neg=torch.neg,
        add=torch.add,
        multiply=torch.mul,
        expand=lambda x, shape: x.expand(shape),
        gather=lambda x, axis, indices: torch.gather(x, axis, indices.long()),
        floor=torch.floor,
        clamp=torch.clamp,
        rsub=torch.rsub,
        subtract=torch.subtract,
        transpose=torch.transpose,
        to_layout=lambda x, layout: x,
        pad=lambda x, pads, value: F.pad(
            x, [p for pair in reversed(pads) for p in pair], value=value
        ),
        layer_norm=lambda x, epsilon, weight, bias, **kw: F.layer_norm(
            x, (x.shape[-1],), weight.flatten(), bias.flatten(), epsilon
        ),
        GeluVariant=SimpleNamespace(Tanh="tanh", Accurate="none"),
        gelu=lambda x, variant: F.gelu(x, approximate=variant),
        transformer=SimpleNamespace(
            scaled_dot_product_attention=lambda q, k, v, *, scale, is_causal, **kw: (
                F.scaled_dot_product_attention(q, k, v, scale=scale)
            )
        ),
        deallocate=lambda *args: None,
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    return fake


def test_vision_config_accepts_empty_deepstack_for_qwen35_and_qwen4():
    vc64 = VisionConfig(QWEN35_VISION_64, 128, require_deepstack=False)
    assert vc64.taps == () and vc64.d == 64
    vc72 = VisionConfig(QWEN35_VISION_72, 128, require_deepstack=False)
    assert vc72.taps == () and vc72.d == 72
    with pytest.raises(NotImplementedError):
        VisionConfig(QWEN35_VISION_64, 128, require_deepstack=True)
    with pytest.raises(NotImplementedError):
        VisionConfig(
            {**QWEN35_VISION_64, "deepstack_visual_indexes": [0, 1]}, 128, require_deepstack=False
        )


def test_packed_visual_format_and_storage_accounting():
    vc = VisionConfig(QWEN35_VISION_72, 128, require_deepstack=False)
    full_bf16 = vision_storage(vc, 1)
    records = {
        "model.visual.blocks.0.attn.qkv.weight": {"format": "bfp8"},
        "model.visual.blocks.0.attn.proj.weight": {"format": "bfp8"},
        "model.visual.merger.linear_fc1.weight": {"format": "bfp4"},
    }
    ex = SimpleNamespace(records=records)
    assert matrix_format(ex, "model.visual.blocks.0.attn.qkv.weight") == "bfp8"
    assert matrix_format(ex, "model.visual.merger.linear_fc1.weight") == "bfp4"
    assert matrix_format(ex, "model.visual.blocks.0.mlp.linear_fc1.weight") == "bf16"
    packed_bytes = vision_storage(vc, 1, ex)
    assert packed_bytes < full_bf16


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen4_moe"])
def test_qwen35_and_qwen4_image_prompt_and_refusals(tmp_path, model_type):
    from tokenizers import Tokenizer, models

    vocab = {"?": 0, "x": 1, "u": 2, "a": 3}
    special = {
        "<|vision_start|>": 200,
        "<|vision_end|>": 201,
        "<|image_pad|>": 202,
        "<|video_pad|>": 203,
    }
    vocab.update({f"u{i}": i for i in range(4, 200)})
    tok = Tokenizer(models.WordLevel({**vocab, **special}, unk_token="?"))
    tok.add_special_tokens(list(special))
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text("{}")
    (tmp_path / "chat_template.jinja").write_text(
        "u{% for item in messages[0].content %}{% if item.type == 'image' %}"
        "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ item.text }}{% endif %}"
        "{% endfor %}a"
    )
    ex = SimpleNamespace(
        root=tmp_path,
        model_type=model_type,
        config={**IDS, "vision_config": QWEN35_VISION_64, "language_model_only": False},
        weight_map={"model.visual.patch_embed.proj.weight": "a.safetensors"},
    )
    tokens, req = image_prompt(ex, "x", [PNG])
    assert tokens == [2, 200] + [202] * 84 + [201, 0]
    assert req.start == 2 and req.count == 84

    text_only = SimpleNamespace(
        root=tmp_path,
        model_type=model_type,
        config={**IDS, "vision_config": QWEN35_VISION_64, "language_model_only": True},
        weight_map={},
    )
    with pytest.raises(NotImplementedError, match="no vision tower"):
        image_prompt(text_only, "x", [PNG])


def test_qwen35_partial_mrope_matches_transformers(fake_ttnn):
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    cfg = Qwen35Config(QWEN35_TEXT)
    ref = hf.Qwen3_5TextRotaryEmbedding(hf.Qwen3_5TextConfig(**QWEN35_TEXT))
    cos, sin = tables(cfg.head_dim, cfg.rotary, cfg.theta, 256)
    model = SimpleNamespace(
        cfg=cfg,
        device=None,
        rope=SimpleNamespace(cos_rows=cos.bfloat16(), sin_rows=sin.bfloat16()),
        ids=lambda ids: torch.tensor([ids]),
    )
    axes = rotary_axes(cfg.head_dim, cfg.sections)
    assert axes[:32].tolist() == [0, 1, 2] * 10 + [0, 1]
    assert axes[32:].count_nonzero() == 0

    req = ImagePrompt(torch.zeros(48, 1536, dtype=torch.bfloat16), (1, 6, 8), 5)
    pos, delta = req.positions(32)
    assert delta == 4 - 12 == -8

    got_cos, got_sin = image_rope(model, pos)
    want_cos, want_sin = ref(torch.zeros(1, 32, cfg.head_dim, dtype=torch.bfloat16), pos[:, None])

    # Apply both rotations to random Q vectors: our permuted head_dim=256 rotation must match HF's
    # partial rotary_dim=64 rotation on every channel!
    torch.manual_seed(7)
    q = torch.randn(1, 2, 32, cfg.head_dim, dtype=torch.bfloat16)
    perm = head_perm(cfg.head_dim, cfg.rotary)

    def rotate_half(x):
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    q_rot, q_pass = q[..., : cfg.rotary], q[..., cfg.rotary :]
    want_q = torch.cat(
        [q_rot * want_cos.unsqueeze(1) + rotate_half(q_rot) * want_sin.unsqueeze(1), q_pass],
        dim=-1,
    )
    q_perm = q[..., perm]
    got_q_perm = q_perm * got_cos + rotate_half(q_perm) * got_sin
    inv_perm = [0] * cfg.head_dim
    for new_i, old_i in enumerate(perm):
        inv_perm[old_i] = new_i
    got_q = got_q_perm[..., inv_perm]
    assert torch.equal(got_q.view(torch.int16), want_q.view(torch.int16))


def test_qwen4_partial_mrope_matches_transformers(fake_ttnn):
    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    q4_text = {
        **QWEN35_TEXT,
        "model_type": "qwen4_moe_text",
        "num_experts": 32,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "output_gate_type": "sigmoid",
        "hc_count": 4,
        "hc_lowrank": 32,
        "indexer_budget": 256,
        "ple_layer_ids": [],
    }
    cfg = Qwen4Config(q4_text)
    ref = hf.Qwen4MoeTextRotaryEmbedding(hf.Qwen4MoeTextConfig(**q4_text))
    cos, sin = tables(cfg.head_dim, cfg.rotary, cfg.theta, 256)
    model = SimpleNamespace(
        cfg=cfg,
        device=None,
        rope=SimpleNamespace(cos_rows=cos.bfloat16(), sin_rows=sin.bfloat16()),
        ids=lambda ids: torch.tensor([ids]),
    )
    req = ImagePrompt(torch.zeros(48, 1536, dtype=torch.bfloat16), (1, 6, 8), 5)
    pos, _ = req.positions(32)
    got_cos, got_sin = image_rope(model, pos)
    want_cos, want_sin = ref(torch.zeros(1, 32, cfg.head_dim, dtype=torch.bfloat16), pos[:, None])
    h = cfg.rotary // 2
    assert torch.equal(got_cos[0, 0, :, :h].view(torch.int16), want_cos[0, :, :h].view(torch.int16))
    assert torch.equal(got_sin[0, 0, :, :h].view(torch.int16), want_sin[0, :, :h].view(torch.int16))


@pytest.mark.parametrize(
    "vision_cfg,pack_bfp8", [(QWEN35_VISION_64, False), (QWEN35_VISION_72, True)]
)
def test_qwen35_vision_tower_and_splice_against_transformers(
    fake_ttnn, monkeypatch, vision_cfg, pack_bfp8
):
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    torch.manual_seed(11)
    cfg = {
        "model_type": "qwen3_5",
        "text_config": QWEN35_TEXT,
        "vision_config": vision_cfg,
        **IDS,
    }
    ref = hf.Qwen3_5ForConditionalGeneration(hf.Qwen3_5Config(**cfg)).eval()
    records = {}
    with torch.no_grad():
        for name, param in ref.named_parameters():
            if name.startswith("model.visual.") and name.endswith(".bias"):
                param.normal_(std=0.02)
            if name.startswith("model.visual.") and "norm" in name and name.endswith(".weight"):
                param.normal_(mean=1.0, std=0.05)
            if (
                pack_bfp8
                and name.startswith("model.visual.")
                and name.endswith(
                    (
                        ".attn.qkv.weight",
                        ".attn.proj.weight",
                        "merger.linear_fc1.weight",
                        "merger.linear_fc2.weight",
                    )
                )
            ):
                param.copy_(bfp(param.T.contiguous(), MANTISSA_BITS["bfp8"]).T.bfloat16())
                records[name] = {"format": "bfp8"}
            else:
                param.copy_(param.bfloat16())

    tensors = {k: v.bfloat16() for k, v in ref.state_dict().items()}
    seen_fmts = {}

    def fake_matrix(dev, w, fmt, **kw):
        seen_fmts[tuple(w.shape)] = fmt
        return w.T.contiguous()

    monkeypatch.setattr(ops, "matrix", fake_matrix)
    monkeypatch.setattr(ops, "linear", lambda x, w, *a, **kw: torch.matmul(x, w))
    monkeypatch.setattr(ops, "compute_config", lambda *a, **kw: None)
    monkeypatch.setattr(ops, "sdpa_config", lambda dev: None)

    ex = SimpleNamespace(
        config=cfg,
        text_config=QWEN35_TEXT,
        model_type="qwen3_5_text",
        embed_name="model.language_model.embed_tokens.weight",
        weight_map=tensors,
        records=records if pack_bfp8 else None,
        get=tensors.__getitem__,
    )
    image = ImagePrompt(torch.randn(48, 1536).bfloat16(), (1, 6, 8), 5)
    tokens = [7] * 4 + [200] + [202] * 12 + [201] + [9] * 14
    image.validate(cfg, tokens)

    # Check HF get_rope_index parity
    want_pos, want_delta = ref.model.get_rope_index(
        input_ids=torch.tensor([tokens]),
        mm_token_type_ids=torch.tensor([image.token_types(len(tokens))]),
        image_grid_thw=torch.tensor([image.grid]),
    )
    got_pos, got_delta = image.positions(len(tokens))
    assert torch.equal(got_pos, want_pos[:, 0])
    assert got_delta == want_delta.item()

    # Run HF vision + splice reference
    with torch.inference_mode():
        vis_out = ref.model.visual(image.pixels.float(), grid_thw=torch.tensor([image.grid]))
        want_final = vis_out.pooler_output
        text_emb = ref.model.get_input_embeddings()(torch.tensor([tokens]))
        mask = torch.tensor(image.token_types(len(tokens)), dtype=torch.bool)
        want_spliced = text_emb.clone()
        want_spliced[0, mask] = want_final.to(text_emb.dtype)

    vc = VisionConfig(vision_cfg, QWEN35_TEXT["hidden_size"], require_deepstack=False)
    tower = VisionTower(ex, object(), vc, kernel=False)
    if pack_bfp8:
        assert tower.formats["blocks.0.attn.qkv.weight"] == "bfp8"
        assert tower.formats["merger.linear_fc2.weight"] == "bfp8"
        assert tower.formats["blocks.0.mlp.linear_fc1.weight"] == "bf16"
    final, taps = tower(image)
    assert taps == []
    assert final.shape == (1, 1, 12, 128)
    assert pcc.pcc(final.float().reshape_as(want_final), want_final.float()) >= 0.999

    spliced = splice(
        tensors[ex.embed_name][torch.tensor(tokens)].reshape(1, 1, len(tokens), 128),
        final,
        image.start,
    )
    assert pcc.pcc(spliced[0, 0, mask].float(), want_spliced[0, mask].float()) >= 0.999
    assert torch.equal(
        spliced[0, 0, ~mask].bfloat16().view(torch.int16),
        want_spliced[0, ~mask].bfloat16().view(torch.int16),
    )


def test_qwen35_and_qwen4_position_delta_and_worker_gating(fake_ttnn):
    for cls in (Qwen35, Qwen4Moe):
        m = cls.__new__(cls)
        m.device = None
        m.delta = 0
        cur, idx = m.position(100, device=False)
        assert int(cur.item()) == 100 and int(idx.item()) == 100
        assert cls.position is Qwen3.position
        m.delta = -72
        cur, idx = m.position(100, device=False)
        assert int(cur.item()) == 100 and int(idx.item()) == 28

    worker = serve_worker._Worker(None)
    worker.export = SimpleNamespace(model_type="qwen3_5_text", config=IDS)
    worker.model = SimpleNamespace(max_seq=96, image_inputs=True, vision_cfg=None)
    with pytest.raises(NotImplementedError, match="does not support image"):
        worker._image_prompt([200, 202, 201], str(PNG))
