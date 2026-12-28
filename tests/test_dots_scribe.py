# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""dots.scribe (`qwen3_omni_moe` / `qwen3_omni_moe_text`) text decoder on the host and on a device:
config validation and refusals, nested thinker_config.text_config and per-expert format expansion,
unloaded audio and vision towers, interleaved M-RoPE reduction on text, router math and FP32
reference against transformers' Qwen3MoeForCausalLM (and Qwen3OmniMoeThinkerTextModel where
present), wrong-decoder sensitivity checks, chat_template.json rendering, DRAM planning, and
device layer/route/greedy parity."""

import copy
import json
import math

import pytest
import torch
from conftest import write_export

from tensix_runner import generate, pcc, rope
from tensix_runner.bfp import bfp, on_grid
from tensix_runner.export import EXPERT_DOWN, EXPERT_GU, Export, ExportError
from tensix_runner.models import FAMILIES, check_modes, load
from tensix_runner.models import minicpm5_moe as moe
from tensix_runner.models import qwen3_omni_moe as Q

PUBLISHED_TEXT = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "decoder_sparse_step": 1,
    "eos_token_id": None,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 768,
    "max_position_embeddings": 65536,
    "mlp_only_layers": [],
    "model_type": "qwen3_omni_moe_text",
    "moe_intermediate_size": 768,
    "norm_topk_prob": True,
    "num_attention_heads": 32,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 48,
    "num_key_value_heads": 4,
    "pad_token_id": None,
    "rms_norm_eps": 1e-06,
    "rope_scaling": {
        "interleaved": True,
        "mrope_interleaved": True,
        "mrope_section": [24, 20, 20],
        "rope_type": "default",
        "type": "default",
    },
    "rope_theta": 1000000,
    "router_aux_loss_coef": 0.001,
    "shared_expert_intermediate_size": 0,
    "sliding_window": None,
    "tie_word_embeddings": False,
    "use_cache": True,
    "use_qk_norm": True,
    "use_sliding_window": False,
    "vocab_size": 152064,
}
PUBLISHED = {
    "architectures": ["Qwen3OmniMoeForConditionalGeneration"],
    "assistant_token_id": 77091,
    "dtype": "bfloat16",
    "enable_audio_output": False,
    "im_end_token_id": 151645,
    "im_start_token_id": 151644,
    "model_type": "qwen3_omni_moe",
    "system_token_id": 8948,
    "thinker_config": {
        "audio_config": {
            "d_model": 1280,
            "encoder_attention_heads": 20,
            "encoder_ffn_dim": 5120,
            "encoder_layers": 32,
            "model_type": "qwen3_omni_moe_audio_encoder",
            "num_hidden_layers": 32,
            "num_mel_bins": 128,
            "output_dim": 2048,
            "tie_word_embeddings": True,
        },
        "audio_end_token_id": 151670,
        "audio_start_token_id": 151669,
        "audio_token_id": 151675,
        "dtype": "bfloat16",
        "image_token_id": 151655,
        "model_type": "qwen3_omni_moe_thinker",
        "text_config": PUBLISHED_TEXT,
        "user_token_id": 872,
        "video_token_id": 151656,
        "vision_config": {
            "depth": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "model_type": "qwen3_omni_moe_vision_encoder",
            "num_heads": 16,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "tie_word_embeddings": True,
        },
        "vision_end_token_id": 151653,
        "vision_start_token_id": 151652,
    },
    "user_token_id": 872,
}
TINY = copy.deepcopy(PUBLISHED)
TINY["thinker_config"]["text_config"].update(
    {
        "hidden_size": 64,
        "intermediate_size": 64,
        "moe_intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_hidden_layers": 2,
        "num_experts": 32,
        "num_experts_per_tok": 4,
        "vocab_size": 160,
        "max_position_embeddings": 256,
        "rope_scaling": {
            "interleaved": True,
            "mrope_interleaved": True,
            "mrope_section": [6, 5, 5],
            "rope_type": "default",
            "type": "default",
        },
    }
)


def grid(fmt, out_dim, in_dim, g, scale=0.1):
    """A random [out, in] bf16 matrix on fmt's grid (blocks of 16 outputs of one input)."""
    w = torch.randn(out_dim, in_dim, generator=g) * scale
    if fmt == "bf16":
        return w.to(torch.bfloat16)
    return bfp(w.T.contiguous(), {"bfp4": 3, "bfp8": 7}[fmt]).T.contiguous().to(torch.bfloat16)


def tiny_tensors(config=TINY, seed=17):
    """{name: tensor} and quant4.json's layers of a tiny dots.scribe export, including unloaded
    audio_tower and visual tensors and the published BFP8 attention / BFP4 expert / BF16 router
    and head layout."""
    c = Q.Config(config["thinker_config"]["text_config"])
    g = torch.Generator().manual_seed(seed)
    tensors, layers = {}, {}
    for i in range(c.layers):
        p = f"thinker.model.layers.{i}."
        decl = layers[str(i)] = {}
        for name, shape in Q.layer_shapes(c, i).items():
            if name in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                tensors[p + name] = (1.0 + 0.5 * torch.randn(shape, generator=g)).to(torch.bfloat16)
            elif len(shape) == 1:
                tensors[p + name] = (1.0 + 0.1 * torch.randn(shape, generator=g)).to(torch.bfloat16)
            elif name == "mlp.gate.weight":
                tensors[p + name] = grid(
                    "bf16", *shape, g, scale=0.1
                )  # flat enough that the top-k weights need normalizing
                decl["mlp.gate"] = {"format": "bf16", "online": False}
            elif name.startswith("self_attn."):
                scale = 0.2 if name.endswith("o_proj.weight") else 0.25
                tensors[p + name] = grid("bfp8", *shape, g, scale=scale)
                decl[name.removesuffix(".weight")] = {"format": "bfp8", "online": False}
            else:
                scale = 0.15 if name.endswith("down_proj.weight") else 0.22
                tensors[p + name] = grid("bfp4", *shape, g, scale=scale)
                if not name.startswith("mlp.experts."):
                    decl[name.removesuffix(".weight")] = {"format": "bfp4", "online": False}
        if c.is_sparse(i):
            decl[EXPERT_GU] = {"format": "bfp4", "online": False}
            decl[EXPERT_DOWN] = {"format": "bfp4", "online": False}
    tensors["thinker.model.embed_tokens.weight"] = grid("bf16", c.vocab, c.dim, g, scale=1.0)
    tensors["thinker.model.norm.weight"] = (1.0 + 0.1 * torch.randn(c.dim, generator=g)).to(
        torch.bfloat16
    )
    tensors["thinker.lm_head.weight"] = grid("bf16", c.vocab, c.dim, g, scale=0.2)
    # Unloaded audio and vision tensors (audio_tower shares self_attn.q_proj.weight naming).
    tensors["thinker.audio_tower.layers.0.self_attn.q_proj.weight"] = torch.zeros(
        32, 32, dtype=torch.bfloat16
    )
    tensors["thinker.audio_tower.layers.0.self_attn.q_proj.bias"] = torch.zeros(
        32, dtype=torch.bfloat16
    )
    tensors["thinker.audio_tower.proj2.weight"] = torch.zeros(c.dim, 32, dtype=torch.bfloat16)
    tensors["thinker.visual.blocks.0.attn.qkv.weight"] = torch.zeros(96, 32, dtype=torch.bfloat16)
    return tensors, layers


def write_tiny(root, config=TINY, edit=None):
    tensors, layers = tiny_tensors(config)
    if edit is not None:
        edit(tensors, layers)
    root = write_export(
        root,
        tensors,
        layers,
        config,
        lm_head="bf16",
        lm_head_tensor="thinker.lm_head.weight",
        online_signs=None,
        online_block=0,
    )
    index = root / "model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {}, **json.loads(index.read_text())}))
    return root, tensors


@pytest.fixture
def tiny(tmp_path):
    root, tensors = write_tiny(tmp_path / "tiny")
    return root, Q.Config(TINY["thinker_config"]["text_config"]), tensors


def test_family_and_modes():
    assert FAMILIES["qwen3_omni_moe"] == "qwen3_omni_moe"
    assert FAMILIES["qwen3_omni_moe_text"] == "qwen3_omni_moe"
    for mt in ("qwen3_omni_moe", "qwen3_omni_moe_text"):
        ex = type("Ex", (), {"model_type": mt})()
        check_modes(ex)
        with pytest.raises(NotImplementedError, match="speculative"):
            check_modes(ex, speculative=True)
        with pytest.raises(NotImplementedError, match="trace"):
            check_modes(ex, trace=True)


def test_published_config():
    c = Q.Config(PUBLISHED_TEXT)
    assert (c.dim, c.layers, c.heads, c.kv_heads, c.head_dim, c.qk_norm) == (
        2048,
        48,
        32,
        4,
        128,
        True,
    )
    assert (c.experts, c.k, c.expert, c.dense, c.norm) == (128, 8, 768, 768, True)
    assert (c.theta, c.rope_scaling, c.eps) == (1000000.0, None, 1e-6)
    assert c.sparse == [True] * 48
    assert c.attention_scale == pytest.approx(128**-0.5)


@pytest.mark.parametrize(
    "change, match",
    [
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attention_bias": True}, "attention_bias"),
        ({"mlp_bias": True}, "mlp_bias"),
        ({"o_proj_bias": True}, "o_proj_bias"),
        ({"use_qk_norm": False}, "use_qk_norm"),
        ({"use_sliding_window": True}, "use_sliding_window"),
        ({"sliding_window": 4096}, "sliding_window"),
        ({"shared_expert_intermediate_size": 768}, "shared_expert_intermediate_size"),
        ({"num_shared_experts": 1}, "num_shared_experts"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"router_score_function": "sigmoid"}, "router_score_function"),
        ({"scoring_func": "sigmoid"}, "scoring_func"),
        ({"routed_scaling_factor": 2.0}, "routed_scaling_factor"),
        ({"embedding_multiplier": 2.0}, "embedding_multiplier"),
        ({"residual_multiplier": 0.5}, "residual_multiplier"),
        ({"logits_scaling": 2.0}, "logits_scaling"),
        ({"output_multiplier": 2.0}, "output_multiplier"),
        ({"output_multiplier": True}, "output_multiplier"),
        ({"attention_multiplier": 0.1}, "attention_multiplier"),
        ({"attn_logit_softcapping": 30.0}, "attn_logit_softcapping"),
        ({"final_logit_softcapping": 30.0}, "final_logit_softcapping"),
        ({"output_soft_cap_temp": 30.0}, "output_soft_cap_temp"),
        ({"pruned_heads": {"0": [0]}}, "pruned_heads"),
        ({"layer_types": ["sliding_attention"] * 48}, "layer_types"),
        ({"partial_rotary_factor": 0.5}, "partial_rotary_factor"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "rope_scaling"),
        ({"rope_scaling": {"rope_type": "linear"}}, "rope_type"),
        ({"rope_scaling": {"rope_type": "default", "factor": 2.0}}, "factor"),
        (
            {"rope_scaling": {"mrope_section": [24, 20, 19], "mrope_interleaved": True}},
            "mrope_section",
        ),
        (
            {"rope_scaling": {"mrope_section": [10, 27, 27], "mrope_interleaved": True}},
            "mrope_section",
        ),
        ({"decoder_sparse_step": 0}, "decoder_sparse_step"),
        ({"num_experts_per_tok": 17}, "num_experts_per_tok"),
        ({"moe_intermediate_size": 500}, "moe_intermediate_size"),
        ({"num_experts": 100}, "num_experts"),
        ({"norm_topk_prob": "yes"}, "norm_topk_prob"),
    ],
)
def test_config_refusals(change, match):
    with pytest.raises(NotImplementedError, match=match):
        Q.Config({**PUBLISHED_TEXT, **change})


def test_export_reads_text_decoder_only(tiny):
    root, c, tensors = tiny
    ex = Export(root)
    try:
        assert ex.model_type == "qwen3_omni_moe_text"
        assert ex.prefix == "thinker.model."
        assert not ex.tied
        assert ex.head_name == "thinker.lm_head.weight"
        assert ex.head_format == "bf16"
        assert (0, EXPERT_GU) not in ex.formats and (0, EXPERT_DOWN) not in ex.formats
        assert ex.formats[(0, "self_attn.q_proj")] == "bfp8"
        assert ex.formats[(0, "mlp.gate")] == "bf16"
        assert ex.formats[(1, "mlp.experts.31.down_proj")] == "bfp4"
        assert ex.formats[(1, "mlp.experts.0.gate_proj")] == "bfp4"
        assert ex.formats[(1, "mlp.experts.0.up_proj")] == "bfp4"
        Q.validate(ex, c, [0, 1], head=True)
        names = [name for _, _, _, name in ex.matrices()]
        assert all(name.startswith("thinker.model.layers.") for name in names)
        assert not any("audio_tower" in name or "visual" in name for name in names)
        for layer, proj, fmt, name in ex.matrices():
            for _, w in ex.projection_parts(layer, proj, name):
                assert on_grid(w, fmt), name
        for proj in moe.GLU:
            stacked = moe.stacked(ex, 1, proj, c)
            for e in (0, 13, c.experts - 1):
                assert torch.equal(
                    stacked[0, e],
                    tensors[f"thinker.model.layers.1.mlp.experts.{e}.{proj}.weight"].T,
                )
    finally:
        ex.close()


def test_validation_refusals(tmp_path):
    c = Q.Config(TINY["thinker_config"]["text_config"])

    def missing_q_norm(tensors, layers):
        del tensors["thinker.model.layers.0.self_attn.q_norm.weight"]

    def attn_bias(tensors, layers):
        tensors["thinker.model.layers.0.self_attn.q_proj.bias"] = torch.zeros(
            128, dtype=torch.bfloat16
        )

    def mixed_qkv(tensors, layers):
        layers["0"]["self_attn.k_proj"]["format"] = "bfp4"

    def quantized_router(tensors, layers):
        layers["1"]["mlp.gate"]["format"] = "bfp8"

    def missing_down(tensors, layers):
        del layers["1"][EXPERT_DOWN]

    def unexpected_tensor(tensors, layers):
        tensors["thinker.model.layers.0.mlp.shared_expert.gate_proj.weight"] = torch.zeros(
            64, 64, dtype=torch.bfloat16
        )

    for name, edit, error in (
        ("missing_q_norm", missing_q_norm, ExportError),
        ("attn_bias", attn_bias, NotImplementedError),
        ("mixed_qkv", mixed_qkv, NotImplementedError),
        ("quantized_router", quantized_router, NotImplementedError),
        ("missing_down", missing_down, ExportError),
        ("unexpected_tensor", unexpected_tensor, ExportError),
    ):
        root, _ = write_tiny(tmp_path / name, edit=edit)
        ex = Export(root)
        try:
            with pytest.raises(error):
                Q.validate(ex, c, [0, 1], head=True)
        finally:
            ex.close()


def test_interleaved_mrope_is_plain_for_text():
    """Upstream's interleaved M-RoPE (mrope_section=[24, 20, 20], mrope_interleaved=True) with
    three equal position axes matches plain HF-style RoPE from rope.tables and transformers."""
    qwen3_moe = pytest.importorskip("transformers.models.qwen3_moe.modeling_qwen3_moe")
    dim, theta, sections = 128, 1000000.0, [24, 20, 20]
    rng = torch.Generator().manual_seed(3)
    q = torch.randn(1, 2, 50, dim, generator=rng)
    inv = 1.0 / theta ** (torch.arange(0, dim, 2).float() / dim)
    positions = torch.arange(50).view(1, 1, -1).expand(3, 1, -1)
    freqs = positions[..., None].float() * inv  # [3, 1, 50, 64]
    freqs_t = freqs[0].clone()
    for axis, length in enumerate((sections[1], sections[2]), start=1):
        idx = slice(axis, length * 3, 3)
        freqs_t[..., idx] = freqs[axis, ..., idx]
    emb = torch.cat((freqs_t, freqs_t), dim=-1)
    cos_up, sin_up = emb.cos(), emb.sin()
    half = torch.cat((-q[..., dim // 2 :], q[..., : dim // 2]), -1)
    upstream = q * cos_up[:, None] + half * sin_up[:, None]

    c = Q.Config(PUBLISHED_TEXT)
    cos, sin = rope.tables(c.head_dim, 50, c.theta, c.inv_freq())
    torch.testing.assert_close(q * cos + half * sin, upstream)
    got, _ = qwen3_moe.apply_rotary_pos_emb(q, q, cos[None], sin[None])
    torch.testing.assert_close(got, upstream)


def router_math(logits, k, norm):
    """The device's route() in torch: softmax over all experts, top k (ties to lower id),
    normalized over the chosen weights when norm_topk_prob."""
    probs = torch.nn.functional.softmax(logits.float(), dim=-1)
    order = torch.sort(-logits.float(), dim=-1, stable=True).indices[:, :k]
    chosen = probs.gather(-1, order)
    if norm:
        chosen = chosen / chosen.sum(-1, keepdim=True)
    return order, chosen


@pytest.mark.parametrize("norm", [True, False])
def test_router_math_matches_transformers(norm):
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "Qwen3MoeConfig"):
        pytest.skip("transformers without Qwen3Moe")
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

    tc = TINY["thinker_config"]["text_config"]
    cfg = tf.Qwen3MoeConfig(
        hidden_size=tc["hidden_size"],
        moe_intermediate_size=tc["moe_intermediate_size"],
        num_experts=tc["num_experts"],
        num_experts_per_tok=tc["num_experts_per_tok"],
        norm_topk_prob=norm,
    )
    block = Qwen3MoeSparseMoeBlock(cfg).float().eval()
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        block.gate.weight.copy_(torch.randn(cfg.num_experts, cfg.hidden_size, generator=g))
        x = torch.randn(40, cfg.hidden_size, generator=g)
        res = block.gate(x)
    logits = x @ block.gate.weight.T
    want_ids, want_w = router_math(logits, cfg.num_experts_per_tok, norm)
    if isinstance(res, tuple):
        got_w, got_ids = res[-2], res[-1]
    else:
        probs = torch.nn.functional.softmax(res, dim=-1, dtype=torch.float32)
        got_w, got_ids = torch.topk(probs, cfg.num_experts_per_tok, dim=-1)
        if norm:
            got_w = got_w / got_w.sum(dim=-1, keepdim=True)
    assert torch.equal(got_ids.sort(-1).values, want_ids.sort(-1).values)
    torch.testing.assert_close(
        got_w.gather(-1, got_ids.argsort(-1)), want_w.gather(-1, want_ids.argsort(-1))
    )


@pytest.mark.parametrize("native", [False, True], ids=["qwen3-moe", "omni"])
def test_fused_experts_apply_silu_to_the_first_half(native):
    tf = pytest.importorskip("transformers")
    if native:
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeThinkerTextModel,
        )

        cfg = tf.Qwen3OmniMoeConfig.from_dict(TINY).thinker_config.text_config
        cfg.hidden_size = cfg.moe_intermediate_size = cfg.num_hidden_layers = 1
        cfg.num_attention_heads = cfg.num_key_value_heads = cfg.num_experts_per_tok = 1
        cfg.num_experts = 2
        cfg._attn_implementation = cfg._experts_implementation = "eager"
        block = Qwen3OmniMoeThinkerTextModel(cfg).layers[0].mlp
        if not hasattr(block.experts, "gate_up_proj"):
            pytest.skip("Omni text experts use separate projections in this Transformers version")
    else:
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

        cfg = tf.Qwen3MoeConfig(
            hidden_size=1,
            moe_intermediate_size=1,
            num_experts=2,
            num_experts_per_tok=1,
            norm_topk_prob=True,
        )
        cfg._experts_implementation = "eager"
        block = Qwen3MoeSparseMoeBlock(cfg)

    with torch.no_grad():
        block.gate.weight.copy_(torch.tensor([[1.0], [-1.0]]))
        block.experts.gate_up_proj.copy_(torch.tensor([[[2.0], [-1.0]], [[1.0], [-2.0]]]))
        block.experts.down_proj.fill_(1.0)
        got = block(torch.tensor([[[1.0], [-1.0]]]))
    if isinstance(got, tuple):
        got = got[0]
    # The router selects expert 0 for +1 and expert 1 for -1, each with weight 1.
    expected = torch.tensor([-2 / (1 + math.exp(-2)), -2 / (1 + math.exp(1))])
    torch.testing.assert_close(got.flatten(), expected)


def test_reference_matches_transformers_and_omni_text_model(tiny, monkeypatch):
    """pcc's reference loads the export into Qwen3MoeForCausalLM via transformers' own checkpoint
    converter, truncates on layers=[0], and matches Qwen3OmniMoeThinkerTextModel on text."""
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "Qwen3MoeForCausalLM"):
        pytest.skip("transformers without Qwen3MoeForCausalLM")
    root, c, tensors = tiny
    ex = Export(root)
    try:
        ref = pcc._hf_model(ex, layers=[0])
        assert ref.config.num_hidden_layers == 1
        assert ref.config._attn_implementation == "eager"
        full = pcc._hf_model(ex)
        assert full.config.num_hidden_layers == c.layers
        assert torch.equal(full.lm_head.weight, tensors["thinker.lm_head.weight"].float())
        assert torch.equal(
            full.model.embed_tokens.weight, tensors["thinker.model.embed_tokens.weight"].float()
        )
        assert torch.equal(
            full.model.layers[1].self_attn.q_norm.weight,
            tensors["thinker.model.layers.1.self_attn.q_norm.weight"].float(),
        )
        assert torch.equal(
            full.model.layers[1].mlp.gate.weight,
            tensors["thinker.model.layers.1.mlp.gate.weight"].float(),
        )
        stem = "thinker.model.layers.1.mlp.experts."
        expected = torch.stack(
            [
                torch.cat(
                    (tensors[f"{stem}{i}.gate_proj.weight"], tensors[f"{stem}{i}.up_proj.weight"])
                )
                for i in range(c.experts)
            ]
        ).float()
        assert torch.equal(full.model.layers[1].mlp.experts.gate_up_proj, expected)
        with monkeypatch.context() as patch:
            image = c.vocab - 1
            patch.setitem(ex.config["thinker_config"], "image_token_id", image)
            with pytest.raises(ValueError, match=f"image_token_id={image}"):
                full(input_ids=torch.tensor([[7, image]]))
        tokens = list(range(1, 13))
        rec = pcc.reference(ex, tokens, [0, 1])
        assert [rec[i][1].shape for i in range(2)] == [(len(tokens), c.dim)] * 2
        routes = pcc.route_reference(ex, tokens, [0, 1])
        assert all(len(ids) == len(tokens) and len(ids[0]) == c.k for _, ids in routes.values())
        greedy, logits = pcc.greedy_reference(ex, tokens, 3)
        for step, row in enumerate(logits):
            with torch.inference_mode():
                direct = full(torch.tensor([tokens + greedy[:step]]), use_cache=False)
            torch.testing.assert_close(row, direct.logits[0, -1].double(), rtol=2e-4, atol=2e-5)
        if hasattr(tf, "Qwen3OmniMoeConfig"):
            from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
                Qwen3OmniMoeThinkerTextModel,
            )

            omni_cfg = tf.Qwen3OmniMoeConfig.from_dict(TINY).thinker_config.text_config
            omni_cfg._attn_implementation = "eager"
            omni_cfg._experts_implementation = "eager"
            omni = Qwen3OmniMoeThinkerTextModel(omni_cfg).float().eval()
            if omni.state_dict().keys() == full.model.state_dict().keys():
                omni.load_state_dict(full.model.state_dict(), strict=True)
            else:
                raw = {
                    "embed_tokens.weight": tensors["thinker.model.embed_tokens.weight"].float(),
                    "norm.weight": tensors["thinker.model.norm.weight"].float(),
                }
                for i in range(c.layers):
                    for name in Q.layer_shapes(c, i):
                        raw[f"layers.{i}.{name}"] = tensors[
                            f"thinker.model.layers.{i}.{name}"
                        ].float()
                omni.load_state_dict(raw, strict=True)
            with torch.inference_mode():
                ids = torch.tensor([tokens])
                got = omni(input_ids=ids, use_cache=False).last_hidden_state
                want = full.model(input_ids=ids, use_cache=False).last_hidden_state
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    finally:
        ex.close()


def test_the_bar_notices_a_wrong_decoder(tiny, tmp_path):
    """The synthetic weights must make every branch, gate/up order and scale matter: a skipped
    layer, a skipped attention or MoE branch, swapped gate/up projections and wrong scales each
    fall below the 0.99 bar."""
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "Qwen3MoeForCausalLM"):
        pytest.skip("transformers without Qwen3MoeForCausalLM")
    root, c, _ = tiny
    tokens = list(range(1, 41))
    ex = Export(root)
    try:
        right = pcc.reference(ex, tokens, [0, 1])
        for x, y, _ in right.values():
            assert pcc.pcc(x, y) < 0.95
        for change in ({"norm_topk_prob": False}, {"rope_theta": 100.0}):
            wrong = pcc.reference(ex, tokens, [0, 1], change)
            assert pcc.pcc(wrong[1][1], right[1][1]) < 0.99, change
    finally:
        ex.close()

    def skip_attn(tensors, _layers):
        tensors["thinker.model.layers.1.self_attn.o_proj.weight"].zero_()

    def skip_moe(tensors, _layers):
        for e in range(c.experts):
            tensors[f"thinker.model.layers.1.mlp.experts.{e}.down_proj.weight"].zero_()

    def swap_gate_up(tensors, _layers):
        for e in range(c.experts):
            gk = f"thinker.model.layers.1.mlp.experts.{e}.gate_proj.weight"
            uk = f"thinker.model.layers.1.mlp.experts.{e}.up_proj.weight"
            tensors[gk], tensors[uk] = tensors[uk], tensors[gk]

    for tag, edit in (
        ("skip_attn", skip_attn),
        ("skip_moe", skip_moe),
        ("swap_gate_up", swap_gate_up),
    ):
        bad_root, _ = write_tiny(tmp_path / tag, edit=edit)
        bad_ex = Export(bad_root)
        try:
            wrong = pcc.reference(bad_ex, tokens, [0, 1])
            assert pcc.pcc(wrong[1][1], right[1][1]) < 0.99, tag
        finally:
            bad_ex.close()


def test_chat_template_and_stop_ids(tiny):
    root, _, _ = tiny
    template = (
        "{%- for message in messages -%}"
        "{%- if message.role == 'user' -%}"
        "{{- '<|im_start|>user\\n' + message.content + '<|im_end|>\\n' -}}"
        "{%- endif -%}{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "{{- '<|im_start|>assistant\\n' -}}"
        "{%- if enable_thinking is defined and enable_thinking is false -%}"
        "{{- '<think>\\n\\n</think>\\n\\n' -}}"
        "{%- endif -%}{%- endif -%}"
    )
    (root / "chat_template.json").write_text(json.dumps({"chat_template": template}))
    (root / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": None, "eos_token": "<|im_end|>"})
    )
    ex = Export(root)
    try:
        no_think = generate.chat_prompt(ex, [{"role": "user", "content": "hello"}], thinking=False)
        assert no_think == (
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        think = generate.chat_prompt(ex, [{"role": "user", "content": "hello"}], thinking=True)
        assert think == "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
        assert generate.stop_ids(ex) == {151645}
    finally:
        ex.close()


def published_recipe(layer, proj):
    """The formats of dots.scribe's bfp4-packed export."""
    if layer is None or proj == "mlp.gate":
        return "bf16"
    if proj.startswith("self_attn."):
        return "bfp8"
    return "bfp4"


def test_published_model_fits_one_32_gib_chip():
    c = Q.Config(PUBLISHED_TEXT)
    need, card, fits = Q.card_budget(c, published_recipe, 4096, 32 * 2**30)
    assert fits, (need, card)
    resident, peak, _ = Q.dram_plan(c, published_recipe, range(c.layers), True, 4096, 8)
    assert 16.0 * 2**30 < resident * 8 < 20.0 * 2**30
    assert peak * 8 < 2 * 2**30 and need > resident * 8
    longer = Q.dram_plan(c, published_recipe, [0], False, 8192, 8)[0]
    assert longer > Q.dram_plan(c, published_recipe, [0], False, 4096, 8)[0]


@pytest.mark.device
@pytest.mark.parametrize("norm", [True, False])
def test_device_route_matches_transformers(device, norm):
    ttnn = pytest.importorskip("ttnn")
    c = Q.Config({**TINY["thinker_config"]["text_config"], "norm_topk_prob": norm})
    g = torch.Generator().manual_seed(9)
    logits = torch.randn(32, c.experts, generator=g) * 0.5
    want_ids, want_w = router_math(logits, c.k, norm)
    rows = ttnn.from_torch(
        logits.reshape(1, 1, 32, c.experts),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    ids, w = Q.route(rows, c)
    got_ids = ttnn.to_torch(ttnn.typecast(ids, ttnn.uint32)).reshape(-1, c.k)[:32].long()
    got_w = ttnn.to_torch(w).reshape(-1, c.k)[:32].float()
    assert torch.equal(got_ids.sort(-1).values, want_ids.sort(-1).values)
    torch.testing.assert_close(
        got_w.gather(-1, got_ids.argsort(-1)),
        want_w.gather(-1, want_ids.argsort(-1)),
        rtol=2e-3,
        atol=1e-4,
    )


@pytest.mark.device
def test_device_layers_and_routes_match_reference(tiny, device):
    """Both sparse layers at PCC 0.99 against Qwen3MoeForCausalLM: a 32-row prefill and two
    decode steps, and every token's chosen experts."""
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "Qwen3MoeForCausalLM"):
        pytest.skip("transformers without Qwen3MoeForCausalLM")
    root, c, _ = tiny
    ex = Export(root)
    try:
        model = load(ex, device, max_seq=64, layers=[0, 1], head=False)
        tokens = [(7 * t + 3) % c.vocab for t in range(34)]
        res = pcc.check_layers(model, tokens, 32, [0, 1], log=print)
        assert res and all(r >= 0.99 for r, _ in res.values()), res
        routes = pcc.check_routes(model, tokens, 32, [0, 1], log=print)
        assert all(same == n for same, n, _ in routes.values()), routes
    finally:
        ex.close()


@pytest.mark.device
def test_device_logits_and_greedy_match_reference(tiny, device):
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "Qwen3MoeForCausalLM"):
        pytest.skip("transformers without Qwen3MoeForCausalLM")
    import ttnn

    root, c, _ = tiny
    ex = Export(root)
    try:
        tokens = [5, 9, 17, 23, 40, 61]
        model = load(ex, device, max_seq=64)
        want, rows = pcc.greedy_reference(ex, tokens, 4)
        h = model._norm_final(model.prefill_layers(model.embed(model.ids(tokens))))
        got = ttnn.to_torch(model.logits(h)).float().reshape(-1, c.vocab)[: len(tokens)]
        hidden = ttnn.to_torch(h).float().reshape(-1, c.dim)[: len(tokens)]
        expected = hidden @ ex.get(ex.head_name).float().T
        torch.testing.assert_close(got, expected, rtol=0.02, atol=0.01)
        with torch.inference_mode():
            full = pcc._hf_model(ex)(torch.tensor([tokens]), use_cache=False).logits[0]
        assert min(pcc.pcc(a, b) for a, b in zip(got, full, strict=True)) >= 0.999
        ids = [model.prefill(tokens)]
        for k in range(3):
            ids.append(model.decode(want[k], len(tokens) + k))
        _, _, wrong = pcc.compare_greedy(ids, want, rows)
        assert not wrong, (ids, want)
    finally:
        ex.close()


@pytest.mark.device
def test_device_refusals(tiny, device, monkeypatch):
    from tensix_runner import kernels

    root, _, _ = tiny
    ex = Export(root)
    try:
        with pytest.raises(NotImplementedError, match="trace"):
            Q.Qwen3OmniMoe(ex, device, max_seq=64, trace=True)
        with pytest.raises(ValueError):
            Q.Qwen3OmniMoe(ex, device, max_seq=512)
        monkeypatch.setattr(kernels, "enabled", lambda: True)
        with pytest.raises(NotImplementedError, match="kernels"):
            Q.Qwen3OmniMoe(ex, device, max_seq=64)
    finally:
        ex.close()
