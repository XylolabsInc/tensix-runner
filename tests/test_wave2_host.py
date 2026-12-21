# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host unit tests for GLM-4.7-Flash absorbed MLA decode, FLUNG 2-tier top_p, and Qwen3.5 MoE defaults."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensix_runner.models.flung import Flung, top_p_filter
from tensix_runner.models.glm47 import LatentCache, Layer
from tensix_runner.models.glm47_export import rotary_rows
from tensix_runner.models.qwen35_moe import default_formats, default_projection_format


def test_glm47_absorbed_mla_matches_transformers(monkeypatch):
    tr = pytest.importorskip("transformers.models.glm4_moe_lite.modeling_glm4_moe_lite")
    from tests.test_glm47_attention import torch_ops

    t = torch_ops(monkeypatch)
    t.deallocate = lambda x: None
    t.matmul = lambda a, b, **kw: torch.matmul(a, b)

    def paged_flash_mla(
        q,
        k_pages,
        *,
        head_dim_v,
        page_table_tensor,
        cur_pos_tensor,
        is_causal=True,
        scale=1.0,
        **kw,
    ):
        pos = int(cur_pos_tensor[0])
        seq = k_pages.reshape(1, 1, -1, k_pages.shape[-1])[:, :, : pos + 1]
        # q: [1, 1, H, D], seq: [1, 1, S, D] -> scores [1, 1, H, S]
        scores = torch.matmul(q, seq.transpose(-2, -1)) * scale
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, seq[..., :head_dim_v])

    t.transformer.paged_flash_multi_latent_attention_decode = paged_flash_mla

    cfg = tr.Glm4MoeLiteConfig(
        hidden_size=64,
        intermediate_size=96,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=32,
        qk_rope_head_dim=64,
        v_head_dim=96,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6},
        num_hidden_layers=1,
        rms_norm_eps=1e-5,
    )
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(41)
        ref = tr.Glm4MoeLiteDecoderLayer(cfg, 0).eval()
    c = SimpleNamespace(
        heads=2,
        head_dim=96,
        cache_dim=96,
        dim=64,
        content=32,
        rotary=64,
        value=96,
        kv_rank=32,
        eps=1e-5,
    )
    layer = Layer.__new__(Layer)
    layer.cfg = c
    layer.model = SimpleNamespace(
        cfg=c,
        device=None,
        max_seq=64,
        table=torch.tensor([[0, 1]]),
        cache_shard=None,
        rope_shard=None,
        sdpa=None,
    )
    layer.cache = LatentCache(layer.model)
    layer.cache.pages = layer.cache.pages.float()
    attn = ref.self_attn
    layer.attn_norm, layer.mlp_norm = (
        ref.input_layernorm.weight,
        ref.post_attention_layernorm.weight,
    )
    layer.q_norm, layer.kv_norm = attn.q_a_layernorm.weight, attn.kv_a_layernorm.weight
    layer.q_a, layer.kv_b, layer.o_proj = (
        attn.q_a_proj.weight.T,
        attn.kv_b_proj.weight.T,
        attn.o_proj.weight.T,
    )
    kv_b_3d = attn.kv_b_proj.weight.reshape(c.heads, c.content + c.value, c.kv_rank)
    layer.w_uk = kv_b_3d[:, : c.content, :].unsqueeze(0).contiguous()
    layer.w_uv = kv_b_3d[:, c.content :, :].transpose(1, 2).unsqueeze(0).contiguous()
    layer.q_b = attn.q_b_proj.weight[rotary_rows(192, 96, 64)].T
    layer.kv_a = attn.kv_a_proj_with_mqa.weight[rotary_rows(96, 96, 64)].T
    layer.mlp = lambda x, valid, decode: ref.mlp(x)

    reference_rope = tr.Glm4MoeLiteRotaryEmbedding(cfg)
    cos, sin = reference_rope(torch.empty(1, 64, c.dim), torch.arange(64)[None])
    gen = torch.Generator().manual_seed(53)
    for prompt in (31, 7):
        n = prompt + 4
        x = torch.randn(1, n, c.dim, generator=gen)
        rows = F.pad(x[:, :prompt], (0, 0, 0, 32 - prompt)).unsqueeze(0)
        mask = torch.full((n, n), float("-inf")).triu(1)[None, None]
        with torch.no_grad():
            want = ref(x, attention_mask=mask, position_embeddings=(cos[:, :n], sin[:, :n]))
            layer.prefill(rows, cos[:, None, :32], sin[:, None, :32], prompt)
            for p in range(prompt, n):
                row = x[:, None, p : p + 1]
                # Notice absolute=None: trace-safe absorbed MLA never touches host position!
                out = layer.decode(
                    row, cos[:, None, p : p + 1], sin[:, None, p : p + 1], torch.tensor([p])
                )
                torch.testing.assert_close(out[0, 0, 0], want[0, p], atol=1e-5, rtol=1e-4)


def test_flung_two_tier_top_p(monkeypatch):
    import sys

    class FakeTTNN:
        float32 = torch.float32
        bfloat16 = torch.bfloat16

        @staticmethod
        def typecast(x, dt):
            return x.to(dt)

        @staticmethod
        def topk(x, k, dim=-1):
            return torch.topk(x, k, dim=dim)

        @staticmethod
        def slice(x, s, e):
            return x[s[0] : e[0], s[1] : e[1], s[2] : e[2], s[3] : e[3]]

        @staticmethod
        def subtract(a, b):
            return a - b

        @staticmethod
        def exp(x):
            return torch.exp(x)

        @staticmethod
        def sum(x, dim=-1, keepdim=False):
            return x.sum(dim=dim, keepdim=keepdim)

        @staticmethod
        def divide(a, b):
            return a / b

        @staticmethod
        def cumsum(x, dim=-1):
            return torch.cumsum(x, dim=dim)

        @staticmethod
        def min(x, dim=-1, keepdim=False):
            return x.amin(dim=dim, keepdim=keepdim)

        @staticmethod
        def to_torch(x):
            return x

        @staticmethod
        def sort(x, dim=-1, descending=True):
            return torch.sort(x, dim=dim, descending=descending)

        @staticmethod
        def softmax(x, dim=-1, **kw):
            return torch.softmax(x, dim=dim)

        @staticmethod
        def le(a, b):
            return a <= b

        @staticmethod
        def ge(a, b):
            return a >= b

        @staticmethod
        def where(c, a, b):
            return torch.where(c.bool(), a, b)

    monkeypatch.setitem(sys.modules, "ttnn", FakeTTNN)
    from tensix_runner import ops

    monkeypatch.setattr(ops, "compute_config", lambda *a, **kw: None)

    vocab = 4096
    # Case 1: sharp logits -> hits tier 1 (256), sorted_all=False
    sharp = torch.full((1, 1, 4, vocab), -10.0)
    sharp[..., :10] = 5.0
    out1, sorted1 = Flung._top_p_device(sharp, 0.9, candidates=256)
    assert sorted1 is False
    torch.testing.assert_close(out1, top_p_filter(sharp, 0.9))

    # Case 2: medium-diffuse (500 equal top logits -> needs 450 tokens, > 256 and < 2048 -> hits tier 2!)
    med = torch.full((1, 1, 4, vocab), -20.0)
    med[..., :500] = torch.linspace(0.2, 0.0, 500)
    out2, sorted2 = Flung._top_p_device(med, 0.9, candidates=256)
    assert sorted2 is False
    torch.testing.assert_close(out2, top_p_filter(med, 0.9))

    # Case 3: uniform across 4096 -> > 2048 -> falls back to full sort
    flat = torch.linspace(0.05, 0.0, vocab).view(1, 1, 1, vocab).expand(1, 1, 4, vocab).clone()
    out3, sorted3 = Flung._top_p_device(flat, 0.9, candidates=256)
    assert sorted3 is True
    torch.testing.assert_close(out3, top_p_filter(flat, 0.9))


def test_qwen35_moe_default_formats():
    assert default_projection_format("mlp.experts.gate_up_proj") == "bfp4"
    assert default_projection_format("mlp.experts.down_proj") == "bfp4"
    assert default_projection_format("self_attn.q_proj") == "bfp8"
    assert default_projection_format("linear_attn.in_proj_qkv") == "bfp8"
    assert default_projection_format("mlp.shared_expert.gate_proj") == "bfp8"
    assert default_projection_format("mlp.gate") == "bf16"
    assert default_projection_format("mlp.shared_expert_gate") == "bf16"
    tc = {
        "model_type": "qwen3_5_moe_text",
        "hidden_size": 2048,
        "num_hidden_layers": 2,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.25,
            "rope_type": "default",
        },
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
    }
    ex = SimpleNamespace(text_config=tc)
    fmts = default_formats(ex)
    assert fmts[(0, "mlp.experts.gate_up_proj")] == "bfp4"
    assert fmts[(0, "linear_attn.in_proj_qkv")] == "bfp8"
    assert fmts[(0, "mlp.gate")] == "bf16"
    assert fmts[(1, "self_attn.q_proj")] == "bfp8"
    assert fmts[(1, "mlp.experts.down_proj")] == "bfp4"
