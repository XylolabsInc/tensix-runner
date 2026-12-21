# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare the MLA tensor operations with Transformers using small FP32 host tensors.

The stand-ins cover the device op boundaries, including the paged write and SDPA position mask.
The layer PCC check separately exercises the implementations of those ops on TT-NN.
"""

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensix_runner import ops
from tensix_runner.models.glm47 import LatentCache, LatentRope, Layer, columns
from tensix_runner.models.glm47_export import rotary_rows


def test_columns_with_ttnn_shape(monkeypatch):
    ttnn = pytest.importorskip("ttnn")
    x = SimpleNamespace(shape=ttnn.Shape([1, 20, 32, 256]))
    monkeypatch.setattr(ttnn, "slice", lambda _x, start, end: (start, end))
    assert columns(x, 192, 256) == ([0, 0, 0, 192], [1, 20, 32, 256])


def torch_ops(monkeypatch):
    """TT-NN operations used by MLA expressed on host tensors, keeping cache writes observable."""

    def rotate(x, cos, sin, **kw):
        a, b = x.chunk(2, dim=-1)
        return x * cos + torch.cat([-b, a], dim=-1) * sin

    def fill(cache, row, table, batch_idx):
        cache[table[batch_idx, : row.shape[2] // 32]] = row.reshape(-1, 1, 32, row.shape[-1])

    def update(cache, row, update_idxs_tensor, page_table):
        page, offset = divmod(int(update_idxs_tensor[0]), 32)
        cache[page_table[0, page], 0, offset] = row.flatten()

    def decode(q, k, v, cur_pos_tensor, scale, **kw):
        end = int(cur_pos_tensor[0]) + 1
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k[:, :, :end], v[:, :, :end], scale=scale
        ).transpose(1, 2)

    def join(x, **kw):
        return x.transpose(1, 2).reshape(1, 1, x.shape[2], -1)

    t = SimpleNamespace(
        TILE_LAYOUT=1,
        ROW_MAJOR_LAYOUT=0,
        DRAM_MEMORY_CONFIG=0,
        Shape=tuple,
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        slice=lambda x, lo, hi: x[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))],
        reshape=torch.reshape,
        transpose=torch.transpose,
        add=torch.add,
        exp=torch.exp,
        multiply=torch.mul,
        cos=torch.cos,
        sin=torch.sin,
        typecast=lambda x, dtype: x.to(dtype),
        arange=lambda a, b, s, dtype, device: torch.arange(a, b, s, dtype=dtype),
        zeros=lambda shape, dtype, **kw: torch.zeros(shape, dtype=dtype),
        to_layout=lambda x, layout: x,
        to_memory_config=lambda x, mc: x,
        interleaved_to_sharded=lambda x, mc: x,
        concat=torch.cat,
        repeat=lambda x, s: x.repeat(s),
        experimental=SimpleNamespace(
            rotary_embedding_hf=rotate,
            nlp_concat_heads=join,
            paged_fill_cache=fill,
            paged_update_cache=update,
        ),
        transformer=SimpleNamespace(
            scaled_dot_product_attention_decode=decode,
            scaled_dot_product_attention=lambda q, k, v, is_causal, scale, **kw: (
                F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=scale)
            ),
        ),
    )
    monkeypatch.setitem(sys.modules, "ttnn", t)
    monkeypatch.setattr(ops, "compute_config", lambda *a, **kw: None)
    monkeypatch.setattr(ops, "linear", lambda x, w: x @ w)
    monkeypatch.setattr(ops, "rows", lambda x, n: x[:, :, :n])
    monkeypatch.setattr(ops, "rms_norm", lambda x, w, eps: F.rms_norm(x, (x.shape[-1],), w, eps))
    return t


def test_latent_attention_across_pages_and_new_prompt(monkeypatch):
    tr = pytest.importorskip("transformers.models.glm4_moe_lite.modeling_glm4_moe_lite")
    torch_ops(monkeypatch)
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
        torch.manual_seed(19)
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
    # Keep only the stand-in cache in FP32 so differences isolate the layout and attention math.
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
    layer.q_b = attn.q_b_proj.weight[rotary_rows(192, 96, 64)].T
    layer.kv_a = attn.kv_a_proj_with_mqa.weight[rotary_rows(96, 96, 64)].T
    layer.mlp = lambda x, valid, decode: ref.mlp(x)
    table = LatentRope(None, c.rotary, 64, 1e6)
    reference_rope = tr.Glm4MoeLiteRotaryEmbedding(cfg)
    cos, sin = reference_rope(torch.empty(1, 64, c.dim), torch.arange(64)[None])
    for found, want in ((table.cos_rows, cos), (table.sin_rows, sin)):
        torch.testing.assert_close(found, want[0].bfloat16(), atol=0.00391, rtol=0)
        assert torch.equal(found[0], want[0, 0].bfloat16())

    gen = torch.Generator().manual_seed(29)
    for prompt in (31, 7):
        n = prompt + 3
        x = torch.randn(1, n, c.dim, generator=gen)
        rows = torch.nn.functional.pad(x[:, :prompt], (0, 0, 0, 32 - prompt)).unsqueeze(0)
        mask = torch.full((n, n), float("-inf")).triu(1)[None, None]
        with torch.no_grad():
            want = ref(x, attention_mask=mask, position_embeddings=(cos[:, :n], sin[:, :n]))
            # Use FP32 tables here to catch a swapped half, head, RoPE position or norm epsilon.
            qt, kt, kr = layer.project(rows, cos[:, None, :32], sin[:, None, :32], False)
            normed = ref.input_layernorm(rows)
            latent, _ = attn.kv_a_proj_with_mqa(normed).split((32, 64), dim=-1)
            torch.testing.assert_close(kt, attn.kv_a_layernorm(latent))
            expected_q = (
                attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(normed)))
                .reshape(1, 32, 2, 96)
                .transpose(1, 2)
            )
            torch.testing.assert_close(qt[..., :32], expected_q[..., :32])
            want_k, want_v = attn.expand_kv(kt, kr)
            got_k, got_v = layer.expand(kt, kr)
            torch.testing.assert_close(got_k, want_k)
            torch.testing.assert_close(got_v, want_v)
            out = layer.prefill(rows, cos[:, None, :32], sin[:, None, :32], prompt)
            torch.testing.assert_close(out[0, 0, :prompt], want[0, :prompt], atol=1e-5, rtol=1e-4)
            for p in range(prompt, n):
                row = x[:, None, p : p + 1]
                out = layer.decode(
                    row, cos[:, None, p : p + 1], sin[:, None, p : p + 1], torch.tensor([p]), p
                )
                torch.testing.assert_close(out[0, 0, 0], want[0, p], atol=1e-5, rtol=1e-4)


def test_native_reference_converts_numbered_experts(tmp_path):
    """Compare the streamed PCC reference with the same two blocks in an intact HF model."""
    tr = pytest.importorskip("transformers.models.glm4_moe_lite.modeling_glm4_moe_lite")
    from tensix_runner import pcc

    cfg = tr.Glm4MoeLiteConfig(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_rope_head_dim=16,
        qk_nope_head_dim=16,
        v_head_dim=32,
        n_routed_experts=4,
        moe_intermediate_size=16,
        num_experts_per_tok=2,
    )
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    cfg.save_pretrained(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(404)
        model = tr.Glm4MoeLiteModel(cfg).eval()
    physical = {}
    for name, value in model.state_dict().items():
        if ".experts." in name:
            base, proj = name.rsplit(".", 1)
            for e, expert in enumerate(value):
                suffixes = ("gate", "up") if proj == "gate_up_proj" else ("down",)
                for suffix, m in zip(suffixes, expert.chunk(len(suffixes)), strict=True):
                    physical[f"model.{base}.{e}.{suffix}_proj.weight"] = m
        else:
            physical["model." + name] = value

    def specs(i):
        prefix = f"model.layers.{i}."
        return {
            key[len(prefix) :]: SimpleNamespace(name=key)
            for key in physical
            if key.startswith(prefix)
        }

    ex = SimpleNamespace(
        model_type="glm4_moe_lite",
        root=tmp_path,
        embed_name="model.embed_tokens.weight",
        get=physical.__getitem__,
        glm47=SimpleNamespace(layer=specs),
    )
    ids = [3, 1, 4, 2]
    found = pcc.reference(ex, ids, [0, 1])
    expected = []

    def save(mod, args, output):
        expected.append((args[0][0], output[0]))

    hooks = [block.register_forward_hook(save) for block in model.layers]
    with torch.no_grad():
        model(input_ids=torch.tensor([ids]), use_cache=False)
    for hook in hooks:
        hook.remove()
    for i, (x, y) in enumerate(expected):
        torch.testing.assert_close(found[i][0], x)
        torch.testing.assert_close(found[i][1], y)


def test_single_row_projection_and_residual_keep_bf16_bits(monkeypatch):
    from tensix_runner import kernels

    t = torch_ops(monkeypatch)
    t.L1_MEMORY_CONFIG = object()
    t.get_memory_view = lambda *a: pytest.fail("allocator in decode")
    calls = []
    gen = torch.Generator().manual_seed(61)

    def rand(*shape):
        return torch.randn(shape, generator=gen).bfloat16()

    def norm(x, w, eps, mc=None):
        calls.append(("norm", mc))
        return F.rms_norm(x, (x.shape[-1],), w, eps)

    def linear(x, w, fidelity="hifi4", mc=None, *, residual=None):
        assert fidelity == "hifi4"
        calls.append(("linear", mc, residual is not None))
        y = x @ (w.host if isinstance(w, kernels.Weight) else w)
        return y if residual is None else residual + y

    def add(x, y, *, memory_config=None):
        if memory_config is not None:
            assert x.dtype == y.dtype == torch.bfloat16
            calls.append(("add", memory_config))
        return x + y

    t.add = add
    monkeypatch.setattr(ops, "linear", linear)
    monkeypatch.setattr(ops, "rms_norm", norm)
    layer = object.__new__(Layer)
    layer.cfg = SimpleNamespace(
        heads=2, head_dim=96, content=32, kv_rank=32, cache_dim=96, eps=1e-5
    )
    layer.model = SimpleNamespace(rope_shard=None)
    layer.attn_norm, layer.mlp_norm = rand(64), rand(64)
    layer.q_norm, layer.kv_norm = rand(32), rand(32)
    layer.q_a, layer.q_b, layer.kv_a = rand(64, 32), rand(32, 192), rand(64, 96)
    layer.o_proj = rand(192, 64)
    layer.mlp = lambda h, valid, decode: h * 0.5
    x, o, cos, sin = (rand(1, 1, 1, n) for n in (64, 192, 64, 64))
    expected = (*layer.project(x, cos, sin, True), layer.finish(x, o, 1, True))
    for attr in ("q_a", "kv_a", "o_proj"):
        weight = object.__new__(kernels.Weight)
        weight.host = getattr(layer, attr)
        setattr(layer, attr, weight)
    calls.clear()
    actual = (*layer.project(x, cos, sin, True), layer.finish(x, o, 1, True))
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    l1 = t.L1_MEMORY_CONFIG
    assert calls == [
        ("norm", l1),
        ("linear", l1, False),
        ("norm", l1),
        ("linear", None, False),
        ("linear", l1, False),
        ("norm", None),
        ("linear", l1, True),
        ("norm", l1),
    ]
    # Keep fused residual=x in L1 across both single-chip and row-parallel axes so
    # single-chip fast_linear keeps its FP32 fused residual path and TP4 avoids reduce2.
    monkeypatch.setattr(ops, "can_reduce_add_rmsnorm_fast", lambda *args: False)
    layer.mlp = lambda h, valid, decode: torch.zeros_like(h)
    for axis in ("col", "row"):
        layer.o_proj.mesh_axis = axis
        calls.clear()
        layer.finish(x, o, 1, True)
        assert calls == [("linear", l1, True), ("norm", l1)]
    calls.clear()
    layer.project(x, cos, sin, False)
    assert all(c[1] is None for c in calls)


@pytest.mark.parametrize("chips", [1, 2, 4])
def test_absorbed_decode_matches_join_and_split_on_permuted_pages(monkeypatch, chips):
    """Exercise each local head count, the partial head tile and both sides of a page seam."""
    tt = torch_ops(monkeypatch)
    calls = []
    gen = torch.Generator().manual_seed(291)
    cfg = SimpleNamespace(
        heads=20,
        head_dim=96,
        content=32,
        value=64,
        kv_rank=32,
        cache_dim=96,
        eps=1e-5,
    )
    lh = cfg.heads // chips
    layer = object.__new__(Layer)
    layer.cfg, layer.local_heads = cfg, lh
    table = torch.tensor([[1, 0, 2]])
    layer.model = SimpleNamespace(
        cfg=cfg,
        device=None,
        max_seq=96,
        table=table,
        cache_shard=None,
        rope_shard=None,
        sdpa=object(),
    )
    layer.cache = LatentCache(layer.model)

    def rand(*dims):
        return (torch.randn(dims, generator=gen) / 4).bfloat16()

    layer.attn_norm, layer.q_norm, layer.kv_norm = rand(64), rand(32), rand(32)
    layer.q_a, layer.q_b, layer.kv_a = rand(64, 32), rand(32, lh * 96), rand(64, 96)
    layer.w_uk, layer.w_uv = rand(1, lh, 32, 32), rand(1, lh, 32, 64)
    layer.finish = lambda x, o, *args: o
    pages = layer.cache.pages
    pages.fill_(torch.nan)
    pages[1, 0, :31] = rand(31, cfg.cache_dim)
    expected = pages.clone()

    def config(fidelity):
        assert fidelity == "hifi4"
        return "hifi4"

    monkeypatch.setattr(ops, "compute_config", config)
    tt.get_memory_view = tt.to_torch = lambda *a: pytest.fail("host query during MLA")
    tt.deallocate = lambda x: None
    tt.concat = lambda xs, dim: calls.append("concat") or torch.cat(xs, dim)
    tt.transpose = lambda x, i, j: calls.append("transpose") or x.transpose(i, j).contiguous()
    orig_slice = tt.slice
    tt.slice = lambda *a: calls.append("slice") or orig_slice(*a).contiguous()

    def matmul(x, w, *, compute_kernel_config):
        assert compute_kernel_config == "hifi4"
        return x @ w

    def attention(q, cache, p):
        seq = cache[table[0]].reshape(1, 1, -1, cfg.cache_dim)[:, :, : p + 1]
        return ((q @ seq.transpose(-1, -2)) * cfg.head_dim**-0.5).softmax(-1) @ seq[
            ..., : cfg.kv_rank
        ]

    def mla(q, cache, **kw):
        assert kw["cur_pos_tensor"] is pos and kw["page_table_tensor"] is table
        assert kw["compute_kernel_config"] == "hifi4" and kw["is_causal"]
        assert kw["head_dim_v"] == cfg.kv_rank and kw["scale"] == cfg.head_dim**-0.5
        assert kw["program_config"] is layer.model.sdpa and cache is pages
        a = attention(q, cache, int(pos[0]))
        return F.pad(a, (0, 0, 0, 32 - lh), value=float("nan"))

    tt.matmul = matmul
    tt.transformer.paged_flash_multi_latent_attention_decode = mla
    for p in (31, 32, 33):
        pos = torch.tensor([p], dtype=torch.int32)
        x, cos, sin = [rand(1, 1, 1, 64) for _ in range(3)]
        q, latent, kr = layer.project(x, cos, sin, True)
        expected[table[0, p // 32], 0, p % 32] = torch.cat((latent, kr), 3).flatten()
        content, rotary = q.split((cfg.content, 64), -1)
        projected = (content.transpose(1, 2) @ layer.w_uk).transpose(1, 2)
        a = attention(torch.cat((projected, rotary), 3), expected, p)
        old = (a.transpose(1, 2) @ layer.w_uv).transpose(1, 2).reshape(1, 1, 1, lh * cfg.value)
        calls.clear()
        out = layer.decode(x, cos, sin, pos)
        assert torch.equal(out.view(torch.int16), old.view(torch.int16))
        assert torch.equal(pages.view(torch.int16), expected.view(torch.int16))
        assert calls.count("concat") == 2
        assert calls.count("transpose") == 3
        assert calls.count("slice") == 5
