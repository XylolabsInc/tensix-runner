# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Spark's public fused projections, partial RoPE and windowed KV path on synthetic weights."""

import sys
from contextlib import closing
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from conftest import write_export

from tensix_runner import models, ops
from tensix_runner.bfp import MANTISSA_BITS, bfp, on_grid
from tensix_runner.export import Export, ExportError
from tensix_runner.models.spark2_5 import DEVICE_ROWS, FULL, QKV, SLIDING, Spark2_5, SparkConfig
from tensix_runner.pcc import pcc

BASE = {
    "model_type": "spark2_5",
    "hidden_size": 2560,
    "intermediate_size": 10240,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "num_hidden_layers": 36,
    "vocab_size": 131072,
    "rms_norm_eps": 1e-6,
    "layer_types": [SLIDING, SLIDING, SLIDING, FULL] * 9,
    "sliding_window": 512,
    "hidden_act": "gelu",
    "gate_attn_act_mode": "sigmoid",
    "headwise_attn_output_gate": True,
    "rope_parameters": {
        FULL: {"partial_rotary_factor": 0.25, "rope_theta": 5000000},
        SLIDING: {"partial_rotary_factor": 1.0, "rope_theta": 10000},
    },
    "tie_word_embeddings": True,
    "pad_token_id": 2,
    "max_position_embeddings": 1048576,
}


def test_base_geometry():
    cfg = SparkConfig(BASE)
    assert models.FAMILIES["spark2_5"] == "spark2_5"
    assert cfg.types.count(SLIDING) == 27 and cfg.types.count(FULL) == 9
    assert cfg.rope == {SLIDING: (10000, 256), FULL: (5000000, 64)}
    assert cfg.shapes[QKV] == (6144, 2560)
    assert cfg.shapes["self_attn.out_proj"] == (2560, 4096)
    assert cfg.shapes["self_attn.g_proj"] == (16, 2560)
    assert not cfg.qk_norm and cfg.attention_scale == 1 / 16
    cfg.check_max_seq(1048576)
    with pytest.raises(ValueError, match="max_position_embeddings"):
        cfg.check_max_seq(1048608)


@pytest.mark.parametrize(
    "change",
    [
        {"layer_types": [FULL]},
        {"sliding_window": 0},
        {"hidden_act": "silu"},
        {"gate_attn_act_mode": "tanh"},
        {"headwise_attn_output_gate": False},
        {"attention_bias": True},
        {"num_key_value_heads": 3},
        {"head_dim": 128},
    ],
)
def test_invalid_geometry(change):
    with pytest.raises((ExportError, NotImplementedError)):
        SparkConfig(BASE | change)


def _checkpoint(tmp_path, fmt, adjacent, *, adjacent_tail=False):
    """Round output blocks, then restore the checkpoint's original Q/K row order."""
    rng = torch.Generator().manual_seed(354)
    config = dict(
        BASE,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        layer_types=[SLIDING, FULL],
        vocab_size=128,
    )
    weights, layers = {}, {}

    def draw(rows, cols):
        return (torch.randn((rows, cols), generator=rng) / cols**0.5).bfloat16()

    def quant(w):
        return bfp(w.T.contiguous(), MANTISSA_BITS[fmt]).T.contiguous().bfloat16()

    weights["model.embedding.weight"] = draw(128, 64)
    weights["model.norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
    for i, r in enumerate((256, 64)):
        prefix = f"model.layers.{i}."
        layer = {}
        for name in ("input_layernorm", "post_attention_layernorm"):
            weights[prefix + name + ".weight"] = (1 + draw(1, 64)).flatten()
        weights[prefix + "self_attn.g_proj.weight"] = draw(16, 64)
        for name, dims in (
            (QKV, (6144, 64)),
            ("self_attn.out_proj", (64, 4096)),
            ("mlp.gate_proj", (96, 64)),
            ("mlp.up_proj", (96, 64)),
            ("mlp.down_proj", (64, 96)),
        ):
            w = quant(draw(*dims))
            layer[name] = {"format": fmt, "online": False}
            if name == QKV:
                layer[name]["block_rows"] = DEVICE_ROWS
                if adjacent:
                    qk = w[:5120].view(20, 256, 64)
                    prefix_rows = qk[:, :r].clone()
                    qk[:, : r // 2] = prefix_rows[:, ::2]
                    qk[:, r // 2 : r] = prefix_rows[:, 1::2]
                    if adjacent_tail and r < 256:
                        tail_rows = qk[:, r:].clone()
                        half = (256 - r) // 2
                        qk[:, r : r + half] = tail_rows[:, ::2]
                        qk[:, r + half :] = tail_rows[:, 1::2]
                    assert not on_grid(w, fmt)
            weights[prefix + name + ".weight"] = w
        layers[str(i)] = layer
    root = write_export(tmp_path, weights, layers, config, lm_head_tensor="model.embedding.weight")
    return root, weights


def _reference(weights, ids, *, gate_dtype):
    """Dense PyTorch attention in the stored split-half layout, without a KV cache."""
    x = weights["model.embedding.weight"].float()[ids]
    n = len(ids)
    positions = torch.arange(n)
    for layer, (rotary, theta) in enumerate(((256, 10000), (64, 5000000))):

        def weight(name, layer=layer):
            return weights[f"model.layers.{layer}.{name}.weight"].float()

        h = F.rms_norm(x, (64,), weight("input_layernorm"), 1e-6)
        qkv = F.linear(h, weight("self_attn.q_k_v_proj")).view(n, 24, 256)
        q, k, v = qkv.transpose(0, 1).split((16, 4, 4))
        freq = theta ** (-torch.arange(0, rotary, 2).float() / rotary)
        phase = positions[:, None] * freq
        cos, sin = phase.cos(), phase.sin()

        def rotate(t, rotary=rotary, cos=cos, sin=sin):
            lo, hi = t[..., :rotary].chunk(2, dim=-1)
            return torch.cat((lo * cos - hi * sin, hi * cos + lo * sin, t[..., rotary:]), -1)

        scores = rotate(q) @ rotate(k).repeat_interleave(4, dim=0).mT / 16
        age = positions[:, None] - positions
        allowed = (age >= 0) & (age < (512 if layer == 0 else n))
        attention = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
        out = (attention @ v.repeat_interleave(4, dim=0)).transpose(0, 1)
        # Spark applies sigmoid in FP32 and stores its result at the attention dtype.
        gate = F.linear(h, weight("self_attn.g_proj")).sigmoid().to(gate_dtype).float()
        mixed = (out * gate.unsqueeze(-1)).reshape(n, -1)
        x = x + F.linear(mixed, weight("self_attn.out_proj"))
        h = F.rms_norm(x, (64,), weight("post_attention_layernorm"), 1e-6)
        up = F.linear(h, weight("mlp.up_proj"))
        activated = F.gelu(F.linear(h, weight("mlp.gate_proj")))
        x = x + F.linear(up * activated, weight("mlp.down_proj"))
    final = F.rms_norm(x, (64,), weights["model.norm.weight"].float(), 1e-6)
    return x, F.linear(final, weights["model.embedding.weight"].float()).argmax(-1)


def _host(monkeypatch):
    """CPU primitives for the real loader, rotary tables, paged KV and model entry points."""

    def tensor(x, dtype, **kw):
        if dtype in MANTISSA_BITS:
            assert on_grid(x.T, dtype)
        return x.float() if x.is_floating_point() else x

    def split(x, *, num_heads, num_kv_heads, transpose_k_heads=None, memory_config):
        h = x.reshape(1, x.shape[2], num_heads + 2 * num_kv_heads, -1)
        if transpose_k_heads is False:
            h = h.transpose(1, 2)
        return h.split(
            (num_heads, num_kv_heads, num_kv_heads), dim=1 if transpose_k_heads is False else 2
        )

    def rotate(x, cos, sin, transform=None, *, is_decode_mode):
        assert cos.shape[2] == (1 if is_decode_mode else x.shape[2])
        if transform is not None:
            rotated = (x.reshape(*x.shape[:-1], -1, 32) @ transform).reshape_as(x)
        else:
            a, b = x.chunk(2, dim=-1)
            rotated = torch.cat((-b, a), dim=-1)
        return x * cos + rotated * sin

    def fill(pages, x, table, *, batch_idx):
        n = x.shape[-2] // 32
        pages[table[batch_idx, :n].long()] = x[0].reshape(x.shape[1], n, 32, -1).transpose(0, 1)

    def update(pages, x, *, update_idxs_tensor, page_table):
        block, row = divmod(int(update_idxs_tensor[0]), 32)
        pages[page_table[0, block], :, row] = x[0, 0]

    def attend(q, k, v, *, scale, sliding_window_size=None, cur_pos_tensor=None, **kw):
        if cur_pos_tensor is not None:
            n = int(cur_pos_tensor[0]) + 1
            q = q.transpose(1, 2)
            table = kw["page_table_tensor"][0].long()
            k, v = (z[table].transpose(0, 1).flatten(1, 2)[None, :, :n] for z in (k, v))
        else:
            assert kw["is_causal"]
            n = q.shape[-2]
        ends = torch.arange(n - q.shape[-2], n)[:, None] + 1
        allowed = (torch.arange(n) < ends) & (torch.arange(n) >= ends - (sliding_window_size or n))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, scale=scale, enable_gqa=True)
        return a.transpose(1, 2) if cur_pos_tensor is not None else a

    def reshape(x, shape, padded=None):
        if padded is not None and x.shape[-2] != shape[2]:
            x = x[..., : shape[2], :]
        return x.reshape(shape)

    def gelu(x, *, variant):
        assert variant == "accurate"
        return F.gelu(x)

    t = SimpleNamespace(
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        int32=torch.int32,
        uint32=torch.int32,
        bfloat4_b="bfp4",
        bfloat8_b="bfp8",
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="row",
        DRAM_MEMORY_CONFIG="dram",
        L1_MEMORY_CONFIG="l1",
        GeluVariant=SimpleNamespace(Accurate="accurate"),
        device=SimpleNamespace(get_dram_alignment=lambda: 32),
        BufferType=SimpleNamespace(DRAM="dram"),
        get_memory_view=lambda *_: SimpleNamespace(
            total_bytes_free_per_bank=2**30, largest_contiguous_bytes_free_per_bank=2**30
        ),
        ShardOrientation=SimpleNamespace(ROW_MAJOR="row"),
        ShardStrategy=SimpleNamespace(HEIGHT="height"),
        create_sharded_memory_config=lambda **kw: kw,
        interleaved_to_sharded=lambda x, _: x,
        to_memory_config=lambda x, _: x,
        as_tensor=tensor,
        from_torch=tensor,
        to_device=lambda x, *args, **kw: x,
        to_layout=lambda x, _: x,
        to_torch=lambda x: x,
        clone=torch.clone,
        deallocate=lambda x: None,
        unsqueeze_to_4D=lambda x: x.unsqueeze(0),
        reshape=reshape,
        slice=lambda x, a, b: x[tuple(slice(i, j) for i, j in zip(a, b, strict=True))],
        zeros=lambda shape, **kw: torch.zeros(shape),
        embedding=lambda i, w, **kw: F.embedding(i.long(), w),
        add=torch.add,
        multiply=torch.multiply,
        sigmoid=torch.sigmoid,
        gelu=gelu,
        typecast=lambda x, dtype: x.to(dtype).float(),
        transpose=torch.transpose,
        argmax=torch.argmax,
        transformer=SimpleNamespace(
            scaled_dot_product_attention=attend,
            paged_scaled_dot_product_attention_decode=attend,
        ),
        experimental=SimpleNamespace(
            nlp_create_qkv_heads=split,
            nlp_create_qkv_heads_decode=split,
            nlp_concat_heads=lambda x, **kw: x.transpose(1, 2).flatten(-2).unsqueeze(1),
            nlp_concat_heads_decode=lambda x, **kw: x.flatten(-2).unsqueeze(1),
            rotary_embedding_llama=rotate,
            rotary_embedding_hf=rotate,
            paged_fill_cache=fill,
            paged_update_cache=update,
        ),
    )
    monkeypatch.setitem(sys.modules, "ttnn", t)
    monkeypatch.setattr(ops, "user_grid", lambda *args: (0, 0))
    monkeypatch.setattr(ops, "compute_config", lambda *args: None)
    monkeypatch.setattr(ops, "sdpa_config", lambda *args: None)
    monkeypatch.setattr(ops, "linear", lambda x, w, *args, mc=None: x @ w)
    monkeypatch.setattr(
        ops, "rms_norm", lambda x, w, eps, mc=None: F.rms_norm(x, (x.shape[-1],), w.flatten(), eps)
    )
    return SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=8))


@pytest.mark.parametrize(("fmt", "adjacent"), [("bfp4", True), ("bfp8", True), ("bfp8", False)])
def test_spark_window_and_partial_rope(tmp_path, monkeypatch, fmt, adjacent):
    root, weights = _checkpoint(tmp_path, fmt, adjacent)
    device = _host(monkeypatch)
    ids = torch.randint(128, (515,), generator=torch.Generator().manual_seed(7)).tolist()
    expected, _ = _reference(weights, ids, gate_dtype=torch.float32)
    _, greedy = _reference(weights, ids, gate_dtype=torch.bfloat16)
    with closing(Export(root)) as ex:
        assert ex.embed_name == ex.head_name == "model.embedding.weight"
        model = models.load(ex, device, max_seq=544)
        assert isinstance(model, Spark2_5)
        for i, layer in model.layers.items():
            assert layer.layout[1] is adjacent
            ((_, packed_qkv),) = ex.projection_parts(i, QKV, ex.name(i, QKV))
            assert torch.equal(layer.wqkv.T, packed_qkv.float())
            stored = weights[ex.name(i, QKV)].float()
            assert torch.equal(packed_qkv[5120:], stored[5120:])
            qk = packed_qkv[:5120].reshape(20, 256, 64)
            r = 64 if i else 256
            if adjacent:
                parts = (qk[:, :r:2], qk[:, 1:r:2], qk[:, r:])
            else:
                parts = (
                    qk[:, : r // 2],
                    qk[:, 128 : 128 + r // 2],
                    qk[:, r // 2 : 128],
                    qk[:, 128 + r // 2 :],
                )
            assert torch.equal(torch.cat(parts, dim=1).reshape(-1, 64), stored[:5120])
            assert torch.equal(layer.gate.T, weights[ex.name(i, "self_attn.g_proj")].float())
        prompt = ids[:511]
        pre = model.prefill_layers(model.embed(model.ids(prompt)))[0, 0, :511]
        assert pcc(pre, expected[:511]) > 0.9999
        assert model.prefill(prompt) == greedy[510]
        for pos in range(511, len(ids)):
            if pos == 512:
                # An off-by-one window would include this stale value in the first sliding layer.
                model.layers[0].kv.v[0, :, 0] = 100000.0
            x = model.embed(model.ids([ids[pos]]), rows=1)
            actual = model.decode_layers(x, pos)
            assert pcc(actual, expected[pos]) > 0.9999
            assert model.greedy(actual, 1)[0] == greedy[pos]
        assert model.decode(ids[-1], len(ids) - 1) == greedy[-1]
        all_rows = model.prefill_layers(model.embed(model.ids(ids)))
        assert pcc(all_rows[0, 0, 512:515], expected[512:515]) > 0.9999
        assert model.prefill(ids) == greedy[-1]
        with pytest.raises(ValueError, match="max_seq"):
            model.decode(0, 544)


def test_reject_invalid_qkv_and_oversized_context(tmp_path, monkeypatch):
    root, _ = _checkpoint(tmp_path, "bfp4", True)
    device = _host(monkeypatch)
    with closing(Export(root)) as ex:
        with pytest.raises(ValueError, match="DRAM"):
            models.load(ex, device, max_seq=1048576)
        ex.manifest["layers"]["0"][QKV]["block_rows"] = "unknown"
        with pytest.raises(ExportError, match="block_rows"):
            models.load(ex, device, max_seq=64)
        # With the layout declaration removed, this matrix cannot be packed in native order.
        del ex.manifest["layers"]["0"][QKV]["block_rows"]
        with pytest.raises(ExportError, match="cannot pack exactly"):
            models.load(ex, device, max_seq=64)


def test_spark_adjacent_tail_device_rows(tmp_path, monkeypatch):
    """Real Spark full-attention exports pair both rotated prefix and unrotated tail rows."""
    root, weights = _checkpoint(tmp_path, "bfp8", True, adjacent_tail=True)
    device = _host(monkeypatch)
    ids = torch.randint(128, (64,), generator=torch.Generator().manual_seed(11)).tolist()
    expected, _ = _reference(weights, ids, gate_dtype=torch.float32)
    _, greedy = _reference(weights, ids, gate_dtype=torch.bfloat16)
    with closing(Export(root)) as ex:
        model = models.load(ex, device, max_seq=96)
        assert all(layer.layout[1] is True for layer in model.layers.values())
        pre = model.prefill_layers(model.embed(model.ids(ids)))[0, 0, :64]
        assert pcc(pre, expected) > 0.9999
        assert model.prefill(ids) == greedy[-1]
