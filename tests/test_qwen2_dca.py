# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Exercise the device path against dense pairwise rotary scores on the host."""

import math
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensix_runner import kernels, ops
from tensix_runner.kv import PagedKV
from tensix_runner.models import qwen2
from tensix_runner.models import qwen2_dca as dca

PLAN = dca.DualChunk(96, 32, 96)
MAX_SEQ = 256
Q_HEADS, KV_HEADS, DIM = 4, 2, 32


@pytest.mark.parametrize(
    "patch",
    [
        {"local_size": False},
        {"local_size": 0},
        {"local_size": 33},
        {"local_size": 64},
        {"chunk_size": 128},
        {"original_max_position_embeddings": 96.0},
        {"original_max_position_embeddings": 128},
        {"sparse_attention_config": {}},
    ],
)
def test_dca_invalid_config(patch):
    with pytest.raises(NotImplementedError, match="dual_chunk_attention_config"):
        dca.DualChunk.parse({**vars(PLAN), **patch})


def test_real_dca_boundaries():
    c, s = 262144, 253952
    plan = dca.DualChunk(c, 8192, c)
    key, first, second, third, fourth = plan.indices(1010000)
    assert torch.equal(key[:s], torch.arange(s))
    assert torch.equal(first[:c], torch.arange(c))
    assert torch.equal(second[s:c], key[s:c])
    assert first[c + 1] == c and first[c + 1] - key[0] != c + 1
    assert (first[2 * s], second[2 * s], third[2 * s], key[2 * s]) == (c, s, 0, 0)
    assert (first[-1], second[-1], third[-1], fourth[-1]) == (c, c, c, 1010000 - 3 * s - 1)
    gain = plan.gains(c + 1)
    assert torch.all(gain[:c] == 1)
    assert gain[c] > 1


def _reference(qkv, prompt):
    """Form scores directly from per-pair phase differences, without a grouped representation."""
    n = qkv.shape[0]
    q, k, v = qkv.double().reshape(n, -1, DIM).split([Q_HEADS, KV_HEADS, KV_HEADS], dim=1)
    k = k.repeat_interleave(Q_HEADS // KV_HEADS, dim=1)
    v = v.repeat_interleave(Q_HEADS // KV_HEADS, dim=1)
    positions = torch.arange(n)
    i, j = positions[:, None], positions[None, :]
    distance = torch.where(
        i // 64 == j // 64,
        i - j,
        torch.where(i // 64 == j // 64 + 1, (i % 64 + 64).clamp_max(96), 96) - j % 64,
    )
    phase = distance.unsqueeze(-1) * (1e7 ** (-torch.arange(0, DIM, 2).double() / DIM))
    a, b = q.chunk(2, dim=-1)
    x, y = k.chunk(2, dim=-1)

    def dot(left, right, angle):
        return torch.einsum("ihd,jhd,ijd->hij", left, right, angle)

    score = dot(a, x, phase.cos()) + dot(b, y, phase.cos())
    score += dot(a, y, phase.sin()) - dot(b, x, phase.sin())
    gain = (1 + 0.1 * ((positions + 1).double().clamp_min(prompt) / 96).log()).clamp_min(1)
    score *= gain[:, None] * gain[None, :] / math.sqrt(DIM)
    prob = score.masked_fill(j > i, -torch.inf).softmax(dim=-1)
    return torch.einsum("hij,jhd->ihd", prob, v).reshape(n, -1).float()


def _host_ops(monkeypatch):
    """Host doubles for page writes, rotary and the two stock SDPA calls."""

    def rotate(x, cos, sin, **kw):
        a, b = x.chunk(2, dim=-1)
        return x * cos + torch.cat([-b, a], dim=-1) * sin

    def fill(cache, t, table, batch_idx):
        pages = t.shape[2] // 32
        cache[table[batch_idx, :pages]] = t.reshape(KV_HEADS, pages, 32, DIM).transpose(0, 1)

    def update(cache, t, update_idxs_tensor, page_table):
        page, offset = divmod(int(update_idxs_tensor[0]), 32)
        cache[page_table[0, page], :, offset, :] = t[0, 0]

    def attend(q, k, v, table, positions, scale):
        assert scale == DIM**-0.5
        assert k.shape == v.shape
        assert q.shape[-1] == k.shape[-1]

        def unpage(t):
            x = t[table[0]].transpose(0, 1).reshape(1, KV_HEADS, -1, t.shape[-1])
            return x.repeat_interleave(Q_HEADS // KV_HEADS, dim=1)

        keys, values = unpage(k), unpage(v)
        mask = torch.arange(keys.shape[2]) <= positions[:, None]
        return F.scaled_dot_product_attention(q, keys, values, attn_mask=mask, scale=scale)

    def prefill(q, k, v, table, chunk_start_idx, scale, **kw):
        return attend(q, k, v, table, chunk_start_idx + torch.arange(q.shape[2]), scale)

    def decode(q, k, v, page_table_tensor, cur_pos_tensor, scale, **kw):
        assert q.shape[-1] == 4 * DIM
        assert kw["program_config"].max_cores_per_head_batch == 4
        return attend(q.transpose(1, 2), k, v, page_table_tensor, cur_pos_tensor, scale).transpose(
            1, 2
        )

    ttnn = SimpleNamespace(
        uint32=torch.int32,
        int32=torch.int32,
        bfloat16=torch.bfloat16,
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="rows",
        DRAM_MEMORY_CONFIG="dram",
        L1_MEMORY_CONFIG="l1",
        from_torch=lambda t, **kw: t,
        as_tensor=lambda t, **kw: t,
        embedding=lambda idx, table, **kw: table[idx],
        zeros=lambda shape, **kw: torch.zeros(shape),
        zeros_like=torch.zeros_like,
        slice=lambda t, lo, hi: t[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))],
        transpose=torch.transpose,
        unsqueeze_to_4D=lambda t: t[None],
        multiply=torch.mul,
        interleaved_to_sharded=lambda t, mc: t,
        sharded_to_interleaved=lambda t, mc: t,
        to_memory_config=lambda t, mc: t,
        reshape=lambda t, dims, padded: t.reshape(dims),
        pad=lambda t, pads, value: F.pad(t, pads[-1], value=value),
        concat=torch.cat,
        deallocate=lambda t: None,
        experimental=SimpleNamespace(
            rotary_embedding_hf=rotate,
            paged_fill_cache=fill,
            paged_update_cache=update,
        ),
        transformer=SimpleNamespace(
            chunked_scaled_dot_product_attention=prefill,
            paged_scaled_dot_product_attention_decode=decode,
        ),
    )
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(ops, "compute_config", lambda *args: None)
    monkeypatch.setattr(ops, "sdpa_config", lambda *args, **kw: SimpleNamespace())
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    # A plain paged decode kernel cannot consume the expanded DCA query.
    sink = SimpleNamespace(paged_sdpa_sink_decode=lambda *a, **kw: pytest.fail("plain SDPA"))
    monkeypatch.setitem(sys.modules, "attention", SimpleNamespace(sdpa_sink=sink))

    def split(x, h, kv, decode_memory=None):
        heads = x.reshape(1, -1, h + 2 * kv, DIM).split([h, kv, kv], dim=2)
        if decode_memory is None:
            return [t.transpose(1, 2) for t in heads]
        return heads

    def join(x, decode_heads=None):
        if decode_heads is None:
            x = x.transpose(1, 2)
        return x.reshape(1, 1, -1, Q_HEADS * DIM)

    monkeypatch.setattr(ops, "split_qkv", split)
    monkeypatch.setattr(ops, "join_heads", join)


def _host_model(qkv, *, length=MAX_SEQ):
    model = object.__new__(qwen2.Qwen2)
    model.device = object()
    model.cfg = SimpleNamespace(
        dca=PLAN,
        qk_norm=False,
        theta=1e7,
        heads=Q_HEADS,
        kv_heads=KV_HEADS,
        head_dim=DIM,
        attention_scale=DIM**-0.5,
    )
    model.max_seq = length
    model._dual_chunk = length > PLAN.chunk_size
    model.rope = model._load_rope(None)
    model.decode_configs = lambda n: {"users": n, "heads": 1, "sdpa_out": 2, "rope": 3}
    model.ids = lambda tokens: list(tokens)
    model.greedy = lambda rows, n: rows.view(-1, Q_HEADS * DIM)[:n]

    def embed(ids, rows=None):
        pad = (-len(ids)) % 32 if rows is None else 0
        return F.pad(qkv[ids], (0, 0, 0, pad))[None, None]

    model.embed = embed
    layer = object.__new__(qwen2._DualChunkLayer if model._dual_chunk else qwen2.Qwen2Layer)
    layer.model = model
    layer.local_heads, layer.local_kv_heads = Q_HEADS, KV_HEADS
    layer.kv = PagedKV(model.device, KV_HEADS, DIM, length)
    layer.kv._one = 1
    layer.wqkv = object()
    layer._input_norm = lambda x: x
    layer._project_qkv = lambda x, **kw: x
    layer._rest = lambda x, o, **kw: o
    model.layers = {0: layer}
    return model


@pytest.mark.parametrize("prompt", [60, 96, 147])
def test_dca_prefill_decode_verify(monkeypatch, prompt):
    """Cross the first boundary, clamp, and two more groups with a fixed decode shape."""
    _host_ops(monkeypatch)
    monkeypatch.setattr(dca, "PREFILL_ROWS", 64)
    g = torch.Generator().manual_seed(182)
    qkv = torch.randn(196, (Q_HEADS + 2 * KV_HEADS) * DIM, generator=g)
    model = _host_model(qkv)
    expected = _reference(qkv, prompt)
    prefill = model.prefill(range(prompt))
    torch.testing.assert_close(prefill, expected[prompt - 1], atol=3e-6, rtol=1e-5)
    decoded = []
    for pos in range(prompt, 192):
        cur, idx = model.position(pos, device=False)
        assert cur.shape == (1,) and idx.shape == (6, 1)
        x = model.embed([pos], rows=1)
        decoded.append(model._decode_layers(x, cur, idx).flatten())
    torch.testing.assert_close(torch.stack(decoded), expected[prompt:192], atol=3e-6, rtol=1e-5)
    verify, _ = model.verify(range(192, 196), 192)
    torch.testing.assert_close(verify, expected[192:], atol=3e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="max_seq"):
        model.position(MAX_SEQ)
    with pytest.raises(ValueError, match="max_seq"):
        model.verify(range(2), MAX_SEQ - 1)
    with pytest.raises(ValueError, match="max_seq"):
        model.prefill(range(MAX_SEQ + 1))
    with pytest.raises(ValueError, match="verify"):
        model.verify(range(33), 0)


def test_short_cache_block_prefill_keeps_ordinary_rope(monkeypatch):
    _host_ops(monkeypatch)
    monkeypatch.setattr(dca, "PREFILL_ROWS", 64)
    generator = torch.Generator().manual_seed(536)
    qkv = torch.randn(96, (Q_HEADS + 2 * KV_HEADS) * DIM, generator=generator)
    fast = _host_model(qkv, length=96)
    long = _host_model(qkv)
    assert not fast._dual_chunk and long._dual_chunk
    expected = _reference(qkv, 96)[-1]
    # HfRope explicitly rounds the angles to BF16 before the mocked upload.
    # Its two mathematically equivalent absolute phases need not round alike.
    actual = fast.prefill(range(96))
    assert torch.corrcoef(torch.stack((actual, expected)))[0, 1] > 0.9999
    torch.testing.assert_close(long.prefill(range(96)), expected, atol=3e-6, rtol=1e-5)
