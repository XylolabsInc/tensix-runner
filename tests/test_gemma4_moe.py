# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Gemma 4's parallel feed-forward branches, expert layouts, FP32 routing and one-chip capacity.
Small indexed checkpoints use different experts, gate/up halves and learned RMSNorm weights."""

import json
import math
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F
from conftest import write_export

from tensix_runner import kernels, ops
from tensix_runner.bfp import bfp, on_grid
from tensix_runner.cli import main
from tensix_runner.export import Export, ExportError
from tensix_runner.models import gemma4_memory as memory
from tensix_runner.models import gemma4_moe as moe
from tensix_runner.models.gemma4 import FULL, SLIDING, Config, Gemma4, Gemma4Layer, validate_weights

TEXT = {
    "model_type": "gemma4_text",
    "hidden_size": 64,
    "intermediate_size": 96,
    "moe_intermediate_size": 32,
    "num_experts": 4,
    "top_k_experts": 2,
    "enable_moe_block": True,
    "num_hidden_layers": 2,
    "layer_types": [SLIDING, FULL],
    "head_dim": 32,
    "global_head_dim": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_global_key_value_heads": 1,
    "attention_k_eq_v": True,
    "vocab_size": 128,
    "rms_norm_eps": 1e-6,
    "sliding_window": 64,
    "rope_parameters": {
        SLIDING: {"rope_theta": 10000},
        FULL: {"rope_type": "proportional", "rope_theta": 1000000, "partial_rotary_factor": 0.25},
    },
}


def make_export(root, fmt="bfp4", tied=True, tc=None):
    tc = {**TEXT, **(tc or {})}
    c = Config(tc)
    prefix = "model.language_model."
    gen = torch.Generator().manual_seed(61)

    def matrix(outs, ins):
        # Scale by input channel. Changing the exponent axis destroys small values.
        t = torch.randn(ins, outs, generator=gen) * (2.0 ** (torch.arange(ins)[:, None] % 4 - 4))
        return bfp(t, {"bfp4": 3, "bfp8": 7}[fmt]).T.contiguous().bfloat16()

    def norm(width):
        return (torch.rand(width, generator=gen) + 0.5).bfloat16()

    h, i, e = c.dim, c.expert_dim, c.experts
    embed = prefix + "embed_tokens.weight"
    tensors = {
        embed: matrix(c.vocab, h),
        "lm_head.weight": matrix(c.vocab, h),
        prefix + "norm.weight": norm(h),
    }
    manifest = {}
    for layer, kind in enumerate(c.types):
        p = f"{prefix}layers.{layer}."
        hd = c.head_dim_of(kind)
        q, kv = c.heads * hd, c.kv_heads_of(kind) * hd
        shapes = {
            "self_attn.q_proj": (q, h),
            "self_attn.k_proj": (kv, h),
            "self_attn.o_proj": (h, q),
            "mlp.gate_proj": (c.intermediate, h),
            "mlp.up_proj": (c.intermediate, h),
            "mlp.down_proj": (h, c.intermediate),
        }
        if kind == SLIDING:
            shapes["self_attn.v_proj"] = (kv, h)
        formats = {name: fmt for name in shapes}
        for name, shape in shapes.items():
            tensors[p + name + ".weight"] = matrix(*shape)
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            *moe.BRANCH_NORMS,
        ):
            tensors[p + name + ".weight"] = norm(h)
        for name in ("q_norm", "k_norm"):
            tensors[p + "self_attn." + name + ".weight"] = norm(hd)
        tensors[p + "layer_scalar"] = torch.tensor([0.75], dtype=torch.bfloat16)
        tensors[p + moe.GU] = torch.stack([matrix(2 * i, h) for _ in range(e)])
        tensors[p + moe.DOWN] = torch.stack([matrix(h, i) for _ in range(e)])
        tensors[p + "router.proj.weight"] = torch.randn(e, h, generator=gen).bfloat16()
        tensors[p + "router.scale"] = norm(h)
        tensors[p + "router.per_expert_scale"] = torch.ones(e, dtype=torch.bfloat16)
        formats.update(
            {
                moe.GU: fmt,
                moe.DOWN: fmt,
                "router.proj": "bf16",
                "router.per_expert_scale": {
                    "format": "bf16",
                    "written_as": 1.0,
                    "original": [2 + e / 8 for e in range(e)],
                    "folded_into": moe.DOWN,
                },
            }
        )
        manifest[str(layer)] = formats
    cfg = {"model_type": "gemma4", "text_config": tc, "tie_word_embeddings": True}
    return Export(
        write_export(root, tensors, manifest, cfg, **({"lm_head_tensor": embed} if tied else {}))
    )


@pytest.mark.parametrize("fmt,tied", [("bfp4", True), ("bfp8", False)])
def test_indexed_banks(tmp_path, fmt, tied, monkeypatch):
    ex = make_export(tmp_path, fmt, tied)
    c = Config(ex.text_config)
    assert ex.head_name == (ex.embed_name if tied else "lm_head.weight")
    assert ex.prefix == "model.language_model."
    assert all(proj not in moe.ROUTER_VECTORS for _, proj, _, _ in ex.matrices())
    read = ex.get

    def get(name):
        assert "layers.0." not in name and ".experts." not in name
        return read(name)

    monkeypatch.setattr(ex, "get", get)
    validate_weights(ex, c, [1], head=False)
    parts = ex.part(ex.name(1, moe.GU))
    for up_first in (True, False):
        bank = moe._bank(ex, 1, moe.GU, c, up_first=up_first)
        for e in range(c.experts):
            gate, up = parts[e, :, :].chunk(2)
            first, second = (up, gate) if up_first else (gate, up)
            assert torch.equal(bank[e], torch.cat([first.T, second.T], dim=1))
            assert on_grid(gate, fmt) and not on_grid(gate.T, fmt)
            if fmt == "bfp8":
                assert not on_grid(gate, "bfp4")
    down = moe._bank(ex, 1, moe.DOWN, c, up_first=False)
    for e in range(c.experts):
        assert torch.equal(down[e], ex.part(ex.name(1, moe.DOWN))[e, :, :].T)


def test_check_visits_every_expert_and_selected_layer(tmp_path, capsys, monkeypatch):
    from safetensors.torch import load_file, save_file

    # Keep the CLI's selection of kernels from the environment local to this test.
    monkeypatch.setattr(kernels, "_STATE", {"dr": None, "path": None})
    ex = make_export(tmp_path)
    assert main(["check", str(tmp_path), "--host", "--layers", "1"]) == 0
    assert "20 of 20 matrices exact" in capsys.readouterr().out
    name = ex.name(1, moe.GU)
    shard = tmp_path / ex.weight_map[name]
    ex.close()
    tensors = load_file(shard)
    tensors[name][-1, -1, 0] = 0.001
    save_file(tensors, shard)
    assert main(["check", str(tmp_path), "--host", "--layers", "0"]) == 0
    assert main(["check", str(tmp_path), "--host", "--layers", "1"]) == 1
    assert "MOVED layer 1 expert 3 up (bfp4)" in capsys.readouterr().out


@pytest.mark.parametrize(
    "overrides",
    [
        {"layer_types": ["other", FULL]},
        {"rope_parameters": {**TEXT["rope_parameters"], FULL: {"rope_type": "other"}}},
        {"moe_intermediate_size": 33},
        {"hidden_size": 0},
        {"top_k_experts": 0},
        {"top_k_experts": 5},
        {"num_kv_shared_layers": 1},
        {"hidden_size_per_layer_input": 32},
        {"use_double_wide_mlp": True},
        {"router_kind": "sigmoid"},
        {"norm_topk_prob": False},
        {"router_bias": True},
        {"expert_bias": True},
    ],
)
def test_refused_topologies(overrides):
    with pytest.raises(NotImplementedError):
        Config({**TEXT, **overrides})


@pytest.mark.parametrize(
    "change,error",
    [
        ("format", NotImplementedError),
        ("shape", NotImplementedError),
        ("missing", ExportError),
        ("ambiguous", ExportError),
        ("wrong fold", ExportError),
        ("original length", ExportError),
        ("stored scale", ExportError),
        ("unfolded scale", NotImplementedError),
        ("online", ExportError),
    ],
)
def test_metadata_refusals_before_device_allocation(tmp_path, change, error, monkeypatch):
    from safetensors.torch import load_file, save_file

    from tensix_runner.models import load

    ex = make_export(tmp_path)
    manifest = ex.manifest
    entries = manifest["layers"]["1"]
    if change == "format":
        entries[moe.GU] = "bf16"
    elif change == "missing":
        del ex.weight_map[ex.name(1, moe.DOWN)]
    elif change == "ambiguous":
        name = ex.name(0, moe.DOWN)
        ex.weight_map["second." + name] = ex.weight_map[name]
    elif change == "wrong fold":
        entries["router.per_expert_scale"]["folded_into"] = moe.GU
    elif change == "original length":
        entries["router.per_expert_scale"]["original"] = []
    elif change == "online":
        entries[moe.GU] = {"format": "bfp4", "online": True}
    else:
        name = ex.name(1, moe.GU if change == "shape" else "router.per_expert_scale")
        shard = tmp_path / ex.weight_map[name]
        ts = load_file(shard)
        if change == "shape":
            ts[name] = ts[name][:-1]
        else:
            ts[name][-1] = 0.5
            if change == "unfolded scale":
                entries["router.per_expert_scale"] = "bf16"
        save_file(ts, shard)
    (tmp_path / "quant4.json").write_text(json.dumps(manifest))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": ex.weight_map})
    )
    device_ops = MagicMock()
    monkeypatch.setitem(sys.modules, "ttnn", device_ops)
    with pytest.raises(error):
        load(Export(tmp_path), None, layers=[1], head=False, max_seq=32)
    device_ops.as_tensor.assert_not_called()


def test_literal_and_module_names_resolve_to_the_same_index(tmp_path):
    ex = make_export(tmp_path)
    entries = ex.manifest["layers"]["0"]
    entries["self_attn.q_proj.weight"] = entries.pop("self_attn.q_proj")
    (tmp_path / "quant4.json").write_text(json.dumps(ex.manifest))
    ex = Export(tmp_path)
    assert ex.name(0, "self_attn.q_proj") == ex.name(0, "self_attn.q_proj.weight")
    candidate = ex.name(0, moe.DOWN)
    assert ex.name(0, moe.DOWN + ".weight") == candidate
    ex.weight_map[candidate + ".weight"] = ex.weight_map[candidate]
    for name in (moe.DOWN, moe.DOWN + ".weight"):
        with pytest.raises(ExportError, match="expected one tensor"):
            ex.name(0, name)


@pytest.fixture
def torch_ops(monkeypatch):
    """Run the runner's device schedule on logical torch tensors, including indexed matmul."""
    t = MagicMock()
    t.bfloat16, t.float32, t.uint16, t.uint32 = (
        torch.bfloat16,
        torch.float32,
        torch.uint16,
        torch.uint32,
    )
    t.bfloat4_b = t.bfloat8_b = torch.bfloat16
    t.add.side_effect = torch.add
    t.multiply.side_effect = torch.mul
    t.reshape.side_effect = lambda x, shape, *args: x.reshape(shape)
    t.typecast.side_effect = lambda x, d: x.to(d)
    t.slice.side_effect = lambda x, starts, ends: x[
        tuple(slice(a, b) for a, b in zip(starts, ends, strict=True))
    ]
    t.concat.side_effect = lambda xs, dim, **kw: torch.cat(xs, dim)
    t.sum.side_effect = lambda x, dim, keepdim: x.sum(dim, keepdim)
    t.softmax.side_effect = lambda x, dim, **kw: x.softmax(dim)
    t.topk.side_effect = lambda x, k, dim, largest, sorted, stable: tuple(
        v[..., :k] for v in torch.sort(x, dim=dim, descending=largest, stable=stable)
    )
    t.fill_implicit_tile_padding.side_effect = lambda x, value: x
    t.to_layout.side_effect = lambda x, layout: x

    def as_tensor(x, *, dtype, layout, device, memory_config):
        assert memory_config == t.DRAM_MEMORY_CONFIG
        return x.to(dtype)

    t.as_tensor.side_effect = as_tensor
    t.zeros.side_effect = lambda shape, dtype, **kw: torch.zeros(shape, dtype=dtype)
    t.gelu.side_effect = lambda x, variant: F.gelu(x, approximate="tanh")
    t.gt.side_effect = torch.gt
    t.where.side_effect = torch.where
    t.maximum.side_effect = torch.maximum
    t.tanh.side_effect = torch.tanh
    t.matmul.side_effect = lambda x, w, transpose_b, **kw: (
        x.float() @ (w.T if transpose_b else w).float()
    )
    t.linear.side_effect = lambda x, w, **kw: x.float() @ w.float()

    def sparse(x, w, indices, is_input_a_sparse, is_input_b_sparse, **kw):
        assert is_input_b_sparse and indices.dtype == torch.uint16 and "nnz" not in kw
        chosen = w[0, indices.long().flatten()].float()
        assert x.shape[1] == (len(chosen) if is_input_a_sparse else 1)
        return (x.float() @ chosen).unsqueeze(0)

    t.sparse_matmul.side_effect = sparse
    monkeypatch.setitem(sys.modules, "ttnn", t)
    monkeypatch.setattr(ops, "matrix", lambda dev, w, fmt: w.T.contiguous())
    monkeypatch.setattr(ops, "linear", lambda x, w, *args: x.float() @ w.float())
    monkeypatch.setattr(ops, "bf16_matmul", lambda dev: False)
    monkeypatch.setattr(ops, "compute_config", lambda *args, **kw: None)
    monkeypatch.setattr(ops, "norm_weight", lambda dev, w: w)
    monkeypatch.setattr(
        ops,
        "rms_norm",
        lambda x, w, eps: F.rms_norm(
            x.float(), (x.shape[-1],), w.float() if w is not None else None, eps
        ),
    )
    return t


def reference_branch(ex, c, layer, x, o):
    """Direct FP32 computation from the stored matrices, including the full-E router softmax."""

    def w(n):
        return ex.get(ex.name(layer, n)).float()

    def norm(x, name):
        return x * (x.square().mean(-1, keepdim=True) + c.eps).rsqrt() * w(name)

    r = x + norm(o @ w("self_attn.o_proj").T, "post_attention_layernorm")
    dense = norm(r, "pre_feedforward_layernorm")
    dense = F.gelu(dense @ w("mlp.gate_proj").T, approximate="tanh") * (dense @ w("mlp.up_proj").T)
    dense = norm(dense @ w("mlp.down_proj").T, "post_feedforward_layernorm_1")
    scores = (
        r
        * (r.square().mean(-1, keepdim=True) + c.eps).rsqrt()
        * w("router.scale")
        / math.sqrt(c.dim)
    )
    prob = (scores @ w("router.proj").T).softmax(-1)
    ids = prob.argsort(dim=-1, descending=True, stable=True)[..., : c.top_k]
    prob = prob.gather(-1, ids)
    prob = prob / prob.sum(-1, keepdim=True)
    z = norm(r, "pre_feedforward_layernorm_2")
    banks, down = w(moe.GU), w(moe.DOWN)
    routed = torch.zeros_like(z)
    for row, choices in enumerate(ids.reshape(-1, c.top_k)):
        for slot, e in enumerate(choices):
            g, u = (z[0, 0, row] @ banks[e].T).chunk(2)
            routed[0, 0, row] += prob[0, 0, row, slot] * (
                (F.gelu(g, approximate="tanh") * u) @ down[e].T
            )
    branches = dense + norm(routed, "post_feedforward_layernorm_2")
    return (r + norm(branches, "post_feedforward_layernorm")) * w("layer_scalar")


@pytest.mark.parametrize("rows", [1, 2, 32, 33])
def test_routed_feedforward_against_float(tmp_path, torch_ops, rows):
    ex = make_export(tmp_path, "bfp8")
    c = Config(ex.text_config)
    dev = MagicMock()
    dev.dram_grid_size.return_value = SimpleNamespace(x=2, y=1)
    dev.compute_with_storage_grid_size.return_value = SimpleNamespace(x=2, y=2)
    model = SimpleNamespace(
        export=ex,
        device=dev,
        cfg=c,
        compact=False,
        max_seq=64,
        expert_workspace=moe.GroupedWorkspace(),
        _hidden_norm=lambda x, weight: ops.rms_norm(x, weight, c.eps),
    )
    layer = Gemma4Layer(model, 1)
    gen = torch.Generator().manual_seed(73)
    x = torch.randn(1, 1, rows, c.dim, generator=gen)
    o = torch.randn(1, 1, rows, c.heads * c.global_head_dim, generator=gen)
    if rows > 1:
        x[..., 1, :], o[..., 1, :] = x[..., 0, :], o[..., 0, :]
    got = layer._rest(x, o, None)
    want = reference_branch(ex, c, 1, x, o)
    torch.testing.assert_close(got, want, rtol=0.008, atol=0.008)


def test_router_fp32_ranking_ties_and_weights(torch_ops):
    x = torch.tensor([-80.0, 1.0, 1.001, 1.0, 0.999, -1.0]).reshape(1, 1, 1, -1)
    ids, w = moe.stock_route(x, 3)
    assert ids.flatten().tolist() == [2, 1, 3]
    expected = x.softmax(-1)[..., [2, 1, 3]]
    torch.testing.assert_close(w, expected / expected.sum(-1, keepdim=True))
    assert torch_ops.topk.call_args.kwargs["stable"]


def test_router_keeps_fp32_partial_sums(torch_ops, monkeypatch):
    monkeypatch.setattr(ops, "bf16_matmul", lambda device: True)
    x = torch.ones(1, 1, 2, 96)
    w = torch.zeros(96, 32)
    w[0], w[32], w[64] = 1024.0, -1024.0, 1.0
    w[32, 1] += 0.0625
    logits = moe._router_linear(x, w, None)
    assert torch.equal(logits, x @ w) and logits[0, 0, 0, 1] > logits[0, 0, 0, 0]
    assert len(torch_ops.linear.call_args_list) == 3
    assert all(call.kwargs["dtype"] == torch.float32 for call in torch_ops.linear.call_args_list)


def test_grouped_chunk_padding_reuse_and_l1_fallback(torch_ops, monkeypatch):
    c = Config(TEXT)
    workspace = moe.GroupedWorkspace()
    assert (workspace.mb, workspace.nocs, workspace.fidelity) == (2, 2, "auto")
    package = SimpleNamespace()
    records = []
    attempts = []

    def grouped(x, pack, ls, k, **kw):
        n = x.shape[-2]
        assert n == kw["rows_per_call"]
        assert kw["route_kw"] == {
            "kind": "softmax",
            "norm": True,
            "scale": 1.0,
            "experts": c.experts,
        }
        assert (kw["nh"], kw["act"], kw["fidelity"], kw["nocs"]) == (1, "gelu_tanh", "hifi4", 2)
        attempts.append((kw["mb"], n))
        if n > 32 or kw["mb"] > 1:
            raise ValueError("moe_grouped plan: 100 B of circular buffers a core, 64 B of L1 free")
        records.append((x.clone(), ls.clone()))
        return x + ls[..., :1], {}

    package.moe = grouped
    package.n_max_rows = lambda s, k, e, mb: s * k + 32 * e * mb
    monkeypatch.setitem(sys.modules, "moe", SimpleNamespace(moe_grouped=package))
    torch_ops.get_memory_view.return_value = SimpleNamespace(
        num_banks=4, total_bytes_free_per_bank=2**28, largest_contiguous_bytes_free_per_bank=2**28
    )
    torch_ops.pad.side_effect = lambda x, pads, value: F.pad(
        x, tuple(v for pair in reversed(pads) for v in pair), value=value
    )
    z = torch.arange(65 * c.dim).reshape(1, 1, 65, c.dim).float()
    scores = z[..., : c.experts] * 0.5
    for n in (65, 33):
        y = workspace.run(z[:, :, :n], scores[:, :, :n], {}, c, None)
        assert torch.equal(y, (z + scores[..., :1])[:, :, :n])
        assert (workspace.rows, workspace.active_mb) == (32, 1)
        assert all(torch.count_nonzero(t[:, :, 1:]) == 0 for t in records[-1])
    # First run steps mb 2 -> 1 at block 96, then halves to block 32 and steps mb 2 -> 1.
    assert attempts[:4] == [(2, 96), (1, 96), (2, 32), (1, 32)]
    assert len(records) == 5
    workspace = moe.GroupedWorkspace()
    workspace.limit = 1
    assert workspace.run(z, scores, {}, c, None) is None
    assert workspace.rows == 0 and len(records) == 5


def test_grouped_workspace_validation_and_fidelity_policy():
    for bad in (
        {"mb": 3},
        {"mb": True},
        {"nocs": 0},
        {"nocs": 3},
        {"fidelity": "fp16"},
    ):
        with pytest.raises(ValueError):
            moe.GroupedWorkspace(**bad)
    auto = moe.GroupedWorkspace()
    assert auto.resolve_fidelity(bfp4_lofi=False, all_bfp4=True) == "hifi4"
    assert auto.resolve_fidelity(bfp4_lofi=True, all_bfp4=False) == "hifi4"
    assert auto.resolve_fidelity(bfp4_lofi=True, all_bfp4=True) == "lofi"
    hifi2 = moe.GroupedWorkspace(fidelity="hifi2")
    assert hifi2.resolve_fidelity(bfp4_lofi=True, all_bfp4=True) == "hifi2"


def test_moe8_lofi_loaders_and_split_share_passthrough(tmp_path, torch_ops, monkeypatch):
    ex = make_export(tmp_path, "bfp4")
    c = Config(ex.text_config)
    dev = MagicMock()
    dev.dram_grid_size.return_value = SimpleNamespace(x=2, y=1)
    dev.compute_with_storage_grid_size.return_value = SimpleNamespace(x=2, y=2)
    seen = []

    class FakeMoe8:
        SPLIT_SHARE = 0.5
        TILE = moe.TILE

        @staticmethod
        def resolve_banks(_):
            return 2

        @staticmethod
        def pack(*a, **kw):
            return {"E": c.experts}

        @staticmethod
        def route(logits, ids, prob, k, **kw):
            seen.append(("route", kw))

        @staticmethod
        def gate_up(z, pack, ids, w, k, **kw):
            seen.append(("gate_up", kw))
            return z

        @staticmethod
        def down(h, pack, ids, k, **kw):
            seen.append(("down", kw, FakeMoe8.SPLIT_SHARE))
            return h

    monkeypatch.setattr(moe, "kernel_pack", lambda *a: True)
    monkeypatch.setattr(moe, "kernel_route", lambda *a: True)
    monkeypatch.setattr(
        moe,
        "_kernel_route",
        lambda logits, cfg: (
            seen.append(("route", cfg.top_k)) or torch.zeros(1, 1, 1, cfg.top_k),
            torch.ones(1, 1, 1, cfg.top_k),
        ),
    )
    monkeypatch.setitem(sys.modules, "moe", SimpleNamespace(moe8=FakeMoe8))
    experts = moe.RoutedExperts(
        ex, 0, c, dev, bfp4_lofi=True, moe_down_split_share=0.25, moe_loaders=2
    )
    x = torch.randn(1, 1, 1, c.dim)
    experts(x, x)
    assert FakeMoe8.SPLIT_SHARE == 0.5
    assert seen[0] == ("route", c.top_k)
    assert seen[1][0] == "gate_up" and seen[1][1]["fidelity"] == "lofi"
    assert seen[1][1]["loaders"] == 2
    assert seen[2] == ("down", {"fidelity": "lofi", "loaders": 2}, 0.25)


def test_compact_head_and_raw_key(torch_ops):
    gen = torch.Generator().manual_seed(23)
    table = torch.randn(96, 64, generator=gen)
    h = torch.randn(1, 1, 3, 64, generator=gen)
    table[5] = table[64] = h[0, 0, 0]
    assert torch.equal(
        memory.tied_top1(h, table, 32).long(), (h @ table.T).argmax(-1, keepdim=True)
    )
    c = Config(TEXT)
    layer = object.__new__(Gemma4Layer)
    layer.model = SimpleNamespace(cfg=c, compact=True)
    layer.type, layer.hd, layer.q_fmt = FULL, c.global_head_dim, "bfp8"
    q = torch.randn(c.dim, c.heads * c.global_head_dim, generator=gen)
    k = torch.randn(c.dim, c.global_kv_heads * c.global_head_dim, generator=gen)
    layer.wq = torch.cat([q, k], dim=-1)
    for rows in (1, 32):
        x = torch.randn(1, 1, rows, c.dim, generator=gen)
        torch.testing.assert_close(layer._qkv(x), x @ torch.cat([q, k, k], dim=-1))


@pytest.mark.parametrize(
    "rows,width,groups", [(32, 256, [32]), (32, 512, [16, 16]), (64, 512, [16, 16])]
)
def test_31b_prefill_concat_head_order(torch_ops, rows, width, groups):
    from tensix_runner.models.gemma4 import _concat_prefill_heads

    joined = []

    def concat_heads(a, memory_config):
        batch, heads, rows, width = a.shape
        assert memory_config is torch_ops.DRAM_MEMORY_CONFIG
        assert 2 * 32 * heads * width * a.element_size() <= 1024**2
        joined.append(heads)
        return a.transpose(1, 2).reshape(batch, 1, rows, heads * width)

    torch_ops.experimental.nlp_concat_heads.side_effect = concat_heads
    a = torch.randn(
        1, 32, rows, width, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(9)
    )
    expected = torch.cat(a.unbind(1), dim=-1).unsqueeze(1)
    assert torch.equal(_concat_prefill_heads(a), expected)
    assert joined == groups


@pytest.mark.parametrize("rows", [1, 32, 33])
def test_31b_sharded_hidden_norm(torch_ops, monkeypatch, rows):
    from tensix_runner.models.gemma4 import _norm_shard

    dim = 5376
    device = MagicMock()
    device.compute_with_storage_grid_size.return_value = SimpleNamespace(x=11, y=10)
    model = object.__new__(Gemma4)
    model.cfg = SimpleNamespace(eps=1e-6)
    model.norm_shard = _norm_shard(device, dim)
    torch_ops.CoreGrid.assert_called_once_with(x=8, y=1)
    assert torch_ops.create_sharded_memory_config.call_args.kwargs["shape"] == (32, dim // 8)
    heights = []

    def norm(x, weight, eps, mc):
        assert mc is model.norm_shard
        heights.append(x.shape[-2])
        return F.rms_norm(x, (dim,), weight, eps)

    monkeypatch.setattr(ops, "rms_norm", norm)
    x = torch.randn(1, 1, rows, dim, generator=torch.Generator().manual_seed(62))
    # TT-NN 0.81.1 accepts an integer dimension on Shape, including negative indices.
    device_x = SimpleNamespace(shape=MagicMock())
    device_x.shape.__getitem__.side_effect = x.size
    torch_ops.to_memory_config.side_effect = lambda t, mc: x if t is device_x else t
    torch_ops.slice.side_effect = lambda t, start, end: x[:, :, start[2] : end[2], :]
    model.final_norm = torch.linspace(0.25, 2.0, dim)
    expected = F.rms_norm(x, (dim,), model.final_norm, model.cfg.eps)
    torch.testing.assert_close(model._hidden_norm(device_x, model.final_norm), expected)
    assert heights == ([32, 1] if rows == 33 else [rows])
    model._head_top1 = lambda h: h.argmax(-1)
    model.greedy_normed = lambda h, n: h.argmax(-1).reshape(-1)[:n].tolist()
    assert torch.equal(model._top1(device_x), expected.argmax(-1))
    assert model.greedy(device_x, rows) == expected.argmax(-1).flatten().tolist()


def test_layout_thresholds(tmp_path, monkeypatch):
    ex = make_export(tmp_path, "bfp8")
    c = Config({**TEXT, "enable_moe_block": False, "vocab_size": 8192})
    ids = [0, 1]
    args = (ex, c, ids, 64, True, 4, 64)
    ordinary = memory.memory_budget(*args)
    compact = memory.memory_budget(*args, compact=True)
    assert compact.required < ordinary.required
    assert memory.memory_budget(ex, c, [1], 64, False, 4, 64).required < compact.required
    assert (
        memory.memory_budget(ex, c, ids, 128, True, 4, 64, compact=True).required > compact.required
    )
    view = SimpleNamespace(
        num_banks=4,
        total_bytes_free_per_bank=0,
        largest_contiguous_bytes_free_per_bank=compact.largest,
    )
    t = MagicMock()
    t.get_memory_view.return_value = view
    t.device.get_dram_alignment.return_value = 64
    monkeypatch.setitem(sys.modules, "ttnn", t)

    def choose():
        return memory.choose_layout(ex, c, ids, 64, True, None)

    view.total_bytes_free_per_bank = compact.required // 4 - 1
    with pytest.raises(MemoryError, match=r"context 64, layers \[0, 1\].*available"):
        choose()
    view.total_bytes_free_per_bank += 1
    assert choose()
    view.largest_contiguous_bytes_free_per_bank -= 1
    with pytest.raises(MemoryError, match="contiguous"):
        choose()
    view.largest_contiguous_bytes_free_per_bank = ordinary.largest
    view.total_bytes_free_per_bank = ordinary.required // 4
    assert not choose()


def test_31b_bfp8_payload_and_selected_layers(monkeypatch):
    tc = {
        **TEXT,
        "enable_moe_block": False,
        "hidden_size": 5376,
        "intermediate_size": 21504,
        "num_hidden_layers": 60,
        "layer_types": [SLIDING] * 5 + [FULL],
        "num_attention_heads": 32,
        "num_key_value_heads": 16,
        "num_global_key_value_heads": 4,
        "head_dim": 256,
        "global_head_dim": 512,
        "vocab_size": 262144,
    }
    tc["layer_types"] *= 10
    c = Config(tc)
    ids = list(range(60))
    formats = {
        (i, proj): "bfp8"
        for i in ids
        for proj in (
            "self_attn.q_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    }
    ex = SimpleNamespace(
        formats=formats, head_name="embedding", embed_name="embedding", head_format="bf16"
    )
    args = (ex, c, ids, 64, True, 8, 64)
    ordinary = memory.memory_budget(*args)
    compact = memory.memory_budget(*args, compact=True)
    gib = 2**30
    assert 34.38 < ordinary.resident / gib < 34.41
    assert 31.65 < compact.resident / gib < 31.68
    t = MagicMock()
    t.get_memory_view.return_value = SimpleNamespace(
        num_banks=8,
        total_bytes_free_per_bank=28 * gib // 8,
        largest_contiguous_bytes_free_per_bank=28 * gib // 8,
    )
    t.device.get_dram_alignment.return_value = 64
    monkeypatch.setitem(sys.modules, "ttnn", t)
    with pytest.raises(MemoryError, match="requires .* available"):
        memory.choose_layout(ex, c, ids, 64, True, None)
    assert not memory.choose_layout(ex, c, [0, 5], 64, False, None)
    headless = memory.memory_budget(ex, c, ids, 64, False, 8, 64, compact=True)
    t.get_memory_view.return_value.total_bytes_free_per_bank = headless.required // 8
    assert memory.choose_layout(ex, c, ids, 64, False, None)


@pytest.mark.parametrize("tied", [True, False])
def test_model_load_selection_and_softcap(tmp_path, torch_ops, monkeypatch, tied):
    from tensix_runner.models import load

    ex = make_export(tmp_path, tied=tied, tc={"final_logit_softcapping": 30.0})
    get_part = ex.part

    def selected(name):
        assert ".layers.0." not in name
        return get_part(name)

    monkeypatch.setattr(ex, "part", selected)
    monkeypatch.setattr(ops, "matrix", lambda dev, w, fmt, **kw: w.T.contiguous())
    dev = MagicMock()
    dev.dram_grid_size.return_value = SimpleNamespace(x=2, y=1)
    dev.compute_with_storage_grid_size.return_value = SimpleNamespace(x=2, y=2)
    torch_ops.get_memory_view.return_value = SimpleNamespace(
        num_banks=2, total_bytes_free_per_bank=2**30, largest_contiguous_bytes_free_per_bank=2**30
    )
    torch_ops.device.get_dram_alignment.return_value = 64
    model = load(ex, dev, layers=[1], head=True, max_seq=32)
    assert isinstance(model, Gemma4) and list(model.layers) == [1]
    c = model.cfg
    assert model.layers[1].kv.k.shape == (1, c.global_kv_heads, 32, c.global_head_dim)
    # on the bfloat16 grid: the float32 residual stream is rounded to bfloat16 before the final norm
    h = torch.linspace(-3, 4, c.dim).reshape(1, 1, 1, c.dim).bfloat16().float()
    normalized = F.rms_norm(h, (c.dim,), ex.get(ex.prefix + "norm.weight").float(), c.eps)
    scores = normalized @ ex.get(ex.head_name).float().T
    torch.testing.assert_close(model.logits(h), 30 * (scores / 30).tanh())


@pytest.fixture
def kernel_package(monkeypatch):
    """Use the public kernel checkout supplied for this test run."""
    pytest.importorskip("ttnn")
    path = os.environ.get("TENSIX_KERNELS")
    if not path:
        pytest.skip("TENSIX_KERNELS names no public kernel checkout")
    monkeypatch.setattr(kernels, "_STATE", {"dr": None, "path": None})
    kernels.enable(path)
    from moe import moe8

    return moe8


def test_kernel_pack_host_bytes(tmp_path, kernel_package, monkeypatch):
    """Decode the real pack's offsets, rotated pairs and per-core down splits without a chip."""
    import ttnn

    def host_upload(device, host):
        p = dict(host)
        banks = p["banks"]
        for name in ("gu", "dn"):
            raw = torch.from_numpy(p.pop(name + "_data"))
            sticks = raw.reshape(banks, -1, 64).transpose(0, 1).reshape(-1, banks * 64)
            p[name] = ttnn.from_torch(sticks.contiguous(), dtype=ttnn.uint8)
        p["gu_table"] = ttnn.from_torch(
            torch.from_numpy(p.pop("table").astype("int32")), dtype=ttnn.uint32
        )
        return p

    monkeypatch.setattr(kernel_package, "pack_upload", host_upload)
    dev = SimpleNamespace(
        dram_grid_size=lambda: SimpleNamespace(x=2, y=1),
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=3, y=2),
    )
    ex = make_export(
        tmp_path, tc={"hidden_size": 160, "moe_intermediate_size": 320, "num_experts": 32}
    )
    c = Config(ex.text_config)
    results = list(moe.check_experts(ex, 0, c, None, dev))
    assert len(results) == 3 * c.experts and all(exact for _, _, exact in results)


@pytest.mark.parametrize("fmt", ["bfp4", "bfp8"])
def test_stock_bank_upload_format(tmp_path, monkeypatch, fmt):
    """Check each bank's upload dtype, exponent axis and readback in stored expert order."""
    ttnn = MagicMock()
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    dev = SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=2, y=1))

    def upload(t, *, dtype, layout, device, memory_config):
        assert dtype == (ttnn.bfloat4_b if fmt == "bfp4" else ttnn.bfloat8_b)
        assert layout == ttnn.TILE_LAYOUT and memory_config == ttnn.DRAM_MEMORY_CONFIG
        assert device is dev and t.ndim == 4 and t.shape[0] == 1
        packed = bfp(t, {"bfp4": 3, "bfp8": 7}[fmt])
        bank = SimpleNamespace(data=packed, shape=MagicMock())
        bank.shape.__getitem__.side_effect = packed.size
        return bank

    ttnn.as_tensor.side_effect = upload
    ttnn.slice.side_effect = lambda bank, start, end: bank.data[
        tuple(slice(a, b) for a, b in zip(start, end, strict=True))
    ]
    ttnn.to_torch.side_effect = lambda t: t
    ex = make_export(tmp_path, fmt)
    c = Config(ex.text_config)
    banks = moe.ExpertBanks(ex, 1, c, dev)
    gu, down = (ex.part(ex.name(1, proj)) for proj in (moe.GU, moe.DOWN))
    decoded = banks.read_experts(c)
    for e in range(c.experts):
        for stored in (*gu[e, :, :].chunk(2), down[e, :, :]):
            assert torch.equal(next(decoded), stored)
    assert next(decoded, None) is None


def _routing_weight_tolerance(scores, expected, native):
    ulp = torch.exp2(torch.floor(expected.log2()) - 7)
    if native:
        # The native router truncates both the exponentials and the normalized weights in Q0.30.
        return ulp + 2 * 2**-30
    # A BF16 step in TT-NN softmax's max-shifted logits becomes a relative error after exp.
    shifted = (scores - scores[..., :1]).abs()
    score_ulp = torch.exp2(torch.floor(shifted.log2()) - 7)
    return ulp + expected * torch.expm1(score_ulp)


@pytest.mark.parametrize("native", [False, True])
def test_routing_weight_tolerance_covers_rounding(native):
    scores = torch.tensor([[20.0, 20.0, 10.001, 10.0, 1.96]])
    expected = scores.softmax(-1)
    shifted = scores - scores[..., :1]
    if native:
        weights = (shifted.double().exp() * 2**30).floor()
        prob = ((weights / weights.sum(-1, keepdim=True) * 2**30).floor() * 2**-30).bfloat16()
    else:
        prob = shifted.bfloat16().float().softmax(-1)
    tolerance = _routing_weight_tolerance(scores, expected, native)
    assert ((prob.float() - expected).abs() <= tolerance).all()
    assert (tolerance < expected).all()


@pytest.mark.device
@pytest.mark.parametrize(
    "fmt,native", [("bfp8", False), ("bfp4", False), ("bfp4", True), ("bfp8", True)]
)
def test_device_experts(tmp_path, device, request, fmt, native):
    """Compare the packed bytes, route IDs, weights and weighted rows at the kernel boundaries."""
    import ttnn

    if native:
        request.getfixturevalue("kernel_package")
    ex = make_export(tmp_path, fmt, tc={"num_experts": 32, "top_k_experts": 8})
    c = Config(ex.text_config)
    experts = moe.RoutedExperts(ex, 0, c, device)
    raw = ex.get(ex.name(0, moe.GU)).float()
    down = ex.get(ex.name(0, moe.DOWN)).float()
    matrices = experts.banks.read_experts(c)
    for e in range(c.experts):
        for w in (*raw[e].chunk(2), down[e]):
            assert torch.equal(next(matrices).float(), w)

    def put(t, dtype):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    gen = torch.Generator().manual_seed(75)
    data = torch.randn(1, 1, 33, c.dim, generator=gen).bfloat16()
    data[:, :, 1] = data[:, :, 0]
    # Identical top two scores, then two distinct FP32 scores in one BF16 bin.
    logits = torch.randn(1, 1, 33, c.experts, generator=gen)
    logits[..., 0] = logits[..., 3] = 20.0
    logits[..., 5] = 10.0
    logits[..., 7] = 10.001
    logits[:, :, 1] = logits[:, :, 0]
    for n in (1, 2, 32, 33):
        x = data[:, :, :n]
        scores = logits[:, :, :n]
        xd, ls = put(x, ttnn.bfloat16), put(scores, ttnn.float32)
        values, ids = torch.sort(scores, dim=-1, descending=True, stable=True)
        picks = ids[..., : c.top_k]
        selected = values[..., : c.top_k]
        prob = selected.softmax(-1)
        select = moe._kernel_route if native else lambda s, c: moe.stock_route(s, c.top_k)
        actual_ids, w = select(moe._rows(ls, 0, min(n, 32)), c)
        assert torch.equal(ttnn.to_torch(actual_ids).long(), picks[:, :, :32])
        expected = prob[:, :, :32]
        tolerance = _routing_weight_tolerance(selected[:, :, :32], expected, native)
        assert torch.all((ttnn.to_torch(w).float() - expected).abs() <= tolerance)
        experts.logits = lambda residual, scores=ls: scores
        got = ttnn.to_torch(experts(xd, xd)).float()
        want = torch.zeros_like(x, dtype=torch.float32)
        for r in range(n):
            for s, e in enumerate(picks[0, 0, r]):
                g, u = (x[0, 0, r].float() @ raw[e].T).chunk(2)
                want[0, 0, r] += prob[0, 0, r, s] * (
                    (F.gelu(g, approximate="tanh") * u) @ down[e].T
                )
        assert torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1] >= 0.99


def test_residual_stream_is_float32(torch_ops):
    """Gemma 4 keeps the residual in float32 between layers and rounds it to bfloat16 only for a norm or a matmul
    (in bfloat16 the rounding added up until gemma-4-12B-it's greedy decoding left transformers')."""
    m = Gemma4.__new__(Gemma4)
    m.fp32_residual = True
    x = torch.tensor([1.0 + 2**-12, -3.0])
    assert m._narrow(x).dtype == torch.bfloat16
    y = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    assert m._narrow(y) is y


def test_tp4_ring_uses_all_reduce_fast_not_bare_all_reduce():
    """4-chip FABRIC_1D_RING rejects bare ttnn.all_reduce on multi-row / L1 tensors; route via all_reduce_fast."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "tensix_runner" / "models"
    for fn in ("gemma4.py", "nemotron_h.py"):
        src = (root / fn).read_text(encoding="utf-8")
        assert "ttnn.all_reduce(" not in src, f"bare ttnn.all_reduce in {fn}"
        assert "ops.all_reduce_fast(" in src, f"missing ops.all_reduce_fast in {fn}"

    # Verify dim=3 concat -> 4-chip all_gather(dim=3) -> 4-quarter sum -> slice recovers (sum m, sum r).
    dim = 64
    ms = [torch.randn(1, 1, 1, dim) for _ in range(4)]
    rs = [torch.randn(1, 1, 1, dim) for _ in range(4)]
    gathered = torch.cat([torch.cat([m, r], dim=3) for m, r in zip(ms, rs)], dim=3)
    reduced = gathered.reshape(1, 1, 1, 4, 2 * dim).sum(dim=3)
    assert torch.allclose(reduced[..., :dim], sum(ms), atol=1e-5)
    assert torch.allclose(reduced[..., dim:], sum(rs), atol=1e-5)
