# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Exercise repeated decode positions and BF16 branch boundaries on the host."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch

from tensix_runner import device, kernels, ops
from tensix_runner.models import lfm3, nanbeige, qwen4_moe, spark2_5


def test_nanbeige_reuses_rotary_rows_but_switches_cache(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", NS(deallocate=lambda t: None))
    model = object.__new__(nanbeige.Nanbeige)
    model.num_loops = 2
    model.skip_loop_final_norm = False
    model.rope, model.device = object(), object()
    model.loop_kvs = [{0: object()}, {0: object()}]
    rows, visits = [], []
    model.decode_configs = lambda n: {"rope": "shard", "users": n}
    model._decode_position = lambda idx, mc: rows.append((idx, mc)) or (object(), object())
    model._norm_final = lambda x: x * 2

    def decode(x, cos, sin, cur, mcs):
        visits.append((layer.kv, cos, sin, cur))
        return x + 1

    layer = NS(decode=decode)
    model.layers = {0: layer}
    for pos in (31, 32):
        assert model._decode_layers(3, pos, pos) == 9
        a, b = visits[-2:]
        assert (a[0], b[0]) == tuple(kv[0] for kv in model.loop_kvs)
        assert a[1:] == b[1:] and a[-1] == pos
    assert rows == [(31, "shard"), (32, "shard")]
    assert visits[0][1] is not visits[2][1]


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("family", ["lfm3", "spark"])
def test_bf16_projection_precedes_both_residual_adds(monkeypatch, family, decode):
    norms, adds = [], []
    x = -torch.ones(1, 1, 1, 32, dtype=torch.bfloat16)
    exact = torch.full_like(x, 1 + 2**-9, dtype=torch.float32)
    rounded = exact.bfloat16()
    mc = "l1" if decode else None

    def add(a, b, memory_config=None):
        assert b.dtype == torch.bfloat16
        adds.append((memory_config, a.clone(), b.clone()))
        return a + b

    def norm(a, w, eps, mc=None):
        norms.append((mc, eps, w))
        return a.clone()

    def multiply(a, b, memory_config=None):
        return a * b

    tt = NS(
        L1_MEMORY_CONFIG="l1",
        DRAM_MEMORY_CONFIG="dram",
        add=add,
        multiply=multiply,
        deallocate=lambda t: None,
        to_memory_config=lambda t, mc: t,
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        typecast=lambda t, dtype: t.to(dtype),
        sigmoid=torch.sigmoid,
        transpose=torch.transpose,
        gelu=lambda t, variant: t,
        GeluVariant=NS(Accurate=1),
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(ops, "rms_norm", norm)
    monkeypatch.setattr(ops, "compute_config", lambda: None)
    monkeypatch.setattr(ops, "rows", lambda t, n: t)
    model = NS(cfg=NS(eps=1e-5, heads=1, kv_heads=1, attention_scale=0.25))
    model._decode_plan = NS(kernel_scope=nullcontext, l1=NS(ordinary=970000))

    @device.planned_decode
    def run(model, fn):
        return fn()

    if family == "lfm3":
        layer = object.__new__(lfm3.Layer)
        layer.eps = model.cfg.eps
        layer.operator_norm = layer.ffn_norm = layer.post_operator = layer.post_ffn = -x
        layer.mixer = NS(prefill=lambda *a: rounded, decode=lambda *a, **kw: rounded)

        class FFN:
            down = NS(mesh_axis="col")

            def __call__(self, h, **kw):
                assert kw == {"mc": mc}
                return rounded

        layer.ffn = FFN()
        y = (
            run(model, lambda: layer.decode(x, 0, None, {}))
            if decode
            else layer.prefill(x, 1, None)
        )
        assert len(norms) == 4 and all(w is None for _, _, w in norms)
    else:
        layer = object.__new__(spark2_5.SparkLayer)
        layer.model, layer.layout, layer.window = model, "full", None
        model.rope = {"full": NS(rotate=lambda t, *a: t)}
        layer.attn_norm, layer.mlp_norm = "in", "post"
        layer.gate, layer.wo, layer.w_gate, layer.w_up, layer.w_down = range(5)
        layer.kv = NS(update=lambda *a: None, attend=lambda *a, **kw: rounded)
        layer._project_qkv = lambda *a: x
        layer._prefill_attention = lambda *a: rounded
        monkeypatch.setattr(ops, "split_qkv", lambda *a: (x, x, x))
        monkeypatch.setattr(ops, "join_heads", lambda x, *a: x)

        def linear(t, w, **kw):
            if w in (layer.wo, layer.w_down):
                assert kw.get("mc") == mc and "residual" not in kw
                return rounded
            return x[..., :1] if w == layer.gate else x

        monkeypatch.setattr(ops, "linear", linear)
        rot = {"full": None}
        mcs = {"users": 1, "heads": 1, "sdpa_out": 1}
        y = (
            run(model, lambda: layer.decode(x, rot, rot, 0, mcs))
            if decode
            else layer.prefill(x, rot, rot)
        )
        assert [w for _, _, w in norms] == ["in", "post"]
    assert all((m, eps) == (mc, model.cfg.eps) for m, eps, _ in norms)
    assert [a[0] for a in adds] == [mc, mc]
    assert torch.count_nonzero(adds[1][1]) == 0
    assert torch.all((x.float() + exact).bfloat16() != adds[1][1])
    assert torch.equal(y.view(torch.int16), rounded.view(torch.int16))


def test_ple_projection_rows_and_residual_use_l1(monkeypatch):
    calls = []
    layer = object.__new__(qwen4_moe.PleLayer)
    layer.eps = 1e-6
    layer.key_fmt, layer.val_fmt = "bfp4", "bf16"
    layer.key_proj, layer.value_proj = "key", "value"
    layer.gamma_key = layer.gamma_query = layer.gamma_conv = layer.conv_taps_4h = object()
    layer.conv_ring = [object() for _ in range(9)]
    layer.ple_table_k = NS(meta=object())
    layer.ple_gather_k = NS(ple_gather_int2=lambda *a, **kw: "emb")
    layer.ple_fused_k = NS(
        ple_gate_fused=lambda key, *a, eps: key,
        ple_conv_ring_add_fused=lambda h, v, g, gamma, taps, ring, **kw: (h, v, g, ring, kw),
    )
    monkeypatch.setitem(sys.modules, "ttnn", NS(L1_MEMORY_CONFIG="l1", deallocate=lambda t: None))
    monkeypatch.setattr(ops, "rows", lambda t, n: t)
    monkeypatch.setattr(ops, "linear", lambda *a: calls.append(a) or a[1])
    y = layer.decode("hyper", tok_t=object())
    assert calls == [
        ("emb", "key", ops.fidelity_for("bfp4"), "l1"),
        ("emb", "value", ops.fidelity_for("bf16"), "l1"),
    ]
    assert y == ("hyper", "value", "key", layer.conv_ring, {"eps": 1e-6, "out_mem": "l1"})
