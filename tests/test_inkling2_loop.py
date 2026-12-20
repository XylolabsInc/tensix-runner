# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host unit tests for Inkling-2-Mini / TML-d24-varloop / Tess (inkling2_loop)."""

import json
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from tensix_runner import cli, serve_worker
from tensix_runner.export import Export
from tensix_runner.models import FAMILIES, check_modes
from tensix_runner.models import inkling2_loop as ink


def _text_cfg(*, is_varloop=False, num_passes=3, **overrides):
    base = {
        "model_type": "inkling2_loop_text",
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "vocab_size": 201024,
        "unpadded_vocab_size": 200058,
        "eos_token_id": 200006,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "d_rel": 16,
        "rel_extent": 1024,
        "sliding_window_size": 1024,
        "sconv_kernel_size": 4,
        "use_value_norm_no_gamma": True,
        "qk_l2_clip_threshold": 16.0 * math.sqrt(2.0),
        "rel_l2_clip_threshold": 8.0,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "local_layer_ids": [i for i in range(24) if i not in (5, 11, 17, 23)],
        "n_layers_per_attn_res_block": 6,
        "attn_res_normalize_values": True,
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "n_shared_experts": 0,
        "intermediate_size": 1152,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": True,
        "loop_config": {
            "core_start": 6,
            "core_end": 18,
            "num_passes": num_passes,
            "gate_rank": 64,
            "is_varloop": is_varloop,
        },
    }
    base.update(overrides)
    return {"model_type": "inkling2_loop", "text_config": base}


@pytest.mark.parametrize(
    "fmt,placement",
    [
        ("inkling-upload-grid-v1", "top"),
        ("varloop-upload-grid-v1", "layer"),
        ("tess-upload-grid-v1", "layer"),
    ],
)
def test_export_json_loader_all_three_schemas(tmp_path, fmt, placement):
    top_tensors = {
        "embed.weight": torch.zeros(16, 32, dtype=torch.bfloat16),
        "unembed.weight": torch.zeros(16, 32, dtype=torch.bfloat16),
    }
    layer0_tensors = {
        "mlp.experts.gate_up": torch.zeros(2, 32, 32, dtype=torch.bfloat16),
        "mlp.experts.down": torch.zeros(2, 32, 16, dtype=torch.bfloat16),
    }
    if placement == "top":
        top_tensors["attn_res.attn_queries.1"] = torch.ones(32)
        top_tensors["attn_res.mlp_queries.0"] = torch.ones(32)
    else:
        layer0_tensors["mlp_q"] = torch.ones(32)
        layer0_tensors["attn_q"] = torch.ones(32)
    save_file(top_tensors, str(tmp_path / "top.safetensors"))
    save_file(layer0_tensors, str(tmp_path / "layers-00.safetensors"))
    manifest = {
        "format": fmt,
        "files": [
            {
                "path": "top.safetensors",
                "tensors": {
                    k: {"precision": "bfloat8_b" if k == "unembed.weight" else "bf16"}
                    for k in top_tensors
                },
            },
            {
                "path": "layers-00.safetensors",
                "tensors": {
                    k: {
                        "precision": (
                            "bfloat4_b"
                            if k.endswith("gate_up")
                            else ("bfloat8_b" if k.endswith("down") else "fp32")
                        )
                    }
                    for k in layer0_tensors
                },
            },
        ],
    }
    (tmp_path / "config.json").write_text(
        json.dumps(_text_cfg(is_varloop=fmt.startswith("varloop")))
    )
    (tmp_path / "export.json").write_text(json.dumps(manifest))

    ex = ink.InklingExport(tmp_path)
    try:
        assert ex.export_format == fmt
        assert ex.query_placement() == placement
        assert ex.precision_of("unembed.weight") == "bfp8"
        assert ex.precision_of("layers.0.mlp.experts.gate_up") == "bfp4"
        assert ex.precision_of("layers.0.mlp.experts.down") == "bfp8"
        assert ex.mlp_query_name(0) in ex.weight_map
        assert ex.get("embed.weight").shape == (16, 32)
    finally:
        ex.close()

    # Verify full Export + CLI `check --host` integration (including 3D experts and head)
    wrapped = Export(tmp_path)
    try:
        assert wrapped.model_type == "inkling2_loop_text"
        assert wrapped.embed_name == "embed.weight"
        assert wrapped.head_name == "unembed.weight"
        assert wrapped.head_format == "bfp8"
        assert wrapped.inkling is not None
    finally:
        wrapped.close()
    assert cli.main(["check", str(tmp_path), "--host", "--layers", "0"]) == 0


def test_varloop_passes_schedule_and_refusals(monkeypatch):
    # Varloop accepts passes 1..5
    for p in range(1, 6):
        c = ink.Inkling2Config(_text_cfg(is_varloop=True), passes=p)
        sched = ink.unroll_schedule(c)
        assert len(sched) == 6 + 12 * p + 6
        assert sched[:6] == [(i, 0) for i in range(6)]
        assert sched[-6:] == [(i, 0) for i in range(18, 24)]
        if p == 3:
            local_apps = sum(1 for i, _ in sched if c.is_local(i))
            global_apps = sum(1 for i, _ in sched if not c.is_local(i))
            assert (local_apps, global_apps) == (40, 8)
    for bad_p in (0, 6):
        with pytest.raises(NotImplementedError):
            ink.Inkling2Config(_text_cfg(is_varloop=True), passes=bad_p)

    # Fixed-loop refuses passes != num_passes with ValueError
    with pytest.raises(ValueError, match="fixed-loop"):
        ink.Inkling2Config(_text_cfg(is_varloop=False, num_passes=3), passes=2)
    ink.Inkling2Config(_text_cfg(is_varloop=False, num_passes=3), passes=3)

    # Topology refusals
    for bad in ({"n_shared_experts": 1}, {"d_rel": 32}, {"sconv_kernel_size": 3}):
        with pytest.raises(NotImplementedError):
            ink.Inkling2Config(_text_cfg(**bad))

    # Wormhole refusal
    monkeypatch.setattr(
        ink,
        "info",
        lambda dev: SimpleNamespace(arch="wormhole_b0", grid=(8, 8), dram_banks=12, l1_bytes=1024),
    )
    fake_ex = SimpleNamespace(config=_text_cfg())
    with pytest.raises(NotImplementedError, match="Wormhole"):
        ink.Inkling2Loop(fake_ex, object(), head=False)


def test_static_and_dynamic_conv4_folded_scale_exactness():
    gen = torch.Generator().manual_seed(3)
    c_dim = 16
    x = torch.randn(5, c_dim, generator=gen)
    raw_w = torch.randn(c_dim, 1, 4, generator=gen)

    # Direct unfolded static conv4: (conv(x) + x) / sqrt(5) * route_scale
    w = raw_w.squeeze(1)
    hist = torch.zeros(3, c_dim)
    buf = torch.cat([hist, x], dim=0)
    want = torch.stack(
        [((buf[t : t + 4] * w.T).sum(0) + x[t]) / math.sqrt(5.0) * 8.0 for t in range(5)]
    )
    folded = ink.fold_static_conv4(raw_w, route_scale=8.0)
    got_full, st_full = ink.run_static_conv4(x, folded)
    torch.testing.assert_close(got_full, want, rtol=1e-5, atol=1e-5)
    # Streaming token-by-token matches full sequence
    st = None
    got_stream = []
    for t in range(5):
        y_t, st = ink.run_static_conv4(x[t : t + 1], folded, st)
        got_stream.append(y_t)
    torch.testing.assert_close(torch.cat(got_stream, dim=0), want, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(st, st_full)

    # Dynamic conv4 on global layer (kv_heads=2, head_dim=8 => channels=16)
    kv_heads, h_dim = 2, 12
    h_seq = torch.randn(4, h_dim, generator=gen)
    static_w = torch.randn(4, c_dim, generator=gen)
    weight_proj = torch.randn(kv_heads * 4, h_dim, generator=gen)
    y_dyn, st_dyn = ink.run_dynamic_conv4(x[:4], h_seq, static_w, weight_proj, kv_heads=kv_heads)
    st_s = None
    ys = []
    for t in range(4):
        yt, st_s = ink.run_dynamic_conv4(
            x[t : t + 1], h_seq[t : t + 1], static_w, weight_proj, kv_heads=kv_heads, state=st_s
        )
        ys.append(yt)
    torch.testing.assert_close(torch.cat(ys, dim=0), y_dyn, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(st_s, st_dyn)


def test_attn_res_and_cross_pass_controller():
    gen = torch.Generator().manual_seed(19)
    h_dim, rank = 32, 8
    blocks = [ink.rms_norm_no_weight(torch.randn(h_dim, generator=gen)) for _ in range(2)]
    partial = torch.randn(h_dim, generator=gen)
    q = torch.randn(3, h_dim, generator=gen)
    got = ink.attn_res_reduce(q, blocks, partial)
    s = torch.stack([*blocks, ink.rms_norm_no_weight(partial)], dim=0)
    want = F.softmax(q @ s.T / math.sqrt(h_dim), dim=-1) @ s
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)

    q_msg = torch.randn(4, h_dim, generator=gen)
    msgs = ink.cross_pass_messages(q_msg, blocks[0], partial)
    assert msgs.shape == (4, h_dim)

    down_w = torch.randn(rank, 2 * h_dim, generator=gen) * 0.1
    forget_w = torch.randn(h_dim, rank, generator=gen) * 0.1
    gain_w = torch.randn(h_dim, rank, generator=gen) * 0.1
    h_out = ink.apply_loop_controller(partial, msgs[0], down_w, forget_w, gain_w)
    z = F.linear(
        torch.cat([ink.rms_norm_no_weight(partial), ink.rms_norm_no_weight(msgs[0])], dim=-1),
        down_w,
    )
    want_c = (1.0 - torch.tanh(F.linear(z, forget_w))) * partial + torch.tanh(
        F.linear(z, gain_w)
    ) * msgs[0]
    torch.testing.assert_close(h_out, want_c, rtol=1e-6, atol=1e-6)


def test_dual_softcap_swiglu_and_bias_routed_sigmoid_top8():
    gen = torch.Generator().manual_seed(23)
    gg = torch.tensor([-20.0, -1.0, 0.0, 1.0, 20.0])
    uu = torch.tensor([-100.0, -2.0, 0.0, 2.0, 100.0])
    act = ink.dual_softcap_swiglu(gg, uu)
    want = (4.0 * torch.tanh(gg / 4.0)) * torch.sigmoid(gg) * (25.0 * torch.tanh(uu / 25.0))
    torch.testing.assert_close(act, want, rtol=1e-6, atol=1e-6)
    assert act[-1].item() <= 4.0 * 25.0

    # Bias steers expert selection, but routing weights normalize UNBIASED sigmoid scores!
    x = torch.randn(1, 16, generator=gen)
    gate_w = torch.zeros(16, 16)
    gate_bias = torch.zeros(16)
    gate_bias[10] = 5.0  # force expert 10 to be picked despite identical zero raw score
    ids, wt = ink.sigmoid_bias_route(x, gate_w, gate_bias, top_k=8)
    assert ids[0, 0].item() == 10
    # Lower-ID tie-break fills remaining 7 slots with 0..6
    assert ids[0, 1:].tolist() == [0, 1, 2, 3, 4, 5, 6]
    # Unbiased sigmoid(0) = 0.5 for all 8 -> uniform 1/8 weights
    torch.testing.assert_close(wt, torch.full((1, 8), 0.125), rtol=1e-6, atol=1e-6)


def test_sliding_ring_and_global_attention_bias_with_sink():
    heads, rel_ext = 2, 4
    rel = torch.arange(heads * rel_ext, dtype=torch.float32).reshape(heads, rel_ext)
    sink = torch.tensor([99.0, -99.0])

    # Sliding ring (window=4) at pos=5: slots hold positions [4, 5, 2, 3] => distances [1, 0, 3, 2]
    b_slide = ink.build_attention_bias(rel, sink, pos=5, sliding=True, window=4)
    assert b_slide.shape == (heads, 5)
    torch.testing.assert_close(b_slide[:, :4], rel[:, [1, 0, 3, 2]])
    torch.testing.assert_close(b_slide[:, 4], sink)

    # Global cache (cache_len=8) at pos=5: slot 0 has distance 5 >= rel_ext -> 0.0; slots 6,7 masked
    b_glob = ink.build_attention_bias(rel, sink, pos=5, sliding=False, cache_len=8)
    assert b_glob.shape == (heads, 9)
    assert b_glob[:, 0].eq(0.0).all() and b_glob[:, 1].eq(0.0).all()
    torch.testing.assert_close(b_glob[:, 2:6], rel[:, [3, 2, 1, 0]])
    assert (b_glob[:, 6:8] < -1e20).all()
    torch.testing.assert_close(b_glob[:, 8], sink)

    # L2 clip & log-length scale
    v = torch.tensor([30.0, 40.0])  # norm 50
    clipped = ink.l2_clip(v, 10.0)
    assert math.isclose(torch.linalg.vector_norm(clipped).item(), 10.0, rel_tol=1e-5)
    assert ink.log_length_scale(100, n_floor=8192, alpha=0.1) == 1.0
    assert math.isclose(
        ink.log_length_scale(16383, n_floor=8192, alpha=0.1),
        1.0 + 0.1 * math.log(2.0),
        rel_tol=1e-6,
    )


def test_family_dispatch_cli_and_worker_passes():
    assert FAMILIES["inkling2_loop"] == "inkling2_loop"
    assert FAMILIES["inkling2_loop_text"] == "inkling2_loop"
    for mt in ("inkling2_loop", "inkling2_loop_text"):
        check_modes(SimpleNamespace(model_type=mt), trace=True)
        with pytest.raises(NotImplementedError):
            check_modes(SimpleNamespace(model_type=mt), speculative=True)

    assert cli._lofi_options(SimpleNamespace(passes=None)) == {}
    assert cli._lofi_options(SimpleNamespace(passes=4)) == {"passes": 4}

    base_load = {
        "type": "load",
        "dir": "/tmp/x",
        "max_seq": 256,
        "trace": False,
        "trace_mb": 0,
        "device_id": 0,
        "kernels": False,
    }
    kind, req = serve_worker._parse_request(json.dumps({**base_load, "passes": 2}).encode())
    assert kind == "request" and req["passes"] == 2
    kind_bad, _ = serve_worker._parse_request(json.dumps({**base_load, "passes": 0}).encode())
    assert kind_bad == "error"
    kind_bool, _ = serve_worker._parse_request(json.dumps({**base_load, "passes": True}).encode())
    assert kind_bool == "error"


@pytest.mark.parametrize("model_type", ["inkling2_loop", "inkling2_loop_text"])
def test_load_forwards_trace_and_passes(monkeypatch, model_type):
    from tensix_runner.models import load

    export = SimpleNamespace(model_type=model_type, config={"model_type": model_type})
    device = object()
    monkeypatch.setattr(ink, "Inkling2Loop", lambda ex, dev, **kw: (ex, dev, kw))
    options = {"max_seq": 64, "trace": True, "passes": 3}
    assert load(export, device, **options) == (export, device, options)
