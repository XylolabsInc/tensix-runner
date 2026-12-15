# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host algebraic and contract tests for GR00T-N1.7-3B with zero-RM pure-TILE AlternateVLDiT."""

import json
import math

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from tensix_runner import cli
from tensix_runner.export import Export
from tensix_runner.models import FAMILIES
from tensix_runner.models import gr00t_n17 as gr00t


def _base_config():
    return {
        "model_type": "Gr00tN1d7",
        "select_layer": 16,
        "use_alternate_vl_dit": True,
        "use_future_tokens": False,
        "num_inference_timesteps": 4,
        "num_timestep_buckets": 1000,
        "backbone_embedding_dim": 2048,
        "hidden_size": 1024,
        "max_seq_len": 1024,
        "action_horizon": 40,
        "max_action_dim": 132,
        "max_state_dim": 132,
        "max_num_embodiments": 32,
        "vl_self_attention_cfg": {
            "num_layers": 4,
            "num_attention_heads": 32,
            "attention_head_dim": 64,
        },
        "diffusion_model_cfg": {
            "num_layers": 32,
            "num_attention_heads": 32,
            "attention_head_dim": 48,
            "interleave_self_attention": True,
            "norm_type": "ada_norm",
            "output_dim": 1024,
        },
    }


def test_config_validation_and_refusals():
    c = gr00t.Gr00tConfig(_base_config())
    assert c.dit_width == 1536 and c.dit_padded_width == 2048
    for eid in (0, 17, 31):
        c.validate_eid(eid)
    for bad_eid in (-1, 32, True):
        with pytest.raises(NotImplementedError):
            c.validate_eid(bad_eid)
    for override in (
        {"select_layer": 12},
        {"use_alternate_vl_dit": False},
        {"use_future_tokens": True},
        {"num_inference_timesteps": 0},
    ):
        with pytest.raises(NotImplementedError):
            gr00t.Gr00tConfig({**_base_config(), **override})
    for name in ("safe", "lofi", "turbo"):
        spec = gr00t.resolve_profile(name)
        assert spec.name == name
    with pytest.raises(ValueError, match="profile"):
        gr00t.resolve_profile("invalid")


def test_head_dim_48_to_64_zero_padded_attention_matches_unpadded():
    """Zero-padding head_dim 48->64 in Q, K, V and to_out.0 is algebraically exact (max_abs < 1e-6)."""
    gen = torch.Generator().manual_seed(42)
    heads, d, dp, s_q, s_kv, d_in = 32, 48, 64, 41, 64, 1536
    scale = d_in**-0.5
    x_q = torch.randn(1, s_q, d_in, generator=gen) * 0.5
    x_kv = torch.randn(1, s_kv, d_in, generator=gen) * 0.5
    wq = torch.randn(heads * d, d_in, generator=gen) * scale
    wk = torch.randn(heads * d, d_in, generator=gen) * scale
    wv = torch.randn(heads * d, d_in, generator=gen) * scale
    wo = torch.randn(d_in, heads * d, generator=gen) * scale
    bq = torch.randn(heads * d, generator=gen) * scale
    bk = torch.randn(heads * d, generator=gen) * scale
    bv = torch.randn(heads * d, generator=gen) * scale
    bo = torch.randn(d_in, generator=gen) * scale

    # Reference unpadded head_dim=48 attention
    q_ref = F.linear(x_q, wq, bq).view(1, s_q, heads, d).transpose(1, 2)
    k_ref = F.linear(x_kv, wk, bk).view(1, s_kv, heads, d).transpose(1, 2)
    v_ref = F.linear(x_kv, wv, bv).view(1, s_kv, heads, d).transpose(1, 2)
    scores_ref = (q_ref @ k_ref.transpose(-2, -1)) * (d**-0.5)
    a_ref = (scores_ref.softmax(dim=-1) @ v_ref).transpose(1, 2).reshape(1, s_q, heads * d)
    out_ref = F.linear(a_ref, wo, bo)

    # Padded head_dim=64 fused path
    wq_p = gr00t.pad_dit_qkv_weight(wq, heads, d, dp)
    bq_p = gr00t.pad_dit_qkv_bias(bq, heads, d, dp)
    kv_w, kv_b = gr00t.fuse_dit_cross_kv(wk, bk, wv, bv, heads, d, dp)
    wo_p = gr00t.pad_dit_out_weight(wo, heads, d, dp)

    q_p = (x_q @ wq_p + bq_p).view(1, s_q, heads, dp).transpose(1, 2)
    kv_p = x_kv @ kv_w + kv_b
    k_p, v_p = kv_p.chunk(2, dim=-1)
    k_p = k_p.view(1, s_kv, heads, dp).transpose(1, 2)
    v_p = v_p.view(1, s_kv, heads, dp).transpose(1, 2)
    scores_p = (q_p @ k_p.transpose(-2, -1)) * (d**-0.5)  # scale stays 48**-0.5!
    a_p = (scores_p.softmax(dim=-1) @ v_p).transpose(1, 2).reshape(1, s_q, heads * dp)
    out_p = a_p @ wo_p + bo

    assert (out_p - out_ref).abs().max().item() < 1e-6


def test_persistent_64_row_dit_matches_41_row_unpadded():
    """Persistent 64-row padded DiT with dit_sa_keep matches 41-row unpadded DiT on rows 0..40."""
    gen = torch.Generator().manual_seed(99)
    heads, d, dp, width = 4, 48, 64, 192
    sa_41 = torch.randn(1, 41, width, generator=gen)
    sa_64 = torch.cat([sa_41, torch.zeros(1, 23, width)], dim=1)
    wq = torch.randn(width, width, generator=gen) * 0.05
    wk = torch.randn(width, width, generator=gen) * 0.05
    wv = torch.randn(width, width, generator=gen) * 0.05
    bq, bk, bv = [torch.randn(width, generator=gen) * 0.05 for _ in range(3)]
    wo = torch.randn(width, width, generator=gen) * 0.05

    masks = gr00t.build_dit_masks(96, [1] * 64 + [0] * 32, action_horizon=40)
    sa_keep = masks["dit_sa_keep"]
    assert tuple(sa_keep.shape) == (1, 1, 64, 64)
    assert sa_keep[..., :41].eq(1.0).all() and sa_keep[..., 41:].eq(0.0).all()

    # Unpadded 41-row self-attention
    q41 = F.linear(sa_41, wq, bq).view(1, 41, heads, d).transpose(1, 2)
    k41 = F.linear(sa_41, wk, bk).view(1, 41, heads, d).transpose(1, 2)
    v41 = F.linear(sa_41, wv, bv).view(1, 41, heads, d).transpose(1, 2)
    a41 = ((q41 @ k41.transpose(-2, -1)) * (d**-0.5)).softmax(-1) @ v41
    out41 = F.linear(a41.transpose(1, 2).reshape(1, 41, width), wo)

    # Padded 64-row fused QKV self-attention with head_dim 48->64
    qkv_w, qkv_b = gr00t.fuse_dit_self_qkv(wq, bq, wk, bk, wv, bv, heads, d, dp)
    wo_p = gr00t.pad_dit_out_weight(wo, heads, d, dp)
    qkv = sa_64 @ qkv_w + qkv_b
    q64, k64, v64 = [p.view(1, 64, heads, dp).transpose(1, 2) for p in qkv.chunk(3, dim=-1)]
    scores64 = (q64 @ k64.transpose(-2, -1)) * (d**-0.5) + (sa_keep - 1.0) * 1e30
    a64 = (scores64.softmax(-1) @ v64).transpose(1, 2).reshape(1, 64, heads * dp)
    out64 = a64 @ wo_p
    assert (out64[:, :41, :] - out41).abs().max().item() < 1e-6


def test_split_action_encoder_w2_matches_concat():
    """Split ae2_a_w + precomputed ae2_tau_b[step] matches concat(a_emb, tau_emb) @ W2 + b2."""
    gen = torch.Generator().manual_seed(13)
    width = 64
    w2 = torch.randn(2 * width, width, generator=gen) * 0.1
    b2 = torch.randn(width, generator=gen) * 0.1
    a_emb = torch.randn(1, 40, width, generator=gen)
    tau_embs = [gr00t.sinusoidal_embedding((s / 4.0) * 1000.0, width) for s in range(4)]
    ae2_a_w, tau_biases = gr00t.split_action_encoder_w2(w2, b2, tau_embs)
    for step, tau in enumerate(tau_embs):
        tau_rep = tau.reshape(1, 1, width).expand(1, 40, width)
        ref = torch.cat([a_emb, tau_rep], dim=-1) @ w2 + b2
        got = a_emb @ ae2_a_w + tau_biases[step]
        assert (got - ref).abs().max().item() < 1e-5


def test_adanorm_ordering_block_vs_proj_out_1():
    """Block AdaNorm uses (scale, shift) while proj_out_1 uses swapped (shift, scale)."""
    x = torch.tensor([[[1.0, -1.0, 2.0, -2.0]]])
    ada = torch.tensor([[[0.5, 0.25, -0.5, 0.0, 10.0, 20.0, 30.0, 40.0]]])
    # Block AdaNorm: first half is scale, second half is shift
    b_scale_p1, b_shift = gr00t.block_adanorm_params(ada)
    ln_b = F.layer_norm(x, (4,), eps=1e-5)
    got_b = ln_b * b_scale_p1 + b_shift
    want_b = ln_b * (1.0 + ada[..., :4]) + ada[..., 4:]
    torch.testing.assert_close(got_b, want_b, rtol=0, atol=0)

    # Output proj_out_1: first half is shift, second half is scale (swapped!)
    o_scale_p1, o_shift = gr00t.proj_out_adanorm_params(ada)
    ln_o = F.layer_norm(x, (4,), eps=1e-6)
    got_o = ln_o * o_scale_p1 + o_shift
    want_o = ln_o * (1.0 + ada[..., 4:]) + ada[..., :4]
    torch.testing.assert_close(got_o, want_o, rtol=0, atol=0)
    assert not torch.allclose(got_b, got_o)


def test_presliced_rope_halves_bit_exact():
    """Pre-sliced RoPE 4-tuple matches runtime cos/sin rotate_half bit-for-bit."""
    gen = torch.Generator().manual_seed(55)
    x = torch.randn(1, 8, 32, 128, generator=gen)
    ang = torch.randn(1, 1, 32, 64, generator=gen)
    emb = torch.cat([ang, ang], dim=-1)
    cos, sin = emb.cos(), emb.sin()
    rotate_half = torch.cat([-x[..., 64:], x[..., :64]], dim=-1)
    ref = x * cos + rotate_half * sin
    got = gr00t.apply_rope_presliced_torch(x, gr00t.preslice_rope_halves(cos, sin))
    assert torch.equal(got, ref)


def test_alternating_cross_attention_parity_and_euler_integration():
    kinds = [gr00t.cross_attention_mask_kind(bi) for bi in range(8)]
    assert kinds == [
        "non_image",
        "self",
        "image",
        "self",
        "non_image",
        "self",
        "image",
        "self",
    ]
    masks = gr00t.build_dit_masks(96, [0] * 10 + [1] * 64 + [0] * 22, action_horizon=40)
    assert masks["dit_img_keep"][0, 0, 0, 10:74].eq(1.0).all()
    assert masks["dit_non_img_keep"][0, 0, 0, :10].eq(1.0).all()
    assert masks["dit_non_img_keep"][0, 0, 0, 74:96].eq(1.0).all()
    assert (masks["dit_img_keep"] + masks["dit_non_img_keep"])[..., :96].eq(1.0).all()

    actions = torch.zeros(1, 40, 132)
    vel = torch.full((1, 40, 132), 2.0)
    for _ in range(4):
        actions = gr00t.euler_step_update(actions, vel, num_inference_timesteps=4)
    assert math.isclose(actions[0, 0, 0].item(), 2.0)


def test_vision_pos_embed_rope_and_image_scatter():
    """Bilinear pos_embed interpolation, 2D axial vision RoPE halves, and pure-TILE image scatter."""
    side = 48
    pos_table = torch.arange(side * side * 8, dtype=torch.float32).reshape(side * side, 8)
    interp = gr00t.interpolate_vis_pos_embed(pos_table, 16, 16)
    assert interp.shape == (1, 256, 8)
    # Top-left patch (row=0, col=0) is index 0 in merge order and aligns exactly with corner (0, 0).
    torch.testing.assert_close(interp[0, 0], pos_table[0])
    # Bottom-right patch (row=15, col=15) is the last patch (255) in merge order and aligns with (47, 47).
    torch.testing.assert_close(interp[0, 255], pos_table[-1])

    halves = gr00t.build_vis_rope_halves(16, 16, 64)
    assert all(tuple(h.shape) == (1, 1, 256, 32) for h in halves)
    x = torch.randn(1, 16, 256, 64)
    rot = gr00t.apply_rope_presliced_torch(x, halves)
    assert rot.shape == x.shape
    # Pure rotation preserves L2 norm per head token.
    torch.testing.assert_close(rot.norm(dim=-1), x.norm(dim=-1), rtol=1e-5, atol=1e-5)

    mask = [0] * 5 + [1] * 4 + [0] * 3
    scatter, txt_keep, n_img = gr00t.build_image_scatter(12, mask)
    assert n_img == 4 and tuple(scatter.shape) == (1, 12, 4) and tuple(txt_keep.shape) == (1, 12, 1)
    text_h = torch.ones(1, 12, 6) * 2.0
    img_h = torch.arange(24, dtype=torch.float32).reshape(1, 4, 6) + 10.0
    spliced = text_h * txt_keep + scatter @ img_h
    torch.testing.assert_close(spliced[0, :5], text_h[0, :5])
    torch.testing.assert_close(spliced[0, 5:9], img_h[0])
    torch.testing.assert_close(spliced[0, 9:], text_h[0, 9:])


def test_trace_capture_cleanup_guard():
    """forward_traced closes and releases the trace on exception and replays cleanly on success."""
    events = []

    class FakeTT:
        def begin_trace_capture(self, dev, cq_id=0):
            events.append(("begin", cq_id))
            return 77

        def end_trace_capture(self, dev, tid, cq_id=0):
            events.append(("end", tid, cq_id))

        def release_trace(self, dev, tid):
            events.append(("release", tid))

        def execute_trace(self, dev, tid, cq_id=0, blocking=False):
            events.append(("exec", tid, blocking))

    model = gr00t.Gr00tN1d7.__new__(gr00t.Gr00tN1d7)
    model.tt = FakeTT()
    model.device = "fake-dev"
    model._trace_id = None

    def fail_forward(*_a, **_kw):
        raise RuntimeError("boom")

    model.forward = fail_forward
    with pytest.raises(RuntimeError, match="boom"):
        model.forward_traced()
    assert model._trace_id is None
    assert events == [("begin", 0), ("end", 77, 0), ("release", 77)]

    events.clear()
    sentinel = torch.zeros(1, 40, 132)
    model.forward = lambda *_a, **_kw: sentinel
    assert model.forward_traced() is sentinel
    assert model._trace_id == 77
    assert model.forward_traced() is sentinel
    assert events == [("begin", 0), ("end", 77, 0), ("exec", 77, False)]
    model.release_trace()
    assert model._trace_id is None and events[-1] == ("release", 77)


def test_export_and_cli_host_check_gr00t(tmp_path):
    """Export and `tensix-runner check --host` work on Gr00tN1d7 with and without quant4.json."""
    assert FAMILIES["Gr00tN1d7"] == "gr00t_n17"
    bfp4_dir = tmp_path / "bfp4"
    bfp4_dir.mkdir()
    (bfp4_dir / "config.json").write_text(json.dumps(_base_config()))
    # Powers of two are exact on every BFP4/BFP8 grid
    names = (
        "backbone.model.model.visual.blocks.0.attn.qkv.weight",
        "backbone.model.model.language_model.layers.0.self_attn.q_proj.weight",
        "action_head.vl_self_attention.transformer_blocks.0.attn1.to_q.weight",
        "action_head.model.transformer_blocks.0.attn1.to_q.weight",
        "action_head.model.proj_out_2.weight",  # unquantized -> skipped by check
    )
    tensors = {k: torch.ones((32, 32), dtype=torch.bfloat16) for k in names}
    save_file(tensors, str(bfp4_dir / "model.safetensors"))

    ex = Export(bfp4_dir)
    try:
        assert ex.model_type == "Gr00tN1d7"
        assert len(ex.gr00t_formats) == 4
        assert all(fmt == "bfp4" for fmt in ex.gr00t_formats.values())
    finally:
        ex.close()
    assert cli.main(["check", str(bfp4_dir), "--host"]) == 0

    # Also test explicit quant4.json override
    (bfp4_dir / "quant4.json").write_text(
        json.dumps(
            {
                "variant": "bfp8",
                "formats": {k: "bfloat8_b" for k in tensors if gr00t.is_quantized_matrix(k)},
            }
        )
    )
    ex2 = Export(bfp4_dir)
    try:
        assert all(fmt == "bfp8" for fmt in ex2.gr00t_formats.values())
    finally:
        ex2.close()
    assert cli.main(["check", str(bfp4_dir), "--host"]) == 0
