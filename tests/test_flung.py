# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host unit tests for FLUNG-8B paired RoPE, SwiGLU chunk order, flat quant4.json, and sampling."""

import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from tensix_runner import cli
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, check_modes, flung


def _cfg(**overrides):
    base = {
        "model_type": "flung",
        "d_model": 3584,
        "depth": 34,
        "n_heads": 56,
        "mlp_type": "swiglu",
        "swiglu_mult": 8.0 / 3.0,
        "linear_bias": False,
        "vocab_size": 151936,
        "embed_rep_dim": 3584,
        "embed_scale": 1.2,
        "rep_mode": "embedding",
        "rope_theta": 10000.0,
        "time_embed_dim": 256,
        "flow_map": True,
        "self_conditioning": True,
        "eos_token_id": 151643,
        "pad_token_id": 151643,
    }
    base.update(overrides)
    return base


def test_config_and_refusals():
    c = flung.FlungConfig(_cfg())
    assert (c.dim, c.depth, c.heads, c.head_dim, c.mlp_hidden) == (3584, 34, 56, 64, 9600)
    for bad in (
        {"flow_map": False},
        {"mlp_type": "gelu"},
        {"rep_mode": "simplex"},
        {"d_model": 3584, "n_heads": 64},  # head_dim = 56 not multiple of 32
        {"d_model": 3500, "n_heads": 50},
    ):
        with pytest.raises(NotImplementedError):
            flung.FlungConfig(_cfg(**bad))
    with pytest.raises(NotImplementedError):
        flung.FlungConfig(_cfg(), max_seq=16385)


def test_paired_rope_matches_modeling_flung_apply_rope():
    """Verify paired (2k, 2k+1) complex rotation matches upstream 2x2 matrix form exactly."""
    gen = torch.Generator().manual_seed(7)
    b, h, length, d = 1, 4, 16, 64
    q = torch.randn(b, h, length, d, generator=gen)
    k = torch.randn(b, h, length, d, generator=gen)
    pos = torch.arange(100, 100 + length, dtype=torch.float32).unsqueeze(0)

    # Reference 2x2 rotation matrix from modeling_flung.py
    scale = torch.arange(0, d, 2, dtype=torch.float64) / d
    omega = 1.0 / (10000.0**scale)
    ang = torch.einsum("...n,d->...nd", pos.double(), omega)
    mat = (
        torch.stack([ang.cos(), -ang.sin(), ang.sin(), ang.cos()], dim=-1)
        .reshape(*ang.shape, 2, 2)
        .float()
        .unsqueeze(1)
    )

    def ref_rot(x):
        x_ = x.float().reshape(*x.shape[:-1], -1, 1, 2)
        out = mat[..., 0] * x_[..., 0] + mat[..., 1] * x_[..., 1]
        return out.reshape(*x.shape)

    q_got, k_got = flung.apply_paired_rope_torch(q, k, pos, theta=10000.0)
    torch.testing.assert_close(q_got, ref_rot(q), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(k_got, ref_rot(k), rtol=1e-6, atol=1e-6)


def test_gated_activation_chunk_order():
    x = torch.tensor([[[1.5, -2.0, 3.0, 4.0]]])
    got = flung.gated_activation_torch(x)
    want = F.silu(x[..., :2]) * x[..., 2:]
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert not torch.allclose(got, F.silu(x[..., 2:]) * x[..., :2])


def test_parse_flat_quant4_formats():
    manifest = {
        "formats": {
            "self_cond_proj.weight": "bfloat8_b",
            "blocks.0.attn.qkv.weight": "bfloat4_b",
        }
    }
    parsed = flung.parse_flat_formats(manifest)
    assert parsed == {"self_cond_proj.weight": "bfp8", "blocks.0.attn.qkv.weight": "bfp4"}
    with pytest.raises(ExportError):
        flung.parse_flat_formats({})
    with pytest.raises(ExportError):
        flung.parse_flat_formats({"formats": {"x": "fp8"}})


def test_semi_ar_block_padding_and_block_causal_mask():
    assert flung.prompt_pad_offset(128) == 0
    assert flung.prompt_pad_offset(1) == 127
    assert flung.prompt_pad_offset(130) == 126
    mask = flung.block_causal_mask(256, block_size=128)
    assert mask[:128, :128].all()
    assert not mask[:128, 128:].any()
    assert mask[128:, :].all()


def test_sde_backtrack_euler_and_stable_stop_deterministic():
    """Match generation_flung.py's exact SDE backtrack, arrival/Euler update, and stable_stop."""
    gen = torch.Generator().manual_seed(1973)
    shape = (1, 4, 8)
    steps = 6
    # Prepare fixed Gaussian draws: init + per-step (backtrack, fresh)
    draws = [torch.randn(shape, generator=gen) for _ in range(1 + 2 * steps)]
    seen = []

    def step_fn(x, t, t_next, hint):
        seen.append((round(t, 6), round(t_next, 6), float(hint.abs().sum())))
        # Deterministic logits that stabilize at step 2 onward (same argmax across steps 2,3,4,5)
        step_idx = len(seen) - 1
        logits = torch.zeros(1, 4, 10)
        target = 1 if step_idx == 0 else 7
        logits[..., target] = 5.0
        r = torch.full_like(x, 0.25)
        return logits, r

    def clean_est(logits):
        return torch.ones(shape) * float(logits.argmax(-1).float().mean())

    ids, n_fwd = flung.sample_block_deterministic(
        step_fn, clean_est, shape, draws, steps=steps, stable_stop=2
    )
    assert ids.tolist() == [[7, 7, 7, 7]]
    # Step 0 -> 1, step 1 -> 7 (unchanged=0), step 2 -> 7 (unchanged=1), step 3 -> 7 (unchanged=2 => stop!)
    assert n_fwd == 4
    # First step has hint=0; subsequent steps have non-zero self-conditioning hint.
    assert seen[0][2] == 0.0 and seen[1][2] > 0.0

    # Verify exact SDE backtrack formula directly
    x0 = torch.ones(1, 2, 4)
    z = torch.full((1, 2, 4), 2.0)
    xs, s = flung.sde_backtrack_step(x0, 0.5, 0.4, z, gamma=5.0)
    a = 1.0 - 5.0 * 0.1
    want_s = 1.0 - a * 0.5
    want_std = math.sqrt(want_s * want_s - (a * 0.5) ** 2)
    torch.testing.assert_close(xs, a * x0 + want_std * z)
    assert math.isclose(s, want_s)
    assert flung.strip_empty_think("<think>\n\n</think>\n\nHello") == "Hello"


def test_export_and_cli_host_check_flung(tmp_path):
    """Export reads flat FLUNG quant4.json and `tensix-runner check --host` verifies all grids."""
    assert FAMILIES["flung"] == "flung"
    check_modes(SimpleNamespace(model_type="flung"), trace=True)
    with pytest.raises(NotImplementedError):
        check_modes(SimpleNamespace(model_type="flung"), speculative=True)

    (tmp_path / "config.json").write_text(json.dumps(_cfg(depth=2)))
    formats = {
        "blocks.0.mod1.lin.weight": "bfloat4_b",
        "blocks.0.attn.qkv.weight": "bfloat4_b",
        "blocks.1.mlp.2.weight": "bfloat4_b",
        "self_cond_proj.weight": "bfloat8_b",
        "flow_velocity_head.weight": "bfloat8_b",
    }
    (tmp_path / "quant4.json").write_text(json.dumps({"variant": "bfp4", "formats": formats}))
    tensors = {k: torch.ones((32, 32), dtype=torch.bfloat16) for k in formats}
    tensors["embed_table.weight"] = torch.ones((64, 32), dtype=torch.bfloat16)
    tensors["output_head.proj.weight"] = torch.ones((64, 32), dtype=torch.bfloat16)
    save_file(tensors, str(tmp_path / "model.safetensors"))

    ex = Export(tmp_path)
    try:
        assert ex.model_type == "flung"
        assert ex.embed_name == "embed_table.weight"
        assert ex.head_name == "output_head.proj.weight"
        assert ex.head_format == "bf16"
        assert len(list(ex.matrices())) == len(formats)
        assert len(list(ex.matrices({0}))) == 2
    finally:
        ex.close()

    assert cli.main(["check", str(tmp_path), "--host"]) == 0
    assert cli.main(["check", str(tmp_path), "--host", "--layers", "0"]) == 0


def test_denoise_schedules_sde_table_and_p2_pareto_detection():
    assert flung.resolve_denoise_steps("fast") == 15
    assert flung.resolve_denoise_steps("balanced") == 32
    assert flung.resolve_denoise_steps("default") == 64
    assert flung.resolve_denoise_steps(15) == 15
    for bad in ("turbo", 1, 0, True):
        with pytest.raises(ValueError):
            flung.resolve_denoise_steps(bad)

    for name, want in (("fast", 15), ("balanced", 32), ("default", 64)):
        sched = flung.sde_schedule(name)
        assert len(sched) == want + 1
        assert sched[0] == (0.0, None)
        assert sched[1][0] == pytest.approx(1.0)
        assert sched[-1][1] == pytest.approx(flung.T_MIN)
        tbl = flung.build_sde_coeff_table(name, 32)
        assert tbl.shape == (want, 128) and tbl.dtype == torch.bfloat16
        assert torch.isfinite(tbl.float()).all()

    pareto_formats = {}
    for i in range(34):
        pareto_formats[f"blocks.{i}.attn.qkv.weight"] = "bfp8"
        pareto_formats[f"blocks.{i}.attn.proj.weight"] = "bfp8"
        mlp_fmt = "bfp8" if i in flung.P2_PARETO_BFP8_LAYERS else "bfp4"
        pareto_formats[f"blocks.{i}.mlp.0.weight"] = mlp_fmt
        pareto_formats[f"blocks.{i}.mlp.2.weight"] = mlp_fmt
    assert flung.is_p2_pareto_formats(pareto_formats)
    all_bfp8 = {k: "bfp8" for k in pareto_formats}
    assert not flung.is_p2_pareto_formats(all_bfp8)
    all_bfp4 = {k: "bfp4" for k in pareto_formats}
    assert not flung.is_p2_pareto_formats(all_bfp4)


def test_flung_kernels_helper_disabled():
    from tensix_runner import kernels

    kernels.disable()
    assert kernels.flung_ops() is None


def test_flung_pcc_counts_ties_and_differences():
    from tensix_runner import flung_pcc

    want = torch.zeros(4, 8, dtype=torch.float64)
    want[:, 3] = 1.0  # reference argmax 3 at every position
    want[1, 5] = 1.0 - 2.0**-9  # within one bf16 step of the maximum: a tie
    want[2, 6] = 0.5  # half a logit below: a real difference
    dev_ids = torch.tensor([3, 5, 6, 3])
    assert flung_pcc.compare_step(dev_ids, want) == (2, 1, 1)
    assert flung_pcc.pcc(want, want) == pytest.approx(1.0)


def test_flung_pcc_refuses_layers(monkeypatch):
    from tensix_runner import flung_pcc

    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    with pytest.raises(NotImplementedError, match="denoising steps"):
        flung_pcc.check(
            SimpleNamespace(config={}), SimpleNamespace(layers="0,1", greedy=0, prefill=32)
        )


@pytest.mark.device
def test_top_p_on_device_matches_generation_flung(device):
    """Flung._top_p_device keeps the same tokens as generation_flung.top_p_mask (here top_p_filter)."""
    import ttnn

    torch.manual_seed(5)
    # distinct values exact in bfloat16 (no tie at a threshold, where the device keeps every tied token): steps of
    # 1/16 up to 16 for sharp rows and of 1/64 up to 4 for flat ones, each row a random permutation
    rows = [torch.randperm(256).float() * (0.0625 if r % 2 else 0.015625) for r in range(32)]
    logits = torch.stack(rows).reshape(1, 1, 32, 256).to(torch.bfloat16)
    for top_p in (0.9, 0.5):
        t = ttnn.from_torch(logits, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        want = flung.top_p_filter(logits.float(), top_p)
        for candidates in (32, 256):  # a narrow candidate set takes the sort for the flat rows
            masked, _ = flung.Flung._top_p_device(t, top_p, candidates)
            got = ttnn.to_torch(masked).float()
            assert torch.equal(torch.isinf(got), torch.isinf(want)), (top_p, candidates)
            kept = ~torch.isinf(want)
            assert torch.equal(got[kept], logits.float()[kept])


@pytest.mark.parametrize("lut", [False, True])
def test_forward_block_reuses_activated_time_condition(monkeypatch, lut):
    from contextlib import nullcontext

    from tensix_runner import device

    activations, seen = [], []
    tt = SimpleNamespace(
        silu=lambda x: activations.append(x) or torch.nn.functional.silu(x),
        layer_norm=lambda x, **kw: x,
        L1_MEMORY_CONFIG="l1",
        DRAM_MEMORY_CONFIG="dram",
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(flung.ops, "compute_config", lambda *a, **kw: None)
    model = object.__new__(flung.Flung)
    model.head = None
    model._embed_inputs = lambda x, _: x
    model._time_cond = lambda t, _: t
    model._decode_plan = SimpleNamespace(
        kernel_scope=lambda n: nullcontext(), l1=SimpleNamespace(ordinary=1234)
    )

    def layer(h, c_act, rope, **kw):
        seen.append((device.decode_planned(), c_act))
        return h, (None, None)

    model.layers = {i: SimpleNamespace(forward=layer) for i in range(34)}
    cond = torch.randn(1, 1, 1, 64).bfloat16()
    for planned, fn in enumerate((model.forward_block, model._denoise_forward)):
        seen.clear()
        fn(None, cond, None, rope_tables=(), static_step0=lut)
        assert len(seen) == 34 and all(active == planned and c is seen[0][1] for active, c in seen)
        if lut:
            assert not activations and seen[0][1] is None
        else:
            assert len(activations) == planned + 1
            assert torch.equal(seen[0][1], torch.nn.functional.silu(cond))
        assert not device.decode_planned()
