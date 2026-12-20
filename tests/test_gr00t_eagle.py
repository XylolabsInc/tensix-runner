# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Checkpoint layouts, device packing, time encodings and action rows for GR00T N1 through N1.6."""

import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch
from conftest import write_export
from safetensors.torch import save_file

from tensix_runner import cli, models
from tensix_runner.bfp import bfp, on_grid
from tensix_runner.export import Export, ExportError
from tensix_runner.models import gr00t_eagle as eagle

TYPES = ["Gr00tN1d6", "gr00t_n1_5", "gr00t_n1"]
DIT = "action_head.model.transformer_blocks.0."


@pytest.mark.parametrize("kind", TYPES)
def test_projections_and_grid(tmp_path, kind, capsys):
    cfg = {"model_type": kind}
    spec = eagle.resolve_spec(cfg)
    root = tmp_path / "bfp4"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(cfg))
    lm = spec.backbone_prefix + "language_model.model.layers.0.self_attn.q_proj.weight"
    connector = spec.backbone_prefix + (
        "mlp1.0.weight" if kind == "gr00t_n1_5" else "mlp1.1.weight"
    )
    names = [lm, connector, DIT + "attn1.to_v.weight"]
    if spec.backbone_linear_out:
        names.append("backbone.linear.weight")
    if spec.vl_sa_layers:
        names.append("action_head.vl_self_attention.transformer_blocks.0.ff.net.2.weight")
    tensors = {k: torch.ones(32, 64, dtype=torch.bfloat16) for k in names}
    tensors[DIT + "norm1.linear.weight"] = torch.zeros(32, 64)
    if kind == "gr00t_n1":
        save_file(tensors, root / "model.safetensors")
    else:
        write_export(root, tensors, {}, cfg, variant="bfp4")
    ex = Export(root)
    try:
        assert ex.prefix == spec.backbone_prefix + "language_model.model."
        assert ex.gr00t_formats == dict.fromkeys(names, "bfp4")
        assert ex.formats == {(0, "self_attn.q_proj"): "bfp4"}
        assert torch.equal(ex.get(lm), tensors[lm])
    finally:
        ex.close()
    assert cli.main(["check", str(root), "--host", "--layers", "0"]) == 0
    assert "1 of 1 matrices exact" in capsys.readouterr().out


def test_original_input_channel_grid_and_native_formats(tmp_path):
    gen = torch.Generator().manual_seed(5)
    linear = DIT + "attn1.to_k.weight"
    w = bfp(torch.randn(32, 64, generator=gen), 7).bfloat16()
    assert not on_grid(w, "bfp8")
    root = tmp_path / "bfp8"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"model_type": "Gr00tN1d6"}))
    save_file({linear: w}, root / "model.safetensors")
    ex = Export(root)
    try:
        assert ex.gr00t_formats[linear] == "bf16"
        assert torch.equal(ex.get(linear), w)
    finally:
        ex.close()
    (root / "quant4.json").write_text(json.dumps({"formats": {linear: "bfloat8_b"}}))
    assert cli.main(["check", str(root), "--host"]) == 1


def test_per_layer_precision_and_conflicts(tmp_path):
    name = "backbone.eagle_model.language_model.model.layers.0.self_attn.q_proj.weight"
    root = write_export(
        tmp_path,
        {name: torch.ones(32, 32)},
        {"0": {"self_attn.q_proj": {"format": "bfp8"}}},
        {"model_type": "gr00t_n1_5"},
        variant="bfp4",
    )
    ex = Export(root)
    try:
        assert ex.gr00t_formats == {name: "bfp8"}
        manifest = {**ex.manifest, "formats": {name: "bf16"}}
    finally:
        ex.close()
    (root / "quant4.json").write_text(json.dumps(manifest))
    with pytest.raises(ExportError, match="conflicting GR00T formats"):
        Export(root)


def test_fused_projections_keep_declared_precision(tmp_path):
    keys = [DIT + f"attn1.to_{p}.weight" for p in "qkv"]
    root = write_export(
        tmp_path,
        {k: torch.ones(32, 32) for k in keys},
        {},
        {"model_type": "gr00t_n1"},
        variant="bfp8",
        formats={keys[0]: "bf16"},
    )
    ex = Export(root)
    try:
        model = object.__new__(eagle.Gr00tEagleDiT)
        model.export = ex
        pattern = DIT + "attn1.to_{}.weight"
        assert model._fused_fmt(pattern, "kv") == "bfp8"
        with pytest.raises(ExportError, match="mixed formats"):
            model._fused_fmt(pattern, "qkv")
        with pytest.raises(ExportError, match="override"):
            models.load(ex, None, wfmt="bfp4")
    finally:
        ex.close()


def test_act_validates_inputs_before_opening_device(tmp_path):
    root = write_export(
        tmp_path,
        {DIT + "attn1.to_k.weight": torch.ones(32, 32)},
        {},
        {"model_type": "gr00t_n1"},
    )
    path = tmp_path / "obs.safetensors"
    obs = {"state": torch.zeros(1, 1, 64), "init_noise": torch.zeros(1, 16, 32)}
    args = ["act", str(root), str(path), str(tmp_path / "actions.safetensors")]
    save_file(obs, path)
    with pytest.raises(ValueError, match="provide backbone_features"):
        cli.main(args)
    obs.update(pixel_values=torch.zeros(1, 256, 588), input_ids=torch.full((1, 96), -1))
    save_file(obs, path)
    with pytest.raises(ValueError, match="outside the embedding vocabulary"):
        cli.main(args)


def test_reject_conflicting_configuration():
    with pytest.raises(ExportError, match="variant"):
        eagle.resolve_spec({"model_type": "gr00t_n1", "gr00t_variant": "n1.5-3b"})
    with pytest.raises(ExportError, match="num_layers"):
        eagle.resolve_spec(
            {
                "model_type": "gr00t_n1_5",
                "action_head_cfg": {"diffusion_model_cfg": {"num_layers": 32}},
            }
        )
    with pytest.raises(ExportError, match="positive integer"):
        eagle.EagleConfig({"model_type": "Gr00tN1d6", "num_inference_timesteps": 0})
    with pytest.raises(ExportError, match="embodiment"):
        eagle.EagleConfig({"model_type": "gr00t_n1"}).validate_eid(-1)


def test_time_encodings_and_integer_buckets():
    cfg = eagle.EagleConfig({"model_type": "gr00t_n1"})
    assert [cfg.bucket(i) for i in range(4)] == [0, 62, 125, 187]
    act = eagle.time_table(cfg, 1536, action=True)
    dit = eagle.time_table(cfg, 256, action=False)
    assert act[0, 0] == 0 and act[0, 768] == 1
    assert dit[0, 0] == 1 and dit[0, 128] == 0
    assert act[1, 0].item() == pytest.approx(math.sin(62))
    assert dit[1, -1].item() == pytest.approx(math.sin(62 / 10000), abs=1e-7)


def test_nonstandard_sequence_needs_explicit_mask():
    ex = SimpleNamespace(config={"model_type": "Gr00tN1d6"})
    with pytest.raises(ExportError, match="image_token_mask"):
        eagle.Gr00tEagleDiT(ex, None, seq_len_vl=128)
    with pytest.raises(ExportError, match="both image and text"):
        eagle.Gr00tEagleDiT(ex, None, seq_len_vl=64, image_token_mask=[1] * 64)


@pytest.mark.parametrize("kind", TYPES)
def test_device_loader_and_action_rows(tmp_path, kind, monkeypatch):
    """Run the action loop on a tiny identity decoder with a stored two-embodiment checkpoint."""
    future = 2 if kind == "gr00t_n1_5" else 0
    overrides = {
        "dit_hidden": 32,
        "dit_heads": 1,
        "dit_head_dim": 32,
        "dit_out_dim": 32,
        "dit_cross_dim": 32,
        "dit_layers": 0,
        "vl_sa_layers": 0,
        "state_dim": 32,
        "action_dim": 32,
        "action_horizon": 3,
        "future_tokens": future,
        "num_steps": 2,
    }
    config = {"model_type": kind, "eagle_overrides": overrides}
    data = {}
    for name in [
        "state_encoder.layer1",
        "state_encoder.layer2",
        "action_encoder.W1",
        "action_encoder.W2",
        "action_encoder.W3",
        "action_decoder.layer1",
        "action_decoder.layer2",
    ]:
        width = 64 if name == "action_encoder.W2" else 32
        w = torch.zeros(2, width, 32)
        w[1, :32] = torch.eye(32)
        if width == 64:
            w[1, 32:] = torch.eye(32)
        data["action_head." + name + ".W"] = w
        data["action_head." + name + ".b"] = torch.zeros(2, 32)
    data["action_head.position_embedding.weight"] = (
        torch.arange(3.0)[:, None].expand(3, 32).contiguous()
    )
    if future:
        data["action_head.future_tokens.weight"] = torch.full((future, 32), 10.0)
    if kind != "gr00t_n1":
        data["action_head.vlln.weight"] = torch.ones(32)
        data["action_head.vlln.bias"] = torch.zeros(32)
    for key, width, out in [
        ("timestep_encoder.timestep_embedder.linear_1", 256, 32),
        ("timestep_encoder.timestep_embedder.linear_2", 32, 32),
        ("proj_out_1", 32, 64),
        ("proj_out_2", 32, 32),
    ]:
        data["action_head.model." + key + ".weight"] = torch.zeros(out, width)
        data["action_head.model." + key + ".bias"] = torch.zeros(out)
    data[DIT + "attn1.to_q.weight"] = torch.ones(32, 32)
    ex = Export(write_export(tmp_path, data, {}, config))
    grid = SimpleNamespace(x=3, y=2)
    device = SimpleNamespace(compute_with_storage_grid_size=lambda: grid)
    calls = []

    def upload(x, *, dtype, layout, device, memory_config):
        calls.append((x.clone(), dtype, layout, memory_config))
        return x.float()

    tt = SimpleNamespace(
        as_tensor=upload,
        DRAM_MEMORY_CONFIG="dram",
        TILE_LAYOUT="tile",
        CoreGrid=SimpleNamespace,
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        bfloat4_b="bfp4",
        bfloat8_b="bfp8",
        BufferType=SimpleNamespace(DRAM=1),
        get_memory_view=lambda *_: SimpleNamespace(num_banks=8, total_bytes_free_per_bank=2**30),
        silu=torch.nn.functional.silu,
        typecast=lambda x, dtype: x.to(dtype),
        add=torch.add,
        concat=torch.cat,
        relu=torch.relu,
        slice=lambda x, starts, ends: x[:, starts[1] : ends[1], : ends[2]],
        deallocate=lambda _: None,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)

    def matmul(self, x, w, bias=None, **kw):
        return x @ w if bias is None else x @ w + bias

    monkeypatch.setattr(eagle.Gr00tEagleDiT, "_matmul", matmul)
    monkeypatch.setattr(eagle.Gr00tEagleDiT, "_layer_norm_exact", lambda self, x, *args, **kw: x)
    try:
        policy = models.load(
            ex,
            device,
            eid=1,
            seq_len_vl=5,
            image_token_mask=[0, 1, 1, 0, 0],
            backbone_features_only=True,
        )
        assert policy.dit_sa_keep[0, 0, 0].sum() == 4 + future
        for mask in (policy.dit_img_keep, policy.dit_non_img_keep):
            assert not mask[..., 5:].any()
        if kind == "Gr00tN1d6":
            assert policy.dit_img_keep[0, 0, 0, :5].tolist() == [0, 1, 1, 0, 0]
            assert policy.dit_non_img_keep[0, 0, 0, :5].tolist() == [1, 0, 0, 1, 1]
        else:
            assert (
                policy.dit_img_keep[0, 0, 0, :5].all()
                and policy.dit_non_img_keep[0, 0, 0, :5].all()
            )
        assert all(layout == "tile" and mem == "dram" for _, _, layout, mem in calls)
        assert torch.equal(policy.embodiments[1]["se1_w"], torch.eye(32))

        def step(sa, kv, i, collect):
            if future:
                assert (sa[:, 1:3] == 10).all()
            return sa

        monkeypatch.setattr(policy, "_dit_step", step)
        init = torch.ones(1, 3, 32)
        got = policy.forward(
            None, None, torch.zeros(1, 1, 32), init, backbone_features=torch.ones(1, 5, 32)
        )
        ref = init
        for bucket in [0.0, 500.0]:
            phase = bucket * 10000 ** (-torch.arange(16) / 16)
            tau = torch.cat([phase.sin(), phase.cos()])
            ref = ref + 0.5 * torch.relu(
                torch.nn.functional.silu(ref + tau) + torch.arange(3.0)[:, None]
            )
        torch.testing.assert_close(got, ref, atol=2e-5, rtol=1e-5)
    finally:
        ex.close()


@pytest.mark.device
@pytest.mark.export
def test_device_observation(export_dir, device):
    """Read back a packed projection and replay the full policy from its backbone output."""
    import ttnn

    ex = Export(export_dir)
    try:
        if not hasattr(ex, "gr00t_spec"):
            pytest.skip("requires a GR00T N1, N1.5 or N1.6 export")
        s = ex.gr00t_spec
        policy = models.load(ex, device, eid=1)
        key = ex.prefix + "layers.0.self_attn.o_proj.weight"
        stored = ex.get(key).T.float()
        assert torch.equal(ttnn.to_torch(policy.lm_layers[0]["o_w"]).float(), stored)
        g = torch.Generator().manual_seed(145)
        state = policy._put(torch.randn(1, 1, s.state_dim, generator=g), ttnn.float32)
        noise = torch.randn(1, s.action_horizon, s.action_dim, generator=g)
        init = policy._put(noise, ttnn.float32)
        ids = torch.randint(s.vocab_size, (1, s.seq_len), generator=g, dtype=torch.int32)
        tokens = policy._put(ids, ttnn.uint32, row_major=True)
        pixels = policy._put(
            torch.randn(1, s.vis_patches, s.vis_patch_dim, generator=g), ttnn.float32
        )
        actions, stages = policy.forward(pixels, tokens, state, init, collect_stages=True)
        got = ttnn.to_torch(actions).float()
        assert (
            got.shape == noise.shape and torch.isfinite(got).all() and not torch.equal(got, noise)
        )
        replay = policy.forward(
            None, None, state, init, backbone_features=stages["backbone_features"]
        )
        assert torch.equal(ttnn.to_torch(replay).float(), got)
    finally:
        ex.close()
