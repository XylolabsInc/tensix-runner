# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GR-1 patch ordering, integer indices, tile orientation and the per-case action gate."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from tensix_runner.models.rldx_io import TABLES, TEXT, VISION, PolicyExport, patches, text_positions
from tensix_runner.rldx_check import compare


def test_cli_retains_speech_and_policy_commands(monkeypatch):
    from tensix_runner import cli

    calls = []

    def record(args):
        calls.append(args)
        return 0

    monkeypatch.delenv("TENSIX_KERNELS", raising=False)
    monkeypatch.setattr(cli, "cmd_speak", record)
    monkeypatch.setattr(cli, "cmd_transcribe", record)
    monkeypatch.setattr(cli, "cmd_policy", record)
    assert cli.main(["speak", "speech", "hello", "--out", "speech.wav"]) == 0
    assert cli.main(["transcribe", "whisper", "input.wav", "--language", "en"]) == 0
    assert cli.main(["policy", "gr1", "observation", "action"]) == 0
    assert (calls[0].export, calls[0].text, calls[0].out) == ("speech", "hello", "speech.wav")
    assert (calls[1].export, calls[1].wav, calls[1].language) == ("whisper", "input.wav", "en")
    assert (calls[2].export, calls[2].observation, calls[2].output) == (
        "gr1",
        "observation",
        "action",
    )


def test_layer_selection_keeps_speech_forecast_and_policy_rules():
    from tensix_runner.cli import _check_layers

    selections = []
    whisper = SimpleNamespace(
        model_type="whisper",
        speech_config=SimpleNamespace(
            select=lambda tower, layers: selections.append((tower, layers))
        ),
    )
    _check_layers(whisper, {4})
    assert selections == [("encoder", {4})]

    chronos = SimpleNamespace(
        model_type="chronos3",
        chronos3=SimpleNamespace(cfg=SimpleNamespace(layers=2)),
        formats={(1, "proj"): "bfp8"},
    )
    policy = SimpleNamespace(
        model_type="RLDX-1",
        text_config={"model_type": "RLDX-1", "select_layer": 2},
        formats={(1, "proj"): "bfp4"},
    )
    for export in (chronos, policy):
        _check_layers(export, {1})
        with pytest.raises(SystemExit, match="outside 0..1"):
            _check_layers(export, {2})


def test_temporal_and_spatial_patch_order():
    rgb = torch.randint(256, (4, 256, 256, 3), dtype=torch.uint8)
    stored = patches(rgb).reshape(4, 256, 3, 2, 16, 16)
    for frame, row, col in ((0, 0, 1), (1, 1, 0), (2, 2, 1), (3, 15, 14)):
        i = ((row // 2 * 8 + col // 2) * 2 + row % 2) * 2 + col % 2
        source = rgb[frame, 16 * row : 16 * (row + 1), 16 * col : 16 * (col + 1)].permute(2, 0, 1)
        assert torch.equal(stored[frame, i, :, 0], source)
        assert torch.equal(stored[frame, i, :, 1], source)


def test_image_positions_restart_and_cognition_follows_the_prompt():
    ids = [4] + ([6] + [7] * 64 + [8]) * 4 + [9]
    pos, starts = text_positions(ids, 7)
    assert starts == [2, 68, 134, 200]
    assert pos[starts[0] + 63].tolist() == [2, 9, 9]
    assert pos[starts[1]].tolist() == [12] * 3
    assert pos.shape == (len(ids) + 64, 3)
    assert torch.equal(pos[-1], pos[len(ids) - 1] + 64)
    with pytest.raises(ValueError, match="four image spans"):
        text_positions(ids[3:], 7)


def test_gate_requires_every_element_and_uses_per_case_energy():
    ref = {"S6": torch.ones(40, 29)}
    floor = {"S6": torch.full((40, 29), 1.005)}
    for offset, passes in ((0.02, True), (0.04, False)):
        result, ok = compare(ref, {"S6": ref["S6"] + offset}, floor, ["S6"])
        assert ok == passes
        assert result["S6"]["flag"]
        assert result["S6"]["nmse"] == pytest.approx(offset**2, rel=1e-5)
    for invalid in ({}, {"S6": torch.ones(29, 40)}, {"S6": torch.full((40, 29), float("nan"))}):
        with pytest.raises(ValueError):
            compare(ref, invalid, floor, ["S6"])


def test_decoder_calibration_rejects_gate_episode_even_in_renamed_directory(tmp_path):
    pytest.importorskip("tensix_bfp")
    from scripts.rldx_calibrate import calibration_cases
    from scripts.rldx_cases import REVISION

    metadata = {
        "revision": REVISION,
        "dataset": "gr1_arms_waist.CanToDrawer",
        "episode": "999",
        "frame": "85",
    }
    save_file({"state": torch.zeros(29)}, tmp_path / "00-1.safetensors", metadata=metadata)
    with pytest.raises(ValueError, match="outside episode 999"):
        calibration_cases([tmp_path])


def test_simulator_keeps_completed_stage_and_rejects_incomplete_case(tmp_path, monkeypatch):
    from scripts import rldx_sim

    case = "03-1.safetensors"
    chunk = torch.ones(40, 64)
    args = SimpleNamespace(
        reference=tmp_path,
        floor=tmp_path,
        cases=tmp_path,
        metrics=tmp_path / "metrics.json",
        first_two=False,
        block7_inputs=None,
    )
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(to_torch=lambda x: x))
    save_file({"S5": chunk}, tmp_path / case)
    monkeypatch.setattr(rldx_sim, "observation", lambda path: None)
    model = SimpleNamespace(run=lambda observation, capture, depth: capture("S5", chunk))
    with pytest.raises(ValueError, match="missing device outputs.*S6"):
        rldx_sim.run_case(args, model, case, ("S5", "S6"), {})
    partial = json.loads(args.metrics.read_text())
    assert set(partial[case]) == {"S5"}
    assert partial[case]["S5"]["nrmse"] == 0.0


def test_simulator_finishes_each_window_boundary_in_case_order(monkeypatch):
    from scripts import rldx_sim

    cases = ("00-1.safetensors", "00-2.safetensors")
    stages = ("S1", "S3.deep0", "S2")
    seen = []
    monkeypatch.setattr(
        rldx_sim, "motion_window", lambda *args: ((stage, None) for stage in stages)
    )

    def record(args, case, name, tensor, results):
        seen.append((name, case))
        return True

    monkeypatch.setattr(rldx_sim, "record_stage", record)
    assert rldx_sim.run_windows(None, None, cases, stages, {})
    assert seen == [(stage, case) for stage in stages for case in cases]


def test_independent_motion_and_vision_windows_use_the_correct_residual(tmp_path):
    from scripts.rldx_sim import residual_window

    case = "03-1.safetensors"
    for name, value in (("vision.block9", 3), ("S2", 7)):
        (tmp_path / name).mkdir()
        save_file({name: torch.full((4, 256, 1152), float(value))}, tmp_path / name / case)
    model = SimpleNamespace(
        tt=SimpleNamespace(float32=torch.float32),
        upload=lambda value, dtype: value[0, 0, 0].item(),
        motion=lambda value, order: value + 1,
        vision_rope=lambda row, col: None,
        vision_block=lambda value, i, rotation: value + i,
    )
    args = SimpleNamespace(
        inputs=tmp_path,
        motion=True,
        merger=None,
        msat_tail=False,
        action_tail=False,
        action_chunk_tail=False,
        inverse=False,
        state_encoder=False,
    )
    assert list(residual_window(args, model, case)) == [("S2", 4)]
    args.motion, args.blocks = False, (10, 11)
    assert list(residual_window(args, model, case)) == [
        ("vision.block10", 17),
        ("vision.block11", 28),
    ]


def test_decoder_window_shapes_keep_layer_four_input_uncompressed():
    from tensix_runner.rldx_check import decoder_shapes

    ids = [4] + ([6] + [7] * 64 + [8]) * 4 + [9]
    positions, starts = text_positions(ids, 7)
    shapes = decoder_shapes(positions, starts)
    assert shapes["decoder.before4"] == (len(ids) + 64, 4096)
    compact = torch.cat((positions[: starts[0]], positions[starts[-1] - 1 :]))
    assert shapes["decoder.before6"] == shapes["decoder.before16"] == (len(compact), 4096)


def test_action_windows_apply_the_euler_mask_and_inverse_joint_bounds():
    from tensix_runner.models.rldx import Policy
    from tensix_runner.models.rldx_action import euler_update

    x = torch.zeros(40, 64)
    features = torch.ones(40, 1024)
    mask = torch.arange(64) < 29

    def project(value, name, category):
        assert category == 2
        return value[:, :64] if name.endswith("layer2") else value

    graph = SimpleNamespace(tt=torch, project=project, fp=lambda t: t.float())
    norm = euler_update(graph, x, features, mask, 2)
    assert torch.equal(norm, (0.25 * mask).expand_as(x))
    graph.bounds = lambda field: (torch.full((29,), -2.0), torch.full((29,), 6.0))
    assert torch.equal(Policy.inverse_action(graph, norm), torch.full((40, 29), 3.0))


def test_state_window_records_projection_before_relu_and_after_the_second_matrix():
    from tensix_runner.models.rldx_action import encode_state

    calls = []

    def project(value, name, category):
        calls.append((name, category))
        return value - 2 if name.endswith("layer1") else value + 1

    graph = SimpleNamespace(tt=torch, project=project)
    first, second = encode_state(graph, torch.tensor([[1.0, 3.0]]), 2)
    assert calls == [
        ("action_model.state_encoder.layer1", 2),
        ("action_model.state_encoder.layer2", 2),
    ]
    assert first.tolist() == [[-1.0, 1.0]]
    assert second.tolist() == [[1.0, 2.0]]


def test_chained_action_tail_inverts_the_device_update_without_loading_saved_s5(monkeypatch):
    from scripts import rldx_sim

    state = torch.ones(40, 64)
    features = torch.ones(40, 1024)
    residuals = {"flow.step3.action": state, "flow.step3.features": features}
    monkeypatch.setattr(rldx_sim, "saved_stage", lambda root, case, name: residuals[name])
    monkeypatch.setattr(rldx_sim, "gr1_category", lambda model: 2)
    graph = SimpleNamespace(
        tt=torch,
        upload=lambda x, dtype: x.to(dtype),
        fp=lambda x: x,
        project=lambda x, name, category: x[:, :64],
        inverse_action=lambda x: 2 * x[:, :29],
    )
    args = SimpleNamespace(inputs=None, inverse=False, action_tail=False, action_chunk_tail=True)
    ((stage, result),) = rldx_sim.residual_window(args, graph, "03-1.safetensors")
    assert stage == "S6"
    assert torch.equal(result, torch.full((40, 29), 2.5))


def test_policy_loads_packed_convolution_and_embodiment_matrix(tmp_path, monkeypatch):
    packed = pytest.importorskip("tensix_bfp.packed")
    from tensix_runner.models import rldx

    layer = TEXT + "layers.0.layer.self_attn.q_proj.weight"
    conv = VISION + "patch_embed.proj.weight"
    embodiment = "action_model.state_encoder.layer1.W"
    raw = {key: torch.randn(32, 32).bfloat16() for key in TABLES}
    records, shapes, formats = {}, {}, {}
    data = [
        (layer, [32, 32], (32, 32)),
        (conv, [17, 3, 2, 2, 2], (32, 32)),
        (embodiment, [2, 18, 27], (2, 32, 32)),
    ]
    for name, shape, padded in data:
        fmt = "bfp4" if name == layer else "bfp8"
        value, record = packed.pack_tensor(torch.randn(*padded), fmt, at_pack=True)
        raw[name], records[name], shapes[name] = value, record, shape
        if name != layer:
            formats[name] = {"format": fmt}
    save_file(raw, tmp_path / "model.safetensors")
    pack = {
        "format": packed.FORMAT,
        "format_version": 1,
        "tile": [32, 32],
        "face": [16, 16],
        "tensors": records,
    }
    man = {
        "model": "RLDX-1.1-FT-GR1",
        "variant": "bfp4",
        "layers": {"0": {"layer.self_attn.q_proj": {"format": "bfp4"}}},
        "global_linears": formats,
        "source_shapes": shapes,
    }
    for filename, content in (
        (packed.PACK_JSON, pack),
        ("config.json", {"model_type": "RLDX-1", "select_layer": 1}),
        ("quant4.json", man),
    ):
        (tmp_path / filename).write_text(json.dumps(content))
    ex = PolicyExport(tmp_path)
    assert torch.equal(
        ex.get(conv).flatten(1), packed.unpack_tensor(raw[conv], records[conv])[:17, :24]
    )
    assert torch.equal(
        ex.get(embodiment),
        packed.unpack_tensor(raw[embodiment], records[embodiment])[:, :27, :18].transpose(1, 2),
    )
    ex.close()
    # A promoted matrix keeps its checkpoint orientation and carries an explicit bf16 declaration.
    raw[embodiment] = torch.randn(2, 18, 27).bfloat16()
    del records[embodiment], shapes[embodiment]
    formats[embodiment]["format"] = "bf16"
    save_file(raw, tmp_path / "model.safetensors")
    for name, data in (("quant4.json", man), (packed.PACK_JSON, pack)):
        (tmp_path / name).write_text(json.dumps(data))
    ex = PolicyExport(tmp_path)
    assert ex.matrix_formats == {layer: "bfp4", conv: "bfp8", embodiment: "bf16"}
    assert torch.equal(ex.get(embodiment), raw[embodiment])

    def matrix(device, weight, fmt, kernel):
        assert fmt == "bf16"
        return weight.float().T

    monkeypatch.setattr(rldx.ops, "matrix", matrix)
    monkeypatch.setattr(rldx.ops, "linear", torch.matmul)
    graph = SimpleNamespace(ex=ex, device=None, cache={}, bf=lambda x: x)
    x = torch.randn(1, 18)
    y = rldx.Policy.project(graph, x, embodiment.removesuffix(".W"), category=1)
    assert torch.equal(y, x @ raw[embodiment][1].float())
    ex.close()
    from tensix_runner.cli import main

    assert main(["check", str(tmp_path), "--host", "--layers", "0"]) == 0
    with pytest.raises(SystemExit, match="outside 0..0"):
        main(["check", str(tmp_path), "--host", "--layers", "1"])
    formats[conv]["format"] = records[conv]["format"] = "bfp4"
    for name, data in (("quant4.json", man), (packed.PACK_JSON, pack)):
        (tmp_path / name).write_text(json.dumps(data))
    with pytest.raises(ValueError, match="requires bfp8"):
        PolicyExport(tmp_path)
