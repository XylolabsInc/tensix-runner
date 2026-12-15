# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""CPU checks for the VAE diagnostic's comparisons and teacher forcing."""

import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from tools.zimage import conv_slices, vae_stages


def test_vae_weights_read_symlinked_bundle_shards(tmp_path, monkeypatch):
    root = tmp_path / "vae"
    root.mkdir()
    (root / "config.json").write_text("{}")
    (root / vae_stages.INDEX).write_text(
        json.dumps({"weight_map": {"decoder.test.weight": "linked.safetensors"}})
    )
    expected = torch.arange(4).reshape(2, 2).bfloat16()
    save_file({"decoder.test.weight": expected}, root / "actual.safetensors")
    (root / "linked.safetensors").symlink_to("actual.safetensors")
    monkeypatch.setattr(vae_stages, "_vae_shapes", lambda *_: {"decoder.test.weight": (2, 2)})
    torch.testing.assert_close(vae_stages.vae_weights(tmp_path)("decoder.test.weight"), expected)


def test_chunked_attention_matches_full_cpu_sdpa():
    generator = torch.Generator().manual_seed(7)
    q, k, v = (torch.randn(1, 8, 5, 5, generator=generator) for _ in range(3))
    actual = vae_stages.attention(q, k, v, query_chunk=7)
    rows = [x.permute(0, 2, 3, 1).reshape(1, 1, 25, 8) for x in (q, k, v)]
    expected = F.scaled_dot_product_attention(*rows).reshape(1, 5, 5, 8).permute(0, 3, 1, 2)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_metrics_detect_reversed_and_nonfinite_values():
    a = torch.arange(12, dtype=torch.float32).reshape(1, 3, 2, 2)
    pcc, difference = vae_stages.metrics(-a, a)
    assert pcc == pytest.approx(-1)
    assert difference == 22
    pcc, difference = vae_stages.metrics(torch.ones_like(a), torch.ones_like(a))
    assert pcc == 1 and difference == 0
    a[0, 0, 0, 0] = float("nan")
    pcc, difference = vae_stages.metrics(a, torch.zeros_like(a))
    assert math.isnan(pcc) and math.isinf(difference)


@pytest.mark.parametrize("teacher_forcing", [False, True])
def test_stage_uses_the_same_input_for_device_and_cpu(monkeypatch, teacher_forcing):
    monkeypatch.setattr(vae_stages, "host", lambda tensor, _shape: tensor)
    monkeypatch.setattr(vae_stages, "put", lambda _device, x, row_major=False: x.bfloat16())
    device_input = (torch.arange(8).reshape(1, 2, 2, 2) + 10).bfloat16()
    reference_input = torch.arange(8).reshape(1, 2, 2, 2) + 0.1234
    source = vae_stages.Activation(device_input, tuple(device_input.shape), reference_input)
    seen = []

    def reference(x):
        seen.append(x.clone())
        return x

    checker = vae_stages.Checker(None, None, teacher_forcing=teacher_forcing, keep_going=False)
    checker.stage("identity", [source], lambda x: x, reference)
    expected = reference_input.bfloat16().float() if teacher_forcing else device_input.float()
    torch.testing.assert_close(seen[0], expected, rtol=0, atol=0)


@pytest.mark.parametrize("keep_going", [False, True])
def test_stage_stops_or_records_low_pcc(monkeypatch, keep_going):
    monkeypatch.setattr(vae_stages, "host", lambda tensor, _shape: tensor)
    monkeypatch.setattr(vae_stages, "metrics", lambda *_: (0.98, 0.5))
    checker = vae_stages.Checker(None, None, teacher_forcing=False, keep_going=keep_going)
    x = torch.ones(1, 1, 2, 2)
    if keep_going:
        checker.report("test", x, x)
    else:
        with pytest.raises(vae_stages.StageFailure):
            checker.report("test", x, x)
    assert checker.failed


@pytest.mark.parametrize("rows,slices", [(32, 4), (8, 16)])
@pytest.mark.parametrize("block_h", [0, 32])
def test_conv_receipt_uses_stem_input_and_requested_plan(
    monkeypatch, capsys, rows, slices, block_h
):
    name = conv_slices.NAME
    weight = torch.zeros(512, 16, 3, 3, dtype=torch.bfloat16)
    bias = torch.zeros(512, dtype=torch.bfloat16)
    weights = {name + ".weight": weight, name + ".bias": bias}
    latent = torch.linspace(-1, 1, 16 * 128 * 128).reshape(1, 16, 128, 128)
    calls = []

    class Config:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class SliceConfig(Config):
        SliceTypeEnum = SimpleNamespace(DRAMSliceHeight=object())

    def prepare(key, **kwargs):
        calls.append(kwargs)
        return kwargs[key]

    def launch(**kwargs):
        calls.append(kwargs)
        return kwargs["input_tensor"]

    monkeypatch.setattr(conv_slices, "vae_weights", lambda _: weights.__getitem__)
    monkeypatch.setattr(conv_slices, "load_file", lambda *_args, **_kw: {"sample": latent})
    monkeypatch.setattr(conv_slices.device_api, "open_device", lambda **_kw: object())
    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        SimpleNamespace(
            bfloat16=object(),
            DRAM_MEMORY_CONFIG=object(),
            ROW_MAJOR_LAYOUT=object(),
            TILE_LAYOUT=object(),
            Conv2dConfig=Config,
            Conv2dSliceConfig=SliceConfig,
            as_tensor=lambda value, **_kw: value,
            prepare_conv_weights=lambda **kw: prepare("weight_tensor", **kw),
            prepare_conv_bias=lambda **kw: prepare("bias_tensor", **kw),
            conv2d=launch,
            close_device=lambda _device: None,
        ),
    )
    monkeypatch.setattr(conv_slices.vae.ops, "compute_config", lambda **_kw: object())
    monkeypatch.setattr(conv_slices, "put", lambda _device, x, row_major: x)
    monkeypatch.setattr(conv_slices, "host", lambda x, _shape: x)
    monkeypatch.setattr(conv_slices.F, "conv2d", lambda x, *_args, **_kw: x)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "conv_slices",
            "--side",
            "128",
            "--in-channels",
            "16",
            "--out-channels",
            "512",
            "--max-rows",
            str(rows),
            "--act-block-h-override",
            str(block_h),
            "--bundle",
            "bundle",
            "--latent",
            "latent.safetensors",
            "--latent-key",
            "sample",
        ],
    )

    assert conv_slices.main() == 0
    assert len(calls) == 3
    for call in calls:
        assert call["slice_config"].num_slices == slices
        assert call["conv_config"].act_block_h_override == block_h
        assert call["input_height"] == call["input_width"] == 128
        assert call["in_channels"] == 16 and call["out_channels"] == 512
    assert calls[0]["weight_tensor"] is weight
    torch.testing.assert_close(
        calls[2]["input_tensor"], vae_stages.scale_latent_reference(latent), rtol=0, atol=0
    )
    output = capsys.readouterr().out
    assert f"num_slices={slices}" in output
    assert f"act_block_h_override={block_h}" in output
    assert "input_layout=TILE" in output and "input=latent" in output
