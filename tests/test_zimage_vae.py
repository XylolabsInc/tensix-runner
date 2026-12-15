# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Decoder replay on the pinned 256x256 BF16 fixtures.

Set ZIMAGE_CHECKPOINT to the original model root and ZIMAGE_FIXTURES to the fixture root.
Run one stage per slot, for example: pytest -s tests/test_zimage_vae.py -k '[up2]'.
Set ZIMAGE_REPLAY_STEPS to 2 or 9 to run a single fixture case.
The resnet and upsample cases resume a stage from its saved Diffusers tensor boundaries.
"""

import os
import sys
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

from tensix_runner.device import ProgramL1, program_l1
from tensix_runner.models.z_image import vae
from tensix_runner.models.z_image.pixels import RGB8, pack_rgb

SIZE = 256
STAGES = ("scale", "pixels", "middle", "up0", "up1", "up2", "up3", "rgb")
RESNETS = tuple(f"up{i}-resnet{j}" for i in range(4) for j in range(3))
UPSAMPLERS = tuple(f"up{i}-upsample" for i in range(3))


@pytest.mark.parametrize(("fits", "fragmented"), [(True, False), (False, False), (False, True)])
@pytest.mark.parametrize("size", [256, 1024])
def test_vae_retiles_or_rejects_before_weight_allocation(monkeypatch, fits, fragmented, size):
    mib = 1 << 20
    span = ProgramL1(640 * 1024, 630 * 1024, 0, 64, (4, 8), "blackhole")
    dram = SimpleNamespace(
        total_bytes_free_per_bank=1 << 30,
        largest_contiguous_bytes_free_per_bank=(65 if fragmented else 512) * mib,
    )
    device = SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=8))
    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        SimpleNamespace(
            get_memory_view=lambda *_: dram,
            get_dram_alignment=lambda: 64,
            BufferType=SimpleNamespace(DRAM=object()),
        ),
    )
    monkeypatch.setattr(vae, "program_l1", lambda _: span)
    planned = []

    accepted_rows = 16 if size == 256 else 8

    def profile(_device, _read, profile_size, strip_rows):
        assert profile_size == size
        planned.append(strip_rows)
        combined = (
            600 * 1024 if fragmented or (fits and strip_rows <= accepted_rows) else 700 * 1024
        )
        return vae._MemoryUsage(combined, 320 * 1024, 800 * mib, 100 * mib, 96 * mib)

    build = Mock()
    monkeypatch.setattr(vae, "_profile_decoder", profile, raising=False)
    monkeypatch.setattr(vae, "_DecoderLayers", build, raising=False)
    if fits:
        read = Mock()
        decoder = vae.VAEDecoder(device, read, size)
        assert planned == ([32, 16] if size == 256 else [8]) and decoder.memory.fits_l1(span)
        build.assert_not_called()
        latent = SimpleNamespace(shape=(1, 16, size // 8, size // 8))
        monkeypatch.setattr(vae, "program_l1", lambda _: replace(span, physical=580 * 1024))
        with pytest.raises(ValueError, match="insufficient contiguous L1"):
            decoder.decode_rgb(latent)
        build.assert_not_called()
        monkeypatch.setattr(vae, "program_l1", lambda _: span)
        monkeypatch.delenv("ZIMAGE_VAE_TIMING", raising=False)
        assert decoder.decode_rgb(latent) is build.return_value.return_value
        assert decoder.decode_rgb(latent) is build.return_value.return_value
        build.assert_called_once_with(device, read, size, accepted_rows)
        assert build.return_value.call_count == 2
    else:
        with pytest.raises(ValueError, match=f"no {size}x{size} VAE candidate fits"):
            vae.VAEDecoder(device, lambda _name: None, size)
        assert planned == ([32, 16, 8, 4, 2, 1] if size == 256 else [8])
        build.assert_not_called()


def _decoder_shapes():
    shapes = {}

    def layer(name, out_channels, *inner_shape):
        shapes[name + ".weight"] = (out_channels, *inner_shape)
        shapes[name + ".bias"] = (out_channels,)

    def resnet(name, before, after):
        layer(name + ".norm1", before)
        layer(name + ".norm2", after)
        layer(name + ".conv1", after, before, 3, 3)
        layer(name + ".conv2", after, after, 3, 3)
        if before != after:
            layer(name + ".conv_shortcut", after, before, 1, 1)

    layer("decoder.conv_in", 512, 16, 3, 3)
    for index in range(2):
        resnet(f"decoder.mid_block.resnets.{index}", 512, 512)
    layer("decoder.mid_block.attentions.0.group_norm", 512)
    for name in ("to_q", "to_k", "to_v", "to_out.0"):
        layer(f"decoder.mid_block.attentions.0.{name}", 512, 512)
    before = 512
    for index, width in enumerate((512, 512, 256, 128)):
        for block in range(3):
            resnet(f"decoder.up_blocks.{index}.resnets.{block}", before, width)
            before = width
        if index < 3:
            layer(f"decoder.up_blocks.{index}.upsamplers.0.conv", width, width, 3, 3)
    layer("decoder.conv_norm_out", 128)
    layer("decoder.conv_out", 3, 128, 3, 3)
    return shapes


@pytest.mark.device
@pytest.mark.parametrize("size", [256, 1024])
def test_vae_allocation_budget(device, size):
    import ttnn

    shapes = _decoder_shapes()
    span = program_l1(device)
    before = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    rows, usage = vae._admit(
        device, lambda name: torch.zeros(shapes[name], dtype=torch.bfloat16), size
    )
    after = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)

    assert 1 <= rows <= 32
    assert 0 < usage.l1_total <= min(span.physical, 768 * 1024)
    assert usage.l1_buffers <= span.ordinary
    assert 0 < usage.dram <= ({256: 160, 1024: 2048}[size] + 1024) * (1 << 20)
    assert 0 < usage.dram_per_bank <= before.total_bytes_free_per_bank
    assert 0 < usage.largest_per_bank <= before.largest_contiguous_bytes_free_per_bank
    assert after.total_bytes_free_per_bank == before.total_bytes_free_per_bank
    assert (
        after.largest_contiguous_bytes_free_per_bank
        == before.largest_contiguous_bytes_free_per_bank
    )
    assert program_l1(device) == span
    print(f"{size}x{size} allocation plan with at most {rows} output rows per strip: {usage}")


def test_original_weights_keep_bf16_bits(tmp_path):
    bits = torch.tensor([0, -32768, 16257, -16510], dtype=torch.int16)
    path = tmp_path / "diffusion_pytorch_model.safetensors"
    save_file(
        {"decoder.norm.weight": bits.view(torch.bfloat16), "decoder.wrong": torch.ones(1)}, path
    )
    read = vae.OriginalVAEWeights(tmp_path)
    assert torch.equal(read("decoder.norm.weight").view(torch.int16), bits)
    with pytest.raises(ValueError, match="stored as BF16"):
        read("decoder.wrong")
    with pytest.raises(ValueError, match="decoder weight"):
        read("encoder.norm.weight")


def test_png_reads_only_packed_bytes(monkeypatch):
    pixels = bytes((6, 71, 254, 2, 128, 44))
    calls = []

    def read(rgb):
        calls.append(rgb.pages)
        return pixels

    monkeypatch.setattr(RGB8, "to_bytes", read)
    rgb = RGB8(1, 2, object())
    with Image.open(BytesIO(rgb.to_png())) as image:
        assert image.mode == "RGB" and image.size == (2, 1)
        assert image.tobytes() == pixels
    assert calls == [rgb.pages]


def _path(env):
    value = os.environ.get(env)
    if not value:
        pytest.skip(f"{env} is not configured")
    return Path(value)


def _put(device, value, *, nhwc=True):
    import ttnn

    if nhwc:
        _, channels, height, width = value.shape
        value = value.permute(0, 2, 3, 1).reshape(1, 1, height * width, channels)
    return ttnn.as_tensor(
        value.contiguous(),
        dtype=ttnn.bfloat16 if value.dtype == torch.bfloat16 else ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _nchw(tensor, shape):
    import ttnn

    _, channels, height, width = shape
    return ttnn.to_torch(tensor).reshape(1, height, width, channels).permute(0, 3, 1, 2)


def _metrics(label, actual, expected):
    a, b = actual.flatten().double(), expected.flatten().double()
    l2 = (a - b).norm() / b.norm().clamp_min(1e-12)
    pcc = torch.corrcoef(torch.stack((a, b)))[0, 1]
    print(f"{label} PCC={pcc.item():.9f} L2={l2.item():.9f}", flush=True)
    return bool(pcc >= 0.995 and l2 <= 0.03)


def _rgb_metrics(label, packed, expected):
    actual = torch.frombuffer(bytearray(packed.to_bytes()), dtype=torch.uint8)
    delta = (actual.to(torch.int16) - expected.flatten().to(torch.int16)).abs()
    mismatches, maximum = torch.count_nonzero(delta).item(), delta.max().item()
    print(
        f"{label} RGB bytes={delta.numel()} mismatched={mismatches} max_diff={maximum}", flush=True
    )
    return mismatches == 0


def _report_memory(label, trace):
    usage = vae._memory_usage(trace)
    print(
        f"{label} DRAM activation_peak_bytes={usage.dram} "
        f"peak_per_bank_bytes={usage.dram_per_bank} largest_per_bank_bytes={usage.largest_per_bank} "
        f"L1_peak_bytes_per_core={usage.l1_total}",
        flush=True,
    )


def _stage(device, read, stage):
    if stage == "middle":
        stem = vae._Conv(device, read, "decoder.conv_in", SIZE // 8)
        middle = vae.DecoderMiddle(device, read, SIZE // 8)

        def run(x):
            return middle(stem(x))

        return run, "vae.input", "vae.middle"
    if stage == "rgb":
        return vae.DecoderOutput(device, read, SIZE), "vae.up.3", "vae.decoder_rgb"
    block, _, part = stage.partition("-")
    index = int(block.removeprefix("up"))
    side = SIZE // 8 * 2**index
    name = f"vae.up.{index}"
    previous = "vae.middle" if index == 0 else f"vae.up.{index - 1}"
    if part == "upsample":
        return vae.DecoderUpsample(device, read, index, side), name + ".resnet.2", name
    if part:
        j = int(part.removeprefix("resnet"))
        layer = vae.DecoderResNet(
            device,
            read,
            f"decoder.up_blocks.{index}.resnets.{j}",
            side,
            shortcut=j == 0 and index in (2, 3),
        )
        return layer, f"{name}.resnet.{j - 1}" if j else previous, f"{name}.resnet.{j}"
    return vae.DecoderUpBlock(device, read, index, side), previous, name


@pytest.mark.device
@pytest.mark.parametrize("stage", STAGES + RESNETS + UPSAMPLERS)
def test_vae_replay(device, stage):
    import ttnn

    fixtures = _path("ZIMAGE_FIXTURES")
    if stage not in ("scale", "pixels"):
        read = vae.OriginalVAEWeights(_path("ZIMAGE_CHECKPOINT") / "vae")
        layer, source, target = _stage(device, read, stage)
    one_case = os.environ.get("ZIMAGE_REPLAY_STEPS")
    passed = True
    for steps in (int(one_case),) if one_case else (2, 9):
        start = monotonic()
        label = f"K={steps} {stage}"
        print(f"{label} replay_start", flush=True)
        with safe_open(
            fixtures / f"steps-{steps}" / "tensors.safetensors", framework="pt", device="cpu"
        ) as case:
            ttnn.graph.begin_graph_capture()
            ttnn.graph.disable_python_io_recording()
            try:
                if stage == "scale":
                    latent = case.get_tensor(f"step.{steps - 2:02d}.euler_latent")
                    out = vae._nhwc_rows(vae.scale_latent(_put(device, latent, nhwc=False)))
                elif stage == "pixels":
                    rgb = _put(device, case.get_tensor("vae.decoder_rgb"))
                    packed = pack_rgb(rgb, SIZE, SIZE)
                else:
                    out = layer(_put(device, case.get_tensor(source)))
                    if stage == "rgb":
                        packed = pack_rgb(out, SIZE, SIZE)
                ttnn.synchronize_device(device)
            finally:
                trace = ttnn.graph.end_graph_capture()
            _report_memory(label, trace)
            if stage == "scale":
                expected = case.get_tensor("vae.input")
                actual = _nchw(out, expected.shape)
                passed &= _metrics(label, actual, expected)
                differing = torch.count_nonzero(actual != expected).item()
                print(f"{label} differing_bf16={differing}", flush=True)
                passed &= differing == 0
                del out
            elif stage == "pixels":
                passed &= _rgb_metrics(label, packed, case.get_tensor("rgb"))
            else:
                expected = case.get_tensor(target)
                actual = _nchw(out, expected.shape)
                passed &= _metrics(label, actual, expected)
                del out
                if stage == "rgb":
                    assert actual.dtype == torch.bfloat16
                    # Reproduce BF16 denormalization and round the final bytes in FP32.
                    unit = (actual[0].permute(1, 2, 0) / 2 + 0.5).clamp(0, 1)
                    expected_bytes = (unit.float() * 255).round().to(torch.uint8)
                    passed &= _rgb_metrics(label, packed, expected_bytes)
            if stage in ("pixels", "rgb"):
                del packed
            print(f"{label} replay_seconds={monotonic() - start:.2f}", flush=True)
    assert passed


@pytest.mark.parametrize("corrupt", [False, True])
def test_rgb_replay_detects_packing_errors_independently_of_decoder_drift(
    monkeypatch, tmp_path, corrupt
):
    actual = torch.tensor([[[[-1, 0]], [[1, 0.5]], [[-0.5, 0.25]]]], dtype=torch.bfloat16)
    reference = (actual.float() + 0.012).bfloat16()
    fixture = tmp_path / "steps-2"
    fixture.mkdir()
    save_file(
        {
            "vae.up.3": torch.zeros(1),
            "vae.decoder_rgb": reference,
            "rgb": torch.tensor([[[2, 255, 65], [129, 193, 161]]], dtype=torch.uint8),
        },
        fixture / "tensors.safetensors",
    )
    module = sys.modules[__name__]
    monkeypatch.setenv("ZIMAGE_FIXTURES", str(tmp_path))
    monkeypatch.setenv("ZIMAGE_CHECKPOINT", str(tmp_path))
    monkeypatch.setenv("ZIMAGE_REPLAY_STEPS", "2")
    monkeypatch.setitem(sys.modules, "ttnn", Mock())
    monkeypatch.setattr(
        module, "_stage", lambda *_: (lambda _: actual, "vae.up.3", "vae.decoder_rgb")
    )
    monkeypatch.setattr(module, "_put", lambda _, tensor: tensor)
    monkeypatch.setattr(module, "_nchw", lambda tensor, _: tensor)
    monkeypatch.setattr(module, "_report_memory", Mock())
    packed = bytes((int(corrupt), 255, 64, 128, 191, 159))
    monkeypatch.setattr(module, "pack_rgb", lambda *_: SimpleNamespace(to_bytes=lambda: packed))
    if corrupt:
        with pytest.raises(AssertionError):
            test_vae_replay(object(), "rgb")
    else:
        test_vae_replay(object(), "rgb")
