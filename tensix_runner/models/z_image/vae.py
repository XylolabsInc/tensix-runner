# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Z-Image-Turbo's BF16 decoder with interleaved DRAM feature maps in flattened NHWC."""

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path
from time import perf_counter

import torch

from ... import ops
from ...device import program_l1
from ...host_memory import safe_open
from ._vae_plan import STRIP_ROWS, admission_rows, conv_plan
from .dit import _BiasedLinear
from .pixels import pack_rgb

GROUPS = 32
EPSILON = 1e-6
UP_WIDTHS = (512, 512, 256, 128)
_MIB = 1 << 20
_ACTIVATION_BYTES = {256: 160 * _MIB, 1024: 2048 * _MIB}
_PREPARED_AND_SCRATCH_BYTES = 1024 * _MIB
_L1_BUDGET_BYTES = 768 * 1024


@dataclass(frozen=True)
class _MemoryUsage:
    l1_total: int
    l1_buffers: int
    dram: int
    dram_per_bank: int
    largest_per_bank: int

    def fits_l1(self, span):
        return (
            0 < self.l1_total <= min(_L1_BUDGET_BYTES, span.physical)
            and self.l1_buffers <= span.ordinary
        )


def _memory_usage(trace):
    import ttnn

    live = live_per_bank = peak = peak_per_bank = largest_per_bank = 0
    allocations = {}
    for event in trace:
        kind = event["node_type"]
        params = event["params"] or {}
        if kind not in ("buffer_allocate", "buffer_deallocate") or params.get("type") != "DRAM":
            continue
        buffer = event["connections"][0]
        if kind == "buffer_allocate":
            size, per_bank = int(params["size"]), int(params["max_size_per_bank"])
            allocations[buffer] = (size, per_bank)
            live += size
            live_per_bank += per_bank
            peak = max(peak, live)
            peak_per_bank = max(peak_per_bank, live_per_bank)
            largest_per_bank = max(largest_per_bank, per_bank)
        elif buffer in allocations:
            size, per_bank = allocations.pop(buffer)
            live -= size
            live_per_bank -= per_bank
    l1 = ttnn.graph.extract_resource_usage_per_core(trace)
    return _MemoryUsage(l1.peak_total, l1.peak_l1, peak, peak_per_bank, largest_per_bank)


class OriginalVAEWeights:
    """Read decoder tensors directly from the pinned original VAE component."""

    def __init__(self, component):
        self.path = Path(component) / "diffusion_pytorch_model.safetensors"

    def __call__(self, name):
        if not name.startswith("decoder."):
            raise ValueError(f"expected a VAE decoder weight name, got {name!r}")
        with safe_open(self.path, framework="pt", device="cpu") as checkpoint:
            value = checkpoint.get_tensor(name)
        if value.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be stored as BF16")
        return value


def _admit(device, read, size):
    import ttnn

    if size not in _ACTIVATION_BYTES:
        raise ValueError("Z-Image VAE supports square images at 256 and 1024 pixels")
    span = program_l1(device)
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    banks = device.dram_grid_size().x
    budget = _ACTIVATION_BYTES[size] + _PREPARED_AND_SCRATCH_BYTES
    largest = size * size * 256 * 2
    alignment = ttnn.get_dram_alignment()
    budget_per_bank = -(-budget // (banks * alignment)) * alignment
    largest_per_bank = -(-largest // (banks * alignment)) * alignment
    if view.total_bytes_free_per_bank < budget_per_bank or (
        view.largest_contiguous_bytes_free_per_bank < largest_per_bank
    ):
        raise ValueError(
            f"insufficient DRAM for {size}x{size} VAE: "
            f"need {budget // _MIB} MiB with a {largest // _MIB} MiB interleaved map"
        )
    for strip_rows in admission_rows(size):
        usage = _profile_decoder(device, read, size, strip_rows)
        if usage.fits_l1(span) and (
            usage.dram <= budget
            and usage.dram_per_bank <= budget_per_bank
            and usage.largest_per_bank <= view.largest_contiguous_bytes_free_per_bank
        ):
            return strip_rows, usage
    raise ValueError(
        f"no {size}x{size} VAE candidate fits the L1 and DRAM budgets on grid {span.grid} "
        f"(L1 {usage.l1_total} bytes required, {min(span.physical, _L1_BUDGET_BYTES)} available, "
        f"L1 buffers {usage.l1_buffers} bytes required, {span.ordinary} available, "
        f"DRAM {usage.dram_per_bank} bytes per bank, largest {usage.largest_per_bank}, "
        f"{view.largest_contiguous_bytes_free_per_bank} contiguous bytes available)"
    )


def scale_latent(latent):
    """Cast the final NCHW latent before BF16 division and BF16 addition on device."""
    import ttnn

    shape = tuple(latent.shape)
    if len(shape) != 4 or shape[:2] != (1, 16):
        raise ValueError("expected a batch-one NCHW latent with 16 channels")
    latent = ttnn.to_layout(latent, ttnn.TILE_LAYOUT)
    latent = ttnn.typecast(latent, ttnn.bfloat16)
    divided = ttnn.typecast(
        ttnn.multiply(ttnn.typecast(latent, ttnn.float32), 1.0 / 0.3611),
        ttnn.bfloat16,
    )
    # The reference addition takes the BF16 value of 0.1159. Widen both operands
    # for the sum and round once to BF16, including ties.
    shifted = ttnn.add(ttnn.typecast(divided, ttnn.float32), 0.11572265625)
    return ttnn.typecast(shifted, ttnn.bfloat16)


def _nhwc_rows(latent):
    import ttnn

    _, channels, height, width = latent.shape
    sticks = ttnn.to_layout(latent, ttnn.ROW_MAJOR_LAYOUT)
    nhwc = ttnn.permute(sticks, (0, 2, 3, 1))
    return ttnn.to_layout(ttnn.reshape(nhwc, (1, 1, height * width, channels)), ttnn.TILE_LAYOUT)


class _Conv:
    def __init__(self, device, read, name, side, *, row_major=False, max_rows=STRIP_ROWS):
        import ttnn

        weight = read(name + ".weight")
        bias = read(name + ".bias")
        out_channels, in_channels, kh, kw = weight.shape
        self.shape = {
            "device": device,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "batch_size": 1,
            "input_height": side,
            "input_width": side,
            "kernel_size": (kh, kw),
            "stride": (1, 1),
            "padding": (kh // 2, kw // 2),
            "dilation": (1, 1),
            "groups": 1,
        }
        # TT-NN stages the true input halo for each strip and writes the result into DRAM.
        # Bound wide strips by the element count of 32 rows of a 128x512 feature map.
        _, slices, block_h = conv_plan(side, in_channels, max_rows)
        self.program = {
            "conv_config": ttnn.Conv2dConfig(
                weights_dtype=ttnn.bfloat16,
                config_tensors_in_dram=True,
                act_block_h_override=block_h,
            ),
            "compute_config": ops.compute_config(matmul=True, device=device),
            "slice_config": ttnn.Conv2dSliceConfig(
                slice_type=ttnn.Conv2dSliceConfig.SliceTypeEnum.DRAMSliceHeight,
                num_slices=slices,
            ),
        }
        prepare = dict(
            **self.shape,
            **self.program,
            input_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            input_layout=ttnn.ROW_MAJOR_LAYOUT if row_major else ttnn.TILE_LAYOUT,
            input_dtype=ttnn.bfloat16,
            output_dtype=ttnn.bfloat16,
        )
        self.weight = ttnn.prepare_conv_weights(
            weight_tensor=ttnn.as_tensor(weight, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            weights_format="OIHW",
            has_bias=True,
            **prepare,
        )
        self.bias = ttnn.prepare_conv_bias(
            bias_tensor=ttnn.as_tensor(
                bias.reshape(1, 1, 1, -1), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
            ),
            **prepare,
        )

    def __call__(self, x):
        import ttnn

        return ttnn.conv2d(
            input_tensor=x,
            weight_tensor=self.weight,
            bias_tensor=self.bias,
            dtype=ttnn.bfloat16,
            **self.shape,
            **self.program,
        )


class _GroupNorm:
    def __init__(self, device, read, name, side):
        import ttnn

        weight = read(name + ".weight")
        bias = read(name + ".bias")
        self.grid = ttnn.determine_expected_group_norm_dram_grid_size(
            device=device, num_channels=weight.numel(), num_groups=GROUPS, input_nhw=side * side
        )
        if side == 256 and weight.numel() >= 256 and self.grid.y > 1:
            # A taller shard disables TT-NN's resident replay for this map. Global
            # statistics and normalization still stream from DRAM.
            self.grid = ttnn.CoreGrid(x=self.grid.x, y=self.grid.y // 2)
        (self.weight, self.bias), self.mask = ttnn.dram_group_norm_params_from_torch(
            [weight, bias], weight.numel(), GROUPS, device, core_grid=self.grid
        )

    def __call__(self, x):
        import ttnn

        # The DRAM program gathers global FP32 statistics before applying affine normalization
        # in output blocks. It can reread the image from DRAM when the input cannot stay in L1.
        return ttnn.group_norm(
            x,
            num_groups=GROUPS,
            epsilon=EPSILON,
            input_mask=self.mask,
            weight=self.weight,
            bias=self.bias,
            core_grid=self.grid,
            inplace=False,
            num_out_blocks=-1,
            compute_kernel_config=ops.compute_config(),
            use_welford=True,
        )


class _ShortcutProjection(_BiasedLinear):
    """A 1x1 convolution with bounded matmul output blocks for wide feature maps."""

    def __init__(self, device, read, name, side, *, max_rows=STRIP_ROWS):
        import ttnn

        def read_matrix(key):
            value = read(key)
            return value.flatten(1) if key.endswith(".weight") else value

        super().__init__(device, read_matrix, name)
        grid = device.compute_with_storage_grid_size()
        workers = grid.x * grid.y
        row_tiles, channel_tiles = side * side // 32, self.weight.shape[-1] // 32
        block_rows = min(4, max_rows)
        self.program = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=grid,
            in0_block_w=4,
            out_subblock_h=1,
            out_subblock_w=4,
            out_block_h=block_rows,
            per_core_M=-(-row_tiles // (workers * block_rows)) * block_rows,
            per_core_N=channel_tiles,
            fuse_batch=True,
            mcast_in0=False,
        )

    def __call__(self, x):
        import ttnn

        return ttnn.linear(
            x,
            self.weight,
            bias=self.bias,
            program_config=self.program,
            compute_kernel_config=ops.compute_config(matmul=True, device=x.device()),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )


class DecoderResNet:
    """Two normalized 3x3 convolutions and the checkpoint's optional 1x1 skip."""

    def __init__(self, device, read, name, side, *, shortcut=False, max_rows=STRIP_ROWS):
        self.norm1 = _GroupNorm(device, read, name + ".norm1", side)
        self.norm2 = _GroupNorm(device, read, name + ".norm2", side)
        self.conv1 = _Conv(device, read, name + ".conv1", side, max_rows=max_rows)
        self.conv2 = _Conv(device, read, name + ".conv2", side, max_rows=max_rows)
        # TT-NN bypasses convolution slicing for the 1x1 shortcut. Bound its matmul on
        # the 1024px decode path, where the whole-map shortcut otherwise fills L1.
        projection = _ShortcutProjection if side > 256 else _Conv
        self.shortcut = (
            projection(device, read, name + ".conv_shortcut", side, max_rows=max_rows)
            if shortcut
            else None
        )

    def __call__(self, x):
        import ttnn

        hidden = self.conv1(ttnn.silu(self.norm1(x)))
        hidden = self.conv2(ttnn.silu(self.norm2(hidden)))
        if self.shortcut is not None:
            x = self.shortcut(x)
        return ttnn.add(hidden, x)


class _SpatialAttention:
    def __init__(self, device, read, name, side):
        self.norm = _GroupNorm(device, read, name + ".group_norm", side)
        self.q = _BiasedLinear(device, read, name + ".to_q")
        self.k = _BiasedLinear(device, read, name + ".to_k")
        self.v = _BiasedLinear(device, read, name + ".to_v")
        self.out = _BiasedLinear(device, read, name + ".to_out.0")
        self.program = ops.sdpa_config(device)

    def __call__(self, x):
        import ttnn

        normalized = self.norm(x)
        q, k, v = self.q(normalized), self.k(normalized), self.v(normalized)
        del normalized
        # [1,1,H*W,512] is already in the single-head SDPA layout. The pinned program
        # streams 32-row K/V tiles and accumulates the online softmax in FP32.
        attended = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            scale=512**-0.5,
            program_config=self.program,
            compute_kernel_config=ops.compute_config(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        del q, k, v
        return ttnn.add(x, self.out(attended))


class DecoderMiddle:
    def __init__(self, device, read, side, *, max_rows=STRIP_ROWS):
        prefix = "decoder.mid_block."
        self.first = DecoderResNet(device, read, prefix + "resnets.0", side, max_rows=max_rows)
        self.attention = _SpatialAttention(device, read, prefix + "attentions.0", side)
        self.last = DecoderResNet(device, read, prefix + "resnets.1", side, max_rows=max_rows)

    def __call__(self, x):
        return self.last(self.attention(self.first(x)))


class DecoderUpsample:
    def __init__(self, device, read, index, side, *, max_rows=STRIP_ROWS):
        self.side = side
        self.conv = _Conv(
            device,
            read,
            f"decoder.up_blocks.{index}.upsamplers.0.conv",
            2 * side,
            row_major=True,
            max_rows=max_rows,
        )

    def __call__(self, x):
        import ttnn

        side, channels = self.side, x.shape[-1]
        sticks = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        image = ttnn.reshape(sticks, (1, side, side, channels))
        up = ttnn.upsample(image, 2, mode="nearest", memory_config=ttnn.DRAM_MEMORY_CONFIG)
        del sticks, image
        return self.conv(up)


class DecoderUpBlock:
    def __init__(self, device, read, index, side, *, max_rows=STRIP_ROWS):
        prefix = f"decoder.up_blocks.{index}.resnets."
        change_width = index > 0 and UP_WIDTHS[index - 1] != UP_WIDTHS[index]
        self.resnets = tuple(
            DecoderResNet(
                device,
                read,
                prefix + str(i),
                side,
                shortcut=(i == 0 and change_width),
                max_rows=max_rows,
            )
            for i in range(3)
        )
        self.upsample = (
            DecoderUpsample(device, read, index, side, max_rows=max_rows) if index < 3 else None
        )

    def __call__(self, x):
        for resnet in self.resnets:
            x = resnet(x)
        return self.upsample(x) if self.upsample is not None else x


class DecoderOutput:
    def __init__(self, device, read, side, *, max_rows=STRIP_ROWS):
        self.norm = _GroupNorm(device, read, "decoder.conv_norm_out", side)
        self.conv = _Conv(device, read, "decoder.conv_out", side, max_rows=max_rows)

    def __call__(self, x):
        import ttnn

        return self.conv(ttnn.silu(self.norm(x)))


@contextmanager
def _time_stage(device, stage):
    if device is None:
        yield
        return

    import ttnn

    print(f"VAE {stage} start", file=sys.stderr, flush=True)
    start = perf_counter()
    yield
    ttnn.synchronize_device(device)
    print(f"VAE {stage} seconds={perf_counter() - start:.2f}", file=sys.stderr, flush=True)


class _DecoderLayers:
    def __init__(self, device, read, size, max_rows):
        self.stem = _Conv(device, read, "decoder.conv_in", size // 8, max_rows=max_rows)
        self.middle = DecoderMiddle(device, read, size // 8, max_rows=max_rows)
        self.up = tuple(
            DecoderUpBlock(device, read, i, size // 8 * 2**i, max_rows=max_rows)
            for i in range(len(UP_WIDTHS))
        )
        self.output = DecoderOutput(device, read, size, max_rows=max_rows)

    def __call__(self, latent, *, timing_device=None):
        with _time_stage(timing_device, "stem"):
            x = self.stem(_nhwc_rows(scale_latent(latent)))
        with _time_stage(timing_device, "middle"):
            x = self.middle(x)
        for i, block in enumerate(self.up):
            with _time_stage(timing_device, f"up{i}"):
                x = block(x)
        with _time_stage(timing_device, "rgb"):
            return self.output(x)


def _profile_decoder(device, read, size, strip_rows):
    """Build the pinned TT-NN programs and track their allocations without dispatch."""
    import ttnn

    if ttnn.graph.is_graph_capture_active():
        raise ValueError("VAE admission requires its own TT-NN graph capture")
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    ttnn.graph.disable_python_io_recording()
    try:
        layers = _DecoderLayers(device, read, size, strip_rows)
        side = size // 8
        latent = ttnn.empty(
            (1, 16, side, side),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        pack_rgb(layers(latent), size, size)
        del layers, latent
    finally:
        trace = ttnn.graph.end_graph_capture()
    return _memory_usage(trace)


class VAEDecoder:
    """Decode a final NCHW latent to HWC uint8 pages with no activation readback."""

    def __init__(self, device, read, size: int):
        self.strip_rows, self.memory = _admit(device, cache(read), size)
        self.device = device
        self.size = size
        self._read = read

    @cached_property
    def layers(self):
        # Only the requested resolution needs real prepared weights on the device.
        return _DecoderLayers(self.device, self._read, self.size, self.strip_rows)

    def decode_rgb(self, latent):
        side = self.size // 8
        if tuple(latent.shape) != (1, 16, side, side):
            raise ValueError(f"expected a (1,16,{side},{side}) Z-Image latent")
        if not self.memory.fits_l1(program_l1(self.device)):
            raise ValueError("insufficient contiguous L1 for the admitted VAE programs")
        timing_device = None
        if os.environ.get("ZIMAGE_VAE_TIMING") == "1":
            timing_device = self.device
            print(
                f"VAE size={self.size} strip_rows={self.strip_rows} l1_bytes={self.memory.l1_total}",
                file=sys.stderr,
                flush=True,
            )
        with _time_stage(timing_device, "prepare"):
            layers = self.layers
        return layers(latent, timing_device=timing_device)

    def __call__(self, latent):
        return pack_rgb(self.decode_rgb(latent), self.size, self.size)
