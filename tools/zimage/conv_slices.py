# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare one height-sliced VAE convolution with a float32 CPU calculation.

Run from the repository root with ``python -m tools.zimage.conv_slices``. The
default input and weights are random. Pass --bundle and --latent to use the
actual decoder.conv_in weights and teacher-forced input from vae_stages.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from tensix_runner import device as device_api
from tensix_runner.models.z_image import vae
from tensix_runner.models.z_image._vae_plan import conv_plan
from tools.zimage.vae_stages import host, metrics, put, scale_latent_reference, vae_weights

NAME = "decoder.conv_in"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--in-channels", type=int, default=16)
    parser.add_argument("--out-channels", type=int, default=512)
    parser.add_argument(
        "--max-rows", type=int, default=32, help="use this decoder strip-height limit"
    )
    parser.add_argument(
        "--one-slice", action="store_true", help="force num_slices=1; may exceed L1"
    )
    parser.add_argument(
        "--act-block-h-override",
        type=int,
        choices=(0, 32),
        help="override the planner's setting: 0 lets TT-NN choose, 32 requests 32",
    )
    parser.add_argument("--row-major", action="store_true", help="use row-major input")
    parser.add_argument("--bundle", type=Path, help="use decoder.conv_in weights from this bundle")
    parser.add_argument("--latent", type=Path, help="use this safetensors file as the input latent")
    parser.add_argument("--latent-key", default="final_latent")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (
        not 1 <= args.max_rows <= vae.STRIP_ROWS
        or min(args.side, args.in_channels, args.out_channels, args.threads) < 1
    ):
        parser.error("--max-rows must be in [1, 32]; dimensions and threads must be positive")
    if (args.bundle is None) != (args.latent is None):
        parser.error("--bundle and --latent must be supplied together")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.bundle is not None:
        read = vae_weights(args.bundle)
        weight = read(NAME + ".weight")
        bias = read(NAME + ".bias")
        x = scale_latent_reference(load_file(args.latent, device="cpu")[args.latent_key])
        if tuple(weight.shape) != (args.out_channels, args.in_channels, 3, 3):
            parser.error("decoder.conv_in weights do not match the requested dimensions")
        if tuple(x.shape) != (1, args.in_channels, args.side, args.side):
            parser.error("latent shape does not match the requested dimensions")
    else:
        weight = (torch.randn(args.out_channels, args.in_channels, 3, 3) * 0.02).bfloat16()
        bias = (torch.randn(args.out_channels) * 0.02).bfloat16()
        x = torch.randn(1, args.in_channels, args.side, args.side).bfloat16()
    weights = {NAME + ".weight": weight, NAME + ".bias": bias}
    strip_rows, slices, block_h = conv_plan(args.side, args.in_channels, args.max_rows)
    if args.one_slice:
        slices = 1
    if args.act_block_h_override is not None:
        block_h = args.act_block_h_override

    import ttnn

    device = device_api.open_device(device_id=args.device_id)
    try:
        with patch.object(vae, "conv_plan", return_value=(strip_rows, slices, block_h)):
            layer = vae._Conv(
                device,
                weights.__getitem__,
                NAME,
                args.side,
                row_major=args.row_major,
                max_rows=args.max_rows,
            )
        configured_slices = layer.program["slice_config"].num_slices
        configured_block_h = layer.program["conv_config"].act_block_h_override
        print(
            f"side={args.side} in_channels={args.in_channels} out_channels={args.out_channels} "
            f"kernel=3x3 input_layout={'ROW_MAJOR' if args.row_major else 'TILE'} "
            f"strip_row_limit={strip_rows} num_slices={configured_slices} "
            f"max_output_slice_rows={-(-args.side // configured_slices)} "
            f"act_block_h_override={configured_block_h} "
            f"({'auto' if configured_block_h == 0 else 'requested'}) "
            f"input={'latent' if args.latent is not None else 'random'}",
            flush=True,
        )
        with torch.inference_mode():
            result = layer(put(device, x, row_major=args.row_major))
            reference = F.conv2d(x.float(), weight.float(), bias.float(), padding=1)
            pcc, difference = metrics(host(result, reference.shape), reference)
        print(
            f"{NAME} shape={tuple(reference.shape)} PCC={pcc:.7f} max_abs_diff={difference:.7g}",
            flush=True,
        )
        return int(not pcc >= 0.99)
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    raise SystemExit(main())
