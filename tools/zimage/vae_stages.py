# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare every Z-Image VAE decoder operation with a float32 CPU calculation.

Run from the repository root with ``python -m tools.zimage.vae_stages``. The VAE
weights are loaded directly; the much larger DiT is not loaded.
The 1024 run is expensive on both the host and the device.
"""

import argparse
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from tensix_runner import device as device_api
from tensix_runner.models.z_image import vae
from tensix_runner.models.z_image.bundle import INDEX, _json, _vae_shapes


def vae_weights(bundle):
    root = bundle / "vae"
    config = _json(root / "config.json", follow_leaf=True)
    shapes = _vae_shapes(config, root)
    weight_map = _json(root / INDEX, follow_leaf=True).get("weight_map")
    if not isinstance(weight_map, dict) or weight_map.keys() != shapes.keys():
        raise ValueError("VAE weight index does not match its decoder configuration")

    @cache
    def read(name):
        filename = weight_map[name]
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError(f"invalid VAE shard name: {filename!r}")
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            value = shard.get_tensor(name)
        if value.dtype != torch.bfloat16 or tuple(value.shape) != shapes[name]:
            raise ValueError(f"invalid BF16 VAE tensor: {name}")
        return value

    return read


def put(device, x, *, row_major=False):
    import ttnn

    _, channels, height, width = x.shape
    x = x.to(torch.bfloat16).permute(0, 2, 3, 1).contiguous()
    if not row_major:
        x = x.reshape(1, 1, height * width, channels)
    return ttnn.as_tensor(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT if row_major else ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def host(tensor, shape):
    import ttnn

    batch, channels, height, width = shape
    return ttnn.to_torch(tensor).reshape(batch, height, width, channels).permute(0, 3, 1, 2)


def metrics(actual, expected):
    """Accumulate PCC in channel chunks instead of allocating full-size FP64 images."""
    if actual.shape != expected.shape:
        raise ValueError(f"shape mismatch: {tuple(actual.shape)} != {tuple(expected.shape)}")
    count = actual.numel()
    sx = sy = sxx = syy = sxy = max_diff = 0.0
    for first in range(0, actual.shape[1], 2):
        a = actual[:, first : first + 2].reshape(-1).double()
        b = expected[:, first : first + 2].reshape(-1).double()
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            return float("nan"), float("inf")
        sx += a.sum().item()
        sy += b.sum().item()
        sxx += a.dot(a).item()
        syy += b.dot(b).item()
        sxy += a.dot(b).item()
        max_diff = max(max_diff, (a - b).abs().max().item())
    vx = max(0.0, sxx - sx * sx / count)
    vy = max(0.0, syy - sy * sy / count)
    if vx == 0 or vy == 0:
        return (1.0 if max_diff == 0 else 0.0), max_diff
    return max(-1.0, min(1.0, (sxy - sx * sy / count) / math.sqrt(vx * vy))), max_diff


def conv(read, name, x):
    return F.conv2d(x, read(name + ".weight").float(), read(name + ".bias").float(), padding=1)


def scale_latent_reference(latent):
    cpu = latent.float()
    divided = (cpu.bfloat16().float() * (1.0 / 0.3611)).bfloat16().float()
    return (divided + 0.11572265625).bfloat16()


def norm(read, name, x):
    return F.group_norm(
        x, vae.GROUPS, read(name + ".weight").float(), read(name + ".bias").float(), vae.EPSILON
    )


def linear(read, name, x):
    y = F.linear(
        x.permute(0, 2, 3, 1), read(name + ".weight").float(), read(name + ".bias").float()
    )
    return y.permute(0, 3, 1, 2)


def attention(q, k, v, query_chunk=128):
    """Float32 SDPA without materializing the 16384-by-16384 score matrix."""
    batch, channels, height, width = q.shape
    q = q.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
    k = k.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
    v = v.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
    out = torch.empty_like(q)
    for start in range(0, height * width, query_chunk):
        scores = torch.bmm(q[:, start : start + query_chunk], k.transpose(1, 2)) * channels**-0.5
        out[:, start : start + query_chunk] = torch.bmm(scores.softmax(dim=-1), v)
    return out.reshape(batch, height, width, channels).permute(0, 3, 1, 2)


def ref_resnet(read, name, x, shortcut):
    hidden = conv(read, name + ".conv1", F.silu(norm(read, name + ".norm1", x)))
    hidden = conv(read, name + ".conv2", F.silu(norm(read, name + ".norm2", hidden)))
    if shortcut:
        hidden = hidden + F.conv2d(
            x,
            read(name + ".conv_shortcut.weight").float(),
            read(name + ".conv_shortcut.bias").float(),
        )
    else:
        hidden = hidden + x
    return hidden


def ref_attention(read, name, x):
    normalized = norm(read, name + ".group_norm", x)
    q, k, v = (linear(read, name + ".to_" + key, normalized) for key in ("q", "k", "v"))
    return x + linear(read, name + ".to_out.0", attention(q, k, v))


@dataclass
class Activation:
    tensor: object
    shape: tuple
    reference: object = None


class StageFailure(Exception):
    pass


class Checker:
    def __init__(self, device, read, *, teacher_forcing, keep_going):
        self.device = device
        self.read = read
        self.teacher_forcing = teacher_forcing
        self.keep_going = keep_going
        self.failed = False

    def report(self, name, tensor, reference):
        actual = host(tensor, reference.shape)
        pcc, difference = metrics(actual, reference)
        print(
            f"{name} shape={tuple(reference.shape)} PCC={pcc:.7f} max_abs_diff={difference:.7g}",
            flush=True,
        )
        if not math.isfinite(pcc) or pcc < 0.99:
            self.failed = True
            if not self.keep_going:
                raise StageFailure(name)

    def stage(self, name, inputs, device_fn, reference_fn, *, row_major=False):
        if self.teacher_forcing:
            cpu = [item.reference.to(torch.bfloat16).float() for item in inputs]
            device = [put(self.device, x, row_major=row_major) for x in cpu]
        else:
            device = [item.tensor for item in inputs]
            cpu = [host(item.tensor, item.shape).float() for item in inputs]
        expected = reference_fn(*cpu)
        result = device_fn(*device)
        self.report(name, result, expected)
        return Activation(result, tuple(expected.shape), expected if self.teacher_forcing else None)

    def resnet(self, layer, name, x):
        import ttnn

        original = x
        hidden = self.stage(
            name + ".norm1", [x], layer.norm1, lambda a: norm(self.read, name + ".norm1", a)
        )
        hidden = self.stage(name + ".silu1", [hidden], ttnn.silu, F.silu)
        hidden = self.stage(
            name + ".conv1", [hidden], layer.conv1, lambda a: conv(self.read, name + ".conv1", a)
        )
        hidden = self.stage(
            name + ".norm2", [hidden], layer.norm2, lambda a: norm(self.read, name + ".norm2", a)
        )
        hidden = self.stage(name + ".silu2", [hidden], ttnn.silu, F.silu)
        hidden = self.stage(
            name + ".conv2", [hidden], layer.conv2, lambda a: conv(self.read, name + ".conv2", a)
        )
        skip = original
        if layer.shortcut is not None:
            shortcut = name + ".conv_shortcut"
            skip = self.stage(
                shortcut,
                [original],
                layer.shortcut,
                lambda a: F.conv2d(
                    a,
                    self.read(shortcut + ".weight").float(),
                    self.read(shortcut + ".bias").float(),
                ),
            )
        self.stage(name + ".add", [hidden, skip], ttnn.add, torch.add)
        return self.stage(
            name,
            [original],
            layer,
            lambda a: ref_resnet(self.read, name, a, layer.shortcut is not None),
        )

    def spatial_attention(self, layer, name, x):
        import ttnn

        normalized = self.stage(
            name + ".group_norm",
            [x],
            layer.norm,
            lambda a: norm(self.read, name + ".group_norm", a),
        )
        projections = [
            self.stage(
                name + ".to_" + key,
                [normalized],
                module,
                lambda a, key=key: linear(self.read, name + ".to_" + key, a),
            )
            for key, module in (("q", layer.q), ("k", layer.k), ("v", layer.v))
        ]

        def device_attention(q, k, v):
            from tensix_runner import ops

            return ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=False,
                scale=512**-0.5,
                program_config=layer.program,
                compute_kernel_config=ops.compute_config(),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        attended = self.stage(name + ".sdpa", projections, device_attention, attention)
        projected = self.stage(
            name + ".to_out.0",
            [attended],
            layer.out,
            lambda a: linear(self.read, name + ".to_out.0", a),
        )
        self.stage(name + ".add", [x, projected], ttnn.add, torch.add)
        return self.stage(name, [x], layer, lambda a: ref_attention(self.read, name, a))

    def upsample(self, layer, name, x):
        import ttnn

        def device_upsample(a):
            channels = a.shape[-1]
            sticks = ttnn.to_layout(a, ttnn.ROW_MAJOR_LAYOUT)
            image = ttnn.reshape(sticks, (1, layer.side, layer.side, channels))
            return ttnn.upsample(image, 2, mode="nearest", memory_config=ttnn.DRAM_MEMORY_CONFIG)

        up = self.stage(
            name + ".nearest",
            [x],
            device_upsample,
            lambda a: F.interpolate(a, scale_factor=2, mode="nearest"),
        )
        self.stage(
            name + ".conv",
            [up],
            layer.conv,
            lambda a: conv(self.read, name + ".conv", a),
            row_major=True,
        )
        return self.stage(
            name,
            [x],
            layer,
            lambda a: conv(
                self.read, name + ".conv", F.interpolate(a, scale_factor=2, mode="nearest")
            ),
        )

    def run(self, layers, latent):
        import ttnn

        cpu = latent.float()
        expected = scale_latent_reference(latent).float()
        raw = ttnn.as_tensor(
            cpu,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        scaled = vae._nhwc_rows(vae.scale_latent(raw))
        self.report("scale_latent", scaled, expected)
        x = Activation(scaled, tuple(expected.shape), expected if self.teacher_forcing else None)
        x = self.stage(
            "decoder.conv_in", [x], layers.stem, lambda a: conv(self.read, "decoder.conv_in", a)
        )
        middle = "decoder.mid_block"
        x = self.resnet(layers.middle.first, middle + ".resnets.0", x)
        x = self.spatial_attention(layers.middle.attention, middle + ".attentions.0", x)
        x = self.resnet(layers.middle.last, middle + ".resnets.1", x)
        for i, block in enumerate(layers.up):
            for j, resnet in enumerate(block.resnets):
                x = self.resnet(resnet, f"decoder.up_blocks.{i}.resnets.{j}", x)
            if block.upsample is not None:
                x = self.upsample(block.upsample, f"decoder.up_blocks.{i}.upsamplers.0", x)
        x = self.stage(
            "decoder.conv_norm_out",
            [x],
            layers.output.norm,
            lambda a: norm(self.read, "decoder.conv_norm_out", a),
        )
        x = self.stage("decoder.silu_out", [x], ttnn.silu, F.silu)
        self.stage(
            "decoder.conv_out",
            [x],
            layers.output.conv,
            lambda a: conv(self.read, "decoder.conv_out", a),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("latent", type=Path, help="safetensors containing final_latent")
    parser.add_argument("--size", type=int, choices=(256, 1024), required=True)
    parser.add_argument(
        "--latent-key", default="final_latent", help="tensor key (default: final_latent)"
    )
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument(
        "--max-rows", type=int, help="use a recorded admission result instead of profiling"
    )
    parser.add_argument("--teacher-forcing", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.max_rows is not None and not 1 <= args.max_rows <= vae.STRIP_ROWS:
        parser.error(f"--max-rows must be in [1, {vae.STRIP_ROWS}]")
    torch.set_num_threads(args.threads)
    latent = load_file(args.latent, device="cpu")[args.latent_key]
    expected_shape = (1, 16, args.size // 8, args.size // 8)
    if tuple(latent.shape) != expected_shape:
        parser.error(f"latent must have shape {expected_shape}, got {tuple(latent.shape)}")
    read = vae_weights(args.bundle)
    import ttnn

    device = device_api.open_device(device_id=args.device_id)
    try:
        if args.max_rows is None:
            decoder = vae.VAEDecoder(device, read, args.size)
            strip_rows = decoder.strip_rows
        else:
            strip_rows = args.max_rows
        print(
            f"size={args.size} strip_rows={strip_rows} teacher_forcing={args.teacher_forcing}",
            flush=True,
        )
        layers = (
            decoder.layers
            if args.max_rows is None
            else vae._DecoderLayers(device, read, args.size, strip_rows)
        )
        checker = Checker(
            device, read, teacher_forcing=args.teacher_forcing, keep_going=args.continue_on_error
        )
        try:
            with torch.inference_mode():
                checker.run(layers, latent)
        except StageFailure:
            pass
        return int(checker.failed)
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    raise SystemExit(main())
