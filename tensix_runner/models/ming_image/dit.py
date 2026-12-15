# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Ming-Image's DiT: Z-Image's blocks with two caption sources and zero-masked padding.

The caption stream is the 256 connector rows through cap_embedder (RMSNorm, linear) followed by
the already projected prompt rows, then zero rows up to a multiple of 32. The zero rows take
positions like Z-Image's learned padding but no row attends to them: attention runs in two
windows, the real rows and the padding.
"""

import torch

from ... import ops
from ..z_image.dit import (
    EPS,
    WIDTH,
    DiTBlock,
    DiTRotary,
    FinalProjection,
    TimeEmbedding,
    _BiasedLinear,
)
from ..z_image.patch import patchify
from ..z_image.positions import RotaryTables, position_ids


def windows(device, valid, total):
    """cu_window_seqlens [0, valid, total] (one window when nothing is padded)."""
    import ttnn

    bounds = [0, valid] if valid == total else [0, valid, total]
    return ttnn.from_torch(
        torch.tensor(bounds, dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )


class MingDiT:
    """Device stages of the batch-one Ming-Image transformer."""

    def __init__(self, device, component, *, layers=None):
        c = component.config
        if c["dim"] != WIDTH or c.get("norm_eps", EPS) != EPS or c.get("t_scale", 1000) != 1000:
            raise ValueError("unsupported Ming-Image transformer dimensions")
        self.device, self.component = device, component
        self.refiner_layers, self.joint_layers = c["n_refiner_layers"], c["n_layers"]
        self.time = TimeEmbedding(device, component.get)
        self.final = FinalProjection(device, component.get)
        self.image_linear = _BiasedLinear(device, component.get, "all_x_embedder.2-1")
        self.caption_linear = _BiasedLinear(device, component.get, "cap_embedder.1")
        self.caption_norm = ops.norm_weight(device, component.get("cap_embedder.0.weight"))
        self.rotary = RotaryTables(device, (component.rotary[f"axis{i}"] for i in range(3)))
        self._blocks = {}

    def block(self, name):
        if name not in self._blocks:
            self._blocks[name] = DiTBlock(self.device, self.component, name)
        return self._blocks[name]

    def load_blocks(self):
        for group, count in (
            ("context_refiner", self.refiner_layers),
            ("noise_refiner", self.refiner_layers),
            ("layers", self.joint_layers),
        ):
            for i in range(count):
                self.block(f"{group}.{i}")

    def position_rows(self, caption_length, latent_shape):
        import ttnn

        _, _, h, w = latent_shape
        image_ids, caption_ids = position_ids(
            self.device, caption_length, (1, h // 2, w // 2), limit=1024
        )
        image = self.rotary.gather(image_ids).for_attention()
        caption = self.rotary.gather(caption_ids).for_attention()
        joint = tuple(ttnn.concat([x, c], dim=2) for x, c in zip(image, caption, strict=True))
        return DiTRotary(image, caption, joint)

    def caption_rows(self, caption, direct):
        """cap_embedder over the 256 caption rows, then the projected prompt rows (zero tail)."""
        import ttnn

        rows = self.caption_linear(ops.rms_norm(caption, self.caption_norm, EPS))
        return ttnn.concat([rows, direct], dim=2)

    def refine_caption(self, rows, rotary, valid):
        window = windows(self.device, valid, rows.shape[-2])
        for i in range(self.refiner_layers):
            rows = self.block(f"context_refiner.{i}")(rows, rotary, windows=window)
        return rows

    def refine_image(self, latent, rotary, tau):
        import ttnn

        time = self.time(tau)
        batch, channels, h, w = latent.shape
        if (h // 2) * (w // 2) % 32:
            raise ValueError("image patch rows must fill whole tiles")
        image = ttnn.reshape(ttnn.typecast(latent, ttnn.bfloat16), (batch, channels, 1, h, w))
        image = self.image_linear(patchify(image))
        for i in range(self.refiner_layers):
            image = self.block(f"noise_refiner.{i}")(image, rotary, time)
        return image, time

    def joint_input(self, latent, caption, rotary, tau):
        import ttnn

        image, time = self.refine_image(latent, rotary.image, tau)
        return ttnn.concat([image, caption], dim=2), time

    def velocity(self, rows, time, latent_shape):
        import ttnn

        batch, channels, h, w = latent_shape
        return ttnn.reshape(self.final(rows, time, (batch, channels, 1, h, w)), latent_shape)

    def forward(self, latent, caption, rotary, tau, valid):
        """One velocity for a refined caption with `valid` real rows."""
        rows, time = self.joint_input(latent, caption, rotary, tau)
        image_rows = rows.shape[-2] - caption.shape[-2]
        window = windows(self.device, image_rows + valid, rows.shape[-2])
        for j in range(self.joint_layers):
            rows = self.block(f"layers.{j}")(rows, rotary.joint, time, windows=window)
        return self.velocity(rows, time, latent.shape)
