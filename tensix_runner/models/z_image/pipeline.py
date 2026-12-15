# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Run Z-Image-Turbo from a validated bundle on one device."""

from collections.abc import Callable, Collection
from contextlib import suppress
from pathlib import Path
from typing import Self

from ... import device
from ...image_api import _check_canceled
from .bundle import ZImageBundle
from .caption import CaptionEncoder
from .dit import DiT
from .rng import latent_noise
from .schedule import euler, make_schedule
from .vae import VAEDecoder


class DenoisePipeline:
    """Batch-one latent generation from a validated ZImageBundle and an open device."""

    def __init__(self, bundle, device):
        self.bundle, self.device = bundle, device
        self.caption = CaptionEncoder(bundle, device)
        self.dit = DiT(device, bundle.transformer)

    def denoise(
        self, prompt, *, width, height, seed, steps=9, guidance=0, progress=None, cancelled=None
    ):
        """Return the tiled FP32 NCHW latent. Progress receives (completed, total)."""
        import ttnn

        if (width, height) not in self.bundle.supported_shapes:
            raise ValueError("unsupported Z-Image-Turbo resolution")
        if guidance != 0:
            raise ValueError("Z-Image-Turbo requires guidance 0")
        shape = (1, self.bundle.transformer.config["in_channels"], height // 8, width // 8)
        if cancelled is not None:
            _check_canceled(cancelled)
        try:
            caption = self.caption.encode_caption(prompt)
            ttnn.synchronize_device(self.device)
            if cancelled is not None:
                _check_canceled(cancelled)
            nodes = make_schedule(self.device, steps)
            latent = latent_noise(self.device, seed, shape)
            rotary = self.dit.position_rows(caption.shape[-2], shape)
            caption = self.dit.refine_caption(caption, rotary.caption)
            # Conditioning can take time even before the first iteration.
            if cancelled is not None:
                ttnn.synchronize_device(self.device)
                _check_canceled(cancelled)
            for i in range(nodes.forwards):
                tau, delta = nodes.step(i)
                rows, time = self.dit.joint_input(latent, caption, rotary, tau)
                for j in range(self.dit.joint_layers):
                    rows = self.dit.block(f"layers.{j}")(rows, rotary.joint, time)
                latent = euler(latent, self.dit.velocity(rows, time, shape), delta)
                rows = time = None
                ttnn.synchronize_device(self.device)
                if progress is not None:
                    progress(i + 1, nodes.forwards)
                if cancelled is not None:
                    _check_canceled(cancelled)
            return latent
        finally:
            # Drop request tensors even when a callback leaves this frame in a traceback.
            nodes = latent = caption = rotary = tau = delta = rows = time = None


class ZImagePipeline:
    """A resident Z-Image-Turbo model that returns packed RGB8 bytes."""

    @classmethod
    def load(cls, export_root: Path, *, device_id: int) -> Self:
        bundle = ZImageBundle(export_root)
        try:
            handle = device.open_device(device_id=device_id)
        except BaseException:
            with suppress(Exception):
                bundle.close()
            raise
        return cls(bundle, handle)

    def __init__(self, bundle, handle):
        self._bundle, self._device = bundle, handle
        self._denoise = None
        self._decoders = {}
        try:
            self._device_info = device.info(handle)
            self._supported_shapes = bundle.supported_shapes
            self._denoise = DenoisePipeline(bundle, handle)
            self._denoise.dit.load_blocks()
            for shape in sorted(self._supported_shapes):
                self._decoders[shape] = VAEDecoder(handle, bundle.vae.get, shape[0])
        except BaseException:
            with suppress(Exception):
                self.close()
            raise

    @property
    def supported_shapes(self) -> Collection[tuple[int, int]]:
        return self._supported_shapes

    @property
    def device_info(self) -> device.DeviceInfo:
        return self._device_info

    def prompt_token_count(self, prompt: str) -> int:
        if self._denoise is None:
            raise RuntimeError("the Z-Image-Turbo pipeline is closed")
        return len(self._denoise.caption.prompt_ids(prompt))

    def generate(
        self,
        prompt: str,
        width: int,
        height: int,
        steps: int,
        seed: int,
        on_progress: Callable[[int], None],
        cancelled: Callable[[], bool],
    ) -> bytes:
        import ttnn

        if self._denoise is None:
            raise RuntimeError("the Z-Image-Turbo pipeline is closed")
        decoder = self._decoders.get((width, height))
        if decoder is None:
            raise ValueError("unsupported Z-Image-Turbo resolution")

        def progress(completed, _total):
            on_progress(completed)

        try:
            latent = self._denoise.denoise(
                prompt,
                width=width,
                height=height,
                seed=seed,
                steps=steps,
                progress=progress,
                cancelled=cancelled,
            )
            _check_canceled(cancelled)
            packed = decoder(latent)
            ttnn.synchronize_device(self._device)
            _check_canceled(cancelled)
            rgb = packed.to_bytes()
            _check_canceled(cancelled)
            return rgb
        finally:
            latent = packed = None

    def close(self) -> None:
        if self._device is None:
            return
        import ttnn

        handle, self._device = self._device, None
        bundle, self._bundle = self._bundle, None
        self._decoders.clear()
        self._denoise = None
        try:
            ttnn.close_device(handle)
        finally:
            bundle.close()
