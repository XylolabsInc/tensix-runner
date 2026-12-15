# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Run Ming-Image-0.2-Design from a validated bundle on one device."""

from collections.abc import Callable, Collection
from contextlib import suppress
from pathlib import Path
from typing import Self

from ... import device
from ...image_api import _check_canceled
from ..z_image.rng import latent_noise
from ..z_image.schedule import euler, make_schedule
from .bundle import FAMILY, MingBundle
from .condition import Conditioning
from .dit import MingDiT
from .vae import VAEDecoder

DEFAULT_STEPS = 12


class DenoisePipeline:
    """Prompt to the final FP32 latent: conditioning, then K-1 Euler updates."""

    def __init__(self, bundle, handle):
        self.bundle, self.device = bundle, handle
        self.condition = Conditioning(bundle, handle)
        self.dit = MingDiT(handle, bundle.transformer)
        self.shift = float(bundle.scheduler["shift"])

    def denoise(self, prompt, *, width, height, seed, steps, progress=None, cancelled=None):
        import ttnn

        if (width, height) not in self.bundle.supported_shapes:
            raise ValueError("unsupported Ming-Image resolution")
        shape = (1, self.bundle.transformer.config["in_channels"], height // 8, width // 8)
        if cancelled is not None:
            _check_canceled(cancelled)
        caption = direct = latent = rotary = nodes = rows = None
        try:
            caption, direct, text_rows = self.condition(prompt)
            ttnn.synchronize_device(self.device)
            if cancelled is not None:
                _check_canceled(cancelled)
            rows = self.dit.caption_rows(caption, direct)
            valid = caption.shape[-2] + text_rows
            nodes = make_schedule(self.device, steps, self.shift)
            latent = latent_noise(self.device, seed, shape)
            rotary = self.dit.position_rows(valid, shape)
            rows = self.dit.refine_caption(rows, rotary.caption, valid)
            for i in range(nodes.forwards):
                tau, delta = nodes.step(i)
                velocity = self.dit.forward(latent, rows, rotary, tau, valid)
                latent = euler(latent, velocity, delta)
                velocity = None
                ttnn.synchronize_device(self.device)
                if progress is not None:
                    progress(i + 1, nodes.forwards)
                if cancelled is not None:
                    _check_canceled(cancelled)
            return latent
        finally:
            caption = direct = rotary = nodes = rows = None


class MingImagePipeline:
    """A resident Ming-Image model that returns packed RGBA8 bytes."""

    family = FAMILY
    channels = 4
    default_steps = DEFAULT_STEPS

    @classmethod
    def load(cls, export_root: Path, *, device_id: int) -> Self:
        bundle = MingBundle(export_root)
        handle = device.open_device(device_id=device_id)
        return cls(bundle, handle)

    def __init__(self, bundle, handle):
        self._bundle, self._device = bundle, handle
        self._denoise = None
        self._decoders = {}
        try:
            self._device_info = device.info(handle)
            self._denoise = DenoisePipeline(bundle, handle)
            self._denoise.dit.load_blocks()
            for shape in sorted(bundle.supported_shapes):
                self._decoders[shape] = VAEDecoder(handle, bundle.vae, shape[0])
        except BaseException:
            with suppress(Exception):
                self.close()
            raise

    @property
    def supported_shapes(self) -> Collection[tuple[int, int]]:
        return self._bundle.supported_shapes

    @property
    def device_info(self) -> device.DeviceInfo:
        return self._device_info

    def prompt_token_count(self, prompt: str) -> int:
        if self._denoise is None:
            raise RuntimeError("the Ming-Image pipeline is closed")
        return self._denoise.condition.prompt(prompt).text_rows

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
            raise RuntimeError("the Ming-Image pipeline is closed")
        decoder = self._decoders.get((width, height))
        if decoder is None:
            raise ValueError("unsupported Ming-Image resolution")
        latent = packed = None
        try:
            latent = self._denoise.denoise(
                prompt,
                width=width,
                height=height,
                seed=seed,
                steps=steps,
                progress=lambda done, _total: on_progress(done),
                cancelled=cancelled,
            )
            _check_canceled(cancelled)
            packed = decoder(latent)
            ttnn.synchronize_device(self._device)
            _check_canceled(cancelled)
            return packed.to_bytes()
        finally:
            latent = packed = None

    def close(self) -> None:
        if self._device is None:
            return
        import ttnn

        handle, self._device = self._device, None
        self._decoders.clear()
        self._denoise = None
        try:
            ttnn.close_device(handle)
        finally:
            self._bundle.close()
