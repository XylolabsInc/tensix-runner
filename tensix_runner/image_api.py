# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Shared host entry points for image requests (Z-Image-Turbo, Ming-Image) and PNG output."""

import json
import re
import secrets
import signal
from collections.abc import Callable, Collection
from contextlib import suppress
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol, Self

from .device import DeviceInfo

FAMILY = "z_image_turbo"
MING_FAMILY = "bailingmm_moe_v2_lite"
FAMILIES = (FAMILY, MING_FAMILY)
TEXT_POSITIONS = 512
DEFAULT_SIZE = "1024x1024"
DEFAULT_STEPS = 9
FAMILY_STEPS = {FAMILY: DEFAULT_STEPS, MING_FAMILY: 12}
MAX_PNG_BYTES = 8_388_608
MAX_METADATA_BYTES = 2_048
_MAX_SEED = 2**32 - 1
_SIZE = re.compile(r"([0-9]+)x([0-9]+)")
_ZERO = re.compile(r"[+-]?(?:0+(?:\.0*)?|\.0+)(?:[eE][+-]?[0-9]+)?")

REQUEST_FIELDS = {
    "prompt": lambda value: isinstance(value, str),
    "negative_prompt": lambda value: value is None or isinstance(value, str),
    "width": lambda value: type(value) is int,
    "height": lambda value: type(value) is int,
    "steps": lambda value: type(value) is int,
    "guidance": lambda value: type(value) in (int, float),
    "seed": lambda value: type(value) is int,
    "n": lambda value: type(value) is int,
}


class ImageRequestError(ValueError):
    """A rejected public image parameter."""

    def __init__(self, param: str, message: str):
        super().__init__(message)
        self.param = param


class ImageCanceled(Exception):
    """Inference stopped at a cancellation boundary."""


class ImageReplyTooLarge(Exception):
    """The encoded PNG exceeds the image result limit."""


class ImagePipeline(Protocol):
    """A resident Z-Image-Turbo bundle and its single device."""

    @classmethod
    def load(cls, export_root: Path, *, device_id: int) -> Self:
        """Load the export and own device cleanup, including on failure."""
        ...

    @property
    def supported_shapes(self) -> Collection[tuple[int, int]]:
        """The export's supported (width, height) pairs."""
        ...

    @property
    def device_info(self) -> DeviceInfo: ...

    def prompt_token_count(self, prompt: str) -> int:
        """Count templated positions on the host without truncation or RNG use.

        Include special tokens, as in caption.prompt_ids. A ValueError may report a
        prompt the tokenizer refuses, including one over the 512-position limit.
        """
        ...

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
        """Return contiguous HWC RGB8 bytes produced on the device.

        Check cancelled() at the text encoder, denoising and VAE boundaries and
        raise ImageCanceled when it is true. Call on_progress(completed) after
        each completed iteration (1 through steps - 1). Release request-local
        resources on cancellation, including if the progress callback raises.
        """
        ...

    def close(self) -> None:
        """Release the model, device and export."""
        ...


def export_family(export_root: str | Path) -> str | None:
    """The image family of an export's root config, or None."""
    try:
        config = json.loads((Path(export_root).expanduser() / "config.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None
    family = config.get("model_type") if isinstance(config, dict) else None
    return family if family in FAMILIES else None


def is_image_export(export_root: str | Path) -> bool:
    return export_family(export_root) is not None


def pipeline_family(pipeline) -> str:
    return getattr(pipeline, "family", FAMILY)


def load_pipeline(export_root: str | Path, *, device_id: int) -> ImagePipeline:
    root = Path(export_root).expanduser()
    family = export_family(root)
    if family is None:
        raise ImageRequestError(
            "model", "image generation requires a Z-Image-Turbo or Ming-Image export"
        )
    if family == MING_FAMILY:
        from .models.ming_image.pipeline import MingImagePipeline

        return MingImagePipeline.load(root, device_id=device_id)
    from .models.z_image.pipeline import ZImagePipeline

    return ZImagePipeline.load(root, device_id=device_id)


def _no_guidance(value) -> bool:
    """Ming-Image applies classifier-free guidance only above 1: accept 0 to 1."""
    try:
        number = Decimal(value) if isinstance(value, str) else Decimal(repr(float(value)))
    except (InvalidOperation, ValueError, OverflowError):
        return False
    return number.is_finite() and 0 <= number <= 1


def parse_size(value: str) -> tuple[int, int]:
    match = _SIZE.fullmatch(value)
    if match is None:
        raise ImageRequestError("size", "size must be WIDTHxHEIGHT")
    return int(match[1]), int(match[2])


def _validate_seed(seed: int) -> int:
    if type(seed) is not int or not 0 <= seed <= _MAX_SEED:
        raise ImageRequestError("seed", "seed must be an unsigned 32-bit integer")
    return seed


def resolve_seed(seed: int | None) -> int:
    return secrets.randbits(32) if seed is None else _validate_seed(seed)


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    width: int
    height: int
    steps: int
    guidance: int | float | str  # Wire and CLI decimal literals retain their exact value.
    seed: int
    n: int = 1
    negative_prompt: str | None = None

    def validate(self, family: str = FAMILY) -> None:
        if len(self.prompt) > 32_000 or not self.prompt.strip():
            raise ImageRequestError("prompt", "prompt must be nonblank and at most 32000 scalars")
        try:
            self.prompt.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ImageRequestError("prompt", "prompt must contain Unicode scalar values") from exc
        if (
            any(not 256 <= side <= 1536 or side % 32 for side in (self.width, self.height))
            or self.width * self.height > 1_572_864
        ):
            raise ImageRequestError(
                "size", "sides must be 256 to 1536 in multiples of 32, area at most 1572864"
            )
        if not 2 <= self.steps <= 100:
            raise ImageRequestError("steps", "steps must be an integer from 2 to 100")
        if family == MING_FAMILY:
            if not _no_guidance(self.guidance):
                raise ImageRequestError(
                    "guidance", "Ming-Image runs without guidance: guidance from 0 to 1"
                )
        else:
            zero = (
                _ZERO.fullmatch(self.guidance)
                if isinstance(self.guidance, str)
                else self.guidance == 0
            )
            if not zero:
                raise ImageRequestError("guidance", "Z-Image-Turbo requires guidance 0")
        _validate_seed(self.seed)
        if self.n != 1:
            raise ImageRequestError("n", "n must equal 1")
        if self.negative_prompt is not None:
            raise ImageRequestError("negative_prompt", "negative prompts require guidance")

    def validate_for_export(self, pipeline: ImagePipeline) -> None:
        if (self.width, self.height) not in pipeline.supported_shapes:
            raise ImageRequestError(
                "size", f"the export does not support {self.width}x{self.height}"
            )
        try:
            positions = pipeline.prompt_token_count(self.prompt)
        except ValueError as exc:
            raise ImageRequestError("prompt", str(exc)) from exc
        if not 1 <= positions <= TEXT_POSITIONS:
            raise ImageRequestError(
                "prompt", f"templated prompt has {positions} positions, limit {TEXT_POSITIONS}"
            )


def _check_canceled(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise ImageCanceled("image generation canceled")


def encode_png(rgb: bytes, width: int, height: int, channels: int = 3) -> bytes:
    from PIL import Image

    if not isinstance(rgb, bytes) or len(rgb) != width * height * channels:
        raise RuntimeError("the image pipeline returned an invalid RGB8 buffer")
    mode = {3: "RGB", 4: "RGBA"}[channels]
    with Image.frombytes(mode, (width, height), rgb) as image, BytesIO() as output:
        image.save(output, format="PNG")
        return output.getvalue()


def generate_png(
    pipeline: ImagePipeline,
    request: ImageRequest,
    *,
    cancelled: Callable[[], bool],
    on_progress: Callable[[int, int], None] | None = None,
) -> bytes:
    """Validate against the export, announce start, run inference and encode RGB8."""
    _check_canceled(cancelled)
    request.validate_for_export(pipeline)
    _check_canceled(cancelled)
    total = request.steps - 1
    if on_progress is not None:
        on_progress(0, total)
    _check_canceled(cancelled)

    last = 0

    def step_completed(completed: int) -> None:
        nonlocal last
        if type(completed) is not int or not last < completed <= total:
            raise RuntimeError("the image pipeline reported invalid denoising progress")
        last = completed
        if on_progress is not None:
            on_progress(completed, total)
        _check_canceled(cancelled)

    rgb = pipeline.generate(
        request.prompt,
        request.width,
        request.height,
        request.steps,
        request.seed,
        step_completed,
        cancelled,
    )
    _check_canceled(cancelled)
    channels = getattr(pipeline, "channels", 3)
    png = encode_png(rgb, request.width, request.height, *(() if channels == 3 else (channels,)))
    _check_canceled(cancelled)
    if len(png) > MAX_PNG_BYTES:
        raise ImageReplyTooLarge(f"PNG is {len(png)} bytes, limit is {MAX_PNG_BYTES} bytes")
    return png


def write_png_atomic(out: str | Path, png: bytes, *, cancelled: Callable[[], bool]) -> None:
    destination = Path(out).expanduser()
    _check_canceled(cancelled)
    pending = None
    try:
        with NamedTemporaryFile(
            dir=destination.parent, prefix=".tensix-image-", delete=False
        ) as staged:
            pending = Path(staged.name)
            staged.write(png)
        # Select the outcome before rename. The CLI's handler only records SIGINT, including
        # any signal delivered when the mask is restored after a successful commit.
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
        try:
            _check_canceled(lambda: cancelled() or signal.SIGINT in signal.sigpending())
            pending.replace(destination)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
    except BaseException:
        if pending is not None:
            with suppress(OSError):
                pending.unlink()
        raise
