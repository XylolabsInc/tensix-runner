# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Pack a tiled BF16 decoder output on the device and encode its RGB bytes."""

from dataclasses import dataclass
from io import BytesIO

from ._metal import launch, sticks


@dataclass(frozen=True)
class RGB8:
    """HWC RGB (or RGBA) bytes in consecutive 32-pixel pages in device DRAM."""

    height: int
    width: int
    pages: object
    channels: int = 3

    def to_bytes(self) -> bytes:
        import ttnn

        return ttnn.to_torch(self.pages).numpy().tobytes()

    def to_png(self) -> bytes:
        """Read the packed bytes once and encode them without changing the pixels."""
        from PIL import Image

        mode = "RGBA" if self.channels == 4 else "RGB"
        with (
            Image.frombytes(mode, (self.width, self.height), self.to_bytes()) as image,
            BytesIO() as stream,
        ):
            image.save(stream, format="PNG")
            return stream.getvalue()


def pack_rgb(rgb, height: int, width: int, channels: int = 3) -> RGB8:
    """Convert [1,1,H*W,channels] BF16 rows (3 or 4 channels) to device HWC uint8."""
    import ttnn

    pixels = height * width
    if (
        height <= 0
        or width <= 0
        or pixels % 32
        or channels not in (3, 4)
        or tuple(rgb.shape) != (1, 1, pixels, channels)
        or tuple(rgb.padded_shape) != (1, 1, pixels, 32)
        or rgb.dtype != ttnn.bfloat16
        or rgb.layout != ttnn.TILE_LAYOUT
        or rgb.memory_config() != ttnn.DRAM_MEMORY_CONFIG
    ):
        raise ValueError("RGB packing needs interleaved DRAM BF16 tiles of 32 RGB pixels")
    pages = sticks((pixels // 32, 32 * channels), ttnn.uint8, rgb.device())
    launch(
        "pixels",
        (rgb, pages),
        pixels // 32,
        scratch_bytes=2048 + 32 * channels,
        constants=(channels,),
    )
    return RGB8(height, width, pages, channels)
