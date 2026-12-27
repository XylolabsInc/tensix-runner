# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device positions and gathers from the exported FP32 axial rotary tables."""

from dataclasses import dataclass
from math import prod

from ...host_memory import safe_open

from ._metal import launch, sticks

AXIS_PAIRS = (16, 24, 24)
AXIS_LENGTHS = (1536, 512, 512)
_POSITION_STICK = 16


def padded_rows(rows):
    return (rows + 31) // 32 * 32


def position_ids(device, caption_length: int, patch_grid: tuple[int, int, int], *, limit=512):
    """Return image and caption IDs, with [frame, y, x] in the first three columns.

    The remaining columns align each device row. All caption positions advance, including
    learned padding. Image padding gets the origin on all three axes.
    """
    import ttnn

    if type(caption_length) is not int or not 1 <= caption_length <= limit:
        raise ValueError(f"caption length must be between 1 and {limit}")
    frames, height, width = patch_grid
    if any(type(n) is not int or n < 1 for n in patch_grid):
        raise ValueError("patch grid dimensions must be positive integers")
    caption_rows = padded_rows(caption_length)
    if caption_rows + frames >= AXIS_LENGTHS[0] or any(
        n > capacity for n, capacity in zip((height, width), AXIS_LENGTHS[1:], strict=True)
    ):
        raise ValueError("patch grid exceeds the rotary tables")

    image_rows = prod(patch_grid)
    image = sticks((padded_rows(image_rows), _POSITION_STICK), ttnn.uint32, device)
    caption = sticks((caption_rows, _POSITION_STICK), ttnn.uint32, device)
    launch(
        "positions",
        (image,),
        image.shape[0],
        scratch_bytes=64,
        args=(image_rows, height, width, caption_rows + 1),
    )
    launch("positions", (caption,), caption_rows, scratch_bytes=64, args=(0, 1, 1, 0))
    return image, caption


@dataclass(frozen=True)
class RotaryRows:
    cos: object
    sin: object

    def for_attention(self):
        """The BF16, tiled [1, 1, S, 128] inputs of rotate-half attention."""
        import ttnn

        def tile(rows):
            return ttnn.reshape(
                ttnn.typecast(ttnn.to_layout(rows, ttnn.TILE_LAYOUT), ttnn.bfloat16),
                (1, 1, rows.shape[0], rows.shape[1]),
            )

        return tile(self.cos), tile(self.sin)


class RotaryTables:
    def __init__(self, device, axes):
        import torch
        import ttnn

        self.device = device
        self.axes = []
        for table, length, pairs in zip(axes, AXIS_LENGTHS, AXIS_PAIRS, strict=True):
            if table.dtype != torch.float32 or tuple(table.shape) != (length, pairs, 2):
                raise ValueError(f"expected an FP32 axis table of shape {(length, pairs, 2)}")
            self.axes.append(
                ttnn.as_tensor(
                    table.reshape(length, 2 * pairs),
                    dtype=ttnn.float32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )

    @classmethod
    def from_file(cls, device, path):
        with safe_open(path, framework="pt", device="cpu") as tables:
            return cls(device, (tables.get_tensor(f"axis{i}") for i in range(3)))

    def gather(self, ids):
        """Gather and duplicate each 64-pair row in FP32 for rotate-half."""
        import ttnn

        if len(ids.shape) != 2 or ids.shape[1] != _POSITION_STICK:
            raise ValueError("expected the device IDs from position_ids")
        rows = ids.shape[0]
        cos = sticks((rows, 128), ttnn.float32, self.device)
        sin = sticks((rows, 128), ttnn.float32, self.device)
        launch("rotary", (ids, *self.axes, cos, sin), rows, scratch_bytes=1600)
        return RotaryRows(cos, sin)
