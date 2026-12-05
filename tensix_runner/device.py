# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""One Tenstorrent chip through ttnn, and what the runner needs to know about it, read from the
device itself: the architecture, the worker grid, the DRAM banks and the L1 per core. Nothing here
assumes a particular card (n150, n300's first chip, p100, p150, or ttsim's simulated chips)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceInfo:
    arch: str  # "wormhole_b0" or "blackhole"
    grid: tuple  # the compute grid (x, y)
    dram_banks: int
    l1_bytes: int  # a worker core's L1 not reserved by the firmware
    simulator: bool

    def __str__(self):
        sim = " (simulated)" if self.simulator else ""
        return (
            f"{self.arch}{sim}: compute grid {self.grid[0]} x {self.grid[1]}, "
            f"{self.dram_banks} DRAM banks, {self.l1_bytes // 1024} KiB of free L1 a core"
        )


def open_device(device_id=0, l1_small_size=24576, trace_region_size=0):
    """ttnn.open_device with the small L1 region convolutions and some kernels use, and a trace
    region when traces are wanted (ttsim runs without traces: slow dispatch only)."""
    import ttnn

    return ttnn.open_device(
        device_id=device_id, l1_small_size=l1_small_size, trace_region_size=trace_region_size
    )


def info(device):
    """The DeviceInfo of an open device."""
    import os

    import ttnn

    grid = device.compute_with_storage_grid_size()
    arch = device.arch()
    name = {ttnn.device.Arch.WORMHOLE_B0: "wormhole_b0", ttnn.device.Arch.BLACKHOLE: "blackhole"}
    return DeviceInfo(
        arch=name.get(arch, str(arch).split(".")[-1].lower()),
        grid=(grid.x, grid.y),
        dram_banks=device.dram_grid_size().x,
        l1_bytes=_l1_unreserved(device),
        simulator=bool(os.environ.get("TT_METAL_SIMULATOR")),
    )


def _l1_unreserved(device):
    """A worker core's L1 not reserved by the firmware (ttnn.device.get_max_worker_l1_unreserved_size)."""
    import ttnn

    f = ttnn.device.get_max_worker_l1_unreserved_size
    try:
        return int(f(device))
    except TypeError:  # the binding takes no device in some releases
        return int(f())


@dataclass(frozen=True)
class ProgramL1:
    """Bytes available from the aligned program base, up to the first live allocation.

    A program can reach into empty L1_SMALL. Stock streaming decisions use 95% of the
    ordinary bank, measured from the allocator base before the first buffer is aligned.
    """

    physical: int
    ordinary: int
    streaming_limit: int
    alignment: int
    grid: tuple
    arch: str


def program_l1(device):
    """Read the current contiguous worker L1 span. The allocator reports block offsets
    relative to each bank, with L1_SMALL immediately above the ordinary bank."""
    import ttnn

    worker = info(device)
    base = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)
    alignment = ttnn.get_dram_alignment()
    normal = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    small = ttnn.get_memory_view(device, ttnn.BufferType.L1_SMALL)
    small_start = base + normal.total_bytes_per_bank
    frontier = min(base + worker.l1_bytes, small_start + small.total_bytes_per_bank)
    for start, bank in ((base, normal), (small_start, small)):
        for block in bank.block_table:
            if block["allocated"] == "yes":
                frontier = min(frontier, start + int(block["address"]))
    ordinary_end = min(frontier, small_start)
    aligned_base = -(-base // alignment) * alignment
    return ProgramL1(
        max(0, frontier - aligned_base),
        max(0, ordinary_end - aligned_base),
        max(0, ordinary_end - base) * 95 // 100,
        alignment,
        worker.grid,
        worker.arch,
    )
