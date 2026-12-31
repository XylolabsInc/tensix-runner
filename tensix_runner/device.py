# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""One Tenstorrent chip through ttnn, and what the runner needs to know about it, read from the
device itself: the architecture, the worker grid, the DRAM banks and the L1 per core. Nothing here
assumes a particular card (n150, n300's first chip, p100, p150, or ttsim's simulated chips)."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path

from . import tp4_dense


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


def open_device(device_id=0, l1_small_size=24576, trace_region_size=0, chips=1):
    """ttnn.open_device with the small L1 region convolutions and some kernels use, and a trace
    region when traces are wanted (ttsim runs without traces: slow dispatch only). With chips > 1,
    the visible chips as one 1 x chips mesh over a 1D fabric (tensor parallel: ops.matrix splits
    each matrix by its output columns and ops.linear gathers them); TT_VISIBLE_DEVICES picks the
    chips."""
    import ttnn

    if chips > 1:
        if device_id:
            raise ValueError(
                "--chips opens the visible chips from the first: leave --device-id at 0"
            )
        _read_first_copy()
        import os

        from . import kernels as _kernels

        ttnn_file = getattr(ttnn, "__file__", None)
        if chips == 4 and ttnn_file and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
            cand = (
                Path(ttnn_file).resolve().parent
                / "tt_metal"
                / "fabric"
                / "mesh_graph_descriptors"
                / "p300_x2_1x4_mesh_graph_descriptor.textproto"
            )
            if not cand.is_file():
                cand = Path(__file__).resolve().parent / "mesh" / "p300_x2_1x4.textproto"
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = str(cand)
        ring_default = chips == 4 and _kernels.enabled()
        default_fab = "FABRIC_1D_RING" if ring_default else "FABRIC_1D"
        f_name = os.environ.get("TENSIX_FABRIC_CONFIG", default_fab).strip().upper()
        f_cfg = getattr(ttnn.FabricConfig, f_name, ttnn.FabricConfig.FABRIC_1D)
        default_pkt = "8192" if (ring_default or chips == 2) else "0"
        pkt_s = (
            os.environ.get("TENSIX_FABRIC_PKT")
            or os.environ.get("TENSIX_FABRIC_PACKET_BYTES")
            or default_pkt
        ).strip()
        pkt_sz = int(pkt_s or "0")
        if pkt_sz > 0 and hasattr(ttnn, "FabricRouterConfig"):
            rcfg = ttnn.FabricRouterConfig()
            rcfg.max_packet_payload_size_bytes = pkt_sz
            ttnn.set_fabric_config(f_cfg, router_config=rcfg)
        else:
            ttnn.set_fabric_config(f_cfg)
        mesh = ttnn.open_mesh_device(
            ttnn.MeshShape(1, chips),
            l1_small_size=l1_small_size,
            trace_region_size=trace_region_size,
        )
        if hasattr(mesh, "id"):
            tp4_dense.LOCKSTEP_MESHES.add(mesh.id())
        return mesh
    return ttnn.open_device(
        device_id=device_id, l1_small_size=l1_small_size, trace_region_size=trace_region_size
    )


def _read_first_copy():
    """On a mesh every activation is replicated (ops.matrix splits only the matrices, and ops.linear
    gathers their products), so a host read of a tensor held by several chips takes the first chip's
    copy instead of asking for a mesh composer. Installed once, when a mesh opens."""
    import ttnn

    if getattr(ttnn.to_torch, "_first_copy", False):
        return
    to_torch = ttnn.to_torch

    def read(tensor, *args, mesh_composer=None, **kw):
        if mesh_composer is None:
            try:
                copies = ttnn.get_device_tensors(tensor)
            except (RuntimeError, TypeError, AttributeError):
                copies = None
            if copies is not None and len(copies) > 1:
                tensor = copies[0]
        return to_torch(tensor, *args, mesh_composer=mesh_composer, **kw)

    read._first_copy = True
    ttnn.to_torch = read


def chips(device):
    """How many chips a device spans: 1 for one chip, N for a 1 x N mesh."""
    plan = _active.get()
    if plan is not None:
        return plan.chips
    n = getattr(device, "get_num_devices", None)
    return int(n()) if callable(n) else 1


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

    plan = _active.get()
    if plan is not None:
        return plan.l1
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


@dataclass(frozen=True)
class DecodePlan:
    l1: ProgramL1
    chips: int
    kernel_scope: Callable[[int], AbstractContextManager]
    grid: object
    gather: tuple
    reduce: tuple
    fast_linear: object = None
    fast_rmsnorm: object = None


_active = ContextVar("decode_plan", default=None)


def decode_planned():
    return _active.get() is not None


def decode_launcher(name):
    plan = _active.get()
    return getattr(plan, name) if plan is not None else None


def worker_grid(device):
    plan = _active.get()
    return plan.grid if plan is not None else device.compute_with_storage_grid_size()


def decode_collective(op, n_chips):
    """Return a fresh kwargs dictionary for the current full-mesh collective."""
    plan = _active.get()
    if plan is None or (n_chips is not None and n_chips != plan.chips):
        return None
    return dict(plan.reduce if op == "all_reduce" else plan.gather)


def prepare_decode(model, *, rows=1, l1=None):
    """Snapshot the low L1 frontier after loading weights and persistent state."""
    import ttnn

    from . import kernels, ops

    if l1 is None:
        l1 = program_l1(model.device)
    # Allow eight simultaneous 32-row BF16 head shards on the busiest worker
    # (Q/K/V, cos/sin, rotation and join scratch). Charge at least one tile per
    # live interleaved vector. Keep the launchers' own CB margins in addition.
    c = model.cfg
    width = max(c.head_dim, getattr(c, "global_head_dim", 0) or 0)
    shard = 32 * (-(-width // 32) * 32) * 2
    workers = l1.grid[0] * l1.grid[1]
    # FLUNG denoises four tile rows together. Interleaved tiles stripe
    # linearly over the workers, including a partial final round.
    if type(rows) is not int or rows < 1:
        raise ValueError("decode rows must be a positive integer")
    tiles = (-(-rows // 32)) * (-(-c.dim // 32))
    vector = -(-tiles // workers) * 2048
    reserve = 8 * (shard + vector)
    span = l1.ordinary - reserve
    if span <= 0:
        raise ValueError(f"decode needs {reserve} bytes per worker, {l1.ordinary} available")
    limit = replace(l1, physical=span, ordinary=span, streaming_limit=span * 95 // 100)
    n = chips(model.device)

    def collective(op):
        if n == 1:
            return ()
        kw = ops._ccl_kwargs(ttnn, op=op, n_chips=n, device=model.device)
        return tuple(kw.items())

    return DecodePlan(
        limit,
        n,
        kernels.decode_scope(model.device),
        model.device.compute_with_storage_grid_size(),
        collective("all_gather"),
        collective("all_reduce"),
    )


def planned_decode(fn):
    """Use the same fixed budget for eager decode, warmup and trace capture."""

    @wraps(fn)
    def run(model, *args, **kwargs):
        dense = tp4_dense.selected(model)
        plan = dense.plan if dense is not None else getattr(model, "_decode_plan", None)
        if plan is None or _active.get() is plan:
            return fn(model, *args, **kwargs)
        token = _active.set(plan)
        try:
            with plan.kernel_scope(plan.l1.ordinary):
                return fn(model, *args, **kwargs)
        finally:
            _active.reset(token)

    return run
