# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Launch the DiT's bundled data-movement programs through stock TT-NN."""

from functools import cache
from pathlib import Path

from ... import ops


@cache
def _source(name):
    return Path(__file__).with_name(name + ".cpp").read_text()


def sticks(shape, dtype, device):
    import ttnn

    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), dtype, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )


def launch(name, tensors, work, *, scratch_bytes, args=(), constants=()):
    """Split page ranges across the live worker grid and launch one data-movement kernel."""
    import ttnn

    device = tensors[0].device()
    grid = device.compute_with_storage_grid_size()
    workers = min(work, grid.x * grid.y)
    cores = ops.user_grid(device, workers)
    addresses = [tensor.buffer_address() for tensor in tensors]
    compile_args = list(constants)
    for tensor in tensors:
        compile_args.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    ranges = ttnn.RuntimeArgs()
    for i in range(workers):
        start, end = i * work // workers, (i + 1) * work // workers
        ranges[i % grid.x][i // grid.x] = [start, end, *addresses, *args]
    kernel = ttnn.KernelDescriptor(
        kernel_source=_source(name),
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cores,
        compile_time_args=compile_args,
        runtime_args=ranges,
        config=ttnn.WriterConfigDescriptor(),
    )
    scratch = ttnn.CBDescriptor(
        total_size=scratch_bytes,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=0, data_format=ttnn.uint32, page_size=scratch_bytes
            )
        ],
    )
    # The generic API expects at least two IO entries even for write-only programs.
    io = list(tensors) if len(tensors) > 1 else [tensors[0], tensors[0]]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kernel], cbs=[scratch], semaphores=[]))


def fp32_indices(device, count):
    """Generate up to 128 ascending FP32 indices in one tiled logical row."""
    import ttnn

    if not 1 <= count <= 128:
        raise ValueError("FP32 index count must fit within 128")
    pages = (count + 31) // 32
    out = sticks((pages, 32), ttnn.float32, device)
    launch("indices", (out,), pages, scratch_bytes=128)
    row = ttnn.reshape(out, (1, 1, 1, pages * 32))
    if count != pages * 32:
        row = ttnn.slice(row, [0, 0, 0, 0], [1, 1, 1, count])
    return ttnn.to_layout(row, ttnn.TILE_LAYOUT)
