# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Admission and lifetime of single-row dense collectives on four chips."""

import os
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import wraps
from time import perf_counter

from .tp4_exports import is_known

TRACE_MB = 96


class DenseDecodeError(RuntimeError):
    """An admitted model could not finish or clean up and is unusable."""


class AdmissionCleanupError(RuntimeError):
    """Preflight could not restore the live mesh for stock decode."""


@dataclass(frozen=True)
class Admission:
    norm: object
    plan: object
    rank_free_l1: tuple[int, ...]
    trace_auto_advance: bool
    trace_mesh_advance: bool


def requested():
    return os.environ.get("TENSIX_TP4_DENSE_CCL", "1").strip() != "0"


def matches_export(export):
    kind = getattr(export, "model_type", None)
    return isinstance(kind, str) and is_known(kind.removesuffix("_text"), export)


def admitted(model):
    return isinstance(getattr(model, "_tp4", None), Admission)


def load_status(model):
    if reason := getattr(model, "_tp4_reason", None):
        path = "tp4-dense" if admitted(model) else "stock"
        return f"DECODE_PATH={path} ADMISSION_S={model._tp4_admission_seconds:.3f} REASON={reason}"
    return None


def _route(ttnn, model, plan):
    dev = model.device
    if dev.arch() != ttnn.device.Arch.BLACKHOLE or tuple(dev.shape) != (1, 4):
        return False
    if len(set(dev.get_device_ids())) != 4 or dev.get_submeshes():
        return False
    coords = [ttnn.MeshCoordinate(0, i) for i in range(4)]
    view = dev.get_view()
    if not all(view.is_local(coord) for coord in coords):
        return False
    gather = dict(plan.gather)
    if (
        gather.get("topology") != ttnn.Topology.Ring
        or gather.get("num_links") != 2
        or ttnn.get_fabric_config(dev) != ttnn.FabricConfig.FABRIC_1D_RING
        or ttnn.get_num_links(dev, 1) < 2
    ):
        return False
    nodes = [dev.get_fabric_node_id(coord) for coord in coords]
    return all(
        len(set(ttnn.get_forwarding_link_indices(dev, src, nodes[(i + step) % 4]))) >= 2
        for i, src in enumerate(nodes)
        for step in (-1, 1)
    )


# Ids of the meshes device.open_device opened: one lockstep allocator, so no L1 ranges per chip to ask for.
LOCKSTEP_MESHES = set()


def rank_free_l1(ttnn, mesh, l1):
    """Free bytes at the aligned program base of the least-free core on each rank."""
    base = ttnn.get_allocator_base_address(mesh, ttnn.BufferType.L1)
    base = -(-base // l1.alignment) * l1.alignment
    probe = ttnn.device.experimental_get_l1_occupied_ranges
    core_ranges = None
    # TT-NN prints a refused query as a critical error, so it isn't asked on the runner's own meshes.
    if not hasattr(mesh, "id") or mesh.id() not in LOCKSTEP_MESHES or mesh.get_submeshes():
        try:
            core_ranges = [probe(mesh, ttnn.MeshCoordinate(0, i)) for i in range(4)]
        except RuntimeError as error:
            if "AllocatorMode::HYBRID" not in str(error) or mesh.get_submeshes():
                raise
    if core_ranges is None:
        # The legacy root mesh has one lockstep allocator and no rank-scoped allocations.
        # Its live buffers use the same address on each rank.
        frontier = mesh.lowest_occupied_compute_l1_address()
        free = l1.ordinary if frontier is None else min(l1.ordinary, max(0, frontier - base))
        return (free,) * 4
    return tuple(
        min(
            l1.ordinary,
            min(
                (max(0, lo - base) for ranges in cores.values() for lo, hi in ranges if hi > base),
                default=l1.ordinary,
            ),
        )
        for cores in core_ranges
    )


def _free(ttnn, tensor):
    try:
        ttnn.deallocate(tensor)
    except Exception as error:
        raise AdmissionCleanupError("could not release a TP4 preflight tensor") from error


def _prepare_norms(ttnn, model, norm, *, post_pre, need):
    """Prepare both norm layouts without enqueueing either program."""
    from .device import program_l1

    dev = model.device
    hidden = model.cfg.dim
    packed = (hidden + 1023) // 1024 * 32
    l1 = ttnn.L1_MEMORY_CONFIG
    programs = []
    tensors = []

    def collect(io_tensors, program):
        tensors.extend(io_tensors)
        programs.append(program)

    with ExitStack() as buffers:

        def allocate(*args):
            tensor = ttnn.allocate_tensor_on_device(*args)
            buffers.callback(_free, ttnn, tensor)
            return tensor

        def tensor(rows, cols):
            return allocate(
                ttnn.Shape([1, 1, rows, cols]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1
            )

        builders = (allocate, collect)
        tensor(32, packed)  # The producer buffer remains live through the fused norm.
        gathered = tensor(32, packed * 4)
        sparse = tensor(1, hidden)
        first, nxt = model.layers[0], model.layers[1]
        eps = model.cfg.eps
        if post_pre:
            post_eps = model.cfg.post_norm_eps
            x, _ = norm.reduce4_post_pre_rmsnorm(
                gathered,
                sparse,
                first.post_attn_norm_dense,
                post_eps,
                first.pre_ffn_norm,
                eps,
                _prepare=builders,
            )
            norm.reduce4_post_pre_rmsnorm(
                gathered,
                x,
                first.post_ffn_norm_dense,
                post_eps,
                nxt.in_norm,
                eps,
                _prepare=builders,
            )
        else:
            x, _ = norm.reduce4_add_rmsnorm(
                gathered,
                sparse,
                first.mlp_norm,
                eps,
                dense_x_out=True,
                _prepare=builders,
            )
            norm.reduce4_add_rmsnorm(
                gathered,
                x,
                nxt.attn_norm,
                eps,
                dense_x_out=True,
                _prepare=builders,
            )
        peak = rank_free_l1(ttnn, dev, program_l1(dev))
        if min(peak) < need:
            raise ValueError(f"TP4 norm buffers need {need} bytes with live tensors, free {peak}")

        # One prepare either validates both layouts or leaves the native cache intact.
        # Each program has the same grid and kernel storage on any of the four ranks.
        mesh_program = ttnn.MeshProgramDescriptor()
        for i, program in enumerate(programs):
            edge = ttnn.MeshCoordinateRange(
                ttnn.MeshCoordinate(0, 2 * i), ttnn.MeshCoordinate(0, 2 * i + 1)
            )
            mesh_program[edge] = program
        ios = list({id(tensor): tensor for tensor in tensors}.values())
        ttnn.experimental.prepare_generic_op(ios, mesh_program_descriptor=mesh_program)
        return peak


def _description(error):
    detail = [line.strip() for line in str(error).splitlines() if line.strip()]
    if "info:" in detail:
        detail = detail[detail.index("info:") + 1 :]
    return f"{type(error).__name__}: {detail[0]}" if detail else type(error).__name__


def _prepare(model, *, post_pre):
    import ttnn

    from . import kernels
    from .device import prepare_decode, program_l1

    norm, linear = kernels.fast_rmsnorm_mod(), kernels.fast_linear_mod()
    head = getattr(model, "khead", None)
    if not hasattr(head, "pick_device") or getattr(head, "n_chips", 1) != 4:
        raise ValueError("dense TP4 needs the four-rank device LM head")
    if (
        norm is None
        or not hasattr(linear, "tp4_decode_scope")
        or not hasattr(norm, "tp4_dense_decode_l1_bytes")
        or not model._dense_tp4_layers()
    ):
        raise ValueError("loaded layers or kernels do not support dense TP4")
    if not callable(getattr(getattr(ttnn, "experimental", None), "prepare_generic_op", None)):
        raise RuntimeError("TT-NN experimental.prepare_generic_op is unavailable")  # noqa: TRY004
    dev = model.device
    stock_plan = getattr(model, "_decode_plan", None)
    if stock_plan is None or not _route(ttnn, model, stock_plan):
        raise ValueError("needs a local four-rank Blackhole ring with two links per edge")

    ttnn.synchronize_device(dev)
    real = program_l1(dev)
    available = rank_free_l1(ttnn, dev, real)
    free = min(available)
    l1 = replace(real, ordinary=free, physical=free, streaming_limit=free * 95 // 100)
    need = norm.tp4_dense_decode_l1_bytes(model.cfg.dim, l1.grid[0] * l1.grid[1], post_pre=post_pre)
    active = prepare_decode(model, l1=l1)
    if active.l1.ordinary < need:
        raise ValueError(
            f"TP4 norm buffers need {need} bytes after decode reserves, free {available}"
        )

    plan_scope = active.kernel_scope
    linear_scope = linear.tp4_decode_scope()

    @contextmanager
    def scope(span):
        with plan_scope(span), linear_scope():
            yield

    active = replace(active, kernel_scope=scope, fast_linear=linear, fast_rmsnorm=norm)
    try:
        if post_pre:
            model._pack_tp4_weights(norm)
        _prepare_norms(ttnn, model, norm, post_pre=post_pre, need=need)
    except BaseException:
        if post_pre:
            model._drop_tp4_weights()
        raise
    return Admission(
        norm,
        active,
        available,
        os.environ.get("TENSIX_TRACED_AUTO_ADVANCE", "1") != "0",
        os.environ.get("TENSIX_TRACED_MESH_ADVANCE", "1") != "0",
    )


def _trace_region_bytes(device):
    import ttnn

    view = ttnn.get_memory_view(device, ttnn.BufferType.TRACE)
    banks = device.dram_grid_size()
    return view.total_bytes_per_bank * banks.x * banks.y


def admit(model, kind, *, post_pre=False):
    """Select once after the model's persistent tensors and stock decode plan are live."""
    from . import kernels

    if (
        model.n_chips != 4
        or not kernels.enabled()
        or getattr(model, "final_norm", None) is None
        or set(model.layers) != set(range(model.cfg.layers))
    ):
        return
    start = perf_counter()
    if not is_known(kind, model.export):
        model._tp4_reason = "this export is not on the list of the dense four-chip path"
        model._tp4_admission_seconds = perf_counter() - start
        return
    try:
        if not requested():
            model._tp4_reason = "TENSIX_TP4_DENSE_CCL=0"
            return
        try:
            if model.trace:
                region = _trace_region_bytes(model.device)
                # A zero-sized reservation uses TT-NN's dynamic DRAM trace allocator.
                if 0 < region < (TRACE_MB << 20):
                    model._tp4_reason = (
                        f"fixed trace region needs at least {TRACE_MB} MiB for dense TP4"
                    )
                    return
            model._tp4 = _prepare(model, post_pre=post_pre)
        except AdmissionCleanupError:
            raise
        except Exception as error:  # noqa: BLE001 - Any failed preparation keeps the stock path.
            model._tp4_reason = _description(error)
            return
        model._tp4_state = "ready"
        model._tp4_stock_request = False
        model._tp4_reason = "admitted"
    finally:
        model._tp4_admission_seconds = perf_counter() - start


def selected(model):
    if not admitted(model):
        return None
    _ready(model)
    return None if model._tp4_stock_request else model._tp4


def stock_request(model):
    """Drop any text trace before starting image, batch or speculative work."""
    if admitted(model) and not model._tp4_stock_request:
        model.release_trace()
        model._tp4_stock_request = True


def _ready(model):
    if model._tp4_state == "failed":
        raise DenseDecodeError(model._tp4_failure)
    if model._tp4_state != "ready":
        raise DenseDecodeError("the dense TP4 model is closed")


def _dispose(model, failure=None, *, interrupt=None):
    import ttnn

    from .models.qwen3 import Qwen3

    errors = []
    model._tp4_failure = failure or "dense TP4 cleanup was interrupted. The model is unusable"
    model._tp4_state = "failed"

    def record(step, error):
        nonlocal interrupt
        errors.append(f"{step} failed ({_description(error)})")
        if interrupt is None and not isinstance(error, Exception):
            interrupt = error

    if not getattr(model, "_tp4_trace_failed", False):
        try:
            Qwen3.release_trace(model)
        except BaseException as error:  # noqa: BLE001 - Record it and go on closing.
            record("trace release", error)
    try:
        ttnn.close_device(model.device)
    except BaseException as error:  # noqa: BLE001 - Record it and go on closing.
        record("mesh close", error)
    try:
        model.export.close()
    except BaseException as error:  # noqa: BLE001 - Record it and go on closing.
        record("export close", error)
    if failure is None and not errors:
        model._tp4_state = "closed"
        return
    message = failure or "dense TP4 cleanup failed. The model is unusable"
    model._tp4_failure = ". ".join((message, *errors))
    if interrupt is not None:
        interrupt.add_note(model._tp4_failure)
        return interrupt
    return DenseDecodeError(model._tp4_failure)


def close(model):
    """Close the admitted mesh once. Stock devices remain under caller ownership."""
    if not admitted(model) or model._tp4_state == "closed":
        return
    _ready(model)
    if failure := _dispose(model):
        raise failure


@contextmanager
def request(model, operation):
    """After validation, own a request's failure through device cleanup."""
    if not admitted(model):
        yield
        return
    _ready(model)
    if getattr(model, "_tp4_in_request", False):
        yield
        return
    model._tp4_in_request = True
    try:
        yield
    except BaseException as error:
        failure = f"dense TP4 {operation} failed ({_description(error)}). The model is unusable"
        interrupt = error if not isinstance(error, Exception) else None
        disposed = _dispose(model, failure, interrupt=interrupt)
        if disposed is error:
            raise
        raise disposed from error
    finally:
        model._tp4_in_request = False


def decode(step):
    @wraps(step)
    def run(model, token, pos):
        if not admitted(model):
            return step(model, token, pos)
        if type(pos) is not int or not 0 <= pos < model.max_seq:
            raise ValueError(f"position {pos!r} is outside 0..{model.max_seq - 1}")
        with request(model, step.__name__):
            return step(model, token, pos)

    return run


def release_trace(model):
    from .models.qwen3 import Qwen3

    if not admitted(model):
        return Qwen3.release_trace(model)
    with request(model, "trace release"):
        try:
            Qwen3.release_trace(model)
        except BaseException:
            model._tp4_trace_failed = True
            raise


@contextmanager
def capture_trace(ttnn, model, *, dense):
    """Keep ownership of an unpublished TP4 trace through capture and cleanup."""
    tid = ttnn.begin_trace_capture(model.device, cq_id=0)
    if not dense:
        yield tid
        ttnn.end_trace_capture(model.device, tid, cq_id=0)
        return
    try:
        try:
            yield tid
        except BaseException as error:
            try:
                ttnn.end_trace_capture(model.device, tid, cq_id=0)
            except BaseException as cleanup:
                if isinstance(error, Exception) and not isinstance(cleanup, Exception):
                    raise
                error.add_note(f"ending the unpublished trace failed: {_description(cleanup)}")
            raise
        else:
            ttnn.end_trace_capture(model.device, tid, cq_id=0)
    except BaseException as error:
        try:
            ttnn.release_trace(model.device, tid)
        except BaseException as cleanup:
            model._tp4_trace_failed = True
            if isinstance(error, Exception) and not isinstance(cleanup, Exception):
                raise
            error.add_note(f"releasing the unpublished trace failed: {_description(cleanup)}")
        raise
