# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Admission and staged buffers for one Nemotron-H prompt."""

import math
from contextlib import ExitStack
from dataclasses import dataclass

from ..device import program_l1
from .nemotron_h_export import ATTENTION, MAMBA, MLP, MOE, TILE

_KINDS = {"M": MAMBA, "*": ATTENTION, "-": MLP, "E": MOE}
_EXPORTS = {
    "NVIDIA-Nemotron-3-Nano-4B": (
        (3136, 96, 80, 256),
        "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-",
    ),
    "nemotron-3-nano": (
        (2688, 64, 64, 128),
        "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
    ),
}


def supported_export(export, cfg):
    manifest = export.manifest
    name = manifest.get("model")
    if export.records is None or name not in _EXPORTS:
        return False
    variant = manifest.get("variant", "")
    if not isinstance(variant, str):
        return False
    packed = (
        variant in ("bfp8", "bfp4")
        if name == "NVIDIA-Nemotron-3-Nano-4B"
        else ({"mamba_in=bfp4", "mamba_out=bfp8"} <= set(variant.split(" ", 1)[0].split(",")))
    )
    geometry, pattern = _EXPORTS[name]
    return (
        packed
        and (cfg.dim, cfg.ssm_heads, cfg.channels, cfg.chunk) == geometry
        and (cfg.taps, cfg.groups, cfg.state) == (4, 8, 128)
        and tuple(cfg.types) == tuple(_KINDS[k] for k in pattern)
    )


class PrefillCapacityError(MemoryError):
    """A prompt's convolution or scan cannot be admitted before dispatch."""


def load_kernels():
    import ttnn

    try:
        import gdn_pconv
        import mamba2_scan
    except ImportError:
        return None
    if not (
        hasattr(ttnn.experimental, "prepare_generic_op")
        and hasattr(gdn_pconv, "convolution_constants")
        and hasattr(mamba2_scan, "scan_constants")
    ):
        return None
    return gdn_pconv, mamba2_scan


@dataclass(frozen=True)
class Block:
    conv: object
    selectors: object
    y: object
    masks: object
    chunk: int


class PromptPrefill:
    """Reserve all extra DRAM and finalize both programs before issuing any command."""

    def __init__(self, model, rows):
        self._staged = ExitStack()
        try:
            self._prepare(model, rows)
        except BaseException:
            self.discard()
            raise

    def _prepare(self, model, rows):
        import ttnn

        self.device = model.device
        self.conv, self.scan = model._mamba_kernels
        self.layers = tuple(layer.mixer for layer in model.layers.values() if layer.kind == MAMBA)
        mx = self.layers[0]
        c = model.cfg
        self.dtype = ttnn.bfloat16 if mx.kernel_scan else ttnn.float32
        self.lengths = tuple(min(c.chunk, rows - start) for start in range(0, rows, c.chunk))
        self.scan_calls = 0
        if max(self.lengths) > self.conv.MAX_RT * TILE:
            raise PrefillCapacityError("prompt block is too long for convolution")
        if any(self._width(layer) != self._width(mx) for layer in self.layers):
            raise ValueError("Mamba projections do not share a prompt layout")
        chunks = {n: min(self.scan.CHUNK, -(-n // TILE) * TILE) for n in self.lengths}
        available = program_l1(self.device).ordinary
        block_resources = {}
        for n, chunk in chunks.items():
            conv_bytes = self.conv.prefill_l1_bytes(n, has_bias=True)
            scan_bytes = self.scan.prefill_l1_bytes(
                n, c.groups, c.ssm_heads, c.state, c.channels, chunk, self.dtype
            )
            if max(conv_bytes, scan_bytes) > available:
                raise PrefillCapacityError(
                    f"{n} rows need {conv_bytes} convolution and {scan_bytes} scan L1 bytes "
                    f"per core with {available} available"
                )
            block_resources[n] = {
                "scan_rows": chunk,
                "conv_l1_bytes_per_worker": conv_bytes,
                "scan_l1_bytes_per_worker": scan_bytes,
            }

        initial_dram = self._require_dram(0, 0)
        self.replicas = dict(model._mamba_replicas)
        self.constants = dict(model._mamba_constants)
        self.uploads = []
        if "conv" not in self.constants:
            self.constants["conv"] = self._reserve_upload(
                (9 * TILE, TILE), ttnn.bfloat16, self.conv.convolution_constants
            )
        for chunk in set(chunks.values()):
            if chunk not in self.constants:
                self.constants[chunk] = self._reserve_upload(
                    (4, chunk, chunk),
                    ttnn.float32,
                    self.scan.scan_constants,
                    chunk,
                )

        def new_state():
            return (
                self._allocate((1, 3, c.conv), ttnn.bfloat16),
                self._allocate((1, c.ssm_heads, c.state, c.channels), ttnn.float32),
            )

        self.destinations = {}
        self.current = {}
        slots = min(2, len(self.lengths))
        for layer in self.layers:
            if layer not in self.replicas:
                self.replicas[layer] = self._reserve_upload(
                    (5 * TILE, c.conv),
                    ttnn.bfloat16,
                    self.conv.convolution_weights,
                    *layer._conv_weights,
                )
            self.destinations[layer] = tuple(new_state() for _ in range(slots))

        self.blocks = {}
        layout = model._mamba_workspace
        for n, chunk in chunks.items():
            self.blocks[n] = Block(
                self._allocate((1, n, c.conv), ttnn.bfloat16),
                self.constants["conv"],
                self._allocate((1, n, c.inner), self.dtype),
                self.constants[chunk],
                chunk,
            )
        self._require_dram(*layout)
        variants = dict.fromkeys((n, i > 0) for i, n in enumerate(self.lengths))
        for n, carried in variants:
            # Interleaved descriptor keys use layout and formats. Projection addresses
            # are supplied at dispatch, so no projection has to run for preparation.
            last, dest = self._states(mx, carried)
            xd = self._allocate((1, n, self._width(mx)), ttnn.bfloat16, staged=False)
            try:
                self._programs(
                    mx, xd, self.blocks[n], last if carried else (None, None), dest, True
                )
            except MemoryError as exc:
                raise PrefillCapacityError(str(exc)) from exc
            except RuntimeError as exc:
                if "too large for kernel config buffer" not in str(exc).lower():
                    raise
                raise PrefillCapacityError(
                    f"program ring does not fit for {n} prompt rows"
                ) from exc
            finally:
                ttnn.deallocate(xd)
        final_dram = self._require_dram(*layout)
        self.admission = {
            "blocks": block_resources,
            "available_l1_bytes_per_worker": available,
            "dram_free_per_bank_before": initial_dram.total_bytes_free_per_bank,
            "dram_free_per_bank_after": final_dram.total_bytes_free_per_bank,
            "dram_contiguous_per_bank_after": final_dram.largest_contiguous_bytes_free_per_bank,
            "prepared_programs": 2 * len(variants),
        }

    @staticmethod
    def _width(mx):
        return mx.xd_dim + (mx.loc_inner if mx.win_fused is not None else 0)

    def _require_dram(self, total, largest):
        import ttnn

        view = ttnn.get_memory_view(self.device, ttnn.BufferType.DRAM)
        if (
            total > view.total_bytes_free_per_bank
            or largest > view.largest_contiguous_bytes_free_per_bank
        ):
            raise PrefillCapacityError(
                f"DRAM needs {total} bytes per bank ({largest} contiguous), with "
                f"{view.total_bytes_free_per_bank} free "
                f"({view.largest_contiguous_bytes_free_per_bank} contiguous)"
            )
        return view

    def _allocate(self, shape, dtype, *, staged=True):
        import ttnn

        pages = math.prod(shape[:-2]) * math.ceil(shape[-2] / TILE) * math.ceil(shape[-1] / TILE)
        page = TILE * TILE * (4 if dtype == ttnn.float32 else 2)
        alignment = ttnn.get_dram_alignment()
        per_bank = (
            math.ceil(pages / self.device.dram_grid_size().x)
            * math.ceil(page / alignment)
            * alignment
        )
        self._require_dram(per_bank, per_bank)
        try:
            tensor = ttnn.allocate_tensor_on_device(
                ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            )
        except RuntimeError as exc:
            if not any(
                s in str(exc).lower() for s in ("out of memory", "not enough space to allocate")
            ):
                raise
            raise PrefillCapacityError(f"DRAM allocation failed for {shape}") from exc

        if staged:
            self._staged.callback(ttnn.deallocate, tensor)
        return tensor

    def _reserve_upload(self, shape, dtype, make_host, *args):
        device_tensor = self._allocate(shape, dtype)
        self.uploads.append((make_host, args, device_tensor))
        return device_tensor

    def _states(self, layer, carried):
        states = self.destinations[layer]
        index = int(carried and len(states) > 1)
        return states[0], states[index]

    def begin(self):
        import ttnn

        for make_host, args, destination in self.uploads:
            ttnn.copy_host_to_device_tensor(make_host(*args), destination)
        self.uploads.clear()

    def _programs(self, mx, xd, block, initial, dest, prepare):
        history, state = initial
        next_history, next_state = dest
        c = mx.cfg
        co, _ = self.conv.prefill_conv(
            xd,
            history,
            mx.taps,
            channels=c.conv,
            bias=mx.bias,
            fp32_acc=True,
            split_state=False,
            out=block.conv,
            out_state=next_history,
            replica=self.replicas[mx],
            kernel_constants=block.selectors,
            prepare=prepare,
        )
        y, _ = self.scan.mamba2_scan(
            co,
            co,
            co,
            xd,
            state,
            num_heads=c.groups,
            num_v_heads=c.ssm_heads,
            head_k_dim=c.state,
            head_v_dim=c.channels,
            b_col=c.inner // TILE,
            c_col=(c.inner + c.group_state) // TILE,
            dt_col=c.conv,
            raw_gates=mx._chunk_gates,
            ssm_d=mx._chunk_d,
            chunk=block.chunk,
            out_dtype=self.dtype,
            out=block.y,
            out_state=next_state,
            constants=block.masks,
            prepare=prepare,
        )
        return y

    def run(self, mx, xd):
        states = self.destinations[mx]
        last = self.current.get(mx)
        dest = states[1] if len(states) == 2 and last is states[0] else states[0]
        result = self._programs(
            mx, xd, self.blocks[xd.shape[-2]], last or (None, None), dest, False
        )
        self.scan_calls += 1
        return result, dest

    def discard(self):
        # Tracebacks can still reference the tensors after admission refuses.
        self._staged.close()

    def publish(self, model):
        for mx, (history, state) in self.current.items():
            mx.history, mx.state = history, state
        model._mamba_replicas, model._mamba_constants = self.replicas, self.constants
        self._staged.pop_all()  # The model now owns the histories and reusable copies.
