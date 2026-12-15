# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""DRAM fit checks for the Phi-4 layouts on the stock Llama path.

Each interleaved buffer reserves the same number of aligned pages on every bank. We budget the
weights and allocated context at load, along with space for a decode step.
Before prefill, we check the live workspace for the actual padded prompt against the allocator.
"""

from .. import kernels
from ..device import info
from ..ops import TILE

_TILE_BYTES = {"bfp4": 576, "bfp8": 1088, "bf16": 2048}


def _ceil_div(n, d):
    return -(-n // d)


class LlamaMemory:
    """Per-bank DRAM reservations for this layer and context selection."""

    @classmethod
    def for_load(cls, device, export, cfg, max_seq, ids, head):
        """Check the selected Phi-4 layers' formats, chip support and stock DRAM budget."""
        import ttnn

        for i in ids:
            formats = {export.formats[i, f"self_attn.{name}_proj"] for name in "qkv"}
            if len(formats) != 1:
                raise NotImplementedError(f"layer {i}: q, k and v in different formats {formats}")
        chip = info(device)
        if cfg.dim == 5120 and chip.arch == "wormhole_b0" and (ids or head):
            raise NotImplementedError("Phi-4's 5120-wide RMSNorm requires Blackhole")
        if kernels.enabled():
            return None
        memory = cls(
            cfg, max_seq, len(ids), head, chip.dram_banks, ttnn.device.get_dram_alignment()
        )
        memory.check_load(device, export, ids)
        return memory

    def __init__(self, cfg, max_seq, layers, head, banks, alignment):
        self.cfg = cfg
        self.max_seq = max_seq
        self.layers = layers
        self.head = head
        self.banks = banks
        self.alignment = alignment

    def _pages(self, count, size):
        return _ceil_div(count, self.banks) * _ceil_div(size, self.alignment) * self.alignment

    def _tile(self, rows, width, fmt="bf16"):
        return self._pages(_ceil_div(rows, TILE) * _ceil_div(width, TILE), _TILE_BYTES[fmt])

    def weight_buffers(self, export, ids):
        """The loaded projections, residual norms, and optional embedding and head."""
        c = self.cfg
        q, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
        norm = self._tile(TILE, c.dim)
        for i in ids:
            # Each Q, K and V width ends on a tile boundary and they share a format.
            yield self._tile(c.dim, q + 2 * kv, export.formats[i, "self_attn.q_proj"])
            yield self._tile(q, c.dim, export.formats[i, "self_attn.o_proj"])
            for proj in ("gate", "up", "down"):
                yield self._tile(c.dim, c.intermediate, export.formats[i, f"mlp.{proj}_proj"])
            yield norm
            yield norm
        if self.head:
            yield self._pages(c.vocab, 2 * c.dim)
            yield self._tile(c.dim, c.vocab, export.head_format)
            yield norm

    def _rope_buffers(self, seq):
        d = self.cfg.head_dim
        return (self._tile(seq, d), self._pages(seq, 2 * d)) * 2

    def context_buffers(self, seq):
        """Both KV caches and the page table of each layer, plus both RoPE layouts."""
        c = self.cfg
        blocks = _ceil_div(seq, TILE)
        cache = self._tile(blocks * c.kv_heads * TILE, c.head_dim)
        return (cache, cache, self._pages(1, 4 * blocks)) * self.layers + self._rope_buffers(seq)

    def _step_buffers(self, rows, layers, head):
        """Groups of buffers live at the same time during a padded inference step."""
        c = self.cfg
        hidden = self._tile(rows, c.dim)
        if layers:
            query = self._tile(rows * c.heads, c.head_dim)
            key = self._tile(rows * c.kv_heads, c.head_dim)
            qkv = self._tile(rows, (c.heads + 2 * c.kv_heads) * c.head_dim)
            rope = self._tile(rows, c.head_dim)
            mlp = self._tile(rows, c.intermediate)
            # A full RoPE slice can be shared, and decode gathers a single row. Reserve space
            # for both tables throughout the layer, including during the SwiGLU multiply.
            yield (hidden, hidden, qkv, rope, rope)
            yield (hidden, query, key, key, qkv, rope, rope)
            yield (hidden, query, query, key, key, rope, rope)
            yield (hidden, hidden, hidden, rope, rope)
            yield (hidden, hidden, mlp, mlp, mlp, rope, rope)
        if head:
            logits = self._tile(TILE, c.vocab)
            yield (hidden, self._tile(TILE, c.dim), self._tile(TILE, c.dim), logits)
            yield (hidden, logits, self._pages(TILE, 2 * c.vocab))
        yield (hidden, self._pages(1, 4 * rows))  # embedding and its token IDs

    def _require(self, device, phases, operation):
        import ttnn

        view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        need = max(map(sum, phases))
        largest = max(map(max, phases))
        free = view.total_bytes_free_per_bank
        contiguous = view.largest_contiguous_bytes_free_per_bank
        if need > free or largest > contiguous:
            raise ValueError(
                f"{operation} at max_seq {self.max_seq} requires {need * self.banks} bytes of "
                f"DRAM, {free * self.banks} bytes available ({largest} bytes required for one "
                f"buffer per bank, {contiguous} contiguous bytes available per bank)"
            )

    def check_load(self, device, export, ids):
        """Check persistent allocations and peak decode workspace."""
        persistent = tuple(self.weight_buffers(export, ids)) + self.context_buffers(self.max_seq)
        decode = self._step_buffers(TILE, self.layers, self.head)
        self._require(device, [persistent + phase for phase in decode], "load")

    def check_context(self, needed):
        """Report the bytes an overlong sequence needs from the allocated context buffers."""
        if needed > self.max_seq:
            required = sum(self.context_buffers(_ceil_div(needed, TILE) * TILE)) * self.banks
            available = sum(self.context_buffers(self.max_seq)) * self.banks
            raise ValueError(
                f"{needed} positions exceed max_seq {self.max_seq}: context requires "
                f"{required} bytes, {available} bytes available in the allocated KV and RoPE"
            )

    def check_prefill(self, device, rows, *, layer_only=False):
        """Check the workspace for the prompt at its padded length."""
        self.check_context(rows)
        padded = _ceil_div(rows, TILE) * TILE
        phases = list(self._step_buffers(padded, self.layers, self.head and not layer_only))
        self._require(device, phases, f"prefill of {rows} positions")
