# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Plan the resident text tensors and peak scratch of the large Gemma models on one open chip.
The compact tied head reads the embedding table in vocabulary order, one tile block at a time."""

from dataclasses import dataclass

from .. import kernels, ops
from .gemma4_moe import DOWN, GU, kernel_pack

TILE_BYTES = {"bfp4": 576, "bfp8": 1088, "bf16": 2048}
VOCAB_BLOCK = 256  # vocabulary rows tiled together for the single-table head


def ceil_div(n, d):
    return -(-n // d)


@dataclass
class Budget:
    """DRAM bytes across all banks, including the last page stripe of each allocation."""

    banks: int
    alignment: int
    chips: int = 1  # a 1 x N mesh: ops.matrix splits whole-tile output columns over the chips
    resident: int = 0
    largest: int = 0
    scratch: int = 0

    def striped(self, count, size):
        """Bytes reserved by whole pages striped over the allocator's DRAM banks."""
        return (
            self.banks
            * ceil_div(count, self.banks)
            * ceil_div(size, self.alignment)
            * self.alignment
        )

    def pages(self, count, size, copies=1):
        size = self.striped(count, size)
        self.resident += size * copies
        self.largest = max(self.largest, size // self.banks)

    def matrix(self, ins, outs, fmt, *, sharded=False, experts=1, copies=1, split=False):
        """split: a weight made by ops.matrix, which keeps 1/chips of its columns on each chip."""
        rows, cols = ceil_div(ins, 32), ceil_div(outs, 32)
        if split and self.chips > 1 and outs % (32 * self.chips) == 0:
            cols //= self.chips
        if sharded:
            cols = ceil_div(cols, self.banks) * self.banks
        self.pages(experts * rows * cols, TILE_BYTES[fmt], copies)

    def workspace(self, *allocations, page=2048):
        """Peak of phases that run at different times. Each scratch allocation is interleaved."""
        sizes = [self.striped(ceil_div(size, page), page) for size in allocations]
        self.scratch = max(self.scratch, sum(sizes))
        self.largest = max(self.largest, max(sizes) // self.banks)

    @property
    def required(self):
        return self.resident + self.scratch

    def fits(self, view):
        return (
            self.required <= view.num_banks * view.total_bytes_free_per_bank
            and self.largest <= view.largest_contiguous_bytes_free_per_bank
        )


def _same_rows(ex, vocab):
    """Whether the two indexed BF16 tables can share the kernel head's rescore rows."""
    import torch

    if ex.embed_name == ex.head_name:
        return True
    a, b = ex.part(ex.embed_name), ex.part(ex.head_name)
    return all(torch.equal(a[i : i + 1024, :], b[i : i + 1024, :]) for i in range(0, vocab, 1024))


def memory_budget(ex, c, ids, context, head, banks, alignment, compact=False, cores=None, chips=1):
    """Count only the requested layers, their KV reservations, the embedding and requested head,
    on each chip of a 1 x chips mesh."""
    b = Budget(banks, alignment, chips)
    h, vocab, mlp = c.dim, c.vocab, c.intermediate
    native = kernels.enabled()
    b.pages(vocab, 2 * h)
    for kind in {c.types[layer] for layer in ids}:
        hd = c.head_dim_of(kind)
        b.matrix(context, hd, "bf16", copies=2)  # prefill cos and sin
        b.pages(context, 2 * hd, copies=2)  # the decode tables
    for layer in ids:
        kind = c.types[layer]
        hd = c.head_dim_of(kind)
        q, kv = hd * c.heads, hd * c.kv_heads_of(kind)
        single_k = compact and c.k_eq_v and kind == "full_attention"
        qkv = q + kv * (1 if single_k else 2)
        b.matrix(h, qkv, ex.formats[layer, "self_attn.q_proj"], sharded=native, split=True)
        b.matrix(q, h, ex.formats[layer, "self_attn.o_proj"], sharded=native, split=True)
        for name in ("gate", "up", "down"):
            ins, outs = (mlp, h) if name == "down" else (h, mlp)
            b.matrix(ins, outs, ex.formats[layer, f"mlp.{name}_proj"], sharded=native, split=True)
        if native:
            # native_weight uploads one tile row of unit scales while constructing each weight.
            b.workspace(ceil_div(max(qkv, mlp, h), 32) * TILE_BYTES["bf16"])
        b.pages(h // 32, 64, copies=7 if c.moe else 4)
        b.pages(hd // 32, 64, copies=2)
        b.matrix(context, kv, "bf16", copies=2)
        b.pages(1, 4 * (context // 32))
        # Residual, normed rows and the fused QKV, heads and rotary outputs or gate/up/activation.
        row = 2 * context
        b.workspace(
            row * h, row * h, row * (q + 2 * kv), row * q, row * kv, row * kv, row * max(q, kv)
        )
        b.workspace(row * h, row * h, row * mlp, row * mlp, row * mlp, row * mlp)
        if c.moe:
            e, i, k = c.experts, c.expert_dim, c.top_k
            b.matrix(h, e, "bf16", sharded=native)
            b.matrix(1, h, "bf16")
            # Residual, dense output and expert input are live through FP32 router normalization.
            b.workspace(
                row * h,
                row * h,
                row * h,
                4 * context * h,
                4 * context * h,
                4 * 32 * h,
                4 * context * e,
                page=4096,
            )
            if kernel_pack(ex, layer, c, banks):
                # Each expert rotates its extra gate/up tile pairs to the next bank.
                it, ht = i // 32, h // 32
                pack_banks = min(ht, banks)
                base, extra = divmod(it, pack_banks)
                pairs = e * base + (e // pack_banks) * extra + min(e % pack_banks, extra)
                etb = TILE_BYTES[ex.formats[layer, GU]]
                b.pages(pack_banks, pairs * 2 * ht * etb)
                b.pages(pack_banks, e * it * ceil_div(ht, pack_banks) * etb)
                b.pages(e, 16 * 4)  # byte offsets into each bank
                b.workspace(row * h, row * h, row * h, 4 * context * e, 2 * 32 * min(e, 32 * k) * i)
            else:
                b.matrix(h, 2 * i, ex.formats[layer, GU], experts=e)
                b.matrix(i, h, ex.formats[layer, DOWN], experts=e)
                b.pages(1, 2 * e)
                # Each of a row tile's separate outputs occupies a physical BF16 tile of height
                # 32 until concat. Compact gate/up and down each have one such tile per slot.
                slots = 32 * k
                b.workspace(
                    row * h,
                    row * h,
                    row * h,
                    row * h,
                    4 * context * e,
                    *([2 * 32 * h] * min(context, 32)),
                    4 * slots * i,
                    2 * slots * i,
                    2 * slots * i,
                    2 * slots * h,
                    4 * slots * h,
                    4 * slots * h,
                    page=4096,
                )
    if head:
        b.pages(h // 32, 64)
        if compact:
            block = min(VOCAB_BLOCK, vocab)
            b.workspace(
                b.striped(block, 2 * h), 2 * block * h, 4 * 32 * block, 4 * 32 * block, page=4096
            )
        elif native and chips == 1:
            chunks = 16
            block = ceil_div(vocab, 32 * chunks) * 32
            b.matrix(h, block, "bf16", sharded=True, copies=chunks)
            if block * chunks != vocab or not _same_rows(ex, vocab):
                b.pages(block * chunks, 2 * h)
            for rows in range(1, min(cores, kernels.HEAD_ROWS) + 1):
                b.pages(chunks * cores, 2 * rows * 8 * 4)  # 8 logit/ID records a core
                b.pages(32, 32 * 4)  # the rescore and pick output for this row count
            b.workspace(32 * block * 2)
        else:
            b.matrix(h, vocab, ex.head_format, sharded=native, split=True)
            b.workspace(32 * vocab * 2, 32 * vocab * 2)
    return b


def choose_layout(ex, c, ids, context, head, device, workspace=None):
    """Prefer the ordinary layout. Try the single-table, single-K layout for dense tied BFP8."""
    import ttnn

    from ..device import chips

    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    alignment = ttnn.device.get_dram_alignment()
    args = (ex, c, ids, context, head, view.num_banks, alignment)
    cores = None
    if kernels.enabled() and head:
        grid = device.compute_with_storage_grid_size()
        cores = grid.x * grid.y
    n = chips(device)
    budget = memory_budget(*args, cores=cores, chips=n)
    if budget.fits(view):
        if workspace is not None:
            workspace.limit = view.num_banks * view.total_bytes_free_per_bank - budget.required
        return False
    if (
        not c.moe
        and c.k_eq_v
        and (not head or (ex.head_name == ex.embed_name and ex.head_format == "bf16"))
        and all(ex.formats[i, "mlp.down_proj"] == "bfp8" for i in ids)
    ):
        budget = memory_budget(*args, compact=True, chips=n)
        if budget.fits(view):
            return True
    raise MemoryError(
        f"Gemma 4 context {context}, layers {ids}, head={head}: requires {budget.required} DRAM "
        f"bytes, {view.total_bytes_free_per_bank * view.num_banks} available; largest allocation "
        f"requires {budget.largest} bytes per bank, {view.largest_contiguous_bytes_free_per_bank} "
        "contiguous bytes available per bank"
    )


def table_logits(h, table, block=VOCAB_BLOCK):
    """Yield FP32 logits in vocabulary order from the one resident BF16 row-major table."""
    import ttnn

    vocab, dim = table.shape
    for start in range(0, vocab, block):
        w = ttnn.slice(table, [start, 0], [min(vocab, start + block), dim])
        w = ttnn.to_layout(w, ttnn.TILE_LAYOUT)
        yield (
            start,
            ttnn.matmul(
                h,
                w,
                transpose_b=True,
                dtype=ttnn.float32,
                compute_kernel_config=ops.compute_config(),
            ),
        )
        del w


def tied_top1(h, table, block=VOCAB_BLOCK):
    """FP32 block maxima and global IDs on device. Scanning upward retains the lower ID on ties."""
    import ttnn

    best = winner = None
    for start, logits in table_logits(h, table, block):
        value, local = ttnn.topk(logits, k=1, dim=-1, largest=True, sorted=True, stable=True)
        # All vocabulary indices fit exactly in FP32, including the block offset.
        token = ttnn.add(ttnn.typecast(local, ttnn.float32), float(start))
        if best is None:
            best, winner = value, token
        else:
            take = ttnn.gt(value, best)
            winner = ttnn.where(take, token, winner)
            best = ttnn.maximum(value, best)
        del logits
    return ttnn.to_layout(ttnn.typecast(winner, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
