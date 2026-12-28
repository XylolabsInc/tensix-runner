# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""A layer's paged KV cache for one or more independent sequences.

K and V live in blocks of BLOCK positions, [max_users * blocks, kv_heads, BLOCK, head_dim], with
a page table mapping each sequence's logical blocks to physical blocks.

- Single sequence (slot 0, shared pages via table(users)): a verify of T draft rows acts as T
  "users" sharing slot 0's blocks at consecutive positions p, p + 1, ..., p + T - 1; those rows
  are written serially so concurrent tile updates never overwrite one another.
- Multi-user batch decode (max_users > 1, disjoint pages via slot_table(slot) / batch_table(slots)):
  each user slot s owns strictly disjoint physical blocks [s * blocks .. (s + 1) * blocks - 1], so
  paged_update_cache and paged_scaled_dot_product_attention_decode run across all active users in
  parallel in a single dispatch each."""

import torch

from . import ops
from .device import decode_launcher

BLOCK = 32


class PagedKV:
    def __init__(self, device, kv_heads, head_dim, max_seq, *, max_users=1, k_chunk=None):
        import ttnn

        assert max_seq % BLOCK == 0, f"max_seq {max_seq} is not a multiple of {BLOCK}"
        if type(max_users) is not int or max_users < 1:
            raise ValueError(f"max_users {max_users!r} must be a positive integer")
        self.device, self.blocks = device, max_seq // BLOCK
        self.max_users = max_users
        self.total_blocks = self.max_users * self.blocks
        self.head_dim, self._one = head_dim, None
        # decode's key chunk: a power of two that divides max_seq, at most 512 and at most 32768
        # values of K a chunk (a chunk of 256 at head_dim 512 overflows a Blackhole core's L1)
        if k_chunk is None:
            k_chunk = min(512, max_seq & -max_seq, 32768 // head_dim)
        self._sdpa = ops.sdpa_config(device, k_chunk)
        shape = [self.total_blocks, kv_heads, BLOCK, head_dim]
        kw = {"dtype": ttnn.bfloat16, "layout": ttnn.TILE_LAYOUT, "device": device}
        self.k = ttnn.zeros(shape, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
        self.v = ttnn.zeros(shape, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
        self._tables = {}
        self._slot_tables = {}
        self._batch_slots, self._batch_table = None, None

    def _check_slot(self, slot):
        if type(slot) is not int or not 0 <= slot < self.max_users:
            raise ValueError(f"slot {slot!r} is outside 0..{self.max_users - 1}")

    def table(self, users=1):
        """The page table [users, blocks] (int32, row major, on the device): every row maps to
        slot 0's blocks in order (for single-sequence decode and speculative verify). Made once
        per user count."""
        import ttnn

        if users not in self._tables:
            t = torch.arange(self.blocks, dtype=torch.int32).repeat(users, 1)
            self._tables[users] = ttnn.from_torch(
                t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
            )
        return self._tables[users]

    def slot_table(self, slot=0):
        """The single-row page table [1, blocks] (int32, row major, on the device) owning
        disjoint physical blocks [slot * blocks .. (slot + 1) * blocks - 1]."""
        import ttnn

        self._check_slot(slot)
        if slot == 0:
            return self.table(1)
        if slot not in self._slot_tables:
            base = slot * self.blocks
            t = torch.arange(base, base + self.blocks, dtype=torch.int32).unsqueeze(0)
            self._slot_tables[slot] = ttnn.from_torch(
                t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
            )
        return self._slot_tables[slot]

    def batch_table(self, slots):
        """The multi-user page table [len(slots), blocks] (int32, row major, on the device)
        mapping each active user u to its strictly disjoint slot's physical blocks."""
        import ttnn

        key = tuple(slots)
        if not key:
            raise ValueError("batch_table requires at least one slot")
        for s in key:
            self._check_slot(s)
        if len(set(key)) != len(key):
            raise ValueError(f"batch_table slots must be distinct, got {key!r}")
        if key == (0,):
            return self.table(1)
        if len(key) == 1:
            return self.slot_table(key[0])
        if key != self._batch_slots:
            rows = [
                torch.arange(s * self.blocks, (s + 1) * self.blocks, dtype=torch.int32) for s in key
            ]
            t = torch.stack(rows, dim=0)
            self._batch_table = ttnn.from_torch(
                t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
            )
            self._batch_slots = key
        return self._batch_table

    def fill(self, k, v, *, page_table=None, slot=0):
        """A prefill's K and V [1, kv_heads, T, head_dim] from position 0 into slot."""
        import ttnn

        table = self.slot_table(slot) if page_table is None else page_table
        ttnn.experimental.paged_fill_cache(self.k, k, table, batch_idx=0)
        ttnn.experimental.paged_fill_cache(self.v, v, table, batch_idx=0)

    def update(self, k, v, pos, users=1, *, page_table=None, disjoint=False):
        """Decode rows [1, users, kv_heads (32), head_dim], height sharded one user a core, written
        at the positions in pos (int32 [users]).

        paged_update_cache rewrites, for each user and on that user's core, the whole tile of the
        block its row falls in, all users at once: users whose rows share a block keep only one of
        their rows (on ttsim, the last user's). A verify's rows are one sequence's consecutive
        positions, so they are written one user at a time (disjoint=False). When each user owns
        strictly disjoint physical pages (batch_table(slots)), disjoint=True writes all users in
        parallel in one dispatch per cache."""
        self.write_rows(
            ((k, self.k), (v, self.v)), pos, users, page_table=page_table, disjoint=disjoint
        )

    def write_rows(self, rows_and_caches, pos, users, *, page_table=None, disjoint=False):
        """Write each set of decode rows into its cache."""
        import ttnn

        if disjoint and users > 1 and page_table is None:
            raise ValueError(
                "disjoint=True with users > 1 requires an explicit disjoint page_table"
            )
        t = self.table(1) if page_table is None else page_table
        if users == 1 or disjoint:
            for rows, cache in rows_and_caches:
                ttnn.experimental.paged_update_cache(
                    cache, rows, update_idxs_tensor=pos, page_table=t
                )
            return
        if self._one is None:  # one user's row on one core
            core = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
            self._one = ttnn.create_sharded_memory_config(
                shape=(32, self.head_dim),
                core_grid=core,
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
        idx = [ttnn.slice(pos, [u], [u + 1]) for u in range(users)]
        for rows, cache in rows_and_caches:
            flat = ttnn.sharded_to_interleaved(rows, ttnn.L1_MEMORY_CONFIG)
            h, d = flat.shape[2], flat.shape[3]
            for u in range(users):
                one = ttnn.interleaved_to_sharded(
                    ttnn.slice(flat, [0, u, 0, 0], [1, u + 1, h, d]), self._one
                )
                ttnn.experimental.paged_update_cache(
                    cache, one, update_idxs_tensor=idx[u], page_table=t
                )
                ttnn.deallocate(one)
            ttnn.deallocate(flat)
        for i in idx:
            ttnn.deallocate(i)

    def attend(
        self,
        q,
        pos,
        scale,
        ckc,
        users=1,
        window=None,
        *,
        values=None,
        page_table=None,
        prefer_l1=False,
    ):
        """Decode attention of q [1, users, heads (32), head_dim] over each user's positions up to
        and including its own in pos (with window, only the last window of them).

        With `prefer_l1`, use interleaved L1 if the native circular buffers fit beside it.
        """
        import ttnn

        mem = ttnn.L1_MEMORY_CONFIG if prefer_l1 else ttnn.DRAM_MEMORY_CONFIG
        try:
            return ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q,
                self.k,
                self.v if values is None else values,
                page_table_tensor=self.table(users) if page_table is None else page_table,
                cur_pos_tensor=pos,
                scale=scale,
                compute_kernel_config=ckc,
                program_config=self._sdpa,
                sliding_window_size=window,
                memory_config=mem,
            )
        except RuntimeError as error:
            # TT-Metal 0.83.0 reports this allocator check before enqueueing SDPA.
            if not prefer_l1 or decode_launcher("fast_linear") is not None:
                raise
            message = str(error)
            if "Statically allocated circular buffers in program " not in message or (
                " clash with L1 buffers on core range " not in message
            ):
                raise
        return PagedKV.attend(
            self, q, pos, scale, ckc, users, window, values=values, page_table=page_table
        )


class SlidingKV(PagedKV):
    """A circular page cache with room for any window that straddles two partial pages."""

    def __init__(self, device, kv_heads, head_dim, max_seq, window):
        span = window + BLOCK - 1
        capacity = min(max_seq, (span + BLOCK - 1) // BLOCK * BLOCK)
        super().__init__(device, kv_heads, head_dim, capacity)
        self._phase, self._rotated = 0, None

    def _rotated_table(self, first):
        import ttnn

        phase = first % self.blocks
        if phase == 0:
            return self.table()
        if phase != self._phase:
            ids = [(phase + i) % self.blocks for i in range(self.blocks)]
            self._rotated = ttnn.from_torch(
                torch.tensor([ids], dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
            )
            self._phase = phase
        return self._rotated

    def fill(self, k, v, real_rows):
        pages = -(-real_rows // BLOCK)
        first = max(0, pages - self.blocks)
        start, end = first * BLOCK, pages * BLOCK
        if start or end != k.shape[-2]:
            k, v = k[..., start:end, :], v[..., start:end, :]
        super().fill(k, v, page_table=self._rotated_table(first))

    def decode_position(self, position):
        """Expose the current page and its predecessors in chronological order to SDPA."""
        first = max(0, position // BLOCK + 1 - self.blocks)
        return position - first * BLOCK, self._rotated_table(first)
