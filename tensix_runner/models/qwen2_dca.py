# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Dense Dual Chunk Attention for Qwen2.5-1M.

For C = chunk_size and S = C - local_size, key j uses j % S. Query i uses
r = i % S, min(S + r, C), or C against keys in its own, previous, or older
groups. Through length C, the only cross-group case has i = S + r < C and
j < S. The phase difference is i - j there and within either group. The
length gain is also one, so ordinary RoPE suffices for a cache of length <= C.

For longer caches, give each key group its own slice of the dot product.
Concatenating the corresponding query rotations and zero-extending each key
into its slice yields the DCA logits with one global causal softmax. Only the
temporary SDPA inputs are wide. Paged K and V stay at the model head width.
"""

from dataclasses import dataclass

import torch

from .. import ops
from ..kv import BLOCK
from ..rope import tables

PREFILL_ROWS = 2048


@dataclass(frozen=True)
class DualChunk:
    chunk_size: int
    local_size: int
    original_max_position_embeddings: int

    @classmethod
    def parse(cls, cfg):
        if cfg is None:
            return None
        if (
            not isinstance(cfg, dict)
            or cfg.keys() != cls.__annotations__.keys()
            or not all(type(x) is int and x > 0 for x in cfg.values())
            or cfg["chunk_size"] != cfg["original_max_position_embeddings"]
            or 2 * cfg["local_size"] >= cfg["chunk_size"]
            or (cfg["chunk_size"] - cfg["local_size"]) % BLOCK
        ):
            raise NotImplementedError(f"unsupported Qwen2 dual_chunk_attention_config: {cfg!r}")
        return cls(**cfg)

    @property
    def stride(self):
        return self.chunk_size - self.local_size

    def groups(self, n):
        return -(-n // self.stride)

    def indices(self, n):
        """K and one Q position per absolute key group. Future groups are causally masked."""
        positions = torch.arange(n, dtype=torch.int32)
        group, r = positions // self.stride, positions % self.stride
        previous = (r + self.stride).clamp_max(self.chunk_size)
        rows = [r]
        for key_group in range(self.groups(n)):
            other = torch.where(group == key_group + 1, previous, self.chunk_size)
            rows.append(torch.where(group == key_group, r, other))
        return torch.stack(rows)

    def gains(self, n):
        lengths = torch.arange(1, n + 1, dtype=torch.float32)
        return (1.0 + 0.1 * (lengths / self.original_max_position_embeddings).log()).clamp_min(1.0)

    def workspace_bytes(self, config, n):
        """Budget the expanded pages, their assembly and the current prompt block."""
        slots = self.groups(n)
        page_bytes = 2 * n * config.kv_width
        # Either two sets of widened keys during concat or widened K and V.
        # Also allow one narrow slice, its zero tensor and the prompt activations.
        rows = min(n, PREFILL_ROWS)
        columns = (
            2 * config.dim
            + (2 * slots + 2) * config.q_width
            + 2 * config.kv_width
            + 3 * config.intermediate
        )
        return 2 * (slots + 1) * page_bytes + 2 * rows * columns


class DualChunkRope:
    """Rotary and length tables shared across layers. Trace inputs contain only indices."""

    def __init__(self, device, config, max_seq):
        import ttnn

        self.device, self.plan, self.max_seq = device, config.dca, max_seq
        self.head_dim = config.head_dim
        # The schedule is fixed at load. Decode copies the position IDs of one column.
        self.schedule = self.plan.indices(max_seq)
        kw = {
            "device": device,
            "dtype": ttnn.bfloat16,
            "layout": ttnn.ROW_MAJOR_LAYOUT,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        }
        self.angles = tuple(
            ttnn.as_tensor(t, **kw)
            for t in tables(config.head_dim, self.plan.chunk_size + 1, config.theta)
        )
        gain = self.plan.gains(max_seq)[:, None].expand(-1, config.head_dim).contiguous()
        self.gain = ttnn.as_tensor(gain, **kw)

    def positions(self, start, rows, *, device=True, prompt_length=None):
        """Use the real prompt length for all prefill rows and each new length in decode."""
        import ttnn

        if start < 0 or rows < 1 or start + rows > self.max_seq:
            raise ValueError(
                f"Qwen2 positions [{start}, {start + rows}) exceed max_seq={self.max_seq}"
            )
        stop = start + rows
        if prompt_length is None:
            lengths = torch.arange(start, stop, dtype=torch.int32)
            schedule = self.schedule[:, start:stop]
        else:
            if not 0 < prompt_length <= self.max_seq:
                raise ValueError(
                    f"Qwen2 prompt length {prompt_length} outside max_seq={self.max_seq}"
                )
            lengths = torch.full((rows,), prompt_length - 1, dtype=torch.int32)
            schedule = self.schedule[: 1 + self.plan.groups(stop), start:stop]
        return ttnn.from_torch(
            torch.cat((schedule, lengths[None])),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device if device else None,
        )

    def prefill(self, start, n, prompt_length=None):
        total = start + n if prompt_length is None else prompt_length
        return self._lookup(self.positions(start, n, prompt_length=total), None)

    def decode(self, idx, shard_mc):
        return self._lookup(idx, shard_mc)

    def _lookup(self, idx, shard_mc):
        import ttnn

        n, rows = idx.shape
        angles = ttnn.slice(idx, [0, 0], [n - 1, rows])
        lengths = ttnn.slice(idx, [n - 1, 0], [n, rows])
        gain = ttnn.embedding(lengths, self.gain, layout=ttnn.TILE_LAYOUT)
        result = []
        for table in self.angles:
            # Scaling both rotations applies the factor once to Q and once to each
            # newly written K. Keys already in the cache retain their original gain.
            values = ttnn.embedding(angles, table, layout=ttnn.TILE_LAYOUT)
            scaled = ttnn.unsqueeze_to_4D(ttnn.multiply(values, gain))
            rotations = []
            for i in range(n - 1):
                part = ttnn.slice(scaled, [0, i, 0, 0], [1, i + 1, rows, self.head_dim])
                if shard_mc is not None:
                    part = ttnn.interleaved_to_sharded(ttnn.transpose(part, 1, 2), shard_mc)
                rotations.append(part)
            result.append(rotations)
        return tuple(result)


def _expand_pages(kv, plan, length):
    """Place a page's K in its group and V in the output prefix."""
    import ttnn

    pages = length // BLOCK
    step = plan.stride // BLOCK
    slots = plan.groups(length)
    parts = []
    for slot in range(slots):
        k = kv.k[slot * step : min(pages, (slot + 1) * step)]
        zero = ttnn.zeros_like(k)
        columns = [zero] * slots
        columns[slot] = k
        parts.append(ttnn.concat(columns, dim=3))
    k_wide = ttnn.concat(parts, dim=0)
    del parts
    v_wide = ttnn.pad(kv.v[:pages], [(0, 0)] * 3 + [(0, (slots - 1) * kv.head_dim)], 0.0)
    return k_wide, v_wide


def attend(model, kv, q, k, v, *, start=0, pos=None, users=1):
    """A tile-aligned prompt block, or one batch of causal decode positions."""
    import ttnn

    plan = model.cfg.dca
    table = kv.table(users)
    program = ops.sdpa_config(model.device, k_chunk=BLOCK)
    if pos is not None:
        # The reduction buffer holds (cores - 1) copies of the output and
        # two statistics. At 40 heads and width 512 that's 36 tiles per copy.
        program.max_cores_per_head_batch = 4
    kw = {
        "scale": model.cfg.attention_scale,
        "compute_kernel_config": ops.compute_config("hifi4"),
        "program_config": program,
        "memory_config": ttnn.DRAM_MEMORY_CONFIG,
    }
    if pos is None:
        end = start + q.shape[2]
        kv.fill(k, v, page_table=table[:, start // BLOCK :])
        if q.shape[-1] == kv.head_dim:
            keys, values = kv.k, kv.v
        else:
            keys, values = _expand_pages(kv, plan, end)
            table = table[:, : end // BLOCK]
        out = ttnn.transformer.chunked_scaled_dot_product_attention(
            q, keys, values, table, chunk_start_idx=start, **kw
        )
    else:
        kv.update(k, v, pos, users)
        # Use the allocated extent on every replay. cur_pos masks the unwritten suffix.
        keys, values = _expand_pages(kv, plan, model.max_seq)
        out = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q, keys, values, page_table_tensor=table, cur_pos_tensor=pos, **kw
        )
    return out[..., : kv.head_dim]
