# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Whisper large-v3 and turbo. One bidirectional encoder and a decoder with per-window cross KV."""

import math

import torch

from .. import kernels, ops
from ..device import info
from ..kv import PagedKV
from .whisper_config import TOKEN_TABLE, Generation, parameters, settings

TILE = ops.TILE


def padded(n):
    return -(-n // TILE) * TILE


def _tile(device, value, dtype=None):
    import ttnn

    return ttnn.as_tensor(
        value,
        dtype=dtype or ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _pad_rows(x):
    """Extend a partial final tile with zero rows for SDPA's sequence-length contract."""
    import ttnn

    extra = padded(x.shape[-2]) - x.shape[-2]
    if extra:
        return ttnn.pad(x, [(0, 0), (0, 0), (0, extra), (0, 0)], 0.0)
    return x


def _norm(ex, device, name):
    return tuple(ops.norm_weight(device, ex.get(name + "." + k)) for k in ("weight", "bias"))


def _normalize(x, affine):
    import ttnn

    return ttnn.layer_norm(
        x,
        epsilon=1e-5,
        weight=affine[0],
        bias=affine[1],
        compute_kernel_config=ops.compute_config(),
    )


class Projection:
    """A biased transformer linear. Fused outputs keep their original tile boundaries and grid."""

    def __init__(self, model, prefix, names):
        ex = model.export
        names = [prefix + sub for sub in names]
        weights = [ex.get(name + ".weight") for name in names]
        fmt = ex.speech_formats[names[0] + ".weight"]
        biases = [
            ex.get(name + ".bias") if name + ".bias" in ex.weight_map else w.new_zeros(w.shape[0])
            for name, w in zip(names, weights, strict=True)
        ]
        self.weight = ops.matrix(
            model.device, torch.cat(weights) if len(weights) > 1 else weights[0], fmt
        )
        self.bias = _tile(model.device, torch.cat(biases).reshape(1, 1, 1, -1))

    def __call__(self, x):
        import ttnn

        return ttnn.add(ops.rows(ops.linear(x, self.weight), x.shape[-2]), self.bias)


class Block:
    """An encoder or decoder block. The decoder alone owns paged self KV and a cross projection."""

    def __init__(self, model, stack, index):
        self.model = model
        ex, device = model.export, model.device
        prefix = f"model.{stack}.layers.{index}."
        self.self_norm = _norm(ex, device, prefix + "self_attn_layer_norm")
        self.qkv = Projection(model, prefix, [f"self_attn.{q}_proj" for q in "qkv"])
        self.out = Projection(model, prefix, ["self_attn.out_proj"])
        self.mlp_norm = _norm(ex, device, prefix + "final_layer_norm")
        self.fc1 = Projection(model, prefix, ["fc1"])
        self.fc2 = Projection(model, prefix, ["fc2"])
        self.decoder = stack == "decoder"
        if self.decoder:
            self.cross_norm = _norm(ex, device, prefix + "encoder_attn_layer_norm")
            self.cross_q = Projection(model, prefix, ["encoder_attn.q_proj"])
            self.cross_kv = Projection(
                model, prefix, ["encoder_attn.k_proj", "encoder_attn.v_proj"]
            )
            self.cross_out = Projection(model, prefix, ["encoder_attn.out_proj"])
            self.pages = self.memory = None

    def _heads(self, x):
        import ttnn

        c = self.model.cfg
        rows = ttnn.reshape(x, (1, x.shape[-2], c.heads, c.head_dim))
        return ttnn.permute(rows, (0, 2, 1, 3))

    def set_memory(self, encoder):
        """Replace both caches for a new window using the encoder's final normalized output."""
        import ttnn

        self.pages = self.memory = None
        c = self.model.cfg
        kv = self.cross_kv(_pad_rows(encoder))
        k, v = ttnn.split(kv, c.dim, dim=3)
        self.memory = self._heads(k), self._heads(v)
        self.pages = PagedKV(self.model.device, c.heads, c.head_dim, c.target)

    def _attention(self, q, k, v, causal):
        import ttnn

        a = ttnn.transformer.scaled_dot_product_attention(
            ttnn.multiply(q, 1 / 8),
            k,
            v,
            is_causal=causal,
            scale=1.0,
            attn_mask=None if causal else self.model.source_mask(q.shape[2]),
            compute_kernel_config=ops.compute_config(),
            program_config=self.model.sdpa,
        )
        return ops.join_heads(a)

    def _paged(self, projected, position):
        import ttnn

        c, mc = self.model.cfg, self.model.head_shard
        q, k, v = ops.split_qkv(ops.rows(projected, 1), c.heads, c.heads, mc)
        self.pages.update(k, v, position)
        q = ttnn.multiply(q, 1 / 8, memory_config=mc)
        a = self.pages.attend(q, position, 1.0, ops.compute_config())
        joined = ops.join_heads(ttnn.to_memory_config(a, mc), c.heads)
        return ops.rows(ttnn.to_memory_config(joined, ttnn.DRAM_MEMORY_CONFIG), 1)

    def __call__(self, x, position=None):
        """Return residual rows before the tower's final norm. Position selects one paged step."""
        import ttnn

        rows = x.shape[-2]
        c = self.model.cfg
        qkv = self.qkv(_normalize(x, self.self_norm))
        if position is None:
            q, k, v = ops.split_qkv(_pad_rows(qkv), c.heads, c.heads)
            if self.decoder:
                self.pages.fill(k, v)
            attended = self._attention(q, k, v, self.decoder)
        else:
            attended = self._paged(qkv, position)
        x = ttnn.add(x, self.out(ops.rows(attended, rows)))
        if self.decoder:
            q = self._heads(_pad_rows(self.cross_q(_normalize(x, self.cross_norm))))
            attended = self._attention(q, *self.memory, causal=False)
            x = ttnn.add(x, self.cross_out(ops.rows(attended, rows)))
        hidden = self.fc1(_normalize(x, self.mlp_norm))
        activated = ttnn.gelu(hidden, variant=ttnn.GeluVariant.Accurate)
        return ttnn.add(x, self.fc2(activated))


def _capacity(export, device, selected, full):
    """Budget resident tiles and caches and size audio chunks from free DRAM and L1."""
    import ttnn

    c = export.speech_config
    chip = info(device)
    memory = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    banks = min(chip.dram_banks, memory.num_banks)
    free = banks * memory.total_bytes_free_per_bank
    contiguous = banks * memory.largest_contiguous_bytes_free_per_bank
    allocations = []
    tile_bytes = {"bfp4": 576, "bfp8": 1088, "bf16": 2048}
    for name, shape, proj in parameters(c):
        if ".layers." in name:
            _, stack, _, index, _ = name.split(".", 4)
            if int(index) not in selected[stack]:
                continue
        elif not full:
            continue
        if proj is not None:
            size = (
                padded(shape[0])
                * padded(shape[1])
                // (TILE * TILE)
                * tile_bytes[export.speech_formats[name]]
            )
        elif name == TOKEN_TABLE:
            size = 2 * c.dim * padded(c.vocab)
            allocations.append(size)
        elif len(shape) == 1 and "norm." not in name:
            size = 2 * TILE * shape[0]
        else:
            size = 2 * math.prod(shape)
        allocations.append(size)
    for _ in selected["decoder"]:
        allocations.extend([2 * c.dim * c.target] * 2 + [2 * c.dim * padded(c.source)] * 2)
    # Include a fused QKV allocation and working space for attention, MLPs and audio features.
    largest = max(max(allocations, default=0), 3 * c.dim * c.dim * 1088 // 1024)
    reserve = (1 << 30) if full else 32 * padded(c.source) * c.dim
    available = free - sum(allocations) - reserve
    bytes_per_row = 4 * (3 * c.dim + 400) * 4
    rows = min(
        32 * math.prod(chip.grid),
        chip.l1_bytes // (400 * 4),
        min(available, contiguous) // bytes_per_row,
    )
    if largest > contiguous or rows < TILE:
        raise MemoryError(f"Whisper weights and workspace exceed free or contiguous DRAM on {chip}")
    return rows // TILE * TILE


class Whisper:
    """One chip, with either both complete towers or the selected blocks used by a layer check."""

    def __init__(self, export, device, *, stack=None, layers=None, trace=False):
        import ttnn

        self.export, self.device, self.cfg = export, device, export.speech_config
        self.trace = bool(trace)
        self._trace = self._trace_in = self._trace_out = None
        c = self.cfg
        selected = {
            s: c.select(s, layers) if stack in (None, s) else () for s in ("encoder", "decoder")
        }
        self.chunk = _capacity(export, device, selected, stack is None)
        self.generation = Generation(settings(export.root, "generation_config.json"), c.vocab)
        self.sdpa = ops.sdpa_config(device)
        self.masks = {}
        self.head_shard = ttnn.create_sharded_memory_config(
            shape=(TILE, c.head_dim),
            core_grid=ops.user_grid(device, 1),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.encoder = {i: Block(self, "encoder", i) for i in selected["encoder"]}
        self.decoder = {i: Block(self, "decoder", i) for i in selected["decoder"]}
        if stack is None:
            from ..whisper_audio import AudioEncoderInput

            self.audio = AudioEncoderInput(export, device, self.chunk)
            self.encoder_norm = _norm(export, device, "model.encoder.layer_norm")
            self.decoder_norm = _norm(export, device, "model.decoder.layer_norm")
            self.positions = _tile(device, export.get("model.encoder.embed_positions.weight"))

            def table(name):
                return ttnn.as_tensor(
                    export.get(name),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )

            self.tokens = table(TOKEN_TABLE)
            self.learned = table("model.decoder.embed_positions.weight")
            use_fast = bool(kernels.enabled() and kernels.fast_linear_mod() is not None)
            self.head = ops.matrix(device, export.get(TOKEN_TABLE), "bf16", kernel=use_fast)
            self.eligible = {
                mode: _tile(
                    device, self.generation.allowed(mode).float().reshape(1, 1, 1, -1), ttnn.float32
                )
                for mode in ("begin", "later", "language")
            }

    def source_mask(self, rows):
        """Mask only the four physical tail keys, for every query including decoder prefixes."""
        if rows not in self.masks:
            mask = torch.zeros(1, 1, rows, padded(self.cfg.source), dtype=torch.bfloat16)
            mask[..., self.cfg.source :] = -torch.inf
            self.masks[rows] = _tile(self.device, mask)
        return self.masks[rows]

    def release_trace(self):
        """Release any captured decoder trace before replacing window cross-KV/page buffers."""
        if getattr(self, "_trace", None) is not None:
            import ttnn

            ttnn.release_trace(self.device, self._trace)
            self._trace = None
        if getattr(self, "_trace_in", None) is not None:
            import ttnn

            for tensor in self._trace_in:
                ttnn.deallocate(tensor)
            self._trace_in = None
        if getattr(self, "_trace_out", None) is not None:
            import ttnn

            ttnn.deallocate(self._trace_out)
            self._trace_out = None

    def start_window(self, waveform):
        """Encode one window and prepare every decoder layer for a fresh prompt."""
        import ttnn

        self.release_trace()
        hidden = ttnn.add(self.audio(waveform), self.positions)
        for layer in self.encoder.values():
            hidden = layer(hidden)
        memory = _normalize(hidden, self.encoder_norm)
        for layer in self.decoder.values():
            layer.set_memory(memory)

    def _id_tensor(self, values, *, device=True):
        import ttnn

        padded_ids = values + [0] * (padded(len(values)) - len(values))
        return ttnn.from_torch(
            torch.tensor([padded_ids], dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device if device else None,
        )

    def hidden(self, ids, start=0):
        """Gather token and position rows, then run causal and cross attention in each block."""
        import ttnn

        def gather(table, values):
            return ttnn.embedding(self._id_tensor(values), table, layout=ttnn.TILE_LAYOUT)

        x = ttnn.add(
            gather(self.tokens, ids), gather(self.learned, list(range(start, start + len(ids))))
        )
        x = ttnn.reshape(x, (1, 1, padded(len(ids)), self.cfg.dim))
        position = None
        if start:
            x = ops.rows(x, 1)
            position = self.position(start)
        for layer in self.decoder.values():
            x = layer(x, position)
        return _normalize(x, self.decoder_norm)

    def position(self, index, *, device=True):
        import ttnn

        return ttnn.from_torch(
            torch.tensor([index], dtype=torch.int32),
            dtype=ttnn.int32,
            device=self.device if device else None,
        )

    def _pick_device(self, hidden, row, mode):
        """Mask float32 vocabulary logits and return the argmax device tensor."""
        import ttnn

        from ..whisper_audio import fp32_product

        x = ttnn.slice(hidden, (0, 0, row, 0), (1, 1, row + 1, self.cfg.dim))
        if isinstance(self.head, kernels.Weight):
            logits = self.head(x, "hifi4", ttnn.DRAM_MEMORY_CONFIG, out32=True)
        else:
            logits = fp32_product(x, self.head, linear=True)
        logits = ttnn.pad(
            logits, [(0, 0)] * 3 + [(0, padded(self.cfg.vocab) - self.cfg.vocab)], 0.0
        )
        allowed = self.eligible[mode]
        masked = ttnn.where(allowed, logits, -math.inf)
        return ttnn.argmax(ttnn.to_layout(masked, ttnn.ROW_MAJOR_LAYOUT), dim=3)

    def pick(self, hidden, row, mode):
        """Mask float32 vocabulary logits before taking the lowest maximal ID on the device."""
        import ttnn

        index = self._pick_device(hidden, row, mode)
        return int(ttnn.to_torch(index).flatten()[0])

    def _decode_pick_step(self, tok_ids, pos_ids, cur_pos):
        """Run one traced-safe single-token decoder step and return the masked argmax device id."""
        import ttnn

        x = ttnn.add(
            ttnn.embedding(tok_ids, self.tokens, layout=ttnn.TILE_LAYOUT),
            ttnn.embedding(pos_ids, self.learned, layout=ttnn.TILE_LAYOUT),
        )
        x = ops.rows(ttnn.reshape(x, (1, 1, TILE, self.cfg.dim)), 1)
        for layer in self.decoder.values():
            x = layer(x, cur_pos)
        h = _normalize(x, self.decoder_norm)
        return self._pick_device(h, 0, "later")

    def _decode_pick_traced(self, token, start):
        """Decode one token after the window prefix using a per-window TT-NN trace."""
        import ttnn

        host = (
            self._id_tensor([token], device=False),
            self._id_tensor([start], device=False),
            self.position(start, device=False),
        )
        if self._trace is None:
            self._trace_in = [ttnn.to_device(h, self.device) for h in host]
            top = self._decode_pick_step(*self._trace_in)
            out = int(ttnn.to_torch(top).flatten()[0])
            ttnn.deallocate(top)
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            self._trace_out = self._decode_pick_step(*self._trace_in)
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            self._trace = tid
            return out
        for h, d in zip(host, self._trace_in, strict=True):
            ttnn.copy_host_to_device_tensor(h, d)
        ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
        return int(ttnn.to_torch(self._trace_out).flatten()[0])

    def free_tokens(self, waveform, language=None, limit=None):
        """Start fresh caches and return greedy free IDs, including EOS, for exactly one window."""
        g = self.generation
        lang = g.language(language) if language is not None else None
        self.start_window(waveform)
        if lang is None:
            lang = self.pick(self.hidden([g.start]), 0, "language")
        prefix = g.prompt(lang)
        x = self.hidden(prefix)
        row, mode, ids = len(prefix) - 1, "begin", []
        count = self.cfg.target - len(prefix)
        steps = count if limit is None else min(limit, count)
        for offset in range(steps):
            if offset == 0:
                token = self.pick(x, row, mode)
            elif getattr(self, "trace", False):
                token = self._decode_pick_traced(ids[-1], len(prefix) + offset - 1)
            else:
                x = self.hidden([ids[-1]], start=len(prefix) + offset - 1)
                token = self.pick(x, 0, "later")
            ids.append(token)
            if token == g.eos or offset + 1 == steps:
                break
        return ids
