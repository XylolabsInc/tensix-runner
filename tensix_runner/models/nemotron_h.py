# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Nemotron-H Nano and Lightning on one chip, and the dense Nemotron-3-Nano-4B.

The 30B-A3B exports order 23 Mamba-2 and 23 MoE blocks around six causal attention blocks; the 4B
export orders 21 Mamba-2 and 17 dense ReLU-squared MLP blocks around four. Each block
normalizes once and adds one mixer output to its bf16 residual. A Mamba mixer carries three raw
convolution rows and fp32 [batch, head, state coordinate, channel] history. Attention has its own
paged KV pair and uses the projected heads directly. Six sigmoid-selected ReLU-squared experts
and one always-on shared expert contribute to each MoE row.

Select layers with head=False for layer comparisons. Full weights take 17.681 GiB (Nano) or
18.192 GiB (Lightning), before caches and workspaces. The loader checks the selected allocations
against free and contiguous DRAM per bank. A 12 GiB chip can load a subset of either export.
"""

import torch

from .. import kernels, ops, weights
from ..device import info
from ..kv import PagedKV
from .nemotron_h_export import ATTENTION, MAMBA, MLP, MOE, TILE, expert_proj
from .qwen3 import Qwen3


def _tile(device, data, dtype):
    import ttnn

    return ttnn.as_tensor(
        data.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _rows(x, start, count):
    """Slice real token rows from a single-sequence tensor of any rank."""
    return x[..., start : start + count, :]


def _join(rows):
    import ttnn

    return rows[0] if len(rows) == 1 else ttnn.concat(rows, dim=-2)


def _linear(x, matrix, *, router=False):
    """Run an interleaved packed weight with the selected dense backend, retaining logical rows."""
    import ttnn

    if kernels.enabled():
        from dense_reader import linear

        y = linear.matmul(ttnn.unsqueeze_to_4D(x), matrix, None, fidelity="hifi4", out32=router)
    elif router:
        y = ttnn.linear(x, matrix, dtype=ttnn.float32, compute_kernel_config=ops.compute_config())
    else:
        y = ops.linear(x, matrix)
    if y.shape[-2] != x.shape[-2]:
        y = ops.rows(y, x.shape[-2])
    if len(y.shape) == len(x.shape):
        return y
    return ttnn.reshape(y, (*tuple(x.shape)[:-1], matrix.shape[-1]))


class LayerWeights:
    """Read and pack each layer's matrices at its declared format, preserving output tiles."""

    def __init__(self, model, i):
        self.ex, self.device, self.i = model.export, model.device, i
        self.prefix = f"{self.ex.prefix}layers.{i}.mixer."

    def get(self, suffix):
        return self.ex.get(self.prefix + suffix)

    def matrix(self, proj, data=None, fmt=None):
        import ttnn

        w = self.get(proj + ".weight") if data is None else data
        fmt = fmt or self.ex.formats[self.i, "mixer." + proj]
        mat = ops.matrix(self.device, w, fmt, kernel=False)
        return ttnn.reshape(mat, (1, 1, *mat.shape)) if kernels.enabled() else mat

    def experts(self, direction, experts):
        """Transpose experts in numeric order into a single [1,E,in,out] staging tensor."""
        proj = "experts." + direction
        out, inp = self.ex.part(self.prefix + expert_proj(proj, 0) + ".weight").get_shape()
        stack = torch.empty((1, experts, inp, out), dtype=torch.bfloat16)
        for i in range(experts):
            stack[0, i].copy_(self.get(expert_proj(proj, i) + ".weight").T)
        return _tile(self.device, stack, weights.dtype(self.ex.formats[self.i, "mixer." + proj]))


class Mamba:
    """Biased causal convolution and grouped Mamba-2 recurrence with fp32 state."""

    kernel_scan = False
    wide_taps = False

    def __init__(self, model, w):
        import ttnn

        self.cfg, self.device = c, dev = model.cfg, model.device
        win = w.get("in_proj.weight")
        self.z = w.matrix("in_proj", win[: c.inner])
        self.xd = w.matrix("in_proj", win[c.inner :])
        self.out = w.matrix("out_proj")
        self.kernel_scan = c.kernel_scan(kernels.enabled())
        # ttsim's Wormhole refuses a bf16 row broadcast into an fp32 product (tensix_movb2d).
        # There the stock convolution multiplies fp32 rows by fp32 taps: the same products.
        self.wide_taps = not self.kernel_scan and dev.arch() == ttnn.device.Arch.WORMHOLE_B0
        tap_dtype = ttnn.float32 if self.wide_taps else ttnn.bfloat16
        conv = w.get("conv1d.weight")[:, 0]
        self.taps = [_tile(dev, tap.reshape(1, 1, -1), tap_dtype) for tap in conv.unbind(1)]
        self.bias = _tile(dev, w.get("conv1d.bias").reshape(1, 1, -1), ttnn.bfloat16)
        self.norm = _tile(dev, w.get("norm.weight").reshape(1, 1, -1), ttnn.bfloat16)
        dt, d = (w.get(k).float() for k in ("dt_bias", "D"))
        a = ttnn.neg(ttnn.exp(_tile(dev, w.get("A_log").float().reshape(1, 1, -1), ttnn.float32)))
        # tensix-kernels' scan takes tile-wide heads; other head widths use the stock recurrence.
        if self.kernel_scan:
            self.gates = (ttnn.to_torch(a).flatten().tolist(), dt.tolist())
            self.d = d.tolist()
        else:
            self.a = a
            self.dt_bias = _tile(dev, dt.reshape(1, 1, -1), ttnn.float32)
            self.d = _tile(dev, d.reshape(1, -1, 1, 1), ttnn.float32)
        self.reset()

    def reset(self):
        """Start a fresh prompt with zero raw convolution rows and zero SSM history."""
        import ttnn

        c = self.cfg
        kw = {
            "device": self.device,
            "layout": ttnn.TILE_LAYOUT,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        }
        self.history = ttnn.zeros((1, c.taps - 1, c.conv), dtype=ttnn.bfloat16, **kw)
        self.state = ttnn.zeros((1, c.ssm_heads, c.state, c.channels), dtype=ttnn.float32, **kw)

    def _conv(self, xd):
        """Convolve a chunk against the last three raw rows, oldest tap first."""
        import ttnn

        c = self.cfg
        n = xd.shape[-2]
        window = ttnn.concat([self.history, xd[..., : c.conv]], dim=-2)
        self.history = _rows(window, n, c.taps - 1)
        if self.wide_taps:
            window = ttnn.typecast(window, ttnn.float32)
        acc = ttnn.typecast(self.bias, ttnn.float32)
        for j, tap in enumerate(self.taps):
            acc = ttnn.add(ttnn.multiply(_rows(window, j, n), tap, dtype=ttnn.float32), acc)
        return ttnn.typecast(ttnn.silu(acc), ttnn.bfloat16)

    def _step(self, conv, raw):
        """Advance one fp32 state per head and contract the updated state with its group's C."""
        import ttnn

        c = self.cfg
        conv = ttnn.typecast(conv, ttnn.float32)
        x = ttnn.reshape(conv[..., : c.inner], (1, c.ssm_heads, 1, c.channels))

        def group(start):
            vec = ttnn.reshape(conv[..., start : start + c.group_state], (1, c.groups, 1, c.state))
            vec = ttnn.repeat_interleave(vec, c.ssm_heads // c.groups, dim=1)
            return ttnn.transpose(vec, -1, -2)

        b, readout = group(c.inner), group(c.inner + c.group_state)
        dt = ttnn.softplus(ttnn.add(ttnn.typecast(raw, ttnn.float32), self.dt_bias))
        per_head = (1, c.ssm_heads, 1, 1)
        decay = ttnn.reshape(ttnn.exp(ttnn.multiply(dt, self.a)), per_head)
        update = ttnn.multiply(b, ttnn.multiply(x, ttnn.reshape(dt, per_head)))
        self.state = ttnn.add(ttnn.multiply(self.state, decay), update)
        y = ttnn.sum(ttnn.multiply(self.state, readout), dim=-2, keepdim=True)
        return ttnn.reshape(ttnn.add(y, ttnn.multiply(x, self.d)), (1, 1, c.inner))

    def _scan(self, xd):
        """Use the package's conv and SSM components, or the stock on-device recurrence."""
        if self.kernel_scan:
            from gdn_conv import gated_conv_step
            from gdn_verify import gated_delta_verify

            c = self.cfg
            conv = gated_conv_step(xd, self.history, self.taps, self.bias, channels=c.conv, x_col=0)
            return gated_delta_verify(
                conv,
                xd,
                xd,
                self.state,
                None,
                num_heads=c.groups,
                num_v_heads=c.ssm_heads,
                head_k_dim=c.state,
                head_v_dim=c.channels,
                cols=((c.inner + c.group_state) // TILE, c.inner // TILE, 0),
                a_col=c.conv,
                b_col=c.conv,
                raw_gates=self.gates,
                ssm_d=self.d,
                ssm_floor=None,
            )
        conv = self._conv(xd)
        dt = xd[..., self.cfg.conv :]
        return _join([self._step(_rows(conv, i, 1), _rows(dt, i, 1)) for i in range(xd.shape[-2])])

    def _output(self, y, z):
        """Gate before RMS-normalizing each contiguous group, then project a bf16 row."""
        import ttnn

        c = self.cfg
        gated = ttnn.multiply(y, ttnn.silu(z), dtype=ttnn.float32)
        groups = ttnn.reshape(gated, (1, z.shape[-2], c.groups, c.inner // c.groups))
        ms = ttnn.mean(ttnn.square(groups), dim=-1, keepdim=True)
        unit = ttnn.multiply(groups, ttnn.rsqrt(ttnn.add(ms, c.eps)))
        normed = ttnn.multiply(ttnn.reshape(unit, z.shape), self.norm, dtype=ttnn.bfloat16)
        return _linear(normed, self.out)

    def __call__(self, h, pos=None):
        import ttnn

        c = self.cfg
        h = ttnn.reshape(h, (1, h.shape[-2], c.dim))
        result = []
        limit = TILE - c.taps + 1
        for start in range(0, h.shape[-2], limit):
            x = _rows(h, start, min(limit, h.shape[-2] - start))
            y = self._scan(_linear(x, self.xd))
            result.append(self._output(y, _linear(x, self.z)))
        return ttnn.unsqueeze_to_4D(_join(result))


class Attention:
    """Causal GQA with direct q, k and v projections and a private paged cache."""

    def __init__(self, model, w):
        c = model.cfg
        self.model = model
        self.qkv = w.matrix("q_proj", torch.cat([w.get(f"{p}_proj.weight") for p in "qkv"]))
        self.out = w.matrix("o_proj")
        self.kv = PagedKV(model.device, c.kv_heads, c.head_dim, model.max_seq)
        self.scale = c.head_dim**-0.5

    def prefill(self, x, start):
        """Install the chunk in its pages. Every query sees its prefix and earlier prompt chunks."""
        import ttnn

        c = self.model.cfg
        real = x.shape[-2]
        rows = (real + TILE - 1) // TILE * TILE
        # SDPA takes whole tiles. Causality isolates the padding to the right of the final token.
        qkv = _linear(ops.rows(x, rows), self.qkv)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=c.heads,
            num_kv_heads=c.kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        kw = {
            "scale": self.scale,
            "compute_kernel_config": ops.compute_config(),
            "program_config": ops.sdpa_config(self.model.device),
        }
        if start == 0:
            self.kv.fill(k, v)
            a = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=True, **kw)
        else:
            table = self.kv.table()
            tail = table[:, start // TILE :]
            for cache, new in ((self.kv.k, k), (self.kv.v, v)):
                ttnn.experimental.paged_fill_cache(cache, new, tail, batch_idx=0)
            a = ttnn.transformer.chunked_scaled_dot_product_attention(
                q, self.kv.k, self.kv.v, table, chunk_start_idx=start, **kw
            )
        joined = ttnn.experimental.nlp_concat_heads(a, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ops.rows(_linear(joined, self.out), real)

    def __call__(self, x, pos):
        """Write the current position, attend through it and reassemble the query heads."""
        import ttnn

        c, mcs = self.model.cfg, self.model.mcs
        qkv = _linear(x, self.qkv)
        cfg = ops.compute_config()
        if kernels.enabled():
            from attention.prep import attention_prep, gated_join

            q, _, _, _ = attention_prep(
                qkv,
                heads=c.heads,
                kv_heads=c.kv_heads,
                head_dim=c.head_dim,
                rotary_dim=0,
                gate="none",
                q_norm=False,
                k_norm=False,
                cache={"k": self.kv.k, "v": self.kv.v, "pos": pos, "page_table": self.kv.table()},
            )
            a = self.kv.attend(q, pos, self.scale, cfg)
            joined = gated_join(a, heads=c.heads, head_dim=c.head_dim, gate_mode="none")
        else:
            qkv = ttnn.to_memory_config(qkv, ttnn.L1_MEMORY_CONFIG)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
                qkv, num_heads=c.heads, num_kv_heads=c.kv_heads, memory_config=mcs["heads"]
            )
            self.kv.update(k, v, pos)
            a = self.kv.attend(q, pos, self.scale, cfg)
            joined = ttnn.experimental.nlp_concat_heads_decode(
                ttnn.to_memory_config(a, mcs["sdpa_out"]), num_heads=c.heads
            )
        joined = ops.rows(ttnn.to_memory_config(joined, ttnn.DRAM_MEMORY_CONFIG), 1)
        return _linear(joined, self.out)


def _sparse_grid(tiles, grid):
    """Fit one output block per core in a full rectangle for sparse input multicast."""
    for per_core in range(1, tiles + 1):
        blocks = (tiles + per_core - 1) // per_core
        for x in range(min(grid[0], blocks), 0, -1):
            y, remainder = divmod(blocks, x)
            if remainder == 0 and y <= grid[1]:
                return (x, y), per_core
    raise ValueError(f"cannot place {tiles} output tiles on grid {grid}")


class MoE:
    """Six routed squared-ReLU experts per row and a unit-weight shared expert."""

    def __init__(self, model, w):
        import ttnn

        c = self.cfg = model.cfg
        self.gate = w.matrix("gate", fmt="bf16")
        self.bias = _tile(
            model.device, w.get("gate.e_score_correction_bias").view(1, 1, 1, -1), ttnn.float32
        )
        self.numbers = _tile(
            model.device, torch.arange(c.experts).float().view(1, 1, 1, -1), ttnn.float32
        )
        self.up, self.down = (w.experts(d + "_proj", c.experts) for d in ("up", "down"))
        self.shared_up, self.shared_down = (
            w.matrix("shared_experts." + d + "_proj") for d in ("up", "down")
        )

        def plan(width):
            grid, per_core = _sparse_grid(width // TILE, model.info.grid)
            return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(*grid),
                in0_block_w=1,
                per_core_M=1,
                per_core_N=per_core,
                out_subblock_h=1,
                out_subblock_w=1,
                fuse_batch=False,
                fused_activation=None,
                mcast_in0=True,
            )

        self.up_plan, self.down_plan = plan(c.routed), plan(c.dim)
        self.compute = ops.compute_config(matmul=True, device=model.device)

    def _ids(self, logits, scores):
        """Choose distinct experts by corrected score, preferring the lowest ID on a tie."""
        import ttnn

        c = self.cfg
        if kernels.enabled():
            from moe.moe8 import route

            shape = ttnn.Shape([1, 1, logits.shape[-2], c.picks])

            def buffer(dtype):
                return ttnn.allocate_tensor_on_device(
                    shape, dtype, ttnn.TILE_LAYOUT, logits.device(), ttnn.DRAM_MEMORY_CONFIG
                )

            ids = buffer(ttnn.uint16)
            route(
                logits,
                ids,
                buffer(ttnn.bfloat16),
                c.picks,
                kind="sigmoid",
                bias=self.bias,
                groups=(1, 1),
                norm=True,
                scale=c.scale,
            )
            return ids
        keys = ttnn.add(scores, self.bias)
        picks = []
        for _ in range(c.picks):
            best = ttnn.max(keys, dim=-1, keepdim=True)
            tied = ttnn.eq(keys, best)
            index = ttnn.min(ttnn.where(tied, self.numbers, float(c.experts)), dim=-1, keepdim=True)
            picks.append(index)
            keys = ttnn.where(ttnn.eq(self.numbers, index), float("-inf"), keys)
        return ttnn.typecast(ttnn.concat(picks, dim=-1), ttnn.uint16)

    def _route(self, h):
        """Return per-row fp32 coefficients and the union of selected experts across real rows."""
        import ttnn

        c = self.cfg
        logits = _linear(h, self.gate, router=True)
        scores = ttnn.sigmoid(logits)
        ids = self._ids(logits, scores)
        selected = ttnn.gather(scores, -1, ids)
        denom = ttnn.add(ttnn.sum(selected, dim=-1, keepdim=True), 1e-20)
        weights = ttnn.multiply(ttnn.div(selected, denom), c.scale)
        ids = ttnn.typecast(ids, ttnn.float32)
        membership = ttnn.eq(self.numbers, ids[..., :1])
        coefficients = ttnn.multiply(membership, weights[..., :1])
        for j in range(1, c.picks):
            match = ttnn.eq(self.numbers, ids[..., j : j + 1])
            membership = ttnn.add(membership, match)
            coefficients = ttnn.add(coefficients, ttnn.multiply(match, weights[..., j : j + 1]))
        active = ttnn.max(membership, dim=-2, keepdim=True)
        mask = ttnn.to_layout(ttnn.typecast(active, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
        return coefficients, mask

    @staticmethod
    def _activate(x):
        import ttnn

        return ttnn.square(ttnn.relu(x))

    def _chunk(self, h):
        import ttnn

        c, rows = self.cfg, h.shape[-2]
        coefficients, mask = self._route(h)
        kw = {
            "sparsity": mask,
            "is_input_b_sparse": True,
            "dtype": ttnn.bfloat16,
            "compute_kernel_config": self.compute,
        }
        up = ttnn.sparse_matmul(ops.rows(h, TILE), self.up, program_config=self.up_plan, **kw)
        activated = self._activate(ttnn.reshape(up, (1, c.experts, TILE, c.routed)))
        down = ttnn.sparse_matmul(
            activated, self.down, program_config=self.down_plan, is_input_a_sparse=True, **kw
        )
        scale = ttnn.reshape(ttnn.transpose(coefficients, -2, -1), (1, c.experts, rows, 1))
        weighted = ttnn.multiply(_rows(down, 0, rows), scale, dtype=ttnn.float32)
        routed = ttnn.sum(weighted, dim=1, keepdim=True)
        shared = _linear(self._activate(_linear(h, self.shared_up)), self.shared_down)
        return ttnn.add(routed, shared, dtype=ttnn.bfloat16)

    def __call__(self, h, pos=None):
        return _join(
            [
                self._chunk(_rows(h, i, min(TILE, h.shape[-2] - i)))
                for i in range(0, h.shape[-2], TILE)
            ]
        )


class DenseMLP:
    """The dense block: down(relu(up(x))^2), with no gate projection."""

    def __init__(self, model, w):
        self.up, self.down = (w.matrix(d + "_proj") for d in ("up", "down"))

    def __call__(self, h, pos=None):
        import ttnn

        return _linear(ttnn.square(ttnn.relu(_linear(h, self.up))), self.down)


MIXERS = {MAMBA: Mamba, ATTENTION: Attention, MOE: MoE, MLP: DenseMLP}


class Layer:
    """A pre-normalized block with one mixer and one bf16 residual add."""

    def __init__(self, model, i):
        c, ex = model.cfg, model.export
        self.kind, self.eps = c.types[i], c.eps
        self.norm = ops.norm_weight(model.device, ex.get(f"{ex.prefix}layers.{i}.norm.weight"))
        self.mixer = MIXERS[self.kind](model, LayerWeights(model, i))

    def prefill(self, x, start=0):
        import ttnn

        h = ops.rows(ops.rms_norm(x, self.norm, self.eps), x.shape[-2])
        y = self.mixer.prefill(h, start) if self.kind == ATTENTION else self.mixer(h)
        return ttnn.add(x, y, dtype=ttnn.bfloat16)

    def decode(self, x, pos):
        import ttnn

        h = ops.rows(ops.rms_norm(x, self.norm, self.eps), 1)
        y = self.mixer(h, pos)
        return ttnn.add(x, y, dtype=ttnn.bfloat16)


class NemotronH(Qwen3):
    """Eager single-sequence runner sharing the embedding, head and decode layouts with Qwen3."""

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        if trace:
            raise NotImplementedError("Nemotron-H traced decode")
        import ttnn

        self.trace, self._trace = False, None
        self.export, self.device, self.cfg = export, device, export.layout.cfg
        self.max_seq, self.length = max_seq, 0
        if max_seq <= 0 or max_seq % TILE or max_seq > self.cfg.max_seq:
            raise ValueError(f"max_seq={max_seq}: expected whole tiles up to {self.cfg.max_seq}")
        ids = sorted(set(range(self.cfg.layers) if layers is None else layers))
        if any(i < 0 or i >= self.cfg.layers for i in ids):
            raise ValueError(f"layers {ids} outside the configured schedule")
        self.info = info(device)
        plan = export.layout.plan(
            ids,
            head,
            max_seq,
            self.info.dram_banks,
            kernels.enabled(),
            wide_taps=self.info.arch == "wormhole_b0",
        )
        plan.admit(ttnn.get_memory_view(device, ttnn.BufferType.DRAM))
        self._mcs = {}
        self.mcs = self.decode_configs(1)
        self.layers = {i: Layer(self, i) for i in ids}
        self.head = self.khead = None
        if head:
            self.embedding = ttnn.as_tensor(
                export.get(export.embed_name),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.final_norm = ops.norm_weight(device, export.get(export.prefix + "norm_f.weight"))
            w = export.get(export.head_name)
            if kernels.enabled():
                self.khead = kernels.Head(device, w, pack_blocks=True)
            else:
                self.head = ops.matrix(device, w, export.head_format, kernel=False)

    def packed_equal(self, i, proj, name):
        """Compare one indexed matrix against its real resident layout, including fused columns,
        both halves of the Mamba input, individual expert batches and the head's rescore rows.
        """
        import ttnn

        part = self.export.part(name)

        def equal(matrix, start=0):
            values = weights.unpack(matrix).reshape(-1, matrix.shape[-1]).T
            return torch.equal(values, part[start : start + len(values)].float())

        if i is None:
            if self.khead is None:
                return all(
                    equal(self.head[:, j : j + 4096], j) for j in range(0, self.cfg.vocab, 4096)
                )
            head = self.khead.head
            for j, (block, _) in enumerate(head.blocks):
                start = j * head.step
                count = min(head.step, self.cfg.vocab - start)
                if count <= 0:
                    break
                block = ttnn.to_memory_config(block, ttnn.DRAM_MEMORY_CONFIG)
                if not equal(block[..., :count], start):
                    return False
                if not torch.equal(
                    ttnn.to_torch(head.rows_t[start : start + count]), part[start : start + count]
                ):
                    return False
            return True
        layer = self.layers[i]
        mix, c = layer.mixer, self.cfg
        if layer.kind == MAMBA:
            return (
                (equal(mix.z) and equal(mix.xd, c.inner))
                if proj == "mixer.in_proj"
                else equal(mix.out)
            )
        if layer.kind == ATTENTION:
            if proj == "mixer.o_proj":
                return equal(mix.out)
            q, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
            lo, hi = {
                "mixer.q_proj": (0, q),
                "mixer.k_proj": (q, q + kv),
                "mixer.v_proj": (q + kv, q + 2 * kv),
            }[proj]
            return equal(mix.qkv[..., lo:hi])
        if layer.kind == MLP:
            return equal(getattr(mix, proj.removeprefix("mixer.").removesuffix("_proj")))
        _, group, *suffix = proj.split(".")
        direction = suffix[-1].removesuffix("_proj")
        if group == "experts":
            e = int(suffix[0])
            return equal(getattr(mix, direction)[:, e : e + 1, :, :])
        return equal(getattr(mix, "shared_" + direction))

    def _reset(self):
        self.length = 0
        for layer in self.layers.values():
            if layer.kind == MAMBA:
                layer.mixer.reset()

    def prefill_layers(self, x, start=0):
        """Pass one prompt chunk through the loaded blocks at its absolute starting position."""
        for layer in self.layers.values():
            x = layer.prefill(x, start)
        return x

    def prefill(self, tokens):
        """Start a new prompt. Only real rows advance history, including in the final chunk."""
        self._reset()
        if not 0 < len(tokens) <= self.max_seq:
            raise ValueError(f"prompt length {len(tokens)} outside 1..{self.max_seq}")
        for start in range(0, len(tokens), self.cfg.chunk):
            chunk = tokens[start : start + self.cfg.chunk]
            x = self.prefill_layers(self.embed(self.ids(chunk), rows=len(chunk)), start)
        token = self.greedy(_rows(x, len(chunk) - 1, 1), 1)[0]
        self.length = len(tokens)
        return token

    def _position(self, pos):
        import ttnn

        return ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), device=self.device)

    def decode_layers(self, x, pos):
        """Advance each loaded mixer by one real token at pos."""
        cur = self._position(pos)
        for layer in self.layers.values():
            x = layer.decode(x, cur)
        return x

    def decode(self, token, pos):
        """Extend the current sequence by one token and read the device's greedy choice."""
        if pos != self.length or not 0 < pos < self.max_seq:
            raise ValueError(f"decode position {pos}, length {self.length}, max_seq {self.max_seq}")
        self.length = 0  # an interrupted step needs a new prefill
        x = self.decode_layers(self.embed(self.ids([token]), rows=1), pos)
        result = self.greedy(x, 1)[0]
        self.length = pos + 1
        return result

    def check_prefill(self, i, x, tokens):
        layer = self.layers[i]
        if layer.kind == MAMBA:
            layer.mixer.reset()
        return _join(
            [
                layer.prefill(_rows(x, start, min(self.cfg.chunk, len(tokens) - start)), start)
                for start in range(0, len(tokens), self.cfg.chunk)
            ]
        )

    def check_decode(self, i, x, token, p):
        return self.layers[i].decode(x, self._position(p))

    def verify(self, tokens, pos):
        raise NotImplementedError("Nemotron-H verify")

    def prefill_hidden(self, tokens):
        raise NotImplementedError("Nemotron-H MTP drafting")

    def commit(self, a):
        raise NotImplementedError("Nemotron-H rollback")

    def decode_traced(self, token, pos):
        raise NotImplementedError("Nemotron-H traced decode")
