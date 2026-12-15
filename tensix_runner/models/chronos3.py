# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Chronos-3 singleton forecasts through stock TT-NN on one device."""

import math
import os
from collections import defaultdict
from collections.abc import Sequence

from .. import kernels, ops
from ..device import info
from .chronos3_export import CONTEXT, HEAD_DIM, HORIZON, MEDIAN, PATCH, QUANTILES, pad_matrix, tile
from .chronos3_inputs import encode_inputs, full, row_major, section, tiled
from .gemma4_memory import Budget

PATCH_BLOCKS = ("input_patch_embedding", "frame.mlp", "output_patch_embedding")


def check_horizon(horizon):
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Chronos-3 horizon must be a positive integer")
    if horizon > HORIZON:
        raise NotImplementedError(f"Chronos-3 horizons over {HORIZON}")


def _used(name, ids):
    if name.startswith(("aggregation_head.", "text.projector.", "text.tags.")):
        return False
    if not name.startswith("encoder.block."):
        return True
    _, _, index, _, layer, field = name.split(".", 5)
    return int(index) in ids and (
        layer != "1"
        or field in ("layer_norm.weight", "self_attention.v.weight", "self_attention.o.weight")
    )


def _resident(layout, ids, banks, alignment):
    budget = Budget(banks, alignment)
    for name, shape in layout.shapes.items():
        if not _used(name, ids):
            continue
        if len(shape) == 2:
            budget.matrix(*shape, layout.tensor_formats.get(name, "bf16"))
        elif name.endswith("norm.weight"):
            budget.pages(shape[0] // 32, 64)
        elif name.endswith("logn_gain"):
            budget.pages(shape[0], 4096)
        else:
            budget.pages(tile(shape[0]) // 32, 2048)
    budget.pages(len(QUANTILES), 4096)
    return budget


def _workspace(cfg, length, horizon, batch, budget, grid):
    """The largest of preprocessing, attention, MLP and quantile workspace phases."""
    n, m = math.ceil(length / PATCH), math.ceil(horizon / PATCH)
    tokens = tile(n + m + 4)

    def pages(rows, cols, size=2048, groups=1):
        return budget.striped(batch * groups * (tile(rows) // 32) * (tile(cols) // 32), size)

    # The FP32 sort pads its width to a power of two and temporarily keeps values and indices.
    # Its cross-core merge uses external scratch when the row exceeds one worker's sort span.
    span = n * PATCH
    sort_width = max(64, 1 << (span - 1).bit_length())
    series = pages(1, span, 4096)
    sort = pages(1, sort_width, 4096)
    stats = pages(1, 1, 4096)
    patch = pages(n + m, 64, 4096)
    d, f, a = (pages(tokens, width) for width in (cfg.dim, cfg.ff, cfg.inner))
    mask = pages(tokens, tokens)
    rope = pages(tokens, 32, 4096)
    common = [mask, rope, rope, stats, stats, stats, pages(1, tokens, 4096)]
    head = pages(m, len(QUANTILES) * PATCH)
    table = pages(1, m * PATCH, 4096, len(QUANTILES))
    phases = [
        [series] * 10 + [sort] * (8 if math.prod(grid) > 1 else 4) + [stats] * 24,
        [*common, patch, patch, d, d, d, f, f, pages(1, 11, 4096)],
        [*common, *([d] * 5), *([a] * 8), *([pages(tokens, cfg.inner, 4096)] * 6)],
        [*common, d, d, d, d, f, f, f],
        [*common, d, f, head, head, *([table] * 8)],
    ]
    return max(map(sum, phases)), max(max(phase) for phase in phases) // budget.banks


def plan_batches(lengths, fits):
    """Find the largest fitting batch per history length, preserving the row indices."""
    groups = defaultdict(list)
    for i, length in enumerate(lengths):
        length = min(length, CONTEXT)
        if length < 1:
            raise ValueError("Chronos-3 histories must be nonempty")
        groups[length].append(i)
    if not groups:
        raise ValueError("Chronos-3 needs at least one series")
    batches = []
    for length, ids in groups.items():
        if not fits(length, 1):
            raise ValueError(f"Chronos-3 history length {length} does not fit in DRAM at batch one")
        lo, hi = 1, len(ids)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits(length, mid):
                lo = mid
            else:
                hi = mid - 1
        batches.extend(ids[start : start + lo] for start in range(0, len(ids), lo))
    return batches


def _plan(device, layout, layers, lengths, horizon):
    import ttnn

    chip = info(device)
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    resident = _resident(layout, layers, chip.dram_banks, ttnn.get_dram_alignment())

    def fits(length, batch):
        scratch, largest = _workspace(layout.cfg, length, horizon, batch, resident, chip.grid)
        return (
            resident.resident + scratch <= view.total_bytes_free_per_bank * chip.dram_banks
            and max(resident.largest, largest) <= view.largest_contiguous_bytes_free_per_bank
        )

    return plan_batches(lengths, fits)


def _tensor(device, tensor, dtype):
    import ttnn

    return ttnn.as_tensor(
        tensor.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _pad(x, axis, end):
    import ttnn

    padding = [(0, 0)] * len(x.shape)
    padding[axis] = (0, end - x.shape[axis])
    return ttnn.pad(x, padding, 0.0) if end != x.shape[axis] else x


def _prefix(x, combine, identity, *, reverse=False):
    """Inclusive scan along the quantile axis, with one doubling pass per stride."""
    import ttnn

    b, count, _, width = x.shape
    for i in range((count - 1).bit_length()):
        stride = 1 << i
        fill = full(x.device(), (b, stride, 1, width), identity)
        parts = (
            (section(x, 1, stride, count), fill)
            if reverse
            else (fill, section(x, 1, 0, count - stride))
        )
        previous = ttnn.concat(parts, dim=1)
        x = combine(x, previous)
    return x


class Chronos3:
    """A request's resident encoder and quantile head, with no persistent KV cache."""

    def __init__(self, export, device, *, lengths=None, horizon=None, layers=None, **modes):
        if modes or kernels.enabled() or lengths is None or horizon is None:
            raise NotImplementedError("Chronos-3 supports raw singleton forecasting")
        check_horizon(horizon)
        import torch
        import ttnn
        from torch.nn.functional import pad

        layout = export.chronos3
        self.cfg, self.device, self.horizon = layout.cfg, device, horizon
        self.ids = tuple(range(self.cfg.layers) if layers is None else sorted(set(layers)))
        if not self.ids or self.ids[0] < 0 or self.ids[-1] >= self.cfg.layers:
            raise ValueError("Chronos-3 encoder layer selection is out of range")
        self.lengths = tuple(min(n, CONTEXT) for n in lengths)
        self.batches = _plan(device, layout, self.ids, self.lengths, horizon)
        layout.validate_grid()
        self.weights = {}
        self._qkv_fused = {}
        fused_skip = set()
        for idx in self.ids:
            pref = f"encoder.block.{idx}.layer.0.self_attention"
            qkv_names = tuple(f"{pref}.{p}.weight" for p in ("q", "k", "v"))
            qkv_biases = tuple(f"{pref}.{p}.bias" for p in ("q", "k", "v"))
            if (
                all(n in layout.shapes for n in qkv_names)
                and not any(b in layout.shapes for b in qkv_biases)
                and len({layout.tensor_formats.get(n, "bf16") for n in qkv_names}) == 1
            ):
                fmt_qkv = layout.tensor_formats.get(qkv_names[0], "bf16")
                ws = [pad_matrix(export.get(n)) for n in qkv_names]
                self._qkv_fused[pref] = ops.matrix(
                    device, torch.cat(ws, dim=0), fmt_qkv, kernel=False
                )
                fused_skip.update(qkv_names)
        for name, shape in layout.shapes.items():
            if not _used(name, self.ids) or name in fused_skip:
                continue
            w = export.get(name)
            if len(shape) == 2:
                packed = ops.matrix(
                    device, pad_matrix(w), layout.tensor_formats.get(name, "bf16"), kernel=False
                )
            elif name.endswith("norm.weight"):
                packed = ops.norm_weight(device, w)
            elif name.endswith("logn_gain"):
                packed = _tensor(device, w.float().reshape(1, -1, 1, 1), ttnn.float32)
            else:
                packed = _tensor(
                    device,
                    pad(w, (0, tile(w.numel()) - w.numel())).reshape(1, 1, 1, -1),
                    ttnn.bfloat16,
                )
            self.weights[name] = packed
        scales = torch.tensor(layout.scales, dtype=torch.float32).reshape(1, -1, 1, 1)
        self.scales = _tensor(device, scales, ttnn.float32)
        self.compute = ops.compute_config(matmul=True, device=device)
        self.sdpa = ops.sdpa_config(device)

    def project(self, x, name, *, activation=None):
        import ttnn

        w = self.weights[f"{name}.weight"]
        bias = self.weights.get(f"{name}.bias")
        if bias is None and activation is None:
            return ops.linear(x, w)
        kw = {
            "compute_kernel_config": self.compute,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        }
        if bias is not None:
            kw["bias"] = bias
        if activation is not None:
            kw["activation"] = activation
        return ttnn.linear(x, w, **kw)

    def residual(self, x, name):
        import ttnn

        fuse_env = os.environ.get("TENSIX_CHRONOS3_FUSE_SILU")
        fuse_silu = (fuse_env == "1") if fuse_env is not None else (int(x.shape[0]) > 1)
        if fuse_silu:
            hidden = self.project(x, f"{name}.hidden_layer", activation="silu")
        else:
            pre = self.project(x, f"{name}.hidden_layer")
            hidden = ttnn.silu(pre)
            ttnn.deallocate(pre)
        out_p = self.project(hidden, f"{name}.output_layer")
        ttnn.deallocate(hidden)
        res_p = self.project(x, f"{name}.residual_layer")
        y = ttnn.add(out_p, res_p)
        ttnn.deallocate(out_p)
        ttnn.deallocate(res_p)
        return y

    def _embedding(self, name, batch, position):
        import ttnn

        column = section(self.weights[name], -1, position, position + 1)
        row = row_major(ttnn.transpose(column, -1, -2))
        return ttnn.repeat(ttnn.reshape(row, (1, 1, 1, self.cfg.dim)), (batch, 1, 1, 1))

    def embed(self, data):
        """Merge projected patches and the three prefix rows into the padded encoder shape."""
        import ttnn

        b = data.patches.shape[0]
        patch = row_major(
            self.residual(
                tiled(ttnn.typecast(_pad(data.patches, -1, 64), ttnn.bfloat16)), PATCH_BLOCKS[0]
            )
        )
        frame = row_major(
            self.residual(
                tiled(ttnn.typecast(_pad(data.frame, -1, 32), ttnn.bfloat16)), PATCH_BLOCKS[1]
            )
        )
        sentinel = self._embedding("text.sentinel.weight", b, 0)
        reg = self._embedding("shared.weight", b, 1)
        x = ttnn.concat(
            (
                sentinel,
                sentinel,
                frame,
                section(patch, 2, 0, data.context),
                reg,
                section(patch, 2, data.context, data.context + data.future),
            ),
            dim=2,
        )
        return tiled(_pad(x, 2, tile(data.rows)))

    def norm(self, x, name):
        return ops.rms_norm(x, self.weights[f"{name}.weight"], self.cfg.eps)

    def _time_attention(self, x, layer, data):
        import ttnn

        b, _, t, _ = x.shape
        prefix = f"{layer}.self_attention"
        normed = self.norm(x, f"{layer}.layer_norm")

        qkv_w = getattr(self, "_qkv_fused", {}).get(prefix)
        if qkv_w is not None:
            qkv = ops.linear(normed, qkv_w)
            ttnn.deallocate(normed)
            inner = self.cfg.inner
            projs = {
                "q": section(qkv, -1, 0, inner),
                "k": section(qkv, -1, inner, 2 * inner),
                "v": section(qkv, -1, 2 * inner, 3 * inner),
            }
            ttnn.deallocate(qkv)
        else:
            projs = {p: self.project(normed, f"{prefix}.{p}") for p in ("q", "k", "v")}
            ttnn.deallocate(normed)

        def project_heads(p):
            projected = projs[p]
            rs = ttnn.reshape(projected, (b, t, self.cfg.heads, HEAD_DIM))
            out_h = ttnn.permute(rs, (0, 2, 1, 3))
            ttnn.deallocate(projected)
            return out_h

        def rotate(p):
            ph = project_heads(p)
            nh = self.norm(ph, f"{prefix}.{p}_norm")
            ttnn.deallocate(ph)
            h = ttnn.typecast(nh, ttnn.float32)
            ttnn.deallocate(nh)
            if p == "q":
                gain = ttnn.multiply(data.length_factor, self.weights[f"{prefix}.logn_gain"])
                h2 = ttnn.multiply(h, gain)
                ttnn.deallocate(h)
                ttnn.deallocate(gain)
                h = h2
            low, high = section(h, -1, 0, 32), section(h, -1, 32, 64)
            ttnn.deallocate(h)
            low_cos, high_cos = ttnn.multiply(low, data.cos), ttnn.multiply(high, data.cos)
            low_sin, high_sin = ttnn.multiply(low, data.sin), ttnn.multiply(high, data.sin)
            ttnn.deallocate(low)
            ttnn.deallocate(high)
            s0 = ttnn.subtract(low_cos, high_sin)
            s1 = ttnn.add(high_cos, low_sin)
            ttnn.deallocate(low_cos)
            ttnn.deallocate(high_cos)
            ttnn.deallocate(low_sin)
            ttnn.deallocate(high_sin)
            turned = ttnn.concat((s0, s1), dim=-1)
            ttnn.deallocate(s0)
            ttnn.deallocate(s1)
            out_r = ttnn.typecast(turned, ttnn.bfloat16)
            ttnn.deallocate(turned)
            return out_r

        q_h, k_h, v_h = rotate("q"), rotate("k"), project_heads("v")
        attended = ttnn.transformer.scaled_dot_product_attention(
            q_h,
            k_h,
            v_h,
            attn_mask=data.mask,
            is_causal=False,
            scale=1.0,
            program_config=self.sdpa,
            compute_kernel_config=ops.compute_config(),
        )
        ttnn.deallocate(q_h)
        ttnn.deallocate(k_h)
        ttnn.deallocate(v_h)
        perm_a = ttnn.permute(attended, (0, 2, 1, 3))
        ttnn.deallocate(attended)
        merged = ttnn.reshape(perm_a, (b, 1, t, self.cfg.inner))
        o_proj = self.project(merged, f"{prefix}.o")
        ttnn.deallocate(merged)
        out = ttnn.add(x, o_proj)
        ttnn.deallocate(o_proj)
        return out

    def block(self, x, index, data, record=None):
        """One pre-norm encoder block, optionally returning the three residual checkpoints."""
        import ttnn

        p = f"encoder.block.{index}.layer"
        x = self._time_attention(x, f"{p}.0", data)
        if record is not None:
            record("time", x)
        normed = self.norm(x, f"{p}.1.layer_norm")
        value = self.project(normed, f"{p}.1.self_attention.v")
        ttnn.deallocate(normed)
        grp = self.project(value, f"{p}.1.self_attention.o")
        ttnn.deallocate(value)
        x_next = ttnn.add(x, grp)
        ttnn.deallocate(grp)
        ttnn.deallocate(x)
        x = x_next
        if record is not None:
            record("group", x)
        normed = self.norm(x, f"{p}.2.layer_norm")
        fuse_env = os.environ.get("TENSIX_CHRONOS3_FUSE_SILU")
        fuse_silu = (fuse_env == "1") if fuse_env is not None else (int(normed.shape[0]) > 1)
        if fuse_silu:
            hidden = self.project(normed, f"{p}.2.mlp.wi", activation="silu")
        else:
            pre = self.project(normed, f"{p}.2.mlp.wi")
            hidden = ttnn.silu(pre)
            ttnn.deallocate(pre)
        ttnn.deallocate(normed)
        mlp_out = self.project(hidden, f"{p}.2.mlp.wo")
        ttnn.deallocate(hidden)
        x_next = ttnn.add(x, mlp_out)
        ttnn.deallocate(mlp_out)
        ttnn.deallocate(x)
        x = x_next
        if record is not None:
            record("mlp", x)
        return x

    def raw_head(self, encoded, data):
        future = section(encoded, 2, data.rows - data.future, data.rows)
        raw = self.residual(future, PATCH_BLOCKS[2])
        return section(raw, -1, 0, len(QUANTILES) * PATCH)

    def quantiles(self, raw, data):
        """Unpack the raw patch head and produce cropped monotone quantiles and the median."""
        import ttnn

        b, _, m, _ = raw.shape
        q = len(QUANTILES)
        width = m * PATCH
        raw = ttnn.reshape(row_major(ttnn.typecast(raw, ttnn.float32)), (b, m, q, PATCH))
        raw = ttnn.reshape(row_major(ttnn.permute(raw, (0, 2, 1, 3))), (b, q, 1, width))
        raw = tiled(_pad(raw, -1, tile(width)))
        middle = section(raw, 1, MEDIAN, MEDIAN + 1)
        increments = ttnn.multiply(ttnn.softplus(raw), self.scales)
        lo = section(increments, 1, 0, MEDIAN)
        hi = section(increments, 1, MEDIAN + 1, q)
        lo = ttnn.subtract(middle, _prefix(lo, ttnn.add, 0.0, reverse=True))
        hi = ttnn.add(middle, _prefix(hi, ttnn.add, 0.0))
        fitted = ttnn.concat((lo, middle, hi), dim=1)
        quantiles = ttnn.add(data.loc, ttnn.multiply(data.scale, ttnn.sinh(fitted)))
        quantiles = _prefix(quantiles, ttnn.maximum, -math.inf)
        quantiles = section(quantiles, -1, 0, self.horizon)
        mean = section(quantiles, 1, MEDIAN, MEDIAN + 1)
        return quantiles, mean

    def forecast(self, histories: Sequence[Sequence[float]], **modes):
        """Run each admitted batch and return its rows in the caller's original series order."""
        if modes or len(self.ids) != self.cfg.layers:
            raise NotImplementedError("Chronos-3 forecasts require the full singleton encoder")
        if tuple(min(len(row), CONTEXT) for row in histories) != self.lengths:
            raise ValueError("Chronos-3 history lengths changed after DRAM admission")
        import ttnn

        results = [None] * len(histories)
        for batch in self.batches:
            data = encode_inputs(self.device, [histories[i] for i in batch], self.horizon)
            x = self.embed(data)
            for i in self.ids:
                x = self.block(x, i, data)
            x = self.norm(x, "encoder.final_layer_norm")
            quantiles, mean = self.quantiles(self.raw_head(x, data), data)
            q, m = ttnn.to_torch(quantiles), ttnn.to_torch(mean)
            for row, index in enumerate(batch):
                results[index] = q[row, :, 0, :], m[row, 0, 0, :]
        return results
