# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check the actual Qwen3-VL weight layouts one matrix or decoder block at a time."""

from types import SimpleNamespace

import torch

from . import kernels, ops, weights
from .bfp import on_grid
from .models.qwen3 import Qwen3Layer, head_for
from .models.qwen3_vl import TextConfig, text_storage
from .models.qwen3_vl_vision import (
    VisionConfig,
    checked_value,
    pack_parameter,
    parameter_layout,
    parameters,
    unpack_matrix,
)


class ValueCheck:
    """Compare packed values exactly and count zero signs changed by the round trip."""

    def __init__(self):
        self.normalized_zeros = 0

    def equal(self, got, want):
        """Compare at readback precision, so even a sub-bf16 change to a value fails."""
        if got.shape != want.shape:
            return False
        exact = torch.equal(got, want)
        if exact:
            # Numerically equal bf16 values can have different words only at zero.
            actual = got.to(torch.bfloat16).view(torch.int16)
            stored = want.view(torch.int16)
            if not torch.equal(actual, stored):
                self.normalized_zeros += int((actual != stored).count_nonzero())
        else:
            zeros = (got == 0) & (want == 0)
            different_sign = got.signbit() != want.signbit()
            self.normalized_zeros += int((zeros & different_sign).count_nonzero())
        return exact

    def padding(self, values):
        """Check physical padding against an implicit positive-zero row or column."""
        if not values.numel():
            return True
        self.normalized_zeros += int(((values == 0) & values.signbit()).count_nonzero())
        return not values.count_nonzero()

    def vision(self, got, value, kind):
        """Check logical visual weights and each physical padding element once."""
        if kind == "matrix":
            flat = value.flatten(1)
            rows, cols = flat.shape
            return all(
                (
                    self.equal(got[:rows, :cols], flat),
                    self.padding(got[rows:]),
                    self.padding(got[:rows, cols:]),
                )
            )
        flat = got.flatten()
        return all(
            (
                self.equal(flat[: value.numel()], value.flatten()),
                self.padding(flat[value.numel() :]),
            )
        )

    def matrix(self, label, w, fmt, device, host, packed=None):
        """Check a text matrix on its declared grid or through the stock or dense-reader packer."""
        if host:
            if fmt != "bf16":
                # TT-NN packs either sign of zero as +0 in a BFP byte or nibble.
                self.normalized_zeros += int((w.view(torch.int16) == -32768).count_nonzero())
            return label, on_grid(w, fmt)
        if packed is None:
            packed = weights.pack(w, fmt) if device is None else ops.matrix(device, w, fmt)
        got = unpack_matrix(packed)
        exact = self.equal(got[: w.shape[0]], w)
        if not self.padding(got[w.shape[0] :]):
            return f"{label} (nonzero padding)", False
        return label, exact


def layout_checks(export, layers, device=None, host=False, *, comparison=None):
    """Yield (tensor or fusion, exact) for both towers, the text embedding and the resolved head."""
    if not host:
        import ttnn

    if comparison is None:
        comparison = ValueCheck()
    c = TextConfig(export.text_config)
    vc = VisionConfig(export.config["vision_config"], c.dim)
    selected = range(c.layers) if layers is None else sorted(layers)
    text_storage(export, c, selected, 32, True, 1)
    for name, shape, kind in parameters(vc):
        full = "model.visual." + name
        value = checked_value(export, full, shape)
        if host:
            got = parameter_layout(value, shape, kind)
        else:
            packed = pack_parameter(device, value, shape, kind)
            if kind == "tiled_vector":
                # Expose the full tile to check its 31 unused rows as well as any width padding.
                packed = ttnn.reshape(packed, packed.padded_shape, packed.padded_shape)
            got = unpack_matrix(packed) if kind == "matrix" else ttnn.to_torch(packed)
        yield full, comparison.vision(got, value, kind)

    model = SimpleNamespace(export=export, device=device, cfg=c, max_seq=32)
    for i in selected:
        layer = Qwen3Layer(model, i) if device is not None else None
        qkv = [export.get(export.name(i, f"self_attn.{key}_proj")) for key in "qkv"]
        fmt = export.formats[i, "self_attn.q_proj"]
        yield comparison.matrix(
            f"layer {i} Q/K/V", torch.cat(qkv), fmt, device, host, layer.wqkv if layer else None
        )
        norm_attrs = {
            "input_layernorm": "attn_norm",
            "post_attention_layernorm": "mlp_norm",
            "self_attn.q_norm": "q_norm",
            "self_attn.k_norm": "k_norm",
        }
        for name, attr in norm_attrs.items():
            value = export.get(export.name(i, name))
            got = (
                value
                if host
                else ttnn.to_torch(
                    getattr(layer, attr) if layer else ops.norm_weight(device, value)
                ).flatten()
            )
            yield f"layer {i} {name}", comparison.equal(got, value)
        for name in ("self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            packed = None
            if layer:
                packed = layer.wo if name == "self_attn.o_proj" else getattr(layer.mlp, name[4:-5])
            value = export.get(export.name(i, name))
            yield comparison.matrix(
                f"layer {i} {name}", value, export.formats[i, name], device, host, packed
            )
        del layer
    norm = export.get(export.prefix + "norm.weight")
    yield (
        "final norm",
        host or comparison.equal(ttnn.to_torch(ops.norm_weight(device, norm)).flatten(), norm),
    )
    table = export.get(export.embed_name)
    if not host:
        model.embedding = ttnn.as_tensor(
            table,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG if device is not None else None,
        )
    yield "embedding", host or comparison.equal(ttnn.to_torch(model.embedding), table)
    w = export.get(export.head_name)
    if device is None or not kernels.enabled():
        yield comparison.matrix("head", w, export.head_format, device, host)
    else:
        _, packed = head_for(model, export, device)
        head = packed.head
        for j, (block, scale) in enumerate(head.blocks):
            raw = ttnn.to_memory_config(block, ttnn.DRAM_MEMORY_CONFIG)
            got = unpack_matrix(raw)
            valid = min(head.step, max(0, len(w) - j * head.step))
            exact = comparison.equal(got[:valid], w[j * head.step : j * head.step + valid])
            padding_ok = comparison.padding(got[valid:])
            yield f"head block {j}", scale is None and exact and padding_ok
        rows = ttnn.to_torch(head.rows_t).reshape(-1, head.rows_t.shape[-1])
        exact = comparison.equal(rows[: len(w)], w)
        padding_ok = comparison.padding(rows[len(w) :])
        yield "head rescore rows", exact and padding_ok
