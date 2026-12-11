# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Run full-checkpoint validation when all GigaChat4 weights cannot fit in DRAM."""

from .gigachat4 import GigaChat4, Layer
from .gigachat4_export import dram_budget


def resident_layers(layout, max_seq, banks, free, contiguous):
    """Keep a prefix resident and leave room for one transient layer and its workspace."""
    ids = tuple(sorted(layout.layers))

    def fits(layers, available):
        _, peak, largest = dram_budget(layout, layers, True, max_seq, banks)
        return peak <= available and largest <= contiguous

    if fits(ids, free):
        return ids

    # Reserve space for the streamed layers' live caches and allocator fragmentation.
    available = free - 64 * 1024**2
    mla = layout.cfg.mla.intersection(ids)
    rotary_anchor = {min(mla)} if mla else set()
    for count in range(len(ids) - 1, -1, -1):
        resident = rotary_anchor.union(ids[:count])
        streamed = [i for i in ids if i not in resident]
        if streamed and all(fits((*resident, i), available) for i in streamed):
            return tuple(sorted(resident))
    raise ValueError("GigaChat4 streaming needs DRAM for the head, rotary tables and a layer")


class StreamedGigaChat4(GigaChat4):
    """Replay the ordinary layer ops with device-resident cache tensors and transient weights."""

    def __init__(self, export, device, max_seq, resident):
        layout = export.gigachat4
        self.layer_ids = tuple(sorted(layout.layers))
        self.state_by_layer = {}
        for spec in layout.selected(set(self.layer_ids).difference(resident), head=False):
            spec.validate(export)
        super().__init__(export, device, max_seq=max_seq, layers=resident)

    def _run_layers(self, operation, x, *args):
        for i in self.layer_ids:
            if i in self.layers:
                x = getattr(self.layers[i], operation)(x, *args)
                continue
            layer = Layer(self, i)
            fields = ("cache",) if i in self.cfg.mla else ("conv_state", "state")
            if i in self.state_by_layer:
                for field, value in zip(fields, self.state_by_layer[i], strict=True):
                    setattr(layer.attn, field, value)
            x = getattr(layer, operation)(x, *args)
            self.state_by_layer[i] = tuple(getattr(layer.attn, field) for field in fields)
            del layer
        return x

    def prefill_layers(self, x, valid=None):
        rows = x.shape[-2]
        self.state_by_layer.clear()
        return self._run_layers(
            "prefill", x, *self._prompt_rope(rows), rows if valid is None else valid
        )

    def decode_layers(self, x, pos):
        cur, cos, sin = self._position_rope(pos)
        return self._run_layers("decode", x, cos, sin, cur, pos)
