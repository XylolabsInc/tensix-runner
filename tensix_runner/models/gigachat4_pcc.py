# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""CPU-only reference loader for the Transformers code shared by the pinned GigaChat4 releases."""

import hashlib
from contextlib import contextmanager

import torch

from ..export import ExportError

REFERENCE_CODE = {
    "configuration_gigachat4.py": "84b06eca3c86c1baf0fa1118828e98ed1834c18c5c20c18ae83c46e77319a22f",
    "modeling_gigachat4.py": "b3ebfbb2e18cb90f638887699a720a9894c28afa2aea58b9c77fa6249e2d7c46",
}


def reference_classes(root):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    for name, expected in REFERENCE_CODE.items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ExportError(f"GigaChat4 PCC needs the pinned upstream reference file {name}")

    def get(module, name):
        return get_class_from_dynamic_module(f"{module}.{name}", str(root), local_files_only=True)

    cfg = get("configuration_gigachat4", "GigaChat4Config")
    model = get("modeling_gigachat4", "GigaChat4ForCausalLM")
    return cfg, model


def load_reference(export, layers=None):
    cfg_cls, model_cls = reference_classes(export.root.resolve())
    tc = dict(export.text_config)
    if layers:
        last = max(layers)
        tc["num_hidden_layers"] = last + 1
        for key in ("full_attention_layers", "dense_attention_layers"):
            tc[key] = [i for i in tc.get(key, ()) if i <= last]
    tc.update(return_dict=True, use_cache=False, num_nextn_predict_layers=0)
    config = cfg_cls(**tc)
    path = str(export.root)
    options = {}
    if export.records is not None:
        specs = export.gigachat4.selected(range(config.num_hidden_layers), head=True)
        options["state_dict"] = {spec.name: export.get(spec.name) for spec in specs}
        path = None
    return model_cls.from_pretrained(
        path,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=True,
        **options,
    )


class AttentionCheck:
    """Observe the last prefill query and decode queries in the GigaChat4 layer check."""

    def __init__(self, cfg, layers, prefill, length):
        self.layers = cfg.mla.intersection(layers)
        self.topk = cfg.index_topk
        self.positions = range(prefill - 1, length)
        self.outputs, self.scores, self.device = {}, {}, {}

    def attach_reference(self, model):
        for i in self.layers:
            attn = model.model.layers[i].self_attn

            def output(_module, _args, result, i=i):
                self.outputs[i] = result[0][0, self.positions, :].float()

            attn.register_forward_hook(output)
            if getattr(attn, "indexer", None) is not None:
                build = attn.indexer.build_index_mask

                def mask(scores, dtype, *, i=i, build=build):
                    self.scores[i] = scores[0, self.positions, :].clone()
                    return build(scores, dtype)

                attn.indexer.build_index_mask = mask

    @contextmanager
    def observe(self, attn, i, p):
        if i not in self.layers:
            yield
            return
        import ttnn

        select, finish = attn.select, attn.finish
        result = {}

        def keep_ids(q, weights, rows, n):
            ids = select(q, weights, rows, n)
            if n - 1 == p:
                result["ids"] = ttnn.to_torch(ids).reshape(-1).long()
            return ids

        def keep_output(x, a):
            out = finish(x, a)
            row = p if x.shape[-2] > 1 else 0
            from .gigachat4 import row_range

            result["output"] = ttnn.to_torch(row_range(out, row, row + 1)).reshape(-1).float()
            return out

        attn.select, attn.finish = keep_ids, keep_output
        try:
            yield
            self.device[i, p] = result
        finally:
            del attn.select, attn.finish

    def compare(self, i, p, log):
        import math

        from ..pcc import pcc

        data = self.device.pop((i, p))
        offset = p - self.positions.start
        want = self.outputs[i][offset]
        got = data["output"]
        corr = pcc(got, want)
        n = p + 1
        if i in self.scores and n > self.topk:
            scores = self.scores[i][offset, :n]
            top = scores.topk(self.topk)
            ids = data.get("ids", torch.empty(0, dtype=torch.long))
            inside = ids[(ids >= 0) & (ids < n)].unique()
            matches = torch.isin(inside, top.indices)
            exact = int(matches.sum())
            tied = int(((scores[inside] == top.values[-1]) & ~matches).sum())
            misses = self.topk - exact - tied + max(0, len(ids) - self.topk)
            log(
                f"layer {i} {n} eligible keys: {exact}/{self.topk} exact, {tied} cutoff ties, {misses} misses"
            )
        else:
            misses = len(data.get("ids", ()))
            log(f"layer {i} {n} eligible keys: {n} causal keys kept by dense attention")
        log(
            f"layer {i} attention at {p}: pcc {corr:.6f}, max diff {float((got - want).abs().max()):.4g}"
        )
        return corr if math.isfinite(corr) and not misses else float("nan")
