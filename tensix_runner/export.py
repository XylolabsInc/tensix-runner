# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""A Xylolabs Tensix export on disk: a Hugging Face checkpoint whose linear layers already sit on
TT-NN's BFP4 or BFP8 grid, with `quant4.json` naming each projection's format.

The checkpoint's files are bf16 safetensors (sharded, with `model.safetensors.index.json`, or one
`model.safetensors`). Tensors are read one at a time and never held whole: `Export.get(name)`
opens each shard once and reads the tensor it is asked for."""

import hashlib
import json
from pathlib import Path

FORMATS = ("bf16", "bfp8", "bfp4")
EXPERT_GU = "mlp.experts.gate_up_proj"
EXPERT_DOWN = "mlp.experts.down_proj"


class ExportError(ValueError):
    """The directory is not an export this runner can load."""


def _unique_records(pairs):
    """Keep duplicate JSON keys visible while reading the GLM manifest and physical index."""
    records = {}
    for name, value in pairs:
        if name in records:
            raise ExportError(f"{name}: duplicate record")
        records[name] = value
    return records


class Export:
    def __init__(self, root):
        self.root = Path(root).expanduser()
        cfg, man = self.root / "config.json", self.root / "quant4.json"
        for f in (cfg, man):
            if not f.exists():
                raise ExportError(f"{self.root}: no {f.name} (not a Xylolabs Tensix export)")
        self.config = json.loads(cfg.read_text())
        raw = man.read_bytes()
        glm = self.model_type == "glm4_moe_lite"
        read_options = {"object_pairs_hook": _unique_records} if glm else {}
        if self.model_type == "gpt_oss":
            from .models.gpt_oss import read_manifest

            self.manifest = read_manifest(raw, man, self.text_config)
        else:
            self.manifest = json.loads(raw, **read_options)
        self.sha1 = hashlib.sha1(raw).hexdigest()  # names the weight cache
        index = self.root / "model.safetensors.index.json"
        if index.exists():
            self.weight_map = json.loads(index.read_text(), **read_options)["weight_map"]
        elif (self.root / "model.safetensors").exists():
            from safetensors import safe_open

            with safe_open(self.root / "model.safetensors", "pt") as f:
                self.weight_map = dict.fromkeys(f.keys(), "model.safetensors")
        else:
            raise ExportError(f"{self.root}: no model.safetensors.index.json or model.safetensors")
        self._handles = {}
        self.formats = self._formats()
        if glm:
            from .models.glm47_export import Layout

            self.prefix = "model."
            self.glm47 = Layout(self)
        else:
            self.prefix = self._prefix()

    @property
    def text_config(self):
        """The language model's config (multimodal checkpoints nest it as text_config)."""
        return self.config.get("text_config", self.config)

    @property
    def model_type(self):
        return self.text_config.get("model_type") or self.config.get("model_type")

    def _formats(self):
        """{(layer, projection): format} from quant4.json, e.g. (0, "self_attn.q_proj"): "bfp4"."""
        out = {}
        for layer, projs in self.manifest.get("layers", {}).items():
            for proj, info in projs.items():
                if proj == "mlp.experts.routed_tokens":
                    continue  # calibration counts, not a matrix
                info = info if isinstance(info, dict) else {"format": info}
                fmt = info.get("format")
                if fmt not in FORMATS:
                    raise ExportError(
                        f"layer {layer} {proj}: format {fmt!r} is not one of {FORMATS}"
                    )
                if info.get("online"):
                    if self.model_type == "glm4_moe_lite":
                        raise NotImplementedError(f"layer {layer} {proj}: online rotation")
                    raise ExportError(
                        f"layer {layer} {proj}: an online rotation, which this runner does not apply"
                    )
                out[(int(layer), proj)] = fmt
        if not out:
            raise ExportError(f"{self.root}: quant4.json lists no layers")
        return out

    @property
    def head_format(self):
        """The LM head's format ("bf16" unless quant4.json says otherwise)."""
        fmt = self.manifest.get("lm_head", "bf16")
        if fmt not in FORMATS:
            raise ExportError(f"lm_head: format {fmt!r} is not one of {FORMATS}")
        return fmt

    def _prefix(self):
        """The text model's tensor prefix: "model." (Qwen3) or "model.language_model." (the
        multimodal checkpoints of Qwen3.5 and Gemma 4)."""
        layer, proj = min(self.formats)
        if proj in (EXPERT_GU, EXPERT_DOWN):
            proj = "self_attn.q_proj"
        tail = f"layers.{layer}.{proj}.weight"
        hits = [k[: -len(tail)] for k in self.weight_map if k.endswith(tail) and "mtp." not in k]
        if len(hits) != 1:
            raise ExportError(f"{self.root}: {len(hits)} tensors end in {tail}")
        return hits[0]

    def name(self, layer, proj):
        """The tensor name of layer's projection weight."""
        base = f"{self.prefix}layers.{layer}.{proj}"
        if proj in (EXPERT_GU, EXPERT_DOWN):
            return base
        return base + ".weight"

    @property
    def embed_name(self):
        return f"{self.prefix}embed_tokens.weight"

    @property
    def tied(self):
        """tie_word_embeddings from config.json's top level, else from its text_config; false
        where neither sets it (the field has no default of "tied")."""
        value = self.config.get("tie_word_embeddings")
        if value is None:
            nested = self.config.get("text_config")
            value = nested.get("tie_word_embeddings") if isinstance(nested, dict) else None
        return value is True

    @property
    def head_name(self):
        """The LM head's tensor name: quant4.json's `lm_head_tensor` where the checkpoint holds it,
        else `lm_head.weight`, else the embedding where `tie_word_embeddings` is true."""
        declared = self.manifest.get("lm_head_tensor")
        if declared is not None and not isinstance(declared, str):  # null counts as absent
            raise ExportError(f"{self.root}: lm_head_tensor {declared!r} is not a tensor name")
        if declared in self.weight_map:
            return declared
        if declared is not None and declared.split(".")[-2:] == ["lm_head", "weight"]:
            raise ExportError(
                f"{self.root}: quant4.json's lm_head_tensor names {declared}, which the "
                "checkpoint does not hold"
            )
        if "lm_head.weight" in self.weight_map:
            return "lm_head.weight"
        if self.tied:
            return self.embed_name
        raise ExportError(
            f"{self.root}: no LM head tensor (lm_head.weight is missing) and tie_word_embeddings "
            "is not true; set lm_head_tensor in quant4.json to the head's tensor name"
        )

    def matrices(self, layers=None):
        """(layer, projection, format, tensor name) of every projection quant4.json lists, in order."""
        if self.model_type == "glm4_moe_lite":
            ids = range(self.glm47.cfg.layers) if layers is None else sorted(layers)
            for layer in ids:
                for key, spec in self.glm47.layer(layer).items():
                    if spec.fmt == "bfp4":
                        yield layer, key.removesuffix(".weight"), spec.fmt, spec.name
            return
        for (layer, proj), fmt in sorted(self.formats.items()):
            if layers is None or layer in layers:
                yield layer, proj, fmt, self.name(layer, proj)

    def _handle(self, name):
        from safetensors import safe_open

        shard = self.weight_map.get(name)
        if shard is None:
            raise KeyError(f"{self.root}: no tensor {name}")
        if shard not in self._handles:
            self._handles[shard] = safe_open(self.root / shard, "pt")
        return self._handles[shard]

    def get(self, name):
        """One tensor, as stored."""
        return self._handle(name).get_tensor(name)

    def part(self, name):
        """A tensor to read in parts: indexing it (part(name)[:, a:b]) reads only those values."""
        return self._handle(name).get_slice(name)

    def close(self):
        self._handles.clear()
