# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Validate the sharded Chronos-3 forecast export and its TT-NN weight layout."""

import math
import re
from dataclasses import dataclass

from ..export import ExportError

SIZES = {
    (4, 384, 1536, 8): "tiny",
    (6, 512, 2048, 8): "mini",
    (12, 768, 3072, 12): "small",
    (24, 1024, 4096, 16): "base",
    (36, 1536, 6144, 24): "large",
}
PATCH = 16
CONTEXT = 32768
HORIZON = 1024
HEAD_DIM = 64
MEDIAN = 51
QUANTILES = (0.001, 0.005, *(i / 100 for i in range(1, 100)), 0.995, 0.999)
ATTENTION = tuple(f"layer.{i}.self_attention.{p}" for i in range(2) for p in "qkvo")
MLP = ("layer.2.mlp.wi", "layer.2.mlp.wo")
QUANTILE_HEAD = tuple(
    f"output_patch_embedding.{layer}"
    for layer in ("hidden_layer", "output_layer", "residual_layer")
)
SMALL_BFP4_RECIPE = "bfp4-with-bfp8-final-block-and-quantile-head"
CALIBRATION = {
    "recipe": "chronos3-synthetic-v1",
    "license": "CC0-1.0",
    "series_count": 1024,
    "visible_rows": 69387,
    "sha256": "02fbc68c6c52f8d76cf9a57bd67b2e76f4b919c038c4893aa04e94df2732a444",
}


def tile(width):
    return (width + 31) // 32 * 32


def projection_name(layer, projection):
    return f"encoder.block.{layer}.{projection.removesuffix('.weight')}.weight"


def _required(section, fields):
    if not isinstance(section, dict):
        raise ExportError("Chronos-3 needs complete config sections")
    for name, expected in fields.items():
        if name not in section:
            raise ExportError(f"Chronos-3 config is missing {name}")
        actual = section[name]
        if type(actual) is bool and type(expected) is not bool:
            raise ExportError(f"Chronos-3 config has invalid {name}: {actual!r}")
        if actual != expected or (type(expected) is bool and type(actual) is not bool):
            raise NotImplementedError(f"Chronos-3 config {name}={actual!r}")


@dataclass(frozen=True)
class Config:
    """Dimensions of a public Chronos-3 checkpoint, read from the forecast config."""

    layers: int
    dim: int
    ff: int
    heads: int
    size: str
    eps: float = 1e-6

    @classmethod
    def read(cls, cfg):
        dimensions = tuple(cfg.get(name) for name in ("num_layers", "d_model", "d_ff", "num_heads"))
        if not all(type(value) is int for value in dimensions) or dimensions not in SIZES:
            raise ExportError(f"Chronos-3 invalid model dimensions {dimensions}")
        if cfg.get("dtype") != "bfloat16":
            raise ExportError("Chronos-3 config dtype must be bfloat16")
        _required(
            cfg,
            {
                "model_type": "chronos3",
                "architectures": ["Chronos3Model"],
                "chronos_pipeline_class": "Chronos3Pipeline",
                "d_kv": HEAD_DIM,
                "dropout_rate": 0.0,
                "layer_norm_epsilon": 1e-6,
                "rope_theta": 10000.0,
                "logn_ref_time": 129,
                "logn_ref_group": 16,
                "use_aggregation_head": True,
                "aggregation_head_num_layers": 2,
            },
        )
        _required(
            cfg.get("chronos_config"),
            {
                "context_length": CONTEXT,
                "input_patch_size": PATCH,
                "input_patch_stride": PATCH,
                "output_patch_size": PATCH,
                "max_output_patches": HORIZON // PATCH,
                "time_encoding_scale": 8192,
                "use_arcsinh": True,
                "use_reg_token": True,
                "quantiles": list(QUANTILES),
            },
        )
        text = cfg.get("text_config")
        _required(
            text,
            {
                "embed_dim": 1024,
                "embedding_model_id": "Qwen/Qwen3-Embedding-0.6B",
                "max_position_row_tokens": 7,
                "max_series_tokens": 41,
                "num_row_tags": 11,
                "scale_hint_distance": 10.0,
                "text_version": 1,
            },
        )
        if text.get("anchor_skips_unobserved_rows", True) is not True:
            raise NotImplementedError("Chronos-3 requires anchor_skips_unobserved_rows")
        return cls(*dimensions, SIZES[dimensions])

    @property
    def inner(self):
        return self.heads * HEAD_DIM


def _shapes(cfg):
    """Every published physical key, including the CPU-only text and aggregate branches."""
    d, f, a = cfg.dim, cfg.ff, cfg.inner
    shapes = {}

    def norm(prefix, width):
        shapes[f"{prefix}.weight"] = (width,)

    def attention(prefix, logn):
        name = f"{prefix}.self_attention"
        norm(f"{prefix}.layer_norm", d)
        for p in "qkv":
            shapes[f"{name}.{p}.weight"] = (a, d)
        shapes[f"{name}.o.weight"] = (d, a)
        for p in ("q", "k"):
            norm(f"{name}.{p}_norm", HEAD_DIM)
        if logn:
            shapes[f"{name}.logn_gain"] = (cfg.heads,)

    def mlp(prefix):
        norm(f"{prefix}.layer_norm", d)
        shapes[f"{prefix}.mlp.wi.weight"] = (f, d)
        shapes[f"{prefix}.mlp.wo.weight"] = (d, f)

    def residual(prefix, inputs, outputs):
        for layer, i, o in (
            ("hidden_layer", inputs, f),
            ("output_layer", f, outputs),
            ("residual_layer", inputs, outputs),
        ):
            shapes[f"{prefix}.{layer}.weight"] = (o, i)
            shapes[f"{prefix}.{layer}.bias"] = (o,)

    for i in range(cfg.layers):
        p = f"encoder.block.{i}.layer"
        attention(f"{p}.0", logn=True)
        attention(f"{p}.1", logn=True)
        shapes[f"{p}.1.series_rope.signal"] = (cfg.heads, d)
        mlp(f"{p}.2")
    norm("encoder.final_layer_norm", d)
    shapes["shared.weight"] = (2, d)
    shapes["text.sentinel.weight"] = (1, d)
    shapes["text.tags.weight"] = (11, 1024)
    residual("input_patch_embedding", 3 * PATCH, d)
    residual("frame.mlp", 11, d)
    residual("output_patch_embedding", d, len(QUANTILES) * PATCH)
    residual("text.projector", 1024, d)
    for i in (0, 2):
        attention(f"aggregation_head.layers.{i}", logn=False)
        mlp(f"aggregation_head.layers.{i + 1}")
    for i in range(3):
        shapes[f"aggregation_head.queries.{i}"] = (d,)
    norm("aggregation_head.final_layer_norm", d)
    residual("aggregation_head.token_block", d + PATCH + 1, d)
    residual("aggregation_head.output_block", d, len(QUANTILES))
    return shapes


def _shard(name):
    if name.startswith("encoder.block."):
        return f"layers-{int(name.split('.')[2]):02d}.safetensors"
    if name.startswith(("output_patch_embedding.", "encoder.final_layer_norm.")):
        return "head.safetensors"
    return "rest.safetensors"


def _scales():
    import torch

    gaps = torch.special.ndtri(torch.tensor(QUANTILES, dtype=torch.float64, device="cpu")).diff()
    gaps = gaps / math.log(2)
    return torch.cat((gaps[:MEDIAN], gaps.new_zeros(1), gaps[MEDIAN:])).float().tolist()


def pad_matrix(w):
    """Zero-fill the weight's physical edge tiles in stored [out, in] order."""
    from torch.nn.functional import pad

    out, inputs = w.shape
    return (
        pad(w, (0, tile(inputs) - inputs, 0, tile(out) - out)) if (out % 32 or inputs % 32) else w
    )


class Layout:
    """Chronos-3's manifest, validated shard headers and exact stored matrices."""

    def __init__(self, export, metadata):
        self.export = export
        self.cfg = Config.read(export.config)
        self.shapes = _shapes(self.cfg)
        self.formats, self.scales, head = self._manifest(export.manifest, metadata)
        self.tensor_formats = {projection_name(i, p): fmt for (i, p), fmt in self.formats.items()}
        self.tensor_formats.update(head)
        self._headers()
        self._grid_valid = False

    def _manifest(self, manifest, metadata):
        name = f"chronos-3-{self.cfg.size}"
        variant = manifest.get("variant")
        if (manifest.get("family"), manifest.get("model"), manifest.get("source_model")) != (
            "chronos3",
            name,
            f"amazon/{name}",
        ):
            raise ExportError("Chronos-3 invalid manifest family or source model")
        revision = manifest.get("source_revision")
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ExportError("Chronos-3 invalid source revision")
        if (
            not isinstance(metadata, dict)
            or variant not in ("bfp4", "bfp8")
            or metadata.get("quant4") != variant
        ):
            raise ExportError("Chronos-3 invalid variant or mismatched index metadata")
        if manifest.get("online_signs") or manifest.get("online_block"):
            raise NotImplementedError("Chronos-3 online rotation")
        if manifest.get("qkv_row_order") is not None:
            raise NotImplementedError("Chronos-3 uses the original projection row order")
        mixed = manifest.get("recipe") == SMALL_BFP4_RECIPE
        if "recipe" in manifest and (not mixed or (self.cfg.size, variant) != ("small", "bfp4")):
            raise ExportError("Chronos-3 invalid mixed precision recipe")
        if any(k in manifest for k in ("lm_head", "lm_head_tensor", "extra")) or (
            "global_linears" in manifest and not mixed
        ):
            raise ExportError("Chronos-3 manifest contains tensor declarations outside the encoder")
        head = {}
        if mixed:
            records = manifest.get("global_linears")
            expected_head = {p: {"format": "bfp8", "online": False} for p in QUANTILE_HEAD}
            if isinstance(records, dict) and any(
                isinstance(record, dict) and record.get("online") is True
                for record in records.values()
            ):
                raise NotImplementedError("Chronos-3 quantile head: online rotation")
            if records != expected_head or any(r["online"] is not False for r in records.values()):
                raise ExportError("Chronos-3 invalid mixed quantile head formats")
            head = {p + ".weight": "bfp8" for p in QUANTILE_HEAD}
        gptq = variant == "bfp4"
        rounding = {"method": "exp", "damp": 0.1, "formats": ["bfp4"], "exponent_offsets": [-1, 0]}
        if manifest.get("rounding") != (rounding if gptq else {"method": "rtn"}):
            raise ExportError("Chronos-3 invalid rounding settings")
        calibration = manifest.get("calibration")
        if calibration != {**CALIBRATION, "applied": gptq} or calibration["applied"] is not gptq:
            raise ExportError("Chronos-3 invalid calibration recipe")
        scales = manifest.get("quantile_increment_scale")
        if scales != _scales():
            raise ExportError("Chronos-3 invalid quantile increment scales")
        layers = manifest.get("layers")
        if not isinstance(layers, dict) or layers.keys() != {
            str(i) for i in range(self.cfg.layers)
        }:
            raise ExportError("Chronos-3 invalid encoder layer declarations")
        formats = {}
        for i, layer in enumerate(layers[str(j)] for j in range(self.cfg.layers)):
            layer_variant = "bfp8" if mixed and i == self.cfg.layers - 1 else variant
            expected = dict.fromkeys(ATTENTION, "bfp8") | dict.fromkeys(MLP, layer_variant)
            if not isinstance(layer, dict) or layer.keys() != expected.keys():
                raise ExportError(f"Chronos-3 layer {i}: invalid projection names")
            for p, fmt in expected.items():
                record = layer[p]
                if isinstance(record, dict) and record.get("online") is True:
                    raise NotImplementedError(f"Chronos-3 layer {i} {p}: online rotation")
                if record != {"format": fmt, "online": False} or record["online"] is not False:
                    raise ExportError(f"Chronos-3 layer {i} {p}: invalid format declaration")
                formats[i, p] = fmt
        return formats, scales, head

    def _headers(self):
        """The index lists exactly the tensors the config needs, each shard holds exactly the tensors
        the index puts in it, and each is BF16 of its shape (a packed tensor reports its decoded
        BF16). Shards are the index's, so the release layout and a repacked one both load."""
        weight_map = self.export.weight_map
        missing = sorted(self.shapes.keys() - weight_map.keys())
        extra = sorted(weight_map.keys() - self.shapes.keys())
        if missing or extra:
            raise ExportError(
                f"Chronos-3 invalid weight map (missing {missing[:4]}, extra {extra[:4]})"
            )
        names_by_shard = {}
        for name in self.shapes:
            names_by_shard.setdefault(weight_map[name], []).append(name)
        for shard, names in names_by_shard.items():
            if set(self.export._handle(names[0]).keys()) != set(names):
                raise ExportError(f"Chronos-3 {shard}: physical keys differ from the index")
            for name in names:
                part = self.export.part(name)
                if tuple(part.get_shape()) != self.shapes[name] or part.get_dtype() != "BF16":
                    raise ExportError(f"{name}: expected BF16 {self.shapes[name]}")

    def validate_grid(self):
        """Check finiteness and the BFP grid of every tensor before loading any of them."""
        import torch

        from ..bfp import on_grid

        if self._grid_valid:
            return
        for name in self.shapes:
            fmt = self.tensor_formats.get(name, "bf16")
            w = self.export.get(name)
            if not torch.isfinite(w).all() or (
                fmt != "bf16" and not all(on_grid(part, fmt) for part in w.split(256, dim=1))
            ):
                raise ExportError(f"{name}: values outside the finite {fmt} grid")
        self._grid_valid = True

    def check(self, host, device, layers):
        """Validate the whole export and optionally test the matrix packs through DRAM."""
        from .. import weights

        self.validate_grid()
        count = 0
        for name, shape in self.shapes.items():
            if len(shape) != 2 or (
                layers is not None
                and name.startswith("encoder.block.")
                and int(name.split(".")[2]) not in layers
            ):
                continue
            if not host:
                fmt = self.tensor_formats.get(name, "bf16")
                if not weights.check(pad_matrix(self.export.get(name)), fmt, device):
                    raise ExportError(f"{name}: pack changed a stored {fmt} value")
            count += 1
        return count
