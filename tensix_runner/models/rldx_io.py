# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GR-1 checkpoint layouts, stored observations and integer token positions for one camera."""

import json
import math
import re
from pathlib import Path

import torch
from ..host_memory import safe_open

from ..export import Export, ExportError

VISION = "backbone.qwen_model.model.visual."
TEXT = "backbone.qwen_model.model.language_model."
ACTION = "action_model."
JOINTS = ("left_arm", "left_hand", "right_arm", "right_hand", "waist")
TABLES = {
    VISION + "pos_embed.weight",
    TEXT + "embed_tokens.weight",
    "backbone.cog_emb",
    ACTION + "mask_token",
    ACTION + "position_embedding.weight",
}


def logical_weight(name, matrix, shape):
    """Crop tile padding and restore a convolution or embodiment weight to its source layout."""
    if name.endswith(".W"):
        return matrix[:, : shape[2], : shape[1]].transpose(1, 2).contiguous()
    return matrix[: shape[0], : math.prod(shape[1:])].reshape(shape)


class PolicyExport(Export):
    """Read the public packed format and recover the checkpoint's logical, unpadded weights."""

    decode_packed = False  # its records carry tile padding that `get` crops itself

    def __init__(self, root):
        try:
            from tensix_bfp import packed
        except ModuleNotFoundError as exc:
            if exc.name != "tensix_bfp":
                raise
            raise ExportError("GR-1 requires the packed reader from tensix-bfp-gptq") from exc

        super().__init__(root)
        try:
            if self.model_type != "RLDX-1" or self.manifest.get("model") != "RLDX-1.1-FT-GR1":
                raise ExportError(f"{root}: expected an RLDX-1.1-FT-GR1 export")
            try:
                self.weight_map = packed.shards(self.root)
                self.policy_records = packed.read_manifest(self.root)["tensors"]
            except (OSError, TypeError, ValueError) as exc:
                raise ExportError(f"{self.root}: {exc}") from exc
            self.shapes = self.manifest.get("source_shapes")
            if not isinstance(self.shapes, dict):
                raise ExportError(f"{self.root}: quant4.json is missing source_shapes")
            global_linears = self.manifest.get("global_linears")
            if not isinstance(global_linears, dict):
                raise ExportError(f"{self.root}: quant4.json is missing global_linears")
            variant = self.manifest.get("variant")
            if variant not in ("bfp8", "bfp4"):
                raise ExportError(f"unknown GR-1 variant {variant!r}")
            try:
                tiled = dict(packed.declared_tensors(self.manifest, self.weight_map))
            except ValueError as exc:
                raise ExportError(str(exc)) from exc
            if (
                tiled != {k: v.get("format") for k, v in self.policy_records.items()}
                or tiled.keys() != self.shapes.keys()
            ):
                raise ExportError("GR-1 format declarations disagree with the packed tensor list")
            for name, rec in self.policy_records.items():
                if rec.get("orientation") != "transposed":
                    raise ExportError(
                        f"{name}: expected transposed GR-1 tiles, got {rec.get('orientation')!r}"
                    )
            self.matrix_formats = {name: fmt for _, _, fmt, name in self.matrices()}
            for name, rec in global_linears.items():
                fmt = rec.get("format") if isinstance(rec, dict) else None
                if name not in self.weight_map or name in self.matrix_formats or fmt is None:
                    raise ExportError(f"{name}: unexpected or duplicate GR-1 matrix declaration")
                self.matrix_formats[name] = fmt
            if (
                not TABLES <= self.weight_map.keys()
                or "backbone.qwen_model.lm_head.weight" in self.weight_map
            ):
                raise ExportError("GR-1 requires the embedding tables and a policy-only checkpoint")
            for name in self.weight_map:
                part = self.part(name)
                shape = self.shapes[name] if name in tiled else part.get_shape()
                matrix = (
                    name not in TABLES and not name.endswith((".bias", ".b")) and len(shape) > 1
                )
                fmt = self.matrix_formats.get(name)
                if matrix != (fmt is not None):
                    raise ExportError(
                        f"{name}: GR-1 matrix declaration disagrees with its parameter"
                    )
                if fmt == "bfp4" and not (variant == "bfp4" and name.startswith(TEXT + "layers.")):
                    raise ExportError(f"{name}: the {variant} policy requires bfp8 or bf16")
                if name not in tiled and part.get_dtype() != "BF16":
                    raise ExportError(f"{name}: expected a bf16 parameter")
        except BaseException:
            self.close()
            raise

    def get(self, name):
        """One tensor in the source policy's shape, cropped after decoding the tile padding."""
        from tensix_bfp import packed

        value = super().get(name)
        if name not in self.policy_records:
            return value
        return logical_weight(
            name, packed.unpack_tensor(value, self.policy_records[name]), self.shapes[name]
        )


def observation(path):
    """Read four uint8 RGB frames, raw GR-1 joints, the instruction and optional replay noise."""
    with safe_open(path, framework="pt") as f:
        rgb, state = f.get_tensor("rgb"), f.get_tensor("state")
        noise = f.get_tensor("noise") if "noise" in f.keys() else None  # noqa: SIM118 (safe_open)
        instruction = (f.metadata() or {}).get("instruction", "")
    if rgb.shape != (4, 256, 256, 3) or rgb.dtype != torch.uint8:
        raise ValueError(f"{path}: expected four 256x256 RGB frames")
    if (
        state.shape != (29,)
        or state.dtype != torch.float32
        or not state.isfinite().all()
        or not instruction.strip()
    ):
        raise ValueError(f"{path}: expected 29 finite float32 joint values and an instruction")
    if noise is not None and (
        noise.shape != (1, 40, 64) or noise.dtype != torch.float32 or not noise.isfinite().all()
    ):
        raise ValueError(f"{path}: replay noise must be finite float32 [1, 40, 64]")
    return rgb, state, instruction, noise


def check_policy(root, layers, host, on_device, device_id):
    """Check the exact tile encoding, and optionally compare each packing through ttnn."""
    from tensix_bfp import packed

    from .. import weights

    ex = PolicyExport(root)
    device = None
    try:
        if layers is not None and (not layers or layers - {i for i, _ in ex.formats}):
            raise ValueError("invalid GR-1 decoder layer selection")
        selected = None if layers is None else {str(i) for i in layers}
        matrices = packed.declared_tensors(ex.manifest, ex.weight_map, selected)
        if on_device:
            from ..device import open_device

            device = open_device(device_id)
        bad = 0
        for name, fmt in matrices:
            raw = ex._handle(name).get_tensor(name)
            rec = ex.policy_records[name]
            issues = packed.check_tensor(raw, rec)
            if not host and not issues:
                decoded = packed.unpack_tensor(raw, rec)
                items = decoded.unsqueeze(0) if decoded.ndim == 2 else decoded
                if not all(weights.check(m, fmt, device) for m in items):
                    issues.append("ttnn packed values differ")
            if issues:
                print(f"{name}: {', '.join(issues)}")
                bad += 1
        print(f"{len(matrices)} matrices checked, {bad} off the grid")
        return int(bad != 0)
    finally:
        if device is not None:
            import ttnn

            ttnn.close_device(device)
        ex.close()


def patches(rgb):
    """Lay out four images in merge-block order, duplicating each frame in its temporal patch."""
    frame = rgb.reshape(4, 8, 2, 16, 8, 2, 16, 3).permute(0, 1, 4, 2, 5, 7, 3, 6)
    return frame.unsqueeze(-3).expand(4, 8, 8, 2, 2, 3, 2, 16, 16).reshape(4, 256, 1536)


def patch_coordinates():
    """Raster coordinates for the 256 patches in one frame, in the tower's merge order."""
    order = torch.arange(256).reshape(8, 2, 8, 2).permute(0, 2, 1, 3).reshape(-1)
    return order // 16, order % 16


def prompt_ids(root, instruction):
    """Render the backbone's own chat template with four separate 8x8 image-token grids."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    root = Path(root)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    if (root / "chat_template.jinja").is_file():
        template = (root / "chat_template.jinja").read_text()
    elif (root / "chat_template.json").is_file():
        template = json.loads((root / "chat_template.json").read_text())["chat_template"]
    else:
        template = json.loads((root / "tokenizer_config.json").read_text())["chat_template"]
    words = re.sub(r"[^\w\s]", "", instruction.lower())
    content = [{"type": "text", "text": words}, *[{"type": "image"} for _ in range(4)]]
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    rendered = env.from_string(template).render(
        messages=[{"role": "user", "content": content}], add_generation_prompt=False
    )
    token = "<|image_pad|>"
    if rendered.count(token) != 4:
        raise ValueError("the GR-1 chat template must produce four separate image placeholders")
    return tok.encode(rendered.replace(token, token * 64), add_special_tokens=False).ids


def text_positions(ids, image_id):
    """Integer [time, row, column] coordinates and the start of each of the four image spans."""
    starts = [i for i, n in enumerate(ids) if n == image_id and (i == 0 or ids[i - 1] != n)]
    if len(starts) != 4 or ids.count(image_id) != 256:
        raise ValueError("GR-1 expects four image spans of 64 tokens")
    positions, cursor, pos = [], 0, 0
    for begin in starts:
        if ids[begin : begin + 64] != [image_id] * 64:
            raise ValueError("GR-1 image span has the wrong length")
        positions.extend((n, n, n) for n in range(pos, pos + begin - cursor))
        pos += begin - cursor
        positions.extend((pos, pos + j // 8, pos + j % 8) for j in range(64))
        cursor, pos = begin + 64, pos + 8
    positions.extend((n, n, n) for n in range(pos, pos + len(ids) + 64 - cursor))
    return torch.tensor(positions, dtype=torch.int32), starts
