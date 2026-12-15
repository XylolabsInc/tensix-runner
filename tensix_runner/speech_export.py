# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Resolve both speech indices by full name and read version 1 BFP tile records one at a time."""

import hashlib
import json
from pathlib import Path

import torch

from .export import FORMATS, ExportError

TALKER = "talker.model."
PREDICTOR = "talker.code_predictor.model."
DECODER = "decoder.pre_transformer."
HEAD = "talker.codec_head.weight"
PROJECTIONS = tuple(f"self_attn.{k}_proj" for k in "qkvo") + tuple(
    f"mlp.{k}_proj" for k in ("gate", "up", "down")
)


def read_records(ex):
    """Read the tile format header before using any record to interpret a weight."""
    file = ex.root / "tensix_pack.json"
    if not file.exists():
        return None
    metadata = json.loads(file.read_bytes())
    if (
        metadata.get("format"),
        metadata.get("format_version"),
        metadata.get("tile"),
        metadata.get("face"),
    ) != ("tensix-bfp-tiles", 1, [32, 32], [16, 16]):
        raise ExportError(f"{file}: unsupported tile format")
    records = metadata.get("tensors")
    if not isinstance(records, dict) or records.keys() - ex.weight_map.keys():
        raise ExportError(f"{file}: invalid packed tensor directory")
    for name, rec in records.items():
        packed_shape(name, rec)
    return records


def packed_shape(name, rec):
    """Validate the logical shape before using it for allocation or manifest lookup."""
    if not isinstance(rec, dict):
        raise ExportError(f"{name}: invalid packed matrix record")
    fmt, shape = rec.get("format"), rec.get("stored_shape")
    if (
        fmt not in ("bfp4", "bfp8")
        or rec.get("orientation") != "transposed"
        or not isinstance(shape, list)
        or len(shape) != 2
        or any(type(n) is not int or n <= 0 or n % 32 for n in shape)
    ):
        raise ExportError(f"{name}: invalid packed matrix record")
    return shape


def unpack(name, tensor, rec):
    """Restore an HF matrix from the four faces of each TT tile and verify its bf16 bytes."""
    cols, rows = packed_shape(name, rec)
    tiles = [rows // 32, cols // 32]
    bits, size = (3, 576) if rec["format"] == "bfp4" else (7, 1088)
    if (
        rec.get("packed_shape") != [rows, cols]
        or rec.get("tiles") != tiles
        or tensor.dtype != torch.uint8
        or list(tensor.shape) != [tiles[0] * tiles[1], size]
        or rec.get("bytes") != tensor.numel()
    ):
        raise ExportError(f"{name}: packed bytes and record disagree")
    exponents = tensor[:, :64].int().reshape(-1, 64, 1)
    codes = tensor[:, 64:]
    if bits == 3:
        codes = torch.stack([codes & 15, codes >> 4], dim=-1)
    codes = codes.reshape(-1, 64, 16)
    magnitude = (codes & ((1 << bits) - 1)).float()
    values = torch.ldexp(magnitude, exponents - (126 + bits))
    values = torch.where((codes >> bits).bool() & (magnitude != 0), -values, values)
    faces = values.bfloat16().reshape(*tiles, 2, 2, 16, 16)
    result = faces.permute(0, 2, 4, 1, 3, 5).reshape(rows, cols).T.contiguous()
    if hashlib.sha256(result.view(torch.uint8).numpy()).hexdigest() != rec.get("bf16_sha256"):
        raise ExportError(f"{name}: decoded values differ from bf16_sha256")
    return result


def declarations(ex):
    """Require every projection and global group before applying the bf16 default."""
    man, cfg = ex.manifest, ex.config
    talker = cfg["model_type"] == "qwen3_tts"
    prefix = TALKER if talker else DECODER
    if man.get("layer_prefix") != prefix + "layers." or man.get("default_format") != "bf16":
        raise ExportError(f"{ex.root}: invalid speech layer_prefix or default_format")
    if man.get("online_block") or man.get("online_signs"):
        raise NotImplementedError("speech online rotations")
    if any(Path(s).name != s or not s.endswith(".safetensors") for s in ex.weight_map.values()):
        raise ExportError(f"{ex.root}: invalid speech shard name")
    formats = {}

    def declare(key, info):
        fmt = info.get("format") if isinstance(info, dict) else info
        if isinstance(info, dict) and info.get("online"):
            raise NotImplementedError(f"{key}: online weight rotation")
        if key not in ex.weight_map or key.removesuffix(".weight") in ex.weight_map:
            raise ExportError(f"{key}: missing or ambiguous weight")
        if fmt not in FORMATS or formats.setdefault(key, fmt) != fmt:
            raise ExportError(f"{key}: conflicting or invalid format {fmt!r}")

    tc = ex.text_config
    required = {(i, p) for i in range(tc["num_hidden_layers"]) for p in PROJECTIONS}
    if ex.formats.keys() != required:
        raise ExportError(f"{ex.root}: missing or unexpected layer projections")
    for (i, p), fmt in ex.formats.items():
        declare(f"{prefix}layers.{i}.{p}.weight", fmt)
    for section in ("extra", "global_linears"):
        for name, entry in man.get(section, {}).items():
            declare(name if name.endswith(".weight") else name + ".weight", entry)
    if talker:
        pred = tc["code_predictor_config"]
        groups = tc["num_code_groups"]
        extras = {
            f"{PREDICTOR}layers.{i}.{p}.weight"
            for i in range(pred["num_hidden_layers"])
            for p in PROJECTIONS
        }
        global_weights = {f"talker.text_projection.linear_fc{i}.weight" for i in (1, 2)}
        global_weights.update(
            f"talker.code_predictor.lm_head.{i}.weight" for i in range(groups - 1)
        )
        if pred["hidden_size"] != tc["hidden_size"]:
            global_weights.add("talker.code_predictor.small_to_mtp_projection.weight")
        if (
            extras != man.get("extra", {}).keys()
            or man.get("lm_head_tensor") != HEAD
            or man.get("lm_head") != "bf16"
        ):
            raise ExportError("missing predictor projection or talker head declaration")
        declare(HEAD, man["lm_head"])
    else:
        extras = set()
        global_weights = set()
        for key in ex.weight_map:
            if (
                key.startswith("decoder.")
                and key.endswith(".weight")
                and not key.startswith(prefix + "layers.")
            ) and len(ex.shape(key)) == 2:
                global_weights.add(key)
        if "lm_head" in man or "lm_head_tensor" in man:
            raise ExportError("unexpected speech tokenizer head")
    declared_globals = {
        k if k.endswith(".weight") else k + ".weight" for k in man.get("global_linears", {})
    }
    if global_weights != declared_globals or any(formats[k] != "bf16" for k in global_weights):
        raise ExportError(f"{ex.root}: missing or conflicting bf16 global linear declarations")
    if any(formats[k] != "bfp8" for k in extras):
        raise ExportError("predictor projections require bfp8")
    active = man.get("variant") if talker else "bfp8"
    if active not in ("bfp4", "bfp8") or set(ex.formats.values()) != {active}:
        raise ExportError(f"{ex.root}: projection formats conflict with the variant")
    if ex.records is not None:
        packed = {k for k, fmt in formats.items() if fmt != "bf16"}
        if ex.records.keys() != packed or any(
            not isinstance(v, dict) or v.get("format") != formats[k] for k, v in ex.records.items()
        ):
            raise ExportError(f"{ex.root}: packed records conflict with quant4.json")
    return formats


def check(ex, args, layers):
    """Check every BFP matrix, bf16 parameter and buffer in both indices at its own precision."""
    from . import bfp, weights

    device = None
    if args.device:
        from .device import open_device

        device = open_device(args.device_id)
    count, bad = 0, []
    try:
        for part in (ex, ex.codec):
            for name in part.weight_map:
                prefix = part.prefix + "layers."
                if (
                    layers is not None
                    and name.startswith(prefix)
                    and int(name[len(prefix) :].split(".", 1)[0]) not in layers
                ):
                    continue
                fmt = part.tensor_formats.get(name, "bf16")
                tensor = part.get(name)
                ok = not tensor.is_floating_point() or tensor.dtype == torch.bfloat16
                if fmt != "bf16":
                    ok = ok and (
                        bfp.on_grid(tensor, fmt)
                        if args.host
                        else weights.check(tensor, fmt, device)
                    )
                elif not args.host:
                    import ttnn

                    # Bound the transient allocation for the 151936-row text table. Preserve the
                    # original axes for loading, and check contiguous chunks of all stored values.
                    for chunk in tensor.reshape(-1).split(2**20):
                        tt = ttnn.as_tensor(
                            chunk.reshape(1, -1),
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=device,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                        ok = ok and torch.equal(ttnn.to_torch(tt).reshape(-1), chunk)
                count += 1
                if not ok:
                    bad.append(name)
                    print(f"MOVED {name} ({fmt})", flush=True)
    finally:
        if device is not None:
            import ttnn

            ttnn.close_device(device)
        ex.close()
    print(f"{count - len(bad)} of {count} speech tensors exact across both indices")
    return int(bool(bad))
