# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Keep a few blocks of a v1 Z-Image bundle for development smoke tests."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import save_file

from tensix_runner.models.z_image.bundle import (
    INDEX,
    REDUCED_DIT_LAYERS,
    REDUCED_TEXT_LAYERS,
    ZImageBundle,
)

SHA256_LIST = "SHA256SUMS"


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _keep(name, depths):
    for prefix, count in depths.items():
        if name.startswith(prefix):
            return int(name[len(prefix) :].split(".", 1)[0]) < count
    return True


def _reduce_component(component, target, depths, config_changes):
    by_shard = defaultdict(list)
    for name, file in component.weight_map.items():
        by_shard[file].append(name)
    copytree(
        component.root,
        target,
        copy_function=copyfile,
        ignore=lambda path, _names: by_shard if Path(path) == component.root else (),
    )

    weight_map = {}
    total_size = 0
    for file, names in by_shard.items():
        retained = [name for name in names if _keep(name, depths)]
        if not retained:
            continue
        source = component.root / file
        if len(retained) == len(names):
            copyfile(source, target / file)
        else:
            with safe_open(source, framework="pt") as shard:
                tensors = {name: shard.get_tensor(name) for name in retained}
                save_file(tensors, target / file, metadata=shard.metadata())
        weight_map.update(dict.fromkeys(retained, file))
        for name in retained:
            record = component.records.get(name)
            total_size += record["bytes"] if record else math.prod(component.shapes[name]) * 2

    _write_json(target / "config.json", component.config | config_changes)
    index = target / INDEX
    data = json.loads(index.read_bytes())
    data["metadata"]["total_size"] = total_size
    data["weight_map"] = weight_map
    _write_json(index, data)

    quant = target / "quant4.json"
    data = json.loads(quant.read_bytes())
    data["layers"] = {
        layer: value
        for layer, value in data["layers"].items()
        if int(layer) < depths[data["layer_prefix"]]
    }
    for key in ("extra", "global_linears"):
        if key in data:
            data[key] = {
                name: value
                for name, value in data[key].items()
                if name.removesuffix(".weight") + ".weight" in weight_map
            }
    _write_json(quant, data)

    pack = target / "tensix_pack.json"
    data = json.loads(pack.read_bytes())
    data["tensors"] = {name: rec for name, rec in data["tensors"].items() if name in weight_map}
    _write_json(pack, data)


def _file_record(path):
    with path.open("rb") as file:
        return {
            "bytes": path.stat().st_size,
            "sha256": hashlib.file_digest(file, "sha256").hexdigest(),
        }


def _write_reduced(bundle, root):
    for name in ("tokenizer", "scheduler", "vae"):
        copytree(bundle.tokenizer.parent / name, root / name, copy_function=copyfile)

    text_config = {"num_hidden_layers": REDUCED_TEXT_LAYERS}
    if "max_window_layers" in bundle.text_encoder.config:
        text_config["max_window_layers"] = REDUCED_TEXT_LAYERS
    _reduce_component(
        bundle.text_encoder,
        root / "text_encoder",
        {"model.layers.": REDUCED_TEXT_LAYERS},
        text_config,
    )
    _reduce_component(
        bundle.transformer,
        root / "transformer",
        dict.fromkeys(("layers.", "noise_refiner.", "context_refiner."), REDUCED_DIT_LAYERS),
        {"n_layers": REDUCED_DIT_LAYERS, "n_refiner_layers": REDUCED_DIT_LAYERS},
    )

    records = {
        path.relative_to(root).as_posix(): _file_record(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    manifest_name = bundle.config["file_manifest"]
    manifest = {
        name: record
        for name, record in records.items()
        if not name.endswith("/COMPLETE") or name in bundle.manifest["files"]
    }
    _write_json(root / manifest_name, bundle.manifest | {"files": manifest})
    _write_json(root / "config.json", bundle.config | {"development_reduced": True})
    for name in ("config.json", manifest_name):
        records[name] = _file_record(root / name)
    (root / SHA256_LIST).write_text(
        "".join(f"{record['sha256']}  {name}\n" for name, record in sorted(records.items())),
        encoding="utf-8",
    )


def reduce_bundle(source: Path, destination: Path) -> Path:
    """Write a new development bundle from one verified source snapshot."""
    if destination.is_symlink() or destination.exists():
        raise FileExistsError(f"{destination}: destination already exists")
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("destination must be outside the source bundle")
    with closing(ZImageBundle(source)) as bundle:
        if bundle.development_reduced:
            raise ValueError("source must be a full Z-Image-Turbo bundle")
        with TemporaryDirectory(prefix=".zimage-reduced-", dir=destination.parent) as stage:
            root = Path(stage) / "bundle"
            root.mkdir()
            _write_reduced(bundle, root)
            root.rename(destination)
    return destination / SHA256_LIST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(reduce_bundle(args.source, args.destination))


if __name__ == "__main__":
    main()
