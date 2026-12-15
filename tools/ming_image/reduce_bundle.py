# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Write a reduced-layer copy of a Ming-Image bundle for end-to-end simulator checks.

The one reduction: every block stack keeps only its first blocks, `--layers` of the conditioning
model and the connector (2 keeps one dense and one MoE layer) and `--dit-layers` of each DiT stack
(the joint blocks and both refiners); the selected hidden-state layers are clamped to the kept
depth. Everything else, the VAE included, is unchanged. The root config is marked
`development_reduced`. `reference.py --reduce N --reduce-dit M` applies the same reduction.
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

STACKS = {
    "mllm": (r"model\.layers\.(\d+)\.", "num_hidden_layers"),
    "connector": (r"model\.layers\.(\d+)\.", "num_hidden_layers"),
    "transformer": (r"(?:layers|noise_refiner|context_refiner)\.(\d+)\.", None),
}


def _keep(name, pattern, depth):
    m = re.match(pattern, name)
    return m is None or int(m.group(1)) < depth


def _component(src, dst, pattern, key, depth):
    dst.mkdir(parents=True)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    names = [n for n in index["weight_map"] if _keep(n, pattern, depth)]
    tensors, total = {}, 0
    for name in names:
        with safe_open(src / index["weight_map"][name], framework="pt") as f:
            tensors[name] = f.get_tensor(name)
        total += tensors[name].numel() * tensors[name].element_size()
    save_file(tensors, str(dst / "model-00001-of-00001.safetensors"), metadata={"format": "pt"})
    weight_map = dict.fromkeys(sorted(names), "model-00001-of-00001.safetensors")
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2)
    )
    config = json.loads((src / "config.json").read_text())
    if key:
        config[key] = depth
    else:
        config["n_layers"] = config["n_refiner_layers"] = depth
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    quant = json.loads((src / "quant4.json").read_text())
    quant["layers"] = {k: v for k, v in quant["layers"].items() if int(k) < depth}
    quant["extra"] = {
        k: v for k, v in quant.get("extra", {}).items() if _keep(k + ".", pattern, depth)
    }
    (dst / "quant4.json").write_text(json.dumps(quant, indent=2))
    pack = json.loads((src / "tensix_pack.json").read_text())
    pack["tensors"] = {k: v for k, v in pack["tensors"].items() if k in weight_map}
    (dst / "tensix_pack.json").write_text(json.dumps(pack, indent=2))
    for name in ("layout.json", "rotary.safetensors", "COMPLETE"):
        if (src / name).exists():
            shutil.copyfile(src / name, dst / name)


def reduce(src, dst, depth, dit_depth):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=False)
    for name in ("tokenizer", "scheduler", "vae"):
        shutil.copytree(src / name, dst / name)
    for name, (pattern, key) in STACKS.items():
        _component(src / name, dst / name, pattern, key, dit_depth if key is None else depth)
    shutil.copytree(src / "condition", dst / "condition")
    condition = json.loads((dst / "condition" / "config.json").read_text())
    condition["selected_hidden_states_layers"] = [
        min(n, depth) for n in condition["selected_hidden_states_layers"]
    ]
    (dst / "condition" / "config.json").write_text(json.dumps(condition, indent=2))
    files = {}
    for path in sorted(dst.rglob("*")):
        rel = path.relative_to(dst).as_posix()
        if path.is_file() and "/" in rel and path.name != "COMPLETE":
            files[rel] = {
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    (dst / "manifest.json").write_text(json.dumps({"schema_version": 1, "files": files}, indent=2))
    root = json.loads((src / "config.json").read_text())
    root["development_reduced"] = True
    root["reduced_depth"] = {"mllm": depth, "connector": depth, "transformer": dit_depth}
    (dst / "config.json").write_text(json.dumps(root, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=2, help="conditioning and connector blocks kept")
    ap.add_argument("--dit-layers", type=int, default=1, help="blocks kept in each DiT stack")
    a = ap.parse_args()
    reduce(a.source, a.out, a.layers, a.dit_layers)


if __name__ == "__main__":
    main()
