# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Assemble two offline bundles from verified upstream FP32 checkpoints and local engines."""

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from http_wheels import WHEELS

REV = "e536ec4abc61625b162a37275b9bdb6b23c1cc5d"
REPO = "TelegramMessenger/TinyASR"
SHA = {
    "ko": "a1f5fc11fbc3a370d5abb2e7c1e827d029091cd56b7a11e9b00385eea2cf8eb4",
    "en-es-it-pt": "d1e1800a1db4a6ea9c4d1f019bc933efa05076c44087b348a7c77e1a2bc85532",
}


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def measurements(results, pack):
    output = {}
    for stage in ("cpu", "train", "pcc", "device", "timing", "verify", "http"):
        path = results / f"{pack}.{stage}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        if "items" in data:
            items = data.pop("items")
            data["clips"] = [i["file"] for i in items]
            data["audio_s"] = sum(i["seconds"] for i in items)
        output[stage] = data
    return output


def build(args, pack):
    lang = pack.split("-")[0]
    name = f"tinyasr-{lang}-tt-model"
    root = args.output / name
    templates = Path(__file__).parent / "bundle"
    subdir = f"checkpoints/float32/{pack}"
    weights = args.source / subdir
    files = ["config.json", "model.safetensors", "tokens.json"]
    if digest(weights / files[1]) != SHA[pack]:
        raise ValueError(f"wrong upstream checkpoint for {pack}")
    patterns = [f"{subdir}/{f}" for f in files] + ["LICENSE", "checkpoints/manifest.json"]
    if args.metrics_only:
        stored = root / "weights" / files[1]
        actual = (
            digest(stored)
            if stored.is_file()
            else json.loads((root / "weight_hashes.json").read_text())[files[1]]
        )
        if actual != SHA[pack]:
            raise ValueError(f"incorrect bundle checkpoint for {pack}")
        dump(root / "measurements.json", measurements(args.results, pack))
        return
    thin = getattr(args, "thin", False)
    if root.exists():
        raise FileExistsError(f"{root}: choose a new output directory or --metrics-only")
    root.mkdir(parents=True, exist_ok=True)
    dump(root / "measurements.json", measurements(args.results, pack))
    if not thin:
        (root / "weights").mkdir()
        for f in files:
            shutil.copyfile(weights / f, root / "weights" / f)
        if digest(root / "weights" / files[1]) != SHA[pack]:
            raise ValueError("bundle copy mismatch")
    src = Path(__file__).resolve().parents[2]
    kernels = args.kernels
    for project, pkg in ((src, "tensix_runner"), (kernels, "tensix_kernels")):
        shutil.copytree(
            project / pkg,
            root / "extra_code" / pkg,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        for doc in ("NOTICE", "LICENSE"):
            shutil.copyfile(project / doc, root / "extra_code" / f"{doc}.{pkg}")
    shutil.copyfile(args.source / "LICENSE", root / "LICENSE")
    if (args.source / "NOTICE").is_file():
        shutil.copyfile(args.source / "NOTICE", root / "NOTICE.upstream")
    (root / "NOTICE").write_text(
        f"TinyASR by Telegram, {REPO} at {REV}. Unmodified FP32 weights and tokens.\n"
        "Streaming implementation by Xylolabs Inc., using tensix-runner and tensix-kernels.\n"
        "See extra_code for the engine licenses and notices. Apache-2.0.\n"
    )
    wheel_paths = []
    if args.wheels:
        (root / "wheels").mkdir()
        for key, expected in WHEELS.items():
            wheel_name = key + "-py3-none-any.whl"
            if digest(args.wheels / wheel_name) != expected:
                raise ValueError(f"wheel mismatch: {wheel_name}")
            shutil.copyfile(args.wheels / wheel_name, root / "wheels" / wheel_name)
            wheel_paths.append(f"wheels/{wheel_name}")
    for f in templates.iterdir():
        if f.name in {"install.sh", "run.sh", "README.md", "app.py"}:
            (root / f.name).write_text(
                f.read_text().replace("@PACK@", pack).replace("@LANG@", lang).replace("@REV@", REV)
            )
            if f.suffix == ".sh":
                (root / f.name).chmod(0o755)
    (root / "requirements.txt").write_text(
        "ttnn==0.85.0\ntorch==2.16.0\nsafetensors>=0.5\n"
        "numpy\ntokenizers>=0.23,<1.0\nhuggingface_hub>=0.30\njinja2>=3.1\npillow\n"
        + ("" if wheel_paths else "uvicorn==0.58.0\n")
    )
    if getattr(args, "constraints", None):
        shutil.copyfile(args.constraints, root / "constraints.txt")
    dump(
        root / "bundle_config.json",
        {
            "bundle_name": name,
            "engine": "tensix-runner",
            "served_model_name": name,
            "base_model": REPO,
            "weights_repo": REPO,
            "weights_revision": REV,
            "weights_subdir": subdir,
            "allow_patterns": patterns,
            "chips": 1,
            "mesh_topology": "P150",
            "trace": False,
            "trace_mb": 0,
            "use_kernels": True,
            "language": lang,
            "task": "transcribe",
        },
    )
    dump(
        root / "tt_kernel_manifest.json",
        {
            "schema_version": "6",
            "name": name,
            "tt_metal_version": "0.85.0",
            "arch": "blackhole",
            "device_count": 1,
            "producer": {
                "tt_kernel_version": "local-tinyasr-builder",
                "created_at": datetime.now(UTC).isoformat(),
                "hostname": None,
            },
            "weights": {
                "repo_id": REPO,
                "revision": REV,
                "allow_patterns": patterns,
                "ignore_patterns": None,
                "repo_type": "model",
            },
            "auxiliary_weights": [],
            "mesh": {"devices": 1, "topology": "P150", "fabric": None},
            "entrypoint": None,
            "resources": {
                "max_num_seqs": 1,
                "trace_region_bytes": 0,
                "tt_additional_config": {},
                "extra_args": [],
                "command_override": {},
            },
            "capabilities": {},
            "env": {},
            "bundled": None,
            "deps": {
                "python": "3.12",
                "requirements": "requirements.txt",
                "wheels": wheel_paths,
                "wheels_dir": "wheels" if wheel_paths else None,
                "models_wheels": [],
                "vllm": None,
                "model_dir": ".",
                "extra_code_dir": "extra_code",
                "verify": ["import tensix_runner, tensix_kernels.speech, torch, safetensors"],
                "kind": "tt-dit-server",
                "app": "app:app",
                "card": {"pipeline_tag": "automatic-speech-recognition", "base_model": [REPO]},
            },
        },
    )
    dump(root / "weight_hashes.json", {name: digest(weights / name) for name in files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key, default in (
        ("source", "src"),
        ("output", "bundles"),
        ("kernels", "tensix-kernels"),
        ("results", "results"),
    ):
        parser.add_argument("--" + key, type=Path, default=Path(default))
    parser.add_argument("--wheels", type=Path, help="directory staged by http_wheels.py")
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument(
        "--thin", action="store_true", help="keep weights as a pinned upstream pointer"
    )
    parser.add_argument("--constraints", type=Path, help="resolved runtime dependency constraints")
    args = parser.parse_args()
    for pack in SHA:
        build(args, pack)
