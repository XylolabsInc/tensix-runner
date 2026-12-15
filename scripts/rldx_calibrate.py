# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Calibrate the GR-1 decoder's bfloat4_b tiles on separate episodes of the pinned dataset."""

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tensix_bfp import packed
from tensix_bfp.gptq import Hessian, gptq_prep, round_proj
from tensix_bfp.rldx import LANGUAGE

from scripts.rldx_cases import REVISION, SETS
from scripts.rldx_reference import make_policy, policy_hooks, replay
from tensix_runner.rldx_check import CASES

# The QKV projections share their input, as do gate and up.
SITES = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)


def calibration_cases(directories):
    """Check source metadata before any observation reaches the model."""
    cases = {}
    seen = set()
    for directory in directories:
        for case in CASES:
            path = directory / case
            with safe_open(path, framework="pt") as handle:
                meta = handle.metadata()
            if not meta:
                raise ValueError(f"{path}: missing calibration metadata")
            missing = {"episode", "frame", "revision", "dataset"} - meta.keys()
            if missing:
                raise ValueError(f"{path}: missing calibration metadata {sorted(missing)}")
            dataset = "gr1_arms_waist." + SETS[int(case[:2])]
            episode = int(meta["episode"])
            identity = dataset, episode, int(meta["frame"])
            if (
                episode == 999
                or meta["revision"] != REVISION
                or meta["dataset"] != dataset
                or identity in seen
            ):
                raise ValueError(
                    f"{path}: expected distinct calibration frames outside episode 999"
                )
            seen.add(identity)
            cases[path] = {
                "dataset": dataset,
                "episode": episode,
                "frame": identity[2],
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    return cases


def calibrate_site(layer, inputs, projections, damping):
    """Share the activation Gram matrix among the projections that consume these rows."""
    with torch.device("cuda"):
        h = Hessian(inputs[0].shape[-1])
        for x in inputs:
            h.add(x.cuda())
        gram = h.get()
        del h
        for value in dict.fromkeys(damping[p] for p in projections):
            prep = gptq_prep(gram, damp=value)
            for proj in projections:
                if damping[proj] == value:
                    q = round_proj(layer.get_submodule(proj).weight, "bfp4", prep)
                    yield proj, q.to("cpu", torch.bfloat16)
            del prep


def calibrate(args):
    os.environ.update(RLDX_ATTN_IMPL="sdpa", HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)
    damping = {p: args.damp for group in SITES for p in group}
    overrides = {p: float(v) for p, v in args.damp_override}
    if overrides.keys() - damping.keys():
        raise ValueError(f"unknown decoder projections: {overrides.keys() - damping.keys()}")
    damping.update(overrides)
    if not all(math.isfinite(v) and v > 0 for v in damping.values()):
        raise ValueError("Hessian damping must be finite and positive")
    cases = calibration_cases(args.cases)
    model, policy = make_policy(args.base, args.processor, torch.float32, None)
    layers = model.backbone.qwen_model.model.language_model.layers
    samples = defaultdict(list)
    trace = {}
    with ExitStack() as hooks:
        for hook in policy_hooks(model, trace):
            hooks.callback(hook.remove)
        for i, wrapper in enumerate(layers):
            for site, *_ in SITES:

                def collect(module, inputs, key=(i, site)):
                    samples[key].append(inputs[0].detach().cpu())

                hook = wrapper.layer.get_submodule(site).register_forward_pre_hook(collect)
                hooks.callback(hook.remove)
        for path in cases:
            trace.clear()
            replay(policy, args.processor, path, trace)
    records, index = {}, {}
    shards = [f"decoder-{i:02}.safetensors" for i in range(len(layers))]
    with packed._staged_output(args.output, shards) as output:
        for i, (wrapper, shard) in enumerate(zip(layers, shards, strict=True)):
            tensors = {}
            for group in SITES:
                inputs = samples.pop((i, group[0]))
                if len(inputs) != len(cases):
                    raise ValueError(f"decoder layer {i} {group[0]}: missing calibration input")
                for proj, q in calibrate_site(wrapper.layer, inputs, group, damping):
                    name = f"{LANGUAGE}layers.{i}.layer.{proj}.weight"
                    with torch.device("cpu"):
                        tensors[name], records[name] = packed.pack_tensor(q, "bfp4")
                    index[name] = shard
            save_file(tensors, output / shard, metadata={"format": "pt"})
            print(f"decoder layer {i}: {len(tensors)} GPTQ matrices", flush=True)
        manifest = {
            "format": packed.FORMAT,
            "format_version": packed.FORMAT_VERSION,
            "tile": [packed.TILE] * 2,
            "face": [packed.FACE] * 2,
            "tensors": records,
        }
        rounding = {
            "method": "gptq",
            "formats": ["bfp4"],
            "exponent_offsets": [-1, 0],
            "damp": args.damp,
            "projection_damp": overrides,
            "activation_order": True,
            "calibration_revision": REVISION,
            "calibration_cases": list(cases.values()),
        }
        for name, data in (
            (packed.INDEX, {"weight_map": index}),
            (packed.PACK_JSON, manifest),
            ("rounding.json", rounding),
        ):
            (output / name).write_text(json.dumps(data, indent=1) + "\n")
    print(f"{len(records)} bfloat4_b decoder projections, {len(cases)} calibration cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "processor", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cases", nargs="+", type=Path, required=True)
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument(
        "--damp-override", nargs=2, action="append", default=[], metavar=("PROJECTION", "DAMP")
    )
    calibrate(parser.parse_args())
