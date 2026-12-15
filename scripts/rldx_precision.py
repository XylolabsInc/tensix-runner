# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Screen GR-1 weight formats in float32 on the fixed CUDA replays before packing a release."""

import argparse
import json
import os
from contextlib import ExitStack
from fnmatch import fnmatchcase
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from tensix_bfp import packed
from tensix_bfp.rldx import LANGUAGE, LM_HEAD, policy_matrix, rounded_matrix

from scripts.rldx_reference import make_policy, policy_hooks, replay, save_trace
from tensix_runner.models.rldx_io import logical_weight
from tensix_runner.rldx_check import CASES, SHAPES, compare, validate


def rounded_parameter(name, value, fmt):
    """Round the logical weight before upstream applies its SwiGLU and vision padding hooks."""
    if fmt == "bf16":
        return value
    rounded = rounded_matrix(policy_matrix(name, value), fmt, "cuda")
    return logical_weight(name, rounded, value.shape)


def trial_formats(names, trial):
    """Keep every nondecoder matrix at bfloat8_b or above. Patterns select matrix classes."""
    decoder = trial["decoder"]
    if decoder not in ("bfp4", "bfp8"):
        raise ValueError(f"unknown decoder format {decoder!r}")
    formats = {k: decoder if k.startswith(LANGUAGE + "layers.") else "bfp8" for k in names}
    for fmt, patterns in trial.get("promote", {}).items():
        if fmt not in ("bf16", "bfp8"):
            raise ValueError(f"invalid promotion {fmt!r}")
        for pattern in patterns:
            matched = [k for k in names if fnmatchcase(k, pattern)]
            if not matched:
                raise ValueError(f"no policy matrix matches {pattern!r}")
            for k in matched:
                formats[k] = fmt
    return formats


def screen(args):
    os.environ.update(RLDX_ATTN_IMPL="sdpa", HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)
    trials = json.loads(args.plan.read_text())
    if any(trial.get("alternate_decoder") for trial in trials):
        if not args.alternate_decoder:
            raise ValueError(
                "plan uses alternate_decoder; supply --alternate-decoder on the command line"
            )
        if not args.calibrated_decoder:
            raise ValueError("plan uses alternate_decoder; supply --calibrated-decoder as well")
    model, policy = make_policy(args.base, args.processor, torch.float32, None)
    trace = {}
    policy_hooks(model, trace)
    controls = {k: (load_file(args.reference / k), load_file(args.floor / k)) for k in CASES}
    for ref, floor in controls.values():
        validate(ref, SHAPES)
        validate(floor, SHAPES)
    index = json.loads((args.base / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        sources = {
            s: stack.enter_context(safe_open(args.base / s, framework="pt"))
            for s in set(index.values())
        }
        current = {
            k: "bf16"
            for k, s in index.items()
            if k != LM_HEAD and policy_matrix(k, sources[s].get_tensor(k)) is not None
        }
        calibrated = packed.load_bf16(args.calibrated_decoder) if args.calibrated_decoder else {}
        if args.calibrated_decoder and calibrated.keys() != {
            k for k in current if k.startswith(LANGUAGE + "layers.")
        }:
            raise ValueError("calibrated cache must cover exactly the decoder matrices")
        alternate = packed.load_bf16(args.alternate_decoder) if args.alternate_decoder else {}
        if alternate and alternate.keys() != calibrated.keys():
            raise ValueError("the two calibrated decoders must cover the same projections")
        rtn_decoder = {}
        for trial in trials:
            formats = trial_formats(current, trial)
            methods = dict(formats)
            for name in calibrated:
                if formats[name] == "bfp4" and not any(
                    fnmatchcase(name, pattern) for pattern in trial.get("rtn_decoder", ())
                ):
                    methods[name] = "gptq"
                    if any(fnmatchcase(name, p) for p in trial.get("alternate_decoder", ())):
                        methods[name] = "alternate"
            updates = {}
            for name, method in methods.items():
                if method == current[name]:
                    continue
                if method == "gptq":
                    updates[name] = calibrated[name]
                elif method == "alternate":
                    updates[name] = alternate[name]
                elif method == "bfp4" and name in rtn_decoder:
                    updates[name] = rtn_decoder[name]
                else:
                    updates[name] = rounded_parameter(
                        name, sources[index[name]].get_tensor(name), method
                    )
                    if method == "bfp4" and calibrated:
                        rtn_decoder[name] = updates[name]
            missing, unexpected = model.load_state_dict(updates, strict=False)
            if updates.keys() & set(missing) or unexpected:
                raise ValueError(
                    f"unused trial matrices: {updates.keys() & set(missing)}, {unexpected}"
                )
            del updates
            current = methods
            output = args.output / trial["name"]
            output.mkdir(parents=True, exist_ok=True)
            (output / "formats.json").write_text(json.dumps(formats, indent=2))
            results, failed = {}, []
            for case in (*args.first, *(k for k in CASES if k not in args.first)):
                trace.clear()
                replay(policy, args.processor, args.cases / case, trace)
                ref, floor = controls[case]
                stages = ("S6",) if args.stop_on_failure else SHAPES
                results[case], ok = compare(ref, trace, floor, stages)
                if ok and args.stop_on_failure:
                    results[case], ok = compare(ref, trace, floor, SHAPES)
                save_trace(output / case, {"action": trace["S6"]})
                if not ok:
                    failed.append(case)
                    if args.stop_on_failure:
                        break
            (output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
            print(
                f"{trial['name']}: {len(results) - len(failed)}/{len(results)} passed, "
                f"failures {failed}, max nRMSE {max(r['S6']['nrmse'] for r in results.values()):.8f}",
                flush=True,
            )
            if args.first_passing and not failed:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "processor", "cases", "reference", "floor", "output", "plan"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--first", nargs="+", choices=CASES, default=[])
    parser.add_argument(
        "--calibrated-decoder", type=Path, help="optional packed bfloat4_b GPTQ decoder"
    )
    parser.add_argument(
        "--alternate-decoder", type=Path, help="second GPTQ calibration for class-wise comparisons"
    )
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument(
        "--first-passing", action="store_true", help="end a cost-ordered plan after a 16-case pass"
    )
    screen(parser.parse_args())
