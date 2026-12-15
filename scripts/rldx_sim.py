# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare a full GR-1 replay or independent stage windows against the reference and BF16 floor."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from tensix_runner.device import open_device
from tensix_runner.models.rldx import Policy
from tensix_runner.models.rldx_action import (
    encode_state,
    euler_update,
    gr1_category,
    rope,
    single_block,
)
from tensix_runner.models.rldx_io import (
    VISION,
    PolicyExport,
    observation,
    patch_coordinates,
    prompt_ids,
    text_positions,
)
from tensix_runner.rldx_check import CASES, SHAPES, compare, decoder_shapes, validate


def saved_stage(root, case, name):
    """Read just one output from a split residual or a canonical multi-stage case."""
    path = root / name / case
    with safe_open(path if path.exists() else root / case, framework="pt") as f:
        return f.get_tensor(name)


def record_stage(args, case, name, tensor, results, extra_shapes=None):
    """Keep each finished stage even when the slot ends during the next one."""
    import ttnn

    reference = {name: saved_stage(args.reference, case, name)}
    floor = {name: saved_stage(args.floor, case, name)}
    row, ok = compare(
        reference, {name: ttnn.to_torch(tensor).float()}, floor, (name,), extra_shapes
    )
    results.setdefault(case, {}).update(row)
    temp = args.metrics.with_suffix(".tmp")
    temp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    temp.replace(args.metrics)
    print(f"{case}: {name} {row[name]}", flush=True)
    return ok


def run_case(args, model, case, stages, results):
    passed = True

    def capture(name, tensor):
        nonlocal passed
        if name in stages:
            passed &= record_stage(args, case, name, tensor, results)

    model.run(observation(args.cases / case), capture, 2 if args.first_two else None)
    missing = set(stages) - results.get(case, {}).keys()
    if missing:
        raise ValueError(f"{case}: missing device outputs {missing}")
    return passed


def motion_window(args, model, case):
    boundary = load_file(args.block7_inputs / case)["S1.block7"]
    validate({"S1": boundary}, ("S1",))
    x = model.upload(boundary, model.tt.float32)
    yield from model.vision_blocks(x, *patch_coordinates(), 8, 10)


def run_windows(args, model, cases, stages, results):
    """Finish a boundary for every case before spending slot time on the next boundary."""
    windows = {case: motion_window(args, model, case) for case in cases}
    passed = True
    try:
        for stage in stages:
            for case, window in windows.items():
                name, tensor = next(window, (None, None))
                if name != stage:
                    raise ValueError(f"{case}: expected device output {stage}, got {name}")
                passed &= record_stage(args, case, name, tensor, results)
    finally:
        for window in windows.values():
            window.close()
    return passed


def residual_window(args, model, case):
    """Replay vision, motion, merger or action operations from their packed GPU inputs."""
    row, col = patch_coordinates()

    def upload(name):
        value = saved_stage(args.inputs, case, name)
        validate({name: value}, (name,))
        return model.upload(value, model.tt.float32)

    if args.inverse:
        yield "S6", model.inverse_action(upload("S5"))
    elif args.action_tail or args.action_chunk_tail:
        x = upload("flow.step3.action")
        features = upload("flow.step3.features")
        mask = model.upload(torch.arange(64) < 29, model.tt.float32)
        updated = euler_update(model, x, features, mask, gr1_category(model))
        if args.action_chunk_tail:
            yield "S6", model.inverse_action(updated)
        else:
            yield "S5", updated
    elif args.msat_tail:
        x = upload("flow.step3.single5")
        rotation = rope(model, single=True)
        for i in (6, 7):
            x = single_block(model, x, i, rotation)
            yield f"flow.step3.single{i}", x
    elif args.state_encoder:
        hidden, encoded = encode_state(model, upload("state.normalized"), gr1_category(model))
        yield "state.layer1", hidden
        yield "state.encoded", encoded
    elif args.motion:
        yield "S2", model.motion(upload("vision.block9"), row * 16 + col)
    elif args.merger is not None:
        block = args.merger
        x = upload(f"vision.block{block}")
        if block == 26:
            yield "S3", model.merge(x, VISION + "merger", deep=False)
        else:
            slot = model.vlm["vision_config"]["deepstack_visual_indexes"].index(block)
            yield f"S3.deep{slot}", model.merge(x, VISION + f"deepstack_merger_list.{slot}", True)
    else:
        first, last = args.blocks
        x = upload("S2" if first == 10 else f"vision.block{first - 1}")
        rotation = model.vision_rope(row, col)
        for i in range(first, last + 1):
            x = model.vision_block(x, i, rotation)
            yield f"vision.block{i}", x


def decoder_window(args, model, case, results):
    """Run two decoder layers from their packed GPU input, including DeepStack or compression."""
    first = args.decoder
    stop = first + 2
    ids = prompt_ids(args.processor, observation(args.cases / case)[2])
    extra = decoder_shapes(*text_positions(ids, model.vlm["image_token_id"]))

    def upload(name):
        value = saved_stage(args.inputs, case, name)
        validate({name: value}, (name,), extra)
        return model.upload(value, model.tt.float32)

    deep = [upload(f"S3.deep{i}") for i in range(3)] if first < 3 else []
    image = upload("S3") if first == 0 else None
    residual = upload(f"decoder.before{first}") if first else None
    output = model.decoder(ids, image, deep, first=first, stop=stop, residual=residual)
    name = "S4" if stop == model.ex.config["select_layer"] else f"decoder.before{stop}"
    return record_stage(args, case, name, output, results, extra)


def main(args):
    import ttnn

    stages = ("S1.block1",) if args.first_two else tuple(SHAPES)
    if args.block7_inputs:
        stages = ("S1", "S3.deep0", "S2")
    cases = CASES[CASES.index(args.start_case) : CASES.index(args.end_case) + 1]
    independent = bool(
        args.motion
        or args.blocks
        or args.merger is not None
        or args.decoder is not None
        or args.action_tail
        or args.action_chunk_tail
        or args.inverse
        or args.msat_tail
        or args.state_encoder
    )
    if not cases or independent != (args.inputs is not None):
        raise ValueError("select an ordered case range and supply --inputs for residual windows")
    if args.blocks:
        first, last = args.blocks
        if not 1 <= first <= last < 27 or last - first > 1 or first == 9 < last:
            raise ValueError("use one or two consecutive vision blocks without crossing motion")
    passed, results = True, {}
    ex = PolicyExport(args.export)
    try:
        if independent and args.metrics.exists():
            raise FileExistsError(args.metrics)
        dev = open_device(args.device_id)
        try:
            args.metrics.parent.mkdir(parents=True, exist_ok=True)
            with args.metrics.open("x" if independent else "w") as f:
                f.write("{}\n")
            model = Policy(ex, dev, args.processor)
            if independent:
                for case in cases:
                    if args.decoder is not None:
                        passed &= decoder_window(args, model, case, results)
                    else:
                        for name, tensor in residual_window(args, model, case):
                            passed &= record_stage(args, case, name, tensor, results)
                stages = tuple(results[cases[-1]])
            elif args.block7_inputs:
                passed = run_windows(args, model, cases, stages, results)
            else:
                for case in cases:
                    passed &= run_case(args, model, case, stages, results)
        finally:
            ttnn.close_device(dev)
    finally:
        ex.close()
    print(f"{len(cases)} cases: {', '.join(stages)}, pass={passed}")
    return int(not passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("export", "processor", "cases", "reference", "floor", "metrics"):
        p.add_argument("--" + key, type=Path, required=True)
    window = p.add_mutually_exclusive_group()
    window.add_argument(
        "--first-two", action="store_true", help="stop at zero-based vision block 1"
    )
    window.add_argument(
        "--block7-inputs", type=Path, help="run blocks 8 and 9 from emulated block 7 residuals"
    )
    window.add_argument("--motion", action="store_true", help="run S2 from the block 9 output")
    window.add_argument("--blocks", nargs=2, type=int, metavar=("FIRST", "LAST"))
    window.add_argument("--merger", type=int, choices=(8, 16, 24, 26))
    window.add_argument(
        "--state-encoder", action="store_true", help="apply both GR-1 state projections"
    )
    window.add_argument(
        "--msat-tail", action="store_true", help="last two MSAT blocks of step four"
    )
    window.add_argument(
        "--action-tail", action="store_true", help="decode and apply the fourth Euler update"
    )
    window.add_argument(
        "--action-chunk-tail",
        action="store_true",
        help="decode the fourth action update and pass it directly to inverse joint normalization",
    )
    window.add_argument(
        "--inverse", action="store_true", help="invert the saved S5 joint normalization"
    )
    window.add_argument(
        "--decoder", type=int, choices=range(0, 18, 2), help="first of two decoder layers"
    )
    p.add_argument("--inputs", type=Path, help="packed GPU residual directory for this window")
    p.add_argument("--start-case", choices=CASES, default=CASES[0], help="first case in this slot")
    p.add_argument("--end-case", choices=CASES, default=CASES[-1], help="last case in this slot")
    p.add_argument("--device-id", type=int, default=0)
    raise SystemExit(main(p.parse_args()))
