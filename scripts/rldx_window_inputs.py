# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Save selected GR-1 residuals from a replay that reproduces the canonical action chunk."""

import argparse
import os
from pathlib import Path

import torch
from rldx_reference import make_policy, policy_hooks, replay, save_trace
from safetensors import safe_open

from tensix_runner.models.rldx_io import observation, prompt_ids, text_positions
from tensix_runner.rldx_check import (
    CASES,
    DECODER_RESIDUALS,
    FLOW_INPUTS,
    MSAT_RESIDUALS,
    SHAPES,
    STATE_RESIDUALS,
    VISION_RESIDUALS,
    decoder_shapes,
    validate,
)


def block_hook(name, trace):
    """Capture four patch grids before any motion or merger that follows the block."""

    def capture(module, args, output):
        if tuple(output.shape) != (1024, 1152):
            raise ValueError(f"{name}: unexpected vision output {tuple(output.shape)}")
        trace[name] = output.detach().unflatten(0, (4, 256)).float().cpu().contiguous()

    return capture


def decoder_hook(name, trace):
    """Capture the input to the outer layer, before any compression it performs."""

    def capture(module, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        if x.ndim != 3 or x.shape[0] != 1:
            raise ValueError(f"{name}: expected one decoder sequence, got {tuple(x.shape)}")
        trace[name] = x[0].detach().float().cpu().contiguous()

    return capture


def flow_hooks(action_model, trace):
    """Keep the fourth Euler state's input, MSAT features and upstream decoded velocity."""

    def prehook(name):
        def capture(module, args):
            count = trace.get(name + ".calls", 0) + 1
            trace[name + ".calls"] = count
            if count == 4:
                trace[name] = args[0][0, -40:].detach().float().cpu().contiguous()

        return capture

    def velocity(module, args, output):
        if trace["flow.step3.features.calls"] == 4:
            trace["velocity"] = output[0, -40:].detach().float().cpu().contiguous()

    return (
        action_model.action_encoder.register_forward_pre_hook(prehook("flow.step3.action")),
        action_model.action_decoder.register_forward_pre_hook(prehook("flow.step3.features")),
        action_model.action_decoder.register_forward_hook(velocity),
    )


def msat_hook(name, trace):
    """Record the selected single-stream residual on the fourth call of the flow model."""

    def capture(module, args, output):
        count = trace.get(name + ".calls", 0) + 1
        trace[name + ".calls"] = count
        if count == 4:
            if tuple(output.shape) != (1, *MSAT_RESIDUALS[name]):
                raise ValueError(f"{name}: unexpected MSAT output {tuple(output.shape)}")
            trace[name] = output[0].detach().float().cpu().contiguous()

    return capture


def state_hooks(encoder, trace):
    """Save the normalized GR-1 state and both projections of the embodiment MLP."""

    def state(module, args, output):
        trace["state.normalized"] = args[0][0].detach().float().cpu().contiguous()
        trace["state.encoded"] = output[0].detach().float().cpu().contiguous()

    def hidden(module, args, output):
        trace["state.layer1"] = output[0].detach().float().cpu().contiguous()

    return encoder.register_forward_hook(state), encoder.layer1.register_forward_hook(hidden)


def main(args):
    os.environ["RLDX_ATTN_IMPL"] = "sdpa"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dtype = torch.bfloat16 if args.mode == "floor" else torch.float32
    if (args.mode == "emulate") != (args.export is not None):
        raise ValueError("emulation requires a packed export; reference and floor use the original")
    capture_names = tuple(args.stages)
    for name in capture_names:
        (args.output / name).mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        model, policy = make_policy(args.base, args.processor, dtype, args.export)
        trace = {}
        handles = policy_hooks(model, trace)
        if STATE_RESIDUALS.keys() & set(capture_names):
            handles.extend(state_hooks(model.action_model.state_encoder, trace))
        flow = bool(FLOW_INPUTS.keys() & set(capture_names))
        if flow:
            if args.mode != "emulate":
                raise ValueError("fourth-step input capture requires packed float32 emulation")
            handles.extend(flow_hooks(model.action_model, trace))
        msat_stages = MSAT_RESIDUALS.keys() & set(capture_names)
        for i, layer in enumerate(model.action_model.model.single_blocks):
            name = f"flow.step3.single{i}"
            if name in msat_stages:
                handles.append(layer.register_forward_hook(msat_hook(name, trace)))
        blocks = model.backbone.qwen_model.model.visual.blocks
        for i, block in enumerate(blocks):
            name = f"vision.block{i}"
            if name in capture_names:
                handles.append(block.register_forward_hook(block_hook(name, trace)))
        language = model.backbone.qwen_model.model.language_model
        for i, layer in enumerate(language.layers):
            name = f"decoder.before{i}"
            if name in capture_names:
                handles.append(
                    layer.register_forward_pre_hook(decoder_hook(name, trace), with_kwargs=True)
                )
        try:
            for case in args.only_cases:
                trace.clear()
                replay(policy, args.processor, args.cases / case, trace)
                if any(trace.get(k + ".calls") != 4 for k in msat_stages):
                    raise ValueError(f"{case}: expected four visits to each selected MSAT block")
                if flow:
                    if any(trace[k + ".calls"] != 4 for k in FLOW_INPUTS):
                        raise ValueError(f"{case}: expected exactly four action-model calls")
                    mask = torch.arange(64) < 29
                    reconstructed = (trace["flow.step3.action"] + 0.25 * trace["velocity"]) * mask
                    if not torch.equal(reconstructed, trace["S5"]):
                        raise ValueError(f"{case}: fourth Euler inputs do not reproduce S5")
                extra = None
                if set(capture_names).intersection(DECODER_RESIDUALS):
                    ids = prompt_ids(args.processor, observation(args.cases / case)[2])
                    image_id = policy.collate_fn.input_planner.spec.image_token_id
                    extra = decoder_shapes(*text_positions(ids, image_id))
                validate(trace, capture_names, extra)
                with safe_open(args.canonical / case, framework="pt") as saved:
                    key = "action" if args.export else "S6"
                    if not torch.equal(saved.get_tensor(key), trace["S6"]):
                        raise ValueError(f"{case}: replay differs from the saved {key} chunk")
                for name in capture_names:
                    save_trace(args.output / name / case, {name: trace[name]})
                print(f"{case}: canonical chunk reproduced; saved {', '.join(capture_names)}")
        finally:
            for handle in handles:
                handle.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "floor", "emulate"))
    for key in ("base", "processor", "cases", "canonical", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--only-cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=(
            *SHAPES,
            *VISION_RESIDUALS,
            *DECODER_RESIDUALS,
            *FLOW_INPUTS,
            *MSAT_RESIDUALS,
            *STATE_RESIDUALS,
        ),
        required=True,
    )
    main(parser.parse_args())
