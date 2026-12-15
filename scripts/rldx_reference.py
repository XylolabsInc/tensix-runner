# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Capture GR-1 stages from upstream RLDX-1 v1.1.0, or replay the public packed weights on CUDA.

The supplied upstream checkout and backbone processor must be local. A reference run writes six
stages for each case. Full emulation writes each decoded action chunk and its stage metrics.
"""

import argparse
import copy
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from tensix_runner.models.rldx_io import (
    ACTION,
    JOINTS,
    VISION,
    PolicyExport,
    observation,
    prompt_ids,
    text_positions,
)
from tensix_runner.rldx_check import CASES, SHAPES, compare, metrics, validate


def make_policy(base, processor_dir, dtype, export_dir):
    """Build upstream's processor, planner and inference runtime at the requested compute dtype."""
    from rldx.configs.model.inference import InferenceConfig
    from rldx.configs.model.rldx import RLDXConfig
    from rldx.data.embodiment_tags import EmbodimentTag
    from rldx.model.core.processor import RLDXProcessor
    from rldx.model.core.rldx import RLDX
    from rldx.planner import BatchPlanner
    from rldx.planner.input.qwen3vl import Qwen3VLInputPlanner
    from rldx.runtime.inference import InferenceRuntime
    from rldx.serving.policy import RLDXPolicy

    tag = EmbodimentTag("general_embodiment")
    settings = InferenceConfig()
    cfg = RLDXConfig.from_dict(json.loads((base / "config.json").read_text()))
    cfg.model_name = str(processor_dir.resolve())
    cfg.load_bf16 = dtype == torch.bfloat16
    cfg = settings.model_config(cfg)
    cfgs = RLDXProcessor.load_config(base).modality_configs[tag.value]
    modalities = settings.modality_configs(cfgs, cfg)
    proc = RLDXProcessor.from_pretrained(
        base,
        rldx_config=settings.processor_config(cfg, modalities),
        modality_configs={tag.value: modalities},
    )
    proc.eval()
    model = RLDX.from_pretrained(
        base,
        config=cfg,
        inference=settings,
        torch_dtype=dtype,
        local_files_only=True,
        device_map="cuda:0",
    ).eval()
    for param in model.parameters():
        if param.is_floating_point() and param.dtype != dtype:
            param.data = param.data.to(dtype)
    if export_dir:
        ex = PolicyExport(export_dir)
        try:
            state = {k: ex.get(k) for k in ex.weight_map}
            missing, unexpected = model.load_state_dict(state, strict=False)
            if set(missing) != {"backbone.qwen_model.lm_head.weight"} or unexpected:
                raise ValueError(f"export load: missing={missing}, unexpected={unexpected}")
        finally:
            ex.close()
    planner = Qwen3VLInputPlanner(dtype=dtype, spec=model.backbone.input_spec, text_attention=False)
    runtime = InferenceRuntime(model, dtype=dtype, tensor_image_path=proc.eval_image_spec)
    policy = RLDXPolicy(
        processor=proc,
        inference=runtime,
        modality_configs=modalities,
        embodiment_tag=tag,
        collate_fn=BatchPlanner(collator=proc.collator, input_planner=planner),
        physics_keys=[],
        rtc_timing=None,
    )
    return model, policy


def vision_hooks(visual, trace):
    """Capture the residuals around motion and every feature map used by DeepStack."""

    def save(name, x):
        if name in ("S1.block1", "S1", "S2"):
            if tuple(x.shape) != (1024, 1152):
                raise ValueError(f"{name}: expected 1024 patch rows, got {tuple(x.shape)}")
            x = x.unflatten(0, (4, 256))
        trace[name] = x.detach().float().cpu().contiguous()

    def after(name):
        return lambda module, args, out: save(name, out)

    def before(name):
        return lambda module, args: save(name, args[0])

    handles = [
        visual.blocks[1].register_forward_hook(after("S1.block1")),
        visual.blocks[8].register_forward_hook(after("S1")),
        visual.blocks[10].register_forward_pre_hook(before("S2")),
        visual.merger.register_forward_hook(after("S3")),
    ]
    for i, merger in enumerate(visual.deepstack_merger_list):
        handles.append(merger.register_forward_hook(after(f"S3.deep{i}")))
    return handles


def policy_hooks(model, trace):
    """Capture all vision boundaries and the cognition rows received by the action model."""
    handles = vision_hooks(model.backbone.qwen_model.model.visual, trace)

    def cognition(module, inputs, output):
        trace["S4"] = output["backbone_features"][0].detach().cpu().contiguous()

    handles.append(model.backbone.register_forward_hook(cognition))
    return handles


def original_deep24(merger, base):
    """Load the original block 24 merger for a same-input control in float32."""
    original = copy.deepcopy(merger)
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    for name, param in original.named_parameters():
        key = VISION + "deepstack_merger_list.2." + name
        with safe_open(base / index[key], framework="pt") as source:
            param.copy_(source.get_tensor(key))
    return original


def diagnose_deep24(run, path, trace, reference, merger, original):
    """Restore just the third DeepStack feature and measure its effect at the policy output."""
    baseline = trace.copy()
    target = reference["S3.deep2"]
    result = {}

    def restore(module, inputs, output):
        clean = original(inputs[0]).detach().cpu()
        validate({"S3.deep2": clean}, ("S3.deep2",))
        result["original_merger_on_export_input"] = metrics(target, clean)["nrmse"]
        result["merger_weight_delta"] = (
            (output.cpu().double() - clean.double()).norm() / target.double().norm()
        ).item()
        return target.to(output)

    trace.clear()
    with merger.register_forward_hook(restore, prepend=True):
        run(path, trace)
    if not torch.equal(trace["S3.deep2"], target):
        raise ValueError(f"{path}: DeepStack replacement did not reach the decoder")
    for name in ("S1", "S2", "S3.deep0", "S3.deep1", "S3"):
        if not torch.equal(trace[name], baseline[name]):
            raise ValueError(f"{path}: restoring block 24 also changed {name}")
    for name in ("S4", "S5", "S6"):
        denom = reference[name].double().norm()
        result[name] = {
            "restored_nrmse": metrics(reference[name], trace[name])["nrmse"],
            "tap_delta": ((trace[name].double() - baseline[name].double()).norm() / denom).item(),
        }
    return result


def check_action_control(args, model, run, trace):
    """Repeat the original policy, then change only the weights of its action model."""
    for case in CASES:
        trace.clear()
        run(args.cases / case, trace)
        ref = load_file(args.reference / case)
        for name in SHAPES:
            if not torch.equal(trace[name], ref[name]):
                raise ValueError(f"{case}: original {name} differs from the saved reference")
    print("16 original replays exactly reproduce all saved stages", flush=True)
    ex = PolicyExport(args.export)
    try:
        model.action_model.load_state_dict(
            {k.removeprefix(ACTION): ex.get(k) for k in ex.weight_map if k.startswith(ACTION)}
        )
    finally:
        ex.close()
    results = {}
    for case in CASES:
        trace.clear()
        run(args.cases / case, trace)
        ref = load_file(args.reference / case)
        if not torch.equal(trace["S4"], ref["S4"]):
            raise ValueError(f"{case}: action-only control changed the cognition features")
        results[case] = {k: metrics(ref[k], trace[k]) for k in ("S5", "S6")}
        err = (ref["S6"].double() - trace["S6"].double()).square()
        groups = err.split([7, 6, 7, 6, 3], dim=1)
        results[case]["s6_squared_error_by_group"] = {
            k: v.sum().item() for k, v in zip(JOINTS, groups, strict=True)
        }
        print(f"{case}: action-only S6 nRMSE {results[case]['S6']['nrmse']:.8f}", flush=True)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    return 0


def replay(policy, processor_dir, path, trace):
    from rldx.model.inference_noise import noise_source

    frames, state, instruction, noise = observation(path)
    if noise is None:
        raise ValueError(f"{path}: quality checks require stored noise")
    obs = {
        "video": {"ego_view": frames.numpy()[None]},
        "state": {
            k: s.numpy().reshape(1, 1, -1)
            for k, s in zip(JOINTS, state.split([7, 6, 7, 6, 3]), strict=True)
        },
        "language": {"annotation.human.coarse_action": [[instruction]]},
    }

    def fixed(shape, dtype, device):
        if tuple(shape) != tuple(noise.shape):
            raise ValueError(f"{path}: noise shape {shape}")
        return noise.to(device=device, dtype=dtype)

    with noise_source(fixed):
        request = policy.parse(obs)
        states, batch = policy._prepare_inputs(request)
        inputs = batch["inputs"]
        ids = prompt_ids(processor_dir, instruction)
        if inputs["input_ids"].tolist() != [ids]:
            raise ValueError(f"{path}: runner and upstream prompt token IDs differ")
        positions, _ = text_positions(ids, policy.collate_fn.input_planner.spec.image_token_id)
        if not torch.equal(positions.T, inputs["position_ids"][:, 0]):
            raise ValueError(f"{path}: runner and upstream multimodal positions differ")
        print(f"{path.name}: {len(ids)} prompt token IDs and {len(positions)} positions match")
        out = policy.inference.execute(policy._inference_call(batch, None, None))
        trace["S5"] = out.action_pred[0].float().cpu()
        joints = policy._decode(out.action_pred.float(), states)
        trace["S6"] = torch.cat([torch.from_numpy(joints[k][0]) for k in JOINTS], dim=-1)
    validate(trace, SHAPES)


def vision_replay(base, processor, dtype, export, first_two):
    """Run two blocks or the complete upstream vision tower with the supplied RGB transform."""
    from rldx.configs.model.rldx import RLDXConfig
    from rldx.model.modules.backbone.modeling_qwen3_vl import Qwen3VLVisionModel
    from rldx.planner.input.tensor_image import TensorImageSpec
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

    cfg = json.loads((processor / "config.json").read_text())["vision_config"]
    image = json.loads((processor / "preprocessor_config.json").read_text())
    image = image.get("image_processor", image)
    spec = TensorImageSpec(
        cfg["patch_size"],
        cfg["temporal_patch_size"],
        cfg["spatial_merge_size"],
        image.get("rescale_factor", 1 / 255),
        tuple(image["image_mean"]),
        tuple(image["image_std"]),
    )
    if first_two:
        cfg.update(depth=2, deepstack_visual_indexes=[])
    else:
        policy = RLDXConfig.from_dict(json.loads((base / "config.json").read_text()))
        cfg.update(policy.motion.vision_config())
    cfg = Qwen3VLVisionConfig(**cfg)
    cfg._attn_implementation = "sdpa"
    visual = Qwen3VLVisionModel(cfg, image_max_area=256**2)
    if first_two:
        del visual.merger
    frequencies = visual.rotary_pos_emb.inv_freq.cuda()
    visual.to(device="cuda", dtype=dtype).eval()
    visual.rotary_pos_emb.inv_freq = frequencies
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    ex = PolicyExport(export) if export else None
    try:
        for name, param in visual.named_parameters():
            name = VISION + name
            if ex:
                param.copy_(ex.get(name))
            else:
                with safe_open(base / index[name], framework="pt") as f:
                    param.copy_(f.get_tensor(name))
    finally:
        if ex:
            ex.close()
    lookup = spec.lookup("cuda")
    grid = spec.grid(4, 256, 256)
    layout = visual.plan_vision_layout(grid)
    grid = grid.cuda()
    if not first_two:
        captured = {}
        vision_hooks(visual, captured)

        def full(path, trace):
            rgb, _, _, _ = observation(path)
            captured.clear()
            visual(
                spec.patchify(rgb.cuda(), lookup).to(dtype),
                grid,
                num_frames=4,
                vision_layout=layout,
            )
            trace.update(captured)

        return full
    pos, cos, sin, cu = visual.layout_embeddings(layout, 1024, torch.device("cuda"))

    def run(path, trace):
        rgb, _, _, _ = observation(path)
        h = visual.patch_embed(spec.patchify(rgb.cuda(), lookup).to(dtype)) + pos
        for block in visual.blocks:
            h = block(
                h, cu, position_embeddings=(cos, sin), max_seqlen=256, sequence_lengths=(256,) * 4
            )
        trace["S1.block1"] = h.unflatten(0, (4, 256)).cpu()
        validate(trace, ("S1.block1",))

    return run


def check_vision(args):
    """Compare S1 through S3 and their bf16 floor one case at a time without saving feature maps."""
    stages = [name for name in SHAPES if name.startswith(("S1", "S2", "S3"))]
    models = [
        vision_replay(args.base, args.processor, dtype, source, False)
        for dtype, source in (
            (torch.float32, None),
            (torch.float32, args.export),
            (torch.bfloat16, None),
        )
    ]
    results = {}
    for case in CASES:
        traces = []
        for run in models:
            trace = {}
            run(args.cases / case, trace)
            traces.append(trace)
        results[case], _ = compare(*traces, stages)
        print(f"{case}: {len(stages)} finite vision outputs", flush=True)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    for name in stages:
        rows = [r[name] for r in results.values()]
        print(
            f"{name}: min PCC {min(r['pcc'] for r in rows):.8f}, "
            f"max nRMSE {max(r['nrmse'] for r in rows):.8f}, "
            f"{sum(r['flag'] for r in rows)}/16 above 1.5 times the floor"
        )
    return 0


def save_trace(path, tensors):
    """Publish a case file after all its tensors have been written."""
    temp = path.with_suffix(".tmp")
    save_file(tensors, temp)
    temp.replace(path)


def main(args):
    os.environ["RLDX_ATTN_IMPL"] = "sdpa"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "vision":
        return check_vision(args)
    dtype = torch.bfloat16 if args.mode == "floor" else torch.float32
    trace, results, diagnostics = {}, {}, {}
    stages = ("S1.block1",) if args.first_two else SHAPES
    handles = []
    if args.first_two:
        run = vision_replay(args.base, args.processor, dtype, args.export, True)
    else:
        model, policy = make_policy(
            args.base, args.processor, dtype, None if args.mode == "action-control" else args.export
        )
        visual = model.backbone.qwen_model.model.visual
        if args.diagnose_deep24:
            merger = visual.deepstack_merger_list[2]
            original = original_deep24(merger, args.base)
        handles = policy_hooks(model, trace)
        if args.save_block7:
            args.save_block7.mkdir(parents=True, exist_ok=True)

            def block7(module, inputs, output):
                if tuple(output.shape) != (1024, 1152):
                    raise ValueError(f"invalid block 7 residual shape {tuple(output.shape)}")
                trace["S1.block7"] = output.detach().unflatten(0, (4, 256)).float().cpu()

            handles.append(visual.blocks[7].register_forward_hook(block7))

        def run(path, trace):
            replay(policy, args.processor, path, trace)

    passed = True
    try:
        if args.mode == "action-control":
            return check_action_control(args, model, run, trace)
        for case in CASES:
            trace.clear()
            run(args.cases / case, trace)
            if args.mode != "emulate":
                save_trace(args.output / case, trace)
                print(f"{case}: {len(trace)} finite stage outputs", flush=True)
            else:
                ref = load_file(args.reference / case)
                floor = load_file(args.floor / case)
                results[case], ok = compare(ref, trace, floor, stages)
                passed &= ok
                if not args.first_two:
                    save_trace(args.output / case, {"action": trace["S6"]})
                if args.save_block7:
                    boundary = trace["S1.block7"]
                    validate({"S1": boundary}, ("S1",))
                    save_trace(args.save_block7 / case, {"S1.block7": boundary})
                if args.diagnose_deep24:
                    diagnostics[case] = diagnose_deep24(
                        run, args.cases / case, trace, ref, merger, original
                    )
                last = "S1.block1" if args.first_two else "S6"
                print(f"{case}: {last} {results[case][last]} pass={ok}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    if results:
        (args.output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
        if diagnostics:
            (args.output / "deep24.json").write_text(
                json.dumps(diagnostics, indent=2, allow_nan=False)
            )
        last = "S1.block1" if args.first_two else "S6"
        all_chunks = [r[last] for r in results.values()]
        print(
            f"16 cases {last}: max nMSE {max(r['nmse'] for r in all_chunks):.8f}, "
            f"min cosine {min(r['cosine'] for r in all_chunks):.8f}, "
            f"max nRMSE {max(r['nrmse'] for r in all_chunks):.8f}, pass={passed}"
        )
    return 0 if passed else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("reference", "floor", "emulate", "vision", "action-control"))
    p.add_argument(
        "--first-two", action="store_true", help="validate only the first two vision blocks"
    )
    p.add_argument(
        "--diagnose-deep24", action="store_true", help="replay with the reference block 24 tap"
    )
    p.add_argument("--save-block7", type=Path, help="save the input to simulator blocks 8 and 9")
    for key in ("base", "processor", "cases", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("export", "reference", "floor"):
        p.add_argument("--" + key, type=Path)
    a = p.parse_args()
    if a.mode == "emulate" and not all((a.export, a.reference, a.floor)):
        p.error("emulate requires --export, --reference and --floor")
    if a.mode == "vision" and (not a.export or a.first_two):
        p.error("vision requires --export and checks all vision blocks")
    if a.mode == "action-control" and (not a.export or not a.reference or a.first_two):
        p.error("action-control requires --export and --reference for the full policy")
    if a.mode in ("reference", "floor") and a.export:
        p.error("reference and floor use the original checkpoint")
    if (a.diagnose_deep24 or a.save_block7) and (a.mode != "emulate" or a.first_two):
        p.error("--diagnose-deep24 and --save-block7 require full emulation")
    raise SystemExit(main(a))
