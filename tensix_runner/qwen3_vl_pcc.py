# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare Qwen3-VL's image encoder, splice and decoder with a float32 transformers prefill
and teacher-forced decode. Readbacks and reference hooks are confined to this check."""

import math
from contextlib import ExitStack

import torch

from . import kernels, pcc
from .cli import _check_layers, ints
from .export import Export
from .models import load
from .models.qwen3_vl import splice
from .qwen3_vl_input import image_prompt


def _rows(t):
    return t.detach().reshape(-1, t.shape[-1]).clone()


def reference(export, tokens, image, layers, decode, *, truncated=False):
    """Record full tower outputs, decoder inputs before norms, block outputs and greedy choices."""
    if export.model_type in ("qwen3_vl", "qwen3_vl_text"):
        model = pcc._hf_model(export).eval()
    else:
        model = pcc._hf_model(
            export, layers=layers if truncated and layers else None, multimodal=True
        ).eval()
    vision = model.model.visual
    blocks = model.model.language_model.layers
    stages, inputs, outputs, logits = {}, {}, {}, []

    def watch(module, dest, key, *, before=False):
        if before:

            def hook(mod, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                dest[key] = _rows(x)

            return module.register_forward_pre_hook(hook, with_kwargs=True)

        def hook(mod, args, out):
            dest[key] = _rows(out[0] if isinstance(out, tuple) else out)

        return module.register_forward_hook(hook)

    # Block 0's input checks the splice. A following block sees the DeepStack addition.
    deepstack = getattr(vision, "deepstack_merger_list", ())
    read_inputs = {0, *layers, *(i + 1 for i in layers if i < len(deepstack))}
    steps = []
    with ExitStack() as stack, torch.inference_mode():

        def record(*args, **kwargs):
            stack.callback(watch(*args, **kwargs).remove)

        record(vision.patch_embed, stages, "patch projection")
        record(vision.blocks[0], stages, "positioned patches", before=True)
        for i, block in enumerate(vision.blocks):
            record(block, stages, f"vision block {i}")
        for i, merger in enumerate(deepstack):
            record(merger, stages, f"tap {i}")
        record(vision.merger, stages, "final merger")
        tail = getattr(model.model.language_model, "norm", None) or getattr(
            model.model.language_model, "hyper_connection_mixer", None
        )
        for i in read_inputs:
            next_block = blocks[i] if i < len(blocks) else tail
            record(next_block, inputs, i, before=True)
        for i in layers:
            record(blocks[i], outputs, i)
        ids = torch.tensor([tokens])
        extra = {
            "pixel_values": image.pixels.float(),
            "image_grid_thw": torch.tensor([image.grid]),
            "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": torch.tensor([image.token_types(len(tokens))]),
        }
        for _ in range(decode + 1):
            result = model(input_ids=ids, logits_to_keep=1, use_cache=True, **extra)
            logits.append(result.logits[0, -1].detach().clone())
            steps.append((dict(inputs), dict(outputs)))
            ids = logits[-1].argmax().reshape(1, 1)
            cache = getattr(result, "cache", None)
            extra = (
                {"cache": cache}
                if cache is not None
                else {"past_key_values": result.past_key_values}
            )
    splice_ref = steps[0][0][0]
    text_dim = export.text_config["hidden_size"]
    if splice_ref.shape[-1] != text_dim and splice_ref.shape[-1] % text_dim == 0:
        splice_ref = splice_ref[:, :text_dim]
    stages["text splice"] = splice_ref
    return stages, steps, logits


def check_image(model, tokens, image, layers, decode, greedy, log):
    """Compare tower outputs and selected decoder layers on reference inputs."""
    import ttnn

    truncated = not greedy and (
        getattr(model.export, "is_qwen35_moe", False)
        or getattr(model.export, "is_qwen4_moe", False)
    )
    ref_kw = {"truncated": True} if truncated else {}
    stages, steps, logits = reference(
        model.export, tokens, image, layers, max(decode, greedy - 1), **ref_kw
    )
    length = len(tokens)
    mask = torch.tensor(image.token_types(length), dtype=torch.bool)
    scores = {}

    def compare(label, got, want):
        scores[label] = pcc.pcc(got, want)
        diff = float((got - want).abs().max())
        log(f"{label}: pcc {scores[label]:.6f}, max diff {diff:.4g}")

    def actual(tt, n):
        value = ttnn.to_torch(tt)
        return value.reshape(-1, value.shape[-1])[:n].float()

    def split(label, got, want):
        for name, rows in (("image", mask), ("text", ~mask)):
            compare(f"{label} {name} rows", got[rows], want[rows])

    def check_text_rows(label, got, original):
        a = got[~mask].bfloat16().view(torch.int16)
        b = original[~mask].bfloat16().view(torch.int16)
        if not torch.equal(a, b):
            raise ValueError(f"{label} changed text or delimiter rows")

    def observe(label, tt):
        want = stages.pop(label)
        got = actual(tt, len(want))
        if label == "text splice":
            check_text_rows(label, got, want)
            split(label, got, want)
        else:
            compare(label, got, want)

    x, taps, rotary, delta = model.image_inputs(tokens, image, observe)
    if stages:
        raise ValueError(f"missing device comparisons for {sorted(stages)}")
    model.delta = delta
    want_tokens = [int(row.argmax()) for row in logits]
    for i in layers:
        inp, out = steps[0]
        inp_dev = pcc.to_device(model.device, inp[i])
        if hasattr(model, "check_image_prefill"):
            got = model.check_image_prefill(i, inp_dev, rotary, tokens)
        else:
            got = model.layers[i].prefill(inp_dev, *rotary)
        before = actual(got, length)
        split(f"layer {i} prefill", before, out[i])
        if i < len(taps):
            joined = splice(got, taps[i], image.start, add=True)
            after = actual(joined, length)
            check_text_rows(f"DeepStack {i}", after, before)
            split(f"layer {i} after DeepStack", after, inp[i + 1])
        for j in range(decode):
            inp, out = steps[j + 1]
            row = pcc.to_device(model.device, inp[i], logical=1)
            got = model.check_decode(i, row, want_tokens[j], length + j)
            compare(f"layer {i} decode at {length + j}", actual(got, 1), out[i])
    wrong = []
    if greedy:
        picks = [model.finish_image_prefill(tokens, image, x, taps, rotary, delta)]
        for j in range(greedy - 1):
            picks.append(model.decode(want_tokens[j], length + j))
        same, ties, wrong = pcc.compare_greedy(picks, want_tokens[:greedy], logits[:greedy])
        log(
            f"greedy: {same} equal, {len(ties)} ties within bf16 {ties}, "
            f"{len(wrong)} other differences {wrong}"
        )
    return scores, wrong


def image_pcc(args):
    """Size the cache from the expanded prompt, keeping its entire delimited image in any prefix."""
    from .device import info, open_device

    with ExitStack() as stack:
        export = Export(args.export)
        stack.callback(export.close)
        try:
            tokens, image = image_prompt(export, "Describe this image.", args.image)
        except ValueError as err:
            if "no chat template" not in str(err):
                raise
            tokens, image = image_prompt(
                export,
                "<|vision_start|><|image_pad|><|vision_end|>Describe this image.",
                args.image,
                raw=True,
            )
        if args.prefill is not None:
            if args.prefill > len(tokens) or args.prefill <= image.start + image.count:
                raise ValueError(
                    "--prefill must include the complete image wrapper and fit the prompt"
                )
            tokens = tokens[: args.prefill]
        image.validate(export.config, tokens)
        layers = sorted(ints(args.layers)) if args.layers else []
        if args.layers is not None:
            _check_layers(export, layers)
        needed = len(tokens) + max(args.decode, args.greedy - 1)
        max_seq = args.max_seq
        if max_seq is None:
            max_seq = -(-needed // 32) * 32
        elif max_seq < needed or max_seq % 32:
            raise SystemExit(f"--max-seq {max_seq} must be a multiple of 32 and at least {needed}")
        import ttnn

        device = open_device(args.device_id)
        stack.callback(ttnn.close_device, device)
        mode = "dense reader" if kernels.enabled() else "stock"
        print(f"device: {info(device)}, {mode}", flush=True)
        model = load(
            export,
            device,
            max_seq=max_seq,
            layers=None if args.greedy else layers,
            head=bool(args.greedy),
        )
        scores, wrong = check_image(
            model,
            tokens,
            image,
            layers,
            args.decode,
            args.greedy,
            lambda line: print(line, flush=True),
        )
    bar = max(0.99, args.bar)
    below = [name for name, score in scores.items() if not math.isfinite(score) or score < bar]
    print(f"{len(below)} below the bar {bar}" + (f": {below}" if below else ""))
    return int(bool(below or wrong))
