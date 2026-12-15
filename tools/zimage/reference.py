# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Capture a pinned, CPU BF16 Z-Image-Turbo pipeline run as safetensors."""

import argparse
import json
import math
import platform
import time
from collections import Counter
from contextlib import ExitStack
from importlib.metadata import version
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import save_file

from .oracles import (
    euler,
    normal_stream,
    pad_projected_rows,
    patchify,
    positions,
    rotary_rows,
    rotary_tables,
    schedule,
    unpatchify,
)

MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"
REVISION = "f332072aa78be7aecdf3ee76d5c247082da564a6"
DIFFUSERS_VERSION = "0.36.0"
TRANSFORMERS_VERSION = "4.57.1"
PROMPT = "a red cube on a table"
WIDTH = HEIGHT = 256
SEED = 42
ENCODER_LIMIT = 512


def capture(pipe, latent, steps):
    dit, text, decoder = pipe.transformer, pipe.text_encoder, pipe.vae.decoder
    template = pipe.tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    ids = pipe.tokenizer(template, truncation=False).input_ids
    if not 1 <= len(ids) <= ENCODER_LIMIT:
        raise ValueError(f"templated prompt has {len(ids)} positions, limit {ENCODER_LIMIT}")

    tensors = {}
    step = -1

    def save(name, value):
        if name in tensors:
            raise ValueError(f"fixture tensor recorded twice: {name}")
        # The projection outputs are overwritten in place by Diffusers' learned padding.
        tensors[name] = value.detach().cpu().clone(memory_format=torch.contiguous_format)

    def key(name):
        return f"step.{step:02d}.{name}"

    def text_input(_module, _args, kwargs):
        mask = kwargs["attention_mask"].bool()
        save("text.padded_ids", kwargs["input_ids"])
        save("text.attention_mask", mask)
        save("text.ids", kwargs["input_ids"][0, mask[0]])

    def valid_rows(value):
        return value[0, tensors["text.attention_mask"][0]]

    def dit_input(_module, args):
        nonlocal step
        step += 1
        save(key("input"), torch.stack(args[0]))
        save(key("tau"), args[1])
        torch.testing.assert_close(args[2][0], tensors["text.caption"], rtol=0, atol=0)

    def step_end(_pipe, i, _timestep, payload):
        assert i == step
        save(key("euler_latent"), payload["latents"])
        print(f"Captured upstream forward {i + 1}/{steps}", flush=True)
        return {}

    save("initial_latent", latent)
    save("layout.image_pad", dit.x_pad_token)
    save("layout.caption_pad", dit.cap_pad_token)
    with ExitStack() as hooks:

        def before(module, fn, *, with_kwargs=False):
            hooks.callback(module.register_forward_pre_hook(fn, with_kwargs=with_kwargs).remove)

        def after(module, name, *, per_step=False, select=None):
            def record(_module, _args, value):
                save(key(name) if per_step else name, value if select is None else select(value))

            hooks.callback(module.register_forward_hook(record).remove)

        def block_input(name):
            def record(_module, args):
                rows, mask, phases = args[:3]
                save(key(name + "_input"), rows)
                save(key(name + "_mask"), mask)
                if step == 0:
                    save("layout." + name + "_rope", torch.view_as_real(phases))

            return record

        before(text, text_input, with_kwargs=True)
        after(text.embed_tokens, "text.embedding", select=valid_rows)
        for i, layer in enumerate(text.layers[:-1]):
            after(layer, f"text.block.{i:02d}", select=valid_rows)
        after(text, "text.caption", select=lambda output: valid_rows(output.hidden_states[-2]))

        before(dit, dit_input)
        patch_projector = dit.all_x_embedder["2-1"]
        before(patch_projector, lambda _, args: save(key("patch_rows"), args[0]))
        after(patch_projector, "patch_projection_raw", per_step=True)
        after(dit.cap_embedder, "caption_projection_raw", per_step=True)
        after(dit.t_embedder, "time_embedding", per_step=True)
        for name, layers in (
            ("image", dit.noise_refiner),
            ("caption", dit.context_refiner),
            ("joint", dit.layers),
        ):
            before(layers[0], block_input(name))
            for i, layer in enumerate(layers):
                after(layer, f"{name}.block.{i:02d}", per_step=True)
        after(dit.all_final_layer["2-1"], "final_rows", per_step=True)
        after(dit, "velocity", per_step=True, select=lambda out: torch.stack(out[0]).squeeze(2))

        before(decoder, lambda _, args: save("vae.input", args[0]))
        after(decoder.mid_block, "vae.middle")
        for i, block in enumerate(decoder.up_blocks):
            for j, resnet in enumerate(block.resnets):
                after(resnet, f"vae.up.{i}.resnet.{j}")
            for j, upsampler in enumerate(block.upsamplers or ()):
                after(upsampler, f"vae.up.{i}.upsample.{j}")
            after(block, f"vae.up.{i}")
        after(decoder, "vae.decoder_rgb")

        image = pipe(
            prompt=PROMPT,
            height=HEIGHT,
            width=WIDTH,
            latents=latent,
            num_inference_steps=steps,
            guidance_scale=0.0,
            max_sequence_length=ENCODER_LIMIT,
            callback_on_step_end=step_end,
            output_type="pil",
        ).images[0]
    assert step + 1 == steps and image.mode == "RGB"
    assert tensors["text.ids"].tolist() == ids
    save("rgb", torch.from_numpy(np.array(image)))
    save("schedule.sigmas", pipe.scheduler.sigmas)
    save("schedule.timesteps", pipe.scheduler.timesteps)
    return tensors


def verify_boundaries(pipe, tensors, steps):
    def exact(actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    dit = pipe.transformer
    caption = tensors["text.caption"]
    exact(caption, tensors["text.block.34"])
    first_input = tensors["step.00.input"][0]
    _, _, _, image_ids, caption_ids, image_pad, caption_pad = dit.patchify_and_embed(
        [first_input], [caption], 2, 1
    )
    tensors["layout.image_ids"] = image_ids[0]
    tensors["layout.caption_ids"] = caption_ids[0]
    tensors["layout.image_inner_pad"] = image_pad[0]
    tensors["layout.caption_inner_pad"] = caption_pad[0]
    _, f, h, w = first_input.shape
    expected_image, expected_caption = positions(len(caption), (f, h // 2, w // 2))
    exact(image_ids[0], expected_image)
    exact(caption_ids[0], expected_caption)
    tables = rotary_tables()
    for name, ids in (
        ("image", expected_image),
        ("caption", expected_caption),
        ("joint", torch.cat((expected_image, expected_caption))),
    ):
        exact(tensors[f"layout.{name}_rope"][0], rotary_rows(ids, tables))

    sigma = tensors["schedule.sigmas"]
    expected_sigma, expected_tau = schedule(steps)
    assert sigma.shape == (steps + 1,) and sigma[-2:].tolist() == [0.0, 0.0]
    torch.testing.assert_close(sigma[:-1], expected_sigma, rtol=0, atol=2e-7)
    previous = tensors["initial_latent"]
    for i in range(steps):
        prefix = f"step.{i:02d}."
        get = tensors.__getitem__
        image, context = get(prefix + "image_input"), get(prefix + "caption_input")
        exact(
            image[0],
            pad_projected_rows(
                get(prefix + "patch_projection_raw")[~image_pad[0]], tensors["layout.image_pad"]
            ),
        )
        exact(
            context[0],
            pad_projected_rows(
                get(prefix + "caption_projection_raw")[~caption_pad[0]],
                tensors["layout.caption_pad"],
            ),
        )
        exact(
            get(prefix + "joint_input"),
            torch.cat((get(prefix + "image.block.01"), get(prefix + "caption.block.01")), dim=1),
        )
        for modality in ("image", "caption", "joint"):
            assert get(prefix + modality + "_mask").all()

        model_input = get(prefix + "input")
        exact(model_input, previous.bfloat16().unsqueeze(2))
        exact(get(prefix + "patch_rows")[~image_pad[0]], patchify(model_input[0]))
        torch.testing.assert_close(get(prefix + "tau"), expected_tau[i : i + 1], rtol=0, atol=2e-7)
        velocity = get(prefix + "velocity")
        exact(velocity[0], unpatchify(get(prefix + "final_rows")[0], first_input.shape).squeeze(1))
        actual = get(prefix + "euler_latent")
        exact(actual, euler(previous, velocity, sigma[i], sigma[i + 1]))
        previous = actual
    exact(previous, tensors[f"step.{steps - 2:02d}.euler_latent"])
    exact(
        tensors["vae.input"],
        previous.bfloat16() / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor,
    )
    rgb = (tensors["vae.decoder_rgb"] / 2 + 0.5).clamp(0, 1).float()
    exact(tensors["rgb"], (rgb[0].permute(1, 2, 0) * 255).round().to(torch.uint8))
    for name, tensor in tensors.items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"nonfinite values in {name}")


def parameter_inventory(*modules):
    counts = Counter()
    for tensor in chain.from_iterable(module.parameters() for module in modules):
        counts[str(tensor.dtype).removeprefix("torch.")] += tensor.numel()
    return dict(counts)


@torch.inference_mode()
def run(model_dir, output_dir, steps, threads):
    from diffusers import ZImagePipeline

    if not model_dir.is_dir():
        raise ValueError("model-dir must be the verified local checkpoint directory")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if version("diffusers") != DIFFUSERS_VERSION or version("transformers") != TRANSFORMERS_VERSION:
        raise RuntimeError("use the pinned Diffusers and Transformers reference environment")
    if torch.version.cuda is not None:
        raise RuntimeError("use a CPU-only PyTorch build")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

    start = time.monotonic()
    pipe = ZImagePipeline.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
        low_cpu_mem_usage=True,
    ).to("cpu")
    pipe.set_progress_bar_config(disable=True)
    for module in (pipe.text_encoder, pipe.transformer, pipe.vae):
        module.eval()
    loaded = time.monotonic()
    print(f"Loaded CPU BF16 pipeline in {loaded - start:.2f} s", flush=True)

    shape = (1, 16, HEIGHT // pipe.vae_scale_factor, WIDTH // pipe.vae_scale_factor)
    latent = normal_stream(SEED, math.prod(shape)).reshape(shape)
    tensors = capture(pipe, latent, steps)
    decoded = time.monotonic()
    verify_boundaries(pipe, tensors, steps)
    text = pipe.text_encoder
    metadata = {
        "fixture_schema_version": 1,
        "checkpoint": {"repo_id": MODEL_ID, "revision": REVISION},
        "versions": {
            name: version(name)
            for name in ("diffusers", "transformers", "torch", "accelerate", "numpy", "safetensors")
        },
        "python": platform.python_version(),
        "device": "cpu",
        "threads": threads,
        "prompt": PROMPT,
        "prompt_ids": tensors["text.ids"].tolist(),
        "width": WIDTH,
        "height": HEIGHT,
        "seed": SEED,
        "guidance_scale": 0.0,
        "requested_steps": steps,
        "upstream_forwards": steps,
        "effective_updates": steps - 1,
        "sigma": tensors["schedule.sigmas"].tolist(),
        "tau": [tensors[f"step.{i:02d}.tau"].item() for i in range(steps)],
        "parameters_by_dtype": {
            "text_encoder": parameter_inventory(text),
            "active_text_encoder": parameter_inventory(text.embed_tokens, *text.layers[:35]),
            "transformer": parameter_inventory(pipe.transformer),
            "vae": parameter_inventory(pipe.vae),
            "vae_decoder": parameter_inventory(pipe.vae.decoder),
        },
        "vae": {
            "spatial_factor": pipe.vae_scale_factor,
            "scaling_factor": pipe.vae.config.scaling_factor,
            "shift_factor": pipe.vae.config.shift_factor,
            "force_upcast": pipe.vae.config.force_upcast,
        },
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        case = Path(temp) / "case"
        case.mkdir()
        save_file(tensors, case / "tensors.safetensors")
        metadata["seconds"] = {
            "load": loaded - start,
            "pipeline": decoded - loaded,
            "total": time.monotonic() - start,
        }
        (case / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        case.rename(output_dir)
    print(f"Saved {len(tensors)} tensors in {metadata['seconds']['total']:.2f} s total", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=(2, 9), required=True)
    parser.add_argument(
        "--threads", type=int, choices=range(1, 9), default=3, help="PyTorch intra-op threads"
    )
    args = parser.parse_args()
    run(args.model_dir, args.output_dir, args.steps, args.threads)


if __name__ == "__main__":
    main()
