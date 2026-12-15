# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Capture a pinned CPU BF16 Ming-Image-0.2-Design text-to-image run as safetensors.

Runs the upstream code (inclusionAI/Ming-Image, `--code-dir`) on the original checkpoint with the
Philox latent the runner draws, and records the conditioning model's block outputs and router
ids, the connector and projections, the DiT blocks of the first forward, every velocity and
Euler latent, the VAE stages and the RGBA bytes.
"""

import argparse
import json
import platform
import sys
import time
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from tools.zimage.oracles import normal_stream

MODEL_ID = "inclusionAI/Ming-Image-0.2-Design"
REVISION = "0d203f806e99f4979d26ea3d19f60a7bd4f2292b"
CODE_REVISION = "041945f5c36d20cbf0fc6debc0a810a747e19644"
PROMPT = 'A minimal poster with the word "Tensix" in bold white letters on a blue background'
SEED = 42


def _rows(out):
    """The first batch item of a module output that may be a tuple."""
    return (out[0] if isinstance(out, tuple) else out)[0]


def _system_text(processor, prompt):
    messages = [{"role": "HUMAN", "content": [{"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True)


def reduce(model, depth, dit_depth):
    """reduce_bundle.py's reduction: the first blocks of every stack."""
    from torch import nn

    llm = model.model.model
    llm.layers = nn.ModuleList(llm.layers[:depth])
    model.model.config.num_hidden_layers = llm.config.num_hidden_layers = depth
    connector = model.connector.model
    connector.layers = nn.ModuleList(connector.layers[:depth])
    model.connector.config.num_hidden_layers = depth
    dit = model.diffusion_loss.train_model.transformer
    for name in ("layers", "noise_refiner", "context_refiner"):
        setattr(dit, name, nn.ModuleList(getattr(dit, name)[:dit_depth]))
    model.selected_hidden_states_layers = [
        min(n, depth) for n in model.selected_hidden_states_layers
    ]


def run(
    model_dir,
    code_dir,
    output_dir,
    steps,
    size,
    threads,
    prompt,
    dit_layers,
    depth=None,
    dit_depth=1,
):
    sys.path.insert(0, str(code_dir))
    from modeling_bailingmm2 import BailingMM2NativeForConditionalGeneration
    from processing_bailingmm2 import load_bailingmm2_processor
    from tokenizers import Tokenizer

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    start = time.monotonic()
    processor = load_bailingmm2_processor(Path(model_dir) / "mllm")
    model = BailingMM2NativeForConditionalGeneration.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        load_image_gen=True,
        image_gen_device="cpu",
    )
    model.eval()
    if depth is not None:
        reduce(model, depth, dit_depth)
    loaded = time.monotonic()

    text = _system_text(processor, prompt)
    inputs = processor(text=[text], return_tensors="pt", image_gen_highres=1024)
    fast = Tokenizer.from_file(str(Path(model_dir) / "mllm" / "tokenizer.json"))
    fast_ids = fast.encode(text, add_special_tokens=False).ids
    tensors, notes = {}, {"fast_tokenizer_matches": fast_ids == inputs.input_ids[0].tolist()}

    def save(name, value):
        if name in tensors:
            raise ValueError(f"recorded twice: {name}")
        tensors[name] = value.detach().cpu().contiguous().clone()

    llm = model.model.model
    step = -1
    with ExitStack() as hooks:

        def after(module, fn):
            hooks.callback(module.register_forward_hook(fn).remove)

        def before(module, fn, **kw):
            hooks.callback(module.register_forward_pre_hook(fn, **kw).remove)

        def llm_input(_m, _args, kwargs):
            save("text.ids", kwargs["input_ids"][0])
            save("mllm.embedding", kwargs["inputs_embeds"][0])
            save("mllm.image_mask", kwargs["image_mask"][0, :, 0])

        before(llm, llm_input, with_kwargs=True)

        def positions(_m, args):
            save("mllm.positions", args[1][:, 0])

        before(llm.rotary_emb, positions)
        for i, layer in enumerate(llm.layers):

            def block(_m, _a, out, i=i):
                save(f"mllm.block.{i:02d}", _rows(out))

            after(layer, block)

            def moe(_m, args, out, i=i):
                save(f"mllm.moe_input.{i:02d}", args[0][0])
                save(f"mllm.moe_output.{i:02d}", out[0][0])
                save(f"mllm.router_ids.{i:02d}", out[1][1][0].sort(dim=-1).values)

            if i >= model.config.llm_config.first_k_dense_replace:
                after(layer.mlp, moe)
        after(llm.norm, lambda _m, _a, out: save("mllm.final", out[0]))
        after(model.proj_in, lambda _m, _a, out: save("connector.input", out[0]))
        for i, layer in enumerate(model.connector.model.layers):
            after(layer, lambda _m, _a, out, i=i: save(f"connector.block.{i:02d}", _rows(out)))
        after(model.connector.model.norm, lambda _m, _a, out: save("connector.final", out[0]))
        after(model.proj_out, lambda _m, _a, out: save("condition.caption", out[0]))
        after(model.proj_directvlm, lambda _m, _a, out: save("condition.direct", out[0]))
        caption, direct = model.get_condition_embeds_for_image_gen(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            image_embeds=None,
            position_ids=None,
            use_cache=False,
            image_grid_thw=None,
            llm_hidden_states=None,
        )
    conditioned = time.monotonic()

    gen = model.diffusion_loss
    dit = gen.train_model.transformer
    latent = normal_stream(SEED, 16 * (size // 8) ** 2).reshape(1, 16, size // 8, size // 8)
    save("initial_latent", latent)

    def key(name):
        return f"step.{step:02d}.{name}"

    with ExitStack() as hooks:

        def after(module, fn):
            hooks.callback(module.register_forward_hook(fn).remove)

        def dit_input(_m, args, kwargs):
            nonlocal step
            step += 1
            save(key("input"), torch.stack(kwargs["x"]))
            save(key("tau"), kwargs["t"])

        hooks.callback(dit.register_forward_pre_hook(dit_input, with_kwargs=True).remove)

        def block(name):
            def record(_m, args, out):
                if step == 0:
                    save(f"dit.{name}.input", args[0][0])
                    save(f"dit.{name}.mask", args[1][0])
                    save(f"dit.{name}.output", out[0])
                    if name in ("noise_refiner.0", "context_refiner.0", "layers.0"):
                        save(f"dit.{name}.rope", torch.view_as_real(args[2][0]))

            return record

        for group in ("noise_refiner", "context_refiner"):
            for i, layer in enumerate(getattr(dit, group)):
                after(layer, block(f"{group}.{i}"))
        for i, layer in enumerate(dit.layers):
            if i < dit_layers or i == len(dit.layers) - 1:
                after(layer, block(f"layers.{i}"))
        after(dit, lambda _m, _a, out: save(key("velocity"), torch.stack(out[0])[:, :, 0]))
        decoder = gen.vae.decoder

        def stem(_m, args, out):
            save("vae.input", args[0])
            save("vae.stem", out)

        after(decoder.conv_in, stem)
        after(decoder.mid_block, lambda _m, _a, out: save("vae.middle", out))
        for i, up in enumerate(decoder.up_blocks):
            after(up, lambda _m, _a, out, i=i: save(f"vae.up{i}", out))
        after(decoder, lambda _m, _a, out: save("vae.output", out))

        def step_end(_pipe, i, _t, payload):
            save(f"step.{i:02d}.euler_latent", payload["latents"])
            return {}

        images = gen.pipelines(
            prompt_embeds=list(caption.unbind(0)),
            negative_prompt_embeds=[c * 0 for c in caption.unbind(0)],
            prompt_embeds_2=list(direct.unbind(0)),
            negative_prompt_embeds_2=[d * 0 for d in direct.unbind(0)],
            guidance_scale=1.0,
            num_inference_steps=steps,
            height=size,
            width=size,
            latents=latent,
            device=gen.device,
            sample_mode=gen.vae_sample_mode,
            callback_on_step_end=step_end,
            output_type="pil",
        ).images
    image = images[0]
    rgba = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy())
    save("rgba", rgba)
    finished = time.monotonic()

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    save_file(tensors, out / "tensors.safetensors")
    image.save(out / "image.png")
    metadata = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "code_revision": CODE_REVISION,
        "prompt": prompt,
        "templated": text,
        "seed": SEED,
        "steps": steps,
        "size": size,
        "image_mode": image.mode,
        "dit_layers_recorded": dit_layers,
        "reduced_depth": None if depth is None else {"conditioning": depth, "dit": dit_depth},
        "versions": {
            name: version(name) for name in ("torch", "transformers", "diffusers", "tokenizers")
        },
        "python": platform.python_version(),
        "threads": threads,
        "seconds": {
            "load": loaded - start,
            "condition": conditioned - loaded,
            "generate": finished - conditioned,
        },
        **notes,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(f"saved {len(tensors)} tensors to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--code-dir", type=Path, required=True, help="Ming-Image repository")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--dit-layers", type=int, default=30, help="joint blocks to record")
    parser.add_argument("--reduce", type=int, help="conditioning and connector blocks kept")
    parser.add_argument("--reduce-dit", type=int, default=1, help="blocks kept per DiT stack")
    a = parser.parse_args()
    run(
        a.model_dir,
        a.code_dir,
        a.output_dir,
        a.steps,
        a.size,
        a.threads,
        a.prompt,
        a.dit_layers,
        a.reduce,
        a.reduce_dit,
    )


if __name__ == "__main__":
    main()
