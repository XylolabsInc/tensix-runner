# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Record Granite Speech's transformers forward pass in float32 on the CPU, for the device checks.

Run in a Python with transformers and torchaudio (`TENSIX_SPEECH_ORACLE_PYTHON`). The weights are
the export's own values, promoted to float32. The safetensors trace on stdout holds the export's
fingerprint, the processor's prompt ids and features, each Conformer block's input and output, the
halfway CTC branch, each Q-Former layer's inputs and output, the projector's input and output, each
selected decoder layer's rows for the prefill and every decode step, and the greedy ids.
"""

import argparse
import inspect
import math
import sys
from contextlib import ExitStack, redirect_stdout

import torch
from safetensors.torch import save

from .export import Export


def _state_name(key, weight_map):
    """The export's tensor for a transformers 5 state key (the upstream names nest differently)."""
    candidates = [key]
    if key.startswith("model.language_model."):
        candidates.append("language_model.model." + key.removeprefix("model.language_model."))
    elif key.startswith("model."):
        candidates.append(key.removeprefix("model."))
    if key == "lm_head.weight":
        candidates.append("language_model.lm_head.weight")
    hits = [c for c in candidates if c in weight_map]
    return hits[0] if len(hits) == 1 else None


def _cut(name, stored, shape):
    """A stored tensor as the module's parameter: a squeezed kernel axis restored, or the zero
    rows and columns an export padded to whole tiles removed."""
    if stored.numel() == math.prod(shape):
        return stored.reshape(shape)
    if stored.ndim != len(shape) or any(s < t for s, t in zip(stored.shape, shape, strict=True)):
        raise ValueError(f"{name}: stored {tuple(stored.shape)} does not hold {tuple(shape)}")
    region = tuple(slice(0, t) for t in shape)
    rest = stored.clone()
    rest[region] = 0
    if rest.any():
        raise ValueError(f"{name}: padding is not zero")
    return stored[region]


def reference_model(ex):
    from transformers import AutoConfig, GraniteSpeechForConditionalGeneration

    config = AutoConfig.from_pretrained(str(ex.root), local_files_only=True)
    config._attn_implementation = "sdpa"
    model = GraniteSpeechForConditionalGeneration(config).float().eval()
    missing = []
    with torch.no_grad():
        for key, target in model.state_dict().items():
            name = _state_name(key, ex.weight_map)
            if name is None:
                if key.endswith("num_batches_tracked"):
                    continue
                missing.append(key)
                continue
            target.copy_(_cut(name, ex.get(name), target.shape).to(target.dtype))
    if missing:
        raise ValueError(f"export lacks {missing[:8]}")
    return model


def samples(path):
    """The device's input: resampled 16 kHz samples averaged over channels, as float32 [1, n]."""
    from .models.granite_speech import RATE
    from .whisper_audio import read_wav, resample

    values, rate = read_wav(path)
    mono = resample(values, rate).mean(1)
    if len(mono) <= RATE // 100:
        raise ValueError(f"{path}: too few samples")
    return torch.from_numpy(mono).float().reshape(1, -1)


@torch.inference_mode()
def capture(ex, wav, llm_layers, decode, greedy, prompt):
    from transformers import AutoProcessor

    from .generate import tokenizer
    from .models.granite_speech import AUDIO_TOKEN, prompt_ids

    model = reference_model(ex)
    processor = AutoProcessor.from_pretrained(str(ex.root), local_files_only=True)
    chat = [{"role": "user", "content": AUDIO_TOKEN + prompt}]
    text = processor.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    audio = samples(wav)
    inputs = processor(text, audio, device="cpu", return_tensors="pt")
    # transformers 5's GPT2Tokenizer replaces tokenizer.json's pre-tokenizer with GPT-2's regex,
    # which splits ".\n"; the runner and this reference both use tokenizer.json's own ids.
    processor_ids = inputs["input_ids"][0].to(torch.int64)
    count = int((processor_ids == model.config.audio_token_id).sum())
    ids, _ = prompt_ids(ex, tokenizer(ex), count, prompt)
    inputs["input_ids"] = torch.tensor([ids])
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    record = {
        "export_sha256": fingerprint_one(ex),
        "prompt_ids": inputs["input_ids"][0].to(torch.int64),
        "processor_ids": processor_ids,
        "samples": audio[0],
        "features": inputs["input_features"][0].float(),
    }
    inner = model.model
    blocks = inner.encoder.layers
    qformer = inner.projector.qformer.encoder.layer
    lm = inner.language_model.layers
    lm_steps = {i: [] for i in llm_layers}

    def block_hook(i):
        def save_rows(module, args, result):
            record[f"enc.{i}.in"] = args[0][0].float().clone()
            record[f"enc.{i}.out"] = result[0].float().clone()

        return save_rows

    def qformer_hook(i):
        def save_rows(module, args, kwargs, result):
            bound = inspect.signature(module.forward).bind(*args, **kwargs).arguments
            record[f"q.{i}.in"] = bound["hidden_states"].float().clone()
            record[f"q.{i}.memory"] = bound["encoder_hidden_states"].float().clone()
            value = result[0] if isinstance(result, tuple) else result
            record[f"q.{i}.out"] = value.float().clone()

        return save_rows

    def projector_hook(module, args, result):
        record["proj.in"] = args[0][0].float().clone()
        record["proj.out"] = result[0].float().clone()

    def lm_hook(i):
        def save_rows(module, args, kwargs, result):
            hidden = inspect.signature(module.forward).bind(*args, **kwargs).arguments
            hidden = hidden["hidden_states"]
            value = result[0] if isinstance(result, tuple) else result
            lm_steps[i].append((hidden[0].float().clone(), value[0].float().clone()))

        return save_rows

    with ExitStack() as hooks:
        for i, block in enumerate(blocks):
            hooks.callback(block.register_forward_hook(block_hook(i)).remove)
        for i, layer in enumerate(qformer):
            hooks.callback(layer.register_forward_hook(qformer_hook(i), with_kwargs=True).remove)
        hooks.callback(inner.projector.register_forward_hook(projector_hook).remove)
        for i in llm_layers:
            hooks.callback(lm[i].register_forward_hook(lm_hook(i), with_kwargs=True).remove)
        steps = max(greedy, decode + 1 if llm_layers else 0, 1)
        out = model.generate(**inputs, max_new_tokens=steps, do_sample=False, num_beams=1)
    record["greedy"] = out[0, inputs["input_ids"].shape[1] :][:greedy].to(torch.int64)
    for i, rows in lm_steps.items():
        for step, (x, y) in enumerate(rows[: decode + 1]):
            record[f"lm.{i}.{step}.in"] = x
            record[f"lm.{i}.{step}.out"] = y
    mid = model.config.encoder_config.num_layers // 2
    if mid:
        record["mid.in"] = record[f"enc.{mid - 1}.out"]
        record["mid.out"] = record[f"enc.{mid}.in"] if mid < len(blocks) else record["proj.in"]
    return {k: v.contiguous().clone() for k, v in record.items()}


def fingerprint_one(ex):
    """The files that fix the forward pass: configs, tokenizer, preprocessor and every shard."""
    import hashlib

    digest = hashlib.sha256()
    for key in (
        "config.json",
        "quant4.json",
        "model.safetensors.index.json",
        "tensix_pack.json",
        "generation_config.json",
        "tokenizer.json",
        "preprocessor_config.json",
        *sorted(set(ex.weight_map.values())),
    ):
        path = ex.root / key
        if path.is_file():
            digest.update(key.encode())
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return torch.tensor(list(digest.digest()), dtype=torch.uint8)


def main():
    from .models.granite_speech import PROMPT

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("export")
    ap.add_argument("wav")
    ap.add_argument("--llm-layers", default="")
    ap.add_argument("--decode", type=int, default=0)
    ap.add_argument("--greedy", type=int, default=0)
    ap.add_argument("--prompt", default=PROMPT)
    args = ap.parse_args()
    with redirect_stdout(sys.stderr):
        ex = Export(args.export)
        try:
            record = capture(
                ex,
                args.wav,
                [int(i) for i in args.llm_layers.split(",") if i],
                args.decode,
                args.greedy,
                args.prompt,
            )
        finally:
            ex.close()
    sys.stdout.buffer.write(save(record))


if __name__ == "__main__":
    main()
