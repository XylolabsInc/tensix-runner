# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Record real Qwen3-TTS layer inputs and outputs with the offline qwen-tts 0.1.1 oracle.

Run in the oracle's Python. The binary trace on stdout contains safetensors with the weight
fingerprint and row counts. A simulator can read that stream on stdin when the oracle is on
another machine. Inputs are the same verified bf16 values used by the device, promoted to fp32.
"""

import argparse
import hashlib
import sys
from contextlib import ExitStack, redirect_stdout
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors.torch import save

from .export import Export


def fingerprint(ex):
    """Identify both indices, their contents, and the configs that determine their forward pass."""
    digest = hashlib.sha256()
    for part in (ex, ex.codec):
        for key in (
            "config.json",
            "quant4.json",
            "model.safetensors.index.json",
            "tensix_pack.json",
            "generation_config.json",
            "tokenizer.json",
            *sorted(set(part.weight_map.values())),
        ):
            path = part.root / key
            if path.is_file():
                digest.update(key.encode())
                with path.open("rb") as stream:
                    digest.update(hashlib.file_digest(stream, "sha256").digest())
    return torch.tensor(list(digest.digest()), dtype=torch.uint8)


def reference_model(part):
    """Build the reference's own architecture and populate all persistent tensors by exact name."""
    from qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSForConditionalGeneration
    from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
        Qwen3TTSTokenizerV2Config,
    )
    from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
        Qwen3TTSTokenizerV2Model,
    )

    if part.model_type == "qwen3_tts":
        cls, conf = Qwen3TTSForConditionalGeneration, Qwen3TTSConfig
    else:
        cls, conf = Qwen3TTSTokenizerV2Model, Qwen3TTSTokenizerV2Config
    config = conf.from_dict(part.config)
    config._attn_implementation = "sdpa"
    model = cls(config).float().eval()
    state = model.state_dict()
    if state.keys() != part.weight_map.keys():
        raise ValueError(f"oracle tensor mismatch: {sorted(state.keys() ^ part.weight_map.keys())}")
    for name, target in state.items():
        target.copy_(part.get(name))
    return model


def oracle_prompt(ex, model, cap, prefill=None, ref_audio=None, ref_text=None, x_vector_only=False):
    """Construct the official generate() inputs, including the Base reference conditioning."""
    from tokenizers import Tokenizer

    from .models.speech_audio import read_wav

    tok = Tokenizer.from_file(str(ex.root / "tokenizer.json"))

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    voice = ex.config["tts_model_type"]
    text = "The blue door is open."
    opts = {
        "languages": ["english"],
        "non_streaming_mode": voice != "base",
        "max_new_tokens": cap,
        "do_sample": False,
        "subtalker_dosample": False,
    }
    extra = {}
    if voice == "custom_voice":
        opts["speakers"] = ["ryan"]
    elif voice == "base":
        if not ref_audio or (not x_vector_only and not ref_text):
            raise ValueError(
                "Base PCC requires reference audio and a transcript or --x-vector-only"
            )
        samples = read_wav(ref_audio)
        samples = samples.float() / 32768 if samples.dtype == torch.int16 else samples
        spk = model.extract_speaker_embedding(audio=samples.numpy(), sr=24000)
        extra["speaker"] = spk.flatten()
        extra["reference_sha256"] = torch.tensor(
            list(hashlib.sha256(Path(ref_audio).read_bytes()).digest()), dtype=torch.uint8
        )
        codes = None
        if not x_vector_only:
            encoder = reference_model(ex.codec)
            codes = encoder.encode(
                input_values=samples[None],
                padding_mask=torch.ones_like(samples[None], dtype=torch.long),
            ).audio_codes[0]
            extra["reference_codes"] = codes
            opts["ref_ids"] = [
                torch.tensor([encode("<|im_start|>assistant\n" + ref_text + "<|im_end|>\n")])
            ]
        opts["voice_clone_prompt"] = {
            "ref_spk_embedding": [spk],
            "ref_code": None if codes is None else [codes],
            "x_vector_only_mode": [x_vector_only],
            "icl_mode": [not x_vector_only],
        }
    if prefill is None:
        ids = encode("<|im_start|>assistant\n" + text + "<|im_end|>\n<|im_start|>assistant\n")
    else:
        content_n = prefill - (10 + int(voice in ("base", "custom_voice")))
        if content_n < 1:
            raise ValueError("talker prefill is shorter than its speech prefix")
        content = encode(" ".join([text] * content_n))[:content_n]
        ids = (
            encode("<|im_start|>assistant\n")
            + content
            + encode("<|im_end|>\n<|im_start|>assistant\n")
        )
    opts["input_ids"] = [torch.tensor([ids])]
    return opts, extra


def greedy_reference(ex, model, selections, ref_audio, ref_text, x_vector_only):
    """Generate complete frames, decode their waveform, and retain logits for code diagnostics."""
    opts, data = oracle_prompt(ex, model, selections + 1, None, ref_audio, ref_text, x_vector_only)
    scores = [[] for _ in range(16)]

    def record(group):
        def hook(_module, _args, out):
            scores[group].append(out[0, -1].float().clone())

        return hook

    with ExitStack() as hooks:
        for j, head in enumerate([model.talker.codec_head, *model.talker.code_predictor.lm_head]):
            hooks.enter_context(head.register_forward_hook(record(j)))
        frames, _ = model.generate(**opts)
    data["frames"] = frames[0].cpu()
    codes = data["frames"]
    if len(codes):
        reference = data.get("reference_codes", codes[:0])
        joined = torch.cat([reference, codes]).T.unsqueeze(0)
        decoder = reference_model(ex.codec).decoder
        samples = decoder.chunked_decode(joined).flatten()
        data["wave"] = samples[len(reference) * ex.codec.config["decode_upsample_rate"] :].clone()
    else:
        data["wave"] = torch.empty(0)
    for j, group in enumerate(scores):
        if group:
            data[f"scores.{j}"] = torch.stack(group)
    return data


@torch.inference_mode()
def capture(
    ex, component, selected, prefill, decode, ref_audio=None, ref_text=None, x_vector_only=False
):
    """Record at most one predictor frame, or one talker prompt and its requested decode steps."""
    for pkg, pin in (("transformers", "4.57.3"), ("qwen-tts", "0.1.1")):
        if version(pkg) != pin:
            raise RuntimeError(f"the speech oracle requires {pkg}=={pin}")
    codec = component == "codec-decoder"
    model = reference_model(ex.codec if codec else ex)
    result = {"export_sha256": fingerprint(ex), "lengths": torch.tensor([prefill, decode])}
    if component == "greedy":
        return {**result, **greedy_reference(ex, model, decode, ref_audio, ref_text, x_vector_only)}
    if codec:
        stack = model.decoder.pre_transformer
    elif component == "talker":
        stack = model.talker.model
    else:
        stack = model.talker.code_predictor.model
    captured = {i: ([], []) for i in selected}
    limit = 8 if codec else prefill + decode

    def hook(i):
        def record(_mod, args, kwargs, out):
            xs, ys = captured[i]
            source = args[0] if args else kwargs["hidden_states"]
            dest = out[0] if isinstance(out, tuple) else out
            if sum(x.shape[0] for x in xs) < limit:
                xs.append(source[0].detach().clone())
                ys.append(dest[0].detach().clone())

        return record

    with ExitStack() as hooks:
        for i in selected:
            hooks.enter_context(stack.layers[i].register_forward_hook(hook(i), with_kwargs=True))
        if codec:
            if {0, 4, 7}.issubset(selected):

                def stage_hook(name):
                    def record_stage(_module, _args, out):
                        result[name] = out[0].T.contiguous()

                    return record_stage

                hooks.enter_context(
                    model.decoder.pre_conv.register_forward_pre_hook(
                        lambda _mod, args: result.update(rvq=args[0][0].T.contiguous())
                    )
                )
                for i, block in enumerate(model.decoder.upsample):
                    hooks.enter_context(
                        block[-1].register_forward_hook(stage_hook(f"decoder.upsample.{i}"))
                    )
                for i in range(1, 5):
                    hooks.enter_context(
                        model.decoder.decoder[i].register_forward_hook(
                            stage_hook(f"decoder.decoder.{i}")
                        )
                    )
            codes = (37 * torch.arange(8)[:, None] + 101 * torch.arange(16)[None, :] + 7) % 2048
            result["codes"] = codes
            result["wave"] = model.decoder(codes.T[None]).flatten()
        else:
            selections = max(2, decode + 1) if component == "talker" else 2
            if component == "talker" and ex.config["tts_model_type"] == "base":
                # A staggered Base prompt can be shorter than a PCC prefill. Complete its
                # remaining rows through real talker selections and their predictor frames.
                selections += prefill
            opts, extra = oracle_prompt(
                ex,
                model,
                selections,
                prefill if component == "talker" else None,
                ref_audio,
                ref_text,
                x_vector_only,
            )
            result.update(extra)
            model.generate(**opts)
    for i, (x, y) in captured.items():
        if component == "code-predictor" and x[0].shape[0] != prefill:
            raise ValueError(f"oracle prompt has {x[0].shape[0]} rows, expected {prefill}")
        for label, values in (("in", x), ("out", y)):
            rows = torch.cat(values)[:limit].contiguous()
            if rows.shape[0] != limit:
                raise ValueError(f"oracle produced {rows.shape[0]} rows, expected {limit}")
            result[f"{component}.{i}.{label}"] = rows
    if codec and {0, 4, 7}.issubset(selected):
        for length in (73, 300, 301):
            frames = (
                37 * torch.arange(length)[:, None] + 101 * torch.arange(16)[None, :] + 7
            ) % 2048
            result[f"chunked.{length}"] = model.decoder.chunked_decode(frames.T[None]).flatten()
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("export")
    ap.add_argument("component", choices=("talker", "code-predictor", "codec-decoder", "greedy"))
    ap.add_argument("layers")
    ap.add_argument("prefill", type=int)
    ap.add_argument("decode", type=int)
    ap.add_argument("--ref-audio")
    ap.add_argument("--ref-text")
    ap.add_argument("--x-vector-only", action="store_true")
    args = ap.parse_args()
    with redirect_stdout(sys.stderr):
        ex = Export(args.export)
        try:
            record = capture(
                ex,
                args.component,
                [int(i) for i in args.layers.split(",") if i],
                args.prefill,
                args.decode,
                args.ref_audio,
                args.ref_text,
                args.x_vector_only,
            )
        finally:
            ex.close()
    sys.stdout.buffer.write(save(record))


if __name__ == "__main__":
    main()
