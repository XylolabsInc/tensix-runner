# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Multimodal (vision and/or audio) layer and greedy PCC checks for Gemma 4 against transformers."""

import math
import time

import torch

from . import pcc
from .device import info, open_device
from .export import Export
from .gemma4_input import GEMMA4_TYPES, gemma4_multimodal_prompt
from .models import load


def _rows(tensor, count):
    import ttnn

    return ttnn.to_torch(tensor).float().reshape(-1, tensor.shape[-1])[:count]


def _hf_inputs(export, tokens, image, audio):
    """Build Hugging Face Gemma4ForConditionalGeneration forward kwargs matching tensix-runner."""
    cfg = export.config
    kw = {"input_ids": torch.tensor([tokens], dtype=torch.long)}
    mm = [0] * len(tokens)
    img_id = cfg.get("image_token_id")
    aud_id = cfg.get("audio_token_id")
    for idx, t in enumerate(tokens):
        if img_id is not None and t == img_id:
            mm[idx] = 1
        elif aud_id is not None and t == aud_id:
            mm[idx] = 3
    kw["mm_token_type_ids"] = torch.tensor([mm], dtype=torch.long)

    if image is not None:
        kw["pixel_values"] = image.pixels.float().unsqueeze(0)
        kw["image_position_ids"] = image.positions.long().unsqueeze(0)

    if audio is not None:
        from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor

        mono = audio.waveform[: audio.orig_samples].mean(axis=1).astype("float32")
        fe = Gemma4AudioFeatureExtractor()
        feats = fe([mono], return_tensors="pt")
        kw["input_features"] = feats["input_features"].float()
        kw["input_features_mask"] = feats["input_features_mask"]

    return kw


def _multimodal_reference(export, tokens, image, audio, layers, greedy):
    """Run transformers Gemma4ForConditionalGeneration once on CPU and capture reference tensors."""
    want_layers = [] if greedy else (layers or [])
    ref = pcc._hf_model(export, layers=want_layers or None, multimodal=True).eval()
    kw = _hf_inputs(export, tokens, image, audio)
    rec = {"layers": {}}
    hooks = []

    def save(key):
        def fn(_mod, _args, out):
            t = out[0] if isinstance(out, tuple) else out
            if hasattr(t, "last_hidden_state"):
                t = t.last_hidden_state
            rec[key] = t.detach().float().reshape(-1, t.shape[-1])

        return fn

    if image is not None and getattr(ref.model, "embed_vision", None) is not None:
        hooks.append(ref.model.embed_vision.register_forward_hook(save("vision projected")))
    if audio is not None and getattr(ref.model, "embed_audio", None) is not None:
        hooks.append(ref.model.embed_audio.register_forward_hook(save("audio projected")))

    def capture_merged(_mod, args, kwargs):
        if "merged embeddings" in rec:
            return
        emb = kwargs.get("inputs_embeds")
        if emb is None and args:
            emb = args[0]
        if emb is not None:
            rec["merged embeddings"] = emb[0].detach().float()

    hooks.append(
        ref.model.language_model.register_forward_pre_hook(capture_merged, with_kwargs=True)
    )

    for i in layers or ():

        def make_layer_hook(idx):
            def fn(_mod, args, out):
                if idx in rec["layers"]:
                    return
                y = out[0] if isinstance(out, tuple) else out
                rec["layers"][idx] = (args[0][0].detach().float(), y[0].detach().float())

            return fn

        hooks.append(ref.model.language_model.layers[i].register_forward_hook(make_layer_hook(i)))

    with torch.no_grad():
        out = ref(**kw, use_cache=bool(greedy))
        want_tokens, want_logits = [], []
        if greedy:
            logits = out.logits[0, -1].float()
            want_logits.append(logits.clone())
            tok = int(logits.argmax())
            want_tokens.append(tok)
            cache = out.past_key_values
            for _ in range(greedy - 1):
                step = ref(
                    input_ids=torch.tensor([[tok]], dtype=torch.long),
                    past_key_values=cache,
                    use_cache=True,
                )
                logits = step.logits[0, -1].float()
                want_logits.append(logits.clone())
                tok = int(logits.argmax())
                want_tokens.append(tok)
                cache = step.past_key_values

    for h in hooks:
        h.remove()
    if audio is not None and "audio projected" in rec:
        rec["audio projected"] = rec["audio projected"][: audio.count]
    rec["greedy_tokens"] = want_tokens
    rec["greedy_logits"] = want_logits
    return rec


def multimodal_pcc(args):
    """Run Gemma 4 vision/audio PCC checks against transformers on CPU."""
    import ttnn

    export = Export(args.export)
    dev = None
    bad = []
    try:
        if export.model_type not in GEMMA4_TYPES:
            raise NotImplementedError(f"{export.model_type} is not a Gemma 4 export")
        layers = sorted({int(x) for x in args.layers.split(",") if x}) if args.layers else None
        images = tuple(args.image or ())
        audios = (
            tuple(args.audio or ())
            if isinstance(args.audio, list)
            else ((args.audio,) if args.audio else ())
        )
        prompt = "Describe this input concisely."
        try:
            tokens, image, audio = gemma4_multimodal_prompt(
                export, prompt, images=images, audios=audios
            )
        except ValueError as exc:
            if "no chat template" not in str(exc):
                raise
            raw_parts = (
                (["<|image|>"] if images else []) + (["<|audio|>"] if audios else []) + [prompt]
            )
            tokens, image, audio = gemma4_multimodal_prompt(
                export, " ".join(raw_parts), images=images, audios=audios, raw=True
            )
        needed = len(tokens) + max(args.greedy, 1)
        max_seq = args.max_seq
        if max_seq is None:
            max_seq = max(256, -(-needed // 32) * 32)
        elif max_seq < needed or max_seq % 32:
            raise SystemExit(f"--max-seq {max_seq} must be a multiple of 32 and at least {needed}")

        print(f"gemma4 multimodal prompt: {len(tokens)} tokens", flush=True)
        ref = _multimodal_reference(export, tokens, image, audio, layers, args.greedy)

        mesh = {"chips": args.chips} if getattr(args, "chips", 1) > 1 else {}
        dev = open_device(args.device_id, **mesh)
        print(f"device: {info(dev)}", flush=True)
        t0 = time.monotonic()
        model_layers = None if args.greedy else (layers or [])
        model = load(export, dev, max_seq=max_seq, layers=model_layers, head=args.greedy > 0)
        print(f"loaded in {time.monotonic() - t0:.0f} s", flush=True)

        observed = {}

        def observe(name, tensor):
            if name in ("vision projected", "audio projected", "merged embeddings"):
                count = (
                    image.count
                    if name == "vision projected"
                    else (audio.count if name == "audio projected" else len(tokens))
                )
                observed[name] = _rows(tensor, count)

        x0, ple, sliding_mask = model.multimodal_inputs(
            tokens, image=image, audio=audio, observe=observe
        )
        try:
            for name in ("vision projected", "audio projected", "merged embeddings"):
                if name in observed and name in ref:
                    r = pcc.pcc(observed[name], ref[name])
                    d = float((observed[name] - ref[name]).abs().max())
                    print(f"{name}: pcc {r:.6f}, max|diff| {d:.4g}", flush=True)
                    if not math.isfinite(r) or r < args.bar:
                        bad.append(name)

            for i in layers or ():
                if i not in ref["layers"]:
                    continue
                x_ref, y_ref = ref["layers"][i]
                pad = x0.shape[-2] - len(tokens)
                x_host = torch.nn.functional.pad(x_ref, (0, 0, 0, pad)) if pad else x_ref
                x_in = ttnn.from_torch(
                    x_host.to(torch.bfloat16).reshape(1, 1, x0.shape[-2], model.cfg.dim),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                )
                y_dev = model.check_multimodal_prefill(i, x_in, ple.get(i), sliding_mask)
                got = _rows(y_dev, len(tokens))
                ttnn.deallocate(x_in)
                ttnn.deallocate(y_dev)
                r = pcc.pcc(got, y_ref)
                d = float((got - y_ref).abs().max())
                print(f"layer {i} prefill: pcc {r:.6f}, max|diff| {d:.4g}", flush=True)
                if not math.isfinite(r) or r < args.bar:
                    bad.append(f"layer {i}")
        finally:
            ttnn.deallocate(x0)
            for t in ple.values():
                ttnn.deallocate(t)
            if sliding_mask is not None:
                ttnn.deallocate(sliding_mask)

        if args.greedy:
            want = ref["greedy_tokens"]
            logits = ref["greedy_logits"]
            got = [model.prefill(tokens, image=image, audio=audio)]
            for k in range(args.greedy - 1):
                got.append(model.decode(want[k], len(tokens) + k))
            same, ties, wrong = pcc.compare_greedy(got, want, logits)
            print(
                f"greedy: {same} of {len(got)} steps equal, {len(ties)} ties within bf16 "
                f"{ties}, {len(wrong)} other differences {wrong}\n device {got}\n ref    {want}",
                flush=True,
            )
            if wrong:
                bad.append("greedy")
    finally:
        try:
            if dev is not None:
                ttnn.close_device(dev)
        finally:
            export.close()
    print(f"{len(bad)} below the bar {args.bar}" + (f": {bad}" if bad else ""))
    return 1 if bad else 0
