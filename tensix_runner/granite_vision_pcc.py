# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare Granite-Embedding-748M-Vision-R2 on the device with float32 transformers on the same
export: each vision layer, the Q-Former, the connector, each ModernBERT layer (global and local
attention), and the final single and multi-vector embeddings. Readbacks and reference hooks are
confined to this check."""

import math
import time
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from .pcc import pcc


def _rows(t):
    t = t[0] if isinstance(t, tuple) else t
    return t.detach().float().reshape(-1, t.shape[-1]).clone()


def reference(export, tokens, image):
    """Float32 transformers outputs keyed like the device observer, plus both embedding heads."""
    from transformers import AutoModel

    from .models.granite_vision import dense_head

    model = AutoModel.from_pretrained(
        export.root, trust_remote_code=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    got = {}
    with ExitStack() as stack, torch.inference_mode():

        def after(module, key):
            def hook(mod, args, out):
                got[key] = _rows(out)

            stack.callback(module.register_forward_hook(hook).remove)

        def before(module, key):
            def hook(mod, args):
                got[key] = _rows(args[0])

            stack.callback(module.register_forward_pre_hook(hook).remove)

        text = model.text_model
        after(text.embeddings, "text embeddings")
        for i, layer in enumerate(text.layers):
            after(layer, f"text layer {i}")
        extra = {}
        if image is not None:
            vision = model.vision_model
            after(vision.embeddings, "vision embeddings")
            for i, layer in enumerate(vision.encoder.layers):
                after(layer, f"vision layer {i}")
            after(vision.post_layernorm, "vision tower")
            before(model.connector.out_linear, "qformer")
            after(model.connector, "connector")
            patches, (h, w) = image
            extra = {
                "pixel_values": patches.float()[None],
                "pixel_attention_mask": torch.ones(1, h * w, dtype=torch.long),
                "spatial_shapes": torch.tensor([[h, w]]),
            }
        ids = torch.tensor([tokens])
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), **extra)
        hidden = out.last_hidden_state[0].float()
        head = dense_head(export, hidden.shape[-1]).float()
        got["single"] = F.normalize(hidden[0], dim=-1)
        got["multi"] = F.normalize(hidden @ head.T, dim=-1)
    return got


def check(export, model, tokens, image, bar=0.99, log=print):
    """Run one input on the device and compare it; return the failing names."""
    import ttnn

    t0 = time.monotonic()
    want = reference(export, tokens, image)
    log(f"reference: {len(tokens)} tokens in {time.monotonic() - t0:.0f} s", flush=True)
    c = model.cfg
    real = {"text": len(tokens)}
    if image is not None:
        h, w = image[1]
        real.update(vision=h * w, qformer=(h // 2) * (w // 2))
        from .models.granite_vision import image_tokens

        real["connector"] = image_tokens(c, h, w)
    bad = []

    def observe(name, t):
        kind = name.split()[0]
        rows = real.get(kind, real["text"])
        got = ttnn.to_torch(t).float().reshape(-1, t.shape[-1])[:rows]
        ref = want[name][:rows]
        width = ref.shape[-1]
        p = pcc(got[:, :width], ref)
        tag = ""
        if name.startswith("text layer"):
            tag = (
                " (global)"
                if c.layer_types[int(name.split()[-1])] == "full_attention"
                else " (local)"
            )
        ok = p >= bar
        if not ok:
            bad.append(name)
        log(f"{name}{tag}: PCC {p:.6f}{'' if ok else '  FAIL'}", flush=True)

    t1 = time.monotonic()
    hidden, n = model.encode(tokens, image, observe=observe)
    single = torch.tensor(model.single(hidden, c.width))
    multi = model.multi(hidden, n)
    seconds = time.monotonic() - t1
    for name, got in (("single", single), ("multi", multi)):
        ref = want[name]
        p = pcc(got, ref)
        cos = F.cosine_similarity(got.reshape(-1, ref.shape[-1]), ref.reshape(-1, ref.shape[-1]))
        ok = p >= bar and math.isfinite(p)
        if not ok:
            bad.append(name)
        log(
            f"{name} embedding {tuple(ref.shape)}: PCC {p:.6f}, cosine min {cos.min():.6f} "
            f"mean {cos.mean():.6f}{'' if ok else '  FAIL'}",
            flush=True,
        )
    log(f"device: {seconds:.0f} s", flush=True)
    return bad


def command(a):
    """tensix-runner pcc EXPORT (--image FILE | --text TEXT...) [--query]."""
    import ttnn
    from PIL import Image

    from . import embedding
    from .device import info, open_device
    from .export import Export
    from .granite_vision_input import image_patches, image_prompt, query_text
    from .models import load
    from .models.granite_vision import Config

    texts = list(getattr(a, "text", None) or [])
    images = list(a.image or [])
    if not texts and not images:
        raise SystemExit("granite_vision pcc needs --image FILE or --text TEXT")
    ex = Export(a.export)
    dev = None
    bad = []
    try:
        cfg = Config.read(ex.config)
        tok = embedding.tokenizer(ex)
        inputs = []
        for text in texts:
            prompt = query_text(text) if a.query else text
            inputs.append(
                (f"text {prompt!r}", tok.encode(prompt, add_special_tokens=True).ids, None)
            )
        for path in images:
            with Image.open(path) as img:
                patches, grid = image_patches(img, cfg)
            inputs.append(
                (f"image {path} grid {grid}", image_prompt(tok, cfg, grid), (patches, grid))
            )
        dev = open_device(a.device_id)
        print(f"device: {info(dev)}", flush=True)
        t0 = time.monotonic()
        model = load(ex, dev, max_seq=max(len(t) for _, t, _ in inputs), embedding_only=True)
        print(f"loaded in {time.monotonic() - t0:.0f} s", flush=True)
        for label, tokens, image in inputs:
            print(f"== {label}: {len(tokens)} tokens", flush=True)
            bad += [f"{label}: {name}" for name in check(ex, model, tokens, image, a.bar)]
    finally:
        if dev is not None:
            ttnn.close_device(dev)
        ex.close()
    print("PASS" if not bad else f"FAIL: {bad}", flush=True)
    return int(bool(bad))
