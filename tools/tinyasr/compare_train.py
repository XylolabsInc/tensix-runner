# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check FP32 reference against the checkpoint's own training modules, one pack per process.

This imports the local TinyASR training tree. The only k2 operations reached during
inference are the two Swoosh activations. Use scaling.py's own PyTorch implementations.
"""

import argparse
import contextlib
import json
import sys
import types
from pathlib import Path

import torch

from tensix_runner.export import Export
from tensix_runner.models.tinyasr import audio, windows
from tensix_runner.pcc import pcc
from tensix_runner.tinyasr_reference import Reference


def modules(m, train):
    c = m.cfg
    sys.path.insert(0, str(train / ("zapformer_v10" if c.zap else "zipformer_v9a")))
    utils = sys.modules["icefall.utils"] = types.ModuleType("icefall.utils")
    utils.make_pad_mask = lambda lens: torch.arange(lens.max())[None, :] >= lens[:, None]
    utils.torch_autocast = lambda *a, **kw: contextlib.nullcontext()
    k2 = sys.modules["k2"] = types.ModuleType("k2")
    from decoder import Decoder
    from joiner import Joiner
    from scaling import SwooshLOnnx, SwooshROnnx

    k2.swoosh_l_forward = k2.swoosh_l = SwooshLOnnx()
    k2.swoosh_r_forward = k2.swoosh_r = SwooshROnnx()
    opt = dict(
        downsampling_factor=c.factors,
        encoder_dim=c.dims,
        num_encoder_layers=c.layers,
        query_head_dim=48 if c.zap else 32,
        value_head_dim=64 if c.zap else 12,
        num_heads=c.heads,
        causal=True,
        chunk_size=(16,),
        left_context_frames=(128,),
    )
    if c.zap:
        from zap_subsampling import Conv2dSubsampling
        from zapformer import Zapformer

        ff = tuple(
            m.w(f"encoder.encoders.{i}.layers.0.feed_forward1.in_proj.weight").shape[0] // d
            for i, d in enumerate(c.dims)
        )
        encoder = Zapformer(input_dim=256, feedforward_multiple=ff, conv_params=c.kernels, **opt)
        # The published runtime applies the symmetric ConvNeXt before chunking.
        embed = Conv2dSubsampling(80, 256, causal=False)
    else:
        from subsampling import Conv2dSubsampling
        from zipformer import Zipformer2

        encoder = Zipformer2(
            encoder_unmasked_dim=c.dims,
            feedforward_dim=(512, 768, 1024, 1536, 1024, 768),
            cnn_module_kernel=c.kernels,
            pos_dim=48,
            **opt,
        )
        embed = Conv2dSubsampling(80, 192)
    decoder = Decoder(len(c.tokens), 512, 0, c.context, **({"dec_conv2_k": 4} if c.zap else {}))
    joiner = Joiner(512, 512, 512, len(c.tokens), num_durations=5 if c.zap else 0)
    for name, module in [
        ("encoder.", encoder),
        ("encoder_embed.", embed),
        ("decoder.", decoder),
        ("joiner.", joiner),
    ]:
        module.load_state_dict(
            {k[len(name) :]: v for k, v in m.params.items() if k.startswith(name)}
        )
        module.eval()
    return encoder, embed, decoder, joiner


@torch.inference_mode()
def run(args):
    ex = Export(args.source / "checkpoints/float32" / args.pack)
    m = Reference(ex)
    c = m.cfg
    encoder, embed, decoder, joiner = modules(m, args.source / "train")
    results = json.loads((args.results / f"{args.pack}.cpu.json").read_text())
    scores = {}

    def compare(key, x, y):
        y = y.reshape(x.shape)
        torch.testing.assert_close(x, y, rtol=0.0001, atol=0.00005)
        scores[key] = min(scores.get(key, 1.0), pcc(x, y))

    checked = 0
    for item in results["items"]:
        feats = [m.features(w) for w in windows(audio(args.audio / item["file"]))]
        state = (encoder.get_init_caches if c.zap else encoder.get_init_states)(batch_size=1)
        if c.zap:
            full = torch.cat([x[:32] for x in feats] + [feats[-1][32:]])
            embedded, _ = embed(full[None], torch.tensor([len(full)]))
        else:
            cache = embed.get_init_states(batch_size=1)
        cpu_state = {}
        context = [0] * c.context
        ids = []
        skip = 0
        for i, pcm in enumerate(windows(audio(args.audio / item["file"]))):
            got = {}

            def observe(name, x):
                got[name] = x

            m.encode(pcm, cpu_state, i, observe)
            if c.zap:
                x, lens = embedded[:, 16 * i : 16 * i + 16], torch.tensor([16])
            else:
                x, lens, cache = embed.streaming_forward(feats[i][None], torch.tensor([45]), cache)
            x = x.permute(1, 0, 2) + m.w("lang_embed.weight")
            compare("subsampling", x, got["subsampling"])
            mask = torch.arange(144)[None, :] < 128 - i * 16
            y, _, state = encoder.streaming_forward(x, lens, state, mask)
            compare("encoder", y, got["encoder"])
            checked += 1
            t = skip
            repeats = 0
            while t < 8:
                h = decoder(torch.tensor([context]), need_pad=False)
                if c.zap:
                    h = h + m.w("lang_dec.weight")
                pred = m.predict(context)
                compare("predictor", pred, joiner.decoder_proj(h))
                m.join(got["projection"], t, pred, observe)
                if c.zap:
                    logits, dur = joiner.forward_tdt(y[t : t + 1], h)
                    compare("duration", dur, got["duration"])
                else:
                    logits = joiner(y[t : t + 1], h)
                logits = logits.reshape(-1)[: c.classes]
                compare("joiner", logits, got["joiner"])
                token = int(logits.argmax())
                delta = int(token == 0)
                if c.zap:
                    delta += int(dur.flatten()[delta:].argmax())
                if token:
                    ids.append(token)
                    context = context[1:] + [token]
                if delta == 0:
                    repeats += 1
                if repeats >= (5 if c.zap else 3):
                    delta = 1
                if delta:
                    t += delta
                    repeats = 0
            skip = t - 8
        if ids != item["ids"]:
            raise ValueError(f"training module IDs differ for {item['file']}")
        print(item["file"], len(ids), "matching IDs")
    report = dict(chunks=checked, files=len(results["items"]), min_pcc=scores)
    print(report)
    (args.results / f"{args.pack}.train.json").write_text(json.dumps(report, indent=2) + "\n")
    ex.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pack", choices=["ko", "en-es-it-pt"])
    for folder, default in (("source", "src"), ("audio", "eval"), ("results", "results")):
        p.add_argument("--" + folder, type=Path, default=Path(default))
    run(p.parse_args())
