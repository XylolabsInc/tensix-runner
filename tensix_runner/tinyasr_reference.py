# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""FP32 streaming reference. No TTNN import or device operations."""

from functools import lru_cache

import torch
import torch.nn.functional as F

from .models.tinyasr import Transducer, basis, mel_filters


class Reference(Transducer):
    reshape = staticmethod(torch.reshape)
    cat = staticmethod(torch.cat)
    mm = staticmethod(torch.matmul)
    sigmoid = staticmethod(torch.sigmoid)
    tanh = staticmethod(torch.tanh)
    silu = staticmethod(F.silu)
    sqrt = staticmethod(torch.sqrt)
    rsqrt = staticmethod(torch.rsqrt)
    exp = staticmethod(torch.exp)
    absolute = staticmethod(torch.abs)
    reciprocal = staticmethod(torch.reciprocal)
    zeros = staticmethod(torch.zeros)

    def __init__(self, ex):
        self.cfg = ex.tinyasr_config
        self.params = {k: ex.get(k) for k in ex.weight_map if not k.startswith("simple_")}
        for k, v in self.params.items():
            if v.dtype != torch.float32:
                raise ValueError(f"expected fp32: {k}")
        self.mel = mel_filters()
        self.window = torch.hann_window(400, periodic=False).pow(0.85)
        self.pos = lru_cache(None)(self._relative)

    def features(self, pcm):
        x = torch.from_numpy(pcm).unfold(0, 400, 160)
        x = x - x.mean(1, keepdim=True)
        x = x - 0.97 * torch.cat([x[:, :1], x[:, :-1]], 1)
        fft = torch.fft.rfft(x * self.window, n=512)
        return (fft[:, :256].abs().square() @ self.mel).clamp_min(2**-23).log()

    def w(self, k):
        x = self.params[k]
        if k in ("lang_embed.weight", "lang_dec.weight"):
            return x[:1]
        return x

    def scalar(self, k, i):
        return self.w(k)[i]

    def rows(self, x, start, n):
        return x[start : start + n]

    def cols(self, x, start, n):
        return x[:, start : start + n]

    def clip(self, x):
        return x.clamp(-5, 5)

    def linear(self, x, p):
        w = self.w(p + ".weight").flatten(1)
        b = self.params.get(p + ".bias")
        if p == "encoder_embed.out":
            x = x.view(16, 19, 128).transpose(1, 2).flatten(1)
        if p == "joiner.output_linear":
            w, b = w[: self.cfg.classes], b[: self.cfg.classes]
        return F.linear(x, w, b)

    def unproject(self, x, p):
        return x @ self.w(p + ".weight")

    def activation(self, x, left=False):
        if self.cfg.zap:
            return 0.25 * F.softplus(4 * x - 1) - 0.08 * x - 0.07831542
        if left:
            return F.softplus(x - 4) - 0.08 * x - 0.035
        return F.softplus(x - 1) - 0.08 * x - 0.3132617

    def conv2(self, x, p, stride, pad):
        w = self.w(p + ".weight")
        y = F.conv2d(
            x.permute(2, 0, 1),
            w,
            self.w(p + ".bias"),
            stride,
            (0, pad),
            groups=x.shape[2] // w.shape[1],
        )
        return y.permute(1, 2, 0)

    def depthwise(self, x, p, pad=0):
        return F.conv1d(
            x.T, self.w(p + ".weight"), self.params.get(p + ".bias"), padding=pad, groups=x.shape[1]
        ).T

    def chunk_scale(self, k, t):
        s = self.w(k)
        return 1 + s[0, :, :t].T + s[1, :, -t:].T

    def predictor_conv(self, context):
        x = self.w("decoder.embedding.weight")[context]
        return F.conv1d(x.T, self.w("decoder.conv.weight"), groups=128).T.relu()

    def down(self, x, k, ds):
        return (x.view(-1, ds, x.shape[1]) * self.w(k).softmax(0)[:, None]).sum(1)

    def up(self, x, ds):
        return x.repeat_interleave(ds, 0)

    def _relative(self, p, t, h):
        w = self.w(p + (".rel_pos.weight" if self.cfg.zap else ".linear_pos.weight"))
        return F.linear(basis(self.cfg.zap, t), w.reshape(h * 4, -1))

    def relative(self, p, t, h):
        return self.pos(p, t, h)

    def heads(self, x, h):
        return x.reshape(x.shape[0], h, -1).transpose(0, 1)

    def merge(self, x):
        return x.transpose(0, 1).flatten(1)

    def transpose(self, x):
        return x.transpose(1, 2)

    def first_head(self, x):
        return x[0]

    def attention_weights(self, scores, pos, chunks):
        h, t, n = scores.shape
        idx = torch.arange(n)[None, :] + t - 1 - torch.arange(t)[:, None]
        logits = scores + pos.gather(-1, idx.expand(h, t, n))
        logits[:, :, : t * (8 - chunks)] = -torch.inf
        return logits.softmax(-1)

    def mean_square(self, x):
        return x.square().mean(-1, keepdim=True)

    def counts(self, t, chunks):
        return torch.arange(1, t + 1, dtype=torch.float32)[:, None] + chunks * t

    def cumulative(self, x):
        return x.cumsum(0)

    def argmax(self, x):
        return int(x.argmax())
