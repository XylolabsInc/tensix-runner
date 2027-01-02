# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""One-chip TTNN implementation. Host packing only permutes stored coefficients.

Fixed DFT, mel, causal and patch tables are prepared once. Dynamic inputs are PCM,
stream position and greedy IDs. All learned projections and reductions run on device.
"""

import math

import torch
import torch.nn.functional as F

from .. import ops
from .parakeet_tdt import _device_tensor, split, split_product
from .tinyasr import Transducer, basis, mel_filters


def dft():
    """Fold DC removal, pre-emphasis and the Povey window into the DFT."""
    n = torch.arange(400, dtype=torch.double)
    phase = n[:, None] * torch.arange(256) * (-math.tau / 512)
    window = torch.hann_window(400, periodic=False, dtype=torch.double).pow(0.85)
    w = torch.cat((phase.cos(), phase.sin()), 1) * window[:, None]
    pre = w.clone()
    pre[0] *= 0.03
    pre[:-1] -= 0.97 * w[1:]
    return (pre - pre.mean(0)).float()


def patches(height, width, k, stride, pad):
    """NHWC patch offsets. The extra row of the table is zero padding."""
    ids = torch.arange(height * width, dtype=torch.int32).view(height, width)
    ids = F.pad(ids, (pad, pad), value=height * width)
    return ids.unfold(0, k, stride[0]).unfold(1, k, stride[1]).contiguous()


def grouped_weight(w):
    """[output, input/group, tap] to a block diagonal matrix per tap."""
    return torch.cat([torch.block_diag(*tap.split(4)).T for tap in w.unbind(-1)])


def layouts(k, x, classes):
    if x.dtype != torch.float32:
        raise ValueError(f"expected fp32: {k}")
    if k.startswith("joiner.output_linear."):
        x = x[:classes]
    if k in ("lang_embed.weight", "lang_dec.weight"):
        x = x[:1]
    elif k == "decoder.embedding.weight":
        x = x[:classes]
    elif k == "decoder.conv.weight":
        x = grouped_weight(x)
    elif k.endswith(".chunkwise_conv_scale"):
        for i in (0, 1):
            yield (k, i), x[i].T
        return
    elif k.endswith(".residual_scales"):
        for i, v in enumerate(x):
            yield (k, i), v.reshape(1, 1)
        return
    elif k == "encoder_embed.out.weight":
        x = x.view(-1, 128, 19).transpose(1, 2).flatten(1).T
    elif x.ndim == 4:
        # [out, in, height, width] to [height*width*in, out]
        x = x.permute(2, 3, 1, 0).reshape(-1, x.shape[0])
    elif k.endswith(".rel_pos.weight"):
        x = x.flatten(0, 1).T
    elif x.ndim == 3:
        x = x[:, 0, :].T
    elif x.ndim == 2:
        x = x.T
    elif x.ndim < 2:
        x = x.reshape(1, -1)
    yield k, x


class TinyASR(Transducer):
    def __init__(self, ex, device, *, precise=False):
        import ttnn
        from tensix_kernels import speech

        self.kernels = speech
        self.tt = ttnn
        self.device = device
        self.cfg = ex.tinyasr_config
        self.precise = precise
        self.compute = ops.compute_config("hifi4")
        self.matmul_compute = ops.compute_config("hifi4", matmul=True, device=device)
        self.params = {}
        self.tables = {}
        self.zeros_cache = {}
        self.pos = {}
        self.maps = {}
        self.shift = {}
        self.masks = {}
        self.reshape = ttnn.reshape
        self.sigmoid = ttnn.sigmoid
        self.tanh = ttnn.tanh
        self.silu = ttnn.silu
        self.sqrt = ttnn.sqrt
        self.rsqrt = ttnn.rsqrt
        self.exp = ttnn.exp
        self.absolute = ttnn.abs
        self.reciprocal = ttnn.reciprocal
        self.fft = split(self.put(dft()))
        self.mel = self.put(mel_filters())
        for name in ex.weight_map:
            if not name.startswith("simple_"):
                for key, value in layouts(name, ex.get(name), self.cfg.classes):
                    self.params[key] = ttnn.as_tensor(
                        value.contiguous(),
                        dtype=ttnn.float32,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
        ht, w = 45, 80
        for step, pad, k in [((1, 1), 1, 3), ((2, 2), 0, 3), ((1, 2), 0, 3), ((1, 1), 3, 7)]:
            if k == 7:
                ht += 3
            indices = patches(ht, w, k, step, pad)
            self.maps[ht, w] = (self.index(indices), *indices.shape[:2], k * k)
            ht, w = indices.shape[:2]
        for i, ds in enumerate(self.cfg.factors):
            t, h = 16 // ds, self.cfg.heads[i]
            self.tables[t, "position"] = self.put(basis(self.cfg.zap, t))
            self.tables[t, "count"] = self.put(torch.arange(1, t + 1).float()[:, None])
            self.tables[t, "sum"] = self.put(torch.ones(t, t).tril())
            idx = torch.arange(9 * t) + t - 1 - torch.arange(t)[:, None]
            self.shift[t, h] = self.put(idx.int().expand(1, h, t, 9 * t), ttnn.uint32)
            for past in range(9):
                mask = torch.zeros(1, 1, 9 * t)
                mask[:, :, : t * (8 - past)] = -1e9
                self.masks[t, past] = self.put(mask)
            k = self.cfg.kernels[i]
            if k:
                if self.cfg.zap:
                    self.taps(t, k, 0)
                else:
                    self.taps(t, k // 2 + 1, 0)
                    self.taps(t, k, k // 2)
                    self.tables[t, "up"] = self.put(torch.eye(t).repeat_interleave(ds, 0))
        if self.cfg.zap:
            self.taps(1, 4, 0)
        # The decoder uses a sliding grouped convolution over its last 2 or 6 IDs.
        k = 3 if self.cfg.zap else 2
        self.decoder_index = self.index(torch.arange(self.cfg.context).unfold(0, k, 1))

    def put(self, x, dtype=None):
        return _device_tensor(self.device, x, dtype)

    def index(self, ids):
        return self.put(ids.reshape(1, 1, -1, 1).int(), self.tt.uint32)

    def taps(self, t, k, pad):
        idx = torch.arange(t + k - 1 - 2 * pad)
        idx = F.pad(idx, (pad, pad), value=idx.numel())
        self.maps[t, k, pad] = self.index(idx.unfold(0, k, 1))

    def w(self, k):
        return self.params[k]

    def scalar(self, k, i):
        return self.w((k, i))

    def zeros(self, n, d):
        if (n, d) not in self.zeros_cache:
            self.zeros_cache[n, d] = self.tt.zeros(
                (n, d), device=self.device, dtype=self.tt.float32, layout=self.tt.TILE_LAYOUT
            )
        return self.zeros_cache[n, d]

    def cat(self, x, dim):
        return self.tt.concat(x, dim=dim)

    def rows(self, x, start, n):
        return self.tt.slice(x, (start, 0), (start + n, x.shape[1]))

    def cols(self, x, start, n):
        return self.tt.slice(x, (0, start), (x.shape[0], start + n))

    def features(self, pcm):
        # Frame boundaries are gathered on chip, including the overlapping samples.
        signal = self.put(torch.from_numpy(pcm).reshape(1, -1))
        signal = self.reshape(self.cat([signal, self.zeros(1, 80)], 1), (47, 160))
        frames = self.cat([self.rows(signal, i, 45) for i in range(3)], 1)
        spec = split_product(self.cols(frames, 0, 400), self.fft, self.device)
        real, imag = self.split(spec, 2)
        energy = self.mm(real * real + imag * imag, self.mel)
        return self.tt.log(self.tt.clamp(energy, min=2**-23))

    def mm(self, x, w):
        if self.precise:
            return split_product(x, split(w), self.device)
        return self.tt.matmul(
            x, w, compute_kernel_config=self.matmul_compute, dtype=self.tt.float32
        )

    def linear(self, x, p):
        y = self.mm(x, self.w(p + ".weight"))
        return y + self.w(p + ".bias") if p + ".bias" in self.params else y

    def unproject(self, x, p):
        return self.mm(x, self.transpose(self.w(p + ".weight")))

    def activation(self, x, left=False):
        if self.cfg.zap:
            return self.tt.softplus(x * 4.0 - 1.0) * 0.25 - x * 0.08 - 0.07831542
        return (
            self.tt.softplus(x - (4.0 if left else 1.0)) - x * 0.08 - (0.035 if left else 0.3132617)
        )

    def conv2(self, x, p, stride, pad):
        h, w, d = x.shape
        ids, rows, cols, k = self.maps[h, w]
        flat = self.reshape(x, (h * w, d))
        y = self.kernels.gather_rows(self.cat([flat, self.zeros(1, d)], 0), ids)
        if k == 49:
            y = self.kernels.depthwise(y, self.w(p + ".weight")) + self.w(p + ".bias")
        else:
            y = self.linear(self.reshape(y, (rows * cols, k * d)), p)
        return self.reshape(y, (rows, cols, y.shape[-1]))

    def depthwise(self, x, p, pad=0):
        w = self.w(p + ".weight")
        k, d = w.shape
        t = x.shape[0] - k + 1 + 2 * pad
        if pad:
            x = self.cat([x, self.zeros(1, d)], 0)
        y = self.kernels.gather_rows(x, self.maps[t, k, pad])
        y = self.kernels.depthwise(y, w)
        return y + self.w(p + ".bias") if p + ".bias" in self.params else y

    def chunk_scale(self, k, t):
        a, b = self.w((k, 0)), self.w((k, 1))
        return self.rows(a, 0, t) + self.rows(b, b.shape[0] - t, t) + 1.0

    def predictor_conv(self, context):
        table = self.w("decoder.embedding.weight")
        x = self.cat([self.rows(table, i, 1) for i in context], 0)
        x = self.kernels.gather_rows(x, self.decoder_index)
        w = self.w("decoder.conv.weight")
        return self.tt.relu(self.mm(self.reshape(x, (-1, w.shape[0])), w))

    def softmax(self, x):
        return self.tt.softmax(x, dim=-1, numeric_stable=True, compute_kernel_config=self.compute)

    def down(self, x, k, ds):
        d = x.shape[1]
        weights = self.reshape(self.softmax(self.w(k)), (1, ds, 1))
        return self.tt.sum(self.reshape(x, (-1, ds, d)) * weights, dim=1, keepdim=False)

    def up(self, x, ds):
        return self.mm(self.tables[x.shape[0], "up"], x)

    def relative(self, p, t, h):
        if p not in self.pos:
            w = self.w(p + (".rel_pos.weight" if self.cfg.zap else ".linear_pos.weight"))
            self.pos[p] = self.mm(self.tables[t, "position"], w)
        return self.pos[p]

    def heads(self, x, h):
        return self.tt.transpose(self.reshape(x, (x.shape[0], h, -1)), 0, 1)

    def merge(self, x):
        return self.reshape(self.tt.transpose(x, 0, 1), (x.shape[1], -1))

    def transpose(self, x):
        return self.tt.transpose(x, -2, -1)

    def first_head(self, x):
        _, t, n = x.shape
        return self.reshape(self.tt.slice(x, (0, 0, 0), (1, t, n)), (t, n))

    def attention_weights(self, scores, pos, chunks):
        h, t, _ = scores.shape
        return self.kernels.relative_softmax(
            scores, pos, self.shift[t, h], self.masks[t, chunks], self.compute
        )

    def counts(self, t, chunks):
        return self.tables[t, "count"] + float(chunks * t)

    def mean_square(self, x):
        return self.tt.mean(x * x, dim=-1, keepdim=True)

    def cumulative(self, x):
        return self.mm(self.tables[x.shape[0], "sum"], x)

    def clip(self, x):
        return self.tt.clamp(x, min=-5.0, max=5.0)

    def argmax(self, x):
        flat = self.tt.to_layout(self.reshape(x, (1, 1, 1, x.shape[-1])), self.tt.ROW_MAJOR_LAYOUT)
        return int(self.tt.to_torch(self.tt.argmax(flat, dim=3)).item())


def check_weights(ex, host, device):
    """Round-trip each inference tensor, including the block-diagonal grouped kernel."""
    if not host:
        import ttnn

    count = 0
    classes = ex.tinyasr_config.classes
    for k in ex.weight_map:
        if k.startswith("simple_"):
            continue
        x = ex.get(k)
        pieces = []
        for _, value in layouts(k, x, classes):
            if host:
                value = value.contiguous()
            else:
                packed = ttnn.as_tensor(
                    value.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT
                )
                if device is not None:
                    packed = ttnn.to_device(packed, device)
                value = ttnn.to_torch(packed)
            pieces.append(value)
        got = pieces[0]
        if k.startswith("joiner.output_linear.") or k == "decoder.embedding.weight":
            x = x[:classes]
        if k in ("lang_embed.weight", "lang_dec.weight"):
            x = x[:1]
        elif k == "decoder.conv.weight":
            taps = got.view(-1, 128, 4, 128, 4)
            got = taps.diagonal(dim1=1, dim2=3).permute(3, 2, 1, 0).flatten(0, 1)
        elif k.endswith(".chunkwise_conv_scale"):
            got = torch.stack([part.T for part in pieces])
        elif k.endswith(".residual_scales"):
            got = torch.cat(pieces).flatten()
        elif k == "encoder_embed.out.weight":
            got = got.T.reshape(-1, 19, 128).transpose(1, 2)
        elif x.ndim == 4:
            got = got.reshape(x.shape[2], x.shape[3], x.shape[1], x.shape[0]).permute(3, 2, 0, 1)
        elif x.ndim >= 2 and k != "decoder.embedding.weight":
            got = got.T
        if not torch.equal(x, got.reshape(x.shape)):
            raise ValueError(f"TinyASR weight layout mismatch: {k}")
        count += len(pieces)
    return count
