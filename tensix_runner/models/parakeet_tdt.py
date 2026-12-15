# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Parakeet TDT: a FastConformer encoder and a token-and-duration transducer on one chip.

The device computes the log-mel features, the 8x convolutional subsampling, every Conformer block
(relative-position attention, the GLU depthwise convolution with its batch norm, both half-step
feed-forwards), the encoder projection, the two-layer LSTM predictor, the joint network and both
argmaxes. The host reads the WAV, schedules windows, and advances the frame pointer by the
duration the device picked, as transformers' greedy TDT search does.
"""

import json
import math
from dataclasses import dataclass

import numpy as np
import torch

from .. import ops

RATE = 16000
HOP = 160
NFFT = 512
WIN = 400
BINS = NFFT // 2 + 1
PREEMPHASIS = 0.97
LOG_GUARD = 2.0**-24
FEATURE_EPS = 1e-5
NORM_EPS = 1e-5
WINDOW = 30 * RATE  # transcribe encodes independent windows of at most 30 seconds
FRAME_SPAN = 640  # four hops: a 512-sample frame and the sample before it, tile aligned
MASKED = -1e30
ENCODER = "encoder."


class ParakeetError(ValueError):
    """The checkpoint is not a Parakeet TDT shape this family runs."""


@dataclass(frozen=True)
class Config:
    dim: int
    heads: int
    head_dim: int
    ff: int
    kernel: int
    layers: int
    mels: int
    channels: int
    sub_layers: int
    input_scale: float
    pred: int
    pred_layers: int
    vocab: int
    blank: int
    durations: tuple
    eos: int | None
    max_symbols: int

    @classmethod
    def read(cls, cfg, generation=None):
        """Validate config.json (and generation_config.json) against what this family computes."""
        enc = cfg.get("encoder_config") or {}

        def need(ok, what):
            if not ok:
                raise ParakeetError(f"parakeet_tdt: unsupported {what}")

        need(cfg.get("model_type") == "parakeet_tdt", "model_type")
        need(enc.get("hidden_act", "silu") == "silu", "encoder activation")
        need(cfg.get("hidden_act", "relu") == "relu", "joint activation")
        need(enc.get("subsampler_hidden_act", "relu") == "relu", "subsampling activation")
        need(not enc.get("attention_bias", False), "attention bias")
        need(not enc.get("convolution_bias", False), "convolution bias")
        need(enc.get("subsampling_conv_kernel_size", 3) == 3, "subsampling kernel")
        need(enc.get("subsampling_conv_stride", 2) == 2, "subsampling stride")
        factor = int(enc.get("subsampling_factor", 8))
        need(factor >= 2 and factor & (factor - 1) == 0, "subsampling factor")
        dim, heads = int(enc["hidden_size"]), int(enc["num_attention_heads"])
        need(int(enc.get("num_key_value_heads", heads)) == heads, "grouped attention")
        head_dim = int(enc.get("head_dim") or dim // heads)
        need(head_dim * heads == dim and dim % 64 == 0, "attention width")
        kernel = int(enc.get("conv_kernel_size", 9))
        need(kernel % 2 == 1, "convolution kernel")
        mels = int(enc.get("num_mel_bins", 128))
        need(mels % factor == 0, "mel bins")
        durations = tuple(int(d) for d in cfg["durations"])
        need(durations and min(durations) >= 0, "durations")
        generation = generation or {}
        eos = generation.get("eos_token_id")
        if isinstance(eos, list):
            need(len(eos) == 1, "several EOS ids")
            eos = eos[0]
        return cls(
            dim=dim,
            heads=heads,
            head_dim=head_dim,
            ff=int(enc["intermediate_size"]),
            kernel=kernel,
            layers=int(enc["num_hidden_layers"]),
            mels=mels,
            channels=int(enc.get("subsampling_conv_channels", 256)),
            sub_layers=int(math.log2(factor)),
            input_scale=math.sqrt(dim) if enc.get("scale_input", True) else 1.0,
            pred=int(cfg["decoder_hidden_size"]),
            pred_layers=int(cfg.get("num_decoder_layers", 1)),
            vocab=int(cfg["vocab_size"]),
            blank=int(cfg["blank_token_id"]),
            durations=durations,
            eos=None if eos is None else int(eos),
            max_symbols=int(cfg.get("max_symbols_per_step", 10)),
        )

    @classmethod
    def of(cls, export):
        gen = export.root / "generation_config.json"
        generation = json.loads(gen.read_text()) if gen.is_file() else {}
        return cls.read(export.config, generation)


def conv_length(n):
    """Rows after one 3-tap, stride-2, pad-1 convolution."""
    return (n - 1) // 2 + 1 if n > 0 else 0


def lengths(samples, cfg):
    """(STFT frames, valid frames, encoder rows, valid encoder rows) for a window of samples."""
    frames, valid = 1 + samples // HOP, samples // HOP
    rows, valid_rows = frames, valid
    for _ in range(cfg.sub_layers):
        rows, valid_rows = conv_length(rows), conv_length(valid_rows)
    return frames, valid, rows, valid_rows


def _device_tensor(device, value, dtype=None, layout=None):
    import ttnn

    return ttnn.from_torch(
        value.contiguous(),
        dtype=dtype or ttnn.float32,
        layout=layout or ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def stored_dtype(tensor):
    """The ttnn dtype that holds a stored tensor exactly: float32 or bfloat16 as stored."""
    import ttnn

    if tensor.dtype == torch.float32:
        return ttnn.float32
    if tensor.dtype == torch.bfloat16:
        return ttnn.bfloat16
    raise ParakeetError(f"unsupported stored dtype {tensor.dtype}")


def pack(w):
    """A PyTorch [out, in] matrix as a host ttnn tile tensor [in, out] at its stored dtype."""
    import ttnn

    return ttnn.as_tensor(w.T.contiguous(), dtype=stored_dtype(w), layout=ttnn.TILE_LAYOUT)


def split(x):
    """x as bf16 high and low parts whose sum carries 16 mantissa bits of an fp32 tensor."""
    import ttnn

    hi = ttnn.typecast(x, ttnn.bfloat16)
    lo = ttnn.typecast(ttnn.subtract(x, ttnn.typecast(hi, ttnn.float32)), ttnn.bfloat16)
    return hi, lo


def split_product(x, parts, device):
    """fp32 x @ (hi + lo) as three bf16 matmuls accumulated in fp32 (the lo * lo term dropped)."""
    import ttnn

    cfg = ops.compute_config("hifi4", matmul=True, device=device)
    xh, xl = split(x)
    wh, wl = parts
    total = None
    for a, b in ((xh, wh), (xh, wl), (xl, wh)):
        p = ttnn.matmul(a, b, compute_kernel_config=cfg, dtype=ttnn.float32)
        total = p if total is None else ttnn.add(total, p)
    return total


def arange(device, start, stop, step=1, shape=None):
    """start, start + step, ... below stop as a float32 tile tensor of `shape` (one row default)."""
    import ttnn

    values = ttnn.typecast(
        ttnn.moreh_arange(start, stop, step, device, dtype=ttnn.int32), ttnn.float32
    )
    return ttnn.to_layout(
        ttnn.reshape(values, shape or (1, len(range(start, stop, step)))), ttnn.TILE_LAYOUT
    )


class Features:
    """Pre-emphasis, the centered 512-point Hann STFT power, Slaney log-mel and per-feature
    normalization over the valid frames, as transformers' ParakeetFeatureExtractor computes them.

    Pre-emphasis is folded into the DFT: frame k reads 640 samples starting one sample before its
    window, and the rows of the second half (each sample's predecessor term) are masked where the
    current sample lies past the end of the audio, where the extractor zeroes it."""

    def __init__(self, device, mels):
        import ttnn

        self.device, self.mels = device, mels
        m = arange(device, -1, FRAME_SPAN - 1, shape=(FRAME_SPAN, 1))  # window sample of row j
        k = arange(device, 0, BINS)
        phase = ttnn.multiply(ttnn.remainder(ttnn.multiply(m, k), float(NFFT)), math.tau / NFFT)
        i = ttnn.subtract(m, float((NFFT - WIN) // 2))
        inside = ttnn.typecast(
            ttnn.logical_and(ttnn.ge(i, 0.0), ttnn.lt(i, float(WIN))), ttnn.float32
        )
        hann = ttnn.multiply(
            ttnn.add(ttnn.multiply(ttnn.cos(ttnn.multiply(i, math.tau / (WIN - 1))), -0.5), 0.5),
            inside,
        )
        cur_re = ttnn.multiply(hann, ttnn.cos(phase))  # rows j: window sample j - 1
        cur_im = ttnn.neg(ttnn.multiply(hann, ttnn.sin(phase)))
        # The predecessor term of window sample j sits at frame row j: shift the current rows up.
        zero = ttnn.zeros((1, BINS), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

        def shifted(t):
            return ttnn.concat([ttnn.slice(t, (1, 0), (FRAME_SPAN, BINS)), zero], dim=0)

        basis = []
        for cur in (cur_re, cur_im):
            prev = ttnn.multiply(shifted(cur), -PREEMPHASIS)
            basis.append(split(ttnn.concat([cur, prev], dim=0)))  # [2 * FRAME_SPAN, BINS]
        self.real, self.imag = basis
        mel_max = 15 + 27 * math.log(8) / math.log(6.4)  # Slaney mel of 8 kHz
        mel = ttnn.multiply(arange(device, 0, mels + 2), mel_max / (mels + 1))
        edges = ttnn.reshape(
            ttnn.where(
                ttnn.le(mel, 15.0),
                ttnn.multiply(mel, 200 / 3),
                ttnn.multiply(
                    ttnn.exp(ttnn.multiply(ttnn.subtract(mel, 15.0), math.log(6.4) / 27)), 1000.0
                ),
            ),
            (1, mels + 2),
        )
        left, center, right = (ttnn.slice(edges, (0, a), (1, a + mels)) for a in (0, 1, 2))
        hz = ttnn.multiply(ttnn.reshape(k, (BINS, 1)), RATE / NFFT)
        rise = ttnn.divide(ttnn.subtract(hz, left), ttnn.subtract(center, left))
        fall = ttnn.divide(ttnn.subtract(right, hz), ttnn.subtract(right, center))
        triangle = ttnn.maximum(ttnn.minimum(rise, fall), 0.0)
        norm = ttnn.multiply(ttnn.reciprocal(ttnn.subtract(right, left)), 2.0)
        self.filters = split(ttnn.multiply(triangle, norm))  # [BINS, mels]

    def __call__(self, samples):
        """samples [n, channels] float32 at 16 kHz -> [frames, mels] float32 features."""
        import ttnn

        n, channels = samples.shape
        frames, valid = 1 + n // HOP, n // HOP
        rows = frames + 3
        buf = np.zeros((channels, rows * HOP), np.float32)
        buf[:, NFFT // 2 + 1 : NFFT // 2 + 1 + n] = samples.T  # sample i at 257 + i
        signal = _device_tensor(self.device, torch.from_numpy(buf).reshape(channels, rows, HOP))
        if channels > 1:
            signal = ttnn.mean(signal, dim=0, keepdim=True)
        signal = ttnn.to_layout(ttnn.reshape(signal, (rows, HOP)), ttnn.ROW_MAJOR_LAYOUT)
        span = ttnn.concat(
            [ttnn.slice(signal, (d, 0), (d + frames, HOP)) for d in range(FRAME_SPAN // HOP)],
            dim=-1,
        )
        span = ttnn.to_layout(span, ttnn.TILE_LAYOUT)  # [frames, 640]: samples 160k - 257 + j
        k = arange(self.device, 0, frames, shape=(frames, 1))
        j = arange(self.device, 0, FRAME_SPAN)
        # The predecessor term of window sample j belongs to sample 160k + j - 256.
        current = ttnn.add(ttnn.multiply(k, float(HOP)), j)
        tail = ttnn.typecast(ttnn.lt(current, float(n + NFFT // 2)), ttnn.float32)
        x = ttnn.concat([span, ttnn.multiply(span, tail)], dim=-1)
        re = split_product(x, self.real, self.device)
        im = split_product(x, self.imag, self.device)
        power = ttnn.add(ttnn.multiply(re, re), ttnn.multiply(im, im))
        log = ttnn.log(ttnn.add(split_product(power, self.filters, self.device), LOG_GUARD))
        mask = ttnn.typecast(ttnn.lt(k, float(valid)), ttnn.float32)  # [frames, 1]
        mean = ttnn.multiply(ttnn.sum(ttnn.multiply(log, mask), dim=0, keepdim=True), 1.0 / valid)
        centered = ttnn.multiply(ttnn.subtract(log, mean), mask)
        var = ttnn.multiply(
            ttnn.sum(ttnn.multiply(centered, centered), dim=0, keepdim=True), 1.0 / (valid - 1)
        )
        scale = ttnn.reciprocal(ttnn.add(ttnn.sqrt(var), FEATURE_EPS))
        return ttnn.multiply(centered, scale)


def _strided_taps(x, rows, cols):
    """The nine (dt, df) taps of a 3x3 stride-2 pad-1 convolution over the first two dims of a
    row-major x, each [rows, cols, ...]: x is padded by one leading row and column here."""
    import ttnn

    shape = list(x.shape)  # a ttnn Shape takes int indices only
    lead = [(1, 2 * rows - shape[0]), (1, 2 * cols - shape[1])]
    pad = [(a, max(b, 0)) for a, b in lead] + [(0, 0)] * (len(shape) - 2)
    x = ttnn.pad(x, pad, 0.0)
    rest = shape[2:]
    taps = []
    for dt in range(3):
        for df in range(3):
            begin = [dt, df] + [0] * len(rest)
            end = [dt + 2 * rows - 1, df + 2 * cols - 1, *rest]
            taps.append(ttnn.slice(x, begin, end, [2, 2] + [1] * len(rest)))
    return taps


def _keep_rows(x, keep):
    """Zero the rows of x (row-major or tile, leading dim) from keep on."""
    import ttnn

    shape = list(x.shape)  # a ttnn Shape takes int indices only
    if keep >= shape[0]:
        return x
    kept = ttnn.slice(x, [0] * len(shape), [keep, *shape[1:]])
    return ttnn.pad(kept, [(0, shape[0] - keep)] + [(0, 0)] * (len(shape) - 1), 0.0)


class Subsampling:
    """Conv2d(1 -> C, 3x3, s2) + ReLU, then (depthwise 3x3 s2, pointwise 1x1, ReLU) per further
    halving, masking time rows past each valid length, and the linear map of (C x mels / 8)."""

    def __init__(self, model):
        ex, dev, c = model.export, model.device, model.cfg
        p = ENCODER + "subsampling."
        self.cfg, self.device = c, dev
        first = ex.get(p + "layers.0.weight")  # [C, 1, 3, 3]
        self.first = _device_tensor(
            dev, first.reshape(c.channels, 9).T.contiguous(), stored_dtype(first)
        )
        self.first_bias = model.vector(p + "layers.0.bias")
        self.stages = []
        index = 2
        for _ in range(c.sub_layers - 1):
            dw = ex.get(f"{p}layers.{index}.weight")  # [C, 1, 3, 3]
            taps = [
                _device_tensor(
                    dev, dw[:, 0, dt, df].reshape(1, 1, -1).contiguous(), stored_dtype(dw)
                )
                for dt in range(3)
                for df in range(3)
            ]
            pw = ex.get(f"{p}layers.{index + 1}.weight").flatten(1)  # [C, C]
            self.stages.append(
                (
                    taps,
                    _device_tensor(dev, ex.get(f"{p}layers.{index}.bias").reshape(1, 1, -1)),
                    model.matrix(pw),
                    model.vector(f"{p}layers.{index + 1}.bias"),
                )
            )
            index += 3
        # transformers flattens (channel, frequency); the device keeps (frequency, channel).
        w = ex.get(p + "linear.weight")
        f = c.mels >> c.sub_layers
        w = w.reshape(w.shape[0], c.channels, f).transpose(1, 2).reshape(w.shape[0], -1)
        self.linear = model.matrix(w)
        self.linear_bias = model.vector(p + "linear.bias")
        self.mm = ops.compute_config("hifi4", matmul=True, device=dev)

    def __call__(self, features, valid):
        """features [frames, mels] float32 tile -> [rows, dim] float32 tile."""
        import ttnn

        c = self.cfg
        rows, f = features.shape[0], c.mels
        length = valid
        x = ttnn.to_layout(features, ttnn.ROW_MAJOR_LAYOUT)
        rows, f, length = conv_length(rows), f // 2, conv_length(length)
        taps = _strided_taps(x, rows, f)  # nine [rows, f]
        # [rows, (tap, f)] -> [rows, f, tap] -> one matmul with [tap, C]
        patches = ttnn.reshape(ttnn.concat(taps, dim=-1), (rows, 9, f))
        patches = ttnn.permute(ttnn.to_layout(patches, ttnn.TILE_LAYOUT), (0, 2, 1))
        patches = ttnn.reshape(patches, (rows * f, 9))
        y = ttnn.linear(
            patches,
            self.first,
            bias=self.first_bias,
            compute_kernel_config=self.mm,
            dtype=ttnn.float32,
        )
        y = ttnn.relu(_keep_rows(ttnn.reshape(y, (rows, f, c.channels)), length))
        for taps_w, bias, pw, pw_bias in self.stages:
            x = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
            rows, f, length = conv_length(rows), f // 2, conv_length(length)
            acc = None
            for tap, w in zip(_strided_taps(x, rows, f), taps_w, strict=True):
                term = ttnn.multiply(ttnn.to_layout(tap, ttnn.TILE_LAYOUT), w)
                acc = term if acc is None else ttnn.add(acc, term)
            y = _keep_rows(ttnn.add(acc, bias), length)
            y = ttnn.linear(
                ttnn.reshape(y, (rows * f, c.channels)),
                pw,
                bias=pw_bias,
                compute_kernel_config=self.mm,
                dtype=ttnn.float32,
            )
            y = ttnn.relu(_keep_rows(ttnn.reshape(y, (rows, f, c.channels)), length))
        y = ttnn.reshape(y, (rows, f * c.channels))
        return ttnn.linear(
            y, self.linear, bias=self.linear_bias, compute_kernel_config=self.mm, dtype=ttnn.float32
        )


class Block:
    """One Conformer block: FF/2, relative-position self-attention, GLU depthwise convolution with
    batch norm, FF/2, then the output norm."""

    def __init__(self, model, index):
        import ttnn

        ex, dev, c = model.export, model.device, model.cfg
        p = f"{ENCODER}layers.{index}."
        self.model, self.cfg = model, c
        self.norms = {
            k: model.norm(p + "norm_" + k)
            for k in ("feed_forward1", "self_att", "conv", "feed_forward2", "out")
        }
        self.ff = [
            (
                model.matrix(ex.get(f"{p}{k}.linear1.weight")),
                model.matrix(ex.get(f"{p}{k}.linear2.weight")),
            )
            for k in ("feed_forward1", "feed_forward2")
        ]
        a = p + "self_attn."
        self.qkv = model.matrix(torch.cat([ex.get(f"{a}{n}_proj.weight") for n in "qkv"]))
        self.out = model.matrix(ex.get(a + "o_proj.weight"))
        rel = ex.get(a + "relative_k_proj.weight")  # columns interleave (sin, cos) per frequency
        self.rel = model.matrix(torch.cat([rel[:, 0::2], rel[:, 1::2]], dim=1))
        self.bias_u, self.bias_v = (
            _device_tensor(dev, ex.get(a + b).reshape(1, c.heads, 1, c.head_dim))
            for b in ("bias_u", "bias_v")
        )
        v = p + "conv."
        self.pw1 = model.matrix(ex.get(v + "pointwise_conv1.weight").flatten(1))
        self.pw2 = model.matrix(ex.get(v + "pointwise_conv2.weight").flatten(1))
        dw = ex.get(v + "depthwise_conv.weight")  # [dim, 1, kernel]
        self.taps = [
            _device_tensor(dev, dw[:, 0, t].reshape(1, -1).contiguous(), stored_dtype(dw))
            for t in range(c.kernel)
        ]
        mean, var, gamma, beta = (
            model.vector(v + "norm." + k) for k in ("running_mean", "running_var", "weight", "bias")
        )
        self.bn_scale = ttnn.multiply(gamma, ttnn.rsqrt(ttnn.add(var, NORM_EPS)))
        self.bn_shift = ttnn.subtract(beta, ttnn.multiply(mean, self.bn_scale))

    def _linear(self, x, w):
        import ttnn

        return ttnn.linear(x, w, compute_kernel_config=self.model.mm, dtype=ttnn.float32)

    def _ff(self, x, weights):
        import ttnn

        h = ttnn.silu(self._linear(x, weights[0]))
        return ttnn.multiply(self._linear(h, weights[1]), 0.5)

    def _heads(self, x, rows):
        import ttnn

        c = self.cfg
        return ttnn.permute(ttnn.reshape(x, (1, rows, c.heads, c.head_dim)), (0, 2, 1, 3))

    def attention(self, x, ctx):
        import ttnn

        c, t = self.cfg, x.shape[0]
        qkv = self._linear(x, self.qkv)
        q, k, v = (
            self._heads(ttnn.slice(qkv, (0, i * c.dim), (t, (i + 1) * c.dim)), t) for i in range(3)
        )
        rel = self._heads(self._linear(ctx.positions, self.rel), 2 * t - 1)
        scale = c.head_dim**-0.5
        hi = ops.compute_config("hifi4", matmul=True, device=self.model.device)
        ac = ttnn.matmul(
            ttnn.add(q, self.bias_u),
            k,
            transpose_b=True,
            compute_kernel_config=hi,
            dtype=ttnn.float32,
        )
        bd = ttnn.matmul(
            ttnn.add(q, self.bias_v),
            rel,
            transpose_b=True,
            compute_kernel_config=hi,
            dtype=ttnn.float32,
        )
        bd = relative_shift(bd, c.heads, t)
        scores = ttnn.add(ttnn.multiply(ttnn.add(ac, bd), scale), ctx.key_mask)
        probs = ttnn.softmax(
            scores, dim=-1, numeric_stable=True, compute_kernel_config=ops.compute_config()
        )
        out = ttnn.matmul(probs, v, compute_kernel_config=hi, dtype=ttnn.float32)
        out = ttnn.reshape(ttnn.permute(out, (0, 2, 1, 3)), (t, c.dim))
        return self._linear(out, self.out)

    def convolution(self, x, ctx):
        import ttnn

        c, t = self.cfg, x.shape[0]
        g = self._linear(x, self.pw1)
        glu = ttnn.multiply(
            ttnn.slice(g, (0, 0), (t, c.dim)),
            ttnn.sigmoid(ttnn.slice(g, (0, c.dim), (t, 2 * c.dim))),
        )
        glu = ttnn.multiply(glu, ctx.row_mask)  # padded rows are zero before the depthwise taps
        half = (c.kernel - 1) // 2
        padded = ttnn.pad(ttnn.to_layout(glu, ttnn.ROW_MAJOR_LAYOUT), [(half, half), (0, 0)], 0.0)
        acc = None
        for i, tap in enumerate(self.taps):
            rows = ttnn.to_layout(ttnn.slice(padded, (i, 0), (i + t, c.dim)), ttnn.TILE_LAYOUT)
            term = ttnn.multiply(rows, tap)
            acc = term if acc is None else ttnn.add(acc, term)
        y = ttnn.silu(ttnn.add(ttnn.multiply(acc, self.bn_scale), self.bn_shift))
        return self._linear(y, self.pw2)

    def __call__(self, x, ctx):
        """x [rows, dim] float32 -> [rows, dim]; rows at or past ctx.valid carry no information."""
        import ttnn

        m = self.model
        x = ttnn.add(x, self._ff(m.layer_norm(x, self.norms["feed_forward1"]), self.ff[0]))
        x = ttnn.add(x, self.attention(m.layer_norm(x, self.norms["self_att"]), ctx))
        x = ttnn.add(x, self.convolution(m.layer_norm(x, self.norms["conv"]), ctx))
        x = ttnn.add(x, self._ff(m.layer_norm(x, self.norms["feed_forward2"]), self.ff[1]))
        return m.layer_norm(x, self.norms["out"])


def relative_shift(scores, heads, rows):
    """Transformer-XL's shift of [1, H, T, 2T - 1] position scores to [1, H, T, T]: entry (i, j)
    takes column T - 1 - i + j, the score of relative position i - j."""
    import ttnn

    width = 2 * rows - 1
    x = ttnn.to_layout(scores, ttnn.ROW_MAJOR_LAYOUT)
    x = ttnn.pad(x, [(0, 0), (0, 0), (0, 0), (1, 0)], 0.0)
    x = ttnn.reshape(x, (1, heads, 2 * rows, rows))
    x = ttnn.slice(x, (0, 0, 1, 0), (1, heads, 2 * rows, rows))
    x = ttnn.reshape(x, (1, heads, rows, width))
    x = ttnn.slice(x, (0, 0, 0, 0), (1, heads, rows, rows))
    return ttnn.to_layout(x, ttnn.TILE_LAYOUT)


@dataclass
class Context:
    """What every block of one window shares: its sinusoidal positions and its masks."""

    valid: int
    positions: object  # [2T - 1, dim]: (sin | cos) of positions T - 1 down to 1 - T
    key_mask: object  # [1, 1, 1, T]: 0 for valid keys, MASKED for padding
    row_mask: object  # [T, dim]: 1 for valid rows, 0 for padding


class Parakeet:
    """A Parakeet TDT export on one chip. The default loads everything; a layer check loads the
    encoder blocks in `layers`, the front end (features and subsampling) if `frontend`, and the
    projection, predictor and joint if `decoder`."""

    def __init__(self, export, device, *, layers=None, frontend=None, decoder=None):
        self.export, self.device = export, device
        self.cfg = c = Config.of(export)
        self.mm = ops.compute_config("hifi4", matmul=True, device=device)
        full = layers is None
        selected = range(c.layers) if full else sorted(set(layers))
        for i in selected:
            if not 0 <= i < c.layers:
                raise ValueError(f"encoder layer {i} is not in 0..{c.layers - 1}")
        self.blocks = {i: Block(self, i) for i in selected}
        self._positions = {}
        if full if frontend is None else frontend:
            self.features = Features(device, c.mels)
            self.subsampling = Subsampling(self)
        if full if decoder is None else decoder:
            self._load_decoder()

    def _load_decoder(self):
        import ttnn

        export, device, c = self.export, self.device, self.cfg
        self.projector = self.matrix(export.get("encoder_projector.weight"))
        self.projector_bias = self.vector("encoder_projector.bias")
        d = "decoder."
        table = export.get(d + "embedding.weight")
        if tuple(table.shape) != (c.vocab, c.pred):
            raise ParakeetError("parakeet_tdt: predictor embedding shape")
        self.embedding = _device_tensor(device, table, stored_dtype(table))
        self.lstm = []
        for i in range(c.pred_layers):
            wih = self.matrix(export.get(f"{d}lstm.weight_ih_l{i}"))
            whh = self.matrix(export.get(f"{d}lstm.weight_hh_l{i}"))
            bias = ttnn.add(
                self.vector(f"{d}lstm.bias_ih_l{i}"), self.vector(f"{d}lstm.bias_hh_l{i}")
            )
            self.lstm.append((wih, whh, bias))
        self.pred_out = self.matrix(export.get(d + "decoder_projector.weight"))
        self.pred_out_bias = self.vector(d + "decoder_projector.bias")
        head = export.get("joint.head.weight")
        if head.shape[0] != c.vocab + len(c.durations):
            raise ParakeetError("parakeet_tdt: joint head width")
        self.head = self.matrix(head)
        self.head_bias = self.vector("joint.head.bias")

    # weights -----------------------------------------------------------------------------------
    def matrix(self, w):
        """A stored [out, in] matrix on the device as [in, out] at its stored dtype (exact)."""
        import ttnn

        return ttnn.to_device(pack(w), self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def vector(self, name):
        t = self.export.get(name)
        return _device_tensor(self.device, t.reshape(1, -1), stored_dtype(t))

    def norm(self, prefix):
        return self.vector(prefix + ".weight"), self.vector(prefix + ".bias")

    def layer_norm(self, x, affine):
        import ttnn

        return ttnn.layer_norm(
            x,
            epsilon=NORM_EPS,
            weight=affine[0],
            bias=affine[1],
            compute_kernel_config=ops.compute_config(),
        )

    # encoder -----------------------------------------------------------------------------------
    def context(self, rows, valid):
        """Positions and masks for a window of `rows` encoder rows, `valid` of them real."""
        import ttnn

        c, dev = self.cfg, self.device
        if rows not in self._positions:
            pos = arange(dev, 0, 2 * rows - 1, shape=(2 * rows - 1, 1))
            pos = ttnn.add(ttnn.multiply(pos, -1.0), float(rows - 1))
            freq = arange(dev, 0, c.dim, 2)
            inv = ttnn.exp(ttnn.multiply(freq, -math.log(10000.0) / c.dim))
            angle = ttnn.multiply(pos, inv)  # sin and cos reduce |angle| < T themselves
            self._positions[rows] = ttnn.concat([ttnn.sin(angle), ttnn.cos(angle)], dim=-1)
        j = arange(dev, 0, rows)
        key = ttnn.multiply(ttnn.typecast(ttnn.ge(j, float(valid)), ttnn.float32), MASKED)
        key = ttnn.reshape(key, (1, 1, 1, rows))
        i = arange(dev, 0, rows, shape=(rows, 1))
        row = ttnn.typecast(ttnn.lt(i, float(valid)), ttnn.float32)
        ones = ttnn.ones((1, c.dim), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        return Context(valid, self._positions[rows], key, ttnn.multiply(row, ones))

    def encode(self, samples):
        """samples [n, channels] -> (projected encoder rows [T, pred], T, valid rows)."""
        import ttnn

        c = self.cfg
        n = len(samples)
        _, valid, rows, valid_rows = lengths(n, c)
        features = self.features(samples)
        x = self.subsampling(features, valid)
        if c.input_scale != 1.0:
            x = ttnn.multiply(x, c.input_scale)
        ctx = self.context(rows, valid_rows)
        for block in self.blocks.values():
            x = block(x, ctx)
        projected = ttnn.linear(
            x,
            self.projector,
            bias=self.projector_bias,
            compute_kernel_config=self.mm,
            dtype=ttnn.float32,
        )
        return projected, rows, valid_rows

    # transducer --------------------------------------------------------------------------------
    def initial_state(self):
        """Zero hidden and cell states for every predictor layer, and no predictor output yet."""
        zero = torch.zeros(1, self.cfg.pred)
        return [
            (_device_tensor(self.device, zero), _device_tensor(self.device, zero))
            for _ in range(self.cfg.pred_layers)
        ], None

    def predict(self, token, state):
        """One LSTM predictor step on token (new hidden and cell states, projected output)."""
        import ttnn

        c = self.cfg
        x = ttnn.slice(self.embedding, (token, 0), (token + 1, c.pred))
        new = []
        for (wih, whh, bias), (h, cell) in zip(self.lstm, state, strict=True):
            g = ttnn.add(ttnn.add(self._mm(x, wih), self._mm(h, whh)), bias)

            def gate(i, g=g):
                return ttnn.slice(g, (0, i * c.pred), (1, (i + 1) * c.pred))

            i_, f_, o_ = ttnn.sigmoid(gate(0)), ttnn.sigmoid(gate(1)), ttnn.sigmoid(gate(3))
            cell = ttnn.add(ttnn.multiply(f_, cell), ttnn.multiply(i_, ttnn.tanh(gate(2))))
            h = ttnn.multiply(o_, ttnn.tanh(cell))
            new.append((h, cell))
            x = h
        return new, ttnn.add(self._mm(x, self.pred_out), self.pred_out_bias)

    def _mm(self, x, w):
        import ttnn

        return ttnn.linear(x, w, compute_kernel_config=self.mm, dtype=ttnn.float32)

    def logits(self, projected, frame, out):
        """Joint logits [1, vocab + durations] of encoder row `frame` and predictor output."""
        import ttnn

        e = ttnn.slice(projected, (frame, 0), (frame + 1, self.cfg.pred))
        z = ttnn.relu(ttnn.add(e, out))
        return ttnn.add(self._mm(z, self.head), self.head_bias)

    def pick(self, logits):
        """(token, duration index): the first maximum of each part of the joint logits."""
        import ttnn

        c = self.cfg
        width = c.vocab + len(c.durations)
        flat = ttnn.to_layout(ttnn.reshape(logits, (1, 1, 1, width)), ttnn.ROW_MAJOR_LAYOUT)
        token = ttnn.argmax(ttnn.slice(flat, (0, 0, 0, 0), (1, 1, 1, c.vocab)), dim=3)
        duration = ttnn.argmax(ttnn.slice(flat, (0, 0, 0, c.vocab), (1, 1, 1, width)), dim=3)
        return int(ttnn.to_torch(token).flatten()[0]), int(ttnn.to_torch(duration).flatten()[0])

    def greedy(self, projected, rows, valid, limit=None, check_canceled=None):
        """transformers' greedy TDT search: (ids including blanks, durations)."""
        c = self.cfg
        cap = c.max_symbols * rows - 1 if limit is None else limit
        ids, steps = [], []
        frame, state, out, last = 0, *self.initial_state(), c.blank
        while len(ids) < cap and frame < valid:
            if check_canceled is not None:
                check_canceled()
            if out is None or last != c.blank:
                state, out = self.predict(last, state)
            token, index = self.pick(self.logits(projected, min(frame, rows - 1), out))
            duration = c.durations[index]
            if token == c.blank and duration == 0:
                duration = 1
            ids.append(token)
            steps.append(duration)
            frame += duration
            last = token
            if token == c.eos:
                break
        return ids, steps

    def transcribe_window(self, samples, limit=None, check_canceled=None):
        """Greedy ids (blanks included) for one window of samples [n, channels]."""
        if len(samples) // HOP < 2:  # the feature variance needs two valid frames
            return []
        projected, rows, valid = self.encode(samples)
        return self.greedy(projected, rows, valid, limit, check_canceled)[0]


def text_ids(ids, cfg, pad=None):
    """The ids a transcript decodes: blanks and padding dropped."""
    return [i for i in ids if i != cfg.blank and i != pad and i < cfg.vocab]


def transcribe(path, load_model, on_segment, *, read_audio=None, check_canceled=None):
    """Emit each window's text in order (independent windows of at most 30 s); return seconds."""
    from ..whisper_audio import read_wav, resample

    samples, rate = (read_wav if read_audio is None else read_audio)(path)
    audio_seconds = len(samples) / rate
    if check_canceled is not None:
        check_canceled()
    samples = resample(samples, rate, check_canceled=check_canceled)
    model = tok = None
    for start in range(0, len(samples), WINDOW):
        if check_canceled is not None:
            check_canceled()
        if model is None:
            model, tok = load_model()
        ids = model.transcribe_window(
            samples[start : start + WINDOW], check_canceled=check_canceled
        )
        pad = tok.token_to_id("<pad>") if hasattr(tok, "token_to_id") else None
        text = tok.decode(text_ids(ids, model.cfg, pad), skip_special_tokens=True).strip()
        if text:
            on_segment(" ".join(text.splitlines()))
    return audio_seconds


def matrix_names(cfg, layers=None):
    """The stored matrices the loader packs, in load order (encoder blocks limited to layers)."""
    s = ENCODER + "subsampling."
    names = [s + "layers.0.weight"]
    for k in range(cfg.sub_layers - 1):
        names.append(f"{s}layers.{3 * k + 3}.weight")
    names.append(s + "linear.weight")
    for i in range(cfg.layers) if layers is None else sorted(layers):
        p = f"{ENCODER}layers.{i}."
        for ff in ("feed_forward1", "feed_forward2"):
            names += [f"{p}{ff}.linear1.weight", f"{p}{ff}.linear2.weight"]
        names += [f"{p}self_attn.{n}_proj.weight" for n in ("q", "k", "v", "o", "relative_k")]
        names += [f"{p}conv.pointwise_conv1.weight", f"{p}conv.pointwise_conv2.weight"]
    names.append("encoder_projector.weight")
    for i in range(cfg.pred_layers):
        names += [f"decoder.lstm.weight_ih_l{i}", f"decoder.lstm.weight_hh_l{i}"]
    return names + ["decoder.decoder_projector.weight", "joint.head.weight"]


def check_matrices(export, layers, host, device):
    """Whether every matrix packs at its stored dtype without moving a value: (checked, moved)."""
    moved, names = [], matrix_names(Config.of(export), layers)
    for name in names:
        w = export.get(name).flatten(1)
        if host:
            exact = w.dtype in (torch.float32, torch.bfloat16)
        else:
            import ttnn

            t = pack(w)
            if device is not None:
                t = ttnn.from_device(
                    ttnn.to_device(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                )
            exact = torch.equal(ttnn.to_torch(t), w.T)
        if not exact:
            moved.append(name)
            print(f"MOVED {name} ({w.dtype})", flush=True)
    return len(names), moved
