# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""TinyASR streaming contracts, fixed filter tables and greedy transducer scheduling.

The reference and the device model implement the same three operations: encode, predict
and join. Only token and duration IDs cross back to the scheduler during transcription.
"""

import json
import math
from dataclasses import dataclass

import numpy as np
import torch

from ..whisper_audio import read_wav

RATE = 16000
HOP = 160
CHUNK = 16
STEP = 2 * CHUNK * HOP
FRAMES = 2 * CHUNK + 13
SPAN = (FRAMES - 1) * HOP + 400
LEFT = 128


@dataclass(frozen=True)
class Config:
    language: str
    dims: tuple
    layers: tuple
    factors: tuple
    heads: tuple
    kernels: tuple
    tokens: tuple

    @property
    def zap(self):
        return self.language == "ko"

    @property
    def context(self):
        return 6 if self.zap else 2

    @property
    def classes(self):
        return 3104 if self.zap else 1056  # shared pieces and English, in id order

    @classmethod
    def read(cls, root, data):
        lang = data["text_config"]["lang.0"]
        c = data["runtime_config"]
        if lang == "ko":
            settings = ("TZF7", "zapformer", 1, 3104, 0, 6, 48, 64)
            stacks = (
                (256, 384, 512, 384),
                (3, 4, 12, 4),
                (1, 2, 4, 2),
                (4, 4, 4, 4),
                (31, 31, 0, 31),
            )
            extra = {"dec_conv2_k": 4, "output_downsampling_factor": 2}
        elif lang == "en":
            settings = ("TZF3", "zipformer", 4, 32, 1024, 2, 32, 12)
            stacks = (
                (192, 256, 384, 512, 384, 256),
                (2, 2, 3, 3, 3, 2),
                (1, 2, 4, 8, 4, 2),
                (4, 4, 4, 8, 4, 4),
                (31, 31, 15, 15, 15, 31),
            )
            extra = {
                "pos_dim": 48,
                "blank": 0,
                "decoder_dim": 512,
                "joiner_dim": 512,
                "vocab": 4128,
            }
        else:
            raise ValueError("TinyASR requires ko or en-es-it-pt")
        fmt, arch, n, shared, size, ctx, qd, vd = settings
        required = dict(
            n_langs=n,
            shared=shared,
            lang_size=size,
            context=ctx,
            chunk=CHUNK,
            left_context=LEFT,
            n_stacks=len(stacks[0]),
            **extra,
        )
        for i in range(required["n_stacks"]):
            for key, values in zip(
                (
                    "encoder_dim",
                    "num_encoder_layers",
                    "downsampling_factor",
                    "num_heads",
                    "cnn_module_kernel",
                ),
                stacks,
                strict=True,
            ):
                required[f"{key}.{i}"] = values[i]
            for key, dim in (("query", qd), ("value", vd), ("pos", 4)):
                required[f"{key}_head_dim.{i}"] = dim
        if (
            data["format"] != fmt
            or data["architecture"] != arch
            or any(c.get(k) != v for k, v in required.items())
        ):
            raise ValueError("unsupported TinyASR runtime configuration")
        tokens = json.loads((root / "tokens.json").read_text())
        if (
            not isinstance(tokens, list)
            or len(tokens) != shared + n * size
            or tokens[0] != "<blk>"
            or not all(isinstance(t, str) for t in tokens)
        ):
            raise ValueError("invalid TinyASR tokens.json")
        return cls(lang, *stacks, tuple(tokens))

    def text(self, ids):
        return "".join(self.tokens[i] for i in ids).replace("▁", " ").strip()


def mel_filters():
    """80 Kaldi triangular filters in mel space, FFT bins 0 through 255."""
    m = torch.log1p(torch.arange(256, dtype=torch.float64) * (RATE / 512 / 700))
    lo, hi = math.log1p(20 / 700), math.log1p(7600 / 700)
    u = (m[:, None] - lo) * (81 / (hi - lo))
    return (1 - (u - torch.arange(1, 81)).abs()).clamp_min(0).float()


def basis(zap, t):
    """Fixed relative-lag features, before the per-layer learned projection."""
    lag = torch.arange(1 - 9 * t, t, dtype=torch.float64)[:, None]
    if not zap:
        scale = math.sqrt(48)
        angle = (lag.sign() * scale * torch.log1p(lag.abs() / scale) * (math.tau / 48)).atan()
        phase = angle * torch.arange(1, 25)
        pe = torch.stack((phase.cos(), phase.sin()), -1).flatten(1)
        pe[:, -1] = 1
        return pe.float()
    freq = math.pi * (torch.linspace(math.log(0.001), math.log(1.001), 64).exp() - 0.001)
    freq[0] = 0
    freq = freq.double()
    step = freq.diff()
    left = torch.cat((step[:1], step))
    right = torch.cat((step, step[-1:]))

    # Fourier integral of each asymmetric triangular frequency bin, normalized at zero.
    def phasor(f):
        return torch.polar(torch.ones_like(lag * f), lag * f)

    center = phasor(freq)
    pos = (center - phasor(freq - right)) / right + (center - phasor(freq + left)) / left
    pos = pos * 2 / ((left + right) * lag.square().clamp_min(1))
    pos[lag[:, 0] == 0] = 1
    return torch.cat((pos.real, pos.imag), 1).float()


class PCM:
    """Bounded overlap buffer for arbitrary mono PCM packet sizes."""

    def __init__(self):
        self.tail = np.empty(0, dtype=np.float32)
        self.started = False
        self.finished = False

    def feed(self, samples, *, finish=False):
        if self.finished:
            raise ValueError("stream already finished")
        x = np.asarray(samples, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError("expected mono samples")
        data = np.concatenate((self.tail, x))
        self.finished = finish
        if finish and data.size:
            # Flush one second. The final frame center may lie on the last sample.
            data = np.pad(data, (0, RATE + 200))
        if not self.started and data.size >= 120:
            data = np.pad(data, (120, 0), mode="symmetric")
            self.started = True
        start = 0
        while start + SPAN <= len(data):
            yield data[start : start + SPAN]
            start += STEP
        self.tail = data[start:].copy() if not finish else np.empty(0, dtype=np.float32)


def windows(samples):
    yield from PCM().feed(samples, finish=True)


def audio(path, reader=read_wav):
    samples, rate = reader(path)
    if rate != RATE or samples.shape[1] != 1:
        raise ValueError("TinyASR needs a mono 16 kHz WAV")
    return samples[:, 0]


class Stream:
    """Per-stream caches. The caller may interleave streams sharing one model."""

    def __init__(self, model):
        self.model = model
        self.buffer = PCM()
        self.state = {}
        self.context = [0] * model.cfg.context
        self.prediction = None
        self.skip = 0
        self.chunks = 0
        self.ids = []

    def accept(self, samples, *, finish=False, check_canceled=None):
        """Return new token IDs, retaining predictor state and any partial window."""
        emitted = []
        for pcm in self.buffer.feed(samples, finish=finish):
            emitted.extend(self.step(pcm, check_canceled=check_canceled))
        return emitted

    def step(self, pcm, observe=None, check_canceled=None):
        if len(pcm) != SPAN:
            raise ValueError(f"expected {SPAN} samples")
        m = self.model
        if check_canceled:
            check_canceled()
        enc = m.encode(pcm, self.state, self.chunks, observe)
        self.chunks += 1
        frame = self.skip
        runs = 0
        emitted = []
        while frame < CHUNK // 2:
            if check_canceled:
                check_canceled()
            if self.prediction is None:
                self.prediction = m.predict(self.context)
            if observe:
                observe("predictor", self.prediction)
            token, advance = m.join(enc, frame, self.prediction, observe)
            if token:
                self.ids.append(token)
                emitted.append(token)
                self.context = self.context[1:] + [token]
                self.prediction = None
            if advance == 0:
                runs += 1
                if runs == (5 if m.cfg.zap else 3):
                    advance = 1
            if advance:
                runs = 0
                frame += advance
        self.skip = frame - CHUNK // 2
        return emitted


def transcribe(model, samples, language=None, check_canceled=None):
    if language is not None and language != model.cfg.language:
        raise ValueError(f"this TinyASR pack supports {model.cfg.language}")
    stream = Stream(model)
    stream.accept(samples, finish=True, check_canceled=check_canceled)
    return model.cfg.text(stream.ids)


class Transducer:
    """Streaming graph shared by the native Torch oracle and TTNN.

    Each backend supplies tensor operations, including moving windows and grouped
    convolutions. No state is shared between streams except immutable weights.
    """

    def norm(self, x, p):
        if self.cfg.zap:
            eps = self.w(p + ".eps")
            return x * self.w(p + ".scale") * self.rsqrt(self.mean_square(x) + eps * eps)
        return (
            x
            * self.exp(self.w(p + ".log_scale"))
            * self.rsqrt(self.mean_square(x - self.w(p + ".bias")))
        )

    def history(self, state, key, x, n, keep=None):
        old = state.get(key)
        if old is None:
            old = self.zeros(n, x.shape[1])
        y = self.cat([old, x], 0)
        start = x.shape[0] if keep is None else keep
        state[key] = self.rows(y, start, n)
        return y

    def embed(self, x, state):
        zap = self.cfg.zap
        p = "encoder_embed."
        for j, (k, stride) in enumerate(
            zip((0, 3, 5) if zap else (0, 4, 7), ((1, 1), (2, 2), (1, 2)), strict=True)
        ):
            x = self.activation(self.conv2(x, p + f"conv.{k}", stride, int(j == 0)))
        # ConvNeXt caches three frames BEFORE the three frames of lookahead.
        q = p + "convnext."
        x = self.history(state, q, self.reshape(x, (19, 19 * 128)), 3, 16)
        residual = self.rows(x, 3, 16)
        y = self.conv2(self.reshape(x, (22, 19, 128)), q + "depthwise_conv", (1, 1), 3)
        y = self.linear(self.reshape(y, (304, 128)), q + "pointwise_conv1")
        y = self.linear(self.activation(y, left=True), q + "pointwise_conv2")
        y = self.reshape(y, (16, 19 * 128)) + residual
        y = self.linear(y, p + "out")
        y = y * 0.15 if zap else self.norm(y, p + "out_norm")
        return y + self.w("lang_embed.weight")

    def attention(self, x, state, chunks, h, p):
        zap = self.cfg.zap
        t = x.shape[0]
        d = h * (48 if zap else 32)
        if zap:
            x = self.norm(x, p + ".in_norm")
        qkp = self.linear(x, p + (".qkp_in_proj" if zap else ".in_proj"))
        q, k, qp = self.parts(qkp, [d, d, 4 * h])
        k = self.history(state, p + ".key", k, 8 * t)
        scores = self.mm(self.heads(q, h), self.transpose(self.heads(k, h)))
        if zap:
            scores = scores * (48**-0.5)
        rel = self.relative(p, t, h)
        pos = self.mm(self.heads(qp, h), self.transpose(self.heads(rel, h)))
        return self.attention_weights(scores, pos, min(chunks, 8))

    def context(self, att, x, state, p):
        h, t, _ = att.shape
        x = self.history(state, p, x, 8 * t)
        return self.merge(self.mm(att, self.heads(x, h)))

    def feed(self, x, p, i):
        q = p + f".feed_forward{i}"
        y = self.linear(x, q + ".in_proj")
        y = self.silu(y) if self.cfg.zap else self.activation(y, left=True)
        return x + self.linear(y, q + ".out_proj")

    def running_sum(self, x, state, p, initial=None):
        y = self.cumulative(x)
        old = state.get(p, initial)
        if old is not None:
            y = y + old
        state[p] = self.rows(y, y.shape[0] - 1, 1)
        return y

    def weighted_mean(self, x, state, chunks, p):
        y = self.running_sum(x, state, p + ".mean")
        return (
            y
            * self.reciprocal(self.counts(x.shape[0], chunks))
            * self.w(p + ".weighted_mean.weights")
        )

    def zap_layer(self, orig, state, chunks, p, i):
        q = p + ".self_attn"
        att = self.attention(orig, state, chunks, self.cfg.heads[i], q)
        x = self.feed(orig, p, 1)
        a, b, c = self.split(self.linear(x, q + ".vg_in_proj"), 3)
        v = a * self.sigmoid(b)
        y = self.context(att, v, state, q + ".value") + self.weighted_mean(v, state, chunks, q)
        x = x + self.linear(y * self.sigmoid(c), q + ".out_proj")
        if self.cfg.kernels[i]:
            q = p + ".conv_module"
            a, b = self.split(self.linear(x * 3.0, q + ".in_proj"), 2)
            y = self.depthwise(self.history(state, q, a, 30), q + ".depthwise_conv")
            y = self.silu((y + self.weighted_mean(a, state, chunks, q)) * self.sigmoid(b))
            x = self.feed(x + self.linear(y, q + ".out_proj"), p, 2)
        x = orig + (x - orig) * 0.25
        q = p + ".norm"
        ballast = self.absolute(self.w(q + ".ballast_frames")) * 100.0
        rms = self.w(q + ".ballast_rms")
        stats = self.running_sum(self.mean_square(x), state, q, ballast * rms * rms)
        length = self.counts(x.shape[0], chunks) + ballast
        factor = self.sqrt(length * self.reciprocal(stats)) * self.w(q + ".scale") + self.w(
            q + ".offset"
        )
        return self.clip(x * factor)

    def zip_layer(self, orig, state, chunks, p, i):
        t = orig.shape[0]
        att = self.attention(orig, state, chunks, self.cfg.heads[i], p + ".self_attn_weights")
        x = self.feed(orig, p, 1)
        q = p + ".nonlin_attention"
        a, b, c = self.split(self.linear(x, q + ".in_proj"), 3)
        y = self.mm(self.first_head(att), self.history(state, q, self.tanh(a) * b, 8 * t))
        x = x + self.linear(y * c, q + ".out_proj")
        for n in (1, 2):
            q = p + f".self_attn{n}"
            y = self.context(att, self.linear(x, q + ".in_proj"), state, q)
            x = x + self.linear(y, q + ".out_proj")
            q = p + f".conv_module{n}"
            a, b = self.split(self.linear(x, q + ".in_proj"), 2)
            g = a * self.sigmoid(b)
            r = q + ".depthwise_conv"
            pad = self.cfg.kernels[i] // 2
            y = self.depthwise(self.history(state, r, g, pad), r + ".causal_conv")
            z = self.depthwise(g, r + ".chunkwise_conv", pad)
            y = y + z * self.chunk_scale(r + ".chunkwise_conv_scale", t)
            x = self.feed(x + self.linear(self.activation(y), q + ".out_proj"), p, n + 1)
            if n == 1:
                x = orig + (x - orig) * self.w(p + ".bypass_mid.bypass_scale")
        return orig + (self.norm(x, p + ".norm") - orig) * self.w(p + ".bypass.bypass_scale")

    def encode(self, pcm, state, chunks, observe=None):
        x = self.features(pcm)
        if observe:
            observe("features", x)
        x = self.embed(self.reshape(x, (45, 80, 1)), state)
        if observe:
            observe("subsampling", x)
        outputs = []
        for i, ds in enumerate(self.cfg.factors):
            p = f"encoder.encoders.{i}"
            t = CHUNK // ds
            if self.cfg.zap:
                orig = x
                scale = (ds * 256) ** -0.5 / 0.3
                x = self.linear(self.reshape(x, (t, ds * 256)), p + ".proj") * scale
                bypass = x * self.scalar(p + ".residual_scales", 0)
                x = x * self.w(p + ".input_scale")
                for j in range(self.cfg.layers[i]):
                    x = self.zap_layer(x, state, chunks, p + f".layers.{j}", i)
                    if observe:
                        observe(f"stack.{i}.layer.{j}", x)
                    bypass = bypass + x * self.scalar(p + ".residual_scales", j + 1)
                x = orig + self.reshape(self.unproject(bypass, p + ".proj") * scale, (16, 256))
            else:
                d = self.cfg.dims[i]
                if d > x.shape[1]:
                    x = self.cat([x, self.zeros(16, d - x.shape[1])], 1)
                elif d < x.shape[1]:
                    x = self.cols(x, 0, d)
                orig = x
                q = p
                if ds > 1:
                    x = self.down(x, p + ".downsample.bias", ds)
                    q = p + ".encoder"
                for j in range(self.cfg.layers[i]):
                    x = self.zip_layer(x, state, chunks, q + f".layers.{j}", i)
                    if observe:
                        observe(f"stack.{i}.layer.{j}", x)
                if ds > 1:
                    x = orig + (self.up(x, ds) - orig) * self.w(p + ".out_combiner.bypass_scale")
                outputs.append(x)
            if observe:
                observe(f"stack.{i}", x)
        if self.cfg.zap:
            x = self.norm(self.reshape(x, (8, 512)), "encoder.out_norm")
        else:
            x = self.cat(
                [outputs[5], self.cols(outputs[4], 256, 128), self.cols(outputs[3], 384, 128)], 1
            )
            x = self.down(x, "encoder.downsample_output.bias", 2)
        y = self.linear(x, "joiner.encoder_proj")
        if observe:
            observe("encoder", x)
            observe("projection", y)
        return y

    def predict(self, context):
        h = self.predictor_conv(context)
        if self.cfg.zap:
            z = self.depthwise(h, "decoder.conv2_dw")
            a, b = self.split(self.linear(z, "decoder.conv2_in"), 2)
            y = self.linear(a * self.silu(b), "decoder.conv2_out")
            h = self.rows(h, 3, 1) + self.w("decoder.conv2_gate.g") * y + self.w("lang_dec.weight")
        return self.linear(h, "joiner.decoder_proj")

    def join(self, enc, frame, pred, observe=None):
        y = self.tanh(self.rows(enc, frame, 1) + pred)
        logits = self.linear(y, "joiner.output_linear")
        if observe:
            observe("joiner", logits)
        token = self.argmax(logits)
        if not self.cfg.zap:
            return token, int(token == 0)
        dur = self.linear(y, "joiner.duration_linear")
        if observe:
            observe("duration", dur)
        start = int(token == 0)
        return token, start + self.argmax(self.cols(dur, start, 5 - start))

    def split(self, x, n):
        return self.parts(x, [x.shape[1] // n] * n)

    def parts(self, x, widths):
        assert sum(widths) == x.shape[1]
        start = 0
        parts = []
        for width in widths:
            parts.append(self.cols(x, start, width))
            start += width
        return parts
