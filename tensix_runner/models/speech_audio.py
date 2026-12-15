# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The 12 Hz Qwen speech tokenizer and mono WAV transport.

Time-domain device activations have shape [1,1,time,channels]. Convolution consumes only valid
rows. A bounded decoder chunk can transiently reach 624,000 samples including its left context.
"""

import math
import struct
import wave
from contextlib import nullcontext
from pathlib import Path

import torch

from .. import ops
from .qwen3_tts import DeviceRope, Linear, SpeechStack, data_tensor, lookup, padded, rows, tile

RATE = 24000


def read_wav(path):
    """Read mono 24 kHz RIFF PCM16 or IEEE float32 samples, preserving the input sample type."""
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise NotImplementedError("reference audio must be a little-endian RIFF WAV")
    fmt = body = None
    end = 8 + struct.unpack_from("<I", raw, 4)[0]
    if end > len(raw):
        raise ValueError("truncated reference WAV")
    pos = 12
    while pos + 8 <= end:
        tag, size = struct.unpack_from("<4sI", raw, pos)
        pos += 8
        next_chunk = pos + size + (size & 1)
        if next_chunk > end:
            raise ValueError("truncated WAV chunk")
        if tag == b"fmt " and size >= 16:
            fmt = struct.unpack_from("<HHIIHH", raw, pos)
        elif tag == b"data":
            body = raw[pos : pos + size]
        pos = next_chunk
    if pos != end:
        raise ValueError("incomplete reference WAV chunk header")
    if fmt not in ((1, 1, 24000, 48000, 2, 16), (3, 1, 24000, 96000, 4, 32)):
        raise NotImplementedError("reference WAV requires mono 24 kHz PCM16 or IEEE float32")
    if not body or len(body) % fmt[4]:
        raise ValueError("empty or incomplete reference WAV samples")
    return torch.frombuffer(bytearray(body), dtype=torch.int16 if fmt[0] == 1 else torch.float32)


def read_reference_wav(path):
    samples = read_wav(path)
    # The speaker encoder reflects up to four mel frames on each side, at a 256-sample hop.
    minimum = 5 * 256
    if len(samples) < minimum:
        raise ValueError(f"reference audio must contain at least {minimum} samples")
    return samples


def samples_on_device(device, samples):
    import ttnn

    integer = samples.dtype == torch.int16
    value = data_tensor(
        device,
        samples.reshape(1, 1, -1, 1).to(torch.int32) if integer else samples.reshape(1, 1, -1, 1),
        dtype=ttnn.int32 if integer else ttnn.float32,
    )
    return ttnn.typecast(value, ttnn.float32) / 32768 if integer else value


def pcm_bytes(waveform):
    """Round and saturate on device before serializing the signed little-endian words."""
    import ttnn

    if waveform is None:
        return b""
    samples = ttnn.typecast(waveform, ttnn.float32)
    pcm = ttnn.clamp(
        ttnn.round(ttnn.clamp(samples, min=-1.0, max=1.0) * 32768), min=-32768.0, max=32767.0
    )
    return ttnn.to_torch(ttnn.typecast(pcm, ttnn.int32)).reshape(-1).numpy().astype("<i2").tobytes()


def write_wav(path, pcm):
    with (
        nullcontext(path) if hasattr(path, "write") else Path(path).open("wb") as stream,
        wave.open(stream, "wb") as out,
    ):
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(pcm)


def chunks(frames):
    """(first input frame, exclusive end, overlapping frames to discard) of each 300-frame chunk."""
    for start in range(0, frames, 300):
        overlap = min(start, 25)
        yield start - overlap, min(start + 300, frames), overlap


def causal_padding(length, kernel, stride, dilation):
    """Zeros to the left and right, giving ceil(length / stride) output rows."""
    return dilation * (kernel - 1) + 1 - stride, (-length) % stride


def reflect(x, left, right):
    import ttnn

    if left == right == 0:
        return x
    if max(left, right) >= x.shape[2]:
        raise ValueError("reference audio is too short for reflect padding")

    def reversed_rows(last, count):
        offsets = axis(x.device(), count, (1, 1, 1, count))
        indices = ttnn.typecast(last - offsets, ttnn.uint32)
        table = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (x.shape[2], x.shape[3]))
        return lookup(table, indices)

    parts = []
    if left:
        parts.append(reversed_rows(left, left))
    parts.append(x)
    if right:
        parts.append(reversed_rows(x.shape[2] - 2, right))
    return ttnn.concat(parts, 2)


class AudioWeights:
    """Stored bf16 convolution and pointwise weights, with the device layout chosen by the op."""

    def __init__(self, ex, device):
        self.ex, self.device = ex, device
        self.linears, self.ch_vectors = {}, {}

    def vector(self, key):
        if key not in self.ch_vectors:
            self.ch_vectors[key] = data_tensor(self.device, self.ex.get(key).reshape(1, 1, 1, -1))
        return self.ch_vectors[key]

    def linear(self, x, name):
        if name not in self.linears:
            self.linears[name] = Linear(self.ex, self.device, name)
        return self.linears[name](x)

    def conv(self, x, name, *, stride=1, dilation=1, groups=1, transpose=False, padding="zero"):
        """Cross-correlate stored taps, or scatter transposed-convolution taps in stored order."""
        import ttnn

        weight = self.ex.get(name + ".weight")
        cin, n = x.shape[-1], x.shape[-2]
        cout = weight.shape[1] * groups if transpose else weight.shape[0]
        kernel = weight.shape[-1]
        bias = self.ex.get(name + ".bias") if name + ".bias" in self.ex.weight_map else None
        options = {
            "device": self.device,
            "batch_size": 1,
            "in_channels": cin,
            "out_channels": cout,
            "groups": groups,
            "dtype": ttnn.bfloat16,
            "bias_tensor": ttnn.from_torch(bias.reshape(1, 1, 1, -1)) if bias is not None else None,
            "compute_config": ops.compute_config("hifi4", matmul=True, device=self.device),
            # Each shape's sliding-window configuration stays cached with its program. In L1_SMALL (24 KiB by
            # default) it ran out within one utterance over about 5 s, or after a few lengths on one device.
            "conv_config": ttnn.Conv2dConfig(config_tensors_in_dram=True),
        }
        if transpose:
            y = ttnn.conv_transpose2d(
                input_tensor=x,
                weight_tensor=ttnn.from_torch(weight.unsqueeze(2)),
                input_height=1,
                input_width=n,
                kernel_size=(1, kernel),
                stride=(1, stride),
                padding=(0, 0),
                mirror_kernel=True,
                **options,
            )
            length = n * stride
        else:
            left, right = causal_padding(n, kernel, stride, dilation)
            conv_padding = (left, right) if padding == "zero" else 0
            if padding == "reflect":
                x = reflect(x, left // 2, left - left // 2)
            elif padding == "replicate":
                edges = [rows(x, 0, 1)] * left + [x] + [rows(x, n - 1, n)] * right
                x = ttnn.concat(edges, dim=2)
            y = ttnn.conv1d(
                input_tensor=x,
                weight_tensor=ttnn.from_torch(weight),
                input_length=x.shape[2],
                kernel_size=kernel,
                stride=stride,
                padding=conv_padding,
                dilation=dilation,
                **options,
            )
            length = (n + stride - 1) // stride
        y = ttnn.to_layout(ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG), ttnn.TILE_LAYOUT)
        return y[:, :, :length, :cout]

    def norm(self, x, name, eps):
        import ttnn

        # Channel LayerNorm with bias, including non-tile-aligned logical time.
        return ttnn.layer_norm(x, epsilon=eps) * self.vector(name + ".weight") + self.vector(
            name + ".bias"
        )

    def codebook(self, name, sum_key):
        """Normalize the stored statistics in fp32. Zero-usage rows divide by the specified floor."""
        import ttnn

        total = data_tensor(self.device, self.ex.get(name + "." + sum_key), dtype=ttnn.float32)
        usage = data_tensor(
            self.device, self.ex.get(name + ".cluster_usage").reshape(-1, 1), dtype=ttnn.float32
        )
        return total / ttnn.clamp(usage, min=1e-5)


class Vocoder(AudioWeights):
    """Decode the split RVQ, eight windowed layers and six time expansions entirely on TT-NN."""

    def __init__(self, export, device):
        super().__init__(export.codec, device)
        self.stack = SpeechStack(export, device, "codec-decoder", tile(325))
        self.books = {}

    def rvq(self, codes):
        import ttnn

        branches = []
        for branch, groups in (("first", range(1)), ("rest", range(1, 16))):
            prefix = "decoder.quantizer.rvq_" + branch
            x = None
            for j, g in enumerate(groups):
                if g not in self.books:
                    self.books[g] = self.codebook(
                        f"{prefix}.vq.layers.{j}._codebook", "embedding_sum"
                    )
                row = lookup(self.books[g], codes[:, :, :, g : g + 1])
                x = row if x is None else x + row
            branches.append(self.conv(ttnn.typecast(x, ttnn.bfloat16), prefix + ".output_proj"))
        return branches[0] + branches[1]

    def snake(self, x, name):
        import ttnn

        alpha = ttnn.exp(self.vector(name + ".alpha"))
        beta = ttnn.exp(self.vector(name + ".beta"))
        return x + ttnn.square(ttnn.sin(alpha * x)) / (beta + 1e-9)

    def chunk(self, codes, observe=None):
        import ttnn

        def keep(name, x):
            if observe is not None:
                observe(name, x)
            return x

        x = keep("rvq", self.rvq(codes))
        x = self.conv(x, "decoder.pre_conv.conv")
        x = self.linear(x, "decoder.pre_transformer.input_proj")
        x = self.linear(self.stack.prompt(x), "decoder.pre_transformer.output_proj")
        for i in range(2):
            name = f"decoder.upsample.{i}"
            x = self.conv(x, name + ".0.conv", stride=2, transpose=True)
            p = name + ".1."
            h = self.norm(self.conv(x, p + "dwconv.conv", groups=x.shape[-1]), p + "norm", 1e-6)
            h = ttnn.gelu(self.linear(h, p + "pwconv1"), variant=ttnn.GeluVariant.Accurate)
            x = keep(name, x + self.linear(h, p + "pwconv2") * self.vector(p + "gamma"))
        x = self.conv(x, "decoder.decoder.0.conv")
        for i, stride in enumerate(self.ex.text_config["upsample_rates"], 1):
            name = f"decoder.decoder.{i}"
            p = name + ".block."
            x = self.conv(self.snake(x, p + "0"), p + "1.conv", stride=stride, transpose=True)
            for j, d in enumerate((1, 3, 9), 2):
                unit = p + str(j)
                h = self.conv(self.snake(x, unit + ".act1"), unit + ".conv1.conv", dilation=d)
                x = x + self.conv(self.snake(h, unit + ".act2"), unit + ".conv2.conv")
            x = keep(name, x)
        x = self.conv(self.snake(x, "decoder.decoder.5"), "decoder.decoder.6.conv")
        return ttnn.clamp(x, min=-1.0, max=1.0)

    def waveforms(self, codes, drop=0):
        """Yield each valid device waveform chunk after trimming its overlap and reference prefix."""
        import ttnn

        if codes is None:
            return
        shape = tuple(codes.shape)
        if len(shape) == 3 and shape[0] == 1:
            shape = (1, *shape)
            codes = ttnn.reshape(codes, shape)
        if len(shape) != 4 or shape[:2] != (1, 1) or shape[-1] != 16:
            raise NotImplementedError("the 12 Hz decoder takes a single sequence of 16 code groups")
        if codes.shape[2] == 0:
            return
        codes = ttnn.typecast(codes, ttnn.int32)
        valid = ttnn.ne(codes[:, :, :, :1], -1)
        count = int(ttnn.to_torch(ttnn.sum(ttnn.typecast(valid, ttnn.float32))).item())
        if (
            count < codes.shape[2]
            and ttnn.to_torch(ttnn.max(ttnn.typecast(valid[:, :, count:, :], ttnn.float32))).item()
        ):
            raise ValueError("invalid padding inside a real speech frame")
        if count == 0:
            return
        codes = rows(codes, 0, count)
        invalid = ttnn.logical_or(ttnn.lt(codes, 0), ttnn.ge(codes, 2048))
        if ttnn.to_torch(ttnn.max(ttnn.typecast(invalid, ttnn.float32))).item():
            raise ValueError("codec ID outside 0..2047 in a real frame")
        if count <= drop:
            return
        for start, end, overlap in chunks(count):
            first = max(overlap, drop - start)
            if first < end - start:
                y = self.chunk(rows(codes, start, end))
                yield rows(y, first * 1920, (end - start) * 1920)

    def decode(self, codes, drop=0):
        """Join aligned chunks on device for waveform comparisons before rounding to PCM16."""
        import ttnn

        pieces = list(self.waveforms(codes, drop))
        if not pieces:
            return None
        return ttnn.concat(pieces, dim=2) if len(pieces) > 1 else pieces[0]


def axis(device, n, shape):
    import ttnn

    return ttnn.to_layout(
        ttnn.reshape(ttnn.arange(0, n, 1, device=device, dtype=ttnn.float32), shape),
        ttnn.TILE_LAYOUT,
    )


def mel_features(samples):
    """Periodic Hann, uncentered real DFT and Slaney-normalized mel power amplitudes on device."""
    import ttnn

    device = samples.device()
    x = reflect(samples, 384, 384)
    frames = 1 + (x.shape[2] - 1024) // 256
    if frames < 1:
        raise ValueError("reference audio has no valid STFT frames")
    hops = ttnn.reshape(rows(x, 0, (frames + 3) * 256), (1, 1, frames + 3, 256))
    windows = ttnn.concat([rows(hops, i, i + frames) for i in range(4)], dim=3)
    sample = axis(device, 1024, (1, 1, 1, 1024))
    windowed = windows * (0.5 - 0.5 * ttnn.cos(sample * (math.tau / 1024)))
    bins = axis(device, 513, (1, 1, 1, 513))
    angle = ttnn.transpose(sample, 2, 3) * bins * (math.tau / 1024)
    compute = ops.compute_config("hifi4", matmul=True, device=device)
    re = ttnn.matmul(windowed, ttnn.cos(angle), compute_kernel_config=compute)
    im = ttnn.matmul(windowed, ttnn.sin(angle), compute_kernel_config=compute)
    magnitude = ttnn.sqrt(ttnn.square(re) + ttnn.square(im) + 1e-9)
    logstep = math.log(6.4) / 27
    mel = axis(device, 130, (1, 1, 1, 130)) * ((15 + math.log(12) / logstep) / 129)
    hz = ttnn.where(ttnn.lt(mel, 15), mel * (200 / 3), 1000 * ttnn.exp((mel - 15) * logstep))
    left, mid, right = hz[:, :, :, :128], hz[:, :, :, 1:129], hz[:, :, :, 2:]
    freq = ttnn.transpose(bins, 2, 3) * (24000 / 1024)
    filters = ttnn.clamp(
        ttnn.minimum((freq - left) / (mid - left), (right - freq) / (right - mid)), min=0.0
    )
    bands = ttnn.matmul(magnitude, filters * (2 / (right - left)), compute_kernel_config=compute)
    return ttnn.typecast(ttnn.log(ttnn.clamp(bands, min=1e-5)), ttnn.bfloat16)


class SpeakerEncoder(AudioWeights):
    """Encode 128 mel bands to the Base talker's native-width ECAPA-TDNN speaker vector."""

    def __call__(self, samples):
        import ttnn

        def conv(x, name, **options):
            return self.conv(x, "speaker_encoder." + name, **options)

        def tdnn(x, name, dilation=1):
            return ttnn.relu(conv(x, name + ".conv", padding="reflect", dilation=dilation))

        x = tdnn(mel_features(samples), "blocks.0")
        outputs = []
        for i, d in enumerate((2, 3, 4), 1):
            p = f"blocks.{i}."
            y = tdnn(x, p + "tdnn1")
            size = y.shape[-1] // 8
            splits = [y[:, :, :, j * size : (j + 1) * size] for j in range(8)]
            for j in range(1, 8):
                a = splits[j] if j == 1 else splits[j] + splits[j - 1]
                splits[j] = tdnn(a, p + f"res2net_block.blocks.{j - 1}", d)
            y = tdnn(ttnn.concat(splits, dim=3), p + "tdnn2")
            scale = ttnn.mean(y, dim=2, keepdim=True)
            scale = ttnn.relu(conv(scale, p + "se_block.conv1"))
            x = x + y * ttnn.sigmoid(conv(scale, p + "se_block.conv2"))
            outputs.append(x)
        x = tdnn(ttnn.concat(outputs, dim=3), "mfa")

        def stats(x, weight=None):
            a = ttnn.typecast(x, ttnn.float32)

            def reduce(v):
                if weight is None:
                    return ttnn.mean(v, dim=2, keepdim=True)
                return ttnn.sum(v * weight, dim=2, keepdim=True)

            mean = reduce(a)
            std = ttnn.sqrt(ttnn.clamp(reduce(ttnn.square(a - mean)), min=1e-12))
            return [ttnn.typecast(k, ttnn.bfloat16) for k in (mean, std)]

        mean, std = stats(x)
        ones = ttnn.ones_like(x)
        h = ttnn.concat([x, ones * mean, ones * std], dim=3)
        weights = ttnn.softmax(
            ttnn.typecast(conv(ttnn.tanh(tdnn(h, "asp.tdnn")), "asp.conv"), ttnn.float32), dim=2
        )
        return conv(ttnn.concat(stats(x, weights), dim=3), "fc")


class ReferenceEncoder(AudioWeights):
    """Encode the reference only for in-context Base prompts, with Mimi's first sixteen groups."""

    def transformer(self, x, cfg):
        import ttnn

        n = x.shape[2]
        size = tile(n)
        if size > cfg["max_position_embeddings"]:
            raise ValueError("Mimi reference exceeds its position limit")
        rope = DeviceRope(self.device, cfg["head_dim"], size, cfg["rope_theta"])
        cos, sin = rope.valid(n)
        x = padded(x)
        for i in range(cfg["num_hidden_layers"]):
            p = f"encoder.encoder_transformer.layers.{i}."
            h = self.norm(x, p + "input_layernorm", cfg["norm_eps"])
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                ttnn.concat([self.linear(h, p + "self_attn." + c + "_proj") for c in "qkv"], dim=3),
                num_heads=cfg["num_attention_heads"],
                num_kv_heads=cfg["num_key_value_heads"],
                transpose_k_heads=False,
            )

            def rotate(t):
                return ttnn.experimental.rotary_embedding_hf(t, cos, sin, is_decode_mode=False)

            y = ttnn.transformer.scaled_dot_product_attention(
                rotate(q),
                rotate(k),
                v,
                is_causal=True,
                sliding_window_size=cfg["sliding_window"],
                scale=cfg["head_dim"] ** -0.5,
                compute_kernel_config=ops.compute_config("hifi4"),
                program_config=ops.sdpa_config(self.device),
            )
            attn = self.linear(ttnn.experimental.nlp_concat_heads(y), p + "self_attn.o_proj")
            x = x + attn * self.vector(p + "self_attn_layer_scale.scale")
            h = self.norm(x, p + "post_attention_layernorm", cfg["norm_eps"])
            y = self.linear(
                ttnn.gelu(self.linear(h, p + "mlp.fc1"), variant=ttnn.GeluVariant.Accurate),
                p + "mlp.fc2",
            )
            x = x + y * self.vector(p + "mlp_layer_scale.scale")
        return rows(x, 0, n)

    def __call__(self, samples):
        import ttnn

        cfg = self.ex.config["encoder_config"]
        n = samples.shape[2]
        x = self.conv(ttnn.typecast(samples, ttnn.bfloat16), "encoder.encoder.layers.0.conv")
        for i, stride in enumerate(reversed(cfg["upsampling_ratios"])):
            p = f"encoder.encoder.layers.{1 + 3 * i}.block."
            h = self.conv(ttnn.elu(x), p + "1.conv")
            x = x + self.conv(ttnn.elu(h), p + "3.conv")
            x = self.conv(ttnn.elu(x), f"encoder.encoder.layers.{3 + 3 * i}.conv", stride=stride)
        x = self.conv(ttnn.elu(x), "encoder.encoder.layers.14.conv")
        x = self.conv(
            self.transformer(x, cfg), "encoder.downsample.conv", stride=2, padding="replicate"
        )
        codes = []
        for tag, num in (("semantic", 1), ("acoustic", 15)):
            p = f"encoder.quantizer.{tag}_residual_vector_quantizer."
            residual = ttnn.typecast(self.conv(x, p + "input_proj"), ttnn.float32)
            for j in range(num):
                book = self.codebook(p + f"layers.{j}.codebook", "embed_sum")
                dot = ttnn.matmul(
                    residual,
                    ttnn.transpose(book, -1, -2),
                    compute_kernel_config=ops.compute_config(
                        "hifi4", matmul=True, device=self.device
                    ),
                )
                distances = ttnn.sum(ttnn.square(residual), dim=-1, keepdim=True) - 2 * dot
                distances = distances + ttnn.reshape(
                    ttnn.sum(ttnn.square(book), dim=-1), (1, 1, 1, -1)
                )
                # TT-NN 0.81.1 exposes argmax. Negating preserves the lowest-ID tie
                # rule for the squared-distance argmin.
                code = ttnn.argmax(
                    ttnn.to_layout(ttnn.neg(distances), ttnn.ROW_MAJOR_LAYOUT), dim=3
                )
                code = ttnn.reshape(ttnn.to_layout(code, ttnn.TILE_LAYOUT), (1, 1, x.shape[2], 1))
                codes.append(ttnn.typecast(code, ttnn.uint32))
                residual = residual - lookup(book, codes[-1])
        return rows(ttnn.concat(codes, dim=3), 0, (n + 1919) // 1920)
