# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host WAV decoding and window scheduling, and Whisper's on-device float32 audio front end."""

import math
import struct
from pathlib import Path

import numpy as np
import torch

from . import ops

RATE = 16000
WINDOW = 480000
FRAMES = 3000
MAX_RESAMPLE_TAPS = 1_000_001
MAX_RESAMPLED_VALUES = 64 * 1024 * 1024  # 256 MiB of float32 samples, across all channels.
RESAMPLE_BLOCK_VALUES = 65536


class ResampleError(ValueError):
    """The WAV would exceed a host allocation limit."""


def read_wav(path):
    """Read interleaved RIFF PCM or IEEE float (including extensible WAV) as [samples, channels]."""
    return decode_wav(Path(path).read_bytes(), path)


def decode_wav(raw, path="<memory>"):
    """Decode WAV bytes received from a file or a speech request."""
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"{path}: expected a little-endian RIFF WAV")
    end = 8 + struct.unpack_from("<I", raw, 4)[0]
    if end > len(raw):
        raise ValueError(f"{path}: truncated WAV")
    pos, fmt, payload = 12, None, None
    while pos + 8 <= end:
        key, size = struct.unpack_from("<4sI", raw, pos)
        pos += 8
        next_chunk = pos + size + (size & 1)
        if next_chunk > end:
            raise ValueError(f"{path}: truncated {key!r} chunk")
        if key == b"fmt ":
            fmt = raw[pos : pos + size]
        elif key == b"data":
            payload = memoryview(raw)[pos : pos + size]
        pos = next_chunk
    if pos != end:
        raise ValueError(f"{path}: incomplete WAV chunk header")
    if fmt is None or len(fmt) < 16 or payload is None:
        raise ValueError(f"{path}: missing WAV fmt or data")
    code, channels, rate, _, align, bits = struct.unpack_from("<HHIIHH", fmt)
    if code == 0xFFFE and len(fmt) >= 40:
        if fmt[28:40] != bytes.fromhex("00001000800000aa00389b71"):
            raise ValueError(f"{path}: unsupported extensible WAV subtype")
        code = struct.unpack_from("<I", fmt, 24)[0]
    if (
        min(channels, rate, align) < 1
        or align != channels * ((bits + 7) // 8)
        or len(payload) % align
    ):
        raise ValueError(f"{path}: invalid WAV rate or frame size")
    if code == 3 and bits in (32, 64):
        values = np.frombuffer(payload, dtype=f"<f{bits // 8}").astype(np.float32)
    elif code == 1 and bits in (8, 16, 24, 32):
        if bits == 8:
            values = np.frombuffer(payload, np.uint8).astype(np.float32) - 128
        elif bits == 24:
            octets = np.frombuffer(payload, np.uint8).astype(np.int32).reshape(-1, 3)
            integers = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
            values = ((integers ^ 0x800000) - 0x800000).astype(np.float32)
        else:
            values = np.frombuffer(payload, dtype=f"<i{bits // 8}").astype(np.float32)
        values /= 2 ** (bits - 1)
    else:
        raise NotImplementedError(f"WAV format {code}, {bits} bits")
    return values.reshape(-1, channels), rate


def resample(samples, rate, *, check_canceled=None):
    """Delay-compensated polyphase sinc with a Kaiser(5) window and zero extension at both ends."""
    if not len(samples):
        return samples
    gcd = math.gcd(rate, RATE)
    up, down = RATE // gcd, rate // gcd
    channels = samples.shape[1]
    length = (len(samples) * up + down - 1) // down
    if max(length, WINDOW) * channels > MAX_RESAMPLED_VALUES:
        raise ResampleError("resampled WAV exceeds the host sample limit")
    if rate == RATE:
        return samples
    width = max(up, down)
    half = 10 * width
    if 2 * half + 1 > MAX_RESAMPLE_TAPS:
        raise ResampleError("WAV sample rate requires too many resampling filter taps")
    radius = half // up + 1
    values_per_frame = (2 * radius + 1) * channels
    if values_per_frame > RESAMPLE_BLOCK_VALUES:
        raise ResampleError("WAV sample rate and channel count exceed the resampling block limit")
    if check_canceled is not None:
        check_canceled()
    ticks = np.arange(-half, half + 1)
    taps = np.sinc(ticks / width) * np.kaiser(len(ticks), 5)
    taps *= up / taps.sum()
    out = np.empty((length, channels), np.float32)
    offsets = np.arange(-radius, radius + 1)
    step = RESAMPLE_BLOCK_VALUES // values_per_frame
    for start in range(0, length, step):
        if check_canceled is not None:
            check_canceled()
        times = np.arange(start, min(start + step, length))[:, None] * down
        index = times // up + offsets
        phase = half + times - index * up
        valid = (index >= 0) & (index < len(samples)) & (phase >= 0) & (phase < len(taps))
        weights = np.where(valid, taps[phase.clip(0, len(taps) - 1)], 0)
        out[start : start + len(times)] = np.einsum(
            "ij,ijc->ic", weights, samples[index.clip(0, len(samples) - 1)]
        )
    return out


def windows(path):
    """Resample each channel once and right-pad only the last partial 30-second window."""
    yield from _windows(*read_wav(path))


def _windows(samples, rate, *, check_canceled=None):
    samples = resample(samples, rate, check_canceled=check_canceled)
    for offset in range(0, len(samples), WINDOW):
        window = samples[offset : offset + WINDOW]
        yield (
            np.pad(window, ((0, WINDOW - len(window)), (0, 0))) if len(window) < WINDOW else window
        )


def transcribe(
    generation, path, language, load_model, on_segment, *, read_audio=None, check_canceled=None
):
    """Emit CLI-formatted segments from independent windows and return the input duration."""
    if language is not None:
        generation.language(language)
    samples, rate = (read_wav if read_audio is None else read_audio)(path)
    audio_seconds = len(samples) / rate
    if check_canceled is not None:
        check_canceled()
    model = None
    for waveform in _windows(samples, rate, check_canceled=check_canceled):
        if check_canceled is not None:
            check_canceled()
        if model is None:
            model, tok = load_model()
        ids = model.free_tokens(waveform, language)
        if check_canceled is not None:
            check_canceled()
        decoded = tok.decode([i for i in ids if i < generation.eos], skip_special_tokens=True)
        text = " ".join(decoded.splitlines()).strip()
        if text:
            on_segment(text)
    return audio_seconds


def fp32_product(x, weight, *, linear=False):
    """Accumulate an FP32 matmul in one-inner-tile pieces when the simulator cannot reload FP32."""
    import ttnn

    multiply = ttnn.linear if linear else ttnn.matmul
    kwargs = {"dtype": ttnn.float32, "compute_kernel_config": ops.compute_config()}
    if not ops.bf16_matmul(x.device()):
        return multiply(x, weight, **kwargs)
    total = None
    for start in range(0, x.shape[-1], 32):
        end = min(start + 32, x.shape[-1])
        left = x[..., start:end]
        right = weight[..., start:end, :]
        product = multiply(left, right, **kwargs)
        total = product if total is None else ttnn.add(total, product)
    return total


def indices(device, start, stop, step=1):
    import ttnn

    return ttnn.moreh_arange(start, stop, step, device, dtype=ttnn.int32)


class Features:
    """Periodic Hann DFT and Slaney triangles built on device and used for every window."""

    def __init__(self, device, chunk, mel_bins=128):
        import ttnn

        self.device, self.chunk, self.mel_bins = device, chunk, mel_bins
        self.taps = indices(device, 0, 400)
        n = ttnn.reshape(ttnn.typecast(self.taps, ttnn.float32), (400, 1))
        k = ttnn.reshape(ttnn.typecast(indices(device, 0, 201), ttnn.float32), (1, 201))
        phase = ttnn.remainder(n * k, 400.0) * (math.tau / 400)
        window = (ttnn.cos(n * (math.tau / 400)) * -0.5) + 0.5
        self.real = window * ttnn.cos(phase)
        self.imag = ttnn.neg(window) * ttnn.sin(phase)
        mel_max = 15 + 27 * math.log(8) / math.log(6.4)
        m = ttnn.typecast(indices(device, 0, mel_bins + 2), ttnn.float32) * (
            mel_max / (mel_bins + 1)
        )
        edges = ttnn.reshape(
            ttnn.where(
                ttnn.le(m, 15), m * (200 / 3), ttnn.exp((m - 15) * (math.log(6.4) / 27)) * 1000
            ),
            (1, mel_bins + 2),
        )
        left, center, right = (
            edges[:, :mel_bins],
            edges[:, 1 : mel_bins + 1],
            edges[:, 2:],
        )
        hz = ttnn.reshape(k, (201, 1)) * 40
        triangle = ttnn.minimum((hz - left) / (center - left), (right - hz) / (right - center))
        self.filters = ttnn.maximum(triangle, 0.0) * (ttnn.reciprocal(right - left) * 2)

    def __call__(self, waveform):
        """Return [3000,mel_bins] normalized log-mel, reducing the maximum over logical cells only."""
        import ttnn

        # Keep the waveform in time order across the small physical tiles during channel averaging.
        channels = torch.from_numpy(np.ascontiguousarray(waveform.T)).reshape(-1, WINDOW // 32, 32)
        signal = ttnn.from_torch(
            channels, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device
        )
        if len(channels) > 1:
            signal = ttnn.mean(signal, dim=0, keepdim=True)
        # Four frames give 1,600 indices per gather row. TT-NN 0.81.1 assigns these rows
        # whole to cores. Its wider-row kernel can split a NoC transfer at an unaligned byte.
        # The two preceding hops and one following hop cover all reflected sample positions.
        group = 4
        hop = 160
        groups = FRAMES // group
        samples = ttnn.reshape(ttnn.to_layout(signal, ttnn.ROW_MAJOR_LAYOUT), (groups, group * hop))
        neighbors = ttnn.pad(samples, [(1, 1), (0, 0)], 0.0)
        source = ttnn.concat(
            [neighbors[:groups, -2 * hop :], samples, neighbors[2 : groups + 2, :hop]], dim=1
        )
        groups_per_chunk = max(1, self.chunk // group)
        logs = []
        for first in range(0, groups, groups_per_chunk):
            last = min(first + groups_per_chunk, groups)
            start, stop = first * group, last * group
            rows = stop - start
            starts = ttnn.reshape(
                indices(self.device, start * hop - 200, stop * hop - 200, hop), (rows, 1)
            )
            coord = ttnn.abs(ttnn.add(starts, ttnn.reshape(self.taps, (1, 400))))
            reflected = ttnn.minimum(coord, ttnn.subtract(2 * (WINDOW - 1), coord))
            origins = indices(self.device, (start - 2) * hop, (stop - 2) * hop, group * hop)
            local = ttnn.reshape(reflected, (last - first, group * 400)) - ttnn.reshape(
                origins, (last - first, 1)
            )
            index = ttnn.to_layout(ttnn.typecast(local, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
            gathered = ttnn.gather(source[first:last, :], 1, index)
            frames = ttnn.to_layout(ttnn.reshape(gathered, (rows, 400)), ttnn.TILE_LAYOUT)
            re = fp32_product(frames, self.real)
            im = fp32_product(frames, self.imag)
            mel = fp32_product(re * re + im * im, self.filters)
            logs.append(ttnn.log10(ttnn.maximum(mel, 1e-10)))
        log = ttnn.concat(logs, dim=0) if len(logs) > 1 else logs[0]
        peak = ttnn.max(ttnn.max(log, dim=1, keepdim=True), dim=0, keepdim=True)
        return (ttnn.maximum(log, peak - 8) + 4) * 0.25


class AudioEncoderInput:
    """The spectrogram and the two biased three-tap convolutions, in HF channel/tap order."""

    def __init__(self, export, device, chunk):
        import ttnn

        self.device, self.chunk = device, chunk
        self.features = Features(device, chunk, export.speech_config.mel_bins)
        self.convs = []
        for name in ("conv1", "conv2"):
            prefix = "model.encoder." + name
            weight = ops.matrix(
                device, export.get(prefix + ".weight").flatten(1), "bf16", kernel=False
            )
            bias = ttnn.as_tensor(
                export.get(prefix + ".bias").reshape(1, 1, 1, -1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.convs.append((weight, bias))

    def _convolve(self, x, weight, bias, stride):
        """Gather the three time taps per channel and apply the stored affine map and GELU."""
        import ttnn

        length, channels = x.shape
        zero = ttnn.zeros(
            (1, channels), dtype=ttnn.bfloat16, device=self.device, layout=ttnn.TILE_LAYOUT
        )
        source = ttnn.concat([zero, x, zero], dim=0)
        outputs = []
        n = -(-length // stride)
        for start in range(0, n, self.chunk):
            end = min(n, start + self.chunk)
            count = end - start
            times = ttnn.reshape(
                indices(self.device, start * stride, end * stride, stride), (count, 1)
            )
            taps = []
            for j in range(3):
                index = ttnn.typecast(ttnn.repeat(times + j, (1, channels)), ttnn.uint32)
                values = ttnn.gather(source, 0, index)
                taps.append(ttnn.reshape(values, (count, channels, 1)))
            columns = ttnn.reshape(ttnn.concat(taps, dim=2), (1, 1, count, 3 * channels))
            y = ttnn.gelu(ops.linear(columns, weight) + bias, variant=ttnn.GeluVariant.Accurate)
            outputs.append(ttnn.reshape(y, (count, bias.shape[-1])))
        return ttnn.concat(outputs, dim=0) if len(outputs) > 1 else outputs[0]

    def __call__(self, waveform):
        import ttnn

        x = ttnn.typecast(self.features(waveform), ttnn.bfloat16)
        for stride, (weight, bias) in enumerate(self.convs, 1):
            x = self._convolve(x, weight, bias, stride)
        return ttnn.reshape(x, (1, 1, *x.shape))
