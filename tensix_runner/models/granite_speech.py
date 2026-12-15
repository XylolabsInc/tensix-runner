# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Granite Speech 4.1 on one chip: log-mel front end, Conformer encoder, Q-Former projector and the
Granite decoder.

The front end frames the waveform with reflection, takes a 512-point DFT of each periodic-Hann
400-sample frame, applies 80 HTK triangles and the utterance-wide log clamp, and stacks frame
pairs into 160 features. Each Conformer block runs a half-step SiLU feed-forward, block-local
attention over 200 frames with Shaw's relative-position term, a GLU and depthwise convolution with
batch norm, a second half-step feed-forward and a LayerNorm. Halfway, a CTC softmax branch feeds
back into the stream. The Q-Former reads windows of 15 frames with 3 learned queries each, and its
rows replace the prompt's audio placeholders before the Granite decoder runs. The host reads the
WAV, renders the prompt and schedules windows and tokens.
"""

import math
from dataclasses import dataclass

import torch

from .. import ops
from ..export import ExportError
from .granite import Granite
from .qwen3 import Qwen3
from .qwen3_vl import splice

TILE = ops.TILE
RATE = 16000
HOP = 160
WIN = 400
NFFT = 512
GROUP = 4  # frames per gather row: whole hops on either side, as in Whisper's front end
NEG = -1e9  # additive mask value: exp() underflows to zero, rows stay finite
WINDOW_SECONDS = 30
PROMPT = "transcribe the speech with proper punctuation and capitalization."
AUDIO_TOKEN = "<|audio|>"
MELSPEC = {"hop_length": HOP, "n_fft": NFFT, "n_mels": 80, "sample_rate": RATE, "win_length": WIN}


def padded(n):
    return -(-n // TILE) * TILE


def _require(fields, expected, where):
    for name, value in expected.items():
        if fields.get(name) != value:
            raise NotImplementedError(
                f"Granite Speech requires {where}{name}={value!r}, got {fields.get(name)!r}"
            )


@dataclass(frozen=True)
class SpeechConfig:
    """The encoder, projector and prompt settings Granite Speech's forward pass depends on."""

    input_dim: int
    dim: int
    heads: int
    head_dim: int
    ff: int
    kernel: int
    inner: int
    context: int
    max_pos: int
    layers: int
    ctc: int
    q_dim: int
    q_heads: int
    q_layers: int
    q_ff: int
    q_eps: float
    window: int
    queries: int
    audio_token: int
    text_dim: int

    @classmethod
    def read(cls, config):
        _require(
            config,
            {
                "model_type": "granite_speech",
                "architectures": ["GraniteSpeechForConditionalGeneration"],
            },
            "",
        )
        if config.get("has_lora_adapter"):
            raise NotImplementedError("Granite Speech with a LoRA adapter is unsupported")
        enc, proj, text = (
            config.get(k) or {} for k in ("encoder_config", "projector_config", "text_config")
        )
        _require(enc, {"model_type": "granite_speech_encoder"}, "encoder_config.")
        _require(
            proj,
            {
                "model_type": "blip_2_qformer",
                "hidden_act": "gelu",
                "cross_attention_frequency": 1,
                "use_qformer_text_input": False,
                "encoder_hidden_size": enc.get("hidden_dim"),
            },
            "projector_config.",
        )
        window, rate = config.get("window_size"), config.get("downsample_rate")
        ints = [enc.get(k) for k in ("input_dim", "hidden_dim", "num_heads", "dim_head")]
        ints += [enc.get(k) for k in ("feedforward_mult", "conv_kernel_size")]
        ints += [enc.get(k) for k in ("conv_expansion_factor", "context_size", "max_pos_emb")]
        ints += [enc.get("num_layers"), enc.get("output_dim"), window, rate]
        ints += [proj.get(k) for k in ("hidden_size", "num_attention_heads")]
        ints += [proj.get(k) for k in ("num_hidden_layers", "intermediate_size")]
        if any(type(v) is not int or v <= 0 for v in ints):
            raise NotImplementedError("Granite Speech requires positive integer sizes")
        c = cls(
            input_dim=enc["input_dim"],
            dim=enc["hidden_dim"],
            heads=enc["num_heads"],
            head_dim=enc["dim_head"],
            ff=enc["hidden_dim"] * enc["feedforward_mult"],
            kernel=enc["conv_kernel_size"],
            inner=enc["hidden_dim"] * enc["conv_expansion_factor"],
            context=enc["context_size"],
            max_pos=enc["max_pos_emb"],
            layers=enc["num_layers"],
            ctc=enc["output_dim"],
            q_dim=proj["hidden_size"],
            q_heads=proj["num_attention_heads"],
            q_layers=proj["num_hidden_layers"],
            q_ff=proj["intermediate_size"],
            q_eps=float(proj.get("layer_norm_eps", 1e-12)),
            window=window,
            queries=window // rate,
            audio_token=config.get("audio_token_index", config.get("audio_token_id")),
            text_dim=text.get("hidden_size"),
        )
        if (
            window % rate
            or c.context > c.max_pos
            or any(n % TILE for n in (c.dim, c.ff, c.inner, c.head_dim, c.q_dim, c.q_ff))
            or c.heads * c.head_dim % TILE
            or c.q_dim % c.q_heads
            or (c.q_dim // c.q_heads) % TILE
            or type(c.audio_token) is not int
            or type(c.text_dim) is not int
            or c.text_dim % TILE
        ):
            raise NotImplementedError("Granite Speech requires tile-aligned encoder and projector")
        return c

    @property
    def mid(self):
        """The 1-based block after which the CTC branch feeds back (none for a single block)."""
        return self.layers // 2


def check_frontend(root):
    """The feature extractor must be the 80-band 16 kHz log-mel transformers configures."""
    import json

    path = root / "preprocessor_config.json"
    if not path.is_file():
        raise ExportError(f"{root}: Granite Speech requires preprocessor_config.json")
    fields = json.loads(path.read_text())
    _require(fields, {"feature_extractor_type": "GraniteSpeechFeatureExtractor"}, "")
    _require(fields.get("melspec_kwargs") or {}, MELSPEC, "melspec_kwargs.")
    return fields


def tensor_names(weight_map):
    """(audio root, language-model prefix, head name) in the upstream or transformers 5 layout."""
    audio = [p for p in ("", "model.") if f"{p}encoder.input_linear.weight" in weight_map]
    text = [
        p
        for p in ("language_model.model.", "model.language_model.")
        if f"{p}embed_tokens.weight" in weight_map
    ]
    head = [h for h in ("lm_head.weight", "language_model.lm_head.weight") if h in weight_map]
    if len(audio) != 1 or len(text) != 1 or len(head) != 1:
        raise ExportError("Granite Speech: expected one encoder, one language model and one head")
    return audio[0], text[0], head[0]


def layer_formats(export):
    """{(layer, projection): format} for the decoder: quant4.json's `layers` when it has them,
    else its full-name `extra` (and `global_linears`) records under the decoder's prefix."""
    import re

    if export.manifest.get("layers"):
        return export._formats()
    prefix = tensor_names(export.weight_map)[1]
    pattern = re.compile(re.escape(prefix) + r"layers\.(\d+)\.(.+)\.weight")
    out = {}
    for section in ("global_linears", "extra"):
        records = export.manifest.get(section) or {}
        if not isinstance(records, dict):
            raise ExportError(f"quant4.json: {section} must be an object")
        for name in records:
            key = name if name.endswith(".weight") else name + ".weight"
            match = pattern.fullmatch(key)
            if match is not None:
                out[int(match[1]), match[2]] = matrix_format(export, key)
    if not out:
        raise ExportError(f"{export.root}: quant4.json declares no decoder matrices")
    return out


def grid_format(w):
    """The narrowest format whose grid holds the stored values, as Export.formats derives it."""
    from ..bfp import on_grid

    w = w.reshape(w.shape[0], -1)
    if w.dtype != torch.bfloat16 and not on_grid(w, "bf16"):
        return "fp32"
    if w.shape[0] % 16:
        return "bf16"
    for fmt in ("bfp4", "bfp8"):
        if all(on_grid(part, fmt) for part in w.split(256, dim=1)):
            return fmt
    return "bf16"


def matrix_format(export, name):
    """The format quant4.json declares for a matrix, else its packed record's, else its grid's."""
    man = export.manifest or {}
    for section in ("global_linears", "extra"):
        records = man.get(section) or {}
        if not isinstance(records, dict):
            raise ExportError(f"quant4.json: {section} must be an object")
        for key in (name, name.removesuffix(".weight")):
            if key in records:
                rec = records[key]
                fmt = rec.get("format") if isinstance(rec, dict) else rec
                if fmt not in ("bf16", "bfp8", "bfp4"):
                    raise ExportError(f"quant4.json: {key} has format {fmt!r}")
                return fmt
    records = getattr(export, "records", None)
    if records is not None and name in records:
        return records[name]["format"]
    fmt = grid_format(export.get(name))
    if fmt == "fp32":
        raise ExportError(f"{name}: values outside the BF16 grid")
    return fmt


# --- device helpers ------------------------------------------------------------------------------


def _tile(device, value, dtype=None):
    import ttnn

    return ttnn.as_tensor(
        value.contiguous(),
        dtype=dtype or ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _indices(device, start, stop, step=1):
    from ..whisper_audio import indices

    return indices(device, start, stop, step)


def _floats(device, start, stop, shape):
    """arange(start, stop) as float32 in the given 2-D shape, on the device."""
    import ttnn

    return ttnn.reshape(ttnn.typecast(_indices(device, start, stop), ttnn.float32), shape)


def _rows(x, n):
    """A [*, C] activation as [1, 1, n, C] logical rows."""
    import ttnn

    return ttnn.reshape(x, (1, 1, n, x.shape[-1]))


def _row_major(x):
    import ttnn

    return ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)


def _tiled(x):
    import ttnn

    return ttnn.to_layout(x, ttnn.TILE_LAYOUT)


def _pad_rows(x, rows, value=0.0):
    """Row-major [n, C] extended with `rows` filled rows at the end."""
    import ttnn

    if not rows:
        return x
    return ttnn.pad(x, [(0, rows), (0, 0)], value)


def _matmul(a, b, transpose_b=False):
    import ttnn

    return ttnn.matmul(
        a,
        b,
        transpose_b=transpose_b,
        compute_kernel_config=ops.compute_config(matmul=True, device=a.device()),
    )


def _softmax(x):
    import ttnn

    return ttnn.softmax(x, dim=-1, numeric_stable=True, compute_kernel_config=ops.compute_config())


def _additive(keep):
    """A 0/1 keep map as an additive mask: 0 where kept, NEG elsewhere."""
    import ttnn

    return ttnn.multiply(ttnn.subtract(keep, 1.0), -NEG)


def _heads(x, heads):
    """[1, 1, n, H*D] (n tile-aligned) as [1, H, n, D]."""
    import ttnn

    n = x.shape[-2]
    return ttnn.permute(ttnn.reshape(x, (1, n, heads, x.shape[-1] // heads)), (0, 2, 1, 3))


class LayerNorm:
    def __init__(self, model, name, eps):
        ex = model.export
        self.eps = eps
        self.affine = tuple(
            ops.norm_weight(model.device, ex.get(f"{name}.{k}")) for k in ("weight", "bias")
        )

    def __call__(self, x):
        import ttnn

        return ttnn.layer_norm(
            x,
            epsilon=self.eps,
            weight=self.affine[0],
            bias=self.affine[1],
            compute_kernel_config=ops.compute_config(),
        )


class Linear:
    """Biased (or bias-free) linears fused along the output at tile boundaries, each packed at
    its own declared format. `columns` widens the output with zero weight rows and `fill` bias
    entries, `inputs` the input with zero weight columns, both to tile multiples."""

    def __init__(self, model, names, *, bias=True, columns=None, fill=0.0, inputs=None):
        ex = model.export
        weights = [ex.get(n + ".weight") for n in names]
        weights = [w.reshape(w.shape[0], -1) for w in weights]
        fmts = {model.fmt(n + ".weight") for n in names}
        if len(fmts) != 1:
            raise NotImplementedError(f"{names}: mixed formats {sorted(fmts)} in one fused matrix")
        self.fmt = fmts.pop()
        if len(weights) > 1 and any(w.shape[0] % TILE for w in weights[:-1]):
            raise NotImplementedError(f"{names}: fused outputs must end on tile boundaries")
        w = torch.cat(weights) if len(weights) > 1 else weights[0]
        if columns is not None and columns > w.shape[0]:
            w = torch.cat([w, w.new_zeros(columns - w.shape[0], w.shape[1])])
        if inputs is not None and inputs > w.shape[1]:
            w = torch.cat([w, w.new_zeros(w.shape[0], inputs - w.shape[1])], 1)
        self.weight = ops.matrix(model.device, w, self.fmt, kernel=False)
        self.bias = None
        if bias:
            parts = []
            for name, part in zip(names, weights, strict=True):
                key = name + ".bias"
                parts.append(
                    ex.get(key).float() if key in ex.weight_map else torch.zeros(len(part))
                )
            b = torch.cat(parts)
            if w.shape[0] > len(b):  # rows the export or `columns` padded with zeros
                if w[len(b) :].any():
                    raise ExportError(f"{names}: padded weight rows are not zero")
                b = torch.cat([b, torch.full((w.shape[0] - len(b),), fill)])
            self.bias = _tile(model.device, b.to(torch.bfloat16).reshape(1, 1, 1, -1))

    def __call__(self, x):
        import ttnn

        y = ops.linear(x, self.weight, ops.fidelity_for(self.fmt))
        if x.shape[0] == 1 and x.shape[1] == 1:
            y = ops.rows(y, x.shape[-2])
        return y if self.bias is None else ttnn.add(y, self.bias)


# --- front end -----------------------------------------------------------------------------------


class Features:
    """torchaudio's centered, reflected 512-point power mel spectrogram with HTK triangles and no
    normalization, then the feature extractor's log clamp and frame pairing, built on the device."""

    def __init__(self, device, chunk=256):
        import ttnn

        self.device, self.chunk = device, chunk
        offset = (NFFT - WIN) // 2
        self.taps = _indices(device, 0, WIN)
        n = _floats(device, 0, WIN, (WIN, 1))
        bins = NFFT // 2 + 1
        k = _floats(device, 0, bins, (1, bins))
        phase = ttnn.remainder((n + offset) * k, float(NFFT)) * (math.tau / NFFT)
        window = (ttnn.cos(n * (math.tau / WIN)) * -0.5) + 0.5
        self.real = window * ttnn.cos(phase)
        self.imag = ttnn.neg(window) * ttnn.sin(phase)
        mels = MELSPEC["n_mels"]
        top = 2595.0 * math.log10(1.0 + (RATE / 2) / 700.0)
        m = _floats(device, 0, mels + 2, (1, mels + 2)) * (top / (mels + 1))
        edges = (ttnn.exp(m * (math.log(10.0) / 2595.0)) - 1.0) * 700.0
        left, center, right = edges[:, :mels], edges[:, 1 : mels + 1], edges[:, 2:]
        hz = ttnn.reshape(k, (bins, 1)) * (RATE / NFFT)
        down = (hz - left) / (center - left)
        up = (right - hz) / (right - center)
        self.filters = ttnn.maximum(ttnn.minimum(down, up), 0.0)

    @staticmethod
    def frames(samples):
        return samples // HOP + 1

    def __call__(self, waveform):
        """[n, channels] float32 samples → [1, 1, T, 160] bf16 features, T = frames // 2."""
        import numpy as np
        import ttnn

        from ..whisper_audio import fp32_product

        n = len(waveform)
        if n <= NFFT // 2:
            raise ValueError(f"Granite Speech needs more than {NFFT // 2} samples, got {n}")
        frames = self.frames(n)
        groups = -(-frames // GROUP)
        width = groups * GROUP * HOP
        # The host pads with zeros to whole gather rows; reflection happens on the device.
        host = np.zeros((width, waveform.shape[1]), np.float32)
        host[:n] = waveform
        channels = torch.from_numpy(np.ascontiguousarray(host.T)).reshape(-1, width // 32, 32)
        signal = ttnn.from_torch(
            channels, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device
        )
        if len(channels) > 1:
            signal = ttnn.mean(signal, dim=0, keepdim=True)
        samples = ttnn.reshape(_row_major(signal), (groups, GROUP * HOP))
        neighbors = ttnn.pad(samples, [(1, 1), (0, 0)], 0.0)
        source = ttnn.concat(
            [neighbors[:groups, -2 * HOP :], samples, neighbors[2 : groups + 2, :HOP]], dim=1
        )
        span = source.shape[1]
        taps = ttnn.reshape(ttnn.typecast(self.taps, ttnn.float32), (1, WIN))
        per_chunk = max(1, self.chunk // GROUP)
        logs = []
        for first in range(0, groups, per_chunk):
            last = min(first + per_chunk, groups)
            start, stop = first * GROUP, last * GROUP
            rows = stop - start
            starts = ttnn.reshape(
                ttnn.typecast(
                    _indices(self.device, start * HOP - WIN // 2, stop * HOP - WIN // 2, HOP),
                    ttnn.float32,
                ),
                (rows, 1),
            )
            coord = ttnn.abs(ttnn.add(starts, taps))
            mirrored = ttnn.add(ttnn.neg(coord), 2.0 * (n - 1))
            reflected = ttnn.maximum(ttnn.minimum(coord, mirrored), 0.0)
            origins = ttnn.reshape(
                ttnn.typecast(
                    _indices(self.device, (start - 2) * HOP, (stop - 2) * HOP, GROUP * HOP),
                    ttnn.float32,
                ),
                (last - first, 1),
            )
            local = ttnn.reshape(reflected, (last - first, GROUP * WIN)) - origins
            local = ttnn.clamp(local, 0.0, float(span - 1))
            index = _row_major(ttnn.typecast(local, ttnn.uint32))
            gathered = ttnn.gather(source[first:last, :], 1, index)
            framed = _tiled(ttnn.reshape(gathered, (rows, WIN)))
            re = fp32_product(framed, self.real)
            im = fp32_product(framed, self.imag)
            mel = fp32_product(re * re + im * im, self.filters)
            logs.append(ttnn.log10(ttnn.maximum(mel, 1e-10)))
        log = ttnn.concat(logs, dim=0) if len(logs) > 1 else logs[0]
        if log.shape[0] != frames:
            log = log[:frames, :]
        peak = ttnn.max(ttnn.max(log, dim=1, keepdim=True), dim=0, keepdim=True)
        log = ttnn.maximum(log, peak - 8.0) * 0.25 + 1.0
        pairs = frames // 2
        rm = _row_major(log)
        if 2 * pairs != frames:
            rm = rm[: 2 * pairs, :]
        stacked = ttnn.reshape(rm, (1, 1, pairs, 2 * log.shape[1]))
        return ttnn.typecast(_tiled(stacked), ttnn.bfloat16)


# --- encoder -------------------------------------------------------------------------------------


class ConformerBlock:
    def __init__(self, model, i):
        c, ex, dev = model.speech, model.export, model.device
        p = f"{model.audio_root}encoder.layers.{i}."
        self.model, self.cfg = model, c
        self.ffs = [
            (
                LayerNorm(model, p + f"{ff}.pre_norm", 1e-5),
                Linear(model, [p + f"{ff}.up_proj"]),
                Linear(model, [p + f"{ff}.down_proj"]),
            )
            for ff in ("ff1", "ff2")
        ]
        self.attn_norm = LayerNorm(model, p + "attn.pre_norm", 1e-5)
        self.qkv = Linear(model, [p + "attn.to_q", p + "attn.to_kv"], bias=False)
        self.out = Linear(model, [p + "attn.to_out"])
        self.shaw = model.relative_table(ex.get(p + "attn.rel_pos_emb.weight"))
        self.conv_norm = LayerNorm(model, p + "conv.norm", 1e-5)
        self.up = Linear(model, [p + "conv.up_conv"])
        self.down = Linear(model, [p + "conv.down_conv"])
        import ttnn

        taps = ex.get(p + "conv.depth_conv.conv.weight").reshape(c.inner, c.kernel)
        self.taps = [
            _tile(dev, taps[:, j].float().reshape(1, 1, 1, c.inner), ttnn.float32)
            for j in range(c.kernel)
        ]
        bn = p + "conv.batch_norm."

        def vector(name):
            return _tile(dev, ex.get(bn + name).float().reshape(1, 1, 1, c.inner), ttnn.float32)

        self.mean = vector("running_mean")
        self.shift = vector("bias")
        self.gain = ttnn.multiply(
            vector("weight"), ttnn.rsqrt(ttnn.add(vector("running_var"), 1e-5))
        )
        self.post_norm = LayerNorm(model, p + "post_norm", 1e-5)

    def _feed_forward(self, x, ff):
        import ttnn

        norm, up, down = ff
        h = ttnn.silu(up(norm(x)))
        return ttnn.add(x, ttnn.multiply(down(h), 0.5))

    def _attention(self, x):
        import ttnn

        c, n = self.cfg, x.shape[-2]
        block, inner = padded(c.context), c.heads * c.head_dim
        blocks = -(-n // c.context)
        qkv = _row_major(self.qkv(self.attn_norm(x)))
        qkv = _pad_rows(ttnn.reshape(qkv, (n, 3 * inner)), blocks * c.context - n)
        qkv = ttnn.reshape(qkv, (blocks, c.context, 3 * inner))
        if block > c.context:
            qkv = ttnn.pad(qkv, [(0, 0), (0, block - c.context), (0, 0)], 0.0)
        q, k, v = ops.split_qkv(
            _tiled(ttnn.reshape(qkv, (blocks, 1, block, 3 * inner))), c.heads, c.heads
        )
        scores = _matmul(q, k, transpose_b=True)
        # Shaw: per query row c, its head rows against the relative table rows E[c - r + max_pos].
        rows = ttnn.reshape(
            ttnn.slice(qkv, [0, 0, 0], [blocks, block, inner]),
            (blocks * block, c.heads, c.head_dim),
        )
        rows = _tiled(rows)
        position = []
        for b in range(blocks):
            part = _matmul(rows[b * block : (b + 1) * block], self.shaw, transpose_b=True)
            position.append(ttnn.reshape(ttnn.permute(part, (1, 0, 2)), (1, c.heads, block, block)))
        position = ttnn.concat(position, dim=0) if blocks > 1 else position[0]
        logits = ttnn.add(
            ttnn.multiply(ttnn.add(scores, position), c.head_dim**-0.5), self.model.block_mask(n)
        )
        out = ops.join_heads(_matmul(_softmax(logits), v))
        out = ttnn.reshape(_row_major(out), (blocks, block, inner))
        out = ttnn.slice(out, [0, 0, 0], [blocks, c.context, inner])
        out = ttnn.reshape(out, (blocks * c.context, inner))
        if blocks * c.context != n:
            out = ttnn.slice(out, [0, 0], [n, inner])
        return ttnn.add(x, self.out(_tiled(_rows(out, n))))

    def _convolution(self, x):
        import ttnn

        c, n = self.cfg, x.shape[-2]
        up = self.up(self.conv_norm(x))
        glu = ttnn.multiply(up[..., : c.inner], ttnn.sigmoid(up[..., c.inner :]))
        rm = ttnn.reshape(_row_major(ttnn.typecast(glu, ttnn.float32)), (n, c.inner))
        left = c.kernel // 2
        right = left - (c.kernel + 1) % 2
        parts = [rm]
        zeros = ttnn.zeros(
            (max(left, right, 1), c.inner),
            dtype=ttnn.float32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=x.device(),
        )
        if left:
            parts.insert(0, zeros[:left, :])
        if right:
            parts.append(zeros[:right, :])
        source = ttnn.concat(parts, dim=0) if len(parts) > 1 else rm
        acc = None
        for j, tap in enumerate(self.taps):
            shifted = _tiled(_rows(ttnn.slice(source, [j, 0], [j + n, c.inner]), n))
            term = ttnn.multiply(shifted, tap)
            acc = term if acc is None else ttnn.add(acc, term)
        normed = ttnn.add(ttnn.multiply(ttnn.subtract(acc, self.mean), self.gain), self.shift)
        y = ttnn.typecast(ttnn.silu(normed), ttnn.bfloat16)
        return ttnn.add(x, self.down(y))

    def __call__(self, x):
        x = self._feed_forward(x, self.ffs[0])
        x = self._attention(x)
        x = self._convolution(x)
        x = self._feed_forward(x, self.ffs[1])
        return self.post_norm(x)


class Encoder:
    def __init__(self, model, layers):
        c, root = model.speech, model.audio_root
        self.model, self.cfg = model, c
        self.input = Linear(model, [root + "encoder.input_linear"])
        self.blocks = {i: ConformerBlock(model, i) for i in layers}
        self.ctc = None
        if c.mid and c.mid - 1 in self.blocks:
            width = padded(c.ctc)
            self.ctc = (
                Linear(model, [root + "encoder.out"], columns=width, fill=NEG),
                Linear(model, [root + "encoder.out_mid"], inputs=width),
            )

    def feedback(self, x):
        """The halfway CTC branch: x + out_mid(softmax(out(x)))."""
        import ttnn

        out, back = self.ctc
        return ttnn.add(x, back(_softmax(out(x))))

    def __call__(self, features):
        x = self.input(features)
        for i in range(self.cfg.layers):
            x = self.blocks[i](x)
            if i + 1 == self.cfg.mid:
                x = self.feedback(x)
        return x


# --- projector -----------------------------------------------------------------------------------


class QFormerLayer:
    def __init__(self, model, i):
        p = f"{model.audio_root}projector.qformer.encoder.layer.{i}."
        c = model.speech
        self.model, self.cfg = model, c
        self.qkv = Linear(
            model, [p + f"attention.attention.{n}" for n in ("query", "key", "value")]
        )
        self.self_out = Linear(model, [p + "attention.output.dense"])
        self.self_norm = LayerNorm(model, p + "attention.output.LayerNorm", c.q_eps)
        self.cross_q = Linear(model, [p + "crossattention.attention.query"])
        self.cross_kv = Linear(
            model, [p + f"crossattention.attention.{n}" for n in ("key", "value")]
        )
        self.cross_out = Linear(model, [p + "crossattention.output.dense"])
        self.cross_norm = LayerNorm(model, p + "crossattention.output.LayerNorm", c.q_eps)
        self.fc1 = Linear(model, [p + "intermediate_query.dense"])
        self.fc2 = Linear(model, [p + "output_query.dense"])
        self.out_norm = LayerNorm(model, p + "output_query.LayerNorm", c.q_eps)

    def _attend(self, q, k, v, mask, rows):
        """Rows of q attend over k and v under an additive mask; q, k, v are tile-aligned."""
        import ttnn

        c = self.cfg
        h = c.q_heads
        q, k, v = (_heads(t, h) for t in (q, k, v))
        logits = ttnn.add(
            ttnn.multiply(_matmul(q, k, transpose_b=True), (c.q_dim // h) ** -0.5), mask
        )
        out = ops.join_heads(_matmul(_softmax(logits), v))
        return ops.rows(out, rows)

    def __call__(self, x, memory, masks):
        """x [1, 1, Nq, D] query rows, memory [1, 1, Tw', D] (tile-aligned) encoder rows."""
        import ttnn

        c, n = self.cfg, x.shape[-2]
        aligned = padded(n)
        qkv = self.qkv(x)
        if aligned != n:
            qkv = ttnn.pad(qkv, [(0, 0), (0, 0), (0, aligned - n), (0, 0)], 0.0)
        q, k, v = (qkv[..., i * c.q_dim : (i + 1) * c.q_dim] for i in range(3))
        a = self.self_norm(ttnn.add(self.self_out(self._attend(q, k, v, masks[0], n)), x))
        q = self.cross_q(a)
        if aligned != n:
            q = ttnn.pad(q, [(0, 0), (0, 0), (0, aligned - n), (0, 0)], 0.0)
        kv = self.cross_kv(memory)
        k, v = kv[..., : c.q_dim], kv[..., c.q_dim :]
        b = self.cross_norm(ttnn.add(self.cross_out(self._attend(q, k, v, masks[1], n)), a))
        h = ttnn.gelu(self.fc1(b), variant=ttnn.GeluVariant.Accurate)
        return self.out_norm(ttnn.add(self.fc2(h), b))


class Projector:
    def __init__(self, model):
        import ttnn

        c, root = model.speech, model.audio_root
        self.model, self.cfg = model, c
        query = model.export.get(root + "projector.query").reshape(c.queries, c.q_dim)
        norm = LayerNorm(model, root + "projector.qformer.layernorm", c.q_eps)
        normed = norm(
            _rows(_tile(model.device, query.to(torch.bfloat16), ttnn.bfloat16), c.queries)
        )
        self.query = ttnn.reshape(_row_major(normed), (c.queries, c.q_dim))
        self.layers = [QFormerLayer(model, i) for i in range(c.q_layers)]
        self.linear = Linear(model, [root + "projector.linear"])

    def masks(self, windows):
        """Self masks keep each window's queries together; cross masks pair them with its
        frames. Padding keys sit in windows past the last and never match a real query."""
        import ttnn

        c, dev = self.cfg, self.model.device
        rows, keys = padded(windows * c.queries), padded(windows * c.window)

        def owner(n, size, shape):
            return ttnn.floor((_floats(dev, 0, n, shape) + 0.5) * (1.0 / size))

        query = owner(rows, c.queries, (rows, 1))
        same = ttnn.eq(query, owner(rows, c.queries, (1, rows)))
        frame = ttnn.eq(query, owner(keys, c.window, (1, keys)))
        return tuple(
            ttnn.typecast(ttnn.reshape(_additive(m), (1, 1, rows, m.shape[-1])), ttnn.bfloat16)
            for m in (same, frame)
        )

    def __call__(self, h):
        """Encoder rows [1, 1, T, D] → audio embeddings [1, 1, windows * queries, text_dim]."""
        import ttnn

        c, n = self.cfg, h.shape[-2]
        windows = -(-n // c.window)
        frames = windows * c.window
        memory = ttnn.reshape(_row_major(h), (n, c.q_dim))
        memory = _pad_rows(memory, padded(frames) - n)  # zero frames up to whole windows
        memory = _tiled(_rows(memory, padded(frames)))
        x = _tiled(_rows(ttnn.repeat(self.query, (windows, 1)), windows * c.queries))
        masks = self.masks(windows)
        for layer in self.layers:
            x = layer(x, memory, masks)
        return self.linear(x)


# --- the whole model -----------------------------------------------------------------------------


class GraniteSpeech(Granite):
    """The Granite decoder with the audio tower. `audio` selects what of the tower loads: True
    (all), False (none), or a dict with "encoder" (block ids) and "projector" (bool) for checks."""

    def __init__(
        self, export, device, max_seq=1024, layers=None, head=True, trace=False, audio=True
    ):
        if trace:
            raise NotImplementedError("Granite Speech: trace")
        self.speech = SpeechConfig.read(export.config)
        check_frontend(export.root)
        self.audio_root, _, _ = tensor_names(export.weight_map)
        self._formats = {}
        max_seq = padded(max_seq)
        super().__init__(export, device, max_seq=max_seq, layers=layers, head=head)
        if audio is True:
            audio = {"encoder": range(self.speech.layers), "projector": True, "features": True}
        audio = audio or {}
        self._table_index = self._masks = None
        self.features = Features(device) if audio.get("features") else None
        blocks = tuple(audio.get("encoder") or ())
        self.encoder = Encoder(self, blocks) if blocks or audio.get("features") else None
        self.projector = Projector(self) if audio.get("projector") else None
        self.seen = None

    def _load_head(self):
        """The head at its declared format, cut to the vocabulary where the export zero-padded
        it to whole tiles; the cut rows are what packing pads with, so the tiles are the same."""
        ex, vocab = self.export, self.cfg.vocab
        w = ex.get(ex.head_name)
        if len(w) > vocab:
            if w[vocab:].any():
                raise ExportError(f"{ex.head_name}: rows past the vocabulary are not zero")
            w = w[:vocab]
        return ops.matrix(self.device, w, ex.head_format, kernel=False), None

    def fmt(self, name):
        if name not in self._formats:
            self._formats[name] = matrix_format(self.export, name)
        return self._formats[name]

    def relative_table(self, table):
        """Shaw's term as G[c, r] = E[clamp(c - r) + max_pos] for c, r in a padded block."""
        import ttnn

        c, dev = self.speech, self.device
        block = padded(c.context)
        if self._table_index is None:
            rel = _floats(dev, 0, block, (block, 1)) - _floats(dev, 0, block, (1, block))
            rel = ttnn.clamp(rel, -float(c.context), float(c.context)) + float(c.max_pos)
            self._table_index = _row_major(ttnn.typecast(rel, ttnn.uint32))
        rows = ttnn.as_tensor(
            table.to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        gathered = ttnn.embedding(self._table_index, rows, layout=ttnn.TILE_LAYOUT)
        ttnn.deallocate(rows)
        return ttnn.reshape(gathered, (block, block, c.head_dim))

    def block_mask(self, n):
        """[blocks, 1, 1, B]: zero on each block's real frames, NEG past them."""
        import ttnn

        c = self.speech
        if self._masks is None or self._masks[0] != n:
            block = padded(c.context)
            column = _floats(self.device, 0, block, (1, block))
            parts = []
            for start in range(0, n, c.context):
                valid = min(c.context, n - start)
                parts.append(_additive(ttnn.lt(column, float(valid))))
            mask = ttnn.concat(parts, dim=0) if len(parts) > 1 else parts[0]
            mask = ttnn.typecast(ttnn.reshape(mask, (len(parts), 1, 1, block)), ttnn.bfloat16)
            self._masks = (n, mask)
        return self._masks[1]

    # --- audio --------------------------------------------------------------------------------

    def audio_rows(self, waveform):
        """The projector's rows for one window of [n, channels] float32 samples."""
        if self.features is None or self.projector is None:
            raise NotImplementedError("the audio tower is not loaded")
        return self.projector(self.encoder(self.features(waveform)))

    @staticmethod
    def audio_count(samples, c):
        """Placeholder tokens for n samples, as the feature extractor counts them."""
        frames = (samples // HOP + 1) // 2
        return -(-frames // c.window) * c.queries

    # --- decoding -----------------------------------------------------------------------------

    def _pick(self, x, sampling, position):
        import ttnn

        h = ops.rms_norm(x, self.final_norm, self.cfg.eps)
        if sampling is None:
            out = self.greedy_normed(h, 1)[0]
            ttnn.deallocate(h)
            return out
        from ..generate import sample_logits

        logits = sample_logits(
            self._head_logits(h, scaled=True), sampling, position, seen=self.seen
        )
        top = ttnn.argmax(ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT), dim=3)
        return int(ttnn.to_torch(top).reshape(-1)[0])

    def prefill(self, tokens, *, audio=None, sampling=None):
        """The prompt's KV rows and its next token; audio = (first placeholder, rows)."""
        n = len(tokens)
        if not 0 < n <= self.max_seq:
            raise ValueError(f"prompt must contain 1..{self.max_seq} tokens")
        self.seen = None
        if sampling is not None and sampling.repetition_penalty != 1.0:
            import ttnn

            from ..generate import mark_seen

            mask = ttnn.zeros(
                (1, 1, 1, self.cfg.vocab),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
            )
            self.seen = mark_seen(mask, tokens)
        x = Qwen3.embed(self, self.ids(tokens))
        if audio is not None:
            start, rows = audio
            x = splice(x, rows, start)
        x = self.prefill_layers(ops.scale(x, self.cfg.embedding_multiplier))
        return self._pick(x[:, :, n - 1 : n, :], sampling, n - 1)

    def decode(self, token, pos, *, sampling=None):
        if sampling is None:
            return super().decode(token, pos)
        if self.seen is not None:
            from ..generate import mark_seen

            self.seen = mark_seen(self.seen, [token])
        x = self._decode_layers(self.embed(self.ids([token]), rows=1), *self.position(pos))
        return self._pick(x, sampling, pos)


# --- host scheduling -----------------------------------------------------------------------------


def prompt_ids(export, tok, count, prompt=PROMPT):
    """The chat-templated prompt with `count` audio placeholders, as the processor expands it."""
    from ..generate import chat_prompt

    text = chat_prompt(export, [{"role": "user", "content": AUDIO_TOKEN + prompt}])
    ids = tok.encode(text, add_special_tokens=False).ids
    audio = SpeechConfig.read(export.config).audio_token
    if ids.count(audio) != 1:
        raise ValueError("the prompt must contain exactly one audio placeholder")
    at = ids.index(audio)
    return ids[:at] + [audio] * count + ids[at + 1 :], at


def windows(samples, rate, *, check_canceled=None):
    """Resampled 16 kHz windows of at most WINDOW_SECONDS, without padding; a remainder too
    short for the reflected frames is dropped."""
    from ..whisper_audio import resample

    samples = resample(samples, rate, check_canceled=check_canceled)
    step = WINDOW_SECONDS * RATE
    for offset in range(0, len(samples), step):
        window = samples[offset : offset + step]
        if len(window) > NFFT // 2:
            yield window


def transcribe_window(
    model, tok, waveform, *, prompt=PROMPT, max_new=200, sampling=None, on_step=None
):
    """Token ids for one window, ending at the end-of-text token or after max_new tokens.
    on_step(label) is called after the audio rows and after each token."""
    if type(max_new) is not int or max_new < 1:
        raise ValueError(f"max_new must be a positive integer, got {max_new!r}")
    c = model.speech
    count = model.audio_count(len(waveform), c)
    ids, start = prompt_ids(model.export, tok, count, prompt)
    if len(ids) + max_new - 1 > model.max_seq:
        raise ValueError(f"{len(ids)} prompt + {max_new} new tokens exceed max_seq {model.max_seq}")
    rows = model.audio_rows(waveform)
    if on_step is not None:
        on_step(f"audio rows {count}")
    if rows.shape[-2] != count:
        raise AssertionError(f"projector rows {rows.shape[-2]} != placeholders {count}")
    eos = model.export.text_config.get("eos_token_id")
    stop = set(eos if isinstance(eos, list) else [eos])
    out = [model.prefill(ids, audio=(start, rows), sampling=sampling)]
    pos = len(ids)
    while True:
        if on_step is not None:
            on_step(f"token {len(out)}: {out[-1]}")
        if len(out) >= max_new or out[-1] in stop:
            return out, stop
        out.append(model.decode(out[-1], pos, sampling=sampling))
        pos += 1


def transcribe(
    model,
    tok,
    path,
    on_segment,
    *,
    prompt=PROMPT,
    max_new=200,
    sampling=None,
    read_audio=None,
    check_canceled=None,
):
    """Emit each window's text and return the input duration in seconds."""
    from ..whisper_audio import read_wav

    samples, rate = (read_wav if read_audio is None else read_audio)(path)
    audio_seconds = len(samples) / rate
    for waveform in windows(samples, rate, check_canceled=check_canceled):
        if check_canceled is not None:
            check_canceled()
        ids, stop = transcribe_window(
            model, tok, waveform, prompt=prompt, max_new=max_new, sampling=sampling
        )
        if check_canceled is not None:
            check_canceled()
        text = tok.decode([i for i in ids if i not in stop], skip_special_tokens=True)
        text = " ".join(text.splitlines()).strip()
        if text:
            on_segment(text)
    return audio_seconds
