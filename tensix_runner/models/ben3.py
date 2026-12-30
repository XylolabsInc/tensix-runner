# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""BEN3 background removal on one Tensix chip: a DINOv3 ViT-B/16 encoder, a DPT head and three
ranked mask hypotheses.

The picture enters as bytes minus 128; the patch embedding of the export holds the division by 255
and the ImageNet statistics. Everything from the patch embedding to the chosen logits runs on the
chip, including the ranking and the choice. The host resizes the picture and the finished alpha
plane.

Feature maps are flattened NHWC, [1, 1, H W, C] in tiles. The widths of all maps are multiples of
32, so a row of pixels is a whole number of tiles and maps are shifted and interleaved by rows
without leaving the tile layout."""

import json
import math
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .. import ops, weights
from ..export import Export, ExportError

FAMILY = "ben3"
ENC = "encoder."
HEAD = "seg_head."
TILE = 32
SDPA_CHUNK = 96
MASKED = -1e9
TRACE_BYTES = 128 << 20
FORMATS = ("bf16", "bfp8", "bfp4")


@dataclass(frozen=True)
class Config:
    size: int
    patch: int
    width: int
    hidden: int
    heads: int
    layers: int
    prefix: int
    eps: float
    theta: float
    taps: tuple
    features: int
    projections: tuple
    masks: int
    offset: int

    @classmethod
    def read(cls, config):
        try:
            c = cls(
                size=int(config["image_size"]),
                patch=int(config["patch_size"]),
                width=int(config["hidden_size"]),
                hidden=int(config["intermediate_size"]),
                heads=int(config["num_attention_heads"]),
                layers=int(config["num_hidden_layers"]),
                prefix=1 + int(config["num_register_tokens"]),
                eps=float(config["layer_norm_eps"]),
                theta=float(config["rope_theta"]),
                taps=tuple(int(i) for i in config["feature_layers"]),
                features=int(config["head_features"]),
                projections=tuple(int(n) for n in config["projection_features"]),
                masks=int(config["num_outputs"]),
                offset=int(config["pixel_offset"]),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ExportError(f"BEN3 config.json: missing or invalid {e}") from e
        if (
            c.patch != 16
            or c.offset != 128
            or c.width % c.heads
            or (c.width // c.heads) % 64
            or len(c.taps) != 4
            or len(c.projections) != 4
            or max(c.taps) != c.layers
            or any(n % TILE for n in (c.hidden, c.features, *c.projections))
        ):
            raise ExportError("BEN3 config.json describes a graph this runner does not have")
        return c


def matrix_formats(manifest):
    """{tensor name: format} of the export's matrices, from quant4.json."""
    extra = manifest.get("extra")
    if not isinstance(extra, dict) or not extra:
        raise ExportError("BEN3 quant4.json needs an 'extra' map of its matrices")
    out = {}
    for name, record in extra.items():
        fmt = record.get("format") if isinstance(record, dict) else None
        if fmt not in FORMATS:
            raise ExportError(f"BEN3 quant4.json: {name} has format {fmt!r}")
        out[name] = fmt
    return out


def rope_tables(cfg, rows, cols):
    """DINOv3's cos and sin [rows cols, head width] of the patch centers in [-1, 1]."""
    d = cfg.width // cfg.heads
    freq = 1 / cfg.theta ** torch.arange(0, 1, 4 / d, dtype=torch.float32)
    y = 2 * (torch.arange(rows, dtype=torch.float32) + 0.5) / rows - 1
    x = 2 * (torch.arange(cols, dtype=torch.float32) + 0.5) / cols - 1
    at = torch.stack(torch.meshgrid(y, x, indexing="ij"), -1).reshape(-1, 2)
    angle = (2 * math.pi * at[:, :, None] * freq).flatten(1).tile(2)
    return angle.cos(), angle.sin()


def double_matrix(n):
    """[2 n, n]: bilinear interpolation to twice the length with half-pixel centers."""
    m = torch.zeros(2 * n, n)
    i = torch.arange(n)
    m[2 * i, i] = 0.75
    m[2 * i, (i - 1).clamp(min=0)] += 0.25
    m[2 * i + 1, i] = 0.75
    m[2 * i + 1, (i + 1).clamp(max=n - 1)] += 0.25
    return m


# --- the picture on the host ---------------------------------------------------------------------


def _lanczos4(source, target):
    """OpenCV's INTER_LANCZOS4 along one axis: eight source indices and their 11-bit integer
    weights for each target position."""
    scale = source / target
    at = ((np.arange(target) + 0.5) * scale - 0.5).astype(np.float32)
    first = np.floor(at).astype(np.int64)
    f = (at - first).astype(np.float32)
    s45 = 0.70710678118654752440084436210485
    turn = np.array(
        [[1, 0], [-s45, -s45], [0, 1], [s45, -s45], [-1, 0], [s45, s45], [0, -1], [-s45, s45]]
    )
    y0 = -(f + 3).astype(np.float64) * np.pi * 0.25
    s0, c0 = np.sin(y0), np.cos(y0)
    w = np.zeros((target, 8), np.float32)
    for i in range(8):
        y = -(f + 3 - i).astype(np.float64) * np.pi * 0.25
        with np.errstate(divide="ignore", invalid="ignore"):
            w[:, i] = (turn[i, 0] * s0 + turn[i, 1] * c0) / (y * y)
    exact = f < np.finfo(np.float32).eps
    w[exact] = 1
    w /= w.sum(1, keepdims=True)
    w[exact] = 0
    w[exact, 3] = 1
    index = np.clip(first[:, None] + np.arange(-3, 5), 0, source - 1)
    return index, np.rint(w * 2048).astype(np.int32)


def resize_lanczos(rgb, height, width):
    """uint8 [H, W, 3] resized as cv2.resize(..., INTER_LANCZOS4) does for bytes."""
    if rgb.shape[:2] == (height, width):
        return rgb
    index, w = _lanczos4(rgb.shape[1], width)
    lines = np.zeros((rgb.shape[0], width, rgb.shape[2]), np.int32)
    for i in range(8):
        lines += rgb[:, index[:, i]].astype(np.int32) * w[:, i, None]
    index, w = _lanczos4(rgb.shape[0], height)
    out = np.full((height, width, rgb.shape[2]), 1 << 21, np.int64)
    for i in range(8):
        out += lines[index[:, i]].astype(np.int64) * w[:, i, None, None]
    return np.clip(out >> 22, 0, 255).astype(np.uint8)


def load_picture(path):
    """The picture with its EXIF rotation applied, and its RGB bytes [H, W, 3]."""
    from PIL import Image, ImageOps

    with Image.open(path) as f:
        picture = ImageOps.exif_transpose(f).copy()
    return picture, np.asarray(picture.convert("RGB"), dtype=np.uint8)


def patches(rgb, patch=16, offset=128):
    """uint8 [H, W, 3] as [1, 1, patches, 3 patch patch] values minus offset, exact in bf16."""
    h, w = rgb.shape[0] // patch, rgb.shape[1] // patch
    x = torch.from_numpy(np.array(rgb)).reshape(h, patch, w, patch, 3)
    x = x.permute(0, 2, 4, 1, 3).reshape(1, 1, h * w, -1)
    return (x.to(torch.int16) - offset).to(torch.bfloat16)


def alpha_plane(mask, height, width):
    """The mask [H, W] in 0..1 as bytes at the picture's size."""
    a = mask.float()[None, None]
    if a.shape[-2:] != (height, width):
        a = torch.nn.functional.interpolate(
            a, size=(height, width), mode="bilinear", align_corners=False
        )
    return a[0, 0].clamp(0, 1).mul(255).round().byte().numpy()


def cut_out(picture, alpha):
    """The picture as RGBA with the alpha plane."""
    from PIL import Image

    out = picture.convert("RGBA")
    out.putalpha(Image.fromarray(alpha))
    return out


# --- the network on the chip ---------------------------------------------------------------------


def _free(*tensors):
    import ttnn

    for t in tensors:
        ttnn.deallocate(t)


class _Weights:
    """Reads the export's tensors and puts them on the chip at their stored formats."""

    def __init__(self, export, device):
        self.export, self.device = export, device
        self.formats = export.ben3_formats

    def read(self, name, shape=None):
        if name not in self.export.weight_map:
            raise ExportError(f"BEN3 export: missing tensor {name}")
        value = self.export.get(name)
        if shape is not None and tuple(value.shape) != tuple(shape):
            raise ExportError(f"BEN3 export: {name} is {tuple(value.shape)}, expected {shape}")
        return value

    def put(self, value, dtype="bf16"):
        import ttnn

        return ttnn.from_torch(
            value.contiguous(),
            dtype=weights.dtype(dtype),
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def row(self, name, n):
        return self.put(self.read(name, (n,)).reshape(1, 1, 1, n))

    def matrix(self, names, out, inp):
        """One matrix, or several of one format fused along their outputs."""
        names = [names] if isinstance(names, str) else names
        fmts = {self.formats.get(name, "bf16") for name in names}
        if len(fmts) != 1:
            raise ExportError(f"BEN3 export: {names} must share one format")
        w = torch.cat([self.read(name, (out // len(names), inp)) for name in names])
        return ops.matrix(self.device, w, fmts.pop(), kernel=False)


class _Linear:
    def __init__(self, w, name, out, inp, *, repeat=1):
        self.weight = w.matrix(name + ".weight", out * repeat, inp)
        self.bias = w.put(w.read(name + ".bias", (out,)).repeat(repeat).reshape(1, 1, 1, -1))

    def __call__(self, x, mc=None):
        return _matmul(x, self.weight, self.bias, mc)


def _matmul(x, weight, bias=None, mc=None):
    import ttnn

    grid = x.device().compute_with_storage_grid_size()
    return ttnn.linear(
        x,
        weight,
        bias=bias,
        dtype=ttnn.bfloat16,
        core_grid=ttnn.CoreGrid(y=grid.y, x=grid.x),
        compute_kernel_config=ops.compute_config(matmul=True, device=x.device()),
        memory_config=mc or ttnn.DRAM_MEMORY_CONFIG,
    )


class _Layer:
    """One DINOv3 block: attention with rotary patch positions, then the GELU MLP."""

    def __init__(self, w, cfg, i, program):
        p, n = f"{ENC}layer.{i}.", cfg.width
        self.cfg, self.program = cfg, program
        a = p + "attention."
        self.qkv = w.matrix([a + q + "_proj.weight" for q in "qkv"], 3 * n, n)
        q, v = w.read(a + "q_proj.bias", (n,)), w.read(a + "v_proj.bias", (n,))
        self.qkv_bias = w.put(torch.cat([q, torch.zeros_like(q), v]).reshape(1, 1, 1, 3 * n))
        self.out = _Linear(w, a + "o_proj", n, n)
        self.up = _Linear(w, p + "mlp.up_proj", cfg.hidden, n)
        self.down = _Linear(w, p + "mlp.down_proj", n, cfg.hidden)
        self.norms = [
            (w.row(f"{p}norm{j}.weight", n), w.row(f"{p}norm{j}.bias", n)) for j in (1, 2)
        ]
        self.scales = [w.row(f"{p}layer_scale{j}.lambda1", n) for j in (1, 2)]

    def _norm(self, x, j, mc):
        import ttnn

        weight, bias = self.norms[j]
        return ttnn.layer_norm(
            x,
            epsilon=self.cfg.eps,
            weight=weight,
            bias=bias,
            compute_kernel_config=ops.compute_config(),
            memory_config=mc,
        )

    def _residual(self, x, y, j, mc):
        import ttnn

        scaled = ttnn.multiply(y, self.scales[j], memory_config=mc)
        _free(y)
        out = ttnn.add(x, scaled, memory_config=mc)
        _free(scaled)
        return out

    def __call__(self, x, cos, sin, mask, mc):
        import ttnn

        h = self._norm(x, 0, mc)
        qkv = _matmul(h, self.qkv, self.qkv_bias, mc)
        _free(h)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=self.cfg.heads,
            num_kv_heads=self.cfg.heads,
            transpose_k_heads=False,
            memory_config=mc,
        )
        _free(qkv)
        turned = []
        for t in (q, k):
            turned.append(
                ttnn.experimental.rotary_embedding_hf(
                    t, cos, sin, is_decode_mode=False, compute_kernel_config=ops.compute_config()
                )
            )
            _free(t)
        a = ttnn.transformer.scaled_dot_product_attention(
            *turned,
            v,
            attn_mask=mask,
            is_causal=False,
            program_config=self.program,
            compute_kernel_config=ops.compute_config(),
            memory_config=mc,
        )
        _free(*turned, v)
        joined = ttnn.experimental.nlp_concat_heads(a, memory_config=mc)
        _free(a)
        o = self.out(joined, mc)
        _free(joined)
        y = self._residual(x, o, 0, mc)

        h = self._norm(y, 1, mc)
        u = self.up(h, mc)
        _free(h)
        g = ttnn.gelu(u, fast_and_approximate_mode=False, memory_config=mc)
        _free(u)
        d = self.down(g, mc)
        _free(g)
        out = self._residual(y, d, 1, mc)
        _free(y)
        return out


class _Conv:
    """A 3x3 convolution with padding 1 whose map stays in DRAM and passes L1 in strips. Without
    a slice_config, TT-NN cuts the map into as few strips as fit the free L1."""

    def __init__(
        self, w, name, out, inp, height, width, *, stride=1, bias=True, repeat=1, relu=False
    ):
        import ttnn

        self.shape = {
            "device": w.device,
            "in_channels": inp,
            "out_channels": out * repeat,
            "batch_size": 1,
            "input_height": height,
            "input_width": width,
            "kernel_size": (3, 3),
            "stride": (stride, stride),
            "padding": (1, 1),
            "dilation": (1, 1),
            "groups": 1,
        }
        self.program = {
            "conv_config": ttnn.Conv2dConfig(
                weights_dtype=ttnn.bfloat16,
                config_tensors_in_dram=True,
                activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU) if relu else None,
            ),
            "compute_config": ops.compute_config(matmul=True, device=w.device),
            "slice_config": None,
        }
        self.prepare = dict(
            **self.shape,
            **self.program,
            input_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            input_layout=ttnn.TILE_LAYOUT,
            input_dtype=ttnn.bfloat16,
            output_dtype=ttnn.bfloat16,
        )
        self.bias = None
        if bias:
            value = w.read(name + ".bias", (out,)).repeat(repeat)
            self.bias = self.prepared_bias(value)
        self.weight = self.prepared(w.read(name + ".weight", (out * repeat, inp, 3, 3)))

    def prepared(self, weight):
        import ttnn

        host = ttnn.from_torch(weight.contiguous(), dtype=ttnn.bfloat16)
        return self._resident(
            ttnn.prepare_conv_weights(
                weight_tensor=host,
                weights_format="OIHW",
                has_bias=self.bias is not None,
                **self.prepare,
            )
        )

    def prepared_bias(self, bias):
        import ttnn

        host = ttnn.from_torch(bias.reshape(1, 1, 1, -1).contiguous(), dtype=ttnn.bfloat16)
        return self._resident(ttnn.prepare_conv_bias(bias_tensor=host, **self.prepare))

    def _resident(self, tensor):
        import ttnn

        if ttnn.is_tensor_storage_on_device(tensor):
            return tensor
        return ttnn.to_device(tensor, self.shape["device"], memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def __call__(self, x, weight=None, bias=None):
        import ttnn

        return ttnn.conv2d(
            input_tensor=x,
            weight_tensor=self.weight if weight is None else weight,
            bias_tensor=self.bias if bias is None else bias,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **self.shape,
            **self.program,
        )


def _shuffle(x, height, width, r):
    """[1, 1, H W, r r C] with channels (row, column, C) to [1, 1, r H r W, C]."""
    import ttnn

    c = x.shape[-1] // (r * r)
    sticks = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    _free(x)
    cells = ttnn.reshape(sticks, (height, width, r, r * c))
    turned = ttnn.permute(cells, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _free(cells)
    flat = ttnn.reshape(turned, (1, 1, height * r * width * r, c))
    out = ttnn.to_layout(flat, ttnn.TILE_LAYOUT)
    _free(turned)
    return out


class _Double:
    """Bilinear interpolation to twice the height and width with half-pixel centers."""

    def __init__(self, w, height, width):
        self.height, self.width = height, width
        m = double_matrix(width).reshape(1, 1, 2 * width, width).expand(1, height, -1, -1)
        self.columns = w.put(m)

    def __call__(self, x):
        import ttnn

        h, w, c = self.height, self.width, x.shape[-1]
        dram = ttnn.DRAM_MEMORY_CONFIG
        wide = ttnn.matmul(
            self.columns,
            ttnn.reshape(x, (1, h, w, c)),
            dtype=ttnn.bfloat16,
            compute_kernel_config=ops.compute_config(matmul=True, device=x.device()),
            memory_config=dram,
        )
        _free(x)
        w *= 2
        wide = ttnn.reshape(wide, (1, 1, h * w, c))

        def part(first, last):
            return ttnn.slice(wide, [0, 0, first * w, 0], [1, 1, last * w, c], memory_config=dram)

        rows = []
        for edge, body in ((part(0, 1), part(0, h - 1)), (part(1, h), part(h - 1, h))):
            near = ttnn.concat([edge, body], dim=2, memory_config=dram)
            _free(edge, body)
            mixed = ttnn.lerp(wide, near, 0.25, memory_config=dram)
            _free(near)
            rows.append(ttnn.reshape(mixed, (h, 1, w, c)))
        _free(wide)
        out = ttnn.concat(rows, dim=1, memory_config=dram)
        _free(*rows)
        return ttnn.reshape(out, (1, 1, 2 * h * w, c))


class _Unit:
    """x + conv(relu(conv(relu(x)))), the BatchNorms folded into the convolutions."""

    def __init__(self, w, name, n, height, width):
        self.first = _Conv(w, name + ".conv1", n, n, height, width, relu=True)
        self.second = _Conv(w, name + ".conv2", n, n, height, width)

    def __call__(self, x):
        import ttnn

        dram = ttnn.DRAM_MEMORY_CONFIG
        a = ttnn.relu(x, memory_config=dram)
        b = self.first(a)
        _free(a)
        c = self.second(b)
        _free(b)
        out = ttnn.add(c, x, memory_config=dram)
        _free(c)
        return out


class _Fusion:
    def __init__(self, w, block, n, height, width):
        p = f"{HEAD}scratch.refinenet{block}."
        self.lateral = _Unit(w, p + "resConfUnit1", n, height, width) if block < 4 else None
        self.unit = _Unit(w, p + "resConfUnit2", n, height, width)
        self.project = _Linear(w, p + "out_conv", n, n)
        self.double = _Double(w, height, width)

    def __call__(self, path, side=None):
        """The map before its interpolation. Interpolation weights sum to one, so the 1x1
        projection runs first, on a quarter of the pixels."""
        import ttnn

        if side is not None:
            r = self.lateral(side)
            _free(side)
            total = ttnn.add(path, r, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _free(path, r)
            path = total
        y = self.unit(path)
        _free(path)
        out = self.project(y)
        _free(y)
        return out


class Network:
    """The whole graph at one input size. Calling it only enqueues work: the result is the chosen
    mask [1, 1, H, W] in fp32 on the chip, with the ranking scores [1, 1, 1, masks]."""

    def __init__(self, export, device, height=None, width=None):
        import ttnn

        cfg = self.cfg = export.ben3_config
        self.device = device
        self.height, self.width = height or cfg.size, width or cfg.size
        if self.height % 32 or self.width % 1024:
            raise ValueError("BEN3 needs a height in steps of 32 and a width in steps of 1024")
        w = _Weights(export, device)
        rows, cols = self.rows, self.cols = self.height // cfg.patch, self.width // cfg.patch
        n, f = cfg.width, cfg.features
        self.count = rows * cols
        if self.count % TILE:
            raise ValueError("BEN3 needs a multiple of 32 patches")

        # Patches first, so that they fill whole tiles. The prefix tokens share the last tile row
        # with padding, which the mask hides from every query.
        self.tokens = self.count + TILE
        while self.tokens % SDPA_CHUNK:
            self.tokens += TILE
        self.embed = _Linear(w, ENC + "embeddings.patch_embeddings", n, 3 * cfg.patch**2)
        prefix = w.read(ENC + "embeddings.prefix_tokens", (cfg.prefix, n))
        tail = torch.zeros(1, 1, self.tokens - self.count, n, dtype=prefix.dtype)
        tail[0, 0, : cfg.prefix] = prefix
        self.prefix = w.put(tail)
        cos, sin = rope_tables(cfg, rows, cols)
        extra = self.tokens - self.count
        self.cos = w.put(torch.cat([cos, torch.ones(extra, cos.shape[1])])[None, None])
        self.sin = w.put(torch.cat([sin, torch.zeros(extra, sin.shape[1])])[None, None])
        mask = torch.zeros(1, 1, self.tokens, self.tokens)
        mask[..., self.count + cfg.prefix :] = MASKED
        self.mask = w.put(mask)
        program = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
            q_chunk_size=SDPA_CHUNK,
            k_chunk_size=SDPA_CHUNK,
            exp_approx_mode=False,
        )
        self.layers = [_Layer(w, cfg, i, program) for i in range(cfg.layers)]

        p = cfg.projections
        self.projects = [_Linear(w, f"{HEAD}projects.{i}", p[i], n) for i in range(4)]
        self.grow = [
            _Linear(w, f"{HEAD}resize_layers.{i}", p[i], p[i], repeat=r * r)
            for i, r in ((0, 4), (1, 2))
        ]
        self.shrink = _Conv(w, HEAD + "resize_layers.3", p[3], p[3], rows, cols, stride=2)
        self.sizes = [(rows * 4, cols * 4), (rows * 2, cols * 2), (rows, cols)]
        self.sizes.append((rows // 2, cols // 2))
        self.lateral = [
            _Conv(w, f"{HEAD}scratch.layer{i + 1}_rn", f, p[i], *self.sizes[i], bias=False)
            for i in range(4)
        ]
        self.fusion = [_Fusion(w, i + 1, f, *self.sizes[i]) for i in range(4)]

        c = HEAD + "classifier_head."
        self.rank = [_Linear(w, c + "2", 64, f), _Linear(w, c + "4", cfg.masks, 64)]
        m, half = HEAD + "mask_head.", (self.height // 2, self.width // 2)
        full = (self.height, self.width)
        self.smooth = _Conv(w, m + "output_conv1", f // 2, f, *half)
        self.expand = _Conv(w, m + "upsample_2x.0", 64, f // 2, *half, repeat=4, relu=True)
        self.refine = _Conv(w, m + "upsample_2x.2", 64, 64, *full, relu=True)
        self.heads, self.finals = [], []
        for i in range(cfg.masks):
            self.heads.append(_Conv(w, f"{m}mask_heads.{i}.0", 32, 64, *full, relu=True))
            self.finals.append(_Linear(w, f"{m}mask_heads.{i}.2", 1, 32))
        self.order = ttnn.from_torch(
            torch.arange(cfg.masks, dtype=torch.int32).reshape(1, 1, 1, -1),
            dtype=ttnn.uint32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.fixed = [
            [w.put(torch.full((1, 1, 1, 1), float(i == j))) for j in range(cfg.masks)]
            for i in range(cfg.masks)
        ]

    def encode(self, pixels):
        """The four feature maps [1, 1, patches, width] from the patch values."""
        import ttnn

        # Encoder activations can be live across another op's L1 workspace. In particular,
        # the full-resolution MLP allocates its wide output while the residual and norm are live.
        mc = ttnn.DRAM_MEMORY_CONFIG
        e = self.embed(pixels, mc)
        x = ttnn.concat([e, self.prefix], dim=2, memory_config=mc)
        _free(e)
        maps = []
        for i, layer in enumerate(self.layers, 1):
            y = layer(x, self.cos, self.sin, self.mask, mc)
            _free(x)
            x = y
            if i in self.cfg.taps:
                end = [1, 1, self.count, self.cfg.width]
                maps.append(ttnn.slice(x, [0, 0, 0, 0], end, memory_config=mc))
        _free(x)
        return maps

    def decode(self, maps):
        """The fused map at half size and the ranking scores."""

        sides = []
        for i, t in enumerate(maps):
            y = self.projects[i](t)
            _free(t)
            if i < 2:
                y = _shuffle(self.grow[i](y), self.rows, self.cols, 4 >> i)
            elif i == 3:
                small = self.shrink(y)
                _free(y)
                y = small
            sides.append(self.lateral[i](y))
            _free(y)
        path, low = sides[3], None
        for i in (3, 2, 1, 0):
            low = self.fusion[i](path, sides[i] if i < 3 else None)
            if i == 0:
                scores = self._scores(low)
            path = self.fusion[i].double(low)
        return path, scores

    def _scores(self, low):
        """Rank the hypotheses from the mean of the map. The interpolated map has the same mean."""
        import ttnn

        dram, kc = ttnn.DRAM_MEMORY_CONFIG, ops.compute_config()
        h, w = self.sizes[0]
        view = ttnn.reshape(low, (1, h, w, low.shape[-1]))
        x = ttnn.mean(view, dim=2, keepdim=True, compute_kernel_config=kc, memory_config=dram)
        x = ttnn.mean(x, dim=1, keepdim=True, compute_kernel_config=kc, memory_config=dram)
        return self.rank[1](ttnn.relu(self.rank[0](x)))

    def _choice(self, scores, hypothesis):
        """One [1, 1, 1, 1] switch per hypothesis: 1 for the chosen one and 0 for the others."""
        import ttnn

        if hypothesis is not None:
            return self.fixed[hypothesis]
        best = ttnn.argmax(ttnn.to_layout(scores, ttnn.ROW_MAJOR_LAYOUT), dim=-1, keepdim=True)
        best = ttnn.to_layout(best, ttnn.TILE_LAYOUT)
        on = ttnn.typecast(ttnn.eq(self.order, best), ttnn.bfloat16)
        on = ttnn.to_layout(on, ttnn.ROW_MAJOR_LAYOUT)
        return [
            ttnn.to_layout(ttnn.slice(on, [0, 0, 0, i], [1, 1, 1, i + 1]), ttnn.TILE_LAYOUT)
            for i in range(self.cfg.masks)
        ]

    @staticmethod
    def _chosen(switches, tensors):
        """The tensor whose switch is 1. Products with 0 and 1 and their sum are exact."""
        import ttnn

        dram, total = ttnn.DRAM_MEMORY_CONFIG, None
        for on, t in zip(switches, tensors, strict=True):
            y = ttnn.multiply(t, on, memory_config=dram)
            total = y if total is None else ttnn.add(total, y, memory_config=dram)
        return total

    def mask_of(self, path, switches):
        """The chosen head's mask [1, 1, H, W] in fp32. Only that head runs."""
        import ttnn

        dram = ttnn.DRAM_MEMORY_CONFIG
        x = self.smooth(path)
        _free(path)
        y = self.expand(x)
        _free(x)
        x = _shuffle(y, self.height // 2, self.width // 2, 2)
        y = self.refine(x)
        _free(x)
        x = self.heads[0](
            y,
            self._chosen(switches, [h.weight for h in self.heads]),
            self._chosen(switches, [h.bias for h in self.heads]),
        )
        _free(y)
        y = _matmul(
            x,
            self._chosen(switches, [f.weight for f in self.finals]),
            self._chosen(switches, [f.bias for f in self.finals]),
        )
        _free(x)
        # A tile holds one column of 32 pixels: turn each row of tiles, then gather the rows.
        x = ttnn.transpose(
            ttnn.reshape(y, (1, self.height, self.width, 1)), 2, 3, memory_config=dram
        )
        _free(y)
        y = ttnn.transpose(x, 1, 2, memory_config=dram)
        _free(x)
        return ttnn.sigmoid(ttnn.typecast(y, ttnn.float32), memory_config=dram)

    def __call__(self, pixels, hypothesis=None):
        path, scores = self.decode(self.encode(pixels))
        return self.mask_of(path, self._choice(scores, hypothesis)), scores


class BackgroundRemover:
    """A resident BEN3 export and its chip: RGB bytes in, an alpha plane out.

    With trace, the first picture runs eagerly and records the commands of a second pass, which
    the chip then replays for every later picture with the same choice of hypothesis."""

    def __init__(self, export, device, *, height=None, width=None, trace=False):
        self.network = Network(export, device, height, width)
        self.device, self.trace = device, trace
        self.traces, self.pixels = {}, None

    def _host(self, rgb):
        import ttnn

        n = self.network
        values = patches(resize_lanczos(rgb, n.height, n.width))
        return ttnn.from_torch(values, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    def _run(self, host, hypothesis):
        """The mask and the scores on the chip, and whether the caller frees them."""
        import ttnn

        if self.pixels is None:
            self.pixels = ttnn.to_device(host, self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            ttnn.copy_host_to_device_tensor(host, self.pixels)
        if not self.trace:
            return self.network(self.pixels, hypothesis), True
        if hypothesis not in self.traces:
            _free(*self.network(self.pixels, hypothesis))
            t = ttnn.begin_trace_capture(self.device, cq_id=0)
            out = self.network(self.pixels, hypothesis)
            ttnn.end_trace_capture(self.device, t, cq_id=0)
            self.traces[hypothesis] = t, out
        t, out = self.traces[hypothesis]
        ttnn.execute_trace(self.device, t, cq_id=0, blocking=False)
        return out, False

    def predict(self, rgb, hypothesis=None):
        """The mask [H, W] at network size in 0..1 and the ranking scores, read from the chip."""
        import ttnn

        if hypothesis is not None and hypothesis not in range(self.network.cfg.masks):
            raise ValueError(f"hypothesis must be 0 to {self.network.cfg.masks - 1}")
        (mask, scores), owned = self._run(self._host(rgb), hypothesis)
        out = ttnn.to_torch(mask).float()[0, 0], ttnn.to_torch(scores).float().reshape(-1)
        if owned:
            _free(mask, scores)
        return out

    def alpha(self, rgb, hypothesis=None):
        mask, _ = self.predict(rgb, hypothesis)
        return alpha_plane(mask, *rgb.shape[:2])

    def close(self):
        import ttnn

        for t, _ in self.traces.values():
            ttnn.release_trace(self.device, t)
        self.traces = {}


def _write_png(image, path):
    """Write beside the destination and rename, so that a failed run leaves no partial file."""
    path = Path(path).expanduser()
    part = path.with_name(f".{path.name}.part")
    try:
        image.save(part, format="PNG")
        part.replace(path)
    except BaseException:
        with suppress(OSError):
            part.unlink()
        raise


def run_cli(a):
    """`tensix-runner remove-background`: one picture to a PNG with an alpha channel."""
    import ttnn
    from PIL import Image

    from ..device import info, open_device

    if a.runs < 0:
        raise ValueError("--runs must be nonnegative")
    picture, rgb = load_picture(a.picture)
    export = Export(a.export)
    device = None
    try:
        if export.model_type != FAMILY:
            raise ExportError(f"{export.root}: {export.model_type} is not a BEN3 export")
        device = open_device(a.device_id, trace_region_size=TRACE_BYTES if a.trace else 0)
        print(f"device: {info(device)}", flush=True)
        start = perf_counter()
        remover = BackgroundRemover(export, device, trace=a.trace)
        ttnn.synchronize_device(device)
        load = perf_counter() - start
        start = perf_counter()
        mask, scores = remover.predict(rgb, a.hypothesis)
        alpha = alpha_plane(mask, *rgb.shape[:2])
        first = perf_counter() - start
        if a.out:
            _write_png(cut_out(picture, alpha), a.out)
        if a.mask:
            _write_png(Image.fromarray(alpha), a.mask)
        times = []
        for _ in range(a.runs):
            start = perf_counter()
            remover.alpha(rgb, a.hypothesis)
            times.append(perf_counter() - start)
        report = {
            "picture": [rgb.shape[1], rgb.shape[0]],
            "scores": [round(float(s), 4) for s in scores],
            "hypothesis": int(scores.argmax()) if a.hypothesis is None else a.hypothesis,
            "load_seconds": round(load, 2),
            "first_picture_seconds": round(first, 3),
        }
        if times:
            report["pictures"] = len(times)
            report["seconds_per_picture"] = round(sum(times) / len(times), 4)
            report["fastest_seconds"] = round(min(times), 4)
            report["slowest_seconds"] = round(max(times), 4)
        print(json.dumps(report))
        remover.close()
        return 0
    finally:
        try:
            if device is not None:
                ttnn.close_device(device)
        finally:
            export.close()
