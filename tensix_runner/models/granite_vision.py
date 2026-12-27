# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Granite-Embedding-748M-Vision-R2 on one chip: a bidirectional ModernBERT text encoder, a SigLIP2
NaFlex vision tower and its window Q-Former connector, with the normalized CLS vector and the
normalized 128-wide token vectors (late interaction) as outputs.

The host tokenizes, resizes and cuts an image into patches, and builds the geometry of a request:
attention masks, the interpolation weights of the learned position grids, and one-hot row
selections. Every product with a weight or an activation runs on the device."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .. import ops
from ..export import ExportError
from ..rope import HfRope

MODEL_TYPE = "modernvbertr2_granite_naflex_qformer"
TILE = 32
MAX_SEQ = 8192
# A finite mask value: a key chunk that is masked for a whole query row must not make the
# streaming softmax compute inf - inf.
MASKED = -1e9


def aligned(n, multiple=TILE):
    return -(-n // multiple) * multiple


@dataclass(frozen=True)
class Config:
    """The validated shapes of the three towers."""

    width: int
    heads: int
    layers: int
    hidden: int
    layer_types: tuple
    window: int
    thetas: dict
    norm_eps: float
    vocab: int
    extra_vocab: int
    image_token: int
    positions: int
    v_width: int
    v_heads: int
    v_layers: int
    v_hidden: int
    v_eps: float
    patch: int
    v_positions: int
    q_width: int
    q_heads: int
    q_hidden: int
    q_eps: float
    query_side: int
    window_side: int
    pe_grid: int
    newline: bool
    min_patches: int
    max_patches: int

    @property
    def d(self):
        return self.width // self.heads

    @property
    def v_d(self):
        return self.v_width // self.v_heads

    @property
    def q_d(self):
        return self.q_width // self.q_heads

    @property
    def v_side(self):
        return math.isqrt(self.v_positions)

    @classmethod
    def read(cls, config):
        if config.get("model_type") != MODEL_TYPE:
            raise NotImplementedError(f"expected model_type {MODEL_TYPE}")
        tc, vc, qc = config["text_config"], config["vision_config"], config["qformer_config"]

        def need(cond, what):
            if not cond:
                raise NotImplementedError(f"granite_vision: {what}")

        need(tc.get("model_type") == "modernbert", "a ModernBERT text encoder")
        need(not tc.get("attention_bias") and not tc.get("mlp_bias"), "bias-free text linears")
        need(not tc.get("norm_bias"), "bias-free text LayerNorms")
        need(tc.get("hidden_activation") == "gelu", "the exact GELU text MLP")
        need(tc.get("position_embedding_type", "absolute") == "absolute", "RoPE text positions")
        types = tuple(tc["layer_types"])
        need(len(types) == tc["num_hidden_layers"], "one layer type per text layer")
        need(set(types) <= {"full_attention", "sliding_attention"}, "global and local attention")
        rope = tc["rope_parameters"]
        thetas = {}
        for kind in set(types):
            params = rope[kind]
            need(params.get("rope_type", "default") == "default", "default RoPE")
            thetas[kind] = float(params["rope_theta"])
        need(vc.get("model_type") == "siglip2_vision_model", "a SigLIP2 vision tower")
        need(vc.get("hidden_act") == "gelu_pytorch_tanh", "the tanh GELU vision MLP")
        need(not vc.get("rope_scale"), "a vision tower without 2D RoPE")
        need(not vc.get("vision_use_head"), "a vision tower without a pooling head")
        need(vc.get("num_channels", 3) == 3, "RGB images")
        need(qc.get("num_hidden_layers") == 1, "a one-layer Q-Former")
        need(qc.get("cross_attention_frequency") == 1, "Q-Former cross attention")
        need(not qc.get("use_qformer_text_input"), "a Q-Former without text input")
        need(qc.get("hidden_act") == "gelu", "the exact GELU Q-Former MLP")
        need(qc.get("encoder_hidden_size") == vc["hidden_size"], "Q-Former keys at vision width")
        need(config.get("qformer_spatial_offset") is None, "area-pooled Q-Former queries")
        need(not config.get("use_resampler"), "no resampler")
        need(not config.get("num_bottleneck_tokens"), "no bottleneck tokens")
        need(config.get("hidden_size", tc["hidden_size"]) == tc["hidden_size"], "one text width")
        q_side, w_side = (int(s) for s in config["downsample_rate"].split("/"))
        need(0 < q_side < w_side and w_side % q_side == 0, "a q/w downsample rate")
        need(q_side * 2 == w_side, "2x2 area pooling")
        width, heads = tc["hidden_size"], tc["num_attention_heads"]
        need(width % heads == 0 and width // heads == 64, "text heads of width 64")
        need(vc["hidden_size"] % 32 == 0, "a tile-aligned vision width")
        need(qc["hidden_size"] == vc["hidden_size"], "Q-Former width equal to the vision width")
        need(qc["hidden_size"] // qc["num_attention_heads"] == 64, "Q-Former heads of width 64")
        positions = vc.get("num_patches", 4096)
        need(math.isqrt(positions) ** 2 == positions, "a square vision position grid")
        need(tc.get("local_attention", 0) > 0, "a local attention window")
        return cls(
            width=width,
            heads=heads,
            layers=tc["num_hidden_layers"],
            hidden=tc["intermediate_size"],
            layer_types=types,
            window=tc["local_attention"] // 2,
            thetas=thetas,
            norm_eps=float(tc.get("norm_eps", 1e-5)),
            vocab=tc["vocab_size"],
            extra_vocab=config.get("additional_vocab_size", 0),
            image_token=config["image_token_id"],
            positions=tc["max_position_embeddings"],
            v_width=vc["hidden_size"],
            v_heads=vc["num_attention_heads"],
            v_layers=vc["num_hidden_layers"],
            v_hidden=vc["intermediate_size"],
            v_eps=float(vc.get("layer_norm_eps", 1e-6)),
            patch=vc["patch_size"],
            v_positions=positions,
            q_width=qc["hidden_size"],
            q_heads=qc["num_attention_heads"],
            q_hidden=qc["intermediate_size"],
            q_eps=float(qc.get("layer_norm_eps", 1e-12)),
            query_side=q_side,
            window_side=w_side,
            pe_grid=config["projector_pos_embed_grid_size"]
            if config.get("use_projector_pos_embed")
            else 0,
            newline=bool(config.get("use_image_newline")),
            min_patches=config.get("min_num_patches", 576),
            max_patches=config.get("max_num_patches", 2880),
        )


def matrices(c):
    """(tensor name, [out, in]) of every linear weight, in tower order."""
    t, v, q = c.width, c.v_width, c.q_width
    for i in range(c.layers):
        base = f"text_model.layers.{i}."
        yield base + "attn.Wqkv.weight", (3 * t, t)
        yield base + "attn.Wo.weight", (t, t)
        yield base + "mlp.Wi.weight", (2 * c.hidden, t)
        yield base + "mlp.Wo.weight", (t, c.hidden)
    for i in range(c.v_layers):
        base = f"vision_model.encoder.layers.{i}."
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            yield base + f"self_attn.{proj}.weight", (v, v)
        yield base + "mlp.fc1.weight", (c.v_hidden, v)
        yield base + "mlp.fc2.weight", (v, c.v_hidden)
    base = "connector.qformer.encoder.layer.0."
    for site in ("attention", "crossattention"):
        for proj in ("query", "key", "value"):
            yield f"{base}{site}.attention.{proj}.weight", (q, q)
        yield f"{base}{site}.output.dense.weight", (q, q)
    yield base + "intermediate_query.dense.weight", (c.q_hidden, q)
    yield base + "output_query.dense.weight", (q, c.q_hidden)
    yield "connector.out_linear.weight", (t, v)


def formats(export, c):
    """{tensor name: format} from quant4.json's flat `formats` table; unlisted matrices are bf16."""
    declared = export.manifest.get("formats", {})
    if not isinstance(declared, dict):
        raise ExportError(f"{export.root}: quant4.json formats must be an object")
    known = dict(matrices(c))
    out = {}
    for name in known:
        fmt = declared.get(name, "bf16")
        if fmt not in ("bf16", "bfp8", "bfp4"):
            raise ExportError(f"{name}: format {fmt!r} is not bf16, bfp8 or bfp4")
        out[name] = fmt
    unknown = sorted(set(declared) - set(known))
    if unknown:
        raise ExportError(f"{export.root}: quant4.json formats name unknown tensors {unknown[:3]}")
    return out


def checked(export, name, shape):
    """Read one indexed tensor at its expected shape, as bf16 (the Dense head may be float32)."""
    if name not in export.weight_map:
        raise ExportError(f"missing tensor {name}")
    value = export.get(name)
    if tuple(value.shape) != tuple(shape):
        raise ExportError(f"{name}: expected {tuple(shape)}, got {tuple(value.shape)}")
    if value.dtype != torch.bfloat16:
        if not torch.equal(value.to(torch.bfloat16).to(value.dtype), value):
            raise ExportError(f"{name}: values outside the BF16 grid")
        value = value.to(torch.bfloat16)
    return value


# ---- host geometry (no weights or activations) ----


def grid_resample(src_side, h, w, rows):
    """[rows, src_side^2] weights of torch's antialiased bilinear resize (half-pixel centers) of a
    square raster grid to h x w, read off the identity so they match F.interpolate exactly; zero
    rows past h * w."""
    n = src_side * src_side
    eye = torch.eye(n, dtype=torch.float32).reshape(n, 1, src_side, src_side)
    k = F.interpolate(eye, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
    return F.pad(k.reshape(n, h * w).T, (0, 0, 0, rows - h * w))


def area_pool(h, w, rows, cols):
    """[rows, cols] weights of a 2 x 2 mean from an h x w raster to an h/2 x w/2 raster."""
    m = torch.zeros(rows, cols)
    ph, pw = h // 2, w // 2
    for y in range(ph):
        for x in range(pw):
            for dy in range(2):
                for dx in range(2):
                    m[y * pw + x, (2 * y + dy) * w + 2 * x + dx] = 0.25
    return m


def window_of(h, w, side):
    """The window number of each raster cell for windows of side x side."""
    ys, xs = torch.arange(h).repeat_interleave(w), torch.arange(w).repeat(h)
    return (ys // side) * (w // side) + xs // side


def in_window(h, w, side):
    """The cell index within its side x side window, row-major."""
    ys, xs = torch.arange(h).repeat_interleave(w), torch.arange(w).repeat(h)
    return (ys % side) * side + xs % side


def block_mask(q_groups, k_groups, rows, cols):
    """An additive [1, 1, rows, cols] mask: zero where the query and key groups agree, MASKED
    elsewhere and on every padding key."""
    m = torch.full((rows, cols), MASKED)
    allowed = q_groups[:, None] == k_groups[None, :]
    m[: len(q_groups), : len(k_groups)] = torch.where(allowed, 0.0, MASKED)
    return m.reshape(1, 1, rows, cols)


def text_masks(n, rows, window):
    """The global (padding only) and local (|i - j| <= window) additive masks, or None for a
    global mask with no padding keys."""
    i = torch.arange(rows)
    real = i < n
    local = (i[:, None] - i[None, :]).abs() <= window
    sliding = torch.where(local & real[None, :], 0.0, MASKED).reshape(1, 1, rows, rows)
    full = None if rows == n else torch.where(real[None, :], 0.0, MASKED).expand(rows, rows)
    return (None if full is None else full.reshape(1, 1, rows, rows)), sliding


def newline_layout(ph, pw, rows, cols):
    """A one-hot [rows, cols] row selection that spreads the pooled raster into rows of pw + 1
    tokens, and the [rows, 1] indicator of each row's last (newline) token."""
    sel, marks = torch.zeros(rows, cols), torch.zeros(rows, 1)
    for y in range(ph):
        for x in range(pw):
            sel[y * (pw + 1) + x, y * pw + x] = 1.0
        marks[y * (pw + 1) + pw, 0] = 1.0
    return sel, marks


def splice_layout(n, first, count, rows, cols):
    """A one-hot [rows, cols] selection that puts `count` image rows at text rows first.., and the
    [rows, 1] indicator of the text rows that keep their token embedding."""
    sel, keep = torch.zeros(rows, cols), torch.zeros(rows, 1)
    for j in range(count):
        sel[first + j, j] = 1.0
    keep[:n, 0] = 1.0
    keep[first : first + count, 0] = 0.0
    return sel, keep


def image_tokens(c, h, w):
    """The number of text rows one h x w patch grid becomes."""
    ph, pw = h * c.query_side // c.window_side, w * c.query_side // c.window_side
    return ph * pw + (ph if c.newline else 0)


# ---- device helpers ----


def _put(device, host, dtype=None, layout=None):
    import ttnn

    return ttnn.from_torch(
        host.contiguous(),
        dtype=dtype or ttnn.bfloat16,
        layout=layout or ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _rows4(x, rows=None):
    """View a 2D-like tensor as [1, 1, rows, width]."""
    import ttnn

    return ttnn.reshape(x, (1, 1, rows or x.shape[-2], x.shape[-1]))


class GraniteVision:
    """The three towers and both embedding heads, loaded for embedding only."""

    family = "granite_vision"

    def __init__(self, export, device, *, max_seq=MAX_SEQ, embedding_only=True, trace=False, **kw):
        import ttnn

        if trace:
            raise NotImplementedError("granite_vision: trace")
        unknown = set(kw) - {"layers", "head", "kernels"}
        if unknown:
            raise TypeError(f"granite_vision: unexpected options {sorted(unknown)}")
        self.device, self.export = device, export
        self.cfg = c = Config.read(export.config)
        self.max_seq = min(aligned(max_seq), MAX_SEQ, aligned(c.positions))
        self.fmts = formats(export, c)
        self.mats = {}
        for name, shape in matrices(c):
            w = checked(export, name, shape)
            self.mats[name] = ops.matrix(device, _pad_matrix(w), self.fmts[name], kernel=False)
        self.vecs = {}
        self._load_vectors()
        table = torch.cat(
            [
                checked(export, "text_model.embeddings.tok_embeddings.weight", (c.vocab, c.width)),
                checked(
                    export,
                    "text_model.embeddings.tok_embeddings.additional_embedding.weight",
                    (c.extra_vocab, c.width),
                ),
            ]
            if c.extra_vocab
            else [
                checked(export, "text_model.embeddings.tok_embeddings.weight", (c.vocab, c.width))
            ]
        )
        self.embedding = ttnn.as_tensor(
            table,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        pos = checked(
            export, "vision_model.embeddings.position_embedding.weight", (c.v_positions, c.v_width)
        )
        self.v_pos = ops.matrix(device, pos.T.contiguous(), "bf16", kernel=False)
        if c.pe_grid:
            pe = checked(export, "connector.pos_embed", (c.pe_grid**2, c.width))
            self.c_pos = ops.matrix(device, pe.T.contiguous(), "bf16", kernel=False)
        qside = c.query_side
        self.queries = self._table(
            checked(export, "connector.query", (1, qside * qside, c.q_width)).reshape(-1, c.q_width)
        )
        self.image_positions = self._table(
            checked(export, "connector.image_positions", (1, c.window_side**2, c.v_width)).reshape(
                -1, c.v_width
            )
        )
        if c.newline:
            # [in = 32, out = width] with the newline in row 0: one-hot marks place it exactly.
            row = checked(export, "connector.newline", (c.width,))
            self.newline = ops.matrix(
                device, F.pad(row.reshape(c.width, 1), (0, TILE - 1)), "bf16", kernel=False
            )
        self.dense = ops.matrix(device, dense_head(export, c.width), "bf16", kernel=False)
        self.ropes = {
            kind: HfRope(device, c.d, self.max_seq, theta) for kind, theta in c.thetas.items()
        }
        self.sdpa = ops.sdpa_config(device)

    # ---- loading ----

    def _table(self, rows):
        import ttnn

        return ttnn.as_tensor(
            rows.contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _vector(self, name, width, tiled=True):
        """A bias as a tiled row, or a LayerNorm parameter in the norm kernel's row layout."""
        import ttnn

        v = checked(self.export, name, (width,))
        if tiled:
            v = F.pad(v, (0, aligned(width) - width)).reshape(1, 1, 1, aligned(width))
            layout = ttnn.TILE_LAYOUT
        else:
            v = v.reshape(1, 1, width // TILE, TILE)
            layout = ttnn.ROW_MAJOR_LAYOUT
        return ttnn.as_tensor(
            v,
            dtype=ttnn.bfloat16,
            layout=layout,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _load_vectors(self):
        c, ex = self.cfg, self.export
        norms = ["text_model.embeddings.norm.weight", "text_model.final_norm.weight"]
        for i in range(c.layers):
            if i:
                norms.append(f"text_model.layers.{i}.attn_norm.weight")
            norms.append(f"text_model.layers.{i}.mlp_norm.weight")
        for name in norms:
            self.vecs[name] = self._vector(name, c.width, tiled=False)
        v, q = c.v_width, c.q_width
        biases = {"vision_model.embeddings.patch_embedding.bias": v}
        ln = ["vision_model.post_layernorm", "connector.norm"]
        for i in range(c.v_layers):
            base = f"vision_model.encoder.layers.{i}."
            for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
                biases[base + f"self_attn.{proj}.bias"] = v
            biases[base + "mlp.fc1.bias"] = c.v_hidden
            biases[base + "mlp.fc2.bias"] = v
            ln += [base + "layer_norm1", base + "layer_norm2"]
        base = "connector.qformer.encoder.layer.0."
        for site in ("attention", "crossattention"):
            for proj in ("query", "key", "value"):
                biases[f"{base}{site}.attention.{proj}.bias"] = q
            biases[f"{base}{site}.output.dense.bias"] = q
            ln.append(f"{base}{site}.output.LayerNorm")
        biases[base + "intermediate_query.dense.bias"] = c.q_hidden
        biases[base + "output_query.dense.bias"] = q
        biases["connector.out_linear.bias"] = c.width
        ln += [base + "output_query.LayerNorm", "connector.qformer.layernorm"]
        for name, width in biases.items():
            self.vecs[name] = self._vector(name, width)
        for prefix in ln:
            for field in ("weight", "bias"):
                self.vecs[f"{prefix}.{field}"] = self._vector(f"{prefix}.{field}", v, tiled=False)
        self.vecs["vision_model.embeddings.patch_embedding.weight"] = ops.matrix(
            self.device,
            checked(ex, "vision_model.embeddings.patch_embedding.weight", (v, 3 * c.patch**2)),
            "bf16",
            kernel=False,
        )

    # ---- building blocks ----

    def linear(self, x, name, bias=True):
        import ttnn

        w = self.mats.get(name + ".weight", self.vecs.get(name + ".weight"))
        y = ops.linear(x, w)
        if bias:
            y = ttnn.add(ops.rows(y, x.shape[-2]), self.vecs[name + ".bias"])
        return y

    def norm(self, x, name, eps, bias=True):
        import ttnn

        return ttnn.layer_norm(
            x,
            epsilon=eps,
            weight=self.vecs[name + ".weight"],
            bias=self.vecs[name + ".bias"] if bias else None,
            compute_kernel_config=ops.compute_config(),
        )

    def _heads(self, x, heads, d):
        """[1, 1, rows, heads * d] -> [1, heads, rows, aligned(d)] with zero head padding."""
        import ttnn

        rows = x.shape[-2]
        t = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (1, rows, heads, d))
        t = ttnn.transpose(t, 1, 2)
        if d != aligned(d):
            t = ttnn.pad(t, [(0, 0), (0, 0), (0, 0), (0, aligned(d) - d)], 0)
        return ttnn.to_layout(t, ttnn.TILE_LAYOUT)

    def _merge(self, a, rows, heads, d):
        """[1, heads, rows, aligned(d)] -> [1, 1, rows, heads * d]."""
        import ttnn

        a = ttnn.to_layout(a[..., :rows, :d], ttnn.ROW_MAJOR_LAYOUT)
        a = ttnn.reshape(ttnn.transpose(a, 1, 2), (1, 1, rows, heads * d))
        return ttnn.to_layout(a, ttnn.TILE_LAYOUT)

    def attend(self, q, k, v, mask, d):
        import ttnn

        return ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            attn_mask=mask,
            scale=d**-0.5,
            program_config=self.sdpa,
            compute_kernel_config=ops.compute_config(),
        )

    # ---- vision tower and connector ----

    def vision_block(self, x, i, mask):
        import ttnn

        c = self.cfg
        base = f"vision_model.encoder.layers.{i}."
        rows = x.shape[-2]
        h = self.norm(x, base + "layer_norm1", c.v_eps)
        q, k, v = (
            self._heads(self.linear(h, base + f"self_attn.{p}_proj"), c.v_heads, c.v_d)
            for p in "qkv"
        )
        a = self._merge(self.attend(q, k, v, mask, c.v_d), rows, c.v_heads, c.v_d)
        x = ttnn.add(x, self.linear(a, base + "self_attn.out_proj"))
        h = self.linear(self.norm(x, base + "layer_norm2", c.v_eps), base + "mlp.fc1")
        return ttnn.add(x, self.linear(ops.gelu_tanh(h), base + "mlp.fc2"))

    def qformer(self, queries, keys, self_mask, cross_mask, observe=None):
        """BLIP-2's post-norm Q-Former layer over every window at once (block masks keep the
        windows apart)."""
        import ttnn

        c = self.cfg
        base = "connector.qformer.encoder.layer.0."
        x = self.norm(queries, "connector.qformer.layernorm", c.q_eps)
        rows = x.shape[-2]

        def attention(site, x, source, mask):
            q = self._heads(self.linear(x, f"{base}{site}.attention.query"), c.q_heads, c.q_d)
            k = self._heads(self.linear(source, f"{base}{site}.attention.key"), c.q_heads, c.q_d)
            v = self._heads(self.linear(source, f"{base}{site}.attention.value"), c.q_heads, c.q_d)
            a = self._merge(self.attend(q, k, v, mask, c.q_d), rows, c.q_heads, c.q_d)
            out = ttnn.add(self.linear(a, f"{base}{site}.output.dense"), x)
            return self.norm(out, f"{base}{site}.output.LayerNorm", c.q_eps)

        x = attention("attention", x, x, self_mask)
        x = attention("crossattention", x, keys, cross_mask)
        h = self.linear(x, base + "intermediate_query.dense")
        h = self.linear(
            ttnn.gelu(h, variant=ttnn.GeluVariant.Accurate), base + "output_query.dense"
        )
        x = self.norm(ttnn.add(h, x), base + "output_query.LayerNorm", c.q_eps)
        if observe:
            observe("qformer", x)
        return x

    def image_features(self, patches, grid, observe=None):
        """[T, width] text rows for one image: patches [h * w, 3 * patch^2] in raster order."""
        import ttnn

        c, dev = self.cfg, self.device
        h, w = grid
        n = h * w
        if h % c.window_side or w % c.window_side:
            raise ValueError(f"patch grid {h} x {w} is not a multiple of {c.window_side}")
        rows = aligned(n)
        x = _put(
            dev, F.pad(patches.to(torch.bfloat16), (0, 0, 0, rows - n)).reshape(1, 1, rows, -1)
        )
        x = self.linear(x, "vision_model.embeddings.patch_embedding")
        pe = ops.linear(
            _put(dev, grid_resample(c.v_side, h, w, rows).reshape(1, 1, rows, -1)), self.v_pos
        )
        x = ttnn.add(x, pe)
        if observe:
            observe("vision embeddings", x)
        mask = None
        if rows != n:
            mask = _put(dev, block_mask(torch.zeros(rows), torch.zeros(n), rows, rows))
        for i in range(c.v_layers):
            x = self.vision_block(x, i, mask)
            if observe:
                observe(f"vision layer {i}", x)
        x = self.norm(x, "vision_model.post_layernorm", c.v_eps)
        if observe:
            observe("vision tower", x)
        # The connector: window keys with in-window positions, 2 x 2 area-pooled queries.
        feats = self.norm(x, "connector.norm", 1e-6)
        ph, pw = h // 2, w // 2
        m = ph * pw
        q_rows = aligned(m)
        pos_idx = F.pad(in_window(h, w, c.window_side), (0, rows - n)).int().reshape(1, rows)
        keys = ttnn.add(feats, self._gather(self.image_positions, pos_idx, rows))
        pooled = self._mm(
            _put(dev, area_pool(h, w, q_rows, rows).reshape(1, 1, q_rows, rows)), feats
        )
        q_idx = F.pad(in_window(ph, pw, c.query_side), (0, q_rows - m)).int().reshape(1, q_rows)
        queries = ttnn.add(pooled, self._gather(self.queries, q_idx, q_rows))
        q_win = window_of(ph, pw, c.query_side)
        k_win = window_of(h, w, c.window_side)
        self_mask = _put(dev, block_mask(q_win, q_win, q_rows, q_rows))
        cross_mask = _put(dev, block_mask(q_win, k_win, q_rows, rows))
        y = self.qformer(queries, keys, self_mask, cross_mask, observe)
        y = self.linear(y, "connector.out_linear")
        if c.pe_grid:
            k = grid_resample(c.pe_grid, ph, pw, q_rows).reshape(1, 1, q_rows, -1)
            y = ttnn.add(y, ops.linear(_put(dev, k), self.c_pos))
        if not c.newline:
            return y, m
        t = image_tokens(c, h, w)
        t_rows = aligned(t)
        sel, marks = newline_layout(ph, pw, t_rows, q_rows)
        y = self._mm(_put(dev, sel.reshape(1, 1, t_rows, q_rows)), y)
        marks = F.pad(marks, (0, TILE - 1)).reshape(1, 1, t_rows, TILE)
        y = ttnn.add(y, ops.linear(_put(dev, marks), self.newline))
        if observe:
            observe("connector", y)
        return y, t

    def _mm(self, a, b):
        """A product of two device tensors (geometry times activations)."""
        import ttnn

        return ttnn.matmul(
            a,
            b,
            compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=self.device),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _gather(self, table, idx, rows):
        import ttnn

        ids = ttnn.from_torch(
            idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
        )
        out = ttnn.embedding(ids, table, layout=ttnn.TILE_LAYOUT)
        return _rows4(out, rows)

    # ---- text encoder ----

    def text_block(self, x, i, masks, n_rows):
        import ttnn

        c = self.cfg
        base = f"text_model.layers.{i}."
        kind = c.layer_types[i]
        h = x if i == 0 else self.norm(x, base + "attn_norm", c.norm_eps, bias=False)
        qkv = ops.linear(h, self.mats[base + "attn.Wqkv.weight"])
        q, k, v = ops.split_qkv(qkv, c.heads, c.heads)
        cos, sin = self.ropes[kind].prefill(0, n_rows)
        q = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=False)
        k = ttnn.experimental.rotary_embedding_hf(k, cos, sin, is_decode_mode=False)
        a = ops.join_heads(self.attend(q, k, v, masks[kind], c.d))
        x = ttnn.add(x, ops.linear(a, self.mats[base + "attn.Wo.weight"]))
        u = ops.linear(
            self.norm(x, base + "mlp_norm", c.norm_eps, bias=False),
            self.mats[base + "mlp.Wi.weight"],
        )
        inp = ttnn.slice(u, [0, 0, 0, 0], [1, 1, n_rows, c.hidden])
        gate = ttnn.slice(u, [0, 0, 0, c.hidden], [1, 1, n_rows, 2 * c.hidden])
        act = ttnn.multiply(ttnn.gelu(inp, variant=ttnn.GeluVariant.Accurate), gate)
        return ttnn.add(x, ops.linear(act, self.mats[base + "mlp.Wo.weight"]))

    def encode(self, tokens, image=None, observe=None):
        """The final-normed [1, 1, rows, width] hidden states and the real row count. `image` is
        (patches, grid) for a prompt whose image tokens are one contiguous run."""
        import ttnn

        c = self.cfg
        n = len(tokens)
        if not 1 <= n <= self.max_seq:
            raise ValueError(f"input of {n} tokens exceeds max_seq {self.max_seq}")
        rows = aligned(n)
        ids = torch.zeros(1, rows, dtype=torch.int32)
        ids[0, :n] = torch.tensor(tokens, dtype=torch.int32)
        if int(ids.max()) >= c.vocab + c.extra_vocab:
            raise ValueError("token id outside the vocabulary")
        dev_ids = ttnn.from_torch(
            ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
        )
        x = _rows4(ttnn.embedding(dev_ids, self.embedding, layout=ttnn.TILE_LAYOUT), rows)
        slots = [j for j, t in enumerate(tokens) if t == c.image_token]
        if image is not None:
            feats, count = self.image_features(*image, observe=observe)
            if len(slots) != count or slots != list(range(slots[0], slots[0] + count)):
                raise ValueError(f"expected one run of {count} image tokens, found {len(slots)}")
            sel, keep = splice_layout(n, slots[0], count, rows, feats.shape[-2])
            spliced = self._mm(_put(self.device, sel.reshape(1, 1, rows, -1)), feats)
            kept = self._mm(_put(self.device, torch.diag(keep[:, 0]).reshape(1, 1, rows, rows)), x)
            x = ttnn.add(kept, spliced)
        elif slots:
            raise ValueError("image tokens without an image")
        x = self.norm(x, "text_model.embeddings.norm", c.norm_eps, bias=False)
        if observe:
            observe("text embeddings", x)
        full, local = text_masks(n, rows, c.window)
        masks = {
            "full_attention": None if full is None else _put(self.device, full),
            "sliding_attention": _put(self.device, local),
        }
        for i in range(c.layers):
            x = self.text_block(x, i, masks, rows)
            if observe:
                observe(f"text layer {i}", x)
        x = self.norm(x, "text_model.final_norm", c.norm_eps, bias=False)
        return x, n

    # ---- outputs ----

    def _unit_rows(self, values):
        """L2-normalize each row of an fp32 [1, 1, rows, width] tensor on the device."""
        import ttnn

        cc = ops.compute_config("hifi4")
        scale = ttnn.max(ttnn.abs(values), dim=-1, keepdim=True, compute_kernel_config=cc)
        scaled = ttnn.div(values, scale, fast_and_approximate_mode=False)
        sums = ttnn.sum(ttnn.square(scaled), dim=-1, keepdim=True, compute_kernel_config=cc)
        return ttnn.multiply(scaled, ttnn.rsqrt(sums, fast_and_approximate_mode=False))

    def single(self, hidden, dimensions):
        """The normalized CLS row's first `dimensions` values."""
        import ttnn

        row = ttnn.slice(hidden, [0, 0, 0, 0], [1, 1, 1, dimensions])
        values = ttnn.typecast(row, ttnn.float32)
        if dimensions % TILE:
            values = ttnn.fill_implicit_tile_padding(values, 0.0)
        return ttnn.to_torch(self._unit_rows(values)).reshape(-1).tolist()

    def multi(self, hidden, n):
        """[n, 128] normalized token vectors (Sentence Transformers' Dense and Normalize)."""
        import ttnn

        d = ops.linear(hidden, self.dense)
        values = ttnn.typecast(d, ttnn.float32)
        out = ttnn.to_torch(self._unit_rows(values)).reshape(-1, d.shape[-1])
        return out[:n].float()

    def text_embedding(self, tokens, dimensions):
        hidden, _ = self.encode(tokens)
        return self.single(hidden, dimensions)

    def embed(self, tokens, dimensions, image=None, multi_vector=False):
        """One input's single vector, or its token vectors with multi_vector."""
        hidden, n = self.encode(tokens, image)
        return self.multi(hidden, n) if multi_vector else self.single(hidden, dimensions)


def dense_head(export, width):
    """Sentence Transformers' token projection [out, width] from 2_Dense, on the BF16 grid."""
    import json

    from ..host_memory import safe_open

    root = export.root / "2_Dense"
    try:
        info = json.loads((root / "config.json").read_text())
        with safe_open(root / "model.safetensors", "pt") as f:
            w = f.get_tensor("linear.weight")
    except (OSError, ValueError, KeyError) as e:
        raise ExportError(f"{root}: cannot read the multi-vector head: {e}") from e
    if (
        info.get("bias")
        or info.get("in_features") != width
        or tuple(w.shape)
        != (
            info.get("out_features"),
            width,
        )
    ):
        raise ExportError(
            f"{root}: expected a bias-free [{info.get('out_features')}, {width}] head"
        )
    if "Identity" not in info.get("activation_function", "Identity"):
        raise NotImplementedError("granite_vision: the multi-vector head must be linear")
    if not torch.equal(w.to(torch.bfloat16).to(w.dtype), w):
        raise ExportError(f"{root}: the multi-vector head is not on the BF16 grid")
    return w.to(torch.bfloat16)


def _pad_matrix(w):
    """Zero-pad a [out, in] weight to whole tiles (the 4304-wide vision MLP)."""
    out, inp = w.shape
    if out % TILE or inp % TILE:
        w = F.pad(w, (0, aligned(inp) - inp, 0, aligned(out) - out))
    return w


def check_export(export, a, layers=None):
    """tensix-runner check: every linear weight (and the token head) packs at its format without
    moving a value; --layers selects text and vision layers by number."""
    import time

    c = Config.read(export.config)
    fmts = formats(export, c)
    dev = None
    if a.host:
        from ..bfp import on_grid

        def exact(w, fmt):
            return on_grid(w, fmt)
    else:
        from .. import weights

        if a.device:
            from ..device import info, open_device

            dev = open_device(a.device_id)
            print(f"device: {info(dev)}", flush=True)

        def exact(w, fmt):
            return weights.check(_pad_matrix(w), fmt, dev)

    t0, n, bad = time.monotonic(), 0, []
    try:
        named = [(name, shape, fmts[name]) for name, shape in matrices(c)]
        named.append(("2_Dense/linear.weight", None, "bf16"))
        for name, shape, fmt in named:
            parts = name.split(".")
            index = {"text_model": 2, "vision_model": 3}.get(parts[0])
            if layers is not None and index is not None and int(parts[index]) not in layers:
                continue
            w = dense_head(export, c.width) if shape is None else checked(export, name, shape)
            n += 1
            if not exact(w, fmt):
                bad.append(name)
                print(f"MOVED {name} ({fmt})", flush=True)
    finally:
        if dev is not None:
            import ttnn

            ttnn.close_device(dev)
    how = "torch's grid check" if a.host else ("ttnn through DRAM" if a.device else "ttnn's packer")
    print(
        f"{export.root.name}: {n - len(bad)} of {n} matrices exact ({how}) "
        f"in {time.monotonic() - t0:.0f} s"
    )
    return int(bool(bad))
