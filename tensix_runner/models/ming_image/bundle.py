# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Validate a Ming-Image-0.2-Design bundle and upload its native TT tiles.

The bundle is the tensix-bfp-gptq `ming_image` export: seven components under one root config.
Opening a bundle checks the root config, the manifest's file list and lengths, every component's
index, tensor names, shapes, dtypes and packed-tile records. File digests are checked on request
(`verify_digests`), and a packed tensor's decoded BF16 digest whenever the host decodes it.
"""

import hashlib
import math
import re
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

from safetensors import SafetensorError
from ...host_memory import safe_open

from ... import ops
from ...export import FORMATS, ExportError
from ..z_image.bundle import (
    INDEX,
    TILE,
    TILE_BYTES,
    _digest,
    _file,
    _filename,
    _json,
    _match,
    _object,
    _positive,
    _require,
    _same_names,
    _tile_tensor,
)

FAMILY = "bailingmm_moe_v2_lite"
COMPONENTS = ("tokenizer", "scheduler", "mllm", "connector", "condition", "transformer", "vae")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
RECIPES = ("bfp8", "mixed")
SOURCE = {
    "model_id": "inclusionAI/Ming-Image-0.2-Design",
    "model_revision": "0d203f806e99f4979d26ea3d19f60a7bd4f2292b",
    "code_repository": "inclusionAI/Ming-Image",
    "code_revision": "041945f5c36d20cbf0fc6debc0a810a747e19644",
    "diffusers": "0.36.0",
    "transformers": "4.57.1",
    "tt_metal": "0.83.0",
}
DIT_AXES = (1536, 512, 512)


def _linear(shapes, name, out_dim, in_dim, bias=True):
    shapes[name + ".weight"] = (out_dim, in_dim)
    if bias:
        shapes[name + ".bias"] = (out_dim,)


def mllm_shapes(c, where):
    """Names, shapes and quantization groups of the conditioning model."""
    dim, heads, kv, head_dim, depth, vocab, experts, moe, dense = (
        _positive(c, k, where)
        for k in (
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "num_hidden_layers",
            "vocab_size",
            "num_experts",
            "moe_intermediate_size",
            "intermediate_size",
        )
    )
    first = c.get("first_k_dense_replace")
    shared = c.get("num_shared_experts")
    _require(
        type(first) is int
        and 0 <= first < depth
        and shared == 1
        and heads % kv == 0
        and head_dim % TILE == 0
        and head_dim % 4 == 0
        and c.get("partial_rotary_factor") == 0.5
        and c.get("rope_scaling", {}).get("type") == "video_rope"
        and c.get("use_qkv_bias") is False
        and c.get("use_bias") is False
        and c.get("norm_topk_prob") is True
        and c.get("hidden_act") == "silu"
        and experts % _positive(c, "n_group", where) == 0
        and all(d % TILE == 0 for d in (dim, moe, dense)),
        where,
        "unsupported Bailing MoE configuration",
    )
    shapes = {"model.word_embeddings.weight": (vocab, dim), "model.norm.weight": (dim,)}
    groups = {}
    for i in range(depth):
        p = f"model.layers.{i}."
        _linear(shapes, p + "attention.query_key_value", (heads + 2 * kv) * head_dim, dim, False)
        _linear(shapes, p + "attention.dense", dim, heads * head_dim, False)
        groups[p + "attention.query_key_value.weight"] = "matrix"
        groups[p + "attention.dense.weight"] = "matrix"
        for name in ("attention.q_norm", "attention.k_norm"):
            shapes[p + name + ".weight"] = (head_dim,)
        for name in ("input_layernorm", "post_attention_layernorm"):
            shapes[p + name + ".weight"] = (dim,)
        if i < first:
            mlp = {"gate_proj": (dense, dim), "up_proj": (dense, dim), "down_proj": (dim, dense)}
            for proj, shape in mlp.items():
                shapes[p + f"mlp.{proj}.weight"] = shape
                groups[p + f"mlp.{proj}.weight"] = "matrix"
            continue
        for gate in ("gate", "image_gate"):
            shapes[p + f"mlp.{gate}.weight"] = (experts, dim)
            shapes[p + f"mlp.{gate}.expert_bias"] = (experts,)
        for proj, shape in (("gate_proj", (moe, dim)), ("up_proj", (moe, dim))):
            shapes[p + f"mlp.shared_experts.{proj}.weight"] = shape
            shapes[p + f"mlp.experts.{proj}.weight"] = (experts, *shape)
        shapes[p + "mlp.shared_experts.down_proj.weight"] = (dim, moe)
        shapes[p + "mlp.experts.down_proj.weight"] = (experts, dim, moe)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            groups[p + f"mlp.shared_experts.{proj}.weight"] = "matrix"
            groups[p + f"mlp.experts.{proj}.weight"] = "wide"
    return shapes, groups


def connector_shapes(c, where):
    dim, heads, kv, depth, ffn = (
        _positive(c, k, where)
        for k in (
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "num_hidden_layers",
            "intermediate_size",
        )
    )
    head_dim = dim // heads
    _require(
        c.get("model_type") == "qwen2"
        and dim % heads == 0
        and head_dim % TILE == 0
        and ffn % TILE == 0
        and c.get("hidden_act") == "silu",
        where,
        "unsupported connector configuration",
    )
    shapes, groups = {"model.norm.weight": (dim,)}, {}
    for i in range(depth):
        p = f"model.layers.{i}."
        for proj, rows in (("q_proj", dim), ("k_proj", kv * head_dim), ("v_proj", kv * head_dim)):
            _linear(shapes, p + f"self_attn.{proj}", rows, dim)
        _linear(shapes, p + "self_attn.o_proj", dim, dim, False)
        _linear(shapes, p + "mlp.gate_proj", ffn, dim, False)
        _linear(shapes, p + "mlp.up_proj", ffn, dim, False)
        _linear(shapes, p + "mlp.down_proj", dim, ffn, False)
        for name in ("input_layernorm", "post_attention_layernorm"):
            shapes[p + name + ".weight"] = (dim,)
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
            groups[p + name + ".weight"] = "matrix"
        for name in ("self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            groups[p + name + ".weight"] = "matrix"
    return shapes, groups


def condition_shapes(c, llm_dim, connector_dim, dit, where):
    scales = c.get("img_gen_scales")
    layers = c.get("selected_hidden_states_layers")
    _require(
        isinstance(scales, list)
        and scales
        and isinstance(layers, list)
        and layers
        and c.get("use_identity_mlp") is True
        and c.get("use_learnable_token_condition") is True
        and c.get("use_vlm_directvlm_condition") is True
        and c.get("connector_norm") is False
        and c.get("text_encoder_norm") is False
        and c.get("diffusion_c_input_dim") == dit["cap_feat_dim"]
        and c.get("diffusion_inner_dim") == dit["dim"],
        where,
        "unsupported conditioning configuration",
    )
    wide = llm_dim * len(layers)
    shapes = {
        "query_tokens": (scales[-1] ** 2, llm_dim),
        "proj_directvlm.0.weight": (wide,),
    }
    _linear(shapes, "proj_in", connector_dim, llm_dim)
    _linear(shapes, "proj_out", dit["cap_feat_dim"], connector_dim)
    _linear(shapes, "proj_directvlm.1", dit["dim"], wide)
    return shapes


def dit_shapes(c, where):
    _match(
        c,
        {
            "_class_name": "DiffusionTransformer",
            "qk_norm": True,
            "all_patch_size": [2],
            "all_f_patch_size": [1],
            "alignment_padding_mode": "zero_masked",
        },
        where,
    )
    dim, channels, cap, heads, kv, depth, refiners = (
        _positive(c, k, where)
        for k in (
            "dim",
            "in_channels",
            "cap_feat_dim",
            "n_heads",
            "n_kv_heads",
            "n_layers",
            "n_refiner_layers",
        )
    )
    head_dim, ffn = dim // heads, dim * 8 // 3
    widths = c.get("axes_dims")
    _require(
        heads == kv
        and dim % heads == 0
        and head_dim % TILE == 0
        and ffn % TILE == 0
        and isinstance(widths, list)
        and len(widths) == 3
        and sum(widths) == head_dim,
        where,
        "unsupported DiT dimensions",
    )
    shapes, groups = {"cap_embedder.0.weight": (cap,)}, {}
    _linear(shapes, "cap_embedder.1", dim, cap)
    _linear(shapes, "all_x_embedder.2-1", dim, 4 * channels)
    _linear(shapes, "all_final_layer.2-1.linear", 4 * channels, dim)
    _linear(shapes, "all_final_layer.2-1.adaLN_modulation.1", dim, min(256, dim))
    _linear(shapes, "t_embedder.mlp.0", 1024, 256)
    _linear(shapes, "t_embedder.mlp.2", min(256, dim), 1024)
    for group, count in (
        ("noise_refiner", refiners),
        ("context_refiner", refiners),
        ("layers", depth),
    ):
        for i in range(count):
            p = f"{group}.{i}."
            for proj in ("to_q", "to_k", "to_v", "to_out.0"):
                _linear(shapes, p + f"attention.{proj}", dim, dim, False)
                groups[p + f"attention.{proj}.weight"] = "matrix"
            for proj, shape in (("w1", (ffn, dim)), ("w3", (ffn, dim)), ("w2", (dim, ffn))):
                shapes[p + f"feed_forward.{proj}.weight"] = shape
                groups[p + f"feed_forward.{proj}.weight"] = "wide"
            for norm in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"):
                shapes[p + norm + ".weight"] = (dim,)
            for norm in ("attention.norm_q", "attention.norm_k"):
                shapes[p + norm + ".weight"] = (head_dim,)
            if group != "context_refiner":
                _linear(shapes, p + "adaLN_modulation.0", 4 * dim, min(256, dim))
    rotary = {
        f"axis{i}": (n, w // 2, 2) for i, (w, n) in enumerate(zip(widths, DIT_AXES, strict=True))
    }
    return shapes, groups, rotary


def vae_widths(c):
    base, mult = c["base_dim"], c["dim_mult"]
    dims = [base * u for u in [mult[-1], *mult[::-1]]]
    return dims


def vae_shapes(c, where):
    _match(
        c,
        {
            "_class_name": "AutoencoderKLQwenImage",
            "num_res_blocks": 2,
            "attn_scales": [],
            "temperal_downsample": [False, True, True],
            "shift_factor": 0.0,
        },
        where,
    )
    z, out, base = (_positive(c, k, where) for k in ("z_dim", "input_channels", "base_dim"))
    mult = c.get("dim_mult")
    _require(mult == [1, 2, 4, 4], where, "unsupported VAE widths")
    dims = vae_widths(c)
    shapes = {}

    def conv(name, o, i, k=3):
        shapes[name + ".weight"] = (o, i, k, k)
        shapes[name + ".bias"] = (o,)

    def resnet(name, i, o):
        shapes[name + ".norm1.gamma"] = (i,)
        shapes[name + ".norm2.gamma"] = (o,)
        conv(name + ".conv1", o, i)
        conv(name + ".conv2", o, o)
        if i != o:
            conv(name + ".conv_shortcut", o, i, 1)

    conv("decoder.post_quant_conv", z, z, 1)
    conv("decoder.conv_in", dims[0], z)
    resnet("decoder.mid_block.resnets.0", dims[0], dims[0])
    resnet("decoder.mid_block.resnets.1", dims[0], dims[0])
    attn = "decoder.mid_block.attentions.0."
    shapes[attn + "norm.gamma"] = (dims[0],)
    conv(attn + "to_qkv", 3 * dims[0], dims[0], 1)
    conv(attn + "proj", dims[0], dims[0], 1)
    for i, (i_dim, o_dim) in enumerate(pairwise(dims)):
        width = i_dim // 2 if i > 0 else i_dim
        for j in range(3):
            resnet(f"decoder.up_blocks.{i}.resnets.{j}", width, o_dim)
            width = o_dim
        if i < len(mult) - 1:
            conv(f"decoder.up_blocks.{i}.upsamplers.0.resample.1", o_dim // 2, o_dim)
    shapes["decoder.norm_out.gamma"] = (dims[-1],)
    conv("decoder.conv_out", out, dims[-1])
    _require(base == dims[-1], where, "unexpected output width")
    return shapes


def _formats(root, shapes, groups, layer_prefix, recipe):
    path = root / "quant4.json"
    manifest = _json(path)
    _match(manifest, {"layer_prefix": layer_prefix, "default_format": "bf16"}, path)
    declared = {}

    def declare(name, record):
        name += "" if name.endswith(".weight") else ".weight"
        fmt = _object(record, name).get("format")
        _require(name in shapes and name not in declared, path, f"unknown or duplicate {name}")
        _require(fmt in FORMATS, name, "invalid format")
        declared[name] = fmt

    for layer, group in _object(manifest.get("layers"), path).items():
        _require(re.fullmatch(r"0|[1-9][0-9]*", layer), path, f"invalid layer {layer!r}")
        for name, record in _object(group, path).items():
            declare(f"{layer_prefix}{layer}.{name}", record)
    for name, record in _object(manifest.get("extra", {}), path).items():
        declare(name, record)
    formats = dict.fromkeys(shapes, "bf16") | declared
    for name, fmt in formats.items():
        allowed = {None: ("bf16",), "matrix": ("bfp8",), "wide": ("bfp8",)}[groups.get(name)]
        if groups.get(name) == "wide" and recipe == "mixed":
            allowed = ("bfp4",)
        _require(fmt in allowed, name, f"expected format in {allowed}, found {fmt!r}")
    return formats


def _packed_records(root, shapes, formats):
    path = root / "tensix_pack.json"
    manifest = _json(path)
    _match(
        manifest,
        {"format": "tensix-bfp-tiles", "format_version": 1, "tile": [32, 32], "face": [16, 16]},
        path,
    )
    records = _object(manifest.get("tensors"), path)
    packed = {name: fmt for name, fmt in formats.items() if fmt in TILE_BYTES}
    _same_names(records, packed, path)
    storage = {}
    for name, fmt in packed.items():
        record = _object(records[name], name)
        *stack, out_dim, in_dim = shapes[name]
        tiles = [in_dim // TILE, out_dim // TILE]
        count = math.prod(tiles)
        _match(
            record,
            {
                "format": fmt,
                "orientation": "transposed",
                "stored_shape": list(shapes[name]),
                "packed_shape": [in_dim, out_dim],
                "tiles": tiles,
                "bytes": math.prod(stack) * count * TILE_BYTES[fmt],
            },
            name,
        )
        _require(_digest(record.get("bf16_sha256")), name, "invalid bf16_sha256")
        storage[name] = ((*stack, count, TILE_BYTES[fmt]), "U8")
    return records, storage


class Component:
    """One validated weight component: logical reads and native DRAM uploads."""

    def __init__(self, root, config, shapes, *, groups=None, recipe=None, prefix=None, rotary=None):
        self.root, self.config, self.shapes = Path(root), config, shapes
        self.records, storage = {}, {}
        self.formats = dict.fromkeys(shapes, "bf16")
        if groups:
            self.formats = _formats(self.root, shapes, groups, prefix, recipe)
            self.records, storage = _packed_records(self.root, shapes, self.formats)
        index = _json(self.root / INDEX)
        self.weight_map = _object(index.get("weight_map"), self.root / INDEX)
        _same_names(self.weight_map, shapes, self.root / INDEX)
        shards, total = defaultdict(dict), 0
        for name, file in self.weight_map.items():
            _require(
                _filename(file, ".safetensors") and file != "rotary.safetensors",
                self.root,
                f"bad shard {file!r}",
            )
            shape, dtype = storage.get(name, (shapes[name], "BF16"))
            shards[file][name] = (tuple(shape), dtype)
            total += math.prod(shape) * (2 if dtype == "BF16" else 1)
        _match(_object(index.get("metadata"), self.root / INDEX), {"total_size": total}, self.root)
        shard_files = {p.name for p in self.root.glob("*.safetensors")} - {"rotary.safetensors"}
        _same_names(dict.fromkeys(shard_files), shards, self.root / INDEX)
        for file, expected in shards.items():
            _check_header(self.root / file, expected)
        self.rotary = {}
        if rotary is not None:
            path = self.root / "rotary.safetensors"
            _check_header(path, {name: (shape, "F32") for name, shape in rotary.items()})
            with safe_open(_file(path), framework="pt") as f:
                self.rotary = {name: f.get_tensor(name) for name in rotary}

    def _stored(self, name):
        file = self.weight_map.get(name)
        _require(file is not None, self.root, f"unknown weight {name}")
        try:
            with safe_open(_file(self.root / file), framework="pt") as shard:
                return shard.get_tensor(name)
        except (OSError, SafetensorError) as e:
            raise ExportError(f"{self.root}/{file}: cannot read {name}: {e}") from e

    def get(self, name):
        """Logical BF16 values; packed tensors are decoded and their BF16 digest checked."""
        stored = self._stored(name)
        if name in self.records:
            return unpack(name, stored, self.records[name])
        return stored

    def matrix(self, device, name):
        """A [in, out] linear weight on the device without repacking native tiles."""
        if name in self.records:
            record = self.records[name]
            return _tile_tensor(
                device, self._stored(name), record["packed_shape"], record["format"]
            )
        return ops.matrix(device, self._stored(name), "bf16", kernel=False)

    def stacked(self, device, name):
        """A stacked [n, out, in] weight as one [1, n, in, out] device tensor of native tiles."""
        record = self.records[name]
        count = record["stored_shape"][0]
        return _tile_tensor(
            device, self._stored(name), [1, count, *record["packed_shape"]], record["format"]
        )

    def fused(self, device, names):
        """Concatenate typed matrices on device along the output dimension at whole tiles."""
        import ttnn

        _require(
            len({self.formats[n] for n in names}) == 1
            and len({self.shapes[n][1] for n in names}) == 1
            and all(self.shapes[n][0] % TILE == 0 for n in names),
            self.root,
            "fused matrices need one format, one input width and whole output tiles",
        )
        parts = [self.matrix(device, n) for n in names]
        try:
            return ttnn.concat(parts, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        finally:
            for part in parts:
                ttnn.deallocate(part)

    fused_qkv = fused
    native_dit_component = True

    def row(self, device, name, dtype=None):
        """A vector as one [1, 1, 1, n] tiled device row."""
        import ttnn

        return ttnn.as_tensor(
            self.get(name).reshape(1, 1, 1, -1),
            dtype=dtype or ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )


def unpack(name, tensor, record):
    """Decode a 2-D or stacked 3-D packed tensor and check its BF16 digest."""
    import torch

    *stack, out_dim, in_dim = record["stored_shape"]
    bits, size = (3, 576) if record["format"] == "bfp4" else (7, 1088)
    tiles = [in_dim // TILE, out_dim // TILE]
    if tensor.dtype != torch.uint8 or list(tensor.shape) != [*stack, tiles[0] * tiles[1], size]:
        raise ExportError(f"{name}: packed bytes and record disagree")
    flat = tensor.reshape(-1, size)
    exponents = flat[:, :64].int().reshape(-1, 64, 1)
    codes = flat[:, 64:]
    if bits == 3:
        codes = torch.stack([codes & 15, codes >> 4], dim=-1)
    codes = codes.reshape(-1, 64, 16)
    magnitude = (codes & ((1 << bits) - 1)).float()
    values = torch.ldexp(magnitude, exponents - (126 + bits))
    values = torch.where((codes >> bits).bool() & (magnitude != 0), -values, values)
    count = math.prod(stack)
    faces = values.bfloat16().reshape(count, *tiles, 2, 2, 16, 16)
    matrices = faces.permute(0, 1, 3, 5, 2, 4, 6).reshape(count, in_dim, out_dim)
    result = matrices.transpose(1, 2).contiguous().reshape(record["stored_shape"])
    if hashlib.sha256(result.view(torch.uint8).numpy()).hexdigest() != record["bf16_sha256"]:
        raise ExportError(f"{name}: decoded values differ from bf16_sha256")
    return result


def _check_header(path, expected):
    try:
        with safe_open(_file(path), framework="pt") as shard:
            _same_names(dict.fromkeys(shard.keys()), expected, path)
            for name, (shape, dtype) in expected.items():
                part = shard.get_slice(name)
                _require(
                    tuple(part.get_shape()) == tuple(shape) and part.get_dtype() == dtype,
                    f"{path}/{name}",
                    f"expected {dtype} {list(shape)}, found {part.get_dtype()} {part.get_shape()}",
                )
    except (OSError, SafetensorError) as e:
        raise ExportError(f"{path}: invalid safetensors: {e}") from e


def _check_files(root, manifest, verify_digests):
    _match(manifest, {"schema_version": 1}, root)
    files = _object(manifest.get("files"), root / "manifest.json")
    present = {}
    for name in COMPONENTS:
        directory = root / name
        _require(directory.is_dir(), directory, "missing component")
        for path in directory.rglob("*"):
            if path.is_file() and path.name != "COMPLETE":
                present[path.relative_to(root).as_posix()] = path
    _same_names(files, present, root / "manifest.json")
    for name, path in present.items():
        entry = _object(files[name], name)
        size, digest = entry.get("bytes"), entry.get("sha256")
        _require(type(size) is int and path.stat().st_size == size, path, "wrong file length")
        _require(_digest(digest), path, "invalid sha256")
        if verify_digests:
            h = hashlib.sha256()
            with path.open("rb") as f:
                while chunk := f.read(1 << 24):
                    h.update(chunk)
            _require(h.hexdigest() == digest, path, "wrong sha256")


class MingBundle:
    """One validated Ming-Image bundle, located by its root config."""

    def __init__(self, root, *, verify_digests=True):
        self.root = Path(root).expanduser().resolve()
        self.config = config = _json(self.root / "config.json", follow_leaf=True)
        _match(
            config,
            {
                "model_type": FAMILY,
                "schema_version": 1,
                "components": {name: name for name in COMPONENTS},
                "rng_version": "philox4x32-10-box-muller-v1",
                "max_text_positions": 512,
            },
            self.root,
        )
        _match(_object(config.get("source"), self.root), SOURCE, self.root)
        self.precision_recipe = config.get("precision_recipe")
        _require(self.precision_recipe in RECIPES, self.root, "unknown precision recipe")
        self.max_text_positions = config["max_text_positions"]
        self.development_reduced = config.get("development_reduced", False)
        shapes = config.get("supported_shapes")
        _require(isinstance(shapes, list) and shapes, self.root, "expected image shapes")
        self.supported_shapes = frozenset(
            (
                _positive(_object(s, self.root), "width", self.root),
                _positive(s, "height", self.root),
            )
            for s in shapes
        )
        _require(
            all(w == h and w % 32 == 0 and 256 <= w <= 2048 for w, h in self.supported_shapes),
            self.root,
            "image shapes must be squares from 256 to 2048 in multiples of 32",
        )
        self.manifest = _json(self.root / config.get("file_manifest", "manifest.json"))
        _check_files(self.root, self.manifest, verify_digests)
        self._load_components()

    def _load_components(self):
        root = self.root
        self.tokenizer = root / "tokenizer"
        for file in TOKENIZER_FILES:
            _file(self.tokenizer / file)
        self.scheduler = _json(root / "scheduler" / "scheduler_config.json")
        _match(
            self.scheduler,
            {
                "_class_name": "FlowMatchEulerDiscreteScheduler",
                "num_train_timesteps": 1000,
                "schedule_version": "fixed-shift-inclusive-zero-v1",
            },
            root / "scheduler",
        )
        shift = self.scheduler.get("shift")
        _require(type(shift) in (int, float) and shift > 0, root / "scheduler", "invalid shift")
        recipe = self.precision_recipe

        llm = _json(root / "mllm" / "config.json")
        self.mllm_layout = _json(root / "mllm" / "layout.json")
        _match(
            self.mllm_layout,
            {
                "qkv_order": ["q", "k", "v"],
                "qk_order": "partial_rotary_quarters_0_2_1_3",
                "experts": "stacked",
                "position_offset": 128,
            },
            root / "mllm",
        )
        positions = self.max_text_positions + 2 * 128
        shapes, groups = mllm_shapes(llm, root / "mllm")
        head_dim = llm["head_dim"]
        rotary = {"cos": (positions, head_dim), "sin": (positions, head_dim)}
        rotary["w_lanes"] = (1, head_dim)
        self.mllm = Component(
            root / "mllm",
            llm,
            shapes,
            groups=groups,
            recipe=recipe,
            prefix="model.layers.",
            rotary=rotary,
        )

        connector = _json(root / "connector" / "config.json")
        shapes, groups = connector_shapes(connector, root / "connector")
        head_dim = connector["hidden_size"] // connector["num_attention_heads"]
        self.connector = Component(
            root / "connector",
            connector,
            shapes,
            groups=groups,
            recipe=recipe,
            prefix="model.layers.",
            rotary={"cos": (256, head_dim), "sin": (256, head_dim)},
        )

        dit = _json(root / "transformer" / "config.json")
        self.dit_layout = _json(root / "transformer" / "layout.json")
        _match(
            self.dit_layout,
            {"qkv_order": ["q", "k", "v"], "qk_order": "per_head_even_then_odd"},
            root / "transformer",
        )
        shapes, groups, rotary = dit_shapes(dit, root / "transformer")
        self.transformer = Component(
            root / "transformer",
            dit,
            shapes,
            groups=groups,
            recipe=recipe,
            prefix="layers.",
            rotary=rotary,
        )

        condition = _json(root / "condition" / "config.json")
        shapes = condition_shapes(
            condition, llm["hidden_size"], connector["hidden_size"], dit, root / "condition"
        )
        self.condition = Component(root / "condition", condition, shapes)
        scale = condition["img_gen_scales"][-1]
        _require(scale * scale == 256, root / "condition", "expected 256 query tokens")
        layers = condition["selected_hidden_states_layers"]
        _require(
            all(type(n) is int and 0 < n <= llm["num_hidden_layers"] for n in layers)
            and layers[-1] == llm["num_hidden_layers"],
            root / "condition",
            "selected layers must end at the final normed state",
        )

        vae = _json(root / "vae" / "config.json")
        self.vae_layout = _json(root / "vae" / "layout.json")
        _match(
            self.vae_layout,
            {"conv_source_layout": "OIHW", "temporal_reduction": "last_tap_single_frame"},
            root / "vae",
        )
        _require(vae.get("z_dim") == dit["in_channels"], root / "vae", "latent width disagrees")
        self.vae = Component(root / "vae", vae, vae_shapes(vae, root / "vae"))

    def close(self):
        pass
