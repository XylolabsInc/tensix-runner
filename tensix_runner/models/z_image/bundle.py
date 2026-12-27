# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Validate the Z-Image v1 bundle and transfer its native TT tiles."""

import hashlib
import json
import math
import os
import re
import stat
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import SafetensorError

from ... import ops
from ...export import FORMATS, ExportError, _unique_records
from ...host_memory import safe_open

COMPONENTS = ("tokenizer", "scheduler", "text_encoder", "transformer", "vae")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
INDEX = "model.safetensors.index.json"
TILE = 32
TILE_BYTES = {"bfp4": 576, "bfp8": 1088}
RECIPES = ("mixed", "bfp8")
SHA256 = re.compile(r"[0-9a-f]{64}")
TEXT_LAYERS = 36
JOINT_LAYERS = 30
REFINER_LAYERS = 2
REDUCED_TEXT_LAYERS = 2
REDUCED_DIT_LAYERS = 1

_TEXT_ARCHITECTURE = {
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": 40960,
    "rms_norm_eps": 1e-6,
}
_DIT_ARCHITECTURE = {
    "dim": 3840,
    "in_channels": 16,
    "cap_feat_dim": 2560,
    "n_heads": 30,
    "n_kv_heads": 30,
    "axes_dims": [32, 48, 48],
    "axes_lens": [1536, 512, 512],
    "norm_eps": 1e-5,
}
_VAE_ARCHITECTURE = {
    "act_fn": "silu",
    "latent_channels": 16,
    "out_channels": 3,
    "layers_per_block": 2,
    "block_out_channels": [128, 256, 512, 512],
    "up_block_types": ["UpDecoderBlock2D"] * 4,
    "norm_num_groups": 32,
    "scaling_factor": 0.3611,
    "shift_factor": 0.1159,
}


def _require(condition, where, message):
    if not condition:
        raise ExportError(f"{where}: {message}")


def _object(value, where):
    _require(isinstance(value, dict), where, "expected an object")
    return value


def _file(path):
    _require(path.is_file() and not path.is_symlink(), path, "expected a regular file")
    return path


@contextmanager
def _open_regular(path, *, dir_fd=None, follow_leaf=False, label=None):
    flags = os.O_RDONLY | os.O_NONBLOCK
    if not follow_leaf:
        flags |= os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags, dir_fd=dir_fd), "rb") as file:
        info = os.fstat(file.fileno())
        _require(stat.S_ISREG(info.st_mode), label or path, "expected a regular file")
        yield file, info.st_size


def _json(path, *, follow_leaf=False):
    try:
        with _open_regular(path, follow_leaf=follow_leaf) as (file, _):
            value = json.loads(file.read(), object_pairs_hook=_unique_records)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ExportError(f"{path}: cannot read JSON: {e}") from e
    return _object(value, path)


def _match(fields, expected, where):
    for name, value in expected.items():
        actual = fields.get(name)
        _require(
            type(actual) is type(value) and actual == value, where, f"expected {name}={value!r}"
        )


def _positive(fields, key, where):
    value = fields.get(key)
    _require(type(value) is int and value > 0, where, f"{key} must be a positive integer")
    return value


def _digest(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _filename(name, suffix):
    return (
        isinstance(name, str)
        and "/" not in name
        and "\\" not in name
        and "\x00" not in name
        and name.endswith(suffix)
    )


def _same_names(actual, expected, where):
    missing, extra = expected.keys() - actual.keys(), actual.keys() - expected.keys()
    if missing or extra:
        raise ExportError(f"{where}: missing {sorted(missing)[:4]}, unexpected {sorted(extra)[:4]}")


def _component_files(root):
    assets = {}
    for name in COMPONENTS:
        directory = root / name
        _require(directory.is_dir() and not directory.is_symlink(), directory, "missing component")
        for path in directory.rglob("*"):
            if path.is_dir():
                _require(not path.is_symlink(), path, "unexpected directory symlink")
            else:
                assets[path.relative_to(root).as_posix()] = path
    return assets


def _copy_verified_asset(root_fd, name, entry, target, source):
    size, digest = entry.get("bytes"), entry.get("sha256")
    _require(type(size) is int and size >= 0, source, "invalid file length")
    _require(_digest(digest), source, "invalid file sha256")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with ExitStack() as stack:
            fd = root_fd
            parts = Path(name).parts
            for part in parts[:-1]:
                fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                stack.callback(os.close, fd)
            # A model store can link leaf files to content-addressed blobs.
            with (
                _open_regular(parts[-1], dir_fd=fd, follow_leaf=True, label=source) as (f, length),
                target.open("xb") as copy,
            ):
                _require(length == size, source, "wrong file length")
                checksum = hashlib.sha256()
                remaining = size
                while chunk := f.read(min(8 << 20, remaining + 1)):
                    remaining -= len(chunk)
                    _require(remaining >= 0, source, "wrong file length")
                    checksum.update(chunk)
                    copy.write(chunk)
                _require(remaining == 0, source, "wrong file length")
                _require(checksum.hexdigest() == digest, source, "wrong sha256")
        target.chmod(0o400)
    except OSError as e:
        raise ExportError(f"{source}: cannot snapshot file: {e}") from e


def _snapshot_files(root, manifest, destination):
    """Capture verified files in a private directory, with no live links to the export."""
    _match(manifest, {"schema_version": 1}, root)
    files = _object(manifest.get("files"), root / "manifest.json")
    assets = _component_files(root)
    markers = []
    for name in COMPONENTS:
        marker = f"{name}/COMPLETE"
        if marker in assets:
            path = _file(assets[marker]) if marker not in files else assets[marker]
            _require(
                path.is_file() and path.stat().st_size == 0, marker, "expected an empty marker"
            )
            if marker not in files:
                del assets[marker]
                markers.append(marker)
    _same_names(files, assets, root)
    try:
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for name, path in assets.items():
                _copy_verified_asset(
                    root_fd, name, _object(files[name], name), destination / name, path
                )
        finally:
            os.close(root_fd)
        for marker in markers:
            (destination / marker).touch(mode=0o400)
    except OSError as e:
        raise ExportError(f"{root}: cannot snapshot bundle: {e}") from e


def read_tokenizer_config(root):
    """Read the sole Z-Image chat template and its special-token settings."""
    path = root / "tokenizer_config.json"
    config = _json(path)
    template = config.get("chat_template")
    _require(isinstance(template, str) and template, path, "missing chat template")
    return config


def _pin_architecture(text, dit, vae, reduced, where):
    _match(text, _TEXT_ARCHITECTURE, where / "text_encoder")
    _match(dit, _DIT_ARCHITECTURE, where / "transformer")
    _match(vae, _VAE_ARCHITECTURE, where / "vae")
    _match(
        text,
        {"num_hidden_layers": REDUCED_TEXT_LAYERS if reduced else TEXT_LAYERS},
        where / "text_encoder",
    )
    _match(
        dit,
        {
            "n_layers": REDUCED_DIT_LAYERS if reduced else JOINT_LAYERS,
            "n_refiner_layers": REDUCED_DIT_LAYERS if reduced else REFINER_LAYERS,
        },
        where / "transformer",
    )
    for config, key, expected in (
        (text, "rope_theta", 1_000_000),
        (dit, "rope_theta", 256),
        (dit, "t_scale", 1000),
    ):
        value = config.get(key)
        _require(
            type(value) in (float, int) and value == expected, where, f"expected {key}={expected}"
        )


def _text_shapes(config, limit, where):
    _match(
        config,
        {"model_type": "qwen3", "tie_word_embeddings": True, "hidden_act": "silu"},
        where,
    )
    dim, ffn, heads, kv_heads, head_dim, depth, vocab, capacity = (
        _positive(config, k, where)
        for k in (
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "num_hidden_layers",
            "vocab_size",
            "max_position_embeddings",
        )
    )
    _require(
        depth >= 2
        and capacity >= limit
        and heads % kv_heads == 0
        and all(d % TILE == 0 for d in (dim, ffn, head_dim)),
        where,
        "unsupported Qwen3 dimensions",
    )
    eps = config.get("rms_norm_eps")
    _require(
        config.get("attention_bias", False) is False
        and config.get("use_sliding_window", False) is False
        and config.get("rope_scaling") is None
        and type(eps) in (int, float)
        and 0 < eps < math.inf,
        where,
        "unsupported Qwen3 attention or norm configuration",
    )
    q, kv = heads * head_dim, kv_heads * head_dim
    attention = {
        "self_attn.q_proj": (q, dim),
        "self_attn.k_proj": (kv, dim),
        "self_attn.v_proj": (kv, dim),
        "self_attn.o_proj": (dim, q),
    }
    mlp = {
        "mlp.gate_proj": (ffn, dim),
        "mlp.up_proj": (ffn, dim),
        "mlp.down_proj": (dim, ffn),
    }
    norms = {
        "self_attn.q_norm": (head_dim,),
        "self_attn.k_norm": (head_dim,),
        "input_layernorm": (dim,),
        "post_attention_layernorm": (dim,),
    }
    shapes = {"model.embed_tokens.weight": (vocab, dim), "model.norm.weight": (dim,)}
    formats = {}
    for i in range(depth):
        _block(shapes, formats, f"model.layers.{i}.", attention, mlp, norms)
    return shapes, formats, dict.fromkeys(("cos", "sin"), (limit, head_dim))


def _block(shapes, formats, prefix, attention, mlp, norms):
    for group in (attention, mlp, norms):
        shapes.update({prefix + name + ".weight": shape for name, shape in group.items()})
    formats.update(dict.fromkeys((prefix + name + ".weight" for name in attention), "attention"))
    formats.update(dict.fromkeys((prefix + name + ".weight" for name in mlp), "mlp"))


def _linear(shapes, name, out_dim, in_dim):
    shapes[name + ".weight"] = (out_dim, in_dim)
    shapes[name + ".bias"] = (out_dim,)


def _dit_shapes(config, where):
    _match(
        config,
        {
            "_class_name": "ZImageTransformer2DModel",
            "qk_norm": True,
            "all_patch_size": [2],
            "all_f_patch_size": [1],
        },
        where,
    )
    dim, channels, cap, heads, kv_heads, depth, refiners = (
        _positive(config, k, where)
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
    head_dim, ffn, time_dim = dim // heads, dim * 8 // 3, min(256, dim)
    _require(
        heads == kv_heads and dim % heads == 0 and head_dim % TILE == 0 and ffn % TILE == 0,
        where,
        "unsupported DiT dimensions",
    )
    axes = []
    for key in ("axes_dims", "axes_lens"):
        values = config.get(key)
        _require(
            isinstance(values, list)
            and len(values) == 3
            and all(type(n) is int and n > 0 for n in values),
            where,
            f"invalid {key}",
        )
        axes.append(values)
    widths, lengths = axes
    _require(
        sum(widths) == head_dim and all(w % 2 == 0 for w in widths), where, "invalid RoPE axes"
    )
    attention = dict.fromkeys(
        ("attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0"), (dim, dim)
    )
    mlp = {
        "feed_forward.w1": (ffn, dim),
        "feed_forward.w3": (ffn, dim),
        "feed_forward.w2": (dim, ffn),
    }
    norms = dict.fromkeys(("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"), (dim,))
    norms.update(dict.fromkeys(("attention.norm_q", "attention.norm_k"), (head_dim,)))
    shapes = {"cap_embedder.0.weight": (cap,), "cap_pad_token": (1, dim), "x_pad_token": (1, dim)}
    formats = {}
    _linear(shapes, "cap_embedder.1", dim, cap)
    _linear(shapes, "all_x_embedder.2-1", dim, 4 * channels)
    _linear(shapes, "all_final_layer.2-1.linear", 4 * channels, dim)
    _linear(shapes, "all_final_layer.2-1.adaLN_modulation.1", dim, time_dim)
    _linear(shapes, "t_embedder.mlp.0", 1024, 256)
    _linear(shapes, "t_embedder.mlp.2", time_dim, 1024)
    for group, count in (
        ("noise_refiner", refiners),
        ("context_refiner", refiners),
        ("layers", depth),
    ):
        for i in range(count):
            prefix = f"{group}.{i}."
            _block(shapes, formats, prefix, attention, mlp, norms)
            if group != "context_refiner":
                _linear(shapes, prefix + "adaLN_modulation.0", 4 * dim, time_dim)
    rotary = {
        f"axis{i}": (n, w // 2, 2) for i, (w, n) in enumerate(zip(widths, lengths, strict=True))
    }
    return shapes, formats, rotary


def _conv(shapes, name, out_dim, in_dim, kernel=3):
    shapes[name + ".weight"] = (out_dim, in_dim, kernel, kernel)
    shapes[name + ".bias"] = (out_dim,)


def _affine(shapes, name, dim):
    shapes[name + ".weight"] = shapes[name + ".bias"] = (dim,)


def _resnet(shapes, name, out_dim, in_dim):
    _affine(shapes, name + ".norm1", in_dim)
    _affine(shapes, name + ".norm2", out_dim)
    _conv(shapes, name + ".conv1", out_dim, in_dim)
    _conv(shapes, name + ".conv2", out_dim, out_dim)
    if in_dim != out_dim:
        _conv(shapes, name + ".conv_shortcut", out_dim, in_dim, 1)


def _vae_shapes(config, where):
    _match(
        config,
        {
            "_class_name": "AutoencoderKL",
            "mid_block_add_attention": True,
            "use_post_quant_conv": False,
        },
        where,
    )
    channels = config.get("block_out_channels")
    groups = _positive(config, "norm_num_groups", where)
    _require(
        isinstance(channels, list)
        and channels
        and all(type(n) is int and n > 0 and n % groups == 0 for n in channels)
        and config.get("up_block_types") == ["UpDecoderBlock2D"] * len(channels),
        where,
        "unsupported VAE block widths or types",
    )
    latent = _positive(config, "latent_channels", where)
    output = _positive(config, "out_channels", where)
    count = _positive(config, "layers_per_block", where) + 1
    shapes = {}
    dim = channels[-1]
    _conv(shapes, "decoder.conv_in", dim, latent)
    for i in range(2):
        _resnet(shapes, f"decoder.mid_block.resnets.{i}", dim, dim)
    attn = "decoder.mid_block.attentions.0."
    _affine(shapes, attn + "group_norm", dim)
    for proj in ("to_q", "to_k", "to_v", "to_out.0"):
        _linear(shapes, attn + proj, dim, dim)
    for i, width in enumerate(reversed(channels)):
        block = f"decoder.up_blocks.{i}."
        for j in range(count):
            _resnet(shapes, f"{block}resnets.{j}", width, dim)
            dim = width
        if i + 1 < len(channels):
            _conv(shapes, block + "upsamplers.0.conv", dim, dim)
    _affine(shapes, "decoder.conv_norm_out", dim)
    _conv(shapes, "decoder.conv_out", output, dim)
    return shapes


def _formats(root, shapes, quantized, layer_prefix, recipe):
    path = root / "quant4.json"
    manifest = _json(path)
    _match(manifest, {"layer_prefix": layer_prefix, "default_format": "bf16"}, path)
    if layer_prefix == "model.layers.":
        _match(manifest, {"qkv_order": ["q", "k", "v"]}, path)
    _require(
        not any(manifest.get(k) for k in ("online", "online_block", "online_signs")),
        path,
        "unsupported online rotation",
    )
    declared = {}

    def declare(name, record):
        if not name.endswith(".weight"):
            name += ".weight"
        info = _object(record, name)
        fmt = info.get("format")
        _require(name in shapes and name not in declared, path, f"unknown or duplicate {name}")
        _require(fmt in FORMATS and not info.get("online"), name, "invalid format")
        declared[name] = fmt

    for layer, group in _object(manifest.get("layers"), path).items():
        _require(re.fullmatch(r"0|[1-9][0-9]*", layer), path, f"invalid layer {layer!r}")
        for name, record in _object(group, path).items():
            declare(f"{layer_prefix}{layer}.{name}", record)
    for section in ("extra", "global_linears"):
        for name, record in _object(manifest.get(section, {}), path).items():
            declare(name, record)
    formats = dict.fromkeys(shapes, "bf16") | declared
    for name, fmt in formats.items():
        group = quantized.get(name)
        allowed = ("bf16",) if group is None else ("bfp8",)
        if group == "mlp" and recipe == "mixed":
            allowed = ("bfp4", "bfp8")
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
        out_dim, in_dim = shapes[name]
        tiles = [in_dim // TILE, out_dim // TILE]
        count = math.prod(tiles)
        _match(
            record,
            {
                "format": fmt,
                "orientation": "transposed",
                "stored_shape": [out_dim, in_dim],
                "packed_shape": [in_dim, out_dim],
                "tiles": tiles,
                "bytes": count * TILE_BYTES[fmt],
            },
            name,
        )
        _require(_digest(record.get("bf16_sha256")), name, "invalid bf16_sha256")
        storage[name] = ((count, TILE_BYTES[fmt]), "U8")
    return records, storage


def _verify_safetensors(path, expected, read=None):
    try:
        with safe_open(_file(path), framework="pt") as shard:
            _same_names(dict.fromkeys(shard.keys()), expected, path)
            for name, (shape, dtype) in expected.items():
                part = shard.get_slice(name)
                _require(
                    tuple(part.get_shape()) == shape and part.get_dtype() == dtype,
                    f"{path}/{name}",
                    f"expected {dtype} {list(shape)}, found {part.get_dtype()} {part.get_shape()}",
                )
                if read is not None:
                    read(shard, name)
    except (OSError, SafetensorError) as e:
        raise ExportError(f"{path}: invalid safetensors: {e}") from e


class Component:
    """A validated v1 weight component, with logical reads and native DRAM uploads."""

    def __init__(
        self,
        root,
        config,
        shapes,
        *,
        quantized=None,
        recipe=None,
        prefix=None,
        rotary=None,
        snapshot=None,
    ):
        self.root, self.config, self.shapes = root, config, shapes
        self._snapshot = snapshot
        self.records, storage = {}, {}
        self.formats = dict.fromkeys(shapes, "bf16")
        if quantized is not None:
            self.formats = _formats(root, shapes, quantized, prefix, recipe)
            self.records, storage = _packed_records(root, shapes, self.formats)
        index = _json(root / INDEX)
        self.weight_map = _object(index.get("weight_map"), root / INDEX)
        _same_names(self.weight_map, shapes, root / INDEX)
        shards, total = defaultdict(dict), 0
        for name, file in self.weight_map.items():
            _require(
                _filename(file, ".safetensors") and file != "rotary.safetensors",
                root,
                f"bad shard {file!r}",
            )
            shape, dtype = storage.get(name, (shapes[name], "BF16"))
            shards[file][name] = (shape, dtype)
            total += math.prod(shape) * (2 if dtype == "BF16" else 1)
        _match(_object(index.get("metadata"), root / INDEX), {"total_size": total}, root / INDEX)
        self.rotary = {}
        if rotary is not None:
            _verify_safetensors(
                root / "rotary.safetensors",
                {name: (shape, "F32") for name, shape in rotary.items()},
                lambda f, name: self.rotary.update({name: f.get_tensor(name)}),
            )
        shard_files = {p.name for p in root.glob("*.safetensors")}
        if rotary is not None:
            shard_files.discard("rotary.safetensors")
        _same_names(dict.fromkeys(shard_files), shards, root / INDEX)
        for file, expected in shards.items():
            _verify_safetensors(root / file, expected, self._verify_packed)

    def _verify_packed(self, shard, name):
        if name in self.records:
            from ...speech_export import unpack

            unpack(name, shard.get_tensor(name), self.records[name])

    def _stored(self, name):
        file = self.weight_map.get(name)
        _require(file is not None, self.root, f"unknown weight {name}")
        try:
            with safe_open(_file(self.root / file), framework="pt") as shard:
                return shard.get_tensor(name)
        except (OSError, SafetensorError) as e:
            raise ExportError(f"{self.root}/{file}: cannot read {name}: {e}") from e

    def get(self, name):
        """Read logical BF16 values in the export's lane order."""
        stored = self._stored(name)
        if name in self.records:
            from ...speech_export import unpack

            return unpack(name, stored, self.records[name])
        return stored

    def matrix(self, device, name):
        """Upload a linear weight in [in,out] order without repacking native BFP tiles."""
        if name in self.records:
            record = self.records[name]
            return _tile_tensor(
                device, self._stored(name), record["packed_shape"], record["format"]
            )
        return ops.matrix(device, self._stored(name), "bf16", kernel=False)

    def fused_qkv(self, device, names):
        """Concatenate typed matrices on device at whole output tiles."""
        import ttnn

        q, k, v = names
        shapes = [self.shapes[name] for name in (q, k, v)]
        _require(
            len({self.formats[name] for name in (q, k, v)}) == 1
            and len({shape[1] for shape in shapes}) == 1
            and all(shape[0] % TILE == 0 for shape in shapes),
            self.root,
            "QKV formats and tile dimensions must agree",
        )
        inputs = []
        try:
            for name in (q, k, v):
                inputs.append(self.matrix(device, name))
            return ttnn.concat(inputs, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        finally:
            for tensor in inputs:
                ttnn.deallocate(tensor)


class PackedSwiGLU(ops.SwiGLU):
    """Use the component's three native matrices with the runner's device SwiGLU."""

    def __init__(self, component, device, names):
        self.fmts = [component.formats[name] for name in names]
        self.bfp4_lofi = False
        self.gate, self.up, self.down = (component.matrix(device, name) for name in names)


def _tile_tensor(device, payload, shape, fmt):
    import torch
    import ttnn

    from ...weights import dtype

    host = ttnn.allocate_tensor_on_host(
        ttnn.Shape(shape), dtype(fmt), ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    # HostBuffer exposes the physical storage through DLPack, including the exponent bytes.
    buffer = host.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))
    torch.from_dlpack(buffer).copy_(payload.view(-1))
    return ttnn.to_device(host, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def read_text_encoder(root, limit, recipe, *, snapshot=None):
    """Open one text component for caption-only fixture replay."""
    root = Path(root)
    config = _json(root / "config.json")
    shapes, formats, rotary = _text_shapes(config, limit, root)
    return Component(
        root,
        config,
        shapes,
        quantized=formats,
        recipe=recipe,
        prefix="model.layers.",
        rotary=rotary,
        snapshot=snapshot,
    )


class TransformerComponent(Component):
    """Read a DiT component whose Q/K weights and norm gains use rotate-half order."""

    def __init__(self, root, recipe, *, snapshot=None):
        root = Path(root)
        config = _json(root / "config.json")
        self.layout = _json(root / "layout.json")
        _match(
            self.layout, {"qkv_order": ["q", "k", "v"], "qk_order": "per_head_even_then_odd"}, root
        )
        shapes, formats, rotary = _dit_shapes(config, root)
        super().__init__(
            root,
            config,
            shapes,
            quantized=formats,
            recipe=recipe,
            prefix="layers.",
            rotary=rotary,
            snapshot=snapshot,
        )


class ZImageBundle:
    """One fully verified image export, located by its root config."""

    def __init__(self, root):
        self.root = Path(root)
        # An installed variant can point at a complete export directory.
        try:
            root = self.root.resolve(strict=True)
        except (OSError, RuntimeError) as e:
            raise ExportError(f"{self.root}: cannot resolve bundle directory: {e}") from e
        self.config = config = _json(root / "config.json", follow_leaf=True)
        _match(
            config,
            {
                "model_type": "z_image_turbo",
                "schema_version": 1,
                "components": {name: name for name in COMPONENTS},
                "rng_version": "philox4x32-10-box-muller-v1",
                "max_text_positions": 512,
            },
            root,
        )
        _match(
            _object(config.get("source"), root),
            {
                "model_id": "Tongyi-MAI/Z-Image-Turbo",
                "model_revision": "f332072aa78be7aecdf3ee76d5c247082da564a6",
                "diffusers": "0.36.0",
                "transformers": "4.57.1",
                "tt_metal": "0.83.0",
            },
            root,
        )
        self.max_text_positions = config["max_text_positions"]
        self.precision_recipe = config.get("precision_recipe")
        _require(self.precision_recipe in RECIPES, root, "unknown precision recipe")
        self.development_reduced = config.get("development_reduced", False)
        _require(
            type(self.development_reduced) is bool, root, "development_reduced must be a boolean"
        )
        shapes = config.get("supported_shapes")
        _require(isinstance(shapes, list) and len(shapes) == 2, root, "expected two image shapes")
        self.supported_shapes = frozenset(
            (_positive(_object(shape, root), "width", root), _positive(shape, "height", root))
            for shape in shapes
        )
        _require(self.supported_shapes == {(256, 256), (1024, 1024)}, root, "invalid image shapes")
        manifest = config.get("file_manifest")
        _require(
            _filename(manifest, ".json") and manifest != "config.json",
            root,
            "invalid manifest path",
        )
        self.manifest = _json(root / manifest, follow_leaf=True)
        snapshot = TemporaryDirectory(prefix="zimage-bundle-")
        try:
            verified = Path(snapshot.name)
            _snapshot_files(root, self.manifest, verified)
            self._load_components(verified, snapshot)
        except BaseException:
            snapshot.cleanup()
            raise
        self._snapshot = snapshot

    def _load_components(self, root, snapshot):
        self.tokenizer = root / "tokenizer"
        for file in TOKENIZER_FILES:
            _file(self.tokenizer / file)
        self.tokenizer_config = read_tokenizer_config(self.tokenizer)
        self.scheduler = _json(root / "scheduler" / "scheduler_config.json")
        _match(
            self.scheduler,
            {
                "_class_name": "FlowMatchEulerDiscreteScheduler",
                "num_train_timesteps": 1000,
                "use_dynamic_shifting": False,
                "schedule_version": "fixed-shift-inclusive-zero-v1",
            },
            root / "scheduler",
        )
        _require(self.scheduler.get("shift") == 3, root / "scheduler", "expected shift=3")

        vae = root / "vae"
        vae_config = _json(vae / "config.json")
        _pin_architecture(
            _json(root / "text_encoder" / "config.json"),
            _json(root / "transformer" / "config.json"),
            vae_config,
            self.development_reduced,
            self.root,
        )
        self.text_encoder = read_text_encoder(
            root / "text_encoder",
            self.max_text_positions,
            self.precision_recipe,
            snapshot=snapshot,
        )
        self.transformer = TransformerComponent(
            root / "transformer", self.precision_recipe, snapshot=snapshot
        )
        dit_config, self.dit_layout = self.transformer.config, self.transformer.layout
        self.vae_layout = _json(vae / "layout.json")
        _match(
            self.vae_layout,
            {
                "conv_source_layout": "OIHW",
                "conv_prepared_layout": "TILE_LAYOUT",
                "conv_preparer": "ttnn.prepare_conv_weights",
                "activation_layout": "NHWC",
            },
            vae,
        )
        _require(
            dit_config["cap_feat_dim"] == self.text_encoder.config["hidden_size"],
            self.transformer.root,
            "caption width disagrees with text_encoder",
        )
        _require(
            dit_config["in_channels"] == vae_config.get("latent_channels"),
            vae,
            "latent channels disagree with transformer",
        )
        self.vae = Component(vae, vae_config, _vae_shapes(vae_config, vae), snapshot=snapshot)

    def close(self):
        self._snapshot.cleanup()
