# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""A Xylolabs Tensix export on disk: a Hugging Face checkpoint with formats from `quant4.json`
or, when it is absent, from the grids of the stored decoder projections.

The checkpoint's files are bf16 safetensors (sharded, with `model.safetensors.index.json`, or one
`model.safetensors`). Tensors are read one at a time and never held whole: `Export.get(name)`
opens each shard once and reads the tensor it is asked for."""

import hashlib
import json
import os
import re
from contextlib import suppress
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile

from .models import FAMILIES

FORMATS = ("bf16", "bfp8", "bfp4")
TERNARY_FORMAT = "tq2"
_SUMMARY_FORMATS = {"bfloat16": "bf16", "bfloat8_b": "bfp8", "bfloat4_b": "bfp4"}
EXPERT_GU = "mlp.experts.gate_up_proj"
EXPERT_GATE_UP = EXPERT_GU
EXPERT_DOWN = "mlp.experts.down_proj"
QWEN35_MOE = ("qwen3_5_moe", "qwen3_5_moe_text")
QWEN4_MOE = ("qwen4_moe", "qwen4_moe_text")
NEMOTRON_H = ("nemotron_h", "nemotron_h_puzzle", "nemotron_h_omni")
GRANITE_VISION = "modernvbertr2_granite_naflex_qformer"
ROUTER_VECTORS = ("router.scale", "router.per_expert_scale")


_EMBEDDING_KEYS = ("version", "pooling", "dimensions", "min_dimensions", "reduction")


class ExportError(ValueError):
    """The directory is not an export this runner can load."""


def check_text_prompt(export, tokens):
    """Reject media placeholders in exports whose runner only loads the text decoder."""
    family = FAMILIES.get(getattr(export, "model_type", None))
    if family == "unlimited_svg":
        media = {"image_token_id": 128815}  # <image> in the processor and upstream infer()
    elif family in ("kanana2_o", "qwen3_omni_moe"):
        config = export.config
        if family == "qwen3_omni_moe":
            config = config.get("thinker_config") or config
        media = {
            f"{kind}_token_id": config.get(f"{kind}_token_id")
            for kind in ("image", "audio", "video")
        }
    else:
        return
    ids = set(tokens)
    for name, token in media.items():
        if type(token) is int and token in ids:
            hint = (
                "; the text <image> is reserved for image input: write 'image element' instead"
                if family == "unlimited_svg"
                else ""
            )
            raise ValueError(f"{family}: {name}={token} is unsupported in text prompts{hint}")


def _tinyasr(config):
    return config.get("format") in ("TZF3", "TZF7") and config.get("architecture") in (
        "zipformer",
        "zapformer",
    )


def checkpoint_model_type(root):
    """Read the outer checkpoint type before opening weights or importing a decoder."""
    try:
        config = json.loads((Path(root).expanduser() / "config.json").read_text())
    except (OSError, ValueError):
        return None
    if isinstance(config, dict) and _tinyasr(config):
        return "tinyasr"
    return config.get("model_type") if isinstance(config, dict) else None


def is_chronos3(root):
    """Identify forecast commands before loading decoder-specific dependencies or options."""
    return checkpoint_model_type(root) == "chronos3"


def _unique_records(pairs):
    """Keep duplicate JSON keys visible while reading a strict export layout."""
    records = {}
    for name, value in pairs:
        if name in records:
            raise ExportError(f"{name}: duplicate record")
        records[name] = value
    return records


def expert_cache_dir(ex, layer):
    """The folder for one layer's packed experts under TENSIX_MOE_CACHE_DIR, or None when it is not set.

    Models of one architecture share every shape, so each set of weights gets its own subfolder:
    tensix_pack.json holds a SHA-256 of every tensor, and without it the shards' names, sizes, times and last 64 KiB count."""
    base = os.environ.get("TENSIX_MOE_CACHE_DIR") or os.environ.get("TENSIX_MOE_CACHE")
    if not base:
        return None
    identity = ex.expert_cache_identity if isinstance(ex, Export) else _expert_cache_identity(ex)
    return Path(base) / identity / f"layer_{layer:02d}"


def _expert_cache_identity(ex):
    root = Path(ex.root)
    try:
        identity = (root / "tensix_pack.json").read_bytes()
    except FileNotFoundError:
        shards = []
        for name in sorted(set(ex.weight_map.values())):
            with open(root / name, "rb") as f:
                stat = os.fstat(f.fileno())
                f.seek(max(0, stat.st_size - 65536))
                tail = hashlib.sha256(f.read()).hexdigest()
            shards.append((name, stat.st_size, stat.st_mtime_ns, tail))
        identity = json.dumps([shards, ex.weight_map], sort_keys=True).encode()
    return hashlib.sha256(identity).hexdigest()[:16]


class Export:
    # Defaults for objects built without __init__ (tests) and for every non-speech export.
    speech = False
    records = None
    decode_packed = True  # a subclass that reads tile records itself sets this False
    codec = None
    inkling = None
    embedding = None
    z_image = None
    ming_image = None

    def __init__(self, root, *, _tokenizer=False):
        self.root = Path(root).expanduser()
        cfg, man = self.root / "config.json", self.root / "quant4.json"
        if not cfg.is_file():
            raise ExportError(f"{self.root}: no config.json (not a Xylolabs Tensix export)")
        try:
            self.config = json.loads(cfg.read_text())
            if not isinstance(self.config, dict):
                raise ExportError(f"{cfg}: expected a JSON object")
            if _tinyasr(self.config):
                self.config["model_type"] = "tinyasr"
            if _tokenizer and self.config.get("model_type") != "qwen3_tts_tokenizer_12hz":
                raise NotImplementedError("unsupported speech tokenizer")
            self.speech = self.config.get("model_type") in ("qwen3_tts", "qwen3_tts_tokenizer_12hz")
            # speech_export tile records (unpacked per tensor), not tensix_bfp.packed records
            self.unpacks_records = self.speech or self.config.get("model_type") == "gigachat4"
            self.records = None
            self.codec = None
            self.inkling = None
            model_type = self.model_type
            pebble = FAMILIES.get(model_type) == "pebble"
            if pebble:
                from .models.pebble_export import Config

                self.config = json.loads(cfg.read_text(), object_pairs_hook=_unique_records)
                self.pebble = Config(self.config)
            if model_type == "unlimited_svg":
                from .models.unlimited_svg import Config

                Config(self.text_config)
            if model_type == "z_image_turbo":
                from .models.z_image.bundle import ZImageBundle

                self.z_image = ZImageBundle(self.root)
                self.config = self.z_image.config
                self.manifest = self.z_image.manifest
                self.weight_map, self.formats, self._handles = {}, {}, {}
                self.prefix = ""
                return
            if model_type == "bailingmm_moe_v2_lite":
                from .models.ming_image.bundle import MingBundle

                self.ming_image = MingBundle(self.root)
                self.config = self.ming_image.config
                self.manifest = self.ming_image.manifest
                self.weight_map, self.formats, self._handles = {}, {}, {}
                self.prefix = ""
                return
            raw = man.read_bytes() if man.exists() else None
            if (
                model_type in ("inkling2_loop", "inkling2_loop_text")
                and (self.root / "export.json").is_file()
            ):
                from .models.inkling2_loop import InklingExport

                if (self.root / "tensix_pack.json").exists():
                    raise ExportError(f"{self.root}: inkling2_loop does not read tensix_pack.json")
                self.inkling = InklingExport(self.root)
                self.manifest = self.inkling.manifest
                self.weight_map = {k: shard for k, (shard, _) in self.inkling.weight_map.items()}
                self.sha1 = hashlib.sha1((self.root / "export.json").read_bytes()).hexdigest()
                self._handles = {}
                self.prefix = ""
                self.formats = {}
                for key in self.weight_map:
                    fmt = self.inkling.precision_of(key)
                    if key.startswith("layers.") and fmt in FORMATS:
                        _, layer_str, proj = key.split(".", 2)
                        self.formats[(int(layer_str), proj)] = fmt
                return
            glm = model_type == "glm4_moe_lite"
            chronos = model_type == "chronos3"
            whisper = model_type == "whisper"
            read_options = (
                {"object_pairs_hook": _unique_records}
                if glm or chronos or whisper or pebble or self.speech or model_type == "gigachat4"
                else {}
            )
            if chronos:
                self.config = json.loads(cfg.read_text(), **read_options)
            if raw is None:
                if (
                    model_type
                    in (
                        "glm4_moe_lite",
                        "glm4v",
                        "glm4v_text",
                        "gpt_oss",
                        *NEMOTRON_H,
                        "chronos3",
                        "whisper",
                        "flung",
                        "minimax_h3_image_pruned_dit",
                        "minimax_h3_image",
                        "ben3",
                        GRANITE_VISION,
                        "minicpm5_moe",
                        "gigachat4",
                        "maxwell_moe",
                        "mixtral",
                        "kolibri1_1",
                        "bienenelfe1_1",
                    )
                    or self.speech
                    or pebble
                    or (
                        FAMILIES.get(model_type) == "gemma4"
                        and self.text_config.get("enable_moe_block")
                    )
                ):
                    raise ExportError(f"{self.root}: {model_type} requires quant4.json")
                self.manifest = {}
            elif model_type == "gpt_oss":
                from .models.gpt_oss import read_manifest

                self.manifest = read_manifest(raw, man, self.text_config)
            else:
                self.manifest = json.loads(raw, **read_options)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise ExportError(f"{self.root}: invalid config.json or quant4.json: {e}") from e
        if not isinstance(self.manifest, dict):
            raise ExportError(f"{man}: expected a JSON object")
        self.embedding = self._embedding_metadata(raw is not None)
        index = self.root / "model.safetensors.index.json"
        if index.is_file():
            index_bytes = index.read_bytes()
            try:
                index_data = json.loads(index_bytes, **read_options)
                self.weight_map = index_data["weight_map"]
            except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError) as e:
                raise ExportError(f"{index}: invalid weight_map") from e
        elif chronos:
            raise ExportError(f"{self.root}: Chronos-3 requires model.safetensors.index.json")
        elif (self.root / "model.safetensors").is_file():
            shard = "model.safetensors"
            with self._open_shard(shard) as f:
                self.weight_map = dict.fromkeys(f.keys(), shard)
            index_bytes = json.dumps(self.weight_map, sort_keys=True).encode()
        else:
            raise ExportError(
                f"{self.root}: no model.safetensors.index.json or model.safetensors "
                "(quant4.json alone does not hold weights)"
            )
        if not isinstance(self.weight_map, dict) or not all(
            isinstance(shard, str) for shard in self.weight_map.values()
        ):
            raise ExportError(f"{index}: expected tensor names mapped to shard names")
        for shard in set(self.weight_map.values()):  # an index is untrusted input
            if Path(shard).name != shard or shard in (".", "..") or "\\" in shard:
                raise ExportError(f"{index}: shard {shard!r} is not a file name beside it")
        self.sha1 = hashlib.sha1(raw if raw is not None else index_bytes).hexdigest()
        self._handles = {}
        self._verified = set()
        packed = (self.root / "tensix_pack.json").exists()
        if self.decode_packed and not self.unpacks_records and packed:
            from .packed_export import read_records  # torch, imported only for a packed export

            self.records = read_records(self.root, self.weight_map)
        if pebble:
            from .models.pebble_export import validate

            self.prefix = ""
            self.formats = validate(self)
            return
        if chronos:
            from .models.chronos3_export import Layout

            self.chronos3 = Layout(self, index_data.get("metadata"))
            self.formats = self.chronos3.formats
            self.prefix = ""
            return
        if model_type == "tinyasr":
            from .models.tinyasr import Config

            try:
                self.tinyasr_config = Config.read(self.root, self.config)
            except (KeyError, ValueError, OSError, TypeError) as e:
                raise ExportError(f"{self.root}: invalid TinyASR export: {e}") from e
            self.prefix = ""
            self.formats = {}
            return
        if model_type == "parakeet_tdt":
            from .models.parakeet_tdt import Config

            # Every tensor is used at its stored dtype; there is no per-layer format to read.
            self.parakeet_config = Config.of(self)
            self.prefix = ""
            self.formats = {}
            return
        if model_type == GRANITE_VISION:
            from .models.granite_vision import Config, formats

            self.prefix = "text_model."
            self.granite_formats = formats(self, Config.read(self.config))
            self.formats = {}
            for name, fmt in self.granite_formats.items():
                if name.startswith("text_model.layers."):
                    layer, proj = name.removeprefix("text_model.layers.").split(".", 1)
                    self.formats[(int(layer), proj.removesuffix(".weight"))] = fmt
            return
        if FAMILIES.get(model_type) in ("gr00t_n17", "gr00t_eagle"):
            self._shards = sorted(set(self.weight_map.values()))
            for shard in self._shards:
                path = Path(shard)
                if path.is_absolute() or ".." in path.parts or not shard.endswith(".safetensors"):
                    raise ExportError(f"{self.root}: invalid weight index")
                if not (self.root / path).is_file():
                    raise ExportError(f"{self.root}: missing weight shard {shard}")
            if model_type == "Gr00tN1d7":
                from .models.gr00t_n17 import LANGUAGE, quantized_matrices

                self.prefix = LANGUAGE
                self.gr00t_formats = {name: fmt for _, fmt, name in quantized_matrices(self)}
            else:
                from .models.gr00t_eagle import matrix_formats, resolve_spec

                self.gr00t_spec = resolve_spec(self.config)
                self.prefix = self.gr00t_spec.backbone_prefix + "language_model.model."
                self.gr00t_formats = matrix_formats(self, self.gr00t_spec)
            lm_prefix = self.prefix + "layers."
            self.formats = {}
            for name, fmt in self.gr00t_formats.items():
                if name.startswith(lm_prefix):
                    rest = name.removeprefix(lm_prefix).removesuffix(".weight")
                    layer_str, proj = rest.split(".", 1)
                    self.formats[(int(layer_str), proj)] = fmt
            return
        if raw is None:
            if model_type == "unlimited_svg":
                self._shards = sorted(
                    {
                        shard
                        for name, shard in self.weight_map.items()
                        if name.startswith("model.layers.")
                        or name
                        in ("lm_head.weight", "model.embed_tokens.weight", "model.norm.weight")
                    }
                )
            else:
                self._shards = sorted(set(self.weight_map.values()))
            if not self._shards:
                raise ExportError(f"{self.root}: invalid weight index")
            for shard in self._shards:
                path = Path(shard)
                if path.is_absolute() or ".." in path.parts or not shard.endswith(".safetensors"):
                    raise ExportError(f"{self.root}: invalid weight index")
                if not (self.root / path).is_file():
                    raise ExportError(f"{self.root}: missing weight shard {shard}")
            if model_type == "raon1_mini":  # its experts' bytes do not say what they pack at
                raise ExportError(f"{self.root}: raon1_mini requires quant4.json")
            if self.is_qwen4_moe:
                from .models.qwen4_moe import default_formats

                self.prefix = self._qwen4_prefix()
                self._default_head_format = "bfp8"
                self.formats = default_formats(self)
                return
            if self.is_qwen35_moe:
                from .models.qwen35_moe import default_formats as q35_default_formats

                self.prefix = self._qwen4_prefix()
                self._default_head_format = "bfp8"
                self.formats = q35_default_formats(self)
                return
            self._signature = self._shard_signature()
            self.prefix, self._projections = self._find_projections()
            return
        if model_type == "flung":
            from .models.flung import parse_flat_formats

            self.prefix = ""
            self.flung_formats = parse_flat_formats(self.manifest)
            self.formats = {}
            for name, fmt in self.flung_formats.items():
                if name.startswith("blocks.") and name.endswith(".weight"):
                    rest = name.removeprefix("blocks.").removesuffix(".weight")
                    layer_str, proj = rest.split(".", 1)
                    self.formats[(int(layer_str), proj)] = fmt
            return
        if model_type == "ben3":
            from .models.ben3 import Config, matrix_formats

            self.prefix = "encoder."
            self.ben3_config = Config.read(self.config)
            self.ben3_formats = matrix_formats(self.manifest)
            self.formats = {}
            for name, fmt in self.ben3_formats.items():
                if name.startswith("encoder.layer."):
                    layer, proj = name.removeprefix("encoder.layer.").split(".", 1)
                    self.formats[(int(layer), proj.removesuffix(".weight"))] = fmt
            return
        if model_type in ("minimax_h3_image_pruned_dit", "minimax_h3_image"):
            from .models.minimax_h3_image import parse_manifest_formats

            self.prefix = ""
            self.minimax_formats = parse_manifest_formats(self.manifest, self.records)
            self.formats = {
                (idx, proj): fmt
                for (kind, idx, proj), fmt in self.minimax_formats.items()
                if kind == "blocks"
            }
            return
        if whisper:
            from .models.whisper_config import Config, declarations, frontend

            self.speech_config = Config.read(self.config)
            frontend(self.root, self.speech_config.mel_bins)
            self.speech_formats = declarations(self, self.speech_config)
        if model_type == "granite_speech":
            from .models.granite_speech import layer_formats

            self.formats = layer_formats(self)
        else:
            self.formats = self._formats()
        if glm:
            from .models.glm47_export import Layout

            self.prefix = "model."
            self.glm47 = Layout(self)
        elif model_type in NEMOTRON_H:
            from .models.nemotron_h_export import Layout

            self.prefix = "backbone."
            self.layout = Layout(self)
        elif model_type == "granite_speech":
            from .models.granite_speech import tensor_names

            self.prefix = tensor_names(self.weight_map)[1]
        elif model_type == "gigachat4":
            from .models.gigachat4_export import Layout
            from .speech_export import read_records

            self.prefix = "model."
            self.records = read_records(self)
            self.gigachat4 = Layout(self)
        else:
            self.prefix = self._prefix()
        if self.records and FAMILIES.get(model_type) == "raon1":
            self._check_raon_packed_formats()
        if self.speech:
            from .speech_export import declarations, read_records

            self.records = read_records(self)
            self.tensor_formats = declarations(self)
            if self.model_type == "qwen3_tts":
                if self.config.get("tokenizer_type") != "qwen3_tts_tokenizer_12hz":
                    raise NotImplementedError("Qwen3-TTS requires the 12 Hz speech tokenizer")
                self.codec = Export(self.root / "speech_tokenizer", _tokenizer=True)
                if self.codec.manifest.get("variant") != self.manifest.get("variant"):
                    raise ExportError("speech tokenizer and talker precision variants disagree")
                if (self.codec.records is None) != (self.records is None):
                    raise ExportError("packed speech exports require tile records at both levels")

    def _embedding_metadata(self, has_manifest):
        path = self.root / "embedding.json"
        try:
            metadata = json.loads(
                path.read_text(encoding="utf-8"), object_pairs_hook=_unique_records
            )
            json.dumps(metadata, allow_nan=False)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, RecursionError) as e:
            raise ExportError(f"{path}: invalid embedding metadata: {e}") from e
        if not isinstance(metadata, dict):
            raise ExportError(f"{path}: expected a JSON object")
        if type(metadata.get("version")) is not int or metadata["version"] != 1:
            raise ExportError(f"{path}: expected version 1")
        granite = self.model_type == GRANITE_VISION
        if metadata.get("pooling") != ("cls" if granite else "last_token"):
            raise ExportError(f"{path}: expected {'cls' if granite else 'last_token'} pooling")
        width, minimum = metadata.get("dimensions"), metadata.get("min_dimensions")
        if type(width) is not int or not 1 <= width <= 16_384:
            raise ExportError(f"{path}: dimensions must be an integer from 1 to 16384")
        if type(minimum) is not int or not 1 <= minimum <= width:
            raise ExportError(f"{path}: min_dimensions must be an integer from 1 to dimensions")
        reduction = metadata.get("reduction")
        if reduction not in ("prefix", "none") or reduction == "none" and minimum != width:
            raise ExportError(f"{path}: expected prefix reduction or none with equal dimensions")
        tc = self.text_config
        if granite:
            extra = metadata.get("multi_vector_dimensions")
            if (
                set(metadata) - {*_EMBEDDING_KEYS, "multi_vector_dimensions"}
                or type(extra) is not int
                or not 1 <= extra <= 16_384
            ):
                raise ExportError(f"{path}: expected multi_vector_dimensions from 1 to 16384")
            if type(tc.get("hidden_size")) is not int or width != tc["hidden_size"]:
                raise ExportError(f"{path}: dimensions must match the model's hidden_size")
            if not has_manifest or not (self.root / "tokenizer.json").is_file():
                raise ExportError(f"{path}: embedding requires quant4.json and tokenizer.json")
            return metadata
        if self.config.get("model_type") != "qwen3" or self.model_type != "qwen3":
            raise ExportError(f"{path}: embedding requires a Qwen3 text export")
        if type(tc.get("hidden_size")) is not int or width != tc["hidden_size"]:
            raise ExportError(f"{path}: dimensions must match the model's hidden_size")
        limit = tc.get("max_position_embeddings")
        if type(limit) is not int or limit <= 0:
            raise ExportError(f"{path}: max_position_embeddings must be a positive integer")
        layer_types = tc.get("layer_types")
        rope = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        if (
            tc.get("is_causal", True) is not True
            or tc.get("attention_bias")
            or tc.get("use_sliding_window")
            or layer_types is not None
            and (
                not isinstance(layer_types, list) or any(t != "full_attention" for t in layer_types)
            )
            or tc.get("hidden_act", "silu") != "silu"
            or not isinstance(rope, dict)
            or rope.get("rope_type", rope.get("type", "default")) != "default"
        ):
            raise ExportError(f"{path}: unsupported Qwen3 decoder configuration")
        if not has_manifest or not (self.root / "tokenizer.json").is_file():
            raise ExportError(f"{path}: embedding requires quant4.json and tokenizer.json")
        return metadata

    @property
    def text_config(self):
        """The language model's config (multimodal checkpoints nest it as text_config)."""
        if self.config.get("model_type") == "unlimited_svg":
            return self.config  # the wrapper passes the outer config to DeepseekV2Model
        if self.config.get("model_type") == "qwen3_tts":
            return self.config["talker_config"]
        if self.config.get("model_type") == "qwen3_tts_tokenizer_12hz":
            return self.config["decoder_config"]
        if self.config.get("model_type") == "qwen3_omni_moe":
            thinker = self.config.get("thinker_config")
            if not isinstance(thinker, dict) or not isinstance(thinker.get("text_config"), dict):
                raise ExportError(
                    f"{self.root}: qwen3_omni_moe requires thinker_config.text_config"
                )
            return thinker["text_config"]
        if self.config.get("model_type") == "nemotron_h_omni":
            llm = self.config.get("llm_config")
            if not isinstance(llm, dict):
                raise ExportError(f"{self.root}: nemotron_h_omni requires llm_config")
            return llm
        return self.config.get("text_config", self.config)

    @property
    def model_type(self):
        if self.config.get("model_type") in ("chronos3", GRANITE_VISION):
            return self.config["model_type"]
        if self.config.get("model_type") in (
            "qwen3_tts",
            "qwen3_tts_tokenizer_12hz",
            "granite_speech",
            "z_image_turbo",
            "bailingmm_moe_v2_lite",
        ):
            return self.config["model_type"]
        if self.config.get("model_type") == "nemotron_h_omni":
            inner = self.text_config.get("model_type")
            if inner in (None, "nemotron_h"):
                return "nemotron_h_omni"
        return self.text_config.get("model_type") or self.config.get("model_type")

    @property
    def is_qwen35_moe(self):
        return self.model_type in QWEN35_MOE

    @property
    def is_qwen4_moe(self):
        return self.model_type in QWEN4_MOE

    def _qwen4_prefix(self):
        for candidate in ("model.language_model.", "model."):
            if f"{candidate}embed_tokens.weight" in self.weight_map:
                return candidate
        hits = [
            key[: -len("embed_tokens.weight")]
            for key in self.weight_map
            if key.endswith("embed_tokens.weight") and "mtp." not in key and "visual." not in key
        ]
        if len(hits) != 1:
            raise ExportError(f"{self.root}: expected one embed_tokens.weight for qwen4_moe")
        return hits[0]

    def _formats(self):
        """{(layer, projection): format} from quant4.json, e.g. (0, "self_attn.q_proj"): "bfp4"."""
        glm4v = self.model_type in ("glm4v", "glm4v_text")
        if (glm4v or self.model_type in ("qwen3_vl", "qwen3_vl_text")) and (
            self.manifest.get("online")
            or self.manifest.get("online_block", 0)
            or self.manifest.get("online_signs") is not None
        ):
            raise ExportError(f"{self.root}: unsupported global online rotation")
        if glm4v:
            self.glm4v_projections = {}
        out = {}
        nemotron = self.model_type in NEMOTRON_H
        seen_layers = set()
        layers = self.manifest.get("layers", {})
        if "layers" not in self.manifest and "formats" in self.manifest:
            layers = self._listed_layers()
        if self.manifest.get("format") == "tensix-packed" and type(layers) is int:
            if layers <= 0:
                raise ExportError(f"{self.root}: quant4.json lists no layers")
            num_layers = self.text_config.get("num_hidden_layers")
            if type(num_layers) is int and layers != num_layers:
                raise ExportError(
                    f"{self.root}: quant4.json declares {layers} layers, "
                    f"config declares {num_layers}"
                )
            if self.records is None:
                raise ExportError(f"{self.root}: tensix-packed manifest requires tensix_pack.json")
            layer_prefix = f"{self._qwen4_prefix()}layers."
            for name, rec in self.records.items():
                if not name.startswith(layer_prefix):
                    continue
                rest = name.removeprefix(layer_prefix)
                if "." not in rest:
                    continue
                layer_str, proj = rest.split(".", 1)
                if not layer_str.isdecimal():
                    continue
                i = int(layer_str)
                if i >= layers:
                    raise ExportError(f"{self.root}: packed tensor {name} exceeds layers={layers}")
                fmt = rec["format"]
                allowed = (*FORMATS, TERNARY_FORMAT) if self.is_ternary else FORMATS
                if fmt not in allowed:
                    raise ExportError(
                        f"layer {layer_str} {proj}: format {fmt!r} is not one of {allowed}"
                    )
                key = (i, proj.removesuffix(".weight"))
                if key in out:
                    raise ExportError(f"layer {layer_str}: duplicate format for {proj}")
                out[key] = fmt
            if len({layer for layer, _ in out}) != layers:
                raise ExportError(
                    f"{self.root}: expected {layers} layers in tensix_pack.json, "
                    f"found {len({layer for layer, _ in out})}"
                )
        else:
            if not isinstance(layers, dict):
                raise ExportError(f"{self.root}: expected layers in quant4.json to be an object")
            for layer, projs in layers.items():
                if not layer.isdecimal() or not isinstance(projs, dict):
                    raise ExportError(f"{self.root}: invalid manifest layer {layer!r}")
                i = int(layer)
                if nemotron:
                    if i in seen_layers:
                        raise ExportError(f"invalid or duplicate manifest layer {layer!r}")
                    seen_layers.add(i)
                for proj, info in projs.items():
                    if not nemotron and proj == "mlp.experts.routed_tokens":
                        continue  # calibration counts, not a matrix
                    info = info if isinstance(info, dict) else {"format": info}
                    fmt = info.get("format")
                    allowed = (*FORMATS, TERNARY_FORMAT) if self.is_ternary else FORMATS
                    if fmt not in allowed:
                        raise ExportError(
                            f"layer {layer} {proj}: format {fmt!r} is not one of {allowed}"
                        )
                    if info.get("online") and self.speech:
                        raise NotImplementedError(f"layer {layer} {proj}: online weight rotation")
                    if info.get("online"):
                        if self.model_type == "glm4_moe_lite":
                            raise NotImplementedError(f"layer {layer} {proj}: online rotation")
                        raise ExportError(
                            f"layer {layer} {proj}: an online rotation, "
                            "which this runner does not apply"
                        )
                    if self.speech:
                        if (i, proj) in out:
                            raise ExportError(f"duplicate speech projection {layer}/{proj}")
                        out[(i, proj)] = fmt
                    else:
                        key = (i, proj.removesuffix(".weight"))
                        if key in out:
                            raise ExportError(f"layer {layer}: duplicate format for {proj}")
                        out[key] = fmt
                        if glm4v:
                            self.glm4v_projections[key] = info
        if not out:
            raise ExportError(f"{self.root}: quant4.json lists no layers")
        if self.model_type in ("flint", "bailing_hybrid", "qwen3_omni_moe_text"):
            from .models.flint import expert_formats

            # one declaration for every expert's gate and up, one for every down
            out = expert_formats(out, self.text_config)
        if FAMILIES.get(self.model_type) == "raon1":
            from .models.raon1 import complete_formats

            out = complete_formats(out, self.text_config)
        if FAMILIES.get(self.model_type) == "kolibri":
            from .models.kolibri import complete_formats as kolibri_complete_formats

            out = kolibri_complete_formats(out, self.text_config)
        if self.is_qwen35_moe or self.is_qwen4_moe:
            for field in ("online_signs", "online_block"):
                if self.manifest.get(field):
                    raise ExportError(f"{field}: this runner does not apply online rotations")
            for setting in self.manifest.get("variant", "").replace(",", " ").split():
                if setting.startswith("router=") and setting != "router=bf16":
                    raise NotImplementedError(f"mlp.gate requires router=bf16, got {setting}")
            for layer in {layer for layer, _ in out}:
                out.setdefault((layer, "mlp.gate"), "bf16")
                if (layer, "linear_attn.in_proj_qkv") in out:
                    out.setdefault((layer, "linear_attn.in_proj_a"), "bf16")
                    out.setdefault((layer, "linear_attn.in_proj_b"), "bf16")
                if self.is_qwen4_moe:
                    out.setdefault((layer, "mlp.shared_expert_gate"), "bf16")
                    for site in ("attn_hyper_connection", "mlp_hyper_connection"):
                        for name in (
                            "input_mix_weight_down",
                            "input_mix_weight_up",
                            "block_inject_weight",
                        ):
                            out.setdefault((layer, f"{site}.{name}"), "bf16")
                    ple_ids = self.text_config.get("ple_layer_ids") or []
                    if (layer + 1) in ple_ids:
                        out.setdefault((layer, "ple.key_proj"), "bf16")
                        out.setdefault((layer, "ple.value_proj"), "bf16")
        return out

    def _check_raon_packed_formats(self):
        """Check the declared format of each packed Raon-1 matrix before decoding its tiles."""

        def check(name, fmt):
            rec = self.records.get(name)
            if rec is not None and rec["format"] != fmt:
                raise ExportError(
                    f"{name}: quant4.json ({fmt}) disagrees with tensix_pack.json ({rec['format']})"
                )

        for (layer, proj), fmt in self.formats.items():
            check(self.name(layer, proj), fmt)
        for field in ("formats", "extra"):
            for name, spec in (self.manifest.get(field) or {}).items():
                if name in self.records:
                    check(name, spec.get("format") if isinstance(spec, dict) else spec)
        try:
            head = self.head_name
        except ExportError:
            return  # a layer-only export can omit its head
        if head in self.records:
            check(head, self.head_format)

    def _listed_layers(self):
        """The `layers` table of a quant4.json that lists every matrix by tensor name under `formats`: the entries of
        the text decoder, which is the one with a token embedding (vision and MTP layers have none)."""
        listed = self.manifest["formats"]
        if not isinstance(listed, dict):
            raise ExportError(f"{self.root}: expected formats in quant4.json to be an object")
        embedding = "tok_embeddings" if self.model_type == "mobilellm_r2" else "embed_tokens"
        out = {}
        for name, fmt in listed.items():
            match = re.fullmatch(r"(.*)layers\.(\d+)\.(.+)\.weight", name)
            if (
                match
                and "mtp." not in match[1]
                and self._has_tensor(f"{match[1]}{embedding}.weight")
            ):
                out.setdefault(match[2], {})[match[3]] = fmt
        count = self.text_config.get("num_hidden_layers")
        if out and type(count) is int:
            for layer in range(count):
                if str(layer) not in out:
                    raise ExportError(f"{self.root}: quant4.json lists no format for layer {layer}")
        return out

    @property
    def is_ternary(self):
        return isinstance(self.manifest, dict) and self.manifest.get("format") == "ternary"

    @property
    def ternary_config(self):
        cfg = self.manifest.get("ternary") if isinstance(self.manifest, dict) else None
        return cfg if isinstance(cfg, dict) else {}

    def _has_tensor(self, name):
        return (
            name in self.weight_map
            or (f"{name}.int8" in self.weight_map and f"{name}.scale" in self.weight_map)
            or (f"{name}.trits" in self.weight_map and f"{name}.scale" in self.weight_map)
        )

    @property
    def head_format(self):
        """The LM head's format ("bf16" unless quant4.json or family defaults say otherwise)."""
        if FAMILIES.get(self.model_type) == "pebble":
            return "fp32"
        if self.z_image is not None:
            raise NotImplementedError("Z-Image-Turbo uses a caption encoder")
        if self.ming_image is not None:
            raise NotImplementedError("Ming-Image conditions a DiT and has no LM head")
        if self.model_type == "chronos3":
            raise NotImplementedError("Chronos-3 has a forecast head")
        if self.model_type in ("minimax_h3_image_pruned_dit", "minimax_h3_image"):
            raise NotImplementedError("MiniMax-H3-Image is a diffusion model and has no LM head")
        if self.model_type == "ben3":
            raise NotImplementedError("BEN3 segments pictures and has no LM head")
        if self.inkling is not None:
            return self.inkling.precision_of("unembed.weight")
        if self.model_type == "granite_speech" and "lm_head" not in self.manifest:
            from .models.granite_speech import matrix_format

            return matrix_format(self, self.head_name)
        default = getattr(self, "_default_head_format", "bf16")
        if "lm_head" in self.manifest:
            fmt = self.manifest["lm_head"]
        elif self.manifest.get("format") == "tensix-packed":
            raw_head = self.manifest.get("lm_head_format")
            fmt = _SUMMARY_FORMATS.get(raw_head, raw_head) if raw_head is not None else None
            if self.records is not None and self.head_name in self.records:
                packed_fmt = self.records[self.head_name]["format"]
                if fmt is not None and fmt != packed_fmt:
                    raise ExportError(
                        f"{self.head_name}: quant4.json ({fmt}) disagrees with "
                        f"tensix_pack.json ({packed_fmt})"
                    )
                fmt = packed_fmt
            if fmt is None:
                fmt = default
        else:
            fmt = self._listed_head_format()
            fmt = default if fmt is None else fmt
        if fmt not in FORMATS:
            raise ExportError(f"lm_head: format {fmt!r} is not one of {FORMATS}")
        return fmt

    def _listed_head_format(self):
        """The head's format where quant4.json lists it by tensor name, under `formats` or `extra`."""
        try:
            name = self.head_name
        except ExportError:  # a layer-only export can omit its head
            return None
        for field in ("formats", "extra"):
            listed = self.manifest.get(field)
            if isinstance(listed, dict) and name in listed:
                spec = listed[name]
                fmt = spec.get("format") if isinstance(spec, dict) else spec
                if not isinstance(fmt, str):
                    raise ExportError(f"{name}: format {fmt!r} in quant4.json is not a format name")
                if isinstance(spec, dict) and spec.get("online"):
                    raise ExportError(
                        f"{name}: an online rotation, which this runner does not apply"
                    )
                return _SUMMARY_FORMATS.get(fmt, fmt)
        return None

    def _prefix(self):
        """The text model's tensor prefix: "model." (Qwen3) or "model.language_model." (the
        multimodal checkpoints of Qwen3.5, Qwen4 and Gemma 4)."""
        if self.model_type == "maxwell_moe":
            return "model."
        if self.model_type == "qwen3_omni_moe_text":
            for candidate in ("thinker.model.", "model."):
                if self._has_tensor(f"{candidate}embed_tokens.weight"):
                    return candidate
        if self.speech:
            prefix = self.manifest.get("layer_prefix")
            if not isinstance(prefix, str) or not prefix.endswith("layers."):
                raise ExportError(f"{self.root}: missing layer_prefix")
            return prefix.removesuffix("layers.")
        layer, proj = min(self.formats)
        qwen_moe = self.is_qwen35_moe or self.is_qwen4_moe
        if (
            proj in (EXPERT_GU, EXPERT_DOWN)
            and not qwen_moe
            and FAMILIES.get(self.model_type) != "gemma4"
        ):
            proj = "self_attn.q_proj"
        tails = self._tails(layer, proj)
        hits = list(
            dict.fromkeys(
                key[: -len(tail)]
                for key in self.weight_map
                if "mtp." not in key and not (qwen_moe and "visual." in key)
                for tail in tails
                if key == tail or key.endswith("." + tail)
            )
        )
        if len(hits) > 1 and FAMILIES.get(self.model_type) == "kanana2_o":
            declared = self.manifest.get("layer_prefix")
            if isinstance(declared, str) and declared.endswith("layers."):
                prefix = declared.removesuffix("layers.")
                if prefix in hits:
                    return prefix
            text = [p for p in hits if self._has_tensor(f"{p}embed_tokens.weight")]
            if len(text) == 1:
                return text[0]
        if len(hits) != 1:
            raise ExportError(f"{self.root}: {len(hits)} tensors end in {tails[0]}")
        return hits[0]

    def _tails(self, layer, proj):
        proj = proj.removesuffix(".weight")
        if FAMILIES.get(self.model_type) == "pebble":
            return (f"blocks.{layer}.{proj}.weight",)
        tail = f"layers.{layer}.{proj}"
        if FAMILIES.get(self.model_type) == "gemma4":
            return tail, tail + ".weight"
        if self.model_type == "raon1_nano" and proj.startswith("per_layer_input_gate."):
            return (tail,)
        if self.is_ternary and self.formats.get((layer, proj)) == TERNARY_FORMAT:
            return (tail + ".weight.trits", tail + ".weight")
        return (tail if proj in (EXPERT_GU, EXPERT_DOWN) else tail + ".weight",)

    def _find_projections(self):
        """Find two-dimensional weights inside the text decoder layers."""
        by_prefix = {}
        svg = self.model_type == "unlimited_svg"
        for name in self.weight_map:
            if svg and not name.startswith("model.layers."):
                continue
            match = re.fullmatch(r"(.*)layers\.(\d+)\.(.+)\.weight(?:\.trits)?", name)
            if match is None:
                continue
            prefix, layer, proj = match.groups()
            if "mtp." not in prefix and len(self.part(name).get_shape()) == 2:
                by_prefix.setdefault(prefix, {})[(int(layer), proj)] = name
        text = [p for p in by_prefix if self._has_tensor(f"{p}embed_tokens.weight")]
        prefixes = text or list(by_prefix)
        if len(prefixes) != 1:
            raise ExportError(f"{self.root}: expected one text decoder with projection weights")
        prefix = prefixes[0]
        return prefix, by_prefix[prefix]

    def _shard_signature(self):
        """Identify local shard contents even when different variants publish the same index."""
        files = []
        for name in self._shards:
            try:
                stat = (self.root / name).stat()
            except OSError as e:
                raise ExportError(f"{self.root}: missing weight shard {name}") from e
            files.append(
                (name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            )
        return hashlib.sha256(json.dumps(files).encode()).hexdigest()

    @cached_property
    def formats(self):
        """Derive and cache formats for an export without a published declaration."""
        import torch

        from .bfp import on_grid

        signature = self._signature
        if self._shard_signature() != signature:
            raise ExportError(f"{self.root}: weight shards changed since the export opened")
        cache = os.environ.get("TENSIX_RUNNER_CACHE_DIR")
        if cache is None:
            cache = (
                Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "tensix-runner"
            )
        path = Path(cache) / "formats" / f"{self.sha1}-{signature}.json" if cache else None
        if path is not None:
            try:
                saved = json.loads(path.read_text())
            except (OSError, ValueError):
                saved = None
            if (
                isinstance(saved, dict)
                and saved.keys() == set(self._projections.values())
                and all(fmt in FORMATS for fmt in saved.values())
            ):
                return {key: saved[name] for key, name in self._projections.items()}

        def grid(name):
            if (
                self.records is not None
                and not self.unpacks_records
                and name in self.records
                and self.records[name].get("orientation") == "transposed"
            ):
                return self.records[name]["format"]
            w = self.get(name)
            if w.dtype != torch.bfloat16 and not on_grid(w, "bf16"):
                raise ExportError(f"{self.root}: {name} has values outside the BF16 grid")
            if w.shape[0] % 16:
                return "bf16"  # the grid check takes whole output blocks
            # Slice only the input axis: each strip keeps whole BFP blocks on the output axis.
            for fmt in ("bfp4", "bfp8"):
                if all(on_grid(part, fmt) for part in w.split(256, dim=1)):
                    return fmt
            return "bf16"

        saved = {name: grid(name) for name in self._projections.values()}
        if self._shard_signature() != signature:
            raise ExportError(f"{self.root}: weight shards changed while deriving formats")
        if path is not None:
            _save_formats(path, saved)
        return {key: saved[name] for key, name in self._projections.items()}

    def name(self, layer, proj):
        """The tensor name of a projection, resolving Gemma 4's literal and module names."""
        if self.model_type == "chronos3":
            from .models.chronos3_export import projection_name

            return projection_name(layer, proj)
        tails = self._tails(layer, proj)
        if len(tails) == 1:
            return self.prefix + tails[0]
        base = self.prefix + tails[0]
        hits = [key for key in (base, self.prefix + tails[1]) if key in self.weight_map]
        if len(hits) != 1:
            raise ExportError(f"{self.root}: expected one tensor for {base}, found {hits}")
        return hits[0]

    @property
    def embed_name(self):
        if self.model_type == "chronos3":
            raise NotImplementedError("Chronos-3 takes series values")
        if self.model_type in ("minimax_h3_image_pruned_dit", "minimax_h3_image"):
            raise NotImplementedError("MiniMax-H3-Image takes text embeddings")
        if self.model_type in NEMOTRON_H:
            return f"{self.prefix}embeddings.weight"
        if FAMILIES.get(self.model_type) == "pebble":
            return "wte.weight"
        if self.model_type == "spark2_5":
            return f"{self.prefix}embedding.weight"
        if self.model_type == "bailing_hybrid":
            return f"{self.prefix}word_embeddings.weight"
        if self.model_type == "mobilellm_r2":
            return f"{self.prefix}tok_embeddings.weight"
        if self.model_type == "flung":
            return "embed_table.weight"
        if self.inkling is not None:
            return "embed.weight"
        return f"{self.prefix}embed_tokens.weight"

    @property
    def tied(self):
        """tie_word_embeddings from config.json's top level, else from its text_config; false
        where neither sets it, unless the family defaults to tying."""
        if FAMILIES.get(self.model_type) == "pebble":
            return self.pebble.tied
        value = self.config.get("tie_word_embeddings")
        if value is None:
            nested = (
                self.text_config
                if self.config.get("model_type") in ("qwen3_omni_moe", "nemotron_h_omni")
                else self.config.get("text_config")
            )
            value = nested.get("tie_word_embeddings") if isinstance(nested, dict) else None
        return value is True

    @property
    def head_name(self):
        """The LM head's tensor name: quant4.json's `lm_head_tensor` where the checkpoint holds it,
        else `lm_head.weight`, else the embedding where `tie_word_embeddings` is true."""
        if FAMILIES.get(self.model_type) == "pebble":
            return self.embed_name if self.tied else "lm_head.weight"
        if self.z_image is not None:
            raise NotImplementedError("Z-Image-Turbo uses a caption encoder")
        if self.ming_image is not None:
            raise NotImplementedError("Ming-Image conditions a DiT and has no LM head")
        if self.model_type == "chronos3":
            raise NotImplementedError("Chronos-3 has a forecast head")
        if self.model_type in ("minimax_h3_image_pruned_dit", "minimax_h3_image"):
            raise NotImplementedError("MiniMax-H3-Image is a diffusion model and has no LM head")
        if self.model_type == "ben3":
            raise NotImplementedError("BEN3 segments pictures and has no LM head")
        if self.model_type == "flung":
            if "output_head.proj.weight" not in self.weight_map:
                raise ExportError(f"{self.root}: missing output_head.proj.weight")
            return "output_head.proj.weight"
        if self.inkling is not None:
            if "unembed.weight" not in self.weight_map:
                raise ExportError(f"{self.root}: missing unembed.weight")
            return "unembed.weight"
        declared = self.manifest.get("lm_head_tensor")
        if declared is not None and not isinstance(declared, str):  # null counts as absent
            raise ExportError(f"{self.root}: lm_head_tensor {declared!r} is not a tensor name")
        if declared in self.weight_map:
            return declared
        if self.model_type == "granite_speech":
            from .models.granite_speech import tensor_names

            return tensor_names(self.weight_map)[2]
        if declared is not None and declared.split(".")[-2:] == ["lm_head", "weight"]:
            raise ExportError(
                f"{self.root}: quant4.json's lm_head_tensor names {declared}, which the "
                "checkpoint does not hold"
            )
        if self._has_tensor("lm_head.weight"):
            return "lm_head.weight"
        if self.model_type == "kormo" and self._has_tensor("language_model.lm_head.weight"):
            # LLaVA-OneVision's older layout keeps the text model's head under language_model
            return "language_model.lm_head.weight"
        if self.model_type == "qwen3_omni_moe_text" and self._has_tensor("thinker.lm_head.weight"):
            return "thinker.lm_head.weight"
        if self.tied:
            if self.embed_name not in self.weight_map:
                raise ExportError(f"{self.root}: no tied embedding tensor {self.embed_name}")
            return self.embed_name
        raise ExportError(
            f"{self.root}: no LM head tensor (lm_head.weight is missing) and tie_word_embeddings "
            "is not true; set lm_head_tensor in quant4.json to the head's tensor name"
        )

    def matrices(self, layers=None):
        """(layer, projection, format, tensor name) in order, including Qwen3.5 MoE's BF16 router."""
        if self.model_type == "glm4_moe_lite":
            ids = range(self.glm47.cfg.layers) if layers is None else sorted(layers)
            for layer in ids:
                for key, spec in self.glm47.layer(layer).items():
                    if spec.fmt == "bfp4":
                        yield layer, key.removesuffix(".weight"), spec.fmt, spec.name
            return
        if self.model_type == "whisper":
            for name, fmt in self.speech_formats.items():
                _, stack, _, index, suffix = name.split(".", 4)
                if layers is None or int(index) in layers:
                    yield int(index), f"{stack}.{suffix.removesuffix('.weight')}", fmt, name
            return
        if self.inkling is not None:
            from .models.inkling2_loop import check_inkling_matrices

            for _label, fmt, key in check_inkling_matrices(self.inkling, layers):
                if key == "unembed.weight":
                    continue  # checked as the head matrix
                if key.startswith("layers."):
                    _, layer_str, proj = key.split(".", 2)
                    yield int(layer_str), proj, fmt, key
                else:
                    yield 0, key, fmt, key
            return
        if self.model_type == "flung":
            for name, fmt in sorted(self.flung_formats.items()):
                if name.startswith("blocks.") and name.endswith(".weight"):
                    rest = name.removeprefix("blocks.").removesuffix(".weight")
                    layer_str, proj = rest.split(".", 1)
                    layer = int(layer_str)
                    if layers is None or layer in layers:
                        yield layer, proj, fmt, name
                elif layers is None:
                    yield 0, name.removesuffix(".weight"), fmt, name
            return
        if self.model_type == "ben3":
            for name, fmt in self.ben3_formats.items():
                layer, _, proj = name.removeprefix("encoder.layer.").partition(".")
                if not layer.isdigit():
                    layer, proj = 0, name
                    if layers is not None:
                        continue
                if layers is None or int(layer) in layers:
                    yield int(layer), proj.removesuffix(".weight"), fmt, name
            return
        if self.model_type in ("minimax_h3_image_pruned_dit", "minimax_h3_image"):
            from .models.minimax_h3_image import tensor_name_for

            for (kind, idx, proj), fmt in sorted(self.minimax_formats.items()):
                if kind == "token_refiner.blocks":
                    if layers is None:
                        yield idx, f"token_refiner.{proj}", fmt, tensor_name_for(kind, idx, proj)
                elif layers is None or idx in layers:
                    yield idx, proj, fmt, tensor_name_for(kind, idx, proj)
            return
        nemotron = self.model_type in NEMOTRON_H
        maxwell = self.model_type == "maxwell_moe"
        for (layer, proj), fmt in sorted(self.formats.items()):
            if proj in ROUTER_VECTORS or (layers is not None and layer not in layers):
                continue
            if maxwell and proj.startswith("block_sparse_moe.experts."):
                from .models.maxwell_moe import expert_name

                for e in range(self.text_config["num_experts"]):
                    name = expert_name(self.prefix, layer, proj, e)
                    yield layer, f"{proj} expert {e}", fmt, name
                continue
            if nemotron and proj.startswith("mixer.experts."):
                from .models.nemotron_h_export import expert_proj

                for e in range(self.layout.cfg.layer_experts(layer)):
                    expanded = expert_proj(proj, e)
                    yield layer, expanded, fmt, self.name(layer, expanded)
            else:
                yield layer, proj, fmt, self.name(layer, proj)

    def projection_parts(self, layer, proj, name):
        """Labeled [out, in] matrices for a check, reading one expert at a time."""
        label = f"layer {layer}"
        if self.model_type == "spark2_5" and proj == "self_attn.q_k_v_proj":
            from .models.spark2_5 import qkv_weight

            yield f"{label} {proj}", qkv_weight(self, layer)
            return
        if self.model_type == "bailing_hybrid":
            from .models.ling3 import Config, device_rows

            yield f"{label} {proj}", device_rows(Config(self.text_config), proj, self.get(name))
            return
        if self.model_type in ("glm4v", "glm4v_text"):
            from .models.glm4v_text import Glm4vConfig, legacy_qk, legacy_qk_order, permute_heads

            if legacy_qk(self, layer, proj):
                c = Glm4vConfig(self.text_config)
                yield (
                    f"{label} {proj}",
                    permute_heads(self.get(name), c.head_dim, legacy_qk_order(c)),
                )
                return
        if self.inkling is not None:
            if proj in ("mlp.experts.gate_up", "mlp.experts.down"):
                # These banks already store [expert, input, output] in upload order.
                part = self.part(name)
                for expert in range(part.get_shape()[0]):
                    yield f"{label} expert {expert} {proj}", part[expert].mT
            else:
                yield f"{label} {proj}", self.get(name)
            return
        if (self.is_qwen35_moe or self.is_qwen4_moe) and proj in (EXPERT_GATE_UP, EXPERT_DOWN):
            part = self.part(name)
            for expert in range(part.get_shape()[0]):
                if proj == EXPERT_GATE_UP:
                    gate, up = part[expert].chunk(2)
                    yield f"{label} expert {expert} mlp.experts.gate_proj", gate
                    yield f"{label} expert {expert} mlp.experts.up_proj", up
                else:
                    yield f"{label} expert {expert} {proj}", part[expert]
        else:
            w = self.get(name)
            if (
                self.model_type == "raon1_mini"
                and w.shape[0] % 16
                and self.formats[layer, proj] != "bf16"
            ):
                from .models.raon1 import RDA_GATES, pad_gate

                if proj in RDA_GATES:
                    w = pad_gate(w)
            yield f"{label} {proj}", w

    @cached_property
    def expert_cache_identity(self):
        return _expert_cache_identity(self)

    def _open_shard(self, shard):
        from safetensors import SafetensorError

        from .host_memory import safe_open

        try:
            return safe_open(self.root / shard, "pt")
        except (OSError, SafetensorError) as e:
            raise ExportError(f"{self.root}: cannot read weight shard {shard}: {e}") from e

    def open_weight_shards(self):
        """Map every indexed shard while the export is being loaded."""
        for shard in dict.fromkeys(self.weight_map.values()):
            if shard not in self._handles:
                self._handles[shard] = self._open_shard(shard)

    def _handle(self, name):
        shard = self.weight_map.get(name)
        if shard is None:
            raise ExportError(f"{self.root}: no tensor {name}")
        if shard not in self._handles:
            self._handles[shard] = self._open_shard(shard)
        handle = self._handles[shard]
        if name not in handle:
            raise ExportError(f"{self.root}: no tensor {name} in {shard}")
        return handle

    def get(self, name):
        """One logical tensor, decoding tile records where present."""
        if self.inkling is not None:
            return self.inkling.get(name)
        from safetensors import SafetensorError

        if self.records is not None and name in self.records and not self.unpacks_records:
            import torch

            from .packed_export import decode

            # Decoded band by band from the shard; the hash is checked until it has passed once.
            src, rec, check = (
                self.packed_source(name),
                self.records[name],
                name not in self._verified,
            )
            keep = (
                check
                and len(rec["stored_shape"]) == 2
                and rec["orientation"] == "transposed"
                and not torch.is_inference_mode_enabled()  # its tensors have no version
            )
            if keep:
                src = src[:]  # one read: the bytes kept below are the ones whose values are checked
            tensor = decode(name, src, rec, check=check)
            self._verified.add(name)
            if keep:
                # For kernels.Weight, which then need not pack the values again. Every torch op that
                # makes a new tensor drops the attribute; an edit in place changes the version, except
                # through .data or NumPy: do not do that.
                tiles = src.reshape(*rec["tiles"], -1)
                tensor.packed_tiles = (rec["format"], tiles, tensor._version)
            return tensor
        if name not in self.weight_map:
            if f"{name}.int8" in self.weight_map and f"{name}.scale" in self.weight_map:
                return self._decode_int8_grouped(name)
            if f"{name}.trits" in self.weight_map and f"{name}.scale" in self.weight_map:
                import torch

                trits, scales = self.get_ternary(name)
                g = trits.shape[1] // scales.shape[1]
                return (trits.float() * scales.float().repeat_interleave(g, dim=1)).to(
                    torch.bfloat16
                )
        try:
            tensor = self._handle(name).get_tensor(name)
        except SafetensorError as e:
            raise ExportError(f"{self.root}: cannot read indexed tensor {name}: {e}") from e
        if (
            str(tensor.dtype) == "torch.float8_e4m3fn"
            and self.model_type == "raon1_mini"
            and f"{name}_scale_inv" in self.weight_map
        ):
            return self._decode_mxfp8(tensor, self._handle(f"{name}_scale_inv"), name)
        if self.records is not None and name in self.records:
            from .speech_export import unpack

            return unpack(name, tensor, self.records[name])
        return tensor

    @staticmethod
    def _decode_mxfp8(tensor, handle, name):
        """An MXFP8 matrix as bf16: E4M3 values times 2^(e - 127), one exponent byte e per 32
        inputs. Both factors are exact in bf16, and so is the product."""
        import torch

        # stored as uint8 or as float8_e8m0fnu: the byte is the exponent either way
        power = handle.get_tensor(f"{name}_scale_inv").view(torch.uint8).int() - 127
        if power.shape != (tensor.shape[0], tensor.shape[1] // 32) or tensor.shape[1] % 32:
            raise ExportError(f"{name}: expected one scale per 32 inputs")
        scale = torch.ldexp(torch.ones(power.shape), power).repeat_interleave(32, 1)
        return (tensor.float() * scale).to(torch.bfloat16)

    def _decode_int8_grouped(self, name):
        import torch

        q = self._handle(f"{name}.int8").get_tensor(f"{name}.int8")
        sc = self._handle(f"{name}.scale").get_tensor(f"{name}.scale")
        n, k = q.shape
        ng = sc.shape[1]
        g = k // ng
        out = torch.empty((n, k), dtype=torch.bfloat16)
        chunk = 8192
        for r0 in range(0, n, chunk):
            r1 = min(n, r0 + chunk)
            qc = q[r0:r1].reshape(r1 - r0, ng, g).float()
            out[r0:r1] = (
                (qc * sc[r0:r1].float().unsqueeze(-1)).reshape(r1 - r0, k).to(torch.bfloat16)
            )
        return out

    def get_ternary(self, name):
        """Return (trits int8 [-1,0,+1] [N, K], scales float16 [N, K//G]) for a tq2 weight."""
        import torch

        u8 = self._handle(f"{name}.trits").get_tensor(f"{name}.trits")
        sc = self._handle(f"{name}.scale").get_tensor(f"{name}.scale")
        lut = torch.tensor([0, 1, 0, -1], dtype=torch.int8)
        codes = torch.stack((u8 & 3, (u8 >> 2) & 3, (u8 >> 4) & 3, (u8 >> 6) & 3), dim=-1)
        trits = lut[codes.long()].reshape(u8.shape[0], u8.shape[1] * 4).contiguous()
        return trits, sc

    def packed_source(self, name):
        """The stored U8 tiles of a packed tensor as a safetensors slice: indexing it reads only
        those bytes."""
        from safetensors import SafetensorError

        try:
            return self._handle(name).get_slice(name)
        except SafetensorError as e:
            raise ExportError(f"{self.root}: cannot read indexed tensor {name}: {e}") from e

    def verified(self, name):
        """Check a packed tensor against its bf16_sha256 once, one matrix at a time."""
        if name not in self._verified:
            from .packed_export import verify

            verify(name, self.packed_source(name), self.records[name])
            self._verified.add(name)

    def dtype(self, name):
        """The stored dtype as safetensors names it; a packed tensor reports its decoded BF16."""
        if self.records is not None and name in self.records:
            return "BF16"
        return self.part(name).get_dtype()

    def shape(self, name):
        """The logical stored shape without materializing a bf16 or packed tensor."""
        if self.records is not None and name in self.records:
            return list(self.records[name]["stored_shape"])
        return self.part(name).get_shape()

    def part(self, name):
        """A tensor to read in parts: indexing it (part(name)[:, a:b]) reads only those values."""
        if self.inkling is not None:
            return self.inkling.part(name)
        if self.records is not None and name in self.records:
            if self.unpacks_records:
                return self.get(name)
            from .packed_export import PackedPart

            return PackedPart(self, name)
        return self._stored_part(name)

    def _stored_part(self, name):
        from safetensors import SafetensorError

        try:
            return self._handle(name).get_slice(name)
        except SafetensorError as e:
            raise ExportError(f"{self.root}: cannot read indexed tensor {name}: {e}") from e

    def close(self):
        self._handles.clear()
        if self.z_image is not None:
            self.z_image.close()
        if self.ming_image is not None:
            self.ming_image.close()
        if self.codec is not None:
            self.codec.close()
        if self.inkling is not None:
            self.inkling.close()


def _save_formats(path, formats):
    """Publish a complete format table atomically when a writable cache is available."""
    pending = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            pending = Path(f.name)
            json.dump(formats, f, sort_keys=True)
        pending.replace(path)
    except OSError:
        pass  # a read-only cache still permits running with the inferred formats
    finally:
        if pending is not None:
            with suppress(OSError):
                pending.unlink(missing_ok=True)
