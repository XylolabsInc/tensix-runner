# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Whisper's checkpoint contract, two layer namespaces, and multilingual greedy prompt."""

import json
from dataclasses import dataclass

from safetensors import SafetensorError

from ..export import ExportError

TOKEN_TABLE = "model.decoder.embed_tokens.weight"
ATTENTION = ("q_proj", "k_proj", "v_proj", "out_proj")
FRONTEND = {
    "sampling_rate": 16000,
    "n_fft": 400,
    "hop_length": 160,
    "chunk_length": 30,
    "feature_size": 128,
    "n_samples": 480000,
    "nb_max_frames": 3000,
    "padding_value": 0.0,
    "padding_side": "right",
}


def _require(fields, expected):
    for name, value in expected.items():
        if fields.get(name) != value:
            raise NotImplementedError(
                f"Whisper requires {name}={value!r}, got {fields.get(name)!r}"
            )


@dataclass(frozen=True)
class Config:
    """Supported Whisper checkpoints: tiny, base, small, medium, large-v3-turbo and large-v3."""

    decoder_layers: int
    heads: int = 20
    head_dim: int = 64
    dim: int = 1280
    encoder_layers: int = 32
    source: int = 1500
    target: int = 448
    vocab: int = 51866
    mel_bins: int = 128

    @classmethod
    def read(cls, fields):
        normalized = {
            "tie_word_embeddings": True,
            "apply_spec_augment": False,
            **{k: v for k, v in fields.items() if v is not None},
        }
        _require(
            normalized,
            {
                "architectures": ["WhisperForConditionalGeneration"],
                "is_encoder_decoder": True,
                "max_source_positions": 1500,
                "max_target_positions": 448,
                "activation_function": "gelu",
                "tie_word_embeddings": True,
                "scale_embedding": False,
                "use_cache": True,
                "apply_spec_augment": False,
            },
        )
        dim = normalized.get("d_model")
        if dim not in (384, 512, 768, 1024, 1280):
            raise NotImplementedError(f"Whisper requires d_model in (384..1280), got {dim!r}")
        heads = dim // 64
        _require(
            normalized,
            {
                "encoder_attention_heads": heads,
                "decoder_attention_heads": heads,
                "encoder_ffn_dim": 4 * dim,
                "decoder_ffn_dim": 4 * dim,
            },
        )
        mel_bins = normalized.get("num_mel_bins")
        if mel_bins not in (80, 128):
            raise NotImplementedError(
                f"Whisper requires num_mel_bins in (80, 128), got {mel_bins!r}"
            )
        vocab = normalized.get("vocab_size")
        if vocab not in (51865, 51866):
            raise NotImplementedError(
                f"Whisper requires vocab_size in (51865, 51866), got {vocab!r}"
            )
        enc_layers = normalized.get("encoder_layers")
        dec_layers = normalized.get("decoder_layers")
        if not isinstance(enc_layers, int) or enc_layers <= 0:
            raise NotImplementedError(f"Whisper encoder_layers={enc_layers!r}")
        if not isinstance(dec_layers, int) or dec_layers <= 0:
            raise NotImplementedError(f"Whisper decoder_layers={dec_layers!r}")
        return cls(
            decoder_layers=dec_layers,
            heads=heads,
            head_dim=64,
            dim=dim,
            encoder_layers=enc_layers,
            vocab=vocab,
            mel_bins=mel_bins,
        )

    def layers(self, stack):
        return self.encoder_layers if stack == "encoder" else self.decoder_layers

    def select(self, stack, layers):
        if stack not in ("encoder", "decoder"):
            raise ValueError(f"unknown Whisper stack {stack!r}")
        ids = tuple(range(self.layers(stack)) if layers is None else sorted(set(layers)))
        for i in ids:
            if not 0 <= i < self.layers(stack):
                raise ValueError(
                    f"Whisper {stack} layer {i} is outside 0..{self.layers(stack) - 1}"
                )
        return ids


def settings(root, filename):
    path = root / filename
    if not path.is_file():
        raise ExportError(f"Whisper export lacks {filename}")
    return json.loads(path.read_text())


def frontend(root, mel_bins=128):
    fields = settings(root, "preprocessor_config.json")
    _require(fields, {**FRONTEND, "feature_size": mel_bins})
    _require(
        {"dither": 0.0, "do_normalize": False, **fields}, {"dither": 0.0, "do_normalize": False}
    )


def parameters(config):
    """Yield (full tensor name, stored shape, projection suffix or None) in both HF towers."""
    d = config.dim
    for stack in ("encoder", "decoder"):
        prefix = f"model.{stack}."
        length = config.source if stack == "encoder" else config.target
        yield prefix + "embed_positions.weight", (length, d), None
        yield prefix + "layer_norm.weight", (d,), None
        yield prefix + "layer_norm.bias", (d,), None
        for i in range(config.layers(stack)):
            block = f"{prefix}layers.{i}."
            sites = ("self_attn", "encoder_attn") if stack == "decoder" else ("self_attn",)
            for site in sites:
                for proj in ATTENTION:
                    sub = f"{site}.{proj}"
                    yield block + sub + ".weight", (d, d), sub
                    if proj != "k_proj":
                        yield block + sub + ".bias", (d,), None
            for norm in ("final_layer_norm", *(site + "_layer_norm" for site in sites)):
                for field in ("weight", "bias"):
                    yield block + norm + "." + field, (d,), None
            for fc, shape in (("fc1", (4 * d, d)), ("fc2", (d, 4 * d))):
                yield block + fc + ".weight", shape, fc
                yield block + fc + ".bias", (shape[0],), None
    yield TOKEN_TABLE, (config.vocab, d), None
    for conv, channels in (("conv1", config.mel_bins), ("conv2", d)):
        yield f"model.encoder.{conv}.weight", (d, channels, 3), None
        yield f"model.encoder.{conv}.bias", (d,), None


def declarations(ex, config):
    """Resolve both manifest sections once, checking names, grid choices and BF16 shard headers."""
    man = ex.manifest
    for field, required in (
        ("online_block", 0),
        ("online_signs", None),
        ("lm_head", "bf16"),
        ("lm_head_tensor", TOKEN_TABLE),
    ):
        if field not in man or man[field] != required:
            raise ExportError(f"Whisper {field} must be {required!r}")
    if man.get("global_linears") or man.get("qkv_row_order"):
        raise ExportError("Whisper does not declare global_linears or qkv_row_order")
    expected = {name: (shape, proj) for name, shape, proj in parameters(config)}
    different = expected.keys() ^ ex.weight_map.keys()
    if different:
        raise ExportError(f"Whisper missing or unexpected tensor {min(different)}")
    all_formats = {}
    for section in ("layers", "extra"):
        if not isinstance(man.get(section), dict):
            raise ExportError(f"Whisper {section} must be an object")
    for i, records in man["layers"].items():
        if not isinstance(records, dict):
            raise ExportError(f"Whisper layers.{i} must be an object")
        for sub, record in records.items():
            name = f"model.decoder.layers.{i}.{sub}.weight"
            if name not in expected or not sub.startswith("encoder_attn."):
                raise ExportError(f"unexpected Whisper layers declaration {name}")
            all_formats[name] = record
    for name, record in man["extra"].items():
        if name in all_formats or ".encoder_attn." in name or name not in expected:
            raise ExportError(f"ambiguous or unexpected Whisper extra declaration {name}")
        all_formats[name] = record
    formats = {}
    encoder_mlp = None
    for name, (shape, proj) in expected.items():
        if proj is not None:
            record = all_formats.get(name)
            if not isinstance(record, dict) or record.get("online") is not False:
                raise ExportError(f"{name}: expected a projection record with online=false")
            fmt = record.get("format")
            if name.startswith("model.encoder.") and proj in ("fc1", "fc2"):
                encoder_mlp = encoder_mlp or fmt
                valid = fmt in ("bfp4", "bfp8") and fmt == encoder_mlp
            else:
                valid = fmt == "bfp8"
            if not valid:
                raise ExportError(f"{name}: inconsistent Whisper format {fmt!r}")
            formats[name] = fmt
        elif name in all_formats:
            raise ExportError(f"unexpected Whisper format declaration for {name}")
        try:
            part = ex.part(name)
            if tuple(part.get_shape()) != shape or part.get_dtype() != "BF16":
                raise ExportError(f"{name}: expected BF16 {shape}")
        except (KeyError, OSError, SafetensorError) as exc:
            raise ExportError(f"{name}: {exc}") from exc
    return formats


class Generation:
    """Resolve prompt ids and eligible vocabulary rows from generation_config.json."""

    def __init__(self, fields, vocab=51866):
        supported = {
            "do_sample": False,
            "num_beams": 1,
            "task": "transcribe",
            "return_timestamps": False,
            "condition_on_prev_tokens": False,
            "prompt_ids": None,
        }
        _require({**supported, **fields}, supported)
        self.vocab = vocab
        self.start = fields["decoder_start_token_id"]
        self.eos = fields["eos_token_id"]
        self.languages = fields["lang_to_id"]
        self.transcribe = fields["task_to_id"]["transcribe"]
        self.no_timestamps = fields["no_timestamps_token_id"]
        self.suppress = fields["suppress_tokens"]
        self.begin = fields["begin_suppress_tokens"]
        if not self.languages:
            raise ExportError("Whisper lang_to_id is empty")
        for field, ids in (
            ("decoder_start_token_id", [self.start]),
            ("eos_token_id", [self.eos]),
            ("lang_to_id", self.languages.values()),
            ("task_to_id.transcribe", [self.transcribe]),
            ("no_timestamps_token_id", [self.no_timestamps]),
            ("suppress_tokens", self.suppress),
            ("begin_suppress_tokens", self.begin),
        ):
            for token in ids:
                if type(token) is not int or not 0 <= token < vocab:
                    raise ExportError(f"Whisper {field} contains invalid token ID {token!r}")

    def language(self, code):
        try:
            return self.languages[f"<|{code}|>"]
        except KeyError:
            raise ValueError(f"unknown Whisper language {code!r}") from None

    def prompt(self, language_id):
        return [self.start, language_id, self.transcribe, self.no_timestamps]

    def allowed(self, mode):
        """Mark the eligible vocabulary columns, including the physical tail of the last tile."""
        import torch

        mask = torch.zeros(-(-self.vocab // 32) * 32, dtype=torch.bool)
        if mode == "language":
            mask[list(self.languages.values())] = True
        else:
            mask[: self.vocab] = True
            mask[self.suppress] = False
            if mode == "begin":
                mask[self.begin] = False
        return mask
