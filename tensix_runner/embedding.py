# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Prepare text batches and read device embeddings for the CLI and worker."""

import base64
import json
import math
import os
import struct
import sys

MAX_INPUTS = 64
MAX_INPUT_BYTES = 2**20
MAX_BATCH_TOKENS = 300_000


class EmbeddingError(ValueError):
    def __init__(self, param, message):
        super().__init__(message)
        self.param = param


def dimensions_for(metadata, dimensions):
    if dimensions is None:
        return metadata["dimensions"]
    if not metadata["min_dimensions"] <= dimensions <= metadata["dimensions"]:
        raise EmbeddingError("dimensions", "invalid dimensions")
    return dimensions


def tokenizer(export):
    from .generate import tokenizer as load_tokenizer

    tok = load_tokenizer(export)
    tok.no_padding()
    tok.no_truncation()
    return tok


def _fit_post_processed(tok, encoding, max_tokens, content_limit, check_cancel):
    from tokenizers import Encoding

    state = None

    def post_process(length):
        nonlocal state
        if check_cancel is not None:
            check_cancel()
        if length == len(encoding):
            return tok.post_process(encoding)
        if state is None:
            state = json.loads(encoding.__getstate__())
        # Slice the token-aligned fields of the Encoding pickle state into a single window.
        fields = {
            key: value[:length] if isinstance(value, list) else value
            for key, value in state.items()
        }
        prefix = Encoding()
        prefix.__setstate__(json.dumps(fields).encode())
        return tok.post_process(prefix)

    budget = min(len(encoding), content_limit)
    candidate = post_process(budget)
    if len(candidate) <= max_tokens:
        return candidate.ids

    # A template can insert the content more than once. Find the longest prefix that fits.
    best = tok.post_process(Encoding())
    low, high = 1, budget - 1
    while low <= high:
        budget = (low + high) // 2
        candidate = post_process(budget)
        if len(candidate) <= max_tokens:
            best = candidate
            low = budget + 1
        else:
            high = budget - 1
    return best.ids


def prepare(tok, inputs, max_tokens, truncate, *, check_cancel=None):
    """Tokenize single texts in order, reserving their post-processor's special tokens."""
    if not 1 <= len(inputs) <= MAX_INPUTS or not all(inputs):
        raise EmbeddingError("inputs", f"expected 1 to {MAX_INPUTS} nonempty texts")
    try:
        size = sum(len(text.encode("utf-8")) for text in inputs)
    except UnicodeEncodeError as exc:
        raise EmbeddingError("inputs", "expected valid UTF-8 texts") from exc
    if size > MAX_INPUT_BYTES:
        raise EmbeddingError("inputs", "texts exceed 1 MiB of UTF-8")

    prompts, prompt_tokens = [], 0
    if truncate:
        special_tokens = tok.num_special_tokens_to_add(False)
        if special_tokens > max_tokens:
            raise EmbeddingError("inputs", f"input 0 exceeds max_tokens {max_tokens}")
        content_limit = max_tokens - special_tokens
        processor = tok.post_processor
        tok.no_truncation()
    for index, text in enumerate(inputs):
        if check_cancel is not None:
            check_cancel()
        if truncate:
            tok.post_processor = None
            try:
                encoding = tok.encode(text, add_special_tokens=False)
            finally:
                tok.post_processor = processor
            ids = _fit_post_processed(tok, encoding, max_tokens, content_limit, check_cancel)
        else:
            ids = tok.encode(text, add_special_tokens=True).ids
        if len(ids) > max_tokens:
            raise EmbeddingError("inputs", f"input {index} exceeds max_tokens {max_tokens}")
        if not ids:
            raise EmbeddingError("inputs", f"input {index} tokenizes to no tokens")
        prompts.append(ids)
        prompt_tokens += len(ids)
        if prompt_tokens > MAX_BATCH_TOKENS:
            raise EmbeddingError("inputs", f"batch exceeds {MAX_BATCH_TOKENS} input tokens")
    return prompts, prompt_tokens


def run(model, prompts, dimensions, *, check_cancel=None):
    vectors = []
    for tokens in prompts:
        if check_cancel is not None:
            check_cancel()
        vector = model.text_embedding(tokens, dimensions)
        if (
            len(vector) != dimensions
            or not all(math.isfinite(value) for value in vector)
            or abs(math.hypot(*vector) - 1.0) > 0.001
        ):
            raise ValueError("model returned an invalid embedding vector")
        vectors.append(vector)
    return vectors


def pack(vector):
    """Encode a vector as canonical base64 of contiguous little-endian FP32 values."""
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")


def _unit(vector):
    return all(math.isfinite(value) for value in vector) and abs(math.hypot(*vector) - 1.0) <= 0.001


def _granite_inputs(ex, tok, args, max_tokens):
    """Token prompts and optional (patches, grid) images for a granite_vision export."""
    from PIL import Image

    from .granite_vision_input import image_patches, image_prompt, query_text
    from .models.granite_vision import Config

    images = list(getattr(args, "image", None) or [])
    texts = [query_text(t) if args.query else t for t in args.text]
    if not 1 <= len(texts) + len(images) <= MAX_INPUTS:
        raise EmbeddingError("inputs", f"expected 1 to {MAX_INPUTS} inputs")
    inputs = [
        (ids, None) for ids in (prepare(tok, texts, max_tokens, args.truncate)[0] if texts else [])
    ]
    cfg = Config.read(ex.config)
    for path in images:
        with Image.open(path) as img:
            patches, grid = image_patches(img, cfg)
        ids = image_prompt(tok, cfg, grid)
        if len(ids) > max_tokens:
            raise EmbeddingError("inputs", f"image {path} needs {len(ids)} tokens")
        inputs.append((ids, (patches, grid)))
    return inputs


def _command_vectors(args):
    from . import models
    from .device import open_device
    from .export import GRANITE_VISION, Export
    from .models.qwen3 import TILE

    if args.max_seq <= 0:
        raise ValueError("--max-seq must be positive")
    if args.device_id < 0:
        raise ValueError("--device-id must be nonnegative")
    ex = Export(args.export)
    try:
        if ex.embedding is None:
            raise EmbeddingError("model", "this export does not support embed")
        granite = ex.model_type == GRANITE_VISION
        multi = getattr(args, "multi_vector", False)
        if not granite and (getattr(args, "image", None) or multi or getattr(args, "query", False)):
            raise EmbeddingError("model", "--image, --query and --multi-vector need granite_vision")
        if multi and args.dimensions is not None:
            raise EmbeddingError("dimensions", "--dimensions applies to single vectors")
        dimensions = dimensions_for(ex.embedding, args.dimensions)
        max_tokens = min(args.max_seq, ex.text_config["max_position_embeddings"])
        allocation = -(-max_tokens // TILE) * TILE
        tok = tokenizer(ex)
        if granite:
            inputs = _granite_inputs(ex, tok, args, max_tokens)
        else:
            inputs = [(ids, None) for ids in prepare(tok, args.text, max_tokens, args.truncate)[0]]

        import ttnn

        dev = open_device(args.device_id)
        try:
            model = models.load(ex, dev, max_seq=allocation, embedding_only=True)
            if not granite:
                return run(model, [ids for ids, _ in inputs], dimensions)
            out = []
            for ids, image in inputs:
                got = model.embed(ids, dimensions, image, multi_vector=multi)
                rows = got.tolist() if multi else [got]
                if not all(len(r) == (len(r) if multi else dimensions) and _unit(r) for r in rows):
                    raise ValueError("model returned an invalid embedding vector")
                out.append(rows if multi else got)
            return out
        finally:
            model = None
            ttnn.close_device(dev)
    finally:
        ex.close()


def command(args):
    sys.stdout.flush()
    # Native libraries can write to stdout even during interpreter shutdown.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as out:
        os.dup2(2, 1)
        try:
            vectors = _command_vectors(args)
        except KeyboardInterrupt:
            print("embedding canceled", file=sys.stderr)
            return 130
        except Exception as exc:  # noqa: BLE001 - Report model and device failures on stderr.
            print(f"embed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(vectors, allow_nan=False, separators=(",", ":")), file=out)
    return 0
