# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Prompts, stop tokens and the generation loop.

The chat template is the checkpoint's own (chat_template.jinja, or tokenizer_config.json's
chat_template), rendered with Jinja2 as transformers renders it. Token selection runs on the
device and only the chosen token id comes back."""

import base64
import datetime
import json
import math
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from jinja2 import nodes
from jinja2.ext import Extension

from . import tp4_dense
from .kernels import HEAD_ROWS
from .models import FAMILIES

MAX_TOP_K = 64
MAX_SEED = 2**32 - 1


class _GenerationBlock(Extension):
    """Render a template's assistant-generation block as ordinary text."""

    tags: ClassVar[set[str]] = {"generation"}

    def parse(self, parser):
        tag = next(parser.stream)
        content = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(content).set_lineno(tag.lineno)


_DEFAULT_TIKTOKEN_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs), strict=True))


def _tiktoken_tokenizer(root: Path):
    """Build a ByteLevel BPE `tokenizers.Tokenizer` from a tiktoken.model checkpoint."""
    from tokenizers import (
        AddedToken,
        Regex,
        Tokenizer,
        decoders,
        models,
        pre_tokenizers,
        processors,
    )

    b2u = _bytes_to_unicode()
    ranks = {}
    for line in (root / "tiktoken.model").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        b64, rank = line.split()
        ranks[base64.b64decode(b64)] = int(rank)

    vocab = {}
    merges = []
    for token_bytes, rank in sorted(ranks.items(), key=lambda kv: kv[1]):
        vocab["".join(b2u[b] for b in token_bytes)] = rank
        if len(token_bytes) == 1:
            continue
        parts = [token_bytes[i : i + 1] for i in range(len(token_bytes))]
        while len(parts) > 2:
            best_i = -1
            best_r = 1 << 60
            for i in range(len(parts) - 1):
                r = ranks.get(parts[i] + parts[i + 1])
                if r is not None and r < best_r:
                    best_r = r
                    best_i = i
            if best_i < 0:
                break
            parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        if len(parts) == 2 and parts[0] in ranks and parts[1] in ranks:
            merges.append(("".join(b2u[b] for b in parts[0]), "".join(b2u[b] for b in parts[1])))

    cfg_path = root / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    pat = cfg.get("pretokenize_regex") or _DEFAULT_TIKTOKEN_REGEX

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_fallback=False, ignore_merges=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pat), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    tok.post_processor = processors.ByteLevel(
        add_prefix_space=False, trim_offsets=False, use_regex=False
    )

    added_dec = cfg.get("added_tokens_decoder") or {}
    if added_dec:
        items = sorted(((int(i), v) for i, v in added_dec.items()), key=lambda kv: kv[0])
        added = []
        for _, info in items:
            if isinstance(info, dict):
                added.append(
                    AddedToken(
                        info["content"],
                        single_word=bool(info.get("single_word", False)),
                        lstrip=bool(info.get("lstrip", False)),
                        rstrip=bool(info.get("rstrip", False)),
                        normalized=bool(info.get("normalized", False)),
                        special=bool(info.get("special", False)),
                    )
                )
        tok.add_tokens(added)
        for idx, info in items:
            if isinstance(info, dict) and tok.token_to_id(info["content"]) != idx:
                raise ValueError(
                    f"{root}: added token {info['content']!r} expected id {idx}, "
                    f"got {tok.token_to_id(info['content'])}"
                )
    return tok


def tokenizer(export):
    from tokenizers import AddedToken, Tokenizer

    root = Path(export.root)
    tok_json = root / "tokenizer.json"
    if tok_json.is_file():
        tok = Tokenizer.from_file(str(tok_json))
        # A saved file can carry the limits of the last encode; Phi-4-mini-reasoning's cuts at 1,024 tokens.
        tok.no_truncation()
        tok.no_padding()
        config = root / "tokenizer_config.json"
        if getattr(export, "model_type", None) == "flung" and config.is_file():
            # The text export's four chat markers live in tokenizer_config.json.
            # Other text-only exports may intentionally omit audio token definitions.
            added = json.loads(config.read_text()).get("added_tokens_decoder", {})
            for index in sorted(added, key=int):
                info = added[index]
                text = info["content"]
                if tok.token_to_id(text) is None:
                    tok.add_tokens(
                        [
                            AddedToken(
                                text,
                                special=bool(info.get("special")),
                                normalized=bool(info.get("normalized")),
                                single_word=bool(info.get("single_word")),
                                lstrip=bool(info.get("lstrip")),
                                rstrip=bool(info.get("rstrip")),
                            )
                        ]
                    )
                if tok.token_to_id(text) != int(index):
                    raise ValueError(f"{root}: {text!r} must have tokenizer ID {index}")
        return tok
    if (root / "tiktoken.model").is_file():
        return _tiktoken_tokenizer(root)
    return Tokenizer.from_file(str(tok_json))


def pebble_chat_template(export):
    """The one-turn examples in the two Chat model cards."""
    if FAMILIES.get(getattr(export, "model_type", None)) != "pebble":
        return None
    model = export.manifest.get("model", "")
    if model not in ("basically-ai/Pebble-10M-Chat", "basically-ai/Pebble-25M-Chat"):
        return None
    only_user = (
        "{% if messages|length != 1 or messages[0].role != 'user' %}"
        "{{ raise_exception('Pebble chat expects one user message') }}{% endif %}"
    )
    if model == "basically-ai/Pebble-10M-Chat":
        return only_user + "{{ messages[0].content }}"
    return only_user + "User: {{ messages[0].content }}\nAssistant: "


def chat_template(export):
    root = Path(export.root)
    if getattr(export, "model_type", None) in ("qwen3_vl", "qwen3_vl_text"):
        return json.loads((root / "chat_template.json").read_text())["chat_template"]
    f = root / "chat_template.jinja"
    if f.exists():
        return f.read_text()
    jf = root / "chat_template.json"
    if jf.exists():
        return json.loads(jf.read_text())["chat_template"]
    cfg = json.loads((root / "tokenizer_config.json").read_text())
    t = cfg.get("chat_template") or pebble_chat_template(export)
    if not t and getattr(export, "model_type", None) == "unlimited_svg":
        # Upstream infer uses conversation.py's plain template and prepends BOS.
        return "{{ bos_token }}{% for m in messages %}{{ m.content | trim }}{% endfor %}"
    if not t:
        raise ValueError(f"{root}: no chat template (a base model takes run --raw)")
    return t


def special_token_text(token):
    """Read either representation of a special token in tokenizer metadata."""
    if isinstance(token, dict):
        token = token.get("content")
    return token if isinstance(token, str) else ""


def chat_prompt(export, messages, thinking=False):
    """The text the chat template makes of messages, ending with the assistant's turn."""
    model_type = getattr(export, "model_type", None)
    if thinking and FAMILIES.get(model_type) == "pebble":
        raise NotImplementedError("Pebble --think")
    if model_type == "paddleocr_vl":  # its template walks a list of parts
        messages = [
            {**m, "content": [{"type": "text", "text": m["content"]}]}
            if isinstance(m.get("content"), str)
            else m
            for m in messages
        ]
    cfg = json.loads((Path(export.root) / "tokenizer_config.json").read_text())
    thinking_key = (
        "reasoning"
        if model_type == "gigachat4"
        else ("thinking_mode" if model_type in ("kanana2_o", "kanana2_o_text") else None)
    )
    return render_chat_template(
        chat_template(export),
        messages,
        thinking=thinking,
        bos_token=special_token_text(cfg.get("bos_token")),
        eos_token=special_token_text(cfg.get("eos_token")),
        thinking_key=thinking_key,
    )


def qwen4_encoder(tok):
    """Keep template delimiters and literal message text separate while encoding."""
    from tokenizers import Tokenizer

    from ._qwen4_encoding import Qwen4ChatEncoder

    class Segments:
        def __init__(self):
            self.literal = Tokenizer.from_str(tok.to_str())
            self.literal.encode_special_tokens = True

        def tokenize_segment(self, text, *, allow_special=False):
            tokenizer = tok if allow_special else self.literal
            return tokenizer.encode(text, add_special_tokens=False).ids

        def decode(self, ids, **kwargs):
            return tok.decode(ids, skip_special_tokens=False)

    return Qwen4ChatEncoder(Segments())


def encode_chat_prompt(export, tok, messages, thinking=False):
    if getattr(export, "model_type", None) == "qwen4_moe_text":
        return qwen4_encoder(tok).render_tokens(
            messages, add_generation_prompt=True, enable_thinking=thinking
        )
    return tok.encode(
        chat_prompt(export, messages, thinking=thinking), add_special_tokens=False
    ).ids


def render_chat_template(
    template, messages, *, thinking=False, bos_token="", eos_token="", thinking_key=None
):
    """Render a selected template with the same options as transformers."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise ValueError(msg)

    def strftime_now(fmt):
        """Format the current local time for the chat template."""
        return datetime.datetime.now().strftime(fmt)

    # transformers renders chat templates with loop controls ({% break %}, {% continue %}) enabled
    extensions = [_GenerationBlock, "jinja2.ext.loopcontrols"]
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=extensions)
    env.filters["tojson"] = lambda x, indent=None, **kw: json.dumps(
        x, ensure_ascii=False, indent=indent
    )
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    return env.from_string(template).render(
        messages=messages,
        add_generation_prompt=True,
        bos_token=bos_token,
        eos_token=eos_token,
        **{thinking_key or "enable_thinking": thinking},
    )


def gigachat4_reply(tok, ids, stop, thinking):
    """Build ChatML history from the new IDs, including a reasoning block opened by the prompt."""
    ids = [i for i in ids if i not in stop]
    start, end = tok.token_to_id("<think>"), tok.token_to_id("</think>")
    if ids and ids[0] == start:
        thinking, ids = True, ids[1:]
    reply = {"role": "assistant"}
    if thinking:
        split = ids.index(end) if end in ids else len(ids)
        reply["reasoning_content"] = tok.decode(ids[:split])
        reply["content"] = tok.decode(ids[split + 1 :]).removeprefix("\n\n")
    else:
        reply["content"] = tok.decode(ids)
    return reply


def template_bos(export, tok):
    """[the BOS token's id] if the chat template starts its text with the BOS token, else []: a
    prompt given without the template starts the same way. An export without a chat template (a
    base model) gets BOS when its tokenizer's post-processor adds it, as transformers' encode does."""
    if getattr(export, "model_type", None) == "glm4_moe_lite":
        return [tok.token_to_id(token) for token in ("[gMASK]", "<sop>")]
    config = json.loads((Path(export.root) / "tokenizer_config.json").read_text())
    bos = special_token_text(config.get("bos_token"))
    if not bos or tok.token_to_id(bos) is None:
        return []
    bos_id = tok.token_to_id(bos)
    try:
        chat_template(export)
    except ValueError:  # no chat template: the tokenizer's post-processor decides
        added = tok.encode("x", add_special_tokens=True).ids
        plain = tok.encode("x", add_special_tokens=False).ids
        return [bos_id] if added[:1] == [bos_id] and plain[:1] != [bos_id] else []
    try:
        text = chat_prompt(export, [{"role": "user", "content": "x"}])
    except ValueError:
        return []
    return [bos_id] if text.startswith(bos) else []


def stop_ids(export, tok=None):
    """EOS ids from generation config, then the model config (one id or a list). With tok, also the
    tokenizer's eos_token: Qwen3.5 exports have no generation config, and their model config names
    <|endoftext|> while a chat turn ends with the tokenizer's <|im_end|>."""
    f = Path(export.root) / "generation_config.json"
    ids = json.loads(f.read_text()).get("eos_token_id") if f.exists() else None
    if ids is None:
        ids = export.text_config.get("eos_token_id")
    if ids is None:
        ids = export.config.get("eos_token_id")
    if ids is None and export.config.get("model_type") == "qwen3_omni_moe":
        ids = export.config.get("im_end_token_id")
    f = Path(export.root) / "tokenizer_config.json"
    if ids is None and FAMILIES.get(getattr(export, "model_type", None)) == "pebble":
        ids = json.loads(f.read_text()).get("eos_token_id") if f.exists() else None
    stop = set() if ids is None else set(ids) if isinstance(ids, list) else {ids}
    if tok is not None:
        eos = special_token_text(json.loads(f.read_text()).get("eos_token")) if f.exists() else ""
        eos = tok.token_to_id(eos) if eos else None
        if eos is not None:
            stop.add(eos)
    return stop


def check_count(max_new):
    """max_new, a count of new tokens: an integer, not negative (ValueError)."""
    if isinstance(max_new, bool) or not isinstance(max_new, int) or max_new < 0:
        raise ValueError(
            f"max_new is {max_new!r}: the number of new tokens must be a non-negative integer"
        )


def check_k(k, kernels_head=False):
    """k, the drafts a round: an integer of at least 1 (ValueError); with the kernels' head, at
    most HEAD_ROWS - 1, as a round sends k + 1 rows to it."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k is {k!r}: the drafts a round must be an integer of at least 1")
    if kernels_head and k + 1 > HEAD_ROWS:
        raise ValueError(
            f"k is {k}: a round sends {k + 1} rows, and the kernels head takes at most "
            f"{HEAD_ROWS} rows a call, so the largest k is {HEAD_ROWS - 1}"
        )


@dataclass(frozen=True)
class Sampling:
    """A request's device sampling settings: logits / temperature, then the top_k largest (0: the
    whole vocabulary), then the smallest set of those holding top_p of the probability, and a draw
    seeded from seed (1 through MAX_SEED). LFM2 and LFM3 also apply the export's repetition
    penalty."""

    temperature: float
    top_k: int
    seed: int
    repetition_penalty: float = 1.0
    top_p: float = 1.0

    def seed_at(self, step):
        """The seed for the step-th draw of a request (None: the device's own random state)."""
        return None if self.seed is None else (self.seed + step) % MAX_SEED + 1


# Families with device sampling: model type -> (smallest and largest top_k, top_k default, top_p).
# top_k 0 keeps the whole vocabulary; None as the largest means the vocabulary size.
SAMPLING_FAMILIES = {
    "lfm3": (0, MAX_TOP_K, 0, False),
    "lfm2": (0, MAX_TOP_K, 0, False),
    "granite_speech": (0, MAX_TOP_K, 0, False),
    "minicpm5_moe": (0, None, 50, True),
    "bailing_hybrid": (0, None, 50, True),
    "mobilellm_r2": (0, None, 50, True),
    "raon1_nano": (0, None, 50, True),
    "gigachat4": (0, None, 50, True),
    "glm4v": (1, 32, 2, True),
    "glm4v_text": (1, 32, 2, True),
}


def _generation_config(export):
    path = Path(export.root) / "generation_config.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def sampling_options(export, temperature=None, top_k=None, seed=None, top_p=None, do_sample=False):
    """Validate an optional sampling request before generation; None means greedy decoding.

    A positive temperature samples; 0 is greedy. do_sample samples with the export's
    generation_config.json values (transformers' defaults where it has none) for every field the
    request leaves out. top_p applies to the families that support it."""
    if not do_sample and temperature is None and top_k is None and seed is None and top_p is None:
        return None
    family = getattr(export, "model_type", None)
    if family not in SAMPLING_FAMILIES:
        names = ", ".join(sorted(SAMPLING_FAMILIES))
        raise NotImplementedError(f"text sampling requires one of {names}")
    low, high, default_k, has_top_p = SAMPLING_FAMILIES[family]
    config = _generation_config(export) if do_sample or has_top_p else {}
    if top_p is not None and not has_top_p:
        raise ValueError(f"{family} sampling does not take top_p")
    if do_sample and temperature is None:
        temperature = config.get("temperature", 1.0)
    elif temperature is None and has_top_p and (top_k, seed, top_p) != (None, None, None):
        raise ValueError("top_k, top_p and seed require a positive temperature or do_sample")
    if type(temperature) not in (int, float) or not 0 <= temperature <= 3.4e38:
        raise ValueError("temperature must be a finite nonnegative number")
    if temperature == 0 and (top_k is not None or seed is not None or top_p is not None):
        raise ValueError("top_k, top_p and seed require a positive temperature")
    if top_k is None and has_top_p:
        top_k = config.get("top_k", default_k)
    if top_k is not None:
        limit = export.text_config["vocab_size"] if high is None else high
        limit = min(limit, export.text_config["vocab_size"])
        if type(top_k) is not int or not low <= top_k <= limit:
            raise ValueError(f"top_k must be between {low} and {limit}")
    if top_p is None and has_top_p:
        top_p = config.get("top_p", 1.0)
    if top_p is not None and (type(top_p) not in (int, float) or not 0 < top_p <= 1):
        raise ValueError("top_p must be greater than 0 and at most 1")
    if seed is not None and (type(seed) is not int or not 1 <= seed <= MAX_SEED):
        raise ValueError(f"seed must be an integer from 1 to {MAX_SEED}")
    if temperature == 0:
        return None
    penalty = 1.0
    if not has_top_p:
        config = config or _generation_config(export)
        penalty = config.get("repetition_penalty", 1.0)
        if type(penalty) not in (int, float) or not 0 < penalty <= 3.4e38:
            raise ValueError("repetition_penalty must be positive and finite")
    seed = secrets.randbelow(MAX_SEED) + 1 if seed is None else seed
    return Sampling(float(temperature), top_k or 0, seed, float(penalty), float(top_p or 1.0))


def mark_seen(mask, tokens):
    """Scatter prompt and continuation IDs into the device's vocabulary mask."""
    import torch
    import ttnn

    # Bound the row-major index stick even for very long prompts.
    for start in range(0, len(tokens), 4096):
        ids = tokens[start : start + 4096]
        index = ttnn.from_torch(
            torch.tensor(ids, dtype=torch.int32).reshape(1, 1, 1, -1),
            device=mask.device(),
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        ones = ttnn.ones_like(index, dtype=ttnn.bfloat16)
        mask = ttnn.scatter(mask, -1, index, ones)
    return mask


def sample_logits(logits, sampling, position, *, seen=None):
    """Gumbel-max scores for a categorical draw, with optional top-k filtering."""
    import ttnn

    if seen is not None:
        seen = ttnn.to_layout(seen, ttnn.TILE_LAYOUT)
        penalty = sampling.repetition_penalty
        scores = ttnn.typecast(logits, ttnn.float32)
        adjusted = ttnn.where(ttnn.lt(scores, 0.0), scores * penalty, scores * (1.0 / penalty))
        logits = ttnn.where(seen, ttnn.typecast(adjusted, logits.dtype), logits)
    if sampling.top_k == 1:
        return logits
    vocab = logits.shape[-1]
    if 0 < sampling.top_k < vocab:
        k = sampling.top_k
        candidates = logits
        width = 32768
        if vocab > width:
            # Rank within 16-bit index ranges, then rank the union on the device. Keep a
            # whole number of output tiles from each range for the concatenation.
            keep = -(-k // 32) * 32
            top_parts = []
            for start in range(0, vocab, width):
                part = logits[..., start : min(start + width, vocab)]
                top, _ = ttnn.topk(part, k=min(keep, part.shape[-1]), sorted=True, stable=True)
                top_parts.append(top)
            candidates = ttnn.concat(top_parts, dim=-1)
        top, _ = ttnn.topk(candidates, k=k, sorted=True, stable=True)
        logits = ttnn.where(ttnn.ge(logits, top[..., k - 1 : k]), logits, -math.inf)
    scores = ttnn.typecast(logits, ttnn.float32)
    seed = (sampling.seed - 1 + position) % MAX_SEED + 1
    uniform = ttnn.rand(
        list(logits.shape), logits.device(), dtype=ttnn.float32, low=2**-24, high=1.0, seed=seed
    )
    noise = ttnn.neg(ttnn.log(ttnn.neg(ttnn.log(uniform))))
    scale = max(1.0, sampling.temperature)
    return scores / scale + (sampling.temperature / scale) * noise


def decode_fixed(model, token, pos, count):
    """Greedy continuation with a known length. Only a sequential ring trace
    can enqueue several steps before the caller needs the next ID.
    """
    if tp4_dense.admitted(model):
        check_count(count)
        if type(pos) is not int:
            raise ValueError("decode position must be an integer")
    if count < 0 or pos < 0 or pos + count > model.max_seq:
        raise ValueError("decode interval outside the allocated context")
    with tp4_dense.request(model, "fixed decode"):
        out = []
        while len(out) < count:
            mode = getattr(model, "_trace_aa", None)
            rows = getattr(type(model), "_trace_history_rows", 1)
            if (
                rows <= 1
                or mode not in ("single", "mesh")
                or not model.trace
                or model._trace is None
                or model._trace_next != (token, pos)
            ):
                # Includes first capture, teacher-forced input and ordinary eager models.
                token = model.decode(token, pos)
                out.append(token)
                pos += 1
                continue

            import ttnn

            hist = model._trace_hist
            rows = int(hist.shape[-2])
            n = min(rows, count - len(out))
            model._trace_next = None
            for _ in range(n):
                ttnn.execute_trace(model.device, model._trace, cq_id=0, blocking=False)
            if mode == "mesh":
                hist = ttnn.get_device_tensors(hist)[0]
            ids = ttnn.to_torch(hist).reshape(rows, 8)[:, 0].tolist()
            # advance writes the token for input p at (p + 1) % rows.
            out.extend(int(ids[(pos + j + 1) % rows]) & 0xFFFFFFFF for j in range(n))
            token, pos = out[-1], pos + n
            model._trace_next = (token, pos)
        return out


def generate(
    model, tokens, max_new, stop=(), on_token=None, *, image=None, audio=None, sampling=None
):
    """Choose tokens after the prompt tokens, until a stop token or max_new. max_new 0 returns no
    tokens and runs nothing. Returns (tokens, prefill seconds, decode seconds)."""
    check_count(max_new)
    if image is not None and not hasattr(model, "image_inputs"):
        raise NotImplementedError("this model does not support image input")
    if audio is not None and not hasattr(model, "multimodal_inputs"):
        raise NotImplementedError("this model does not support audio input")
    if max_new == 0 and (not tp4_dense.admitted(model) or tokens):
        return [], 0.0, 0.0
    if not tokens:
        raise ValueError("the prompt must contain at least one token")
    needed = len(tokens) + max_new - 1
    if needed > model.max_seq:
        check_context = getattr(model, "check_context", None)
        if check_context is not None:
            check_context(needed)
        raise ValueError(
            f"{len(tokens)} prompt + {max_new} new tokens exceed max_seq {model.max_seq}"
        )
    stepwise = sampling is not None and hasattr(model, "prefill_sampled")
    if stepwise and (image is not None or audio is not None):
        raise NotImplementedError("this model samples text prompts only")
    t0 = time.perf_counter()
    if sampling is None:
        options = {}
    elif hasattr(model, "sampler"):  # a request-local device selector
        options = {"sample": model.sampler(sampling)}
    else:
        options = {"sampling": sampling}
    prefill_options = dict(options)
    if image is not None:
        prefill_options["image"] = image
    if audio is not None:
        prefill_options["audio"] = audio
    if stepwise:
        out = [model.prefill_sampled(tokens, sampling)]
    else:
        out = [model.prefill(tokens, **prefill_options)]
    t1 = time.perf_counter()
    if on_token:
        on_token(out[-1])
    pos = len(tokens)
    if (
        not stop
        and on_token is None
        and sampling is None
        and image is None
        and audio is None
        and getattr(type(model), "_trace_history_rows", 1) > 1
        and model.trace
    ):
        out.extend(decode_fixed(model, out[0], pos, max_new - 1))
        return out, t1 - t0, time.perf_counter() - t1
    while len(out) < max_new and out[-1] not in stop:
        if stepwise:
            out.append(model.decode_sampled(out[-1], pos, sampling, len(out)))
        else:
            out.append(model.decode(out[-1], pos, **options))
        pos += 1
        if on_token:
            on_token(out[-1])
    return out, t1 - t0, time.perf_counter() - t1


def speculate(model, mtp, tokens, max_new, k=2, stop=(), on_token=None):
    """Greedy tokens with k drafts a round from the model's MTP module (mtp.draft), each round
    verified as one decode step of k + 1 rows (model.verify) and the kept rows committed: the
    output equals generate()'s up to ties within bf16 rounding. Returns (tokens, prefill seconds,
    decode seconds, the number of draft rows each round kept). k must be an integer of at least 1,
    and at most 7 where the model has the kernels' head (k + 1 rows a call, 8 at most); max_new 0
    returns no tokens and runs nothing."""
    check_k(k, getattr(model, "khead", None) is not None)
    check_count(max_new)
    if max_new == 0 and (not tp4_dense.admitted(model) or tokens):
        return [], 0.0, 0.0, []
    if not tokens:
        raise ValueError("the prompt must contain at least one token")
    import ttnn

    # one new token returns after the prefill: no draft rows are written
    if len(tokens) + (0 if max_new == 1 else max_new + k - 1) > model.max_seq:
        raise ValueError(
            f"{len(tokens)} prompt + {max_new} new tokens exceed max_seq {model.max_seq}"
        )
    t0 = time.perf_counter()
    dense = tp4_dense.admitted(model)
    with tp4_dense.request(model, "speculative prefill"):
        tp4_dense.stock_request(model)
        first, x = model.prefill_hidden(tokens)
        done = max_new == 1 or first in stop
        if not done:
            drafts = mtp.draft(x, list(tokens[1:]) + [first], 0, k)
        ttnn.deallocate(x)
    t1 = time.perf_counter()
    if on_token:
        on_token(first)
    if done:
        return [first], t1 - t0, 0.0, []
    out, kept, p = [first], [], len(tokens)
    while len(out) < max_new and out[-1] not in stop:
        with tp4_dense.request(model, "speculative decode"):
            ver, xv = model.verify([out[-1], *drafts], p)
            m = 0
            while m < k and drafts[m] == ver[m]:
                m += 1
            a = 0  # The emitted rows, up to max_new or a stop.
            for t in ver[: m + 1]:
                if len(out) >= max_new or out[-1] in stop:
                    break
                out.append(t)
                a += 1
                if not dense and on_token:
                    on_token(t)
            new = out[len(out) - a :]
            model.commit(a)  # Keep only the rows returned to the caller.
            kept.append(a - 1)
            done = len(out) >= max_new or out[-1] in stop
            if not done:
                rows = ttnn.slice(xv, [0, 0, 0, 0], [1, 1, a, xv.shape[-1]])
                drafts = mtp.draft(rows, new, p, k)
            ttnn.deallocate(xv)
        if dense and on_token:
            for t in new:
                on_token(t)
        if done:
            break
        p += a
    return out, t1 - t0, time.perf_counter() - t1, kept
