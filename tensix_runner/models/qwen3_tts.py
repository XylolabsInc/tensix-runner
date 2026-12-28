# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3-TTS on one chip. The talker and residual predictor own independent Qwen3 layers.

Tokenization and lengths are host operations. Text and codec lookup, both generation stacks,
the 16-way frame sum and the waveform decoder keep their activations and choices on the device.
"""

import json
import math
from dataclasses import dataclass
from types import SimpleNamespace

from .. import kernels, ops
from ..kv import BLOCK
from ..rope import HfRope
from ..speech_export import DECODER, PREDICTOR, PROJECTIONS, TALKER
from .qwen3 import Config, Qwen3, Qwen3Layer

COMPONENTS = ("talker", "code-predictor", "codec-decoder")


def tile(n):
    return (n + 31) // 32 * 32


def fp32_generation(device):
    """Whether the selected matrix path supports fp32 speech activations and accumulation."""
    return not kernels.enabled() and not ops.bf16_matmul(device)


def validate_config(ex):
    """Accept only the five 12 Hz voice configurations and their supported attention layouts."""
    cfg, tc, dc = ex.config, ex.text_config, ex.codec.text_config
    pc = tc["code_predictor_config"]
    if (tc.get("model_type"), pc.get("model_type")) != (
        "qwen3_tts_talker",
        "qwen3_tts_talker_code_predictor",
    ):
        raise NotImplementedError("unknown speech generation architecture")
    if (cfg["tts_model_size"], cfg["tts_model_type"]) not in {
        ("0b6", "custom_voice"),
        ("1b7", "custom_voice"),
        ("1b7", "voice_design"),
        ("0b6", "base"),
        ("1b7", "base"),
    }:
        raise NotImplementedError("unknown Qwen3-TTS voice type or model size")
    if cfg["tokenizer_type"] != "qwen3_tts_tokenizer_12hz" or (
        tc["num_code_groups"],
        pc["num_code_groups"],
        dc["num_quantizers"],
        dc["num_semantic_quantizers"],
    ) != (16, 16, 16, 1):
        raise NotImplementedError("Qwen3-TTS requires 16 code groups and the 12 Hz tokenizer")
    rope = tc.get("rope_scaling") or {}
    if (
        (rope.get("rope_type"), rope.get("interleaved"), rope.get("mrope_section"))
        != ("default", True, [24, 20, 20])
        or pc.get("rope_scaling")
        or dc.get("rope_scaling")
    ):
        raise NotImplementedError("unsupported speech RoPE")
    for stack, heads, kv, dim, window in (
        (tc, 16, 8, 128, None),
        (pc, 16, 8, 128, None),
        (dc, 16, 16, 64, 72),
    ):
        if (
            (
                stack["num_attention_heads"],
                stack["num_key_value_heads"],
                stack["head_dim"],
                stack.get("sliding_window"),
            )
            != (heads, kv, dim, window)
            or stack.get("attention_bias")
            or (window is None and stack.get("use_sliding_window"))
            or stack.get("hidden_act") != "silu"
            or any(k != "full_attention" for k in stack.get("layer_types") or ())
        ):
            raise NotImplementedError("unsupported speech attention topology")
    if cfg["tts_model_type"] == "base":
        enc = ex.codec.config["encoder_config"]
        if (
            (
                enc["num_attention_heads"],
                enc["num_key_value_heads"],
                enc["head_dim"],
                enc["sliding_window"],
                enc["num_hidden_layers"],
            )
            != (8, 8, 64, 250, 8)
            or (enc["num_quantizers"], enc["num_semantic_quantizers"]) != (32, 1)
            or enc.get("rope_scaling")
            or enc.get("attention_bias")
            or enc["hidden_act"] != "gelu"
        ):
            raise NotImplementedError("unsupported Mimi reference encoder topology")


def stack_config(tc):
    """Layer settings of one speech component, from a configuration that `validate_config` accepted.

    The talker names a three-axis position layout. A speech token has the same position on all three
    axes, so the rotary tables are the plain ones and the layout's two keys are left out here."""
    rope = tc.get("rope_scaling")
    if rope:
        rope = {k: v for k, v in rope.items() if k not in ("interleaved", "mrope_section")}
    return Config(
        {**tc, "rope_scaling": rope, "vocab_size": tc.get("vocab_size", tc.get("codebook_size"))}
    )


@dataclass(frozen=True)
class Turns:
    header: list
    content: list
    instruction: list
    reference: list
    codec_prefix: list
    speaker: int | None
    full: bool


def turns(
    cfg,
    tokenizer,
    text,
    *,
    language="Auto",
    speaker=None,
    instruct=None,
    ref_audio=None,
    ref_text=None,
    x_vector_only=False,
    full=None,
):
    """Tokenize complete processor turns. Removed markers never enter the text-content stream."""
    kind, tc = cfg["tts_model_type"], cfg["talker_config"]
    if kind not in ("base", "voice_design", "custom_voice"):
        raise NotImplementedError(kind)
    if kind != "base" and (ref_audio is not None or ref_text is not None or x_vector_only):
        raise NotImplementedError(f"reference conditioning on {kind}")
    if kind != "custom_voice" and speaker is not None:
        raise NotImplementedError(f"named speaker on {kind}")
    if kind == "base":
        if ref_audio is None or instruct:
            raise NotImplementedError("Base requires reference audio and supports no instruction")
        if not x_vector_only and not (ref_text and ref_text.strip()):
            raise ValueError("Base in-context conditioning requires a reference transcript")
    if kind == "custom_voice" and cfg["tts_model_size"] == "0b6" and instruct:
        raise NotImplementedError("0.6B-CustomVoice does not support style instructions")
    speaker_id = None
    lang = language.lower()
    if kind == "custom_voice":
        name = ("ryan" if speaker is None else speaker).lower()
        if name not in tc["spk_id"]:
            raise ValueError(f"unknown speaker {name!r}")
        speaker_id = tc["spk_id"][name]
        if lang in ("auto", "chinese") and (dialect := tc["spk_is_dialect"].get(name)):
            lang = dialect
    if lang == "auto":
        prefix = [tc["codec_nothink_id"], tc["codec_think_bos_id"]]
    else:
        if lang not in tc["codec_language_id"]:
            raise ValueError(f"unknown language {language!r}")
        prefix = [tc["codec_think_id"], tc["codec_think_bos_id"], tc["codec_language_id"][lang]]
    prefix.append(tc["codec_think_eos_id"])

    def encode(role, content, continued=False):
        wrapped = f"<|im_start|>{role}\n{content}<|im_end|>\n"
        if continued:
            wrapped += "<|im_start|>assistant\n"
        return tokenizer.encode(wrapped, add_special_tokens=False).ids

    target = encode("assistant", text, True)
    if not target[3:-5]:
        raise ValueError("speech synthesis requires nonempty text")
    return Turns(
        target[:3],
        target[3:-5],
        encode("user", instruct) if instruct else [],
        encode("assistant", ref_text)[3:-2] if ref_text and not x_vector_only else [],
        prefix,
        speaker_id,
        kind != "base" if full is None else full,
    )


def data_tensor(device, value, *, row_major=False, dtype=None):
    """Copy a weight or an input to the layout its first device operation consumes."""
    import ttnn

    return ttnn.as_tensor(
        value,
        dtype=dtype or ttnn.bfloat16,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT if row_major else ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def split_bf16(x):
    """Represent an fp32 activation by its bf16 value and the bf16 remainder of that rounding."""
    import ttnn

    high = ttnn.typecast(x, ttnn.bfloat16)
    low = ttnn.typecast(x - ttnn.typecast(high, ttnn.float32), ttnn.bfloat16)
    return high, low


def seq_ids(device, tokens):
    import torch
    import ttnn

    return data_tensor(
        device, torch.tensor([tokens], dtype=torch.int32), row_major=True, dtype=ttnn.uint32
    )


def lookup(table, ids):
    """Gather rows on the device, retaining fp32 for normalized codec tables and audio samples."""
    import ttnn

    n, width = math.prod(ids.shape), table.shape[-1]
    indices = ids if ids.dtype == ttnn.uint32 else ttnn.typecast(ids, ttnn.uint32)
    if table.dtype == ttnn.float32:
        # The embedding primitive accepts bf16 weights. Gather can read fp32 rows exactly.
        weights = ttnn.reshape(ttnn.to_layout(table, ttnn.TILE_LAYOUT), (1, 1, -1, width))
        indices = ttnn.reshape(ttnn.to_layout(indices, ttnn.TILE_LAYOUT), (1, 1, n, 1))
        return ttnn.gather(weights, 2, ttnn.expand(indices, (1, 1, n, width)))
    indices = ttnn.reshape(ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT), (1, n))
    x = ttnn.embedding(indices, table, layout=ttnn.TILE_LAYOUT)
    return ttnn.reshape(x, (1, 1, n, width))


def rows(x, start, end):
    import ttnn

    return ttnn.slice(x, [0, 0, start, 0], [1, 1, end, x.shape[-1]])


def padded(x):
    """Pad the logical time axis for SDPA, preserving the caller's original row count."""
    import ttnn

    extra = tile(x.shape[-2]) - x.shape[-2]
    return ttnn.pad(x, [(0, 0), (0, 0), (0, extra), (0, 0)], 0.0) if extra else x


class DeviceRope(HfRope):
    """Device fp32 angle tables. Time, height and width coincide for every valid speech row.

    The interleaved height and width selections therefore gather the same position as time.
    Logical padding has position one, and can only attend to rows earlier than itself.
    """

    def __init__(self, device, head_dim, max_seq, theta, *, fp32=False):
        import ttnn

        self.device, self.head_dim, self.max_seq = device, head_dim, max_seq

        def axis(n, shape):
            values = ttnn.arange(0, n, 1, dtype=ttnn.float32, device=device)
            return ttnn.to_layout(ttnn.reshape(values, shape), ttnn.TILE_LAYOUT)

        freq = ttnn.exp(
            axis(head_dim // 2, (1, 1, 1, head_dim // 2)) * (-2 * math.log(theta) / head_dim)
        )
        angles = axis(max_seq, (1, 1, max_seq, 1)) * freq
        angles = ttnn.concat([angles, angles], dim=3)
        self.fp32 = fp32
        self.cos_tile, self.sin_tile = ttnn.cos(angles), ttnn.sin(angles)
        if fp32:
            self.cos_rows, self.sin_rows = self.cos_tile, self.sin_tile
            return
        self.cos_tile = ttnn.typecast(self.cos_tile, ttnn.bfloat16)
        self.sin_tile = ttnn.typecast(self.sin_tile, ttnn.bfloat16)

        def table(t):
            return ttnn.reshape(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT), (max_seq, head_dim))

        self.cos_rows, self.sin_rows = table(self.cos_tile), table(self.sin_tile)

    def valid(self, count):
        import ttnn

        if count == tile(count):
            return self.prefill(0, count)
        positions = ttnn.arange(0, tile(count), 1, dtype=ttnn.int32, device=self.device)
        positions = ttnn.to_layout(positions, ttnn.TILE_LAYOUT)
        positions = ttnn.typecast(ttnn.where(ttnn.lt(positions, count), positions, 1), ttnn.uint32)
        return lookup(self.cos_rows, positions), lookup(self.sin_rows, positions)

    def decode(self, pos, shard_mc):
        """Gather one rotary row per user at the precision of the generation stack."""
        import ttnn

        if not self.fp32:
            return super().decode(pos, shard_mc)
        return [
            ttnn.interleaved_to_sharded(ttnn.transpose(lookup(table, pos), 1, 2), shard_mc)
            for table in (self.cos_rows, self.sin_rows)
        ]


class PredictorProbabilities:
    """Refine the native attention on the predictor's one page of code positions.

    Attention with an identity value table returns the probabilities used by SDPA. Correct
    its high-value result by (fp32 probabilities - native probabilities) times the high
    values, then add the weighted value remainders. Both parts of Q and K contribute to
    the score before softmax, including at the padded prefill and single-row decode.
    """

    def __init__(self, device, cfg):
        import ttnn

        def axis(n):
            ids = ttnn.arange(0, n, 1, device=device, dtype=ttnn.int32)
            return ttnn.to_layout(ttnn.reshape(ids, (1, 1, 1, n)), ttnn.TILE_LAYOUT)

        self.positions = axis(BLOCK)
        rows = ttnn.transpose(self.positions, 2, 3)
        self.causal = ttnn.ge(rows, self.positions)
        basis = ttnn.typecast(ttnn.eq(rows, axis(cfg.head_dim)), ttnn.bfloat16)
        self.basis = ttnn.expand(basis, (1, cfg.kv_heads, BLOCK, cfg.head_dim))
        self.groups = cfg.heads // cfg.kv_heads
        self.scale = 1.0 / math.sqrt(cfg.head_dim)
        self.compute = ops.compute_config("hifi4", matmul=True, device=device)

    def refine(self, q, k, v, result, measured, pos=None):
        """Correct the native result using the two bf16 parts of each query, key and value."""
        import ttnn

        def by_head(value):
            return ttnn.repeat_interleave(value, self.groups, dim=1)

        def dot(a, b, transpose_b=False):
            return ttnn.matmul(
                a,
                b,
                transpose_b=transpose_b,
                dtype=ttnn.float32,
                compute_kernel_config=self.compute,
            )

        mask = self.causal
        if pos is not None:
            q = tuple(
                ttnn.transpose(ttnn.to_memory_config(part, ttnn.DRAM_MEMORY_CONFIG), 1, 2)
                for part in q
            )
            result = ttnn.transpose(result, 1, 2)
            measured = ttnn.transpose(measured, 1, 2)
            cursor = ttnn.to_layout(ttnn.reshape(pos, (1, 1, 1, 1)), ttnn.TILE_LAYOUT)
            mask = ttnn.le(self.positions, cursor)
        qh, ql = q
        kh, kl = map(by_head, k)
        scores = dot(qh, kh, True) + dot(ql, kh, True)
        scores = scores + dot(qh, kl, True) + dot(ql, kl, True)
        scores = ttnn.where(mask, scores * self.scale, float("-inf"))
        probs = ttnn.softmax(scores, dim=-1, compute_kernel_config=ops.compute_config("hifi4"))
        native = ttnn.typecast(measured[:, :, :, :BLOCK], ttnn.float32)
        high, low = map(by_head, v)
        out = result + dot(probs - native, high) + dot(probs, low)
        return ttnn.transpose(out, 1, 2) if pos is not None else out


class GenerationLayer(Qwen3Layer):
    """Keep the speech residual stream in fp32 around the native bf16 attention boundary.

    The predictor's context fits in one page. Retain the rounding remainders of its keys
    and values for the probability correction before the output projection.
    """

    def __init__(self, model, i):
        import ttnn

        super().__init__(model, i)
        self.key_remainder = self.value_remainder = None
        if model.component == "code-predictor":
            self.key_remainder = ttnn.zeros_like(self.kv.k)
            self.value_remainder = ttnn.zeros_like(self.kv.v)

    def _rotate(self, x, cos, sin, decode):
        import ttnn

        return ttnn.experimental.rotary_embedding_hf(
            x, cos, sin, is_decode_mode=decode, compute_kernel_config=ops.compute_config("hifi4")
        )

    def _split_row(self, row):
        """Retain the predictor's rounding remainder alongside the row consumed by SDPA."""
        import ttnn

        if self.key_remainder is None:
            return ttnn.typecast(row, ttnn.bfloat16), None
        return split_bf16(row)

    def _prefill_attention(self, q, k, v):
        import ttnn

        q, k, v = map(self._split_row, (q, k, v))
        result = ttnn.typecast(super()._prefill_attention(q[0], k[0], v[0]), ttnn.float32)
        if self.key_remainder is not None:
            for cache, low in ((self.key_remainder, k[1]), (self.value_remainder, v[1])):
                ttnn.experimental.paged_fill_cache(cache, low, self.kv.table(), batch_idx=0)
            probabilities = self.model.probabilities
            measured = self._sdpa(q[0], k[0], probabilities.basis)
            result = probabilities.refine(q, k, v, result, measured)
        return result

    def _decode_attention(self, q, k, v, pos, users):
        import ttnn

        mc = v.memory_config()
        q, k, v = map(self._split_row, (q, k, v))
        native = super()._decode_attention(q[0], k[0], v[0], pos, users)
        result = ttnn.typecast(native, ttnn.float32)
        if self.key_remainder is not None:
            low_k = ttnn.to_memory_config(k[1], mc)
            low_v = ttnn.to_memory_config(v[1], mc)
            self.kv.write_rows(
                ((low_k, self.key_remainder), (low_v, self.value_remainder)), pos, users
            )
            probabilities = self.model.probabilities
            measured = self.kv.attend(
                q[0],
                pos,
                1.0 / math.sqrt(self.model.cfg.head_dim),
                ops.compute_config("hifi4"),
                users,
                values=probabilities.basis,
            )
            result = probabilities.refine(
                q,
                (self.kv.k, self.key_remainder),
                (self.kv.v, self.value_remainder),
                result,
                measured,
                pos,
            )
        return result

    def prefill(self, x, cos, sin):
        import ttnn

        return super().prefill(ttnn.typecast(x, ttnn.float32), cos, sin)

    def decode(self, x, cos, sin, pos, mcs):
        import ttnn

        return super().decode(ttnn.typecast(x, ttnn.float32), cos, sin, pos, mcs)


class CodecLayer(Qwen3Layer):
    """The decoder's windowed attention and learned residual scales at the frame rate."""

    def __init__(self, model, i):
        super().__init__(model, i)
        self.window = model.window
        for branch, source in (("attn_scale", "self_attn"), ("mlp_scale", "mlp")):
            name = f"{DECODER}layers.{i}.{source}_layer_scale.scale"
            setattr(
                self, branch, data_tensor(model.device, model.export.get(name).reshape(1, 1, 1, -1))
            )


class SpeechStack(Qwen3):
    """A single component with Qwen3's layer math, its own positions and its own paged KV."""

    def __init__(self, export, device, component, max_seq, selected=None, *, trace=False):
        import ttnn

        if component not in COMPONENTS:
            raise ValueError(f"unknown speech component {component!r}")
        source, tc, prefix = export, export.text_config, TALKER
        if component == "code-predictor":
            tc, prefix = tc["code_predictor_config"], PREDICTOR
        elif component == "codec-decoder":
            source, tc, prefix = export.codec, export.codec.text_config, DECODER
        self.device, self.max_seq, self.component = device, max_seq, component
        self.cfg = stack_config(tc)
        count = self.cfg.layers
        chosen = range(count) if selected is None else selected
        if any(i not in range(count) for i in chosen):
            raise ValueError(f"layer outside {component}'s 0..{count - 1}")
        if max_seq > tc["max_position_embeddings"] or max_seq < 32 or max_seq % 32:
            raise ValueError(f"{component} context length {max_seq}")
        self.cfg.qk_norm = component != "codec-decoder"
        self.window = tc.get("sliding_window")
        self.export = SimpleNamespace(
            prefix=prefix,
            get=source.get,
            formats={
                (i, p): source.tensor_formats[f"{prefix}layers.{i}.{p}.weight"]
                for i in chosen
                for p in PROJECTIONS
            },
        )
        fp32 = component != "codec-decoder" and fp32_generation(device)
        self.activation_dtype = ttnn.float32 if fp32 else ttnn.bfloat16
        self.rope = DeviceRope(device, self.cfg.head_dim, max_seq, self.cfg.theta, fp32=fp32)
        self.probabilities = (
            PredictorProbabilities(device, self.cfg)
            if fp32 and component == "code-predictor"
            else None
        )
        layer_type = GenerationLayer if fp32 else Qwen3Layer
        if component == "codec-decoder":
            layer_type = CodecLayer
        self.layers = {i: layer_type(self, i) for i in chosen}
        self.trace = bool(trace)
        self._trace = None
        self._trace_x = self._trace_in = self._trace_out = None
        self._mcs = {}
        self.mcs = self.decode_configs(1)
        self.final_norm = ops.norm_weight(device, source.get(prefix + "norm.weight"))

    def release_trace(self):
        import ttnn

        if self._trace is not None:
            ttnn.release_trace(self.device, self._trace)
            self._trace = None
        if self._trace_x is not None:
            ttnn.deallocate(self._trace_x)
            self._trace_x = None
        if self._trace_in is not None:
            for t in self._trace_in:
                ttnn.deallocate(t)
            self._trace_in = None
        if self._trace_out is not None:
            ttnn.deallocate(self._trace_out)
            self._trace_out = None

    def prompt(self, x):
        self.release_trace()
        n = x.shape[-2]
        cos, sin = self.rope.valid(n)
        x = padded(x)
        for layer in self.layers.values():
            x = layer.prefill(x, cos, sin)
        return ops.rms_norm(rows(x, 0, n), self.final_norm, self.cfg.eps)

    def position(self, pos, device=True):
        import ttnn

        if not device:
            return super().position(pos, device=False)
        cur = ttnn.full([1, 1], pos, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=self.device)
        idx = ttnn.to_layout(ttnn.typecast(cur, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.reshape(ttnn.to_layout(cur, ttnn.ROW_MAJOR_LAYOUT), (1,)), idx

    def _step_eager(self, x, cur, idx):
        import ttnn

        y = self._decode_layers(ttnn.clone(x), cur, idx)
        out = ops.rms_norm(y, self.final_norm, self.cfg.eps)
        ttnn.deallocate(y)
        return out

    def prepare_trace(self):
        """Pre-allocate persistent trace I/O buffers before any trace capture begins."""
        import ttnn

        if not self.trace or self._trace_x is not None:
            return
        self._trace_x = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, self.cfg.dim]),
            self.activation_dtype,
            ttnn.TILE_LAYOUT,
            self.device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        self._trace_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, self.cfg.dim]),
            self.activation_dtype,
            ttnn.TILE_LAYOUT,
            self.device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        self._trace_in = [ttnn.to_device(h, self.device) for h in self.position(0, device=False)]

    def _step_traced(self, x, pos):
        import ttnn

        x_dram = x
        if x.memory_config().buffer_type != ttnn.BufferType.DRAM:
            x_dram = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
        host = self.position(pos, device=False)
        if self._trace_x is None:
            self._trace_x = ttnn.clone(x_dram)
            self._trace_out = None
            self._trace_in = [ttnn.to_device(h, self.device) for h in host]
        else:
            ttnn.copy(x_dram, self._trace_x)
            for h, d in zip(host, self._trace_in):
                ttnn.copy_host_to_device_tensor(h, d)
        if x_dram is not x:
            ttnn.deallocate(x_dram)
        if self._trace is None:
            out = self._step_eager(self._trace_x, *self._trace_in)
            if self._trace_out is not None:
                ttnn.copy(out, self._trace_out)
                ttnn.deallocate(out)
                ret = self._trace_out
            else:
                ret = out
            ttnn.synchronize_device(self.device)
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            tr_out = self._step_eager(self._trace_x, *self._trace_in)
            if self._trace_out is not None:
                ttnn.copy(tr_out, self._trace_out)
                ttnn.deallocate(tr_out)
            else:
                self._trace_out = tr_out
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            self._trace = tid
            return ret
        ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
        return self._trace_out

    def step(self, x, pos):
        if self.trace:
            return self._step_traced(x, pos)
        return ops.rms_norm(self.decode_layers(x, pos), self.final_norm, self.cfg.eps)


class Linear:
    """A manifest-format projection. The full codec logits retain fp32 accumulator precision."""

    def __init__(self, ex, device, name, *, kernel=True, logits=False):
        key = name + ".weight"
        use_fast_logits = (
            logits
            and kernel
            and kernels.enabled()
            and kernels.fast_linear_mod() is not None
            and not fp32_generation(device)
        )
        self.weight = ops.matrix(
            device,
            ex.get(key),
            ex.tensor_formats.get(key, "bf16"),
            kernel=(kernel and not logits) or use_fast_logits,
        )
        self.logit_config = (
            ops.compute_config("hifi4", matmul=True, device=device) if logits else None
        )
        self.bias = None
        if name + ".bias" in ex.weight_map:
            self.bias = data_tensor(device, ex.get(name + ".bias").reshape(1, 1, 1, -1))

    def _logits(self, x):
        import ttnn

        if isinstance(self.weight, kernels.Weight):
            return self.weight(x, "hifi4", ttnn.DRAM_MEMORY_CONFIG, out32=True)
        return ttnn.linear(
            x, self.weight, dtype=ttnn.float32, compute_kernel_config=self.logit_config
        )

    def __call__(self, x):
        import ttnn

        if self.logit_config is None:
            y = ops.linear(x, self.weight)
        elif x.dtype == ttnn.float32:
            high, low = split_bf16(x)
            y = self._logits(high) + self._logits(low)
        else:
            y = self._logits(x)
        return y if self.bias is None else y + ttnn.typecast(self.bias, y.dtype)


class Sampler:
    """Filter complete logits rows on device. One seeded draw is consumed per sampled code."""

    def __init__(self, device, config, greedy=False, seed=None):
        import ttnn

        self.device, self.config, self.greedy, self.seed = device, config, greedy, seed
        self.draws = 0
        self.ids = ttnn.to_layout(
            ttnn.reshape(ttnn.arange(0, 3072, 1, device=device, dtype=ttnn.int32), (1, 1, 1, 3072)),
            ttnn.TILE_LAYOUT,
        )
        self.seen = ttnn.zeros_like(self.ids)
        for prefix in ("", "subtalker_"):
            k, p, temp = (config[prefix + k] for k in ("top_k", "top_p", "temperature"))
            if (
                type(k) is not int
                or k < 0
                or not 0 < p <= 1
                or not math.isfinite(temp)
                or temp <= 0
            ):
                raise ValueError("invalid speech sampling parameters")
        if not math.isfinite(config["repetition_penalty"]) or config["repetition_penalty"] <= 0:
            raise ValueError("invalid repetition penalty")

    def remember(self, first):
        import ttnn

        nxt = ttnn.maximum(self.seen, ttnn.eq(self.ids, ttnn.typecast(first, ttnn.int32)))
        if hasattr(ttnn, "copy"):
            ttnn.copy(nxt, self.seen)
            ttnn.deallocate(nxt)
        else:
            self.seen = nxt

    def pick(self, logits, step=None, draw=None):
        import ttnn

        scores = ttnn.typecast(logits, ttnn.float32)
        talker = step is not None
        prefix = "" if talker else "subtalker_"
        if talker:
            penalty = self.config["repetition_penalty"]
            changed = ttnn.where(ttnn.lt(scores, 0), scores * penalty, scores / penalty)
            scores = ttnn.where(ttnn.gt(self.seen, 0), changed, scores)
            eligible = ttnn.lt(self.ids, 2048)
            if step >= 2:
                eligible = ttnn.logical_or(eligible, ttnn.eq(self.ids, 2150))
            scores = ttnn.where(eligible, scores, float("-inf"))
        if self.greedy or not self.config["do_sample" if talker else "subtalker_dosample"]:
            return self.argmax(scores)

        ordered, ids = ttnn.sort(
            scores / self.config[prefix + "temperature"], dim=-1, descending=True, stable=True
        )
        k = self.config[prefix + "top_k"]
        if 0 < k < ordered.shape[-1]:
            kth = ordered[:, :, :, k - 1 : k]
            ordered = ttnn.where(ttnn.ge(ordered, kth), ordered, float("-inf"))
        probs = ttnn.softmax(ordered, dim=-1)
        p = self.config[prefix + "top_p"]
        if p < 1:
            # A rank remains eligible when all earlier ranks together have mass below p.
            preceding = ttnn.cumsum(probs, 3) - probs
            probs = ttnn.where(ttnn.lt(preceding, p), probs, 0.0)
        cdf = ttnn.cumsum(probs, 3)
        if draw is None:
            seed = 0 if self.seed is None else (self.seed + self.draws) % 4294967295 + 1
            draw = ttnn.rand([1, 1, 1, 1], self.device, dtype=ttnn.float32, seed=seed)
            self.draws += 1
        rank = self.argmax(ttnn.typecast(ttnn.gt(cdf, draw * cdf[:, :, :, -1:]), ttnn.float32))
        return ttnn.typecast(ttnn.gather(ids, 3, ttnn.typecast(rank, ttnn.uint32)), ttnn.uint32)

    @staticmethod
    def argmax(scores):
        import ttnn

        value = ttnn.argmax(ttnn.to_layout(scores, ttnn.ROW_MAJOR_LAYOUT), dim=3, keepdim=True)
        return ttnn.reshape(ttnn.to_layout(value, ttnn.TILE_LAYOUT), (1, 1, 1, 1))


def generation_config(ex, overrides):
    """Read public speech defaults, then apply only the options the caller supplied."""
    defaults = json.loads((ex.root / "generation_config.json").read_bytes())
    return _generation_options(defaults, overrides)


def _generation_options(defaults, overrides):
    cfg = defaults.copy()
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if type(cfg.get("max_new_tokens")) is not int or cfg["max_new_tokens"] < 1:
        raise ValueError("max_new_tokens must be a positive number of talker selections")
    return cfg


def prompt_length(turn, reference_frames=0, *, speaker_vector=False):
    """Count valid talker rows before allocating KV. In-context staggered text may outlast audio."""
    prefix = len(turn.instruction) + len(turn.header) + len(turn.codec_prefix) + 1
    prefix += int(turn.speaker is not None or speaker_vector)
    if reference_frames:
        return (
            prefix
            + reference_frames
            + 1
            + (len(turn.reference) + len(turn.content) + 1 if turn.full else 0)
        )
    return prefix + (len(turn.content) + 2 if turn.full else 1)


def memory_budget(ex, device, context, ref_samples, frame_cap):
    """Check the request's two live phases and their largest contiguous DRAM allocations."""
    import ttnn

    from ..device import info

    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    banks = info(device).dram_banks

    def resident(part):
        sizes = []
        for name in part.weight_map:
            shape = part.shape(name)
            fmt = part.tensor_formats.get(name, "bf16")
            if fmt == "bf16":
                n = math.prod(shape) * 2
            else:
                n = tile(shape[0]) * tile(shape[1]) // 1024 * (576 if fmt == "bfp4" else 1088)
            sizes.append(math.ceil(n / (32 * banks)) * 32 * banks)
        return sizes

    root, codec = resident(ex), resident(ex.codec)

    def cache(cfg, n):
        return 4 * tile(n) * cfg["num_key_value_heads"] * cfg["head_dim"]

    tc = ex.text_config
    pc = tc["code_predictor_config"]
    kv = cache(tc, context) * tc["num_hidden_layers"] + cache(pc, 16) * pc["num_hidden_layers"]
    activations = context * (tc["hidden_size"] * 12 + 128 * 8)
    largest_activation = 0
    if fp32_generation(device):
        kv += cache(pc, 16) * pc["num_hidden_layers"] + cache(pc, 16) // 2
        dim, mlp = tc["hidden_size"], tc["intermediate_size"]
        qkv = (tc["num_attention_heads"] + 2 * tc["num_key_value_heads"]) * tc["head_dim"]
        live = max(3 * mlp + 2 * dim, 2 * qkv + 3 * dim)
        activations = context * (4 * live + 8 * tc["head_dim"])
        largest_activation = 4 * context * max(mlp, qkv)
    frames = min(325, max(1, frame_cap + (ref_samples + 1919) // 1920))
    waveform = frames * 1920 * 96 * 2
    speech_features = max(ref_samples * 4, math.ceil(ref_samples / 256) * 1536 * 4)
    largest = max(
        max(root), max(codec), waveform, cache(tc, context), speech_features, largest_activation
    )
    peak = max(
        sum(root) + kv + speech_features + activations,
        sum(codec) * 2 + 4 * waveform,
    )
    if peak > view.num_banks * view.total_bytes_free_per_bank or (
        largest > view.num_banks * view.largest_contiguous_bytes_free_per_bank
    ):
        raise MemoryError(
            f"speech synthesis needs {peak} free DRAM bytes and a {largest}-byte allocation"
        )


class Generator:
    """One talker step per frame, with a fresh two-row predictor prefill for each first code."""

    def __init__(self, ex, device, max_seq, sampler, *, check_heads=False, trace=False):
        self.ex, self.device, self.tc = ex, device, ex.text_config
        self.talker = SpeechStack(ex, device, "talker", max_seq, trace=trace)
        self.predictor = SpeechStack(ex, device, "code-predictor", 32, trace=trace)
        self.sampler = sampler
        self.text_in = Linear(ex, device, "talker.text_projection.linear_fc1")
        self.text_out = Linear(ex, device, "talker.text_projection.linear_fc2")

        def table(name):
            return data_tensor(device, ex.get(name + ".weight"), row_major=True)

        self.text = table(TALKER + "text_embedding")
        self.codec = table(TALKER + "codec_embedding")
        self.tables = [table(PREDICTOR + f"codec_embedding.{i}") for i in range(15)]
        self.head = Linear(ex, device, "talker.codec_head", logits=True)
        self.heads, self.kernel_heads = [], []
        for i in range(15):
            name = f"talker.code_predictor.lm_head.{i}"
            if (
                kernels.enabled()
                and (check_heads or kernels.fast_linear_mod() is None)
                and (sampler.greedy or not sampler.config["subtalker_dosample"])
            ):
                self.kernel_heads.append(kernels.Head(device, ex.get(name + ".weight")))
                if not check_heads:
                    continue
            self.heads.append(Linear(ex, device, name, logits=True))
        adapter = "talker.code_predictor.small_to_mtp_projection"
        self.adapter = Linear(ex, device, adapter) if adapter + ".weight" in ex.weight_map else None

    def embed(self, table, ids):
        """Promote the looked-up bf16 rows before projection or addition in the speech stream."""
        import ttnn

        return ttnn.typecast(lookup(table, ids), self.talker.activation_dtype)

    def text_rows(self, ids):
        import ttnn

        embeddings = self.embed(self.text, seq_ids(self.device, ids))
        return self.text_out(ttnn.silu(self.text_in(embeddings)))

    def codec_rows(self, ids):
        return self.embed(self.codec, seq_ids(self.device, ids))

    def frame_rows(self, frames):
        """Accumulate the sixteen original-width embeddings in fp32 before rounding the frame."""
        import ttnn

        first = self.embed(self.codec, frames[:, :, :, 0:1])
        total = ttnn.typecast(first, ttnn.float32)
        for j, table in enumerate(self.tables):
            embed = self.embed(table, frames[:, :, :, j + 1 : j + 2])
            total = total + ttnn.typecast(embed, ttnn.float32)
        return ttnn.typecast(total, first.dtype)

    def build_prompt(self, turn, speaker_vector=None, ref_codes=None):
        import ttnn

        cfg, tc = self.ex.config, self.tc
        pad = self.text_rows([cfg["tts_pad_token_id"]])
        codec_pad, codec_start = (
            self.codec_rows([tc[k]]) for k in ("codec_pad_id", "codec_bos_id")
        )
        pieces = [
            self.text_rows(turn.instruction + turn.header),
            self.codec_rows(turn.codec_prefix) + pad,
        ]
        if turn.speaker is not None:
            pieces.append(self.codec_rows([turn.speaker]) + pad)
        elif speaker_vector is not None:
            pieces.append(ttnn.typecast(speaker_vector, pad.dtype) + pad)
        pieces.append(self.text_rows([cfg["tts_bos_token_id"]]) + codec_pad)
        text = self.text_rows(turn.reference + turn.content + [cfg["tts_eos_token_id"]])
        stream = (
            ttnn.concat([codec_start, self.frame_rows(ref_codes)], dim=2)
            if ref_codes is not None
            else codec_start
        )
        tail = None
        if turn.full:
            pieces.extend((text + codec_pad, stream + pad))
        else:
            n = min(text.shape[2], stream.shape[2])
            pieces.append(rows(text, 0, n) + rows(stream, 0, n))
            if n < text.shape[2]:
                tail = rows(text, n, text.shape[2])
            if n < stream.shape[2]:
                pieces.append(rows(stream, n, stream.shape[2]) + pad)
        return ttnn.concat(pieces, dim=2), tail, pad

    def residuals(self, hidden, first):
        import ttnn

        traced_pred = bool(getattr(self.predictor, "trace", False))
        value = self.embed(self.codec, first)

        def project(x):
            return self.adapter(x) if self.adapter is not None else x

        if traced_pred and getattr(self, "_res_total", None) is not None:
            init_tot = ttnn.typecast(value, ttnn.float32)
            ttnn.copy(init_tot, self._res_total)
            ttnn.deallocate(init_tot)
            first_id = int(ttnn.to_torch(first).reshape(-1)[0])
            code_ids = [first_id]
            p0 = project(hidden)
            self.predictor.step(p0, 0)
            if p0 is not hidden:
                ttnn.deallocate(p0)
            p1 = project(value)
            y = self.predictor.step(p1, 1)
            if p1 is not value:
                ttnn.deallocate(p1)
            val_dtype = value.dtype
            ttnn.deallocate(value)
            for j in range(15):
                if self.kernel_heads:
                    code = ttnn.zeros(
                        [1, 1], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
                    )
                    self.kernel_heads[j].head.logits_topk(y, 1, ids_out=code)
                    code = ttnn.reshape(ttnn.to_layout(code, ttnn.TILE_LAYOUT), (1, 1, 1, 1))
                else:
                    lj = self.heads[j](y)
                    code = self.sampler.pick(lj)
                    ttnn.deallocate(lj)
                code_ids.append(int(ttnn.to_torch(code).reshape(-1)[0]))
                embed = self.embed(self.tables[j], code)
                ttnn.deallocate(code)
                emb32 = ttnn.typecast(embed, ttnn.float32)
                nxt_tot = self._res_total + emb32
                ttnn.deallocate(emb32)
                ttnn.copy(nxt_tot, self._res_total)
                ttnn.deallocate(nxt_tot)
                if j < 14:
                    pj = project(embed)
                    if pj is not embed:
                        ttnn.deallocate(embed)
                    y = self.predictor.step(pj, j + 2)
                    ttnn.deallocate(pj)
                else:
                    ttnn.deallocate(embed)
            return code_ids, ttnn.typecast(self._res_total, val_dtype)

        if traced_pred:
            self.predictor.step(project(hidden), 0)
            y = self.predictor.step(project(value), 1)
        else:
            prefix = ttnn.concat([hidden, value], dim=2)
            y = rows(self.predictor.prompt(project(prefix)), 1, 2)
        codes = [first]
        total = ttnn.typecast(value, ttnn.float32)
        for j in range(15):
            if self.kernel_heads:
                code = ttnn.zeros(
                    [1, 1], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
                )
                self.kernel_heads[j].head.logits_topk(y, 1, ids_out=code)
                code = ttnn.reshape(ttnn.to_layout(code, ttnn.TILE_LAYOUT), (1, 1, 1, 1))
                if self.heads:
                    stock = self.sampler.pick(self.heads[j](y))
                    if not ttnn.to_torch(ttnn.eq(code, stock)).item():
                        raise ValueError(
                            f"predictor head {j}: device kernel and full-logit picks differ"
                        )
            else:
                code = self.sampler.pick(self.heads[j](y))
            codes.append(code)
            embed = self.embed(self.tables[j], code)
            total = total + ttnn.typecast(embed, ttnn.float32)
            if j < 14:
                y = self.predictor.step(project(embed), j + 2)
        return ttnn.concat(codes, dim=3), ttnn.typecast(total, value.dtype)

    def generate(self, turn, cap, speaker_vector=None, ref_codes=None, *, check_canceled=None):
        import torch
        import ttnn

        if check_canceled is not None:
            check_canceled()
        prompt, tail, pad = self.build_prompt(turn, speaker_vector, ref_codes)
        n = prompt.shape[2]
        if n + cap - 1 > self.talker.max_seq:
            raise ValueError("prompt and generation exceed the allocated talker context")
        traced = bool(
            getattr(self.talker, "trace", False)
            or getattr(getattr(self, "predictor", None), "trace", False)
        )
        self._res_total = None
        h = rows(self.talker.prompt(prompt), n - 1, n)
        if traced:
            ttnn.deallocate(prompt)
            for stack in (self.talker, self.predictor):
                if hasattr(stack, "prepare_trace"):
                    stack.prepare_trace()
            self._res_total = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 1, self.talker.cfg.dim]),
                ttnn.float32,
                ttnn.TILE_LAYOUT,
                self.device,
                ttnn.DRAM_MEMORY_CONFIG,
            )
        frames, pages, host_frames = [], [], []
        try:
            for step in range(cap):
                if check_canceled is not None:
                    check_canceled()
                lh = self.head(h)
                first = self.sampler.pick(lh, step)
                if traced:
                    ttnn.deallocate(lh)
                if (
                    ttnn.to_torch(ttnn.eq(first, self.tc["codec_eos_token_id"])).item()
                    or step + 1 == cap
                ):
                    if traced:
                        ttnn.deallocate(first)
                    break
                self.sampler.remember(first)
                codes, value = self.residuals(h, first)
                if traced:
                    ttnn.deallocate(first)
                if check_canceled is not None:
                    check_canceled()
                if traced:
                    if isinstance(codes, list):
                        host_frames.append(
                            torch.tensor(codes, dtype=torch.int32).reshape(1, 1, 1, -1)
                        )
                    else:
                        host_frames.append(
                            ttnn.to_torch(codes).to(torch.int32).reshape(1, 1, 1, -1)
                        )
                        ttnn.deallocate(codes)
                else:
                    frames.append(codes)
                    if len(frames) == 32:
                        pages.append(ttnn.concat(frames, dim=2))
                        frames.clear()
                text = (
                    rows(tail, step, step + 1) if tail is not None and step < tail.shape[2] else pad
                )
                nxt = value + text
                if traced:
                    ttnn.deallocate(value)
                h = self.talker.step(nxt, n + step)
                if traced:
                    ttnn.deallocate(nxt)
        finally:
            if traced:
                for stack in (self.talker, self.predictor):
                    if hasattr(stack, "release_trace"):
                        stack.release_trace()
                if self._res_total is not None:
                    ttnn.deallocate(self._res_total)
                    self._res_total = None
        if traced:
            if not host_frames:
                return None
            return ttnn.from_torch(
                torch.cat(host_frames, dim=2).contiguous(),
                dtype=ttnn.uint32,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        if frames:
            pages.append(ttnn.concat(frames, dim=2) if len(frames) > 1 else frames[0])
        # Each concatenation has bounded fan-in, including a full 8192-selection request.
        while len(pages) > 1:
            pages = [
                ttnn.concat(pages[i : i + 32], dim=2) if i + 1 < len(pages) else pages[i]
                for i in range(0, len(pages), 32)
            ]
        return pages[0] if pages else None

    def close(self):
        """Release both stacks' traces and KV before the vocoder allocates its activations."""
        for stack in (self.talker, self.predictor):
            if hasattr(stack, "release_trace"):
                stack.release_trace()
            stack.layers.clear()


class SynthesisModel:
    """Keep tokenizer, defaults, speaker tables and mapped weights from one loaded export."""

    def __init__(self, export):
        from ..generate import tokenizer

        if export.model_type != "qwen3_tts":
            raise NotImplementedError(f"speak does not support {export.model_type}")
        validate_config(export)
        self.export = export
        self.tokenizer = tokenizer(export)
        # Read at load so a later pull cannot change them; checked per request with the caller's options.
        self.defaults = json.loads((export.root / "generation_config.json").read_bytes())
        export.open_weight_shards()
        export.codec.open_weight_shards()


def synthesize(model, args, open_device, *, read_reference=None, check_canceled=None):
    """Write one utterance and return the sample count, using the caller's device."""
    import ttnn

    from .speech_audio import (
        ReferenceEncoder,
        SpeakerEncoder,
        Vocoder,
        pcm_bytes,
        read_reference_wav,
        samples_on_device,
        write_wav,
    )

    ex = model.export
    ref_audio = getattr(args, "ref_audio", None)
    turn = turns(
        ex.config,
        model.tokenizer,
        args.text,
        speaker=getattr(args, "speaker", None),
        language=getattr(args, "language", "Auto"),
        instruct=getattr(args, "instruct", None),
        ref_audio=ref_audio,
        ref_text=getattr(args, "ref_text", None),
        x_vector_only=getattr(args, "x_vector_only", False),
        full=getattr(args, "full", None),
    )
    options = {
        k: getattr(args, k, None)
        for k in (
            "max_new_tokens",
            "repetition_penalty",
            "temperature",
            "top_p",
            "top_k",
            "subtalker_temperature",
            "subtalker_top_p",
            "subtalker_top_k",
        )
    }
    options = _generation_options(model.defaults, options)
    cap = options["max_new_tokens"]
    reader = read_reference_wav if read_reference is None else read_reference
    samples = reader(ref_audio) if ref_audio is not None else None
    n_samples = 0 if samples is None else len(samples)
    reference_frames = (n_samples + 1919) // 1920 if turn.reference else 0
    n = prompt_length(turn, reference_frames, speaker_vector=samples is not None)
    context = tile(n + cap - 1)
    if context > ex.text_config["max_position_embeddings"]:
        raise ValueError(f"prompt of {n} rows and {cap} selections exceed the talker context")

    if check_canceled is not None:
        check_canceled()
    dev = open_device()
    memory_budget(ex, dev, context, n_samples, cap - 1)
    speaker = ref = None
    if samples is not None:
        audio = samples_on_device(dev, samples)
        speaker = SpeakerEncoder(ex, dev)(audio)
        if reference_frames:
            ref = ReferenceEncoder(ex.codec, dev)(audio)
        del audio
    sampler = Sampler(dev, options, getattr(args, "greedy", False), getattr(args, "seed", None))
    generator = (
        Generator(ex, dev, context, sampler, trace=True)
        if getattr(args, "trace", False)
        else Generator(ex, dev, context, sampler)
    )
    try:
        frames = generator.generate(turn, cap, speaker, ref, check_canceled=check_canceled)
    finally:
        generator.close()
        del generator, sampler

    if check_canceled is not None:
        check_canceled()
    chunks = []
    if frames is not None:
        if ref is not None:
            frames = ttnn.concat([ref, frames], dim=2)
        decoder = Vocoder(ex, dev)
        try:
            for waveform in decoder.waveforms(frames, drop=reference_frames):
                chunks.append(pcm_bytes(waveform))
                if check_canceled is not None:
                    check_canceled()
        finally:
            decoder.stack.layers.clear()
    pcm = b"".join(chunks)
    if check_canceled is not None:
        check_canceled()
    write_wav(args.out, pcm)
    return len(pcm) // 2


def speak(ex, args):
    """Synthesize one CLI utterance and report the written WAV."""
    import ttnn

    from ..device import open_device
    from .speech_audio import RATE

    dev = None

    def open_speech_device():
        nonlocal dev
        trace = getattr(args, "trace", False)
        trace_mb = getattr(args, "trace_mb", 64)
        dev = open_device(args.device_id, trace_region_size=(trace_mb << 20) if trace else 0)
        return dev

    try:
        samples = synthesize(SynthesisModel(ex), args, open_speech_device)
        print(f"{args.out}: {samples} samples, mono {RATE} Hz PCM16")
    finally:
        if dev is not None:
            ttnn.close_device(dev)
    return 0
