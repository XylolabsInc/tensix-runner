# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Kanana-2-O's text decoder in plain float32 PyTorch, for pcc.

Restates upstream modeling_text.py and rope.py directly on the CPU without loading the vision
tower, audio tower or projectors and without sharing any math helper with tensix_runner's device
decoder or rope module. Tests prove it equal to upstream's Kanana2OTextModel."""

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from ..export import check_text_prompt
from .kanana2_o import Kanana2OConfig


def _rope_inverse_frequencies(rope_parameters, dim):
    """Upstream rope.py: rope_inverse_frequencies."""
    base = rope_parameters["rope_theta"]
    pos_freqs = base ** (
        torch.arange(0, dim, 2, dtype=torch.int64, device="cpu").to(dtype=torch.float) / dim
    )
    if rope_parameters["rope_type"] == "default":
        return 1.0 / pos_freqs, 1.0
    factor = rope_parameters["factor"]
    original_max = rope_parameters["original_max_position_embeddings"]
    attention_factor = 0.1 * math.log(factor) + 1.0 if factor > 1 else 1.0

    def correction_dim(num_rotations):
        return (dim * math.log(original_max / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

    low = max(math.floor(correction_dim(32)), 0)
    high = min(math.ceil(correction_dim(1)), dim - 1)
    if low == high:
        high += 0.001
    ramp = torch.clamp(
        (torch.arange(dim // 2, dtype=torch.float32, device="cpu") - low) / (high - low), 0, 1
    )
    extrapolation = 1 - ramp
    inv_freq = (1.0 / (factor * pos_freqs)) * (1 - extrapolation) + (
        1.0 / pos_freqs
    ) * extrapolation
    return inv_freq, attention_factor


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _repeat_kv(hidden_states, n_rep):
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size), requires_grad=False)
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight.to(input_dtype) * hidden_states.to(input_dtype)


class _RotaryEmbedding(nn.Module):
    def __init__(self, rope_parameters, head_dim, mrope_section):
        super().__init__()
        self.rope_parameters = dict(rope_parameters)
        self.head_dim = head_dim
        self.mrope_section = list(mrope_section)
        self.inv_freq, self.scale = _rope_inverse_frequencies(self.rope_parameters, self.head_dim)

    def forward(self, x, position_ids):
        inv_freq = self.inv_freq.to(x.device)
        inv_freq_expanded = (
            inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
        interleaved = freqs[0].clone()
        for axis in (1, 2):
            index = slice(axis, self.mrope_section[axis] * 3, 3)
            interleaved[..., index] = freqs[axis, ..., index]
        emb = torch.cat((interleaved, interleaved), dim=-1)
        cos = emb.cos() * self.scale
        sin = emb.sin() * self.scale
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def _attention_mask(past_length, query_length, kv_length, sliding, sliding_window, device):
    """Upstream AttentionMasks._build without padding."""
    total = past_length + query_length
    window_covers_all = not sliding or total <= sliding_window
    if window_covers_all:
        if query_length == 1:
            return None, False
        if kv_length == query_length:
            return None, True
    query_pos = torch.arange(past_length, total, device=device)[:, None]
    key_pos = torch.arange(total - kv_length, total, device=device)[None, :]
    allowed = key_pos <= query_pos
    if sliding:
        allowed = allowed & (query_pos - key_pos < sliding_window)
    return allowed[None, None], False


class _Attention(nn.Module):
    def __init__(self, tc, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = tc["head_dim"]
        self.num_key_value_groups = tc["num_attention_heads"] // tc["num_key_value_heads"]
        self.scaling = self.head_dim**-0.5
        self.sliding = tc["layer_types"][layer_idx] == "sliding_attention"
        self.sliding_window = tc.get("sliding_window")
        q_width = tc["num_attention_heads"] * self.head_dim
        kv_width = tc["num_key_value_heads"] * self.head_dim
        self.q_proj = nn.Linear(tc["hidden_size"], q_width, bias=False)
        self.k_proj = nn.Linear(tc["hidden_size"], kv_width, bias=False)
        self.v_proj = nn.Linear(tc["hidden_size"], kv_width, bias=False)
        self.o_proj = nn.Linear(q_width, tc["hidden_size"], bias=False)
        self.q_norm = _RMSNorm(self.head_dim, tc["rms_norm_eps"])
        self.k_norm = _RMSNorm(self.head_dim, tc["rms_norm_eps"])

    def forward(self, hidden_states, position_embeddings, past_length, cache=None):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = (t.unsqueeze(1) for t in position_embeddings)
        query_states = (query_states * cos) + (_rotate_half(query_states) * sin)
        key_states = (key_states * cos) + (_rotate_half(key_states) * sin)
        if cache is not None:
            key_states = torch.cat((cache[0], key_states), dim=-2)
            value_states = torch.cat((cache[1], value_states), dim=-2)
        next_cache = (key_states, value_states)

        mask, is_causal = _attention_mask(
            past_length,
            input_shape[-1],
            key_states.shape[-2],
            self.sliding,
            self.sliding_window,
            hidden_states.device,
        )
        enable_gqa = mask is None
        k_attn, v_attn = key_states, value_states
        if not enable_gqa:
            k_attn = _repeat_kv(key_states, self.num_key_value_groups)
            v_attn = _repeat_kv(value_states, self.num_key_value_groups)
        attn_output = F.scaled_dot_product_attention(
            query_states,
            k_attn,
            v_attn,
            attn_mask=mask,
            dropout_p=0.0,
            scale=self.scaling,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )
        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), next_cache


class _MLP(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.gate_proj = nn.Linear(tc["hidden_size"], tc["intermediate_size"], bias=False)
        self.up_proj = nn.Linear(tc["hidden_size"], tc["intermediate_size"], bias=False)
        self.down_proj = nn.Linear(tc["intermediate_size"], tc["hidden_size"], bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DecoderLayer(nn.Module):
    def __init__(self, tc, layer_idx):
        super().__init__()
        self.attention_type = tc["layer_types"][layer_idx]
        self.self_attn = _Attention(tc, layer_idx)
        self.mlp = _MLP(tc)
        self.input_layernorm = _RMSNorm(tc["hidden_size"], tc["rms_norm_eps"])
        self.post_attention_layernorm = _RMSNorm(tc["hidden_size"], tc["rms_norm_eps"])

    def forward(self, hidden_states, position_embeddings, past_length, cache=None):
        attn_out, next_cache = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, past_length, cache
        )
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, next_cache


class _TextModel(nn.Module):
    def __init__(self, tc, export, depth, embed_weight=None):
        super().__init__()
        self.export = export
        self.embed_weight = embed_weight
        self.layers = nn.ModuleList(_DecoderLayer(tc, i) for i in range(depth))
        self.norm = _RMSNorm(tc["hidden_size"], tc["rms_norm_eps"])
        default_theta = tc.get("rope_theta", 10000.0)
        used = set(tc["layer_types"][:depth])
        self.rotary_emb = nn.ModuleDict(
            {
                kind: _RotaryEmbedding(
                    {"rope_theta": default_theta, **params}, tc["head_dim"], tc["mrope_section"]
                )
                for kind, params in tc["rope_parameters"].items()
                if kind in used
            }
        )

    def _embed(self, input_ids):
        if self.embed_weight is not None:
            return F.embedding(input_ids, self.embed_weight)
        rows = self.export.part(self.export.embed_name)
        return torch.stack(
            [torch.cat([rows[t : t + 1] for t in seq.tolist()]) for seq in input_ids]
        ).float()

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        if not past_key_values:
            check_text_prompt(self.export, input_ids.flatten().tolist())
        inputs_embeds = self._embed(input_ids)
        batch_size, seq_length = inputs_embeds.shape[:2]
        past_length = past_key_values[0][0].shape[-2] if past_key_values else 0
        position_ids = (
            torch.arange(past_length, past_length + seq_length, device=inputs_embeds.device)
            .view(1, 1, -1)
            .expand(3, batch_size, -1)
        )
        position_embeddings = {
            kind: rotary(inputs_embeds, position_ids) for kind, rotary in self.rotary_emb.items()
        }
        hidden_states = inputs_embeds
        past = past_key_values or [None] * len(self.layers)
        next_cache = []
        for layer, cache in zip(self.layers, past, strict=True):
            hidden_states, kv = layer(
                hidden_states, position_embeddings[layer.attention_type], past_length, cache
            )
            if use_cache:
                next_cache.append(kv)
        return SimpleNamespace(
            last_hidden_state=self.norm(hidden_states),
            past_key_values=next_cache if use_cache else None,
        )


class Kanana2OReference(nn.Module):
    def __init__(self, tc, export, depth, full):
        super().__init__()
        embed_weight = export.get(export.embed_name).float() if full else None
        with torch.device("meta"):
            self.model = _TextModel(tc, export, depth, embed_weight=embed_weight)
        state = {"norm.weight": export.get(f"{export.prefix}norm.weight").float()}
        for key in self.model.state_dict():
            if key == "norm.weight":
                continue
            state[key] = export.get(export.prefix + key).float()
        self.model.load_state_dict(state, strict=True, assign=True)
        if full:
            head = (
                embed_weight
                if export.head_name == export.embed_name
                else export.get(export.head_name).float()
            )
            with torch.device("meta"):
                self.lm_head = nn.Linear(tc["hidden_size"], tc["vocab_size"], bias=False)
            self.lm_head.weight = nn.Parameter(head, requires_grad=False)
        else:
            self.lm_head = None

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        out = self.model(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)
        logits = None if self.lm_head is None else self.lm_head(out.last_hidden_state)
        return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


def load_reference(export, overrides=None, layers=None):
    """The float32 CPU reference through the last checked layer, or whole with its head."""
    tc = {**export.text_config, **(overrides or {})}
    Kanana2OConfig(tc, export.config)
    depth = max(layers) + 1 if layers else tc["num_hidden_layers"]
    return Kanana2OReference(tc, export, depth, full=layers is None).eval()
