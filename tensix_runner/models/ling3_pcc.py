# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Ling-3.0 in plain float32 PyTorch, for pcc.

The modeling code the export ships needs flash-linear-attention's CUDA kernels, so this module
restates it for the CPU: BailingMoeV3's MLA (interleaved rotary pairs on the stored weights), MoE
and dense MLP, and Kimi Delta Attention as flash-linear-attention 0.4.2 defines it, one step at a
time (`naive_recurrent_kda` with `naive_kda_lowerbound_gate`). It shares no code with the device
port and reads the stored tensors in their stored row order. Matrices stay in the export's bf16
until a matmul widens them."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .ling3 import Config


def linear(x, w):
    return F.linear(x, w.float())


def rms_norm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def causal_conv(x, w, past):
    """SiLU of the depthwise causal convolution of x [T, C] with w [C, 1, K], the K - 1 inputs
    before x in past [K - 1, C]; also returns the K - 1 inputs to carry on."""
    full = torch.cat([past, x])
    y = F.conv1d(full.T[None], w.float(), groups=w.shape[0])[0].T
    return F.silu(y), full[len(full) - len(past) :]


def kda_gate(f, a_log, dt_bias, lower_bound):
    """The log decays of f [T, H, D]."""
    h, d = f.shape[-2:]
    return lower_bound * torch.sigmoid(a_log.float().view(h, 1).exp() * (f + dt_bias.view(h, d)))


def kda_recurrence(q, k, v, g, beta, state):
    """KDA's steps over q, k, v and log decays g [T, H, D] and beta [T, H] from state [H, D, D]:
    (outputs [T, H, D], the last state). q and k take unit L2 norm (eps 1e-6) here."""
    q, k = (t / (t.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt() for t in (q, k))
    q = q * k.shape[-1] ** -0.5
    out = []
    for t in range(len(q)):
        state = state * g[t].exp()[..., None]
        delta = beta[t][:, None] * (v[t] - torch.einsum("hk,hkv->hv", k[t], state))
        state = state + torch.einsum("hk,hv->hkv", k[t], delta)
        out.append(torch.einsum("hk,hkv->hv", q[t], state))
    return torch.stack(out), state


def interleaved_rotary(x, cos, sin):
    """x [..., T, 2n] with pair j (channels 2j and 2j + 1) turned by angle j, returned with the
    pairs' first halves before their second halves, as upstream does."""
    a, b = x[..., ::2], x[..., 1::2]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


class Weights(nn.Module):
    """Named tensors of one layer, read from the export under a prefix."""

    def __init__(self, cfg, export, prefix):
        super().__init__()
        self.cfg, self.export, self.prefix, self._held = cfg, export, prefix, {}

    def w(self, name):
        if name not in self._held:
            self._held[name] = self.export.get(self.prefix + name)
        return self._held[name]


class KimiDeltaAttention(Weights):
    def forward(self, x, cache):
        c, n = self.cfg, x.shape[0]

        def heads(t):
            return t.view(n, c.heads, c.head_dim)

        qkv, history = [], []
        for j, name in enumerate("qkv"):
            past = cache[0][j] if cache else x.new_zeros(c.conv - 1, c.heads * c.head_dim)
            y = linear(x, self.w(f"{name}_proj.weight"))
            y, past = causal_conv(y, self.w(f"{name}_conv1d.weight"), past)
            qkv.append(heads(y))
            history.append(past)
        g = kda_gate(
            heads(linear(x, self.w("f_proj.weight"))),
            self.w("A_log"),
            self.w("dt_bias").float(),
            c.lower_bound,
        )
        beta = linear(x, self.w("b_proj.weight")).sigmoid()
        state = cache[1] if cache else x.new_zeros(c.heads, c.head_dim, c.head_dim)
        o, state = kda_recurrence(*qkv, g, beta, state)
        gate = heads(linear(x, self.w("g_proj.weight"))).sigmoid()
        o = rms_norm(o, self.w("o_norm.weight"), c.eps) * gate
        return linear(o.reshape(n, -1), self.w("o_proj.weight")), (history, state)


class LatentAttention(Weights):
    def forward(self, x, cache):
        c, n = self.cfg, x.shape[0]
        start = 0 if cache is None else cache[0].shape[1]
        pos = torch.arange(start, start + n).float()
        inv = 1.0 / c.theta ** (torch.arange(0, c.rotary, 2).float() / c.rotary)
        angle = pos[:, None] * inv
        cos, sin = angle.cos(), angle.sin()
        q = rms_norm(linear(x, self.w("q_a_proj.weight")), self.w("q_a_layernorm.weight"), 1e-6)
        q = linear(q, self.w("q_b_proj.weight")).view(n, c.heads, -1).transpose(0, 1)
        q = torch.cat([q[..., : c.content], interleaved_rotary(q[..., c.content :], cos, sin)], -1)
        latent, kr = linear(x, self.w("kv_a_proj_with_mqa.weight")).split([c.kv_rank, c.rotary], -1)
        latent = rms_norm(latent, self.w("kv_a_layernorm.weight"), 1e-6)
        kv = linear(latent, self.w("kv_b_proj.weight")).view(n, c.heads, -1).transpose(0, 1)
        k, v = kv.split([c.content, c.value], -1)
        kr = interleaved_rotary(kr, cos, sin).expand(c.heads, -1, -1)
        k = torch.cat([k, kr], -1)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 1), torch.cat([cache[1], v], 1)
        scores = q @ k.mT * (c.content + c.rotary) ** -0.5
        future = torch.ones(n, k.shape[1], dtype=torch.bool).triu(start + 1)
        a = scores.masked_fill(future, float("-inf")).softmax(-1) @ v
        a = a * linear(x, self.w("g_proj.weight")).sigmoid().T[..., None]
        return linear(a.transpose(0, 1).reshape(n, -1), self.w("dense.weight")), (k, v)


class MLP(Weights):
    def forward(self, x):
        up = F.silu(linear(x, self.w("gate_proj.weight"))) * linear(x, self.w("up_proj.weight"))
        return linear(up, self.w("down_proj.weight"))


class Gate(Weights):
    def forward(self, x):
        """(logits [T, E], weights [T, k], expert ids [T, k])."""
        c, (groups, keep) = self.cfg, self.cfg.groups
        logits = linear(x, self.w("weight"))
        scores = logits.sigmoid()
        biased = scores + self.w("expert_bias").float()
        best = biased.view(len(x), groups, -1).topk(2, -1).values.sum(-1).topk(keep, -1).indices
        kept = torch.zeros(len(x), groups, dtype=torch.bool).scatter_(1, best, True)
        kept = kept.repeat_interleave(c.experts // groups, 1)
        ids = biased.masked_fill(~kept, float("-inf")).topk(c.k, -1).indices
        chosen = scores.gather(1, ids)
        return logits, chosen / (chosen.sum(-1, keepdim=True) + 1e-20) * c.scale, ids


class SparseMoe(Weights):
    def __init__(self, cfg, export, prefix):
        super().__init__(cfg, export, prefix)
        self.gate = Gate(cfg, export, prefix + "gate.")
        self.shared = MLP(cfg, export, prefix + "shared_experts.")
        self.experts = nn.ModuleList(
            MLP(cfg, export, f"{prefix}experts.{e}.") for e in range(cfg.experts)
        )

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        _, weights, ids = self.gate(x)
        out = self.shared(x)
        for e in ids.unique().tolist():
            row, slot = (ids == e).nonzero(as_tuple=True)
            out[row] += self.experts[e](x[row]) * weights[row, slot, None]
        return out.view(shape)


class DecoderLayer(Weights):
    def __init__(self, cfg, export, i):
        super().__init__(cfg, export, f"{export.prefix}layers.{i}.")
        kind = LatentAttention if cfg.is_mla(i) else KimiDeltaAttention
        self.attention = kind(cfg, export, self.prefix + "attention.")
        self.mlp = (SparseMoe if cfg.is_sparse(i) else MLP)(cfg, export, self.prefix + "mlp.")

    def forward(self, x, cache=None):
        """x [1, T, dim] and the layer's cache: (output, the cache after it)."""
        eps = self.cfg.eps
        y, cache = self.attention(rms_norm(x[0], self.w("input_layernorm.weight"), eps), cache)
        x = x + y
        return x + self.mlp(rms_norm(x, self.w("post_attention_layernorm.weight"), eps)), cache


class Decoder(nn.Module):
    def __init__(self, cfg, export, depth):
        super().__init__()
        self.cfg, self.export = cfg, export
        self.layers = nn.ModuleList(DecoderLayer(cfg, export, i) for i in range(depth))

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        rows = self.export.part(self.export.embed_name)
        x = torch.cat([rows[t : t + 1] for t in input_ids[0].tolist()]).float()[None]
        past = past_key_values or [None] * len(self.layers)
        after = []
        for layer, cache in zip(self.layers, past, strict=True):
            x, cache = layer(x, cache)
            after.append(cache if use_cache else None)
        return SimpleNamespace(last_hidden_state=x, past_key_values=after if use_cache else None)


class Ling3Reference(nn.Module):
    def __init__(self, cfg, export, depth):
        super().__init__()
        self.cfg, self.export = cfg, export
        self.model = Decoder(cfg, export, depth)

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        out = self.model(input_ids, past_key_values, use_cache)
        norm = self.export.get(f"{self.export.prefix}norm.weight")
        x = rms_norm(out.last_hidden_state[:, -1:], norm, self.cfg.eps)
        logits = linear(x, self.export.get(self.export.head_name))
        return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


def load_reference(export, overrides=None, layers=None):
    """The reference model, through the last checked layer."""
    c = Config({**export.text_config, **(overrides or {})})
    return Ling3Reference(c, export, max(layers) + 1 if layers else c.layers).eval()
