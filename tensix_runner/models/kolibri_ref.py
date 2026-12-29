# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Plain PyTorch FP32 reference for Kolibri-1.1 (Bienenelfe-1.1).

Built strictly from the verified facts in FACTS.md (audited from
maker/code, Aleph-Alpha/aleph-alpha-inference commit 31f8bd1252cec06eaf9354b73063b371b80e6e1d):
- Sandwich norm: 4 RMSNorms per layer (offset 0.0), post_attn_norm and post_ffn_norm before residual add.
- Sliding layers: per-head q_norm and k_norm before NeoX split-half RoPE (theta=10000), sliding window
  0 <= q - k < sliding_window (513), attention scale head_dim ** -0.5.
- Indexed layers: NoPE, optional KV sharing via kv_source_layers (borrowers omit k_proj, v_proj, k_norm),
  two-stage index attention with block-mean compressed keys on KV head 0 scored by the first
  index_num_heads query heads using (1 / (index_num_heads * sqrt(head_dim))) * sum_h relu(q_h . k),
  dense causal attention when context length <= index_topk + index_num_local_tokens + index_num_sink_tokens,
  and selected + local + sink union above that threshold.
- MoE layers: sigmoid_logit_add routing (top-k on float32 logits + expert_bias with lowest-id ties,
  weights = unbiased sigmoid(logits), optional renormalization), routed scale 1.0, plus one ungated
  shared SwiGLU expert at weight 1.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

SPARSE_LAYER_TYPES = ("indexed_attention", "full_attention")
MODEL_TYPES = ("kolibri1_1", "bienenelfe1_1")


@dataclass(frozen=True)
class KolibriRefConfig:
    """Architecture configuration for the FP32 reference (supports small synthetic and full configs)."""

    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int
    layer_types: tuple[str, ...]
    kv_source_layers: tuple[int, ...]
    index_layers: tuple[int, ...]
    mlp_only_layers: tuple[int, ...]
    mlp_only_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool = False
    index_topk: int = 2048
    index_pool_size: int = 16384
    index_compression: int = 16
    index_num_local_tokens: int = 128
    index_num_sink_tokens: int = 8
    index_num_heads: int | None = None
    tie_word_embeddings: bool = False
    kv_cache_qat: bool = True

    def __post_init__(self) -> None:
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be a positive even integer, got {self.head_dim}")
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(self.layer_types)} entries, expected {self.num_hidden_layers}"
            )
        if len(self.kv_source_layers) != self.num_hidden_layers:
            raise ValueError(
                f"kv_source_layers has {len(self.kv_source_layers)} entries, "
                f"expected {self.num_hidden_layers}"
            )
        for i, src in enumerate(self.kv_source_layers):
            if not 0 <= src <= i:
                raise ValueError(f"kv_source_layers[{i}]={src} out of range [0, {i}]")
            if self.kv_source_layers[src] != src:
                raise ValueError(f"kv_source_layers[{i}]={src} points to a non-owning layer")
            if src != i and not (self.is_sparse(i) and self.is_sparse(src)):
                raise ValueError(f"KV sharing ({i} -> {src}) is only valid between sparse layers")
        sparse = [i for i in range(self.num_hidden_layers) if self.is_sparse(i)]
        if sparse and (
            not self.index_layers
            or tuple(sorted(set(self.index_layers))) != self.index_layers
            or not set(self.index_layers) <= set(sparse)
            or self.index_layers[0] != sparse[0]
        ):
            raise ValueError(
                f"index_layers {self.index_layers} must be ascending sparse layers "
                f"starting at first sparse layer {sparse[0]}"
            )
        idx_heads = self.routing_heads
        if idx_heads != self.num_attention_heads // self.num_key_value_heads:
            raise ValueError(
                f"index_num_heads ({idx_heads}) must equal "
                f"num_attention_heads // num_key_value_heads "
                f"({self.num_attention_heads // self.num_key_value_heads})"
            )
        if self.index_compression <= 0 or self.index_pool_size % self.index_compression != 0:
            raise ValueError(
                f"index_pool_size ({self.index_pool_size}) must be divisible by "
                f"index_compression ({self.index_compression})"
            )
        if self.sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive, got {self.sliding_window}")

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> KolibriRefConfig:
        mt = cfg.get("model_type")
        if mt is not None and mt not in MODEL_TYPES:
            raise ValueError(f"expected model_type in {MODEL_TYPES}, got {mt!r}")
        heads = int(cfg["num_attention_heads"])
        kv_heads = int(cfg["num_key_value_heads"])
        return cls(
            vocab_size=int(cfg["vocab_size"]),
            hidden_size=int(cfg["hidden_size"]),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            head_dim=int(cfg["head_dim"]),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(cfg.get("rope_theta", 10000.0)),
            sliding_window=int(cfg.get("sliding_window", 513)),
            layer_types=tuple(cfg["layer_types"]),
            kv_source_layers=tuple(int(x) for x in cfg["kv_source_layers"]),
            index_layers=tuple(int(x) for x in cfg.get("index_layers", ())),
            mlp_only_layers=tuple(int(x) for x in cfg.get("mlp_only_layers", ())),
            mlp_only_intermediate_size=int(cfg.get("mlp_only_intermediate_size", 0)),
            num_experts=int(cfg.get("num_experts", 0)),
            num_experts_per_tok=int(cfg.get("num_experts_per_tok", 0)),
            moe_intermediate_size=int(cfg.get("moe_intermediate_size", 0)),
            shared_expert_intermediate_size=int(cfg.get("shared_expert_intermediate_size", 0)),
            norm_topk_prob=bool(cfg.get("norm_topk_prob", False)),
            index_topk=int(cfg.get("index_topk", 2048)),
            index_pool_size=int(cfg.get("index_pool_size", 16384)),
            index_compression=int(cfg.get("index_compression", 16)),
            index_num_local_tokens=int(cfg.get("index_num_local_tokens", 128)),
            index_num_sink_tokens=int(cfg.get("index_num_sink_tokens", 8)),
            index_num_heads=(
                int(cfg["index_num_heads"])
                if cfg.get("index_num_heads") is not None
                else heads // kv_heads
            ),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            kv_cache_qat=bool(cfg.get("kv_cache_qat", True)),
        )

    @property
    def routing_heads(self) -> int:
        if self.index_num_heads is not None:
            return self.index_num_heads
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def dense_limit(self) -> int:
        """Causal context length up to which indexed layers run dense causal attention."""
        return self.index_topk + self.index_num_local_tokens + self.index_num_sink_tokens

    def is_sparse(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] in SPARSE_LAYER_TYPES

    def is_dense_mlp(self, layer_idx: int) -> bool:
        return layer_idx in self.mlp_only_layers

    def kv_source(self, layer_idx: int) -> int:
        return self.kv_source_layers[layer_idx]

    def index_source(self, layer_idx: int) -> int:
        """Indexer layer whose candidate pool sparse layer `layer_idx` reads."""
        if not self.is_sparse(layer_idx):
            raise ValueError(f"layer {layer_idx} is not a sparse layer")
        src = None
        for idx in self.index_layers:
            if idx <= layer_idx:
                src = idx
            else:
                break
        if src is None:
            raise ValueError(
                f"sparse layer {layer_idx} has no preceding indexer in {self.index_layers}"
            )
        return src


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Standard RMSNorm with weight offset 0.0 in float32."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * inv_rms * weight.float()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """NeoX / Hugging Face split-half rotation: (-x2, x1)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def rope_cos_sin(
    positions: torch.Tensor, head_dim: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute float32 RoPE (cos, sin) tables of shape [T, head_dim] for positions [T]."""
    inv_freq = 1.0 / (
        theta
        ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
    )
    angles = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
    emb = torch.cat((angles, angles), dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply NeoX RoPE to x of shape [T, H, D] with cos/sin of shape [T, D]."""
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


def sigmoid_logit_add_route(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    norm_topk_prob: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bienenelfe-1.1 `sigmoid_logit_add` routing in float32.

    Selects top-k experts by `logits + bias` (ties broken to lowest expert id), and weights each
    picked expert by unbiased `sigmoid(logits)`. If `norm_topk_prob` is True, divides by
    `sum + 1e-20`.
    """
    lg = logits.float()
    scores = lg + bias.float().unsqueeze(0)
    # Stable descending argsort matches torch.topk / Triton tie_break_left=True (lower id wins ties).
    topk_ids = torch.argsort(-scores, dim=-1, stable=True)[:, :topk]
    topk_weights = torch.sigmoid(lg.gather(1, topk_ids))
    if norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    return topk_ids, topk_weights


def nvfp4_fake_quantize(x: torch.Tensor) -> torch.Tensor:
    """Round to NVFP4 and back: E2M1 values with one E4M3 scale per 16 consecutive values of the last
    dimension, ties to even. The model was trained with its sparse layers' keys and values, and the
    index's queries, keys and block means, rounded like this."""
    blocks = x.float().unflatten(-1, (-1, 16))
    scale = (blocks.abs().amax(-1, keepdim=True) / 6).clamp(2**-9, 448)
    scale = scale.to(torch.float8_e4m3fn).float()
    scaled = blocks / scale
    size = scaled.abs().clamp(max=6)
    step = torch.where(size < 2, 0.5, torch.where(size < 4, 1.0, 2.0))
    rounded = torch.round(size / step) * step
    return (rounded.copysign(scaled) * scale).flatten(-2).to(x.dtype)


def index_score(q_route: torch.Tensor, keys: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Index score for one query's routing heads [H_idx, D] against keys [M, D].

    Formula from routing_scan_mma.py:17,29,179-191:
        score[m] = (1 / (H_idx * sqrt(head_dim))) * sum_{h=0..H_idx-1} relu(q_route[h] . keys[m])
    """
    dots = torch.matmul(q_route.float(), keys.float().transpose(0, 1))
    scale = (head_dim**-0.5) / q_route.shape[0]
    return torch.relu(dots).sum(dim=0) * scale


class KolibriRefDenseMLP(nn.Module):
    """Plain SwiGLU MLP (layers in mlp_only_layers, or the ungated shared expert)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class KolibriRefSparseMoE(nn.Module):
    """Sigmoid-logit-add MoE with one ungated shared expert at unit weight."""

    def __init__(self, cfg: KolibriRefConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.expert_bias = nn.Parameter(torch.zeros(cfg.num_experts, dtype=torch.float32))
        self.shared_experts = KolibriRefDenseMLP(
            cfg.hidden_size, cfg.shared_expert_intermediate_size
        )
        self.experts = nn.ModuleList(
            [
                KolibriRefDenseMLP(cfg.hidden_size, cfg.moe_intermediate_size)
                for _ in range(cfg.num_experts)
            ]
        )

    def forward(
        self, x: torch.Tensor, *, return_routing: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.gate(x)
        topk_ids, topk_weights = sigmoid_logit_add_route(
            logits, self.expert_bias, self.cfg.num_experts_per_tok, self.cfg.norm_topk_prob
        )
        out = self.shared_experts(x)
        routed = torch.zeros_like(out)
        for t in range(x.shape[0]):
            xt = x[t : t + 1]
            for s in range(self.cfg.num_experts_per_tok):
                eid = int(topk_ids[t, s].item())
                w = topk_weights[t, s]
                routed[t : t + 1] = routed[t : t + 1] + w * self.experts[eid](xt)
        y = out + routed
        if return_routing:
            return y, topk_ids, topk_weights
        return y


class KolibriRefAttention(nn.Module):
    """Attention block for both sliding_attention and indexed_attention layers."""

    def __init__(self, cfg: KolibriRefConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.is_sparse = cfg.is_sparse(layer_idx)
        self.kv_source = cfg.kv_source(layer_idx)
        self.owns_kv = self.kv_source == layer_idx
        self.is_indexer = self.is_sparse and (layer_idx in cfg.index_layers)
        self.index_source = cfg.index_source(layer_idx) if self.is_sparse else None
        self.scale = cfg.head_dim**-0.5

        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, q_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, cfg.hidden_size, bias=False)
        self.q_norm_weight = nn.Parameter(torch.ones(cfg.head_dim, dtype=torch.float32))
        if self.owns_kv:
            self.k_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False)
            self.k_norm_weight = nn.Parameter(torch.ones(cfg.head_dim, dtype=torch.float32))
        else:
            self.k_proj = None
            self.v_proj = None
            self.register_parameter("k_norm_weight", None)

    def _attend_positions(
        self,
        q_t: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """GQA scaled dot-product attention for one query [H, D] over selected KV positions."""
        c = self.cfg
        group = c.num_attention_heads // c.num_key_value_heads
        k_sel = k_all.index_select(0, indices).repeat_interleave(group, dim=1)  # [U, H, D]
        v_sel = v_all.index_select(0, indices).repeat_interleave(group, dim=1)  # [U, H, D]
        scores = torch.einsum("hd,uhd->hu", q_t, k_sel) * self.scale
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("hu,uhd->hd", probs, v_sel)

    def _build_stage1_pool(
        self, q_route: torch.Tensor, k_all: torch.Tensor, hi: int
    ) -> torch.Tensor:
        """Stage-1 candidate pool for an indexer layer at causal context length `hi`."""
        c = self.cfg
        device = q_route.device
        if hi <= c.index_pool_size:
            return torch.arange(hi, device=device, dtype=torch.long)
        comp = c.index_compression
        num_blocks = hi // comp
        # Complete blocks strictly below hi: [num_blocks, D] arithmetic mean on KV head 0.
        k_blocks = k_all[: num_blocks * comp, 0, :].reshape(num_blocks, comp, c.head_dim)
        summaries = k_blocks.mean(dim=1)
        if c.kv_cache_qat:
            summaries = nvfp4_fake_quantize(summaries)
        block_scores = index_score(q_route, summaries, c.head_dim)
        keep_blocks = min(c.index_pool_size // comp, num_blocks)
        chosen = torch.argsort(-block_scores, stable=True)[:keep_blocks]
        chosen, _ = torch.sort(chosen)
        offsets = torch.arange(comp, device=device, dtype=torch.long)
        return (chosen.unsqueeze(1) * comp + offsets.unsqueeze(0)).reshape(-1)

    def _select_stage2_route(
        self,
        q_route: torch.Tensor,
        k_all: torch.Tensor,
        pool: torch.Tensor,
        hi: int,
    ) -> tuple[torch.Tensor, bool]:
        """Stage-2 token selection returning (route_indices, used_sparse)."""
        c = self.cfg
        device = q_route.device
        if hi <= c.dense_limit:
            return torch.arange(hi, device=device, dtype=torch.long), False
        sinks = c.index_num_sink_tokens
        local = c.index_num_local_tokens
        mid_mask = (pool >= sinks) & (pool < hi - local)
        mid = pool[mid_mask]
        if mid.numel() > 0:
            scores = index_score(q_route, k_all.index_select(0, mid)[:, 0, :], c.head_dim)
            take = min(c.index_topk, mid.numel())
            picked = mid.index_select(0, torch.argsort(-scores, stable=True)[:take])
        else:
            picked = torch.empty(0, device=device, dtype=torch.long)
        local_ids = torch.arange(hi - local, hi, device=device, dtype=torch.long)
        sink_ids = torch.arange(0, sinks, device=device, dtype=torch.long)
        return torch.cat((picked, local_ids, sink_ids), dim=0), True

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
        index_pools: dict[int, list[torch.Tensor]],
        *,
        route_log: dict[int, list[dict[str, Any]]] | None = None,
    ) -> torch.Tensor:
        c = self.cfg
        T = x.shape[0]
        q = self.q_proj(x).reshape(T, c.num_attention_heads, c.head_dim)
        q = rms_norm(q, self.q_norm_weight, c.rms_norm_eps)

        if self.owns_kv:
            k = self.k_proj(x).reshape(T, c.num_key_value_heads, c.head_dim)
            v = self.v_proj(x).reshape(T, c.num_key_value_heads, c.head_dim)
            k = rms_norm(k, self.k_norm_weight, c.rms_norm_eps)
            if not self.is_sparse:
                cos, sin = rope_cos_sin(positions, c.head_dim, c.rope_theta)
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)
            elif c.kv_cache_qat:
                k, v = nvfp4_fake_quantize(k), nvfp4_fake_quantize(v)
            if self.layer_idx in kv_cache:
                prev_k, prev_v = kv_cache[self.layer_idx]
                k_all = torch.cat((prev_k, k), dim=0)
                v_all = torch.cat((prev_v, v), dim=0)
            else:
                k_all, v_all = k, v
            kv_cache[self.layer_idx] = (k_all, v_all)
        else:
            if self.kv_source not in kv_cache:
                raise RuntimeError(
                    f"layer {self.layer_idx} borrows KV from layer {self.kv_source}, "
                    "which is missing from kv_cache"
                )
            k_all, v_all = kv_cache[self.kv_source]

        out_heads = torch.empty(
            (T, c.num_attention_heads, c.head_dim), device=x.device, dtype=torch.float32
        )

        if not self.is_sparse:
            # Sliding-window causal attention: max(0, pos - (W - 1)) <= k <= pos.
            win = c.sliding_window
            for t in range(T):
                pos = int(positions[t].item())
                start = max(0, pos - (win - 1))
                idx = torch.arange(start, pos + 1, device=x.device, dtype=torch.long)
                out_heads[t] = self._attend_positions(q[t], k_all, v_all, idx)
        else:
            q_route = q[:, : c.routing_heads]
            if c.kv_cache_qat:
                q_route = nvfp4_fake_quantize(q_route)
            if self.is_indexer:
                pools: list[torch.Tensor] = []
                for t in range(T):
                    hi = int(positions[t].item()) + 1
                    pools.append(self._build_stage1_pool(q_route[t], k_all, hi))
                index_pools[self.layer_idx] = pools
            else:
                if self.index_source not in index_pools:
                    raise RuntimeError(
                        f"reindexer layer {self.layer_idx} expects pool from indexer layer "
                        f"{self.index_source}"
                    )
                pools = index_pools[self.index_source]

            records = [] if route_log is not None else None
            for t in range(T):
                hi = int(positions[t].item()) + 1
                route, used_sparse = self._select_stage2_route(q_route[t], k_all, pools[t], hi)
                out_heads[t] = self._attend_positions(q[t], k_all, v_all, route)
                if records is not None:
                    records.append(
                        {
                            "pos": hi - 1,
                            "hi": hi,
                            "used_sparse": used_sparse,
                            "pool": pools[t].detach().clone(),
                            "route": route.detach().clone(),
                        }
                    )
            if route_log is not None:
                route_log[self.layer_idx] = records

        return self.o_proj(out_heads.reshape(T, c.num_attention_heads * c.head_dim))


class KolibriRefLayer(nn.Module):
    """Sandwich-norm decoder layer: 4 RMSNorms, sliding or indexed attention, dense or MoE MLP."""

    def __init__(self, cfg: KolibriRefConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.input_layernorm_weight = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.float32))
        self.post_attn_norm_weight = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.float32))
        self.post_attention_layernorm_weight = nn.Parameter(
            torch.ones(cfg.hidden_size, dtype=torch.float32)
        )
        self.post_ffn_norm_weight = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.float32))
        self.self_attn = KolibriRefAttention(cfg, layer_idx)
        if cfg.is_dense_mlp(layer_idx):
            self.mlp: nn.Module = KolibriRefDenseMLP(
                cfg.hidden_size, cfg.mlp_only_intermediate_size
            )
        else:
            self.mlp = KolibriRefSparseMoE(cfg)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
        index_pools: dict[int, list[torch.Tensor]],
        *,
        route_log: dict[int, list[dict[str, Any]]] | None = None,
        routing_out: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        eps = self.cfg.rms_norm_eps
        h = rms_norm(x, self.input_layernorm_weight, eps)
        h_attn = self.self_attn(h, positions, kv_cache, index_pools, route_log=route_log)
        mid = x + rms_norm(h_attn, self.post_attn_norm_weight, eps)

        h2 = rms_norm(mid, self.post_attention_layernorm_weight, eps)
        if isinstance(self.mlp, KolibriRefSparseMoE) and routing_out is not None:
            h_mlp, ids, weights = self.mlp(h2, return_routing=True)
            routing_out[self.layer_idx] = (ids, weights)
        else:
            h_mlp = self.mlp(h2)
        return mid + rms_norm(h_mlp, self.post_ffn_norm_weight, eps)

    @classmethod
    def from_export(cls, export: Any, cfg: KolibriRefConfig, layer_idx: int) -> KolibriRefLayer:
        """Load one decoder layer into FP32 from a tensix-runner Export (shard by shard)."""
        layer = cls(cfg, layer_idx)
        lp = f"{export.prefix}layers.{layer_idx}."

        def get_f32(name: str) -> torch.Tensor:
            return export.get(name).float()

        with torch.no_grad():
            layer.input_layernorm_weight.copy_(get_f32(f"{lp}input_layernorm.weight"))
            layer.post_attn_norm_weight.copy_(get_f32(f"{lp}post_attn_norm.weight"))
            layer.post_attention_layernorm_weight.copy_(
                get_f32(f"{lp}post_attention_layernorm.weight")
            )
            layer.post_ffn_norm_weight.copy_(get_f32(f"{lp}post_ffn_norm.weight"))

            layer.self_attn.q_proj.weight.copy_(get_f32(f"{lp}self_attn.q_proj.weight"))
            layer.self_attn.o_proj.weight.copy_(get_f32(f"{lp}self_attn.o_proj.weight"))
            layer.self_attn.q_norm_weight.copy_(get_f32(f"{lp}self_attn.q_norm.weight"))
            if layer.self_attn.owns_kv:
                layer.self_attn.k_proj.weight.copy_(get_f32(f"{lp}self_attn.k_proj.weight"))
                layer.self_attn.v_proj.weight.copy_(get_f32(f"{lp}self_attn.v_proj.weight"))
                layer.self_attn.k_norm_weight.copy_(get_f32(f"{lp}self_attn.k_norm.weight"))

            if cfg.is_dense_mlp(layer_idx):
                layer.mlp.gate_proj.weight.copy_(get_f32(f"{lp}mlp.gate_proj.weight"))
                layer.mlp.up_proj.weight.copy_(get_f32(f"{lp}mlp.up_proj.weight"))
                layer.mlp.down_proj.weight.copy_(get_f32(f"{lp}mlp.down_proj.weight"))
            else:
                layer.mlp.gate.weight.copy_(get_f32(f"{lp}mlp.gate.weight"))
                layer.mlp.expert_bias.copy_(get_f32(f"{lp}moe.router.expert_bias"))
                layer.mlp.shared_experts.gate_proj.weight.copy_(
                    get_f32(f"{lp}mlp.shared_experts.gate_proj.weight")
                )
                layer.mlp.shared_experts.up_proj.weight.copy_(
                    get_f32(f"{lp}mlp.shared_experts.up_proj.weight")
                )
                layer.mlp.shared_experts.down_proj.weight.copy_(
                    get_f32(f"{lp}mlp.shared_experts.down_proj.weight")
                )
                for e in range(cfg.num_experts):
                    ep = f"{lp}mlp.experts.{e}."
                    layer.mlp.experts[e].gate_proj.weight.copy_(get_f32(f"{ep}gate_proj.weight"))
                    layer.mlp.experts[e].up_proj.weight.copy_(get_f32(f"{ep}up_proj.weight"))
                    layer.mlp.experts[e].down_proj.weight.copy_(get_f32(f"{ep}down_proj.weight"))
        return layer


class KolibriRefModel(nn.Module):
    """Whole-model FP32 reference for Kolibri-1.1 / Bienenelfe-1.1."""

    def __init__(
        self,
        cfg: KolibriRefConfig,
        *,
        layer_ids: list[int] | tuple[int, ...] | None = None,
        include_head: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_ids = (
            tuple(range(cfg.num_hidden_layers)) if layer_ids is None else tuple(layer_ids)
        )
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleDict({str(i): KolibriRefLayer(cfg, i) for i in self.layer_ids})
        self.norm_weight = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.float32))
        self.lm_head = (
            nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False) if include_head else None
        )
        if self.lm_head is not None and cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        start_pos: int = 0,
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_layer_outputs: bool = False,
        return_routes: bool = False,
        return_routing: bool = False,
    ) -> dict[str, Any]:
        """Run forward pass on 1-D token ids [T].

        Returns a dict containing:
          - `hidden`: final post-norm hidden states [T, H]
          - `logits`: [T, vocab] if lm_head is present else None
          - `kv_cache`: updated dict mapping KV-owning layer idx -> (K, V) [L, kv_heads, D]
          - `layer_outputs`: dict[layer_idx -> [T, H]] if return_layer_outputs=True
          - `routes`: dict[sparse_layer_idx -> list[route info]] if return_routes=True
          - `routing`: dict[moe_layer_idx -> (ids, weights)] if return_routing=True
        """
        if input_ids.ndim != 1:
            raise ValueError(f"expected 1-D input_ids [T], got shape {tuple(input_ids.shape)}")
        x = self.embed_tokens(input_ids).float()
        T = input_ids.shape[0]
        positions = torch.arange(
            start_pos, start_pos + T, device=input_ids.device, dtype=torch.long
        )
        cache = {} if kv_cache is None else kv_cache
        index_pools: dict[int, list[torch.Tensor]] = {}
        layer_outputs: dict[int, torch.Tensor] | None = {} if return_layer_outputs else None
        route_log: dict[int, list[dict[str, Any]]] | None = {} if return_routes else None
        routing_out: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = (
            {} if return_routing else None
        )

        for i in self.layer_ids:
            x = self.layers[str(i)](
                x,
                positions,
                cache,
                index_pools,
                route_log=route_log,
                routing_out=routing_out,
            )
            if layer_outputs is not None:
                layer_outputs[i] = x.detach().clone()

        hidden = rms_norm(x, self.norm_weight, self.cfg.rms_norm_eps)
        logits = self.lm_head(hidden) if self.lm_head is not None else None
        result: dict[str, Any] = {
            "hidden": hidden,
            "logits": logits,
            "kv_cache": cache,
        }
        if layer_outputs is not None:
            result["layer_outputs"] = layer_outputs
        if route_log is not None:
            result["routes"] = route_log
        if routing_out is not None:
            result["routing"] = routing_out
        return result

    @classmethod
    def from_export(
        cls,
        export: Any,
        *,
        layer_ids: list[int] | tuple[int, ...] | None = None,
        include_head: bool = True,
    ) -> KolibriRefModel:
        """Load the FP32 reference (or selected layers only) shard-by-shard from an Export."""
        cfg = KolibriRefConfig.from_dict(export.text_config)
        ids = tuple(range(cfg.num_hidden_layers)) if layer_ids is None else tuple(layer_ids)
        model = cls(cfg, layer_ids=(), include_head=include_head)
        with torch.no_grad():
            model.embed_tokens.weight.copy_(export.get(export.embed_name).float())
            model.norm_weight.copy_(export.get(f"{export.prefix}norm.weight").float())
            if include_head and not cfg.tie_word_embeddings:
                model.lm_head.weight.copy_(export.get(export.head_name).float())
        model.layer_ids = ids
        model.layers = nn.ModuleDict(
            {str(i): KolibriRefLayer.from_export(export, cfg, i) for i in ids}
        )
        return model
