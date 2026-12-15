# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Z-Image-Turbo's batch-one Qwen3 caption encoder."""

from pathlib import Path
from types import SimpleNamespace

import torch

from ... import generate, ops
from ...rope import HfRope
from ..qwen3 import Config, Qwen3, Qwen3Layer
from .bundle import TILE, PackedSwiGLU, read_tokenizer_config


def _tokenizer(assets):
    tokenizer = generate.tokenizer(assets)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def prompt_ids(tokenizer_root, prompt, *, limit=512, tokenizer=None, tokenizer_config=None):
    """Render one user turn with the bundle's Qwen2 tokenizer and thinking enabled."""
    root = Path(tokenizer_root)
    if tokenizer is None:
        tokenizer = _tokenizer(SimpleNamespace(root=root))
    if tokenizer_config is None:
        tokenizer_config = read_tokenizer_config(root)
    rendered = generate.render_chat_template(
        tokenizer_config["chat_template"],
        [{"role": "user", "content": prompt}],
        thinking=True,
        bos_token=tokenizer_config.get("bos_token") or "",
        eos_token=tokenizer_config.get("eos_token") or "",
    )
    ids = tokenizer.encode(rendered, add_special_tokens=True).ids
    if not 1 <= len(ids) <= limit:
        raise ValueError(f"templated prompt has {len(ids)} positions, limit {limit}")
    return ids


class _CaptionRope(HfRope):
    def __init__(self, device, tables):
        import ttnn

        self.device = device
        self.max_seq, self.head_dim = tables["cos"].shape

        def upload(table):
            return ttnn.as_tensor(
                table.to(torch.bfloat16).reshape(1, 1, self.max_seq, self.head_dim),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.cos_tile, self.sin_tile = upload(tables["cos"]), upload(tables["sin"])


class _CaptionLayer(Qwen3Layer):
    def __init__(self, model, i):
        component, device = model.export, model.device
        self.model, self.i = model, i
        self.kv = None
        prefix = f"model.layers.{i}."
        qkv = [f"{prefix}self_attn.{proj}_proj.weight" for proj in "qkv"]
        out = f"{prefix}self_attn.o_proj.weight"
        self.qkv_fmt, self.o_fmt = component.formats[qkv[0]], component.formats[out]
        self.wqkv = component.fused_qkv(device, qkv)
        self.wo = component.matrix(device, out)
        self.attn_norm = ops.norm_weight(device, component.get(prefix + "input_layernorm.weight"))
        self.mlp_norm = ops.norm_weight(
            device, component.get(prefix + "post_attention_layernorm.weight")
        )
        self.q_norm = ops.norm_weight(device, component.get(prefix + "self_attn.q_norm.weight"))
        self.k_norm = ops.norm_weight(device, component.get(prefix + "self_attn.k_norm.weight"))
        mlp = [f"{prefix}mlp.{proj}_proj.weight" for proj in ("gate", "up", "down")]
        self.mlp = PackedSwiGLU(component, device, mlp)


def _load_embedding(component, device):
    import ttnn

    return ttnn.as_tensor(
        component.get("model.embed_tokens.weight"),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class CaptionEncoder(Qwen3):
    """Cache-free caption prefill through the penultimate Qwen3 residual."""

    _layer_type = _CaptionLayer
    _embedding_only = True

    def __init__(self, bundle, device, max_seq=None, trace=False, *, kernels=False):
        if trace or kernels:
            raise NotImplementedError("Z-Image-Turbo requires trace=false and kernels=false")
        if max_seq is not None and (type(max_seq) is not int or max_seq <= 0 or max_seq % TILE):
            raise ValueError("max_seq must be a positive multiple of 32")
        self.bundle = bundle
        self.tokenizer = _tokenizer(SimpleNamespace(root=bundle.tokenizer))
        component = bundle.text_encoder
        depth = component.config["num_hidden_layers"]
        self._load(
            component,
            device,
            max_seq=bundle.max_text_positions,
            layers=range(depth - 1),
            head=False,
            trace=False,
            config=Config(component.config),
        )
        self.embedding = _load_embedding(component, device)

    def _load_rope(self, inv, *, amplitude=None):
        return _CaptionRope(self.device, self.export.rotary)

    def prompt_ids(self, prompt):
        tokens = prompt_ids(
            self.bundle.tokenizer,
            prompt,
            limit=self.max_seq,
            tokenizer=self.tokenizer,
            tokenizer_config=self.bundle.tokenizer_config,
        )
        if any(not 0 <= token < self.cfg.vocab for token in tokens):
            raise ValueError("caption tokenizer produced an id outside the text vocabulary")
        return tokens

    def encode_caption(self, prompt):
        """Return the valid caption rows as a [1,L,hidden] tensor on the device."""
        import ttnn

        tokens = self.prompt_ids(prompt)
        ids = self.ids(tokens)
        try:
            embedded = self.embed(ids)
        finally:
            ttnn.deallocate(ids)
        rows = self.prefill_layers(embedded)
        return ttnn.reshape(rows, (1, len(tokens), self.cfg.dim), (1, rows.shape[-2], self.cfg.dim))
