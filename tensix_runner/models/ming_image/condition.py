# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Ming-Image conditioning: prompt ids, the Bailing prefill, the Qwen2 connector and projections.

The prompt follows the upstream processor: a fixed system turn with thinking off, one HUMAN turn
and the ASSISTANT prefix, then the generation block `<gen_image>`, 256 patch tokens and
`</gen_image>`. The patch rows take the learned query tokens instead of embeddings. Two outputs
condition the DiT: the connector's view of the 256 final query rows (proj_in, a bidirectional
Qwen2, proj_out) and the prompt rows of hidden states 5, 12 and the final norm, concatenated,
RMS-normed and projected (proj_directvlm).
"""

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from ... import generate, ops
from ..z_image.bundle import PackedSwiGLU
from .mllm import Bailing, padded

SYSTEM = "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off"
USER, ASSISTANT = "<role>HUMAN</role>", "<role>ASSISTANT</role>"
QUERY_ROWS = 256


def template(prompt, eos="<|role_end|>"):
    return f"{SYSTEM}{eos}{USER}{prompt}{eos}{ASSISTANT}"


@dataclass(frozen=True)
class Prompt:
    """Token ids, their (t = h, w) positions and the query rows of one request."""

    ids: list
    text_rows: int
    t_positions: list
    w_positions: list

    @property
    def image_rows(self):
        return self.text_rows + 1, self.text_rows + 1 + QUERY_ROWS


def layout(text_ids, patch, start, end):
    """Append the generation block and compute upstream's t-scaled video RoPE positions.

    Text and `<gen_image>` take positions 0..L. Each patch j of the single 1 x 256 query row
    has t = h = L + 1 and w = L + 1 + j - 127; `</gen_image>` continues at L + 2.
    """
    count = len(text_ids)
    ids = [*text_ids, start, *[patch] * QUERY_ROWS, end]
    first = count + 1
    t = [*range(first), *[first] * QUERY_ROWS, first + 1]
    w = [*range(first), *(first + j - (QUERY_ROWS - 1) // 2 for j in range(QUERY_ROWS)), first + 1]
    return Prompt(ids, count, t, w)


class Connector:
    """Bidirectional Qwen2 over the 256 projected query rows, then its final norm."""

    def __init__(self, device, component):
        import ttnn

        c = component.config
        self.device, self.dim = device, c["hidden_size"]
        self.heads, self.kv = c["num_attention_heads"], c["num_key_value_heads"]
        self.head_dim, self.eps = self.dim // self.heads, float(c["rms_norm_eps"])
        self.sdpa = ops.sdpa_config(device)

        def table(name):
            return ttnn.as_tensor(
                component.rotary[name].to(torch.bfloat16).reshape(1, 1, QUERY_ROWS, -1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.cos, self.sin = table("cos"), table("sin")
        self.layers = []
        for i in range(c["num_hidden_layers"]):
            p = f"model.layers.{i}."
            proj = [p + f"self_attn.{x}_proj" for x in "qkv"]
            bias = torch.cat([component.get(n + ".bias") for n in proj])
            mlp = [p + f"mlp.{x}_proj.weight" for x in ("gate", "up", "down")]
            self.layers.append(
                {
                    "qkv": component.fused(device, [n + ".weight" for n in proj]),
                    "bias": ttnn.as_tensor(
                        bias.reshape(1, 1, 1, -1),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    ),
                    "o": component.matrix(device, p + "self_attn.o_proj.weight"),
                    "mlp": PackedSwiGLU(component, device, mlp),
                    "in": ops.norm_weight(device, component.get(p + "input_layernorm.weight")),
                    "post": ops.norm_weight(
                        device, component.get(p + "post_attention_layernorm.weight")
                    ),
                }
            )
        self.norm = ops.norm_weight(device, component.get("model.norm.weight"))

    def layer(self, i, x):
        import ttnn

        w = self.layers[i]
        h = ops.rms_norm(x, w["in"], self.eps)
        qkv = ttnn.add(ops.linear(h, w["qkv"]), w["bias"])
        q, k, v = ops.split_qkv(qkv, self.heads, self.kv)
        q = ttnn.experimental.rotary_embedding_hf(q, self.cos, self.sin, is_decode_mode=False)
        k = ttnn.experimental.rotary_embedding_hf(k, self.cos, self.sin, is_decode_mode=False)
        out = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            scale=self.head_dim**-0.5,
            program_config=self.sdpa,
            compute_kernel_config=ops.compute_config(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        x = ttnn.add(x, ops.linear(ops.join_heads(out), w["o"]))
        return ttnn.add(x, w["mlp"](ops.rms_norm(x, w["post"], self.eps)))

    def __call__(self, x):
        for i in range(len(self.layers)):
            x = self.layer(i, x)
        return ops.rms_norm(x, self.norm, self.eps)


class _Linear:
    def __init__(self, device, component, name):
        import ttnn

        self.weight = component.matrix(device, name + ".weight")
        self.bias = component.row(device, name + ".bias", ttnn.bfloat16)

    def __call__(self, x):
        import ttnn

        return ttnn.linear(
            x,
            self.weight,
            bias=self.bias,
            compute_kernel_config=ops.compute_config(matmul=True, device=x.device()),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )


class Projections:
    """proj_in, proj_out, proj_directvlm and the learned query tokens."""

    def __init__(self, device, component):
        import ttnn

        self.device = device
        self.layers = component.config["selected_hidden_states_layers"]
        self.proj_in = _Linear(device, component, "proj_in")
        self.proj_out = _Linear(device, component, "proj_out")
        self.direct_norm = ops.norm_weight(device, component.get("proj_directvlm.0.weight"))
        self.direct = _Linear(device, component, "proj_directvlm.1")
        self.queries = ttnn.as_tensor(
            component.get("query_tokens").reshape(1, 1, QUERY_ROWS, -1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def directvlm(self, states, rows):
        """RMSNorm (eps 1e-5) and project the concatenated selected states of the prompt rows.

        Rows past the prompt are zeroed, as the zero-masked DiT padding expects.
        """
        import ttnn

        n = padded(rows)
        cut = [ttnn.slice(s, [0, 0, 0, 0], [1, 1, n, s.shape[-1]]) for s in states]
        joined = ttnn.concat(cut, dim=3)
        out = self.direct(ops.rms_norm(joined, self.direct_norm, 1e-5))
        mask = torch.zeros(1, 1, n, 1)
        mask[..., :rows, :] = 1
        mask = ttnn.as_tensor(
            mask,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return ttnn.multiply(out, mask)


class Conditioning:
    """Prompt to the DiT's two conditions: 256 caption rows and the projected prompt rows."""

    def __init__(self, bundle, device, *, mllm_layers=None, connector=True):
        self.bundle, self.device = bundle, device
        c = bundle.mllm.config
        self.patch, self.start, self.end = (
            c["image_patch_token"],
            c["image_start_token"],
            c["image_end_token"],
        )
        self.tokenizer = generate.tokenizer(SimpleNamespace(root=bundle.tokenizer))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.mllm = Bailing(device, bundle.mllm, layers=mllm_layers)
        self.projections = Projections(device, bundle.condition)
        self.connector = Connector(device, bundle.connector) if connector else None

    def prompt(self, prompt):
        ids = self.tokenizer.encode(template(prompt), add_special_tokens=False).ids
        limit = self.bundle.max_text_positions
        if not 1 <= len(ids) <= limit:
            raise ValueError(f"templated prompt has {len(ids)} positions, limit {limit}")
        if any(not 0 <= i < self.mllm.cfg.vocab for i in ids):
            raise ValueError("tokenizer produced an id outside the vocabulary")
        return layout(ids, self.patch, self.start, self.end)

    def embed(self, request):
        """Embedded rows with the learned query tokens in the patch rows."""
        import ttnn

        a, b = request.image_rows
        n = padded(len(request.ids))
        text = self.mllm.embed(request.ids[:a])
        tail = self.mllm.embed(request.ids[b:])

        def rows(t, count):
            return ttnn.to_layout(
                ttnn.slice(t, [0, 0, 0, 0], [1, 1, count, t.shape[-1]]), ttnn.ROW_MAJOR_LAYOUT
            )

        parts = [rows(text, a), ttnn.to_layout(self.projections.queries, ttnn.ROW_MAJOR_LAYOUT)]
        parts.append(rows(tail, len(request.ids) - b))
        if n > len(request.ids):
            parts.append(
                ttnn.zeros(
                    (1, 1, n - len(request.ids), self.mllm.cfg.dim),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device,
                )
            )
        return ttnn.to_layout(ttnn.concat(parts, dim=2), ttnn.TILE_LAYOUT)

    def __call__(self, prompt):
        """Return (caption [1,1,256,cap], direct [1,1,padded(L),dim], prompt rows L)."""
        import ttnn

        request = self.prompt(prompt) if isinstance(prompt, str) else prompt
        x = self.embed(request)
        selected = self.projections.layers
        keep = {i for i in selected if i < self.mllm.cfg.layers}
        final, kept = self.mllm.forward(
            x,
            (request.t_positions, request.w_positions),
            len(request.ids),
            request.image_rows,
            keep,
        )
        states = [final if i == self.mllm.cfg.layers else kept[i] for i in selected]
        direct = self.projections.directvlm(states, request.text_rows)
        a, b = request.image_rows
        queries = ttnn.slice(final, [0, 0, a, 0], [1, 1, b, final.shape[-1]])
        caption = self.projections.proj_out(self.connector(self.projections.proj_in(queries)))
        return caption, direct, request.text_rows
