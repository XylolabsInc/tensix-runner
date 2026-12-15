# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The GR-1 action flow: embodiment projections, joint MSAT attention and four Euler updates."""

import json

import torch

from .rldx_io import ACTION

MSAT = ACTION + "model."


def rope(graph, single):
    """The first 16 channels have zero phase. The other 48 rotate in adjacent pairs."""
    t = graph.tt
    # The time token follows 64 cognition rows. Its position is zero in both kinds of block.
    first = 2 if single else 1
    ids = torch.tensor([0] * 65 + list(range(first, first + 41)), dtype=torch.int32)
    phase = graph.upload(ids[:, None], t.float32) * graph.frequencies(
        2 * (torch.arange(48) // 2), 10000, 48
    )
    sign = graph.upload(torch.tensor([-1, 1] * 24), t.float32)
    return t.cos(phase), t.sin(phase) * sign


def joint_attention(graph, q, k, v, rotation):
    t = graph.tt
    cos, sin = rotation
    swap = (
        (torch.arange(48, dtype=torch.int32) ^ 1)
        .reshape(1, 1, 1, 48)
        .expand(1, 24, q.shape[-2], 48)
    )
    index = graph.upload(swap, t.uint32)

    def rotate(u):
        tail = graph.fp(u[..., 16:])
        other = t.gather(tail, 3, index)
        return t.concat([u[..., :16], graph.bf(tail * cos + other * sin)], dim=-1)

    return t.reshape(graph.attend(rotate(q), rotate(k), v), (-1, 1536))


def qkv(graph, fused, block, suffix=""):
    """Split QKV across the output width and normalize the 64 channels of each Q and K head."""
    q, k, v = (graph.heads(fused[..., i * 1536 : (i + 1) * 1536], 1, 24) for i in range(3))
    return (
        graph.norm(q, block + "q_norm" + suffix, rms=True),
        graph.norm(k, block + "k_norm" + suffix, rms=True),
        v,
    )


def gated(graph, x):
    half = x.shape[-1] // 2
    return graph.tt.silu(x[..., :half]) * x[..., half:]


def single_block(graph, x, i, rotation):
    """Advance one MSAT single-stream residual, including the attention and gated MLP."""
    block = MSAT + f"single_blocks.{i}."
    h = graph.project(graph.norm(x), block + "linear1")
    q, k, v = qkv(graph, h[..., :4608], block)
    a = joint_attention(graph, q, k, v, rotation)
    m = graph.project(gated(graph, h[..., 4608:]), block + "mlp_proj")
    return x + graph.fp(graph.project(graph.tt.concat([a, m], dim=-1), block + "linear2"))


def msat(graph, cog, sa, time, rotations):
    """Attend across both streams before combining them for the eight single-stream blocks."""
    t = graph.tt
    vl = graph.fp(cog)
    sa = graph.fp(t.concat([time, sa], dim=0))
    for i in range(4):
        block = MSAT + f"double_blocks.{i}."
        streams = []
        for tag, x in (("vl", vl), ("sa", sa)):
            vectors = graph.project(graph.norm(x), block + tag + "_qkv")
            streams.append(qkv(graph, vectors, block, "_" + tag))
        query, key, value = (t.concat(list(pair), dim=2) for pair in zip(*streams, strict=True))
        joined = joint_attention(graph, query, key, value, rotations[0])
        updated = []
        for tag, x, attn in (("vl", vl, joined[:64]), ("sa", sa, joined[64:])):
            x = x + graph.fp(graph.project(attn, block + tag + "_proj"))
            p = block + tag + "_mlp."
            h = gated(graph, graph.project(graph.norm(x), p + "w12"))
            updated.append(x + graph.fp(graph.project(h, p + "w3")))
        vl, sa = updated
    x = t.concat([graph.fp(graph.project(vl, MSAT + "vl_proj_to_sa")), sa], dim=0)
    for i in range(8):
        x = single_block(graph, x, i, rotations[1])
    shift_scale = graph.project(t.silu(time), MSAT + "proj_out_1")
    shift, scale = shift_scale[:, :1536], shift_scale[:, 1536:]
    h = graph.fp(graph.norm(x[-41:])) * (1.0 + graph.fp(scale)) + graph.fp(shift)
    return graph.project(h, MSAT + "proj_out_2")


def euler_update(graph, x, features, mask, category):
    """Decode the 40 action features and advance one of the four Euler steps."""
    h = graph.project(features, ACTION + "action_decoder.layer1", category)
    velocity = graph.project(graph.tt.relu(h), ACTION + "action_decoder.layer2", category)
    return (x + 0.25 * graph.fp(velocity)) * mask


def gr1_category(graph):
    return json.loads((graph.ex.root / "processor/embodiment_id.json").read_text())[
        "general_embodiment"
    ]


def encode_state(graph, state, category):
    """Apply the two embodiment-specific state projections to the normalized joint row."""
    hidden = graph.project(state, ACTION + "state_encoder.layer1", category)
    encoded = graph.project(graph.tt.relu(hidden), ACTION + "state_encoder.layer2", category)
    return hidden, encoded


def action_chunk(graph, cog, state, noise):
    """Use the stored draw for a replay, or sample all 40x64 noise values on the device."""
    t = graph.tt
    category = gr1_category(graph)

    def project(x, suffix):
        return graph.project(x, ACTION + suffix, category)

    h = encode_state(graph, state, category)[1]
    pos = graph.rows(ACTION + "position_embedding.weight", list(range(40)))
    mask = graph.upload(torch.arange(64) < 29, t.float32)
    if noise is None:
        x = t.randn((40, 64), device=graph.device, dtype=t.float32, layout=t.TILE_LAYOUT)
    else:
        x = graph.upload(noise.reshape(40, 64), t.float32)
    x = x * mask
    rotations = (rope(graph, False), rope(graph, True))
    state_time = graph.frequencies(torch.arange(768), 10000, 768)
    model_time = graph.frequencies(torch.arange(128), 10000, 127)
    for step in range(4):
        phase = state_time * (step / 4)
        tau = graph.bf(t.concat([t.sin(phase), t.cos(phase)], dim=-1))
        tau = t.repeat(t.reshape(tau, (1, 1536)), (40, 1))
        a = project(x, "action_encoder.W1")
        a = t.silu(project(t.concat([a, tau], dim=-1), "action_encoder.W2"))
        a = project(a, "action_encoder.W3") + pos
        tau = model_time * (step / 4)
        time = t.reshape(t.concat([t.cos(tau), t.sin(tau)], dim=-1), (1, 256))
        prefix = MSAT + "timestep_encoder.timestep_embedder.linear_"
        time = graph.project(t.silu(graph.project(time, prefix + "1")), prefix + "2")
        out = msat(graph, cog, t.concat([h, a], dim=0), time, rotations)
        x = euler_update(graph, x, out[-40:], mask, category)
    return x
