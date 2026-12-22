# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare the streaming device graph to a full-sequence PyTorch forward on synthetic exports."""

import json
import math
import sys
from contextlib import closing
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from tensix_runner import cli, models, ops
from tensix_runner.bfp import bfp
from tensix_runner.export import Export, ExportError
from tensix_runner.models import inkling2_loop as ink
from tensix_runner.models import inkling_ops

# Four blocks with one sliding and one global layer each. The two middle blocks repeat.
H, HEADS, KV, D, REL = 32, 4, 2, 32, 16
E, TOP_K, I, RANK = 32, 2, 32, 32
WINDOW, VOCAB = 4, 50
TIE = 0.01  # router scores this close may change places on the device; ttsim shows up to 0.0035
CONFIG = {
    "model_type": "inkling2_loop_text",
    "hidden_size": H,
    "num_hidden_layers": 8,
    "num_attention_heads": HEADS,
    "num_key_value_heads": KV,
    "head_dim": D,
    "vocab_size": 64,
    "unpadded_vocab_size": VOCAB,
    "eos_token_id": 49,
    "d_rel": REL,
    "rel_extent": WINDOW,
    "sliding_window_size": WINDOW,
    "local_layer_ids": [0, 2, 4, 6],
    "n_layers_per_attn_res_block": 2,
    "qk_l2_clip_threshold": 2.0,
    "rel_l2_clip_threshold": 1.0,
    "log_scaling_n_floor": 2,
    "log_scaling_alpha": 0.4,
    "n_routed_experts": E,
    "num_experts_per_tok": TOP_K,
    "intermediate_size": I,
    "route_scale": 2.0,
    "mlp_gate_softcap": 1.1,
    "mlp_up_softcap": 1.5,
    "final_logit_softcapping": 2.5,
    "loop_config": {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": RANK},
}


def _grid(x, bits):
    """Quantize [in, out] along output columns, including the final partial block."""
    return bfp(F.pad(x, (0, -x.size(-1) % 16)), bits)[..., : x.size(-1)]


def _export(path, variant, *, clear_routes=False):
    """Keep the original tensors for the reference, separate from the loader. clear_routes spaces
    the routers' biases so that the device's rounding cannot turn a near tie into another expert."""
    rng = torch.Generator().manual_seed(137)
    layer_queries = variant in ("tess", "varloop")
    manifest = {"format": f"{variant}-upload-grid-v1", "files": []}

    def rand(*shape, scale=0.12):
        return torch.randn(shape, generator=rng) * scale

    def norm(*shape):
        return 1.0 + rand(*(shape or (H,)))

    def save(name, tensors):
        meta = {}
        for key, value in tensors.items():
            if "experts." in key:
                # Experts are already [expert, in, out]. Attention and the head are [out, in].
                bits = 3 if key.endswith("gate_up") else 7
                value = _grid(value, bits)
                fmt = "bfloat4_b" if bits == 3 else "bfloat8_b"
            elif (
                key == "unembed.weight"
                or (key.startswith("attn.") and key.endswith(".weight") and "sconv" not in key)
                or (layer_queries and key.endswith("weight_proj"))
            ):
                value = _grid(value.T, 7).T
                fmt = "bfloat8_b"
            elif key.startswith(("attn_res.", "middle_cycle_")) or key in (
                "attn_q",
                "mlp_q",
                "mlp.gate.bias",
            ):
                fmt = "fp32"
            else:
                fmt = "bf16"
            tensors[key] = (value if fmt == "fp32" else value.bfloat16()).contiguous()
            meta[key] = {"precision": fmt, "shape": list(value.shape)}
        save_file(tensors, path / name)
        manifest["files"].append({"path": name, "tensors": meta})
        return {key: value.float() for key, value in tensors.items()}

    top = {
        "embed.weight": rand(VOCAB if layer_queries else 64, H),
        "embed_norm.weight": norm(),
        "norm.weight": norm(),
        "unembed.weight": rand(VOCAB, H, scale=0.3),
        "attn_res.output_query": rand(H, scale=0.7),
        "middle_cycle_cross_pass_queries": rand(8, H, scale=0.7),
        "middle_cycle_cross_pass_kv_queries": rand(8, H, scale=0.7),
    }
    layers = []
    for i in range(8):
        layer = {
            "attn.wq_du.weight": rand(HEADS * D, H),
            "attn.wk_dv.weight": rand(KV * D, H),
            "attn.wv_dv.weight": rand(KV * D, H),
            "attn.wo_ud.weight": rand(H, HEADS * D),
            "attn.wr_du.weight": rand(HEADS * REL, H),
            "attn.gate_attn.weight": rand(HEADS * D, H),
            "attn.attn_sink_proj.weight": rand(HEADS, H),
            "attn.q_l2_clip.scale": norm(HEADS, D),
            "attn.rel_l2_clip.scale": norm(HEADS, REL),
            "attn.rel_logits_proj.proj": rand(REL, WINDOW, scale=0.5),
            "attn_sconv.weight": rand(H, 1, 4, scale=0.4),
            "mlp_norm.weight": norm(),
            "mlp_sconv.weight": rand(H, 1, 4, scale=0.4),
            "mlp.gate.weight": rand(E, H),
            "mlp.gate.bias": rand(E),
            "mlp.experts.gate_up": rand(E, H, 2 * I),
            "mlp.experts.down": rand(E, I, H),
        }
        if clear_routes:
            layer["mlp.gate.bias"] = 0.5 * torch.randperm(E, generator=rng).float()
        if i % 2 == 0:
            layer["attn_norm.weight"] = norm()
            for role in ("k", "v"):
                layer[f"attn.{role}_sconv.weight"] = rand(KV * D, 1, 4, scale=0.4)
        else:
            for role in ("q", "k", "v"):
                layer[f"{role}_input_norm.weight"] = norm()
            for role in ("k", "v"):
                layer[f"attn.{role}_sconv.static_w"] = rand(4, KV * D)
                layer[f"attn.{role}_sconv.weight_proj"] = rand(KV * 4, H)
        if 2 <= i < 6:
            for role in ("attn", "k", "v", "mlp"):
                prefix = f"controllers.{role}."
                layer[prefix + "down_weight"] = rand(RANK, 2 * H)
                for gate in ("forget", "gain"):
                    layer[prefix + gate + "_weight"] = rand(H, RANK)
        if i:
            query = rand(3, H, scale=0.7) if i % 2 else rand(H, scale=0.7)
            if layer_queries:
                layer["attn_q"] = query
            else:
                top[f"attn_res.attn_queries.{i - 1}"] = query
        if layer_queries:
            layer["mlp_q"] = rand(H, scale=0.7)
        else:
            top[f"attn_res.mlp_queries.{i}"] = rand(H, scale=0.7)
        layers.append(save(f"layers-{i:02}.safetensors", layer))
    top = save("top.safetensors", top)
    cfg = dict(CONFIG)
    if variant == "varloop":
        cfg["loop_config"] = dict(CONFIG["loop_config"], is_varloop=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": "inkling2_loop", "text_config": cfg})
    )
    (path / "export.json").write_text(json.dumps(manifest))
    return top, layers


def _rms(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def _mix(query, states):
    bank = _rms(torch.stack(states, dim=1))
    weights = (query.reshape(-1, H) @ bank.mT / math.sqrt(H)).softmax(-1)
    return (weights @ bank).unbind(1)


def _conv(x, taps):
    # Direct depthwise convolution, with the residual added after convolution.
    y = F.conv1d(F.pad(x.T, (3, 0)), taps, groups=x.size(-1)).T
    return (x + y) / math.sqrt(5)


def _clip(x, threshold):
    factor = threshold / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-6)
    return x * factor.clamp_max(1)


def _attention(w, qx, kx, vx, local):
    length = len(qx)
    pos = torch.arange(length)
    dist = pos[:, None] - pos
    scale = 1 if local else (1 + 0.4 * ((pos + 1) / 2).clamp_min(1).log())[:, None, None]

    def kv(role, x):
        z = F.linear(x, w[f"attn.w{role}_dv.weight"])
        name = f"attn.{role}_sconv."
        if local:
            out = _conv(z, w[name + "weight"])
        else:
            # Lag zero is the current input for a dynamic convolution.
            windows = F.pad(z, (0, 0, 3, 0)).unfold(0, 4, 1).flip(-1)
            taps = F.linear(x, w[name + "weight_proj"]).reshape(length, KV, 4)
            taps = taps.repeat_interleave(D, dim=1) + w[name + "static_w"].T
            out = (z + (windows * taps).sum(-1)) / 3
        return out.view(length, KV, D)

    k, v = _clip(kv("k", kx), 2), _rms(kv("v", vx))
    q = F.linear(qx, w["attn.wq_du.weight"]).view(length, HEADS, D)
    q = _clip(q * w["attn.q_l2_clip.scale"], 2) * scale
    rel = F.linear(qx, w["attn.wr_du.weight"]).view(length, HEADS, REL)
    rel = _clip(rel * w["attn.rel_l2_clip.scale"], 1) * scale
    bias = rel @ w["attn.rel_logits_proj.proj"]
    bias = bias.gather(-1, dist.clamp(0, WINDOW - 1)[:, None].expand(-1, HEADS, -1))
    qk = torch.einsum("thd,shd->ths", q, k.repeat_interleave(HEADS // KV, 1))
    logits = qk / math.sqrt(D) + bias.masked_fill(dist[:, None] >= WINDOW, 0)
    masked = (dist < 0) | (local & (dist >= WINDOW))
    sink = F.linear(qx, w["attn.attn_sink_proj.weight"])
    logits = torch.cat([logits.masked_fill(masked[:, None], -torch.inf), sink[..., None]], -1)
    probs = logits.softmax(-1)[..., :-1]
    values = torch.einsum("ths,shd->thd", probs, v.repeat_interleave(HEADS // KV, 1))
    gate = F.linear(qx, w["attn.gate_attn.weight"]).sigmoid()
    out = F.linear(values.flatten(1) * gate, w["attn.wo_ud.weight"])
    return _conv(out, w["attn_sconv.weight"]), (k, v)


def _experts(w, x, routed=None):
    """routed: the device's (experts, weights) [tokens, k]. The experts are used here if each is
    within TIE of the best k, and the weights must be those of these experts."""
    scores = F.linear(x, w["mlp.gate.weight"]).sigmoid()
    ranked = scores + w["mlp.gate.bias"]
    ids = ranked.argsort(-1, descending=True)[:, :TOP_K]
    if routed is not None:
        chosen, given = routed
        assert all(len(set(row)) == TOP_K for row in chosen.tolist())
        gap = ranked.gather(-1, ids).amin(-1) - ranked.gather(-1, chosen).amin(-1)
        assert gap.max() <= TIE, f"an expert ranks {gap.max():.4f} below the chosen k"
        ids = chosen
    weights = F.normalize(scores.gather(-1, ids), p=1, dim=-1)
    if routed is not None:
        off = (given - weights).abs().max()
        assert off <= TIE, f"a routing weight is off by {off:.4f}"
    selected = w["mlp.experts.gate_up"][ids]
    # The exports store each expert's up columns before its gate columns.
    up, gate = torch.einsum("th,tkhi->tki", x, selected).chunk(2, -1)
    activation = gate.sigmoid() * (1.1 * (gate / 1.1).tanh()) * (1.5 * (up / 1.5).tanh())
    result = torch.einsum("tk,tki,tkih->th", weights, activation, w["mlp.experts.down"][ids])
    return _conv(2 * result, w["mlp_sconv.weight"])


def _reference(weights, ids, passes=3, routes=None):
    """Run whole sequences with a causal mask, without cache slots or streaming histories.
    routes: the device's experts and weights for each block visit in order, checked and used."""
    top, layers = weights
    cache = {}
    visits = iter(routes) if routes is not None else None

    def block(i, x, bank, step=0, previous=None):
        w = layers[i]
        local = i % 2 == 0
        if previous is not None:
            start = (i - 2) * 2
            q, m = top["middle_cycle_cross_pass_queries"][start : start + 2]
            k, v = top["middle_cycle_cross_pass_kv_queries"][start : start + 2]
            messages = _mix(torch.stack([q, k, v, m]), previous)

        def project(role, h, norm):
            if previous is not None:
                msg = messages[("attn", "k", "v", "mlp").index(role)]
                prefix = f"controllers.{role}."
                pair = torch.cat([_rms(h), _rms(msg)], dim=-1)
                down = F.linear(pair, w[prefix + "down_weight"])
                forget = F.linear(down, w[prefix + "forget_weight"]).tanh()
                gain = F.linear(down, w[prefix + "gain_weight"]).tanh()
                h = (1 - forget) * h + gain * msg
            return _rms(h) * w[norm + ".weight"]

        if i:
            query = w.get("attn_q", top.get(f"attn_res.attn_queries.{i - 1}"))
            h = _mix(query, [*bank, x])
        else:
            h = (x,)
        if local:
            h = [project(r, h[0], "attn_norm") for r in ("attn", "k", "v")]
        else:
            h = [
                project("attn" if r == "q" else r, a, r + "_input_norm")
                for a, r in zip(h, "qkv", strict=True)
            ]
        attn, cache[i, step] = _attention(w, *h, local)
        if i % 2 == 0:
            bank.append(x)
            x = attn
        else:
            x = x + attn
        query = w.get("mlp_q", top.get(f"attn_res.mlp_queries.{i}"))
        (h,) = _mix(query, [*bank, x])
        routed = next(visits) if visits is not None else None
        return x + _experts(w, project("mlp", h, "mlp_norm"), routed)

    bank = []
    x = _rms(top["embed.weight"][ids]) * top["embed_norm.weight"]
    for i in (0, 1):
        x = block(i, x, bank)
    entry, prefix, previous = x, bank, None
    for p in range(passes):
        x, bank = entry, list(prefix)
        for i in range(2, 6):
            x = block(i, x, bank, p, previous)
        previous = (bank[-1], x)
    for i in (6, 7):
        x = block(i, x, bank)
    (final,) = _mix(top["attn_res.output_query"], [*bank, x])
    logits = F.linear(_rms(final) * top["norm.weight"], top["unembed.weight"])
    return 2.5 * (logits / 2.5).tanh(), cache


def _reshape(x, shape, padded=None):
    if padded is not None:
        # ops.rows changes only the logical row count within a tile.
        assert x.size(-1) == shape[-1] and shape[-2] <= padded[-2]
        rows = x.reshape(-1, shape[-1])
        return F.pad(rows, (0, 0, 0, shape[-2] - len(rows))).reshape(shape)
    return x.reshape(shape)


def _update(cache, row, *, update_idxs_tensor):
    assert row.shape == (1, 1, KV, D)
    assert update_idxs_tensor.dtype == torch.int32
    cache[0, :, int(update_idxs_tensor.item())] = row[0, 0]
    return cache


def _sparse(a, b, *, sparsity, indices, is_input_b_sparse, is_input_a_sparse=False, **kw):
    assert is_input_b_sparse and sparsity.shape == (1, 1, 1, E)
    assert "nnz" not in kw
    assert indices.shape == (1, 1, 1, TOP_K) and indices.dtype == torch.uint16
    assert a.shape == (1, TOP_K if is_input_a_sparse else 1, 32, b.size(-2))
    return a @ b[:, indices.flatten().long()]


@pytest.fixture
def device_double(monkeypatch):
    """Exercise the actual loader and graph, computing TTNN primitives in float32 on CPU."""

    packed = []

    def upload(x, dtype=None, **kw):
        if dtype in ("bfp4", "bfp8"):
            assert torch.equal(x.float(), _grid(x, 3 if dtype == "bfp4" else 7))
            packed.append((dtype, tuple(x.shape)))
            return x.float().clone()
        if dtype in (torch.uint16, torch.int32, torch.uint32):
            return x.to(dtype).clone()
        return x.float().clone()

    def topk(x, k, dim, stable=False):
        values, indices = x.sort(dim=dim, descending=True, stable=stable)
        return values[..., :k], indices[..., :k].to(torch.uint16)

    def host_read(t):
        assert t.numel() == 1, "only the greedy token leaves the device"
        return t

    def identity(x, *args, **kw):
        return x

    tt = SimpleNamespace(
        DRAM_MEMORY_CONFIG="dram",
        ROW_MAJOR_LAYOUT="rm",
        TILE_LAYOUT="tile",
        BufferType=SimpleNamespace(DRAM="dram"),
        get_memory_view=lambda *_: SimpleNamespace(num_banks=8, total_bytes_free_per_bank=1 << 31),
        CoreCoord=lambda x, y: (x, y),
        CoreRange=lambda a, b: (a, b),
        CoreRangeSet=set,
        create_sharded_memory_config=SimpleNamespace,
        ShardStrategy=SimpleNamespace(HEIGHT="height"),
        ShardOrientation=SimpleNamespace(ROW_MAJOR="rm"),
        MatmulMultiCoreReuseMultiCast1DProgramConfig=SimpleNamespace,
        bfloat16=torch.float32,
        float32=torch.float32,
        bfloat4_b="bfp4",
        bfloat8_b="bfp8",
        uint16=torch.uint16,
        uint32=torch.uint32,
        int32=torch.int32,
        as_tensor=upload,
        from_torch=upload,
        to_torch=host_read,
        to_layout=identity,
        to_device=lambda x, *a, **kw: x.clone(),
        to_memory_config=identity,
        interleaved_to_sharded=identity,
        experimental=SimpleNamespace(paged_update_cache=_update),
        copy=lambda x, dst: dst.copy_(x),
        copy_host_to_device_tensor=lambda x, dst: dst.copy_(x),
        clone=torch.clone,
        zeros=lambda shape, **kw: torch.zeros(shape),
        zeros_like=torch.zeros_like,
        deallocate=lambda _: None,
        embedding=lambda ids, table, **kw: F.embedding(ids.long(), table),
        reshape=_reshape,
        slice=lambda t, lo, hi: t[tuple(map(slice, lo, hi))],
        typecast=lambda t, dtype: t.to(dtype),
        concat=torch.cat,
        transpose=torch.transpose,
        permute=torch.permute,
        expand=lambda x, shape: x.expand(shape),
        add=torch.add,
        subtract=torch.subtract,
        multiply=lambda x, y, **kw: x * y,
        div=torch.div,
        sum=torch.sum,
        max=torch.amax,
        maximum=lambda x, y: torch.maximum(x, torch.as_tensor(y)),
        sqrt=torch.sqrt,
        rsqrt=torch.rsqrt,
        reciprocal=torch.reciprocal,
        exp=torch.exp,
        log=torch.log,
        clamp=torch.clamp,
        ge=lambda x, y: torch.ge(x, y).float(),
        lt=lambda x, y: torch.lt(x, y).float(),
        where=lambda cond, x, y: torch.where(cond.bool(), x, y),
        sigmoid=torch.sigmoid,
        tanh=torch.tanh,
        softmax=lambda x, dim, **kw: x.softmax(dim),
        topk=topk,
        gather=lambda x, dim, index: x.gather(dim, index.long()),
        matmul=lambda a, b, transpose_b=False, **kw: a @ (b.mT if transpose_b else b),
        sparse_matmul=_sparse,
        argmax=torch.argmax,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(ops, "linear", lambda x, w, *args, **kw: x @ w)
    monkeypatch.setattr(ops, "compute_config", lambda *args, **kw: None)
    monkeypatch.setattr(inkling_ops.moe, "router_logits", lambda x, w, cfg: x @ w)
    monkeypatch.setattr(ink, "info", lambda _: SimpleNamespace(arch="blackhole", grid=(8, 8)))
    return SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8), packed=packed
    )


def _check_cache(model, reference, length):
    assert model.kv_caches.keys() == reference.keys() == model.conv_states.keys()
    storage = set()
    for (i, p), expected in reference.items():
        pair = model.kv_caches[i, p]
        history = model.conv_states[i, p]
        assert set(history) == {"k", "v", "attn", "mlp"}
        for buf in [*pair, *(row for hist in history.values() for row in hist)]:
            assert buf.data_ptr() not in storage
            storage.add(buf.data_ptr())
        slots = WINDOW if i % 2 == 0 else length
        positions = torch.arange(max(0, length - slots), length)
        for buf, target in zip(pair, expected, strict=True):
            torch.testing.assert_close(
                buf[0].transpose(0, 1)[positions % slots],
                target[positions],
                rtol=2e-4,
                atol=2e-4,  # five passes amplify float32 rounding to about 1e-4
            )


@pytest.mark.parametrize("variant", ["inkling", "tess"], ids=["Inkling-2-Mini", "Tess-4.5-26B-A3B"])
def test_forward_against_full_sequence(tmp_path, device_double, variant):
    weights = _export(tmp_path, variant)
    assert cli.main(["check", str(tmp_path), "--host"]) == 0
    tokens = [2, 5, 7, 10, 29, 11, 31]
    expected, cache = _reference(weights, tokens)
    with closing(Export(tmp_path)) as ex:
        model = models.load(ex, device_double, max_seq=32)
    assert len(model.layers) == 8 and len(model.kv_caches) == 16
    assert device_double.packed.count(("bfp4", (1, E, H, 2 * I))) == 8
    assert device_double.packed.count(("bfp8", (1, E, I, H))) == 8
    assert device_double.packed.count(("bfp8", (H, VOCAB))) == 1
    top, layers = weights
    assert torch.equal(model.head.T, top["unembed.weight"])
    for i, w in enumerate(layers):
        layer = model.layers[i]
        assert torch.equal(layer.q.T, w["attn.wq_du.weight"])
        assert torch.equal(layer.experts.gate_up[0], w["mlp.experts.gate_up"])
        assert torch.equal(layer.experts.down[0], w["mlp.experts.down"])
    rows = [
        model._step(*model._inputs(token, p), logits=True).flatten()
        for p, token in enumerate(tokens)
    ]
    got = torch.stack(rows)
    pcc = [
        torch.corrcoef(torch.stack([a.double(), b.double()]))[0, 1].item()
        for a, b in zip(got, expected, strict=True)
    ]
    assert all(score > 0.9999 for score in pcc), pcc
    torch.testing.assert_close(got, expected, rtol=2e-4, atol=2e-5)
    _check_cache(model, cache, len(tokens))
    for p in (1, 2):
        assert not torch.equal(model.kv_caches[2, p - 1][0], model.kv_caches[2, p][0])

    # Reuse the loaded weights after a longer request. Decode across a sliding-window wrap.
    prefix = 3
    ids = [model.prefill(tokens[:prefix])]
    ids.extend(model.decode(tokens[p], p) for p in range(prefix, len(tokens)))
    assert ids == expected.argmax(-1)[prefix - 1 :].tolist()
    assert ids[-1] == model.prefill(tokens)
    _check_cache(model, cache, len(tokens))


@pytest.mark.parametrize("variant", ["inkling", "tess"])
def test_full_sequence_oracle_matches_transformers(tmp_path, variant):
    """Cross-check the independent reference against the upstream causal LM where available."""
    hf = pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    cfg = hf.Inkling2LoopTextConfig(
        **CONFIG,
        swa_num_attention_heads=HEADS,
        swa_num_key_value_heads=KV,
        swa_head_dim=D,
        layer_types=["hybrid_sliding", "hybrid"] * 4,
    )
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(120)
        ref = hf.Inkling2LoopForCausalLM(cfg).eval()

    top, layers = _export(tmp_path, variant)
    q_mlp = top["middle_cycle_cross_pass_queries"].view(4, 2, H)
    kv = top["middle_cycle_cross_pass_kv_queries"].view(4, 2, H)
    params = {
        "model.embed_tokens.weight": F.pad(
            top["embed.weight"], (0, 0, 0, 64 - len(top["embed.weight"]))
        ),
        "model.embed_tokens.embed_norm.weight": top["embed_norm.weight"],
        "model.norm.weight": top["norm.weight"],
        "model.final_input.query": top["attn_res.output_query"],
        "model.message_input.query": torch.cat((q_mlp[:, :1], kv, q_mlp[:, 1:]), 1),
        "lm_head.weight": top["unembed.weight"],
    }
    # Keys of the native Transformers modules, independent of the runner's projection names.
    names = {
        "self_attn.q_proj.linear.weight": "attn.wq_du.weight",
        "self_attn.q_proj.norm.scale": "attn.q_l2_clip.scale",
        "self_attn.k_proj.linear.weight": "attn.wk_dv.weight",
        "self_attn.v_proj.linear.weight": "attn.wv_dv.weight",
        "self_attn.o_proj.gate_proj.weight": "attn.gate_attn.weight",
        "self_attn.o_proj.linear.weight": "attn.wo_ud.weight",
        "self_attn.sink_proj.weight": "attn.attn_sink_proj.weight",
        "self_attn.relative_position_bias.proj": "attn.rel_logits_proj.proj",
        "self_attn.relative_position_bias.linear.weight": "attn.wr_du.weight",
        "self_attn.relative_position_bias.norm.scale": "attn.rel_l2_clip.scale",
        "mlp.gate.weight": "mlp.gate.weight",
        "mlp.gate.e_score_correction_bias": "mlp.gate.bias",
        "post_attention_layernorm.weight": "mlp_norm.weight",
        "post_attention_convolution.conv1d.weight": "attn_sconv.weight",
        "post_mlp_convolution.conv1d.weight": "mlp_sconv.weight",
        "input_layernorm.weight": "attn_norm.weight",
    }
    for role in "qkv":
        names[f"{role}_input_layernorm.weight"] = f"{role}_input_norm.weight"
    for role in "kv":
        names.update(
            {
                f"self_attn.{role}_proj.sconv.conv1d.weight": f"attn.{role}_sconv.weight",
                f"self_attn.{role}_proj.sconv.static_weight": f"attn.{role}_sconv.static_w",
                f"self_attn.{role}_proj.sconv.weight_proj.weight": f"attn.{role}_sconv.weight_proj",
            }
        )
    for role in ("q", "k", "v", "mlp"):
        prefix = "controllers." + ("attn" if role == "q" else role)
        names.update(
            {
                f"{role}_message_gate.down_proj.weight": f"{prefix}.down_weight",
                f"{role}_message_gate.forget_gate_proj.weight": f"{prefix}.forget_weight",
                f"{role}_message_gate.message_gate_proj.weight": f"{prefix}.gain_weight",
            }
        )
    for i, layer in enumerate(layers):
        prefix = f"model.layers.{i}."
        params.update({prefix + k: layer[v] for k, v in names.items() if v in layer})
        if i:
            params[prefix + "attention_input.query"] = layer.get(
                "attn_q", top.get(f"attn_res.attn_queries.{i - 1}")
            )
        params[prefix + "mlp_input.query"] = layer.get(
            "mlp_q", top.get(f"attn_res.mlp_queries.{i}")
        )
        # Transformers puts the gate rows first, the exports the up columns.
        up, gate = layer["mlp.experts.gate_up"].mT.chunk(2, 1)
        params[prefix + "mlp.experts.gate_up_proj"] = torch.cat((gate, up), 1)
        params[prefix + "mlp.experts.down_proj"] = layer["mlp.experts.down"].mT
    ref.load_state_dict(params, strict=True)
    ids = [2, 5, 7, 10, 29, 11, 31]
    expected, _ = _reference((top, layers), ids)
    with torch.no_grad():
        actual = ref(torch.tensor([ids]), use_cache=False).logits[0]
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))


@pytest.mark.device
@pytest.mark.parametrize("variant", ["inkling", "tess"])
def test_device_matches_full_sequence(tmp_path, device, variant):
    """The graph on Blackhole: the logits of a stream of single-token steps."""
    ttnn = pytest.importorskip("ttnn")
    if device.arch() != ttnn.device.Arch.BLACKHOLE:
        pytest.skip("inkling2_loop runs on Blackhole only")
    weights = _export(tmp_path, variant, clear_routes=True)
    tokens = [2, 5, 7, 10, 29, 11, 31]
    expected, _ = _reference(weights, tokens)
    with closing(Export(tmp_path)) as ex:
        model = models.load(ex, device, max_seq=32)
    got = torch.stack(
        [
            ttnn.to_torch(model._step(*model._inputs(token, p), logits=True)).flatten()[:VOCAB]
            for p, token in enumerate(tokens)
        ]
    )
    pcc = [
        torch.corrcoef(torch.stack([a.double(), b.double()]))[0, 1].item()
        for a, b in zip(got, expected, strict=True)
    ]
    assert min(pcc) >= 0.99, pcc


@pytest.mark.device
def test_device_routes_follow_the_scores(tmp_path, device, monkeypatch):
    """Experts picked by the input, not by spaced biases: each choice is within TIE of the best
    k, and the logits match a reference that uses the same experts."""
    ttnn = pytest.importorskip("ttnn")
    if device.arch() != ttnn.device.Arch.BLACKHOLE:
        pytest.skip("inkling2_loop runs on Blackhole only")
    weights = _export(tmp_path, "inkling")
    tokens = [2, 5, 7, 10, 29, 11, 31]
    route, picked = inkling_ops.moe.route, []

    def record(*args):
        ids, w = route(*args)
        host = [ttnn.to_torch(t).flatten()[:TOP_K] for t in (ids, w)]
        picked.append((host[0].long(), host[1].float()))
        return ids, w

    monkeypatch.setattr(inkling_ops.moe, "route", record)
    with closing(Export(tmp_path)) as ex:
        model = models.load(ex, device, max_seq=32)
    picked.clear()
    got = torch.stack(
        [
            ttnn.to_torch(model._step(*model._inputs(token, p), logits=True)).flatten()[:VOCAB]
            for p, token in enumerate(tokens)
        ]
    )
    # Four layers run once and four run three times: 16 routed visits a token.
    ids, given = (
        torch.stack(rows).view(len(tokens), 16, TOP_K).transpose(0, 1)
        for rows in zip(*picked, strict=True)
    )
    varied = [len({tuple(sorted(row)) for row in visit.tolist()}) > 1 for visit in ids]
    assert sum(varied) >= 12, "the biases alone pick the experts"
    expected, _ = _reference(weights, tokens, routes=zip(ids, given, strict=True))
    pcc = [
        torch.corrcoef(torch.stack([a.double(), b.double()]))[0, 1].item()
        for a, b in zip(got, expected, strict=True)
    ]
    assert min(pcc) >= 0.99, pcc


def test_routes_far_from_the_ranking_fail(tmp_path):
    """The check above refuses the experts just below the best k and those of a missing bias."""
    weights = _export(tmp_path, "inkling")
    x = torch.randn(7, H, generator=torch.Generator().manual_seed(3))
    w = weights[1][0]
    scores = F.linear(x, w["mlp.gate.weight"]).sigmoid()
    order = (scores + w["mlp.gate.bias"]).argsort(-1, descending=True)
    best = order[:, :TOP_K]
    given = F.normalize(scores.gather(-1, best), p=1, dim=-1)
    assert torch.equal(_experts(w, x, (best, given)), _experts(w, x))
    for wrong in (order[:, TOP_K : 2 * TOP_K], scores.argsort(-1, descending=True)[:, :TOP_K]):
        with pytest.raises(AssertionError, match="below the chosen k"):
            _experts(w, x, (wrong, given))
    with pytest.raises(AssertionError, match="routing weight"):
        _experts(w, x, (best, given.flip(-1)))


@pytest.mark.parametrize("position", [0, 31, 32, 46, 63])
def test_block_attention_merges_sink_and_masks_tail(device_double, position):
    """The running softmax combines a sink and two blocks, even if the last is fully masked."""
    gen = torch.Generator().manual_seed(5)
    q = torch.randn(1, 1, HEADS, D, generator=gen)
    k, v = torch.randn(2, 1, 1, KV, D, generator=gen)
    keys, values = torch.randn(2, 1, KV, 64, D, generator=gen)
    rel = torch.randn(1, 1, HEADS, WINDOW, generator=gen)
    sink = torch.tensor([-5.0, 0.0, 3.0, 30.0]).reshape(1, 1, 1, HEADS)
    pos = torch.tensor([position], dtype=torch.int32)
    blocks = []
    for offset in (0, 32):
        slots = torch.arange(offset, offset + 32).float().reshape(1, 1, 1, 32)
        inputs = inkling_ops.distances(pos.float(), pos.float(), slots, WINDOW, HEADS, None)
        blocks.append((offset, inputs))
    scale = torch.tensor([1.2])
    got = inkling_ops.attend(
        q, k, v, rel, sink, (keys, values), (pos, blocks, scale), object(), None
    )
    torch.testing.assert_close(keys[0, :, position], k[0, 0])
    torch.testing.assert_close(values[0, :, position], v[0, 0])

    def visible(buf):
        return buf[0, :, : position + 1].repeat_interleave(HEADS // KV, dim=0)

    logits = (q[0, 0, :, None] @ visible(keys).mT).squeeze(1) / math.sqrt(D)
    width = min(WINDOW, position + 1)
    logits[:, -width:] += rel[0, 0, :, :width].flip(-1)
    weights = torch.cat((logits * scale, sink.reshape(HEADS, 1)), -1).softmax(-1)
    expected = weights[:, None, :-1] @ visible(values)
    torch.testing.assert_close(got.flatten(), expected.flatten(), rtol=1e-5, atol=1e-6)


def test_trace_replays_one_update_per_token(tmp_path, monkeypatch, device_double):
    """Replay the captured step with its original input buffers, including its state writes."""
    import ttnn

    weights = _export(tmp_path, "tess")
    tokens = [3, 7, 4, 23, 14, 8]
    expected, cache = _reference(weights, tokens)
    with closing(Export(tmp_path)) as ex:
        model = models.load(ex, device_double, max_seq=32, trace=True)

    step = model._step
    events = []
    captured = {}

    def begin(dev, **kw):
        assert not captured
        events.append("begin")
        return 3

    def end(dev, tid, **kw):
        assert tid == 3 and captured
        events.append("end")

    def no_host(*a, **kw):
        pytest.fail("host transfer during captured step")

    def graph(*args, **kw):
        with monkeypatch.context() as guard:
            for op in (
                "from_torch",
                "as_tensor",
                "to_torch",
                "to_device",
                "copy_host_to_device_tensor",
            ):
                guard.setattr(ttnn, op, no_host)
            return step(*args, **kw)

    def record(*args, **kw):
        if not events or events[-1] != "begin":
            return step(*args, **kw)
        result = graph(*args, **kw)
        captured.update(args=args, kw=kw, output=result)
        return result

    def replay(dev, tid, **kw):
        assert tid == 3
        events.append("execute")
        captured["output"].copy_(graph(*captured["args"], **captured["kw"]))

    def release(dev, tid):
        assert tid == 3
        events.append("release")
        captured.clear()

    monkeypatch.setattr(model, "_step", record)
    ttnn.begin_trace_capture = begin
    ttnn.end_trace_capture = end
    ttnn.execute_trace = replay
    ttnn.release_trace = release
    assert model.prefill(tokens[:2]) == int(expected[1].argmax())
    ids = [model.decode(tokens[p], p) for p in range(2, len(tokens))]
    assert ids == expected.argmax(-1)[2:].tolist()
    _check_cache(model, cache, len(tokens))
    assert events == ["begin", "end"] + ["execute"] * 4
    fresh = [19, 3, 2]
    logits, fresh_cache = _reference(weights, fresh)
    assert model.prefill(fresh) == int(logits[-1].argmax())
    assert events[-1] == "release" and not captured
    _check_cache(model, fresh_cache, len(fresh))


@pytest.mark.parametrize("passes", [1, 5])
def test_varloop_extremes_share_weights_and_keep_separate_cache(tmp_path, device_double, passes):
    weights = _export(tmp_path, "varloop")
    with closing(Export(tmp_path)) as ex:
        model = models.load(ex, device_double, max_seq=32, passes=passes)
    tokens = [9, 23, 19]
    logits, cache = _reference(weights, tokens, passes)
    assert len(model.layers) == 8
    assert len(model.kv_caches) == 4 + 4 * passes
    assert model.prefill(tokens[:-1]) == int(logits[-2].argmax())
    assert model.decode(tokens[-1], 2) == int(logits[-1].argmax())
    _check_cache(model, cache, len(tokens))


@pytest.mark.parametrize("start,end", [(0, 4), (1, 6), (2, 5), (2, 2), (2, 10)])
def test_invalid_loop_range_fails_before_allocation(start, end):
    loop = dict(CONFIG["loop_config"], core_start=start, core_end=end)
    with pytest.raises(ExportError, match="recurrent layer range"):
        ink.Inkling2Config(dict(CONFIG, loop_config=loop))


def test_trace_capture_failure_releases_trace_and_requires_new_prompt(tmp_path, device_double):
    import ttnn

    weights = _export(tmp_path, "inkling")
    with closing(Export(tmp_path)) as ex:
        model = models.load(ex, device_double, max_seq=3, trace=True)
    with pytest.raises(ValueError, match="prompt length"):
        model.prefill([0, 1, 2, 3])
    tokens = [2, 9]
    model.prefill(tokens)
    with pytest.raises(ValueError, match="position"):
        model.decode(7, 1)
    with pytest.raises(ValueError, match="vocabulary"):
        model.decode(VOCAB, 2)

    real_argmax = ttnn.argmax
    events = []

    def fail(*args, **kw):
        raise RuntimeError("argmax capture failed")

    def begin(dev, **kw):
        ttnn.argmax = fail
        return 7

    ttnn.begin_trace_capture = begin
    ttnn.end_trace_capture = lambda dev, tid, **kw: events.append(("end", tid))
    ttnn.release_trace = lambda dev, tid: events.append(("release", tid))
    with pytest.raises(RuntimeError, match="argmax capture failed"):
        model.decode(7, 2)
    assert events == [("end", 7), ("release", 7)]
    assert model._trace is model._trace_in is model._trace_out is None
    model.release_trace()
    assert events.count(("release", 7)) == 1
    with pytest.raises(ValueError, match="position"):
        model.decode(7, 2)
    ttnn.argmax = real_argmax
    assert model.prefill(tokens) == int(_reference(weights, tokens)[0][-1].argmax())
