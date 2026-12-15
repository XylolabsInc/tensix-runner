# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GLM4V text checkpoint, rotary, and generation entry points."""

import json
import sys
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from conftest import write_export
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from tensix_runner import cli, generate, models, ops, pcc, serve_worker
from tensix_runner.bfp import MANTISSA_BITS, bfp, on_grid
from tensix_runner.export import Export
from tensix_runner.models import glm4v_text
from tensix_runner.models.glm4v_text import (
    DOWN,
    GATE_UP,
    NORMS,
    QKV,
    Glm4vConfig,
    Glm4vMemory,
    Glm4vRope,
    Glm4vText,
    adjacent_pair_rotation,
    legacy_qk_order,
    norm_weight,
    rms_norm,
    sample_id,
    sampling_probabilities,
)
from tensix_runner.models.qwen35 import permute_heads

PREFIX = "model.language_model."
LAYER = PREFIX + "layers.0."
TEXT = {
    "model_type": "glm4v_text",
    "hidden_size": 256,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "vocab_size": 64,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-5,
    "pad_token_id": 0,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 500000,
        "partial_rotary_factor": 0.5,
        "mrope_section": [8, 12, 12],
    },
}


def tiny_checkpoint(tmp_path, legacy=False):
    cfg = Glm4vConfig(TEXT)
    proj = (*QKV, "self_attn.o_proj", GATE_UP, DOWN)
    shapes = ((256, 256), (128, 256), (128, 256), (256, 256), (256, 256), (256, 128))
    rng = torch.Generator().manual_seed(4)

    def rand(*dims):
        return (torch.randn(*dims, generator=rng) * 0.04).bfloat16()

    tensors, formats = {}, {}
    order = legacy_qk_order(cfg)
    for name, shape in zip(proj, shapes, strict=True):
        w = rand(*shape)
        fmt = "bfp4" if legacy and name != GATE_UP else "bfp8"
        formats[name] = {"format": fmt, "online": False}
        if legacy and name in QKV[:2]:
            formats[name]["block_rows"] = "device order"
            w = permute_heads(w, cfg.head_dim, order)
        w = bfp(w.T.contiguous(), MANTISSA_BITS[fmt]).T.contiguous().bfloat16()
        if legacy and name in QKV[:2]:
            w = permute_heads(w, cfg.head_dim, torch.argsort(torch.tensor(order)))
        tensors[f"{LAYER}{name}.weight"] = w
    for name, (width, _) in zip(QKV, shapes[:3], strict=True):
        tensors[f"{LAYER}{name}.bias"] = rand(width)
    for i, name in enumerate(NORMS):
        tensors[f"{LAYER}{name}.weight"] = torch.full((256,), 0.75 + i / 8, dtype=torch.bfloat16)
    tensors[f"{PREFIX}embed_tokens.weight"] = rand(64, 256)
    tensors[f"{PREFIX}norm.weight"] = torch.ones(256, dtype=torch.bfloat16)
    tensors["lm_head.weight"] = rand(64, 256)
    root = write_export(
        tmp_path,
        tensors,
        {"0": formats},
        {"model_type": "glm4v", "text_config": TEXT, "tie_word_embeddings": False},
    )
    vocab = {"[UNK]": 0, "prompt": 1, "sampled": 2, "next": 3, "greedy": 4, "again": 5}
    Tokenizer(WordLevel(vocab, unk_token="[UNK]")).save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text("{}")
    (root / "generation_config.json").write_text(
        json.dumps({"top_k": 2, "top_p": 0.6, "temperature": 0.8})
    )
    return root, tensors


@pytest.mark.parametrize(("legacy", "layer_key"), [(False, "0"), (True, "0"), (True, "000")])
def test_native_load_packs_declared_qkv_grid_and_biases(tmp_path, monkeypatch, legacy, layer_key):
    root, tensors = tiny_checkpoint(tmp_path, legacy=legacy)
    if layer_key != "0":
        path = root / "quant4.json"
        manifest = json.loads(path.read_text())
        record = manifest["layers"].pop("0")
        manifest["layers"][layer_key] = {f"{proj}.weight": info for proj, info in record.items()}
        path.write_text(json.dumps(manifest))
    ttnn = MagicMock()
    ttnn.from_torch.side_effect = lambda x, **_: x
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)

    def pack(_, weight, fmt, **kw):
        assert on_grid(weight, fmt)
        assert kw == {"kernel": False}
        return weight

    monkeypatch.setattr(ops, "matrix", pack)
    monkeypatch.setattr(glm4v_text, "norm_weight", lambda _, w: w)
    monkeypatch.setattr(glm4v_text.Glm4vMemory, "for_load", MagicMock())
    monkeypatch.setattr(Glm4vText, "_load_rope", MagicMock())
    monkeypatch.setattr(ops, "user_grid", MagicMock())
    monkeypatch.setattr(ops, "compute_config", MagicMock())
    with closing(Export(root)) as ex:
        assert ex.model_type == "glm4v_text" and ex.prefix == PREFIX and not ex.tied
        model = models.load(ex, MagicMock(), max_seq=64)
        assert isinstance(model, Glm4vText)
        layer = model.layers[0]
        weights, biases = [], []
        for proj in QKV:
            key = f"{LAYER}{proj}"
            w, b = tensors[key + ".weight"], tensors[key + ".bias"]
            if legacy and proj in QKV[:2]:
                assert not on_grid(w, "bfp4")
                order = legacy_qk_order(model.cfg)
                w = permute_heads(w, model.cfg.head_dim, order)
                b = permute_heads(b, model.cfg.head_dim, order).flatten()
            (checked,) = ex.projection_parts(0, proj, key + ".weight")
            assert torch.equal(checked[1], w)
            weights.append(w)
            biases.append(b)
        assert torch.equal(torch.cat(weights), layer.wqkv)
        assert torch.equal(torch.cat(biases), layer.bqkv.flatten())
        assert torch.equal(layer.w_gate_up, tensors[f"{LAYER}{GATE_UP}.weight"])
        assert torch.equal(model.head, tensors["lm_head.weight"])


def test_rotary_and_reference_on_synthetic_checkpoint(tmp_path):
    pytest.importorskip("transformers")
    from transformers.models.glm4v.configuration_glm4v import Glm4vTextConfig
    from transformers.models.glm4v.modeling_glm4v import (
        Glm4vTextRotaryEmbedding,
        apply_rotary_pos_emb,
    )

    c = Glm4vConfig(TEXT)
    n = c.max_positions
    x = torch.randn(1, 2, n, c.head_dim, generator=torch.Generator().manual_seed(2))
    ids = torch.arange(n).reshape(1, 1, n).expand(3, -1, -1)
    raw = Glm4vTextRotaryEmbedding(Glm4vTextConfig.from_dict(TEXT))(x, ids)
    # Applying the reference to (1, 0) pairs exposes the effective tables in either HF layout.
    basis = torch.zeros_like(x)
    basis[..., ::2] = 1.0
    hf, _ = apply_rotary_pos_emb(basis, basis, *raw)
    cols = torch.arange(c.head_dim)
    angles = torch.outer(
        torch.arange(n).float(), c.theta ** (-(cols // 2).float() * 2 / c.rotary_dim)
    )
    angles[:, c.rotary_dim :] = 0
    cos, sin = angles.cos(), angles.sin()
    for channel, table in enumerate((cos, sin)):
        expected = hf[0, 0, :, channel : c.rotary_dim : 2].repeat_interleave(2, dim=-1)
        torch.testing.assert_close(table[:, : c.rotary_dim], expected, atol=2e-5, rtol=1e-5)
    rotated = (x.reshape(1, 2, n, -1, 32) @ adjacent_pair_rotation()[0, 0].float()).reshape_as(x)
    want, _ = apply_rotary_pos_emb(x, x, *raw)
    torch.testing.assert_close(x * cos + rotated * sin, want, atol=5e-5, rtol=1e-5)

    root, _ = tiny_checkpoint(tmp_path)
    with closing(Export(root)) as ex:
        ref = pcc.reference(ex, [1, 2, 3, 4], [0])
        assert ref[0][0].shape == ref[0][1].shape == (4, c.dim)
        assert ref[0][0].dtype == ref[0][1].dtype == torch.bfloat16
        ids, logits = pcc.greedy_reference(ex, [1, 2, 3, 4], 2)
        assert ids == [int(row.argmax()) for row in logits]
        assert all(row.shape == (c.vocab,) for row in logits)


def test_prompt_workspace_is_checked_against_live_dram(monkeypatch):
    cfg = Glm4vConfig(
        {
            **TEXT,
            "hidden_size": 4096,
            "intermediate_size": 13696,
            "num_hidden_layers": 40,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "vocab_size": 151552,
            "max_position_embeddings": 131072,
        }
    )
    geometry = Glm4vMemory(cfg, 131072, 40, True, 8, 64)
    ids = range(cfg.layers)
    ex = SimpleNamespace(
        head_format="bf16",
        formats={
            (i, proj): "bfp8" for i in ids for proj in (*QKV, "self_attn.o_proj", GATE_UP, DOWN)
        },
    )
    view = SimpleNamespace(total_bytes_free_per_bank=32_000_000_000 // geometry.banks)
    view.largest_contiguous_bytes_free_per_bank = view.total_bytes_free_per_bank
    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        SimpleNamespace(get_memory_view=lambda *_: view, BufferType=MagicMock()),
    )
    geometry.check_load(None, ex, ids)
    storage = sum(geometry.weight_buffers(ex, ids)) + sum(geometry.context_buffers(131072))
    view.total_bytes_free_per_bank -= storage
    view.largest_contiguous_bytes_free_per_bank = view.total_bytes_free_per_bank
    geometry.check_prefill(None, 131072)
    view.total_bytes_free_per_bank = 8 << 20
    geometry.check_prefill(None, 31)
    with pytest.raises(ValueError, match="prefill of 131072 positions"):
        geometry.check_prefill(None, 131072)


def _device_tile(device, data):
    import ttnn

    return ttnn.from_torch(data, device=device, layout=ttnn.TILE_LAYOUT)


@pytest.mark.device
@pytest.mark.parametrize("legacy", [False, True])
def test_device_rotary_tables(device, legacy):
    import ttnn

    c = Glm4vConfig(TEXT)
    n = 131072
    order = legacy_qk_order(c) if legacy else None
    table = Glm4vRope(device, c, n, order)
    half = c.rotary_dim // 2
    inv = 1.0 / (c.theta ** (torch.arange(half, dtype=torch.float32) / half))
    angles = torch.outer(torch.arange(n).float(), inv).repeat_interleave(2, dim=-1)
    angles = torch.nn.functional.pad(angles, (0, c.head_dim - c.rotary_dim))
    for tile, rows, want in (
        (table.cos_tile, table.cos_rows, angles.cos()),
        (table.sin_tile, table.sin_rows, angles.sin()),
    ):
        if order is not None:
            want = want[..., order]
        got = ttnn.to_torch(rows)
        assert torch.equal(ttnn.to_torch(tile).reshape_as(got), got)
        error = (got.float() - want.bfloat16().float()).abs().max().item()
        corr = pcc.pcc(got, want)
        print(f"rotary legacy={legacy}, full-context PCC={corr:.8f}, max_abs={error:.6g}")
        assert error <= 0.016
        assert corr >= 0.99999


@pytest.mark.device
def test_device_rms_norm_rounds_before_gamma(device):
    import ttnn

    rng = torch.Generator().manual_seed(17)
    x = torch.randn(1, 1, 32, 256, generator=rng).bfloat16()
    gamma = (torch.rand(256, generator=rng) + 0.5).bfloat16()
    eps = TEXT["rms_norm_eps"]
    xt = _device_tile(device, x)
    got = ttnn.to_torch(rms_norm(xt, norm_weight(device, gamma), eps))
    rounded = ttnn.to_torch(ops.rms_norm(xt, None, eps))
    assert torch.equal(got, rounded * gamma)
    fp32 = x.float()
    expected = (fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + eps)).bfloat16()
    assert pcc.pcc(got, expected * gamma) >= 0.99999
    fused = ttnn.to_torch(ops.rms_norm(xt, ops.norm_weight(device, gamma), eps))
    assert not torch.equal(fused, got)


@pytest.mark.device
def test_device_prefill_chunks_swiglu_rows(tmp_path, monkeypatch, device):
    import ttnn

    root, _ = tiny_checkpoint(tmp_path)
    x = torch.randn(96, TEXT["hidden_size"], generator=torch.Generator().manual_seed(19))
    prompt = [1] * len(x)
    with closing(Export(root)) as ex:
        model = models.load(ex, device, max_seq=len(x), head=False)
        layer = model.layers[0]
        observed = []
        linear = ops.linear

        def track(activation, weight, *args, **kwargs):
            if weight is layer.w_gate_up:
                observed.append(activation.shape[-2])
            return linear(activation, weight, *args, **kwargs)

        monkeypatch.setattr(ops, "linear", track)
        direct = ttnn.to_torch(model.check_prefill(0, pcc.to_device(device, x), prompt))
        monkeypatch.setattr(glm4v_text, "MLP_CHUNK_ROWS", 64)
        chunked = ttnn.to_torch(model.check_prefill(0, pcc.to_device(device, x), prompt))
        assert observed == [96, 64, 32]
        assert direct.shape == chunked.shape
        correlations = [
            pcc.pcc(a, b)
            for a, b in zip(direct.split(32, dim=-2), chunked.split(32, dim=-2), strict=True)
        ]
        # Wormhole ttsim accumulates matmuls in BF16. Changing the number of rows can change
        # the matmul program's reduction order. Still check each tile of rows in sequence.
        minimum = 0.9999 if ops.bf16_matmul(device) else 0.99999
        print(f"chunked SwiGLU row-tile PCCs={correlations} minimum={minimum}")
        assert min(correlations) >= minimum


@pytest.mark.device
def test_device_sampling_retains_fp32_nucleus_and_top_k_ties(device):
    import ttnn

    logits = _device_tile(device, torch.tensor([[[[0.0, 0.0]]]], dtype=torch.bfloat16))
    for top_p, want in ((0.5, [1]), (0.5001, [0, 1])):
        opts = generate.Sampling(1.0, 1, None, top_p=top_p)
        probs = sampling_probabilities(logits, opts)
        got = ttnn.to_torch(probs).flatten().nonzero().flatten().tolist()
        print(f"top_p={top_p} retained={got}")
        assert got == want

    full = torch.full((1, 1, 1, 151552), -10.0, dtype=torch.bfloat16)
    full[..., [13, 2048, 151551]] = torch.tensor([1.0, 0.5, 0.5], dtype=torch.bfloat16)
    probs = sampling_probabilities(_device_tile(device, full), generate.Sampling(1.0, 2, None))
    got = ttnn.to_torch(probs).flatten().nonzero().flatten().tolist()
    print(f"full-width top_k=2 retained={got}")
    assert got == [13, 2048, 151551]
    chosen = sample_id(probs, _device_tile(device, torch.tensor([[[[0.99]]]])))
    assert ttnn.to_torch(chosen).item() == 151551


@pytest.mark.device
def test_device_sampling_draws_reuse_program_cache(device):
    import ttnn

    device.enable_program_cache()
    model = Glm4vText.__new__(Glm4vText)
    model.device, model._rng_state = device, None
    probs = _device_tile(device, torch.tensor([[[[0.5, 0.5]]]]))

    def request(seed):
        opts = generate.Sampling(1.0, 2, seed)
        return [
            int(ttnn.to_torch(sample_id(probs, model._uniform(opts.seed_at(i)))).item())
            for i in range(4)
        ]

    request(0)
    unseeded = request(None)
    state = ttnn.to_torch(model._rng_state).item()
    count = device.num_program_cache_entries()
    seeded = request(19)
    assert request(19) == seeded
    unseeded += request(None) + request(None)
    print(
        f"sampling programs={count}/{device.num_program_cache_entries()}, seeded={seeded}, unseeded={unseeded}"
    )
    assert ttnn.to_torch(model._rng_state).item() != state
    for value, want in ((0.25, 0), (0.75, 1)):
        uniform = _device_tile(device, torch.tensor([[[[value]]]]))
        assert ttnn.to_torch(sample_id(probs, uniform)).item() == want
    assert device.num_program_cache_entries() == count


@pytest.mark.device
def test_device_sampling_composes_prefill_and_decode(tmp_path, device):
    import ttnn

    device.enable_program_cache()
    root, _ = tiny_checkpoint(tmp_path)
    prompt = [1, 2, 3]
    with closing(Export(root)) as ex:
        model = models.load(ex, device, max_seq=64)

        def request(seed):
            opts = generate.Sampling(1.0, 3, seed, top_p=0.8)
            ids, _, _ = generate.generate(model, prompt, 2, sampling=opts)
            assert len(ids) == 2 and all(0 <= i < model.cfg.vocab for i in ids)
            return ids

        seeded = request(9)
        request(None)
        count = device.num_program_cache_entries()
        state = ttnn.to_torch(model._rng_state).item()

        new_seed = request(19)
        assert request(19) == new_seed
        assert request(9) == seeded
        assert ttnn.to_torch(model._rng_state).item() == state
        assert device.num_program_cache_entries() == count

        for _ in range(2):
            request(None)
            next_state = ttnn.to_torch(model._rng_state).item()
            assert next_state != state
            state = next_state
        final_count = device.num_program_cache_entries()
        print(
            f"synthetic sampling prompt_ids={prompt} seeded_ids={seeded} "
            f"program_cache_entries={count}/{final_count}"
        )
        assert final_count == count


def test_text_cli_and_worker_share_sampling(tmp_path, monkeypatch, capsys):
    root, _ = tiny_checkpoint(tmp_path)
    opts = generate.Sampling(0.8, 2, 9, top_p=0.6)

    class TextModel:
        max_seq = 64

        def prefill(self, tokens):
            assert tokens == [1]
            return 4

        def decode(self, token, pos):
            assert (token, pos) == (4, 1)
            return 5

        def prefill_sampled(self, tokens, sampling):
            assert tokens == [1] and sampling == opts
            return 2

        def decode_sampled(self, token, pos, sampling, step):
            assert (token, pos, sampling, step) == (2, 1, opts, 1)
            return 3

    model = TextModel()
    monkeypatch.setitem(sys.modules, "ttnn", MagicMock())
    monkeypatch.setattr(cli, "_open_model", lambda a, ex: (ex, None, model))
    args = ["run", str(root), "prompt", "--raw", "--max-new", "2"]
    assert cli.main(args) == 0
    assert "greedy again" in capsys.readouterr().out
    assert cli.main([*args, "--do-sample", "--seed", "9"]) == 0
    assert "sampled next" in capsys.readouterr().out

    request = {"type": "generate", "id": "gen", "tokens": [1], "max_new": 2, "stop_ids": []}
    kind, req = serve_worker._parse_request(
        json.dumps({**request, "do_sample": True, "seed": 9}).encode()
    )
    assert kind == "request"
    bad_kind, bad = serve_worker._parse_request(
        json.dumps({**request, "do_sample": True, "top_k": 33}).encode()
    )
    assert bad_kind == "request"
    with closing(Export(root)) as ex:
        worker = serve_worker._Worker(None)
        worker.export, worker.model, worker.vocab_size = ex, model, TEXT["vocab_size"]
        frames = []
        worker._send = frames.append
        for incoming, want in ((request, [4, 5]), (req, [2, 3])):
            frames.clear()
            worker.queued_ids["gen"] = 1
            reply = worker._generate(incoming)
            assert [frame["t"] for frame in frames] == want
            assert reply["type"] == "done" and reply["n_new"] == 2
        worker.queued_ids["gen"] = 1
        assert worker._generate(bad)["type"] == "error"


def test_glm4v_layer_rest_accepts_next_norm(monkeypatch):
    """Qwen3Layer.decode forwards next_norm= to _rest; Glm4vLayer must accept it."""
    import types

    from tensix_runner import ops

    ttnn = types.SimpleNamespace(
        deallocate=lambda t: None,
        add=lambda a, b: a + b,
    )
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(ops, "linear", lambda x, w, fid: x)
    monkeypatch.setattr(ops, "rows", lambda x, n: x)
    monkeypatch.setattr(ops, "fidelity_for", lambda fmt: fmt)
    monkeypatch.setattr(glm4v_text, "rms_norm", lambda x, w, eps: x)

    layer = glm4v_text.Glm4vLayer.__new__(glm4v_text.Glm4vLayer)
    layer.model = types.SimpleNamespace(cfg=types.SimpleNamespace(eps=1e-5))
    layer.wo = "wo"
    layer.o_fmt = "bfp8"
    layer.attn_out_norm = "an"
    layer._mlp_rows = lambda m: m + 1.0

    x = torch.ones(1, 1, 1, 4)
    o = torch.ones(1, 1, 1, 4)
    out = layer._rest(x, o, next_norm="unused")
    assert torch.equal(out, torch.full((1, 1, 1, 4), 3.0))

