# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""LFM3 decoder and generation entry points with a three-layer synthetic export."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from conftest import write_export
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from tensix_runner import cli, generate, ops, pcc, rope, serve_worker
from tensix_runner.bfp import bfp, on_grid
from tensix_runner.export import Export
from tensix_runner.kv import SlidingKV
from tensix_runner.models import FAMILIES, check_modes, lfm3, load


@pytest.fixture(params=[False, True], ids=["text", "omni"])
def tiny_lfm3(tmp_path, request):
    text = {
        "model_type": "lfm3",
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 3,
        "layer_types": ["conv", "full_attention", "sliding_attention"],
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 64,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 63,
        "norm_eps": 1e-5,
        "conv_L_cache": 7,
        "sliding_window": 8,
        "max_position_embeddings": 128,
        "tie_word_embeddings": True,
        "rope_parameters": {
            "full_attention": {
                "rope_type": "default",
                "rope_theta": 1e6,
                "partial_rotary_factor": 0.5,
            },
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
        },
    }
    config, prefix = text, "model."
    if request.param:
        config = {"model_type": "lfm3_omni", "text_config": text, "audio_start_token_id": 62}
        prefix = "model.language_model."
    rng = torch.Generator().manual_seed(320)
    embed = prefix + "embed_tokens.weight"
    tensors = {
        embed: torch.randn(64, 64, generator=rng).bfloat16(),
        prefix + "embedding_norm.weight": torch.ones(64).bfloat16(),
    }
    layers = {}
    attention = {
        "self_attn.q_proj": (512, 64),
        "self_attn.k_proj": (64, 64),
        "self_attn.v_proj": (64, 64),
        "self_attn.o_proj": (64, 512),
        "self_attn.gate_proj": (16, 64),
    }
    for i in range(3):
        p = f"{prefix}layers.{i}."
        mlp = {
            "feed_forward.w1": (96, 64),
            "feed_forward.w3": (96, 64),
            "feed_forward.w2": (64, 96),
        }
        mixer = {"conv.in_proj": (192, 64), "conv.out_proj": (64, 64)} if i == 0 else attention
        layers[str(i)] = dict.fromkeys(mixer | mlp, "bfp8")
        for name, shape in (mixer | mlp).items():
            raw = torch.randn(shape, generator=rng) * 0.02
            tensors[p + name + ".weight"] = bfp(raw.T.contiguous(), 7).T.contiguous().bfloat16()
        for norm in ("operator_norm", "ffn_norm", "post_operator_norm", "post_ffn_norm"):
            tensors[p + norm + ".weight"] = torch.ones(64).bfloat16()
        if i == 0:
            tensors[p + "conv.conv.weight"] = torch.randn(64, 1, 7, generator=rng).bfloat16()
        else:
            for kind in ("q", "k"):
                tensors[p + f"self_attn.{kind}_norm.weight"] = torch.ones(32).bfloat16()
    path = write_export(tmp_path, tensors, layers, config, lm_head_tensor=embed)
    tokenizer = Tokenizer(WordLevel({"<unk>": 0, "hello": 2, "there": 3}, unk_token="<unk>"))
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text("{}")
    (path / "chat_template.jinja").write_text("{{ messages[0].content }}")
    return path, prefix


def test_text_export(tiny_lfm3):
    path, prefix = tiny_lfm3
    ex = Export(path)
    try:
        assert FAMILIES[ex.model_type] == "lfm3"
        assert ex.prefix == prefix
        assert ex.head_name == ex.embed_name == f"{prefix}embed_tokens.weight"
        assert all(on_grid(ex.get(name), fmt) for _, _, fmt, name in ex.matrices())
        cfg = lfm3.Config(ex.text_config)
        assert cfg.rope[lfm3.FULL] == (1e6, 8)
        assert cfg.rope[lfm3.SLIDING] == (1e4, 16)
        assert lfm3.suppressed_ids(ex.config) == ((62,) if prefix != "model." else ())
        check_modes(ex, trace=True)
        with pytest.raises(NotImplementedError, match="speculative"):
            check_modes(ex, speculative=True)
    finally:
        ex.close()


def test_lfm3_sliding_position_plan_and_trace_replay(monkeypatch):
    # blocks=2 (64 positions): no rotation through pos 63, then rotates every 32 positions.
    assert lfm3.Lfm3._sliding_position_plan(0, 2) == (0, 0, [0, 1])
    assert lfm3.Lfm3._sliding_position_plan(63, 2) == (63, 0, [0, 1])
    assert lfm3.Lfm3._sliding_position_plan(64, 2) == (32, 1, [1, 0])
    assert lfm3.Lfm3._sliding_position_plan(95, 2) == (63, 1, [1, 0])
    assert lfm3.Lfm3._sliding_position_plan(96, 2) == (32, 0, [0, 1])

    copies = []
    events = []

    class FakeTensor:
        def __init__(self, data, tag="h"):
            self.data = data
            self.tag = tag

    fake_ttnn = SimpleNamespace(
        int32="int32",
        uint32="uint32",
        ROW_MAJOR_LAYOUT="rm",
        from_torch=lambda t, **kw: FakeTensor(t.clone(), "h"),
        to_device=lambda t, dev: FakeTensor(t.data.clone(), "d"),
        copy_host_to_device_tensor=lambda h, d: copies.append((h.data.tolist(), d)),
        begin_trace_capture=lambda dev, cq_id=0: (events.append("begin"), 7)[1],
        end_trace_capture=lambda dev, tid, cq_id=0: events.append(("end", tid)),
        execute_trace=lambda dev, tid, cq_id=0, blocking=False: events.append(("exec", tid)),
        release_trace=lambda dev, tid: events.append(("release", tid)),
        deallocate=lambda t: None,
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    prepared = []
    model = object.__new__(lfm3.Lfm3)
    model.device = object()
    model.max_seq = 128
    model.trace = True
    model._trace = None
    model._trace_slide_phase = None
    model.khead = None
    model.seen = None
    model.ropes = {lfm3.FULL: SimpleNamespace(prepare_table=prepared.append)}
    model.layers = {
        0: SimpleNamespace(kind=lfm3.SLIDING, mixer=SimpleNamespace(kv=SimpleNamespace(blocks=2)))
    }
    model.ids = lambda toks, device=True: FakeTensor(torch.tensor([toks], dtype=torch.int32))
    model.position = lambda pos, device=True: (
        FakeTensor(torch.tensor([pos], dtype=torch.int32)),
        FakeTensor(torch.tensor([[pos]], dtype=torch.int32)),
    )
    step_calls = []

    def fake_step(*args):
        step_calls.append(len(args))
        return FakeTensor(torch.tensor([10 + len(step_calls)]), "out")

    model._decode_step_traced = fake_step
    model._read_top1 = lambda t: int(t.data.reshape(-1)[0])

    # Call 1 (pos 63, phase 0): warm eager step + trace capture.
    assert model.decode(5, 63) == 11
    assert prepared == [128]
    assert step_calls == [5, 5]
    assert events == ["begin", ("end", 7)]
    assert copies == []

    # Call 2 (pos 64, phase 1): phase changes -> copies 5 inputs (including slide_table).
    assert model.decode(11, 64) == 12
    assert len(copies) == 5
    assert copies[4][0] == [[1, 0]]
    assert events[-1] == ("exec", 7)

    # Call 3 (pos 65, phase 1): same phase -> copies only 4 inputs (skips slide_table).
    copies.clear()
    assert model.decode(12, 65) == 12
    assert len(copies) == 4
    assert model._trace_slide_phase == 1

    # release_trace resets both trace handle and cached sliding phase.
    model.release_trace()
    assert model._trace is None and model._trace_slide_phase is None
    assert events[-1] == ("release", 7)


def test_transformers_reference(tiny_lfm3):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Lfm3ForCausalLM"):
        pytest.skip("requires Transformers with native LFM3")
    ex = Export(tiny_lfm3[0])
    tokens = list(range(1, 18))
    try:
        recorded = pcc.reference(ex, tokens, [0, 1, 2])
        assert [data[1].shape for data in recorded.values()] == [(17, 64)] * 3
        layers = pcc.lfm3_layer_reference(ex, tokens, [0, 1, 2])
        for i, (x, y, mixer) in layers.items():
            torch.testing.assert_close(x, recorded[i][0])
            torch.testing.assert_close(y, recorded[i][1])
            assert mixer.shape == y.shape and not torch.equal(mixer, y)
        greedy, logits = pcc.greedy_reference(ex, tokens, 2)
        model = pcc._hf_model(ex)
        for step, row in enumerate(logits):
            with torch.inference_mode():
                direct = model(torch.tensor([tokens + greedy[:step]]), use_cache=False)
            expected = direct.logits[0, -1].double()
            expected[list(lfm3.suppressed_ids(ex.config))] = -torch.inf
            torch.testing.assert_close(row, expected, rtol=2e-4, atol=2e-5)
    finally:
        ex.close()


def test_pcc_requires_transformers_cache_api(tiny_lfm3, monkeypatch):
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(transformers, "__version__", "5.23.0")
    ex = Export(tiny_lfm3[0])
    try:
        with pytest.raises(ImportError, match=r"LFM3 PCC requires transformers>=5\.25\.0"):
            pcc.greedy_reference(ex, [1], 2)
    finally:
        ex.close()


def test_cli_lfm3_pcc_accepts_unaligned_layer_split(tiny_lfm3, monkeypatch):
    from tensix_runner import device, models

    def load_model(export, dev, **options):
        assert export.model_type == "lfm3"
        assert options["window"] == 7
        return SimpleNamespace(cfg=SimpleNamespace(window=options["window"]))

    def check(model, tokens, prefill, layers, log, overrides):
        assert prefill == 3 and layers == [2] and len(tokens) == 5
        assert overrides == {"sliding_window": 7}
        return {(2, "mixer prefill"): (1.0, 0.0)}

    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_device=lambda dev: None))
    monkeypatch.setattr(device, "open_device", lambda i: object())
    monkeypatch.setattr(device, "info", lambda dev: "stub")
    monkeypatch.setattr(models, "load", load_model)
    monkeypatch.setattr(pcc, "check_layers", check)
    path, _ = tiny_lfm3
    args = ["pcc", str(path), "--layers", "2", "--prefill", "3", "--decode", "2", "--window", "7"]
    assert cli.main(args) == 0


def test_sampling_uses_checkpoint_penalty_and_nonzero_seeds(tiny_lfm3, monkeypatch):
    root, _ = tiny_lfm3
    (root / "generation_config.json").write_text('{"repetition_penalty":1.1}')
    ex = Export(root)
    try:
        with pytest.raises(ValueError, match="seed"):
            generate.sampling_options(ex, 0.1, 50, 0)
        with pytest.raises(ValueError, match="seed"):
            generate.sampling_options(ex, 0.1, 50, 2**32)
        assert generate.sampling_options(ex, 0.1, 50, 2**32 - 1) == generate.Sampling(
            0.1, 50, 2**32 - 1, 1.1
        )
        monkeypatch.setattr(generate.secrets, "randbelow", lambda max_seed: 0)
        assert generate.sampling_options(ex, 0.1, 50).seed == 1
        assert generate.sampling_options(ex) is None
    finally:
        ex.close()


def test_prefill_checks_live_dram(tiny_lfm3, monkeypatch):
    ex = Export(tiny_lfm3[0])
    try:
        model = object.__new__(lfm3.Lfm3)
        model.device, model.cfg, model.max_seq, model.head = (
            object(),
            lfm3.Config(ex.text_config),
            128,
            None,
        )
        memory = SimpleNamespace(
            total_bytes_free_per_bank=1 << 20,
            largest_contiguous_bytes_free_per_bank=1 << 20,
        )
        monkeypatch.setattr(lfm3, "info", lambda device: SimpleNamespace(dram_banks=8))
        monkeypatch.setitem(
            sys.modules,
            "ttnn",
            SimpleNamespace(
                get_memory_view=lambda device, kind: memory, BufferType=SimpleNamespace(DRAM=0)
            ),
        )
        model._check_prefill(23, {lfm3.CONV, lfm3.FULL, lfm3.SLIDING})
        memory.largest_contiguous_bytes_free_per_bank = 1024
        with pytest.raises(
            ValueError, match=r"LFM3 prefill of 23 positions needs .* DRAM workspace"
        ):
            model._check_prefill(23, {lfm3.CONV, lfm3.FULL, lfm3.SLIDING})
    finally:
        ex.close()


def test_cli_and_worker_sampling(tiny_lfm3, monkeypatch):
    path, _ = tiny_lfm3
    picked = []

    def prefill(tokens, **options):
        picked.append(options.get("sampling"))
        return 2

    def decode(token, position, **options):
        picked.append(options.get("sampling"))
        return 3

    model = SimpleNamespace(max_seq=32, prefill=prefill, decode=decode)
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_device=lambda _: None))
    monkeypatch.setattr(cli, "_open_model", lambda _a, ex: (ex, None, model))
    assert (
        cli.main(
            [
                "run",
                str(path),
                "hello",
                "--max-new",
                "2",
                "--temperature",
                "0.7",
                "--top-k",
                "20",
                "--seed",
                "42",
            ]
        )
        == 0
    )

    worker = serve_worker._Worker(None)
    worker.model, worker.export, worker.vocab_size = model, Export(path), 64
    frames = []
    monkeypatch.setattr(worker, "_send", frames.append)
    request = {"id": "test", "type": "generate", "tokens": [2], "stop_ids": [], "max_new": 2}
    sampled = dict(request, temperature=0.7, top_k=20, seed=42)
    assert serve_worker._parse_request(json.dumps(sampled).encode()) == ("request", sampled)
    try:
        worker.queued_ids["test"] = 1
        assert worker._generate(sampled)["n_new"] == 2
        worker.queued_ids["test"] = 1
        assert worker._generate(request)["n_new"] == 2
        assert picked == [generate.Sampling(0.7, 20, 42)] * 4 + [None, None]
        assert [frame["t"] for frame in frames] == [2, 3, 2, 3]
        worker.queued_ids["test"] = 1
        rejected = worker._generate(dict(sampled, top_k=65))
        assert rejected["kind"] == "generate" and "top_k" in rejected["msg"]
        assert worker.model is model
    finally:
        worker.export.close()


@pytest.mark.device
def test_packed_lfm3_weights(tiny_lfm3, device, monkeypatch):
    import ttnn

    def unexpected(*args, **kwargs):
        pytest.fail("RoPE tables must be generated on the device")

    monkeypatch.setattr(rope, "tables", unexpected)
    ex = Export(tiny_lfm3[0])
    try:
        model = load(ex, device, max_seq=32)
        conv, attention = (model.layers[i].mixer for i in (0, 1))
        stem = f"{ex.prefix}layers.1.self_attn."
        expected = torch.cat([ex.get(f"{stem}{proj}_proj.weight") for proj in "qkv"])
        assert torch.equal(ttnn.to_torch(attention.wqkv), expected.T)
        assert torch.equal(ttnn.to_torch(attention.gate), ex.get(stem + "gate_proj.weight").T)
        assert torch.equal(
            ttnn.to_torch(conv.in_proj), ex.get(f"{ex.prefix}layers.0.conv.in_proj.weight").T
        )
    finally:
        ex.close()


@pytest.mark.device
def test_device_rope_and_norm_rounding(device):
    import ttnn

    rotary = lfm3.Rotary(device, 128, 1e6, 32)
    freq = 1 / (1e6 ** (torch.arange(0, 128, 2).float() / 128))
    freq[32:] = 0
    for start, n in ((253, 32), (262140, 4)):
        cos, sin = (ttnn.to_torch(table) for table in rotary.rows(start, n))
        angle = torch.arange(start, start + n)[:, None] * freq[None, :]
        angle = torch.cat([angle, angle], dim=-1).reshape(1, 1, n, 128)
        torch.testing.assert_close(cos, angle.cos().bfloat16(), rtol=0, atol=0.016)
        torch.testing.assert_close(sin, angle.sin().bfloat16(), rtol=0, atol=0.016)
        assert torch.equal(cos[..., 32:64], torch.ones_like(cos[..., 32:64]))
        assert not torch.count_nonzero(sin[..., 32:64])

    rng = torch.Generator().manual_seed(1234)
    x = torch.randn(1, 4, 32, 128, generator=rng).bfloat16()
    gamma = torch.randn(128, generator=rng).bfloat16()
    dx = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)
    cos, sin = rotary.rows(0, 32)
    got = ttnn.to_torch(lfm3._rotate(dx, cos, sin))
    c, s = ttnn.to_torch(cos).float(), ttnn.to_torch(sin).float()
    lo, hi = x.float().chunk(2, dim=-1)
    rotated = (x.float() * c + torch.cat([-hi, lo], dim=-1) * s).bfloat16()
    assert torch.equal(got, rotated)
    got = ttnn.to_torch(lfm3._norm(dx, lfm3._norm_weight(device, gamma), 1e-5))
    normalized = ttnn.to_torch(ops.rms_norm(dx, None, 1e-5))
    assert torch.equal(got, normalized * gamma)


@pytest.mark.device
def test_short_conv_ignores_right_padding_in_history(tiny_lfm3, device):
    import ttnn

    ex = Export(tiny_lfm3[0])
    try:
        model = load(ex, device, max_seq=32, layers=[0], head=False)
        mixer = model.layers[0].mixer
        x = torch.randn(10, 64, generator=torch.Generator().manual_seed(123))
        expected = ttnn.to_torch(mixer.prefill(pcc.to_device(device, x), 10, None))
        expected_history = ttnn.to_torch(mixer.history)
        poisoned = torch.cat([x[:3], torch.full((7, 64), 25.0)])
        first = mixer.prefill(pcc.to_device(device, poisoned), 3, None)
        outputs = [ttnn.to_torch(first)[..., :3, :]]
        for i in range(3, len(x)):
            step = mixer.decode(pcc.to_device(device, x[i : i + 1], logical=1), i, None, model.mcs)
            outputs.append(ttnn.to_torch(step))
        torch.testing.assert_close(
            torch.cat(outputs, dim=-2), expected[..., :10, :], atol=2e-6, rtol=0.01
        )
        torch.testing.assert_close(
            ttnn.to_torch(mixer.history), expected_history, atol=2e-6, rtol=0.01
        )
    finally:
        ex.close()


@pytest.mark.device
def test_sliding_cache_prefill_decode_wrap(device):
    import ttnn

    kv = SlidingKV(device, 1, 32, 512, window=8)
    assert kv.blocks == 2
    mcs = ttnn.create_sharded_memory_config(
        (32, 32),
        ops.user_grid(device, 1),
        ttnn.ShardStrategy.HEIGHT,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    def tile(x):
        return ttnn.from_torch(x.bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)

    def decode(position):
        row, table = kv.decode_position(position)
        cur = ttnn.from_torch(torch.tensor([row], dtype=torch.int32), device=device)
        q = ttnn.to_memory_config(tile(torch.zeros(1, 1, 1, 32)), mcs)
        v = ttnn.to_memory_config(tile(torch.full((1, 1, 1, 32), position)), mcs)
        kv.update(q, v, cur, page_table=table)
        got = kv.attend(q, cur, 1.0, ops.compute_config(), window=8, page_table=table)
        torch.testing.assert_close(
            ttnn.to_torch(got)[..., :1, :].float(),
            torch.full((1, 1, 1, 32), position - 3.5),
            rtol=0.0,
            atol=0.5,
        )

    n = 95
    v = torch.arange(96).float().view(1, 1, 96, 1).expand(1, 1, 96, 32).clone()
    v[..., n:, :] = 1000
    kv.fill(tile(torch.zeros_like(v)), tile(v), n)
    for pos in (95, 96, 97):
        decode(pos)
    # Reusing the cache starts from page zero, even after a previous prompt wrapped.
    kv.fill(tile(torch.zeros_like(v[..., :32, :])), tile(v[..., :32, :]), 9)
    decode(9)


@pytest.mark.device
def test_repetition_penalty_before_top_k(device):
    import ttnn

    shape = (1, 1, 1, 128000)
    mask = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    mask = generate.mark_seen(mask, [3, 127998, 3])
    mask = generate.mark_seen(mask, [127999])
    logits = torch.full(shape, -1.0, dtype=torch.bfloat16)
    logits[..., [3, 4, 127998, 127999]] = torch.tensor([5.25, 5, -8, 2]).bfloat16()
    scores = generate.sample_logits(
        ttnn.from_torch(logits, layout=ttnn.TILE_LAYOUT, device=device),
        generate.Sampling(0.1, 1, 42, 1.1),
        4,
        seen=mask,
    )
    out = ttnn.to_torch(scores)
    assert int(out.argmax()) == 4
    torch.testing.assert_close(
        out[..., [3, 4, 127998, 127999]],
        torch.tensor([5.25 / 1.1, 5, -8 * 1.1, 2 / 1.1]).bfloat16().reshape(1, 1, 1, 4),
        rtol=0,
        atol=0,
    )


@pytest.mark.device
def test_sampler_seed_endpoints(device):
    import ttnn

    logits = ttnn.zeros((1, 1, 1, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    def scores(seed, position):
        return ttnn.to_torch(
            generate.sample_logits(logits, generate.Sampling(1.0, 0, seed), position)
        )

    first = scores(1, 0)
    last = scores(2**32 - 1, 0)
    assert torch.isfinite(first).all() and torch.isfinite(last).all()
    assert not torch.equal(first, last)
    assert torch.equal(first, scores(2**32 - 1, 1))
