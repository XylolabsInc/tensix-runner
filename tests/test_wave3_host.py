# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only unit tests for Wave 3 optimizations (GptOss grouped sinks/trace, Qwen3-TTS traced stack)."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensix_runner import ops
from tensix_runner.models import gpt_oss, qwen3_tts


@pytest.mark.parametrize("grouped_k", [False, True])
def test_gpt_oss_decode_sinks_and_caches(monkeypatch, grouped_k):
    """64 Q / 8 KV heads: stock decode keeps one 8-head cache and one 64-row sink tensor for its
    single SDPA call; the tensix-kernels grouped path keeps one cache and sink tensor per KV head."""
    if grouped_k:
        prep = SimpleNamespace(attention_prep_grouped=None, gated_join_grouped=None)
        attention = ModuleType("attention")
        attention.prep = prep
        monkeypatch.setitem(sys.modules, "attention", attention)
        monkeypatch.setattr(gpt_oss.kernels, "enabled", lambda: True)
    tt = MagicMock()
    tt.multiply.side_effect = torch.mul
    tt.as_tensor.side_effect = lambda w, **kw: w
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(ops, "matrix", lambda dev, w, fmt: (w, fmt))
    monkeypatch.setattr(ops, "norm_weight", lambda dev, w: w)
    monkeypatch.setattr(
        gpt_oss,
        "PagedKV",
        lambda dev, kh, hd, ms: SimpleNamespace(kv_heads=kh, table=lambda: "tbl"),
    )
    monkeypatch.setattr(gpt_oss, "Experts", MagicMock())

    tc = {
        "model_type": "gpt_oss",
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 2,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": 128,
        "rms_norm_eps": 1e-5,
        "attention_bias": True,
        "tie_word_embeddings": False,
        "sliding_window": 128,
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_theta": 150000,
        "max_position_embeddings": 131072,
        "rope_scaling": {
            "rope_type": "yarn",
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 32,
            "original_max_position_embeddings": 4096,
            "truncate": False,
        },
        "num_local_experts": 32,
        "num_experts_per_tok": 4,
        "experts_per_token": 4,
    }
    c = gpt_oss.GptOssConfig(tc)
    sinks = torch.linspace(-1, 2, 64).bfloat16()
    sinks[31], sinks[32] = 2.0, -2.0
    ex = SimpleNamespace(
        prefix="model.",
        get=lambda name: (
            sinks if name.endswith(".sinks") else torch.zeros(32, dtype=torch.bfloat16)
        ),
        formats={(0, f"self_attn.{p}_proj"): "bfp8" for p in "qkvo"},
    )
    model = SimpleNamespace(
        cfg=c, export=ex, device=None, max_seq=160, expert_programs=(None, None)
    )
    layer = gpt_oss.GptOssLayer(model, 0)
    assert layer.use_sdpa_sink is False
    assert layer.grouped_decode is grouped_k and layer.use_grouped_k is grouped_k
    if not grouped_k:
        assert layer.kvs is None and layer.kv.kv_heads == 8
        assert torch.equal(layer.decode_sink[:, 0], 8 * sinks)
        assert not layer.decode_sink[:, 1:].any()
        return
    assert len(layer.kvs) == 8 and all(kv.kv_heads == 1 for kv in layer.kvs)
    assert len(layer.decode_sinks) == 8
    # Head 31 is group 3 row 7; head 32 is group 4 row 0 (scaled by 1/scale = sqrt(64) = 8)
    assert float(layer.decode_sinks[3][7, 0]) == 16.0
    assert float(layer.decode_sinks[4][0, 0]) == -16.0
    for g in range(8):
        assert torch.equal(layer.decode_sinks[g][:8, 0], 8 * sinks[8 * g : 8 * (g + 1)])
        assert not layer.decode_sinks[g][8:, :].any()
        assert not layer.decode_sinks[g][:, 1:].any()


def test_speech_stack_traced_step_and_release(monkeypatch):
    """Verify SpeechStack._step_traced captures once, replays via copy + execute_trace, and releases."""
    events = []
    tt = SimpleNamespace(
        BufferType=SimpleNamespace(DRAM="DRAM", L1="L1"),
        DRAM_MEMORY_CONFIG=SimpleNamespace(buffer_type="DRAM"),
        clone=lambda x: x.clone(),
        copy=lambda src, dst: (events.append("copy"), dst.copy_(src)),
        to_device=lambda h, dev: h.clone(),
        copy_host_to_device_tensor=lambda h, d: (
            events.append(("h2d", int(h.flatten()[0]))),
            d.copy_(h),
        ),
        synchronize_device=lambda dev: events.append("sync"),
        begin_trace_capture=lambda dev, cq_id=0: (events.append("begin_trace"), 77)[1],
        end_trace_capture=lambda dev, tid, cq_id=0: events.append(("end_trace", tid)),
        execute_trace=lambda dev, tid, cq_id=0, blocking=False: events.append(("exec_trace", tid)),
        release_trace=lambda dev, tid: events.append(("release_trace", tid)),
        deallocate=lambda t: events.append("dealloc"),
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)

    class TensorBox(torch.Tensor):
        def memory_config(self):
            return tt.DRAM_MEMORY_CONFIG

    stack = object.__new__(qwen3_tts.SpeechStack)
    stack.device = "dev0"
    stack.trace = True
    stack._trace = None
    stack._trace_x = stack._trace_in = stack._trace_out = None
    stack.position = lambda pos, device=True: (torch.tensor([pos]), torch.tensor([[pos]]))
    eager_calls = []

    def eager(x, cur, idx):
        eager_calls.append(int(cur[0]))
        return x + float(cur[0])

    stack._step_eager = eager

    x0 = TensorBox(torch.tensor([[[[1.0, 2.0]]]]))
    y0 = stack.step(x0, 5)
    assert torch.equal(y0, torch.tensor([[[[6.0, 7.0]]]]))
    assert stack._trace == 77
    assert eager_calls == [5, 5]  # warmup + capture
    assert "begin_trace" in events and ("end_trace", 77) in events

    x1 = TensorBox(torch.tensor([[[[3.0, 4.0]]]]))
    y1 = stack.step(x1, 6)
    assert y1 is stack._trace_out
    assert ("exec_trace", 77) in events
    assert ("h2d", 6) in events
    assert eager_calls == [5, 5]  # no extra eager call during replay!

    stack.release_trace()
    assert stack._trace is None
    assert ("release_trace", 77) in events


def test_qwen3_tts_traced_residuals_uses_step_positions_0_to_15(monkeypatch):
    """With predictor.trace=True, Generator.residuals runs positions 0..15 via step() without prompt()."""
    tt = SimpleNamespace(
        float32=torch.float32,
        typecast=lambda x, dt: x.to(dt),
        concat=lambda xs, dim=0: torch.cat(xs, dim=dim),
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)

    gen = object.__new__(qwen3_tts.Generator)
    gen.talker = SimpleNamespace(activation_dtype=torch.float32)
    hidden = torch.full((1, 1, 1, 2), 3.0)
    gen.codec = 10
    gen.tables = list(range(11, 26))
    monkeypatch.setattr(qwen3_tts, "lookup", lambda table, ids: hidden * 0 + table + ids)
    gen.adapter = lambda x: x[..., :1] * 2
    seen = []

    def fail_prompt(_):
        raise AssertionError("traced predictor should not call prompt()")

    def step(x, pos):
        seen.append((pos, float(x.flatten()[0])))
        return x

    gen.predictor = SimpleNamespace(trace=True, prompt=fail_prompt, step=step)
    gen.kernel_heads = []
    gen.heads = [lambda y, j=j: torch.full_like(y, j + 1) for j in range(15)]
    gen.sampler = SimpleNamespace(pick=lambda h: h)

    codes, _frame = gen.residuals(hidden, torch.zeros(1, 1, 1, 1))
    assert codes.flatten().tolist() == list(range(16))
    assert [p for p, _ in seen] == list(range(16))
    assert seen[0] == (0, 6.0) and seen[1] == (1, 20.0)


def test_minicpm5_moe_fast_residual_and_fast_head(monkeypatch):
    """Verify MiniCPM5 KernelExperts moe_fast dispatch (K=16 -> cpb=8), SparseMLP residual fusion,
    router_logits fast_linear out32, and MiniCPM5.logits fast_linear out32."""
    from tensix_runner import kernels
    from tensix_runner.models import minicpm5, minicpm5_moe

    calls = []
    tt = SimpleNamespace(
        DRAM_MEMORY_CONFIG="DRAM",
        L1_MEMORY_CONFIG="L1",
        add=lambda a, b, **kw: (calls.append(("add", kw)), a + b)[1],
        deallocate=lambda t: calls.append("dealloc"),
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)

    # 1. router_logits with kernels.Weight -> out32=True
    fake_w = object.__new__(kernels.Weight)
    fake_w.__call__ = lambda *a, **kw: None
    called_w = []

    class FakeWeight(kernels.Weight):
        def __init__(self):
            pass

        def __call__(self, x, fidelity, mc, *, out32=False):
            called_w.append((fidelity, mc, out32))
            return x + 1

    fw = FakeWeight()
    out_r = minicpm5_moe.router_logits(
        torch.zeros(1, 1, 1, 32), fw, SimpleNamespace(experts=160, dim=2048)
    )
    assert float(out_r.sum()) == 32.0
    assert called_w == [("hifi4", "DRAM", True)]

    # 2. MiniCPM5.logits with kernels.Weight -> out32=True
    m = object.__new__(minicpm5.MiniCPM5)
    m.head = fw
    m.device = "dev0"
    out_l = m.logits(torch.ones(1, 1, 1, 32))
    assert float(out_l.sum()) == 64.0
    assert called_w[-1] == ("hifi4", "DRAM", True)

    # 3. KernelExperts.__call__ on K=16, H=2048, I=512, 8 banks, 11x10 grid -> cpb=8, compact=True
    mf = SimpleNamespace(
        gate_up_fast=lambda x, pack, ids, w, k, **kw: (calls.append(("gu_fast", k, kw)), "h_l1")[1],
        down_fast=lambda h, pack, ids, k, **kw: (calls.append(("dn_fast", k, kw)), "y_dram")[1],
    )
    moe_pkg = SimpleNamespace(moe_fast=mf)
    monkeypatch.setitem(sys.modules, "moe", moe_pkg)
    monkeypatch.setitem(sys.modules, "moe.moe_fast", mf)

    ke = object.__new__(minicpm5_moe.KernelExperts)
    ke.cfg = SimpleNamespace(k=16)
    ke.device = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    ke.moe8 = SimpleNamespace(gu_groups=lambda it, banks: (1, 4))
    ke.pack = {"H": 2048, "I": 512, "banks": 8, "cpb": 3}
    y = ke(torch.zeros(1, 1, 1, 2048), "ids", "w")
    assert y == "y_dram"
    gu_call = next(c for c in calls if isinstance(c, tuple) and c[0] == "gu_fast")
    dn_call = next(c for c in calls if isinstance(c, tuple) and c[0] == "dn_fast")
    assert gu_call[1] == 16 and gu_call[2]["cpb"] == 8 and gu_call[2]["compact"] is True
    assert gu_call[2]["fidelity"] == "hifi3" and gu_call[2]["memory_config"] == "L1"
    assert (
        dn_call[1] == 16
        and dn_call[2]["fidelity"] == "hifi3"
        and dn_call[2]["memory_config"] == "DRAM"
    )

    # 4. SparseMLP.__call__ forwards residual= into self.shared
    smlp = object.__new__(minicpm5_moe.SparseMLP)
    smlp._routed = lambda blk, *, mc: (calls.append(("route", mc)), blk + 2.0)[1]
    seen_res = []

    def shared(x, *, residual, mc):
        seen_res.append(residual)
        calls.append(("shared", mc))
        return x + residual

    smlp.shared = shared
    monkeypatch.setattr(ops, "rows", lambda t, n: t)
    res_t = torch.full((1, 1, 1, 32), 5.0)
    out_s = smlp(torch.ones(1, 1, 1, 32), residual=res_t)
    assert seen_res == [res_t]
    assert torch.equal(out_s, torch.full((1, 1, 1, 32), 9.0))
    assert ("route", None) in calls and ("shared", None) in calls
    calls.clear()
    out_l1 = smlp(torch.ones_like(res_t), residual=res_t, mc="L1")
    assert ("route", "L1") in calls and ("shared", "L1") in calls
    assert ("add", {"memory_config": "L1"}) in calls
    assert torch.equal(out_l1, out_s)


def test_whisper_per_window_trace_capture_replay_and_release(monkeypatch):
    """Verify Whisper.free_tokens captures trace on offset=1, replays on offset>=2, and releases on start_window."""
    from tensix_runner.models import whisper

    events = []
    tt = SimpleNamespace(
        uint32="u32",
        int32="i32",
        ROW_MAJOR_LAYOUT="RM",
        from_torch=lambda t, **kw: t.clone(),
        to_device=lambda h, dev: h.clone(),
        copy_host_to_device_tensor=lambda h, d: (
            events.append(("h2d", int(h.flatten()[0]))),
            d.copy_(h),
        ),
        begin_trace_capture=lambda dev, cq_id=0: (events.append("begin_trace"), 42)[1],
        end_trace_capture=lambda dev, tid, cq_id=0: events.append(("end_trace", tid)),
        execute_trace=lambda dev, tid, cq_id=0, blocking=False: events.append(("exec_trace", tid)),
        release_trace=lambda dev, tid: events.append(("release_trace", tid)),
        deallocate=lambda t: events.append("dealloc"),
        to_torch=lambda t: t,
        add=lambda a, b: a + b,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(whisper, "_normalize", lambda x, norm: x)

    m = object.__new__(whisper.Whisper)
    m.device = "dev0"
    m.trace = True
    m._trace = m._trace_in = m._trace_out = None
    m.cfg = SimpleNamespace(target=20, dim=32, vocab=64)
    m.generation = SimpleNamespace(
        start=1,
        eos=99,
        language=lambda lang: 2,
        prompt=lambda lang: [1, 2, 3, 4],
    )
    m.audio = lambda w: torch.zeros(1)
    m.positions = torch.zeros(1)
    m.encoder = {}
    m.decoder = {}
    m.encoder_norm = None

    m.hidden = lambda ids, start=0: torch.zeros(1, 1, len(ids), 32)
    m.pick = lambda h, row, mode: 10
    step_outputs = [11, 12, 12, 99]
    step_calls = []

    def decode_step(tok_ids, pos_ids, cur_pos):
        step_calls.append((int(tok_ids[0, 0]), int(cur_pos[0])))
        return torch.tensor([step_outputs[len(step_calls) - 1]])

    m._decode_pick_step = decode_step
    # Make execute_trace update _trace_out with next token (12, then eos 99)
    replay_tokens = iter([12, 99])

    def exec_trace(dev, tid, cq_id=0, blocking=False):
        events.append(("exec_trace", tid))
        m._trace_out.fill_(next(replay_tokens))

    tt.execute_trace = exec_trace

    ids = m.free_tokens("wave1", language="en", limit=10)
    assert ids == [10, 11, 12, 99]
    assert m._trace == 42
    assert step_calls == [(10, 4), (10, 4)]  # warmup + capture at pos 4
    assert events.count(("exec_trace", 42)) == 2

    # Starting window 2 must release window 1's trace cleanly!
    m.start_window("wave2")
    assert m._trace is None
    assert ("release_trace", 42) in events


def test_flung_denoise_block_per_block_trace_and_rope_cache(monkeypatch):
    """Verify Flung.denoise_block caches RoPE once per block, captures once, replays via trace, and releases."""
    from tensix_runner.models import flung

    events = []
    tt = SimpleNamespace(
        bfloat16="bf16",
        uint32="u32",
        TILE_LAYOUT="TILE",
        ROW_MAJOR_LAYOUT="RM",
        DRAM_MEMORY_CONFIG="DRAM",
        as_tensor=lambda t, **kw: t.clone(),
        from_torch=lambda t, **kw: t.clone(),
        to_device=lambda h, dev: h.clone(),
        zeros_like=lambda x: torch.zeros_like(x),
        allocate_tensor_on_device=lambda shape, *a, **kw: torch.zeros(shape, dtype=torch.bfloat16),
        copy=lambda src, dst: (events.append("copy"), dst.copy_(src)),
        copy_host_to_device_tensor=lambda h, d: (
            events.append(("h2d", int(h.flatten()[0]))),
            d.copy_(h),
        ),
        add=lambda a, b: a + b,
        subtract=lambda a, b: a - b,
        multiply=lambda a, b: a * b,
        to_layout=lambda x, layout: x,
        argmax=lambda x, dim=-1: torch.argmax(x, dim=dim),
        to_torch=lambda x: x,
        begin_trace_capture=lambda dev, cq_id=0: (events.append("begin_trace"), 88)[1],
        end_trace_capture=lambda dev, tid, cq_id=0: events.append(("end_trace", tid)),
        execute_trace=lambda dev, tid, cq_id=0, blocking=False: events.append(("exec_trace", tid)),
        release_trace=lambda dev, tid: events.append(("release_trace", tid)),
        deallocate=lambda t: events.append("dealloc"),
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)

    m = object.__new__(flung.Flung)
    m.device = "dev0"
    m.trace = True
    m.cfg = SimpleNamespace(
        embed_rep_dim=32,
        defaults=flung.SamplerDefaults(steps=4, stable_stop=0, temperature=0.0, top_p=1.0, seed=7),
    )
    m._flung_ops = ("kv", "swiglu", "mod")
    m._mod_luts_rm = {0: "lut"}
    m._mod_step0 = {0: "step0"}
    m._caches = None
    m._prefix_len = 0
    m._gen = None
    m._rng_step = 0
    m.prepare_mod_luts = lambda steps: None
    m._alloc_kv_works = lambda caches, n: ({0: ("k", "v")}, 0)
    rope_calls = []
    m._rope_device_tables = lambda pos: (rope_calls.append(len(pos)), ("cos", "sin"))[1]
    m.clean_state_from_ids = lambda ids: torch.zeros(
        (1, 1, flung.BLOCK_SIZE, 32), dtype=torch.bfloat16
    )
    m._clean_estimate_device = lambda lg, temp, tp: torch.zeros(
        (1, 1, flung.BLOCK_SIZE, 32), dtype=torch.bfloat16
    )

    fwd_calls = []

    def fake_forward(x_t, t_tensor, positions, **kw):
        fwd_calls.append((kw.get("static_step0", False), kw.get("rope_tables") is not None))
        lg = torch.zeros((1, 1, flung.BLOCK_SIZE, 16), dtype=torch.bfloat16)
        lg[..., 5] = 1.0
        r = torch.zeros((1, 1, flung.BLOCK_SIZE, 32), dtype=torch.bfloat16)
        return (lg, {}, r) if kw.get("return_flow") else (lg, {})

    m.forward_block = fake_forward

    # execute_trace doesn't run fake_forward, so seed tr_ids to 5 on capture
    committed = m.denoise_block(steps=4, stable_stop=0, temperature=0.0, top_p=1.0, seed=7)
    assert len(committed) == flung.BLOCK_SIZE and all(t == 5 for t in committed)
    assert len(rope_calls) == 1  # RoPE computed ONCE per block!
    # 2 forward_block calls on step 0 (warmup + capture) + 1 clean KV commit = 3 (NOT 5!)
    assert len(fwd_calls) == 3 and all(has_rope for _, has_rope in fwd_calls)
    assert events.count(("exec_trace", 88)) == 3  # steps i=1, 2, 3 replayed!
    assert ("release_trace", 88) in events
