# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Regression tests for the correctness and host-overhead review fixes of 2026-11-28: Qwen3.5
prefill normalization, speculation commits, decode sharding over the device's grid, pcc's argument
handling and cache size, bench warmup, the token count check, the incremental stream and the
cached compute configs. Most run on the host with stand-ins for the device; the sharding and
compute-config tests use ttnn (and ttsim) when it is installed."""

import sys
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock

import pytest

from tensix_runner import cli
from tensix_runner import generate as g


@pytest.fixture(autouse=True)
def no_kernels_env(monkeypatch):
    monkeypatch.delenv("TENSIX_KERNELS", raising=False)  # the argument limits differ with it


@pytest.fixture
def fake_ttnn(monkeypatch):
    t = MagicMock(name="ttnn")
    monkeypatch.setitem(sys.modules, "ttnn", t)
    return t


# Qwen3.5 prefill -------------------------------------------------------------------------------


def test_qwen35_prefill_normalizes_q_and_k(fake_ttnn, monkeypatch):
    from tensix_runner import ops
    from tensix_runner.models.qwen35 import GatedDeltaNet

    monkeypatch.setattr(ops, "linear", lambda *a, **k: MagicMock())
    monkeypatch.setattr(ops, "fidelity_for", lambda f: "hifi4")
    fake_ttnn.transformer.chunk_gated_delta_rule.return_value = (MagicMock(), MagicMock())
    calls = []
    cfg = SimpleNamespace(conv=4, v_heads=2, k_heads=1, v_dim=8)
    me = SimpleNamespace(
        model=SimpleNamespace(cfg=cfg),
        kd=8,
        vd=16,
        wqkv=None,
        wz=None,
        qkv_fmt="bfp4",
        z_fmt="bfp4",
        state=None,
        conv_dim=32,
        conv_state=[MagicMock() for _ in range(3)],
        _gates=lambda h, T: (MagicMock(), MagicMock()),
        _conv_prefill=lambda rm: MagicMock(),
        _out=lambda o, z: "out",
        _l2=lambda x, heads, rows=1: calls.append((heads, rows)) or x,
    )
    h = MagicMock()
    h.shape = (1, 1, 32, 64)
    assert GatedDeltaNet.prefill(me, h, None, None, 32) == "out"
    assert calls == [(1, 32), (1, 32)], "q and k are normalized per head, as in decode and verify"


# speculation -----------------------------------------------------------------------------------


class SpecModel:
    """A model whose verify returns the drafts it was given plus one more token, all accepted."""

    max_seq = 256

    def __init__(self, first=5):
        self.first, self.commits = first, []

    def prefill_hidden(self, tokens):
        return self.first, MagicMock()

    def verify(self, rows, p):
        return [100 + i for i in range(len(rows))], MagicMock()

    def commit(self, n):
        self.commits.append(n)


class SpecMtp:
    def __init__(self):
        self.calls = 0

    def draft(self, x, toks, p, k):
        self.calls += 1
        return [100 + i for i in range(k)]


def test_speculate_commits_only_the_returned_rows(fake_ttnn):
    model, mtp = SpecModel(), SpecMtp()
    out, _, _, kept = g.speculate(model, mtp, [1, 2, 3], max_new=2, k=3)
    assert out == [5, 100]
    assert model.commits == [1] and kept == [0]  # not 4 rows committed and 3 drafts kept


def test_speculate_commits_up_to_a_stop_token(fake_ttnn):
    model, mtp = SpecModel(), SpecMtp()
    out, _, _, kept = g.speculate(model, mtp, [1, 2, 3], max_new=10, k=3, stop={101})
    assert out == [5, 100, 101]
    assert model.commits == [2] and kept == [1]


def test_speculate_drafts_nothing_when_prefill_completes(fake_ttnn):
    model, mtp = SpecModel(), SpecMtp()
    seen = []
    out, _, _, kept = g.speculate(model, mtp, [1, 2, 3], max_new=1, k=3, on_token=seen.append)
    assert (out, kept, seen, mtp.calls, model.commits) == ([5], [], [5], 0, [])
    out, _, _, kept = g.speculate(model, mtp, [1, 2, 3], max_new=9, k=3, stop={5})
    assert (out, kept, mtp.calls) == ([5], [], 0)


# token counts ----------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [1.5, True, None, -1, "3"])
def test_check_count_requires_a_nonnegative_integer(bad):
    with pytest.raises(ValueError, match="max_new"):
        g.check_count(bad)
    g.check_count(0)
    g.check_count(7)


# the stream ------------------------------------------------------------------------------------


class SpTok:
    """A tokenizer like SentencePiece's: a leading space of the first piece is dropped, and a
    byte-level piece alone decodes to the replacement character until its partner arrives."""

    pieces: ClassVar[dict] = {
        1: " Hello",
        2: " wor",
        3: "ld",
        4: b"\xe2\x82",
        5: b"\xac!",
        6: "\ufffd",
    }

    def __init__(self):
        self.lengths = []

    def decode(self, ids):
        self.lengths.append(len(ids))
        raw = b"".join(
            p if isinstance(p, bytes) else p.encode() for p in (self.pieces[i] for i in ids)
        )
        return raw.decode("utf-8", errors="replace").lstrip(" ") if ids else ""


def test_stream_decodes_incrementally(capsys):
    tok = SpTok()
    s = cli.Stream(tok, stop={9})
    for t in [1, 2, 3, 4, 5, 9]:
        s(t)
    assert capsys.readouterr().out == "Hello world€!"
    assert s.shown == "Hello world€!"
    assert max(tok.lengths) <= 3, tok.lengths  # not the whole history each token


@pytest.mark.parametrize("last, tail", [(4, "\ufffd"), (6, "\ufffd")])
def test_stream_finish_prints_a_held_back_tail(capsys, last, tail):
    """An incomplete sequence or a literal replacement character at the end of the output is
    shown, not lost."""
    s = cli.Stream(SpTok(), stop=set())
    for t in [1, last]:
        s(t)
    assert s.shown == "Hello"
    s.finish()
    assert s.shown == "Hello" + tail
    assert capsys.readouterr().out == "Hello" + tail
    s.finish()  # nothing left to print
    assert s.shown == "Hello" + tail


def test_stream_finish_after_a_complete_text_prints_nothing(capsys):
    s = cli.Stream(SpTok(), stop=set())
    for t in [1, 2]:
        s(t)
    s.finish()
    assert capsys.readouterr().out == "Hello wor" and s.shown == "Hello wor"


class _RunTok(SpTok):
    def encode(self, text, add_special_tokens=True):
        return SimpleNamespace(ids=[1, 4])


def _fake_generate(model, ids, max_new, stop=(), on_token=None):
    for t in (1, 4):  # ends on an incomplete sequence
        on_token(t)
    return [1, 4], 0.0, 0.0


def _patch_run(monkeypatch, fake_ttnn):
    monkeypatch.setattr(cli, "_generation_export", lambda a: MagicMock())
    monkeypatch.setattr(cli, "_open_model", lambda a, ex=None: (MagicMock(), object(), object()))
    monkeypatch.setattr(g, "tokenizer", lambda ex: _RunTok())
    monkeypatch.setattr(g, "stop_ids", lambda ex, tok=None: set())
    monkeypatch.setattr(g, "chat_template", lambda ex: "")
    monkeypatch.setattr(g, "chat_prompt", lambda ex, msgs, thinking=False: str(len(msgs)))
    monkeypatch.setattr(g, "generate", _fake_generate)


def test_run_prints_a_held_back_tail(fake_ttnn, monkeypatch, capsys):
    _patch_run(monkeypatch, fake_ttnn)
    a = SimpleNamespace(prompt="hi", raw=False, think=False, max_new=2, max_seq=64, trace=False)
    assert cli.cmd_run(a) == 0
    assert capsys.readouterr().out.startswith("Hello\ufffd\n")


def test_chat_keeps_a_held_back_tail_in_the_history(fake_ttnn, monkeypatch, capsys):
    _patch_run(monkeypatch, fake_ttnn)
    seen = []
    monkeypatch.setattr(
        g,
        "chat_prompt",
        lambda ex, msgs, thinking=False: seen.append([dict(m) for m in msgs]) or "x",
    )
    lines = iter(["a", "b"])

    def fake_input(prompt):
        try:
            return next(lines)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    a = SimpleNamespace(system=None, think=False, max_new=2, trace=False)
    assert cli.cmd_chat(a) == 0
    assert seen[1][1] == {"role": "assistant", "content": "Hello\ufffd"}


def test_stream_work_does_not_grow_with_the_output():
    tok = SpTok()
    s = cli.Stream(tok, stop=set())
    for _ in range(200):
        s(3)
    assert max(tok.lengths) <= 3


# pcc and bench ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        ["--spec", "4", "--mtp"],
        ["--spec", "4", "--verify", "4"],
        ["--verify", "4", "--drift"],
        ["--drift", "--layers", "0"],
        ["--mtp", "--layers", "0"],
    ],
)
def test_pcc_rejects_combined_primary_checks(extra):
    with pytest.raises(SystemExit, match="runs one of"):
        cli.main(["pcc", "no-such-export", *extra])


def test_pcc_keeps_layers_as_a_selector(monkeypatch):
    called = []
    monkeypatch.setattr(cli, "cmd_pcc", lambda a: called.append(a) or 0)
    for extra in (["--spec", "4", "--layers", "0"], ["--verify", "4", "--layers", "0"]):
        assert cli.main(["pcc", "x", *extra]) == 0
    assert len(called) == 2


def test_pcc_sizes_the_cache_without_an_unused_k(monkeypatch, fake_ttnn):
    from tensix_runner import device, export, models, pcc

    class Stop(Exception):
        pass

    seen = {}

    def load(ex, dev, **kw):
        seen.update(kw)
        raise Stop

    ex = SimpleNamespace(close=lambda: None, text_config={"num_hidden_layers": 2}, formats=[])
    monkeypatch.setattr(export, "Export", lambda path: ex)
    monkeypatch.setattr(device, "open_device", lambda *a, **k: object())
    monkeypatch.setattr(device, "info", lambda dev: "fake")
    monkeypatch.setattr(models, "load", load)
    monkeypatch.setattr(pcc, "prompt_tokens", lambda ex, n: [1] * n)
    with pytest.raises(Stop):
        cli.main(["pcc", "x", "--greedy", "1", "--k", "1000000"])
    assert seen["max_seq"] == 256, seen


def test_bench_warms_every_shape_and_a_decode_before_timing(monkeypatch, fake_ttnn):
    from tensix_runner import export

    events = []

    class M:
        def prefill(self, ids):
            events.append(("prefill", len(ids)))
            return 1

        def decode(self, t, pos):
            events.append(("decode", pos))
            return 1

    clock = iter(range(1000))
    monkeypatch.setattr(cli.time, "perf_counter", lambda: next(clock))
    ex = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(export, "Export", lambda path: ex)
    tok = SimpleNamespace(encode=lambda *a, **k: SimpleNamespace(ids=[1] * 600))
    monkeypatch.setattr(g, "tokenizer", lambda ex: tok)
    monkeypatch.setattr(cli, "_open_model", lambda a, ex=None: (ex, object(), M()))
    cli.main(["bench", "x", "--pp", "64,512", "--tg", "2", "--repeat", "1"])
    warm = events[:4]
    assert [e[0] for e in warm] == ["prefill", "prefill", "prefill", "decode"], events
    assert {e[1] for e in warm[:2]} == {64, 512}


def test_bench_reads_three_different_texts(monkeypatch, fake_ttnn, capsys, tmp_path):
    from tensix_runner import export

    seen = []
    model = SimpleNamespace(
        prefill=lambda ids: seen.append(tuple(ids)) or 1, decode=lambda t, pos: 1
    )
    ex = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(export, "Export", lambda path: ex)
    tok = SimpleNamespace(encode=lambda text, **k: SimpleNamespace(ids=[ord(c) for c in text]))
    monkeypatch.setattr(g, "tokenizer", lambda ex: tok)
    monkeypatch.setattr(cli, "_open_model", lambda a, ex=None: (ex, object(), model))
    cli.main(["bench", "x", "--pp", "512", "--tg", "1", "--repeat", "3"])
    # every text once untimed, then each in turn: a text must not compile inside a timed run
    assert len(set(seen[:3])) == 3 and seen[4:7] == seen[:3]
    assert "| 3 |" in capsys.readouterr().out
    mine = tmp_path / "mine.txt"
    mine.write_text("abc" * 10)
    seen.clear()
    cli.main(["bench", "x", "--pp", "64", "--tg", "1", "--repeat", "2", "--text", str(mine)])
    assert seen[0] == seen[2] == tuple(ord(c) for c in ("abc" * 10 + "\n\n") * 3)[:64]
    assert str(mine) in capsys.readouterr().out


def test_bench_texts_reach_the_longest_depth():
    for text in cli._bench_texts(None, 32768):
        assert len(text) >= 8 * 32768


# device ----------------------------------------------------------------------------------------


def _ttnn():
    return pytest.importorskip("ttnn")


@pytest.mark.device
def test_decode_sharding_follows_the_device_grid(device):
    import ttnn

    from tensix_runner.models.qwen3 import Qwen3

    grid = device.compute_with_storage_grid_size()
    users = min(32, grid.x * grid.y)
    me = SimpleNamespace(_mcs={}, device=device, cfg=SimpleNamespace(head_dim=128, heads=32))
    configs = Qwen3.decode_configs(me, users)  # 32 users reach past a grid of fewer columns
    assert configs["users"] == users
    import torch

    t = ttnn.from_torch(
        torch.zeros(1, 1, users * 32, 128),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    sharded = ttnn.to_memory_config(t, configs["heads"])  # fails on cores outside the grid
    assert sharded.is_sharded()


@pytest.mark.device
def test_user_grid_is_row_major_over_the_device(device):
    from tensix_runner import ops

    grid = device.compute_with_storage_grid_size()
    for users in (1, grid.x - 1, grid.x, grid.x + 3, grid.x * grid.y):
        assert ops.user_grid(device, users).num_cores() == users, users
    ranges = ops.user_grid(device, grid.x + 3).ranges()
    ends = sorted((r.start.x, r.start.y, r.end.x, r.end.y) for r in ranges)
    assert ends == [(0, 0, grid.x - 1, 0), (0, 1, 2, 1)], ends  # a whole row, then 3 cores
    for users in (0, grid.x * grid.y + 1):
        with pytest.raises(ValueError, match="do not fit"):
            ops.user_grid(device, users)


def test_compute_config_is_made_once():
    _ttnn()
    from tensix_runner import ops

    assert ops.compute_config("hifi4") is ops.compute_config("hifi4")
    assert ops.compute_config("hifi2") is not ops.compute_config("hifi4")


# the matmul accumulation follows the device ---------------------------------------------------


def test_matmul_accumulation_is_per_device(fake_ttnn, monkeypatch):
    """A second device on another arch does not change the first one's matmul configs."""
    from tensix_runner import ops

    monkeypatch.setenv("TT_METAL_SIMULATOR", "/path/to/libttsim.so")
    monkeypatch.setattr(ops, "_CONFIGS", {})
    fake_ttnn.device.Arch.WORMHOLE_B0 = "wh"
    fake_ttnn.WormholeComputeKernelConfig.side_effect = lambda **kw: SimpleNamespace(**kw)
    wh, bh = SimpleNamespace(arch=lambda: "wh"), SimpleNamespace(arch=lambda: "bh")
    assert ops.compute_config("hifi4", matmul=True, device=wh).fp32_dest_acc_en is False
    assert ops.compute_config("hifi4", matmul=True, device=bh).fp32_dest_acc_en is True
    assert ops.compute_config("hifi4", matmul=True, device=wh).fp32_dest_acc_en is False
    assert ops.compute_config("hifi4").fp32_dest_acc_en is True


def test_linear_takes_the_accumulation_from_its_input(fake_ttnn, monkeypatch):
    from tensix_runner import ops

    seen = []
    monkeypatch.setattr(
        ops, "compute_config", lambda f, matmul=False, device=None: seen.append(device)
    )
    dev = object()
    ops.linear(SimpleNamespace(device=lambda: dev), object())
    assert seen == [dev]


# traced decode across prompts ----------------------------------------------------------------


def test_prefill_releases_the_decode_trace(fake_ttnn):
    """A live trace keeps the addresses of the buffers its capture freed, so a prefill (which
    allocates) must release it first; the next traced decode captures again."""
    from tensix_runner.models.qwen3 import Qwen3

    m = Qwen3.__new__(Qwen3)
    m.device, m._memory, m.cfg = object(), None, SimpleNamespace(dim=64)
    inputs = [object(), object(), object()]
    m._trace, m._trace_in, m._trace_out = 7, list(inputs), object()
    m.embed = m.ids = lambda *a, **k: object()
    m.prefill_layers = lambda x: x
    m.greedy = lambda row, rows: [3]
    assert m.prefill([1, 2]) == 3
    fake_ttnn.release_trace.assert_called_once_with(m.device, 7)
    assert [c.args[0] for c in fake_ttnn.deallocate.call_args_list[: len(inputs)]] == inputs
    assert m._trace is None and m._trace_in is None and m._trace_out is None
    fake_ttnn.release_trace.reset_mock()
    m.prefill([1])  # nothing live: nothing to release
    fake_ttnn.release_trace.assert_not_called()
