# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Synthetic GigaChat4 checkpoint, packed projections, and generation entry points."""

import json
import sys
from contextlib import closing
from types import SimpleNamespace

import pytest
import torch
from conftest import write_export

from tensix_runner import cli, generate, models, pcc
from tensix_runner.bfp import bfp, on_grid
from tensix_runner.cli import _text_sampling
from tensix_runner.export import Export, ExportError
from tensix_runner.models.gigachat4 import split_gdn_weights
from tensix_runner.models.gigachat4_export import Config, dram_budget, layer_shapes, norm_shapes
from tensix_runner.serve_worker import _parse_request, _Worker


@pytest.fixture
def gigachat4_export(tmp_path):
    return make_gigachat4_export(tmp_path)


@pytest.fixture(scope="module")
def gigachat4_load_export(tmp_path_factory):
    return make_gigachat4_export(tmp_path_factory.mktemp("gigachat4-load"))


def make_gigachat4_export(tmp_path, layers=2):
    cfg = {
        "model_type": "gigachat4",
        "hidden_size": 64,
        "vocab_size": 64,
        "num_hidden_layers": layers,
        "max_position_embeddings": 128,
        "full_attention_layers": list(range(1, layers)),
        "dense_attention_layers": [],
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "intermediate_size": 96,
        "moe_intermediate_size": 32,
        "first_k_dense_replace": 1,
        "n_shared_experts": 1,
        "n_routed_experts": 32,
        "num_experts_per_tok": 4,
        "q_lora_rank": 64,
        "kv_lora_rank": 32,
        "qk_rope_head_dim": 32,
        "qk_nope_head_dim": 32,
        "v_head_dim": 32,
        "gated_attention": True,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_sigmoid_gate_scale": 2.0,
        "index_topk": 4,
        "index_n_heads": 4,
        "index_head_dim": 64,
        "rope_interleave": True,
        "use_mla_scaling_factor": True,
        "swiglu_limit": 10.0,
        "final_logit_softcapping": 30.0,
    }
    rng = torch.Generator().manual_seed(17)
    c = Config(cfg)
    tensors, formats = {}, {}

    def rand(shape):
        return torch.randn(shape, generator=rng).mul(0.1).bfloat16()

    for i in range(c.layers):
        matrices, aux = layer_shapes(c, i)
        formats[str(i)] = {}
        for key, shape in matrices.items():
            fmt = "bfp4" if key.startswith("mlp.experts.") else "bfp8"
            formats[str(i)][key] = {"format": fmt, "online": False}
            stored = bfp(rand(shape).float().T.contiguous(), {"bfp4": 3, "bfp8": 7}[fmt]).T
            tensors[f"model.layers.{i}.{key}.weight"] = stored.contiguous().bfloat16()
        for key, shape in aux.items():
            value = (
                torch.ones(shape, dtype=torch.bfloat16)
                if "norm" in key and len(shape) == 1
                else rand(shape)
            )
            tensors[f"model.layers.{i}.{key}"] = value
    for key, shape in norm_shapes("model.norm", c.dim).items():
        tensors[key] = rand(shape)
    tensors["model.embed_tokens.weight"] = rand((c.vocab, c.dim))
    tensors["lm_head.weight"] = rand((c.vocab, c.dim))
    return write_export(tmp_path / "giga", tensors, formats, cfg)


def test_load_layout_and_formats(gigachat4_export):
    ex = Export(gigachat4_export)
    layout = ex.gigachat4
    assert (layout.cfg.mla, layout.cfg.dsa) == ({1}, {1})
    for spec in layout.selected((0, 1), True):
        spec.validate(ex)
    for _, _, fmt, name in ex.matrices():
        assert on_grid(ex.get(name), fmt)
    mixed, need, largest = dram_budget(layout, (0, 1), True, 64, 4)
    eight, _, _ = dram_budget(layout, (0, 1), True, 64, 4, experts="bfp8")
    assert 0 < largest <= mixed < need and mixed < eight


def test_sparse_row_sorts_ids_and_runs_fp32_softmax(monkeypatch):
    from tensix_runner.models.gigachat4 import MLA

    recorded = {}

    class StubTensor:
        def __init__(self, data, dtype="bf16"):
            self.data, self.dtype = data, dtype
            self.shape = tuple(data.shape)

        def __mul__(self, scale):
            return StubTensor(self.data * scale, self.dtype)

    def _sort(t, descending=False, stable=True):
        recorded["sort_desc"] = descending
        return StubTensor(t.data.sort(dim=-1, descending=descending).values, t.dtype), None

    def _embedding(ids, table, layout=None):
        recorded["embed_ids"] = ids.data.tolist()
        return StubTensor(table.data[ids.data.long()])

    def _matmul(a, b, compute_kernel_config=None, dtype=None):
        recorded.setdefault("matmul_dtypes", []).append((a.dtype, b.dtype, dtype))
        return StubTensor(torch.matmul(a.data.float(), b.data.float()), dtype or a.dtype)

    def _softmax(t, dim=-1, numeric_stable=False, compute_kernel_config=None):
        recorded.update(softmax_dtype=t.dtype, numeric_stable=numeric_stable)
        return StubTensor(torch.softmax(t.data.float(), dim=dim), t.dtype)

    tt = SimpleNamespace(
        float32="fp32",
        uint32="u32",
        bfloat16="bf16",
        ROW_MAJOR_LAYOUT="rm",
        TILE_LAYOUT="tile",
        typecast=lambda t, dt: StubTensor(t.data, dt),
        sort=_sort,
        to_layout=lambda t, layout: t,
        reshape=lambda t, shape: StubTensor(t.data.reshape(shape), t.dtype),
        embedding=_embedding,
        transpose=lambda t, a, b: StubTensor(t.data.transpose(a, b), t.dtype),
        matmul=_matmul,
        softmax=_softmax,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(
        "tensix_runner.models.gigachat4.ops.compute_config", lambda *a, **k: "hifi4"
    )

    mla = object.__new__(MLA)
    mla.topk, mla.cache_width, mla.scale = 4, 8, 0.5
    mla.model = SimpleNamespace(compute="c")
    mla.select = lambda iq, w, rows, n: StubTensor(torch.tensor([[[[9.0, 2.0, 7.0, 4.0]]]]), "fp32")
    mla.expand = lambda picked: (
        StubTensor(torch.ones(1, 2, 4, 4), "bf16"),
        StubTensor(torch.ones(1, 2, 4, 4), "bf16"),
    )
    mla.join_heads = lambda out: out

    q = StubTensor(torch.ones(1, 1, 2, 4), "bf16")
    rows = StubTensor(torch.zeros(1, 1, 10, 8), "bf16")
    mla.sparse_row(q, None, StubTensor(torch.ones(1, 1, 1, 1), "bf16"), rows, 10)
    assert recorded["sort_desc"] is False
    assert recorded["embed_ids"] == [[2.0, 4.0, 7.0, 9.0]]
    assert recorded["softmax_dtype"] == "fp32"
    assert recorded["numeric_stable"] is True
    assert recorded["matmul_dtypes"] == [("bf16", "bf16", "fp32"), ("bf16", "bf16", None)]


@pytest.mark.parametrize("resident", [(1,), ()])
@pytest.mark.parametrize("options", [{}, {"layers": None, "head": True, "trace": False}])
@pytest.mark.parametrize("need,largest,free,contiguous", [(5, 1, 4, 3), (4, 3, 4, 2)])
def test_load_streams_when_whole_model_does_not_fit(
    gigachat4_load_export, monkeypatch, capsys, need, largest, free, contiguous, resident, options
):
    from tensix_runner.models import gigachat4, gigachat4_stream

    ex = Export(gigachat4_load_export)
    device = object()
    gib, banks = 1024**3, 4
    view = SimpleNamespace(
        total_bytes_free_per_bank=free * gib,
        largest_contiguous_bytes_free_per_bank=contiguous * gib,
    )
    dram = object()

    def memory_view(dev, buffer):
        assert dev is device and buffer is dram
        return view

    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        SimpleNamespace(BufferType=SimpleNamespace(DRAM=dram), get_memory_view=memory_view),
    )
    monkeypatch.setattr(gigachat4_stream.kernels, "enabled", lambda: False)
    monkeypatch.setattr(gigachat4_stream, "info", lambda dev: SimpleNamespace(dram_banks=banks))
    budgets, choices = [], []

    def budget(*args):
        budgets.append(args)
        return 0, need * gib, largest * gib

    def choose(*args):
        choices.append(args)
        return resident

    monkeypatch.setattr(gigachat4_stream, "dram_budget", budget)
    monkeypatch.setattr(gigachat4_stream, "resident_layers", choose)
    monkeypatch.setattr(gigachat4, "GigaChat4", lambda *args, **kw: pytest.fail("whole model"))
    monkeypatch.setattr(gigachat4_stream, "StreamedGigaChat4", lambda *args: args)
    result = models.load(ex, device, max_seq=64, **options)
    assert result == (ex, device, 64, resident)
    assert budgets == [(ex.gigachat4, (0, 1), True, 64, banks)]
    assert choices == [(ex.gigachat4, 64, banks, free * gib, contiguous * gib)]
    detail = (
        f"; largest allocation needs {largest:.2f} GiB per bank, {contiguous:.2f} GiB contiguous"
        if largest > contiguous
        else ""
    )
    assert capsys.readouterr().err == (
        f"gigachat4: {len(resident)} of 2 layers resident, "
        f"{2 - len(resident)} streamed from host each step "
        f"(the folder needs {need * banks:.2f} GiB of device DRAM, "
        f"{free * banks:.2f} GiB free{detail})\n"
    )


def test_load_whole_model_when_dram_fits(gigachat4_load_export, monkeypatch, capsys):
    from tensix_runner.models import gigachat4, gigachat4_stream

    ex, device = Export(gigachat4_load_export), object()
    view = SimpleNamespace(total_bytes_free_per_bank=20, largest_contiguous_bytes_free_per_bank=10)
    ttnn = SimpleNamespace(BufferType=SimpleNamespace(DRAM=0), get_memory_view=lambda *_: view)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(
        gigachat4_stream.kernels, "enabled", lambda: pytest.fail("streaming selected")
    )
    monkeypatch.setattr(gigachat4_stream, "info", lambda _: SimpleNamespace(dram_banks=4))
    monkeypatch.setattr(gigachat4_stream, "dram_budget", lambda *_: (0, 20, 10))
    monkeypatch.setattr(
        gigachat4_stream, "resident_layers", lambda *_: pytest.fail("streaming selected")
    )
    monkeypatch.setattr(gigachat4, "GigaChat4", lambda e, d, **kw: (e, d, kw))
    assert models.load(ex, device, max_seq=64, trace=False) == (
        ex,
        device,
        {"max_seq": 64, "trace": False},
    )
    assert capsys.readouterr().err == ""


def test_load_streaming_needs_room_for_a_layer(gigachat4_load_export, monkeypatch, capsys):
    from tensix_runner.models import gigachat4_stream

    gib = 1024**3
    view = SimpleNamespace(
        total_bytes_free_per_bank=3 * gib, largest_contiguous_bytes_free_per_bank=2 * gib
    )
    ttnn = SimpleNamespace(BufferType=SimpleNamespace(DRAM=0), get_memory_view=lambda *_: view)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(gigachat4_stream.kernels, "enabled", lambda: False)
    monkeypatch.setattr(gigachat4_stream, "info", lambda _: SimpleNamespace(dram_banks=4))
    monkeypatch.setattr(gigachat4_stream, "dram_budget", lambda *_: (0, 4 * gib, gib))
    with pytest.raises(ValueError, match="needs DRAM for the head, rotary tables and a layer"):
        models.load(Export(gigachat4_load_export), None, max_seq=64)
    assert capsys.readouterr().err == ""


def test_load_refuses_kernels_with_streaming(gigachat4_load_export, monkeypatch, capsys):
    from tensix_runner.models import gigachat4_stream

    view = SimpleNamespace(total_bytes_free_per_bank=20, largest_contiguous_bytes_free_per_bank=10)
    ttnn = SimpleNamespace(BufferType=SimpleNamespace(DRAM=0), get_memory_view=lambda *_: view)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(gigachat4_stream, "info", lambda _: SimpleNamespace(dram_banks=4))
    monkeypatch.setattr(gigachat4_stream, "dram_budget", lambda *_: (0, 21, 10))
    monkeypatch.setattr(gigachat4_stream.kernels, "enabled", lambda: True)
    with pytest.raises(NotImplementedError, match="--kernels with layer streaming"):
        models.load(Export(gigachat4_load_export), None, max_seq=64)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("selection", [{"layers": [0]}, {"layers": []}, {"head": False}])
def test_load_selected_layers_keeps_dram_error(
    gigachat4_load_export, monkeypatch, capsys, selection
):
    from tensix_runner.models import gigachat4, gigachat4_stream

    ex, device = Export(gigachat4_load_export), object()
    view = SimpleNamespace(total_bytes_free_per_bank=20, largest_contiguous_bytes_free_per_bank=10)
    ttnn = SimpleNamespace(BufferType=SimpleNamespace(DRAM=0), get_memory_view=lambda *_: view)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(gigachat4, "info", lambda _: SimpleNamespace(dram_banks=4))
    monkeypatch.setattr(gigachat4, "dram_budget", lambda *_: (0, 21, 10))
    monkeypatch.setattr(gigachat4_stream, "info", lambda _: pytest.fail("streaming considered"))
    with pytest.raises(ValueError, match="gigachat4: requires 84 DRAM bytes"):
        models.load(ex, device, max_seq=64, **selection)
    assert capsys.readouterr().err == ""


def test_load_refuses_trace_before_streaming(gigachat4_load_export, monkeypatch):
    from tensix_runner.models import gigachat4_stream

    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    monkeypatch.setattr(gigachat4_stream, "info", lambda _: pytest.fail("streaming considered"))
    with pytest.raises(NotImplementedError, match="gigachat4: traced decode"):
        models.load(Export(gigachat4_load_export), None, max_seq=64, trace=True)


@pytest.mark.parametrize("max_seq", [0, 129, True, 1.5])
def test_load_keeps_invalid_context_error(gigachat4_load_export, monkeypatch, max_seq):
    from tensix_runner.models import gigachat4_stream

    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    monkeypatch.setattr(gigachat4_stream, "info", lambda _: pytest.fail("streaming considered"))
    with pytest.raises(ValueError, match="outside 1..128"):
        models.load(Export(gigachat4_load_export), None, max_seq=max_seq)


@pytest.mark.parametrize("option", ["bfp4_lofi", "head_lofi", "topk_swar", "passes", "kernels"])
def test_load_refuses_unsupported_options(gigachat4_load_export, option):
    with pytest.raises(NotImplementedError, match=option.replace("_", "-")):
        models.load(Export(gigachat4_load_export), None, **{option: True})


@pytest.mark.parametrize("flags", [["--layers", "1", "--greedy", "1"], ["--drift"]])
def test_pcc_inspection_keeps_all_layers_resident(gigachat4_load_export, monkeypatch, flags):
    from tensix_runner import device

    dev = object()
    monkeypatch.delenv("TENSIX_KERNELS", raising=False)
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_device=lambda _: None))
    monkeypatch.setattr(device, "open_device", lambda *args, **kw: dev)
    monkeypatch.setattr(device, "info", lambda _: "stub device")

    def check_load(export, device, **kw):
        assert device is dev
        assert tuple(kw["layers"]) == (0, 1)
        raise ValueError("whole model selected")

    monkeypatch.setattr(models, "load", check_load)
    with pytest.raises(ValueError, match="whole model selected"):
        cli.main(
            [
                "pcc",
                str(gigachat4_load_export),
                "--prompt-ids",
                "1,2,3,4",
                "--prefill",
                "2",
                "--decode",
                "0",
                *flags,
            ]
        )


def test_fused_gdn_row_order_preserves_grid(gigachat4_export):
    ex = Export(gigachat4_export)
    c = ex.gigachat4.cfg
    qkvz, ba = (
        ex.get(f"model.layers.0.self_attn.in_proj_{name}.weight") for name in ("qkvz", "ba")
    )
    qkv, z, ab = split_gdn_weights(c, qkvz, ba)
    assert on_grid(qkv, "bfp8") and on_grid(z, "bfp8")
    # Applying the packed matrices to a row reproduces upstream's grouping and BA order.
    x = torch.arange(c.dim).float()
    values = (qkvz.float() @ x).reshape(c.k_heads, -1)
    q, k, v, g = values.split((32, 32, 64, 64), dim=1)
    want_b, want_a = (ba.float() @ x).reshape(c.k_heads, -1).chunk(2, dim=1)
    torch.testing.assert_close(qkv.float() @ x, torch.cat([p.flatten() for p in (q, k, v)]))
    torch.testing.assert_close(z.float() @ x, g.flatten())
    torch.testing.assert_close(ab.float() @ x, torch.cat([want_a.flatten(), want_b.flatten()]))


def test_duplicate_manifest_key(gigachat4_export):
    path = gigachat4_export / "quant4.json"
    path.write_text(
        path.read_text().replace('"lm_head": "bf16"', '"lm_head": "bf16", "lm_head": "bfp8"')
    )
    with pytest.raises(ExportError, match="duplicate"):
        Export(gigachat4_export)


def test_chat_template_loop_control(gigachat4_export):
    (gigachat4_export / "tokenizer_config.json").write_text("{}")
    (gigachat4_export / "chat_template.jinja").write_text(
        "{% for msg in messages %}{{ msg.content }}{% break %}{% endfor %}"
    )
    ex = Export(gigachat4_export)
    msgs = [{"role": "user", "content": "first"}, {"role": "user", "content": "second"}]
    assert generate.chat_prompt(ex, msgs) == "first"


def test_chat_modes_and_second_turn(gigachat4_export, monkeypatch):
    (gigachat4_export / "tokenizer_config.json").write_text("{}")
    (gigachat4_export / "chat_template.jinja").write_text(
        "{% for msg in messages %}{{ msg.role }}:"
        "{% if msg.role == 'assistant' %}<think>{{ msg.reasoning_content | default('') }}"
        "</think>{% endif %}{{ msg.content }}\n{% endfor %}"
        "assistant:<think>{% if not reasoning %}</think>{% endif %}"
    )
    ex = Export(gigachat4_export)
    first = [{"role": "user", "content": "France?"}]
    assert generate.chat_prompt(ex, first, thinking=True).endswith("<think>")
    assert generate.chat_prompt(ex, first, thinking=False).endswith("<think></think>")

    class Tokenizer:
        def __init__(self):
            self.ids = {"<think>": 1, "</think>": 3}
            self.text = {2: "reason", 4: "\n\nParis"}

        def encode(self, prompt, **_):
            rendered.append(prompt)
            return SimpleNamespace(ids=[5])

        def decode(self, ids):
            return "".join(self.text.get(i, "") for i in ids)

        def token_to_id(self, token):
            return self.ids.get(token)

    rendered = []
    tok = Tokenizer()
    assert generate.gigachat4_reply(tok, [2], (), True) == {
        "role": "assistant",
        "content": "",
        "reasoning_content": "reason",
    }
    turns = iter(("France?", "Japan?"))

    def user_input(_):
        try:
            return next(turns)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", user_input)
    monkeypatch.setattr(cli, "_generation_export", lambda _: ex)
    monkeypatch.setattr(cli, "_open_model", lambda *_: (ex, None, object()))
    monkeypatch.setattr(generate, "tokenizer", lambda _: tok)
    monkeypatch.setattr(generate, "generate", lambda *_: ([2, 3, 4, 9], 1.0, 1.0))
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_device=lambda _: None))
    args = SimpleNamespace(system=None, think=True, do_sample=False, max_new=4, trace=False)
    assert cli.cmd_chat(args) == 0
    assert rendered == [
        "user:France?\nassistant:<think>",
        "user:France?\nassistant:<think>reason</think>Paris\nuser:Japan?\nassistant:<think>",
    ]


def test_pcc_prompt_ids_reach_the_native_boundaries(gigachat4_export, tmp_path):
    ex = Export(gigachat4_export)
    ids = tmp_path / "ids.json"
    tokens = [i % 64 for i in range(4097)]
    ids.write_text(json.dumps(tokens))
    assert pcc.prompt_tokens(ex, 4097, f"@{ids}") == tokens
    assert pcc.prompt_tokens(ex, 2, "3,2,1") == [3, 2]
    with pytest.raises(ValueError, match="need 4098"):
        pcc.prompt_tokens(ex, 4098, f"@{ids}")
    with pytest.raises(ValueError, match="0..63"):
        pcc.prompt_tokens(ex, 1, "64")


def test_dram_taps_are_fp32(gigachat4_export, monkeypatch):
    from math import ceil

    layout = Export(gigachat4_export).gigachat4
    banks = 8
    before = dram_budget(layout, [0], False, 64, banks)[0]
    selected = layout.selected
    monkeypatch.setattr(
        layout,
        "selected",
        lambda *args: (s for s in selected(*args) if not s.name.endswith("conv1d.weight")),
    )
    without = dram_budget(layout, [0], False, 64, banks)[0]
    assert before - without == ceil(ceil(layout.cfg.conv_dim / 32) / banks) * 4096 * layout.cfg.conv


def test_giga_context_error(gigachat4_export, monkeypatch):
    from tensix_runner.models import gigachat4

    mem = SimpleNamespace(
        total_bytes_free_per_bank=10**9, largest_contiguous_bytes_free_per_bank=10**9
    )
    ttnn = SimpleNamespace(BufferType=SimpleNamespace(DRAM=0), get_memory_view=lambda *_: mem)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(gigachat4, "info", lambda _: SimpleNamespace(dram_banks=8))
    monkeypatch.setattr(gigachat4.ops, "compute_config", lambda **_: None)
    model = gigachat4.GigaChat4(Export(gigachat4_export), None, max_seq=32, layers=[], head=False)
    with pytest.raises(ValueError, match="exceed max_seq 32"):
        generate.generate(model, [1] * 32, 2)


def test_gdn_l2_rounds_each_bf16_operation(monkeypatch):
    from tensix_runner.models.gigachat4 import GigaDeltaNet

    ttnn = SimpleNamespace(
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        multiply=torch.multiply,
        reshape=torch.reshape,
        rms_norm=lambda x, epsilon, **_: (
            x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + epsilon)
        ).bfloat16(),
        rsqrt=torch.rsqrt,
        square=torch.square,
        sum=torch.sum,
        typecast=lambda x, dtype: x.to(dtype),
    )
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr("tensix_runner.ops.compute_config", lambda *_: None)
    x = torch.randn(1, 1, 2, 64, generator=torch.Generator().manual_seed(12)).bfloat16()
    qk = x.reshape(1, 2, 2, 32)
    expected = qk * torch.rsqrt((qk * qk).sum(-1, keepdim=True) + 1e-6)
    got = GigaDeltaNet._l2(None, x, heads=2, rows=2)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)


@pytest.fixture
def packed_gigachat4(gigachat4_export, tmp_path):
    packed = pytest.importorskip("tensix_bfp.packed")
    out = tmp_path / "packed"
    packed.pack(gigachat4_export, out)
    return out


def test_packed_gigachat4_logical_exactness(gigachat4_export, packed_gigachat4):
    plain, tiled = Export(gigachat4_export), Export(packed_gigachat4)
    assert tiled.records
    assert tiled.weight_map.keys() == plain.weight_map.keys()
    for spec in tiled.gigachat4.selected([0, 1], True):
        spec.validate(tiled)
        torch.testing.assert_close(tiled.get(spec.name), plain.get(spec.name), atol=0, rtol=0)
    path = packed_gigachat4 / "tensix_pack.json"
    manifest = json.loads(path.read_text())
    rec = next(iter(manifest["tensors"].values()))
    rec["stored_shape"][0] += 32
    path.write_text(json.dumps(manifest))
    with pytest.raises(ExportError, match="disagrees with the logical tensor spec"):
        Export(packed_gigachat4)


def test_opt_in_sampling(gigachat4_export, monkeypatch):
    ex = Export(gigachat4_export)
    request = {
        "type": "generate",
        "id": "giga",
        "tokens": [2],
        "stop_ids": [],
        "max_new": 3,
        "do_sample": True,
        "top_k": 8,
        "top_p": 0.9,
        "seed": 42,
    }
    kind, parsed = _parse_request(json.dumps(request).encode())
    assert kind == "request"
    settings = generate.sampling_options(ex, None, 8, 42, 0.9, do_sample=True)
    assert (settings.top_k, settings.top_p, settings.seed) == (8, 0.9, 42)
    args = SimpleNamespace(do_sample=True, temperature=None, top_k=8, top_p=0.9, seed=42)
    assert _text_sampling(ex, args) == {"sampling": settings}

    class Model:
        max_seq = 32

        def sampler(self, options):
            assert options == settings
            return iter([8, 3, 7]).__next__

        def prefill(self, tokens, *, sample):
            assert tokens == [2]
            return sample()

        def decode(self, token, pos, *, sample):
            assert (token, pos) in ((8, 1), (3, 2))
            return sample()

    assert generate.generate(Model(), [2], 3, sampling=settings)[0] == [8, 3, 7]
    worker = _Worker(None)
    worker.model, worker.export, worker.vocab_size = Model(), ex, 64
    worker.queued_ids["giga"] = 1
    frames = []
    monkeypatch.setattr(worker, "_send", frames.append)
    reply = worker._generate(parsed)
    assert (reply["type"], reply["n_new"]) == ("done", 3)
    assert [frame["t"] for frame in frames] == [8, 3, 7]
    assert generate.sampling_options(ex, 0) is None
    with pytest.raises(ValueError, match="temperature"):
        generate.sampling_options(ex, -1)


@pytest.mark.device
@pytest.mark.parametrize("tiles", [False, True])
def test_tiny_device_generation_and_packing(gigachat4_export, device, tiles, request):
    from tensix_runner import weights

    ex = Export(request.getfixturevalue("packed_gigachat4") if tiles else gigachat4_export)
    model = models.load(ex, device, max_seq=32)
    c = model.cfg
    prefix = "model.layers.0.self_attn."
    expected = split_gdn_weights(
        c, ex.get(prefix + "in_proj_qkvz.weight"), ex.get(prefix + "in_proj_ba.weight")
    )
    gdn = model.layers[0].attn
    for resident, want in zip((gdn.wqkv, gdn.wz, gdn.wab), expected, strict=True):
        torch.testing.assert_close(weights.unpack(resident), want.T.float(), atol=0, rtol=0)
    moe = model.layers[1].mlp
    for proj, packed in zip(("gate", "up", "down"), (moe.gate, moe.up, moe.down), strict=True):
        want = torch.stack(
            [
                ex.get(f"model.layers.1.mlp.experts.{e}.{proj}_proj.weight").T
                for e in range(c.experts)
            ]
        )
        torch.testing.assert_close(weights.unpack(packed)[0], want.float(), atol=0, rtol=0)
    prompt = [1, 2, 3, 4, 5]
    greedy, *_ = generate.generate(model, prompt, 3)
    assert all(0 <= token < c.vocab for token in greedy) and len(greedy) == 3
    options = generate.Sampling(1.0, 8, 17, top_p=0.9)
    sampled, *_ = generate.generate(model, prompt, 3, sampling=options)
    assert all(0 <= token < c.vocab for token in sampled) and len(sampled) == 3
    assert generate.generate(model, prompt, 3, sampling=options)[0] == sampled


@pytest.mark.device
def test_top_k_one_keeps_tied_bf16_logits(device, monkeypatch):
    import ttnn

    from tensix_runner.models.gigachat4 import GigaChat4

    model = object.__new__(GigaChat4)
    model.device, model.cfg = device, SimpleNamespace(vocab=64)
    scores = torch.zeros(1, 1, 1, 64, dtype=torch.bfloat16)
    scores[..., [4, 33]] = 2
    logits = ttnn.from_torch(scores, layout=ttnn.TILE_LAYOUT, device=device)
    model.logits = lambda _: logits
    draws = iter((0.25, 0.75))
    monkeypatch.setattr(
        ttnn,
        "rand",
        lambda shape, dev, dtype, seed: ttnn.full(
            shape, next(draws), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev
        ),
    )
    sample = model.sampler(generate.Sampling(1.0, 1, 17))
    assert [sample(None), sample(None)] == [4, 33]


@pytest.mark.device
def test_streamed_generation_keeps_layer_state(device, monkeypatch, tmp_path):
    import ttnn

    from tensix_runner.models.gigachat4_stream import StreamedGigaChat4

    def continuation(model, prompt):
        rows = []
        logits = model.logits

        def record(x):
            row = logits(x)
            rows.append(ttnn.to_torch(row))
            return row

        with monkeypatch.context() as patch:
            patch.setattr(model, "logits", record)
            ids, *_ = generate.generate(model, prompt, 3)
        return ids, torch.stack(rows)

    root = make_gigachat4_export(tmp_path, layers=3)
    with closing(Export(root)) as export:
        full = models.load(export, device, max_seq=32)
        streamed = StreamedGigaChat4(export, device, max_seq=32, resident=(1,))
        for prompt in ([1, 2, 3, 4, 5], [6, 7, 8]):
            want, want_logits = continuation(full, prompt)
            got, got_logits = continuation(streamed, prompt)
            assert got == want
            torch.testing.assert_close(got_logits, want_logits, rtol=0, atol=0)


def test_eager_gdn_rotates_original_rows_and_reseeds(monkeypatch):
    from tensix_runner.models.gigachat4 import GigaDeltaNet

    gdn = object.__new__(GigaDeltaNet)
    gdn.model = SimpleNamespace(cfg=SimpleNamespace(conv=4))
    gdn.conv_dim = 32
    gdn.conv_state = [torch.zeros(1, 1, 1, 32, dtype=torch.bfloat16) for _ in range(3)]
    gdn._convolve = lambda window: torch.cat(window, dim=2)
    inputs = [torch.full_like(gdn.conv_state[0], i) for i in range(1, 10)]
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    for i, row in enumerate(inputs):
        out = gdn._conv_decode(row)
        assert out[0, 0, :, 0].tolist() == [max(0, j) for j in range(i - 2, i + 2)]
        assert gdn.conv_state[-1] is row
    tt = SimpleNamespace(
        TILE_LAYOUT=0,
        zeros_like=torch.zeros_like,
        to_layout=lambda x, layout: x,
        slice=lambda x, lo, hi: x[:, :, lo[2] : hi[2]],
        copy=lambda x, dest: dest.copy_(x),
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    gdn._seed_history(torch.full_like(inputs[0], 42), 1)
    assert gdn._conv_decode(inputs[0])[0, 0, :, 0].tolist() == [0, 0, 42, 1]


@pytest.mark.parametrize("planned", [False, True])
def test_gated_residual_bf16_order_and_placement(monkeypatch, planned):
    from tensix_runner.models import gigachat4 as g

    mem = []
    tt = SimpleNamespace(
        L1_MEMORY_CONFIG="l1",
        DRAM_MEMORY_CONFIG="dram",
        float32=torch.float32,
        bfloat16=torch.bfloat16,
    )

    def placed(fn):
        def execute(*args, memory_config):
            mem.append(memory_config)
            return fn(*args)

        return execute

    tt.typecast = placed(lambda x, dt: x.to(dt))
    tt.add, tt.multiply = placed(torch.add), placed(torch.mul)
    tt.sigmoid, tt.silu = placed(torch.sigmoid), placed(torch.nn.functional.silu)
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(g, "decode_planned", lambda: planned)
    monkeypatch.setattr(g.ops, "rows", lambda x, n: x)
    monkeypatch.setattr(g.ops, "rms_norm", lambda x, w, eps, mc: mem.append((eps, mc)) or x)
    monkeypatch.setattr(g.ops, "linear", lambda x, w, mc: mem.append(mc) or (x * w))
    norm = object.__new__(g.GatedNorm)
    norm.weight, norm.eps, norm.scale, norm.up, norm.down = None, 3e-6, 1.6875, 0.75, 1.25
    layer = object.__new__(g.Layer)
    layer.post_attn = layer.pre_mlp = layer.post_mlp = norm
    layer.mlp = lambda x: x
    x = torch.linspace(-3, 3, 256, dtype=torch.bfloat16).reshape(1, 1, 1, -1)
    y = x.flip(-1) * 0.3125

    def ref(t):
        gate = (torch.nn.functional.silu(t * norm.up) * norm.down).float().sigmoid().bfloat16()
        return (t * norm.scale) * gate

    residual = x + ref(y)
    assert torch.equal(layer.finish(x, y, 1), residual + ref(ref(residual)))
    mc = "l1" if planned else "dram"
    assert set(mem) == {mc, (norm.eps, mc)} and mem.count((norm.eps, mc)) == 3


@pytest.mark.parametrize("rows,valid", [(1, 1), (32, 32), (32, 17), (64, 33)])
def test_sparse_chunks_preserve_route_mask_and_expert_order(monkeypatch, rows, valid):
    from tensix_runner.models import gigachat4_moe as g

    layer = object.__new__(g.MoE)
    layer.cfg = SimpleNamespace(experts=4, dim=32, expert=32, limit=0)
    layer.compute = layer.up_plan = layer.down_plan = None
    layer.ids = torch.arange(4).float().reshape(1, 1, 1, 4)
    layer.gate, layer.up, layer.down = 1, 2, 3
    layer.shared = torch.zeros_like
    layer.route = lambda t: (ids[:, :, : t.shape[2]], scores[:, :, : t.shape[2]])
    x = torch.ones(1, 1, rows, 32, dtype=torch.bfloat16)
    ids = torch.tensor([3, 1]).expand(1, 1, 32, 2)
    scores = torch.tensor([0.125, 0.875]).expand(1, 1, 32, 2)
    slices = []

    def project(t, w, sparsity, **kw):
        assert sparsity.flatten().tolist() == [0, 1, 0, 1]
        return (torch.arange(1, 5).bfloat16().reshape(1, 4, 1, 1) * w).expand(1, 4, 32, 32)

    def cut(t, lo, hi):
        slices.append((lo, hi))
        return t[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))]

    def resize(t, n):
        return torch.nn.functional.pad(t, (0, 0, 0, n - t.shape[-2]))

    tt = SimpleNamespace(
        transpose=torch.transpose,
        typecast=lambda t, dt: t.to(dt),
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        eq=lambda a, b: (a == b).float(),
        sum=torch.sum,
        max=torch.amax,
        to_layout=lambda t, _: t,
        ROW_MAJOR_LAYOUT=0,
        sparse_matmul=project,
        slice=cut,
        silu=torch.nn.functional.silu,
        multiply=lambda a, b, **kw: a * b,
        reshape=torch.reshape,
        permute=torch.permute,
        concat=torch.cat,
        add=torch.add,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(g.ops, "rows", resize)
    result = layer(x, valid)
    assert torch.equal(result[:, :, :valid], torch.full_like(x[:, :, :valid], 6.75))
    assert not result[:, :, valid:].count_nonzero()
    if valid == rows:
        assert len(slices) == (1 if rows == 1 else 0)
