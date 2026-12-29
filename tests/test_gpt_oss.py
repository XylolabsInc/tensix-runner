# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Sharded GPT-OSS exports on both exponent axes, YaRN, expert routing and Harmony turns."""

import json
import os
import sys
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from conftest import write_export

from tensix_runner import cli, generate, kernels, models, ops, rope, weights
from tensix_runner.bfp import MANTISSA_BITS, bfp, on_grid
from tensix_runner.export import EXPERT_DOWN, EXPERT_GU, Export, ExportError
from tensix_runner.models import gpt_oss as family
from tensix_runner.models import gpt_oss_moe as moe

CONFIG = {
    "model_type": "gpt_oss",
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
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
    "eos_token_id": 200002,
    "pad_token_id": 199999,
}


def write_gpt_export(path, fmt, *, experts=32):
    """Write two shards with independent head weights and rectangular experts on the chosen axis."""
    gen = torch.Generator().manual_seed(705)

    def rand(*shape):
        return torch.randn(shape, generator=gen).bfloat16()

    def expert(k, n):
        x = rand(experts, k, n).float()
        axis = torch.arange(n if fmt == "bfp4" else k) % 9 - 4
        scale = 2.0 ** (axis if fmt == "bfp4" else axis[:, None])
        x *= scale
        if fmt == "bfp4":
            return bfp(x.transpose(-1, -2), 3).transpose(-1, -2)
        return bfp(x, 7)

    tensors = {
        "lm_head.weight": bfp(rand(64, 128), 7).T.contiguous().bfloat16(),
        "text.embed_tokens.weight": rand(128, 64),
        "text.norm.weight": rand(64),
    }
    layers = {}
    for i in range(2):
        pre = f"text.layers.{i}."
        projs = {}
        for n, (out, k) in zip("qkvo", ((256, 64), (64, 64), (64, 64), (64, 256))):
            proj = f"self_attn.{n}_proj"
            projs[proj] = {"format": "bfp8", "online": False}
            tensors[pre + proj + ".weight"] = bfp(rand(k, out), 7).T.contiguous().bfloat16()
            tensors[pre + proj + ".bias"] = rand(out)
        for proj in (EXPERT_GU, EXPERT_DOWN):
            projs[proj] = {"format": fmt, "online": False}
        if fmt == "bfp4":
            projs["mlp.experts.routed_tokens"] = list(range(experts))
        projs["mlp.router"] = {"format": "bf16", "online": False}
        gu = torch.stack([expert(64, 96), expert(64, 96) * 0.0625], dim=-1).flatten(2)
        for name, w in (
            ("input_layernorm.weight", rand(64)),
            ("post_attention_layernorm.weight", rand(64)),
            ("self_attn.sinks", rand(4)),
            ("mlp.router.weight", rand(experts, 64)),
            ("mlp.router.bias", rand(experts)),
            (EXPERT_GU, gu),
            (EXPERT_GU + "_bias", rand(experts, 192)),
            (EXPERT_DOWN, expert(96, 64)),
            (EXPERT_DOWN + "_bias", rand(experts, 64)),
        ):
            tensors[pre + name] = w.contiguous().bfloat16()
        layers[str(i)] = projs
    return write_export(
        path,
        tensors,
        layers,
        dict(CONFIG, num_local_experts=experts),
        lm_head="bfp8",
        expert_blocks="inputs" if fmt == "bfp4" else "outputs",
    )


@pytest.fixture(scope="module")
def bfp4_checkpoint(tmp_path_factory):
    return write_gpt_export(tmp_path_factory.mktemp("bfp4"), "bfp4")


@pytest.fixture(scope="module", params=["bfp4", "bfp8"])
def checkpoint(tmp_path_factory, request):
    if request.param == "bfp4":
        return request.getfixturevalue("bfp4_checkpoint")
    return write_gpt_export(tmp_path_factory.mktemp("bfp8"), "bfp8")


def test_manifest_and_streamed_check(checkpoint, capsys):
    ex = Export(checkpoint)
    assert models.FAMILIES[ex.model_type] == "gpt_oss"
    assert ex.prefix == "text."
    assert ex.name(1, EXPERT_GU) == "text.layers.1.mlp.experts.gate_up_proj"
    assert len(list(ex.matrices({1}))) == 7
    assert all("routed_tokens" not in p for _, p, _, _ in ex.matrices())
    assert not torch.equal(ex.get(ex.embed_name), ex.get(ex.head_name))
    assert cli.main(["check", str(checkpoint), "--host", "--layers", "1"]) == 0
    assert "102 of 102 matrices exact" in capsys.readouterr().out


def test_expert_tiles(checkpoint):
    """Recover gate, up and down for every expert, then restore the export's interleaving."""
    ex = Export(checkpoint)
    fmt = ex.formats[1, EXPERT_GU]
    for e in range(32):
        recovered = {}
        for proj in (EXPERT_GU, EXPERT_DOWN):
            for name, w in moe.expert_matrices(ex, 1, e, proj):
                physical = bfp(w.T, MANTISSA_BITS[fmt])
                recovered[name] = physical.T if fmt == "bfp4" else physical
                assert not on_grid(w.T, fmt)
        gu = torch.stack([recovered["gate"], recovered["up"]], -1).flatten(-2)
        assert torch.equal(gu, ex.part(ex.name(1, EXPERT_GU))[e])
        assert torch.equal(recovered["down"], ex.part(ex.name(1, EXPERT_DOWN))[e])


@pytest.mark.device
def test_canonical_ttnn_packer(checkpoint, device):
    import ttnn

    ex = Export(checkpoint)
    for proj in (EXPERT_GU, EXPERT_DOWN):
        for kind, w in moe.expert_matrices(ex, 0, 17, proj):
            t = moe.canonical(w, ex.formats[0, proj], 0, 17, kind)
            assert torch.equal(weights.unpack(ttnn.to_device(t, device)), w.T)
            with pytest.raises(ExportError, match=f"layer 0 expert 17 {kind}"):
                moe.canonical(
                    torch.full_like(
                        w.float(), 1.0625 if ex.formats[0, proj] == "bfp4" else 1.0078125
                    ),
                    ex.formats[0, proj],
                    0,
                    17,
                    kind,
                )


def test_missing_and_misshaped_tensors(checkpoint, monkeypatch):
    ex = Export(checkpoint)
    cfg = family.GptOssConfig(ex.text_config)
    del ex.weight_map[ex.name(1, EXPERT_DOWN) + "_bias"]
    cfg.validate(ex, [0], False)
    with pytest.raises(ExportError, match=r"layer[s]\.1.*down_proj_bias"):
        cfg.validate(ex, [1], False)
    original = ex.part
    name = ex.name(0, EXPERT_DOWN)
    monkeypatch.setattr(
        ex,
        "part",
        lambda key: (
            SimpleNamespace(get_shape=lambda: [32, 64, 96], get_dtype=lambda: "BF16")
            if key == name
            else original(key)
        ),
    )
    with pytest.raises(ExportError, match=r"down_proj.*96, 64"):
        cfg.validate(ex, [0], False)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("layer_types", ["full_attention"], ExportError),
        ("layer_types", ["full_attention", "other"], NotImplementedError),
        ("experts_per_token", 2, ExportError),
        ("num_local_experts", 16, NotImplementedError),
        ("attention_bias", False, NotImplementedError),
        ("hidden_act", "relu", NotImplementedError),
        ("swiglu_limit", 6, NotImplementedError),
        ("swiglu_alpha", 1.7, NotImplementedError),
        ("scoring_func", "sigmoid", NotImplementedError),
    ],
)
def test_config_refusals(field, value, error):
    with pytest.raises(error, match=field if field != "experts_per_token" else "aliases"):
        family.GptOssConfig({**CONFIG, field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rope_type", "default"),
        ("truncate", True),
        ("partial_rotary_factor", 0.5),
        ("attention_factor", 1.0),
    ],
)
def test_rope_refusals(field, value):
    with pytest.raises(NotImplementedError, match=rf"layer 1.*{field}"):
        family.GptOssConfig({**CONFIG, "rope_scaling": {**CONFIG["rope_scaling"], field: value}}, 1)


def test_manifest_refusals(checkpoint):
    ex = Export(checkpoint)
    c = family.GptOssConfig(ex.text_config)
    ex.manifest["expert_blocks"] = "unknown"
    with pytest.raises(NotImplementedError, match="layer 1.*expert_blocks"):
        c.validate(ex, [1], False)
    del ex.formats[1, EXPERT_GU]
    with pytest.raises(ExportError, match="layer 1.*projection"):
        c.validate(ex, [1], False)
    ex.manifest["layers"]["1"][EXPERT_GU]["online"] = True
    with pytest.raises(NotImplementedError, match="layer 1.*online"):
        family.read_manifest(json.dumps(ex.manifest), checkpoint / "quant4.json", ex.text_config)


def test_allocation_and_independent_head(checkpoint, monkeypatch):
    """Selected layers and head=False need no space or reads for unselected weights."""
    ex = Export(checkpoint)
    chip = SimpleNamespace(dram_banks=6, grid=(4, 4), l1_bytes=2**20)
    memory = SimpleNamespace(
        total_bytes_free_per_bank=2**31, largest_contiguous_bytes_free_per_bank=2**31
    )
    tt = MagicMock()
    tt.get_memory_view.return_value = memory
    tt.as_tensor.side_effect = lambda w, **kw: w
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(family, "info", lambda dev: chip)
    monkeypatch.setattr(family.GptOss, "_layer_type", staticmethod(lambda model, i: i))
    monkeypatch.setattr(family.GptOss, "decode_configs", lambda self, users: {})
    monkeypatch.setattr(ops, "sdpa_config", MagicMock())
    monkeypatch.setattr(ops, "norm_weight", lambda dev, w: w)
    monkeypatch.setattr(ops, "matrix", lambda dev, w, fmt, kernel: (w, fmt))
    monkeypatch.setattr(kernels, "enabled", lambda: False)
    reads = []
    get = ex.get
    monkeypatch.setattr(ex, "get", lambda name: reads.append(name) or get(name))
    m = models.load(ex, None, layers=[1], head=False, max_seq=32)
    assert list(m.layers) == [1] and m.head is None and not reads
    m = models.load(ex, None, layers=[], head=True, max_seq=32)
    assert reads == [ex.embed_name, ex.prefix + "norm.weight", ex.head_name]
    assert torch.equal(m.embedding, get(ex.embed_name))
    assert torch.equal(m.head[0], get(ex.head_name)) and m.head[1] == "bfp8"
    reads.clear()
    for field in ("total_bytes_free_per_bank", "largest_contiguous_bytes_free_per_bank"):
        with monkeypatch.context() as patch:
            patch.setattr(memory, field, 1)
            with pytest.raises(MemoryError, match="insufficient DRAM"):
                models.load(ex, None, layers=[1], max_seq=32)
        assert not reads


@pytest.mark.parametrize("fmt", ["bfp4", "bfp8"])
@pytest.mark.parametrize("kernel", [False, True])
def test_full_and_layer_budgets(fmt, kernel):
    c = family.GptOssConfig(
        {
            **CONFIG,
            "hidden_size": 2880,
            "intermediate_size": 2880,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "vocab_size": 201088,
        }
    )
    wh, contig = family.dram_budget(c, [fmt] * 24, 1024, True, 6, kernel)
    assert wh > 2 * 1024**3 and contig < wh
    bh, _ = family.dram_budget(c, [fmt] * 24, 1024, True, 7, kernel)
    assert bh < 4278190080
    selected, _ = family.dram_budget(c, [fmt] * 2, 1024, False, 6, kernel)
    assert selected < 2 * 1024**3
    assert c.vocab % (32 * family.head_chunks(c.vocab)) == 0


def test_modes_allow_trace_and_reject_speculative(checkpoint):
    ex = Export(checkpoint)
    models.check_modes(ex, trace=True)
    with pytest.raises(NotImplementedError, match="gpt_oss: speculative decode and MTP"):
        models.check_modes(ex, speculative=True)


@pytest.mark.parametrize("factor", [32.0, 7.5])
def test_host_yarn_matches_transformers(factor):
    """Compare the host frequencies and gain-scaled rows on both sides of the original context."""
    hf = pytest.importorskip("transformers.models.gpt_oss.modeling_gpt_oss")
    tc = {**CONFIG, "rope_scaling": {**CONFIG["rope_scaling"], "factor": factor}}
    c = family.GptOssConfig(tc)
    ref = hf.GptOssRotaryEmbedding(hf.GptOssConfig(**tc))
    inv = c.inv_freq()
    assert inv.dtype == torch.float32 and inv.device.type == "cpu"
    assert torch.equal(inv, ref.inv_freq) and c.gain == ref.attention_scaling

    positions = torch.tensor([[0, 4095, 4096, 131071]])
    expected = ref(torch.zeros(1, dtype=torch.float32), positions)
    tables = rope.tables(c.head_dim, tc["max_position_embeddings"], c.theta, inv=inv, gain=c.gain)
    for actual, half in zip(tables, expected, strict=True):
        assert actual.dtype == torch.float32 and actual.device.type == "cpu"
        assert torch.equal(actual[positions], torch.cat([half, half], dim=-1))


def moe_oracle(x, ex, i):
    """Float64 reference on the stored interleaved columns, visiting only four experts per row."""
    pre = f"{ex.prefix}layers.{i}."

    def weight(name):
        return ex.get(pre + name).double()

    router, bias = weight("mlp.router.weight"), weight("mlp.router.bias")
    gu, bg = weight(EXPERT_GU), weight(EXPERT_GU + "_bias")
    dn, bd = weight(EXPERT_DOWN), weight(EXPERT_DOWN + "_bias")
    result, picks = [], []
    for row in x.reshape(-1, x.shape[-1]).double():
        logits = router @ row + bias
        ids = sorted(range(len(logits)), key=lambda e: (-float(logits[e]), e))[:4]
        p = logits[ids].softmax(0)
        parts = []
        for e in ids:
            z = (row @ gu[e] + bg[e]).reshape(-1, 2)
            g, u = z[:, 0].clamp_max(7), z[:, 1].clamp(-7, 7)
            hidden = (u + 1) * g / (1 + torch.exp(-1.702 * g))
            parts.append(hidden @ dn[e] + bd[e])
        picks.append(ids)
        result.append(p @ torch.stack(parts))
    return torch.tensor(picks), torch.stack(result)


def routed_inputs(checkpoint, down_only):
    """Rows and routing parameters with separated picks, exact ties, and both clamp limits."""
    ex = Export(checkpoint)
    i = 1
    pre = f"{ex.prefix}layers.{i}."
    changed = {}
    router = torch.zeros(32, 64, dtype=torch.bfloat16)
    if not down_only:
        router[:, 0] = torch.arange(32) - 16
    changed[pre + "mlp.router.weight"] = router
    b = torch.full((32,), -4, dtype=torch.bfloat16)
    b[3:9] = 4
    b[3], b[4] = 5, 4.5
    changed[pre + "mlp.router.bias"] = b
    if down_only:
        for proj in (EXPERT_GU, EXPERT_DOWN):
            name = ex.name(i, proj)
            changed[name] = torch.zeros_like(ex.get(name))
    gu_bias = ex.get(pre + EXPERT_GU + "_bias").clone()
    gu_bias[:, ::4], gu_bias[:, 1::4], gu_bias[:, 3::4] = 12, -11, 13
    changed[pre + EXPERT_GU + "_bias"] = gu_bias
    routed = SimpleNamespace(
        prefix=ex.prefix,
        text_config=ex.text_config,
        manifest=ex.manifest,
        formats=ex.formats,
        name=ex.name,
        get=lambda name: changed[name] if name in changed else ex.get(name),
        part=lambda name: changed[name] if name in changed else ex.part(name),
    )
    x = torch.randn((1, 1, 35, 64), generator=torch.Generator().manual_seed(17)).bfloat16()
    x[0, 0, :, 0] = torch.tensor([4, -4, 0] * 12)[:35]
    return routed, i, x


def torch_expert_ops(monkeypatch):
    """Execute the stock expert call on CPU tensors at its declared precisions."""
    tt = MagicMock()
    tt.bfloat16, tt.float32, tt.uint32 = torch.bfloat16, torch.float32, torch.int64
    tt.add.side_effect = lambda a, b, output_tensor=None: torch.add(a, b, out=output_tensor)
    tt.multiply.side_effect, tt.clamp.side_effect, tt.sigmoid.side_effect = (
        torch.mul,
        torch.clamp,
        torch.sigmoid,
    )
    tt.concat.side_effect = torch.cat
    tt.as_tensor.side_effect = lambda w, **kw: w
    tt.to_device.side_effect = lambda w, *a, **kw: w
    tt.to_torch.side_effect = lambda w: w
    tt.zeros_like.side_effect = torch.zeros_like
    tt.typecast.side_effect = lambda x, dt: x.to(dt)
    tt.scatter.side_effect = lambda zeros, dim, ids, scores: zeros.scatter(dim, ids, scores)
    tt.matmul.side_effect = lambda x, w, transpose_b, **kw: (
        x.float() @ (w.T if transpose_b else w).float()
    ).bfloat16()
    tt.linear.side_effect = lambda x, w, dtype, **kw: (x.float() @ w.float()).to(dtype)

    def topk(x, k, dim, stable):
        assert stable and x.dtype == torch.float32
        y, ids = torch.sort(x, dim=dim, descending=True, stable=stable)
        return y[..., :k], ids[..., :k]

    tt.topk.side_effect = topk
    tt.fill_implicit_tile_padding.side_effect = lambda x, v: x
    tt.softmax.side_effect = lambda x, dim, numeric_stable: x.softmax(dim)
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(ops, "compute_config", MagicMock())
    monkeypatch.setattr(kernels, "enabled", lambda: False)
    monkeypatch.setattr(moe, "_transpose_program", lambda *args: True)
    return tt


@pytest.mark.parametrize("down_only", [True, False])
def test_stock_routing_and_experts_against_oracle(checkpoint, down_only, monkeypatch):
    ex, i, x = routed_inputs(checkpoint, down_only)
    want_ids, want = moe_oracle(x, ex, i)
    tt = torch_expert_ops(monkeypatch)
    c = family.GptOssConfig(ex.text_config)
    programs = moe.expert_programs(None, c, ex.formats[i, EXPERT_GU])
    layer = moe.Experts(ex, i, None, c, programs)
    ids, _ = moe.route(layer.logits(x))
    assert torch.equal(ids.reshape(-1, 4), want_ids)
    assert want_ids[2].tolist() == [3, 4, 5, 6]
    if not down_only:
        assert len(set(map(tuple, want_ids.tolist()))) == 3
    got = layer(x).reshape_as(want).double()
    tt.fill_implicit_tile_padding.assert_called_with(
        tt.fill_implicit_tile_padding.call_args.args[0], float("-inf")
    )
    if down_only:
        torch.testing.assert_close(got, want, rtol=0.005, atol=0.005)
    else:
        assert torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1] >= 0.99
    one = layer(x[:, :, :1], decode=True).reshape(-1).double()
    if down_only:
        torch.testing.assert_close(one, want[0], rtol=0.005, atol=0.005)
    else:
        assert torch.corrcoef(torch.stack([one, want[0]]))[0, 1] >= 0.99


HARMONY = (
    "<|start|>system<|message|>{{ strftime_now('%Y-%m-%d') }} "
    "{{ reasoning_effort|default('medium') }}<|end|>"
    "{% for m in messages %}<|start|>{{ 'developer' if m.role == 'system' else m.role }}"
    "{% if m.role == 'assistant' %}<|channel|>final{% endif %}<|message|>{{ m.content }}<|end|>"
    "{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}"
)


def harmony_comparison(export, hf_tok, monkeypatch):
    from transformers.utils import chat_template_utils

    class FixedDate(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2032, 2, 29, tzinfo=tz)

    monkeypatch.setattr(generate, "datetime", SimpleNamespace(datetime=FixedDate))
    monkeypatch.setattr(chat_template_utils, "datetime", FixedDate)
    tok = generate.tokenizer(export)
    msgs = [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "First?"}]
    for turns in (1, 2):
        text = generate.chat_prompt(export, msgs)
        kw = {"add_generation_prompt": True}
        assert text == hf_tok.apply_chat_template(msgs, tokenize=False, **kw)
        assert text.startswith("<|start|>system") and text.endswith("<|start|>assistant")
        assert "2032-02-29" in text and "medium" in text and "<|start|>developer" in text
        ids = tok.encode(text, add_special_tokens=False).ids
        assert ids == hf_tok.apply_chat_template(msgs, tokenize=True, return_dict=False, **kw)
        assert not generate.template_bos(export, tok) and 199998 not in ids
        if turns == 1:
            completion = (
                "<|channel|>analysis<|message|>intermediate<|end|><|start|>assistant"
                "<|channel|>final<|message|>First answer.<|return|>"
            )
            output = tok.encode(completion, add_special_tokens=False).ids
            final = family.GptOss.chat_answer(tok, output)
            assert final == "First answer."
            assert not family.GptOss.chat_answer(
                tok, output[: output.index(tok.token_to_id("<|end|>"))]
            )
            msgs += [
                {"role": "assistant", "content": final},
                {"role": "user", "content": "Second?"},
            ]
        else:
            assert "intermediate" not in text


def test_harmony_two_turns(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(BPE({ch: i for i, ch in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(
        [
            f"<|{s}|>"
            for s in (
                "start",
                "message",
                "end",
                "channel",
                "return",
                "call",
                "endoftext",
                "startoftext",
            )
        ]
    )
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<|startoftext|>"}))
    (tmp_path / "chat_template.jinja").write_text(HARMONY)
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, chat_template=HARMONY)
    harmony_comparison(SimpleNamespace(root=tmp_path), tok, monkeypatch)


@pytest.mark.export
def test_export_harmony(export_dir, monkeypatch):
    transformers = pytest.importorskip("transformers")
    ex = Export(export_dir)
    if ex.model_type != "gpt_oss":
        pytest.skip("requires a GPT-OSS export")
    tok = transformers.AutoTokenizer.from_pretrained(str(ex.root), local_files_only=True)
    harmony_comparison(ex, tok, monkeypatch)
    assert generate.stop_ids(ex) == {199999, 200002, 200012}


@pytest.mark.parametrize("stop", [199999, 200002, 200012])
def test_harmony_stops_after_channel_boundary(tmp_path, stop):
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [200002, 199999, 200012]})
    )
    ex = SimpleNamespace(root=tmp_path, config=CONFIG, text_config=CONFIG)
    m = SimpleNamespace(max_seq=32, prefill=lambda ids: 200007, decode=lambda t, p: stop)
    assert generate.generate(m, [1], 5, generate.stop_ids(ex))[0] == [200007, stop]


@pytest.mark.device
@pytest.mark.parametrize("use_kernels", [False, True])
@pytest.mark.parametrize("down_only", [False, True])
def test_device_experts(checkpoint, device, use_kernels, down_only):
    """One decode row and two differently routed chunks, including a three-row tail."""
    import os

    import ttnn

    ex, i, x = routed_inputs(checkpoint, down_only)
    if use_kernels and not os.environ.get("TENSIX_KERNELS"):
        pytest.skip("TENSIX_KERNELS names no kernel checkout")
    before = kernels.where()
    try:
        if use_kernels:
            kernels.enable()
        else:
            kernels.disable()
        c = family.GptOssConfig(ex.text_config)
        programs = moe.expert_programs(family.info(device), c, ex.formats[i, EXPERT_GU])
        layer = moe.Experts(ex, i, device, c, programs)
        for rows, decode in ((x, False), (x[:, :, :1], True)):
            want_ids, want = moe_oracle(rows, ex, i)
            t = moe.tile_tensor(device, rows)
            logits = layer.logits(t)
            if layer.pack is None:
                ids, _ = moe.route(logits)
            elif decode:
                from moe import moe8

                args = {"device": device, "layout": ttnn.TILE_LAYOUT}
                ids = ttnn.zeros([1, 1, 1, 4], dtype=ttnn.uint16, **args)
                scores = ttnn.zeros([1, 1, 1, 4], dtype=ttnn.bfloat16, **args)
                moe8.route(logits, ids, scores, 4, kind="softmax")
            else:
                from moe import moe_grouped

                # The grouped buffers take whole tiles. Inspect the routes in each real row.
                opts = {"device": device, "layout": ttnn.TILE_LAYOUT}
                picked = []
                for start in range(0, rows.shape[-2], 32):
                    chunk = rows[:, :, start : start + 32, :]
                    n = chunk.shape[-2]
                    padded = torch.nn.functional.pad(chunk, (0, 0, 0, 32 - n))
                    padded_logits = layer.logits(moe.tile_tensor(device, padded))
                    ids = ttnn.zeros([1, 1, 32, 4], dtype=ttnn.uint16, **opts)
                    probs = ttnn.zeros([1, 1, 32, 4], dtype=ttnn.bfloat16, **opts)
                    moe_grouped.route_rows(padded_logits, ids, probs, 4, kind="softmax")
                    picked.append(ttnn.to_torch(ids).reshape(32, 4)[:n].long())
                assert torch.equal(torch.cat(picked), want_ids)
            if decode or layer.pack is None:
                assert torch.equal(ttnn.to_torch(ids).reshape(-1, 4).long(), want_ids)
            got = ttnn.to_torch(layer(t, decode)).double().reshape_as(want)
            assert torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1] >= 0.99
            if down_only:
                torch.testing.assert_close(got, want, rtol=0.02, atol=0.01)
    finally:
        if before is None:
            kernels.disable()
        else:
            kernels.enable(before)


@pytest.mark.device
def test_sink_window_and_cached_decode(device, monkeypatch):
    """Unit V at zero measures the exact visible-key count, sink scaling and fresh-prompt reset."""
    import ttnn

    model = family.GptOss.__new__(family.GptOss)
    model.device, model.max_seq = device, 160
    tc = {**CONFIG, "num_attention_heads": 64, "num_key_value_heads": 8}
    model.cfg = c = family.GptOssConfig(tc)
    model.expert_programs = (None, None)
    model.sdpa, model._mcs = ops.sdpa_config(device), {}
    model.mcs = model.decode_configs(1)
    model.rope = model._load_rope(c.inv_freq())
    sinks = torch.linspace(-1, 2, 64).bfloat16()
    sinks[31], sinks[32] = 2.0, -2.0

    def get(name):
        if name.endswith(".sinks"):
            return sinks
        return torch.zeros(32, dtype=torch.bfloat16)

    model.export = SimpleNamespace(
        prefix="model.",
        get=get,
        formats={(i, f"self_attn.{p}_proj"): "bfp8" for i in range(2) for p in "qkvo"},
    )
    # Feed QKV directly and observe concatenated heads before the output projection.
    with monkeypatch.context() as patch:
        patch.setattr(ops, "matrix", MagicMock())
        patch.setattr(ops, "norm_weight", MagicMock())
        patch.setattr(family, "Experts", MagicMock())
        model.layers = {i: family.GptOssLayer(model, i) for i in range(2)}
    q_width, kv_width = c.heads * c.head_dim, c.kv_heads * c.head_dim
    fused = torch.zeros(1, 1, model.max_seq, q_width + 2 * kv_width, dtype=torch.bfloat16)
    fused[0, 0, 0, q_width + kv_width :: c.head_dim] = 1
    positions = (0, 31, 32, 127, 128, 129)
    for i, layer in model.layers.items():
        # The same keywords GptOssLayer.prefill and decode pass (h_in, h_pre, next_norm).
        monkeypatch.setattr(layer, "_qkv", lambda x, *, h_in=None, h_pre=None: x)
        monkeypatch.setattr(layer, "_rest", lambda x, o, decode, *, next_norm=None: o)

        def compare(y, p, sliding=i == 0):
            if sliding and p >= c.window:
                assert torch.count_nonzero(y) == 0
            else:
                want = 1 / (p + 1 + sinks.float().exp())
                torch.testing.assert_close(y, want, rtol=0.02, atol=0)

        y = model.check_prefill(i, moe.tile_tensor(device, fused), [])
        values = ttnn.to_torch(y).reshape(model.max_seq, c.heads, c.head_dim)
        for p in positions:
            compare(values[p, :, 0].float(), p)
        for p in positions:
            one = moe.tile_tensor(device, fused[:, :, p : p + 1])
            y = model.check_decode(i, one, 0, p)
            got = ttnn.to_torch(y).reshape(c.heads, c.head_dim)[:, 0].float()
            compare(got, p)
        zeros = torch.zeros_like(fused[:, :, :32])
        model.check_prefill(i, moe.tile_tensor(device, zeros), [])
        y = model.check_decode(i, moe.tile_tensor(device, zeros[:, :, :1]), 0, 1)
        assert torch.count_nonzero(ttnn.to_torch(y)) == 0


def test_banked_tile_and_bias_order(bfp4_checkpoint, monkeypatch):
    """Read a public kernel host pack in DRAM's shard order and detect a changed expert tile."""
    import os

    import numpy as np

    ex = Export(bfp4_checkpoint)
    if path := os.environ.get("TENSIX_KERNELS"):
        monkeypatch.syspath_prepend(path)
    moe8 = pytest.importorskip("moe.moe8")
    # Only the transfer of the bytes and the stock host TT pack need a device runtime.
    tt = MagicMock()
    tt.to_torch.side_effect = lambda value: value
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(weights, "pack", lambda w, fmt: bfp(w.T, MANTISSA_BITS[fmt]))
    damage = False

    def upload(device, host):
        banks = host["banks"]
        assert all(width > 0 for shards in host["dn_core"] for _, width in shards)
        if damage:
            off = host["table"][7, 1]
            host["gu_data"][1, off + 64] ^= np.uint8(0x1)

        def interleave(array):
            return (
                torch.from_numpy(array)
                .reshape(banks, -1, 64)
                .transpose(0, 1)
                .reshape(-1, banks * 64)
            )

        return {
            **host,
            "gu_table": torch.from_numpy(host["table"]),
            "gu": interleave(host["gu_data"]),
            "dn": interleave(host["dn_data"]),
        }

    monkeypatch.setattr(moe8, "pack_upload", upload)
    dev = SimpleNamespace(
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8),
    )
    c = family.GptOssConfig(CONFIG)
    moe.kernel_pack(ex, 1, c, dev)
    damage = True
    with pytest.raises(ExportError, match="layer 1 expert 7 gate: inexact banked pack"):
        moe.kernel_pack(ex, 1, c, dev)


@pytest.mark.parametrize(
    "args",
    [
        ["pcc", "--mtp"],
        ["pcc", "--spec", "2"],
        ["pcc", "--verify", "2"],
    ],
)
def test_cli_refuses_unsupported_modes_before_tokenizing(checkpoint, args, monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", MagicMock())
    with pytest.raises(NotImplementedError, match="gpt_oss"):
        cli.main([args[0], str(checkpoint), *args[1:]])


def test_fused_attention_axes_and_biases(checkpoint, monkeypatch):
    ex = Export(checkpoint)
    c = family.GptOssConfig(ex.text_config)
    tt = MagicMock()
    tt.multiply.side_effect = torch.mul
    tt.as_tensor.side_effect = lambda w, **kwargs: w
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(ops, "matrix", lambda dev, w, fmt: (w.T, fmt))
    monkeypatch.setattr(ops, "norm_weight", lambda dev, w: w)
    monkeypatch.setattr(family, "PagedKV", MagicMock())
    monkeypatch.setattr(family, "Experts", MagicMock())
    model = SimpleNamespace(cfg=c, export=ex, device=None, max_seq=64, expert_programs=(None, None))
    layer = family.GptOssLayer(model, 1)
    pre = ex.prefix + "layers.1.self_attn."
    packed, fmt = layer.wqkv
    assert fmt == "bfp8" and torch.equal(
        packed, torch.cat([ex.get(pre + n + "_proj.weight").T for n in "qkv"], dim=-1)
    )
    assert torch.equal(layer.bqkv[0], torch.cat([ex.get(pre + n + "_proj.bias") for n in "qkv"]))
    assert torch.equal(layer.wo[0], ex.get(pre + "o_proj.weight").T)
    assert torch.equal(layer.bo[0], ex.get(pre + "o_proj.bias"))
    sinks = ex.get(pre + "sinks")
    assert torch.equal(layer.sink.flatten(), 8 * sinks)
    assert torch.equal(layer.decode_sink[: c.heads, 0], 8 * sinks)
    assert not layer.decode_sink[:, 1:].any()


def test_load_head_warns_on_fast_head_rescore_fallback(checkpoint, monkeypatch):
    ex = Export(checkpoint)
    c = family.GptOssConfig(ex.text_config)
    model = object.__new__(family.GptOss)
    model.export, model.cfg, model.device = ex, c, object()
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    calls = []

    def fake_fast_head(dev, w, table, *, fmt, rescore):
        calls.append(rescore)
        if rescore:
            raise MemoryError("insufficient DRAM for rescore table")
        return SimpleNamespace(rescore=False)

    monkeypatch.setattr(kernels, "FastHead", fake_fast_head)
    with pytest.warns(RuntimeWarning, match=r"FastHead\(rescore=True\) failed"):
        head, khead = model._load_head()
    assert head is None and khead.rescore is False and calls == [True, False]


def test_sdpa_sink_decode_disables_qk_norm(monkeypatch):
    """GptOss has no Q/K RMSNorm: use_sdpa_sink must pass q_norm=False, k_norm=False to attention_prep."""
    import math
    import types

    calls = {}
    tt = MagicMock()
    tt.BufferType.L1 = "L1"
    tt.L1_MEMORY_CONFIG = "L1_MC"

    def fake_tensor(shape):
        mc = MagicMock()
        mc.buffer_type = tt.BufferType.L1
        mc.is_sharded.return_value = False
        t = MagicMock()
        t.shape = shape
        t.memory_config.return_value = mc
        return t

    prep_mod = types.ModuleType("attention.prep")

    def fake_prep(*args, **kwargs):
        calls["prep"] = kwargs
        return fake_tensor([1, 1, 64, 64]), None, None, None

    prep_mod.attention_prep = fake_prep
    sink_mod = types.ModuleType("attention.sdpa_sink")

    def fake_sdpa(*args, **kwargs):
        calls["sdpa"] = kwargs
        return fake_tensor([1, 1, 1, 4096])

    sink_mod.paged_sdpa_sink_decode = fake_sdpa
    attn_pkg = types.ModuleType("attention")
    attn_pkg.prep = prep_mod
    attn_pkg.sdpa_sink = sink_mod

    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setitem(sys.modules, "attention", attn_pkg)
    monkeypatch.setitem(sys.modules, "attention.prep", prep_mod)
    monkeypatch.setitem(sys.modules, "attention.sdpa_sink", sink_mod)
    monkeypatch.setattr(family.ops, "rows", lambda t, n: t)
    monkeypatch.setattr(family.kernels, "attn_hpc", lambda *a, **kw: 2)

    c = family.GptOssConfig(CONFIG)
    layer = object.__new__(family.GptOssLayer)
    layer.i = 0
    layer.local_heads = c.heads
    layer.local_kv_heads = c.kv_heads
    layer.scale = 1 / math.sqrt(c.head_dim)
    layer.use_sdpa_sink = True
    layer.sink_packed = MagicMock()
    layer.kv = SimpleNamespace(k=MagicMock(), v=MagicMock(), table=lambda: MagicMock(), _sdpa=None)
    layer.model = SimpleNamespace(cfg=c, device=MagicMock(), mcs={}, sliding_sdpa=None)
    layer._attention_args = dict
    layer._qkv = lambda x, h_in=None: fake_tensor(
        [1, 1, 1, (c.heads + 2 * c.kv_heads) * c.head_dim]
    )
    layer._rest = lambda x, o, dec, next_norm=None: o

    layer.decode(
        fake_tensor([1, 1, 1, c.dim]),
        fake_tensor([1, 1, 1, c.head_dim]),
        fake_tensor([1, 1, 1, c.head_dim]),
        MagicMock(),
    )
    assert calls["prep"]["q_norm"] is False
    assert calls["prep"]["k_norm"] is False
    assert calls["sdpa"]["sliding_window"] == c.window
    assert calls["sdpa"]["splits"] == 1


@pytest.mark.parametrize("fmt", ["bfp4", "bfp8"])
def test_120b_expert_export(tmp_path, fmt, capsys):
    """Both export layouts retain all 128 experts, including expert 127."""
    checkpoint = write_gpt_export(tmp_path, fmt, experts=128)
    ex = Export(checkpoint)
    cfg = family.GptOssConfig(ex.text_config)
    assert cfg.experts == 128
    cfg.validate(ex, [0, 1], True)
    assert ex.part(ex.name(0, EXPERT_GU)).get_shape() == [128, 64, 192]
    assert ex.part(ex.name(0, EXPERT_DOWN)).get_shape() == [128, 96, 64]
    expert = 127
    for proj in (EXPERT_GU, EXPERT_DOWN):
        raw = ex.part(ex.name(0, proj))[expert]
        expected = (raw[:, ::2], raw[:, 1::2]) if proj == EXPERT_GU else (raw,)
        for (_, w), stored in zip(moe.expert_matrices(ex, 0, expert, proj), expected, strict=True):
            assert torch.equal(w if fmt == "bfp4" else w.T, stored)
    assert cli.main(["check", str(checkpoint), "--host", "--layers", "0"]) == 0
    assert "390 of 390 matrices exact" in capsys.readouterr().out


@pytest.mark.parametrize("experts", [0, 16, 64, 129, 256])
def test_reject_unsupported_expert_counts(experts):
    with pytest.raises(NotImplementedError, match="num_local_experts"):
        family.GptOssConfig(dict(CONFIG, num_local_experts=experts))


@pytest.mark.parametrize("chips,width,fmt", [(4, 2880, "bfp8"), (2, 128, "bfp4"), (4, 96, "bfp4")])
def test_tp_expert_pack_reads_rank_slices_and_rejects_stale_cache(
    monkeypatch, tmp_path, chips, width, fmt
):
    import numpy as np

    c = SimpleNamespace(experts=2, dim=64, intermediate=width)
    local = -(-width // (chips * 32)) * 32
    gu = torch.randn(c.experts, c.dim, 2 * width).bfloat16()
    down = torch.randn(c.experts, width, c.dim).bfloat16()
    bias = torch.randn(c.experts, 2 * width).bfloat16()
    packed = []

    def pack(pair, dn, banks, *, cores_per_bank, gu_bias, kblock, dtype):
        packed.append((pair, dn, gu_bias))
        assert dtype == fmt
        return {
            "version": 7,
            "E": 2,
            "H": 64,
            "I": local,
            "banks": banks,
            "cpb": cores_per_bank,
            "gu_bias": True,
            "kblock": kblock,
            "dtype": dtype,
            "gu_data": np.zeros(2),
            "dn_data": np.zeros(2),
            "table": np.zeros(2),
        }

    class Part:
        def __init__(self, src):
            self.src = src

        def __getitem__(self, index):
            assert len(index) == 3
            result = self.src[index]
            assert result.numel() <= 2 * local * c.dim
            return result

    monkeypatch.setenv("TENSIX_MOE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TENSIX_MOE_PACK_CPB", "1")
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(bfloat8_b="bfp8", bfloat4_b="bfp4"))
    m8 = SimpleNamespace(
        resolve_banks=lambda _: 1,
        PACK_VERSION=7,
        pack_host=pack,
        pack_upload_mesh=lambda d, h: h,
    )
    monkeypatch.setitem(sys.modules, "moe", SimpleNamespace(moe8=m8))
    source = tmp_path / "test.bin"
    source.write_bytes(b"v1")
    ex = SimpleNamespace(
        root=tmp_path,
        weight_map=dict.fromkeys([EXPERT_GU, EXPERT_GU + "_bias", EXPERT_DOWN], source.name),
        name=lambda _, key: key,
        formats={(0, EXPERT_GU): fmt},
        manifest={"expert_blocks": "inputs"},
        get=lambda _: bias,
        part=lambda name: Part(gu if name == EXPERT_GU else down),
    )

    def run():
        return moe.kernel_pack_mesh(ex, 0, c, None, chips)

    run()
    assert len(packed) == chips
    pad = chips * local - width
    for data, reference in ((0, gu), (2, bias)):
        for side in (0, 1):
            got = torch.cat([parts[data].chunk(2, dim=-1)[side] for parts in packed], dim=-1)
            assert torch.equal(
                got, torch.nn.functional.pad(reference[..., 1 - side :: 2], (0, pad))
            )
    assert torch.equal(
        torch.cat([p[1] for p in packed], dim=1), torch.nn.functional.pad(down, (0, 0, 0, pad))
    )
    assert all(h["dtype"] == fmt for h in run()) and len(packed) == chips
    monkeypatch.setenv("TENSIX_MOE_PACK_CPB", "2")
    assert all(h["cpb"] == 2 for h in run()) and len(packed) == 2 * chips
    ex.manifest.clear()
    assert all(not h["kblock"] for h in run()) and len(packed) == 3 * chips
    source.write_bytes(b"new weights")
    run()
    assert len(packed) == 4 * chips


def test_expert_cache_folder_names_the_weights(tmp_path, monkeypatch):
    from tensix_runner.export import expert_cache_dir

    monkeypatch.setenv("TENSIX_MOE_CACHE_DIR", str(tmp_path / "cache"))
    exports = []
    for name in ("base", "tuned"):
        root = tmp_path / name
        root.mkdir()
        (root / "model.safetensors").write_bytes(name.encode().ljust(64))
        os.utime(root / "model.safetensors", ns=(0, 0))
        exports.append(SimpleNamespace(root=root, weight_map={"w": "model.safetensors"}))
    base, tuned = (expert_cache_dir(ex, 3) for ex in exports)
    assert base != tuned and base.name == "layer_03" and base == expert_cache_dir(exports[0], 3)
    for ex, digest in zip(exports, ("a", "b"), strict=True):
        (ex.root / "tensix_pack.json").write_text(digest * 64)
        os.utime(ex.root / "tensix_pack.json", ns=(0, 0))
    assert expert_cache_dir(exports[0], 3) != expert_cache_dir(exports[1], 3)
    monkeypatch.delenv("TENSIX_MOE_CACHE_DIR")
    assert expert_cache_dir(exports[0], 3) is None


def test_min_trace_mb_covers_the_decode_trace():
    """One chip's traced decode took 170 MB on Blackhole (24 layers), over the 64 MiB default."""
    from tensix_runner.models import min_trace_mb

    assert min_trace_mb(SimpleNamespace(model_type="gpt_oss")) == 256
