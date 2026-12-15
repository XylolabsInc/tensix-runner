# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Gemma 4 on the host: which layer's KV cache each layer reads, the RoPE frequencies of both
layer types (against transformers where it is installed), and gemma-4-12B's KV heads, keys as values
and loading without per-layer inputs. The device tests pack gemma-4-12B's fused q, k and k matrices
exactly, and run a KV-sharing layer and the layer it reads on a Gemma 4 export
(TENSIX_RUNNER_EXPORT), each at PCC 0.99 or better."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensix_runner import kernels, ops, weights
from tensix_runner.models import FAMILIES, load
from tensix_runner.models.gemma4 import FULL, SLIDING, Config, Gemma4

# gemma-4-E2B's text config, the values the runner reads
E2B = {
    "hidden_size": 1536,
    "num_hidden_layers": 35,
    "layer_types": [FULL if i % 5 == 4 else SLIDING for i in range(35)],
    "num_attention_heads": 8,
    "num_key_value_heads": 1,
    "head_dim": 256,
    "global_head_dim": 512,
    "rms_norm_eps": 1e-6,
    "vocab_size": 262144,
    "sliding_window": 512,
    "num_kv_shared_layers": 20,
    "hidden_size_per_layer_input": 256,
    "final_logit_softcapping": 30.0,
    "hidden_activation": "gelu_pytorch_tanh",
    "attention_k_eq_v": False,
    "enable_moe_block": False,
    "rope_parameters": {
        FULL: {"partial_rotary_factor": 0.25, "rope_theta": 1e6, "rope_type": "proportional"},
        SLIDING: {"rope_theta": 1e4, "rope_type": "default"},
    },
}

# gemma-4-12B's text config with one layer of each attention type.
GEMMA_12B = {
    "hidden_size": 3840,
    "num_hidden_layers": 2,
    "layer_types": [SLIDING, FULL],
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "num_global_key_value_heads": 1,
    "head_dim": 256,
    "global_head_dim": 512,
    "rms_norm_eps": 1e-6,
    "vocab_size": 262144,
    "sliding_window": 1024,
    "num_kv_shared_layers": 0,
    "hidden_size_per_layer_input": 0,
    "final_logit_softcapping": 30.0,
    "hidden_activation": "gelu_pytorch_tanh",
    "attention_k_eq_v": True,
    "use_bidirectional_attention": "vision",
    "enable_moe_block": False,
    "rope_parameters": E2B["rope_parameters"],
}


def test_kv_sources():
    c = Config(E2B)
    assert c.first_shared == 15
    assert [c.source(i) for i in range(15)] == list(range(15))
    # the last sliding layer before 15 is 13, the last full one 14
    assert all(c.source(i) == (14 if i % 5 == 4 else 13) for i in range(15, 35))


def test_rope_frequencies():
    c = Config(E2B)
    f = c.inv_freq(FULL)
    assert f.shape == (256,)
    want = 1.0 / (1e6 ** (torch.arange(0, 128, 2).float() / 512))
    assert torch.equal(f[:64], want) and torch.equal(f[64:], torch.zeros(192))
    s = c.inv_freq(SLIDING)
    assert torch.allclose(s, 1.0 / (1e4 ** (torch.arange(0, 256, 2).float() / 256)))


def test_rope_frequencies_match_transformers():
    pytest.importorskip("transformers")
    from transformers import Gemma4TextConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    hf = Gemma4TextConfig(**E2B)
    c = Config(E2B)
    got, _ = ROPE_INIT_FUNCTIONS["proportional"](hf, "cpu", layer_type=FULL)
    assert torch.allclose(c.inv_freq(FULL), got.float())


def test_unsupported_variants():
    for key, value in (
        ("enable_moe_block", True),
        ("attention_bias", True),
        ("hidden_activation", "silu"),
    ):
        with pytest.raises(NotImplementedError, match=key):
            Config({**E2B, key: value})


def test_unified_head_counts():
    c = Config(GEMMA_12B)
    assert c.heads == 16
    assert (c.kv_heads_of(SLIDING), c.head_dim_of(SLIDING)) == (8, 256)
    assert (c.kv_heads_of(FULL), c.head_dim_of(FULL)) == (1, 512)
    assert Config({**GEMMA_12B, "attention_k_eq_v": False}).kv_heads_of(FULL) == 8
    assert Config({**GEMMA_12B, "num_global_key_value_heads": None}).kv_heads_of(FULL) == 8


@pytest.mark.parametrize("value", [None, False, "vision"])
def test_unified_text_attention(value):
    Config({**GEMMA_12B, "use_bidirectional_attention": value})


@pytest.mark.parametrize("value", ["all", True])
def test_unified_bidirectional_attention_refused(value):
    with pytest.raises(NotImplementedError, match="bidirectional attention"):
        Config({**GEMMA_12B, "use_bidirectional_attention": value})


def test_unified_rope_matches_transformers():
    pytest.importorskip("transformers")
    hf = pytest.importorskip("transformers.models.gemma4_unified.modeling_gemma4_unified")
    rope = hf.Gemma4UnifiedTextRotaryEmbedding(hf.Gemma4UnifiedTextConfig(**GEMMA_12B))
    c = Config(GEMMA_12B)
    for kind in (SLIDING, FULL):
        assert torch.allclose(c.inv_freq(kind), getattr(rope, f"{kind}_inv_freq").float())


@pytest.fixture(params=["bfp4", "bfp8"])
def unified_model(request, monkeypatch):
    """Load a stub export with the 12B tensor names and small, tile-aligned weights."""
    fmt = request.param
    tc = {**GEMMA_12B, "hidden_size": 32, "vocab_size": 32}
    prefix = "model.language_model."
    embed_name = prefix + "embed_tokens.weight"
    tensors = {embed_name: torch.ones(32, 32)}
    formats = {}
    for i, (hd, kv_heads) in enumerate(((256, 8), (512, 1))):
        p = f"{prefix}layers.{i}."
        projs = {
            "self_attn.q_proj": (16 * hd, 32, 0.5),
            "self_attn.k_proj": (kv_heads * hd, 32, -0.75),
            "self_attn.o_proj": (32, 16 * hd, 1.0),
            "mlp.gate_proj": (32, 32, 1.0),
            "mlp.up_proj": (32, 32, 1.0),
            "mlp.down_proj": (32, 32, 1.0),
        }
        if i == 0:
            projs["self_attn.v_proj"] = (kv_heads * hd, 32, 0.25)
        for name, (out_dim, in_dim, value) in projs.items():
            tensors[p + name + ".weight"] = torch.full((out_dim, in_dim), value)
            formats[i, name] = fmt
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            tensors[p + name + ".weight"] = torch.ones(32)
        tensors[p + "self_attn.q_norm.weight"] = torch.ones(hd)
        tensors[p + "self_attn.k_norm.weight"] = torch.ones(hd)
        tensors[p + "layer_scalar"] = torch.ones(1)
    export = SimpleNamespace(
        model_type="gemma4_unified_text",
        text_config=tc,
        prefix=prefix,
        embed_name=embed_name,
        formats=formats,
        name=lambda i, proj: (
            prefix + f"layers.{i}.{proj}" + ("" if proj == "layer_scalar" else ".weight")
        ),
        get=tensors.__getitem__,
        part=tensors.__getitem__,
    )
    device = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=1, y=1))
    with monkeypatch.context() as stubs:
        ttnn = MagicMock()
        ttnn.zeros.side_effect = lambda shape, **kw: SimpleNamespace(shape=shape)
        stubs.setitem(sys.modules, "ttnn", ttnn)
        stubs.setattr(ops, "matrix", lambda dev, w, fmt: (w, fmt))
        model = load(export, device, max_seq=32, head=False)
    return model, tensors


def test_unified_loads_without_per_layer_inputs(unified_model):
    model, tensors = unified_model
    assert FAMILIES["gemma4_unified"] == "gemma4"
    assert model.cfg.ple_dim == 0
    tc = dict(GEMMA_12B)
    del tc["hidden_size_per_layer_input"]
    assert Config(tc).ple_dim == 0
    assert model.per_layer_input(0, [0]) is None
    assert model.layers[0].kv.k.shape == [1, 8, 32, 256]
    assert model.layers[1].kv.k.shape == [1, 1, 32, 512]
    for i, names in enumerate(("qkv", "qkk")):
        p = f"{model.export.prefix}layers.{i}.self_attn."
        w, fmt = model.layers[i].wq
        assert fmt == model.export.formats[i, "self_attn.q_proj"]
        assert torch.equal(w, torch.cat([tensors[f"{p}{n}_proj.weight"] for n in names]))


@pytest.mark.device
def test_unified_attention_weights_pack_exact(unified_model, device):
    model, _ = unified_model
    for layer in model.layers.values():
        w, fmt = layer.wq
        assert weights.check(w, fmt, device)


@pytest.mark.device
@pytest.mark.export
def test_shared_layer(export_dir, device):
    pytest.importorskip("transformers")
    from tensix_runner import pcc
    from tensix_runner.export import Export

    ex = Export(export_dir)
    if not ex.model_type.startswith("gemma4"):
        pytest.skip(f"{ex.model_type} is not a Gemma 4 export")
    c = Config(ex.text_config)
    i = c.first_shared
    if i == c.layers:
        pytest.skip("the export has no KV-sharing layers")
    model = load(ex, device, max_seq=256, layers=[i], head=False)
    res = pcc.check_layers(model, pcc.prompt_tokens(ex, 33), 32, [i], log=lambda s: None)
    assert {k[0] for k in res} == {c.source(i), i}
    assert all(r >= 0.99 for r, _ in res.values()), res


def test_fidelity_for_policy_and_mixed_mlp(monkeypatch):
    assert ops.fidelity_for("bfp4") == "hifi4"
    assert ops.fidelity_for("bfp4", bfp4_lofi=True) == "lofi"
    assert ops.fidelity_for("bfp8", bfp4_lofi=True) == "hifi4"
    assert ops.fidelity_for("bf16", bfp4_lofi=True) == "hifi4"
    seen = []
    monkeypatch.setattr(ops, "matrix", lambda dev, w, fmt, **kw: w)
    monkeypatch.setattr(ops, "linear", lambda x, w, fid="hifi4", mc=None: seen.append(fid) or x)
    monkeypatch.setattr(ops, "gelu_tanh", lambda x: x)
    fake_ttnn = MagicMock()
    fake_ttnn.multiply.side_effect = lambda a, b: a
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    mlp = ops.GeluTanhMLP(None, "g", "u", "d", ["bfp4", "bfp8", "bfp4"], bfp4_lofi=True)
    mlp("x")
    assert seen == ["lofi", "hifi4", "lofi"]


def test_bf16_swar_exhaustive_oracle():
    """All 65,536 BF16 16-bit patterns across representative floors have zero false rejections."""
    keys = [kernels.bf16_order_key(b) for b in range(0x10000)]
    assert keys[0x8000] == keys[0x0000] == 0x8000  # -0.0 and +0.0 map identically
    assert keys[0xFF80] == 0x007F  # -inf
    assert keys[0x7F80] == 0xFF80  # +inf
    assert keys[0x7FC0] == keys[0xFFC0] == 0xFFFF  # +NaN and -NaN
    floors = (0x0000, 0x3F80, 0x7FFF, 0x8000, 0xBFFF, 0xFF7F, 0xFF80, 0xFFFF)
    for floor in floors:
        for lo in range(0, 0x10000, 2):
            hi = lo + 1
            word = lo | (hi << 16)
            should_hit = keys[lo] > floor or keys[hi] > floor
            got_hit = kernels.swar_row_may_exceed((word,), floor)
            if should_hit:
                assert got_hit, f"false rejection floor={floor:#06x} lo={lo:#06x} hi={hi:#06x}"
        # Special values in both lanes independently
        for special in (0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7FFF, 0xFFFF):
            for word in (special | (0xFF80 << 16), 0xFF80 | (special << 16)):
                if keys[special] > floor:
                    assert kernels.swar_row_may_exceed((word,), floor)
    with pytest.raises(ValueError, match="floor"):
        kernels.swar_row_may_exceed((0,), 0x10000)


def test_head_lofi_guard_and_topk_swar_fallback(monkeypatch):
    with pytest.raises(ValueError, match="bfp4"):
        kernels.Head(None, torch.zeros(32, 32), fmt="bf16", head_lofi=True)
    with pytest.raises(ValueError, match="bfp4"):
        kernels.Head(None, torch.zeros(32, 32), fmt="bfp8", head_lofi=True)

    calls = []
    fake_ttnn = SimpleNamespace(bfloat4_b="bfp4_dt")
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    class FakeDeviceHead:
        def __init__(self, device, w, **kw):
            calls.append(kw)
            self.blocks = [(SimpleNamespace(dtype="bfp4_dt"), None)]

    monkeypatch.setitem(
        sys.modules,
        "lm_head_topk",
        SimpleNamespace(lmhead=SimpleNamespace(DeviceHead=FakeDeviceHead)),
    )
    monkeypatch.setitem(
        sys.modules, "lm_head_topk.lmhead", SimpleNamespace(DeviceHead=FakeDeviceHead)
    )
    # Without topk_swar support in dense_reader, topk_swar falls back cleanly.
    monkeypatch.setitem(kernels._STATE, "dr", SimpleNamespace(matmul=lambda x, w: x))
    h1 = kernels.Head(None, torch.zeros(512, 32), fmt="bfp4", head_lofi=True, topk_swar=True)
    assert h1.head_lofi is True and h1.topk_swar is False
    assert calls[-1]["fidelity"] == "lofi" and "topk_swar" not in calls[-1]
    # With TOPK_SWAR support in dense_reader, topk_swar=True is forwarded.
    monkeypatch.setitem(
        kernels._STATE,
        "dr",
        SimpleNamespace(TOPK_SWAR=False, matmul=lambda x, w, topk_swar=None: x),
    )
    h2 = kernels.Head(None, torch.zeros(512, 32), fmt="bfp4", head_lofi=True, topk_swar=True)
    assert h2.topk_swar is True and calls[-1]["topk_swar"] is True


def test_gemma4_decode_ring_matches_eager_and_falls_back(monkeypatch):
    model = object.__new__(Gemma4)
    model.device = "dev"
    model.ring_rows = 4
    expected_stream = [11, 12, 13, 14, 15, 99]

    def eager_decode(tok, pos):
        return expected_stream[pos - 10]

    model.decode = eager_decode
    # Fallback when ple.tok_advance_ring is absent.
    monkeypatch.setattr(kernels, "enabled", lambda: False)
    assert model.decode_ring(5, 10, 6, stop={99}) == expected_stream

    # Device ring path when ple.tok_advance_ring is present.
    fake_ttnn = MagicMock()
    fake_ttnn.to_torch.side_effect = lambda t: t
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    model.ids = lambda toks: torch.tensor([toks[0]], dtype=torch.int32)
    model.position = lambda p: (torch.tensor([p]), torch.tensor([[p]]))
    model._decode_step = lambda tok, pos, pos_u: torch.tensor([expected_stream[int(pos[0]) - 10]])

    class FakeRing:
        @staticmethod
        def history(device, rows):
            assert device == "dev" and rows == 4
            return torch.zeros((rows, 8), dtype=torch.int32)

        @staticmethod
        def advance(pos, pos_u, tok, hist, limit, *, pick=None):
            p = int(pos[0])
            assert p < limit
            val = (pick if pick is not None else tok)[0]
            hist[(p + 1) % hist.shape[0], 0] = val
            tok[0] = val
            pos[0] += 1
            pos_u[0, 0] += 1

    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setitem(sys.modules, "ple", SimpleNamespace(tok_ring=FakeRing))
    monkeypatch.setitem(sys.modules, "ple.tok_ring", FakeRing)
    seen = []
    got = model.decode_ring(5, 10, 6, stop={99}, on_token=seen.append)
    assert got == expected_stream and seen == expected_stream


def test_fast_head_bf16_scan_dtype_when_bfp4_scan_disabled(monkeypatch):
    """Disabling TENSIX_FAST_HEAD_BFP4_SCAN must select bfloat8_b (not bfloat4_b) for bf16 heads."""
    import types

    seen = {}
    fake_ttnn = SimpleNamespace(bfloat4_b="bfp4", bfloat8_b="bfp8")

    class FakeFastDeviceHead:
        def __init__(self, device, w, **kwargs):
            seen.update(kwargs)
            self.n_chips = 1

    fh_mod = types.ModuleType("lm_head_topk.fast_head")
    fh_mod.FastDeviceHead = FakeFastDeviceHead
    pkg = types.ModuleType("lm_head_topk")
    pkg.fast_head = fh_mod

    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    monkeypatch.setitem(sys.modules, "lm_head_topk", pkg)
    monkeypatch.setitem(sys.modules, "lm_head_topk.fast_head", fh_mod)
    monkeypatch.setenv("TENSIX_FAST_HEAD_BFP4_SCAN", "0")

    dev = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
    )
    kernels.FastHead(dev, torch.zeros(64, 64), fmt="bf16", rescore=True)
    assert seen["dtype"] == "bfp8" and seen["fidelity"] == "hifi4"
    seen.clear()
    kernels.FastHead(dev, torch.zeros(64, 64), fmt="bfp4", rescore=True)
    assert seen["dtype"] == "bfp4" and seen["fidelity"] == "lofi"
