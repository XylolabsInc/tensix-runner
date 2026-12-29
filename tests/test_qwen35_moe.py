# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3.5 MoE exports, expert packing, routing, shared gates and row counts on Blackhole."""

import os
from types import SimpleNamespace

import pytest
import torch
from conftest import write_export

from tensix_runner import kernels, weights
from tensix_runner.bfp import bfp
from tensix_runner.cli import main
from tensix_runner.export import EXPERT_DOWN, EXPERT_GATE_UP, Export, ExportError
from tensix_runner.models import FAMILIES, qwen35
from tensix_runner.models.qwen35_moe import (
    SHARED,
    SparseMLP,
    cached_pack,
    expert_format,
    expert_matrices,
    kernel_modules,
    pack_options,
    prompt_capacity,
    router_matrix,
    stored_expert_tiles,
    validate_weights,
)
from tensix_runner.pcc import pcc


def text_config(h=64):
    return {
        "model_type": "qwen3_5_moe_text",
        "num_hidden_layers": 2,
        "layer_types": ["full_attention", "linear_attention"],
        "vocab_size": 128,
        "hidden_size": h,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "num_experts": 32,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 1.0},
    }


def make_export(root, nested=False, corrupt=False, h=64, vocab=128, experts="bfp4"):
    """Two layers with independent, asymmetric weights on the output-channel BFP grids."""
    tc = text_config(h)
    tc["vocab_size"] = vocab
    cfg = {"model_type": "qwen3_5_moe", "text_config": tc} if nested else tc
    prefix = "model.language_model." if nested else "model."
    gen = torch.Generator().manual_seed(295)
    e, i, s = tc["num_experts"], tc["moe_intermediate_size"], tc["shared_expert_intermediate_size"]
    fmt = "bfp4" if nested else "bfp8"
    head_fmt = "bf16" if nested else "bfp8"

    def weight(shape, tag):
        w = torch.randn(shape, generator=gen) * 0.07
        if tag != "bf16":
            w = bfp(w.transpose(-1, -2).contiguous(), {"bfp4": 3, "bfp8": 7}[tag]).transpose(-1, -2)
        return w.bfloat16().contiguous()

    layers, tensors = {}, {}
    for layer in (0, 1):
        p = f"{prefix}layers.{layer}."
        mats = {
            EXPERT_GATE_UP: ((e, 2 * i, h), experts),
            EXPERT_DOWN: ((e, h, i), experts),
            "mlp.shared_expert_gate": ((1, h), "bf16"),
            SHARED + "gate_proj": ((s, h), fmt),
            SHARED + "up_proj": ((s, h), fmt),
            SHARED + "down_proj": ((h, s), fmt),
        }
        vectors = {"input_layernorm.weight": (h,), "post_attention_layernorm.weight": (h,)}
        if layer == 0:
            for name, shape in zip("qkvo", [(256, h), (64, h), (64, h), (h, 128)], strict=True):
                mats["self_attn." + name + "_proj"] = shape, fmt
            vectors.update({"self_attn.q_norm.weight": (64,), "self_attn.k_norm.weight": (64,)})
        else:
            for name, shape in zip(
                ("qkv", "z", "a", "b"), [(2048, h), (1024, h), (32, h), (32, h)], strict=True
            ):
                mats["linear_attn.in_proj_" + name] = shape, fmt
            mats["linear_attn.out_proj"] = ((h, 1024), fmt)
            vectors.update(
                {
                    "linear_attn.A_log": (32,),
                    "linear_attn.dt_bias": (32,),
                    "linear_attn.conv1d.weight": (2048, 1, 4),
                    "linear_attn.norm.weight": (32,),
                }
            )
        layers[str(layer)] = {
            key: {"format": tag, "online": False} for key, (_, tag) in mats.items()
        }
        for name, (shape, tag) in mats.items():
            tensors[p + name + ("" if name in (EXPERT_GATE_UP, EXPERT_DOWN) else ".weight")] = (
                weight(shape, tag)
            )
        tensors[p + "mlp.gate.weight"] = weight((e, h), "bf16")
        for key, shape in vectors.items():
            tensors[p + key] = torch.randn(shape, generator=gen).bfloat16()
    if corrupt:
        tensors[f"{prefix}layers.1.{EXPERT_GATE_UP}"][e - 1, i, 5] = 0.000127
    tensors[prefix + "embed_tokens.weight"] = weight((vocab, h), "bf16")
    tensors[prefix + "norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
    tensors["lm_head.weight"] = weight((32 * ((vocab + 31) // 32), h), head_fmt)[:vocab]
    extra = {"lm_head_tensor": "lm_head.weight"} if nested else {}
    if nested:
        tensors["mtp.layers.0." + EXPERT_DOWN] = torch.zeros(1)
        tensors["model.visual.layers.0." + EXPERT_DOWN] = torch.ones(1)
        tensors["model.visual.blocks.0.mlp.gate.weight"] = torch.zeros(1)
    return write_export(
        root, tensors, layers, cfg, lm_head=head_fmt, variant="router=bf16", **extra
    )


@pytest.fixture(scope="module", params=[False, True], ids=["ornith", "qwen"])
def checkpoint(tmp_path_factory, request):
    return make_export(tmp_path_factory.mktemp("moe"), nested=request.param)


def test_export_names_formats_and_selection(checkpoint, monkeypatch):
    ex = Export(checkpoint)
    c = qwen35.Config(ex.text_config, moe=True)
    nested = "text_config" in ex.config
    assert FAMILIES[ex.config["model_type"]] == FAMILIES[ex.model_type] == "qwen35"
    assert ex.prefix == ("model.language_model." if nested else "model.")
    assert ex.head_name == "lm_head.weight"
    assert ex.head_format == ("bf16" if nested else "bfp8")
    regular = "bfp4" if nested else "bfp8"
    assert all(ex.formats[0, SHARED + p + "_proj"] == regular for p in ("gate", "up", "down"))
    assert ex.formats[0, "self_attn.q_proj"] == ex.formats[1, "linear_attn.in_proj_qkv"] == regular
    matrices = list(ex.matrices([0]))
    assert all(i == 0 for i, *_ in matrices)
    for p in (EXPERT_GATE_UP, EXPERT_DOWN):
        assert (0, p, "bfp4", f"{ex.prefix}layers.0.{p}") in matrices
    assert (0, "mlp.gate", "bf16", ex.prefix + "layers.0.mlp.gate.weight") in matrices
    accessed = []
    part = ex.part

    def read(name):
        accessed.append(name)
        return part(name)

    monkeypatch.setattr(ex, "part", read)
    validate_weights(ex, c, [1])
    assert accessed and all(name.startswith(ex.prefix + "layers.1.") for name in accessed)
    assert main(["check", str(checkpoint), "--layers", "0,1", "--host"]) == 0


def test_later_expert_is_checked_separately(tmp_path, monkeypatch, capsys):
    root = make_export(tmp_path, corrupt=True)
    get = Export.get

    def ordinary(self, name):
        assert not name.endswith((EXPERT_GATE_UP, EXPERT_DOWN))
        return get(self, name)

    monkeypatch.setattr(Export, "get", ordinary)
    assert main(["check", str(root), "--layers", "1", "--host"]) == 1
    assert "MOVED layer 1 expert 31 mlp.experts.up_proj (bfp4)" in capsys.readouterr().out


def test_partial_head_tile_is_checked(tmp_path):
    root = make_export(tmp_path, vocab=95)
    assert main(["check", str(root), "--layers", "0", "--host"]) == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("layer_types", ["other", "full_attention"]),
        ("attention_bias", True),
        ("attn_output_gate", False),
        ("hidden_act", "gelu"),
        ("rope_parameters", {"rope_type": "yarn"}),
        ("expert_bias", True),
        ("norm_topk_prob", False),
        ("scoring_func", "sigmoid"),
        ("num_shared_experts", 2),
        ("num_experts", 31),
        ("num_experts", 1056),
        ("num_experts_per_tok", 9),
        ("num_experts_per_tok", 0),
        ("hidden_size", 63),
        ("moe_intermediate_size", 63),
        ("shared_expert_intermediate_size", 63),
        ("head_dim", 96),
    ],
)
def test_unsupported_config(field, value):
    with pytest.raises(
        NotImplementedError, match="rope_type" if field == "rope_parameters" else field
    ):
        qwen35.Config(dict(text_config(), **{field: value}), moe=True)


def test_format_shape_and_bias_refusals(checkpoint):
    ex = Export(checkpoint)
    c = qwen35.Config(ex.text_config, moe=True)
    for proj in (EXPERT_GATE_UP, EXPERT_DOWN, "mlp.gate", "mlp.shared_expert_gate"):
        previous = ex.formats[0, proj]
        ex.formats[0, proj] = "bfp8"
        with pytest.raises(NotImplementedError, match=proj):
            validate_weights(ex, c, [0])
        ex.formats[0, proj] = previous
    key = (0, SHARED + "up_proj")
    tag = ex.formats.pop(key)
    with pytest.raises(ExportError, match="no format"):
        validate_weights(ex, c, [0])
    ex.formats[key] = tag
    c.moe.width *= 2
    with pytest.raises(ExportError, match=EXPERT_GATE_UP):
        validate_weights(ex, c, [0])
    c.moe.width //= 2
    ex.weight_map[ex.prefix + "layers.0.mlp.experts.gate_up_proj_bias"] = "unused"
    with pytest.raises(NotImplementedError, match="bias"):
        validate_weights(ex, c, [0])
    del ex.weight_map[ex.name(1, EXPERT_DOWN)]
    with pytest.raises(ExportError, match=EXPERT_DOWN):
        validate_weights(ex, c, [1])


def test_kernel_and_drafting_refusals(checkpoint, monkeypatch):
    monkeypatch.delenv("TENSIX_KERNELS", raising=False)
    monkeypatch.setattr(kernels, "enabled", lambda: False)
    with pytest.raises(NotImplementedError, match="TENSIX_KERNELS"):
        kernel_modules()
    with pytest.raises(NotImplementedError, match="MTP"):
        qwen35.Mtp(SimpleNamespace(export=Export(checkpoint), device=None))
    with pytest.raises(NotImplementedError, match="speculative verification"):
        qwen35.Qwen35.verify(SimpleNamespace(cfg=SimpleNamespace(moe=True)), [1, 2], 0)
    for opt in (["--mtp", "--prefill", "4"], ["--spec", "2"], ["--verify", "2"]):
        pytest.importorskip("ttnn")
        with pytest.raises(NotImplementedError, match="MTP"):
            main(["pcc", str(checkpoint), *opt])


def test_dense_feed_forward_selection(monkeypatch):
    tc = dict(text_config(), model_type="qwen3_5_text")
    cfg = qwen35.Config(tc)
    assert cfg.moe is None
    dense = torch.eye(64).bfloat16()
    ex = SimpleNamespace(
        prefix="model.",
        formats={(0, f"mlp.{p}_proj"): "bfp4" for p in ("gate", "up", "down")},
        get=lambda name: dense,
    )
    model = SimpleNamespace(cfg=cfg, export=ex, device=None, offset_norm=lambda w: w)
    monkeypatch.setattr(qwen35, "GatedAttention", lambda *a: None)
    monkeypatch.setattr(qwen35.ops, "matrix", lambda dev, w, fmt: w)
    layer = qwen35.Qwen35Layer(model, 0)
    assert isinstance(layer.mlp, qwen35.ops.SwiGLU)
    assert layer.mlp.gate is layer.mlp.up is layer.mlp.down is dense


def test_pack_input(checkpoint):
    ex = Export(checkpoint)
    gu, down = expert_matrices(ex, 0)
    stored = ex.get(ex.name(0, EXPERT_GATE_UP))
    d = ex.get(ex.name(0, EXPERT_DOWN))
    up, gate = gu.transpose(1, 2).chunk(2, dim=1)
    assert gu.is_contiguous() and down.is_contiguous()
    assert torch.equal(torch.cat((gate, up), dim=1), stored)
    assert torch.equal(down.transpose(1, 2), d)


def test_stored_expert_tiles(tmp_path):
    """Per chip the stored tiles hold the values expert_matrices gives, the shared expert last."""
    from packed_twin import pack_twin

    from tensix_runner.packed_export import _matrix

    source = make_export(tmp_path / "bf16", nested=True)
    pack_twin(source, tmp_path / "packed")
    ex, plain = Export(tmp_path / "packed"), Export(source)
    names = [ex.name(0, SHARED + p + "_proj") for p in ("gate", "up", "down")]
    gu, down = expert_matrices(plain, 0)
    s_gate, s_up, s_down = (plain.get(name).T for name in names)
    up, gate = gu.chunk(2, dim=2)
    want = [torch.cat((a, b[None])) for a, b in ((gate, s_gate), (up, s_up), (down, s_down))]

    def values(parts):
        out = []
        for a in parts:
            r, c = a.shape[:2]
            out.append(
                _matrix(torch.from_numpy(a.reshape(r * c, -1).copy()), "bfp4", (r * 32, c * 32))
            )
        return torch.stack(out)

    for chips in (1, 2, 3):  # 64 inner values are two tiles: the third chip gets zeros
        parts = stored_expert_tiles(ex, 0, "bfp4", chips, names)
        assert len(parts) == chips
        for k, axis in ((0, 2), (1, 2), (2, 1)):
            full = torch.cat([values(part[k]) for part in parts], dim=axis)
            n = want[k].shape[axis]
            assert torch.equal(full.narrow(axis, 0, n), want[k])
            assert not full.narrow(axis, n, full.shape[axis] - n).any()
    assert len(stored_expert_tiles(ex, 0, "bfp4")[0][0]) == gu.shape[0]
    assert stored_expert_tiles(ex, 0, "bfp8") is None
    assert stored_expert_tiles(plain, 0, "bfp4") is None
    name = ex.name(0, EXPERT_DOWN)
    ex.records[name]["bf16_sha256"] = "0" * 64
    ex._verified.clear()
    with pytest.raises(ExportError, match="bf16_sha256"):
        stored_expert_tiles(ex, 0, "bfp4")


def check_native_grid(gu, down, fmt="bfp4"):
    """Check the pack's transposed halves against native TT-NN packing of each stored projection."""
    for matrix, d in zip(gu, down, strict=True):
        for projection in (*matrix.chunk(2, dim=1), d):
            assert weights.check(projection.T, fmt)


@pytest.mark.device
def test_native_grid(checkpoint):
    pytest.importorskip("ttnn")
    try:
        check_native_grid(*expert_matrices(Export(checkpoint), 0))
    except RuntimeError as err:
        # The pinned wheel queries the HAL's tile alignment even for a host tensor.
        if "No chips detected in the cluster" not in str(err):
            raise
        pytest.skip("the TT-NN host packer needs a chip or simulator for tile alignment")


def test_router_column_and_padding():
    r = torch.arange(256 * 32).view(256, 32).bfloat16()
    s = -torch.arange(32).view(1, 32).bfloat16()
    ex = SimpleNamespace(
        name=lambda layer, proj: proj, get={"mlp.gate": r, "mlp.shared_expert_gate": s}.__getitem__
    )
    w = router_matrix(ex, 0)
    assert w.shape == (288, 32) and torch.equal(w[:256], r)
    assert torch.equal(w[256], s[0]) and not w[257:].any()


def route_oracle(logits, e, k):
    """Full FP32 softmax, stable expert IDs, BF16 top-k weights and an independent shared gate."""
    routed = logits[:, :e].float()
    ids = torch.argsort(routed, descending=True, stable=True)[:, :k]
    picked = routed.softmax(-1).gather(1, ids)
    return (
        ids,
        (picked / picked.sum(-1, keepdim=True)).bfloat16(),
        logits[:, e : e + 1].sigmoid().bfloat16(),
    )


def test_routing_oracle():
    logits = torch.zeros(3, 288)
    logits[:, 257:] = 1000
    logits[1, 8] = 1.0001
    logits[1, :8] = 1
    logits[1, 256] = 100
    ids, coef, shared = route_oracle(logits, 256, 8)
    assert ids[0].tolist() == list(range(8))
    assert ids[1].tolist() == [8, *range(7)]
    assert logits[1, 8].bfloat16() == logits[1, 0].bfloat16()
    assert torch.equal(coef, logits.gather(1, ids).softmax(-1).bfloat16())
    assert shared[:, 0].tolist() == [0.5, 1.0, 0.5]
    routed = (coef.float() * ids).sum(-1)
    assert torch.equal(routed + 2 * shared[:, 0], torch.tensor([4.5, 5.625, 4.5]))


@pytest.fixture
def moe_modules(monkeypatch):
    pytest.importorskip("ttnn")
    path = os.environ.get("TENSIX_KERNELS")
    if not path:
        pytest.skip("set TENSIX_KERNELS to the public kernels checkout")
    monkeypatch.syspath_prepend(path)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    from dense_reader import linear

    monkeypatch.setitem(kernels._STATE, "dr", linear)
    return kernel_modules()


def compare_pack(moe8, gu_bytes, dn_bytes, table, pack, gu, down):
    """Invert the bank offsets, paired gate/up tiles and per-core down-column runs."""
    kt, it, banks = pack["H"] // 32, pack["I"] // 32, pack["banks"]
    tb = pack["tb"]
    values = {576: moe8.bfp4_values, 1088: moe8.bfp8_values}[tb]

    def matrix(data, rows, cols):
        tiles = values(data.reshape(rows, cols, tb))
        return torch.from_numpy(tiles.transpose(0, 2, 1, 3).reshape(rows * 32, cols * 32).copy())

    for e in range(pack["E"]):
        for bank in range(banks):
            first, count = moe8.gu_pairs(e, bank, banks, it)
            if count:
                offset = int(table[e, bank])
                raw = gu_bytes[bank, offset : offset + 2 * count * kt * tb].reshape(
                    kt, count, 2, tb
                )
                cols = slice(first * 32, (first + count) * 32)
                up, gate = gu[e].chunk(2, dim=1)
                assert torch.equal(matrix(raw[:, :, 0], kt, count), gate[:, cols])
                assert torch.equal(matrix(raw[:, :, 1], kt, count), up[:, cols])
            start = pack["dn_cols"][bank][0]
            for pos, width in pack["dn_core"][bank]:
                if width:
                    offset = (e * pack["dn_width"] + pos) * it * tb
                    raw = dn_bytes[bank, offset : offset + it * width * tb]
                    assert torch.equal(
                        matrix(raw, it, width),
                        down[e, :, (start + pos) * 32 : (start + pos + width) * 32],
                    )


@pytest.mark.parametrize("fmt", ["bfp4", "bfp8"])
def test_host_pack_round_trip(tmp_path, moe_modules, fmt):
    ex = Export(make_export(tmp_path, experts=fmt))
    validate_weights(ex, qwen35.Config(ex.text_config, moe=True), [0, 1])
    gu, down = expert_matrices(ex, 0)
    moe8 = moe_modules[1]
    packed = moe8.pack_host(gu, down, 3, kblock=False, **pack_options(moe8, expert_format(ex, 0)))
    compare_pack(moe8, packed["gu_data"], packed["dn_data"], packed["table"], packed, gu, down)


def test_cached_pack_of_the_other_format_is_not_used(tmp_path):
    assert cached_pack(None, "bfp4") is cached_pack(tmp_path, "bfp4") is None
    (tmp_path / "meta.json").write_text('{"E": 4}')
    assert cached_pack(tmp_path, "bfp4") == {"E": 4} and cached_pack(tmp_path, "bfp8") is None
    (tmp_path / "meta.json").write_text('{"E": 4, "dtype": "bfp8"}')
    assert cached_pack(tmp_path, "bfp4") is None and cached_pack(tmp_path, "bfp8")["E"] == 4


def test_budget_accounts_for_layer_head_and_fragmentation(checkpoint, moe_modules):
    ex = Export(checkpoint)
    cfg = qwen35.Config(ex.text_config, moe=True)
    info = SimpleNamespace(grid=(8, 8), dram_banks=7, l1_bytes=2**20)

    def capacity(layers, head, free, span):
        view = SimpleNamespace(
            total_bytes_free_per_bank=free, largest_contiguous_bytes_free_per_bank=span
        )
        return prompt_capacity(ex, cfg, layers, head, 256, info, view, moe_modules[2])

    assert capacity([0, 1], True, 2**30, 2**30) == 256
    with pytest.raises(MemoryError, match="largest block"):
        capacity([0], False, 2**30, 2048)
    with pytest.raises(MemoryError, match="head=True"):
        capacity([0, 1], True, 65536, 65536)


def moe_oracle(x, ex, layer):
    """Compute both branches from the stored [out, in] weights, independent of pack layout."""

    def matrix(name):
        return ex.get(ex.name(layer, name)).float()

    logits = x @ torch.cat((matrix("mlp.gate"), matrix("mlp.shared_expert_gate"))).T
    ids, coeff, shared_gate = route_oracle(logits, ex.text_config["num_experts"], 8)
    gu, down = matrix(EXPERT_GATE_UP), matrix(EXPERT_DOWN)
    routed = torch.zeros_like(x)
    for slot in range(8):
        chosen = ids[:, slot]
        gate, up = torch.bmm(gu[chosen], x.unsqueeze(-1)).squeeze(-1).chunk(2, dim=-1)
        mid = (torch.nn.functional.silu(gate) * up * coeff[:, slot, None]).unsqueeze(-1)
        routed += torch.bmm(down[chosen], mid).squeeze(-1)
    gate, up, down = (matrix(SHARED + p + "_proj") for p in ("gate", "up", "down"))
    shared = (torch.nn.functional.silu(x @ gate.T) * (x @ up.T)) @ down.T
    return ids, coeff, shared_gate, routed + shared_gate.float() * shared


def test_host_formula_against_transformers(checkpoint):
    modeling = pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    ex = Export(checkpoint)
    block = modeling.Qwen3_5MoeSparseMoeBlock(Qwen3_5MoeTextConfig(**ex.text_config)).float().eval()
    prefix = ex.prefix + "layers.0.mlp."
    block.load_state_dict(
        {n[len(prefix) :]: ex.get(n) for n in ex.weight_map if n.startswith(prefix)}
    )
    x = torch.randn(9, ex.text_config["hidden_size"], generator=torch.Generator().manual_seed(81))
    ids, coef, _, want = moe_oracle(x, ex, 0)
    with torch.no_grad():
        logits, ref_coef, ref_ids = block.gate(x)
        out = block(x.unsqueeze(0))
    ranked = logits.sort(descending=True).values
    assert (ranked[:, 7] > ranked[:, 8]).all()
    assert torch.equal(ids, ref_ids) and torch.equal(coef, ref_coef.bfloat16())
    assert pcc(want, out[0]) > 0.9999


@pytest.mark.device
@pytest.mark.parametrize("fmt", ["bfp4", "bfp8"])
def test_blackhole_pack_and_expert_rows(tmp_path, device, moe_modules, monkeypatch, fmt):
    import ttnn

    if device.arch() != ttnn.device.Arch.BLACKHOLE:
        pytest.skip("Qwen3.5 MoE runs on Blackhole")
    h = 256
    ex = Export(make_export(tmp_path, h=h, experts=fmt))
    c = qwen35.Config(ex.text_config, moe=True)
    info = qwen35.info(device)
    model = SimpleNamespace(
        export=ex, device=device, cfg=c, moe_kernels=moe_modules, device_info=info, moe_rows=64
    )
    lookup = ex.get
    router = torch.zeros(c.moe.experts, h, dtype=torch.bfloat16)
    router[:7, 0], router[7:9, 0], router[8, 1] = 2, 1, 1 / 1024
    shared = torch.zeros(1, h, dtype=torch.bfloat16)
    shared[0, 2] = 64
    overrides = {ex.name(i, "mlp.gate"): router for i in (0, 1)}
    overrides.update({ex.name(i, "mlp.shared_expert_gate"): shared for i in (0, 1)})
    monkeypatch.setattr(
        ex, "get", lambda name: overrides[name] if name in overrides else lookup(name)
    )
    moe8, grouped = moe_modules[1:3]
    records = []

    def host(t):
        return ttnn.to_torch(t).reshape(-1, t.shape[-1])

    route, grouped_moe = moe8.route, grouped.moe

    def capture_short(logits, ids, coef, *args, **kw):
        result = route(logits, ids, coef, *args, **kw)
        records.append((host(ids), host(coef), host(kw["shared"])))
        return result

    def capture_long(x, *args, **kw):
        y, b = grouped_moe(x, *args, **kw)
        records.append(tuple(host(b[key])[: x.shape[-2]] for key in ("ids", "w", "shared")))
        return y, b

    monkeypatch.setattr(moe8, "route", capture_short)
    monkeypatch.setattr(grouped, "moe", capture_long)
    x = torch.randn(130, h, generator=torch.Generator().manual_seed(447)).bfloat16()
    x[:, 0] = 1
    x[:, 1] = torch.where(torch.arange(130) % 2 == 0, 1, -1)
    x[:, 2] = torch.where(torch.arange(130) < 64, 1.0, -1 / 32)
    x[0, :3] = 0

    def bank_bytes(t, banks):
        raw = ttnn.to_torch(t)
        return raw.reshape(-1, banks, 64).transpose(0, 1).reshape(banks, -1).numpy()

    for layer in (0, 1):
        stored_norm = ex.get(f"{ex.prefix}layers.{layer}.post_attention_layernorm.weight")
        norm = qwen35.Qwen35.offset_norm(model, stored_norm)
        assert torch.equal(host(norm).flatten(), (1 + stored_norm.float()).bfloat16())
        if layer == 1:
            # A BF16 up matrix beside a BFP8 gate takes the unfused shared MLP path.
            ex.formats[layer, SHARED + "up_proj"] = "bf16"
        mlp = SparseMLP(model, layer)
        gu, d = expert_matrices(ex, layer)
        check_native_grid(gu, d, fmt)
        pack, banks = mlp.pack, mlp.pack["banks"]

        compare_pack(
            moe8,
            bank_bytes(pack["gu"], banks),
            bank_bytes(pack["dn"], banks),
            ttnn.to_torch(pack["gu_table"]).numpy(),
            pack,
            gu,
            d,
        )
        for n in (1, 2, 32, 33, 130):
            ids, coef, gate, want = moe_oracle(x[:n].float(), ex, layer)
            records.clear()
            # Partial prompts have finite logical padding in their residual stream.
            rows = n if n == 1 else (n + 31) // 32 * 32
            xp = torch.nn.functional.pad(x[:n], (0, 0, 0, rows - n))
            tx = ttnn.from_torch(
                xp.reshape(1, 1, rows, h),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
            )
            got = host(mlp(tx, n)).float()
            actual_ids, actual_coef, actual_gate = (
                torch.cat(parts) for parts in zip(*records, strict=True)
            )
            assert torch.equal(actual_ids.long(), ids)
            for actual, expected in ((actual_coef, coef), (actual_gate, gate)):
                step = (
                    torch.nextafter(expected, torch.full_like(expected, float("inf"))) - expected
                ).float()
                assert ((actual.float() - expected.float()).abs() <= step).all()
            assert pcc(got[:n], want) >= 0.99, (layer, n)
            assert torch.isfinite(got).all() and not got[n:].any()


def test_model_uploads_only_selected_layers_and_head(checkpoint, monkeypatch):
    import sys

    from tensix_runner.models.qwen3 import Qwen3

    ex = Export(checkpoint)
    uploads, heads, layers = [], [], []
    dev = SimpleNamespace(arch=lambda: "bh")
    tt = SimpleNamespace(
        device=SimpleNamespace(Arch=SimpleNamespace(BLACKHOLE="bh")),
        BufferType=SimpleNamespace(DRAM="dram"),
        ROW_MAJOR_LAYOUT="rows",
        bfloat16="bf16",
        DRAM_MEMORY_CONFIG="dram",
        get_memory_view=lambda *args: object(),
        as_tensor=lambda w, **kwargs: w,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(qwen35, "kernel_modules", lambda: (None,) * 4)
    monkeypatch.setattr(qwen35, "prompt_capacity", lambda *args: 64)
    monkeypatch.setattr(qwen35, "info", lambda dev: object())
    monkeypatch.setattr(qwen35, "Qwen35Rope", lambda *args: None)
    monkeypatch.setattr(qwen35, "Qwen35Layer", lambda model, i: layers.append(i))
    monkeypatch.setattr(qwen35.Qwen35, "offset_norm", lambda model, w: w)
    monkeypatch.setattr(Qwen3, "decode_configs", lambda *args: {})
    monkeypatch.setitem(
        sys.modules,
        "lm_head_topk",
        SimpleNamespace(
            lmhead=SimpleNamespace(DeviceHead=lambda dev, w, **kw: heads.append((w, kw)))
        ),
    )
    get = ex.get

    def read(name):
        uploads.append(name)
        return get(name)

    monkeypatch.setattr(ex, "get", read)
    qwen35.Qwen35(ex, dev, layers=[1], head=False)
    assert layers == [1] and not uploads and not heads
    qwen35.Qwen35(ex, dev, layers=[0], head=True)
    assert layers == [1, 0]
    assert uploads == [ex.embed_name, ex.prefix + "norm.weight", ex.head_name]
    w, kw = heads[0]
    assert kw["fmt"] == ex.head_format and kw["device_pick"] and kw["logits"] == "float32"
    assert kw["rows"] is None and kw["valid"] == ex.text_config["vocab_size"]
    assert torch.equal(w[: kw["valid"]], get(ex.head_name)) and not w[kw["valid"] :].any()


@pytest.mark.parametrize("key,value", [("online_signs", [1]), ("online_block", 32)])
def test_manifest_global_rotation_is_refused(tmp_path, key, value):
    import json

    root = make_export(tmp_path)
    path = root / "quant4.json"
    manifest = json.loads(path.read_text())
    manifest[key] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ExportError, match=key):
        Export(root)
