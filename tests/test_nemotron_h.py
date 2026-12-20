# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Nemotron-H export validation, memory admission and eager sequence math on the host."""

import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch
from conftest import write_export

from tensix_runner import kernels
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES
from tensix_runner.models import nemotron_h as family
from tensix_runner.models.nemotron_h_export import Config

PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
KINDS = {"M": "mamba", "E": "moe", "*": "attention", "-": "mlp"}
# NVIDIA-Nemotron-3-Nano-4B-BF16's schedule: dense ReLU-squared MLPs ('-') and no experts.
DENSE_PATTERN = "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-"


def dense_config(pattern=DENSE_PATTERN, **overrides):
    """The 4B's text config as the upstream config.json writes it."""
    return {
        "model_type": "nemotron_h",
        "num_hidden_layers": len(pattern),
        "hybrid_override_pattern": pattern,
        "hidden_size": 3136,
        "intermediate_size": 12544,
        "vocab_size": 131072,
        "max_position_embeddings": 262144,
        "layer_norm_epsilon": 1e-5,
        "rms_norm_eps": 1e-5,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "n_groups": 8,
        "mamba_num_heads": 96,
        "mamba_head_dim": 80,
        "ssm_state_size": 128,
        "conv_kernel": 4,
        "chunk_size": 256,
        "expand": 2,
        "mamba_hidden_act": "silu",
        "mlp_hidden_act": "relu2",
        "use_conv_bias": True,
        "use_bias": False,
        "mlp_bias": False,
        "mamba_proj_bias": False,
        "attention_bias": False,
        "residual_in_fp32": False,
        "tie_word_embeddings": False,
        "sliding_window": None,
        **overrides,
    }


def dense_metadata(cfg, pattern, mlp="bfp8", in_proj="bfp8"):
    """The 4B's index and headers, written out independently of the runner's shape tables."""
    tensors, manifest = {}, {}
    d, v = cfg["hidden_size"], cfg["vocab_size"]
    q = cfg["num_attention_heads"] * cfg["head_dim"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    inner = cfg["mamba_num_heads"] * cfg["mamba_head_dim"]
    conv = inner + 2 * cfg["n_groups"] * cfg["ssm_state_size"]
    heads = cfg["mamba_num_heads"]
    tensors["backbone.embeddings.weight"] = ((v, d), "BF16")
    tensors["backbone.norm_f.weight"] = ((d,), "BF16")
    tensors["lm_head.weight"] = ((v, d), "BF16")
    for i, kind in enumerate(pattern):
        base = f"backbone.layers.{i}."
        tensors[base + "norm.weight"] = ((d,), "BF16")
        formats = manifest[str(i)] = {}

        def matrix(proj, shape, fmt, formats=formats, base=base):
            formats["mixer." + proj] = {"format": fmt, "online": False}
            tensors[base + "mixer." + proj + ".weight"] = (shape, "BF16")

        if kind == "M":
            matrix("in_proj", (inner + conv + heads, d), in_proj)
            matrix("out_proj", (d, inner), "bfp8")
            for key, shape in (
                ("A_log", (heads,)),
                ("D", (heads,)),
                ("dt_bias", (heads,)),
                ("norm.weight", (inner,)),
                ("conv1d.weight", (conv, 1, 4)),
                ("conv1d.bias", (conv,)),
            ):
                tensors[base + "mixer." + key] = (shape, "BF16")
        elif kind == "-":
            matrix("up_proj", (cfg["intermediate_size"], d), mlp)
            matrix("down_proj", (d, cfg["intermediate_size"]), mlp)
        else:
            for p, shape in (("q", (q, d)), ("k", (kv, d)), ("v", (kv, d)), ("o", (d, q))):
                matrix(p + "_proj", shape, "bfp8")
    return tensors, manifest


def config(lightning=False, pattern=PATTERN):
    cfg = {
        "model_type": "nemotron_h",
        "num_hidden_layers": len(pattern),
        "hidden_size": 2688,
        "vocab_size": 131072,
        "max_position_embeddings": 262144,
        "layer_norm_epsilon": 1e-5,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "n_groups": 8,
        "mamba_num_heads": 64,
        "mamba_head_dim": 64,
        "ssm_state_size": 128,
        "conv_kernel": 4,
        "chunk_size": 128,
        "n_routed_experts": 128,
        "num_experts_per_tok": 6,
        "routed_scaling_factor": 2.5,
        "moe_intermediate_size": 1856,
        "moe_shared_expert_intermediate_size": 3712,
    }
    if lightning:
        cfg.update(layers_block_type=[KINDS[p] for p in pattern], mtp_layers_block_type=[])
    else:
        cfg["hybrid_override_pattern"] = pattern
    return cfg


def export_metadata(cfg, lightning, pattern):
    """Build the upstream index and headers independently of the runner's shape calculations."""
    tensors, manifest = {}, {}
    d, v = cfg["hidden_size"], cfg["vocab_size"]
    q = cfg["num_attention_heads"] * cfg["head_dim"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    routed, shared = cfg["moe_intermediate_size"], cfg["moe_shared_expert_intermediate_size"]

    def tensor(name, shape, dtype="BF16"):
        tensors[name] = (shape, dtype)

    tensor("backbone.embeddings.weight", (v, d))
    tensor("backbone.norm_f.weight", (d,))
    tensor("lm_head.weight", (v, d))
    for i, kind in enumerate(pattern):
        base = f"backbone.layers.{i}."
        tensor(base + "norm.weight", (d,))
        formats = manifest[str(i)] = {}

        def matrix(proj, shape, fmt, formats=formats, base=base):
            formats["mixer." + proj] = {"format": fmt, "online": False}
            if proj.startswith("experts."):
                for e in reversed(range(128)):
                    tensor(base + f"mixer.experts.{e}." + proj.split(".")[1] + ".weight", shape)
            else:
                tensor(base + "mixer." + proj + ".weight", shape)

        other = "bfp8" if lightning else "bfp4"
        if kind == "M":
            matrix("in_proj", (10304, d), other)
            matrix("out_proj", (d, 4096), "bfp8")
            for key in ("A_log", "D"):
                tensor(base + "mixer." + key, (64,), "BF16" if lightning else "F32")
            for key, shape in (
                ("dt_bias", (64,)),
                ("norm.weight", (4096,)),
                ("conv1d.weight", (6144, 1, 4)),
                ("conv1d.bias", (6144,)),
            ):
                tensor(base + "mixer." + key, shape)
        if kind == "E":
            matrix("experts.up_proj", (routed, d), "bfp4")
            matrix("experts.down_proj", (d, routed), "bfp4")
            matrix("shared_experts.up_proj", (shared, d), other)
            matrix("shared_experts.down_proj", (d, shared), other)
            tensor(base + "mixer.gate.weight", (128, d))
            tensor(base + "mixer.gate.e_score_correction_bias", (128,), "F32")
        if kind == "*":
            for p, shape in (("q", (q, d)), ("k", (kv, d)), ("v", (kv, d)), ("o", (d, q))):
                matrix(p + "_proj", shape, "bfp8")
    return tensors, manifest


@pytest.fixture(params=[False, True], ids=["nano", "lightning"])
def indexed(tmp_path, monkeypatch, request):
    """Index the full export with synthetic shard headers, without materializing 31B values."""
    lightning = request.param
    cfg = config(lightning)
    tensors, formats = export_metadata(cfg, lightning, PATTERN)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "quant4.json").write_text(json.dumps({"layers": formats, "lm_head": "bf16"}))
    mapping = {name: "shard" for name in tensors}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))

    def part(ex, name):
        shape, dtype = tensors[name]
        return SimpleNamespace(get_shape=lambda: shape, get_dtype=lambda: dtype)

    monkeypatch.setattr(Export, "part", part)
    return tmp_path, tensors, lightning


def test_schedule_and_admission(indexed):
    path, _, lightning = indexed
    ex = Export(path)
    cfg = ex.layout.cfg
    assert FAMILIES["nemotron_h"] == "nemotron_h"
    assert ex.embed_name == "backbone.embeddings.weight" and ex.head_name == "lm_head.weight"
    assert cfg.types == tuple(KINDS[k] for k in PATTERN)
    assert [i for i, kind in enumerate(cfg.types) if kind == "attention"] == [5, 12, 19, 26, 33, 42]
    assert len(ex.weight_map) == 6243
    variant = "bfp8" if lightning else "bfp4"
    assert (
        ex.formats[0, "mixer.in_proj"] == ex.formats[1, "mixer.shared_experts.up_proj"] == variant
    )
    items = list(ex.matrices({0, 1, 5}))
    assert len(items) == 264
    for direction in ("up_proj", "down_proj"):
        selected = [
            (p, f)
            for _, p, f, _ in items
            if p.startswith("mixer.experts.") and p.endswith(direction)
        ]
        assert selected == [(f"mixer.experts.{i}.{direction}", "bfp4") for i in range(128)]
    assert ex.layout.weight_bytes(range(52), True) == (19533076352 if lightning else 18985074304)

    def memory(n):
        return SimpleNamespace(
            total_bytes_free_per_bank=n, largest_contiguous_bytes_free_per_bank=n
        )

    for use_kernels in (False, True):
        ex.layout.plan(range(52), True, 1024, 8, use_kernels).admit(memory(4278190080))
        with pytest.raises(MemoryError, match=r"required \d+ bytes, available"):
            ex.layout.plan(range(52), True, 1024, 6, use_kernels).admit(memory(2**31))
        part = ex.layout.plan([0, 1, 5], False, 1024, 6, use_kernels)
        part.admit(memory(2**31))
        fragmented = memory(2**31)
        fragmented.largest_contiguous_bytes_free_per_bank = part.contiguous_per_bank - 1
        with pytest.raises(MemoryError, match="contiguous"):
            part.admit(fragmented)


def test_corrupt_header_or_index(indexed):
    path, tensors, _ = indexed
    name = "backbone.layers.1.mixer.experts.12.down_proj.weight"
    tensors[name] = ((1856, 2688), "BF16")
    with pytest.raises(ExportError, match=name):
        Export(path)
    tensors[name] = ((2688, 1856), "BF16")
    bias = "backbone.layers.1.mixer.gate.e_score_correction_bias"
    tensors[bias] = ((128,), "BF16")
    with pytest.raises(ExportError, match=bias):
        Export(path)
    tensors[bias] = ((128,), "F32")
    ix = path / "model.safetensors.index.json"
    index = json.loads(ix.read_text())
    del index["weight_map"][name]
    ix.write_text(json.dumps(index))
    with pytest.raises(ExportError, match=name):
        Export(path)


def test_conflicting_manifest(indexed):
    path, _, _ = indexed
    manifest = path / "quant4.json"
    raw = json.loads(manifest.read_text())
    raw["layers"]["5"]["mixer.k_proj"]["format"] = "bfp4"
    manifest.write_text(json.dumps(raw))
    with pytest.raises(ExportError, match="k_proj"):
        Export(path)
    raw["layers"]["5"] = raw["layers"]["0"]
    manifest.write_text(json.dumps(raw))
    with pytest.raises(ExportError, match="manifest"):
        Export(path)


def test_native_aliases_and_conflicting_schedules():
    cfg = config(pattern="M*E")
    cfg["layers_block_type"] = ["linear_attention", "full_attention", "moe"]
    assert Config(cfg).types == ("mamba", "attention", "moe")
    cfg["layers_block_type"].reverse()
    with pytest.raises(ExportError, match="conflicting"):
        Config(cfg)
    with pytest.raises(ExportError, match="num|layers"):
        Config(dict(cfg, num_hidden_layers=2))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hybrid_override_pattern", "="),
        ("hybrid_override_pattern", "Z"),
        ("mamba_head_dim", 81),
        ("chunk_size", 100),
        ("n_groups", 1),
        ("ssm_state_size", 64),
        ("mamba_ssm_cache_dtype", "bfloat16"),
        ("mamba_hidden_act", "relu"),
        ("time_step_limit", [0.001, 1]),
        ("use_conv_bias", False),
        ("attention_bias", True),
        ("moe_latent_size", 32),
        ("mlp_hidden_act", "silu"),
        ("norm_topk_prob", False),
        ("n_group", 2),
        ("num_experts_per_tok", 8),
        ("n_shared_experts", 0),
        ("sliding_window", 32),
        ("residual_in_fp32", True),
        ("num_nextn_predict_layers", 1),
        ("mtp_layers_block_type", ["moe"]),
    ],
)
def test_refusals(field, value):
    with pytest.raises(NotImplementedError, match=field):
        Config({**config(), field: value})


@pytest.fixture
def small_export(tmp_path):
    """A real sharded export with asymmetric, exactly representable weights and distinct experts."""
    pattern = "ME*"
    cfg = dict(
        config(pattern=pattern),
        hidden_size=32,
        vocab_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=96,
    )
    metadata, formats = export_metadata(cfg, False, pattern)
    tensors = {}
    for n, (shape, dtype) in metadata.items():
        base = torch.arange(math.prod(shape), dtype=torch.int32).view(shape)
        offset = int(n.split(".")[-3]) if ".experts." in n else sum(map(ord, n))
        # Keep exponents equal within each face row, with distinguishable rows and directions.
        tensors[n] = (4 + (base + base // shape[-1] + offset) % 4).to(
            torch.float32 if dtype == "F32" else torch.bfloat16
        )
        if ".experts." in n:
            tensors[n][0, :7] *= torch.tensor(
                [1 if offset & (1 << bit) else -1 for bit in range(7)]
            )
    return Export(write_export(tmp_path / "export", tensors, formats, cfg))


def test_real_shard_headers(small_export):
    assert small_export.part("backbone.layers.0.mixer.A_log").get_dtype() == "F32"
    assert small_export.part("backbone.layers.0.mixer.dt_bias").get_dtype() == "BF16"
    assert len(list(small_export.matrices())) == 264
    assert small_export.get(small_export.embed_name).shape == (64, 32)


@pytest.fixture
def tensor_ops(monkeypatch):
    """Run the small stock mixer cases with the tensor primitives evaluated by torch."""

    def binary(fn):
        def op(x, y, dtype=None):
            value = fn(x, y)
            return value.to(dtype) if dtype else value

        return op

    def reshape(x, shape, padded=None):
        if padded and shape[-2] > x.shape[-2]:
            x = torch.nn.functional.pad(x, (0, 0, 0, shape[-2] - x.shape[-2]))
        return x.reshape(shape)

    def sparse(x, matrix, *, sparsity, **kw):
        active = sparsity.flatten().bool()
        y = torch.zeros(1, len(active), x.shape[-2], matrix.shape[-1])
        lhs = x[:, active] if kw.get("is_input_a_sparse") else x
        y[:, active] = lhs @ matrix[:, active]
        return y

    tt = SimpleNamespace(
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        uint16=torch.int32,
        TILE_LAYOUT=1,
        ROW_MAJOR_LAYOUT=0,
        DRAM_MEMORY_CONFIG=None,
        reshape=reshape,
        transpose=torch.transpose,
        concat=lambda xs, dim: torch.cat(xs, dim),
        typecast=lambda x, dtype: x.to(dtype),
        silu=torch.nn.functional.silu,
        softplus=torch.nn.functional.softplus,
        exp=torch.exp,
        square=torch.square,
        rsqrt=torch.rsqrt,
        relu=torch.relu,
        sum=torch.sum,
        mean=torch.mean,
        add=binary(torch.add),
        multiply=binary(torch.mul),
        repeat_interleave=torch.repeat_interleave,
        unsqueeze_to_4D=lambda x: x.reshape((1,) * (4 - x.ndim) + x.shape),
        zeros=lambda shape, dtype, **kw: torch.zeros(shape, dtype=dtype),
        sigmoid=torch.sigmoid,
        eq=lambda a, b: torch.eq(a, b).float(),
        where=lambda mask, a, b: torch.where(mask.bool(), a, b),
        max=torch.amax,
        min=torch.amin,
        gather=lambda x, dim, i: torch.gather(x, dim, i.long()),
        div=torch.div,
        to_layout=lambda x, l: x,
        sparse_matmul=sparse,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(kernels, "enabled", lambda: False)
    monkeypatch.setattr(family, "_linear", lambda x, w, **kw: x.float() @ w.float())


def test_kernel_linear_restores_input_rank(monkeypatch):
    class Shape(tuple):
        def __getitem__(self, index):
            if isinstance(index, slice):
                raise TypeError("shape index must be an integer")
            return super().__getitem__(index)

    x = SimpleNamespace(shape=Shape((1, 3, 32)))
    matrix = SimpleNamespace(shape=Shape((32, 64)))
    projected = torch.arange(3 * 64).reshape(1, 1, 3, 64)
    tt = SimpleNamespace(reshape=torch.reshape, unsqueeze_to_4D=lambda t: t)
    reader = SimpleNamespace(linear=SimpleNamespace(matmul=lambda *args, **kw: projected))
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setitem(sys.modules, "dense_reader", reader)
    monkeypatch.setattr(kernels, "enabled", lambda: True)

    assert torch.equal(family._linear(x, matrix), projected[0])


@pytest.mark.parametrize("grid", [(11, 10), (8, 8), (1, 1)])
@pytest.mark.parametrize("width", [1856, 2688])
def test_sparse_multicast_grid(width, grid):
    """Both real expert projections give every multicast receiver an output block."""
    tiles = width // 32
    (x, y), per_core = family._sparse_grid(tiles, grid)
    assert 1 <= x <= grid[0] and 1 <= y <= grid[1]
    assert (x * y - 1) * per_core < tiles <= x * y * per_core


def test_recurrence_against_float64(tensor_ops):
    c = SimpleNamespace(
        taps=4,
        groups=2,
        ssm_heads=4,
        channels=2,
        state=3,
        inner=8,
        group_state=6,
        conv=20,
        eps=1e-5,
        dim=32,
    )
    m = object.__new__(family.Mamba)
    m.cfg, m.device = c, None
    rng = torch.Generator().manual_seed(90)

    def values(*shape):
        return torch.randn(shape, generator=rng).bfloat16()

    m.taps = [values(1, 1, c.conv) for _ in range(4)]
    m.bias, m.norm = values(1, 1, c.conv), values(1, 1, c.inner)
    m.a = -torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape(1, 1, -1)
    m.dt_bias = torch.tensor([-10.0, 0.0, 1.0, -2.0]).reshape(1, 1, -1)
    m.d = torch.tensor([2.0, -1.0, 0.5, 3.0]).reshape(1, 4, 1, 1)
    m.z, m.xd, m.out = (values(*s).float() / 8 for s in [(32, 8), (32, 24), (8, 32)])
    inputs = values(1, 34, 32)
    raw = (inputs.float() @ m.xd).double()[0]
    z = (inputs.float() @ m.z).double()[0]
    state = torch.zeros(4, 2, 3, dtype=torch.float64)  # reference axes [head, channel, state]
    outputs, states = [], []
    history = torch.zeros(3, c.conv, dtype=torch.float64)
    for t, row in enumerate(raw):
        window = torch.cat((history, row[: c.conv][None]))
        filtered = sum(window[j] * tap.double().flatten() for j, tap in enumerate(m.taps))
        conv = torch.nn.functional.silu(filtered + m.bias.double().flatten())
        history = window[1:]
        x, b, read = conv.split([8, 6, 6])
        result = []
        for h in range(4):
            group = h // 2
            dt = torch.nn.functional.softplus(row[20 + h] + m.dt_bias.flatten()[h])
            if h == 0:
                assert dt < 0.001
            value = x[2 * h : 2 * h + 2]
            state[h] = (dt * m.a.flatten()[h]).exp() * state[h] + dt * torch.outer(
                value, b.reshape(2, 3)[group]
            )
            result.append(state[h] @ read.reshape(2, 3)[group] + m.d.flatten()[h] * value)
        gated = (torch.cat(result) * torch.nn.functional.silu(z[t])).view(2, 4)
        normed = gated / (gated.square().mean(-1, keepdim=True) + c.eps).sqrt()
        outputs.append((normed.flatten() * m.norm.double().flatten()) @ m.out.double())
        states.append(state.clone())

    def relative(got, want):
        return float((got.double() - want).norm() / want.norm())

    m.reset()
    got = []
    for start, end in [(0, 32), (32, 33), (33, 34)]:
        got.append(m(inputs[:, start:end]).reshape(-1, 32))
        assert relative(m.state[0].transpose(-2, -1), states[end - 1]) <= 0.01
    assert relative(torch.cat(got), torch.stack(outputs)) <= 0.015
    projected = raw[:32].bfloat16().unsqueeze(0)
    m.reset()
    assert torch.count_nonzero(m.state) == torch.count_nonzero(m.history) == 0
    m._conv(projected[:, :29])
    m._conv(projected[:, 29:])
    chunk_history = m.history.clone()
    m.reset()
    for t in range(32):
        m._conv(projected[:, t : t + 1])
    torch.testing.assert_close(m.history, chunk_history, rtol=0, atol=0)
    torch.testing.assert_close(m.history, projected[:, -3:, : c.conv], rtol=0, atol=0)


def test_corrected_choices_and_shared_relu_squared(tensor_ops):
    m = object.__new__(family.MoE)
    m.cfg = SimpleNamespace(experts=8, picks=6, scale=2.5, routed=4, dim=4)
    m.compute = m.up_plan = m.down_plan = None
    m.numbers = torch.arange(8).float().view(1, 1, 1, -1)
    m.gate = torch.zeros(4, 8)
    m.gate[0, 7] = -1
    m.bias = torch.zeros(1, 1, 1, 8)
    m.bias[..., 7] = 1
    h = torch.tensor([[[[1.0, -2.0, 3.0, -4.0], [2.0, 1.0, -1.0, -3.0]]]])
    coefficients, mask = m._route(h)
    scores = (h @ m.gate).sigmoid()
    ids = [0, 1, 2, 3, 4, 7]
    want = torch.zeros_like(scores)
    want[..., ids] = 2.5 * scores[..., ids] / scores[..., ids].sum(-1, keepdim=True)
    torch.testing.assert_close(coefficients, want)
    assert mask.flatten().tolist() == [1, 1, 1, 1, 1, 0, 0, 1]
    m.up = torch.eye(4).repeat(1, 8, 1, 1)
    m.down = torch.zeros_like(m.up)
    m.shared_up = m.shared_down = torch.eye(4)
    torch.testing.assert_close(m._chunk(h).float(), h.relu().square())
    for e in range(8):
        m.down[0, e] = torch.eye(4) * (e + 1)
    expected = h.relu().square() * (1 + (want * (m.numbers + 1)).sum(-1, keepdim=True))
    torch.testing.assert_close(m._chunk(h).float(), expected.bfloat16().float())


def test_prompt_starts_over_after_interruption(tensor_ops):
    model = object.__new__(family.NemotronH)
    model.cfg = SimpleNamespace(chunk=32)
    model.max_seq = 96
    events = []

    def block(x, start):
        events.append((start, x.shape[-2]))
        if start and fail[0]:
            raise RuntimeError("interrupted")
        return x

    model.layers = {
        0: SimpleNamespace(
            kind="mamba", mixer=SimpleNamespace(reset=lambda: events.append("reset")), prefill=block
        )
    }
    model.ids = lambda tokens: torch.tensor(tokens)
    model.embed = lambda ids, rows: ids.view(1, 1, rows, 1)
    model.greedy = lambda x, n: [int(x.flatten()[0])]
    fail = [True]
    with pytest.raises(RuntimeError, match="interrupted"):
        model.prefill(list(range(35)))
    assert model.length == 0
    fail[0] = False
    assert model.prefill(list(range(33))) == 32
    assert model.length == 33
    assert model.prefill([7]) == 7 and model.length == 1
    assert events == ["reset", (0, 32), (32, 3), "reset", (0, 32), (32, 1), "reset", (0, 1)]
    for call in (
        lambda: model.verify([], 0),
        lambda: model.commit(1),
    ):
        with pytest.raises(NotImplementedError):
            call()


def test_reference_loads_numeric_experts_and_score_buffer(small_export):
    pytest.importorskip("transformers")
    from tensix_runner.pcc import _nemotron_reference

    model = _nemotron_reference(small_export, 1).model
    assert len(model.layers) == 2
    mixer = model.layers[1].mixer
    prefix = "backbone.layers.1.mixer."
    for e in (0, 2, 12, 127):
        for direction in ("up_proj", "down_proj"):
            want = small_export.get(prefix + f"experts.{e}.{direction}.weight")
            assert torch.equal(getattr(mixer.experts, direction)[e], want.float())
    bias = prefix + "gate.e_score_correction_bias"
    assert torch.equal(mixer.gate.e_score_correction_bias, small_export.get(bias))
    del small_export.weight_map[bias]
    with pytest.raises(ExportError, match="e_score_correction_bias"):
        _nemotron_reference(small_export, 1)


@pytest.fixture(params=[False, True], ids=["stock", "kernels"])
def device_backend(request, monkeypatch):
    """Use TENSIX_KERNELS for the optional public kernel-package device tests."""
    monkeypatch.setattr(kernels, "_STATE", {"dr": None, "path": None})
    if request.param and not kernels.enable():
        pytest.skip("set TENSIX_KERNELS to the public tensix-kernels checkout")
    return request.param


@pytest.mark.device
@pytest.mark.parametrize("layers", [(0, 2), (1,)])
def test_packed_layouts(device, small_export, device_backend, layers):
    import ttnn

    model = family.NemotronH(small_export, device, max_seq=32, layers=layers, head=0 in layers)

    def unpack(t):
        if isinstance(t, kernels.Weight):
            t = t.t
        return ttnn.to_torch(ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)).float()

    def matrix(t):
        if isinstance(t, kernels.Weight) and getattr(t, "_fast", None) is not None:
            k = t._fast["k"]
            eye = ttnn.from_torch(
                torch.eye(k, dtype=torch.bfloat16).view(1, 1, k, k),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
            )
            out = t(eye, "hifi4", ttnn.DRAM_MEMORY_CONFIG)
            got = ttnn.to_torch(out).float().reshape(k, -1)[:, : t.n].T
            ttnn.deallocate(out)
            ttnn.deallocate(eye)
            return got
        if isinstance(t, kernels.Weight):
            return unpack(t.t).reshape(t.t.shape[-2], t.t.shape[-1])[:, : t.n].T
        return unpack(t).reshape(t.shape[-2], t.shape[-1]).T

    def stored(i, suffix):
        return small_export.get(f"backbone.layers.{i}.mixer.{suffix}.weight").float()

    if 0 in layers:
        ssm, attention = (model.layers[i].mixer for i in layers)
        assert torch.equal(torch.cat([matrix(ssm.z), matrix(ssm.xd)]), stored(0, "in_proj"))
        assert torch.equal(matrix(ssm.out), stored(0, "out_proj"))
        qkv = torch.cat([stored(2, p + "_proj") for p in "qkv"])
        assert torch.equal(matrix(attention.qkv), qkv)
        want = small_export.get(small_export.head_name).float()
        if device_backend:
            head = model.khead.head
            if hasattr(head, "blocks"):
                got = torch.cat([matrix(block) for block, _ in head.blocks])
                assert torch.equal(unpack(head.rows_t)[: len(want)], want)
            else:
                got = unpack(head.rows_t).reshape(-1, want.shape[1])[: len(want)]
                assert head.packed["vocab"] == len(want) and head.packed["dim"] == want.shape[1]
        else:
            got = matrix(model.head)
        assert torch.equal(got[: len(want)], want)
    else:
        moe = model.layers[1].mixer
        for d in ("up", "down"):
            if getattr(moe, "pack", None) is not None:
                from moe import moe_relu2

                for e in range(moe.cfg.experts):
                    mat = moe_relu2.unpack_relu2_expert(moe.pack, e, d)
                    assert torch.equal(mat.T, stored(1, f"experts.{e}.{d}_proj"))
            else:
                stack = unpack(getattr(moe, d))[0]
                for e, mat in enumerate(stack):
                    assert torch.equal(mat.T, stored(1, f"experts.{e}.{d}_proj"))
            assert torch.equal(
                matrix(getattr(moe, "shared_" + d)), stored(1, f"shared_experts.{d}_proj")
            )


def mixer_weights(c):
    """Sparse, exactly representable projection values and unequal taps, groups and head scalars."""

    def projection(out, inp):
        w = torch.zeros(out, inp, dtype=torch.bfloat16)
        rows = torch.arange(out)
        w[rows, (rows * 37 + rows // inp) % inp] = (1 - 2 * (rows % 2)).bfloat16() / 2
        return w

    rng = torch.Generator().manual_seed(61)
    return {
        "config": {"n_groups": c.groups, "eps": c.eps, "time_step_min": 0.001},
        "mixer.in_proj.weight": projection(c.inner + c.conv + c.ssm_heads, c.dim),
        "mixer.out_proj.weight": projection(c.dim, c.inner),
        "mixer.norm.weight": (torch.rand(c.inner, generator=rng) + 0.5).bfloat16(),
        "mixer.conv1d.weight": (torch.randn(c.conv, 1, 4, generator=rng) / 3).bfloat16(),
        "mixer.conv1d.bias": (torch.randn(c.conv, generator=rng) / 4).bfloat16(),
        "mixer.dt_bias": torch.linspace(-9, 1, c.ssm_heads).bfloat16(),
        "mixer.D": torch.linspace(-1, 1, c.ssm_heads),
        "mixer.A_log": torch.linspace(-1, 1, c.ssm_heads),
    }


def double_mixer(c, weights, hidden):
    """Evaluate unrounded activations in float64 with [head, channel, state] history."""
    import torch.nn.functional as f

    def w(key):
        return weights["mixer." + key].double()

    z, xbc, raw_dt = f.linear(hidden.double(), w("in_proj.weight")).split(
        [c.inner, c.conv, c.ssm_heads], dim=-1
    )
    conv = f.conv1d(
        f.pad(xbc.T.unsqueeze(0), (3, 0)), w("conv1d.weight"), w("conv1d.bias"), groups=c.conv
    )
    x, b, read = f.silu(conv[0].T).split([c.inner, c.group_state, c.group_state], dim=-1)
    group = torch.arange(c.ssm_heads) // (c.ssm_heads // c.groups)
    dt = f.softplus(raw_dt + w("dt_bias"))
    state = torch.zeros(c.ssm_heads, c.channels, c.state, dtype=torch.float64)
    y, snapshots = [], []
    for i in range(len(hidden)):
        value = x[i].view(c.ssm_heads, c.channels)
        update = torch.einsum("hp,hn,h->hpn", value, b[i].view(c.groups, c.state)[group], dt[i])
        decay = torch.exp(-w("A_log").exp() * dt[i])
        state = state * decay[:, None, None] + update
        readout = torch.einsum("hpn,hn->hp", state, read[i].view(c.groups, c.state)[group])
        y.append((readout + value * w("D")[:, None]).flatten())
        if i >= len(hidden) - 3:
            snapshots.append(state)
    gated = (torch.stack(y) * f.silu(z)).reshape(len(y), c.groups, -1)
    normed = gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + c.eps)
    return f.linear(normed.flatten(1) * w("norm.weight"), w("out_proj.weight")), snapshots


@pytest.mark.device
def test_mixer_state_output_and_projected_history(device, device_backend):
    import ttnn
    from transformers import DynamicCache, NemotronHConfig
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMamba2Mixer

    from tensix_runner.weights import dtype

    c = Config(config(pattern="M"))
    w = mixer_weights(c)
    infmt, outfmt = "bfp4", "bfp8"
    ex = SimpleNamespace(
        prefix="backbone.",
        formats={(0, "mixer.in_proj"): infmt, (0, "mixer.out_proj"): outfmt},
        get=lambda name: w[name.removeprefix("backbone.layers.0.")],
    )
    model = SimpleNamespace(cfg=c, device=device, export=ex)
    mixer = family.Mamba(model, family.LayerWeights(model, 0))
    hidden = torch.randn(34, c.dim, generator=torch.Generator().manual_seed(73)).bfloat16()
    want, states = double_mixer(c, w, hidden)
    cfg = NemotronHConfig.from_dict(config(pattern="M"))
    native = NemotronHMamba2Mixer(cfg, layer_idx=0).float().eval()
    native.load_state_dict({k.removeprefix("mixer."): v for k, v in w.items() if k != "config"})
    native_cache = DynamicCache(config=cfg)

    def tile(x):
        return family._tile(device, x.reshape(1, -1, x.shape[-1]), ttnn.bfloat16)

    def close(t, expected, limit):
        actual = ttnn.to_torch(t).double().reshape(expected.shape)
        error = (actual - expected).norm() / expected.norm()
        assert error <= limit, float(error)

    for j, (start, end) in enumerate(((0, 32), (32, 33), (33, 34))):
        y = mixer(tile(hidden[start:end]))
        close(y, want[start:end], 0.015)
        close(mixer.state, states[j].transpose(-1, -2), 0.01)
        with torch.no_grad():
            native(hidden[None, start:end].float(), cache=native_cache)
        close(mixer.state, native_cache.get_recurrent_state(0).transpose(-1, -2), 0.01)

    xd = (hidden.float() @ w["mixer.in_proj.weight"][c.inner :].float().T).bfloat16()

    def projected(chunks):
        mixer.reset()
        start = 0
        for n in chunks:
            rows = tile(xd[start : start + n])
            if device_backend:
                from gdn_conv import gated_conv_step

                gated_conv_step(rows, mixer.history, mixer.taps, mixer.bias, channels=c.conv)
            else:
                mixer._conv(rows)
            start += n
        return ttnn.to_torch(mixer.history)

    assert torch.equal(projected([29, 3]), projected([1] * 32))
    assert torch.equal(projected([29, 3])[0], xd[29:32, : c.conv])

    if device_backend:
        from mamba2 import Mamba2Mixer

        public = Mamba2Mixer(
            device,
            w,
            in_proj_dtype=dtype(infmt),
            out_proj_dtype=dtype(outfmt),
            state_dtype=ttnn.float32,
            floor=0.0,
        )
        cache = public.new_cache()
        for start, end in ((0, 29), (29, 32), (32, 33), (33, 34)):
            close(public(tile(hidden[start:end]), cache), want[start:end], 0.015)
            if end >= 32:
                close(cache[1], states[end - 32].transpose(-1, -2), 0.01)


@pytest.mark.device
def test_routed_rows_on_device(device, small_export, device_backend, monkeypatch):
    """Repeated picks in two rows share one sparse matmul and keep their own post-down weights."""
    import ttnn

    cfg = small_export.layout.cfg
    read = small_export.get
    prefix = "backbone.layers.1.mixer."
    gate = torch.zeros(cfg.experts, cfg.dim, dtype=torch.bfloat16)
    gate[7, 0], gate[12, 0] = -1, 1
    bias = torch.zeros(cfg.experts)
    bias[7] = 1

    def get(name):
        if name == prefix + "gate.weight":
            return gate
        if name == prefix + "gate.e_score_correction_bias":
            return bias
        if name.startswith((prefix + "experts.", prefix + "shared_experts.")):
            shape = small_export.part(name).get_shape()
            value = torch.eye(*shape, dtype=torch.bfloat16)
            if ".experts." in name and name.endswith("down_proj.weight"):
                value *= 1 + int(name.split(".")[-3]) % 4
            return value
        return read(name)

    monkeypatch.setattr(small_export, "get", get)
    model = family.NemotronH(small_export, device, max_seq=32, layers=[1], head=False)
    moe = model.layers[1].mixer
    h = torch.arange(64).reshape(2, 32).bfloat16() % 5 - 2
    h[:, 0] = torch.tensor([1.0, -1.0]).bfloat16()
    rows = family._tile(device, h.view(1, 1, 2, -1), ttnn.bfloat16)
    coefficients, mask = moe._route(rows)
    scores = (h.float() @ gate.float().T).sigmoid()
    picks = torch.argsort(scores + bias, descending=True, stable=True)[:, :6]
    selected = scores.gather(-1, picks)
    want = torch.zeros_like(scores).scatter(
        -1, picks, 2.5 * selected / selected.sum(-1, keepdim=True)
    )
    got = ttnn.to_torch(coefficients).view_as(want)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
    assert torch.equal(ttnn.to_torch(mask).flatten().bool(), want.any(0))
    factors = 1 + torch.arange(cfg.experts) % 4
    expected = h.float().relu().square() * (1 + want @ factors.float()).view(-1, 1)
    y = ttnn.to_torch(moe(rows)).reshape_as(h).float()
    torch.testing.assert_close(y, expected, rtol=0.01, atol=0.01)


def test_dense_schedule_and_geometry():
    """The 4B's '-' blocks parse as dense MLPs; 96 x 80 Mamba heads keep whole-tile columns."""
    c = Config(dense_config())
    assert c.types == tuple(KINDS[k] for k in DENSE_PATTERN)
    assert [c.types.count(k) for k in ("mamba", "mlp", "attention", "moe")] == [21, 17, 4, 0]
    assert [i for i, k in enumerate(c.types) if k == "attention"] == [12, 17, 24, 32]
    assert (c.inner, c.conv, c.group_state, c.chunk, c.mlp) == (7680, 9728, 1024, 256, 12544)
    assert list(c.matrices(0)) == [
        ("mixer.in_proj", (7680 + 9728 + 96, 3136), 1),
        ("mixer.out_proj", (3136, 7680), 1),
    ]
    assert list(c.matrices(1)) == [
        ("mixer.up_proj", (12544, 3136), 1),
        ("mixer.down_proj", (3136, 12544), 1),
    ]
    assert [name for name, _, _ in c.auxiliary(1)] == ["norm.weight"]
    # The kernel package's scan takes tile-wide heads only; 80 channels use the stock scan.
    assert not c.kernel_scan(True) and not c.kernel_scan(False)
    assert Config(config()).kernel_scan(True)
    native = dense_config()
    native.pop("hybrid_override_pattern")
    native["layers_block_type"] = [
        {"M": "linear_attention", "-": "mlp", "*": "full_attention"}[k] for k in DENSE_PATTERN
    ]
    assert Config(native).types == c.types
    with pytest.raises(NotImplementedError, match="intermediate_size"):
        Config(dense_config(intermediate_size=[12544, 6272]))
    assert Config(dense_config(intermediate_size=[12544])).mlp == 12544


@pytest.mark.parametrize(
    ("variant", "mlp", "in_proj"), [("bfp8", "bfp8", "bfp8"), ("bfp4", "bfp4", "bfp4")]
)
def test_dense_layout_and_32gb_admission(tmp_path, monkeypatch, variant, mlp, in_proj):
    """Index the full 4B export from headers and admit it, with caches, on a 32 GB card."""
    cfg = dense_config()
    tensors, formats = dense_metadata(cfg, DENSE_PATTERN, mlp, in_proj)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "quant4.json").write_text(json.dumps({"layers": formats, "lm_head": "bf16"}))
    mapping = dict.fromkeys(tensors, "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    monkeypatch.setattr(
        Export,
        "part",
        lambda ex, name: SimpleNamespace(
            get_shape=lambda: tensors[name][0], get_dtype=lambda: tensors[name][1]
        ),
    )
    ex = Export(tmp_path)
    assert len(ex.weight_map) == 263
    assert ex.formats[1, "mixer.up_proj"] == mlp and ex.formats[12, "mixer.q_proj"] == "bfp8"
    assert len(list(ex.matrices())) == 21 * 2 + 17 * 2 + 4 * 4
    tile = {"bfp4": 576, "bfp8": 1088}
    want = 3136 * 2 + 2 * 131072 * 3136 * 2  # norm_f and the two bf16 vocabulary tables
    for i, kind in enumerate(DENSE_PATTERN):
        want += 3136 * 2
        if kind == "M":
            want += 17504 * 3136 // 1024 * tile[in_proj] + 3136 * 7680 // 1024 * tile["bfp8"]
            want += (3 * 96 + 7680 + 9728 * 5) * 2
        elif kind == "-":
            want += 2 * 12544 * 3136 // 1024 * tile[mlp]
        else:
            want += 2 * (5120 + 1024) * 3136 // 1024 * tile["bfp8"]
    assert ex.layout.weight_bytes(range(42), True) == want

    def memory(n):
        return SimpleNamespace(
            total_bytes_free_per_bank=n, largest_contiguous_bytes_free_per_bank=n
        )

    card = 32 * 2**30
    for banks in (8, 12):
        plan = ex.layout.plan(range(42), True, 4096, banks, False)
        plan.admit(memory(card // banks))
        assert plan.required_per_bank * banks < card
    with pytest.raises(MemoryError, match="required"):
        ex.layout.plan(range(42), True, 4096, 8, False).admit(memory(2**28))
    # Kernel mode keeps the stock scan tensors for the 80-channel heads.
    assert (
        ex.layout.plan([0], False, 1024, 8, True).required_per_bank
        == ex.layout.plan([0], False, 1024, 8, False).required_per_bank
    )


def test_dense_mlp_rejects_expert_formats(tmp_path, monkeypatch):
    cfg = dense_config(pattern="M-*")
    tensors, formats = dense_metadata(cfg, "M-*")
    formats["2"]["mixer.o_proj"]["format"] = "bfp4"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "quant4.json").write_text(json.dumps({"layers": formats, "lm_head": "bf16"}))
    mapping = dict.fromkeys(tensors, "s")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    monkeypatch.setattr(
        Export,
        "part",
        lambda ex, name: SimpleNamespace(
            get_shape=lambda: tensors[name][0], get_dtype=lambda: tensors[name][1]
        ),
    )
    with pytest.raises(ExportError, match="o_proj"):
        Export(tmp_path)
    formats["2"]["mixer.o_proj"]["format"] = "bfp8"
    formats["1"]["mixer.gate_proj"] = {"format": "bfp8"}
    (tmp_path / "quant4.json").write_text(json.dumps({"layers": formats, "lm_head": "bf16"}))
    with pytest.raises(NotImplementedError, match="gate_proj"):
        Export(tmp_path)


@pytest.fixture
def dense_export(tmp_path):
    """A tiny real 4B-shaped export: Mamba with non-tile head channels, a dense MLP, attention."""
    pattern = "M-*"
    cfg = dense_config(
        pattern=pattern,
        hidden_size=64,
        intermediate_size=96,
        vocab_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        mamba_num_heads=32,
        mamba_head_dim=16,
        n_groups=8,
        ssm_state_size=128,
        chunk_size=64,
    )
    metadata, formats = dense_metadata(cfg, pattern)
    rng = torch.Generator().manual_seed(4)
    tensors = {}
    for n, (shape, _) in metadata.items():
        value = torch.randn(shape, generator=rng) / math.sqrt(shape[-1])
        if n.endswith(("A_log", "dt_bias")):
            value = torch.linspace(-1, 1, shape[0])
        elif n.endswith(("norm.weight", "norm_f.weight")):
            value = 1 + value / 4
        tensors[n] = value.bfloat16()
    from tensix_runner.bfp import bfp

    for layer, projs in formats.items():
        for proj, info in projs.items():
            name = f"backbone.layers.{layer}.{proj}.weight"
            bits = {"bfp4": 3, "bfp8": 7}[info["format"]]
            w = tensors[name].float()
            tensors[name] = bfp(w.T.contiguous(), bits).T.contiguous().bfloat16()
    return Export(write_export(tmp_path / "dense", tensors, formats, cfg))


def test_dense_real_headers(dense_export):
    cfg = dense_export.layout.cfg
    assert cfg.types == ("mamba", "mlp", "attention")
    assert dense_export.part("backbone.layers.0.mixer.A_log").get_dtype() == "BF16"
    assert [p for _, p, _, _ in dense_export.matrices({1})] == ["mixer.down_proj", "mixer.up_proj"]


def test_dense_relu_squared_mlp(tensor_ops):
    assert family.MIXERS["mlp"] is family.DenseMLP
    assert family.MIXERS["moe"] is family.MoE
    m = object.__new__(family.DenseMLP)
    rng = torch.Generator().manual_seed(12)
    m.up, m.down = torch.randn(8, 24, generator=rng), torch.randn(24, 8, generator=rng)
    h = torch.randn(1, 3, 8, generator=rng)
    torch.testing.assert_close(m(h), (h @ m.up).relu().square() @ m.down)


def test_dense_reference_matches_float64(dense_export):
    """transformers' native 4B blocks load the export and agree with a float64 recomputation."""
    pytest.importorskip("transformers")
    import torch.nn.functional as f

    from tensix_runner.pcc import _nemotron_reference, reference

    model = _nemotron_reference(dense_export, 2).model
    assert [type(b.mixer).__name__ for b in model.layers] == [
        "NemotronHMamba2Mixer",
        "NemotronHMLP",
        "NemotronHAttention",
    ]
    mlp = model.layers[1].mixer
    for direction in ("up_proj", "down_proj"):
        want = dense_export.get(f"backbone.layers.1.mixer.{direction}.weight").float()
        assert torch.equal(getattr(mlp, direction).weight, want)
    x = torch.randn(1, 5, 64, generator=torch.Generator().manual_seed(8))
    with torch.no_grad():
        got = model.layers[1](x)
    norm = dense_export.get("backbone.layers.1.norm.weight").double()
    xd = x.double()
    h = xd * torch.rsqrt(xd.square().mean(-1, keepdim=True) + 1e-5) * norm
    up = dense_export.get("backbone.layers.1.mixer.up_proj.weight").double()
    down = dense_export.get("backbone.layers.1.mixer.down_proj.weight").double()
    want = xd + f.linear(f.relu(f.linear(h, up)).square(), down)
    torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)
    rec = reference(dense_export, list(range(7)), [0, 1, 2])
    assert sorted(rec) == [0, 1, 2]


@pytest.mark.device
def test_dense_packed_layouts(device, dense_export, device_backend):
    import ttnn

    model = family.NemotronH(dense_export, device, max_seq=64, layers=(0, 1, 2), head=True)
    for layer, proj, _, name in dense_export.matrices():
        assert model.packed_equal(layer, proj, name), (layer, proj)

    def matrix(t):
        t = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.to_torch(t).float().reshape(t.shape[-2], t.shape[-1]).T

    mlp = model.layers[1].mixer
    assert torch.equal(
        matrix(mlp.up), dense_export.get("backbone.layers.1.mixer.up_proj.weight").float()
    )
    want = dense_export.get(dense_export.head_name).float()
    if device_backend:
        got = torch.cat([matrix(block) for block, _ in model.khead.head.blocks])
    else:
        got = matrix(model.head)
    assert torch.equal(got[: len(want)], want)


def test_bfp8_experts_layout(tmp_path, monkeypatch):
    cfg = config(True)
    tensors, formats = export_metadata(cfg, True, PATTERN)
    for entries in formats.values():
        for proj in ("mixer.experts.up_proj", "mixer.experts.down_proj"):
            if proj in entries:
                entries[proj]["format"] = "bfp8"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "quant4.json").write_text(json.dumps({"layers": formats, "lm_head": "bf16"}))
    mapping = {name: "shard" for name in tensors}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))

    def part(ex, name):
        shape, dtype = tensors[name]
        return SimpleNamespace(get_shape=lambda: shape, get_dtype=lambda: dtype)

    monkeypatch.setattr(Export, "part", part)
    ex = Export(tmp_path)
    assert ex.formats[1, "mixer.experts.up_proj"] == "bfp8"
    assert ex.formats[1, "mixer.experts.down_proj"] == "bfp8"
    assert ex.layout.weight_bytes(range(52), True) > 30_000_000_000
