# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host checks for Chronos-3 exports, CSV, independent batches and forecast preprocessing."""

import io
import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from tensix_runner import cli
from tensix_runner.export import Export, ExportError
from tensix_runner.forecast import read_csv, write_csv
from tensix_runner.models import chronos3_export as layout
from tensix_runner.models.chronos3 import Chronos3, check_horizon, plan_batches
from tensix_runner.models.chronos3_inputs import BF16_MIN, encode_inputs
from tensix_runner.models.chronos3_pcc import comparison


def config(dimensions):
    return {
        **dict(zip(("num_layers", "d_model", "d_ff", "num_heads"), dimensions, strict=True)),
        "model_type": "chronos3",
        "architectures": ["Chronos3Model"],
        "chronos_pipeline_class": "Chronos3Pipeline",
        "dtype": "bfloat16",
        "d_kv": 64,
        "dropout_rate": 0.0,
        "layer_norm_epsilon": 1e-6,
        "rope_theta": 10000.0,
        "logn_ref_time": 129,
        "logn_ref_group": 16,
        "use_aggregation_head": True,
        "aggregation_head_num_layers": 2,
        "chronos_config": {
            "context_length": 32768,
            "input_patch_size": 16,
            "input_patch_stride": 16,
            "output_patch_size": 16,
            "max_output_patches": 64,
            "time_encoding_scale": 8192,
            "use_arcsinh": True,
            "use_reg_token": True,
            "quantiles": list(layout.QUANTILES),
        },
        "text_config": {
            "embed_dim": 1024,
            "embedding_model_id": "Qwen/Qwen3-Embedding-0.6B",
            "max_position_row_tokens": 7,
            "max_series_tokens": 41,
            "num_row_tags": 11,
            "scale_hint_distance": 10.0,
            "text_version": 1,
        },
    }


@pytest.mark.parametrize("dimensions,size", layout.SIZES.items())
def test_public_config(dimensions, size):
    source = config(dimensions)
    c = layout.Config.read(source)
    assert (c.layers, c.dim, c.ff, c.heads) == dimensions and c.size == size
    shapes = layout._shapes(c)
    assert shapes[f"encoder.block.{c.layers - 1}.layer.1.self_attention.v.weight"] == (
        c.inner,
        c.dim,
    )
    assert shapes["output_patch_embedding.output_layer.weight"] == (1648, c.ff)
    assert shapes["aggregation_head.token_block.residual_layer.weight"] == (c.dim, c.dim + 17)
    source["chronos_config"]["use_reg_token"] = False
    with pytest.raises(NotImplementedError, match="use_reg_token"):
        layout.Config.read(source)


@pytest.fixture
def export_path(tmp_path, monkeypatch):
    dimensions = (1, 32, 64, 1)
    monkeypatch.setitem(layout.SIZES, dimensions, "tiny")
    cfg = config(dimensions)
    shards = {}
    for name, shape in layout._shapes(layout.Config.read(cfg)).items():
        shards.setdefault(layout._shard(name), {})[name] = torch.ones(shape, dtype=torch.bfloat16)
    weights = {}
    for shard, tensors in shards.items():
        save_file(tensors, tmp_path / shard)
        weights.update(dict.fromkeys(tensors, shard))
    manifest = {
        "family": "chronos3",
        "model": "chronos-3-tiny",
        "source_model": "amazon/chronos-3-tiny",
        "source_revision": "1" * 40,
        "variant": "bfp4",
        "rounding": {
            "method": "exp",
            "formats": ["bfp4"],
            "exponent_offsets": [-1, 0],
            "damp": 0.1,
        },
        "calibration": {**layout.CALIBRATION, "applied": True},
        "quantile_increment_scale": layout._scales(),
        "layers": {
            "0": {
                name: {"format": "bfp8" if name in layout.ATTENTION else "bfp4", "online": False}
                for name in layout.ATTENTION + layout.MLP
            }
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "quant4.json").write_text(json.dumps(manifest))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"quant4": "bfp4"},
                "weight_map": weights,
            }
        )
    )
    return tmp_path, shards, manifest


def test_export_dispatch_and_grid(export_path, capsys):
    path, _, _ = export_path
    ex = Export(path)
    assert ex.model_type == "chronos3"
    assert len(list(ex.matrices())) == 10
    assert (
        ex.name(0, "layer.0.self_attention.q") == "encoder.block.0.layer.0.self_attention.q.weight"
    )
    with pytest.raises(NotImplementedError, match="forecast head"):
        _ = ex.head_name
    assert cli.main(["check", str(path), "--host"]) == 0
    assert "44 of 44 matrices exact" in capsys.readouterr().out


def test_manifest_and_index_refusals(export_path):
    path, _, manifest = export_path
    first = manifest["layers"]["0"][layout.ATTENTION[0]]
    first["online"] = True
    (path / "quant4.json").write_text(json.dumps(manifest))
    with pytest.raises(NotImplementedError, match="online rotation"):
        Export(path)
    first["online"] = False
    manifest["quantile_increment_scale"][0] = 0
    (path / "quant4.json").write_text(json.dumps(manifest))
    with pytest.raises(ExportError, match="quantile increment scales"):
        Export(path)
    manifest["quantile_increment_scale"] = layout._scales()
    (path / "quant4.json").write_text(json.dumps(manifest))
    index = path / "model.safetensors.index.json"
    data = json.loads(index.read_text())
    data["weight_map"]["text.tags.weight"] = "head.safetensors"  # not where the tensor is
    index.write_text(json.dumps(data))
    with pytest.raises(ExportError, match="physical keys differ|no tensor"):
        Export(path)
    del data["weight_map"]["text.tags.weight"]
    index.write_text(json.dumps(data))
    with pytest.raises(ExportError, match="invalid weight map"):
        Export(path)


def test_any_shard_layout_the_index_describes(export_path):
    """A repacked release keeps its tensors but not the shard names: the index decides where each
    tensor is, and a shard that does not hold what the index says is refused."""
    path, shards, _ = export_path
    names = sorted(n for tensors in shards.values() for n in tensors)
    tensors = {n: t for part in shards.values() for n, t in part.items()}
    for shard in shards:
        (path / shard).unlink()
    split = {
        "model-00001-of-00002.safetensors": names[::2],
        "model-00002-of-00002.safetensors": names[1::2],
    }
    for shard, part in split.items():
        save_file({n: tensors[n] for n in part}, path / shard)
    index = path / "model.safetensors.index.json"
    data = json.loads(index.read_text())
    data["weight_map"] = {n: shard for shard, part in split.items() for n in part}
    index.write_text(json.dumps(data))
    Export(path).close()
    data["weight_map"][names[0]] = "model-00002-of-00002.safetensors"
    index.write_text(json.dumps(data))
    with pytest.raises(ExportError, match="physical keys differ|no tensor"):
        Export(path)


def test_small_mixed_formats(export_path, monkeypatch):
    path, shards, manifest = export_path
    monkeypatch.setitem(layout.SIZES, (1, 32, 64, 1), "small")
    manifest.update(
        model="chronos-3-small",
        source_model="amazon/chronos-3-small",
        recipe=layout.SMALL_BFP4_RECIPE,
        global_linears={p: {"format": "bfp8", "online": False} for p in layout.QUANTILE_HEAD},
    )
    for record in manifest["layers"]["0"].values():
        record["format"] = "bfp8"
    (path / "quant4.json").write_text(json.dumps(manifest))
    last_mlp = "encoder.block.0.layer.2.mlp.wi.weight"
    head = "output_patch_embedding.output_layer.weight"
    for shard, name in (("layers-00.safetensors", last_mlp), ("head.safetensors", head)):
        shards[shard][name][0, 0] = 1.015625
        save_file(shards[shard], path / shard)

    ex = Export(path)
    ex.chronos3.validate_grid()
    assert ex.chronos3.tensor_formats[last_mlp] == ex.chronos3.tensor_formats[head] == "bfp8"
    ex.close()
    del manifest["global_linears"]["output_patch_embedding.residual_layer"]
    (path / "quant4.json").write_text(json.dumps(manifest))
    with pytest.raises(ExportError, match="invalid mixed quantile head formats"):
        Export(path)


def test_bad_bfp_and_unused_dtype(export_path):
    path, shards, _ = export_path
    layer = shards["layers-00.safetensors"]
    layer["encoder.block.0.layer.2.mlp.wi.weight"][0, 0] = 1.125
    save_file(layer, path / "layers-00.safetensors")
    with pytest.raises(ExportError, match="finite bfp4 grid"):
        cli.main(["check", str(path), "--host"])
    rest = shards["rest.safetensors"]
    rest["text.tags.weight"] = rest["text.tags.weight"].float()
    save_file(rest, path / "rest.safetensors")
    with pytest.raises(ExportError, match="text.tags.weight: expected BF16"):
        Export(path)


def test_csv(tmp_path):
    csv = tmp_path / "input.csv"
    csv.write_text('series_id,value\n"d,2",-3.25e1\na,4\n"d,2",NaN\n')
    rows = read_csv(csv)
    assert list(rows) == ["d,2", "a"] and rows["a"] == [4]
    assert rows["d,2"][0] == -32.5 and math.isnan(rows["d,2"][1])
    csv.write_text("value\n1\n2\n")
    assert read_csv(csv) == {"0": [1, 2]}
    result = io.StringIO()
    qs = torch.ones((103, 2))
    write_csv(result, ["0"], [(qs, torch.ones(2))])
    header, first, second = result.getvalue().splitlines()
    assert header.split(",") == [
        "series_id",
        "step",
        *(f"q{q:g}" for q in layout.QUANTILES),
        "mean",
    ]
    assert first.startswith("0,1,") and second.startswith("0,2,")
    for malformed in (
        "value\n",
        "value\ninf\n",
        "value\n1_000\n",
        "series_id,value\n,4\n",
        "value\n3,4\n",
    ):
        csv.write_text(malformed)
        with pytest.raises(ValueError):
            read_csv(csv)


def test_modes(export_path):
    path, _, _ = export_path
    for args in (
        ("run", str(path), "prompt"),
        ("chat", str(path)),
        ("bench", str(path)),
        ("pcc", str(path), "--greedy", "8"),
        ("check", str(path), "--kernels", "missing"),
    ):
        with pytest.raises(NotImplementedError):
            cli.main(args)
    for flag in ("--grouped", "--covariates", "--text", "--aggregation", "--trace"):
        with pytest.raises(NotImplementedError):
            cli.main(["forecast", str(path), "--input", "missing", "--horizon", "33", flag])
    with pytest.raises(NotImplementedError):
        check_horizon(1025)
    with pytest.raises(ValueError):
        check_horizon(0)


def test_independent_batch_plan():
    assert plan_batches([19, 5, 19, 19, 32768, 32769], lambda n, b: b <= (2 if n < 100 else 1)) == [
        [0, 2],
        [3],
        [1],
        [4],
        [5],
    ]
    with pytest.raises(ValueError, match="batch one"):
        plan_batches([5, 2300], lambda n, b: n < 100)


class Tensor:
    """Torch storage for checking the schedule of stock TT-NN operations on a host."""

    def __init__(self, data):
        self.data = data
        self.shape = data.shape

    def device(self):
        return "cpu"


@pytest.fixture
def torch_ttnn(monkeypatch):
    """Implement the stock ops used by preprocessing and the head on logical extents."""

    def unwrap(x):
        if isinstance(x, Tensor):
            return x.data
        if isinstance(x, (tuple, list)):
            return type(x)(unwrap(t) for t in x)
        return x

    def wrap(op):
        def run(*args, **kw):
            for name in ("layout", "compute_kernel_config", "memory_config"):
                kw.pop(name, None)
            output = op(*(unwrap(v) for v in args), **kw)
            return tuple(Tensor(t) for t in output) if isinstance(output, tuple) else Tensor(output)

        return run

    def pad(x, dims, value):
        return torch.nn.functional.pad(
            x, tuple(i for pair in reversed(dims) for i in pair), value=value
        )

    def select(x, a, b):
        return x[tuple(slice(i, j) for i, j in zip(a, b, strict=True))]

    def maximum(x, y):
        return torch.maximum(torch.as_tensor(x), torch.as_tensor(y))

    def minimum(x, y):
        return torch.minimum(torch.as_tensor(x), torch.as_tensor(y))

    ops = {}
    for key in (
        "abs",
        "add",
        "asinh",
        "cos",
        "div",
        "eq",
        "exp",
        "floor",
        "ge",
        "gt",
        "isfinite",
        "le",
        "log",
        "log1p",
        "lt",
        "multiply",
        "remainder",
        "sign",
        "sin",
        "sinh",
        "sqrt",
        "square",
        "subtract",
        "transpose",
    ):
        ops[key] = wrap(getattr(torch, key))
    ops.update(
        {
            k: wrap(v)
            for k, v in {
                "arange": torch.arange,
                "as_tensor": torch.as_tensor,
                "concat": torch.cat,
                "full": torch.full,
                "min": torch.amin,
                "max": torch.amax,
                "sum": torch.sum,
                "reshape": torch.reshape,
                "gather": torch.gather,
                "permute": torch.permute,
                "repeat": torch.Tensor.repeat,
                "minimum": minimum,
                "maximum": maximum,
                "pad": pad,
                "slice": select,
                "where": lambda c, a, b: torch.where(c.bool(), a, b).float(),
                "sort": torch.sort,
                "softplus": torch.nn.functional.softplus,
                "typecast": torch.Tensor.to,
                "to_layout": lambda x, _: x,
            }.items()
        }
    )
    fake = SimpleNamespace(
        **ops,
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        uint32=torch.int64,
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="row",
        DRAM_MEMORY_CONFIG="dram",
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    monkeypatch.setattr("tensix_runner.ops.compute_config", lambda: None)


def test_device_preprocessing_schedule(torch_ttnn):
    nan = float("nan")
    rows = [[nan] * 19 + [3.25] * 16, [nan] * 35, [float(i) for i in range(35)]]
    data = encode_inputs("cpu", rows, 33)
    assert (data.context, data.future, data.rows) == (3, 3, 10)
    assert data.patches.shape == (3, 1, 6, 48)
    assert data.loc.data.flatten().tolist() == [3.25, 0.0, 17.0]
    torch.testing.assert_close(data.scale.data.flatten(), torch.tensor([1e-5, 1.0, math.sqrt(102)]))
    assert data.patches.data[0, 0, 0, 16:].count_nonzero() == 0
    torch.testing.assert_close(
        data.patches.data[0, 0, :, :16].flatten(), torch.arange(-48, 48) / 8192
    )
    assert data.keep.data[0, 0, 0].tolist() == [1, 1, 1, 0, 0, 1, 1, 1, 1, 1]
    assert data.mask.data[0, 0, 0, 3].item() == BF16_MIN
    assert data.mask.data[0, 0, 0, 10].item() == BF16_MIN
    assert data.cos.data[1, 0, 0, 0].item() == pytest.approx(math.cos(1))
    assert data.cos.data[1, 0, 0, 1].item() == 1.0
    assert data.frame.data[0, 0, 0, 3].item() == 1.0
    assert data.frame.data[1, 0, 0, 4:].tolist() == pytest.approx([math.log(1e-3)] * 7)


def test_quantile_scan_and_crop(torch_ttnn):
    model = object.__new__(Chronos3)
    model.scales = Tensor(torch.tensor(layout._scales()).reshape(1, -1, 1, 1))
    model.horizon = 33
    raw = Tensor(torch.zeros((2, 1, 3, 1648)))
    data = SimpleNamespace(
        loc=Tensor(torch.tensor([2.0, 3.0]).reshape(2, 1, 1, 1)),
        scale=Tensor(torch.full((2, 1, 1, 1), 4.0)),
    )
    q, mean = model.quantiles(raw, data)
    assert q.shape == (2, 103, 1, 33)
    assert torch.equal(q.data[:, 51:52], mean.data)
    expected = data.loc.data + 4 * torch.special.ndtri(torch.tensor(layout.QUANTILES)).sinh().view(
        1, 103, 1, 1
    )
    torch.testing.assert_close(q.data, expected.expand_as(q.data), atol=1e-4, rtol=1e-5)
    assert comparison(mean.data[0], torch.full((1, 1, 33), 2.0), 0.99)[0]
