# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare Chronos-3 singleton forecasts and layer checkpoints with the public CPU pipeline."""

import math
from contextlib import ExitStack
from pathlib import Path

import torch

from ..device import info, open_device
from ..export import Export, ExportError
from ..forecast import read_csv
from ..models import load
from ..pcc import pcc
from .chronos3 import _tensor, check_horizon
from .chronos3_export import PATCH, QUANTILES, tile
from .chronos3_inputs import encode_inputs

REFERENCE_OPTIONS = {
    "cross_learning": False,
    "symmetric_averaging": False,
    "trend_differencing": False,
    "context_upsampling": False,
    "clip_nonnegative": False,
    "snap_integers": False,
    "nan_context_fallback": None,
    "limit_prediction_length": True,
}


def _pipeline(path):
    if (Path(path) / "tensix_pack.json").exists():
        raise ExportError(
            f"{path}: Chronos-3 PCC loads its reference with chronos-forecasting from the shards, "
            "which hold tile bytes in a packed export; unpack it (tensix_bfp.packed unpack) first"
        )
    try:
        from chronos import Chronos3Pipeline, __version__
    except ImportError as e:
        raise ImportError("Chronos-3 PCC requires chronos-forecasting==3.0.0") from e

    if __version__ != "3.0.0":
        raise ValueError(f"Chronos-3 PCC requires chronos-forecasting==3.0.0, found {__version__}")
    pipeline = Chronos3Pipeline.from_pretrained(path, dtype=torch.float32, local_files_only=True)
    pipeline.model.cpu().eval()
    return pipeline


def _forecast(pipeline, histories, horizon):
    rows = [torch.tensor(row, dtype=torch.float32).unsqueeze(0) for row in histories]
    qs, mean = pipeline.predict_quantiles(
        rows, prediction_length=horizon, quantile_levels=list(QUANTILES), **REFERENCE_OPTIONS
    )
    return torch.stack([row[0].T for row in qs]), torch.cat(mean, dim=0)


def _reference(pipeline, histories, horizon, ids):
    """Read full logical activation checkpoints, including all rows of the final block."""
    model = pipeline.model
    rows = torch.tensor(histories, dtype=torch.float32)
    m = math.ceil(horizon / PATCH)
    saved = {}
    patches = []

    def remember(name, value):
        saved[name] = value.detach().float()

    def record_input(name):
        def hook(_module, args):
            remember(name, args[0])

        return hook

    def record_output(name):
        def hook(_module, _args, output):
            remember(name, output)

        return hook

    def patch_input(_module, args):
        patches.append(args[0].detach().float())

    def encoder_input(_module, args, kwargs):
        remember("embedding", args[0])
        saved["visible"] = kwargs["attention_mask"].bool()

    with ExitStack() as stack:
        stack.callback(model.input_patch_embedding.register_forward_pre_hook(patch_input).remove)
        stack.callback(model.frame.mlp.register_forward_pre_hook(record_input("frame")).remove)
        stack.callback(
            model.encoder.register_forward_pre_hook(encoder_input, with_kwargs=True).remove
        )
        stack.callback(
            model.encoder.final_layer_norm.register_forward_pre_hook(
                record_input("norm input")
            ).remove
        )
        for i in ids:
            block = model.encoder.block[i]
            stack.callback(block.register_forward_pre_hook(record_input((i, "input"))).remove)
            stack.callback(block.register_forward_hook(record_output((i, "output"))).remove)
            for name, layer in zip(("time", "group", "mlp"), block.layer, strict=True):
                stack.callback(layer.register_forward_hook(record_output((i, name))).remove)
        encoded, _ = model.encode(rows, num_output_patches=m)
    saved["patch"] = torch.cat(patches, dim=1)
    saved["final norm"] = encoded.float()
    saved["raw head"] = model.output_patch_embedding(encoded[:, -m:]).float()
    return saved


def comparison(got, expected, bar):
    """Measure PCC or use the specified absolute tolerance for a constant CPU channel."""
    if got.shape != expected.shape or not (
        torch.isfinite(got).all() and torch.isfinite(expected).all()
    ):
        return False, "invalid shape or nonfinite values"
    delta = float((got - expected).abs().max())
    if bool((expected == expected.flatten()[0]).all()):
        tolerance = 1e-3 * max(1.0, abs(float(expected.flatten()[0])))
        return delta <= tolerance, f"max diff {delta:.6g} (constant, limit {tolerance:.6g})"
    corr = pcc(got, expected)
    return corr >= bar, f"pcc {corr:.6f}, max diff {delta:.6g}"


def _check_batch(model, same, base, histories, bar, log):
    import ttnn
    from torch.nn.functional import pad

    ref = _reference(same, histories, model.horizon, model.ids)
    expected, expected_mean = _forecast(same, histories, model.horizon)
    data = encode_inputs(model.device, histories, model.horizon)
    visible = ref["visible"]
    bad = []

    def compare(label, got, want, *, verbose=True):
        matches, metric = comparison(got, want, bar)
        if verbose or not matches:
            log(f"{label}: {metric}" + ("" if matches else " (below bar)"))
        if not matches:
            bad.append(label)

    def rows(x):
        return ttnn.to_torch(x).float()[:, 0]

    def activation(label, device_output, cpu_output):
        compare(label, rows(device_output)[:, : data.rows][visible], cpu_output[visible])

    def upload(x):
        return _tensor(
            model.device, pad(x, (0, 0, 0, tile(data.rows) - data.rows)).unsqueeze(1), ttnn.bfloat16
        )

    patch_keep = torch.cat((visible[:, 3 : 3 + data.context], visible[:, -data.future :]), dim=1)
    if not torch.equal(rows(data.keep)[:, 0].bool(), visible):
        log("encoder key visibility differs from the CPU reference (failed)")
        bad.append("key visibility")
    compare("patch inputs", rows(data.patches)[patch_keep], ref["patch"][patch_keep])
    compare("frame inputs", rows(data.frame)[:, 0], ref["frame"])
    embedded = model.embed(data)
    activation("encoder input", embedded, ref["embedding"])
    full = model.ids == tuple(range(model.cfg.layers))
    x = embedded
    for i in model.ids:
        if not full:
            x = upload(ref[i, "input"])

        def record(stage, output, layer=i):
            activation(f"layer {layer} {stage} residual", output, ref[layer, stage])

        x = model.block(x, i, data, record)
        activation(f"layer {i} output", x, ref[i, "output"])
    if model.ids[-1] != model.cfg.layers - 1:
        x = upload(ref["norm input"])
    encoded = model.norm(x, "encoder.final_layer_norm")
    activation("final norm", encoded, ref["final norm"])
    raw = model.raw_head(encoded, data)
    compare("raw head", rows(raw), ref["raw head"])
    forecast, mean = model.quantiles(raw, data)
    result = ttnn.to_torch(forecast).float()[:, :, 0]
    median = ttnn.to_torch(mean).float()[:, 0, 0]
    if (
        result.shape != expected.shape
        or not torch.isfinite(result).all()
        or (result.diff(dim=1) < 0).any()
    ):
        bad.append("forecast shape, finiteness or quantile order")
        log(bad[-1] + " (failed)")
    else:
        if not torch.equal(median, result[:, QUANTILES.index(0.5)]):
            bad.append("forecast mean differs from median")
        for row in range(len(expected)):
            previous = len(bad)
            for i, level in enumerate(QUANTILES):
                compare(
                    f"series {row} quantile {level:g}",
                    result[row, i],
                    expected[row, i],
                    verbose=False,
                )
            log(
                f"series {row}: {len(QUANTILES) - (len(bad) - previous)} of {len(QUANTILES)} quantiles passed"
            )
            compare(f"series {row} mean", median[row], expected_mean[row])
    if base is not None:
        bq, bm = _forecast(base, histories, model.horizon)
        for row in range(len(expected)):
            previous = len(bad)
            for i, level in enumerate(QUANTILES):
                compare(
                    f"series {row} CPU rounding quantile {level:g}",
                    expected[row, i],
                    bq[row, i],
                    verbose=False,
                )
            log(
                f"series {row} CPU rounding: {len(QUANTILES) - (len(bad) - previous)} of {len(QUANTILES)} quantiles passed"
            )
            compare(f"series {row} CPU rounding mean", expected_mean[row], bm[row])
    return bad


@torch.inference_mode()
def command(a):
    """Execute a complete forecast PCC or selected independent encoder block checks."""
    for flag in (
        "greedy",
        "kernels",
        "drift",
        "mtp",
        "verify",
        "spec",
        "window",
        "max_seq",
        "image",
    ):
        if getattr(a, flag, None):
            raise NotImplementedError(f"Chronos-3 PCC does not support --{flag.replace('_', '-')}")
    if getattr(a, "prefill", None) not in (None, 32) or getattr(a, "decode", 2) != 2:
        raise NotImplementedError("Chronos-3 PCC uses --input and --horizon")
    if a.input is None or a.horizon is None:
        raise ValueError("Chronos-3 PCC requires --input and --horizon")
    check_horizon(a.horizon)
    if not math.isfinite(a.bar):
        raise ValueError("Chronos-3 PCC bar must be finite")
    series = list(read_csv(a.input).values())
    ex = Export(a.export)
    try:
        ids = None if a.layers is None else sorted({int(i) for i in a.layers.split(",")})
        if ids is not None and (not ids or ids[0] < 0 or ids[-1] >= ex.chronos3.cfg.layers):
            raise ValueError("Chronos-3 layer selection is out of range")
        same = _pipeline(ex.root)
        base = _pipeline(a.base) if a.base else None
        import ttnn

        device = open_device(a.device_id)
        try:
            print(f"device: {info(device)}", flush=True)
            model = load(
                ex, device, lengths=[len(row) for row in series], horizon=a.horizon, layers=ids
            )
            bad = []
            for batch in model.batches:
                bad.extend(
                    _check_batch(model, same, base, [series[i] for i in batch], a.bar, print)
                )
        finally:
            ttnn.close_device(device)
    finally:
        ex.close()
    print(f"{len(bad)} below the bar {a.bar}" + (f": {bad}" if bad else ""), flush=True)
    return int(bool(bad))
