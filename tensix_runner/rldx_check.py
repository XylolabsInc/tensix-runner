# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare all 16 GR-1 replays, checking shapes and finiteness before computing any metrics."""

import math

import torch

CASES = tuple(f"{i:02d}-{j}.safetensors" for i in range(8) for j in (1, 2))
SHAPES = {
    "S1.block1": (4, 256, 1152),
    "S1": (4, 256, 1152),
    "S2": (4, 256, 1152),
    **{f"S3.deep{i}": (256, 4096) for i in range(3)},
    "S3": (256, 4096),
    "S4": (64, 4096),
    "S5": (40, 64),
    "S6": (40, 29),
}
VISION_RESIDUALS = {f"vision.block{i}": SHAPES["S1"] for i in range(27)}
DECODER_RESIDUALS = tuple(f"decoder.before{i}" for i in range(2, 18, 2))
FLOW_INPUTS = {"flow.step3.action": (40, 64), "flow.step3.features": (40, 1024)}
MSAT_RESIDUALS = {f"flow.step3.single{i}": (106, 1536) for i in (5, 6, 7)}
STATE_RESIDUALS = {
    "state.normalized": (1, 64),
    "state.layer1": (1, 1024),
    "state.encoded": (1, 1536),
}
STAGE_SHAPES = SHAPES | VISION_RESIDUALS | FLOW_INPUTS | MSAT_RESIDUALS | STATE_RESIDUALS


def decoder_shapes(positions, starts):
    """Token rows before each two-layer window, including the layer 4 compression boundary."""
    full = len(positions)
    compressed = full - (starts[-1] - starts[0]) + 1
    return {f"decoder.before{i}": (full if i <= 4 else compressed, 4096) for i in range(2, 18, 2)}


def metrics(reference, actual):
    """Squared error divided by reference energy, its root, cosine and centered correlation."""
    a, b = reference.double().flatten(), actual.double().flatten()
    norm = a.norm()
    if norm == 0:
        if b.norm() != 0:
            raise ValueError("a nonzero output has a zero-energy reference")
        return {"nmse": 0.0, "nrmse": 0.0, "cosine": 1.0, "pcc": 1.0}
    rmse = float((b - a).norm() / norm)
    cosine = float(a.dot(b) / (norm * b.norm())) if b.norm() else 0.0
    ac, bc = a - a.mean(), b - b.mean()
    den = ac.norm() * bc.norm()
    pcc = float(ac.dot(bc) / den) if den else float(torch.equal(a, b))
    return {"nmse": rmse**2, "nrmse": rmse, "cosine": cosine, "pcc": pcc}


def validate(trace, stages, extra_shapes=None):
    shapes = STAGE_SHAPES if extra_shapes is None else STAGE_SHAPES | extra_shapes
    for name in stages:
        if name not in trace:
            raise ValueError(f"missing {name} output")
        x = trace[name]
        shape = shapes[name]
        if tuple(x.shape) != shape or not x.is_floating_point() or not x.isfinite().all():
            raise ValueError(
                f"invalid {name} output: expected finite {shape}, got {x.dtype} {tuple(x.shape)}"
            )


def compare(reference, actual, floor, stages, extra_shapes=None):
    """A floor flag is diagnostic. Only the complete decoded chunk has numerical pass thresholds."""
    for trace in (reference, actual, floor):
        validate(trace, stages, extra_shapes)
    result = {}
    for name in stages:
        m = metrics(reference[name], actual[name])
        m["floor_nrmse"] = metrics(reference[name], floor[name])["nrmse"]
        m["flag"] = m["nrmse"] > 1.5 * m["floor_nrmse"]
        if not all(math.isfinite(v) for v in m.values()):
            raise ValueError(f"{name}: non-finite metrics")
        result[name] = m
    chunk = result.get("S6")
    passed = chunk is None or (
        chunk["nmse"] <= 0.001 and chunk["cosine"] >= 0.995 and chunk["nrmse"] <= 0.05
    )
    return result, passed
