# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Read oldest-first histories and write Chronos-3 forecasts in CSV series order."""

import csv
import os
import re
import sys
from collections import deque
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from . import models
from .device import open_device
from .export import Export
from .models import chronos3
from .models.chronos3_export import CONTEXT, QUANTILES

_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_FP32_MAX = float.fromhex("0x1.fffffep127")


def read_csv(path):
    """Return series IDs and their last context window, in order of first appearance."""
    histories = {}
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file, strict=True)
        try:
            header = next(reader, [])
            if header not in (["value"], ["series_id", "value"]):
                raise ValueError(f"{path}: expected value or series_id,value CSV header")
            for row in reader:
                if len(row) != len(header) or (len(header) == 2 and not row[0].strip()):
                    raise ValueError(f"{path}:{reader.line_num}: invalid series row")
                field = row[-1].strip()
                if field == "NaN":
                    value = float("nan")
                elif _DECIMAL.fullmatch(field) and abs(value := float(field)) <= _FP32_MAX:
                    pass
                else:
                    raise ValueError(
                        f"{path}:{reader.line_num}: expected a finite FP32 decimal or NaN"
                    )
                key = row[0] if len(header) == 2 else "0"
                histories.setdefault(key, deque(maxlen=CONTEXT)).append(value)
        except csv.Error as e:
            raise ValueError(f"{path}:{reader.line_num}: {e}") from e
    if not histories:
        raise ValueError(f"{path}: no series values")
    return {key: list(row) for key, row in histories.items()}


def write_csv(file, series_ids, results):
    """Write returned quantiles and device-selected median, one row per horizon step."""
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["series_id", "step", *(f"q{level:g}" for level in QUANTILES), "mean"])
    for series, (quantiles, mean) in zip(series_ids, results, strict=True):
        for step, (levels, median) in enumerate(
            zip(quantiles.T.tolist(), mean.tolist(), strict=True), 1
        ):
            writer.writerow([series, step, *levels, median])


@contextmanager
def _device_diagnostics():
    """Route native and Python device logs to stderr while reserving stdout for the CSV."""
    sys.stdout.flush()
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        with redirect_stdout(sys.stderr):
            yield
    finally:
        os.dup2(saved, 1)
        os.close(saved)


def run(export, device, histories, horizon, *, canceled=None):
    """Build and run Chronos-3 for one request's histories and horizon."""
    chronos3.check_horizon(horizon)
    if canceled is not None and canceled():
        return None
    model = models.load(export, device, lengths=[len(row) for row in histories], horizon=horizon)
    try:
        if canceled is not None and canceled():
            return None
        return model.forecast(histories)
    finally:
        model = None


def command(args):
    """Forecast the histories in a CSV using the selected Chronos-3 export."""
    for mode in ("kernels", "trace", "grouped", "covariates", "text", "aggregation"):
        if getattr(args, mode, None):
            raise NotImplementedError(f"Chronos-3 forecast --{mode}")
    chronos3.check_horizon(args.horizon)
    series = read_csv(args.input)
    sys.stdout.flush()
    # The CSV goes to a copy of the original stdout; native libraries also log to descriptor 1 while
    # the device closes and at interpreter exit, so that descriptor points at stderr from here on.
    out = os.fdopen(os.dup(1), "w", newline="")
    os.dup2(2, 1)
    ex = Export(args.export)
    try:
        if ex.model_type != "chronos3":
            raise NotImplementedError("forecast requires Chronos-3")
        with _device_diagnostics():
            import ttnn

            dev = open_device(args.device_id)
            try:
                results = run(ex, dev, list(series.values()), args.horizon)
            finally:
                ttnn.close_device(dev)
    finally:
        ex.close()
    with out:
        write_csv(out, series, results)
    return 0
