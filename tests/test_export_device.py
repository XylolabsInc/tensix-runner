# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""A real export (TENSIX_RUNNER_EXPORT, a downloaded directory) through ttnn's packer and a device's
DRAM, layers 0 and the last (TENSIX_RUNNER_LAYERS overrides them; "all" checks every layer)."""

import os

import pytest

from tensix_runner import weights
from tensix_runner.cli import _export_checks
from tensix_runner.export import Export

pytestmark = [pytest.mark.device, pytest.mark.export]


def test_export_packs_exactly(export_dir, device):
    ex = Export(export_dir)
    last = max(layer for layer, _ in ex.formats)
    want = os.environ.get("TENSIX_RUNNER_LAYERS", f"0,{last}")
    layers = None if want == "all" else {int(x) for x in want.split(",")}

    def check(w, fmt):
        return weights.check(w, fmt, device)

    checks, vectors = _export_checks(ex, layers, ex.head_name, check, device, host=False)
    moved = [f"{label} ({fmt})" for label, fmt, exact in checks if not exact]
    moved.extend(label for label, exact in vectors if not exact)
    assert moved == []
