# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The load log names the active kernels."""

import sys
from types import SimpleNamespace

from tensix_runner import kernels


def test_stock_operations_are_named(monkeypatch):
    monkeypatch.setitem(kernels._STATE, "path", None)
    assert kernels.summary().startswith("KERNELS=ttnn ")


def test_only_loaded_packages_of_the_checkout_are_listed(monkeypatch, tmp_path):
    monkeypatch.setitem(kernels._STATE, "path", tmp_path)
    inside = SimpleNamespace(__file__=str(tmp_path / "moe" / "moe8.py"))
    monkeypatch.setitem(sys.modules, "moe.moe8", inside)
    monkeypatch.setitem(sys.modules, "other.thing", SimpleNamespace(__file__="/elsewhere/thing.py"))
    assert kernels.summary() == f"KERNELS={tmp_path} LOADED=moe.moe8"
