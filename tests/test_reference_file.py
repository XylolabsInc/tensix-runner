# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""pcc --reference FILE: transformers' greedy reference kept in a file and read back only for the
same export, prompt, step count and overrides."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from tensix_runner import pcc


def _export(tmp_path, scale=1.0):
    root = tmp_path / f"export{scale}"
    root.mkdir()
    (root / "config.json").write_text('{"model_type": "qwen3"}')
    save_file({"w": torch.full((4, 4), scale)}, str(root / "model.safetensors"))
    return SimpleNamespace(root=root)


def test_reference_is_written_then_read(tmp_path, monkeypatch):
    ex, f = _export(tmp_path), tmp_path / "ref.pt"
    calls = []

    def compute(export, tokens, n, overrides=None):
        calls.append(n)
        return [7, 8], [torch.arange(4.0), torch.arange(4.0) * 2]

    monkeypatch.setattr(pcc, "_greedy_reference", compute)
    want, logits = pcc.greedy_reference(ex, [1, 2, 3], 2, cache=f)
    assert f.is_file() and calls == [2]
    again, logits2 = pcc.greedy_reference(ex, [1, 2, 3], 2, cache=f)
    assert calls == [2] and again == want == [7, 8]
    assert all(torch.equal(a.double(), b) for a, b in zip(logits, logits2))
    assert logits2[0].dtype == torch.float64


@pytest.mark.parametrize("change", ["tokens", "n", "weights", "overrides"])
def test_reference_for_something_else_is_refused(tmp_path, monkeypatch, change):
    ex, f = _export(tmp_path), tmp_path / "ref.pt"
    monkeypatch.setattr(pcc, "_greedy_reference", lambda *a, **k: ([5], [torch.zeros(3)]))
    pcc.greedy_reference(ex, [1, 2], 1, cache=f)
    args = {"export": ex, "tokens": [1, 2], "n": 1, "overrides": None}
    args.update(
        {
            "tokens": {"tokens": [1, 3]},
            "n": {"n": 2},
            "weights": {"export": _export(tmp_path, 2.0)},
            "overrides": {"overrides": {"sliding_window": 64}},
        }[change]
    )
    with pytest.raises(ValueError, match=change if change != "weights" else "export"):
        pcc.greedy_reference(args["export"], args["tokens"], args["n"], args["overrides"], cache=f)
