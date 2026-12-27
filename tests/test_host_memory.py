# SPDX-License-Identifier: Apache-2.0
"""An export's tensors never lie in the mapped weight file."""

import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors")


def mapped(tensor):
    start = tensor.data_ptr()
    with open("/proc/self/maps") as lines:
        for line in lines:
            row = line.split(maxsplit=5)
            low, high = (int(x, 16) for x in row[0].split("-"))
            if low <= start < high:
                return row[4] != "0"
    return False


def test_tensors_and_slices_are_copies(tmp_path):
    from safetensors.torch import save_file

    from tensix_runner.host_memory import Shard

    want = torch.arange(1 << 20, dtype=torch.float32).reshape(1024, 1024)
    save_file({"w": want}, tmp_path / "a.safetensors")
    raw = safetensors.safe_open(tmp_path / "a.safetensors", "pt")
    shard = Shard(raw)
    assert shard.keys() == ["w"] and shard.get_slice("w").get_shape() == [1024, 1024]
    for got, part in (
        (shard.get_tensor("w"), want),
        (shard.get_slice("w")[:], want),
        (shard.get_slice("w")[5:9], want[5:9]),
    ):
        assert torch.equal(got, part) and got.is_contiguous()
        assert not mapped(got)

    with Shard(safetensors.safe_open(tmp_path / "a.safetensors", "pt")) as shard:
        assert isinstance(shard, Shard) and not mapped(shard.get_tensor("w"))


def test_export_opens_its_shards_through_it(tmp_path):
    from safetensors.torch import save_file

    from tensix_runner.export import Export
    from tensix_runner.host_memory import Shard

    save_file({"w": torch.zeros(4)}, tmp_path / "a.safetensors")
    export = object.__new__(Export)
    export.root = tmp_path
    assert isinstance(Export._open_shard(export, "a.safetensors"), Shard)


def test_every_loader_reads_copies():
    import re
    from pathlib import Path

    import tensix_runner

    root = Path(tensix_runner.__file__).parent
    loaders = [
        root / "export.py",
        *(root / "models").rglob("*.py"),
        *(root / "strata").glob("*_runner.py"),
    ]
    views = [
        str(f.relative_to(root))
        for f in loaders
        if re.search(r"from safetensors import [^\n]*safe_open", f.read_text(encoding="utf-8"))
    ]
    assert not views, "use tensix_runner.host_memory.safe_open"
