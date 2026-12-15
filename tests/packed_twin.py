# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Pack an export with tensix_bfp.packed and compare every tensor with the unpacked export."""

import json
import shutil
from pathlib import Path

import pytest
import torch

from tensix_runner.export import Export


def pack_twin(root, out, at_pack=()):
    """Write the packed copy of an export directory; skip when tensix_bfp is not installed."""
    packed = pytest.importorskip("tensix_bfp.packed")
    records, _ = packed.pack(root, out, at_pack)
    return records


def dict_formats(root):
    """Spell string formats of quant4.json as {"format": ...}, the form tensix_bfp.packed packs."""
    path = Path(root) / "quant4.json"
    manifest = json.loads(path.read_text())

    def spell(value):
        return {"format": value} if value in ("bfp4", "bfp8") else value

    for layer in manifest.get("layers", {}).values():
        if isinstance(layer, dict):
            layer.update({k: spell(v) for k, v in layer.items()})
    for section in ("extra", "global_linears"):
        if isinstance(manifest.get(section), dict):
            manifest[section] = {k: spell(v) for k, v in manifest[section].items()}
    path.write_text(json.dumps(manifest))


def positive_zeros(root):
    """Store -0.0 as +0.0 in the export: a packed tile has no negative zero, by format."""
    from safetensors.torch import load_file, save_file

    for shard in Path(root).glob("*.safetensors"):
        tensors = load_file(shard)
        save_file(
            {k: v + 0 if v.is_floating_point() else v for k, v in tensors.items()},
            shard,
            metadata={"format": "pt"},
        )


def snap(root, rules):
    """Round the matrices a rule names onto its grid in the export itself, the way the packer
    rounds at pack time, so that packing them is exact."""
    import re

    packed = pytest.importorskip("tensix_bfp.packed")
    from safetensors.torch import load_file, save_file

    for shard in Path(root).glob("*.safetensors"):
        tensors = load_file(shard)
        for name, w in tensors.items():
            for pattern, fmt in rules:
                if re.search(pattern, name) and w.dim() in (2, 3) and w.is_floating_point():
                    if w.shape[-1] % 32 == 0 and w.shape[-2] % 32 == 0:
                        mats = w.unsqueeze(0) if w.dim() == 2 else w
                        grid = [
                            packed.decode(packed.encode(m.T, fmt, exact=False), fmt, m.T.shape).T
                            for m in mats
                        ]
                        tensors[name] = torch.stack(grid)[0 if w.dim() == 2 else slice(None)]
                    break
        save_file(tensors, shard, metadata={"format": "pt"})


def restore_shards(root, out):
    """Move the packed tensors back into the source's shard file names and index."""
    from safetensors.torch import load_file, save_file

    index = json.loads((Path(root) / "model.safetensors.index.json").read_text())
    pooled = {}
    for shard in list(Path(out).glob("*.safetensors")):
        pooled.update(load_file(shard))
        shard.unlink()
    for shard in sorted(set(index["weight_map"].values())):
        names = [k for k, v in index["weight_map"].items() if v == shard]
        save_file({k: pooled[k] for k in names}, out / shard, metadata={"format": "pt"})
    shutil.copy(Path(root) / "model.safetensors.index.json", out / "model.safetensors.index.json")


def bits(tensor):
    """The raw bytes of a tensor's values, so -0.0 and NaN payloads compare exactly."""
    return tensor.contiguous().reshape(-1).view(torch.uint8)


def assert_twin(root, tmp_path, *, opener=Export, at_least=1, at_pack=(), bare=False):
    """Every tensor of the packed copy decodes bit-for-bit to the unpacked export's tensor."""
    out = tmp_path / "packed-twin"
    dict_formats(root)
    snap(root, at_pack)
    positive_zeros(root)
    if bare:  # the packer reads only the layer names of the standard manifests
        scratch = tmp_path / "bare"
        shutil.copytree(root, scratch)
        (scratch / "quant4.json").write_text("{}")
        records = pack_twin(scratch, out, at_pack)
        shutil.copy(Path(root) / "quant4.json", out / "quant4.json")
        restore_shards(root, out)
    else:
        records = pack_twin(root, out, at_pack)
    assert len(records) >= at_least, sorted(records)
    plain, tiled = opener(root), opener(out)
    try:
        assert tiled.records is not None and tiled.records.keys() == records.keys()
        assert plain.weight_map.keys() == tiled.weight_map.keys()
        for name in plain.weight_map:
            want, got = plain.get(name), tiled.get(name)
            assert got.dtype == want.dtype and got.shape == want.shape, name
            assert torch.equal(bits(got), bits(want)), name
            assert list(tiled.shape(name)) == list(want.shape), name
            assert tiled.dtype(name) == plain.dtype(name), name
            part = tiled.part(name)
            assert list(part.get_shape()) == list(want.shape), name
            if name in records and want.dim() == 3:
                for i in (0, want.shape[0] - 1, -1):
                    assert torch.equal(bits(part[i]), bits(want[i])), (name, i)
                assert torch.equal(bits(part[:, :32]), bits(want[:, :32])), name
    finally:
        plain.close()
        tiled.close()
    return out, records
