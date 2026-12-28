# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Identify tensor-parallel decode exports by their published packed manifests."""

from dataclasses import dataclass
from hashlib import sha1


@dataclass(frozen=True)
class PackedExport:
    repo: str
    revision: str
    blob_ids: tuple[str, str, str, str]
    shard_sizes: tuple[int, ...]

    def matches(self, export):
        root = getattr(export, "root", None)
        if root is None or not getattr(export, "records", None):
            return False
        files = ("config.json", "quant4.json", "tensix_pack.json", "model.safetensors.index.json")
        try:
            for file, expected in zip(files, self.blob_ids, strict=True):
                data = (root / file).read_bytes()
                blob_id = sha1(
                    f"blob {len(data)}\0".encode() + data, usedforsecurity=False
                ).hexdigest()
                if blob_id != expected:
                    return False
            total = len(self.shard_sizes)
            return all(
                (root / f"model-{i:05d}-of-{total:05d}.safetensors").stat().st_size == size
                for i, size in enumerate(self.shard_sizes, 1)
            )
        except OSError:
            return False


BFP4_EXPORTS = {
    "qwen3_5": PackedExport(
        "Xylolabs/Qwen3.8-27B-Tenstorrent-Tensix",
        "cfa7d402d77d1d6d431ceb04ab153fdbd8dc739a",
        (
            "706cebd746c4b6f2b1d1f892630867acfdfd3df8",
            "dc87d12c56290507a0a9c8769c4c8b1531e9dc61",
            "20ba6457c4a6734323ce0ac257a6ba1b1a79d0db",
            "de254e95ff1343399ee92b7d79f65c8e48b7e67c",
        ),
        (
            1350871264,
            216373416,
            216373416,
            216373416,
            209410416,
            216373416,
            216373416,
            216373416,
            209410416,
            216373416,
            216373416,
            216373432,
            209410424,
            216373432,
            216373432,
            216373432,
            209410424,
            216373432,
            216373432,
            216373432,
            209410424,
            216373432,
            216373432,
            216373432,
            209410424,
            216373432,
            216373432,
            216373432,
            209410424,
            216373432,
            216373432,
            216373432,
            209410424,
            216373432,
            216373432,
            216373432,
            209410424,
            216373432,
            216373432,
            216373432,
            209410424,
            216373432,
            216373432,
            216373432,
            209410424,
            216373432,
            216373432,
            216373432,
            209410424,
            216373432,
            216373432,
            216373432,
            209410424,
            216373432,
            216373432,
            216373432,
            209410424,
            216373432,
            216373432,
            216373432,
            209410424,
            216373432,
            216373432,
            216373432,
            209410424,
            4313695320,
        ),
    ),
    "muse_glimmer": PackedExport(
        "Xylolabs/Muse-Glimmer-1.5-30B-Tenstorrent-Tensix",
        "789ccb11982919141f1aaadafe029e3678861544",
        (
            "1115488af63bc63522559286f82e36655ed01cbb",
            "264f1c37de8117fcf2a96721df92f6ccb21984a0",
            "6a6f4e61e6f59df562ccb72949e923c95c52cc58",
            "400fa07dc59a0047aad49dd3724e2a2371f1f9de",
        ),
        (
            2689663128,
            2689676520,
            272258568,
            272258568,
            272258568,
            272258568,
            272258568,
            272258568,
            272258568,
            272258568,
            272258568,
            272258568,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            272258584,
            3843787344,
        ),
    ),
}


BFP8_EXPORTS = {
    "muse_glimmer": PackedExport(
        "Xylolabs/Muse-Glimmer-1.5-30B-Tenstorrent-Tensix",
        "789ccb11982919141f1aaadafe029e3678861544",
        (
            "1115488af63bc63522559286f82e36655ed01cbb",
            "938383fae762e34cf2111b1d2e1a963de237805b",
            "ef38541ae7b97d51f886c3483799389c586529e4",
            "37e816c9915c2df5be214010a57e015aeaa383be",
        ),
        (
            2689663128,
            2689676520,
            514217488,
            514217488,
            514217488,
            514217488,
            514217488,
            514217488,
            514217488,
            514217488,
            514217488,
            514217488,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            514217504,
            3843787344,
        ),
    ),
}


def is_known(kind, export):
    """Whether this folder is one of the exports that the dense four-chip path was measured with."""
    specs = (exports.get(kind) for exports in (BFP4_EXPORTS, BFP8_EXPORTS))
    return any(spec is not None and spec.matches(export) for spec in specs)
