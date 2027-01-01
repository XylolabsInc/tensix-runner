# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Extract a deterministic subset of locally staged FLEURS test data (CC BY 4.0).

For each locale place test.tsv and the beginning of audio/test.tar.gz in the
destination directory as <locale>.tsv and <locale>.part. No download or login.
"""

import argparse
import csv
import json
import tarfile
from pathlib import Path, PurePosixPath


def prepare(root, locale):
    with (root / f"{locale}.tsv").open(encoding="utf8", newline="") as f:
        labels = {row[1]: row[2] for row in csv.reader(f, delimiter="\t") if len(row) >= 3}
    items = {}
    with tarfile.open(root / f"{locale}.part", mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if (
                not member.isfile()
                or path.parent != PurePosixPath("test")
                or path.suffix != ".wav"
                or not path.stem.isdecimal()
                or path.name not in labels
            ):
                continue
            if member.size > 8 * 1024**2:
                raise ValueError("unexpected clip length")
            data = archive.extractfile(member).read()
            (root / path.name).write_bytes(data)
            items[path.name] = labels[path.name]
            if len(items) == 6:
                break
    if len(items) != 6:
        raise ValueError("expected six clips")
    (root / f"{locale}.json").write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    for locale in ("ko_kr", "en_us"):
        prepare(args.folder, locale)
