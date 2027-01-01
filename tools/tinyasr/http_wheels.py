# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Stage the optional ASGI server wheels for a network-free Blackhole host."""

import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlopen

WHEELS = {
    "uvicorn-0.58.0": "438461e63406d4d7688c70cfe5b83ac9bbb3dae0554e653fe4d154c64665603e",
    "click-8.5.1": "8bb5376d2006950386f8c6427613334a2acadc5f559cb80e638d00b4df957e37",
    "h11-0.16.0": "63cf8bbe7522de3bf65932fda1d9c2772064ffb3dae62d55932da54b31cb6c86",
}


def stage(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for key, sha in WHEELS.items():
        pkg, version = key.split("-")
        name = key + "-py3-none-any.whl"
        with urlopen(f"https://pypi.org/pypi/{pkg}/{version}/json", timeout=20) as resp:
            url = next(x["url"] for x in json.load(resp)["urls"] if x["filename"] == name)
        with urlopen(url, timeout=20) as resp:
            blob = resp.read()
        if hashlib.sha256(blob).hexdigest() != sha:
            raise ValueError(f"{name} checksum mismatch")
        (dest / name).write_bytes(blob)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
