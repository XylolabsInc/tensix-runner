# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Queue-only launch test for both offline bundles in fresh runner processes."""

import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    for pack in ("ko", "en-es-it-pt"):
        bundle = Path("bundles") / f"tinyasr-{pack.split('-')[0]}-tt-model"
        record = json.loads((Path("results") / f"{pack}.cpu.json").read_text())["items"][0]
        result = subprocess.run(
            ["bash", str(bundle / "run.sh"), "--wav", str(Path("eval") / record["file"])],
            env={**os.environ, "TT_PYTHON": sys.executable},
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        if record["text"] not in result.stdout.splitlines():
            raise ValueError(f"{pack} bundle mismatch: {result.stdout[-500:]}")
        print(pack, record["file"], "matched", flush=True)


if __name__ == "__main__":
    main()
