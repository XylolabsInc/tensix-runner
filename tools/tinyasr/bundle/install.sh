#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
# Offline verification in an existing runner environment.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
python="${TT_PYTHON:-${1:-$here/venv}/bin/python}"
if [[ ! -x "$python" ]]; then python="$(command -v python3)"; fi
export PYTHONPATH="$here/extra_code"
"$python" -B - <<'PY'
import importlib.metadata as metadata
import sys
from tensix_kernels import speech
from tensix_runner.models.tinyasr_device import TinyASR

if sys.version_info[:2] != (3,12):
    raise SystemExit("Use the runner's Python 3.12 environment")
for name, version in (("ttnn","0.85.0"), ("torch","2.16.0")):
    if metadata.version(name).split("+")[0] != version:
        raise SystemExit(f"Use the runner's {name} {version} environment")
PY
TT_PYTHON="$python" bash "$here/run.sh" --check
