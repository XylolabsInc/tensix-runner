#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
# Create a private runtime; never use or modify the host Python environment.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
venv="${1:-$here/venv}"
SFPI_VERSION=8.6.0
SFPI_SHA256=f5aa33087bab1d27005f15f41b3e3e135ad7d56a17b1f2d2459eff6338d63ec1
[[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] || exit 1
command -v uv >/dev/null
uv venv --python 3.12 "$venv"
constraints=()
if [[ -f "$here/constraints.txt" ]]; then constraints=(--constraint "$here/constraints.txt"); fi
uv pip install --python "$venv/bin/python" --link-mode=copy --torch-backend cpu \
  "${constraints[@]}" -r "$here/requirements.txt"
for wheel in "$here"/wheels/*.whl; do
  if [[ -f "$wheel" ]]; then
    uv pip install --python "$venv/bin/python" --no-deps --link-mode=copy "$wheel"
  fi
done
rt=$("$venv/bin/python" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("ttnn").origin).parent / "runtime")')
tmp=$(mktemp -d)
stage=
cleanup() { rm -rf "$tmp"; [ -z "$stage" ] || rm -rf "$stage"; }
trap cleanup EXIT
if ! grep -Fxq "Version: $SFPI_VERSION" "$rt/sfpi/README.md" 2>/dev/null; then
	# the wheel names its SFPI release and the archive's sha256 (tt_metal/sfpi-version, NAME='VALUE' lines), read without running it
	sv=$(dirname "$rt")/tt_metal/sfpi-version
	sfpi_version=$(sed -n "s/^sfpi_version='\\([^']*\\)'\$/\\1/p" "$sv")
	sfpi_x86_64_debian_txz_hash=$(sed -n "s/^sfpi_x86_64_debian_txz_hash='\\([0-9a-f]*\\)'\$/\\1/p" "$sv")
	[ "$sfpi_version" = "$SFPI_VERSION" ] || { echo "the ttnn wheel names SFPI ${sfpi_version:-?}, not $SFPI_VERSION" >&2; exit 1; }
	[ "$sfpi_x86_64_debian_txz_hash" = "$SFPI_SHA256" ] || { echo "the ttnn wheel names an unexpected SFPI hash" >&2; exit 1; }
	curl -fsSL -o "$tmp/sfpi.txz" \
		"https://github.com/tenstorrent/sfpi/releases/download/$SFPI_VERSION/sfpi_${SFPI_VERSION}_x86_64_debian.txz"
	echo "$SFPI_SHA256  $tmp/sfpi.txz" | sha256sum -c --quiet || exit 1
	mkdir -p "$rt"
	stage=$(mktemp -d "$rt/.sfpi.XXXXXX")
	tar -xJf "$tmp/sfpi.txz" -C "$stage"
	grep -Fxq "Version: $SFPI_VERSION" "$stage/sfpi/README.md"
	if [ -e "$rt/sfpi" ] || [ -L "$rt/sfpi" ]; then mv "$rt/sfpi" "$stage/previous"; fi
	if ! mv "$stage/sfpi" "$rt/sfpi"; then
		if { [ -e "$stage/previous" ] || [ -L "$stage/previous" ]; } && ! mv "$stage/previous" "$rt/sfpi"; then
			echo "could not restore SFPI; the previous copy remains in $stage/previous" >&2
			stage=
		fi
		exit 1
	fi
fi
uv pip check --python "$venv/bin/python"
PYTHONPATH="$here/extra_code" "$venv/bin/python" -B - <<'VERIFY'
import importlib.metadata as metadata
import sys
from tensix_kernels import speech
from tensix_runner.models.tinyasr_device import TinyASR
assert sys.version_info[:2] == (3, 12)
for name, version in (("ttnn", "0.85.0"), ("torch", "2.16.0")):
    assert metadata.version(name).split("+")[0] == version
print("runtime verified", sys.executable)
VERIFY
