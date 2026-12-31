#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#
# install.sh [--ttsim bh|wh] [--venv DIR]: a Python 3.12 virtual environment from uv.lock with tensix-runner,
# ttnn 0.85.0 (Linux x86_64 only) and torch for the CPU, then SFPI 8.6.0 unpacked into ttnn's runtime directory (the ttnn
# wheel does not ship it). With --ttsim, also
# Tenstorrent's simulator for Blackhole (bh) or Wormhole (wh) under ./ttsim/<arch>/, with the SoC descriptor it
# reads beside it. Then `source scripts/ttsim.sh bh` (or wh) before running anything on the simulator.
set -euo pipefail
cd "$(dirname "$0")/.."
TTSIM_VERSION=v1.16.0
SFPI_VERSION=8.6.0
SFPI_SHA256=f5aa33087bab1d27005f15f41b3e3e135ad7d56a17b1f2d2459eff6338d63ec1
TT_METAL_VERSION=v0.85.0
venv=.venv
sim=
while [ $# -gt 0 ]; do
	case $1 in
	--ttsim) sim=${2:?--ttsim bh or wh}; shift 2 ;;
	--venv) venv=${2:?--venv DIR}; shift 2 ;;
	*) echo "usage: install.sh [--ttsim bh|wh] [--venv DIR]" >&2; exit 2 ;;
	esac
done
case $sim in '' | bh | wh) ;; *) echo "install.sh: --ttsim takes bh or wh" >&2; exit 2 ;; esac
if [ "$(uname -s)-$(uname -m)" != Linux-x86_64 ]; then
	echo "install.sh: ttnn 0.85.0 ships wheels for Linux x86_64 only" >&2
	exit 1
fi
if ! command -v uv >/dev/null; then
	echo "install.sh: needs uv (https://docs.astral.sh/uv/) to install the versions uv.lock pins" >&2
	exit 1
fi
# Every package at the version uv.lock pins (torch and torchvision from PyTorch's CPU index, the
# rest from PyPI), with tensix-runner itself editable. --locked fails if pyproject.toml and uv.lock
# disagree. The sync is exact: it removes packages uv.lock does not list from an existing $venv.
UV_PROJECT_ENVIRONMENT="$venv" uv sync --locked --python 3.12 --extra ttnn --extra ref --extra test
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
if [ -n "$sim" ]; then
	soc=$([ "$sim" = bh ] && echo blackhole_140_arch.yaml || echo wormhole_b0_80_arch.yaml)
	mkdir -p "ttsim/$sim"
	curl -fsSL -o "$tmp/libttsim_$sim.so" \
		"https://github.com/tenstorrent/ttsim/releases/download/$TTSIM_VERSION/libttsim_$sim.so"
	# ttsim reads the chip's layout from soc_descriptor.yaml beside the library (tt-metal before v0.83)
	curl -fsSL -o "$tmp/soc_descriptor.yaml" \
		"https://raw.githubusercontent.com/tenstorrent/tt-metal/$TT_METAL_VERSION/tt_metal/soc_descriptors/$soc"
	mv "$tmp/libttsim_$sim.so" "ttsim/$sim/libttsim_$sim.so"
	mv "$tmp/soc_descriptor.yaml" "ttsim/$sim/soc_descriptor.yaml"
fi
echo "done: source $venv/bin/activate${sim:+ && source scripts/ttsim.sh $sim}"
