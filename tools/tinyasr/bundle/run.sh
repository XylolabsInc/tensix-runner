#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
python="${TT_PYTHON:-$here/venv/bin/python}"
if [[ ! -x "$python" ]]; then python="$(command -v python3)"; fi
weights="${TT_MODEL_WEIGHTS_DIR:-$here/weights}"
device=0
mode=serve
host="${TT_MODEL_HOST:-127.0.0.1}"
port="${TT_MODEL_PORT:-${PORT:-}}"
if [[ -n "$port" ]]; then mode=http; fi
wav=""
while (($#)); do
  case "$1" in
    --weights-dir) weights="$2"; shift 2 ;;
    --weights-dir=*) weights="${1#*=}"; shift ;;
    --device-id) device="$2"; shift 2 ;;
    --chips) [[ "$2" == 1 ]] || exit 2; shift 2 ;;
    --check) mode=check; shift ;;
    --wav) mode=transcribe; wav="$2"; shift 2 ;;
    --serve|--worker) mode=serve; shift ;;
    --http) mode=http; shift ;;
    --host) mode=http; host="$2"; shift 2 ;;
    --port) mode=http; port="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
if [[ -d "$weights/checkpoints/float32/@PACK@" ]]; then
  weights="$weights/checkpoints/float32/@PACK@"
fi
export PYTHONPATH="$here:$here/extra_code" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset TENSIX_KERNELS
module=tensix_runner
case "$mode" in
  http)
    export TT_MODEL_WEIGHTS_DIR="$weights" TINYASR_DEVICE="$device"
    for wheel in "$here"/wheels/*.whl; do
      if [[ -f "$wheel" ]]; then PYTHONPATH="$PYTHONPATH:$wheel"; fi
    done
    module=uvicorn
    args=(app:app --app-dir "$here" --host "$host" --port "${port:-8000}" --workers 1 --ws none --lifespan on)
    ;;
  check) args=(check "$weights" --host) ;;
  transcribe) args=(transcribe "$weights" "$wav" --device-id "$device" --language @LANG@) ;;
  serve) args=(serve "$weights" --no-trace --chips 1 --device-id "$device") ;;
esac
if [[ "${TT_MODEL_PRINT:-0}" == 1 ]]; then
  printf '%q ' "$python" -B -m "$module" "${args[@]}"
  printf '\n'
  exit 0
fi
exec "$python" -B -m "$module" "${args[@]}"
