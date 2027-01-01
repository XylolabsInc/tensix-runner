# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Queue-only test of a local v6 server, including startup and shutdown."""

import argparse
import http.client
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


def request(port, method, path, body=None, *, timeout=120):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        client.request(method, path, body, {"Content-Type": "audio/wav"})
        response = client.getresponse()
        payload = response.read()
        try:
            return response.status, json.loads(payload)
        except ValueError as exc:
            raise ValueError(
                f"{method} {path} returned HTTP {response.status} with non-JSON body {payload[:200]!r}"
            ) from exc
    finally:
        client.close()


def check(pack, output):
    bundle = Path("bundles") / f"tinyasr-{pack.split('-')[0]}-tt-model"
    rows = json.loads(Path(f"results/{pack}.cpu.json").read_text())["items"]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen(
        ["bash", str(bundle / "run.sh"), "--host", "127.0.0.1", "--port", str(port)],
        env={**os.environ, "TT_PYTHON": sys.executable},
    )
    try:
        deadline = time.monotonic() + 180
        while (remaining := deadline - time.monotonic()) > 0 and proc.poll() is None:
            try:
                health = request(port, "GET", "/health", timeout=remaining)
            except ConnectionRefusedError:
                time.sleep(0.25)
            else:
                if health != (200, {"status": "ok"}):
                    raise ValueError(f"{pack} GET /health returned {health}")
                break
        else:
            raise RuntimeError(f"{pack} failed to start")
        route = "/v1/audio/transcriptions"
        bad, _ = request(port, "POST", route, b"bad")
        if bad != 400:
            raise ValueError(f"malformed WAV returned {bad}")
        matched = []
        for row in rows[:2]:
            status, data = request(port, "POST", route, Path("eval", row["file"]).read_bytes())
            if status != 200 or data != {"text": row["text"]}:
                raise ValueError((status, data))
            matched.append(row["file"])
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=60)
    report = dict(health=200, invalid_wav=bad, matching_files=matched)
    (output / f"{pack}.http.json").write_text(json.dumps(report, indent=2) + "\n")
    print(pack, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for pack in ("ko", "en-es-it-pt"):
        check(pack, args.output)
