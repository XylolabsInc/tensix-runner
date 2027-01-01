# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Queue-only integration checks on the assembled bundles and shared device caches."""

import argparse
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

PACKS = ("ko", "en-es-it-pt")


def frame(request):
    data = json.dumps(request).encode()
    return len(data).to_bytes(4, "little") + data


def worker(bundle, rows):
    data = frame({"type": "hello", "proto": 1})
    for row in rows:
        data += frame(
            dict(type="transcribe", id=row["file"], audio=str(Path("eval", row["file"]).resolve()))
        )
    data += frame(dict(type="exit"))
    result = subprocess.run(
        ["bash", str(bundle / "run.sh")],
        env={**os.environ, "TT_PYTHON": sys.executable},
        input=data,
        check=True,
        stdout=subprocess.PIPE,
    )
    output = io.BytesIO(result.stdout)

    def read():
        return json.loads(output.read(int.from_bytes(output.read(4), "little")))

    hello = read()
    if hello.get("proto") != 1 or "transcribe" not in hello["features"]:
        raise ValueError(hello)
    for row in rows:
        reply = read()
        if (
            reply.get("type") != "transcript"
            or reply["id"] != row["file"]
            or reply["segments"] != [row["text"]]
            or reply["audio_seconds"] != row["seconds"]
        ):
            raise ValueError(reply)
    return [row["file"] for row in rows]


def check_cli(bundle, wav):
    def invoke(command, *args):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "tensix_runner", command, str(bundle / "weights"), *args],
            env={**os.environ, "PYTHONPATH": str(bundle / "extra_code"), "TENSIX_KERNELS": ""},
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        return result.stdout

    count = re.search(r"(\d+) exact TinyASR tensor layouts", invoke("check", "--device"))
    if count is None:
        raise ValueError("missing tensor verification")
    pcc = invoke("pcc", "--audio", str(wav), "--greedy", "1")
    if "greedy ids equal: True" not in pcc:
        raise ValueError(pcc)
    return dict(device_layouts=int(count[1]), pcc_greedy_match=wav.name)


def interleave(bundle, rows, count):
    import ttnn

    from tensix_runner.device import open_device
    from tensix_runner.export import Export
    from tensix_runner.models import load
    from tensix_runner.models.tinyasr import Stream, audio

    ex = Export(bundle / "weights")
    dev = open_device(0)
    try:
        model = load(ex, dev)
        clips = [audio(Path("eval") / row["file"]) for row in rows]
        streams = [Stream(model) for _ in rows]
        for start in range(0, len(rows), count):
            # Non-aligned packet sizes exercise partial inputs and different flush times.
            group = range(start, min(start + count, len(rows)))
            begin = [0] * len(rows)
            while any(begin[i] < len(clips[i]) for i in group):
                for i in group:
                    if begin[i] < len(clips[i]):
                        stop = min(len(clips[i]), begin[i] + 4093 + 313 * i)
                        streams[i].accept(clips[i][begin[i] : stop], finish=stop == len(clips[i]))
                        begin[i] = stop
        for stream, row in zip(streams, rows, strict=True):
            if stream.ids != row["ids"] or model.cfg.text(stream.ids) != row["text"]:
                raise ValueError(f"interleaved decode mismatch for {row['file']}")
        return dict(
            max_streams=min(len(rows), count),
            matching_files=[row["file"] for row in rows],
            chunks=sum(s.chunks for s in streams),
            tokens=sum(len(s.ids) for s in streams),
        )
    finally:
        ttnn.close_device(dev)
        ex.close()


def verify(pack, output):
    bundle = Path("bundles") / f"tinyasr-{pack.split('-')[0]}-tt-model"
    rows = json.loads(Path(f"results/{pack}.cpu.json").read_text())["items"]
    trials = json.loads(Path(f"results/{pack}.timing.json").read_text())["trials"]
    count = max(r["streams"] for r in trials if r["meets_p95"])
    print(f"{pack}: framed worker", flush=True)
    report = {"worker_matches": worker(bundle, rows[:2])}
    print(f"{pack}: CLI check and PCC", flush=True)
    report.update(check_cli(bundle, Path("eval") / rows[0]["file"]))
    print(f"{pack}: interleave {count} streams", flush=True)
    report["interleaved"] = interleave(bundle, rows, count)
    print(pack, report, flush=True)
    (output / f"{pack}.verify.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", choices=PACKS)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.pack:
        verify(args.pack, args.output)
    else:
        # Interleaving opens TTNN in-process. Let that process exit before the next
        # pack starts its worker so the next device open has no prior owner alive.
        for pack in PACKS:
            subprocess.run(
                [sys.executable, "-Bu", __file__, "--pack", pack, "--output", str(args.output)],
                check=True,
            )


if __name__ == "__main__":
    main()
