# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""One chip. Warm eager chunk service and round-robin deadlines with shared weights."""

import argparse
import json
import statistics
import threading
import time
from pathlib import Path

import numpy as np

from tensix_runner.export import Export
from tensix_runner.models import load
from tensix_runner.models.tinyasr import RATE, STEP, Stream, audio, transcribe, windows


class Power(threading.Thread):
    """Read the hwmon channel belonging to the selected physical PCI device."""

    def __init__(self, physical):
        super().__init__(daemon=True)
        pci = (Path("/sys/class/tenstorrent") / f"tenstorrent!{physical}" / "device").resolve(
            strict=True
        )
        self.sensor = next(
            p
            for p in Path("/sys/class/hwmon").glob("hwmon*/power1_input")
            if (p.parent / "device").resolve() == pci
        )
        self.stop_event = threading.Event()
        self.samples = []

    def run(self):
        while not self.stop_event.is_set():
            self.samples.append((time.perf_counter(), int(self.sensor.read_text()) / 1e6))
            self.stop_event.wait(0.05)

    def finish(self):
        self.stop_event.set()
        self.join()
        if not self.samples:
            raise RuntimeError(f"no samples at {self.sensor}")
        values = [s[1] for s in self.samples]
        return dict(
            sensor=str(self.sensor),
            samples=len(values),
            mean_w=statistics.mean(values),
            max_w=max(values),
        )


def stats(times):
    return dict(
        mean_ms=1000 * statistics.mean(times),
        median_ms=1000 * statistics.median(times),
        p95_ms=1000 * float(np.percentile(times, 95)),
        max_ms=1000 * max(times),
    )


def trial(model, clips, count, rounds, physical):
    import ttnn

    device = model.device
    users = [Stream(model) for _ in range(count)]
    sequences = [list(windows(np.concatenate(clips[i:] + clips[:i]))) for i in range(len(clips))]
    ttnn.synchronize_device(device)
    power = Power(physical)
    power.start()
    steps = []
    bursts = []
    start = time.perf_counter()
    for n in range(rounds):
        begin = time.perf_counter()
        for i, stream in enumerate(users):
            sequence = sequences[i % len(sequences)]
            before = time.perf_counter()
            stream.step(sequence[n % len(sequence)])
            steps.append(time.perf_counter() - before)
        ttnn.synchronize_device(device)
        bursts.append(time.perf_counter() - begin)
    elapsed = time.perf_counter() - start
    watts = power.finish()
    cadence = STEP / RATE
    seconds = rounds * cadence
    return dict(
        streams=count,
        rounds=rounds,
        wall_s=elapsed,
        audio_s=count * seconds,
        aggregate_rtf=elapsed / (count * seconds),
        rtf_per_stream=elapsed / seconds,
        chunk=stats(steps),
        round=stats(bursts),
        misses=sum(t > cadence for t in bursts),
        meets_p95=bool(np.percentile(bursts, 95) <= cadence),
        power=watts,
        emitted=[len(s.ids) for s in users],
    )


def run(args, dev, pack):
    import ttnn

    from tensix_runner.device import info

    data = args.audio / ("ko_kr.json" if pack == "ko" else "en_us.json")
    names = list(json.loads(data.read_text()))
    clips = [audio(args.audio / f) for f in names]
    ex = Export(args.root / pack)
    m = load(ex, dev, precise=args.precise)
    first = transcribe(m, clips[0])
    ttnn.synchronize_device(dev)
    start = time.perf_counter()
    actual = transcribe(m, clips[0])
    ttnn.synchronize_device(dev)
    wall = time.perf_counter() - start
    if first != actual:
        raise ValueError("unstable warm transcript")
    audio_s = len(clips[0]) / RATE
    result = dict(
        device=str(info(dev)),
        pack=pack,
        precise=args.precise,
        wav=dict(name=names[0], wall_s=wall, audio_s=audio_s, rtf=wall / audio_s),
        trials=[],
    )
    print(result, flush=True)
    rounds = min(args.rounds, (sum(map(len, clips)) - 2200) // STEP)
    if rounds < 1:
        raise ValueError("not enough audio")
    # Test every count through the first missed p95. Test two even if one is too slow.
    for count in range(1, args.limit + 1):
        r = trial(m, clips, count, rounds, args.physical)
        result["trials"].append(r)
        print(r, flush=True)
        (args.output / f"{pack}.timing.json").write_text(json.dumps(result, indent=2) + "\n")
        if count >= 2 and not r["meets_p95"]:
            break
    ex.close()


def main():
    import ttnn

    from tensix_runner.device import open_device

    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("src/checkpoints/float32"))
    p.add_argument("--audio", type=Path, default=Path("eval"))
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--rounds", type=int, default=32)
    p.add_argument("--limit", type=int, default=16)
    p.add_argument("--physical", type=int, default=0)
    p.add_argument("--pack", choices=["ko", "en-es-it-pt"])
    p.add_argument("--precise", action="store_true")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True)
    dev = open_device(0)
    try:
        for pack in [args.pack] if args.pack else ["ko", "en-es-it-pt"]:
            run(args, dev, pack)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
