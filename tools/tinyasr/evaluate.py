# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Record reference IDs, per-stage PCC, transcript parity and corpus error rates."""

import argparse
import json
import unicodedata
from pathlib import Path

import torch

from tensix_runner.export import Export
from tensix_runner.models.tinyasr import RATE, audio
from tensix_runner.tinyasr_pcc import Reference, greedy, stages


def normalize(s):
    text = unicodedata.normalize("NFC", s).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def errors(rows):
    metrics = {}
    for name, units in (("wer", str.split), ("cer", lambda s: s.replace(" ", ""))):
        edits = total = 0
        for row in rows:
            a = units(normalize(row["label"]))
            b = units(normalize(row["text"]))
            edits += distance(a, b)
            total += len(a)
        metrics[name] = dict(errors=edits, units=total, rate=edits / total)
    return metrics


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


@torch.inference_mode()
def run(args, device, pack):
    en = pack != "ko"
    data = args.audio / ("en_us.json" if en else "ko_kr.json")
    corpus = json.loads(data.read_text())
    ex = Export(args.root / pack)
    ref = Reference(ex)
    if device is not None:
        from tensix_runner.models import load

        model = load(ex, device, precise=args.precise)
    else:
        model = ref
    dest = args.output
    path = dest / f"{pack}.cpu.json"
    if args.mode == "pcc":
        filename = next(iter(corpus))
        print("PCC", pack, filename, flush=True)
        scores = stages(ref, model, audio(args.audio / filename))
        print(pack, scores, flush=True)
        save(
            dest / f"{pack}.pcc.json", dict(filename=filename, scores=scores, precise=args.precise)
        )
        ex.close()
        return min(scores.values()) >= 0.99
    if args.mode == "device":
        expected = json.loads(path.read_text())["items"]
        path = dest / f"{pack}.device.json"
    rows = []
    for filename, label in corpus.items():
        samples = audio(args.audio / filename)
        ids = greedy(model, samples)
        text = model.cfg.text(ids)
        row = dict(file=filename, label=label, seconds=len(samples) / RATE, ids=ids, text=text)
        if device is not None:
            other = next(r for r in expected if r["file"] == filename)
            row.update(equal_ids=ids == other["ids"], equal_text=text == other["text"])
        print(pack, filename, row.get("equal_ids"), text, flush=True)
        rows.append(row)
    result = dict(items=rows, metrics=errors(rows))
    if device is not None:
        result.update(
            precise=args.precise,
            matching_ids=sum(r["equal_ids"] for r in rows),
            matching_text=sum(r["equal_text"] for r in rows),
        )
    print(pack, result["metrics"], result.get("matching_ids"), flush=True)
    save(path, result)
    ex.close()
    return device is None or all(r["equal_ids"] and r["equal_text"] for r in rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["cpu", "pcc", "device"])
    p.add_argument("--root", type=Path, default=Path("src/checkpoints/float32"))
    p.add_argument("--audio", type=Path, default=Path("eval"))
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--pack", choices=["ko", "en-es-it-pt"])
    p.add_argument("--precise", action="store_true")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True)
    dev = None
    if args.mode != "cpu":
        import ttnn

        from tensix_runner.device import info, open_device

        dev = open_device(0)
        print(info(dev), flush=True)
    try:
        passed = True
        for pack in [args.pack] if args.pack else ["ko", "en-es-it-pt"]:
            passed &= run(args, dev, pack)
        if not passed:
            raise SystemExit("TinyASR validation failed. See per-pack results.")
    finally:
        if dev is not None:
            ttnn.close_device(dev)


if __name__ == "__main__":
    main()
