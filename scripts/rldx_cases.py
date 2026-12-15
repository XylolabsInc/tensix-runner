# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build the 16 GR-1 observations from one episode of the pinned public simulation dataset.

Run with a case directory, PyArrow and ffmpeg. Each safetensors file carries the instruction,
dataset revision, episode, frame and noise seed beside its four RGB frames, state and fixed noise.
The gate uses episode 999. Use a separate output directory for each calibration episode.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

import torch
from safetensors.torch import save_file

REVISION = "ea7ac0b68f87da62f1e726771bba0fe74300802f"
DATASET = "nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim"
SETS = (
    "CanToDrawer",
    "CupToDrawer",
    "CuttingboardToBasket",
    "CuttingboardToCardboardBox",
    "CuttingboardToPan",
    "CuttingboardToPot",
    "CuttingboardToTieredBasket",
    "PlaceBottleToCabinet",
)
JOINTS = ("left_arm", "left_hand", "right_arm", "right_hand", "waist")


def frames(video, times):
    """Decode the four indexed frames in presentation order, retaining the source RGB geometry."""
    select = "+".join(f"eq(n\\,{t})" for t in times)
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(video),
            "-vf",
            f"select={select}",
            "-vsync",
            "0",
            "-frames:v",
            "4",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        check=True,
        stdout=subprocess.PIPE,
        timeout=120,
    )
    return torch.frombuffer(bytearray(result.stdout), dtype=torch.uint8).reshape(4, 256, 256, 3)


def build(root, episode=999):
    """Take frames at one third and two thirds of each episode, with six frames of history."""
    import pyarrow.parquet as pq

    root.mkdir(parents=True, exist_ok=True)
    cases = []
    for index, task in enumerate(SETS):
        dataset = f"gr1_arms_waist.{task}"
        base = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{dataset}/"
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            files = {}
            for key, path in {
                "video": f"videos/chunk-000/observation.images.ego_view/episode_{episode:06}.mp4",
                "data": f"data/chunk-000/episode_{episode:06}.parquet",
                "tasks": "meta/tasks.jsonl",
                "layout": "meta/modality.json",
            }.items():
                files[key] = Path(tmp) / key
                with urlopen(base + path, timeout=60) as response:
                    files[key].write_bytes(response.read())
            layout = json.loads(files["layout"].read_text())
            tasks = {
                t["task_index"]: t["task"]
                for t in map(json.loads, files["tasks"].read_text().splitlines())
            }
            language = layout["annotation"]["human.coarse_action"]["original_key"]
            rows = pq.read_table(
                files["data"], columns=["episode_index", "observation.state", language]
            )
            if set(rows["episode_index"].to_pylist()) != {episode} or len(rows) < 18:
                raise ValueError(
                    f"{dataset}: expected episode {episode} with four frames of history"
                )
            for step in (1, 2):
                t = step * len(rows) // 3
                history = [t + d for d in (-6, -4, -2, 0)]
                state = torch.tensor(rows["observation.state"][t].as_py(), dtype=torch.float32)
                spans = [layout["state"][key] for key in JOINTS]
                state = torch.cat([state[m["start"] : m["end"]] for m in spans])
                instruction = tasks[rows[language][t].as_py()]
                if (
                    state.shape != (29,)
                    or not instruction.strip()
                    or not torch.isfinite(state).all()
                ):
                    raise ValueError(f"{dataset} frame {t}: invalid state or instruction")
                seed = 100 * episode + 2 * index + step
                noise = torch.randn(1, 40, 64, generator=torch.Generator().manual_seed(seed))
                name = f"{index:02d}-{step}.safetensors"
                meta = {
                    "dataset": dataset,
                    "revision": REVISION,
                    "episode": str(episode),
                    "frame": str(t),
                    "seed": str(seed),
                    "instruction": instruction,
                    "frames": json.dumps(history),
                }
                tensors = {"rgb": frames(files["video"], history), "state": state, "noise": noise}
                save_file(tensors, root / name, metadata=meta)
                cases.append(name)
    (root / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(
        f"{len(cases)} cases, each with four 256x256 RGB frames, 29 joints and fixed 1x40x64 noise"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--episode", type=int, default=999, help="episode in chunk 000 (0–999)")
    args = parser.parse_args()
    if not 0 <= args.episode <= 999:
        parser.error("--episode must be in chunk 000 (0–999)")
    build(args.directory, args.episode)
