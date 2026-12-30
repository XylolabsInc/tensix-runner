<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up tensix-runner with a coding agent

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/tensix-runner by following its docs/agent-quickstart.md
```

Start it in an empty folder.

## For the agent

- Ask the user before you use sudo, install or load a driver, or open a card.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the repository themselves; git may warn that the release tag "is not a commit", which is harmless.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- Follow [Steps](#steps) with the release they name, as far as the smoke test. Use the host-only environment and do not import `ttnn` yet. The smoke test downloads 0.9 GB. Stop there; the rest of the page is for later requests. The last output line should be:

  ```text
  bfp4-packed: 8 of 8 matrices exact (torch's grid check)
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Install ttnn and run Qwen3-4B on my Blackhole card."
- "Benchmark that model with a 512-token prompt and 128 generated tokens."

The smoke test needs no card. Running a model needs ttsim, or a Blackhole or Wormhole chip that nothing else is using.

## Steps

Prerequisites:

```sh
uname -sm                     # Linux x86_64 (ttnn 0.83.0 ships no other wheels)
uv --version                  # uv 0.9.8 (tested)
python3.12 --version          # Python 3.12.x (requires-python >= 3.12; ttnn 0.83.0 has 3.12 wheels)
df -Pk . | awk 'NR==2 {print ($4 >= 8388608) ? "disk-ok" : "need 8 GiB"}'   # disk-ok
cat /sys/module/tenstorrent/version                           # needs the device: TT-KMD, 2.12.0 for the results in the README
cat '/sys/class/tenstorrent/tenstorrent!0/tt_fw_bundle_ver'   # needs the device: firmware bundle, 19.15.0.0 for the results in the README
```

Install the host-only environment from the v0.5.4 tag. It has no ttnn and opens no device:

```sh
git clone --branch v0.5.4 --depth 1 https://github.com/XylolabsInc/tensix-runner.git && cd tensix-runner
uv sync --locked --python 3.12 --extra test   # the versions uv.lock pins; torch from PyTorch's CPU index
source .venv/bin/activate
```

Smoke test without a device: fetch the 0.9 GB Qwen3-0.6B export and check that layer 0's matrices sit on their BFP grids, with torch alone.

```sh
tensix-runner download Qwen3-0.6B-Tenstorrent-Tensix --variant bfp4-packed
tensix-runner check exports/Qwen3-0.6B-Tenstorrent-Tensix/bfp4-packed --host --layers 0 | sed 's/ in [0-9]* s$//'
# expected: bfp4-packed: 8 of 8 matrices exact (torch's grid check)
```

`--layers 0` takes 3 to 30 s, depending on the CPU; without it, all 197 matrices take about 10 minutes on one CPU core.

Needs the device (or ttsim). These steps install and import ttnn:

```sh
scripts/install.sh                 # .venv from uv.lock: tensix-runner, ttnn 0.83.0, torch (CPU), transformers, pytest; SFPI 7.96.0
source .venv/bin/activate
tensix-runner info                 # prints "ttnn 0.83.0: " and what the device reports
tensix-runner download Qwen3-4B-Tenstorrent-Tensix --variant bfp4-mlp-packed
tensix-runner run exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed "What is the capital of France?"
tensix-runner chat exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed --system "You are concise."
tensix-runner bench exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed --pp 512 --tg 128 --depth 0
tensix-runner pcc exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed --greedy 8
tensix-runner download gemma-4-E2B-it-Tenstorrent-Tensix --variant bfp4-mlp-packed
git clone --branch v0.5.3 --depth 1 https://github.com/XylolabsInc/tensix-kernels.git ../tensix-kernels
tensix-runner run exports/gemma-4-E2B-it-Tenstorrent-Tensix/bfp4-mlp-packed "Hello" --kernels ../tensix-kernels
```

Without a card, use Tenstorrent's simulator ([ttsim](https://github.com/tenstorrent/ttsim)); the CLI runs eager automatically when `TT_METAL_SIMULATOR` is set:

```sh
scripts/install.sh --ttsim bh      # or wh
source scripts/ttsim.sh bh
tensix-runner info
```

One process holds a chip at a time; check for other holders with `tt-smi` before a hardware run. Other subcommands (`embed`, `image`, `act`, `forecast`, `transcribe`, `speak`, `--chips 2`/`4`, `serve_worker`, and `TENSIX_DECODE_PROGRAM`) are in [docs/usage.md](usage.md). Rules for changing the code are in [AGENTS.md](../AGENTS.md).

Common failures:

- `ImportError: libatomic.so.1` from `import ttnn`, or `libmpc.so.3: cannot open shared object file` when a kernel compiles → `sudo apt install libatomic1 libmpc3` (Debian and Ubuntu).
- `AttributeError: module 'torch._C' has no attribute '_dlpack_exchange_api'` → another torch is on `LD_LIBRARY_PATH` or `PYTHONPATH`; `unset LD_LIBRARY_PATH PYTHONPATH`.
- `ModuleNotFoundError: No module named 'ttnn'` → `info`, `run`, `chat`, `bench`, `pcc` and `check` without `--host` need `scripts/install.sh`.
- `Unknown variant 'bfp4'. Available export folders are bfp4-mlp-packed, bfp4-packed, bfp8-packed.` → pass one of the listed folders to `--variant`.
- `Choose an export folder with --variant (bfp4-mlp-packed, bfp4-packed, bfp8-packed).` → the repo has several folders; add `--variant`.
- `install.sh: ttnn 0.83.0 ships wheels for Linux x86_64 only` → install the ttnn environment on a Linux x86_64 host.
- `ttsim.sh: no libttsim_bh.so and soc_descriptor.yaml in` → run `scripts/install.sh --ttsim bh` first.

Outputs:

- `.venv/`: the environment. `scripts/install.sh` unpacks SFPI into `.venv/lib/python3.12/site-packages/ttnn/runtime/sfpi/`.
- `exports/<repo name>/<folder>/`: downloaded exports (`--dir` moves them); Hub metadata and the Xet cache go in `exports/<repo name>/.cache/huggingface/`.
- `ttsim/<arch>/`: `libttsim_<arch>.so` and its `soc_descriptor.yaml`, from `--ttsim`.
- `${XDG_CACHE_HOME:-~/.cache}/tensix-runner/formats/`: weight formats derived for an export that does not declare them (`TENSIX_RUNNER_CACHE_DIR` moves it).
