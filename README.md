<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">tensix-runner</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Python-007ec6" alt="Language Python">
  <a href="https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="docs/usage.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Run BFP4 and BFP8 models on Tenstorrent Blackhole or Wormhole through TT-NN. After [downloading a model](#quickstart-for-agents), pass its export directory to the runner.

```sh
tensix-runner run exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed "What causes tides?"
```

Qwen3-4B with packed BFP4 MLP weights decoded [44.9 tokens/s](#results-on-a-tt-quietbox-2-blackhole) on one Blackhole chip, traced at batch 1 with MTP off. The figure is the mean of three runs.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb) · [Xylolabs](https://xylolabs.com)

## How to start with agents

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/tensix-runner for me.
1. Read its README.md and AGENTS.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow "Quickstart (for agents)" in the README with the release it names: use the host-only environment. Note: the smoke test downloads 0.9 GB; do not import ttnn yet.
4. Run the smoke test. It should end with:
   bfp4-packed: 8 of 8 matrices exact (torch's grid check)
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Install ttnn and run Qwen3-4B on my Blackhole card."
- "Benchmark that model with a 512-token prompt and 128 generated tokens."

The first check needs no card. Running a model needs a Blackhole or Wormhole chip that nothing else is using, or ttsim, and the agent asks first. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](AGENTS.md) has the rules for working on the code.

## Results on a TT-QuietBox 2 (Blackhole)

Batch 1, plain decode (MTP off), default exact decode program, mean of 3 runs (`tensix-runner bench FOLDER --pp 512 --tg 128 --depth 0,4096 --max-seq 4224 --repeat 3`), `ttnn` 0.83.0, KMD 2.12.0, firmware 19.15.0 (11 x 10 grid, 125 W chip limit), measured on 2026-12-12 with development builds before v0.2.0. Power is mean chip power over a 512-token decode (summed across chips for 2-chip rows). All 32 greedy tokens agree with `transformers` on the same weights (within 1 bf16 step for ties).

| Model | Folder | Chips | Decode | Prefill pp512 (tok/s) | Decode tg128 (tok/s) | Decode power (W) |
|---|---|---:|---|---:|---:|---:|
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-Tenstorrent-Tensix) | `bfp4-mlp-packed` | 1 | traced | 7,197 | 44.9 | 64.3 |
| [Llama-3.1-8B](https://huggingface.co/Xylolabs/Llama-3.1-8B-Tenstorrent-Tensix) | `bfp8-packed` | 1 | traced | 4,662 | 32.0 | 71.9 |
| [Qwen3.5-9B](https://huggingface.co/Xylolabs/Qwen3.5-9B-Tenstorrent-Tensix) | `bfp4-packed` | 1 | eager | 3,267 | 20.3 | 52.0 |
| [gemma-4-12B](https://huggingface.co/Xylolabs/gemma-4-12B-Tenstorrent-Tensix) | `bfp4-packed` | 1 | traced | 2,675 | 18.5 | 61.3 |
| [gemma-4-26B-A4B](https://huggingface.co/Xylolabs/gemma-4-26B-A4B-Tenstorrent-Tensix) | `bfp4-packed` (`--kernels`) | 1 | eager | 1,719 | 19.0 | 45.6 |
| [gemma-4-31B](https://huggingface.co/Xylolabs/gemma-4-31B-Tenstorrent-Tensix) | `bfp8` | 2 (TP2) | traced | 1,232 | 12.2 | 128.7 |

### TT-NN ops vs `--kernels`

The same runner on the same chips, once with TT-NN's own ops only and once
with our [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels)
(`--kernels`): traced decode, batch 1, tg128 at depth 0, MTP off, chip power
from the `hwmon` sensors at 4 Hz.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/stock-vs-ours-blackhole-dark.png">
  <img src="docs/img/stock-vs-ours-blackhole-light.png" alt="Blackhole decode throughput, TT-NN ops only vs tensix-kernels" width="100%">
</picture>

| Model | Chips, chip limit, weights | Decode, tok/s (TT-NN ops / `--kernels`) | Energy, J/token |
|---|---|---:|---:|
| gemma-4-31B | 4, 125 W, bfp4 | 15.86 / 35.65 | 13.963 / 7.010 |
| Llama-3.1-8B | 1, 125 W, bfp4 | 32.6 / 56.96 | 1.92 / 1.279 |
| gemma-4-31B | 1, 125 W, bfp4 | 9.8 / 14.26 | 7.34 / 5.199 |
| LFM3-1.7B | 1, 180 W, bfp4 | 69.13 / 96.71 | 0.613 / 0.487 |
| LFM3-1.7B | 1, 180 W, bfp8 | 68.55 / 85.81 | 0.709 / 0.559 |
| LFM3-Omni-2B | 1, 180 W, bfp8 | 68.51 / 77.92 | 0.674 / 0.623 |

Runner commits and dates for each row are in
[npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/data/stock-vs-ours.csv).

## Quickstart (for agents)

Prerequisites:

```sh
uname -sm                     # Linux x86_64 (ttnn 0.83.0 ships no other wheels)
uv --version                  # uv 0.9.8 (tested)
python3.12 --version          # Python 3.12.x (requires-python >= 3.12; ttnn 0.83.0 has 3.12 wheels)
df -Pk . | awk 'NR==2 {print ($4 >= 8388608) ? "disk-ok" : "need 8 GiB"}'   # disk-ok
cat /sys/module/tenstorrent/version                           # needs the device: TT-KMD, 2.12.0 for the results above
cat '/sys/class/tenstorrent/tenstorrent!0/tt_fw_bundle_ver'   # needs the device: firmware bundle, 19.15.0.0 for the results above
```

Install the host-only environment from the v0.2.1 tag. It has no ttnn and opens no device:

```sh
git clone --branch v0.2.1 --depth 1 https://github.com/XylolabsInc/tensix-runner.git && cd tensix-runner
uv sync --locked --python 3.12 --extra test   # the versions uv.lock pins; torch from PyTorch's CPU index
source .venv/bin/activate
```

Smoke test without a device: fetch the 0.9 GB Qwen3-0.6B export and check that layer 0's matrices sit on their BFP grids, with torch alone.

```sh
tensix-runner download Qwen3-0.6B-Tenstorrent-Tensix --variant bfp4-packed
tensix-runner check exports/Qwen3-0.6B-Tenstorrent-Tensix/bfp4-packed --host --layers 0 | sed 's/ in [0-9]* s$//'
# expected: bfp4-packed: 8 of 8 matrices exact (torch's grid check)
```

`--layers 0` takes about 30 s; without it, all 197 matrices take about 10 minutes on one CPU core.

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
tensix-runner run exports/gemma-4-E2B-it-Tenstorrent-Tensix/bfp4-mlp-packed "Hello" --kernels ../tensix-kernels
```

Without a card, use Tenstorrent's simulator ([ttsim](https://github.com/tenstorrent/ttsim)):

```sh
scripts/install.sh --ttsim bh      # or wh
source scripts/ttsim.sh bh
tensix-runner info
```

One process holds a chip at a time; check for other holders with `tt-smi` before a hardware run. Other subcommands (`embed`, `image`, `act`, `forecast`, `transcribe`, `speak`, `--chips 2`/`4`, `serve_worker`, and `TENSIX_DECODE_PROGRAM`) are in [docs/usage.md](docs/usage.md). Rules for changing the code are in [AGENTS.md](AGENTS.md).

Common failures:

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

### Slow start (for humans)

tensix-runner runs Xylolabs' BFP4 and BFP8 exports from Hugging Face on a Tenstorrent Blackhole or Wormhole card through TT-NN. The host tokenizes and schedules; the embedding lookup, the LM head and argmax run on the chip.

1. Install Tenstorrent's driver and firmware with [tt-installer](https://github.com/tenstorrent/tt-installer).
2. `scripts/install.sh` builds `.venv` with ttnn 0.83.0, a CPU build of torch, and SFPI 7.96.0 (the kernel compiler, which the ttnn wheel leaves out). With no card, `--ttsim bh` (or `wh`) adds the simulator.
3. `tensix-runner download NAME --variant FOLDER` fetches one export folder into `exports/`.
4. `tensix-runner run`, `chat` and `bench` take that folder.

Every subcommand and option is in [docs/usage.md](docs/usage.md), and each model's chip coverage is in [docs/models.md](docs/models.md).

## Supported models

Covers 50+ exports across dense and MoE LLMs (Qwen3/3.5/3.6/2.5, Gemma 4, Llama 3.1, Nanbeige4.3, Mistral, Phi-4, GLM-4.7/4.6V, MiniCPM5, Granite, Ministral 3, gpt-oss, Nemotron-H, Maxwell, LFM2, LFM3, GigaChat4, Hunyuan, HY-V3, KORMo, Aion Instruct, flint, Ling-3.0, MobileLLM-R2, and the text decoders of PaddleOCR-VL, Granite Docling v2 and Granite Vision 5.0), multimodal VLMs and embeddings (Qwen3-VL, Granite Embedding Vision), speech (Whisper, Granite Speech, Cohere Transcribe 2.0, Parakeet TDT, Qwen3-TTS), vision/diffusion (Z-Image-Turbo, Ming-Image, Kandinsky ImageSR 2.0), robotics (GR00T), and forecasting (Chronos-3). See [docs/models.md](docs/models.md) for the full chip and `ttsim` matrix.

For 4-chip Blackhole `TP4+EP4` / `TP2+PP2` / `PP4` Strata stores (using `strata` kernels from [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels)):

| Runner | Model | Modes |
|---|---|---|
| `python -m tensix_runner.strata.qwen38_runner` | Qwen3.8-Flash-Next (48L, 185B) | `tp4ep4`, `tp2pp2`, `pp4` |
| `python -m tensix_runner.strata.ling32_runner` | Ling-3.2-air (42L, 100B+) | `tp4ep4`, `tp2pp2`, `pp4` |
| `python -m tensix_runner.strata.glm53_runner` | GLM-5.3-Flash (45L, 320B) | `tp4ep4`, `tp2pp2`, `pp4` |

## Tests

```sh
pytest                               # host tests, installed with --extra test --extra ref; device tests need ttnn and a card or ttsim
TENSIX_RUNNER_EXPORT=exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed TENSIX_RUNNER_LAYERS=all pytest -m export
uvx ruff@0.17.4 check .              # All checks passed!
uvx ruff@0.17.4 format --check .     # every file already formatted
```

## License

Apache 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. Each export carries its base model's license.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
