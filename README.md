<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-light.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">tensix-runner</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Python-007ec6" alt="Language Python">
  <a href="https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="docs/usage.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Run language, vision, speech and other models on Tenstorrent Blackhole or Wormhole chips. The weights are in BFP4 or BFP8, the chips' 4-bit and 8-bit formats, and TT-NN, Tenstorrent's library, runs them. Qwen3-4B with packed BFP4 MLP weights decodes at [105.0 tokens/s](#results-on-a-tt-quietbox-2-blackhole) on one Blackhole chip with our [kernels](https://github.com/XylolabsInc/tensix-kernels) (batch 1, traced, 180 W limit, MTP off).

## Getting started

Pick the path that fits your environment and validation needs—human, agent, or hybrid.

### Quickstart (hardware ready)

Assuming a Blackhole or Wormhole card with Tenstorrent's driver and firmware ([tt-installer](https://github.com/tens
torrent/tt-installer)) on Ubuntu/Debian x86-64:

```sh
git clone --branch v0.6.1 --depth 1 [https://github.com/XylolabsInc/tensix-runner.git](https://github.com/XylolabsInc/tensix-runner.git) && cd tensix-runner && ./scripts/install.sh
.venv/bin/tensix-runner download Qwen3-0.6B-Tenstorrent-Tensix --variant bfp4-packed
.venv/bin/tensix-runner run exports/Qwen3-0.6B-Tenstorrent-Tensix/bfp4-packed "What causes tides?"
```

### Step-by-step setup and verification

For a fresh Ubuntu or Debian x86-64 host, a full check before touching hardware, or a methodical runbook, use these steps install system prerequisites, the runner, and TT-NN 0.85.0 with [uv](https://docs.astral.sh/uv/), download Qwen3-0.6B (0.9 GB), and check its first layer on the CPU before running on a card:

```sh
sudo apt update && sudo apt install -y curl git libatomic1 libmpc3 xz-utils
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git clone --branch v0.6.1 --depth 1 https://github.com/XylolabsInc/tensix-runner.git
cd tensix-runner
./scripts/install.sh
source .venv/bin/activate
tensix-runner download Qwen3-0.6B-Tenstorrent-Tensix --variant bfp4-packed
tensix-runner check exports/Qwen3-0.6B-Tenstorrent-Tensix/bfp4-packed --host --layers 0
```

```text
bfp4-packed: 8 of 8 matrices exact (torch's grid check) in 3 s
```

The time varies with your CPU. The line means that the 7 weight matrices of the first layer and the LM head pass the grid check.

With a Blackhole or Wormhole card, install Tenstorrent's driver and firmware with [tt-installer](https://github.com/tenstorrent/tt-installer), then ask the model something:

```sh
tensix-runner info
tensix-runner run exports/Qwen3-0.6B-Tenstorrent-Tensix/bfp4-packed "What causes tides?"
```

### Agent-assisted setup

If you want a coding agent to handle setup, give it:

```text
Set up https://github.com/XylolabsInc/tensix-runner by following its docs/agent-quickstart.md
```

To have the agent run and verify every prerequisite and host check explicitly, point it at **Step-by-step setup and verification** above instead.

### Hardware & Sim notes

On hardware, `run`, `chat`, `bench`, `serve`, `transcribe`, `speak`, `act`, and `batch_bench` use traced decode by default where the export and chip count support it (`--no-trace` turns it off; `--trace` requires it). `run` and `chat` stop at the end token, up to 2,048 new tokens by default (8,192 when the chat template opens a thinking block), bounded by the context left in `--max-seq` (default 2,048). TT-Metal and TT-NN info and warning logs are hidden unless `--verbose` is given or `TT_METAL_LOGGER_LEVEL` or `TT_LOGGER_LEVEL` is set. On a cold cache, the runner prints one line when the first kernel compilation takes longer than five seconds.

`chat` and `bench` take the same folder. Without a card, `./scripts/install.sh --ttsim bh` adds Tenstorrent's Blackhole simulator (`wh` for Wormhole); run `source scripts/ttsim.sh bh` before you use it (the CLI runs eager automatically on the simulator). It is slow: loading this model alone takes about a minute. [docs/usage.md](docs/usage.md) has every option, and [docs/models.md](docs/models.md) says which models run on which chips.

[Dense four-chip decode](docs/dense-tp4.md) covers single-user text generation with the supported Qwen3.8-27B and Muse-Glimmer-1.5-30B BFP4 exports.

## Photo background removal

Download the [BEN3 BFP8 export](https://huggingface.co/Xylolabs/BEN3-Tenstorrent-Tensix) and run it on one Blackhole chip.

```sh
tensix-runner remove-background BEN3-Tenstorrent-Tensix photo.jpg --out cutout.png
```

Add `--mask mask.png` to save the alpha plane separately. See [usage](docs/usage.md#remove-a-background) for mask selection and timing.

## Results on a TT-QuietBox 2 (Blackhole)

Batch 1, plain traced decode (MTP off) with [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels) in the exact decode program (`tensix-runner bench FOLDER --pp 512 --tg 128 --max-seq 4224 --trace --kernels PATH`, with `--chips 2` for the last row), `ttnn` 0.83.0, KMD 2.12.0, firmware 19.15.0 (11 x 10 grid, 180 W limit per chip), measured from 2026-12-15 to 2026-12-21 with development builds before v0.2.0. Power is mean chip power over a 512-token decode, for the 2-chip row the sum of both chips. The [Blackhole page of npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/tenstorrent-blackhole.md) has the date, energy and greedy-token check of each row and the runs with TT-NN's own ops.

| Model | Folder | Chips | Kernels, limit per chip | Prefill pp512 (tok/s) | Decode tg128 (tok/s) | Decode power (W) |
|---|---|---:|---|---:|---:|---:|
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-Tenstorrent-Tensix) | `bfp4-mlp-packed` | 1 | tensix-kernels, 180 W | 5,928 | 105.0 | 77.8 |
| [Llama-3.1-8B](https://huggingface.co/Xylolabs/Llama-3.1-8B-Tenstorrent-Tensix) | `bfp8-packed` | 1 | tensix-kernels, 180 W | 3,594 | 54.1 | 84.4 |
| [Qwen3.5-9B](https://huggingface.co/Xylolabs/Qwen3.5-9B-Tenstorrent-Tensix) | `bfp4-packed` | 1 | tensix-kernels, 180 W | 3,038 | 60.5 | 74.3 |
| [gemma-4-12B](https://huggingface.co/Xylolabs/gemma-4-12B-Tenstorrent-Tensix) | `bfp4-packed` | 1 | tensix-kernels, 180 W | 2,476 | 46.3 | 81.9 |
| [gemma-4-26B-A4B](https://huggingface.co/Xylolabs/gemma-4-26B-A4B-Tenstorrent-Tensix) | `bfp4-packed` | 1 | tensix-kernels, 180 W | 2,520 | 89.3 | 62.4 |
| [gemma-4-31B](https://huggingface.co/Xylolabs/gemma-4-31B-Tenstorrent-Tensix) | `bfp8-packed` | 2 (TP2) | tensix-kernels, 180 W | 679 | 22.4 | 152.6 |

### Several users at once

`python -m tensix_runner.batch_bench FOLDER` decodes for up to 32 separate conversations in one step, for Qwen3, Llama and Mistral on one chip. Qwen3-4B (`bfp4-mlp-packed`) with tensix-kernels, traced decode, MTP off, 180 W limit, 512 tokens of context per user, host CPU Ryzen 9 9950X with boost off, measured with the power meter running:

| Users | All users, tok/s | Each user, tok/s | Energy, J/token |
|---:|---:|---:|---:|
| 8 | 438 | 55 | 0.128 |
| 16 | 671 | 42 | 0.081 |
| 32 | 1,045 | 33 | 0.055 |

Each run decodes 393 to 510 tokens per user. A token can differ from a single user's where two candidates score almost the same. In Python, `load(..., max_users=N)`, `prefill(tokens, slot=u)` and `decode_batch(tokens, positions, slots)` do the same.

From 2 users on, Qwen3 prepares and joins its attention heads with two fused kernels from tensix-kernels. The tokens stay the same. Same model, 128 tokens per user after a prompt of 512, without the power meter:

| Users | Separate ops, tok/s | Fused kernels, tok/s | Change |
|---:|---:|---:|---:|
| 2 | 109.0 | 119.0 | +9.2% |
| 4 | 213.9 | 233.9 | +9.3% |
| 8 | 396.6 | 431.2 | +8.7% |
| 16 | 683.0 | 730.0 | +6.9% |
| 32 | 1052.5 | 1106.7 | +5.2% |

`TENSIX_BATCH_QKV_PREP=0` turns the fused kernels off.

### TT-NN ops vs `--kernels`

The same runner on the same chips, once with TT-NN's own ops only and once
with our [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels)
(`--kernels PATH` or `TENSIX_KERNELS`): traced decode, batch 1, tg128 at depth 0, MTP off, chip power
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

## Supported models

Nemotron-3-Nano-4B and Nemotron-3-Nano-30B-A3B read prompts through [Mamba-2 in chunks](docs/usage.md#nemotron-3-nano-mamba-2-prefill) in their supported single-chip exports.

Covers 50+ exports across dense and MoE LLMs (Qwen3/3.5/3.6/2.5, Qwen4 MoE, Gemma 4, Llama 3.x, Nanbeige4.3, Mistral, Mixtral, Phi-4, GLM-4.7/4.6V, MiniCPM5, Granite, Ministral 3, gpt-oss, Nemotron-H, Maxwell, LFM2, LFM3, GigaChat4, Hunyuan, HY-V3, KORMo, Aion Instruct, flint, Inkling-2, FLUNG-8B, Ling-3.0, MobileLLM-R2, Raon-1, Muse-Glimmer, Spark-X2.6, LemonDecider, and the text decoders of PaddleOCR-VL, Granite Docling v2 and Granite Vision 5.0), multimodal VLMs and embeddings (Qwen3-VL, Qwen3 text embeddings, Granite Embedding Vision), speech (Whisper, Granite Speech, Cohere Transcribe 2.0, Parakeet TDT, Qwen3-TTS), vision/diffusion (Z-Image-Turbo, Ming-Image, Kandinsky ImageSR 2.0, BEN3 background removal, experimental MiniMax-H3-Image), robotics (GR00T, RLDX-1.1), and forecasting (Chronos-3). See [docs/models.md](docs/models.md) for the full chip and `ttsim` matrix.

Text decoders for Unlimited-SVG, Kanana-2-O 1.3B and dots.scribe are experimental. Unlimited-SVG takes text prompts only and refuses a prompt that contains the literal text `<image>`: the tokenizer turns it into the image token, and the original's `infer()` uses that tag only as the place to insert an image.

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
