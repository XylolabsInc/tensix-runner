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

Run BFP4 and BFP8 models on Tenstorrent Blackhole or Wormhole through TT-NN. After [downloading a model](#quick-start), pass its export directory to the runner.

```sh
tensix-runner run exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 "What causes tides?"
```

Qwen3-4B with packed BFP4 MLP weights decoded [44.9 tokens/s](#results-on-a-tt-quietbox-2-blackhole) on one Blackhole chip, traced at batch 1 with MTP off. The figure is the mean of three runs.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb) · [Xylolabs](https://xylolabs.com)

## Results on a TT-QuietBox 2 (Blackhole)

Batch 1, plain decode (MTP off), default exact decode program, mean of 3 runs (`tensix-runner bench FOLDER --pp 512 --tg 128 --depth 0,4096 --max-seq 4224 --repeat 3`), `ttnn` 0.83.0, KMD 2.12.0, firmware 19.15.0 (11 x 10 grid, 125 W chip limit), commits [f46e7e1](https://github.com/XylolabsInc/tensix-runner/tree/f46e7e1c998196e3cef4bb003921c764799c7c52) and [5fd3503](https://github.com/XylolabsInc/tensix-runner/tree/5fd350392f5354d3226a7308a6cccb6106af653b). Power is mean chip power over a 512-token decode (summed across chips for 2-chip rows). All 32 greedy tokens agree with `transformers` on the same weights (within 1 bf16 step for ties).

| Model | Folder | Chips | Decode | Prefill pp512 (tok/s) | Decode tg128 (tok/s) | Decode power (W) |
|---|---|---:|---|---:|---:|---:|
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-Tenstorrent-Tensix) | `bfp4-mlp-packed` | 1 | traced | 7,197 | 44.9 | 64.3 |
| [Llama-3.1-8B](https://huggingface.co/Xylolabs/Llama-3.1-8B-Tenstorrent-Tensix) | `bfp8-packed` | 1 | traced | 4,662 | 32.0 | 71.9 |
| [Qwen3.5-9B](https://huggingface.co/Xylolabs/Qwen3.5-9B-Tenstorrent-Tensix) | `bfp4-packed` | 1 | eager | 3,267 | 20.3 | 52.0 |
| [gemma-4-12B](https://huggingface.co/Xylolabs/gemma-4-12B-Tenstorrent-Tensix) | `bfp4-packed` | 1 | traced | 2,675 | 18.5 | 61.3 |
| [gemma-4-26B-A4B](https://huggingface.co/Xylolabs/gemma-4-26B-A4B-Tenstorrent-Tensix) | `bfp4-packed` (`--kernels`) | 1 | eager | 1,719 | 19.0 | 45.6 |
| [gemma-4-31B](https://huggingface.co/Xylolabs/gemma-4-31B-Tenstorrent-Tensix) | `bfp8` | 2 (TP2) | traced | 1,232 | 12.2 | 128.7 |

## Install

Linux x86_64 with Python 3.12 (uses `uv` if present, else `python3.12 -m venv`). Hardware runs also need Tenstorrent's driver and firmware ([tt-installer](https://github.com/tenstorrent/tt-installer)).

```sh
git clone https://github.com/XylolabsInc/tensix-runner.git && cd tensix-runner
scripts/install.sh                 # .venv with tensix-runner, ttnn 0.83.0, torch (CPU), transformers, pytest, SFPI 7.96.0
source .venv/bin/activate
```

Without a card, run on Tenstorrent's simulator ([ttsim](https://github.com/tenstorrent/ttsim)):

```sh
scripts/install.sh --ttsim bh      # or wh
source scripts/ttsim.sh bh
tensix-runner info
```

## Quick start

```sh
# Download a quantized export from Hugging Face
tensix-runner download Qwen3-4B-Tenstorrent-Tensix --variant bfp4

# Generate, chat, or benchmark
tensix-runner run exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 "What is the capital of France?"
tensix-runner chat exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 --system "You are concise."
tensix-runner bench exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 --pp 512 --tg 128 --depth 0

# Optional custom device kernels (single chip) or 2-chip tensor parallel
tensix-runner run exports/gemma-4-E2B-it-Tenstorrent-Tensix/bfp4-mlp "Hello" --kernels ../tensix-kernels
tensix-runner pcc exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 --greedy 8
```

Other subcommands (`embed`, `image`, `act`, `forecast`, `transcribe`, `speak`, `check`, `--chips 2`/`4`, `serve_worker`, and `TENSIX_DECODE_PROGRAM`) are documented in [docs/usage.md](docs/usage.md).

## Supported models

Covers 50+ exports across dense and MoE LLMs (Qwen3/3.5/3.6/2.5, Gemma 4, Llama 3.1, Nanbeige4.3, Mistral, Phi-4, GLM-4.7/4.6V, MiniCPM5, Granite, Ministral 3, gpt-oss, Nemotron-H, Maxwell, LFM2, LFM3, GigaChat4, Hunyuan, KORMo), multimodal VLMs and embeddings (Qwen3-VL, Granite Embedding Vision), speech (Whisper, Granite Speech, Cohere Transcribe 2.0, Parakeet TDT, Qwen3-TTS), vision/diffusion (Z-Image-Turbo, Ming-Image, Kandinsky ImageSR 2.0), robotics (GR00T), and forecasting (Chronos-3). See [docs/models.md](docs/models.md) for the full chip and `ttsim` matrix.

For 4-chip Blackhole `TP4+EP4` / `TP2+PP2` / `PP4` Strata stores (using `strata` kernels from [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels)):

| Runner | Model | Modes |
|---|---|---|
| `python -m tensix_runner.strata.qwen38_runner` | Qwen3.8-Flash-Next (48L, 185B) | `tp4ep4`, `tp2pp2`, `pp4` |
| `python -m tensix_runner.strata.ling32_runner` | Ling-3.2-air (42L, 100B+) | `tp4ep4`, `tp2pp2`, `pp4` |
| `python -m tensix_runner.strata.glm53_runner` | GLM-5.3-Flash (45L, 320B) | `tp4ep4`, `tp2pp2`, `pp4` |

## Tests

```sh
pytest                               # host tests; device tests need ttnn and a card or ttsim
TENSIX_RUNNER_EXPORT=exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 TENSIX_RUNNER_LAYERS=all pytest -m export
```

## Quickstart for Agents

Non-interactive setup and verification loop (no Tenstorrent card required with `ttsim`; see [AGENTS.md](AGENTS.md)):

```sh
# 1. Bootstrap Python 3.12 venv + ttnn 0.83.0 + SFPI 7.96.0 (+ Blackhole ttsim)
scripts/install.sh --ttsim bh
source .venv/bin/activate
source scripts/ttsim.sh bh

# 2. Verify host tests, linter, and simulator device info
pytest
ruff check .
tensix-runner info

# 3. Validate a model export against transformers (pass --kernels ../tensix-kernels if enabled)
tensix-runner pcc exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 --greedy 8
```

- Run host `pytest` and `ruff check .` after any Python edit; export checks (`pytest -m export` / `tensix-runner pcc`) require `ttnn` plus a card or `ttsim`.
- Only one process may hold a Tenstorrent chip at a time; inspect active device holders (`tt-smi`) before launching hardware runs.

## License

Apache 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. Each export carries its base model's license.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
