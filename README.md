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

Run BFP4 and BFP8 models on Tenstorrent Blackhole or Wormhole through TT-NN. After [downloading a model](#quickstart-for-humans), pass its export directory to the runner.

```sh
tensix-runner run exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed "What causes tides?"
```

Qwen3-4B with packed BFP4 MLP weights decoded [44.9 tokens/s](#results-on-a-tt-quietbox-2-blackhole) on one Blackhole chip, traced at batch 1 with MTP off. The figure is the mean of three runs.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb) · [Xylolabs](https://xylolabs.com)

## Quickstart for humans

These steps are for Ubuntu or Debian on x86-64. They install the runner and TT-NN with [uv](https://docs.astral.sh/uv/), download Qwen3-0.6B (0.9 GB) and check its first layer on the CPU, so you can do this before you have a card:

```sh
sudo apt install -y curl git libatomic1 libmpc3 xz-utils
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git clone --branch v0.2.1 --depth 1 https://github.com/XylolabsInc/tensix-runner.git
cd tensix-runner
./scripts/install.sh
source .venv/bin/activate
tensix-runner download Qwen3-0.6B-Tenstorrent-Tensix --variant bfp4-packed
tensix-runner check exports/Qwen3-0.6B-Tenstorrent-Tensix/bfp4-packed --host --layers 0
```

```text
bfp4-packed: 8 of 8 matrices exact (torch's grid check) in 3 s
```

That means the 8 weight matrices of the first layer are exactly in the chip's BFP format.

With a Blackhole or Wormhole card, install Tenstorrent's driver and firmware with [tt-installer](https://github.com/tenstorrent/tt-installer), then ask the model something:

```sh
tensix-runner info
tensix-runner run exports/Qwen3-0.6B-Tenstorrent-Tensix/bfp4-packed "What causes tides?"
```

`chat` and `bench` take the same folder. Without a card, `./scripts/install.sh --ttsim bh` adds Tenstorrent's Blackhole simulator (`wh` for Wormhole); run `source scripts/ttsim.sh bh` before you use it. It is slow: loading this model alone takes about a minute. [docs/usage.md](docs/usage.md) has every option, and [docs/models.md](docs/models.md) says which models run on which chips.

## Quickstart for agents

Start Claude Code, Codex or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/tensix-runner for me.
Read README.md, AGENTS.md and docs/agent-quickstart.md there first, then follow
docs/agent-quickstart.md. Show me the real output of the smoke test. It should end with:
bfp4-packed: 8 of 8 matrices exact (torch's grid check)
Ask me before you use sudo, install a driver or open a card.
```

[docs/agent-quickstart.md](docs/agent-quickstart.md) has the host checks, install steps with fixed versions and fixes for common errors.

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
