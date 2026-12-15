<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">tensix-runner</h1>

<p align="center"><b>BFP4 and BFP8 LLMs on Tenstorrent chips through stock ttnn</b></p>

<p align="center">
  <img alt="One chip: supported" src="https://img.shields.io/badge/one%20chip-supported-41B9B9">
  <img alt="Two chips: tensor parallel" src="https://img.shields.io/badge/two%20chips-tensor%20parallel-41B9B9">
  <img alt="Four chips: experimental" src="https://img.shields.io/badge/four%20chips-experimental-lightgrey">
  <img alt="ttsim: supported" src="https://img.shields.io/badge/ttsim-supported-41B9B9">
  <br>
  <img alt="Tenstorrent Wormhole / Blackhole" src="https://img.shields.io/badge/Tenstorrent-Wormhole%20%2F%20Blackhole-6C3BAA">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white">
  <img alt="PyTorch 2.6+" src="https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&amp;logoColor=white">
  <img alt="ttnn 0.83.0" src="https://img.shields.io/badge/ttnn-0.83.0-6C3BAA">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555">
</p>

[Hugging Face](https://huggingface.co/Xylolabs)

tensix-runner runs Xylolabs' Hugging Face exports of LLMs on a Tenstorrent Wormhole or Blackhole chip, through the
public ttnn API of [tt-metal](https://github.com/tenstorrent/tt-metal) v0.83.0. The exports are quantized with GPTQ to
TT-NN's block floating point formats `ttnn.bfloat4_b` (BFP4) and `ttnn.bfloat8_b` (BFP8) by
[tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq). The embedding lookup, the LM head and its argmax,
and the drafter of models with multi-token prediction run on the device; the host tokenizes and schedules.

## Models

| Family | Export | Chips | Run on ttsim |
|---|---|---|---|
| Qwen3 | Qwen3-0.6B | Blackhole, Wormhole | full model |
| Qwen3 | Qwen3-1.7B | Blackhole, Wormhole | full model |
| Qwen3 | Qwen3-4B | Blackhole, Wormhole | full model |
| Qwen3 | Qwen3-8B | Blackhole, Wormhole | layers |
| Qwen3 | Qwen3-14B | Blackhole, Wormhole | layers on Blackhole, layers (0, 39) on Wormhole |
| Qwen3 | Qwen3-32B | Blackhole | layers |
| Qwen3-VL (text and image prompts) | Qwen3-VL-4B-Instruct (BFP4) | Blackhole | layers |
| Qwen3-VL (text and image prompts) | Qwen3-VL-8B-Instruct (BFP4) | Blackhole | layers |
| Qwen3.5 (text, image prompts, MTP drafting) | Qwen3.5-0.8B | Blackhole | full model |
| Qwen3.5 (text, image prompts, MTP drafting) | Qwen3.5-2B | Blackhole | full model |
| Qwen3.5 (text, image prompts, MTP drafting) | Qwen3.5-4B | Blackhole | full model |
| Qwen3.5 (text, image prompts, MTP drafting) | Qwen3.5-9B | Blackhole | layers |
| Qwen3.5 (text, image prompts, MTP drafting) | Qwen3.5-27B | Blackhole | layers |
| Qwen3.5 MoE (text and image prompts) | Qwen3.6-35B-A3B (BFP4) | Blackhole | layers (0, 3) with `--kernels` |
| Gemma 4 (text, image and audio prompts) | gemma-4-E2B | Blackhole, Wormhole | full model |
| Gemma 4 (text, image and audio prompts) | gemma-4-E4B | Blackhole, Wormhole | full model on Blackhole, layers on Wormhole |
| Gemma 4 | gemma-4-12B | Blackhole, Wormhole | layers |
| Gemma 4 (text and image prompts) | gemma-4-31B (BFP4) | Blackhole | layers (0, 5) with stock TT-NN |
| Gemma 4 (text and image prompts) | gemma-4-26B-A4B (BFP4) | Blackhole | layers (0, 5) with stock TT-NN |
| Llama | Llama-3.1-8B-Instruct | Blackhole, Wormhole | layers |
| Llama | Nanbeige4.3-33B (BFP4) | Blackhole | layers (0, 51) |
| Nanbeige (looped Llama) | Nanbeige4.3-3B (BFP4, BFP8) | Blackhole | full model (traced, `--kernels`) |
| Mistral | Mistral-7B-Instruct-v0.3 | Blackhole, Wormhole | layers |
| Phi-4 | Phi-4-mini-instruct (BFP4) | Blackhole | layers (0, 31) with `--max-seq 4128` |
| Qwen2.5 | Qwen2.5-7B-Instruct | Blackhole | layers |
| GLM-4.7-Flash | GLM-4.7-Flash (BFP4) | Blackhole | layers |
| MiniCPM5 MoE | MiniCPM5-15B-A2.5B (BFP8; BFP4 experts run on layers 0 and 1) | Blackhole, Wormhole | full model on Blackhole, layers (0, 1) on Wormhole |
| Granite | granite-3.3-8b-instruct (BFP8) | Blackhole | layers |
| Ministral 3 | Ministral-3-14B-Instruct-2512 (text BFP4) | Blackhole | layers (0, 39) |
| gpt-oss | gpt-oss-20b (BFP4) | Blackhole | layers (0, 1) |
| Nemotron-H | NVIDIA-Nemotron-3-Nano-30B-A3B (BFP4) | Blackhole | layers |
| Nemotron-H | NVIDIA-Nemotron-3-Nano-4B (BFP8) | Blackhole, Wormhole | full model on Blackhole, layers on Wormhole |
| Maxwell MoE | Maxwell-V1-Flash (BFP4 experts) | Blackhole | full model: greedy 8 equal on a Blackhole chip; context up to 2048 |
| Hunyuan dense | Hy-MT3-7B (BFP4) | Blackhole | layers |
| Chronos-3 | chronos-3-tiny (BFP4) | Blackhole | layers |
| Chronos-3 | chronos-3-tiny (BFP8) | Blackhole | layers |
| Chronos-3 | chronos-3-mini (BFP4) | Blackhole | layers |
| Chronos-3 | chronos-3-small (BFP4) | Blackhole | layers |
| Chronos-3 | chronos-3-base (BFP4) | Blackhole | layers |
| Chronos-3 | chronos-3-large (BFP4) | Blackhole | layers |
| Whisper | whisper-large-v3 (BFP4) | Blackhole | full model (transcription) |
| Whisper | whisper-large-v3-turbo (BFP4) | Blackhole | layers |
| Granite Speech | granite-speech-4.1-2b (BFP8) | Blackhole, Wormhole | full model (transcription) on Blackhole, layers on Wormhole |
| Cohere Transcribe 2.0 | Cohere-Transcribe-2.0 / 2.0-Nano (BFP8) | Blackhole | tiny end-to-end |
| Parakeet TDT | parakeet-tdt-0.6b-v3 (FP32, RNE9 matrices) | Blackhole, Wormhole | full model (transcription) on Blackhole, layers on Wormhole |
| GR00T | GR00T-N1.7 / N1.6 / N1.5 / N1-2B (BFP8, BFP4) | Blackhole | tiny end-to-end |
| Kandinsky ImageSR 2.0 | Kandinsky-ImageSR-2.0 (BFP8, BFP4) | Blackhole | tiny end-to-end |
| LemonDecider | LemonDecider-4B-preview (BFP8, BFP4) | Blackhole | tiny end-to-end |
| Qwen3-TTS | Qwen3-TTS-12Hz-0.6B-CustomVoice (BFP4) | Blackhole | full model (speech) |
| Qwen3-TTS | Qwen3-TTS-12Hz-0.6B-CustomVoice (BFP8) | Blackhole | layers |
| LFM3 | LFM3-1.7B (BFP8) | Blackhole, Wormhole | full model on Blackhole, layers on Wormhole |
| LFM3 | LFM3-Omni-2B text decoder (BFP8) | Blackhole, Wormhole | full model on Blackhole, layers on Wormhole |
| Granite Embedding Vision (`embed`: texts, images, `--multi-vector`) | granite-embedding-748m-vision-r2 (BFP8) | Blackhole | full model for texts; images with 4 of 27 vision layers (on Wormhole ttsim one token of a 208-token document drifts in text layers 10-21, PCC 0.964; unexplained) |
| Z-Image-Turbo (`image`, worker `image_generate`) | Z-Image-Turbo (BFP8) | Blackhole | full pipeline at 256x256 with 2 steps: latent PCC 0.9997 and RGB PSNR 43.4 dB against the CPU reference; on a reduced bundle the worker and `image` give identical pixels; on silicon 256x256 runs, and at 1024x1024 the VAE matches its reference at every stage while the image has a PSNR of 24.8 dB to BF16, below this case's 27.7 dB bar (0.5 dB under the 28.2 dB the same BFP8 weights reach on the host), a gap that comes from the DiT latent |
| GigaChat4 | GigaChat4-37B-A4B (BFP4 routed experts) | Blackhole | full model: greedy 8 equal on 5 of 8 prompts, the other 3 split at ties |
| GLM-4.6V | GLM-4.6V-Flash text decoder (BFP8, BFP4) | Blackhole | full model (BFP8) |
| Ming-Image (text-to-image, `tensix-runner image`) | Ming-Image-0.2-Design (BFP8) | Blackhole, Wormhole | layers; staged end-to-end on a reduced copy on Blackhole (RGBA PSNR 49.7 dB against the reference); on Blackhole silicon 256x256 reaches RGBA PSNR 36.6 dB against the CPU reference; larger sizes share Z-Image's VAE, which matches its reference at every stage at 1024x1024 |

**Experimental.** GigaChat4-37B-A4B and its base share the `gigachat4` loader for BFP8 and mixed BFP4 exports, with greedy decoding and device sampling (`--temperature` or `--do-sample`; the worker's `temperature` or `do_sample`).
A folder that does not fit one chip's DRAM runs with layer streaming in the default eager path,
which is slow because streamed layers are uploaded each step.
The all-BFP8 export is a control for selected layers or devices with more DRAM. On Blackhole ttsim the mixed BFP4 export's full-model greedy 8 equals transformers on 5 of 8 prompts; prompts 1 and 3 split at near-ties one bf16 step apart, and prompt 7 at an exact tie in the reference. The checkpoint is under the Noncommercial License 1.0, so its exports are for noncommercial use only.

For GigaChat4, `pcc --prompt-ids @ids.json` takes a JSON array of token IDs. With `--layers`, add `--attention-keys` to compare the last prefill query and each decode query on the selected MLA layers. For example, an array of 2,049 IDs with `--layers 3 --prefill 2048 --decode 1 --attention-keys` crosses the first sparse-attention boundary. Add `--free-running` to a `--greedy` check to let each model use its own generated prefix.

GLM-4.6V-Flash text support is experimental. It accepts BFP4 and BFP8 exports and decodes greedily by
default; `--temperature` or `--do-sample` samples on the device with `--top-k` from 1 to 32. On
Blackhole ttsim the BFP8 export's full-model greedy 8 equals transformers; Wormhole has not run yet.

## Results on a TT-QuietBox 2 (Blackhole)

| Model | Folder | Chips | Prefill pp512 (tok/s) | Decode tg128 (tok/s) | Decode power (W) |
|---|---|---:|---:|---:|---:|
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-Tenstorrent-Tensix) | `bfp4-mlp-packed` | 1 | 7,197 | 44.9 | 64.3 |
| [Llama-3.1-8B](https://huggingface.co/Xylolabs/Llama-3.1-8B-Tenstorrent-Tensix) | `bfp8-packed` | 1 | 4,662 | 32.0 | 71.9 |
| [Qwen3.5-9B](https://huggingface.co/Xylolabs/Qwen3.5-9B-Tenstorrent-Tensix) | `bfp4-packed` | 1 | 3,267 | 20.3 | 52.0 |
| [gemma-4-12B](https://huggingface.co/Xylolabs/gemma-4-12B-Tenstorrent-Tensix) | `bfp4-packed` | 1 | 2,675 | 18.5 | 61.3 |
| [gemma-4-26B-A4B](https://huggingface.co/Xylolabs/gemma-4-26B-A4B-Tenstorrent-Tensix) | `bfp4-packed` with `--kernels` | 1 | 1,719 | 19.0 | 45.6 |
| [gemma-4-31B](https://huggingface.co/Xylolabs/gemma-4-31B-Tenstorrent-Tensix) | `bfp8` | 2 (tensor parallel) | 1,232 | 12.2 | 128.7 |

All rows use batch 1, plain decode (no MTP), and the default exact decode program. Decode is traced for Qwen3-4B
(`bfp4-mlp-packed`), Llama-3.1-8B (`bfp8-packed`), gemma-4-12B (`bfp4-packed`), gemma-4-31B (`bfp8`). Decode is eager
for Qwen3.5-9B (`bfp4-packed`), gemma-4-26B-A4B (`bfp4-packed`). The throughput is the mean of 3 runs of
`tensix-runner bench FOLDER --pp 512 --tg 128 --depth 0,4096 --max-seq 4224 --repeat 3`, with `--trace` on the traced
rows, `--kernels` on gemma-4-26B-A4B and `--chips 2` on gemma-4-31B. "Decode power" is the mean chip power over a
separate 512-token decode run, summed over the chips for multi-chip rows. For each row, all 32 greedy tokens agree with
transformers on the same weights, counting ties where the two top logits are within one bfloat16 step. Runner commits
[f46e7e1](https://github.com/XylolabsInc/tensix-runner/tree/f46e7e1c998196e3cef4bb003921c764799c7c52),
[5fd3503](https://github.com/XylolabsInc/tensix-runner/tree/5fd350392f5354d3226a7308a6cccb6106af653b). Software versions
are TT-NN 0.83.0, KMD 2.12.0, firmware 19.15.0. Compute grid 11 × 10. Firmware power limit 125 W a chip.

## Install

Linux x86_64 with Python 3.12.

```
git clone https://github.com/XylolabsInc/tensix-runner.git && cd tensix-runner
scripts/install.sh                 # .venv with tensix-runner, ttnn 0.83.0, torch (CPU), transformers, pytest and SFPI 7.96.0
source .venv/bin/activate
```

`install.sh` uses [uv](https://docs.astral.sh/uv/) when it is installed, and otherwise `python3.12 -m venv` (on
Debian and Ubuntu, install `python3.12-venv`). `--venv DIR` selects another environment directory. A card also needs
Tenstorrent's driver and firmware ([tt-installer](https://github.com/tenstorrent/tt-installer)).

Without a card, use [ttsim](https://github.com/tenstorrent/ttsim), Tenstorrent's simulator:

```
scripts/install.sh --ttsim bh      # or wh: libttsim and its SoC descriptor under ttsim/<arch>/
source scripts/ttsim.sh bh         # TT_METAL_SIMULATOR, slow dispatch
tensix-runner info                 # e.g. "blackhole (simulated): compute grid ..."
```

`source scripts/ttsim.sh bh|wh [DIR]` uses `ttsim/<arch>` by default.

## Get an export

```
tensix-runner download Qwen3-4B-Tenstorrent-Tensix --variant bfp4   # Xylolabs/Qwen3-4B-Tenstorrent-Tensix, into exports/Qwen3-4B-Tenstorrent-Tensix/bfp4
tensix-runner download NAME --repo ORG/NAME --dir DIR
tensix-runner download NAME --variant bfp4               # one folder of a repo with one export per format
```

A repo holds one export at its root, or one export per format in folders such as `bfp4/` and `bfp8/`; `--variant`
picks a folder. A root export lands in `exports/<repo name>` (or `--dir`), a folder export in its folder under that
directory. `scripts/download.sh` accepts the same arguments; `PYTHON` selects its interpreter (default
`.venv/bin/python`).

An export's `quant4.json` names each projection's format and, in `lm_head_tensor`, the LM head's tensor. Without that
field the head is `lm_head.weight`, or the embedding when `config.json` sets `tie_word_embeddings` (at the top level or
in `text_config`).

## Run

The experimental LFM3-1.7B and LFM3-Omni-2B text paths use eager decode in `run` and `chat`.
LFM3, MiniCPM5 MoE, GigaChat4 and GLM-4.6V sample on the device in `run` and `chat`: a positive `--temperature`
samples with `--top-k` and `--seed`, `--top-p` adds a nucleus cut (not LFM3), and `--do-sample` takes the
export's `generation_config.json` values for the options left out. LFM3 also applies the checkpoint's
repetition penalty.
LFM3 `pcc` requires Transformers 5.25.0 or later and checks both the mixer and the full layer.

```
tensix-runner run exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 "What is the capital of France?"
tensix-runner run exports/Qwen3.5-4B-Tenstorrent-Tensix/bfp4-packed "Describe this image." --image photo.png
tensix-runner run exports/gemma-4-E2B-it-Tenstorrent-Tensix/bfp4-mlp-packed "Transcribe this clip." --audio clip.wav
tensix-runner chat exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 --system "You are concise."
tensix-runner bench exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 --pp 512 --tg 128 --depth 0
```

`run` and `chat` render the checkpoint's chat template (`--think` turns on thinking where the template has it) and
decode greedily. `run --raw` skips the chat template but prepends a BOS token when the template uses one; an export
without a template gets one when its tokenizer adds BOS tokens. `--max-seq` must be a multiple of 32.
`--image` runs the vision encoder on device for Qwen3-VL, Qwen3.5, Qwen3.6, Qwen4 MoE and Gemma 4 exports that carry
vision weights; `--audio` runs the log-mel frontend and Conformer encoder on device for Gemma 4 exports that carry
audio weights (combinable with `--image`).

`bench` times prefill (`pp`) and decode (`tg`) in llama-bench's terms. Each `--pp` and each `--depth` must not exceed
its prompt's tokens, and `--pp`, and `--depth` (at least 1) plus `--tg`, must fit `--max-seq`.

`--trace` on any of the three replays the decode step from a trace. It needs a card, and Qwen3.5 does not take it.

`python -m tensix_runner.serve_worker` starts a worker that serves protocol 1 frames over stdin and stdout
([worker protocol](docs/worker-protocol.md)).

## Embed text

```
tensix-runner embed EXPORT "hello" "한글 문장입니다."
tensix-runner embed EXPORT "hello" --dimensions 256 --max-seq 512 --truncate
```

Use a Qwen3 text embedding export with `embedding.json` in its root. Pass 1 to 64 texts and put `--`
before any text starting with `-`. The command writes one JSON array of normalized FP32 vectors
in input order, followed by a newline. The model sees the text with its tokenizer's normal special
tokens. Supply any instruction as part of the text.

The defaults are device 0, a 4,096-token input limit bounded by the model's context, native output
dimensions, and rejection of overlong texts. `--truncate` trims content from the right while
reserving special tokens. `--dimensions` selects a prefix where the export allows it, and the device
normalizes that prefix. Ctrl-C cancels and exits 130.

## Generate an image

```
tensix-runner image EXPORT_DIR "a red cube on a table" --out cube.png --size 256x256 --steps 9 --seed 42
```

256x256 runs on Blackhole silicon. At 1024x1024 the VAE matches its reference at every stage, and the image of a
held-out prompt has a PSNR of 24.8 dB to BF16, below the 27.7 dB bar for that prompt (0.5 dB under the 28.2 dB the
same BFP8 weights reach on the host); the gap comes from the DiT latent.

Use a Z-Image-Turbo bundle ([export schema](docs/zimage-export.md)). `--size` must be one of the
bundle's supported shapes (default 1024x1024), `--steps` is 2 to 100 (default 9) and `--guidance`
must be 0. Without `--seed` the command draws a random unsigned 32-bit seed. The worker serves the
same bundle through `image_generate` frames ([worker protocol](docs/worker-protocol.md)).

## Kernels (optional)

```
tensix-runner run exports/gemma-4-E2B-it-Tenstorrent-Tensix/bfp4-mlp "Hello" --kernels ../tensix-kernels
export TENSIX_KERNELS=../tensix-kernels      # applies to pcc, run, chat and bench
```

With a [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels) checkout, every matrix runs through its dense
reader and the LM head through its device head (with `--topk-swar` enabling the SWAR row pre-filter when supported).
Qwen4 MoE also picks up the optional `mhc`, `ple`, `moe.router_fused` and sigmoid `gated_delta` kernels when present.
`--trace` does not take the kernels' head.

## Decode matmul programs

Decode rows against matrices that narrow the row (attention output, MLP down) or widen it moderately run as a 1D
multicast over 32 to 48 cores instead of TT-NN's one core per output tile. `TENSIX_DECODE_PROGRAM` picks how:

| Value | K blocks | Output | Qwen3-4B tg128 on a Blackhole p300c chip (tokens/s, `bfp4-packed` / `bfp8-packed`) |
|---|---|---|---|
| `exact` (default on Blackhole) | 2 tiles, as TT-NN's own program | bit for bit TT-NN's | 44.8 / 42.2 |
| `fast` | up to 8 tiles | a different rounding order (see the changelog) | 56.2 / 49.2 |
| `off` (default elsewhere) | TT-NN's program | TT-NN's | 38.8 / 38.4 |

## Two chips

```
D=$(python -c 'import pathlib, ttnn; print(pathlib.Path(ttnn.__file__).parent)')/tt_metal/fabric/mesh_graph_descriptors
TT_VISIBLE_DEVICES=2,3 TT_MESH_GRAPH_DESC_PATH=$D/p300_mesh_graph_descriptor.textproto \
  tensix-runner bench exports/gemma-4-31B-Tenstorrent-Tensix/bfp8 --chips 2 --trace
```

`--chips 2` (on `pcc`, `run`, `chat` and `bench`) opens the two visible chips as one 1 x 2 mesh over a 1D fabric
and runs the model tensor parallel: each matrix keeps half of its output columns on each chip (whole tiles, so
every BFP block is packed exactly as on one chip), every product is gathered back to the full row over the chips'
Ethernet links, and everything else (embedding, norms, attention, KV cache, sampling) is replicated. A matrix whose
output width does not split into whole tiles is kept whole on both chips. Use the two chips of one p300c board with
the p300 mesh graph descriptor. Gemma 4's DRAM plan counts each chip's share.
`--kernels` runs on one chip only, and MoE expert weights are not split yet.

## Four chips (experimental)

Use the same commands with `--chips 4`, four visible devices and a 1 x 4 line
descriptor that fits the live links. Set `TT_MESH_GRAPH_DESC_PATH` before starting
the process. Test the line with an all-gather first. Each chip gets a quarter of
the output columns when the width is divisible by 128. Other widths and the KV
cache stay replicated. Check greedy tokens before benchmarking a new placement.

## Compare with transformers

```
tensix-runner pcc exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 --layers 0,17,35 --prefill 32 --decode 2
tensix-runner pcc exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 --greedy 8
tensix-runner pcc exports/gemma-4-E2B-it-Tenstorrent-Tensix/bfp4-mlp --drift
tensix-runner pcc exports/Qwen3.5-4B-Tenstorrent-Tensix/bfp4 --spec 8
```

| Check | Compares |
|---|---|
| `--layers` | each listed layer on transformers' own inputs: its PCC and largest difference |
| `--greedy N` | every step's token as the device decodes transformers' greedy tokens, for N steps; a difference counts as a tie when transformers' two logits lie within one bfloat16 step |
| `--drift` | every layer's output within one whole-model prefill |
| `--mtp` | Qwen3.5 MTP outputs against reference rows |
| `--spec N` | N tokens generated with MTP drafting against plain greedy generation |
| `--verify N` | teacher-forced verification against decode steps |

FLUNG-8B denoises 128-token blocks, so `--greedy N` checks N denoising steps of its first reply block instead:
transformers runs the export's own model and sampler in float32 for those steps, the device runs the same steps on
the recorded inputs, and each step's argmax at the 128 positions (ties within one bfloat16 step) and logits PCC are
compared. With `--greedy 64` (every step) the block the device's own sampler commits is compared too, and the check
passes when that block is equal and every step's logits PCC reaches `--bar`. The check imports and runs the export's
own Python (FlungModel and generation_flung.py, as transformers' trust_remote_code does): run it only on exports you
trust.

`pcc` takes one of these six. `--window 32` sets Gemma 4's sliding window on both sides. `--k` for `--spec` is at
least 1, and at most 7 with `--kernels`.

transformers runs the export in float32 on the CPU, which needs host memory of about twice the bf16 export size plus
the activations.

For a model whose transformers reference does not fit the device host's memory, write the reference on another host
and read it back on the device host:

```
tensix-runner pcc EXPORT --greedy 32 --reference ref.pt --reference-only   # any host, no device
tensix-runner pcc EXPORT --greedy 32 --reference ref.pt                    # reads ref.pt instead of running transformers
```

The file records a digest of the export (its config, and each shard's header, first and last MiB), the prompt, the
step count and any overrides; a reference made for anything else is refused.

## Check an export

```
tensix-runner check exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 --host     # torch alone: every matrix on its grid
tensix-runner check exports/Qwen3-4B-Tenstorrent-Tensix/bfp4            # through ttnn's packer
tensix-runner check exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 --device   # and through device DRAM and back
```

`check` passes when every matrix, the LM head included, comes back bit for bit after packing at its format. Only
`--host` covers bf16 matrices. `--layers 0,1` limits the layers, not the head.

An export packed by `tensix_bfp.packed` (a `tensix_pack.json` beside the shards, BFP matrices stored as U8 tile records; a packed Qwen3-0.6B BFP4 export is 58 % of the size of its bf16-grid release) loads for every family except inkling2_loop, Cohere Transcribe and Kandinsky-ImageSR, which refuse it: each record is hash-matched and decoded, band by band, to the bf16 grid of the unpacked export (`-0.0` loads as `+0.0`). `pcc` builds its transformers reference from the decoded tensors; Chronos-3's reference refuses a packed export.

## Command options

All commands accept `-h` for help. `EXPORT` is an export directory; `NAME` identifies a download.

| Command | Options and defaults |
|---|---|
| `download NAME` | `--repo ORG/NAME` (default `Xylolabs/NAME`), `--dir DIR` (default `exports/<repo name>`), `--variant FOLDER` (select a folder export) |
| `info` | `--device-id 0` |
| `check EXPORT` | `--host` or `--device` (default: packer only), `--layers` (comma-separated, default all), `--device-id 0` |
| `pcc EXPORT` | `--layers` (default none), `--prefill 32` (positive; multiple of 32 for layers or drift), `--decode 2` (nonnegative), `--greedy 0`, `--mtp` (off), `--drift` (off), `--spec 0`, `--k 2`, `--verify 0`, `--window 0` (no override), `--bar 0.99`, `--reference FILE` (none), `--reference-only`, `--device-id 0`, `--chips 1`, `--kernels PATH` (default `TENSIX_KERNELS`, else off), `--bfp4-lofi`, `--head-lofi`, `--topk-swar`, `--passes N` |
| `run EXPORT PROMPT` | `--image FILE` (one still image for Qwen3-VL), `--raw`, `--think`, `--trace` (all off), `--max-new 256`, `--max-seq 2048`, `--trace-mb 64`, `--device-id 0`, `--chips 1`, `--kernels PATH`, `--bfp4-lofi`, `--head-lofi`, `--topk-swar`, `--passes N` |
| `chat EXPORT` | `--system TEXT` (none), `--think`, `--trace` (off), `--max-new 256`, `--max-seq 2048`, `--trace-mb 64`, `--device-id 0`, `--chips 1`, `--kernels PATH`, `--bfp4-lofi`, `--head-lofi`, `--topk-swar`, `--passes N` |
| `bench EXPORT` | `--pp 512`, `--tg 128`, `--depth 0`, `--repeat 3`, `--max-seq 4096`, `--trace` (off), `--trace-mb 64`, `--device-id 0`, `--chips 1`, `--kernels PATH`, `--bfp4-lofi`, `--head-lofi`, `--topk-swar`, `--passes N` |
| `act EXPORT OBSERVATION OUTPUT` | `--eid 0`, `--profile safe\|lofi\|turbo` (default `safe`), `--trace` (off), `--trace-mb 64`, `--device-id 0`. Runs a GR00T-N1.7-3B observation and writes the action chunk to `OUTPUT`. |
| `forecast EXPORT --input FILE.csv --horizon H` | `--device-id 0`. The CSV has a `value` column and an optional `series_id` column. |
| `embed EXPORT TEXT...` | `--device-id 0`, `--max-seq 4096`, `--dimensions N` (native by default), `--truncate`. |
| `transcribe EXPORT FILE.wav` | `--language CODE` (Whisper only; default: detected for each 30-second window), `--device-id 0`. Prints each window's text in order (Parakeet TDT: one line for the clip). Granite Speech also takes `--prompt TEXT`, `--max-new N` and `--do-sample` with `--temperature`, `--top-k` and `--seed`. |
| `speak EXPORT TEXT --out FILE.wav` | `--speaker NAME` (CustomVoice, default Ryan), `--language NAME` (default automatic), `--instruct TEXT`, `--ref-audio FILE.wav` with `--ref-text TEXT` (Base), `--greedy` or `--seed N`, `--device-id 0` |

For `pcc`, `--greedy`, `--spec` and `--window` are nonnegative. `--verify` is zero or 2 to 32 (2 to 8 with kernels);
`--mtp` requires `--prefill` 2 to 32 (2 to 8 with kernels). For `bench`, `--pp`, `--tg` and `--repeat` are positive,
and `--depth` is nonnegative; `--pp` and `--depth` accept comma-separated values.

## Four-chip Strata runners

`tensix_runner.strata` runs 4-chip Blackhole `TP4+EP4` (and `TP2+PP2` / `PP4`) mixed-precision Strata stores
using the `strata` kernels in [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels):

| Runner | Model | Modes |
|---|---|---|
| `python -m tensix_runner.strata.qwen38_runner` | Qwen3.8-Flash-Next (48 layers, 185B) | `tp4ep4`, `tp2pp2`, `pp4` |
| `python -m tensix_runner.strata.ling32_runner` | Ling-3.2-air (42 layers, 100B+) | `tp4ep4`, `tp2pp2`, `pp4` |
| `python -m tensix_runner.strata.glm53_runner` | GLM-5.3-Flash (45 layers, 320B) | `tp4ep4`, `tp2pp2`, `pp4` |

Set `TENSIX_KERNELS` to your `tensix-kernels` checkout and pass `--store DIR`, `--cache-dir DIR`, `--mgd FILE`,
`--fabric FABRIC_1D_RING`, and `--out-json FILE` (or `TENSIX_STRATA_STORE`, `TENSIX_STRATA_CACHE`,
`TENSIX_1X4_MGD`, `TENSIX_STRATA_RESULTS`). Weight packers live alongside the runners (`pack_qwen38_full`,
`transcode_ling32_strata`, `pack_glm53_mckp`, `prepack_bfp4_bh_ep4` with optional `--gu-ps`, `prepack_glm53_bh_ep4`).

## Tests

```
pytest                               # host tests; the device tests need ttnn and a card or ttsim
TENSIX_RUNNER_EXPORT=exports/Qwen3-4B-Tenstorrent-Tensix/bfp4 TENSIX_RUNNER_LAYERS=all pytest -m export
```

`TENSIX_RUNNER_LAYERS` selects comma-separated layers for the real-export device test, or `all`; the default is the
first and last manifest layers.

## License

Apache 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Files adapted from other projects are listed in
[ORIGINS.md](ORIGINS.md). Each export carries its base model's license.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
