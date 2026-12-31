<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Usage and command reference

## Get an export

```sh
tensix-runner download Qwen3-4B-Tenstorrent-Tensix --variant bfp4-mlp-packed
tensix-runner download NAME --repo ORG/NAME --dir DIR
```

A Hugging Face repo holds one export at its root or one per format in subfolders such as `bfp4-packed/` and `bfp8-packed/`; `--variant` picks a subfolder. Root exports land in `exports/<repo name>` (or `--dir`), and subfolder exports land under that directory. `scripts/download.sh` takes the same flags (`PYTHON` selects the interpreter, default `.venv/bin/python`).

An export's `quant4.json` names each projection's format and, in `lm_head_tensor`, the LM head tensor. Without `lm_head_tensor`, the head defaults to `lm_head.weight`, or the embedding when `config.json` sets `tie_word_embeddings` (top level or in `text_config`).

## Run, chat, and bench

```sh
tensix-runner run exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed "What is the capital of France?"
tensix-runner run exports/Qwen3.5-4B-Tenstorrent-Tensix/bfp4-packed "Describe this image." --image photo.png
tensix-runner run exports/gemma-4-E2B-it-Tenstorrent-Tensix/bfp4-mlp-packed "Transcribe this clip." --audio clip.wav
tensix-runner chat exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed --system "You are concise."
tensix-runner bench exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed --pp 512 --tg 128 --depth 0
```

- `run` and `chat` apply the checkpoint's chat template (`--think` enables thinking when present) and decode greedily until a stop token. Without `--max-new`, the limit is 2,048 tokens, or 8,192 when the chat template opens a thinking block, capped at the context left after the prompt (`--max-seq`, default 2,048, still sizes the KV cache so longer thinking answers need a larger `--max-seq`). One line is printed when an answer stops at the limit. `run --raw` skips the template while prepending a BOS token if the template or tokenizer expects one. `--max-seq` must be a multiple of 32.
- `--image` runs the vision encoder on device for Qwen3-VL, Qwen3.5, Qwen3.6, Qwen4 MoE, and Gemma 4 exports with vision weights. `--audio` runs the log-mel frontend and Conformer encoder on device for Gemma 4 exports with audio weights and combines with `--image`.
- `bench` times prefill (`pp`) and decode (`tg`) in `llama-bench` terms, with three passages of English prose in turn. It prints the median and the range of the runs, and labels each run as traced or eager. `--text FILE` takes your own text; the text changes the prompt speed of mixture-of-experts models. Each `--pp` and `--depth` must fit within the prompt tokens, and both `--pp` and `--depth` (at least 1) plus `--tg` must fit `--max-seq`.
- Traced decode is on by default in `run`, `chat`, `bench`, `serve`, `transcribe`, `speak`, `act`, `forecast`, `batch_bench`, and the `strata` runners wherever the family and chip count support it. Pass `--no-trace` to run eager, or `--trace` to require trace and fail if the export or setup cannot trace. Without either switch, a family that cannot trace (or a slow-dispatch / `ttsim` run) runs eager and prints one line on stderr. The trace region is reserved when the device opens: 64 MiB by default, 96 MiB for [dense four-chip decode](dense-tp4.md), and 256 MiB for Kolibri-1.1 (Bienenelfe-1.1). GPT-OSS and Inkling-2 have a 256 MiB minimum. If a model runs out of DRAM beside the trace region, the error tells you to retry with `--no-trace`.
- TT-Metal and TT-NN info and warning logs are hidden by default (errors still show) unless `--verbose` is given or `TT_METAL_LOGGER_LEVEL` or `TT_LOGGER_LEVEL` is set. Python warnings are left alone.
- When the first device program build takes longer than five seconds on hardware, the CLI prints `Compiling kernels, only on the first run` once on stderr.
- `python -m tensix_runner.serve_worker` starts a stdin/stdout protocol 1 worker ([worker protocol](worker-protocol.md)).

## Embed text

```sh
tensix-runner embed EXPORT "hello" "한글 문장입니다."
tensix-runner embed EXPORT "hello" --dimensions 256 --max-seq 512 --truncate
```

Takes a Qwen3 text embedding export with `embedding.json` at its root, accepts 1 to 64 texts (use `--` before texts starting with `-`), and prints a JSON array of normalized FP32 vectors in input order. Defaults are device 0, a 4,096-token limit (capped by model context), native output dimensions, and error on overlong inputs. `--truncate` trims from the right while keeping special tokens; `--dimensions` slices and re-normalizes on device. Ctrl-C exits with status 130.

## Generate an image

```sh
tensix-runner image EXPORT_DIR "a red cube on a table" --out cube.png --size 256x256 --steps 9 --seed 42
```

Runs a Z-Image-Turbo bundle ([export schema](zimage-export.md)) or Ming-Image bundle ([export schema](ming-image-export.md)). `--size` must be one of the bundle's supported shapes (default `1024x1024`), `--steps` is 2 to 100 (default 9), and `--guidance` must be 0. Without `--seed`, a random 32-bit unsigned seed is chosen. The worker exposes the same path via `image_generate` ([worker protocol](worker-protocol.md)).

At `256x256`, Z-Image-Turbo runs on Blackhole silicon. At `1024x1024`, the VAE matches its reference at every stage while the image on a held-out prompt reaches 24.8 dB PSNR to BF16 (below that prompt's 27.7 dB bar and 0.5 dB under the 28.2 dB the same BFP8 weights reach on host); the gap comes from the DiT latent.

## Remove a background

```sh
tensix-runner remove-background EXPORT_DIR photo.jpg --out cutout.png --mask mask.png
```

Runs a packed BEN3 export on one Blackhole chip and writes the picture with a transparent background. The network sees the picture resized to 1024x1024; the mask is resized back to the picture's size. BEN3 predicts three masks and ranks them: the best one is used unless `--hypothesis 0`, `1` or `2` names another. `--runs N` times N more passes over the same picture, and `--trace` replays recorded commands for them.

## Kernels and decode matmul programs

```sh
tensix-runner run exports/gemma-4-E2B-it-Tenstorrent-Tensix/bfp4-mlp-packed "Hello" --kernels ../tensix-kernels
export TENSIX_KERNELS=../tensix-kernels   # applies to pcc, run, chat, and bench
```

With a [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels) checkout, matrices run through its dense reader and the LM head runs on device (`--topk-swar` enables the SWAR row pre-filter where supported; `--trace` does not take the kernels head). Qwen4 MoE also picks up `mhc`, `ple`, `moe.router_fused`, and sigmoid `gated_delta` kernels when present.

For stock decode matmuls that narrow or moderately widen the row (attention output, MLP down), `TENSIX_DECODE_PROGRAM` controls the 1D multicast program over 32 to 48 cores:

| Value | K blocks | Output | Qwen3-4B tg128 on Blackhole p300c (`bfp4-packed` / `bfp8-packed`, tok/s) |
|---|---|---|---|
| `exact` (default on Blackhole) | 2 tiles, matching TT-NN | bit-for-bit TT-NN | 44.8 / 42.2 |
| `fast` | up to 8 tiles | different rounding order | 56.2 / 49.2 |
| `off` (default elsewhere) | TT-NN's program | TT-NN's | 38.8 / 38.4 |

## Nemotron 3 Nano Mamba-2 prefill

Prompts run through Mamba-2 in chunks by default, with a tensix-kernels checkout that includes `mamba2_scan`.
Set `TENSIX_MAMBA_CHUNK_PREFILL=0` for the recurrent path, which an older checkout also uses.
The chunked path applies to `bfp8-packed` and `bfp4-packed` Nemotron-3-Nano-4B, and to `bfp4-packed`
Nemotron-3-Nano-30B-A3B, with all layers loaded on one Blackhole chip.

```sh
tensix-runner run "$NEMOTRON_EXPORT" "Hello" --kernels ../tensix-kernels
```

Prompts shorter than 32 rows use the recurrent path. At 32 rows there is a full
tile and the recurrent convolution would already need a second block. The runner
checks both programs and live device memory before starting an eligible prompt.
If capacity is insufficient, it releases the extra buffers before using the
recurrent path for the whole prompt. The final block follows the prompt's selected path.
A dispatch error invalidates the sequence
and its decode trace. Decode uses the recurrent entry point. The Python logger
reports the selected path at INFO level when the option applies.

The 4B export uses 256-row prompt blocks and FP32 scan outputs. The 30B-A3B export uses 128-row prompt blocks and BF16 scan outputs. Both use up to 64 rows per internal scan chunk and retain FP32 SSM state.

## Multi-chip (two and four chips)

```sh
D=$(python -c 'import pathlib, ttnn; print(pathlib.Path(ttnn.__file__).parent)')/tt_metal/fabric/mesh_graph_descriptors
TT_VISIBLE_DEVICES=2,3 TT_MESH_GRAPH_DESC_PATH=$D/p300_mesh_graph_descriptor.textproto \
  tensix-runner bench exports/gemma-4-31B-Tenstorrent-Tensix/bfp8-packed --chips 2 --trace
```

Two chips (`--chips 2`) opens two visible chips on one p300c board as a 1 x 2 mesh over 1D fabric. Matrices split output columns across chips in whole tiles (preserving exact BFP block packing), products all-gather over Ethernet, and embeddings, norms, attention, KV cache, and sampling replicate. Matrices whose width does not split in whole tiles stay whole on both chips. MoE expert weights stay replicated.

Four chips (`--chips 4`, experimental) takes four visible devices and opens them as a 1 x 4 mesh. Without `TT_MESH_GRAPH_DESC_PATH`, the runner uses its bundled `mesh/p300_x2_1x4.textproto` for two p300c cards. It declares a line. `p300_x2_mesh_graph_descriptor.textproto` declares 2 x 2 chips, so the 1 x 4 mesh closes to a ring. Output widths divisible by 128 split four ways; other widths and KV cache stay replicated. Check greedy tokens before benchmarking a new placement. See [dense four-chip decode](dense-tp4.md) for supported exports and `--kernels` usage.

On four Blackhole chips, GPT-OSS-20B uses native all-gather and Moreh sum for eligible grouped MoE prompt rows. Set `TENSIX_085_MOE_NATIVE_GATHER=0` to use broadcast and concat, or `TENSIX_085_MOE_MOREH_SUM=0` to use TT-NN sum. Set both to `0` to use the composite all-reduce.

## Four-chip Strata runners

`tensix_runner.strata` runs 4-chip Blackhole `TP4+EP4`, `TP2+PP2`, and `PP4` Strata stores using the `strata` kernels in [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels):

| Runner | Model | Modes |
|---|---|---|
| `python -m tensix_runner.strata.qwen38_runner` | Qwen3.8-Flash-Next (48 layers, 185B) | `tp4ep4`, `tp2pp2`, `pp4` |
| `python -m tensix_runner.strata.ling32_runner` | Ling-3.2-air (42 layers, 100B+) | `tp4ep4`, `tp2pp2`, `pp4` |
| `python -m tensix_runner.strata.glm53_runner` | GLM-5.3-Flash (45 layers, 320B) | `tp4ep4`, `tp2pp2`, `pp4` |

Set `TENSIX_KERNELS` and pass `--store DIR`, `--cache-dir DIR`, `--mgd FILE`, `--fabric FABRIC_1D_RING`, and `--out-json FILE` (or env vars `TENSIX_STRATA_STORE`, `TENSIX_STRATA_CACHE`, `TENSIX_1X4_MGD`, `TENSIX_STRATA_RESULTS`). Traced decode is on by default (`--no-trace` runs eager; `--verbose` shows TT-Metal and TT-NN info and warning logs). Companion packers: `pack_qwen38_full`, `transcode_ling32_strata`, `pack_glm53_mckp`, `prepack_bfp4_bh_ep4` (optional `--gu-ps`), and `prepack_glm53_bh_ep4`.

## Compare with transformers (`pcc`) and check exports

```sh
tensix-runner pcc exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed --layers 0,17,35 --prefill 32 --decode 2
tensix-runner pcc exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed --greedy 8
tensix-runner pcc exports/gemma-4-E2B-it-Tenstorrent-Tensix/bfp4-mlp-packed --drift
tensix-runner pcc exports/Qwen3.5-4B-Tenstorrent-Tensix/bfp4-packed --spec 8
```

| Check | Compares |
|---|---|
| `--layers` | each listed layer on transformers' inputs: PCC and max difference |
| `--greedy N` | each step's token as the device decodes transformers' greedy prefix for N steps (ties within one bfloat16 step count equal) |
| `--drift` | every layer's output across one whole-model prefill |
| `--mtp` | Qwen3.5 MTP outputs against reference rows |
| `--spec N` | N tokens with MTP drafting against plain greedy decode |
| `--verify N` | teacher-forced verification against decode steps |

Pick one mode per `pcc` call. `--window 32` sets Gemma 4's sliding window on both sides; `--k` for `--spec` is at least 1 (at most 7 with `--kernels`). Transformers runs in float32 on CPU (~2x the bf16 export size plus activations). If the device host lacks RAM, generate the reference elsewhere:

```sh
tensix-runner pcc EXPORT --greedy 32 --reference ref.pt --reference-only   # any host, no device
tensix-runner pcc EXPORT --greedy 32 --reference ref.pt                    # reads ref.pt on device host
```

The reference embeds a digest of the export (config plus each shard's header and first/last MiB), prompt, step count, and overrides, rejecting mismatches.

Export grid checks:

```sh
tensix-runner check exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed --host     # torch only: every matrix on its grid
tensix-runner check exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed            # through ttnn's packer
tensix-runner check exports/Qwen3-4B-Tenstorrent-Tensix/bfp4-mlp-packed --device   # through device DRAM and back
```

`check` passes when every matrix (including the LM head) round-trips bit-for-bit at its format. Only `--host` covers bf16 matrices; `--layers 0,1` filters layers only. Exports packed by `tensix_bfp.packed` (`tensix_pack.json` with U8 tile records; a packed Qwen3-0.6B BFP4 export is 58% of its bf16-grid size) load for every family except `inkling2_loop`, Cohere Transcribe, and Kandinsky-ImageSR. Each record is hash-matched and decoded band-by-band (`-0.0` loads as `+0.0`); Chronos-3's `pcc` reference refuses packed exports.

## GR00T action chunks

For N1, N1.5 and N1.6, `act` reads a single preprocessed observation from a safetensors file.
Pass the embodiment ID that matches your state and action coordinates.

```sh
tensix-runner check "$EXPORT" --device
tensix-runner act "$EXPORT" observation.safetensors actions.safetensors --eid 1
```

Supply `state`, `init_noise`, `input_ids` and `pixel_values`. To replay the action head,
replace the last two inputs with `backbone_features`. The output key is `actions`.

| Model | State | Noise and actions | Default token count | Image tokens | Backbone width |
| --- | --- | --- | ---: | ---: | ---: |
| GR00T-N1.6-3B | 1 × 1 × 128 | 1 × 50 × 128 | 96 | 64 | 2048 |
| GR00T-N1.5-3B | 1 × 1 × 64 | 1 × 16 × 32 | 288 | 256 | 2048 |
| GR00T-N1-2B | 1 × 1 × 64 | 1 × 16 × 32 | 96 | 64 | 1536 |

Use a 16 × 16 grid of normalized RGB patches in raster order for `pixel_values`, with
shape `[1, 256, 588]`. Flatten each 14 × 14 patch in HWC order for N1.6 and CHW order for
N1.5 and N1. The default sequence has 16 text tokens on each side of the image tokens.
For a different prompt, include a binary `image_token_mask` with one entry per token and
a 1 at each image position. Use valid vocabulary IDs even at image positions.
Stored features have shape `[1, tokens, backbone_width]`.

The original BFP8 exports group values along input channels. The loader preserves these
values in BF16 when transposing for TT-NN. BFP4 exports use native BFP4 packing.

## Command options

All commands accept `-h` and `--verbose`. `EXPORT` is an export directory; `NAME` identifies a download.

Traced decode is on by default where supported (`--no-trace` turns it off; `--trace` requires it). The CLI trace region defaults to 64 MiB, 96 MiB for enabled dense four-chip decode, or 256 MiB for Kolibri-1.1 (Bienenelfe-1.1). GPT-OSS and Inkling-2 have a 256 MiB minimum.

| Command | Options and defaults |
|---|---|
| `download NAME` | `--repo ORG/NAME` (default `Xylolabs/NAME`), `--dir DIR` (default `exports/<repo name>`), `--variant FOLDER` |
| `info` | `--device-id 0` |
| `check EXPORT` | `--host` or `--device` (default: packer only), `--layers` (comma-separated, default all), `--device-id 0` |
| `pcc EXPORT` | `--layers`, `--prefill 32` (multiple of 32 for layers/drift), `--decode 2`, `--greedy 0`, `--mtp`, `--drift`, `--spec 0`, `--k 2`, `--verify 0`, `--window 0`, `--bar 0.99`, `--reference FILE`, `--reference-only`, `--device-id 0`, `--chips 1`, `--kernels PATH` (`TENSIX_KERNELS`), `--bfp4-lofi`, `--head-lofi`, `--topk-swar`, `--passes N` |
| `run EXPORT PROMPT` | `--image FILE`, `--raw`, `--think`, `--trace`/`--no-trace` (traced by default), `--max-new N` (default 2,048, or 8,192 for thinking templates, capped by `--max-seq`), `--max-seq 2048`, `--trace-mb MIB`, `--device-id 0`, `--chips 1`, `--kernels PATH`, `--bfp4-lofi`, `--head-lofi`, `--topk-swar`, `--passes N` |
| `chat EXPORT` | `--system TEXT`, `--think`, `--trace`/`--no-trace` (traced by default), `--max-new N` (default 2,048, or 8,192 for thinking templates, capped by `--max-seq`), `--max-seq 2048`, `--trace-mb MIB`, `--device-id 0`, `--chips 1`, `--kernels PATH`, `--bfp4-lofi`, `--head-lofi`, `--topk-swar`, `--passes N` |
| `bench EXPORT` | `--pp 512`, `--tg 128`, `--depth 0`, `--repeat 3`, `--text FILE`, `--max-seq 4096`, `--trace`/`--no-trace` (traced by default), `--trace-mb MIB`, `--device-id 0`, `--chips 1`, `--kernels PATH`, `--bfp4-lofi`, `--head-lofi`, `--topk-swar`, `--passes N` |
| `serve EXPORT` | `--max-seq 2048`, `--trace`/`--no-trace` (traced by default when supported), `--trace-mb MIB`, `--device-id 0`, `--chips 1` (1 or 4), `--kernels PATH`. Uses the [framed worker protocol](worker-protocol.md). |
| `act EXPORT OBSERVATION OUTPUT` | `--eid 0`, `--profile safe\|lofi\|turbo` (default `safe`), `--trace`/`--no-trace` (traced by default on N1.7; eager on Eagle), `--trace-mb 64`, `--device-id 0` |
| `forecast EXPORT --input FILE.csv --horizon H` | `--trace`/`--no-trace` (eager by default; `--trace` fails), `--device-id 0` (CSV with `value` and optional `series_id`) |
| `embed EXPORT TEXT...` | `--device-id 0`, `--max-seq 4096`, `--dimensions N`, `--truncate` |
| `transcribe EXPORT FILE.wav` | `--language CODE` (Whisper, Cohere Transcribe 2.0), `--trace`/`--no-trace` (traced by default on 1-chip Whisper; eager on Parakeet TDT, Granite Speech and Cohere Transcribe 2.0), `--trace-mb 64`, `--device-id 0`; Granite Speech adds `--prompt`, `--max-new 200`, `--do-sample`, `--temperature`, `--top-k`, `--seed` |
| `speak EXPORT TEXT --out FILE.wav` | `--speaker NAME` (default `Ryan`), `--language NAME`, `--instruct TEXT`, `--ref-audio FILE.wav` with `--ref-text TEXT`, `--greedy` or `--seed N`, `--trace`/`--no-trace` (traced by default on 1 chip), `--trace-mb 64`, `--device-id 0` |
| `remove-background EXPORT PICTURE --out FILE.png` | `--mask FILE.png`, `--hypothesis 0\|1\|2`, `--runs N`, `--trace`, `--device-id 0` |
| `minimax-h3-image EXPORT` | `--taps FILE` or `--prompt TEXT --text-encoder DIR`, `--vae DIR`, `--out FILE.png`, `--out-latent FILE.safetensors`, `--width 1024`, `--height 1024`, `--steps 6`, `--seed 42`, `--backend device\|torch`, `--dry-run`, `--budget`, `--device-id 0` |

For `pcc`, `--greedy`, `--spec`, and `--window` are nonnegative; `--verify` is 0 or 2..32 (2..8 with kernels); `--mtp` needs `--prefill` 2..32 (2..8 with kernels). For `bench`, `--pp`, `--tg`, and `--repeat` are positive, `--depth` is nonnegative, and `--pp`/`--depth` take comma-separated lists.
