<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Supported models

All model families supported by `tensix-runner` across Blackhole, Wormhole, and `ttsim`.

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
| Qwen3.5 MoE | Qwen-AgentWorld-35B-A3B (BFP4, BFP8) | Blackhole | full model (traced, `--kernels`), BFP8 on two chips |
| Gemma 4 (text, image and audio prompts) | gemma-4-E2B | Blackhole, Wormhole | full model |
| Gemma 4 (text, image and audio prompts) | gemma-4-E4B | Blackhole, Wormhole | full model on Blackhole, layers on Wormhole |
| Gemma 4 | gemma-4-12B | Blackhole, Wormhole | layers |
| Gemma 4 (text and image prompts) | gemma-4-31B (BFP4) | Blackhole | layers (0, 5) with stock TT-NN |
| Gemma 4 (text and image prompts) | gemma-4-26B-A4B (BFP4) | Blackhole | layers (0, 5) with stock TT-NN |
| Llama | Llama-3.1-8B-Instruct | Blackhole, Wormhole | layers |
| Llama | Nanbeige4.3-33B (BFP4) | Blackhole | layers (0, 51) |
| KORMo (text) | KORMo-Web-11B text decoder (BFP8) | Blackhole | layers (0, 1) |
| Nanbeige (looped Llama) | Nanbeige4.3-3B (BFP4, BFP8) | Blackhole | full model (traced, `--kernels`) |
| Mistral | Mistral-7B-Instruct-v0.3 | Blackhole, Wormhole | layers |
| Phi-4 | Phi-4-mini-instruct (BFP4) | Blackhole | layers (0, 31) with `--max-seq 4128` |
| Qwen2.5 | Qwen2.5-7B-Instruct | Blackhole | layers |
| GLM-4.7-Flash | GLM-4.7-Flash (BFP4) | Blackhole | full model on one and two chips, traced (`--kernels`, tensix-kernels v0.5.3) |
| MiniCPM5 MoE | MiniCPM5-15B-A2.5B (BFP8; BFP4 experts run on layers 0 and 1) | Blackhole, Wormhole | full model on Blackhole, layers (0, 1) on Wormhole |
| Granite | granite-3.3-8b-instruct (BFP8) | Blackhole | layers |
| Ministral 3 | Ministral-3-14B-Instruct-2512 (text BFP4) | Blackhole | layers (0, 39) |
| gpt-oss | gpt-oss-20b (BFP4) | Blackhole | layers (0, 1); see note 4 |
| flint | flint (BFP4) | Blackhole, Wormhole | layers (0, 2, 5) on Blackhole, layers (0, 2) on Wormhole |
| Inkling-2 (looped MoE) | Inkling-2-Mini, Tess-4.5-26B-A3B (BFP4 experts) | Blackhole | synthetic eight-layer exports; no run with real weights on a device yet |
| Inkling-2 (looped MoE) | TML-d24-varloop-research (BFP4 experts) | none | host tests only |
| PaddleOCR-VL (text prompts only) | PaddleOCR-VL-1.8 text decoder (BFP4, BFP8) | Blackhole | synthetic two-layer export |
| Granite Docling v2, Granite Vision 5.0 (text prompts only) | text decoders of granite-docling-v2-2b, -500m and granite-vision-5.0-4b (BFP4, BFP8) | Blackhole | synthetic two-layer export |
| Ling-3.0 | Ling-3.0-tiny (BFP4) | Blackhole, Wormhole | full model on Blackhole (greedy 4 equal), layers (0, 1, 3) on Wormhole |
| MobileLLM-R2 | MobileLLM-R2-2.5B (BFP4, BFP8) | Blackhole, Wormhole | full model on Blackhole (greedy 6 equal for BFP4, 3 for BFP8), layers (0, 1) on Wormhole |
| MobileLLM-R2 | MobileLLM-R2-2.5B-base (`bfp4`) | Blackhole | layers (0, 1, 15, 31) |
| Nemotron-H | NVIDIA-Nemotron-3-Nano-30B-A3B (BFP4) | Blackhole | layers |
| Nemotron-H | NVIDIA-Nemotron-3-Nano-4B (BFP8) | Blackhole, Wormhole | full model on Blackhole, layers on Wormhole |
| Nemotron-H | NVIDIA-Nemotron-3.5-Bolt-74B-A9B (BFP8) | Blackhole | full model on four chips, traced (`--kernels`, tensix-kernels v0.5.2) |
| Kolibri-1.1 | Kolibri-1.1 (experts of 24 layers BFP8, of 23 layers BFP4) | Blackhole | full model on two chips, traced (`--kernels`, tensix-kernels v0.5.1) |
| Maxwell MoE | Maxwell-V1-Flash (BFP4 experts) | Blackhole | full model: greedy 8 equal on a Blackhole chip; context up to 2048 |
| Hunyuan dense | Hy-MT3-7B (BFP4) | Blackhole | layers |
| Aion Instruct | Aion-1.0-Instruct-2.3B (BFP4) | Blackhole, Wormhole | layers (0, 2) |
| HY-V3 MoE | Hy-MT3-30B-A3B (`bfp4m-packed`) | Blackhole, Wormhole | layers (0 dense, 1 sparse; routes 34 of 34) |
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
| BEN3 background removal | BEN3 (BFP8) | Blackhole | complete 1024 × 1024 inference on one chip |
| MiniMax-H3-Image (`minimax-h3-image`, experimental) | MiniMax-H3-Image (pruned DiT: BFP8, BFP4-mixed) | Blackhole (budgeted) | host and mock-TTNN parity only (not run on silicon or ttsim yet) |
| LemonDecider | LemonDecider-4B-preview (BFP8, BFP4) | Blackhole | tiny end-to-end |
| Qwen3-TTS | Qwen3-TTS-12Hz-0.6B-CustomVoice (BFP4) | Blackhole | full model (speech) |
| Qwen3-TTS | Qwen3-TTS-12Hz-0.6B-CustomVoice (BFP8) | Blackhole | layers |
| LFM3 | LFM3-1.7B (BFP8) | Blackhole, Wormhole | full model on Blackhole, layers on Wormhole |
| LFM3 | LFM3-Omni-2B text decoder (BFP8) | Blackhole, Wormhole | full model on Blackhole, layers on Wormhole |
| LFM2 | KV1-1.2B (BFP4, BFP8) | Blackhole | layers (0, 2); full model (BFP8): greedy 4 equal |
| Granite Embedding Vision (`embed`: texts, images, `--multi-vector`) | granite-embedding-748m-vision-r2 (BFP8) | Blackhole | full model for texts; images with 4 of 27 vision layers (see note 1) |
| Z-Image-Turbo (`image`, worker `image_generate`) | Z-Image-Turbo (BFP8) | Blackhole | full pipeline at 256x256 with 2 steps; on silicon, 1024x1024 falls below the PSNR bar (see note 2) |
| GigaChat4 | GigaChat4-37B-A4B (BFP4 routed experts) | Blackhole | full model: greedy 8 equal on 5 of 8 prompts, the other 3 split at ties |
| GLM-4.6V | GLM-4.6V-Flash text decoder (BFP8, BFP4) | Blackhole | full model (BFP8) |
| Ming-Image (text-to-image, `tensix-runner image`) | Ming-Image-0.2-Design (BFP8) | Blackhole, Wormhole | layers; staged end-to-end on a reduced copy on Blackhole (see note 3) |

Notes on the table:

1. On Wormhole ttsim, one token of a 208-token document drifts in text layers 10-21 (PCC 0.964). The cause is not known.
2. On ttsim at 256x256 with 2 steps, the latent PCC is 0.9997 and the RGB PSNR is 43.4 dB against the CPU reference. On a reduced bundle the worker and `image` give identical pixels. On Blackhole silicon, 256x256 runs, and at 1024x1024 the VAE matches its reference at every stage, but the image has a PSNR of 24.8 dB to BF16, below this case's 27.7 dB bar (0.5 dB under the 28.2 dB the same BFP8 weights reach on the host). The gap comes from the DiT latent.
3. The reduced-copy run reaches an RGBA PSNR of 49.7 dB against the reference. On Blackhole silicon 256x256 reaches an RGBA PSNR of 36.6 dB against the CPU reference. Larger sizes share Z-Image's VAE, which matches its reference at every stage at 1024x1024.
4. gpt-oss's stock decode attends all 64 query heads over the 8 KV heads in one call to TT-NN's `paged_scaled_dot_product_attention_decode`, which keeps the op on full tiles. With 16 or fewer query heads a call, that op uses half tiles, and its kernel then always takes the approximate exponential, even with `exp_approx_mode=False` (TT-NN 0.83.0; unchanged on tt-metal main in December 2026). In `tests/test_gpt_oss.py::test_sink_window_and_cached_decode` (64 heads, sinks from -2 to 2), one call weights the one visible key at position 0 within 0.59% of an fp32 softmax over [sink, q.k] on Blackhole and Wormhole ttsim (mean -0.05%), and every decode position within 0.69%. A call for a single KV group (8 query heads) puts that key 1.2 to 2.4% low (mean -1.36%, every head low). Prefill is within ±0.51% with no bias. With one KV head and one key, the op is within 0.08% on average with 32 query heads, and with 8 heads it gives the 32-head `exp_approx_mode=True` output value for value. With `--kernels`, tensix-kernels' `attention_prep_grouped` path (taken when its `sdpa_sink` kernel is off) attends one KV group a call.

## Experimental loaders

| Family | Export | Scope |
|---|---|---|
| Unlimited-SVG | Unlimited-SVG (BFP8) | Text prompts only |
| Kanana-2-O | kanana-2-o-1.3b text decoder (BFP4, BFP4-MLP, BFP8) | Text prompts only |
| dots.scribe | dots.scribe text decoder (`qwen3_omni_moe`, BFP4 experts, BFP8 attention) | Text prompts only |

Unlimited-SVG takes text prompts only and refuses a prompt that contains the literal text `<image>`: the tokenizer turns it into the image token, and the original's `infer()` uses that tag only as the place to insert an image.

### Pebble

Pebble-10M, Pebble-10M-Chat, Pebble-25M, and Pebble-25M-Chat have a one-chip
loader for their BFP4 and BFP8 exports.
The 10M models have 512 positions and the 25M models have 2,048. The loader
supports eager greedy decoding.

Use `run --raw` for the base exports. Pebble-10M-Chat takes the user text as
written. Pebble-25M-Chat uses the model card's `User:` and `Assistant:` format.
Terminal chat treats each input as an independent prompt. Both Chat exports
stop at the tokenizer's `<|eos|>` token.

The Mamba2 projection keeps the stored gate, value, B, C, and time-step
columns in order. Only the time-step tail needs padding. Attention splits
the projected Q, K, and V at full tiles. The 25M models pad each attention
head from 76 to 96 channels after the split and use 76 to scale the scores.

```sh
tensix-runner pcc EXPORT --layers 0,3,7 --prefill 31 --decode 2
```

### GigaChat4

GigaChat4-37B-A4B and its base share the `gigachat4` loader for BFP8 and mixed BFP4 exports, with greedy decoding and device sampling (`--temperature` or `--do-sample`; the worker's `temperature` or `do_sample`). An export that does not fit one chip's DRAM streams layers per step on the eager path, which is slow. The all-BFP8 export is a control for selected layers or larger DRAM setups. On Blackhole ttsim the mixed BFP4 export's full-model greedy 8 matches transformers on 5 of 8 prompts; prompts 1 and 3 split at near-ties one bf16 step apart, and prompt 7 splits at an exact reference tie. The checkpoint uses Noncommercial License 1.0, so its exports are noncommercial only.

For GigaChat4 `pcc`, `--prompt-ids @ids.json` loads a JSON array of token IDs. With `--layers`, `--attention-keys` compares the last prefill query and each decode query on the selected MLA layers (for example, 2,049 IDs with `--layers 3 --prefill 2048 --decode 1 --attention-keys` crosses the first sparse-attention boundary). Add `--free-running` to `--greedy` to let each model generate from its own prefix.

### GLM-4.6V-Flash

Text-only support is experimental. It accepts BFP4 and BFP8 exports, decodes greedily by default, and samples on device with `--temperature` or `--do-sample` (`--top-k` 1 to 32). On Blackhole ttsim the BFP8 export's full-model greedy 8 matches transformers; Wormhole has not run yet.

### LFM3

LFM3-1.7B and LFM3-Omni-2B text paths run eager decode in `run` and `chat`. LFM2 checkpoints (`model_type` `lfm2`, such as KV1-1.2B) use the same loader with full attention only, no sliding window, sandwich norms or attention gate. KV1's trained 2-bit KV cache is not modeled; its export sets `kv1_enabled` to false, so the reference and the device both keep BF16 keys and values. LFM2, LFM3, MiniCPM5 MoE, GigaChat4, and GLM-4.6V sample on device (`--temperature`, `--top-k`, `--seed`, `--top-p` except LFM2 and LFM3, and `--do-sample` for `generation_config.json` defaults); LFM2 and LFM3 also apply the checkpoint's repetition penalty. LFM3 `pcc` needs Transformers 5.25.0 or later; LFM2 `pcc` uses Transformers' native `Lfm2ForCausalLM`. Both compare the mixer and the full layer.

### Aion Instruct

Aion-1.0-Instruct-2.3B mixes sliding-window and full-attention layers, each kind with its own RoPE (YaRN on the full layers). Its `pcc` reference is the export's own `modeling_aion_instruct.py` in float32 (`trust_remote_code`), so run it only on exports you trust. Speculative decoding and MTP are not supported.

### FLUNG-8B

FLUNG-8B denoises 128-token blocks, so `pcc --greedy N` runs N denoising steps of its first reply block instead. Transformers runs the export's own model and sampler in float32, the device runs the same steps on the recorded inputs, and each step's argmax at the 128 positions (counting ties within one bfloat16 step) and logits PCC are compared. With `--greedy 64`, the device sampler's committed block is compared as well, passing when the block matches and every step's logits PCC meets `--bar`. Because this imports the export's own Python (`FlungModel` and `generation_flung.py`, like `trust_remote_code`), run it only on exports you trust.

### flint

flint's routed experts run on the stock TT-NN path (`ttnn.sparse_matmul` a tile of rows at a time), and decode attends one KV group at a time, each group with its own one-head cache and sink column. On ttsim, layers 0 (full attention, dense MLP), 2 (sliding window, MoE) and 5 (full attention, MoE) of the BFP4 export reach PCC 0.9999 or better on Blackhole in prefill and decode with `--max-seq 64`, layers 0 and 2 reach 0.999 or better on Wormhole, and every token chooses transformers' experts (`--routes`). These runs stay inside the 513-position window; a synthetic export checks prefill and decode past its window. The whole BFP4 export plans to 22.4 GiB of DRAM at `--max-seq 4224` (21.7 GiB of weights), inside one 32 GB Blackhole chip. Trace, `--kernels` and speculative decoding are refused.

### PaddleOCR-VL, Granite Docling v2 and Granite Vision 5.0

Only the text decoders run, on text prompts. The runner does not read images or documents, so a speed measured here says nothing about document reading. PaddleOCR-VL uses the Llama decoder and the two Granite models use the Granite decoder, which refuses `--kernels`. PaddleOCR-VL and Granite Docling have 16 query heads; at that count TT-NN's decode attention uses an approximate exponential, so decode steps are less exact than prefill.

### Ling-3.0-tiny

Three of every four layers use Kimi Delta Attention (KDA), whose recurrence decays each key channel at its own rate. TT-NN's gated-delta ops take one rate per head, so `models/kda.py` builds the recurrence from batched float32 matmuls: 16 prompt rows at a time, or one decode row. The fourth layer uses GLM-4.7-Flash's latent attention with a sigmoid gate per head. Routed experts run on the stock TT-NN path, behind a router that first keeps 4 of 8 expert groups.

The export's modeling code needs flash-linear-attention's CUDA kernels, so `pcc` compares with a plain float32 PyTorch version of it (`models/ling3_pcc.py`). On ttsim with `--prefill 32 --decode 2 --max-seq 64`, layers 0 (KDA, dense MLP), 1 (KDA, MoE) and 3, 7 and 11 (latent attention, MoE) of the BFP4 export reach PCC 0.9999 or better on Blackhole, layers 0, 1 and 3 reach 0.9996 or better on Wormhole, and every token chooses the reference's experts (`--routes`). A 256-token prompt gives 0.99997 or better on layers 0 and 3 on Blackhole. The full model on Blackhole matches the reference on 4 of 4 greedy steps after a 32-token prompt; with each layer fed the device's own previous layer, PCC falls to 0.9969 at layer 12 and ends at 0.9995 (`--drift`). The whole export plans to 5.6 GiB of DRAM at `--max-seq 4096` (4.6 GiB of weights and caches). Decode steps must follow the prompt in order, since each one advances KDA's state. Trace, `--kernels`, more than one chip and speculative decoding are refused.

### MobileLLM-R2-2.5B

Every layer multiplies the normalized queries by a fixed factor, so attention scores reach about 44, where bf16 values are 0.25 apart. TT-NN's SDPA keeps the scores in float32 for a prompt. Its decode op stores them in bf16, so decode steps here use a float32 matmul, mask and softmax over the cache. In a test with scores near that limit, the output is within 0.9% of a float64 softmax on Blackhole ttsim, against 4.5% for the decode op.

`pcc` compares with the export's own `modeling_mobilellm_r2.py` in float32 (`trust_remote_code`), so run it only on exports you trust. On Blackhole ttsim, layers 0, 1, 15 and 31 of the BFP4 export reach PCC 0.99996 or better with `--prefill 32 --decode 2`, and layers 0, 1 and 31 of the BFP8 export reach the same with a 256-token prompt and 3 decode steps. With each layer fed the device's own previous layer, PCC over the 32-token prompt stays at 0.9999 or better through layer 30 and is 0.99977 at the last (`--drift`, BFP4). The full BFP4 model matches the reference on 6 of 6 greedy steps after that prompt, and the BFP8 model on 3 of 3. Layers 0, 1, 15 and 31 of the base model's `bfp4` export reach 0.99997 or better. `pcc` also compares what the attention and the MLP each add to the stream: 0.99996 or better on those four layers of both BFP4 exports. On Wormhole ttsim, layers 0 and 1 of both exports reach 0.9998 or better. The BFP4 export plans to 3.3 GiB of DRAM at `--max-seq 4224` and the BFP8 export to 4.2 GiB. Sampling works as for MiniCPM5 (`--temperature`, `--top-k`, `--top-p`, `--seed`, `--do-sample`). Trace, `--kernels`, more than one chip and speculative decoding are refused. An export without `quant4.json` also loads; its first load derives each matrix's format from the weights and caches the result. The weights use the FAIR Noncommercial Research License.

### Raon-1

Raon-1-nano keeps four residual streams. Before each branch the device computes, per token, which mix of the streams the branch reads and how the streams mix afterwards (`StreamMix` in `models/raon1.py`), and after the MLP it adds a per-layer embedding to all four. Its delta attention runs on the recurrence in `models/kda.py`; every fourth layer has latent attention without position encoding. The `pcc` reference is the export's own `modeling_raon1_nano.py` in float32 (`trust_remote_code`), so run it only on exports you trust.

On Blackhole ttsim with `--prefill 32 --decode 2 --max-seq 64`, layers 0 (delta attention) and 3 (latent attention) of the BFP8 export reach PCC 0.99999 or better. After a 544-token prompt, which runs in two segments, both layers and each of their branches reach 0.99995 or better. With each layer fed the device's own previous layer (`--drift`), all 24 layers stay at 0.99995 or better. The full model matches the reference on 4 of 4 greedy steps after a 32-token prompt. On Wormhole ttsim, layers 0, 1 and 3 and their branches reach 0.9997 or better. The model has not run on a chip. The whole export plans to 6.1 GiB of DRAM (5.5 GiB of weights and caches) at `--max-seq 4224`. Decode steps must follow the prompt in order, since each one advances the recurrent states. Trace, `--kernels`, more than one chip and speculative decoding are refused.

Raon-1-mini adds 128 routed experts with SiTU gating and a reasoning-effort vector; `pcc` uses the export's `modeling_raon1_mini.py`. On Blackhole ttsim with `--prefill 32 --decode 2 --max-seq 64`, layers 1, 5 and 12 of the `bfp4m-packed` export and each of their branches reach PCC 0.9999 or better. The full model has not run, in the simulator or on a chip. The effort strength is 0.1 when the chat template turned thinking off, else the config's default or `--effort`.

### MiniMax-H3-Image

`tensix-runner minimax-h3-image` loads pruned `tensix-bfp-tiles` v1 exports (`bfp8` and `bfp4-mixed`: rank-8 curve AdaLN, 2 token-refiner blocks, 50 DiT blocks, 6-step PDD output head) with precomputed Qwen3-VL-32B layer-50 text embeddings (`--taps`) or a local text encoder (`--text-encoder`), plus an optional 24-layer ViT Image VAE (`--vae`). Single-chip Blackhole DRAM estimates are 20.58 GiB (`bfp8`, 19.98 GiB weights) and 18.78 GiB (`bfp4-mixed`, 18.18 GiB weights) at `1024x1024`. The loader, packed manifest checks, and mock-TTNN vs PyTorch reference parity have passed on the host; Blackhole silicon and `ttsim` runs are pending.
