# Origins

## Classes

- **ours**: written for this repository.
- **ours, follows tt-metal**: its structure follows a named tt-metal file (https://github.com/tenstorrent/tt-metal, Apache-2.0), so it is treated as a
  modified version of that file: it carries that file's Tenstorrent SPDX lines above ours, and [NOTICE](NOTICE) names
  the file. No text is copied beyond calls of tt-metal's public APIs.
- **adapted**: taken from a public repository under its declared license (the source, license and changes are in the
  "Source" and "Notes" columns and in the last section); it keeps that source's copyright line beside ours.

The adapted files come from Xylolabs' tensix-bfp-gptq, Tenstorrent's tt-metal and IBM's
granite-embedding-748m-vision-r2, all under Apache-2.0.
The other files are class **ours**. The code calls the public APIs of ttnn, torch, safetensors, tokenizers,
huggingface_hub and jinja2.

## Files

One row per tracked file, except `LICENSE` (the text of the Apache License, Version 2.0), `NOTICE` and this file;
`tests/test_origins.py` checks that each appears exactly once. "Source" names the file a row follows
or is adapted from. "Lines compared" counts the lines of 30 or more characters (whitespace-normalized), every line
counted, duplicates included; "Lines in tt-metal" counts those also found in the tt-metal tree described below.

| File | Class | Source | Lines compared | Lines in tt-metal | Notes |
|---|---|---|---|---|---|
| `.gitignore` | ours |  | 2 | 0 | ignore patterns |
| `AGENTS.md` | ours |  | 45 | 0 | instructions for coding agents |
| `CHANGELOG.md` | ours |  | 268 | 0 | release notes |
| `CLAUDE.md` | ours |  | 0 | 0 | symbolic link to AGENTS.md |
| `README.md` | ours |  | 236 | 0 | documentation |
| `docs/ming-image-export.md` | ours |  | 111 | 0 | Ming-Image-0.2-Design bundle schema, pipeline and checks |
| `docs/rldx-validation.md` | ours |  | 555 | 2 | RLDX-1.1 GR-1 export and simulator results |
| `docs/worker-protocol.md` | ours |  | 233 | 1 | the worker's wire contract, protocol 1 |
| `docs/zimage-export.md` | ours |  | 180 | 0 | Z-Image-Turbo bundle schema and reference readback |
| `pyproject.toml` | ours |  | 23 | 0 | package metadata |
| `scripts/download.sh` | ours |  | 6 | 1 |  |
| `scripts/install.sh` | ours |  | 48 | 1 |  |
| `scripts/rldx_calibrate.py` | ours |  | 74 | 8 | GR-1 decoder calibration |
| `scripts/rldx_cases.py` | ours |  | 51 | 4 | GR-1 observation extraction |
| `scripts/rldx_precision.py` | ours |  | 84 | 9 | GR-1 precision recipe screening |
| `scripts/rldx_reference.py` | ours |  | 239 | 7 | GR-1 reference and emulation stages |
| `scripts/rldx_sim.py` | ours |  | 121 | 5 | GR-1 simulator stage comparisons |
| `scripts/rldx_window_inputs.py` | ours |  | 94 | 5 | GR-1 stage window inputs |
| `scripts/ttsim.sh` | ours |  | 11 | 4 |  |
| `tensix_runner/__init__.py` | ours |  | 3 | 1 | tensix-runner: Xylolabs' BFP4/BFP8 Hugging Face exports on Tenstorrent Tensix devices through ttnn |
| `tensix_runner/__main__.py` | ours |  | 1 | 1 |  |
| `tensix_runner/bfp.py` | adapted | Xylolabs' tensix-bfp-gptq, `tensix_bfp/bfp.py` at `d67a977`, Apache-2.0 | 24 | 1 | `bfp()` as is; `on_grid()` reduced to the formats the runner loads |
| `tensix_runner/cli.py` | ours |  | 839 | 14 | tensix-runner's command line |
| `tensix_runner/device.py` | ours |  | 62 | 8 |  |
| `tensix_runner/embedding.py` | ours |  | 100 | 1 | Text embedding batches and CLI |
| `tensix_runner/export.py` | ours |  | 513 | 4 |  |
| `tensix_runner/flung_pcc.py` | ours |  | 87 | 7 | FLUNG-8B denoising-step comparison against the export's own model and sampler |
| `tensix_runner/forecast.py` | ours |  | 50 | 1 | CSV input and forecast output |
| `tensix_runner/generate.py` | ours |  | 219 | 4 | Prompts, stop tokens and the generation loop |
| `tensix_runner/granite_speech_pcc.py` | ours |  | 87 | 1 | Granite Speech part and transcription comparison against transformers |
| `tensix_runner/granite_speech_reference.py` | ours |  | 112 | 6 | Granite Speech reference rows recorded with transformers on the CPU |
| `tensix_runner/granite_vision_input.py` | adapted | IBM's granite-embedding-748m-vision-r2, `processing_modernvbert_granite_naflex_qformer.py` at `7998c8b`, Apache-2.0 | 64 | 2 | NaFlex grid, patches, image prompt and short-query templates; the grid search, the short-query rule and its templates follow the upstream processor |
| `tensix_runner/granite_vision_pcc.py` | ours |  | 74 | 5 | Granite-Embedding-748M-Vision-R2 layer and embedding checks against transformers |
| `tensix_runner/image_api.py` | ours |  | 131 | 2 | Image pipeline interface, validation, and PNG output |
| `tensix_runner/kernels.py` | ours |  | 176 | 5 | The optional tensix-kernels path: the dense reader (a weight-streaming matmul launched through ttnn.generic_op) for the model's matrices |
| `tensix_runner/kv.py` | ours |  | 83 | 8 | A layer's paged KV cache for one sequence |
| `tensix_runner/models/__init__.py` | ours |  | 110 | 1 | The model families, by the checkpoint's model_type |
| `tensix_runner/models/chronos3.py` | ours |  | 195 | 8 | Chronos-3 encoder and forecast head |
| `tensix_runner/models/chronos3_export.py` | ours |  | 166 | 2 | Chronos-3 export validation and weight packing |
| `tensix_runner/models/chronos3_inputs.py` | ours |  | 96 | 5 | Time series patches and forecast inputs |
| `tensix_runner/models/chronos3_pcc.py` | ours |  | 121 | 3 | Forecast and layer comparison against the CPU reference |
| `tensix_runner/models/cohere_transcribe_v2.py` | ours |  | 295 | 6 | Cohere Transcribe 2.0 and 2.0-Nano Conformer ASR runner with single-bucket trace lifecycle and 10 ms alignment |
| `tensix_runner/models/flung.py` | ours |  | 565 | 31 | FLUNG-8B semi-AR flow-matching Text-DiT runner and sampling |
| `tensix_runner/models/gemma4.py` | ours |  | 494 | 29 | Gemma 4's text models (gemma-4-E2B, gemma-4-E4B with per-layer inputs; gemma-4-12B) on one chip |
| `tensix_runner/models/gemma4_memory.py` | ours |  | 118 | 3 | Gemma 4 DRAM planning and chunked LM head |
| `tensix_runner/models/gemma4_moe.py` | ours |  | 286 | 14 | Gemma 4 expert packing, routing and grouped matmuls |
| `tensix_runner/models/gigachat4.py` | ours | [ai-sage GigaChat4 architecture](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-bf16/tree/1d0e8225215d3f23b889c3140a1cd0b1ddb52003) | 339 | 9 | GigaChat4 decoder, short convolution GDN, gated MLA and DSA, and device generation |
| `tensix_runner/models/gigachat4_export.py` | ours |  | 173 | 3 | GigaChat4 checkpoint declarations and DRAM planning |
| `tensix_runner/models/gigachat4_moe.py` | ours |  | 59 | 4 | Clipped SwiGLU and sparse device routing and experts |
| `tensix_runner/models/gigachat4_pcc.py` | ours | [ai-sage pinned public reference](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-bf16/tree/1d0e8225215d3f23b889c3140a1cd0b1ddb52003) | 62 | 3 | CPU reference loader for the pinned Transformers implementation |
| `tensix_runner/models/gigachat4_stream.py` | ours |  | 56 | 1 | Full-checkpoint validation streaming layers when the weights do not fit DRAM |
| `tensix_runner/models/glm47.py` | ours |  | 188 | 15 | GLM-4.7-Flash decoder, latent attention and paged cache |
| `tensix_runner/models/glm47_export.py` | ours |  | 190 | 3 | GLM tensor layout, weight packing and DRAM fit checks |
| `tensix_runner/models/glm47_moe.py` | ours |  | 156 | 9 | GLM shared and routed experts with optional kernels |
| `tensix_runner/models/glm4v_text.py` | ours | GLM-4.6V-Flash config at `411bb4d` and Transformers GLM4V at `v5.13.0` | 252 | 9 | Native text decoder, partial M-RoPE, published BFP4 layout and device sampling |
| `tensix_runner/models/gpt_oss.py` | ours |  | 333 | 14 | gpt-oss decoder, manifest checks and sink attention |
| `tensix_runner/models/gpt_oss_moe.py` | ours |  | 172 | 5 | gpt-oss routed experts and BFP4 weight packing |
| `tensix_runner/models/gr00t_eagle.py` | ours |  | 166 | 6 | GR00T-N1.6, N1.5, and N1-2B Eagle-backbone VLA pure-TILE DiT runner |
| `tensix_runner/models/gr00t_n17.py` | ours |  | 683 | 13 | GR00T-N1.7-3B VLA policy runner with zero-RM pure-TILE AlternateVLDiT |
| `tensix_runner/models/granite.py` | ours |  | 67 | 3 | Granite dense decoder and scaling |
| `tensix_runner/models/granite_speech.py` | ours |  | 441 | 7 | Granite Speech front end, Conformer encoder, Q-Former projector and decoder |
| `tensix_runner/models/granite_vision.py` | ours |  | 415 | 16 | Granite-Embedding-748M-Vision-R2: ModernBERT, SigLIP2 NaFlex, window Q-Former and both embedding heads |
| `tensix_runner/models/hunyuan.py` | ours |  | 108 | 2 | Hunyuan dense decoder with NTK RoPE and post-rotation Q/K norms |
| `tensix_runner/models/inkling2_loop.py` | ours |  | 268 | 5 | Inkling-2 / Varloop recurrent MoE runner and export.json loader |
| `tensix_runner/models/kandinsky_sr2.py` | ours |  | 176 | 10 | Kandinsky-ImageSR-2.0 1-step flow-matching super-resolution visual DiT runner |
| `tensix_runner/models/lemondecider.py` | ours |  | 241 | 11 | LemonDecider-4B prefill-only hybrid Gated DeltaNet and bidirectional attention classifier |
| `tensix_runner/models/lfm3.py` | ours |  | 240 | 6 | LFM3 text decoder, short-convolution state and mixed attention |
| `tensix_runner/models/llama_memory.py` | ours |  | 80 | 2 | Phi-4 DRAM fit checks for the Llama decoder |
| `tensix_runner/models/maxwell_moe.py` | ours |  | 432 | 10 | Maxwell MoE decoder with 4-stream Sinkhorn mHC, HC head and sigmoid routing with expert bias |
| `tensix_runner/models/ming_image/__init__.py` | ours |  | 0 | 0 | Ming-Image model package |
| `tensix_runner/models/ming_image/bundle.py` | ours |  | 323 | 6 | Ming-Image bundle validation, stacked tile decode and native tile loading |
| `tensix_runner/models/ming_image/condition.py` | ours |  | 117 | 12 | Ming-Image prompt layout, video RoPE positions, Qwen2 connector and projections |
| `tensix_runner/models/ming_image/dit.py` | ours |  | 64 | 1 | Ming-Image DiT: Z-Image blocks with two caption sources and windowed padding |
| `tensix_runner/models/ming_image/mllm.py` | ours |  | 190 | 12 | Bailing MoE v2 prefill: video RoPE, group-limited sigmoid routers and batched experts |
| `tensix_runner/models/ming_image/pipeline.py` | ours |  | 60 | 4 | Ming-Image conditioning, FP32 denoise loop and RGBA decode |
| `tensix_runner/models/ming_image/vae.py` | ours |  | 98 | 4 | Qwen-Image VAE decoder for one frame in flattened NHWC |
| `tensix_runner/models/minicpm5.py` | ours |  | 273 | 3 | MiniCPM5 MoE decoder (gated attention), validation, DRAM plan and device sampling |
| `tensix_runner/models/minicpm5_moe.py` | ours |  | 162 | 9 | MiniCPM5 sigmoid router with correction bias, stock sparse and moe8 experts, shared expert |
| `tensix_runner/models/ministral3.py` | ours |  | 116 | 6 | Ministral 3 text decoder with YaRN and position-dependent query scaling |
| `tensix_runner/models/nemotron_h.py` | ours |  | 440 | 16 | Nemotron-H decoder with Mamba-2, attention, routed experts and dense ReLU-squared MLPs |
| `tensix_runner/models/nemotron_h_export.py` | ours |  | 179 | 3 | Nemotron-H export validation and memory planning |
| `tensix_runner/models/parakeet_tdt.py` | ours |  | 405 | 6 | Parakeet TDT: FastConformer encoder, LSTM predictor, joint and greedy TDT search on the device |
| `tensix_runner/models/qwen2.py` | ours |  | 108 | 5 | Qwen2.5 dense on one chip: the Qwen3 decoder with a biased qkv projection |
| `tensix_runner/models/qwen3.py` | ours |  | 411 | 17 | Qwen3 dense (Qwen3-0.6B to Qwen3-32B) and the Llama family (Llama 3.x, Mistral) on one chip |
| `tensix_runner/models/qwen35.py` | ours |  | 489 | 21 | Qwen3.5 (Qwen3.5-0.8B to Qwen3.5-27B) on one chip: Gated DeltaNet and gated attention layers |
| `tensix_runner/models/qwen35_moe.py` | ours |  | 340 | 6 | Qwen3.5 MoE routing, expert weights and device kernels |
| `tensix_runner/models/qwen3_tts.py` | ours |  | 529 | 13 | Qwen3-TTS talker, code predictor and speech synthesis |
| `tensix_runner/models/qwen3_vl.py` | ours |  | 158 | 3 | Qwen3-VL decoder, image embedding splice and multimodal RoPE |
| `tensix_runner/models/qwen3_vl_vision.py` | ours |  | 187 | 10 | Qwen3-VL vision encoder, weight packing and memory planning |
| `tensix_runner/models/qwen4_moe.py` | ours |  | 1145 | 48 | Qwen4 MoE decoder with 4-stream mHC, PLE, sigmoid GDN and optional kernels |
| `tensix_runner/models/rldx.py` | ours |  | 210 | 1 | RLDX-1.1 GR-1 policy graph |
| `tensix_runner/models/rldx_action.py` | ours |  | 82 | 1 | GR-1 action flow and joint projections |
| `tensix_runner/models/rldx_io.py` | ours |  | 125 | 5 | GR-1 export, observations and token positions |
| `tensix_runner/models/speech_audio.py` | ours |  | 234 | 3 | The 12 Hz speech tokenizer's codec decoder and WAV input and output |
| `tensix_runner/models/whisper.py` | ours |  | 201 | 10 | Whisper encoder and decoder with cross-attention and greedy transcription |
| `tensix_runner/models/whisper_config.py` | ours |  | 112 | 5 | Whisper export declarations and audio front-end checks |
| `tensix_runner/models/z_image/__init__.py` | ours |  | 0 | 0 | Z-Image model package |
| `tensix_runner/models/z_image/_metal.py` | ours |  | 32 | 8 | Launch and schedule bundled Metalium data-movement programs |
| `tensix_runner/models/z_image/_vae_plan.py` | ours |  | 15 | 1 | VAE height-slice plan: strip rows, slice count, block height and the admitted 1024 strips |
| `tensix_runner/models/z_image/bundle.py` | ours |  | 337 | 8 | Z-Image bundle validation and native tile loading |
| `tensix_runner/models/z_image/caption.py` | ours |  | 61 | 5 | Z-Image tokenizer and cache-free Qwen3 prefill |
| `tensix_runner/models/z_image/dit.py` | ours |  | 170 | 7 | Native DiT weights, projections, refiners and joint blocks |
| `tensix_runner/models/z_image/indices.cpp` | ours |  | 18 | 4 | FP32 indices for the schedule and Fourier features |
| `tensix_runner/models/z_image/patch.py` | ours |  | 34 | 2 | Device patch rows, learned padding and inverse patchify |
| `tensix_runner/models/z_image/philox.cpp` | ours |  | 36 | 4 | Indexed Philox words and open-interval uniform mapping |
| `tensix_runner/models/z_image/pipeline.py` | ours |  | 63 | 5 | Device caption conditioning and FP32 denoise loop |
| `tensix_runner/models/z_image/pixels.cpp` | ours |  | 40 | 4 | BF16 denormalization and exact HWC byte packing on the device |
| `tensix_runner/models/z_image/pixels.py` | ours |  | 20 | 2 | RGB packing dispatch, byte readback and PNG encoding |
| `tensix_runner/models/z_image/positions.cpp` | ours |  | 20 | 5 | Device assembly of padded image and caption positions |
| `tensix_runner/models/z_image/positions.py` | ours |  | 42 | 4 | Three-axis positions and gathers from exported rotary tables |
| `tensix_runner/models/z_image/rng.py` | ours |  | 40 | 1 | Index-addressed Philox normal stream through generic_op and TT-NN |
| `tensix_runner/models/z_image/rotary.cpp` | ours |  | 38 | 4 | FP32 rotary gathers and rotate-half row layout |
| `tensix_runner/models/z_image/schedule.py` | ours |  | 27 | 2 | FP32 fixed-shift schedule and Euler update |
| `tensix_runner/models/z_image/vae.py` | ours |  | 201 | 18 | BF16 decode-only VAE and device memory admission |
| `tensix_runner/ops.py` | ours |  | 424 | 22 | Small building blocks on ttnn shared by the models: compute configs, matrices, norms and the MLP |
| `tensix_runner/packed_export.py` | ours |  | 164 | 2 | tensix-bfp tile records: validation and band-wise decoding to the bf16 grid |
| `tensix_runner/parakeet_pcc.py` | ours |  | 111 | 2 | Parakeet TDT layer kinds and greedy ids against transformers on the same export |
| `tensix_runner/pcc.py` | ours |  | 473 | 14 | Layer and model checks against transformers on the same export (the `ref` extra) |
| `tensix_runner/qwen3_vl_check.py` | ours |  | 84 | 2 | Qwen3-VL tensor layout and packing checks |
| `tensix_runner/qwen3_vl_input.py` | ours |  | 86 | 3 | Still-image preprocessing and Qwen3-VL prompt tokens |
| `tensix_runner/qwen3_vl_pcc.py` | ours |  | 94 | 2 | Qwen3-VL image prompt checks against transformers |
| `tensix_runner/rldx_check.py` | ours |  | 38 | 2 | GR-1 stage shapes and comparison metrics |
| `tensix_runner/rope.py` | ours |  | 60 | 3 | Rotary position embedding in Hugging Face's layout (rotate_half: the first and second halves of each head pair up), for ttnn.experimental.rotary_embedding_hf |
| `tensix_runner/serve_worker.py` | ours |  | 491 | 7 | stdin/stdout worker, protocol 1 |
| `tensix_runner/speech_export.py` | ours |  | 113 | 2 | Speech export indices and BFP tile records |
| `tensix_runner/speech_pcc.py` | ours |  | 138 | 1 | Speech layer comparison against the offline reference |
| `tensix_runner/speech_reference.py` | ours |  | 129 | 5 | Reference layer rows recorded with the qwen-tts package |
| `tensix_runner/strata/__init__.py` | ours |  | 3 | 1 | four-chip Blackhole Strata runners package marker |
| `tensix_runner/strata/bh_kda_mla.py` | ours |  | 1088 | 21 | Blackhole KDA, absorbed MLA, clamped SwiGLU and mHC blocks |
| `tensix_runner/strata/bh_tp4_ops.py` | ours |  | 365 | 14 | Megatron TP4+EP4 tensor-parallel linear, norm and mesh ops |
| `tensix_runner/strata/glm53_runner.py` | ours |  | 465 | 10 | four-chip Strata runner for GLM-5.3-Flash (45 layers) |
| `tensix_runner/strata/ling32_runner.py` | ours |  | 449 | 11 | four-chip Strata runner for Ling-3.2-air (42 layers) |
| `tensix_runner/strata/pack_glm53_mckp.py` | ours |  | 183 | 11 | GLM-5.3-Flash mixed-precision Strata (MCKP) store packer |
| `tensix_runner/strata/pack_qwen38_full.py` | ours |  | 190 | 8 | Qwen3.8-Flash-Next Strata store packer |
| `tensix_runner/strata/paths.py` | ours |  | 34 | 2 | configurable path resolution for Strata stores, caches, kernels and descriptors |
| `tensix_runner/strata/prepack_bfp4_bh_ep4.py` | ours |  | 96 | 4 | EP4 BFP4_R expert weight prepacker |
| `tensix_runner/strata/prepack_glm53_bh_ep4.py` | ours |  | 110 | 4 | GLM-5.3-Flash EP4 mixed-precision expert prepacker |
| `tensix_runner/strata/qwen38_runner.py` | ours |  | 1080 | 15 | four-chip Strata runner for Qwen3.8-Flash-Next (48 layers) |
| `tensix_runner/strata/transcode_ling32_strata.py` | ours |  | 230 | 9 | Ling-3.2-air Strata store transcoder |
| `tensix_runner/weights.py` | ours |  | 17 | 2 | Weights packed for TT-NN exactly as the export stores them |
| `tensix_runner/whisper_audio.py` | ours |  | 167 | 2 | Audio windows and log-mel features on the device |
| `tensix_runner/whisper_pcc.py` | ours |  | 77 | 3 | Whisper layer and transcription comparison against transformers |
| `tests/conftest.py` | ours |  | 40 | 5 | Shared fixtures |
| `tests/data/NOTICE` | ours |  | 2 | 1 | Attribution for the image fixture |
| `tests/data/tensor.png` | adapted | Tenstorrent's tt-metal, `docs/source/ttnn/ttnn/images/tensor.png` at `v0.81.1`, Apache-2.0 | 64 | 0 | Unmodified binary image. Copyright 2026 Tenstorrent USA, Inc., in `tests/data/NOTICE`. SHA-256 `6112230de3507d7ca43ac9bc7bd79f12c8cf098b43592ee6cfecf77a1fe2fd3f` |
| `tests/packed_twin.py` | ours |  | 68 | 6 | Pack an export with tensix_bfp.packed and compare every tensor with the unpacked one |
| `tests/test_bfp.py` | ours |  | 21 | 2 | The torch grid check: bfp() on hand-computed blocks and on_grid() on rounded and raw weights |
| `tests/test_bounds.py` | ours |  | 244 | 2 | Count and length checks before the runner runs: speculation's k, the greedy check's lengths and allocation, the benchmark's lengths, zero and negative generation counts, and a pcc command line that checks nothing |
| `tests/test_chronos3.py` | ours |  | 178 | 15 | Chronos-3 input, export and forecast tests |
| `tests/test_cohere_gr00t_kandinsky_lemon.py` | ours |  | 120 | 9 | Host tests for Cohere-Transcribe-2.0, GR00T-Eagle, Kandinsky-ImageSR-2.0, and LemonDecider-4B |
| `tests/test_conftest_env.py` | ours |  | 10 | 1 | The conftest rule that turns off the instruction the simulator does not support |
| `tests/test_decode_program.py` | ours |  | 93 | 5 | The decode matmul program: per-core width and K block per shape, the cases that keep TT-NN's default, and equality with it on a device |
| `tests/test_device.py` | ours |  | 18 | 2 |  |
| `tests/test_download.py` | ours |  | 125 | 5 | Download layout and CLI checks with Hugging Face calls stubbed |
| `tests/test_embedding.py` | ours |  | 275 | 4 | Embedding metadata, tokenizer limits, worker frames and CLI output |
| `tests/test_export.py` | ours |  | 155 | 4 | Export loading on synthetic exports: formats, prefixes, the head's name and tie rules, refusals, and the host check |
| `tests/test_export_device.py` | ours |  | 15 | 1 |  |
| `tests/test_families.py` | ours |  | 29 | 1 | Every model class's prefill and decode reach only methods the class has (borrowed methods included) |
| `tests/test_flung.py` | ours |  | 156 | 10 | FLUNG-8B RoPE, SwiGLU, manifest, and sampling host tests |
| `tests/test_forecast_worker.py` | ours |  | 218 | 6 | Chronos-3 forecast requests in the worker, on the host |
| `tests/test_four_chip_cli.py` | ours |  | 32 | 3 | Four-chip CLI and 1 x 4 mesh creation unit tests |
| `tests/test_tp4_all_host.py` | ours |  | 138 | 0 | host unit tests for 4-chip TP4 CCL/head-sharding and Strata runner invariants |
| `tests/test_gemma4.py` | ours |  | 182 | 15 | Gemma 4 on the host: which layer's KV cache each layer reads, the RoPE frequencies of both layer types (against transformers where it is installed), and gemma-4-12B's KV heads, keys as values and loading without per-layer inputs |
| `tests/test_gemma4_moe.py` | ours |  | 475 | 14 | Gemma 4 expert packing, routing and memory layout tests |
| `tests/test_generate.py` | ours |  | 101 | 3 | The chat template, the stop tokens and the greedy loop's bookkeeping, on the host |
| `tests/test_gigachat4.py` | ours |  | 316 | 8 | Synthetic checkpoint, exact packing, and generation coverage |
| `tests/test_glm47_attention.py` | ours |  | 107 | 4 | Latent attention, cache and expert conversion tests |
| `tests/test_glm47_export.py` | ours |  | 141 | 7 | GLM export layout, packing and prompt tests |
| `tests/test_glm47_moe.py` | ours |  | 121 | 3 | Expert routing and kernel packing tests |
| `tests/test_glm4v_text.py` | ours |  | 235 | 9 | Synthetic GLM4V checkpoint, exact loading, rotary and generation |
| `tests/test_gpt_oss.py` | ours |  | 407 | 11 | gpt-oss export, routing and layer checks |
| `tests/test_gr00t_n17.py` | ours |  | 199 | 8 | GR00T-N1.7-3B algebraic, trace cleanup, and CLI host tests |
| `tests/test_granite.py` | ours |  | 253 | 4 | Granite config, loading, scaling and weight checks |
| `tests/test_granite_speech.py` | ours |  | 137 | 5 | Granite Speech config, export layout, formats, prompt, windows and packing |
| `tests/test_granite_vision.py` | ours |  | 145 | 8 | Synthetic Granite-Embedding-748M-Vision-R2 export, geometry, input and device tests |
| `tests/test_hunyuan.py` | ours |  | 282 | 6 | Hunyuan loading, format inference and weight checks |
| `tests/test_image_generation.py` | ours |  | 392 | 5 | Host image generation CLI and worker protocol tests |
| `tests/test_inkling2_loop.py` | ours |  | 173 | 11 | Inkling-2 / Varloop export.json, loop schedule, and mixer host tests |
| `tests/test_kernels.py` | ours |  | 43 | 4 |  |
| `tests/test_kernels_fast.py` | ours |  | 15 | 3 | host unit tests for Blackhole kernel helpers |
| `tests/test_kv.py` | ours |  | 57 | 10 |  |
| `tests/test_lfm3.py` | ours |  | 207 | 7 | Synthetic LFM3 text and Omni export, generation and packing tests |
| `tests/test_maxwell_moe.py` | ours |  | 152 | 11 | Maxwell MoE host tests: config, compact expert formats, exact expert packing, Sinkhorn tables, DRAM budget |
| `tests/test_ming_image.py` | ours |  | 193 | 7 | Ming-Image tiny bundle, prompt layout, request rules and the MoE on a device |
| `tests/test_minicpm5.py` | ours |  | 180 | 7 | MiniCPM5 MoE config, synthetic export layout, exact packing, DRAM plan, sampling and router reference tests |
| `tests/test_nemotron_h.py` | ours |  | 562 | 11 | Nemotron-H layout, reference and mixer tests, including the dense 4B schedule |
| `tests/test_ops.py` | ours |  | 348 | 5 | compute_config's matmul accumulation: bf16 on ttsim's Wormhole only, fp32 everywhere else (needs the ttnn package, no device) |
| `tests/test_origins.py` | ours |  | 20 | 4 | every tracked file is listed in ORIGINS.md exactly once |
| `tests/test_packed_load.py` | ours |  | 232 | 7 | Packed synthetic exports decode bit for bit; record and shard refusals |
| `tests/test_parakeet_tdt.py` | ours |  | 146 | 5 | Parakeet TDT on a tiny synthetic checkpoint against transformers; packing and transcribe entry points |
| `tests/test_pcc.py` | ours |  | 46 | 2 | The greedy check's bookkeeping on the host: bfloat16's spacing and the tie rule |
| `tests/test_phi4.py` | ours |  | 242 | 6 | Phi-4 loading, LongRoPE and DRAM fit checks |
| `tests/test_qwen2.py` | ours |  | 198 | 5 | Qwen2.5 on the host: config refusals, the DRAM budget, the biased qkv projection and the 14B guard |
| `tests/test_qwen3.py` | ours |  | 257 | 16 | the Llama family on the host: RoPE against transformers, config refusals, loading without q/k norms |
| `tests/test_qwen35.py` | ours |  | 65 | 4 |  |
| `tests/test_qwen35_moe.py` | ours |  | 307 | 5 | Qwen3.5 MoE export, packing and routing tests |
| `tests/test_qwen3_tts.py` | ours |  | 350 | 9 | Speech manifests, frame scheduling, sampling and WAV handling |
| `tests/test_qwen3_vl.py` | ours |  | 552 | 17 | Qwen3-VL image input, tensor layouts and layer checks |
| `tests/test_qwen4_moe.py` | ours |  | 402 | 7 | Qwen4 MoE host tests, parity references, and Blackhole ttsim 3-layer check |
| `tests/test_wave5_host.py` | ours |  | 112 | 0 | Host unit tests for multi-chip head-sharded attention, FastHead mesh sharding, and decode helpers |
| `tests/test_reference_file.py` | ours |  | 31 | 3 | The greedy reference file: written, read back, and refused for another export, prompt, step count or overrides |
| `tests/test_review_fixes.py` | ours |  | 184 | 6 | Regression tests for the 2026-11-28 review fixes, mostly on the host with stand-ins for the device; the decode sharding and compute-config tests use ttnn (and ttsim) |
| `tests/test_rldx.py` | ours |  | 177 | 4 | GR-1 policy layout, stage and command tests |
| `tests/test_speech_worker.py` | ours |  | 262 | 7 | Whisper and Qwen3-TTS worker requests on the host |
| `tests/test_strata_runner.py` | ours |  | 43 | 1 | host tests for tensix_runner.strata paths and stage specs |
| `tests/test_tensor_parallel.py` | ours |  | 42 | 5 | Two-chip tensor parallel: column split, gather, per-chip DRAM plan and a one-row product on a 1 x 2 mesh |
| `tests/test_wave2_host.py` | ours |  | 89 | 4 | host unit tests for absorbed MLA, 2-tier top-p, and Wave 2 fast paths |
| `tests/test_wave3_host.py` | ours |  | 202 | 5 | host unit tests for Wave 3 GptOss, Qwen3-TTS, MiniCPM5, Whisper, and Flung fast paths |
| `tests/test_wave4_host.py` | ours |  | 120 | 9 | host-only unit tests for multi-chip fast_linear, BFP8 MoE, and grouped relu2 paths |
| `tests/test_wave18_auto_advance.py` | ours |  | 89 | 0 | host unit tests for single-chip and mesh traced device auto-advance |
| `tests/test_whisper.py` | ours |  | 263 | 4 | Whisper audio features, export checks and layer comparisons |
| `tests/test_zimage_bundle.py` | ours |  | 423 | 14 | Bundle, native tile and denoise scheduling tests |
| `tests/test_zimage_device.py` | ours |  | 260 | 8 | DiT device parity against the step-1 oracles and 256x256 fixtures |
| `tests/test_zimage_oracles.py` | ours |  | 110 | 7 | Z-Image-Turbo host oracle parity |
| `tests/test_zimage_vae.py` | ours |  | 191 | 9 | BF16 VAE, RGB bytes, and DRAM allocation replay checks |
| `tests/test_zimage_vae_diagnostics.py` | ours |  | 79 | 5 | Z-Image VAE stage-check and single-convolution tools on the host |
| `tests/test_zimage_vae_plan.py` | ours |  | 17 | 1 | Z-Image VAE slice-plan arithmetic |
| `tools/ming_image/device_check.py` | ours |  | 261 | 14 | Ming-Image per-layer and end-to-end device checks against a reference capture |
| `tools/ming_image/reduce_bundle.py` | ours |  | 61 | 4 | Ming-Image reduced-layer bundle copy for simulator end-to-end checks |
| `tools/ming_image/reference.py` | ours |  | 127 | 10 | Ming-Image CPU reference capture with the upstream code |
| `tools/zimage/conv_slices.py` | ours |  | 61 | 8 | One VAE convolution on the device against PyTorch, by strip rows and block height |
| `tools/zimage/oracles.py` | ours |  | 72 | 2 | Z-Image-Turbo FP32 seed, schedule, patch and rotary oracles |
| `tools/zimage/reduce_bundle.py` | ours |  | 76 | 9 | Smaller Z-Image bundles with a few DiT blocks for smoke tests |
| `tools/zimage/reference.py` | ours |  | 170 | 14 | CPU Diffusers boundary tracing |
| `tools/zimage/vae_stages.py` | ours |  | 161 | 15 | The device VAE decoder stage by stage against a float32 PyTorch reference |
## Method

All counts are from a run on 2026-11-25 over the files of this tree (on `40f9086` with this change), against the version
this repository pins, tt-metal v0.81.1. The four files the `download --variant` change touched (`README.md`,
`scripts/download.sh`, `tensix_runner/cli.py`, `tests/test_download.py`) were counted again on 2026-11-27 against the
same trees. The files the 0.1.2 fixes and release touched (`CHANGELOG.md`, `pyproject.toml`,
`tensix_runner/__init__.py`, `tensix_runner/cli.py`, `tensix_runner/generate.py`, `tensix_runner/models/gemma4.py`,
`tensix_runner/models/qwen3.py`, `tensix_runner/models/qwen35.py`, `tensix_runner/ops.py`, `tests/test_review_fixes.py`)
were counted again on 2026-11-28 against the same trees.
For the 0.1.3 fixes, the "Lines compared" column of every row was recounted on 2026-11-28 (`git ls-files`, lines of
30 or more characters after whitespace normalization); the "Lines in tt-metal" column and the token comparison below
were not rerun, so they still describe the 2026-11-25 to 2026-11-28 runs above.
The protocol 1 worker and the four other files it adds or changes in the table were compared on 2026-12-03 against
tt-metal v0.81.1 and the TT-NN 0.81.1 runtime tree. `README.md` and `CHANGELOG.md` were compared again on 2026-12-04,
after a wording change, against the same two trees.
The five files the gemma-4-12B change touches (`CHANGELOG.md`, `README.md`, `tensix_runner/models/__init__.py`,
`tensix_runner/models/gemma4.py`, `tests/test_gemma4.py`) were counted again on 2026-12-04 against the same trees.
The files the Qwen3.5 decode change touches (`CHANGELOG.md`, `tensix_runner/models/qwen35.py`,
`tests/test_qwen35.py`) were counted again on 2026-12-04 against the same trees.
`README.md` was counted again on 2026-12-04 after each change to its Models table, and `tensix_runner/models/qwen3.py`
after its docstring named the Qwen3 sizes.
The four files the Llama family change touches (`CHANGELOG.md`, `tensix_runner/models/__init__.py`,
`tensix_runner/models/qwen3.py`, `tests/test_qwen3.py`) were counted again on 2026-12-05 against the same trees.
`README.md` and `AGENTS.md` were counted again on 2026-12-05 after the Llama family's rows.
`README.md` and `tensix_runner/models/qwen3.py` were counted again on 2026-12-05 after the Qwen3-32B row.
The files the Qwen2.5 change adds or touches (`AGENTS.md`, `CHANGELOG.md`, `README.md`, `tensix_runner/cli.py`,
`tensix_runner/models/__init__.py`, `tensix_runner/models/qwen2.py`, `tensix_runner/models/qwen3.py`,
`tests/test_qwen2.py`) were counted on 2026-12-05 against the same trees.
The four files the raw-prompt BOS fix touches (`CHANGELOG.md`, `README.md`, `tensix_runner/generate.py`,
`tests/test_generate.py`) were counted again on 2026-12-05 against the same trees.
The files the GLM-4.7-Flash change adds or touches (`CHANGELOG.md`, `README.md`, `tensix_runner/cli.py`, `tensix_runner/export.py`, `tensix_runner/generate.py`, `tensix_runner/kernels.py`, `tensix_runner/models/__init__.py`, `tensix_runner/models/glm47.py`, `tensix_runner/models/glm47_export.py`, `tensix_runner/models/glm47_moe.py`, `tensix_runner/pcc.py`, `tensix_runner/serve_worker.py`, `tests/test_glm47_attention.py`, `tests/test_glm47_export.py`, `tests/test_glm47_moe.py`) were counted on 2026-12-05 using the tt-metal v0.81.1 line index.
The files the Granite change adds or touches (`CHANGELOG.md`, `README.md`, `tensix_runner/generate.py`,
`tensix_runner/models/__init__.py`, `tensix_runner/models/granite.py`, `tensix_runner/models/qwen3.py`,
`tensix_runner/ops.py`, `tests/test_generate.py`, `tests/test_granite.py`) were counted on 2026-12-05 against the same trees.
The files the Ministral 3 change adds or touches (`CHANGELOG.md`, `README.md`, `tensix_runner/cli.py`,
`tensix_runner/models/__init__.py`, `tensix_runner/models/ministral3.py`, `tensix_runner/models/qwen3.py`,
`tensix_runner/rope.py`, `tests/test_generate.py`, `tests/test_qwen3.py`) were counted on 2026-12-05 using
the tt-metal v0.81.1 line index.
The 13 table entries for files added or changed by the gpt-oss lane were counted on 2026-12-05 using the
tt-metal v0.81.1 line index.
The 11 table entries for files added or changed for Qwen3.5 MoE were counted on 2026-12-05 using the
tt-metal v0.81.1 line index.
The 11 table entries for files added or changed for Gemma 4 31B and 26B-A4B were counted on 2026-12-05
using the tt-metal v0.81.1 line index.
The 10 table entries for files added or changed for Phi-4 were counted on 2026-12-05 using the tt-metal v0.81.1
line index.
The five table entries for files changed by the wide RMSNorm fix were counted on 2026-12-05 using the
tt-metal v0.81.1 line index.
The files the Hunyuan dense change adds or touches were counted on 2026-12-05 using the tt-metal v0.81.1 line index.
The text files the Qwen3-VL change adds or touches were counted on 2026-12-05 using the tt-metal v0.81.1 line index.
The binary image fixture was matched by SHA-256.
The files added or changed for Chronos-3 were counted on 2026-12-05 using the tt-metal v0.81.1 line index.
The files added or changed for RLDX-1.1 GR-1 were counted on 2026-12-06 using the tt-metal v0.81.1 line index.
The files added or changed for Qwen4 MoE, Gemma 4 / MedGemma-2 grouped MoE LoFi/SWAR, GR00T-N1.7-3B, FLUNG-8B and Inkling-2 / Varloop were counted on 2026-12-07 using the tt-metal v0.81.1 line index.

The audio worker change updates the normalized line counts for its files. The tt-metal overlap
column retains the earlier comparisons.
The LFM3 change (`tensix_runner/models/lfm3.py`, `tests/test_lfm3.py` and the eleven other files it touches) was counted
again on 2026-12-10 against tt-metal v0.81.1; both columns of those rows are current.
The packed-export change (`tensix_runner/packed_export.py`, `tests/packed_twin.py`, `tests/test_packed_load.py`
and the eleven other files it touches) was counted again on 2026-12-10 against tt-metal v0.81.1; both columns of those
rows are current.
The Parakeet TDT change (`tensix_runner/models/parakeet_tdt.py`, `tensix_runner/parakeet_pcc.py`, `tests/test_parakeet_tdt.py`
and the files it touches) was counted again on 2026-12-11 against tt-metal v0.81.1; both columns of those rows are current.
The Granite-Embedding-748M-Vision-R2 change (`tensix_runner/models/granite_vision.py`,
`tensix_runner/granite_vision_input.py`, `tensix_runner/granite_vision_pcc.py`, `tests/test_granite_vision.py`, and
`CHANGELOG.md`, `README.md`, `docs/worker-protocol.md`, `tensix_runner/cli.py`, `tensix_runner/embedding.py`,
`tensix_runner/export.py`, `tensix_runner/models/__init__.py`) was counted on 2026-12-11 against tt-metal v0.81.1;
both columns of those rows are current.
The Granite Speech 4.1 2B change (`tensix_runner/granite_speech_pcc.py`, `tensix_runner/granite_speech_reference.py`,
`tensix_runner/models/granite_speech.py`, `tests/test_granite_speech.py` and the files it touches) was counted on
2026-12-11 against tt-metal v0.81.1; both columns of those rows are current.
The NVIDIA-Nemotron-3-Nano-4B change (`CHANGELOG.md`, `README.md`, `tensix_runner/models/nemotron_h.py`,
`tensix_runner/models/nemotron_h_export.py`, `tensix_runner/pcc.py`, `tests/test_nemotron_h.py`) was counted on
2026-12-11 against tt-metal v0.81.1; both columns of those rows are current.
`CHANGELOG.md` and `tensix_runner/cli.py` were counted again on 2026-12-11 after the bench prompt fix, the same way.
The Z-Image-Turbo change (`tensix_runner/image_api.py`, `tensix_runner/models/z_image/`, `tools/zimage/`,
`docs/zimage-export.md`, `tests/test_image_generation.py`, `tests/test_zimage_*.py` and the files it touches) was counted
on 2026-12-11 against tt-metal v0.81.1; both columns of those rows are current.
The MiniCPM5 MoE change and the shared text-sampling interface (`tensix_runner/models/minicpm5.py`,
`tensix_runner/models/minicpm5_moe.py`, `tests/test_minicpm5.py` and the files they touch) were counted on
2026-12-11 against tt-metal v0.81.1; both columns of those rows are current.
The GigaChat4 change (`tensix_runner/models/gigachat4.py`, `tensix_runner/models/gigachat4_export.py`,
`tensix_runner/models/gigachat4_moe.py`, `tensix_runner/models/gigachat4_pcc.py`,
`tensix_runner/models/gigachat4_stream.py`, `tests/test_gigachat4.py` and the files it touches) was counted on
2026-12-11 against tt-metal v0.81.1; both columns of those rows are current.
The GLM-4.6V-Flash text change (`tensix_runner/models/glm4v_text.py`, `tests/test_glm4v_text.py` and the files it
touches) was counted on 2026-12-11 against tt-metal v0.81.1; both columns of those rows are current.
`CHANGELOG.md`, `tensix_runner/models/flung.py`, `tensix_runner/models/granite.py`,
`tensix_runner/models/granite_speech.py`, `tensix_runner/models/hunyuan.py` and `tests/test_granite.py` were counted
again on 2026-12-11 after the row-major argmax fix, the same way.
`CHANGELOG.md` and `tests/test_review_fixes.py` were counted again on 2026-12-11 after the device marks, the same way.
`CHANGELOG.md`, `README.md`, `tensix_runner/cli.py`, `tensix_runner/flung_pcc.py` and `tests/test_flung.py` were
counted on 2026-12-11 after the FLUNG-8B check was added, the same way.
`CHANGELOG.md`, `tensix_runner/models/flung.py` and `tests/test_flung.py` were counted again on 2026-12-11 after the
FLUNG-8B sampler fix, the same way.
`CHANGELOG.md` and `tensix_runner/models/flung.py` were counted again on 2026-12-11 after the FLUNG-8B matmul change, the same way.
`tensix_runner/models/flung.py` was counted again on 2026-12-11 after joining two nested conditions (ruff SIM102), the same way.
`CHANGELOG.md`, `tensix_runner/models/qwen3.py`, `tensix_runner/models/qwen35.py`, `tensix_runner/models/qwen3_vl.py`
and `tests/test_review_fixes.py` were counted again on 2026-12-11 after the trace release, the same way.
`CHANGELOG.md` and `README.md` were counted again on 2026-12-11 after the FLUNG documentation fixes, the same way.
`CHANGELOG.md`, `tensix_runner/models/qwen35.py` and `tests/test_qwen35.py` were counted again on 2026-12-12 after the
Qwen3.5 final-norm fix, the same way.
`CHANGELOG.md`, `README.md`, `tensix_runner/cli.py`, `tensix_runner/device.py`, `tensix_runner/models/gemma4_memory.py`,
`tensix_runner/ops.py` and `tests/test_tensor_parallel.py` were counted on 2026-12-12 after two-chip tensor parallel was
added, the same way.
`CHANGELOG.md`, `README.md`, `tensix_runner/cli.py`, `tensix_runner/pcc.py` and `tests/test_reference_file.py` were
counted on 2026-12-12 after the greedy reference file was added, the same way.
`CHANGELOG.md`, `README.md`, `tensix_runner/ops.py` and `tests/test_decode_program.py` were counted on 2026-12-12 after
the opt-in decode matmul program was added, the same way.
`CHANGELOG.md`, `tensix_runner/models/glm47_moe.py` and `tests/test_glm47_export.py` were counted again on 2026-12-12
after the GLM-4.7-Flash decode fix, the same way.
`CHANGELOG.md`, `tensix_runner/models/speech_audio.py` and `tests/test_qwen3_tts.py` were counted again on 2026-12-12
after the Qwen3-TTS vocoder fix, the same way.
`CHANGELOG.md`, `tensix_runner/pcc.py` and `tests/test_packed_load.py` were counted again on 2026-12-12 after the
packed-reference fix, the same way.
`tests/test_families.py` was counted on 2026-12-12 when it was added, the same way.
`CHANGELOG.md`, `tensix_runner/models/chronos3_export.py` and `tests/test_chronos3.py` were counted again on 2026-12-12
after the Chronos-3 shard-layout fix, the same way.
`CHANGELOG.md`, `tensix_runner/models/__init__.py` and `tests/test_inkling2_loop.py` were counted again on 2026-12-12
after the Inkling-2 load refusal, the same way.
The Maxwell-V1-Flash change (`CHANGELOG.md`, `README.md`, `tensix_runner/export.py`, `tensix_runner/models/__init__.py`,
`tensix_runner/models/maxwell_moe.py`, `tensix_runner/pcc.py`, `tests/test_maxwell_moe.py`) was counted on 2026-12-12
against tt-metal v0.81.1; both columns of those rows are current.
`README.md` and `docs/worker-protocol.md` were counted again on 2026-12-12 after the Z-Image 1024x1024 silicon note, the
same way.
`CHANGELOG.md`, `README.md`, `tensix_runner/ops.py` and `tests/test_decode_program.py` were counted again on 2026-12-12
after the bit-exact decode mode, the same way.
`CHANGELOG.md`, `tensix_runner/cli.py` and `tests/test_bounds.py` were counted again on 2026-12-12 after the
reference-only import fix, the same way.
`CHANGELOG.md`, `tensix_runner/models/gemma4.py` and `tests/test_gemma4_moe.py` were counted again on 2026-12-12 after
the float32 residual stream, the same way.
The Ming-Image-0.2-Design change (`tensix_runner/models/ming_image/`, `tools/ming_image/`, `docs/ming-image-export.md`,
`tests/test_ming_image.py` and the files it touches, including the shared Z-Image modules) was counted on 2026-12-12
against tt-metal v0.81.1; both columns of those rows are current.
`CHANGELOG.md`, `README.md`, `tensix_runner/cli.py`, `tensix_runner/models/__init__.py`,
`tensix_runner/models/gigachat4_stream.py` and `tests/test_gigachat4.py` were counted again on 2026-12-12 after GigaChat4
layer streaming was reached from `load`, the same way.
`CHANGELOG.md`, `tensix_runner/pcc.py` and `tests/test_packed_load.py` were counted again on 2026-12-12 after the
Qwen3.5 packed-reference fix, the same way.
`README.md` and `CHANGELOG.md` were counted again on 2026-12-12 after the TT-QuietBox 2 results table, the same way.
`CHANGELOG.md`, `README.md`, `tensix_runner/cli.py` and `tests/test_four_chip_cli.py` were counted on 2026-12-13 after adding `--chips 4`, the same way.
The Z-Image VAE 1024 fix (`tensix_runner/models/z_image/vae.py`, `tensix_runner/models/z_image/_vae_plan.py`,
`tools/zimage/vae_stages.py`, `tools/zimage/conv_slices.py`, `tests/test_zimage_vae*.py`, `CHANGELOG.md`, `README.md`,
`docs/worker-protocol.md` and `docs/ming-image-export.md`) was counted on 2026-12-12, the same way.
`tests/test_pcc.py` was counted again on 2026-12-12 (its tt-metal column had been stale since f46e7e1), the same way.

1. **Line comparison.** Every line of 30 or more characters (whitespace-normalized), every line counted and duplicates
   included, of each file in the table was looked up in tt-metal v0.81.1 (its source checkout at tag `v0.81.1`,
   24,522 text files, plus the runtime tree of the `ttnn` 0.81.1 wheel, 6,665) and in
   transformers v5.13.0 (5,909), the GPTQ reference implementation
   [IST-DASLab/gptq](https://github.com/IST-DASLab/gptq) (commit `2d65066`, 41),
   [AutoGPTQ](https://github.com/AutoGPTQ/AutoGPTQ) (commit `9f7d370`, 172) and
   [llama.cpp](https://github.com/ggml-org/llama.cpp) (commit `d3c3e24`, 4,152). Of 2,854 lines
   compared, 152 are found in tt-metal's tree and 6 only in one of the other four trees. The lines found
   are license headers, import lines, calls of public APIs and common idioms.
2. **Tokens.** Each of the 38 `.py`, `.cpp`, `.h` and `.sh` files was compared with every Python, C, C++, CUDA and
   shell file of the same trees as a set of distinct 10-token sequences (comments dropped, and docstrings for Python):
   at most 16.67 % of a file's distinct sequences occur in any one upstream file (the highest is `tensix_runner/__main__.py`, closest
   to `tt-metal/.github/bug_checker/run_bug_checker.py`; a file of 1 line compared); 16 files reach 2.5 % or more. Among
   the files of class "ours" with 50 or more lines compared, the highest is 5.82 % (`tensix_runner/kv.py`).

## Adapted files

| File | Upstream | Revision | License |
|---|---|---|---|
| `tensix_runner/bfp.py` | [XylolabsInc/tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq), `tensix_bfp/bfp.py` | `d67a977` | Apache-2.0 |
| `tensix_runner/granite_vision_input.py` | [ibm-granite/granite-embedding-748m-vision-r2](https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2), `processing_modernvbert_granite_naflex_qformer.py` | `7998c8b` | Apache-2.0 |
| `tests/data/tensor.png` | [tenstorrent/tt-metal](https://github.com/tenstorrent/tt-metal), `docs/source/ttnn/ttnn/images/tensor.png` | `v0.81.1` | Apache-2.0 |

Apart from the image-grid search and the short-query rule and templates that `tensix_runner/granite_vision_input.py`
adapts from the Granite processor (rewritten, with the same results), no model code or model configuration of
another project is included.
