# Changelog

## 0.6.1 (2027-01-01)

### Changed

- The 31B Gemma 4 model on four Blackhole chips runs its decode step with one kernel for each post-norm, residual add and
  next pre-norm, on tensix-kernels v0.6.1. With `--kernels` and the default ring fabric, decode went from 22.71 to 19.24 ms
  a token against the 0.6.0 path on the same build (gemma-4-31B-it, BFP4 MLP export, 512-token prompt).
  `TENSIX_GEMMA4_TP4_DENSE_FUSE=0` selects the 0.6.0 path.
  The logits differ slightly from that path (KL 0.0004 or less, same top token at 511 of 512 positions on each of two chat
  prompts), so long greedy text can differ.

## 0.6.0 (2026-12-31)

### Changed

- TT-NN 0.85.0, with tensix-kernels v0.6.0. A four-chip line mesh descriptor ships with the runner, since the wheel
  no longer has one.
- GPT-OSS-20B on four chips adds up its prompt experts with TT-NN's native all-gather and `moreh.sum`.
  `TENSIX_085_MOE_NATIVE_GATHER=0` and `TENSIX_085_MOE_MOREH_SUM=0` select the earlier ops.

### Fixed

- `TT_METAL_ENABLE_L1_DATA_CACHE_*` variables are removed from the environment at start, with one line saying so. The
  kernels expect Blackhole's L1 data cache off, TT-NN's default.

## 0.5.4 (2026-12-31)

### Added

- `tensix-runner remove-background` runs the BEN3 BFP8 export at 1024 × 1024 on one Blackhole chip. It writes a
  transparent PNG and can also save the alpha mask. The encoder keeps its activations in DRAM to fit the full-resolution pass within L1.

## 0.5.3 (2026-12-30)

### Changed

- GLM-4.7-Flash on one and two Blackhole chips joins the attention projections into one matrix, keeps the latent cache through the prompt and folds the shared
  expert into the routed ones. It is the default with `--kernels` and tensix-kernels v0.5.3; `TENSIX_GLM47_FAST=0` selects the
  earlier path. Tokens can differ between the two.
- Nemotron-H: experts that `tensix_pack.json` lists in the format the chips use are loaded without decoding and packing them again, on one chip and
  in tensor parallel. The first load of Nemotron-3.5-Lightning-30B-A3B BFP4 takes 64 s, 671 s before. It needs tensix-kernels v0.5.3.

### Fixed

- A prompt that fills `max_seq` no longer frees the rotary table, which made the next request on the same model fail.

## 0.5.2 (2026-12-30)

### Added

- Nemotron-3.5-Bolt-74B-A9B on four chips (240 to 496 experts per layer). It needs tensix-kernels v0.5.2.
- Traced decode for Kolibri-1.1 on two chips with `--kernels`. The next token comes from the chips without a step on the host. On two Blackhole
  chips `mixed-packed` decodes 128 tokens at 57.9 tokens/s, eager decode at 6.6.

## 0.5.1 (2026-12-30)

### Added

- Qwen4 MoE: the first start keeps the packed n-gram table beside the export (`ngram-table-4bit-HASH.bin`, 11.5 GB for
  Qwen4-35B-A3B; 6.4 GB in 2 bits), and later starts load it instead of packing it again. `TENSIX_PLE_CACHE=FILE` puts it
  elsewhere. In a folder without write access or space the runner packs the table at every start.
  Qwen4-35B-A3B on two chips loaded in 558 s the first time and in 115 s after that.

### Fixed

- Kolibri-1.1 starts with `--kernels`. It needs tensix-kernels v0.5.1.

## 0.5.0 (2026-12-29)

### Added

- Qwen3.5 MoE and Qwen4 MoE exports with BFP8 routed experts load with `--kernels` (tensix-kernels v0.4.0 or later). Both
  expert matrices of a layer must have the same format. A pack stored in `TENSIX_MOE_CACHE_DIR` in the other format is not used.
- Qwen4 MoE: the n-gram table is held in BFP4 where 256 MiB stay free in each memory bank, which keeps the values of a BFP4
  export, and in 2 bits otherwise: Qwen4-35B-A3B gets BFP4 on two chips and 2 bits on one. `TENSIX_PLE_BITS=2` or `4` sets
  it. BFP4 needs tensix-kernels v0.5.0.
- Qwen3.5 MoE, Qwen4 MoE, GLM-4.7-Flash and MiniCPM5: experts that `tensix_pack.json` lists in the format the
  kernels use are copied to the chips as stored instead of being decoded and packed again, on one chip and on several.
  `TENSIX_MOE_CACHE_DIR` is not used for them. This needs tensix-kernels v0.5.0. The check of stored tiles against
  `bf16_sha256` runs in up to eight threads.
  Load times on a QuietBox 2, before and after: Qwen-AgentWorld-35B-A3B BFP8 on two chips 468 and 89 s. Measured with other
  jobs on the machine, one chip each: Qwen-AgentWorld-35B-A3B BFP4 718 and 140 s, GLM-4.7-Flash BFP4 1,602 and 83 s,
  MiniCPM5-15B-A2.5B BFP8 666 and 45 s.

### Fixed

- gpt-oss: `run` and `chat` print the model's thinking between `<think>` and `</think>` and then the answer. Until now the
  names of the sections, `analysis` and `assistantfinal`, stood in the text.
- `TENSIX_MOE_CACHE_DIR`: each set of weights now has its own subfolder. Until now two models with equal expert shapes, such as
  a model and its fine-tune, used the same files, and the second one could load the experts of the first. Packs stored by
  earlier versions are not read; delete their `layer_NN` folders.
- Qwen4 MoE: a weight file or `TENSIX_PLE_CACHE` file that has its full size but empty parts in the n-gram table is refused by
  name. Until now it loaded and gave wrong text.
- gpt-oss: when a layer fails the check after packing, its files leave `TENSIX_MOE_CACHE_DIR`. Until now the next start used them.

## 0.4.1 (2026-12-29)

### Fixed

- With four chips set up as a ring (`TT_MESH_GRAPH_DESC_PATH` naming `p300_x2_mesh_graph_descriptor.textproto`), repeated
  prompts could give different tokens. There `ttnn.all_gather` (TT-NN 0.83) sends packets over two routes and its
  completion signal over one, so the next op could read a row before all of it had arrived. On a ring the runner now uses
  `ttnn.experimental.all_gather_async`; `TENSIX_CCL_ASYNC_GATHER=0` goes back. TT-NN 0.84 has the fix. The default
  for four chips is a line, and it keeps `ttnn.all_gather`; so do the `tensix_runner.strata` runners, which open a line.
- On four chips, the check for the fused dense path no longer makes TT-NN print two `critical` lines at each start.
- A truncation or padding saved in `tokenizer.json` is now ignored. Phi-4-mini-reasoning's file cut prompts at 1,024 tokens.

### Changed

- Traced decode is now on by default on the CLI (`run`, `chat`, `bench`, `serve`, `transcribe`,
  `speak`, `act`, `forecast`, `batch_bench`, and the `strata` runners) wherever the model family
  and chip count support it. Pass `--no-trace` to run eager, or `--trace` to require trace and
  fail if unsupported. Without either switch, families that cannot trace and slow-dispatch /
  `ttsim` runs fall back to eager with a one-line notice on stderr. If a model runs out of DRAM
  beside the reserved trace region, the error tells you to retry with `--no-trace` instead of
  falling back silently. Python API defaults are unchanged.
- `run` and `chat` default to up to 2,048 new tokens when `--max-new` is omitted, or 8,192 when
  the chat template opens a thinking block, capped at the context remaining after the prompt.
  `--max-seq` remains 2,048 by default so KV cache size and startup time do not increase; pass a
  larger `--max-seq` to use more of a thinking budget. One line is printed when an answer stops at
  the token or context limit. The speed line after an answer says when its times include compiling. `bench`, speech, transcription, and `serve` keep their own limits.
- TT-Metal and TT-NN info and warning logs are hidden by default on the CLI (errors still show) by
  setting `TT_METAL_LOGGER_LEVEL=ERROR` and `TT_LOGGER_LEVEL=ERROR` before importing `ttnn`,
  unless `--verbose` is passed or either variable is already set. Python warnings are unchanged.
- On hardware, the CLI prints `Compiling kernels, only on the first run` once on stderr when the
  first device program build takes longer than five seconds.

### Added

- `transcribe` runs Cohere Transcribe 2.0 Nano, with the language detected or set with `--language`. Recordings over
  30 seconds are cut at quiet places.
- Qwen3 exports with YaRN position encoding (kanana-2-3b-instruct).
- Pebble-10M, Pebble-10M-Chat, Pebble-25M, and Pebble-25M-Chat load their BFP4 and BFP8 exports on
  the stock TT-NN path. The runner keeps Mamba2 state and causal attention history on device.
- `unlimited_svg` adds the Unlimited-SVG text decoder with DeepSeek-V2 layers and softmax-routed experts.
  The PCC reference runs the decoder code that ships with the export.
- `kanana2_o` adds the Kanana-2-O 1.3B text decoder (`kanana2_o`, `kanana2_o_text`) for text prompts.
  It uses Qwen3's decoder with sliding-window layers (default RoPE),
  full-attention layers (YaRN), and tied embeddings.
- `qwen3_omni_moe` adds the dots.scribe text decoder (`qwen3_omni_moe`, `qwen3_omni_moe_text`) for
  text prompts. It uses per-head q/k RMSNorm, plain RoPE for text, and
  softmax-routed SwiGLU experts with float32 router logits on the stock TT-NN path. The PCC
  reference uses `Qwen3MoeForCausalLM`. Trace, `--kernels`, multi-chip and speculative decoding are refused.

## 0.4.0 (2026-12-28)

Needs tensix-kernels v0.4.0 for the two new kernel paths.

### Added

- Four chips decode the `bfp4-packed` exports of Qwen3.8-27B and Muse-Glimmer-1.5-30B and the `bfp8-packed` export of
  Muse-Glimmer-1.5-30B with fused all-gather and RMSNorm. The runner checks the export, the mesh links and the free L1
  at load. The path is on by default and `TENSIX_TP4_DENSE_CCL=0` turns it off ([guide](docs/dense-tp4.md)). Its tokens
  can differ from those of v0.3.1.
- Nemotron-3-Nano-4B and Nemotron-3-Nano-30B-A3B read prompts through Mamba-2 in chunks on one chip, by default.
  `TENSIX_MAMBA_CHUNK_PREFILL=0` turns it off.
- The load prints which kernels are active: `KERNELS` for every model, and `DECODE_PATH` with the reason for the dense
  four-chip models, also when an export takes the stock path.
- `serve` loads the supported four-chip dense text exports through the framed worker.

### Changed

- `bench` reads three passages of English prose in turn instead of one repeated sentence, prints the median and the
  range, and takes your own text with `--text FILE`. Its figures don't compare with those of earlier versions.
- Traced dense four-chip decode reserves 96 MiB of trace space by default.

### Fixed

- `tensix-runner speak` refused every Qwen3-TTS export at load with "Qwen3 does not support rope_scaling.interleaved".
  This affected v0.2.0 to v0.3.1.
- The loaders of the image, speech and vision models copy their weights into ordinary memory before the upload too.
  0.3.1 did this for the text models.
- One owner ends trace captures and releases unpublished traces. After a failed dispatch the four-chip model is closed.
- BOS and EOS stored as `AddedToken` objects are read.
- Qwen4 chat prompts use the native segment format, and FLUNG uses its configured chat marker IDs.

## 0.3.1 (2026-12-28)

### Fixed

- Loading a model on one or more chips could hang in the kernel on a host with IOMMU address translation on. TT-NN
  pins the memory that it uploads there, and it pinned parts of a mapped weight file. Weights are now copied into
  ordinary memory before the upload.

## 0.3.0 (2026-12-27)

### Added

- `raon1`: Raon-1-nano (`raon1_nano`), on the stock TT-NN path, checked on ttsim only and not yet on a chip: four residual streams mixed per token around every branch, per-layer embeddings, delta attention with a separate write gate and a low-rank decay on `models/kda.py`'s recurrence, and latent attention without position encoding. The PCC reference is the export's own modeling code in float32. The code also covers Raon-1-mini (`raon1_mini`: SiTU gating, 128 routed experts, the reasoning-effort vector) in its `bfp4m-packed` export; an export without a `quant4.json` is refused. Trace, `--kernels`, multi-chip and speculative decoding are refused.
- `kda`: prompts run 512 rows at a time, so the float32 scratch no longer grows with the prompt.
- `decode_batch`: the next token for up to 32 separate conversations in one step, for Qwen3, Llama and Mistral on
  `load(..., max_users=N)`. Each user has a KV cache of its own; `prefill(tokens, slot=u)` fills it. With `--kernels` this
  needs a tensix-kernels checkout whose LM head takes several rows. Other model families refuse `max_users` above 1.
- `python -m tensix_runner.batch_bench` measures it and compares its tokens with one user at a time.
- From 2 users on, Qwen3 on one Blackhole chip prepares and joins its attention heads with two fused kernels, if the
  tensix-kernels checkout has `attention/batch_prep.py` (v0.3.0). The tokens are the same. Qwen3-4B decodes 9% faster
  with 2, 4 or 8 users, 7% with 16 and 5% with 32. `TENSIX_BATCH_QKV_PREP=0` turns it off.

### Fixed

- `export`: an LM head that `quant4.json` lists by tensor name, under `formats` or `extra`, is read at that format. It was read as BF16.

## 0.2.1 (2026-12-22)

### Added

- Text decoders of three document and vision models, for text prompts only: PaddleOCR-VL-1.8 (`paddleocr_vl`) on the
  Llama decoder, and Granite Docling v2 (2b and 500m) and Granite Vision 5.0 (4b) on the Granite decoder. Images are not
  read: the vision tower, projectors and MTP layers stay unloaded.
- `Export` reads a `quant4.json` that lists its matrices by tensor name under `formats`.
- `ling3`: Ling-3.0-tiny (`model_type` `bailing_hybrid`) on one chip, on the stock TT-NN path: Kimi Delta Attention with a decay per key channel as batched float32 matmuls (`models/kda.py`), GLM-4.7-Flash's latent attention with a gate per head and values narrower than the keys, and MiniCPM5's experts behind a group-limited router with float32 logits. The two latent-attention matrices whose BFP blocks were formed in another row order are reordered at load and in `check`. The PCC reference is a float32 PyTorch restatement of the export's modeling code and flash-linear-attention 0.4.2. Trace, `--kernels`, multi-chip and speculative decoding are refused.
- `mobilellm_r2`: MobileLLM-R2-2.5B and its base model (`model_type` `mobilellm_r2`) on one chip, on the stock TT-NN path: the fused q, k, v and output-gate matrix, RMSNorms without a scale over each head, gated residuals, interleaved rotary pairs, and decode attention with float32 scores (TT-NN's decode op keeps them in bf16). The PCC reference is the export's own modeling code. Trace, `--kernels`, multi-chip and speculative decoding are refused.

### Changed

- With `--kernels` on one chip and a tensix-kernels checkout newer than v0.2.0, a packed matrix can upload its stored
  tiles instead of being packed again. This applies when its values are used as stored and its tiles were checked on that
  read; gate and up matrices that the kernels fuse are included. Matrices joined or changed on the host, loaded in another
  format or read again are packed as before. Two Muse-Glimmer-30B layers
  load in 5.5 s instead of 14.5 s; the uploaded bytes are the same.

### Fixed

- `inkling2_loop` (Inkling-2-Mini, Tess-4.5-26B-A3B) swapped the gate and up columns of every expert and gave wrong
  text. The exports store the up columns first and need no change. The same code runs TML-d24-varloop-research. The fix
  is checked on Blackhole ttsim with small random models of the first two; real weights have not run on a chip since.
- `ling3` refuses exports with one expert per token, whose weight upstream does not normalize.
- `paddleocr_vl` refuses a config if any of its RoPE fields asks for a scaled RoPE.

## 0.2.0 (2026-12-22)

### Added

- Text decoders: Nanbeige4.3-3B (`nanbeige`, a looped Llama with a KV cache per loop), Muse-Glimmer-30B and 1.5-30B
  (`muse_glimmer`), Mixtral (`mixtral`, softmax-routed experts in BFP4 or BFP8), Spark-X2.6 (`spark2_5`) and
  Qwen2.5-1M's dual-chunk attention (`qwen2`). `gpt_oss` loads 128-expert gpt-oss-120b exports.
- Image prompts (`--image`) for Qwen3.5, Qwen3.6, Qwen4 MoE and Gemma 4 exports that carry vision weights, and audio
  prompts (`--audio`) for Gemma 4 exports with audio weights.
- `tensix-runner minimax-h3-image` for the pruned MiniMax-H3-Image DiT and its ViT VAE. It has run on the host and
  against a mock TT-NN only.
- `whisper` takes the 80-mel tiny, base, small and medium checkpoints.
- `lfm3` decodes with a captured trace (`--trace`).
- `qwen35` runs ternary (`tq2`) projections, with an optional Hadamard rotation, through tensix-kernels.
- `generate` reads `tiktoken.model` when an export has no `tokenizer.json`.
- `uv.lock` pins every package for Linux x86_64 with Python 3.12, and `scripts/install.sh` installs from it.
- `aion`: Aion Instruct (`aion_instruct`, Aion-1.0-Instruct-2.3B) on Qwen3's decoder layer with sliding-window and full-attention layers, one RoPE table set per layer kind (YaRN with its attention factor on the full layers), a shared `rope.yarn_inv_freq` that GPT-OSS now uses too, and a PCC reference from the export's own modeling code.
- `hy_v3`: Tencent HY-V3 MoE (Hy-MT3-30B-A3B) on one chip: Qwen3's attention, a dense first layer, and MiniCPM5's sigmoid router with HY-V3's `expert_bias`, `router.gate` and `shared_mlp` names, a DRAM budget check before upload, `pcc --routes`, and a transformers `HYV3ForCausalLM` reference that decodes only the truncated model's tensors.
- `flint`: flint (`model_type` `flint`) on one chip: Qwen3-style attention with learned per-head sinks, RoPE and a sliding window on `sliding_attention` layers and no positional encoding on `full_attention` layers, a dense SwiGLU in `mlp_only_layers` and elsewhere a sigmoid top-k MoE (no expert bias, renormalized) with an ungated shared expert, on the stock TT-NN path. The packed export's `mlp.experts.gate_up_proj`/`mlp.experts.down_proj` declarations apply to each expert's stored matrices. The PCC reference is Transformers' native `FlintForCausalLM` in FP32, truncated to the layers under test; `pcc --routes` checks flint's routers. Trace, `--kernels` and speculative decoding are refused.
- `kormo`: KORMo's text decoder (KORMo-Web-11B, a LLaVA-OneVision checkpoint) on the shared Llama decoder with its `pre_attention_layernorm`/`pre_mlp_layernorm` names and `language_model.lm_head`, and a Transformers Llama PCC reference with the norms renamed. The vision tower is not loaded.
- `lfm3`: LFM2 checkpoints (`model_type` `lfm2`, KV1-1.2B) on the LFM3 blocks: full attention without the per-head gate, `q_layernorm`/`k_layernorm`/`out_proj` names, LFM2's feed-forward width rule, device sampling, and a native `Lfm2ForCausalLM` PCC reference.
- `tensix_runner.strata`: added `FABRIC_1D_RING` support, fused hardware-FPU KDA recurrence (`bh_kda_fast`), dual-NOC `reduce_add_rmsnorm_v2` / `reduce4` mesh reductions, `mhc_inject_reduce4`, MLA Q/KV prep/pack, fused clamped SwiGLU and `gated_add`, per-chip vocabulary argmax (`local_max16`), direct-logits group routing, and `gu_ps` gate-up split prepacking across `bh_tp4_ops`, `bh_kda_mla`, `qwen38_runner`, `ling32_runner`, `glm53_runner`, and `prepack_bfp4_bh_ep4`.
- `gpt_oss`, `nemotron_h`, `qwen4_moe`, `gemma4`, `qwen3`, `chronos3`: wired fused `down_fast` residual and weighted `down_bias`, 1D program-configured FP32 routers, hoisted decode RoPE embeddings, fused QKV/O biases into `fast_linear`, removed redundant routing group guards in `nemotron_h`, added multi-chip `FastHead` and head-sharded `Qwen3Layer` attention, smart `L1` residual routing for `gemma4`, and `chronos3` batched SiLU and intermediate deallocation.
- `tensix_runner.strata`: added four-chip Blackhole `TP4+EP4` (plus `TP2+PP2` and `PP4`) Strata runners, ops, and weight packers for Qwen3.8-Flash-Next (`qwen38_runner`), Ling-3.2-air (`ling32_runner`), and GLM-5.3-Flash (`glm53_runner`), backed by configurable path helpers (`paths.py`), Megatron `TP4+EP4` ops (`bh_tp4_ops`), KDA/MLA/mHC blocks (`bh_kda_mla`), and store packers (`pack_qwen38_full`, `transcode_ling32_strata`, `pack_glm53_mckp`, `prepack_bfp4_bh_ep4`, `prepack_glm53_bh_ep4`).
- Multi-chip head-sharded attention (`gemma4`) and local per-chip top-1 LM head reduction (`qwen3`), `FastHead` BFP4 scan with `share=0.50` and exact BF16/FP32 rescoring (`kernels`, `gpt_oss`), `mhc_mega` L1 `hyper`/`live_out` routing (`qwen4_moe`), L1 `GatedAttention` output projection (`qwen35`), single-pass sparse `k=32` top-p embedding estimate (`flung`), and horizontal QKV fusion with intermediate deallocation (`chronos3`).
- Multi-chip tensor-parallel `fast_linear` packing (column-sharded and row-sharded MLP `down_proj` with `all_reduce`),
  native `bfloat8_b` banked MoE support (`gemma4_moe`, `gpt_oss_moe`), grouped `relu2` MoE prefill (`nemotron_h`),
  fused shared-expert scalar multiplication (`qwen4_moe`, `qwen35_moe`), overlapped GDN conv+decode (`qwen35`), and
  persistent noise buffers / skipped intermediate argmax in traced `flung` decoding.
- MoE, speech, diffusion, and hybrid decode fast paths: `gpt-oss-20b` cached banked BFP4 MoE pack + `moe_fast` (`swiglu_oai`,
  `gu_bias`, `kblock`, `cpb=4`, `xrows=1`) + single-launch `attention_prep_grouped`/`gated_join_grouped`
  + `sliding_attention` `k_chunk_size=128` + L1 `down_bias` fusion + `--trace`; `Nemotron-H` banked
  `moe_relu2` + `fast_rmsnorm.gated_group_rmsnorm` + 52-layer L1 fused-residual decode + `--trace`;
  `Qwen3-TTS` dual-stack (`talker` + `code-predictor`) persistent-buffer trace capture; `Whisper`
  decoder trace capture; `FLUNG-8B` traced denoising with 2-tier `top_p` over systolic GEMM; and
  `MiniCPM5` `moe_fast` decode routing.
- Multi-bank dense linear, MLA, and norm fusion fast paths: `ShardedWeight` upgraded to `fast_linear` across Qwen3.5/Qwen4 dense
  projections, fused GDN `[in_proj_qkv | in_proj_z]` single projection, tuned `gate_up_fast` (`cpb<=4`,
  `xrows=1`) with L1 decode intermediates, `FastHead` format-aware `bfloat8_b` HiFi4 scan for BFP8 heads,
  Gemma 4 fused post-norm+residual+scalar and single-op router norm (`K <= 4096`), GLM-4.7-Flash absorbed
  MLA with traced decode, FLUNG 2-tier `top_p` candidate ladder, and default format fallback for
  `qwen35_moe` exports without `quant4.json`.
- Wired `dense_reader.fast_linear` (subblock-major TRID-ring GEMV + fused interleaved SwiGLU/GeGLU + overlapped
  residual), `dense_reader.fast_rmsnorm`, `attention_prep(heads_per_core=attn_hpc(...))`, and `lm_head_topk.fast_head`
  into the `--kernels` path across Llama/Qwen3, Qwen3.5/Qwen3.6/Qwen3.8/Qwen4, Gemma-4, Nemotron-H, and GLM-4.7.
- Enabled TT-NN trace capture (`--trace`) for Qwen3.5 (`qwen35`), Qwen4 MoE (`qwen4_moe`), Gemma-4 MoE
  (`gemma4_moe`), and Nemotron-H (`nemotron_h`).
- Fixed Nemotron-H `--kernels` decode (`sdpa_decode` DRAM Q + `gated_join(gate=None)`), Sico-GUI-9B mixed `q/k/v`
  and `a/b` formats under `--kernels`, and unmarked device tests (`@pytest.mark.device`).
- `--chips 4` on `pcc`, `run`, `chat` and `bench`: tensor parallel over four visible chips as one 1 x 4 mesh (1D
  fabric, with a 1 x 4 descriptor such as `p300_x2_mesh_graph_descriptor.textproto`). Each matrix keeps a quarter of
  its output columns when the width is divisible by 128; other widths and the KV cache stay replicated. On four
  Blackhole chips of a TT-QuietBox 2 (2 x p300c, stock clocks, traced plain decode, batch 1, TT-NN 0.83.0),
  gemma-4-31B BFP8 reaches 1391.05 tok/s prefill (pp512) and 15.58 / 14.57 tok/s decode (tg128 at depth 0 / 4096,
  226.1 W, 14.56 J/tok) with layer PCC 0.999991 or higher on layers 0, 30 and 59 and greedy 31 of 32 equal plus
  1 bf16 tie (0 other differences); gemma-4-31B BFP4 reaches 1398.69 tok/s prefill and 15.86 / 14.80 tok/s decode
  (220.2 W, 13.96 J/tok) with layer PCC 0.999990 or higher and greedy 32 of 32 equal.
- README: measured results on a TT-QuietBox 2 for six models (Qwen3-4B, Llama-3.1-8B, Qwen3.5-9B, gemma-4-12B,
  gemma-4-26B-A4B and gemma-4-31B on two chips), each row linked to its model card.
- Automatic layer streaming for a whole GigaChat4 folder that does not fit device DRAM; streamed
  layers are uploaded from the host on each prefill and decode step.
- Maxwell-V1-Flash (`maxwell_moe`): MoE decoder with the 4-stream Sinkhorn mHC, the HC head and sigmoid routing with
  expert bias, for contexts up to 2048 tokens (greedy; `--kernels` and trace are refused). The full BFP4 export's
  greedy 8 equals transformers (8 of 8 steps) on a Blackhole p300c chip.
- `pcc --greedy N --reference FILE`: transformers' greedy reference is read from FILE when it was made for the same
  export, prompt, step count and overrides (anything else is refused), and written there otherwise;
  `--reference-only` writes it without opening a device, so a model whose float32 reference does not fit the device
  host's memory can take its reference from a larger host.
- `--chips 2` on `pcc`, `run`, `chat` and `bench`: tensor parallel over two visible chips as one 1 x 2 mesh (1D
  fabric). Each matrix keeps half of its output columns, whole tiles, on each chip; the products are gathered
  over the chips' Ethernet links; the rest is replicated. Gemma 4's DRAM plan counts each chip's share. On the two chips
  of a Blackhole p300c, gemma-4-31B BFP8 (too large for one chip) matches transformers per layer (PCC 0.99998 or
  more on layers 0, 30 and 59) and in full-model greedy 32 (32 of 32 steps).
- Ming-Image-0.2-Design (`bailingmm_moe_v2_lite`): the multimodal conditioner, connector, DiT and VAE on the device
  through `image` and the worker's `image_generate` frames (RGBA PNG, guidance 0 to 1, 12 steps by default), sharing
  Z-Image's Philox noise, schedule and pixel packing; compared per layer on Blackhole and Wormhole ttsim and end to end
  on a reduced copy on Blackhole ttsim (final latent PCC 0.99998, RGBA PCC 0.99995, PSNR 49.7 dB).
- GLM-4.6V-Flash text decoder (`glm4v_text`): BFP8 and BFP4 exports with device sampling (`top_k` 1 to 32); the BFP8
  export's full-model greedy 8 equals transformers on Blackhole ttsim.
- GigaChat4 (`gigachat4`): GigaChat4-37B-A4B and its base with MLA and sparse attention, BFP8 and mixed BFP4 exports,
  ChatML reasoning prompts and device sampling; `pcc --prompt-ids` and `--attention-keys`. On Blackhole ttsim the mixed
  BFP4 export's full-model greedy 8 equals transformers on 5 of 8 prompts; prompts 1 and 3 split at near-ties one bf16
  step apart, and prompt 7 at an exact tie in the reference. The checkpoint is under the Noncommercial License 1.0.
- Chat templates render with Jinja loop controls, as transformers renders them.
- MiniCPM5 MoE (`minicpm5_moe`): MiniCPM5-15B-A2.5B with sigmoid routing and expert bias, BFP8 and BFP4 experts, and
  device sampling; compared on layers 0, 1 and 27 on Blackhole and 0 and 1 on Wormhole ttsim, and with full-model greedy 8
  equal to transformers on Blackhole ttsim (BFP8 export).
- One text-sampling interface for `run`, `chat` and the worker's `generate`: the flat `temperature`, `top_k` and `seed`
  fields gain `top_p` and `do_sample` (the export's `generation_config.json` values for fields left out), and each
  family draws on the device with its own sampler. LFM3 requests behave as before.
- Z-Image-Turbo (`z_image_turbo`): caption encoder, DiT denoiser with Philox noise and the flow-matching schedule, and
  VAE decoder on the device, through `image` and the worker's `image_generate` frames with queued-job cancellation;
  compared on Blackhole ttsim with a full 256x256, 2-step image against the CPU reference (latent PCC 0.9997, RGB PSNR
  43.4 dB) and, on a reduced bundle, with identical pixels from the worker and `image`.
- `pcc FLUNG-EXPORT --greedy N` compares N denoising steps of the first reply block with the export's own
  FlungModel and sampler in float32 (teacher-forced: the device runs transformers' recorded inputs), counting argmax
  agreement at the 128 positions and the logits PCC of each step; with all 64 steps it also compares the committed
  block. The generic path loaded FlungModel as a causal LM without its code and exited 1. The check imports and runs
  the export's own Python (FlungModel and generation_flung.py, as transformers' trust_remote_code does), so run it
  only on exports you trust.
- NVIDIA-Nemotron-3-Nano-4B (`nemotron_h` dense blocks): the ReLU-squared MLP mixer (`-` in the schedule) and Mamba-2
  geometry read from the config (96 heads of 80 channels, chunk 256); heads that are not tile-wide use the stock
  on-device scan under `--kernels`, and the stock convolution keeps fp32 taps on Wormhole. Compared per layer on
  Blackhole and Wormhole ttsim and with full-model greedy 8 equal to transformers on Blackhole ttsim (BFP8 export).
- Granite Speech 4.1 2B (`granite_speech`): Conformer encoder with its CTC branch, Q-Former projector and Granite
  decoder on the device, transcribing 30-second windows greedily or sampled through `transcribe` and the worker's
  `transcribe` frames; compared per layer on Blackhole and Wormhole ttsim and with a full-model transcription of one clip
  equal to transformers on Blackhole ttsim (BFP8 export).
- granite-embedding-748m-vision-r2 (`granite_vision`): bidirectional ModernBERT text encoder, SigLIP2 NaFlex vision tower
  with its Q-Former, and single- or multi-vector embeddings through `embed` and the worker's `embed` frames; compared on
  Blackhole ttsim (full model for texts, 4 of 27 vision layers for images). On Wormhole ttsim one token of a 208-token
  document drifts in text layers 10-21 (PCC 0.964); the cause is not known.
- Parakeet TDT 0.6B v3 (`parakeet_tdt`): FastConformer encoder and greedy token-and-duration decoding on the device for
  exports whose matrices are FP32 rounded to 9 mantissa bits, through `transcribe` and the worker's `transcribe` frames;
  compared per layer on Blackhole and Wormhole ttsim and with full-model transcriptions equal to transformers on two clips
  on Blackhole ttsim.
- Packed exports (`tensix_pack.json` from `tensix_bfp.packed`) load for every family except inkling2_loop, Cohere
  Transcribe and Kandinsky-ImageSR (which refuse them): `Export.get` and `part` decode the BFP4/BFP8 tile records band
  by band to the unpacked export's bf16 grid, `shape` and `dtype` read the record, and `pcc` builds its reference from
  the decoded tensors (Chronos-3's reference refuses a packed export); records and shards are strictly enforced.
- LFM3 (`lfm3`): LFM3-1.7B and the text decoder of LFM3-Omni-2B, with the gated short convolution and its decode
  state, full and sliding-window attention with device RoPE, and greedy and seeded sampling in `run`, `chat` and the
  worker; compared per layer on Blackhole and Wormhole ttsim and with full-model greedy 8 against transformers on
  Blackhole ttsim (BFP8 exports).
- Worker `transcribe` (Whisper) and `speak` (Qwen3-TTS) requests that share the CLI's inference paths, with an
  optional `audio_start` frame that marks when the work began.
- Qwen4 MoE (`qwen4_moe`, `qwen4_moe_text`) decoder with 4-stream manifold Hyper-Connections (mHC), sigmoid-gated
  Gated DeltaNet (forwarding `cold_os=True` when supported), Per-Layer Embedding (PLE) with INT2-b32 sidecar
  tables and dilated causal conv ring, fused `[q | gate | k | v]` full-attention projection, and optional
  `tensix-kernels` integration (`mhc.mega` single-dispatch with fused router and cross-layer inject fusion,
  `mhc.mhc4`, `moe.moe_fast`, `moe.router_fused`, `attention.prep_kv`, `lm_head_topk.fast_head`, `ple`, and
  sigmoid `gated_delta`).
- Gemma 4 / MedGemma-2 grouped MoE prefill reuse, `--bfp4-lofi` and `--head-lofi` LoFi math fidelity controls on
  `bfloat4_b` projections, and `--topk-swar` SWAR top-k forwarding to `dense_reader`.
- GR00T-N1.7-3B (`Gr00tN1d7`) vision-language-action policy runner with zero-RM pure-TILE AlternateVLDiT and
  `tensix-runner act` CLI command (`--eid`, `--profile safe|lofi|turbo`, `--trace`), plus Eagle-backbone
  `Gr00tEagleDiT` (`Gr00tN1d6`, `Gr00tN1d5`, `GR00T_N1`) covering GR00T-N1.6-3B, GR00T-N1.5-3B, and GR00T-N1-2B.
- Cohere Transcribe 2.0 and 2.0-Nano (`cohere_asr_v2`, `cohere_transcribe_v2`) Conformer ASR runner with native BF16
  subsampling, `SingleBucketTrace` explicit-release trace lifecycle, 10 ms word-timestamp alignment heads, and
  auto-LID prompt builder.
- Kandinsky-ImageSR-2.0 (`kandinsky_sr2`, `kandinsky_imagesr_2`) 1-step flow-matching visual super-resolution DiT
  runner with baked per-timestep modulation tables, static 3D RoPE, and pre-permuted `(ph, pw, C)` output layer.
- LemonDecider-4B-preview (`lemondecider`, `lemon_decider`) prefill-only hybrid Gated DeltaNet + bidirectional
  attention decision classifier with zero KV cache, BFP8 GDN gate retention under BFP4, and on-device 255-option
  BF16 readout.
- FLUNG-8B (`flung`) semi-AR flow-matching Text-DiT runner with 34 gated AdaLN blocks, fused HiFi4 AdaLN and
  `addcmul` residual gates, exact SDPA and Q/K RMSNorm, hybrid `p2_pareto` precision detection, 15/32/64-NFE
  denoising schedules, paired 1-axis RoPE, deterministic SDE backtrack + Euler jump sampling, and optional
  `tensix-kernels` (`flung_kv_write`, `flung_swiglu_split`, `flung_mod_split6`) integration.
- Inkling-2 / Varloop (`inkling2_loop`, `inkling2_loop_text`): `export.json` loading, matrix checks and the host
  building blocks (block attention residuals, cross-pass controllers, `--passes`). The looped text model runs on
  Blackhole through `run`, `chat`, `bench` and the worker.
- A stdin/stdout worker (protocol 1) with model loading, token streaming and cancellation.
- The Llama family (Llama 3.x, Mistral): the Qwen3 decoder without q/k norms, with Llama 3 RoPE scaling where the
  config declares it.
- Qwen2.5 dense (Qwen2.5-7B-Instruct): the Qwen3 decoder with a biased qkv projection and no q/k norms; Qwen2.5-14B
  needs Blackhole.
- gemma-4-12B (Gemma 4's unified text model): keys as values and one KV head on its full-attention layers, no
  per-layer inputs.
- GLM-4.7-Flash exports with latent attention and routed experts.
- Granite dense models with embedding, attention, residual and logit scaling from the export.
- Ministral 3 text on the Llama decoder with YaRN and position-dependent query scaling.
- gpt-oss-20b BFP4 exports with YaRN, attention sinks and routed experts.
- Qwen3.5 MoE text exports with routed experts and a sigmoid-gated shared expert, using `--kernels`.
- Gemma 4 31B and 26B-A4B BFP4 exports, with routed experts on 26B-A4B.
- Phi-4 exports on the Llama decoder with LongRoPE for Phi-4 Mini and the Jinja `generation` tag in chat templates.
- Nemotron-H BFP4 exports with Mamba-2, attention and routed experts.
- Hunyuan dense exports. If `quant4.json` is absent, the loader takes each decoder matrix's format from its stored values.
- Qwen3-VL 4B and 8B BFP4 exports accept text and a still image as input and generate text.
- The worker's `generate` takes an optional `image` path for Qwen3-VL and expands the prompt's one image
  placeholder; `hello` lists the worker's `features`.
- Forecast independent time series from CSV with Chronos-3 using `tensix-runner forecast`.
- The worker accepts Chronos-3 exports and `forecast` requests with cancellation and advertises `"forecast"` in `hello.features`.
- Qwen3 text embedding exports with `tensix-runner embed` and the worker's `embed` feature.
- Whisper large-v3 and large-v3-turbo transcribe WAV audio in 30-second windows with `tensix-runner transcribe`.
- Qwen3-TTS 12 Hz CustomVoice, VoiceDesign and Base exports synthesize speech to a WAV file with `tensix-runner speak`.
- RLDX-1.1 GR-1 policy exports run observations with `tensix-runner policy`; host checks and reference scripts cover
  the packed weights and policy stages.

### Changed

- `scripts/install.sh` needs uv and syncs `.venv` to `uv.lock` exactly, so packages the lock does not list are removed
  from an existing `.venv`.
- `tokenizers` must be 0.23 or newer and below 1.0, which drops the calls the runner uses.
- Decode matmul programs are on by default on Blackhole in a bit-exact mode: `TENSIX_DECODE_PROGRAM` unset or `exact`
  takes K in blocks of 2 tiles, the blocking of TT-NN's own program for these matrices, so the outputs equal TT-NN's bit
  for bit (largest difference 0 over 12 matrix shapes in both formats, 24 cases, on Blackhole; Qwen3-4B's greedy tokens,
  KL and top-1 unchanged) while the spread over 32 to 48 cores still saves time: Qwen3-4B tg128 38.8 to 44.8 tok/s
  (`bfp4-packed`) and 38.4 to 42.2 (`bfp8-packed`), Llama-3.1-8B BFP4 32.4 to 35.3. Elsewhere (Wormhole) the default
  stays TT-NN's program. `fast` (or `1`) is the earlier opt-in with blocks of up to 8 tiles; `off` keeps TT-NN's
  program; any other value is refused.
- `TENSIX_DECODE_PROGRAM=1` (opt-in): decode rows (one tile row of activations) against an interleaved DRAM matrix
  that narrows or keeps the row's width (attention output, MLP down), or widens it to at most 192 tiles (fused q/k/v
  of the smaller models), run as a 1D multicast over 32 to 48 cores instead of TT-NN's default, which puts such a
  matrix on one core per output tile, each reading all of K. Same fidelity and accumulation (HiFi4, fp32): on a
  Blackhole p300c chip, Qwen3-4B's MLP down projection takes 53 us instead of 189 us (BFP4), and traced tg128 at
  depth 0 rises from 39.8 to 58.6 tok/s (BFP4), 39.0 to 51.7 (BFP8) and 40.4 to 55.7 (bfp4-mlp); Mistral-7B-v0.3
  BFP4 34.4 to 46.0, Qwen3-8B BFP4 30.7 to 36.8, gemma-4-12B-it BFP4 18.0 to 21.4. It is off by default because the
  different rounding order measurably moves the output: over 128 teacher-forced decode steps of Qwen3-4B BFP4, the
  device's KL from float32 transformers rises from 0.00082 to 0.00092 and its top-1 agreement falls from 1.000 to
  0.984. Wider matrices (MLP gate and up, larger fused q/k/v, LM heads) keep TT-NN's default either way.
- FLUNG-8B keeps TT-NN's matmuls under `--kernels` and takes only the fused KV write and modulation kernels
  from tensix-kernels. The dense reader is built for one-row decode; on FLUNG's 128-row denoising blocks it made
  the 34-layer forward 124 ms against 74 ms (Blackhole p300c, bfp4). With TT-NN's matmuls and the fused kernels a
  forward is 65 ms, and a 64-step block after a 512-token prompt takes 5.5 s (23.1 s without `--kernels` when top-p
  sorted all 151,936 logits); without `--kernels` the block is now 6.0 s at that depth but grows with the context,
  since the cache is concatenated at every step.
- Pin TT-NN to 0.83.0 and SFPI to 7.96.0.
- On TT-NN 0.83.0, the Qwen3-0.6B BFP4 greedy check matches 7 of 8 tokens against 8 of 8 on 0.81.1. At the second
  generated token the BF16 head logits of the top two tokens are exactly equal (14.6875); 0.83.0 picks 6172, while
  0.81.1 and transformers in BF16 and FP32 pick 6200. TT-NN 0.83.0's attention keeps an exact FP32 row maximum, which
  moves these two logits to the tie.

### Fixed

- `qwen3` applies the text config's RoPE scaling before it builds its tables, and `qwen2` shards the q/k/v weights and
  biases across chips under `--chips`.
- gpt-oss attends all query heads in one decode call without `--kernels`. The 8-head calls it made before used TT-NN's
  approximate exponential; on ttsim the single-key decode error goes from 2.4 % to 0.59 %.
- gpt-oss reserves at least 256 MiB for its decode trace. `--trace` failed at the 64 MiB default.
- GLM-4.7-Flash keeps its MoE router replicated under `--chips 2` and `--chips 4`.
- Z-Image-Turbo's VAE (shared by Ming-Image) decodes 1024x1024 correctly on Blackhole silicon. With 32-row height
  slices and the activation block height left to TT-NN, the decoder's first convolution (16 to 512 channels on a
  128x128 map) gave wrong output (PCC 0.48 against PyTorch; 0.99999 with a block height of 32 or 8-row slices), so
  every 1024 image was noise. The 1024 decoder now admits only 8-row slices; with each stage fed the reference input,
  all 136 stages agree at PCC 0.99996 or better, and a held-out prompt's 1024 image has a PSNR of 24.8 dB to BF16
  (8.7 dB before). The 256 path is unchanged. `tools/zimage/vae_stages.py` and `tools/zimage/conv_slices.py` check the
  decoder stage by stage and one convolution against PyTorch.
- `pcc` builds the transformers reference of a packed Qwen3.5 export: a text-only model class now gets the text part
  of a composite config, as `Auto*.from_pretrained` gives it (before, `Qwen3_5Config` had no `vocab_size`).
- Chronos-3 exports load whatever shard layout their index describes. A repacked release (every Chronos-3 `*-packed`
  folder) keeps its tensors but moves them to new shard names, and the loader refused it for not using the original
  names; a shard must still hold exactly the tensors the index puts in it.
- `pcc` builds the transformers reference of a packed export whose family loads through an Auto class (most
  causal LMs). That load has no checkpoint path, and transformers 5 stops
  `AutoModelForCausalLM.from_pretrained(None, ...)` at `os.path.isdir(None)`; the config's own model class now loads
  the decoded tensors, and a config without a transformers model class is refused by name. A packed copy of a
  synthetic export gives exactly the unpacked export's logits.
- `pcc --reference-only` runs on a host without TT-NN, as documented: the text check imported TT-NN before it reached
  the reference-only branch.
- Gemma 4 keeps its residual stream in float32 between layers and rounds it to bfloat16 only as the input of a norm or a
  matrix. In bfloat16 the rounding added up over the depth until gemma-4-12B-it's greedy decoding left transformers' on
  Blackhole: greedy 32 now has 31 equal steps and 1 tie within bf16 (BFP4, was 30 + 1 tie + a 0.34-logit difference) and
  32 of 32 (BFP8, was a 2.7-logit difference at step 10). Keeping float32 from layer 36 on alone changed nothing.
  gemma-4-31B BFP8 on two chips stays within the tie rule (31 equal steps and 1 tie within bf16, 32 of 32 before) and
  gemma-4-E2B gives 32 of 32. Decode is 1 to 2 % slower and prefill 3 %.
- Qwen3.5-family prefill (Qwen3.5, Qwen3.6, Qwen3.8 and their MoE exports) runs again: it borrows Qwen3's greedy
  pick, which now norms through `_norm_final`, and that method was not borrowed (AttributeError at the first
  prefill).
- Qwen3-TTS speaks utterances longer than about 5 s, and keeps speaking on one device: the vocoder's convolutions keep
  their sliding-window configuration in DRAM (`Conv2dConfig.config_tensors_in_dram`). In L1_SMALL, where TT-NN puts
  it by default and keeps it with each cached program, `speak` ran out of memory for a 4.6 s utterance, and a device
  reused across utterances (the worker) ran out after a few lengths. On a Blackhole p300c chip, 0.6B-CustomVoice
  BFP4 now speaks a 27 s utterance, and 0.6B-Base BFP4 five voice-cloned utterances of 3.8 to 11 s in a row on one
  device.
- GLM-4.7-Flash decodes again: its MLP took SwiGLU's fidelity choice without the `bfp4_lofi` flag SwiGLU gained for
  Gemma 4, and stopped with an AttributeError at the first decode step.
- A traced decode is released when a prompt is prefilled (Qwen3 and the families built on its decoder, Qwen3.5,
  Qwen3-VL) and captured again at the next decode. A trace keeps the device addresses of the buffers its capture
  freed, so buffers a later prefill allocated could be overwritten by replays: on a Blackhole p300c chip,
  gemma-4-E2B-it hung in its 4096-token prefill after three traced 128-token decodes (4 of 4 runs); with the
  release the same bench passes.
- FLUNG-8B, Granite with a vocabulary that is not a multiple of 32, Hunyuan and Granite Speech take the argmax of
  row-major logits. TT-NN 0.83.0 reduces the last dimension of a tiled tensor on one core: on a Blackhole p300c
  chip that took 370 ms of every FLUNG-8B denoising step (128 rows of 151,936 logits) against 2.5 ms row-major, and
  4 to 6 ms of every decode step of the others against 0.1 ms. The ids are the same.
- FLUNG-8B follows the export's sampler (generation_flung.py): the prompt's left-pad rows on the 128-token grid are
  masked as keys (the export caches only the prompt), clean forwards (prompt blocks and each committed block) are
  self-conditioned on the clean state instead of zeros, one noise generator runs through the whole reply instead of
  a new seed per block, and the clean estimate keeps the top-p (0.9) nucleus on the device (ranked by `ttnn.topk`
  over 256 candidates, normalized over the whole row; a row whose nucleus is wider sorts all 151,936 logits).
  Against the export's FlungModel and sampler on a Blackhole p300c chip (bfp4 export, 32-token prompt, all 64 steps
  of the first block): the committed block is the same 128 tokens, and the teacher-forced steps agree at 8,183 of
  8,192 positions (6 more are bf16 ties) with logits PCC at least 0.992 without `--kernels`, and at 8,180 with PCC
  at least 0.991 with them; before, 16 steps agreed at 1,751 of 2,048 with PCC down to 0.28.
- The two device tests in `tests/test_review_fixes.py` carry the `device` mark, so `pytest -m "not device"` opens no
  device.
- `bench` repeats its prompt sentence past the longest requested `--pp` or `--depth`, so `--depth 4096` runs instead of
  stopping at about 4,000 available prompt tokens.
- The Gemma 4 expert test allows TT-NN softmax rounding and native Q0.30 rounding in its routing weights.
- GPT-OSS and Gemma 4 assign down-projection kernel workers only to nonempty shards.
- Nemotron-H restores the input rank after kernel projections using tuple dimensions.
- The RMSNorm test oracle accepts either sign of BF16 zero in constant rows.
- The blocked RMSNorm scratch bound includes the four FP32 rows cached by TT-NN 0.83.0's row broadcast.
- An export's index may name only shard files beside it: a name with a directory part (`../x.safetensors`) is
  refused instead of opened outside the export.
- `scripts/install.sh` runs again over its environment with uv, as the README's `--ttsim` step does after the first
  install; uv refused the existing `.venv`.
- `run` and `chat` also stop at the tokenizer's `eos_token`. Qwen3.5-0.8B to 9B exports have no
  `generation_config.json`, so an answer ran on past its `<|im_end|>` up to `--max-new`.
- `run` refuses a prompt longer than `--max-seq` allows, and `chat` an export without a chat template, before the
  device opens and the weights load.
- `forecast` writes only the CSV to standard output; device logs printed while the device closes or the
  process exits go to standard error.
- `run --raw` and the `pcc` prompt start with BOS for an export without a chat template when its tokenizer's
  post-processor adds BOS (gemma-4-12B), as transformers' encode does.
- Qwen3.5 decode keeps the step's RoPE rows in DRAM and shards them only inside attention layers, so the
  5120-wide RMSNorm of Qwen3.5-27B has the L1 it needs.
- A one-token prompt of a Qwen3.5 speculative request goes through the padded prefill rows, so the MTP inputs have the
  same row count.
- Speculation accepts a request that exactly fills the cache (`prompt + max_new + k - 1 == max_seq`).
- RMSNorm handles rows that exceed a core's L1 on Blackhole and Wormhole, keeping the native call when it fits.

## 0.1.3

### Fixed

- The greedy reference steps transformers' model on its KV cache and takes each token from its own logits row, so an
  end-of-sequence token that is the raw argmax is no longer masked; a tie needs a finite, non-negative gap.
- `pcc` fails a layer, drift or MTP check whose PCC is NaN or infinite, and refuses a non-finite `--bar`.
- The `pcc` prompt text is encoded without special tokens, so a BOS post-processor adds no second BOS.
- `run` and `chat` print a replacement character held back at the end of the output and keep it in the chat history.
- `speculate` with one new token needs only the prompt to fit in `max_seq`.
- The matmul accumulation mode follows the device that runs the matmul, not the last model loaded.

## 0.1.2

### Fixed

- Qwen3.5 prefill normalizes Q and K per head, as decode and verify do.
- Speculation commits only the rows it returns, reports the kept drafts correctly and drafts nothing for a request
  that prefill already completed.
- Decode rows are sharded over the device's compute grid, not a single row of cores.
- `pcc` refuses combinations of primary checks, sizes its cache without an unused `--k`; `bench` warms every prompt
  length and a decode step before timing; `max_new` must be a non-negative integer.

### Changed

- Streamed text is decoded incrementally; compute configs are built once.
