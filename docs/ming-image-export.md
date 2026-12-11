# Ming-Image-0.2-Design bundle, schema v1

A text-to-image bundle for batch one, written by tensix-bfp-gptq's `ming_image` exporter from
[inclusionAI/Ming-Image-0.2-Design][checkpoint] at `0d203f8` with the upstream inference code of
[inclusionAI/Ming-Image][code] at `041945f`. `tensix-runner image` and the protocol 1 worker load
it by the root config's `model_type`, `bailingmm_moe_v2_lite`.

```sh
python -m tensix_bfp.export --config configs/ming-image-0.2-design.toml \
  --model Ming-Image-0.2-Design --out ming-image-0.2-design-bfp8 --variant bfp8
tensix-runner image ming-image-0.2-design-bfp8 "a poster that says hello" --out hello.png
```

## Pipeline

1. The prompt is rendered as the upstream processor does: a fixed system turn with thinking off,
   one `HUMAN` turn and the `ASSISTANT` prefix. `<gen_image>`, 256 patch tokens and `</gen_image>`
   follow; the patch rows take the learned query tokens.
2. The Bailing MoE v2 model (20 layers, 256 experts, 8 per token) runs one causal prefill. The
   query rows use the image router and the other rows the text router. Positions follow upstream's
   t-scaled video RoPE: text at 0..L, the 256 patches at t = h = L + 1 and w = L + 1 + j - 127,
   `</gen_image>` at L + 2.
3. The final normed query rows go through `proj_in`, the 28-layer Qwen2 connector with
   bidirectional attention and `proj_out` (256 caption rows of width 2560). The prompt rows of
   hidden states 5, 12 and the final norm, concatenated, go through RMSNorm and `proj_directvlm`.
4. The DiT (Z-Image's block design, 30 joint and 2+2 refiner blocks) reads the caption rows
   through `cap_embedder` followed by the projected prompt rows, zero-padded to 32 rows. Padding
   is masked: attention runs in two windows (`cu_window_seqlens`), the real rows and the padding.
5. The schedule is the fixed shift-6 flow-matching schedule ending at sigma 0: K requested
   steps make K-1 Euler updates (the upstream K-th forward runs at sigma 0 and changes nothing).
   Upstream writes `use_dynamic_shifting` into the scheduler's frozen config dictionary, which the
   scheduler never reads, so the resolution shift `mu` is unused.
6. The Qwen-Image VAE decodes one frame to four channels (RGBA), clamped to [-1, 1] and packed
   to bytes on the device. The PNG is RGBA.

The initial latent is the Philox stream of the Z-Image port (`philox4x32-10-box-muller-v1`); the
reference passes the same FP32 latent to the upstream pipeline as `latents=`.

## Components

| Directory | Content |
|---|---|
| `tokenizer/` | `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` from `mllm/` |
| `scheduler/` | the upstream config plus `"schedule_version": "fixed-shift-inclusive-zero-v1"` |
| `mllm/` | the Bailing model without the vision tower, its projection, the audio router and the LM head |
| `connector/` | the Qwen2 connector without its token embedding |
| `condition/` | `query_tokens` (the 16x16 scale), `proj_in`, `proj_out`, `proj_directvlm` |
| `transformer/` | the DiT, Q/K in per-head even-then-odd order, axial RoPE tables (1536, 512, 512 rows) |
| `vae/` | the decoder and `post_quant_conv`; 3-D kernels reduced to their last temporal tap |

Each weight component has `config.json`, `model.safetensors.index.json` and shards; quantized
ones also `quant4.json` and `tensix_pack.json` (the tile format of tensix-bfp-gptq's `packed.py`,
format 1, including stacked 3-D tensors). `manifest.json` lists every component file with its
length and SHA-256; the root `config.json` names the source revisions, the recipe and the
supported square sizes. On Blackhole silicon 256x256 is checked; larger sizes share Z-Image's VAE,
whose 1024x1024 decode gives wrong images on silicon (fix pending).

| Weights | `bfp8` | `mixed` |
|---|---|---|
| Bailing Q/K/V, dense, dense MLP, shared experts; connector; DiT attention | BFP8 | BFP8 |
| Bailing routed experts (stacked [256, out, in] per projection), DiT `w1`/`w2`/`w3` | BFP8 | BFP4 |
| Embeddings, routers and expert biases, norms, biases, projections, query tokens, VAE | BF16 | BF16 |

Both recipes round to nearest. The F32 connector and projection tensors are stored as BF16, the
dtype the upstream pipeline loads them in.

### Layout changes

- `mllm`: each Q and K head's 128 lanes are stored as source lanes 0-31, 64-95, 32-63, 96-127
  (`qk_order: partial_rotary_quarters_0_2_1_3`), and the Q/K norm gains alike. The source rotates
  the first 64 lanes in pairs (i, i + 32); in this order a 128-lane rotate-half pairs the same
  lanes and the unrotated lanes see cos 1 and sin 0. `rotary.safetensors` holds FP32 `cos` and
  `sin` for positions -128 to 639 (`position_offset` 128) in that order, and `w_lanes`, the lanes
  whose position is the width coordinate (frequencies 0-23 with an odd index).
- `transformer`: as for Z-Image, Q/K rows and norm gains in per-head even-then-odd order.
- `vae`: a single frame decoded from an empty causal cache sees only the last temporal tap of each
  3x3x3 convolution, so those kernels are stored as their last 2-D slice, and 1x1x1 kernels as
  1x1. The temporal up-sampling convolutions are not used for one frame and are left out.

## Device

The MoE layers run as follows. Both routers produce FP32 logits; selection adds the expert bias,
takes the two best scores of each of 8 groups, keeps the 4 best groups and picks 8 experts;
weights are the selected sigmoid scores normalized and scaled by 2.5. The host reads the chosen
ids to lay out each expert's rows (padded to a whole tile), the device gathers those rows, runs
the 256 experts as one batched matmul per projection, and sums each row's slots with its weights
through a 0/1 scatter matmul. The shared expert sees the same normed rows.

## Checks

`tools/ming_image/reference.py` runs the upstream code on the CPU in BF16 and records the
conditioning model's blocks and router ids, the connector, the projections, the DiT blocks of the
first forward, the velocities and latents, the VAE stages and the RGBA bytes.
`tools/ming_image/device_check.py` feeds each recorded input to the device layer and reports PCC
(router ids row by row for MoE layers), or runs the whole pipeline (`e2e`) and reports PCC and
PSNR of the latent and the bytes.

### Simulator results (ttsim, BFP8 export)

Reference: the upstream code on the CPU in BF16 (torch 2.5.1, transformers 4.57.1, diffusers 0.36.0;
torch 2.4.0, the upstream pin, lacks the `enable_gqa` argument diffusers 0.36 passes to SDPA) at
256x256, 2 steps, seed 42, with the prompt `A minimal poster with the word "Tensix" in bold white
letters on a blue background` (45 prompt rows, 303 conditioning rows). The `tokenizers` fast
tokenizer gives the processor's ids exactly. Each layer below was fed its recorded input.

| Layer kind | Blackhole PCC | Wormhole PCC |
|---|---|---|
| Bailing dense layer (0) | 0.99996 | 0.99976 |
| Bailing MoE layer (1) | 0.99999 | 0.99999 |
| Bailing MoE layers 10, 19; final norm | 0.999997, 0.99999; 0.999996 | |
| MoE block on its recorded input; rows with the same 8 experts | 0.999996; 302 of 303 | 0.99997; 303 of 303 |
| Connector layers (0, 13, 27 on Blackhole; 0, 27 on Wormhole) | 0.99984 or better | 0.99978 or better |
| `proj_in`, `proj_out`, `proj_directvlm` | 0.999998 or better | 0.99991 or better |
| DiT context refiners 0, 1 | 0.99999, 0.99999 | 0.99997 (refiner 0) |
| DiT noise refiners 0, 1 | 0.999997, 0.999997 | 0.99999 (refiner 0) |
| DiT joint blocks 0, 29 | 0.999996, 0.999995 | 0.999996 (block 0) |
| VAE stem, middle, up blocks 0-3, output | 0.99999 or better | 0.99995 or better |
| VAE RGBA bytes | PCC 0.999994, PSNR 56.4 dB | PCC 0.999978, PSNR 50.1 dB |

The one Blackhole row with other experts (MoE layer 1, row 109) chose a different 4 of the 8
expert groups. Fed from the device's own attention output instead of the recorded MoE input,
288 of 303 rows (Blackhole) and 276 of 303 (Wormhole) choose the same experts; the layer
outputs still agree at 0.99999.
In layers 10 and 19, 292 and 295 of 303 rows choose the same experts that way.

The batched experts pad every expert to the widest one's rows (whole tiles). From layer 3 on,
most of the 256 query rows go to one expert (up to 245 rows in this prompt), so the batch is
224 to 256 rows per expert instead of 64; the weights are read once either way.

Measured DRAM peaks (no-dispatch graph capture on the Blackhole simulator) beyond the resident
weights: one joint DiT block 0.49 GB at 1024x1024 and 1.73 GB at 2048x2048 (800 caption rows); the
VAE decode with its prepared weights 1.06 GB at 1024x1024 and 4.08 GB at 2048x2048. The bundles'
files are 25.45 GB for `bfp8` and 15.79 GB for `mixed` (the byte counts in `manifest.json`), so a
`bfp8` 2048x2048 image needs about 29.5 GB (27.5 GiB) of DRAM, within the 32 GB of one Blackhole
chip (31.87 GiB free to TT-NN).

The end-to-end check runs on a reduced copy (`reduce_bundle.py --layers 2 --dit-layers 1`: one
dense and one MoE conditioning layer, two connector layers, one block per DiT stack) against
the same reduction of the upstream model, in four simulator runs that hand the device outputs
over exactly, on Blackhole: the Philox latent equals the reference's, the velocity agrees at
PCC 0.999986, the final latent at 0.999983 and the RGBA bytes at PCC 0.999951 (PSNR 49.7 dB). The
conditioning stage's caption rows agree at 0.9955 (Wormhole: 0.9866, with the connector input at
0.99905). The reduced copy is more sensitive than the full model: perturbing the
connector input to PCC 0.999 gives 0.997 after the two kept layers on the CPU, and 0.99999
after all 28.

[checkpoint]: https://huggingface.co/inclusionAI/Ming-Image-0.2-Design/tree/0d203f806e99f4979d26ea3d19f60a7bd4f2292b
[code]: https://github.com/inclusionAI/Ming-Image/tree/041945f5c36d20cbf0fc6debc0a810a747e19644
