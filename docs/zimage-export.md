# Z-Image-Turbo export schema v1

An export is a single Z-Image-Turbo bundle for batch one. The CLI selects the bundle root or a
named variant and pulls its entire subtree. The same root serves the CLI and protocol 1 worker.
This document defines the bundle the loader reads.

## Root

```json
{
  "model_type": "z_image_turbo",
  "schema_version": 1,
  "source": {
    "model_id": "Tongyi-MAI/Z-Image-Turbo",
    "model_revision": "f332072aa78be7aecdf3ee76d5c247082da564a6",
    "diffusers": "0.36.0",
    "transformers": "4.57.1",
    "tt_metal": "0.83.0"
  },
  "components": {
    "tokenizer": "tokenizer",
    "scheduler": "scheduler",
    "text_encoder": "text_encoder",
    "transformer": "transformer",
    "vae": "vae"
  },
  "precision_recipe": "mixed",
  "rng_version": "philox4x32-10-box-muller-v1",
  "max_text_positions": 512,
  "supported_shapes": [
    {"width": 256, "height": 256},
    {"width": 1024, "height": 1024}
  ],
  "file_manifest": "manifest.json"
}
```

The component paths and file manifest are bundle-relative. Each component has one fixed directory
name in v1. The precision recipes are `mixed` and `bfp8` for the BFP8 control. Per-tensor format
records select the actual storage type, including any BFP8 promotions in the mixed recipe.

`manifest.json` has `schema_version: 1` and a `files` object keyed by bundle-relative paths,
such as `transformer/model-00001-of-00003.safetensors`. Each value has integer
`bytes` and a lowercase hexadecimal `sha256`. Include every file under the five components. The root
config and manifest are bundle metadata. Verify component paths, shard lengths, digests, complete
weight maps, tensor shapes, dtypes, and layouts before reporting `loaded`. Resolve the image family
at the root before looking for any language-model-specific weights.

## Components

| Directory | Files and storage |
| --- | --- |
| `tokenizer/` | Pinned `tokenizer.json`, `tokenizer_config.json` with its chat template, `vocab.json`, and `merges.txt`. |
| `scheduler/` | `scheduler_config.json` with the fields below. It has no tensor payload. |
| `text_encoder/` | Qwen3 config, `quant4.json`, `tensix_pack.json`, indexed safetensors, and `rotary.safetensors`. Store all 36 backbone blocks, token embedding, and final RMSNorm. |
| `transformer/` | Z-Image config, `quant4.json`, `tensix_pack.json`, indexed safetensors, `rotary.safetensors`, and `layout.json`. Keep the checkpoint's `layers`, `noise_refiner`, `context_refiner`, and global tensor names. |
| `vae/` | AutoencoderKL config, decoder-only BF16 indexed safetensors, and `layout.json` for the convolution and activation layouts. Keep the `decoder.` tensor prefix. |

Use `model.safetensors.index.json` for each exported weight index, with `weight_map` from original
tensor name to local shard basename and `metadata.total_size` equal to the sum of stored tensor
payload bytes. Component indexes cover weights. Rotary tables have their own safetensors files.
The public source uses `diffusion_pytorch_model*` for DiT and VAE filenames. Preserve tensor names
when normalizing the shard names. The source VAE has both encoder and decoder tensors, with
`use_quant_conv=false` and `use_post_quant_conv=false`. The packaged decoder starts at
`decoder.conv_in`. [Pinned checkpoint tree][checkpoint] · [VAE config][vae-config]

### Tokenizer and text encoder

Render one user message with `add_generation_prompt=True` and `enable_thinking=True`. Reject a
rendered input over 512 positions before tokenization can truncate it. The checkpoint tokenizer's
`model_max_length` is 131,072 and Qwen3 supports 40,960 positions. The export limit is 512.

The pipeline loads `Qwen3Model`. The text config names `Qwen3ForCausalLM` and the stored names have
the `model.` prefix. The index contains the backbone with tied token embeddings and no separate
LM-head tensor. Use blocks 0 through 34 and return every valid row of block 34's residual on device.
Block 35 and the final norm are part of the serialized backbone. The text RoPE file has FP32
`cos` and `sin`, both `[512,128]` in Qwen's repeat-halves order with θ=1,000,000.
[Component index][model-index] · [Text config][text-config] · [Text weight index][text-index] ·
[Prompt encoding][pipe] · [Qwen3 implementation][qwen]

### Dtypes and matrix layouts

| Weights | Mixed | BFP8 control | Logical layout |
| --- | --- | --- | --- |
| Qwen and all 34 DiT blocks' attention Q, K, V and output matrices | BFP8 | BFP8 | Linear source shape `[out,in]` |
| Qwen MLP gate/up/down and DiT `w1`/`w3`/`w2` | BFP4 with recorded overrides | BFP8 | Linear source shape `[out,in]` |
| Embedding, learned pads, norms and biases | BF16 | BF16 | Embedding `[vocab,hidden]`, learned pads `[1,3840]`, vectors in source order subject to the Q/K rule below |
| DiT caption, patch, final, timestep and modulation projections | BF16 | BF16 | Linear `[out,in]` |
| VAE weights, biases and affine gains | BF16 | BF16 | Source convolution `[out,in,kH,kW]`, linear `[out,in]`, vectors in source order |

`quant4.json` uses `default_format: "bf16"`. Declare Qwen and DiT joint-block matrices under
`layers` with `layer_prefix` set to `model.layers.` and `layers.`, respectively. Declare the DiT
refiner matrices by full weight name under `extra`. Projection records set `format` to
`bfp4`, `bfp8`, or `bf16`. Packed tensor names and formats must match their declarations.

`tensix_pack.json` uses the existing `tensix-bfp-tiles` format, `format_version: 1`, 32×32
tiles and 16×16 faces. For each packed matrix, `stored_shape` is the logical `[out,in]` shape
and `orientation: "transposed"` means TT's `[in,out]`. The record also carries `packed_shape`,
`tiles`, `bytes`, `format`, and `bf16_sha256` for the decoded matrix in stored order. Store the
payload as U8 `[tile_count,tile_bytes]`, with 576 bytes for BFP4 and 1,088 for BFP8. Hash the decoded
matrix as row-major little-endian BF16 bytes with packed zero values represented as positive
zero. Import tile bytes as typed interleaved DRAM tensors. Fuse Q, K, V in that order along the
output dimension at tile boundaries with one format per fused group. Verify the round trip against the
rounded BF16 grid before shipping. [Native tile format][pack]

For DiT, `layout.json` records `qkv_order: ["q","k","v"]` and
`qk_order: "per_head_even_then_odd"`. Before quantization, reorder the Q and K output rows
within each 128-lane head to all the even lanes followed by all the odd lanes. Apply the same
permutation to the 128-element Q/K norm gains. V and the attention output weights retain source
order. The axial RoPE file has FP32 `axis0`, `axis1`, and `axis2` of shape
`[1536,16,2]`, `[512,24,2]`, and `[512,24,2]`. The last coordinate is `[cos,sin]`.
Concatenate the gathered 16, 24, and 24 pairs in axis order, then duplicate the resulting
64-lane row into both halves for the rotate-half kernel. Patches are 1×2×2 in a CFHW latent
and run in frame, y, x order. Channels are the fastest-changing coordinate within a patch.
Both modalities round up to a multiple
of 32 rows. Learned pad vectors replace the inner rows after projection. Joint blocks receive
image rows followed by caption rows. [DiT source][dit]

For VAE, `layout.json` records `conv_source_layout: "OIHW"`,
`conv_prepared_layout: "TILE_LAYOUT"`, `conv_preparer: "ttnn.prepare_conv_weights"`, and
`activation_layout: "NHWC"`. Store the portable OIHW weights in the bundle. Admit both shapes at
load and prepare each shape's device weights on its first decode. Reshape BF16 activations to flattened
NHWC where the device API needs it. [TT-NN convolution API][conv]

## Scheduler and pixel contract

```json
{
  "_class_name": "FlowMatchEulerDiscreteScheduler",
  "num_train_timesteps": 1000,
  "shift": 3.0,
  "use_dynamic_shifting": false,
  "schedule_version": "fixed-shift-inclusive-zero-v1"
}
```

For K requested nodes, `u[i] = (K-1-i)/(K-1)`, `sigma[i] = 3*u[i]/(1+2*u[i])`, and
`tau[i] = (1000-1000*sigma[i])/1000`. Keep sigma, tau, and the latent in FP32. At positive
nodes the DiT consumes BF16 latent input and returns raw velocity `v`. The Euler update is
`z + (sigma[i+1]-sigma[i])*(-float32(v))`. For K=2 the nodes are `[1,0]` and the
update is `z+v`. For K=9 the nodes round to FP32 from
`[1, 21/22, 9/10, 5/6, 3/4, 9/14, 1/2, 3/10, 0]`. Worker progress counts K−1 effective
updates. With guidance 0 the DiT receives one conditional stream. [Pipeline][pipe] · [Euler scheduler][euler]

The RNG key is `(seed,0)` and the counter is `(floor(j/4),0,0,0)` for the linear NCHW index
`j`. Map a Philox word with `((word >> 9)+0.5)*2^-23`. Use FP32 Box-Muller on pairs (0,1)
and (2,3), each cosine first. The reference passes this exact FP32 latent as `latents=`.
The stock TT-NN random-normal program seeds individual cores. [TT-NN randn][randn]

Cast the final FP32 latent to BF16 before computing `z/0.3611 + 0.1159` for this decoder.
To reproduce Diffusers pixels, perform `clamp(rgb/2+0.5,0,1)` in the decoder output dtype,
convert to FP32, then multiply by 255 and round ties to even. Pack HWC uint8.
[Pipeline decode][pipe] · [Image postprocess][pixels]

Set `ZIMAGE_VAE_TIMING=1` to write the admitted strip size and synchronized wall times for weight
preparation, the stem, middle, each up block, and RGB head to stderr.
Set the same `TT_METAL_CACHE` parent directory for both ttsim invocations to reuse compiled kernels
when running with separate home directories.

## Pinned checkpoint and graph readback

| Component | Checkpoint dtype | Stored parameters | Active parameters |
| --- | --- | ---: | ---: |
| Qwen3 text backbone | BF16 | 4,022,468,096 | 3,921,534,720 |
| Z-Image DiT | FP32 | 6,154,908,736 | 6,154,908,736 |
| AutoencoderKL | BF16 | 83,819,683 | 49,545,475 |

The serialized export covers 10,226,922,307 parameters including the full text backbone and the
VAE decoder. Cast the FP32 source DiT once to BF16 for the reference. Protected DiT tensors come
from that BF16 cast, and calibration uses the same BF16 model. The two refiners in each modality
and the 30 joint blocks have width 3,840, 30 heads of width 128, and FFN width 10,240. The VAE
has 16 input channels, scale factor 8 in space, scaling factor 0.3611, and shift 0.1159.
`force_upcast` is true in the source config. The pinned pipeline uses its loaded BF16 VAE.
[Pinned checkpoint][checkpoint] · [DiT config][dit-config] · [VAE config][vae-config] · [Pipeline][pipe]

The cases check that the hooked caption rows equal block 34's residual, the joint input starts
with the refined image rows, and the learned inner pad rows are visible to attention. Both
release image grids are tile-aligned. A synthetic batch also exercises learned image padding
and outer batch masking. The VAE trace covers the middle block and all four up blocks, including
the ResNets and upsamplers.

The checkpoint shapes give 7.504 GiB of mixed weight payload in the bundle and 7.439 GiB for the
active weights, before allocator padding. The v0.83.0 Blackhole descriptor lists eight banks of
4,278,190,080 bytes and 1.5 MiB of L1 per worker. The pinned SDPA validates 32-multiple Q/K chunk
sizes. These are file and source checks. [Blackhole descriptor][soc] · [SDPA validation][sdpa]

### Design corrections and precision details

- The pinned Diffusers loop performs **K** DiT forwards. It calls the model at `sigma=0`, then
  consumes the appended zero in a zero-delta Euler update. The reference records both. With finite
  velocity the final latent is unchanged by that iteration, so the export uses K−1 forwards
  and reports K−1 progress updates. [Pipeline][pipe] · [Euler scheduler][euler]
- The standalone Tongyi scheduler initializes a positive `sigma_min`. K−1 is the matching
  argument when its pipeline overrides that minimum to zero. A bare scheduler at its default
  minimum yields different positive intermediate nodes. [Tongyi scheduler][native-schedule] ·
  [Tongyi pipeline][native-pipe]
- The pinned DiT prepares rotary phases in float64, rounds phases to FP32, then computes the
  complex64 table. Use the resulting FP32 real and imaginary parts in the export. [DiT source][dit]
- Diffusers computes the default schedule with NumPy float64 intermediates and stores FP32
  sigma values before computing time in FP32. The FP32 formula is exact for K=2 and K=9.
  Across K=2 through K=100 the oracle uses the design's absolute tolerance of 2e-7.
  [Euler scheduler][euler]
- The upstream final projection runs over the whole joint sequence and unpatchify consumes only
  the real image rows. Computing the projection on those rows in the port is equivalent because
  the final operations are local to each row. [DiT source][dit]
- Pixel denormalization uses BF16 before FP32 rounding to bytes. Moving denormalization to FP32
  changes 42,726 channel bytes in the K=2 case and 41,658 in K=9. [Image postprocess][pixels]

## CPU reference

Use Python 3.12.3, CPU PyTorch 2.9.1+cpu, torchvision 0.24.1+cpu, Diffusers 0.36.0,
Transformers 4.57.1, and Accelerate 1.11.0. The fixture publication includes
`reference-versions.txt`, the checkpoint download verification receipt, and the inventory of
checkpoint tensor dtypes and counts. The reference runs used the CPU wheel with three PyTorch
intra-op threads, and with `LD_LIBRARY_PATH` and `LD_PRELOAD` unset. The tool reads a verified
local checkpoint and writes one new case directory. Run it from the worktree root.

```sh
python -m tools.zimage.reference --model-dir "$MODEL_DIR" --output-dir "$CASE_DIR/steps-2" --steps 2
python -m tools.zimage.reference --model-dir "$MODEL_DIR" --output-dir "$CASE_DIR/steps-9" --steps 9
python -m pytest tests/test_zimage_oracles.py
```

Each case contains `metadata.json` and `tensors.safetensors`. The latter stores FP32
`initial_latent` and `schedule.*`, text IDs and valid-row BF16 activations under `text.*`,
int32 positions, bool masks, FP32 rotary rows and BF16 learned pads under `layout.*`, and
successive calls under `step.NN.*`. Projection outputs ending in `_raw` are captured before
the learned-pad replacement. The first block inputs include those replacements. Both cases
have 14 valid caption positions, 32 projected caption rows, 256 image rows, and 288 joint rows.
`step.NN.velocity` is the BF16 NCHW output before the scheduler negates it.
`step.NN.euler_latent` is the FP32 NCHW state after
the update. `vae.*` stores BF16 NCHW activations and `rgb` stores the HWC uint8 pixels.
The fixture root's `SHA256SUMS` covers both cases and their provenance files.

[checkpoint]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6
[model-index]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/model_index.json
[text-config]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/text_encoder/config.json
[text-index]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/text_encoder/model.safetensors.index.json
[dit-config]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/transformer/config.json
[vae-config]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/vae/config.json
[pipe]: https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/pipelines/z_image/pipeline_z_image.py
[dit]: https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/models/transformers/transformer_z_image.py
[euler]: https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py
[pixels]: https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/image_processor.py
[qwen]: https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py
[native-schedule]: https://github.com/Tongyi-MAI/Z-Image/blob/26f23eda626ffadda020b04ff79488e1d72004cd/src/zimage/scheduler.py
[native-pipe]: https://github.com/Tongyi-MAI/Z-Image/blob/26f23eda626ffadda020b04ff79488e1d72004cd/src/zimage/pipeline.py
[conv]: https://github.com/tenstorrent/tt-metal/blob/v0.83.0/ttnn/cpp/ttnn/operations/conv/conv2d/conv2d_nanobind.cpp
[randn]: https://github.com/tenstorrent/tt-metal/blob/v0.83.0/ttnn/cpp/ttnn/operations/randn/device/randn_program_factory.cpp
[soc]: https://github.com/tenstorrent/tt-metal/blob/v0.83.0/tt_metal/soc_descriptors/blackhole_140_arch.yaml
[sdpa]: https://github.com/tenstorrent/tt-metal/blob/v0.83.0/ttnn/cpp/ttnn/operations/transformer/sdpa/device/sdpa_device_operation.cpp
[pack]: https://github.com/XylolabsInc/tensix-bfp-gptq/blob/8f14491d36cd3c3400031e4102f03035cac9dc05/tensix_bfp/packed.py
