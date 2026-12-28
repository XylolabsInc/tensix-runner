<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Worker protocol 1

Start the worker with `python -m tensix_runner.serve_worker` and no arguments. The worker inherits
the environment. `tensix-runner serve FOLDER --chips 4 --kernels PATH` starts the same
worker with a [supported dense text export](dense-tp4.md) already loaded (traced by default when
supported; pass `--no-trace` for eager, or `--trace` to require trace). Send requests on stdin
and read replies on stdout. Logs, warnings, and native output go to stderr.

## Frames and request order

Each frame starts with a four-byte unsigned little-endian payload length, followed by exactly that
many bytes of UTF-8 JSON. Each payload is an object with a string `type`. The payload limit is
16 MiB (16,777,216 bytes), inclusive, in both directions. The worker writes each reply immediately.

The worker dispatches jobs in arrival order. A reader thread handles `cancel` during inference and
acknowledges cancellation of a queued image job immediately. The main thread owns the export,
model, and device. Both threads serialize their replies on the same stream.

A complete frame with invalid UTF-8, JSON, or fields gets a recoverable `protocol` error. If a
request exceeds the limit or stdin ends inside a frame, the worker cancels running work at the next
safe boundary. After earlier queued requests, it sends a `protocol` error if the reply pipe is open, closes the device, and exits with a nonzero status.
An oversize reply instead gets a recoverable `internal` error with `reason:"reply_too_large"`
naming its size and the limit. A broken reply pipe triggers shutdown and cleanup. EOF between frames acts as `exit` after queued
requests.

## Requests and replies

All listed request fields are required unless marked optional. `image_generate` rejects extra
fields. Other requests accept them.
Integer fields reject JSON booleans. A `max_seq` must be a positive multiple of 32. `device_id`,
`trace_mb`, `max_new`, and token IDs must be nonnegative integers. `dir` must be a nonempty
string. `id` is an opaque string that the client supplies.

| Request | Fields | Reply | Fields |
|---|---|---|---|
| `hello` | Integer `proto` equal to `1` | `hello` | Integer `proto` equal to `1`, versions `tensix_runner` and `ttnn`, string array `features`, and `device` as an object or `null` |
| `load` | String `dir`, integers `max_seq`, `device_id` and `trace_mb` (optional on four chips), booleans `trace` and `kernels`, and optional integer `chips` (`1` or `4`) | `loaded` | String `family`, integer `max_seq` from the model, number `seconds`, object `device`, and `embedding` for an embedding export |
| `generate` | String `id`, integer arrays `tokens` and `stop_ids` with IDs below the loaded model's vocabulary size, integer `max_new`, optional string `image`, and the optional sampling fields below | `token` for each new token, then `done` | Each `token` has string `id` and integer `t`. The `done` fields are listed below. |
| `image_generate` | String `id`, string `prompt`, `negative_prompt` set to `null`, integers `width`, `height`, `steps`, `seed`, and `n`, and number `guidance` | `image_progress` then `image_result` | Image generation frames are listed below. |
| `forecast` | String `id`, array `series` of 1 to 1,024 arrays of 1 to 8,192 finite FP32 numbers or `null` (oldest first, at least one non-null per series), and integer `horizon` (1 to 1,024) | `forecast_result` | String `id`, numeric arrays `levels`, `quantiles` (per series, per level, `horizon` long), `mean` (per series, `horizon` long), and number `seconds` |
| `embed` | String `id`, string array `inputs`, strings `pooling` and `dtype`, booleans `normalize` and `truncate`, integer or `null` `dimensions`, and integer `max_tokens` | `embed_start` then `embed_result` | The embedding frames are listed below. |
| `transcribe` | String `id`, absolute WAV path `audio`, optional string `language` (Whisper), and optional `prompt`, `max_new`, `temperature`, `top_k` and `seed` (Granite Speech) | `transcript` | String `id`, string array `segments`, and numbers `audio_seconds` and `seconds` |
| `speak` | Strings `id` and `text`, absolute WAV path `out`, and the optional fields below | `speech_result` | String `id`, integers `samples` and `sample_rate`, and number `seconds` |
| `cancel` | String `id` | None | |
| `encode` | String `text` | `encoded` | Integer array `ids` |
| `render` | Array `messages` of objects with string `role` and `content`, and boolean `think` | `rendered` | String `text` |
| `unload` | | `unloaded` | |
| `exit` | | None | |

The `device` object holds `arch` (string), `grid` (two integers in `[x, y]` order), `dram_banks`
and `l1_bytes` (integers), and `simulator` (boolean). `hello` returns `null` for `device` until a
model has loaded and after it is unloaded.
`hello` reports installed versions when available. If package metadata cannot be read, it uses
`tensix_runner.__version__` for `tensix_runner` and `null` for `ttnn`.
`hello.features` reports `image`, `image_generation`, `forecast`, `embed`, `transcribe`, `speech`,
and `audio_start`. `image` enables vision input for text generation. `image_generation` enables
the image generation request below. Inspect `loaded.embedding` for a model's text embedding
capability.

### Model and tokenizer

A valid `load` first unloads any resident model. `dir` points to the export directory. `chips`
accepts 1 or 4 and defaults to 1. On one chip, a load with both `trace` and `kernels`
enabled is rejected. Four-chip loads accept the two supported dense text exports and can
use trace and kernels together.

`trace:false` reserves zero trace space. With `trace:true`, the four-chip reservation
defaults to 64 MiB or 96 MiB for enabled dense four-chip decode. A supplied `trace_mb`
selects the reservation in MiB. GPT-OSS and Inkling-2 keep their 256 MiB minimum.
For loads with `kernels:true`, the worker uses the checkout passed to `serve --kernels PATH`
when set and uses `TENSIX_KERNELS` otherwise.

`family` is the runner's family for the export's model type. `seconds` measures model loading
with a monotonic clock, excluding device opening and inspection.

For a Chronos-3 export, `load` rejects `trace` and `kernels` with a `load` error before opening a
device. It reads the export and opens the device without planning for a fixed series length or
horizon, returning `family` `"chronos3"` and `max_seq` `8192`. `encode` and `render` are
unsupported while a Chronos-3 export is loaded.

For a Qwen3 embedding export, send `trace:false`, `trace_mb:0`, and `kernels:false`. `loaded`
includes the root `embedding.json` object, after its checks. Version 1 uses `pooling:"last_token"`,
`dimensions` equal to the hidden width (1 to 16,384), and `min_dimensions` from 1 to that width.
`reduction:"prefix"` allows any integer dimension in that range. With `reduction:"none"`, the
minimum equals the native width. The context allocation in `loaded.max_seq` is a multiple of 32.

For a Whisper export or a Qwen3-TTS precision folder, `load` rejects `trace` and `kernels`
with a `load` error before opening a device. The request's `max_seq` is ignored and the reply
reports the decoder position limit for `family` `"whisper"` or the talker position limit for
`family` `"qwen3_tts"`. Both load their tokenizer with the model. Qwen3-TTS also reads the
generation defaults and maps the talker and speech tokenizer weight shards during `load`.
It sizes the generation cache for each utterance as `tensix-runner speak` does.

For a Z-Image-Turbo bundle, send `trace:false`, `kernels:false`, and a positive multiple of 32
as the `max_seq` compatibility placeholder. oTensix sends 512. The bundle root can be a
directory symlink and individual files can link to regular store blobs. The worker verifies
component files against the bundle manifest when it snapshots them. `loaded` reports the actual
512-position caption limit, `family:"z_image_turbo"`, and the device shared by all components.
`seconds` measures the pipeline load, including device setup. This bundle rejects text, embedding,
forecast, and audio jobs as well as `encode` and `render`.

`render` applies the loaded export's chat template to `messages`, using `think` for the template's
thinking option. `encode` encodes `text` with the loaded export's tokenizer with special tokens
disabled. `unload` releases the model, tokenizer, device, and export, and is safe to repeat.
`exit`, clean EOF, and SIGTERM release the same resources and return status zero.

### Generation and cancellation

`generate` takes prompt IDs in `tokens` and uses `stop_ids` as its stop set. On Qwen3-VL, the
optional `image` field is an absolute path to one readable still image on the worker's filesystem.
The client renders the prompt with exactly one adjacent
`<|vision_start|><|image_pad|><|vision_end|>` span and sends its IDs with a single `<|image_pad|>`.
The worker uses the same processor checks and pixel preparation as `tensix-runner run --image`
and expands the pad to the number of image rows.

Sampling runs on the device for LFM3, MiniCPM5 MoE, GigaChat4 and GLM-4.6V text. A positive
optional `temperature` samples; 0, or leaving every sampling field out, decodes greedily. Optional
integer `top_k` keeps that many candidates (0 keeps the vocabulary; LFM3 takes 1 to 64, GLM-4.6V 1
to 32), optional number `top_p` keeps the smallest set holding that probability (not on LFM3), and
optional integer `seed` (1 through 4294967295) repeats the draws; without it the seed is random.
Optional boolean `do_sample` samples with the export's `generation_config.json` values, then
transformers' defaults, for every field left out. LFM3 also applies the export's repetition penalty
over the prompt and generated token history. On other models, or with an invalid value, a sampling
field is a `generate` error.

For a positive `max_new` and a nonempty prompt that fits, the worker caps the budget at
`max_seq - n_prompt + 1`, using the expanded length for images. Prefill produces the first
token, so a prompt that fills the cache can still produce one token. With a positive budget,
an empty or overfull prompt is a `generate` error. A zero budget returns `length` with zero new
tokens and zero prefill and decode seconds after any image prompt validation.

Every selected token, including the prefill token and any stop token, is sent as a `token` frame.
The `done` frame has the request's string `id`, a string `reason`, integer `n_prompt` and `n_new`,
and numeric `prefill_s`, `decode_s`, and `cpu_s`. `n_prompt` counts the prompt tokens after any
image expansion and `n_new` counts the token frames sent.

| Reason | Condition |
|---|---|
| `cancel` | The worker accepted a matching cancel or encountered broken input before committing completion. |
| `stop` | The last token is in `stop_ids`, including when it uses the last available slot. |
| `length` | The request used its token budget without ending on a stop token. |

The worker accepts a `cancel` for a queued or running generation's `id`. A canceled queued
generation ends with `done`, reason `cancel`, no tokens, and zero timings. If IDs repeat, a running
generation takes the cancel first; otherwise it applies to the first queued generation with that ID.
A cancel for an ID that is neither queued nor running is ignored. A step in flight can finish and
emit its token before the worker stops. A canceled generation leaves the model loaded. A later
generation starts with its own prefill.

On normal completion, `prefill_s` and `decode_s` are the greedy loop's elapsed times. On
cancellation after a token, `prefill_s` runs from the start of the loop to the first token callback,
and `decode_s` from that callback to the cancellation boundary. `cpu_s` is the worker process's
user plus system CPU time spent in the generation call up to return or cancellation.

### Image generation and cancellation

```json
{"type":"image_generate","id":"r17","prompt":"a red cube on a table","negative_prompt":null,"width":256,"height":256,"steps":2,"guidance":0,"seed":42,"n":1}
```

Use an `id` of 1 to 128 UTF-8 bytes, unique among in-flight requests. The worker preserves
`prompt` exactly. It must contain nonblank text with at most 32,000 Unicode scalars and fit within
512 positions after applying the export's chat template and counting special tokens. Each side
must be 256 to 1,536 and divisible by 32, with at most 1,572,864 pixels. The export defines its
supported `(width, height)` pairs. Use 2 to 100 inference `steps`, `guidance:0`,
`negative_prompt:null`, an unsigned 32-bit `seed`, and `n:1`.

After validation, the worker fully writes one `image_progress` frame with `id`, `stage:"start"`,
`completed:0`, and `total` equal to `steps - 1` before text encoding on the device or consuming the
seed. Each denoise update carries `stage:"denoise"`, the same `id` and `total`, and a strictly
increasing `completed` in 1 to `total` after the corresponding iteration completes.

After VAE decode the worker encodes the device's RGB8 bytes as one PNG. The terminal `image_result`
carries `id`, `format:"png"`, the requested `width`, `height`, `seed`, finite nonnegative `seconds`,
and canonical RFC 4648 `png_b64` without JSON escapes. The decoded PNG limit is 8,388,608 bytes,
the corresponding base64 limit is 11,184,812 bytes, and JSON metadata may take up to 2,048 bytes.
The worker checks the encoded frame against the 16 MiB payload limit. An oversize PNG gets an
`internal` error with `reason:"reply_too_large"` after `start` and keeps the model loaded.

Each request ends with one `image_result` or `error` carrying its valid `id`. A queued cancel
gets an immediate `cancel` error and skips inference. A running job observes cancellation at the
text encoder, denoising, or VAE boundary. Cancellation keeps the model loaded. Once the worker
commits a terminal reply under the writer lock, it writes the reply to completion and ignores late
cancels. Cancels for unknown IDs are ignored. The client owns cancellation timeouts and reloads.

`tensix-runner image EXPORT_DIR PROMPT --out FILE.png` uses the same validation, inference, and
PNG encoder. It defaults to `--size 1024x1024 --steps 9 --guidance 0 --device-id 0`, chooses one
uint32 seed when `--seed` is omitted, and prints the resolved seed to stderr. A complete PNG
atomically replaces the destination. Ctrl-C exits 130 and cleans up temporary output.
On Blackhole silicon 256x256 runs; at 1024x1024 a held-out prompt's image has a PSNR of 24.8 dB to BF16, below
the 27.7 dB bar for it, 0.5 dB under the 28.2 dB the same BFP8 weights reach on the host (see the README).

### Forecasting and cancellation

`forecast` runs independent univariate Chronos-3 forecasts on the loaded Chronos-3 export and open
device. `series` holds 1 to 1,024 arrays of 1 to 8,192 finite FP32 JSON numbers or `null` (missing
observations), oldest first, with at least one non-null value in each series. The worker turns
`null` into NaN before running the model, matching `tensix-runner forecast` on NaN CSV cells; JSON
frames stay finite (no NaN or Infinity literals). `horizon` is an integer accepted by
`chronos3.check_horizon` (1 to 1,024). The worker builds the model for the request's lengths and
horizon as `tensix-runner forecast` does, runs it, releases the per-request tensors, and replies
once with `forecast_result`: string `id`, `levels` (the quantile levels in order), `quantiles` (per
series, per level, `horizon` numbers), `mean` (per series, `horizon` numbers), and numeric
`seconds`.

`generate` on a loaded Chronos-3 model returns a `generate` error and keeps the model loaded.
`forecast` on any other loaded model returns a `forecast` error and keeps the model loaded.

The worker accepts `cancel` for a queued or running forecast's `id`. If the forecast has not
finished, it ends with an `error` reply of kind `cancel` carrying `id` and leaves the Chronos-3
export and device loaded.

### Text embeddings

```json
{"type":"embed","id":"r17","inputs":["hello","world"],"pooling":"model","normalize":true,"truncate":false,"dimensions":null,"max_tokens":4096,"dtype":"f32"}
```

Use an `id` of 1 to 128 UTF-8 bytes, unique among in-flight requests. `inputs` holds 1 to 64
nonempty texts, with a total of up to 1 MiB of decoded UTF-8. The worker preserves input order and
passes whitespace through to the export's tokenizer. `pooling:"model"`, `normalize:true`, and
`dtype:"f32"` select the model's normalized FP32 embeddings. `dimensions:null` uses native width.

Set `max_tokens` between 1 and the smaller of the model's context limit and `loaded.max_seq`.
The client can set a lower limit when it reuses a larger allocation. Token counts include the
tokenizer's normal single-text special tokens. `truncate:true` drops content tokens from the right
while reserving those specials. With `truncate:false`, an overlong text fails the batch. Each text
must yield at least one token and the batch is limited to 300,000 tokens after truncation.

After validating the entire batch, the worker flushes one `{"type":"embed_start","id":"r17"}`
before model computation. It pools the last non-padding token after the final RMSNorm, casts it to
FP32, slices to the requested width, and L2-normalizes on the device. A granite_vision export
(`embedding.json` with `pooling:"cls"`) pools the first token after the final LayerNorm instead and
embeds each text as a document; its images, query expansion and token vectors are CLI-only. A terminal `embed_result`
carries `id`, `dtype:"f32"`, `encoding:"base64"`, integer `dimensions`, ordered `embeddings`, integer
`prompt_tokens`, and nonnegative monotonic elapsed `seconds` since start. Each vector is canonical
RFC 4648 base64 of contiguous little-endian binary32 values. The response reserves at most 2,048
bytes for JSON outside the vector data and fits in one frame. Check the reply's id, dimensions,
vector count and decoded sizes, finite values, and unit norms within 0.001.

`embed` on an export without embedding metadata returns an `embed` error with `param:"model"`.
`generate` on an embedding export returns a `generate` error with `param:"model"`.
Cancellation of queued or active embedding ends with one `cancel` error carrying the request id.
The terminal error serves as acknowledgment. The worker checks cancellation between inputs,
retains a healthy loaded model, and sends the committed terminal reply if cancellation arrives later.
It ignores a cancel for an unknown id.

### Transcription, speech synthesis, and cancellation

`transcribe` reads the WAV at `audio` and resamples it as `tensix-runner transcribe` does.
It rejects WAVs that exceed the resampling filter or host sample limits.
Whisper transcribes independent 30-second windows greedily without timestamps. `language`
is a Whisper language code. When omitted, the model detects the language in each window.
Parakeet TDT transcribes the whole clip with greedy token-and-duration decoding and refuses `language`.
Granite Speech transcribes 30-second windows without padding, greedily or, with a positive
`temperature` (`top_k` 50 unless given, an optional `seed`), sampled. `prompt` is the task text
after the audio (default: a punctuated transcript) and `max_new` caps each window (default 200).
The worker replies once with `transcript`. `segments` holds one string per window that
produced text, in the same order and with the same text as the CLI lines. `audio_seconds`
is the duration of the input WAV before resampling or padding and `seconds` is the elapsed
request time.

`speak` uses the same options and voice rules as `tensix-runner speak`. Optional fields are
strings `speaker`, `language`, `instruct`, and `ref_text`, absolute WAV path `ref_audio`,
booleans `x_vector_only` and `greedy`, and integer `seed`. `language` defaults to `"Auto"`.
On CustomVoice, `speaker` is case-insensitive and defaults to Ryan. Style instructions are
supported on 1.7B CustomVoice and VoiceDesign. Base requires a mono 24 kHz PCM16 or float32
reference WAV with at least 1,280 samples. `ref_text` is also required on Base unless
`x_vector_only` is true. `seed` seeds
the device sampler and `greedy` selects argmax in both speech stacks. The worker writes one mono
24 kHz PCM16 WAV at `out` and replies once with `speech_result`. `samples` is the number of samples
written, `sample_rate` is `24000`, and `seconds` is the elapsed request time.

When `hello.features` includes `audio_start`, either request accepts the optional boolean
`notify_start`. If true, a worker about to run the audio operation flushes an `audio_start`
frame with the request `id` before transcription, synthesis, or writes to the output WAV.
This frame lets the client reload after a clean worker exit that occurs before the operation
starts. Requests without `notify_start` get only their terminal reply.

The worker accepts `cancel` for a queued or running `transcribe` or `speak` request's `id`.
A canceled request ends with an `error` of kind `cancel`. A resampling block, window or frame in
flight can finish before the worker stops. The worker leaves the model loaded and never deletes
the client's input, reference, or output files.

## Errors and recovery

An `error` reply contains string `kind` and short string `msg`. For a job with a valid id, it
includes the id if it fits and serves as the terminal frame. An `embed` or `image` validation
error includes the offending public `param`.

| Kind | Condition |
|---|---|
| `protocol` | Invalid frame or field, unknown request type, or unsupported `hello.proto`. |
| `state` | `generate`, `image_generate`, `forecast`, `embed`, `transcribe`, `speak`, `encode`, or `render` before a successful load or after unload, unless a queued job was canceled. |
| `oom` | `MemoryError`, an `OSError` with `ENOMEM`, or a backend `RuntimeError` with an allocation diagnostic containing `out of memory`, case-insensitively. This takes precedence over the operation's error kind. |
| `load` | Other export, kernel setup, device initialization or inspection, or model loading errors. |
| `generate` | A prompt or stop ID is outside the vocabulary, an image or prompt fails validation, `generate` on a Chronos-3 model, or prefill or decode fails. |
| `image` | A rejected image generation parameter, image generation on a different model family, or an attempt to use the text tokenizer of an image bundle. |
| `forecast` | `forecast` on a non-Chronos-3 model, DRAM admission or other forecast validation failure, non-finite forecast output, or forecast execution failure. |
| `embed` | A wrong model, unsupported field value, or input that fails the text or token limits. |
| `audio` | The input `audio` or `ref_audio` WAV is unreadable or unsupported. |
| `transcribe` | `transcribe` with a refused option or on a model other than Whisper, Parakeet TDT or Granite Speech, `generate` on any of them, or transcription fails. |
| `speak` | `speak` with a refused option or on a model other than Qwen3-TTS, `generate` on Qwen3-TTS, or synthesis fails. |
| `cancel` | A queued or running `image_generate`, `forecast`, `embed`, `transcribe`, or `speak` was canceled before completion. |
| `internal` | An oversize reply, invalid embedding vector, output WAV write failure, tokenizer, template, or cleanup failure, or another unexpected worker exception. |

A model without image support, an invalid path, an unreadable or missing file, a video or audio
suffix, an invalid placeholder span, or an expanded image prompt over `max_seq` produces a
`generate` error.

A failed load closes any device and export it opened. A generation failure during prefill or
decode, or a backend failure during image generation, forecasting, or embedding, unloads the model
so the client can load again. Input validation failures, wrong-model errors, oversize replies, and successful
cancellation keep the model loaded. The worker stays available after
recoverable request errors. It logs cleanup failures during recovery to stderr and replies with
the error that triggered recovery.
