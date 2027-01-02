# TinyASR @LANG@ on Blackhole

This offline bundle uses the original FP32 @PACK@ weights from
[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR/tree/@REV@/checkpoints/float32/@PACK@).
It supports @LANG@ greedy transcription of mono 16 kHz WAV input. The chip computes the
log-mel frontend and the network. The host supplies audio and keeps the greedy token history.

Run `bash install.sh` to create the bundle's Python 3.12 venv with CPU torch, stock TTNN
and SFPI 8.6.0. This needs `uv` and network access to the package indexes and GitHub.
An optional path selects a different venv; set `TT_PYTHON` to its Python when using that path.
Use `bash run.sh --wav speech.wav` for one file. Use `bash run.sh --worker` for
tensix-runner framed requests over stdin and stdout. Use a protocol 1 `transcribe` request.
Use `--weights-dir` for an external checkpoint or source tree. Inference is offline once
dependencies and weights are installed. Thin builds carry an immutable upstream weight pointer;
set `--weights-dir` for the worker or `HF_MODEL` for the ASGI app to use a local source tree.

For the v6 ASGI entry point, run `bash run.sh --http --port 8000` with the same interpreter.
The server binds to loopback by default and processes one request at a time. Send a raw WAV
body up to 32 MiB to `POST /v1/audio/transcriptions`. The response is JSON with a `text` field.
`GET /health` reports readiness. A port supplied with `--port`, `TT_MODEL_PORT` or `PORT`
selects HTTP. With no arguments or port, the worker is the default.
Use the included HTTP wheels when present or provision uvicorn from requirements.txt.

The manifest records the upstream weight revision. See `measurements.json` for the tests run
on this pack. The evaluation clips are from [Google FLEURS](https://huggingface.co/datasets/google/fleurs)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The audio is excluded.
The scoring script normalizes case and punctuation and omits spaces in CER.
