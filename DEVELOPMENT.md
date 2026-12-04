# How this repository is developed

tensix-runner is written for Tenstorrent Tensix NPUs from Tenstorrent's open software stack only.

## What is used

- **Upstream code and tools:** tt-metal and TT-NN at the version pinned in this repository (v0.81.1), the ttsim
  simulator, tt-forge and tt-mlir where named, and Tenstorrent's public documentation and community answers.
- **Model code and weights:** public Hugging Face repositories under the licenses their cards declare; files adapted
  from them keep their copyright lines and are listed in ORIGINS.md.
- **Our own designs:** each change starts as a written specification of our own design (the algorithm, the data
  layout, the API, the tests and their tolerances). The specification is reviewed before any code is written, and it
  contains no third-party code.

## What is not used

While code for this repository is developed, nothing is used from any hardware vendor other than Tenstorrent's open
releases: no other vendor's SDK, source code, documentation, test facility or hardware. Defaults that depend on a
device (core counts, memory banks, L1 sizes) are read from the device at run time; tuned settings are starting
points, not measurements of a particular device.

## How a change is made

1. A specification is written and reviewed for third-party content.
2. A developer who works only from the specification and the public stack implements it in a clean checkout that
   holds this repository, the pinned upstream release and ttsim, and nothing else.
3. The change runs on ttsim through the checks named in [AGENTS.md](AGENTS.md) and [README.md](README.md); its results
   are compared with float64 or bf16 references at the tolerances the specification fixes.
4. Every file's origin is recorded in ORIGINS.md (and NOTICE for files that follow tt-metal), with SPDX headers.
5. Each commit is reviewed for third-party content, including a token comparison against code we may not use, before
   it is pushed; commits are signed.

## Releases before this process

v0.1.0 (2026-11-16) predates it. It was written by Xylolabs from upstream tt-metal, TT-NN and ttsim only (see
ORIGINS.md), and before release a token comparison against code we may not use found no match beyond upstream
code. Releases after v0.1.0 follow the process above.

## Log

| Date | Change | Specification (name, MD5) | Upstream | Checks |
|---|---|---|---|---|
| 2026-11-24 | docs(origins): record every file's origin | 01-origins-md.md, 0fb963254532e4ff23a9568d4dce868a | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | pytest on ttsim (41 passed, 9 skipped; the 3 test_window_decode cases end the simulator process, as they do on the commit before this change, and were left out), tests/test_origins.py (2 passed), ruff check and format |
| 2026-11-25 | fix(export): find the LM head by the name quant4.json declares | 01-lm-head-tensor-name.md, 4945255f42a11f2eb6cd18adfd8ac88c | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | pytest on ttsim (60 passed, 9 skipped, including tests/test_origins.py; the 3 test_window_decode cases end the simulator process, as they do on main, and were left out), ruff check and format, shellcheck |
| 2026-11-25 | fix(cli): check the LM head too | 02-check-covers-head.md, 67291faf28361bf7eb41b766597f6945 | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | pytest on ttsim (67 passed, 9 skipped, including tests/test_origins.py; the 3 test_window_decode cases end the simulator process, as they do on main, and were left out), ruff check and format, shellcheck |
| 2026-11-25 | fix(cli): check counts and lengths before the runner runs | 03-bounds-and-argument-checks.md, 7e8d82787089aed03008f01ccca74b66 | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | pytest on ttsim (97 passed, 9 skipped, including tests/test_origins.py and 30 new tests in tests/test_bounds.py; the 3 test_window_decode cases end the simulator process, as they do on main, and were left out), ruff check and format, shellcheck |
| 2026-11-25 | test(conftest): run the suite on ttsim without the unsupported instruction | 05-ttsim-sfploadmacro-env.md, c2260cbe2092c5123d3089a29ca2deff | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | pytest on ttsim with nothing deselected (103 passed, 9 skipped, exit 0, including the 3 test_window_decode cases, tests/test_origins.py and 3 new tests in tests/test_conftest_env.py), ruff format; ruff check reports only the E402 in tests/test_ops.py that main already has |
| 2026-12-03 | feat(worker): add a stdin/stdout worker (protocol 1) | serve-worker-spec.md, be771882a1a029b69b0bf109a944d8bf | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | on ttsim Blackhole and Wormhole with Qwen3-1.7B BFP4: the worker's rendered prompt, prompt ids and 4 new ids equal `tensix-runner run`'s, a cancel after the first token ends with reason cancel, the next request gives the same ids, unload and exit status 0; pytest without a device (174 passed, 2 skipped, 19 device tests deselected); ruff check and format |
| 2026-12-03 | fix(worker): check prompt ids and keep a queued cancel | serve-worker-fix1-spec.md, 1107e9e60d386266015e41af56fc7943 | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | on ttsim Blackhole with Qwen3-1.7B BFP4, one worker: a generate queued behind the load and canceled ends with reason cancel and no tokens; a prompt id and a stop id equal to the vocabulary size get a generate error and the model stays loaded; the next generate gives its token; exit status 0; pytest without a device (174 passed, 2 skipped, 19 device tests deselected); ruff check and format |
| 2026-12-03 | fix(worker): end a generation on broken input | serve-worker-fix2-spec.md, 31e03c74415e1d25b07ccf4d6d5fc51d | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | on ttsim Blackhole with Qwen3-1.7B BFP4, one worker: an oversize request during generation ends with reason cancel after one token, then a fatal protocol error; the device closes and the worker exits with status 1; host checks without a device: broken frames cancel, trace with kernels is rejected, SIGTERM releases stubbed resources, versions fall back, oversize replies are recoverable, and frame writes handle partial writes; pytest without a device (174 passed, 2 skipped, 19 device tests deselected); ruff check and format; shellcheck |
| 2026-12-04 | feat(gemma4): run gemma-4-12B | gemma4-12b-spec.md, de16018bb58179992771ca8f4838e59f | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | on ttsim Blackhole and Wormhole with gemma-4-12B BFP4: `pcc --layers 0,5 --prefill 32 --decode 2` (a sliding and a full-attention layer) at PCC 0.99962 or more, prefill and decode, and the new device test packs the fused q, k, k matrices bit for bit (bfp4 and bfp8); gemma-4-E2B's layers 0, 4, 13, 14, 15 and 19 at PCC 0.99973 or more on both chips; pytest without a device (183 passed, 2 skipped, 21 deselected); ruff check and format |
| 2026-12-04 | fix(qwen35): keep the decode step's RoPE rows out of L1 until an attention layer uses them | qwen35-decode-l1-spec.md, 92cc140463fa700addfd177075768ff0 | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | on ttsim Blackhole: Qwen3.5-27B BFP4 layers 0, 3, 62 and 63 (`pcc --layers`, prefill 32, decode 2) at PCC 0.999993 or more, where the first decode step stopped on an L1 clash before; Qwen3.5-2B's layers 0, 3, 22 and 23 give the same PCC values and max differences as before the change; Qwen3.5-9B's layers 0, 3, 30 and 31 at PCC 0.99999 or more; pytest without a device (184 passed, 2 skipped, 21 deselected); ruff check and format |
