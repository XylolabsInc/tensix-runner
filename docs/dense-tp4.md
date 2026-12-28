# Dense four-chip decode

The runner can fuse dense all-gather and RMSNorm for single-user text decode with the
`bfp4-packed` exports of Qwen3.8-27B and Muse-Glimmer-1.5-30B and the `bfp8-packed` export of
Muse-Glimmer-1.5-30B. Use TT-NN 0.83.0 and the v0.4.0 tensix-kernels checkout. Replace `FOLDER` with the packed export folder and `PATH`
with the kernels checkout.

```sh
tensix-runner run FOLDER "Write one sentence." --chips 4 --kernels PATH --trace
```

With the fused path enabled, the CLI reserves 96 MiB of trace space for these exports on
four chips. Omit `--trace` for eager decode. Any explicitly selected trace region applies.
To time the same traced path with 512- and 4,096-token prompts and decode at depths 0 and
4,096, run the bench command.

```sh
tensix-runner bench FOLDER --chips 4 --kernels PATH --trace \
  --pp 512,4096 --depth 0,4096 --tg 128 --max-seq 4224
```

At load, the runner checks the packed export, a local four-rank Blackhole ring with two links
per edge, and L1 with the model's live allocations. It prepares both norm layouts before
selecting the path. The load prints `KERNELS` with the kernel packages the model
loaded. On four chips, Qwen3.5-type and Muse-Glimmer models also print `DECODE_PATH`,
`ADMISSION_S` and the reason, including for an export that is not on the list. A preparation or capacity rejection uses stock decode.

The fused path is on by default. `TENSIX_TP4_DENSE_CCL=0` before load turns it off. The selection is fixed at load.
Tokens can differ between the two paths. With the stock path, Muse-Glimmer-1.5-30B can give different tokens when
the same prompt is repeated.

`chat` and `serve` choose the same default trace space. `serve` loads the export and accepts
[framed worker requests](worker-protocol.md) on stdin and stdout.

Image-only CLI starts skip admission. Image prompts, batches, speculative verification and
other chip counts or export revisions use stock operations. Python callers loading Qwen for
image use can pass `tp4_text=False`. Python callers use `load(..., trace=True)`. A zero
`trace_region_size` uses TT-NN's dynamic trace allocator. A fixed trace region for dense
four-chip decode must be at least 96 MiB (`trace_region_size=96 << 20`).

Use one `generate()` call at a time on a model, as in earlier releases. A bad prompt length or
count is rejected before device work. An interrupted or failed admitted request leaves the
model unusable. `model.close()` closes an admitted mesh. A failed trace release or mesh close
leaves the model in the failed state. Stock mesh ownership stays with the caller.

Run `pytest -q tests/test_dense_tp4.py` for the admission and trace lifecycle tests.
