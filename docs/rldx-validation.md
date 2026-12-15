<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->
# RLDX-1.1 GR-1 validation

December 5 and 6, 2026

**Both selected exports pass the action gate on all 16 fixed GR-1 cases in GPU emulation.** The bfp8 recipe promotes one matrix. The bfp4 recipe keeps every decoder matrix at bfloat4_b and every other matrix at bfloat8_b. A fresh calibration reproduced all 126 selected decoder tile records and payloads byte for byte. Independent NumPy measurements of all 32 packed-export action chunks agree with the gate.

**On `03-1`, changing the original checkpoint to BF16 compute fails all three action limits.** The BF16 floor has nMSE 0.10954790, cosine 0.94527108 and nRMSE 0.33098021. Both packed exports pass that case in float32 GPU emulation.

Licensed under the RLWRLD Model License v2.0. Both folders contain the full upstream license and NOTICE. [Upstream license](https://huggingface.co/RLWRLD/RLDX-1.1-FT-GR1/blob/f239edbf3330573660af136295a5476c0db6df6c/LICENSE.md)

## Selected exports

| Folder | Passing cases | Maximum nMSE | Minimum cosine | Maximum nRMSE | Weight payload (bytes) | Safetensors shards (bytes) | All files (bytes / GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bfp8/` | 16/16 | 0.00028362 | 0.99985927 | 0.01684103 | 6,980,248,448 | 6,980,347,728 | 6,980,688,115 / 6.5013 |
| `bfp4/` | 16/16 | 0.00006168 | 0.99996963 | 0.00785340 | 5,243,315,072 | 5,243,414,168 | 5,243,767,288 / 4.8836 |

| Tensor class | Matrices | `bfp8/` | `bfp4/` |
| --- | ---: | --- | --- |
| Decoder attention Q, K, V and output, MLP gate and up | 108 | bfloat8_b, RTN | bfloat4_b, GPTQ damping 0.01 |
| Decoder MLP down | 18 | bfloat8_b, RTN | bfloat4_b, GPTQ damping 0.001 |
| Vision patch convolution and 27 vision blocks | 109 | bfloat8_b, RTN | bfloat8_b, RTN |
| Motion module | 5 | bfloat8_b, RTN | bfloat8_b, RTN |
| Three DeepStack mergers and final vision merger | 8 | bfloat8_b, RTN | bfloat8_b, RTN |
| MSAT, including time and output projections | 61 | bfloat8_b, RTN | bfloat8_b, RTN |
| First embodiment state-encoder projection, `action_model.state_encoder.layer1.W` | 1 | BF16 | bfloat8_b, RTN |
| Other embodiment encoder and decoder projections | 6 | bfloat8_b, RTN | bfloat8_b, RTN |
| Token and cognition embeddings, position tables, mask token, norms and biases | 418 other tensors | BF16 | BF16 |

RTN means round to nearest on the public Tensix tile grid. Each folder contains all 734 policy tensors. The unused LM head is omitted. The promoted BF16 matrix uses the original checkpoint shape and orientation. The GR-1 reader checks its declared format and passes that format to the device matmul loader.

## Per-case action gate

The reference and the emulation both compute in float32 with TF32 disabled. The reference reads the original BF16 checkpoint. The emulation decodes the named export's safetensors. Each evaluation replays episode 999 with the recorded RGB frames, joints, instruction and stored noise. All ten stage outputs are examined for exact shapes and finite values. The gate applies to the decoded 40 × 29 S6 chunk of each of the 16 cases. It requires normalized MSE ≤ 0.001, cosine ≥ 0.995 and normalized RMSE ≤ 0.05. Normalized MSE is squared error divided by reference energy, so its limit also imposes an effective nRMSE limit of 0.03162278.

The fixed case list still gives SHA-256 `04008b7c4dcd814aceea3bead4668c8d7eea99d56bd1da62e23bee303839fde4` for the ordered `sha256sum` listing. The table uses the same FP32 reference for both folders and for the BF16-compute comparison. All 16 S6 chunks per folder were also recomputed with NumPy from the saved float32 outputs.

| Case | bfp8 nMSE | bfp8 cosine | bfp8 nRMSE | bfp4 nMSE | bfp4 cosine | bfp4 nRMSE | BF16 floor nRMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `00-1` | 0.00000076 | 0.99999962 | 0.00087228 | 0.00000142 | 0.99999929 | 0.00119151 | 0.00163871 |
| `00-2` | 0.00000086 | 0.99999958 | 0.00092545 | 0.00000181 | 0.99999911 | 0.00134402 | 0.00132990 |
| `01-1` | 0.00002620 | 0.99998709 | 0.00511892 | 0.00000226 | 0.99999888 | 0.00150334 | 0.00166910 |
| `01-2` | 0.00000085 | 0.99999957 | 0.00092369 | 0.00000144 | 0.99999928 | 0.00119805 | 0.00138778 |
| `02-1` | 0.00000189 | 0.99999906 | 0.00137347 | 0.00001167 | 0.99999417 | 0.00341577 | 0.00178181 |
| `02-2` | 0.00000225 | 0.99999889 | 0.00150039 | 0.00000445 | 0.99999788 | 0.00210890 | 0.00175440 |
| `03-1` | 0.00028362 | 0.99985927 | 0.01684103 | 0.00006168 | 0.99996963 | 0.00785340 | 0.33098021 |
| `03-2` | 0.00000142 | 0.99999929 | 0.00119061 | 0.00000672 | 0.99999664 | 0.00259280 | 0.00173814 |
| `04-1` | 0.00000191 | 0.99999905 | 0.00138286 | 0.00001790 | 0.99999114 | 0.00423105 | 0.00215522 |
| `04-2` | 0.00000141 | 0.99999930 | 0.00118857 | 0.00000388 | 0.99999807 | 0.00197018 | 0.00183371 |
| `05-1` | 0.00000155 | 0.99999923 | 0.00124504 | 0.00000510 | 0.99999745 | 0.00225901 | 0.00179097 |
| `05-2` | 0.00000145 | 0.99999928 | 0.00120509 | 0.00000298 | 0.99999852 | 0.00172596 | 0.00168990 |
| `06-1` | 0.00000154 | 0.99999923 | 0.00124152 | 0.00000387 | 0.99999809 | 0.00196784 | 0.00183219 |
| `06-2` | 0.00000130 | 0.99999935 | 0.00113964 | 0.00000315 | 0.99999843 | 0.00177441 | 0.00168584 |
| `07-1` | 0.00000114 | 0.99999943 | 0.00106977 | 0.00000206 | 0.99999897 | 0.00143586 | 0.00152048 |
| `07-2` | 0.00000089 | 0.99999957 | 0.00094366 | 0.00000251 | 0.99999883 | 0.00158317 | 0.00172875 |

## The right-hand transition on 03-1

The BF16-compute floor itself fails `03-1` on all three bars. Its normalized MSE is **0.10954790**, cosine **0.94527108** and nRMSE **0.33098021**. Changing compute precision on the original weights moves S4 by just 0.0032988 nRMSE and S5 by 0.3693515. The right-hand joints account for 99.91% of squared S6 error. Steps 12 and 13 together account for 99.92%. All other floor cases pass, with maximum nRMSE 0.00215522 on `04-1`.

Zero-based joint 24 across the transition, in the decoded GR-1 joint units

| Run | Step 12 | Step 13 | Step 14 |
| --- | ---: | ---: | ---: |
| Reference, original weights and FP32 compute | -3.00000 | -2.85800 | 3.00000 |
| Floor, original weights and BF16 compute | 3.00000 | 3.00000 | 3.00000 |
| Original all-RTN bfp8 | -3.00000 | 2.86413 | 3.00000 |
| Selected bfp8 | -3.00000 | -2.43546 | 3.00000 |
| Selected bfp4 | -3.00000 | -3.00000 | 3.00000 |

In the original all-RTN bfp8 run, step 13 accounts for 99.90% of squared chunk error on `03-1`. Both selected folders recover the crossing between steps 13 and 14. The bfp8 output retains a visible amplitude error at step 13. The earlier control with exact cognition and only the action model rounded gave 0.11219817 nRMSE on this case.

## Precision search and packed cost

The first bfp8 candidate passed. Promoting blocks 20-26 as well increased its payload. Keeping the whole nondecoder at BF16 made a different case, `06-1`, fail at 0.16169140 nRMSE. The table lists every distinct mix that passed. All use one recipe for every case.

| Decoder | Passing mix | Worst nRMSE | Added weight bytes | Total weight bytes | Folder bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| bfp8 RTN | MSAT, all embodiment MLPs and all DeepStack mergers in BF16 | 0.00516814 | 1,353,146,368 | 8,332,903,296 | 8,333,312,275 |
| bfp8 RTN | Same promotions plus vision blocks 20-26 | 0.00658248 | 1,452,785,152 | 8,432,542,080 | 8,432,938,452 |
| bfp8 RTN | MSAT and all embodiment MLPs in BF16 | 0.00966215 | 1,240,342,528 | 8,220,099,456 | 8,220,511,307 |
| bfp8 RTN | Embodiment MLPs and DeepStack mergers in BF16 | 0.00612034 | 187,269,120 | 7,167,026,048 | 7,167,461,046 |
| bfp8 RTN | Only vision block 26 in BF16 | 0.00596854 | 14,234,112 | 6,993,991,040 | 6,994,429,318 |
| bfp8 RTN | Only the first state-encoder projection in BF16 | 0.01684103 | 491,520 | 6,980,248,448 | 6,980,688,115 |
| bfp4 GPTQ | Only the down projections use damping 0.001, all other decoder projections use 0.01 | 0.00785340 | 0 | 5,243,315,072 | 5,243,767,288 |

Weight bytes include the BF16 parameters and the physical tile payload, including padding. Added bytes are relative to the original same-width RTN decoder folder. Both selected folder sizes were measured. For the other passing trials, folder sizes were calculated from the shard headers, tensor offsets and serialized manifests. This calculation reproduced every header byte, both manifests and total size for the original and selected bfp8 folders.

### Minimum bfp8 promotion

All 316 candidate matrices have a positive cost to promote. For each matrix the increment is twice its logical element count less its existing packed tile bytes. Only five matrices cost at most 491,520 extra bytes. Enumerating every subset under or at that bound gives exactly the eight rows below. The final row passed all 16 cases. Each other row was eliminated by its measured failure on `03-1`. The other 311 individual matrices already cost more than the winning promotion.

| Whole matrices promoted to BF16 | Added packed weight bytes | `03-1` nRMSE |
| --- | ---: | ---: |
| Baseline | 0 | 0.22590067 |
| Motion extraction conv0 | 15,360 | 0.25515187 |
| Motion encoder output projection | 245,760 | 0.22347839 |
| Both motion projections | 261,120 | 0.23888013 |
| First MSAT timestep projection | 368,640 | 0.22632716 |
| Motion extraction conv0 and first timestep projection | 384,000 | 0.25936622 |
| Embodiment action decoder layer 2 | 491,520 | 0.22571161 |
| Embodiment state encoder layer 1 | 491,520 | 0.01684103 |

The selected matrix has shape `[8, 64, 1024]`. Its original tile payload is 557,056 bytes and its BF16 payload is 1,048,576 bytes. The minimum applies to whole-matrix BF16 promotions from the specified RTN bfp8 baseline.

### Calibrating the bfp4 decoder

RTN passed 11/16 with the bfp8 winner’s state-encoder promotion, with the full MSAT, embodiment and DeepStack promotions, with blocks 20-26 added, and with every nondecoder matrix in BF16. All four runs failed `02-1`, `03-2`, `04-1`, `05-2` and `06-2`. The worst nRMSE values were 0.23966751, 0.23966118, 0.23965971 and 0.23965377 respectively.

GPTQ used the 64 observations from episodes 995-998, two anchors for each of the eight GR-1 sets per episode. The calibration program rejects episode 999 from file metadata. It records the dataset, episode, frame and SHA-256 of each input. It collects the actual inputs to each decoder projection at FP32 compute with TF32 off, uses activation ordering and searches shared exponent offsets −1 and 0. Gate outputs are used to select the global recipe. The calibration itself reads only the separate episodes.

With all other matrices at bfloat8_b, constant damping 0.01 passed 14/16 and missed `05-2` and `06-1`. Damping 0.001 also passed 14/16 and missed `03-1` and `05-1`. All 126 nonuniform assignments of RTN versus the 0.01 GPTQ calibration across the seven decoder projection classes had a failing case. Using 0.001 solely for the 18 MLP down projections and 0.01 for the other 108 projections passed all 16. Median S6 nRMSE fell from 0.00500635 in the original RTN bfp4 run to 0.00187113. The resulting weight payload equals the original bfp4 payload exactly, the minimum at the prescribed formats.

## Stage diagnostics and simulator coverage

All ten outputs were finite with their prescribed shapes for every GPU replay. A flag compares each stage and case to 1.5 times its own BF16-compute floor.

| Stage | bfp8 min PCC | bfp8 max nRMSE | bfp8 flags / 16 | bfp4 min PCC | bfp4 max nRMSE | bfp4 flags / 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 block 1 | 0.99994602 | 0.01038974 | 0 | 0.99994602 | 0.01038974 | 0 |
| S1 block 8 | 0.99992675 | 0.01209670 | 0 | 0.99992675 | 0.01209670 | 0 |
| S2 motion | 0.99991233 | 0.01328668 | 0 | 0.99991233 | 0.01328668 | 0 |
| DeepStack block 8 | 0.99990716 | 0.01386676 | 0 | 0.99990716 | 0.01386676 | 0 |
| DeepStack block 16 | 0.99987733 | 0.01573230 | 0 | 0.99987733 | 0.01573230 | 0 |
| DeepStack block 24 | 0.99956699 | 0.02958279 | 14 | 0.99956699 | 0.02958279 | 14 |
| S3 final merger | 0.99966727 | 0.02579603 | 0 | 0.99966727 | 0.02579603 | 0 |
| S4 cognition | 0.99998249 | 0.00593243 | 1 | 0.99971533 | 0.02386601 | 16 |
| S5 Euler output | 0.99981641 | 0.01921835 | 1 | 0.99993676 | 0.01132083 | 2 |
| S6 decoded action | 0.99985740 | 0.01684103 | 1 | 0.99996907 | 0.00785340 | 2 |

Block 24 retains the original measurable feature error in both folders. Its maximum nRMSE is 0.02958279, and 14/16 cases are flagged. Stage diagnostics explain where differences enter. Only the S6 chunk determines the numerical gate.

The earlier Blackhole runs exercised S1 blocks 0-1 on all 16 cases, block 8 and its first DeepStack merger on all 16 from the saved block 7 residual, and S2 through motion on `00-1`. Their maximum nRMSE values were 0.01263332, 0.01246048, 0.01445759 and 0.01343871, respectively. All vision, motion and merger tensors in the selected exports have the same bytes as in those runs. Blocks 2-7 used GPU emulation as the input to the block 8 window.

### Blackhole simulator windows on December 5 and 6

These serial simulator runs used a three-hour budget. Each window starts from float32 residuals of the named packed export's GPU emulation. The selected exports have identical vision weights, motion weights and merger weights. Those windows use `bfp8/`.

For S2, the input is the output of vision block 9 immediately before motion. The full upstream reference and floor supply the post-motion targets. The earlier `00-1` result includes block 9 on ttsim from the block 7 window. For blocks 2-7, each two-block check starts from the emulated output of block 1, 3 or 5 and records the output of both blocks. The early vision windows cover both observations from set 00. Later windows prioritize the case with the largest action error, `03-1`. Each result includes exact-shape and finiteness checks. PCC and the 1.5-times-floor flag are stage diagnostics.

All 15 outstanding S2 cases finished. The one new floor flag is `05-2`, with nRMSE 0.01037519 against a BF16 floor of 0.00691473 (1.50045 ×). The earlier `00-1` window had nRMSE 0.01343871. Together they cover motion on all 16 cases. All six vision blocks from 2 through 7 finished on both `00-1` and `00-2`. None of these 12 outputs exceeded its floor diagnostic.

The input capture ran the canonical policy at each precision. All 16 decoded chunks matched the saved chunks bit for bit for the selected GPU export, the original reference and the BF16 floor before any residual was used. The simulator writes each completed case and stage atomically.

Additional captures for `03-1` and `00-1` saved the inputs to the later vision blocks, mergers and decoder pairs. The decoder inputs preserve the full prompt through the entry to layer 4 and the compressed sequence thereafter. The fourth-step action features, action state and pre-normalization action chunk were captured separately for all 16 cases in both formats. Reapplying the fourth Euler update in GPU emulation reproduced the original S5 tensor exactly for each case. Each capture also reproduced the complete saved action chunk bit for bit. Two earlier capture runs exited before producing a case, and replacement replays supplied the arrays used here. The fourth-step MSAT capture saved the outputs of single-stream blocks 5, 6 and 7 for `03-1` and `00-1`. It required exactly four visits to each block and reproduced the canonical chunk for both exports, the reference and the floor.

The state-encoder capture saved the normalized 64-channel state row, the first projection before ReLU and the 1,536-channel output from the second projection. This isolates the one BF16-promoted matrix in `bfp8/`. Each of the 64 upstream replays (two exports, reference and BF16 floor across 16 cases) reproduced its saved S6 chunk exactly.

The residual captures run `scripts/rldx_window_inputs.py` in `emulate`, `reference` and `floor` modes against the canonical replays, saving `vision.block9`, `vision.block1`, `vision.block3` and `vision.block5` for emulation inputs and `vision.block2` through `vision.block7` for reference and floor targets.

| Format | New ttsim output | Cases | Lowest PCC | Largest nMSE | Lowest cosine | Largest nRMSE | Floor flags |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bfp8/` | S2 motion | 15 | 0.99994551 | 0.00012369 | 0.99994551 | 0.01112148 | 1 |
| `bfp8/` | Vision block 2 | 2 | 0.99993199 | 0.00013584 | 0.99993208 | 0.01165524 | 0 |
| `bfp8/` | Vision block 3 | 2 | 0.99991826 | 0.00016344 | 0.99991834 | 0.01278440 | 0 |
| `bfp8/` | Vision block 4 | 2 | 0.99992157 | 0.00015704 | 0.99992158 | 0.01253152 | 0 |
| `bfp8/` | Vision block 5 | 2 | 0.99991207 | 0.00017610 | 0.99991206 | 0.01327031 | 0 |
| `bfp8/` | Vision block 6 | 2 | 0.99992271 | 0.00015460 | 0.99992271 | 0.01243397 | 0 |
| `bfp8/` | Vision block 7 | 2 | 0.99992363 | 0.00015277 | 0.99992363 | 0.01236017 | 0 |
| `bfp8/` | Vision block 10 | 1 | 0.99994904 | 0.00010196 | 0.99994904 | 0.01009766 | 0 |
| `bfp8/` | Vision block 11 | 1 | 0.99994859 | 0.00010286 | 0.99994859 | 0.01014176 | 0 |
| `bfp8/` | Vision block 12 | 1 | 0.99994787 | 0.00010429 | 0.99994788 | 0.01021209 | 0 |
| `bfp8/` | Vision block 13 | 1 | 0.99994755 | 0.00010494 | 0.99994755 | 0.01024387 | 0 |
| `bfp8/` | Vision block 16 | 1 | 0.99994592 | 0.00010824 | 0.99994591 | 0.01040390 | 0 |
| `bfp8/` | Vision block 17 | 1 | 0.99994223 | 0.00011558 | 0.99994223 | 0.01075102 | 0 |
| `bfp8/` | Vision block 24 | 1 | 0.99990192 | 0.00019568 | 0.99990216 | 0.01398840 | 0 |
| `bfp8/` | Vision block 25 | 1 | 0.99981697 | 0.00036483 | 0.99981757 | 0.01910048 | 0 |
| `bfp8/` | Vision block 26 | 1 | 0.99992929 | 0.00014143 | 0.99992931 | 0.01189239 | 0 |
| `bfp8/` | S3.deep1 | 1 | 0.99989397 | 0.00021206 | 0.99989397 | 0.01456214 | 0 |
| `bfp8/` | S3.deep2 | 1 | 0.99961002 | 0.00078244 | 0.99961011 | 0.02797209 | 1 |
| `bfp8/` | S3 | 1 | 0.99971564 | 0.00056867 | 0.99971564 | 0.02384685 | 0 |
| `bfp4/` | Decoder input to layer 6 | 1 | 0.99983640 | 0.00032822 | 0.99983643 | 0.01811674 | 1 |
| `bfp8/` | Decoder input to layer 6 | 1 | 0.99989672 | 0.00020720 | 0.99989674 | 0.01439450 | 0 |
| `bfp4/` | S4 cognition, final decoder pair | 1 | 0.99988657 | 0.00022687 | 0.99988657 | 0.01506226 | 1 |
| `bfp8/` | S4 cognition, final decoder pair | 1 | 0.99999002 | 0.00002065 | 0.99999002 | 0.00454434 | 0 |
| `bfp4/` | S5 state encoder, first projection | 16 | 0.99994334 | 0.00011429 | 0.99994324 | 0.01069051 | 16 |
| `bfp8/` | S5 state encoder, first projection | 16 | 0.99999526 | 0.00001004 | 0.99999528 | 0.00316924 | 0 |
| `bfp4/` | S5 state encoder, second projection | 16 | 0.99997722 | 0.00005191 | 0.99997722 | 0.00720510 | 16 |
| `bfp8/` | S5 state encoder, second projection | 16 | 0.99998725 | 0.00002691 | 0.99998725 | 0.00518700 | 0 |
| `bfp4/` | S5 fourth flow step, MSAT single-stream block 6 | 1 | 0.99996494 | 0.00008177 | 0.99996494 | 0.00904264 | 0 |
| `bfp8/` | S5 fourth flow step, MSAT single-stream block 6 | 1 | 0.99997000 | 0.00006444 | 0.99997000 | 0.00802772 | 0 |
| `bfp4/` | S5 fourth flow step, MSAT single-stream block 7 | 1 | 0.99996485 | 0.00008193 | 0.99996485 | 0.00905148 | 0 |
| `bfp8/` | S5 fourth flow step, MSAT single-stream block 7 | 1 | 0.99997003 | 0.00006439 | 0.99997003 | 0.00802459 | 0 |
| `bfp4/` | S5 fourth action decode and Euler update | 16 | 0.99993575 | 0.00013085 | 0.99993607 | 0.01143877 | 2 |
| `bfp8/` | S5 fourth action decode and Euler update | 16 | 0.99981693 | 0.00036767 | 0.99981748 | 0.01917465 | 1 |
| `bfp4/` | S6 inverse joint normalization | 16 | 0.99996907 | 0.00006168 | 0.99996963 | 0.00785340 | 2 |
| `bfp8/` | S6 inverse joint normalization | 16 | 0.99985740 | 0.00028362 | 0.99985927 | 0.01684103 | 1 |
| `bfp4/` | S6 from the simulated fourth update | 16 | 0.99996853 | 0.00006272 | 0.99996909 | 0.00791944 | 3 |
| `bfp8/` | S6 from the simulated fourth update | 16 | 0.99985956 | 0.00027955 | 0.99986138 | 0.01671960 | 1 |

<details>
<summary>Every completed simulator window output</summary>

| Format | Output | Case | PCC | nMSE | Cosine | nRMSE | BF16 floor nRMSE | Above 1.5 × floor |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `bfp8/` | S2 motion | `00-2` | 0.99994690 | 0.00010691 | 0.99994690 | 0.01033981 | 0.01412394 | No |
| `bfp8/` | S2 motion | `01-1` | 0.99994925 | 0.00010351 | 0.99994925 | 0.01017375 | 0.00731178 | No |
| `bfp8/` | S2 motion | `01-2` | 0.99994793 | 0.00010463 | 0.99994794 | 0.01022898 | 0.00713538 | No |
| `bfp8/` | S2 motion | `02-1` | 0.99994826 | 0.00010358 | 0.99994826 | 0.01017757 | 0.00966371 | No |
| `bfp8/` | S2 motion | `02-2` | 0.99994937 | 0.00010140 | 0.99994937 | 0.01006966 | 0.00700333 | No |
| `bfp8/` | S2 motion | `03-1` | 0.99994803 | 0.00010394 | 0.99994803 | 0.01019491 | 0.00810121 | No |
| `bfp8/` | S2 motion | `03-2` | 0.99994885 | 0.00010258 | 0.99994886 | 0.01012838 | 0.00840438 | No |
| `bfp8/` | S2 motion | `04-1` | 0.99995053 | 0.00009895 | 0.99995053 | 0.00994731 | 0.00957901 | No |
| `bfp8/` | S2 motion | `04-2` | 0.99994967 | 0.00010068 | 0.99994968 | 0.01003391 | 0.00971854 | No |
| `bfp8/` | S2 motion | `05-1` | 0.99994836 | 0.00010450 | 0.99994836 | 0.01022247 | 0.00827697 | No |
| `bfp8/` | S2 motion | `05-2` | 0.99994617 | 0.00010764 | 0.99994618 | 0.01037519 | 0.00691473 | Yes |
| `bfp8/` | S2 motion | `06-1` | 0.99994943 | 0.00010116 | 0.99994943 | 0.01005797 | 0.00742078 | No |
| `bfp8/` | S2 motion | `06-2` | 0.99994965 | 0.00010077 | 0.99994966 | 0.01003828 | 0.00936798 | No |
| `bfp8/` | S2 motion | `07-1` | 0.99994601 | 0.00011923 | 0.99994600 | 0.01091923 | 0.01141499 | No |
| `bfp8/` | S2 motion | `07-2` | 0.99994551 | 0.00012369 | 0.99994551 | 0.01112148 | 0.00853525 | No |
| `bfp8/` | Vision block 2 | `00-1` | 0.99993199 | 0.00013584 | 0.99993208 | 0.01165524 | 0.00987388 | No |
| `bfp8/` | Vision block 2 | `00-2` | 0.99993395 | 0.00013197 | 0.99993402 | 0.01148787 | 0.00982037 | No |
| `bfp8/` | Vision block 3 | `00-1` | 0.99991826 | 0.00016344 | 0.99991834 | 0.01278440 | 0.01118226 | No |
| `bfp8/` | Vision block 3 | `00-2` | 0.99991857 | 0.00016282 | 0.99991863 | 0.01276027 | 0.01116523 | No |
| `bfp8/` | Vision block 4 | `00-1` | 0.99992157 | 0.00015704 | 0.99992158 | 0.01253152 | 0.01145164 | No |
| `bfp8/` | Vision block 4 | `00-2` | 0.99992244 | 0.00015534 | 0.99992243 | 0.01246356 | 0.01139366 | No |
| `bfp8/` | Vision block 5 | `00-1` | 0.99991207 | 0.00017610 | 0.99991206 | 0.01327031 | 0.01205833 | No |
| `bfp8/` | Vision block 5 | `00-2` | 0.99991378 | 0.00017270 | 0.99991376 | 0.01314151 | 0.01189748 | No |
| `bfp8/` | Vision block 6 | `00-1` | 0.99992271 | 0.00015460 | 0.99992271 | 0.01243397 | 0.01163554 | No |
| `bfp8/` | Vision block 6 | `00-2` | 0.99992353 | 0.00015298 | 0.99992351 | 0.01236846 | 0.01151563 | No |
| `bfp8/` | Vision block 7 | `00-1` | 0.99992363 | 0.00015277 | 0.99992363 | 0.01236017 | 0.01155337 | No |
| `bfp8/` | Vision block 7 | `00-2` | 0.99992372 | 0.00015260 | 0.99992370 | 0.01235327 | 0.01149022 | No |
| `bfp8/` | Vision block 10 | `03-1` | 0.99994904 | 0.00010196 | 0.99994904 | 0.01009766 | 0.00865986 | No |
| `bfp8/` | Vision block 11 | `03-1` | 0.99994859 | 0.00010286 | 0.99994859 | 0.01014176 | 0.00925256 | No |
| `bfp8/` | Vision block 12 | `03-1` | 0.99994787 | 0.00010429 | 0.99994788 | 0.01021209 | 0.00956519 | No |
| `bfp8/` | Vision block 13 | `03-1` | 0.99994755 | 0.00010494 | 0.99994755 | 0.01024387 | 0.00979830 | No |
| `bfp8/` | Vision block 16 | `03-1` | 0.99994592 | 0.00010824 | 0.99994591 | 0.01040390 | 0.01068330 | No |
| `bfp8/` | Vision block 17 | `03-1` | 0.99994223 | 0.00011558 | 0.99994223 | 0.01075102 | 0.01048009 | No |
| `bfp8/` | Vision block 24 | `03-1` | 0.99990192 | 0.00019568 | 0.99990216 | 0.01398840 | 0.01087941 | No |
| `bfp8/` | Vision block 25 | `03-1` | 0.99981697 | 0.00036483 | 0.99981757 | 0.01910048 | 0.01589086 | No |
| `bfp8/` | Vision block 26 | `03-1` | 0.99992929 | 0.00014143 | 0.99992931 | 0.01189239 | 0.01646900 | No |
| `bfp8/` | S3.deep1 | `03-1` | 0.99989397 | 0.00021206 | 0.99989397 | 0.01456214 | 0.01158469 | No |
| `bfp8/` | S3.deep2 | `03-1` | 0.99961002 | 0.00078244 | 0.99961011 | 0.02797209 | 0.01674867 | Yes |
| `bfp8/` | S3 | `03-1` | 0.99971564 | 0.00056867 | 0.99971564 | 0.02384685 | 0.01642758 | No |
| `bfp4/` | Decoder input to layer 6 | `03-1` | 0.99983640 | 0.00032822 | 0.99983643 | 0.01811674 | 0.00972581 | Yes |
| `bfp8/` | Decoder input to layer 6 | `03-1` | 0.99989672 | 0.00020720 | 0.99989674 | 0.01439450 | 0.00972581 | No |
| `bfp4/` | S4 cognition, final decoder pair | `03-1` | 0.99988657 | 0.00022687 | 0.99988657 | 0.01506226 | 0.00329885 | Yes |
| `bfp8/` | S4 cognition, final decoder pair | `03-1` | 0.99999002 | 0.00002065 | 0.99999002 | 0.00454434 | 0.00329885 | No |
| `bfp4/` | S5 state encoder, first projection | `00-1` | 0.99994964 | 0.00010060 | 0.99994971 | 0.01003002 | 0.00292426 | Yes |
| `bfp4/` | S5 state encoder, first projection | `00-2` | 0.99995312 | 0.00009336 | 0.99995339 | 0.00966240 | 0.00287146 | Yes |
| `bfp4/` | S5 state encoder, first projection | `01-1` | 0.99995111 | 0.00009767 | 0.99995118 | 0.00988276 | 0.00280790 | Yes |
| `bfp4/` | S5 state encoder, first projection | `01-2` | 0.99995306 | 0.00009362 | 0.99995323 | 0.00967584 | 0.00274629 | Yes |
| `bfp4/` | S5 state encoder, first projection | `02-1` | 0.99994921 | 0.00010207 | 0.99994898 | 0.01010286 | 0.00274990 | Yes |
| `bfp4/` | S5 state encoder, first projection | `02-2` | 0.99995487 | 0.00009010 | 0.99995529 | 0.00949218 | 0.00280103 | Yes |
| `bfp4/` | S5 state encoder, first projection | `03-1` | 0.99994401 | 0.00011245 | 0.99994383 | 0.01060417 | 0.00308151 | Yes |
| `bfp4/` | S5 state encoder, first projection | `03-2` | 0.99994929 | 0.00009893 | 0.99995054 | 0.00994644 | 0.00305453 | Yes |
| `bfp4/` | S5 state encoder, first projection | `04-1` | 0.99994525 | 0.00011035 | 0.99994491 | 0.01050478 | 0.00281979 | Yes |
| `bfp4/` | S5 state encoder, first projection | `04-2` | 0.99995078 | 0.00009514 | 0.99995252 | 0.00975402 | 0.00291091 | Yes |
| `bfp4/` | S5 state encoder, first projection | `05-1` | 0.99994646 | 0.00010727 | 0.99994641 | 0.01035697 | 0.00287492 | Yes |
| `bfp4/` | S5 state encoder, first projection | `05-2` | 0.99995275 | 0.00009225 | 0.99995394 | 0.00960490 | 0.00278121 | Yes |
| `bfp4/` | S5 state encoder, first projection | `06-1` | 0.99994334 | 0.00011429 | 0.99994324 | 0.01069051 | 0.00296758 | Yes |
| `bfp4/` | S5 state encoder, first projection | `06-2` | 0.99995185 | 0.00009531 | 0.99995236 | 0.00976251 | 0.00304946 | Yes |
| `bfp4/` | S5 state encoder, first projection | `07-1` | 0.99995508 | 0.00008953 | 0.99995536 | 0.00946216 | 0.00270136 | Yes |
| `bfp4/` | S5 state encoder, first projection | `07-2` | 0.99994951 | 0.00010089 | 0.99994969 | 0.01004427 | 0.00282319 | Yes |
| `bfp8/` | S5 state encoder, first projection | `00-1` | 0.99999581 | 0.00000876 | 0.99999583 | 0.00296026 | 0.00292426 | No |
| `bfp8/` | S5 state encoder, first projection | `00-2` | 0.99999621 | 0.00000762 | 0.99999623 | 0.00276110 | 0.00287146 | No |
| `bfp8/` | S5 state encoder, first projection | `01-1` | 0.99999617 | 0.00000785 | 0.99999617 | 0.00280256 | 0.00280790 | No |
| `bfp8/` | S5 state encoder, first projection | `01-2` | 0.99999653 | 0.00000729 | 0.99999653 | 0.00270065 | 0.00274629 | No |
| `bfp8/` | S5 state encoder, first projection | `02-1` | 0.99999635 | 0.00000733 | 0.99999635 | 0.00270812 | 0.00274990 | No |
| `bfp8/` | S5 state encoder, first projection | `02-2` | 0.99999618 | 0.00000852 | 0.99999624 | 0.00291926 | 0.00280103 | No |
| `bfp8/` | S5 state encoder, first projection | `03-1` | 0.99999526 | 0.00001004 | 0.99999528 | 0.00316924 | 0.00308151 | No |
| `bfp8/` | S5 state encoder, first projection | `03-2` | 0.99999560 | 0.00000862 | 0.99999571 | 0.00293571 | 0.00305453 | No |
| `bfp8/` | S5 state encoder, first projection | `04-1` | 0.99999581 | 0.00000884 | 0.99999582 | 0.00297278 | 0.00281979 | No |
| `bfp8/` | S5 state encoder, first projection | `04-2` | 0.99999601 | 0.00000785 | 0.99999615 | 0.00280203 | 0.00291091 | No |
| `bfp8/` | S5 state encoder, first projection | `05-1` | 0.99999571 | 0.00000872 | 0.99999573 | 0.00295320 | 0.00287492 | No |
| `bfp8/` | S5 state encoder, first projection | `05-2` | 0.99999598 | 0.00000790 | 0.99999609 | 0.00281075 | 0.00278121 | No |
| `bfp8/` | S5 state encoder, first projection | `06-1` | 0.99999568 | 0.00000967 | 0.99999569 | 0.00311002 | 0.00296758 | No |
| `bfp8/` | S5 state encoder, first projection | `06-2` | 0.99999527 | 0.00000930 | 0.99999535 | 0.00304931 | 0.00304946 | No |
| `bfp8/` | S5 state encoder, first projection | `07-1` | 0.99999623 | 0.00000757 | 0.99999626 | 0.00275203 | 0.00270136 | No |
| `bfp8/` | S5 state encoder, first projection | `07-2` | 0.99999614 | 0.00000770 | 0.99999615 | 0.00277405 | 0.00282319 | No |
| `bfp4/` | S5 state encoder, second projection | `00-1` | 0.99998649 | 0.00002727 | 0.99998649 | 0.00522177 | 0.00328513 | Yes |
| `bfp4/` | S5 state encoder, second projection | `00-2` | 0.99998769 | 0.00002502 | 0.99998769 | 0.00500151 | 0.00268486 | Yes |
| `bfp4/` | S5 state encoder, second projection | `01-1` | 0.99998622 | 0.00002827 | 0.99998622 | 0.00531704 | 0.00318101 | Yes |
| `bfp4/` | S5 state encoder, second projection | `01-2` | 0.99998694 | 0.00002668 | 0.99998694 | 0.00516562 | 0.00294684 | Yes |
| `bfp4/` | S5 state encoder, second projection | `02-1` | 0.99998351 | 0.00003329 | 0.99998351 | 0.00577008 | 0.00312420 | Yes |
| `bfp4/` | S5 state encoder, second projection | `02-2` | 0.99998704 | 0.00003382 | 0.99998704 | 0.00581542 | 0.00334061 | Yes |
| `bfp4/` | S5 state encoder, second projection | `03-1` | 0.99997722 | 0.00005017 | 0.99997722 | 0.00708332 | 0.00384444 | Yes |
| `bfp4/` | S5 state encoder, second projection | `03-2` | 0.99998178 | 0.00003786 | 0.99998177 | 0.00615321 | 0.00356517 | Yes |
| `bfp4/` | S5 state encoder, second projection | `04-1` | 0.99997886 | 0.00004652 | 0.99997886 | 0.00682035 | 0.00350338 | Yes |
| `bfp4/` | S5 state encoder, second projection | `04-2` | 0.99998078 | 0.00004377 | 0.99998078 | 0.00661586 | 0.00381651 | Yes |
| `bfp4/` | S5 state encoder, second projection | `05-1` | 0.99997996 | 0.00004561 | 0.99997997 | 0.00675318 | 0.00327125 | Yes |
| `bfp4/` | S5 state encoder, second projection | `05-2` | 0.99998616 | 0.00003024 | 0.99998616 | 0.00549885 | 0.00303940 | Yes |
| `bfp4/` | S5 state encoder, second projection | `06-1` | 0.99997815 | 0.00005191 | 0.99997815 | 0.00720510 | 0.00420421 | Yes |
| `bfp4/` | S5 state encoder, second projection | `06-2` | 0.99998482 | 0.00003587 | 0.99998482 | 0.00598951 | 0.00357493 | Yes |
| `bfp4/` | S5 state encoder, second projection | `07-1` | 0.99998631 | 0.00002839 | 0.99998630 | 0.00532851 | 0.00305538 | Yes |
| `bfp4/` | S5 state encoder, second projection | `07-2` | 0.99998408 | 0.00003204 | 0.99998407 | 0.00566063 | 0.00357066 | Yes |
| `bfp8/` | S5 state encoder, second projection | `00-1` | 0.99999163 | 0.00001717 | 0.99999162 | 0.00414388 | 0.00328513 | No |
| `bfp8/` | S5 state encoder, second projection | `00-2` | 0.99999336 | 0.00001372 | 0.99999336 | 0.00370414 | 0.00268486 | No |
| `bfp8/` | S5 state encoder, second projection | `01-1` | 0.99999256 | 0.00001588 | 0.99999256 | 0.00398531 | 0.00318101 | No |
| `bfp8/` | S5 state encoder, second projection | `01-2` | 0.99999276 | 0.00001508 | 0.99999275 | 0.00388277 | 0.00294684 | No |
| `bfp8/` | S5 state encoder, second projection | `02-1` | 0.99999196 | 0.00001621 | 0.99999195 | 0.00402565 | 0.00312420 | No |
| `bfp8/` | S5 state encoder, second projection | `02-2` | 0.99999348 | 0.00001529 | 0.99999347 | 0.00391043 | 0.00334061 | No |
| `bfp8/` | S5 state encoder, second projection | `03-1` | 0.99998725 | 0.00002691 | 0.99998725 | 0.00518700 | 0.00384444 | No |
| `bfp8/` | S5 state encoder, second projection | `03-2` | 0.99999164 | 0.00001679 | 0.99999163 | 0.00409737 | 0.00356517 | No |
| `bfp8/` | S5 state encoder, second projection | `04-1` | 0.99999149 | 0.00001836 | 0.99999149 | 0.00428524 | 0.00350338 | No |
| `bfp8/` | S5 state encoder, second projection | `04-2` | 0.99999229 | 0.00001734 | 0.99999229 | 0.00416359 | 0.00381651 | No |
| `bfp8/` | S5 state encoder, second projection | `05-1` | 0.99999071 | 0.00001904 | 0.99999071 | 0.00436314 | 0.00327125 | No |
| `bfp8/` | S5 state encoder, second projection | `05-2` | 0.99999249 | 0.00001520 | 0.99999248 | 0.00389919 | 0.00303940 | No |
| `bfp8/` | S5 state encoder, second projection | `06-1` | 0.99998894 | 0.00002432 | 0.99998894 | 0.00493152 | 0.00420421 | No |
| `bfp8/` | S5 state encoder, second projection | `06-2` | 0.99999143 | 0.00001717 | 0.99999143 | 0.00414362 | 0.00357493 | No |
| `bfp8/` | S5 state encoder, second projection | `07-1` | 0.99999258 | 0.00001536 | 0.99999257 | 0.00391909 | 0.00305538 | No |
| `bfp8/` | S5 state encoder, second projection | `07-2` | 0.99999097 | 0.00001816 | 0.99999097 | 0.00426196 | 0.00357066 | No |
| `bfp4/` | S5 fourth flow step, MSAT single-stream block 6 | `03-1` | 0.99996494 | 0.00008177 | 0.99996494 | 0.00904264 | 0.01919971 | No |
| `bfp8/` | S5 fourth flow step, MSAT single-stream block 6 | `03-1` | 0.99997000 | 0.00006444 | 0.99997000 | 0.00802772 | 0.01919971 | No |
| `bfp4/` | S5 fourth flow step, MSAT single-stream block 7 | `03-1` | 0.99996485 | 0.00008193 | 0.99996485 | 0.00905148 | 0.01924927 | No |
| `bfp8/` | S5 fourth flow step, MSAT single-stream block 7 | `03-1` | 0.99997003 | 0.00006439 | 0.99997003 | 0.00802459 | 0.01924927 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `00-1` | 0.99999682 | 0.00000642 | 0.99999682 | 0.00253436 | 0.00292449 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `00-2` | 0.99999575 | 0.00000796 | 0.99999609 | 0.00282152 | 0.00299016 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `01-1` | 0.99999536 | 0.00000947 | 0.99999530 | 0.00307789 | 0.00313329 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `01-2` | 0.99999699 | 0.00000592 | 0.99999704 | 0.00243321 | 0.00298458 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `02-1` | 0.99998198 | 0.00003590 | 0.99998205 | 0.00599164 | 0.00296332 | Yes |
| `bfp4/` | S5 fourth action decode and Euler update | `02-2` | 0.99999323 | 0.00001374 | 0.99999333 | 0.00370646 | 0.00342578 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `03-1` | 0.99993575 | 0.00013085 | 0.99993607 | 0.01143877 | 0.36935151 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `03-2` | 0.99998999 | 0.00002071 | 0.99998967 | 0.00455069 | 0.00331624 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `04-1` | 0.99996704 | 0.00006651 | 0.99996697 | 0.00815513 | 0.00338020 | Yes |
| `bfp4/` | S5 fourth action decode and Euler update | `04-2` | 0.99999288 | 0.00001426 | 0.99999287 | 0.00377611 | 0.00309635 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `05-1` | 0.99998895 | 0.00002278 | 0.99998884 | 0.00477280 | 0.00334129 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `05-2` | 0.99999525 | 0.00000982 | 0.99999521 | 0.00313327 | 0.00316152 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `06-1` | 0.99999095 | 0.00001813 | 0.99999094 | 0.00425774 | 0.00347937 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `06-2` | 0.99999393 | 0.00001273 | 0.99999379 | 0.00356743 | 0.00316994 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `07-1` | 0.99999621 | 0.00000767 | 0.99999621 | 0.00276952 | 0.00307762 | No |
| `bfp4/` | S5 fourth action decode and Euler update | `07-2` | 0.99999458 | 0.00001009 | 0.99999503 | 0.00317675 | 0.00306464 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `00-1` | 0.99999791 | 0.00000421 | 0.99999790 | 0.00205126 | 0.00292449 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `00-2` | 0.99999753 | 0.00000462 | 0.99999774 | 0.00214925 | 0.00299016 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `01-1` | 0.99997777 | 0.00004511 | 0.99997767 | 0.00671609 | 0.00313329 | Yes |
| `bfp8/` | S5 fourth action decode and Euler update | `01-2` | 0.99999775 | 0.00000449 | 0.99999776 | 0.00211992 | 0.00298458 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `02-1` | 0.99999599 | 0.00000803 | 0.99999601 | 0.00283291 | 0.00296332 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `02-2` | 0.99999568 | 0.00000891 | 0.99999573 | 0.00298552 | 0.00342578 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `03-1` | 0.99981693 | 0.00036767 | 0.99981748 | 0.01917465 | 0.36935151 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `03-2` | 0.99999710 | 0.00000600 | 0.99999700 | 0.00244852 | 0.00331624 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `04-1` | 0.99999580 | 0.00000863 | 0.99999580 | 0.00293783 | 0.00338020 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `04-2` | 0.99999681 | 0.00000653 | 0.99999678 | 0.00255626 | 0.00309635 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `05-1` | 0.99999648 | 0.00000719 | 0.99999647 | 0.00268100 | 0.00334129 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `05-2` | 0.99999711 | 0.00000598 | 0.99999704 | 0.00244493 | 0.00316152 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `06-1` | 0.99999645 | 0.00000726 | 0.99999638 | 0.00269415 | 0.00347937 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `06-2` | 0.99999708 | 0.00000610 | 0.99999697 | 0.00246988 | 0.00316994 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `07-1` | 0.99999763 | 0.00000479 | 0.99999761 | 0.00218831 | 0.00307762 | No |
| `bfp8/` | S5 fourth action decode and Euler update | `07-2` | 0.99999784 | 0.00000414 | 0.99999802 | 0.00203378 | 0.00306464 | No |
| `bfp4/` | S6 inverse joint normalization | `00-1` | 0.99999929 | 0.00000142 | 0.99999929 | 0.00119151 | 0.00163871 | No |
| `bfp4/` | S6 inverse joint normalization | `00-2` | 0.99999899 | 0.00000181 | 0.99999911 | 0.00134401 | 0.00132990 | No |
| `bfp4/` | S6 inverse joint normalization | `01-1` | 0.99999892 | 0.00000226 | 0.99999888 | 0.00150333 | 0.00166910 | No |
| `bfp4/` | S6 inverse joint normalization | `01-2` | 0.99999927 | 0.00000144 | 0.99999928 | 0.00119805 | 0.00138778 | No |
| `bfp4/` | S6 inverse joint normalization | `02-1` | 0.99999428 | 0.00001167 | 0.99999417 | 0.00341577 | 0.00178181 | Yes |
| `bfp4/` | S6 inverse joint normalization | `02-2` | 0.99999771 | 0.00000445 | 0.99999788 | 0.00210890 | 0.00175440 | No |
| `bfp4/` | S6 inverse joint normalization | `03-1` | 0.99996907 | 0.00006168 | 0.99996963 | 0.00785340 | 0.33098021 | No |
| `bfp4/` | S6 inverse joint normalization | `03-2` | 0.99999680 | 0.00000672 | 0.99999664 | 0.00259279 | 0.00173814 | No |
| `bfp4/` | S6 inverse joint normalization | `04-1` | 0.99999088 | 0.00001790 | 0.99999114 | 0.00423105 | 0.00215522 | Yes |
| `bfp4/` | S6 inverse joint normalization | `04-2` | 0.99999806 | 0.00000388 | 0.99999807 | 0.00197017 | 0.00183371 | No |
| `bfp4/` | S6 inverse joint normalization | `05-1` | 0.99999748 | 0.00000510 | 0.99999745 | 0.00225901 | 0.00179097 | No |
| `bfp4/` | S6 inverse joint normalization | `05-2` | 0.99999854 | 0.00000298 | 0.99999852 | 0.00172596 | 0.00168990 | No |
| `bfp4/` | S6 inverse joint normalization | `06-1` | 0.99999808 | 0.00000387 | 0.99999809 | 0.00196784 | 0.00183219 | No |
| `bfp4/` | S6 inverse joint normalization | `06-2` | 0.99999846 | 0.00000315 | 0.99999843 | 0.00177442 | 0.00168584 | No |
| `bfp4/` | S6 inverse joint normalization | `07-1` | 0.99999897 | 0.00000206 | 0.99999897 | 0.00143585 | 0.00152048 | No |
| `bfp4/` | S6 inverse joint normalization | `07-2` | 0.99999867 | 0.00000251 | 0.99999883 | 0.00158317 | 0.00172875 | No |
| `bfp8/` | S6 inverse joint normalization | `00-1` | 0.99999962 | 0.00000076 | 0.99999962 | 0.00087227 | 0.00163871 | No |
| `bfp8/` | S6 inverse joint normalization | `00-2` | 0.99999952 | 0.00000086 | 0.99999958 | 0.00092544 | 0.00132990 | No |
| `bfp8/` | S6 inverse joint normalization | `01-1` | 0.99998723 | 0.00002620 | 0.99998709 | 0.00511891 | 0.00166910 | Yes |
| `bfp8/` | S6 inverse joint normalization | `01-2` | 0.99999957 | 0.00000085 | 0.99999957 | 0.00092369 | 0.00138778 | No |
| `bfp8/` | S6 inverse joint normalization | `02-1` | 0.99999909 | 0.00000189 | 0.99999906 | 0.00137346 | 0.00178181 | No |
| `bfp8/` | S6 inverse joint normalization | `02-2` | 0.99999880 | 0.00000225 | 0.99999889 | 0.00150040 | 0.00175440 | No |
| `bfp8/` | S6 inverse joint normalization | `03-1` | 0.99985740 | 0.00028362 | 0.99985927 | 0.01684103 | 0.33098021 | No |
| `bfp8/` | S6 inverse joint normalization | `03-2` | 0.99999933 | 0.00000142 | 0.99999929 | 0.00119060 | 0.00173814 | No |
| `bfp8/` | S6 inverse joint normalization | `04-1` | 0.99999902 | 0.00000191 | 0.99999905 | 0.00138286 | 0.00215522 | No |
| `bfp8/` | S6 inverse joint normalization | `04-2` | 0.99999931 | 0.00000141 | 0.99999930 | 0.00118857 | 0.00183371 | No |
| `bfp8/` | S6 inverse joint normalization | `05-1` | 0.99999923 | 0.00000155 | 0.99999923 | 0.00124504 | 0.00179097 | No |
| `bfp8/` | S6 inverse joint normalization | `05-2` | 0.99999932 | 0.00000145 | 0.99999928 | 0.00120509 | 0.00168990 | No |
| `bfp8/` | S6 inverse joint normalization | `06-1` | 0.99999928 | 0.00000154 | 0.99999923 | 0.00124151 | 0.00183219 | No |
| `bfp8/` | S6 inverse joint normalization | `06-2` | 0.99999939 | 0.00000130 | 0.99999935 | 0.00113964 | 0.00168584 | No |
| `bfp8/` | S6 inverse joint normalization | `07-1` | 0.99999943 | 0.00000114 | 0.99999943 | 0.00106976 | 0.00152048 | No |
| `bfp8/` | S6 inverse joint normalization | `07-2` | 0.99999952 | 0.00000089 | 0.99999957 | 0.00094365 | 0.00172875 | No |
| `bfp4/` | S6 from the simulated fourth update | `00-1` | 0.99999912 | 0.00000177 | 0.99999912 | 0.00132926 | 0.00163871 | No |
| `bfp4/` | S6 from the simulated fourth update | `00-2` | 0.99999882 | 0.00000209 | 0.99999896 | 0.00144575 | 0.00132990 | No |
| `bfp4/` | S6 from the simulated fourth update | `01-1` | 0.99999863 | 0.00000284 | 0.99999859 | 0.00168499 | 0.00166910 | No |
| `bfp4/` | S6 from the simulated fourth update | `01-2` | 0.99999911 | 0.00000175 | 0.99999912 | 0.00132445 | 0.00138778 | No |
| `bfp4/` | S6 from the simulated fourth update | `02-1` | 0.99999383 | 0.00001255 | 0.99999373 | 0.00354205 | 0.00178181 | Yes |
| `bfp4/` | S6 from the simulated fourth update | `02-2` | 0.99999743 | 0.00000494 | 0.99999763 | 0.00222190 | 0.00175440 | No |
| `bfp4/` | S6 from the simulated fourth update | `03-1` | 0.99996853 | 0.00006272 | 0.99996909 | 0.00791944 | 0.33098021 | No |
| `bfp4/` | S6 from the simulated fourth update | `03-2` | 0.99999647 | 0.00000745 | 0.99999628 | 0.00273004 | 0.00173814 | Yes |
| `bfp4/` | S6 from the simulated fourth update | `04-1` | 0.99999041 | 0.00001882 | 0.99999068 | 0.00433830 | 0.00215522 | Yes |
| `bfp4/` | S6 from the simulated fourth update | `04-2` | 0.99999768 | 0.00000464 | 0.99999768 | 0.00215448 | 0.00183371 | No |
| `bfp4/` | S6 from the simulated fourth update | `05-1` | 0.99999699 | 0.00000609 | 0.99999696 | 0.00246713 | 0.00179097 | No |
| `bfp4/` | S6 from the simulated fourth update | `05-2` | 0.99999820 | 0.00000366 | 0.99999817 | 0.00191191 | 0.00168990 | No |
| `bfp4/` | S6 from the simulated fourth update | `06-1` | 0.99999758 | 0.00000489 | 0.99999758 | 0.00221086 | 0.00183219 | No |
| `bfp4/` | S6 from the simulated fourth update | `06-2` | 0.99999828 | 0.00000353 | 0.99999824 | 0.00187985 | 0.00168584 | No |
| `bfp4/` | S6 from the simulated fourth update | `07-1` | 0.99999887 | 0.00000226 | 0.99999887 | 0.00150440 | 0.00152048 | No |
| `bfp4/` | S6 from the simulated fourth update | `07-2` | 0.99999841 | 0.00000292 | 0.99999859 | 0.00170845 | 0.00172875 | No |
| `bfp8/` | S6 from the simulated fourth update | `00-1` | 0.99999944 | 0.00000113 | 0.99999944 | 0.00106262 | 0.00163871 | No |
| `bfp8/` | S6 from the simulated fourth update | `00-2` | 0.99999931 | 0.00000121 | 0.99999940 | 0.00110038 | 0.00132990 | No |
| `bfp8/` | S6 from the simulated fourth update | `01-1` | 0.99998760 | 0.00002545 | 0.99998747 | 0.00504484 | 0.00166910 | Yes |
| `bfp8/` | S6 from the simulated fourth update | `01-2` | 0.99999934 | 0.00000131 | 0.99999935 | 0.00114623 | 0.00138778 | No |
| `bfp8/` | S6 from the simulated fourth update | `02-1` | 0.99999865 | 0.00000275 | 0.99999863 | 0.00165936 | 0.00178181 | No |
| `bfp8/` | S6 from the simulated fourth update | `02-2` | 0.99999850 | 0.00000281 | 0.99999861 | 0.00167495 | 0.00175440 | No |
| `bfp8/` | S6 from the simulated fourth update | `03-1` | 0.99985956 | 0.00027955 | 0.99986138 | 0.01671960 | 0.33098021 | No |
| `bfp8/` | S6 from the simulated fourth update | `03-2` | 0.99999892 | 0.00000226 | 0.99999887 | 0.00150464 | 0.00173814 | No |
| `bfp8/` | S6 from the simulated fourth update | `04-1` | 0.99999869 | 0.00000256 | 0.99999873 | 0.00160002 | 0.00215522 | No |
| `bfp8/` | S6 from the simulated fourth update | `04-2` | 0.99999893 | 0.00000217 | 0.99999892 | 0.00147302 | 0.00183371 | No |
| `bfp8/` | S6 from the simulated fourth update | `05-1` | 0.99999873 | 0.00000253 | 0.99999874 | 0.00159034 | 0.00179097 | No |
| `bfp8/` | S6 from the simulated fourth update | `05-2` | 0.99999896 | 0.00000214 | 0.99999893 | 0.00146404 | 0.00168990 | No |
| `bfp8/` | S6 from the simulated fourth update | `06-1` | 0.99999877 | 0.00000255 | 0.99999873 | 0.00159665 | 0.00183219 | No |
| `bfp8/` | S6 from the simulated fourth update | `06-2` | 0.99999909 | 0.00000193 | 0.99999904 | 0.00138908 | 0.00168584 | No |
| `bfp8/` | S6 from the simulated fourth update | `07-1` | 0.99999931 | 0.00000140 | 0.99999930 | 0.00118521 | 0.00152048 | No |
| `bfp8/` | S6 from the simulated fourth update | `07-2` | 0.99999924 | 0.00000136 | 0.99999933 | 0.00116704 | 0.00172875 | No |

</details>

Both state projections completed on all 16 cases per folder. The `bfp8/` promotion of `action_model.state_encoder.layer1.W` produced maximum nRMSEs of 0.00316924 at the first projection and 0.00518700 at the second. Neither output had a floor flag. The `bfp4/` folder uses BFP8 at that first projection and reached 0.01069051 and 0.00720510, with 16 flags at each output.

On `03-1` the two terminal MSAT single-stream blocks in step four stayed under the floor diagnostic for both formats. The independent fourth action decode and Euler update produced S5 on all 16 cases for both formats. The S6 inverse-normalization window also finished all 16 cases per format, beginning directly at the emulated S5 output. All 32 inverse-only chunks met the three numerical limits. BFP8 had one S5 and one S6 floor flag, both on `01-1`. BFP4 had two at each boundary, on `02-1` and `04-1`.

A separate window passed the simulator's fourth action decode and Euler update directly into inverse normalization, starting from saved GPU action state and MSAT features. Every resulting chunk passed on its own case. BFP8 had maximum nMSE 0.00027955, minimum cosine 0.99986138 and maximum nRMSE 0.01671960. BFP4 had 0.00006272, 0.99996909 and 0.00791944 respectively. The table labels these rows “S6 from the simulated fourth update.”

The complete S1-to-S6 action gate for both folders comes from GPU emulation. The simulator table counts finite, correctly shaped outputs from the listed operators and cases. A window starting at a GPU residual measures only the operations after that boundary.

The Blackhole simulator runs invoke `scripts/rldx_sim.py` with `--export`, `--processor`, `--cases`, `--inputs`, `--reference`, `--floor`, `--start-case`, `--end-case` (including the `.safetensors` suffix) and a separate `--metrics` output file for each window, using `--motion` for cases `00-2.safetensors` through `07-2.safetensors` and `--blocks FIRST LAST` for two-block vision windows.

The later windows run the same CLI with the captured inputs and comparison targets below. Each invocation selects the corresponding export and emulation residuals. The reference and BF16 floor targets always come from the original weights.

| Window option | Input residuals | Reference and floor targets | Output |
| --- | --- | --- | --- |
| `--blocks FIRST LAST` after motion | Captured `bfp8` later-stage residuals | Captured later-stage reference and floor | Each raw vision block residual |
| `--merger 16`, `24` or `26` | Captured `bfp8` later-stage residuals | Full replay reference and floor | Second DeepStack, third DeepStack or final visual features |
| `--decoder FIRST` | Captured per-variant later-stage residuals | Captured later-stage reference and floor | Next layer input, or S4 cognition after layers 16 and 17 |
| `--state-encoder` | Captured per-variant state-encoder inputs | Captured state-encoder reference and floor | First state projection before ReLU and second state projection |
| `--msat-tail` | Captured per-variant fourth-step MSAT inputs | Captured MSAT reference and floor | Single-stream blocks 6 and 7 of the fourth Euler step |
| `--action-tail` | Captured per-variant fourth-step flow inputs | Full replay reference and floor | S5 after the two action decoder projections and fourth Euler update |
| `--inverse` | Captured per-variant emulated S5 outputs | Full replay reference and floor | S6 after inverse joint normalization of the emulated S5 chunk |
| `--action-chunk-tail` | Captured per-variant fourth-step flow inputs | Full replay reference and floor | S6 after the two action projections, fourth Euler update and inverse normalization in one simulator run |

The first Blackhole run stopped at the planned handoff after block 7 (exit 143) after 4,101 seconds; the next set 01 window had just opened and produced no measurements. The second run for the later S3 and action windows received the remaining 6,699-second budget and ended at the time limit (exit 124) after 6,691 seconds. Together the two runs used **2 h 59 min 52 s** of simulator time and recorded 207 case outputs, with 46 floor flags. The final window (vision block 9 on `03-1`) had no completed outputs when the time limit expired.

### Blackhole coverage at the time limit

| Stage | Completed on Blackhole | Remaining simulator coverage |
| --- | --- | --- |
| S1 | Blocks 0-1 and 8 on all 16 cases. Blocks 2-7 on `00-1` and `00-2`. | Blocks 2-7 on the other 14 cases and uninterrupted S1 on every case. |
| S2 | Motion on all 16 cases. The earlier `00-1` run included block 9. The 15 new motion runs began at the packed GPU output of block 9. | A continuous observation-to-motion replay across all 16. |
| S3 | Raw vision blocks 10-13, 16-17, 24-26 on `03-1`. The first DeepStack merger ran on all 16 cases in the earlier allocation. The other two DeepStack mergers and the final merger ran on `03-1`. | Block 9 outside the earlier `00-1` run, post-motion blocks 14-15 and 18-23 on `03-1`, later vision and mergers on the other cases, and a continuous S3 run. |
| S4 | Layers 4-5 with compression and layers 16-17 with final cognition on `03-1`, for both packed decoders. | Layers 0-3 and 6-15, the other 15 cases, and the full decoder in one run. |
| S5 | Both state projections and the final action decode and Euler update on all 16 cases for both formats. Both formats also ran single-stream blocks 6-7 of the fourth MSAT step on `03-1`. | State normalization, action and time embeddings, the rest of MSAT, and all four Euler steps in sequence. |
| S6 | All 16 cases in each format from saved emulated S5. Another 16 per format passed from the simulated fourth update. | Full observation-to-action simulator gate for both folders. |

The shared vision, motion and merger weights were exercised with `bfp8/`. Each decoder and action window used the named export and its own saved GPU input.

## Reproduce the selected exports

Both selected folders (`bfp8/` and `bfp4/`) use the external pinned processor from `RLWRLD/RLDX-1-VLM` (`2c0960dfa27647c7f211ead942bec947ab10940a`). To recreate calibration inputs separately, run `scripts/rldx_cases.py DIRECTORY --episode N` for each of episodes 995 through 998 and pass those four directories to `--cases`.

With `tensix-runner`, `tensix-bfp-gptq` and the pinned upstream `RLDX-1` dependencies available in the Python environment:

1. Calibrate the decoder projections from `tensix-runner` using `scripts/rldx_calibrate.py` with `--damp 0.01 --damp-override mlp.down_proj 0.001` on the extracted calibration episodes 995-998.
2. Export both variants from `tensix-bfp-gptq` using `python -m tensix_bfp.export --config configs/rldx-1.1-ft-gr1.toml --no-tf32 --variant <bfp8|bfp4>`, passing `--calibrated-decoder` for `bfp4`.
3. Verify each export on the host with `tools/verify_grid.py` and `python -m tensix_runner check <export> --host`.
4. Replay all 16 fixed cases with `scripts/rldx_reference.py emulate` against the FP32 reference and BF16 floor.

`scripts/rldx_precision.py` takes the replay directories and a JSON `--plan` to evaluate the class ladders, matrix-format maps and exhaustive bfp8 cost check. Diagnostics can stop at the first failing case. A winning recipe always completes all 16. Independent NumPy comparisons confirmed the final action chunks and all ten stage comparisons for both exports.

| Verification on the pinned stack | Result |
| --- | --- |
| Exporter and runner host grid checks | Each reported `315 matrices checked, 0 off the grid` for bfp8 and `316 matrices checked, 0 off the grid` for bfp4 |
| All 734 stored tensors per folder | bfp8 had 419 exact BF16 source tensors and 315 exact RTN tile payloads. bfp4 had 418 exact BF16 source tensors, 190 exact RTN tile payloads and 126 exact calibrated tile payloads. |
| `rldx_reference.py emulate` | bfp8 maximum nRMSE 0.01684103 and bfp4 0.00785340, both `pass=True`, exit 0. Each folder reproduced every screening metric on every stage and case. |
| Host `pytest -q -p no:cacheprovider -m "not device and not export"` | Runner 898 passed, 14 skipped, 87 deselected, one existing Transformers deprecation warning. Exporter 273 passed, 10 skipped. |
| Ruff 0.17.4 `check .` and `format --check .` | Both passed. Runner 103 files formatted, exporter 34. |

The host suites ran against each repository in its respective test environment, and the checks on the final exporter source ran again after the last edit.

## Export MD5 checksums

All 12 files in each selected folder

| Relative file | bfp8 bytes | bfp8 MD5 | bfp4 bytes | bfp4 MD5 |
| --- | ---: | --- | ---: | --- |
| `LICENSE.md` | 5,919 | `163f4655c8400f2a0d5b845097144881` | 5,919 | `163f4655c8400f2a0d5b845097144881` |
| `NOTICE` | 847 | `05f5511d40354b87d6530d4a1d0e72c6` | 847 | `05f5511d40354b87d6530d4a1d0e72c6` |
| `config.json` | 2,743 | `5b670c692584f8b8e0bb12af97f9340e` | 2,743 | `5b670c692584f8b8e0bb12af97f9340e` |
| `model-00001-of-00003.safetensors` | 3,206,638,104 | `13fe53cf9d255d82bf4624cdbd5e65bb` | 2,581,686,760 | `752cbe946de69081ab315f8115b82431` |
| `model-00002-of-00003.safetensors` | 2,362,146,984 | `46b6077936ccd571e9c04b652402d744` | 1,250,656,280 | `0a5d06626a40c31af40d833ba15266e0` |
| `model-00003-of-00003.safetensors` | 1,411,562,640 | `cde27e0e9c26c4f4335dfbf7e1d75aaf` | 1,411,071,128 | `a12a868f01ccf1110d5b479a39a6ecd2` |
| `model.safetensors.index.json` | 76,163 | `b71bdbfd69e528a675f20a2fed87236f` | 76,163 | `8af61341a7346a5004b0b2c8145cd092` |
| `processor/embodiment_id.json` | 116 | `a45550132a356489ccd6a205acca0b53` | 116 | `a45550132a356489ccd6a205acca0b53` |
| `processor/processor_config.json` | 9,201 | `cc4c56236a3a63d0745a6b7708f5b1f2` | 9,201 | `cc4c56236a3a63d0745a6b7708f5b1f2` |
| `processor/statistics.json` | 72,283 | `6cf7e8d8a70ffdbba7360d8aa320369a` | 72,283 | `6cf7e8d8a70ffdbba7360d8aa320369a` |
| `quant4.json` | 57,509 | `409ac2defdd742a22d4de83b2d271268` | 69,943 | `cfa1abf97dd35f9365d0c7e6649962bf` |
| `tensix_pack.json` | 115,606 | `dd2f6b6eea470e46327bc8ca88ab3a9b` | 115,905 | `c9f7b6b870c6146d56372af41447d493` |

Each calibration records its recipe, tile manifest and tensor index. The selected export contains all 126 calibrated decoder payloads, and every file size and MD5 checksum above matched the exported folders.

## Changed files

The release model card includes the public README body and both referenced figures from the pinned weights repository. The body between the verbatim markers has SHA-256 `96d85e3d75e6a025200d30bca46f320d12cf242e135a0a60b6bd37f542159bc7`. The model license and NOTICE match the upstream bytes at the root and in both format folders. Each format folder also contains its seven canonical JSON files, Git LFS attributes, a format README, the four standalone Python tools with their license and notice, and its three weight shards. [Published sibling layout](https://huggingface.co/Xylolabs/Qwen3-4B-Tenstorrent-Tensix/tree/895702ed1a4d31ee2985fc4264f0c0aa71aaad8f/bfp8)

The processor example reproduced the canonical tokenizer hash, and the release tools matched the exporter sources byte for byte. The public-source ten-token comparison and the 16 prompt-token comparisons are in `card/TOKEN-COMPARISON.md`.

The simulator suite adds `scripts/rldx_window_inputs.py` and independent windows for vision, motion, mergers, decoder pairs, the embodiment state encoder, MSAT, the last Euler update and inverse normalization to `scripts/rldx_sim.py`. The shape checks accept per-case decoder lengths and intermediate vision and flow residuals. The full runner and the windows share decoder, MSAT and action operations. The exporter's `tools/pack_tensix.py` decodes GR-1 tile records before its ttnn round trip. Host tests cover the motion boundary, layer 4 compression, the Euler mask, inverse joint bounds and the matrices passed to ttnn. On the pinned stack, the runner host suite finished with 898 passed, 14 skipped and 87 deselected. The exporter host suite finished with 273 passed and 10 skipped. Both repositories passed Ruff 0.17.4 lint and format checks. Both shipped grid checkers found zero off-grid matrices. All 24 selected export file sizes and MD5s matched the table above.

| Repository | Summary of changes |
| --- | --- |
| `tensix-bfp-gptq` | `configs/rldx-1.1-ft-gr1.toml` records the selected formats and decoder damping. `tensix_bfp/export.py` and `tensix_bfp/rldx.py` apply the recipe, store promoted BF16 weights in source orientation and verify calibrated decoder tiles. `tools/verify_grid.py` checks raw BF16 storage and the decoder-only bfloat4_b restriction. `tests/test_export_tiny.py` exercises both release recipes and rejects incompatible calibration. |
| `tensix-runner` | `scripts/rldx_cases.py` extracts separate calibration episodes. `scripts/rldx_reference.py` shares its capture hooks with the new `scripts/rldx_precision.py` and `scripts/rldx_calibrate.py`. These screen weight choices and calibrate projection inputs on disjoint episodes. `tensix_runner/models/rldx_io.py` and `rldx.py` load declared matrix formats on the host and device. `tests/test_rldx.py` covers the promoted matrix orientation, the dtype passed to the projection and exclusion of episode 999. This report records the packed replays. |

<details>
<summary>Historical validation of the original all-RTN exports, including source revisions and Blackhole logs</summary>

The results, folder names and checksums below describe the preceding baseline. The selected exports are documented above.

**Both original all-RTN exports failed the action gate.** On the 16 fixed cases in GPU emulation, `bfp8/` passed 15 and `bfp4/` passed 11. Every reference, BF16 floor and export replay produced finite outputs of the expected shapes through S6. The worst errors were 0.22590067 nRMSE on `03-1` for bfp8 and 0.23966523 on `03-2` for bfp4. The block 24 DeepStack feature carries a measurable quantization error. Replacing just that feature with the reference value left every failing chunk above threshold.

Licensed under the RLWRLD Model License v2.0. The policy weights were quantized to the two Tensix formats below. The full license and unchanged NOTICE ship in each folder. [Upstream license](https://huggingface.co/RLWRLD/RLDX-1.1-FT-GR1/blob/f239edbf3330573660af136295a5476c0db6df6c/LICENSE.md)

## Inputs and format decisions

| Source | Revision and use |
| --- | --- |
| [GR-1 policy](https://huggingface.co/RLWRLD/RLDX-1.1-FT-GR1/tree/f239edbf3330573660af136295a5476c0db6df6c) | `f239edbf3330573660af136295a5476c0db6df6c` · weights, model config, embodiment layout, statistics and license |
| [RLDX-1 v1.1.0](https://github.com/RLWRLD/RLDX-1/tree/021f77618318b96eab3a7de2665a2e7813a1dfca) | `021f77618318b96eab3a7de2665a2e7813a1dfca` · Apache-2.0 · policy, input planner, vision tower, action flow and inverse normalization |
| [RLDX-1-VLM backbone assets](https://huggingface.co/RLWRLD/RLDX-1-VLM/tree/2c0960dfa27647c7f211ead942bec947ab10940a) | `2c0960dfa27647c7f211ead942bec947ab10940a` · tokenizer, template, backbone and image processor configuration. The GR-1 checkpoint supplies all weights. |
| [NVIDIA GR-1 episodes](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/tree/ea7ac0b68f87da62f1e726771bba0fe74300802f) | `ea7ac0b68f87da62f1e726771bba0fe74300802f` · CC BY 4.0 · four original 256 × 256 RGB frames, 29 state values and the recorded instruction for each case |

The eight `gr1_arms_waist` sets in lexical order, with their frame anchors, are CanToDrawer (85, 170), CupToDrawer (74, 149), CuttingboardToBasket (75, 150), CuttingboardToCardboardBox (64, 129), CuttingboardToPan (64, 128), CuttingboardToPot (63, 126), CuttingboardToTieredBasket (77, 154) and PlaceBottleToCabinet (125, 250). For episode 999 of each set, the anchors are the integer parts of one third and two thirds of the row count. Each observation stores frames at offsets −6, −4, −2 and 0, the joint groups in checkpoint order and its own float32 noise draw of shape 1 × 40 × 64. The independent seeds are 99901 through 99916. In the extracted cases directory, `sha256sum -- ??-[12].safetensors | sha256sum` returned `04008b7c4dcd814aceea3bead4668c8d7eea99d56bd1da62e23bee303839fde4`.

`bfp8` packs all 316 matrices as bfloat8_b. `bfp4` packs the 126 projections in the 18 decoder layers as bfloat4_b and the other 190 matrices as bfloat8_b. Both use round to nearest with the public tile codec. Convolution kernels are flattened with output channels first. The embodiment matrices are transposed from the source's [embodiment, in, out] to [embodiment, out, in] before packing. Partial tiles have zero padding and retain their logical shapes. Token and cognition embeddings, position tables, norms and biases retain their BF16 values. The unused LM head is omitted.

The pinned upstream implementation executes zero-based vision block 9 **before** its motion residual. To preserve its behavior, S1 captures the end of block 8, S2 captures the post-motion residual before block 10, and S3 captures the mergers and subsequent vision blocks. The DeepStack taps are blocks 8, 16 and 24. Decoder compression starts at layer 4.

Motion repeats the nearest frame at the two temporal boundaries and zero-fills spatial neighbors outside the image. The checkpoint requests lowercase, punctuation-stripped instructions. All five GR-1 action groups declare absolute joints, so S6 clips the normalized output to [−1, 1] and maps it back to each joint's 1st and 99th percentiles.

## Results

| Platform and coverage | bfp8 | bfp4 |
| --- | --- | --- |
| Exporter host, all packed matrices | 316 matrices, 0 off grid | 316 matrices, 0 off grid |
| Runner host, all packed matrices | 316 matrices, 0 off grid | 316 matrices, 0 off grid |
| Decoded tensors against the original checkpoint | All 734 matched | All 734 matched |
| GPU emulation, initial two vision blocks | 16/16 finite | 16/16 finite |
| GPU emulation, S1-S3 and DeepStack | 16/16 finite at every output | 16/16 finite at every output |
| Canonical reference and BF16-compute floor, S1-S6 | 16/16 finite, same reference and floor for both folders | 16/16 finite |
| GPU emulation, S6 action gate | **Fail, 15/16** | **Fail, 11/16** |
| Blackhole ttsim, S1 blocks 0-1 | 16/16 finite, minimum PCC 0.99992050, maximum normalized RMSE 0.01263332 | Same 363 vision tensors as bfp8. Only bfp8 ran on ttsim. |
| Blackhole ttsim, S1 block 8 from the emulated block 7 residual | 16/16 finite, minimum PCC 0.99992228, maximum nRMSE 0.01246048 | GPU emulation only |
| Blackhole ttsim, first DeepStack merger | 16/16 finite, minimum PCC 0.99989752, maximum nRMSE 0.01445759 | GPU emulation only |
| Blackhole ttsim, S2 after block 9 and motion | 1/16 finite (`00-1`), PCC 0.99991241, nRMSE 0.01343871 | GPU emulation only |

For the vision diagnostic, each image is a separate temporal patch with both slices identical. The transform is `(RGB / 255 − 0.5) / 0.5` on all three channels. The pinned upstream vision graph evaluates the original BF16 weights in float32 with scaled dot-product attention. TF32 is disabled for CUDA matrix multiplication and cuDNN. Another upstream run computes in BF16. Each export is decoded from its own packed tiles and evaluated in float32. The independent folder runs returned identical vision metrics. A byte-for-byte comparison of all 363 stored vision, motion and merger tensors also matched across the two folders.

The probe uses 27 vision blocks, 16 heads, 16 × 16 spatial patches, two temporal slices and 2 × 2 spatial merging. The checkpoint supplies width 1152, MLP width 4304, 2304 learned position rows and merger output width 4096. The activation is Qwen3-VL's tanh GELU.

| GPU vision output, across 16 cases | Minimum PCC | Maximum normalized RMSE | Maximum BF16-floor normalized RMSE | Cases above 1.5 × their floor |
| --- | ---: | ---: | ---: | ---: |
| S1, block 1 | 0.99994602 | 0.01038974 | 0.00841239 | 0 |
| S1, block 8 | 0.99992675 | 0.01209670 | 0.01207964 | 0 |
| S2, after motion | 0.99991233 | 0.01328668 | 0.01412394 | 0 |
| S3, DeepStack block 8 | 0.99990716 | 0.01386676 | 0.01049994 | 0 |
| S3, DeepStack block 16 | 0.99987733 | 0.01573230 | 0.01558186 | 0 |
| S3, DeepStack block 24 | 0.99956699 | 0.02958279 | 0.02247568 | 14 |
| S3, final merger | 0.99966727 | 0.02579603 | 0.02456782 | 0 |

Each floor flag compares the same stage and case. The two maxima in a row can come from different cases. The canonical processor replay reproduced all seven vision diagnostics above.

### Action gate in GPU emulation

All sixteen 40 × 29 S6 chunks must satisfy normalized MSE ≤ 0.001, cosine ≥ 0.995 and normalized RMSE ≤ 0.05 individually. Normalized MSE divides squared error energy by the reference chunk's squared norm. Its square root is nRMSE. Each failure below crossed all three thresholds.

| Export | Cases passing | Max normalized MSE | Min cosine | Max nRMSE | Median nRMSE | Failing cases |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `bfp8/` | 15/16 | 0.05103111 | 0.97448886 | 0.22590067 | 0.00118217 | 03-1 |
| `bfp4/` | 11/16 | 0.05743942 | 0.97129280 | 0.23966523 | 0.00500635 | 02-1, 03-2, 04-1, 05-2, 06-2 |

Independent folder replays reproduced both per-case metric files byte for byte. NumPy recomputed all three gate metrics from the 32 saved action chunks and their FP32 references. The maximum raw mean squared errors, before dividing by reference energy, were 0.05643475 for bfp8 and 0.06226479 for bfp4. On the six failing folder/case pairs, 99.65-99.92% of squared S6 error was in the six right-hand joints.

Each failure shifts a right-hand transition by one action step. A single row accounts for at least 99.64% of the squared chunk error in every failure. For bfp8 case `03-1`, zero-based joint 24 at step 13 was −2.858 in the reference and +2.864 in the export. Both were −3 at step 12 and +3 at step 14. The same joint had the largest error on the five bfp4 failures at steps 28, 20, 8, 28 and 26, respectively, in the failing-case order above.

An independent FP32 host check applied the runner's S6 inverse normalization to each saved upstream S5 tensor using each export's statistics. Across all 16 references, the largest absolute discrepancy from upstream S6 was 2.98 × 10⁻⁷ and the maximum nRMSE was 5.55 × 10⁻⁸. For the BF16 floors those maxima were 2.38 × 10⁻⁷ and 4.57 × 10⁻⁸.

| Set, episode 999 | bfp8 nRMSE, first / second anchor | bfp4 nRMSE, first / second anchor |
| --- | ---: | ---: |
| 00 · CanToDrawer | 0.00089068 / 0.00089533 | 0.00392370 / 0.00171662 |
| 01 · CupToDrawer | 0.00428086 / 0.00092378 | 0.00273810 / 0.00217976 |
| 02 · CuttingboardToBasket | 0.00131737 / 0.00143459 | **0.23683873** / 0.00552244 |
| 03 · CuttingboardToCardboardBox | **0.22590067** / 0.00115858 | 0.00997552 / **0.23966523** |
| 04 · CuttingboardToPan | 0.00134442 / 0.00120576 | **0.23799277** / 0.00310223 |
| 05 · CuttingboardToPot | 0.00123626 / 0.00112597 | 0.00449025 / **0.22989178** |
| 06 · CuttingboardToTieredBasket | 0.00126189 / 0.00113468 | 0.00276478 / **0.23182773** |
| 07 · PlaceBottleToCabinet | 0.00105094 / 0.00091070 | 0.00439163 / 0.00787924 |

| Output | BF16 floor max nRMSE | bfp8 min PCC / max nRMSE | bfp8 floor flags | bfp4 min PCC / max nRMSE | bfp4 floor flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| S4 · 64 × 4096 cognition features | 0.00424033 | 0.99998249 / 0.00593243 | 1/16 | 0.99740826 / 0.07197917 | 16/16 |
| S5 · 40 × 64 normalized Euler output | 0.36935151 | 0.96816301 / 0.25176497 | 1/16 | 0.96689389 / 0.25586090 | 13/16 |
| S6 · 40 × 29 decoded joints | 0.33098021 | 0.97406996 / 0.22590067 | 1/16 | 0.97033036 / 0.23966523 | 14/16 |

Case `03-1` accounts for both large action-stage floor maxima. With the original weights, changing computation to BF16 moved S4 by 0.0032988 nRMSE, S5 by 0.3693515 and S6 by 0.3309802. The right-hand joints accounted for 99.91% of the squared S6 difference. Thus bfp8 fails the absolute action gate on this case even though it stays below its BF16 floor.

A fresh FP32 load of the original policy reproduced every element of all ten saved outputs on all 16 cases. Keeping those exact S4 features and loading only the export's bfp8 action-model weights gave S6 nRMSE 0.11219817 on `03-1`, with 99.82% of the squared error in the right hand. The largest S6 nRMSE on the other 15 cases in that control was 0.00135102. Action-model rounding alone suffices to fail `03-1`. Across the full exports, 608 stored tensors matched exactly, including all 363 vision and 170 action-model tensors. Only the 126 decoder projections differed. The five bfp4 failures all pass with the bfp8 decoder.

### DeepStack block 24

The block 24 flag is a real feature error. Across both folders its median nRMSE was 0.02811829, versus a median BF16 floor of 0.01758293. The paired error-to-floor ratio ranged from 1.30349 to 1.70191 with a median of 1.61646. Fourteen cases exceeded 1.5.

On the same emulated block 24 inputs, using the original merger weights left a median feature error of 0.02563317. Changing those weights back to the export values moved the merger output by a median 0.01145225 relative to the reference feature norm. These are vector differences and their norms do not add. Most of the feature error was already present with the original merger.

A second replay replaced the entire third DeepStack feature at the decoder input with its exact same-case reference tensor. The two other DeepStack features and the final vision merger stayed bit-identical to the ordinary export run. The table measures the difference between ordinary and restored outputs, divided by the corresponding reference norm.

| Effect of restoring block 24 | bfp8 | bfp4 |
| --- | ---: | ---: |
| Median change in S4 | 0.00024383 | 0.00027644 |
| Median change in S6 | 0.00003993 | 0.00003662 |
| Maximum change in S6 | 0.02361804 | 0.00008598 |
| Worst S6 nRMSE with restored feature | 0.20232972 | 0.23966447 |

Block 24 contributed to the bfp8 error on `03-1`, where restoration reduced nRMSE from 0.22590067 to 0.20232972. On bfp4 the five failures persisted with almost the same errors. The floor flags correctly identify a feature difference, while the intervention shows how little of the action error that difference explains for most cases.

### Blackhole ttsim

On Blackhole, the runner produced a finite 4 × 256 × 1152 output after block 1 for each case. Across those outputs the maximum normalized MSE was 0.00015960, minimum cosine 0.99992051 and maximum BF16-floor normalized RMSE 0.00841239. Median PCC was 0.99992460 and median normalized RMSE was 0.01229730. Cases `00-1`, `00-2`, `03-2`, `04-1` and `05-2` exceeded 1.5 times their own floor.

The new two-block window starts with each case's FP32 residual from the packed bfp8 GPU replay after block 7. Blackhole runs block 8, its DeepStack merger, block 9 and the motion residual in the production graph. The comparisons use the full upstream FP32 reference and BF16 floor for the same case, so they include error from the emulated prefix. Blocks 2-7 were evaluated in emulation. Only the bfp8 copy of the shared vision tensors was submitted to ttsim.

Case `00-1` completed the window with nRMSE 0.01203062 at S1, 0.01423501 at the first merger and 0.01343871 at S2. All three outputs were within 1.5 × their own floor. That run stopped after using 910 seconds of the 7200-second budget. The second run had the remaining 6290 seconds for cases `00-2` through `07-2`. It processed each boundary across cases in order and saved each comparison atomically.

| Simulator output | Completed cases | Min PCC | Max normalized MSE | Min cosine | Max nRMSE | Max BF16-floor nRMSE | Cases above 1.5 × their floor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 · block 8 | 16/16 | 0.99992228 | 0.00015526 | 0.99992237 | 0.01246048 | 0.01207964 | 0 |
| S3 · block 8 merger | 16/16 | 0.99989752 | 0.00020902 | 0.99989752 | 0.01445759 | 0.01049994 | 1 |
| S2 · post-motion | 1/16 | 0.99991241 | 0.00018060 | 0.99991241 | 0.01343871 | 0.01188931 | 0 |

The only floor flag in the new window was the block 8 merger on `03-1`. Its simulator nRMSE was 0.01416013 against a BF16 floor of 0.00941869 (1.50341 ×). The same feature in packed GPU emulation had nRMSE 0.01351016. Case `01-2` had the largest simulator error at both block 8 outputs.

The second run saved the merger result for `07-2` and reached the time limit before another S2 result completed. Device coverage is still open for the other 15 post-motion outputs and for vision blocks 10-26, their mergers and S4-S6 on both exports. The block 24 intervention and both full action gates ran in GPU emulation.

## Reproduction and command results

The exporter and reference shared the pinned Python 3.12.3 interpreter and torch 2.10.0. The reference loaded upstream-compatible Transformers 4.57.0, torchvision 0.25.0+cu128 and diffusers 0.35.1 from an isolated directory. The runner uses the supplied ttnn 0.81.1 environment.

| Check or run | Last result |
| --- | --- |
| Download `RLWRLD/RLDX-1.1-FT-GR1` and run `sha256sum -c` for the three published LFS hashes | All three shards reported `OK` |
| Exporter `python -m tensix_bfp.export --config configs/rldx-1.1-ft-gr1.toml --no-tf32` for `bfp8` then `bfp4` | Both reported `316 packed matrices, 734 policy tensors` |
| Host grid checks with `tools/verify_grid.py` and `tensix-runner check --host` on each export | Each command reported `316 matrices checked, 0 off the grid` for each folder |
| `PolicyExport.get` versus original BF16 parameters and `quantize` on independently sliced source matrices | Both reported `all 734 logical tensors equal their original BF16 values or source rounded to the declared grid` |
| Case extraction with `scripts/rldx_cases.py` | `16 cases, each with four 256x256 RGB frames, 29 joints and fixed 1x40x64 noise` |
| `text_positions` versus upstream `get_rope_index` on synthetic integer token IDs | `16 prompt lengths: all four image grids and 64 cognition positions match the upstream planner`. The canonical replay below also checks the recorded instructions. |
| Vision diagnostic `scripts/rldx_reference.py vision` for `bfp8` and `bfp4` | Both ended with `S3: min PCC 0.99966727, max nRMSE 0.02579603, 0/16 above 1.5 times the floor` |
| `scripts/rldx_reference.py reference`, `floor` and `emulate` with `--first-two` and the same processor and cases | Both emulations ended with `16 cases S1.block1: max nMSE 0.00010795, min cosine 0.99994603, max nRMSE 0.01038974, pass=True` |
| In each repo, `pytest -q -p no:cacheprovider -m "not device and not export"` with `PYTHONDONTWRITEBYTECODE=1` | Exporter `273 passed, 10 skipped in 226.00s (0:03:45)`. Runner `898 passed, 14 skipped, 87 deselected, 1 warning in 30.91s`. |
| In each repo, `uvx ruff@0.17.4 check .` and `uvx ruff@0.17.4 format --check .` with caching disabled | Both reported `All checks passed!`. Exporter `34 files already formatted`. Runner `103 files already formatted` |
| Blackhole ttsim `scripts/rldx_sim.py --first-two` across all cases (7200 s budget) | `16 cases: S1.block1, pass=True`, exit 0. |
| Blackhole ttsim `scripts/rldx_sim.py` from emulated block 7 residuals (7200 s budget) | `00-1.safetensors: S2` nRMSE 0.01343871. After this complete window, the run was stopped to prioritize the remaining cases by boundary (exit 143). |
| Second Blackhole ttsim run of the same window from `--start-case 00-2.safetensors` (6290 s budget) | Last saved output `07-2.safetensors: S3.deep0`. Across both runs, 16 S1, 16 first-merger and 1 S2 outputs completed; ended at the time limit (exit 124). |
| Read the Hub revision with `urllib.request.urlopen`, then fetch each of the nine listed files via `/RLWRLD/RLDX-1-VLM/resolve/2c0960dfa27647c7f211ead942bec947ab10940a/<file>` | Last download `vocab.json 2776833 ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` (bytes and SHA-256). Processor check ended with `pinned template equals upstream processor template`. |
| `scripts/rldx_reference.py reference` and `floor` across all 16 cases | Both ended with `07-2.safetensors: 10 finite stage outputs`, exit 0. All 16 prompts and their multimodal positions matched upstream. |
| `scripts/rldx_reference.py emulate --diagnose-deep24` for `bfp8` and `bfp4` (saving block 7 residuals for `bfp8`) | bfp8 `16 cases S6: max nMSE 0.05103111, min cosine 0.97448886, max nRMSE 0.22590067, pass=False`, exit 1. bfp4 `16 cases S6: max nMSE 0.05743942, min cosine 0.97129280, max nRMSE 0.23966523, pass=False`, exit 1. |
| `scripts/rldx_reference.py action-control` for `bfp8` | `16 original replays exactly reproduce all saved stages`. Final case `07-2.safetensors: action-only S6 nRMSE 0.00089930`, exit 0. |
| Repeat each full `emulate` in a fresh output directory, `cmp` the two `metrics.json` files and verify all saved chunks independently with NumPy | `bfp8: NumPy verified 16/16 action chunks, max raw MSE 0.05643475, gate exit 1`. `bfp4: NumPy verified 16/16 action chunks, max raw MSE 0.06226479, gate exit 1`. |
| Recount every export file and recompute MD5 against the table below | `bfp8: all 12 file MD5s match the recorded export`. `bfp4: all 12 file MD5s match the recorded export`. |
| Compare the raw safetensors records named by both export indices | `608 stored tensors identical across folders (363 vision, 170 action); only 126 decoder projections differ` |

The runner suite's one warning came from the existing Qwen3 PCC test. Transformers deprecated the `past_key_values` argument that test exercises.

In the first Blackhole prefix run (`scripts/rldx_sim.py --first-two` on `bfp8`), fourteen cases finished within the declared 7200 seconds from device open and the last two finished in the same run. The second Blackhole motion-window run (`scripts/rldx_sim.py` from emulated block 7 residuals, starting at `00-2.safetensors`) ran with a 6278-second timeout within the remaining 6290-second budget after the first motion run exited.

An additional host check called `weights.check` using ttnn's own host packer. The ttnn 0.81.1 tensor constructor attempted chip discovery and stopped with `No chips detected in the cluster`. The two complete host grid checks above use the public tile codec and run without chip discovery.

The nine files fetched from the exact VLM revision were `config.json`, `preprocessor_config.json`, `video_preprocessor_config.json`, `tokenizer_config.json`, `added_tokens.json`, `special_tokens_map.json`, `vocab.json`, `merges.txt` and `chat_template.jinja`. Upstream built the backbone from configuration and loaded the GR-1 weights. For the runner, `Qwen2TokenizerFast` serialized the 153720-entry vocabulary and merge rules to `tokenizer.json` in the processor directory. Its SHA-256 was `31becc6282c1a33e6bdba091c39faa83e2088aa465b2044fea33cd81fc4532af`. The upstream processor used the slow `Qwen2Tokenizer` and the exact published template for the independent token check.

```python
from pathlib import Path
from transformers import AutoTokenizer

root = Path("processor")
tok = AutoTokenizer.from_pretrained(root, use_fast=True, local_files_only=True)
tok.backend_tokenizer.save(str(root / "tokenizer.json"))
```

The reference uses upstream SDPA with TF32 disabled for CUDA matmuls and cuDNN. The policy entry point is `tensix-runner policy EXPORT CASE.safetensors ACTION.safetensors --processor PROCESSOR_DIR`. The two existing exports use the external processor directory.

The policy command writes a single float32 tensor named `action` with shape (40, 29). Omitting the replay noise from a stored observation draws a fresh 40 × 64 noise tensor on the device.

### Baseline changed files

The table records the files added or updated across both repositories for the initial GR-1 export and validation.

| Repository | Path | Change |
| --- | --- | --- |
| Exporter | `configs/rldx-1.1-ft-gr1.toml` | Names both policy formats. |
| Exporter | `tensix_bfp/export.py` | Routes the RLDX family to its policy exporter and accepts a local backbone processor. |
| Exporter | `tensix_bfp/rldx.py` | Classifies tensors, rounds and packs matrices, records original shapes, and stages the shards, manifests, statistics and license. |
| Exporter | `tools/verify_grid.py` | Checks the physical tile records against their declared formats. |
| Exporter | `tests/test_export_tiny.py` | Exercises both formats, padding, embodiment orientation and inclusion of local processor assets. |
| Runner | `tensix_runner/cli.py` | Adds the policy entry point and dispatches policy grid checks without requiring an LM head. |
| Runner | `tensix_runner/models/rldx_io.py` | Validates packed formats and reads observations, token IDs, patch layouts and integer position tables. Shares the merge-order patch coordinates with the simulator window. |
| Runner | `tensix_runner/models/rldx.py` | Implements the vision, motion, merger and decoder graph, orchestration, state normalization and inverse action normalization. The complete policy and the two-block simulator window use the same vision blocks and unsigned motion gather indices. |
| Runner | `tensix_runner/models/rldx_action.py` | Implements embodiment projections, MSAT and the four Euler updates. Uses unsigned indices for the rotary gather, as required by the pinned ttnn gather API. |
| Runner | `tensix_runner/rldx_check.py` | Validates stage shapes and finite values and computes per-case errors, cosine, PCC and floor flags. |
| Runner | `scripts/rldx_cases.py` | Extracts observations and their fixed noise from the pinned dataset. |
| Runner | `scripts/rldx_reference.py` | Runs upstream reference and BF16 floor replays, saves decoded chunks, compares packed exports on CUDA, restores the third DeepStack feature and isolates action-model rounding. |
| Runner | `scripts/rldx_sim.py` | Runs a full policy or a two-block window, including blocks 8-9 from the saved block 7 residual. Records each completed output against its reference and floor. |
| Runner | `tests/test_rldx.py` | Checks patch order, positions, gate logic, the packed policy reader, simulator stage order and preservation of partial results. |
| Runner | `docs/rldx-validation.md` | Records the commands, results, limitations and export checksums. |

### Baseline export checksums

From the export root directory, `find bfp8 bfp4 -type f -print0 | sort -z | xargs -0 md5sum` returned the 24 file hashes below.

| File within each folder | bfp8 MD5 | bfp4 MD5 |
| --- | --- | --- |
| `LICENSE.md` | `163f4655c8400f2a0d5b845097144881` | `163f4655c8400f2a0d5b845097144881` |
| `NOTICE` | `05f5511d40354b87d6530d4a1d0e72c6` | `05f5511d40354b87d6530d4a1d0e72c6` |
| `config.json` | `5b670c692584f8b8e0bb12af97f9340e` | `5b670c692584f8b8e0bb12af97f9340e` |
| `model-00001-of-00003.safetensors` | `13fe53cf9d255d82bf4624cdbd5e65bb` | `b2224fd498b362389cd6ec5068ae4970` |
| `model-00002-of-00003.safetensors` | `46b6077936ccd571e9c04b652402d744` | `cce8d8f7bb6f058ea963c486319f12a4` |
| `model-00003-of-00003.safetensors` | `a12a868f01ccf1110d5b479a39a6ecd2` | `a12a868f01ccf1110d5b479a39a6ecd2` |
| `model.safetensors.index.json` | `b71bdbfd69e528a675f20a2fed87236f` | `8af61341a7346a5004b0b2c8145cd092` |
| `processor/embodiment_id.json` | `a45550132a356489ccd6a205acca0b53` | `a45550132a356489ccd6a205acca0b53` |
| `processor/processor_config.json` | `cc4c56236a3a63d0745a6b7708f5b1f2` | `cc4c56236a3a63d0745a6b7708f5b1f2` |
| `processor/statistics.json` | `6cf7e8d8a70ffdbba7360d8aa320369a` | `6cf7e8d8a70ffdbba7360d8aa320369a` |
| `quant4.json` | `cec90d47fa83210df833c622395212d7` | `a300637f98152f778bcebf3c38feb85b` |
| `tensix_pack.json` | `53acc45bdd1b04ad321e170c2f0af318` | `b780b1ce343976ca9688ab61e8611c2b` |

</details>
