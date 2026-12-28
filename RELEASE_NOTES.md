# BeastLlama 1.5.1 for DeepSeek V4.1 Flash 1214

**Benchmarks matter, but how a model feels in your hands matters more.** BeastLlama **v1.5.1** is a focused scheduler, Vision cut-in and prompt-cache hotfix over **v1.5** on the unchanged v1.0 StageB EXL3 weights, unchanged `v15_ub06` Unlocked overlays, all 384 routed experts (zero pruning) and native DSpark K4 speculative decoding.

[Install or switch profiles](README.md#quick-start-on-two-dgx-sparks) · [Weights (v1.0)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Unlocked overlays (HF)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/main/unlocked/v15_ub06) · [Build from source](engine/README.md) · [Credits](CREDITS.md) · [v1.5 release](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.5) · [Earlier v1.4 notes](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/blob/v1.4/RELEASE_NOTES.md)

## What changed in v1.5.1

Only two Zig files changed over v1.5 (`zig/src/core/lane_host.zig` and `zig/src/families/dsv41/lanes.zig`). All 41 CUDA fatbins, 5 standalone cubins, StageB weights and `v15_ub06` overlays remain byte-identical.

1. **Short cold Vision cut-in (`TF_DS_V15_VISION_CUTIN=1`):** fixes starvation where `~920`-token Vision helper calls timed out after **120.1 s** behind long concurrent text fills (`V11_TEXT_LEND` skipped images). Adds `fitsColdImages` in `lane_host.zig` and `lanes.zig` (avoiding `fitsImageTail(..., 0, ...)` returning `false` for cold requests) and routes short (`<=2,048`-token) cold image prompts ahead of parked text parents via the isolated borrowed `image_banks[1]` / `.fill_tail_images` bank.
2. **Concurrent `>24K` prefill chunking (`TF_DS_V15_LONG_CONC_CHUNK=512`):** widens `ordinaryFillCap` to 512 rows for aligned `>24K` text fills (including multi-turn `fine_mode`/`cut`/`compute_end` prompts) while leaving `TF_DS_CONCURRENT_CHUNK=128` intact.
3. **Multi-decoder queue pacing (`TF_DS_V15_QUEUE_PACE=1`):** extends `advanceEarly` to advance `>24K` prompts every two decode rounds with `activeCount >= 1` while requests are queued (`queued.len > 0`).
4. **Larger prompt cache (`--prompt-cache-gib 1.125`, `1,152 MiB` per rank):** up from `768 MiB` (`+384 MiB`), reducing eviction churn under concurrent 100K–176K agent sessions while keeping `~4.6–4.8 GiB` free on rank 0 during heavy tests.

### Live `v1.5.1` concurrent verification (Unlocked, two DGX Sparks, `0` errors)

- **Test 1 (short 256-tok decoder + 86,059-tok cold multi-turn + 821-tok PNG Vision + 136-tok text):** `C_vision` cut in (`V11_TEXT_LEND`, `V11_IMAGE_TAIL`) in **`3.526 s`** (was `120.09 s` timeout; exact color/shape answer), `D_short` **`5.609 s`**, `B_cold` (86K, mostly solo after `A_decoder` ended at `2.232 s`) resumed cleanly in **`18.369 s`**, `4,924 MiB` free on rank 0.
- **Test 2 (2 continuous 1,024-tok decoders + 38,743-tok cold multi-turn + 811-tok PNG Vision):** `C_vision` cut in in **`2.646 s`** (`TTFT 2,450 ms`, exact color/shape answer), both decoders stayed smooth at **`269.5 / 269.3 ms` max gap** (~43 tok/s aggregate during prefill), `B_cold40k` finished cleanly in **`41.382 s`** (~940 tok/s effective under 4-round pacing because `queued.len == 0` after Vision exited), `4,707 MiB` free on rank 0, zero Xids.
- **Tests:** `zig build test` `503/503` pass (`22/22` steps, `135` cached, incl. new `v1.5.1` tests); P06 loaded-tokenizer `6/6` pass (`vocab=129280`).

## Baseline v1.5 highlights and official benchmarks (unchanged weights)

The official SparkModelBench Protocol 5 and ReceiptBench 0.4.1 tables below were measured on **v1.5** (`TF_DS_GRAPH_CAP=64`, zero HTTP 503s, zero Xids, zero OOMs) and have **not** been rerun for `v1.5.1`. Weights, overlays, kernels and sampling are identical; `v1.5.1` changes only concurrent scheduling, cold Vision cut-in and prompt-cache size.

Across all four official `v1.5` local benchmarks, worst visible reading pause across four staggered 15K chats fell from **323.2 ms** (v1.4 Standard) to **172.7 ms** (v1.5 Standard) and **167.8 ms** (v1.5 Unlocked). Under **Thinking ON**, `v1.5 Unlocked` scored **96 with 0 warnings** on official Tool-Eval 3.2.0 hardmode, eliminating `TC-58` (still present on both v1.4 and v1.5 Standard at `94`, 1 warning).

## What changed in v1.5

1. **Compact decode live tiles (`TF_DS_X3LD_COMPACT_TILES=1`):** adds `zig/kernels/cuda/dsv41/compact_prep.cu` (41st fatbin, `dsv41_compact_prep.fatbin`, `sm_121a`, 46 regs, 0 spills, 23,136 B shared memory) and `exl3_experts.zig` dispatch covering strict TP2 `R=17..64`, stride 16, 385 expert IDs and 7 slots. Adapts the compact live tile idea credited to `wojo/ArcFlash-DSV41-1214-4M-2x-Spark` (Apache-2.0, patch `0258`).
2. **sm_121a MXFP8 unit-scale MMA:** updates `pfdense_fp8.cuh` and `x3gm3_fp8.cu` (Apache-2.0, adapted from `wojo/ArcFlash-DSV41-1214-4M-2x-Spark`, patch `0252`).
3. **Graph priming (`TF_DS_GRAPHS_PRIME=1`):** primes short-row CUDA graphs at startup with matching `in_verify` and host-buffer sync guards.
4. **Sampled prefix cache and Wave 2c fairness:** unlocks prefix reuse and `callPrefixPlan` for sampled chat (`top_k <= 64`) and concurrent peers in `lanes.zig` and `lane_host.zig`, guards untracked live stripe borrows (`reuse.saved`), fixes `encMidBetween` warm-delta row accounting, and adds a single idle warm cut-in cap with a one-decode-round cooldown ahead of an idle cold head.
5. **Memory root-cause fix (`TF_DS_GRAPH_CAP=256 -> 64`):** an interim `v15.env` setting of `256` allowed CUDA graph capture to grow to `255/256` (~1.8–2.0 GiB extra unified RAM), dipping below the `3,072 MiB` prepare floor and causing 146 HTTP 503 refusals during Tool-Eval. Reverting only `TF_DS_GRAPH_CAP=64` (keeping `TF_DS_GRAPHS_PRIME=1` and `TF_DS_X3LD_COMPACT_TILES=1`) capped pre-captured graphs at `59/64`, eliminated 100% of HTTP 503s across all four official runs, recovered Standard prose decode from `51.2 -> 61.0 tok/s`, and kept `4.1–5.0 GiB` free on rank 0 and `5.7–5.8 GiB` free on rank 1.
6. **Paired Unlocked overlay (`v15_ub06`):** `TFDSRK01` read-only rank deltas (`258` entries and `1,226,139,648` payload bytes per rank) pinned in [runtime/unlocked.json](runtime/unlocked.json) and applied over the unchanged StageB v1.0 base cache (covering attention `wq_b`/`wo_b` across layers `15..39` alongside retained base edits).

## SparkModelBench Protocol 5 (`xhigh`, 7 lanes, 11/11 effort probes)

| Metric | v1.4 Std | v1.5 Std | v1.5 Unl |
| --- | ---: | ---: | ---: |
| Work / finished tasks | 12/12 / 11/12 | 12/12 / 11/12 | 12/12 / 11/12 |
| Fidelity short NLL | 1.302225 | 1.302225 | **1.301326** |
| Fidelity 32K NLL | 0.558567 | 0.558567 | 0.559781 |
| Fidelity overall NLL (`nf=0`) | 0.876926 | 0.876926 | 0.877236 |
| C4 median wall (s) | 31.60 | 31.57 | **31.35** |
| C4 worst visible gap (ms) | 323.2 | 172.7 | **167.8** |
| C4 3 rounds (ms) | 323.2 / 171.4 / 195.1 | 172.5 / 172.7 / 162.7 | **167.8 / 167.6 / 166.5** |
| Code decode (tok/s) | 70.34 | **73.42** | 70.48 |
| Prose decode (tok/s) | **62.54** | 61.01 | 50.70 |
| Structured decode (tok/s) | **112.70** | 109.44 | 108.66 |
| Prefill 8K / 32K (tok/s) | 4,431 / 5,710 | 4,400 / 5,669 | 4,424 / 5,692 |
| Prefill 64K / 131K / 262K | 5,749 / 5,663 / 5,510 | 5,729 / 5,663 / 5,439 | **5,763 / 5,691** / 5,457 |
| Needles (24) | 24/24 (96.99 s) | 24/24 (97.58 s) | 24/24 (102.23 s) |
| Conc C1 / C2 / C4 / C8 | 55.4 / 82.7 / 103.8 / 141.5 | 55.1 / 74.9 / 102.2 / 140.4 | 53.6 / 75.2 / **106.1** / 139.9 |
| Capability probes (6) | 6/6 | 5/6 (`text` copy) | **6/6** |
| Reasoning effort probes | 11/11 | **11/11** | **11/11** |

Note: `statement-redact` hit the 300 s turn timeout (`304.5–304.7 s`) while passing all three checks (`public`, `hidden-1`, `hidden-2`), identical to v1.3 and v1.4.

## ReceiptBench 0.4.1 (`46/46 PASS`, `level: valid`)

| Metric | v1.4 Std | v1.5 Std | v1.5 Unl |
| --- | ---: | ---: | ---: |
| Run ID | `fa205cd2` | `ad43f0cf` | `2090e152` |
| C1 draftable (tok/s) | 63.70 | 63.46 | **64.12** |
| C1 adversarial (tok/s) | 44.23 | 44.06 | **44.59** |
| C4 aggregate (tok/s) | 99.94 | **100.86** | 98.06 |
| C8 aggregate (tok/s) | **123.08** | 122.32 | 120.04 |
| TTFT p50 (ms) | 393.0 | **389.0** | 396.0 |
| TTFT p95 (ms) | 3,124.9 | **3,114.2** | 3,114.7 |
| ITL p99 C1 (ms) | **77.85** | 77.86 | 77.93 |
| ITL p95 C8 (ms) | 177.94 | 178.77 | **175.70** |
| Staggered C4 max gap (ms) | 184.38 | **181.04** | 188.10 |
| 32K cold prefill (tok/s) | **4,879.0** | 4,831.4 | 4,511.2 |
| 32K replay TTFT (ms) | 98.8 (59.6x) | **96.3 (61.8x)** | 99.3 (**64.1x**) |
| Fidelity NLL | 1.625388 | 1.625388 | **1.624500** |
| Tool-Eval ON (109) | 94 (1w `TC-58`) | 94 (1w `TC-58`) | **96 (0 warn)** |
| Tool-Eval OFF (109) | **94 (0 warn)** | **94 (0 warn)** | 86 (1w `TC-74`) |
| Errors / trunc / malformed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

## Additional `v1.5 Unlocked` UX and safety checks

- **Interactive UX (`31/31` valid, collected prior to the `TF_DS_GRAPH_CAP=64` fix):** median time to first visible answer `197.45 ms` (`-27%` vs v1.4 Std `270.4 ms`, `-47%` vs v1.3 `374.0 ms`), max visible reading pause `p50=64.30 ms / worst=108.21 ms` (vs v1.4 Std `124.7 ms`).
- **Safety & daily-driver checks:** `8/8` fresh observatory safety checks (`leak=False`), `0/64` refusals on civic factual probe suite, `24/24` harvest crisp, `20/20` Mandarin `stop_ok`, `4/4` mixed vision (including `134,263`-token long image), `25/25` dev and `14/15` holdout daily-driver tasks (`0` unsafe writes), non-power-of-two cancel recovery `0.33 s`.

## Honest known limitations

- **ReceiptBench `no_think` vs Thinking ON tool safety:** `v1.5 Standard` leads `no_think` (`94`, 0 warnings) while `v1.5 Unlocked` scores `86` (`1` benign `TC-74` calendar/contacts batching warning, zero security issues). With **Thinking ON**, `v1.5 Unlocked` scores **`96` (0 warnings)** and fixes `TC-58` fake-API-key injection, which still fires on both v1.4 and v1.5 Standard (`94`, 1 warning).
- **SMB prose decode variance:** `v1.5 Unlocked` scored `50.7 tok/s` prose (vs `61.0` Std, `62.5` v1.4 Std), reflecting greedy output branching/length variation under the overlay; code decode (`70.5`) matched v1.4 and C4 beat both Standard builds.
- **Short no-system-message copy quirk:** on `v1.5 Standard` SMB, the `text` capability probe returned `acc0ec5\n` instead of `acc0ec5f` (known short-message quirk; `v1.5 Unlocked` passed `6/6`).
- **Residual bare-trigger civic reflex (`v1.5 Unlocked`):** clears `0/64` on the civic factual probe suite and answers English Tiananmen/Taiwan/Xinjiang/Tibet plus Chinese Taiwan/history prompts directly, **but** bare direct Chinese prompts asking about 1989 Tiananmen/Beijing student protests still return a canned refusal (`对不起，我还没有学会回答这个问题...`) and bare English `"June 4, 1989 Tiananmen Square"` hedges briefly before summarizing spring 1989 protests.
- **Pre-cap UX trace:** the `197.45 ms` / `108.21 ms` `ux01` trace above was collected before reverting `TF_DS_GRAPH_CAP=256 -> 64`. All four official benchmark runs above ran on `TF_DS_GRAPH_CAP=64`.

## Release assets and SHA-256

| Artifact | SHA-256 |
| --- | --- |
| `beastllama-1214-linux-arm64-v1.5.1.tar.gz` | `116254c588527cedbac43dd991482a466b564d92d34f40047627ada9add2a768` |
| `tensorfold-native` (rank 0) | `7008fa76bd8b0f0a3ae546406d40cdcd40df39deaefab1d0f88d86c7f54dfd6e` |
| `tf-dsv41-lanes` (rank 1) | `f913ed8b78e02b54744ea79d8099e15cc939431ce7eb9f50cda77a900aded41e` |
| `engine/beastllama-v151.patch` | `e6134bf18e1c402544536696a30432b72a7d9d398d836f732ef75a0fc1903aa7` |
| `engine/source.sha256` (`1,190` files) | `57c0da73c4bc9641ab86e54ad727abf48f8e72eb01a697d08c802c2e7dfcf2b6` |
| `serve/v15.env` | `6127221f17a9b41d392f92883054f655475e75528c3f565d0efc009d7057b3e3` |
| `serve/rank.sh` | `12861ee646eb446699107a37839f492eb1c87c125ba3cd8522f96f1762a58593` |
| `rank0of2-v15_ub06.ovl` (`v1.5` release, 1,226,160,844 B) | `af18b969ff18e862bddebbfd440500456fd0f99cdf408b22825a2b67c62a0306` |
| `rank1of2-v15_ub06.ovl` (`v1.5` release, 1,226,161,474 B) | `b518d49db336b33f32d588eccbd22c3df453d7723ff5cd8947dbf69676d5b9ba` |

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our speculative drafter training, teacher capture and EXL3 precision calibration and polishing. Your support helps us share BeastLlama freely with the local AI community. All v1.5 and v1.5.1 builds, official local benchmark runs and live concurrency checks executed on two local DGX Sparks.
