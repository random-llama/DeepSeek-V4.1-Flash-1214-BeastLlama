# BeastLlama-dsv41-1214-v1.3

**December 25, 2026 · Row-gated R32 compressed attention (`>= 2,048` rows) on the exact CUDA 13.3 v1.2.1 engine**

[Model and weights (v1.0)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Setup instructions](README.md) · [Credits and licenses](CREDITS.md) · [Engine delta](engine/README.md)

The release tag is `v1.3`. Chat clients continue to use `BeastLlama-dsv41-1214` for the API model ID.

**Benchmarks are important, but user experience is paramount.** v1.3 keeps every v1.2.1 CUDA 13.3 decode/draft kernel fix intact and solves the tradeoff we caught in v1.2: our fast R32 compressed-attention kernel (`TF_R32_ATTN=1`, `TF_R32_ATTN_MODE=comp`) regressed short tool-calling turns, so v1.2 held it back. Adding a single 1-file row gate (`TF_R32_ATTN_MIN_ROWS=2048` in `r32_attn.zig`) routes **short tool turns (`< 2,048` rows) to Triton** and **long prefill chunks (`>= 2,048` rows) to R32 compressed attention**, delivering faster long-context reading, faster retrieval, faster decode, and **`94` OFF (`0` warnings) / `94` ON (`1` warning: `TC-58`)** across the full 109-case Tool-Eval Hard Mode suite.

## Included

- **Engine patch (`v1.3`):** cumulative `engine/beastllama-v13.patch` (`7e83b969...`, `4,310,796 B`) over pinned TensorFold 1.0.2 (`fbbc97132cd004237d9887b8d3185896efaedc5c`), round-trip verified across **1,189** files (inventory `f7b3c22a...`). Exact code delta over v1.2.1 is **1 file**: `zig/src/families/dsv41/r32_attn.zig` adds `TF_R32_ATTN_MIN_ROWS` (default `2048`) and updates its unit test.
- **Unchanged 40 embedded CUDA fatbins + 5 embedded cubins:** exact v1.1/v1.2.1 CUDA 13.3.73 `dsv41_ops.fatbin` (`542a7b971349...`), standalone `engram_bf16.cubin` (`803a182c...`), `gu160.cubin` (`e3f93d86...`), and dead `dsv41_x3gm3_nvf4.fatbin` stays removed.
- **Prebuilt Linux ARM64 executables:** `beastllama-1214-linux-arm64-v1.3.tar.gz` (`41,236,456 B`, SHA-256 `ea34fcaf423c7b9a526b2eeaf2d7d0b02dc957b6b043a47d466cd284e1aaa92c`, 41 regular files matching v1.2.1/v1.2/v1.1 layout).
- **Serving profile:** `serve/v13.env` enables `TF_R32_ATTN=1`, `TF_R32_ATTN_MODE=comp`, `TF_R32_ATTN_QREG=0`, `TF_R32_ATTN_MIN_ROWS=2048`, `TF_DS_GRAPH_CAP=64`, `TF_RDMA_F16=0`, `TF_DS_X3GM_NVF4=0`, and `--prompt-cache-gib 0.75`. Also rolls in the post-v1.2.1 `main` (`0b0490b`) quickstart, container-name, overlay pass-through, and documentation fixes.
- **Unchanged v1.0 assets:** StageB EXL3 weights (all 384 routed experts retained, zero pruning), K4 draft heads, native Engram files, and `beastllama-1214-runtime-v1.0.tar.gz` (258 kit files).

## Measured results (exact live rebuilt v1.3 binaries, two local DGX Sparks)

- **SparkModelBench ([PR #218](https://github.com/Enntity/sparkmodelbench/pull/218), upstream `354160e`):** **`74.1304` SparkIndex (#12 of 18 TP=2 runs)**, `12/12` RigMark Quality work checks (`11/12` finished; `statement-redact` `304.5 s`), **all 4 staggered C4 rounds `<= 200 ms` (`160.8–175.6 ms`, wall `31.4 s`)**.
- **ReceiptBench 0.4.1 (local signed bundle `0d2b3e70`, `46/46` valid, not uploaded because `--context-window` was omitted):** `C1/C4/C8 = 63.1 / 43.9 | 100.5 | 122.2`, **Tool-Eval `94` OFF (`0w`) / `94` ON (`1w: TC-58`)**, `NLL 1.625388`, **`32K cold 5,085.6 tok/s`**, `32K replay 102.8 ms (54.93x)`, `staggered C4` median `191.3 ms / 32.5 s`, `vision 3/3`, `batch parity 192/192`. New SSE smoothness probe flagged `draftable C8` `itl_chunk_max = 658.9 ms` (`p99 = 290.0 ms`, vs `adversarial C8` `257.7 ms`).

| Check | v1.0 (`c66a`) | v1.2.1 (`0d4bf7fd`) | **v1.3 (live rebuilt)** |
| --- | ---: | ---: | ---: |
| SparkIndex (same `354160e` board) | 72.72 | n/a | **74.13** |
| SMB cold prefill 64K (tok/s) | 4,213 | 5,342 | **5,778** (pk 5,806) |
| SMB cold prefill 131K (tok/s) | 4,335 | n/a | **5,713** |
| SMB cold prefill 262K (tok/s / s) | 4,266 | 5,082 | **5,464** (48.0 s) |
| SMB staggered C4 gap (wall) | 485 ms (33.9 s) | 547–775 ms | **160.8–175.6 ms (31.4 s)** |
| SMB needles (24/24) | 117.8 s | 104.0 s | **97.5 s** |
| SMB decode code / prose / struct | 72.7 / 48.7 / 127.3 | 72.3 / 48.7 / 137.3 | **72.9 / 48.8 / 138.6** |
| SMB conc C1 / C2 / C4 / C8 | 53.7 / 74.5 / 102.2 / 138.2 | 53.0 / 81.3 / 101.4 / 141.4 | **54.5 / 80.6 / 104.3 / 141.8** |
| Tool-Eval 109 Hard Mode OFF / ON | 94 / 93 | 94 / 93 | **94 (0w) / 94 (1w: TC-58)** |
| Prompt NLL (short / 32K / all, 0 nf) | 1.302225 / 0.558421 / n/a | 1.302225 / 0.558402 / 0.876831 | **1.302225 / 0.558567 / 0.876926** |
| Daily tasks (`40`, 0 unsafe) | 40/40 | 40/40 | **40/40** (`leg1`) |
| Non-pow2 (`8/8`) + mid-fill cancel | n/a | 8/8 (0.51 s) | **8/8 (0.47 s)** (`leg1`) |
| Mixed heavy vision + text (42K fresh) | n/a | n/a | **47.6 s** (13.5 s fresh, `leg1`) |

## Build and binary verification

- **`tensorfold-native`:** `d34fe1152110977688d2791b7d6c4cc61b8eecbaab1a4d83e237ec17baab80a0`
- **`tf-dsv41-lanes`:** `adcf6fb627ff3796d3171ed48b551f473496f7e2b47e38e5d31ceb7dd0a4c908`
- **Tests & build:** `22/22` Zig test steps succeeded (**619/619** host tests passed including updated `r32_attn.zig` `>= 2,048` row guard), `10/10` ARM64 build steps succeeded, `0` faults/Xids/OOMs across all qualification lanes.

## Known open limits

- Local ReceiptBench `0.4.1` (`0d2b3e70`, `46/46` valid) omitted `--context-window`, so its context-boundary probe was skipped (not uploaded; `v1.2.1` `0d4bf7fd` remains live on `receiptbench.dev`). Re-run with `--context-window 1048576` on `v1.4`. Note: fresh `receiptbench==0.4.1` installs hit `tokenizers 1.0.1` missing `Tokenizer.encode`; pin `tokenizers<1` (`0.23.3`) until fixed upstream.
- **Smoothness under bursty C8:** ReceiptBench `0.4.1` SSE observer measured `draftable C8` `itl_chunk_max = 658.9 ms` (`p99 = 290.0 ms`, vs `adversarial C8` `257.7 ms`). Live diagnostics (`vmstat`) linked random stalls on both Sparks to kernel memory compaction/direct reclaim at `94%` unified RAM occupancy (zero GPU throttling: `2,424–2,509 MHz`, max `81 C`).
- **Held-back & parked tracks:** `TF_R32_ATTN_QREG=1` (`comp_qreg`, `5,974 tok/s` peak at 131K, `+0.0018` 32K NLL) stays opt-in pending 76-elem diff fix + 109-case Tool-Eval. `GU`-only `NVFP4`, fused `3-term mxf4nvf4 Q@K` (register spills), and weight-level uncensored profiles (`Spellbreak + Penance/U6`) were rejected/parked.
- `statement-redact` passed work checks at `304.5 s` (4.5 s over 300 s). Synthetic far-image boundary test retains the existing far-image count miss. 1M-token accuracy, full-workday reliability, and 4-Spark equivalence remain unverified.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture, EXL3 calibration and polishing experiments. That work helped us share this recipe with the local AI community. All v1.3 engineering, qualification and serving benchmarks ran entirely on two local DGX Sparks.
