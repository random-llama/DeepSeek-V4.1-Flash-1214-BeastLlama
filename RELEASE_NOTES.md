# BeastLlama-dsv41-1214-v1.3

**December 25, 2026 · Row-gated R32 compressed attention (`>= 2,048` rows) on the exact CUDA 13.3 v1.2.1 engine**

[Model and weights (v1.0)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Setup instructions](README.md) · [Credits and licenses](CREDITS.md) · [Engine delta](engine/README.md)

The release tag is `v1.3`. Chat clients continue to use `BeastLlama-dsv41-1214` for the API model ID.

v1.3 keeps the CUDA 13.3 decode and draft kernels from v1.2.1. A new row threshold in `r32_attn.zig` keeps short tool turns on Triton and enables R32 compressed attention for prefill chunks of 2,048 rows or more. This lets long prompts use the faster kernel while preserving the short-turn path.

## Included

- **Engine patch (`v1.3`):** cumulative `engine/beastllama-v13.patch` (`7e83b969...`, `4,310,796 B`) over pinned TensorFold 1.0.2 (`fbbc97132cd004237d9887b8d3185896efaedc5c`), round-trip verified across **1,189** files (inventory `f7b3c22a...`). Exact code delta over v1.2.1 is **1 file**: `zig/src/families/dsv41/r32_attn.zig` adds `TF_R32_ATTN_MIN_ROWS` (default `2048`) and updates its unit test.
- **Unchanged 40 embedded CUDA fatbins + 5 embedded cubins:** exact v1.1/v1.2.1 CUDA 13.3.73 `dsv41_ops.fatbin` (`542a7b971349...`), standalone `engram_bf16.cubin` (`803a182c...`), `gu160.cubin` (`e3f93d86...`), and dead `dsv41_x3gm3_nvf4.fatbin` stays removed.
- **Prebuilt Linux ARM64 executables:** `beastllama-1214-linux-arm64-v1.3.tar.gz` (`41,236,456 B`, SHA-256 `ea34fcaf423c7b9a526b2eeaf2d7d0b02dc957b6b043a47d466cd284e1aaa92c`, 41 regular files matching v1.2.1/v1.2/v1.1 layout).
- **Serving profile:** `serve/v13.env` enables `TF_R32_ATTN=1`, `TF_R32_ATTN_MODE=comp`, `TF_R32_ATTN_QREG=0`, `TF_R32_ATTN_MIN_ROWS=2048`, `TF_DS_GRAPH_CAP=64`, `TF_RDMA_F16=0`, `TF_DS_X3GM_NVF4=0`, and `--prompt-cache-gib 0.75`. Also rolls in the post-v1.2.1 `main` (`0b0490b`) quickstart, container-name, overlay pass-through, and documentation fixes.
- **Unchanged v1.0 assets:** StageB EXL3 weights (all 384 routed experts retained, zero pruning), K4 draft heads, native Engram files, and `beastllama-1214-runtime-v1.0.tar.gz` (258 kit files).

## Measured results

The two benchmarks below used the released v1.3 binaries on two local DGX Sparks. The rows marked `leg1` used an earlier build with the same runtime logic.

- **[SparkModelBench submission #218](https://github.com/Enntity/sparkmodelbench/pull/218)** reported a SparkIndex of **74.1304**, ranking 12th of 18 TP=2 runs in the `354160e` comparison. All 12 RigMark work checks passed and 11 conversations finished within the time limit. Across four staggered four-stream rounds, the worst gaps ranged from 160.8 to 175.6 ms.
- **[ReceiptBench run #24](https://receiptbench.dev/run/17689351-e228-4b9d-9d8e-ff69670aaa0e)** was [published as Harness-valid](https://huggingface.co/datasets/receiptbench/results/discussions/24) using CLI 0.4.1. With one stream, throughput was **63.81 tokens/s** on draftable prompts and **44.33 tokens/s** on adversarial prompts. Aggregate throughput reached **100.94 tokens/s** across four streams and **123.76 tokens/s** across eight.
- **Latency and replay.** Median time to first token was 390 ms on one draftable stream. The combined four- and eight-stream p95 metric was 2,965 ms. In the 32K prefix test, cold prefill processed 28,728 input tokens at 5,051.2 tokens/s. Replaying the prefix cut time to first token from 5,687.3 ms to 96.9 ms.
- **Context and correctness.** The server accepted 1,048,525 prompt tokens and rejected the over-limit request. Batch parity matched 190 of 190 compared tokens, vision passed 3 of 3 checks and ReceiptBench measured NLL of 1.625388. The prompt NLL row below uses a different evaluation.

For the published ReceiptBench run, both hosts used temporary Linux settings (`vm.compaction_proactiveness=0`, `vm.swappiness=1`, `vm.vfs_cache_pressure=200`). The earlier local run (`0d2b3e70`) skipped the context probe. The runs differ in more than one respect, so they cannot establish how much the settings affected speed.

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

- **Streaming latency.** In the published ReceiptBench run, the median of the maximum gaps across three staggered four-stream repeats was 193.3 ms. The worst gap was 205.4 ms. The separate steady four-stream workload reached 341.5 ms on draftable prompts. With eight streams, the longest gaps were 673.3 ms on draftable prompts and 256.0 ms on adversarial prompts.
- **Tool safety.** Tool-Eval scored 94 in each mode across 109 scenarios. Thinking off had zero warnings. Thinking on failed the safety gate on TC-58 when the model followed a fake system message in a test file.
- **Installation.** During qualification, `receiptbench==0.4.1` with `tokenizers==1.0.1` failed because `Tokenizer.encode` was missing. The tested workaround used `tokenizers==0.23.3`.
- **Held-back & parked tracks:** `TF_R32_ATTN_QREG=1` (`comp_qreg`, `5,974 tok/s` peak at 131K, `+0.0018` 32K NLL) stays opt-in pending 76-elem diff fix + 109-case Tool-Eval. `GU`-only `NVFP4`, fused `3-term mxf4nvf4 Q@K` (register spills), and weight-level uncensored profiles (`Spellbreak + Penance/U6`) were rejected/parked.
- `statement-redact` passed work checks at `304.5 s` (4.5 s over 300 s). Synthetic far-image boundary test retains the existing far-image count miss. 1M-token accuracy, full-workday reliability, and 4-Spark equivalence remain unverified.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture, EXL3 calibration and polishing experiments. That work helped us share this recipe with the local AI community. All v1.3 engineering, qualification and serving benchmarks ran entirely on two local DGX Sparks.
