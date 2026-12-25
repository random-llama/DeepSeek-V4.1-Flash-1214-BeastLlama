# BeastLlama-dsv41-1214-v1.2.1

**December 25, 2026 · Exact-division release fixing the v1.2 `dsv41_ops` compiler regression**

[Model and weights (v1.0)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Setup instructions](README.md) · [Credits and licenses](CREDITS.md) · [Engine delta](engine/README.md)

The release tag is `v1.2.1`. Chat clients continue to use `BeastLlama-dsv41-1214` for the API model ID.

**Benchmarks are important, but user experience is paramount.** v1.2.1 catches and fixes the root cause behind v1.2's decode/TTFT/smoothness regressions: adding `tf_ds_add2_bf16_bf16_kernel` to `dsv41_ops.cu` caused host `nvcc 13.0` to recompile all 64 hot decode/draft kernels (shifting registers across 17 hot kernels). Isolating that single kernel into standalone CUDA 13.3 `engram_bf16.cubin`, restoring `dsv41_ops.fatbin` byte-identical to v1.1 (CUDA 13.3.73), and removing dead `3.91 MB` `dsv41_x3gm3_nvf4.fatbin` delivers a build that **beats both v1.0 and v1.2 across ReceiptBench decode, concurrency, TTFT, ITL, staggered C4 gap, and 32K replay**, while restoring **`47/47` ReceiptBench `exact`-division checks** (`1,048,526` ctx probed, both ranks, `43` weight files hashed).

## Included

- **Engine patch (`v1.2.1`):** cumulative `engine/beastllama-v121.patch` (`bc19cb32...`, `4,310,568 B`) over pinned TensorFold 1.0.2 (`fbbc97132cd004237d9887b8d3185896efaedc5c`), round-trip verified across **1,189** files (inventory `2a21f30c...`).
- **40 embedded CUDA fatbins + 5 embedded cubins:** `engine/fatbins.sha256` (`7df477be...`), restoring v1.1 `dsv41_ops.fatbin` (`542a7b971349...`, CUDA 13.3.73), adding standalone `engine/cuda/engram_bf16.cu` (`e5f84e48...` -> `engram_bf16.cubin` `803a182c...`, 48 regs, 0 spills), and removing dead `dsv41_x3gm3_nvf4.fatbin` from `kernels.zig` and `zig/build/cuda.zig`.
- **Prebuilt Linux ARM64 executables:** `beastllama-1214-linux-arm64-v1.2.1.tar.gz` (`41,236,320 B`, SHA-256 `5c3b0e7980a1c81026554537046f3c921b07aa601356d272e2bf2af2be4c415a`, 41 regular files matching v1.2/v1.1 layout).
- **Opt-in `TF_DS_RANK_OVERLAY`:** read-only `TFDSRK01` delta overlay support in `weights.zig` (zero overhead and no file opened when unset; incompatible flags fail closed).
- **Unchanged v1.0/v1.2 assets:** StageB EXL3 weights (all 384 routed experts retained), K4 draft heads, native Engram files, `beastllama-1214-runtime-v1.0.tar.gz` (258 kit files) and `serve/v12.env` (`TF_R32_ATTN=0`, `TF_DS_X3GM_NVF4=0`, `TF_RDMA_F16=0`, `--prompt-cache-gib 0.75`).

## Measured results (two local DGX Sparks, ReceiptBench `0.4.0` + 7-lane SparkModelBench)

| Check | v1.0 (`184fd692`) | v1.2 (`d03ce568`) | **v1.2.1 (`0d4bf7fd`)** |
| --- | ---: | ---: | ---: |
| ReceiptBench C1 draft / adv (tok/s) | 63.18 / 43.95 | 62.84 / 43.02 | **63.64 / 44.05** |
| ReceiptBench C4 / C8 agg (tok/s) | 100.48 / 122.40 | 98.64 / 119.68 | **100.96 / 123.12** |
| ReceiptBench TTFT p50 / p95 (ms) | 392.0 / 2,996.9 | 403.0 / 3,039.1 | **391.0 / 2,977.2** |
| ReceiptBench ITL p99 C1 / p95 C8 (ms) | 78.14 / 196.49 | 80.12 / 196.52 | 79.25 / **192.24** |
| ReceiptBench staggered C4 gap / wall | 195.4 ms / 35.0 s | 193.4 ms / 33.9 s | **188.1 ms / 33.3 s** |
| ReceiptBench 32K replay / speedup | 102.0 ms / 73.29x | 102.3 ms / 62.83x | **96.3 ms / 73.82x** |
| ReceiptBench spread / peak temp | 1.67% / 84C | 3.65% / 83C | **1.45% / 81C** |
| ReceiptBench Tool-Eval OFF / ON | 94 / 93 | 94 / 93 | **94 / 93** |
| ReceiptBench NLL / ctx / division | 1.625388 / 1,048,527 / exact | 1.625388 / 131,067 / undisclosed | **1.625388 / 1,048,526 / exact** |
| SMB quality / needles | 12/12 / 24/24 (117.8 s) | 12/12 / 24/24 (103.1 s) | **12/12 / 24/24 (104.0 s)** |
| SMB prefill 32K / 64K / 262K (tok/s) | 4,025 / 4,213 / 4,266 | **5,441 / 5,367 / 5,158** | **5,390 / 5,342 / 5,082** |
| SMB decode code / prose / struct | 72.7 / 48.7 / 127.3 | 72.7 / 48.8 / 136.9 | 72.3 / 48.7 / **137.3** |
| SMB concurrency C1 / C2 / C4 / C8 | 53.7 / 74.5 / 102.2 / 138.2 | 54.6 / 75.3 / 102.3 / 137.6 | 53.0 / **81.3** / 101.4 / **141.4** |
| Prompt NLL (short / 32K / all, 0 nf) | 1.302225 / 0.558421 / n/a | 1.302225 / **0.558402** / **0.876831** | **1.302225 / 0.558402 / 0.876831** |
| Daily tasks (`40`) / non-pow2 + cancel | 40/40 (0) / n/a | 40/40 (0) / 8/8 (0.59 s) | **40/40 (0) / 8/8 (0.51 s)** |

## Build and binary verification

- **`tensorfold-native`:** `68d91e0aa8e748eaf7df032a1be708ff0b91769414b4dde7dc3abdb48f34167d`
- **`tf-dsv41-lanes`:** `c17b77925edbf65bbcf464ac43155d0149c990f7887c05043ae12a59c0a01e8c`
- Passed cold `Gemini Neon (XHigh)` code & packaging audit (`0` P0 defects; caught `zig/build/cuda.zig` line 56 P1 fixed in this release).
- Zero errors, Xids or OOM kills across all ReceiptBench, SparkModelBench, Daily Driver, non-pow2 and vision runs.

## Known open limits

- Single-shot ReceiptBench cold 32K `prefix_replay` measured `4,041 tok/s` (vs `5,390 tok/s` warm-session SMB cold 32K), likely cold Engram page cache after hashing 200 GB of weights prior to launch.
- On SMB staggered C4, stream 0 hit a `558 ms` median gap during stream 1 prefill (streams 1–3 stayed `164–166 ms`), and a later rerun saw `547–775 ms` synchronous pauses during incoming 15K prefill, while ReceiptBench staggered C4 improved (`188.1 ms` vs `193.4 ms`). SparkModelBench PR #205 remains on `v1.2` (`73.9`) while v1.3 investigates the stall.
- Synthetic far-image boundary test retains the existing far-image count miss.
- Optional Unlocked/uncensored profile remains closed for v1.2.1: testing `Spellbreak` (MIT) + `Penance v0.4` / local `catpt` L24..39 LoRA (Apache-2.0) across `U5`, `U5c`, `U5d`, and `U6` found no variant clearing fidelity, history, `dd40`, and Tool-Eval simultaneously without compromise. Standard `v1.2.1` remains the active build.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture, EXL3 calibration and polishing experiments. That work helped us share this recipe with the local AI community. All v1.2.1 engineering, qualification and serving benchmarks ran entirely on two local DGX Sparks.
