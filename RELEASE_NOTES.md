# BeastLlama 1.9.1 for DeepSeek V4.1 Flash 1214

**Benchmarks matter, but how a model feels in your hands matters more.** BeastLlama **v1.9.1** is the pure-exact public release rolling up **v1.6 through v1.9.1** on the unchanged v1.0 StageB EXL3 weights, unchanged `v15_ub06` Unlocked overlays, all 384 routed experts (zero runtime expert pruning), `TF_RDMA_F16=0`, and native DSpark K4 speculative decoding.

[Install or switch profiles](README.md#quick-start-on-two-dgx-sparks) · [Weights (v1.0)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Unlocked overlays (HF)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/main/unlocked/v15_ub06) · [Build from source](engine/README.md) · [Credits](CREDITS.md) · [ReceiptBench PR #32](https://huggingface.co/datasets/receiptbench/results/discussions/32) · [v1.5.1 release](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.5.1)

## What changed from v1.5.1 to v1.9.1

Cumulative delta over `v1.5.1` adds **11 files**, removes **0 files**, and modifies **29 files** (`1,190 -> 1,201` verified files; `44` CUDA fatbins, all clean of `discard.global.L2`, `679/679` ARM64 `zig build test` passing).

1. **Split-tier direct NVMe prompt cache (`v1.6` / `v1.7` / `v1.7.1`):** adds `BL16SNP1` Wyhash64 eviction spill to 64 GiB NVMe (`--prompt-cache-gib 0.25 --learn --learn-gib 64`, `TF_DS_NVME_SPILL=1`, `TF_DS_NVME_SPILL_MIN_TOKENS=65536`, `TF_DS_V17_NVME_DIRECT=1`) with shorter-snapshot disk-recall fallback (`Store.recall`).
2. **Engram scratch alias (`v1.7.1`, `TF_DS_V17_ENGRAM_ALIAS=1`):** frees **`746,586,112` bytes (~712 MiB) per Spark** of arena memory (`xd`/`xy` alias verified temporally disjoint).
3. **L2 prefetch, bus pacing, CPU pinning and graph cap (`v1.8` + `v1.9` K0 fix):** enables `TF_DS_GRAPH_CAP=128`, `TF_DS_L2PF_{O,F,X}_MB=6/10.75/9`, `TF_DS_L2PF_PACE_GBPS=200`, `TF_DS_V17_L2PF_O_LATE=1`, `TF_DS_V17_BUS_PIECES=4`, `TF_DS_V17_BUS_LEAD_US=18`, and `TF_DS_V18_ENGINE_CPU=19` (plus the K0 pacing clamp fix in `dsv41_ops.cu`).
4. **Pure-exact default configuration (root causes fixed during ReceiptBench qualification):**
   - `TF_DS_V19_IDLE_BUNDLE=0` + `TF_DS_V17_ADMIT_COALESCE_MS=0`: eliminates cross-prompt global FP8 activation quantization (`rotHsmQuantGlobalE4m3`), restoring `C8`-vs-`C1` batch parity from `0.8525`/`0.8213` to **`1.0000`** (`145/145`, `0/16` uncached content+reasoning diffs).
   - `TF_DS_W3_LINEAR=0` (with `TF_DS_V17_RB_DECODE=0`, `TF_DS_V19_ATTN_CUDA=0`, `TF_DS_V18_BLOCK_VERIFY=0`): isolates and eliminates a deterministic `TC-98`/`TC-108` Tool-Eval hardmode regression (`0/100` with `W3_LINEAR=all, RB_DECODE=0` -> **`100/100`** with `W3_LINEAR=0, RB_DECODE=0`).
5. **Opt-in experimental kernels retained (OFF by default):** `dsv41_attn_decode.fatbin` (`TF_DS_V19_ATTN_CUDA=1`, `TF_DS_V19_ATTN_CUDA_SP=0|1|2|4|8`), `dsv41_w3_glinear.fatbin` (`TF_DS_W3_LINEAR=all`), and `dsv41_rb_decode.fatbin` (`TF_DS_V17_RB_DECODE=1`).

## Official ReceiptBench 0.4.1 (`46/46 PASS`, `level: valid`)

| Metric | `v1.5 Unlocked` (PR #28) | **`v1.9.1 Unlocked` (PR #32)** | Delta |
| --- | ---: | ---: | ---: |
| Run ID | `2090e152` | **`563d820f`** | pure-exact |
| C1 draftable (tok/s) | 64.12 | **64.93** | +1.3% |
| C1 adversarial (tok/s) | 44.59 | **44.51** | -0.2% |
| C4 aggregate (tok/s) | 98.06 | **99.46** | +1.4% |
| C8 aggregate (tok/s) | 120.04 | **123.04** | +2.5% |
| TTFT p50 / p95 (ms) | 396.0 / 3,114.7 | **386.0 / 3,068.9** | -10 / -46 ms |
| ITL p99 C1 / p95 C8 (ms) | 77.93 / 175.70 | **77.81 / 172.75** | faster |
| Staggered C4 max gap (ms) | 188.10 | **196.22** (worst `197.10`) | +8.1 ms |
| 32K cold prefill (tok/s) | 4,511.2 | **4,817.4** | +6.8% |
| 32K replay TTFT (ms) | 99.3 (64.1x) | **98.9 (60.28x)** | parity=true |
| Fidelity NLL | 1.6245 | **1.6245** | identical |
| `C8`-vs-`C1` batch parity | 1.0000 | **1.0000** (`145/145`) | exact |
| Tool-Eval ON (109) | 96 (0 warn) | **96 (0 warn)** | gate PASS |
| Tool-Eval OFF (109) | 86 (1w `TC-74`) | **86 (1w `TC-74`)** | 0 security warn |
| Vision / 1M Context | 3/3 / pass | **3/3 / `1,048,528` (200/400)** | pass |
| Errors / trunc / kernel err | 0 / 0 / 0 | **0 / 0 / 0** | clean |

## Honest known limitations

- **Staggered C4 max gap:** `196.22 ms` median (`197.10 ms` worst across 3 repeats; `p99_itl 173.3 ms`) vs `188.10 ms` on `v1.5 Unlocked`, staying under `200 ms` with `0` errors and `0` thermal slowdowns.
- **GB10 C8 power cap:** `provenance/thermal.json` recorded `clock_events: ["sw_power_cap"]` only at C8 (`peak 82 C`, `thermal_slowdown: false`, normal GB10 75 W envelope).
- **Opt-in experimental paths:** `TF_DS_V19_ATTN_CUDA=1`, `TF_DS_V19_IDLE_BUNDLE=1`, and `TF_DS_W3_LINEAR=all` increase raw C4/C8 peak throughput in some workloads, but remain OFF by default because `IDLE_BUNDLE=1` breaks cross-prompt FP8 batch parity and `W3_LINEAR=all` regressed `TC-98`/`TC-108` Tool-Eval hardmode.
- **`v1.5 Unlocked` residual bare-trigger civic reflex & `no_think` `TC-74`:** unchanged from `v1.5` (`v15_ub06` overlay bytes are identical).

## Release assets and SHA-256

| Artifact | SHA-256 |
| --- | --- |
| `beastllama-1214-linux-arm64-v1.9.1.tar.gz` | `aadbbe6301e27e58b115cd97aef1ca12d9c750e7fb86c9fd9b1a1ae79b870a86` |
| `tensorfold-native` (rank 0) | `b854150216813ded4e7bcb5afc2a70e4e2d1e721969d8093197348669450bf78` |
| `tf-dsv41-lanes` (rank 1) | `5d5138d6819d6a479baeb64e32a59b1c10d1505fc76f3509cbcf7dde4a07519f` |
| `engine/beastllama-v191.patch` | `32d4a8317f0d20adc9271046e46eecda313718c70d78e412d330ddb840b37082` |
| `engine/source.sha256` (`1,201` files) | `85a4c6da98acbe8b8ff5074d3f6f52f37d1382b678c4b9e4362dddd9f17c785b` |
| `engine/fatbins.sha256` (`44` fatbins) | `778cdacf1ed6479881ec41e38c54e7c348240220edb7134f6ba1fa3797f01fc6` |
| `serve/v15.env` | `c8e0a8e0b674e3c701a940daab2fc483265513f49874d24ec24e00a7f34a77e5` |
| `serve/rank.sh` | `0aeeaa1a9e19f02ed6879b4f4638daaeb1554b05b7a99db89d37e1c822b95992` |
| `rank0of2-v15_ub06.ovl` (`v1.5` release) | `af18b969ff18e862bddebbfd440500456fd0f99cdf408b22825a2b67c62a0306` |
| `rank1of2-v15_ub06.ovl` (`v1.5` release) | `b518d49db336b33f32d588eccbd22c3df453d7723ff5cd8947dbf69676d5b9ba` |

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU cloud compute behind our speculative drafter training, teacher capture, and EXL3 precision calibration and polishing. Your support helps us share BeastLlama freely with the local AI community. All v1.5–v1.9.1 builds, official ReceiptBench 0.4.1 runs, and live checks executed on two local DGX Sparks.
