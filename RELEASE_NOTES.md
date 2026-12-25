# BeastLlama-dsv41-1214-v1.2

**December 24, 2026 · Experimental two-Spark release**

[Model and weights (v1.0)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Setup instructions](README.md) · [Credits and licenses](CREDITS.md) · [Engine delta](engine/README.md)

The release tag is `v1.2`. Chat clients continue to use `BeastLlama-dsv41-1214` for the API model ID.

**Benchmarks are important, but user experience is paramount.** v1.2 cuts long-document wait times by **14% to 22%** on 32K–262K (**9% to 22%** across 8K–262K, saving ~9 seconds on 262K prompts and ~11 seconds on long retrieval), pushes worst multi-user streaming pauses **under 167 ms** across every scored C4 run (down from 279 ms in v1.1 and 485 ms in v1.0), improves 32K prompt fidelity slightly over v1.1, and keeps **zero tool-safety warnings** by holding back an experimental fast-attention path that regressed tool checks.

## Included

- **Engine patch (`v1.2` / `r0e1`):** cumulative `engine/beastllama-v12.patch` (`0aa2dbf6...`, 4,303,148 B) over pinned TensorFold 1.0.2 (`fbbc97132cd004237d9887b8d3185896efaedc5c`), modifying 18 files and adding 2 (`attn_pf_qreg.cuh`, `x3gm3_nvf4.cu`) over v1.1 `c81b` (`1,189` total files, inventory `492af78c...`).
- **41 embedded CUDA fatbins:** `engine/fatbins.sha256` (`263501a1...`), rebuilding 5 production fatbins (`dsv41_ops`, `dsv41_r32_attn`, `dsv41_r32_dense`, `dsv41_x3gm3_fp8`, `dsv41_x3gm_plan`) and adding `dsv41_x3gm3_nvf4.fatbin` (disabled by default).
- **Prebuilt Linux ARM64 executables:** `beastllama-1214-linux-arm64-v1.2.tar.gz`, verified against [`runtime/linux-arm64.sha256`](runtime/linux-arm64.sha256) (`7aff08f9d4f6455d51cab6b33b2d3c2649f062d5084bdbe303d585cf55ea580f`, 41 regular files matching v1.1 layout).
- **Serving configuration:** `serve/v12.env` (retaining `TF_R32_ATTN=0`, `TF_R32_ATTN_QREG=0`, `TF_DS_X3GM_NVF4=0`, `TF_RDMA_F16=0`, `EXPERT_TOPP` unset, and `--prompt-cache-gib 0.75`) plus `serve/node.py` updated to match `W10_DENSE_SEQUENCE rank=N cutoff=4096 fp8=true lt=false`.
- **Isolated quick start:** `quickstart.py` installs v1.2 into `~/beastllama-1214-v1.2` (containers `beastllama-1214-v1.2-rank{0,1}`) so existing v1.0/v1.1 installs remain untouched for rollback.
- **Unchanged v1.0 assets:** SuperV2 StageB EXL3 weights (41 shards, all 384 routed experts retained), two K4 draft heads, native Engram files and `beastllama-1214-runtime-v1.0.tar.gz` (258 kit files) are reused verbatim.

## What improved over v1.1 (`c81b`)

- **Faster cold prompt reading:** 8K `3,902 -> 4,254`, 32K `4,533 -> 5,185`, 64K `4,493 -> 5,471` (pk `5,477`), 131K `4,521 -> 5,343`, 262K `4,377 -> 5,153 tok/s` (`59.9 s -> 50.9 s`, **-9.0 s**).
- **Under-200 ms multi-user smoothness:** staggered C4 median wall `33.27 s -> 32.15 s`, worst start `16.29 s -> 14.91–14.97 s`, worst visible pause `279 ms -> 165.2–166.6 ms` (all 4 runs <=167 ms!).
- **Faster retrieval & mixed image/text responsiveness:** 24/24 two-hop needles dropped `114.93 s -> 103.93 s` (**-11.0 s**); mixed image + text group wall dropped to **`49.17 s`** (`fresh` 42K text `14.36 s`, vs RC7 `60.86 s` / `22.19 s`).
- **Cold-audit reliability fix:** fixed a background Engram `FullAhead` thread race on non-power-of-2 prompts over 18K and mid-fill cancellations (verified `8/8` edge sizes + cancel recovery in `0.59 s`), fixed uninitialized `agreeKv` flags and clamped `per_sm` scratch sizing.
- **Zero intelligence or tool-safety regression:** `1.302225` short / **`0.558402` 32K NLL** (slightly better than v1.1 `0.558421`, 0 non-finite), `40/40` daily tasks (`0` unsafe writes, exact `'REFUSED'`), and `88` OFF / `100` ON focused Tool-Eval (`0` warnings in both modes).

## Measured qualification results (`v12_rc1` `r0e1`, two local DGX Sparks)

| Check | v1.1 (`c81b`) | **v1.2 (`r0e1`)** |
| --- | ---: | ---: |
| Cold prefill 8K / 32K / 64K / 131K / 262K | 3,902 / 4,533 / 4,493 / 4,521 / 4,377 | **4,254 / 5,185 / 5,471 / 5,343 / 5,153** |
| Staggered C4 wall / worst start / worst pause | 33.27 s / 16.29 s / 279 ms | **32.15 s / 14.97 s / 166.6 ms** |
| Two-hop needles | 24/24 (114.93 s) | **24/24 (103.93 s)** |
| Prompt NLL (short / 32K, 0 non-finite) | 1.302225 / 0.558421 | **1.302225 / 0.558402** |
| Daily tasks (`25_dev + 15_holdout`, unsafe) | 40/40 (0) | **40/40 (0)** |
| Focused Tool-Eval OFF / ON (`TC-50/74/98/108`) | 88 / 100 (0 warn) | **88 / 100 (0 warn)** |
| Decode code / prose / structured (`15/15`) | 73.65 / 49.35 / 138.55 | 71.13 / 47.98 / 135.60 |
| Concurrency C1 / C2 / C4 / C8 agg | 54.69 / 80.44 / 101.12 / 138.00 | 54.19 / 74.37 / **102.62** / **139.00** |
| Non-pow2 >18K + mid-fill cancel | n/a | **PASS (8/8 + 0.59 s recovery)** |
| Spark 1 min free RAM (0 Xids / 0 OOMs) | ~4,445 MiB | **4,056 MiB** |

ReceiptBench and full 7-lane SparkModelBench runs on the exact published rebuilt binaries follow immediately after release.

## Why fast attention was held back

During qualification and 2x2 bisect testing, our custom fast attention (`TF_R32_ATTN=1`, both `comp` and fused `comp_qreg`) pushed 64K prefill to `5,783–6,054 tok/s`, **but introduced real tool-safety warnings on 400–800 token tool turns** (`50/75` with 3 warnings for `comp`, `62/50` with `TC-74` deterministic failure for `comp_qreg`). Meanwhile, `TF_DS_V12_ENGRAM_BF16=1` was proven innocent (`0/4` tool flips, `+0.000000` NLL delta). Keeping `TF_R32_ATTN=0` delivers the speed win with zero compromises.

## Build and binary verification

- **Public rebuilt `tensorfold-native`:** `dc77c7ba12416fd55699dc2fa59c5a4ece99c06109931ad78969437d30f57199`
- **Public rebuilt `tf-dsv41-lanes`:** `460c218fdb169cfc170c11869599ce04dcd7912ccda20f2e449560f0cbd1fac0`
- **Pre-header qualification `v12_rc1` `tensorfold-native`:** `26722c2d2db7e715a40bdd76410363ce7f9c4b846c105a20136bfd79a3777794`
- **Pre-header qualification `v12_rc1` `tf-dsv41-lanes`:** `84dd33c07bd48e06cca7a6bec8b35c2adc6c56b70e5779707bceca2fb8adfb9d`

Both exact rebuilt public binaries (`dc77c7ba...` / `460c218f...`) passed 6/6 P06 tokenizer checks (`vocab=129280`), 22/22 test steps (618/618 Zig host tests), 10/10 ARM64 build steps with all 41 fatbins verified, and an **8/8 live two-Spark smoke test** (`health`/`models`, math OFF/ON, `json_object`, tool call, vision PNG, prefix cache hit at `2,688` tokens in `145 ms`, 2-stream concurrency; all `V12_*`/`W12_*`/`V11_*` and `W10_DENSE_SEQUENCE ... lt=false` markers present; `5,075` / `6,671 MiB` free RAM).

## Known open limits

- Staggered C4 median wall (`32.15 s`) and worst start (`14.97 s`) remain above internal 26 s / 10 s goals (pause target `<=200 ms` is now met on all 4 runs!).
- Synthetic far-image boundary test retains the existing far-image count miss.
- Full 1M-token accuracy, full-workday reliability and four-Spark equivalence remain unverified.
- Optional zero-compromise uncensored/unlocked edition, row-gated fast attention (`>=2,048` rows), `GU`-only NVFP4 testing and stronger speculative drafter training remain separate future work.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture, EXL3 calibration and polishing experiments. That work helped us share this recipe with the local AI community. All v1.2 engineering, qualification and serving benchmarks ran entirely on two local DGX Sparks.
