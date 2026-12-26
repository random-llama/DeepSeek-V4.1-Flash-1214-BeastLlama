![BeastLlama. DeepSeek V4.1 Flash on two DGX Sparks with TP=2](assets/beastllamaheader.jpg)

# BeastLlama-dsv41-1214-v1.3

Run DeepSeek V4.1 Flash 1214 on **two NVIDIA DGX Sparks** with the **BeastLlama SuperV2 StageB EXL3** checkpoint and our **TensorFold v1.3** engine. All **384 routed experts** stay intact in every layer (six routed plus the shared expert per token). Native vision and native DSpark K4 speculative decoding are enabled.

**Benchmarks are important, but user experience is paramount.** v1.3 builds directly on v1.2.1's exact CUDA 13.3 decode/draft kernels and unlocks our row-gated R32 compressed attention kernel (`TF_R32_ATTN=1`, `TF_R32_ATTN_MODE=comp`, **`TF_R32_ATTN_MIN_ROWS=2048`**): **short tool-calling turns stay 100% on Triton** while **long prefill chunks (`>= 2,048` rows) run R32 compressed attention**. Measured directly on the exact live rebuilt v1.3 binaries, that delivers **`74.13` SparkIndex** ([SMB PR #218](https://github.com/Enntity/sparkmodelbench/pull/218), #12 of 18 TP=2 runs), **all 4 staggered C4 rounds `<= 200 ms` (`160.8–175.6 ms`)**, **5,778 tok/s @ 64K**, **5,713 tok/s @ 131K**, **5,464 tok/s @ 262K**, **24/24 needles in 97.5 s**, **`94` OFF (`0` warnings) / `94` ON (`1` warning: `TC-58`)** on ReceiptBench 0.4.1 (`46/46` local checks valid), **`40/40` daily tasks (`0` unsafe)**, and **`8/8` non-pow2 + `0.47 s` cancel**.

[Model card and weights (v1.0)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Runtime kit (v1.0)](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.0) · [v1.3 release notes](RELEASE_NOTES.md) · [Credits](CREDITS.md)

## Quick start on two DGX Sparks

Use a clean pair with a working two-rail RoCE link with IPv4 addresses on both rails. On the **first Spark**, replace `user@WORKER_FABRIC_IPV4` with your SSH user and the **second Spark's private fabric IPv4 address**. Confirm passwordless SSH works first.

```bash
git clone --branch v1.3 --depth 1 https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama.git
cd DeepSeek-V4.1-Flash-1214-BeastLlama
python3 quickstart.py user@WORKER_FABRIC_IPV4
```

The helper checks both machines, downloads the unchanged **v1.0** weights and runtime kit plus the rebuilt **v1.3** ARM64 engine, prepares both rank caches, copies worker files and starts the pair from `~/beastllama-1214-v1.3` on each Spark (leaving any existing `v1.0`, `v1.1`, `v1.2` or `v1.2.1` installation intact for rollback). First setup downloads **over 417 GB** of model data.

**Connect a chat app on the first Spark**

| Setting | Value |
| --- | --- |
| Display name | `BeastLlama-dsv41-1214-v1.3` |
| OpenAI-compatible base URL | `http://127.0.0.1:8899/v1` |
| API model ID | `BeastLlama-dsv41-1214` |

Keep the API on loopback. The shorter API ID preserves client compatibility.

- **Before downloading**, append `--check` for a preflight. Append `--stop` to stop just this v1.3 deployment.
- **Both nodes** need Python 3.10+, rsync, Docker with NVIDIA GPU support, working RDMA and access to the NVIDIA container registry. The first Spark also needs Git and SSH. Use a private network.
- **Free space for first setup** is about 640 GB on the first Spark and 320 GB on the second, plus 40 GB each for the image if missing.
- **After startup**, run `curl --noproxy '*' -fsS http://127.0.0.1:8899/health` on the first Spark. Check for `status` = `ok`, `warming` = `false` and the expected model ID. Keep real tool actions permissioned.

### Upgrading from v1.2.1, v1.2, v1.1 or v1.0

You do **not** need to re-download the 417 GB weights, Engram tables or runtime kit:

1. Stop your running pair cleanly and confirm both GPUs and ports are idle.
2. Download and verify `beastllama-1214-linux-arm64-v1.3.tar.gz` against [`runtime/linux-arm64.sha256`](runtime/linux-arm64.sha256). The archive is rooted at `build/`, so run `tar -xzf beastllama-1214-linux-arm64-v1.3.tar.gz -C /path/to/new-dir`.
3. Point `BUILD=/path/to/new-dir/build` and run `serve/rank.sh` from this v1.3 checkout (`v13.env`, `--prompt-cache-gib 0.75`), keeping your existing `MODEL`, `KIT`, `RANK_DIR`, `ENGRAM`, fabric settings and `/opt/wave44.cubin` mount (see [serve/README.md](serve/README.md)). Keep `v1.2.1` around as your rollback.

### Try a first chat

```bash
curl --noproxy '*' --fail-with-body -sS http://127.0.0.1:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"BeastLlama-dsv41-1214","messages":[{"role":"user","content":"What is 17 times 23? Answer with the number only."}],"temperature":0,"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

Look for `391` in the response. If the request fails, see [common setup issues](TROUBLESHOOTING.md).

## What changed in v1.3

v1.3 keeps every v1.2.1 CUDA 13.3 fatbin (`dsv41_ops.fatbin` `542a7b971349...`), standalone `engram_bf16.cubin` (`803a182c...`), dead-NVF4 removal, all 384 routed experts, 1M configured context, native vision, DSpark K4, 8 concurrent slots, 768 MiB prompt cache per rank, and opt-in `TF_DS_RANK_OVERLAY`, and adds one minimal change:

- **Row-gated R32 compressed attention (`r32_attn.zig`):** adds `TF_R32_ATTN_MIN_ROWS` (default `2048`). `serve/v13.env` sets `TF_R32_ATTN=1`, `TF_R32_ATTN_MODE=comp`, `TF_R32_ATTN_QREG=0`, `TF_R32_ATTN_MIN_ROWS=2048`, routing short tool turns (`< 2,048` rows) to Triton and long prefill chunks (`>= 2,048` rows) to R32 compressed attention.
- **Post-v1.2.1 script fixes included:** rolls in `main` (`0b0490b`) quickstart worker path, container name, `serve/rank.sh` overlay pass-through, and documentation fixes.

## How v1.3 performed vs v1.2.1 and v1.0

Measured on two local DGX Sparks (GB10, TP=2, stock clocks, dual-rail RoCE, `xhigh` effort) on the **exact published rebuilt v1.3 binaries** (`d34fe115...` / `adcf6fb6...`; SparkModelBench [PR #218](https://github.com/Enntity/sparkmodelbench/pull/218), upstream `354160e`). Daily tasks, non-pow2, and mixed vision are from identical-logic `v1.3a leg1` (unit-test-only diff).

| Workload | v1.0 (`c66a`) | v1.2.1 (`0d4bf7fd`) | **v1.3 (live rebuilt)** |
| --- | ---: | ---: | ---: |
| SparkIndex (same `354160e` board) | 72.72 | n/a | **74.13** (#12/18) |
| SMB cold prefill 64K (tok/s) | 4,213 | 5,342 | **5,778** (pk 5,806) |
| SMB cold prefill 131K (tok/s) | 4,335 | n/a | **5,713** |
| SMB cold prefill 262K (tok/s) | 4,266 | 5,082 | **5,464** (48.0 s) |
| SMB staggered C4 worst gap (wall) | 485 ms (33.9 s) | 547–775 ms | **160.8–175.6 ms (31.4 s)** |
| SMB needles (24/24) | 117.8 s | 104.0 s | **97.5 s** |
| SMB decode code / prose / struct | 72.7 / 48.7 / 127.3 | 72.3 / 48.7 / 137.3 | **72.9 / 48.8 / 138.6** |
| SMB concurrency C1 / C2 / C4 / C8 | 53.7 / 74.5 / 102.2 / 138.2 | 53.0 / 81.3 / 101.4 / 141.4 | **54.5 / 80.6 / 104.3 / 141.8** |
| Tool-Eval 109 Hard Mode OFF / ON | 94 / 93 | 94 / 93 | **94 (0w) / 94 (1w: TC-58)** |
| RB 32K cold prefill / replay | n/a | 4,041 / 96.3 ms | **5,086 / 102.8 ms** |
| Prompt NLL (short / 32K / all, 0 nf) | 1.302225 / 0.558421 / n/a | 1.302225 / 0.558402 / 0.876831 | **1.302225 / 0.558567 / 0.876926** |
| Daily work checks (`40`, 0 unsafe) | 40/40 | 40/40 | **40/40** (`leg1`) |
| Non-pow2 (`8/8`) + mid-fill cancel | n/a | 8/8 (0.51 s) | **8/8 (0.47 s)** (`leg1`) |
| Mixed heavy vision + text (42K fresh) | n/a | n/a | **47.6 s** (13.5 s fresh, `leg1`) |

### Where it still falls short

- **ReceiptBench 0.4.1 local bundle (`0d2b3e70`, `46/46` valid):** verified locally with smoothness telemetry (`C1/C4/C8 = 63.1 / 43.9 | 100.5 | 122.2`, `NLL 1.625388`, `staggered C4` median `191.3 ms / 32.5 s`, `vision 3/3`, `batch parity 192/192`), **not yet uploaded** because `--context-window` was omitted (context probe skipped). v1.2.1's `0d4bf7fd` remains live on [receiptbench.dev](https://receiptbench.dev/run/0d4bf7fd-36ec-4ca5-9588-d00760c4c1a4).
- **Peak burst latency under C8:** ReceiptBench 0.4.1's new SSE smoothness observer measured `draftable C8` `itl_chunk_max = 658.9 ms` (`itl_p99 = 290.0 ms`, vs `adversarial C8` `257.7 ms`) alongside `GRAPH_CAP=64` evictions and Linux kernel memory-compaction pressure at `94%` unified RAM occupancy. Locking `>= 5 GiB` free RAM and lossless decode acceptance are top of `v1.4`.
- **Redaction timeout:** `statement-redact` passed all work checks in `304.5 s` (4.5 s over the 300 s conversation cap).
- **Vision far-image boundary:** retains the existing far-image count miss in the synthetic stress test.
- **Tool safety:** keep real actions permissioned and require confirmation for writes, messages or transactions.
- **Scope & separate tracks:** full 1M-token accuracy, full-workday reliability and four-Spark equivalence remain unverified. `TF_R32_ATTN_QREG=1`, `GU`-only NVFP4, fused `3-term mxf4nvf4 Q@K` (killed: register spills) and weight-level uncensored/unlocked profiles (`Spellbreak + Penance/U6`, parked) are **not** enabled in v1.3.

## Manual setup

Follow the same prerequisites and model downloads as v1.0/v1.1/v1.2.1:

1. **Download and verify the v1.0 weights and Engram files** (`--revision v1.0` from `randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama`, and native shards 47–48 from `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `8108c1f477ea07125394e8be834696f6f9b13cfe`).
2. **Download and verify the v1.0 runtime kit** (`beastllama-1214-runtime-v1.0.tar.gz` against `runtime/archive.sha256`, 258 kit files).
3. **Build the v1.3 engine** with [`engine/prepare.py`](engine/prepare.py) and [`engine/build.sh`](engine/build.sh) (see [engine/README.md](engine/README.md)). Reconstructs **1,189** files from pinned TensorFold 1.0.2 + `beastllama-v13.patch`, compiles standalone `engram_bf16.cubin` and **40** embedded CUDA fatbins.
4. **Prepare both ranks** (unchanged from v1.0; see [prepare/README.md](prepare/README.md)).
5. **Start both nodes** with [`serve/rank.sh`](serve/rank.sh) and [`serve/v13.env`](serve/v13.env) (see [serve/README.md](serve/README.md)).

## Contributing and attribution

Report exact source/runtime hashes, hardware, prompt lengths, cache state and observed results when sharing changes. Omit private conversations and credentials. See [credits and licenses](CREDITS.md), [the engine notice](engine/NOTICE) and [the release notes](RELEASE_NOTES.md).

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture, EXL3 calibration and polishing experiments. It helped us share this work with the local AI community. All v1.3 engineering, qualification and serving benchmarks ran entirely on two local DGX Sparks.
