![BeastLlama. DeepSeek V4.1 Flash on two DGX Sparks with TP=2](assets/beastllamaheader.jpg)

# BeastLlama-dsv41-1214-v1.2.1

Run DeepSeek V4.1 Flash 1214 on **two NVIDIA DGX Sparks** with the **BeastLlama SuperV2 StageB EXL3** checkpoint and our **TensorFold v1.2.1** engine. All **384 routed experts** stay intact in every layer (six routed plus the shared expert per token). Native vision and native DSpark K4 speculative decoding are enabled.

**Benchmarks are important, but user experience is paramount.** v1.2.1 fixes a compiler regression introduced in v1.2 when `tf_ds_add2_bf16_bf16_kernel` was added to `dsv41_ops.cu` (which caused host `nvcc 13.0` to recompile all 64 hot decode/draft kernels). By isolating that kernel in standalone CUDA 13.3 `engram_bf16.cubin`, restoring `dsv41_ops.fatbin` byte-identical to v1.1 (CUDA 13.3.73), and removing dead `3.91 MB` `dsv41_x3gm3_nvf4.fatbin`, **v1.2.1 beats both v1.0 and v1.2 across ReceiptBench decode, concurrency, TTFT, ITL, staggered C4 gap, and 32K replay**, passes **`47/47` ReceiptBench `exact`-division checks** (`1,048,526` ctx probed, both ranks, weights hashed), keeps **`12/12` SparkModelBench quality**, **`24/24` needles**, **`40/40` daily tasks (`0` unsafe writes)**, **+0.000000 NLL parity**, and adds opt-in `TF_DS_RANK_OVERLAY` (`0` cost when unset).

[Model card and weights (v1.0)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Runtime kit (v1.0)](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.0) · [v1.2.1 release notes](RELEASE_NOTES.md) · [Credits](CREDITS.md)

## Quick start on two DGX Sparks

Use a clean pair with a working two-rail RoCE link with IPv4 addresses on both rails. On the **first Spark**, replace `user@WORKER_FABRIC_IPV4` with your SSH user and the **second Spark's private fabric IPv4 address**. Confirm passwordless SSH works first.

```bash
git clone --branch v1.2.1 --depth 1 https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama.git
cd DeepSeek-V4.1-Flash-1214-BeastLlama
python3 quickstart.py user@WORKER_FABRIC_IPV4
```

The helper checks both machines, downloads the unchanged **v1.0** weights and runtime kit plus the rebuilt **v1.2.1** ARM64 engine, prepares both rank caches, copies worker files and starts the pair from `~/beastllama-1214-v1.2.1` on each Spark (leaving any existing `v1.0`, `v1.1` or `v1.2` installation intact for rollback). First setup downloads **over 417 GB** of model data.

**Connect a chat app on the first Spark**

| Setting | Value |
| --- | --- |
| Display name | `BeastLlama-dsv41-1214-v1.2.1` |
| OpenAI-compatible base URL | `http://127.0.0.1:8899/v1` |
| API model ID | `BeastLlama-dsv41-1214` |

Keep the API on loopback. The shorter API ID preserves client compatibility.

- **Before downloading**, append `--check` for a preflight. Append `--stop` to stop just this v1.2.1 deployment.
- **Both nodes** need Python 3.10+, rsync, Docker with NVIDIA GPU support, working RDMA and access to the NVIDIA container registry. The first Spark also needs Git and SSH. Use a private network.
- **Free space for first setup** is about 640 GB on the first Spark and 320 GB on the second, plus 40 GB each for the image if missing.
- **After startup**, run `curl --noproxy '*' -fsS http://127.0.0.1:8899/health` on the first Spark. Check for `status` = `ok`, `warming` = `false` and the expected model ID. Keep real tool actions permissioned.

### Upgrading from v1.2, v1.1 or v1.0

You do **not** need to re-download the 417 GB weights, Engram tables or runtime kit:

1. Stop your running v1.2, v1.1 or v1.0 pair cleanly and confirm both GPUs and ports are idle.
2. Download and verify `beastllama-1214-linux-arm64-v1.2.1.tar.gz` against [`runtime/linux-arm64.sha256`](runtime/linux-arm64.sha256). The archive is rooted at `build/`, so run `tar -xzf beastllama-1214-linux-arm64-v1.2.1.tar.gz -C /path/to/new-dir`.
3. Point `BUILD=/path/to/new-dir/build` and run `serve/rank.sh` from this v1.2.1 checkout (`v12.env`, `--prompt-cache-gib 0.75`), keeping your existing `MODEL`, `KIT`, `RANK_DIR`, `ENGRAM`, fabric settings and `/opt/wave44.cubin` mount (see [serve/README.md](serve/README.md)). Keep `v1.2` or `v1.1` around as your rollback.

### Try a first chat

```bash
curl --noproxy '*' --fail-with-body -sS http://127.0.0.1:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"BeastLlama-dsv41-1214","messages":[{"role":"user","content":"What is 17 times 23? Answer with the number only."}],"temperature":0,"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

Look for `391` in the response. If the request fails, see [common setup issues](TROUBLESHOOTING.md).

## What changed in v1.2.1

v1.2.1 preserves all v1.2 prefill and reliability wins (exact same StageB EXL3 weights, all 384 routed experts, 1M configured context, native vision, DSpark K4, 8 concurrent slots, 768 MiB prompt cache per rank, `TF_R32_ATTN=0`) while fixing the v1.2 compiler regression and cleaning up packaging:

- **Restored CUDA 13.3.73 `dsv41_ops.fatbin` (exact v1.1 bytes, `542a7b971349...`):** splits `tf_ds_add2_bf16_bf16_kernel` into standalone CUDA 13.3 `engram_bf16.cubin` (48 regs, 0 spills), eliminating the +0.6 to +1.7 ms/round decode and +7 to +11 ms short-TTFT regression from host `nvcc 13.0` register shifts.
- **Removed dead `3.91 MB` `dsv41_x3gm3_nvf4.fatbin` (`41 -> 40` fatbins):** dropped from `kernels.zig` and `zig/build/cuda.zig`; `TF_DS_X3GM_NVF4=1` fails closed with `error.Nvf4Disabled`.
- **Opt-in `TF_DS_RANK_OVERLAY` (`weights.zig`):** loads read-only `TFDSRK01` delta overlays over sealed base rank caches for zero-copy profile experiments (`0` cost and no file opened when unset).

## How v1.2.1 performed vs v1.2 and v1.0

Measured on two local DGX Sparks (GB10, TP=2, stock clocks, dual-rail RoCE, `xhigh` effort). ReceiptBench `0.4.0` run `0d4bf7fd` passed **`47/47` checks (`valid`, exact division, `1,048,526` ctx probed, both ranks, `43` weight files hashed)**.

| Workload | v1.0 (`c66a`) | v1.2 (`d03ce568`) | **v1.2.1 (`0d4bf7fd`)** |
| --- | ---: | ---: | ---: |
| ReceiptBench C1 draft / adv (tok/s) | 63.18 / 43.95 | 62.84 / 43.02 | **63.64 / 44.05** |
| ReceiptBench C4 / C8 agg (tok/s) | 100.48 / 122.40 | 98.64 / 119.68 | **100.96 / 123.12** |
| ReceiptBench TTFT p50 / p95 (ms) | 392.0 / 2,996.9 | 403.0 / 3,039.1 | **391.0 / 2,977.2** |
| ReceiptBench ITL p99 C1 / p95 C8 (ms) | 78.14 / 196.49 | 80.12 / 196.52 | 79.25 / **192.24** |
| ReceiptBench staggered C4 gap / wall | 195.4 ms / 35.0 s | 193.4 ms / 33.9 s | **188.1 ms / 33.3 s** |
| ReceiptBench 32K replay / speedup | 102.0 ms / 73.29x | 102.3 ms / 62.83x | **96.3 ms / 73.82x** |
| ReceiptBench spread / peak temp | 1.67% / 84C | 3.65% / 83C | **1.45% / 81C** |
| ReceiptBench Tool-Eval OFF / ON | 94 / 93 | 94 / 93 | **94 / 93** |
| ReceiptBench NLL / ctx probed / division | 1.625388 / 1,048,527 / exact | 1.625388 / 131,067 / undisclosed | **1.625388 / 1,048,526 / exact** |
| SMB quality / needles | 12/12 / 24/24 (117.8 s) | 12/12 / 24/24 (103.1 s) | **12/12 / 24/24 (104.0 s)** |
| SMB cold prefill 32K / 64K / 262K | 4,025 / 4,213 / 4,266 | **5,441 / 5,367 / 5,158** | **5,390 / 5,342 / 5,082** |
| SMB decode code / prose / struct | 72.7 / 48.7 / 127.3 | 72.7 / 48.8 / 136.9 | 72.3 / 48.7 / **137.3** |
| SMB concurrency C1 / C2 / C4 / C8 | 53.7 / 74.5 / 102.2 / 138.2 | 54.6 / 75.3 / 102.3 / 137.6 | 53.0 / **81.3** / 101.4 / **141.4** |
| Prompt NLL (short / 32K / all, 0 nf) | 1.302225 / 0.558421 / n/a | 1.302225 / **0.558402** / **0.876831** | **1.302225 / 0.558402 / 0.876831** |
| Daily work checks / non-pow2 + cancel | 40/40 (0) / n/a | 40/40 (0) / 8/8 (0.59 s) | **40/40 (0) / 8/8 (0.51 s)** |

Note: ReceiptBench single-shot cold 32K `prefix_replay` measured `4,041 tok/s` (`v1.2`: `4,468`, likely cold Engram page cache after hashing 200 GB of weights right before the run); SMB warm-session cold 32K measured `5,390 tok/s`. On SMB staggered C4, stream 0 hit a `558 ms` median gap while stream 1 prefilled (streams 1–3 stayed `164–166 ms`), whereas ReceiptBench staggered C4 improved (`188.1 ms` vs `193.4 ms`). Zero errors, Xids or OOM kills across all runs.

### Where it still falls short

- **Redaction timeout:** expected to remain near ~300 s (solo decode speed is essentially flat vs v1.1).
- **Staggered C4:** ReceiptBench `0.4.0` improved to **`188.1 ms` max gap / `33.3 s` wall** (vs `v1.2` `193.4 ms / 33.9 s`). On SparkModelBench, stream 0 hit a `558 ms` median gap during stream 1 prefill (streams 1–3 stayed `164–166 ms`), and a later rerun saw `547–775 ms` synchronous pauses across streams 0–2 during incoming 15K prefill, so SparkModelBench PR #205 remains on `v1.2` (`73.9`) while v1.3 investigates the stall.
- **Vision far-image boundary:** retains the existing far-image count miss in the synthetic stress test.
- **Tool safety:** keep real actions permissioned and require confirmation for writes, messages or transactions.
- **Scope:** full 1M-token accuracy, full-workday reliability and four-Spark equivalence remain unverified.
- **Separate tracks:** an optional zero-compromise uncensored/unlocked profile, gated fast attention (`>=2,048` rows), `GU`-only NVFP4 testing and a stronger speculative drafter are **not** included in v1.2.1.

## Manual setup

Follow the same prerequisites and model downloads as v1.0/v1.1:

1. **Download and verify the v1.0 weights and Engram files** (`--revision v1.0` from `randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama`, and native shards 47–48 from `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `8108c1f477ea07125394e8be834696f6f9b13cfe`).
2. **Download and verify the v1.0 runtime kit** (`beastllama-1214-runtime-v1.0.tar.gz` against `runtime/archive.sha256`, 258 kit files).
3. **Build the v1.2.1 engine** with [`engine/prepare.py`](engine/prepare.py) and [`engine/build.sh`](engine/build.sh) (see [engine/README.md](engine/README.md)). Reconstructs **1,189** files from pinned TensorFold 1.0.2 + `beastllama-v121.patch`, compiles standalone `engram_bf16.cubin` and **40** embedded CUDA fatbins.
4. **Prepare both ranks** (unchanged from v1.0; see [prepare/README.md](prepare/README.md)).
5. **Start both nodes** with [`serve/rank.sh`](serve/rank.sh) and [`serve/v12.env`](serve/v12.env) (see [serve/README.md](serve/README.md)).

## Contributing and attribution

Report exact source/runtime hashes, hardware, prompt lengths, cache state and observed results when sharing changes. Omit private conversations and credentials. See [credits and licenses](CREDITS.md), [the engine notice](engine/NOTICE) and [the release notes](RELEASE_NOTES.md).

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture, EXL3 calibration and polishing experiments. It helped us share this work with the local AI community. All v1.2.1 engineering, qualification and serving benchmarks ran entirely on two local DGX Sparks.
