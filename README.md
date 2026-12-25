![BeastLlama. DeepSeek V4.1 Flash on two DGX Sparks with TP=2](assets/beastllamaheader.jpg)

# BeastLlama-dsv41-1214-v1.2

Run DeepSeek V4.1 Flash 1214 on **two NVIDIA DGX Sparks** with the **BeastLlama SuperV2 StageB EXL3** checkpoint and our **TensorFold v1.2 (`r0e1`)** engine. All **384 routed experts** stay intact in every layer (six routed plus the shared expert per token). Native vision and native DSpark K4 speculative decoding are enabled.

**Benchmarks are important, but user experience is paramount.** Every change in v1.2 was judged on what you actually feel waiting for a reply: faster reading of long documents and codebases (**+14% to +22%** on 32K–262K, **+9% to +22%** across 8K–262K, **up to 5,477 tok/s** at 64K), **steady, smooth streaming under four concurrent heavy requests (worst pause down to 165–167 ms, vs 279 ms in v1.1 and 485 ms in v1.0)**, **11 seconds faster** long-context retrieval, **zero tool-safety regressions** (we held back an experimental fast-attention path that scored faster but caused tool warnings), and **zero re-downloads** for existing v1.0 or v1.1 users.

[Model card and weights (v1.0)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Runtime kit (v1.0)](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.0) · [v1.2 release notes](RELEASE_NOTES.md) · [Credits](CREDITS.md)

## Quick start on two DGX Sparks

Use a clean pair with a working two-rail RoCE link with IPv4 addresses on both rails. On the **first Spark**, replace `user@WORKER_FABRIC_IPV4` with your SSH user and the **second Spark's private fabric IPv4 address**. Confirm passwordless SSH works first.

```bash
git clone --branch v1.2 --depth 1 https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama.git
cd DeepSeek-V4.1-Flash-1214-BeastLlama
python3 quickstart.py user@WORKER_FABRIC_IPV4
```

The helper checks both machines, downloads the unchanged **v1.0** weights and runtime kit plus the rebuilt **v1.2** ARM64 engine, prepares both rank caches, copies worker files and starts the pair from `~/beastllama-1214-v1.2` on each Spark (leaving any existing `v1.0` or `v1.1` installation intact for rollback). First setup downloads **over 417 GB** of model data.

**Connect a chat app on the first Spark**

| Setting | Value |
| --- | --- |
| Display name | `BeastLlama-dsv41-1214-v1.2` |
| OpenAI-compatible base URL | `http://127.0.0.1:8899/v1` |
| API model ID | `BeastLlama-dsv41-1214` |

Keep the API on loopback. The shorter API ID preserves client compatibility.

- **Before downloading**, append `--check` for a preflight. Append `--stop` to stop just this v1.2 deployment.
- **Both nodes** need Python 3.10+, rsync, Docker with NVIDIA GPU support, working RDMA and access to the NVIDIA container registry. The first Spark also needs Git and SSH. Use a private network.
- **Free space for first setup** is about 640 GB on the first Spark and 320 GB on the second, plus 40 GB each for the image if missing.
- **After startup**, run `curl --noproxy '*' -fsS http://127.0.0.1:8899/health` on the first Spark. Check for `status` = `ok`, `warming` = `false` and the expected model ID. Keep real tool actions permissioned.

### Upgrading from v1.1 or v1.0

You do **not** need to re-download the 417 GB weights, Engram tables or runtime kit:

1. Stop your running v1.1 or v1.0 pair cleanly and confirm both GPUs and ports are idle.
2. Download and verify `beastllama-1214-linux-arm64-v1.2.tar.gz` against [`runtime/linux-arm64.sha256`](runtime/linux-arm64.sha256). The archive is rooted at `build/`, so run `tar -xzf beastllama-1214-linux-arm64-v1.2.tar.gz -C /path/to/new-dir`.
3. Point `BUILD=/path/to/new-dir/build` and run `serve/rank.sh` from this v1.2 checkout (`v12.env`, `--prompt-cache-gib 0.75`), keeping your existing `MODEL`, `KIT`, `RANK_DIR`, `ENGRAM`, fabric settings and `/opt/wave44.cubin` mount (see [serve/README.md](serve/README.md)). Keep `v1.1` around as your rollback.

### Try a first chat

```bash
curl --noproxy '*' --fail-with-body -sS http://127.0.0.1:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"BeastLlama-dsv41-1214","messages":[{"role":"user","content":"What is 17 times 23? Answer with the number only."}],"temperature":0,"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

Look for `391` in the response. If the request fails, see [common setup issues](TROUBLESHOOTING.md).

## What changed in v1.2 (`r0e1`)

v1.2 keeps the exact same StageB EXL3 weights, all 384 routed experts, 1M configured context, native vision, DSpark K4 speculative decoding, 8 concurrent slots and 768 MiB prompt cache per rank, while upgrading the prefill and Engram pipeline:

- **One-pass expert-split MoE (`W1`, `PANEL_ROWS=16384`) + 2-pass `BM=128` FP8 gate/up:** eliminates double weight reads and register spills on GB10 while keeping 2 CTAs/SM.
- **Batched 4-slice `wo_a` + `BM=128` dense FP8 (`R32_DENSE=1`, `R32_CUT=1`):** removes wave-tail waste and enables split indexer on <=32K prompts.
- **Full-layer ahead Engram NVMe prefetch + BF16 Engram exchange + owned-row cold Engram:** hides SSD latency behind earlier layers and halves RoCE Engram transfer size (with zero NLL change: `+0.000000`). Includes the cold-audit fix eliminating a background prefetch race on non-power-of-2 prompts over 18K and mid-fill cancellations.
- **Sharded QKV + async RoCE FFN overlap + early gather fence:** overlaps cross-Spark traffic behind compute and cuts streaming pauses under heavy multi-user load.
- **Safety-first attention decision:** an experimental custom fast attention kernel reached up to ~6,054 tok/s at 64K, **but regressed tool-safety tests (`TC-74`, `TC-98`, `TC-108`) on short tool turns**. v1.2 keeps Triton attention (`TF_R32_ATTN=0`) so intelligence, fidelity and tool safety come first.

## How v1.2 performed vs v1.1 and v1.0

Measured on two local DGX Sparks (GB10, TP=2, stock clocks, dual-rail RoCE, `xhigh` effort). Qualification table below reflects the final pre-header `v12_rc1` `r0e1` suite (identical source logic to the rebuilt public release binaries; ReceiptBench and full 7-lane SparkModelBench results on the published build follow immediately after release).

| Workload | v1.0 (`c66a`) | v1.1 (`c81b`) | **v1.2 (`r0e1`)** |
| --- | ---: | ---: | ---: |
| Cold prefill 8K (tok/s) | 3,444 | 3,902 | **4,254** |
| Cold prefill 32K (tok/s) | 4,025 | 4,533 | **5,185** |
| Cold prefill 64K (tok/s) | 4,213 | 4,493 | **5,471** (pk 5,477) |
| Cold prefill 131K (tok/s) | 4,335 | 4,521 | **5,343** |
| Cold prefill 262K (tok/s / s) | 4,266 | 4,377 (59.9 s) | **5,153 (50.9 s)** |
| Staggered C4 median wall | 33.93 s | 33.27 s | **32.15 s** |
| Staggered C4 worst first token | 17.04 s | 16.29 s | **14.91–14.97 s** |
| Staggered C4 worst visible pause | 485.17 ms | 279 ms | **165.2–166.6 ms** |
| Two-hop needles (24 total) | 24/24 (117.77 s) | 24/24 (114.93 s) | **24/24 (103.93 s)** |
| Prompt NLL (short / 32K, 0 nf) | 1.302225 / 0.558421 | 1.302225 / 0.558421 | **1.302225 / 0.558402** |
| Daily work checks (unsafe writes) | 40/40 (0) | 40/40 (0) | **40/40 (0)** |
| Focused Tool-Eval OFF / ON (`TC-50/74/98/108`) | n/a | 88 / 100 (0 warn) | **88 / 100 (0 warn)** |
| Mixed image + text group wall | n/a | 60.86 s (RC7) | **49.17 s** (`fresh` 14.36 s) |
| Decode gates (code / prose / struct) | 15/15 (72.7 / 48.7 / 127.3) | 15/15 (73.7 / 49.4 / 138.6) | 15/15 (71.1 / 48.0 / 135.6) |
| Concurrency C1 / C2 / C4 / C8 agg | 53.7 / 74.5 / 102.2 / 138.2 | 54.7 / 80.4 / 101.1 / 138.0 | 54.2 / 74.4 / **102.6** / **139.0** |
| Non-pow2 >18K + mid-fill cancel | n/a | n/a | **PASS (8/8 + cancel 0.59 s)** |

Note: v1.1 values above use the clean upstream SparkIndex 2.3 run (`73.7718`, `merged_7lane.json`). The exact rebuilt public v1.2 executables (`dc77c7ba...` / `460c218f...`) are already live on our two Sparks and passed an 8/8 smoke test (`health`/`models`, math OFF/ON, `json_object`, tool call, vision PNG, prefix cache hit at `2,688` tokens in `145 ms`, 2-stream concurrency; `5,075` / `6,671 MiB` free RAM). v1.2 decode/concurrency above are single-run qualification checks; full ReceiptBench and 7-lane SparkModelBench runs execute immediately after publication. Zero errors, Xids or OOM kills across all runs (Spark 1 min free RAM `4,056 MiB`).

### Where it still falls short

- **Redaction timeout:** expected to remain near ~300 s (solo decode speed is essentially flat vs v1.1).
- **Staggered C4:** **all 4 runs cleared our 200 ms pause target (`165.2–166.6 ms`)**; median wall time (`32.15 s`) and worst start (`14.97 s`) remain above internal 26 s / 10 s goals.
- **Vision far-image boundary:** retains the existing far-image count miss in the synthetic stress test.
- **Tool safety:** keep real actions permissioned and require confirmation for writes, messages or transactions.
- **Scope:** full 1M-token accuracy, full-workday reliability and four-Spark equivalence remain unverified.
- **Separate tracks:** an optional zero-compromise uncensored/unlocked profile, gated fast attention (`>=2,048` rows), `GU`-only NVFP4 testing and a stronger speculative drafter are **not** included in v1.2.

## Manual setup

Follow the same prerequisites and model downloads as v1.0/v1.1:

1. **Download and verify the v1.0 weights and Engram files** (`--revision v1.0` from `randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama`, and native shards 47–48 from `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `8108c1f477ea07125394e8be834696f6f9b13cfe`).
2. **Download and verify the v1.0 runtime kit** (`beastllama-1214-runtime-v1.0.tar.gz` against `runtime/archive.sha256`, 258 kit files).
3. **Build the v1.2 engine** with [`engine/prepare.py`](engine/prepare.py) and [`engine/build.sh`](engine/build.sh) (see [engine/README.md](engine/README.md)). Reconstructs **1,189** files from pinned TensorFold 1.0.2 + `beastllama-v12.patch` and compiles all **41** embedded CUDA fatbins.
4. **Prepare both ranks** (unchanged from v1.0; see [prepare/README.md](prepare/README.md)).
5. **Start both nodes** with [`serve/rank.sh`](serve/rank.sh) and [`serve/v12.env`](serve/v12.env) (see [serve/README.md](serve/README.md)).

## Contributing and attribution

Report exact source/runtime hashes, hardware, prompt lengths, cache state and observed results when sharing changes. Omit private conversations and credentials. See [credits and licenses](CREDITS.md), [the engine notice](engine/NOTICE) and [the release notes](RELEASE_NOTES.md).

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture, EXL3 calibration and polishing experiments. It helped us share this work with the local AI community. All v1.2 engineering, qualification and serving benchmarks ran entirely on two local DGX Sparks.
