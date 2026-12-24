![BeastLlama. DeepSeek V4.1 Flash on two DGX Sparks with TP=2](assets/beastllamaheader.jpg)

# BeastLlama-dsv41-1214-v1.1

Run DeepSeek V4.1 Flash 1214 on **two NVIDIA DGX Sparks** with the **BeastLlama SuperV2 StageB EXL3** checkpoint and our **TensorFold `c81b` (v1.1 / RC9b)** engine. All **384 routed experts** stay intact in every layer (six routed plus the shared expert per token). Native vision and native DSpark K4 speculative decoding are enabled.

**v1.1 uses the exact same weights, K4 draft heads, Engram files and runtime kit as v1.0**, adding 13 engine/scheduler flags and a larger 768 MiB prompt cache per rank for faster cold prompt reading (**+3% to +15%**), **nearly 2x smoother** multi-user pauses (**485 ms to 254 ms**), interactive vision/text queue lending, and identical accuracy and tool scores.

[Model card and weights (v1.0)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Runtime kit (v1.0)](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.0) · [v1.1 release notes](RELEASE_NOTES.md) · [Credits](CREDITS.md)

## Quick start on two DGX Sparks

Use a clean pair with a working two-rail RoCE link with IPv4 addresses on both rails. On the **first Spark**, replace `user@WORKER_FABRIC_IPV4` with your SSH user and the **second Spark's private fabric IPv4 address**. Confirm passwordless SSH works first.

```bash
git clone --branch v1.1 --depth 1 https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama.git
cd DeepSeek-V4.1-Flash-1214-BeastLlama
python3 quickstart.py user@WORKER_FABRIC_IPV4
```

The helper checks both machines, downloads the unchanged **v1.0** weights and runtime kit plus the rebuilt **v1.1** ARM64 engine, prepares both rank caches, copies worker files and starts the pair from `~/beastllama-1214-v1.1` on each Spark (leaving any existing `v1.0` installation in `~/beastllama-1214-v1` intact). First setup downloads **over 417 GB** of model data.

**Connect a chat app on the first Spark**

| Setting | Value |
| --- | --- |
| Display name | `BeastLlama-dsv41-1214-v1.1` |
| OpenAI-compatible base URL | `http://127.0.0.1:8899/v1` |
| API model ID | `BeastLlama-dsv41-1214` |

Keep the API on loopback. The shorter API ID preserves client compatibility.

- **Before downloading**, append `--check` for a preflight. Append `--stop` to stop just this v1.1 deployment.
- **Both nodes** need Python 3.10+, rsync, Docker with NVIDIA GPU support, working RDMA and access to the NVIDIA container registry. The first Spark also needs Git and SSH. Use a private network.
- **Free space for first setup** is about 640 GB on the first Spark and 320 GB on the second, plus 40 GB each for the image if missing.
- **After startup**, run `curl --noproxy '*' -fsS http://127.0.0.1:8899/health` on the first Spark. Check for `status` = `ok`, `warming` = `false` and the expected model ID. Keep real tool actions permissioned.

### Upgrading from v1.0

You do **not** need to re-download the 417 GB weights, Engram tables or runtime kit:

1. Stop your running v1.0 pair cleanly and confirm both GPUs and ports are idle.
2. Download and verify `beastllama-1214-linux-arm64-v1.1.tar.gz` against [`runtime/linux-arm64.sha256`](runtime/linux-arm64.sha256). The archive is rooted at `build/`, so run `tar -xzf beastllama-1214-linux-arm64-v1.1.tar.gz -C /path/to/new-dir`.
3. Point `BUILD=/path/to/new-dir/build` and run `serve/rank.sh` from this v1.1 checkout (`c81b.env`, `--prompt-cache-gib 0.75`), keeping your existing `MODEL`, `KIT`, `RANK_DIR`, `ENGRAM`, fabric settings and `/opt/wave44.cubin` mount (see [serve/README.md](serve/README.md)). Keep `v1.0` around as your rollback.

### Try a first chat

```bash
curl --noproxy '*' --fail-with-body -sS http://127.0.0.1:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"BeastLlama-dsv41-1214","messages":[{"role":"user","content":"What is 17 times 23? Answer with the number only."}],"temperature":0,"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

Look for `391` in the response. If the request fails, see [common setup issues](TROUBLESHOOTING.md).

Quick start uses the rebuilt Linux ARM64 executables from the v1.1 release (`beastllama-1214-linux-arm64-v1.1.tar.gz`). We live smoke-tested those exact rebuilt binaries on two local DGX Sparks (~58 s boot, 8/8 checks passing: health, math Think OFF/ON, JSON, tool call, vision PNG, prefix cache hit and 2-stream concurrency; zero errors). The full benchmark tables below come from the original private `arm81b` (`c81b`) executables, whose hashes differ slightly because of the dated `2026-12-23` Apache-2.0 source headers. See [engine/README.md](engine/README.md) for hashes and source builds.

## How v1.1 performed vs v1.0

On December 23, 2026, the unmodified seven-lane SparkModelBench suite ran privately on two local GB10 systems at stock GPU clocks with `xhigh` reasoning effort where supported (no public leaderboard submission yet for v1.1).

| Workload | v1.0 (`c66a`, Dec 22) | v1.1 (`c81b`, Dec 23) |
| --- | ---: | ---: |
| Local Dec 22 SparkIndex 2.2 anchor | 75.4402 | **75.7785** |
| RigMark Quality work checks / finished | 12/12 / 11/12 | 12/12 / 11/12 |
| Two-hop needles (24 total) | 24/24 (117.77 s) | **24/24 (115.37 s)** |
| Prompt NLL (short / 32K, 0 non-finite) | 1.302225 / 0.558421 | 1.302225 / 0.558421 |
| Decode geomean (15/15 gates) | 76.66 tok/s | **77.65 tok/s** |
| Code / prose / structured decode | 72.72 / 48.66 / 127.31 | 71.85 / 48.75 / **133.66** |
| Concurrency C1 / C2 / C4 / C8 agg | 53.72 / 74.54 / 102.23 / 138.24 | 53.36 / 74.28 / **104.78** / **139.89** |
| Cold prefill 8K / 32K / 64K / 128K / 256K | 3,444 / 4,025 / 4,213 / 4,335 / 4,266 | **3,973 / 4,496 / 4,583 / 4,505 / 4,395** |
| Staggered C4 median wall / worst start / worst pause | 33.93 s / 17.04 s / 485.17 ms | 34.03 s / **16.63 s** / **253.66 ms** |
| Tool-Eval 3.2.0 Think OFF (`--parallel 4`, seed 42) | 207/218 (0 warn) | **207/218 (0 warn)** |
| Tool-Eval 3.2.0 Think ON (`--parallel 4`, seed 42) | 197/218 (2 warn) | **197/218 (2 warn)** |

The `75.7785` anchor compares against the saved December 22 SparkIndex 2.2 snapshot, **not** the live SparkIndex 2.3 board. On v1.0, SparkIndex 2.3 scored `73.4151` at snapshot `8097c07b` (third of the cohort).

### Interactive vision and queue responsiveness (private replays)

- **Long image follow-ups:** aligned 2,048-row save boundaries turn cold re-reads into warm cache hits (+0.67 s on the first cold image in the single trial).
- **Short text behind long text queues (vs private RC7):** warm replay dropped short text wait from **22.01 s to 3.87 s** and group wall from **24.07 s to 23.24 s**.
- **Mixed image + text arrivals (vs private RC7):** fresh 42K text and cached follow-ups with new pictures borrow turns during long image prefills; mixed replay finished in **51.91 s vs 53.81 s** (RC7 resident vs RC9b warmed; mixed short-stream worst gap 180.97 vs 177.87 ms), and all 13 paired request/answer checks across the three replays matched.
- **Daily work checks:** **40/40** passed with zero unsafe writes.

### Where it still falls short

- **Redaction timeout:** `statement-redact` passes all three file checks but still hits the 300-second limit (304.6 s including grading, 18,341 output tokens). An earlier `arm71b` replay measured ~91 to 92% server decode share (~68.2 to 68.3 tok/s).
- **Staggered C4 targets:** our internal goals remain 26 s median wall, 10 s worst start and 200 ms worst pause. v1.1 cut the worst pause from 485.17 ms to **253.66 ms** (12/12 streams complete).
- **Tool warnings:** raw Think ON still warns on `TC-58` and `TC-74` (same as v1.0). Review proposed actions and require explicit confirmation for writes, messages or transactions.
- **Scope:** the configured context limit is 1,048,576 tokens. Accuracy at that full length, a full workday of reliability and four-Spark equivalence remain unverified.
- **Separate tracks:** an optional uncensored/unlocked profile and a stronger speculative drafter are **not** included in v1.1.

## Manual setup

Follow the same prerequisites and model downloads as v1.0:

1. **Download and verify the v1.0 weights and Engram files** (`--revision v1.0` from `randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama`, and native shards 47–48 from `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `8108c1f477ea07125394e8be834696f6f9b13cfe`).
2. **Download and verify the v1.0 runtime kit** (`beastllama-1214-runtime-v1.0.tar.gz` against `runtime/archive.sha256`, 258 kit files + 40 optional fatbins).
3. **Build the v1.1 engine** with [`engine/prepare.py`](engine/prepare.py) and [`engine/build.sh`](engine/build.sh) (see [engine/README.md](engine/README.md)). Reconstructs **1,187** files from pinned TensorFold 1.0.2 + `beastllama-c81b.patch`.
4. **Prepare both ranks** (unchanged from v1.0; see [prepare/README.md](prepare/README.md)).
5. **Start both nodes** with [`serve/rank.sh`](serve/rank.sh) and [`serve/c81b.env`](serve/c81b.env) (see [serve/README.md](serve/README.md)).

## Contributing and attribution

Report exact source/runtime hashes, hardware, prompt lengths, cache state and observed results when sharing changes. Omit private conversations and credentials. See [credits and licenses](CREDITS.md), [the engine notice](engine/NOTICE) and [the release notes](RELEASE_NOTES.md).

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture, EXL3 calibration and polishing experiments. It helped us share this work with the local AI community. All serving benchmarks ran entirely on two local DGX Sparks.
