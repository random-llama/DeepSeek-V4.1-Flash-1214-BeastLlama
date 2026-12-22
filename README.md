![BeastLlama. DeepSeek V4.1 Flash on two DGX Sparks with TP=2](assets/beastllamaheader.jpg)

# BeastLlama-dsv41-1214-v1

Run DeepSeek V4.1 Flash 1214 on **two NVIDIA DGX Sparks** with the BeastLlama SuperV2 StageB EXL3 checkpoint and our TensorFold c66a engine. It keeps all 384 routed experts in each target layer. Each token uses six plus the shared expert. Native vision and native DSpark speculative decoding are enabled.

[Model card and weights](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama) · [Runtime kit](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.0) · [Benchmark submission](https://github.com/Enntity/sparkmodelbench/pull/164) · [Raw results](https://github.com/Enntity/sparkmodelbench/blob/13805ee71e384d45d202e584f51c7bc9cb9d4488/leaderboard/runs/deepseek-v41-flash-1214-beastllama-c66a-tp2/result.json) · [Credits](CREDITS.md)

## Quick start on two DGX Sparks

Use a clean pair with a working two-rail RoCE link with IPv4 addresses on both rails. On the **first Spark**, replace `user@WORKER_FABRIC_IPV4` with your SSH user and the **second Spark's private fabric IPv4 address**. Check that SSH already works without a password prompt.

```bash
git clone --branch v1.0 --depth 1 https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama.git
cd DeepSeek-V4.1-Flash-1214-BeastLlama
python3 quickstart.py user@WORKER_FABRIC_IPV4
```

The helper checks both machines, downloads the model and pinned runtime, prepares the two caches, copies the worker files and starts the pair. First setup downloads **over 417 GB** of model data. It runs from `~/beastllama-1214-v1` on each Spark.

**Connect a chat app on the first Spark**

| Setting | Value |
| --- | --- |
| Display name | `BeastLlama-dsv41-1214-v1` |
| OpenAI-compatible base URL | `http://127.0.0.1:8899/v1` |
| API model ID | `BeastLlama-dsv41-1214` |

Keep the API on loopback. The shorter API ID preserves client compatibility.

- **Before downloading**, append `--check` for a preflight. Append `--stop` to stop just this deployment.
- **Both nodes** need Python 3.10+, rsync, Docker with NVIDIA GPU support, working RDMA and access to the NVIDIA container registry. The first Spark also needs Git and SSH. The helper can use the Hugging Face CLI included in the pinned image. Use a private network.
- **Free space for first setup** is about 640 GB on the first Spark and 320 GB on the second, plus 40 GB each for the image if missing. Leave additional room for other files.
- **After startup**, run `curl --noproxy '*' -fsS http://127.0.0.1:8899/health` on the first Spark. Check for `status` set to `ok`, `warming` set to `false` and the expected model ID. Keep real tool actions permissioned.

### Try a first chat

Run this on the first Spark after the health check succeeds. It requests an ordinary text reply with tools disabled by omission.

```bash
curl --noproxy '*' --fail-with-body -sS http://127.0.0.1:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"BeastLlama-dsv41-1214","messages":[{"role":"user","content":"What is 17 times 23? Answer with the number only."}],"temperature":0,"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

Look for `391` in the response. If the request fails, see [common setup issues](TROUBLESHOOTING.md).

This path uses [rebuilt ARM64 executables](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.0). The measurements below come from the original c66a executables, whose hashes differ. For the build instructions and file inventory see [manual setup](#manual-setup).

## How it performed

**12 of 12 RigMark Quality work checks passed.** Eleven conversations finished. The `statement-redact` conversation hit the 300-second limit. Its output passed the public check and both hidden checks. The runner reported 304.6 seconds including grading. See the [task-by-task scorecard](https://github.com/Enntity/sparkmodelbench/blob/13805ee71e384d45d202e584f51c7bc9cb9d4488/leaderboard/runs/deepseek-v41-flash-1214-beastllama-c66a-tp2/CARD.md).

On December 22, 2026, the unmodified seven-lane SparkModelBench suite ran on two local GB10 systems at stock GPU clocks with `xhigh` reasoning effort where supported.

At 12:51 UTC on December 22, 2026, BeastLlama ranked **first among seven current entries** on the [two-Spark DeepSeek V4.1 Flash board](https://enntity.github.io/sparkmodelbench/?tier=tp2-256gb&model=DeepSeek-V4.1-Flash). SparkIndex 2.2 awarded **75.4402** overall, including **25/25 for quality** and **20/20 for fidelity**. Rankings can change.

| Workload | Measurement |
| --- | --- |
| Code, prose, structured generation | 72.72, 48.66, 127.31 tokens/s median, 15/15 completion checks |
| Simultaneous code requests | 102.23 tokens/s combined at four streams, 138.24 at eight |
| First output with no cached input | 8.142 s at 32K, 61.449 s at 256K |
| First output on a fully cached 256K replay | 20 ms median, same input repeated |
| Two-hop retrieval | 24/24 at 16K to 128K target depths. The 128K target had 72,325 rendered tokens at the median |
| Prompt negative log-likelihood | 1.302225 short, 0.558421 long 32K. All 54,957 scored tokens had finite values |
| Four independent long requests arriving one second apart | 12/12 streams completed across three rounds. Median wall time 33.93 s, slowest first token 17.04 s, longest visible gap 485.17 ms |

### Where it still falls short

- **Long arrivals.** Our goals are 26 s wall time, 10 s to the slowest first token and a 200 ms maximum gap. All three remain open. Cached replay measures a repeat of the same prompt. A real follow-up can take longer.
- **Tool use.** Separate four-way simulated Tool-Eval tests on c66a scored 197/218 with two warnings in raw Thinking mode and 207/218 with zero warnings in raw No-Think. The model can act before a required result arrives. Review proposed actions and require explicit confirmation for any write, message or transaction. The server in this recipe exposes raw model output. The lab's guarded desktop and action policies are separate.
- **Scope.** The configured context ceiling is 1,048,576 tokens. Neither accuracy at that length, a full workday of reliability nor four-Spark equivalence has been established by this run. This is an experimental v1 release.

## Manual setup

### What you need

- Two Linux aarch64 DGX Sparks, 128 GB unified memory each, with a private dual-rail ConnectX-7 RoCE v2 link. Free both GPUs and stop memory-heavy background jobs before loading. The head had about 7 GiB of available memory at initialization on the measured run.
- Fast local NVMe. Allow at least **526 GB** of free space for data on the head and **312 GB** on the worker, plus room for images, builds, transfer staging and filesystem overhead. If packing both ranks on the head, allow **another 108 GB** there. A full duplicate snapshot on the worker costs about 214 GB more.
- An appropriate CUDA 13 build and serving environment. Read the [compiler requirements](engine/README.md) and [runtime dependencies](serve/README.md) first. The benchmark used a private container image. This release provides source, selected GPU objects, preparation tools and launch settings. A rebuild can produce different binaries. The [measured binary and image hashes](https://github.com/Enntity/sparkmodelbench/blob/13805ee71e384d45d202e584f51c7bc9cb9d4488/leaderboard/runs/deepseek-v41-flash-1214-beastllama-c66a-tp2/RECIPE.md) identify the original run.

### Build from source

Use Bash from a fresh checkout of this repository. The v1.0 tag fixes the recipe and model versions. Install the Hugging Face CLI, Python 3.10 or newer with NumPy, GNU coreutils and GNU tar before starting.

### 1. Download and verify the weights

```bash
set -euo pipefail
mkdir -p work
export MODEL="$PWD/work/model" ENGRAM="$PWD/work/engram"
export KIT="$PWD/work/runtime/kit" RANK_DIR="$PWD/work/ranks"
export BUILD="$PWD/work/build" MODEL_DIR="$MODEL"

hf download randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama \
  --revision v1.0 --local-dir "$MODEL"
(cd "$MODEL" && sha256sum --strict --check SHA256SUMS)

hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --local-dir "$ENGRAM"
(cd "$ENGRAM" && sha256sum --strict --check "$MODEL/ENGRAM.sha256")
```

The 41 StageB shards hold 192,495 indexed tensors. The two K4 draft heads are in `p16/`. Each Spark also needs both original Engram files, which together use 203,073,077,576 bytes per node. These stay on NVMe.

### 2. Check the runtime kit and build the engine

```bash
archive=beastllama-1214-runtime-v1.0.tar.gz
curl -fL --retry 3 -o "work/$archive" \
  "https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/download/v1.0/$archive"
(cd work && sha256sum --strict -c ../runtime/archive.sha256)
mkdir work/runtime
tar -xzf "work/$archive" -C work/runtime
(cd work/runtime && sha256sum --strict -c runtime/kit.sha256 && sha256sum --strict -c engine/fatbins.sha256)
export FATBIN_DIR="$PWD/work/runtime/release/fatbin"
```

Follow [the engine build](engine/README.md) in this shell to reconstruct the 1,185 pinned source files and compile both executables. The [runtime kit](runtime/README.md) includes the 40 measured CUDA images. With `FATBIN_DIR` set, the build verifies and reuses those images. Unset it to compile the images locally and record any hash differences.

### 3. Prepare both ranks

Follow [the preparation instructions](prepare/README.md) to generate the vision and Engram side files and pack both ranks. The public packer reproduced both measured file digests on the Sparks. The model config's average of 2.9988 bits and the measured 2.95694 bits per routed expert weight including scales describe different scopes.

| Copy to both nodes | Additional files by node |
| --- | --- |
| Engine release, `serve/`, prepared `kit/`, both Engram files, `config.json` and both K4 heads | Head gets the full model snapshot and rank 0 cache. Worker gets the rank 1 cache. Put one rank cache in each serving directory. |

### 4. Start the pair

Use [the two-node serving guide](serve/README.md). Set the fabric and mount paths on both nodes. Include the required `/opt/wave44.cubin` mount. Check both ranks before starting the worker, then the head. The unauthenticated API listens on **127.0.0.1:8899**. Keep it private. Verify the model name and each rank's K4 loader message before using the endpoint.

## Contributing and attribution

Report the exact source and runtime hashes, hardware, prompt lengths, cache state and observed result when sharing performance changes. Omit private conversations and credentials. See [credits and licenses](CREDITS.md), [the engine notice](engine/NOTICE) and [the release notes](RELEASE_NOTES.md).

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture, EXL3 calibration and polishing experiments. It helped us share this work with the local AI community. The selected StageB checkpoint precedes the experimental polishing step. The benchmark ran entirely on two local Sparks.
