![BeastLlama. DeepSeek V4.1 Flash on two DGX Sparks with TP=2](assets/beastllamaheader.jpg)

# BeastLlama 1.9.1 for DeepSeek V4.1 Flash 1214

Run a local, OpenAI-compatible chat server on **two NVIDIA DGX Sparks**. BeastLlama **v1.9.1** ships **Standard** and opt-in **Unlocked (`v15_ub06`)** on the unchanged v1.0 StageB EXL3 weights, with native vision, tool calls, eight simultaneous streams, a configurable context up to 1,048,576 tokens, and **split-tier direct NVMe prompt caching (`>=64K`, 64 GiB/rank)**.

**Pure-exact v1.9.1 default (zero weight changes).** Adds the **v1.7.1 Engram scratch alias (`+712 MiB/Spark`)**, **direct NVMe prompt cache (`--prompt-cache-gib 0.25 --learn --learn-gib 64`)**, **v1.8 L2 prefetch + bus pacing + `ENGINE_CPU=19` + `GRAPH_CAP=128`**, and the **v1.9 K0 pacing clamp fix**. Opt-in experimental flags (`TF_DS_V19_ATTN_CUDA=0` + `TF_DS_V19_ATTN_CUDA_SP`, `TF_DS_V19_IDLE_BUNDLE=0`, `TF_DS_V17_ADMIT_COALESCE_MS=0`, `TF_DS_V18_BLOCK_VERIFY=0`, `TF_DS_W3_LINEAR=0`, `TF_DS_V17_RB_DECODE=0`) remain disabled by default so the released configuration achieves **1.0000 `C8`-vs-`C1` batch parity** (`145/145`) and **96 (0 warnings) / 86 (1 benign `TC-74`)** on Tool-Eval 3.2.0 hardmode.

**Official ReceiptBench 0.4.1 (`46/46 PASS, level: valid`, [PR #32](https://huggingface.co/datasets/receiptbench/results/discussions/32)):** `v1.9.1 Unlocked` hits **`64.93` tok/s** C1 draftable, **`99.46` tok/s** C4 aggregate, **`123.04` tok/s** C8 aggregate, **`4,817.4` tok/s** cold 32K prefill (`98.9 ms` warm replay, `60.28x`), **`386.0 ms` p50 TTFT**, **`1.6245` NLL**, **`1.0000` batch parity**, **`3/3` vision**, **`1,048,528 / 400` context boundary**, **`0` errors**, and **`0` kernel faults**. [See full metrics and honest caveats](RELEASE_NOTES.md).

All 384 routed experts stay live in both editions (6 routed + 1 shared per token), with strict target verification, zero runtime expert pruning, `TF_RDMA_F16=0`, and native DSpark K4 speculative decoding.

[Model weights](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Unlocked overlays (HF)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/main/unlocked/v15_ub06) · [v1.9.1 release](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.9.1) · [v1.9.1 release notes](RELEASE_NOTES.md) · [ReceiptBench PR #32](https://huggingface.co/datasets/receiptbench/results/discussions/32) · [Credits](CREDITS.md)

## Quick start on two DGX Sparks

On the **first Spark**, replace `user@WORKER_FABRIC_IPV4` with the second Spark's private fabric IPv4 address and SSH user. Set up passwordless SSH first. Both rails need working IPv4 and RoCE. Run `--check` before downloading.

```bash
git clone --branch v1.9.1 --depth 1 https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama.git
cd DeepSeek-V4.1-Flash-1214-BeastLlama
python3 quickstart.py user@WORKER_FABRIC_IPV4 --check
python3 quickstart.py user@WORKER_FABRIC_IPV4
```

To run **Unlocked (`v15_ub06`)**, pass `--unlocked` (downloads and SHA-256 verifies the unchanged `1.14 GiB` `TFDSRK01` overlay files from the `v1.5` release using [runtime/unlocked.json](runtime/unlocked.json)):

```bash
python3 quickstart.py user@WORKER_FABRIC_IPV4 --unlocked
```

The first start downloads over 417 GB of model data, verifies the v1.0 weights and runtime kit, installs the v1.9.1 ARM64 engine and prepares both rank caches under `~/beastllama-1214-v1.5` on each Spark. Both editions share the same base weights and API model ID (`BeastLlama-dsv41-1214`).

**Connect a chat app on the first Spark**

| Setting | Value |
| --- | --- |
| Display names | `BeastLlama-dsv41-1214-v1.9.1 Standard` / `Unlocked` |
| OpenAI-compatible base URL | `http://127.0.0.1:8899/v1` |
| API model ID | `BeastLlama-dsv41-1214` |

Keep the API on loopback.

- **Stop the pair** with `python3 quickstart.py user@WORKER_FABRIC_IPV4 --stop` from this checkout. Let active requests finish first. Prepared files stay on disk.
- **Upgrade from v1.5 / v1.5.1:** stop the running pair, confirm both GPUs are free, move aside `~/beastllama-1214-v1.5/{build,serve}` on both Sparks, clone `--branch v1.9.1`, and rerun `python3 quickstart.py user@WORKER_FABRIC_IPV4` (add `--unlocked` if desired). All weights, Engram shards, rank caches and `v15_ub06` overlays are reused without re-downloading.
- **Upgrade from v1.3:** stop v1.3, confirm both GPUs are free, then run `python3 quickstart.py user@WORKER_FABRIC_IPV4 --reuse-v13` (add `--unlocked` if desired) to hard-link and verify the v1.3 weights, Engram shards and rank caches.
- **Both nodes** need Python 3.10+, rsync, Docker with NVIDIA GPU support, working RDMA and access to the NVIDIA container registry. Free space for a fresh setup is about 640 GB on rank 0 and 320 GB on rank 1 (plus 40 GB for the container image if missing).
- **Verify health:** run `curl --noproxy '*' -fsS http://127.0.0.1:8899/health` on rank 0 and check `status: "ok"`, `warming: false`, `pool_tokens: 1050624`.

### Try a first chat

```bash
curl --noproxy '*' --fail-with-body -sS http://127.0.0.1:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"BeastLlama-dsv41-1214","messages":[{"role":"user","content":"What is 17 times 23? Answer with the number only."}],"temperature":0,"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

Look for `391` in the response. If the request fails, see [common setup issues](TROUBLESHOOTING.md).

## Using the server

- **Standard vs Unlocked:** On baseline `v1.5`, Standard led `no_think` Tool-Eval (`94`, 0 warnings) and prose decode (`61.0` tok/s), while Unlocked led **Thinking ON** Tool-Eval (`96`, 0 warnings), C1 decode, NLL, and reduced civic factual refusals. `v1.9.1 Unlocked` preserves `96 (0w) / 86 (1w TC-74)` while boosting C1/C4/C8/32K prefill and adding `+712 MiB/Spark` headroom plus 64 GiB direct NVMe prompt caching.
- **First message:** very short prompts with no system message can repeat words or split text; see [optional chat setup](TROUBLESHOOTING.md#short-first-messages).
- **Sampling:** with positive temperature, use `top_k` between 1 and 64, or 0 to disable. Values above 64 return HTTP 400 before streaming.
- **Tools and images:** keep confirmations for actions that change files or send data. Place the relevant image right next to your question in long chats.

## Manual setup

1. Download the [v1.0 weights](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) and native Engram shards 47 and 48 from `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `8108c1f477ea07125394e8be834696f6f9b13cfe` ([preparation](prepare/README.md)).
2. Verify the v1.0 runtime kit and the v1.9.1 ARM64 engine ([runtime instructions](runtime/README.md)) or rebuild from source ([engine build](engine/README.md)).
3. [Prepare both ranks](prepare/README.md), keeping base rank caches untouched.
4. [Start the worker and then the head](serve/README.md) using [serve/rank.sh](serve/rank.sh) and [serve/v15.env](serve/v15.env). For Unlocked, mount each node's verified `v15_ub06` overlay read-only and set `TF_DS_RANK_OVERLAY`.

## Contributing and attribution

Report exact source/runtime hashes, hardware, prompt lengths, cache state and observed results when sharing changes. Omit private conversations and credentials. See [credits and licenses](CREDITS.md), [the engine notice](engine/NOTICE) and [the release notes](RELEASE_NOTES.md).

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU cloud compute behind our speculative drafter training, teacher capture, and EXL3 precision calibration and polishing (shared freely with the local AI community). All v1.5–v1.9.1 builds and official local benchmark runs executed on two local DGX Sparks.
