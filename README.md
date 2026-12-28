![BeastLlama. DeepSeek V4.1 Flash on two DGX Sparks with TP=2](assets/beastllamaheader.jpg)

# BeastLlama 1.5.1 for DeepSeek V4.1 Flash 1214

Run a local, OpenAI-compatible chat server on **two NVIDIA DGX Sparks**. BeastLlama **v1.5.1** ships **Standard** and opt-in **Unlocked (`v15_ub06`)** on the same v1.0 StageB EXL3 weights, with native vision, tool calls, eight simultaneous streams and a configurable context up to 1,048,576 tokens.

**v1.5.1 hotfix (zero weight changes).** Short (`<=2,048`-token) cold Vision requests now cut straight ahead of huge cold text prompts in **2.65–3.53 s** (fixing **120 s** timeouts under heavy multi-agent load), aligned `>24K` cold text prefills widen from 128 to **512 rows** under decode with 2-round pacing while queued, and the prompt cache grows from **768 MiB to 1,152 MiB** per rank.

**User experience first.** On the `v1.5` baseline across four staggered 15K conversations in SparkModelBench Protocol 5, worst visible reading pauses dropped from **323.2 ms** (v1.4 Standard) to **172.7 ms** (`v1.5 Standard`) and **167.8 ms** (`v1.5 Unlocked`), with zero HTTP 503s, zero Xids and zero OOMs across all four official benchmark runs. Under **Thinking ON**, `v1.5 Unlocked` scored **96 with 0 warnings** on Tool-Eval 3.2.0 hardmode (fixing `TC-58` present in both v1.4 and v1.5 Standard at `94`, 1 warning). [See full metrics and honest caveats](RELEASE_NOTES.md).

All 384 routed experts stay live in both editions (6 routed + 1 shared per token), with strict target verification and native DSpark K4 speculative decoding.

[Model weights](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Unlocked overlays (HF)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/main/unlocked/v15_ub06) · [v1.5.1 release](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.5.1) · [v1.5.1 release notes](RELEASE_NOTES.md) · [Credits](CREDITS.md)

## Quick start on two DGX Sparks

On the **first Spark**, replace `user@WORKER_FABRIC_IPV4` with the second Spark's private fabric IPv4 address and SSH user. Set up passwordless SSH first. Both rails need working IPv4 and RoCE. Run `--check` before downloading.

```bash
git clone --branch v1.5.1 --depth 1 https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama.git
cd DeepSeek-V4.1-Flash-1214-BeastLlama
python3 quickstart.py user@WORKER_FABRIC_IPV4 --check
python3 quickstart.py user@WORKER_FABRIC_IPV4
```

To run **Unlocked (`v15_ub06`)**, pass `--unlocked` (downloads and SHA-256 verifies the unchanged `1.14 GiB` `TFDSRK01` overlay files from the `v1.5` release using [runtime/unlocked.json](runtime/unlocked.json)):

```bash
python3 quickstart.py user@WORKER_FABRIC_IPV4 --unlocked
```

The first start downloads over 417 GB of model data, verifies the v1.0 weights and runtime kit, installs the v1.5.1 ARM64 engine and prepares both rank caches under `~/beastllama-1214-v1.5` on each Spark. Both editions share the same base weights and API model ID (`BeastLlama-dsv41-1214`).

**Connect a chat app on the first Spark**

| Setting | Value |
| --- | --- |
| Display names | `BeastLlama-dsv41-1214-v1.5.1 Standard` / `Unlocked` |
| OpenAI-compatible base URL | `http://127.0.0.1:8899/v1` |
| API model ID | `BeastLlama-dsv41-1214` |

Keep the API on loopback.

- **Stop the pair** with `python3 quickstart.py user@WORKER_FABRIC_IPV4 --stop` from this checkout. Let active requests finish first. Prepared files stay on disk.
- **Upgrade from v1.5:** stop v1.5, confirm both GPUs are free, move aside `~/beastllama-1214-v1.5/{build,serve}` on both Sparks, clone `--branch v1.5.1`, and rerun `python3 quickstart.py user@WORKER_FABRIC_IPV4` (add `--unlocked` if desired). All weights, Engram shards, rank caches and `v15_ub06` overlays are reused without re-downloading.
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

- **Standard vs Unlocked:** Standard leads `no_think` Tool-Eval (`94`, 0 warnings) and prose decode (`61.0` tok/s). Unlocked leads **Thinking ON** Tool-Eval (`96`, 0 warnings vs `94`, 1 warning), C1 decode (`64.12 / 44.59` tok/s), NLL (`1.624500`), worst C4 pause (`167.8 ms`) and reduces refusals on civic factual prompts (see [known limitations](RELEASE_NOTES.md#honest-known-limitations)).
- **First message:** very short prompts with no system message can repeat words or split text; see [optional chat setup](TROUBLESHOOTING.md#short-first-messages).
- **Sampling:** with positive temperature, use `top_k` between 1 and 64, or 0 to disable. Values above 64 return HTTP 400 before streaming.
- **Tools and images:** keep confirmations for actions that change files or send data. Place the relevant image right next to your question in long chats.

## Manual setup

1. Download the [v1.0 weights](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) and native Engram shards 47 and 48 from `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `8108c1f477ea07125394e8be834696f6f9b13cfe` ([preparation](prepare/README.md)).
2. Verify the v1.0 runtime kit and the v1.5.1 ARM64 engine ([runtime instructions](runtime/README.md)) or rebuild from source ([engine build](engine/README.md)).
3. [Prepare both ranks](prepare/README.md), keeping base rank caches untouched.
4. [Start the worker and then the head](serve/README.md) using [serve/rank.sh](serve/rank.sh) and [serve/v15.env](serve/v15.env). For Unlocked, mount each node's verified `v15_ub06` overlay read-only and set `TF_DS_RANK_OVERLAY`.

## Contributing and attribution

Report exact source/runtime hashes, hardware, prompt lengths, cache state and observed results when sharing changes. Omit private conversations and credentials. See [credits and licenses](CREDITS.md), [the engine notice](engine/NOTICE) and [the release notes](RELEASE_NOTES.md).

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our speculative drafter training, teacher capture and EXL3 precision calibration and polishing. Your support helps us share BeastLlama freely with the local AI community. All v1.5 training and official local benchmark runs executed on two local DGX Sparks.
