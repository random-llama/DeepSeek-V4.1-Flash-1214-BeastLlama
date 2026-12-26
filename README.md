![BeastLlama. DeepSeek V4.1 Flash on two DGX Sparks with TP=2](assets/beastllamaheader.jpg)

# BeastLlama 1.4 for DeepSeek V4.1 Flash 1214

Run a local, OpenAI-compatible chat server on **two NVIDIA DGX Sparks**. BeastLlama supports native vision, tool calls, eight simultaneous streams and a configurable context of up to 1,048,576 tokens on this pair.

When a short prompt arrives behind four to seven active streams, BeastLlama can advance those replies twice while reading the prompt. A separate change fixes two sampling failures, including one at `top_k` values 57–64. In our eight-chat test, long gaps during answers fell from 305 to 69. First answers took 0.57–0.81 seconds longer. [See the full comparison](RELEASE_NOTES.md#streaming-under-load).

This recipe runs **Standard**. It uses the original SuperV2 StageB EXL3 weights and native DSpark K4 speculative decoding. The target model verifies each draft. Each layer retains all 384 routed experts, and each token uses six of them plus the shared expert.

[Model weights](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Runtime kit](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.0) · [v1.4 release notes](RELEASE_NOTES.md) · [Credits](CREDITS.md)

## Quick start on two DGX Sparks

On the **first Spark**, use the second Spark’s private fabric IPv4 address and SSH user in place of `user@WORKER_FABRIC_IPV4`. Set up passwordless SSH first. Both rails need working IPv4 and RoCE. Run `--check` before the initial download.

```bash
git clone --branch v1.4 --depth 1 https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama.git
cd DeepSeek-V4.1-Flash-1214-BeastLlama
python3 quickstart.py user@WORKER_FABRIC_IPV4 --check
python3 quickstart.py user@WORKER_FABRIC_IPV4
```

The first start downloads over 417 GB of model data. The helper verifies the original v1.0 weights and runtime kit, installs the v1.4 ARM64 engine and prepares both caches. It starts Standard from `~/beastllama-1214-v1.4` on each Spark. [Upgrading from v1.3](#upgrade-from-v13) can save that download.

**Connect a chat app on the first Spark**

| Setting | Value |
| --- | --- |
| Display name | `BeastLlama-dsv41-1214-v1.4` |
| OpenAI-compatible base URL | `http://127.0.0.1:8899/v1` |
| API model ID | `BeastLlama-dsv41-1214` |

Keep the API on loopback. The shorter API ID preserves client compatibility.

- **Stop the pair** with `python3 quickstart.py user@WORKER_FABRIC_IPV4 --stop` from this checkout. Let active requests finish first. Prepared files stay on disk.
- **Both nodes** need Python 3.10+, rsync, Docker with NVIDIA GPU support, working RDMA and access to the NVIDIA container registry. The first Spark also needs Git and SSH. Use a private network.
- **Free space for first setup** is about 640 GB on the first Spark and 320 GB on the second, plus 40 GB each for the image if missing.
- **After startup**, run `curl --noproxy '*' -fsS http://127.0.0.1:8899/health` on the first Spark. Check for `status` = `ok`, `warming` = `false` and the expected model ID. Keep real tool actions permissioned.

### Upgrade from v1.3

For the same two machines and SSH destination, stop v1.3 from the old checkout. Confirm both GPUs are free. From the **new v1.4 checkout**, run

```bash
python3 quickstart.py user@WORKER_FABRIC_IPV4 --reuse-v13 --check
python3 quickstart.py user@WORKER_FABRIC_IPV4 --reuse-v13
```

This verifies the existing weights, Engram tables and rank caches and hard-links them into the new installation. Keep the linked files read-only. The first verification takes time. Later starts can reuse checksums for unchanged files. Keep the v1.3 checkout for rollback.

### Roll back to v1.3

Let active requests finish. Run the stop command from the v1.4 checkout. Check that both ranks stopped, then return to your original v1.3 checkout and use its normal launch command. Switching versions clears the in-memory conversation cache.

### Try a first chat

```bash
curl --noproxy '*' --fail-with-body -sS http://127.0.0.1:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"BeastLlama-dsv41-1214","messages":[{"role":"user","content":"What is 17 times 23? Answer with the number only."}],"temperature":0,"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

Look for `391` in the response. If the request fails, see [common setup issues](TROUBLESHOOTING.md).

## Using the server

- **First message.** Very short prompts can trigger repeated words or stray markup. If you see this, try the [optional chat setup](TROUBLESHOOTING.md#short-first-messages).
- **Streaming.** Set `"stream":true`. Apps can display reasoning and answer text separately. Use the example above to request an answer with thinking off.
- **Sampling.** With positive temperature, use `top_k` between 1 and 64, or 0 to disable the top-k filter. Values above 64 return HTTP 400 before streaming. Greedy decoding ignores this setting.
- **Tools and images.** Keep confirmations for actions that change files or send data. In a long chat, put the relevant image next to your question.

## Manual setup

1. Download the [v1.0 weights](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0). The two Engram files come from native shards 47 and 48 of `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `8108c1f477ea07125394e8be834696f6f9b13cfe`. Verify both inventories as described in [preparation](prepare/README.md).
2. Use the [runtime instructions](runtime/README.md) to verify the v1.0 kit and the v1.4 ARM64 engine. Extract each archive into its own empty directory. For a source build, follow [the exact reconstruction and build steps](engine/README.md).
3. [Prepare both ranks](prepare/README.md). Keep the original rank caches intact.
4. [Start the worker and then the head](serve/README.md) with the matching [launcher](serve/rank.sh) and [v1.4 settings](serve/v14.env). Verify both ranks before sending requests.

## Contributing and attribution

Report exact source/runtime hashes, hardware, prompt lengths, cache state and observed results when sharing changes. Omit private conversations and credentials. See [credits and licenses](CREDITS.md), [the engine notice](engine/NOTICE) and [the release notes](RELEASE_NOTES.md).

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 precision calibration and polishing. Your compute helped us share this work freely with the local AI community. We ran the v1.4 serving tests on two local DGX Sparks.
