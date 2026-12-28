# Getting your first reply (v1.4)

Run commands on the first Spark from the v1.4 checkout. Use the same private IPv4 address and SSH username throughout.

```bash
python3 quickstart.py user@WORKER_FABRIC_IPV4 --check
```

The v1.4 launcher uses `~/beastllama-1214-v1.4` on both machines. An existing v1.3 pair can [reuse the weights and rank caches](README.md#upgrade-from-v13) when both installations share a filesystem on each host.

| Symptom | What to check |
| --- | --- |
| SSH fails or asks a question | Connect directly with SSH once, verify the host key through a trusted channel and confirm `ssh -o BatchMode=yes user@WORKER_FABRIC_IPV4 hostname` returns the worker's hostname. |
| The helper cannot identify the private link | Run `ip route get WORKER_FABRIC_IPV4` on the head. Its source IP should belong to the private Spark fabric. Check `rdma link show` on both machines for two active ports. Use [manual setup](serve/README.md) for custom rail names, GID indexes or network topology. |
| A download or transfer stops | Check free space with `df -h "$HOME"` and `docker system df`. Check the model repository and registry are reachable. Retry with the same working directory so verified files can be reused. Avoid duplicate downloads. |
| A checksum fails | Check the release tag, file size and checksum inventory before retrying. The launcher pulls weights and `beastllama-1214-runtime-v1.0.tar.gz` from `v1.0`, and `beastllama-1214-linux-arm64-v1.4.tar.gz` from `v1.4`. |
| The weights do not fit | GB10 shares memory with the operating system. Check `free -h`, `docker ps` and `nvidia-smi` on both nodes. Wait for model transfers and heavy jobs to finish. Keep the 1,152 MiB prompt cache per rank. |
| The API is unavailable | The endpoint is on the first Spark's loopback address (`127.0.0.1:8899`). Check the worker and head logs below. Wait for `warming` to turn `false`. |
| The model loads but generation is unexpectedly slow | Check both K4 loader messages and `V14_FAIR_SHORT_C8 mode=2` on the head. Compare fresh prompts separately from cached replays. See [serving checks](serve/README.md). |
| The server returns HTTP 400 for `top_k` | With positive temperature, use a value from 1 to 64, or set it to 0 to disable the top-k filter. |
| JPEG or WebP fails | The head container needs Pillow importable from `python3 -I`. Check the vision startup message. The built-in decoder handles PNG. |
| A reply refers to the wrong image in a long chat | Put the relevant image immediately before the question. Check the answer against the original. |

## Short first messages

A new chat can start with repeated words, stray markup or an incorrect copy. It can happen even when the server is healthy. In a chat app, use its **system message** field for relevant context and preferences. If you already have a system message, keep it. The example below is optional and the server never adds it automatically.

In [our check](RELEASE_NOTES.md#short-first-messages), the following example helped with greetings and copying. Extra text costs prompt tokens and can change answers. Use the parts that fit your work. We tested the complete text only.

<details>
<summary>Show the example system message</summary>

```text
You are a general assistant in a local chat application. The conversation below may be short or long. Work from the user's request as it is written, and avoid assuming the user has shared additional details. Respect whatever output format the user requests. Use plain language the reader can understand. When a request is complete on its own, answer it directly. If the user leaves out a necessary detail, ask the smallest useful question.

Keep explanations accurate. Distinguish evidence from assumptions when you have reason to be uncertain. When asked for an estimate, describe the assumptions that affect it and use units consistently. If the user provides text to edit or translate, preserve its meaning, names, and terms. Retain punctuation and formatting whenever the task calls for it. Give examples if they make an explanation easier to follow. Match the level of detail to the task.

Use the language of the user unless they request another language. If the user asks for directions, describe the steps in a practical order, starting from where they are. When a question depends on dates or locations, make the relevant context clear. Explain any limitations that materially affect the answer. Ask before taking an action that could change a shared resource. Do not claim to have access to information outside the conversation without supporting evidence. Avoid inventing tool results, files, or references.

Keep unrelated background information out of the reply. For a comparison, use the same criteria across the alternatives and highlight differences that matter to the stated goal. For a calculation, check the arithmetic and give the result at the requested precision. When responding to a problem report, explain what is known and what could help verify the cause. If a short answer fully addresses the task, a short answer is enough. Use lists and tables selectively when they help the user find information. Leave out unnecessary introductions, summaries, and offers of further work. Keep the tone natural and professional.

The user can start a new topic at any time. Treat messages as part of the current conversation and respond to the latest request.
```

</details>

## Inspect or stop this deployment

If quick start fails midway, it prints the last recognized startup stage, exit code, memory status and a recovery hint before removing the containers it started. Treat logs as private, especially after sending real prompts.

```bash
# On the head
docker logs --tail 60 beastllama-1214-v1.4-rank0
# On the worker
docker logs --tail 60 beastllama-1214-v1.4-rank1
```

Stop the pair from the head with the same SSH destination.

```bash
python3 quickstart.py user@WORKER_FABRIC_IPV4 --stop
```

If the worker goes offline, the helper stops the matching head and reports the worker as unconfirmed. Retry `--stop` when the worker reconnects. You can also run `cd ~/beastllama-1214-v1.4 && python3 -IB serve/node.py stop 1 HEAD_FABRIC_IPV4` directly on the worker, replacing the last argument with the original head address.

Keep the data directory for reuse. When [reporting a problem](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/issues), include the recipe tag (`v1.4`), step, sanitized error, the two free-memory readings, GPU and driver versions, and whether the failure happens on cold or repeat input. Omit private prompts, replies, tokens, account information, host names and addresses.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 calibration and polishing experiments. It helped us share this work with the local AI community.
