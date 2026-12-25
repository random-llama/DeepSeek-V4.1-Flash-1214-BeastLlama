# Getting your first reply (v1.3)

Run commands on the first Spark from the v1.3 checkout. Use the same private IPv4 address and SSH username throughout.

```bash
python3 quickstart.py user@WORKER_FABRIC_IPV4 --check
```

If you already ran **v1.0** (`~/beastllama-1214-v1`), **v1.1** (`~/beastllama-1214-v1.1`), **v1.2** (`~/beastllama-1214-v1.2`) or **v1.2.1** (`~/beastllama-1214-v1.2.1`), quick start for v1.3 uses `~/beastllama-1214-v1.3` so it never overwrites your rollback. To upgrade without re-downloading 417 GB of weights, follow the upgrade instructions in [README.md](README.md#upgrading-from-v121-v12-v11-or-v10).

| Symptom | What to check |
| --- | --- |
| SSH fails or asks a question | Connect directly with SSH once, verify the host key through a trusted channel and confirm `ssh -o BatchMode=yes user@WORKER_FABRIC_IPV4 hostname` returns the worker's hostname. |
| The helper cannot identify the private link | Run `ip route get WORKER_FABRIC_IPV4` on the head. Its source IP should belong to the private Spark fabric. Check `rdma link show` on both machines for two active ports. Use [manual setup](serve/README.md) for custom rail names, GID indexes or network topology. |
| A download or transfer stops | Check free space with `df -h "$HOME"` and `docker system df`. Check the model repository and registry are reachable. Retry with the same working directory so verified files can be reused. Avoid duplicate downloads. |
| A checksum fails | Check the release tag, file size and checksum inventory before retrying. Remember v1.3 pulls weights and `beastllama-1214-runtime-v1.0.tar.gz` from `v1.0`, and `beastllama-1214-linux-arm64-v1.3.tar.gz` from `v1.3`. |
| The weights do not fit | GB10 shares memory with the operating system. Check `free -h`, `docker ps` and `nvidia-smi` on both nodes. Wait for model transfers and heavy jobs to finish. v1.3 keeps the 768 MiB prompt cache per rank and reuses existing scratch for one-pass `W1` MoE (full-layer Engram prefetch adds ~96 MiB/rank; BF16 Engram cuts exchange traffic 2x). |
| The API is unavailable | The endpoint is on the first Spark's loopback address (`127.0.0.1:8899`). Check the worker and head logs below. Wait for `warming` to turn `false`. |
| The model loads but generation is unexpectedly slow | Check for the two K4 loader messages, `V12_X3GM_GU128_2P`, `W12_X3GM_W1`, `V12_ENGRAM_PREFETCH_FULL` and the `V11_*` startup markers in the [serving guide](serve/README.md). A cold long prompt runs in full; a cached replay is a different workload. |
| JPEG or WebP fails | The head container needs Pillow importable from `python3 -I`. Check the vision startup message. The built-in decoder handles PNG. |

## Inspect or stop this deployment

If quick start fails midway, it prints the last recognized startup stage, exit code, memory status and a recovery hint before removing the containers it started. Treat logs as private, especially after sending real prompts.

```bash
# On the head
docker logs --tail 60 beastllama-1214-v1.3-rank0
# On the worker
docker logs --tail 60 beastllama-1214-v1.3-rank1
```

Stop the pair from the head with the same SSH destination.

```bash
python3 quickstart.py user@WORKER_FABRIC_IPV4 --stop
```

If the worker goes offline, the helper stops the matching head and reports the worker as unconfirmed. Retry `--stop` when the worker reconnects. You can also run `cd ~/beastllama-1214-v1.3 && python3 -IB serve/node.py stop 1 HEAD_FABRIC_IPV4` directly on the worker, replacing the last argument with the original head address.

Keep the data directory for reuse. When [reporting a problem](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/issues), include the recipe tag (`v1.3`), step, sanitized error, the two free-memory readings, GPU and driver versions, and whether the failure happens on cold or repeat input. Omit private prompts, replies, tokens, account information, host names and addresses.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 calibration and polishing experiments. It helped us share this work with the local AI community.
