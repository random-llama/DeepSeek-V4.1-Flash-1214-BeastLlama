# Getting your first reply

Run commands on the first Spark from the v1.0 checkout. Use the same private IPv4 address and SSH username throughout.

```bash
python3 quickstart.py user@WORKER_FABRIC_IPV4 --check
```

| Symptom | What to check |
| --- | --- |
| SSH fails or asks a question | Connect directly with SSH once, verify the host key through a trusted channel and set up normal SSH access. Confirm `ssh -o BatchMode=yes user@WORKER_FABRIC_IPV4 hostname` returns the worker's hostname. |
| The helper cannot identify the private link | Run `ip route get WORKER_FABRIC_IPV4` on the head. Its source IP should belong to the private Spark fabric. Check `rdma link show` on both machines for two active ports. Use the [manual setup](serve/README.md) for custom rail names, GID indexes or network topology. |
| A download or transfer stops | Check free space with `df -h "$HOME"` and `docker system df`. Check the model repository and registry are reachable. Retry with the same working directory so verified files can be reused. Avoid running duplicate downloads. |
| A checksum fails | Check the release tag, file size and checksum inventory before retrying. Keep the original release manifests. Use a clean copy of the affected file. |
| The weights do not fit | GB10 shares memory with the operating system. Check `free -h`, `docker ps` and `nvidia-smi` on both nodes. Wait for model transfers and heavy jobs to finish. During our initial launch a background upload used about 5.5 GiB and the loader refused a 100.4 GiB pack. Keep the memory reserve intact. |
| The API is unavailable | The endpoint is on the first Spark's loopback address. Check the worker and head logs below. Wait for the warmup indicator to clear before testing. |
| The model loads but generation is unexpectedly slow | Check for the two K4 loader messages and the dense prefill cutoff in the [serving guide](serve/README.md). A cold long prompt has to be processed in full. A cached replay is a different workload. |
| JPEG or WebP fails | The head container needs Pillow importable from `python3 -I`. Check the vision startup message. The built-in decoder handles PNG. |

## Inspect or stop this deployment

If quick start fails midway, it prints the last recognized startup stage, exit code, memory status and a recovery hint before removing the containers it started. Use that summary after rollback. The log commands below apply to containers that still exist.

On the head, read the rank 0 startup messages. On the worker, read the rank 1 messages. Treat the logs as private, especially after sending any real prompts.

```bash
# On the head
docker logs --tail 60 beastllama-1214-v1-rank0
# On the worker
docker logs --tail 60 beastllama-1214-v1-rank1
```

Stop the pair from the head with the same SSH destination.

```bash
python3 quickstart.py user@WORKER_FABRIC_IPV4 --stop
```

If the worker goes offline, the helper can stop the matching head and report the worker as unconfirmed. Retry `--stop` when the worker reconnects. You can also run `cd ~/beastllama-1214-v1 && python3 -IB serve/node.py stop 1 HEAD_FABRIC_IPV4` directly on the worker, replacing the last argument with the original head address.

Keep the data directory for reuse. When [reporting a problem](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/issues), include the recipe tag, step, sanitized error, the two free-memory readings, GPU and driver versions, and whether the failure happens on cold or repeat input. Omit private prompts, replies, tokens, account information, host names and addresses.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 calibration and polishing experiments. It helped us share this work with the local AI community.
