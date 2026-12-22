# Serve c66a on two DGX Sparks

Run [rank.sh](rank.sh) from the recipe root on each node. Rank 1 is the worker. Rank 0 serves an unauthenticated API on **127.0.0.1:8899**. Keep the fabric private to the two ranks.

## Prepare both containers

The measured image was private. Provide a Linux aarch64 environment on each GB10 with Bash, GNU coreutils, host networking and IPC, unlimited locked memory, GPU access and `/dev/infiniband`. Use the CUDA driver, CUDA 13 cuBLAS and cuBLASLt, NCCL 2 with the `spcx` plugin, libibverbs with mlx5 support and Linux asynchronous I/O. For JPEG, WebP and other non-PNG vision inputs the head also needs Python 3 with Pillow. Check that it is available to `python3 -I -c 'import PIL'` in the container. The RDMA proxy uses CPU 16. Serving threads use CPUs 0–15 and 18–19.

Verify the [engine build](../engine/README.md), [runtime kit](../runtime/kit.sha256) and [prepared weights](../prepare/README.md) after transfer. Mount the inputs read-only. **Also bind the kit's `wave44.cubin` at `/opt/wave44.cubin` on both nodes.** The engine loads this fixed path at startup even with expert pruning off.

Export these variables inside each container. Paths may differ between nodes.

| Variable | Value |
| --- | --- |
| `BUILD` | Output directory from `engine/build.sh`. Defaults to `work/build`, the parent of `release/`. |
| `MODEL` | StageB snapshot. Rank 0 needs the tokenizer, template, index and vision weights in shard 41. Rank 1 uses the same `config.json`. |
| `HEADS_DIR` | K4 heads, default `$MODEL/p16`. |
| `KIT` | Extracted `kit/` including the three files installed by `prepare/sidecars.py`. |
| `RANK_DIR` | Directory containing one regular `rankNof2-super-v2-stageb.bin` for the local rank. |
| `ENGRAM` | Directory containing only native `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors`. Both nodes need both files. |
| `TF_TP_MASTER` | Rank 0's private fabric IPv4 address, identical on both nodes. |
| `TF_RDMA_DEVICES` | Two local verbs device names, comma-separated in matching rail order. |
| `NCCL_SOCKET_IFNAME` | Local network interface for the fabric. |

Check rail and interface names with `rdma link show` and `ip -br address`. The defaults are `TF_TP_PORT=29620` on rank 0, `TF_RDMA_GID_INDEX=3`, `NCCL_IB_GID_INDEX=$TF_RDMA_GID_INDEX` and `NCCL_IB_HCA=$TF_RDMA_DEVICES`. Override these for your fabric. Set `BEAST_PORT` to change the loopback port.

## Check and start

Set `RANK=1` on the worker and `RANK=0` on the head. Run both checks on each node. Both work offline without GPU access.

```bash
bash serve/rank.sh "$RANK" --dry-run
bash serve/rank.sh "$RANK" --check
```

`--dry-run` prints the profile and quoted command. `--check` checks the executable, paths and cache size, then hashes the K4 head, model config and Wave44 mount. Verify the full artifact hashes separately. Confirm both GPUs and selected ports are free. Start the worker first, then the head in the other container.

| Container | Foreground command |
| --- | --- |
| Worker | `bash serve/rank.sh 1` |
| Head | `bash serve/rank.sh 0` |

Wait for `W10_DENSE_SEQUENCE rank=N cutoff=4096 fp8=true lt=true` and `BEAST_16_HEAD_K3 loaded rank=N k2=8 bytes=165478400` on each rank. The historical K3 label also covers K4. On the head look for `Pillow ... decodes the formats other than PNG`. Without Pillow only PNG is available. From another shell on rank 0, confirm `status` is `ok`, `warming` is false and the model is `BeastLlama-dsv41-1214`.

```bash
curl --noproxy '*' -fsS "http://127.0.0.1:${BEAST_PORT:-8899}/health"
curl --noproxy '*' -fsS "http://127.0.0.1:${BEAST_PORT:-8899}/v1/models"
```

Stop the head and then the worker with Ctrl+C. If one fails, stop the other before retrying.

The [profile](c66a.env) preserves strict target verification, six routed experts and the shared expert. The head's `--prompt-cache-gib 0.46875` sets the measured 480 MiB cache independently of the recorded `BEAST_PROMPT_CACHE_GIB=0.5` environment entry. IGDREM and DFPMI are disabled, so their paths are empty.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 calibration and polishing. That work helped us share this recipe freely with the local AI community. The measured serving run used two local Sparks.
