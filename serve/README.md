# Serve v1.3 on two DGX Sparks

Run [rank.sh](rank.sh) from the recipe root on each node. Rank 1 is the worker. Rank 0 serves an unauthenticated API on **127.0.0.1:8899**. Keep the fabric private to the two ranks.

## Prepare both containers

Use the same Linux aarch64 container environment as v1.0: Bash, GNU coreutils, host networking and IPC, unlimited locked memory, GPU access, `/dev/infiniband`, CUDA 13 cuBLAS/cuBLASLt, NCCL 2 with `spcx`, libibverbs with mlx5 and Linux AIO. For JPEG, WebP and other non-PNG vision inputs the head also needs Python 3 with Pillow importable from `python3 -I -c 'import PIL'`. The RDMA proxy uses CPU 16; serving threads use CPUs 0–15 and 18–19.

Verify the [engine build](../engine/README.md), [runtime kit](../runtime/kit.sha256) and [prepared weights](../prepare/README.md) after transfer. Mount inputs read-only. **Bind the kit's `wave44.cubin` at `/opt/wave44.cubin` on both nodes.** The engine loads this fixed path at startup even with expert pruning off.

Export these variables inside each container. Paths may differ between nodes.

| Variable | Value |
| --- | --- |
| `BUILD` | Output directory from `engine/build.sh` or extracted `build/`. Defaults to `work/build`, the parent of `release/`. |
| `MODEL` | StageB v1.0 snapshot. Rank 0 needs the tokenizer, template, index and vision weights in shard 41. Rank 1 uses `config.json`. |
| `HEADS_DIR` | K4 heads, default `$MODEL/p16`. |
| `KIT` | Extracted v1.0 `kit/` including the three files installed by `prepare/sidecars.py`. |
| `RANK_DIR` | Directory containing one regular `rankNof2-super-v2-stageb.bin` for the local rank. |
| `ENGRAM` | Directory containing only native `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors`. Both nodes need both files. |
| `TF_TP_MASTER` | Rank 0's private fabric IPv4 address, identical on both nodes. |
| `TF_RDMA_DEVICES` | Two local verbs device names, comma-separated in matching rail order. |
| `NCCL_SOCKET_IFNAME` | Local network interface for the fabric. |

Check rail and interface names with `rdma link show` and `ip -br address`. Defaults are `TF_TP_PORT=29620`, `TF_RDMA_GID_INDEX=3`, `NCCL_IB_GID_INDEX=$TF_RDMA_GID_INDEX` and `NCCL_IB_HCA=$TF_RDMA_DEVICES`. Set `BEAST_PORT` to change the loopback port.

## Check and start

Set `RANK=1` on the worker and `RANK=0` on the head. Both checks work offline without GPU access.

```bash
bash serve/rank.sh "$RANK" --dry-run
bash serve/rank.sh "$RANK" --check
```

`--dry-run` prints the profile and quoted command. `--check` verifies the executable, paths, cache size, K4 head, model config and Wave44 mount. Verify full artifact hashes separately. Confirm both GPUs and ports are free, then start the worker first and the head second.

| Container | Foreground command |
| --- | --- |
| Worker | `bash serve/rank.sh 1` |
| Head | `bash serve/rank.sh 0` |

Wait for `V12_X3GM_GU128_2P kernels loaded`, `W12_X3GM_W1 kernels loaded`, `W10_DENSE_SEQUENCE rank=N cutoff=4096 fp8=true lt=false`, `V12_ENGRAM_PREFETCH_FULL init=1` (on rank 0) and `BEAST_16_HEAD_K3 loaded rank=N k2=8 bytes=165478400` on each rank (the historical K3 label also covers K4). You should also see `V11_STRICT_GRID rank=N` and `V11_DIRECT_X rank=N` on both ranks, plus `V11_VISION_BOUNDARY` and `V11_ADAPTIVE_DRAFT` on the head. On the head look for `Pillow ... decodes the formats other than PNG`. Confirm health before use:

```bash
curl --noproxy '*' -fsS "http://127.0.0.1:${BEAST_PORT:-8899}/health"
curl --noproxy '*' -fsS "http://127.0.0.1:${BEAST_PORT:-8899}/v1/models"
```

Stop the head first, then the worker. If one fails, stop the other before retrying.

The [v1.3 profile](v13.env) enables the verified prefill and reliability stack (one-pass `W1` MoE with `PANEL_ROWS=16384`, 2-pass FP8 `BM=128` gate/up, batched `wo_a`, `R32_DENSE=1` / `R32_CUT=1`, sharded QKV with async RoCE overlap, full-layer Engram prefetch with BF16 exchange, owned-row cold Engram, early gather fence, and row-gated R32 compressed attention `TF_R32_ATTN=1` / `TF_R32_ATTN_MODE=comp` / `TF_R32_ATTN_QREG=0` / `TF_R32_ATTN_MIN_ROWS=2048` so short tool turns stay on Triton), strict target verification, all 384 routed experts (six routed plus shared per token), zero pruning, 768 MiB prompt cache per rank (`--prompt-cache-gib 0.75`), IGDREM off and DFPMI off. Optional `TF_DS_RANK_OVERLAY=/path/to/rank.ovl` applies a read-only `TFDSRK01` delta overlay over sealed base rank caches (`0` cost when unset).

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 calibration and polishing. That work helped us share this recipe freely with the local AI community. The measured serving runs used two local Sparks.
