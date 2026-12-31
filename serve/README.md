# Serve v1.9.1 on two DGX Sparks

For automatic setup and profile switching, use the [quick start](../README.md). This page covers manual deployment.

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

Wait for `V12_X3GM_GU128_2P kernels loaded`, `W12_X3GM_W1 kernels loaded`, `W10_DENSE_SEQUENCE rank=N cutoff=4096 fp8=true lt=false`, `V12_ENGRAM_PREFETCH_FULL init=1` (on rank 0), `V15_X3LD_COMPACT_TILES rank=N max_r=64 ready` and `BEAST_16_HEAD_K3 loaded rank=N k2=8 bytes=165478400` on each rank (the historical K3 label also covers K4). You should also see `V11_STRICT_GRID rank=N` and `V11_DIRECT_X rank=N` on both ranks, plus `V11_VISION_BOUNDARY`, `V11_ADAPTIVE_DRAFT`, `ROWGRAPHS_PRECAPTURED count=59 cap=64`, `V151_QUEUE_FIX rank=0 long_chunk=512 vision_cutin=1` and `V151_HOST_QUEUE_FIX queue_pace=1 vision_cutin=1` on the head. On the head look for `Pillow ... decodes the formats other than PNG`. The head must print `V14_FAIR_SHORT_C8 mode=2`. The worker prints a JSON load receipt with `rank` 1, `pool` 1050624 and `drafts` true. The worker follows the head's scheduling decisions and has no scheduler banner. Check the API before sending traffic.

```bash
curl --noproxy '*' -fsS "http://127.0.0.1:${BEAST_PORT:-8899}/health"
curl --noproxy '*' -fsS "http://127.0.0.1:${BEAST_PORT:-8899}/v1/models"
```

Drain active requests. Stop the head first, then the worker. If one fails, stop the other before retrying.

The [v1.9.1 pure-exact profile](v15.env) sets `TF_DS_GRAPH_CAP=128`, `TF_DS_V17_ENGRAM_ALIAS=1`, `TF_DS_V17_NVME_DIRECT=1`, `TF_DS_NVME_SPILL_MIN_TOKENS=65536`, `TF_DS_V18_ENGINE_CPU=19`, `TF_DS_L2PF_{O,F,X}_MB=6/10.75/9`, `TF_DS_L2PF_PACE_GBPS=200`, `TF_DS_V17_BUS_PIECES=4`, `TF_DS_V17_BUS_LEAD_US=18`, 1,048,576-token context, eight streams and all 384 routed experts, with **256 MiB RAM / 64 GiB direct NVMe prompt cache** (`--prompt-cache-gib 0.25 --learn --learn-gib 64`). Experimental kernels stay OFF by default (`TF_DS_V19_ATTN_CUDA=0`, `TF_DS_V19_IDLE_BUNDLE=0`, `TF_DS_V17_ADMIT_COALESCE_MS=0`, `TF_DS_V18_BLOCK_VERIFY=0`, `TF_DS_W3_LINEAR=0`, `TF_DS_V17_RB_DECODE=0`) for exact `1.0000` batch parity and clean `96 (0w) / 86 (1w)` Tool-Eval safety.

Both ranks enable `TF_DS_V14_FAIR_SHORT_C8=2`, `TF_DS_GRAPHS_PRIME=1`, `TF_DS_X3LD_COMPACT_TILES=1`, `TF_DS_V15_LONG_CONC_CHUNK=512`, `TF_DS_V15_QUEUE_PACE=1` and `TF_DS_V15_VISION_CUTIN=1`. This adds primed short-row CUDA graphs (capped at 64 so unified RAM stays clear under ReceiptBench Tool-Eval), compact live decode tiles for `R<=64`, sampled prefix caching (`top_k <= 64`), single idle warm cut-in with a one-decode-round cooldown ahead of an idle cold head, 512-row concurrent chunking for aligned `>24K` text fills, 2-round pacing while requests are queued, and short (`<=2,048`-token) cold Vision cut-in via the isolated borrowed image bank.

Standard starts without `TF_DS_RANK_OVERLAY`. **Unlocked (`v15_ub06`)** uses the release-pinned `runtime/unlocked.json` pair (`rank0of2-v15_ub06.ovl` and `rank1of2-v15_ub06.ovl`, 258 entries each). For a manual overlay deployment, verify each rank file and its base digest before launch, mount it read-only, and set `TF_DS_RANK_OVERLAY` inside that container to its own file. Require a matching `BEAST_RANK_OVERLAY rank=N entries=258 bytes=1226139648` load receipt on each rank. An unmatched pair must stay offline.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 calibration and polishing. That work helped us share this recipe freely with the local AI community. The measured serving runs used two local Sparks.
