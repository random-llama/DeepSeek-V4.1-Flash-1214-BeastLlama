# Rebuild the BeastLlama 1214 v1.9.1 engine

One NVIDIA DGX Spark (GB10) can build the Linux ARM64 API server and TP=2 worker. Only the tokenizer is needed from the checkpoint. The build runs offline without starting a service or benchmark. See the [top-level recipe](../README.md) for external assets, two-machine setup and serving settings.

Over v1.5.1, **v1.9.1 adds 11 files and modifies 29 files** (cumulative v1.6–v1.9.1, 44 CUDA fatbins total, all clean of `discard.global.L2`, 5 standalone cubins reused):

- **Split-tier direct NVMe prompt cache (`v1.6`/`v1.7`/`v1.7.1`):** `snap_disk.zig`, `prompt_cache.zig` (`TF_DS_NVME_SPILL=1`, `TF_DS_NVME_SPILL_MIN_TOKENS=65536`, `TF_DS_V17_NVME_DIRECT=1`, `--prompt-cache-gib 0.25 --learn --learn-gib 64`).
- **Engram scratch alias (`v1.7.1`):** `prompt.zig` (`TF_DS_V17_ENGRAM_ALIAS=1`, frees ~712 MiB per Spark).
- **L2 prefetch, bus pacing, CPU pinning and graph cap (`v1.8` + `v1.9` K0 fix):** `dsv41_ops.cu`, `ops.zig`, `round.zig`, `lanes.zig`, `model.zig` (`TF_DS_GRAPH_CAP=128`, `TF_DS_V18_ENGINE_CPU=19`, `TF_DS_L2PF_{O,F,X}_MB=6/10.75/9`, `TF_DS_L2PF_PACE_GBPS=200`, `TF_DS_V17_BUS_PIECES=4`, `TF_DS_V17_BUS_LEAD_US=18`).
- **Opt-in experimental kernels (OFF by default in `serve/v15.env`):** `attn_decode.cu` (`TF_DS_V19_ATTN_CUDA=0`, plus `TF_DS_V19_ATTN_CUDA_SP`), `w3_glinear.cu` (`TF_DS_W3_LINEAR=0`), `rb_decode.cu` (`TF_DS_V17_RB_DECODE=0`), `block_verify.zig` (`TF_DS_V18_BLOCK_VERIFY=0`).

Over v1.4, **v1.5 adds 1 file and modifies 8 files**:

- **Compact live decode tiles (`TF_DS_X3LD_COMPACT_TILES=1`):** new `zig/kernels/cuda/dsv41/compact_prep.cu` (`dsv41_compact_prep.fatbin`, `sm_121a`, 46 regs, 0 spills, 23,136 B shared memory) and `exl3_experts.zig` integration covering strict TP2 decode batches `R=17..64`, stride 16, 385 expert IDs and 7 slots.
- **MXFP8 unit-scale MMA:** `pfdense_fp8.cuh` and `x3gm3_fp8.cu` updates for `sm_121a`.
- **Graph priming (`TF_DS_GRAPHS_PRIME=1`):** `model.zig` primes short-row CUDA graphs with matching `in_verify` and host-buffer sync guards while `serve/v15.env` keeps `TF_DS_GRAPH_CAP=64`.
- **Sampled prefix cache and Wave 2c fairness:** `lanes.zig` and `lane_host.zig` unlock prefix reuse and `callPrefixPlan` for sampled chat (`top_k <= 64`) and concurrent peers, protect untracked live stripe borrows (`reuse.saved`), fix `encMidBetween` warm-delta row accounting, and cap idle warm cut-ins at 1 with a one-decode-round cooldown ahead of an idle cold head.

DeepSeek sampling retains `top_k` from 1 through 64 (0 disables the filter; values above 64 return HTTP 400 before streaming under positive temperature).

## Prepare the source

Use a clean checkout with LF line endings, Python 3.10 or later and Git. From the repository root, download the pinned [BertholomusAI TensorFold 1.0.2 source](https://github.com/bertholomus/TensorFold/tree/fbbc97132cd004237d9887b8d3185896efaedc5c).

```bash
pin=fbbc97132cd004237d9887b8d3185896efaedc5c
mkdir -p work
curl -fL --retry 3 -o work/TensorFold.tar.gz \
  "https://github.com/bertholomus/TensorFold/archive/${pin}.tar.gz"
python3 engine/prepare.py work/TensorFold.tar.gz work/source
```

Use a new destination. The offline script verifies 1,102 upstream files, applies the cumulative [v1.9.1 patch](beastllama-v191.patch) without using the parent Git repository and verifies all **1,201 resulting files**.

## Compile on one Spark

Use Linux aarch64 with Bash, GNU coreutils, GNU tar, Python, Git, a CUDA-compatible host C++ compiler, Zig **0.17.0**, CUDA development headers, `nvcc`, `ptxas` and the NVRTC 13 shared library. Set `MODEL_DIR` to the directory containing the published `tokenizer.json`. Choose a new build directory for each attempt.

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
JOBS=4 bash engine/build.sh work/source work/build "$MODEL_DIR/tokenizer.json"
(cd work/build && sha256sum --check release.sha256)
```

The [build script](build.sh) verifies the tokenizer and sources, prepares the 44 CUDA images, runs P06 tokenizer checks and Zig host tests, then builds both executables. Use the same build on both ranks.

| Program | Path beneath `work/build/` | Embedded fatbins in v1.5 |
| --- | --- | ---: |
| API server | `release/native/bin/tensorfold-native` | 38 |
| Worker | `release/bin/tf-dsv41-lanes` | 24 |

`JOBS` limits parallel compilation. Use `ZIG`, `NVCC` and `NVRTC_LIB` for custom tool or library paths. Keep the CUDA compiler, headers and libraries consistent.

## Compare the build

The v1.9.1 release build uses 44 CUDA fatbins (`sm_121a`, zero `discard.global.L2`, zero spills) and Zig 0.17.0, passing `679/679` ARM64 Zig unit tests (`22/22` steps) and `10/10` release build steps. Compare your local manifest against the release digests below.

| SHA-256 scope | Digest |
| --- | --- |
| Selected upstream source inventory | `662bbd779ba7e39f2038bd59349c1942fc0daed7a54df5bb6bc7e535e35df8e2` |
| [Patched source inventory](source.sha256) (`1,201` files) | `85a4c6da98acbe8b8ff5074d3f6f52f37d1382b678c4b9e4362dddd9f17c785b` |
| `beastllama-v191.patch` | `32d4a8317f0d20adc9271046e46eecda313718c70d78e412d330ddb840b37082` |
| [Six CUDA inputs](cuda.sha256) | `4ef9868a74665d9e166f01ed1279b1350db10c4b1d1c8d1742c007b3b11026bf` |
| [44 fatbins](fatbins.sha256) | `778cdacf1ed6479881ec41e38c54e7c348240220edb7134f6ba1fa3797f01fc6` |
| `tensorfold-native` | `b854150216813ded4e7bcb5afc2a70e4e2d1e721969d8093197348669450bf78` |
| `tf-dsv41-lanes` | `5d5138d6819d6a479baeb64e32a59b1c10d1505fc76f3509cbcf7dde4a07519f` |
| `beastllama-1214-linux-arm64-v1.9.1.tar.gz` | `aadbbe6301e27e58b115cd97aef1ca12d9c750e7fb86c9fd9b1a1ae79b870a86` |

### CUDA inputs and reproducibility

All 41 fatbins in v1.5 (including the new `dsv41_compact_prep.fatbin`, `e243bf40e2ec375943742b916773a4cc47b1ef9971188fceff8a340151313ce1`) were compiled on host CUDA 13.0.88. Each executable embeds its own subset (38 server, 24 worker). The release archive contains no loose fatbins.

Both executables also embed five standalone cubins matching v1.3/v1.4. Set these optional variables if you have the measured inputs:

| Variable | Expected input |
| --- | --- |
| `FATBIN_DIR` | Directory containing the 41 files listed in `fatbins.sha256`, directly by filename |
| `CHAIN58_CUBIN` | Path to `chain58.cubin` |
| `ENGRAM_BF16_CUBIN` | Path to `engram_bf16.cubin` |
| `GU160_CUBIN` | Path to `gu160.cubin` |

The script rejects supplied files with mismatched hashes and compiles from source for unset variables. A single toolchain can produce different fatbins. Verify behavior and performance locally.

### Serving configuration

Keep strict target verification, six routed experts plus the shared expert, `TF_W44_MASS=off`, `TF_R32_ATTN=1`, `TF_R32_ATTN_MODE=comp`, `TF_R32_ATTN_QREG=0`, `TF_R32_ATTN_MIN_ROWS=2048`, `TF_DS_X3GM_NVF4=0`, `TF_RDMA_F16=0`, `TF_DS_GRAPH_CAP=64`, `TF_DS_GRAPHS_PRIME=1`, `TF_DS_X3LD_COMPACT_TILES=1`, `TF_DS_V15_LONG_CONC_CHUNK=512`, `TF_DS_V15_QUEUE_PACE=1` and `TF_DS_V15_VISION_CUTIN=1` on both ranks (with `--prompt-cache-gib 1.125`). Leave `EXPERT_TOPP` unset.

Optional `TF_DS_RANK_OVERLAY=/path/to/rank.ovl` loads a read-only `TFDSRK01` delta over a sealed base rank cache. An empty or unset value uses the base cache alone.

## Attribution

Read [NOTICE](NOTICE) for the change history and contribution map. Preserve the [TensorFold fork notices](licenses/tensorfold/NOTICE), [DeepSeek family attribution](licenses/tensorfold/tools/dsv41-zig/ATTRIBUTION.md), [Wave 14 and R32 notices](licenses/wave14/NOTICE), [MiaAI-Lab notice](licenses/mia1017/NOTICE) and the license files in this directory. The [Apache 2.0 license](licenses/tensorfold/LICENSE) covers our engine changes, including the adapted MXFP8 (`0252`) and compact live tile (`0258`) ideas credited to `wojo/ArcFlash-DSV41-1214-4M-2x-Spark`. Third-party files retain their own terms.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 precision calibration and polishing. That work helped us share this recipe freely with the local AI community.
