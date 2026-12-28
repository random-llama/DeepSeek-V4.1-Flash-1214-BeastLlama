# Rebuild the BeastLlama 1214 v1.5 engine

One NVIDIA DGX Spark (GB10) can build the Linux ARM64 API server and TP=2 worker. Only the tokenizer is needed from the checkpoint. The build runs offline without starting a service or benchmark. See the [top-level recipe](../README.md) for external assets, two-machine setup and serving settings.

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

Use a new destination. The offline script verifies 1,102 upstream files, applies the cumulative [v1.5 patch](beastllama-v15.patch) without using the parent Git repository and verifies all **1,190 resulting files**.

## Compile on one Spark

Use Linux aarch64 with Bash, GNU coreutils, GNU tar, Python, Git, a CUDA-compatible host C++ compiler, Zig **0.17.0**, CUDA development headers, `nvcc`, `ptxas` and the NVRTC 13 shared library. Set `MODEL_DIR` to the directory containing the published `tokenizer.json`. Choose a new build directory for each attempt.

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
JOBS=4 bash engine/build.sh work/source work/build "$MODEL_DIR/tokenizer.json"
(cd work/build && sha256sum --check release.sha256)
```

The [build script](build.sh) verifies the tokenizer and sources, prepares the 41 CUDA images, runs P06 tokenizer checks and Zig host tests, then builds both executables. Use the same build on both ranks.

| Program | Path beneath `work/build/` | Embedded fatbins in v1.5 |
| --- | --- | ---: |
| API server | `release/native/bin/tensorfold-native` | 38 |
| Worker | `release/bin/tf-dsv41-lanes` | 24 |

`JOBS` limits parallel compilation. Use `ZIG`, `NVCC` and `NVRTC_LIB` for custom tool or library paths. Keep the CUDA compiler, headers and libraries consistent.

## Compare the build

The v1.5 release build compiled with host **CUDA 13.0.88** (`cuda_13.0.r13.0/compiler.36424714_0`) and Zig 0.17.0, passing 6/6 P06 tokenizer checks, the Zig unit suite (`109/109` on the final Wave 2c incremental test run after `495/495` on the full step-1 run) and all ten build steps. Compare your local manifest against the release digests below.

| SHA-256 scope | Digest |
| --- | --- |
| Selected upstream source inventory | `662bbd779ba7e39f2038bd59349c1942fc0daed7a54df5bb6bc7e535e35df8e2` |
| [Patched source inventory](source.sha256) | `fb2278d9f62a2e28e49d76e97a3797e39bb078f16668f78b550ddbeae4358ebb` |
| `beastllama-v15.patch` | `fa2ef3248c898f6306c473917ec25ec93f378a1c14e19bfec3c5b67d408f93c9` |
| [Six CUDA inputs](cuda.sha256) | `4ef9868a74665d9e166f01ed1279b1350db10c4b1d1c8d1742c007b3b11026bf` |
| [41 fatbins](fatbins.sha256) | `de832a594f9753caba6f44643a85d29caf45cc3cad75085cccd7a5d1e03570bf` |
| `tensorfold-native` | `d15d2d980845b8f9b61cf424cb85333045790aff6ac5188f36641b55327cda28` |
| `tf-dsv41-lanes` | `3a4d8c7d7278b5e5c64929d64004c37fdf575740803e110856e32387216aeffa` |
| `beastllama-1214-linux-arm64-v1.5.tar.gz` | `fd5890aaaede7cf463d04cdaad38f9a03f0fe5296fdf918165379eb395dd0806` |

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

Keep strict target verification, six routed experts plus the shared expert, `TF_W44_MASS=off`, `TF_R32_ATTN=1`, `TF_R32_ATTN_MODE=comp`, `TF_R32_ATTN_QREG=0`, `TF_R32_ATTN_MIN_ROWS=2048`, `TF_DS_X3GM_NVF4=0`, `TF_RDMA_F16=0`, `TF_DS_GRAPH_CAP=64`, `TF_DS_GRAPHS_PRIME=1` and `TF_DS_X3LD_COMPACT_TILES=1` on both ranks. Leave `EXPERT_TOPP` unset.

Optional `TF_DS_RANK_OVERLAY=/path/to/rank.ovl` loads a read-only `TFDSRK01` delta over a sealed base rank cache. An empty or unset value uses the base cache alone.

## Attribution

Read [NOTICE](NOTICE) for the change history and contribution map. Preserve the [TensorFold fork notices](licenses/tensorfold/NOTICE), [DeepSeek family attribution](licenses/tensorfold/tools/dsv41-zig/ATTRIBUTION.md), [Wave 14 and R32 notices](licenses/wave14/NOTICE), [MiaAI-Lab notice](licenses/mia1017/NOTICE) and the license files in this directory. The [Apache 2.0 license](licenses/tensorfold/LICENSE) covers our engine changes, including the adapted MXFP8 (`0252`) and compact live tile (`0258`) ideas credited to `wojo/ArcFlash-DSV41-1214-4M-2x-Spark`. Third-party files retain their own terms.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 precision calibration and polishing. That work helped us share this recipe freely with the local AI community.
