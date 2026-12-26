# Rebuild the BeastLlama 1214 v1.4 engine

One NVIDIA DGX Spark (GB10) can build the Linux ARM64 API server and TP=2 worker. Only the tokenizer is needed from the checkpoint. The build runs offline without starting a service or benchmark. See the [top-level recipe](../README.md) for external assets, two-machine setup and serving settings.

The short-prompt scheduler in `lanes.zig` and `model.zig` lets four to seven active streams take up to two decode turns while another short prompt enters prefill. Set `TF_DS_V14_FAIR_SHORT_C8=2` on both ranks to use it. The streaming parser and CUDA inputs are unchanged from v1.3.

DeepSeek sampling supports `top_k` from 1 through 64. Use 0 for the full vocabulary. With positive temperature, values above 64 return HTTP 400 before the response stream opens or the request reaches the GPU. Greedy decoding ignores `top_k`. The nucleus sampler also handles the case where floating-point rounding leaves the sum just below `top_p` after the last candidate.

## Prepare the source

Use a clean checkout with LF line endings, Python 3.10 or later and Git. From the repository root, download the pinned [BertholomusAI TensorFold 1.0.2 source](https://github.com/bertholomus/TensorFold/tree/fbbc97132cd004237d9887b8d3185896efaedc5c).

```bash
pin=fbbc97132cd004237d9887b8d3185896efaedc5c
mkdir -p work
curl -fL --retry 3 -o work/TensorFold.tar.gz \
  "https://github.com/bertholomus/TensorFold/archive/${pin}.tar.gz"
python3 engine/prepare.py work/TensorFold.tar.gz work/source
```

Use a new destination. The offline script verifies 1,102 upstream files, applies the cumulative [v1.4 patch](beastllama-v14.patch) without using the parent Git repository and verifies all 1,189 resulting files.

## Compile on one Spark

Use Linux aarch64 with Bash, GNU coreutils, GNU tar, Python, Git, a CUDA-compatible host C++ compiler, Zig **0.17.0**, CUDA development headers, `nvcc`, `ptxas` and the NVRTC 13 shared library. Set `MODEL_DIR` to the directory containing the published `tokenizer.json`. Choose a new build directory for each attempt.

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
JOBS=4 bash engine/build.sh work/source work/build "$MODEL_DIR/tokenizer.json"
(cd work/build && sha256sum --check release.sha256)
```

The [build script](build.sh) verifies the tokenizer and sources, prepares the CUDA images, runs P06 tokenizer checks and Zig host tests, then builds both executables. Use the same build on both ranks.

| Program | Path beneath `work/build/` | Embedded fatbins in v1.4 |
| --- | --- | ---: |
| API server | `release/native/bin/tensorfold-native` | 37 |
| Worker | `release/bin/tf-dsv41-lanes` | 23 |

`JOBS` limits parallel compilation. Use `ZIG`, `NVCC` and `NVRTC_LIB` for custom tool or library paths. Keep the CUDA compiler, headers and libraries consistent.

## Compare the build

The v1.4 release build passed 621 host tests, six tokenizer checks and all ten build steps. The command above checks your executables against your local manifest. Compare it with the release digests below.

| SHA-256 scope | Digest |
| --- | --- |
| Selected upstream source inventory | `662bbd779ba7e39f2038bd59349c1942fc0daed7a54df5bb6bc7e535e35df8e2` |
| [Patched source inventory](source.sha256) | `dfa6e8585da332714ee30fb198815fc678f986b134158b55abf5278f9a1bb50d` |
| `beastllama-v14.patch` | `b7885154e00be58f414006a66f46fd3c659b3ab197c326c8cf350a21170a4901` |
| [Six CUDA inputs](cuda.sha256) | `4ef9868a74665d9e166f01ed1279b1350db10c4b1d1c8d1742c007b3b11026bf` |
| [40 fatbins](fatbins.sha256) | `7df477bed4d2bca240f90d22c720bfe9aa34b5f6df845174bf64dd0ef12f8a66` |
| `tensorfold-native` | `bac5816a94ad3c641efad1b89b256c498c2ae2ee8527f8a6fcc359d860547bee` |
| `tf-dsv41-lanes` | `6b6d670f70735120e3105017e442384b9bd90ad04c0b8f811fbe96b17615c1cb` |
| `beastllama-1214-linux-arm64-v1.4.tar.gz` | `c9477f1aa60f82ccc386d15b27681190d767d2179a42132fe50bf8e4a41ff6c2` |

### CUDA inputs and reproducibility

The release build reused all 40 verified fatbins from v1.3. The inventory combines 36 images built with CUDA 13.3.73 and four built with CUDA 13.0 (`dsv41_r32_attn`, `dsv41_r32_dense`, `dsv41_x3gm3_fp8` and `dsv41_x3gm_plan`). Each executable embeds its own subset. The release archive contains no loose fatbins.

Both executables also embed five standalone cubins matching v1.3. The build compiled `ordered48` and `mhc_finish` and reused three verified cubins. Set these optional variables if you have the measured inputs.

| Variable | Expected input |
| --- | --- |
| `FATBIN_DIR` | Directory containing the 40 files listed in `fatbins.sha256`, directly by filename |
| `CHAIN58_CUBIN` | Path to `chain58.cubin` |
| `ENGRAM_BF16_CUBIN` | Path to `engram_bf16.cubin` |
| `GU160_CUBIN` | Path to `gu160.cubin` |

The script rejects supplied files with mismatched hashes and compiles from source for unset variables. A single toolchain can produce different fatbins. `nvcc` can also generate a different private symbol in `chain58.cubin`. Check `work/build/embedded.sha256` for cubin hashes and `work/build/fatbins.diff` if the fatbin inventory differs. Pinned inputs alone cannot guarantee identical executables. Verify behavior and performance locally.

### Serving configuration

Keep strict target verification, six routed experts plus the shared expert, `TF_W44_MASS=off`, `TF_R32_ATTN=1`, `TF_R32_ATTN_MODE=comp`, `TF_R32_ATTN_QREG=0`, `TF_R32_ATTN_MIN_ROWS=2048`, `TF_DS_X3GM_NVF4=0` and `TF_RDMA_F16=0` on both ranks. Leave `EXPERT_TOPP` unset.

Optional `TF_DS_RANK_OVERLAY=/path/to/rank.ovl` loads a read-only `TFDSRK01` delta over a sealed base rank cache. An empty or unset value uses the base cache alone.

## Attribution

Read [NOTICE](NOTICE) for the change history and contribution map. Preserve the [TensorFold fork notices](licenses/tensorfold/NOTICE), [DeepSeek family attribution](licenses/tensorfold/tools/dsv41-zig/ATTRIBUTION.md), [Wave 14 and R32 notices](licenses/wave14/NOTICE), [MiaAI-Lab notice](licenses/mia1017/NOTICE) and the license files in this directory. The [Apache 2.0 license](licenses/tensorfold/LICENSE) covers our engine changes. Third-party files retain their own terms.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 precision calibration and polishing. That work helped us share this recipe freely with the local AI community.
