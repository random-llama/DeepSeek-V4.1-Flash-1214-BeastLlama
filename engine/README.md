# Rebuild the BeastLlama 1214 v1.2.1 engine

This directory builds the **v1.2.1** server and TP=2 worker for Linux on NVIDIA GB10. It contains a single cumulative source patch over pinned TensorFold 1.0.2, six CUDA inputs (adding standalone `engram_bf16.cu` over v1.2), hash inventories and license notices. A build does not load weights, start a service or run a benchmark. Use the [top-level recipe](../README.md) for the two-machine setup, external assets and serving configuration.

## Prepare the source

Use a clean checkout of this release with LF line endings, Python 3.10 or newer and Git. From the repository root, download the [BertholomusAI TensorFold 1.0.2 source](https://github.com/bertholomus/TensorFold/tree/fbbc97132cd004237d9887b8d3185896efaedc5c).

```bash
pin=fbbc97132cd004237d9887b8d3185896efaedc5c
mkdir -p work
curl -fL --retry 3 -o work/TensorFold.tar.gz \
  "https://github.com/bertholomus/TensorFold/archive/${pin}.tar.gz"
python3 engine/prepare.py work/TensorFold.tar.gz work/source
```

The destination must be new. The script reads the 1,102 required upstream files directly from the archive, checks their combined SHA-256, applies `beastllama-v121.patch` outside any parent checkout and verifies all **1,189** resulting files (restoring `dsv41_ops.cu` to v1.1, removing `dsv41_x3gm3_nvf4` from `zig/build/cuda.zig` and `kernels.zig`, loading standalone `engram_bf16.cubin` in `ops.zig`, failing closed on NVF4 in `exl3_x3gm.zig`, and adding optional `TF_DS_RANK_OVERLAY` in `weights.zig`). No installation or network access occurs during reconstruction.

## Compile on one Spark

Use a Linux aarch64 build environment with Bash, GNU coreutils, GNU tar, Python, Git, a CUDA-compatible host C++ compiler, Zig **0.17.0**, CUDA development headers, nvcc, ptxas and the NVRTC 13 shared library. Only the tokenizer is needed from the checkpoint during compilation.

```bash
# Set MODEL_DIR to the directory containing the published tokenizer.json.
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
JOBS=4 bash engine/build.sh work/source work/build "$MODEL_DIR/tokenizer.json"
(cd work/build && sha256sum --check release.sha256)
```

Use a new output directory on each attempt. The script checks the tokenizer digest, takes a clean copy of the selected sources, compiles the device code (including standalone `engram_bf16.cubin`), builds all **40** CUDA fatbins, runs the P06 tokenizer checks and Zig host tests, then builds these executables.

| Program | Path beneath the output directory |
| --- | --- |
| API server | `release/native/bin/tensorfold-native` |
| Worker | `release/bin/tf-dsv41-lanes` |

`JOBS` limits parallel compilation. Use `ZIG`, `NVCC` and `NVRTC_LIB` for custom executable or library paths. Supply absolute paths or executable names available on `PATH`. Keep the compiler and headers consistent. Run once and use the same artifacts on both ranks.

## Compare the build

| SHA-256 scope | Digest |
| --- | --- |
| Selected upstream sources, before patching | `662bbd779ba7e39f2038bd59349c1942fc0daed7a54df5bb6bc7e535e35df8e2` |
| [Public v1.2.1 source inventory](source.sha256), after patching (1,189 files) | `2a21f30cc25cdfe2c90b0bdafc02b43ffdb163594c2d462ddf0aca74b2cc7055` |
| Patch `beastllama-v121.patch` | `bc19cb32e3d7ed7a9e3e4dfc63f0e50188cc5384e4983534ef5420e80519d0f6` |
| [v1.2.1 CUDA inputs](cuda.sha256) (6 files) | `4ef9868a74665d9e166f01ed1279b1350db10c4b1d1c8d1742c007b3b11026bf` |
| [v1.2.1 fatbin inventory](fatbins.sha256) (40 fatbins) | `7df477bed4d2bca240f90d22c720bfe9aa34b5f6df845174bf64dd0ef12f8a66` |
| Public v1.2.1 `tensorfold-native` | `68d91e0aa8e748eaf7df032a1be708ff0b91769414b4dde7dc3abdb48f34167d` |
| Public v1.2.1 `tf-dsv41-lanes` | `c17b77925edbf65bbcf464ac43155d0149c990f7887c05043ae12a59c0a01e8c` |

The inventories hash sorted, relative-path `sha256sum` lines with LF endings. Rebuilding with different compilers or toolchains produces distinct binary digests; verify behavior and performance before attributing benchmark results to a rebuild.

### CUDA inputs and fatbins

The six top-level CUDA inputs (`cuda.sha256` = `4ef9868a...`) add standalone `engram_bf16.cu` (`e5f84e48...`, `ENGRAM_BF16_CUBIN` optional override pinned to `803a182c...`) so `dsv41_ops.fatbin` stays byte-identical to v1.1 (`542a7b971349...`, 64 kernels, CUDA 13.3.73). Dead `dsv41_x3gm3_nvf4.fatbin` (`3.91 MB`) is removed (`41 -> 40` fatbins), and `TF_DS_X3GM_NVF4=1` fails closed with `error.Nvf4Disabled`.

**Hybrid toolchain provenance:** the measured v1.2.1 executables (`68d91e0a...` / `c17b7792...`) embed **36 CUDA 13.3.73 fatbins** (including exact v1.1 `dsv41_ops.fatbin`) + **4 host CUDA 13.0 fatbins** (`dsv41_r32_attn`, `dsv41_r32_dense`, `dsv41_x3gm3_fp8`, `dsv41_x3gm_plan`) + **5 CUDA 13.3.73 embedded cubins** (`ordered48`, `chain58`, `mhc_finish`, `gu160`, `engram_bf16`). A clean single-toolchain `build.sh` run without `FATBIN_DIR` compiles all 40 images from source and emits `fatbins.diff`; bit-exact binary reproduction requires passing the 40-file hybrid `FATBIN_DIR` on CUDA 13.3.73 + Zig 0.17.0.

Optional `TF_DS_RANK_OVERLAY=/path/to/rank.ovl` loads a read-only `TFDSRK01` delta overlay over sealed base rank caches (`weights.zig`). When unset or empty, no overlay is opened and standard behavior is unchanged.

- [ordered48.py](ordered48.py) uses NVRTC to compile fixed-order BF16 verification for `sm_121f`.
- `pack_pick.cu` includes `chain58.cu` and produces `chain58.cubin` for draft selection (FMA contraction disabled).
- `mhc_finish.cu` supplies the fused BF16 mHC finish.
- `gu160.cu` is an embedded diagnostic that stays **disabled** in `serve/v12.env`. Optional prebuilt `GU160_CUBIN` is accepted only if its digest is `e3f93d865033c78ed10d018ffdd2675b5afc958374336a8a3c28d0538548a3ed`.

Keep the documented unpruned configuration on both ranks: strict target verification, six routed experts plus the shared expert, `TF_W44_MASS=off`, `TF_R32_ATTN=0`, `TF_DS_X3GM_NVF4=0`, `TF_RDMA_F16=0` and `EXPERT_TOPP` unset.

## Attribution

Read [NOTICE](NOTICE) for the full change history and contribution map. Preserve the [TensorFold fork notices](licenses/tensorfold/NOTICE), [DeepSeek family attribution](licenses/tensorfold/tools/dsv41-zig/ATTRIBUTION.md), [Wave 14 and R32 notices](licenses/wave14/NOTICE), [MiaAI-Lab notice](licenses/mia1017/NOTICE) and the license files in this directory. The [Apache 2.0 license](licenses/tensorfold/LICENSE) covers our engine changes. Third-party files retain their own terms.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for on-demand multi-GPU compute during our earlier speculative drafter training, teacher capture and EXL3 calibration and polishing. That work helped us share this recipe with the local AI community. All v1.2.1 engineering and serving runs used two local DGX Sparks.
