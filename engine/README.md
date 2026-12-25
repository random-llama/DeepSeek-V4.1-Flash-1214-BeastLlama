# Rebuild the BeastLlama 1214 v1.2 engine

This directory builds the **v1.2 (`r0e1`)** server and TP=2 worker for Linux on NVIDIA GB10. It contains a single cumulative source patch over pinned TensorFold 1.0.2, five CUDA inputs (unchanged from v1.0), hash inventories and license notices. A build does not load weights, start a service or run a benchmark. Use the [top-level recipe](../README.md) for the two-machine setup, external assets and serving configuration.

## Prepare the source

Use a clean checkout of this release with LF line endings, Python 3.10 or newer and Git. From the repository root, download the [BertholomusAI TensorFold 1.0.2 source](https://github.com/bertholomus/TensorFold/tree/fbbc97132cd004237d9887b8d3185896efaedc5c).

```bash
pin=fbbc97132cd004237d9887b8d3185896efaedc5c
mkdir -p work
curl -fL --retry 3 -o work/TensorFold.tar.gz \
  "https://github.com/bertholomus/TensorFold/archive/${pin}.tar.gz"
python3 engine/prepare.py work/TensorFold.tar.gz work/source
```

The destination must be new. The script reads the 1,102 required upstream files directly from the archive, checks their combined SHA-256, applies `beastllama-v12.patch` outside any parent checkout and verifies all **1,189** resulting files (18 modified files and 2 added files over v1.1 `c81b`). No installation or network access occurs during reconstruction.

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

Use a new output directory on each attempt. The script checks the tokenizer digest, takes a clean copy of the selected sources, compiles the device code, builds all **41** CUDA fatbins (including the 6 updated/new v1.2 fatbins), runs the P06 tokenizer checks and Zig host tests, then builds these executables.

| Program | Path beneath the output directory |
| --- | --- |
| API server | `release/native/bin/tensorfold-native` |
| Worker | `release/bin/tf-dsv41-lanes` |

`JOBS` limits parallel compilation. Use `ZIG`, `NVCC` and `NVRTC_LIB` for custom executable or library paths. Supply absolute paths or executable names available on `PATH`. Keep the compiler and headers consistent. Run once and use the same artifacts on both ranks.

## Compare the build

| SHA-256 scope | Digest |
| --- | --- |
| Selected upstream sources, before patching | `662bbd779ba7e39f2038bd59349c1942fc0daed7a54df5bb6bc7e535e35df8e2` |
| [Public v1.2 source inventory](source.sha256), after patching (1,189 files) | `492af78cdf194ceab1cb39750648f9b366604d6f826f30bfd4c688e5d0cee4ff` |
| Patch `beastllama-v12.patch` | `0aa2dbf6050cc5f2aff1ce33548949d05f1617f2adffe662b1aa20c5387e300c` |
| [v1.2 fatbin inventory](fatbins.sha256) (41 fatbins) | `263501a1261ba282cdc04584c7bb1e8a037aa77d8de6ce12a66259909fade828` |
| Public rebuilt `tensorfold-native` | `dc77c7ba12416fd55699dc2fa59c5a4ece99c06109931ad78969437d30f57199` |
| Public rebuilt `tf-dsv41-lanes` | `460c218fdb169cfc170c11869599ce04dcd7912ccda20f2e449560f0cbd1fac0` |
| Pre-header qualification `v12_rc1` `tensorfold-native` | `26722c2d2db7e715a40bdd76410363ce7f9c4b846c105a20136bfd79a3777794` |
| Pre-header qualification `v12_rc1` `tf-dsv41-lanes` | `84dd33c07bd48e06cca7a6bec8b35c2adc6c56b70e5779707bceca2fb8adfb9d` |

The inventories hash sorted, relative-path `sha256sum` lines with LF endings. Rebuilding with different compilers or toolchains produces distinct binary digests; verify behavior and performance before attributing benchmark results to a rebuild.

### CUDA inputs and fatbins

The five top-level CUDA inputs (`cuda.sha256` = `17c1959d...`) are unchanged from v1.0. Inside the patched source tree, v1.2 updates five production fatbins (`dsv41_ops`, `dsv41_r32_attn`, `dsv41_r32_dense`, `dsv41_x3gm3_fp8`, `dsv41_x3gm_plan`) and adds a 41st fatbin (`dsv41_x3gm3_nvf4.fatbin`, disabled by default in `serve/v12.env`). Because v1.2 compiles 6 new/updated fatbins relative to v1.0, do **not** pass the v1.0 runtime archive's `release/fatbin/` as `FATBIN_DIR` (let `zig build fatbins` compile all 41 images from source).

- [ordered48.py](ordered48.py) uses NVRTC to compile fixed-order BF16 verification for `sm_121f`.
- `pack_pick.cu` includes `chain58.cu` and produces `chain58.cubin` for draft selection (FMA contraction disabled).
- `mhc_finish.cu` supplies the fused BF16 mHC finish.
- `gu160.cu` is an embedded diagnostic that stays **disabled** in `serve/v12.env`. Optional prebuilt `GU160_CUBIN` is accepted only if its digest is `e3f93d865033c78ed10d018ffdd2675b5afc958374336a8a3c28d0538548a3ed`.

Keep the documented unpruned configuration on both ranks: strict target verification, six routed experts plus the shared expert, `TF_W44_MASS=off`, `TF_R32_ATTN=0`, `TF_DS_X3GM_NVF4=0`, `TF_RDMA_F16=0` and `EXPERT_TOPP` unset.

## Attribution

Read [NOTICE](NOTICE) for the full change history and contribution map. Preserve the [TensorFold fork notices](licenses/tensorfold/NOTICE), [DeepSeek family attribution](licenses/tensorfold/tools/dsv41-zig/ATTRIBUTION.md), [Wave 14 and R32 notices](licenses/wave14/NOTICE), [MiaAI-Lab notice](licenses/mia1017/NOTICE) and the license files in this directory. The [Apache 2.0 license](licenses/tensorfold/LICENSE) covers our engine changes. Third-party files retain their own terms.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for on-demand multi-GPU compute during our earlier speculative drafter training, teacher capture and EXL3 calibration and polishing. That work helped us share this recipe with the local AI community. All v1.2 engineering and serving runs used two local DGX Sparks.
