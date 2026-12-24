# Rebuild the BeastLlama 1214 v1.1 engine

This directory builds the **c81b (v1.1 / RC9b)** server and TP=2 worker for Linux on NVIDIA GB10. It contains a single cumulative source patch over pinned TensorFold 1.0.2, five CUDA inputs (unchanged from v1.0), hash inventories and license notices. A build does not load weights, start a service or run a benchmark. Use the [top-level recipe](../README.md) for the two-machine setup, external assets and serving configuration.

## Prepare the source

Use a clean checkout of this release with LF line endings, Python 3.10 or newer and Git. From the repository root, download the [BertholomusAI TensorFold 1.0.2 source](https://github.com/bertholomus/TensorFold/tree/fbbc97132cd004237d9887b8d3185896efaedc5c).

```bash
pin=fbbc97132cd004237d9887b8d3185896efaedc5c
mkdir -p work
curl -fL --retry 3 -o work/TensorFold.tar.gz \
  "https://github.com/bertholomus/TensorFold/archive/${pin}.tar.gz"
python3 engine/prepare.py work/TensorFold.tar.gz work/source
```

The destination must be new. The script reads the 1,102 required upstream files directly from the archive, checks their combined SHA-256, applies `beastllama-c81b.patch` outside any parent checkout and verifies all **1,187** resulting files. The patch modifies 90 files and adds 85 (adding `primary_floor.zig` and `text_panels.zig` and updating 9 files over v1.0's `c66a`). No installation or network access occurs during reconstruction.

## Compile on one Spark

Use a Linux aarch64 build environment with Bash, GNU coreutils, GNU tar, Python, Git, a CUDA-compatible host C++ compiler, Zig **0.17.0**, CUDA development headers, nvcc, ptxas and the NVRTC 13 shared library. The five CUDA source files and 40 production fatbins are unchanged from v1.0. Only the tokenizer is needed from the checkpoint during compilation.

```bash
# Set MODEL_DIR to the directory containing the published tokenizer.json.
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
JOBS=4 bash engine/build.sh work/source work/build "$MODEL_DIR/tokenizer.json"
(cd work/build && sha256sum --check release.sha256)
```

Use a new output directory on each attempt. The script checks the tokenizer digest, takes a clean copy of the selected sources, compiles the device code, runs the P06 tokenizer checks and Zig host tests, then builds these executables.

| Program | Path beneath the output directory |
| --- | --- |
| API server | `release/native/bin/tensorfold-native` |
| Worker | `release/bin/tf-dsv41-lanes` |

`JOBS` limits parallel compilation. Use `ZIG`, `NVCC` and `NVRTC_LIB` for custom executable or library paths. Supply absolute paths or executable names available on `PATH`. Keep the compiler and headers consistent. Run once and use the same artifacts on both ranks.

## Compare the build

The measured v1.1 private run (`arm81b`) used the internal `c81b` executables listed below, built from the identical code prior to adding the dated `2026-12-23` Apache-2.0 file headers. The rebuilt public ARM64 binaries passed a live two-Spark smoke test (8/8 checks, zero errors). Rebuilding with different compilers or toolchains produces distinct binary digests; verify behavior and performance before attributing benchmark results to a rebuild.

| SHA-256 scope | Digest |
| --- | --- |
| Selected upstream sources, before patching | `662bbd779ba7e39f2038bd59349c1942fc0daed7a54df5bb6bc7e535e35df8e2` |
| [Public v1.1 source inventory](source.sha256), after patching (1,187 files) | `9e763dfa8755b57eabcb535830471f8298babc8d28b555fd18e6e95a6ed3d0ae` |
| Patch `beastllama-c81b.patch` | `dfa1ba9105f056191833ca6a64fe84180d280a858e0b27396b54c1d0b0d4639f` |
| Measured `arm81b` head (`tensorfold-native`) | `d4b7b1be3732ccbe66856ec7b6b5faf049b8a2b064620f5a5dc74d9629c8fdc5` |
| Measured `arm81b` worker (`tf-dsv41-lanes`) | `753f13fd1cf758d51f194d7406c8f58da5e76f0a54bde278c8c0be82015a789a` |

The inventories hash sorted, relative-path `sha256sum` lines with LF endings.

### CUDA inputs

Unchanged from v1.0 (`cuda.sha256` = `17c1959d...`, `fatbins.sha256` = `34f8eee9...`):

- [ordered48.py](ordered48.py) uses NVRTC to compile fixed-order BF16 verification for `sm_121f`.
- `pack_pick.cu` includes `chain58.cu` and produces `chain58.cubin` for draft selection (FMA contraction disabled).
- `mhc_finish.cu` supplies the fused BF16 mHC finish.
- `gu160.cu` is an embedded diagnostic that stays **disabled** in `serve/c81b.env`. Optional prebuilt `GU160_CUBIN` is accepted only if its digest is `e3f93d865033c78ed10d018ffdd2675b5afc958374336a8a3c28d0538548a3ed`.
- The Zig `fatbins` target builds 40 CUDA images. Pass `FATBIN_DIR` pointing at the v1.0 runtime archive's `release/fatbin/` to reuse the 40 measured images (`fatbins.sha256`).

Keep the documented unpruned configuration on both ranks: strict target verification, six routed experts plus the shared expert, `TF_W44_MASS=off` and `EXPERT_TOPP` unset.

## Attribution

Read [NOTICE](NOTICE) for the full change history and contribution map. Preserve the [TensorFold fork notices](licenses/tensorfold/NOTICE), [DeepSeek family attribution](licenses/tensorfold/tools/dsv41-zig/ATTRIBUTION.md), [Wave 14 and R32 notices](licenses/wave14/NOTICE), [MiaAI-Lab notice](licenses/mia1017/NOTICE) and the license files in this directory. The [Apache 2.0 license](licenses/tensorfold/LICENSE) covers our engine changes. Third-party files retain their own terms.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for on-demand multi-GPU compute during our earlier speculative drafter training, teacher capture and EXL3 calibration and polishing. That work helped us share this recipe with the local AI community. The measured runs used two local DGX Sparks.
