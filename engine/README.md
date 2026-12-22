# Rebuild the BeastLlama 1214 engine

This directory builds the **c66a** server and TP=2 worker for Linux on NVIDIA GB10. It contains a source patch, five additional CUDA inputs, hash inventories and license notices. A build does not load weights, start a service or run a benchmark. Use the [top-level recipe](../README.md) for the two-machine setup, external assets and serving configuration.

## Prepare the source

Use a clean checkout of this release with LF line endings, Python 3.10 or newer and Git. From the repository root, download the [BertholomusAI TensorFold 1.0.2 source](https://github.com/bertholomus/TensorFold/tree/fbbc97132cd004237d9887b8d3185896efaedc5c).

```bash
pin=fbbc97132cd004237d9887b8d3185896efaedc5c
mkdir -p work
curl -fL --retry 3 -o work/TensorFold.tar.gz \
  "https://github.com/bertholomus/TensorFold/archive/${pin}.tar.gz"
python3 engine/prepare.py work/TensorFold.tar.gz work/source
```

The destination must be new. The script reads the 1,102 required upstream files directly from the archive, checks their combined SHA-256, applies the patch outside any parent checkout and verifies all **1,185** resulting files. The patch changes 90 files and adds 83. The inventory selects the actual build inputs, including the test fixtures used during qualification. No installation or network access occurs during reconstruction.

## Compile on one Spark

Use a Linux aarch64 build environment with Bash, GNU coreutils, GNU tar, Python, Git, a CUDA-compatible host C++ compiler, Zig **0.17.0**, CUDA development headers, nvcc, ptxas and the NVRTC 13 shared library. The measured build used CUDA **13.0.88** for the main CUDA stages. Keep the four extra embedded CUDA objects separate from the 40 production fatbins. Only the tokenizer is needed from the checkpoint during compilation.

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

The [original configuration and measurement hashes](https://github.com/beastllama/sparkmodelbench/blob/20cd46ec42a5f70f8d2088ae3ac1dddf6b150df8/leaderboard/runs/deepseek-v41-flash-1214-beastllama-c66a-tp2/RECIPE.md) identify the binaries used for the [SparkModelBench submission](https://github.com/Enntity/sparkmodelbench/pull/164). That result belongs to the submitted run. Rebuilding with different tools can change binary output. Verify behavior and performance on the rebuilt pair before attributing any result to it.

| SHA-256 scope | Digest |
| --- | --- |
| Selected upstream sources, before patching | `662bbd779ba7e39f2038bd59349c1942fc0daed7a54df5bb6bc7e535e35df8e2` |
| [Public source inventory](source.sha256), after patching | `9d6be5037baab11080671bf039f52890c040f9bc39b127ef4fcaa10fa60b59e1` |
| Original c66a text before release notices and path cleanup | `d972029bf7640af59bc229be0edeb2eb973910d7cc3fa482207263859af4a150` |
| Original c66a staging tree including two pre-existing cubins | `4fc093e7d55fa75b1a87470385cb8ecd86eaeef3ab424840d3f532e45438bef1` |

The original staging digest was recorded before replacing the draft candidate object and adding the GU160 and mHC objects. The public source inventory covers text only. We added dated change notices to each patch target and removed the workstation-specific fallback for the inactive EAQ adapter. The recorded serving profile leaves that adapter disabled. The inventories hash sorted, relative-path `sha256sum` lines with LF endings.

### CUDA inputs

- [ordered48.py](ordered48.py) uses NVRTC to compile fixed-order BF16 verification for `sm_121f`. It runs without a GPU context.
- `pack_pick.cu` includes `chain58.cu` and produces the embedded `chain58.cubin` for draft selection. The build disables FMA contraction for this compilation.
- `mhc_finish.cu` supplies the fused BF16 mHC finish. It uses the same contraction settings as the measured CUDA stage.
- `gu160.cu` is an embedded diagnostic. It was **disabled** during the measured run. The measured object was built offline with CUDA 13.3.73 and MSVC 14.44.35207. By default the script uses the local toolkit. A separately built `GU160_CUBIN` is accepted only if its digest is `e3f93d865033c78ed10d018ffdd2675b5afc958374336a8a3c28d0538548a3ed`.
- The Zig `fatbins` target builds 40 CUDA images with the source tree's per-kernel flags. The original build reused 40 existing images. [fatbins.sha256](fatbins.sha256) lists those hashes. If freshly compiled images differ, the script records `fatbins.diff` and writes the local hashes. An optional `FATBIN_DIR` containing prebuilt images must pass all 40 original hash checks.

The build saves `embedded.sha256`, `fatbins.sha256`, `release.sha256` and the test and build logs beside the release directory. The source contains experimental paths for historical comparisons. Use the documented unpruned configuration on both ranks, including strict target verification, six routed experts plus the shared expert and `TF_W44_MASS=off`. Keep `EXPERT_TOPP` unset.

## Attribution

Read [NOTICE](NOTICE) for the change history and contribution map. Preserve the [TensorFold fork notices](licenses/tensorfold/NOTICE), [DeepSeek family attribution](licenses/tensorfold/tools/dsv41-zig/ATTRIBUTION.md), [Wave 14 and R32 notices](licenses/wave14/NOTICE), [MiaAI-Lab notice](licenses/mia1017/NOTICE) and the license files in this directory. The [Apache 2.0 license](licenses/tensorfold/LICENSE) covers our engine changes. Third-party files retain their own terms.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for on-demand multi-GPU compute during our earlier speculative drafter training, teacher capture and EXL3 calibration and polishing. That work helped us share this recipe with the local AI community. The measured run used two local DGX Sparks.
