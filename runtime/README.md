# BeastLlama 1214 runtime kit (reused from v1.0)

**v1.3 reuses the exact v1.0 runtime kit unchanged.** No Triton AOT objects, EXL3 cubins, vision objects or rotary tables changed since v1.0. This archive contains **no model weights**. Download `beastllama-1214-runtime-v1.0.tar.gz` from the [v1.0 release](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.0) and verify against [archive.sha256](archive.sha256).

Download the rebuilt **v1.3** ARM64 engine executables (`beastllama-1214-linux-arm64-v1.3.tar.gz`) from the [v1.3 release](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.3) and verify against [linux-arm64.sha256](linux-arm64.sha256). All 40 v1.3 CUDA fatbins and 5 embedded cubins (including standalone `engram_bf16.cubin`) are unchanged from v1.2.1 and embedded directly inside those executables. See the [recipe](../README.md) for the model and two external Engram files.

## Inventory

| Path | Files | Purpose |
| --- | ---: | --- |
| `kit/aot/` | 248 | Registry and 247 Triton kernels |
| `kit/cubins/` | 4 | EXL3 linear and expert kernels |
| `kit/vision/` | 1 | PyTorch memory-efficient attention for vision |
| `kit/rope-*.f32` | 4 | Rotary position tables, 1,114,112 rows each |
| `kit/wave44.cubin` | 1 | BeastLlama Wave 44 module, required at `/opt/wave44.cubin` on both ranks |
| `release/fatbin/` | 40 | Historical v1.0 CUDA images (v1.3 builds and embeds 40 images + `engram_bf16.cubin` via `engine/build.sh`) |

From the extraction directory, verify the 258 kit files using `sha256sum --strict -c runtime/kit.sha256`. Check the v1.3 release build's 40 embedded CUDA images against `engine/fatbins.sha256`. The [preparation step](../prepare/README.md) adds three model-specific files to `kit/`.

## Provenance and changes

The [Bertholomus AI kit](https://huggingface.co/bertholomus/DeepSeek-V4.1-Flash-TensorFold-TP2-2xGB10/tree/28550e066c262cfe9acd3655866f90b2415c6765/kit) supplies the Triton, EXL3, vision and rotary assets. We applied the BeastLlama L2 overlay to the registry and four AOT entries on December 22, 2026 (unchanged in v1.1, v1.2, v1.2.1 and v1.3). Entries beginning `0af4b20c`, `1a7bd9a6` and `5781ceef` share one replacement binary. Entry `b7458c28` has the other replacement. The Wave 44 module comes from BeastLlama's CUDA work and stays required even though expert pruning is disabled.

The [original kit notices](../engine/licenses/kit/KIT-LICENSES.md) describe the upstream distribution. In this 1214 release we generate the 40-layer vision biases and Engram metadata from the 1214 model. See the [engine notice](../engine/NOTICE) and `engine/licenses/` for sources and terms. Preserve these notices when redistributing.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 calibration and polishing experiments. It helped us share this work with the local AI community.
