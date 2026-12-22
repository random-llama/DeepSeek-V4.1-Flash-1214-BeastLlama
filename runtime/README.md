# BeastLlama 1214 runtime kit

This archive supplies the GPU objects and rotary tables used by the two-Spark c66a recipe. It contains **no model weights**. Use the [v1.0 release](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.0) and verify the archive before extracting it. The [recipe](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/blob/v1.0/README.md) covers both the model and the two external Engram files.

## Inventory

| Path | Files | Purpose |
| --- | ---: | --- |
| `kit/aot/` | 248 | Registry and 247 Triton kernels |
| `kit/cubins/` | 4 | EXL3 linear and expert kernels |
| `kit/vision/` | 1 | PyTorch memory-efficient attention for vision |
| `kit/rope-*.f32` | 4 | Rotary position tables, 1,114,112 rows each |
| `kit/wave44.cubin` | 1 | BeastLlama Wave 44 module, required at `/opt/wave44.cubin` on both ranks |
| `release/fatbin/` | 40 | Optional measured CUDA kernel images for the engine build |

From the extraction directory, verify the 258 kit files using `sha256sum --strict -c runtime/kit.sha256` and the 40 build objects using `sha256sum --strict -c engine/fatbins.sha256`. The kit and build objects have separate inventories. The [preparation step](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/blob/v1.0/prepare/README.md) adds three model-specific files to `kit/`. The weights, K4 draft heads, Engram data, compiler, driver and operating system come separately.

## Provenance and changes

The [Bertholomus AI kit](https://huggingface.co/bertholomus/DeepSeek-V4.1-Flash-TensorFold-TP2-2xGB10/tree/28550e066c262cfe9acd3655866f90b2415c6765/kit) supplies the Triton, EXL3, vision and rotary assets. We applied the BeastLlama L2 overlay to the registry and four AOT entries for this release on December 22, 2026. The names in the registry are lookup keys. Use [kit.sha256](kit.sha256) to verify file contents. Entries beginning `0af4b20c`, `1a7bd9a6` and `5781ceef` share one replacement binary. Entry `b7458c28` has the other replacement. The 40 build objects are the c66a TensorFold kernel set, independent of those four registry entries. The Wave 44 module comes from BeastLlama's CUDA work. Its presence is required even though the profile disables expert pruning.

The [original kit notices](../engine/licenses/kit/KIT-LICENSES.md) describe the upstream distribution. In this 1214 release we generate the 40-layer vision biases and Engram metadata from the 1214 model. The original kit's 43-layer bias file is excluded. See the [engine notice](../engine/NOTICE) and the grant files in `engine/licenses/` for the sources and terms. Preserve these notices when redistributing.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture, EXL3 calibration and polishing experiments. It helped us share this work with the local AI community.
