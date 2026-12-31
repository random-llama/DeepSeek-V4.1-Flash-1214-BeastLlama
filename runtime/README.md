# BeastLlama 1214 runtime kit (reused from v1.0)

**v1.9.1 uses the same runtime kit as v1.0.** It contains the Triton AOT objects, EXL3 cubins, vision objects and rotary tables. It contains no weights. The [quick start](../README.md) handles both archives. For manual installs, download `beastllama-1214-runtime-v1.0.tar.gz` from the [v1.0 release](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.0) and verify against [archive.sha256](archive.sha256).

Download `beastllama-1214-linux-arm64-v1.9.1.tar.gz` from the [v1.9.1 release](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.9.1). Verify the archive against [linux-arm64.sha256](linux-arm64.sha256) before extracting it. The server and worker form a pair. Replace both together. See the [recipe](../README.md) for the model and two external Engram files.

Optional **Unlocked (`v15_ub06`)** overlays (`rank0of2-v15_ub06.ovl` and `rank1of2-v15_ub06.ovl`) remain hosted on the [v1.5 release](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.5) and mirrored on [Hugging Face](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/main/unlocked/v15_ub06). Their release pins live in [unlocked.json](unlocked.json).

## Inventory

| Path | Files | Purpose |
| --- | ---: | --- |
| `kit/aot/` | 248 | Registry and 247 Triton kernels |
| `kit/cubins/` | 4 | EXL3 linear and expert kernels |
| `kit/vision/` | 1 | PyTorch memory-efficient attention for vision |
| `kit/rope-*.f32` | 4 | Rotary position tables, 1,114,112 rows each |
| `kit/wave44.cubin` | 1 | BeastLlama Wave 44 module, required at `/opt/wave44.cubin` on both ranks |
| `release/fatbin/` | 40 | Historical CUDA images in the v1.0 kit |

From the kit extraction directory, verify the 258 kit files using `sha256sum --strict -c runtime/kit.sha256`. The [preparation step](../prepare/README.md) adds three model-specific files to `kit/`. From inside the extracted engine's `build/` directory, run `sha256sum --strict -c release.sha256`. The [v1.9.1 build](../engine/README.md) uses 44 CUDA fatbin images (including `dsv41_compact_prep.fatbin`, `dsv41_w3_glinear.fatbin`, `dsv41_rb_decode.fatbin` and `dsv41_attn_decode.fatbin`; the three v1.6–v1.9 experimental kernels stay opt-in off by default in `serve/v15.env`). Each executable also embeds five standalone cubins.

## Provenance and changes

The [Bertholomus AI kit](https://huggingface.co/bertholomus/DeepSeek-V4.1-Flash-TensorFold-TP2-2xGB10/tree/28550e066c262cfe9acd3655866f90b2415c6765/kit) supplies the Triton, EXL3, vision and rotary assets. We applied the BeastLlama L2 overlay to the registry and four AOT entries on December 22, 2026 (unchanged in v1.1 through v1.5). Entries beginning `0af4b20c`, `1a7bd9a6` and `5781ceef` share one replacement binary. Entry `b7458c28` has the other replacement. The Wave 44 module comes from BeastLlama's CUDA work and stays required even though expert pruning is disabled.

The [original kit notices](../engine/licenses/kit/KIT-LICENSES.md) describe the upstream distribution. In this 1214 release we generate the 40-layer vision biases and Engram metadata from the 1214 model. See the [engine notice](../engine/NOTICE) and `engine/licenses/` for sources and terms. Preserve these notices when redistributing.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 calibration and polishing experiments. It helped us share this work with the local AI community.
