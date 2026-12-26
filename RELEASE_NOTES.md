# BeastLlama 1.4 for DeepSeek V4.1 Flash 1214

[Install or upgrade](README.md#quick-start-on-two-dgx-sparks) · [Weights](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Build from source](engine/README.md) · [Credits](CREDITS.md) · [Earlier v1.3 notes](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/blob/v1.3/RELEASE_NOTES.md)

## Standard engine and launch recipe

- **Short prompts under load.** If four to seven people are already reading replies, processing a new short prompt can interrupt those streams. The scheduler gives the active streams up to two decode turns during eligible prompt processing. A new request may wait longer for its first answer. A single conversation keeps the v1.3 scheduling path.
- **Sampling.** Positive-temperature chat now accepts `top_k` from 1 to 64, including 57–64. Use 0 to turn off the top-k filter. Larger values fail before the server starts streaming. The sampler handles floating-point rounding at the end of a top-p candidate list. Greedy decoding and the server defaults stay the same.
- **Continuity.** The model ID is `BeastLlama-dsv41-1214`. The [upgrade procedure](README.md#upgrade-from-v13) can reuse verified v1.3 files on the same two machines. Keep the old checkout for [rollback](README.md#roll-back-to-v13).

## Reproduce this build

Use the [engine source and checksums](engine/README.md), the [v1.4 ARM64 archive inventory](runtime/linux-arm64.sha256), the [original runtime kit](runtime/README.md) and the [serving profile](serve/v14.env). The launcher uses the StageB EXL3 checkpoint and the two original Engram tables. Native DSpark K4 runs with strict verification and full expert routing. The CUDA inputs and streaming parser are unchanged from v1.3.

This revision records the tested recipe. See the [versioned release](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.4) for downloadable files and results.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 precision calibration and polishing. Your support helped us share this work freely with the local AI community. We ran these v1.4 tests on two local DGX Sparks.
