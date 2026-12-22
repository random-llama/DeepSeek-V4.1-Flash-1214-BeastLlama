# BeastLlama-dsv41-1214-v1

**December 22, 2026 · Experimental two-Spark release**

[Model and weights](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama) · [Setup instructions](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/blob/v1.0/README.md) · [Credits and licenses](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/blob/v1.0/CREDITS.md) · [Benchmark evidence](https://github.com/Enntity/sparkmodelbench/blob/13805ee71e384d45d202e584f51c7bc9cb9d4488/leaderboard/runs/deepseek-v41-flash-1214-beastllama-c66a-tp2/RECIPE.md)

The release tag is `v1.0`. Chat clients use `BeastLlama-dsv41-1214` for the API model ID.

## Included

- SuperV2 StageB mixed fractional EXL3 weights for DeepSeek V4.1 Flash 1214 on Hugging Face. All 384 routed experts are retained. Native vision and two K4 draft heads are included.
- One-command setup from the first Spark with the prebuilt Linux ARM64 engine. Verify `beastllama-1214-linux-arm64-v1.0.tar.gz` against [linux-arm64.sha256](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/blob/v1.0/runtime/linux-arm64.sha256). The rebuilt head and worker are distinct from the submitted binaries.
- A pinned TensorFold source patch, CUDA additions, TP2 rank packer, vision and Engram preparation, two-node launch scripts and runtime checks.
- The release asset `beastllama-1214-runtime-v1.0.tar.gz` contains 258 runtime files and 40 measured CUDA build objects, with notices and checksums. Verify it against [archive.sha256](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/blob/v1.0/runtime/archive.sha256). Quick start fetches the two original Engram files and the pinned container. The compiler toolchain is only needed for a source build.

## What was verified

Both rank packs regenerated to the exact benchmark SHA-256 values. We compiled the release sources on a DGX Spark with freshly built CUDA images and separately with the 40 measured images. Each build passed 603 host tests, six tokenizer tests and all ten native build steps. The rebuilds have different binary hashes from the submitted executables. We report the original c66a measurements separately.

At 12:51 UTC on December 22, 2026, BeastLlama ranked **first among seven current entries** on the [two-Spark DeepSeek V4.1 Flash board](https://enntity.github.io/sparkmodelbench/?tier=tp2-256gb&model=DeepSeek-V4.1-Flash). SparkIndex 2.2 awarded **75.4402** overall, including **25/25 for quality** and **20/20 for fidelity**. Rankings can change.

In the [official submission](https://github.com/Enntity/sparkmodelbench/pull/164), **12/12** RigMark work checks passed and **11/12** conversations finished. The statement redaction task timed out after producing passing work. The slowest staggered first token was 17.04 s, median wall time 33.93 s and worst gap 485.17 ms. All three exceeded our internal latency goals. Two warnings remain on the separate raw Thinking tool evaluation. Keep actions permissioned. Full-workday reliability and accuracy at the configured one-million-token limit remain unverified.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture, EXL3 calibration and polishing experiments. That work helped us share the recipe with the local AI community. The benchmark ran entirely on two local DGX Sparks.
