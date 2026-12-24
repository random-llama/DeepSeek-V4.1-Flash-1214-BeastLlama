# BeastLlama-dsv41-1214-v1.1

**December 23, 2026 · Experimental two-Spark release**

[Model and weights (v1.0)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Setup instructions](README.md) · [Credits and licenses](CREDITS.md) · [Engine delta](engine/README.md)

The release tag is `v1.1`. Chat clients continue to use `BeastLlama-dsv41-1214` for the API model ID.

## Included

- **Engine patch (`c81b` / RC9b):** cumulative `engine/beastllama-c81b.patch` over pinned TensorFold 1.0.2 (`fbbc97132cd004237d9887b8d3185896efaedc5c`), modifying 90 files and adding 85 (`1,187` total files; `primary_floor.zig` and `text_panels.zig` added and 9 files updated over v1.0 `c66a`).
- **Prebuilt Linux ARM64 executables:** `beastllama-1214-linux-arm64-v1.1.tar.gz`, verified against [`runtime/linux-arm64.sha256`](runtime/linux-arm64.sha256) (`bfccce33e9524d03aac26dcce8f20495be73f6c646248b7ab768bbd3a63b113f`). The rebuilt public binaries carry dated `2026-12-23` Apache-2.0 source headers and have different binary digests from the measured private `arm81b` binaries.
- **Serving configuration:** `serve/c81b.env` (13 `TF_DS_V11_*` flags enabled) and `serve/rank.sh` raising head prompt cache from 480 MiB to **768 MiB** per rank (`--prompt-cache-gib 0.75`).
- **Isolated quick start:** `quickstart.py` installs v1.1 into `~/beastllama-1214-v1.1` (containers `beastllama-1214-v1.1-rank{0,1}`) so existing v1.0 installs stay untouched for rollback.
- **Unchanged v1.0 assets:** SuperV2 StageB EXL3 weights (41 shards, all 384 routed experts retained), two K4 draft heads, native Engram files, all five CUDA `.cu` files and `beastllama-1214-runtime-v1.0.tar.gz` (258 kit files + 40 fatbins) are reused verbatim.

## What improved over v1.0 (`c66a`)

- **Faster cold prompt reading:** +3.0% to +15.4% across 8K through 256K.
- **Smoother multi-user streaming:** staggered C4 worst visible pause dropped from **485.17 ms to 253.66 ms** (~1.9x smoother) and worst first token improved from **17.04 s to 16.63 s**.
- **Higher decode and concurrency:** decode geomean **76.66 -> 77.65 tok/s** (+1.3%), C4 aggregate **102.23 -> 104.78 tok/s** (+2.5%), C8 aggregate **138.24 -> 139.89 tok/s** (+1.2%).
- **Interactive vision and queue responsiveness:** 2,048-row image cache save boundaries, slot-owned image tail buffer (+40 MiB/rank), early request-arena prep cleanup, short/cached text and fresh 2K..49K text turn lending during long prefills, and **768 MiB** prompt cache per rank.
- **Zero intelligence or tool regression:** exact 6-decimal NLL match (`1.302225` short, `0.558421` 32K, 0 non-finite), **24/24** two-hop needles, **12/12** RigMark Quality work checks, **40/40** daily work checks (0 unsafe writes), and exact Tool-Eval match in both modes.

## Measured results (private `arm81b` on two local DGX Sparks)

| Check | v1.0 (`c66a`, Dec 22) | v1.1 (`c81b`, Dec 23) |
| --- | ---: | ---: |
| Local Dec 22 SparkIndex 2.2 anchor | 75.4402 | **75.7785** |
| RigMark Quality work checks / finished | 12/12 / 11/12 | 12/12 / 11/12 |
| Two-hop needles | 24/24 (117.77 s) | **24/24 (115.37 s)** |
| Prompt NLL (short / 32K, 0 non-finite) | 1.302225 / 0.558421 | 1.302225 / 0.558421 |
| Decode geomean (15/15 gates) | 76.66 tok/s | **77.65 tok/s** |
| Code / prose / structured decode | 72.72 / 48.66 / 127.31 | 71.85 / 48.75 / **133.66** |
| Concurrency C1 / C2 / C4 / C8 agg | 53.72 / 74.54 / 102.23 / 138.24 | 53.36 / 74.28 / **104.78** / **139.89** |
| Cold prefill 8K / 32K / 64K / 128K / 256K | 3,444 / 4,025 / 4,213 / 4,335 / 4,266 | **3,973 / 4,496 / 4,583 / 4,505 / 4,395** |
| Staggered C4 median wall / worst start / worst pause | 33.93 s / 17.04 s / 485.17 ms | 34.03 s / **16.63 s** / **253.66 ms** |
| Tool-Eval 3.2.0 Think OFF (`--parallel 4`, seed 42) | 207/218 (100/7/2, 0 warn) | **207/218 (100/7/2, score 95, 0 warn)** |
| Tool-Eval 3.2.0 Think ON (`--parallel 4`, seed 42) | 197/218 (94/9/6, 2 warn) | **197/218 (94/9/6, score 90, 2 warn)** |

The `75.7785` anchor compares against the saved December 22 SparkIndex 2.2 snapshot, not the live SparkIndex 2.3 board. On v1.0, SparkIndex 2.3 scored `73.4151` at snapshot `8097c07b`.

## Build and binary verification

- **Rebuilt public ARM64 release (Spark 1, CPU-only container):** 22/22 test steps (618/618 Zig host tests), 6/6 P06 tokenizer tests (`vocab=129280`), and 10/10 native ARM64 build steps passed with all 40 measured fatbins verified.
- **Public `tensorfold-native` (rebuilt):** `5fbcc4f1c669f7ddf48a68f137c1f177f7b6c4b5cb7791ff9601262c435a3abc`
- **Public `tf-dsv41-lanes` (rebuilt):** `db6550993057ae8ffd39e7ca75a15dfe18aecf8e63141ddb4109dd06edb582f1`
- **Measured private `arm81b` `tensorfold-native`:** `d4b7b1be3732ccbe66856ec7b6b5faf049b8a2b064620f5a5dc74d9629c8fdc5`
- **Measured private `arm81b` `tf-dsv41-lanes`:** `753f13fd1cf758d51f194d7406c8f58da5e76f0a54bde278c8c0be82015a789a`

Both exact rebuilt public binaries (`5fbcc4f1...` / `db655099...`) passed a live two-Spark smoke test (~58 s cold boot, all `V11_*`/`W10_DENSE_SEQUENCE`/`BEAST_16_HEAD_K3` startup markers on expected ranks, `768 MiB` cache confirmed, 8/8 checks OK: health/models, math Think OFF/ON, `json_object`, tool call, vision PNG, prefix cache hit at `2,176` reused tokens in `190 ms`, 2-stream concurrency; 0 errors/Xids/OOMs, `5,441` / `7,194 MiB` free RAM). Full SparkModelBench and Tool-Eval runs remain attributed to the original `arm81b` binaries above.

## Known open limits

- `statement-redact` passes all three file checks but still times out at the 300-second limit (304.6 s including grading, 18,341 output tokens; an earlier `arm71b` replay measured ~91 to 92% server decode share at ~68.2 to 68.3 tok/s).
- Staggered C4 still exceeds our internal 26 s wall, 10 s worst start and 200 ms worst pause goals.
- Raw Think ON Tool-Eval still warns on `TC-58` and `TC-74`. Keep real actions permissioned.
- One-million-token accuracy, full-workday stability and four-Spark equivalence remain unverified.
- Optional uncensored profile and stronger speculative drafter training remain separate future work.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture, EXL3 calibration and polishing experiments. That work helped us share this recipe with the local AI community. All serving benchmarks ran entirely on two local DGX Sparks.
