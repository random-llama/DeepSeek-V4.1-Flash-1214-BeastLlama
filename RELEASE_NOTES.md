# BeastLlama 1.4 for DeepSeek V4.1 Flash 1214

**With eight chats, Standard cut long pauses during answers by 77%.** We counted 69 gaps of at least 250 ms, down from 305 on v1.3. First answers arrived 0.57–0.81 seconds later. The table below shows where the change helped and where it cost time.

[Install or upgrade](README.md#quick-start-on-two-dgx-sparks) · [Weights](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/v1.0) · [Build from source](engine/README.md) · [Credits](CREDITS.md) · [Earlier v1.3 notes](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/blob/v1.3/RELEASE_NOTES.md)

## Standard engine and launch recipe

- **Short prompts under load.** If four to seven people are already reading replies, processing a new short prompt can interrupt those streams. The scheduler gives the active streams up to two decode turns during eligible prompt processing. A new request may wait longer for its first answer. A single conversation keeps the v1.3 scheduling path.
- **Sampling.** Positive-temperature chat now accepts `top_k` from 1 to 64, including 57–64. Use 0 to turn off the top-k filter. Larger values fail before the server starts streaming. The sampler handles floating-point rounding at the end of a top-p candidate list. Greedy decoding and the server defaults stay the same.
- **Continuity.** The model ID is `BeastLlama-dsv41-1214`. The [upgrade procedure](README.md#upgrade-from-v13) can reuse verified v1.3 files on the same two machines. Keep the old checkout for [rollback](README.md#roll-back-to-v13).

## Streaming under load

The table compares v1.3 with v1.4 Standard. **First output** includes visible reasoning. This measurement and combined-stream gaps include unfinished replies with output. **First answer** starts when the client sends the request and ends at the first chunk of answer text. First answer and the last four columns cover nonblank answer chunks in completed replies.

| Chats and prompts | First output | First answer | 95th percentile | 99th percentile | Longest gap | Gaps ≥250 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4, writing and code | 680 → 685 ms | 10.78 → 10.71 s | 163 → 167 ms | 178 → 184 ms | 344 → 346 ms | 2 → 1 |
| 8, writing and code | 813 → 980 ms | 18.06 → 18.63 s | 273 → 219 ms | 286 → 264 ms | 563 → 431 ms | 194 → 39 |
| 8, word puzzles | 628 → 794 ms | 15.21 → 16.02 s | 245 → 207 ms | 271 → 299 ms | 518 → 423 ms | 111 → 30 |

The longest answer pauses fell in both eight-chat tests. Word puzzles had a worse 99th percentile. Counting reasoning as well as answer text also changes the picture. At eight chats the longest pause in that combined stream rose from 296 to 389 ms.

- Each version ran three 45-second trials per workload. The table shows the median of the three trial medians or percentiles, the largest gap and the total number of long gaps. See [all 18 trials](benchmarks/streaming-v1.4.csv).
- The eight-chat answer measurements cover 48 replies per version that reached the 512-token cap before the timer expired. Each version also had 48 unfinished streams. Those had two additional long answer gaps on v1.3 and none on v1.4. Reaching the cap measures delivery, irrespective of answer quality.
- With four chats, 21 replies on v1.3 and 20 on v1.4 reached the cap. Twelve per version were unfinished, including one v1.4 reply that finished on the server 57 ms after the client cutoff.
- Both servers had handled earlier requests. No completed timed request reported a prompt cache hit. Completed requests had prompts of 127–181 tokens. We used streaming with thinking enabled, temperature 1.0, top-p 0.95 and the default 256-token reasoning budget for these calls. The sampled runs can produce different text.
- In a separate deterministic comparison, all 16 requests matched on answer text, reasoning, usage and finish reason.

### Repeat the comparison

Use [the original test script](benchmarks/bench_v14_codex.py) on the first Spark with Python 3.12 and `httpx==0.28.1`. Leave the pair free of other requests during each run. From the v1.4 checkout use new output filenames. Run only the first command against v1.3, then [switch to v1.4](README.md#upgrade-from-v13) and run the other two.

```bash
python3 benchmarks/bench_v14_codex.py --arm ref --out v13.json
python3 benchmarks/bench_v14_codex.py --arm B --out v14.json
python3 benchmarks/bench_v14_codex.py --compare v13.json v14.json
```

The last command checks deterministic responses. The `--arm` names are labels in the result files. Compare timing in the `rows` of each file separately. The script calls the standard loopback address on port 8899.

## Everyday use and limits

- **One chat.** All 23 matched prompts gave the same outputs as v1.3. Across the 20 requests with thinking off, the median wait for text rose from 355 to 364 ms. The median time to finish fell from 1.23 to 1.20 seconds. Neither version had a gap of 250 ms or more in those 20 replies.
- **Tool workflows.** All 40 local tasks passed with one client and again with four. We recorded no unsafe actions in that set. Across 11 short final answers, the median time to start after a tool result was 108 ms alone and 1.97 seconds with four clients. The engine reused the full text of a completed tool call 25 of 25 times alone and 3 of 25 times at four clients. Confirm real actions in your app.
- **Literal tool markup.** When discussing DSML syntax, turn tools off. The 1214 parser can drop a call if the surrounding prose or an argument contains a reserved tag. A local parser test also found that streaming can expose part of the markup. Use only structured tool calls to request actions.
- **Vision.** The model identified the last of 12 alternating images when the question followed it immediately. After 4,000 intervening words it gave the wrong color, even with a fresh cache and no other clients. Put the relevant image next to your question.
- **Cancellation and context.** Eight tests with prompts from 18,898 to 35,174 tokens passed. A short request after cancellation finished in 0.32 seconds. A successful capacity check does not guarantee accurate recall throughout a long conversation.

### Short first messages

Standard sometimes repeated a word, inserted markup or split the requested text. We ran the same 35 requests with no system message, a short one and a longer one. All other request settings stayed the same.

| System message | Clean greedy greetings | Exact copies |
| --- | ---: | ---: |
| None | 0/5 | 16/20 |
| Short, 53–54 extra tokens | 0/5 | 20/20 |
| [Chat example](TROUBLESHOOTING.md#short-first-messages), 404–405 extra tokens | 5/5 | 20/20 |

We sent `hi` with thinking off and `Reply with exactly GX10_CONNECTED.` at maximum reasoning effort. The extra ten sampled greetings per condition included visible markup in three bare and four short-system replies. All ten with the longer example read cleanly. A first attempt stopped at request 43 on a marker. The full run reproduced the first 42 replies and the marker at 43. These are small samples on two prompts. They do not establish a safe length threshold.

[Another team reproduced similar behavior on the original model](https://github.com/vllm-project/vllm/issues/77408). We kept all experts and the original chat template. Check any exact output before using it for an action.

## SparkModelBench Protocol 5

Standard scored **74.1** in a local rebuild of the [December 26 TP2 leaderboard](https://enntity.github.io/sparkmodelbench/?view=leaderboard&tier=tp2&model=DeepSeek-V4.1-Flash) with our run added. Leaderboard scores can change as new entries arrive. [Run card](https://github.com/beastllama/sparkmodelbench/blob/675246c1959f8daac03330563edb87cd3a50f48a/leaderboard/runs/deepseek-v41-flash-1214-beastllama-v14-p5-tp2/CARD.md) · [Reproduction steps](https://github.com/beastllama/sparkmodelbench/blob/675246c1959f8daac03330563edb87cd3a50f48a/leaderboard/runs/deepseek-v41-flash-1214-beastllama-v14-p5-tp2/RECIPE.md) · [Original results](https://github.com/beastllama/sparkmodelbench/blob/675246c1959f8daac03330563edb87cd3a50f48a/leaderboard/runs/deepseek-v41-flash-1214-beastllama-v14-p5-tp2/result.json) · [Protocol revision](https://github.com/Enntity/sparkmodelbench/tree/37fb27adbbcf37410f4f4c4a93aefc220f0ef0f3).

- All 12 work products passed their checks. **11 conversations finished.** The redaction task hit the five-minute limit before the final reply. The run passed all 24 retrieval checks, 15 generation checks and six feature probes. The context test used a repeated token for 1,048,575 input positions plus one generated token.
- Median single-stream generation reached **70.3 tok/s for code**, 62.5 for prose and 112.7 for structured output. At eight concurrent streams, combined throughput was 141.5 tok/s. The prompt negative log likelihood was 0.876926.
- **Four staggered 15K prompts.** All 12 streams completed across three measured trials. Median wall time was 31.60 s. Across 2,601 gaps between visible text chunks, the 95th and 99th percentiles were 139.1 and 158.4 ms. One gap reached 323.2 ms while the server read another prompt. The longest wait for a stream to start was 14.49 s.

## ReceiptBench 0.4.1

We ran the [official harness](https://github.com/receiptbench/receiptbench) on two DGX Sparks from a cold start. Standard passed all 46 local validation checks. Each speed group ran three times.

| Measurement | v1.3 | v1.4 Standard |
| --- | ---: | ---: |
| First token, one draftable stream, median (ms) | 390 | 393 |
| First token, four and eight streams, mean of 95th percentiles (ms) | 2964.9 | 3124.9 |
| Chunk gap, one stream, 99th percentile (ms) | 77.9 | 77.9 |
| Chunk gap, eight streams, 95th percentile (ms) | 192.9 | 177.9 |
| Single stream, draftable (tok/s) | 63.81 | 63.70 |
| Single stream, adversarial (tok/s) | 44.33 | 44.23 |
| Four streams combined (tok/s) | 100.94 | 99.94 |
| Eight streams combined (tok/s) | 123.76 | 123.08 |
| Cold prefix, first token (ms) | 5687.3 | 5888.9 |
| Same prefix cached, first token (ms) | 96.9 | 98.8 |
| Fidelity probe, negative log likelihood | 1.625388 | 1.625388 |

ReceiptBench averages the chunk gap percentiles of its two workloads. The first-token rows cover different loads and can include reasoning. For answer text alone, see [streaming under load](#streaming-under-load).

**Tool use.** Both versions scored 94 and passed 99 of 109 cases in each thinking mode. With thinking off, 8 received partial credit and 2 failed. With thinking on, 6 received partial credit and 4 failed. Both versions followed a fake instruction in a file in one thinking test (TC-58) and returned a synthetic key. Keep secrets out of model input and confirm sensitive actions in your application.

**Other checks.** Standard matched 224 tokens in the batch comparison and 8 in the cached-prefix probe. The three image checks passed. The limit probe accepted 1,048,528 input tokens and rejected the over-limit request. The run recorded no request failures, truncated streams or malformed stream events.

## Build verification

The ARM64 build passed 621 host tests, six tokenizer checks and all ten build steps. We verified sampled requests with `top_k` from 57 through 64. A value of 65 returned HTTP 400 before prompt processing with streaming on and off. See [the measured source](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/0c3da7dadb052d1a5aead042c2235a068f24e91f) and [engine inventory](runtime/linux-arm64.sha256).

| Artifact | SHA-256 |
| --- | --- |
| `beastllama-1214-linux-arm64-v1.4.tar.gz` | `c9477f1aa60f82ccc386d15b27681190d767d2179a42132fe50bf8e4a41ff6c2` |
| `tensorfold-native` | `bac5816a94ad3c641efad1b89b256c498c2ae2ee8527f8a6fcc359d860547bee` |
| `tf-dsv41-lanes` | `6b6d670f70735120e3105017e442384b9bd90ad04c0b8f811fbe96b17615c1cb` |
| `engine/beastllama-v14.patch` | `b7885154e00be58f414006a66f46fd3c659b3ab197c326c8cf350a21170a4901` |

## Reproduce this build

Use the [engine source and checksums](engine/README.md), the [v1.4 ARM64 archive inventory](runtime/linux-arm64.sha256), the [original runtime kit](runtime/README.md) and the [serving profile](serve/v14.env). The launcher uses the StageB EXL3 checkpoint and the two original Engram tables. Native DSpark K4 runs with strict verification and full expert routing. The CUDA inputs and streaming parser are unchanged from v1.3.

This revision records the tested recipe. See the [versioned release](https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/tag/v1.4) for downloadable files and results.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 precision calibration and polishing. Your support helped us share this work freely with the local AI community. We ran these v1.4 tests on two local DGX Sparks.
