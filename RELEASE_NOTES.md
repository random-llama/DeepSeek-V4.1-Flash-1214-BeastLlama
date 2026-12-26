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
