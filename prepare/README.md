# Prepare the BeastLlama 1214 weights for two DGX Sparks

Use the [v1 SuperV2 StageB checkpoint](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama) with the c66a (v1.0), c81b (v1.1), r0e1 (v1.2), v1.2.1, v1.3 or v1.4 engine. The base weights, K4 draft heads, rank packs and kit sidecars are unchanged across v1.0 through v1.4. The packer reads the 41 model shards and writes one `TFDSRK01` cache for each tensor-parallel rank. The vision bias file and two Engram JSON files go into the runtime kit. The two K4 draft heads stay in `p16/`.

## Before running

Run these commands from the recipe root on Linux with Python 3.10 or newer and NumPy. Packing runs on the CPU. The output directory needs a filesystem supporting hard links, such as ext4. Reserve about **108 GB per rank** in addition to the input checkpoint, the external Engram tables and the runtime kit. You can prepare both ranks on one machine and transfer rank 1 to the second Spark.

Set `MODEL` to the complete v1 model snapshot, `KIT` to the runtime kit directory and `RANK_DIR` to a new output directory. The 41-shard checkpoint includes vision and draft tensors. Obtain the two original Engram shards (47 and 48 of 48) separately as described in the [main recipe](../README.md). Both Sparks need access to them during inference.

```bash
set -euo pipefail
: "${MODEL:?Set MODEL to the v1 snapshot}"
: "${KIT:?Set KIT to the runtime kit directory}"
: "${RANK_DIR:?Set RANK_DIR to the output directory}"

# Pin the manifest. The main download step already verifies all shards.
(
  cd "$MODEL"
  echo '41f06a1982d9bf851eb225f0c5329989695aaf691e840eec5f37c549d50bf216  MANIFEST.sha256' | sha256sum -c -
  # Run the following check for standalone use or after moving or changing the inputs.
  # sha256sum --strict -c MANIFEST.sha256
)

# Verify both draft heads and install the model-specific kit files.
python3 prepare/sidecars.py --model-dir "$MODEL" --kit-dir "$KIT"

# Check both layouts before writing either cache.
for rank in 0 1; do
  python3 prepare/pack.py --model-dir "$MODEL" --rank "$rank" --dry-run
done

for rank in 0 1; do
  python3 prepare/pack.py --model-dir "$MODEL" --rank "$rank" \
    --out "$RANK_DIR/rank${rank}of2-super-v2-stageb.bin"
done
```

Use `--heads-dir DIR` with `sidecars.py` if you keep both K4 files outside `$MODEL/p16`. Each dry run checks the pinned configuration, index, manifest, shard headers and planned byte count for **143,770 entries**. Full packing also checks the SHA-256 of the output stream before making the final filename visible. The packer refuses to overwrite an existing output. If interrupted, check free space for any leftover `.part` files before restarting.

## Verify the deployment

Place each cache on the corresponding Spark. Keep a single matching cache in each rank's serving directory. Make sure the container user can read it. After any transfer, use `sha256sum` on the receiving host and compare against the recorded values below.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `rank0of2-super-v2-stageb.bin` | 107,756,449,056 | `15c922a8252c0e7b8f035415be10854e27c44ed96ac617216674d44f21675e01` |
| `rank1of2-super-v2-stageb.bin` | 107,756,876,241 | `9de93b5f9ede5d0fdcea19754c352936c90ffdaf58a7fd9843c6f5a5fa18b49f` |
| `p16/head_k4_rank0.bin` | 165,478,479 | `5d48bdebd05fc7ebd6567fe999afbf032504b4015b2de03dbbac8cdbed6bbad6` |
| `p16/head_k4_rank1.bin` | 165,478,484 | `6715d44dc02f9e988fb8a32949e9e19d3d711def744f6c3b3c221e03f79cd82a` |

The loader uses the K4 files for draft proposals. Strict verification uses the K8 target head. Check both startup logs for `BEAST_16_HEAD_K3 loaded` with the correct rank, `k2=8 bytes=165478400`, and the target layout with `head_k2=16`. The historical label says K3 for both K3 and K4. A missing draft file can silently change the serving path.

`sidecars.py` validates the pinned tokenizer and installs these three files. Keep their bytes unchanged on both hosts.

| Relative to the kit directory | SHA-256 |
| --- | --- |
| `token_map.json` | `14ecfde65869e94ffe60a4fdd4a5fb4e60c83364156e93cda51473de33d1151f` |
| `engram.json` | `abb65451c9a62f232b0ebf7208a158c8f6c413837714e4826b3bcdb88a15f451` |
| `vision/gate_bias_vl.safetensors` | `8dbcf9ebb2bdeb14d522e7ad1bf79178cfd421d7e6a7203e5b0fe5298b4313c1` |

The script extracts the 40 target layers' 384-element FP32 vision routing biases from the checkpoint. The JSON files encode the lookup from 129,280 tokenizer IDs to 99,092 compressed IDs and the Engram multipliers for layers 1 and 14. We regenerated both files from the 1214 tokenizer following [DeepSeek's Engram implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/inference/engram.py) and verified their digests against the serving kit. Kernel binaries and rotary tables are separate runtime assets.

## Credits

Robert Hattala, Random Llama Software, LLC. The Apache-2.0 preparation scripts implement the [TensorFold](https://github.com/bertholomus/TensorFold/tree/fbbc97132cd004237d9887b8d3185896efaedc5c) rank layout and use the [ExLlamaV3](https://github.com/turboderp-org/exllamav3) EXL3 format. The JSON data derives from [DeepSeek 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). Its MIT license follows.

Thank you to [RunPod](https://www.runpod.io) (RunPod.io) for the on-demand multi-GPU compute behind our earlier speculative drafter training, teacher capture and EXL3 precision calibration and polishing. That support helped us share this work with the local AI community. The selected StageB weights precede the experimental polishing step.

MIT License

Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
