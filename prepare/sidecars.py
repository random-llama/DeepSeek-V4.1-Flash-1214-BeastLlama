#!/usr/bin/env python3
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# SPDX-License-Identifier: Apache-2.0
"""Verify both StageB K4 draft heads and prepare the model-specific kit files."""

import argparse
import hashlib
import json
import struct
import tempfile
import os
from pathlib import Path

from pack import ShardReader, checked

SOURCE = "8108c1f477ea07125394e8be834696f6f9b13cfe"
HEAD_SHA256 = (
    "5d48bdebd05fc7ebd6567fe999afbf032504b4015b2de03dbbac8cdbed6bbad6",
    "6715d44dc02f9e988fb8a32949e9e19d3d711def744f6c3b3c221e03f79cd82a",
)
KIT_SHA256 = {
    "token_map.json": "14ecfde65869e94ffe60a4fdd4a5fb4e60c83364156e93cda51473de33d1151f",
    "engram.json": "abb65451c9a62f232b0ebf7208a158c8f6c413837714e4826b3bcdb88a15f451",
    "vision/gate_bias_vl.safetensors": "8dbcf9ebb2bdeb14d522e7ad1bf79178cfd421d7e6a7203e5b0fe5298b4313c1",
}


def check_head(path, rank):
    """Check the entire file, including its rank-specific TFDSRK01 index."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != HEAD_SHA256[rank]:
        raise ValueError(f"Wrong K4 draft head for rank {rank}: {digest.hexdigest()}")
    print(f"{digest.hexdigest()}  {path.name}")


def vision_bias(model):
    """Materialize just the 40 target layers, in the same order as the original kit."""
    metadata = {"__metadata__": {"source": SOURCE, "role": "bias"}}
    data = bytearray()
    for layer in range(40):
        key = f"layers.{layer}.ffn.gate.bias_vl"
        dtype, shape, raw = model.read_slice_bytes(key, None, None, None, None)
        if dtype != "F32" or shape != [384] or len(raw) != 1536:
            raise ValueError(f"Unexpected vision bias layout at {key}")
        start = len(data)
        data.extend(raw)
        metadata[key] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])
    header = json.dumps(metadata, separators=(",", ":")).encode("ascii")
    header += b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header + data


def install(path, payload, expected):
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected {path.name} SHA-256: {actual}")
    if path.exists() or path.is_symlink():
        checked(path, expected)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
            temp.write(payload)
            temp.flush()
            os.link(temp.name, path)
    print(f"{expected}  {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Complete v1 snapshot")
    parser.add_argument("--kit-dir", type=Path, required=True)
    parser.add_argument("--heads-dir", type=Path, help="Defaults to MODEL_DIR/p16")
    args = parser.parse_args()
    heads = args.heads_dir or args.model_dir / "p16"
    for rank in range(2):
        check_head(heads / f"head_k4_rank{rank}.bin", rank)
    checked(args.model_dir / "tokenizer.json",
            "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b")
    with ShardReader(args.model_dir) as model:
        bias = vision_bias(model)
    for name, expected in KIT_SHA256.items():
        payload = bias if name.startswith("vision/") else Path(__file__).with_name(name).read_bytes()
        install(args.kit_dir / name, payload, expected)


if __name__ == "__main__":
    main()
