#!/usr/bin/env python3
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# SPDX-License-Identifier: Apache-2.0
"""Pack one 1214 SuperV2 StageB TP2 rank, checking the exact c66a bytes.

Derived from our StageB packer. The tensor plan and casts are unchanged.
This release pins the input metadata and checks the output before publication.
"""
import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

MODEL_FILES = {
    "MANIFEST.sha256": "41f06a1982d9bf851eb225f0c5329989695aaf691e840eec5f37c549d50bf216",
    "model.safetensors.index.json": "80acdf4ab76700148b568752988aa4016a6c8ba6e1a75f5d18f898c7f5d2c9ec",
    "config.json": "4c40ed3adf27db3e8d8be4b0cfccbdeee1f46b0bd8f4991206943056468134be",
}
RANK_FILES = (
    (107756449056, "15c922a8252c0e7b8f035415be10854e27c44ed96ac617216674d44f21675e01"),
    (107756876241, "9de93b5f9ede5d0fdcea19754c352936c90ffdaf58a7fd9843c6f5a5fa18b49f"),
)


def checked(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {path.name}. Use the v1 StageB snapshot.")
    return data


def read_at(fd, size, offset):
    if hasattr(os, "pread"):
        return os.pread(fd, size, offset)
    # The rank writer is single threaded and owns its shard descriptors.
    os.lseek(fd, offset, os.SEEK_SET)
    return os.read(fd, size)


SAFETENSORS_DTYPES = {
    "BF16": ("bfloat16", 2),
    "F16": ("float16", 2),
    "F32": ("float32", 4),
    "I16": ("int16", 2),
    "I32": ("int32", 4),
    "I64": ("int64", 8),
    "U8": ("uint8", 1),
    "F8_E4M3": ("float8_e4m3fn", 1),
}

TORCH_CAST_TARGET = {
    "torch.float32": "F32",
    "torch.float16": "F16",
    "None": None,
}


def build_wants(cfg_top: dict, rank: int, world: int = 2, dspark: bool = True):
    tc = cfg_top["text_config"]
    layers = int(tc["num_hidden_layers"])
    heads = int(tc["num_attention_heads"])
    head_dim = int(tc["head_dim"])
    o_groups = int(tc["o_groups"])
    o_lora = int(tc["o_lora_rank"])
    experts = int(tc["n_routed_experts"])
    expert_width = int(tc["moe_intermediate_size"])
    vocab = int(tc["vocab_size"])
    engram_heads = int(tc["engram_n_heads"])
    engram_head_dim = int(tc["engram_head_dim"])
    engram_ngram = int(tc["engram_max_ngram_size"])
    dspark_block = int(tc["dspark_block_size"])
    draft_layers = int(tc["num_nextn_predict_layers"])
    draft_experts = int(tc["dspark_n_routed_experts"])
    kv_sources = set(int(x) for x in tc["kv_source_layer_ids"])
    index_sources = set(int(x) for x in tc["index_source_layer_ids"])
    engram_layers = set(int(x) for x in tc["engram_layer_ids"])
    ratios = [int(x) for x in tc["compress_ratios"]]

    def rng(per):
        return (rank * per, (rank + 1) * per)

    heads_r = heads // world
    groups_r = o_groups // world
    inter_r = expert_width // world
    vocab_r = vocab // world
    engram_rows_r = ((engram_ngram - 1) * engram_heads // world) * engram_head_dim

    head_cols = rng(vocab_r)
    wq_b_cols = rng(heads_r * head_dim)
    wo_a_groups = (rank * groups_r, groups_r)
    wo_b_rows = rng(groups_r * o_lora)
    xp_half = rng(inter_r)
    engram_rows = rng(engram_rows_r)

    wants = []

    def plain(tensor, dtype_str):
        wants.append(("plain", tensor, dtype_str, None, None, f"{tensor}|{dtype_str}"))

    def exl3(prefix, cols, rows):
        cs = f"({cols[0]}, {cols[1]})" if cols is not None else "None"
        rs = f"({rows[0]}, {rows[1]})" if rows is not None else "None"
        for part in ("tr", "suh", "svh"):
            wants.append(("exl3", prefix, cols, rows, part, f"{prefix}|{cs}|{rs}|{part}"))

    def block(p, i, n_exp):
        for hc in ("hc_attn", "hc_ffn"):
            for part in ("fn", "scale", "base"):
                plain(f"{p}.{hc}_{part}", "torch.float32")
        plain(f"{p}.attn_norm.weight", "None")
        plain(f"{p}.ffn_norm.weight", "None")
        exl3(f"{p}.attn.wq_a", None, None)
        plain(f"{p}.attn.q_norm.weight", "None")
        exl3(f"{p}.attn.wq_b", wq_b_cols, None)
        exl3(f"{p}.attn.wkv", None, None)
        plain(f"{p}.attn.kv_norm.weight", "None")
        plain(f"{p}.attn.attn_sink", "torch.float32")
        for g in range(wo_a_groups[0], wo_a_groups[0] + wo_a_groups[1]):
            exl3(f"{p}.attn.wo_a.slice.{g}", None, None)
        exl3(f"{p}.attn.wo_b", None, wo_b_rows)
        if i in kv_sources:
            exl3(f"{p}.attn.compressor.wkv", None, None)
            plain(f"{p}.attn.compressor.norm.weight", "None")
            if ratios[i] > 1:
                exl3(f"{p}.attn.compressor.wgate", None, None)
        if i in index_sources:
            exl3(f"{p}.attn.indexer.wq_b", None, None)
            plain(f"{p}.attn.indexer.weights_proj.weight", "torch.float32")
            if i in kv_sources:
                exl3(f"{p}.attn.indexer.wk", None, None)
                plain(f"{p}.attn.indexer.k_norm.weight", "None")
        plain(f"{p}.ffn.gate.weight", "torch.float16")
        plain(f"{p}.ffn.gate.bias", "torch.float32")
        for e in range(n_exp + 1):
            ep = f"{p}.ffn.experts.{e}" if e < n_exp else f"{p}.ffn.shared_experts"
            exl3(f"{ep}.w1", xp_half, None)
            exl3(f"{ep}.w3", xp_half, None)
            exl3(f"{ep}.w2", None, xp_half)
        if i in engram_layers:
            exl3(f"{p}.engram.wkv", None, engram_rows)
            plain(f"{p}.engram.q_weight", "torch.float32")
            plain(f"{p}.engram.k_weight", "torch.float32")

    plain("embed.weight", "None")
    plain("norm.weight", "None")
    exl3("head", head_cols, None)
    for i in range(layers):
        block(f"layers.{i}", i, experts)
    if dspark and dspark_block > 0:
        for j in range(draft_layers):
            block(f"mtp.{j}", layers + j, draft_experts)
        last = f"mtp.{draft_layers - 1}"
        exl3("mtp.0.main_proj", None, None)
        plain("mtp.0.main_norm.weight", "None")
        plain(f"{last}.norm.weight", "None")
        plain(f"{last}.markov_head.embed.weight", "None")
        plain(f"{last}.markov_head.head.weight", "None")
        plain(f"{last}.confidence_head.proj.weight", "None")
    return wants


def cast_bytes(raw: bytes, src_dt: str, dst_dt: str) -> bytes:
    if src_dt == dst_dt:
        return raw
    if src_dt == "F16" and dst_dt == "F32":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        return arr.astype("<f4").tobytes()
    if src_dt == "BF16" and dst_dt == "F32":
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        return (u16 << 16).astype("<u4").tobytes()
    if src_dt == "BF16" and dst_dt == "F16":
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        f32 = np.frombuffer((u16 << 16).astype("<u4").tobytes(), dtype="<f4")
        if not np.isfinite(f32).all() or np.abs(f32).max() > 65504.0:
            raise ValueError("Overflow/NaN casting BF16->F16")
        return f32.astype("<f2").tobytes()
    raise ValueError(f"Unsupported cast {src_dt} -> {dst_dt}")


class ShardReader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.fds = {}
        self.meta = {}

    def __enter__(self):
        get = lambda name: checked(self.model_dir / name, MODEL_FILES[name])
        get("MANIFEST.sha256")
        self.config = json.loads(get("config.json"))
        self.wmap = json.loads(get("model.safetensors.index.json"))["weight_map"]
        try:
            for sh in sorted(set(self.wmap.values())):
                fd = os.open(self.model_dir / sh, os.O_RDONLY | getattr(os, "O_BINARY", 0))
                self.fds[sh] = (fd, 0)
                hlen = struct.unpack("<Q", read_at(fd, 8, 0))[0]
                if not 0 < hlen <= 64 << 20:
                    raise ValueError(f"Invalid Safetensors header length in {sh}")
                hdr = json.loads(read_at(fd, hlen, 8))
                hdr.pop("__metadata__", None)
                end = max(t["data_offsets"][1] for t in hdr.values())
                if os.fstat(fd).st_size != 8 + hlen + end:
                    raise ValueError(f"Truncated or extended shard {sh}")
                self.fds[sh] = (fd, 8 + hlen)
                self.meta[sh] = hdr
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        for fd, _ in self.fds.values():
            os.close(fd)
        self.fds.clear()

    def describe(self, name: str):
        sh = self.wmap[name]
        info = self.meta[sh][name]
        return sh, info["dtype"], tuple(info["shape"]), info["data_offsets"]

    def read_slice_bytes(self, name: str, cols, rows, part: str | None, cast_target: str | None):
        sh, src_dt, shp, (do0, do1) = self.describe(name)
        fd, data_base = self.fds[sh]
        esz = SAFETENSORS_DTYPES[src_dt][1]
        if part is None:
            dst_dt = cast_target if cast_target is not None else src_dt
            raw = read_at(fd, do1 - do0, data_base + do0)
            assert len(raw) == math.prod(shp) * esz
            return dst_dt, list(shp), cast_bytes(raw, src_dt, dst_dt)
        if part == "tr":
            assert src_dt == "I16" and len(shp) == 3
            a, b = (0, shp[0]) if rows is None else (rows[0] // 16, rows[1] // 16)
            d, e = (0, shp[1]) if cols is None else (cols[0] // 16, cols[1] // 16)
            assert 0 <= a < b <= shp[0] and 0 <= d < e <= shp[1]
            out_shp = [b - a, e - d, shp[2]]
            row_stride = shp[1] * shp[2] * esz
            col_off = d * shp[2] * esz
            slice_bytes = (e - d) * shp[2] * esz
            if d == 0 and e == shp[1]:
                start = data_base + do0 + a * row_stride
                data = read_at(fd, (b - a) * row_stride, start)
            else:
                chunks = []
                for rr in range(a, b):
                    start = data_base + do0 + rr * row_stride + col_off
                    chunks.append(read_at(fd, slice_bytes, start))
                data = b"".join(chunks)
            assert len(data) == math.prod(out_shp) * esz
            return src_dt, out_shp, data
        else:
            assert src_dt == "F16" and len(shp) == 1
            ran = rows if part == "suh" else cols
            a, b = (0, shp[0]) if ran is None else ran
            assert 0 <= a < b <= shp[0]
            data = read_at(fd, (b - a) * esz, data_base + do0 + a * esz)
            assert len(data) == (b - a) * esz
            return src_dt, [b - a], data


def rank_entries(model, rank):
    """Yield the original TFDSRK01 order with each tensor's rank-local view."""
    for kind, name, first, second, part, key in build_wants(model.config, rank):
        if kind == "plain":
            cols, rows = None, None
            target = TORCH_CAST_TARGET[first]
        else:
            cols, rows = first, second
            name += "." + ("trellis" if part == "tr" else part)
            target = None
        _, dtype, shape, _ = model.describe(name)
        dtype = target or dtype
        if part == "tr":
            m, n, stride = shape
            if rows is not None:
                m = (rows[1] - rows[0]) // 16
            if cols is not None:
                n = (cols[1] - cols[0]) // 16
            shape = (m, n, stride)
        elif part in ("suh", "svh"):
            span = rows if part == "suh" else cols
            if span is not None:
                shape = (span[1] - span[0],)
        label, width = SAFETENSORS_DTYPES[dtype]
        yield (name, cols, rows, part, target), key, label, list(shape), width * math.prod(shape)


def pack(model, rank, output):
    index = []
    digest = hashlib.sha256()
    offset = 0
    start = time.monotonic()

    def emit(data):
        output.write(data)
        digest.update(data)

    for item, key, label, shape, size in rank_entries(model, rank):
        pad = (-offset) & 255
        offset += pad
        index.append([key, label, shape, offset, size])
        if output is not None:
            dtype, actual, data = model.read_slice_bytes(*item)
            if actual != shape or SAFETENSORS_DTYPES[dtype][0] != label or len(data) != size:
                raise ValueError(f"Invalid slice for {key}")
            emit(bytes(pad))
            emit(data)
            del data
        offset += size
        if output is not None and len(index) % 30000 == 0:
            print(f"rank={rank} entries={len(index)} GiB={offset / 2**30:.2f} "
                  f"seconds={time.monotonic() - start:.1f}", flush=True)

    trailer = json.dumps(index, separators=(",", ":"), allow_nan=False).encode("ascii")
    trailer += struct.pack("<Q8s", offset, b"TFDSRK01")
    total = offset + len(trailer)
    expected_size, expected_digest = RANK_FILES[rank]
    if total != expected_size:
        raise ValueError(f"Rank {rank} size mismatch: {total} != {expected_size}")
    if output is None:
        print(f"Metadata only: rank={rank} entries={len(index)} planned_bytes={total}")
        return
    emit(trailer)
    if digest.hexdigest() != expected_digest:
        raise ValueError(f"Rank {rank} SHA-256 mismatch: {digest.hexdigest()}")
    print(f"rank={rank} entries={len(index)} bytes={total} sha256={digest.hexdigest()}")


def main():
    if not __debug__:
        raise SystemExit("Use Python without -O so tensor shape checks remain active")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True, choices=[0, 1])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Check headers and layout only")
    mode.add_argument("--out", type=Path, help="New rank-cache file on a local filesystem")
    args = parser.parse_args()
    with ShardReader(args.model_dir) as model:
        if args.dry_run:
            pack(model, args.rank, None)
            return
        out = args.out
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        # Use a sibling temporary file so a failed pack never occupies the final path.
        with tempfile.NamedTemporaryFile(dir=out.parent, prefix=out.name + ".",
                                         suffix=".part", buffering=8 << 20) as tmp:
            pack(model, args.rank, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp.name, out)
        print(f"Published {out}")


if __name__ == "__main__":
    main()
