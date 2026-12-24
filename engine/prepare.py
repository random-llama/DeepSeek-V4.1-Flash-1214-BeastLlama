#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Random Llama Software, LLC
"""Reconstruct the c81b (v1.1) public source tree in a new directory, offline."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
PIN = "fbbc97132cd004237d9887b8d3185896efaedc5c"
BASE = "662bbd779ba7e39f2038bd59349c1942fc0daed7a54df5bb6bc7e535e35df8e2"
PATCH = "dfa1ba9105f056191833ca6a64fe84180d280a858e0b27396b54c1d0b0d4639f"
PUBLIC = "9e763dfa8755b57eabcb535830471f8298babc8d28b555fd18e6e95a6ed3d0ae"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inventory(files):
    return "".join(f"{digest(files[name])}  {name}\n" for name in sorted(files)).encode()


def reconstruct(archive, destination):
    manifest = (HERE / "source.sha256").read_bytes()
    patch = (HERE / "beastllama-c81b.patch").read_bytes()
    if digest(manifest) != PUBLIC or digest(patch) != PATCH:
        raise SystemExit("Source inventory or patch differs from the c81b (v1.1) release. Use LF checkouts.")
    selected = {line[66:] for line in manifest.decode().splitlines()}
    # Read only the pinned regular files. Archive paths never control output paths.
    files = {}
    with tarfile.open(archive, "r:*") as tar:
        if tar.pax_headers.get("comment", PIN) != PIN:
            raise SystemExit("Unexpected TensorFold revision.")
        for member in tar:
            name = member.name.partition("/")[2]
            if name not in selected:
                continue
            if not member.isfile() or name in files or member.size > 8 << 20:
                raise SystemExit(f"Unexpected archive entry for {name}")
            files[name] = tar.extractfile(member).read()
    if digest(inventory(files)) != BASE:
        raise SystemExit(f"Expected the 1,102 selected files from TensorFold {PIN}.")
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    # A caller can place the output under a different checkout. Keep Git outside
    # the parent repository so that it cannot silently skip the selected paths.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CEILING_DIRECTORIES"] = str(destination.parent)
    subprocess.run(
        ["git", "-c", "core.autocrlf=false", "apply", "--no-index", "--whitespace=nowarn", "-"],
        input=patch, check=True, cwd=destination, env=env,
    )
    actual = {p.relative_to(destination).as_posix(): p.read_bytes()
              for p in destination.rglob("*") if p.is_file()}
    if inventory(actual) != manifest:
        raise SystemExit("Patched source failed validation. Do not build this tree.")
    print(f"Verified {len(actual)} source files. Inventory SHA-256 {PUBLIC}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="TensorFold tar.gz at the documented revision")
    parser.add_argument("destination", type=Path, help="a new directory")
    args = parser.parse_args()
    reconstruct(args.archive, args.destination.resolve())
