#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Random Llama Software, LLC
"""Compile the BF16 verification cubin with NVRTC. Does not open the GPU."""

import argparse
import ctypes as c
import os
from pathlib import Path


def compile_ordered(infile, include):
    rtc = c.CDLL(os.environ.get("NVRTC_LIB", "libnvrtc.so.13"))
    program = c.c_void_p()

    def check(status):
        if status:
            raise RuntimeError(f"NVRTC returned {status}")

    options = [b"--gpu-architecture=sm_121f", b"--std=c++17", b"-I" + os.fsencode(include), b"--restrict"]
    check(rtc.nvrtcCreateProgram(c.byref(program), infile.read_bytes(), b"ordered.cu", 0, None, None))
    try:
        args = (c.c_char_p * len(options))(*options)
        status = rtc.nvrtcCompileProgram(program, len(options), args)
        size = c.c_size_t()
        if status:
            check(rtc.nvrtcGetProgramLogSize(program, c.byref(size)))
            log = c.create_string_buffer(size.value)
            check(rtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.value.decode(errors="replace"))
        check(rtc.nvrtcGetCUBINSize(program, c.byref(size)))
        if not 0 < size.value < 1 << 20:
            raise RuntimeError("Unexpected ordered48 cubin size")
        blob = c.create_string_buffer(size.value)
        check(rtc.nvrtcGetCUBIN(program, blob))
        return blob.raw
    finally:
        check(rtc.nvrtcDestroyProgram(c.byref(program)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include", default="/usr/local/cuda/include")
    args = parser.parse_args()
    binary = compile_ordered(Path(__file__).resolve().parent / "cuda/ordered48.cu", args.include)
    with args.output.open("xb") as destination:
        destination.write(binary)
