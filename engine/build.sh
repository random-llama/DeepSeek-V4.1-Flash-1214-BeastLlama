#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Random Llama Software, LLC
# Linux aarch64. Offline build only. Does not start an inference service.
set -euo pipefail
umask 022
if [[ $# != 3 ]]; then
  echo "Usage: bash engine/build.sh SOURCE NEW_OUTPUT TOKENIZER_JSON" >&2
  exit 2
fi
root=$(cd "$(dirname "$0")" && pwd -P)
src=$(realpath -e "$1")
out=$(realpath -m "$2")
tokenizer=$(realpath -e "$3")
cuda=${CUDA_HOME:-/usr/local/cuda}
nvcc=${NVCC:-$cuda/bin/nvcc}
zig=${ZIG:-zig}
jobs=${JOBS:-4}
export CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void
export LC_ALL=C

[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || { echo "Build on Linux aarch64." >&2; exit 2; }
[[ $jobs =~ ^[1-9][0-9]*$ ]] || { echo "JOBS must be positive." >&2; exit 2; }
[[ $("$zig" version) == 0.17.0 ]] || { echo "Use Zig 0.17.0." >&2; exit 2; }
"$nvcc" --version
test -d "$src/zig"
case "$out/" in "$src/"*) echo "Use a separate output directory." >&2; exit 2;; esac
if [[ -n ${CHAIN58_CUBIN:-} ]]; then CHAIN58_CUBIN=$(realpath -e "$CHAIN58_CUBIN"); fi
if [[ -n ${FATBIN_DIR:-} ]]; then FATBIN_DIR=$(realpath -e "$FATBIN_DIR"); fi
if [[ -n ${ENGRAM_BF16_CUBIN:-} ]]; then ENGRAM_BF16_CUBIN=$(realpath -e "$ENGRAM_BF16_CUBIN"); fi
if [[ -n ${GU160_CUBIN:-} ]]; then GU160_CUBIN=$(realpath -e "$GU160_CUBIN"); fi

verify() { printf '%s  %s\n' "$1" "$2" | sha256sum --strict -c -; }
verify c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b "$tokenizer"
verify fb2278d9f62a2e28e49d76e97a3797e39bb078f16668f78b550ddbeae4358ebb "$root/source.sha256"
verify 4ef9868a74665d9e166f01ed1279b1350db10c4b1d1c8d1742c007b3b11026bf "$root/cuda.sha256"
verify de832a594f9753caba6f44643a85d29caf45cc3cad75085cccd7a5d1e03570bf "$root/fatbins.sha256"
(cd "$root" && sha256sum --strict --quiet -c cuda.sha256)
mkdir "$out"
mkdir "$out/src" "$out/release"
# Copy only the selected files. Ignore stale caches, binaries and unrelated checkouts.
cut -c67- "$root/source.sha256" | tar -C "$src" -cf - --verbatim-files-from -T - | tar -C "$out/src" -xf -
cd "$out/src"
sha256sum --strict --quiet -c "$root/source.sha256"
export ZIG_LOCAL_CACHE_DIR="$out/zig-local" ZIG_GLOBAL_CACHE_DIR="$out/zig-global"
family=zig/src/families/dsv41
fats="$out/release/fatbin"
common=(-O3 -std=c++20 --expt-relaxed-constexpr -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__
        -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__)
python3 "$root/ordered48.py" "$family/ordered48.cubin" --include "$cuda/include"
# nvcc encodes a source-specific identifier in the private symbol table.
# Accept only the measured copy when reusing the previous release's kernel.
if [[ -n ${CHAIN58_CUBIN:-} ]]; then
  verify 8a6164678d6fc92281f08d51e151f0f3639c291c80c147d16957bcd217c43b72 "$CHAIN58_CUBIN"
  cp "$CHAIN58_CUBIN" "$family/chain58.cubin"
else
  "$nvcc" --std=c++17 -arch=sm_121f -O3 --fmad=false --cubin "$root/cuda/pack_pick.cu" \
    -Xptxas=-v -o "$family/chain58.cubin" 2>&1 | tee "$out/pack_pick.log"
fi
"$nvcc" "${common[@]}" -gencode=arch=compute_121a,code=sm_121a -Xptxas=-v \
  --cubin "$root/cuda/mhc_finish.cu" -o "$family/mhc_finish.cubin" 2>&1 | tee "$out/mhc_finish.log"
# Standalone BF16+BF16->BF16 Engram TP2 reduction kernel so dsv41_ops.fatbin stays byte-identical to v1.1 (CUDA 13.3.73).
if [[ -n ${ENGRAM_BF16_CUBIN:-} ]]; then
  verify 803a182c9d21410138464ad8c8f1b183eba20904d9e273ccd4346415bb0344fd "$ENGRAM_BF16_CUBIN"
  cp "$ENGRAM_BF16_CUBIN" "$family/engram_bf16.cubin"
else
  "$nvcc" "${common[@]}" --fmad=false --ftz=false -gencode=arch=compute_121a,code=sm_121a -Xptxas=-v \
    --cubin "$root/cuda/engram_bf16.cu" -o "$family/engram_bf16.cubin" 2>&1 | tee "$out/engram_bf16.log"
fi
# This unselected diagnostic is embedded at compile time. The measured
# binary used a separate CUDA 13.3.73 host to assemble this one object.
if [[ -n ${GU160_CUBIN:-} ]]; then
  verify e3f93d865033c78ed10d018ffdd2675b5afc958374336a8a3c28d0538548a3ed "$GU160_CUBIN"
  cp "$GU160_CUBIN" "$family/gu160.cubin"
else
  "$nvcc" "${common[@]}" -I zig/kernels/cuda/dsv41/x3gm -arch=compute_121a --ptx \
    "$root/cuda/gu160.cu" -o "$out/gu160.ptx"
  "$cuda/bin/ptxas" -arch=sm_121a -O3 -v "$out/gu160.ptx" -o "$family/gu160.cubin" 2>&1 | tee "$out/gu160.log"
fi
(cd "$family" && sha256sum ./*.cubin) | tee "$out/embedded.sha256"
if [[ -n ${FATBIN_DIR:-} ]]; then
  mkdir "$fats"
  while read -r _ name; do cp "$FATBIN_DIR/${name##*/}" "$out/$name"; done < "$root/fatbins.sha256"
  (cd "$out" && sha256sum --strict --quiet -c "$root/fatbins.sha256")
else
  "$zig" build fatbins "-Dnvcc=$nvcc" -Dsm=121 "-j$jobs" --prefix "$out/release" --summary all \
    2>&1 | tee "$out/fatbins.log"
fi
(cd "$out" && sha256sum release/fatbin/*.fatbin) > "$out/fatbins.sha256"
[[ $(wc -l < "$out/fatbins.sha256") == 41 ]] || { echo "Expected 41 kernel images." >&2; exit 1; }
if ! cmp -s "$root/fatbins.sha256" "$out/fatbins.sha256"; then
  echo "Compiler output differs from the measured kernel image set. See fatbins.diff." >&2
  diff -u "$root/fatbins.sha256" "$out/fatbins.sha256" > "$out/fatbins.diff" || test "$?" -eq 1
fi
if grep -aFl 'discard.global.L2' "$fats"/*.fatbin; then echo "Unexpected L2 discard." >&2; exit 1; fi

P06_TEST_TOKENIZER="$tokenizer" "$zig" test -lc -O ReleaseSafe --test-filter P06 \
  --dep engine_api --dep template --dep tokenizer -Mroot=zig/src/server/root.zig \
  --dep lanes -Mengine_api=zig/src/core/engine_api.zig -Mtemplate=zig/src/core/template/template.zig \
  -Mtokenizer=zig/src/core/tokenizer/tokenizer.zig -Mlanes=zig/src/core/lanes/lanes.zig \
  2>&1 | tee "$out/tokenizer.log"
grep -F 'P06 loaded vocab=129280' "$out/tokenizer.log"
"$zig" build test "-j$jobs" --summary all 2>&1 | tee "$out/test.log"
"$zig" build native dsv41-lanes -Doptimize=fast "-Dfatbins=$fats" "-j$jobs" --summary all \
  --prefix "$out/release" 2>&1 | tee "$out/build.log"
cd "$out"
sha256sum --strict --quiet -c fatbins.sha256
cp "$root/licenses/tensorfold/LICENSE" "$root/NOTICE" release/
cp -R "$root/licenses" release/
sha256sum release/bin/tf-dsv41-lanes release/native/bin/tensorfold-native | tee release.sha256
