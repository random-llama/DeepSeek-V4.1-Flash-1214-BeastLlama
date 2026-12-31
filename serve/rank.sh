#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Random Llama Software, LLC
# Run one foreground process in an already prepared Linux container.
set -euo pipefail

fail() { printf 'rank.sh: %s\n' "$*" >&2; exit 2; }
usage() { fail "usage: bash serve/rank.sh {0|1} [--dry-run|--check]"; }
[[ $# == 1 || $# == 2 ]] || usage
[[ $1 == 0 || $1 == 1 ]] || usage
[[ $# == 1 || $2 == --dry-run || $2 == --check ]] || usage
rank=$1
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
: "${MODEL:?Set MODEL to the StageB snapshot directory}"
: "${KIT:?Set KIT to the prepared kit directory}"
: "${RANK_DIR:?Set RANK_DIR to the local rank cache directory}"
: "${ENGRAM:?Set ENGRAM to the directory with native shards 47 and 48}"
: "${TF_TP_MASTER:?Set TF_TP_MASTER to the rank 0 fabric IPv4 address}"
: "${TF_RDMA_DEVICES:?Set TF_RDMA_DEVICES to the two local verbs devices, comma-separated}"
: "${NCCL_SOCKET_IFNAME:?Set NCCL_SOCKET_IFNAME to the local fabric network interface}"

BUILD=${BUILD:-work/build}
HEADS_DIR=${HEADS_DIR:-$MODEL/p16}
BEAST_PORT=${BEAST_PORT:-8899}
TF_TP_PORT=${TF_TP_PORT:-29620}
TF_RDMA_GID_INDEX=${TF_RDMA_GID_INDEX:-3}
[[ $TF_TP_MASTER =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || fail "invalid master IPv4 address"
IFS=. read -r -a octets <<< "$TF_TP_MASTER"
for byte in "${octets[@]}"; do (( 10#$byte < 256 )) || fail "invalid master IPv4 address"; done
(( 10#${octets[0]} != 0 && 10#${octets[0]} != 127 )) || fail "use a private fabric address"
[[ $TF_RDMA_DEVICES =~ ^([^,[:space:]]+),([^,[:space:]]+)$ ]] || fail "expected two verbs devices"
[[ ${BASH_REMATCH[1]} != "${BASH_REMATCH[2]}" ]] || fail "use distinct verbs devices"
[[ $TF_RDMA_GID_INDEX =~ ^[0-9]{1,3}$ ]] && (( 10#$TF_RDMA_GID_INDEX < 256 )) ||
  fail "TF_RDMA_GID_INDEX must be in 0..255"
for port in "$BEAST_PORT" "$TF_TP_PORT"; do
  [[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || fail "invalid port $port"
done

# Keep the container's driver/library environment. Drop unrelated engine flags.
settings=(
  "TF_TP_MASTER=$TF_TP_MASTER" "TF_TP_PORT=$TF_TP_PORT"
  "TF_RDMA_DEVICES=$TF_RDMA_DEVICES" "TF_RDMA_GID_INDEX=$TF_RDMA_GID_INDEX"
  "NCCL_IB_HCA=${NCCL_IB_HCA:-$TF_RDMA_DEVICES}" "NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME"
  "NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-$TF_RDMA_GID_INDEX}"
  "TF_DS_KIT=$KIT" "TENSORFOLD_CUDA_KERNELS=$KIT/aot" "TF_DS_TOKEN_MAP=$KIT/token_map.json"
  "TF_DS_ENGRAM=$ENGRAM" "TF_DS_RANK_CACHE=$RANK_DIR" "TF_DS_P16_DIR=$HEADS_DIR"
)
if [[ -n ${TF_DS_RANK_OVERLAY:-} ]]; then
  [[ -f $TF_DS_RANK_OVERLAY && ! -L $TF_DS_RANK_OVERLAY && -r $TF_DS_RANK_OVERLAY ]] ||
    fail "TF_DS_RANK_OVERLAY must be a readable regular file"
  settings+=("TF_DS_RANK_OVERLAY=$TF_DS_RANK_OVERLAY")
fi
unset "${!TF_@}" "${!TENSORFOLD_@}" EXPERT_TOPP
while IFS= read -r line; do
  [[ -z $line || $line == '#'* ]] && continue
  [[ $line =~ ^[A-Z_][A-Z0-9_]*=[a-zA-Z0-9_.,-]*$ ]] || fail "invalid v15.env entry"
  settings+=("$line")
done < "$root/v15.env"
export "${settings[@]}"

if [[ $rank == 1 ]]; then
  cmd=("$BUILD/release/bin/tf-dsv41-lanes" "$MODEL" "$RANK_DIR" 1 "$TF_TP_WORLD"
       "$TF_TP_MASTER" "$TF_TP_PORT" "$KIT" --engram "$ENGRAM" --token-map "$TF_DS_TOKEN_MAP"
       --pool "$TF_DS_POOL_TOKENS" --context 1048576 --streams "$TF_DS_STREAMS"
       --round-rows "$TF_DS_ROUND_ROWS" --rdma "$TF_RDMA_DEVICES" --graphs 1 --side 1 --prefetch 1 --aio 1)
else
  cmd=("$BUILD/release/native/bin/tensorfold-native" serve "$MODEL" --backend cuda
       --host 127.0.0.1 --port "$BEAST_PORT" --name BeastLlama-dsv41-1214
       --context 1048576 --parallel "$TF_DS_STREAMS" --max-tokens 32768 --temperature 1.0
       --top-p 0.95 --top-k 20 --thinking --reasoning-effort high --prompt-cache-gib 0.25 --learn --learn-gib 64 --no-update-check)
fi
if [[ ${2:-} == --dry-run ]]; then
  printf '%s\n' "${settings[@]}"
  printf 'exec'
  printf ' %q' "${cmd[@]}"
  printf '\n'
  exit 0
fi

[[ -f ${cmd[0]} && -x ${cmd[0]} ]] || fail "missing executable ${cmd[0]}"
head=$HEADS_DIR/head_k4_rank$rank.bin
# The engine's K4 loader uses a 256-byte path buffer and can skip an unreadable head.
[[ $(printf %s "$head" | wc -c) -lt 256 ]] || fail "shorten HEADS_DIR to fit the K4 loader"
cache=$RANK_DIR/rank${rank}of2-super-v2-stageb.bin
matches=("$RANK_DIR"/rank"${rank}"of2-*.bin)
sizes=(107756449056 107756876241)
[[ ${#matches[@]} == 1 && -f $cache && ! -L $cache && $(stat -c %s -- "$cache") == "${sizes[rank]}" ]] ||
  fail "expected one regular cache for rank $rank of the correct size at $cache"
files=("$cache" "$head" "$MODEL/config.json"
       "$ENGRAM"/model-0004{7,8}-of-00048.safetensors "$KIT"/{engram,token_map}.json
       "$KIT"/rope-{plain,compressed}-{cos,sin}.f32 "$KIT/aot/aot.json"
       "$KIT"/cubins/{linear,linear_grouped,experts,experts_cb}.cubin
       "$KIT/vision/gate_bias_vl.safetensors" /opt/wave44.cubin)
if [[ $rank == 0 ]]; then
  files+=("$MODEL"/{tokenizer.json,tokenizer_config.json,chat_template.jinja,model.safetensors.index.json}
          "$MODEL/model-00041-of-00041.safetensors" "$KIT/vision/torch_fmha_sm120.cubin")
fi
for file in "${files[@]}"; do
  [[ -f $file && -s $file && -r $file ]] || fail "missing, empty or unreadable $file"
done
[[ -d $KIT/aot/cubins ]] || fail "missing $KIT/aot/cubins"
heads=(5d48bdebd05fc7ebd6567fe999afbf032504b4015b2de03dbbac8cdbed6bbad6
       6715d44dc02f9e988fb8a32949e9e19d3d711def744f6c3b3c221e03f79cd82a)
sha256sum --check --strict --quiet - <<EOF
${heads[rank]}  $head
4c40ed3adf27db3e8d8be4b0cfccbdeee1f46b0bd8f4991206943056468134be  $MODEL/config.json
25c1ab194ae7de3db84152279e4dad548543784aa773cbdb1f469d871aab7fed  /opt/wave44.cubin
EOF
if [[ ${2:-} == --check ]]; then
  printf 'Rank %s input checks passed.\n' "$rank"
  exit 0
fi
exec "${cmd[@]}"
