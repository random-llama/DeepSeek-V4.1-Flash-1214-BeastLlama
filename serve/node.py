#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Random Llama Software, LLC
"""Manage one local v1.9.1 rank. Run from the prepared deployment directory."""

import argparse
import hashlib
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import sys

IMAGE = "nvcr.io/nvidia/pytorch@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3"
ROOT = Path.cwd().resolve()
IB = Path("/sys/class/infiniband")
THERMAL = Path("/run/dspark-thermal-guard/state")
SERVICE = "beastllama-1214-v1.5"
API_PORT = 8899
TP_PORT = 29620
OVERLAY_PATH = "/app/unlocked.ovl"


def run(*args, logs=False, timeout=120):
    # Zig writes startup evidence to stderr. Never print the contents of a service log.
    result = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT if logs else subprocess.PIPE,
                            text=True, errors="replace", timeout=timeout)
    if result.returncode:
        detail = "cannot read startup logs" if logs else result.stderr.strip()
        raise RuntimeError(f"{args[0]} failed ({result.returncode}) {detail}")
    return result.stdout.strip()


def fabric(rank, master):
    links = json.loads(run("ip", "-j", "address", "show", "up"))
    addresses = {a["local"]: link["ifname"] for link in links
                 for a in link.get("addr_info", []) if a["family"] == "inet"}
    if rank == 0:
        interface = addresses.get(master)
    else:
        route, = json.loads(run("ip", "-j", "-4", "route", "get", master))
        interface = route.get("dev")
        if master in addresses or addresses.get(route.get("prefsrc")) != interface:
            raise RuntimeError("The worker needs a route to the head over the private link.")
    if not interface or interface == "lo":
        raise RuntimeError("Use rank 0's IPv4 address on its active RoCE interface.")

    # The engine uses port 1 on each adapter with a single GID index for both rails.
    rails = {}
    for port in sorted(IB.glob("*/ports/1")):
        if (port / "state").read_text().strip() != "4: ACTIVE":
            continue
        for kind in (port / "gid_attrs/types").glob("[0-9]*"):
            try:
                if kind.read_text().strip() != "RoCE v2":
                    continue
                net = (port / "gid_attrs/ndevs" / kind.name).read_text().strip()
                gid = ipaddress.IPv6Address((port / "gids" / kind.name).read_text().strip())
            except OSError:
                continue  # The kernel also lists unused GID slots.
            if gid.is_unspecified or net not in addresses.values():
                continue
            if gid.ipv4_mapped and addresses.get(str(gid.ipv4_mapped)) != net:
                continue
            rails.setdefault(int(kind.name), []).append((net, port.parents[1].name))
    for index in sorted(rails, key=lambda i: (i != 3, i)):
        pair = sorted(rails[index], key=lambda item: item[0] != interface)
        if len(pair) == 2 and pair[0][0] == interface and pair[1][0] != interface:
            return interface, ",".join(device for _, device in pair), str(index)
    raise RuntimeError(f"Need two active RoCE v2 rails including {interface} with a common GID index. "
                       "Check rdma link show and ip -br address.")


def guard():
    if THERMAL.exists() and THERMAL.read_text().strip() != "NORMAL":
        raise RuntimeError("Thermal guard is not normal. Leave the GPU idle.")
    report = run("nvidia-smi", "-q")
    names = re.findall(r"^\s*Product Name\s*:\s*(.+)$", report, re.M)
    if len(names) != 1 or "GB10" not in names[0]:
        raise RuntimeError("Expected one NVIDIA GB10 per Spark.")
    if re.search(r"Thermal Slowdown\s*:\s*Active\b", report):
        raise RuntimeError("GPU thermal slowdown is active.")
    recovery = re.search(r"GPU Recovery Action\s*:\s*(.+)", report)
    if recovery and recovery[1].strip() not in ("None", "N/A", "Not Supported"):
        raise RuntimeError(f"NVIDIA reports a pending recovery action ({recovery[1].strip()}).")
    if run("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"):
        raise RuntimeError("Another GPU workload is active. Free this Spark before starting.")
    for line in run("ss", "-Hlnt").splitlines():
        port = line.split()[3].rsplit(":", 1)[-1]
        if port in {"8000", "8888", "8897", "8898", str(API_PORT), str(TP_PORT)}:
            raise RuntimeError(f"TCP port {port} is busy. Check existing inference services.")
    active = run("docker", "ps", "--quiet", "--no-trunc").splitlines()
    if active:
        requests = run("docker", "inspect", "--type", "container", "--format",
                       "{{json .HostConfig.DeviceRequests}}", *active)
        for line in requests.splitlines():
            for request in json.loads(line) or []:
                if request["Driver"] == "nvidia" or any("gpu" in caps for caps in request["Capabilities"] or []):
                    raise RuntimeError("Another container has requested GPU access. Check docker ps.")


def labels(rank, master):
    tags = {"io.beastllama.launcher": SERVICE, "io.beastllama.rank": str(rank),
            "io.beastllama.master": master,
            "io.beastllama.install": hashlib.sha256(os.fsencode(ROOT)).hexdigest()}
    token = os.environ.get("BEAST_RUN_ID")
    if token is not None:
        if not re.fullmatch("[0-9a-f]{32}", token):
            raise ValueError("BEAST_RUN_ID must contain 32 lowercase hex digits.")
        tags["io.beastllama.run"] = token
    return tags


def owned(name, tags):
    # Never use a name for stop/remove. It may have been reused after inspection.
    cid = run("docker", "ps", "-aq", "--no-trunc", "--filter", f"name=^/{name}$")
    if not cid:
        return None
    data, = json.loads(run("docker", "inspect", "--type", "container", cid))
    config = data["Config"]
    if (data["Id"] != cid or data["Name"] != "/" + name or config["Image"] != IMAGE
            or not tags.items() <= (config.get("Labels") or {}).items()):
        raise RuntimeError(f"Ownership mismatch for {name}. Leaving that container untouched.")
    return data


def overlay_file(overlay):
    digest, entries, size = overlay
    if not re.fullmatch("[0-9a-f]{64}", digest) or not all(
            re.fullmatch("[1-9][0-9]*", value) for value in (entries, size)):
        raise ValueError("Invalid Unlocked rank specification.")
    path = ROOT / "unlocked" / (digest + ".ovl")
    if not path.is_file() or path.is_symlink() or path.resolve() != path:
        raise ValueError("Missing or linked Unlocked rank file.")
    return path


def invoke(rank, master, name, tags, network, check, overlay=None):
    interface, devices, gid = network
    args = ["docker", "run", "--pull=never", "--workdir", "/app", "--entrypoint", "/bin/bash"]
    if check:
        args += ["--rm", "--network", "none", "-e", "NVIDIA_VISIBLE_DEVICES=void",
                 "-e", "CUDA_VISIBLE_DEVICES=-1"]
    else:
        args += ["-d", "--name", name, "--restart=no", "--network", "host", "--ipc", "host",
                 "--gpus", "all", "--ulimit", "memlock=-1:-1", "--device", "/dev/infiniband"]
        for key, value in tags.items():
            args += ["--label", f"{key}={value}"]
    mounts = {p: f"/app/{p}" for p in ("serve", "model", "ranks", "engram", "runtime/kit", "build/release")}
    mounts["runtime/kit/wave44.cubin"] = "/opt/wave44.cubin"
    if overlay:
        mounts[str(overlay_file(overlay).relative_to(ROOT))] = OVERLAY_PATH
    for src, dest in mounts.items():
        args += ["--mount", f"type=bind,src={ROOT / src},dst={dest},readonly"]
    env = {"MODEL": "/app/model", "RANK_DIR": "/app/ranks", "ENGRAM": "/app/engram",
           "KIT": "/app/runtime/kit", "BUILD": "/app/build", "BEAST_PORT": API_PORT,
           "TF_TP_MASTER": master, "TF_TP_PORT": TP_PORT, "TF_RDMA_DEVICES": devices,
           "NCCL_SOCKET_IFNAME": interface, "TF_RDMA_GID_INDEX": gid,
           "NCCL_IB_GID_INDEX": gid, "NCCL_IB_HCA": devices}
    if overlay:
        env["TF_DS_RANK_OVERLAY"] = OVERLAY_PATH
    for key, value in env.items():
        args += ["-e", f"{key}={value}"]
    args += [IMAGE, "serve/rank.sh", str(rank)]
    if check:
        args.append("--check")
    print(run(*args))


def startup_markers(rank):
    return (f"BEAST_16_HEAD_K3 loaded rank={rank} k2=8 bytes=165478400",
            f"W10_DENSE_SEQUENCE rank={rank} cutoff=4096 fp8=true lt=false")


def rollback_summary(rank, data):
    # Only report fixed milestones and typed Docker state. Keep cleanup independent of log access.
    state = data["State"]
    code, oom = state.get("ExitCode"), state.get("OOMKilled")
    exit_code = code if type(code) is int and 0 <= code <= 255 else "unknown"
    if state["Running"]:
        exit_code = "pending"
    stage, hint = "startup markers unavailable", "Check Docker and GPU access."
    try:
        lines = run("docker", "logs", "--tail", "256", data["Id"], logs=True, timeout=5).splitlines()
        k4, dense = startup_markers(rank)
        if dense in lines:
            stage, hint = "dense prefill configured", "Check the peer and free memory on both Sparks."
        elif k4 in lines:
            stage, hint = "K4 head loaded", "Check the peer and both RoCE links."
        else:
            stage, hint = "no recent startup marker", "Check the image, prepared files and GPU access."
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        pass
    if oom is True:
        hint = "Free memory on this Spark before retrying."
    killed = str(oom).lower() if type(oom) is bool else "unknown"
    print(f"Rank {rank} rollback ({stage}). ExitCode={exit_code} OOMKilled={killed}. {hint}",
          file=sys.stderr, flush=True)


def verify_profile(rank, data, lines, overlay, *, poll=False):
    markers = [line for line in lines if "BEAST_RANK_OVERLAY" in line]
    paths = [v for v in data["Config"]["Env"] if v.startswith("TF_DS_RANK_OVERLAY=")]
    mounts = [m for m in data["Mounts"] if m["Destination"] == OVERLAY_PATH]
    if not overlay:
        if markers or paths or mounts:
            raise RuntimeError(f"Unexpected overlay on Standard rank {rank}.")
        digest = "standard"
    else:
        digest, entries, size = overlay
        expected = f"BEAST_RANK_OVERLAY rank={rank} entries={entries} bytes={size}"
        if markers != [expected] or paths != [f"TF_DS_RANK_OVERLAY={OVERLAY_PATH}"]:
            raise RuntimeError(f"Unlocked load receipt mismatch on rank {rank}.")
        if (len(mounts) != 1 or mounts[0]["Type"] != "bind" or mounts[0]["RW"] is not False
                or mounts[0]["Source"] != str(overlay_file(overlay))):
            raise RuntimeError(f"Unlocked mount mismatch on rank {rank}.")
    if poll:
        return
    # Verify the actual rank process and mounted bytes. Never emit other process settings.
    check = """import hashlib,sys
path = sys.argv[1]
with open('/proc/1/environ', 'rb') as f:
    env = f.read().split(b'\\0')
for name in (b'TF_DS_V14_FAIR_SHORT_C8=2', b'TF_DS_GRAPHS_PRIME=1', b'TF_DS_X3LD_COMPACT_TILES=1',
             b'TF_DS_V15_LONG_CONC_CHUNK=512', b'TF_DS_V15_QUEUE_PACE=1', b'TF_DS_V15_VISION_CUTIN=1',
             b'TF_DS_GRAPH_CAP=128', b'TF_DS_V17_ENGRAM_ALIAS=1', b'TF_DS_V17_NVME_DIRECT=1',
             b'TF_DS_V18_ENGINE_CPU=19', b'TF_DS_V19_ATTN_CUDA=0', b'TF_DS_V19_IDLE_BUNDLE=0',
             b'TF_DS_W3_LINEAR=0', b'TF_DS_V17_RB_DECODE=0'):
    key = name.split(b'=', 1)[0] + b'='
    if [s for s in env if s.startswith(key)] != [name]:
        sys.exit('Unexpected v1.9.1 scheduler or runtime setting')
key = b'TF_DS_RANK_OVERLAY='
if [s for s in env if s.startswith(key)] != ([key + path.encode()] if path else []):
    sys.exit('Unexpected rank overlay path')
if path:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    print(h.hexdigest())
else:
    print('standard')
"""
    result = run("docker", "exec", data["Id"], "python3", "-IB", "-c", check, OVERLAY_PATH if overlay else "")
    if result != digest:
        raise RuntimeError(f"In-container profile checksum mismatch on rank {rank}.")


def worker_loaded(lines):
    # lanes_main.zig flushes this receipt before the follower loop. Only rank 0 initializes Lanes.
    receipts = [line for line in lines if line.lstrip().startswith("{") and '"loaded_s"' in line]
    if not receipts or not receipts[-1].rstrip().endswith("}"):
        return False
    if len(receipts) != 1:
        raise RuntimeError("Duplicate worker load receipt.")
    try:
        record = json.loads(receipts[0])
    except ValueError:
        raise RuntimeError("Invalid worker load receipt.") from None
    seconds = record.get("loaded_s")
    if (type(record.get("rank")) is not int or record["rank"] != 1
            or type(seconds) not in (int, float) or not 0 < seconds < float("inf")
            or type(record.get("pool")) is not int or record["pool"] != 1050624
            or record.get("drafts") is not True):
        raise RuntimeError("Unexpected rank, load time, pool or draft settings in worker load receipt.")
    return True


def ready(rank, data, overlay=None, *, poll=False):
    if data["State"]["Status"] != "running":
        raise RuntimeError(f"Rank {rank} is not running.")
    logs = run("docker", "logs", "--since", data["State"]["StartedAt"], data["Id"], logs=True)
    lines = logs.splitlines()
    k4, dense = startup_markers(rank)
    if k4 not in lines and ("BEAST_16_HEAD_K3 loaded" in logs or "W10_DENSE_SEQUENCE rank=" in logs):
        raise RuntimeError(f"Rank {rank} did not load its expected K4 draft head.")
    if dense not in lines:
        if "W10_DENSE_SEQUENCE rank=" in logs:
            raise RuntimeError(f"Rank {rank} loaded a different dense prefill profile.")
        return False
    if rank == 1:
        if not worker_loaded(lines):
            return False
    else:
        scheduler = [line for line in lines if line.startswith("V14_FAIR_SHORT_C8 mode=")]
        if not scheduler:
            return False
        if scheduler != ["V14_FAIR_SHORT_C8 mode=2"]:
            raise RuntimeError("Head loaded a different v1.4 scheduling profile.")
        qfix = [line for line in lines if line.startswith("V151_QUEUE_FIX ")]
        hfix = [line for line in lines if line.startswith("V151_HOST_QUEUE_FIX ")]
        if not qfix or not hfix:
            return False
        if qfix != ["V151_QUEUE_FIX rank=0 long_chunk=512 vision_cutin=1"]:
            raise RuntimeError("Head loaded a different v1.5.1 queue profile.")
        if hfix != ["V151_HOST_QUEUE_FIX queue_pace=1 vision_cutin=1"]:
            raise RuntimeError("Head loaded a different v1.5.1 host queue profile.")
    compact = f"V15_X3LD_COMPACT_TILES rank={rank} max_r=64 ready"
    if compact not in lines:
        if "V15_X3LD_COMPACT_TILES rank=" in logs:
            raise RuntimeError(f"Rank {rank} loaded a different compact tile profile.")
        return False
    verify_profile(rank, data, lines, overlay, poll=poll)
    if rank == 1:
        return True
    # Do not follow redirects or honor HTTP proxy settings for the loopback-only head.
    conn = http.client.HTTPConnection("127.0.0.1", API_PORT, timeout=4)
    try:
        conn.request("GET", "/health")
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Head returned HTTP {response.status} from /health.")
        status = json.loads(response.read(1 << 20))
    except (ConnectionRefusedError, ConnectionResetError, TimeoutError, http.client.RemoteDisconnected):
        return False
    finally:
        conn.close()
    if (status["status"] != "ok" or status["model"] != "BeastLlama-dsv41-1214"
            or status["pool_tokens"] != 1050624 or status["max_batch_size"] != 8
            or not isinstance(status["warming"], bool)):
        raise RuntimeError("Unexpected model or configuration on the head.")
    return not status["warming"]


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("action", choices=("probe", "check", "start", "poll", "health", "stop"))
    cli.add_argument("rank", type=int, choices=(0, 1))
    cli.add_argument("master", type=ipaddress.IPv4Address)
    cli.add_argument("--overlay", nargs=3, metavar=("SHA256", "ENTRIES", "PAYLOAD_BYTES"))
    args = cli.parse_args()
    rank, master = args.rank, str(args.master)
    name = f"{SERVICE}-rank{rank}"
    tags = labels(rank, master)
    if args.action in ("check", "start", "poll", "health"):
        tags["io.beastllama.overlay"] = args.overlay[0] if args.overlay else "standard"
    data = owned(name, tags)
    if args.action == "stop":
        if data:
            if "io.beastllama.run" in tags:
                rollback_summary(rank, data)
            if data["State"]["Running"]:
                run("docker", "stop", "--time", "30", data["Id"])
            run("docker", "rm", data["Id"])
        print(f"Rank {rank} stopped.")
    elif args.action in ("poll", "health"):
        if not data:
            raise RuntimeError(f"{name} is absent.")
        if not ready(rank, data, args.overlay, poll=args.action == "poll"):
            print(f"Rank {rank} warming.")
            return 1
        if args.action == "health":
            print(f"Rank {rank} ready. Overlay profile {tags['io.beastllama.overlay']}.")
    else:
        if data:
            raise RuntimeError(f"{name} already exists. Check its status before restarting.")
        guard()
        network = fabric(rank, master)
        if args.action == "probe":
            print(f"Rank {rank} available on {network[0]} with {network[1]} and GID {network[2]}.")
        else:
            invoke(rank, master, name, tags, network, args.action == "check", args.overlay)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError,
            subprocess.TimeoutExpired, http.client.HTTPException) as exc:
        print(f"BeastLlama rank check failed. {exc}", file=sys.stderr)
        sys.exit(2)
