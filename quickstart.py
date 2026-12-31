#!/usr/bin/env python3
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# SPDX-License-Identifier: Apache-2.0
"""Prepare and start the two-Spark v1.9.1 release from rank 0."""
import argparse
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request


ROOT = Path.home() / "beastllama-1214-v1.5"
MARKER = ".beastllama-v1.5"
ENGINE_ARCHIVE = "beastllama-1214-linux-arm64-v1.9.1.tar.gz"
SOURCE = Path(__file__).resolve().parent
IMAGE = "nvcr.io/nvidia/pytorch@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3"
REPO = "DeepSeek-V4.1-Flash-1214-BeastLlama"
ASSETS = f"https://github.com/random-llama/{REPO}/releases/download/v1.9.1/"
UNLOCKED_ASSETS = f"https://github.com/random-llama/{REPO}/releases/download/v1.5/"
RUNTIME_ASSETS = f"https://github.com/random-llama/{REPO}/releases/download/v1.0/"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
       "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3"]
SCRIPTS = ("serve/node.py", "serve/rank.sh", "serve/v15.env")
SUMS = {
    "model/SHA256SUMS": "47270ab992da93d3127f9096e42222a40ad583ad75d2a0905345629c97617bdd",
    "model/ENGRAM.sha256": "eae1b64422b06b0a5ab12ba2ddc03b6461914cf6c807120ba5782ecae3d2010c",
}
RANKS = {
    "ranks/rank0of2-super-v2-stageb.bin": "15c922a8252c0e7b8f035415be10854e27c44ed96ac617216674d44f21675e01",
    "stage/ranks/rank1of2-super-v2-stageb.bin": "9de93b5f9ede5d0fdcea19754c352936c90ffdaf58a7fd9843c6f5a5fa18b49f",
}
WORKER_RANK = "ranks/rank1of2-super-v2-stageb.bin"
STAGED_RANK = "stage/" + WORKER_RANK
WORKER_RANK_BYTES = 107756876241  # prepare/pack.py RANK_FILES[1]
SIDECARS = {
    "runtime/kit/token_map.json": "14ecfde65869e94ffe60a4fdd4a5fb4e60c83364156e93cda51473de33d1151f",
    "runtime/kit/engram.json": "abb65451c9a62f232b0ebf7208a158c8f6c413837714e4826b3bcdb88a15f451",
    "runtime/kit/vision/gate_bias_vl.safetensors": "8dbcf9ebb2bdeb14d522e7ad1bf79178cfd421d7e6a7203e5b0fe5298b4313c1",
}


def say(message):
    print(message, flush=True)


def run(argv, **options):
    try:
        subprocess.run(argv, check=True, **options)
    except subprocess.CalledProcessError as exc:
        # Keep large inventories out of errors. The tool's stderr remains visible.
        hint = {
            "ssh": "Check batch SSH access and the verified host key for the worker.",
            "hf": "Check access to the pinned Hugging Face revision, then rerun to resume.",
            "rsync": "Check worker space and SSH connectivity, then rerun to resume.",
        }.get(Path(argv[0]).name, "See the command output above.")
        raise RuntimeError(f"{argv[0]} failed (exit {exc.returncode}). {hint}") from None


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def unlocked_files(directory=None):
    """Only a release-pinned pair may be staged. The user folder supplies bytes, never policy."""
    pin = SOURCE / "runtime/unlocked.json"
    if not pin.is_file() or pin.resolve() != pin:
        raise ValueError("This checkout lacks a trusted runtime/unlocked.json. No model started.")
    return checked_pair(directory or SOURCE / "unlocked", json.loads(pin.read_text(encoding="utf-8")),
                        fetch=directory is None)


def base_digest(rank):
    return RANKS[("stage/" if rank else "") + f"ranks/rank{rank}of2-super-v2-stageb.bin"]


def checked_pair(directory, document, *, fetch=False):
    if not isinstance(document, dict) or not isinstance(document.get("profile"), str):
        raise ValueError("Invalid Unlocked manifest.")
    profile, ranks = document["profile"], document.get("ranks")
    if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", profile)
            or not isinstance(ranks, list) or len(ranks) != 2):
        raise ValueError("Expected one complete Unlocked pair.")
    files = []
    for rank, row in enumerate(ranks):
        if (not isinstance(row, dict) or row.get("base_sha256") != base_digest(rank)
                or not isinstance(row.get("sha256"), str) or not re.fullmatch("[a-f0-9]{64}", row["sha256"])
                or any(type(row.get(k)) is not int or row[k] <= 0 for k in ("entries", "payload_bytes"))):
            raise ValueError(f"Invalid Unlocked pin for rank {rank}.")
        path = directory.absolute() / f"rank{rank}of2-{profile}.ovl"
        if path.is_symlink() or path.resolve() != path or not (path.is_file() or fetch and not path.exists()):
            raise ValueError(f"Expected a regular, unlinked Unlocked file at {path}.")
        if path.is_file():
            before = fingerprint(path)
            if sha256(path) != row["sha256"] or fingerprint(path) != before:
                raise ValueError(f"Unlocked rank {rank} failed its checksum or changed during verification.")
        files.append((path, row))
    if ranks[0]["sha256"] == ranks[1]["sha256"]:
        raise ValueError("Expected distinct rank files.")
    return files


def stage_unlocked(overlays, worker_files, *, fetch=False):
    # Keep both deltas separate from the shared base. Send only rank 1 to the peer.
    for rank, (src, row) in enumerate(overlays):
        name = f"unlocked/{row['sha256']}.ovl"
        relative = "stage/" + name if rank else name
        dest = ROOT / relative
        if dest.is_symlink() or dest.resolve() != dest:
            raise ValueError(f"Refusing linked overlay destination {dest}.")
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True, parents=True)
            if src.is_symlink() or src.resolve() != src:
                raise ValueError("Unlocked source changed before staging.")
            if not src.exists() and fetch:
                say(f"Downloading Unlocked rank {rank} from the v1.5 release ...")
                stream = urllib.request.urlopen(UNLOCKED_ASSETS + src.name, timeout=120)
            else:
                stream = src.open("rb")
            with stream as data, tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
                digest = hashlib.sha256()
                for block in iter(lambda: data.read(8 << 20), b""):
                    digest.update(block)
                    tmp.write(block)
                    # Allow aligned TFDSRK01 payloads, a bounded index and the footer.
                    if tmp.tell() > row["payload_bytes"] + 255 * row["entries"] + (128 << 20) + 16:
                        raise ValueError(f"Unexpected Unlocked rank {rank} size.")
                if digest.hexdigest() != row["sha256"]:
                    raise ValueError(f"Unlocked rank {rank} failed its release checksum.")
                tmp.flush()
                os.link(tmp.name, dest)
        verify({relative: row["sha256"]})
        if rank:
            worker_files[name] = row["sha256"]


def inventory(path, prefix=""):
    files = {}
    for line in path.read_text().splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  ([A-Za-z0-9_./-]+)", line)
        if not match or match[2].startswith("/") or ".." in match[2].split("/"):
            raise ValueError(f"Invalid checksum entry in {path}")
        files[prefix + match[2]] = match[1]
    if not files:
        raise ValueError(f"Empty inventory {path}")
    return files


def fingerprint(path):
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def verify(files):
    """Reuse a digest only if both the expected hash and the file identity match."""
    receipt = ROOT / ".verified.json"
    cache = json.loads(receipt.read_text()) if receipt.exists() else {}
    changed = False

    def save():
        with tempfile.NamedTemporaryFile("w", dir=ROOT, delete=False) as tmp:
            json.dump(cache, tmp)
        os.replace(tmp.name, receipt)

    for name, expected in files.items():
        path = ROOT / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing regular file {path}")
        before = fingerprint(path)
        if cache.get(name) == [expected, before]:
            continue
        if before[2] > 1_000_000_000:
            say(f"Checking SHA-256 of {name} ...")
        if sha256(path) != expected or fingerprint(path) != before:
            raise ValueError(f"Hash mismatch or file changed: {path}. Move it aside and retry.")
        cache[name] = [expected, before]
        changed = True
        if before[2] > 1_000_000_000:
            save()
            changed = False
    if changed:
        save()


def v13_root(rank, identity):
    previous = ROOT.with_name("beastllama-1214-v1.3")
    marker = previous / ".beastllama-v1.3"
    if (not marker.is_file() or marker.is_symlink() or marker.resolve() != marker
            or marker.read_text() != f"{rank} {identity}"):
        raise ValueError(f"Rank {rank}: --reuse-v13 requires the same verified v1.3 pair.")
    return previous


def v13_files(identity):
    # Trust only the release-pinned inventories. No old executable, script or .verified.json is imported.
    previous = v13_root(0, identity)
    for name, expected in SUMS.items():
        path = previous / name
        if not path.is_file() or path.resolve() != path or sha256(path) != expected:
            raise ValueError(f"Cannot verify v1.3 inventory {name}.")
    model = inventory(previous / "model/SHA256SUMS", "model/")
    engram = inventory(previous / "model/ENGRAM.sha256", "engram/")
    head = {**SUMS, **model, **engram, **RANKS}
    # The head's transfer copy can be discarded once the worker has its own rank.
    if not (previous / STAGED_RANK).exists() and not (ROOT / STAGED_RANK).exists():
        del head[STAGED_RANK]
    for name, expected in inventory(SOURCE / "runtime/archive.sha256").items():
        if (previous / name).is_file():
            head[name] = expected
    worker = {k: v for k, v in model.items() if k == "model/config.json" or k.startswith("model/p16/")}
    worker.update(engram)
    worker.update({k.removeprefix("stage/"): v for k, v in RANKS.items() if k.startswith("stage/")})
    return head, worker


def reuse_v13(rank, identity, files, *, apply=False):
    previous = v13_root(rank, identity)
    target_device = (ROOT if ROOT.exists() else ROOT.parent).stat().st_dev
    linked, reusable = [], 0
    try:
        for name in files:
            src, dest = previous / name, ROOT / name
            if dest.is_symlink() or dest.resolve() != dest:
                raise ValueError(f"Unsafe v1.5 destination {dest}.")
            if dest.exists():
                continue  # Never replace a user's file. Verify the existing bytes below.
            if (not src.is_file() or src.is_symlink() or src.resolve() != src
                    or src.stat().st_dev != target_device):
                raise ValueError(f"Cannot reuse v1.3 file {src}. Use a complete same-filesystem cache.")
            reusable += src.stat().st_size
            if apply:
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(src, dest)
                linked.append((src, dest))
        if apply:
            verify(files)
    except BaseException:
        for src, dest in linked:
            if dest.is_file() and not dest.is_symlink() and dest.samefile(src):
                dest.unlink()
        raise
    return reusable


def host(action, rank, identity, files=None, *, worker_only=False):
    """Run on each host. Only create a fresh directory or reuse our own marked one."""
    marker = ROOT / MARKER
    owner = f"{rank} {identity}"
    if ROOT.is_symlink() or marker.is_symlink():
        raise ValueError(f"Refusing linked workspace {ROOT}")
    if ROOT.exists() and any(ROOT.iterdir()) and (not marker.is_file() or marker.read_text() != owner):
        raise ValueError(f"Rank {rank}: {ROOT} belongs to another setup. Move it aside first.")
    if action == "has-rank":
        print(json.dumps((ROOT / WORKER_RANK).is_file()))
        return
    if action in ("paired", "reuse"):
        if not marker.is_file() or marker.read_text() != owner:
            raise ValueError(f"Rank {rank}: no matching deployment in {ROOT}. Check the worker address.")
        if action == "reuse":
            reuse_v13(rank, identity, files, apply=True)
        return
    if action == "verify":
        verify(files)
        return
    if platform.system() != "Linux" or platform.machine() != "aarch64" or sys.version_info < (3, 10):
        raise ValueError("Use Linux aarch64 with Python 3.10+ on both Sparks.")
    for program in ("docker", "rsync", "ip", "ss", "nvidia-smi"):
        if not shutil.which(program):
            raise ValueError(f"Rank {rank} needs {program} on PATH.")
    used = reuse_v13(rank, identity, files) if files else 0
    if worker_only:
        used += WORKER_RANK_BYTES
    for path in ROOT.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Refusing non-regular workspace entry {path}")
        if path.is_file() and not path.name.endswith(".part") and path.relative_to(ROOT).parts[0] in (
                "model", "engram", "ranks", "stage", ".downloads"):
            used += path.stat().st_blocks * 512
    expected_rank = f"rank{rank}of2-super-v2-stageb.bin"
    for cache in (ROOT / "ranks").glob("*.bin"):
        if cache.name != expected_rank:
            raise ValueError(f"Unexpected rank cache {cache}. Move it aside before continuing.")
    have_image = subprocess.run(["docker", "image", "inspect", IMAGE],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    free = shutil.disk_usage(ROOT if ROOT.exists() else ROOT.parent).free
    needed = max(0, (640, 320)[rank] * 10**9 - used) + (0 if have_image else 40 * 10**9)
    say(f"Rank {rank}: {free / 1e9:.1f} GB free, {needed / 1e9:.1f} GB required including image reserve.")
    if free < needed:
        raise ValueError(f"Free another {(needed - free) / 1e9:.1f} GB on rank {rank} and retry.")
    if action == "init":
        ROOT.mkdir(mode=0o700, exist_ok=True)
        if not marker.exists():
            with marker.open("x") as stream:
                stream.write(owner)
        if not have_image:
            run(["docker", "pull", IMAGE])


def asset(pin, directory):
    [(name, expected)] = inventory(SOURCE / "runtime" / pin).items()
    archive = ROOT / name
    if not archive.exists():
        say(f"Downloading {name} ...")
        with tempfile.NamedTemporaryFile(dir=ROOT) as out:
            base_url = RUNTIME_ASSETS if pin == "archive.sha256" else ASSETS
            with urllib.request.urlopen(base_url + name, timeout=120) as response:
                shutil.copyfileobj(response, out, 8 << 20)
            out.flush()
            os.link(out.name, archive)
    verify({name: expected})
    if directory == "build":
        # Read the binary inventory from the authenticated archive even on resume.
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                if member.name == "build/release.sha256" and member.isfile():
                    binary_pin = hashlib.sha256(tar.extractfile(member).read()).hexdigest()
                    break
            else:
                raise ValueError(f"Missing binary inventory in {archive}")
    target = ROOT / directory
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, tarfile.open(archive, "r|gz") as tar:
            # The runtime archive is rooted at kit/, the executable archive at build/.
            base = Path(tmp) / "runtime" if directory == "runtime" else Path(tmp)
            for member in tar:
                if not member.isfile() or member.name.startswith("/") or ".." in member.name.split("/"):
                    raise ValueError(f"Unexpected archive entry {member.name}")
                path = base / member.name
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, path.open("xb") as dest:
                    shutil.copyfileobj(src, dest, 8 << 20)
                path.chmod(member.mode & 0o755)
            (Path(tmp) / directory).rename(target)
    if directory == "build":
        verify({"build/release.sha256": binary_pin})
    else:
        verify({"runtime/runtime/kit.sha256": sha256(SOURCE / "runtime/kit.sha256")})


def hf_download(repo, revision, names, staging):
    """Fetch public weights using the head's CLI or the already pulled CPU-only image."""
    args = ["download", repo, *names, "--revision", revision, "--local-dir"]
    env = os.environ.copy()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "HUGGINGFACEHUB_API_TOKEN"):
        env.pop(key, None)
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    hf = shutil.which("hf") or shutil.which(str(Path.home() / ".local/bin/hf"))
    if hf:
        run([hf, *args, str(staging)], env=env)
        return
    staging.mkdir(parents=True, exist_ok=True)
    say("Using the Hugging Face CLI in the pinned image.")
    run(["docker", "run", "--rm", "--pull=never", "--user", f"{os.getuid()}:{os.getgid()}",
         "-e", "NVIDIA_VISIBLE_DEVICES=void", "-e", "CUDA_VISIBLE_DEVICES=-1",
         "-e", "HOME=/tmp", "-e", "HF_HOME=/tmp/hf", "-e", "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
         "--mount", f"type=bind,src={staging},dst=/download", "--workdir", "/download",
         "--entrypoint", "/usr/local/bin/hf", IMAGE, *args, "/download"], env=env)


def download(files, repo=f"randomllama/{REPO}", revision="v1.0"):
    missing = [name for name in files if not (ROOT / name).exists()]
    if missing:
        group = missing[0].split("/")[0]
        staging = ROOT / ".downloads" / group
        names = [name.split("/", 1)[1] for name in missing]
        hf_download(repo, revision, names, staging)
        for relative, name in zip(names, missing):
            source, dest = staging / relative, ROOT / name
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"Expected a regular download at {source}")
            dest.parent.mkdir(exist_ok=True, parents=True)
            os.link(source, dest)
            source.unlink()
    verify(files)


def prepare(*, worker_only=False):
    asset("archive.sha256", "runtime")
    asset("linux-arm64.sha256", "build")
    common = inventory(ROOT / "runtime/runtime/kit.sha256", "runtime/")
    common.update(inventory(ROOT / "build/release.sha256", "build/"))
    for name in SCRIPTS:
        src, dest = SOURCE / name, ROOT / name
        common[name] = sha256(src)
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True)
            with dest.open("xb") as out:
                out.write(src.read_bytes())
    verify(common)
    download(SUMS)
    model = inventory(ROOT / "model/SHA256SUMS", "model/")
    download(model)
    engram = inventory(ROOT / "model/ENGRAM.sha256", "engram/")
    download(engram, "deepseek-ai/DeepSeek-V4.1-Flash-1214", "8108c1f477ea07125394e8be834696f6f9b13cfe")
    common.update(engram)
    common.update({k: v for k, v in model.items() if k == "model/config.json" or k.startswith("model/p16/")})

    def cpu(script, *args):
        run(["docker", "run", "--rm", "--pull=never", "--network=none",
             "-e", "NVIDIA_VISIBLE_DEVICES=void", "-e", "CUDA_VISIBLE_DEVICES=-1",
             "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{SOURCE / 'prepare'}:/prepare:ro",
             "-v", f"{ROOT}:/work", "-w", "/work", "--entrypoint", "python3", IMAGE,
             "-B", f"/prepare/{script}", "--model-dir", "model", *args])

    if any(not (ROOT / name).exists() for name in SIDECARS):
        cpu("sidecars.py", "--kit-dir", "runtime/kit")
    verify(SIDECARS)
    common.update(SIDECARS)
    for rank, name in enumerate(RANKS):
        if worker_only and name == STAGED_RANK:
            continue
        if not (ROOT / name).exists():
            say(f"Packing rank {rank} on the CPU ...")
            cpu("pack.py", "--rank", str(rank), "--out", name)
    verify({k: v for k, v in RANKS.items() if not worker_only or k != STAGED_RANK})
    common.update({k.removeprefix("stage/"): v for k, v in RANKS.items() if k.startswith("stage/")})
    return common


def address(value):
    ip = ipaddress.IPv4Address(value)
    if not any(ip in ipaddress.ip_network(cidr) for cidr in
               ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16")):
        raise ValueError("Use a private or link-local fabric IPv4 address.")
    return str(ip)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("worker", metavar="user@WORKER_FABRIC_IPV4")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check both hosts without downloading or starting.")
    mode.add_argument("--stop", action="store_true", help="Stop this pair, keeping all prepared files.")
    channel = parser.add_mutually_exclusive_group()
    channel.add_argument("--unlocked", action="store_true",
                         help="Use Unlocked and download any missing pinned overlays.")
    channel.add_argument("--unlocked-dir", type=Path, metavar="DIR",
                         help="Use Unlocked with the two local overlays in DIR. Never fetch overlays.")
    parser.add_argument("--reuse-v13", action="store_true",
                        help="Hard-link and verify the same pair's v1.3 weights and rank caches once.")
    args = parser.parse_args()
    unlocked = args.unlocked or args.unlocked_dir is not None
    if args.stop and (unlocked or args.reuse_v13):
        parser.error("Use --stop alone for the current pair, then start the desired configuration.")
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9.-]*@[0-9.]+", args.worker):
        parser.error("Use an SSH login and a literal fabric IPv4 address, e.g. spark@192.168.100.2")
    peer = address(args.worker.split("@")[1])
    overlays = unlocked_files(args.unlocked_dir) if unlocked else []
    profile = "Unlocked" if overlays else "Standard"
    if args.stop:
        # A down fabric may have no route. Recover the exact master used in the Docker labels.
        marker = ROOT / MARKER
        if ROOT.is_symlink() or marker.is_symlink() or not marker.is_file():
            raise ValueError(f"Missing trusted deployment marker at {marker}.")
        rank, saved_master, worker = marker.read_text().split()
        if rank != "0" or worker != args.worker:
            raise ValueError("Use the same head and SSH destination used to start this pair.")
        master = address(saved_master)
    else:
        route = subprocess.check_output(["ip", "-4", "route", "get", peer], text=True).split()
        if "src" not in route or "local" in route:
            raise ValueError("Expected a route to a different Spark with a source address.")
        master = address(route[route.index("src") + 1])
    if master == peer:
        raise ValueError("Head and worker addresses must differ.")
    identity = f"{master} {args.worker}"
    say(f"Head {master}, worker {args.worker}.")

    def remote(action, files=None):
        # Run the same standard-library checks over stdin, without installing an agent.
        cmd = ["python3", "-IB", "-", json.dumps([action, 1, identity, files], separators=(",", ":"))]
        command = [*SSH, args.worker, shlex.join(cmd)]
        if action == "has-rank":
            return json.loads(subprocess.check_output(command, input=Path(__file__).read_bytes())) is True
        run(command, input=Path(__file__).read_bytes())

    def node(action, rank, token=None):
        cmd = ["env", "-u", "BEAST_RUN_ID"]
        if token:
            cmd.append("BEAST_RUN_ID=" + token)
        stdin = (SOURCE / "serve/node.py").read_bytes() if action in ("probe", "stop") else None
        cmd.extend(["python3", "-IB", "-" if stdin else "serve/node.py", action, str(rank), master])
        if overlays and action in ("check", "start", "poll", "health"):
            row = overlays[rank][1]
            cmd.extend(["--overlay", row["sha256"], str(row["entries"]), str(row["payload_bytes"])])
        cwd = None if action == "probe" else ROOT
        if rank:
            prefix = f'cd "$HOME/{ROOT.name}" && ' if cwd else ""
            cmd = [*SSH, args.worker, prefix + shlex.join(cmd)]
            cwd = None
        result = subprocess.run(cmd, cwd=cwd, input=stdin)
        if result.returncode and not (action in ("poll", "health") and result.returncode == 1):
            raise RuntimeError(f"Rank {rank} {action} failed (exit {result.returncode}).")
        return result.returncode == 0

    def stop(ranks, token=None):
        errors = []
        for rank in ranks:
            try:
                if rank == 1 and token is None:
                    remote("paired")
                node("stop", rank, token)
            except (OSError, RuntimeError) as exc:
                errors.append(f"Could not confirm rank {rank} stopped. {exc}")
        if errors:
            raise RuntimeError(" ".join(errors) + " Verify both hosts and retry --stop.")

    if args.stop:
        host("paired", 0, identity)
        stop([0, 1])
        return
    if not shutil.which("ssh"):
        raise ValueError("Rank 0 needs the OpenSSH client on PATH.")
    for name in (*SCRIPTS, "runtime/archive.sha256", "runtime/linux-arm64.sha256", "runtime/kit.sha256",
                 "prepare/pack.py", "prepare/sidecars.py", "prepare/token_map.json", "prepare/engram.json"):
        if not (SOURCE / name).is_file():
            raise ValueError(f"Missing {name}. Use the complete v1.5.1 release checkout.")
    if list(inventory(SOURCE / "runtime/linux-arm64.sha256")) != [ENGINE_ARCHIVE]:
        raise ValueError("Expected the pinned v1.5.1 engine archive. Check the release checkout.")
    head_cache, worker_cache = v13_files(identity) if args.reuse_v13 else (None, None)
    worker_only = (STAGED_RANK not in head_cache if args.reuse_v13 else
                   (ROOT / "ranks").is_dir() and not (ROOT / STAGED_RANK).exists() and remote("has-rank"))
    host("check", 0, identity, head_cache, worker_only=worker_only)
    remote("check", worker_cache)
    for rank in (0, 1):
        node("probe", rank)
    if args.check:
        say(f"{profile} host checks passed. Rerun with the same options except --check to start.")
        return
    import fcntl
    host("init", 0, identity, head_cache, worker_only=worker_only)
    with (ROOT / MARKER).open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another quickstart is already running on this head.") from None
        remote("init", worker_cache)
        files = {}
        stage_unlocked(overlays, files, fetch=args.unlocked)
        if args.reuse_v13:
            say("Reusing and verifying v1.3 weights and ranks on both hosts ...")
            host("reuse", 0, identity, head_cache)
            remote("reuse", worker_cache)
        files.update(prepare(worker_only=worker_only))
        # Downloads and CPU packing can take hours. Recheck the destination before writing.
        remote("check")
        say("Sending only worker files and verifying them on rank 1 ...")
        # Skip only the transfer. The full inventory, including rank 1, must still pass remote verification.
        paths = ["stage/./" + name if name.startswith(("ranks/", "unlocked/")) else name for name in files
                 if not worker_only or name != WORKER_RANK]
        run(["rsync", "-R", "--no-implied-dirs", "--ignore-existing", "--partial-dir=.rsync-partial",
             "--info=progress2", "-e", shlex.join(SSH), "--", *paths, f"{args.worker}:{ROOT.name}/"], cwd=ROOT)
        remote("verify", files)
        for rank in (0, 1):
            node("check", rank)
        token = secrets.token_hex(16)
        attempted = []
        try:
            for rank in (1, 0):
                attempted.insert(0, rank)
                node("start", rank, token)
            say("Waiting for both ranks and the loopback API ...")
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                # Poll both processes even during warmup. Hash the mounted files only at final readiness.
                warm = not overlays or all([node("poll", rank, token) for rank in (0, 1)])
                if warm and all([node("health", rank, token) for rank in (0, 1)]):
                    say(f"BeastLlama-dsv41-1214-v1.5.1 {profile} ready at http://127.0.0.1:8899/v1")
                    say("API model ID: BeastLlama-dsv41-1214")
                    return
                time.sleep(5)
            raise RuntimeError("Readiness timed out after 20 minutes.")
        except BaseException:
            stop(attempted, token)
            raise


if __name__ == "__main__":
    try:
        if __file__ == "<stdin>":
            host(*json.loads(sys.argv[1]))
        else:
            main()
    except KeyboardInterrupt:
        sys.exit("Interrupted. Rerun the same command to resume.")
    except (OSError, ValueError, RuntimeError, tarfile.TarError, subprocess.CalledProcessError) as error:
        sys.exit(f"Quickstart stopped: {error}")
