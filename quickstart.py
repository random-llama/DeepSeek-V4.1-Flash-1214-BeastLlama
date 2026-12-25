#!/usr/bin/env python3
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# SPDX-License-Identifier: Apache-2.0
"""Prepare and start the two-Spark v1.2.1 release from rank 0."""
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


ROOT = Path.home() / "beastllama-1214-v1.2.1"
SOURCE = Path(__file__).resolve().parent
IMAGE = "nvcr.io/nvidia/pytorch@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3"
REPO = "DeepSeek-V4.1-Flash-1214-BeastLlama"
ASSETS = f"https://github.com/random-llama/{REPO}/releases/download/v1.2.1/"
RUNTIME_ASSETS = f"https://github.com/random-llama/{REPO}/releases/download/v1.0/"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
       "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3"]
SCRIPTS = ("serve/node.py", "serve/rank.sh", "serve/v12.env")
SUMS = {
    "model/SHA256SUMS": "47270ab992da93d3127f9096e42222a40ad583ad75d2a0905345629c97617bdd",
    "model/ENGRAM.sha256": "eae1b64422b06b0a5ab12ba2ddc03b6461914cf6c807120ba5782ecae3d2010c",
}
RANKS = {
    "ranks/rank0of2-super-v2-stageb.bin": "15c922a8252c0e7b8f035415be10854e27c44ed96ac617216674d44f21675e01",
    "stage/ranks/rank1of2-super-v2-stageb.bin": "9de93b5f9ede5d0fdcea19754c352936c90ffdaf58a7fd9843c6f5a5fa18b49f",
}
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


def host(action, rank, identity, files=None):
    """Run on each host. Only create a fresh directory or reuse our own marked one."""
    marker = ROOT / ".beastllama-v1.2.1"
    owner = f"{rank} {identity}"
    if ROOT.is_symlink() or marker.is_symlink():
        raise ValueError(f"Refusing linked workspace {ROOT}")
    if ROOT.exists() and any(ROOT.iterdir()) and (not marker.is_file() or marker.read_text() != owner):
        raise ValueError(f"Rank {rank}: {ROOT} belongs to another setup. Move it aside first.")
    if action == "paired":
        if not marker.is_file() or marker.read_text() != owner:
            raise ValueError(f"Rank {rank}: no matching deployment in {ROOT}. Check the worker address.")
        return
    if action == "verify":
        verify(files)
        return
    if platform.system() != "Linux" or platform.machine() != "aarch64" or sys.version_info < (3, 10):
        raise ValueError("Use Linux aarch64 with Python 3.10+ on both Sparks.")
    for program in ("docker", "rsync", "ip", "ss", "nvidia-smi"):
        if not shutil.which(program):
            raise ValueError(f"Rank {rank} needs {program} on PATH.")
    used = 0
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


def prepare():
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
        if not (ROOT / name).exists():
            say(f"Packing rank {rank} on the CPU ...")
            cpu("pack.py", "--rank", str(rank), "--out", name)
    verify(RANKS)
    common.update({k.removeprefix("stage/"): v for k, v in RANKS.items() if k.startswith("stage/")})
    return common


def address(value):
    ip = ipaddress.IPv4Address(value)
    if not any(ip in ipaddress.ip_network(cidr) for cidr in
               ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16")):
        raise ValueError("Use a private or link-local fabric IPv4 address.")
    return str(ip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", metavar="user@WORKER_FABRIC_IPV4")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check both hosts without downloading or starting.")
    mode.add_argument("--stop", action="store_true", help="Stop this pair, keeping all prepared files.")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9.-]*@[0-9.]+", args.worker):
        parser.error("Use an SSH login and a literal fabric IPv4 address, e.g. spark@192.168.100.2")
    peer = address(args.worker.split("@")[1])
    if args.stop:
        # A down fabric may have no route. Recover the exact master used in the Docker labels.
        marker = ROOT / ".beastllama-v1.2.1"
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
        run([*SSH, args.worker, shlex.join(cmd)], input=Path(__file__).read_bytes())

    def node(action, rank, token=None):
        cmd = ["env", "-u", "BEAST_RUN_ID"]
        if token:
            cmd.append("BEAST_RUN_ID=" + token)
        stdin = (SOURCE / "serve/node.py").read_bytes() if action in ("probe", "stop") else None
        cmd.extend(["python3", "-IB", "-" if stdin else "serve/node.py", action, str(rank), master])
        cwd = None if action == "probe" else ROOT
        if rank:
            prefix = f'cd "$HOME/{ROOT.name}" && ' if cwd else ""
            cmd = [*SSH, args.worker, prefix + shlex.join(cmd)]
            cwd = None
        result = subprocess.run(cmd, cwd=cwd, input=stdin)
        if result.returncode and not (action == "health" and result.returncode == 1):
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
            raise ValueError(f"Missing {name}. Use the complete v1.2.1 release checkout.")
    host("check", 0, identity)
    remote("check")
    for rank in (0, 1):
        node("probe", rank)
    if args.check:
        say("Host checks passed. Run without --check to download, prepare and start the pair.")
        return
    import fcntl
    host("init", 0, identity)
    with (ROOT / ".beastllama-v1.2.1").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another quickstart is already running on this head.") from None
        remote("init")
        files = prepare()
        # Downloads and CPU packing can take hours. Recheck the destination before writing.
        remote("check")
        say("Sending only worker files and verifying them on rank 1 ...")
        paths = ["stage/./" + name if name.startswith("ranks/") else name for name in files]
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
                if all([node("health", rank, token) for rank in (0, 1)]):
                    say("BeastLlama-dsv41-1214-v1.2.1 ready at http://127.0.0.1:8899/v1")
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
