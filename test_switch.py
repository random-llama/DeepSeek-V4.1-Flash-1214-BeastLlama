# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Random Llama Software, LLC
"""Offline, synthetic checks. No GPU, network, SSH or Docker calls."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import quickstart as q
from serve import node


MASTER = "10.0.0.1"
WORKER = "test@10.0.0.2"
HEAD_MODE = "V14_FAIR_SHORT_C8 mode=2"
V151_QUEUE = "V151_QUEUE_FIX rank=0 long_chunk=512 vision_cutin=1"
V151_HOST = "V151_HOST_QUEUE_FIX queue_pace=1 vision_cutin=1"
COMPACT_MARK = "V15_X3LD_COMPACT_TILES rank={rank} max_r=64 ready"
WORKER_LOAD = ('{"rank": 1, "loaded_s": 64.1, "pool": 1050624, "drafts": true, '
               '"arena_used": 6833899084, "arena_reserved": 6836587776}')


class Switch(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(directory.cleanup)
        tmp = Path(directory.name)
        stack = ExitStack()
        self.stack = stack
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(q, "ROOT", tmp / q.ROOT.name))
        stack.enter_context(patch.object(q, "SOURCE", tmp / "checkout"))
        stack.enter_context(patch.object(node, "ROOT", q.ROOT))
        self.fetch = stack.enter_context(patch.object(q.urllib.request, "urlopen",
                                                     side_effect=AssertionError("unexpected fetch")))
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))
        q.ROOT.mkdir()
        self.pair = tmp / "space ;$(untrusted)"
        self.pair.mkdir()
        self.paths, self.files, self.rows = [], [], []
        for rank in (0, 1):
            path = self.pair / f"rank{rank}of2-fixture.ovl"
            index = [[f"key{rank}", "int16", [1], 0, 2]]
            value = bytes([rank, 1]) + json.dumps(index).encode() + struct.pack("<Q8s", 2, b"TFDSRK01")
            path.write_bytes(value)
            self.paths.append(path)
            self.files.append(value)
            self.rows.append({"sha256": hashlib.sha256(value).hexdigest(), "entries": 1,
                              "payload_bytes": 2, "base_sha256": q.base_digest(rank)})
        self.pin = q.SOURCE / "runtime/unlocked.json"
        self.pin.parent.mkdir(parents=True)
        self.write_pin()

    def write_pin(self, profile="fixture", rows=None):
        self.pin.write_text(json.dumps({"profile": profile, "ranks": self.rows if rows is None else rows}))

    def spec(self, rank):
        return [self.rows[rank]["sha256"], "1", "2"]

    def stage(self):
        files = {}
        q.stage_unlocked(q.unlocked_files(self.pair), files)
        return files

    def test_trusted_manifest_required_even_if_pair_supplies_one(self):
        (self.pair / "unlocked.json").write_bytes(self.pin.read_bytes())
        self.pin.unlink()
        with self.assertRaises(ValueError):
            q.unlocked_files(self.pair)
        for bad in (self.rows[:1], self.rows[::-1], [dict(self.rows[0], entries=True), self.rows[1]],
                    [dict(self.rows[0], sha256="../elsewhere"), self.rows[1]]):
            self.write_pin(rows=bad)
            with self.assertRaises(ValueError):
                q.unlocked_files(self.pair)
        self.write_pin("../escape")
        with self.assertRaises(ValueError):
            q.unlocked_files(self.pair)

    def test_swapped_missing_changed_and_linked_inputs_fail_closed(self):
        pair = q.unlocked_files(self.pair)
        self.paths[0].write_bytes(self.files[1])
        with self.assertRaises(ValueError):
            q.unlocked_files(self.pair)
        with self.assertRaises(ValueError):
            q.stage_unlocked(pair, {})
        self.paths[0].unlink()
        with self.assertRaises(ValueError):
            q.unlocked_files(self.pair)
        try:
            self.paths[0].symlink_to(self.paths[1])
        except OSError:  # Some Windows machines prohibit symlink creation.
            self.paths[0].write_bytes(self.files[0])
            with patch.object(Path, "is_symlink", return_value=True), self.assertRaises(ValueError):
                q.unlocked_files(self.pair)
        else:
            with self.assertRaisesRegex(ValueError, "unlinked"):
                q.unlocked_files(self.pair)

    def test_staging_only_sends_worker_and_reuses_base(self):
        bases = [q.ROOT / name for name in q.RANKS]
        for path in bases:
            path.parent.mkdir(parents=True)
            path.write_bytes(b"base")
        before = [q.fingerprint(p) for p in bases]
        worker = self.stage()
        self.assertEqual(worker, {f"unlocked/{self.spec(1)[0]}.ovl": self.spec(1)[0]})
        cached = node.overlay_file(self.spec(0))
        self.assertEqual(cached.read_bytes(), self.files[0])
        self.assertEqual((q.ROOT / "stage" / next(iter(worker))).read_bytes(), self.files[1])
        self.assertEqual(self.stage(), worker)
        self.assertEqual(before, [q.fingerprint(p) for p in bases])
        cached.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            self.stage()

    def test_docker_only_mounts_requested_rank_read_only(self):
        self.stage()
        for rank in (0, 1):
            root = q.ROOT / "stage" if rank else q.ROOT
            with patch.object(node, "ROOT", root), patch.dict(os.environ, TF_DS_RANK_OVERLAY="ambient"):
                for check in (True, False):
                    for spec in (None, self.spec(rank)):
                        with patch.object(node, "run") as run:
                            node.invoke(rank, MASTER, "service", {}, ("eth0", "d0,d1", "3"), check, spec)
                        argv = run.call_args.args
                        self.assertNotIn("ambient", " ".join(argv))
                        self.assertNotIn(str(self.pair), " ".join(argv))
                        binds = [arg for arg in argv if "unlocked" in arg]
                        expected = [f"type=bind,src={node.overlay_file(spec)},dst={node.OVERLAY_PATH},readonly",
                                    f"TF_DS_RANK_OVERLAY={node.OVERLAY_PATH}"] if spec else []
                        self.assertEqual(binds, expected)
        for bad in (["../file", "1", "2"], [self.spec(0)[0], "1;id", "2"], self.spec(1)):
            with self.assertRaises(ValueError):
                node.overlay_file(bad)

    def test_both_live_receipts_and_stale_channel_rejection(self):
        self.stage()
        for rank in (0, 1):
            root = q.ROOT / "stage" if rank else q.ROOT
            with patch.object(node, "ROOT", root):
                spec = self.spec(rank)
                marker = f"BEAST_RANK_OVERLAY rank={rank} entries=1 bytes=2"
                path = f"TF_DS_RANK_OVERLAY={node.OVERLAY_PATH}"
                mount = {"Destination": node.OVERLAY_PATH, "Type": "bind", "RW": False,
                         "Source": str(node.overlay_file(spec))}
                data = {"Id": "cid", "Config": {"Env": [path]}, "Mounts": [mount],
                        "State": {"Status": "running", "StartedAt": "now"}}
                actual = self.files[rank]
                standard = (b"OTHER=private\0TF_DS_V14_FAIR_SHORT_C8=2\0TF_DS_GRAPHS_PRIME=1\0"
                            b"TF_DS_X3LD_COMPACT_TILES=1\0TF_DS_V15_LONG_CONC_CHUNK=512\0"
                            b"TF_DS_V15_QUEUE_PACE=1\0TF_DS_V15_VISION_CUTIN=1\0"
                            b"TF_DS_GRAPH_CAP=128\0TF_DS_V17_ENGRAM_ALIAS=1\0TF_DS_V17_NVME_DIRECT=1\0"
                            b"TF_DS_V18_ENGINE_CPU=19\0TF_DS_V19_ATTN_CUDA=0\0TF_DS_V19_IDLE_BUNDLE=0\0"
                            b"TF_DS_W3_LINEAR=0\0TF_DS_V17_RB_DECODE=0\0")
                env = standard + path.encode() + b"\0"

                def fake_exec(*args, **kwargs):
                    if args[1] == "logs":
                        self.assertTrue(kwargs["logs"])
                        extra = [HEAD_MODE, V151_QUEUE, V151_HOST] if rank == 0 else [WORKER_LOAD]
                        return "\n".join([marker, *node.startup_markers(rank),
                                          COMPACT_MARK.format(rank=rank), *extra])
                    self.assertEqual(args[:6], ("docker", "exec", "cid", "python3", "-IB", "-c"))
                    def file(name, mode):
                        self.assertIn(name, ("/proc/1/environ", node.OVERLAY_PATH))
                        return io.BytesIO(env if name == "/proc/1/environ" else actual)
                    with patch("builtins.open", file), patch.object(sys, "argv", ["-c", args[-1]]), \
                            redirect_stdout(io.StringIO()) as out:
                        exec(compile(args[-2], "<container-check>", "exec"), {})
                    return out.getvalue().strip()

                with patch.object(node, "run", side_effect=fake_exec) as exec_call:
                    node.verify_profile(rank, data, [marker], spec, poll=True)
                    exec_call.assert_not_called()
                    node.verify_profile(rank, data, [marker], spec)
                    if rank == 1:
                        self.assertTrue(node.ready(1, data, spec))
                    for bad in ([], [marker, marker], [marker + "0"], [marker.replace(f"rank={rank}", "rank=2")]):
                        with self.assertRaises(RuntimeError):
                            node.verify_profile(rank, data, bad, spec)
                    for changed in ({"Mounts": [dict(mount, RW=True)]}, {"Mounts": [dict(mount, Source="elsewhere")]},
                                    {"Config": {"Env": []}}):
                        with self.assertRaises(RuntimeError):
                            node.verify_profile(rank, dict(data, **changed), [marker], spec)
                    actual = self.files[1-rank]
                    with self.assertRaisesRegex(RuntimeError, "checksum"):
                        node.verify_profile(rank, data, [marker], spec)
                    clean = {"Id": "cid", "Config": {"Env": []}, "Mounts": []}
                    with self.assertRaisesRegex(SystemExit, "overlay path"):
                        node.verify_profile(rank, clean, [], None)
                    env = standard
                    with self.assertRaisesRegex(SystemExit, "overlay path"):
                        node.verify_profile(rank, data, [marker], spec)
                    node.verify_profile(rank, clean, [], None)
                    for contaminated, logs in ((clean, [marker]), (data, []), (dict(clean, Mounts=[mount]), [])):
                        with self.assertRaises(RuntimeError):
                            node.verify_profile(rank, contaminated, logs, None)
                    for bad in (b"", standard.replace(b"=2", b"=1"), standard.replace(b"PRIME=1", b"PRIME=0"),
                                standard.replace(b"TILES=1", b"TILES=0"), standard + standard):
                        env = bad
                        with self.assertRaisesRegex(SystemExit, "scheduler or runtime setting"):
                            node.verify_profile(rank, clean, [], None)
                        env += path.encode() + b"\0"
                        with self.assertRaisesRegex(SystemExit, "scheduler or runtime setting"):
                            node.verify_profile(rank, data, [marker], spec)

    def test_stale_container_and_stale_run_not_accepted(self):
        with patch.dict(os.environ, BEAST_RUN_ID="a" * 32):
            tags = node.labels(0, MASTER)
        tags["io.beastllama.overlay"] = "standard"
        for key, stale in (("io.beastllama.overlay", self.spec(0)[0]), ("io.beastllama.run", "b" * 32)):
            data = {"Id": "cid", "Name": "/name",
                    "Config": {"Image": node.IMAGE, "Labels": dict(tags, **{key: stale})}}
            with patch.object(node, "run", side_effect=["cid", json.dumps([data])]), self.assertRaises(RuntimeError):
                node.owned("name", tags)

    def test_ready_requires_engine_profile_and_head_api(self):
        data = {"Id": "cid", "State": {"Status": "running", "StartedAt": "now"},
                "Config": {"Env": []}, "Mounts": []}
        status = {"status": "ok", "model": "BeastLlama-dsv41-1214", "pool_tokens": 1050624,
                  "max_batch_size": 8, "warming": False}
        with patch.object(node.http.client, "HTTPConnection") as http, patch.object(node, "run") as logs:
            logs.side_effect = lambda *args, **kw: logs.return_value if args[1] == "logs" else "standard"
            response = http.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(status)
            for rank in (0, 1):
                k4, dense = node.startup_markers(rank)
                compact = COMPACT_MARK.format(rank=rank)
                logs.return_value = k4 + "\n" + dense
                self.assertFalse(node.ready(rank, data))
                logs.return_value += "\n" + (f"{HEAD_MODE}\n{V151_QUEUE}\n{V151_HOST}" if rank == 0 else WORKER_LOAD)
                self.assertFalse(node.ready(rank, data))
                logs.return_value += "\n" + compact
                self.assertTrue(node.ready(rank, data))
                logs.assert_any_call("docker", "logs", "--since", "now", "cid", logs=True)
                with self.assertRaisesRegex(RuntimeError, "load receipt"):
                    node.ready(rank, data, self.spec(rank))
                for bad in (dense, k4 + "\n" + dense.replace("4096", "8192")):
                    logs.return_value = bad
                    with self.assertRaises(RuntimeError):
                        node.ready(rank, data)
                logs.return_value = k4 + "\n" + dense + "\n" + (f"{HEAD_MODE}\n{V151_QUEUE}\n{V151_HOST}" if rank == 0 else WORKER_LOAD) + "\n" + compact.replace("max_r=64", "max_r=32")
                with self.assertRaisesRegex(RuntimeError, "compact tile"):
                    node.ready(rank, data)
            head = "\n".join(node.startup_markers(0)) + "\n" + COMPACT_MARK.format(rank=0) + "\n"
            logs.return_value = head + WORKER_LOAD
            self.assertFalse(node.ready(0, data))
            for mode in ("V14_FAIR_SHORT_C8 mode=1", HEAD_MODE + "\n" + HEAD_MODE):
                logs.return_value = head + mode
                with self.assertRaisesRegex(RuntimeError, "scheduling profile"):
                    node.ready(0, data)
            logs.return_value = head + HEAD_MODE + "\n" + V151_QUEUE.replace("512", "256") + "\n" + V151_HOST
            with self.assertRaisesRegex(RuntimeError, "queue profile"):
                node.ready(0, data)
            logs.return_value = head + HEAD_MODE + "\n" + V151_QUEUE + "\n" + V151_HOST.replace("pace=1", "pace=0")
            with self.assertRaisesRegex(RuntimeError, "host queue profile"):
                node.ready(0, data)
            logs.return_value = head + HEAD_MODE + "\n" + V151_QUEUE + "\n" + V151_HOST
            response.read.return_value = json.dumps(dict(status, warming=True))
            self.assertFalse(node.ready(0, data))
            response.read.return_value = json.dumps(dict(status, model="wrong"))
            with self.assertRaisesRegex(RuntimeError, "Unexpected model"):
                node.ready(0, data)

    def test_worker_actual_load_record_and_warmup(self):
        data = {"Id": "cid", "State": {"Status": "running", "StartedAt": "now"},
                "Config": {"Env": []}, "Mounts": []}
        startup = ("BEAST_16_HEAD_K3 loaded rank=1 k2=8 bytes=165478400\n"
                   "W10_DENSE_SEQUENCE rank=1 cutoff=4096 fp8=true lt=false\n"
                   "V15_X3LD_COMPACT_TILES rank=1 max_r=64 ready\n")
        with patch.object(node.http.client, "HTTPConnection") as http, patch.object(node, "run") as logs:
            for partial in ("", startup, startup + HEAD_MODE, startup + WORKER_LOAD[:36]):
                logs.return_value = partial
                self.assertFalse(node.ready(1, data, poll=True))
            logs.return_value = startup + WORKER_LOAD
            self.assertTrue(node.ready(1, data, poll=True))
            self.assertTrue(all(c.args[1] == "logs" for c in logs.call_args_list))
            for fields in ({"rank": 0}, {"rank": True}, {"pool": 1}, {"pool": 1050624.0},
                           {"drafts": False}, {"drafts": 1}, {"loaded_s": -1}, {"loaded_s": True},
                           {"loaded_s": "64.1"}, {"loaded_s": float("nan")}, {"loaded_s": float("inf")}):
                logs.return_value = startup + json.dumps({**json.loads(WORKER_LOAD), **fields})
                with self.assertRaisesRegex(RuntimeError, "worker load receipt"):
                    node.ready(1, data, poll=True)
            for bad in ('{"rank": 1,"loaded_s": broken}', WORKER_LOAD + "\n" + WORKER_LOAD):
                logs.return_value = startup + bad
                with self.assertRaisesRegex(RuntimeError, "worker load receipt"):
                    node.ready(1, data, poll=True)
            http.assert_not_called()

    def launch(self, *options, fail=None, warming=0, has_rank=False, before_worker=False):
        version = q.ROOT.name.rsplit("-", 1)[1]
        (q.ROOT / (".beastllama-" + version)).write_text(f"0 {MASTER} {WORKER}")
        for name in (*q.SCRIPTS, "runtime/archive.sha256", "runtime/linux-arm64.sha256", "runtime/kit.sha256",
                     "prepare/pack.py", "prepare/sidecars.py", "prepare/token_map.json", "prepare/engram.json"):
            src = q.SOURCE / name
            src.parent.mkdir(parents=True, exist_ok=True)
            if not src.exists():
                src.write_bytes(b"fixture")
        (q.SOURCE / "runtime/linux-arm64.sha256").write_text(hashlib.sha256(b"fixture").hexdigest()
                                                            + "  " + q.ENGINE_ARCHIVE + "\n")
        self.calls, self.transfers = [], []

        def fake_node(command, **kwargs):
            nonlocal warming
            self.assertNotIn("untrusted", str(command))
            argv = shlex.split(command[-1]) if command[0] == "ssh" else command
            start = argv.index("-IB") + 2
            action, rank, master, *extra = argv[start:]
            self.assertEqual(master, MASTER)
            token = next((s for s in argv if s.startswith("BEAST_RUN_ID=")), None)
            self.calls.append((action, int(rank), token, extra))
            if action == "poll" and rank == "0" and warming:
                warming -= 1
                return SimpleNamespace(returncode=1)
            return SimpleNamespace(returncode=2 if (action, int(rank)) == fail else 0)

        def fake_transfer(argv, **kwargs):
            self.assertNotIn("untrusted", str(argv))
            self.transfers.append(argv)

        def fake_output(argv, **kwargs):
            if argv[0] == "ip":
                return f"dev eth0 src {MASTER}"
            self.assertEqual(json.loads(shlex.split(argv[-1])[-1])[0], "has-rank")
            return json.dumps(has_rank).encode()

        fake_lock = SimpleNamespace(flock=lambda *a: None, LOCK_EX=1, LOCK_NB=2)
        worker_files = {q.WORKER_RANK: q.base_digest(1)}
        argv = ["q", *options, WORKER] if before_worker else ["q", WORKER, *options]
        with patch.dict(sys.modules, {"fcntl": fake_lock}), patch.object(sys, "argv", argv), \
                patch.object(q.time, "sleep"), \
                patch.object(q, "host") as host, patch.object(q, "prepare", return_value=worker_files) as prepare, \
                patch.object(q.shutil, "which", return_value="ssh"), patch.object(q, "run", side_effect=fake_transfer), \
                patch.object(q.subprocess, "check_output", side_effect=fake_output), \
                patch.object(q.subprocess, "run", side_effect=fake_node):
            q.main()
            self.hosts = host.call_args_list
            self.prepared = prepare.call_args
            self.assertEqual(prepare.call_count, 0 if {"--check", "--stop"}.intersection(options) else 1)

    def test_cli_paths_check_stop_and_return_to_standard(self):
        self.launch("--check", "--unlocked-dir", str(self.pair))
        self.assertEqual([c[0] for c in self.calls], ["probe", "probe"])
        self.launch("--unlocked-dir", str(self.pair), warming=3)
        for action, rank, token, extra in self.calls:
            self.assertEqual(extra, [] if action == "probe" else ["--overlay", *self.spec(rank)])
        self.assertEqual([c[1] for c in self.calls if c[0] == "start"], [1, 0])
        self.assertEqual([c[1] for c in self.calls if c[0] == "poll"], [0, 1] * 4)
        self.assertEqual([c[1] for c in self.calls if c[0] == "health"], [0, 1])
        sync, = [cmd for cmd in self.transfers if cmd[0] == "rsync"]
        self.assertIn("stage/./unlocked/" + self.spec(1)[0] + ".ovl", sync)
        self.assertNotIn(self.spec(0)[0], str(sync))
        self.pin.unlink()
        self.launch("--stop")
        self.assertEqual(self.calls, [("stop", 0, None, []), ("stop", 1, None, [])])
        self.launch()
        self.assertFalse(any(c[-1] for c in self.calls))
        self.assertFalse(any(c[0] == "poll" for c in self.calls))
        self.assertNotIn("unlocked/", str(self.transfers))
        with self.assertRaises(ValueError):
            self.launch("--unlocked-dir", str(self.pair))
        self.assertEqual(self.calls, [])
        with self.assertRaises(SystemExit):
            self.launch("--u")

    def test_cli_both_unlocked_choices_before_and_after_worker(self):
        self.fetch.side_effect = [io.BytesIO(raw) for raw in self.files]
        for options in (("--unlocked",), ("--unlocked-dir", str(self.pair))):
            for first in (True, False):
                with self.subTest(options=options, before_worker=first):
                    self.launch(*options, before_worker=first)
                    self.assertEqual([(r, extra) for action, r, _, extra in self.calls if action == "start"],
                                     [(r, ["--overlay", *self.spec(r)]) for r in (1, 0)])
        self.assertEqual(self.fetch.call_count, 2)

    def test_cli_ambiguous_or_incomplete_choices_cannot_start_standard(self):
        for options in (("--unlocked", str(self.pair)), ("--unlocked-dir",),
                        ("--unlocked", "--unlocked-dir", str(self.pair)),
                        ("--stop", "--unlocked-dir", str(self.pair)), ("--stop", "--unlocked")):
            for first in (True, False):
                with self.assertRaises(SystemExit) as error:
                    self.launch(*options, before_worker=first)
                self.assertEqual(error.exception.code, 2)
                self.assertEqual(self.calls, [])
                self.assertEqual(self.transfers, [])
        self.fetch.assert_not_called()

    def test_cli_failed_peer_receipt_rolls_back_same_token_on_both_ranks(self):
        self.pair.rename(q.SOURCE / "unlocked")
        with self.assertRaisesRegex(RuntimeError, "Rank 1 health failed"):
            self.launch("--unlocked", fail=("health", 1))
        live = [c for c in self.calls if c[0] in ("start", "health", "stop")]
        self.assertEqual([c[:2] for c in live[-2:]], [("stop", 0), ("stop", 1)])
        self.assertEqual(len({c[2] for c in live}), 1)
        self.assertRegex(live[-1][2], "^BEAST_RUN_ID=[a-f0-9]{32}$")
        self.assertFalse(any(c[-1] for c in live[-2:]))

    def test_cached_base_needs_no_cpu_repack_or_weight_download(self):
        def populate(names, root):
            result = {}
            for name in names:
                path = root / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(name.encode())
                result[name] = q.sha256(path)
            return result

        populate(q.SCRIPTS, q.SOURCE)
        ranks = populate(q.RANKS, q.ROOT)
        sidecars = populate(q.SIDECARS, q.ROOT)
        inventory = populate(["model/config.json", "engram/shard"], q.ROOT)
        with patch.object(q, "RANKS", ranks), patch.object(q, "SIDECARS", sidecars), \
                patch.object(q, "SUMS", inventory), patch.object(q, "asset"), \
                patch.object(q, "inventory", side_effect=lambda *args: inventory.copy()), \
                patch.object(q, "hf_download") as download, patch.object(q, "run") as process:
            for i in (0, 1):
                self.rows[i]["base_sha256"] = q.base_digest(i)
            self.write_pin()
            base = q.prepare()
            worker = q.prepare()
            q.stage_unlocked(q.unlocked_files(self.pair), worker)
            self.assertEqual(q.prepare(), base)
            self.assertEqual(set(worker) - set(base), {"unlocked/" + self.spec(1)[0] + ".ovl"})
            process.assert_not_called()
            download.assert_not_called()

    def test_v15_environment_and_both_dry_runs(self):
        serve = Path(__file__).resolve().parent / "serve"
        data = (serve / "v15.env").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "c8e0a8e0b674e3c701a940daab2fc483265513f49874d24ec24e00a7f34a77e5")
        self.assertEqual(q.ROOT.name, node.SERVICE)
        self.assertEqual(node.SERVICE, "beastllama-1214-v1.5")
        bash = Path("C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "/bin/bash")
        if not bash.is_file():
            self.skipTest("Bash unavailable")
        env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "TEMP", "TMP") if k in os.environ}
        env.update(MODEL="/model", KIT="/kit", RANK_DIR="/cache", ENGRAM="/engram", TF_TP_MASTER=MASTER,
                   NCCL_SOCKET_IFNAME="eth0", TF_RDMA_DEVICES="a,b", TF_DS_V14_FAST_STREAM="1",
                   TF_DS_V14_FAIR_SHORT_C8="1", TF_DS_V14_TRACE="1",
                   TF_DS_GRAPHS_PRIME="0", TF_DS_X3LD_COMPACT_TILES="0",
                   TF_DS_V15_LONG_CONC_CHUNK="0", TF_DS_V15_QUEUE_PACE="0", TF_DS_V15_VISION_CUTIN="0")
        for rank in ("0", "1"):
            output = subprocess.check_output([str(bash), "--noprofile", "--norc", "rank.sh", rank, "--dry-run"],
                                             env=env, cwd=serve, text=True)
            lines = output.splitlines()
            self.assertEqual([x for x in lines if x.startswith("TF_DS_V14_")],
                             ["TF_DS_V14_FAIR_SHORT_C8=2"])
            self.assertIn("TF_DS_GRAPHS_PRIME=1", lines)
            self.assertIn("TF_DS_X3LD_COMPACT_TILES=1", lines)
            self.assertIn("TF_DS_V15_LONG_CONC_CHUNK=512", lines)
            self.assertIn("TF_DS_V15_QUEUE_PACE=1", lines)
            self.assertIn("TF_DS_V15_VISION_CUTIN=1", lines)
            self.assertIn("TF_DS_GRAPH_CAP=128", lines)
            self.assertIn("TF_DS_V17_ENGRAM_ALIAS=1", lines)
            self.assertIn("TF_DS_V17_NVME_DIRECT=1", lines)
            self.assertIn("TF_DS_V18_ENGINE_CPU=19", lines)
            self.assertIn("TF_DS_V19_ATTN_CUDA=0", lines)
            self.assertIn("TF_DS_V19_IDLE_BUNDLE=0", lines)
            self.assertIn("TF_DS_V17_ADMIT_COALESCE_MS=0", lines)
            self.assertIn("TF_DS_W3_LINEAR=0", lines)
            self.assertIn("TF_DS_V17_RB_DECODE=0", lines)
            self.assertIn("TF_RDMA_F16=0", lines)
            if rank == "0":
                self.assertIn("--prompt-cache-gib 0.25", output)
                self.assertIn("--learn-gib 64", output)
            self.assertNotIn("TF_DS_RANK_OVERLAY", output)

    def test_opt_in_fetch_once_no_standard_or_check_fetch(self):
        self.launch("--check", "--unlocked")
        self.launch()
        self.fetch.assert_not_called()
        self.fetch.side_effect = [io.BytesIO(raw) for raw in self.files]
        self.launch("--unlocked")
        self.launch("--unlocked")
        self.launch()
        base = "https://github.com/random-llama/DeepSeek-V4.1-Flash-1214-BeastLlama/releases/download/v1.5/"
        self.assertEqual([call.args[0] for call in self.fetch.call_args_list], [base + p.name for p in self.paths])
        self.assertNotIn("unlocked/", str(self.transfers))

    def test_bad_download_never_starts_and_retry_fetches_only_missing_rank(self):
        self.fetch.side_effect = [io.BytesIO(self.files[0]), io.BytesIO(b"truncated"), io.BytesIO(self.files[1])]
        with self.assertRaisesRegex(ValueError, "release checksum"):
            self.launch("--unlocked")
        self.assertEqual([c[0] for c in self.calls], ["probe", "probe"])
        self.assertFalse(any((q.ROOT / "stage/unlocked").iterdir()))
        self.launch("--unlocked")
        self.assertEqual(self.fetch.call_count, 3)
        self.assertTrue(self.fetch.call_args.args[0].endswith(self.paths[1].name))
        self.paths[0].unlink()
        with self.assertRaisesRegex(ValueError, "unlinked"):
            self.launch("--unlocked-dir", str(self.pair))
        self.assertEqual(self.fetch.call_count, 3)

    @staticmethod
    def checksums(files):
        return {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}

    @classmethod
    def sums(cls, files):
        return "".join(f"{h}  {k}\n" for k, h in cls.checksums(files).items()).encode()

    @staticmethod
    def populate(root, files):
        for name, value in files.items():
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(value)

    def model(self):
        model = {"config.json": b"config", "p16/heads": b"heads", "base-shard": b"weights"}
        engram = {"engram-shard": b"engram"}
        sums = {"SHA256SUMS": self.sums(model), "ENGRAM.sha256": self.sums(engram)}
        ranks = {key: key.encode() for key in q.RANKS}
        self.stack.enter_context(patch.object(q, "SUMS", self.checksums({"model/" + k: v for k, v in sums.items()})))
        self.stack.enter_context(patch.object(q, "RANKS", self.checksums(ranks)))
        return model, engram, sums, ranks

    def previous_pair(self):
        model, engram, sums, ranks = self.model()
        pair = f"{MASTER} {WORKER}"
        previous = q.ROOT.with_name("beastllama-1214-v1.3")
        self.populate(q.ROOT, {q.MARKER: f"0 {pair}".encode()})
        self.populate(previous, {".beastllama-v1.3": f"0 {pair}".encode(), "serve/rank.sh": b"user edits",
                                 "build/release/old": b"old", "kit.tar.gz": b"kit", **ranks})
        self.populate(previous / "model", {**model, **sums})
        self.populate(previous / "engram", engram)
        self.populate(q.SOURCE, {"runtime/archive.sha256": self.sums({"kit.tar.gz": b"kit"})})
        return previous, pair

    def test_v13_upgrade_reuses_paired_ranks_without_copying_scripts(self):
        old, pair = self.previous_pair()
        head, worker = q.v13_files(pair)
        self.assertGreater(q.reuse_v13(0, pair, head), 0)
        self.assertFalse((q.ROOT / "ranks").exists())
        self.launch("--check", "--reuse-v13")
        self.assertNotIn("reuse", [c.args[0] for c in self.hosts])
        self.launch("--reuse-v13")
        self.assertIn(("reuse", 0, pair, head), [c.args for c in self.hosts])
        remote = [json.loads(shlex.split(cmd[-1])[-1]) for cmd in self.transfers if cmd[0] == "ssh"]
        self.assertIn(["reuse", 1, pair, worker], remote)
        q.host("reuse", 0, pair, head)
        for name in head:
            self.assertTrue((old / name).samefile(q.ROOT / name))
        self.assertFalse((q.ROOT / "serve").exists())
        self.assertFalse((q.ROOT / "build").exists())
        self.assertEqual((old / "serve/rank.sh").read_bytes(), b"user edits")
        peer_root = q.ROOT.parent / "worker" / q.ROOT.name
        peer_old = peer_root.with_name(old.name)
        self.populate(peer_root, {q.MARKER: f"1 {pair}".encode()})
        self.populate(peer_old, {".beastllama-v1.3": f"1 {pair}".encode()})
        self.populate(peer_old, {name: (old / ("stage/" + name if name.startswith("ranks/") else name)).read_bytes()
                                 for name in worker})
        with patch.object(q, "ROOT", peer_root):
            q.host("reuse", 1, pair, worker)
            self.assertTrue(all((peer_old / name).samefile(peer_root / name) for name in worker))
            self.assertFalse((peer_root / "model/base-shard").exists())
        self.fetch.assert_not_called()

    def test_v13_mismatch_or_changes_preserve_user_files(self):
        old, pair = self.previous_pair()
        with self.assertRaisesRegex(ValueError, "same verified"):
            q.v13_files("different peer")
        files, _ = q.v13_files(pair)
        self.populate(q.ROOT, {"model/base-shard": b"user data"})
        with self.assertRaisesRegex(ValueError, "Hash mismatch"):
            q.host("reuse", 0, pair, files)
        self.assertEqual((q.ROOT / "model/base-shard").read_bytes(), b"user data")
        self.assertFalse((q.ROOT / "model/config.json").exists())
        self.assertEqual((old / "model/base-shard").read_bytes(), b"weights")
        self.populate(old, {"model/SHA256SUMS": b"changed"})
        with self.assertRaisesRegex(ValueError, "verify v1.3 inventory"):
            q.v13_files(pair)
        self.fetch.assert_not_called()

    def test_worker_only_upgrade_and_restart(self):
        old, pair = self.previous_pair()
        peer = q.ROOT.parent / "worker" / q.ROOT.name
        previous = peer.with_name(old.name)
        self.populate(peer, {q.MARKER: f"1 {pair}".encode()})
        self.populate(previous, {".beastllama-v1.3": f"1 {pair}".encode()})
        (old / q.STAGED_RANK).unlink()
        head, worker = q.v13_files(pair)
        self.assertNotIn(q.STAGED_RANK, head)
        self.assertEqual(worker[q.WORKER_RANK], q.base_digest(1))
        self.populate(previous, {k: (old / k).read_bytes() for k in worker if k != q.WORKER_RANK})
        q.host("reuse", 0, pair, head)
        with patch.object(q, "ROOT", peer):
            with self.assertRaisesRegex(ValueError, "Cannot reuse"):
                q.host("reuse", 1, pair, worker)
            self.populate(previous, {q.WORKER_RANK: b"bad"})
            with self.assertRaisesRegex(ValueError, "Hash mismatch"):
                q.host("reuse", 1, pair, worker)
            self.assertFalse((peer / q.WORKER_RANK).exists())
            self.populate(previous, {q.WORKER_RANK: q.STAGED_RANK.encode()})
            q.host("reuse", 1, pair, worker)
            with redirect_stdout(io.StringIO()) as result:
                q.host("has-rank", 1, pair)
            self.assertTrue(json.loads(result.getvalue()))
        for options in (["--reuse-v13"], []):
            self.launch(*options, has_rank=True)
            self.assertTrue(self.prepared.kwargs["worker_only"])
            sync, = [cmd for cmd in self.transfers if cmd[0] == "rsync"]
            self.assertNotIn("stage/./" + q.WORKER_RANK, sync)
            actions = [json.loads(shlex.split(cmd[-1])[-1]) for cmd in self.transfers if cmd[0] == "ssh"]
            self.assertIn(["verify", 1, pair, {q.WORKER_RANK: q.base_digest(1)}], actions)
        self.launch(has_rank=False)
        self.assertFalse(self.prepared.kwargs["worker_only"])
        inventory = q.inventory
        with patch.object(q, "asset"), patch.object(q, "SIDECARS", {}), patch.object(q, "run") as process, \
                patch.object(q, "inventory", side_effect=lambda path, prefix: inventory(path, prefix)
                             if prefix in ("model/", "engram/") else {}):
            self.assertEqual(q.prepare(worker_only=True)[q.WORKER_RANK], q.base_digest(1))
            process.assert_not_called()
        self.assertFalse((q.ROOT / q.STAGED_RANK).exists())
        self.populate(peer, {q.WORKER_RANK: b"modified after migration"})
        with patch.object(q, "ROOT", peer), self.assertRaisesRegex(ValueError, "Hash mismatch"):
            q.host("verify", 1, pair, worker)

    def test_null_device_capabilities_preserve_gpu_exclusion(self):
        def check(requests):
            reports = ["Product Name : NVIDIA GB10", "", "", "cid", json.dumps(requests)]
            with patch.object(node, "THERMAL", q.ROOT / "no-thermal-file"), patch.object(node, "run", side_effect=reports):
                node.guard()

        other = {"Driver": "other", "Capabilities": None}
        check([other])
        for gpu in ({"Driver": "nvidia", "Capabilities": None}, {"Driver": "", "Capabilities": [["gpu"]]}):
            with self.assertRaisesRegex(RuntimeError, "GPU access"):
                check([other, gpu])

    def test_clean_standard_install_uses_only_pinned_base_assets(self):
        model, engram, sums, ranks = self.model()
        sidecars = {k: k.encode() for k in q.SIDECARS}
        kit = {"kit/a.cubin": b"public kit"}
        engine = {"release/bin/worker": b"worker", "release/native/bin/server": b"server"}

        def archive(files):
            out = io.BytesIO()
            with tarfile.open(mode="w:gz", fileobj=out) as tar:
                for name, raw in files.items():
                    member = tarfile.TarInfo(name)
                    member.size = len(raw)
                    tar.addfile(member, io.BytesIO(raw))
            return out.getvalue()

        runtime = archive({**kit, "runtime/kit.sha256": self.sums(kit)})
        binaries = archive({"build/" + k: v for k, v in {**engine, "release.sha256": self.sums(engine)}.items()})
        self.populate(q.SOURCE, {**{x: x.encode() for x in q.SCRIPTS}, "runtime/kit.sha256": self.sums(kit),
                                 "runtime/archive.sha256": self.sums({"kit.tar.gz": runtime}),
                                 "runtime/linux-arm64.sha256": self.sums({q.ENGINE_ARCHIVE: binaries})})
        assets = {q.RUNTIME_ASSETS + "kit.tar.gz": runtime, q.ASSETS + q.ENGINE_ARCHIVE: binaries}
        self.fetch.side_effect = lambda url, **kw: io.BytesIO(assets[url])

        def fake_weights(repo, revision, names, staging):
            self.populate(staging, {n: {**model, **engram, **sums}[n] for n in names})

        def fake_cpu(argv):
            self.assertIn("--network=none", argv)
            self.populate(q.ROOT, sidecars if "--out" not in argv else {argv[-1]: ranks[argv[-1]]})

        with patch.object(q, "SIDECARS", self.checksums(sidecars)), patch.object(q, "run", side_effect=fake_cpu), \
                patch.object(q.os, "getuid", return_value=1, create=True), \
                patch.object(q.os, "getgid", return_value=1, create=True), \
                patch.object(q, "hf_download", side_effect=fake_weights):
            worker = q.prepare()
            self.assertEqual(q.prepare(), worker)
        self.assertEqual([c.args[0] for c in self.fetch.call_args_list], list(assets))
        self.assertIn("serve/v15.env", worker)
        self.assertNotIn("serve/v14.env", worker)
        self.assertNotIn("serve/v13.env", worker)
        self.assertFalse(any(n.startswith("unlocked/") for n in worker))


if __name__ == "__main__":
    unittest.main()
