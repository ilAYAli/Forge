"""How much a worker asks of the coordinator: every request is a login and a Python start there."""
from __future__ import annotations

import argparse
import base64
import contextlib
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forge_lib import core, gate, tasks  # noqa: E402

REMOTE = "coordinator:"


class Run:
    """A run whose worker reaches its coordinator by ``ssh``, played here by a local process."""

    def __init__(self, root: Path, command: str, count: int = 1) -> None:
        self.root = root
        self.dir = root / "runs" / "r"
        self.worker = root / "worker"
        for path in (self.dir, self.worker):
            path.mkdir(parents=True)
        self.requests: list[list[str]] = []

        # A worker is given the coordinator's own manifest and moves its paths into its cache.
        text = json.dumps({
            "schema": "forge.task.v1", "name": "r", "kind": "test", "created_at": core.now(), "work_dir": str(self.worker),
            "state_dir": str(self.dir / "state"), "log_dir": str(self.dir / "logs"), "claim_dir": str(self.dir / "claims"),
            "vars": {}, "requirements": {}, "tasks": [
                {"id": f"t_{n}", "index": n, "label": "t", "command": command, "outputs": [str(self.dir / f"out/{n}.txt")],
                 "resume": {"checkpoint_files": [str(self.dir / f"out/{n}.resume.json")]}}
                for n in range(count)]})
        for path in (self.dir, self.worker):
            (path / "manifest.json").write_text(text)

    def ssh(self, command: list[str], *, retries: int = 0, input_text: str | None = None, **_: object):
        if command[0] != "ssh":
            raise AssertionError(f"unexpected {command[:1]}")
        args = gate._forge_args(command[-1])
        self.requests.append(args)
        env = {**os.environ, "FORGE_RUNS_DIR": str(self.root / "runs"), "FORGE_COORDINATOR_RUNS": "", "HOME": str(self.root)}
        return subprocess.run([sys.executable, str(ROOT / "forge.py"), *args], input=input_text, text=True,
                              capture_output=True, env=env, check=False)

    def work(self, idle_seconds: float = 0.0) -> int:
        args = argparse.Namespace(
            manifest=str(self.worker / "manifest.json"), coordinator=f"{REMOTE}{self.dir / 'manifest.json'}", profile=None,
            worker="w", worker_id="w#1", max_tasks=0, idle_seconds=idle_seconds, lease_seconds=600, task_attempts=1,
            retry_failed=False, force=False, fail_fast=False)
        with mock.patch.object(tasks, "run_process_command_with_retries", side_effect=self.ssh), \
                mock.patch.object(tasks, "memory_gate_shortfall", return_value=None), \
                mock.patch.object(tasks, "cpu_gate_acquire", return_value=None), \
                mock.patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()):
            return tasks.cmd_work(args)

    def kinds(self) -> list[str]:
        return [" ".join(args[:2]) if args[0] == "coordinator-files" else args[0] for args in self.requests]


class WorkerTrafficTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_a_short_task_takes_five_requests_and_arrives_whole(self) -> None:
        run = Run(self.root, "echo hello; mkdir -p $(dirname {output}); echo result > {output}", count=2)
        self.assertEqual(run.work(), 0)
        each = ["claim", "heartbeat", "heartbeat", "coordinator-files put", "release"]
        self.assertEqual(run.kinds(), ["version", *each, *each, "claim", "heartbeat"])
        for n in (0, 1):
            self.assertEqual((run.dir / f"out/{n}.txt").read_text(), "result\n")
            self.assertIn("hello", (run.dir / f"logs/t_{n}.log").read_text())
            self.assertTrue((run.dir / f"state/t_{n}.done.json").is_file())
        self.assertEqual(list((run.dir / "claims").glob("*.claim")), [])

    def test_a_checkpoint_on_the_coordinator_is_fetched_and_removed(self) -> None:
        run = Run(self.root, "mkdir -p $(dirname {output}); echo x > {output}")
        (run.dir / "out").mkdir()
        (run.dir / "out/0.resume.json").write_text("{}")
        with mock.patch.object(tasks, "fetch_task_checkpoint", return_value=1) as fetch:
            self.assertEqual(run.work(), 0)
        self.assertEqual(len(fetch.call_args.args[1]), 1)
        self.assertIn("coordinator-files rm", run.kinds())
        self.assertFalse((run.dir / "out/0.resume.json").exists())

    def test_an_idle_worker_asks_only_for_a_claim(self) -> None:
        run = Run(self.root, "true")
        (run.dir / "claims").mkdir()
        manifest = tasks.load_manifest(run.dir / "manifest.json")
        tasks.claim_task(manifest, worker="x", worker_id="x#1", profile=None, lease_seconds=600, retry_failed=False)
        pauses: list[float] = []
        with mock.patch.object(tasks.time, "sleep", side_effect=pauses.append), \
                mock.patch.object(tasks.time, "monotonic", side_effect=itertools.count(0, 4).__next__):
            run.work(idle_seconds=15.0)
        self.assertGreater(len(pauses), 1)
        self.assertEqual(set(run.kinds()[1:-1]), {"claim"})  # between the first check and the goodbye
        reply = {"task": None, "work_left": True, "interval_s": 60.0}
        self.assertEqual(tasks.idle_poll_seconds(reply, 600), 30.0)
        self.assertEqual(tasks.idle_poll_seconds(None, 600), core.WORK_IDLE_POLL_SECONDS)

    def test_no_work_is_left_when_all_is_done_or_the_run_is_stopped(self) -> None:
        run = Run(self.root, "true")
        manifest = tasks.load_manifest(run.dir / "manifest.json")
        self.assertTrue(tasks.run_has_work_left(manifest, lease_seconds=600))
        with mock.patch.object(tasks, "stop_requested", return_value=True):
            self.assertFalse(tasks.run_has_work_left(manifest, lease_seconds=600))
        core.write_json(tasks.task_done_path(manifest, manifest["tasks"][0]), {"task": "t_0"})
        self.assertFalse(tasks.run_has_work_left(manifest, lease_seconds=600))

    def test_the_interval_grows_with_the_run_but_stays_inside_the_lease(self) -> None:
        manifest = {"name": "r", "state_dir": str(self.root / "state"), "tasks": []}
        directory = tasks.worker_process_dir(manifest)
        directory.mkdir(parents=True)
        for count, expected in ((0, 10.0), (6, 10.0), (60, 60.0), (150, 120.0), (400, 120.0)):
            for n in range(count):
                (directory / f"{n}.json").write_text("{}")
            self.assertEqual(tasks.run_heartbeat_interval_seconds(manifest), expected)
        old = time.time() - 3600
        for path in directory.iterdir():
            os.utime(path, (old, old))
        self.assertEqual(tasks.run_heartbeat_interval_seconds(manifest), 10.0)
        self.assertEqual(tasks.next_heartbeat_interval({"interval_s": 50.0}, 600), 50.0)
        self.assertEqual(tasks.next_heartbeat_interval({"interval_s": 50.0}, 60), 20.0)
        for old_reply in ({}, None, {"interval_s": "x"}):
            self.assertEqual(tasks.next_heartbeat_interval(old_reply, 600), 10.0)
        self.assertGreater(core.WORKER_PROCESS_STALE_SECONDS, 2 * core.RUN_HEARTBEAT_MAX_INTERVAL_SECONDS)
        self.assertEqual(tasks.next_heartbeat_interval({"interval_s": 120.0}, 600), 120.0)
        # An idle process still asks for work every 30 s at most.
        self.assertEqual(tasks.idle_poll_seconds({"interval_s": 120.0}, 600), 30.0)

    def test_a_slow_hosts_beats_stay_inside_the_lease(self) -> None:
        # The interval runs from a request's end: a slow request shortens the wait.
        self.assertEqual(tasks.heartbeat_delay(120.0, 1.0, 600), 120.0)
        self.assertEqual(tasks.heartbeat_delay(120.0, 150.0, 600), 50.0)
        self.assertEqual(tasks.heartbeat_delay(120.0, 500.0, 600), core.HEARTBEAT_MIN_INTERVAL_SECONDS)
        self.assertEqual(tasks.heartbeat_delay(120.0, 30.0, 0), 120.0)
        for request in (0.0, 10.0, 60.0, 150.0):
            delay = tasks.next_heartbeat_interval({"interval_s": 1e9}, 600)
            self.assertLessEqual(tasks.heartbeat_delay(delay, request, 600) + request, 600 / 3)

    def test_the_heartbeat_loop_counts_the_request_time(self) -> None:
        manifest = {"name": "r", "log_dir": str(self.root), "state_dir": str(self.root / "s"), "tasks": []}
        stop, waits = threading.Event(), []
        clock = itertools.count(0, 45)  # the live-log check and the request: 90 s

        def wait(seconds: float) -> bool:
            waits.append(seconds)
            return len(waits) > 3

        stop.wait = wait  # type: ignore[method-assign]
        with mock.patch.object(tasks, "heartbeat_on_coordinator", return_value={"interval_s": 120.0}), \
                mock.patch.object(tasks.time, "monotonic", side_effect=lambda: float(next(clock))):
            tasks.heartbeat_loop(
                coordinator="c:/r/manifest.json", task_id="t", worker="w", worker_id="w#1", claim_id="c",
                local_manifest=manifest, local_task={"id": "t", "index": 0}, lease_seconds=600, stop=stop,
                cancel=threading.Event(), interval=120.0)
        self.assertEqual(waits[1:], [110.0, 110.0, 110.0])

    def test_the_live_log_is_sent_only_when_it_changed(self) -> None:
        manifest = {"name": "r", "log_dir": str(self.root), "state_dir": str(self.root / "s"), "tasks": []}
        task = {"id": "t", "index": 0}
        log = tasks.task_log_path(manifest, task)
        log.write_text("a")
        stop, beats = threading.Event(), []

        def beat(*_args: object, **_kwargs: object) -> dict:
            beats.append(1)
            if len(beats) == 3:
                log.write_text("ab")
            if len(beats) == 6:
                stop.set()
            return {}

        with mock.patch.object(tasks, "heartbeat_on_coordinator", side_effect=beat), \
                mock.patch.object(tasks, "next_heartbeat_interval", return_value=0.01), \
                mock.patch.object(tasks, "LIVE_LOG_AFTER_SECONDS", 0.0), \
                mock.patch.object(tasks, "sync_files_to_coordinator") as send:
            tasks.heartbeat_loop(
                coordinator="c:/r/manifest.json", task_id="t", worker="w", worker_id="w#1", claim_id="c",
                local_manifest=manifest, local_task=task, lease_seconds=600, stop=stop, cancel=threading.Event(), interval=0.01)
        self.assertEqual(send.call_count, 2)

    def test_large_results_still_go_by_rsync(self) -> None:
        big = self.root / "big"
        big.write_bytes(b"x" * (core.PUT_MAX_BYTES + 1))
        done = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch.object(tasks, "run_process_command_with_retries", return_value=done) as run:
            tasks.sync_files_to_coordinator("c:/r/manifest.json", [(big, Path("/r/out/big"))])
        self.assertEqual([call.args[0][0] for call in run.call_args_list], ["ssh", "rsync"])

    def test_the_enforcing_gate_passes_a_put_and_its_contents_through(self) -> None:
        runs = self.root / "runs"
        runs.mkdir()
        target = runs / "r/state/t.done.json"
        env = {**os.environ, "FORGE_RUNS_DIR": str(runs), "FORGE_COORDINATOR_RUNS": "", "HOME": str(self.root),
               "SSH_ORIGINAL_COMMAND": tasks.remote_forge_command(["coordinator-files", "put", str(target)])}
        result = subprocess.run([sys.executable, str(ROOT / "forge.py"), "gate-serve", "--worker", "w", "--mode", "enforce"],
                                input=json.dumps([base64.b64encode(b"{}").decode()]), text=True, capture_output=True, env=env,
                                check=False)
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertEqual(target.read_bytes(), b"{}")

    def test_put_refuses_paths_outside_the_runs_and_incomplete_input(self) -> None:
        runs = self.root / "runs"
        runs.mkdir()
        env = {**os.environ, "FORGE_RUNS_DIR": str(runs), "FORGE_COORDINATOR_RUNS": "", "HOME": str(self.root)}

        def put(contents: list[bytes], *paths: Path) -> int:
            text = json.dumps([base64.b64encode(item).decode() for item in contents])
            return subprocess.run([sys.executable, str(ROOT / "forge.py"), "coordinator-files", "put", *map(str, paths)],
                                  input=text, text=True, capture_output=True, env=env, check=False).returncode

        self.assertEqual(put([b"\x00\xff"], runs / "r/new/file"), 0)
        self.assertEqual((runs / "r/new/file").read_bytes(), b"\x00\xff")
        self.assertEqual(put([b"a", b"b"], runs / "r/ok", self.root / "outside"), 1)
        self.assertEqual(put([b"a"], runs / "r/ok", runs / "r/ok2"), 1)
        self.assertFalse((runs / "r/ok").exists() or (self.root / "outside").exists())


if __name__ == "__main__":
    unittest.main()
