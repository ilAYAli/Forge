from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forge_lib import catch_up, holds, shell, status, status_cache, web, workers  # noqa: E402


class CatchUpTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calls: list[tuple[str, str]] = []
        self.rc = 0
        fleet = self.root / "fleet.json"
        fleet.write_text(json.dumps({"workers": [{"host": host} for host in "abc"]}))
        payload = shell.workers_payload_from_arg
        for patcher in (
            mock.patch.object(holds, "holds_path", return_value=self.root / "holds.json"),
            mock.patch.object(catch_up, "catch_up_path", return_value=self.root / "catch-up.json"),
            mock.patch.object(shell, "run_worker_shell", side_effect=self.run_shell),
            mock.patch.object(shell, "sh_jobs_dir", return_value=self.root / "jobs"),
            mock.patch.object(shell, "workers_payload_from_arg",
                              side_effect=lambda arg, **kw: payload(arg or str(fleet), **kw)),
            mock.patch.object(workers, "apply_hold_to_active_run", return_value=0),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        holds.set_hold("a", "0", reason="training", seconds=None)

    def run_shell(self, worker, command, **_kwargs):
        self.calls.append((worker["host"], command))
        return subprocess.CompletedProcess(["sh"], self.rc, stdout="ok\n", stderr="")

    def sh(self, command: str, hosts: str = "b,c", name: str = "engine") -> None:
        self.calls.clear()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            shell.cmd_sh(argparse.Namespace(
                workers=hosts, command=command, jobs=None, remote_timeout_seconds=5.0, catch_up=name))
        self.hosts = sorted(host for host, _command in self.calls)

    def worker_set(self, spec: str) -> None:
        self.calls.clear()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            workers.set_host_limit(argparse.Namespace(
                worker=spec, reason=None, own=False, force=False, duration=None, lease_seconds=60))

    def test_left_out_paused_host_notes_now_and_runs_after_the_pause(self) -> None:
        self.sh("build v1")
        self.assertEqual(["a", "b", "c"], self.hosts)
        self.assertIn("FORGE_HOST_LIMIT=0", dict(self.calls)["a"])
        self.sh("build v2")
        (line,) = status.host_limit_texts()
        self.assertRegex(line, "^paused: a . training, .*, then catches up: engine$")
        self.worker_set("a:max")
        (host, command), = self.calls
        self.assertEqual("a", host)
        self.assertIn("build v2", command)
        self.assertNotIn("build v1", command)
        self.assertNotIn("FORGE_HOST_LIMIT", command)
        self.worker_set("a:max")
        self.assertEqual([], self.calls)

    def test_a_choice_of_some_hosts_stays(self) -> None:
        self.sh("build", hosts="b")
        self.assertEqual(["b"], self.hosts)
        self.assertEqual({}, catch_up.waiting())

    def test_other_hold_keeps_it_waiting_and_a_limit_is_passed_on(self) -> None:
        self.sh("build")
        holds.set_hold("a", "0", reason="lichess", seconds=None)
        holds.clear_hold("a", "training")
        catch_up.start_due()
        self.assertEqual(3, len(self.calls))
        holds.clear_hold("a")
        self.worker_set("a:4")
        self.assertIn("FORGE_HOST_LIMIT=4", self.calls[0][1])

    def test_failed_start_is_tried_again_later(self) -> None:
        self.sh("build")
        self.rc = 255
        self.worker_set("a:max")
        self.worker_set("a:max")
        self.assertEqual([], self.calls)
        self.rc = 0
        with mock.patch.object(catch_up, "RETRY_SECONDS", 0.0):
            self.worker_set("a:max")
        self.assertEqual(1, len(self.calls))
        self.assertEqual({}, catch_up.describe_waiting())

    def test_commands_run_in_order_and_one_failure_does_not_stop_the_next(self) -> None:
        script = catch_up.catch_up_script({
            "second": {"command": "echo two", "since_epoch": 2},
            "first": {"command": "set -e\necho one\nfalse\necho never", "since_epoch": 1},
        })
        result = subprocess.run(["sh", "-c", script], capture_output=True, text=True)
        self.assertEqual(1, result.returncode)
        self.assertEqual(["==> catch up: first", "one", "==> catch up: second", "two"], result.stdout.splitlines())


class StatusCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name) / "r"
        (self.run / "state").mkdir(parents=True)
        (self.run / "claims").mkdir()
        self.path = self.run / "manifest.json"
        self.path.write_text("{}")
        self.age()
        self.counts = {"done": 1, "fail": 0, "running": 0, "claimed": 0, "stale": 0, "pending": 1}
        for patcher in (
            mock.patch.object(status, "run_dir_has_attention_state", return_value=True),
            mock.patch.object(status, "unassigned_worker_rows", side_effect=lambda _rows: [{"host": "x", "slots": self.slots}]),
            mock.patch.object(status, "run_status_payload", side_effect=lambda summary: {
                "run": "r", "counts": summary["counts"], "worker_processes": summary["worker_processes"],
                "sections": {"unassigned": {}, "workers": {}}}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.slots = 1
        self.process = "stale"
        loader = mock.patch.object(status, "load_run_summary_from_manifest", side_effect=lambda *_a, **_k: {
            "run": "r", "counts": self.counts, "stop": {},
            "worker_processes": [{"state": self.process, "state_age_s": 50.0, "heartbeat_age_s": 50.0}]})
        self.loader = loader.start()
        self.addCleanup(loader.stop)

    def age(self) -> None:
        old = time.time() - 3600
        for path in (*self.run.rglob("*"), self.run):
            os.utime(path, (old, old))

    def load(self) -> dict:
        return status.load_idle_run_summary(self.path, lease_seconds=60, attention_only=True)

    def test_unchanged_run_is_not_read_again(self) -> None:
        first = self.load()
        self.slots = 3
        second = self.load()
        self.assertEqual(1, self.loader.call_count)
        self.assertEqual(first["counts"], second["counts"])
        self.assertEqual(3, second["unassigned_worker_slots"])

    def test_changes_are_seen(self) -> None:
        self.load()
        (self.run / "state" / "t.done.json").write_text("{}")
        self.load()
        self.load()
        self.assertEqual(3, self.loader.call_count)
        self.age()
        os.utime(self.path, (1, 1))
        self.load()
        self.load()
        self.assertEqual(4, self.loader.call_count)
        (self.run / "claims" / "t.claim").mkdir()
        self.load()
        self.assertEqual(5, self.loader.call_count)

    def test_active_run_is_not_kept(self) -> None:
        self.counts = {**self.counts, "running": 1}
        self.load()
        self.load()
        self.assertEqual(2, self.loader.call_count)

    def test_dead_workers_grow_older_and_live_ones_are_not_kept(self) -> None:
        self.load()
        with mock.patch.object(status_cache.time, "time", return_value=time.time() + 100):
            processes = self.load()["worker_processes"]
        self.assertEqual(1, self.loader.call_count)
        self.assertAlmostEqual(150.0, processes[0]["heartbeat_age_s"], delta=5)
        (self.run / status_cache.STATUS_CACHE_NAME).unlink()
        self.process = "idle"
        self.load()
        self.load()
        self.assertEqual(3, self.loader.call_count)

    def test_damaged_cache_is_ignored(self) -> None:
        self.load()
        (self.run / status_cache.STATUS_CACHE_NAME).write_text("{")
        self.assertEqual("r", self.load()["run"])


class WebCoordinatorTests(unittest.TestCase):
    def test_web_on_the_coordinator_asks_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(web, "runs_dir", return_value=Path(tmp)), \
                mock.patch.object(web, "configured_coordinator_runs", return_value=f"localhost:{tmp}"), \
                mock.patch.object(web, "_collect_local_status_payload", return_value={"runs": []}) as local, \
                mock.patch.object(web, "_collect_coordinator_status_payload") as remote:
            data = web._collect_live_status_payload()
        self.assertEqual((1, 0), (local.call_count, remote.call_count))
        self.assertEqual(f"localhost:{tmp}", data["coordinator"])


if __name__ == "__main__":
    unittest.main()
