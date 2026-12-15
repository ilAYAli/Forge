"""Deleting many runs: one connection per worker and one cloud query for all of them."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from forge_lib import cloud, status, workers


def ok(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(command, 0, "", "")


class WorkerCleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "workers.json"
        patcher = mock.patch.object(workers, "default_workers_path", return_value=self.config)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_workers(self, path: Path, *entries: dict[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"workers": list(entries)}), encoding="utf-8")

    def runs(self, *names: str) -> list[Path]:
        for name in names:
            (self.root / name).mkdir(exist_ok=True)
        return [self.root / name for name in names]

    def test_one_connection_per_worker_however_many_runs(self) -> None:
        self.write_workers(self.config, {"host": "w1", "cache_dir": "/c"}, {"host": "w2", "cache_dir": "/c"})
        paths = self.runs(*(f"run-{index}" for index in range(30)))
        with mock.patch.object(workers.subprocess, "run", side_effect=ok) as run:
            self.assertEqual(workers.cleanup_worker_run_caches(paths), {"w1": "ok", "w2": "ok"})
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            self.assertIn("run-0 ", call.args[0][-1])
            self.assertIn("run-29", call.args[0][-1])

    def test_a_worker_is_asked_only_about_runs_that_could_have_used_it(self) -> None:
        self.write_workers(self.config, {"host": "w1", "cache_dir": "/c"})
        paths = self.runs("old", "new")
        self.write_workers(paths[0] / workers.RUN_WORKERS_NAME, {"host": "gone", "cache_dir": "/c"})
        with mock.patch.object(workers.subprocess, "run", side_effect=ok) as run:
            workers.cleanup_worker_run_caches(paths)
        scripts = {call.args[0][-2]: call.args[0][-1] for call in run.call_args_list}
        self.assertEqual(set(scripts), {"w1", "gone"})
        self.assertNotIn("new", scripts["gone"])

    def test_an_unreadable_run_does_not_keep_the_others(self) -> None:
        self.write_workers(self.config, {"host": "w1", "cache_dir": "/c"})
        paths = self.runs("bad", "good")
        (paths[0] / workers.RUN_WORKERS_NAME).write_text("{", encoding="utf-8")
        with mock.patch.object(workers.subprocess, "run", side_effect=ok):
            result = workers.cleanup_worker_run_caches(paths)
        self.assertEqual(result["w1"], "ok")
        self.assertIn("error", result["workers of bad"])

    def test_the_command_removes_the_named_runs_and_nothing_else(self) -> None:
        cache = self.root / "cache dir"
        for name in ("a", "b", "keep"):
            (cache / "worker-state" / name / "deep").mkdir(parents=True)
        script = workers.cleanup_worker_run_cache_command({"host": "w1", "cache_dir": str(cache)}, ["a", "b", "none"])
        self.assertEqual(subprocess.run(["sh", "-c", script], check=False).returncode, 0)
        self.assertEqual([path.name for path in (cache / "worker-state").iterdir()], ["keep"])


class CloudReleaseTests(unittest.TestCase):
    def test_one_query_and_only_the_deleted_runs_lose_their_workers(self) -> None:
        def instance(name: str, run: str) -> cloud.Instance:
            return cloud.Instance(id=f"i-{name}", name=name, type="c7a.large", state="running", run=run,
                                  lifecycle="on-demand", launched="t")

        live = [instance("aws-1", "a"), instance("aws-2", "live"), instance("aws-3", "")]
        with mock.patch.object(cloud, "cloud_pools", return_value={"aws": cloud.Pool(name="aws")}), \
                mock.patch.object(cloud, "list_instances", return_value=live) as query, \
                mock.patch.object(cloud, "terminate") as terminate, \
                mock.patch.object(cloud, "set_ssh_host"), \
                mock.patch.object(cloud, "forget_hosts") as forget:
            self.assertEqual(cloud.release_runs(["a", "b"], log=lambda _m: None), 1)
        self.assertEqual(query.call_count, 1)
        self.assertEqual(terminate.call_args.args[1], ["i-aws-1"])
        forget.assert_called_once_with("a", {"aws-1"})


class DeleteCommandTests(unittest.TestCase):
    def test_delete_all_cleans_up_once_for_all_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = []
            for name in ("a", "b", "live"):
                (root / name).mkdir()
                items.append({"manifest": str(root / name / "manifest.json"),
                              "state": "current" if name == "live" else "done"})
            args = argparse.Namespace(run=None, all=True, done=False, force=False, lease_seconds=600)
            with mock.patch.object(status, "configured_coordinator_runs", return_value=None), \
                    mock.patch.object(status, "load_run_summaries", return_value=items), \
                    mock.patch.object(status, "run_state", side_effect=lambda item: item["state"]), \
                    mock.patch.object(status, "mark_deleted_run_for_web"), \
                    mock.patch.object(workers, "cleanup_worker_run_caches", return_value={}) as clean, \
                    mock.patch.object(cloud, "release_runs") as release, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(status.cmd_del(args), 0)
            clean.assert_called_once_with([root / "a", root / "b"])
            release.assert_called_once_with(["a", "b"])
            self.assertEqual([path.name for path in root.iterdir()], ["live"])


if __name__ == "__main__":
    unittest.main()
