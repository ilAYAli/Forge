"""Several runs active at once: commands that act on "the active run" act on each."""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import workers  # noqa: E402


def summary(name: str, day: str, *, running: int = 0, pending: int = 0, **extra: object) -> dict[str, object]:
    return {
        "run": name,
        "created_at": f"2026-12-{day}T12:00:00+00:00",
        "tasks": running + pending,
        "counts": {"done": 0, "fail": 0, "running": running, "claimed": 0, "stale": 0, "pending": pending},
        **extra,
    }


class ActiveRunNamesTests(unittest.TestCase):
    def test_lists_every_active_run_newest_first(self) -> None:
        summaries = [
            summary("sprt-old", "10", running=4),
            summary("finished", "16"),
            summary("queued", "17", pending=1, queue={"requested_epoch": 100.0}),
            summary("train-new", "15", running=1),
        ]
        with mock.patch.object(workers, "load_live_run_summaries", return_value=summaries):
            self.assertEqual(["train-new", "sprt-old"], workers.active_local_run_names(lease_seconds=60))


class HoldAppliesToEveryActiveRunTests(unittest.TestCase):
    def test_host_limit_without_a_run_reaches_each_active_run(self) -> None:
        calls: list[str | None] = []
        original = workers.apply_hold_to_active_run

        def follow(host: str, **kwargs: object) -> int:
            if kwargs.get("run_name") is None:
                return original(host, **kwargs)  # type: ignore[arg-type]
            calls.append(str(kwargs["run_name"]))
            return 1 if kwargs["run_name"] == "sprt-old" else 0

        with mock.patch.object(workers, "active_local_run_names", return_value=["train-new", "sprt-old"]), \
                mock.patch.object(workers, "apply_hold_to_active_run", side_effect=follow):
            returncode = workers.apply_hold_to_active_run(
                "pwa-5090", force=True, lease_seconds=60, label="worker set", add_missing=False,
            )
        self.assertEqual(["train-new", "sprt-old"], calls)
        # One run that could not follow the limit fails the command.
        self.assertEqual(1, returncode)

    def test_no_active_run_applies_to_the_next_run(self) -> None:
        with mock.patch.object(workers, "active_local_run_names", return_value=[]), \
                mock.patch.object(workers.subprocess, "run") as run, \
                contextlib.redirect_stdout(io.StringIO()) as stdout:
            returncode = workers.apply_hold_to_active_run(
                "pwa-5090", force=False, lease_seconds=60, label="worker set", add_missing=False,
            )
        self.assertEqual(0, returncode)
        run.assert_not_called()
        self.assertIn("worker set: no active run; applies to the next run", stdout.getvalue())

    def test_each_active_run_gets_its_own_worker_set(self) -> None:
        def paths(run_dir: Path, label: str) -> tuple[Path, Path, Path]:
            return run_dir / "manifest.json", run_dir / "manifest.json", run_dir / "workers.json"

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"FORGE_RUNS_DIR": tmp}), \
                mock.patch.object(workers, "active_local_run_names", return_value=["train-new", "sprt-old"]), \
                mock.patch.object(workers, "materialized_run_paths", side_effect=paths), \
                mock.patch.object(workers, "run_host_utilization", return_value="100%"), \
                mock.patch.object(workers.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
            returncode = workers.apply_hold_to_active_run(
                "pwa-5090", force=True, lease_seconds=60, label="worker set", add_missing=False,
            )
        self.assertEqual(0, returncode)
        commands = [call.args[0][2:] for call in run.call_args_list]
        self.assertEqual(
            [
                ["worker", "set", "pwa-5090:100%", "train-new", "--no-notify", "--force"],
                ["worker", "set", "pwa-5090:100%", "sprt-old", "--no-notify", "--force"],
            ],
            commands,
        )


if __name__ == "__main__":
    unittest.main()
