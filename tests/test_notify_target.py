"""A run's completion line reaches the agent that started it, also after its
wait monitor was restarted without the starter's environment."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import status, workers


class NotifyTargetTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.seen = self.run_dir / "seen.txt"
        self.script = self.run_dir / "notify.sh"
        self.script.write_text(f'#!/bin/sh\nprintf "%s" "${{FORGE_NOTIFY_TARGET:-unset}}" > {self.seen}\n')
        self.script.chmod(0o755)

    def notify(self, env: dict[str, str]) -> str:
        with mock.patch.dict(os.environ, env, clear=False):
            if "FORGE_NOTIFY_TARGET" not in env:
                os.environ.pop("FORGE_NOTIFY_TARGET", None)
            status.run_notify_command(str(self.script), {"event": "run_done", "run_dir": str(self.run_dir)})
        return self.seen.read_text()

    def test_the_starters_target_is_saved_with_the_run(self) -> None:
        with mock.patch.dict(os.environ, {"FORGE_NOTIFY_TARGET": "pwa-mbp:llm_nnue:1.1"}):
            workers.remember_notify_target(self.run_dir)
        self.assertEqual("pwa-mbp:llm_nnue:1.1", (self.run_dir / "notify-target").read_text().strip())

    def test_a_saved_target_is_kept(self) -> None:
        (self.run_dir / "notify-target").write_text("pwa-mbp:llm_nnue:1.1\n")
        with mock.patch.dict(os.environ, {"FORGE_NOTIFY_TARGET": "pwa-llm:other:1.1"}):
            workers.remember_notify_target(self.run_dir)
        self.assertEqual("pwa-mbp:llm_nnue:1.1", (self.run_dir / "notify-target").read_text().strip())

    def test_a_restarted_monitor_notifies_the_saved_target(self) -> None:
        (self.run_dir / "notify-target").write_text("pwa-mbp:llm_nnue:1.1\n")
        self.assertEqual("pwa-mbp:llm_nnue:1.1", self.notify({}))

    def test_without_a_saved_target_nothing_changes(self) -> None:
        self.assertEqual("unset", self.notify({}))

    def test_an_explicit_target_wins(self) -> None:
        (self.run_dir / "notify-target").write_text("pwa-mbp:llm_nnue:1.1\n")
        self.assertEqual("none", self.notify({"FORGE_NOTIFY_TARGET": "none"}))


class ProcessRunningTests(unittest.TestCase):
    def test_a_zombie_is_not_running(self) -> None:
        import subprocess
        from forge_lib.core import process_running

        child = subprocess.Popen(["true"])
        try:
            for _ in range(100):  # exited, not reaped: a zombie
                if not Path(f"/proc/{child.pid}").exists():
                    break
                if open(f"/proc/{child.pid}/stat").read().rsplit(")", 1)[-1].split()[0] == "Z":
                    break
                import time; time.sleep(0.01)
            if Path("/proc").is_dir():
                self.assertFalse(process_running(child.pid))
            self.assertTrue(process_running(os.getpid()))
        finally:
            child.wait()
        self.assertFalse(process_running(child.pid))


if __name__ == "__main__":
    unittest.main()
