"""A run notifies its starter during the run: a training at its saved
checkpoints, any other run every N done tasks (forge run --notify-every N,
forge notify RUN --every N)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import progress_notify, status
from forge_lib.progress_notify import ProgressNotifier, write_notify_every

REPO = Path(__file__).resolve().parents[1]
GREEN, RESET = "\x1b[32;1m", "\x1b[0m"


def bar(step: int) -> str:
    return f"superbatch {step}/3500 | 1199k pos/s | started: 02:03 | ETA: 25/12 16:17\r"


class ProgressNotifyTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name) / "train-x"
        (self.run_dir / "logs").mkdir(parents=True)
        (self.run_dir / "state").mkdir()
        self.manifest = {
            "kind": "train",
            "log_dir": str(self.run_dir / "logs"),
            "state_dir": str(self.run_dir / "state"),
            "tasks": [{"id": "train_0000", "claim_worker": "pwa-llm"}],
        }
        self.log = self.run_dir / "logs" / "train_0000.log"
        self.log.write_text(f"output={GREEN}/home/p/nnue/runs/x/checkpoints{RESET}\n")

    def trainer_writes(self, text: str) -> None:
        with self.log.open("a") as handle:
            handle.write(text)

    def saves(self, step: int, at: str = "17:15") -> str:
        return bar(step) * 3 + f"Saved [{GREEN}native-{step}{RESET}] at {at} in 2.1s\n"

    def test_a_training_notifies_at_each_saved_checkpoint_of_its_interval(self) -> None:
        write_notify_every(self.run_dir, 500)
        notifier = ProgressNotifier(self.run_dir)
        self.trainer_writes(self.saves(490) + self.saves(500) + self.saves(510))
        events = notifier.events(self.manifest)
        self.assertEqual(["native-500"], [event["checkpoint"] for event in events])
        event = events[0]
        self.assertEqual("run_checkpoint", event["event"])
        self.assertEqual("/home/p/nnue/runs/x/checkpoints/native-500", event["path"])
        self.assertEqual(("pwa-llm", "17:15", 500, "train-x"), (event["host"], event["saved_at"], event["step"], event["run"]))
        self.assertEqual(str(self.run_dir), event["run_dir"])  # where the notify target is saved
        self.assertEqual([], notifier.events(self.manifest))

        # A line still being written waits for its end.
        self.trainer_writes(bar(1000) + "Saved [native-1000] at 03:")
        self.assertEqual([], notifier.events(self.manifest))
        self.trainer_writes("01 in 2.0s\n")
        self.assertEqual(["native-1000"], [event["checkpoint"] for event in notifier.events(self.manifest)])

    def test_a_restarted_monitor_or_resumed_training_does_not_repeat_one(self) -> None:
        write_notify_every(self.run_dir, 500)
        self.trainer_writes(self.saves(500))
        self.assertEqual(1, len(ProgressNotifier(self.run_dir).events(self.manifest)))
        self.trainer_writes(self.saves(500))  # resumed from native-490
        self.assertEqual([], ProgressNotifier(self.run_dir).events(self.manifest))

    def test_an_interval_set_while_running_starts_after_what_was_saved(self) -> None:
        self.trainer_writes(self.saves(500) + self.saves(510))
        args = argparse.Namespace(run=str(self.run_dir), every=500, lease_seconds=600)
        with mock.patch.object(status, "configured_coordinator_runs", return_value=""), \
                mock.patch.object(status, "run_manifest_path", return_value=self.run_dir / "manifest.json"), \
                mock.patch.object(status, "load_manifest", return_value=self.manifest), \
                mock.patch("sys.stdout"):
            self.assertEqual(0, status.cmd_notify(args))
        self.assertEqual({"every": 500, "after": 510}, progress_notify.read_notify_every(self.run_dir))
        self.trainer_writes(self.saves(1000))
        self.assertEqual(["native-1000"], [event["checkpoint"] for event in ProgressNotifier(self.run_dir).events(self.manifest)])

    def test_without_an_interval_nothing_is_sent(self) -> None:
        self.trainer_writes(self.saves(500))
        self.assertEqual([], ProgressNotifier(self.run_dir).events(self.manifest))
        write_notify_every(self.run_dir, 500)
        write_notify_every(self.run_dir, 0)
        self.assertEqual([], ProgressNotifier(self.run_dir).events(self.manifest))

    def test_another_run_notifies_every_n_done_tasks(self) -> None:
        self.manifest["kind"] = "sprt"
        self.manifest["tasks"] = [{"id": f"sprt_{index:04d}"} for index in range(2000)]
        write_notify_every(self.run_dir, 500)
        notifier = ProgressNotifier(self.run_dir)
        self.assertEqual([], notifier.events(self.manifest, done=499))
        events = notifier.events(self.manifest, done=512)
        self.assertEqual([("run_progress", 500, 2000)], [(e["event"], e["done"], e["tasks"]) for e in events])
        self.assertEqual([], notifier.events(self.manifest, done=530))

    def test_the_agent_pane_gets_one_line_with_the_checkpoint_path(self) -> None:
        bin_dir = self.run_dir / "bin"
        bin_dir.mkdir()
        typed = self.run_dir / "typed.txt"
        (bin_dir / "ssh").write_text(f"#!/bin/sh\ncat > {typed}\n")
        (bin_dir / "ssh").chmod(0o755)
        payload = {
            "event": "run_checkpoint", "run": "train-x", "checkpoint": "native-1000", "host": "pwa-llm",
            "path": "/home/p/nnue/runs/x/checkpoints/native-1000", "saved_at": "03:01",
        }
        env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "FORGE_NOTIFY_TARGET": "pwa-elsewhere:agent:1.1",
               "FORGE_LLMSH_ENABLE": "0", "FORGE_NTFY_DRY_RUN": "1", "FORGE_EVENT_JSON": json.dumps(payload)}
        subprocess.run([str(REPO / "scripts" / "forge_event_tmux.sh")], env=env, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertEqual(
            "[forge] run_checkpoint train-x: /home/p/nnue/runs/x/checkpoints/native-1000 saved 03:01",
            typed.read_text(),
        )


if __name__ == "__main__":
    unittest.main()
