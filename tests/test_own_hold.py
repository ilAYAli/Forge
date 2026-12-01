from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import holds, workers  # noqa: E402


class OwnHoldTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        for patcher in (
            mock.patch.object(holds, "holds_path", return_value=Path(self.dir.name) / "holds.json"),
            mock.patch.object(workers, "apply_hold_to_active_run", return_value=0),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def set(self, worker: str, reason: str | None = None, own: bool = False) -> str:
        args = argparse.Namespace(worker=worker, reason=reason, duration=None, own=own, by="test",
                                  force=False, lease_seconds=60)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            workers.set_host_limit(args)
        return out.getvalue()

    def reason(self, host: str) -> str | None:
        hold = holds.active_holds().get(host)
        return None if hold is None else hold.get("reason")

    def test_own_hold_is_set_and_cleared(self) -> None:
        self.set("pwa-hak:0", "nnue enyo-1 training", own=True)
        self.assertEqual(self.reason("pwa-hak"), "nnue enyo-1 training")
        self.set("pwa-hak:max", "nnue enyo-1 training", own=True)
        self.assertIsNone(self.reason("pwa-hak"))

    def test_foreign_hold_is_not_replaced(self) -> None:
        self.set("pwa-llm:0", "lichess")
        out = self.set("pwa-llm:0", "nnue enyo-1 training", own=True)
        self.assertEqual(self.reason("pwa-llm"), "lichess")
        self.assertIn("left as it is", out)

    def test_foreign_hold_is_not_cleared(self) -> None:
        self.set("pwa-llm:0", "lichess")
        self.set("pwa-llm:max", "nnue enyo-1 training", own=True)
        self.assertEqual(self.reason("pwa-llm"), "lichess")

    def test_without_own_behaviour_is_unchanged(self) -> None:
        self.set("pwa-llm:0", "lichess")
        self.set("pwa-llm:max")
        self.assertIsNone(self.reason("pwa-llm"))

    def test_own_needs_a_reason(self) -> None:
        with self.assertRaises(SystemExit):
            self.set("pwa-llm:0", None, own=True)

    def test_own_is_forwarded_to_the_coordinator(self) -> None:
        from forge_lib.cli import build_parser

        args = build_parser().parse_args(["worker", "set", "pwa-hak:0", "--reason", "r", "--for", "24h", "--own"])
        command = workers.worker_control_command_args("set", args)
        self.assertIn("--own", command)
        self.assertEqual(command[command.index("--reason") + 1], "r")

if __name__ == "__main__":
    unittest.main()
