from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import capacity, holds, workers  # noqa: E402


class HoldOwnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / "holds.json"
        for patcher in (
            mock.patch.object(holds, "holds_path", return_value=self.path),
            mock.patch.object(holds, "_host_threads", return_value=16),
            mock.patch.object(holds, "_run_finished", return_value=False),
            mock.patch.object(workers, "apply_hold_to_active_run", return_value=0),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def worker_set(self, worker: str, reason: str | None = None, force: bool = False) -> str:
        args = argparse.Namespace(worker=worker, reason=reason, duration=None, own=False, by="test",
                                  force=force, lease_seconds=60)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            workers.set_host_limit(args)
        return out.getvalue()

    def owners(self, host: str) -> set[str]:
        return set(holds.active_owned_holds().get(host, {}))

    def test_lowest_limit_applies_and_release_leaves_the_other(self) -> None:
        holds.set_hold("pwa-llm", "50%", reason="training", seconds=None)
        holds.set_hold("pwa-llm", "4", reason="lichess", seconds=None)
        self.assertEqual(holds.host_hold_limit("pwa-llm"), "4")
        self.assertEqual(capacity.host_hold_limit("pwa-llm"), "4")
        holds.clear_hold("pwa-llm", "lichess")
        self.assertEqual(holds.host_hold_limit("pwa-llm"), "50%")
        self.assertEqual(self.owners("pwa-llm"), {"training"})

    def test_zero_beats_any_other_limit(self) -> None:
        holds.set_hold("pwa-llm", "1", reason="a", seconds=None)
        holds.set_hold("pwa-llm", "0%", reason="b", seconds=None)
        self.assertEqual(holds.active_holds()["pwa-llm"]["owner"], "b")

    def test_unknown_host_size_picks_the_thread_budget(self) -> None:
        with mock.patch.object(holds, "_host_threads", return_value=None):
            holds.set_hold("pwa-new", "10%", reason="a", seconds=None)
            holds.set_hold("pwa-new", "8", reason="b", seconds=None)
            self.assertEqual(holds.host_hold_limit("pwa-new"), "8")

    def test_max_with_reason_clears_only_that_owner(self) -> None:
        holds.set_hold("pwa-llm", "0", reason="speed", seconds=600, owner="run:speed-1")
        self.worker_set("pwa-llm:0", "lichess")
        out = self.worker_set("pwa-llm:max", "lichess")
        self.assertEqual(self.owners("pwa-llm"), {"run:speed-1"})
        self.assertIn("still applies", out)

    def test_plain_max_keeps_run_holds(self) -> None:
        holds.set_hold("pwa-llm", "0", reason="speed", seconds=600, owner="run:speed-1")
        self.worker_set("pwa-llm:0", "lichess")
        self.worker_set("pwa-llm:50%")
        self.worker_set("pwa-llm:max")
        self.assertEqual(self.owners("pwa-llm"), {"run:speed-1"})

    def test_plain_max_with_force_clears_run_holds(self) -> None:
        holds.set_hold("pwa-llm", "0", reason="speed", seconds=600, owner="run:speed-1")
        self.worker_set("pwa-llm:0", "lichess")
        self.worker_set("pwa-llm:max", force=True)
        self.assertEqual(self.owners("pwa-llm"), set())

    def test_no_reason_is_owned_by_manual(self) -> None:
        self.worker_set("pwa-wrk:0")
        self.assertEqual(self.owners("pwa-wrk"), {"manual"})

    def test_run_hold_needs_a_lease(self) -> None:
        with self.assertRaises(SystemExit):
            holds.set_hold("pwa-llm", "0", reason="speed", seconds=None, owner="run:speed-1")

    def test_renew_extends_only_an_existing_lease(self) -> None:
        holds.set_hold("pwa-llm", "0", reason="speed", seconds=10, owner="run:speed-1")
        self.assertTrue(holds.renew_hold("pwa-llm", "run:speed-1", 3600))
        self.assertEqual([], holds.expire_holds(now=time.time() + 60))
        self.assertFalse(holds.renew_hold("pwa-llm", "run:other", 3600))

    def test_v1_file_is_migrated(self) -> None:
        self.path.write_text(json.dumps({"schema": "forge.holds.v1", "holds": {
            "pwa-llm": {"limit": "0", "reason": "lichess", "since_epoch": 0},
            "pwa-wrk": {"limit": "0", "reason": "speed benchmarking", "since_epoch": 0},
        }}))
        self.assertEqual(self.owners("pwa-llm"), {"lichess"})
        self.assertEqual(self.owners("pwa-wrk"), {"manual"})
        holds.set_hold("pwa-hak", "0", reason="x", seconds=None)
        payload = json.loads(self.path.read_text())
        self.assertEqual(payload["schema"], "forge.holds.v2")
        self.assertEqual(set(payload["holds"]["pwa-llm"]), {"lichess"})

    def test_expired_lease_is_removed(self) -> None:
        holds.set_hold("pwa-llm", "0", reason="speed", seconds=60, owner="run:speed-1")
        holds.set_hold("pwa-llm", "0", reason="lichess", seconds=None)
        self.assertEqual(["pwa-llm"], holds.expire_holds(now=time.time() + 61))
        self.assertEqual(self.owners("pwa-llm"), {"lichess"})

    def test_dead_run_hold_is_cleared(self) -> None:
        holds.set_hold("pwa-llm", "0", reason="speed", seconds=3600, owner="run:gone")
        holds.set_hold("pwa-wrk", "0", reason="speed", seconds=3600, owner="run:alive")
        removed = holds.expire_holds(run_finished=lambda run_id: run_id == "gone")
        self.assertEqual(removed, ["pwa-llm"])
        self.assertEqual(self.owners("pwa-wrk"), {"run:alive"})

    def test_worker_set_clears_dead_run_holds_first(self) -> None:
        holds.set_hold("pwa-llm", "0", reason="speed", seconds=3600, owner="run:gone")
        with mock.patch.object(holds, "_run_finished", return_value=True):
            self.worker_set("pwa-wrk:0", "lichess")
        self.assertEqual(self.owners("pwa-llm"), set())

    def test_hold_set_during_a_run_survives_its_release(self) -> None:
        owner = holds.run_owner("speed-1")
        holds.set_hold("pwa-llm", "0", reason="speed timing", seconds=600, owner=owner)
        self.worker_set("pwa-llm:0", "lichess")
        holds.clear_hold("pwa-llm", owner)
        self.assertEqual(self.owners("pwa-llm"), {"lichess"})
        self.assertEqual(holds.host_hold_limit("pwa-llm"), "0")

    def test_status_lists_every_owner(self) -> None:
        holds.set_hold("pwa-llm", "0", reason="speed timing", seconds=600, owner="run:speed-1")
        holds.set_hold("pwa-llm", "0", reason="lichess", seconds=None)
        text = "\n".join(holds.describe_holds(holds.active_owned_holds(), now=time.time()))
        self.assertIn("lichess", text)
        self.assertIn("[run:speed-1]", text)


    def test_soft_hold_steps_aside_for_another_limit(self) -> None:
        holds.set_hold("pwa-hak", "0", reason="nnue enyo-1 training", seconds=None, soft=True)
        self.assertEqual(holds.host_hold_limit("pwa-hak"), "0")
        out = self.worker_set("pwa-hak:8", "spsa")
        self.assertEqual(holds.host_hold_limit("pwa-hak"), "8")
        self.assertEqual(self.owners("pwa-hak"), {"nnue enyo-1 training", "spsa"})
        text = "\n".join(holds.describe_holds(holds.active_owned_holds()))
        self.assertIn("set aside", text)
        self.worker_set("pwa-hak:max", "spsa")
        self.assertEqual(holds.host_hold_limit("pwa-hak"), "0")
        self.assertIn("worker set: pwa-hak max 8 (spsa)", out)

    def test_soft_hold_gives_the_host_back_to_the_run(self) -> None:
        holds.set_hold("pwa-hak", "0", reason="training", seconds=None, soft=True)
        self.worker_set("pwa-hak:8", "spsa")
        self.assertTrue(workers.apply_hold_to_active_run.call_args.kwargs["add_missing"])

    def test_run_hold_does_not_set_a_soft_hold_aside(self) -> None:
        holds.set_hold("pwa-hak", "50%", reason="training", seconds=None, soft=True)
        holds.set_hold("pwa-hak", "75%", reason="speed", seconds=600, owner="run:speed-1")
        self.assertEqual(holds.host_hold_limit("pwa-hak"), "50%")

    def test_soft_needs_a_reason(self) -> None:
        args = argparse.Namespace(worker="pwa-hak:0", reason=None, duration=None, own=False, soft=True, by="t",
                                  force=False, lease_seconds=60)
        with self.assertRaises(SystemExit):
            workers.set_host_limit(args)

    def test_soft_is_forwarded_to_the_coordinator(self) -> None:
        from forge_lib.cli import build_parser

        args = build_parser().parse_args(["worker", "set", "pwa-hak:0", "--reason", "r", "--soft"])
        self.assertIn("--soft", workers.worker_control_command_args("set", args))


if __name__ == "__main__":
    unittest.main()
