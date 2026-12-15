from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forge_lib import catch_up, holds, workers  # noqa: E402


class LimitFollowerTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.added: list[str] = []
        self.rc = 0
        for patcher in (
            mock.patch.object(holds, "holds_path", return_value=self.root / "holds.json"),
            mock.patch.object(catch_up, "start_due"),
            mock.patch.object(workers, "run_dir_for_name", return_value=self.root),
            mock.patch.object(workers, "apply_hold_to_active_run", side_effect=self.add),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.now = 1000.0
        self.monitor = self.new_monitor()

    def new_monitor(self) -> workers.LimitFollower:
        return workers.LimitFollower("r", lease_seconds=60)

    def add(self, host: str, **kwargs: object) -> int:
        self.assertEqual((kwargs["run_name"], kwargs["add_missing"]), ("r", True))
        self.added.append(host)
        return self.rc

    def tick(self, seconds: float = 0.0, *, can_launch: bool = True) -> list[str]:
        self.now += seconds
        self.added.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            self.monitor.follow(can_launch=can_launch, now=self.now)
        return list(self.added)

    def test_a_released_host_joins_once(self) -> None:
        holds.set_hold("a", "0", reason="training", seconds=None)
        self.assertEqual(self.tick(), [])
        holds.clear_hold("a")
        self.assertEqual(self.tick(30), [])  # the releasing command's own try
        self.assertEqual(self.tick(30), ["a"])
        self.assertEqual(self.tick(300), [])

    def test_a_host_that_is_not_ready_is_tried_again(self) -> None:
        holds.set_hold("a", "0", reason="training", seconds=None)
        self.tick()
        holds.clear_hold("a")
        self.rc = 1  # still building the engine it missed
        self.tick(30)
        self.assertEqual(self.tick(30), ["a"])
        self.assertEqual(self.tick(30), [])
        self.rc = 0
        self.assertEqual(self.tick(90), ["a"])
        self.assertEqual(self.tick(300), [])

    def test_gives_up_on_a_host_that_never_joins(self) -> None:
        holds.set_hold("a", "0", reason="training", seconds=None)
        self.tick()
        holds.clear_hold("a")
        self.rc = 1
        tries = sum(len(self.tick(150)) for _ in range(40))
        self.assertEqual(tries, workers.LimitFollower.MAX_ATTEMPTS)

    def test_an_expiry_another_command_cleaned_up_still_counts(self) -> None:
        holds.set_hold("a", "0", reason="speed", seconds=60)
        self.tick()
        with mock.patch.object(holds.time, "time", return_value=holds.time.time() + 61):
            self.assertEqual(holds.expire_holds(), ["a"])
        self.tick(30)
        self.assertEqual(self.tick(30), ["a"])

    def test_an_expiry_it_finds_itself_is_applied_at_once(self) -> None:
        with mock.patch.object(holds, "expire_holds", return_value=["a"]):
            self.assertEqual(self.tick(), ["a"])

    def test_a_raised_limit_is_applied_and_a_lowered_one_is_not(self) -> None:
        holds.set_hold("a", "0", reason="training", seconds=None)
        holds.set_hold("a", "50%", reason="lichess", seconds=None)
        self.tick()
        holds.clear_hold("a", "training")
        self.tick(30)
        self.assertEqual(self.tick(30), ["a"])
        holds.set_hold("a", "25%", reason="lichess", seconds=None)
        self.tick(30)
        self.assertEqual(self.tick(60), [])

    def test_waits_while_the_run_stops_and_drops_a_host_paused_again(self) -> None:
        holds.set_hold("a", "0", reason="training", seconds=None)
        self.tick()
        holds.clear_hold("a")
        self.tick(30)
        self.assertEqual(self.tick(60, can_launch=False), [])
        holds.set_hold("a", "0", reason="speed", seconds=None)
        self.tick(30)
        self.assertEqual(self.tick(60), [])

    def test_a_restarted_monitor_remembers_the_limit(self) -> None:
        holds.set_hold("a", "0", reason="training", seconds=None)
        self.tick()
        holds.clear_hold("a")
        self.monitor = self.new_monitor()
        self.tick(30)
        self.assertEqual(self.tick(30), ["a"])


if __name__ == "__main__":
    unittest.main()
