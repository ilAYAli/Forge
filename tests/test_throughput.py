from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FORGE_CONFIG", os.path.join(tempfile.mkdtemp(prefix="forge-test-config-"), "config.yml"))

from forge_lib.status import process_throughput  # noqa: E402


def waves(processes: int, cycle: float, games: int, start: float, end: float) -> list[tuple[float, str, int]]:
    """Every process finishes a shard each cycle, all at the same moment."""
    events = []
    t = start + cycle
    while t <= end:
        events.extend((t, f"p{i}", games) for i in range(processes))
        t += cycle
    return events


class ProcessThroughputTests(unittest.TestCase):
    def test_synchronized_waves_give_the_true_rate_at_any_phase(self) -> None:
        # 200 slots, 2-game shards every 67 s: 200 * 2 / 67 games/s.
        events = waves(200, 67.0, 2, 0.0, 3000.0)
        true_rate = 200 * 2 / 67.0
        for now in range(1200, 3000, 7):  # crests, troughs and everything between
            rate = process_throughput(events, [f"p{i}" for i in range(200)], float(now))
            self.assertAlmostEqual(rate, true_rate, delta=true_rate * 0.02, msg=f"now={now}")

    def test_counts_only_processes_working_now(self) -> None:
        events = waves(10, 60.0, 2, 0.0, 1200.0)
        rate = process_throughput(events, [f"p{i}" for i in range(5)], 1200.0)
        self.assertAlmostEqual(rate, 5 * 2 / 60.0, places=6)

    def test_new_process_counts_at_the_typical_rate(self) -> None:
        events = waves(4, 60.0, 2, 0.0, 1200.0)
        rate = process_throughput(events, ["p0", "p1", "p2", "p3", "new"], 1200.0)
        self.assertAlmostEqual(rate, 5 * 2 / 60.0, places=6)

    def test_long_tasks_widen_the_window(self) -> None:
        # 10-minute shards: a 300 s window would hold one completion each.
        events = waves(8, 600.0, 20, 0.0, 6000.0)
        rate = process_throughput(events, [f"p{i}" for i in range(8)], 6000.0)
        self.assertAlmostEqual(rate, 8 * 20 / 600.0, places=6)

    def test_without_two_completions_there_is_no_rate(self) -> None:
        self.assertIsNone(process_throughput([(100.0, "p0", 2)], ["p0"], 120.0))
        self.assertIsNone(process_throughput([], ["p0"], 120.0))
        self.assertIsNone(process_throughput([(1.0, "p0", 2), (60.0, "p0", 2)], [], 61.0))


class SprtFieldOrderTests(unittest.TestCase):
    def test_draw_follows_games_per_minute(self) -> None:
        from unittest import mock
        from forge_lib import status

        progress = ["elo=-14.9", "ci=14.3", "llr=-4.02/690.78", "los=2.0%", "draw=35.1%",
                    "games=1895/10k", "games/min=352", "eta=23m03s"]
        summary = {"counts": {"done": 773, "fail": 0, "stale": 0}, "tasks": 4832}
        with mock.patch.object(status, "run_progress_fields", return_value=progress), \
                mock.patch.object(status, "run_state_fields", return_value=[]), \
                mock.patch.object(status, "run_speedup_field", return_value=None):
            fields = status.run_display_fields(summary)
        self.assertEqual(fields, ["elo=-14.9", "ci=14.3", "llr=-4.02/690.78", "los=2.0%",
                                  "games=1895/10k", "games/min=352", "draw=35.1%",
                                  "tasks=773/4832", "eta=23m03s"])


class HostLimitTextTests(unittest.TestCase):
    def test_hosts_with_the_same_limit_share_a_line(self) -> None:
        from forge_lib.holds import describe_holds

        hold = {"limit": "0", "reason": "time-odds match", "since_epoch": 0.0, "by": "pwa-llm"}
        holds = {host: dict(hold) for host in ("pwa-wrk", "pwa-5090", "pwa-hak")}
        holds["pwa-mbp"] = {"limit": "50%", "since_epoch": 0.0, "by": "pwa-mbp"}
        lines = describe_holds(holds, now=0.0)
        self.assertEqual(len(lines), 2)
        self.assertIn("paused: pwa-5090, pwa-hak, pwa-wrk \u2014 time-odds match, since ", lines[0] + lines[1])
        paused = next(line for line in lines if line.startswith("paused"))
        self.assertEqual(paused.count("by pwa-llm"), 1)
        self.assertTrue(any(line.startswith("limited to 50%: pwa-mbp \u2014 since ") for line in lines))

    def test_thread_budgets_say_threads(self) -> None:
        from forge_lib.holds import describe_holds

        lines = describe_holds({"pwa-wrk": {"limit": "4", "since_epoch": 0.0}}, now=0.0)
        self.assertTrue(lines[0].startswith("limited to 4 threads: pwa-wrk"))

    def test_different_reasons_stay_apart(self) -> None:
        from forge_lib.holds import describe_holds

        holds = {
            "a": {"limit": "0", "reason": "lichess", "since_epoch": 0.0},
            "b": {"limit": "0", "reason": "match", "since_epoch": 0.0},
        }
        self.assertEqual(len(describe_holds(holds, now=0.0)), 2)


class UnassignedWorkerTests(unittest.TestCase):
    def test_held_off_hosts_are_left_to_host_limits(self) -> None:
        import json
        from unittest import mock
        from forge_lib import status

        with tempfile.TemporaryDirectory() as tmp:
            configured = Path(tmp) / "workers.json"
            configured.write_text(json.dumps({"schema": "forge.workers.v1", "workers": [
                {"host": "pwa-mbp"}, {"host": "pwa-wrk"}, {"host": "pwa-llm"}]}))
            holds = {"pwa-wrk": {"limit": "0"}, "pwa-llm": {"limit": "50%"}}
            with mock.patch.object(status, "config_workers_path", return_value=configured), \
                    mock.patch("forge_lib.holds.active_holds", return_value=holds):
                rows = status.unassigned_worker_rows([])
        self.assertEqual([(row["host"], row["utilization"]) for row in rows],
                         [("pwa-llm", "max 50%"), ("pwa-mbp", "100%")])


class FilterTests(unittest.TestCase):
    def test_every_filter_is_a_whole_value_wildcard_list(self) -> None:
        import sqlite3
        from forge_lib.reports import filter_sql, parse_filter

        db = sqlite3.connect(":memory:")

        def selected(pattern: str, name: str | None, **kwargs) -> bool:
            sql, params = filter_sql("v", parse_filter(pattern, **kwargs)[1], nulls=name is None)
            return bool(db.execute(f"SELECT {sql} FROM (SELECT ? AS v)", [*params, name]).fetchone()[0])

        for pattern, name, match in (
            ("*", "reference.nn", True), ("*.nnue", "nn-1a298aa575a0.nnue", True),
            ("*.nnue", "enyo-29.0.1.nn", False), ("nn-1a", "nn-1a298aa575a0.nnue", False),
            ("nn-1a*", "nn-1a298aa575a0.nnue", True), ("NN-1A*", "nn-1a298aa575a0.nnue", True),
            ("nn-.*", "nn-1a298aa575a0.nnue", False), ("enyo_b2e0968", "enyoXb2e0968", False),
            ("enyo_b2e0968", "enyo_b2e0968", True), ("/x/y/enyo_b2e0968", "enyo_b2e0968", True),
            ("10+0.1,14+0.1", "10+0.1", True), ("10+0.1,14+0.1", "14+0.1", True),
            ("10+0.1,14+0.1", "8+2", False), ("10+0.1", "14.1+0.141", False),
            ("*,!8+2", "8+2", False), ("*,!8+2", "10+0.1", True), ("!8+2", "10+0.1", True),
            ("nn-*,!nn-0ee*", "nn-0ee0657fb25e.nnue", False), ("nn-*,!nn-0ee*", "nn-1a298aa575a0.nnue", True),
            (" 10+0.1 , 14+0.1 ", "14+0.1", True), ("", "anything", True),
        ):
            self.assertEqual(selected(pattern, name), match, (pattern, name))
        self.assertTrue(selected("*", None))
        self.assertFalse(selected("10+0.1", None))
        self.assertEqual("10+0.1,!8+2", parse_filter(" 10+0.1 , ! 8+2 ", basename=False)[0])


if __name__ == "__main__":
    unittest.main()
