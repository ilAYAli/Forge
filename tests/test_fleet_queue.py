"""Fleet runs on different hosts start at once; never two on one host."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import status, workers  # noqa: E402


def summary(name: str, *, running: int = 0, pending: int = 0, take: bool = False,
            manifest: Path | None = None, **extra: object) -> dict[str, object]:
    return {
        "run": name,
        "tasks": running + pending,
        "counts": {"done": 0, "fail": 0, "running": running, "claimed": 0, "stale": 0, "pending": pending},
        "manifest_payload": {"name": name, **({"take_hosts": True} if take else {})},
        **({"manifest": str(manifest)} if manifest else {}),
        **extra,
    }


class FleetTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    def run_dir(self, name: str, hosts: list[str]) -> Path:
        run = self.root / name
        run.mkdir()
        workers.write_json(run / "workers.json", {
            "schema": "forge.workers.v1",
            "workers": [{"host": host, "utilization": "100%", "slots": 4} for host in hosts],
        })
        return run / "manifest.json"

    def plan(self, run: str, summaries: list[dict[str, object]], **kwargs: object) -> tuple[list[str], dict[str, str]]:
        blockers, busy = workers.fleet_launch_plan(run, summaries, **kwargs)  # type: ignore[arg-type]
        return [str(item["run"]) for item in blockers], busy


class FleetLaunchPlanTests(FleetTestCase):
    def playing(self) -> dict[str, object]:
        return summary("sprt-purple", running=8, manifest=self.run_dir("sprt-purple", ["pwa-5090", "pwa-mbp0", "pwa-wsl"]))

    def test_a_run_on_other_hosts_starts_at_once(self) -> None:
        self.assertEqual(([], {}), self.plan("sprt-enyo", [self.playing()], hosts={"pwa-wrk", "pwa-hak"}))

    def test_a_run_that_shares_some_hosts_starts_without_them(self) -> None:
        self.assertEqual(
            ([], {"pwa-5090": "sprt-purple", "pwa-wsl": "sprt-purple"}),
            self.plan("sprt-enyo", [self.playing()], hosts={"pwa-wrk", "pwa-hak", "pwa-5090", "pwa-wsl"}),
        )

    def test_a_run_whose_hosts_are_all_in_use_waits(self) -> None:
        self.assertEqual((["sprt-purple"], {}), self.plan("sprt-enyo", [self.playing()], hosts={"pwa-5090"}))

    def test_unknown_hosts_keep_the_old_fifo(self) -> None:
        self.assertEqual((["sprt-a"], {}), self.plan("sprt-b", [summary("sprt-a", running=4)], hosts={"pwa-wrk"}))
        self.assertEqual((["sprt-a"], {}), self.plan("sprt-b", [summary("sprt-a", running=4)]))

    def test_an_earlier_queued_run_on_a_shared_host_keeps_its_turn(self) -> None:
        summaries = [
            self.playing(),
            summary("sprt-first", pending=10, queue={"requested_epoch": 1.0},
                    manifest=self.run_dir("sprt-first", ["pwa-5090", "pwa-wrk"])),
            summary("sprt-second", pending=10, queue={"requested_epoch": 2.0},
                    manifest=self.run_dir("sprt-second", ["pwa-wrk", "pwa-hak"])),
        ]
        self.assertEqual((["sprt-first"], {}), self.plan("sprt-second", summaries))
        # The earlier run is not blocked by the later one; it starts on pwa-wrk.
        self.assertEqual(([], {"pwa-5090": "sprt-purple"}), self.plan("sprt-first", summaries))

    def test_an_earlier_queued_run_on_other_hosts_does_not_block(self) -> None:
        summaries = [
            self.playing(),
            summary("sprt-first", pending=10, queue={"requested_epoch": 1.0},
                    manifest=self.run_dir("sprt-first", ["pwa-5090"])),
            summary("sprt-second", pending=10, queue={"requested_epoch": 2.0},
                    manifest=self.run_dir("sprt-second", ["pwa-hak"])),
        ]
        self.assertEqual(([], {}), self.plan("sprt-second", summaries))
        self.assertEqual((["sprt-purple"], {}), self.plan("sprt-first", summaries))

    def test_runs_that_take_hosts_are_left_to_holds(self) -> None:
        summaries = [summary("train", running=1, take=True, manifest=self.run_dir("train", ["pwa-5090"]))]
        self.assertEqual(([], {}), self.plan("sprt-enyo", summaries, hosts={"pwa-5090"}))
        self.assertEqual({}, workers.fleet_hosts_in_use(summaries, exclude="sprt-enyo"))

    def test_hosts_in_use_skip_finished_runs_and_the_run_itself(self) -> None:
        done = summary("sprt-old", manifest=self.run_dir("sprt-old", ["pwa-hak"]))
        self.assertEqual({}, workers.fleet_hosts_in_use([done, self.playing()], exclude="sprt-purple"))


class DeferredHostTests(FleetTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.manifest = self.run_dir("sprt-enyo", ["pwa-wrk", "pwa-5090"])
        self.live: list[dict[str, object]] = []
        for patcher in (
            mock.patch.object(workers, "run_dir_for_name", side_effect=lambda name: self.root / name),
            mock.patch.object(workers, "scheduler_lock", side_effect=lambda: contextlib.nullcontext()),
            mock.patch.object(workers, "load_live_run_summaries", side_effect=lambda **_: self.live),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def hosts(self) -> list[str]:
        return [record["host"] for record in workers.read_json(self.manifest.parent / "workers.json")["workers"]]

    def defer(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            workers.defer_run_hosts(self.manifest.parent, {"pwa-5090": "sprt-purple"}, label="queue")
        self.assertIn("starts without pwa-5090 (in use by sprt-purple)", out.getvalue())

    def test_deferring_takes_the_host_out_of_the_snapshot(self) -> None:
        self.defer()
        self.assertEqual(["pwa-wrk"], self.hosts())
        self.assertEqual(["pwa-5090"], list(workers.read_deferred_hosts(self.manifest.parent)))

    def test_a_host_in_use_is_not_reserved(self) -> None:
        self.defer()
        self.live = [summary("sprt-purple", running=4, manifest=self.run_dir("sprt-purple", ["pwa-5090"]))]
        record = workers.read_deferred_hosts(self.manifest.parent)["pwa-5090"]
        self.assertFalse(workers.reserve_fleet_host("sprt-enyo", record, lease_seconds=60))
        self.assertEqual(["pwa-wrk"], self.hosts())

    def test_a_freed_host_joins_once(self) -> None:
        self.defer()
        with mock.patch.object(workers.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            follower = workers.DeferredHostFollower("sprt-enyo", lease_seconds=60)
            follower.follow(can_launch=True, now=100.0)
            follower.follow(can_launch=True, now=500.0)
        self.assertEqual(["pwa-wrk", "pwa-5090"], self.hosts())
        self.assertEqual({}, workers.read_deferred_hosts(self.manifest.parent))
        self.assertEqual(1, run.call_count)
        self.assertEqual(["worker", "set", "pwa-5090:100%", "sprt-enyo", "--no-notify"], run.call_args.args[0][2:])

    def test_the_follower_waits_while_the_host_is_in_use_and_while_it_may_not_launch(self) -> None:
        self.defer()
        self.live = [summary("sprt-purple", running=4, manifest=self.run_dir("sprt-purple", ["pwa-5090"]))]
        with mock.patch.object(workers.subprocess, "run") as run:
            follower = workers.DeferredHostFollower("sprt-enyo", lease_seconds=60)
            follower.follow(can_launch=False, now=100.0)
            follower.follow(can_launch=True, now=100.0)
        run.assert_not_called()
        self.assertEqual(["pwa-wrk"], self.hosts())

    def test_a_lifted_limit_does_not_give_a_fleet_run_a_host_in_use(self) -> None:
        workers.write_json(self.manifest, {"name": "sprt-enyo", "tasks": []})
        self.live = [summary("sprt-purple", running=4, manifest=self.run_dir("sprt-purple", ["pwa-hak"]))]
        with mock.patch.object(workers, "materialized_run_paths",
                               return_value=(self.manifest.parent, self.manifest, self.manifest.parent / "workers.json")), \
                mock.patch.object(workers, "load_workers", return_value=[{"host": "pwa-hak"}]), \
                mock.patch.object(workers, "default_workers_path", return_value=Path("workers.json")), \
                mock.patch.object(workers.subprocess, "run") as run, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            rc = workers.apply_hold_to_active_run("pwa-hak", force=False, lease_seconds=60, label="wait",
                                                  add_missing=True, run_name="sprt-enyo")
        self.assertEqual(0, rc)
        run.assert_not_called()
        self.assertIn("another run plays on pwa-hak", out.getvalue())
        self.assertEqual(["pwa-hak"], list(workers.read_deferred_hosts(self.manifest.parent)))


    def test_an_excluded_host_never_joins(self) -> None:
        workers.record_excluded_hosts(self.manifest.parent, ["pwa-llm"])
        workers.record_excluded_hosts(self.manifest.parent, ["pwa-mbp"])
        self.assertEqual({"pwa-llm", "pwa-mbp"}, workers.run_excluded_hosts(self.manifest.parent))
        workers.write_json(self.manifest, {"name": "sprt-enyo", "tasks": []})
        with mock.patch.object(workers, "materialized_run_paths",
                               return_value=(self.manifest.parent, self.manifest, self.manifest.parent / "workers.json")), \
                mock.patch.object(workers, "load_workers", return_value=[{"host": "pwa-llm"}, {"host": "pwa-mbp"}]), \
                mock.patch.object(workers, "default_workers_path", return_value=Path("workers.json")), \
                mock.patch.object(workers.subprocess, "run") as run, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            for host in ("pwa-llm", "pwa-mbp"):
                self.assertEqual(0, workers.apply_hold_to_active_run(
                    host, force=False, lease_seconds=60, label="wait", add_missing=True, run_name="sprt-enyo"))
        run.assert_not_called()
        self.assertIn("pwa-llm is excluded from sprt-enyo", out.getvalue())
        self.assertEqual(["pwa-wrk", "pwa-5090"], self.hosts())
        self.assertEqual({}, workers.read_deferred_hosts(self.manifest.parent))

    def test_an_excluded_host_is_not_shown_as_limited(self) -> None:
        workers.record_excluded_hosts(self.manifest.parent, ["pwa-llm"])
        held = {"pwa-llm": {"limit": "4", "reason": "taken by train"}, "pwa-wrk": {"limit": "0"}}
        with mock.patch("forge_lib.holds.active_holds", return_value=held), \
                mock.patch("forge_lib.capacity.read_cached_hardware", return_value=None), \
                mock.patch("forge_lib.cloud.problem_texts", return_value=[]):
            lines = status.run_limit_lines({"manifest": str(self.manifest)})
        self.assertEqual(1, len(lines))
        self.assertIn("pwa-wrk", lines[0])

    def test_an_excluded_host_in_the_run_still_follows_a_new_limit(self) -> None:
        workers.record_excluded_hosts(self.manifest.parent, ["pwa-wrk"])  # e.g. added by hand
        workers.write_json(self.manifest, {"name": "sprt-enyo", "tasks": []})
        with mock.patch.object(workers, "materialized_run_paths",
                               return_value=(self.manifest.parent, self.manifest, self.manifest.parent / "workers.json")), \
                mock.patch.object(workers.subprocess, "run", return_value=mock.Mock(returncode=0)) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            workers.apply_hold_to_active_run("pwa-wrk", force=True, lease_seconds=60, label="worker set",
                                             add_missing=False, run_name="sprt-enyo")
        self.assertEqual(["worker", "set", "pwa-wrk:100%", "sprt-enyo"], run.call_args.args[0][2:6])

    def test_naming_the_run_and_host_ends_the_exclusion(self) -> None:
        workers.record_excluded_hosts(self.manifest.parent, ["pwa-hak", "pwa-llm"])
        workers.unexclude_host(self.manifest.parent, "pwa-hak")
        self.assertEqual({"pwa-llm"}, workers.run_excluded_hosts(self.manifest.parent))
        workers.unexclude_host(self.manifest.parent, "pwa-llm")
        self.assertFalse((self.manifest.parent / workers.EXCLUDED_HOSTS_NAME).exists())

class TasksFieldTests(unittest.TestCase):
    def test_skipped_tasks_are_not_shown_as_played(self) -> None:
        stopped = {"tasks": 5000, "counts": {"done": 4223}, "stop": {"reason": "aggregate_sprt_decision", "skipped_tasks": 3196}}
        self.assertEqual(["tasks=1027/5000", "skipped=3196"], status.tasks_fields(stopped))

    def test_a_run_without_skips_is_unchanged(self) -> None:
        self.assertEqual(["tasks=12/50"], status.tasks_fields({"tasks": 50, "counts": {"done": 12}}))


if __name__ == "__main__":
    unittest.main()
