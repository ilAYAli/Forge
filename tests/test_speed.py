from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import holds, speed  # noqa: E402


def bench_avg_output(times: list[float]) -> str:
    lines = [f"run {i + 1:2d}: {t:8.6f} sec  {1.0:10.2f} Mnps" for i, t in enumerate(times)]
    return "\n".join(lines) + "\n\nengine: 3000000 nodes\n"


def done_host(gains: list[float], set_index: int = 0) -> dict:
    return {"state": "done", "rounds": [{"index": i, "set": set_index, "gain": g} for i, g in enumerate(gains)]}


class TempRunsDir(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        patcher = mock.patch.dict(os.environ, {"FORGE_RUNS_DIR": self.dir.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.assertEqual(Path(self.dir.name), speed.runs_dir())


class SpeedHoldTests(TempRunsDir):
    def write_state(self, name: str, status: str, pid: int) -> None:
        run_dir = speed.speed_run_dir(name)
        run_dir.mkdir(parents=True)
        speed.write_json(run_dir / speed.STATE_NAME, {
            "name": name, "status": status, "driver": {"pid": pid, "host": speed.socket.gethostname()},
        })

    def test_a_live_speed_run_keeps_its_hold(self) -> None:
        self.write_state("live", "running", os.getpid())
        holds.set_hold("pwa-wrk", "0", reason="speed live", seconds=600, owner="run:live")
        self.assertEqual(holds.expire_holds(), [])
        self.assertIn("run:live", holds.active_owned_holds()["pwa-wrk"])

    def test_hold_of_a_finished_or_vanished_speed_run_is_cleared(self) -> None:
        self.write_state("finished", "done", os.getpid())
        self.write_state("crashed", "running", 2**22 + 12345)
        holds.set_hold("pwa-wrk", "0", reason="speed finished", seconds=600, owner="run:finished")
        holds.set_hold("pwa-hak", "0", reason="speed crashed", seconds=600, owner="run:crashed")
        holds.set_hold("pwa-hak", "0", reason="lichess", seconds=None)
        self.assertEqual(sorted(holds.expire_holds()), ["pwa-hak", "pwa-wrk"])
        self.assertEqual({host: set(owned) for host, owned in holds.active_owned_holds().items()},
                         {"pwa-hak": {"lichess"}})


class VerdictTests(unittest.TestCase):
    def test_parsers(self) -> None:
        self.assertEqual(speed.parse_bench_avg_times(bench_avg_output([1.5, 1.25])), [1.5, 1.25])
        self.assertEqual(speed.parse_bench_nodes("Total time (ms): 10\nNodes searched: 1234\nNodes/second: 5\n"), 1234)
        self.assertEqual(speed.round_order(0), ("ref", "cand"))
        self.assertEqual(speed.round_order(1), ("cand", "ref"))

    def test_gain(self) -> None:
        gain = speed.round_gain(speed.time_summary([1.01]), speed.time_summary([1.0]))
        self.assertAlmostEqual(gain, 1.0)

    def test_fail_on_one_slow_host_even_with_a_positive_mean(self) -> None:
        verdict = speed.run_verdict({"a": done_host([2.0, 2.0, 2.0]), "b": done_host([-0.5, -0.4, -0.45])})
        self.assertEqual(verdict["verdict"], "fail")

    def test_inconsistent(self) -> None:
        arm = done_host([0.03, 1.8, -0.9])
        self.assertFalse(speed.host_consistent(arm))
        self.assertEqual(speed.run_verdict({"arm": arm})["verdict"], "inconsistent")

    def test_dead_band_sign_flip_is_consistent(self) -> None:
        intel = done_host([0.35, 0.17, 0.04])
        self.assertTrue(speed.host_consistent(intel))
        self.assertTrue(speed.gains_consistent([0.35, 0.17, -0.05]))
        self.assertEqual(speed.run_verdict({"intel": intel})["verdict"], "pass")

    def test_rerun_rounds_decide(self) -> None:
        host = {"state": "done", "rounds": [
            {"index": 0, "set": 0, "gain": 1.0}, {"index": 1, "set": 0, "gain": -1.0},
            {"index": 2, "set": 1, "gain": 0.4}, {"index": 3, "set": 1, "gain": 0.3},
        ]}
        self.assertTrue(speed.host_consistent(host))
        self.assertAlmostEqual(speed.host_mean_gain(host), 0.35)

    def test_no_gain_and_pass(self) -> None:
        self.assertEqual(speed.run_verdict({"a": done_host([-0.05, 0.02, -0.08])})["verdict"], "no gain")
        self.assertEqual(speed.run_verdict({"a": done_host([0.5, 0.4, 0.6])})["verdict"], "pass")

    def test_skipped_hosts_do_not_count(self) -> None:
        verdict = speed.run_verdict({"a": done_host([0.5, 0.4]), "b": {"state": "skipped", "rounds": []}})
        self.assertEqual(verdict["verdict"], "pass")
        self.assertIsNone(speed.run_verdict({"b": {"state": "skipped", "rounds": []}})["verdict"])

    def test_an_unpinned_host_warns_but_does_not_decide(self) -> None:
        pinned = {**done_host([0.5, 0.4, 0.6]), "pinned": 5, "platform": "Linux"}
        mac = {**done_host([2.8, -1.5, -0.5]), "pinned": None, "platform": "Darwin"}
        verdict = speed.run_verdict({"wrk": pinned, "mbp0": mac})
        self.assertEqual(verdict["verdict"], "pass")
        self.assertIn("mbp0 (unpinned) inconsistent, not counted", verdict["detail"])
        self.assertEqual(speed.run_verdict({"mbp0": mac})["verdict"], "inconsistent")  # nothing else timed

    def test_node_mismatch_fails(self) -> None:
        verdict = speed.run_verdict({"a": done_host([0.5]), "b": {"state": "failed", "failure": "node mismatch"}})
        self.assertEqual(verdict["verdict"], "fail")

    def test_graph_has_one_series_per_host_and_reference_lines(self) -> None:
        state = {"rounds": 3, "host_order": ["pwa-llm", "pwa-wrk"], "hosts": {
            "pwa-llm": done_host([0.4, 0.2, 0.3]), "pwa-wrk": {"state": "waiting", "detail": "waiting: load 2.00", "rounds": []},
        }}
        graph = speed.speed_gain_graph(state)
        self.assertEqual([s["name"] for s in graph["series"]], ["pwa-llm", "pwa-wrk"])
        self.assertEqual([p["x"] for p in graph["series"][0]["points"]], [1, 2, 3])
        self.assertAlmostEqual(graph["series"][0]["elo"], 0.225, places=1)
        self.assertIsNone(graph["series"][1]["elo"])
        self.assertEqual(graph["band"], [-0.1, 0.1])
        self.assertIn({"y": -0.3, "style": "dashed"}, graph["lines"])
        self.assertIn("est. Elo", graph["series"][0]["label"])


class FakeHost:
    """A host's shell: answers the commands the driver sends."""

    def __init__(self, *, ref_time: float = 1.01, cand_time: float = 1.0, nodes: tuple[int, int] = (100, 100),
                 missing: bool = False, load: float = 0.1, on_time: callable | None = None) -> None:
        self.ref_time, self.cand_time, self.nodes = ref_time, cand_time, nodes
        self.missing, self.load, self.on_time = missing, load, on_time
        self.timed = 0

    def __call__(self, script: str, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
        out = ""
        if script.startswith("for f in"):
            out = ("missing: x\n" if self.missing else "") + "Linux\n"
        elif "getloadavg" in script:
            out = f"{self.load}\n"
        elif script.endswith(" bench"):
            nodes = self.nodes[0] if "engines/ref_engine" in script else self.nodes[1]
            out = f"Total time (ms): 10\nNodes searched: {nodes}\nNodes/second: 1\n"
        elif "bench_avg.py" in script and "--nodes" in script:
            self.timed += 1
            if self.on_time:
                self.on_time(self.timed)
            t = self.ref_time if "engines/ref_engine" in script else self.cand_time
            out = bench_avg_output([t, t, t])
        return subprocess.CompletedProcess(["sh"], 0, stdout=out, stderr="")


class RunMaker(TempRunsDir):
    def make_run(self, hosts: list[str], **extra: object) -> Path:
        script = Path(self.dir.name) / "bench_avg.py"
        script.write_text("print('bench')\n")
        args = argparse.Namespace(
            hosts=",".join(hosts), reference="ref_engine", candidate="cand_engine", nodes=1000, runs=3, rounds=3,
            max_wait="1h", subject="test", bench_script=str(script),
        )
        for key, value in extra.items():
            setattr(args, key, value)
        with mock.patch.object(speed, "worker_record", side_effect=lambda host: {"host": host, "speed_core": 5}):
            return speed.create_speed_run(args)


class DriverTests(RunMaker):
    def driver(self, run_dir: Path, shells: dict[str, FakeHost], **kwargs: object) -> speed.SpeedDriver:
        defaults = dict(shell_for=lambda host: shells[host], busy_tasks=lambda host: 0, apply=lambda host: None,
                        sleep=lambda seconds: None, poll_seconds=0)
        defaults.update(kwargs)
        driver = speed.SpeedDriver(run_dir, **defaults)
        return driver

    def test_a_full_run_passes_and_releases_its_holds(self) -> None:
        run_dir = self.make_run(["pwa-llm", "pwa-wrk"])
        driver = self.driver(run_dir, {"pwa-llm": FakeHost(), "pwa-wrk": FakeHost()})
        self.assertEqual(driver.run(), 0)
        state = speed.load_state(run_dir)
        self.assertEqual(state["status"], "done")
        self.assertEqual(state["verdict"]["verdict"], "pass")
        self.assertEqual(len(state["hosts"]["pwa-llm"]["rounds"]), 3)
        self.assertEqual(state["hosts"]["pwa-llm"]["pinned"], 5)
        self.assertAlmostEqual(state["hosts"]["pwa-llm"]["rounds"][0]["gain"], 1.0)
        self.assertEqual(state["hosts"]["pwa-llm"]["rounds"][1]["order"], ["cand", "ref"])
        self.assertEqual(holds.active_owned_holds(), {})
        self.assertIn("pass", speed.format_report(state))

    def test_hold_set_by_someone_else_during_timing_stays(self) -> None:
        run_dir = self.make_run(["pwa-llm"], rounds=1)

        def lichess_starts(count: int) -> None:
            if count == 1:
                holds.set_hold("pwa-llm", "0", reason="lichess", seconds=None)

        host = FakeHost(on_time=lichess_starts)
        waits = []

        def sleep(seconds: float) -> None:
            # Lichess finishes its game while the run waits, but its plain host:max comes later.
            waits.append(seconds)
            if len(waits) == 1:
                holds.clear_hold("pwa-llm", "lichess")

        driver = self.driver(run_dir, {"pwa-llm": host}, sleep=sleep)
        self.assertEqual(driver.run(), 0)
        state = speed.load_state(run_dir)
        self.assertEqual(len(state["hosts"]["pwa-llm"]["rounds"]), 1)
        self.assertGreaterEqual(host.timed, 4)  # the round lichess interrupted was timed again

    def test_other_owner_still_holds_after_the_run(self) -> None:
        run_dir = self.make_run(["pwa-llm"], rounds=1)
        host = FakeHost(on_time=lambda count: count == 2 and holds.set_hold(
            "pwa-llm", "0", reason="lichess", seconds=None))
        # Lichess stays: the round is never accepted and the wait runs out.
        clock = iter(range(0, 10**9, 4000))
        driver = self.driver(run_dir, {"pwa-llm": host}, now=lambda: float(next(clock)))
        driver.state["created_epoch"] = 0.0
        driver.run()
        self.assertEqual(set(holds.active_owned_holds()["pwa-llm"]), {"lichess"})
        self.assertEqual(speed.load_state(run_dir)["hosts"]["pwa-llm"]["state"], "skipped")

    def test_cancel_releases_its_holds(self) -> None:
        run_dir = self.make_run(["pwa-llm"])
        driver = None

        def cancel_during_timing(count: int) -> None:
            self.assertIn("pwa-llm", holds.active_owned_holds())
            driver.cancel.set()

        driver = self.driver(run_dir, {"pwa-llm": FakeHost(on_time=cancel_during_timing)})
        driver.run()
        state = speed.load_state(run_dir)
        self.assertEqual(state["status"], "cancelled")
        self.assertEqual(state["hosts"]["pwa-llm"]["state"], "cancelled")
        self.assertEqual(holds.active_owned_holds(), {})

    def test_node_mismatch_fails_that_host_only(self) -> None:
        run_dir = self.make_run(["pwa-llm", "pwa-wrk"])
        driver = self.driver(run_dir, {"pwa-llm": FakeHost(nodes=(100, 101)), "pwa-wrk": FakeHost()})
        driver.run()
        state = speed.load_state(run_dir)
        self.assertEqual(state["hosts"]["pwa-llm"]["state"], "failed")
        self.assertIn("node mismatch", state["hosts"]["pwa-llm"]["detail"])
        self.assertEqual(state["hosts"]["pwa-wrk"]["state"], "done")
        self.assertEqual(state["verdict"]["verdict"], "fail")

    def test_max_wait_skips_a_busy_host(self) -> None:
        run_dir = self.make_run(["pwa-llm", "pwa-wrk"], max_wait="1m")
        clock = {"t": time.time()}

        def sleep(seconds: float) -> None:
            clock["t"] += 30

        busy = lambda host: 2 if host == "pwa-wrk" else 0  # noqa: E731
        driver = self.driver(run_dir, {"pwa-llm": FakeHost(), "pwa-wrk": FakeHost()},
                             busy_tasks=busy, sleep=sleep, now=lambda: clock["t"])
        driver.run()
        state = speed.load_state(run_dir)
        self.assertEqual(state["hosts"]["pwa-wrk"]["state"], "skipped")
        self.assertEqual(state["verdict"]["verdict"], "pass")
        self.assertIn("skipped: busy", speed.format_report(state))

    def test_missing_binary_stops_before_anything_is_held(self) -> None:
        run_dir = self.make_run(["pwa-llm", "pwa-wrk"])
        driver = self.driver(run_dir, {"pwa-llm": FakeHost(), "pwa-wrk": FakeHost(missing=True)})
        self.assertEqual(driver.run(), 1)
        state = speed.load_state(run_dir)
        self.assertEqual(state["status"], "failed")
        self.assertIn("pwa-wrk", state["error"])
        self.assertEqual(holds.active_owned_holds(), {})

    def test_inconsistent_host_is_run_again(self) -> None:
        run_dir = self.make_run(["pwa-llm"], rounds=2)
        times = iter([1.02, 1.0, 1.02, 1.0, 1.01, 1.0, 1.0, 1.01])  # +2%, -2%, then +1%, +1%

        class Flip(FakeHost):
            def __call__(self, script: str, timeout: float | None = None):
                if "bench_avg.py" in script and "--nodes" in script:
                    t = next(times)
                    return subprocess.CompletedProcess(["sh"], 0, stdout=bench_avg_output([t]), stderr="")
                return super().__call__(script, timeout)

        driver = self.driver(run_dir, {"pwa-llm": Flip()})
        driver.run()
        host = speed.load_state(run_dir)["hosts"]["pwa-llm"]
        self.assertTrue(host["rerun"])
        self.assertEqual(len(host["rounds"]), 4)
        self.assertTrue(speed.host_consistent(host))


class LaunchTests(RunMaker):
    def test_speed_drive_is_not_turned_into_forge_sh(self) -> None:
        from forge_lib.cli import build_parser, expand_implicit_command

        self.assertEqual(expand_implicit_command(["speed-drive", "x"]), ["speed-drive", "x"])
        self.assertEqual(build_parser().parse_args(["speed-drive", "x"]).run_dir, "x")

    def test_missing_builds_stop_forge_speed_before_a_run_exists(self) -> None:
        shells = {"pwa-llm": FakeHost(), "pwa-wrk": FakeHost(missing=True)}
        with self.assertRaises(SystemExit) as raised:
            speed.preflight(["pwa-llm", "pwa-wrk"], ["ref_engine", "cand_engine"], shell_for=lambda h: shells[h])
        self.assertIn("pwa-wrk: missing", str(raised.exception))
        self.assertNotIn("pwa-llm", str(raised.exception))
        self.assertEqual(speed.speed_run_names(), [])
        speed.preflight(["pwa-llm"], ["ref_engine", "cand_engine"], shell_for=lambda h: shells[h])

    def test_a_dead_driver_marks_the_run_failed(self) -> None:
        run_dir = self.make_run(["pwa-llm"])
        state = speed.load_state(run_dir)
        state["status"] = "running"
        state["driver"] = {"pid": 2**22 + 12345, "host": speed.socket.gethostname()}
        speed.write_json(run_dir / speed.STATE_NAME, state)
        [payload] = speed.speed_status_payloads()
        self.assertEqual(payload["status"], "failed")
        self.assertIn("driver.log", payload["error"])
        self.assertEqual(speed.load_state(run_dir)["hosts"]["pwa-llm"]["state"], "error")
        self.assertIn("driver exited", speed.format_report(speed.load_state(run_dir)))

    def test_a_driver_that_never_started_is_noticed_after_the_grace(self) -> None:
        run_dir = self.make_run(["pwa-llm"])
        self.assertEqual(speed.checked_state(run_dir)["status"], "starting")
        (run_dir / speed.DRIVER_PID_NAME).write_text(f"{os.getpid()}\n")
        state = speed.load_state(run_dir)
        state["created_epoch"] = 0
        speed.write_json(run_dir / speed.STATE_NAME, state)
        self.assertEqual(speed.checked_state(run_dir)["status"], "starting")  # its pid lives
        (run_dir / speed.DRIVER_PID_NAME).unlink()
        self.assertEqual(speed.checked_state(run_dir)["status"], "failed")


FAKE_ENGINE = """#!/bin/sh
# Answers what forge speed asks: `bench` and a fixed-node search.
if [ "$1" = bench ]; then
  printf 'Total time (ms): 10\\nNodes searched: 4242\\nNodes/second: 1\\n'
  exit 0
fi
cat >/dev/null
"""

FAKE_BENCH_AVG = """import sys
seconds = 1.01 if sys.argv[1].endswith("ref") else 1.0
for i in range(int(sys.argv[-1])):
    print(f"run {i + 1:2d}: {seconds:8.6f} sec  {1.0:10.2f} Mnps")
"""


class WorkerRecordTests(TempRunsDir):
    def test_speed_settings_come_from_workers_json(self) -> None:
        path = Path(self.dir.name) / "workers.json"
        path.write_text(json.dumps({"schema": "forge.workers.v1", "workers": [
            {"host": "pwa-wrk", "speed_core": 2, "speed_load_max": 1.5}, {"host": "pwa-hak"},
        ]}))
        with mock.patch("forge_lib.workers.default_workers_path", return_value=path):
            self.assertEqual(speed.worker_record("pwa-wrk")["speed_core"], 2)
            self.assertEqual(speed.worker_record("pwa-wrk")["speed_load_max"], 1.5)
            self.assertNotIn("speed_core", speed.worker_record("pwa-hak"))


class SubprocessTests(unittest.TestCase):
    def test_forge_speed_runs_end_to_end_through_forge_py(self) -> None:
        """Start the run and its driver as forge.py processes, as on the coordinator.

        Everything lives under a temporary $HOME, so the command line hands the
        driver its run directory as ~/... (which once crashed it).
        """
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            for name in ("ref", "cand"):
                engine = home / "engines" / name
                engine.parent.mkdir(parents=True, exist_ok=True)
                engine.write_text(FAKE_ENGINE)
                engine.chmod(0o755)
            bench = home / "bench_avg.py"
            bench.write_text(FAKE_BENCH_AVG)
            workers = home / ".config" / "forge" / "workers.json"
            workers.parent.mkdir(parents=True)
            workers.write_text(json.dumps({"schema": "forge.workers.v1", "workers": [
                {"host": "localhost", "local": True, "speed_load_max": None},
            ]}))
            env = {key: value for key, value in os.environ.items() if not key.startswith("FORGE_")}
            env.update({
                "HOME": str(home), "FORGE_RUNS_DIR": str(home / "runs"),
                "FORGE_CONFIG": str(workers.parent / "config.yml"),
                "FORGE_DISABLE_COORDINATOR_DISPATCH": "1", "FORGE_COORDINATOR_RUNS": "",
            })
            started = subprocess.run(
                [sys.executable, str(repo / "forge.py"), "speed", "--hosts", "localhost",
                 "--reference", str(home / "engines" / "ref"), "--candidate", str(home / "engines" / "cand"),
                 "--nodes", "1000", "--runs", "2", "--rounds", "2", "--bench-script", str(bench)],
                env=env, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(started.returncode, 0, started.stdout + started.stderr)
            [run_dir] = (home / "runs" / speed.SPEED_DIR_NAME).iterdir()
            deadline = time.time() + 120
            state = {}
            while time.time() < deadline:
                state = json.loads((run_dir / speed.STATE_NAME).read_text())
                if state.get("status") in speed.FINISHED_RUN_STATES:
                    break
                if "Traceback" in (run_dir / speed.DRIVER_LOG_NAME).read_text():
                    break  # the driver crashed
                time.sleep(0.5)
            log = (run_dir / speed.DRIVER_LOG_NAME).read_text()
            self.assertEqual(state.get("status"), "done", log)
            host = state["hosts"]["localhost"]
            self.assertEqual(host["state"], "done", log)
            self.assertEqual(len(host["rounds"]), 2)
            self.assertAlmostEqual(host["rounds"][0]["gain"], 1.0, places=6)
            self.assertEqual(state["verdict"]["verdict"], "pass")
            self.assertEqual(json.loads((home / "runs" / "holds.json").read_text())["holds"].get("localhost", {}), {})


if __name__ == "__main__":
    unittest.main()
