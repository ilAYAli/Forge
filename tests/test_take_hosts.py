"""A run that takes its hosts (``"take_hosts": true``) instead of waiting in the queue."""

from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import capacity, holds, templates, workers  # noqa: E402
from forge_lib.status import run_has_no_hosts, status_summary  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

HARDWARE = {"os": "linux", "threads": 32, "cores": 16, "perf_cores": 16, "memory_mb": 65536}
TASK = {"timing": "fixed", "threads": 1, "memory_mb": 0}


class HoldsTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        for patcher in (
            mock.patch.object(holds, "holds_path", return_value=self.root / "holds.json"),
            mock.patch.object(holds, "_host_threads", return_value=32),
            mock.patch.object(holds, "_run_finished", return_value=False),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def take(self, run: str, host: str) -> None:
        holds.set_hold(host, "0", reason=f"taken by {run}", seconds=900, owner=holds.run_owner(run))


class OwnHoldTests(HoldsTestCase):
    def test_a_run_does_not_see_its_own_hold(self) -> None:
        self.take("train-a", "pwa-5090")
        self.assertEqual("0", holds.host_hold_limit("pwa-5090"))
        with holds.resolving_for_run("train-a"):
            self.assertIsNone(holds.host_hold_limit("pwa-5090"))
        with holds.resolving_for_run("sprt-b"):
            self.assertEqual("0", holds.host_hold_limit("pwa-5090"))
        self.assertEqual(["pwa-5090"], holds.run_held_hosts("train-a"))
        self.assertEqual([], holds.run_held_hosts("sprt-b"))

    def test_other_limits_still_apply_to_the_run_that_took_the_host(self) -> None:
        self.take("train-a", "pwa-5090")
        holds.set_hold("pwa-5090", "8", reason="lichess", seconds=None)
        with holds.resolving_for_run("train-a"):
            self.assertEqual("8", holds.host_hold_limit("pwa-5090"))

    def test_slots_follow_the_run_being_resolved(self) -> None:
        self.take("train-a", "pwa-5090")
        records = [{"host": "pwa-5090", "utilization": "100%"}]
        with mock.patch.object(capacity, "probe_worker_hardware", return_value=HARDWARE), \
                contextlib.redirect_stderr(io.StringIO()):
            with holds.resolving_for_run("train-a"):
                own = capacity.resolve_worker_records(records, TASK, force=True)
            with holds.resolving_for_run("sprt-b"):
                other = capacity.resolve_worker_records(records, TASK, force=True)
        self.assertEqual([32], [record["slots"] for record in own])
        self.assertEqual([], other)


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


class QueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    def run_dir(self, name: str, hosts: list[str]) -> Path:
        run = self.root / name
        run.mkdir()
        workers.write_json(run / "workers.json", {
            "schema": "forge.workers.v1",
            "workers": [{"host": host} for host in hosts],
        })
        return run / "manifest.json"

    def blockers(self, run: str, summaries: list[dict[str, object]], **kwargs: object) -> list[str]:
        return [str(item["run"]) for item in workers.queue_blockers_for_run(run, summaries, **kwargs)]  # type: ignore[arg-type]

    def test_fleet_runs_still_queue_behind_each_other(self) -> None:
        summaries = [summary("sprt-a", running=4)]
        self.assertEqual(["sprt-a"], self.blockers("sprt-b", summaries))

    def test_a_run_that_takes_hosts_does_not_wait_for_fleet_runs(self) -> None:
        summaries = [summary("sprt-a", running=4), summary("sprt-b", pending=1, queue={"requested_epoch": 1.0})]
        self.assertEqual([], self.blockers("train", summaries, takes_hosts=True, hosts={"pwa-5090"}))

    def test_fleet_runs_do_not_wait_for_a_run_that_takes_hosts(self) -> None:
        summaries = [summary("train", running=1, take=True, manifest=self.run_dir("train", ["pwa-5090"]))]
        self.assertEqual([], self.blockers("sprt-a", summaries))

    def test_runs_that_take_the_same_host_queue(self) -> None:
        summaries = [
            summary("train-a", running=1, take=True, manifest=self.run_dir("train-a", ["pwa-5090"])),
            summary("train-b", running=1, take=True, manifest=self.run_dir("train-b", ["pwa-hak"])),
        ]
        self.assertEqual(["train-a"], self.blockers("train-c", summaries, takes_hosts=True, hosts={"pwa-5090"}))
        self.assertEqual([], self.blockers("train-c", summaries, takes_hosts=True, hosts={"pwa-llm"}))

    def test_a_queued_run_that_takes_hosts_reads_its_hosts_from_its_snapshot(self) -> None:
        summaries = [
            summary("train-a", running=1, take=True, manifest=self.run_dir("train-a", ["pwa-5090"])),
            summary("train-c", pending=1, take=True, queue={"requested_epoch": 5.0},
                    manifest=self.run_dir("train-c", ["pwa-5090"])),
        ]
        self.assertEqual(["train-a"], self.blockers("train-c", summaries))


class TakeAndGiveBackTests(HoldsTestCase):
    def test_taking_holds_the_host_and_preempts_the_other_runs(self) -> None:
        with mock.patch.object(workers, "active_local_run_names", return_value=["train", "sprt-a"]), \
                mock.patch.object(workers, "apply_hold_to_active_run", return_value=0) as follow, \
                contextlib.redirect_stdout(io.StringIO()) as stdout:
            workers.take_run_hosts("train", {"pwa-5090": "0"}, lease_seconds=60, label="start")
        self.assertEqual(["pwa-5090"], holds.run_held_hosts("train"))
        self.assertEqual("0", holds.host_hold_limit("pwa-5090"))
        follow.assert_called_once_with("pwa-5090", force=True, lease_seconds=60, label="start",
                                       add_missing=False, run_name="sprt-a")
        self.assertIn("start: train takes pwa-5090 from sprt-a", stdout.getvalue())

    def test_giving_back_lets_the_other_runs_add_the_host(self) -> None:
        self.take("train", "pwa-5090")
        with mock.patch.object(workers, "active_local_run_names", return_value=["sprt-a"]), \
                mock.patch.object(workers, "apply_hold_to_active_run", return_value=0) as follow, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(["pwa-5090"], workers.release_run_hosts("train", lease_seconds=60, label="stop"))
        self.assertIsNone(holds.host_hold_limit("pwa-5090"))
        follow.assert_called_once_with("pwa-5090", force=False, lease_seconds=60, label="stop",
                                       add_missing=True, run_name="sprt-a")

    def test_giving_back_without_hosts_does_nothing(self) -> None:
        with mock.patch.object(workers, "active_local_run_names", return_value=["sprt-a"]), \
                mock.patch.object(workers, "apply_hold_to_active_run") as follow:
            self.assertEqual([], workers.release_run_hosts("sprt-b", lease_seconds=60, label="stop"))
        follow.assert_not_called()

    def test_the_wait_monitor_renews_the_hosts_it_took(self) -> None:
        holds.set_hold("pwa-5090", "0", reason="taken by train", seconds=30, owner=holds.run_owner("train"))
        follower = workers.LimitFollower("train", lease_seconds=60)
        with mock.patch.object(follower, "_follow") as inner:
            follower.follow(can_launch=True)
        inner.assert_called_once()
        until = holds.active_owned_holds()["pwa-5090"]["run:train"]["until_epoch"]
        import time
        self.assertGreater(until - time.time(), 600)

    def test_the_wait_monitor_ignores_its_own_hold(self) -> None:
        self.take("train", "pwa-5090")
        follower = workers.LimitFollower("train", lease_seconds=60)
        seen: list[str | None] = []
        with mock.patch.object(follower, "_follow", side_effect=lambda **_: seen.append(holds.host_hold_limit("pwa-5090"))):
            follower.follow(can_launch=True)
        self.assertEqual([None], seen)


class GpuTests(HoldsTestCase):
    GPU_TASK = {"timing": "fixed", "threads": 4, "memory_mb": 0, "gpu": 1}

    def test_gpu_resource_is_evaluated(self) -> None:
        self.assertEqual(self.GPU_TASK, capacity.evaluate_resources({"threads": "{loaders}", "gpu": 1},
                                                                    {"loaders": 4}, label="train"))
        self.assertNotIn("gpu", capacity.evaluate_resources({"threads": 2}, {}, label="sprt"))
        with self.assertRaisesRegex(SystemExit, "resources.gpu must be 0 or 1"):
            capacity.evaluate_resources({"gpu": 2}, {}, label="train")
        self.assertEqual("fixed x4 thread(s), 1 GPU", capacity.format_task_resources(self.GPU_TASK))

    def test_a_gpu_task_runs_once_per_gpu_host(self) -> None:
        records = [
            {"host": "pwa-5090", "resources": ["cpu", "gpu"]},
            {"host": "pwa-wrk", "resources": ["cpu"]},
            {"host": "pwa-mbp"},
        ]
        with mock.patch.object(capacity, "probe_worker_hardware", return_value=HARDWARE), \
                contextlib.redirect_stderr(io.StringIO()) as stderr:
            resolved = capacity.resolve_worker_records(records, self.GPU_TASK, force=True)
        self.assertEqual([("pwa-5090", 1)], [(record["host"], record["slots"]) for record in resolved])
        self.assertIn("capacity: pwa-wrk has no gpu in its resources; excluded", stderr.getvalue())
        self.assertIn("one GPU task per host", stderr.getvalue())

    def test_a_gpu_run_takes_its_hosts(self) -> None:
        self.assertTrue(workers.manifest_takes_hosts({"resources": {"gpu": 1}}))
        self.assertTrue(workers.manifest_takes_hosts({"take_hosts": True}))
        self.assertFalse(workers.manifest_takes_hosts({"resources": {"threads": 4}}))

    def test_a_gpu_run_leaves_the_other_runs_the_threads_it_does_not_use(self) -> None:
        record = {"host": "pwa-5090", "slots": 1, "capacity": {"hardware": {"threads": 32}}}
        unknown = {"host": "pwa-hak", "slots": 1, "capacity": {"hardware": {}}}
        gpu_manifest = {"resources": {"threads": 6, "gpu": 1}}
        self.assertEqual({"pwa-5090": "26", "pwa-hak": "0"}, workers.taken_host_limits(gpu_manifest, [record, unknown]))
        # take_hosts takes the whole host, GPU or not.
        self.assertEqual({"pwa-5090": "0"},
                         workers.taken_host_limits({**gpu_manifest, "take_hosts": True}, [record]))

    def test_the_other_runs_keep_the_rest_of_the_host(self) -> None:
        holds.set_hold("pwa-5090", "26", reason="taken by train", seconds=900, owner=holds.run_owner("train"))
        sprt_task = {"timing": "fixed", "threads": 2, "memory_mb": 0}
        records = [{"host": "pwa-5090", "resources": ["cpu", "gpu"], "utilization": "100%"}]
        with mock.patch.object(capacity, "probe_worker_hardware", return_value=HARDWARE), \
                contextlib.redirect_stderr(io.StringIO()):
            with holds.resolving_for_run("sprt"):
                sprt = capacity.resolve_worker_records(records, sprt_task, force=True)
            with holds.resolving_for_run("train"):
                train = capacity.resolve_worker_records(records, self.GPU_TASK, force=True)
        self.assertEqual([13], [record["slots"] for record in sprt])
        self.assertEqual([1], [record["slots"] for record in train])


class NoHostsLeftTests(unittest.TestCase):
    def test_a_run_whose_hosts_were_all_taken_has_none_left(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            self.assertFalse(run_has_no_hosts(manifest))  # no snapshot: not ours to judge
            for hosts, expected in (([], True), ([{"host": "a", "slots": 0}], True), ([{"host": "a", "slots": 2}], False)):
                workers.write_json(Path(tmp) / "workers.json", {"schema": "forge.workers.v1", "workers": hosts})
                self.assertEqual(expected, run_has_no_hosts(manifest), hosts)


class TemplateTests(unittest.TestCase):
    def expand(self, take_hosts: object) -> dict[str, object]:
        template: dict[str, object] = {
            "schema": "forge.template.v1",
            "name": "demo",
            "run_name": "demo-{timestamp}",
            "parameters": {},
            "task": {"command": "true", "output": "{output_dir}/{task_name}.txt"},
        }
        if take_hosts is not None:
            template["take_hosts"] = take_hosts
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.template.json"
            workers.write_json(path, template)
            return templates.expand_template("demo", path, template, {}, config={})

    def test_take_hosts_reaches_the_manifest(self) -> None:
        self.assertTrue(self.expand(True)["take_hosts"])
        self.assertNotIn("take_hosts", self.expand(False))
        self.assertNotIn("take_hosts", self.expand(None))

    def test_take_hosts_must_be_a_boolean(self) -> None:
        with self.assertRaisesRegex(SystemExit, "take_hosts must be true or false"):
            self.expand("yes")


def holds_in(runs: Path) -> list[str]:
    path = runs / "holds.json"
    return sorted(json.loads(path.read_text(encoding="utf-8")).get("holds", {})) if path.exists() else []


class LocalTakeTests(unittest.TestCase):
    """Real runs on the local worker."""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.runs = self.root / "runs"
        self.cache = self.root / "worker-cache"
        self.env = {
            **os.environ,
            "FORGE_RUNS_DIR": str(self.runs),
            "FORGE_CONFIG": str(self.root / "config.yml"),
            "FORGE_CACHE_DIR": str(self.root / "cache"),
            "FORGE_COORDINATOR_RUNS": "",
            "FORGE_COORDINATOR_HOST": "",
            "FORGE_DISABLE_COORDINATOR_DISPATCH": "1",
            "FORGE_WORKERS": "",
            "FORGE_NOTIFY_COMMAND": "",
        }
        self.addCleanup(self.stop_everything)

    def stop_everything(self) -> None:
        subprocess.run([sys.executable, str(ROOT / "forge.py"), "stop", "--all", "--force"],
                       cwd=ROOT, env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        for pid_file in self.cache.glob("**/*.pid"):
            try:
                os.killpg(int(pid_file.read_text(encoding="utf-8").splitlines()[0]), signal.SIGKILL)
            except (OSError, ValueError, IndexError):
                pass
        for monitor_file in self.runs.glob("*/**/*-monitor.json"):
            try:
                os.killpg(int(workers.read_json(monitor_file)["pid"]), signal.SIGKILL)
            except (OSError, SystemExit, TypeError, ValueError, KeyError):
                pass

    def workers_file(self, utilization: str, *, gpu: bool = False) -> Path:
        """The pool (the coordinator's default workers file, which hosts rejoin from) and the run's --workers."""
        path = self.root / f"workers-{utilization}.json"
        self.write_workers(self.root / "workers.json", utilization, gpu=gpu)
        self.write_workers(path, utilization, gpu=gpu)
        return path

    def write_workers(self, path: Path, utilization: str, *, gpu: bool) -> None:
        workers.write_json(path, {
            "schema": "forge.workers.v1",
            "workers": [{
                "host": "localhost", "profile": "localhost", "local": True,
                "cache_dir": str(self.cache), "python": sys.executable, "utilization": utilization,
                **({"resources": ["cpu", "gpu"]} if gpu else {}),
            }],
        })

    def manifest(self, name: str, command: str, *, tasks: int = 1, **extra: object) -> Path:
        path = self.root / f"{name}.json"
        path.write_text(json.dumps({
            "schema": "forge.task.v1",
            "name": name,
            "work_dir": str(self.root),
            "requirements": {"python_min": "3.11", "git_min": "2.38"},
            "tasks": [{"id": f"task_{index:04d}", "index": index, "command": command, "outputs": []}
                      for index in range(tasks)],
            **extra,
        }), encoding="utf-8")
        return path

    def start(self, manifest: Path, workers_file: Path) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            [sys.executable, str(ROOT / "forge.py"), "start", str(manifest), "--workers", str(workers_file),
             "--jobs", "1"],
            cwd=ROOT, env=self.env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        return result

    def logs(self) -> str:
        return "\n".join(f"--- {path.relative_to(self.runs)}\n{path.read_text(encoding='utf-8')}"
                         for path in sorted(self.runs.glob("*/*.log")))

    def counts(self, name: str) -> dict[str, int]:
        manifest = workers.load_manifest(self.runs / name / "manifest.json")
        return status_summary(manifest, lease_seconds=600)["counts"]

    def wait_for(self, name: str, field: str, value: int, seconds: float) -> dict[str, int]:
        deadline = time.monotonic() + seconds
        counts = self.counts(name)
        while counts[field] != value and time.monotonic() < deadline:
            time.sleep(0.2)
            counts = self.counts(name)
        return counts

    def test_run_that_takes_the_host_preempts_the_fleet_run(self) -> None:
        self.start(self.manifest("fleet", "sleep 60"), self.workers_file("1"))
        self.assertEqual(1, self.wait_for("fleet", "running", 1, 15)["running"])

        train = self.start(self.manifest("train", "true", take_hosts=True), self.workers_file("1"))
        self.assertNotIn("queued train", train.stdout)
        self.assertIn("train takes localhost from fleet", train.stdout)

        self.assertEqual(1, self.wait_for("train", "done", 1, 30)["done"], train.stdout + train.stderr)
        # The fleet run gave the host up: its task went back to its queue.
        fleet_counts = self.counts("fleet")
        self.assertEqual((0, 1), (fleet_counts["running"], fleet_counts["pending"]), fleet_counts)
        # Once the run that took it is done, the fleet run gets the host back.
        self.assertEqual(1, self.wait_for("fleet", "running", 1, 60)["running"], self.logs())
        self.assertEqual([], holds_in(self.runs))
        wait_log = (self.runs / "train" / "wait.log").read_text(encoding="utf-8")
        self.assertIn("wait: train gives back localhost", wait_log)
        # Without hosts the fleet run waited; it did not try to redeploy and fail.
        self.assertNotIn("auto-redeploy failed", (self.runs / "fleet" / "wait.log").read_text(encoding="utf-8"))

    def test_gpu_run_leaves_the_fleet_run_the_rest_of_the_host(self) -> None:
        threads = int((capacity.local_hardware() or {}).get("threads") or 0)
        if threads < 4:
            self.skipTest("needs a host with at least 4 hardware threads")
        self.start(self.manifest("fleet", "sleep 120", tasks=4), self.workers_file("4"))
        self.assertEqual(4, self.wait_for("fleet", "running", 4, 20)["running"])

        # The GPU run uses all but 2 threads: the fleet run keeps 2 tasks.
        train = self.start(
            self.manifest("train", "sleep 5", resources={"threads": threads - 2, "gpu": 1}),
            self.workers_file("100%", gpu=True),
        )
        self.assertNotIn("queued train", train.stdout)
        self.assertIn("train takes localhost (others keep 2 threads) from fleet", train.stdout)
        self.assertEqual(1, self.wait_for("train", "running", 1, 20)["running"], train.stdout + train.stderr)
        fleet_counts = self.wait_for("fleet", "running", 2, 20)
        self.assertEqual((2, 2), (fleet_counts["running"], fleet_counts["pending"]), fleet_counts)


if __name__ == "__main__":
    unittest.main()
