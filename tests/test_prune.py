"""forge prune removes only what no run can use, and never a directory in use."""

import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from forge_lib import prune

DAY = 86400.0
D1, D2, D3, D4 = ("1" * 64, "2" * 64, "3" * 64, "4" * 64)


def entry(kind: str, name: str, age_days: float, **extra: object) -> dict:
    return {"kind": kind, "name": name, "age_s": age_days * DAY, "in_use": False, "coordinator": None, **extra}


class PlanTests(unittest.TestCase):
    def plan(self, entries: list[dict]) -> dict[str, str]:
        remove, keep = prune.plan_removals(
            entries,
            run_states={"done-run": "done", "stopped-run": "stopped", "live-run": "current",
                        "failed-run": "failed", "fresh-done": "done"},
            live_digests={D1},
            done_digests={D2},
            coordinator_names={"pwa-llm"},
            orphan_days=7,
        )
        verdicts = {item["name"]: "remove" for item in remove}
        verdicts.update({item["name"]: "keep" for item in keep})
        return verdicts

    def test_worker_state(self) -> None:
        verdicts = self.plan([
            entry("worker-state", "done-run", 2),
            entry("worker-state", "fresh-done", 0.01),          # its own cleanup is still due
            entry("worker-state", "stopped-run", 30),           # resumable
            entry("worker-state", "failed-run", 30),            # resumable
            entry("worker-state", "live-run", 30),
            entry("worker-state", "gone-old", 8),               # deleted by hand long ago
            entry("worker-state", "gone-new", 3),
            entry("worker-state", "other-coord", 30, coordinator="pwa-5090"),
            entry("worker-state", "own-coord", 30, coordinator="pwa-llm.lan"),
            entry("worker-state", "held", 30, in_use=True),
            entry("worker-state", "../etc", 30),
        ])
        self.assertEqual({
            "done-run": "remove", "fresh-done": "keep", "stopped-run": "keep", "failed-run": "keep",
            "live-run": "keep", "gone-old": "remove", "gone-new": "keep", "other-coord": "keep",
            "own-coord": "remove", "held": "keep", "../etc": "keep",
        }, verdicts)

    def test_task_inputs(self) -> None:
        verdicts = self.plan([
            entry("task-input", D1, 30),       # a run that is not done names it
            entry("task-input", D2, 1),        # only done runs name it
            entry("task-input-pgn", D3, 8),    # nobody names it, old
            entry("task-input", D4, 2),        # nobody names it, recent
            entry("task-input", "relabel", 99),
        ])
        self.assertEqual({D1: "keep", D2: "remove", D3: "remove", D4: "keep", "relabel": "keep"}, verdicts)

    def test_manifest_digests(self) -> None:
        text = f'{{"path": "~/.cache/forge/task-inputs/{D1}", "x": "task-inputs/pgn/{D3}"}}'.encode()
        self.assertEqual({D1, D3}, {m.decode() for m in prune.MANIFEST_DIGEST_RE.findall(text)})


class WorkerScriptTests(unittest.TestCase):
    """The script a worker runs: listing, the checks it repeats, removal."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.cache = self.home / "cache"
        self.state = self.cache / "worker-state"
        self.inputs = self.home / ".cache/forge/task-inputs"
        old = time.time() - 30 * DAY
        for name in ("done-run", "held-run", "gone-run"):
            run = self.state / name
            (run / "outputs").mkdir(parents=True)
            (run / "outputs" / "result.bin").write_bytes(b"x" * 1000)
            (run / "locks").mkdir()
            (run / "locks" / f"{name}--w.lock").write_text("")
        (self.state / "gone-run" / "coordinator").write_text("pwa-5090\n")
        for path in (self.inputs / D2, self.inputs / "pgn" / D3, self.inputs / "relabel"):
            path.mkdir(parents=True)
            (path / "f").write_bytes(b"y" * 10)
        for path in [*self.state.rglob("*"), *self.state.iterdir(), *self.inputs.rglob("*")]:
            os.utime(path, (old, old))
        # A live worker process holds this run's lock.
        self.lock = (self.state / "held-run" / "locks" / "held-run--w.lock").open("a+")
        fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX)
        self.addCleanup(self.lock.close)

    def worker(self, remove: list | None) -> dict:
        result = subprocess.run(
            [sys.executable, "-c", prune.WORKER_SCRIPT, json.dumps({"cache": str(self.cache), "remove": remove})],
            env={**os.environ, "HOME": str(self.home)}, capture_output=True, text=True, check=True,
        )
        return json.loads(result.stdout)

    def test_listing(self) -> None:
        entries = {(item["kind"], item["name"]): item for item in self.worker(None)["entries"]}
        self.assertEqual({
            ("worker-state", "done-run"), ("worker-state", "held-run"), ("worker-state", "gone-run"),
            ("task-input", D2), ("task-input-pgn", D3),
        }, set(entries))  # "relabel" is not Forge's
        self.assertTrue(entries[("worker-state", "held-run")]["in_use"])
        self.assertFalse(entries[("worker-state", "done-run")]["in_use"])
        self.assertEqual("pwa-5090", entries[("worker-state", "gone-run")]["coordinator"])
        self.assertGreater(entries[("task-input", D2)]["age_s"], 29 * DAY)

    def test_removal_checks_again(self) -> None:
        results = self.worker([
            ["worker-state", "done-run"], ["worker-state", "held-run"], ["task-input", D2],
            ["task-input", "relabel"], ["worker-state", "../cache"], ["task-input-pgn", D3],
        ])["results"]
        removed = {item["name"]: item["removed"] for item in results}
        self.assertEqual({"done-run": True, "held-run": False, D2: True, "relabel": False,
                          "../cache": False, D3: True}, removed)
        self.assertEqual(1000, next(item["bytes"] for item in results if item["name"] == "done-run"))
        self.assertFalse((self.state / "done-run").exists())
        self.assertTrue((self.state / "held-run" / "outputs" / "result.bin").exists())
        self.assertTrue((self.inputs / "relabel" / "f").exists())

    def test_end_to_end_plan(self) -> None:
        remove, _keep = prune.plan_removals(
            self.worker(None)["entries"],
            run_states={"done-run": "done", "held-run": "done"},
            live_digests=set(), done_digests={D2}, coordinator_names={"pwa-llm"},
        )
        self.assertEqual({"done-run", D2, D3}, {item["name"] for item in remove})


if __name__ == "__main__":
    unittest.main()
