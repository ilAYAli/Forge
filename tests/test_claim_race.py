"""Many workers claiming from one run at once: every task runs exactly once,
none is lost or played twice (an SPRT shard counted twice or never)."""
from __future__ import annotations

import json
import multiprocessing
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import tasks  # noqa: E402
from forge_lib.core import write_json  # noqa: E402

TASKS = 300
WORKERS = 12


def work(root: str, worker: str) -> None:
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    with (Path(root) / "claims.log").open("a") as log:
        while True:
            claim = tasks.claim_task(manifest, worker=worker, profile=None, lease_seconds=600,
                                     retry_failed=True, max_attempts=2)
            if claim is None:
                return
            task = manifest["tasks"][claim["index"]]
            log.write(f"{task['id']} {worker}\n")
            log.flush()
            output = Path(root) / "out" / f"{task['id']}.txt"
            output.write_text(worker)
            # As a worker finishes: the done marker, then the claim goes.
            write_json(tasks.task_done_path(manifest, task), {"task": task["id"], "rc": 0})
            tasks.release_claim(manifest, task, worker=worker, claim_id=claim["claim"]["claim_id"])


class ClaimRaceTests(unittest.TestCase):
    def test_concurrent_workers_run_each_task_exactly_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "out").mkdir()
            write_json(root / "manifest.json", {
                "schema": "forge.task.v1", "name": "race", "work_dir": str(root),
                "state_dir": str(root / "state"), "claim_dir": str(root / "claims"), "log_dir": str(root / "logs"),
                "tasks": [{"id": f"t{index:04d}", "index": index, "command": "true",
                           "outputs": [str(root / "out" / f"t{index:04d}.txt")]} for index in range(TASKS)],
            })
            (root / "state").mkdir()
            context = multiprocessing.get_context("spawn")
            processes = [context.Process(target=work, args=(str(root), f"w{n}")) for n in range(WORKERS)]
            for process in processes:
                process.start()
            for process in processes:
                process.join(timeout=120)
                self.assertEqual(0, process.exitcode)
            claimed = [line.split()[0] for line in (root / "claims.log").read_text().splitlines()]
            self.assertEqual(TASKS, len(claimed), "a task was lost or claimed twice")
            self.assertEqual(TASKS, len(set(claimed)))
            self.assertEqual(TASKS, len(list((root / "state").glob("*.done.json"))))


if __name__ == "__main__":
    unittest.main()
