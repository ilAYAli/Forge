from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FORGE_CONFIG", os.path.join(tempfile.mkdtemp(prefix="forge-test-config-"), "config.yml"))

from forge_lib import cloud, core, manifest as manifests, spsa, tasks, workers  # noqa: E402


class SpsaGrowthTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "manifest.json"
        core.write_json(self.path, {
            "schema": "forge.task.v1", "name": "spsa-test", "kind": "spsa", "created_at": core.now(),
            "work_dir": str(self.root), "state_dir": str(self.root / "state"), "vars": {}, "requirements": {},
            "tasks": [{
                "id": f"spsa_{index:04d}", "index": index, "label": "spsa:2", "claim_worker": "a",
                "command": f"w --shard-index {index} --games 2 --output {{output_dir}}/spsa_{index:04d}.json",
                "outputs": [f"{{output_dir}}/spsa_{index:04d}.json"], "progress": {"games": 2},
            } for index in range(2)],
            "spsa": {
                "schema": spsa.CONFIG_SCHEMA, "mode": "async", "iterations": 3, "iteration_tickets": 2,
                "start_iteration": 0, "target_iteration": 6, "rounds": 2, "shards": 2, "shard_games": [2, 2],
                "seed": 7, "state": str(self.root / "exported.json"),
                "parameters": [{"name": "alpha", "start": 5.0, "min": 0.0, "max": 10.0, "c_end": 1.0, "r_end": 0.03}],
                "parameter_source": {"path": "params.txt", "sha256": "0" * 64},
                "initial_state": {"k": 0, "names": ["alpha"], "theta": [5.0]},
            },
        })

    def claim(self, worker: str) -> dict:
        return tasks.claim_task(manifests.load_manifest(self.path), manifest_path=self.path, worker=worker,
                                profile=None, lease_seconds=600, retry_failed=False)

    def submit(self, shard: int, iteration: int) -> dict:
        return spsa.spsa_submit_payload(self.path, shard, iteration, wins=1, losses=0, draws=1, games=2)

    def age_tickets(self) -> None:
        state = core.read_json(self.root / "spsa-state.json")
        for ticket in state["tickets"].values():
            ticket["created_at"] = "2026-01-01T00:00:00+0000"
        core.write_json(self.root / "spsa-state.json", state)

    def test_added_shards_get_tickets_of_the_same_tuning(self) -> None:
        for shard in (0, 1):
            self.claim("a")
            spsa.spsa_next_payload(self.path, shard)
        self.assertEqual(spsa.grow_spsa_shards(self.path, 3, lease_seconds=600), 3)
        self.assertEqual(spsa.grow_spsa_shards(self.path, 3, lease_seconds=600), 0)  # three are free already
        grown = manifests.load_manifest(self.path)
        new = grown["tasks"][-1]
        self.assertEqual((new["id"], new["index"]), ("spsa_0004", 4))
        self.assertIn("--shard-index 4 ", new["command"])
        self.assertIn("spsa_0004.json", new["command"])
        self.assertEqual(new["outputs"], ["{output_dir}/spsa_0004.json"])
        self.assertNotIn("claim_worker", new)
        self.assertEqual(self.claim("b")["task"], "spsa_0002")

        work = [spsa.spsa_next_payload(self.path, shard) for shard in range(5)]
        self.assertEqual([item["iteration"] for item in work], [1, 2, 3, 4, 5])
        self.assertEqual(len({item["seed"] for item in work}), 5)
        for shard, item in enumerate(work):
            self.assertEqual(self.submit(shard, item["iteration"])["status"], "advanced")
        last = spsa.spsa_next_payload(self.path, 3)
        self.assertEqual(last["iteration"], 6)
        self.submit(3, 6)
        self.assertEqual(spsa.spsa_next_payload(self.path, 4)["status"], "done")
        # Every ticket out: more workers have nothing to do.
        self.assertEqual(spsa.grow_spsa_shards(self.path, 50, lease_seconds=600), 0)

    def test_a_ticket_weighs_the_same_after_growing(self) -> None:
        spsa.spsa_next_payload(self.path, 0)
        self.submit(0, 1)
        before = core.read_json(self.root / "spsa-state.json")["theta"][0]
        other = SpsaGrowthTests("test_a_ticket_weighs_the_same_after_growing")
        other.setUp()
        self.addCleanup(other.doCleanups)
        spsa.grow_spsa_shards(other.path, 40, lease_seconds=600)
        spsa.spsa_next_payload(other.path, 30)
        other.submit(30, 1)
        self.assertEqual(core.read_json(other.root / "spsa-state.json")["theta"][0], before)

    def test_the_ticket_of_a_worker_that_left_is_played_by_another(self) -> None:
        for shard in (0, 1):
            self.claim("a")
            spsa.spsa_next_payload(self.path, shard)
        lost = manifests.load_manifest(self.path)
        tasks.release_claim(lost, lost["tasks"][1])
        self.submit(0, 1)
        self.assertEqual(spsa.spsa_next_payload(self.path, 0)["iteration"], 3)  # too fresh to be lost
        self.age_tickets()
        self.submit(0, 3)
        self.assertEqual(spsa.spsa_next_payload(self.path, 0)["iteration"], 2)
        self.assertEqual(self.submit(1, 2)["status"], "duplicate")  # it was slow, not gone
        self.assertEqual(self.submit(0, 2)["status"], "advanced")

    def test_the_ticket_of_a_live_worker_is_left_alone(self) -> None:
        for shard in (0, 1):
            self.claim("a")
            spsa.spsa_next_payload(self.path, shard)
        self.submit(0, 1)
        self.age_tickets()
        self.assertEqual(spsa.spsa_next_payload(self.path, 0)["iteration"], 3)

    def test_a_manifest_replaced_while_it_is_read_is_not_cached_as_current(self) -> None:
        read = manifests.read_json

        def grown_meanwhile(path: Path) -> dict:
            old = read(path)
            core.write_json(path, {**old, "name": "grown"})
            return old

        with mock.patch.object(manifests, "read_json", side_effect=grown_meanwhile):
            manifests.load_manifest(self.path)
        self.assertEqual(manifests.load_manifest(self.path)["name"], "grown")

    def test_cloud_refuses_a_run_without_work_left(self) -> None:
        with mock.patch.object(cloud, "run_dir_for_name", return_value=self.root):
            cloud.check_work("r")
            for shard in (0, 1):
                self.claim("a")
            cloud.check_work("r")  # all shards busy, but it can grow
            state = spsa.new_coordinator_state(manifests.load_manifest(self.path))
            core.write_json(self.root / "spsa-state.json", {**state, "issued": 6})
            with self.assertRaisesRegex(cloud.CloudError, "no work left"):
                cloud.check_work("r")

    def test_tune_builds_are_built_from_their_commit(self) -> None:
        self.assertEqual(cloud.enyo_commit("enyo_db6e104_tune"), ("db6e104", True))
        self.assertEqual(cloud.enyo_commit("enyo_db6e104"), ("db6e104", False))
        self.assertEqual(cloud.home_build_script("enyo_a_tune", "znver4", 21).count("-DENYO_TUNE=ON"), 2)
        self.assertNotIn("ENYO_TUNE", cloud.home_build_script("enyo_a", "znver4", 21))


class SpsaLiveGrowthTests(unittest.TestCase):
    def test_workers_added_to_a_live_run_take_part(self) -> None:
        with tempfile.TemporaryDirectory(prefix="forge-spsa-grow-", dir=Path.home()) as tmp:
            root = Path(tmp)
            (root / "params.txt").write_text("alpha, 5, 0, 10, 1, 0.03\n")
            (root / "state.json").write_text(json.dumps({"k": 0, "names": ["alpha"], "theta": [5.0]}))
            (root / "net.nn").write_text("net\n")
            (root / "settings.json").write_text(json.dumps({"uci_options": {"nnue_file": str(root / "net.nn")}}))
            (root / "book.epd").write_text("startpos\n")
            (root / "config.yml").write_text("")
            for name, body in (("engine", "exit 0"),
                               ("fastchess", "sleep 0.5; echo 'Games: 2, Wins: 2, Losses: 0, Draws: 0'")):
                (root / name).write_text(f"#!/bin/sh\n{body}\n")
                (root / name).chmod(stat.S_IRWXU)
            core.write_json(root / "workers.json", {"schema": "forge.workers.v1", "workers": [{
                "host": "localhost", "profile": "localhost", "local": True, "slots": 1,
                "cache_dir": str(root / "cache"), "python": sys.executable}]})
            template = json.loads((ROOT / "templates/spsa.template.json").read_text())
            template["requirements"] = {"python_min": "3.11", "commands": [], "inputs": []}
            # Timed work waits for free cores on a busy machine.
            template["resources"] = {"timing": "fixed", "threads": 1, "memory_mb": 64}
            core.write_json(root / "t.template.json", template)
            env = {**os.environ, "FORGE_CONFIG": str(root / "config.yml"), "FORGE_COORDINATOR_RUNS": "",
                   "FORGE_NOTIFY_COMMAND": "", "FORGE_RUNS_DIR": str(root / "runs")}
            forge = [sys.executable, str(ROOT / "forge.py")]
            run = root / "runs" / "grow"
            started = subprocess.Popen([
                *forge, "run", str(root / "t.template.json"), "--workers", str(root / "workers.json"), "--run", "grow",
                "--wait", "--interval-seconds", "0.2", "--remote-timeout-seconds", "20",
                *(arg for name, file in (("engine", "engine"), ("fastchess", "fastchess"), ("params", "params.txt"),
                                         ("state", "state.json"), ("settings", "settings.json"), ("book", "book.epd"))
                  for arg in (f"--{name}", str(root / file))),
                "--iterations", "40", "--rounds", "1", "--shards", "1", "--concurrency", "1", "--poll-seconds", "0.05",
            ], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            try:
                deadline = time.time() + 30
                while not (run / "spsa.csv").exists() and time.time() < deadline:
                    time.sleep(0.1)
                grown = subprocess.run([*forge, "worker", "set", "localhost:3", "grow", "--no-notify"],
                                       env=env, text=True, capture_output=True, timeout=40)
                output = started.communicate(timeout=60)[0]
            except subprocess.TimeoutExpired as exc:
                started.kill()
                self.fail(f"{exc}\n{started.communicate()[0]}")
            finally:
                started.kill()
            detail = grown.stdout + grown.stderr + output
            self.assertEqual(grown.returncode, 0, detail)
            self.assertIn("shards +2", grown.stdout, detail)
            self.assertEqual(started.returncode, 0, detail)
            self.assertEqual(json.loads((root / "state.json").read_text())["k"], 40)
            played = {path.name for path in (run / "logs").glob("*.log")
                      if "SPSA iteration" in path.read_text(errors="replace")}
            self.assertEqual(len(played), 3, detail)


if __name__ == "__main__":
    unittest.main()
