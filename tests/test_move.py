"""forge move: a GPU training continues on another host in the same run."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import holds, move, tasks, templates, workers  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "templates" / "train-gpu.template.json"
GPU = {"resources": ["cpu", "gpu"], "capacity": {"hardware": {"threads": 24, "cores": 12}}}


class MoveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.runs = Path(self.dir.name) / "runs"
        self.run_dir = self.runs / "train-x"
        self.run_dir.mkdir(parents=True)
        template = templates.load_template(TEMPLATE)
        values = templates.parse_template_parameters("train-gpu", template, [
            "--training", "enyo-1", "--build", "runs/enyo-1/build.forge.json", "--arch", "architecture.json"])
        manifest = templates.materialize_manifest(
            templates.expand_template("train-gpu", TEMPLATE, template, values, config={}),
            run_name="train-x", run_dir=self.run_dir)
        manifest["tasks"][0]["claim_worker"] = "pwa-hak"
        workers.write_json(self.run_dir / "manifest.json", manifest)
        self.manifest = manifest
        workers.write_json(self.run_dir / "workers.json", {"schema": "forge.workers.v1", "workers": [{"host": "pwa-hak"}]})
        tasks.pin_task_host(manifest, manifest["tasks"][0], "pwa-hak")
        fleet = Path(self.dir.name) / "fleet.json"
        workers.write_json(fleet, {"schema": "forge.workers.v1", "workers": [
            {"host": "pwa-hak", **GPU}, {"host": "pwa-llm", **GPU}, {"host": "pwa-wrk"}]})
        self.calls: list[tuple[str, ...]] = []
        listing = ("runs/enyo-1/build.forge.json\nruns/enyo-1/training.resume.json\n"
                   "runs/enyo-1/checkpoints/native-2030\nruns/enyo-1/checkpoints/init\n")

        def fake_run(command, **kwargs):
            self.calls.append(tuple(command))
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        for patcher in (
            mock.patch.dict(os.environ, {"FORGE_RUNS_DIR": str(self.runs)}),
            mock.patch.object(holds, "holds_path", return_value=Path(self.dir.name) / "holds.json"),
            mock.patch.object(holds, "_run_finished", return_value=False),
            mock.patch.object(workers, "default_workers_path", return_value=fleet),
            mock.patch.object(workers, "run_active_task_count", return_value=1),
            mock.patch.object(move, "ssh", return_value=subprocess.CompletedProcess([], 0, stdout=listing, stderr="")),
            mock.patch.object(move.subprocess, "run", side_effect=fake_run),
            mock.patch.object(move, "forge", side_effect=lambda *a: self.calls.append(("forge", *a)) or 0),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def move(self, host: str, **options: bool) -> str:
        args = argparse.Namespace(run="train-x", host=host, wait=False, at_checkpoint=False, foreground=False,
                                  **options)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            move.cmd_move(args)
        return out.getvalue()

    def test_moves_the_training_and_keeps_the_run(self) -> None:
        self.move("pwa-llm")
        manifest = workers.load_manifest(self.run_dir / "manifest.json")
        self.assertEqual("pwa-llm", tasks.task_pinned_host(manifest, manifest["tasks"][0]))
        self.assertEqual("pwa-llm", manifest["tasks"][0]["claim_worker"])
        self.assertEqual(["pwa-llm"], [r["host"] for r in json.loads((self.run_dir / "workers.json").read_text())["workers"]])
        forge_calls = [call for call in self.calls if call[0] == "forge"]
        self.assertEqual([("forge", "stop", "train-x", "--force"), ("forge", "resume", "train-x")], forge_calls)
        pull, push = [call for call in self.calls if call[0] == "rsync"]
        self.assertIn("pwa-hak:code/chess/nnue/./runs/enyo-1/checkpoints/native-2030", pull)
        self.assertIn("pwa-hak:code/chess/nnue/./runs/enyo-1/checkpoints/init", pull)
        # A build or architecture outside the training folder goes along.
        self.assertIn("pwa-hak:code/chess/nnue/./architecture.json", pull)
        self.assertEqual("pwa-llm:code/chess/nnue/", push[-1])
        self.assertFalse((self.run_dir / "move-staging").exists())

    def test_a_host_another_run_has_taken_needs_wait(self) -> None:
        holds.set_hold("pwa-llm", "4", reason="taken", seconds=600, owner="run:train-other")
        with self.assertRaises(SystemExit) as raised:
            self.move("pwa-llm")
        self.assertIn("taken by train-other", str(raised.exception))
        self.assertEqual([], self.calls)

    def test_refuses_a_host_without_gpu_or_the_same_host(self) -> None:
        for host in ("pwa-wrk", "pwa-hak", "nowhere"):
            with self.assertRaises(SystemExit):
                self.move(host)
        self.assertEqual([], self.calls)


if __name__ == "__main__":
    unittest.main()
