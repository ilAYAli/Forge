"""The train-gpu template: one training on one GPU host; stop and resume continue from its last checkpoint."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import templates, workers  # noqa: E402
from forge_lib.capacity import manifest_task_resources  # noqa: E402
from forge_lib.status import status_summary  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "templates" / "train-gpu.template.json"

# Stands in for tools/bullet/train: resumes after the newest checkpoint, like the real one.
FAKE_TRAINER = """#!/usr/bin/env bash
set -euo pipefail
build="$3"
run=$(basename "$(dirname "$build")")
out="runs/$run/checkpoints"
mkdir -p "$out"
end=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["superbatches"])' "$build")
last=$(ls "$out" 2>/dev/null | sed 's/^native-//' | sort -n | tail -n 1)
start=$(( ${last:-0} + 1 ))
echo "start_superbatch=$start" >> "runs/$run/starts.log"
for (( superbatch = start; superbatch <= end; superbatch++ )); do
  sleep "$STEP_SECONDS"
  echo "superbatch $superbatch/$end | 100k pos/s | started: now | ETA: soon"
  mkdir "$out/native-$superbatch"
done
"""


def expand(params: list[str]) -> dict[str, object]:
    template = templates.load_template(TEMPLATE)
    values = templates.parse_template_parameters("train-gpu", template, params)
    return templates.expand_template("train-gpu", TEMPLATE, template, values, config={})


class TemplateTests(unittest.TestCase):
    def test_a_gpu_task_that_runs_the_nnue_trainer_on_the_run_build(self) -> None:
        manifest = expand(["--training", "enyo-29.5.1"])
        self.assertEqual("train", manifest["kind"])
        self.assertEqual("~/code/chess/nnue", manifest["work_dir"])
        self.assertEqual({"timing": "fixed", "threads": 20, "memory_mb": 0, "gpu": 1}, manifest_task_resources(manifest))
        self.assertTrue(workers.manifest_takes_hosts(manifest))
        tasks = manifest["tasks"]
        assert isinstance(tasks, list)
        self.assertEqual(1, len(tasks))
        self.assertIn("tools/bullet/train all --build runs/enyo-29.5.1/build.resolved.json", tasks[0]["command"])
        self.assertNotIn("--force", tasks[0]["command"])  # a rerun resumes; it never starts over

    def test_threads_and_checkout_are_parameters(self) -> None:
        manifest = expand(["--training", "r", "--threads", "8", "--nnue-repo", "~/nnue"])
        self.assertEqual(8, manifest_task_resources(manifest)["threads"])
        self.assertEqual("~/nnue", manifest["work_dir"])


class LocalStopResumeTests(unittest.TestCase):
    """A real run on the local worker, with a stand-in trainer."""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.runs = self.root / "forge-runs"
        self.cache = self.root / "worker-cache"
        self.repo = self.root / "nnue"
        trainer = self.repo / "tools" / "bullet" / "train"
        trainer.parent.mkdir(parents=True)
        trainer.write_text(FAKE_TRAINER, encoding="utf-8")
        trainer.chmod(0o755)
        build = self.repo / "runs" / "demo" / "build.resolved.json"
        build.parent.mkdir(parents=True)
        build.write_text(json.dumps({"run": "demo", "superbatches": 6}), encoding="utf-8")
        self.workers_file = self.root / "workers.json"
        workers.write_json(self.workers_file, {
            "schema": "forge.workers.v1",
            "workers": [{
                "host": "localhost", "profile": "localhost", "local": True, "cache_dir": str(self.cache),
                "python": sys.executable, "resources": ["cpu", "gpu"],
            }],
        })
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
            "STEP_SECONDS": "1",
        }
        self.addCleanup(self.stop_everything)

    def forge(self, *args: str, timeout: float = 120) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(ROOT / "forge.py"), *args], cwd=ROOT, env=self.env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)

    def stop_everything(self) -> None:
        self.forge("stop", "--all", "--force", timeout=60)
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

    def checkpoints(self) -> list[int]:
        out = self.repo / "runs" / "demo" / "checkpoints"
        return sorted(int(path.name.split("-")[1]) for path in out.glob("native-*")) if out.exists() else []

    def counts(self, run: str) -> dict[str, int]:
        return status_summary(workers.load_manifest(self.runs / run / "manifest.json"), lease_seconds=600)["counts"]

    def test_stop_and_resume_continue_from_the_last_checkpoint(self) -> None:
        started = self.forge("run", "train-gpu", "--training", "demo", "--nnue-repo", str(self.repo), "--threads", "1",
                             "--workers", str(self.workers_file), "--run", "train-demo")
        self.assertEqual(0, started.returncode, started.stdout + started.stderr)
        run = "train-demo"

        deadline = time.monotonic() + 30
        while len(self.checkpoints()) < 2 and time.monotonic() < deadline:
            time.sleep(0.2)
        self.assertGreaterEqual(len(self.checkpoints()), 2)

        stopped = self.forge("stop", run, "--force")
        self.assertEqual(0, stopped.returncode, stopped.stdout + stopped.stderr)
        kept = self.checkpoints()
        time.sleep(2.5)
        self.assertEqual(kept, self.checkpoints(), "the trainer kept running after stop")
        self.assertEqual(0, self.counts(run)["done"])

        resumed = self.forge("resume", run)
        self.assertEqual(0, resumed.returncode, resumed.stdout + resumed.stderr)
        deadline = time.monotonic() + 60
        while self.counts(run)["done"] == 0 and time.monotonic() < deadline:
            time.sleep(0.2)
        self.assertEqual(1, self.counts(run)["done"])

        self.assertEqual([1, 2, 3, 4, 5, 6], self.checkpoints())
        starts = (self.repo / "runs" / "demo" / "starts.log").read_text(encoding="utf-8").split()
        self.assertEqual(["start_superbatch=1", f"start_superbatch={kept[-1] + 1}"], starts)
        output = next((self.runs / run).glob("**/train_0000.checkpoint")).read_text(encoding="utf-8").strip()
        self.assertEqual("runs/demo/checkpoints/native-6", output)


if __name__ == "__main__":
    unittest.main()
