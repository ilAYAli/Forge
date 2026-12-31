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

from forge_lib import status, tasks, templates, workers  # noqa: E402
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

# Stands in for tools/bullet/trainer.sh: notes its arguments, and fails like the real one when CHECK_FAILS is set.
FAKE_CHECK = """#!/usr/bin/env bash
echo "$* allow=$ALLOW_STALE_TRAIN_HELPER" >> check.log
if [ -n "${CHECK_FAILS:-}" ] && [ "$ALLOW_STALE_TRAIN_HELPER" != 1 ]; then
  echo "error: this checkout is 3 commits behind origin/main" >&2
  exit 1
fi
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
        self.assertIn("BUILD=runs/enyo-29.5.1/build.resolved.json", tasks[0]["command"])
        self.assertIn("--arch 'architecture.json'", tasks[0]["command"])
        self.assertNotIn("--force", tasks[0]["command"])  # a rerun resumes; it never starts over

    def test_build_and_arch_files_are_parameters(self) -> None:
        manifest = expand(["--training", "enyo-32.0.2", "--build", "runs/enyo-32.0.2/build.forge.json",
                           "--arch", "runs/enyo-32.0.2/architecture.forge.json"])
        command = manifest["tasks"][0]["command"]  # type: ignore[index]
        self.assertIn("BUILD='runs/enyo-32.0.2/build.forge.json'", command)
        self.assertIn("--arch 'runs/enyo-32.0.2/architecture.forge.json'", command)

    def test_threads_and_checkout_are_parameters(self) -> None:
        manifest = expand(["--training", "r", "--threads", "8", "--nnue-repo", "~/nnue"])
        self.assertEqual(8, manifest_task_resources(manifest)["threads"])
        self.assertEqual("~/nnue", manifest["work_dir"])


class OneHostTests(unittest.TestCase):
    def test_a_run_must_name_exactly_one_host(self) -> None:
        for workers_arg in (None, "pwa-hak,pwa-llm", "  "):
            with self.assertRaises(SystemExit) as raised:
                templates.require_one_host("train-gpu", workers_arg)
            self.assertIn("--workers pwa-hak", str(raised.exception))
        templates.require_one_host("train-gpu", "pwa-hak")
        templates.require_one_host("train-gpu", "pwa-hak:max")

    def test_a_workers_file_must_hold_one_host(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "workers.json"
            workers.write_json(path, {"schema": "forge.workers.v1", "workers": [{"host": "a"}, {"host": "b"}]})
            with self.assertRaises(SystemExit):
                templates.require_one_host("train-gpu", str(path))
            workers.write_json(path, {"schema": "forge.workers.v1", "workers": [{"host": "a"}]})
            templates.require_one_host("train-gpu", str(path))

    def test_the_template_asks_for_one_host(self) -> None:
        self.assertIs(True, templates.load_template(TEMPLATE).get("one_host"))


class PinTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        run_dir = Path(self.dir.name) / "train-x"
        self.manifest = templates.materialize_manifest(
            expand(["--training", "enyo-1"]), run_name="train-x", run_dir=run_dir)
        self.task = self.manifest["tasks"][0]

    def claim(self, worker: str) -> dict[str, object] | None:
        return tasks.claim_task(self.manifest, worker=worker, profile=None, lease_seconds=600, retry_failed=True)

    def test_the_first_host_keeps_the_training(self) -> None:
        self.assertIsNotNone(self.claim("pwa-hak"))
        self.assertEqual("pwa-hak", tasks.task_pinned_host(self.manifest, self.task))
        tasks.release_claim(self.manifest, self.task, worker="pwa-hak", claim_id=None)
        # After a stop and resume another GPU host may ask first: it gets nothing.
        self.assertIsNone(self.claim("pwa-llm"))
        self.assertIsNotNone(self.claim("pwa-hak"))

    def test_a_training_started_before_pins_is_pinned_by_its_heartbeat(self) -> None:
        claimed = self.claim("pwa-hak")
        assert claimed is not None
        tasks.task_pin_path(self.manifest, self.task).unlink()
        tasks.update_claim_heartbeat(self.manifest, self.task, worker="pwa-hak",
                                     claim_id=str(claimed["claim"]["claim_id"]))
        self.assertEqual("pwa-hak", tasks.task_pinned_host(self.manifest, self.task))

    def test_other_kinds_are_not_pinned(self) -> None:
        self.assertFalse(tasks.task_pins_to_host({**self.manifest, "kind": "sprt"}))


class ProgressTests(unittest.TestCase):
    CONFIG = json.loads(TEMPLATE.read_text(encoding="utf-8"))["task"]["progress"]

    def parse(self, text: str) -> dict[str, object]:
        data = status.parse_task_progress_text(text, self.CONFIG, eta_epoch=time.time())
        assert data is not None
        return data

    def training_progress(self, log: str) -> dict[str, object]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train_0000.log"
            path.write_text(log, encoding="utf-8")
            data = self.parse(log)
            return status.with_training_end(path, data, log)

    def test_a_segmented_training_counts_to_its_real_end(self) -> None:
        # enyo-29.5.1: 205 superbatches left in the 131072 segment took 6h05m by the trainer's
        # ETA, and the 500 at 65536 after it about half as long each.
        log = (
            'forge-train-plan {"superbatches":4000,"batch_size":131072,'
            '"batch_size_from":{"superbatch":3500,"batch_size":65536}}\n'
            "batch_size=131072 batches_per_superbatch=1024 start_superbatch=3231 end_superbatch=3500 "
            "lr_superbatches=4000 weight_decay=0\n"
            "superbatch 3295/3500 | 1422k pos/s | started: 21:56 | ETA: 05:20 (in 6h05m)\n"
        )
        data = self.training_progress(log)
        self.assertEqual(4000, data["total"])
        per = 21900 / 205
        self.assertAlmostEqual(21900 + 500 * per / 2, data["eta_s"], places=3)

    def test_without_a_plan_the_trainer_end_is_used(self) -> None:
        log = (
            "batch_size=131072 batches_per_superbatch=1024 start_superbatch=1981 end_superbatch=3500 "
            "lr_superbatches=4000 weight_decay=0\n"
            "superbatch 3400/3500 | 935k pos/s | started: 22:28 | ETA: 02:00 (in 1h40m)\n"
        )
        data = self.training_progress(log)
        self.assertEqual(4000, data["total"])
        # The batch size after 3500 is unknown: each superbatch costs as much as now.
        self.assertAlmostEqual(6000 + 500 * 60, data["eta_s"], places=3)

    def test_the_last_segment_is_left_alone(self) -> None:
        log = ("lr_superbatches=4000\nsuperbatch 3600/4000 | 1400k pos/s | started: 05:20 | ETA: 11:00 (in 5h40m)\n")
        data = self.training_progress(log)
        self.assertEqual((4000, 20400.0), (data["total"], data["eta_s"]))

    def test_the_trainer_eta_is_used_in_either_format(self) -> None:
        line = "superbatch 3235/3500 | 1100k pos/s | started: 21:56 | ETA: 11:33 (in 11h33m)\n"
        self.assertEqual(41580.0, self.parse(line)["eta_s"])
        line = "superbatch 3235/3500 | 1100k pos/s | started: 21:56 | ETA: 05:26 · in 7h30m\n"
        self.assertEqual(27000.0, self.parse(line)["eta_s"])

    def test_a_resumed_training_counts_only_its_own_progress(self) -> None:
        text = "".join(f"superbatch {n}/3500 | 1100k pos/s | started: 21:56 | ETA: 21/12 09:04\n" for n in (3231, 3232, 3235))
        data = self.parse(text)
        self.assertEqual((3235, 3231), (data["done"], data["start"]))
        inferred = status.infer_progress_rate(data, {"started_epoch": time.time() - 600})
        assert inferred is not None
        # 4 superbatches in 600 s, not 3235.
        self.assertAlmostEqual(4 / 600, float(inferred["rate"]), places=4)

    def test_the_start_is_read_from_the_log_head_once_it_leaves_the_tail(self) -> None:
        manifest = expand(["--training", "enyo-29.5.1"])
        task = manifest["tasks"][0]
        with tempfile.TemporaryDirectory() as tmp:
            manifest["run_dir"] = tmp
            log = status.task_log_path(manifest, task)
            log.parent.mkdir(parents=True, exist_ok=True)
            # Many lines per superbatch: the start soon leaves an 8 KiB tail.
            log.write_text("".join(
                f"superbatch {n}/3500 | 1100k pos/s | started: 21:56 | ETA: 05:26 (in 7h30m)\n"
                for n in range(3231, 3245) for _ in range(40)
            ), encoding="utf-8")
            data = status.task_log_progress_data(manifest, task)
            assert data is not None
            self.assertEqual((3244, 3231), (data["done"], data["start"]))

    def test_no_rate_before_the_first_new_superbatch(self) -> None:
        data = {"done": 3231, "start": 3231, "total": 3500}
        self.assertNotIn("rate", status.infer_progress_rate(data, {"started_epoch": time.time() - 60}) or {})

    def test_the_graph_ends_where_the_training_ends(self) -> None:
        manifest = expand(["--training", "enyo-29.5.1"])
        task = manifest["tasks"][0]
        with tempfile.TemporaryDirectory() as tmp:
            manifest["run_dir"] = tmp
            log = status.task_log_path(manifest, task)
            log.parent.mkdir(parents=True, exist_ok=True)
            head = "batch_size=131072 start_superbatch=3231 end_superbatch=3500 lr_superbatches=4000\n"
            lines = "".join(
                f"superbatch \x1b[36m{n}\x1b[0m/\x1b[36m3500\x1b[0m | \x1b[36m1100\x1b[0mk pos/s | started: 21:56 | ETA: 05:26\n"
                for n in range(3231, 3240)
            )
            log.write_text(head + lines, encoding="utf-8")
            graph = status.task_log_progress_graph(manifest, task)
            assert graph is not None
            self.assertEqual(4000, graph["x_total"])
            # Without the startup line, the segment's end is all the log gives.
            log.write_text(lines, encoding="utf-8")
            graph = status.task_log_progress_graph(manifest, task)
            assert graph is not None
            self.assertEqual(3500, graph["x_total"])

    def test_the_web_axis_spans_a_start_and_an_end(self) -> None:
        import forge_lib.web as web

        start = web._HTML.index("    function graphXRange")
        end = web._HTML.index("    function graphScale(", start)
        probe = web._HTML[start:end] + """
console.log(JSON.stringify([
  graphXRange(4000), graphXRange({start: 3231, end: 4000}), graphXRange('3231:4000'),
  graphXRange(null), graphXRange(''), graphXTotalAttr({start: 3231, end: 4000}), graphXTotalAttr(500),
]));
"""
        result = subprocess.run(["node", "-e", probe], text=True, capture_output=True, check=False)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(
            [{"start": 0, "end": 4000}, {"start": 3231, "end": 4000}, {"start": 3231, "end": 4000},
             None, None, "3231:4000", "500"],
            json.loads(result.stdout),
        )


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
        trainer.with_name("trainer.sh").write_text(FAKE_CHECK)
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
            "STEP_SECONDS": "0.2",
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
        time.sleep(1.0)  # five superbatches at 0.2 s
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
        logs = "".join(path.read_text(encoding="utf-8", errors="replace") for path in (self.runs / run).rglob("*.log"))
        self.assertIn('forge-train-plan {"superbatches":6,"batch_size":null,"batch_size_from":null}', logs)


class TrainerCheckTests(unittest.TestCase):
    """An old checkout or trainer stops the task before the trainer starts."""

    def run_tasks(self, params: list[str], *, check: bool = True, fails: bool = True) -> list[tuple[int, str, bool]]:
        results = []
        for index, task in enumerate(expand(["--training", "demo", *params])["tasks"]):
            with tempfile.TemporaryDirectory() as tmp:
                repo = Path(tmp)
                (repo / "tools/bullet").mkdir(parents=True)
                (repo / "runs/demo").mkdir(parents=True)
                for name in ("build.json", "build.resolved.json"):
                    (repo / "runs/demo" / name).write_text(json.dumps({"superbatches": 1, "batch_size": 1024}))
                (repo / "runs/demo/architecture.json").write_text("{}")
                trainer = repo / "tools/bullet/train"
                trainer.write_text("#!/usr/bin/env bash\ntouch started\nmkdir -p runs/demo/checkpoints/native-1\n")
                trainer.chmod(0o755)
                if check:
                    (repo / "tools/bullet/trainer.sh").write_text(FAKE_CHECK)
                env = {**os.environ, "CHECK_FAILS": "1" if fails else ""}
                command = task["command"].replace("{output}", str(repo / f"rank{index}.checkpoint"))
                result = subprocess.run(["bash", "-c", command], cwd=repo, env=env, capture_output=True, text=True)
                if check:
                    self.assertIn("check demo allow=", (repo / "check.log").read_text())
                results.append((result.returncode, result.stderr, (repo / "started").exists()))
        self.assertEqual(1, len(results))
        return results

    def test_a_stale_trainer_is_refused(self) -> None:
        for code, stderr, started in self.run_tasks([]):
            self.assertEqual((1, False), (code, started), stderr)
            self.assertIn("error: this checkout is 3 commits behind", stderr)

    def test_a_checkout_without_the_check_is_refused(self) -> None:
        for code, stderr, started in self.run_tasks(["--allow-stale-trainer", "1"], check=False):
            self.assertEqual((2, False), (code, started), stderr)
            self.assertIn("no tools/bullet/trainer.sh", stderr)

    def test_a_good_or_allowed_trainer_starts(self) -> None:
        for params, fails in (([], False), (["--allow-stale-trainer", "1"], True)):
            for code, stderr, started in self.run_tasks(params, fails=fails):
                self.assertEqual((0, True), (code, started), stderr)


if __name__ == "__main__":
    unittest.main()
