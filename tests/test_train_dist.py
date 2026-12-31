"""The train-dist template: one training across several GPU hosts (local SGD), one rank per host."""

from __future__ import annotations

import io
import json
import time
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import status, templates, train_progress, training  # noqa: E402
from forge_lib.capacity import manifest_task_resources  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "templates" / "train-dist.template.json"

# Stands in for tools/bullet/train: "run" logs a sync per superbatch and saves checkpoints; "export" leaves a mark.
FAKE_TRAINER = """#!/usr/bin/env bash
set -euo pipefail
action="$1"; build="$3"
run=$(basename "$(dirname "$build")")
out="runs/$run/checkpoints"
if [ "$action" = export ]; then touch "runs/$run/exported"; exit 0; fi
env | grep '^ENYO_BULLET_DISTRIBUTED_' | sort > "runs/$run/env.$ENYO_BULLET_DISTRIBUTED_SHARD"
end=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["superbatches"])' "$build")
echo "distributed members=$ENYO_BULLET_DISTRIBUTED_MEMBERS shard=$ENYO_BULLET_DISTRIBUTED_SHARD batches_per_superbatch=512 of 1024 reset_optimiser=false"
mkdir -p "$out"
for (( superbatch = 1; superbatch <= end; superbatch++ )); do
  echo "distributed sync: run=$run superbatch=$superbatch"
  mkdir -p "$out/native-$superbatch"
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


def gpu_hosts(*names: str) -> dict[str, object]:
    return {"schema": "forge.workers.v1", "workers": [{"host": name, "resources": ["cpu", "gpu"]} for name in names]}


def expand(params: list[str], hosts: tuple[str, ...] = ("pwa-hak", "pwa-5090")) -> tuple[dict, dict]:
    template = templates.load_template(TEMPLATE)
    values = templates.parse_template_parameters("train-dist", template, params)
    values, payload = training.prepare_rank_per_host(values, gpu_hosts(*hosts))
    manifest = templates.expand_template("train-dist", TEMPLATE, template, values, config={})
    training.attach_rank_hosts(manifest, payload)
    return manifest, payload


class TemplateTests(unittest.TestCase):
    def test_one_pinned_rank_per_host_with_the_coordinator_first(self) -> None:
        manifest, _payload = expand(["--training", "enyo-32.0.3"])
        self.assertEqual("train", manifest["kind"])
        self.assertEqual(1, manifest_task_resources(manifest)["gpu"])
        ranks = [(task["claim_worker"], task["strict_claim_worker"]) for task in manifest["tasks"]]
        self.assertEqual([("pwa-hak", True), ("pwa-5090", True)], ranks)
        first, second = (task["command"] for task in manifest["tasks"])
        self.assertIn("ENYO_BULLET_DISTRIBUTED_MEMBERS=2 ENYO_BULLET_DISTRIBUTED_SHARD=0 ", first)
        self.assertIn("ENYO_BULLET_DISTRIBUTED_SHARD=1 ", second)
        self.assertIn("ENYO_BULLET_DISTRIBUTED_NUM_PEERS=1 ", first)
        self.assertIn("COORDINATOR_ADDR=pwa-hak:9219", second)
        self.assertIn("ENYO_BULLET_DISTRIBUTED_RUN_ID=enyo-32.0.3 ", first)
        self.assertIn("tools/bullet/train run --build", first)
        self.assertNotIn("ENYO_BULLET_DISTRIBUTED_DATA", first)  # layer-stacks shards by board hash

    def test_the_coordinator_can_be_chosen(self) -> None:
        manifest, _payload = expand(["--training", "r", "--coordinator", "pwa-5090"])
        self.assertEqual(["pwa-5090", "pwa-hak"], [task["claim_worker"] for task in manifest["tasks"]])
        self.assertIn("COORDINATOR_ADDR=pwa-5090:9219", manifest["tasks"][1]["command"])

    def test_three_hosts_make_three_ranks(self) -> None:
        manifest, _payload = expand(["--training", "r"], ("pwa-llm", "pwa-hak", "pwa-5090"))
        self.assertEqual(3, len(manifest["tasks"]))
        self.assertIn("ENYO_BULLET_DISTRIBUTED_NUM_PEERS=2 ", manifest["tasks"][0]["command"])

    def test_bad_host_lists_are_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "for one host use train-gpu"):
            training.prepare_rank_per_host({}, gpu_hosts("pwa-hak"))
        for hosts, coordinator in ((("pwa-hak",), ""), (("pwa-hak", "pwa-5090"), "pwa-llm")):
            with self.subTest(hosts=hosts, coordinator=coordinator), self.assertRaises(SystemExit):
                training.prepare_rank_per_host({"coordinator": coordinator}, gpu_hosts(*hosts))
        with self.assertRaises(SystemExit):
            training.prepare_rank_per_host({}, {"workers": [{"host": "a", "resources": ["cpu"]}, {"host": "b", "resources": ["cpu", "gpu"]}]})

    def test_a_failed_rank_is_not_retried_alone(self) -> None:
        template = templates.load_template(TEMPLATE)
        options = templates.apply_template_run_defaults("train-dist", templates.parse_run_options([])[0], template)
        self.assertEqual((False, 1, True), (options.retry_failed, options.task_attempts, options.fail_on_fail))


class ProgressFilterTests(unittest.TestCase):
    def test_each_sync_gets_a_progress_line_with_the_group_rate(self) -> None:
        times = iter([0.0, 90.0, 100.0, 110.0])  # the first interval holds the loaders' startup
        out = io.StringIO()
        train_progress.progress_lines([
            "distributed members=2 shard=0 batches_per_superbatch=512 of 1024 reset_optimiser=false\n",
            "distributed sync: run=r superbatch=9\n",
            "distributed sync: run=r superbatch=10\n",
            "distributed sync: run=r superbatch=11\n",
            "batch_size=65536 batches_per_superbatch=1024 start_superbatch=12 end_superbatch=20\n",
            "distributed sync: run=r superbatch=12\n",
        ], 20, out, batch_size=131072, clock=lambda: next(times))
        lines = [line for line in out.getvalue().splitlines() if line.startswith("superbatch ")]
        self.assertEqual(["superbatch 9/20", "superbatch 10/20", "superbatch 11/20 | 13422k pos/s",
                          "superbatch 12/20 | 6711k pos/s"], lines)

    def test_other_shards_report_progress_without_the_rate(self) -> None:
        times = iter([100.0, 110.0])
        out = io.StringIO()
        train_progress.progress_lines([
            "distributed members=2 shard=1 batches_per_superbatch=512 of 1024 reset_optimiser=false\n",
            "distributed sync: run=r superbatch=10\n",
            "distributed sync: run=r superbatch=11\n",
        ], 20, out, batch_size=131072, clock=lambda: next(times))
        self.assertIn("superbatch 11/20\n", out.getvalue())
        self.assertNotIn("pos/s", out.getvalue())


class StatusTests(unittest.TestCase):
    def test_ranks_on_the_same_superbatch_are_not_added_up(self) -> None:
        def rank(done: int) -> dict[str, object]:
            return {"state": "running", "progress_data": {"kind": "metadata", "done": done, "total": 4000, "unit": "superbatches"}}
        summary = {"metadata": {"kind": "train"}, "tasks": 2, "counts": {"done": 0}, "active": [rank(2400), rank(2401)]}
        self.assertEqual("progress=superbatches=2400/4000", status.summary_progress(summary))
        self.assertAlmostEqual(2400.5 / 4000, status.run_progress_fraction(summary))


class CommandTests(unittest.TestCase):
    def test_each_rank_runs_its_shard_and_only_the_coordinator_exports(self) -> None:
        manifest, _payload = expand(["--training", "enyo-t"])
        with tempfile.TemporaryDirectory() as tmp:
            repo, bin_dir = Path(tmp, "nnue"), Path(tmp, "bin")
            (repo / "runs/enyo-t").mkdir(parents=True)
            (repo / "runs/enyo-t/build.json").write_text(json.dumps({"superbatches": 3, "batch_size": 131072}))
            (repo / "runs/enyo-t/architecture.json").write_text("{}")
            trainer = repo / "tools/bullet/train"
            trainer.parent.mkdir(parents=True)
            trainer.write_text(FAKE_TRAINER)
            trainer.chmod(0o755)
            trainer.with_name("trainer.sh").write_text(FAKE_CHECK)
            bin_dir.mkdir()
            # As on a worker: no forge on PATH; the worker's own copy is FORGE_RUNNER.
            env = {**os.environ, "FORGE_RUNNER": str(ROOT / "forge.py")}
            for index, task in enumerate(manifest["tasks"]):
                output = Path(tmp, f"rank{index}.checkpoint")
                (repo / "runs/enyo-t/exported").unlink(missing_ok=True)
                command = task["command"].replace("{output}", str(output))
                result = subprocess.run(["bash", "-c", command], cwd=repo, env=env, capture_output=True, text=True)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertIn("superbatch 3/3", result.stdout)
                self.assertIn('forge-train-plan {"superbatches":3', result.stdout)
                self.assertEqual("runs/enyo-t/checkpoints/native-3", output.read_text().strip())
                variables = (repo / f"runs/enyo-t/env.{index}").read_text()
                self.assertIn(f"ENYO_BULLET_DISTRIBUTED_SHARD={index}\n", variables)
                self.assertIn("ENYO_BULLET_DISTRIBUTED_ROLE=" + ("coordinator" if index == 0 else "worker"), variables)
                self.assertEqual(index == 0, (repo / "runs/enyo-t/exported").exists())


    def test_without_the_filter_the_training_still_runs(self) -> None:
        manifest, _payload = expand(["--training", "enyo-t"])
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp, "nnue")
            (repo / "runs/enyo-t").mkdir(parents=True)
            (repo / "runs/enyo-t/build.json").write_text(json.dumps({"superbatches": 2, "batch_size": 131072}))
            (repo / "runs/enyo-t/architecture.json").write_text("{}")
            trainer = repo / "tools/bullet/train"
            trainer.parent.mkdir(parents=True)
            trainer.write_text(FAKE_TRAINER)
            trainer.chmod(0o755)
            trainer.with_name("trainer.sh").write_text(FAKE_CHECK)
            env = {key: value for key, value in os.environ.items() if key != "FORGE_RUNNER"}
            env["PATH"] = "/usr/bin:/bin"  # no forge anywhere
            output = Path(tmp, "rank0.checkpoint")
            command = manifest["tasks"][0]["command"].replace("{output}", str(output))
            result = subprocess.run(["bash", "-c", command], cwd=repo, env=env, capture_output=True, text=True)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn("progress filter not found", result.stderr)
            self.assertIn("distributed sync: run=enyo-t superbatch=2", result.stdout)
            self.assertEqual("runs/enyo-t/checkpoints/native-2", output.read_text().strip())


class TrainDistEtaTests(unittest.TestCase):
    def test_eta_comes_from_bullet_line_when_the_filter_line_is_last(self) -> None:
        """pwa-hak showed 23h56m (flat average rate) and pwa-5090 14h30m for the same training."""
        cfg = json.loads((Path(__file__).resolve().parents[1] / "templates" / "train-dist.template.json").read_text())["task"]["progress"]
        head = (
            'forge-train-plan {"superbatches":4000,"batch_size":131072,"batch_size_from":{"superbatch":3500,"batch_size":65536}}\n'
            "batch_size=131072 batches_per_superbatch=1024 start_superbatch=2531 end_superbatch=3500 lr_superbatches=4000 weight_decay=0\n"
        )
        tail = (
            "superbatch 3366/3500 | 971k pos/s | started: 19/12 02:04 | ETA: 14:39 (in 5h04m)\n"
            "distributed sync: run=enyo-32.0.3 superbatch=3366\n"
            "superbatch 3366/4000 | 1036k pos/s\n"
        )
        data = status.parse_task_progress_text(tail, cfg, eta_epoch=0.0)
        self.assertEqual((3366, 3500, 5 * 3600 + 4 * 60), (data["done"], data["total"], data["eta_s"]))
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "train_0000.log"
            log.write_text(head + tail)
            result = status.with_training_end(log, data, tail)
        # 134 superbatches in 5h04m, then 500 at half the batch size.
        per = (5 * 3600 + 4 * 60) / 134
        self.assertEqual(4000, result["total"])
        self.assertAlmostEqual(5 * 3600 + 4 * 60 + 500 * per / 2, result["eta_s"], delta=1.0)

    def test_eta_from_the_single_gpu_trainers_wall_clock_time(self) -> None:
        """enyo-32.1.1 showed 5d18h from its average since a slow restart; the
        trainer said 25/12 22:10 for superbatch 3500, which Forge did not read."""
        cfg = json.loads((Path(__file__).resolve().parents[1] / "templates" / "train-gpu.template.json").read_text())["task"]["progress"]
        line = (
            "superbatch \x1b[36m40\x1b[0m/\x1b[36m3500\x1b[0m | \x1b[36m1166\x1b[0mk pos/s"
            " | started: \x1b[36m02:03\x1b[0m | ETA: \x1b[36m25/12 22:10\x1b[0m\n"
        )
        now = time.mktime((2026, 12, 21, 2, 42, 0, 0, 0, -1))
        data = status.parse_task_progress_text(line, cfg, eta_epoch=now)
        self.assertEqual((40, 3500), (data["done"], data["total"]))
        self.assertEqual(time.mktime((2026, 12, 25, 22, 10, 0, 0, 0, -1)) - now, data["eta_s"])

    def test_a_january_eta_read_in_december_is_next_year(self) -> None:
        now = time.mktime((2026, 12, 30, 12, 0, 0, 0, 0, -1))
        self.assertEqual(
            time.mktime((2027, 1, 2, 8, 0, 0, 0, 0, -1)) - now,
            status.trainer_eta_seconds("superbatch 1/3500 | ETA: 02/01 08:00", now),
        )

    def test_a_training_runs_eta_is_its_trainers_not_the_average_since_start(self) -> None:
        """enyo-32.1.1's run line said 5d15h (average rate since a slow restart)
        while its only task, by the trainer, said 5d01h."""
        summary = {
            "run": "train-enyo-32.1.1-20261221-020244",
            "tasks": 1,
            "counts": {"claimed": 0, "done": 0, "fail": 0, "pending": 0, "running": 1, "stale": 0},
            "metadata": {"kind": "train"},
            "active": [{
                "state": "running",
                "progress_data": {
                    "kind": "metadata", "unit": "superbatches", "done": 50, "total": 4000,
                    "start": 21, "rate": 0.008092401919149825, "eta_s": 438257.0,
                },
            }],
        }
        self.assertEqual("progress=superbatches=50/4000, eta=5d01h", status.summary_progress(summary))


class TrainerCheckTests(unittest.TestCase):
    """An old checkout or trainer stops the task before the trainer starts."""

    def run_tasks(self, params: list[str], *, check: bool = True, fails: bool = True) -> list[tuple[int, str, bool]]:
        results = []
        for index, task in enumerate(expand(["--training", "demo", *params])[0]["tasks"]):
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
        self.assertEqual(2, len(results))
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
