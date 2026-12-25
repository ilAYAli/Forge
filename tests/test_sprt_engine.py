"""scripts/sprt_engine.sh: the SPRT bounds it is given, the Elo gate of Enyo's
AGENTS.md as one option (with its early reject), and the hosts it leaves out.
Forge is a fake that records its arguments."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forge_lib import holds, templates  # noqa: E402

FAKE_FORGE = r"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
log = Path(os.environ["FAKE_LOG"])
with log.open("a") as handle:
    handle.write(json.dumps(sys.argv[1:]) + "\n")
if sys.argv[1] == "status":
    states = sorted(Path(os.environ["FAKE_STATUS"]).glob("*.json"))
    counter = Path(os.environ["FAKE_STATUS"]) / "next"
    index = int(counter.read_text()) if counter.exists() else 0
    stopped = Path(os.environ["FAKE_STATUS"]) / "stopped"
    if stopped.exists():
        print(stopped.read_text())
        sys.exit(0)
    print(states[min(index, len(states) - 1)].read_text())
    counter.write_text(str(index + 1))
elif sys.argv[1] == "stop":
    states = sorted(Path(os.environ["FAKE_STATUS"]).glob("*.json"))
    counter = Path(os.environ["FAKE_STATUS"]) / "next"
    index = int(counter.read_text()) - 1
    payload = json.loads(states[index].read_text())
    payload["state"] = "stopped"
    (Path(os.environ["FAKE_STATUS"]) / "stopped").write_text(json.dumps(payload))
"""


def status(state: str, games: int, elo: float, ci: float, los: float, llr: float = 0.1, bound: float = 2.94,
           decision: str = "") -> dict:
    fields = [f"elo={elo:+.1f}", f"ci={ci}", f"llr={llr}/{bound} (3%)", f"los={los}%", f"games={games}/10k"]
    if decision:
        fields.append(f"sprt={decision}")
    return {"state": state, "display": {"fields": fields}}


@unittest.skipUnless(shutil.which("jq"), "needs jq")
class SprtEngineScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        for directory in ("assets/engines", "assets/nets", "bin", "status",
                          "assets/books/AntiDraw_V2.1/WOMP_Openings_V1/WOMP_V1_+150_+159"):
            (self.home / directory).mkdir(parents=True)
        (self.home / "assets/books/AntiDraw_V2.1/WOMP_Openings_V1/WOMP_V1_+150_+159/WOMP_V1_6mvs_big_+140_+169.epd").write_text("")
        for name in ("enyo_aaa", "enyo_bbb"):
            (self.home / "assets/engines" / name).write_text("")
        (self.home / "assets/nets/n.nn").write_text("")
        forge = self.home / "bin" / "forge"
        forge.write_text(FAKE_FORGE)
        forge.chmod(0o755)
        self.log = self.home / "forge.log"
        self.env = {
            **os.environ, "HOME": str(self.home), "PATH": f"{self.home / 'bin'}:{os.environ['PATH']}",
            "FAKE_LOG": str(self.log), "FAKE_STATUS": str(self.home / "status"),
            "ENYO": str(self.home / "no-enyo"),
        }

    def statuses(self, *payloads: dict) -> None:
        for index, payload in enumerate(payloads):
            (self.home / "status" / f"{index:02d}.json").write_text(json.dumps(payload))

    def run_script(self, *args: str) -> tuple[list[str], list[list[str]], str]:
        result = subprocess.run(
            ["bash", str(ROOT / "scripts/sprt_engine.sh"), "--candidate", "enyo_aaa", "--reference", "enyo_bbb",
             "--candidate-net", "n.nn", "--reference-net", "n.nn", *args],
            env=self.env, capture_output=True, text=True, check=False,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        sprt = next(call for call in calls if call[0] == "sprt")
        return sprt, calls, result.stdout + result.stderr

    @staticmethod
    def option(call: list[str], name: str) -> str | None:
        return call[call.index(name) + 1] if name in call else None

    def test_by_default_a_training_host_plays_no_games(self) -> None:
        self.statuses(status("done", 4000, 1.0, 5.0, 60.0))
        sprt, _, _ = self.run_script()
        self.assertIn("--exclude-training-hosts", sprt)
        self.assertIn("--wait", sprt)
        self.assertEqual(("0", "5", "1e-300", "4000"), (
            self.option(sprt, "--elo0"), self.option(sprt, "--elo1"), self.option(sprt, "--alpha"), self.option(sprt, "--games")))

    def test_hosts_can_be_excluded_and_a_training_host_let_in(self) -> None:
        self.statuses(status("done", 4000, 1.0, 5.0, 60.0))
        sprt, _, _ = self.run_script("--exclude-workers", "pwa-llm,pwa-mbp", "--include-training-hosts", "--elo1", "2.5")
        self.assertEqual("pwa-llm,pwa-mbp", self.option(sprt, "--exclude-workers"))
        self.assertNotIn("--exclude-training-hosts", sprt)
        self.assertEqual("2.5", self.option(sprt, "--elo1"))

    def test_the_gate_is_the_documented_one(self) -> None:
        self.statuses(status("done", 10000, 0.8, 2.4, 74.0, llr=0.4, bound=2.2))
        sprt, calls, output = self.run_script("--gate")
        self.assertEqual(("0", "1.5", "0.1", "0.1", "10000", "logistic", "2000,4000"), (
            self.option(sprt, "--elo0"), self.option(sprt, "--elo1"), self.option(sprt, "--alpha"),
            self.option(sprt, "--beta"), self.option(sprt, "--games"), self.option(sprt, "--sprt-model"),
            self.option(sprt, "--reject-at")))
        # Forge stops the run at the bounds and at the reject checks itself.
        self.assertIn("--wait", sprt)
        self.assertNotIn("stop", [call[0] for call in calls])
        self.assertIn("kept only if it simplifies the code", output)

    def test_without_the_gate_the_model_is_fastchess_default(self) -> None:
        self.statuses(status("done", 4000, 1.0, 5.0, 60.0))
        sprt, _, _ = self.run_script()
        self.assertEqual("normalized", self.option(sprt, "--sprt-model"))
        self.assertNotIn("--reject-at", sprt)

    def test_the_gate_reports_forges_early_reject(self) -> None:
        self.statuses(status("done", 2004, -6.0, 5.0, 3.0, llr=-1.1, bound=2.2, decision="rejected_at_2000"))
        _, _, output = self.run_script("--gate")
        self.assertIn("rejected early at 2000 games: elo + ci = -6.0 + 5.0 < 0", output)

    def test_the_gate_reports_a_bound(self) -> None:
        self.statuses(status("done", 6100, -2.0, 3.0, 9.0, llr=-2.21, bound=2.2, decision="H0_accepted"))
        _, _, output = self.run_script("--gate")
        self.assertIn("H0 accepted", output)


    def test_the_neutral_gate_is_the_simplification_rule(self) -> None:
        self.statuses(status("done", 5200, 0.3, 2.9, 58.0, llr=2.21, bound=2.2, decision="H1_accepted"))
        sprt, calls, output = self.run_script("--gate-neutral")
        self.assertEqual(("-2.5", "0.5", "0.1", "0.1", "10000", "logistic", "2000,4000"), (
            self.option(sprt, "--elo0"), self.option(sprt, "--elo1"), self.option(sprt, "--alpha"),
            self.option(sprt, "--beta"), self.option(sprt, "--games"), self.option(sprt, "--sprt-model"),
            self.option(sprt, "--reject-at")))
        self.assertNotIn("stop", [call[0] for call in calls])
        self.assertIn("not worse (H1 accepted)", output)

    def test_the_neutral_gate_says_worse_at_the_lower_bound(self) -> None:
        self.statuses(status("done", 4800, -2.6, 3.0, 4.0, llr=-2.25, bound=2.2, decision="H0_accepted"))
        _, _, output = self.run_script("--gate-neutral")
        self.assertIn("worse (H0 accepted)", output)
        self.assertNotIn("not worse", output)

    def test_the_neutral_gate_decides_at_the_cap_by_the_sign_of_the_llr(self) -> None:
        self.statuses(status("done", 10000, -0.6, 2.4, 31.0, llr=0.3, bound=2.2))
        _, _, output = self.run_script("--gate-neutral")
        self.assertIn("not worse at the cap (no bound reached; LLR >= 0)", output)
        self.statuses(status("done", 10000, -1.4, 2.4, 13.0, llr=-0.4, bound=2.2))
        _, _, output = self.run_script("--gate-neutral")
        self.assertIn("worse at the cap (no bound reached; LLR < 0)", output)

    def test_the_neutral_gate_keeps_the_early_reject(self) -> None:
        self.statuses(status("done", 2004, -6.0, 5.0, 3.0, llr=-1.1, bound=2.2, decision="rejected_at_2000"))
        _, _, output = self.run_script("--gate-neutral")
        self.assertIn("worse: rejected early at 2000 games: elo + ci = -6.0 + 5.0 < 0", output)

    def test_the_two_gates_exclude_each_other(self) -> None:
        result = subprocess.run(
            ["bash", str(ROOT / "scripts/sprt_engine.sh"), "--gate", "--gate-neutral"],
            env=self.env, capture_output=True, text=True, check=False,
        )
        self.assertEqual(2, result.returncode)
        self.assertIn("exclude each other", result.stderr)

class ExcludedWorkersTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workers = Path(tmp.name) / "workers.json"
        self.workers.write_text(json.dumps({"schema": "forge.workers.v1", "workers": [
            {"host": "pwa-llm", "resources": ["cpu", "gpu"]}, {"host": "pwa-hak"}, {"host": "pwa-mbp"},
        ]}))

    def hosts(self, **options: object) -> list[str]:
        run_options = argparse.Namespace(**options)
        with mock.patch("sys.stderr"):
            path = templates.excluded_workers_arg(run_options, str(self.workers))
        return [worker["host"] for worker in json.loads(Path(path).read_text())["workers"]]

    def test_excluded_hosts_are_left_out(self) -> None:
        self.assertEqual(["pwa-hak"], self.hosts(exclude_workers="pwa-llm, pwa-mbp"))

    def test_a_running_trainings_host_is_left_out_when_asked(self) -> None:
        with mock.patch.object(holds, "training_hosts", return_value={"pwa-llm": "train-enyo-32.1.1"}):
            self.assertEqual(["pwa-hak", "pwa-mbp"], self.hosts(exclude_training_hosts=True))
            self.assertEqual(str(self.workers), templates.excluded_workers_arg(argparse.Namespace(), str(self.workers)))

    def test_only_a_trainings_hold_counts(self) -> None:
        owned = {
            "pwa-llm": {"run:train-enyo-32.1.1": {"limit": "4"}},
            "pwa-hak": {"run:sprt-x": {"limit": "0"}},
            "pwa-mbp": {"keep the desktop responsive": {"limit": "6"}},
        }
        with mock.patch.object(holds, "active_owned_holds", return_value=owned), \
                mock.patch.object(holds, "run_dir_for_name", side_effect=lambda name: Path("/nonexistent") / name):
            self.assertEqual({"pwa-llm": "train-enyo-32.1.1"}, holds.training_hosts())


if __name__ == "__main__":
    unittest.main()
