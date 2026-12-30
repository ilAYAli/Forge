from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forge_lib import holds, shell, workers  # noqa: E402
from forge_lib.templates import resolve_sibling_link  # noqa: E402


class PausedHostTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.seen: dict[str, str] = {}
        for patcher in (
            mock.patch.object(holds, "holds_path", return_value=self.root / "holds.json"),
            mock.patch.object(shell, "run_worker_shell", side_effect=self.run_shell),
            mock.patch.object(workers, "run_worker_shell", side_effect=self.run_shell),
            mock.patch.object(shell, "sh_jobs_dir", return_value=self.root),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        holds.set_hold("a", "0", reason="training", seconds=None)
        holds.set_hold("b", "8", reason=None, seconds=None)

    def run_shell(self, worker, command, **_kwargs):
        self.seen[worker["host"]] = command
        return subprocess.CompletedProcess(["sh"], 0, stdout="ok\n", stderr="")

    def call(self, function, **values) -> str:
        args = {"workers": "a,b,c", "command": "make", "jobs": None, "remote_timeout_seconds": 5.0, **values}
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(0, function(argparse.Namespace(**args)))
        return err.getvalue()

    def test_sh_skips_a_paused_host_and_passes_limits(self) -> None:
        err = self.call(shell.cmd_sh)
        self.assertIn("skipped a: paused (training)", err)
        self.assertEqual({"b": "export FORGE_HOST_LIMIT=8\nmake", "c": "make"}, self.seen)

    def test_detached_sh_does_the_same(self) -> None:
        self.call(shell.cmd_sh, detach=True)
        self.assertEqual({"b", "c"}, set(self.seen))
        self.assertIn("FORGE_HOST_LIMIT=8", self.seen["b"])
        self.assertNotIn("FORGE_HOST_LIMIT", self.seen["c"])

    def test_include_paused_tells_the_command(self) -> None:
        self.assertNotIn("skipped", self.call(shell.cmd_sh, include_paused=True))
        self.assertEqual("export FORGE_HOST_LIMIT=0\nmake", self.seen["a"])

    def test_naming_only_a_paused_host_is_an_error(self) -> None:
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            shell.cmd_sh(argparse.Namespace(workers="a", command="make", jobs=None, remote_timeout_seconds=5.0))
        self.assertEqual({}, self.seen)

    def test_update_skips_a_paused_host(self) -> None:
        err = self.call(workers.cmd_update, remote="origin", branch="main", timeout_seconds=5.0, all=False, require_clean=False)
        self.assertIn("skipped a: paused (training)", err)
        self.assertEqual({"b", "c"}, set(self.seen))

    def test_sync_skips_a_paused_host(self) -> None:
        source = self.root / "x.nn"
        source.write_text("x")
        with mock.patch.object(shell, "sync_inputs_to_worker", return_value=True) as sync:
            err = self.call(shell.cmd_sync, source=str(source), destination="/tmp/x.nn")
        self.assertIn("skipped a: paused (training)", err)
        self.assertEqual({"b", "c"}, {call.args[0]["host"] for call in sync.call_args_list})


class DeployScriptTests(unittest.TestCase):
    """The command deploy_enyo.sh sends, run against a small repository."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        origin, bin_dir = self.home / "origin", self.home / "bin"
        bin_dir.mkdir()
        (bin_dir / "forge").write_text('#!/bin/bash\nsh -c "${@: -1}"\n')
        (bin_dir / "forge").chmod(0o755)
        (origin / "scripts").mkdir(parents=True)
        (origin / "scripts" / "deploy.sh").write_text('#!/bin/bash\n# --tune\nmkdir -p build\necho "jobs=$OMP_NUM_THREADS args=$*"\necho x > build/enyo\n')
        (origin / "scripts" / "deploy.sh").chmod(0o755)
        self.env = {**os.environ, "HOME": str(self.home), "PATH": f"{bin_dir}:{os.environ['PATH']}",
                    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        self.env.pop("FORGE_HOST_LIMIT", None)
        for command in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-qm", "x"]):
            subprocess.run(command, cwd=origin, env=self.env, check=True)
        (self.home / "code" / "chess").mkdir(parents=True)
        subprocess.run(["git", "clone", "-q", str(origin), str(self.home / "code/chess/enyo")], env=self.env, check=True)
        self.name = "enyo_" + subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=origin, env=self.env, text=True).strip()
        self.engines = self.home / "assets" / "engines"
        self.engines.mkdir(parents=True)
        (self.engines / "enyo_old").write_text("old")
        (self.engines / "candidate").symlink_to(self.engines / "enyo_old")
        time.sleep(0.05)

    def deploy(self, limit: str | None = None, *args: str) -> str:
        env = {**self.env, **({"FORGE_HOST_LIMIT": limit} if limit else {})}
        result = subprocess.run(["bash", str(ROOT / "scripts/deploy_enyo.sh"), *args], env=env, text=True, capture_output=True)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        return result.stdout

    def resolved(self) -> str:
        source = (ROOT / "scripts/sprt_engine.sh").read_text()
        function = re.search(r"^resolve_engine\(\) \{.*?^\}", source, re.S | re.M).group(0)
        return Path(subprocess.check_output(
            ["bash", "-c", function + '\nresolve_engine "$HOME/assets/engines/candidate"'],
            env=self.env, text=True, stderr=subprocess.DEVNULL).strip()).name

    def assert_resolves(self, name: str) -> None:
        self.assertEqual(name, self.resolved())
        self.assertEqual(name, resolve_sibling_link(self.engines / "candidate").name)

    def test_forge_keeps_a_link_out_of_the_directory(self) -> None:
        (self.home / "stockfish").write_text("x")
        link = self.engines / "stockfish"
        link.symlink_to(self.home / "stockfish")
        self.assertEqual(link, resolve_sibling_link(link))

    def test_forge_follows_relative_links_and_chains(self) -> None:
        (self.engines / "latest").symlink_to("candidate")
        self.assertEqual("enyo_old", resolve_sibling_link(self.engines / "latest").name)

    def test_paused_host_notes_the_engine_and_a_later_build_clears_it(self) -> None:
        self.assert_resolves("enyo_old")
        self.assertIn("not built", self.deploy("0"))
        self.assertEqual("enyo_old", (self.engines / "candidate").resolve().name)
        self.assertFalse((self.engines / self.name).exists())
        self.assert_resolves(self.name)
        self.deploy()
        self.assertFalse((self.engines / ".candidate.pending").exists())
        self.assertEqual(self.name, (self.engines / "candidate").resolve().name)
        self.assert_resolves(self.name)

    def test_link_changed_by_hand_afterwards_wins(self) -> None:
        self.deploy("0%")
        time.sleep(0.05)
        (self.engines / "candidate").unlink()
        (self.engines / "candidate").symlink_to(self.engines / "enyo_old")
        self.assert_resolves("enyo_old")

    def test_limited_host_builds_within_its_limit(self) -> None:
        self.assertIn("jobs=1 ", self.deploy("1"))

    def test_tuning_build_is_made_only_when_asked_for(self) -> None:
        self.assertIn("args=--candidate\n", self.deploy())
        self.assertIn("skipping build", self.deploy())
        # The normal build alone does not make up for a missing tuning build.
        self.assertIn("args=--candidate --tune\n", self.deploy(None, "--tune"))
        (self.engines / f"{self.name}_tune").write_text("x")
        (self.engines / f"{self.name}_tune").chmod(0o755)
        self.assertIn("skipping build", self.deploy(None, "--tune"))


if __name__ == "__main__":
    unittest.main()
