from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import gate, tasks  # noqa: E402
from forge_lib.tasks import remote_forge_command  # noqa: E402


class GateTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(os.path.realpath(self.tmp.name))
        self.runs = self.root / "runs"
        self.data = self.root / "data"
        self.outside = self.root / "results"
        run = self.runs / "sprt-a"
        (run / "outputs").mkdir(parents=True)
        self.data.mkdir()
        self.outside.mkdir()
        (self.root / "secret").mkdir()
        # A symlinked path to the runs directory, like ~/code/chess/forge -> ~/sync/... on pwa-llm.
        (self.root / "alias").symlink_to(self.root)
        self.manifest = run / "manifest.json"
        self.manifest.write_text(json.dumps({
            "name": "sprt-a",
            "tasks": [{
                "id": "t0",
                "command": "true",
                "inputs": [{"source": str(self.data), "path": "~/inputs/x", "tree": "file-set"}],
                "outputs": [str(self.outside / "t0.bin")],
            }],
        }), encoding="utf-8")
        self.env = mock.patch.dict(os.environ, {
            "FORGE_RUNS_DIR": str(self.runs),
            "FORGE_CACHE_DIR": str(self.root / "cache"),
            "FORGE_DISABLE_COORDINATOR_DISPATCH": "1",
        })
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()


class DecideTests(GateTestCase):
    def forge(self, *args: str) -> gate.Decision:
        return gate.decide(remote_forge_command(list(args)))

    def test_worker_protocol_commands_pass(self) -> None:
        manifest = str(self.manifest)
        for args in (
            ["claim", "--manifest", manifest, "--worker", "w", "--json"],
            ["release", "--manifest", manifest, "--task", "t0"],
            ["heartbeat", "--manifest", manifest, "--worker", "w", "--json"],
            ["status", manifest, "--json", "--no-color"],
            ["version", "--json"],
            ["spsa-next", "--manifest", manifest, "--shard-index", "0"],
            ["coordinator-files", "cat", manifest],
        ):
            decision = self.forge(*args)
            self.assertTrue(decision.allowed, (args, decision.reason))
            self.assertEqual(args, decision.argv[2:])

    def test_other_forge_commands_are_refused(self) -> None:
        for args in (["sh", "id"], ["del", "sprt-a", "--force"], ["status"], ["worker", "set", "pwa-wrk:0"]):
            self.assertFalse(self.forge(*args).allowed, args)

    def test_manifest_outside_the_runs_directory_is_refused(self) -> None:
        decision = self.forge("claim", "--manifest", str(self.root / "secret" / "m.json"), "--json")
        self.assertFalse(decision.allowed)

    def test_dispatch_and_shells_are_refused(self) -> None:
        for command in (
            "env FORGE_COORDINATOR_DISPATCH=1 forge 'ls -l ~/assets'",
            "",
            "bash -i",
            "cat ~/.ssh/id_rsa",
            remote_forge_command(["version"]) + "; cat ~/.ssh/id_rsa",
            "command -v forge >/dev/null 2>&1 || true; exec forge version",
        ):
            self.assertFalse(gate.decide(command).allowed, command)

    def test_rsync_reads_and_writes_inside_the_runs_directory(self) -> None:
        output = self.runs / "sprt-a" / "outputs" / "t0.json"
        write = gate.decide(f"rsync --server -logDtpre.iLsfxCIvu . {output}")
        self.assertTrue(write.allowed, write.reason)
        self.assertEqual(["rrsync", "-wo", "-absolute", "-no-del", "-no-lock", str(self.runs)], write.argv)
        read = gate.decide(f"rsync --server --sender -logDtpre.iLsfxCIvu . {output}")
        self.assertTrue(read.allowed, read.reason)
        self.assertEqual("-ro", read.argv[1])

    def test_rsync_paths_are_rewritten_to_real_paths(self) -> None:
        alias = self.root / "alias" / "runs" / "sprt-a" / "outputs"
        decision = gate.decide(f"rsync --server -logDtpre.iLsfxCIvu . {alias}/")
        self.assertTrue(decision.allowed, decision.reason)
        rewritten = shlex.split(decision.env["SSH_ORIGINAL_COMMAND"])
        self.assertEqual(f"{self.runs}/sprt-a/outputs/", rewritten[-1])

    def test_rsync_declared_inputs_are_read_only_and_outputs_write_only(self) -> None:
        self.assertTrue(gate.decide(f"rsync --server --sender -logDtpre . {self.data}/").allowed)
        self.assertFalse(gate.decide(f"rsync --server -logDtpre . {self.data}/x").allowed)
        self.assertTrue(gate.decide(f"rsync --server -logDtpre . {self.outside}/t0.bin").allowed)
        self.assertFalse(gate.decide(f"rsync --server --sender -logDtpre . {self.outside}/t0.bin").allowed)

    def test_rsync_outside_allowed_paths_is_refused(self) -> None:
        for path in (
            str(self.root / "secret" / "x"),
            str(Path.home() / ".ssh" / "authorized_keys"),
            f"{self.runs}/../secret/x",
            "relative/path",
        ):
            for sender in ("", "--sender "):
                command = f"rsync --server {sender}-logDtpre . {path}"
                self.assertFalse(gate.decide(command).allowed, command)

    def test_barrier_commands_pass_and_variants_do_not(self) -> None:
        barrier = "/tmp/forge-distributed-train-train-1"
        self.assertTrue(gate.decide(f"mkdir -p {barrier}; touch {barrier}/pwa-hak.ready").allowed)
        self.assertTrue(gate.decide(f"find {barrier} -maxdepth 1 -type f | wc -l").allowed)
        self.assertFalse(gate.decide(f"mkdir -p {barrier}; touch {barrier}/x.ready; id").allowed)
        self.assertFalse(gate.decide("find / -maxdepth 1 -type f | wc -l").allowed)

    def test_git_fetch_only_under_configured_roots(self) -> None:
        repos = self.root / "repos"
        (repos / "nnue").mkdir(parents=True)
        with mock.patch("forge_lib.gate.load_config", return_value={"gate_git_fetch": [str(repos)]}):
            allowed = gate.decide(f"git-upload-pack '{repos}/nnue'")
            self.assertTrue(allowed.allowed, allowed.reason)
            self.assertEqual(["git-upload-pack", str(repos / "nnue")], allowed.argv)
            with mock.patch.dict(os.environ, {"HOME": str(self.root)}):
                relative = gate.decide("git-upload-pack 'repos/nnue'")
                self.assertTrue(relative.allowed, relative.reason)
            for command in (
                f"git-upload-pack '{self.root}/secret'",
                f"git-upload-pack '{repos}/../secret'",
                f"git-receive-pack '{repos}/nnue'",
                f"git-upload-pack '{repos}/nnue' extra",
            ):
                self.assertFalse(gate.decide(command).allowed, command)
        with mock.patch("forge_lib.gate.load_config", return_value={}):
            self.assertFalse(gate.decide(f"git-upload-pack '{repos}/nnue'").allowed)

    def test_only_the_changed_manifest_is_reread(self) -> None:
        other = self.runs / "sprt-b" / "manifest.json"
        other.parent.mkdir()
        other.write_text(json.dumps({"tasks": []}), encoding="utf-8")
        before = gate.declared_roots(self.runs)
        other.write_text(json.dumps({"tasks": [{"id": "t", "outputs": [str(self.root / "new" / "x")]}]}), encoding="utf-8")
        with mock.patch.object(gate, "_manifest_roots", wraps=gate._manifest_roots) as parse:
            after = gate.declared_roots(self.runs)
            gate.declared_roots(self.runs)
        self.assertEqual([call.args[0] for call in parse.call_args_list], [other])
        self.assertEqual(after.read, before.read)
        self.assertEqual(after.write, sorted([*before.write, str(self.root / "new")]))

    def test_removed_run_loses_its_roots(self) -> None:
        self.assertTrue(gate.declared_roots(self.runs).write)
        self.manifest.unlink()
        self.assertEqual(gate.declared_roots(self.runs), gate.Roots(read=[], write=[]))

    def test_outputs_inside_runs_are_not_cached(self) -> None:
        self.manifest.write_text(json.dumps({"tasks": [
            {"id": "t", "outputs": [str(self.runs / "sprt-a" / "outputs" / "t" / "x")]},
        ]}), encoding="utf-8")
        gate.declared_roots(self.runs)
        entries = json.loads((self.root / "cache" / gate.ROOTS_CACHE_NAME).read_text())["manifests"]
        self.assertEqual(entries[str(self.manifest)]["write"], [])

    def test_unwritable_cache_still_answers(self) -> None:
        with mock.patch.object(Path, "replace", side_effect=OSError("disk full")):
            self.assertEqual(gate.declared_roots(self.runs).write, [str(self.outside)])

    def test_roots_cache_follows_manifest_changes(self) -> None:
        self.assertTrue(gate.decide(f"rsync --server -logDtpre . {self.outside}/t0.bin").allowed)
        other = self.root / "other"
        other.mkdir()
        manifest = json.loads(self.manifest.read_text())
        manifest["tasks"][0]["outputs"] = [str(other / "t0.bin")]
        self.manifest.write_text(json.dumps(manifest) + " ")
        self.assertTrue(gate.decide(f"rsync --server -logDtpre . {other}/t0.bin").allowed)
        self.assertFalse(gate.decide(f"rsync --server -logDtpre . {self.outside}/t0.bin").allowed)


class GateCommandTests(GateTestCase):
    def run_gate(self, mode: str, command: str) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "SSH_ORIGINAL_COMMAND": command}
        return subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / "forge.py"), "gate-serve", "--worker", "w", "--mode", mode],
            env=env, capture_output=True, text=True, check=False,
        )

    def log(self) -> list[dict]:
        path = self.root / "cache" / "gate.log"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_enforce_refuses_and_logs(self) -> None:
        result = self.run_gate("enforce", "echo pwned")
        self.assertEqual(1, result.returncode)
        self.assertNotIn("pwned", result.stdout)
        self.assertIn("refused", result.stderr)
        self.assertFalse(self.log()[-1]["allowed"])

    def test_the_log_keeps_refusals_and_stays_small(self) -> None:
        allowed, refused = gate.Decision(True, "forge", "forge claim"), gate.Decision(False, "shell", "no")
        with mock.patch.object(gate, "cache_dir", return_value=self.root / "cache"), \
                mock.patch.object(gate, "LOG_MAX_BYTES", 2000):
            gate.log_decision("w", "enforce", "x", allowed)
            self.assertFalse((self.root / "cache" / "gate.log").exists())
            gate.log_decision("w", "audit", "x", allowed)
            gate.log_decision("w", "enforce", "x", refused)
            self.assertEqual([row["allowed"] for row in self.log()], [True, False])
            for _ in range(100):
                gate.log_decision("w", "enforce", "x" * 100, refused)
        files = sorted((self.root / "cache").glob("gate.log*"))
        self.assertEqual([path.name for path in files], ["gate.log", "gate.log.1"])
        self.assertLess(sum(path.stat().st_size for path in files), 5000)

    def test_audit_runs_the_request_and_logs_the_decision(self) -> None:
        result = self.run_gate("audit", "echo ran")
        self.assertEqual(0, result.returncode)
        self.assertEqual("ran", result.stdout.strip())
        entry = self.log()[-1]
        self.assertEqual(("audit", False, "shell"), (entry["mode"], entry["allowed"], entry["kind"]))

    def test_enforce_runs_an_allowed_forge_command(self) -> None:
        result = self.run_gate("enforce", remote_forge_command(["coordinator-files", "exists", str(self.manifest)]))
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(str(self.manifest), result.stdout.strip())


class CoordinatorFilesTests(GateTestCase):
    def files(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / "forge.py"), "coordinator-files", *args],
            capture_output=True, text=True, check=False,
        )

    def test_operations_inside_the_runs_directory(self) -> None:
        target = self.runs / "sprt-a" / "outputs" / "deep" / "dir"
        self.assertEqual(0, self.files("mkdir", str(target)).returncode)
        self.assertTrue(target.is_dir())
        marker = target / "f"
        marker.write_text("x")
        exists = self.files("exists", str(marker), str(target / "missing"))
        self.assertEqual([str(marker)], exists.stdout.splitlines())
        self.assertEqual("x", self.files("cat", str(marker)).stdout)
        self.assertEqual(0, self.files("rm", str(marker)).returncode)
        self.assertFalse(marker.exists())

    def test_home_relative_paths_are_expanded(self) -> None:
        # forge's argument handling hands coordinator-files ~/... for paths under $HOME.
        with mock.patch.dict(os.environ, {"HOME": str(self.root)}):
            target = "~/runs/sprt-a/outputs/home-rel"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1] / "forge.py"), "coordinator-files", "mkdir", target],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertTrue((self.runs / "sprt-a" / "outputs" / "home-rel").is_dir())
            self.assertFalse(gate.decide("rsync --server -logDtpre . ~/secret/x").allowed)
            self.assertTrue(gate.decide("rsync --server -logDtpre . ~/runs/sprt-a/outputs/x").allowed)

    def test_operations_outside_are_refused(self) -> None:
        secret = self.root / "secret" / "f"
        secret.write_text("s")
        for args in (("cat", str(secret)), ("rm", str(secret)), ("mkdir", str(self.root / "secret" / "d")), ("rm", str(self.data / "x"))):
            result = self.files(*args)
            self.assertEqual(1, result.returncode, args)
        self.assertTrue(secret.exists())


class AdminTests(GateTestCase):
    OLD = 'restrict,command="/home/me/.local/bin/forge gate --worker w1 --mode audit" ssh-ed25519 AAAAw1 forge-worker@w1'
    PERSONAL = "ssh-rsa AAAApersonal me@laptop"

    def setUp(self) -> None:
        super().setUp()
        self.home = mock.patch.dict(os.environ, {"HOME": str(self.root)})
        self.home.start()
        (self.root / ".ssh").mkdir()
        self.keys = self.root / ".ssh" / "authorized_keys"
        self.keys.write_text(self.PERSONAL + "\n" + self.OLD + "\n")

    def tearDown(self) -> None:
        self.home.stop()
        super().tearDown()

    def test_mode_switch_rewrites_entries_and_keeps_other_keys(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(0, gate.gate_set_mode([], "enforce"))
        lines = self.keys.read_text().splitlines()
        self.assertEqual(self.PERSONAL, lines[0])
        self.assertIn("gate-serve --worker w1 --mode enforce", lines[1])
        self.assertTrue(lines[1].endswith("ssh-ed25519 AAAAw1 forge-worker@w1"))
        self.assertEqual(0o600, self.keys.stat().st_mode & 0o777)
        self.assertTrue((self.root / ".ssh" / "authorized_keys.forge-bak").exists())
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(1, gate.gate_set_mode(["nope"], "audit"))

    def test_remove(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(0, gate.gate_remove("w1"))
        self.assertEqual([self.PERSONAL], self.keys.read_text().splitlines())

    def test_add_installs_the_key_and_warns_about_an_unrestricted_one(self) -> None:
        def fake_ssh(host, script):
            if "ssh-keygen -q" in script:
                out = ("--keys--\nSHA256:personalfp id_rsa\nSHA256:workerfp forge_worker\n"
                       "--pub--\nssh-ed25519 AAAAw2 forge-worker@w2\n")
                return subprocess.CompletedProcess([], 0, out, "")
            return subprocess.CompletedProcess([], 0, "{}", "")

        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch("forge_lib.gate._ssh", side_effect=fake_ssh),
            mock.patch("forge_lib.gate.coordinator_name", return_value="coord"),
            mock.patch("forge_lib.gate.unrestricted_fingerprints", return_value={"SHA256:personalfp"}),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            self.assertEqual(0, gate.gate_add("w2", "enforce"))
        entries = {entry["worker"]: entry for entry in gate.gated_workers()}
        self.assertEqual("enforce", entries["w2"]["mode"])
        self.assertEqual("ssh-ed25519 AAAAw2 forge-worker@w2", entries["w2"]["key"])
        self.assertIn("w1", entries)
        self.assertIn("w2: gated (enforce); test request ok", out.getvalue())
        self.assertIn("id_rsa logs into this coordinator without the gate", err.getvalue())

    def test_old_style_entry_still_serves(self) -> None:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / "forge.py"), "gate", "--worker", "w1", "--mode", "enforce"],
            env={**os.environ, "SSH_ORIGINAL_COMMAND": "id"}, capture_output=True, text=True, check=False,
        )
        self.assertEqual(1, result.returncode)
        self.assertIn("refused", result.stderr)


class WorkerSideTests(unittest.TestCase):
    """The worker's file operations on a remote coordinator go through forge coordinator-files."""

    def test_remote_file_operations_use_coordinator_files(self) -> None:
        calls = []

        def fake_cli(coordinator, args, *, input_text=None):
            calls.append(args)
            stdout = "{}" if args[1] == "cat" else ""
            return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")

        with (
            mock.patch("forge_lib.tasks.run_coordinator_cli", side_effect=fake_cli),
            mock.patch("forge_lib.tasks.run_process_command_with_retries",
                       return_value=subprocess.CompletedProcess([], 0, "", "")) as raw,
        ):
            tasks.load_coordinator_manifest("pwa-llm:/r/run/manifest.json")
            tasks.remove_coordinator_files("pwa-llm:/r/run/manifest.json", [Path("/r/run/a")])
            tasks.fetch_task_checkpoint("pwa-llm:/r/run/manifest.json", [(Path("/tmp/x"), Path("/r/run/b"))])
            with tempfile.NamedTemporaryFile() as local:
                tasks.sync_files_to_coordinator("pwa-llm:/r/run/manifest.json", [(Path(local.name), Path("/r/run/out/c"))])

        self.assertEqual(
            [["coordinator-files", "cat", "/r/run/manifest.json"],
             ["coordinator-files", "rm", "/r/run/a"],
             ["coordinator-files", "exists", "/r/run/b"],
             ["coordinator-files", "put", "/r/run/out/c"]],
            calls,
        )
        # What still goes over plain ssh is rsync only.
        for call in raw.call_args_list:
            self.assertEqual("rsync", call.args[0][0])


if __name__ == "__main__":
    unittest.main()
