from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FORGE_CONFIG", os.path.join(tempfile.mkdtemp(prefix="forge-test-config-"), "config.yml"))

from forge_lib import core  # noqa: E402


class OwnScopeTests(unittest.TestCase):
    def setUp(self) -> None:
        core._own_scope_prefix = None
        self.addCleanup(setattr, core, "_own_scope_prefix", None)

    def prefix(self, env: dict[str, str], *, which: str | None = "/usr/bin/systemd-run", probe_rc: int = 0):
        probe = subprocess.CompletedProcess([], probe_rc, b"", b"")
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(core.shutil, "which", return_value=which), \
                mock.patch.object(core.subprocess, "run", return_value=probe) as run:
            return core.own_scope_prefix(), run

    def test_inside_a_systemd_unit_a_process_gets_its_own_scope(self) -> None:
        prefix, run = self.prefix({"INVOCATION_ID": "abc"})
        self.assertEqual(prefix, ["/usr/bin/systemd-run", "--user", "--scope", "--quiet", "--collect", "--"])
        self.assertEqual(run.call_args.args[0][-1], "true")

    def test_outside_systemd_nothing_changes(self) -> None:
        prefix, run = self.prefix({})
        self.assertEqual(prefix, [])
        run.assert_not_called()

    def test_without_systemd_run_or_a_user_manager_nothing_changes(self) -> None:
        self.assertEqual(self.prefix({"INVOCATION_ID": "abc"}, which=None)[0], [])
        core._own_scope_prefix = None
        self.assertEqual(self.prefix({"INVOCATION_ID": "abc"}, probe_rc=1)[0], [])

    def test_can_be_turned_off(self) -> None:
        self.assertEqual(self.prefix({"INVOCATION_ID": "abc", core.OWN_SCOPE_ENV: "0"})[0], [])

    def test_outliving_command_prefixes_the_command(self) -> None:
        core._own_scope_prefix = ["systemd-run", "--user", "--scope", "--"]
        self.assertEqual(core.outliving_command(["forge", "wait"]),
                         ["systemd-run", "--user", "--scope", "--", "forge", "wait"])
        core._own_scope_prefix = []
        self.assertEqual(core.outliving_command(["forge", "wait"]), ["forge", "wait"])


if __name__ == "__main__":
    unittest.main()
