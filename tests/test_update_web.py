"""forge update restarts the dashboard when its code changed after it started."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import workers  # noqa: E402


class RestartStaleWebTests(unittest.TestCase):
    def restart(self, *, pid=1234, started=1000.0, newest=2000.0, inside=False, rc=0):
        calls: list[list[str]] = []

        def fake_run(command, **_kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(command, rc, "", "unit failed" if rc else "")

        with mock.patch.object(workers, "web_service_main_pid", return_value=pid), \
                mock.patch.object(workers, "process_started_epoch", return_value=started), \
                mock.patch.object(workers, "newest_code_mtime", return_value=newest), \
                mock.patch.object(workers, "inside_web_service", return_value=inside), \
                mock.patch.object(workers, "script_repo", return_value=Path("/repo")), \
                mock.patch.object(workers.subprocess, "run", side_effect=fake_run):
            return workers.restart_stale_web(), calls

    def test_code_newer_than_the_dashboard_restarts_it(self) -> None:
        line, calls = self.restart()
        self.assertEqual([["systemctl", "--user", "restart", "forge-web.service"]], calls)
        self.assertIn("restarted forge-web.service", line)

    def test_a_dashboard_started_after_the_change_is_left_alone(self) -> None:
        self.assertEqual((None, []), self.restart(started=3000.0))

    def test_no_dashboard_on_this_host_does_nothing(self) -> None:
        self.assertEqual((None, []), self.restart(pid=None))

    def test_run_from_the_dashboard_the_restart_is_queued(self) -> None:
        _line, calls = self.restart(inside=True)
        self.assertEqual([["systemctl", "--user", "restart", "--no-block", "forge-web.service"]], calls)

    def test_a_failed_restart_says_so(self) -> None:
        line, _calls = self.restart(rc=1)
        self.assertIn("FAILED", line)
        self.assertIn("unit failed", line)


if __name__ == "__main__":
    unittest.main()
