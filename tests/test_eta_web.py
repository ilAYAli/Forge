"""The run ETA on the dashboard: run the page's own formatter in node."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import web  # noqa: E402


def between(start: str, end: str) -> str:
    begin = web._HTML.index(start)
    return web._HTML[begin:web._HTML.index(end, begin)]


@unittest.skipUnless(shutil.which("node"), "needs node")
class RunEtaTests(unittest.TestCase):
    def eta(self, now: str, remaining: float) -> str:
        script = "\n".join((
            between("    function fmtEta(s) {", "    function progressEtaFromRate("),
            f"console.log(JSON.stringify(fmtRunEta === undefined ? '' : 'ETA: ' + fmtCompletionTime({remaining}, Date.parse({json.dumps(now)})) + ' · in ' + fmtEta({remaining})));",
        ))
        env = {**os.environ, "TZ": "Europe/Oslo", "LANG": "en_GB.UTF-8"}
        return json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, env=env).stdout)

    def test_today_shows_hours_and_minutes(self) -> None:
        self.assertEqual("ETA: 16:58 · in 2h00m", self.eta("2026-12-18T14:58:00+01:00", 7200))

    def test_after_midnight_within_a_day_says_tomorrow(self) -> None:
        self.assertEqual("ETA: tomorrow 03:10 · in 5h00m", self.eta("2026-12-18T22:10:00+01:00", 5 * 3600))

    def test_more_than_a_day_shows_the_date(self) -> None:
        text = self.eta("2026-12-18T16:58:00+01:00", 2 * 86400)
        self.assertTrue(text.startswith("ETA: Sun"), text)
        self.assertIn("20", text)
        self.assertIn("Dec", text)
        self.assertTrue(text.endswith("16:58 · in 2d00h"), text)


if __name__ == "__main__":
    unittest.main()
