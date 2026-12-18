"""The graph crosshair says when a sample was taken: run the page's own functions in node."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import status, web  # noqa: E402


def between(start: str, end: str) -> str:
    begin = web._HTML.index(start)
    return web._HTML[begin:web._HTML.index(end, begin)]


class HistoryPointTimeTests(unittest.TestCase):
    def test_history_points_carry_their_sample_time(self) -> None:
        history = [
            {"epoch": 1000.0, "x": 10.0, "x_unit": "superbatches", "series": {"kpos/s": 800.0}},
            {"epoch": 1060.0, "x": 20.0, "x_unit": "superbatches", "series": {"kpos/s": 400.0}},
        ]
        graph = status.progress_graph_from_history(history, None, kind="train")
        self.assertEqual([1000.0, 1060.0], [point["t"] for point in graph["series"][0]["points"]])


@unittest.skipUnless(shutil.which("node"), "needs node")
class CrosshairTimeTests(unittest.TestCase):
    def js(self, expression: str) -> object:
        script = "\n".join((
            between("    function graphPointWithTime(", "    function graphPoints("),
            f"console.log(JSON.stringify({expression}));",
        ))
        return json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)

    def test_a_point_from_today_shows_hours_and_minutes(self) -> None:
        now = time.time()
        expected = time.strftime(" · %H:%M", time.localtime(now))
        self.assertEqual(expected, self.js(f"graphTimeText(graphPointWithTime({{x: 1, y: 2, t: {now}}}))"))

    def test_an_older_point_shows_its_date(self) -> None:
        then = time.time() - 3 * 86400
        expected = time.strftime(" · %Y-%m-%d %H:%M", time.localtime(then))
        self.assertEqual(expected, self.js(f"graphTimeText({{t: {then}}})"))

    def test_a_point_without_time_adds_nothing(self) -> None:
        self.assertEqual(["", {"x": 1, "y": 2}], self.js("[graphTimeText({x: 1}), graphPointWithTime({x: 1, y: 2})]"))


if __name__ == "__main__":
    unittest.main()
