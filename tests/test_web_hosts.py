"""The web page's machine rows: run the page's own functions in node."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import status, web  # noqa: E402

FUNCTIONS = ("esc", "attrEsc", "fmtRanges", "eloClass", "rbid", "hostRowId", "resolveOpen", "fmtEta", "progressEtaFromRate",
             "remainingEtaS", "fmtRate", "firstProgressField", "taskProgressText", "taskColumns", "taskCell", "taskSortValue",
             "taskCellClass", "pooledMatchFields", "normalCdf", "shortRanges", "hostTotal", "renderHostRow", "renderTasks")


def page_function(name: str) -> str:
    start = web._HTML.index(f"    function {name}(")
    return web._HTML[start:web._HTML.index("\n    }\n", start) + 7]


def task(worker: str, index: int, **progress) -> dict:
    return {"worker_id": worker, "index": index, "label": "sprt:2", "state": "running", "progress_data": progress}


@unittest.skipUnless(shutil.which("node"), "needs node")
class WebHostRowTests(unittest.TestCase):
    def run_js(self, expression: str, *args) -> object:
        start = web._HTML.index("    const BASE_TASK_COLS"); end = web._HTML.index("    function sortByCol")
        script = "\n".join([web._HTML[start:end], "const openState = {}; let lastFetchTime = null;",
                            *map(page_function, FUNCTIONS), f"const args = {json.dumps(args)};",
                            f"console.log(JSON.stringify({expression}));"])
        result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_results_are_pooled_like_a_run(self) -> None:
        rows = [("2/0/0", "0-0-0-0-1"), ("1/0/1", "0-0-1-0-0"), ("0/1/1", "0-1-0-0-0"), ("1/1/0", "0-0-0-1-0")]
        data = [{"done": 2, "total": 2, "fields": {"wdl": wdl, "pentanomial": pairs, "llr": "0.25/690.78 (  0%)"}}
                for wdl, pairs in rows]
        fields = self.run_js("pooledMatchFields(args[0])", data)
        elo, ci = status.pentanomial_elo_ci([0, 1, 1, 1, 1])
        self.assertEqual(fields["elo"], f"{elo:.1f}")
        self.assertEqual(fields["ci"], f"{ci:.1f}")
        self.assertAlmostEqual(float(fields["los"]), status.pooled_los_percent(elo, ci), delta=0.06)
        self.assertEqual((fields["draw"], fields["llr"]), ("25.0", "1.00/690.78 (0%)"))

    def test_a_machine_is_one_row_with_its_totals(self) -> None:
        match = {"wdl": "1/0/1", "pentanomial": "0-0-1-0-0", "llr": "-0.00/690.78 (  0%)", "elo": "-0.0",
                 "los": "50.0", "draw": "0.0"}
        tasks = [task("pwa-wrk#1", 347, done=2, total=2, unit="games", rate=0.01, fields=match),
                 task("pwa-wrk#3", 348, done=0, total=2, unit="games", rate=0.02, eta_s=90),
                 task("pwa-wrk#7", 351, done=1, total=2, unit="games", eta_s=30, calibrated_rate=0.03),
                 task("pwa-rce#2", 9, done=0, total=2, unit="games")]
        html = self.run_js("renderTasks(args[0], {run: 'r', kind: 'sprt'})", tasks)
        self.assertEqual(html.count("host-row"), 1)  # one process needs no total
        row = html[html.index("host-row"):html.index("</tr>", html.index("host-row"))]
        for text in ("pwa-wrk<", "#[1,3,7]", ">sprt:2<", ">347-348,351<", ">games=3/6<", ">~0.06/s<", ">50.0<", ">1m30s<", ">0.0<"):
            self.assertIn(text, row)
        self.assertNotIn("host-group open", html)
        self.assertEqual(html.count('class="task-row"'), 4)

    def test_spsa_progress_is_the_run_s_and_not_summed(self) -> None:
        tasks = [task(f"a#{n}", n, done=33 + n, total=150, unit="iterations", rate=0.01) for n in (0, 1)]
        self.assertEqual(self.run_js("hostTotal(args[0], true).progress_data.done", tasks), 34)
        self.assertEqual(self.run_js("hostTotal(args[0], false).progress_data.total", tasks), 300)


if __name__ == "__main__":
    unittest.main()
