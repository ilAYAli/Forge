"""The web page's machine rows: run the page's own functions in node."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import core, status, tasks, web  # noqa: E402

FUNCTIONS = ("esc", "attrEsc", "fmtRanges", "eloClass", "rbid", "hostRowId", "resolveOpen", "fmtEta", "progressEtaFromRate",
             "remainingEtaS", "fmtRate", "firstProgressField", "taskProgressText", "taskColumns", "taskCell", "taskSortValue",
             "taskCellClass", "shortRanges", "hostTotal", "renderHostRow", "renderTasks")


def page_function(name: str) -> str:
    start = web._HTML.index(f"    function {name}(")
    return web._HTML[start:web._HTML.index("\n    }\n", start) + 7]


def task(worker: str, index: int, **progress) -> dict:
    return {"worker_id": worker, "index": index, "label": "sprt:2", "state": "running", "progress_data": progress}


class HostTotalTests(unittest.TestCase):
    def test_totals_pool_finished_and_current_tasks_per_machine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = [("a#1", "2/0/0", "0-0-0-0-1"), ("a#2", "1/0/1", "0-0-1-0-0"), ("a", "0/1/1", "0-1-0-0-0"), ("b#1", "0/0/2", "1-0-0-0-0")]
            manifest = {"schema": "forge.task.v1", "name": "r", "kind": "sprt", "created_at": core.now(), "work_dir": tmp,
                        "state_dir": f"{tmp}/state", "log_dir": f"{tmp}/logs", "vars": {}, "requirements": {}, "tasks": [
                            {"id": f"sprt_{n:04d}", "index": n, "label": "sprt:2", "command": "true", "outputs": [],
                             "progress": {"unit": "games", "total": 2,
                                          "log_regex": r"\[(?P<done>\d+)/(?P<total>\d+)\] Elo (?P<elo>\S+) WDL (?P<wdl>\S+) P (?P<pentanomial>\S+)"}}
                            for n in range(6)]}
            (root / "logs").mkdir()
            for n, (process, wdl, pairs) in enumerate(results):
                task_ = manifest["tasks"][n]
                tasks.task_log_path(manifest, task_).write_text(f"[2/2] Elo 1.0 WDL {wdl} P {pairs}\n")
                core.write_json(tasks.task_done_path(manifest, task_), {
                    "task": task_["id"], "elapsed_s": 60, "returncode": 0, "worker": {"name": "a", "process_id": process}})
            for n, process in ((4, "a#2"), (5, "c#1")):
                tasks.claim_task({**manifest, "tasks": [manifest["tasks"][n]]}, worker=process[0], worker_id=process,
                                 profile=None, lease_seconds=600, retry_failed=False)
            for complete in (False, True):  # status --json, and a single run's full status
                totals = status.status_summary(manifest, lease_seconds=600, include_completed_progress=complete)["host_totals"]
                self.assertEqual(list(totals), ["a"])  # b left, c has finished nothing
                elo, ci = status.pentanomial_elo_ci([0, 1, 1, 0, 1])
                self.assertEqual((totals["a"]["done"], totals["a"]["finished_tasks"]), (6, 3))
                self.assertEqual(totals["a"]["fields"]["elo"], f"{elo:+.1f}")
                self.assertEqual(totals["a"]["fields"]["ci"], f"{ci:.1f}")


@unittest.skipUnless(shutil.which("node"), "needs node")
class WebHostRowTests(unittest.TestCase):
    def test_columns_keep_their_width_when_processes_come_and_go(self) -> None:
        def widths(numbers: list[int]) -> list[str]:
            tasks = [task(f"pwa-wrk#{n}", 100 + 7 * n, done=0, total=2, unit="games") for n in numbers]
            run = {"run": "r", "sections": {"workers": {"processes": [{"worker_id": "a-longer-name#1"}]}}}
            html = self.run_js("renderTasks(args[0], args[1])", tasks, run)
            listed = re.search(r"#\[([^\]]*)\]", html)[1]
            self.assertLessEqual(len(listed), 14)
            return re.findall(r"min-width:[^\"]*", html)

        self.assertEqual(widths([1, 2]), widths([1, 3, 5, 7, 9, 11, 13, 15, 17, 19]))
        self.assertIn("calc(33ch", widths([1, 2])[0])

    def run_js(self, expression: str, *args) -> object:
        start = web._HTML.index("    const BASE_TASK_COLS"); end = web._HTML.index("    function sortByCol")
        widths = web._HTML.index("    const PROCESS_LIST_CHARS")
        script = "\n".join([web._HTML[start:end], web._HTML[widths:web._HTML.index("    };\n", widths) + 7], "const openState = {}; let lastFetchTime = null;",
                            *map(page_function, FUNCTIONS), f"const args = {json.dumps(args)};",
                            f"console.log(JSON.stringify({expression}));"])
        result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_a_machine_is_one_row_with_its_totals(self) -> None:
        match = {"wdl": "1/0/1", "pentanomial": "0-0-1-0-0", "llr": "-0.00/690.78 (  0%)", "elo": "-0.0",
                 "los": "50.0", "draw": "0.0"}
        tasks = [task("pwa-wrk#1", 347, done=2, total=2, unit="games", rate=0.01, fields=match),
                 task("pwa-wrk#3", 348, done=0, total=2, unit="games", rate=0.02, eta_s=90),
                 task("pwa-wrk#7", 351, done=1, total=2, unit="games", eta_s=30, calibrated_rate=0.03),
                 task("pwa-rce#2", 9, done=0, total=2, unit="games")]
        html = self.run_js("renderTasks(args[0], {run: 'r', kind: 'sprt'})", tasks)
        self.assertIn(">games=3/6<", html)  # it has not finished a task yet
        finished = {"pwa-wrk": {"unit": "games", "done": 146, "finished_tasks": 73, "fields": {
            "elo": "+4.1", "ci": "20.3", "llr": "0.05/690.78 (0%)", "los": "65.4", "draw": "12.3"}}}
        html = self.run_js("renderTasks(args[0], {run: 'r', kind: 'sprt', sections: {active: {hosts: args[1]}}})", tasks, finished)
        self.assertEqual(html.count("host-row"), 1)  # one process needs no total
        row = html[html.index("host-row"):html.index("</tr>", html.index("host-row"))]
        for text in ("pwa-wrk<", "#[1,3,7]", ">sprt:2<", ">347-348,351<", ">games=146<", ">~0.06/s<", ">+4.1<", ">20.3<",
                     ">0.05/690.78 (0%)<", ">65.4<", ">12.3<", ">1m30s<"):
            self.assertIn(text, row)
        self.assertNotIn("host-group open", html)
        self.assertEqual(html.count('class="task-row"'), 4)

    def test_spsa_progress_is_the_run_s_and_not_summed(self) -> None:
        tasks = [task(f"a#{n}", n, done=33 + n, total=150, unit="iterations", rate=0.01) for n in (0, 1)]
        self.assertEqual(self.run_js("hostTotal(args[0], true).progress_data.done", tasks), 34)
        self.assertEqual(self.run_js("hostTotal(args[0], false).progress_data.total", tasks), 300)


if __name__ == "__main__":
    unittest.main()
