"""All open dashboard pages share one status, refreshed at most every 10 s."""

import json
import subprocess
import shutil
import unittest
from unittest import mock

from forge_lib import web


class SharedStatusTests(unittest.TestCase):
    def setUp(self) -> None:
        web._invalidate_status_cache()
        self.addCleanup(web._invalidate_status_cache)

    def test_many_pages_cause_one_status_per_cache_period(self) -> None:
        calls = []

        def collect() -> dict:
            calls.append(1)
            return {"runs": []}

        clock = [1000.0]
        started = []
        with mock.patch.object(web, "_collect_live_status_payload", side_effect=collect), \
                mock.patch.object(web.time, "time", side_effect=lambda: clock[0]), \
                mock.patch.object(web, "_start_status_refresh", side_effect=lambda: started.append(clock[0])):
            for second in range(0, 20):
                clock[0] = 1000.0 + second
                for _page in range(5):  # five open pages, each polling
                    self.assertEqual([], json.loads(web._api_status())["runs"])
        self.assertEqual(1, len(calls))  # the first request fills the cache
        # Afterwards a background refresh starts only once the cache is 10 s old
        # (started is mocked, so the cache stays at its first fill).
        self.assertEqual(1010.0, started[0])
        self.assertGreaterEqual(web._STATUS_CACHE_SECONDS, 10.0)

    def test_a_hidden_tab_does_not_poll(self) -> None:
        self.assertIn("if (!document.hidden) refresh();", web._HTML)
        self.assertIn("visibilitychange", web._HTML)

    def on_return(self, scenario: str) -> list[str]:
        """What the page does, with its real refresh code and everything around it faked."""
        node = shutil.which("node")
        if not node:
            self.skipTest("needs node")
        script = web._HTML[web._HTML.index("    const STATUS_TIMEOUT_MS"):web._HTML.index("    loadUiState();\n")]
        fakes = """
            const log = [], elements = {}, PAGE_VERSION = '1', answers = [];
            const document = {getElementById: id => elements[id] ??= {style: {}, dataset: {}}};
            const fetch = url => { log.push('ask'); return new Promise(resolve => answers.push(resolve)); };
            const answer = (i, runs) => answers[i]({ok: true, json: async () =>
                ({runs, timestamp: Date.now() / 1000})});
            const tick = () => new Promise(resolve => setTimeout(resolve, 5));
            const runs = () => statusData.runs.map(r => r.run).join();
            const renderDashboard = () => log.push('draw ' + runs() + ' ' + (elements.runs?.style.opacity || 'plain'));
            const loadHistory = () => { log.push('history'); return new Promise(() => {}); };
            const waitForHistoryRuns = () => { log.push('wait for history'); return new Promise(() => {}); };
            const notifyFinishedRuns = async () => true, notifyStartedJobs = () => {}, awsCostHtml = String;
            let refreshStarted = null, refreshCount = 0, showInactiveRuns = true, awsUsualHour = null;
            let selectionDeferredSince = null, lastFetchTime = Date.now() / 1000, statusData = {runs: [{run: 'a'}]};
        """
        shown = subprocess.run([node, "-e", fakes + script + "(async () => {" + scenario
                                + "await tick(); console.log(JSON.stringify(log)); process.exit(0); })();"],
                               capture_output=True, text=True, check=True, timeout=20).stdout
        return json.loads(shown)

    def test_old_data_is_replaced_before_the_history_answers(self) -> None:
        self.assertEqual(["ask", "history", "draw b 0.4"], self.on_return(
            "lastFetchTime -= 600; refreshOnReturn(); answer(0, [{run: 'b'}]);"))
        # On a page that is being watched a finished run does not vanish for a moment.
        self.assertEqual(["ask", "wait for history"], self.on_return("refresh(); answer(0, [{run: 'b'}]);"))

    def test_a_request_from_before_does_not_hold_up_the_return(self) -> None:
        self.assertEqual(["ask", "ask", "draw a,c 0.4"], self.on_return(
            "refresh(); refresh(); refreshStarted -= 5000; lastFetchTime -= 600; refreshOnReturn(); refreshOnReturn();"
            "answer(1, [{run: 'a'}, {run: 'c'}]); await tick(); answer(0, [{run: 'a'}]);"))

    def test_the_page_is_dimmed_only_while_its_data_is_old(self) -> None:
        self.assertEqual(["ask", "draw a 0.4", "plain"], self.on_return(
            "lastFetchTime -= 600; refreshOnReturn(); answer(0, [{run: 'a'}]); await tick();"
            "log.push(elements.runs.style.opacity || 'plain');"))
        self.assertEqual(["ask", "draw a plain"], self.on_return("refreshOnReturn(); answer(0, [{run: 'a'}]);"))


if __name__ == "__main__":
    unittest.main()
