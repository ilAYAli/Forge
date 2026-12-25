"""All open dashboard pages share one status, refreshed at most every 10 s."""

import json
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


if __name__ == "__main__":
    unittest.main()
