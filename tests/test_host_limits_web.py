"""The dashboard's host limits: run the page's own renderer in node."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import holds, web  # noqa: E402


def between(start: str, end: str) -> str:
    begin = web._HTML.index(start)
    return web._HTML[begin:web._HTML.index(end, begin)]


RUN = "train-enyo-32.0.2-20261217-222834"


class HoldGroupTests(unittest.TestCase):
    def test_records_keep_the_parts_and_the_text_is_unchanged(self) -> None:
        now = 1_000_000.0
        owned = {"pwa-llm": {f"run:{RUN}": {"limit": 8, "reason": f"taken by {RUN}", "by": "pwa-llm",
                                            "since_epoch": now - 600, "until_epoch": now + 840}}}
        (group,) = holds.hold_groups(owned, now)
        self.assertEqual((["pwa-llm"], "8", f"run:{RUN}", 14), (group["hosts"], group["limit"], group["owner"], group["minutes"]))
        self.assertEqual(holds.describe_holds(owned, now), [holds.describe_hold_group(group)])
        self.assertIn(f"taken by {RUN} [run:{RUN}]", holds.describe_hold_group(group))


@unittest.skipUnless(shutil.which("node"), "needs node")
class HostLimitsHtmlTests(unittest.TestCase):
    def render(self, rows: list[dict], texts: list[str] | None = None) -> str:
        script = "\n".join((
            between("    function esc(s) {", "    function attrEsc(s) {"),
            between("    function attrEsc(s) {", "\n    }\n") + "\n    }",
            between("    function hostLimitsHtml(", "    // The worker limits live in the top bar"),
            f"console.log(JSON.stringify(hostLimitsHtml({json.dumps(rows)}, {json.dumps(texts or [])})));",
        ))
        return json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)

    def test_a_run_limit_names_the_run_once_and_shows_its_end(self) -> None:
        now = time.time()
        html = self.render([{
            "hosts": ["pwa-llm"], "limit": "8", "limit_text": "limited to 8 threads", "reason": f"taken by {RUN}",
            "owner": f"run:{RUN}", "by": "pwa-llm", "since": "12:51", "since_epoch": now - 600, "until_epoch": now + 840,
        }])
        self.assertIn(f">taken by {RUN}</span>", html)
        self.assertNotIn(f"run:{RUN}", html)
        self.assertIn(">8 threads</span>", html)
        self.assertIn(f'title="since {time.strftime("%H:%M", time.localtime(now - 600))} by pwa-llm"', html)
        self.assertIn("(14m)</span>", html)
        self.assertTrue(html.startswith('<div class="limits">'))

    def test_a_limit_without_an_end_has_an_empty_until(self) -> None:
        html = self.render([{"hosts": ["pwa-mbp"], "limit": "6", "limit_text": "limited to 6 threads",
                             "reason": "keep the desktop responsive", "owner": "", "by": "pwa-llm", "since": "17:33"}])
        self.assertIn(">keep the desktop responsive</span>", html)
        self.assertIn("<span class=\"limit-until\" title=\"since 17:33 by pwa-llm\"></span>", html)

    def test_a_limit_from_an_earlier_day_shows_its_date_in_the_tooltip(self) -> None:
        then = time.time() - 3 * 86400
        html = self.render([{"hosts": ["pwa-mbp"], "limit": "6", "limit_text": "limited to 6 threads",
                             "reason": "", "by": "pwa-llm", "since": "17:33", "since_epoch": then}])
        day = str(time.localtime(then).tm_mday)
        self.assertRegex(html, rf"since (\w+ 0?{day}|0?{day} \w+) \d\d:\d\d by pwa-llm")

    def test_a_pause_and_several_hosts(self) -> None:
        html = self.render([{"hosts": ["a", "b"], "limit": "0", "limit_text": "paused", "paused": True, "reason": "", "soft": True}])
        self.assertIn('<span class="limit-amount paused">paused</span>', html)
        self.assertIn('<span class="limit-host">a, b</span>', html)
        self.assertIn("(soft)", html)

    def test_an_old_server_sends_only_text(self) -> None:
        html = self.render([], ["limited to 6 threads: pwa-mbp"])
        self.assertIn("limited to 6 threads: pwa-mbp", html)
        self.assertEqual("", self.render([], []))


if __name__ == "__main__":
    unittest.main()
