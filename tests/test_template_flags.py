"""A template parameter's flag never doubles as a `forge run` option.

`forge run` takes its own options first, so a template parameter with the same
flag never receives the value; worse, the run option changes too.  train-dist's
--timeout-seconds 1800 (the ranks' sync timeout) also became the wait monitor's
timeout: the monitor quit after 30 minutes and gave the run's hosts back while
the training went on.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib.templates import parse_run_options  # noqa: E402

TEMPLATES = Path(__file__).resolve().parents[1] / "templates"


class TemplateFlagTests(unittest.TestCase):
    def test_no_template_parameter_is_a_run_option(self) -> None:
        for path in sorted(TEMPLATES.glob("*.template.json")):
            for name in json.loads(path.read_text()).get("parameters") or {}:
                flag = "--" + name.replace("_", "-")
                with self.subTest(template=path.name, parameter=name):
                    _, template_args = parse_run_options([flag, "1"])
                    self.assertIn(flag, template_args, f"{flag} is taken by forge run itself")

    def test_train_dist_sync_timeout_leaves_the_wait_monitor_alone(self) -> None:
        options, template_args = parse_run_options(["--sync-timeout-seconds", "1800"])
        self.assertEqual(0.0, options.timeout_seconds)
        self.assertEqual(["--sync-timeout-seconds", "1800"], template_args)


if __name__ == "__main__":
    unittest.main()
