"""The datagen template: one fixed-node game from every position of a file."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from forge_lib import templates

TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "datagen.template.json"


def expand(*params: str) -> dict:
    template = templates.load_template(TEMPLATE)
    values = templates.parse_template_parameters("datagen", template, [
        "--engine", "~/assets/engines/enyo_f09a730", "--net", "~/assets/nets/a.nn", "--book", "~/starts.epd", *params])
    return templates.expand_template("datagen", TEMPLATE, template, values, config={})


class DatagenTests(unittest.TestCase):
    def test_every_position_is_played_once(self) -> None:
        tasks = expand("--openings", "1001", "--first", "50", "--chunk", "400")["tasks"]
        played: list[int] = []
        for task in tasks:
            rounds, games = map(int, re.search(r"-rounds (\d+) -games (\d+)", task["command"]).groups())
            base = int(re.search(r"start=\$\(\((\d+) \+ 1\)\)", task["command"]).group(1))
            self.assertEqual((1, rounds), (games, task["progress"]["total"]))
            played.extend(range(base, base + rounds))
        self.assertEqual(list(range(50, 1051)), played)

    def test_runs_at_fixed_nodes_so_it_gives_way_to_timed_games(self) -> None:
        manifest = expand("--openings", "10")
        self.assertEqual("fixed", manifest["resources"]["timing"])
        self.assertIn("tc=inf nodes=5000", manifest["tasks"][0]["command"])
        self.assertIn("order=sequential", manifest["tasks"][0]["command"])


if __name__ == "__main__":
    unittest.main()
