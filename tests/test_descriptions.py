"""Run descriptions and comments stay one short line: at most 120 characters."""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import core, status  # noqa: E402

TEMPLATES = Path(__file__).resolve().parents[1] / "templates"


class DescriptionTests(unittest.TestCase):
    def test_every_template_description_fits(self) -> None:
        for path in sorted(TEMPLATES.glob("*.template.json")):
            text = str(json.loads(path.read_text()).get("description") or "")
            # A placeholder stands for a typical value, such as a run name.
            filled = re.sub(r"\{[a-z_]+\}", "enyo-32.0.3", text)
            with self.subTest(template=path.name):
                self.assertLessEqual(len(filled), status.DESCRIPTION_MAX, filled)

    def test_a_long_description_is_cut_where_it_is_shown(self) -> None:
        field = status.run_description_field({"metadata": {"description": "word " * 60}})
        self.assertEqual(len("desc=") + status.DESCRIPTION_MAX, len(field))
        self.assertTrue(field.endswith("…"))
        self.assertEqual("desc=short", status.run_description_field({"metadata": {"description": "short"}}))

    def test_a_comment_longer_than_120_characters_is_refused(self) -> None:
        self.assertEqual("x" * 120, core.clean_manifest_text("x" * 120, label="--comment"))
        with self.assertRaisesRegex(SystemExit, "121 characters; the maximum is 120"):
            core.clean_manifest_text("x" * 121, label="--comment")
        # Only the user's --comment: an SPRT's generated header in front of it does not count.
        self.assertEqual(200, len(core.clean_manifest_text("y" * 200, label="comment") or ""))


if __name__ == "__main__":
    unittest.main()
