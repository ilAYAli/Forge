import os
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from forge_lib import engine_names
from forge_lib.reports import sprt_score_report
from forge_lib.status import run_comment_field
from forge_lib.templates import resolve_sibling_link


class EngineNamesTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.repo = self.tmp / "enyo"
        self.repo.mkdir()
        self.git("init", "-q")
        self.first = self.commit("first")
        self.git("tag", "v0.1")
        self.second = self.commit("second")
        self.git("tag", "-a", "v0.10", "-m", "annotated")
        self.plain = self.commit("third")
        self.git("tag", "winner")
        env = mock.patch.dict(os.environ, {engine_names.REPO_ENV: str(self.repo)})
        env.start()
        self.addCleanup(env.stop)
        engine_names._cache = None
        self.addCleanup(setattr, engine_names, "_cache", None)

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@localhost",
             "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args],
            check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, message: str) -> str:
        self.git("commit", "-q", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD")

    def test_released_hashes_show_as_versions(self) -> None:
        text = f"[enyo_{self.first[:7]}|a.nn] vs [enyo_{self.second[:8]}|b.nn] enyo_{self.plain[:7]}"
        self.assertEqual(engine_names.with_versions(text),
                         f"[enyo_0.1|a.nn] vs [enyo_0.10|b.nn] enyo_{self.plain[:7]}")

    def test_run_names_and_nets_keep_their_text(self) -> None:
        for text in (f"sprt-enyo_{self.first[:7]}-vs-x", "enyo-29.4.9.nn"):
            self.assertEqual(engine_names.with_versions(text), text)

    def test_versions_are_accepted_as_input(self) -> None:
        self.assertEqual(engine_names.hash_name("enyo_0.1"), f"enyo_{self.first[:7]}")
        self.assertEqual(engine_names.hash_name("enyo_0.10"), f"enyo_{self.second[:7]}")
        self.assertEqual(engine_names.hash_name("enyo_0.2"), "enyo_0.2")
        self.assertEqual(resolve_sibling_link(self.tmp / "enyo_0.1").name, f"enyo_{self.first[:7]}")

    def test_missing_checkout_changes_nothing(self) -> None:
        with mock.patch.dict(os.environ, {engine_names.REPO_ENV: str(self.tmp / "none")}):
            self.assertEqual(engine_names.with_versions(f"enyo_{self.first[:7]}"), f"enyo_{self.first[:7]}")

    def test_status_comment(self) -> None:
        summary = {"metadata": {"comment": f"[enyo_{self.first[:7]}|a.nn]"}}
        self.assertEqual(run_comment_field(summary), '"[enyo_0.1|a.nn]"')
        self.assertIn(self.first[:7], summary["metadata"]["comment"])

    def test_score_report_shows_and_filters_by_version(self) -> None:
        path = self.tmp / "sprt.db"
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE sprt (id INTEGER PRIMARY KEY, date TEXT, run TEXT, games INT, elo REAL,"
                       " engine TEXT, reference_engine TEXT, candidate_net TEXT, reference_net TEXT)")
            for commit in (self.first, self.plain):
                db.execute("INSERT INTO sprt (date, run, games, elo, engine, reference_engine, candidate_net,"
                           " reference_net) VALUES ('2026-01-01', ?, 4000, 1, ?, ?, 'a.nn', 'b.nn')",
                           (commit, f"enyo_{commit[:7]}", f"enyo_{self.first[:7]}"))
        db.close()
        rows = sprt_score_report(db_path=path, reference_net="*", reference_engine="*")["rows"]
        self.assertEqual({row["candidate"] for row in rows}, {"enyo_0.1", f"enyo_{self.plain[:7]}"})
        self.assertEqual({row["reference"] for row in rows}, {"enyo_0.1"})
        rows = sprt_score_report(db_path=path, reference_net="*", reference_engine="*", engine="enyo_0.1")["rows"]
        self.assertEqual([row["candidate"] for row in rows], ["enyo_0.1"])


if __name__ == "__main__":
    unittest.main()
