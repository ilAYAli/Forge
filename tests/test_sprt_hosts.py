from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forge_lib import reports, sprt_hosts, status  # noqa: E402

# One pair per pattern: the candidate's two results as white then black.
PAIR_LINES = {
    "WW": ("1-0 {White mates}", "0-1 {Black mates}"),
    "WD": ("1-0 {White mates}", "1/2-1/2 {Draw by 3-fold repetition}"),
    "WL": ("1-0 {White mates}", "1-0 {White mates}"),
    "DD": ("1/2-1/2 {Draw by stalemate}", "1/2-1/2 {Draw by stalemate}"),
    "LD": ("0-1 {Black mates}", "1/2-1/2 {Draw by stalemate}"),
    "LL": ("0-1 {Black mates}", "1-0 {White mates}"),
    # The reference (black in game 1) runs out of time.
    "WtL": ("1-0 {Black loses on time}", "1-0 {White mates}"),
}
# A host at about -5 Elo and one far above it.
NORMAL = ["WL"] * 40 + ["DD"] * 6 + ["WD"] * 6 + ["LD"] * 7 + ["WW"] + ["LL"] * 2
STRONG = ["WL"] * 30 + ["WW"] * 12 + ["WD"] * 10 + ["WtL"] * 6 + ["LD"] * 2


def pair_log(pattern: str) -> str:
    first, second = PAIR_LINES[pattern]
    return (
        "Started game 1 of 2 (candidate vs reference)\n"
        f"Finished game 1 (candidate vs reference): {first}\n"
        "Started game 2 of 2 (reference vs candidate)\n"
        f"Finished game 2 (reference vs candidate): {second}\n"
    )


def make_run(root: Path, hosts: dict[str, list[str]], name: str = "sprt-run") -> Path:
    run_dir = root / name
    (run_dir / "state").mkdir(parents=True)
    index = 0
    for host, patterns in hosts.items():
        for pattern in patterns:
            task = f"sprt_{index:04d}"
            log = run_dir / "outputs" / task / "logs" / f"{task}.log"
            log.parent.mkdir(parents=True)
            log.write_text(pair_log(pattern))
            (run_dir / "state" / f"{task}.done.json").write_text(json.dumps({
                "task": task, "rc": 0, "worker": {"name": host},
                "outputs": [{"path": str(log)}],
            }))
            index += 1
    (run_dir / "manifest.json").write_text(json.dumps({"metadata": {"kind": "sprt", "sprt_hypothesis": {
        "elo0": 0.0, "elo1": 5.0, "alpha": 0.05, "beta": 0.05, "model": "normalized"}}}))
    return run_dir


def make_db(path: Path, run: str, elo: float = -0.7, ci: float = 3.2, games: int = 2000) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(status.SPRT_DB_SCHEMA)
    status.migrate_sprt_result_columns(connection)
    connection.execute(
        "INSERT INTO sprt (date, run, candidate_net, reference_net, engine, reference_engine, games, "
        "elo, ci, tc, source_ledger, raw_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("2026-12-23 22:08", run, "enyo-a.nn", "nn-1a298aa575a0.nnue", "enyo_a", "stockfish", games,
         elo, ci, "60+0.6", "test", "{}"),
    )
    connection.commit()
    connection.close()


def recount_args(run: str, **options: object) -> argparse.Namespace:
    values = {"without": None, "invalid": False, "clear": False, "reason": None, "json": False}
    values.update(options)
    return argparse.Namespace(run=run, **values)


class LogParsingTests(unittest.TestCase):
    def test_games_scores_pairs_and_time_losses(self) -> None:
        games = sprt_hosts.task_log_games(pair_log("WtL") + pair_log("LD").replace("game 1 ", "game 3 ")
                                          .replace("game 2 ", "game 4 "))
        self.assertEqual([1.0, 0.0, 0.0, 0.5], [score for _, score, _ in games])
        self.assertEqual(["reference", None, None, None], [loser for _, _, loser in games])
        self.assertEqual([0, 1, 1, 0, 0], sprt_hosts.games_pentanomial(games))

    def test_candidate_time_loss_as_black(self) -> None:
        line = "Finished game 2 (reference vs candidate): 1-0 {Black loses on time}\n"
        self.assertEqual([(2, 0.0, "candidate")], sprt_hosts.task_log_games(line))


class HostCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        hosts = {f"host-{letter}": NORMAL for letter in "abcde"}
        hosts["host-fast"] = STRONG
        self.run_dir = make_run(Path(self.tmp.name), hosts)

    def test_only_the_host_far_off_is_flagged(self) -> None:
        breakdown = sprt_hosts.host_breakdown(sprt_hosts.run_task_results(self.run_dir))
        self.assertEqual(["host-fast"], [host for host, entry in breakdown.items() if entry["outlier"]])
        self.assertGreater(breakdown["host-fast"]["z"], sprt_hosts.OUTLIER_Z)
        warnings = sprt_hosts.host_warnings(breakdown)
        self.assertEqual(2, len(warnings))
        self.assertIn("host-fast", warnings[0])
        self.assertIn("time losses candidate 0 reference 6", warnings[1])

    def test_no_warning_when_hosts_agree(self) -> None:
        run_dir = make_run(Path(self.tmp.name), {f"host-{letter}": NORMAL for letter in "abc"}, name="even")
        breakdown = sprt_hosts.host_breakdown(sprt_hosts.run_task_results(run_dir))
        self.assertEqual([], sprt_hosts.host_warnings(breakdown))

    def test_recount_leaves_the_host_out(self) -> None:
        results = sprt_hosts.run_task_results(self.run_dir)
        entry = sprt_hosts.recount(results, ["host-fast"])
        rest = sprt_hosts.pooled([result for result in results if result["host"] != "host-fast"])
        self.assertEqual(rest["elo"], entry["elo"])
        self.assertEqual(5 * len(NORMAL) * 2, entry["games"])
        self.assertEqual(len(STRONG) * 2, entry["dropped_games"])
        self.assertLess(entry["elo"], sprt_hosts.pooled(results)["elo"])

    def test_completion_check_reaches_the_result_line(self) -> None:
        sprt_hosts.write_host_check(self.run_dir)
        summary = {"run": self.run_dir.name, "manifest": str(self.run_dir / "manifest.json")}
        with mock.patch.object(sprt_hosts, "sprt_corrections", return_value={}):
            fields = status.sprt_result_check_fields(summary, ["elo=+1.0", "games=10/10"])
        self.assertEqual("elo=+1.0", fields[0])
        self.assertTrue(fields[-1].startswith("warn=host-fast"))


class CorrectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        hosts = {f"host-{letter}": NORMAL for letter in "abcde"}
        hosts["host-fast"] = STRONG
        self.run_dir = make_run(root, hosts)
        self.db = root / "sprt.db"
        make_db(self.db, self.run_dir.name)
        patcher = mock.patch.dict(os.environ, {"FORGE_SPRT_DB": str(self.db)})
        patcher.start()
        self.addCleanup(patcher.stop)
        sprt_hosts._CORRECTIONS_CACHE.clear()

    def report_rows(self) -> list[dict]:
        return reports.sprt_score_report(min_games=1, show_run=True, db_path=self.db)["rows"]

    def recorded(self) -> tuple:
        connection = sqlite3.connect(self.db)
        try:
            return connection.execute("SELECT elo, ci, games FROM sprt").fetchone()
        finally:
            connection.close()

    def test_results_over_the_age_limit_are_left_out(self) -> None:
        def ages(days: int, limit: int) -> int:
            with sqlite3.connect(self.db) as connection:
                connection.execute("UPDATE sprt SET date = strftime('%Y-%m-%d %H:%M', 'now', 'localtime', ?)", (f"-{days} days",))
            connection.close()
            return len(reports.sprt_score_report(min_games=1, max_age_days=limit, db_path=self.db)["rows"])

        self.assertEqual((1, 0, 1), (ages(27, 28), ages(29, 28), ages(29, 0)))

    def test_recount_is_ranked_marked_and_keeps_the_recorded_numbers(self) -> None:
        with self.assertRaises(SystemExit):
            sprt_hosts.cmd_recount(recount_args(str(self.run_dir), without="host-fast"))
        sprt_hosts.cmd_recount(recount_args(str(self.run_dir), without="host-fast", reason="throttled"))

        self.assertEqual((-0.7, 3.2, 2000), self.recorded())
        expected = sprt_hosts.recount(sprt_hosts.run_task_results(self.run_dir), ["host-fast"])
        [row] = self.report_rows()
        self.assertAlmostEqual(expected["elo"], row["elo"])
        self.assertEqual(expected["games"], row["games"])
        self.assertIn("recounted without host-fast: throttled", row["correction"])
        self.assertIn("recorded elo -0.7", row["correction"])
        self.assertIn("*", reports.report_text(reports.sprt_score_report(min_games=1, db_path=self.db)))

        payload = {"run": self.run_dir.name, "kind": "sprt", "display": {"fields": [
            "elo=-0.7", "ci=3.2", "llr=-0.09/2.94 (-3%)", "los=33.3%", "games=2000/2000", "draw=4.4%"]}}
        corrected = sprt_hosts.apply_correction(payload)
        fields = corrected["display"]["fields"]
        self.assertEqual(f"elo={expected['elo']:+.1f}", fields[0])
        self.assertEqual(f"games={expected['games']}/2000", fields[4])
        self.assertEqual("recount=without:host-fast", fields[-1])
        self.assertIn("throttled", corrected["correction"]["title"])

        # Cleared: a payload stored while corrected shows the recorded line again.
        sprt_hosts.cmd_recount(recount_args(str(self.run_dir), clear=True))
        restored = sprt_hosts.apply_correction(corrected)
        self.assertEqual(payload["display"]["fields"], restored["display"]["fields"])
        self.assertNotIn("correction", restored)
        self.assertEqual(-0.7, self.report_rows()[0]["elo"])
        self.assertNotIn("correction", self.report_rows()[0])

    def test_invalid_is_hidden_from_the_ranking_and_marked(self) -> None:
        sprt_hosts.cmd_recount(recount_args(str(self.run_dir), invalid=True, reason="wrong book"))
        self.assertEqual([], self.report_rows())
        self.assertEqual((-0.7, 3.2, 2000), self.recorded())
        corrected = sprt_hosts.apply_correction({"run": self.run_dir.name, "display": {"fields": ["elo=-0.7"]}})
        self.assertEqual(["elo=-0.7", "result=invalid"], corrected["display"]["fields"])
        self.assertEqual("invalid", corrected["correction"]["kind"])
        self.assertIn("wrong book", corrected["correction"]["title"])

    def test_a_run_without_a_recorded_result_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            sprt_hosts.store_correction("no-such-run", invalid="x")

    def test_an_unknown_host_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            sprt_hosts.cmd_recount(recount_args(str(self.run_dir), without="pwa-nope", reason="x"))


if __name__ == "__main__":
    unittest.main()
