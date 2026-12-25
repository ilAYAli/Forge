"""The run LLR is one LLR from the pooled pairs, not a sum of shard LLRs."""

import unittest

import forge
from forge_lib import sprt_llr
from forge_lib.core import manifest_metadata

LOGISTIC_0_15 = {"elo0": 0.0, "elo1": 1.5, "alpha": 0.1, "beta": 0.1, "model": "logistic"}

# Pooled pairs of real runs, with the LLR a pooled GSPRT gives at logistic 0/1.5.
REFERENCE = [
    ([10, 418, 3379, 382, 12], -2.05),
    ([15, 452, 4033, 481, 19], +0.62),
    ([12, 484, 4027, 456, 21], -1.27),
]


def shard_rows(pentanomial: list[int], shards: int) -> list[dict]:
    """The pairs split over shards, each claiming a shard LLR of +0.01."""
    rows = []
    remaining = list(pentanomial)
    for index in range(shards):
        part = [count // shards for count in pentanomial]
        if index == shards - 1:
            part = remaining
        remaining = [left - taken for left, taken in zip(remaining, part)]
        pairs = sum(part)
        rows.append({
            "done": 2 * pairs,
            "fields": {
                "elo": "+0.0",
                "ci": "10.0",
                "llr": "0.01/2.94 (0%)",
                "pentanomial": "-".join(str(count) for count in part),
            },
        })
    return rows


def summary_of(rows: list[dict], hypothesis: dict) -> dict:
    return {
        "metadata": {"kind": "sprt", "sprt_hypothesis": hypothesis},
        "rows": [{"label": "sprt:2", "progress_data": row} for row in rows],
    }


class PooledLlrTests(unittest.TestCase):
    def test_pooled_pairs_give_the_reference_llr(self) -> None:
        for pentanomial, expected in REFERENCE:
            with self.subTest(pentanomial=pentanomial):
                llr = sprt_llr.pentanomial_llr(pentanomial, 0.0, 1.5, "logistic")
                self.assertAlmostEqual(expected, llr, delta=0.015)

    def test_the_run_llr_is_not_a_sum_of_shard_llrs(self) -> None:
        for pentanomial, expected in REFERENCE:
            with self.subTest(pentanomial=pentanomial):
                stats = forge.sprt_aggregate_stats(summary_of(shard_rows(pentanomial, 50), LOGISTIC_0_15))
                self.assertAlmostEqual(expected, stats["llr_total"], delta=0.015)
                self.assertAlmostEqual(2.197, stats["llr_bound"], places=3)
                self.assertAlmostEqual(-2.197, stats["llr_lower"], places=3)

    def test_the_header_shows_the_pooled_llr(self) -> None:
        fields = forge.sprt_aggregate_fields(summary_of(shard_rows(REFERENCE[0][0], 50), LOGISTIC_0_15))
        llr = next(field for field in fields if field.startswith("llr="))
        self.assertTrue(llr.startswith("llr=-2.04/2.20"), llr)

    def test_the_run_stops_only_at_the_pooled_bound(self) -> None:
        # Shard LLRs that add up to +5 must not accept a run whose pairs reject it.
        rows = shard_rows([20, 500, 3300, 380, 10], 500)
        decision = forge.sprt_aggregate_decision(summary_of(rows, LOGISTIC_0_15))
        self.assertIsNotNone(decision)
        self.assertEqual("rejected", decision["result"])
        self.assertLess(decision["llr"], -2.197)

        undecided = forge.sprt_aggregate_decision(summary_of(shard_rows(REFERENCE[2][0], 500), LOGISTIC_0_15))
        self.assertIsNone(undecided)

    def test_the_graph_ends_at_the_header_llr(self) -> None:
        rows = shard_rows(REFERENCE[0][0], 1000)
        x = 0
        for row in rows:
            x += row["done"]
            row["x"] = float(x)
        points = forge.sprt_aggregate_graph_points(rows, {"llr": "llr"}, hypothesis=LOGISTIC_0_15)
        stats = forge.sprt_aggregate_stats(summary_of(rows, LOGISTIC_0_15))
        self.assertAlmostEqual(stats["llr_total"], points["llr"][-1]["y"], places=9)
        self.assertLessEqual(len(points["llr"]), sprt_llr_points_limit())

    def test_without_pairs_the_games_are_pooled(self) -> None:
        rows = [
            {"done": 2, "fields": {"elo": "+0.0", "llr": "0.50/2.94", "wdl": "0/1/1"}},
            {"done": 2, "fields": {"elo": "+0.0", "llr": "0.50/2.94", "wdl": "0/2/0"}},
        ]
        stats = forge.sprt_aggregate_stats(summary_of(rows, LOGISTIC_0_15))
        expected = sprt_llr.trinomial_llr(1, 3, 0, 0.0, 1.5, "logistic")
        self.assertAlmostEqual(expected, stats["llr_total"])

    def test_an_sprt_run_carries_the_bounds_fastchess_was_given(self) -> None:
        manifest = {"kind": "sprt", "template": {"parameters": {"elo0": 0.0, "elo1": 1.5, "alpha": 0.05}}}
        hypothesis = manifest_metadata(manifest)["sprt_hypothesis"]
        self.assertEqual(
            {"elo0": 0.0, "elo1": 1.5, "alpha": 0.05, "beta": 0.1, "model": "normalized"},
            hypothesis,
        )
        self.assertNotIn("sprt_hypothesis", manifest_metadata({"kind": "train"}))

    def test_normalized_and_logistic_differ(self) -> None:
        # fastchess's default model is normalized; Forge passes no model, so
        # the run LLR must use normalized unless a run names logistic.
        pentanomial = REFERENCE[0][0]
        normalized = sprt_llr.pentanomial_llr(pentanomial, 0.0, 5.0, "normalized")
        logistic = sprt_llr.pentanomial_llr(pentanomial, 0.0, 5.0, "logistic")
        self.assertLess(normalized, 0.0)
        self.assertNotAlmostEqual(normalized, logistic, places=2)


class SprtModelOptionTests(unittest.TestCase):
    def parameters(self, *args: str) -> tuple[dict, dict]:
        import tempfile
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        template_path = root / "templates" / "sprt.template.json"
        template = forge.load_template(template_path)
        with tempfile.TemporaryDirectory(dir=Path.home()) as tmp:
            engine = Path(tmp) / "enyo_637c4be"
            engine.write_text("#!/bin/sh\n", encoding="utf-8")
            engine_arg = "~/" + str(engine.relative_to(Path.home()))
            net = Path(tmp) / "n.nn"
            net.write_bytes(b"net")
            book = Path(tmp) / "book.epd"
            book.write_text("", encoding="utf-8")
            net_arg = "~/" + str(net.relative_to(Path.home()))
            book_arg = "~/" + str(book.relative_to(Path.home()))
            params = forge.parse_sprt_template_parameters(
                "sprt", template, [
                    "--candidate", engine_arg, "--reference", engine_arg, "--candidate-net", net_arg,
                    "--reference-net", net_arg, "--book", book_arg, "--games", "256", "--shards", "1", *args])
            manifest = forge.expand_template("sprt", template_path, template, params)
        return params, manifest

    def test_the_gate_model_reaches_the_run_but_not_the_wrapper(self) -> None:
        _params, manifest = self.parameters("--elo1", "1.5", "--sprt-model", "logistic")
        hypothesis = manifest_metadata({**manifest, "kind": "sprt"})["sprt_hypothesis"]
        self.assertEqual(("logistic", 1.5), (hypothesis["model"], hypothesis["elo1"]))
        self.assertNotIn("sprt-model", manifest["tasks"][0]["command"])

    def test_the_neutral_gate_bounds_reach_the_run_and_the_wrapper(self) -> None:
        _params, manifest = self.parameters(
            "--elo0", "-2.5", "--elo1", "0.5", "--alpha", "0.1", "--beta", "0.1", "--sprt-model", "logistic")
        hypothesis = manifest_metadata({**manifest, "kind": "sprt"})["sprt_hypothesis"]
        self.assertEqual({"elo0": -2.5, "elo1": 0.5, "alpha": 0.1, "beta": 0.1, "model": "logistic"}, hypothesis)
        self.assertIn("-2.5", str(manifest["tasks"][0]["command"]))
        # A pair set a little above 0 Elo leans to "not worse".
        self.assertGreater(sprt_llr.pentanomial_llr([12, 484, 4027, 456, 21], -2.5, 0.5, "logistic"), 0.0)

    def test_an_unknown_model_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            self.parameters("--sprt-model", "bayesian")


def sprt_llr_points_limit() -> int:
    from forge_lib import status

    return status.SPRT_LLR_GRAPH_POINTS + 2


if __name__ == "__main__":
    unittest.main()
