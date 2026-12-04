from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

from .status import SPRT_DB_PATH


SPRT_DEFAULT_REFERENCE_NET = "nn-1a298aa575a0.nnue"
SPRT_DEFAULT_ENGINE_FILTER = "*"
SPRT_DEFAULT_REFERENCE_ENGINE = "stockfish"
SPRT_DEFAULT_TC_FILTER = "timed"
# Reference engine filter: the candidate's own engine on the reference side.
SPRT_REFERENCE_ENGINE_SAME = "same"
# What one ranked row stands for: its latest result is shown. "candidate" is
# an engine and net against a reference engine; "net" is a net against the
# reference net, whichever engine played it most recently.
SPRT_GROUPS = {
    "candidate": "engine, candidate_net, reference_engine",
    "net": "candidate_net, reference_net",
}


def sprt_report_db_path() -> Path:
    override = os.environ.get("FORGE_SPRT_DB")
    return Path(override).expanduser() if override else SPRT_DB_PATH


def candidate_filter(value: str) -> tuple[str, str]:
    """Return the displayed candidate filter and its SQL LIKE pattern."""
    displayed = value.strip() or "*"
    if "*" in displayed or "?" in displayed:
        pattern = displayed.replace("*", "%").replace("?", "_")
    elif "%" in displayed or "_" in displayed:
        pattern = displayed
    else:
        pattern = displayed + "%"
    return displayed, pattern


def candidate_pattern(value: str) -> str:
    """Return the SQL LIKE pattern for a candidate filter."""
    return candidate_filter(value)[1]


def engine_filter(value: str) -> tuple[str, str]:
    """Return the displayed engine filter and its SQL LIKE pattern."""
    displayed = Path(value.strip()).name if value.strip() else "*"
    pattern = displayed.replace("*", "%").replace("?", "_")
    return displayed, pattern


def tc_filter(value: str) -> tuple[str, str]:
    """Return the displayed time-control filter and its SQL LIKE pattern.

    ``timed`` (the default) selects equal-clock games only; any other value
    is a shell wildcard over the stored tc, so ``nodes=25000`` or ``nodes=*``
    selects fixed-node games, ``* vs *`` time-odds matches and ``*``
    everything.
    """
    displayed = value.strip() or SPRT_DEFAULT_TC_FILTER
    return displayed, displayed.replace("*", "%").replace("?", "_")


def reference_pattern(value: str) -> tuple[str, re.Pattern[str]]:
    """Return a basename filter and its compiled regular expression.

    Reference filters are regular expressions, with shell-style wildcards
    accepted as a convenience (for example, ``nn-*.nnue``). Matching is
    performed against the complete basename stored in the SPRT database.
    """
    value = value.strip()
    pattern = Path(value).name if value else ".*"
    try:
        compiled = re.compile(pattern)
    except re.error:
        # Not a regular expression ('*', '*.nnue'): a shell wildcard, then.
        compiled = re.compile(fnmatch.translate(pattern))
    return pattern, compiled


def _reference_net_matches(
    compiled: re.Pattern[str], shell_pattern: str, value: Any,
) -> int:
    if value is None:
        return 0
    name = str(value)
    return int(bool(compiled.search(name) or fnmatch.fnmatchcase(name, shell_pattern)))


def sprt_score_report(
    *,
    reference_net: str = SPRT_DEFAULT_REFERENCE_NET,
    candidate_net: str = "*",
    engine: str = SPRT_DEFAULT_ENGINE_FILTER,
    reference_engine: str = SPRT_DEFAULT_REFERENCE_ENGINE,
    tc: str = SPRT_DEFAULT_TC_FILTER,
    group_by: str = "candidate",
    min_games: int = 1500,
    limit: int = 20,
    show_run: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any]:
    if min_games < 0:
        raise ValueError("min_games must be non-negative")
    if limit < 1 or limit > 1000:
        raise ValueError("limit must be between 1 and 1000")
    if group_by not in SPRT_GROUPS:
        raise ValueError(f"group_by must be one of {', '.join(SPRT_GROUPS)}")
    path = db_path or sprt_report_db_path()
    if not path.is_file():
        raise FileNotFoundError(f"SPRT database not found: {path}")

    reference_filter, reference_re = reference_pattern(reference_net)
    candidate_filter_value, candidate_like = candidate_filter(candidate_net)
    engine_filter_value, engine_like = engine_filter(engine)
    reference_engine_value, reference_engine_like = engine_filter(reference_engine)
    tc_value, tc_like = tc_filter(tc)

    # Filters on the result itself, before a row is turned around.
    where: list[str] = []
    params: list[Any] = []
    if min_games:
        where.append("games >= ?")
        params.append(min_games)
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    table_columns = {row[1] for row in connection.execute("PRAGMA table_info(sprt)")}
    has_tc = "tc" in table_columns
    has_ci = "ci" in table_columns
    if has_tc:
        if tc_value == SPRT_DEFAULT_TC_FILTER:
            # Fixed-depth/node matches measure move quality, not playing
            # strength at a clock, and time-odds matches ("60+0.6 vs 10+0.1")
            # give one side extra time; they are ranked only when asked for.
            where.append(
                "(tc IS NULL OR (tc NOT LIKE 'depth=%' AND tc NOT LIKE 'nodes=%' AND tc NOT LIKE '% vs %'))"
            )
        elif tc_value != "*":
            where.append("tc LIKE ?")
            params.append(tc_like)
            if " vs " not in tc_value:
                # "60+*" means games at 60+, not a time-odds match with one side at 60+.
                where.append("tc NOT LIKE '% vs %'")
    elif tc_value not in (SPRT_DEFAULT_TC_FILTER, "*"):
        where.append("0")
    # A configured candidate or an untrustworthy result says nothing about the
    # engine as shipped; such rows stay in the database as history only.
    if "candidate_options" in table_columns:
        where.append("(candidate_options IS NULL OR candidate_options = '')")
    if "suspect" in table_columns:
        where.append("suspect IS NULL")
    result_predicate = " AND ".join(where) or "1"

    # Filters on the sides, after a row is seen from the candidate's side.
    side_where = ["reference_net REGEXP ?", "candidate_net LIKE ?", "engine LIKE ?"]
    side_params: list[Any] = [reference_filter, candidate_like, engine_like]
    if reference_engine_value == SPRT_REFERENCE_ENGINE_SAME:
        # The same engine on both sides: the result compares the nets alone.
        side_where.append("reference_engine = engine")
    elif reference_engine_value == "*":
        # '*' also selects results recorded before the reference engine was.
        side_where.append("(reference_engine LIKE ? OR reference_engine IS NULL)")
        side_params.append(reference_engine_like)
    else:
        side_where.append("reference_engine LIKE ?")
        side_params.append(reference_engine_like)
    side_predicate = " AND ".join(side_where)

    columns = ["rank", "elo", "ci", "candidate", "candidate_net", "reference", "reference_net", "tc", "games", "date"]
    if show_run:
        columns.append("run")
    tc_column = "tc" if has_tc else "NULL AS tc"
    ci_column = "ci" if has_ci else "NULL AS ci"
    # A result whose candidate net is the reference net (nn-1a298 played as
    # the candidate against an Enyo net) is turned around: names swapped and
    # the Elo negated, so every row reads as the candidate net against the
    # reference net. Then the latest result per group (SPRT_GROUPS) and tc.
    query = f"""
        WITH result AS (
            SELECT id, date, run, games, {tc_column}, elo, {ci_column}, engine, reference_engine,
                   candidate_net, reference_net,
                   (NOT REGEXP(?, reference_net) AND REGEXP(?, candidate_net)) AS flipped
            FROM sprt
            WHERE {result_predicate}
        ), side AS (
            SELECT id, date, run, games, tc, flipped, ci,
                   CASE WHEN flipped THEN -elo ELSE elo END AS elo,
                   CASE WHEN flipped THEN reference_engine ELSE engine END AS engine,
                   CASE WHEN flipped THEN engine ELSE reference_engine END AS reference_engine,
                   CASE WHEN flipped THEN reference_net ELSE candidate_net END AS candidate_net,
                   CASE WHEN flipped THEN candidate_net ELSE reference_net END AS reference_net
            FROM result
        )
        SELECT ROW_NUMBER() OVER (ORDER BY elo DESC) AS rank,
               elo, ci, engine AS candidate, candidate_net, reference_engine AS reference, reference_net,
               tc, games, date, run
        FROM (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY {SPRT_GROUPS[group_by]}, tc
                ORDER BY date DESC, id DESC
            ) AS candidate_rank
            FROM side
            WHERE {side_predicate}
        )
        WHERE candidate_rank = 1
        ORDER BY elo DESC
        LIMIT ?
    """
    params = [reference_filter, reference_filter, *params, *side_params, limit]

    connection.row_factory = sqlite3.Row
    connection.create_function(
        "REGEXP",
        2,
        lambda pattern, value: _reference_net_matches(reference_re, str(pattern), value),
    )
    try:
        rows = [dict(row) for row in connection.execute(query, params)]
    finally:
        connection.close()
    return {
        "template": "sprt",
        "report": "score",
        "columns": columns,
        "rows": rows,
        "filters": {
            "reference_net": reference_filter,
            "candidate_net": candidate_filter_value,
            "engine": engine_filter_value,
            "reference_engine": reference_engine_value,
            "tc": tc_value,
            "group_by": group_by,
            "min_games": min_games,
            "limit": limit,
        },
    }


def report_text(payload: dict[str, Any]) -> str:
    columns = [str(column) for column in payload.get("columns", [])]
    rows = payload.get("rows", [])
    if not columns or not isinstance(rows, list):
        return ""

    def text_value(value: Any) -> str:
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.1f}"
        return str(value)

    values = [[text_value(row.get(column)) for column in columns] for row in rows if isinstance(row, dict)]
    widths = [max([len(column), *(len(row[index]) for row in values)]) for index, column in enumerate(columns)]
    line = "  ".join(column.ljust(widths[index]) for index, column in enumerate(columns))
    rule = "  ".join("-" * width for width in widths)
    body = ["  ".join(value.ljust(widths[index]) for index, value in enumerate(row)) for row in values]
    return "\n".join([line, rule, *body])


def cmd_report(args: argparse.Namespace) -> int:
    if args.template != "sprt" or args.report != "score":
        raise SystemExit(f"unknown report: {args.template} {args.report}")
    payload = sprt_score_report(
        show_run=bool(args.verbose),
        reference_net=args.reference_net,
        candidate_net=args.candidate_net,
        engine=args.engine or "",
        reference_engine=args.reference_engine or "",
        tc=args.tc or "",
        group_by=args.group_by,
        min_games=args.min_games,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(payload, sort_keys=True))
    else:
        print(report_text(payload))
    return 0
