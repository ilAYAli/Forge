from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from .engine_names import hash_name, with_versions
from .sprt_hosts import correction_from_row, correction_title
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


def parse_filter(value: str, default: str = "*", basename: bool = True) -> tuple[str, list[tuple[bool, str]]]:
    """Return the displayed filter and its (excluded, pattern) terms.

    Every SPRT report filter reads the same way: comma-separated terms, a
    leading ``!`` excluding a term, ``*`` for any run of characters and ``?``
    for one, everything else literal and case-insensitive. A value is
    selected when it matches some included term (any value, if there are none)
    and no excluded one. ``basename`` reduces a term to its last path
    component, as names are stored without directories.
    """
    terms: list[tuple[bool, str]] = []
    for part in (value.strip() or default).split(","):
        part = part.strip()
        excluded = part.startswith("!")
        part = part[1:].strip() if excluded else part
        if basename:
            part = Path(part).name
        if part:
            terms.append((excluded, part))
    if not terms:
        terms = [(False, default)]
    return ",".join(("!" if excluded else "") + term for excluded, term in terms), terms


def filter_sql(column: str, terms: list[tuple[bool, str]], *, nulls: bool = False) -> tuple[str, list[str]]:
    """Return a SQL predicate selecting ``column`` by ``terms`` and its parameters.

    A bare ``*`` selects every non-NULL value, or NULL too with ``nulls``.
    """
    def like(term: str) -> str:
        escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return escaped.replace("*", "%").replace("?", "_")

    included = [term for excluded, term in terms if not excluded]
    clauses: list[str] = []
    params: list[str] = []
    if not included or "*" in included:
        clauses.append("1" if nulls else f"{column} IS NOT NULL")
    else:
        clauses.append("(" + " OR ".join(f"{column} LIKE ? ESCAPE '\\'" for _ in included) + ")")
        params.extend(like(term) for term in included)
    for excluded, term in terms:
        if excluded:
            clauses.append(f"NOT COALESCE({column} LIKE ? ESCAPE '\\', 0)")
            params.append(like(term))
    return "(" + " AND ".join(clauses) + ")", params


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
    max_age_days: int = 0,
    show_run: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any]:
    if min_games < 0:
        raise ValueError("min_games must be non-negative")
    if max_age_days < 0:
        raise ValueError("max_age_days must be non-negative")
    if limit < 1 or limit > 1000:
        raise ValueError("limit must be between 1 and 1000")
    if group_by not in SPRT_GROUPS:
        raise ValueError(f"group_by must be one of {', '.join(SPRT_GROUPS)}")
    path = db_path or sprt_report_db_path()
    if not path.is_file():
        raise FileNotFoundError(f"SPRT database not found: {path}")

    reference_filter, reference_terms = parse_filter(reference_net)
    candidate_filter_value, candidate_terms = parse_filter(candidate_net)
    engine_filter_value, engine_terms = parse_filter(engine)
    reference_engine_value, reference_engine_terms = parse_filter(reference_engine)
    engine_terms = [(excluded, hash_name(term)) for excluded, term in engine_terms]
    reference_engine_terms = [(excluded, hash_name(term)) for excluded, term in reference_engine_terms]
    tc_value, tc_terms = parse_filter(tc, SPRT_DEFAULT_TC_FILTER, basename=False)

    # Filters on the result itself, before a row is turned around.
    where: list[str] = []
    params: list[Any] = []
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    table_columns = {row[1] for row in connection.execute("PRAGMA table_info(sprt)")}
    # A result recounted without some hosts (forge recount) is ranked by its
    # recount; the recorded numbers stay in their columns.
    has_recount = "recount" in table_columns

    def recounted(column: str) -> str:
        if not has_recount:
            return column
        return f"(CASE WHEN recount IS NOT NULL THEN json_extract(recount, '$.{column}') ELSE {column} END)"

    if min_games:
        where.append(f"{recounted('games')} >= ?")
        params.append(min_games)
    has_tc = "tc" in table_columns
    has_ci = "ci" in table_columns
    has_threads = "threads" in table_columns
    if has_tc:
        if tc_value == SPRT_DEFAULT_TC_FILTER:
            # Fixed-depth/node matches measure move quality, not playing
            # strength at a clock, and time-odds matches ("60+0.6 vs 10+0.1")
            # give one side extra time; they are ranked only when asked for.
            where.append(
                "(tc IS NULL OR (tc NOT LIKE 'depth=%' AND tc NOT LIKE 'nodes=%' AND tc NOT LIKE '% vs %'))"
            )
        elif tc_value != "*":
            tc_sql, tc_params = filter_sql("tc", tc_terms, nulls=True)
            where.append(tc_sql)
            params.extend(tc_params)
            if " vs " not in tc_value and "*" not in tc_value.split(","):
                # "60+*" means games at 60+, not a time-odds match with one side at 60+.
                where.append("(tc IS NULL OR tc NOT LIKE '% vs %')")
    elif tc_value not in (SPRT_DEFAULT_TC_FILTER, "*"):
        where.append("0")
    # A configured candidate or an untrustworthy result says nothing about the
    # engine as shipped; such rows stay in the database as history only.
    if "candidate_options" in table_columns:
        where.append("(candidate_options IS NULL OR candidate_options = '')")
    if "suspect" in table_columns:
        where.append("suspect IS NULL")
    if max_age_days:
        where.append("date >= date('now', 'localtime', ?)")
        params.append(f"-{max_age_days} days")
    result_predicate = " AND ".join(where) or "1"

    # Filters on the sides, after a row is seen from the candidate's side.
    side_where: list[str] = []
    side_params: list[Any] = []
    for column, terms in (
        ("reference_net", reference_terms), ("candidate_net", candidate_terms), ("engine", engine_terms),
    ):
        side_sql, side_sql_params = filter_sql(column, terms)
        side_where.append(side_sql)
        side_params.extend(side_sql_params)
    if reference_engine_value == SPRT_REFERENCE_ENGINE_SAME:
        # The same engine on both sides: the result compares the nets alone.
        side_where.append("reference_engine = engine")
    else:
        # '*' also selects results recorded before the reference engine was.
        side_sql, side_sql_params = filter_sql("reference_engine", reference_engine_terms, nulls=True)
        side_where.append(side_sql)
        side_params.extend(side_sql_params)
    side_predicate = " AND ".join(side_where)

    # A result is turned around when only its candidate net is a reference net.
    flip_reference_sql, flip_reference_params = filter_sql("reference_net", reference_terms)
    flip_candidate_sql, flip_candidate_params = filter_sql("candidate_net", reference_terms)

    columns = ["rank", "elo", "ci", "candidate", "candidate_net", "reference", "reference_net", "tc", "threads",
               "games", "date"]
    if show_run:
        columns.append("run")
    tc_column = "tc" if has_tc else "NULL AS tc"
    ci_column = f"{recounted('ci')} AS ci" if has_ci else "NULL AS ci"
    recount_column = "recount" if has_recount else "NULL AS recount"
    threads_column = "threads" if has_threads else "NULL AS threads"
    # A result whose candidate net is the reference net (nn-1a298 played as
    # the candidate against an Enyo net) is turned around: names swapped and
    # the Elo negated, so every row reads as the candidate net against the
    # reference net. Then the latest result per group (SPRT_GROUPS), tc and
    # engine threads: 1 and 4 threads are different tests. Results recorded
    # before threads were (August 2026) played the template's 1 thread.
    query = f"""
        WITH result AS (
            SELECT id, date, run, {recounted('games')} AS games, {tc_column}, {threads_column},
                   {recounted('elo')} AS elo, {ci_column}, engine, reference_engine,
                   candidate_net, reference_net, {recount_column}, elo AS recorded_elo,
                   {"ci" if has_ci else "NULL"} AS recorded_ci, games AS recorded_games,
                   (NOT COALESCE({flip_reference_sql}, 0)
                    AND COALESCE({flip_candidate_sql}, 0)) AS flipped
            FROM sprt
            WHERE {result_predicate}
        ), side AS (
            SELECT id, date, run, games, tc, threads, flipped, ci, recount, recorded_elo, recorded_ci, recorded_games,
                   CASE WHEN flipped THEN -elo ELSE elo END AS elo,
                   CASE WHEN flipped THEN reference_engine ELSE engine END AS engine,
                   CASE WHEN flipped THEN engine ELSE reference_engine END AS reference_engine,
                   CASE WHEN flipped THEN reference_net ELSE candidate_net END AS candidate_net,
                   CASE WHEN flipped THEN candidate_net ELSE reference_net END AS reference_net
            FROM result
        )
        SELECT ROW_NUMBER() OVER (ORDER BY elo DESC) AS rank,
               elo, ci, engine AS candidate, candidate_net, reference_engine AS reference, reference_net,
               tc, threads, games, date, run, recount, recorded_elo, recorded_ci, recorded_games
        FROM (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY {SPRT_GROUPS[group_by]}, tc, COALESCE(threads, 1)
                ORDER BY date DESC, id DESC
            ) AS candidate_rank
            FROM side
            WHERE {side_predicate}
        )
        WHERE candidate_rank = 1
        ORDER BY elo DESC
        LIMIT ?
    """
    params = [*flip_reference_params, *flip_candidate_params, *params, *side_params, limit]

    connection.row_factory = sqlite3.Row
    try:
        rows = [dict(row) for row in connection.execute(query, params)]
    finally:
        connection.close()
    for row in rows:
        recount_json = row.pop("recount", None)
        recorded = {"elo": row.pop("recorded_elo", None), "ci": row.pop("recorded_ci", None),
                    "games": row.pop("recorded_games", None)}
        correction = correction_from_row(recorded["elo"], recorded["ci"], recorded["games"], recount_json, None)
        if correction:
            row["correction"] = correction_title(correction)
        for side in ("candidate", "reference"):
            if row[side]:
                row[side] = with_versions(row[side])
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
            "max_age_days": max_age_days,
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

    def row_values(row: dict[str, Any]) -> list[str]:
        # A recounted result is marked '*'; the notes below the table say why.
        return [
            text_value(row.get(column)) + ("*" if column == "elo" and row.get("correction") else "")
            for column in columns
        ]

    values = [row_values(row) for row in rows if isinstance(row, dict)]
    widths = [max([len(column), *(len(row[index]) for row in values)]) for index, column in enumerate(columns)]
    line = "  ".join(column.ljust(widths[index]) for index, column in enumerate(columns))
    rule = "  ".join("-" * width for width in widths)
    body = ["  ".join(value.ljust(widths[index]) for index, value in enumerate(row)) for row in values]
    notes = [
        f"* {row.get('run')}: {row['correction']}"
        for row in rows if isinstance(row, dict) and row.get("correction")
    ]
    return "\n".join([line, rule, *body, *([""] + notes if notes else [])])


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
        max_age_days=args.max_age_days,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(payload, sort_keys=True))
    else:
        print(report_text(payload))
    return 0
