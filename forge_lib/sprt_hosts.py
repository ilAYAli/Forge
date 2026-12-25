"""SPRT results by host: per-host scores, time losses and recounts.

A distributed SPRT plays its pairs on many hosts. One host that throttles or
runs out of time skews the pooled score while the result looks normal. This
module reads a finished run's game logs, scores each host on its own and
recounts the run without named hosts; the original result is never changed.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from .core import read_json

# "Finished game 3 (candidate vs reference): 1-0 {Black loses on time}"
GAME_LINE = re.compile(r"Finished game (\d+) \((\w+) vs (\w+)\): (1-0|0-1|1/2-1/2) \{([^}]*)\}")
# A host's score differs from the rest by far more than chance at this many
# standard errors (about 1 in 370 by chance alone, per host).
OUTLIER_Z = 3.0
# Fewer pairs than this on a host say too little to compare it.
OUTLIER_MIN_PAIRS = 50


def candidate_score(white: str, result: str) -> float:
    """The candidate's score in one game, from the side it played."""
    white_score = {"1-0": 1.0, "0-1": 0.0}.get(result, 0.5)
    return white_score if white == "candidate" else 1.0 - white_score


def time_loser(white: str, black: str, result: str, reason: str) -> str | None:
    """'candidate' or 'reference' if that side lost the game on time."""
    if "loses on time" not in reason:
        return None
    if result == "1-0":
        return black
    if result == "0-1":
        return white
    return None


def task_log_games(text: str) -> list[tuple[int, float, str | None]]:
    """(game number, candidate score, side that lost on time) per finished game."""
    games = []
    for match in GAME_LINE.finditer(text):
        number, white, black, result, reason = match.groups()
        if {white, black} != {"candidate", "reference"}:
            continue
        games.append((int(number), candidate_score(white, result), time_loser(white, black, result, reason)))
    return games


def games_pentanomial(games: list[tuple[int, float, str | None]]) -> list[int]:
    """Pair results [LL, LD, LW+DD, DW, WW]: games 1-2, 3-4, ... share an opening."""
    by_number = {number: score for number, score, _ in games}
    pentanomial = [0, 0, 0, 0, 0]
    for number in sorted(by_number):
        if number % 2 == 1 and number + 1 in by_number:
            pentanomial[int(round(2 * (by_number[number] + by_number[number + 1])))] += 1
    return pentanomial


def task_log_text(run_dir: Path, task: str, done: dict[str, Any]) -> str | None:
    """The fastchess log of one task, which names each game's result and how it ended."""
    candidates = [
        Path(str(output.get("path")))
        for output in done.get("outputs") or []
        if isinstance(output, dict) and str(output.get("path") or "").endswith(".log")
    ]
    candidates.append(run_dir / "outputs" / task / "logs" / f"{task}.log")
    for path in candidates:
        try:
            return path.read_text(errors="replace")
        except OSError:
            continue
    return None


def run_task_results(run_dir: Path) -> list[dict[str, Any]]:
    """Host, pairs and time losses of every task that finished with a log."""
    results = []
    for done_path in sorted((run_dir / "state").glob("*.done.json")):
        try:
            done = read_json(done_path)
        except (OSError, ValueError, SystemExit):
            continue
        if not isinstance(done, dict) or done.get("skipped") or done.get("rc") not in (0, None):
            continue
        task = str(done.get("task") or done_path.name.removesuffix(".done.json"))
        worker = done.get("worker") if isinstance(done.get("worker"), dict) else {}
        host = str(worker.get("name") or done.get("host") or "?")
        text = task_log_text(run_dir, task, done)
        if text is None:
            continue
        games = task_log_games(text)
        if not games:
            continue
        losers = [loser for _, _, loser in games if loser]
        results.append({
            "task": task,
            "host": host,
            "games": len(games),
            "pentanomial": games_pentanomial(games),
            "wdl": [
                sum(1 for _, score, _ in games if score == 1.0),
                sum(1 for _, score, _ in games if score == 0.5),
                sum(1 for _, score, _ in games if score == 0.0),
            ],
            "time_losses": {side: losers.count(side) for side in ("candidate", "reference")},
        })
    return results


def pentanomial_score(pentanomial: list[int]) -> tuple[float, float] | None:
    """Mean per-game score rate and its standard error over pairs."""
    pairs = sum(pentanomial)
    if pairs < 2:
        return None
    mean = sum(index * count for index, count in enumerate(pentanomial)) / (4.0 * pairs)
    variance = sum(count * (index / 4.0 - mean) ** 2 for index, count in enumerate(pentanomial)) / (pairs - 1)
    return mean, math.sqrt(variance / pairs)


def pooled(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Pairs, games, W/D/L, Elo and 95% half-width of a set of task results."""
    from .status import pentanomial_elo_ci

    pentanomial = [sum(result["pentanomial"][index] for result in results) for index in range(5)]
    wdl = [sum(result["wdl"][index] for result in results) for index in range(3)]
    estimate = pentanomial_elo_ci(pentanomial)
    return {
        "games": sum(result["games"] for result in results),
        "pairs": sum(pentanomial),
        "pentanomial": pentanomial,
        "wdl": wdl,
        "elo": estimate[0] if estimate else None,
        "ci": estimate[1] if estimate else None,
        "time_losses": {
            side: sum(result["time_losses"][side] for result in results) for side in ("candidate", "reference")
        },
    }


def host_breakdown(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each host's own score, and how far it lies from the other hosts.

    ``z`` is the host's distance from the pooled score of the hosts not yet
    found far off, in standard errors. The farthest host beyond OUTLIER_Z is
    set aside and the rest compared again, so one host far off does not make
    the others look off; ``outlier`` marks the hosts set aside.
    """
    hosts = sorted({result["host"] for result in results})
    breakdown = {}
    scores = {}
    for host in hosts:
        entry = pooled([result for result in results if result["host"] == host])
        entry["z"] = None
        entry["outlier"] = False
        breakdown[host] = entry
        if entry["pairs"] >= OUTLIER_MIN_PAIRS:
            scores[host] = pentanomial_score(entry["pentanomial"])
    trusted = set(hosts)
    while True:
        for host in hosts:
            if breakdown[host]["outlier"] or not scores.get(host):
                continue
            rest = [result for result in results if result["host"] in trusted and result["host"] != host]
            rest_score = pentanomial_score(pooled(rest)["pentanomial"]) if rest else None
            error = math.hypot(scores[host][1], rest_score[1]) if rest_score else 0.0
            breakdown[host]["z"] = (scores[host][0] - rest_score[0]) / error if error > 0 else None
        candidates = [
            host for host in trusted
            if breakdown[host]["z"] is not None and abs(breakdown[host]["z"]) >= OUTLIER_Z
        ]
        if not candidates or len(trusted) <= 2:
            return breakdown
        worst = max(candidates, key=lambda host: abs(breakdown[host]["z"]))
        breakdown[worst]["outlier"] = True
        trusted.discard(worst)


def host_warnings(breakdown: dict[str, dict[str, Any]]) -> list[str]:
    """Hosts whose score is far off the others', and hosts with time losses."""
    warnings = []
    for host, entry in breakdown.items():
        z = entry.get("z")
        if entry.get("outlier") and z is not None:
            elo = entry.get("elo")
            elo_text = f" elo {elo:+.1f}" if elo is not None else ""
            warnings.append(f"{host}{elo_text} is {z:+.1f} sd off the other hosts")
    for host, entry in breakdown.items():
        losses = entry["time_losses"]
        if losses["candidate"] or losses["reference"]:
            warnings.append(
                f"{host} time losses candidate {losses['candidate']} reference {losses['reference']}"
            )
    return warnings


def warning_field(warnings: list[str]) -> str | None:
    """The result line's warning: 'warn=' and the warnings joined by '; '."""
    return "warn=" + "; ".join(warnings) if warnings else None


def recount(
    results: list[dict[str, Any]], without: list[str], hypothesis: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The run's result from the tasks played on hosts not in ``without``."""
    from . import sprt_llr

    kept = [result for result in results if result["host"] not in set(without)]
    entry = pooled(kept)
    entry["without"] = sorted(without)
    entry["dropped_games"] = sum(result["games"] for result in results) - entry["games"]
    if hypothesis is not None and entry["pairs"]:
        entry["llr"] = sprt_llr.pentanomial_llr(
            entry["pentanomial"], float(hypothesis["elo0"]), float(hypothesis["elo1"]), str(hypothesis["model"])
        )
    return entry


def breakdown_text(breakdown: dict[str, dict[str, Any]]) -> str:
    lines = [f"{'host':<20} {'games':>6} {'elo':>7} {'ci':>5} {'sd off':>7} {'time losses c/r':>16}"]
    for host, entry in breakdown.items():
        elo = "—" if entry["elo"] is None else f"{entry['elo']:+.1f}"
        ci = "—" if entry["ci"] is None else f"{entry['ci']:.1f}"
        z = "—" if entry["z"] is None else f"{entry['z']:+.1f}"
        losses = entry["time_losses"]
        lines.append(
            f"{host:<20} {entry['games']:>6} {elo:>7} {ci:>5} {z:>7} "
            f"{losses['candidate']:>8}/{losses['reference']}"
        )
    return "\n".join(lines)


# --- Recorded corrections -------------------------------------------------
#
# A correction lives in the run's row of the SPRT database, beside the
# original numbers, which stay as they are: ``recount`` holds the result
# without named hosts (JSON) and ``suspect`` why the result is invalid. The
# score page ranks the recount and leaves invalid results out; status and
# history show either with a mark and the reason.

_CORRECTIONS_CACHE: dict[str, Any] = {}


def sprt_db_path() -> Path:
    from .reports import sprt_report_db_path

    return sprt_report_db_path()


def sprt_corrections(db_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Every recorded correction by run name; read again when the database changes."""
    import sqlite3

    path = db_path or sprt_db_path()
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return {}
    key = str(path)
    cached = _CORRECTIONS_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    corrections: dict[str, dict[str, Any]] = {}
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(sprt)")}
            if "suspect" in columns:
                recount_column = "recount" if "recount" in columns else "NULL"
                rows = connection.execute(
                    f"SELECT run, elo, ci, games, {recount_column}, suspect FROM sprt "
                    f"WHERE run IS NOT NULL AND ({recount_column} IS NOT NULL OR suspect IS NOT NULL)"
                ).fetchall()
            else:
                rows = []
        finally:
            connection.close()
    except sqlite3.Error:
        return {}
    for run, elo, ci, games, recount_json, suspect in rows:
        correction = correction_from_row(elo, ci, games, recount_json, suspect)
        if correction:
            corrections[str(run)] = correction
    _CORRECTIONS_CACHE[key] = (mtime, corrections)
    return corrections


def correction_from_row(
    elo: Any, ci: Any, games: Any, recount_json: Any, suspect: Any
) -> dict[str, Any] | None:
    import json

    original = {"elo": elo, "ci": ci, "games": games}
    if suspect:
        return {"kind": "invalid", "reason": str(suspect), "original": original}
    try:
        recounted = json.loads(recount_json) if recount_json else None
    except ValueError:
        recounted = None
    if not isinstance(recounted, dict):
        return None
    return {"kind": "recount", **recounted, "original": original}


def correction_title(correction: dict[str, Any]) -> str:
    """The hover text: what was done, why, and the original numbers."""
    original = correction.get("original") or {}
    was = ""
    if isinstance(original.get("elo"), (int, float)):
        ci = original.get("ci")
        ci_text = f" ±{ci:.1f}" if isinstance(ci, (int, float)) else ""
        was = f"; recorded elo {original['elo']:+.1f}{ci_text} over {original.get('games')} games"
    if correction.get("kind") == "invalid":
        return f"invalid: {correction.get('reason')}{was}"
    without = ", ".join(correction.get("without") or [])
    return f"recounted without {without}: {correction.get('reason')}{was}"


def corrected_fields(fields: list[str], correction: dict[str, Any] | None) -> list[str]:
    """A result line with a correction applied and marked; the same line without one."""
    if not correction:
        return list(fields)
    if correction.get("kind") == "invalid":
        return [*fields, "result=invalid"]
    from .status import pooled_los_percent

    elo, ci = correction.get("elo"), correction.get("ci")
    games = correction.get("games")
    wdl = correction.get("wdl")
    replaced = []
    for field in fields:
        key, _, value = str(field).partition("=")
        name = key.removesuffix("~")
        if name == "elo" and isinstance(elo, (int, float)):
            field = f"elo={elo:+.1f}"
        elif name == "ci" and isinstance(ci, (int, float)):
            field = f"ci={ci:.1f}"
        elif name == "games" and isinstance(games, int):
            total = value.partition("/")[2]
            field = f"games={games}" + (f"/{total}" if total else "")
        elif name == "llr" and isinstance(correction.get("llr"), (int, float)):
            bound = value.partition("/")[2].split(" ")[0]
            field = f"llr={correction['llr']:.2f}" + (f"/{bound}" if bound else "")
        elif name == "los":
            if isinstance(elo, (int, float)) and isinstance(ci, (int, float)) and ci > 0:
                field = f"los={pooled_los_percent(elo, ci):.1f}%"
        elif name == "draw" and isinstance(wdl, list) and len(wdl) == 3 and sum(wdl):
            field = f"draw={100.0 * wdl[1] / sum(wdl):.1f}%"
        replaced.append(field)
    return [*replaced, "recount=without:" + ",".join(correction.get("without") or [])]


def apply_correction(payload: dict[str, Any], corrections: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """A run payload with its current correction, if any, applied to the recorded result line.

    The recorded line travels in ``correction["recorded_fields"]``, so a
    payload stored while corrected is set right again once the correction
    is cleared or changed.
    """
    run = str(payload.get("run") or "")
    if not run or str(payload.get("kind") or "sprt").lower() != "sprt":
        return payload
    previous = payload.get("correction") if isinstance(payload.get("correction"), dict) else {}
    correction = (sprt_corrections() if corrections is None else corrections).get(run)
    if not correction and not previous:
        return payload
    display = payload.get("display") if isinstance(payload.get("display"), dict) else None
    recorded_fields = previous.get("recorded_fields")
    if not isinstance(recorded_fields, list):
        recorded_fields = display.get("fields") if display and isinstance(display.get("fields"), list) else None
    recorded_line = previous.get("recorded_status_line", payload.get("status_line"))
    updated = {key: value for key, value in payload.items() if key != "correction"}
    if correction:
        updated["correction"] = {
            **correction,
            "title": correction_title(correction),
            **({"recorded_fields": recorded_fields} if recorded_fields is not None else {}),
            **({"recorded_status_line": recorded_line} if isinstance(recorded_line, str) else {}),
        }
    if display is not None and recorded_fields is not None:
        updated["display"] = {**display, "fields": corrected_fields(recorded_fields, correction)}
    if isinstance(recorded_line, str):
        updated["status_line"] = " ".join(corrected_fields(recorded_line.split(" "), correction))
    return updated


def store_correction(run: str, *, recount_entry: dict[str, Any] | None = None,
                     invalid: str | None = None, clear: bool = False,
                     db_path: Path | None = None) -> dict[str, Any]:
    """Record or clear a run's correction; the original numbers are not touched."""
    import json
    import sqlite3

    from .status import SPRT_DB_SCHEMA, migrate_sprt_result_columns

    path = db_path or sprt_db_path()
    if not path.is_file():
        raise SystemExit(f"SPRT database not found: {path}")
    connection = sqlite3.connect(path)
    try:
        connection.executescript(SPRT_DB_SCHEMA)
        migrate_sprt_result_columns(connection)
        row = connection.execute(
            "SELECT elo, ci, games, recount, suspect FROM sprt WHERE run = ?", (run,)
        ).fetchone()
        if row is None:
            raise SystemExit(f"{run}: no recorded SPRT result")
        if clear:
            connection.execute("UPDATE sprt SET recount = NULL, suspect = NULL WHERE run = ?", (run,))
        elif invalid is not None:
            connection.execute("UPDATE sprt SET suspect = ? WHERE run = ?", (invalid, run))
        elif recount_entry is not None:
            connection.execute(
                "UPDATE sprt SET recount = ? WHERE run = ?", (json.dumps(recount_entry, sort_keys=True), run)
            )
        connection.commit()
        row = connection.execute(
            "SELECT elo, ci, games, recount, suspect FROM sprt WHERE run = ?", (run,)
        ).fetchone()
    finally:
        connection.close()
    _CORRECTIONS_CACHE.clear()
    return correction_from_row(*row) or {"kind": None, "original": {"elo": row[0], "ci": row[1], "games": row[2]}}


# --- Host check at completion ---------------------------------------------

HOST_CHECK_NAME = "host-check.json"


def host_check(run_dir: Path) -> dict[str, Any]:
    results = run_task_results(run_dir)
    breakdown = host_breakdown(results)
    return {"hosts": breakdown, "warnings": host_warnings(breakdown)}


def write_host_check(run_dir: Path) -> dict[str, Any]:
    """Check a finished run's hosts and keep the result in its state directory."""
    from .core import write_json

    check = host_check(run_dir)
    write_json(run_dir / "state" / HOST_CHECK_NAME, check)
    return check


def stored_warning_field(run_dir: Path) -> str | None:
    """The result line's warning from the check made when the run finished."""
    try:
        check = read_json(run_dir / "state" / HOST_CHECK_NAME)
    except (OSError, ValueError, SystemExit):
        return None
    warnings = check.get("warnings") if isinstance(check, dict) else None
    return warning_field([str(item) for item in warnings]) if isinstance(warnings, list) else None


# --- forge recount ----------------------------------------------------------

def cmd_recount(args: Any) -> int:
    """Show a finished SPRT run by host; record or clear a recount or an invalid mark."""
    import json

    from .core import manifest_metadata, runs_dir
    from .sprt_llr import hypothesis_from_parameters

    run_arg = Path(str(args.run)).expanduser()
    run_dir = run_arg if run_arg.is_dir() else runs_dir() / str(args.run)
    run = run_dir.name
    without = sorted({host.strip() for host in (args.without or "").split(",") if host.strip()})
    actions = sum(bool(action) for action in (without, args.invalid, args.clear))
    if actions > 1:
        raise SystemExit("give one of --without, --invalid and --clear")
    if (without or args.invalid) and not (args.reason or "").strip():
        raise SystemExit("--reason is required: say why the result is recounted or invalid")

    results = run_task_results(run_dir) if run_dir.is_dir() else []
    report: dict[str, Any] = {"run": run}
    if results:
        breakdown = host_breakdown(results)
        report["hosts"] = breakdown
        report["warnings"] = host_warnings(breakdown)
    if without:
        if not results:
            raise SystemExit(f"{run}: no game logs to recount (run directory {run_dir})")
        unknown = [host for host in without if host not in report["hosts"]]
        if unknown:
            raise SystemExit(f"{run}: no games on {', '.join(unknown)}; hosts: {', '.join(report['hosts'])}")
        try:
            manifest = read_json(run_dir / "manifest.json")
        except (OSError, ValueError, SystemExit):
            manifest = {}
        hypothesis = hypothesis_from_parameters(manifest_metadata(manifest).get("sprt_hypothesis"))
        entry = recount(results, without, hypothesis)
        entry["reason"] = args.reason.strip()
        from .core import epoch
        from .status import format_epoch_timestamp

        entry["at"] = format_epoch_timestamp(epoch())
        report["correction"] = store_correction(run, recount_entry=entry)
    elif args.invalid:
        report["correction"] = store_correction(run, invalid=args.reason.strip())
    elif args.clear:
        report["correction"] = store_correction(run, clear=True)
    else:
        report["correction"] = sprt_corrections().get(run)

    if args.json:
        print(json.dumps(report, sort_keys=True))
        return 0
    if "hosts" in report:
        print(breakdown_text(report["hosts"]))
        all_hosts = pooled(results)
        if all_hosts["elo"] is not None:
            print(f"{'all hosts':<20} {all_hosts['games']:>6} {all_hosts['elo']:>+7.1f} {all_hosts['ci']:>5.1f}")
        for warning in report["warnings"]:
            print(f"warning: {warning}")
    elif not run_dir.is_dir():
        print(f"{run}: the run directory is gone; no per-host scores")
    correction = report.get("correction")
    if correction and correction.get("kind"):
        print(correction_title(correction))
        if correction["kind"] == "recount" and isinstance(correction.get("elo"), (int, float)):
            ci = correction.get("ci")
            print(f"recount: elo {correction['elo']:+.1f}" + (f" ±{ci:.1f}" if ci else "")
                  + f" over {correction.get('games')} games")
    elif args.clear:
        print(f"{run}: no correction; the recorded result stands")
    return 0
