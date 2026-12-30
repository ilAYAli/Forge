"""Keep the games of finished SPRT runs as net training data.

fastchess writes a PGN beside each task's log. The worker sends it with the
task's result, and the end of the run packs all of them into
``~/assets/training/selfplay/<run>/games.pgn.zst`` with a ``run.json``.
Nothing here may fail a task or a run: the games are a by-product.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from .core import read_json, write_json

GAMES_DIR = Path("~/assets/training/selfplay")
# The disk also holds the runs and the net trainings, which go first.
MIN_FREE_BYTES = 20_000_000_000
# Public engines; the games of private bots are not to be kept.
KEPT_ENGINE_RE = re.compile(r"(enyo_[0-9a-f]{7,40}(_tune)?|(stockfish|plentychess|berserk|reckless)(_.*)?)$")
TERMINATION_RE = re.compile(rb'^\[Termination "([^"]*)"\]', re.MULTILINE)


def games_dir() -> Path:
    return Path(os.environ.get("FORGE_GAMES_DIR") or GAMES_DIR).expanduser()


def task_game_files(transfers: list[tuple[Path, Path]]) -> list[tuple[Path, Path]]:
    """The PGN beside each log a task sends, with its place on the coordinator."""
    return [
        (local.with_suffix(".pgn"), remote.with_suffix(".pgn"))
        for local, remote in transfers
        if local.suffix == ".log" and local.with_suffix(".pgn").is_file()
    ]


def command_settings(command: str) -> dict[str, Any]:
    """The flags of an sprt command; --*-uci options as a mapping."""
    settings: dict[str, Any] = {}
    tokens = shlex.split(command)
    for flag, value in zip(tokens, tokens[1:]):
        if not flag.startswith("--") or value.startswith("--"):
            continue
        name = flag[2:].replace("-", "_")
        if name.endswith("_uci"):
            option, _, setting = value.partition("=")
            settings.setdefault(name, {})[option] = setting
        else:
            settings[name] = value
    return settings


def run_record(run: str, manifest: dict[str, Any], event: str) -> dict[str, Any] | None:
    """What played, or None for a run whose games are not to be kept."""
    tasks = manifest.get("tasks") or []
    if str(manifest.get("kind") or "").lower() != "sprt" or not tasks:
        return None
    settings = command_settings(str(tasks[0].get("command") or ""))
    sides = {}
    for side in ("candidate", "reference"):
        engine = Path(str(settings.get(side) or "")).name
        if not KEPT_ENGINE_RE.match(engine):
            return None
        options = settings.get(f"{side}_uci") or {}
        sides[side] = {
            "engine": engine,
            "net": Path(str(options.get("nnue_file") or "")).name or None,
            "tc": None if settings.get("nodes") or settings.get("depth")
            else settings.get(f"{side}_tc") or settings.get("tc"),
            "options": options,
        }
    return {
        "schema": "forge.games.v1",
        "run": run,
        "event": event,
        "comment": manifest.get("comment"),
        **sides,
        **{key: settings.get(key) for key in ("nodes", "depth", "threads", "book")},
    }


def save_run_games(run_dir: Path, manifest: dict[str, Any], event: str) -> Path | None:
    """Pack the run's PGNs; returns the file, or None when there is nothing to keep."""
    record = run_record(run_dir.name, manifest, event)
    sources = sorted((run_dir / "outputs").glob("*/logs/*.pgn"))
    if record is None or not sources:
        return None
    target_dir = games_dir() / run_dir.name
    target_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target_dir).free < MIN_FREE_BYTES:
        if not any(target_dir.iterdir()):
            target_dir.rmdir()
        print(f"games of {run_dir.name} not kept: the disk is nearly full", file=sys.stderr)
        return None

    target = target_dir / "games.pgn.zst"
    partial = target.with_suffix(".zst.tmp")
    endings: Counter[str] = Counter()
    hosts: Counter[str] = Counter()
    size = 0
    try:
        # Lowest priority: this host may already play the next match.
        packer = subprocess.Popen(
            ["nice", "-n", "19", "zstd", "-q", "-12", "-f", "-o", str(partial)],
            stdin=subprocess.PIPE,
        )
        with packer:
            assert packer.stdin is not None
            for source in sources:
                data = source.read_bytes().rstrip(b"\n") + b"\n\n"
                packer.stdin.write(data)
                size += len(data)
                found = [item.decode(errors="replace") for item in TERMINATION_RE.findall(data)]
                endings.update(found)
                hosts[task_host(run_dir, source.stem)] += len(found)
        if packer.returncode != 0:
            raise RuntimeError(f"zstd failed: {packer.returncode}")
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)

    record.update({
        "games": sum(endings.values()),
        "terminations": dict(endings),
        "hosts": dict(hosts),
        "pgn_bytes": size,
        "zst_bytes": target.stat().st_size,
    })
    write_json(target_dir / "run.json", record)
    if event == "run_done":
        # A stopped run may be resumed and is then packed again, from all of them.
        for source in sources:
            source.unlink(missing_ok=True)
    return target


def task_host(run_dir: Path, task: str) -> str:
    try:
        done = read_json(run_dir / "state" / f"{task}.done.json")
    except (OSError, ValueError, SystemExit):
        return "?"
    worker = done.get("worker") if isinstance(done, dict) else None
    return str((worker or {}).get("name") or done.get("host") or "?")
