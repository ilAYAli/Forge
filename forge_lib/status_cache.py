"""Keep the ``status --json`` entry of a run nobody is working on.

The dashboard asks for the status every few seconds, and each stopped run
took a manifest of some 12 MB and thousands of marker files to say the same
thing again.  The entry is kept beside the run's manifest with the mtimes it
was made from, and used until one of them, or Forge itself, changes.
"""

from __future__ import annotations

import functools
import json
import os
import time
from pathlib import Path
from typing import Any

STATUS_CACHE_NAME = ".status-cache.json"
STATUS_CACHE_SCHEMA = "forge.status-cache.v1"
# Rates look back a few minutes, and a write in the same clock tick as the
# stamp would go unseen: leave a run that changed recently alone.
SETTLED_SECONDS = 600.0


@functools.lru_cache(maxsize=1)
def _code_stamp() -> str:
    """Another Forge version may compute something else from the same files."""
    entries = []
    for path in sorted(Path(__file__).parent.glob("*.py")):
        stat = path.stat()
        entries.append(f"{path.name}:{stat.st_mtime_ns}:{stat.st_size}")
    return ";".join(entries)


def run_stamp(run_dir: Path, lease_seconds: int) -> str | None:
    """What the run's status is made from, or None while that may still change.

    State and claim files are created, replaced and removed, never edited, so
    their directories' mtimes cover them; only the files directly in the run
    and state directories are appended to.
    """
    parts = [_code_stamp(), str(lease_seconds)]
    newest = 0
    try:
        for directory in (run_dir, run_dir / "state"):
            with os.scandir(directory) as entries:
                for entry in sorted(entries, key=lambda item: item.name):
                    if entry.name.startswith(STATUS_CACHE_NAME) or entry.name.startswith(f".{STATUS_CACHE_NAME}"):
                        continue
                    if entry.name.endswith((".done.json", ".fail.json")):
                        continue
                    stat = entry.stat()
                    newest = max(newest, stat.st_mtime_ns)
                    parts.append(f"{entry.name}:{stat.st_mtime_ns}:{stat.st_size}")
        stat = (run_dir / "state").stat()
    except OSError:
        return None
    newest = max(newest, stat.st_mtime_ns)
    parts.append(f"state:{stat.st_mtime_ns}")
    if time.time() - newest / 1e9 < SETTLED_SECONDS:
        return None
    return "\n".join(parts)


def load(run_dir: Path, stamp: str | None) -> tuple[dict[str, Any] | None, float]:
    """The kept entry and its age in seconds, or None if it no longer holds."""
    if stamp is None:
        return None, 0.0
    try:
        entry = json.loads((run_dir / STATUS_CACHE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, 0.0
    if not isinstance(entry, dict) or entry.get("schema") != STATUS_CACHE_SCHEMA or entry.get("stamp") != stamp:
        return None, 0.0
    payload = entry.get("payload")
    if not isinstance(payload, dict):
        return None, 0.0
    return payload, max(0.0, time.time() - float(entry.get("epoch") or 0.0))


def store(run_dir: Path, stamp: str | None, payload: dict[str, Any]) -> None:
    if stamp is None:
        return
    path = run_dir / STATUS_CACHE_NAME
    tmp = path.with_name(f"{STATUS_CACHE_NAME}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(
            {"schema": STATUS_CACHE_SCHEMA, "stamp": stamp, "epoch": time.time(), "payload": payload}, separators=(",", ":"),
        ), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
