"""Commands a paused host runs once its pause ends.

``forge sh --catch-up NAME`` runs a command on paused hosts too, with
``FORGE_HOST_LIMIT=0`` so it can do only what is cheap, and keeps it on the
coordinator.  When the host is no longer paused the command runs there again,
as a detached job (``forge jobs``).  A newer command with the same NAME
replaces the kept one, so a host builds the last engine it missed, not all.
"""

from __future__ import annotations

import contextlib
import fcntl
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

from .core import read_json, runs_dir, write_json
from .holds import active_holds, limit_is_pause

CATCH_UP_FILE = "catch-up.json"
CATCH_UP_SCHEMA = "forge.catch-up.v1"
RETRY_SECONDS = 600.0
LAUNCH_TIMEOUT_SECONDS = 30.0


def catch_up_path() -> Path:
    return runs_dir() / CATCH_UP_FILE


def waiting() -> dict[str, dict[str, dict[str, Any]]]:
    """``{host: {name: {worker, command, since_epoch}}}``."""
    try:
        hosts = read_json(catch_up_path()).get("hosts")
    except (AttributeError, OSError, ValueError, SystemExit):
        return {}
    return hosts if isinstance(hosts, dict) else {}


def _write(hosts: dict[str, dict[str, dict[str, Any]]]) -> None:
    write_json(catch_up_path(), {
        "schema": CATCH_UP_SCHEMA, "hosts": {host: named for host, named in hosts.items() if named},
    })


@contextlib.contextmanager
def _locked() -> Iterator[None]:
    path = catch_up_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def paused_hosts() -> set[str]:
    return {host for host, hold in active_holds().items() if limit_is_pause(hold.get("limit"))}


def add_paused_workers(selected: list[dict[str, Any]], fleet: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``selected`` plus the fleet's paused hosts, if it has every other host.

    A paused host is often left out of --workers because it is paused; it
    still has to catch up. A choice of only some hosts is left as it is.
    """
    paused = paused_hosts()
    chosen = {str(worker.get("host")) for worker in selected}
    others = {str(worker.get("host")) for worker in fleet} - paused
    if not others or not others <= chosen:
        return selected
    return selected + [
        worker for worker in fleet
        if str(worker.get("host")) in paused and str(worker.get("host")) not in chosen
    ]


def keep(name: str, workers: list[dict[str, Any]], command: str) -> list[str]:
    """Keep ``command`` for the paused hosts, drop older ones of that name; return the paused hosts."""
    kept = []
    with _locked():
        paused = paused_hosts()
        hosts = waiting()
        for worker in workers:
            host = str(worker.get("host"))
            if host in paused:
                hosts.setdefault(host, {})[name] = {
                    "worker": worker, "command": command, "since_epoch": time.time(),
                }
                kept.append(host)
            else:
                hosts.get(host, {}).pop(name, None)
        _write(hosts)
    return kept


def catch_up_script(named: dict[str, dict[str, Any]]) -> str:
    """All of a host's commands in one script, oldest first.

    One after the other: two builds would share a checkout.
    """
    lines = ["rc=0"]
    for name, entry in sorted(named.items(), key=lambda item: float(item[1].get("since_epoch") or 0.0)):
        lines.append(f"echo {shlex.quote('==> catch up: ' + name)}")
        lines.append(f"sh -c {shlex.quote(str(entry['command']))} || rc=1")
    return "\n".join([*lines, "exit $rc"])


def start_due() -> None:
    """Start what hosts that are no longer paused have waiting. Never raises."""
    if not waiting():
        return
    from .shell import start_detached_sh

    try:
        with _locked():
            paused = paused_hosts()
            hosts = waiting()
            for host, named in list(hosts.items()):
                tried = max((float(entry.get("tried_epoch") or 0.0) for entry in named.values()), default=0.0)
                if host in paused or not named or time.time() - tried < RETRY_SECONDS:
                    continue
                print(f"{host}: catching up: {', '.join(sorted(named))}", flush=True)
                worker = next(iter(named.values()))["worker"]
                if start_detached_sh([worker], catch_up_script(named), timeout=LAUNCH_TIMEOUT_SECONDS, jobs=1) == 0:
                    hosts.pop(host)
                else:
                    for entry in named.values():
                        entry["tried_epoch"] = time.time()
                _write(hosts)
    except (KeyError, OSError, RuntimeError, SystemExit, TypeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"catch up: {exc}", file=sys.stderr, flush=True)


def describe_waiting() -> dict[str, str]:
    """What each host has waiting, as ``{host: "catches up: a, b"}``."""
    return {host: f"catches up: {', '.join(sorted(named))}" for host, named in sorted(waiting().items()) if named}
