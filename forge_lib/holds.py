"""Temporary per-host capacity limits ("holds").

A host's capacity always comes from its detected hardware.  ``forge worker set
host:N`` without a run caps it for a while, for example while a lichess bot
plays on that host: ``forge worker set pwa-mbp:0 --reason lichess``.  The cap
is a hold kept on the coordinator; it applies to every active run at once and
to every run started while it lasts, and ends with ``forge worker set host:max``
or when its ``--for`` duration runs out.

A host can have several holds at once, one per owner: the reason given
(``lichess``, a training's name), ``manual`` when none is given, or
``run:<id>`` for a run that holds a host itself (speed timing).  The lowest
limit applies, and each owner sets and releases only its own hold, so a run
releasing its hold never puts back a host that lichess paused meanwhile.
Run holds always have a lease, renewed while the run lives.

A run that takes its hosts (a template with ``"take_hosts": true``, such as a
training pinned to one GPU host) holds each of them at 0 as ``run:<run>``.  Its
own hold does not limit the run itself: while Forge resolves hosts for a run
(inside :func:`resolving_for_run`), that run's holds are invisible.

A soft hold (``--soft``, used by a training that pauses its own host) is a
default: while the host has any other hold that is neither soft nor a run's,
the soft hold steps aside, so ``forge worker set pwa-hak:8`` lets Forge use 8
threads beside the training.  It applies again once that hold ends.
"""

from __future__ import annotations

import contextlib
import contextvars
import fcntl
import functools
import re
import socket
import time
from pathlib import Path
from typing import Any, Callable, Iterator

from .capacity import normalize_utilization, parse_utilization
from .core import read_json, run_dir_for_name, runs_dir, write_json

HOLDS_FILE = "holds.json"
HOLDS_SCHEMA = "forge.holds.v2"
MANUAL_OWNER = "manual"
RUN_OWNER_PREFIX = "run:"

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*$", re.IGNORECASE)
_DURATION_UNITS = {"": 60.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def holds_path() -> Path:
    return runs_dir() / HOLDS_FILE


def parse_duration(value: str) -> float:
    """``90m``, ``3h``, ``1d``, ``45s``; a bare number is minutes."""
    match = _DURATION_RE.match(str(value))
    if not match or float(match.group(1)) <= 0:
        raise SystemExit(f"invalid duration {value!r}; use for example 30m, 3h or 1d")
    return float(match.group(1)) * _DURATION_UNITS[match.group(2).lower()]


def owner_for(reason: str | None) -> str:
    return reason or MANUAL_OWNER


def is_run_owner(owner: str) -> bool:
    return owner.startswith(RUN_OWNER_PREFIX)


def run_owner(run_id: str) -> str:
    return f"{RUN_OWNER_PREFIX}{run_id}"


# The run whose hosts are being resolved: its own holds do not limit it.
_RESOLVING_RUN: contextvars.ContextVar[str | None] = contextvars.ContextVar("forge_resolving_run", default=None)


@contextlib.contextmanager
def resolving_for_run(run_name: str | None) -> Iterator[None]:
    """Hide ``run_name``'s own holds from every hold lookup inside the block."""
    token = _RESOLVING_RUN.set(run_name or None)
    try:
        yield
    finally:
        _RESOLVING_RUN.reset(token)


def _read() -> dict[str, dict[str, dict[str, Any]]]:
    """``{host: {owner: hold}}``; a v1 file's hold is owned by ``lichess`` or ``manual``."""
    path = holds_path()
    if not path.exists():
        return {}
    try:
        payload = read_json(path)
    except (OSError, ValueError, SystemExit):
        return {}
    holds = payload.get("holds") if isinstance(payload, dict) else None
    v1 = not isinstance(payload, dict) or payload.get("schema") != HOLDS_SCHEMA
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for host, entry in (holds or {}).items():
        if not isinstance(entry, dict):
            continue
        if v1:
            owned = {"lichess" if entry.get("reason") == "lichess" else MANUAL_OWNER: entry}
        else:
            owned = {str(owner): hold for owner, hold in entry.items() if isinstance(hold, dict)}
        if owned:
            result[str(host)] = owned
    return result


def _write(holds: dict[str, dict[str, dict[str, Any]]]) -> None:
    path = holds_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"schema": HOLDS_SCHEMA, "holds": {host: owned for host, owned in holds.items() if owned}})


def _limit_rank(limit: Any, threads: int | None) -> float:
    """Share of the host a limit leaves; lower is stricter.

    A thread budget on a host of unknown size ranks below any nonzero share,
    so a mixed pair resolves to the stricter guess.
    """
    try:
        kind, amount = parse_utilization(limit)
    except SystemExit:
        return 1.0
    if amount <= 0:
        return 0.0
    if kind == "percent":
        return amount / 100.0
    return amount / threads if threads else 1e-6 * amount


def _host_threads(host: str) -> int | None:
    try:
        from .capacity import read_cached_hardware

        hardware = read_cached_hardware(host, max_age=None) or {}
        return int(hardware.get("threads") or 0) or None
    except (SystemExit, ValueError, TypeError, OSError):
        return None


def set_aside_owners(owned: dict[str, dict[str, Any]]) -> set[str]:
    """Owners of soft holds that step aside for a person's or a reason's hold on the same host."""
    if not any(not hold.get("soft") and not is_run_owner(owner) for owner, hold in owned.items()):
        return set()
    return {owner for owner, hold in owned.items() if hold.get("soft")}


def lowest_hold(host: str, owned: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """The hold that limits ``host`` most, with its ``owner`` added; soft holds set aside do not count."""
    aside = set_aside_owners(owned)
    owned = {owner: hold for owner, hold in owned.items() if owner not in aside}
    if not owned:
        return None
    threads = _host_threads(host) if len(owned) > 1 else None
    owner, hold = min(owned.items(), key=lambda item: (_limit_rank(item[1].get("limit"), threads), item[0]))
    return {**hold, "owner": owner}


def _serialized(function: Callable[..., Any]) -> Callable[..., Any]:
    """Run a read-modify-write of holds.json under a file lock.

    A speed run renews its lease every minute while lichess or a person runs
    worker set; without the lock one write could drop the other's hold.
    """
    @functools.wraps(function)
    def locked(*args: Any, **kwargs: Any) -> Any:
        path = holds_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path.with_name(path.name + ".lock"), "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                return function(*args, **kwargs)
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    return locked


def _expired(hold: dict[str, Any], now: float) -> bool:
    until = hold.get("until_epoch")
    return until is not None and float(until) <= now


def active_owned_holds(now: float | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    """``{host: {owner: hold}}`` in force now (expired ones are left for :func:`expire_holds`)."""
    now = time.time() if now is None else now
    try:
        holds = _read()
    except SystemExit:
        return {}
    resolving = _RESOLVING_RUN.get()
    own = run_owner(resolving) if resolving else None
    result = {}
    for host, owned in holds.items():
        live = {owner: hold for owner, hold in owned.items() if not _expired(hold, now) and owner != own}
        if live:
            result[host] = live
    return result


def run_held_hosts(run_name: str, now: float | None = None) -> list[str]:
    """The hosts ``run_name`` holds itself (a run that takes its hosts)."""
    now = time.time() if now is None else now
    owner = run_owner(run_name)
    return sorted(host for host, owned in _read().items() if owner in owned and not _expired(owned[owner], now))


TRAINING_KINDS = ("train", "distributed-train")


def _is_training_run(run_name: str) -> bool:
    try:
        kind = read_json(run_dir_for_name(run_name) / "manifest.json").get("kind")
    except (OSError, ValueError, SystemExit, AttributeError):
        return run_name.startswith("train-")
    return str(kind or "").lower() in TRAINING_KINDS


def training_hosts(now: float | None = None) -> dict[str, str]:
    """``{host: run}`` for each host a running training has taken."""
    result: dict[str, str] = {}
    for host, owned in sorted(active_owned_holds(now).items()):
        for owner in sorted(owned):
            if is_run_owner(owner) and _is_training_run(owner[len(RUN_OWNER_PREFIX):]):
                result.setdefault(host, owner[len(RUN_OWNER_PREFIX):])
    return result


def active_holds(now: float | None = None) -> dict[str, dict[str, Any]]:
    """Each held host's lowest hold in force now, with its ``owner``."""
    result = {}
    for host, owned in active_owned_holds(now).items():
        hold = lowest_hold(host, owned)
        if hold is not None:
            result[host] = hold
    return result


def host_hold_limit(host: str) -> str | None:
    hold = lowest_hold(host, active_owned_holds().get(host, {}))
    return str(hold["limit"]) if hold else None


def limit_rank(limit: Any) -> float:
    return _limit_rank(limit, None)


def limit_is_pause(limit: Any) -> bool:
    return _limit_rank(limit, None) <= 0


def skip_paused_workers(
    workers: list[dict[str, Any]], *, include_paused: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """The workers a command may use, and a line for each paused host left out."""
    holds = {} if include_paused else active_holds()
    kept: list[dict[str, Any]] = []
    skipped: list[str] = []
    for worker in workers:
        host = str(worker.get("host") or "")
        hold = holds.get(host)
        if hold is None or not limit_is_pause(hold.get("limit")):
            kept.append(worker)
            continue
        reason = str(hold.get("reason") or hold.get("owner") or "")
        line = f"skipped {host}: paused" + (f" ({reason})" if reason else "")
        if line not in skipped:
            skipped.append(line)
    return kept, skipped


@_serialized
def set_hold(
    host: str, limit: str, *, reason: str | None, seconds: float | None, by: str | None = None,
    owner: str | None = None, soft: bool = False,
) -> dict[str, Any]:
    """Add or replace ``owner``'s hold on ``host``; other owners' holds stay."""
    owner = owner or owner_for(reason)
    if is_run_owner(owner) and seconds is None:
        raise SystemExit(f"{host}: a run's hold needs a lease")
    now = time.time()
    hold: dict[str, Any] = {
        "limit": normalize_utilization(limit, label=host),
        "reason": reason or "",
        "since_epoch": now,
        "by": by or socket.gethostname(),
    }
    if seconds is not None:
        hold["until_epoch"] = now + seconds
    if soft:
        hold["soft"] = True
    holds = _read()
    holds.setdefault(host, {})[owner] = hold
    _write(holds)
    return {**hold, "owner": owner}


@_serialized
def renew_hold(host: str, owner: str, seconds: float) -> bool:
    """Extend ``owner``'s lease on ``host``; False if that hold is gone."""
    holds = _read()
    hold = holds.get(host, {}).get(owner)
    if hold is None:
        return False
    hold["until_epoch"] = time.time() + seconds
    _write(holds)
    return True


@_serialized
def clear_hold(host: str, owner: str | None = None, *, include_runs: bool = False) -> dict[str, dict[str, Any]] | None:
    """Remove ``owner``'s hold on ``host``; return the removed holds by owner.

    Without an owner, remove every hold except runs' (a run's hold ends with
    the run or its lease), or all of them with ``include_runs``.
    """
    holds = _read()
    owned = holds.get(host, {})
    if owner is not None:
        removed = {owner: owned[owner]} if owner in owned else {}
    else:
        removed = {name: hold for name, hold in owned.items() if include_runs or not is_run_owner(name)}
    if not removed:
        return None
    for name in removed:
        owned.pop(name)
    _write(holds)
    return removed


def _run_finished(run_id: str) -> bool:
    from .speed import is_speed_run, speed_run_holding
    from .status import run_dir_has_terminal_completion

    if is_speed_run(run_id):
        return not speed_run_holding(run_id)

    run_dir = runs_dir() / run_id
    return not run_dir.is_dir() or run_dir_has_terminal_completion(run_dir)


@_serialized
def expire_holds(now: float | None = None, run_finished: Callable[[str], bool] | None = None) -> list[str]:
    """Remove holds whose lease is up and runs' holds whose run is gone or done; return their hosts."""
    now = time.time() if now is None else now
    run_finished = run_finished or _run_finished
    holds = _read()
    expired: list[str] = []
    for host, owned in holds.items():
        gone = [
            owner for owner, hold in owned.items()
            if _expired(hold, now) or (is_run_owner(owner) and run_finished(owner[len(RUN_OWNER_PREFIX):]))
        ]
        for owner in gone:
            owned.pop(owner)
        if gone:
            expired.append(host)
    if expired:
        _write(holds)
    return expired


def describe_hold(host: str, hold: dict[str, Any], now: float | None = None) -> str:
    now = time.time() if now is None else now
    text = f"{host} max {hold.get('limit')}"
    if hold.get("reason"):
        text += f" ({hold['reason']})"
    owner = str(hold.get("owner") or "")
    if owner and owner not in {str(hold.get("reason") or ""), MANUAL_OWNER}:
        text += f" [{owner}]"
    if hold.get("soft"):
        text += " soft"
    since = hold.get("since_epoch")
    if since is not None:
        text += f" since {time.strftime('%H:%M', time.localtime(float(since)))}"
    if hold.get("by"):
        text += f" by {hold['by']}"
    until = hold.get("until_epoch")
    if until is not None:
        minutes = max(0, int((float(until) - now) // 60))
        text += f", ends in {minutes // 60}h{minutes % 60:02d}m"
    return text


def _limit_text(limit: Any) -> str:
    # "off" read as "no limit"; say what the hosts actually do.
    text = str(limit)
    if text in {"0", "0%"}:
        return "paused"
    if text.isdigit():
        return f"limited to {text} thread{'s' if text != '1' else ''}"
    return f"limited to {text}"


def hold_groups(
    holds: dict[str, dict[str, Any]], now: float | None = None, *, then: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Hosts with the same limit, reason, origin and end, as one record each.

    Takes ``{host: hold}`` or, to list every owner's hold, ``{host: {owner: hold}}``.
    ``then`` says what a host does when its pause ends.  The record keeps the
    parts apart (limit, reason, owner, times) so the web page can lay them out.
    """
    now = time.time() if now is None else now
    entries: list[tuple[str, dict[str, Any]]] = []
    for host, value in sorted(holds.items()):
        if "limit" in value:
            entries.append((host, value))
        else:
            aside = set_aside_owners(value)
            entries.extend((host, {**hold, "owner": owner, "set_aside": owner in aside})
                           for owner, hold in sorted(value.items()))
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for host, hold in entries:
        since = hold.get("since_epoch")
        until = hold.get("until_epoch")
        owner = str(hold.get("owner") or "")
        reason = str(hold.get("reason") or "")
        shown_owner = owner if owner and owner not in {reason, MANUAL_OWNER} else ""
        pause = limit_is_pause(hold.get("limit"))
        after = (then or {}).get(host, "") if pause and not hold.get("set_aside") else ""
        key = (
            str(hold.get("limit")),
            reason,
            shown_owner,
            bool(hold.get("set_aside")),
            bool(hold.get("soft")) and not hold.get("set_aside"),
            str(hold.get("by") or ""),
            None if since is None else time.strftime("%H:%M", time.localtime(float(since))),
            None if until is None else max(0, int((float(until) - now) // 60)),
            after,
        )
        group = groups.get(key)
        if group is None:
            group = groups[key] = {
                "hosts": [],
                "limit": str(hold.get("limit")),
                "limit_text": _limit_text(hold.get("limit")),
                "paused": pause,
                "reason": reason,
                "owner": shown_owner,
                "set_aside": key[3],
                "soft": key[4],
                "by": key[5],
                "since": key[6],
                "since_epoch": None if since is None else float(since),
                "until_epoch": None if until is None else float(until),
                "minutes": key[7],
                "then": after,
            }
        group["hosts"].append(host)
    return list(groups.values())


def describe_hold_group(group: dict[str, Any]) -> str:
    reason = group["reason"]
    if group["owner"]:
        reason = f"{reason} [{group['owner']}]" if reason else group["owner"]
    if group["set_aside"]:
        reason = f"{reason}, set aside for the host's other limit" if reason else "set aside for the host's other limit"
    elif group["soft"]:
        reason = f"{reason}, soft" if reason else "soft"
    details = [reason] if reason else []
    origin = " ".join(part for part in (
        f"since {group['since']}" if group["since"] is not None else "",
        f"by {group['by']}" if group["by"] else "",
    ) if part)
    if origin:
        details.append(origin)
    minutes = group["minutes"]
    if minutes is not None:
        details.append(f"ends in {minutes // 60}h{minutes % 60:02d}m")
    if group["then"]:
        details.append(f"then {group['then']}")
    text = f"{group['limit_text']}: {', '.join(group['hosts'])}"
    if details:
        text += f" \u2014 {', '.join(details)}"
    return text


def describe_holds(
    holds: dict[str, dict[str, Any]], now: float | None = None, *, then: dict[str, str] | None = None,
) -> list[str]:
    """One line per group of hosts with the same limit, reason, origin and end.

    Several hosts are often limited together (``worker set a,b,c:0``); listing
    each with its own copy of the reason and time is unreadable.
    """
    return [describe_hold_group(group) for group in hold_groups(holds, now, then=then)]
