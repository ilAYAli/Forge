"""Remove what Forge left on the workers' disks once nothing can use it.

Two kinds of directory grow on a worker:

* ``<cache>/worker-state/<run>``: a run's local logs, outputs, markers,
  checkpoints and locks.  Forge removes it when the run completes or is
  deleted with ``forge del``, but not when the worker was unreachable then,
  or when a run's directory was removed by hand.
* ``~/.cache/forge/task-inputs/<digest>`` (and ``pgn/<digest>``): the inputs
  staged for a labeling or conversion task.  A task's own LC0 bundle goes
  when the task ends; bundles that tasks share are never removed.

What may go, decided on the coordinator, which knows the runs:

* a run's worker-state, when the run is done (every task done: its results
  are on the coordinator).  A run that is running, queued, stopped, failed
  or empty may be resumed, and keeps it;
* a run's worker-state, when the coordinator has no such run and the
  directory has not changed for ``orphan_days`` (default 7), unless it is
  marked as another coordinator's;
* a task-input bundle, when only done runs name it, or when no run names it
  and it has not changed for ``orphan_days``.

The worker checks again before it removes anything: a directory whose lock
a live worker process holds is never removed, nor anything not named
exactly as above.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any



DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+=-]*$")
MANIFEST_DIGEST_RE = re.compile(rb"task-inputs/(?:pgn/)?([0-9a-f]{64})")
DEFAULT_ORPHAN_DAYS = 7.0
# A done run's own cleanup runs as it finishes; leave that to it.
DONE_GRACE_SECONDS = 3600.0
DAY = 86400.0

# Runs on the worker with `python3 -c`; argv[1] is a JSON request:
# {"cache": "<worker cache dir>", "remove": [[kind, name], ...] or null}.
# Without "remove" it lists; with it, it checks each entry again and removes it.
WORKER_SCRIPT = r'''
import fcntl, json, os, re, shutil, sys, time
from pathlib import Path
request = json.loads(sys.argv[1])
cache = Path(request["cache"]).expanduser()
roots = {
    "worker-state": cache / "worker-state",
    "task-input": Path("~/.cache/forge/task-inputs").expanduser(),
    "task-input-pgn": Path("~/.cache/forge/task-inputs/pgn").expanduser(),
}
digest = re.compile(r"^[0-9a-f]{64}$")
run_name = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+=-]*$")

def valid(kind, name):
    if kind == "worker-state":
        return bool(run_name.match(name))
    return kind in roots and bool(digest.match(name))

def changed(path):
    newest = 0.0
    for item in (path, path / "state", path / "logs", path / "outputs"):
        try:
            newest = max(newest, item.stat().st_mtime)
        except OSError:
            pass
    return newest

def in_use(path):
    for lock in (path / "locks").glob("*.lock"):
        try:
            with lock.open("a+") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            return True
    return False

def coordinator(path):
    try:
        return (path / "coordinator").read_text(encoding="utf-8").strip()
    except OSError:
        return None

def size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total

now = time.time()
if request.get("remove") is None:
    entries = []
    for kind, root in roots.items():
        try:
            children = sorted(root.iterdir())
        except OSError:
            continue
        for path in children:
            if path.is_symlink() or not path.is_dir() or not valid(kind, path.name):
                continue
            entries.append({
                "kind": kind,
                "name": path.name,
                "age_s": max(0.0, now - changed(path)),
                "in_use": kind == "worker-state" and in_use(path),
                "coordinator": coordinator(path) if kind == "worker-state" else None,
            })
    print(json.dumps({"entries": entries}))
else:
    results = []
    for kind, name in request["remove"]:
        path = roots.get(kind, Path("/nonexistent")) / name
        if not valid(kind, name) or path.is_symlink() or not path.is_dir():
            results.append({"kind": kind, "name": name, "removed": False, "reason": "not a prunable directory"})
            continue
        if kind == "worker-state" and in_use(path):
            results.append({"kind": kind, "name": name, "removed": False, "reason": "in use"})
            continue
        freed = size(path)
        try:
            shutil.rmtree(path)
            results.append({"kind": kind, "name": name, "removed": True, "bytes": freed})
        except OSError as exc:
            results.append({"kind": kind, "name": name, "removed": False, "reason": str(exc)})
    print(json.dumps({"results": results}))
'''


def coordinator_runs(*, lease_seconds: int) -> tuple[dict[str, str], set[str], set[str]]:
    """``({run: state}, digests of runs not done, digests of done runs)``."""
    from .status import load_run_summaries, run_state

    states: dict[str, str] = {}
    live_digests: set[str] = set()
    done_digests: set[str] = set()
    for summary in load_run_summaries(lease_seconds=lease_seconds, include_completed_progress=False):
        manifest_path = Path(str(summary["manifest"]))
        name = manifest_path.parent.name
        state = run_state(summary)
        states[name] = state
        try:
            text = manifest_path.read_bytes()
        except OSError:
            # Unreadable: keep whatever it may name.
            states[name] = "unreadable"
            continue
        digests = {match.decode() for match in MANIFEST_DIGEST_RE.findall(text)}
        (done_digests if state == "done" else live_digests).update(digests)
    return states, live_digests, done_digests


def plan_removals(
    entries: list[dict[str, Any]],
    *,
    run_states: dict[str, str],
    live_digests: set[str],
    done_digests: set[str],
    coordinator_names: set[str],
    orphan_days: float = DEFAULT_ORPHAN_DAYS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a worker's listing into ``(remove, keep)``, each entry with a reason."""
    remove: list[dict[str, Any]] = []
    keep: list[dict[str, Any]] = []
    orphan_seconds = orphan_days * DAY

    def decide(entry: dict[str, Any], removable: bool, reason: str) -> None:
        (remove if removable else keep).append({**entry, "reason": reason})

    for entry in entries:
        kind, name = str(entry.get("kind")), str(entry.get("name"))
        age = float(entry.get("age_s") or 0.0)
        if kind == "worker-state":
            if not RUN_NAME_RE.match(name):
                decide(entry, False, "not a run name")
            elif entry.get("in_use"):
                decide(entry, False, "a worker process uses it")
            elif name in run_states:
                state = run_states[name]
                if state == "done" and age >= DONE_GRACE_SECONDS:
                    decide(entry, True, "run is done")
                else:
                    decide(entry, False, f"run is {state}")
            elif entry.get("coordinator") and entry["coordinator"].split(".", 1)[0] not in coordinator_names:
                decide(entry, False, f"run of coordinator {entry['coordinator']}")
            elif age >= orphan_seconds:
                decide(entry, True, f"no such run, unchanged for {age / DAY:.0f} days")
            else:
                decide(entry, False, f"no such run, but changed {age / DAY:.1f} days ago")
        elif kind in {"task-input", "task-input-pgn"}:
            if not DIGEST_RE.match(name):
                decide(entry, False, "not a digest")
            elif name in live_digests:
                decide(entry, False, "a run that is not done uses it")
            elif name in done_digests and age >= DONE_GRACE_SECONDS:
                decide(entry, True, "only done runs used it")
            elif name not in done_digests and age >= orphan_seconds:
                decide(entry, True, f"no run uses it, unchanged for {age / DAY:.0f} days")
            else:
                decide(entry, False, f"changed {age / DAY:.1f} days ago")
        else:
            decide(entry, False, "unknown kind")
    return remove, keep


def worker_request(worker: dict[str, Any], request: dict[str, Any], *, timeout: float) -> dict[str, Any]:
    from .workers import run_worker_shell, worker_cache_dir, worker_python

    payload = {**request, "cache": worker_cache_dir(worker)}
    script = " ".join([
        shlex.quote(worker_python(worker)), "-c", shlex.quote(WORKER_SCRIPT), shlex.quote(json.dumps(payload)),
    ])
    result = run_worker_shell(worker, script, timeout=timeout)
    if result.returncode != 0:
        detail = (result.stderr.strip() or result.stdout.strip()).splitlines()
        raise RuntimeError(detail[-1] if detail else f"rc={result.returncode}")
    lines = result.stdout.strip().splitlines()
    return json.loads(lines[-1]) if lines else {}


def human_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def cmd_prune(args: argparse.Namespace) -> int:
    from .holds import skip_paused_workers
    from .workers import current_host_names, update_workers_from_arg

    workers, skipped = skip_paused_workers(
        update_workers_from_arg(args.workers, default_ok=True),
        include_paused=bool(getattr(args, "include_paused", False)),
    )
    for line in skipped:
        print(line, file=sys.stderr)
    states, live_digests, done_digests = coordinator_runs(lease_seconds=int(args.lease_seconds))
    names = {name.split(".", 1)[0] for name in current_host_names()}
    failed = 0
    report: dict[str, Any] = {}
    for worker in workers:
        host = str(worker["host"])
        try:
            listing = worker_request(worker, {"remove": None}, timeout=float(args.timeout_seconds))
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"{host}: FAILED {exc}", file=sys.stderr)
            failed += 1
            continue
        remove, keep = plan_removals(
            listing.get("entries") or [],
            run_states=states,
            live_digests=live_digests,
            done_digests=done_digests,
            coordinator_names=names,
            orphan_days=float(args.orphan_days),
        )
        entry: dict[str, Any] = {"remove": remove, "keep": keep}
        if args.yes and remove:
            try:
                done = worker_request(
                    worker, {"remove": [[item["kind"], item["name"]] for item in remove]},
                    timeout=float(args.timeout_seconds) + 2.0 * len(remove),
                )
            except (RuntimeError, ValueError, OSError) as exc:
                print(f"{host}: FAILED {exc}", file=sys.stderr)
                failed += 1
                continue
            entry["results"] = done.get("results") or []
        report[host] = entry
        if not args.json:
            print_worker_report(host, entry, applied=bool(args.yes))
    if args.json:
        print(json.dumps(report, sort_keys=True))
    elif not args.yes:
        print("nothing was removed; pass --yes to remove the directories listed")
    return 1 if failed else 0


def print_worker_report(host: str, entry: dict[str, Any], *, applied: bool) -> None:
    remove, keep = entry["remove"], entry["keep"]
    if applied:
        results = entry.get("results") or []
        removed = [item for item in results if item.get("removed")]
        freed = sum(int(item.get("bytes") or 0) for item in removed)
        print(f"{host}: removed {len(removed)} of {len(remove)}, freed {human_bytes(freed)}; kept {len(keep)}")
        for item in results:
            if not item.get("removed"):
                print(f"  not removed {item['kind']} {item['name']}: {item.get('reason')}")
        return
    print(f"{host}: would remove {len(remove)}, keep {len(keep)}")
    for item in remove:
        print(f"  remove {item['kind']} {item['name']}: {item['reason']}")
    reasons: dict[str, int] = {}
    for item in keep:
        key = re.sub(r"[0-9.]+ days", "N days", str(item["reason"]))
        reasons[key] = reasons.get(key, 0) + 1
    for reason, count in sorted(reasons.items()):
        print(f"  keep {count}: {reason}")
