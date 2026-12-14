"""``forge speed``: time two engine builds on chosen hosts.

Each host is timed on its own and in parallel with the others:

1. wait until the host is free: no hold from anyone else (lichess, a manual
   pause, a training), no Forge task of its own left, load below its limit;
2. hold it at 0 with a hold this run owns (``run:<name>``), leased and renewed;
3. check that both builds search the same number of nodes in ``bench``;
4. time alternating rounds of ``bench_avg.py ENGINE --nodes N RUNS``, pinned to
   one core with taskset on Linux;
5. release only this run's hold, also on failure and cancel.

The run lives in ``runs/_speed/<name>/`` on the coordinator: ``speed.json``
holds the state that ``forge status`` and the web UI read, ``logs/`` the raw
bench output, and ``bench_avg.py`` the copy of the script that was shipped.
"""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .core import expand_path, read_json, runs_dir, script_path, write_json
from .engine_names import hash_name, with_versions

SPEED_DIR_NAME = "_speed"
STATE_NAME = "speed.json"
STATE_SCHEMA = "forge.speed.v1"
DEFAULT_HOSTS = ("pwa-wrk", "pwa-hak", "pwa-llm")
DEFAULT_BENCH_SCRIPT = "~/code/chess/enyo/scripts/bench_avg.py"
ENGINE_DIR = "~/assets/engines"
REMOTE_DIR = "~/.cache/forge/speed"

LEASE_SECONDS = 900.0
POLL_SECONDS = 30.0
MACOS_RUNS_MULTIPLIER = 2

DEAD_BAND = 0.1        # a round within ±0.1% is compatible with either sign
FAIL_BELOW = -0.3      # a host whose mean gain is below this fails the run
ELO_PER_PERCENT = 0.75  # rule of thumb, not measured
ELO_HOST = "pwa-llm"

FINISHED_HOST_STATES = {"done", "skipped", "failed", "error", "cancelled"}
FINISHED_RUN_STATES = {"done", "failed", "cancelled"}


# --------------------------------------------------------------------------
# Paths and state

def speed_root() -> Path:
    return runs_dir() / SPEED_DIR_NAME


def speed_run_dir(name: str) -> Path:
    if not name or "/" in name or name.startswith("."):
        raise SystemExit(f"invalid speed run name: {name!r}")
    return speed_root() / name


def hold_owner_for(name: str) -> str:
    return f"run:{name}"


def load_state(run_dir: Path) -> dict[str, Any]:
    return read_json(run_dir / STATE_NAME)


def speed_run_names() -> list[str]:
    root = speed_root()
    if not root.is_dir():
        return []
    return sorted(path.name for path in root.iterdir() if (path / STATE_NAME).is_file())


def process_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


DRIVER_PID_NAME = "driver.pid"
DRIVER_LOG_NAME = "driver.log"
DRIVER_START_GRACE_SECONDS = 120.0


def driver_alive(state: dict[str, Any], run_dir: Path | None = None) -> bool:
    """Whether the run's driver process still exists, as far as this host can tell."""
    driver = dict(state.get("driver") or {})
    if not driver.get("pid") and run_dir is not None:
        # Written by forge speed as it starts the driver, before the driver writes its own state.
        try:
            driver = {"pid": int((run_dir / DRIVER_PID_NAME).read_text().split()[0]), "host": socket.gethostname()}
        except (OSError, ValueError, IndexError):
            pass
    if not driver.get("pid"):
        created = float(state.get("created_epoch") or 0)
        return time.time() - created < DRIVER_START_GRACE_SECONDS
    if driver.get("host") and driver.get("host") != socket.gethostname():
        return True  # another machine's process; its lease covers a crash
    return process_alive(driver.get("pid"))


def checked_state(run_dir: Path) -> dict[str, Any]:
    """The run's state; an unfinished run whose driver is gone is marked failed (and saved so)."""
    state = load_state(run_dir)
    if state.get("status") in FINISHED_RUN_STATES or driver_alive(state, run_dir):
        return state
    state["status"] = "failed"
    state["error"] = f"its driver exited; see {run_dir / DRIVER_LOG_NAME}"
    state["finished_epoch"] = time.time()
    for host in (state.get("hosts") or {}).values():
        if host.get("state") not in FINISHED_HOST_STATES:
            host["state"] = "error"
            host["detail"] = "driver exited"
    state["verdict"] = run_verdict(state.get("hosts") or {})
    write_json(run_dir / STATE_NAME, state)
    return state


def is_speed_run(name: str) -> bool:
    return bool(name) and "/" not in name and (speed_root() / name / STATE_NAME).is_file()


def speed_run_holding(name: str) -> bool:
    """Whether a speed run may still hold hosts: it exists, is unfinished and its driver lives."""
    path = speed_root() / name / STATE_NAME
    if not path.is_file():
        return False
    try:
        state = read_json(path)
    except (OSError, ValueError, SystemExit):
        return True  # half-written; keep the hold, the lease ends it anyway
    if state.get("status") in FINISHED_RUN_STATES:
        return False
    return driver_alive(state, speed_root() / name)


def engine_path(name: str) -> str:
    """``enyo_<hash>`` is a deployed engine in ~/assets/engines; a path is used as is."""
    if "/" in name:
        return name
    return f"{ENGINE_DIR}/{name}"


def remote_path(path: str) -> str:
    """Quote a path for a remote shell, keeping a leading ~ expandable."""
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


# --------------------------------------------------------------------------
# Measurements and verdict (pure)

def parse_bench_avg_times(text: str) -> list[float]:
    """The per-run seconds of bench_avg.py output (``run  1: 1.234 sec ...``)."""
    times = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0] == "run" and parts[1].rstrip(":").isdigit() and parts[3] == "sec":
            try:
                times.append(float(parts[2]))
            except ValueError:
                continue
    return times


def parse_bench_nodes(text: str) -> int | None:
    for line in text.splitlines():
        if line.startswith("Nodes searched:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                return None
    return None


def time_summary(times: list[float]) -> dict[str, Any]:
    return {"times": times, "mean": statistics.mean(times), "median": statistics.median(times)}


def round_gain(ref: dict[str, Any], cand: dict[str, Any]) -> float:
    """Candidate speed gain in % from mean times: ref/cand - 1."""
    return (float(ref["mean"]) / float(cand["mean"]) - 1.0) * 100.0


def round_order(index: int) -> tuple[str, str]:
    """Rounds alternate which build runs first: ref, cand / cand, ref / ..."""
    return ("ref", "cand") if index % 2 == 0 else ("cand", "ref")


def gains_consistent(gains: list[float], dead_band: float = DEAD_BAND) -> bool:
    """False if one round is clearly faster and another clearly slower."""
    return not (any(gain > dead_band for gain in gains) and any(gain < -dead_band for gain in gains))


def counted_rounds(host: dict[str, Any]) -> list[dict[str, Any]]:
    """The rounds a host is judged on: the re-run's if there was one, else the first set's."""
    rounds = [r for r in host.get("rounds") or [] if r.get("gain") is not None]
    if not rounds:
        return []
    last_set = max(int(r.get("set", 0)) for r in rounds)
    return [r for r in rounds if int(r.get("set", 0)) == last_set]


def host_mean_gain(host: dict[str, Any]) -> float | None:
    gains = [float(r["gain"]) for r in counted_rounds(host)]
    return statistics.mean(gains) if gains else None


def host_consistent(host: dict[str, Any]) -> bool:
    return gains_consistent([float(r["gain"]) for r in counted_rounds(host)])


def estimated_elo(gain: float) -> float:
    return gain * ELO_PER_PERCENT


def run_verdict(hosts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """fail, then inconsistent, then no gain, then pass; skipped and broken hosts do not count.

    An unpinned host (macOS) is advisory while a pinned host was timed: its
    result is shown with a warning but does not decide the verdict.
    """
    done = {name: host for name, host in hosts.items() if host.get("state") == "done"}
    pinned = {name: host for name, host in done.items() if not host_advisory(host)}
    timed = pinned or done
    warnings = [
        f"{name} (unpinned) {'inconsistent' if not host_consistent(host) else f'{host_mean_gain(host):+.2f}%'}, not counted"
        for name, host in sorted(done.items()) if name not in timed
    ]
    verdict = _verdict(hosts, timed)
    if warnings:
        verdict["warnings"] = warnings
        verdict["detail"] += "; " + "; ".join(warnings)
    return verdict


def host_advisory(host: dict[str, Any]) -> bool:
    """Timed without pinning (macOS has no taskset): noisier than the pinned hosts."""
    return host.get("pinned") is None and bool(host.get("platform"))


def _verdict(hosts: dict[str, dict[str, Any]], timed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    mismatched = sorted(name for name, host in hosts.items() if host.get("failure") == "node mismatch")
    if mismatched:
        return {"verdict": "fail", "detail": f"node count differs on {', '.join(mismatched)}"}
    if not timed:
        return {"verdict": None, "detail": "no host was timed"}
    means = {name: host_mean_gain(host) for name, host in timed.items()}
    slow = sorted(name for name, mean in means.items() if mean is not None and mean < FAIL_BELOW)
    if slow:
        text = ", ".join(f"{name} {means[name]:+.2f}%" for name in slow)
        return {"verdict": "fail", "detail": f"slower than {FAIL_BELOW:.1f}%: {text}"}
    noisy = sorted(name for name, host in timed.items() if not host_consistent(host))
    if noisy:
        return {"verdict": "inconsistent", "detail": f"rounds disagree in sign on {', '.join(noisy)}"}
    overall = statistics.mean(mean for mean in means.values() if mean is not None)
    if overall <= 0:
        return {"verdict": "no gain", "detail": f"mean {overall:+.2f}% over {len(timed)} host(s)"}
    return {"verdict": "pass", "detail": f"mean {overall:+.2f}% over {len(timed)} host(s)"}


# --------------------------------------------------------------------------
# Graph and report

def speed_gain_graph(state: dict[str, Any]) -> dict[str, Any]:
    """One series per host: x = round number, y = gain in %."""
    series = []
    for name in state.get("host_order") or sorted(state.get("hosts") or {}):
        host = (state.get("hosts") or {}).get(name) or {}
        points = [
            {"x": int(r["index"]) + 1, "y": round(float(r["gain"]), 4)}
            for r in host.get("rounds") or []
            if r.get("gain") is not None
        ]
        mean = host_mean_gain(host)
        done, planned = host_progress(host, int(state.get("rounds") or 0))
        series.append({
            "name": name,
            "points": points,
            "state": host.get("state"),
            "progress": [done, planned],
            "eta_epoch": host_eta(host, int(state.get("rounds") or 0), time.time()),
            "label": host_label(name, host),
            "mean": None if mean is None else round(mean, 4),
            "elo": None if mean is None or name != ELO_HOST else round(estimated_elo(mean), 2),
        })
    rounds = int(state.get("rounds") or 0)
    return {
        "kind": "speed",
        "title": "speed gain, %",
        "x_unit": "round",
        "x_total": max([rounds] + [p["x"] for s in series for p in s["points"]]),
        "series": series,
        "lines": [{"y": 0.0, "style": "solid"}, {"y": FAIL_BELOW, "style": "dashed"}],
        "band": [-DEAD_BAND, DEAD_BAND],
    }


def host_progress(host: dict[str, Any], rounds: int) -> tuple[int, int]:
    """Rounds timed and rounds planned (a re-run plans as many again)."""
    done = len([r for r in host.get("rounds") or [] if r.get("gain") is not None])
    planned = rounds * (2 if host.get("rerun") else 1)
    return done, max(planned, done)


def host_eta(host: dict[str, Any], rounds: int, now: float) -> float | None:
    """When a host should be done: its remaining rounds at its mean round time; None while unknown."""
    state = host.get("state") or "pending"
    if state in FINISHED_HOST_STATES:
        return now
    timed = [r for r in host.get("rounds") or [] if r.get("seconds")]
    if state != "timing" or not timed:
        return None
    done, planned = host_progress(host, rounds)
    per_round = statistics.mean(float(r["seconds"]) for r in timed)
    started = float(host.get("round_started_epoch") or now)
    return max(now, started + per_round) + per_round * max(0, planned - done - 1)


def host_label(name: str, host: dict[str, Any]) -> str:
    """The legend text: mean and verdict, or what the host is doing."""
    state = host.get("state") or "pending"
    mean = host_mean_gain(host)
    if state == "done" and mean is not None:
        text = f"{mean:+.2f}% " + ("ok" if host_consistent(host) else "inconsistent")
        if name == ELO_HOST:
            text += f", est. Elo {estimated_elo(mean):+.1f}"
        return text
    if state in {"waiting", "timing"}:
        detail = host.get("detail") or state
        return f"{mean:+.2f}% so far, {detail}" if mean is not None else str(detail)
    if state == "skipped":
        return "skipped: busy"
    return f"{state}: {host.get('detail')}" if host.get("detail") else str(state)


def format_report(state: dict[str, Any]) -> str:
    lines = [
        f"speed {state.get('name')}: {with_versions(str(state.get('reference')))} (ref)"
        f" vs {with_versions(str(state.get('candidate')))} (cand)",
        f"  {state.get('nodes')} nodes, {state.get('runs')} runs x {state.get('rounds')} rounds"
        + (f", {state.get('subject')}" if state.get("subject") else ""),
        f"  status: {state.get('status')}" + (f" ({state['error']})" if state.get("error") else ""),
    ]
    hosts = state.get("hosts") or {}
    for name in state.get("host_order") or sorted(hosts):
        host = hosts.get(name) or {}
        pin = host.get("pinned")
        where = f"core {pin}" if pin is not None else ("unpinned" if host.get("platform") else "")
        head = f"  {name}: {host_label(name, host)}"
        if where:
            head += f" [{where}" + (f", {host.get('runs')} runs" if host.get("runs") else "") + "]"
        if host.get("rerun"):
            head += " (re-run)"
        lines.append(head)
        for r in host.get("rounds") or []:
            if r.get("gain") is None:
                continue
            tag = " re-run" if int(r.get("set", 0)) else ""
            lines.append(
                f"    round {int(r['index']) + 1}{tag}: ref {r['ref']['mean']:.6f}/{r['ref']['median']:.6f}"
                f"  cand {r['cand']['mean']:.6f}/{r['cand']['median']:.6f}  gain {float(r['gain']):+.2f}%"
                + (f"  load {float(r['load']):.2f}" if r.get("load") is not None else "")
            )
    verdict = state.get("verdict") or run_verdict(hosts)
    if verdict.get("verdict"):
        lines.append(f"  verdict: {verdict['verdict']} ({verdict.get('detail')})")
    elif state.get("status") in FINISHED_RUN_STATES:
        lines.append(f"  verdict: none ({verdict.get('detail')})")
    lines.append(f"  Elo: {ELO_HOST} only, gain% x {ELO_PER_PERCENT} (rule of thumb, not measured)")
    return "\n".join(lines)


def speed_status_payloads(max_age_seconds: float = 86400.0) -> list[dict[str, Any]]:
    """Speed runs for forge status --json and the web UI: unfinished ones and those finished recently."""
    payloads = []
    now = time.time()
    for name in speed_run_names():
        try:
            state = checked_state(speed_root() / name)
        except (OSError, ValueError, SystemExit):
            continue
        finished = float(state.get("finished_epoch") or 0)
        if state.get("status") in FINISHED_RUN_STATES and now - finished > max_age_seconds:
            continue
        if state.get("hidden"):
            continue
        graph = speed_gain_graph(state)
        payloads.append({
            "name": name,
            "status": state.get("status"),
            "reference": with_versions(str(state.get("reference") or "")),
            "candidate": with_versions(str(state.get("candidate") or "")),
            "subject": state.get("subject"),
            "created_epoch": state.get("created_epoch"),
            "finished_epoch": state.get("finished_epoch"),
            "verdict": state.get("verdict") or run_verdict(state.get("hosts") or {}),
            "error": state.get("error"),
            "graph": graph,
            "eta_epoch": run_eta(state, graph),
            "commands": speed_commands(state),
            "report": format_report(state),
        })
    running = [payload for payload in payloads if payload["status"] not in FINISHED_RUN_STATES]
    if running or not payloads:
        return running
    return [max(payloads, key=lambda payload: float(payload.get("created_epoch") or 0))]


def speed_commands(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The command that starts this run again, and the timing command each host runs."""
    words = [
        "forge", "speed", "--reference", str(state.get("reference")), "--candidate", str(state.get("candidate")),
        "--hosts", ",".join(state.get("host_order") or []), "--nodes", str(state.get("nodes")),
        "--runs", str(state.get("runs")), "--rounds", str(state.get("rounds")),
    ]
    if state.get("subject"):
        words += ["--subject", str(state["subject"])]
    timing = (
        f"[taskset -c CORE] python3 {REMOTE_DIR}/{state.get('name')}/bench_avg.py "
        f"{engine_path(str(state.get('reference')))} --nodes {state.get('nodes')} RUNS"
    )
    return [
        {"label": "run", "command": shlex.join(words)},
        {"label": "timing (per build, per round)", "command": timing},
    ]


def run_eta(state: dict[str, Any], graph: dict[str, Any]) -> float | None:
    """The latest host ETA; None while any unfinished host has none (waiting for its turn)."""
    if state.get("status") in FINISHED_RUN_STATES:
        return None
    etas = [series.get("eta_epoch") for series in graph.get("series") or []]
    if not etas or any(eta is None for eta in etas):
        return None
    return max(float(eta) for eta in etas)


def speed_status_lines() -> list[str]:
    """forge status text: one block per unfinished speed run."""
    lines = []
    for payload in speed_status_payloads(max_age_seconds=0):
        if payload["status"] in FINISHED_RUN_STATES:
            continue
        lines.append(f"speed {payload['name']}: {payload['reference']} vs {payload['candidate']}")
        for series in payload["graph"]["series"]:
            lines.append(f"  {series['name']}: {series['label']}")
    return lines


# --------------------------------------------------------------------------
# Hosts

def worker_record(host: str) -> dict[str, Any]:
    """The host's entry in workers.json (for ssh, python, speed_core ...)."""
    from .workers import default_workers_path, worker_host, worker_records_from_payload

    path = default_workers_path()
    payload = read_json(path)
    for record in worker_records_from_payload(payload, label=str(path), allow_empty=True):
        if worker_host(record) == host:
            record = dict(record)
            # The parsed record keeps only the keys Forge's workers know; take
            # speed_core, speed_load_max and speed_runs_multiplier from the file.
            for item in payload.get("workers") or []:
                if isinstance(item, dict) and str(item.get("host") or "").strip() == host:
                    record.update({key: value for key, value in item.items() if key.startswith("speed_")})
            return record
    raise SystemExit(f"speed: {host} is not in {path}")


class HostShell:
    """Runs commands on one host (ssh, or locally on the coordinator's own host)."""

    def __init__(self, record: dict[str, Any]) -> None:
        self.record = record

    def __call__(self, script: str, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
        from .workers import run_worker_shell

        try:
            return run_worker_shell(self.record, script, timeout=timeout, retries=1)
        except (OSError, subprocess.SubprocessError) as exc:
            return subprocess.CompletedProcess(["sh"], 255, stdout="", stderr=str(exc))


def forge_tasks_on(host: str) -> int:
    """Forge worker processes busy with a task on a host, in any live run."""
    from .status import load_live_run_summaries

    busy = 0
    for summary in load_live_run_summaries(lease_seconds=600):
        for process in summary.get("worker_processes") or []:
            if isinstance(process, dict) and process.get("worker") == host and process.get("active"):
                busy += 1
    return busy


def apply_hold(host: str) -> None:
    """Make the active run follow the host's holds now (drains; never kills a task)."""
    from .catch_up import start_due
    from .workers import apply_hold_to_active_run

    start_due()
    try:
        apply_hold_to_active_run(host, force=False, lease_seconds=600, label="speed", add_missing=True)
    except SystemExit:
        pass


def check_host(shell: Callable[..., subprocess.CompletedProcess[str]], builds: list[str]) -> str:
    """The host's platform (uname -s); HostFailed if it does not answer or lacks a build or python3."""
    script = (
        "for f in " + " ".join(remote_path(engine_path(build)) for build in builds) + "; do "
        "[ -x \"$f\" ] || echo \"missing: $f\"; done; "
        "command -v python3 >/dev/null || echo 'missing: python3'; "
        "uname -s"
    )
    result = shell(script, timeout=120)
    if result.returncode != 0:
        raise HostFailed("error", (result.stderr or result.stdout or "not responding").strip()[:200])
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    missing = [line.removeprefix("missing: ") for line in lines if line.startswith("missing: ")]
    if missing:
        raise HostFailed("error", "missing " + ", ".join(missing), failure="missing")
    return lines[-1] if lines else ""


def preflight(
    hosts: list[str],
    builds: list[str],
    shell_for: Callable[[str], Callable[..., subprocess.CompletedProcess[str]]] | None = None,
) -> None:
    """Check every host before a run is created; SystemExit listing what is missing where."""
    shell_for = shell_for or (lambda host: HostShell(worker_record(host)))
    problems: dict[str, str] = {}

    def check(host: str) -> None:
        try:
            check_host(shell_for(host), builds)
        except HostFailed as exc:
            problems[host] = exc.detail
        except SystemExit as exc:
            problems[host] = str(exc)

    threads = [threading.Thread(target=check, args=(host,)) for host in hosts]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if problems:
        lines = [f"  {host}: {problems[host]}" for host in hosts if host in problems]
        raise SystemExit("speed: not started; fix these first:\n" + "\n".join(lines))


# --------------------------------------------------------------------------
# The driver

class Cancelled(Exception):
    pass


class HostFailed(Exception):
    def __init__(self, state: str, detail: str, failure: str | None = None) -> None:
        super().__init__(detail)
        self.state = state
        self.detail = detail
        self.failure = failure


class SpeedDriver:
    """Times every host of one speed run; the hooks are replaced in tests."""

    def __init__(
        self,
        run_dir: Path,
        *,
        shell_for: Callable[[str], Callable[..., subprocess.CompletedProcess[str]]] | None = None,
        busy_tasks: Callable[[str], int] = forge_tasks_on,
        apply: Callable[[str], None] = apply_hold,
        sleep: Callable[[float], None] | None = None,
        now: Callable[[], float] = time.time,
        poll_seconds: float = POLL_SECONDS,
        lease_seconds: float = LEASE_SECONDS,
    ) -> None:
        self.run_dir = run_dir
        self.state = load_state(run_dir)
        self.name = str(self.state["name"])
        self.owner = hold_owner_for(self.name)
        self.shell_for = shell_for or (lambda host: HostShell(worker_record(host)))
        self.busy_tasks = busy_tasks
        self.apply = apply
        self.cancel = threading.Event()
        self.sleep = sleep or (lambda seconds: self.cancel.wait(seconds))
        self.now = now
        self.poll_seconds = poll_seconds
        self.lease_seconds = lease_seconds
        self.lock = threading.Lock()
        self.held: set[str] = set()

    # state ---------------------------------------------------------------

    def save(self) -> None:
        write_json(self.run_dir / STATE_NAME, self.state)

    def host(self, name: str) -> dict[str, Any]:
        return self.state["hosts"][name]

    def update(self, name: str, **fields: Any) -> None:
        with self.lock:
            self.host(name).update(fields)
            self.save()

    def log(self, host: str, text: str) -> None:
        path = self.run_dir / "logs" / f"{host}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock, path.open("a", encoding="utf-8") as handle:
            handle.write(text if text.endswith("\n") else text + "\n")

    # holds ---------------------------------------------------------------

    def take(self, host: str) -> None:
        from .holds import set_hold

        with self.lock:
            set_hold(host, "0", reason=f"speed {self.name}", seconds=self.lease_seconds, by=socket.gethostname(),
                     owner=self.owner)
            self.held.add(host)
        self.apply(host)

    def release(self, host: str) -> None:
        from .holds import clear_hold

        with self.lock:
            if host not in self.held:
                return
            self.held.discard(host)
            clear_hold(host, self.owner)
        self.apply(host)

    def renew(self) -> None:
        from .holds import renew_hold

        with self.lock:
            for host in list(self.held):
                renew_hold(host, self.owner, self.lease_seconds)

    def foreign(self, host: str) -> dict[str, dict[str, Any]]:
        """The holds in force on a host that belong to someone else."""
        from .holds import active_owned_holds

        return {owner: hold for owner, hold in active_owned_holds().get(host, {}).items() if owner != self.owner}

    # steps ---------------------------------------------------------------

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()

    def wait_free(self, host: str, deadline: float) -> None:
        """Wait until nobody else holds the host and its Forge tasks have drained; then hold it.

        A load limit applies only if the host sets speed_load_max: an idle
        many-core host can sit at load 1 and would otherwise wait forever.
        """
        shell = self.shell_for(host)
        load_max = self.host(host).get("load_max")
        while True:
            self.check_cancel()
            if self.now() > deadline:
                raise HostFailed("skipped", "busy")
            self.renew()
            others = self.foreign(host)
            if others:
                if host in self.held:
                    self.release(host)
                reasons = ", ".join(str(h.get("reason") or owner) for owner, h in sorted(others.items()))
                self.update(host, state="waiting", detail=f"waiting: held for {reasons}")
            else:
                if host not in self.held:
                    self.take(host)
                busy = self.busy_tasks(host)
                if busy:
                    self.update(host, state="waiting", detail=f"waiting: {busy} Forge task(s) finishing")
                else:
                    load = self.load(shell) if load_max is not None else None
                    if load is not None and load >= float(load_max):
                        self.update(host, state="waiting", detail=f"waiting: load {load:.2f}")
                    elif not self.foreign(host):
                        return
            self.sleep(self.poll_seconds)

    def load(self, shell: Callable[..., subprocess.CompletedProcess[str]]) -> float | None:
        result = shell("python3 -c 'import os; print(os.getloadavg()[0])'", timeout=60)
        try:
            return float(result.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return None

    def prepare(self, host: str) -> None:
        """Before anything is held: both engines exist, python runs, bench_avg.py is shipped."""
        shell = self.shell_for(host)
        record = self.host(host)
        platform = check_host(shell, [self.state["reference"], self.state["candidate"]])
        core = record.get("core")
        pinned = core if platform == "Linux" and core is not None else None
        multiplier = int(record.get("runs_multiplier") or (MACOS_RUNS_MULTIPLIER if platform == "Darwin" else 1))
        remote_dir = f"{REMOTE_DIR}/{self.name}"
        body = (self.run_dir / "bench_avg.py").read_text(encoding="utf-8")
        ship = (
            f"mkdir -p {remote_path(remote_dir)} && "
            f"cat > {remote_path(remote_dir + '/bench_avg.py')} <<'FORGE_SPEED_EOF'\n{body}\nFORGE_SPEED_EOF\n"
        )
        result = shell(ship, timeout=120)
        if result.returncode != 0:
            raise HostFailed("error", "could not ship bench_avg.py: " + (result.stderr or "").strip()[:160])
        self.update(host, platform=platform, pinned=pinned, runs=int(self.state["runs"]) * multiplier)

    def check_nodes(self, host: str) -> None:
        shell = self.shell_for(host)
        nodes = {}
        for side, name in (("ref", self.state["reference"]), ("cand", self.state["candidate"])):
            self.check_cancel()
            result = shell(f"{remote_path(engine_path(name))} bench", timeout=1800)
            self.log(host, f"$ {engine_path(name)} bench\n{result.stdout}{result.stderr}")
            count = parse_bench_nodes(result.stdout)
            if result.returncode != 0 or count is None:
                raise HostFailed("error", f"bench failed for {name}")
            nodes[side] = count
        self.update(host, nodes=nodes)
        if nodes["ref"] != nodes["cand"]:
            raise HostFailed("failed", f"node mismatch: ref {nodes['ref']} cand {nodes['cand']}",
                             failure="node mismatch")

    def time_engine(self, host: str, name: str) -> dict[str, Any]:
        record = self.host(host)
        pin = f"taskset -c {int(record['pinned'])} " if record.get("pinned") is not None else ""
        script = (
            f"{pin}python3 {remote_path(REMOTE_DIR + '/' + self.name + '/bench_avg.py')} "
            f"{remote_path(engine_path(name))} --nodes {int(self.state['nodes'])} {int(record['runs'])}"
        )
        result = self.shell_for(host)(script, timeout=7200)
        self.log(host, f"$ {script}\n{result.stdout}{result.stderr}")
        times = parse_bench_avg_times(result.stdout)
        if result.returncode != 0 or not times:
            raise HostFailed("error", f"bench_avg.py failed for {name}: " + (result.stderr or "").strip()[:160])
        return time_summary(times)

    def time_round(self, host: str, index: int, set_index: int, deadline: float) -> None:
        """One round; a round during which someone else took the host is thrown away and timed again."""
        names = {"ref": self.state["reference"], "cand": self.state["candidate"]}
        while True:
            self.check_cancel()
            if self.foreign(host):
                self.wait_free(host, deadline)
            self.update(host, state="timing", detail=f"timing: round {index + 1}", round_started_epoch=self.now())
            started = self.now()
            load = self.load(self.shell_for(host))
            order = round_order(index)
            result = {side: self.time_engine(host, names[side]) for side in order}
            if self.foreign(host):
                self.log(host, f"round {index + 1}: another hold appeared during the round; timing it again")
                continue
            entry = {
                "index": index, "set": set_index, "order": list(order),
                "ref": result["ref"], "cand": result["cand"], "gain": round_gain(result["ref"], result["cand"]),
                "seconds": self.now() - started, "finished_epoch": self.now(), "load": load,
            }
            with self.lock:
                self.host(host)["rounds"].append(entry)
                self.save()
            return

    def drive_host(self, host: str) -> None:
        deadline = float(self.state["created_epoch"]) + float(self.state["max_wait_seconds"])
        try:
            self.wait_free(host, deadline)
            self.check_nodes(host)
            rounds = int(self.state["rounds"])
            for index in range(rounds):
                self.time_round(host, index, 0, deadline)
            if not host_consistent(self.host(host)):
                self.update(host, rerun=True)
                for index in range(rounds, 2 * rounds):
                    self.time_round(host, index, 1, float("inf"))
            self.update(host, state="done", detail="")
        except Cancelled:
            self.update(host, state="cancelled", detail="")
        except HostFailed as exc:
            fields = {"state": exc.state, "detail": exc.detail}
            if exc.failure:
                fields["failure"] = exc.failure
            self.update(host, **fields)
        except Exception as exc:  # one broken host must not take the others down
            self.update(host, state="error", detail=str(exc)[:200])
        finally:
            self.release(host)

    def run(self) -> int:
        self.state["status"] = "running"
        self.state["driver"] = {"pid": os.getpid(), "host": socket.gethostname()}
        with self.lock:
            self.save()
        hosts = list(self.state["host_order"])
        try:
            problems = []
            for host in hosts:
                try:
                    self.prepare(host)
                except HostFailed as exc:
                    problems.append(f"{host}: {exc.detail}")
                    self.update(host, state="error", detail=exc.detail)
            if problems:
                self.state["status"] = "failed"
                self.state["error"] = "; ".join(problems)
                return 1
            renewer = threading.Thread(target=self.keep_leases, daemon=True)
            renewer.start()
            threads = [threading.Thread(target=self.drive_host, args=(host,), name=f"speed-{host}") for host in hosts]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.state["status"] = "cancelled" if self.cancel.is_set() else "done"
            return 0
        finally:
            for host in list(self.held):
                self.release(host)
            with self.lock:
                self.state["verdict"] = run_verdict(self.state["hosts"])
                self.state["finished_epoch"] = self.now()
                self.save()
            self.cancel.set()

    def keep_leases(self) -> None:
        while not self.cancel.wait(min(60.0, self.lease_seconds / 3)):
            self.renew()


# --------------------------------------------------------------------------
# Commands

def new_run_name(reference: str, candidate: str) -> str:
    def short(value: str) -> str:
        return Path(value).name.removeprefix("enyo_")[:12]

    return f"speed-{time.strftime('%Y%m%d-%H%M%S')}-{short(reference)}-{short(candidate)}"


def create_speed_run(args: argparse.Namespace) -> Path:
    from .holds import parse_duration

    hosts = [host.strip() for host in str(args.hosts).split(",") if host.strip()]
    if not hosts or len(set(hosts)) != len(hosts):
        raise SystemExit("speed: --hosts needs distinct host names")
    if args.reference == args.candidate:
        raise SystemExit("speed: --reference and --candidate are the same build")
    for name in ("nodes", "runs", "rounds"):
        if int(getattr(args, name)) < 1:
            raise SystemExit(f"speed: --{name} must be at least 1")
    script = expand_path(args.bench_script)
    if not script.is_file():
        raise SystemExit(f"speed: {script} not found (--bench-script)")
    records = {host: worker_record(host) for host in hosts}
    name = new_run_name(args.reference, args.candidate)
    run_dir = speed_run_dir(name)
    run_dir.mkdir(parents=True)
    (run_dir / "bench_avg.py").write_bytes(script.read_bytes())
    now = time.time()
    state = {
        "schema": STATE_SCHEMA,
        "name": name,
        "status": "starting",
        "reference": args.reference,
        "candidate": args.candidate,
        "subject": args.subject or "",
        "nodes": int(args.nodes),
        "runs": int(args.runs),
        "rounds": int(args.rounds),
        "max_wait_seconds": parse_duration(args.max_wait),
        "bench_script": str(script),
        "created_epoch": now,
        "host_order": hosts,
        "hosts": {
            host: {
                "state": "pending",
                "detail": "",
                "rounds": [],
                "core": records[host].get("speed_core"),
                "load_max": records[host].get("speed_load_max"),
                "runs_multiplier": records[host].get("speed_runs_multiplier"),
            }
            for host in hosts
        },
    }
    write_json(run_dir / STATE_NAME, state)
    return run_dir


def latest_run_name() -> str:
    names = speed_run_names()
    if not names:
        raise SystemExit("speed: no speed runs")
    return max(names, key=lambda name: float(load_state(speed_root() / name).get("created_epoch") or 0))


def cmd_speed(args: argparse.Namespace) -> int:
    if args.show is not None or args.cancel is not None or args.list:
        if args.list:
            for name in speed_run_names():
                state = checked_state(speed_root() / name)
                verdict = (state.get("verdict") or {}).get("verdict") or ""
                print(f"{name}  {state.get('status')}  {verdict}")
            return 0
        if args.cancel is not None:
            return cancel_speed_run(args.cancel or latest_run_name())
        name = args.show or latest_run_name()
        print(format_report(checked_state(speed_run_dir(name))))
        return 0
    if not args.reference or not args.candidate:
        raise SystemExit("speed: give --reference and --candidate")
    args.reference, args.candidate = hash_name(args.reference), hash_name(args.candidate)
    hosts = [host.strip() for host in str(args.hosts).split(",") if host.strip()]
    preflight(hosts, [args.reference, args.candidate])
    run_dir = create_speed_run(args)
    name = run_dir.name
    if args.foreground:
        return drive(run_dir)
    with (run_dir / DRIVER_LOG_NAME).open("ab") as handle:
        process = subprocess.Popen(
            [sys.executable, str(script_path()), "speed-drive", str(run_dir)],
            stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
        )
    (run_dir / DRIVER_PID_NAME).write_text(f"{process.pid}\n")
    print(f"speed: started {name} on {', '.join(hosts)}")
    print(f"speed: follow with forge status or the web UI; report: forge speed --show {name}")
    return 0


def drive(run_dir: Path) -> int:
    driver = SpeedDriver(run_dir)

    def stop(signum: int, frame: Any) -> None:
        driver.cancel.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGHUP, stop)
    rc = driver.run()
    print(format_report(driver.state), flush=True)
    return rc


def cmd_speed_drive(args: argparse.Namespace) -> int:
    # The command line hands paths under $HOME over as ~/...; Path does not expand that.
    return drive(expand_path(args.run_dir))


def cancel_speed_run(name: str) -> int:
    from .holds import active_owned_holds, clear_hold

    run_dir = speed_run_dir(name)
    state = load_state(run_dir)
    if state.get("status") in FINISHED_RUN_STATES:
        print(f"speed: {name} already {state.get('status')}")
        return 0
    pid = (state.get("driver") or {}).get("pid")
    if pid and process_alive(pid):
        os.kill(int(pid), signal.SIGTERM)
        print(f"speed: cancelling {name}; it releases its holds as it stops")
        return 0
    owner = hold_owner_for(name)
    for host, owned in active_owned_holds().items():
        if owner in owned:
            clear_hold(host, owner)
            apply_hold(host)
    state["status"] = "cancelled"
    state["finished_epoch"] = time.time()
    write_json(run_dir / STATE_NAME, state)
    print(f"speed: {name} cancelled (its driver was not running)")
    return 0


def add_speed_parsers(sub: Any, formatter: Any) -> None:
    speed = sub.add_parser(
        "speed",
        help="Time two engine builds on chosen hosts.",
        formatter_class=formatter,
        description=(
            "Time a reference and a candidate engine build on each host, all hosts in parallel. "
            "Each host is waited for until nobody else holds it and its Forge tasks have drained, "
            "held for this run alone, checked for equal bench node counts, timed in alternating "
            "rounds of bench_avg.py and released again (only this run's hold).\n\n"
            "Examples:\n"
            "  forge speed --reference enyo_abc1234 --candidate enyo_def5678\n"
            "  forge speed --show\n"
            "  forge speed --cancel speed-20261206-130000-abc1234-def5678"
        ),
    )
    speed.add_argument("--reference", help="Reference build: enyo_<hash> in ~/assets/engines, or a path.")
    speed.add_argument("--candidate", help="Candidate build: enyo_<hash> in ~/assets/engines, or a path.")
    speed.add_argument("--hosts", default=",".join(DEFAULT_HOSTS), help="Hosts to time on, comma-separated.")
    speed.add_argument("--nodes", type=int, default=3_000_000, help="Nodes per search (bench_avg.py --nodes).")
    speed.add_argument("--runs", type=int, default=5, help="Searches per build per round (doubled on macOS).")
    speed.add_argument("--rounds", type=int, default=3, help="Rounds per host; an inconsistent host gets as many again.")
    speed.add_argument("--max-wait", default="6h", help="How long to wait for a busy host before skipping it.")
    speed.add_argument("--subject", help="What the change is, shown in the report.")
    speed.add_argument("--bench-script", default=DEFAULT_BENCH_SCRIPT, help="bench_avg.py to ship with the run.")
    speed.add_argument("--foreground", action="store_true", help="Run in this terminal instead of in the background.")
    speed.add_argument("--show", nargs="?", const="", default=None, metavar="RUN", help="Print a run's report (the latest without RUN).")
    speed.add_argument("--cancel", nargs="?", const="", default=None, metavar="RUN", help="Cancel a run (the latest without RUN).")
    speed.add_argument("--list", action="store_true", help="List speed runs.")
    speed.set_defaults(func=cmd_speed)

    drive_parser = sub.add_parser("speed-drive", help=argparse.SUPPRESS)
    drive_parser.add_argument("run_dir")
    drive_parser.set_defaults(func=cmd_speed_drive)
