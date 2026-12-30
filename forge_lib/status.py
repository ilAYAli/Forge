from __future__ import annotations

import math
import shlex
import sqlite3

from .calibration import adaptive_blended_throughput, adaptive_rate_warmup_units
from .config import config_workers_path, default_notify_command, speedup_single_host_workers
from .core import *
from . import sprt_llr
from .engine_names import with_versions
from .manifest import *
from .tasks import *


QUEUE_MONITOR_NAME = "queue-monitor.json"
PROGRESS_HISTORY_NAME = "progress-history.jsonl"
FINISHED_PROGRESS_CACHE_NAME = "finished-progress.jsonl"
PROGRESS_GRAPH_VERSION = 10
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
WORKER_REDEPLOY_INTERVAL_SECONDS = 300.0
WORKER_REDEPLOY_MAX_ATTEMPTS = 3
WORKER_REDEPLOY_GIVE_UP_WINDOW_SECONDS = 3600.0
SIGNED_PROGRESS_SERIES = {"balance", "elo", "llr"}
ZERO_ORIGIN_PROGRESS_SERIES = {"balance", "llr"}
SPRT_ELO_GRAPH_MIN_GAMES = 50
PROGRESS_GRAPH_SERIES_OPTION_KEYS = {
    "band_max_fraction",
    "band_scale",
    "band_series",
    "max",
    "min",
    "scale",
    "smooth",
    "y_max",
    "y_min",
}


def host_limit_texts(rows: list[dict[str, Any]] | None = None) -> list[str]:
    from .holds import describe_hold_group

    return [
        f"{row['hosts'][0]} {row['note']}" if "note" in row else describe_hold_group(row)
        for row in (host_limit_rows() if rows is None else rows)
    ]

def host_limit_rows() -> list[dict[str, Any]]:
    """The host limits as records, for the web page; host_limit_texts is the same as text."""
    from .catch_up import describe_waiting, paused_hosts
    from .holds import active_owned_holds, hold_groups

    then = describe_waiting()
    paused = paused_hosts()
    return hold_groups(active_owned_holds(), then=then) + [
        {"hosts": [host], "note": text} for host, text in then.items() if host not in paused
    ]

def print_holds() -> None:
    texts = host_limit_texts()
    if texts:
        print("host limits:")
        for text in texts:
            print(f"  {text}")
    for line in speed_run_lines():
        print(line)

def speed_run_lines() -> list[str]:
    try:
        from .speed import speed_status_lines

        return speed_status_lines()
    except Exception as exc:  # a broken speed run must not break forge status
        return [f"speed: {exc}"]

def speed_run_payloads() -> list[dict[str, Any]]:
    try:
        from .speed import speed_status_payloads

        return speed_status_payloads()
    except Exception:
        return []

def cmd_status(args: argparse.Namespace) -> int:
    from .capacity import prefer_oom_kill

    prefer_oom_kill()
    color_enabled = status_color_enabled(args)
    selected = [name for name in ("all", "done", "failed") if bool(getattr(args, name))]
    if len(selected) > 1:
        raise SystemExit("choose only one of --all, --done, or --failed")
    filter_name = selected[0] if selected else None
    coordinator_runs = configured_coordinator_runs()
    include_completed_progress = not bool(args.json) or bool(getattr(args, "verbose", False))
    if coordinator_runs and status_can_delegate(args.run):
        if args.run is None and filter_name == "failed":
            summaries = load_run_summaries(
                lease_seconds=args.lease_seconds,
                attention_only=True,
                include_completed_progress=include_completed_progress,
            )
            if any(run_failed(summary) for summary in summaries):
                if not args.json:
                    print_holds()
                return print_run_status(
                    summaries,
                    color_enabled=color_enabled,
                    as_json=args.json,
                    filter_name=filter_name,
                    include_started_pending=bool(getattr(args, "verbose", False)),
                    collapse_inactive_failures=False,
                    show_details=True,
                    show_done=bool(getattr(args, "show_done", False)),
                    show_commands=bool(getattr(args, "verbose", False)),
                )
        if args.run is None and filter_name is None:
            summaries = load_run_summaries(
                lease_seconds=args.lease_seconds,
                attention_only=bool(not getattr(args, "verbose", False)),
                include_completed_progress=include_completed_progress,
            )
            if any(run_current(summary) for summary in summaries):
                if not args.json:
                    print_holds()
                return print_run_status(
                    summaries,
                    color_enabled=color_enabled,
                    as_json=args.json,
                    filter_name=None,
                    include_started_pending=bool(getattr(args, "verbose", False)),
                    collapse_inactive_failures=bool(not getattr(args, "verbose", False)),
                    show_details=True,
                    show_done=bool(getattr(args, "show_done", False)),
                    show_commands=bool(getattr(args, "verbose", False)),
                )
        return run_status_on_coordinator(args, coordinator_runs)
    if args.run is None:
        summaries = load_run_summaries(
            lease_seconds=args.lease_seconds,
            attention_only=bool(filter_name is None and not getattr(args, "verbose", False)),
            include_completed_progress=include_completed_progress,
        )
        if not args.json:
            print_holds()
        return print_run_status(
            summaries,
            color_enabled=color_enabled,
            as_json=args.json,
            filter_name=filter_name,
            include_started_pending=bool(getattr(args, "verbose", False)),
            collapse_inactive_failures=bool(filter_name is None and not getattr(args, "verbose", False)),
            show_details=bool(filter_name is None or args.all or args.done or args.failed or getattr(args, "show_done", False) or getattr(args, "verbose", False)),
            show_done=bool(args.done or getattr(args, "show_done", False)),
            show_commands=bool(getattr(args, "verbose", False)),
        )
    if selected:
        raise SystemExit("--all, --done, and --failed cannot be used with a run name")

    manifest_path = run_manifest_path(args.run)
    if not manifest_path.is_file():
        raise SystemExit(f"run not found: {args.run} ({manifest_path})")
    manifest = load_manifest(manifest_path)
    summary = status_summary(manifest, lease_seconds=args.lease_seconds)
    summary["manifest"] = str(manifest_path)
    summary["run"] = manifest_path.parent.name
    summary["metadata"] = manifest_metadata(manifest)
    annotate_run_ordering(summary, manifest_path=manifest_path, manifest=manifest)
    if args.json:
        print(json.dumps(run_status_payload(summary), sort_keys=True))
        return 1 if run_failed(summary) else 0
    print_compact_status(
        summary,
        color_enabled=color_enabled,
        show_done=args.show_done,
        show_diagnostics=args.verbose,
    )
    return 1 if run_failed(summary) else 0

def status_can_delegate(run: str | None) -> bool:
    if run is None:
        return True
    path = Path(str(run))
    return not path.is_absolute() and len(path.parts) == 1 and not run_manifest_path(run).is_file()

def status_command_args(args: argparse.Namespace, *, force_json: bool = False) -> list[str]:
    command = ["status"]
    if args.run is not None:
        command.append(str(args.run))
    for name in ("verbose", "show_done", "all", "done", "failed", "json", "no_color"):
        if name == "json" and force_json:
            command.append("--json")
        elif bool(getattr(args, name)):
            command.append("--" + name.replace("_", "-"))
    command.extend(["--lease-seconds", str(args.lease_seconds)])
    return command

def status_color_enabled(args: argparse.Namespace) -> bool:
    return terminal_color_enabled(no_color=bool(args.no_color) or bool(args.json))

def status_color_mode(args: argparse.Namespace) -> str:
    return "always" if status_color_enabled(args) else "never"

def run_status_on_coordinator(args: argparse.Namespace, coordinator_runs: str) -> int:
    host, runs_path = parse_coordinator(coordinator_runs)
    command = status_command_args(args, force_json=True)
    color_mode = status_color_mode(args)
    if host:
        remote = (
            "command -v forge >/dev/null 2>&1 || "
            "{ echo 'forge not found in PATH on coordinator' >&2; exit 127; }; "
            f"exec env {shlex.quote(COORDINATOR_RUNS_ENV)}= "
            f"{shlex.quote(COLOR_ENV)}={shlex.quote(color_mode)} "
            f"{shlex.quote(RUNS_DIR_ENV)}={shlex.quote(runs_path)} "
            f"forge {shell_join(command)}"
        )
        result = subprocess.run(
            ["ssh", *SSH_OPTS, host, remote],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    else:
        env = os.environ.copy()
        env[COORDINATOR_RUNS_ENV] = ""
        env[COLOR_ENV] = color_mode
        env[RUNS_DIR_ENV] = runs_path
        result = subprocess.run(
            [sys.executable, str(script_path()), *command],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            env=env,
        )
    if result.returncode not in (0, 1):
        if not bool(getattr(args, "json", False)):
            print(f"coordinator: {coordinator_runs}")
        if result.stdout:
            print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)
        return result.returncode
    try:
        payload = normalize_status_json_payload(json.loads(result.stdout))
    except json.JSONDecodeError:
        if not bool(getattr(args, "json", False)):
            print(f"coordinator: {coordinator_runs}")
        if result.stdout:
            print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)
        return result.returncode
    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, sort_keys=True))
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)
        return result.returncode
    print(f"coordinator: {coordinator_runs}")
    host_limits = payload.get("host_limits") if isinstance(payload, dict) else None
    if isinstance(host_limits, list) and host_limits:
        print("host limits:")
        for text in host_limits:
            print(f"  {text}")
    speed_runs = payload.get("speed_runs") if isinstance(payload, dict) else None
    for speed_run in speed_runs or []:
        if isinstance(speed_run, dict) and speed_run.get("status") not in {"done", "failed", "cancelled"}:
            print(f"speed {speed_run.get('name')}: {speed_run.get('reference')} vs {speed_run.get('candidate')}")
            for series in (speed_run.get("graph") or {}).get("series") or []:
                print(f"  {series.get('name')}: {series.get('label')}")
    rc = print_delegated_status_payload(args, payload, runs_label=coordinator_runs)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    return rc

def state_control_command_args(name: str, args: argparse.Namespace) -> list[str]:
    command = [name]
    if getattr(args, "run", None) is not None:
        command.append(str(args.run))
    if name == "stop":
        if bool(getattr(args, "all", False)):
            command.append("--all")
        if bool(getattr(args, "force", False)):
            command.append("--force")
        if not bool(getattr(args, "wait", True)):
            command.append("--no-wait")
        command.extend([
            "--interval-seconds",
            str(getattr(args, "interval_seconds", 5.0)),
        ])
    elif name == "drain":
        if bool(getattr(args, "all", False)):
            command.append("--all")
        command.extend(["--worker", str(args.worker)])
        if bool(getattr(args, "clear", False)):
            command.append("--clear")
    elif name == "notify":
        command.extend(["--every", str(args.every)])
    elif name == "del":
        if bool(getattr(args, "done", False)):
            command.append("--done")
        if bool(getattr(args, "all", False)):
            command.append("--all")
        if bool(getattr(args, "force", False)):
            command.append("--force")
    command.extend(["--lease-seconds", str(args.lease_seconds)])
    return command

def coordinator_host_is_local(host: str) -> bool:
    name = host.rsplit("@", 1)[-1].lower()
    local = socket.gethostname().lower()
    return name in {"localhost", "127.0.0.1", "::1", local, local.split(".")[0], host_fqdn(socket.gethostname()).lower()}

def run_state_control_on_coordinator(name: str, args: argparse.Namespace, coordinator_runs: str) -> int:
    host, runs_path = parse_coordinator(coordinator_runs)
    if host and coordinator_host_is_local(host):
        # Already on the coordinator: run the command here, not over ssh.
        host = None
    command = state_control_command_args(name, args)
    if sys.stdin.isatty() and sys.stdout.isatty():
        # Interactive: give the coordinator-side command the terminal so its
        # prompts (for example del's confirmation) work.
        print(f"coordinator: {coordinator_runs}", flush=True)
        if host:
            remote = (
                "command -v forge >/dev/null 2>&1 || "
                "{ echo 'forge not found in PATH on coordinator' >&2; exit 127; }; "
                f"exec env {shlex.quote(COORDINATOR_RUNS_ENV)}= "
                f"{shlex.quote(RUNS_DIR_ENV)}={shlex.quote(runs_path)} "
                f"forge {shell_join(command)}"
            )
            return subprocess.run(["ssh", "-t", "-q", *SSH_OPTS, host, remote], check=False).returncode
        env = os.environ.copy()
        env[COORDINATOR_RUNS_ENV] = ""
        env[RUNS_DIR_ENV] = runs_path
        return subprocess.run([sys.executable, str(script_path()), *command], check=False, env=env).returncode
    if host:
        remote = (
            "command -v forge >/dev/null 2>&1 || "
            "{ echo 'forge not found in PATH on coordinator' >&2; exit 127; }; "
            f"exec env {shlex.quote(COORDINATOR_RUNS_ENV)}= "
            f"{shlex.quote(RUNS_DIR_ENV)}={shlex.quote(runs_path)} "
            f"forge {shell_join(command)}"
        )
        result = subprocess.run(
            ["ssh", *SSH_OPTS, host, remote],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    else:
        env = os.environ.copy()
        env[COORDINATOR_RUNS_ENV] = ""
        env[RUNS_DIR_ENV] = runs_path
        result = subprocess.run(
            [sys.executable, str(script_path()), *command],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            env=env,
        )
    print(f"coordinator: {coordinator_runs}")
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    return result.returncode

def normalize_status_summary_payload(summary: Any) -> Any:
    if not isinstance(summary, dict):
        return summary
    summary = status_summary_from_payload(summary)
    try:
        return run_status_payload(summary)
    except (KeyError, TypeError, ValueError):
        return summary

def status_summary_from_payload(summary: Any) -> Any:
    if not isinstance(summary, dict):
        return summary
    normalized = copy.deepcopy(summary)
    sections = normalized.get("sections")
    pending_section = sections.get("pending") if isinstance(sections, dict) else None
    if not isinstance(normalized.get("pending"), list):
        tasks = pending_section.get("tasks") if isinstance(pending_section, dict) else None
        normalized["pending"] = tasks if isinstance(tasks, list) else []
    if not isinstance(normalized.get("pending_groups"), dict):
        groups = pending_section.get("groups") if isinstance(pending_section, dict) else None
        normalized["pending_groups"] = groups if isinstance(groups, dict) else {}
    return normalized

def normalize_status_json_payload(payload: Any) -> Any:
    if isinstance(payload, dict) and isinstance(payload.get("runs"), list):
        normalized = copy.deepcopy(payload)
        normalized["runs"] = [
            normalize_status_summary_payload(summary)
            for summary in normalized["runs"]
        ]
        return normalized
    return normalize_status_summary_payload(payload)

def print_delegated_status_payload(args: argparse.Namespace, payload: Any, *, runs_label: str | None = None) -> int:
    selected = [name for name in ("all", "done", "failed") if bool(getattr(args, name))]
    filter_name = selected[0] if selected else None
    color_enabled = status_color_enabled(args)
    if args.run is None and isinstance(payload, dict) and isinstance(payload.get("runs"), list):
        summaries = [
            status_summary_from_payload(summary)
            for summary in payload["runs"]
        ]
        return print_run_status(
            summaries,
            color_enabled=color_enabled,
            as_json=False,
            filter_name=filter_name,
            include_started_pending=bool(getattr(args, "verbose", False)),
            collapse_inactive_failures=bool(filter_name is None and not getattr(args, "verbose", False)),
            show_details=bool(filter_name is None or args.all or args.done or args.failed or getattr(args, "show_done", False) or getattr(args, "verbose", False)),
            show_done=bool(args.done or getattr(args, "show_done", False)),
            show_commands=bool(getattr(args, "verbose", False)),
            runs_label=runs_label,
        )
    if args.run is not None and isinstance(payload, dict) and isinstance(payload.get("counts"), dict):
        summary = status_summary_from_payload(payload)
        print_compact_status(
            summary,
            color_enabled=color_enabled,
            show_done=args.show_done,
            show_diagnostics=args.verbose,
        )
        return 1 if run_failed(summary) else 0
    raise SystemExit("coordinator returned unexpected status JSON")

def run_manifest_paths() -> list[Path]:
    root = runs_dir()
    if not root.exists():
        return []
    return sorted(
        path / RUN_MANIFEST_NAME
        for path in root.iterdir()
        if path.is_dir() and (path / RUN_MANIFEST_NAME).is_file()
    )

def queue_monitor_path_for_manifest(manifest_path: Path) -> Path:
    return manifest_path.parent / QUEUE_MONITOR_NAME

def process_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True

def queue_monitor_state(manifest_path: Path) -> tuple[str | None, dict[str, Any] | None]:
    path = queue_monitor_path_for_manifest(manifest_path)
    if not path.exists():
        return None, None
    payload = read_state_json(path, missing_ok=False)
    if payload is None:
        return "invalid", None
    try:
        pid = int(payload.get("pid"))
    except (TypeError, ValueError):
        record_state_diagnostic(path, "queue monitor pid is not numeric")
        return "invalid", payload
    return ("running" if process_is_alive(pid) else "dead"), payload

def run_dir_has_terminal_completion(run_dir: Path) -> bool:
    """Return whether a terminal summary is newer than any restart request."""
    state = run_dir / "state"
    completion_path = run_dir / RUN_SUMMARY_NAME
    try:
        try:
            completion = read_json(completion_path)
        except (FileNotFoundError, OSError, TypeError, ValueError):
            return False
        if not isinstance(completion, dict) or completion.get("event") not in {"run_done", "run_stopped"}:
            return False
        completed_mtime = completion_path.stat().st_mtime
        return not any(
            path.exists() and path.stat().st_mtime > completed_mtime
            for path in (state / "queue.json", state / "launch.json")
        )
    except OSError:
        return False


def run_stopped_summary_is_incomplete(run_dir: Path) -> bool:
    try:
        summary = read_json(run_dir / RUN_SUMMARY_NAME)
    except (FileNotFoundError, OSError, TypeError, ValueError):
        return False
    if not isinstance(summary, dict) or summary.get("event") != "run_stopped":
        return False
    counts = summary.get("counts")
    if not isinstance(counts, dict):
        return False
    try:
        return not (
            int(counts.get("done") or 0) == int(summary.get("tasks") or 0)
            and int(counts.get("fail") or 0) == 0
            and int(counts.get("running") or 0) == 0
            and int(counts.get("claimed") or 0) == 0
            and int(counts.get("stale") or 0) == 0
            and int(counts.get("pending") or 0) == 0
        )
    except (TypeError, ValueError):
        return False


def run_dir_has_attention_state(run_dir: Path) -> bool:
    """Fast attention-state check from directory structure, no manifest load needed."""
    state = run_dir / "state"
    claims = run_dir / "claims"
    try:
        if run_dir_has_terminal_completion(run_dir):
            return run_stopped_summary_is_incomplete(run_dir)
        if (state / "queue.json").exists() or (state / "launch.json").exists() or (state / "stop.json").exists():
            return True
        # Single pass over state dir to check both fail and running markers.
        try:
            for entry in os.scandir(state):
                name = entry.name
                if name.endswith(".fail.json") or name.endswith(".running.json"):
                    return True
        except OSError:
            return True
        # Claims dir is usually tiny — check it last.
        try:
            for entry in os.scandir(claims):
                if entry.name.endswith(".claim") and Path(entry.path, "claim.json").exists():
                    return True
        except FileNotFoundError:
            pass
        except OSError:
            return True
    except OSError:
        return True
    return False


def load_run_summary_from_manifest(
    path: Path,
    *,
    lease_seconds: int,
    attention_only: bool,
    include_completed_progress: bool = True,
) -> dict[str, Any] | None:
    if attention_only and not run_dir_has_attention_state(path.parent):
        return None
    try:
        manifest = load_manifest(path)
    except OSError:
        return None
    except SystemExit:
        return None
    if attention_only and not run_manifest_has_attention_state(manifest):
        return None
    if include_completed_progress:
        summary = status_summary(manifest, lease_seconds=lease_seconds)
    else:
        summary = status_summary(
            manifest,
            lease_seconds=lease_seconds,
            include_completed_progress=False,
        )
    summary["manifest"] = str(path)
    summary["run"] = path.parent.name
    summary["metadata"] = manifest_metadata(manifest)
    if run_queue_requested(summary):
        monitor_state, monitor_payload = queue_monitor_state(path)
        if monitor_state is not None:
            summary["queue_monitor_state"] = monitor_state
        if monitor_payload is not None:
            summary["queue_monitor"] = monitor_payload
        if monitor_state in {"dead", "invalid"}:
            summary.setdefault("diagnostics", []).append(f"queue monitor {monitor_state}")
    annotate_run_ordering(summary, manifest_path=path, manifest=manifest)
    return summary

RUN_SUMMARY_NAME = "summary.json"


def run_summary_path(manifest_path: Path) -> Path:
    return manifest_path.parent / RUN_SUMMARY_NAME


def format_epoch_timestamp(value: float) -> str:
    return datetime.datetime.fromtimestamp(value).astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def file_mtime_epoch(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def request_payload_epoch(payload: Any) -> float | None:
    if not isinstance(payload, dict):
        return None
    for key in ("requested_epoch", "queued_epoch"):
        value = parse_timestamp_epoch(payload.get(key))
        if value is not None:
            return value
    return parse_timestamp_epoch(payload.get("requested_at"))


def completion_payload_epoch(payload: Any) -> float | None:
    if not isinstance(payload, dict):
        return None
    for key in ("completed_epoch", "finished_epoch"):
        value = parse_timestamp_epoch(payload.get(key))
        if value is not None:
            return value
    for key in ("completed_at", "finished_at"):
        value = parse_timestamp_epoch(payload.get(key))
        if value is not None:
            return value
    return None


def read_run_summary_payload(manifest_path: Path) -> dict[str, Any] | None:
    try:
        return read_json(run_summary_path(manifest_path))
    except (OSError, SystemExit):
        return None


def latest_done_file_epoch(manifest: dict[str, Any]) -> float | None:
    latest: float | None = None
    for task in manifest.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        value = file_mtime_epoch(task_done_path(manifest, task))
        if value is not None and (latest is None or value > latest):
            latest = value
    return latest


def annotate_run_ordering(
    summary: dict[str, Any],
    *,
    manifest_path: Path,
    manifest: dict[str, Any],
) -> None:
    queued_epoch = request_payload_epoch(summary.get("queue"))
    if queued_epoch is not None:
        summary["queued_epoch"] = queued_epoch
        summary["queued_at"] = format_epoch_timestamp(queued_epoch)
    if not run_done(summary):
        return
    completed_epoch = completion_payload_epoch(read_run_summary_payload(manifest_path))
    if completed_epoch is None:
        completed_epoch = file_mtime_epoch(run_summary_path(manifest_path))
    if completed_epoch is None:
        completed_epoch = latest_done_file_epoch(manifest)
    if completed_epoch is not None:
        summary["completed_epoch"] = completed_epoch
        summary["completed_at"] = format_epoch_timestamp(completed_epoch)


def run_manifest_has_attention_state(manifest: dict[str, Any]) -> bool:
    try:
        state = state_dir(manifest)
        if run_dir_has_terminal_completion(state.parent):
            return run_stopped_summary_is_incomplete(state.parent)
        if queue_request_path(manifest).exists() or launch_request_path(manifest).exists() or stop_request_path(manifest).exists():
            return True
        if any(state.glob("*.fail.json")) or any(state.glob("*.running.json")):
            return True
        claims = claim_dir(manifest)
        if any(claims.glob("*.claim/claim.json")):
            return True
    except OSError:
        return True
    return False

def load_idle_run_summary(path: Path, *, lease_seconds: int, attention_only: bool) -> dict[str, Any] | None:
    """A run's summary for ``status --json``, from the status cache if nothing changed.

    A run without activity comes back as its finished JSON entry, also under
    ``status_payload``, without its rows and manifest.
    """
    from . import status_cache

    if attention_only and not run_dir_has_attention_state(path.parent):
        return None
    stamp = status_cache.run_stamp(path.parent, lease_seconds)
    payload, payload_age = status_cache.load(path.parent, stamp)
    if payload is None:
        summary = load_run_summary_from_manifest(
            path, lease_seconds=lease_seconds, attention_only=attention_only, include_completed_progress=False,
        )
        if (
            summary is None or stamp is None or run_active_count(summary) > 0
            or any(process["state"] != "stale" for process in summary["worker_processes"])
            or run_queue_requested(summary) or isinstance(summary.get("launch"), dict)
        ):
            return summary
        payload = run_status_payload(summary)
        # Reading the run may have written its own caches; then the next one stores.
        if status_cache.run_stamp(path.parent, lease_seconds) == stamp:
            status_cache.store(path.parent, stamp, payload)
    else:
        # Workers that died without a goodbye only grow older; the unassigned
        # ones follow the fleet's configuration and holds, not the run.
        processes = payload["worker_processes"]
        for process in processes:
            for key in ("state_age_s", "heartbeat_age_s"):
                process[key] = round(process[key] + payload_age, 1)
        payload["sections"]["workers"]["processes"] = processes
        unassigned = unassigned_worker_rows(processes)
        slots = sum(configured_worker_slots(worker) for worker in unassigned)
        payload["unassigned_workers"] = unassigned
        payload["unassigned_worker_slots"] = slots
        payload["sections"]["unassigned"] = {"count": slots, "workers": unassigned}
    return {**payload, "status_payload": payload}


def load_run_summaries(
    *,
    lease_seconds: int,
    attention_only: bool = False,
    include_completed_progress: bool = True,
) -> list[dict[str, Any]]:
    summaries = []
    for path in run_manifest_paths():
        if not include_completed_progress:
            summary = load_idle_run_summary(path, lease_seconds=lease_seconds, attention_only=attention_only)
            if summary is not None:
                summaries.append(summary)
            continue
        summary = load_run_summary_from_manifest(
            path,
            lease_seconds=lease_seconds,
            attention_only=attention_only,
            include_completed_progress=include_completed_progress,
        )
        if summary is not None:
            summaries.append(summary)
    return summaries


def load_live_run_summaries(*, lease_seconds: int) -> list[dict[str, Any]]:
    """Load active and queued runs without scanning terminal run state."""
    summaries = []
    for path in run_manifest_paths():
        if run_dir_has_terminal_completion(path.parent):
            continue
        summary = load_run_summary_from_manifest(
            path,
            lease_seconds=lease_seconds,
            attention_only=False,
            include_completed_progress=False,
        )
        if summary is not None and (run_current(summary) or run_queue_requested(summary)):
            summaries.append(summary)
    return summaries

def run_done(summary: dict[str, Any]) -> bool:
    counts = summary["counts"]
    return (
        counts["done"] == summary["tasks"]
        and counts["fail"] == 0
        and counts["running"] == 0
        and counts["claimed"] == 0
        and counts["stale"] == 0
        and counts["pending"] == 0
    )

def run_failed(summary: dict[str, Any]) -> bool:
    return summary["counts"]["fail"] > 0 or run_launch_failed(summary)

def run_started(summary: dict[str, Any]) -> bool:
    counts = summary["counts"]
    return counts["done"] + counts["fail"] + counts["running"] + counts["claimed"] + counts["stale"] > 0

def run_launching(summary: dict[str, Any]) -> bool:
    if summary.get("launch_state") == "launching":
        return True
    if summary.get("launch_state") == "stale":
        return False
    return isinstance(summary.get("launch"), dict) and not run_launch_stale(summary)


def worker_deploy_launching(summary: dict[str, Any]) -> bool:
    launch = summary.get("launch")
    return run_launching(summary) and not (
        isinstance(launch, dict) and launch.get("reason") == "wait-monitor"
    )


def run_has_no_hosts(manifest_path: Path) -> bool:
    """Whether a run's workers snapshot has no host left.

    Holds at 0 (a host taken by another run, or paused) remove a host from
    the snapshot.  With none left there is nothing to redeploy: the run's
    limit follower adds a host back when its hold ends.
    """
    try:
        workers = read_json(manifest_path.parent / "workers.json").get("workers")
    except (OSError, SystemExit, TypeError, ValueError, AttributeError):
        return False
    return not any(configured_worker_slots(worker) > 0 for worker in (workers or []) if isinstance(worker, dict))


def missing_worker_specs(manifest_path: Path, summary: dict[str, Any]) -> list[str]:
    workers_path = manifest_path.parent / "workers.json"
    if not workers_path.is_file():
        return []
    try:
        workers = read_json(workers_path).get("workers")
    except (OSError, SystemExit, TypeError, ValueError):
        return []
    if not isinstance(workers, list):
        return []
    live: dict[str, int] = {}
    for process in summary.get("worker_processes", []):
        if not isinstance(process, dict) or process.get("state") == "stale":
            continue
        host = str(process.get("worker") or "").strip()
        if host:
            live[host] = live.get(host, 0) + 1
    from .capacity import utilization_is_zero
    from .holds import host_hold_limit, resolving_for_run

    specs = []
    for worker in workers:
        if not isinstance(worker, dict):
            continue
        host = str(worker.get("host") or "").strip()
        slots = configured_worker_slots(worker)
        with resolving_for_run(manifest_path.parent.name):
            hold = host_hold_limit(host) if host else None
        if hold is not None and utilization_is_zero(str(hold)):
            # Paused with worker set host:0 (training, timing): not missing.
            continue
        if hold is not None:
            # Limited (host:4, host:50%): it runs fewer than its run slots on
            # purpose, so it is missing only when all its processes are gone.
            if host and live.get(host, 0) == 0:
                specs.append(f"{host}:{slots}")
            continue
        if host and slots > live.get(host, 0):
            specs.append(f"{host}:{slots}")
    return specs

def run_queued(summary: dict[str, Any]) -> bool:
    return run_queue_requested(summary)

def run_queue_requested(summary: dict[str, Any]) -> bool:
    return isinstance(summary.get("queue"), dict)

def run_queue_stalled(summary: dict[str, Any]) -> bool:
    return run_queue_requested(summary) and summary.get("queue_monitor_state") in {"dead", "invalid"}

def run_stopped(summary: dict[str, Any]) -> bool:
    return isinstance(summary.get("stop"), dict)

def run_stopped_incomplete(summary: dict[str, Any]) -> bool:
    return run_stopped(summary) and not run_done(summary)

def launch_request_started_epoch(payload: dict[str, Any]) -> float | None:
    for key in ("started_epoch", "requested_epoch"):
        value = parse_timestamp_epoch(payload.get(key))
        if value is not None:
            return value
    return parse_timestamp_epoch(payload.get("requested_at"))

def launch_request_lease_seconds(payload: dict[str, Any]) -> int:
    try:
        value = int(payload.get("lease_seconds") or LAUNCH_REQUEST_LEASE_SECONDS)
    except (TypeError, ValueError):
        return LAUNCH_REQUEST_LEASE_SECONDS
    return max(1, value)

def launch_request_pid(payload: dict[str, Any]) -> int | None:
    try:
        value = int(payload.get("pid") or 0)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None

def launch_request_stale(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    pid = launch_request_pid(payload)
    if pid is not None:
        return not process_is_alive(pid)
    started_epoch = launch_request_started_epoch(payload)
    if started_epoch is None:
        return True
    return epoch() - started_epoch > launch_request_lease_seconds(payload)

def run_launch_stale(summary: dict[str, Any]) -> bool:
    if summary.get("launch_state") == "stale":
        return True
    if summary.get("launch_state") == "launching":
        return False
    return launch_request_stale(summary.get("launch"))

def run_launch_failed(summary: dict[str, Any]) -> bool:
    """Whether a stale launcher actually left the run without live work."""
    return (
        run_launch_stale(summary)
        and run_active_count(summary) == 0
        and not run_done(summary)
    )

def run_current(summary: dict[str, Any]) -> bool:
    counts = summary["counts"]
    active = counts["running"] + counts["claimed"] + counts["stale"]
    if run_launch_stale(summary) and active == 0:
        return False
    if run_stopped(summary) and active == 0 and not run_launching(summary):
        return False
    return run_launching(summary) or active > 0 or (counts["pending"] > 0 and run_started(summary))

def run_active_count(summary: dict[str, Any]) -> int:
    counts = summary["counts"]
    return int(counts["running"] + counts["claimed"] + counts["stale"])

def run_attention(summary: dict[str, Any]) -> bool:
    return (
        run_active_count(summary) > 0
        or run_launching(summary)
        or run_launch_stale(summary)
        or summary["counts"]["fail"] > 0
        or run_queue_requested(summary)
        or run_stopped_incomplete(summary)
    )

def run_queued_sort_key(summary: dict[str, Any]) -> tuple[float, str]:
    value = parse_timestamp_epoch(summary.get("queued_epoch"))
    if value is None:
        value = request_payload_epoch(summary.get("queue"))
    return (value if value is not None else 0.0, str(summary.get("run") or ""))


def run_completed_sort_key(summary: dict[str, Any]) -> tuple[float, str]:
    value = parse_timestamp_epoch(summary.get("completed_epoch"))
    return (-(value if value is not None else 0.0), str(summary.get("run") or ""))


def run_list_sort_key(summary: dict[str, Any]) -> tuple[Any, ...]:
    return run_start_sort_key(summary)


def run_attention_sort_key(summary: dict[str, Any]) -> tuple[Any, ...]:
    return run_start_sort_key(summary)


def run_start_sort_key(summary: dict[str, Any]) -> tuple[int, float, float, str]:
    """Active runs first: those without an ETA yet (just started, mostly short;
    the one started last first), then the one that finishes first, so a
    days-long training is never above a run of minutes; then queued runs in
    queue order; then the rest, newest first."""
    if run_queue_requested(summary):
        queued_epoch, name = run_queued_sort_key(summary)
        return (1, queued_epoch, 0.0, name)

    name = str(summary.get("run") or "")
    newest_first = -(run_start_epoch(summary) or 0.0)
    if run_active_count(summary) > 0 or run_launching(summary):
        eta = run_eta_seconds(summary)
        return (0, eta if eta is not None else -math.inf, newest_first, name)
    return (2, newest_first, 0.0, name)


ETA_FIELD_RE = re.compile(r"^eta~?=(?:(\d+)d)?(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?$")


def run_eta_seconds(summary: dict[str, Any]) -> float | None:
    """The run's remaining time, from its eta= progress field; None while unknown."""
    if not isinstance(summary.get("active"), list):
        return None
    for field in summary_progress_fields(summary):
        match = ETA_FIELD_RE.match(str(field))
        if match and any(match.groups()):
            days, hours, minutes, seconds = (int(value or 0) for value in match.groups())
            return float(days * 86400 + hours * 3600 + minutes * 60 + seconds)
    return None


def run_start_epoch(summary: dict[str, Any]) -> float | None:
    created_epoch = run_created_epoch(summary)
    if created_epoch is not None:
        return created_epoch
    matches = list(re.finditer(r"(\d{8})-(\d{6})(?!\d)", str(summary.get("run") or "")))
    if not matches:
        return None
    try:
        return datetime.datetime.strptime(
            "".join(matches[-1].groups()), "%Y%m%d%H%M%S"
        ).timestamp()
    except ValueError:
        return None

def run_state(summary: dict[str, Any]) -> str:
    if run_queue_stalled(summary):
        return "stalled"
    if run_queued(summary):
        return "queued"
    if run_stopped(summary) and run_active_count(summary) > 0:
        return "stopping"
    if run_current(summary):
        return "current"
    if run_failed(summary):
        return "failed"
    if run_done(summary):
        return "done"
    if run_stopped(summary):
        return "stopped"
    return "empty"

def run_state_fields(summary: dict[str, Any]) -> list[str]:
    if run_queue_stalled(summary):
        return ["state=stalled"]
    if run_queued(summary):
        return ["state=queued"]
    if run_launch_failed(summary):
        return ["state=launch-stale"]
    if run_stopped(summary) and run_active_count(summary) > 0:
        return ["state=stopping"]
    return []

def filtered_run_summaries(
    summaries: list[dict[str, Any]],
    filter_name: str | None,
    *,
    include_started_pending: bool = False,
) -> list[dict[str, Any]]:
    if filter_name == "done":
        return sorted((item for item in summaries if run_done(item)), key=run_start_sort_key)
    if filter_name in {None, "current"}:
        filtered = [
            item for item in summaries
            if run_attention(item) or (include_started_pending and run_current(item))
        ]
        return sorted(filtered, key=run_start_sort_key)
    if filter_name == "all":
        return sorted(summaries, key=run_start_sort_key)
    if filter_name == "failed":
        return sorted((item for item in summaries if run_failed(item)), key=run_start_sort_key)
    return summaries

def compact_count(value: int) -> str:
    if value >= 1_000_000:
        text = f"{value / 1_000_000:.1f}".rstrip("0").rstrip(".")
        return f"{text}m"
    if value >= 10_000:
        return f"{value // 1000}k"
    return str(value)

def compact_rate(value: float) -> str:
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}".rstrip("0").rstrip(".")

def compact_duration(seconds: float) -> str:
    remaining = max(0, int(round(seconds)))
    minutes, seconds = divmod(remaining, 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    if days:
        return f"{days}d{hours:02d}h"
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def parse_compact_duration(value: str) -> float | None:
    """Parse Bullet's compact duration format, e.g. ``5h10m13s``."""
    parts = re.findall(r"(\d+)([dhms])", value)
    if not parts or "".join(f"{amount}{unit}" for amount, unit in parts) != value:
        return None
    factors = {"d": 86400, "h": 3600, "m": 60, "s": 1}
    return float(sum(int(amount) * factors[unit] for amount, unit in parts))

def progress_eta_seconds(done: Any, total: Any, rate: Any) -> float | None:
    if not isinstance(done, int) or not isinstance(total, int) or total <= 0:
        return None
    if done >= total:
        return None
    if not isinstance(rate, (int, float)) or rate <= 0:
        return None
    return max(0.0, (total - done) / float(rate))

def eta_field(seconds: float, *, unknown_when_elapsed: bool = False, estimated: bool = False) -> str:
    key = "eta~" if estimated else "eta"
    if seconds <= 0 and unknown_when_elapsed:
        return f"{key}=unknown"
    return f"{key}={compact_duration(max(0.0, seconds))}"

def progress_eta_text(done: Any, total: Any, rate: Any) -> str:
    eta_s = progress_eta_seconds(done, total, rate)
    if eta_s is None:
        return ""
    return eta_field(eta_s)

def progress_data_eta_seconds(data: dict[str, Any], done: Any, total: Any) -> tuple[float, bool] | None:
    eta_s = data.get("eta_s")
    unknown_when_elapsed = bool(data.get("eta_overdue"))
    if isinstance(eta_s, (int, float)):
        seconds = float(eta_s)
        eta_epoch = data.get("eta_epoch")
        if isinstance(eta_epoch, (int, float)):
            seconds -= max(0.0, epoch() - float(eta_epoch))
            unknown_when_elapsed = True
        return seconds, unknown_when_elapsed
    computed = progress_eta_seconds(done, total, data.get("rate"))
    if computed is None:
        return None
    return computed, False

def progress_data_eta_text(data: dict[str, Any], done: Any, total: Any) -> str:
    eta = progress_data_eta_seconds(data, done, total)
    if eta is None:
        return ""
    seconds, unknown_when_elapsed = eta
    return eta_field(seconds, unknown_when_elapsed=unknown_when_elapsed, estimated=bool(data.get("eta_estimate")))


def is_eta_field(field: str) -> bool:
    return str(field).startswith(("eta=", "eta~="))

def parse_timestamp_epoch(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%S%z").timestamp()
    except ValueError:
        return None

def running_elapsed_seconds(payload: dict[str, Any] | None) -> float | None:
    if not isinstance(payload, dict):
        return None
    started_epoch = parse_timestamp_epoch(payload.get("started_epoch"))
    if started_epoch is None:
        started_epoch = parse_timestamp_epoch(payload.get("started_at"))
    if started_epoch is None:
        return None
    elapsed = epoch() - started_epoch
    return elapsed if elapsed > 0 else None

def task_running_payload(manifest: dict[str, Any], task: dict[str, Any]) -> dict[str, Any] | None:
    payload = read_state_json(task_running_path(manifest, task))
    return payload if isinstance(payload, dict) else None

def task_done_payload(manifest: dict[str, Any], task: dict[str, Any]) -> dict[str, Any] | None:
    payload = read_state_json(task_done_path(manifest, task))
    return payload if isinstance(payload, dict) else None


def active_task_log_progress_data(
    manifest: dict[str, Any],
    task: dict[str, Any],
) -> dict[str, Any] | None:
    """Read log progress only when the log belongs to the current attempt."""
    log_path = task_log_path(manifest, task)
    claim = read_state_json(task_claim_path(manifest, task))
    running = read_state_json(task_running_path(manifest, task))
    attempt_started = 0.0
    for payload in (claim, running):
        if not isinstance(payload, dict):
            continue
        value = payload.get("claimed_epoch") or payload.get("started_epoch")
        if isinstance(value, (int, float)):
            attempt_started = max(attempt_started, float(value))
        timestamp = parse_timestamp_epoch(payload.get("started_at"))
        if timestamp is not None:
            attempt_started = max(attempt_started, timestamp)
    try:
        if attempt_started and log_path.stat().st_mtime + 1.0 < attempt_started:
            return None
    except OSError:
        return None
    return task_log_progress_data(manifest, task)

def infer_progress_rate(
    progress_data: dict[str, Any] | None,
    running_payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(progress_data, dict):
        return None
    if isinstance(progress_data.get("rate"), (int, float)) and float(progress_data["rate"]) > 0:
        return progress_data
    done = progress_data.get("done")
    if not isinstance(done, int) or done <= 0:
        return progress_data
    elapsed = running_elapsed_seconds(running_payload)
    if elapsed is None:
        return progress_data
    # Count only what this attempt did: a resumed task starts at "start".
    start = progress_data.get("start")
    progressed = done - start if isinstance(start, int) and 0 < start <= done else done
    if progressed <= 0:
        return progress_data
    inferred = dict(progress_data)
    inferred["rate"] = progressed / elapsed
    inferred["text"] = progress_text(inferred)
    return inferred

def calibrated_progress_rate(
    manifest: dict[str, Any],
    worker: str | None,
    worker_id: str | None,
    fallback_rate: float | None,
) -> float | None:
    try:
        from .chunking import (
            adaptive_worker_cached_throughput,
        )
        from .calibration import adaptive_template_parameters

        params = adaptive_template_parameters(manifest)
        cached_rate = (
            None
            if params.get("__forge_work_unit")
            else adaptive_worker_cached_throughput(
                manifest,
                worker=worker,
                worker_id=worker_id,
            )
        )
    except (OSError, SystemExit, ValueError):
        cached_rate = None
    if isinstance(cached_rate, (int, float)) and cached_rate > 0:
        return float(cached_rate)
    if isinstance(fallback_rate, (int, float)) and fallback_rate > 0:
        return float(fallback_rate)
    return None

def stabilize_progress_eta(
    progress_data: dict[str, Any] | None,
    calibrated_rate: float | None,
) -> dict[str, Any] | None:
    if not isinstance(progress_data, dict):
        return progress_data
    if not isinstance(calibrated_rate, (int, float)) or calibrated_rate <= 0:
        return progress_data
    done = progress_data.get("done")
    total = progress_data.get("total")
    observed_rate = progress_data.get("rate")
    if (
        not isinstance(done, int)
        or done <= 0
        or not isinstance(total, int)
        or total <= 0
        or done >= total
        or not isinstance(observed_rate, (int, float))
        or observed_rate <= 0
    ):
        return progress_data

    warmup_units = adaptive_rate_warmup_units(total)
    if done >= warmup_units:
        return progress_data

    eta_rate = adaptive_blended_throughput(
        float(calibrated_rate),
        float(observed_rate),
        observed_units=done,
        warmup_units=warmup_units,
    )
    eta_s = progress_eta_seconds(done, total, eta_rate)
    if eta_s is None:
        return progress_data
    stabilized = dict(progress_data)
    stabilized["eta_s"] = eta_s
    stabilized["eta_estimate"] = True
    stabilized["eta_calibrated"] = True
    stabilized["text"] = progress_text(stabilized)
    return stabilized

def progress_output_rate(progress_data: dict[str, Any] | None, elapsed_s: float | None) -> float | None:
    if not isinstance(progress_data, dict) or elapsed_s is None or elapsed_s <= 0:
        return None
    output = progress_data.get("output")
    if not isinstance(output, int) or output <= 0:
        return None
    return output / elapsed_s

def progress_data_with_global_position(
    progress_data: dict[str, Any] | None,
    *,
    unit: str,
    offset: int,
    total: int,
) -> dict[str, Any] | None:
    if not isinstance(progress_data, dict):
        return None
    done = progress_data.get("done")
    if not isinstance(done, int):
        return progress_data
    data = dict(progress_data)
    data["global_done"] = min(total, max(0, offset + done))
    data["global_total"] = total
    if not data.get("unit"):
        data["unit"] = unit
    return data

def progress_config_unit_total(task: dict[str, Any]) -> tuple[str, int] | None:
    progress_config = task.get("progress")
    if not isinstance(progress_config, dict):
        return None
    unit = str(progress_config.get("unit") or "").strip()
    total = progress_config.get("total")
    # A label task with an unlimited input explicitly has no bounded record
    # total.  Its template split is a queueing hint, not a progress target;
    # showing an ETA from it is actively misleading.
    if unit == "records" and "--max-records 0" in str(task.get("command") or ""):
        return None
    if not unit or not isinstance(total, int) or total <= 0:
        return None
    return unit, total

def fallback_progress_data(
    unit: str,
    total: int,
    rate: float | None,
    elapsed_s: float | None = None,
) -> dict[str, Any] | None:
    if not rate or rate <= 0:
        return None
    data: dict[str, Any] = {
        "kind": "metadata",
        "done": 0,
        "total": total,
        "unit": unit,
        "eta_estimate": True,
        "fallback_estimate": True,
    }
    full_eta = progress_eta_seconds(0, total, rate)
    if full_eta is not None:
        data["eta_s"] = full_eta
    return normalize_progress_data(data)

def progress_text(data: dict[str, Any]) -> str:
    if data.get("kind") == "subtask":
        done = data.get("done")
        total = data.get("total")
        done_text = str(done) if isinstance(done, int) else "?"
        total_text = str(total) if isinstance(total, int) and total > 0 else "?"
        parts = [f"subtask={done_text}/{total_text}"]
        if isinstance(done, int) and isinstance(total, int) and total > 0 and done >= total:
            parts.append("finalizing")
            return ", ".join(parts)
        eta = progress_data_eta_text(data, done, total)
        if eta:
            parts.append(eta)
        return ", ".join(parts)

    done = data.get("done")
    total = data.get("total")
    unit = str(data.get("unit") or "").strip()
    output = data.get("output")
    output_unit = str(data.get("output_unit") or "output").strip() or "output"

    if isinstance(done, int) and isinstance(total, int) and total > 0:
        main = f"{compact_count(done)}/{compact_count(total)}"
    elif isinstance(done, int):
        main = f"~{compact_count(done)}"
    else:
        main = ""
    if main and unit:
        main = f"{unit}={main}"

    parts = [main] if main else []
    if isinstance(output, int):
        parts.append(f"{output_unit}={compact_count(output)}")
    fields = data.get("fields")
    if isinstance(fields, dict):
        for key, value in fields.items():
            parts.append(f"{key}={value}")
    if isinstance(done, int) and isinstance(total, int) and total > 0 and done >= total:
        parts.append("finalizing")
        return ", ".join(parts)
    eta = progress_data_eta_text(data, done, total)
    if eta:
        parts.append(eta)
    return ", ".join(parts)


def summary_kind(summary: dict[str, Any]) -> str:
    metadata = summary.get("metadata")
    if isinstance(metadata, dict) and metadata.get("kind"):
        return str(metadata["kind"]).lower()
    manifest = summary.get("manifest_payload")
    return str(manifest.get("kind") or "").lower() if isinstance(manifest, dict) else ""


RATE_MIN_ITERATIONS = 20
RATE_MIN_SECONDS = 180


def recent_iteration_rate(history: Path, done: float) -> float | None:
    """Iterations per second over the latest stretch long enough to tell.

    Results arrive in bursts, so the gaps between single ones, which the run's
    own average is made of, let the ETA jump by half.
    """
    try:
        lines = history.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    now = epoch()
    for line in reversed(lines):
        try:
            point = json.loads(line)
            seconds, iterations = now - float(point["epoch"]), done - float(point["x"])
        except (ValueError, KeyError, TypeError):
            continue
        if seconds >= RATE_MIN_SECONDS and iterations >= RATE_MIN_ITERATIONS:
            return iterations / seconds
    return None


def spsa_summary_progress(summary: dict[str, Any]) -> str:
    if summary_kind(summary) != "spsa":
        return ""
    manifest = summary.get("manifest_payload")
    if not isinstance(manifest, dict):
        progress = str(summary.get("progress") or "")
        if progress.startswith("progress=iterations="):
            return progress
        return ""
    config = manifest.get("spsa")
    if not isinstance(config, dict):
        return ""

    manifest_path = summary.get("manifest")
    if isinstance(manifest_path, str) and manifest_path:
        state_path = Path(manifest_path).parent / "spsa-state.json"
    else:
        state_path = expand_path(str(config.get("state") or ""))
    state = read_state_json(state_path)
    if not isinstance(state, dict) or state.get("run") != manifest.get("name"):
        return ""

    start = int(state.get("start_iteration", config.get("start_iteration", 0)))
    total = int(state.get("iterations", config.get("iterations", 0)))
    tickets = max(1, int(state.get("iteration_tickets", config.get("iteration_tickets", 1))))
    done = min(total, max(0, int(state.get("k", start)) - start) // tickets)
    parts = [f"iterations={done}/{total}"]

    iteration_seconds = state.get("iteration_seconds_ema")
    rate = recent_iteration_rate(state_path.parent / "state" / "progress-history.jsonl",
                                 (int(state.get("k", start)) - start) / tickets)
    if rate is None and isinstance(iteration_seconds, (int, float)) and iteration_seconds > 0:
        rate = 1.0 / float(iteration_seconds)
    if rate is None:
        rates = active_task_rates(summary)
        rate = min(rates) if rates else None
    eta = progress_eta_text(done, total, rate)
    if eta:
        parts.append(eta)
    return f"progress={', '.join(parts)}"


def run_created_epoch(summary: dict[str, Any]) -> float | None:
    created_at = summary.get("created_at")
    manifest_payload = summary.get("manifest_payload")
    if isinstance(manifest_payload, dict) and isinstance(manifest_payload.get("created_at"), str):
        created_at = manifest_payload["created_at"]
    return parse_timestamp_epoch(created_at)

def run_cumulative_rate(summary: dict[str, Any], done: float) -> float | None:
    if done <= 0:
        return None
    created_epoch = run_created_epoch(summary)
    if created_epoch is None:
        return None
    elapsed = epoch() - created_epoch
    if elapsed <= 0:
        return None
    return done / elapsed

def summary_progress(summary: dict[str, Any]) -> str:
    if progress := spsa_summary_progress(summary):
        return progress
    # A train-dist run has one rank per host, every rank on the same superbatch.
    multi_rank_train = summary_kind(summary) == "train" and (parse_int(summary.get("tasks")) or 0) > 1
    if summary_kind(summary) == "distributed-train" or multi_rank_train:
        ranks = [
            row.get("progress_data")
            for row in summary.get("active", [])
            if row.get("state") == "running" and isinstance(row.get("progress_data"), dict)
        ]
        ranks = [data for data in ranks if isinstance(data.get("done"), int)]
        if ranks:
            # Every rank executes the same local schedule. Summing their
            # superbatches makes a fictional 75k-superbatch run; the slowest
            # rank determines when the synchronized job actually completes.
            done = min(int(data["done"]) for data in ranks)
            totals = [
                int(data["total"])
                for data in ranks
                if isinstance(data.get("total"), int) and int(data["total"]) > 0
            ]
            parts = [
                f"superbatches={compact_count(done)}/{compact_count(min(totals))}"
                if totals else f"superbatches=~{compact_count(done)}"
            ]
            known = [
                item
                for data in ranks
                if (item := progress_data_eta_seconds(data, data.get("done"), data.get("total"))) is not None
            ]
            if known:
                seconds, overdue = max(known, key=lambda item: item[0])
                parts.append(eta_field(seconds, unknown_when_elapsed=overdue))
            return f"progress={', '.join(parts)}"
    subtask_done = 0
    subtask_total = 0
    subtask_rate = 0.0
    subtask_count = 0
    subtask_known_total = True
    subtask_known_rate = True
    counts = summary.get("counts", {})
    running_count = int(counts.get("running") or 0)
    waiting_count = sum(int(counts.get(name) or 0) for name in ("pending", "claimed", "stale"))
    by_unit: dict[str, dict[str, Any]] = {}
    outputs: dict[str, int] = {}
    etas: list[str] = []

    def append_aggregate_eta(done: Any, total: Any, rate: Any, active_etas: list[tuple[float, bool]]) -> None:
        aggregate_eta = progress_eta_seconds(done, total, rate)
        max_active_eta = max(active_etas, key=lambda item: item[0]) if active_etas else None
        if aggregate_eta is not None:
            unknown_when_elapsed = False
            if max_active_eta is not None:
                active_eta, active_unknown_when_elapsed = max_active_eta
                if active_unknown_when_elapsed and active_eta <= 0:
                    aggregate_eta = 0.0
                    unknown_when_elapsed = True
                elif not waiting_count and (active_eta > aggregate_eta or len(active_etas) >= running_count):
                    # Nothing waits: the run ends when its slowest task does.
                    # With every running task's own ETA known (a trainer's),
                    # that beats a rate averaged since the start.
                    aggregate_eta = active_eta
                    unknown_when_elapsed = active_unknown_when_elapsed
            etas.append(eta_field(aggregate_eta, unknown_when_elapsed=unknown_when_elapsed))
        elif max_active_eta is not None:
            active_eta, active_unknown_when_elapsed = max_active_eta
            etas.append(eta_field(active_eta, unknown_when_elapsed=active_unknown_when_elapsed))

    for row in summary["active"]:
        if row.get("state", "running") != "running":
            continue
        data = row.get("progress_data")
        if isinstance(data, dict) and data.get("kind") == "metadata":
            done = data.get("done")
            if isinstance(done, int):
                unit = str(data.get("unit") or "items")
                bucket = by_unit.setdefault(
                    unit,
                    {
                        "done": 0,
                        "total": 0,
                        "rate": 0.0,
                        "count": 0,
                        "all_total": True,
                        "all_rate": True,
                        "etas": [],
                    },
                )
                bucket["count"] += 1
                bucket["done"] += done
                total = data.get("total")
                if isinstance(total, int) and total > 0:
                    bucket["total"] += total
                else:
                    bucket["all_total"] = False
                rate = data.get("calibrated_rate", data.get("rate"))
                if isinstance(rate, (int, float)) and rate > 0:
                    bucket["rate"] += float(rate)
                else:
                    bucket["all_rate"] = False
                eta = progress_data_eta_seconds(data, done, total)
                if eta is not None:
                    bucket["etas"].append(eta)
            continue
        if isinstance(data, dict) and data.get("kind") == "subtask":
            done = data.get("done")
            total = data.get("total")
            if isinstance(done, int):
                subtask_count += 1
                subtask_done += done
                if isinstance(total, int) and total > 0:
                    subtask_total += total
                else:
                    subtask_known_total = False
                rate = data.get("rate")
                if isinstance(rate, (int, float)) and rate > 0:
                    subtask_rate += float(rate)
                else:
                    subtask_known_rate = False
                continue

    parts: list[str] = []
    rates: list[str] = []
    if subtask_done or subtask_total:
        total = str(subtask_total) if subtask_known_total and subtask_total > 0 else "?"
        text = f"subtask={subtask_done}/{total}"
        if (
            subtask_known_total and subtask_known_rate and subtask_count == running_count
            and waiting_count == 0
        ):
            eta = progress_eta_text(subtask_done, subtask_total, subtask_rate)
            if eta:
                etas.append(eta)
        parts.append(text)
    emitted_units: set[str] = set()
    for unit, bucket in sorted(by_unit.items()):
        emitted_units.add(unit)
        active_done = int(bucket["done"])
        active_total = int(bucket["total"])
        total_work = summary.get("progress_totals", {}).get(unit)
        done_work = summary.get("progress_done", {}).get(unit, 0)
        # Detect scale mismatch: task config uses total=1 per task as a
        # placeholder, but active tasks report actual item counts (e.g.
        # 40 PGN files per task). When active_done alone exceeds
        # total_work, the totals are in different scales and can't be
        # combined. Estimate from active task data scaled by task counts.
        counts = summary.get("counts", {})
        total_tasks = sum(
            int(counts.get(s) or 0)
            for s in ("done", "running", "claimed", "stale", "pending", "fail")
        )
        done_tasks = int(counts.get("done") or 0)
        active_count = max(1, int(bucket["count"]))
        scale_mismatch = (
            isinstance(total_work, int)
            and total_work > 0
            and bucket["all_total"]
            and active_total > 0
            and active_done > total_work
        )
        if scale_mismatch and total_tasks > 0:
            avg_per_task = active_total / active_count
            est_total = int(total_tasks * avg_per_task)
            est_done = int(done_tasks * avg_per_task) + active_done
            done = min(est_total, est_done)
            text = f"{unit}={compact_count(done)}/{compact_count(est_total)}"
            eta_rate = float(bucket["rate"]) if isinstance(bucket["rate"], (int, float)) and bucket["rate"] > 0 else 0.0
            if eta_rate > 0:
                append_aggregate_eta(done, est_total, eta_rate, bucket["etas"])
                rates.append(f"rate={compact_rate_per_second(eta_rate)}")
            parts.append(text)
        elif isinstance(total_work, int) and total_work > 0:
            done = min(total_work, int(done_work) + active_done)
            text = f"{unit}={compact_count(done)}/{compact_count(total_work)}"
            cumulative_rate = run_cumulative_rate(summary, float(done))
            recent_rate = None
            manifest = summary.get("manifest_payload")
            if isinstance(manifest, dict):
                recent_rate = recent_progress_rate(manifest, unit=unit)
            # Prefer the active processes' throughput (see process_throughput),
            # then a trailing-window rate, over the run's lifetime average,
            # which stays skewed for a long time by any past downtime
            # (crashes, stalls, idle periods) even after the run has fully
            # recovered. Fall back to the lifetime average (not the raw
            # active-worker rate) so a single noisy fresh shard can't
            # dominate the ETA.
            throughput = (summary.get("throughput") or {}).get(unit)
            if isinstance(throughput, (int, float)) and throughput > 0:
                eta_rate = throughput
            elif isinstance(recent_rate, (int, float)) and recent_rate > 0:
                eta_rate = recent_rate
            elif cumulative_rate is not None:
                eta_rate = cumulative_rate
            else:
                eta_rate = bucket["rate"]
            if not isinstance(eta_rate, (int, float)):
                eta_rate = 0.0
            if eta_rate > 0:
                append_aggregate_eta(done, total_work, eta_rate, bucket["etas"])
                rates.append(f"rate={compact_rate_per_second(eta_rate)}")
            elif waiting_count == 0 and bucket["etas"]:
                append_aggregate_eta(done, total_work, eta_rate, bucket["etas"])
            parts.append(text)
        elif bucket["all_total"] and active_total > 0:
            text = f"{unit}={compact_count(active_done)}/{compact_count(active_total)}"
            if waiting_count == 0 and bucket["etas"] and len(bucket["etas"]) >= running_count:
                # Every running task knows its own ETA (a trainer's): the
                # slowest one is the run's.
                seconds, overdue = max(bucket["etas"], key=lambda item: item[0])
                etas.append(eta_field(seconds, unknown_when_elapsed=overdue))
            elif (
                bucket["all_rate"] and bucket["count"] == running_count
                and waiting_count == 0
            ):
                eta = progress_eta_text(active_done, active_total, bucket["rate"])
                if eta:
                    etas.append(eta)
            elif bucket["all_rate"] and bucket["rate"] > 0:
                append_aggregate_eta(active_done, active_total, bucket["rate"], bucket["etas"])
            parts.append(text)
        else:
            parts.append(f"{unit}=~{compact_count(active_done)}")
    progress_totals = summary.get("progress_totals", {})
    progress_done = summary.get("progress_done", {})
    if isinstance(progress_totals, dict) and isinstance(progress_done, dict):
        for unit, total_work in sorted(progress_totals.items()):
            unit = str(unit)
            if unit in emitted_units or not isinstance(total_work, int) or total_work <= 0:
                continue
            done_work = progress_done.get(unit, 0)
            done = int(done_work) if isinstance(done_work, int) else 0
            done = min(total_work, max(0, done))
            parts.append(f"{unit}={compact_count(done)}/{compact_count(total_work)}")
    if not outputs:
        summary_outputs = summary.get("progress_outputs", {})
        if isinstance(summary_outputs, dict):
            outputs = {
                str(output_unit): value
                for output_unit, value in summary_outputs.items()
                if isinstance(value, int)
            }
    for output_unit, value in sorted(outputs.items()):
        parts.append(f"{output_unit}={compact_count(value)}")
    parts.extend(sprt_aggregate_fields(summary))
    parts.extend(rates)
    # A labeling run, or a run whose tasks report no progress of their own
    # (a batch of short game tasks): its ETA is from the done tasks' rate.
    # Without one it would sort below a days-long training on the dashboard.
    if (summary_kind(summary) == "label" or not emitted_units) and not any(is_eta_field(eta) for eta in etas):
        estimate = unbounded_label_eta_seconds(summary, any_kind=True)
        if estimate is not None:
            etas.append(eta_field(estimate, estimated=True))
    parts.extend(etas)
    return f"progress={', '.join(parts)}" if parts else ""


def unbounded_label_eta_seconds(summary: dict[str, Any], *, any_kind: bool = False) -> float | None:
    """Estimate completion time from observed completed-shard throughput."""
    if summary_kind(summary) != "label" and not any_kind:
        return None
    counts = summary.get("counts")
    total_tasks = summary.get("tasks")
    completion_rate = summary.get("observed_task_rate_per_second")
    if not isinstance(counts, dict) or not isinstance(total_tasks, int) or total_tasks <= 0:
        return None
    if not isinstance(completion_rate, (int, float)) or completion_rate <= 0:
        return None
    done = int(counts.get("done") or 0)
    remaining = total_tasks - done
    if remaining <= 0:
        return None
    return remaining / float(completion_rate)


def completed_task_rate_per_second(
    completion_epochs: list[float],
    *,
    now_epoch: float | None = None,
) -> float | None:
    """Return historical completed-task throughput from completion markers."""
    epochs = sorted(float(value) for value in completion_epochs if float(value) > 0)
    if len(epochs) < 2:
        return None
    end_epoch = epoch() if now_epoch is None else float(now_epoch)
    elapsed = end_epoch - epochs[0]
    if elapsed <= 0:
        return None
    return len(epochs) / elapsed

def worker_group_name(worker: str) -> str:
    name = worker.strip() or "unknown"
    if name.lower() in {"localhost", "127.0.0.1", "::1"}:
        name = socket.gethostname()
    hash_slot = re.fullmatch(r"(.+)#\d+", name)
    if hash_slot:
        return hash_slot.group(1)
    for pattern in (r"(.+)-slot\d+", r"(.+)-extra-\d+", r"(.+)-reclaim-\d+"):
        match = re.fullmatch(pattern, name)
        if match:
            return match.group(1)
    return name

def worker_id_sort_key(worker_id: str) -> tuple[str, int, str]:
    name = str(worker_id or "").strip()
    slot = re.search(r"(?:#|-slot|-extra-|-reclaim-)(\d+)$", name)
    return (worker_group_name(name), int(slot.group(1)) if slot else 0, name)

def active_worker_metrics(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    workers: dict[str, dict[str, Any]] = {}
    for row in summary["active"]:
        if row.get("state") == "stale":
            continue
        worker = worker_group_name(str(row.get("worker") or "unknown"))
        output_metric = summary.get("worker_outputs", {}).get(worker, {})
        rate_metric = summary.get("worker_rates", {}).get(worker, 0.0)
        entry = workers.setdefault(
            worker,
            {
                "worker": worker,
                "tasks": 0,
                "output": int(output_metric.get("output", 0)) if isinstance(output_metric, dict) else 0,
                "output_seen": bool(output_metric.get("output_seen")) if isinstance(output_metric, dict) else False,
                "rate": float(rate_metric) if isinstance(rate_metric, (int, float)) else 0.0,
                "progress_done": 0,
                "progress_rate": 0.0,
                "progress_rate_seen": False,
                "progress_unit": "",
            },
        )
        entry["tasks"] += 1
        data = row.get("progress_data")
        if isinstance(data, dict) and data.get("kind") == "metadata":
            done = data.get("done")
            if isinstance(done, int):
                entry["progress_done"] += done
            unit = str(data.get("unit") or "").strip()
            if unit:
                if not entry["progress_unit"]:
                    entry["progress_unit"] = unit
                elif entry["progress_unit"] != unit:
                    entry["progress_unit"] = "items"
            rate = data.get("rate")
            if isinstance(rate, (int, float)) and rate > 0:
                entry["progress_rate"] += float(rate)
                entry["progress_rate_seen"] = True
    return workers

def compact_rate_per_second(value: float) -> str:
    return f"{compact_rate(value)}/s"

def active_task_rates(summary: dict[str, Any]) -> list[float]:
    rates: list[float] = []
    for row in summary.get("active", []):
        if row.get("state") == "stale":
            continue
        data = row.get("progress_data")
        rate = (
            data.get("calibrated_rate", data.get("rate"))
            if isinstance(data, dict) and data.get("kind") == "metadata"
            else None
        )
        if isinstance(rate, (int, float)) and rate > 0:
            rates.append(float(rate))
    return rates

def run_speedup_value(summary: dict[str, Any]) -> float | None:
    if summary_kind(summary) == "spsa":
        return None
    rates = active_task_rates(summary)
    if not rates:
        return None
    baseline = max(rates)
    return sum(rates) / baseline if baseline > 0 else None

def active_worker_summary(summary: dict[str, Any]) -> str:
    metrics = active_worker_metrics(summary)
    if not metrics:
        return ""
    values = list(metrics.values())
    output_values = [metric for metric in values if bool(metric.get("output_seen"))]
    rate_values = [metric for metric in values if bool(metric.get("progress_rate_seen"))]
    prefer_rates = str((summary.get("metadata") or {}).get("kind") or "").lower() == "label"
    if prefer_rates and len(rate_values) > 1:
        total_rate = sum(float(metric.get("progress_rate", 0.0)) for metric in rate_values)
        parts = [f"workers={len(values)}"]
        if output_values:
            parts.append(f"output={compact_count(sum(int(metric['output']) for metric in values))}")
        parts.append(f"rate={compact_rate_per_second(total_rate)}")
        ordered = sorted(rate_values, key=lambda metric: (float(metric["progress_rate"]), str(metric["worker"])))
        max_rate = float(ordered[-1]["progress_rate"])
        parts.append(f"min={str(ordered[0]['worker'])}:{compact_rate_per_second(float(ordered[0]['progress_rate']))}")
        parts.append(f"max={str(ordered[-1]['worker'])}:{compact_rate_per_second(max_rate)}")
        return " ".join(parts)
    if output_values:
        total_output = sum(int(metric["output"]) for metric in values)
        if len(values) == 1:
            return f"output={compact_count(total_output)}"
        parts = [f"workers={len(values)}", f"output={compact_count(total_output)}"]
        ordered = sorted(values, key=lambda metric: (int(metric["output"]), str(metric["worker"])))
        max_output = int(ordered[-1]["output"])
        parts.append(f"min={str(ordered[0]['worker'])}:{compact_count(int(ordered[0]['output']))}")
        parts.append(f"max={str(ordered[-1]['worker'])}:{compact_count(max_output)}")
        return " ".join(parts)

    if not rate_values:
        return ""
    if len(values) == 1:
        return ""
    total_rate = sum(float(metric.get("progress_rate", 0.0)) for metric in rate_values)
    parts = [f"workers={len(values)}", f"rate={compact_rate_per_second(total_rate)}"]
    ordered = sorted(rate_values, key=lambda metric: (float(metric["progress_rate"]), str(metric["worker"])))
    max_rate = float(ordered[-1]["progress_rate"])
    parts.append(f"min={str(ordered[0]['worker'])}:{compact_rate_per_second(float(ordered[0]['progress_rate']))}")
    parts.append(f"max={str(ordered[-1]['worker'])}:{compact_rate_per_second(max_rate)}")
    return " ".join(parts)

def active_worker_summary_payload(summary: dict[str, Any]) -> dict[str, Any]:
    metrics = active_worker_metrics(summary)
    if not metrics:
        return {}
    values = list(metrics.values())
    rate_values = [metric for metric in values if bool(metric.get("progress_rate_seen"))]
    prefer_rates = str((summary.get("metadata") or {}).get("kind") or "").lower() == "label"
    payload: dict[str, Any] = {
        "workers": len(values),
        "tasks": sum(int(metric.get("tasks", 0)) for metric in values),
    }
    if any(bool(metric.get("output_seen")) for metric in values):
        total_output = sum(int(metric["output"]) for metric in values)
        payload["output"] = total_output
        payload["output_text"] = compact_count(total_output)
        if len(values) > 1:
            ordered = sorted(values, key=lambda metric: (int(metric["output"]), str(metric["worker"])))
            payload["min"] = {
                "worker": str(ordered[0]["worker"]),
                "output": int(ordered[0]["output"]),
                "output_text": compact_count(int(ordered[0]["output"])),
            }
            payload["max"] = {
                "worker": str(ordered[-1]["worker"]),
                "output": int(ordered[-1]["output"]),
                "output_text": compact_count(int(ordered[-1]["output"])),
            }
        if prefer_rates and len(rate_values) > 1:
            total_rate = sum(float(metric.get("progress_rate", 0.0)) for metric in rate_values)
            ordered = sorted(rate_values, key=lambda metric: (float(metric["progress_rate"]), str(metric["worker"])))
            max_rate = float(ordered[-1]["progress_rate"])
            payload["rate"] = total_rate
            payload["rate_name"] = "rate"
            payload["rate_text"] = compact_rate_per_second(total_rate)
            payload["min_rate"] = {
                "worker": str(ordered[0]["worker"]),
                "rate": float(ordered[0]["progress_rate"]),
                "rate_text": compact_rate_per_second(float(ordered[0]["progress_rate"])),
            }
            payload["max_rate"] = {
                "worker": str(ordered[-1]["worker"]),
                "rate": max_rate,
                "rate_text": compact_rate_per_second(max_rate),
            }
    elif any(bool(metric.get("progress_rate_seen")) for metric in values):
        rate_values = [metric for metric in values if bool(metric.get("progress_rate_seen"))]
        total_rate = sum(float(metric.get("progress_rate", 0.0)) for metric in rate_values)
        payload["rate"] = total_rate
        payload["rate_name"] = "rate"
        payload["rate_text"] = compact_rate_per_second(total_rate)
        if len(values) > 1:
            ordered = sorted(rate_values, key=lambda metric: (float(metric["progress_rate"]), str(metric["worker"])))
            payload["min_rate"] = {
                "worker": str(ordered[0]["worker"]),
                "rate": float(ordered[0]["progress_rate"]),
                "rate_text": compact_rate_per_second(float(ordered[0]["progress_rate"])),
            }
            payload["max_rate"] = {
                "worker": str(ordered[-1]["worker"]),
                "rate": float(ordered[-1]["progress_rate"]),
                "rate_text": compact_rate_per_second(float(ordered[-1]["progress_rate"])),
            }
    speedup = run_speedup_value(summary)
    if speedup is not None:
        payload["speedup"] = round(speedup, 3)
        payload["speedup_text"] = f"{speedup:.1f}x"
    return payload

def run_speedup_field(summary: dict[str, Any]) -> str:
    metrics = active_worker_metrics(summary)
    if len(metrics) <= 1:
        return ""
    speedup = run_speedup_value(summary)
    return f"speedup={speedup:.1f}x" if speedup is not None else ""

def command_display_word(value: Any) -> str:
    text = str(value)
    if "~" in text and not any(char.isspace() for char in text):
        return text
    if re.fullmatch(r"\$[A-Za-z_][A-Za-z0-9_]*(?:[/:._A-Za-z0-9{}+-].*)?", text):
        return text
    if re.fullmatch(r"\{[A-Za-z_][A-Za-z0-9_]*\}", text):
        return text
    return shlex.quote(text)

def command_display_join(parts: list[str]) -> str:
    return " ".join(command_display_word(part) for part in parts if str(part))

def template_command_group(manifest: dict[str, Any]) -> dict[str, Any] | None:
    template = manifest.get("template")
    if not isinstance(template, dict):
        return None
    template_name = str(template.get("name") or "").strip()
    parameters = template.get("parameters")
    if not template_name or not isinstance(parameters, dict):
        return None
    parts = ["forge", template_name] if template_name == "sprt" else ["forge", "run", template_name]
    extra_args: list[str] = []
    for key, value in parameters.items():
        name = str(key)
        if name.endswith("_extra_args") and isinstance(value, list):
            extra_args.extend(str(item) for item in value if str(item))
            continue
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            if value:
                parts.append(flag)
            continue
        if isinstance(value, list):
            for item in value:
                if item is not None and str(item):
                    parts.extend([flag, str(item)])
            continue
        if value is not None and str(value):
            parts.extend([flag, str(value)])
    parts.extend(extra_args)
    label = " ".join(parts[:2]) if template_name == "sprt" else " ".join(parts[:3])
    return {"label": label, "count": 1, "command": command_display_join(parts)}

def display_task_command(command: str) -> str:
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        parts = list(lexer)
    except ValueError:
        return command
    if parts and parts[0].rsplit("/", 1)[-1] != "sprt":
        for index, part in enumerate(parts):
            if part.rsplit("/", 1)[-1] == "sprt":
                end = len(parts)
                for offset, item in enumerate(parts[index + 1:], start=index + 1):
                    if item in {";", "&&", "||"}:
                        end = offset
                        break
                parts = parts[index:end]
                break
    if not parts or parts[0].rsplit("/", 1)[-1] != "sprt":
        return command
    kept: list[str] = []
    skip_next = False
    shard_options = {"--games", "--log-dir", "--name"}
    normalized_options = {"--srand": "{seed}"}
    for part in parts:
        if skip_next:
            skip_next = False
            continue
        if part in shard_options:
            skip_next = True
            continue
        if any(part.startswith(option + "=") for option in shard_options):
            continue
        if part in normalized_options:
            kept.extend([part, normalized_options[part]])
            skip_next = True
            continue
        normalized = False
        for option, value in normalized_options.items():
            if part.startswith(option + "="):
                kept.append(f"{option}={value}")
                normalized = True
                break
        if normalized:
            continue
        kept.append(part)
    return command_display_join(kept)

def command_group_label(manifest: dict[str, Any], task: dict[str, Any]) -> str:
    label = task_display_label(manifest, task) or "task"
    if label.startswith("sprt:"):
        return "sprt"
    return label

def run_command_groups(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    template_group = template_command_group(manifest)
    if template_group is not None:
        return [template_group]
    groups: dict[str, dict[str, Any]] = {}
    for task in manifest.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        command = display_task_command(str(task.get("command") or "").strip())
        if not command:
            continue
        label = command_group_label(manifest, task)
        key = f"{label}\n{command}"
        group = groups.setdefault(
            key,
            {
                "label": label,
                "count": 0,
                "command": command,
            },
        )
        group["count"] = int(group["count"]) + 1
    return list(groups.values())

def status_command_groups(summary: dict[str, Any]) -> list[dict[str, Any]]:
    commands = summary.get("commands")
    if isinstance(commands, list):
        return [item for item in commands if isinstance(item, dict)]
    manifest = summary.get("manifest_payload")
    return run_command_groups(manifest) if isinstance(manifest, dict) else []

def print_status_commands(summary: dict[str, Any], *, indent: str = "") -> None:
    for item in status_command_groups(summary):
        command = str(item.get("command") or "").strip()
        if command:
            print(f"{indent}command: {command}")

def run_status_payload(summary: dict[str, Any]) -> dict[str, Any]:
    if isinstance(summary.get("status_payload"), dict):
        return summary["status_payload"]
    counts = summary["counts"]
    # The recorded result line; apply_correction below marks any correction
    # and keeps this line, so a cleared correction can be taken back.
    fields = run_display_fields(summary, corrected=False)
    active_summary = active_worker_summary(summary)
    active_fields = active_section_fields(summary)
    manifest_payload = summary.get("manifest_payload")
    created_at = summary.get("created_at")
    if isinstance(manifest_payload, dict) and isinstance(manifest_payload.get("created_at"), str):
        created_at = manifest_payload["created_at"]
    payload = {
        key: copy.deepcopy(value)
        for key, value in summary.items()
        if key not in {"manifest_payload", "rows"}
    }
    worker_processes = summary.get("worker_processes", [])
    active_processes = [
        process for process in worker_processes
        if bool(process.get("active"))
    ] if isinstance(worker_processes, list) else []
    active_process_count = (
        len(active_processes)
        if isinstance(worker_processes, list) and worker_processes
        else counts["running"] + counts["claimed"] + counts["stale"]
    )
    payload.update({
        "run": summary["run"],
        "state": run_state(summary),
        "manifest": summary["manifest"],
        "tasks": summary["tasks"],
        "done": counts["done"],
        "running": counts["running"],
        "claimed": counts["claimed"],
        "pending": counts["pending"],
        "fail": counts["fail"],
        "stale": counts["stale"],
        # At today's speed; the eta shown also counts on cloud machines that end earlier.
        "full_eta_s": run_eta_seconds(summary),
        "display": {
            "title": run_title(summary),
            "description": run_description_field(summary),
            "comment": run_comment_field(summary),
            "fields": split_eta_last(fields),
            "active_fields": active_fields,
            "active_summary": active_worker_summary_payload(summary),
            "active_summary_text": active_summary,
            **({
                "progress_fraction": round(frac, 4)
            } if (frac := run_progress_fraction(summary)) is not None else {}),
        },
        "sections": {
            "done": {
                "count": counts["done"],
                "groups": copy.deepcopy(summary["groups"]["done"]),
            },
            "active": {
                "count": active_process_count,
                "tasks": copy.deepcopy(summary["active"]),
                "hosts": copy.deepcopy(summary.get("host_totals", {})),
                "processes": copy.deepcopy(active_processes),
                "fields": active_fields,
                "summary": active_worker_summary_payload(summary),
                "summary_text": active_summary,
            },
            "workers": {
                "count": len(summary.get("worker_processes", [])),
                "processes": copy.deepcopy(summary.get("worker_processes", [])),
            },
            "unassigned": {
                "count": int(summary.get("unassigned_worker_slots") or 0),
                "workers": copy.deepcopy(summary.get("unassigned_workers", [])),
            },
            "pending": {
                "count": counts["pending"],
                "tasks": copy.deepcopy(summary["pending"]),
                "groups": copy.deepcopy(summary.get("pending_groups", {})),
            },
            "fail": {
                "count": counts["fail"],
                "groups": copy.deepcopy(summary["groups"]["fail"]),
            },
            "stale": {
                "count": counts["stale"],
                "groups": copy.deepcopy(summary["groups"]["stale"]),
            },
        },
    })
    # Pending shards are already represented by count/groups. Including every
    # pending task here makes status --json scale with the queue size and is
    # not useful to the normal CLI/API consumers.
    payload["sections"]["pending"].pop("tasks", None)
    if isinstance(created_at, str) and created_at.strip():
        payload["created_at"] = created_at.strip()
    metadata = summary.get("metadata")
    if isinstance(metadata, dict):
        payload.update(metadata)
    progress = summary_progress(summary)
    if progress:
        payload["progress"] = progress
        payload["progress_fields"] = summary_progress_fields(summary)
    if isinstance(manifest_payload, dict):
        commands = run_command_groups(manifest_payload)
        if commands:
            payload["commands"] = commands
    if summary_is_sprt(summary):
        from . import sprt_hosts

        try:
            payload = sprt_hosts.apply_correction(payload)
        except Exception:  # a display aid: never let it break status
            pass
    return payload

def run_title(summary: dict[str, Any]) -> str:
    return f"run={str(summary['run'])}"

# A run's description is one line; longer ones are cut where they are shown.
# (--comment is refused above COMMENT_MAX instead: the user can rephrase it.)
DESCRIPTION_MAX = 120

def run_description_field(summary: dict[str, Any]) -> str:
    metadata = summary.get("metadata")
    if not isinstance(metadata, dict):
        return ""
    description = " ".join(str(metadata.get("description") or "").split())
    if len(description) > DESCRIPTION_MAX:
        description = description[:DESCRIPTION_MAX - 1].rstrip() + "\u2026"
    if description:
        return f"desc={description}"
    return ""

def run_comment_field(summary: dict[str, Any]) -> str:
    metadata = summary.get("metadata")
    if not isinstance(metadata, dict):
        return ""
    comment = with_versions(str(metadata.get("comment") or "").strip())
    if comment:
        return '"' + comment.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return ""

def summary_progress_fields(summary: dict[str, Any]) -> list[str]:
    progress = summary_progress(summary)
    if not progress:
        return []
    if progress.startswith("progress="):
        progress = progress[len("progress="):]
    return [part.strip() for part in progress.split(", ") if part.strip()]

def split_eta_last(fields: list[str]) -> list[str]:
    eta = [field for field in fields if is_eta_field(field)]
    rest = [field for field in fields if not is_eta_field(field)]
    return rest + eta

def sprt_games_per_minute_field(field: str) -> str | None:
    match = re.fullmatch(r"rate=([0-9]+(?:\.[0-9]+)?)/s", field)
    if not match:
        return None
    return f"games/min={compact_rate(float(match.group(1)) * 60.0)}"

def elo_value_color(value: str) -> str:
    try:
        elo = float(value.rstrip("%"))
    except ValueError:
        return "yellow"
    if math.isnan(elo) or elo == 0.0:
        return "yellow"
    return "green" if elo > 0.0 else "red"

def status_field_color(field: str, summary: dict[str, Any] | None = None) -> str | None:
    key, sep, value = field.partition("=")
    if key == "tasks":
        if summary and summary["counts"]["fail"]:
            return "red"
        if summary and run_done(summary):
            return "green"
        return "yellow"
    if key in {"elo", "elo~", "Elo"} and sep:
        return elo_value_color(value)
    if key in {"fail", "stale"}:
        return "red"
    if key in {"active", "claimed", "pending", "running", "state"}:
        return "yellow"
    if key.removesuffix("~") == "eta" and field == f"{key}=unknown":
        return "yellow"
    if key in {"run", "eta", "eta~", "speedup"}:
        return "blue"
    return None

def color_progress_text(text: str, *, color_enabled: bool) -> str:
    fields = [field.strip() for field in text.split(", ")]
    colored: list[str] = []
    for field in fields:
        if field == "finalizing":
            colored.append(colorize(field, "green", enabled=color_enabled))
        elif field.partition("=")[0] in {"elo", "elo~", "Elo"}:
            colored.append(color_status_field(field, color_enabled=color_enabled))
        elif is_eta_field(field) and field.endswith("=unknown"):
            colored.append(color_status_field(field, color_enabled=color_enabled))
        elif is_eta_field(field):
            colored.append(color_status_field(field, color_enabled=color_enabled))
        else:
            colored.append(field)
    return ", ".join(colored)

def color_status_field(
    field: str,
    *,
    summary: dict[str, Any] | None = None,
    color_enabled: bool,
) -> str:
    color = status_field_color(field, summary)
    if not color:
        return field
    if "=" in field:
        key, value = field.split("=", 1)
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            return f'{key}="{colorize(value[1:-1], color, enabled=color_enabled)}"'
        return f"{key}={colorize(value, color, enabled=color_enabled)}"
    return colorize(field, color, enabled=color_enabled)

def color_status_fields(
    fields: list[str],
    *,
    summary: dict[str, Any] | None = None,
    color_enabled: bool,
) -> list[str]:
    return [
        color_status_field(field, summary=summary, color_enabled=color_enabled)
        for field in fields
    ]

def run_progress_fields(summary: dict[str, Any]) -> list[str]:
    fields = summary_progress_fields(summary)
    kind = summary_kind(summary)
    if kind == "spsa":
        return split_eta_last([
            field
            for field in fields
            if is_eta_field(field) or field.startswith("iterations=")
        ])
    if kind == "sprt":
        sprt_fields: list[str] = []
        for field in fields:
            games_per_minute = sprt_games_per_minute_field(field)
            if games_per_minute:
                sprt_fields.append(games_per_minute)
            elif (
                is_eta_field(field)
                or field.startswith("games=")
                or field.split("=", 1)[0] in SPRT_PROGRESS_FIELD_KEYS
            ):
                sprt_fields.append(field)
        return split_eta_last(sprt_fields)
    return split_eta_last(fields)


def run_progress_fraction(summary: dict[str, Any]) -> float | None:
    """Fraction of work done (0–1) based on per-unit totals, or None if unavailable."""
    progress_totals = summary.get("progress_totals")
    progress_done = summary.get("progress_done")
    if not isinstance(progress_totals, dict) or not progress_totals:
        return task_progress_fraction(summary)
    active_by_unit: dict[str, int] = {}
    for row in summary.get("active", []):
        if row.get("state", "running") != "running":
            continue
        data = row.get("progress_data")
        if isinstance(data, dict) and data.get("kind") == "metadata":
            unit = str(data.get("unit") or "")
            done = data.get("done")
            if unit and isinstance(done, int):
                active_by_unit[unit] = active_by_unit.get(unit, 0) + done
    total_weight = 0
    done_weight = 0.0
    for unit, total in progress_totals.items():
        if not isinstance(total, int) or total <= 0:
            continue
        done = int(progress_done.get(unit, 0)) if isinstance(progress_done, dict) else 0
        done += active_by_unit.get(str(unit), 0)
        done = min(total, done)
        total_weight += total
        done_weight += done
    return done_weight / total_weight if total_weight > 0 else None

def task_progress_fraction(summary: dict[str, Any]) -> float | None:
    """Without per-unit totals: done tasks count whole, running ones by their own done/total.

    A training is one task for days; counting finished tasks alone leaves its
    bar at 0 until the end, while its log says superbatches=2350/4000.
    None when no running task reports a total: the task count is used then.
    """
    tasks = parse_int(summary.get("tasks"))
    counts = summary.get("counts")
    if not tasks or tasks <= 0 or not isinstance(counts, dict):
        return None
    partial = 0.0
    measured = False
    for row in summary.get("active", []):
        if row.get("state", "running") != "running":
            continue
        data = row.get("progress_data")
        if not isinstance(data, dict):
            continue
        done, total = parse_float(data.get("done")), parse_float(data.get("total"))
        if done is None or total is None or total <= 0:
            continue
        partial += max(0.0, min(1.0, done / total))
        measured = True
    if not measured:
        return None
    return min(1.0, (int(counts.get("done") or 0) + partial) / tasks)

def sprt_decision_fields(summary: dict[str, Any]) -> list[str]:
    """``H0 accepted`` / ``H1 accepted`` when an SPRT stopped at a bound."""
    stop = summary.get("stop")
    if not isinstance(stop, dict) or stop.get("reason") != "aggregate_sprt_decision":
        return []
    decision = stop.get("decision")
    if isinstance(decision, dict) and decision.get("reason") == SPRT_CHECKPOINT_REASON:
        return [f"sprt=rejected_at_{decision.get('checkpoint')}"]
    side = decision.get("side") if isinstance(decision, dict) else None
    if side not in {"H0", "H1"}:
        return []
    return [f"sprt={side}_accepted"]

def tasks_fields(summary: dict[str, Any]) -> list[str]:
    """``tasks=done/total``; after an SPRT stop the skipped tasks count apart.

    A stop at 2054 games skips the tasks never played: they are done for the
    run, but counting them made ``tasks=4223/5000`` look like progress.
    """
    done = int(summary["counts"]["done"])
    stop = summary.get("stop")
    skipped = int(stop.get("skipped_tasks") or 0) if isinstance(stop, dict) else 0
    if skipped <= 0:
        return [f"tasks={done}/{summary['tasks']}"]
    return [f"tasks={max(0, done - skipped)}/{summary['tasks']}", f"skipped={skipped}"]

def cloud_end_eta(summary: dict[str, Any], field: str) -> str:
    """The ETA when the run's cloud machines end before it does (--for): the rest goes at home speed."""
    from .cloud import cost_records

    match = ETA_FIELD_RE.match(field)
    if not match or not any(match.groups()):
        return field
    live = [item for item in cost_records() if item["live"] and item.get("run") == summary.get("run")]
    if not live or any(item["until"] is None for item in live):
        return field
    days, hours, minutes, seconds = (int(value or 0) for value in match.groups())
    eta = float(days * 86400 + hours * 3600 + minutes * 60 + seconds)
    left = max(0.0, max(item["until"] for item in live) - epoch())
    cloud = {str(item["name"]) for item in live}
    hosts = [worker_group_name(str(row.get("worker") or "")) for row in summary.get("active") or []
             if row.get("state") != "stale"]
    home = sum(host not in cloud for host in hosts)
    if eta <= left or not home or home == len(hosts):
        return field
    # Each process plays about equally fast, at home and in the cloud.
    return eta_field(left + (eta - left) * len(hosts) / home, estimated=field.startswith("eta~"))


def run_display_fields(summary: dict[str, Any], *, corrected: bool = True) -> list[str]:
    counts = summary["counts"]
    progress = run_progress_fields(summary)
    eta = [cloud_end_eta(summary, field) for field in progress if is_eta_field(field)]
    remaining = [field for field in progress if not is_eta_field(field)]
    ordered: list[str] = []
    # draw sits after the rate, apart from the elo statistics.
    for key in ("elo", "ci", "llr", "los", "games", "games/min", "draw"):
        matches = [
            field for field in remaining
            if field.split("=", 1)[0].removesuffix("~") == key
        ]
        ordered.extend(matches)
        remaining = [field for field in remaining if field not in matches]
    fields = [
        *run_state_fields(summary),
        *ordered,
        *sprt_decision_fields(summary),
        *remaining,
        *tasks_fields(summary),
    ]
    if speedup := run_speedup_field(summary):
        fields.append(speedup)
    if counts["fail"]:
        fields.append(f"fail={counts['fail']}")
    if counts["stale"]:
        fields.append(f"stale={counts['stale']}")
    if summary_is_sprt(summary):
        fields = sprt_result_check_fields(summary, fields, corrected=corrected)
    return [*fields, *eta]

def sprt_result_check_fields(summary: dict[str, Any], fields: list[str], *, corrected: bool = True) -> list[str]:
    """An SPRT result line with its host warning and, if ``corrected``, its recorded correction."""
    from . import sprt_hosts

    try:
        if corrected:
            correction = sprt_hosts.sprt_corrections().get(str(summary.get("run") or ""))
            fields = sprt_hosts.corrected_fields(fields, correction)
        manifest = summary.get("manifest")
        if isinstance(manifest, str) and manifest:
            if warning := sprt_hosts.stored_warning_field(Path(manifest).parent):
                fields = [*fields, warning]
    except Exception:  # a display aid: never let it break status
        pass
    return fields

def section_progress_fields(summary: dict[str, Any]) -> list[str]:
    return split_eta_last(summary_progress_fields(summary))

def active_section_fields(summary: dict[str, Any]) -> list[str]:
    run_fields = set(run_progress_fields(summary))
    worker_summary = active_worker_summary(summary)
    if worker_summary:
        worker_fields = worker_summary.split()
        worker_keys = {field.split("=", 1)[0] for field in worker_fields}
        progress_fields = [
            field for field in summary_progress_fields(summary)
            if field not in run_fields and field.split("=", 1)[0] not in worker_keys
        ]
        return split_eta_last([*progress_fields, *worker_fields])
    return [field for field in section_progress_fields(summary) if field not in run_fields]

def format_status_key(key: str, values: list[int | str]) -> str:
    return key

def color_count_line(label: str, count: int, color: str, *, color_enabled: bool) -> str:
    return f"{label}: {colorize(str(count), color, enabled=color_enabled)}"

def color_failure_summary(
    runs: list[dict[str, Any]],
    *,
    color_enabled: bool,
) -> str:
    count = len(runs)
    noun = "run" if count == 1 else "runs"
    run_ids = ", ".join(str(summary["run"]) for summary in runs)
    return (
        f"failed: {colorize(str(count), 'red', enabled=color_enabled)} {noun}"
        f" — {run_ids} (inspect: forge status <run> --verbose)"
    )

def print_run_status(
    summaries: list[dict[str, Any]],
    *,
    color_enabled: bool,
    as_json: bool,
    filter_name: str | None,
    include_started_pending: bool = False,
    collapse_inactive_failures: bool = False,
    show_details: bool = False,
    show_done: bool = False,
    show_commands: bool = False,
    runs_label: str | None = None,
) -> int:
    filtered = filtered_run_summaries(
        summaries,
        filter_name,
        include_started_pending=include_started_pending,
    )
    if as_json:
        collapsed_failures = [
            summary for summary in filtered
            if collapse_inactive_failures and run_failed(summary) and run_active_count(summary) == 0
        ]
        runs_payload = []
        for item in filtered:
            run_payload = run_status_payload(item)
            if run_current(item):
                limits = run_limit_lines(item)
                if limits:
                    run_payload["limits"] = [line.removeprefix("limited: ") for line in limits]
            runs_payload.append(run_payload)
        payload = {
            "runs": runs_payload,
            "collapsed_failures": [str(item["run"]) for item in collapsed_failures],
            "collapsed_failures_count": len(collapsed_failures),
            "host_limits": host_limit_texts(limit_rows := host_limit_rows()),
            "host_limit_rows": limit_rows,
            "speed_runs": speed_run_payloads(),
        }
        print(json.dumps(payload, sort_keys=True))
        return 0 if all(not run_failed(item) for item in filtered) else 1
    if not filtered:
        labels = {
            None: "active",
            "all": "",
            "done": "completed",
            "failed": "failed",
        }
        label = labels.get(filter_name, "")
        qualifier = f"{label} " if label else ""
        print(f"no {qualifier}Forge runs found in {runs_label or runs_dir()}")
        return 0
    collapsed_failures = [
        summary for summary in filtered
        if collapse_inactive_failures and run_failed(summary) and run_active_count(summary) == 0
    ]
    collapsed_ids = {id(summary) for summary in collapsed_failures}
    visible = [
        summary for summary in filtered
        if id(summary) not in collapsed_ids
    ]
    if collapsed_failures:
        print(color_failure_summary(collapsed_failures, color_enabled=color_enabled))
        if visible and show_details:
            print()
    for index, summary in enumerate(visible):
        if show_details and index:
            print()
        counts = summary["counts"]
        active = counts["running"] + counts["claimed"] + counts["stale"]
        if show_details:
            print(color_status_field(run_title(summary), summary=summary, color_enabled=color_enabled))
            if description := run_description_field(summary):
                print(f"  {color_status_field(description, summary=summary, color_enabled=color_enabled)}")
            if comment := run_comment_field(summary):
                print(f"  {color_status_field(comment, summary=summary, color_enabled=color_enabled)}")
            if show_commands:
                print_status_commands(summary, indent="  ")
        if show_details:
            fields = run_display_fields(summary)
        else:
            fields = [
                run_title(summary),
                f"active={active}",
                f"running={counts['running']}",
                f"claimed={counts['claimed']}",
                *section_progress_fields(summary),
                f"fail={counts['fail']}",
                f"pending={counts['pending']}",
                f"stale={counts['stale']}",
            ]
        indent = "  " if show_details else ""
        print(f"{indent}{' '.join(color_status_fields(fields, summary=summary, color_enabled=color_enabled))}")
        if show_details:
            print_status_details(
                summary,
                color_enabled=color_enabled,
                show_done=show_done,
                show_diagnostics=True,
                indent="  ",
            )
    return 0 if all(not run_failed(item) for item in filtered) else 1

def load_run_manifest(run: str | Path) -> tuple[Path, dict[str, Any]]:
    path = run_manifest_path(run)
    if not path.exists():
        raise SystemExit(f"{run}: no Forge run manifest found at {path}")
    return path, load_manifest(path)

def run_summary_for(run: str | Path, *, lease_seconds: int) -> dict[str, Any]:
    path, manifest = load_run_manifest(run)
    summary = status_summary(manifest, lease_seconds=lease_seconds)
    summary["manifest"] = str(path)
    summary["run"] = path.parent.name
    summary["metadata"] = manifest_metadata(manifest)
    annotate_run_ordering(summary, manifest_path=path, manifest=manifest)
    return summary

def replace_resume_count_arg(command: str, count_arg: str, count: int) -> str:
    if not count_arg or any(char.isspace() for char in count_arg):
        raise SystemExit(f"invalid resume count argument: {count_arg!r}")
    pattern = re.compile(
        rf"(?<!\S){re.escape(count_arg)}(?:(?P<equals>=)(?P<equal_value>\S+)|(?P<space>\s+)(?P<value>\S+))"
    )
    matches = list(pattern.finditer(command))
    if len(matches) != 1:
        raise SystemExit(
            f"resume requires exactly one {count_arg} argument; found {len(matches)} in: {command}"
        )
    match = matches[0]
    replacement = f"{count_arg}={count}" if match.group("equals") else f"{count_arg} {count}"
    return command[:match.start()] + replacement + command[match.end():]

def resumed_task_id(root: str, existing: set[str]) -> str:
    sequence = 1
    while True:
        candidate = f"{root}_resume{sequence}"
        if candidate not in existing:
            return candidate
        sequence += 1

def resumed_task_label(label: Any, total: int) -> str | None:
    if label is None:
        return None
    text = str(label)
    if re.search(r":\d+$", text):
        return re.sub(r":\d+$", f":{total}", text)
    return text

def partial_task_done_payload(
    manifest: dict[str, Any],
    task: dict[str, Any],
    *,
    recovered_games: int,
) -> dict[str, Any]:
    finished_at = now()
    outputs = task_outputs(task)
    return {
        "schema": SCHEMA,
        "task": task["id"],
        "index": task.get("index"),
        "host": str(task.get("claim_worker") or socket.gethostname()),
        "platform": platform.platform(),
        "started_at": finished_at,
        "finished_at": finished_at,
        "elapsed_s": 0.0,
        "command": format_command(manifest, task),
        "rc": 0,
        "attempt": 1,
        "log": str(task_log_path(manifest, task)),
        "manifest_sha256": manifest_checksum(manifest),
        "task_execution_sha256": task_execution_checksum(manifest, task),
        "outputs": [file_record(path) for path in outputs],
        "partial_segment": True,
        "recovered_games": recovered_games,
    }

def prepare_run_resume(manifest_path: Path, manifest: dict[str, Any]) -> dict[str, int]:
    incomplete = [task for task in manifest["tasks"] if not task_complete(manifest, task)]
    if not incomplete:
        return {"preserved": 0, "continued": 0}

    history_max = max(
        (int(float(entry["x"])) for entry in load_progress_history(manifest)),
        default=0,
    )
    stop_payload = read_state_json(stop_request_path(manifest))
    stopped_progress = stop_payload.get("task_progress") if isinstance(stop_payload, dict) else None
    if not isinstance(stopped_progress, dict):
        stopped_progress = {}
    stopped_total = 0
    for task in manifest["tasks"]:
        config_total = progress_config_unit_total(task)
        if config_total is None:
            continue
        _unit, total = config_total
        if task_complete(manifest, task):
            stopped_total += total
            continue
        stopped_done = parse_int(stopped_progress.get(str(task["id"]))) or 0
        stopped_total += min(total, max(0, stopped_done))
    resumable = [task for task in incomplete if task_resume_strategy(task) == "split-progress"]
    kind = str(manifest_metadata(manifest).get("kind") or "").lower()
    if not resumable:
        recorded = max(history_max, stopped_total)
        if kind == "sprt" and recorded > 0:
            raise SystemExit(
                f"resume: {manifest_path.parent.name} cannot safely resume: "
                f"{recorded} recorded games have no resumable shard state; restart refused"
            )
        return {"preserved": 0, "continued": 0}

    recoverable = 0
    recorded_at_stop = 0
    plans: list[tuple[str, int, int]] = []
    for task in manifest["tasks"]:
        config_total = progress_config_unit_total(task)
        if config_total is None:
            continue
        _unit, total = config_total
        if task_complete(manifest, task):
            done_payload = task_done_payload(manifest, task)
            if isinstance(done_payload, dict) and (done_payload.get("soft_cancel") or done_payload.get("skipped")):
                progress = task_log_progress_data(manifest, task)
                observed = progress.get("done") if isinstance(progress, dict) else 0
                completed = min(total, observed) if isinstance(observed, int) else 0
                recoverable += completed
                recorded_at_stop += completed
            else:
                recoverable += total
                recorded_at_stop += total
            continue
        if task_resume_strategy(task) != "split-progress":
            continue
        progress = task_log_progress_data(manifest, task)
        observed = progress.get("done") if isinstance(progress, dict) else 0
        done = min(total, observed) if isinstance(observed, int) and observed > 0 else 0
        stopped_done = parse_int(stopped_progress.get(str(task["id"]))) or 0
        recorded_at_stop += min(total, max(0, stopped_done))
        if done <= 0:
            continue
        missing = [path for path in task_outputs(task) if not path.is_file()]
        if missing:
            # The partial games stayed on a worker that is gone: replay the
            # shard from the start rather than refuse the whole resume.
            print(
                f"resume: {manifest_path.parent.name}: {task['id']} checkpoint output is missing "
                f"({missing[0]}); replaying it from the start",
                file=sys.stderr,
            )
            continue
        recoverable += done
        plans.append((str(task["id"]), done, total))

    recorded = max(history_max, recorded_at_stop)
    if recoverable < recorded:
        print(
            f"resume: {manifest_path.parent.name}: {recorded - recoverable} of {recorded} recorded game(s) "
            f"unrecoverable (stale worker loss); continuing with {recoverable} recoverable games",
            file=sys.stderr,
        )
    if not plans:
        return {"preserved": 0, "continued": 0}

    updated = copy.deepcopy(manifest)
    tasks_by_id = {str(task["id"]): task for task in updated["tasks"]}
    existing_ids = set(tasks_by_id)
    next_index = max((int(task.get("index", -1)) for task in updated["tasks"]), default=-1) + 1
    sealed: list[tuple[dict[str, Any], int]] = []
    continued = 0
    for task_id, done, original_total in plans:
        task = tasks_by_id[task_id]
        progress = task.get("progress")
        if not isinstance(progress, dict):
            raise SystemExit(f"resume: {task_id} has no progress configuration")
        segment = task.get("resume_segment")
        if isinstance(segment, dict):
            continued_by = str(segment.get("continued_by") or "")
            if continued_by and continued_by not in existing_ids:
                raise SystemExit(f"resume: {task_id} continuation {continued_by} is missing")
            progress["total"] = done
            sealed.append((task, done))
            continue

        remaining = original_total - done
        continuation_id = ""
        if remaining > 0:
            root = str(task.get("resume_root") or task_id)
            continuation_id = resumed_task_id(root, existing_ids)
            continuation = copy.deepcopy(task)
            continuation["id"] = continuation_id
            continuation["index"] = next_index
            continuation["resume_root"] = root
            continuation.pop("resume_segment", None)
            continuation["command"] = replace_resume_count_arg(
                str(continuation.get("command") or "").replace(task_id, continuation_id),
                str(task_resume_config(task).get("count_arg") or ""),
                remaining,
            )
            continuation["outputs"] = [
                str(path).replace(task_id, continuation_id)
                for path in task.get("outputs", [])
            ]
            if any(old == new for old, new in zip(task.get("outputs", []), continuation["outputs"])):
                raise SystemExit(f"resume: {task_id} output path does not contain its task id")
            continuation_resume = continuation.get("resume")
            if isinstance(continuation_resume, dict) and isinstance(continuation_resume.get("checkpoint_files"), list):
                # The continuation is a new shard with its own resume state.
                continuation_resume["checkpoint_files"] = [
                    str(path).replace(task_id, continuation_id)
                    for path in continuation_resume["checkpoint_files"]
                ]
            continuation_progress = continuation.get("progress")
            if not isinstance(continuation_progress, dict):
                raise SystemExit(f"resume: {task_id} has no progress configuration")
            continuation_progress["total"] = remaining
            label = resumed_task_label(continuation.get("label"), remaining)
            if label is not None:
                continuation["label"] = label
            updated["tasks"].append(continuation)
            tasks_by_id[continuation_id] = continuation
            existing_ids.add(continuation_id)
            next_index += 1
            continued += 1

        progress["total"] = done
        label = resumed_task_label(task.get("label"), done)
        if label is not None:
            task["label"] = label
        task["resume_segment"] = {
            "completed": done,
            "original_total": original_total,
            "continued_by": continuation_id,
        }
        sealed.append((task, done))
        # A sealed shard never runs again; drop its tool resume state.
        for checkpoint in task_checkpoint_paths(task, updated):
            checkpoint.unlink(missing_ok=True)

    validate_manifest_payload(updated, label=f"resume {manifest_path.parent.name}")
    write_json(manifest_path, updated)
    for task, done in sealed:
        write_json(
            task_done_path(updated, task),
            partial_task_done_payload(updated, task, recovered_games=done),
        )
        task_fail_path(updated, task).unlink(missing_ok=True)
        task_running_path(updated, task).unlink(missing_ok=True)
        task_cancel_path(updated, task).unlink(missing_ok=True)
        shutil.rmtree(task_claim_dir(updated, task), ignore_errors=True)
    return {"preserved": sum(done for _task, done in sealed), "continued": continued}

def request_stop_for_run(
    manifest_path: Path,
    manifest: dict[str, Any],
    *,
    lease_seconds: int,
    reason: str | None = None,
    preserve_active_tasks: bool = False,
) -> dict[str, Any]:
    from .workers import kill_run_workers

    active_tasks = [
        task
        for task in manifest["tasks"]
        if task_state(manifest, task, lease_seconds=lease_seconds) in {"claimed", "running", "stale"}
    ]
    payload = {
        "schema": SCHEMA,
        "run": manifest_path.parent.name,
        "requested_at": now(),
        "requested_epoch": epoch(),
        "host": socket.gethostname(),
    }
    task_progress: dict[str, int] = {}
    for task in active_tasks:
        progress = task_heartbeat_progress_data(manifest, task)
        done = progress.get("done") if isinstance(progress, dict) else None
        if isinstance(done, int) and done > 0:
            task_progress[str(task["id"])] = done
    if task_progress:
        payload["task_progress"] = task_progress
    if reason:
        payload["reason"] = reason
    write_json(stop_request_path(manifest), payload)
    cleared: list[str] = []
    queue_path = queue_request_path(manifest)
    if queue_path.exists():
        queue_path.unlink()
        cleared.append("queue")
    launch_path = launch_request_path(manifest)
    if launch_path.exists():
        launch_path.unlink()
        cleared.append("launch")
    reset: list[str] = []
    killed = 0
    released: list[str] = []
    if not preserve_active_tasks:
        killed = kill_run_workers(manifest_path.parent)
        released = release_active_claims(manifest, lease_seconds=lease_seconds)
        for task in active_tasks:
            task_id = str(task["id"])
            if task_id in released:
                continue
            release_claim(manifest, task)
            released.append(task_id)
        for task in active_tasks:
            if task_complete(manifest, task):
                continue
            task_done_path(manifest, task).unlink(missing_ok=True)
            task_fail_path(manifest, task).unlink(missing_ok=True)
            task_running_path(manifest, task).unlink(missing_ok=True)
            task_cancel_path(manifest, task).unlink(missing_ok=True)
            shutil.rmtree(task_claim_dir(manifest, task), ignore_errors=True)
            if not task_preserves_partial_outputs(task):
                for output in task_outputs(task):
                    if output.is_dir() and not output.is_symlink():
                        shutil.rmtree(output, ignore_errors=True)
                    else:
                        output.unlink(missing_ok=True)
            reset.append(str(task["id"]))
    if not preserve_active_tasks:
        finalizer = manifest.get("finalize")
        if isinstance(finalizer, dict):
            from .labeling import cleanup_partials

            cleanup_partials(manifest, finalizer)
    return {
        "cleared": cleared,
        "killed": killed,
        "released": released,
        "reset": reset,
    }

def soft_cancel_done_payload(
    *,
    manifest_path: Path,
    manifest: dict[str, Any],
    task: dict[str, Any],
    decision: dict[str, Any],
) -> dict[str, Any]:
    finished_at = now()
    try:
        command = format_command(manifest, task)
    except SystemExit:
        command = str(task.get("command") or "")
    return {
        "schema": SCHEMA,
        "task": task["id"],
        "index": task.get("index"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "started_at": finished_at,
        "finished_at": finished_at,
        "elapsed_s": 0.0,
        "command": command,
        "rc": 0,
        "log": str(task_log_path(manifest, task)),
        "manifest_sha256": manifest_checksum(manifest),
        "task_execution_sha256": task_execution_checksum(manifest, task),
        "outputs": [],
        "soft_cancel": True,
        "skipped": True,
        "skip_reason": "aggregate_sprt_decision",
        "decision": decision,
        "run": manifest_path.parent.name,
    }

def finalize_sprt_aggregate_decision(
    manifest_path: Path,
    manifest: dict[str, Any],
    decision: dict[str, Any],
    *,
    lease_seconds: int,
) -> dict[str, Any]:
    state_dir(manifest).mkdir(parents=True, exist_ok=True)
    stop_payload = {
        "schema": SCHEMA,
        "run": manifest_path.parent.name,
        "requested_at": now(),
        "requested_epoch": epoch(),
        "host": socket.gethostname(),
        "reason": "aggregate_sprt_decision",
        "soft_cancel_tasks": True,
        "decision": decision,
    }
    changed = False
    existing_stop = read_state_json(stop_request_path(manifest))
    if not isinstance(existing_stop, dict) or existing_stop.get("reason") != "aggregate_sprt_decision":
        write_json(stop_request_path(manifest), stop_payload)
        changed = True
    for path in (queue_request_path(manifest), launch_request_path(manifest)):
        if path.exists():
            path.unlink()
            changed = True

    skipped = 0
    cancelled = 0
    for task in manifest["tasks"]:
        state = task_state(manifest, task, lease_seconds=lease_seconds)
        if state in {"done", "fail"}:
            continue
        cancel_payload = {
            **stop_payload,
            "task": task["id"],
            "index": task.get("index"),
        }
        if state in {"running", "claimed"}:
            cancel_path = task_cancel_path(manifest, task)
            if not cancel_path.exists():
                write_json(cancel_path, cancel_payload)
                changed = True
                cancelled += 1
            continue
        payload = soft_cancel_done_payload(
            manifest_path=manifest_path,
            manifest=manifest,
            task=task,
            decision=decision,
        )
        write_json(task_done_path(manifest, task), payload)
        task_fail_path(manifest, task).unlink(missing_ok=True)
        task_cancel_path(manifest, task).unlink(missing_ok=True)
        release_claim(manifest, task)
        skipped += 1
        changed = True
    if skipped:
        # The status line counts played tasks; skipped ones are not progress.
        stop = read_state_json(stop_request_path(manifest))
        if isinstance(stop, dict):
            stop["skipped_tasks"] = int(stop.get("skipped_tasks") or 0) + skipped
            write_json(stop_request_path(manifest), stop)
    return {
        "changed": changed,
        "skipped": skipped,
        "cancelled": cancelled,
        "decision": decision,
    }

def cmd_notify(args: argparse.Namespace) -> int:
    coordinator_runs = configured_coordinator_runs()
    if coordinator_runs and status_can_delegate(args.run):
        return run_state_control_on_coordinator("notify", args, coordinator_runs)
    from .progress_notify import current_step, is_training, write_notify_every

    path = run_manifest_path(args.run)
    manifest = load_manifest(path)
    if args.every <= 0:
        write_notify_every(path.parent, 0)
        print(f"{path.parent.name}: no progress notifications")
        return 0
    after = current_step(path.parent, manifest)
    write_notify_every(path.parent, args.every, after)
    unit = "superbatches (saved checkpoints)" if is_training(manifest) else "done tasks"
    print(f"{path.parent.name}: notify every {args.every} {unit}, after {after}")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    coordinator_runs = configured_coordinator_runs()
    if coordinator_runs and status_can_delegate(args.run):
        return run_state_control_on_coordinator("stop", args, coordinator_runs)
    if not args.all and not args.run:
        raise SystemExit("stop requires a run name or --all")
    targets = (
        [Path(item["manifest"]) for item in load_live_run_summaries(lease_seconds=args.lease_seconds) if run_current(item)]
        if args.all else
        [run_manifest_path(args.run)]
    )
    stopped = 0
    for path in targets:
        manifest = load_manifest(path)
        stop_result = request_stop_for_run(
            path,
            manifest,
            lease_seconds=args.lease_seconds,
            preserve_active_tasks=not bool(getattr(args, "force", False)),
        )
        stopped += 1
        from .workers import release_run_hosts

        release_run_hosts(path.parent.name, lease_seconds=args.lease_seconds, label="stop")
        if bool(getattr(args, "force", False)):
            from .cloud import release_run

            release_run(path.parent.name)
            message = f"stop requested: {path.parent.name}"
            if stop_result["released"]:
                message += f" released={len(stop_result['released'])}"
            if stop_result["killed"]:
                message += f" killed={stop_result['killed']}"
            if stop_result["cleared"]:
                message += f" cleared={','.join(stop_result['cleared'])}"
            if stop_result["reset"]:
                message += f" reset={len(stop_result['reset'])}"
            print(message)
            continue
        if not bool(getattr(args, "wait", True)):
            print(f"stop requested: {path.parent.name} draining active chunks")
            continue
        if stop_result["cleared"]:
            print(f"stop requested: {path.parent.name} waiting; cleared={','.join(stop_result['cleared'])}")
        else:
            print(f"stop requested: {path.parent.name} waiting for active chunks to finish")
        while True:
            summary = status_summary(load_manifest(path), lease_seconds=args.lease_seconds)
            counts = summary["counts"]
            active = counts["running"] + counts["claimed"] + counts["stale"]
            if active == 0:
                print(f"stop complete: {path.parent.name}")
                break
            time.sleep(max(0.5, float(args.interval_seconds)))
    if stopped == 0:
        print("no current runs to stop")
    return 0

def cmd_drain(args: argparse.Namespace) -> int:
    coordinator_runs = configured_coordinator_runs()
    if coordinator_runs and status_can_delegate(args.run):
        return run_state_control_on_coordinator("drain", args, coordinator_runs)
    if not args.all and not args.run:
        raise SystemExit("drain requires a run name or --all")
    worker = str(args.worker or "").strip()
    if not worker:
        raise SystemExit("drain requires --worker")
    targets = (
        [Path(item["manifest"]) for item in load_live_run_summaries(lease_seconds=args.lease_seconds) if run_current(item)]
        if args.all else
        [run_manifest_path(args.run)]
    )
    changed = 0
    for path in targets:
        manifest = load_manifest(path)
        marker = worker_drain_path(manifest, worker)
        if args.clear:
            if marker.exists():
                marker.unlink()
                changed += 1
                print(f"drain cleared: {path.parent.name} {worker}")
            continue
        drain_dir(manifest).mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": SCHEMA,
            "run": path.parent.name,
            "worker": worker,
            "requested_at": now(),
            "requested_epoch": epoch(),
            "host": socket.gethostname(),
        }
        write_json(marker, payload)
        changed += 1
        print(f"drain requested: {path.parent.name} {worker}")
    if changed == 0:
        action = "cleared" if args.clear else "requested"
        print(f"no drains {action}")
    return 0

def mark_deleted_run_for_web(run: str) -> None:
    try:
        from .web import _delete_web_run

        _delete_web_run(run)
    except ModuleNotFoundError as exc:
        if exc.name != "forge_lib.web":
            raise
    except Exception as exc:
        print(f"warning: web state not updated for {run}: {exc}", file=sys.stderr)

def remove_run_dir(path: Path) -> None:
    """Delete a run directory that another process may be deleting too.

    A file or directory vanishing mid-walk (a second ``forge del``, the web
    UI, a worker cleanup) is not an error; walk again until nothing is left.
    """
    for _attempt in range(5):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            if not path.exists():
                return
    shutil.rmtree(path)


def cmd_del(args: argparse.Namespace) -> int:
    delete_done = bool(getattr(args, "done", False))
    delete_all = bool(getattr(args, "all", False))
    coordinator_runs = configured_coordinator_runs()
    if coordinator_runs and status_can_delegate(args.run):
        rc = run_state_control_on_coordinator("del", args, coordinator_runs)
        if rc == 0 and args.run:
            mark_deleted_run_for_web(str(args.run))
        return rc
    if (delete_done or delete_all) and args.run:
        raise SystemExit("del accepts a run name, --done, or --all")
    if not delete_done and not delete_all and not args.run:
        raise SystemExit("del requires a run name, --done, or --all")
    summaries = load_run_summaries(lease_seconds=args.lease_seconds)
    targets: list[Path] = []
    kept: list[str] = []
    if delete_all:
        for item in summaries:
            path = Path(item["manifest"]).parent
            state = run_state(item)
            if state in {"current", "queued", "stalled"}:
                kept.append(f"{path.name} ({state})")
            else:
                targets.append(path)
    elif delete_done:
        targets = [Path(item["manifest"]).parent for item in summaries if run_done(item)]
    else:
        summary = run_summary_for(args.run, lease_seconds=args.lease_seconds)
        if run_current(summary) and not args.force:
            raise SystemExit(f"{args.run}: run is active; stop it first or pass --force")
        targets = [Path(summary["manifest"]).parent]
    if not targets:
        print("no inactive runs matched" if delete_all else "no runs matched")
        for name in kept:
            print(f"kept: {name}")
        return 0
    from .cloud import release_runs
    from .workers import cleanup_worker_run_caches

    if len(targets) > 1:
        print(f"deleting {len(targets)} runs; first their files on the workers", flush=True)
    # Stopped runs leave worker-local state (resume checkpoints, locks,
    # partial outputs) on every worker; remove it with the runs.
    try:
        cleanup = cleanup_worker_run_caches(targets)
    except (OSError, SystemExit, ValueError) as exc:
        cleanup = {"workers": str(exc)}
    for host, detail in sorted(cleanup.items()):
        if detail != "ok":
            print(f"worker cleanup {host}: {detail}", file=sys.stderr)
    release_runs([path.name for path in targets])
    for path in targets:
        remove_run_dir(path)
        mark_deleted_run_for_web(path.name)
        print(f"deleted: {path.name}", flush=True)
    for name in kept:
        print(f"kept: {name}")
    return 0

def format_manifest_path(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        try:
            return str(path.resolve().relative_to(Path.cwd().resolve()))
        except ValueError:
            return str(path)

def task_counts(manifest: dict[str, Any], *, lease_seconds: int) -> dict[str, int]:
    counts = {"done": 0, "fail": 0, "running": 0, "claimed": 0, "stale": 0, "pending": 0}
    for task in manifest["tasks"]:
        counts[task_state(manifest, task, lease_seconds=lease_seconds)] += 1
    return counts


def fast_task_states(
    manifest: dict[str, Any],
    *,
    lease_seconds: int,
) -> dict[str, str]:
    """Build status from state markers without reopening every task output."""
    state_root = state_dir(manifest)
    done: set[str] = set()
    failed: set[str] = set()
    running: set[str] = set()
    try:
        for path in state_root.iterdir():
            name = path.name
            if name.endswith(".done.json"):
                done.add(name[:-10])
            elif name.endswith(".fail.json"):
                failed.add(name[:-10])
            elif name.endswith(".running.json"):
                running.add(name[:-13])
    except OSError:
        pass

    claimed: set[str] = set()
    try:
        claimed = {
            path.name[:-6]
            for path in claim_dir(manifest).iterdir()
            if path.is_dir() and path.name.endswith(".claim")
        }
    except OSError:
        pass

    states: dict[str, str] = {}
    for task in manifest["tasks"]:
        task_id = str(task["id"])
        if task_id in done:
            states[task_id] = "done"
            continue
        if task_id in failed and task_id not in running:
            states[task_id] = "fail"
            continue
        if task_id in running:
            if task_id in failed and fail_supersedes_running(manifest, task):
                states[task_id] = "fail"
                continue
            state = task_running_state(manifest, task, lease_seconds=lease_seconds)
            states[task_id] = state or "running"
            continue
        if task_id in claimed:
            state = task_claim_state(manifest, task, lease_seconds=lease_seconds)
            states[task_id] = state or "claimed"
            continue
        states[task_id] = "fail" if task_id in failed else "pending"
    return states

def task_display_index(task: dict[str, Any]) -> int | str:
    index = task.get("index")
    if isinstance(index, int):
        return index
    match = re.search(r"(\d+)$", str(task.get("id", "")))
    if match:
        return int(match.group(1))
    return str(task.get("id", ""))

def status_worker(manifest: dict[str, Any], task: dict[str, Any], state: str) -> str:
    paths: list[Path] = []
    if state == "done":
        paths.append(task_done_path(manifest, task))
    elif state == "fail":
        paths.append(task_fail_path(manifest, task))
    elif state in {"claimed", "running", "stale"}:
        paths.append(task_claim_path(manifest, task))
        paths.append(task_running_path(manifest, task))
        # The task may finish between the fast marker scan and this payload
        # read; preserve its worker name from the newly written result.
        paths.append(task_done_path(manifest, task))
        paths.append(task_fail_path(manifest, task))

    for path in paths:
        payload = read_state_json(path)
        if payload is None:
            continue
        worker = payload.get("worker")
        if isinstance(worker, dict):
            worker = worker.get("name") or worker.get("host")
        worker = worker or payload.get("host")
        if worker:
            return worker_group_name(str(worker))
    preferred = str(task.get("claim_worker") or "").strip()
    return worker_group_name(preferred) if preferred else ""

def status_worker_id(manifest: dict[str, Any], task: dict[str, Any], state: str) -> str:
    paths: list[Path] = []
    if state == "done":
        paths.append(task_done_path(manifest, task))
    elif state == "fail":
        paths.append(task_fail_path(manifest, task))
    elif state in {"claimed", "running", "stale"}:
        paths.extend([
            task_claim_path(manifest, task),
            task_running_path(manifest, task),
        ])
    for path in paths:
        payload = read_state_json(path)
        if payload is None:
            continue
        worker_id = payload.get("worker_id")
        worker = payload.get("worker")
        if isinstance(worker, dict):
            worker_id = worker_id or worker.get("process_id")
        if worker_id:
            return str(worker_id)
    return status_worker(manifest, task, state)

def process_wait_text(wait: dict[str, Any]) -> str:
    """Why an idle worker process does not claim: what the host has and what a task needs."""
    def number(key: str) -> float:
        return parse_float(wait.get(key)) or 0.0

    if wait.get("kind") == "cores":
        # Timed games need whole free cores; load from other programs (training) counts.
        return (
            f"timed task needs {number('needed'):g} free core(s) of {number('capacity'):g}; "
            f"other load {number('foreign'):.1f}, forge {number('reserved'):g}"
        )
    if wait.get("kind") == "memory":
        return f"task needs {number('required_mb'):g} MiB, {number('available_mb'):g} MiB free"
    return str(wait.get("kind") or "")


def worker_process_status_rows(
    manifest: dict[str, Any],
    *,
    pending: int,
    stale_seconds: float = WORKER_PROCESS_STALE_SECONDS,
    starved_seconds: float = 15.0,
) -> list[dict[str, Any]]:
    directory = worker_process_dir(manifest)
    if not directory.is_dir():
        return []
    current_epoch = epoch()
    rows = []
    for path in sorted(directory.glob("*.json")):
        payload = read_state_json(path)
        if payload is None:
            continue
        worker_id = str(payload.get("worker_id") or "").strip()
        if not worker_id:
            continue
        state = str(payload.get("state") or "unknown")
        heartbeat_epoch = parse_float(payload.get("heartbeat_epoch")) or 0.0
        state_since_epoch = parse_float(payload.get("state_since_epoch")) or heartbeat_epoch
        heartbeat_age = max(0.0, current_epoch - heartbeat_epoch) if heartbeat_epoch else 0.0
        state_age = max(0.0, current_epoch - state_since_epoch) if state_since_epoch else 0.0
        if state == "stopped":
            continue
        wait = payload.get("wait") if state == "idle" and isinstance(payload.get("wait"), dict) else None
        if heartbeat_epoch and heartbeat_age > stale_seconds:
            display_state = "stale"
        elif wait is not None and pending > 0:
            display_state = f"waiting for {wait.get('kind') or 'host'}"
        elif state == "idle" and pending > 0 and state_age >= starved_seconds:
            display_state = "starved"
        else:
            display_state = state
        row = {
            "worker": str(payload.get("worker") or worker_group_name(worker_id)),
            "worker_id": worker_id,
            "state": display_state,
            "state_age_s": round(state_age, 1),
            "heartbeat_age_s": round(heartbeat_age, 1),
        }
        if wait is not None and display_state != "stale":
            row["wait"] = wait
            row["detail"] = process_wait_text(wait)
        rows.append(row)
    rows.sort(key=lambda row: worker_id_sort_key(str(row["worker_id"])))
    return rows

def live_worker_processes(manifest: dict[str, Any], *, pending: int) -> list[dict[str, Any]]:
    """Worker processes of this run whose heartbeat is fresh."""
    return [
        row for row in worker_process_status_rows(manifest, pending=pending)
        if row["state"] != "stale"
    ]

def configured_worker_slots(worker: dict[str, Any]) -> int:
    try:
        return max(0, int(worker.get("slots", 1) or 0))
    except (TypeError, ValueError):
        return 0

def unassigned_worker_rows(worker_processes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Configured workers with no worker process participating in this run."""
    configured_path = config_workers_path()
    if not configured_path.is_file():
        return []
    try:
        configured_payload = read_json(configured_path)
    except (OSError, SystemExit, TypeError, ValueError):
        return []
    configured_workers = configured_payload.get("workers")
    if not isinstance(configured_workers, list):
        return []
    participating_hosts = {
        str(process.get("worker") or "").strip()
        for process in worker_processes
        if isinstance(process, dict) and str(process.get("worker") or "").strip()
    }
    from .holds import active_holds

    # A host held off (forge worker set host:0) is listed under host limits.
    holds = active_holds()
    rows = []
    for worker in configured_workers:
        if not isinstance(worker, dict) or isinstance(worker.get("cloud"), dict):
            continue
        host = str(worker.get("host") or "").strip()
        if not host or host in participating_hosts:
            continue
        utilization = str(worker.get("utilization") or "100%").strip()
        hold_limit = str((holds.get(host) or {}).get("limit") or "").strip()
        if hold_limit:
            utilization = f"max {hold_limit}"
        if utilization in {"0", "0%", "max 0", "max 0%"}:
            continue
        row = {"host": host, "slots": 1, "utilization": utilization}
        profile = str(worker.get("profile") or "").strip()
        if profile:
            row["profile"] = profile
        rows.append(row)
    rows.sort(key=lambda row: worker_id_sort_key(str(row["host"])))
    return rows

def log_tail(path: Path, *, max_bytes: int = 8192) -> str:
    with path.open("rb") as file:
        file.seek(0, os.SEEK_END)
        size = file.tell()
        file.seek(max(0, size - max_bytes))
        return file.read().decode("utf-8", errors="replace")

def task_failure_reason(manifest: dict[str, Any], task: dict[str, Any]) -> str | None:
    """Return a concise actionable reason from a failed task's log."""
    payload = read_state_json(task_fail_path(manifest, task))
    if not isinstance(payload, dict):
        return None
    log_name = payload.get("log")
    path = Path(str(log_name)) if log_name else task_log_path(manifest, task)
    try:
        text = log_tail(path, max_bytes=16384)
    except (OSError, ValueError):
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    # Prefer explicit diagnostics, then use the final non-bookkeeping line.
    diagnostic = next(
        (
            line
            for line in reversed(lines)
            if any(token in line.lower() for token in ("error", "fatal", "exception", "traceback"))
        ),
        None,
    )
    reason = diagnostic or next(
        (line for line in reversed(lines) if " done " not in line),
        lines[-1],
    )
    return reason[:500]

def parse_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) and value.is_integer() else None
    try:
        return int(str(value).replace("_", "").replace(",", ""))
    except ValueError:
        return None

def parse_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    try:
        return float(str(value).replace("_", "").replace(",", ""))
    except ValueError:
        return None

SPRT_PROGRESS_RE = re.compile(
    r"\[\s*(?P<done>\d+)\s*/\s*(?P<total>\d+)\]\s+"
    r"Elo\s+(?P<elo>[+-]?(?:\d+(?:\.\d+)?|inf|nan))\s+\+/-\s+"
    r"(?P<err>[+-]?(?:\d+(?:\.\d+)?|inf|nan))\s+\|\s+"
    r"LLR\s+(?P<llr>[+-]?\d+(?:\.\d+)?)/(?P<llr_bound>[+-]?(?:\d+(?:\.\d+)?|inf|nan))\s+"
    r"\(\s*(?P<llr_pct>[+-]?\d+(?:\.\d+)?)%\)\s+\|\s+"
    r"LOS\s+(?P<los>[+-]?(?:\d+(?:\.\d+)?|inf|nan))\s*%"
    r"(?:\s+\|\s+WDL\s+(?P<wdl>\d+/\d+/\d+)"
    r"\s+\|\s+Ptnml\s+(?P<pentanomial>\d+-\d+-\d+-\d+-\d+))?\s+\|\s+"
    r"draw\s+(?P<draw>[+-]?(?:\d+(?:\.\d+)?|inf|nan))\s*%",
    re.IGNORECASE,
)

FASTCHESS_ELO_RE = re.compile(
    r"Elo\s+difference:\s+(?P<elo>[+-]?(?:\d+(?:\.\d+)?|inf|nan))\s+\+/-\s+"
    r"(?P<err>[+-]?(?:\d+(?:\.\d+)?|inf|nan)),\s+"
    r"LOS:\s+(?P<los>[+-]?(?:\d+(?:\.\d+)?|inf|nan))\s*%,\s+"
    r"DrawRatio:\s+(?P<draw>[+-]?(?:\d+(?:\.\d+)?|inf|nan))\s*%",
    re.IGNORECASE,
)

FASTCHESS_SPRT_RE = re.compile(
    r"SPRT:\s+llr\s+(?P<llr>[+-]?\d+(?:\.\d+)?)\s+"
    r"\((?P<llr_pct>[+-]?\d+(?:\.\d+)?)%\),\s+"
    r"lbound\s+(?P<lbound>[+-]?(?:\d+(?:\.\d+)?|inf|nan)),\s+"
    r"ubound\s+(?P<ubound>[+-]?(?:\d+(?:\.\d+)?|inf|nan))",
    re.IGNORECASE,
)
FASTCHESS_GAMES_RE = re.compile(
    r"Games:\s+(?P<done>\d+),\s+Wins:\s+(?P<wins>\d+),\s+"
    r"Losses:\s+(?P<losses>\d+),\s+Draws:\s+(?P<draws>\d+)",
    re.IGNORECASE,
)

SPRT_PROGRESS_FIELD_KEYS = {"elo", "ci", "llr", "los", "wdl", "pentanomial", "draw"}

def sprt_progress_line_fields(line: str) -> dict[str, str]:
    match = SPRT_PROGRESS_RE.search(line)
    if not match:
        return {}
    values = match.groupdict()
    llr = values["llr"].strip()
    llr_bound = values["llr_bound"].strip()
    llr_pct = values["llr_pct"].strip()
    fields = {
        "elo": values["elo"].strip(),
        "ci": values["err"].strip(),
        "llr": f"{llr}/{llr_bound} ({llr_pct}%)",
        "los": values["los"].strip(),
        "draw": values["draw"].strip(),
    }
    for key in ("wdl", "pentanomial"):
        if values.get(key):
            fields[key] = values[key].strip()
    return fields

def fastchess_progress_fields(text: str) -> dict[str, str]:
    elo_match = FASTCHESS_ELO_RE.search(text)
    sprt_match = FASTCHESS_SPRT_RE.search(text)
    if not elo_match or not sprt_match:
        return {}
    elo_vals = elo_match.groupdict()
    sprt_vals = sprt_match.groupdict()
    llr = sprt_vals["llr"].strip()
    ubound = sprt_vals["ubound"].strip()
    llr_pct = sprt_vals["llr_pct"].strip()
    return {
        "elo": elo_vals["elo"].strip(),
        "ci": elo_vals["err"].strip(),
        "llr": f"{llr}/{ubound} ({llr_pct}%)",
        "los": elo_vals["los"].strip(),
        "draw": elo_vals["draw"].strip(),
    }

def sprt_progress_line_data(line: str, config: dict[str, Any], *, eta_epoch: float) -> dict[str, Any] | None:
    match = SPRT_PROGRESS_RE.search(line)
    if not match:
        return None
    done = parse_int(match.group("done"))
    total = parse_int(match.group("total"))
    if done is None:
        return None
    data: dict[str, Any] = {
        "done": done,
        "unit": str(config.get("unit") or "games"),
        "output_unit": str(config.get("output_unit") or "output"),
        "kind": "metadata",
        "eta_epoch": eta_epoch,
        "fields": sprt_progress_line_fields(line),
    }
    if total is not None:
        data["total"] = total
    return normalize_progress_data(data)

def fastchess_games_line_data(line: str, config: dict[str, Any], *, eta_epoch: float) -> dict[str, Any] | None:
    match = FASTCHESS_GAMES_RE.search(line)
    if not match:
        return None
    values = match.groupdict()
    done = parse_int(values.get("done"))
    if done is None:
        return None
    data: dict[str, Any] = {
        "done": done,
        "unit": str(config.get("unit") or "games"),
        "output_unit": str(config.get("output_unit") or "output"),
        "kind": "metadata",
        "eta_epoch": eta_epoch,
        "fields": {
            "wins": values["wins"],
            "losses": values["losses"],
            "draws": values["draws"],
        },
    }
    total_value = config.get("total")
    if total_value is not None:
        data["total"] = total_value if isinstance(total_value, int) else parse_int(str(total_value))
    return normalize_progress_data(data)

def progress_field_float(fields: dict[str, str], *names: str) -> float | None:
    for name in names:
        value = parse_float(fields.get(name))
        if value is not None and math.isfinite(value):
            return value
    return None

def progress_field_llr(fields: dict[str, str]) -> tuple[float, float | None]:
    value = str(fields.get("llr") or fields.get("LLR") or "").strip()
    match = re.match(
        r"(?P<llr>[+-]?\d+(?:\.\d+)?)(?:/(?P<bound>[+-]?(?:\d+(?:\.\d+)?|inf|nan)))?",
        value,
        re.IGNORECASE,
    )
    if not match:
        return (math.nan, None)
    llr = parse_float(match.group("llr"))
    bound = parse_float(match.group("bound"))
    if llr is None or not math.isfinite(llr):
        return (math.nan, None)
    if bound is None or not math.isfinite(bound):
        return (llr, None)
    return (llr, abs(bound))

def format_llr_field(llr: float, bound: float | None, mixed_bound: bool) -> str:
    if bound is None or mixed_bound or bound <= 0:
        return f"llr={llr:.2f}"
    pct = llr / bound * 100.0
    return f"llr={llr:.2f}/{bound:.2f} ({pct:.0f}%)"

def sprt_progress_series_options(field: str) -> dict[str, Any]:
    key = field.lower()
    if key == "elo":
        return {
            "band_max_fraction": 0.0,
            "band_scale": 1.0,
            "band_series": "ci",
            "scale": "linear",
            "smooth": True,
        }
    if key == "llr":
        return {"scale": "symmetric"}
    return {}

def progress_series_options(item: dict[str, Any], *, kind: str | None = None, field: str = "") -> dict[str, Any]:
    options: dict[str, Any] = {}
    if str(kind or "").lower() == "sprt":
        options.update(sprt_progress_series_options(field))
    for key in PROGRESS_GRAPH_SERIES_OPTION_KEYS:
        if key in item:
            options[key] = item[key]
    if str(kind or "").lower() == "sprt" and field.lower() == "elo":
        options.update({
            "band_max_fraction": 0.0,
            "band_scale": 1.0,
            "scale": "linear",
        })
    return options

def graph_series_with_options(name: str, points: list[dict[str, float]], options: dict[str, Any] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"name": name, "points": points}
    for key, value in (options or {}).items():
        if value is not None:
            result[key] = value
    return result

def progress_series_specs(config: dict[str, Any], *, kind: str | None = None) -> list[dict[str, Any]]:
    raw = config.get("series")
    if not isinstance(raw, list):
        if str(kind or "").lower() == "sprt":
            return [
                {"name": "llr", "field": "llr", "x": "done", **sprt_progress_series_options("llr")},
                {"name": "elo", "field": "elo", "x": "done", **sprt_progress_series_options("elo")},
                {"name": "ci", "field": "ci", "x": "done"},
            ]
        if str(kind or "").lower() == "label":
            return [
                {"name": "read", "field": "done", "x": "done", "scale": "linear"},
                {"name": "selected", "field": "selected", "x": "done", "scale": "linear"},
                {"name": "written", "field": "output", "x": "done", "scale": "linear"},
            ]
        return []
    specs: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("field") or "").strip()
        field = str(item.get("field") or name).strip()
        if not name or not field:
            continue
        specs.append({
            "name": name,
            "field": field,
            "x": str(item.get("x") or "done").strip() or "done",
            **progress_series_options(item, kind=kind, field=field),
        })
    return specs

def progress_numeric_value(name: str, data: dict[str, Any], fields: dict[str, str]) -> float | None:
    if name in {"done", "total", "output", "output_rate", "rate", "global_done", "global_total"}:
        value = data.get(name)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
        return None
    if name.lower() == "llr":
        value, _bound = progress_field_llr(fields)
        return value if math.isfinite(value) else None
    value = progress_field_float(fields, name)
    if value is not None:
        return value
    parsed = parse_float(fields.get(name))
    if parsed is None or not math.isfinite(parsed):
        return None
    return parsed

def task_log_progress_graph(manifest: dict[str, Any], task: dict[str, Any]) -> dict[str, Any] | None:
    config = task.get("progress")
    if not isinstance(config, dict):
        return None
    metadata = manifest_metadata(manifest)
    specs = progress_series_specs(config, kind=str(metadata.get("kind") or ""))
    if not specs:
        return None
    pattern = config.get("log_regex")
    if not pattern:
        return None
    try:
        progress_re = re.compile(str(pattern))
    except re.error:
        return None
    try:
        text = log_tail(task_log_path(manifest, task), max_bytes=65536)
    except OSError:
        return None

    points_by_name: dict[str, list[dict[str, float]]] = {spec["name"]: [] for spec in specs}
    for line in text.splitlines():
        line = ANSI_ESCAPE_RE.sub("", line)
        match = progress_re.search(line)
        if not match:
            continue
        groups = match.groupdict()
        done = parse_int(groups.get("done"))
        if done is None:
            continue
        total = parse_int(groups.get("total"))
        output = parse_int(groups.get("output"))
        rate = parse_float(groups.get("rate"))
        data: dict[str, Any] = {"done": done}
        if total is not None:
            data["total"] = total
        if output is not None:
            data["output"] = output
        if rate is not None:
            data["rate"] = rate
        fields = progress_match_fields(match, config)
        for key, value in sprt_progress_line_fields(line).items():
            fields.setdefault(key, value)
        fields = normalize_progress_fields(fields)
        for spec in specs:
            x = progress_numeric_value(spec["x"], data, fields)
            y = progress_numeric_value(spec["field"], data, fields)
            if x is None or y is None:
                continue
            points_by_name[spec["name"]].append({"x": x, "y": y})

    options_by_name = {spec["name"]: progress_series_options(spec, kind=str(metadata.get("kind") or ""), field=spec["field"]) for spec in specs}
    series = [
        graph_series_with_options(name, points, options_by_name.get(name))
        for name, points in points_by_name.items()
        if len(points) >= 2
    ]
    if not series:
        return None
    result = {
        "version": PROGRESS_GRAPH_VERSION,
        "x_unit": str(config.get("unit") or ""),
        "series": series,
    }
    if total := parse_int(config.get("total")):
        if total > 0:
            result["x_total"] = total
    elif str(metadata.get("kind") or "").lower() == "train":
        if total := training_log_end_superbatch(task_log_path(manifest, task), text):
            result["x_total"] = total
    return result

TRAINING_END_RE = re.compile(r"\blr_superbatches=(\d+)")
TRAINING_SEGMENT_END_RE = re.compile(r"superbatch\s+\d+/(\d+)")

def training_log_end_superbatch(path: Path, tail: str) -> int | None:
    """The superbatch a training ends at, from its log.

    A trainer that runs in segments logs each segment's end (3500 of 4000);
    its startup line gives the training's end (lr_superbatches=4000).
    """
    try:
        with path.open("rb") as file:
            head = file.read(65536).decode("utf-8", errors="replace")
    except OSError:
        head = ""
    text = ANSI_ESCAPE_RE.sub("", head + "\n" + tail)
    ends = [int(value) for value in TRAINING_END_RE.findall(text)]
    if not ends:
        ends = [int(value) for value in TRAINING_SEGMENT_END_RE.findall(text)]
    return max(ends) if ends and max(ends) > 0 else None

def task_progress_graph_point_specs(manifest: dict[str, Any], task: dict[str, Any]) -> list[dict[str, Any]]:
    config = task.get("progress")
    if not isinstance(config, dict):
        return []
    metadata = manifest_metadata(manifest)
    return progress_series_specs(config, kind=str(metadata.get("kind") or ""))

def run_progress_graph_from_rows(
    manifest: dict[str, Any],
    rows: list[dict[str, Any]],
    progress_task_offsets: dict[str, tuple[str, int]],
    progress_unit_totals: dict[str, int],
    progress_done: dict[str, int] | None = None,
) -> dict[str, Any] | None:
    tasks_by_id = {str(task["id"]): task for task in manifest["tasks"]}
    points_by_name: dict[str, list[dict[str, float]]] = {}
    options_by_name: dict[str, dict[str, Any]] = {}
    sprt_rows: list[dict[str, Any]] = []
    sprt_series_names: dict[str, str] = {}
    sprt_llr_bound: float | None = None
    kind = str(manifest_metadata(manifest).get("kind") or "").lower()
    is_sprt = kind == "sprt"
    is_labeling = kind == "label"
    is_selfplay = kind == "selfplay"
    is_conversion = kind in {"selfplay-to-bullet", "label-pgn", "label-tb"}
    label_x = 0.0
    label_worker_rates: dict[str, float] = {}
    conversion_rows: list[dict[str, float | str]] = []
    conversion_series_names: set[str] = set()
    selfplay_rows: list[dict[str, Any]] = []
    live_task_graphs: list[dict[str, Any]] = []
    x_unit = ""
    for row in rows:
        task = tasks_by_id.get(str(row.get("id") or ""))
        if task is None:
            continue
        # A running worker's complete log graph is richer than its heartbeat,
        # which carries just the latest point.  Generic single-task workloads
        # (including distributed training's coordinator) can use that graph
        # directly for the run-level dashboard.
        row_graph = row.get("progress_graph")
        if (
            not (is_sprt or is_labeling or is_selfplay or is_conversion)
            and isinstance(row_graph, dict)
            and isinstance(row_graph.get("series"), list)
        ):
            live_task_graphs.append(row_graph)
        specs = task_progress_graph_point_specs(manifest, task)
        if not specs:
            continue
        for spec in specs:
            options_by_name.setdefault(
                spec["name"],
                progress_series_options(spec, kind="sprt" if is_sprt else "", field=spec["field"]),
            )
        data = row.get("progress_data")
        if not isinstance(data, dict) or data.get("kind") != "metadata":
            continue
        fields = data.get("fields")
        fields = normalize_progress_fields(fields if isinstance(fields, dict) else {})
        graph_data = dict(data)
        if is_conversion:
            done = progress_numeric_value("done", graph_data, fields)
            total = progress_numeric_value("total", graph_data, fields)
            output = progress_numeric_value("output", graph_data, fields)
            rate = progress_numeric_value("rate", graph_data, fields)
            if done is not None and done > 0:
                conversion_rows.append({
                    "state": str(row.get("state") or ""),
                    "done": done,
                    "total": total or 0.0,
                    "output": output or 0.0,
                    "rate": rate or 0.0,
                })
        config_progress = progress_config_unit_total(task)
        if config_progress is not None and isinstance(data.get("done"), int):
            unit, task_total = config_progress
            x_unit = x_unit or unit
            offset_unit, offset = progress_task_offsets.get(str(task["id"]), (unit, 0))
            if offset_unit == unit:
                graph_data.setdefault("global_done", offset + int(data["done"]))
                graph_data.setdefault("global_total", progress_unit_totals.get(unit, task_total))
        if is_labeling:
            done = progress_numeric_value("done", graph_data, fields)
            if done is not None:
                label_x += done
            rate = progress_numeric_value("rate", graph_data, fields)
            if row.get("state") == "running" and rate is not None and rate > 0:
                worker = worker_group_name(str(row.get("worker") or "unknown"))
                label_worker_rates[worker] = label_worker_rates.get(worker, 0.0) + rate
            continue
        sprt_x: float | None = None
        selfplay_done: float | None = None
        selfplay_values: dict[str, float] = {}
        selfplay_rate: float | None = (
            progress_numeric_value("rate", graph_data, fields) if is_selfplay else None
        )
        if is_selfplay:
            selfplay_done = progress_numeric_value("done", graph_data, fields)
        for spec in specs:
            x_name = "global_done" if spec["x"] == "done" and "global_done" in graph_data else spec["x"]
            x = progress_numeric_value(x_name, graph_data, fields)
            y = progress_numeric_value(spec["field"], graph_data, fields)
            field_name = str(spec["field"]).lower()
            if is_sprt and field_name == "ci" and x is not None and "pentanomial" in fields:
                # A 2-game shard has no interval of its own, but the pooled
                # pairs do; waiting for a shard that has one hid the start.
                sprt_series_names.setdefault(spec["name"], field_name)
            if x is None or y is None:
                continue
            if is_conversion and field_name in {"output_rate", "rate"}:
                conversion_series_names.add(spec["name"])
                continue
            if is_selfplay and field_name in {"wins", "losses", "draws"}:
                selfplay_values[spec["name"]] = y
                if selfplay_done is None:
                    selfplay_done = progress_numeric_value("done", graph_data, fields)
                continue
            if is_selfplay and field_name == "rate":
                selfplay_rate = y
                if selfplay_done is None:
                    selfplay_done = progress_numeric_value("done", graph_data, fields)
                continue
            if is_sprt and field_name in {"elo", "llr", "ci"}:
                sprt_series_names.setdefault(spec["name"], field_name)
                if field_name == "llr":
                    _llr, bound = progress_field_llr(fields)
                    if bound is not None and math.isfinite(bound) and bound > 0:
                        sprt_llr_bound = max(sprt_llr_bound or 0.0, abs(bound))
                sprt_x = x if sprt_x is None else sprt_x
                continue
            points_by_name.setdefault(spec["name"], []).append({"x": x, "y": y})
        done = graph_data.get("done")
        if sprt_x is not None and isinstance(done, int) and done > 0:
            sprt_rows.append({"x": sprt_x, "done": done, "fields": fields})
        if selfplay_done is not None and (selfplay_values or selfplay_rate is not None):
            selfplay_rows.append({
                "done": selfplay_done,
                "series": selfplay_values,
                "rate": selfplay_rate,
            })

    if is_labeling and label_worker_rates:
        # label_x only reflects rows with available progress_data (active tasks when
        # include_completed_progress=False). Add the completed-task total from
        # progress_done so the graph x position is always cumulative across all tasks.
        if isinstance(progress_done, dict) and x_unit:
            completed_x = progress_done.get(x_unit, 0)
            if isinstance(completed_x, int) and completed_x > label_x:
                label_x = float(completed_x)
        if label_x > 0:
            points_by_name["total"] = [{"x": label_x, "y": sum(label_worker_rates.values())}]
            for worker, rate in sorted(label_worker_rates.items()):
                points_by_name[worker] = [{"x": label_x, "y": rate}]

    conversion_total_estimate: int | None = None
    if is_conversion and conversion_rows:
        completed = [item for item in conversion_rows if item["state"] == "done" and item["output"] > 0]
        observed = completed or [item for item in conversion_rows if item["output"] > 0]
        observed_done = sum(float(item["done"]) for item in observed)
        observed_output = sum(float(item["output"]) for item in observed)
        positions_per_pgn = observed_output / observed_done if observed_done > 0 else 0.0
        completed_output = sum(float(item["output"]) for item in completed)
        running_done = sum(
            float(item["done"]) for item in conversion_rows if item["state"] == "running"
        )
        conversion_x = completed_output + positions_per_pgn * running_done
        aggregate_pgn_rate = sum(
            float(item["rate"]) for item in conversion_rows if item["state"] == "running"
        )
        # When progress_done is available it has the completed-task PGN total even
        # without include_completed_progress. Use it to place the x position
        # correctly across all completed tasks, not just those with live progress_data.
        if isinstance(progress_done, dict) and positions_per_pgn > 0 and x_unit:
            completed_pgns = progress_done.get(x_unit, 0)
            if isinstance(completed_pgns, int) and completed_pgns > 0:
                estimated_x = positions_per_pgn * (completed_pgns + running_done)
                if estimated_x > conversion_x:
                    conversion_x = estimated_x
        known_totals = [float(item["total"]) for item in conversion_rows if item["total"] > 0]
        average_total = sum(known_totals) / len(known_totals) if known_totals else 0.0
        # Prefer the actual total from task configs over the active-task estimate.
        total_pgns_actual = progress_unit_totals.get(x_unit, 0) if x_unit else 0
        total_pgns = total_pgns_actual or (average_total * len(manifest["tasks"]))
        if positions_per_pgn > 0 and total_pgns > 0:
            conversion_total_estimate = max(
                int(conversion_x),
                int(round(positions_per_pgn * total_pgns)),
            )
        x_unit = "positions"
        for name in conversion_series_names:
            points_by_name[name] = [{
                "x": conversion_x,
                "y": aggregate_pgn_rate * positions_per_pgn,
            }]

    if is_selfplay and selfplay_rows:
        totals: dict[str, float] = {}
        games_done = 0.0
        aggregate_rate = 0.0
        for item in selfplay_rows:
            row_done = parse_float(item.get("done"))
            raw_series = item.get("series")
            if row_done is None or row_done <= 0 or not isinstance(raw_series, dict):
                continue
            games_done += row_done
            for name, value in raw_series.items():
                totals[name] = totals.get(name, 0.0) + float(value)
            rate = parse_float(item.get("rate"))
            if rate is not None and rate > 0:
                aggregate_rate += rate
        if aggregate_rate > 0:
            points_by_name["games/s"] = [{
                "x": games_done,
                "y": aggregate_rate,
            }]
        if "games/s" in points_by_name:
            options_by_name["games/s"] = {"scale": "linear", "smooth": True}

    x_total = progress_unit_totals.get(x_unit) if x_unit else None
    for name, points in sprt_aggregate_graph_points(
        sprt_rows,
        sprt_series_names,
        x_total=x_total if isinstance(x_total, int) else None,
        hypothesis=manifest_metadata(manifest).get("sprt_hypothesis"),
    ).items():
        points_by_name[name] = points
        if sprt_series_names.get(name) == "llr" and sprt_llr_bound is not None:
            options_by_name.setdefault(name, {}).update({
                "max": sprt_llr_bound,
                "min": -sprt_llr_bound,
            })

    series = []
    for name, points in points_by_name.items():
        points.sort(key=lambda point: point["x"])
        if len(points) >= 2 or (is_labeling and points) or (is_conversion and points) or (is_selfplay and name == "games/s" and points) or (name.lower() == "ci" and points):
            series.append(graph_series_with_options(name, points, options_by_name.get(name)))
    if not series:
        if live_task_graphs:
            return max(
                live_task_graphs,
                key=lambda graph: sum(
                    len(item.get("points", []))
                    for item in graph.get("series", [])
                    if isinstance(item, dict)
                ),
            )
        return None
    result = {
        "version": PROGRESS_GRAPH_VERSION,
        "x_unit": x_unit,
        "series": series,
    }
    if is_conversion:
        if conversion_total_estimate is not None:
            result["x_total"] = conversion_total_estimate
    if is_selfplay and selfplay_rows:
        wins = int(totals.get("wins", 0.0))
        draws = int(totals.get("draws", 0.0))
        losses = int(totals.get("losses", 0.0))
        games = wins + draws + losses
        result["selfplay"] = {
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "draw_percent": 100.0 * draws / games if games else 0.0,
        }
    if isinstance(x_total, int) and x_total > 0:
        result["x_total"] = x_total
    return result

def elo_score_rate(elo: float) -> float:
    return 1.0 / (1.0 + math.pow(10.0, -elo / 400.0))

def score_rate_elo(score_rate: float) -> float:
    bounded = min(1.0 - 1e-12, max(1e-12, score_rate))
    return 400.0 * math.log10(bounded / (1.0 - bounded))

def pentanomial_elo_ci(pentanomial: list[int]) -> tuple[float, float] | None:
    """Return pooled Elo and its 95% half-width from paired game results.

    A pentanomial bucket index represents a pair score of index / 2, or a
    per-game score rate of index / 4.  Treating opening pairs as the
    independent observations preserves the color/opening correlation that a
    WDL-only interval loses.  At least two non-identical pairs are required;
    reporting zero uncertainty for an all-identical sample is misleading.
    """
    if len(pentanomial) != 5 or any(count < 0 for count in pentanomial):
        return None
    pairs = sum(pentanomial)
    if pairs < 2:
        return None
    score_rate = sum(index * count for index, count in enumerate(pentanomial)) / (4.0 * pairs)
    if not 0.0 < score_rate < 1.0:
        return None
    squared_error = sum(
        count * (index / 4.0 - score_rate) ** 2
        for index, count in enumerate(pentanomial)
    )
    sample_variance = squared_error / (pairs - 1)
    if sample_variance <= 0.0:
        return None
    score_standard_error = math.sqrt(sample_variance / pairs)
    elo = score_rate_elo(score_rate)
    elo_derivative = 400.0 / (math.log(10.0) * score_rate * (1.0 - score_rate))
    return elo, 1.96 * score_standard_error * elo_derivative

def summary_sprt_hypothesis(summary: dict[str, Any]) -> dict[str, Any]:
    metadata = summary.get("metadata")
    hypothesis = metadata.get("sprt_hypothesis") if isinstance(metadata, dict) else None
    return sprt_llr.hypothesis_from_parameters(hypothesis)

def pooled_sprt_llr(
    hypothesis: dict[str, Any],
    pentanomial: list[int] | None,
    wdl: list[int] | None,
) -> float | None:
    """The run's LLR from its pooled pairs, else its pooled games.

    Per-shard LLRs are not additive (see forge_lib/sprt_llr.py); None when
    the shards reported neither pairs nor W/D/L.
    """
    elo0, elo1 = float(hypothesis["elo0"]), float(hypothesis["elo1"])
    model = str(hypothesis["model"])
    if pentanomial is not None and sum(pentanomial) > 0:
        return sprt_llr.pentanomial_llr(pentanomial, elo0, elo1, model)
    if wdl is not None and sum(wdl) > 0:
        wins, draws, losses = wdl
        return sprt_llr.trinomial_llr(losses, draws, wins, elo0, elo1, model)
    return None

# The pooled LLR is refitted at this many points along the graph at most.
SPRT_LLR_GRAPH_POINTS = 400

def sprt_aggregate_graph_points(
    rows: list[dict[str, Any]],
    series_names: dict[str, str],
    *,
    x_total: int | None = None,
    hypothesis: dict[str, Any] | None = None,
) -> dict[str, list[dict[str, float]]]:
    if not rows or not series_names:
        return {}
    points: dict[str, list[dict[str, float]]] = {
        name: ([{"x": 0.0, "y": 0.0}] if field_name == "llr" else [])
        for name, field_name in series_names.items()
    }
    weighted_score = 0.0
    weight_total = 0
    weighted_ci_squares = 0.0
    ci_weight_total = 0
    cumulative_done = 0
    llr_total = 0.0
    llr_seen = False
    pentanomial = [0, 0, 0, 0, 0]
    pentanomial_seen = False
    wdl = [0, 0, 0]
    wdl_seen = False
    llr_hypothesis = sprt_llr.hypothesis_from_parameters(hypothesis)
    wants_llr = "llr" in series_names.values()
    llr_step = max(1, -(-len(rows) // SPRT_LLR_GRAPH_POINTS))
    def row_x(row: dict[str, Any]) -> float:
        try:
            return float(row["x"])
        except (KeyError, TypeError, ValueError):
            return math.inf

    ordered_rows = sorted(rows, key=row_x)
    for row_index, row in enumerate(ordered_rows):
        x = row_x(row)
        if not math.isfinite(x):
            continue
        done = row.get("done")
        fields = row.get("fields")
        if not isinstance(done, int) or done <= 0 or not isinstance(fields, dict):
            continue
        cumulative_done += done
        x = float(cumulative_done)
        elo = progress_field_float(fields, "elo", "elo~", "Elo")
        if elo is not None:
            weighted_score += elo_score_rate(elo) * done
            weight_total += done
        ci = progress_field_float(fields, "ci", "err", "error", "+/-", "elo_ci")
        if ci is not None and ci >= 0:
            weighted_ci_squares += (ci * done) ** 2
            ci_weight_total += done
        pentanomial_text = normalize_progress_fields(fields).get("pentanomial")
        if isinstance(pentanomial_text, str):
            parts = pentanomial_text.split("-")
            if len(parts) == 5 and all(part.isdigit() for part in parts):
                for index, part in enumerate(parts):
                    pentanomial[index] += int(part)
                pentanomial_seen = True
        wdl_text = normalize_progress_fields(fields).get("wdl")
        if isinstance(wdl_text, str):
            parts = wdl_text.split("/")
            if len(parts) == 3 and all(part.isdigit() for part in parts):
                for index, part in enumerate(parts):
                    wdl[index] += int(part)
                wdl_seen = True
        llr, _bound = progress_field_llr(fields)
        if math.isfinite(llr):
            llr_total += llr
            llr_seen = True
        if wants_llr and (pentanomial_seen or wdl_seen):
            # Refitting the pooled LLR at every 2-game shard is too slow for
            # a 10000-game run; a few hundred points draw the same line.
            if row_index % llr_step == 0 or row_index == len(ordered_rows) - 1:
                pooled = pooled_sprt_llr(
                    llr_hypothesis,
                    pentanomial if pentanomial_seen else None,
                    wdl if wdl_seen else None,
                )
                if pooled is not None:
                    llr_total = pooled
                    llr_seen = True
            else:
                llr_seen = False
        for name, field_name in series_names.items():
            if field_name == "elo" and weight_total > 0 and cumulative_done >= SPRT_ELO_GRAPH_MIN_GAMES:
                paired = pentanomial_elo_ci(pentanomial) if pentanomial_seen else None
                points[name].append({
                    "x": x,
                    "y": paired[0] if paired is not None else score_rate_elo(weighted_score / weight_total),
                })
            elif field_name == "llr" and llr_seen:
                points[name].append({"x": x, "y": llr_total})
            elif field_name == "ci" and cumulative_done >= SPRT_ELO_GRAPH_MIN_GAMES:
                pooled = pentanomial_elo_ci(pentanomial) if pentanomial_seen else None
                if pooled is not None:
                    points[name].append({"x": x, "y": pooled[1]})
                elif not pentanomial_seen and ci_weight_total > 0:
                    points[name].append({"x": x, "y": math.sqrt(weighted_ci_squares) / ci_weight_total})
    return {name: values for name, values in points.items() if values}

def progress_history_path(manifest: dict[str, Any]) -> Path:
    return state_dir(manifest) / PROGRESS_HISTORY_NAME

def finished_progress_cache_path(manifest: dict[str, Any]) -> Path:
    return state_dir(manifest) / FINISHED_PROGRESS_CACHE_NAME

def needs_finished_progress_rollup(manifest_kind: str) -> bool:
    """Whether the headline pools per-task stats across finished tasks.

    SPRT reports one elo/LLR estimate for the whole run, so every finished
    shard has to keep contributing after it stops being an active row.
    """
    return manifest_kind == "sprt"

def finished_progress_stamp(manifest: dict[str, Any], task: dict[str, Any]) -> str:
    """Cheap identity for a task's log, so a re-run invalidates its entry.

    A stat is ~1000x cheaper than tailing and regexing the log, which keeps
    the fast path fast while `forge retry` still gets fresh numbers.
    """
    try:
        stat = task_log_path(manifest, task).stat()
    except OSError:
        return ""
    return f"{stat.st_mtime_ns}:{stat.st_size}"

def load_finished_progress_cache(manifest: dict[str, Any]) -> dict[str, tuple[str, dict[str, Any]]]:
    """Final progress of finished tasks, keyed by task id.

    A finished task's log never changes again, so parsing it once and
    replaying the result keeps `status --json` off the per-task read path
    it exists to avoid. Later lines win, so a re-run task self-corrects.
    """
    try:
        lines = finished_progress_cache_path(manifest).read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    cached: dict[str, tuple[str, dict[str, Any]]] = {}
    for line in lines:
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        task_id = str(entry.get("task") or "") if isinstance(entry, dict) else ""
        data = normalize_progress_data(entry.get("data")) if task_id else None
        if task_id and data is not None:
            cached[task_id] = (str(entry.get("stamp") or ""), data)
    return cached

def append_finished_progress_cache(
    manifest: dict[str, Any],
    entries: list[tuple[str, str, dict[str, Any]]],
) -> None:
    if not entries:
        return
    path = finished_progress_cache_path(manifest)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            for task_id, stamp, data in entries:
                file.write(
                    json.dumps(
                        {"task": task_id, "stamp": stamp, "data": data},
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
    except OSError:
        return

def progress_history_entry(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    x = parse_float(raw.get("x"))
    if x is None or x < 0:
        return None
    raw_series = raw.get("series")
    if not isinstance(raw_series, dict):
        return None
    series: dict[str, float] = {}
    for key, value in raw_series.items():
        name = str(key).strip()
        y = parse_float(value)
        if name and y is not None:
            series[name] = y
    if not series:
        return None
    entry: dict[str, Any] = {
        "epoch": parse_float(raw.get("epoch")) or 0.0,
        "x": float(x),
        "series": series,
    }
    x_unit = str(raw.get("x_unit") or "").strip()
    if x_unit:
        entry["x_unit"] = x_unit
    x_total = parse_int(raw.get("x_total"))
    if x_total is not None and x_total > 0:
        entry["x_total"] = x_total
    return entry

def load_progress_history(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    path = progress_history_path(manifest)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    entries: list[dict[str, Any]] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            continue
        entry = progress_history_entry(raw)
        if entry is not None:
            entries.append(entry)
    entries.sort(key=lambda entry: (float(entry["x"]), float(entry.get("epoch") or 0.0)))
    return entries


THROUGHPUT_MIN_WINDOW_SECONDS = 300.0
THROUGHPUT_WINDOW_CYCLES = 4


def process_throughput(
    events: list[tuple[float, str, int]],
    active_processes: list[str],
    now_epoch: float,
) -> float | None:
    """Units per second the active worker processes deliver.

    Each process's rate comes from the spacing of its own recent completions,
    which includes the idle time between tasks (claim, setup, sync) that a
    task's elapsed time leaves out. Summing per-process rates over the
    processes working now avoids the aliasing of counting completions in a
    short window: with hundreds of slots that start together, tasks finish
    in waves about one task long, and a window of similar length swings
    between crests and troughs (174 to 427 games/min on a steady run).
    """
    if not events or not active_processes:
        return None
    by_process: dict[str, list[tuple[float, int]]] = {}
    for completed, process, units in events:
        by_process.setdefault(process, []).append((completed, units))
    # Long enough for several completions per process, however long a task is.
    spacings = []
    for completions in by_process.values():
        completions.sort()
        spacings.extend(b[0] - a[0] for a, b in zip(completions, completions[1:]) if b[0] > a[0])
    typical = sorted(spacings)[len(spacings) // 2] if spacings else 0.0
    window = max(THROUGHPUT_MIN_WINDOW_SECONDS, THROUGHPUT_WINDOW_CYCLES * typical)
    rates: dict[str, float] = {}
    for process, completions in by_process.items():
        recent = [item for item in completions if 0 <= now_epoch - item[0] <= window]
        if len(recent) < 2 or recent[-1][0] <= recent[0][0]:
            continue
        rates[process] = sum(units for _epoch, units in recent[1:]) / (recent[-1][0] - recent[0][0])
    if not rates:
        return None
    # A process that has not finished two tasks yet (a worker that just
    # joined) counts at the fleet's typical rate.
    typical_rate = sorted(rates.values())[len(rates) // 2]
    return sum(rates.get(process, typical_rate) for process in active_processes)


def recent_progress_rate(
    manifest: dict[str, Any],
    *,
    unit: str,
    window_seconds: float = 60.0,
) -> float | None:
    history = [
        entry for entry in load_progress_history(manifest)
        if str(entry.get("x_unit") or "") == unit and float(entry.get("epoch") or 0.0) > 0
    ]
    if len(history) < 2:
        return None
    latest = history[-1]
    latest_epoch = float(latest["epoch"])
    # A series that stopped being written -- the run changed which unit it
    # graphs, or stalled outright -- would otherwise keep serving the rate
    # from its final window forever, long after it stopped being true.
    if epoch() - latest_epoch > max(window_seconds, 120.0):
        return None
    baseline = next(
        (entry for entry in history if latest_epoch - float(entry["epoch"]) <= window_seconds),
        latest,
    )
    elapsed = latest_epoch - float(baseline["epoch"])
    delta = float(latest["x"]) - float(baseline["x"])
    if elapsed < 10 or delta <= 0:
        return None
    return delta / elapsed

def progress_graph_snapshot(graph: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(graph, dict):
        return None
    raw_series = graph.get("series")
    if not isinstance(raw_series, list):
        return None
    values: dict[str, float] = {}
    x_values: list[float] = []
    for item in raw_series:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        points = item.get("points")
        if not name or not isinstance(points, list):
            continue
        best: dict[str, float] | None = None
        for point in points:
            if not isinstance(point, dict):
                continue
            x = parse_float(point.get("x"))
            y = parse_float(point.get("y"))
            if x is None or y is None:
                continue
            if best is None or x > best["x"]:
                best = {"x": float(x), "y": float(y)}
        if best is None or best["x"] <= 0:
            continue
        values[name] = best["y"]
        x_values.append(best["x"])
    if not values or not x_values:
        return None
    snapshot: dict[str, Any] = {
        "epoch": time.time(),
        "x": max(x_values),
        "series": values,
    }
    x_unit = str(graph.get("x_unit") or "").strip()
    if x_unit:
        snapshot["x_unit"] = x_unit
    x_total = parse_int(graph.get("x_total"))
    if x_total is not None and x_total > 0:
        snapshot["x_total"] = x_total
    return snapshot

def append_progress_history(
    manifest: dict[str, Any],
    snapshot: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    history = load_progress_history(manifest)
    if snapshot is None:
        return history
    entry = progress_history_entry(snapshot)
    if entry is None:
        return history
    last_x = max((float(item["x"]) for item in history), default=-1.0)
    if float(entry["x"]) <= last_x:
        return history
    path = progress_history_path(manifest)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
    except OSError:
        return history
    history.append(entry)
    return history

def progress_graph_from_history(
    history: list[dict[str, Any]],
    fallback_graph: dict[str, Any] | None,
    *,
    kind: str = "",
) -> dict[str, Any] | None:
    points_by_name: dict[str, list[dict[str, float]]] = {}
    options_by_name: dict[str, dict[str, Any]] = {}
    x_unit = ""
    x_total: int | None = None
    selfplay_rate_graph = (
        isinstance(fallback_graph, dict)
        and any(
            str(item.get("name") or "").lower() == "games/s"
            for item in fallback_graph.get("series", [])
            if isinstance(item, dict)
        )
    ) or any(
        isinstance(entry.get("series"), dict) and "games/s" in entry["series"]
        for entry in history
    )
    is_selfplay = kind.lower() == "selfplay" or selfplay_rate_graph or (
        isinstance(fallback_graph, dict) and isinstance(fallback_graph.get("selfplay"), dict)
    )
    current_max_x: float | None = None
    selfplay_samples: list[tuple[float, float]] = []
    if isinstance(fallback_graph, dict):
        raw_fallback_series = fallback_graph.get("series")
        if isinstance(raw_fallback_series, list):
            if is_selfplay:
                max_points: list[float] = []
                for item in raw_fallback_series:
                    if not isinstance(item, dict):
                        continue
                    points = item.get("points")
                    if not isinstance(points, list):
                        continue
                    for point in points:
                        if not isinstance(point, dict):
                            continue
                        x = parse_float(point.get("x"))
                        if x is not None:
                            max_points.append(x)
                if max_points:
                    current_max_x = max(max_points)
            for item in raw_fallback_series:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                if name:
                    options_by_name[name] = progress_series_options(item, kind=kind, field=name)
    for entry in history:
        x = parse_float(entry.get("x"))
        if x is None:
            continue
        if not x_unit:
            x_unit = str(entry.get("x_unit") or "").strip()
        entry_x_total = parse_int(entry.get("x_total"))
        if entry_x_total is not None and entry_x_total > 0:
            x_total = entry_x_total
        series = entry.get("series")
        if not isinstance(series, dict):
            continue
        if is_selfplay and current_max_x is not None and x > current_max_x:
            continue
        if is_selfplay and selfplay_rate_graph:
            epoch = parse_float(entry.get("epoch"))
            measured_rate: float | None = None
            if epoch is not None:
                baseline = next(
                    (
                        sample for sample in selfplay_samples
                        if epoch - sample[1] <= 60.0
                    ),
                    None,
                )
                if baseline is not None:
                    baseline_x, baseline_epoch = baseline
                    elapsed = epoch - baseline_epoch
                    if elapsed >= 10.0 and x > baseline_x:
                        measured_rate = (x - baseline_x) / elapsed
                selfplay_samples.append((x, epoch))
            series = {"games/s": measured_rate} if measured_rate is not None else {}
        elif is_selfplay and "games/s" in series:
            series = {"games/s": series["games/s"]}
        elif is_selfplay and all(name in series for name in ("wins", "draws", "losses")):
            series = {}
        elif is_selfplay:
            series = {name: value for name, value in series.items() if str(name).lower() == "balance"}
        for name, value in series.items():
            if kind.lower() == "sprt" and str(name).lower() in {"elo", "ci"} and x < SPRT_ELO_GRAPH_MIN_GAMES:
                continue
            y = parse_float(value)
            if y is None:
                continue
            point: dict[str, float] = {"x": float(x), "y": y}
            epoch = parse_float(entry.get("epoch"))
            if epoch is not None and epoch > 0:
                point["t"] = epoch
            points_by_name.setdefault(str(name), []).append(point)
    if selfplay_rate_graph and not points_by_name:
        for item in fallback_graph.get("series", []):
            if not isinstance(item, dict) or str(item.get("name") or "").lower() != "games/s":
                continue
            points = item.get("points")
            if isinstance(points, list):
                points_by_name["games/s"] = [
                    {"x": float(point["x"]), "y": float(point["y"])}
                    for point in points
                    if isinstance(point, dict)
                    and parse_float(point.get("x")) is not None
                    and parse_float(point.get("y")) is not None
                ]
            break
    if not x_unit and isinstance(fallback_graph, dict):
        x_unit = str(fallback_graph.get("x_unit") or "").strip()
    if x_total is None and isinstance(fallback_graph, dict):
        parsed_total = parse_int(fallback_graph.get("x_total"))
        if parsed_total is not None and parsed_total > 0:
            x_total = parsed_total
    series: list[dict[str, Any]] = []
    for name, raw_points in points_by_name.items():
        by_x: dict[float, dict[str, float]] = {}
        for point in raw_points:
            by_x[float(point["x"])] = point
        points = [by_x[x] for x in sorted(by_x)]
        if name.lower() in ZERO_ORIGIN_PROGRESS_SERIES and (not points or points[0]["x"] > 0.0):
            points = [{"x": 0.0, "y": 0.0}, *points]
        if len(points) >= 2:
            series.append(graph_series_with_options(name, points, options_by_name.get(name)))
    if not series:
        return None
    result: dict[str, Any] = {
        "version": PROGRESS_GRAPH_VERSION,
        "x_unit": x_unit,
        "series": series,
    }
    if x_total is not None and x_total > 0:
        result["x_total"] = x_total
    if is_selfplay and isinstance(fallback_graph, dict) and isinstance(fallback_graph.get("selfplay"), dict):
        result["selfplay"] = fallback_graph["selfplay"]
    return result

def run_progress_history_graph(
    manifest: dict[str, Any],
    current_graph: dict[str, Any] | None,
    *,
    completed_tasks: int | None = None,
) -> dict[str, Any] | None:
    snapshot = progress_graph_snapshot(current_graph)
    history = append_progress_history(manifest, snapshot)
    current = progress_history_entry(snapshot)
    if current is not None:
        current_x = float(current["x"])
        history = [entry for entry in history if float(entry["x"]) != current_x]
        history.append(current)
        history.sort(key=lambda entry: (float(entry["x"]), float(entry.get("epoch") or 0.0)))
    kind = str(manifest_metadata(manifest).get("kind") or manifest.get("kind") or "")
    if (
        current_graph is not None
        and kind.lower() in {"selfplay-to-bullet", "label-pgn", "label-tb"}
        and len(history) < 2
    ):
        return current_graph
    if all(task_complete(manifest, task) for task in manifest.get("tasks", [])):
        if current_graph is not None and (
            not isinstance(current_graph.get("selfplay"), dict)
            or any(
                str(item.get("name") or "").lower() == "games/s"
                for item in current_graph.get("series", [])
                if isinstance(item, dict)
            )
        ):
            return current_graph
        result = progress_graph_from_history(
            history,
            current_graph,
            kind=kind,
        )
    else:
        result = progress_graph_from_history(
            history,
            current_graph,
            kind=kind,
        )
    return add_unbounded_label_graph_total(
        manifest,
        result,
        completed_tasks=completed_tasks,
        history=history,
    )


def add_unbounded_label_graph_total(
    manifest: dict[str, Any],
    graph: dict[str, Any] | None,
    *,
    completed_tasks: int | None,
    history: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Give unlimited label graphs an approximate, non-autoscaling x-axis."""
    if not isinstance(graph, dict) or str(manifest.get("kind") or "").lower() != "label":
        return graph
    if not any(
        isinstance(task, dict)
        and "--max-records 0" in str(task.get("command") or "")
        for task in manifest.get("tasks") or []
    ):
        return graph
    if parse_int(graph.get("x_total")) not in (None, 0):
        return graph
    total_tasks = len(manifest.get("tasks") or [])
    if not isinstance(completed_tasks, int) or completed_tasks < 2 or total_tasks <= completed_tasks:
        return graph
    observed_x = max(
        (
            float(entry["x"])
            for entry in history
            if parse_float(entry.get("x")) is not None and float(entry["x"]) > 0
        ),
        default=0.0,
    )
    current_x = progress_graph_snapshot(graph)
    if isinstance(current_x, dict) and isinstance(current_x.get("x"), (int, float)):
        observed_x = max(observed_x, float(current_x["x"]))
    if observed_x <= 0:
        return graph
    estimated_total = max(observed_x, int(round(observed_x * total_tasks / completed_tasks)))
    result = dict(graph)
    result["x_total"] = estimated_total
    result["x_total_estimate"] = True
    return result

def sprt_summary_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows = summary.get("rows")
    if isinstance(rows, list):
        return [row for row in rows if isinstance(row, dict)]
    active = summary.get("active")
    if isinstance(active, list):
        return [row for row in active if isinstance(row, dict)]
    return []

def summary_is_sprt(summary: dict[str, Any]) -> bool:
    metadata = summary.get("metadata")
    if isinstance(metadata, dict) and str(metadata.get("kind") or "").lower() == "sprt":
        return True
    for row in sprt_summary_rows(summary):
        label = str(row.get("label") or "").lower()
        if label == "sprt" or label.startswith("sprt:") or label.startswith("sprt-"):
            return True
    return False

def sprt_aggregate_stats(summary: dict[str, Any]) -> dict[str, Any]:
    if not summary_is_sprt(summary):
        return {}

    weighted_score = 0.0
    weighted_los = 0.0
    weighted_draw = 0.0
    weighted_ci_squares = 0.0
    weight_total = 0
    los_weight_total = 0
    draw_weight_total = 0
    ci_weight_total = 0
    llr_total = 0.0
    llr_count = 0
    llr_bound: float | None = None
    llr_mixed_bound = False
    wins = draws = losses = 0
    pentanomial = [0, 0, 0, 0, 0]
    wdl_available = False
    pentanomial_available = False

    for row in sprt_summary_rows(summary):
        data = row.get("progress_data")
        if not isinstance(data, dict):
            continue
        done = data.get("done")
        if not isinstance(done, int) or done <= 0:
            continue
        fields = data.get("fields")
        if not isinstance(fields, dict):
            continue
        normalized_fields = normalize_progress_fields(fields)
        wdl_text = normalized_fields.get("wdl")
        if isinstance(wdl_text, str):
            parts = wdl_text.split("/")
            if len(parts) == 3 and all(part.isdigit() for part in parts):
                row_wins, row_draws, row_losses = (int(part) for part in parts)
                wins += row_wins
                draws += row_draws
                losses += row_losses
                wdl_available = True
        pentanomial_text = normalized_fields.get("pentanomial")
        if isinstance(pentanomial_text, str):
            parts = pentanomial_text.split("-")
            if len(parts) == 5 and all(part.isdigit() for part in parts):
                for index, part in enumerate(parts):
                    pentanomial[index] += int(part)
                pentanomial_available = True
        elo = progress_field_float(normalized_fields, "elo", "elo~", "Elo")
        llr, bound = progress_field_llr(normalized_fields)
        if math.isfinite(llr):
            llr_total += llr
            llr_count += 1
            if bound is not None:
                if llr_bound is None:
                    llr_bound = bound
                elif not math.isclose(llr_bound, bound, rel_tol=1e-9, abs_tol=1e-9):
                    llr_mixed_bound = True
        if elo is None:
            continue
        weighted_score += elo_score_rate(elo) * done
        weight_total += done
        ci = progress_field_float(normalized_fields, "ci", "err", "error", "+/-", "elo_ci")
        if ci is not None and ci >= 0:
            weighted_ci_squares += (ci * done) ** 2
            ci_weight_total += done
        los = progress_field_float(normalized_fields, "los", "LOS")
        if los is not None:
            weighted_los += los * done
            los_weight_total += done
        draw = progress_field_float(normalized_fields, "draw", "DrawRatio", "draw_ratio")
        if draw is not None:
            weighted_draw += draw * done
            draw_weight_total += done

    if weight_total <= 0:
        return {}
    hypothesis = summary_sprt_hypothesis(summary)
    pooled_llr = pooled_sprt_llr(
        hypothesis,
        pentanomial if pentanomial_available else None,
        [wins, draws, losses] if wdl_available else None,
    )
    llr_lower: float | None = -llr_bound if llr_bound is not None else None
    if pooled_llr is not None:
        llr_total = pooled_llr
        llr_count = max(llr_count, 1)
        llr_lower, llr_bound = sprt_llr.llr_bounds(float(hypothesis["alpha"]), float(hypothesis["beta"]))
        llr_mixed_bound = False
    return {
        "weighted_score": weighted_score,
        "weighted_los": weighted_los,
        "weighted_draw": weighted_draw,
        "weighted_ci_squares": weighted_ci_squares,
        "weight_total": weight_total,
        "los_weight_total": los_weight_total,
        "draw_weight_total": draw_weight_total,
        "ci_weight_total": ci_weight_total,
        "llr_total": llr_total,
        "llr_count": llr_count,
        "llr_bound": llr_bound,
        "llr_lower": llr_lower,
        "llr_mixed_bound": llr_mixed_bound,
        "wdl": [wins, draws, losses] if wdl_available else None,
        "pentanomial": pentanomial if pentanomial_available else None,
    }

def pooled_los_percent(elo: float, ci: float) -> float:
    """LOS from a pooled elo estimate and its 95% half-width.

    LOS = Phi(elo / sigma) with sigma = ci / 1.96. Per-shard LOS values
    cannot be averaged: with ~26-game shards each one sits near 50% no
    matter how strong the pooled evidence is, so the mean regresses to
    50% (observed: elo=+7.4 ci=14.8 displayed los=54.6%, true ~84%).
    """
    z = elo / (ci / 1.96)
    return 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))

def sprt_pooled_elo_ci(stats: dict[str, Any]) -> tuple[float, float | None]:
    """The run's pooled Elo and its 95% half-width (None when unknown)."""
    weight_total = int(stats["weight_total"])
    pentanomial = stats.get("pentanomial")
    paired_estimate = pentanomial_elo_ci(pentanomial) if isinstance(pentanomial, list) else None
    if paired_estimate is not None:
        return paired_estimate
    pooled_elo = score_rate_elo(float(stats["weighted_score"]) / weight_total)
    ci_weight_total = int(stats["ci_weight_total"])
    if not isinstance(pentanomial, list) and ci_weight_total > 0:
        return pooled_elo, math.sqrt(float(stats["weighted_ci_squares"])) / ci_weight_total
    return pooled_elo, None

def sprt_aggregate_fields(summary: dict[str, Any]) -> list[str]:
    stats = sprt_aggregate_stats(summary)
    if not stats:
        return []
    pooled_elo, pooled_ci = sprt_pooled_elo_ci(stats)
    fields = [f"elo={pooled_elo:+.1f}"]
    if pooled_ci is not None:
        fields.append(f"ci={pooled_ci:.1f}")
    else:
        pooled_ci = 0.0
    if int(stats["llr_count"]) > 0:
        fields.append(format_llr_field(
            float(stats["llr_total"]),
            stats.get("llr_bound") if isinstance(stats.get("llr_bound"), (int, float)) else None,
            bool(stats.get("llr_mixed_bound")),
        ))
    # LOS is only emitted when it can be pooled from elo and ci; the
    # per-shard average kept in weighted_los is misleading (see
    # pooled_los_percent) so a run without ci gets no los field at all.
    if math.isfinite(pooled_elo) and pooled_ci > 0:
        fields.append(f"los={pooled_los_percent(pooled_elo, pooled_ci):.1f}%")
    draw_weight_total = int(stats["draw_weight_total"])
    if draw_weight_total > 0:
        fields.append(f"draw={float(stats['weighted_draw']) / draw_weight_total:.1f}%")
    return fields

def sprt_recorded_checkpoint_decision(summary: dict[str, Any]) -> dict[str, Any] | None:
    stop = summary.get("stop")
    if not isinstance(stop, dict) or stop.get("reason") != "aggregate_sprt_decision":
        return None
    decision = stop.get("decision")
    if isinstance(decision, dict) and decision.get("reason") == SPRT_CHECKPOINT_REASON:
        return decision
    return None

def sprt_aggregate_decision(summary: dict[str, Any]) -> dict[str, Any] | None:
    if (recorded := sprt_recorded_checkpoint_decision(summary)) is not None:
        return recorded
    stats = sprt_aggregate_stats(summary)
    if not stats or int(stats.get("llr_count") or 0) <= 0:
        return None
    if bool(stats.get("llr_mixed_bound")):
        return None
    bound = stats.get("llr_bound")
    if not isinstance(bound, (int, float)) or not math.isfinite(float(bound)) or float(bound) <= 0.0:
        return None
    llr = float(stats["llr_total"])
    bound = abs(float(bound))
    lower = stats.get("llr_lower")
    lower = float(lower) if isinstance(lower, (int, float)) and math.isfinite(float(lower)) else -bound
    if llr >= bound:
        side = "H1"
        result = "accepted"
    elif llr <= lower:
        side = "H0"
        result = "rejected"
    else:
        return None
    return {
        "reason": "aggregate_sprt_bound",
        "side": side,
        "result": result,
        "llr": llr,
        "bound": bound,
        "percent": llr / bound * 100.0,
        "games": int(stats["weight_total"]),
    }

SPRT_CHECKPOINT_REASON = "reject_checkpoint"

def sprt_reject_checkpoints(manifest: dict[str, Any]) -> list[int]:
    """Game counts from the run's --reject-at, ascending."""
    template = manifest.get("template")
    parameters = template.get("parameters") if isinstance(template, dict) else None
    raw = parameters.get("reject_at") if isinstance(parameters, dict) else None
    if raw is None or str(raw).strip() == "":
        return []
    return parse_reject_at(str(raw))

def parse_reject_at(text: str) -> list[int]:
    counts: set[int] = set()
    for item in text.split(","):
        item = item.strip()
        if not item.isdigit() or int(item) <= 0:
            raise SystemExit(f"sprt: --reject-at {text!r}: expected positive game counts such as 2000,4000")
        counts.add(int(item))
    return sorted(counts)

def sprt_checkpoints_path(manifest: dict[str, Any]) -> Path:
    return state_dir(manifest) / "checkpoints.json"

def sprt_checkpoint_decision(manifest: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any] | None:
    """Check each --reject-at count once, when the pooled games first reach it.

    A checkpoint rejects the candidate when the 95% upper bound is below
    zero (elo + ci < 0).  Every check is recorded in checkpoints.json, so a
    checkpoint is judged on the games at the moment it was reached and is
    never looked at again; checking continuously would raise the chance of
    rejecting a real gain.
    """
    checkpoints = sprt_reject_checkpoints(manifest)
    if not checkpoints:
        return None
    stats = sprt_aggregate_stats(summary)
    if not stats:
        return None
    games = int(stats["weight_total"])
    path = sprt_checkpoints_path(manifest)
    record = read_state_json(path)
    checked = record.get("checked") if isinstance(record, dict) else None
    if not isinstance(checked, list):
        checked = []
    checked_counts = {int(item["games_at"]) for item in checked if isinstance(item, dict) and "games_at" in item}
    reached = [count for count in checkpoints if count <= games and count not in checked_counts]
    if not reached:
        return None
    elo, ci = sprt_pooled_elo_ci(stats)
    if ci is None or not math.isfinite(elo) or not math.isfinite(ci):
        return None
    rejected = elo + ci < 0.0
    checkpoint = reached[-1]
    for count in reached:
        checked.append({
            "games_at": count,
            "games": games,
            "elo": elo,
            "ci": ci,
            "rejected": rejected and count == checkpoint,
            "checked_at": now(),
        })
    state_dir(manifest).mkdir(parents=True, exist_ok=True)
    write_json(path, {"schema": SCHEMA, "checkpoints": checkpoints, "checked": checked})
    if not rejected:
        return None
    return {
        "reason": SPRT_CHECKPOINT_REASON,
        "side": "H0",
        "result": "rejected",
        "checkpoint": checkpoint,
        "elo": elo,
        "ci": ci,
        "games": games,
        "message": f"rejected at checkpoint {checkpoint}: elo {elo:+.1f} ±{ci:.1f}",
    }

PROGRESS_RESERVED_FIELDS = {"done", "total", "output", "output_rate", "rate"}

def normalize_progress_fields(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    fields: dict[str, str] = {}
    for key, value in raw.items():
        name = str(key).strip()
        text = str(value).strip() if value is not None else ""
        if text.lower() in {"nan", "+nan", "-nan", "inf", "+inf", "-inf"}:
            continue
        if name and text:
            fields[name] = text
    return fields

def progress_display_fields(config: dict[str, Any]) -> dict[str, str]:
    for key in ("display_fields", "fields"):
        fields = config.get(key)
        if isinstance(fields, dict):
            return {str(k): str(v) for k, v in fields.items()}
    return {}

def progress_match_fields(match: re.Match[str], config: dict[str, Any]) -> dict[str, str]:
    display_fields = progress_display_fields(config)
    fields: dict[str, str] = {}
    for key, value in match.groupdict().items():
        if key in PROGRESS_RESERVED_FIELDS or value is None:
            continue
        name = display_fields.get(key, key)
        text = str(value).strip()
        if name and text:
            fields[str(name)] = text
    return fields

def normalize_progress_data(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    data = dict(raw)
    done = data.get("done")
    if not isinstance(done, int):
        done = parse_int(str(done)) if done is not None else None
    if done is None:
        return None
    data["done"] = done

    total = data.get("total")
    if not isinstance(total, int):
        total = parse_int(str(total)) if total is not None else None
    if total is not None:
        data["total"] = total

    output = data.get("output")
    if not isinstance(output, int):
        output = parse_int(str(output)) if output is not None else None
    if output is not None:
        data["output"] = output

    rate = data.get("rate")
    if not isinstance(rate, (int, float)):
        rate = parse_float(str(rate)) if rate is not None else None
    if isinstance(rate, (int, float)) and rate > 0:
        data["rate"] = float(rate)
    fields = normalize_progress_fields(data.get("fields"))
    if fields:
        data["fields"] = fields
    else:
        data.pop("fields", None)

    kind = str(data.get("kind") or "").strip()
    if kind not in {"metadata", "subtask"}:
        kind = "metadata" if data.get("unit") else "subtask"
    data["kind"] = kind
    if data.get("eta_overdue"):
        data["eta_overdue"] = True
    else:
        data.pop("eta_overdue", None)
    if data.get("eta_estimate"):
        data["eta_estimate"] = True
    else:
        data.pop("eta_estimate", None)
    eta_s = data.get("eta_s")
    if isinstance(eta_s, (int, float)):
        data["eta_s"] = max(0.0, float(eta_s))
    else:
        eta_s = progress_eta_seconds(data.get("done"), data.get("total"), data.get("rate"))
        if eta_s is not None:
            data["eta_s"] = eta_s
        else:
            data.pop("eta_s", None)
    eta_epoch = data.get("eta_epoch")
    if isinstance(eta_epoch, (int, float)):
        data["eta_epoch"] = float(eta_epoch)
    else:
        data.pop("eta_epoch", None)
    data["text"] = progress_text(data)
    return data

def task_progress_candidate_paths(manifest: dict[str, Any], task: dict[str, Any]) -> list[Path]:
    paths = [task_log_path(manifest, task)]
    for output in task_outputs(task, manifest):
        if output not in paths:
            paths.append(output)
    return paths


def selfplay_pgn_progress_data(
    path: Path,
    config: Any,
    *,
    eta_epoch: float,
) -> dict[str, Any] | None:
    if path.suffix.lower() != ".pgn" or not isinstance(config, dict):
        return None
    try:
        text = log_tail(path)
    except OSError:
        return None
    done = len(re.findall(r"(?m)^\[Event(?:\s|$)", text))
    if done <= 0:
        return None
    total_value = config.get("total")
    total = total_value if isinstance(total_value, int) else parse_int(str(total_value)) if total_value is not None else None
    data: dict[str, Any] = {
        "kind": "metadata",
        "done": min(done, total) if isinstance(total, int) and total > 0 else done,
        "unit": str(config.get("unit") or "games"),
        "eta_epoch": eta_epoch,
    }
    if isinstance(total, int) and total > 0:
        data["total"] = total
    return normalize_progress_data(data)


# Bullet's ETA: "ETA: 05:26 · in 7h30m" or "ETA: 05:26 (in 7h30m)".
TRAINER_ETA_RE = re.compile(r"\bETA:\s+[^(·]*?(?:·\s+in|\(in)\s+([0-9dhms]+)")
# The single-GPU trainer gives only the wall-clock time: "ETA: 25/12 22:10".
TRAINER_ETA_AT_RE = re.compile(r"\bETA:\s+(\d{1,2})/(\d{1,2})\s+(\d{1,2}):(\d{2})\b")


def trainer_eta_seconds(line: str, eta_epoch: float) -> float | None:
    """Seconds left by the trainer's own ETA on a progress line, if it has one."""
    if (match := TRAINER_ETA_RE.search(line)) is not None:
        return parse_compact_duration(match.group(1))
    if (match := TRAINER_ETA_AT_RE.search(line)) is None:
        return None
    day, month, hour, minute = (int(value) for value in match.groups())
    year = time.localtime(eta_epoch).tm_year
    for candidate in (year, year + 1):  # an ETA in January, read in December
        try:
            at = time.mktime((candidate, month, day, hour, minute, 0, 0, 0, -1))
        except (OverflowError, ValueError):
            return None
        if at >= eta_epoch - 86400:
            return max(0.0, at - eta_epoch)
    return None


def parse_task_progress_text(text: str, config: Any, *, eta_epoch: float) -> dict[str, Any] | None:
    # Bullet colourises its live progress lines.  Remove terminal escapes
    # before applying a template regex so live progress (including ETA) is
    # parsed the same way as the graph parser below.
    text = ANSI_ESCAPE_RE.sub("", text)
    if isinstance(config, dict) and config.get("log_regex"):
        try:
            progress_re = re.compile(str(config["log_regex"]))
        except re.error:
            return None
        matched_lines: list[tuple[str, re.Match[str]]] = []
        for line in text.splitlines():
            match = progress_re.search(line)
            if match:
                matched_lines.append((line, match))
        cumulative_output: int | None = None
        if config.get("output_mode") == "sum":
            cumulative_output = 0
            previous_done: int | None = None
            for _line, match in matched_lines:
                matched_done = parse_int(match.groupdict().get("done"))
                matched_output = parse_int(match.groupdict().get("output"))
                if matched_done is not None and previous_done is not None and matched_done <= previous_done:
                    cumulative_output = 0
                if matched_output is not None:
                    cumulative_output += matched_output
                if matched_done is not None:
                    previous_done = matched_done
        # The first progress this attempt logged: a resumed task (a training
        # continuing after its last checkpoint) starts far from 0.
        start = next((value for _line, match in matched_lines
                      if (value := parse_int(match.groupdict().get("done"))) is not None), None)
        ordered = list(reversed(matched_lines))
        # A training logs two lines per superbatch: Bullet's, with its ETA to
        # the segment's end, and the progress filter's, without one.  Which
        # comes last is chance; the one with the ETA is used, or the ETA falls
        # back to the average rate and misses the batch-size schedule.
        latest = next((parse_int(m.groupdict().get("done")) for _l, m in ordered
                       if parse_int(m.groupdict().get("done")) is not None), None)
        if latest is not None:
            for index, (line, match) in enumerate(ordered[:12]):
                done = parse_int(match.groupdict().get("done"))
                if done is not None and done >= latest - 1 and trainer_eta_seconds(line, eta_epoch) is not None:
                    ordered.insert(0, ordered.pop(index))
                    break
        for line, match in ordered:
            done = parse_int(match.groupdict().get("done"))
            if done is None:
                continue
            total = parse_int(match.groupdict().get("total"))
            if total is None:
                total_value = config.get("total")
                total = total_value if isinstance(total_value, int) else parse_int(str(total_value)) if total_value is not None else None
            output = parse_int(match.groupdict().get("output"))
            if cumulative_output is not None:
                output = cumulative_output
            rate = parse_float(match.groupdict().get("rate"))
            data: dict[str, Any] = {
                "done": done,
                "unit": str(config.get("unit") or ""),
                "output_unit": str(config.get("output_unit") or "output"),
                "kind": "metadata",
                "eta_epoch": eta_epoch,
            }
            if total is not None:
                data["total"] = total
            if output is not None:
                data["output"] = output
            if rate is not None:
                data["rate"] = rate
            if start:
                data["start"] = start
            # Bullet already computes a wall-clock ETA.  Its displayed rate
            # is positions/s, not this template's progress unit (superbatches),
            # so use the trainer ETA rather than deriving one from that rate.
            # "ETA: 05:26 · in 7h30m" or "ETA: 05:26 (in 7h30m)".
            eta_s = trainer_eta_seconds(line, eta_epoch)
            if eta_s is not None:
                data["eta_s"] = eta_s
            fields = progress_match_fields(match, config)
            for key, value in sprt_progress_line_fields(line).items():
                fields.setdefault(key, value)
            for key, value in fastchess_progress_fields(text).items():
                fields.setdefault(key, value)
            if fields:
                data["fields"] = fields
            return normalize_progress_data(data)

    if isinstance(config, dict):
        for line in reversed(text.splitlines()):
            data = sprt_progress_line_data(line, config, eta_epoch=eta_epoch)
            if data is not None:
                return data
            data = fastchess_games_line_data(line, config, eta_epoch=eta_epoch)
            if data is not None:
                return data
        fc_fields = fastchess_progress_fields(text)
        if fc_fields:
            score_match = re.search(r"Score\s+of\s+\w+\s+vs\s+\w+:.*?\[\d+\.\d+\]\s+(?P<done>\d+)", text)
            if score_match:
                done = parse_int(score_match.group("done"))
                if done is not None:
                    data = {
                        "done": done,
                        "unit": str(config.get("unit") or "games"),
                        "kind": "metadata",
                        "eta_epoch": eta_epoch,
                        "fields": fc_fields,
                    }
                    total_value = config.get("total")
                    if total_value is not None:
                        data["total"] = total_value if isinstance(total_value, int) else parse_int(str(total_value))
                    return normalize_progress_data(data)

    progress_re = re.compile(r"\[\s*\d+/\d+\s+(\d+)\s*/\s*(\d+)\]")
    for line in reversed(text.splitlines()):
        match = progress_re.search(line)
        if match:
            done = int(match.group(1))
            total = int(match.group(2))
            return normalize_progress_data({"kind": "subtask", "done": done, "total": total, "eta_epoch": eta_epoch})
    return None

def with_log_head_start(path: Path, data: dict[str, Any], config: Any, *, eta_epoch: float) -> dict[str, Any]:
    """Take the attempt's first progress from the head of its log.

    The tail holds only the last lines: its first superbatch moves forward
    as the log grows, and a rate counted from it falls behind.  A task's log
    is rewritten for each attempt, so its head is this attempt's start.
    """
    try:
        with path.open("rb") as file:
            head = file.read(65536).decode("utf-8", errors="replace")
    except OSError:
        return data
    head_data = parse_task_progress_text(head, config, eta_epoch=eta_epoch)
    start = head_data.get("start") if isinstance(head_data, dict) else None
    if not isinstance(start, int) or start >= int(data["start"]):
        return data
    return {**data, "start": start}

TRAIN_PLAN_RE = re.compile(r"^forge-train-plan (\{.*\})\s*$", re.MULTILINE)
TRAIN_SEGMENT_BATCH_RE = re.compile(r"\bbatch_size=(\d+) batches_per_superbatch=\d+ start_superbatch=\d+ end_superbatch=\d+")

def training_batch_schedule(plan: dict[str, Any]) -> list[tuple[int, int]]:
    """``[(first superbatch, batch size), ...]`` from a build's batch_size and batch_size_from."""
    schedule: list[tuple[int, int]] = []
    if (size := parse_int(plan.get("batch_size"))) and size > 0:
        schedule.append((1, size))
    steps = plan.get("batch_size_from")
    for step in steps if isinstance(steps, list) else [steps]:
        if isinstance(step, dict):
            first, size = parse_int(step.get("superbatch")), parse_int(step.get("batch_size"))
            if first and size and size > 0:
                # "superbatch": 3500 means after it: the trainer logs "65536 from superbatch 3501".
                schedule.append((first + 1, size))
    return sorted(schedule)

def with_training_end(path: Path, data: dict[str, Any], tail: str) -> dict[str, Any]:
    """Count a segmented training to its real end, not the current segment's.

    Bullet runs a batch-size schedule in segments and logs each one's end
    (superbatch 2155/3500 of 4000), and its ETA runs to that end too.  The
    end comes from the plan line the train-gpu task prints from its build,
    else from the trainer's lr_superbatches; the ETA is extended by the rest,
    each superbatch scaled by its batch size against the current one.
    """
    done, total = data.get("done"), data.get("total")
    if not isinstance(done, int) or not isinstance(total, int) or total <= 0:
        return data
    try:
        with path.open("rb") as file:
            head = file.read(65536).decode("utf-8", errors="replace")
    except OSError:
        head = ""
    text = ANSI_ESCAPE_RE.sub("", head + "\n" + tail)
    plan: dict[str, Any] = {}
    for raw in TRAIN_PLAN_RE.findall(text):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            plan = value
    end = parse_int(plan.get("superbatches"))
    if not end:
        ends = [int(value) for value in TRAINING_END_RE.findall(text)]
        end = max(ends) if ends else None
    if not end or end <= total:
        return data
    result = {**data, "total": end}
    eta = data.get("eta_s")
    if isinstance(eta, (int, float)) and total > done:
        per_superbatch = float(eta) / (total - done)
        schedule = training_batch_schedule(plan)
        batches = [int(value) for value in TRAIN_SEGMENT_BATCH_RE.findall(text)]
        current = batches[-1] if batches else next((size for first, size in reversed(schedule) if first <= done), 0)
        extra = 0.0
        for superbatch in range(total + 1, end + 1):
            size = next((size for first, size in reversed(schedule) if first <= superbatch), current)
            extra += per_superbatch * (size / current if current else 1.0)
        result["eta_s"] = float(eta) + extra
    return normalize_progress_data(result) or data

def task_log_progress_data(manifest: dict[str, Any], task: dict[str, Any]) -> dict[str, Any] | None:
    config = task.get("progress")
    best: dict[str, Any] | None = None
    for path in task_progress_candidate_paths(manifest, task):
        try:
            text = log_tail(path)
            eta_epoch = path.stat().st_mtime
        except OSError:
            continue
        data = parse_task_progress_text(text, config, eta_epoch=eta_epoch)
        if isinstance(data, dict) and "start" in data:
            data = with_log_head_start(path, data, config, eta_epoch=eta_epoch)
        if isinstance(data, dict) and str(manifest.get("kind") or "").lower() == "train":
            data = with_training_end(path, data, text)
        pgn_data = (
            selfplay_pgn_progress_data(path, config, eta_epoch=eta_epoch)
            if str(manifest.get("kind") or "").lower() == "selfplay"
            else None
        )
        for candidate in (data, pgn_data):
            if candidate is None:
                continue
            candidate_done = candidate.get("done")
            best_done = best.get("done") if isinstance(best, dict) else None
            if best is None or (
                isinstance(candidate_done, int)
                and (not isinstance(best_done, int) or candidate_done > best_done)
            ):
                best = candidate
    return best

def task_heartbeat_progress_data(manifest: dict[str, Any], task: dict[str, Any]) -> dict[str, Any] | None:
    path = task_heartbeat_path(manifest, task)
    payload = read_state_json(path)
    if payload is None:
        return None
    progress_data = payload.get("progress_data")
    if isinstance(progress_data, dict) and "eta_epoch" not in progress_data:
        try:
            progress_data = {**progress_data, "eta_epoch": path.stat().st_mtime}
        except OSError:
            pass
    return normalize_progress_data(progress_data)

def process_host(process: str) -> str:
    return re.sub(r"#\d+$", "", process)

def done_payload_process(payload: dict[str, Any]) -> str:
    worker = payload.get("worker")
    details = worker if isinstance(worker, dict) else {"name": worker}
    return str(payload.get("worker_id") or details.get("process_id") or details.get("name") or "")

def active_host_totals(
    host_rows: dict[str, list[dict[str, Any]]],
    host_done: dict[str, dict[str, int]],
    active: list[dict[str, Any]],
    manifest_kind: str,
    sprt_hypothesis: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """What each machine now at work has done in this run, its current tasks included.

    Only machines that have finished a task are listed: short tasks report
    nothing until they end, so the current ones alone say little.
    """
    totals: dict[str, dict[str, Any]] = {}
    for host in {process_host(str(row.get("worker_id") or row.get("worker") or "")) for row in active}:
        rows = host_rows.get(host, [])
        finished = sum(row["state"] == "done" for row in rows)
        done = host_done.get(host, {})
        if not finished or len(done) != 1:
            continue
        unit, count = next(iter(done.items()))
        # The run's own formulas, so a machine's numbers compare with the header's.
        fields = sprt_aggregate_fields({"rows": rows, "metadata": {
            "kind": manifest_kind,
            **({"sprt_hypothesis": sprt_hypothesis} if sprt_hypothesis else {}),
        }})
        totals[host] = {
            "unit": unit,
            "done": count,
            "finished_tasks": finished,
            "fields": {
                key: value.rstrip("%") if key in {"los", "draw"} else value
                for key, _, value in (field.partition("=") for field in fields)
            },
        }
    return totals

def status_summary(
    manifest: dict[str, Any],
    *,
    lease_seconds: int,
    include_completed_progress: bool = True,
) -> dict[str, Any]:
    clear_state_diagnostics()
    manifest_kind = str(manifest_metadata(manifest).get("kind") or "").lower()
    # An unlimited label task has no known input-record total.  `shards` is a
    # queueing choice only, so remove the generated split total from this
    # in-memory status view rather than invent an ETA from it.
    if manifest_kind == "label":
        for task in manifest.get("tasks", []):
            if not isinstance(task, dict) or "--max-records 0" not in str(task.get("command") or ""):
                continue
            progress = task.get("progress")
            if isinstance(progress, dict) and str(progress.get("unit") or "") == "records":
                task["progress"] = {key: value for key, value in progress.items() if key != "total"}
    # SPRT headline stats pool elo/LLR/WDL across every finished shard, so
    # skipping completed progress would leave only the shards still in flight:
    # one 2-game shard would set the headline, or blank it before any parse.
    # Replay those finished shards from cache instead of re-reading each log.
    rollup_finished_progress = (
        not include_completed_progress and needs_finished_progress_rollup(manifest_kind)
    )
    finished_progress = load_finished_progress_cache(manifest) if rollup_finished_progress else {}
    new_finished_progress: list[tuple[str, str, dict[str, Any]]] = []
    queue_payload = read_state_json(queue_request_path(manifest))
    launch_payload = read_state_json(launch_request_path(manifest))
    stop_payload = read_state_json(stop_request_path(manifest))
    launch_state = "stale" if launch_request_stale(launch_payload) else "launching" if isinstance(launch_payload, dict) else None
    if launch_state == "stale":
        record_state_diagnostic(launch_request_path(manifest), "launch request is stale; no launcher is alive")
    counts = {"done": 0, "fail": 0, "running": 0, "claimed": 0, "stale": 0, "pending": 0}
    rows: list[dict[str, Any]] = []
    groups: dict[str, dict[str, list[int | str]]] = {
        "done": {},
        "fail": {},
        "stale": {},
    }
    active: list[dict[str, Any]] = []
    pending: list[int | str] = []
    pending_groups: dict[str, list[int | str]] = {}
    progress_totals: dict[str, int] = {}
    progress_done: dict[str, int] = {}
    progress_outputs: dict[str, int] = {}
    worker_outputs: dict[str, dict[str, Any]] = {}
    worker_rates: dict[str, float] = {}
    completed_worker_task_rates: dict[str, list[float]] = {}
    recent_worker_task_rates: dict[str, list[float]] = {}
    completed_units: dict[str, int] = {}
    completed_elapsed: dict[str, float] = {}
    progress_task_offsets: dict[str, tuple[str, int]] = {}
    progress_unit_totals: dict[str, int] = {}
    failure_reasons: dict[str, dict[str, Any]] = {}
    completed_task_epochs: list[float] = []
    # Done tasks that were cancelled unplayed (an SPRT stopped at a bound).
    soft_cancelled_ids: set[str] = set()
    done_processes: dict[str, str] = {}
    host_rows: dict[str, list[dict[str, Any]]] = {}
    host_done: dict[str, dict[str, int]] = {}
    # (completed epoch, process, units) per finished task, for throughput.
    completion_events: dict[str, list[tuple[float, str, int]]] = {}
    now_epoch = epoch()

    def record_completed_rate(
        task: dict[str, Any],
        payload: dict[str, Any] | None,
        total: int,
    ) -> None:
        if not isinstance(payload, dict):
            return
        elapsed = payload.get("elapsed_s")
        if not isinstance(elapsed, (int, float)) or elapsed <= 0:
            return
        worker = payload.get("worker")
        worker_id = payload.get("worker_id")
        if isinstance(worker, dict):
            worker_id = worker_id or worker.get("process_id") or worker.get("worker_id") or worker.get("name")
            worker = worker.get("name") or worker.get("host")
        worker = worker or payload.get("host")
        if not worker:
            return
        worker_name = worker_group_name(str(worker))
        process_name = str(worker_id or worker_name)
        rate = total / float(elapsed)
        completed_worker_task_rates.setdefault(worker_name, []).append(rate)
        completed_worker_task_rates.setdefault(process_name, []).append(rate)
        completed_epoch = path_epoch(task_done_path(manifest, task))
        unit = progress_config_unit_total(task)
        if completed_epoch and unit is not None:
            completion_events.setdefault(unit[0], []).append((completed_epoch, process_name, total))
        if completed_epoch and 0 <= now_epoch - completed_epoch <= 60.0:
            recent_worker_task_rates.setdefault(worker_name, []).append(rate)
            recent_worker_task_rates.setdefault(process_name, []).append(rate)
    fast_states = (
        fast_task_states(manifest, lease_seconds=lease_seconds)
        if not include_completed_progress
        else None
    )

    for task in manifest["tasks"]:
        config_progress = progress_config_unit_total(task)
        if config_progress is None:
            continue
        unit, total = config_progress
        offset = progress_unit_totals.get(unit, 0)
        progress_task_offsets[str(task["id"])] = (unit, offset)
        progress_unit_totals[unit] = offset + total

    if include_completed_progress:
        for task in manifest["tasks"]:
            config_progress = progress_config_unit_total(task)
            if config_progress is None or not task_complete(manifest, task):
                continue
            unit, total = config_progress
            payload = task_done_payload(manifest, task)
            elapsed = payload.get("elapsed_s") if isinstance(payload, dict) else None
            if isinstance(elapsed, (int, float)) and elapsed > 0:
                completed_units[unit] = completed_units.get(unit, 0) + total
                completed_elapsed[unit] = completed_elapsed.get(unit, 0.0) + float(elapsed)
                record_completed_rate(task, payload, total)
    elif fast_states is not None:
        for task in manifest["tasks"]:
            if fast_states.get(str(task["id"])) != "done":
                continue
            payload = task_done_payload(manifest, task)
            if isinstance(payload, dict):
                done_processes[str(task["id"])] = done_payload_process(payload)
            if isinstance(payload, dict) and (payload.get("soft_cancel") or payload.get("skipped")):
                soft_cancelled_ids.add(str(task["id"]))
            elapsed = payload.get("elapsed_s") if isinstance(payload, dict) else None
            if not isinstance(elapsed, (int, float)) or elapsed <= 0:
                continue
            config_progress = progress_config_unit_total(task)
            if config_progress is None:
                continue
            unit, total = config_progress
            completed_units[unit] = completed_units.get(unit, 0) + total
            completed_elapsed[unit] = completed_elapsed.get(unit, 0.0) + float(elapsed)
            record_completed_rate(task, payload, total)
    fallback_rates = {
        unit: completed_units[unit] / completed_elapsed[unit]
        for unit in completed_units
        if completed_elapsed.get(unit, 0.0) > 0
    }
    fallback_worker_rates = {
        worker: sum(rates) / len(rates)
        for worker, rates in completed_worker_task_rates.items()
        if rates
    }
    calibrated_process_rates: dict[str, float | None] = {}

    def process_calibrated_rate(worker: str | None, worker_id: str | None, unit: str) -> float | None:
        key = worker_id or worker or "unknown"
        if key not in calibrated_process_rates:
            recent_rates = recent_worker_task_rates.get(key, [])
            if not recent_rates:
                recent_rates = recent_worker_task_rates.get(worker or "", [])
            if recent_rates:
                calibrated_process_rates[key] = sum(recent_rates) / len(recent_rates)
                return calibrated_process_rates[key]
            calibrated_process_rates[key] = calibrated_progress_rate(
                manifest,
                worker,
                worker_id,
                fallback_worker_rates.get(worker or "unknown") or fallback_rates.get(unit),
            )
        return calibrated_process_rates[key]

    for task in manifest["tasks"]:
        unbounded_label_input = (
            manifest_kind == "label"
            and "--max-records 0" in str(task.get("command") or "")
        )
        state = (
            fast_states.get(str(task["id"]), "pending")
            if fast_states is not None
            else task_state(manifest, task, lease_seconds=lease_seconds)
        )
        counts[state] += 1
        # A task without progress of its own (a short game task) counts by
        # when it finished: the run's ETA comes from that rate.
        if state == "done" and (unbounded_label_input or not task.get("progress")):
            completed_epoch = path_epoch(task_done_path(manifest, task))
            if completed_epoch > 0:
                completed_task_epochs.append(completed_epoch)
        # Skipping the per-task marker read is what makes the fast path fast,
        # but failures are rare and their host is the whole point of the fail
        # grouping, so resolve those; done is the bulk this is avoiding.
        if fast_states is not None and state in {"pending", "done"}:
            worker = ""
            worker_id = ""
        else:
            worker = status_worker(manifest, task, state)
            worker_id = status_worker_id(manifest, task, state)
        index = task_display_index(task)
        config_progress = progress_config_unit_total(task)
        progress_config = task.get("progress")
        if config_progress is not None:
            unit, total = config_progress
            progress_totals[unit] = progress_totals.get(unit, 0) + total
        if include_completed_progress and state in {"done", "fail", "pending"}:
            # For pending tasks, skip the scan when no progress file exists; an
            # output log can hold progress even without the task's own log.
            if state == "pending" and not any(
                path.exists() for path in task_progress_candidate_paths(manifest, task)
            ):
                progress_data = None
            else:
                progress_data = task_log_progress_data(manifest, task)
        else:
            progress_data = None
        if rollup_finished_progress and state in {"done", "fail"}:
            task_id = str(task["id"])
            stamp = finished_progress_stamp(manifest, task)
            cached_stamp, cached_data = finished_progress.get(task_id, ("", None))
            if cached_data is not None and cached_stamp == stamp:
                progress_data = cached_data
            else:
                progress_data = task_log_progress_data(manifest, task)
                if progress_data is not None:
                    new_finished_progress.append((task_id, stamp, progress_data))
        if state in {"running", "claimed", "stale"}:
            progress_data = task_heartbeat_progress_data(manifest, task)
            if progress_data is None and state in {"running", "stale"}:
                progress_data = active_task_log_progress_data(manifest, task)
            elif manifest_kind in {"selfplay-to-bullet", "label-pgn", "label-tb", "train"}:
                progress_data = active_task_log_progress_data(manifest, task) or progress_data
        if unbounded_label_input and isinstance(progress_data, dict):
            # The worker inherited the template's queueing split as `total`.
            # It is not an input bound, so hide it with the bogus ETA.
            progress_data = {
                key: value
                for key, value in progress_data.items()
                if key not in {"total", "global_total", "eta_s", "eta_epoch", "text"}
            }
            progress_data["text"] = progress_text(progress_data)
        running_payload = task_running_payload(manifest, task) if state in {"running", "claimed", "stale"} else None
        if isinstance(progress_config, dict):
            progress_data = infer_progress_rate(progress_data, running_payload)
        output_rate = progress_output_rate(progress_data, running_elapsed_seconds(running_payload))
        if isinstance(progress_data, dict) and output_rate is not None:
            progress_data = {**progress_data, "output_rate": output_rate}
        host = process_host(worker_id or done_processes.get(str(task["id"]), "") or worker)
        host_units = 0
        if config_progress is not None and state == "done":
            unit, task_total = config_progress
            if include_completed_progress:
                done_payload = task_done_payload(manifest, task)
                soft_cancelled = isinstance(done_payload, dict) and bool(
                    done_payload.get("soft_cancel") or done_payload.get("skipped")
                )
                observed = progress_data.get("done") if isinstance(progress_data, dict) else None
                if soft_cancelled:
                    completed = min(observed, task_total) if isinstance(observed, int) else 0
                else:
                    completed = task_total
            elif str(task["id"]) in soft_cancelled_ids:
                # Cancelled unplayed (an SPRT stopped at a bound): count only
                # what it played, not the games it was planned to play.
                observed = progress_data.get("done") if isinstance(progress_data, dict) else None
                completed = min(observed, task_total) if isinstance(observed, int) else 0
            else:
                completed = task_total
            progress_done[unit] = progress_done.get(unit, 0) + completed
            host_units = completed
        if progress_data is not None and config_progress is not None and state in {"fail", "pending"}:
            unit, task_total = config_progress
            observed = progress_data.get("done")
            if isinstance(observed, int) and observed > 0:
                progress_done[unit] = progress_done.get(unit, 0) + min(observed, task_total)
                host_units = min(observed, task_total)
        progress_rate = progress_data.get("rate") if isinstance(progress_data, dict) else None
        progress_done_value = progress_data.get("done") if isinstance(progress_data, dict) else None
        needs_fallback_rate = (
            progress_data is None
            or (
                progress_done_value == 0
                and not (
                    isinstance(progress_rate, (int, float))
                    and progress_rate > 0
                )
            )
        )
        if needs_fallback_rate and config_progress is not None and state in {"running", "claimed", "stale"}:
            unit, total = config_progress
            fallback_data = fallback_progress_data(
                unit,
                total,
                process_calibrated_rate(worker, worker_id, unit),
                running_elapsed_seconds(running_payload),
            )
            if fallback_data is not None:
                if isinstance(progress_data, dict):
                    fallback_data["fields"] = progress_data.get("fields", {})
                    fallback_data["text"] = progress_text(fallback_data)
                progress_data = fallback_data
        if progress_data is not None and config_progress is not None and state in {"running", "claimed", "stale"}:
            unit, _task_total = config_progress
            calibrated_rate = process_calibrated_rate(worker, worker_id, unit)
            progress_data = stabilize_progress_eta(
                progress_data,
                calibrated_rate,
            )
            if (
                isinstance(progress_data, dict)
                and isinstance(calibrated_rate, (int, float))
                and calibrated_rate > 0
            ):
                # Only record the rate here: stabilize_progress_eta has already
                # blended it with the observed rate by warmup confidence, and
                # recomputing eta from the calibrated rate alone would discard
                # what the shard is actually doing.
                progress_data = {
                    **progress_data,
                    "calibrated_rate": float(calibrated_rate),
                }
        if progress_data is not None and config_progress is not None and state in {"running", "claimed", "stale"}:
            unit, task_total = config_progress
            offset_unit, offset = progress_task_offsets.get(str(task["id"]), (unit, 0))
            if offset_unit == unit:
                progress_data = progress_data_with_global_position(
                    progress_data,
                    unit=unit,
                    offset=offset,
                    total=progress_unit_totals.get(unit, task_total),
                )
        progress = str(progress_data.get("text") or "") if isinstance(progress_data, dict) else ""
        row = {
            "id": task["id"],
            "index": index,
            "label": task_display_label(manifest, task),
            "state": state,
            "worker": worker,
            "worker_id": worker_id,
            "progress": progress,
        }
        if state == "fail":
            reason = task_failure_reason(manifest, task)
            if reason:
                entry = failure_reasons.setdefault(reason, {"reason": reason, "count": 0, "tasks": []})
                entry["count"] += 1
                if len(entry["tasks"]) < 3:
                    entry["tasks"].append(index)
        if progress_data:
            row["progress_data"] = progress_data
            if progress_data.get("kind") == "metadata":
                output = progress_data.get("output")
                if isinstance(output, int):
                    output_unit = str(progress_data.get("output_unit") or "output")
                    progress_outputs[output_unit] = progress_outputs.get(output_unit, 0) + output
                    key = worker or "unknown"
                    worker_metric = worker_outputs.setdefault(
                        key,
                        {"worker": key, "output": 0, "output_seen": False},
                    )
                    worker_metric["output"] += output
                    worker_metric["output_seen"] = True
        progress_graph = task_log_progress_graph(manifest, task) if state == "running" else None
        if progress_graph:
            row["progress_graph"] = progress_graph
        if state == "running":
            key = worker or "unknown"
            elapsed = running_elapsed_seconds(running_payload)
            output_rate = progress_output_rate(progress_data, elapsed)
            fallback_rate = fallback_worker_rates.get(worker or "unknown")
            if output_rate is None and isinstance(fallback_rate, (int, float)) and fallback_rate > 0:
                output_rate = float(fallback_rate)
            if output_rate is not None:
                worker_rates[key] = worker_rates.get(key, 0.0) + output_rate
        rows.append(row)
        # An SPSA task reports the whole run's iterations, not its own games.
        if host and state != "pending" and config_progress is not None and manifest_kind != "spsa":
            unit = config_progress[0]
            if state in {"running", "claimed", "stale"} and isinstance(progress_data, dict):
                host_units = int(progress_data.get("done") or 0)
            host_rows.setdefault(host, []).append(row)
            units = host_done.setdefault(host, {})
            units[unit] = units.get(unit, 0) + host_units

        if state in {"done", "fail", "stale"}:
            key = worker or "unknown"
            groups[state].setdefault(key, []).append(index)
        if state in {"running", "claimed", "stale"}:
            active.append(row)
        elif state == "pending":
            pending.append(index)
            pending_groups.setdefault(row["label"], []).append(index)

    append_finished_progress_cache(manifest, new_finished_progress)
    current_progress_graph = None
    # The fast JSON path still loads every SPRT shard's cached progress for
    # the pooled headline. Build its cheap aggregate graph from those same
    # rows so the graph cannot lag behind the headline until a verbose status
    # request happens to refresh history.
    if include_completed_progress or manifest_kind == "sprt":
        current_progress_graph = run_progress_graph_from_rows(
            manifest,
            rows,
            progress_task_offsets,
            progress_unit_totals,
            progress_done,
        )
    observed_task_rate_per_second = completed_task_rate_per_second(
        completed_task_epochs,
        now_epoch=now_epoch,
    )
    progress_graph = run_progress_history_graph(
        manifest,
        current_progress_graph,
        completed_tasks=counts["done"],
    )
    if manifest_kind == "spsa":
        from .spsa import spsa_theta_graph

        theta_graph = spsa_theta_graph(manifest, state_dir(manifest).parent)
        if theta_graph is not None:
            progress_graph = {"version": PROGRESS_GRAPH_VERSION, **theta_graph}
    worker_processes = worker_process_status_rows(
        manifest,
        pending=counts["pending"],
    )
    unassigned_workers = unassigned_worker_rows(worker_processes)
    unassigned_worker_slots = sum(
        configured_worker_slots(worker) for worker in unassigned_workers
    )
    active_worker_ids = {
        str(row.get("worker_id") or "").strip()
        for row in active
        if str(row.get("worker_id") or "").strip()
    }
    for process in worker_processes:
        process["active"] = str(process.get("worker_id") or "").strip() in active_worker_ids

    active_processes = [
        str(row.get("worker_id") or row.get("worker") or "unknown")
        for row in active
        if row.get("state") in {"running", "claimed"}
    ]
    throughput = {
        unit: rate
        for unit, events in completion_events.items()
        if (rate := process_throughput(events, active_processes, now_epoch)) is not None
    }

    return {
        "tasks": len(manifest["tasks"]),
        "counts": counts,
        "active_count": counts["running"] + counts["claimed"] + counts["stale"],
        "throughput": throughput,
        "groups": groups,
        "active": active,
        "host_totals": active_host_totals(
            host_rows, host_done, active, manifest_kind,
            manifest_metadata(manifest).get("sprt_hypothesis"),
        ),
        "pending": pending,
        "pending_groups": pending_groups,
        "rows": rows,
        "progress_totals": progress_totals,
        "progress_done": progress_done,
        "progress_outputs": progress_outputs,
        "worker_outputs": worker_outputs,
        "worker_rates": worker_rates,
        **({"observed_task_rate_per_second": observed_task_rate_per_second} if observed_task_rate_per_second is not None else {}),
        "worker_processes": worker_processes,
        "unassigned_workers": unassigned_workers,
        "unassigned_worker_slots": unassigned_worker_slots,
        "queue": queue_payload,
        "launch": launch_payload,
        "launch_state": launch_state,
        "stop": stop_payload,
        "progress_graph": progress_graph,
        "diagnostics": state_diagnostics(),
        "failure_reasons": sorted(
            failure_reasons.values(),
            key=lambda item: (-int(item["count"]), str(item["reason"])),
        ),
        "manifest_payload": manifest,
    }

def sort_status_values(values: list[int | str]) -> list[int | str]:
    return sorted(values, key=status_value_key)

def status_value_key(value: int | str) -> tuple[bool, int | str]:
    return (not isinstance(value, int), value)

def format_status_values(values: list[int | str]) -> str:
    values = sort_status_values(values)
    if not values:
        return "-"
    if not all(isinstance(value, int) for value in values):
        return ",".join(str(value) for value in values)

    ranges: list[str] = []
    start = prev = int(values[0])
    for value in values[1:]:
        current = int(value)
        if current == prev + 1:
            prev = current
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = current
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)

def status_color(state: str) -> str:
    if state == "done":
        return "green"
    if state in {"running", "claimed", "pending"}:
        return "yellow"
    return "red"

def print_status_group(
    title: str,
    groups: dict[str, list[int | str]],
    *,
    color_enabled: bool,
    show_empty: bool = False,
    indent: str = "",
) -> None:
    if not groups:
        if show_empty:
            print(f"{indent}{color_count_line(title, 0, status_color(title), color_enabled=color_enabled)}")
        return
    count = sum(len(values) for values in groups.values())
    print(f"{indent}{color_count_line(title, count, status_color(title), color_enabled=color_enabled)}")
    for worker, values in sorted(groups.items()):
        print(f"{indent}  {format_status_key(worker, values)} [{len(values)}]: {format_status_values(values)}")

def print_pending_status(
    summary: dict[str, Any],
    *,
    color_enabled: bool,
    show_empty: bool = False,
    indent: str = "",
) -> None:
    if not summary["pending"]:
        if show_empty:
            print(f"{indent}{color_count_line('pending', 0, 'yellow', color_enabled=color_enabled)}")
        return
    print(f"{indent}{color_count_line('pending', len(summary['pending']), 'yellow', color_enabled=color_enabled)}")
    groups = summary.get("pending_groups")
    if not isinstance(groups, dict) or not groups:
        print(f"{indent}  {format_status_values(summary['pending'])}")
        return
    for label, values in sorted(groups.items(), key=lambda item: (not item[0], item[0])):
        label_text = label if label else "unlabeled"
        print(f"{indent}  {label_text} [{len(values)}]: {format_status_values(values)}")

def active_status_sort_key(row: dict[str, Any]) -> tuple[int, float, tuple[bool, int | str]]:
    state = str(row.get("state") or "")
    if state in {"claimed", "stale"}:
        return (0, 0.0, status_value_key(row["index"]))
    data = row.get("progress_data")
    if isinstance(data, dict):
        if data.get("fallback_estimate"):
            return (3, 0.0, status_value_key(row["index"]))
        done = data.get("done")
        total = data.get("total")
        eta = progress_data_eta_seconds(data, done, total)
        if eta is not None:
            eta_s, _unknown_when_elapsed = eta
            return (1, max(0.0, float(eta_s)), status_value_key(row["index"]))
        done = data.get("done")
        total = data.get("total")
        if isinstance(done, int) and isinstance(total, int) and total > 0:
            return (2, -(done / total), status_value_key(row["index"]))
    return (3, 0.0, status_value_key(row["index"]))

def run_limit_lines(summary: dict[str, Any]) -> list[str]:
    """``limited:`` lines for host limits and failed cloud launches that affect an active run.

    Shows the host's slots in this run against its full capacity for the
    run's task, so a slow run explains itself.
    """
    from .capacity import read_cached_hardware, resolve_slots
    from .cloud import problem_texts
    from .holds import active_holds
    from .workers import worker_records_from_payload

    holds = active_holds()
    manifest = summary.get("manifest")
    if not manifest:
        return []
    cloud_lines = [f"limited: {text}" for text in problem_texts(Path(str(manifest)).parent)]
    if not holds:
        return cloud_lines
    snapshot = Path(str(manifest)).parent / RUN_WORKERS_NAME
    try:
        records = worker_records_from_payload(read_json(snapshot), label=str(snapshot), allow_empty=True)
    except (OSError, ValueError, SystemExit):
        return cloud_lines
    by_host = {str(record.get("host")): record for record in records}
    excluded = run_excluded_hosts(Path(str(manifest)).parent)
    task = next(
        (record["capacity"].get("task") for record in records if isinstance(record.get("capacity"), dict)),
        None,
    )
    lines = []
    for host, hold in sorted(holds.items()):
        if host in excluded:
            continue  # excluded from the run, not limited
        record = by_host.get(host, {})
        slots = configured_worker_slots(record) if record else 0
        capacity = record.get("capacity") if isinstance(record.get("capacity"), dict) else {}
        hardware = capacity.get("hardware") or read_cached_hardware(host, max_age=None)
        full = None
        if hardware and isinstance(task, dict):
            try:
                full = resolve_slots(hardware, "100%", task)[0]
            except (SystemExit, ValueError, TypeError):
                full = None
        if full is not None and slots >= full:
            continue
        detail = f"host limit {hold.get('limit')}"
        if hold.get("reason"):
            detail += f": {hold['reason']}"
        if hold.get("until_epoch") is not None:
            detail += f", ends {time.strftime('%H:%M', time.localtime(float(hold['until_epoch'])))}"
        per_task = task_thread_cost(hardware, task)
        if per_task:
            detail += f"; a task needs {per_task} thread{'' if per_task == 1 else 's'}"
        lines.append(f"limited: {host} {slots}" + (f" of {full}" if full is not None else "") + f" ({detail})")
    return lines + cloud_lines

# Hosts a run was started without by --exclude-workers: no lifted limit, no
# freed host and no host-wide ``worker set`` ever adds them to the run.
EXCLUDED_HOSTS_NAME = "excluded-hosts.json"


def run_excluded_hosts(run_dir: Path) -> set[str]:
    try:
        hosts = read_json(run_dir / EXCLUDED_HOSTS_NAME).get("hosts")
    except (AttributeError, OSError, SystemExit, ValueError):
        return set()
    return {str(host) for host in hosts} if isinstance(hosts, list) else set()


def record_excluded_hosts(run_dir: Path, hosts: list[str]) -> None:
    """Add ``hosts`` to the run's excluded hosts (a resume keeps the earlier ones)."""
    excluded = run_excluded_hosts(run_dir) | {str(host) for host in hosts if str(host)}
    if excluded:
        write_json(run_dir / EXCLUDED_HOSTS_NAME, {"schema": SCHEMA, "run": run_dir.name, "hosts": sorted(excluded)})


def unexclude_host(run_dir: Path, host: str) -> None:
    excluded = run_excluded_hosts(run_dir) - {host}
    if excluded:
        write_json(run_dir / EXCLUDED_HOSTS_NAME, {"schema": SCHEMA, "run": run_dir.name, "hosts": sorted(excluded)})
    else:
        (run_dir / EXCLUDED_HOSTS_NAME).unlink(missing_ok=True)


def task_thread_cost(hardware: dict[str, Any] | None, task: dict[str, Any] | None) -> int | None:
    """Hardware threads one task takes on this host: a timed engine thread needs a whole core."""
    if not hardware or not isinstance(task, dict):
        return None
    engine_threads = max(1, parse_int(task.get("threads")) or 1)
    if task.get("timing") != "timed":
        return engine_threads
    threads = max(1, parse_int(hardware.get("threads")) or 1)
    cores = max(1, parse_int(hardware.get("cores")) or threads)
    return engine_threads * max(1, threads // cores)

def print_status_details(
    summary: dict[str, Any],
    *,
    color_enabled: bool = False,
    show_done: bool = False,
    show_diagnostics: bool = False,
    indent: str = "",
) -> None:
    show_empty = False
    limits = summary.get("limits")
    if limits is None:
        # Holds live on the coordinator: compute limits only for a run whose
        # manifest is local; a delegated status carries them in its JSON.
        manifest = summary.get("manifest")
        if manifest and Path(str(manifest)).exists() and isinstance(summary.get("counts"), dict) and run_current(summary):
            limits = [line.removeprefix("limited: ") for line in run_limit_lines(summary)]
    for text in limits or []:
        print(f"{indent}limited: {text}")
    from .cloud import run_cost_texts

    cost = run_cost_texts().get(str(summary.get("run")))
    if cost:
        print(f"{indent}aws: {cost}")
    if show_done:
        print_status_group("done", summary["groups"]["done"], color_enabled=color_enabled, show_empty=show_empty, indent=indent)
    active_rows = [row for row in summary["active"] if row.get("state") != "stale"]
    stale_rows = [row for row in summary["active"] if row.get("state") == "stale"]

    def print_active_rows(rows: list[dict[str, Any]]) -> None:
        for row in sorted(rows, key=active_status_sort_key):
            state_name = str(row.get("state") or "")
            progress = (
                f" [{color_progress_text(str(row['progress']), color_enabled=color_enabled)}]"
                if state_name == "running" and row.get("progress")
                else ""
            )
            label = f" {str(row['label'])}" if row.get("label") else ""
            worker = format_status_key(
                str(row.get("worker_id") or row["worker"] or "unknown"),
                [],
            )
            state = (
                f" [{colorize(state_name, status_color(state_name), enabled=color_enabled)}]"
                if state_name != "running"
                else ""
            )
            print(f"{indent}  {worker}{state}{label} shard={row['index']}{progress}")

    if active_rows:
        section_fields = active_section_fields(summary)
        section_fields = color_status_fields(section_fields, summary=summary, color_enabled=color_enabled)
        suffix = f" {' '.join(section_fields)}" if section_fields else ""
        process_rows = summary.get("worker_processes")
        active_process_count = (
            sum(1 for process in process_rows if bool(process.get("active")))
            if isinstance(process_rows, list) and process_rows
            else len(active_rows)
        )
        active_title = color_count_line("active processes", active_process_count, "yellow", color_enabled=color_enabled)
        print(f"{indent}{active_title}{suffix}")
        print_active_rows(active_rows)
    elif show_empty:
        print(f"{indent}{color_count_line('active processes', 0, 'yellow', color_enabled=color_enabled)}")
    if stale_rows:
        print(f"{indent}{color_count_line('stale', len(stale_rows), 'red', color_enabled=color_enabled)}")
        print_active_rows(stale_rows)
    process_rows = summary.get("worker_processes")
    if isinstance(process_rows, list) and process_rows:
        inactive_rows = [p for p in process_rows if not bool(p.get("active"))]
        if inactive_rows:
            print(f"{indent}{color_count_line('inactive processes', len(inactive_rows), 'cyan', color_enabled=color_enabled)}")
            for process in inactive_rows:
                worker_id = str(process.get("worker_id") or "unknown")
                state_name = str(process.get("state") or "unknown")
                age = compact_duration(float(process.get("state_age_s") or 0))
                detail = str(process.get("detail") or "")
                print(f"{indent}  {worker_id} [{state_name}] {age}" + (f" \u2014 {detail}" if detail else ""))
    unassigned_rows = summary.get("unassigned_workers")
    if isinstance(unassigned_rows, list) and unassigned_rows:
        slots = sum(configured_worker_slots(worker) for worker in unassigned_rows)
        title = color_count_line("unassigned workers", slots, "cyan", color_enabled=color_enabled)
        hosts = []
        for worker in unassigned_rows:
            host = str(worker.get("host") or "unknown")
            utilization = str(worker.get("utilization") or "100%")
            hosts.append(host if utilization == "100%" else f"{host} ({utilization})")
        print(f"{indent}{title} {', '.join(hosts)}")
    print_pending_status(summary, color_enabled=color_enabled, show_empty=show_empty, indent=indent)
    print_status_group("fail", summary["groups"]["fail"], color_enabled=color_enabled, show_empty=show_empty, indent=indent)
    for item in summary.get("failure_reasons", []):
        reason = str(item.get("reason") or "").strip()
        if not reason:
            continue
        count = int(item.get("count") or 0)
        tasks = format_status_values([value for value in item.get("tasks", []) if isinstance(value, (int, str))])
        suffix = f" tasks={tasks}" if tasks != "-" else ""
        print(f"{indent}  reason [{count}]: {reason}{suffix}")
    if show_diagnostics and summary.get("diagnostics"):
        print(f"{indent}{colorize('diagnostics:', 'yellow', enabled=color_enabled)}")
        for item in summary["diagnostics"]:
            print(f"{indent}  {item}")

def print_compact_status(
    summary: dict[str, Any],
    *,
    color_enabled: bool = False,
    show_done: bool = False,
    show_diagnostics: bool = False,
) -> None:
    counts = summary["counts"]
    print(color_status_field(run_title(summary), summary=summary, color_enabled=color_enabled))
    if description := run_description_field(summary):
        print(f"  {color_status_field(description, summary=summary, color_enabled=color_enabled)}")
    if comment := run_comment_field(summary):
        print(f"  {color_status_field(comment, summary=summary, color_enabled=color_enabled)}")
    if show_diagnostics:
        print_status_commands(summary, indent="  ")
    fields = run_display_fields(summary)
    print(f"  {' '.join(color_status_fields(fields, summary=summary, color_enabled=color_enabled))}")
    print_status_details(
        summary,
        color_enabled=color_enabled,
        show_done=show_done,
        show_diagnostics=show_diagnostics,
        indent="  ",
    )

def first_to_notify(manifest: dict[str, Any], event: str, payload: dict[str, Any]) -> bool:
    """A run started with --wait has two waiters, the launcher and its wait
    monitor, and both finish it: only the first sends the notification. The
    done count in the name lets a resumed run that finishes again send its own."""
    done = (payload.get("counts") or {}).get("done", 0)
    marker = state_dir(manifest) / f"notified-{event}-{done}"
    try:
        os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False
    except OSError:
        return True
    return True


def _cmd_wait(args: argparse.Namespace) -> int:
    started_at = time.monotonic()
    manifest_path = expand_path(args.manifest)
    deadline = time.monotonic() + args.timeout_seconds if args.timeout_seconds > 0 else None
    notify_command = getattr(args, "notify_command", None) or default_notify_command()
    last_line = ""
    limit_follower: Any = None
    deferred_follower: Any = None
    worker_redeploy_at: dict[str, float] = {}
    worker_redeploy_history: dict[str, list[float]] = {}
    worker_redeploy_given_up: set[str] = set()
    waiting_for_held_hosts = False
    from .progress_notify import ProgressNotifier

    progress_notifier = ProgressNotifier(manifest_path.parent)

    def deleted() -> int:
        print(f"run deleted while waiting: {manifest_path.parent.name}", file=sys.stderr)
        return 130

    def finish(event: str, state: str, rc: int, manifest: dict[str, Any]) -> int:
        if not manifest_path.exists():
            return deleted()
        # First of all: cloud workers cost money until they are gone, and every
        # result is on the coordinator by now.
        from .cloud import release_run

        release_run(manifest_path.parent.name)
        finalization = None
        worker_cache_cleanup = None
        if event == "run_done" and state == "ok" and isinstance(manifest.get("finalize"), dict):
            try:
                verify_manifest(manifest, verify_requirements=False)
                from .labeling import finalize_labeling
                from .training import finalize_distributed_train

                finalization = (
                    finalize_labeling(manifest_path, manifest)
                    or finalize_distributed_train(manifest_path, manifest)
                )
            except (OSError, ValueError, json.JSONDecodeError, SystemExit) as exc:
                print(f"finalization failed: {exc}", file=sys.stderr)
                event, state, rc = "run_finalize_fail", "failed", 1
        if event == "run_done" and state == "ok":
            from .workers import cleanup_worker_run_cache

            worker_cache_cleanup = cleanup_worker_run_cache(manifest_path.parent)
            failures = {
                host: detail
                for host, detail in worker_cache_cleanup.items()
                if detail != "ok"
            }
            if failures:
                detail = ", ".join(f"{host}: {reason}" for host, reason in sorted(failures.items()))
                print(f"worker cache cleanup incomplete: {detail}", file=sys.stderr)
        if state != "ok":
            from .labeling import cleanup_partials

            finalizer = manifest.get("finalize")
            if isinstance(finalizer, dict):
                cleanup_partials(manifest, finalizer)
        try:
            from .workers import release_run_hosts

            # A run that took its hosts gives them back now, not when the
            # other runs' monitors notice its hold has outlived it.
            release_run_hosts(manifest_path.parent.name, lease_seconds=args.lease_seconds, label="wait")
        except Exception as exc:  # a broken holds file must not lose the completion
            print(f"wait: giving back hosts failed: {exc}", file=sys.stderr)
        launch_request_path(manifest).unlink(missing_ok=True)
        payload = run_completion_event_payload(
            manifest_path=manifest_path,
            manifest=manifest,
            event=event,
            state=state,
            rc=rc,
            elapsed_seconds=time.monotonic() - started_at,
            lease_seconds=args.lease_seconds,
        )
        if isinstance(finalization, dict):
            payload["finalization"] = finalization
            for key in ("merged_bytes", "positions", "shard_count", "inventory_digest", "task_totals", "quantised_sha256", "ranks"):
                if key in finalization:
                    payload[key] = finalization[key]
        if worker_cache_cleanup is not None:
            payload["worker_cache_cleanup"] = worker_cache_cleanup
        if (state_dir(manifest) / "auto-resumed.json").exists():
            # Resumed at boot: the pipeline that started it is gone.
            payload["resumed_after_interruption"] = True
        write_json(run_summary_path(manifest_path), payload)
        try:
            record_sprt_completion(payload)
        except Exception as exc:
            print(f"sprt.db recording failed: {exc}", file=sys.stderr)
        try:
            from .sprt_games import save_run_games

            save_run_games(manifest_path.parent, manifest, event)
        except Exception as exc:  # a by-product must not lose the completion
            print(f"keeping the games failed: {exc}", file=sys.stderr)
        try:
            from .web import remember_web_run_payload

            remember_web_run_payload(payload, coordinator_runs=configured_coordinator_runs())
        except ModuleNotFoundError as exc:
            if exc.name != "forge_lib.web":
                raise
        if notify_command and first_to_notify(manifest, event, payload):
            run_notify_command(notify_command, payload)
        return rc

    while True:
        try:
            manifest = apply_profile(load_manifest(manifest_path), args.profile)
        except FileNotFoundError:
            return deleted()
        requeued = reap_stale_tasks(
            manifest,
            lease_seconds=args.lease_seconds,
        )
        if requeued:
            print(f"requeued stale tasks={len(requeued)}", flush=True)
        summary = status_summary(manifest, lease_seconds=args.lease_seconds)
        summary["metadata"] = manifest_metadata(manifest)
        counts = summary["counts"]
        total = len(manifest["tasks"])
        line = (
            f"tasks={counts['done']}/{total} running={counts['running']} "
            f"claimed={counts['claimed']} stale={counts['stale']} "
            f"fail={counts['fail']} pending={counts['pending']}"
        )
        if line != last_line:
            print(line, flush=True)
            last_line = line
        if notify_command:
            try:
                for event_payload in progress_notifier.events(manifest, done=counts["done"]):
                    print(f"wait: {event_payload['event']} {event_payload.get('checkpoint') or event_payload.get('done')}", flush=True)
                    run_notify_command(notify_command, event_payload, wait=False)
            except Exception as exc:  # a progress notice must never stop the monitor
                print(f"wait: progress notification failed: {exc}", file=sys.stderr, flush=True)

        # A failed attempt with attempts left is retried by the workers: only
        # a task that used its last attempt fails the run.
        if (
            counts["fail"]
            and args.fail_on_fail
            and manifest.get("kind") != "label"
            and (
                final_failed_task_ids(manifest)
                # Nothing else left and no worker to retry it: it stays failed.
                or (
                    counts["pending"] == 0
                    and counts["running"] + counts["claimed"] + counts["stale"] == 0
                    and not live_worker_processes(manifest, pending=counts["fail"])
                )
            )
        ):
            request_stop_for_run(manifest_path, manifest, lease_seconds=args.lease_seconds)
            return finish("run_fail", "failed", 1, manifest)
        decision = sprt_aggregate_decision(summary)
        if decision is None and summary_is_sprt(summary):
            decision = sprt_checkpoint_decision(manifest, summary)
        if decision is not None:
            result = finalize_sprt_aggregate_decision(
                manifest_path,
                manifest,
                decision,
                lease_seconds=args.lease_seconds,
            )
            if result["changed"]:
                if decision.get("reason") == SPRT_CHECKPOINT_REASON:
                    reached = f"{decision['message']} after {decision['games']} games"
                else:
                    llr = float(decision["llr"])
                    bound = float(decision["bound"])
                    reached = f"aggregate {decision['side']} reached llr={llr:.2f}/{bound:.2f}"
                print(
                    f"sprt: {reached}; "
                    f"skipped={result['skipped']} cancel={result['cancelled']}",
                    flush=True,
                )
            summary = status_summary(manifest, lease_seconds=args.lease_seconds)
            summary["metadata"] = manifest_metadata(manifest)
            counts = summary["counts"]
            active = counts["running"] + counts["claimed"] + counts["stale"]
            if active == 0 and counts["pending"] > 0:
                finalize_sprt_aggregate_decision(
                    manifest_path,
                    manifest,
                    decision,
                    lease_seconds=args.lease_seconds,
                )
                summary = status_summary(manifest, lease_seconds=args.lease_seconds)
                summary["metadata"] = manifest_metadata(manifest)
                counts = summary["counts"]
        if counts["done"] == total:
            return finish("run_done", "ok", 0, manifest)
        try:
            from .workers import DeferredHostFollower, LimitFollower

            if limit_follower is None:
                limit_follower = LimitFollower(manifest_path.parent.name, lease_seconds=args.lease_seconds)
            if deferred_follower is None:
                deferred_follower = DeferredHostFollower(manifest_path.parent.name, lease_seconds=args.lease_seconds)
            can_launch = (
                counts["pending"] > 0
                and not run_queue_requested(summary)
                and not stop_requested(manifest)
                and not worker_deploy_launching(summary)
            )
            limit_follower.follow(can_launch=can_launch)
            deferred_follower.follow(can_launch=can_launch)
        except Exception as exc:  # a broken holds file must not stop the run
            print(f"wait: hold expiry failed: {exc}", file=sys.stderr)
        active = counts["running"] + counts["claimed"] + counts["stale"]
        if run_launch_stale(summary) and active == 0 and counts["pending"] > 0:
            print("launch failed: no active workers and launch request is stale", file=sys.stderr)
            return finish("run_launch_failed", "failed", 1, manifest)
        if (
            active == 0
            and counts["pending"] > 0
            and not stop_requested(manifest)
            and not worker_deploy_launching(summary)
            and not run_launch_stale(summary)
            # A worker between two tasks holds no claim but is still alive;
            # redeploying then starts a second setup beside it.
            and not live_worker_processes(manifest, pending=counts["pending"])
            # Holds took every host: nothing to redeploy until one ends.
            and not run_has_no_hosts(manifest_path)
        ):
            waiting_for_held_hosts = False
            run_name = manifest_path.parent.name
            print(f"wait: no active workers with {counts['pending']} pending task(s); redeploying {run_name}", flush=True)
            result = subprocess.run(
                [sys.executable, str(script_path()), "resume", run_name],
                stdin=subprocess.DEVNULL,
                check=False,
            )
            if result.returncode != 0:
                print(f"wait: auto-redeploy failed for {run_name}", file=sys.stderr)
                return finish("run_fail", "failed", 1, manifest)
        elif active == 0 and counts["pending"] > 0 and run_has_no_hosts(manifest_path):
            if not waiting_for_held_hosts:
                print("wait: no host left in this run; waiting for a host limit to end", flush=True)
                waiting_for_held_hosts = True
        elif counts["pending"] > 0 and not stop_requested(manifest) and not worker_deploy_launching(summary):
            attempt_epoch = time.monotonic()
            for spec in missing_worker_specs(manifest_path, summary):
                host = spec.rsplit(":", 1)[0]
                if host in worker_redeploy_given_up:
                    continue
                if attempt_epoch - worker_redeploy_at.get(host, -math.inf) < WORKER_REDEPLOY_INTERVAL_SECONDS:
                    continue
                # A host that keeps dropping out (rebooting again and again)
                # is not brought back in a loop: give up and say so.
                recent = [at for at in worker_redeploy_history.get(host, [])
                          if attempt_epoch - at < WORKER_REDEPLOY_GIVE_UP_WINDOW_SECONDS]
                if len(recent) >= WORKER_REDEPLOY_MAX_ATTEMPTS:
                    worker_redeploy_given_up.add(host)
                    print(f"wait: {host} dropped out {len(recent)} times; no longer restoring it", flush=True)
                    if notify_command:
                        run_notify_command(notify_command, {
                            "event": "worker_given_up",
                            "kind": summary_kind(summary),
                            "run": manifest_path.parent.name,
                            "host": host,
                            "attempts": len(recent),
                        }, wait=False)
                    continue
                worker_redeploy_history[host] = [*recent, attempt_epoch]
                worker_redeploy_at[host] = attempt_epoch
                print(f"wait: restoring missing worker capacity {spec}", flush=True)
                subprocess.run(
                    [
                        sys.executable, str(script_path()), "worker", "set", spec,
                        str(manifest_path.parent), "--no-notify",
                    ],
                    stdin=subprocess.DEVNULL,
                    check=False,
                )
        if stop_requested(manifest) and active == 0:
            return finish("run_stopped", "stopped", 130, manifest)
        if deadline is not None and time.monotonic() >= deadline:
            print("timeout waiting for tasks", file=sys.stderr)
            return finish("run_timeout", "timeout", 124, manifest)
        time.sleep(max(0.1, args.interval_seconds))

def cmd_wait(args: argparse.Namespace) -> int:
    manifest_path = expand_path(args.manifest)
    try:
        return _cmd_wait(args)
    except FileNotFoundError:
        if not manifest_path.exists():
            print(f"run deleted while waiting: {manifest_path.parent.name}", file=sys.stderr)
            return 130
        raise
    except KeyboardInterrupt:
        if manifest_path.exists():
            manifest = load_manifest(manifest_path)
            cleanup = request_stop_for_run(
                manifest_path,
                manifest,
                lease_seconds=int(args.lease_seconds),
                reason="wait interrupted",
            )
            print(
                f"wait: interrupt cleanup complete killed={cleanup['killed']} "
                f"released={len(cleanup['released'])} reset={len(cleanup['reset'])}",
                file=sys.stderr,
                flush=True,
            )
        raise

# runs/RUN/notify-target: host:session:window.pane (or "none") that gets the
# run's completion line, saved when the run starts; edit it to redirect.
NOTIFY_TARGET_FILE = "notify-target"


def saved_notify_target(payload: dict[str, Any]) -> str | None:
    run_dir = payload.get("run_dir")
    if not run_dir:
        return None
    try:
        target = (Path(str(run_dir)) / NOTIFY_TARGET_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return target or None


def run_notify_command(command_text: str | None, payload: dict[str, Any], *, wait: bool = True) -> int:
    if not command_text:
        return 0
    command = shlex.split(command_text)
    if not command:
        return 0
    executable = Path(command[0]).expanduser()
    if not executable.is_absolute() and os.sep in command[0]:
        candidate = script_repo() / executable
        if candidate.is_file():
            command[0] = str(candidate)
    else:
        command[0] = str(executable)
    data = json.dumps(payload, sort_keys=True)
    env = os.environ.copy()
    env["FORGE_EVENT_JSON"] = data
    saved_target = saved_notify_target(payload)
    if saved_target and not env.get("FORGE_NOTIFY_TARGET"):
        env["FORGE_NOTIFY_TARGET"] = saved_target
    if not wait:
        try:
            proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                env=env,
            )
        except OSError:
            env_small = os.environ.copy()
            if saved_target and not env_small.get("FORGE_NOTIFY_TARGET"):
                env_small["FORGE_NOTIFY_TARGET"] = saved_target
            proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                env=env_small,
            )
        if proc.stdin is not None:
            try:
                proc.stdin.write(data + "\n")
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
        return 0
    try:
        result = subprocess.run(
            command,
            input=data + "\n",
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            check=False,
        )
    except OSError:
        env_small = os.environ.copy()
        result = subprocess.run(
            command,
            input=data + "\n",
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env_small,
            check=False,
        )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "notification command failed"
        print(f"notify failed rc={result.returncode}: {detail}", file=sys.stderr)
    return int(result.returncode)

def deploy_event_payload(
    *,
    run_dir: Path,
    manifest_path: Path,
    workers_path: Path,
    manifest: dict[str, Any],
    results: list[dict[str, Any]],
    failed: int,
    has_tasks: bool,
    elapsed_seconds: float,
    lease_seconds: int = 600,
) -> dict[str, Any]:
    summary = status_summary(manifest, lease_seconds=lease_seconds)
    metadata = manifest_metadata(manifest)
    payload: dict[str, Any] = {
        "event": "deploy_fail" if failed else "deploy_done",
        "run": str(run_dir.name),
        "run_dir": str(run_dir),
        "manifest": str(manifest_path),
        "workers": str(workers_path),
        "state": "failed" if failed else "ok",
        "rc": 1 if failed else 0,
        "has_tasks": has_tasks,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "tasks": summary["tasks"],
        "counts": summary["counts"],
        "active_count": summary["active_count"],
        "worker_results": [
            {
                "host": str(item.get("host") or ""),
                "profile": str(item.get("profile") or ""),
                "slot": item.get("slot"),
                "slots": item.get("slots"),
                "stage": str(item.get("stage") or ""),
                "ok": bool(item.get("ok")),
                "rc": int(item.get("rc") or 0),
            }
            for item in sorted(results, key=lambda entry: int(entry["index"]))
        ],
    }
    payload.update(metadata)
    return payload

def run_completion_event_payload(
    *,
    manifest_path: Path,
    manifest: dict[str, Any],
    event: str,
    state: str,
    rc: int,
    elapsed_seconds: float,
    lease_seconds: int,
) -> dict[str, Any]:
    summary = status_summary(manifest, lease_seconds=lease_seconds)
    metadata = manifest_metadata(manifest)
    completed_epoch = epoch() if event == "run_done" and state == "ok" else None
    summary["manifest"] = str(manifest_path)
    summary["run"] = manifest_path.parent.name
    summary["metadata"] = metadata
    if completed_epoch is not None:
        summary["completed_epoch"] = completed_epoch
        summary["completed_at"] = format_epoch_timestamp(completed_epoch)
    if event == "run_done" and summary_is_sprt(summary):
        # Per-host scores and time losses from the game logs, once: the
        # result line warns when one host is far off the others.
        try:
            from .sprt_hosts import write_host_check

            write_host_check(manifest_path.parent)
        except Exception as exc:
            print(f"{manifest_path.parent.name}: host check failed: {exc}", file=sys.stderr)
    status_payload = run_status_payload(summary)
    display = status_payload.get("display")
    commands = status_payload.get("commands")
    fields = display.get("fields") if isinstance(display, dict) else None
    payload: dict[str, Any] = {
        "event": event,
        "run": manifest_path.parent.name,
        "run_dir": str(manifest_path.parent),
        "manifest": str(manifest_path),
        "state": state,
        "rc": rc,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "tasks": summary["tasks"],
        "counts": summary["counts"],
        "active_count": summary["active_count"],
    }
    if completed_epoch is not None:
        payload["completed_epoch"] = completed_epoch
        payload["completed_at"] = format_epoch_timestamp(completed_epoch)
    if isinstance(display, dict):
        payload["display"] = display
    if isinstance(fields, list):
        payload["status_line"] = " ".join(str(field) for field in fields)
    if isinstance(commands, list):
        payload["commands"] = commands
    progress_graph = summary.get("progress_graph")
    if isinstance(progress_graph, dict):
        payload["progress_graph"] = progress_graph
    progress = summary_progress(summary)
    if progress:
        payload["progress"] = progress
    if summary_is_sprt(summary):
        stats = sprt_aggregate_stats(summary)
        sprt: dict[str, Any] = {}
        if isinstance(stats.get("wdl"), list):
            sprt["wdl"] = stats["wdl"]
            sprt["wins"], sprt["draws"], sprt["losses"] = stats["wdl"]
        if isinstance(stats.get("pentanomial"), list):
            sprt["pentanomial"] = stats["pentanomial"]
        decision = sprt_aggregate_decision(summary)
        if decision is not None:
            sprt["stopping_reason"] = decision
        if sprt:
            payload["sprt"] = sprt
    payload.update(metadata)
    return payload

SPRT_DB_PATH = Path.home() / "code" / "chess" / "forge" / "logs" / "sprt.db"

SPRT_DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS sprt (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    run TEXT NOT NULL,
    comment TEXT,
    candidate_net TEXT,
    reference_net TEXT,
    engine TEXT,
    requested_games INTEGER,
    games INTEGER,
    elo REAL,
    ci REAL,
    llr REAL,
    llr_bound REAL,
    llr_lower_bound REAL,
    llr_upper_bound REAL,
    elo0 REAL,
    elo1 REAL,
    alpha REAL,
    beta REAL,
    wins INTEGER,
    draws INTEGER,
    losses INTEGER,
    pentanomial TEXT,
    candidate_engine TEXT,
    reference_engine TEXT,
    tc TEXT,
    threads INTEGER,
    concurrency INTEGER,
    hash_mb INTEGER,
    book TEXT,
    book_order TEXT,
    book_seed INTEGER,
    book_offset INTEGER,
    restart TEXT,
    los REAL,
    draw REAL,
    source_ledger TEXT NOT NULL,
    raw_json TEXT NOT NULL
);
"""

SPRT_DB_RESULT_COLUMNS = {
    "llr_lower_bound": "REAL",
    "llr_upper_bound": "REAL",
    "elo0": "REAL",
    "elo1": "REAL",
    "alpha": "REAL",
    "beta": "REAL",
    "wins": "INTEGER",
    "draws": "INTEGER",
    "losses": "INTEGER",
    "pentanomial": "TEXT",
    "candidate_engine": "TEXT",
    "reference_engine": "TEXT",
    "tc": "TEXT",
    "threads": "INTEGER",
    "concurrency": "INTEGER",
    "hash_mb": "INTEGER",
    "book": "TEXT",
    "book_order": "TEXT",
    "book_seed": "INTEGER",
    "book_offset": "INTEGER",
    "restart": "TEXT",
    # The candidate's --candidate-uci settings: such a run measures that
    # configuration, not the engine as shipped, so the ranking leaves it out.
    "candidate_options": "TEXT",
    # Why a result cannot be trusted (NULL when it can); the ranking leaves
    # it out but the row stays as history. `forge recount --invalid` sets it.
    "suspect": "TEXT",
    # The result recounted without named hosts (JSON, see forge_lib/sprt_hosts.py);
    # the ranking, status and history show it, marked, in place of the
    # original numbers, which stay as recorded.
    "recount": "TEXT",
}

def sprt_date_text(completed_at: Any) -> str:
    """A result's date as YYYY-MM-DD HH:MM, in the completion's own zone."""
    text = str(completed_at or "")
    if len(text) >= 16 and text[10] in "T " and text[13] == ":":
        return f"{text[:10]} {text[11:16]}"
    return text[:10]


def backfill_sprt_dates(conn: sqlite3.Connection) -> None:
    """Give date-only rows the time of day their recorded payload carries."""
    rows = conn.execute(
        "SELECT id, raw_json FROM sprt WHERE length(date) = 10 AND raw_json LIKE '%completed_at%'"
    ).fetchall()
    for row_id, raw_json in rows:
        try:
            completed_at = json.loads(raw_json).get("completed_at")
        except (TypeError, ValueError, AttributeError):
            continue
        date = sprt_date_text(completed_at)
        if len(date) > 10:
            conn.execute("UPDATE sprt SET date = ? WHERE id = ?", (date, row_id))


def migrate_sprt_result_columns(conn: sqlite3.Connection) -> None:
    columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(sprt)")}
    for name, column_type in SPRT_DB_RESULT_COLUMNS.items():
        if name not in columns:
            conn.execute(f"ALTER TABLE sprt ADD COLUMN {name} {column_type}")
    backfill_sprt_dates(conn)
    conn.execute(
        "DELETE FROM sprt WHERE run IS NOT NULL AND id NOT IN "
        "(SELECT MAX(id) FROM sprt WHERE run IS NOT NULL GROUP BY run)"
    )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_sprt_run_unique "
        "ON sprt(run) WHERE run IS NOT NULL"
    )


def sprt_limit_text(extract_flag: Any) -> str | None:
    """The search limit a result was played at: fixed depth/nodes, else the clock."""
    limits = [
        f"{name}={value}"
        for name in ("depth", "nodes")
        if (value := extract_flag(f"--{name}")) not in (None, "", "0")
    ]
    if limits:
        return " ".join(limits)
    clock = extract_flag("--tc")
    candidate = extract_flag("--candidate-tc")
    reference = extract_flag("--reference-tc")
    candidate, reference = candidate or clock, reference or clock
    if candidate != reference:
        # A time-odds match: candidate clock first, as in "60+0.6 vs 10+0.1".
        return f"{candidate} vs {reference}"
    return candidate


def sprt_planned_link_names(payload: dict[str, Any]) -> dict[str, str]:
    """What the run's links named when it was planned (see resolved_link_names)."""
    manifest_path = payload.get("manifest")
    if not manifest_path:
        return {}
    try:
        manifest = read_json(Path(str(manifest_path)))
    except (OSError, ValueError):
        return {}
    template = manifest.get("template") if isinstance(manifest, dict) else None
    names = template.get("resolved_names") if isinstance(template, dict) else None
    return {str(key): str(value) for key, value in names.items()} if isinstance(names, dict) else {}


def sprt_recorded_name(value: str | None, planned: str | None = None) -> str | None:
    """A path's basename with links resolved; planned names take precedence."""
    if not value:
        return None
    if planned:
        return planned
    path = Path(os.path.expandvars(value)).expanduser()
    try:
        return path.resolve(strict=True).name or path.name
    except (OSError, RuntimeError):
        return path.name


def record_sprt_completion(payload: dict[str, Any]) -> None:
    """Record a completed SPRT run's aggregate result to SPRT_DB_PATH.

    Fires from _cmd_wait's finish(), the single place a run's completion is
    detected regardless of what triggered the wait (an explicit `forge
    resume --wait`, or the background wait-monitor a plain `forge run sprt`
    deploy starts on its own) - so every SPRT run gets recorded here, not
    just ones launched through a project-specific wrapper script. Callers
    must wrap this in try/except: recording is a best-effort side effect
    and must never be allowed to break the actual completion/notify flow.
    """
    if str(payload.get("kind") or "").lower() != "sprt":
        return
    if not payload.get("completed_at"):
        return

    display = payload.get("display")
    fields = display.get("fields") if isinstance(display, dict) else None
    if not isinstance(fields, list):
        return

    metrics: dict[str, str] = {}
    for field in fields:
        key, _, value = str(field).partition("=")
        metrics[key] = value

    if "elo" not in metrics or "games" not in metrics:
        return

    # The display abbreviates counts from 10000 on ("432/10k"), so the exact
    # progress counters take precedence.
    def parse_count(text: str) -> int | None:
        scale = {"k": 1_000, "m": 1_000_000}.get(text[-1:].lower(), 1)
        digits = text[:-1] if scale != 1 else text
        try:
            return int(float(digits) * scale)
        except ValueError:
            return None

    done = payload.get("progress_done")
    totals = payload.get("progress_totals")
    games = done.get("games") if isinstance(done, dict) else None
    requested_games = totals.get("games") if isinstance(totals, dict) else None
    if not isinstance(games, int) or not isinstance(requested_games, int):
        games_parts = metrics["games"].split("/")
        if len(games_parts) != 2:
            return
        games, requested_games = parse_count(games_parts[0]), parse_count(games_parts[1])
        if games is None or requested_games is None:
            return

    commands = payload.get("commands")
    command_text = ""
    if isinstance(commands, list) and commands:
        command_text = str(commands[0].get("command") or "")

    command_flags: dict[str, str] = {}
    try:
        tokens = shlex.split(command_text)
    except ValueError:
        tokens = command_text.split()
    for index, token in enumerate(tokens):
        if not token.startswith("--"):
            continue
        if "=" in token:
            flag, value = token.split("=", 1)
            command_flags[flag] = value
        elif index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
            command_flags[token] = tokens[index + 1]

    def extract_flag(flag: str) -> str | None:
        return command_flags.get(flag)

    candidate_options = " ".join(
        tokens[index + 1] if token == "--candidate-uci" else token.split("=", 1)[1]
        for index, token in enumerate(tokens)
        if (token == "--candidate-uci" and index + 1 < len(tokens))
        or token.startswith("--candidate-uci=")
    ) or None

    planned = sprt_planned_link_names(payload)
    candidate_net = sprt_recorded_name(extract_flag("--candidate-net"), planned.get("candidate_net"))
    reference_net = sprt_recorded_name(extract_flag("--reference-net"), planned.get("reference_net"))
    candidate_engine = sprt_recorded_name(extract_flag("--candidate"), planned.get("candidate"))
    reference_engine = sprt_recorded_name(extract_flag("--reference"), planned.get("reference"))
    book = sprt_recorded_name(extract_flag("--book"), planned.get("book"))

    llr_value, _, llr_rest = metrics.get("llr", "").partition("/")
    llr_bound = llr_rest.split(" ")[0] if llr_rest else None

    def pct(key: str) -> float | None:
        value = metrics.get(key)
        if not value:
            return None
        try:
            return float(str(value).rstrip("%"))
        except ValueError:
            return None

    def to_float(value: Any) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def to_int(value: Any) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    elo0 = to_float(extract_flag("--elo0"))
    elo1 = to_float(extract_flag("--elo1"))
    alpha = to_float(extract_flag("--alpha"))
    beta = to_float(extract_flag("--beta"))
    llr_lower_bound = None
    llr_upper_bound = to_float(llr_bound)
    if (
        alpha is not None and beta is not None
        and 0.0 < alpha < 1.0 and 0.0 < beta < 1.0
    ):
        llr_lower_bound = math.log(beta / (1.0 - alpha))
        llr_upper_bound = math.log((1.0 - beta) / alpha)

    sprt = payload.get("sprt")
    sprt = sprt if isinstance(sprt, dict) else {}
    wdl = sprt.get("wdl")
    if not (isinstance(wdl, list) and len(wdl) == 3):
        wdl = [None, None, None]
    pentanomial = sprt.get("pentanomial")
    pentanomial_text = (
        "-".join(str(int(value)) for value in pentanomial)
        if isinstance(pentanomial, list) and len(pentanomial) == 5
        else None
    )

    SPRT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(SPRT_DB_PATH)
    try:
        conn.executescript(SPRT_DB_SCHEMA)
        migrate_sprt_result_columns(conn)
        conn.execute(
            """
            INSERT OR IGNORE INTO sprt
                (date, run, comment, candidate_net, reference_net, engine,
                 requested_games, games, elo, ci, llr, llr_bound, los, draw,
                 source_ledger, raw_json, llr_lower_bound, llr_upper_bound,
                 elo0, elo1, alpha, beta, wins, draws, losses, pentanomial,
                 candidate_engine, reference_engine, tc, threads, concurrency,
                 hash_mb, book, book_order, book_seed, book_offset, restart,
                 candidate_options)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sprt_date_text(payload.get("completed_at")),
                payload.get("run"),
                payload.get("comment"),
                candidate_net,
                reference_net,
                candidate_engine,
                requested_games,
                games,
                to_float(metrics.get("elo")),
                to_float(metrics.get("ci")),
                to_float(llr_value) if llr_value else None,
                to_float(llr_bound),
                pct("los"),
                pct("draw"),
                "forge_lib.status",
                json.dumps(payload),
                llr_lower_bound,
                llr_upper_bound,
                elo0,
                elo1,
                alpha,
                beta,
                to_int(wdl[0]),
                to_int(wdl[1]),
                to_int(wdl[2]),
                pentanomial_text,
                candidate_engine,
                reference_engine,
                sprt_limit_text(extract_flag),
                to_int(extract_flag("--threads")),
                to_int(extract_flag("--concurrency")),
                to_int(extract_flag("--hash")),
                book,
                extract_flag("--book-order"),
                to_int(extract_flag("--book-seed")),
                to_int(extract_flag("--book-offset")),
                extract_flag("--restart"),
                candidate_options,
            ),
        )
        conn.commit()
    finally:
        conn.close()

def verify_manifest(manifest: dict[str, Any], *, verify_requirements: bool = True) -> None:
    if verify_requirements:
        check_requirements(manifest)
    failures = []
    expected_manifest_sha = manifest_checksum(manifest)
    for task in manifest["tasks"]:
        if not task_complete(manifest, task):
            failures.append(f"{task['id']}: {task_state(manifest, task)}")
            continue
        done = read_json(task_done_path(manifest, task))
        if done.get("soft_cancel"):
            continue
        expected_task_sha = task_execution_checksum(manifest, task)
        done_task_sha = str(done.get("task_execution_sha256") or "")
        done_manifest_sha = str(done.get("manifest_sha256") or "")
        if done_task_sha and done_task_sha != expected_task_sha:
            failures.append(f"{task['id']}: task execution checksum mismatch")
        elif (
            not done_task_sha
            and done_manifest_sha
            and done_manifest_sha != expected_manifest_sha
        ):
            failures.append(f"{task['id']}: manifest checksum mismatch")
        records = done.get("outputs", [])
        outputs = task_outputs(task)
        if not outputs:
            failures.append(f"{task['id']}: no outputs declared")
        if isinstance(records, list):
            by_path = {
                str(item.get("path")): item
                for item in records
                if isinstance(item, dict) and item.get("path")
            }
            for output in outputs:
                if str(output) not in by_path:
                    failures.append(f"{task['id']}: missing output record: {output}")
                    continue
                record = by_path.get(str(output))
                if record and record.get("sha256") and sha256_file(output) != record["sha256"]:
                    failures.append(f"{task['id']}: output checksum mismatch: {output}")
        else:
            failures.append(f"{task['id']}: invalid output records")
    if failures:
        raise SystemExit("incomplete tasks:\n" + "\n".join(failures))

def cmd_verify(args: argparse.Namespace) -> int:
    _, manifest = load_run_manifest(args.run)
    verify_manifest(
        manifest,
        verify_requirements=not bool(getattr(args, "skip_requirements", False)),
    )
    print("ok")
    return 0

def append_file(src: Path, dst: Path, *, newline_between: bool) -> None:
    with src.open("rb") as in_handle, dst.open("ab") as out_handle:
        shutil.copyfileobj(in_handle, out_handle, length=1024 * 1024)
        if newline_between:
            out_handle.write(b"\n")

def cmd_merge(args: argparse.Namespace) -> int:
    manifest_path, manifest = load_run_manifest(args.run)
    verify_manifest(
        manifest,
        verify_requirements=not bool(getattr(args, "skip_requirements", False)),
    )
    output = expand_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not args.force:
        raise SystemExit(f"{output}: exists; pass --force to overwrite")
    output.unlink(missing_ok=True)
    merged = 0
    for task in sorted(manifest["tasks"], key=lambda t: int(t.get("index", 0))):
        outputs = task_outputs(task)
        if not outputs:
            continue
        append_file(outputs[0], output, newline_between=args.newline_between)
        merged += 1
    sidecar = output.with_suffix(output.suffix + ".manifest.json")
    write_json(sidecar, {
        "schema": SCHEMA,
        "merged_at": now(),
        "manifest": str(manifest_path),
        "tasks": merged,
        "output": file_record(output),
    })
    print(output)
    return 0
