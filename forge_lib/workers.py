from __future__ import annotations

import contextlib
import socket
import fcntl

from collections.abc import Callable

from .config import cache_dir, config_workers_path, default_coordinator_host, default_notify_command
from .core import *
from .manifest import *
from .tasks import *
from .status import *
from .labeling import VERIFIED_MARKER_NAME, marker_matches
from .capacity import (
    DEFAULT_UTILIZATION,
    manifest_task_resources,
    normalize_utilization,
    resolve_workers_payload,
    utilization_is_zero,
)


SSH_CONFIG_TIMEOUT_SECONDS = 5.0
DEPLOY_BOOTSTRAP_TIMEOUT_SECONDS = 60.0
DEPLOY_STARTUP_TIMEOUT_SECONDS = 20.0
DEPLOY_STARTUP_POLL_SECONDS = 0.5
QUEUE_LAUNCHER_POLL_SECONDS = 1.0
QUEUE_MONITOR_NAME = "queue-monitor.json"
SCHEDULER_LOCK_NAME = ".scheduler.lock"
SSH_TRANSIENT_RETRY_COUNT = 3
SSH_TRANSIENT_RETRY_DELAY_SECONDS = 1.0
SSH_TRANSIENT_RETRY_PATTERNS = (
    "connection timed out during banner exchange",
    "banner exchange",
    "kex_exchange_identification:",
    "ssh_exchange_identification:",
    "connection closed by remote host",
    "connection reset by peer",
    "operation timed out",
)
_SSH_CONFIG_HOSTNAME_CACHE: dict[str, str | None] = {}
_QUEUE_LAUNCHER_CODE = r"""
import json
import sys

from forge_lib.workers import run_queue_launcher

raise SystemExit(run_queue_launcher(json.loads(sys.argv[1])))
"""
_INPUT_TREE_SYNC_LOCK = threading.Lock()
_SYNCED_INPUT_TREES: set[tuple[str, str, str]] = set()
_SYNCED_DIRECTORY_TREES: set[tuple[str, str]] = set()


@contextlib.contextmanager
def scheduler_lock():
    root = runs_dir()
    root.mkdir(parents=True, exist_ok=True)
    with (root / SCHEDULER_LOCK_NAME).open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def update_worker_label(worker: dict[str, Any]) -> str:
    return str(worker.get("name") or worker.get("host") or "local")

def update_worker_key(worker: dict[str, Any]) -> tuple[Any, ...]:
    if is_local_worker(worker):
        return ("local", str(worker.get("host") or "localhost"))
    return ("remote", str(worker.get("host") or ""))

def worker_host(worker: dict[str, Any]) -> str:
    return str(worker.get("host") or "").strip()

def assign_task_claim_workers(manifest: dict[str, Any], workers: list[dict[str, Any]]) -> int:
    claim_workers = [worker_host(worker) for worker in workers if worker_host(worker)]
    if not claim_workers:
        return 0
    changed = 0
    for index, task in enumerate(manifest.get("tasks") or []):
        if not isinstance(task, dict):
            continue
        claim_worker = claim_workers[index % len(claim_workers)]
        if task.get("claim_worker") != claim_worker:
            task["claim_worker"] = claim_worker
            changed += 1
    return changed

def update_workers_from_arg(value: str | None, *, default_ok: bool) -> list[dict[str, Any]]:
    workers = load_workers_arg(value, default_ok=default_ok)
    unique: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for worker in workers:
        key = update_worker_key(worker)
        if key in seen:
            continue
        seen.add(key)
        deduped = dict(worker)
        deduped.pop("_slot", None)
        deduped.pop("_slots", None)
        unique.append(deduped)
    return unique

CONFIG_ONLY_IGNORED_KEYS = ("utilization", "previous_utilization", "slots")
_WARNED_CONFIG_PATHS: set[str] = set()

def read_config_workers(path: Path) -> dict[str, Any]:
    """Read a workers file; the global config's capacity numbers are ignored.

    ``~/.config/forge/workers.json`` only lists the pool's hosts.  Capacity
    comes from each host's hardware, and temporary limits are holds
    (``forge worker set host:N``), so stored utilization/slots values are dropped.
    """
    payload = read_json(path)
    if isinstance(payload.get("workers"), list):
        # Cloud pools (an object with "cloud") are started by deploy, not hosts.
        from .cloud import is_cloud_record

        payload = {**payload, "workers": [item for item in payload["workers"] if not is_cloud_record(item)]}
    try:
        is_config = expand_path(str(path)).resolve() == config_workers_path().resolve()
    except OSError:
        is_config = False
    if not is_config or not isinstance(payload.get("workers"), list):
        return payload
    ignored = []
    for record in payload["workers"]:
        if isinstance(record, dict) and any(key in record for key in CONFIG_ONLY_IGNORED_KEYS):
            ignored.append(str(record.get("host") or "?"))
            for key in CONFIG_ONLY_IGNORED_KEYS:
                record.pop(key, None)
    if ignored and str(path) not in _WARNED_CONFIG_PATHS:
        _WARNED_CONFIG_PATHS.add(str(path))
        print(
            f"warning: {path}: ignoring utilization/slots for {', '.join(ignored)}; "
            "capacity comes from the hardware (use forge worker set host:N for a temporary limit)",
            file=sys.stderr,
        )
    return payload

def default_workers_path() -> Path:
    path = config_workers_path()
    if path.exists():
        return path
    raise SystemExit(
        f"no default workers file found; pass --workers or create {path}"
    )

def worker_arg_looks_like_path(value: str) -> bool:
    return (
        value.endswith(".json")
        or value.startswith(("/", "./", "../", "~"))
        or os.path.sep in value
    )

def parse_inline_worker_spec(value: str) -> tuple[str, str | None, str | None]:
    """Parse ``host[=profile][:utilization]``; utilization is N%, a thread count, or max."""
    spec = value.strip()
    utilization: str | None = None
    if ":" in spec:
        spec, utilization_text = spec.rsplit(":", 1)
        utilization = normalize_utilization(utilization_text, label=value)
    if "=" in spec:
        host, profile = spec.split("=", 1)
        profile = profile.strip()
    else:
        host, profile = spec, None
    host = host.strip()
    if not host:
        raise SystemExit("worker host must not be empty")
    if profile is not None and not profile:
        raise SystemExit(f"{host}: worker profile must not be empty")
    return host, profile, utilization

def default_inline_worker_records(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    if path is None:
        try:
            path = default_workers_path()
        except SystemExit:
            return {}
    else:
        path = expand_path(str(path))
        if not path.exists():
            return {}
    payload = read_config_workers(path)
    if payload.get("schema") is not None and not schema_matches(payload.get("schema"), "workers"):
        return {}
    raw_workers = payload.get("workers")
    if not isinstance(raw_workers, list):
        return {}
    records: dict[str, dict[str, Any]] = {}
    for item in raw_workers:
        try:
            worker = parse_worker_record(item)
        except SystemExit:
            continue
        if not worker:
            continue
        records[str(worker["host"])] = worker
    return records

def inline_worker_record(entry: str, defaults: dict[str, dict[str, Any]]) -> dict[str, Any]:
    host, profile, utilization = parse_inline_worker_spec(entry)
    base = dict(defaults.get(host, {}))
    record = base if base else {
        "host": host,
        "profile": host,
        "local": host in ("localhost", "127.0.0.1"),
    }
    record["host"] = host
    if profile is not None:
        record["profile"] = profile
    elif not record.get("profile"):
        record["profile"] = host
    if "local" not in record:
        record["local"] = host in ("localhost", "127.0.0.1")
    if utilization is not None:
        if utilization_is_zero(utilization):
            return {}
        record["utilization"] = utilization
        record.pop("slots", None)
        record.pop("capacity", None)
    return record

def parse_inline_workers(value: str, *, defaults_path: str | Path | None = None) -> dict[str, Any]:
    entries = [entry.strip() for entry in value.split(",")]
    if not entries or any(not entry for entry in entries):
        raise SystemExit("inline workers must be a comma-separated host list")
    defaults = default_inline_worker_records(defaults_path)
    workers = [worker for entry in entries if (worker := inline_worker_record(entry, defaults))]
    return {
        "schema": "forge.workers.v1",
        "workers": workers,
    }

def workers_payload_from_arg(
    value: str | None,
    *,
    default_ok: bool,
    inline_defaults_path: str | Path | None = None,
) -> dict[str, Any]:
    if value is None:
        if not default_ok:
            raise SystemExit("workers are required")
        return read_config_workers(default_workers_path())
    path = expand_path(value)
    if path.exists():
        return read_config_workers(path)
    # Cloud pool entries (aws:64) are started by deploy, not resolved as hosts;
    # given alone they add to the default workers.
    from .cloud import split_cloud_entries

    value, _cloud_requests = split_cloud_entries(value)
    if value is None:
        return read_config_workers(default_workers_path())
    if worker_arg_looks_like_path(value):
        raise SystemExit(f"workers file not found: {value}")
    return parse_inline_workers(value, defaults_path=inline_defaults_path)

def load_workers_arg(
    value: str | None,
    *,
    default_ok: bool = False,
    inline_defaults_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    payload = workers_payload_from_arg(
        value,
        default_ok=default_ok,
        inline_defaults_path=inline_defaults_path,
    )
    return workers_from_payload(payload, label=value or str(default_workers_path()))

UPDATE_STASHED_PREFIX = "stashed="


def worker_update_script(*, commit: str, remote: str, branch: str, require_clean: bool) -> str:
    clean_check = (
        "if [ -n \"$(git -C \"$repo\" status --porcelain)\" ]; then "
        "echo \"$repo: git worktree is not clean\" >&2; exit 1; fi; "
        if require_clean else ""
    )
    return (
        "set -e; "
        "bin=$(command -v forge); "
        "repo=$(python3 - \"$bin\" <<'PY'\n"
        "import pathlib, subprocess, sys\n"
        "path = pathlib.Path(sys.argv[1]).resolve()\n"
        "print(subprocess.check_output(['git', '-C', str(path.parent), "
        "'rev-parse', '--show-toplevel'], text=True).strip())\n"
        "PY\n"
        "); "
        f"{clean_check}"
        # A checkout already at the target is left alone: on a host that is
        # both coordinator and worker this is the coordinator's own checkout.
        f"if [ \"$(git -C \"$repo\" rev-parse HEAD)\" != {shlex.quote(commit)} ]; then "
        # Uncommitted edits are stashed, never thrown away by the reset.
        "if ! git -C \"$repo\" diff --quiet HEAD; then "
        "msg=\"forge update $(date +%Y%m%d-%H%M%S)\"; "
        "git -C \"$repo\" stash push -m \"$msg\" >/dev/null; "
        f"echo \"{UPDATE_STASHED_PREFIX}$repo: $msg\"; "
        "fi; "
        f"git -C \"$repo\" fetch {shlex.quote(remote)} {shlex.quote(branch)}; "
        f"git -C \"$repo\" checkout -B {shlex.quote(branch)} {shlex.quote(commit)}; "
        f"git -C \"$repo\" reset --hard {shlex.quote(commit)}; "
        "fi; "
        f"test \"$(git -C \"$repo\" rev-parse HEAD)\" = {shlex.quote(commit)}; "
        "mkdir -p \"$HOME/.local/bin\"; "
        "ln -sf \"$repo/forge.py\" \"$HOME/.local/bin/forge\"; "
        # This worker's own version: without the override, a worker whose config
        # names a coordinator would answer with that coordinator's version.
        f"{COORDINATOR_DISABLE_DISPATCH_ENV}=1 forge version; "
        "python3 - \"$repo\" <<'PY'\n"
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from forge_lib.config import default_coordinator_host\n"
        "print('coordinator=' + (default_coordinator_host() or ''))\n"
        "PY\n"
    )


def update_coordinator_mismatch(worker: dict[str, Any], reported: str) -> str | None:
    """The coordinator a worker names, if it is not this run's coordinator; None if it matches."""
    expected = default_coordinator_host()
    names = {normalize_host_name(expected)} if expected else current_host_names()
    # A worker with no coordinator_host is its own coordinator.
    named = reported or worker_host(worker)
    if normalize_host_name(named) in names:
        return None
    return named

def coordinator_update_branch() -> str:
    """The coordinator's current branch, so a plain update never moves it to another one."""
    branch = git_output(script_repo(), "rev-parse", "--abbrev-ref", "HEAD")
    return "main" if branch == "HEAD" else branch

def cmd_update(args: argparse.Namespace) -> int:
    remote = str(args.remote)
    branch = str(args.branch or coordinator_update_branch())
    timeout = max(0.0, float(args.timeout_seconds))
    from .holds import skip_paused_workers

    workers, skipped = skip_paused_workers(
        update_workers_from_arg(args.workers, default_ok=True),
        include_paused=bool(getattr(args, "include_paused", False)),
    )
    failed = 0

    if args.all:
        try:
            rc = cmd_self_update(
                argparse.Namespace(
                    remote=remote,
                    branch=branch,
                    require_clean=args.require_clean,
                    json=False,
                )
            )
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
        if rc == 0:
            print("coordinator: OK")
        else:
            print(f"coordinator: FAILED rc={rc}", file=sys.stderr)
            failed += 1
    commit = git_output(script_repo(), "rev-parse", "HEAD")
    print(f"target: {commit}")
    for line in skipped:
        print(line, file=sys.stderr)
    update_command = worker_update_script(
        commit=commit,
        remote=remote,
        branch=branch,
        require_clean=bool(args.require_clean),
    )

    for worker in workers:
        label = update_worker_label(worker)
        result = run_worker_shell(worker, update_command, timeout=timeout)
        if result.returncode == 0:
            lines = result.stdout.strip().splitlines()
            for line in [line for line in lines if line.startswith(UPDATE_STASHED_PREFIX)]:
                lines.remove(line)
                saved = line[len(UPDATE_STASHED_PREFIX):]
                print(f"  {label}: uncommitted changes were stashed ({saved}); see git stash list", file=sys.stderr)
            reported = None
            if lines and lines[-1].startswith("coordinator="):
                reported = lines.pop()[len("coordinator="):].strip()
            summary = lines[-1:] or ["OK"]
            print(f"{label}: OK {summary[0]}")
            wrong = update_coordinator_mismatch(worker, reported) if reported is not None else None
            if wrong:
                print(f"  warning: {label} uses coordinator {wrong}, not this one; check its ~/.config/forge/config.yml", file=sys.stderr)
            continue
        failed += 1
        detail = (result.stderr.strip() or result.stdout.strip()).splitlines()
        print(f"{label}: FAILED rc={result.returncode}", file=sys.stderr)
        if detail:
            print(f"  {detail[-1]}", file=sys.stderr)
        if update_token_refused(result.stderr):
            print(f"  GitHub refused {label}'s read-only token; it may have expired or been revoked. "
                  "Replace ~/.config/git/github-readonly-credentials on the worker.", file=sys.stderr)
    web = restart_stale_web()
    if web:
        print(web, file=sys.stderr if web.startswith("web: FAILED") else sys.stdout)
    return 1 if failed else 0

WEB_SERVICE = "forge-web.service"


def web_service_main_pid() -> int | None:
    """The pid of this host's running forge-web.service, or None (no systemd, unit not running)."""
    if not shutil.which("systemctl"):
        return None
    try:
        result = subprocess.run(
            ["systemctl", "--user", "show", WEB_SERVICE, "-p", "MainPID", "--value"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    pid = parse_int(result.stdout.strip()) if result.returncode == 0 else None
    return pid if pid else None


def process_started_epoch(pid: int) -> float | None:
    try:
        result = subprocess.run(["ps", "-o", "etimes=", "-p", str(pid)], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    elapsed = parse_float(result.stdout.strip()) if result.returncode == 0 else None
    return time.time() - elapsed if elapsed is not None else None


def newest_code_mtime(repo: Path) -> float:
    files = [repo / "forge.py", *(repo / "forge_lib").rglob("*.py")]
    return max((path.stat().st_mtime for path in files if path.is_file()), default=0.0)


def inside_web_service() -> bool:
    try:
        return WEB_SERVICE in Path("/proc/self/cgroup").read_text(encoding="utf-8")
    except OSError:
        return False


def restart_stale_web() -> str | None:
    """Restart forge-web.service when its code changed after it started.

    The dashboard is a long-running process: an update that changes the code
    on disk leaves it serving the old page until it is restarted. Run from the
    dashboard itself, the restart is queued (--no-block) so this command can
    finish first. Returns a line to print, or None when nothing was done.
    """
    pid = web_service_main_pid()
    if pid is None:
        return None
    started = process_started_epoch(pid)
    if started is None or newest_code_mtime(script_repo()) <= started:
        return None
    command = ["systemctl", "--user", "restart", WEB_SERVICE]
    if inside_web_service():
        command.insert(3, "--no-block")
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"web: FAILED to restart {WEB_SERVICE} ({exc}); restart it to load the new code"
    if result.returncode != 0:
        detail = (result.stderr.strip() or result.stdout.strip()).splitlines()[-1:] or [f"rc={result.returncode}"]
        return f"web: FAILED to restart {WEB_SERVICE} ({detail[0]}); restart it to load the new code"
    return f"web: restarted {WEB_SERVICE} to load the new code"


def update_token_refused(stderr: str) -> bool:
    text = stderr.lower()
    return "github.com" in text and any(
        sign in text for sign in ("authentication failed", "error: 403", "returned error: 401", "invalid username or token")
    )

def parse_worker_spec(value: str) -> tuple[str, str]:
    if "=" in value:
        host, profile = value.split("=", 1)
    else:
        host, profile = value, value
    host = host.strip()
    profile = profile.strip()
    if not host:
        raise SystemExit("worker host must not be empty")
    if not profile:
        raise SystemExit(f"{host}: worker profile must not be empty")
    return host, profile

def parse_worker_record(item: Any) -> dict[str, Any]:
    if isinstance(item, str):
        host, profile = parse_worker_spec(item)
        return {"host": host, "profile": profile, "local": host in ("localhost", "127.0.0.1")}
    if not isinstance(item, dict):
        raise SystemExit("workers entries must be strings or objects")
    if not bool(item.get("enabled", True)):
        return {}
    host = str(item.get("host") or "").strip()
    if not host:
        raise SystemExit("workers entries must include host")
    profile = str(item.get("profile") or host).strip()
    if not profile:
        raise SystemExit(f"{host}: worker profile must not be empty")
    record = {
        "host": host,
        "profile": profile,
        "local": bool(item.get("local", host in ("localhost", "127.0.0.1"))),
    }
    if item.get("utilization") is not None:
        record["utilization"] = normalize_utilization(item["utilization"], label=host)
    # Run snapshots carry the slot count resolved from utilization (with a
    # capacity record).  A slots value without capacity is legacy config and
    # is ignored when the host is resolved again.
    slots = parse_worker_slots(item.get("slots", 1), label=host)
    if slots != 1:
        record["slots"] = slots
    if isinstance(item.get("capacity"), dict):
        record["capacity"] = item["capacity"]
    if item.get("cache_dir"):
        record["cache_dir"] = str(item["cache_dir"])
    if item.get("python"):
        record["python"] = str(item["python"])
    if "env" in item:
        record["env"] = worker_environment(item)
    if "resources" in item:
        record["resources"] = sorted(worker_resources(item))
    if item.get("path_map") is not None:
        path_map = item["path_map"]
        if not isinstance(path_map, dict):
            raise SystemExit(f"{host}: path_map must be an object")
        record["path_map"] = {str(src): str(dst) for src, dst in path_map.items()}
    return record


def worker_environment(worker: dict[str, Any]) -> dict[str, str]:
    """Return validated environment variables declared for a worker."""
    raw = worker.get("env", {})
    if not isinstance(raw, dict):
        host = worker_host(worker) or "worker"
        raise SystemExit(f"{host}: env must be an object mapping variable names to strings")
    environment: dict[str, str] = {}
    for name, value in raw.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            host = worker_host(worker) or "worker"
            raise SystemExit(f"{host}: env variable names must be valid shell variable names")
        if not isinstance(value, str):
            host = worker_host(worker) or "worker"
            raise SystemExit(f"{host}: env values must be strings")
        environment[name] = value
    return environment


def worker_resources(worker: dict[str, Any]) -> set[str]:
    """Return declared worker capabilities; omitted means a CPU-only host."""
    raw = worker.get("resources", ["cpu"])
    if not isinstance(raw, list) or not raw or not all(isinstance(item, str) for item in raw):
        host = worker_host(worker) or "worker"
        raise SystemExit(f"{host}: resources must be a non-empty list of cpu and/or gpu")
    resources = {item.strip().lower() for item in raw}
    if not resources or resources - {"cpu", "gpu"}:
        host = worker_host(worker) or "worker"
        raise SystemExit(f"{host}: resources must contain only cpu and/or gpu")
    return resources

def parse_worker_slots(value: Any, *, label: str) -> int:
    if isinstance(value, bool):
        raise SystemExit(f"{label}: worker slots must be a non-negative integer")
    try:
        slots = int(value)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"{label}: worker slots must be a non-negative integer") from exc
    if slots < 0:
        raise SystemExit(f"{label}: worker slots must be a non-negative integer")
    return slots

def expand_worker_record(worker: dict[str, Any]) -> list[dict[str, Any]]:
    record = dict(worker)
    slots = int(record.pop("slots", 1))
    if slots == 0:
        return []
    if slots == 1:
        return [record]
    workers = []
    for slot in range(1, slots + 1):
        expanded = dict(record)
        expanded["_slot"] = slot
        expanded["_slots"] = slots
        workers.append(expanded)
    return workers

def load_workers(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    return workers_from_payload(payload, label=str(path))

def worker_records_from_payload(
    payload: dict[str, Any],
    *,
    label: str,
    allow_empty: bool = False,
) -> list[dict[str, Any]]:
    if payload.get("schema") is not None and not schema_matches(payload.get("schema"), "workers"):
        raise SystemExit(f"{label}: unsupported schema {payload.get('schema')!r}")
    raw_workers = payload.get("workers")
    if not isinstance(raw_workers, list):
        raise SystemExit(f"{label}: workers must be a list")
    records: list[dict[str, Any]] = []
    for item in raw_workers:
        worker = parse_worker_record(item)
        if worker:
            records.append(worker)
    if not records and not allow_empty:
        raise SystemExit(f"{label}: no enabled workers")
    return records

def workers_payload_from_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": "forge.workers.v1",
        "workers": records,
    }

def workers_from_payload(payload: dict[str, Any], *, label: str) -> list[dict[str, Any]]:
    workers: list[dict[str, Any]] = []
    for worker in worker_records_from_payload(payload, label=label):
        workers.extend(expand_worker_record(worker))
    if not workers:
        raise SystemExit(f"{label}: no enabled workers")
    return workers

def worker_record_slots(worker: dict[str, Any]) -> int:
    return int(worker.get("slots", 1))

def set_worker_record_slots(worker: dict[str, Any], slots: int) -> dict[str, Any]:
    record = dict(worker)
    if slots <= 0:
        record["slots"] = 0
    elif slots == 1:
        record.pop("slots", None)
    else:
        record["slots"] = slots
    return record

def worker_set_record_from_arg(
    value: str,
    *,
    inline_defaults_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return the unresolved worker record for ``host[=profile]:utilization``."""
    if "," in value:
        raise SystemExit("worker set accepts a single worker spec")
    host, profile, utilization = parse_inline_worker_spec(value)
    if utilization is None:
        raise SystemExit(f"{value}: worker set requires a utilization (N%, a thread count, or max)")
    # A run snapshot may predate metadata added to the global worker config
    # (for example an explicit Homebrew Python path).  Keep per-run values,
    # but fill fields missing from the snapshot from current defaults.
    defaults = default_inline_worker_records()
    for default_host, run_record in default_inline_worker_records(inline_defaults_path).items():
        merged = dict(defaults.get(default_host, {}))
        merged.update(run_record)
        defaults[default_host] = merged
    base = dict(defaults.get(host, {}))
    record = base if base else {
        "host": host,
        "profile": host,
        "local": host in ("localhost", "127.0.0.1"),
    }
    record["host"] = host
    if profile is not None:
        record["profile"] = profile
    elif not record.get("profile"):
        record["profile"] = host
    if "local" not in record:
        record["local"] = host in ("localhost", "127.0.0.1")
    record["utilization"] = utilization
    record.pop("capacity", None)
    record.pop("slots", None)
    return record

def resolve_worker_set_record(
    record: dict[str, Any],
    manifest: dict[str, Any],
    *,
    allow_oversubscribe: bool,
) -> dict[str, Any]:
    """Resolve a ``worker set`` record into slots; zero utilization means 0 slots."""
    if utilization_is_zero(record.get("utilization")):
        return set_worker_record_slots(record, 0)
    from .capacity import resolve_worker_records

    resolved = resolve_worker_records(
        [record],
        manifest_task_resources(manifest),
        force=True,
        refresh=True,
        allow_oversubscribe=allow_oversubscribe,
    )
    return resolved[0] if resolved else set_worker_record_slots(record, 0)

def worker_slots_for_host(payload: dict[str, Any], host: str) -> int:
    slots = 0
    for worker in worker_records_from_payload(payload, label="workers", allow_empty=True):
        if worker_host(worker) == host:
            slots = worker_record_slots(worker)
    return slots

def set_worker_payload_slots(base_payload: dict[str, Any], set_worker: dict[str, Any]) -> dict[str, Any]:
    host = worker_host(set_worker)
    desired_slots = worker_record_slots(set_worker)
    records: list[dict[str, Any]] = []
    replaced = False
    for worker in worker_records_from_payload(base_payload, label="base workers", allow_empty=True):
        if worker_host(worker) != host:
            records.append(worker)
            continue
        if desired_slots > 0 and not replaced:
            records.append(set_worker_record_slots(set_worker, desired_slots))
            replaced = True
    if desired_slots > 0 and not replaced:
        records.append(set_worker_record_slots(set_worker, desired_slots))
    return workers_payload_from_records(records)

def worker_inline_arg_for_slots(worker: dict[str, Any], slots: int) -> str:
    host = worker_host(worker)
    profile = str(worker.get("profile") or host).strip()
    prefix = host if profile == host else f"{host}={profile}"
    return f"{prefix}:{slots}"

def remove_worker_from_payload(payload: dict[str, Any], host: str) -> tuple[dict[str, Any], int]:
    removed = 0
    records: list[dict[str, Any]] = []
    for worker in worker_records_from_payload(payload, label="workers", allow_empty=True):
        if worker_host(worker) == host:
            removed += 1
            continue
        records.append(worker)
    return workers_payload_from_records(records), removed

def worker_hosts_from_payload(payload: dict[str, Any]) -> list[str]:
    hosts = {worker_host(worker) for worker in worker_records_from_payload(payload, label="workers", allow_empty=True)}
    return sorted(host for host in hosts if host)

def worker_cache_dir(worker: dict[str, Any]) -> str:
    if worker.get("cache_dir"):
        return str(worker["cache_dir"])
    if is_local_worker(worker):
        return str(cache_dir())
    # Worker inputs and outputs can be tens of gigabytes.  `/tmp` is often a
    # small tmpfs (notably in WSL), so never use it as the remote default.
    return "~/.cache/forge"

def worker_cache_dir_shell_preamble(worker: dict[str, Any]) -> str | None:
    """Return a shell assignment for _FORGE_CACHE if the cache dir needs tilde expansion, else None."""
    raw = worker_cache_dir(worker)
    if not is_local_worker(worker) and raw.startswith("~"):
        expand_code = f"from pathlib import Path; print(Path({json.dumps(raw)}).expanduser())"
        return "_FORGE_CACHE=$(" + shell_join([worker_python(worker), "-c", expand_code]) + ")"
    return None

def worker_cache_file(worker: dict[str, Any], name: str) -> str:
    return str(Path(worker_cache_dir(worker)) / name)

def worker_cache_file_shell(worker: dict[str, Any], name: str) -> str:
    """Return a shell-safe reference to a cache file, using $_FORGE_CACHE if tilde expansion is needed."""
    raw = worker_cache_dir(worker)
    if not is_local_worker(worker) and raw.startswith("~"):
        return f"$_FORGE_CACHE/{name}"
    return worker_cache_file(worker, name)

def is_local_worker(worker: dict[str, Any]) -> bool:
    return bool(worker.get("local", False))

def worker_python(worker: dict[str, Any]) -> str:
    return str(worker.get("python") or "python3")

# zsh, the login shell on the hosts, starts background jobs at nice 5.
NORMAL_PRIORITY = '[ -z "${ZSH_VERSION:-}" ] || unsetopt BG_NICE; '

def managed_remote_script(script: str) -> str:
    remote_path = "PATH=\"$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH\"; export PATH; "
    quoted = shlex.quote(remote_path + script)
    cleanup = "kill -TERM -$pid 2>/dev/null; sleep 1; kill -KILL -$pid 2>/dev/null"
    return (
        f"{NORMAL_PRIORITY}if command -v setsid >/dev/null 2>&1; then "
        f"setsid sh -lc {quoted} & pid=$!; "
        f"trap '{cleanup}' INT TERM HUP; "
        "wait $pid; rc=$?; trap - INT TERM HUP; exit $rc; "
        f"else sh -lc {quoted}; fi"
    )

def transient_ssh_transport_failure(command: list[str], result: subprocess.CompletedProcess[str]) -> bool:
    if not command or command[0] not in ("ssh", "rsync"):
        return False
    if result.returncode == 0:
        return False
    if result.returncode == 255:
        return True
    output = "\n".join(
        part for part in (result.stdout or "", result.stderr or "") if part
    ).lower()
    return any(pattern in output for pattern in SSH_TRANSIENT_RETRY_PATTERNS)

def run_process_command(
    command: list[str],
    *,
    timeout: float | None = None,
    tracker: ProcessTracker | None = None,
) -> subprocess.CompletedProcess[str]:
    if tracker is not None:
        return tracker.run(command, timeout=timeout)
    return subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=timeout,
    )

def run_process_command_with_retries(
    command: list[str],
    *,
    timeout: float | None = None,
    tracker: ProcessTracker | None = None,
    retries: int = 0,
) -> subprocess.CompletedProcess[str]:
    attempts = max(1, retries + 1)
    result: subprocess.CompletedProcess[str] | None = None
    for attempt in range(attempts):
        result = run_process_command(command, timeout=timeout, tracker=tracker)
        if not transient_ssh_transport_failure(command, result) or attempt + 1 >= attempts:
            return result
        delay = SSH_TRANSIENT_RETRY_DELAY_SECONDS * (attempt + 1)
        if delay > 0:
            time.sleep(delay)
    assert result is not None
    return result

def run_worker_shell(
    worker: dict[str, Any],
    script: str,
    *,
    timeout: float | None = None,
    tracker: ProcessTracker | None = None,
    retries: int = 0,
) -> subprocess.CompletedProcess[str]:
    environment = worker_environment(worker)
    if environment:
        exports = " ".join(f"{name}={shlex.quote(value)}" for name, value in sorted(environment.items()))
        script = f"export {exports}; {script}"
    command = ["sh", "-lc", script] if is_local_worker(worker) else ["ssh", *SSH_OPTS, str(worker["host"]), managed_remote_script(script)]
    return run_process_command_with_retries(command, timeout=timeout, tracker=tracker, retries=retries)

def worker_rsync_target(worker: dict[str, Any], path: str) -> str:
    if is_local_worker(worker):
        return str(expand_path(path))
    return f"{worker['host']}:{path}"

def copy_to_worker(
    worker: dict[str, Any],
    src: Path,
    dst: str,
    *,
    timeout: float | None = None,
    tracker: ProcessTracker | None = None,
    retries: int = 0,
) -> None:
    if is_local_worker(worker):
        target = expand_path(dst)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        return
    command = ["rsync", "-a", "-e", RSYNC_SSH, str(src), worker_rsync_target(worker, dst)]
    result = run_process_command_with_retries(command, timeout=timeout, tracker=tracker, retries=retries)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"rsync failed for {src}")

def copy_dir_to_worker(
    worker: dict[str, Any],
    src: Path,
    dst: str,
    *,
    timeout: float | None = None,
    tracker: ProcessTracker | None = None,
    retries: int = 0,
) -> None:
    if is_local_worker(worker):
        target = expand_path(dst)
        shutil.copytree(src, target, dirs_exist_ok=True)
        return
    mkdir_code = (
        "from pathlib import Path; "
        f"Path({json.dumps(dst)}).expanduser().mkdir(parents=True, exist_ok=True)"
    )
    mkdir = run_worker_shell(
        worker,
        shell_join([worker_python(worker), "-c", mkdir_code]),
        timeout=timeout,
        tracker=tracker,
        retries=retries,
    )
    if mkdir.returncode != 0:
        raise RuntimeError(mkdir.stderr.strip() or mkdir.stdout.strip() or f"failed to create {dst}")
    command = [
        "rsync", "-a", "--delete", "-e", RSYNC_SSH,
        str(src) + "/",
        worker_rsync_target(worker, dst.rstrip("/") + "/"),
    ]
    result = run_process_command_with_retries(command, timeout=timeout, tracker=tracker, retries=retries)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"rsync failed for {src}")

def bootstrap_worker_runner(
    worker: dict[str, Any],
    manifest_path: Path,
    *,
    timeout: float | None = None,
    tracker: ProcessTracker | None = None,
    retries: int = 0,
) -> None:
    if not is_local_worker(worker):
        cache = worker_cache_dir(worker)
        mkdir_code = (
            "from pathlib import Path; "
            f"Path({json.dumps(cache)}).expanduser().mkdir(parents=True, exist_ok=True)"
        )
        result = run_worker_shell(
            worker,
            shell_join([worker_python(worker), "-c", mkdir_code]),
            timeout=timeout,
            tracker=tracker,
            retries=retries,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "failed to create worker cache")
    wrapper = script_path()
    copy_to_worker(
        worker,
        wrapper,
        worker_cache_file(worker, "forge.py"),
        timeout=timeout,
        tracker=tracker,
        retries=retries,
    )
    copy_dir_to_worker(
        worker,
        wrapper.parent / "forge_lib",
        worker_cache_file(worker, "forge_lib"),
        timeout=timeout,
        tracker=tracker,
        retries=retries,
    )
    # Workers receive exact task payloads from the coordinator when claiming.
    # Do not make every slot retain a full copy of a potentially huge task
    # catalog merely to obtain the shared requirements and path mappings.
    # Setup commands (doctor and sync-repos) run before a task is claimed, so
    # the bootstrap manifest must already carry this worker's host selector.
    # Otherwise host-scoped training shards are incorrectly required on every
    # worker during setup.
    active_manifest = worker_manifest(read_json(manifest_path), worker)
    active_manifest = {**active_manifest, "tasks": []}
    with tempfile.TemporaryDirectory(prefix="forge-worker-manifest-") as tmp:
        worker_manifest_path = Path(tmp) / "manifest.json"
        write_json(worker_manifest_path, active_manifest)
        copy_to_worker(
            worker,
            worker_manifest_path,
            worker_cache_file(worker, "manifest.json"),
            timeout=timeout,
            tracker=tracker,
            retries=retries,
        )

def active_worker_profile(manifest: dict[str, Any], worker: dict[str, Any]) -> str | None:
    profile = str(worker.get("profile") or "").strip()
    if not profile:
        return None
    profiles = manifest_profile_names(manifest)
    if profile not in profiles:
        host = worker_host(worker)
        path_maps = manifest.get("path_maps", {})
        path_profiles = set(str(item) for item in path_maps) if isinstance(path_maps, dict) else set()
        if host in path_profiles:
            return host
        return None
    return profile

def worker_path_map(worker: dict[str, Any]) -> dict[str, str]:
    raw = worker.get("path_map")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SystemExit(f"{worker_host(worker)}: path_map must be an object")
    return {str(src): str(dst) for src, dst in raw.items()}

def worker_profile_name(manifest: dict[str, Any], worker: dict[str, Any]) -> str | None:
    profile = active_worker_profile(manifest, worker)
    if profile:
        return profile
    if worker_path_map(worker):
        profile = str(worker.get("profile") or worker_host(worker)).strip()
        return profile or None
    return None

def manifest_with_worker_path_map(manifest: dict[str, Any], worker: dict[str, Any]) -> dict[str, Any]:
    path_map = worker_path_map(worker)
    if not path_map:
        return copy.deepcopy(manifest)
    profile = str(worker.get("profile") or worker_host(worker)).strip()
    if not profile:
        raise SystemExit(f"{worker_host(worker)}: worker profile must not be empty")
    local_manifest = copy.deepcopy(manifest)
    path_maps = local_manifest.setdefault("path_maps", {})
    if not isinstance(path_maps, dict):
        raise SystemExit("path_maps must be an object")
    path_maps[profile] = path_map
    return local_manifest

def workers_payload_for_manifest(payload: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for worker in worker_records_from_payload(payload, label="workers", allow_empty=True):
        record = dict(worker)
        profile = active_worker_profile(manifest, record)
        if profile:
            record["profile"] = profile
        records.append(record)
    return workers_payload_from_records(records)

def worker_profile_args(manifest: dict[str, Any], worker: dict[str, Any]) -> list[str]:
    profile = worker_profile_name(manifest, worker)
    if not profile:
        return []
    return ["--profile", profile]

def worker_manifest(manifest: dict[str, Any], worker: dict[str, Any]) -> dict[str, Any]:
    profile = active_worker_profile(manifest, worker)
    if profile:
        result = apply_profile(manifest, profile)
    elif worker_path_map(worker):
        profile = worker_profile_name(manifest, worker)
        result = apply_profile(manifest_with_worker_path_map(manifest, worker), profile)
    else:
        result = dict(manifest)
    result["_active_worker_host"] = worker_host(worker)
    return result

def local_manifest_for_worker(manifest: dict[str, Any], worker: dict[str, Any]) -> dict[str, Any]:
    profile = worker_profile_name(manifest, worker)
    local_manifest = manifest_with_worker_path_map(manifest, worker)
    if profile:
        local_manifest["_active_profile"] = profile
    local_manifest["_active_worker_host"] = worker_host(worker)
    return local_manifest

def normalize_host_name(value: str) -> str:
    return value.strip().lower().rstrip(".")

def current_host_names() -> set[str]:
    hostname = socket.gethostname()
    names = {hostname, host_fqdn(hostname), "localhost", "127.0.0.1", "::1"}
    result = {normalize_host_name(name) for name in names if str(name).strip()}
    for name in list(result):
        if name in {"127.0.0.1", "::1"}:
            continue
        result.update(normalize_host_name(alias) for alias in host_aliases(name))
    return result

def local_addresses() -> set[str]:
    """IPv4 addresses of this machine's interfaces, loopback excluded."""
    for command in (["ip", "-4", "-o", "addr", "show"], ["ifconfig"]):
        try:
            output = subprocess.run(command, text=True, capture_output=True, check=False, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        found = {address for address in re.findall(r"inet (?:addr:)?(\d+\.\d+\.\d+\.\d+)", output)
                 if not address.startswith("127.")}
        if found:
            return found
    return set()

def self_worker_name(workers: list[dict[str, Any]] | None = None) -> str:
    """The workers-file host that is this machine.

    Matched by address too: a worker's name in the file need not be the
    machine's hostname (pwa-hak is hsandsma-legion-pro).
    """
    if workers is None:
        workers = load_workers(default_workers_path())
    hosts = [host for host in (worker_host(worker) for worker in workers) if host]
    names = current_host_names()
    for host in hosts:
        if normalize_host_name(host) in names:
            return host
    # Only then by address: every name resolves somewhere, so an address pass
    # first could pick another worker before this one is reached by name.
    addresses = local_addresses()
    for host in hosts:
        try:
            if set(socket.gethostbyname_ex(host)[2]) & addresses:
                return host
        except OSError:
            continue
    raise SystemExit("self: this machine is not in the workers file")

def resolve_self_worker_spec(value: str) -> str:
    """Replaces ``self`` in ``host:N`` entries with this machine's worker name."""
    entries = value.split(",")
    if not any(entry.strip().partition(":")[0] == "self" for entry in entries):
        return value
    name = self_worker_name()
    return ",".join(
        name + entry.strip()[len("self"):] if entry.strip().partition(":")[0] == "self" else entry
        for entry in entries
    )

def ssh_config_hostname(host: str) -> str | None:
    host = host.strip()
    if not host:
        return None
    if host in _SSH_CONFIG_HOSTNAME_CACHE:
        return _SSH_CONFIG_HOSTNAME_CACHE[host]
    try:
        result = subprocess.run(
            ["ssh", "-G", host],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=SSH_CONFIG_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        _SSH_CONFIG_HOSTNAME_CACHE[host] = None
        return None
    if result.returncode != 0:
        _SSH_CONFIG_HOSTNAME_CACHE[host] = None
        return None
    for line in result.stdout.splitlines():
        key, _, value = line.partition(" ")
        if key == "hostname" and value.strip():
            _SSH_CONFIG_HOSTNAME_CACHE[host] = value.strip()
            return value.strip()
    _SSH_CONFIG_HOSTNAME_CACHE[host] = None
    return None

def worker_targets_current_host(worker: dict[str, Any]) -> bool:
    if is_local_worker(worker):
        return True
    current = current_host_names()
    host = worker_host(worker)
    if normalize_host_name(host) in current:
        return True
    configured = ssh_config_hostname(host)
    return bool(configured and normalize_host_name(configured) in current)

def worker_is_current_host(worker: dict[str, Any]) -> bool:
    return worker_targets_current_host(worker)

def make_parent_command(worker: dict[str, Any], path: str) -> str:
    code = (
        "from pathlib import Path; "
        f"Path({json.dumps(path)}).expanduser().parent.mkdir(parents=True, exist_ok=True)"
    )
    return shell_join([worker_python(worker), "-c", code])

def local_input_matches(path: Path, item: dict[str, Any]) -> bool:
    if not path.exists():
        return False
    expected_bytes = item.get("bytes")
    if expected_bytes is not None and path.stat().st_size != int(expected_bytes):
        return False
    expected_sha = str(item.get("sha256") or "").strip()
    return not expected_sha or sha256_file(path) == expected_sha

def worker_source_artifact_matches(
    worker: dict[str, Any],
    path: str,
    *,
    digest: str,
    timeout: float | None = None,
    tracker: ProcessTracker | None = None,
    retries: int = 0,
) -> bool:
    code = "\n".join([
        "from pathlib import Path",
        "import json, sys",
        f"root = Path({json.dumps(path)}).expanduser()",
        "try:",
        "    marker = json.loads((root / '.forge-source.json').read_text(encoding='utf-8'))",
        "except (OSError, ValueError):",
        "    marker = {}",
        f"ok = marker.get('schema') == 'forge.source-artifact.v1' and marker.get('digest') == {json.dumps(digest)}",
        "sys.exit(0 if ok else 1)",
    ])
    result = run_worker_shell(
        worker,
        shell_join([worker_python(worker), "-c", code]),
        timeout=timeout,
        tracker=tracker,
        retries=retries,
    )
    return result.returncode == 0

def worker_input_matches(
    worker: dict[str, Any],
    path: str,
    item: dict[str, Any],
    *,
    timeout: float | None = None,
    tracker: ProcessTracker | None = None,
    retries: int = 0,
) -> bool:
    expected_bytes = item.get("bytes")
    expected_sha = str(item.get("sha256") or "").strip()
    if expected_bytes is None and not expected_sha:
        return False
    code = "\n".join([
        "from pathlib import Path",
        "import hashlib",
        "import sys",
        f"path = Path({json.dumps(path)}).expanduser()",
        "ok = path.exists()",
        f"expected_bytes = {json.dumps(expected_bytes)}",
        "ok = ok and (expected_bytes is None or path.stat().st_size == int(expected_bytes))",
        f"expected_sha = {json.dumps(expected_sha)}",
        "if ok and expected_sha:",
        "    h = hashlib.sha256()",
        "    with path.open('rb') as f:",
        "        for chunk in iter(lambda: f.read(1024 * 1024), b''):",
        "            h.update(chunk)",
        "    ok = h.hexdigest() == expected_sha",
        "sys.exit(0 if ok else 1)",
    ])
    result = run_worker_shell(
        worker,
        shell_join([worker_python(worker), "-c", code]),
        timeout=timeout,
        tracker=tracker,
        retries=retries,
    )
    return result.returncode == 0

def sync_inputs_to_worker(
    worker: dict[str, Any],
    manifest: dict[str, Any],
    *,
    timeout: float | None = None,
    tracker: ProcessTracker | None = None,
    retries: int = 0,
) -> int:
    local_inputs = input_requirement_items(local_manifest_for_worker(manifest, worker))
    remote_inputs = input_requirement_items(worker_manifest(manifest, worker))
    if len(local_inputs) != len(remote_inputs):
        raise RuntimeError("profile input mapping changed input count")

    synced = 0
    for local_item, remote_item in zip(local_inputs, remote_inputs):
        src = expand_path(str(local_item.get("source") or local_item.get("path") or ""))
        dst = str(remote_item.get("path") or "")
        if not src.exists():
            raise RuntimeError(f"input does not exist: {src}")
        if remote_item.get("tree") == "source-artifact":
            from .source_artifacts import source_artifact_matches

            digest = str(remote_item.get("digest") or "")
            if not digest or not src.is_dir():
                raise RuntimeError("source artifact is missing digest or directory")
            key = (worker_host(worker), dst, digest)
            with _INPUT_TREE_SYNC_LOCK:
                if key in _SYNCED_INPUT_TREES:
                    continue
                if (
                    is_local_worker(worker)
                    and source_artifact_matches(
                        expand_path(dst),
                        digest=digest,
                    )
                ):
                    _SYNCED_INPUT_TREES.add(key)
                    continue
                if (
                    not is_local_worker(worker)
                    and worker_source_artifact_matches(
                        worker,
                        dst,
                        digest=digest,
                        timeout=timeout,
                        tracker=tracker,
                        retries=retries,
                    )
                ):
                    _SYNCED_INPUT_TREES.add(key)
                    continue
                copy_dir_to_worker(
                    worker,
                    src,
                    dst,
                    timeout=timeout,
                    tracker=tracker,
                    retries=retries,
                )
                _SYNCED_INPUT_TREES.add(key)
            synced += 1
            continue
        if remote_item.get("tree") == "directory":
            if not src.is_dir():
                raise RuntimeError(f"directory input is not a directory: {src}")
            if is_local_worker(worker) and src.resolve() == expand_path(dst).resolve():
                continue
            key = (worker_host(worker), dst)
            with _INPUT_TREE_SYNC_LOCK:
                if key in _SYNCED_DIRECTORY_TREES:
                    continue
                copy_dir_to_worker(
                    worker,
                    src,
                    dst,
                    timeout=timeout,
                    tracker=tracker,
                    retries=retries,
                )
                _SYNCED_DIRECTORY_TREES.add(key)
            synced += 1
            continue
        if remote_item.get("tree") == "lc0-inventory":
            digest = str(remote_item.get("digest") or "")
            key = (worker_host(worker), dst, digest)
            with _INPUT_TREE_SYNC_LOCK:
                if key in _SYNCED_INPUT_TREES:
                    continue
                if sync_lc0_inventory_tree(
                    worker,
                    src,
                    dst,
                    digest,
                    timeout=timeout,
                    tracker=tracker,
                    retries=retries,
                ):
                    synced += 1
                _SYNCED_INPUT_TREES.add(key)
            continue
        if is_local_worker(worker):
            target = expand_path(dst)
            if src.resolve() == target.resolve() or local_input_matches(target, remote_item):
                continue
            copy_to_worker(worker, src, dst, timeout=timeout, tracker=tracker, retries=retries)
            synced += 1
            continue
        if worker_input_matches(worker, dst, remote_item, timeout=timeout, tracker=tracker, retries=retries):
            continue
        mkdir = run_worker_shell(
            worker,
            make_parent_command(worker, dst),
            timeout=timeout,
            tracker=tracker,
            retries=retries,
        )
        if mkdir.returncode != 0:
            raise RuntimeError(mkdir.stderr.strip() or mkdir.stdout.strip() or f"failed to create parent for {dst}")
        copy_to_worker(worker, src, dst, timeout=timeout, tracker=tracker, retries=retries)
        synced += 1
    return synced


def sync_lc0_inventory_tree(
    worker: dict[str, Any],
    src: Path,
    dst: str,
    digest: str,
    *,
    timeout: float | None,
    tracker: ProcessTracker | None,
    retries: int,
) -> bool:
    if not digest:
        raise RuntimeError("LC0 inventory input is missing digest")
    if is_local_worker(worker):
        target = expand_path(dst)
        if src.resolve() != target.resolve():
            copy_dir_to_worker(worker, src, dst, timeout=timeout, tracker=tracker, retries=retries)
        if not marker_matches(target, digest):
            from .labeling import verify_inventory_tree

            verify_inventory_tree(target, digest)
        return src.resolve() != target.resolve()

    marker_code = "\n".join([
        "from pathlib import Path",
        "import json, sys",
        "root = Path(sys.argv[1]).expanduser()",
        f"marker = root / {VERIFIED_MARKER_NAME!r}",
        "try:",
        "    data = json.loads(marker.read_text())",
        "except (OSError, json.JSONDecodeError):",
        "    sys.exit(1)",
        "sys.exit(0 if data.get('digest') == sys.argv[2] else 1)",
    ])
    if run_worker_shell(
        worker,
        shell_join([worker_python(worker), "-c", marker_code, dst, digest]),
        timeout=timeout,
        tracker=tracker,
        retries=retries,
    ).returncode == 0:
        return False

    mkdir = run_worker_shell(
        worker,
        shell_join([worker_python(worker), "-c", "from pathlib import Path; import sys; Path(sys.argv[1]).expanduser().mkdir(parents=True, exist_ok=True)", dst]),
        timeout=timeout,
        tracker=tracker,
        retries=retries,
    )
    if mkdir.returncode != 0:
        raise RuntimeError(mkdir.stderr.strip() or f"failed to create {dst}")
    command = [
        "rsync", "-aL", "--delete", "--exclude", VERIFIED_MARKER_NAME,
        "-e", RSYNC_SSH, str(src) + "/", worker_rsync_target(worker, dst.rstrip("/") + "/"),
    ]
    result = run_process_command_with_retries(
        command,
        timeout=timeout,
        tracker=tracker,
        retries=retries,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"rsync failed for {src}")

    verify_code = "\n".join([
        "from pathlib import Path",
        "import hashlib, json, os, sys, tempfile",
        "root = Path(sys.argv[1]).expanduser()",
        "digest = sys.argv[2]",
        "inventory_path = root / 'inventory.json'",
        "inventory = json.loads(inventory_path.read_text())",
        "canonical = json.dumps(inventory, sort_keys=True, separators=(',', ':')).encode()",
        "if hashlib.sha256(canonical).hexdigest() != digest: sys.exit(2)",
        "total = 0",
        "for item in inventory['files']:",
        "    path = root / item['path']",
        "    if path.stat().st_size != int(item['size']): sys.exit(3)",
        "    h = hashlib.sha256()",
        "    with path.open('rb') as handle:",
        "        for chunk in iter(lambda: handle.read(1024 * 1024), b''): h.update(chunk)",
        "    if h.hexdigest() != item['sha256']: sys.exit(4)",
        "    total += path.stat().st_size",
        "marker = {'schema': inventory['schema'], 'digest': digest, 'files': len(inventory['files']), 'bytes': total}",
        f"target = root / {VERIFIED_MARKER_NAME!r}",
        "tmp = target.with_name(target.name + '.tmp')",
        "tmp.write_text(json.dumps(marker, sort_keys=True) + '\\n')",
        "os.replace(tmp, target)",
    ])
    verified = run_worker_shell(
        worker,
        shell_join([worker_python(worker), "-c", verify_code, dst, digest]),
        timeout=timeout,
        tracker=tracker,
        retries=retries,
    )
    if verified.returncode != 0:
        raise RuntimeError(verified.stderr.strip() or f"LC0 cache verification failed rc={verified.returncode}")
    return True

def manifest_has_setup_requirements(manifest: dict[str, Any]) -> bool:
    req = manifest.get("requirements", {})
    if not isinstance(req, dict):
        return False
    return bool(iter_git_requirements(manifest, req) or source_requirement_items(manifest))

def _shell_quote_arg(arg: str) -> str:
    """Quote a shell argument, but pass $VAR/path references through unquoted."""
    if arg.startswith("$"):
        return arg
    return shlex.quote(arg)

def _shell_cmd(python: str, runner: str, args: list[str]) -> str:
    """Build a shell command where runner/args may contain $VAR references."""
    quoted_args = " ".join(_shell_quote_arg(a) for a in args)
    return f"{shlex.quote(python)} {runner} {quoted_args}"

def deploy_prereq_command(
    *,
    worker: dict[str, Any],
    manifest: dict[str, Any],
    coordinator: str | None = None,
) -> str:
    runner = worker_cache_file_shell(worker, "forge.py")
    manifest_path = worker_cache_file_shell(worker, "manifest.json")
    profile_args = worker_profile_args(manifest, worker)
    python = worker_python(worker)
    commands = ["set -e"]
    preamble = worker_cache_dir_shell_preamble(worker)
    if preamble:
        commands.append(preamble)
    if coordinator:
        commands.append(_shell_cmd(python, runner, [
            "doctor", "--manifest", manifest_path,
            *profile_args, "--role", "worker", "--skip-requirements",
            "--coordinator", coordinator,
        ]))
    if manifest_has_setup_requirements(manifest):
        commands.append(_shell_cmd(python, runner, ["sync-repos", "--manifest", manifest_path, *profile_args]))
    commands.append(_shell_cmd(python, runner, ["doctor", "--manifest", manifest_path, *profile_args, "--role", "worker"]))
    return "\n".join(commands)

def deploy_work_command(
    *,
    worker: dict[str, Any],
    manifest: dict[str, Any],
    coordinator: str,
    retry_failed: bool = False,
    task_attempts: int = 0,
    task_complete_command: str | None = None,
    task_complete_sync: bool = False,
) -> str:
    runner = worker_cache_file_shell(worker, "forge.py")
    manifest_path = worker_cache_file_shell(worker, "manifest.json")
    profile_args = worker_profile_args(manifest, worker)
    python = worker_python(worker)
    args = [
        "work",
        "--manifest", manifest_path,
        "--coordinator", coordinator,
        "--worker", str(worker["host"]),
        "--worker-id", worker_process_id(
            str(worker["host"]),
            worker.get("_slot"),
            worker.get("_slots"),
        ),
        "--idle-seconds", str(DEFAULT_DEPLOY_WORK_IDLE_SECONDS),
        *profile_args,
    ]
    if retry_failed:
        args.append("--retry-failed")
    if task_attempts > 0:
        args.extend(["--task-attempts", str(task_attempts)])
    if task_complete_command:
        args.extend(["--task-complete-command", task_complete_command])
    if task_complete_sync:
        args.append("--task-complete-sync")
    cmd = _shell_cmd(python, runner, args)
    preamble = worker_cache_dir_shell_preamble(worker)
    if preamble:
        return preamble + "\n" + cmd
    return cmd

def launch_file_stem(run_name: str, index: int, worker: dict[str, Any]) -> str:
    label = worker_label(
        str(worker["host"]),
        str(worker["profile"]),
        worker.get("_slot"),
        worker.get("_slots"),
    )
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{index}-{label}")
    return f"{run_name}-{safe}"

def worker_launch_files(run_name: str, index: int, worker: dict[str, Any]) -> tuple[str, str]:
    stem = launch_file_stem(run_name, index, worker)
    return (
        worker_cache_file(worker, f"{stem}.pid"),
        worker_cache_file(worker, f"{stem}.launch.log"),
    )

def detached_shell_command(worker: dict[str, Any], script: str, *, pid_file: str, log_file: str) -> str:
    launcher = (
        "import os, subprocess, sys\n"
        "script, pid_path, log_path = sys.argv[1:4]\n"
        "os.makedirs(os.path.dirname(pid_path) or '.', exist_ok=True)\n"
        "os.makedirs(os.path.dirname(log_path) or '.', exist_ok=True)\n"
        "log = open(log_path, 'ab', buffering=0)\n"
        "process = subprocess.Popen(\n"
        "    ['sh', '-lc', script],\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=log,\n"
        "    stderr=subprocess.STDOUT,\n"
        "    start_new_session=True,\n"
        ")\n"
        "with open(pid_path, 'w', encoding='utf-8') as handle:\n"
        "    handle.write(str(process.pid) + '\\n')\n"
    )
    return shell_join([worker_python(worker), "-c", launcher, script, pid_file, log_file])

def pid_files_kill_script(cache_dir: str, patterns: list[str]) -> str:
    """Shell script that TERM-then-KILLs every PID file matching any of
    ``patterns`` under ``cache_dir``, printing each matched path.

    Each pattern is a raw (unquoted) shell glob fragment, e.g. ``"run-*.pid"``
    or ``"run-*-worker_3.pid"`` -- callers are responsible for quoting any
    data segments themselves so the ``*`` wildcards stay live.
    """
    quoted_cache = shlex.quote(cache_dir)
    pattern_list = " ".join(patterns)
    return (
        f"cache_dir={quoted_cache}; found=0; "
        f"for pattern in {pattern_list}; do "
        "for pid_file in \"$cache_dir\"/$pattern; do "
        "test -e \"$pid_file\" || continue; "
        "pid=$(sed -n '1p' \"$pid_file\" 2>/dev/null || true); "
        "case \"$pid\" in ''|*[!0-9]*) rm -f \"$pid_file\"; continue;; esac; "
        "found=1; "
        "printf '%s\\n' \"$pid_file\"; "
        "kill -TERM -\"$pid\" 2>/dev/null || kill -TERM \"$pid\" 2>/dev/null || true; "
        "done; done; "
        "remaining=200; while test \"$found\" -ne 0 && test \"$remaining\" -gt 0; do "
        "alive=0; "
        f"for pattern in {pattern_list}; do "
        "for pid_file in \"$cache_dir\"/$pattern; do "
        "test -e \"$pid_file\" || continue; "
        "pid=$(sed -n '1p' \"$pid_file\" 2>/dev/null || true); "
        "case \"$pid\" in ''|*[!0-9]*) continue;; esac; "
        "if kill -0 -\"$pid\" 2>/dev/null || kill -0 \"$pid\" 2>/dev/null; then alive=1; fi; "
        "done; done; "
        "test \"$alive\" -ne 0 || break; "
        "remaining=$((remaining - 1)); sleep 0.1; "
        "done; "
        f"for pattern in {pattern_list}; do "
        "for pid_file in \"$cache_dir\"/$pattern; do "
        "test -e \"$pid_file\" || continue; "
        "pid=$(sed -n '1p' \"$pid_file\" 2>/dev/null || true); "
        "case \"$pid\" in ''|*[!0-9]*) rm -f \"$pid_file\"; continue;; esac; "
        "kill -KILL -\"$pid\" 2>/dev/null || kill -KILL \"$pid\" 2>/dev/null || true; "
        "rm -f \"$pid_file\"; "
        "done; done"
    )

def cleanup_run_pid_files_command(cache_dir: str, run_name: str) -> str:
    return pid_files_kill_script(cache_dir, [f"{shlex.quote(run_name)}-*.pid"])


def cleanup_worker_run_cache_command(worker: dict[str, Any], run_names: list[str]) -> str:
    """Return a guarded removal command for the worker-local state of some runs."""
    safe_runs = " ".join(shlex.quote(validate_run_name(name)) for name in run_names)
    raw_cache = worker_cache_dir(worker)
    preamble = worker_cache_dir_shell_preamble(worker)
    cache_ref = "$_FORGE_CACHE" if preamble else shlex.quote(raw_cache)
    script = (
        f"cache_dir={cache_ref}; failed=0; "
        f"for run in {safe_runs}; do "
        "target=\"$cache_dir/worker-state/$run\"; "
        "test -d \"$target\" || continue; "
        "rm -rf -- \"$target\" || failed=1; "
        "done; exit $failed"
    )
    return f"{preamble}\n{script}" if preamble else script


# Runs named in one cleanup command, to stay clear of the command line limit.
CLEANUP_BATCH_RUNS = 200


def cleanup_worker_run_cache(run_dir: Path, *, timeout: float = 30.0) -> dict[str, str]:
    """Remove only ``worker-state/<run>`` after a completed run."""
    return cleanup_worker_run_caches([run_dir], timeout=timeout)


def cleanup_worker_run_caches(run_dirs: list[Path], *, timeout: float = 30.0) -> dict[str, str]:
    """Remove ``worker-state/<run>`` of these runs, with one connection per worker.

    Source artefacts, virtual environments, inventories, and task-input caches
    are intentionally retained: they can be shared by other runs.  Older runs
    without an explicit remote ``cache_dir`` may have used the historical
    ``/tmp/forge-cache`` default, so clean that same scoped directory too.
    ``timeout`` is for one run; more runs get more time.
    """
    try:
        configured_workers_path = default_workers_path()
    except SystemExit:
        configured_workers_path = None
    configured = (
        load_workers(configured_workers_path)
        if configured_workers_path is not None and configured_workers_path.exists() else []
    )
    results: dict[str, str] = {}
    targets: dict[tuple[bool, str, str], tuple[dict[str, Any], list[str]]] = {}
    for run_dir in run_dirs:
        try:
            run_name = validate_run_name(run_dir.name)
        except SystemExit as exc:
            results[f"run {run_dir.name}"] = f"error: {exc}"
            continue
        workers_path = run_dir / RUN_WORKERS_NAME
        own: list[dict[str, Any]] = []
        if workers_path.exists() and workers_path != configured_workers_path:
            try:
                own = load_workers(workers_path)
            except (OSError, SystemExit, ValueError) as exc:
                # One unreadable run must not keep the others from being cleaned.
                results[f"workers of {run_name}"] = f"error: {exc}"
        for worker in [*own, *configured]:
            variants = [worker]
            if not is_local_worker(worker) and not worker.get("cache_dir"):
                # The run could have started before the safe home-cache default.
                variants.append({**worker, "cache_dir": "/tmp/forge-cache"})
            for variant in variants:
                key = (is_local_worker(variant), str(variant["host"]), worker_cache_dir(variant))
                names = targets.setdefault(key, (variant, []))[1]
                if run_name not in names:
                    names.append(run_name)

    def clean(target: tuple[dict[str, Any], list[str]]) -> tuple[str, str]:
        worker, run_names = target
        host = str(worker["host"])
        for start in range(0, len(run_names), CLEANUP_BATCH_RUNS):
            batch = run_names[start:start + CLEANUP_BATCH_RUNS]
            script = cleanup_worker_run_cache_command(worker, batch)
            command = (
                ["sh", "-lc", script]
                if is_local_worker(worker)
                else ["ssh", *SSH_OPTS, host, managed_remote_script(script)]
            )
            try:
                result = subprocess.run(command, capture_output=True, text=True,
                                        timeout=timeout + 5.0 * (len(batch) - 1))
            except (subprocess.TimeoutExpired, OSError) as exc:
                if isinstance(exc, subprocess.TimeoutExpired):
                    return host, f"error: timed out after {exc.timeout:g}s"
                return host, f"error: {exc}"
            if result.returncode:
                detail = (result.stderr or result.stdout).strip().replace("\n", " ")
                return host, f"error: {detail or f'rc={result.returncode}'}"
        return host, "ok"

    if not targets:
        return results
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as executor:
        for host, result in executor.map(clean, targets.values()):
            previous = results.get(host)
            results[host] = result if previous in {None, "ok"} else previous
    return results

def worker_pid_glob_suffix(worker_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", worker_id)

def worker_id_pid_glob_pattern(run_name: str, worker_id: str) -> str:
    """Glob for this worker_id's PID file under a run's cache dir.

    worker_id (e.g. "pwa-hak#3") is deliberately profile-agnostic --
    worker_process_id() builds it from host+slot only, so claims/status stay
    stable across a host's configured profile. But the PID file on disk is
    named from worker_label(), which *does* embed the profile whenever it
    differs from the host (e.g. "pwa-hak/linux#3" sanitizes to
    "..._pwa-hak_linux_3.pid"). A literal-suffix glob built from worker_id
    alone therefore never matches on any host with profile != host, and
    kill_worker_id_processes() silently kills nothing. Split off the slot
    number and glob through the middle so an embedded profile segment
    doesn't break the match.
    """
    host_part, sep, slot_part = worker_id.rpartition("#")
    if not sep:
        return f"{shlex.quote(run_name)}-*-{shlex.quote(worker_pid_glob_suffix(worker_id))}.pid"
    host_glob = shlex.quote(re.sub(r"[^A-Za-z0-9_.-]+", "_", host_part))
    slot_glob = shlex.quote(re.sub(r"[^A-Za-z0-9_.-]+", "_", slot_part))
    return f"{shlex.quote(run_name)}-*-{host_glob}*_{slot_glob}.pid"

def kill_worker_id_processes(
    worker: dict[str, Any],
    run_name: str,
    worker_ids: list[str],
    *,
    timeout: float = 30.0,
) -> int:
    """Kill only the specific worker_id processes named, not the whole run.

    Used to scale a host down to a smaller slot count: kill_run_workers()
    (used by ``forge stop``) tears down every worker for a run, which is too
    blunt for "keep 8 of pwa-llm's 12 workers, stop the other 4."
    """
    if not worker_ids:
        return 0
    cache_dir = worker_cache_dir(worker)
    patterns = [worker_id_pid_glob_pattern(run_name, worker_id) for worker_id in worker_ids]
    script = pid_files_kill_script(cache_dir, patterns)
    local = is_local_worker(worker)
    command = (
        ["sh", "-lc", script]
        if local
        else ["ssh", *SSH_OPTS, str(worker["host"]), managed_remote_script(script)]
    )
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        if result.returncode == 0:
            return len([line for line in result.stdout.splitlines() if line.strip()])
    except (subprocess.TimeoutExpired, OSError):
        pass
    return 0

def kill_run_workers(run_dir: Path, *, timeout: float = 30.0) -> int:
    workers_path = run_dir / RUN_WORKERS_NAME
    if not workers_path.exists():
        try:
            workers_path = default_workers_path()
        except SystemExit:
            return 0
    workers = load_workers(workers_path)
    run_name = run_dir.name
    targets: dict[tuple[bool, str], list[str]] = {}
    seen: set[tuple[bool, str, str]] = set()
    for worker in workers:
        local = is_local_worker(worker)
        host = str(worker["host"])
        cache_dir = worker_cache_dir(worker)
        key = (local, host, cache_dir)
        if key in seen:
            continue
        seen.add(key)
        targets.setdefault((local, host), []).append(cleanup_run_pid_files_command(cache_dir, run_name))

    def kill_target(target: tuple[tuple[bool, str], list[str]]) -> int:
        (local, host), scripts = target
        script = "; ".join(scripts)
        command = (
            ["sh", "-lc", script]
            if local
            else ["ssh", *SSH_OPTS, host, managed_remote_script(script)]
        )
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
            if result.returncode == 0:
                return len([line for line in result.stdout.splitlines() if line.strip()])
        except (subprocess.TimeoutExpired, OSError):
            pass
        return 0

    if not targets:
        return 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as executor:
        return sum(executor.map(kill_target, targets.items()))


def cleanup_lingering_resume_workers(
    run_dir: Path,
    *,
    lease_seconds: int,
    label: str,
) -> int:
    manifest_path = run_dir / RUN_MANIFEST_NAME
    if not manifest_path.exists():
        return 0
    manifest = load_manifest(manifest_path)
    if not stop_requested(manifest) or run_active_task_count(
        manifest,
        lease_seconds=lease_seconds,
    ) > 0:
        return 0
    killed = kill_run_workers(run_dir)
    process_dir = worker_process_dir(manifest)
    if process_dir.is_dir():
        for path in process_dir.glob("*.json"):
            path.unlink(missing_ok=True)
    if killed:
        print(f"{label}: stopped {killed} lingering worker process(es)")
    return killed


def start_wait_monitor(
    *,
    run_dir: Path,
    manifest_path: Path,
    args: argparse.Namespace,
    notify_command: str | None,
) -> int:
    monitor_path = run_dir / "wait-monitor.json"
    if monitor_path.is_file():
        try:
            existing = read_json(monitor_path)
            pid = int(existing.get("pid") or 0)
            if pid > 0 and process_running(pid):
                return pid
        except (OSError, SystemExit, TypeError, ValueError):
            pass
    remember_notify_target(run_dir)
    command = [
        sys.executable,
        str(script_path()),
        "wait",
        "--manifest", str(manifest_path),
        "--lease-seconds", str(getattr(args, "lease_seconds", 600)),
        "--interval-seconds", str(getattr(args, "interval_seconds", 30.0)),
        "--timeout-seconds", str(getattr(args, "timeout_seconds", 0.0)),
    ]
    if notify_command:
        command.extend(["--notify-command", notify_command])
    if not bool(getattr(args, "fail_on_fail", True)):
        command.append("--no-fail-on-fail")
    log = (run_dir / "wait.log").open("ab", buffering=0)
    process = subprocess.Popen(
        outliving_command(command),
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    write_json(run_dir / "wait-monitor.json", {
        "schema": SCHEMA,
        "pid": process.pid,
        "command": command,
        "log": str(run_dir / "wait.log"),
        "started_at": now(),
        "started_epoch": epoch(),
    })
    return process.pid

def remember_run_for_web(run_name: str, *, coordinator_runs: str | None = None) -> None:
    try:
        from .web import remember_web_run

        remember_web_run(run_name, coordinator_runs=coordinator_runs)
    except ModuleNotFoundError as exc:
        if exc.name != "forge_lib.web":
            raise

def queued_run_sort_key(summary: dict[str, Any]) -> tuple[float, str]:
    queue = summary.get("queue")
    if not isinstance(queue, dict):
        return (0.0, str(summary.get("run") or ""))
    try:
        requested_epoch = float(queue.get("requested_epoch") or 0.0)
    except (TypeError, ValueError):
        requested_epoch = 0.0
    return (requested_epoch, str(summary.get("run") or ""))


def run_blocks_queue(summary: dict[str, Any]) -> bool:
    if run_done(summary):
        return False
    return run_active_count(summary) > 0 or run_current(summary)


# A run that takes its hosts holds each of them at 0 for the other runs; the
# hold lives this long without renewal by the run's wait monitor.
TAKE_HOSTS_LEASE_SECONDS = 900


def manifest_takes_hosts(manifest: Any) -> bool:
    """Whether a run takes its hosts from other runs instead of waiting in the queue.

    A run whose tasks need a GPU always does: the GPU is the host's only one.
    """
    if not isinstance(manifest, dict):
        return False
    if manifest.get("take_hosts"):
        return True
    from .capacity import task_needs_gpu

    try:
        return task_needs_gpu(manifest_task_resources(manifest))
    except SystemExit:
        return False


def taken_host_limits(manifest: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, str]:
    """What a run that takes its hosts leaves the other runs on each host.

    ``take_hosts`` takes the whole host (0).  A GPU run takes the GPU and the
    threads its task needs; the other runs keep the rest of the host.
    """
    from .capacity import task_needs_gpu

    resources = manifest_task_resources(manifest)
    limits: dict[str, str] = {}
    for record in records:
        host = worker_host(record)
        if manifest.get("take_hosts") or not task_needs_gpu(resources):
            limits[host] = "0"
            continue
        capacity = record.get("capacity") if isinstance(record.get("capacity"), dict) else {}
        hardware = capacity.get("hardware") if isinstance(capacity.get("hardware"), dict) else {}
        threads = int(hardware.get("threads") or 0)
        used = worker_record_slots(record) * int(resources.get("threads") or 1)
        # Unknown hardware: take the whole host rather than guess.
        limits[host] = str(max(0, threads - used)) if threads else "0"
    return limits


def summary_takes_hosts(summary: dict[str, Any]) -> bool:
    return manifest_takes_hosts(summary.get("manifest_payload"))


def summary_hosts(summary: dict[str, Any]) -> set[str]:
    """The hosts in a run's workers snapshot."""
    manifest = str(summary.get("manifest") or "")
    if not manifest:
        return set()
    try:
        payload = read_json(Path(manifest).parent / "workers.json")
        records = worker_records_from_payload(payload, label="workers", allow_empty=True)
    except (OSError, ValueError, SystemExit):
        return set()
    return {worker_host(record) for record in records}


def queue_blockers_for_run(
    run_name: str,
    summaries: list[dict[str, Any]],
    *,
    takes_hosts: bool | None = None,
    hosts: set[str] | None = None,
) -> list[dict[str, Any]]:
    """The runs ``run_name`` waits for.

    Runs that use the fleet wait for each other in FIFO order.  A run that
    takes its hosts never waits for those: it takes its hosts from them.  It
    waits only for an earlier run that takes one of the same hosts.
    ``takes_hosts``/``hosts`` describe a run not materialized yet.
    """
    target = next((summary for summary in summaries if str(summary.get("run")) == run_name), None)
    target_takes = summary_takes_hosts(target or {}) if takes_hosts is None else takes_hosts
    target_hosts = (summary_hosts(target) if target else set()) if hosts is None else set(hosts)
    target_key = queued_run_sort_key(target or {"run": run_name})
    target_has_turn = bool(target and (run_blocks_queue(target) or run_queue_requested(target)))
    blockers = []
    for summary in summaries:
        name = str(summary.get("run") or "")
        if name == run_name:
            continue
        if summary_takes_hosts(summary) != target_takes:
            continue
        if target_takes and not summary_hosts(summary) & target_hosts:
            continue
        if run_blocks_queue(summary):
            blockers.append(summary)
            continue
        if run_queue_requested(summary) and (
            not target_has_turn
            or (run_queue_requested(target or {}) and queued_run_sort_key(summary) < target_key)
        ):
            blockers.append(summary)
    return blockers

# Hosts a fleet run starts without because another fleet run plays on
# them; the run's wait monitor adds each one when it is free.
DEFERRED_HOSTS_NAME = "deferred-hosts.json"
DEFERRED_HOSTS_CHECK_SECONDS = 60.0


def fleet_hosts_in_use(summaries: list[dict[str, Any]], *, exclude: str) -> dict[str, str] | None:
    """Each host a live fleet run other than ``exclude`` plays on, with that run.

    None when a live fleet run's hosts are unknown: then any host may be in use.
    """
    used: dict[str, str] = {}
    for summary in summaries:
        name = str(summary.get("run") or "")
        if name == exclude or summary_takes_hosts(summary) or not run_blocks_queue(summary):
            continue
        hosts = summary_hosts(summary)
        if not hosts:
            return None
        for host in sorted(hosts):
            used.setdefault(host, name)
    return used


def fleet_launch_plan(
    run_name: str,
    summaries: list[dict[str, Any]],
    *,
    hosts: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The runs ``run_name`` waits for, and the hosts it starts without.

    A fleet run never shares a host with another live fleet run (timed games
    must not compete).  It starts at once on its hosts that no live fleet run
    uses and gets the others when they are free; it waits only when all its
    hosts are in use, or behind an earlier queued run that shares a host.
    Unknown hosts keep the old rule: every fleet run waits for every other.
    """
    target = next((summary for summary in summaries if str(summary.get("run")) == run_name), None)
    if hosts is None and summary_takes_hosts(target or {}):
        return queue_blockers_for_run(run_name, summaries), {}
    blockers = queue_blockers_for_run(run_name, summaries, takes_hosts=False, hosts=hosts)
    if not blockers:
        return [], {}
    target_hosts = set(hosts) if hosts is not None else (summary_hosts(target) if target else set())
    if not target_hosts:
        return blockers, {}
    in_use = fleet_hosts_in_use(summaries, exclude=run_name)
    if in_use is None:
        return blockers, {}
    waiting = [
        summary for summary in blockers
        if not run_blocks_queue(summary)
        and (not summary_hosts(summary) or summary_hosts(summary) & target_hosts)
    ]
    busy = {host: in_use[host] for host in sorted(target_hosts) if host in in_use}
    if waiting or set(busy) == target_hosts:
        playing = [summary for summary in blockers if run_blocks_queue(summary) and summary_hosts(summary) & target_hosts]
        return [*waiting, *playing], {}
    return [], busy


def deferred_hosts_path(run_dir: Path) -> Path:
    return run_dir / DEFERRED_HOSTS_NAME


def read_deferred_hosts(run_dir: Path) -> dict[str, dict[str, Any]]:
    try:
        hosts = read_json(deferred_hosts_path(run_dir)).get("hosts")
    except (AttributeError, OSError, SystemExit, ValueError):
        return {}
    if not isinstance(hosts, dict):
        return {}
    return {str(host): record for host, record in hosts.items() if isinstance(record, dict)}


def write_deferred_hosts(run_dir: Path, hosts: dict[str, dict[str, Any]]) -> None:
    path = deferred_hosts_path(run_dir)
    if not hosts:
        path.unlink(missing_ok=True)
        return
    write_json(path, {"schema": SCHEMA, "run": run_dir.name, "hosts": hosts})


def defer_run_hosts(run_dir: Path, busy: dict[str, str], *, label: str) -> None:
    """Take ``busy``'s hosts out of the run's workers snapshot until they are free."""
    workers_path = run_dir / RUN_WORKERS_NAME
    payload = read_json(workers_path)
    keep: list[Any] = []
    deferred = read_deferred_hosts(run_dir)
    for record in payload.get("workers") or []:
        if isinstance(record, dict) and worker_host(record) in busy:
            deferred[worker_host(record)] = record
        else:
            keep.append(record)
    write_deferred_hosts(run_dir, deferred)
    write_json(workers_path, {**payload, "workers": keep})
    users: dict[str, list[str]] = {}
    for host, other in busy.items():
        users.setdefault(other, []).append(host)
    what = "; ".join(f"{', '.join(hosts)} (in use by {other})" for other, hosts in sorted(users.items()))
    print(f"{label}: {run_dir.name} starts without {what}; it adds them when they are free", flush=True)


def reserve_fleet_host(run_name: str, record: dict[str, Any], *, lease_seconds: int) -> bool:
    """Put ``record``'s host in a fleet run's snapshot unless another fleet run plays there.

    Checked and written under the scheduler lock, so two runs never both
    get a host that was freed.  A host in use is deferred instead.
    """
    host = worker_host(record)
    run_dir = run_dir_for_name(run_name)
    with scheduler_lock():
        in_use = fleet_hosts_in_use(load_live_run_summaries(lease_seconds=lease_seconds), exclude=run_name)
        if in_use is None or host in in_use:
            deferred = read_deferred_hosts(run_dir)
            deferred.setdefault(host, record)
            write_deferred_hosts(run_dir, deferred)
            return False
        workers_path = run_dir / RUN_WORKERS_NAME
        try:
            payload = read_json(workers_path)
        except (OSError, SystemExit, ValueError):
            payload = workers_payload_from_records([])
        records = [item for item in payload.get("workers") or [] if not (isinstance(item, dict) and worker_host(item) == host)]
        write_json(workers_path, {**payload, "workers": [*records, record]})
        deferred = read_deferred_hosts(run_dir)
        if deferred.pop(host, None) is not None:
            write_deferred_hosts(run_dir, deferred)
    return True


class DeferredHostFollower:
    """Adds a fleet run's deferred hosts when no other fleet run plays on them."""

    def __init__(self, run_name: str, *, lease_seconds: int) -> None:
        self.run_name = run_name
        self.lease_seconds = lease_seconds
        self.next_check = 0.0

    def follow(self, *, can_launch: bool, now: float | None = None) -> None:
        now = time.time() if now is None else now
        if not can_launch or now < self.next_check:
            return
        self.next_check = now + DEFERRED_HOSTS_CHECK_SECONDS
        run_dir = run_dir_for_name(self.run_name)
        for host, record in sorted(read_deferred_hosts(run_dir).items()):
            if not reserve_fleet_host(self.run_name, record, lease_seconds=self.lease_seconds):
                continue
            utilization = str(record.get("utilization") or DEFAULT_UTILIZATION)
            print(f"wait: {host} is free; adding it to {self.run_name}", flush=True)
            subprocess.run(
                [sys.executable, str(script_path()), "worker", "set", f"{host}:{utilization}", self.run_name, "--no-notify"],
                stdin=subprocess.DEVNULL, check=False,
            )


def take_run_hosts(run_name: str, limits: dict[str, str], *, lease_seconds: int, label: str) -> None:
    """Hold each host at its limit for every other run, and make the active ones follow now.

    ``limits`` maps each host to what the other runs keep there (0: nothing).

    Tasks of other runs on those hosts are stopped and returned to their
    queue (as ``worker set host:0 --force`` does); a resumable task keeps
    its progress.
    """
    from .holds import run_owner, set_hold

    for host, limit in limits.items():
        set_hold(host, limit, reason=f"taken by {run_name}", seconds=TAKE_HOSTS_LEASE_SECONDS, owner=run_owner(run_name))
    others = [name for name in active_local_run_names(lease_seconds=lease_seconds) if name != run_name]
    for host, limit in limits.items():
        what = host if limit in {"0", "0%"} else f"{host} (others keep {limit} threads)"
        print(f"{label}: {run_name} takes {what}" + (f" from {', '.join(others)}" if others else ""), flush=True)
        for other in others:
            apply_hold_to_active_run(host, force=True, lease_seconds=lease_seconds, label=label,
                                     add_missing=False, run_name=other)


def release_run_hosts(run_name: str, *, lease_seconds: int, label: str) -> list[str]:
    """End ``run_name``'s holds on the hosts it took; the other active runs get them back."""
    from .holds import clear_hold, run_held_hosts, run_owner

    hosts = run_held_hosts(run_name)
    if not hosts:
        return []
    for host in hosts:
        clear_hold(host, run_owner(run_name))
    others = [name for name in active_local_run_names(lease_seconds=lease_seconds) if name != run_name]
    for host in hosts:
        print(f"{label}: {run_name} gives back {host}", flush=True)
        for other in others:
            apply_hold_to_active_run(host, force=False, lease_seconds=lease_seconds, label=label,
                                     add_missing=True, run_name=other)
    return hosts


def renew_run_hosts(run_name: str) -> None:
    from .holds import renew_hold, run_held_hosts, run_owner

    for host in run_held_hosts(run_name):
        renew_hold(host, run_owner(run_name), TAKE_HOSTS_LEASE_SECONDS)


def active_or_queued_blockers(run_name: str, *, lease_seconds: int) -> list[dict[str, Any]]:
    return queue_blockers_for_run(
        run_name,
        load_live_run_summaries(lease_seconds=lease_seconds),
    )

def queue_resume_command(args: argparse.Namespace, run_name: str) -> list[str]:
    command = [sys.executable, str(script_path()), "resume", run_name]
    # The run snapshot is durable; args.workers may be a temporary file uploaded
    # by coordinator delegation and is removed as soon as the initial command
    # returns.  A queued launch can happen hours later.
    workers = str(run_dir_for_name(run_name) / RUN_WORKERS_NAME)
    command.extend(["--workers", workers])
    if int(getattr(args, "jobs", 4)) != 4:
        command.extend(["--jobs", str(args.jobs)])
    if int(getattr(args, "task_attempts", 2)) != 2:
        command.extend(["--task-attempts", str(args.task_attempts)])
    if getattr(args, "coordinator_host", None):
        command.extend(["--coordinator-host", str(args.coordinator_host)])
    if float(getattr(args, "remote_timeout_seconds", 1800.0)) != 1800.0:
        command.extend(["--remote-timeout-seconds", str(args.remote_timeout_seconds)])
    if bool(getattr(args, "wait", False)):
        command.append("--wait")
    command.extend(["--lease-seconds", str(getattr(args, "lease_seconds", 600))])
    command.extend(["--interval-seconds", str(getattr(args, "interval_seconds", 30.0))])
    command.extend(["--timeout-seconds", str(getattr(args, "timeout_seconds", 0.0))])
    if getattr(args, "verify", None) is True:
        command.append("--verify")
    elif getattr(args, "verify", None) is False:
        command.append("--no-verify")
    if getattr(args, "merge", None):
        command.extend(["--merge", str(args.merge)])
    if bool(getattr(args, "merge_force", False)):
        command.append("--merge-force")
    if bool(getattr(args, "newline_between", False)):
        command.append("--newline-between")
    if getattr(args, "notify_command", None):
        command.extend(["--notify-command", str(args.notify_command)])
    if getattr(args, "task_complete_command", None):
        command.extend(["--task-complete-command", str(args.task_complete_command)])
    if bool(getattr(args, "task_complete_sync", False)):
        command.append("--task-complete-sync")
    if not bool(getattr(args, "fail_on_fail", True)):
        command.append("--no-fail-on-fail")
    if bool(getattr(args, "no_color", False)):
        command.append("--no-color")
    if bool(getattr(args, "verbose", False)):
        command.append("--verbose")
    return command

def clear_restart_requests(manifest: dict[str, Any], run_name: str, *, label: str) -> None:
    stop_path = stop_request_path(manifest)
    if stop_path.exists():
        stop_path.unlink()
        print(f"{label}: cleared stop request for {run_name}")
    queue_path = queue_request_path(manifest)
    if queue_path.exists():
        queue_path.unlink()
        print(f"{label}: cleared queue request for {run_name}")
    launch_path = launch_request_path(manifest)
    if launch_path.exists():
        launch_path.unlink()
        print(f"{label}: cleared launch request for {run_name}")


def clear_resume_markers(
    manifest: dict[str, Any],
    run_name: str,
    *,
    label: str,
    clear_stop: bool = True,
) -> None:
    if clear_stop:
        stop_path = stop_request_path(manifest)
        if stop_path.exists():
            stop_path.unlink()
            print(f"{label}: cleared stop request for {run_name}")
    launch_path = launch_request_path(manifest)
    launch = read_state_json(launch_path)
    if launch_path.exists() and launch_request_stale(launch):
        launch_path.unlink()
        print(f"{label}: cleared launch request for {run_name}")

def archive_failed_tasks_for_retry(manifest: dict[str, Any], run_name: str) -> list[str]:
    failed_tasks: list[str] = []
    archive_root = state_dir(manifest) / "retry-failures"
    archive_dir = archive_root / str(int(epoch() * 1000))
    suffix = 1
    while archive_dir.exists():
        suffix += 1
        archive_dir = archive_root / f"{int(epoch() * 1000)}-{suffix}"
    for task in sorted(manifest.get("tasks") or [], key=lambda item: int(item.get("index", 0))):
        if not isinstance(task, dict):
            continue
        fail_path = task_fail_path(manifest, task)
        if not fail_path.exists():
            continue
        archive_dir.mkdir(parents=True, exist_ok=True)
        fail_path.replace(archive_dir / fail_path.name)
        task_running_path(manifest, task).unlink(missing_ok=True)
        shutil.rmtree(task_claim_dir(manifest, task), ignore_errors=True)
        failed_tasks.append(str(task.get("id") or fail_path.stem))
    if failed_tasks:
        print(f"retry: archived {len(failed_tasks)} failed task marker(s) for {run_name}")
    return failed_tasks

def queue_monitor_path(run_dir: Path) -> Path:
    return run_dir / QUEUE_MONITOR_NAME

def write_queue_request(
    *,
    run_dir: Path,
    manifest: dict[str, Any],
    command: list[str],
    blockers: list[dict[str, Any]],
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    requested_at = str(existing.get("requested_at") or "") if isinstance(existing, dict) else ""
    try:
        requested_epoch = float(existing.get("requested_epoch")) if isinstance(existing, dict) else epoch()
    except (TypeError, ValueError):
        requested_epoch = epoch()
    payload = {
        "schema": SCHEMA,
        "run": run_dir.name,
        "requested_at": requested_at or now(),
        "requested_epoch": requested_epoch,
        "host": socket.gethostname(),
        "command": command,
        "blocked_by": [str(summary.get("run") or "") for summary in blockers],
    }
    state_dir(manifest).mkdir(parents=True, exist_ok=True)
    write_json(queue_request_path(manifest), payload)
    return payload

def write_launch_request(
    *,
    run_dir: Path,
    manifest: dict[str, Any],
    reason: str,
    pid: int | None = None,
) -> dict[str, Any]:
    payload = {
        "schema": SCHEMA,
        "run": run_dir.name,
        "reason": reason,
        "requested_at": now(),
        "requested_epoch": epoch(),
        "pid": int(pid or os.getpid()),
        "lease_seconds": LAUNCH_REQUEST_LEASE_SECONDS,
        "host": socket.gethostname(),
    }
    state_dir(manifest).mkdir(parents=True, exist_ok=True)
    write_json(launch_request_path(manifest), payload)
    return payload

def clear_launch_request(manifest: dict[str, Any]) -> None:
    launch_request_path(manifest).unlink(missing_ok=True)

def run_queue_launcher(payload: dict[str, Any]) -> int:
    run_name = str(payload["run"])
    command = [str(item) for item in payload["command"]]
    lease_seconds = int(payload.get("lease_seconds") or 600)
    poll_seconds = max(0.5, float(payload.get("poll_seconds") or QUEUE_LAUNCHER_POLL_SECONDS))
    fail_if_unqueued = bool(payload.get("fail_if_unqueued"))
    if payload.get("runs_dir"):
        os.environ[RUNS_DIR_ENV] = str(payload["runs_dir"])
    os.environ[COORDINATOR_RUNS_ENV] = ""

    last_blockers: list[str] | None = None
    while True:
        with scheduler_lock():
            summaries = load_live_run_summaries(lease_seconds=lease_seconds)
            target = next((summary for summary in summaries if str(summary.get("run")) == run_name), None)
            if target is None:
                print(f"queue: {run_name} disappeared", flush=True)
                return 1
            if not run_queue_requested(target):
                print(f"queue: {run_name} is no longer queued", flush=True)
                return 1 if fail_if_unqueued else 0
            blockers, busy = fleet_launch_plan(run_name, summaries)
            blocker_names = [str(summary.get("run") or "") for summary in blockers]
            if not blockers:
                manifest_path = run_manifest_path(run_name)
                if busy:
                    defer_run_hosts(manifest_path.parent, busy, label="queue")
                manifest = load_manifest(manifest_path)
                write_launch_request(run_dir=manifest_path.parent, manifest=manifest, reason="queue")
                break
        if blocker_names != last_blockers:
            print(f"queue: {run_name} waiting for {', '.join(blocker_names)}", flush=True)
            last_blockers = blocker_names
        time.sleep(poll_seconds)

    print(f"queue: launching {run_name}: {shell_join(command)}", flush=True)
    return subprocess.run(command, check=False).returncode

def queue_launcher_payload(
    *,
    run_dir: Path,
    command: list[str],
    lease_seconds: int,
    fail_if_unqueued: bool = False,
) -> dict[str, Any]:
    return {
        "run": run_dir.name,
        "runs_dir": str(runs_dir()),
        "command": command,
        "lease_seconds": lease_seconds,
        "poll_seconds": QUEUE_LAUNCHER_POLL_SECONDS,
        "fail_if_unqueued": fail_if_unqueued,
    }

def run_queue_launcher_foreground(*, run_dir: Path, command: list[str], lease_seconds: int) -> int:
    old_runs_dir = os.environ.get(RUNS_DIR_ENV)
    old_coordinator_runs = os.environ.get(COORDINATOR_RUNS_ENV)
    try:
        return run_queue_launcher(
            queue_launcher_payload(
                run_dir=run_dir,
                command=command,
                lease_seconds=lease_seconds,
                fail_if_unqueued=True,
            )
        )
    finally:
        if old_runs_dir is None:
            os.environ.pop(RUNS_DIR_ENV, None)
        else:
            os.environ[RUNS_DIR_ENV] = old_runs_dir
        if old_coordinator_runs is None:
            os.environ.pop(COORDINATOR_RUNS_ENV, None)
        else:
            os.environ[COORDINATOR_RUNS_ENV] = old_coordinator_runs

def start_queue_monitor(
    *,
    run_dir: Path,
    command: list[str],
    lease_seconds: int,
) -> int:
    with scheduler_lock():
        manifest_path = run_dir / RUN_MANIFEST_NAME
        if not manifest_path.is_file():
            return 0
        manifest = load_manifest(manifest_path)
        if not queue_request_path(manifest).is_file():
            return 0
        monitor_path = queue_monitor_path(run_dir)
        if monitor_path.is_file():
            try:
                monitor = read_json(monitor_path)
                pid = int(monitor.get("pid") or 0)
                if pid > 0 and process_is_alive(pid):
                    return pid
            except (OSError, SystemExit, TypeError, ValueError):
                pass
        payload = queue_launcher_payload(run_dir=run_dir, command=command, lease_seconds=lease_seconds)
        log = (run_dir / "queue.log").open("ab", buffering=0)
        env = os.environ.copy()
        env[RUNS_DIR_ENV] = str(runs_dir())
        env[COORDINATOR_RUNS_ENV] = ""
        process = subprocess.Popen(
            outliving_command([sys.executable, "-c", _QUEUE_LAUNCHER_CODE, json.dumps(payload)]),
            cwd=script_repo(),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        write_json(monitor_path, {
            "schema": SCHEMA,
            "pid": process.pid,
            "command": command,
            "log": str(run_dir / "queue.log"),
            "started_at": now(),
            "started_epoch": epoch(),
        })
        return process.pid


def recover_queue_monitors(
    *,
    lease_seconds: int = 600,
    exclude: set[str] | None = None,
) -> dict[str, int]:
    monitors: dict[str, int] = {}
    excluded = exclude or set()
    summaries = sorted(
        (summary for summary in load_live_run_summaries(lease_seconds=lease_seconds) if run_queue_requested(summary)),
        key=queued_run_sort_key,
    )
    for summary in summaries:
        queue = summary.get("queue")
        command = queue.get("command") if isinstance(queue, dict) else None
        if not isinstance(command, list) or not command:
            continue
        run_name = str(summary.get("run") or "")
        if run_name in excluded:
            continue
        pid = start_queue_monitor(
            run_dir=run_dir_for_name(run_name),
            command=[str(item) for item in command],
            lease_seconds=lease_seconds,
        )
        if pid:
            monitors[run_name] = pid
    return monitors

def coordinator_host_for_workers(workers: list[dict[str, Any]], coordinator_host: str | None = None) -> str:
    if coordinator_host:
        return coordinator_host
    for worker in workers:
        if worker_targets_current_host(worker):
            return worker_host(worker)
    return socket.gethostname()

def coordinator_for_worker(
    worker: dict[str, Any],
    manifest_path: Path,
    coordinator_host: str | None = None,
    *,
    force_remote: bool = False,
) -> str:
    host = str(coordinator_host or "").strip()
    if force_remote and host:
        return f"{host}:{manifest_path}"
    if worker_targets_current_host(worker):
        return str(manifest_path)
    host = host or socket.gethostname()
    return f"{host}:{manifest_path}"

def worker_label(host: str, profile: str, slot: Any = None, slots: Any = None) -> str:
    label = host if profile == host else f"{host}/{profile}"
    try:
        slot_index = int(slot or 0)
        slot_count = int(slots or 0)
    except (TypeError, ValueError):
        return label
    if slot_index > 0 and slot_count > 1:
        return f"{label}#{slot_index}"
    return label


def worker_process_id(host: str, slot: Any = None, slots: Any = None) -> str:
    try:
        slot_index = int(slot or 0)
        slot_count = int(slots or 0)
    except (TypeError, ValueError):
        return host
    if slot_index > 0 and slot_count > 1:
        return f"{host}#{slot_index}"
    return host


def deploy_setup_key(worker: dict[str, Any]) -> tuple[Any, ...]:
    return (
        worker.get("host"),
        worker.get("profile"),
        worker.get("local"),
        worker.get("cache_dir"),
        worker.get("python"),
    )

def default_run_name(template_path: Path, manifest: dict[str, Any]) -> str:
    name = str(manifest.get("name") or "").strip()
    if name:
        return validate_run_name(name)
    stem = template_path.name
    for suffix in (".manifest.json", ".json"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    return validate_run_name(stem)

def prepare_resume_manifest(
    manifest_path: Path,
    manifest: dict[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    result = prepare_run_resume(manifest_path, manifest)
    if result["preserved"]:
        print(
            f"{label}: preserved {result['preserved']} completed game(s); "
            f"created {result['continued']} remainder shard(s)"
        )
        return load_manifest(manifest_path)
    return manifest

def resolve_run_workers_payload(payload: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """Resolve each host's utilization into slots for this manifest's task cost."""
    return resolve_workers_payload(payload, manifest_task_resources(manifest))

def materialize_run(
    *,
    template_path: Path,
    workers_arg: str,
    inline_worker_defaults: str | Path | None = None,
    workers_snapshot_payload: dict[str, Any] | None = None,
    preserve_workers_snapshot: bool = False,
    comment: str | None = None,
    run_name_arg: str | None,
    resume: bool,
    replace: bool,
    attach_existing: bool = False,
) -> tuple[Path, Path, Path]:
    template = load_manifest(template_path)
    run_name = validate_run_name(run_name_arg) if run_name_arg else default_run_name(template_path, template)
    run_dir = run_dir_for_name(run_name)
    manifest_path = run_dir / RUN_MANIFEST_NAME
    workers_snapshot = run_dir / RUN_WORKERS_NAME

    if resume and replace:
        raise SystemExit("--resume and --replace are mutually exclusive")
    if attach_existing:
        if not manifest_path.exists():
            raise SystemExit(f"{run_name}: cannot attach workers; run manifest is missing")
        if not workers_snapshot.exists():
            payload = (
                workers_snapshot_payload
                if workers_snapshot_payload is not None
                else workers_payload_from_arg(
                    workers_arg or None,
                    default_ok=not bool(workers_arg),
                    inline_defaults_path=inline_worker_defaults,
                )
            )
            write_json(workers_snapshot, resolve_run_workers_payload(payload, load_manifest(manifest_path)))
        return run_dir, manifest_path, workers_snapshot
    if resume:
        if not manifest_path.exists():
            raise SystemExit(f"{run_name}: cannot resume; run manifest is missing")
        if not workers_snapshot.exists():
            payload = (
                workers_snapshot_payload
                if workers_snapshot_payload is not None
                else workers_payload_from_arg(
                    workers_arg or None,
                    default_ok=not bool(workers_arg),
                    inline_defaults_path=inline_worker_defaults,
                )
            )
            write_json(workers_snapshot, resolve_run_workers_payload(payload, load_manifest(manifest_path)))
        manifest = load_manifest(manifest_path)
        manifest = prepare_resume_manifest(manifest_path, manifest, label="resume")
        clear_restart_requests(manifest, run_name, label="resume")
        if not preserve_workers_snapshot:
            payload = (
                workers_snapshot_payload
                if workers_snapshot_payload is not None
                else workers_payload_from_arg(
                    workers_arg,
                    default_ok=False,
                    inline_defaults_path=inline_worker_defaults,
                )
            )
            write_json(
                workers_snapshot,
                resolve_run_workers_payload(payload, manifest),
            )
        return run_dir, manifest_path, workers_snapshot
    if run_dir.exists():
        if not replace:
            raise SystemExit(f"{run_name}: run already exists; pass --resume or --replace")
        archive_tmp = run_dir.parent / f".{run_name}.archive.{os.getpid()}"
        archive_tmp.mkdir(parents=True, exist_ok=True)
        for name in ("logs", "summary.json", "dataset-summary.json", "wait.log"):
            source = run_dir / name
            if not source.exists():
                continue
            target = archive_tmp / name
            if source.is_dir():
                shutil.copytree(source, target)
            else:
                shutil.copy2(source, target)
        shutil.rmtree(run_dir)

    run_dir.mkdir(parents=True)
    archive_tmp = run_dir.parent / f".{run_name}.archive.{os.getpid()}"
    if archive_tmp.exists():
        archive_root = run_dir / "archive" / time.strftime("%Y%m%d-%H%M%S")
        archive_root.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(archive_tmp), str(archive_root))
    materialized = materialize_manifest(template, run_name=run_name, run_dir=run_dir)
    clean_comment = clean_manifest_text(comment, label="--comment")
    if clean_comment:
        materialized["comment"] = clean_comment
    payload = (
        workers_snapshot_payload
        if workers_snapshot_payload is not None
        else workers_payload_from_arg(
            workers_arg,
            default_ok=False,
            inline_defaults_path=inline_worker_defaults,
        )
    )
    payload = resolve_run_workers_payload(payload, materialized)
    from .chunking import adaptive_live_rechunk_enabled

    if materialized.get("tasks") and not adaptive_live_rechunk_enabled(materialized):
        assign_task_claim_workers(
            materialized,
            workers_from_payload(payload, label=workers_arg),
        )
    state_dir(materialized).mkdir(parents=True)
    log_dir(materialized).mkdir(parents=True)
    claim_dir(materialized).mkdir(parents=True)
    (run_dir / "outputs").mkdir(parents=True)
    write_json(manifest_path, materialized)
    write_json(
        workers_snapshot,
        payload,
    )
    return run_dir, manifest_path, workers_snapshot

def cmd_deploy(args: argparse.Namespace) -> int:
    template_path = expand_path(args.manifest)
    _run_dir, manifest_path = planned_run_paths(template_path, getattr(args, "run", None))
    manifest_existed = manifest_path.exists()
    try:
        return run_deploy(args)
    except KeyboardInterrupt:
        coordinator_host, _runs_path = parse_coordinator(configured_coordinator_runs() or "")
        owns_run = (
            bool(getattr(args, "resume", False))
            or bool(getattr(args, "replace", False))
            or not manifest_existed
        )
        if not coordinator_host and owns_run and manifest_path.exists():
            manifest = load_manifest(manifest_path)
            if not stop_request_path(manifest).exists():
                cleanup = request_stop_for_run(
                    manifest_path,
                    manifest,
                    lease_seconds=int(getattr(args, "lease_seconds", 600)),
                    reason="deploy interrupted",
                )
                print(
                    f"deploy: interrupt cleanup complete killed={cleanup['killed']} "
                    f"released={len(cleanup['released'])} reset={len(cleanup['reset'])}",
                    file=sys.stderr,
                    flush=True,
                )
        raise

def run_deploy(args: argparse.Namespace) -> int:
    if not bool(getattr(args, "attach_existing", False)):
        delegated = deploy_on_coordinator(args, configured_coordinator_runs() or "")
        if delegated is not None:
            return delegated

    started_at = time.monotonic()
    template_path = expand_path(args.manifest)
    planned_run_dir, _planned_manifest_path = planned_run_paths(template_path, getattr(args, "run", None))
    run_name = planned_run_dir.name
    lease_seconds = int(getattr(args, "lease_seconds", 600))
    label = str(getattr(args, "command_label", "deploy"))
    if bool(getattr(args, "replace", False)) and planned_run_dir.exists():
        kill_run_workers(planned_run_dir)
    elif bool(getattr(args, "resume", False)) and planned_run_dir.exists():
        cleanup_lingering_resume_workers(
            planned_run_dir,
            lease_seconds=lease_seconds,
            label=label,
        )
    attach_existing = bool(getattr(args, "attach_existing", False))
    with scheduler_lock():
        if attach_existing:
            existing_queue = None
            blockers: list[dict[str, Any]] = []
        else:
            summaries = load_live_run_summaries(lease_seconds=lease_seconds)
            target = next((summary for summary in summaries if str(summary.get("run")) == run_name), None)
            existing_queue = target.get("queue") if isinstance(target, dict) else None
            blockers = queue_blockers_for_run(run_name, summaries)
        from .holds import resolving_for_run

        with resolving_for_run(run_name):
            run_dir, manifest_path, workers_path = materialize_run(
                template_path=template_path,
                workers_arg=str(args.workers),
                inline_worker_defaults=getattr(args, "worker_defaults", None),
                workers_snapshot_payload=getattr(args, "worker_snapshot_payload", None),
                preserve_workers_snapshot=bool(getattr(args, "preserve_workers_snapshot", False)),
                comment=getattr(args, "comment", None),
                run_name_arg=getattr(args, "run", None),
                resume=bool(getattr(args, "resume", False)),
                replace=bool(getattr(args, "replace", False)),
                attach_existing=attach_existing,
            )
        manifest = load_manifest(manifest_path)
        if getattr(args, "excluded_hosts", None):
            record_excluded_hosts(run_dir, args.excluded_hosts)
        takes_hosts = manifest_takes_hosts(manifest) and not attach_existing
        taken_hosts = taken_host_limits(
            manifest, worker_records_from_payload(read_json(workers_path), label=str(workers_path), allow_empty=True),
        ) if takes_hosts else {}
        if takes_hosts:
            blockers = queue_blockers_for_run(run_name, summaries, takes_hosts=True, hosts=set(taken_hosts))
        elif not attach_existing and blockers:
            fleet_hosts = {
                worker_host(record)
                for record in worker_records_from_payload(read_json(workers_path), label=str(workers_path), allow_empty=True)
            }
            blockers, busy = fleet_launch_plan(run_name, summaries, hosts=fleet_hosts)
            if busy and not blockers:
                defer_run_hosts(run_dir, busy, label=label)
        command = queue_resume_command(args, run_name)
        queued = bool(blockers)
        if queued:
            clear_launch_request(manifest)
            write_queue_request(
                run_dir=run_dir,
                manifest=manifest,
                command=command,
                blockers=blockers,
                existing=existing_queue if isinstance(existing_queue, dict) else None,
            )
        else:
            queue_request_path(manifest).unlink(missing_ok=True)
            write_launch_request(run_dir=run_dir, manifest=manifest, reason="deploy")

    if queued:
        setattr(args, "queue_handled", True)
        blocker_names = ", ".join(str(summary.get("run") or "") for summary in blockers)
        print(f"{label}: queued {run_name}; waiting for {blocker_names}")
        foreground = bool(getattr(args, "queue_foreground", False))
        monitors = recover_queue_monitors(
            lease_seconds=lease_seconds,
            exclude={run_name} if foreground else None,
        )
        if foreground:
            print(f"{label}: waiting for queued run to finish")
            print(f"{label}: status: forge status {run_name} --verbose")
            return run_queue_launcher_foreground(
                run_dir=run_dir,
                command=command,
                lease_seconds=lease_seconds,
            )
        monitor_pid = monitors.get(run_name) or start_queue_monitor(
            run_dir=run_dir,
            command=command,
            lease_seconds=lease_seconds,
        )
        print(f"{label}: queue monitor pid={monitor_pid}")
        print(f"{label}: status: forge status {run_name} --verbose")
        return 0

    if taken_hosts:
        take_run_hosts(run_name, taken_hosts, lease_seconds=lease_seconds, label=label)

    launch_workers_payload = getattr(args, "launch_workers_payload", None)
    workers = (
        workers_from_payload(launch_workers_payload, label=str(args.workers))
        if launch_workers_payload is not None
        else load_workers(workers_path)
    )
    launch_worker_ids = {
        str(worker_id)
        for worker_id in (getattr(args, "launch_worker_ids", None) or [])
    }
    if launch_worker_ids:
        workers = [
            worker for worker in workers
            if worker_process_id(
                str(worker["host"]),
                worker.get("_slot"),
                worker.get("_slots"),
            ) in launch_worker_ids
        ]
        if not workers:
            raise SystemExit(f"{label}: no requested worker IDs found in launch payload")
    jobs = max(1, int(args.jobs))
    remote_timeout = max(1.0, float(args.remote_timeout_seconds))
    bootstrap_timeout = min(remote_timeout, DEPLOY_BOOTSTRAP_TIMEOUT_SECONDS)
    setup_retries = SSH_TRANSIENT_RETRY_COUNT
    has_tasks = bool(manifest.get("tasks"))
    launch_marker_written = True
    configured_coordinator_host = getattr(args, "coordinator_host", None) or default_coordinator_host()
    coordinator_host = coordinator_host_for_workers(workers, configured_coordinator_host)
    force_remote_coordinator = bool(configured_coordinator_host)
    color_enabled = not bool(args.no_color) and sys.stdout.isatty()
    print_lock = threading.Lock()
    tracker = ProcessTracker()

    def status(message: str, *, error: bool = False) -> None:
        with print_lock:
            print(message, file=sys.stderr if error else sys.stdout, flush=True)

    def verbose_status(message: str, *, error: bool = False) -> None:
        if args.verbose:
            status(message, error=error)

    def run_worker_setup(worker: dict[str, Any]) -> subprocess.CompletedProcess[str]:
        host = str(worker["host"])
        profile = str(worker["profile"])
        label = worker_label(host, profile)
        try:
            verbose_status(f"{label}: syncing runner and manifest")
            bootstrap_worker_runner(
                worker,
                manifest_path,
                timeout=bootstrap_timeout,
                tracker=tracker,
                retries=setup_retries,
            )
            synced_inputs = sync_inputs_to_worker(
                worker,
                manifest,
                timeout=remote_timeout,
                tracker=tracker,
                retries=setup_retries,
            )
            if synced_inputs:
                verbose_status(f"{label}: synced {synced_inputs} input file(s)")
            verbose_status(f"{label}: checking prerequisites")
            coordinator = (
                coordinator_for_worker(
                    worker,
                    manifest_path,
                    coordinator_host,
                    force_remote=force_remote_coordinator,
                )
                if has_tasks else None
            )
            script = deploy_prereq_command(worker=worker, manifest=manifest, coordinator=coordinator)
            return run_worker_shell(
                worker,
                script,
                timeout=remote_timeout,
                tracker=tracker,
                retries=setup_retries,
            )
        except Exception as exc:
            return subprocess.CompletedProcess(["deploy", host], 1, stdout="", stderr=str(exc))

    def result_payload(
        index: int,
        worker: dict[str, Any],
        stage: str,
        result: subprocess.CompletedProcess[str],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        host = str(worker["host"])
        profile = str(worker["profile"])
        payload = {
            "index": index,
            "host": host,
            "profile": profile,
            "slot": worker.get("_slot"),
            "slots": worker.get("_slots"),
            "stage": stage,
            "ok": result.returncode == 0,
            "rc": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
        if extra:
            payload.update(extra)
        return payload

    def setup_worker_groups() -> list[list[tuple[int, dict[str, Any]]]]:
        groups: dict[tuple[Any, ...], list[tuple[int, dict[str, Any]]]] = {}
        for index, worker in enumerate(workers):
            groups.setdefault(deploy_setup_key(worker), []).append((index, worker))
        return list(groups.values())

    def setup_group_label(group: list[tuple[int, dict[str, Any]]]) -> str:
        worker = group[0][1]
        label = worker_label(str(worker["host"]), str(worker["profile"]))
        if len(group) > 1:
            return f"{label} [{len(group)} slots]"
        return label

    def setup_worker_group(group: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
        reuse_setup = bool(getattr(args, "reuse_worker_setup", False))
        status(
            f"  {colorize('REUSE ' if reuse_setup else 'SETUP ', 'cyan', enabled=color_enabled)} "
            f"{setup_group_label(group)}: {'existing setup' if reuse_setup else 'setup'}"
        )
        representative = group[0][1]
        prereq = (
            subprocess.CompletedProcess(["reuse", str(representative["host"])], 0, stdout="", stderr="")
            if reuse_setup else run_worker_setup(representative)
        )
        payloads = []
        for index, worker in group:
            host = str(worker["host"])
            profile = str(worker["profile"])
            label = worker_label(host, profile, worker.get("_slot"), worker.get("_slots"))
            if prereq.returncode != 0:
                verbose_status(f"{label}: prerequisites FAILED rc={prereq.returncode}", error=True)
            else:
                verbose_status(f"{label}: prerequisites OK")
            payloads.append(result_payload(index, worker, "setup", prereq))
        return payloads

    def run_worker(index: int, worker: dict[str, Any]) -> dict[str, Any]:
        host = str(worker["host"])
        profile = str(worker["profile"])
        label = worker_label(host, profile, worker.get("_slot"), worker.get("_slots"))
        verbose_status(f"{label}: running tasks")
        script = deploy_work_command(
            worker=worker,
            manifest=manifest,
            coordinator=coordinator_for_worker(
                worker,
                manifest_path,
                coordinator_host,
                force_remote=force_remote_coordinator,
            ),
            retry_failed=bool(getattr(args, "retry_failed", False)),
            task_attempts=int(getattr(args, "task_attempts", 0)),
            task_complete_command=getattr(args, "task_complete_command", None),
            task_complete_sync=bool(getattr(args, "task_complete_sync", False)),
        )
        result = run_worker_shell(worker, script, timeout=remote_timeout, tracker=tracker)
        if result.returncode == 0:
            verbose_status(f"{label}: tasks OK")
            return result_payload(index, worker, "tasks", result)
        verbose_status(f"{label}: tasks FAILED rc={result.returncode}", error=True)
        return result_payload(index, worker, "tasks", result)

    def launch_worker(index: int, worker: dict[str, Any]) -> dict[str, Any]:
        host = str(worker["host"])
        profile = str(worker["profile"])
        label = worker_label(host, profile, worker.get("_slot"), worker.get("_slots"))
        verbose_status(f"{label}: launching worker")
        pid_file, log_file = worker_launch_files(run_dir.name, index, worker)
        script = deploy_work_command(
            worker=worker,
            manifest=manifest,
            coordinator=coordinator_for_worker(
                worker,
                manifest_path,
                coordinator_host,
                force_remote=force_remote_coordinator,
            ),
            retry_failed=bool(getattr(args, "retry_failed", False)),
            task_attempts=int(getattr(args, "task_attempts", 0)),
            task_complete_command=getattr(args, "task_complete_command", None),
            task_complete_sync=bool(getattr(args, "task_complete_sync", False)),
        )
        result = run_worker_shell(
            worker,
            detached_shell_command(worker, script, pid_file=pid_file, log_file=log_file),
            timeout=remote_timeout,
            tracker=tracker,
            retries=setup_retries,
        )
        if result.returncode == 0:
            verbose_status(f"{label}: launch OK")
            return result_payload(index, worker, "launch", result, {"pid_file": pid_file, "log_file": log_file})
        verbose_status(f"{label}: launch FAILED rc={result.returncode}", error=True)
        return result_payload(index, worker, "launch", result, {"pid_file": pid_file, "log_file": log_file})

    def cleanup_failed_launch(reason: str) -> dict[str, Any]:
        return request_stop_for_run(
            manifest_path,
            manifest,
            lease_seconds=lease_seconds,
            reason=reason,
        )

    def started_task_count(counts: dict[str, int]) -> int:
        return counts["done"] + counts["fail"] + counts["running"] + counts["claimed"] + counts["stale"]

    def wait_for_launch_started(before_started: int, expected_new_started: int) -> int:
        if expected_new_started <= 0:
            return 0
        deadline = time.monotonic() + DEPLOY_STARTUP_TIMEOUT_SECONDS
        observed_new_started = 0
        while True:
            summary = status_summary(manifest, lease_seconds=600)
            counts = summary["counts"]
            started = started_task_count(counts)
            observed_new_started = max(observed_new_started, max(0, started - before_started))
            if started >= before_started + expected_new_started:
                return observed_new_started
            if time.monotonic() >= deadline:
                return observed_new_started
            time.sleep(DEPLOY_STARTUP_POLL_SECONDS)

    def result_output(item: dict[str, Any]) -> str:
        return "\n".join(
            part.strip()
            for part in (str(item.get("stdout") or ""), str(item.get("stderr") or ""))
            if part.strip()
        )

    def launch_log_diagnostic(item: dict[str, Any]) -> str:
        log_file = str(item.get("log_file") or "").strip()
        if not log_file:
            return ""
        index = int(item["index"])
        result = run_worker_shell(
            workers[index],
            f"tail -n 40 -- {shlex.quote(log_file)} 2>/dev/null || true",
            timeout=min(remote_timeout, 30.0),
            tracker=tracker,
            retries=setup_retries,
        )
        return result_output({"stdout": result.stdout, "stderr": result.stderr})

    def result_host_label(item: dict[str, Any]) -> str:
        return worker_label(str(item["host"]), str(item["profile"]))

    def failure_summary_reason(output: str) -> str:
        text = output.strip()
        lower = text.lower()
        if not text:
            return "failed without output"
        if "no route to host" in lower or "connection timed out" in lower or "could not resolve hostname" in lower:
            return "not responding"
        missing_engine = re.search(
            r"engine\s+(\S+)\s+is missing and Enyo commit\s+([0-9A-Fa-f]+)\s+is unavailable",
            text,
        )
        if missing_engine:
            engine = Path(missing_engine.group(1)).name
            commit = missing_engine.group(2)
            return f"missing {engine} (Enyo commit {commit} unavailable)"
        missing_input = re.search(r"required input missing:\s*(\S+)", text)
        if missing_input:
            return f"missing {Path(missing_input.group(1)).name}"
        missing_command = re.search(r"required command not found:\s*(\S+)", text)
        if missing_command:
            return f"missing {Path(missing_command.group(1)).name}"
        invalid_reference = re.search(r"fatal: invalid reference:\s*([0-9A-Fa-f]+)", text)
        if invalid_reference:
            return f"missing Enyo commit {invalid_reference.group(1)}"
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), text)
        return first_line[:160]

    def print_failure_summary(items: list[dict[str, Any]]) -> None:
        failed_items = [item for item in items if not bool(item["ok"])]
        if not failed_items:
            return
        host_reasons: dict[str, list[str]] = {}
        for item in failed_items:
            host = result_host_label(item)
            reason = failure_summary_reason(result_output(item))
            reasons = host_reasons.setdefault(host, [])
            if reason not in reasons:
                reasons.append(reason)
        total_hosts = len({worker_label(str(worker["host"]), str(worker["profile"])) for worker in workers})
        failed_hosts = len(host_reasons)
        status(f"deploy: failed on {failed_hosts}/{total_hosts} host(s):", error=True)
        for host in sorted(host_reasons):
            status(f"  {host}:", error=True)
            for reason in host_reasons[host]:
                status(f"      {reason}", error=True)

    def result_label(items: list[dict[str, Any]]) -> str:
        first = min(items, key=lambda entry: int(entry["index"]))
        if len(items) == 1:
            return worker_label(
                str(first["host"]),
                str(first["profile"]),
                first.get("slot"),
                first.get("slots"),
            )
        label = worker_label(str(first["host"]), str(first["profile"]))
        return f"{label} [{len(items)} slots]"

    def result_groups(items: list[dict[str, Any]], *, show_success: bool) -> list[list[dict[str, Any]]]:
        if args.verbose:
            return [[item] for item in sorted(items, key=lambda entry: int(entry["index"]))]
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        order: list[tuple[Any, ...]] = []
        for item in sorted(items, key=lambda entry: int(entry["index"])):
            ok = bool(item["ok"])
            if ok and not show_success:
                continue
            key = (
                ok,
                item.get("host"),
                item.get("profile"),
                item.get("stage"),
                item.get("rc"),
                result_output(item),
            )
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(item)
        return [groups[key] for key in order]

    def print_results(items: list[dict[str, Any]], *, show_success: bool = False) -> None:
        for group in result_groups(items, show_success=show_success):
            item = min(group, key=lambda entry: int(entry["index"]))
            ok = bool(item["ok"])
            marker_text = "OK" if ok else "FAILED"
            marker_color = "green" if ok else "red"
            marker = colorize(f"{marker_text:<6}", marker_color, enabled=color_enabled)
            suffix = "" if ok else f" rc={item['rc']}"
            status(
                f"  {marker} "
                f"{result_label(group)}: "
                f"{item['stage']}{suffix}"
            )
            output = result_output(item)
            if output and (args.verbose or not ok):
                for line in output.splitlines():
                    status(f"         {line}")

    def collect_setup_results(
        future_to_group: dict[concurrent.futures.Future[Any], list[tuple[int, dict[str, Any]]]],
        on_ready: Callable[[list[dict[str, Any]]], None] | None = None,
        stop_when_tasks_done: bool = False,
    ) -> list[dict[str, Any]]:
        setup_results_list: list[dict[str, Any]] = []
        pending = set(future_to_group)
        while pending:
            done, pending = concurrent.futures.wait(
                pending,
                timeout=0.5 if stop_when_tasks_done else None,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            if not done:
                if stop_when_tasks_done:
                    try:
                        current = load_manifest(manifest_path)
                        current_summary = status_summary(current, lease_seconds=lease_seconds)
                        current_counts = current_summary["counts"]
                        if current_counts["done"] == len(current.get("tasks") or []):
                            status(
                                colorize(
                                    "deploy: tasks completed while setup was still pending; stopping setup",
                                    "yellow",
                                    enabled=color_enabled,
                                ),
                                error=True,
                            )
                            tracker.terminate_all()
                            for future in pending:
                                future.cancel()
                            concurrent.futures.wait(pending, timeout=2)
                            break
                    except (OSError, ValueError, json.JSONDecodeError):
                        pass
                continue
            for future in done:
                pending.discard(future)
                group_results = future.result()
                setup_results_list.extend(group_results)
                print_results(group_results, show_success=bool(args.verbose))
                if on_ready is not None and all(item["ok"] for item in group_results):
                    on_ready(group_results)
        return setup_results_list

    status(colorize(f"deploy: run={run_dir.name} workers={len(workers)} jobs={jobs}", "cyan", enabled=color_enabled))
    if has_tasks and not attach_existing:
        from .cloud import start_cloud_requests

        start_cloud_requests(
            getattr(args, "workers", None),
            run_dir.name,
            log=lambda message: status(colorize(message, "cyan", enabled=color_enabled)),
        )
    task_count = len(manifest.get("tasks") or [])
    if (
        has_tasks
        and str(manifest.get("kind") or "") != "spsa"
        and len(workers) > 1
        and task_count < len(workers) * 4
    ):
        status(
            colorize(
                f"deploy: warning: {task_count} shard(s) for {len(workers)} worker slot(s); "
                "long shards balance better with at least 4x more shards than slots",
                "yellow",
                enabled=color_enabled,
            ),
            error=True,
        )
    setup_groups = setup_worker_groups()
    setup_jobs = jobs
    if has_tasks and bool(getattr(args, "launch_only", False)):
        setup_jobs = max(setup_jobs, len(setup_groups))
    executor: concurrent.futures.ThreadPoolExecutor | None = concurrent.futures.ThreadPoolExecutor(max_workers=setup_jobs)
    launch_executor: concurrent.futures.ThreadPoolExecutor | None = None
    interrupted = False
    startup_failed = False
    futures: list[concurrent.futures.Future[Any]] = []
    launch_futures: list[concurrent.futures.Future[Any]] = []
    launch_only = has_tasks and bool(getattr(args, "launch_only", False))
    before_started = 0
    before_pending = 0
    if launch_only:
        before_launch = status_summary(manifest, lease_seconds=600)
        before_counts = before_launch["counts"]
        before_started = started_task_count(before_counts)
        before_pending = before_counts["pending"]
        launch_executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(workers)))

    completion_monitor_pid = 0

    def launch_ready_workers(group_results: list[dict[str, Any]]) -> None:
        nonlocal completion_monitor_pid
        assert launch_executor is not None
        if bool(getattr(args, "start_wait_monitor", False)) and completion_monitor_pid <= 0:
            completion_monitor_pid = start_wait_monitor(
                run_dir=run_dir,
                manifest_path=manifest_path,
                args=args,
                notify_command=getattr(
                    args,
                    "wait_monitor_notify_command",
                    getattr(args, "notify_command", None) or default_notify_command(),
                ),
            )
            if completion_monitor_pid:
                status(colorize(f"deploy: completion monitor pid={completion_monitor_pid}", "green", enabled=color_enabled))
        status(
            colorize(
                f"deploy: {result_label(group_results)} ready; launching now",
                "green",
                enabled=color_enabled,
            )
        )
        for item in group_results:
            index = int(item["index"])
            launch_futures.append(launch_executor.submit(launch_worker, index, workers[index]))

    try:
        future_to_group = {
            executor.submit(setup_worker_group, group): group
            for group in setup_groups
        }
        futures = list(future_to_group)
        setup_results_list = collect_setup_results(
            future_to_group,
            launch_ready_workers if launch_only else None,
            stop_when_tasks_done=launch_only,
        )
        setup_failed = sum(1 for item in setup_results_list if not item["ok"])
        setup_failed_results = [item for item in setup_results_list if not item["ok"]]
        ready_worker_items = [
            (int(item["index"]), workers[int(item["index"])])
            for item in setup_results_list
            if item["ok"]
        ]
        if not has_tasks or not ready_worker_items:
            results = setup_results_list
        else:
            if setup_failed:
                status(
                    colorize(
                        f"deploy: setup partial; {len(ready_worker_items)}/{len(workers)} slots ready",
                        "yellow",
                        enabled=color_enabled,
                    ),
                )
            executor.shutdown(wait=not launch_only, cancel_futures=launch_only)
            executor = None
            if launch_only:
                expected_new_started = min(before_pending, len(ready_worker_items))
                launch_results = [future.result() for future in concurrent.futures.as_completed(launch_futures)]
                results = setup_failed_results + launch_results
                print_results(launch_results, show_success=bool(args.verbose))
                if all(item["ok"] for item in launch_results):
                    status(colorize("deploy: verifying workers started", "cyan", enabled=color_enabled))
                    started_workers = wait_for_launch_started(before_started, expected_new_started)
                    if started_workers >= expected_new_started:
                        status(colorize("deploy: workers active", "green", enabled=color_enabled))
                    elif started_workers > 0:
                        status(
                            colorize(
                                f"deploy: workers partially active; {started_workers}/{expected_new_started} slots started",
                                "yellow",
                                enabled=color_enabled,
                            ),
                            error=True,
                        )
                    else:
                        status(
                            colorize(
                                "deploy: workers launched; task claims are still pending",
                                "yellow",
                                enabled=color_enabled,
                            ),
                        )
                        diagnostics: dict[str, list[str]] = {}
                        for item in launch_results:
                            diagnostic = launch_log_diagnostic(item)
                            if diagnostic:
                                diagnostics.setdefault(result_host_label(item), []).append(diagnostic)
                        if diagnostics:
                            status("deploy: startup diagnostics:", error=True)
                            for host, messages in sorted(diagnostics.items()):
                                status(f"  {host}:", error=True)
                                for message in messages:
                                    for line in message.splitlines():
                                        status(f"      {line}", error=True)
            else:
                executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(ready_worker_items)))
                task_message = (
                    "deploy: setup complete; starting tasks"
                    if setup_failed == 0
                    else "deploy: setup partial; starting tasks on ready workers"
                )
                status(colorize(task_message, "green" if setup_failed == 0 else "yellow", enabled=color_enabled))
                futures = [
                    executor.submit(run_worker, index, worker)
                    for index, worker in ready_worker_items
                ]
                task_results = [future.result() for future in concurrent.futures.as_completed(futures)]
                results = setup_failed_results + task_results
                print_results(task_results, show_success=bool(args.verbose))
        print_failure_summary(results)
    except KeyboardInterrupt:
        interrupted = True
        status(colorize("deploy: interrupted; stopping active worker commands", "yellow", enabled=color_enabled), error=True)
        tracker.terminate_all()
        all_futures = futures + launch_futures
        concurrent.futures.wait(all_futures, timeout=2)
        for future in all_futures:
            future.cancel()
        cleanup = cleanup_failed_launch("deploy interrupted")
        status(
            "deploy: interrupt cleanup complete "
            f"killed={cleanup['killed']} released={len(cleanup['released'])} "
            f"reset={len(cleanup['reset'])}",
            error=True,
        )
        return 130
    except BaseException:
        if launch_marker_written:
            clear_launch_request(manifest)
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=not interrupted, cancel_futures=interrupted)
        if launch_executor is not None:
            launch_executor.shutdown(wait=not interrupted, cancel_futures=interrupted)

    command_stage_started = any(item["stage"] in ("launch", "tasks") for item in results)
    if not has_tasks:
        failed = sum(1 for item in results if not item["ok"])
    elif not command_stage_started:
        failed = max(1, sum(1 for item in results if not item["ok"]))
    else:
        failed = (
            sum(1 for item in results if item["stage"] in ("launch", "tasks") and not item["ok"])
            + (1 if startup_failed else 0)
        )
    if not has_tasks:
        status(colorize("deploy: setup complete", "green", enabled=color_enabled) if failed == 0 else colorize("deploy: setup failed", "red", enabled=color_enabled))
    elif not command_stage_started:
        status(colorize("deploy: setup failed; no tasks started", "red", enabled=color_enabled))
    elif bool(getattr(args, "launch_only", False)):
        status(colorize("deploy: launch complete", "green", enabled=color_enabled) if failed == 0 else colorize("deploy: launch failed", "red", enabled=color_enabled))
    else:
        status(colorize("deploy: tasks complete", "green", enabled=color_enabled) if failed == 0 else colorize("deploy: tasks failed", "red", enabled=color_enabled))
    notify_command = None if bool(getattr(args, "no_notify", False)) else (
        getattr(args, "notify_command", None) or default_notify_command()
    )
    completion_deferred_to_wait = False
    if failed == 0 and has_tasks and bool(getattr(args, "launch_only", False)):
        if bool(getattr(args, "start_wait_monitor", False)):
            monitor_pid = completion_monitor_pid or start_wait_monitor(
                run_dir=run_dir,
                manifest_path=manifest_path,
                args=args,
                notify_command=getattr(args, "wait_monitor_notify_command", notify_command),
            )
            if monitor_pid:
                completion_deferred_to_wait = True
                write_launch_request(
                    run_dir=run_dir,
                    manifest=manifest,
                    reason="wait-monitor",
                    pid=monitor_pid,
                )
                status(colorize(f"deploy: wait monitor pid={monitor_pid}", "green", enabled=color_enabled))
        elif bool(getattr(args, "defer_completion_notify", False)):
            completion_deferred_to_wait = True
    if notify_command and not completion_deferred_to_wait:
        run_notify_command(
            notify_command,
            deploy_event_payload(
                run_dir=run_dir,
                manifest_path=manifest_path,
                workers_path=workers_path,
                manifest=manifest,
                results=results,
                failed=failed,
                has_tasks=has_tasks,
                elapsed_seconds=time.monotonic() - started_at,
            ),
        )
    commit_payload = getattr(args, "worker_snapshot_commit_payload", None)
    if failed == 0 and commit_payload is not None:
        write_json(workers_path, commit_payload)
    if launch_marker_written and not completion_deferred_to_wait:
        clear_launch_request(manifest)
    return 1 if failed else 0

def planned_run_name(template_path: Path, run_name_arg: str | None) -> str:
    template = load_manifest(template_path)
    return validate_run_name(run_name_arg) if run_name_arg else default_run_name(template_path, template)

def planned_run_paths(template_path: Path, run_name_arg: str | None) -> tuple[Path, Path]:
    run_name = planned_run_name(template_path, run_name_arg)
    run_dir = run_dir_for_name(run_name)
    return run_dir, run_dir / RUN_MANIFEST_NAME

def command_rc_from_system_exit(exc: SystemExit) -> int:
    if isinstance(exc.code, int):
        return int(exc.code)
    if exc.code:
        print(str(exc.code), file=sys.stderr)
        return 1
    return 0

def run_command_stage(label: str, name: str, func: Any, args: argparse.Namespace) -> int:
    try:
        rc = int(func(args))
    except SystemExit as exc:
        rc = command_rc_from_system_exit(exc)
    if rc:
        print(f"{label}: {name} failed rc={rc}", file=sys.stderr)
    return rc

def run_control_command_args(name: str, args: argparse.Namespace) -> list[str]:
    command = [name]
    if args.run is not None:
        command.append(str(args.run))
    if name == "extend":
        command.extend(["--games", str(args.games)])
    if bool(getattr(args, "interrupted", False)):
        command.append("--interrupted")
    if getattr(args, "workers", None):
        command.extend(["--workers", str(args.workers)])
    if bool(getattr(args, "wait", False)):
        command.append("--wait")
    if getattr(args, "verify", None) is True:
        command.append("--verify")
    elif getattr(args, "verify", None) is False:
        command.append("--no-verify")
    if getattr(args, "merge", None):
        command.extend(["--merge", str(args.merge)])
    if bool(getattr(args, "merge_force", False)):
        command.append("--merge-force")
    if bool(getattr(args, "newline_between", False)):
        command.append("--newline-between")
    if getattr(args, "notify_command", None):
        command.extend(["--notify-command", str(args.notify_command)])
    if getattr(args, "task_complete_command", None):
        command.extend(["--task-complete-command", str(args.task_complete_command)])
    if bool(getattr(args, "task_complete_sync", False)):
        command.append("--task-complete-sync")
    if bool(getattr(args, "no_color", False)):
        command.append("--no-color")
    if bool(getattr(args, "verbose", False)):
        command.append("--verbose")
    if int(getattr(args, "jobs", 4)) != 4:
        command.extend(["--jobs", str(args.jobs)])
    if int(getattr(args, "task_attempts", 2)) != 2:
        command.extend(["--task-attempts", str(args.task_attempts)])
    command.extend(["--lease-seconds", str(args.lease_seconds)])
    return command

NOTIFY_AGENTS = ("claude", "codex")


def notify_target() -> str | None:
    """Where the completion line of a run started here goes, as
    host:session:window.pane: FORGE_NOTIFY_TARGET, else this tmux pane when
    it runs an agent. The run itself starts on the coordinator over ssh,
    which keeps neither variable, so the launcher resolves it."""
    target = os.environ.get("FORGE_NOTIFY_TARGET")
    if target:
        return target
    pane = os.environ.get("TMUX_PANE")
    if not pane:
        return None
    try:
        shown = subprocess.run(
            ["tmux", "display", "-p", "-t", pane, "#{pane_current_command} #S:#I.#P"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5, check=False,
        ).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    if len(shown) != 2 or shown[0] not in NOTIFY_AGENTS:
        return None
    return f"{socket.gethostname().split('.')[0]}:{shown[1]}"


def remember_notify_target(run_dir: Path) -> None:
    """Save where the run's completion line goes, with the run: a monitor
    restarted later (forge resume, a reboot, by hand) runs without the
    starter's environment, and would otherwise notify no one."""
    path = run_dir / NOTIFY_TARGET_FILE
    target = notify_target()
    if target and not path.exists():
        path.write_text(target + "\n", encoding="utf-8")


def forwarded_env() -> str:
    """Variables a coordinator command keeps from the launcher."""
    pairs = {"HOOK_EVENTS": os.environ.get("HOOK_EVENTS"), "FORGE_NOTIFY_TARGET": notify_target()}
    return "".join(f"{name}={shlex.quote(value)} " for name, value in pairs.items() if value)


def interruptible_coordinator_command(
    host: str,
    runs_path: str,
    command: list[str],
) -> subprocess.CompletedProcess[str]:
    pid_file = f"/tmp/forge-control-{uuid.uuid4().hex}.pid"
    reset_sigint_exec = (
        "import os, signal, sys; "
        "signal.signal(signal.SIGINT, signal.SIG_DFL); "
        "os.execvp(sys.argv[1], sys.argv[1:])"
    )
    hook_events_env = forwarded_env()
    child = (
        f"exec env {shlex.quote(COORDINATOR_RUNS_ENV)}= "
        f"{shlex.quote(RUNS_DIR_ENV)}={shlex.quote(runs_path)} "
        f"{hook_events_env}"
        f"python3 -c {shlex.quote(reset_sigint_exec)} forge {shell_join(command)}"
    )
    remote = (
        f"{NORMAL_PRIORITY}"
        "command -v forge >/dev/null 2>&1 || "
        "{ echo 'forge not found in PATH on coordinator' >&2; exit 127; }; "
        f"pid_file={shlex.quote(pid_file)}; rm -f \"$pid_file\"; "
        f"sh -lc {shlex.quote(child)} & pid=$!; "
        "printf '%s\\n' \"$pid\" > \"$pid_file\"; "
        "trap 'kill -INT \"$pid\" 2>/dev/null; wait \"$pid\" 2>/dev/null; "
        "rm -f \"$pid_file\"; exit 130' INT TERM HUP; "
        "wait \"$pid\"; rc=$?; rm -f \"$pid_file\"; exit $rc"
    )
    return run_interruptible_coordinator_process(host, remote, pid_file)

def run_control_on_coordinator(name: str, args: argparse.Namespace, coordinator_runs: str) -> int:
    host, runs_path = parse_coordinator(coordinator_runs)
    command = run_control_command_args(name, args)
    if host:
        result = interruptible_coordinator_command(host, runs_path, command)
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

def coordinator_temp_file(host: str) -> str:
    result = subprocess.run(
        ["ssh", *SSH_OPTS, host, "mktemp /tmp/forge.XXXXXX"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or "failed to create coordinator temp file")
    path = result.stdout.strip().splitlines()[-1:]
    if not path:
        raise SystemExit("coordinator did not return a temp file path")
    return path[0]

def copy_file_to_coordinator(host: str, path: Path) -> str:
    remote_path = coordinator_temp_file(host)
    try:
        result = run_process_command_with_retries(
            ["rsync", "-a", "-e", RSYNC_SSH, str(path), f"{host}:{remote_path}"],
            retries=SSH_TRANSIENT_RETRY_COUNT,
        )
    except BaseException:
        remove_coordinator_temp_files(host, [remote_path])
        raise
    if result.returncode != 0:
        remove_coordinator_temp_files(host, [remote_path])
        raise SystemExit(result.stderr.strip() or f"failed to copy {path} to {host}")
    return remote_path

def remove_coordinator_temp_files(host: str, paths: list[str]) -> None:
    safe_paths = [path for path in paths if path.startswith("/tmp/forge.")]
    if not safe_paths:
        return
    try:
        subprocess.run(
            ["ssh", *SSH_OPTS, host, shell_join(["rm", "-f", "--", *safe_paths])],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass

def coordinator_workers_arg(host: str, workers_arg: str) -> str:
    path = expand_path(workers_arg)
    if path.exists():
        return copy_file_to_coordinator(host, path)
    if worker_arg_looks_like_path(workers_arg):
        raise SystemExit(f"workers file not found: {workers_arg}")
    return workers_arg

def append_deploy_options(command: list[str], args: argparse.Namespace, *, coordinator_host: str) -> None:
    if getattr(args, "run", None):
        command.extend(["--run", str(args.run)])
    if getattr(args, "comment", None):
        command.extend(["--comment", str(args.comment)])
    for flag in ("resume", "replace", "retry_failed", "no_color", "verbose", "task_complete_sync"):
        if bool(getattr(args, flag, False)):
            command.append("--" + flag.replace("_", "-"))
    if int(getattr(args, "jobs", 4)) != 4:
        command.extend(["--jobs", str(args.jobs)])
    if int(getattr(args, "task_attempts", 2)) != 2:
        command.extend(["--task-attempts", str(args.task_attempts)])
    if getattr(args, "excluded_hosts", None):
        # The coordinator's start records them in the run (excluded-hosts.json).
        command.extend(["--excluded-hosts", ",".join(args.excluded_hosts)])
    command.extend(["--coordinator-host", str(getattr(args, "coordinator_host", None) or coordinator_host)])
    command.extend(["--remote-timeout-seconds", str(args.remote_timeout_seconds)])
    if getattr(args, "notify_command", None):
        command.extend(["--notify-command", str(args.notify_command)])
    if getattr(args, "task_complete_command", None):
        command.extend(["--task-complete-command", str(args.task_complete_command)])

def append_start_options(command: list[str], args: argparse.Namespace, *, coordinator_host: str) -> None:
    append_deploy_options(command, args, coordinator_host=coordinator_host)
    for flag in ("wait", "merge_force", "newline_between"):
        if bool(getattr(args, flag, False)):
            command.append("--" + flag.replace("_", "-"))
    if getattr(args, "verify", None) is True:
        command.append("--verify")
    elif getattr(args, "verify", None) is False:
        command.append("--no-verify")
    if getattr(args, "merge", None):
        command.extend(["--merge", str(args.merge)])
    command.extend(["--lease-seconds", str(args.lease_seconds)])
    command.extend(["--interval-seconds", str(args.interval_seconds)])
    command.extend(["--timeout-seconds", str(args.timeout_seconds)])
    if getattr(args, "fail_on_fail", True) is False:
        command.append("--no-fail-on-fail")

def run_launch_on_coordinator(command: list[str], coordinator_runs: str) -> int:
    host, runs_path = parse_coordinator(coordinator_runs)
    if not host:
        return 0
    result = interruptible_coordinator_command(host, runs_path, command)
    print(f"coordinator: {coordinator_runs}")
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    return result.returncode

def deploy_on_coordinator(args: argparse.Namespace, coordinator_runs: str) -> int | None:
    host, _ = parse_coordinator(coordinator_runs)
    if not host:
        return None
    temporary_paths: list[str] = []
    try:
        remote_manifest = copy_file_to_coordinator(host, expand_path(args.manifest))
        temporary_paths.append(remote_manifest)
        remote_workers = coordinator_workers_arg(host, str(args.workers))
        if remote_workers.startswith("/tmp/forge."):
            temporary_paths.append(remote_workers)
        command = ["deploy", remote_workers, remote_manifest]
        append_deploy_options(command, args, coordinator_host=host)
        return run_launch_on_coordinator(command, coordinator_runs)
    finally:
        remove_coordinator_temp_files(host, temporary_paths)

def start_on_coordinator(args: argparse.Namespace, coordinator_runs: str) -> int | None:
    host, _ = parse_coordinator(coordinator_runs)
    if not host:
        return None
    remember_run_for_web(
        planned_run_name(expand_path(args.manifest), getattr(args, "run", None)),
        coordinator_runs=coordinator_runs,
    )
    temporary_paths: list[str] = []
    try:
        remote_manifest = copy_file_to_coordinator(host, expand_path(args.manifest))
        temporary_paths.append(remote_manifest)
        remote_workers = coordinator_workers_arg(host, str(args.workers))
        if remote_workers.startswith("/tmp/forge."):
            temporary_paths.append(remote_workers)
        command = ["start", remote_manifest, "--workers", remote_workers]
        append_start_options(command, args, coordinator_host=host)
        return run_launch_on_coordinator(command, coordinator_runs)
    finally:
        remove_coordinator_temp_files(host, temporary_paths)

def run_coordinator_command(coordinator_runs: str, command: list[str]) -> subprocess.CompletedProcess[str]:
    host, runs_path = parse_coordinator(coordinator_runs)
    if host:
        hook_events_env = forwarded_env()
        remote = (
            "command -v forge >/dev/null 2>&1 || "
            "{ echo 'forge not found in PATH on coordinator' >&2; exit 127; }; "
            f"exec env {shlex.quote(COORDINATOR_RUNS_ENV)}= "
            f"{shlex.quote(COLOR_ENV)}=never "
            f"{shlex.quote(RUNS_DIR_ENV)}={shlex.quote(runs_path)} "
            f"{hook_events_env}"
            f"forge {shell_join(command)}"
        )
        return subprocess.run(
            ["ssh", *SSH_OPTS, host, remote],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    env = os.environ.copy()
    env[COORDINATOR_RUNS_ENV] = ""
    env[COLOR_ENV] = "never"
    env[RUNS_DIR_ENV] = runs_path
    return subprocess.run(
        [sys.executable, str(script_path()), *command],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        env=env,
    )

def single_active_run_name(summaries: list[dict[str, Any]], *, source: str = "") -> str:
    active = [
        status_summary_from_payload(summary)
        for summary in summaries
        if isinstance(summary, dict) and run_current(status_summary_from_payload(summary))
    ]
    qualifier = f" {source}" if source else ""
    if not active:
        raise SystemExit(f"no active Forge run found{qualifier}")
    if len(active) > 1:
        names = ", ".join(str(summary["run"]) for summary in sorted(active, key=lambda item: str(item["run"])))
        raise SystemExit(f"multiple active Forge runs found{qualifier}; specify one: {names}")
    return str(active[0]["run"])

def single_active_local_run_name(*, lease_seconds: int) -> str:
    return single_active_run_name(load_live_run_summaries(lease_seconds=lease_seconds))

def active_local_run_names(*, lease_seconds: int) -> list[str]:
    """Every active run, the one started last first."""
    active = [
        status_summary_from_payload(summary)
        for summary in load_live_run_summaries(lease_seconds=lease_seconds)
        if isinstance(summary, dict)
    ]
    active = [summary for summary in active if run_current(summary)]
    return [str(summary["run"]) for summary in sorted(active, key=run_start_sort_key)]

def single_active_coordinator_run_name(coordinator_runs: str, *, lease_seconds: int) -> str:
    result = run_coordinator_command(
        coordinator_runs,
        ["status", "--json", "--lease-seconds", str(lease_seconds)],
    )
    if result.returncode not in (0, 1):
        if result.stdout:
            print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)
        raise SystemExit(result.returncode)
    try:
        payload = normalize_status_json_payload(json.loads(result.stdout))
    except json.JSONDecodeError as exc:
        raise SystemExit("coordinator returned invalid status JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("runs"), list):
        raise SystemExit("coordinator returned unexpected status JSON")
    return single_active_run_name(payload["runs"], source="on coordinator")

def worker_control_command_args(action: str, args: argparse.Namespace) -> list[str]:
    command = ["worker", action, str(args.worker)]
    if args.run is not None:
        command.append(str(args.run))
    if action in ("add", "set"):
        if action == "set" and bool(getattr(args, "force", False)):
            command.append("--force")
        if action == "set" and getattr(args, "reason", None):
            command.extend(["--reason", str(args.reason)])
        if action == "set" and getattr(args, "duration", None):
            command.extend(["--for", str(args.duration)])
        if action == "set" and bool(getattr(args, "own", False)):
            command.append("--own")
        if action == "set" and bool(getattr(args, "soft", False)):
            command.append("--soft")
        if action == "set":
            command.extend(["--by", str(getattr(args, "by", None) or socket.gethostname())])
        if bool(getattr(args, "wait", False)):
            command.append("--wait")
        if getattr(args, "verify", None) is True:
            command.append("--verify")
        elif getattr(args, "verify", None) is False:
            command.append("--no-verify")
        if getattr(args, "merge", None):
            command.extend(["--merge", str(args.merge)])
        if bool(getattr(args, "merge_force", False)):
            command.append("--merge-force")
        if bool(getattr(args, "newline_between", False)):
            command.append("--newline-between")
        if getattr(args, "notify_command", None):
            command.extend(["--notify-command", str(args.notify_command)])
        if bool(getattr(args, "no_notify", False)):
            command.append("--no-notify")
        if getattr(args, "task_complete_command", None):
            command.extend(["--task-complete-command", str(args.task_complete_command)])
        if bool(getattr(args, "task_complete_sync", False)):
            command.append("--task-complete-sync")
        if bool(getattr(args, "no_color", False)):
            command.append("--no-color")
        if bool(getattr(args, "verbose", False)):
            command.append("--verbose")
        if int(getattr(args, "jobs", 4)) != 4:
            command.extend(["--jobs", str(args.jobs)])
        if int(getattr(args, "task_attempts", 2)) != 2:
            command.extend(["--task-attempts", str(args.task_attempts)])
        if getattr(args, "coordinator_host", None):
            command.extend(["--coordinator-host", str(args.coordinator_host)])
        if float(getattr(args, "remote_timeout_seconds", 1800.0)) != 1800.0:
            command.extend(["--remote-timeout-seconds", str(args.remote_timeout_seconds)])
        if float(getattr(args, "interval_seconds", 30.0)) != 30.0:
            command.extend(["--interval-seconds", str(args.interval_seconds)])
        if float(getattr(args, "timeout_seconds", 0.0)) != 0.0:
            command.extend(["--timeout-seconds", str(args.timeout_seconds)])
        if not bool(getattr(args, "fail_on_fail", True)):
            command.append("--no-fail-on-fail")
    elif bool(getattr(args, "keep_claims", False)):
        command.append("--keep-claims")
    command.extend(["--lease-seconds", str(args.lease_seconds)])
    return command

def run_worker_control_on_coordinator(action: str, args: argparse.Namespace, coordinator_runs: str) -> int:
    if args.run is None and action != "set":
        args = copy.copy(args)
        args.run = single_active_coordinator_run_name(
            coordinator_runs,
            lease_seconds=int(args.lease_seconds),
        )
    host, runs_path = parse_coordinator(coordinator_runs)
    command = worker_control_command_args(action, args)
    if host:
        result = interruptible_coordinator_command(host, runs_path, command)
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

def cancel_remote_coordinator_process(host: str, pid_file: str) -> None:
    cleanup = (
        f"pid_file={shlex.quote(pid_file)}; "
        "if test -r \"$pid_file\"; then "
        "pid=$(cat \"$pid_file\"); kill -INT \"$pid\" 2>/dev/null || true; "
        "i=0; while kill -0 \"$pid\" 2>/dev/null && test \"$i\" -lt 20; do "
        "sleep 1; i=$((i + 1)); done; "
        "if kill -0 \"$pid\" 2>/dev/null; then kill -TERM \"$pid\" 2>/dev/null || true; sleep 2; fi; "
        "if kill -0 \"$pid\" 2>/dev/null; then kill -KILL \"$pid\" 2>/dev/null || true; fi; "
        "fi; rm -f \"$pid_file\""
    )
    try:
        subprocess.run(
            ["ssh", *SSH_OPTS, host, cleanup],
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass

def run_interruptible_coordinator_process(
    host: str,
    remote: str,
    pid_file: str,
) -> subprocess.CompletedProcess[str]:
    command = ["ssh", *SSH_OPTS, host, remote]
    proc = subprocess.Popen(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate()
    except KeyboardInterrupt:
        cancel_remote_coordinator_process(host, pid_file)
        try:
            proc.communicate(timeout=REMOTE_PROCESS_STOP_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            ProcessTracker._terminate(proc, signal.SIGTERM)
            try:
                proc.communicate(timeout=REMOTE_PROCESS_STOP_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                ProcessTracker._terminate(proc, signal.SIGKILL)
                proc.communicate()
        raise
    return subprocess.CompletedProcess(command, proc.returncode, stdout=stdout, stderr=stderr)

def cmd_run_job(args: argparse.Namespace) -> int:
    if not bool(getattr(args, "attach_existing", False)):
        delegated = start_on_coordinator(args, configured_coordinator_runs() or "")
        if delegated is not None:
            return delegated

    template_path = expand_path(args.manifest)
    _run_dir, manifest_path = planned_run_paths(template_path, getattr(args, "run", None))
    manifest_existed = manifest_path.exists()
    try:
        return run_local_job(args)
    except KeyboardInterrupt:
        owns_run = (
            bool(getattr(args, "resume", False))
            or bool(getattr(args, "replace", False))
            or not manifest_existed
        )
        if owns_run and manifest_path.exists():
            manifest = load_manifest(manifest_path)
            if not stop_request_path(manifest).exists():
                cleanup = request_stop_for_run(
                    manifest_path,
                    manifest,
                    lease_seconds=int(args.lease_seconds),
                    reason="start interrupted",
                )
                print(
                    f"start: interrupt cleanup complete killed={cleanup['killed']} "
                    f"released={len(cleanup['released'])} reset={len(cleanup['reset'])}",
                    file=sys.stderr,
                    flush=True,
                )
        raise

def run_local_job(args: argparse.Namespace) -> int:
    label = str(getattr(args, "command_label", "start"))
    template_path = expand_path(args.manifest)
    run_dir, manifest_path = planned_run_paths(template_path, getattr(args, "run", None))
    run_name = run_dir.name
    explicit_verify = getattr(args, "verify", None)
    should_wait = bool(getattr(args, "wait", False) or getattr(args, "merge", None) or explicit_verify is True)
    should_verify = bool((should_wait and explicit_verify is not False) or getattr(args, "merge", None))
    ephemeral = bool(getattr(args, "ephemeral", False))
    remember_run_for_web(run_name, coordinator_runs=configured_coordinator_runs())

    deploy_args = argparse.Namespace(
        workers=args.workers,
        worker_defaults=getattr(args, "worker_defaults", None),
        worker_snapshot_payload=getattr(args, "worker_snapshot_payload", None),
        preserve_workers_snapshot=bool(getattr(args, "preserve_workers_snapshot", False)),
        worker_snapshot_commit_payload=getattr(args, "worker_snapshot_commit_payload", None),
        launch_workers_payload=getattr(args, "launch_workers_payload", None),
        launch_worker_ids=getattr(args, "launch_worker_ids", None),
        reuse_worker_setup=bool(getattr(args, "reuse_worker_setup", False)),
        launch_only=True,
        manifest=args.manifest,
        jobs=args.jobs,
        run=args.run,
        comment=getattr(args, "comment", None),
        resume=args.resume,
        attach_existing=bool(getattr(args, "attach_existing", False)),
        replace=args.replace,
        coordinator_host=args.coordinator_host,
        remote_timeout_seconds=args.remote_timeout_seconds,
        retry_failed=args.retry_failed,
        task_attempts=getattr(args, "task_attempts", 2),
        notify_command=args.notify_command,
        task_complete_command=getattr(args, "task_complete_command", None),
        task_complete_sync=bool(getattr(args, "task_complete_sync", False)),
        lease_seconds=args.lease_seconds,
        interval_seconds=args.interval_seconds,
        timeout_seconds=args.timeout_seconds,
        fail_on_fail=args.fail_on_fail,
        wait=args.wait,
        verify=args.verify,
        merge=args.merge,
        merge_force=args.merge_force,
        newline_between=args.newline_between,
        queue_foreground=should_wait,
        command_label=label,
        excluded_hosts=getattr(args, "excluded_hosts", None),
        # Always start a detached completion owner before the first worker.
        # A foreground --wait remains attached for output/verification, while
        # this safety monitor survives terminal or launcher death.
        start_wait_monitor=True,
        # The monitor notifies too: if the --wait launcher dies (its terminal,
        # an agent's command session), it is the only waiter left.
        # first_to_notify() keeps the two from both sending it.
        wait_monitor_notify_command=args.notify_command or default_notify_command(),
        defer_completion_notify=should_wait,
        no_color=args.no_color,
        verbose=args.verbose,
    )
    rc = run_command_stage(label, "deploy", cmd_deploy, deploy_args)
    if getattr(args, "notify_every", None) is not None and run_dir_for_name(run_name).is_dir():
        # The run's monitor reads it on each pass, also when it started first.
        from .progress_notify import write_notify_every

        write_notify_every(run_dir_for_name(run_name), int(args.notify_every))
    if bool(getattr(deploy_args, "queue_handled", False)):
        return rc
    if rc:
        initial_launch = not bool(args.resume or args.replace or getattr(args, "attach_existing", False))
        if initial_launch and manifest_path.exists():
            failed_manifest = load_manifest(manifest_path)
            failed_summary = status_summary(
                failed_manifest,
                lease_seconds=int(args.lease_seconds),
            )
            counts = failed_summary["counts"]
            if (
                counts["done"] == 0
                and counts["fail"] == 0
                and counts["running"] == 0
                and counts["claimed"] == 0
                and counts["stale"] == 0
                and not stop_request_path(failed_manifest).exists()
                and str(failed_manifest.get("kind") or "") != "distributed-train"
            ):
                shutil.rmtree(run_dir)
                mark_deleted_run_for_web(run_name)
                print(
                    f"{label}: removed undeployed run {run_name}",
                    file=sys.stderr,
                )
                return rc
        if not ephemeral:
            print(f"{label}: inspect with: forge status {run_name} --verbose", file=sys.stderr)
        return rc

    if should_wait:
        wait_args = argparse.Namespace(
            manifest=str(manifest_path),
            profile=None,
            lease_seconds=args.lease_seconds,
            interval_seconds=args.interval_seconds,
            timeout_seconds=args.timeout_seconds,
            fail_on_fail=args.fail_on_fail,
            notify_command=args.notify_command,
        )
        rc = run_command_stage(label, "wait", cmd_wait, wait_args)
        print("deploy: tasks complete" if rc == 0 else "deploy: tasks failed")
        if rc:
            print(f"{label}: deploy failed rc={rc}", file=sys.stderr)
            if not ephemeral:
                print(f"{label}: inspect with: forge status {run_name} --verbose", file=sys.stderr)
            return rc

    if should_verify:
        rc = run_command_stage(
            label,
            "verify",
            cmd_verify,
            argparse.Namespace(run=str(manifest_path.parent), skip_requirements=True),
        )
        if rc:
            if not ephemeral:
                print(f"{label}: inspect with: forge status {run_name} --verbose", file=sys.stderr)
            return rc

    if args.merge:
        merge_args = argparse.Namespace(
            run=str(manifest_path.parent),
            output=args.merge,
            force=args.merge_force,
            newline_between=args.newline_between,
            skip_requirements=True,
        )
        rc = run_command_stage(label, "merge", cmd_merge, merge_args)
        if rc:
            if not ephemeral:
                print(f"{label}: inspect with: forge status {run_name} --verbose", file=sys.stderr)
            return rc

    if ephemeral:
        print(f"{label}: ok")
    else:
        print(f"{label}: ok; status: forge status {run_name} --verbose")
    return 0

def materialized_run_paths(run_dir: Path, *, label: str) -> tuple[str, Path, Path]:
    manifest_path = run_dir / RUN_MANIFEST_NAME
    workers_path = run_dir / RUN_WORKERS_NAME
    if not manifest_path.exists():
        raise SystemExit(f"{label}: no materialized Forge run found")
    if not workers_path.exists():
        write_json(workers_path, workers_payload_from_arg(None, default_ok=True))
    return run_dir.name, manifest_path, workers_path

def resume_run_paths(run: str | None, *, lease_seconds: int) -> list[tuple[str, Path, Path]]:
    if run:
        return [materialized_run_paths(run_dir_from_arg(run), label=run)]

    incomplete = [
        summary for summary in load_run_summaries(lease_seconds=lease_seconds)
        if not run_done(summary)
    ]
    if not incomplete:
        raise SystemExit("no incomplete Forge run found")
    if len(incomplete) > 1:
        names = ", ".join(str(summary["run"]) for summary in sorted(incomplete, key=lambda item: str(item["run"])))
        raise SystemExit(f"multiple incomplete Forge runs found; specify one: {names}")
    summary = incomplete[0]
    return [materialized_run_paths(run_dir_for_name(str(summary["run"])), label=str(summary["run"]))]

AUTO_RESUMED_NAME = "auto-resumed.json"
# A run counts as interrupted only if it was active this close to the boot.
INTERRUPTED_ACTIVITY_WINDOW_SECONDS = 1800.0
# Workers heartbeat at least every 10 s: a claim silent this long in an
# interrupted run belongs to a worker that died with the reboot. Waiting for
# the 10-minute lease left a just-rebooted run "already active" forever.
INTERRUPTED_SILENT_CLAIM_SECONDS = 120


def boot_epoch() -> float | None:
    """When this host booted, or None if unknown."""
    try:
        for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
            if line.startswith("btime "):
                return float(line.split()[1])
    except (OSError, ValueError):
        pass
    try:
        out = subprocess.run(["sysctl", "-n", "kern.boottime"], capture_output=True, text=True, timeout=5).stdout
        match = re.search(r"sec = (\d+)", out)
        return float(match.group(1)) if match else None
    except (OSError, subprocess.SubprocessError):
        return None


def run_last_activity(run_dir: Path) -> float:
    """Newest task state or claim (heartbeats, finished shards); 0 if none."""
    newest = 0.0
    for folder in (run_dir / "state", run_dir / "claims"):
        if not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            try:
                newest = max(newest, path.stat().st_mtime)
            except OSError:
                continue
    return newest


def process_command_line(pid: int) -> str | None:
    """A process's command line, or None if it cannot be read."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return raw.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()
    except OSError:
        pass
    try:
        result = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def wait_monitor_alive(run_dir: Path) -> bool:
    """Whether the run's own wait monitor is running.

    After a reboot the recorded PID can belong to another process; only a
    `forge wait` for this run's manifest counts.
    """
    try:
        pid = int(read_json(run_dir / "wait-monitor.json").get("pid") or 0)
    except (OSError, SystemExit, TypeError, ValueError):
        return False
    if pid <= 0 or not process_is_alive(pid):
        return False
    command = process_command_line(pid)
    if command is None:
        return True  # cannot tell; leave the run alone
    return " wait " in f" {command} " and str(run_dir / "manifest.json") in command


def interrupted_run_paths(*, lease_seconds: int) -> list[tuple[str, Path, Path]]:
    """Runs a reboot or crash interrupted: never stopped, finished, queued or deleted.

    A run counts as interrupted when it has work left, nobody asked it to
    stop (forge stop leaves a stop request), it is not waiting in the queue,
    it had started (some task was claimed or done), its wait monitor is gone,
    and it was active shortly before this host booted (or, without a reboot,
    shortly before now). The last condition keeps old abandoned or stuck runs,
    which never got a forge stop, from being restarted by a reboot.
    """
    booted = boot_epoch()
    reference = booted if booted is not None else epoch()
    active_since = reference - INTERRUPTED_ACTIVITY_WINDOW_SECONDS
    targets = []
    for summary in load_run_summaries(lease_seconds=lease_seconds):
        if run_done(summary) or isinstance(summary.get("stop"), dict) or isinstance(summary.get("queue"), dict):
            continue
        counts = summary.get("counts") or {}
        started = sum(int(counts.get(state) or 0) for state in ("done", "running", "claimed", "stale"))
        if started == 0:
            continue
        run_dir = run_dir_for_name(str(summary["run"]))
        if wait_monitor_alive(run_dir):
            continue
        if run_last_activity(run_dir) < active_since:
            print(f"resume: {summary['run']} was not active before the reboot; left alone", file=sys.stderr)
            continue
        targets.append(materialized_run_paths(run_dir, label=str(summary["run"])))
    return targets


def worker_run_paths(run: str | None, *, lease_seconds: int) -> list[tuple[str, Path, Path]]:
    if run:
        return [materialized_run_paths(run_dir_from_arg(run), label=run)]
    run_name = single_active_local_run_name(lease_seconds=lease_seconds)
    return [materialized_run_paths(run_dir_for_name(run_name), label=run_name)]

def cloud_run_paths(run: str | None, *, lease_seconds: int) -> list[tuple[str, Path, Path]]:
    """The run cloud workers join: the one named, else the only active run
    that can use them.  A GPU training cannot (it trains on its own GPU
    hosts), so it does not make "aws:max" ambiguous beside an SPRT."""
    if run:
        return worker_run_paths(run, lease_seconds=lease_seconds)
    from .capacity import task_needs_gpu

    names = active_local_run_names(lease_seconds=lease_seconds)
    if not names:
        raise SystemExit("no active Forge run found")
    usable = []
    for name in names:
        paths = materialized_run_paths(run_dir_for_name(name), label=name)
        try:
            needs_gpu = task_needs_gpu(manifest_task_resources(load_manifest(paths[1])))
        except SystemExit:
            needs_gpu = False
        if not needs_gpu:
            usable.append(paths)
    if len(usable) == 1:
        return usable
    choices = ", ".join(sorted(paths[0] for paths in usable) or sorted(names))
    raise SystemExit(f"multiple active Forge runs can use cloud workers; specify one: {choices}"
                     if usable else f"no active Forge run can use cloud workers (GPU runs only): {choices}")

def run_active_task_count(manifest: dict[str, Any], *, lease_seconds: int) -> int:
    summary = status_summary(manifest, lease_seconds=lease_seconds)
    try:
        return int(summary.get("active_count") or 0)
    except (TypeError, ValueError):
        return 0

def run_active_worker_process_ids(manifest: dict[str, Any], worker: str, *, pending: int) -> set[str]:
    """Return live process IDs, including workers currently between claims."""
    rows = worker_process_status_rows(manifest, pending=pending)
    return {
        str(row.get("worker_id") or "")
        for row in rows
        if str(row.get("worker") or "") == worker
        and str(row.get("state") or "") != "stale"
        and str(row.get("worker_id") or "")
    }

def desired_worker_process_ids(host: str, slots: int) -> set[str]:
    if slots <= 0:
        return set()
    if slots == 1:
        return {host}
    return {f"{host}#{slot}" for slot in range(1, slots + 1)}

def missing_worker_process_ids(host: str, slots: int, active_ids: set[str]) -> set[str]:
    desired = desired_worker_process_ids(host, slots)
    normalized = set(active_ids)
    if slots > 1 and host in normalized:
        normalized.remove(host)
        normalized.add(f"{host}#1")
    return desired - normalized

def run_pending_task_count(manifest: dict[str, Any], *, lease_seconds: int) -> int:
    states = fast_task_states(manifest, lease_seconds=lease_seconds)
    return sum(
        states.get(str(task["id"]), "pending") in ("pending", "stale")
        for task in manifest.get("tasks") or []
    )

def release_worker_id_claims(
    manifest: dict[str, Any],
    *,
    worker_ids: set[str],
    lease_seconds: int,
) -> list[str]:
    """Like release_worker_claims, but scoped to specific worker_ids rather
    than a whole host -- used when scaling a host down to fewer slots."""
    from .tasks import release_claim, task_state

    released: list[str] = []
    if not worker_ids:
        return released
    for task in sorted(manifest["tasks"], key=lambda item: int(item.get("index", 0))):
        state = task_state(manifest, task, lease_seconds=lease_seconds)
        if state not in {"claimed", "running", "stale"}:
            continue
        if status_worker_id(manifest, task, state) not in worker_ids:
            continue
        release_claim(manifest, task)
        released.append(str(task["id"]))
    return released

def clear_worker_drains(
    manifest: dict[str, Any],
    hosts: list[str],
    *,
    run_name: str,
    label: str = "worker set",
) -> int:
    cleared = 0
    for host in hosts:
        marker = worker_drain_path(manifest, host)
        if not marker.exists():
            continue
        marker.unlink()
        cleared += 1
        print(f"{label}: cleared drain for {run_name} {host}")
    return cleared

def drain_worker_ids(manifest: dict[str, Any], worker_ids: list[str], *, run_name: str) -> int:
    """Stop specific worker processes from claiming; they exit once idle."""
    if not worker_ids:
        return 0
    drain_dir(manifest).mkdir(parents=True, exist_ok=True)
    for worker_id in worker_ids:
        write_json(worker_drain_path(manifest, worker_id), {
            "schema": SCHEMA,
            "run": run_name,
            "worker_id": worker_id,
            "requested_at": now(),
            "requested_epoch": epoch(),
            "host": socket.gethostname(),
        })
    return len(worker_ids)

def clear_worker_id_drains(manifest: dict[str, Any], worker_ids: set[str]) -> None:
    for worker_id in worker_ids:
        worker_drain_path(manifest, worker_id).unlink(missing_ok=True)

def run_host_utilization(workers_path: Path, host: str) -> str | None:
    """The utilization a run uses for a host, or None if the host is not in it."""
    records = worker_records_from_payload(read_json(workers_path), label=str(workers_path), allow_empty=True)
    for record in records:
        if worker_host(record) == host:
            return str(record.get("utilization") or DEFAULT_UTILIZATION)
    return None

def run_may_add_host(run_name: str, manifest_path: Path, host: str) -> bool:
    """Whether a lifted limit may give ``host`` to ``run_name``.

    A run that takes its hosts (a GPU training) stays on the hosts it was
    started on, its own limits: its data and checkpoints are there.
    """
    from .holds import run_held_hosts

    try:
        manifest = read_json(manifest_path)
    except (OSError, json.JSONDecodeError):
        return True
    return not manifest_takes_hosts(manifest) or host in run_held_hosts(run_name)

def apply_hold_to_active_run(host: str, *, force: bool, lease_seconds: int, label: str, add_missing: bool,
                             run_name: str | None = None) -> int:
    """Re-resolve a host in the active runs so a new or released hold takes effect.

    Without ``run_name`` every active run follows the hold.
    """
    if run_name is None:
        run_names = active_local_run_names(lease_seconds=lease_seconds)
        if not run_names:
            print(f"{label}: no active run; applies to the next run")
            return 0
        returncode = 0
        for name in run_names:
            returncode = max(returncode, apply_hold_to_active_run(
                host, force=force, lease_seconds=lease_seconds, label=label, add_missing=add_missing, run_name=name,
            ))
        return returncode
    _, manifest_path, workers_path = materialized_run_paths(run_dir_for_name(run_name), label=run_name)
    utilization = run_host_utilization(workers_path, host)
    if utilization is None and host in run_excluded_hosts(manifest_path.parent):
        # Never added back; a host in the run still follows its limits.
        print(f"{label}: {host} is excluded from {run_name} (--exclude-workers)")
        return 0
    if utilization is None and not add_missing:
        print(f"{label}: {host} is not in {run_name}")
        return 0
    if utilization is None and not run_may_add_host(run_name, manifest_path, host):
        print(f"{label}: {host} is not one of {run_name}'s hosts")
        return 0
    if utilization is None:
        # A hold at 0 removed the host from the run, or the run started
        # during the hold: give it back if it is one of the pool's hosts.
        pool = {worker_host(record): record for record in load_workers(default_workers_path())}
        if host not in pool:
            print(f"{label}: {host} is not in {run_name}")
            return 0
        utilization = DEFAULT_UTILIZATION
        try:
            takes = manifest_takes_hosts(read_json(manifest_path))
        except (OSError, SystemExit, ValueError):
            takes = False
        if not takes and not reserve_fleet_host(
            run_name, {**pool[host], "utilization": utilization}, lease_seconds=lease_seconds,
        ):
            print(f"{label}: another run plays on {host}; {run_name} adds it when it is free", flush=True)
            return 0
    command = [
        sys.executable, str(script_path()), "worker", "set", f"{host}:{utilization}", run_name, "--no-notify",
    ]
    if force:
        command.append("--force")
    returncode = subprocess.run(command, stdin=subprocess.DEVNULL, check=False).returncode
    if returncode != 0:
        # The limit itself is stored; only joining the run failed (often setup on the host).
        print(f"{label}: the limit is set; {host} could not join {run_name} (reason above)", flush=True)
    return returncode

def forward_to_coordinator(command: list[str]) -> int | None:
    coordinator_runs = configured_coordinator_runs()
    if not coordinator_runs:
        return None
    result = run_coordinator_command(coordinator_runs, command)
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    return result.returncode

class LimitFollower:
    """Gives a live run the hosts whose limit ended or was raised.

    Whoever ends a limit (a command, its lease, another run) may fail to add
    the host: it can still be building the engine it missed while paused.  So
    the run's monitor compares the limits with those it last saw and tries
    until the host has joined.
    """

    GRACE_SECONDS = 30.0  # the command that released the host adds it itself
    RETRY_SECONDS = 120.0
    MAX_ATTEMPTS = 15

    def __init__(self, run_name: str, *, lease_seconds: int) -> None:
        self.run_name = run_name
        self.lease_seconds = lease_seconds
        self.path = run_dir_for_name(run_name) / "followed-limits.json"
        self.seen = self._load()
        self.due: dict[str, float] = {}
        self.attempts: dict[str, int] = {}

    def _load(self) -> dict[str, str]:
        """Limits a previous monitor of this run saw, so a restart misses no release."""
        try:
            limits = read_json(self.path).get("limits")
        except (AttributeError, OSError, SystemExit, ValueError):
            return {}
        return {str(host): str(limit) for host, limit in limits.items()} if isinstance(limits, dict) else {}

    def _settle(self, host: str, limit: str | None) -> None:
        self.due.pop(host, None)
        self.attempts.pop(host, None)
        if limit is None:
            self.seen.pop(host, None)
        else:
            self.seen[host] = limit

    def follow(self, *, can_launch: bool, now: float | None = None) -> None:
        from .holds import resolving_for_run

        # A run that took its hosts keeps them while its monitor lives; its
        # own holds are not limits for it to follow.
        renew_run_hosts(self.run_name)
        with resolving_for_run(self.run_name):
            self._follow(can_launch=can_launch, now=now)

    def _follow(self, *, can_launch: bool, now: float | None = None) -> None:
        from .catch_up import start_due
        from .holds import active_holds, expire_holds, limit_rank

        now = time.time() if now is None else now
        expired = set(expire_holds())
        start_due()
        current = {host: str(hold["limit"]) for host, hold in active_holds().items()}
        before = dict(self.seen)
        for host in sorted({*self.seen, *current, *expired}):
            limit = current.get(host)
            old = self.seen.get(host)
            if old is None and host not in expired:
                self._settle(host, limit)
                continue
            if limit is not None and old is not None and limit_rank(limit) <= limit_rank(old):
                self._settle(host, limit)
                continue
            if host not in self.due:
                if old is None:
                    self.seen[host] = "0"  # expired before this monitor saw it
                self.due[host] = now if host in expired else now + self.GRACE_SECONDS
            if not can_launch or now < self.due[host]:
                continue
            what = "has no limit any more" if limit is None else f"may use {limit}"
            print(f"wait: {host} {what}; adding it to {self.run_name}", flush=True)
            if apply_hold_to_active_run(host, force=False, lease_seconds=self.lease_seconds, label="wait",
                                        add_missing=True, run_name=self.run_name) == 0:
                self._settle(host, limit)
                continue
            self.attempts[host] = self.attempts.get(host, 0) + 1
            if self.attempts[host] >= self.MAX_ATTEMPTS:
                print(f"wait: {host} could not join after {self.attempts[host]} attempts; giving up", flush=True)
                self._settle(host, limit)
                continue
            self.due[host] = now + self.RETRY_SECONDS
        if self.seen != before:
            write_json(self.path, {"limits": self.seen})

def set_host_limit(args: argparse.Namespace) -> int:
    """``worker set host:N`` without a run: the host's limit for every run.

    Stored as a hold on the coordinator; ``host:max`` (100%) clears it.
    """
    from .catch_up import start_due
    from .holds import (
        active_holds, clear_hold, describe_hold, expire_holds, limit_is_pause, owner_for, parse_duration, set_hold,
    )

    host, _, utilization = parse_inline_worker_spec(str(args.worker))
    if utilization is None:
        raise SystemExit(f"{args.worker}: worker set requires a utilization (N%, a thread count, or max)")
    reason = getattr(args, "reason", None)
    soft = bool(getattr(args, "soft", False))
    if bool(getattr(args, "own", False)) and not reason:
        raise SystemExit("worker set --own needs --reason")
    if soft and not reason:
        raise SystemExit("worker set --soft needs --reason")
    expire_holds()
    if utilization == DEFAULT_UTILIZATION:
        # --reason R releases only R's hold; plain max releases all but runs'
        # holds (--force: those too), as the lichess bot's restore expects.
        if reason:
            cleared = clear_hold(host, owner_for(reason))
        else:
            cleared = clear_hold(host, include_runs=bool(getattr(args, "force", False)))
        remaining = active_holds().get(host)
        if remaining is not None:
            print(f"worker set: {describe_hold(host, remaining)} still applies", flush=True)
        else:
            print(f"worker set: {host} full capacity" + ("" if cleared else " (no limit was set)"), flush=True)
        start_due()
        return apply_hold_to_active_run(host, force=False, lease_seconds=args.lease_seconds,
                                        label="worker set", add_missing=True)
    seconds = parse_duration(args.duration) if getattr(args, "duration", None) else None
    before = active_holds().get(host)
    hold = set_hold(host, utilization, reason=reason, seconds=seconds,
                    by=getattr(args, "by", None), soft=soft)
    after = active_holds().get(host)
    print(f"worker set: {describe_hold(host, hold)}", flush=True)
    if after is not None and after.get("owner") != hold["owner"]:
        print(f"worker set: {describe_hold(host, after)} applies", flush=True)
    start_due()
    # A limit that sets a soft pause aside raises the host: give it back to the run.
    raised = before is not None and limit_is_pause(before.get("limit")) and (
        after is None or not limit_is_pause(after.get("limit")))
    return apply_hold_to_active_run(host, force=bool(getattr(args, "force", False)), lease_seconds=args.lease_seconds,
                                    label="worker set", add_missing=raised)

def cmd_worker_set(args: argparse.Namespace) -> int:
    entries = [entry.strip() for entry in str(args.worker).split(",")]
    if len(entries) > 1:
        # host1:0,host2:0 sets each host in turn, like forge update's list.
        if not all(entries):
            raise SystemExit(f"{args.worker}: empty entry in worker list")
        failed = 0
        for entry in entries:
            failed |= cmd_worker_set(argparse.Namespace(**{**vars(args), "worker": entry}))
        return failed
    coordinator_runs = configured_coordinator_runs()
    if coordinator_runs and status_can_delegate(args.run):
        return run_worker_control_on_coordinator("set", args, coordinator_runs)
    from .cloud import cloud_log_path, cloud_pool_name, cloud_pools, parse_cloud_entry, spawn_scale

    pools = cloud_pools()
    cloud_request = parse_cloud_entry(str(args.worker), pools)
    if cloud_request is None and (pool := cloud_pool_name(str(args.worker), pools)):
        # Never fall through to a host limit for a pool (it is not a host).
        raise SystemExit(f"worker set: {args.worker}: give {pool}:CORES, {pool}:0 or {pool}:max")
    if cloud_request is not None:
        from .holds import parse_duration

        pool_name, cores = cloud_request
        lifetime = parse_duration(args.duration) if getattr(args, "duration", None) else None
        for run_name, _manifest_path, _workers_path in cloud_run_paths(args.run, lease_seconds=args.lease_seconds):
            spawn_scale(pool_name, cores, run_name, lifetime)
            print(f"worker set: {run_name} {pool_name}:{'max' if cores is None else cores} "
                  + (f"for {args.duration} " if lifetime is not None else "")
                  + f"scaling in the background (log: {cloud_log_path(run_name)})")
        return 0
    if args.run is None:
        return set_host_limit(args)
    targets = worker_run_paths(args.run, lease_seconds=args.lease_seconds)
    failed = 0
    for run_name, manifest_path, workers_path in targets:
        force = bool(getattr(args, "force", False))
        manifest = load_manifest(manifest_path)
        from .holds import resolving_for_run

        with resolving_for_run(run_name):
            set_worker = resolve_worker_set_record(
                worker_set_record_from_arg(str(args.worker), inline_defaults_path=workers_path),
                manifest,
                allow_oversubscribe=force,
            )
        host = worker_host(set_worker)
        desired_slots = worker_record_slots(set_worker)
        if desired_slots > 0 and host in run_excluded_hosts(manifest_path.parent):
            # Naming the run and the host is a deliberate choice: it ends the exclusion.
            unexclude_host(manifest_path.parent, host)
            print(f"worker set: {run_name} {host} is no longer excluded")
        current_payload = read_json(workers_path)
        current_slots = worker_slots_for_host(current_payload, host)
        next_payload = set_worker_payload_slots(current_payload, set_worker)
        delta = desired_slots - current_slots
        clear_worker_id_drains(manifest, desired_worker_process_ids(host, desired_slots))
        pending_tasks = run_pending_task_count(manifest, lease_seconds=int(args.lease_seconds))
        active_worker_ids = run_active_worker_process_ids(
            manifest,
            host,
            pending=pending_tasks,
        )
        active_slots = len(active_worker_ids)
        if str(manifest.get("kind") or "") == "spsa" and desired_slots > 0:
            from .spsa import grow_spsa_shards

            # An SPSA run starts with one shard per slot: more slots need more.
            alive = active_worker_ids or run_active_worker_process_ids(manifest, host, pending=1)
            added = grow_spsa_shards(
                manifest_path, len(missing_worker_process_ids(host, desired_slots, alive)),
                lease_seconds=int(args.lease_seconds),
            )
            if added:
                print(f"worker set: {run_name} shards +{added} for {host}")
                manifest = load_manifest(manifest_path)
                pending_tasks = run_pending_task_count(manifest, lease_seconds=int(args.lease_seconds))
        missing_worker_ids = (
            missing_worker_process_ids(host, desired_slots, active_worker_ids)
            if pending_tasks else set()
        )

        if missing_worker_ids:
            launch_worker = set_worker_record_slots(set_worker, desired_slots)
            launch_payload = workers_payload_from_records([launch_worker])
            launch_workers = worker_inline_arg_for_slots(set_worker, desired_slots)
            clear_worker_drains(manifest, [host], run_name=run_name, label="worker set")
            resume_args = argparse.Namespace(
                manifest=str(manifest_path),
                workers=launch_workers,
                worker_defaults=str(workers_path),
                worker_snapshot_payload=None,
                preserve_workers_snapshot=True,
                worker_snapshot_commit_payload=next_payload,
                launch_workers_payload=launch_payload,
                launch_worker_ids=sorted(missing_worker_ids, key=worker_id_sort_key),
                reuse_worker_setup=bool(active_worker_ids),
                launch_only=True,
                jobs=args.jobs,
                run=run_name,
                resume=False,
                attach_existing=True,
                replace=False,
                retry_failed=False,
                task_attempts=getattr(args, "task_attempts", 2),
                coordinator_host=args.coordinator_host,
                remote_timeout_seconds=args.remote_timeout_seconds,
                wait=args.wait,
                lease_seconds=args.lease_seconds,
                interval_seconds=args.interval_seconds,
                timeout_seconds=args.timeout_seconds,
                fail_on_fail=args.fail_on_fail,
                verify=args.verify,
                merge=args.merge,
                merge_force=args.merge_force,
                newline_between=args.newline_between,
                notify_command=args.notify_command,
                no_notify=bool(getattr(args, "no_notify", False)),
                task_complete_command=getattr(args, "task_complete_command", None),
                task_complete_sync=bool(getattr(args, "task_complete_sync", False)),
                no_color=args.no_color,
                verbose=args.verbose,
                command_label="worker set",
            )
            failed += 1 if cmd_run_job(resume_args) else 0
            continue

        write_json(workers_path, next_payload)
        if delta >= 0:
            if delta > 0:
                print(f"worker set: {run_name} {host} slots={current_slots}->{desired_slots}; no pending tasks")
                continue
            print(f"worker set: {run_name} {host} slots={desired_slots} unchanged")
            continue

        release_count = max(0, active_slots - desired_slots)
        if desired_slots <= 0:
            drain_dir(manifest).mkdir(parents=True, exist_ok=True)
            write_json(worker_drain_path(manifest, host), {
                "schema": SCHEMA,
                "run": run_name,
                "worker": host,
                "requested_at": now(),
                "requested_epoch": epoch(),
                "host": socket.gethostname(),
            })
        # Lowering a host's share drains its highest-numbered worker
        # processes: they finish their current task, stop claiming, and exit.
        # --force keeps the old behaviour of killing them immediately.
        excess_worker_ids = []
        if release_count > 0:
            rows = worker_process_status_rows(manifest, pending=pending_tasks)
            host_worker_ids = sorted(
                {
                    str(row["worker_id"])
                    for row in rows
                    if str(row.get("worker") or "") == host
                    and str(row.get("state") or "") != "stale"
                },
                key=worker_id_sort_key,
                reverse=True,
            )
            excess_worker_ids = host_worker_ids[:release_count]
        message = f"worker set: {run_name} {host} slots={current_slots}->{desired_slots}"
        if force:
            killed = kill_worker_id_processes(set_worker, run_name, excess_worker_ids)
            released = release_worker_id_claims(
                manifest,
                worker_ids=set(excess_worker_ids),
                lease_seconds=args.lease_seconds,
            )
            if released:
                message += f" released={len(released)}"
            if killed:
                message += f" killed={killed}"
        else:
            drained = drain_worker_ids(manifest, excess_worker_ids, run_name=run_name)
            if drained:
                message += f" draining={drained}"
        print(message)
    return 1 if failed else 0

def cmd_resume(args: argparse.Namespace) -> int:
    coordinator_runs = configured_coordinator_runs()
    if coordinator_runs and status_can_delegate(args.run):
        return run_control_on_coordinator("resume", args, coordinator_runs)
    if bool(getattr(args, "interrupted", False)):
        if args.run:
            raise SystemExit("resume --interrupted takes no run name")
        targets = interrupted_run_paths(lease_seconds=args.lease_seconds)
        if not targets:
            print("resume: no interrupted runs")
            return 0
        for run_name, manifest_path, _workers_path in targets:
            # Its pipeline (./nnue train) died with the reboot and will not
            # record the result: the completion notice says so.
            write_json(state_dir(load_manifest(manifest_path)) / AUTO_RESUMED_NAME, {
                "schema": SCHEMA,
                "run": run_name,
                "resumed_at": now(),
                "resumed_epoch": epoch(),
                "host": socket.gethostname(),
            })
            print(f"resume: {run_name} was interrupted; resuming")
    else:
        targets = resume_run_paths(args.run, lease_seconds=args.lease_seconds)
    failed = 0
    for run_name, manifest_path, workers_path in targets:
        manifest = load_manifest(manifest_path)
        # Claims whose lease expired belong to workers that died (a reboot or
        # a crash); counting them as active left such a run stuck forever.
        silence = int(args.lease_seconds)
        if bool(getattr(args, "interrupted", False)):
            silence = min(silence, INTERRUPTED_SILENT_CLAIM_SECONDS)
        released = release_stale_claims(manifest, lease_seconds=silence)
        if released:
            print(f"resume: {run_name} released {len(released)} expired claim(s)")
        active_count = run_active_task_count(manifest, lease_seconds=int(args.lease_seconds))
        if active_count > 0 and args.workers:
            raise SystemExit(
                f"resume: {run_name} already has {active_count} active/claimed/stale task(s); "
                "use worker set HOST:N to change capacity"
            )
        if active_count > 0:
            clear_restart_requests(manifest, run_name, label="resume")
            archived = archive_failed_tasks_for_retry(manifest, run_name)
            if archived:
                print(f"resume: {run_name} requeued={len(archived)} failed task(s)")
            else:
                print(f"resume: {run_name} already active ({active_count} task(s)); no workers launched")
            continue
        clear_resume_markers(manifest, run_name, label="resume", clear_stop=False)
        archived = archive_failed_tasks_for_retry(manifest, run_name)
        if archived:
            print(f"resume: {run_name} requeued={len(archived)} failed task(s)")
        resume_args = argparse.Namespace(
            manifest=str(manifest_path),
            workers=str(args.workers) if args.workers else str(workers_path),
            jobs=args.jobs,
            run=run_name,
            resume=True,
            replace=False,
            retry_failed=True,
            task_attempts=getattr(args, "task_attempts", 2),
            coordinator_host=args.coordinator_host,
            remote_timeout_seconds=args.remote_timeout_seconds,
            wait=args.wait,
            lease_seconds=args.lease_seconds,
            interval_seconds=args.interval_seconds,
            timeout_seconds=args.timeout_seconds,
            fail_on_fail=args.fail_on_fail,
            verify=args.verify,
            merge=args.merge,
            merge_force=args.merge_force,
            newline_between=args.newline_between,
            notify_command=args.notify_command,
            task_complete_command=getattr(args, "task_complete_command", None),
            task_complete_sync=bool(getattr(args, "task_complete_sync", False)),
            no_color=args.no_color,
            verbose=args.verbose,
            command_label="resume",
        )
        failed += 1 if cmd_run_job(resume_args) else 0
    return 1 if failed else 0


def cmd_extend(args: argparse.Namespace) -> int:
    from .templates import expand_template, load_template

    coordinator_runs = configured_coordinator_runs()
    if coordinator_runs and status_can_delegate(args.run):
        return run_control_on_coordinator("extend", args, coordinator_runs)
    run_name, manifest_path, _workers_path = materialized_run_paths(
        run_dir_from_arg(args.run),
        label=str(args.run),
    )
    manifest = load_manifest(manifest_path)
    metadata = manifest_metadata(manifest)
    if str(metadata.get("kind") or manifest.get("kind") or "").lower() != "sprt":
        raise SystemExit("extend: only SPRT runs can be extended")
    if int(args.games) <= 0:
        raise SystemExit("extend: --games must be positive")
    if run_active_task_count(manifest, lease_seconds=int(args.lease_seconds)) > 0:
        raise SystemExit(f"extend: {run_name} still has active tasks")
    current = status_summary(manifest, lease_seconds=int(args.lease_seconds))
    if sprt_aggregate_decision(current) is not None:
        raise SystemExit(f"extend: {run_name} already reached an SPRT bound")

    template_record = manifest.get("template")
    if not isinstance(template_record, dict):
        raise SystemExit("extend: run has no template metadata")
    template_path_value = template_record.get("path")
    parameters = template_record.get("parameters")
    if not isinstance(template_path_value, str) or not isinstance(parameters, dict):
        raise SystemExit("extend: run has incomplete template metadata")
    template_path_ = expand_path(template_path_value)
    template = load_template(template_path_)
    extra_games = int(args.games)
    if extra_games % 2:
        extra_games += 1
    chunking = template.get("chunking")
    initial_units = (
        max(1, int(chunking.get("initial_units", 1)))
        if isinstance(chunking, dict)
        else 1
    )
    old_games = int(parameters.get("games") or 0)
    old_tasks = list(manifest.get("tasks") or [])
    extension_params = {
        **parameters,
        "games": extra_games,
        "shards": max(1, math.ceil(extra_games / initial_units)),
        "game_start": old_games,
    }
    extension = expand_template("sprt", template_path_, template, extension_params)
    existing_ids = {str(task.get("id")) for task in old_tasks}
    next_index = max(
        (int(task.get("index", -1)) for task in old_tasks),
        default=-1,
    ) + 1
    for offset, task in enumerate(extension["tasks"]):
        old_id = str(task["id"])
        index = next_index + offset
        width = max(4, len(str(index)))
        new_id = f"sprt_{index:0{width}d}"
        if new_id in existing_ids:
            raise SystemExit(f"extend: duplicate task id {new_id}")
        task["id"] = new_id
        task["index"] = index
        task["command"] = str(task["command"]).replace(old_id, new_id)
        task["outputs"] = [
            str(output).replace(old_id, new_id)
            for output in task.get("outputs") or []
        ]
        old_tasks.append(task)
        existing_ids.add(new_id)
    manifest["tasks"] = old_tasks
    template_record["parameters"] = {
        **parameters,
        "games": old_games + extra_games,
        "shards": len(old_tasks),
    }
    for path in (
        stop_request_path(manifest),
        launch_request_path(manifest),
        queue_request_path(manifest),
        run_summary_path(manifest_path),
    ):
        path.unlink(missing_ok=True)
    write_json(manifest_path, manifest)
    print(
        f"extend: {run_name} added={extra_games} total={old_games + extra_games} "
        f"tasks={len(extension['tasks'])}",
        flush=True,
    )
    return cmd_resume(args)

def cmd_worker_del(args: argparse.Namespace) -> int:
    coordinator_runs = configured_coordinator_runs()
    if coordinator_runs and status_can_delegate(args.run):
        return run_worker_control_on_coordinator("del", args, coordinator_runs)
    worker, _profile, _slots = parse_inline_worker_spec(str(args.worker))
    targets = worker_run_paths(args.run, lease_seconds=args.lease_seconds)
    for run_name, manifest_path, workers_path in targets:
        manifest = load_manifest(manifest_path)
        drain_dir(manifest).mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": SCHEMA,
            "run": run_name,
            "worker": worker,
            "requested_at": now(),
            "requested_epoch": epoch(),
            "host": socket.gethostname(),
        }
        write_json(worker_drain_path(manifest, worker), payload)
        released: list[str] = []
        if not bool(getattr(args, "keep_claims", False)):
            released = release_worker_claims(
                manifest,
                worker=worker,
                count=0,
                lease_seconds=args.lease_seconds,
            )
        next_payload, removed = remove_worker_from_payload(read_json(workers_path), worker)
        if removed:
            write_json(workers_path, next_payload)
        print(f"worker del: {run_name} {worker} released={len(released)}")
    return 0
