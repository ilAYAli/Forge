from __future__ import annotations

import base64
import fcntl
import random
import tempfile
from contextlib import contextmanager

from .core import *
from .manifest import *
from .config import default_task_complete_command
from .sprt_games import task_game_files
from .capacity import (
    OOM_SCORE_ADJ_NEW,
    OOM_SCORE_ADJ_STEP_SECONDS,
    manifest_task_resources,
    memory_gate_shortfall,
    cpu_gate_acquire,
    cpu_gate_release,
    oom_score_adj_for_age,
    set_process_group_oom_score_adj,
    task_preexec,
)


@contextmanager
def adaptive_claim_lock(manifest_path: Path) -> Any:
    lock_path = manifest_path.parent / ".adaptive-claim.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

ADAPTIVE_RECHUNK_MIN_INTERVAL_SECONDS = 15.0

def adaptive_rechunk_marker_path(manifest: dict[str, Any], worker: str) -> Path:
    digest = hashlib.sha256(worker.encode("utf-8")).hexdigest()[:16]
    return state_dir(manifest) / "adaptive-rechunk" / f"{digest}.json"

def adaptive_rechunk_due(
    manifest: dict[str, Any],
    worker: str,
    *,
    interval_seconds: float = ADAPTIVE_RECHUNK_MIN_INTERVAL_SECONDS,
) -> bool:
    marker = adaptive_rechunk_marker_path(manifest, worker)
    try:
        return epoch() - marker.stat().st_mtime >= interval_seconds
    except OSError:
        return True

def mark_adaptive_rechunk(manifest: dict[str, Any], worker: str) -> None:
    marker = adaptive_rechunk_marker_path(manifest, worker)
    marker.parent.mkdir(parents=True, exist_ok=True)
    write_json(marker, {
        "schema": SCHEMA,
        "worker": worker,
        "checked_at": now(),
        "checked_epoch": epoch(),
    })


def task_done_path(manifest: dict[str, Any], task: dict[str, Any]) -> Path:
    return state_dir(manifest) / f"{task['id']}.done.json"

def task_fail_path(manifest: dict[str, Any], task: dict[str, Any]) -> Path:
    return state_dir(manifest) / f"{task['id']}.fail.json"

def task_running_path(manifest: dict[str, Any], task: dict[str, Any]) -> Path:
    return state_dir(manifest) / f"{task['id']}.running.json"

def task_claim_dir(manifest: dict[str, Any], task: dict[str, Any]) -> Path:
    return claim_dir(manifest) / f"{task['id']}.claim"

def task_claim_path(manifest: dict[str, Any], task: dict[str, Any]) -> Path:
    return task_claim_dir(manifest, task) / "claim.json"

def task_heartbeat_path(manifest: dict[str, Any], task: dict[str, Any]) -> Path:
    return task_claim_dir(manifest, task) / "heartbeat.json"

def task_cancel_path(manifest: dict[str, Any], task: dict[str, Any]) -> Path:
    return state_dir(manifest) / f"{task['id']}.cancel.json"

def task_stale_lock_dir(manifest: dict[str, Any], task: dict[str, Any]) -> Path:
    return claim_dir(manifest) / f".{task['id']}.stale.lock"

def task_log_path(manifest: dict[str, Any], task: dict[str, Any]) -> Path:
    return log_dir(manifest) / f"{task['id']}.log"

_STATE_DIAGNOSTICS: dict[str, str] = {}

def clear_state_diagnostics() -> None:
    _STATE_DIAGNOSTICS.clear()

def state_diagnostics() -> list[str]:
    return list(_STATE_DIAGNOSTICS.values())

def record_state_diagnostic(path: Path, detail: str) -> None:
    _STATE_DIAGNOSTICS[str(path)] = f"{path}: {detail}"

def read_state_json(path: Path, *, missing_ok: bool = True) -> dict[str, Any] | None:
    try:
        return read_json(path)
    except OSError as exc:
        if not missing_ok:
            record_state_diagnostic(path, f"state JSON unreadable: {exc}")
        return None
    except SystemExit as exc:
        record_state_diagnostic(path, f"state JSON invalid: {exc}")
        return None

def path_epoch(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0

def marker_is_stale(path: Path, *, lease_seconds: int) -> bool:
    if lease_seconds <= 0:
        return False
    marker_epoch = path_epoch(path)
    return bool(marker_epoch and epoch() - marker_epoch > lease_seconds)

def stop_request_path(manifest: dict[str, Any]) -> Path:
    return state_dir(manifest) / "stop.json"

def stop_requested(manifest: dict[str, Any]) -> bool:
    return stop_request_path(manifest).exists()

def queue_request_path(manifest: dict[str, Any]) -> Path:
    return state_dir(manifest) / "queue.json"

def queue_requested(manifest: dict[str, Any]) -> bool:
    return queue_request_path(manifest).exists()

def launch_request_path(manifest: dict[str, Any]) -> Path:
    return state_dir(manifest) / "launch.json"

def drain_dir(manifest: dict[str, Any]) -> Path:
    return state_dir(manifest) / "drain"

def worker_drain_path(manifest: dict[str, Any], worker: str) -> Path:
    digest = hashlib.sha256(worker.encode("utf-8")).hexdigest()[:16]
    return drain_dir(manifest) / f"{digest}.json"

def worker_drained(manifest: dict[str, Any], worker: str) -> bool:
    return worker_drain_path(manifest, worker).exists()

def worker_process_dir(manifest: dict[str, Any]) -> Path:
    return state_dir(manifest) / "worker-processes"

def worker_process_path(manifest: dict[str, Any], worker_id: str) -> Path:
    digest = hashlib.sha256(worker_id.encode("utf-8")).hexdigest()[:16]
    return worker_process_dir(manifest) / f"{digest}.json"

def task_pins_to_host(manifest: dict[str, Any]) -> bool:
    """Whether a task stays on the host that first ran it: a GPU training keeps its checkpoints there."""
    if str(manifest.get("kind") or "") != "train":
        return False
    try:
        return bool(manifest_task_resources(manifest).get("gpu"))
    except SystemExit:
        return False

def task_pin_path(manifest: dict[str, Any], task: dict[str, Any]) -> Path:
    return state_dir(manifest) / "pins" / f"{task['id']}.json"

def task_pinned_host(manifest: dict[str, Any], task: dict[str, Any]) -> str | None:
    payload = read_state_json(task_pin_path(manifest, task))
    host = str(payload.get("host") or "").strip() if isinstance(payload, dict) else ""
    return host or None

def pin_task_host(manifest: dict[str, Any], task: dict[str, Any], host: str) -> None:
    """Record the host a pinned task runs on; the first host stays (remove the file to move it)."""
    if not task_pins_to_host(manifest) or task_pinned_host(manifest, task):
        return
    path = task_pin_path(manifest, task)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": SCHEMA, "task": task["id"], "host": host, "pinned_at": now()}
    try:
        with open(path, "x", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.write("\n")
    except FileExistsError:
        pass

def task_pinned_elsewhere(manifest: dict[str, Any], task: dict[str, Any], worker: str) -> bool:
    if not task_pins_to_host(manifest):
        return False
    host = task_pinned_host(manifest, task)
    return host is not None and host != worker

def update_worker_process_heartbeat(
    manifest: dict[str, Any],
    *,
    worker: str,
    worker_id: str,
    process_state: str,
    wait: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = worker_process_path(manifest, worker_id)
    previous = read_state_json(path)
    timestamp = now()
    timestamp_epoch = epoch()
    same_state = isinstance(previous, dict) and previous.get("state") == process_state
    payload = {
        "schema": SCHEMA,
        "worker": worker,
        "worker_id": worker_id,
        "state": process_state,
        "state_since": previous.get("state_since") if same_state else timestamp,
        "state_since_epoch": previous.get("state_since_epoch") if same_state else timestamp_epoch,
        "heartbeat_at": timestamp,
        "heartbeat_epoch": timestamp_epoch,
    }
    if wait:
        # Why an idle process does not claim (the host's CPU or memory gate).
        payload["wait"] = wait
    worker_process_dir(manifest).mkdir(parents=True, exist_ok=True)
    write_json(path, payload)
    return payload

def task_outputs(
    task: dict[str, Any],
    manifest: dict[str, Any] | None = None,
) -> list[Path]:
    outputs = task.get("outputs", [])
    if not isinstance(outputs, list):
        raise SystemExit(f"{task['id']}: outputs must be a list")
    if manifest is None:
        return [expand_path(str(path)) for path in outputs]
    values = task_template_values(manifest, task)
    resolved = []
    for path in outputs:
        value = str(path)
        try:
            value = value.format(**values)
        except KeyError:
            # Unmaterialized example/template manifests may intentionally omit
            # runtime variables. Real runs provide them before execution.
            pass
        resolved.append(expand_path(value))
    return resolved

def task_resume_config(task: dict[str, Any]) -> dict[str, Any]:
    config = task.get("resume")
    return config if isinstance(config, dict) else {}

def task_resume_strategy(task: dict[str, Any]) -> str:
    return str(task_resume_config(task).get("strategy") or "").strip()

def task_preserves_partial_outputs(task: dict[str, Any]) -> bool:
    return task_resume_strategy(task) == "split-progress"

CHECKPOINT_SUFFIXES = (".partial", ".partial.json")

def task_checkpoint_paths(task: dict[str, Any], manifest: dict[str, Any] | None = None) -> list[Path]:
    """Checkpoint files of a ``resume.strategy == "checkpoint"`` task.

    The task's tool streams each output into ``<output>.partial`` and records
    its progress in ``<output>.partial.json``; Forge moves both between hosts
    so a failed (for example OOM-killed) task resumes wherever it is retried.
    """
    paths: list[Path] = []
    if task_resume_strategy(task) == "checkpoint":
        paths.extend(
            output.with_name(output.name + suffix)
            for output in task_outputs(task, manifest)
            for suffix in CHECKPOINT_SUFFIXES
        )
    # Tools with their own resume state (for example sprt's <name>.resume.json)
    # list it explicitly; paths are resolved like outputs.
    extra = task_resume_config(task).get("checkpoint_files")
    if isinstance(extra, list) and extra:
        paths.extend(task_outputs({"id": task["id"], "outputs": [str(item) for item in extra]}, manifest_for_task(task, manifest)))
    return paths

def manifest_for_task(task: dict[str, Any], manifest: dict[str, Any] | None) -> dict[str, Any] | None:
    """Resolve per-task template values (for example {task_name}) like outputs do."""
    if manifest is None:
        return None
    return {**manifest, "tasks": manifest.get("tasks") or [task]}

def task_checkpoint_pairs(
    local_task: dict[str, Any],
    local_manifest: dict[str, Any],
    coordinator_task: dict[str, Any],
    coordinator_manifest: dict[str, Any],
) -> list[tuple[Path, Path]]:
    return list(zip(
        task_checkpoint_paths(local_task, local_manifest),
        task_checkpoint_paths(coordinator_task, coordinator_manifest),
    ))

def fetch_task_checkpoint(coordinator: str, pairs: list[tuple[Path, Path]]) -> int:
    """Copy a task's checkpoint files from the coordinator; returns files fetched."""
    if not pairs:
        return 0
    host, _ = parse_coordinator(coordinator)
    if not host:
        fetched = 0
        for local, remote in pairs:
            if remote.is_file() and local.resolve() != remote.resolve():
                local.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(remote, local)
                fetched += 1
            elif remote.is_file():
                fetched += 1
        return fetched
    result = run_coordinator_cli(coordinator, ["coordinator-files", "exists", *(str(remote) for _, remote in pairs)])
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"failed to list checkpoint files on {host}")
    present = set(result.stdout.splitlines())
    fetched = 0
    for local, remote in pairs:
        if str(remote) not in present:
            continue
        local.parent.mkdir(parents=True, exist_ok=True)
        copied = run_process_command_with_retries(
            ["rsync", "-a", "-e", RSYNC_SSH, f"{host}:{remote}", str(local)],
            retries=SSH_TRANSIENT_RETRY_COUNT,
        )
        if copied.returncode != 0:
            raise RuntimeError(copied.stderr.strip() or f"rsync failed for {remote}")
        fetched += 1
    return fetched

def task_preempted(manifest: dict[str, Any], task: dict[str, Any]) -> bool:
    path = task_fail_path(manifest, task)
    try:
        payload = read_json(path) if path.exists() else {}
    except (OSError, ValueError, SystemExit):
        return False
    return bool(isinstance(payload, dict) and payload.get("preempted"))

def return_preempted_task(
    *,
    coordinator: str,
    local_manifest: dict[str, Any],
    local_task: dict[str, Any],
    coordinator_manifest: dict[str, Any],
    coordinator_task: dict[str, Any],
) -> None:
    """Hand a preempted task back: keep its checkpoint, record no failure.

    The caller's ``finally`` releases the claim, so the task is pending again.
    """
    pairs = task_checkpoint_pairs(local_task, local_manifest, coordinator_task, coordinator_manifest)
    transfers = [(local, remote) for local, remote in pairs if local.is_file()]
    if transfers:
        sync_files_to_coordinator(coordinator, transfers)
    task_fail_path(local_manifest, local_task).unlink(missing_ok=True)

def remove_coordinator_files(coordinator: str, paths: list[Path]) -> None:
    if not paths:
        return
    host, _ = parse_coordinator(coordinator)
    if not host:
        for path in paths:
            path.unlink(missing_ok=True)
        return
    run_coordinator_cli(coordinator, ["coordinator-files", "rm", *(str(path) for path in paths)])

def format_command(manifest: dict[str, Any], task: dict[str, Any]) -> str:
    outputs = task_outputs(task, manifest)
    values = task_template_values(manifest, task)
    values["output"] = str(outputs[0]) if outputs else ""
    command = str(task.get("command") or "")
    if not command:
        raise SystemExit(f"{task['id']}: missing command")
    if manifest.get("kind") == "distributed-train":
        command = (
            'export PYTHON="${{PYTHON:-$HOME/.cache/forge/venvs/bullet-numpy/bin/python}}"; '
            + command
        )
    # Commands are rendered once while creating the manifest and again when a
    # worker resolves task-local paths.  Preserve shell substitutions left by
    # the first pass (for example `${ROLE_ARGS[@]}`) during the latter.
    command = command.replace("${ROLE_ARGS[@]}", "${{ROLE_ARGS[@]}}")
    return command.format(**values)

def task_complete(manifest: dict[str, Any], task: dict[str, Any]) -> bool:
    done = task_done_path(manifest, task)
    if not done.exists():
        return False
    payload = read_state_json(done)
    if isinstance(payload, dict) and payload.get("soft_cancel"):
        return True
    return all(path.exists() for path in task_outputs(task, manifest))

def task_cancel_payload(manifest: dict[str, Any], task: dict[str, Any]) -> dict[str, Any] | None:
    payload = read_state_json(task_cancel_path(manifest, task))
    return payload if isinstance(payload, dict) else None

def task_attempt_from_payload(payload: dict[str, Any] | None) -> int:
    if not isinstance(payload, dict):
        return 1
    value = payload.get("attempt")
    try:
        attempt = int(value)
    except (TypeError, ValueError):
        return 1
    return max(1, attempt)

def task_failure_final(payload: dict[str, Any] | None) -> bool:
    """A failure that no worker will retry: its last allowed attempt failed.
    One recorded without max_attempts allowed no retry."""
    if not isinstance(payload, dict):
        return True
    try:
        max_attempts = int(payload.get("max_attempts") or 0)
    except (TypeError, ValueError):
        max_attempts = 0
    return max_attempts <= 1 or task_attempt_from_payload(payload) >= max_attempts

def final_failed_task_ids(manifest: dict[str, Any]) -> set[str]:
    return {
        task_id
        for task_id in task_state_marker_ids(manifest)["fail"]
        if task_failure_final(read_state_json(state_dir(manifest) / f"{task_id}.fail.json"))
    }

def task_claim_state(manifest: dict[str, Any], task: dict[str, Any], *, lease_seconds: int) -> str | None:
    claim = task_claim_dir(manifest, task)
    if not claim.exists():
        return None
    path = task_claim_path(manifest, task)
    payload = read_state_json(path, missing_ok=False)
    if payload is None:
        if marker_is_stale(claim, lease_seconds=lease_seconds):
            return "stale"
        return "claimed"
    heartbeat = task_heartbeat_path(manifest, task)
    try:
        heartbeat_epoch = float(payload.get("heartbeat_epoch") or payload.get("claimed_epoch") or 0)
    except (TypeError, ValueError):
        record_state_diagnostic(path, "claim heartbeat_epoch is not numeric")
        heartbeat_epoch = 0
    if heartbeat.exists():
        heartbeat_payload = read_state_json(heartbeat)
        if heartbeat_payload is not None:
            try:
                heartbeat_epoch = float(heartbeat_payload.get("heartbeat_epoch") or heartbeat_epoch)
            except (TypeError, ValueError):
                record_state_diagnostic(heartbeat, "heartbeat_epoch is not numeric")
        else:
            try:
                heartbeat_epoch = float(heartbeat_epoch)
            except (TypeError, ValueError):
                heartbeat_epoch = 0
    if lease_seconds > 0 and heartbeat_epoch and epoch() - heartbeat_epoch > lease_seconds:
        return "stale"
    return "claimed"

def task_running_state(manifest: dict[str, Any], task: dict[str, Any], *, lease_seconds: int) -> str | None:
    running = task_running_path(manifest, task)
    if not running.exists():
        return None
    claim_state = task_claim_state(manifest, task, lease_seconds=lease_seconds)
    if claim_state == "stale":
        return "stale"
    if claim_state == "claimed":
        return "running"
    if marker_is_stale(running, lease_seconds=lease_seconds):
        return "stale"
    return "running"

def payload_attempt(payload: dict[str, Any] | None) -> int | None:
    if not isinstance(payload, dict) or "attempt" not in payload:
        return None
    try:
        return max(1, int(payload["attempt"]))
    except (TypeError, ValueError):
        return None

def fail_supersedes_running(manifest: dict[str, Any], task: dict[str, Any]) -> bool:
    fail = task_fail_path(manifest, task)
    running = task_running_path(manifest, task)
    if not fail.exists():
        return False
    if not running.exists():
        return True

    fail_payload = read_state_json(fail)
    running_payload = read_state_json(running)
    fail_attempt = payload_attempt(fail_payload)
    running_attempt = payload_attempt(running_payload)
    if fail_attempt is not None and running_attempt is not None:
        return fail_attempt >= running_attempt
    if fail_attempt is not None and running_attempt is None:
        claim_payload = read_state_json(task_claim_path(manifest, task))
        claim_attempt = payload_attempt(claim_payload)
        if claim_attempt is not None and claim_attempt > fail_attempt:
            return False
    return path_epoch(fail) > path_epoch(running)

def task_state(manifest: dict[str, Any], task: dict[str, Any], *, lease_seconds: int = 600) -> str:
    if task_complete(manifest, task):
        return "done"
    if fail_supersedes_running(manifest, task):
        return "fail"
    running_state = task_running_state(manifest, task, lease_seconds=lease_seconds)
    if running_state:
        return running_state
    claim_state = task_claim_state(manifest, task, lease_seconds=lease_seconds)
    if claim_state:
        return claim_state
    if task_fail_path(manifest, task).exists():
        return "fail"
    return "pending"

def task_state_marker_ids(manifest: dict[str, Any]) -> dict[str, set[str]]:
    """Index task marker names with one directory scan per state directory."""
    result = {
        "done": set(),
        "fail": set(),
        "running": set(),
        "claimed": set(),
    }
    state = state_dir(manifest)
    try:
        entries = list(state.iterdir())
    except OSError:
        entries = []
    suffixes = {
        ".done.json": "done",
        ".fail.json": "fail",
        ".running.json": "running",
    }
    for entry in entries:
        name = entry.name
        for suffix, kind in suffixes.items():
            if name.endswith(suffix):
                result[kind].add(name[:-len(suffix)])
                break
    claims = claim_dir(manifest)
    try:
        claim_entries = list(claims.iterdir())
    except OSError:
        claim_entries = []
    for entry in claim_entries:
        name = entry.name
        if name.endswith(".claim") and not name.startswith("."):
            result["claimed"].add(name[:-len(".claim")])

    # A done marker is authoritative only while its declared outputs still
    # exist. Cache directory listings so thousands of completed shards sharing
    # one output directory cost one scan rather than one stat per task.
    output_names: dict[Path, set[str]] = {}
    tasks_by_id = {
        str(task.get("id") or ""): task
        for task in manifest.get("tasks") or []
        if isinstance(task, dict)
    }
    done_outputs = {
        task_id: task_outputs(tasks_by_id[task_id], manifest)
        for task_id in result["done"]
        if task_id in tasks_by_id
    }
    # A directory several outputs share is listed once; an output alone in its
    # directory (an SPRT shard's) costs one stat, not a listing.
    sharing: dict[Path, int] = {}
    for outputs in done_outputs.values():
        for output in outputs:
            sharing[output.parent] = sharing.get(output.parent, 0) + 1
    for task_id, outputs in done_outputs.items():
        missing = False
        for output in outputs:
            parent = output.parent
            if sharing[parent] < 2:
                if not output.exists():
                    missing = True
                    break
                continue
            if parent not in output_names:
                try:
                    output_names[parent] = {entry.name for entry in parent.iterdir()}
                except OSError:
                    output_names[parent] = set()
            if output.name not in output_names[parent]:
                missing = True
                break
        if not missing:
            continue
        payload = read_state_json(task_done_path(manifest, tasks_by_id[task_id]))
        if not isinstance(payload, dict) or not payload.get("soft_cancel"):
            result["done"].discard(task_id)
    return result

def task_pending_from_marker_index(
    manifest: dict[str, Any],
    task: dict[str, Any],
    markers: dict[str, set[str]],
    *,
    lease_seconds: int,
) -> bool:
    """Fast pending check, falling back to full state inspection only for live markers."""
    task_id = str(task.get("id") or "")
    if task_id in markers["done"] or task_id in markers["fail"]:
        return False
    if task_id in markers["running"] or task_id in markers["claimed"]:
        return task_state(manifest, task, lease_seconds=lease_seconds) == "pending"
    return True

class TaskSignalInterrupt(Exception):
    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum

def terminate_process_group(proc: subprocess.Popen[Any], log: Any, reason: str) -> None:
    log.write(f"{now()} terminate {reason}: pid={proc.pid}\n")
    log.flush()
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
        return
    except subprocess.TimeoutExpired:
        log.write(f"{now()} kill {reason}: pid={proc.pid}\n")
        log.flush()
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        log.write(f"{now()} process still alive after SIGKILL {reason}: pid={proc.pid}\n")
        log.flush()

def run_task(
    manifest: dict[str, Any],
    task: dict[str, Any],
    *,
    force: bool,
    attempt: int = 1,
    max_attempts: int = 0,
    cancel_event: threading.Event | None = None,
) -> int:
    if task_complete(manifest, task) and not force:
        print(f"skip {task['id']}: already complete")
        return 0

    check_requirements(manifest)
    state_dir(manifest).mkdir(parents=True, exist_ok=True)
    log_dir(manifest).mkdir(parents=True, exist_ok=True)
    for output in task_outputs(task, manifest):
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.is_dir() and not output.is_symlink():
            shutil.rmtree(output)
        else:
            output.unlink(missing_ok=True)

    task_fail_path(manifest, task).unlink(missing_ok=True)
    task_done_path(manifest, task).unlink(missing_ok=True)
    task_running_path(manifest, task).unlink(missing_ok=True)
    command = format_command(manifest, task)
    log_path = task_log_path(manifest, task)
    start = time.monotonic()
    started_at = now()
    soft_cancel: dict[str, Any] | None = None

    def current_cancel_payload() -> dict[str, Any] | None:
        payload = task_cancel_payload(manifest, task)
        if payload is not None:
            return payload
        if cancel_event is not None and cancel_event.is_set():
            return {
                "schema": SCHEMA,
                "task": task["id"],
                "reason": "soft_cancel",
                "requested_at": now(),
            }
        return None

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"{started_at} start {task['id']}: {command}\n")
        log.flush()
        resources = manifest_task_resources(manifest)
        proc = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=work_dir(manifest),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            preexec_fn=task_preexec(),
        )
        oom_adj = OOM_SCORE_ADJ_NEW
        oom_checked = time.monotonic()

        def age_oom_score() -> None:
            nonlocal oom_adj, oom_checked
            current = time.monotonic()
            if current - oom_checked < OOM_SCORE_ADJ_STEP_SECONDS:
                return
            oom_checked = current
            target = oom_score_adj_for_age(current - start)
            if target != oom_adj:
                oom_adj = target
                set_process_group_oom_score_adj(proc.pid, target)
        running = {
            "task": task["id"],
            "host": socket.gethostname(),
            "started_at": started_at,
            "command": command,
            "pid": os.getpid(),
            "child_pid": proc.pid,
            "attempt": max(1, int(attempt)),
        }
        try:
            running["child_pgid"] = os.getpgid(proc.pid)
        except OSError:
            pass
        write_json(task_running_path(manifest, task), running)

        previous_handlers: dict[int, Any] = {}
        preempted_signal: int | None = None

        def handle_task_signal(signum: int, _frame: Any) -> None:
            raise TaskSignalInterrupt(signum)

        for sig in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None)):
            if sig is None:
                continue
            previous_handlers[int(sig)] = signal.getsignal(sig)
            signal.signal(sig, handle_task_signal)

        timeout = bounded_timeout(task.get("timeout_s", manifest.get("timeout_s")))
        try:
            if cancel_event is None:
                rc = proc.wait(timeout=timeout) if timeout else proc.wait()
            else:
                deadline = time.monotonic() + timeout if timeout else None
                while True:
                    if cancel_payload := current_cancel_payload():
                        soft_cancel = cancel_payload
                        terminate_process_group(proc, log, "soft cancel")
                        rc = int(task.get("cancel_rc", 0))
                        break
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            terminate_process_group(proc, log, "timeout")
                            rc = 124
                            break
                        wait_timeout = min(0.5, remaining)
                    else:
                        wait_timeout = 0.5
                    try:
                        rc = proc.wait(timeout=wait_timeout)
                        break
                    except subprocess.TimeoutExpired:
                        age_oom_score()
                        continue
        except TaskSignalInterrupt as exc:
            terminate_process_group(proc, log, f"signal {exc.signum}")
            rc = 128 + exc.signum
            preempted_signal = exc.signum
        except subprocess.TimeoutExpired:
            terminate_process_group(proc, log, "timeout")
            rc = 124
        except KeyboardInterrupt:
            terminate_process_group(proc, log, "interrupt")
            rc = 130
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
        finished_at = now()
        log.write(f"{finished_at} done {task['id']} rc={rc}\n")

    elapsed = round(time.monotonic() - start, 3)
    task_running_path(manifest, task).unlink(missing_ok=True)
    payload = {
        "schema": SCHEMA,
        "task": task["id"],
        "index": task.get("index"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_s": elapsed,
        "command": command,
        "rc": rc,
        "attempt": max(1, int(attempt)),
        "log": str(log_path),
        "manifest_sha256": manifest_checksum(manifest),
        "task_execution_sha256": task_execution_checksum(manifest, task),
        "outputs": [file_record(path) for path in task_outputs(task, manifest) if path.exists()],
    }
    if max_attempts > 0:
        payload["max_attempts"] = max_attempts
    if preempted_signal is not None:
        # The worker was told to stop (worker set --force, forge stop, a host
        # shutting down): not a task failure.  cmd_work returns it to the queue.
        payload["preempted"] = True
        payload["signal"] = preempted_signal
    if soft_cancel is not None:
        payload["soft_cancel"] = True
        payload["skipped"] = True
        payload["skip_reason"] = str(soft_cancel.get("reason") or "soft_cancel")
        payload["cancel"] = soft_cancel
    if rc == 0 and (
        soft_cancel is not None
        or all(path.exists() for path in task_outputs(task, manifest))
    ):
        write_json(task_done_path(manifest, task), payload)
    else:
        write_json(task_fail_path(manifest, task), payload)
    return rc

def finished_since_checked(
    manifest: dict[str, Any],
    task: dict[str, Any],
    *,
    retry_failed: bool,
    max_attempts: int,
) -> tuple[bool, int | None]:
    """Called holding a new claim: did the task finish after the claimer looked?

    A worker that finishes writes its done (or fail) marker and only then lets
    go of its claim, so whoever takes the claim next sees the marker here.
    Without this, a task that finished between the look and the claim was
    played a second time. Returns (skip, attempt to use)."""
    if task_complete(manifest, task):
        return True, None
    fail_path = task_fail_path(manifest, task)
    if fail_path.exists():
        if not retry_failed:
            return True, None
        attempt = task_attempt_from_payload(read_state_json(fail_path)) + 1
        if max_attempts > 0 and attempt > max_attempts:
            return True, None
        return False, attempt
    return False, None

def claim_task(
    manifest: dict[str, Any],
    *,
    manifest_path: Path | None = None,
    worker: str,
    worker_id: str | None = None,
    profile: str | None,
    lease_seconds: int,
    retry_failed: bool,
    max_attempts: int = 0,
    manifest_sha256: str | None = None,
) -> dict[str, Any] | None:
    if manifest_path is not None:
        from .chunking import adaptive_live_rechunk_enabled, adaptive_rechunk_pending_tasks

        live_rechunk = adaptive_live_rechunk_enabled(manifest)
    else:
        live_rechunk = False

    if manifest_path is not None and live_rechunk:
        with adaptive_claim_lock(manifest_path):
            manifest = load_manifest(manifest_path)
            if stop_requested(manifest):
                return None
            if worker_drained(manifest, worker) or (worker_id and worker_drained(manifest, worker_id)):
                return None
            scheduler_id = worker_id or worker
            if live_rechunk and adaptive_rechunk_due(manifest, scheduler_id):
                adaptive_rechunk_pending_tasks(
                    manifest_path,
                    manifest,
                    lease_seconds=lease_seconds,
                    worker=worker,
                    worker_id=worker_id,
                )
                mark_adaptive_rechunk(manifest, scheduler_id)
                manifest = load_manifest(manifest_path)
            max_attempts = max(0, int(max_attempts))

            def claim_order(item: dict[str, Any]) -> tuple[int, bool, int]:
                preferred = str(item.get("claim_worker") or "").strip()
                index = int(item.get("index", 0))
                return (
                    0 if preferred == worker else 1 if not preferred else 2,
                    task_fail_path(manifest, item).exists(),
                    -index if preferred == worker else index,
                )

            markers = task_state_marker_ids(manifest)
            for claim_pass in range(2):
                claim_dir(manifest).mkdir(parents=True, exist_ok=True)
                digest = manifest_checksum_for_path(manifest_path, manifest)
                for task in sorted(manifest["tasks"], key=claim_order):
                    preferred = str(task.get("claim_worker") or "").strip()
                    if preferred and task.get("strict_claim_worker") and preferred != worker:
                        continue
                    if live_rechunk and preferred and preferred != worker:
                        continue
                    if task_pinned_elsewhere(manifest, task, worker):
                        continue
                    task_id = str(task.get("id") or "")
                    if task_id in markers["done"]:
                        continue
                    fail_path = task_fail_path(manifest, task)
                    fail_payload: dict[str, Any] | None = None
                    attempt = 1
                    if task_id in markers["fail"]:
                        if not retry_failed:
                            continue
                        fail_payload = read_state_json(fail_path)
                        attempt = task_attempt_from_payload(fail_payload) + 1
                        if max_attempts > 0 and attempt > max_attempts:
                            continue
                    running_state = task_running_state(manifest, task, lease_seconds=lease_seconds)
                    if running_state == "running":
                        continue
                    if running_state == "stale":
                        task_running_path(manifest, task).unlink(missing_ok=True)
                    claim_state = task_claim_state(manifest, task, lease_seconds=lease_seconds)
                    task_claim = task_claim_dir(manifest, task)
                    if claim_state == "claimed":
                        continue
                    if claim_state == "stale":
                        if not remove_stale_claim(manifest, task, lease_seconds=lease_seconds):
                            continue
                    try:
                        task_claim.mkdir(parents=True)
                    except FileExistsError:
                        continue
                    skip, retry_attempt = finished_since_checked(
                        manifest, task, retry_failed=retry_failed, max_attempts=max_attempts,
                    )
                    if skip:
                        shutil.rmtree(task_claim, ignore_errors=True)
                        continue
                    if retry_attempt is not None:
                        attempt = retry_attempt
                    payload = {
                        "schema": SCHEMA,
                        "task": task["id"],
                        "index": task.get("index"),
                        "claim_id": uuid.uuid4().hex,
                        "worker": worker,
                        "worker_id": worker_id or worker,
                        "profile": profile,
                        "claimed_at": now(),
                        "claimed_epoch": epoch(),
                        "heartbeat_epoch": epoch(),
                        "lease_seconds": lease_seconds,
                        "manifest_sha256": digest,
                        "task_execution_sha256": task_execution_checksum(manifest, task),
                        "attempt": attempt,
                    }
                    if max_attempts > 0:
                        payload["max_attempts"] = max_attempts
                    write_json(task_claim_path(manifest, task), payload)
                    write_json(task_heartbeat_path(manifest, task), payload)
                    pin_task_host(manifest, task, worker)
                    return {
                        "task": task["id"],
                        "index": task.get("index"),
                        "claim": payload,
                        "task_payload": copy.deepcopy(task),
                    }
                if claim_pass == 0 and live_rechunk and adaptive_rechunk_pending_tasks(
                    manifest_path,
                    manifest,
                    lease_seconds=lease_seconds,
                    worker=worker,
                    worker_id=worker_id,
                    reassign_foreign=True,
                ):
                    manifest = load_manifest(manifest_path)
                    markers = task_state_marker_ids(manifest)
                    continue
                break
            return None

    if stop_requested(manifest):
        return None
    if worker_drained(manifest, worker) or (worker_id and worker_drained(manifest, worker_id)):
        return None
    claim_dir(manifest).mkdir(parents=True, exist_ok=True)
    digest = manifest_sha256 or (
        manifest_checksum_for_path(manifest_path, manifest)
        if manifest_path is not None
        else manifest_checksum(manifest)
    )
    max_attempts = max(0, int(max_attempts))
    # One scan of the state directory, not a read of every done marker: a
    # claim halfway through a 5000-shard match read 2500 files, and the
    # workers claim about once a second on the coordinator.
    markers = task_state_marker_ids(manifest)

    def claim_order(item: dict[str, Any]) -> tuple[int, bool, int]:
        preferred = str(item.get("claim_worker") or "").strip()
        index = int(item.get("index", 0))
        return (
            0 if preferred == worker else 1 if not preferred else 2,
            str(item.get("id") or "") in markers["fail"],
            -index if preferred == worker else index,
        )

    for task in sorted(manifest["tasks"], key=claim_order):
        preferred = str(task.get("claim_worker") or "").strip()
        if preferred and task.get("strict_claim_worker") and preferred != worker:
            continue
        if task_pinned_elsewhere(manifest, task, worker):
            continue
        task_id = str(task.get("id") or "")
        if task_id in markers["done"]:
            continue
        fail_path = task_fail_path(manifest, task)
        fail_payload: dict[str, Any] | None = None
        attempt = 1
        if task_id in markers["fail"]:
            if not retry_failed:
                continue
            fail_payload = read_state_json(fail_path)
            attempt = task_attempt_from_payload(fail_payload) + 1
            if max_attempts > 0 and attempt > max_attempts:
                continue
        running_state = task_running_state(manifest, task, lease_seconds=lease_seconds)
        if running_state == "running":
            continue
        if running_state == "stale":
            task_running_path(manifest, task).unlink(missing_ok=True)
        claim_state = task_claim_state(manifest, task, lease_seconds=lease_seconds)
        task_claim = task_claim_dir(manifest, task)
        if claim_state == "claimed":
            continue
        if claim_state == "stale":
            if not remove_stale_claim(manifest, task, lease_seconds=lease_seconds):
                continue
        try:
            task_claim.mkdir(parents=True)
        except FileExistsError:
            continue
        skip, retry_attempt = finished_since_checked(
            manifest, task, retry_failed=retry_failed, max_attempts=max_attempts,
        )
        if skip:
            shutil.rmtree(task_claim, ignore_errors=True)
            continue
        if retry_attempt is not None:
            attempt = retry_attempt
        payload = {
            "schema": SCHEMA,
            "task": task["id"],
            "index": task.get("index"),
            "claim_id": uuid.uuid4().hex,
            "worker": worker,
            "worker_id": worker_id or worker,
            "profile": profile,
            "claimed_at": now(),
            "claimed_epoch": epoch(),
            "heartbeat_epoch": epoch(),
            "lease_seconds": lease_seconds,
            "manifest_sha256": digest,
            "task_execution_sha256": task_execution_checksum(manifest, task),
            "attempt": attempt,
        }
        if max_attempts > 0:
            payload["max_attempts"] = max_attempts
        write_json(task_claim_path(manifest, task), payload)
        write_json(task_heartbeat_path(manifest, task), payload)
        pin_task_host(manifest, task, worker)
        return {
            "task": task["id"],
            "index": task.get("index"),
            "claim": payload,
            "task_payload": copy.deepcopy(task),
        }
    return None


def reap_stale_tasks(manifest: dict[str, Any], *, lease_seconds: int) -> list[str]:
    """Return expired claims/running markers to the pending queue."""
    requeued: list[str] = []
    for task in manifest.get("tasks") or []:
        if task_complete(manifest, task):
            continue
        changed = False
        if task_running_state(manifest, task, lease_seconds=lease_seconds) == "stale":
            task_running_path(manifest, task).unlink(missing_ok=True)
            changed = True
        if task_claim_state(manifest, task, lease_seconds=lease_seconds) == "stale":
            changed = remove_stale_claim(
                manifest,
                task,
                lease_seconds=lease_seconds,
            ) or changed
        if changed:
            requeued.append(str(task["id"]))
    return requeued

def remove_stale_claim(manifest: dict[str, Any], task: dict[str, Any], *, lease_seconds: int) -> bool:
    lock = task_stale_lock_dir(manifest, task)
    try:
        lock.mkdir(parents=True)
    except FileExistsError:
        return False
    try:
        if task_claim_state(manifest, task, lease_seconds=lease_seconds) != "stale":
            return False
        shutil.rmtree(task_claim_dir(manifest, task), ignore_errors=True)
        return True
    finally:
        shutil.rmtree(lock, ignore_errors=True)

def check_claim_owner(
    manifest: dict[str, Any],
    task: dict[str, Any],
    *,
    worker: str | None,
    claim_id: str | None,
) -> dict[str, Any]:
    claim_path = task_claim_path(manifest, task)
    if not claim_path.exists():
        raise SystemExit(f"{task['id']}: no active claim")
    payload = read_state_json(claim_path, missing_ok=False)
    if payload is None:
        raise SystemExit(f"{task['id']}: invalid claim: {claim_path}")
    expected_worker = str(payload.get("worker") or "")
    if worker and expected_worker and expected_worker != worker:
        raise SystemExit(f"{task['id']}: claimed by {expected_worker}, not {worker}")
    expected_claim = str(payload.get("claim_id") or "")
    if claim_id and expected_claim and expected_claim != claim_id:
        raise SystemExit(f"{task['id']}: claim id mismatch")
    return payload

def release_claim(
    manifest: dict[str, Any],
    task: dict[str, Any],
    *,
    worker: str | None = None,
    claim_id: str | None = None,
) -> None:
    if worker or claim_id:
        check_claim_owner(manifest, task, worker=worker, claim_id=claim_id)
    shutil.rmtree(task_claim_dir(manifest, task), ignore_errors=True)
    task_running_path(manifest, task).unlink(missing_ok=True)

def release_active_claims(manifest: dict[str, Any], *, lease_seconds: int) -> list[str]:
    released: list[str] = []
    for task in sorted(manifest["tasks"], key=lambda item: int(item.get("index", 0))):
        if task_state(manifest, task, lease_seconds=lease_seconds) not in {"claimed", "running", "stale"}:
            continue
        release_claim(manifest, task)
        released.append(str(task["id"]))
    return released

def release_stale_claims(manifest: dict[str, Any], *, lease_seconds: int) -> list[str]:
    """Release claims whose lease expired: their workers are gone (a reboot or crash)."""
    released: list[str] = []
    for task in sorted(manifest["tasks"], key=lambda item: int(item.get("index", 0))):
        if task_state(manifest, task, lease_seconds=lease_seconds) != "stale":
            continue
        release_claim(manifest, task)
        released.append(str(task["id"]))
    return released

def claim_payload_worker(payload: dict[str, Any]) -> str:
    worker = payload.get("worker")
    if isinstance(worker, dict):
        worker = worker.get("host")
    return str(worker or payload.get("host") or "")

def release_worker_claims(
    manifest: dict[str, Any],
    *,
    worker: str,
    count: int,
    lease_seconds: int,
) -> list[str]:
    released: list[str] = []
    for task in sorted(manifest["tasks"], key=lambda item: int(item.get("index", 0))):
        if count > 0 and len(released) >= count:
            break
        if task_state(manifest, task, lease_seconds=lease_seconds) != "claimed":
            continue
        payload = read_state_json(task_claim_path(manifest, task), missing_ok=False)
        if payload is None:
            continue
        if claim_payload_worker(payload) != worker:
            continue
        shutil.rmtree(task_claim_dir(manifest, task), ignore_errors=True)
        released.append(str(task["id"]))
    return released

def update_claim_heartbeat(
    manifest: dict[str, Any],
    task: dict[str, Any],
    *,
    worker: str,
    claim_id: str | None,
    progress_data: dict[str, Any] | None = None,
    running: bool = False,
) -> None:
    payload = check_claim_owner(manifest, task, worker=worker, claim_id=claim_id)
    payload["heartbeat_at"] = now()
    payload["heartbeat_epoch"] = epoch()
    if progress_data is not None:
        payload["progress_data"] = progress_data
    write_json(task_heartbeat_path(manifest, task), payload)
    # A task that ran before pins existed is pinned by its next heartbeat.
    pin_task_host(manifest, task, worker)
    if running:
        running_payload = {
            "schema": SCHEMA,
            "task": task["id"],
            "index": task.get("index"),
            "worker": worker,
            "worker_id": payload.get("worker_id") or worker,
            "claim_id": claim_id,
            "started_at": payload["heartbeat_at"],
            "started_epoch": payload["heartbeat_epoch"],
            "attempt": task_attempt_from_payload(payload),
        }
        write_json(task_running_path(manifest, task), running_payload)

def parse_coordinator(value: str) -> tuple[str | None, str]:
    if ":" in value and not value.startswith("/"):
        host, path = value.split(":", 1)
        if host:
            return host, path
    return None, value

def shell_join(args: list[str]) -> str:
    return " ".join(shlex.quote(item) for item in args)

def remote_forge_command_prefix() -> str:
    # The coordinator's gate (forge_lib/gate.py) recognizes worker requests by this prefix.
    return (
        "command -v forge >/dev/null 2>&1 || "
        "{ echo 'forge not found in PATH on coordinator' >&2; exit 127; }; "
        "exec forge "
    )

def remote_forge_command(args: list[str]) -> str:
    quoted_args = shell_join(args)
    return (
        f"{remote_forge_command_prefix()}{quoted_args}"
    )

def run_coordinator_cli(
    coordinator: str,
    args: list[str],
    *,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    extra = {} if input_text is None else {"input_text": input_text}
    host, manifest_path = parse_coordinator(coordinator)
    resolved_args = [item.replace("{manifest}", manifest_path) for item in args]
    if host:
        return run_process_command_with_retries(
            ["ssh", *SSH_OPTS, host, remote_forge_command(resolved_args)],
            retries=SSH_TRANSIENT_RETRY_COUNT,
            **extra,
        )
    script = str(script_path())
    local_args = [sys.executable, script, *resolved_args]
    return run_process_command(
        local_args,
        **extra,
    )

def load_coordinator_manifest(coordinator: str) -> dict[str, Any]:
    host, manifest_path = parse_coordinator(coordinator)
    if host:
        result = run_coordinator_cli(coordinator, ["coordinator-files", "cat", manifest_path])
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "coordinator manifest load failed"
            raise SystemExit(detail)
        return json.loads(result.stdout)
    return load_manifest(expand_path(manifest_path))

def task_input_items(task: dict[str, Any]) -> list[dict[str, Any]]:
    inputs = task.get("inputs", [])
    if not isinstance(inputs, list) or not all(isinstance(item, dict) for item in inputs):
        raise RuntimeError(f"{task.get('id', 'task')}: inputs must be a list of objects")
    return inputs

def sync_task_inputs_from_coordinator(
    coordinator: str,
    coordinator_task: dict[str, Any],
    local_task: dict[str, Any],
) -> int:
    coordinator_inputs = task_input_items(coordinator_task)
    local_inputs = task_input_items(local_task)
    if len(coordinator_inputs) != len(local_inputs):
        raise RuntimeError(f"{coordinator_task['id']}: profile mapping changed task input count")
    synced = 0
    host, _manifest_path = parse_coordinator(coordinator)
    for source_item, local_item in zip(coordinator_inputs, local_inputs):
        source = str(source_item.get("source") or source_item.get("path") or "")
        destination = expand_path(str(local_item.get("path") or ""))
        tree = str(source_item.get("tree") or "")
        digest = str(source_item.get("digest") or "")
        if tree == "file-set":
            from .task_inputs import FILE_SET_MARKER, file_set_marker_matches

            files = source_item.get("files")
            if not digest or not isinstance(files, list) or not files:
                raise RuntimeError(
                    f"{coordinator_task['id']}: file-set input is missing digest or files"
                )
            normalized: list[tuple[str, int]] = []
            for item in files:
                if not isinstance(item, dict):
                    raise RuntimeError(
                        f"{coordinator_task['id']}: invalid file-set entry"
                    )
                relative = str(item.get("path") or "")
                relative_path = Path(relative)
                if (
                    not relative
                    or relative_path.is_absolute()
                    or ".." in relative_path.parts
                ):
                    raise RuntimeError(
                        f"{coordinator_task['id']}: unsafe file-set path {relative!r}"
                    )
                normalized.append((relative, int(item.get("bytes", -1))))
            if file_set_marker_matches(destination, digest):
                continue
            shutil.rmtree(destination, ignore_errors=True)
            destination.mkdir(parents=True, exist_ok=True)
            if host:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    delete=False,
                ) as file_list:
                    for relative, _expected_bytes in normalized:
                        file_list.write(relative + "\n")
                    file_list_path = Path(file_list.name)
                try:
                    remote_source = f"{host}:{source.rstrip('/')}/"
                    result = run_process_command_with_retries(
                        [
                            "rsync", "-a", f"--files-from={file_list_path}",
                            "-e", RSYNC_SSH, remote_source, str(destination) + "/",
                        ],
                        retries=SSH_TRANSIENT_RETRY_COUNT,
                    )
                finally:
                    file_list_path.unlink(missing_ok=True)
                if result.returncode != 0:
                    raise RuntimeError(
                        result.stderr.strip()
                        or result.stdout.strip()
                        or f"{coordinator_task['id']}: task input transfer failed"
                    )
            else:
                source_path = expand_path(source)
                if not source_path.is_dir():
                    raise RuntimeError(
                        f"{coordinator_task['id']}: task input does not exist: {source_path}"
                    )
                for relative, _expected_bytes in normalized:
                    source_file = source_path / relative
                    target = destination / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_file, target)
            for relative, expected_bytes in normalized:
                path = destination / relative
                if not path.is_file() or (
                    expected_bytes >= 0 and path.stat().st_size != expected_bytes
                ):
                    raise RuntimeError(
                        f"{coordinator_task['id']}: incomplete task input {relative}"
                    )
            write_json(destination / FILE_SET_MARKER, {
                "schema": "forge.file-set.v1",
                "digest": digest,
                "files": len(normalized),
                "bytes": sum(size for _path, size in normalized if size >= 0),
            })
            synced += 1
            continue
        if tree != "lc0-inventory":
            raise RuntimeError(f"{coordinator_task['id']}: unsupported task input tree {tree!r}")
        if not digest:
            raise RuntimeError(f"{coordinator_task['id']}: LC0 task input is missing digest")
        from .labeling import (
            marker_matches, VERIFIED_MARKER_NAME, INVENTORY_SCHEMA,
        )

        if marker_matches(destination, digest):
            continue

        # inventory_source is the local coordinator cache dir containing inventory.json.
        # source is the original LC0 data directory (no symlink tree needed).
        inventory_source = str(source_item.get("inventory_source") or "")

        # Fetch inventory.json to learn which files belong to this task.
        if host and inventory_source:
            # Remote coordinator: rsync inventory.json first, then use --files-from.
            destination.mkdir(parents=True, exist_ok=True)
            inv_result = run_process_command_with_retries(
                [
                    "rsync", "-a", "-e", RSYNC_SSH,
                    f"{host}:{inventory_source.rstrip('/')}/inventory.json",
                    str(destination) + "/",
                ],
                retries=SSH_TRANSIENT_RETRY_COUNT,
            )
            if inv_result.returncode != 0:
                raise RuntimeError(
                    inv_result.stderr.strip()
                    or f"{coordinator_task['id']}: failed to fetch LC0 inventory.json"
                )
        elif inventory_source:
            # Local coordinator: inventory.json is already in destination (same machine).
            inv_src = expand_path(inventory_source) / "inventory.json"
            destination.mkdir(parents=True, exist_ok=True)
            if not (destination / "inventory.json").is_file() and inv_src.is_file():
                shutil.copy2(inv_src, destination / "inventory.json")
        else:
            destination.mkdir(parents=True, exist_ok=True)

        inventory_json = destination / "inventory.json"
        if not inventory_json.is_file():
            raise RuntimeError(
                f"{coordinator_task['id']}: LC0 inventory.json not found at {inventory_json}"
            )
        inventory_data = json.loads(inventory_json.read_text(encoding="utf-8"))
        inv_files = inventory_data.get("files", [])
        file_paths = [str(f["path"]) for f in inv_files]

        if host:
            # Transfer the actual training files using --files-from (no symlinks needed).
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", suffix=".txt", delete=False,
            ) as tf:
                tf.write("\n".join(file_paths))
                file_list_path = tf.name
            try:
                result = run_process_command_with_retries(
                    [
                        "rsync", "-a", f"--files-from={file_list_path}",
                        "-e", RSYNC_SSH, f"{host}:{source.rstrip('/')}/",
                        str(destination) + "/",
                    ],
                    retries=SSH_TRANSIENT_RETRY_COUNT,
                )
            finally:
                Path(file_list_path).unlink(missing_ok=True)
            if result.returncode != 0:
                raise RuntimeError(
                    result.stderr.strip()
                    or result.stdout.strip()
                    or f"{coordinator_task['id']}: LC0 task input transfer failed"
                )
        else:
            # Local coordinator: create symlinks from original source.
            source_path = expand_path(source)
            if not source_path.is_dir():
                raise RuntimeError(
                    f"{coordinator_task['id']}: LC0 source does not exist: {source_path}"
                )
            for relative in file_paths:
                rel_path = Path(relative)
                target = destination / rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                source_file = source_path / rel_path
                if target.is_symlink() and target.resolve() == source_file.resolve():
                    continue
                target.unlink(missing_ok=True)
                target.symlink_to(source_file)

        total_bytes = sum(int(f.get("size", 0)) for f in inv_files)
        write_json(destination / VERIFIED_MARKER_NAME, {
            "schema": INVENTORY_SCHEMA,
            "digest": digest,
            "files": len(file_paths),
            "bytes": total_bytes,
            "verified_at": now(),
        })
        synced += 1
    return synced

def worker_execution_manifest(
    manifest: dict[str, Any],
    *,
    profile: str | None,
    worker: str,
    manifest_path: Path,
) -> dict[str, Any]:
    local_manifest = apply_profile(copy.deepcopy(manifest), profile)
    local_manifest["_active_worker_host"] = worker
    run_name = str(manifest.get("name") or manifest_checksum(manifest)[:16])
    local_run_dir = expand_path(manifest_path).parent / "worker-state" / validate_run_name(run_name)
    local_output_dir = local_run_dir / "outputs"
    vars_obj = manifest.get("vars", {})
    coordinator_output_dir: str | None = None
    if isinstance(vars_obj, dict):
        configured_output_dir = vars_obj.get("output_dir")
        if configured_output_dir:
            coordinator_output_dir = str(configured_output_dir)
    # Materialized manifests normally have vars.output_dir.  Preserve output
    # collection for recovered/legacy manifests that instead use absolute task
    # output paths directly.
    if not coordinator_output_dir:
        for candidate_task in manifest.get("tasks") or []:
            if not isinstance(candidate_task, dict):
                continue
            outputs = task_outputs(candidate_task)
            if outputs:
                coordinator_output_dir = str(outputs[0].parent)
                break
    if coordinator_output_dir:
        path_map = {
            str(value): str(target)
            for value, target in (
                (coordinator_output_dir, local_output_dir),
                (vars_obj.get("run_dir") if isinstance(vars_obj, dict) else None, local_run_dir),
            )
            if value
        }
        if path_map:
            local_manifest["tasks"] = translate_obj(local_manifest["tasks"], path_map)
    local_vars = local_manifest.setdefault("vars", {})
    if isinstance(local_vars, dict):
        local_vars["run_dir"] = str(local_run_dir)
        local_vars["output_dir"] = str(local_output_dir)
    local_manifest["state_dir"] = str(local_run_dir / "state")
    local_manifest["log_dir"] = str(local_run_dir / "logs")
    local_manifest["claim_dir"] = str(local_run_dir / "claims")
    return local_manifest

def coordinator_result_payload(
    *,
    coordinator_manifest: dict[str, Any],
    local_payload: dict[str, Any],
    local_manifest: dict[str, Any],
    coordinator_task: dict[str, Any],
    local_task: dict[str, Any],
    worker: str,
    state: str,
    worker_id: str | None = None,
    coordinator_manifest_sha256: str | None = None,
) -> tuple[dict[str, Any], Path]:
    coordinator_outputs = task_outputs(coordinator_task, coordinator_manifest)
    local_outputs = task_outputs(local_task, local_manifest)
    output_records = []
    worker_outputs = []
    for local_path, coordinator_path in zip(local_outputs, coordinator_outputs):
        if local_path.exists():
            local_record = file_record(local_path)
            output_records.append({
                "path": str(coordinator_path),
                "bytes": local_record["bytes"],
                "sha256": local_record["sha256"],
            })
            worker_outputs.append(local_record)
    state_path = (
        task_done_path(coordinator_manifest, coordinator_task)
        if state == "done"
        else task_fail_path(coordinator_manifest, coordinator_task)
    )
    payload = dict(local_payload)
    payload["manifest_sha256"] = (
        coordinator_manifest_sha256
        or manifest_checksum(coordinator_manifest)
    )
    payload["task_execution_sha256"] = task_execution_checksum(
        coordinator_manifest,
        coordinator_task,
    )
    payload["log"] = str(task_log_path(coordinator_manifest, coordinator_task))
    payload["outputs"] = output_records
    payload["worker"] = {
        "name": worker,
        "process_id": worker_id or worker,
        "host": local_payload.get("host"),
        "platform": local_payload.get("platform"),
        "profile_manifest_sha256": manifest_checksum(local_manifest),
        # Audit-only: since task_execution_checksum() now normalizes away
        # host-local paths, this legitimately equals task_execution_sha256
        # above whenever the worker's profile/path_map only changes paths.
        "profile_task_execution_sha256": task_execution_checksum(
            local_manifest,
            local_task,
        ),
        "log": local_payload.get("log"),
        "outputs": worker_outputs,
    }
    payload["synced_at"] = now()
    payload["sync_state"] = "synced"
    return payload, state_path

def sync_files_to_coordinator(coordinator: str, transfers: list[tuple[Path, Path]]) -> None:
    if not transfers:
        return
    host, _ = parse_coordinator(coordinator)
    if not host:
        for local, remote in transfers:
            remote.parent.mkdir(parents=True, exist_ok=True)
            if local.resolve() != remote.resolve():
                shutil.copy2(local, remote)
        return

    if sum(local.stat().st_size for local, _ in transfers) <= PUT_MAX_BYTES:
        contents = [base64.b64encode(local.read_bytes()).decode("ascii") for local, _ in transfers]
        result = run_coordinator_cli(
            coordinator,
            ["coordinator-files", "put", *(str(remote) for _, remote in transfers)],
            input_text=json.dumps(contents),
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or f"failed to send files to {host}")
        return

    parents = sorted({str(remote.parent) for _, remote in transfers})
    mkdir_result = run_coordinator_cli(coordinator, ["coordinator-files", "mkdir", *parents])
    if mkdir_result.returncode != 0:
        raise RuntimeError(
            mkdir_result.stderr.strip() or f"failed to create remote output dirs on {host}"
        )

    for local, remote in transfers:
        result = run_process_command_with_retries(
            ["rsync", "-a", "-e", RSYNC_SSH, str(local), f"{host}:{remote}"],
            retries=SSH_TRANSIENT_RETRY_COUNT,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or f"rsync failed for {local}")

def sync_task_result(
    *,
    coordinator: str,
    coordinator_manifest: dict[str, Any],
    local_manifest: dict[str, Any],
    coordinator_task: dict[str, Any],
    local_task: dict[str, Any],
    worker: str,
    claim_id: str | None,
    worker_id: str | None = None,
    coordinator_manifest_sha256: str | None = None,
    coordinator_checkpoint: bool = True,
) -> None:
    local_done = task_done_path(local_manifest, local_task)
    local_fail = task_fail_path(local_manifest, local_task)
    state = "done" if local_done.exists() else "fail"
    local_state_path = local_done if local_done.exists() else local_fail
    if not local_state_path.exists():
        raise RuntimeError(f"{local_task['id']}: no local result state found")
    local_payload = read_json(local_state_path)
    heartbeat_on_coordinator(coordinator, str(coordinator_task["id"]), worker, claim_id)

    transfers = []
    for local_path, coordinator_path in zip(
        task_outputs(local_task, local_manifest),
        task_outputs(coordinator_task, coordinator_manifest),
    ):
        if local_path.exists():
            transfers.append((local_path, coordinator_path))

    transfers.append((
        task_log_path(local_manifest, local_task),
        task_log_path(coordinator_manifest, coordinator_task),
    ))
    checkpoint_pairs = task_checkpoint_pairs(local_task, local_manifest, coordinator_task, coordinator_manifest)
    if state == "fail":
        # Keep the failed attempt's progress where the retry can find it.
        transfers.extend((local, remote) for local, remote in checkpoint_pairs if local.is_file())

    payload, coordinator_state_path = coordinator_result_payload(
        coordinator_manifest=coordinator_manifest,
        local_payload=local_payload,
        local_manifest=local_manifest,
        coordinator_task=coordinator_task,
        local_task=local_task,
        worker=worker,
        worker_id=worker_id,
        state=state,
        coordinator_manifest_sha256=coordinator_manifest_sha256,
    )
    sync_payload_path = local_state_path.with_suffix(local_state_path.suffix + ".sync.json")
    write_json(sync_payload_path, payload)
    transfers.append((sync_payload_path, coordinator_state_path))

    games = task_game_files(transfers) if state == "done" else []
    if games:
        size = sum(local.stat().st_size for local, _ in [*transfers, *games])
        if parse_coordinator(coordinator)[0] and size <= PUT_MAX_BYTES:
            # No connection of their own; ahead of the result marker, which goes last.
            transfers[:0] = games
        else:
            try:
                sync_files_to_coordinator(coordinator, games)
            except Exception as exc:  # the result counts without its games
                print(f"{local_task['id']}: games not kept: {exc}", file=sys.stderr)

    sync_files_to_coordinator(coordinator, transfers)
    if state == "done" and checkpoint_pairs:
        # Finished (or cancelled because the run was decided): no attempt will
        # resume this task, so drop its checkpoint everywhere.
        if coordinator_checkpoint:
            remove_coordinator_files(coordinator, [remote for _, remote in checkpoint_pairs])
        for local, _ in checkpoint_pairs:
            local.unlink(missing_ok=True)

def cmd_run(args: argparse.Namespace) -> int:
    manifest = apply_profile(load_manifest(expand_path(args.manifest)), args.profile)
    task = find_task(manifest, task_id=args.task, index=args.index)
    return run_task(manifest, task, force=args.force)

def run_has_work_left(manifest: dict[str, Any], *, lease_seconds: int) -> bool:
    """Whether a task of this run waits or runs: a running one may yet come back."""
    from .status import fast_task_states

    if stop_requested(manifest):
        return False
    states = fast_task_states(manifest, lease_seconds=lease_seconds)
    return any(state not in {"done", "fail"} for state in states.values())


def idle_poll_seconds(response: Any, lease_seconds: int) -> float:
    """How long a process without a task waits before it asks again."""
    if not isinstance(response, dict) or "interval_s" not in response:
        return WORK_IDLE_POLL_SECONDS
    return max(WORK_IDLE_POLL_SECONDS,
               min(IDLE_POLL_MAX_SECONDS, next_heartbeat_interval(response, lease_seconds) / 2))


def cmd_claim(args: argparse.Namespace) -> int:
    manifest_path = expand_path(args.manifest)
    manifest = load_manifest(manifest_path)
    result = claim_task(
        manifest,
        manifest_path=manifest_path,
        worker=args.worker,
        worker_id=getattr(args, "worker_id", None),
        profile=args.profile,
        lease_seconds=args.lease_seconds,
        retry_failed=args.retry_failed,
        max_attempts=getattr(args, "max_attempts", 0),
        manifest_sha256=manifest_checksum_for_path(manifest_path, manifest),
    )
    # The claim is also the process's sign of life, and tells whether an
    # earlier attempt left a checkpoint, so the worker need not ask.
    worker_id = str(getattr(args, "worker_id", None) or "").strip()
    if worker_id:
        try:
            update_worker_process_heartbeat(
                manifest, worker=args.worker, worker_id=worker_id,
                process_state="running" if result else "idle",
            )
        except OSError as exc:
            print(f"{worker_id}: process heartbeat failed: {exc}", file=sys.stderr)
    if result and isinstance(result.get("task_payload"), dict):
        result = {**result, "checkpoint": any(
            path.is_file() for path in task_checkpoint_paths(result["task_payload"], manifest)
        )}
    if args.json:
        if result is None:
            drained = bool(worker_id) and worker_id != args.worker and worker_drained(manifest, worker_id)
            result = {"task": None, "drained": True} if drained else {
                # What an idle worker needs to know, so that it does not ask for a whole status.
                "task": None,
                "work_left": run_has_work_left(manifest, lease_seconds=args.lease_seconds),
                "interval_s": run_heartbeat_interval_seconds(manifest),
            }
        print(json.dumps(result, sort_keys=True))
    elif result:
        print(result["task"])
    else:
        print("no pending tasks")
    return 0

def cmd_release(args: argparse.Namespace) -> int:
    manifest = load_manifest(expand_path(args.manifest))
    if args.task:
        task = find_task(manifest, task_id=args.task, index=None)
        release_claim(manifest, task, worker=args.worker, claim_id=args.claim_id)
        try:
            from .chunking import record_adaptive_chunk_task_result

            record_adaptive_chunk_task_result(manifest, task)
        except Exception as exc:
            print(f"{task['id']}: calibration warning: {exc}", file=sys.stderr)
        print(task["id"])
        return 0
    if not args.worker:
        raise SystemExit("release requires --task or --worker")
    if args.claim_id:
        raise SystemExit("--claim-id requires --task")
    released = release_worker_claims(
        manifest,
        worker=args.worker,
        count=max(0, int(args.count)),
        lease_seconds=args.lease_seconds,
    )
    if released:
        print("\n".join(released))
    else:
        print("no reserved claims released")
    return 0

def coordinator_manifest_path(coordinator: str) -> str:
    _, path = parse_coordinator(coordinator)
    return path

def claim_from_coordinator(args: argparse.Namespace) -> dict[str, Any] | None:
    command = [
        "claim",
        "--manifest", "{manifest}",
        "--worker", args.worker,
        "--lease-seconds", str(args.lease_seconds),
        "--json",
    ]
    worker_id = str(getattr(args, "worker_id", "") or "").strip()
    if worker_id:
        command.extend(["--worker-id", worker_id])
    if args.profile:
        command.extend(["--profile", args.profile])
    task_attempts = max(0, int(getattr(args, "task_attempts", 1)))
    if args.retry_failed or task_attempts > 1:
        command.append("--retry-failed")
    if task_attempts > 1:
        command.extend(["--max-attempts", str(task_attempts)])
    result = run_coordinator_cli(args.coordinator, command)
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or result.stdout.strip() or "coordinator claim failed")
    payload = json.loads(result.stdout)
    if not payload.get("task"):
        if payload.get("drained"):
            return {"drained": True}
        return payload if "work_left" in payload else None
    return payload

def coordinator_status_summary(coordinator: str, *, lease_seconds: int) -> dict[str, Any] | None:
    run_dir = str(Path(coordinator_manifest_path(coordinator)).parent)
    result = run_coordinator_cli(
        coordinator,
        [
            "status",
            run_dir,
            "--json",
            "--lease-seconds", str(lease_seconds),
            "--no-color",
        ],
    )
    if result.returncode != 0:
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None

def stop_requested_on_coordinator(coordinator: str, *, lease_seconds: int) -> bool:
    try:
        summary = coordinator_status_summary(coordinator, lease_seconds=lease_seconds)
    except Exception:  # noqa: BLE001 - keep waiting on transient failures
        return False
    return isinstance(summary, dict) and isinstance(summary.get("stop"), dict)

def coordinator_has_claimable_or_active_work(coordinator: str, *, lease_seconds: int) -> bool:
    summary = coordinator_status_summary(coordinator, lease_seconds=lease_seconds)
    if isinstance(summary, dict) and isinstance(summary.get("stop"), dict):
        return False
    counts = summary.get("counts") if isinstance(summary, dict) else None
    if not isinstance(counts, dict):
        return False
    return any(int(counts.get(name) or 0) > 0 for name in ("pending", "running", "claimed", "stale"))

def release_on_coordinator(
    coordinator: str,
    task_id: str,
    *,
    worker: str | None,
    claim_id: str | None,
) -> None:
    command = ["release", "--manifest", "{manifest}", "--task", task_id]
    if worker:
        command.extend(["--worker", worker])
    if claim_id:
        command.extend(["--claim-id", claim_id])
    result = run_coordinator_cli(
        coordinator,
        command,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "coordinator release failed")

def heartbeat_on_coordinator(
    coordinator: str,
    task_id: str | None,
    worker: str,
    claim_id: str | None,
    progress_data: dict[str, Any] | None = None,
    running: bool = False,
    worker_id: str | None = None,
    process_state: str | None = None,
    wait: dict[str, Any] | None = None,
) -> dict[str, Any]:
    command = ["heartbeat", "--manifest", "{manifest}", "--worker", worker, "--json"]
    if task_id:
        command.extend(["--task", task_id])
    if claim_id:
        command.extend(["--claim-id", claim_id])
    if worker_id:
        command.extend(["--worker-id", worker_id])
    if process_state:
        command.extend(["--process-state", process_state])
    if wait:
        command.extend(["--wait-json", json.dumps(wait, separators=(",", ":"), sort_keys=True)])
    if running:
        command.append("--running")
    if progress_data:
        command.extend([
            "--progress-json",
            json.dumps(progress_data, separators=(",", ":"), sort_keys=True),
        ])
    result = run_coordinator_cli(
        coordinator,
        command,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "coordinator heartbeat failed")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}

def heartbeat_interval_seconds(lease_seconds: int) -> float:
    lease_interval = (
        lease_seconds / 3
        if lease_seconds > 0
        else HEARTBEAT_DEFAULT_INTERVAL_SECONDS
    )
    return max(
        HEARTBEAT_MIN_INTERVAL_SECONDS,
        min(HEARTBEAT_MAX_INTERVAL_SECONDS, lease_interval),
    )

def run_heartbeat_interval_seconds(manifest: dict[str, Any]) -> float:
    """How often each process of this run should report, from how many there are."""
    oldest = time.time() - WORKER_PROCESS_STALE_SECONDS
    processes = 0
    try:
        with os.scandir(worker_process_dir(manifest)) as entries:
            for entry in entries:
                try:
                    processes += entry.name.endswith(".json") and entry.stat().st_mtime >= oldest
                except OSError:
                    continue
    except OSError:
        pass
    return min(RUN_HEARTBEAT_MAX_INTERVAL_SECONDS,
               max(HEARTBEAT_DEFAULT_INTERVAL_SECONDS, processes / RUN_HEARTBEATS_PER_SECOND))


def heartbeat_delay(interval: float, request_seconds: float, lease_seconds: int) -> float:
    """The wait before the next heartbeat, so that beats stay inside the lease.

    The interval runs from the end of a request, and on a slow host a request
    can take tens of seconds: the time from one beat's start to the next must
    stay within a third of the lease, or the claim would look stale.
    """
    if lease_seconds <= 0:
        return interval
    room = lease_seconds / 3 - max(0.0, request_seconds)
    return max(HEARTBEAT_MIN_INTERVAL_SECONDS, min(interval, room))


def next_heartbeat_interval(response: Any, lease_seconds: int) -> float:
    """The interval the coordinator asked for, always well inside the lease."""
    interval = heartbeat_interval_seconds(lease_seconds)
    try:
        wanted = float(response["interval_s"])
    except (KeyError, TypeError, ValueError):
        return interval
    if lease_seconds > 0:
        wanted = min(wanted, lease_seconds / 3)
    return max(interval, min(RUN_HEARTBEAT_MAX_INTERVAL_SECONDS, wanted))


def heartbeat_loop(
    *,
    coordinator: str,
    task_id: str,
    worker: str,
    worker_id: str,
    claim_id: str | None,
    local_manifest: dict[str, Any],
    local_task: dict[str, Any],
    lease_seconds: int,
    stop: threading.Event,
    cancel: threading.Event,
    interval: float | None = None,
) -> None:
    from .status import task_log_progress_data

    started = time.monotonic()
    sent_log: tuple[int, int] | None = None

    def sync_live_log() -> None:
        """Make active task output available to coordinator-side status views."""
        nonlocal sent_log
        if time.monotonic() - started < LIVE_LOG_AFTER_SECONDS:
            return
        source = task_log_path(local_manifest, local_task)
        try:
            stat = source.stat()
        except OSError:
            return
        version = (stat.st_mtime_ns, stat.st_size)
        if version == sent_log:
            return
        _host, coordinator_manifest_path = parse_coordinator(coordinator)
        if not coordinator_manifest_path:
            return
        destination = Path(coordinator_manifest_path).parent / "logs" / f"{task_id}.log"
        try:
            sync_files_to_coordinator(coordinator, [(source, destination)])
            sent_log = version
        except Exception as exc:
            print(f"{task_id}: live log sync failed: {exc}", file=sys.stderr)

    if interval is None:
        interval = heartbeat_interval_seconds(lease_seconds)
    # The task's start was just reported. Processes that start together spread out.
    delay = interval * random.uniform(0.5, 1.0)
    while not stop.wait(delay):
        request_started = time.monotonic()
        try:
            sync_live_log()
            response = heartbeat_on_coordinator(
                coordinator,
                task_id,
                worker,
                claim_id,
                task_log_progress_data(local_manifest, local_task),
                worker_id=worker_id,
                process_state="running",
            )
            interval = next_heartbeat_interval(response, lease_seconds)
            cancel_payload = response.get("cancel") if isinstance(response, dict) else None
            if isinstance(cancel_payload, dict):
                write_json(task_cancel_path(local_manifest, local_task), cancel_payload)
                cancel.set()
        except Exception as exc:
            print(f"{task_id}: heartbeat failed: {exc}", file=sys.stderr)
        delay = heartbeat_delay(interval, time.monotonic() - request_started, lease_seconds)

def check_coordinator_cli(coordinator: str) -> None:
    result = run_coordinator_cli(coordinator, ["version", "--json"])
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "coordinator forge check failed"
        raise SystemExit(detail)

def task_complete_event_payload(manifest: dict[str, Any], task: dict[str, Any], *, rc: int) -> dict[str, Any]:
    from .status import task_log_progress_data

    done_path = task_done_path(manifest, task)
    fail_path = task_fail_path(manifest, task)
    if done_path.exists():
        payload = dict(read_json(done_path))
        payload["event"] = "task_done"
    elif fail_path.exists():
        payload = dict(read_json(fail_path))
        payload["event"] = "task_fail"
    else:
        payload = {
            "schema": SCHEMA,
            "task": task["id"],
            "index": task.get("index"),
            "rc": rc,
            "event": "task_done" if rc == 0 else "task_fail",
        }
    progress = task_log_progress_data(manifest, task)
    if progress:
        payload["progress_data"] = progress
    return payload

def run_task_complete_command(
    manifest: dict[str, Any],
    task: dict[str, Any],
    *,
    rc: int,
    command_text: str | None,
    sync: bool,
) -> None:
    if not command_text:
        return
    from .status import run_notify_command

    payload = task_complete_event_payload(manifest, task, rc=rc)
    run_notify_command(command_text, payload, wait=sync)


def task_input_cache_directory(task_input: dict[str, Any]) -> Path | None:
    """Return a deletable content-addressed task-input directory.

    Refuse anything that is not an immediate child of a task-inputs cache root;
    input metadata can contain original source paths and must never make those
    eligible for cleanup.
    """
    # LC0 labeling partitions the source files into disjoint content-addressed
    # bundles, so one task owns one directory. Generic file-set bundles can be
    # shared by concurrent tasks and need a separate reference-counted policy.
    if task_input.get("tree") != "lc0-inventory":
        return None
    value = str(task_input.get("path") or "").strip()
    if not value:
        return None
    path = expand_path(value)
    if path.parent.name != "task-inputs" or not path.name:
        return None
    return path


def cleanup_task_input_dirs(
    local_task: dict[str, Any],
    *,
    coordinator: str | None = None,
) -> None:
    """Remove per-task staged inputs after their consumer has finished."""
    coordinator_host, _manifest_path = parse_coordinator(coordinator or "")
    local_names = {
        socket.gethostname().split(".", 1)[0],
        host_fqdn(socket.gethostname()).split(".", 1)[0],
        "localhost",
        "127.0.0.1",
        "::1",
    }
    coordinator_is_local = not coordinator_host or coordinator_host.split(".", 1)[0] in local_names
    for task_input in task_input_items(local_task):
        path = task_input_cache_directory(task_input)
        if path is None:
            continue
        inventory_source = str(task_input.get("inventory_source") or "").strip()
        if (
            coordinator_is_local
            and inventory_source
            and expand_path(inventory_source) == path
        ):
            continue
        try:
            if path.is_symlink():
                path.unlink(missing_ok=True)
            elif path.is_dir():
                shutil.rmtree(path)
        except OSError as exc:
            print(f"cleanup task input {path}: {exc}", file=sys.stderr)


def lock_dir_for(manifest_path: Path, run_name: str) -> Path:
    """Inside the run's worker-state directory, which `forge del` removes.

    A worker process holds its lock there while it lives; `forge prune`
    leaves a directory alone while any lock in it is held.
    """
    return manifest_path.parent / "worker-state" / (run_name or "unnamed") / "locks"


def acquire_worker_id_lock(manifest_path: Path, run_name: str, worker_id: str) -> Any | None:
    """Hold an exclusive per-(run, worker ID) lock for this process's lifetime."""
    lock_dir = lock_dir_for(manifest_path, run_name)
    lock_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{run_name}--{worker_id}")
    handle = (lock_dir / f"{safe}.lock").open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    handle.seek(0)
    handle.truncate()
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    return handle

def cmd_work(args: argparse.Namespace) -> int:
    os.environ["FORGE_COORDINATOR"] = str(args.coordinator)
    os.environ["FORGE_RUNNER"] = str(script_path())
    os.environ["FORGE_PYTHON"] = sys.executable
    local_manifest_path = expand_path(args.manifest)
    local_manifest_base = load_manifest(local_manifest_path)
    coordinator_manifest = local_manifest_base
    local_manifest = worker_execution_manifest(
        local_manifest_base,
        profile=args.profile,
        worker=args.worker,
        manifest_path=local_manifest_path,
    )
    worker_id = str(getattr(args, "worker_id", "") or args.worker)
    # One process per worker ID and run on this host.  The coordinator may
    # relaunch a worker whose heartbeat went stale while the original is still
    # alive (an overloaded host or dropped SSH connections); without this lock
    # both would claim tasks and the host would be oversubscribed.
    work_lock = acquire_worker_id_lock(local_manifest_path, str(local_manifest_base.get("name") or ""), worker_id)
    if work_lock is None:
        print(f"{worker_id}: another worker process with this ID is running; exiting", flush=True)
        return 0
    # Which coordinator this worker-state belongs to: `forge prune` on another
    # coordinator leaves it alone.
    try:
        coordinator_host, _path = parse_coordinator(str(args.coordinator))
        marker = lock_dir_for(local_manifest_path, str(local_manifest_base.get("name") or "")).parent / "coordinator"
        marker.write_text(f"{coordinator_host or ''}\n", encoding="utf-8")
    except OSError:
        pass
    check_coordinator_cli(args.coordinator)
    check_requirements(local_manifest)
    completed = 0
    failed = 0
    idle_deadline: float | None = None
    task_resources = manifest_task_resources(local_manifest)
    memory_waiting = False
    # Reservations are per worker PID; an exited worker's is ignored.
    cpu_waiting = False

    def wait_for_host(wait: dict[str, Any]) -> bool:
        """Report a process that waits for this host, then wait; False when the run was stopped."""
        response = None
        try:
            response = heartbeat_on_coordinator(
                args.coordinator,
                None,
                args.worker,
                None,
                worker_id=worker_id,
                process_state="idle",
                wait=wait,
            )
        except Exception as exc:
            print(f"{worker_id}: process heartbeat failed: {exc}", file=sys.stderr)
        stopped = (
            bool(response["stop"]) if isinstance(response, dict) and "stop" in response
            else stop_requested_on_coordinator(args.coordinator, lease_seconds=args.lease_seconds)
        )
        if not stopped:
            time.sleep(idle_poll_seconds(response, args.lease_seconds))
        return not stopped

    while args.max_tasks <= 0 or completed < args.max_tasks:
        shortfall = memory_gate_shortfall(task_resources)
        if shortfall is not None:
            if not memory_waiting:
                print(
                    f"{worker_id}: waiting for memory: available={shortfall[0]} MiB "
                    f"required={shortfall[1]} MiB",
                    flush=True,
                )
                memory_waiting = True
            if not wait_for_host({"kind": "memory", "available_mb": shortfall[0], "required_mb": shortfall[1]}):
                break
            continue
        if memory_waiting:
            print(f"{worker_id}: memory available; resuming claims", flush=True)
            memory_waiting = False
        # Timed games need free performance cores: wait while other work on
        # this host is using the cores a new task would need. Fixed work waits
        # for timed games it would take cores from.
        cpu_gate_release()
        busy = cpu_gate_acquire(task_resources)
        if busy is not None:
            if not cpu_waiting:
                print(
                    f"{worker_id}: waiting for free cores: other load={busy['foreign']:.1f} "
                    f"forge={busy['reserved']} need={busy['needed']} perf_cores={busy['capacity']}",
                    flush=True,
                )
                cpu_waiting = True
            if not wait_for_host({"kind": "cores", **{key: busy[key] for key in ("foreign", "reserved", "needed", "capacity")}}):
                break
            continue
        if cpu_waiting:
            print(f"{worker_id}: cores available; resuming claims", flush=True)
            cpu_waiting = False
        claim = claim_from_coordinator(args)
        if claim is not None and claim.get("drained"):
            print(f"{worker_id}: drained; exiting", flush=True)
            break
        if claim is None or not claim.get("task"):
            cpu_gate_release()
            idle_seconds = max(0.0, float(args.idle_seconds))
            if idle_seconds <= 0.0:
                break
            if not (
                claim["work_left"] if claim is not None
                else coordinator_has_claimable_or_active_work(args.coordinator, lease_seconds=args.lease_seconds)
            ):
                break
            if idle_deadline is None:
                idle_deadline = time.monotonic() + idle_seconds
            remaining = idle_deadline - time.monotonic()
            if remaining <= 0.0:
                break
            time.sleep(min(idle_poll_seconds(claim, args.lease_seconds), remaining))
            continue
        idle_deadline = None
        task_id = str(claim["task"])
        claim_payload = claim.get("claim") if isinstance(claim.get("claim"), dict) else {}
        claim_id = str(claim_payload.get("claim_id") or "")
        attempt = task_attempt_from_payload(claim_payload)
        task_attempts = max(0, int(getattr(args, "task_attempts", 1)))
        # Claims include the exact task materialized by adaptive rechunking.
        # Merge that task into the deployed manifest instead of downloading the
        # entire, potentially very large coordinator manifest for every claim.
        claimed_task = claim.get("task_payload")
        if isinstance(claimed_task, dict):
            coordinator_manifest = {
                **coordinator_manifest,
                "tasks": [copy.deepcopy(claimed_task)],
            }
        else:
            # Compatibility with an older coordinator during a rolling update.
            coordinator_manifest = load_coordinator_manifest(args.coordinator)
        local_manifest = worker_execution_manifest(
            coordinator_manifest,
            profile=args.profile,
            worker=args.worker,
            manifest_path=local_manifest_path,
        )
        coordinator_task = find_task(coordinator_manifest, task_id=task_id, index=None)
        local_task = find_task(local_manifest, task_id=task_id, index=None)
        stop_heartbeat = threading.Event()
        cancel_task = threading.Event()
        heartbeat_kwargs = {
            "coordinator": args.coordinator,
            "task_id": task_id,
            "worker": args.worker,
            "worker_id": worker_id,
            "claim_id": claim_id,
            "local_manifest": local_manifest,
            "local_task": local_task,
            "lease_seconds": args.lease_seconds,
            "stop": stop_heartbeat,
            "cancel": cancel_task,
        }
        heartbeat = threading.Thread(target=heartbeat_loop, kwargs=heartbeat_kwargs, daemon=True)
        # Missing from an older coordinator: then look for one, as before.
        coordinator_checkpoint = bool(claim.get("checkpoint", True))
        sync_failed = False
        preempted = False
        error_rc = 1
        try:
            response = heartbeat_on_coordinator(
                args.coordinator,
                task_id,
                args.worker,
                claim_id,
                running=True,
                worker_id=worker_id,
                process_state="running",
            )
            cancel_payload = response.get("cancel") if isinstance(response, dict) else None
            if isinstance(cancel_payload, dict):
                write_json(task_cancel_path(local_manifest, local_task), cancel_payload)
                cancel_task.set()
            heartbeat_kwargs["interval"] = next_heartbeat_interval(response, args.lease_seconds)
            heartbeat.start()
            synced_inputs = sync_task_inputs_from_coordinator(
                args.coordinator,
                coordinator_task,
                local_task,
            )
            if synced_inputs:
                print(f"{task_id}: fetched {synced_inputs} task input bundle(s)", flush=True)
            checkpoint_files = fetch_task_checkpoint(
                args.coordinator,
                task_checkpoint_pairs(local_task, local_manifest, coordinator_task, coordinator_manifest)
                if coordinator_checkpoint else [],
            )
            if checkpoint_files:
                print(f"{task_id}: resuming from checkpoint ({checkpoint_files} file(s))", flush=True)
            rc = run_task(
                local_manifest,
                local_task,
                force=args.force,
                attempt=attempt,
                max_attempts=task_attempts,
                cancel_event=cancel_task,
            )
            if task_preempted(local_manifest, local_task) and not stop_requested_on_coordinator(
                args.coordinator, lease_seconds=args.lease_seconds,
            ):
                # Only this worker was stopped (worker set --force, a host
                # limit): the run goes on, so hand the task back.  A stopped
                # run reports it as usual, which keeps its progress for resume.
                preempted = True
                return_preempted_task(
                    coordinator=args.coordinator,
                    local_manifest=local_manifest,
                    local_task=local_task,
                    coordinator_manifest=coordinator_manifest,
                    coordinator_task=coordinator_task,
                )
                print(f"{task_id}: preempted; returned to the queue", flush=True)
            else:
                run_task_complete_command(
                    local_manifest,
                    local_task,
                    rc=rc,
                    command_text=getattr(args, "task_complete_command", None) or default_task_complete_command(),
                    sync=bool(getattr(args, "task_complete_sync", False)),
                )
                sync_task_result(
                    coordinator=args.coordinator,
                    coordinator_manifest=coordinator_manifest,
                    local_manifest=local_manifest,
                    coordinator_task=coordinator_task,
                    local_task=local_task,
                    worker=args.worker,
                    worker_id=worker_id,
                    claim_id=claim_id,
                    coordinator_manifest_sha256=str(
                        claim_payload.get("manifest_sha256") or ""
                    ) or None,
                    coordinator_checkpoint=coordinator_checkpoint,
                )
        except SystemExit as exc:
            sync_failed = True
            failed += 1
            if isinstance(exc.code, int):
                error_rc = exc.code
            print(f"{task_id}: worker failed: {exc}", file=sys.stderr)
        except Exception as exc:
            sync_failed = True
            failed += 1
            print(f"{task_id}: sync failed: {exc}", file=sys.stderr)
        finally:
            stop_heartbeat.set()
            if heartbeat.ident is not None:  # not started when the task's start was refused
                heartbeat.join(timeout=5)
            cleanup_task_input_dirs(local_task, coordinator=args.coordinator)
            try:
                release_on_coordinator(
                    args.coordinator,
                    task_id,
                    worker=args.worker,
                    claim_id=claim_id,
                )
            except Exception as exc:
                print(f"{task_id}: release failed: {exc}", file=sys.stderr)
        if preempted:
            # Told to stop mid-task: the claim is released, so the task runs
            # again elsewhere (resuming from its checkpoint); do not claim more.
            break
        if sync_failed:
            if args.max_tasks > 0:
                return error_rc
            time.sleep(WORK_IDLE_POLL_SECONDS)
            continue
        completed += 1
        if rc != 0:
            retryable = (
                task_attempts > attempt
                and not args.fail_fast
                and rc not in {124, 130, 143}
            )
            if retryable:
                print(f"{task_id}: attempt {attempt}/{task_attempts} failed rc={rc}; retry pending")
            else:
                failed += 1
            if args.fail_fast or rc in {124, 130, 143} or (args.retry_failed and task_attempts <= 1):
                return rc

    try:
        heartbeat_on_coordinator(
            args.coordinator,
            None,
            args.worker,
            None,
            worker_id=worker_id,
            process_state="stopped",
        )
    except Exception as exc:
        print(f"{worker_id}: process heartbeat failed: {exc}", file=sys.stderr)
    cpu_gate_release()
    print(f"worker={worker_id} completed={completed} failed={failed}")
    return 0 if failed == 0 else 1

def cmd_doctor(args: argparse.Namespace) -> int:
    manifest = apply_profile(load_manifest(expand_path(args.manifest)), args.profile)
    if not bool(getattr(args, "skip_requirements", False)):
        check_requirements(manifest)

    for cmd in ["ssh", "rsync"]:
        if shutil.which(cmd) is None:
            raise SystemExit(f"required command not found: {cmd}")

    if args.role == "coordinator" and args.notify_command:
        command = shlex.split(args.notify_command)
        if not command:
            raise SystemExit("--notify-command is empty")
        if shutil.which(command[0]) is None:
            raise SystemExit(f"notify command not found: {command[0]}")
    if getattr(args, "coordinator", None):
        check_coordinator_cli(str(args.coordinator))
    print("ok")
    return 0

def cmd_heartbeat(args: argparse.Namespace) -> int:
    manifest = load_manifest(expand_path(args.manifest))
    worker_id = str(getattr(args, "worker_id", "") or "").strip()
    process_state = str(getattr(args, "process_state", "") or "").strip()
    process_payload = None
    wait = None
    if getattr(args, "wait_json", None):
        try:
            wait = json.loads(args.wait_json)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--wait-json is not valid JSON: {exc}") from exc
        if not isinstance(wait, dict):
            raise SystemExit("--wait-json must be a JSON object")
    if worker_id and process_state:
        process_payload = update_worker_process_heartbeat(
            manifest,
            worker=args.worker,
            worker_id=worker_id,
            process_state=process_state,
            wait=wait,
        )
    if not args.task:
        if process_payload is None:
            raise SystemExit("heartbeat requires --task or --worker-id with --process-state")
        if getattr(args, "json", False):
            print(json.dumps({
                "task": None,
                "process": process_payload,
                "stop": stop_requested(manifest),
                "interval_s": run_heartbeat_interval_seconds(manifest),
            }, sort_keys=True))
        else:
            print(worker_id)
        return 0
    task = find_task(manifest, task_id=args.task, index=None)
    progress_data = None
    if args.progress_json:
        try:
            progress_data = json.loads(args.progress_json)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--progress-json is not valid JSON: {exc}") from exc
        if not isinstance(progress_data, dict):
            raise SystemExit("--progress-json must be a JSON object")
    update_claim_heartbeat(
        manifest,
        task,
        worker=args.worker,
        claim_id=args.claim_id,
        progress_data=progress_data,
        running=bool(args.running),
    )
    cancel_payload = task_cancel_payload(manifest, task)
    if getattr(args, "json", False):
        print(json.dumps({
            "task": task["id"],
            "cancel": cancel_payload,
            "process": process_payload,
            "interval_s": run_heartbeat_interval_seconds(manifest),
        }, sort_keys=True))
    else:
        print(task["id"])
    return 0
