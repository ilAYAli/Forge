"""The coordinator's gate for worker SSH keys.

A worker's key in the coordinator's ~/.ssh/authorized_keys is pinned to

    restrict,command="<forge> gate --worker NAME --mode audit|enforce" <key>

so whatever the worker asks to run arrives here in SSH_ORIGINAL_COMMAND and
only Forge's worker protocol gets through:

* ``forge`` worker subcommands (claim, release, heartbeat, status --json, ...),
  sent in the exact form ``remote_forge_command`` builds;
* ``rsync`` inside the runs directory, or inside a path a run's manifest
  declares (task inputs to read, output directories to write), run through
  rrsync so rsync's own options cannot reach outside it;
* the distributed-training launch barrier under /tmp;
* Git fetches (git-upload-pack, read-only) of repositories under the
  directories listed in the config key ``gate_git_fetch``.

Everything else, including a shell and ``forge`` commands typed on a worker
(coordinator dispatch, ``forge sh``), is refused. In audit mode nothing is
refused: every request runs as before and the would-be decision is logged, so
the rules can be checked against real traffic before they are enforced.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import json
import os
import re
import shlex
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import cache_dir, load_config
from .core import expand_path, runs_dir, script_path

# Subcommands a worker's task loop sends to the coordinator.
WORKER_SUBCOMMANDS = {
    "claim",
    "release",
    "heartbeat",
    "status",
    "version",
    "spsa-next",
    "spsa-submit",
    "coordinator-files",
}

BARRIER_DIR = r"/tmp/forge-distributed-train-[A-Za-z0-9._+-]+"
BARRIER_COMMANDS = (
    re.compile(rf"mkdir -p ({BARRIER_DIR}); touch \1/[A-Za-z0-9._-]+\.ready"),
    re.compile(rf"find {BARRIER_DIR} -maxdepth 1 -type f \| wc -l"),
)

# Config key (coordinator's ~/.config/forge/config.yml): directories whose Git
# repositories worker keys may fetch from (git-upload-pack; never push).
GIT_FETCH_KEY = "gate_git_fetch"

LOG_NAME = "gate.log"
# A full log becomes gate.log.1, replacing the one before.
LOG_MAX_BYTES = 5_000_000
ROOTS_CACHE_NAME = "gate-roots.json"


@dataclass
class Decision:
    allowed: bool
    kind: str
    reason: str
    # How enforce mode runs an allowed request.
    argv: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class Roots:
    read: list[str]
    write: list[str]


def real_path(value: str) -> str:
    """The real path of ``value``, resolving symlinks in the part that exists."""
    return os.path.realpath(os.path.normpath(value))


def under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _manifest_paths(runs: Path) -> list[Path]:
    return sorted(runs.glob("*/manifest.json"))


def _fingerprint(paths: list[Path]) -> list[list[Any]]:
    result = []
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            continue
        result.append([str(path), stat.st_mtime_ns, stat.st_size])
    return result


def _manifest_roots(path: Path, runs_real: str) -> Roots:
    """The paths outside ``runs_real`` that one manifest declares."""
    from .tasks import task_checkpoint_paths, task_outputs

    read: set[str] = set()
    write: set[str] = set()
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Roots(read=[], write=[])
    for task in manifest.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        for item in task.get("inputs") or []:
            if not isinstance(item, dict):
                continue
            for key in ("source", "inventory_source", "path"):
                value = str(item.get(key) or "")
                if value:
                    read.add(real_path(str(expand_path(value))))
        try:
            outputs = [*task_outputs(task, manifest), *task_checkpoint_paths(task, manifest)]
        except (SystemExit, Exception):
            outputs = []
        for output in outputs:
            write.add(real_path(str(output.parent)))
    # Nearly every output is inside the runs directory, which is allowed as a
    # whole; keeping those would make each request parse megabytes of cache.
    return Roots(
        read=sorted(p for p in read if not under(p, runs_real) and p != "/"),
        write=sorted(p for p in write if not under(p, runs_real) and p != "/"),
    )


def _cached_roots(cache: Path) -> dict[str, Any]:
    try:
        entries = json.loads(cache.read_text(encoding="utf-8"))["manifests"]
        return entries if isinstance(entries, dict) else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _current(entries: dict[str, Any], fingerprint: list[list[Any]]) -> bool:
    return len(entries) == len(fingerprint) and all(
        (entries.get(path) or {}).get("stat") == [mtime, size] for path, mtime, size in fingerprint
    )


def _refresh_roots(runs: Path, cache: Path) -> dict[str, Any]:
    runs_real = real_path(str(runs))
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix(".lock").open("a") as lock:
        # Hundreds of workers log in at once when a run starts. Without the
        # lock each login parses the manifests itself and memory runs out.
        fcntl.flock(lock, fcntl.LOCK_EX)
        fingerprint = _fingerprint(_manifest_paths(runs))
        old = _cached_roots(cache)
        if _current(old, fingerprint):
            return old
        entries: dict[str, Any] = {}
        for path, mtime, size in fingerprint:
            entry = old.get(path)
            if not entry or entry.get("stat") != [mtime, size]:
                roots = _manifest_roots(Path(path), runs_real)
                entry = {"stat": [mtime, size], "read": roots.read, "write": roots.write}
            entries[path] = entry
        partial = cache.with_suffix(".tmp")
        try:
            partial.write_text(json.dumps({"manifests": entries}), encoding="utf-8")
            partial.replace(cache)
        except OSError:
            pass  # A full disk must not make the gate refuse every worker.
        return entries


def declared_roots(runs: Path) -> Roots:
    """Paths outside the runs directory that a run's manifest declares.

    Task inputs are readable and the directories of task outputs and
    checkpoints are writable. Cached per manifest by its size and mtime.
    """
    cache = cache_dir() / ROOTS_CACHE_NAME
    entries = _cached_roots(cache)
    if not _current(entries, _fingerprint(_manifest_paths(runs))):
        entries = _refresh_roots(runs, cache)
    return Roots(
        read=sorted({p for entry in entries.values() for p in entry["read"]}),
        write=sorted({p for entry in entries.values() for p in entry["write"]}),
    )


def allowed_roots(runs: Path | None = None) -> Roots:
    runs = runs or runs_dir()
    runs_real = real_path(str(runs))
    extra = declared_roots(runs)
    return Roots(read=[runs_real, *extra.read], write=[runs_real, *extra.write])


def root_for(path: str, roots: list[str]) -> str | None:
    """The longest allowed root holding ``path``, judged by its real path."""
    if ".." in Path(path).parts:
        return None
    resolved = real_path(path)
    best = None
    for root in roots:
        if under(resolved, root) and (best is None or len(root) > len(best)):
            best = root
    return best


def check_paths(paths: list[str], *, write: bool, roots: Roots | None = None) -> str | None:
    """None if every path is allowed; otherwise the first refused path."""
    roots = roots or allowed_roots()
    allowed = roots.write if write else roots.read
    for path in paths:
        expanded = os.path.expanduser(path)
        if not os.path.isabs(expanded) or root_for(expanded, allowed) is None:
            return path
    return None


def _forge_args(command: str) -> list[str] | None:
    from .tasks import remote_forge_command_prefix

    prefix = remote_forge_command_prefix()
    if not command.startswith(prefix):
        return None
    try:
        return shlex.split(command[len(prefix):])
    except ValueError:
        return None


def _option(args: list[str], name: str) -> str | None:
    for index, item in enumerate(args):
        if item == name and index + 1 < len(args):
            return args[index + 1]
        if item.startswith(name + "="):
            return item.split("=", 1)[1]
    return None


def decide_forge(args: list[str], roots: Roots) -> Decision:
    if not args:
        return Decision(False, "forge", "no subcommand")
    sub = args[0]
    if sub not in WORKER_SUBCOMMANDS:
        return Decision(False, "forge", f"forge {sub} is not a worker command")
    if sub == "status" and "--json" not in args:
        return Decision(False, "forge", "forge status is allowed only with --json")
    manifest = _option(args, "--manifest")
    if manifest is not None and check_paths([manifest], write=False, roots=roots) is not None:
        return Decision(False, "forge", f"manifest outside the runs directory: {manifest}")
    argv = [sys.executable, str(script_path()), *args]
    return Decision(True, "forge", f"forge {sub}", argv=argv)


def decide_rsync(argv: list[str], command: str, roots: Roots) -> Decision:
    if len(argv) < 3 or argv[1] != "--server":
        return Decision(False, "rsync", "not an rsync server command")
    sender = "--sender" in argv
    try:
        dot = argv.index(".", 2)
    except ValueError:
        return Decision(False, "rsync", "no path arguments")
    paths = argv[dot + 1:]
    if not paths:
        return Decision(False, "rsync", "no path arguments")
    allowed = roots.read if sender else roots.write
    chosen = None
    rewritten = []
    for index, path in enumerate(paths):
        if path.startswith("~/"):
            path = paths[index] = os.path.expanduser(path)
        if not os.path.isabs(path):
            return Decision(False, "rsync", f"relative path {path}")
        root = root_for(path, allowed)
        if root is None:
            return Decision(False, "rsync", f"{'read' if sender else 'write'} outside allowed paths: {path}")
        if chosen is not None and root != chosen:
            return Decision(False, "rsync", "paths under different roots")
        chosen = root
        resolved = real_path(path)
        rewritten.append(resolved + ("/" if path.endswith("/") and not resolved.endswith("/") else ""))
    assert chosen is not None
    original = " ".join(shlex.quote(item) for item in [*argv[: dot + 1], *rewritten])
    rrsync = ["rrsync", "-ro" if sender else "-wo", "-absolute", "-no-del", "-no-lock", chosen]
    return Decision(
        True,
        "rsync",
        f"rsync {'read' if sender else 'write'} under {chosen}",
        argv=rrsync,
        env={"SSH_ORIGINAL_COMMAND": original},
    )


def git_fetch_roots(config: dict[str, Any] | None = None) -> list[str]:
    config = config if config is not None else load_config()
    value = config.get(GIT_FETCH_KEY) or []
    if isinstance(value, str):
        value = [value]
    return [real_path(str(expand_path(str(item)))) for item in value if str(item).strip()]


def decide_git_fetch(argv: list[str]) -> Decision:
    if len(argv) != 2:
        return Decision(False, "git", "git-upload-pack takes one repository path")
    path = argv[1]
    if path.startswith("~/"):
        path = os.path.expanduser(path)
    elif not os.path.isabs(path):
        path = os.path.join(os.path.expanduser("~"), path)  # ssh Git paths are relative to $HOME
    root = root_for(path, git_fetch_roots())
    if root is None:
        return Decision(False, "git", f"git fetch outside {GIT_FETCH_KEY}: {argv[1]}")
    return Decision(True, "git", f"git fetch under {root}", argv=["git-upload-pack", real_path(path)])


def decide(command: str, roots: Roots | None = None) -> Decision:
    command = command.strip()
    if not command:
        return Decision(False, "shell", "interactive login")
    if command.startswith("env ") and "FORGE_COORDINATOR_DISPATCH=1" in command:
        return Decision(False, "dispatch", "commands typed on a worker are not accepted from worker keys")
    for pattern in BARRIER_COMMANDS:
        if pattern.fullmatch(command):
            return Decision(True, "barrier", "distributed-training barrier", argv=["/bin/sh", "-c", command])
    roots = roots or allowed_roots()
    args = _forge_args(command)
    if args is not None:
        return decide_forge(args, roots)
    try:
        argv = shlex.split(command)
    except ValueError:
        return Decision(False, "shell", "unparsable command")
    if argv and argv[0] == "rsync":
        return decide_rsync(argv, command, roots)
    if argv and argv[0] == "git-upload-pack":
        return decide_git_fetch(argv)
    return Decision(False, "shell", f"not a Forge worker request: {argv[0] if argv else command}")


def log_decision(worker: str, mode: str, command: str, decision: Decision, error: str | None = None) -> None:
    """Record a refusal, and in audit mode every request.

    Workers send millions of allowed requests, which say nothing once the gate
    enforces its rules.
    """
    if decision.allowed and mode == "enforce" and not error:
        return
    record = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "worker": worker,
        "mode": mode,
        "allowed": decision.allowed,
        "kind": decision.kind,
        "reason": decision.reason,
        "command": command[:600],
    }
    if error:
        record["error"] = error
    try:
        path = cache_dir() / LOG_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists() and path.stat().st_size >= LOG_MAX_BYTES:
                path.replace(path.with_name(path.name + ".1"))
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError:
        pass


def cmd_gate(args: argparse.Namespace) -> int:
    from .capacity import prefer_oom_kill

    prefer_oom_kill()  # Kept across exec, so it covers the request itself too.
    command = os.environ.get("SSH_ORIGINAL_COMMAND", "")
    worker = str(args.worker)
    mode = str(args.mode)
    try:
        decision = decide(command)
        error = None
    except Exception as exc:  # The gate must never crash open in enforce mode.
        decision = Decision(False, "error", "gate error")
        error = f"{type(exc).__name__}: {exc}"
    log_decision(worker, mode, command, decision, error)
    if mode == "audit":
        # Run exactly what was asked, as before the gate existed.
        if not command.strip():
            print("forge gate: no interactive logins with a worker key", file=sys.stderr)
            return 1
        os.execv("/bin/sh", ["/bin/sh", "-c", command])
    if not decision.allowed:
        print(f"forge gate: refused ({decision.reason})", file=sys.stderr)
        return 1
    env = {**os.environ, **decision.env}
    os.execvpe(decision.argv[0], decision.argv, env)
    return 1  # not reached


FILE_OPS = {"exists": False, "cat": False, "mkdir": True, "rm": True, "put": True}


def cmd_coordinator_files(args: argparse.Namespace) -> int:
    """File operations a worker needs on the coordinator, limited to the gate's paths."""
    op = str(args.op)
    # Forge's argument handling turns paths under $HOME into ~/...; expand them back.
    paths = [os.path.expanduser(str(path)) for path in args.paths]
    refused = check_paths(paths, write=FILE_OPS[op])
    if refused is not None:
        print(f"coordinator-files: {op} refused outside the runs directory and declared paths: {refused}", file=sys.stderr)
        return 1
    if op == "exists":
        for path in paths:
            if Path(path).is_file():
                print(path)
    elif op == "cat":
        if len(paths) != 1:
            print("coordinator-files: cat takes one path", file=sys.stderr)
            return 1
        sys.stdout.write(Path(paths[0]).read_text(encoding="utf-8"))
    elif op == "mkdir":
        for path in paths:
            Path(path).mkdir(parents=True, exist_ok=True)
    elif op == "rm":
        for path in paths:
            Path(path).unlink(missing_ok=True)
    elif op == "put":
        return put_files([Path(path) for path in paths], sys.stdin.read())
    return 0


def put_files(paths: list[Path], text: str) -> int:
    """Write the files a worker sent on stdin, a JSON list of base64 contents, in order.

    Each file appears complete or not at all, so a reader of a result marker,
    sent last, finds the outputs it speaks of.
    """
    try:
        contents = [base64.b64decode(item, validate=True) for item in json.loads(text)]
    except (TypeError, ValueError):
        contents = []
    if len(contents) != len(paths):
        print("coordinator-files: put needs the contents of every file on stdin", file=sys.stderr)
        return 1
    for path, content in zip(paths, contents):
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            partial.write_bytes(content)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    return 0


# --- Administration: run on the coordinator (commands typed elsewhere are dispatched there).

GATE_ENTRY = re.compile(
    r'^restrict,command="(?P<forge>[^"]*?) gate(?:-serve)? --worker (?P<worker>\S+) --mode (?P<mode>audit|enforce)" (?P<key>.+)$'
)
WORKER_KEY = "~/.ssh/forge_worker"


def authorized_keys_path() -> Path:
    return Path(os.path.expanduser("~/.ssh/authorized_keys"))


def forge_executable() -> str:
    link = Path(os.path.expanduser("~/.local/bin/forge"))
    return str(link) if link.exists() else str(script_path())


def gate_entry(worker: str, mode: str, key: str) -> str:
    return f'restrict,command="{forge_executable()} gate-serve --worker {worker} --mode {mode}" {key}'


def read_authorized_keys() -> list[str]:
    path = authorized_keys_path()
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def write_authorized_keys(lines: list[str]) -> None:
    path = authorized_keys_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.exists():
        backup = path.with_name(path.name + ".forge-bak")
        backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        backup.chmod(0o600)
    temp = path.with_name(path.name + ".forge-tmp")
    temp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    temp.chmod(0o600)
    os.replace(temp, path)


def gated_workers(lines: list[str] | None = None) -> list[dict[str, str]]:
    result = []
    for line in read_authorized_keys() if lines is None else lines:
        match = GATE_ENTRY.match(line.strip())
        if match:
            result.append(match.groupdict())
    return result


def coordinator_name() -> str:
    from .config import default_coordinator_host
    import socket

    return default_coordinator_host() or socket.gethostname().split(".")[0]


def unrestricted_fingerprints(lines: list[str]) -> set[str]:
    """Fingerprints of keys this host accepts without the gate."""
    import subprocess
    import tempfile

    plain = [line for line in lines if line.strip() and not line.startswith("#") and not GATE_ENTRY.match(line.strip())]
    if not plain:
        return set()
    with tempfile.NamedTemporaryFile("w", delete=False) as handle:
        handle.write("\n".join(plain) + "\n")
        name = handle.name
    try:
        result = subprocess.run(["ssh-keygen", "-lf", name], capture_output=True, text=True, check=False)
    finally:
        os.unlink(name)
    return {line.split()[1] for line in result.stdout.splitlines() if len(line.split()) > 1}


def _worker_setup_script(worker: str, coordinator: str) -> str:
    block = (
        "# Forge: reach the coordinator with this host's own key, which the coordinator\n"
        "# lets make only Forge requests (forge gate). Must stay first: ssh offers keys\n"
        "# in the order the config lists them.\n"
        f"Host {coordinator}\n"
        f"    IdentityFile {WORKER_KEY}\n"
        "    IdentitiesOnly yes\n\n"
        "Host *\n"
    )
    return (
        "set -e; umask 077; mkdir -p ~/.ssh; "
        f"[ -f {WORKER_KEY} ] || ssh-keygen -q -t ed25519 -N '' -C {shlex.quote('forge-worker@' + worker)} -f {WORKER_KEY}; "
        "python3 - <<'PY'\n"
        "from pathlib import Path\n"
        "p = Path.home() / '.ssh' / 'config'\n"
        "s = p.read_text() if p.exists() else ''\n"
        f"if 'forge_worker' not in s:\n"
        f"    p.write_text({block!r} + s)\n"
        "    p.chmod(0o600)\n"
        "PY\n"
        "echo '--keys--'; "
        "for f in ~/.ssh/*; do [ -f \"$f\" ] || continue; head -1 \"$f\" 2>/dev/null | grep -q 'PRIVATE KEY' || continue; "
        "printf '%s %s\\n' \"$(ssh-keygen -lf \"$f\" 2>/dev/null | awk '{print $2}')\" \"${f##*/}\"; done; "
        "echo '--pub--'; cat " + WORKER_KEY + ".pub"
    )


def _ssh(host: str, script: str):
    import subprocess

    from .core import SSH_OPTS

    return subprocess.run(["ssh", *SSH_OPTS, host, script], capture_output=True, text=True, check=False)


def gate_add(host: str, mode: str) -> int:
    from .tasks import remote_forge_command

    coordinator = coordinator_name()
    setup = _ssh(host, _worker_setup_script(host, coordinator))
    if setup.returncode != 0 or "--pub--" not in setup.stdout:
        print(f"{host}: setup failed: {(setup.stderr or setup.stdout).strip()[-300:]}", file=sys.stderr)
        return 1
    keys_part, pub_part = setup.stdout.split("--pub--", 1)
    key = pub_part.strip().splitlines()[-1].strip()
    held = [line.split(None, 1) for line in keys_part.split("--keys--", 1)[-1].strip().splitlines() if line.strip()]

    lines = read_authorized_keys()
    key_body = " ".join(key.split()[:2])
    kept = []
    for line in lines:
        match = GATE_ENTRY.match(line.strip())
        if match and match["worker"] == host:
            continue
        if key_body and key_body in line:
            continue
        kept.append(line)
    kept.append(gate_entry(host, mode, key))
    write_authorized_keys(kept)

    probe = shlex.join(["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
                        coordinator, remote_forge_command(["version", "--json"])])
    check = _ssh(host, probe)
    ok = check.returncode == 0
    print(f"{host}: gated ({mode}); {'test request ok' if ok else 'TEST REQUEST FAILED: ' + (check.stderr or check.stdout).strip()[-200:]}")

    open_keys = unrestricted_fingerprints(kept)
    for fingerprint, name in (item for item in held if len(item) == 2):
        if fingerprint in open_keys:
            print(f"{host}: warning: ~/.ssh/{name} logs into this coordinator without the gate; "
                  "remove it from the worker, or the gate protects nothing", file=sys.stderr)
    return 0 if ok else 1


def gate_set_mode(hosts: list[str], mode: str) -> int:
    lines = read_authorized_keys()
    known = {entry["worker"] for entry in gated_workers(lines)}
    unknown = [host for host in hosts if host not in known]
    if unknown:
        print(f"not gated: {', '.join(unknown)}", file=sys.stderr)
        return 1
    result = []
    for line in lines:
        match = GATE_ENTRY.match(line.strip())
        if match:
            target = mode if (not hosts or match["worker"] in hosts) else match["mode"]
            line = gate_entry(match["worker"], target, match["key"])
        result.append(line)
    write_authorized_keys(result)
    for entry in gated_workers(result):
        print(f"{entry['worker']}: {entry['mode']}")
    return 0


def gate_remove(host: str) -> int:
    lines = read_authorized_keys()
    kept = [line for line in lines if not ((m := GATE_ENTRY.match(line.strip())) and m["worker"] == host)]
    if len(kept) == len(lines):
        print(f"{host}: not gated", file=sys.stderr)
        return 1
    write_authorized_keys(kept)
    print(f"{host}: removed; its key can no longer log in here")
    return 0


def read_log(since: float | None = None) -> list[dict[str, Any]]:
    path = cache_dir() / LOG_NAME
    rows = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        return []
    if since is not None:
        cutoff = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(since))
        rows = [row for row in rows if str(row.get("time", ""))[:19] >= cutoff]
    return rows


def gate_list() -> int:
    entries = gated_workers()
    if not entries:
        print("no gated workers")
        return 0
    refused: dict[str, int] = {}
    for row in read_log(time.time() - 86400):
        if not row.get("allowed"):
            refused[str(row.get("worker"))] = refused.get(str(row.get("worker")), 0) + 1
    for entry in entries:
        count = refused.get(entry["worker"], 0)
        note = f"  {count} refused in the last 24h (forge gate log --refused)" if count else ""
        print(f"{entry['worker']:<12} {entry['mode']:<8}{note}")
    return 0


def gate_log(refused_only: bool, count: int) -> int:
    rows = read_log()
    if refused_only:
        rows = [row for row in rows if not row.get("allowed")]
    for row in rows[-count:]:
        verdict = "allowed" if row.get("allowed") else ("REFUSED" if row.get("mode") == "enforce" else "would refuse")
        print(f"{str(row.get('time', ''))[:19]}  {row.get('worker', ''):<10} {verdict:<12} {row.get('reason', '')}")
        if not row.get("allowed"):
            print(f"    {str(row.get('command', ''))[:200]}")
    return 0


def cmd_gate_admin(args: argparse.Namespace) -> int:
    action = getattr(args, "gate_action", None)
    if action is None:
        if getattr(args, "worker", None):  # old authorized_keys entries: forge gate --worker W --mode M
            return cmd_gate(args)
        return gate_list()
    if action == "add":
        return max(gate_add(host, "audit" if args.audit else "enforce") for host in args.hosts)
    if action == "remove":
        return max(gate_remove(host) for host in args.hosts)
    if action in ("enforce", "audit"):
        return gate_set_mode(list(args.hosts), action)
    if action == "list":
        return gate_list()
    if action == "log":
        return gate_log(bool(args.refused), int(args.lines))
    return 1


def add_gate_parser(sub: Any, formatter: Any) -> None:
    gate = sub.add_parser(
        "gate",
        help="Restrict what workers' SSH keys may do on the coordinator.",
        formatter_class=formatter,
        description=(
            "Give each worker its own SSH key that the coordinator accepts only for Forge's own "
            "requests: no shell, no other files.\n\n"
            "Examples:\n"
            "  forge gate add worker1            set worker1 up with a restricted key\n"
            "  forge gate list                   restricted workers and their mode\n"
            "  forge gate log --refused          requests that were refused\n"
            "  forge gate audit worker1          log only, refuse nothing (troubleshooting)\n"
            "  forge gate enforce worker1        refuse again\n"
            "  forge gate remove worker1         the worker's key can no longer log in"
        ),
    )
    gate.add_argument("--worker", help=argparse.SUPPRESS)
    gate.add_argument("--mode", choices=("audit", "enforce"), default="enforce", help=argparse.SUPPRESS)
    actions = gate.add_subparsers(dest="gate_action")
    add = actions.add_parser("add", help="Set workers up with a restricted key.")
    add.add_argument("hosts", nargs="+")
    add.add_argument("--audit", action="store_true", help="Start in audit mode: log only, refuse nothing.")
    remove = actions.add_parser("remove", help="Stop accepting workers' restricted keys.")
    remove.add_argument("hosts", nargs="+")
    for name, text in (("enforce", "Refuse everything but Forge's requests (default)."),
                       ("audit", "Log only, refuse nothing.")):
        action = actions.add_parser(name, help=f"{text} All restricted workers if none are named.")
        action.add_argument("hosts", nargs="*")
    actions.add_parser("list", help="Restricted workers, their mode and recent refusals.")
    log = actions.add_parser("log", help="Recent refusals, and every request of workers in audit mode.")
    log.add_argument("--refused", action="store_true", help="Only refused requests.")
    log.add_argument("-n", "--lines", type=int, default=20)
    gate.set_defaults(func=cmd_gate_admin)

    serve = sub.add_parser("gate-serve", help=argparse.SUPPRESS, formatter_class=formatter)
    serve.add_argument("--worker", required=True)
    serve.add_argument("--mode", choices=("audit", "enforce"), default="enforce")
    serve.set_defaults(func=cmd_gate)

    files = sub.add_parser(
        "coordinator-files",
        help="File operations workers run on the coordinator (inside the runs directory).",
        formatter_class=formatter,
    )
    files.add_argument("op", choices=sorted(FILE_OPS))
    files.add_argument("paths", nargs="+")
    files.set_defaults(func=cmd_coordinator_files)
