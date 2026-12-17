"""``forge move RUN HOST``: move a GPU training to another host and keep the run.

A training's checkpoints live in the NNUE checkout of the host it runs on, and
its task is pinned there (see ``tasks.task_pins_to_host``).  Moving it means:
wait until the new host's GPU is free (``--wait``), stop the trainer (after its
next checkpoint with ``--at-checkpoint``), copy the training's folder with only
its newest checkpoint to the new host, point the pin and the run's workers at
that host, and resume.  The trainer continues after the copied checkpoint.
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .core import RSYNC_SSH, SSH_OPTS, epoch, now, read_json, run_dir_for_name, script_path, write_json
from .manifest import load_manifest

CHECKPOINT_GLOB = "*-[0-9]*"
POLL_SECONDS = 60.0


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} move: {message}", flush=True)


def home_relative(path: str) -> str:
    """rsync and ssh run in the remote home: ``~/x`` becomes ``x``."""
    return path[2:] if path.startswith("~/") else path


def ssh(host: str, script: str, *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["ssh", *SSH_OPTS, host, script], capture_output=True, text=True, timeout=timeout,
                          check=False)


def training_parameters(manifest: dict[str, Any]) -> dict[str, str]:
    template = manifest.get("template") if isinstance(manifest.get("template"), dict) else {}
    params = template.get("parameters") if isinstance(template.get("parameters"), dict) else {}
    training = str(params.get("training") or "").strip()
    if not training:
        raise SystemExit(f"{manifest.get('name')}: not a training run (no training parameter)")
    return {
        "training": training,
        "repo": home_relative(str(params.get("nnue_repo") or "~/code/chess/nnue")),
        "build": str(params.get("build") or ""),
        "arch": str(params.get("arch") or ""),
    }


def files_to_copy(source: str, params: dict[str, str]) -> list[str]:
    """Paths relative to the checkout: the training folder without old checkpoints, plus outside build/arch."""
    folder = f"runs/{params['training']}"
    script = (
        f"cd {shlex.quote(params['repo'])} && test -d {shlex.quote(folder)} && "
        f"for item in {shlex.quote(folder)}/*; do [ \"${{item##*/}}\" = checkpoints ] || echo \"$item\"; done; "
        f"ls -d {shlex.quote(folder)}/checkpoints/{CHECKPOINT_GLOB} 2>/dev/null | sort -V | tail -n 1; "
        # Checkpoints without a superbatch number (init/ of a continued run) are needed too.
        f"for item in {shlex.quote(folder)}/checkpoints/*; do "
        "case \"${item##*/}\" in *-[0-9]*) ;; *) [ -e \"$item\" ] && echo \"$item\";; esac; done"
    )
    result = ssh(source, script)
    if result.returncode != 0:
        raise SystemExit(f"{source}: cannot list {params['repo']}/{folder}: {result.stderr.strip() or 'missing'}")
    paths = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    for extra in (params["build"], params["arch"]):
        if extra and not extra.startswith(folder + "/") and extra not in paths:
            paths.append(extra)
    return paths


def newest_checkpoint(host: str, params: dict[str, str]) -> str:
    folder = f"runs/{params['training']}/checkpoints"
    result = ssh(host, f"cd {shlex.quote(params['repo'])} && ls -d {shlex.quote(folder)}/{CHECKPOINT_GLOB} "
                       "2>/dev/null | sort -V | tail -n 1")
    return result.stdout.strip()


def copy_training(source: str, target: str, params: dict[str, str], staging: Path) -> None:
    """Copy through the coordinator: the hosts need not reach each other."""
    paths = files_to_copy(source, params)
    checkpoint = next((path for path in paths if "/checkpoints/" in path), None)
    if checkpoint is None:
        raise SystemExit(f"{source}: runs/{params['training']} has no checkpoint to continue from")
    log(f"copying {len(paths)} item(s) from {source} to {target}, checkpoint {checkpoint.rsplit('/', 1)[-1]}")
    staging.mkdir(parents=True, exist_ok=True)
    shell = RSYNC_SSH
    repo = params["repo"].rstrip("/")
    sources = [f"{source}:{repo}/./{path}" for path in paths]
    for command in (
        ["rsync", "-a", "--relative", "-e", shell, *sources, str(staging) + "/"],
        ["rsync", "-a", "-e", shell, str(staging) + "/", f"{target}:{repo}/"],
    ):
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise SystemExit(f"copy failed: {result.stderr.strip() or result.stdout.strip()}")


def other_run_holding(host: str, run_name: str) -> str | None:
    """Another run that has taken ``host`` (a GPU training on it), if any."""
    from .holds import RUN_OWNER_PREFIX, active_owned_holds, expire_holds

    expire_holds()
    for owner in active_owned_holds().get(host, {}):
        if owner.startswith(RUN_OWNER_PREFIX) and owner[len(RUN_OWNER_PREFIX):] != run_name:
            return owner[len(RUN_OWNER_PREFIX):]
    return None


def forge(*args: str) -> int:
    return subprocess.run([sys.executable, str(script_path()), *args], stdin=subprocess.DEVNULL,
                          check=False).returncode


def cmd_move(args: argparse.Namespace) -> int:
    from .tasks import task_pin_path, task_pinned_host, task_pins_to_host
    from .workers import (
        default_workers_path, load_workers, resolve_run_workers_payload, run_active_task_count, worker_host,
        workers_payload_from_records,
    )
    from .capacity import record_has_gpu

    run_name = Path(str(args.run)).name
    run_dir = run_dir_for_name(run_name)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"{run_name}: no such run")
    manifest = load_manifest(manifest_path)
    tasks = manifest.get("tasks") or []
    if not task_pins_to_host(manifest) or len(tasks) != 1:
        raise SystemExit(f"{run_name}: only a GPU training run (one task) can move")
    task = tasks[0]
    params = training_parameters(manifest)
    target = str(args.host).strip()
    records = {worker_host(record): record for record in load_workers(default_workers_path())}
    if target not in records:
        raise SystemExit(f"{target}: not in the workers file")
    if not record_has_gpu(records[target]):
        raise SystemExit(f"{target}: has no gpu in its resources")
    source = task_pinned_host(manifest, task) or str(task.get("claim_worker") or "").strip()
    if not source:
        snapshot = read_json(run_dir / "workers.json").get("workers") or []
        hosts = [worker_host(record) for record in snapshot if isinstance(record, dict)]
        source = hosts[0] if len(hosts) == 1 else ""
    if not source:
        raise SystemExit(f"{run_name}: cannot tell which host has the checkpoints")
    if source == target:
        raise SystemExit(f"{run_name} already runs on {target}")

    if args.wait and not args.foreground:
        # Waiting can take hours: continue detached on the coordinator.
        log_path = run_dir / "move.log"
        command = [sys.executable, str(script_path()), "move", run_name, target, "--wait", "--foreground"]
        if args.at_checkpoint:
            command.append("--at-checkpoint")
        with open(log_path, "a", encoding="utf-8") as handle:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        write_json(run_dir / "move.json", {"pid": process.pid, "target": target, "started_at": now()})
        print(f"move: {run_name} {source} -> {target} continues in the background (pid {process.pid}, "
              f"log {log_path})")
        return 0

    holder = other_run_holding(target, run_name)
    if holder and not args.wait:
        raise SystemExit(f"{target} is taken by {holder}; pass --wait to move when it is free")
    while holder:
        log(f"waiting for {holder} to free {target}")
        time.sleep(POLL_SECONDS)
        holder = other_run_holding(target, run_name)

    if run_active_task_count(manifest, lease_seconds=600) > 0:
        if args.at_checkpoint:
            before = newest_checkpoint(source, params)
            log(f"waiting for the checkpoint after {before.rsplit('/', 1)[-1] or 'none'} on {source}")
            while newest_checkpoint(source, params) == before:
                time.sleep(POLL_SECONDS / 2)
        log(f"stopping {run_name} on {source}")
        if forge("stop", run_name, "--force") != 0:
            raise SystemExit(f"{run_name}: stop failed")

    staging = run_dir / "move-staging"
    try:
        copy_training(source, target, params, staging)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    # The task now belongs to the new host: its pin, its preferred host and the run's workers.
    pin = task_pin_path(manifest, task)
    pin.parent.mkdir(parents=True, exist_ok=True)
    write_json(pin, {"schema": "forge.task.v1", "task": task["id"], "host": target, "pinned_at": now(),
                     "moved_from": source, "moved_epoch": epoch()})
    if task.get("claim_worker"):
        manifest = load_manifest(manifest_path)
        for item in manifest["tasks"]:
            if item.get("id") == task["id"]:
                item["claim_worker"] = target
        write_json(manifest_path, manifest)
    write_json(run_dir / "workers.json",
               resolve_run_workers_payload(workers_payload_from_records([records[target]]), manifest))
    log(f"{run_name} now runs on {target}; resuming")
    rc = forge("resume", run_name)
    (run_dir / "move.json").unlink(missing_ok=True)
    if rc == 0:
        log(f"moved {run_name} from {source} to {target}; the old checkpoints stay on {source}")
    return rc


def add_move_parser(sub: Any) -> None:
    move = sub.add_parser(
        "move",
        help="Move a GPU training to another host and keep the run.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    move.add_argument("run", help="The training run.")
    move.add_argument("host", help="The GPU host to continue on (self: this machine).")
    move.add_argument("--wait", action="store_true",
                      help="Wait until no other run has taken the host (in the background; log in the run folder).")
    move.add_argument("--at-checkpoint", action="store_true",
                      help="Stop the trainer only after its next checkpoint, so no training is repeated.")
    move.add_argument("--foreground", action="store_true", help=argparse.SUPPRESS)
    move.set_defaults(func=cmd_move)
