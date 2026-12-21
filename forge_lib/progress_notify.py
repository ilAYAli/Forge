"""Progress notifications: a run tells its starter every N units of progress,
not only when it ends.

runs/RUN/notify-every holds {"every": N, "after": K}. A training (kind train or
distributed-train) sends run_checkpoint when its trainer logs a saved
checkpoint whose superbatch is a multiple of N; any other run sends
run_progress each time its done tasks pass a multiple of N. Nothing at or
below K is sent: a run given an interval while running does not announce
what it already did. The run's wait monitor sends the events through its
notify command, to the same pane as the completion line, and a marker per
step keeps a restarted monitor or a resumed training from sending one twice.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from .tasks import state_dir, task_log_path, task_state_marker_ids

NOTIFY_EVERY_FILE = "notify-every"
TRAINING_KINDS = ("train", "distributed-train")

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# Bullet: "Saved [native-500] at 17:15 in 2.1s", after the checkpoint is written.
SAVED_RE = re.compile(r"\bSaved \[(?P<name>[^\]\s]*?(?P<step>\d+))\] at (?P<at>\d{1,2}:\d{2})")
# The trainer's startup line names the checkpoint folder: output=/…/checkpoints
OUTPUT_RE = re.compile(r"(?:^|\s)output=(?P<path>/\S+)")


def read_notify_every(run_dir: Path) -> dict[str, int] | None:
    try:
        data = json.loads((Path(run_dir) / NOTIFY_EVERY_FILE).read_text(encoding="utf-8"))
        every = int(data.get("every") or 0)
        after = int(data.get("after") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return {"every": every, "after": after} if every > 0 else None


def write_notify_every(run_dir: Path, every: int, after: int = 0) -> None:
    path = Path(run_dir) / NOTIFY_EVERY_FILE
    if every <= 0:
        path.unlink(missing_ok=True)
        return
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"every": int(every), "after": int(after)}) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def is_training(manifest: dict[str, Any]) -> bool:
    return str(manifest.get("kind") or "").lower() in TRAINING_KINDS


def done_task_count(manifest: dict[str, Any]) -> int:
    return len(task_state_marker_ids(manifest)["done"])


def first_notification(manifest: dict[str, Any], key: str) -> bool:
    marker = state_dir(manifest) / f"notified-{key}"
    try:
        os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False
    except OSError:
        return True
    return True


class ProgressNotifier:
    """Reads the task logs incrementally; events() gives the payloads due."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.offsets: dict[str, int] = {}
        self.partial: dict[str, str] = {}
        self.output: dict[str, str] = {}

    def saved_checkpoints(self, manifest: dict[str, Any]) -> list[dict[str, Any]]:
        found = []
        for task in manifest.get("tasks", []):
            if not isinstance(task, dict) or "id" not in task:
                continue
            path = task_log_path(manifest, task)
            key = str(path)
            try:
                size = path.stat().st_size
                if size < self.offsets.get(key, 0):
                    self.offsets[key], self.partial[key] = 0, ""
                with path.open("rb") as handle:
                    handle.seek(self.offsets.get(key, 0))
                    chunk = handle.read()
            except OSError:
                continue
            self.offsets[key] = self.offsets.get(key, 0) + len(chunk)
            text = self.partial.get(key, "") + chunk.decode("utf-8", errors="replace")
            lines = re.split(r"[\r\n]", text)
            self.partial[key] = lines.pop()
            for raw in lines:
                line = ANSI_RE.sub("", raw)
                if match := OUTPUT_RE.search(line):
                    self.output[key] = match.group("path").rstrip("/")
                if match := SAVED_RE.search(line):
                    name = match.group("name")
                    folder = self.output.get(key)
                    found.append({
                        "checkpoint": name,
                        "step": int(match.group("step")),
                        "saved_at": match.group("at"),
                        "path": f"{folder}/{name}" if folder else None,
                        "task": task["id"],
                        "host": task.get("claim_worker"),
                    })
        return found

    def events(self, manifest: dict[str, Any], done: int | None = None) -> list[dict[str, Any]]:
        settings = read_notify_every(self.run_dir)
        if settings is None:
            return []
        every, after = settings["every"], settings["after"]
        base = {
            "kind": str(manifest.get("kind") or ""),
            "run": self.run_dir.name,
            "run_dir": str(self.run_dir),
            "every": every,
        }
        due = []
        if is_training(manifest):
            for saved in self.saved_checkpoints(manifest):
                step = saved["step"]
                if step > after and step % every == 0 and first_notification(manifest, f"run_checkpoint-{step}"):
                    due.append({**base, "event": "run_checkpoint", **saved})
            return due
        if done is None:
            done = done_task_count(manifest)
        step = done // every * every
        if step > after and first_notification(manifest, f"run_progress-{step}"):
            due.append({**base, "event": "run_progress", "done": step, "tasks": len(manifest.get("tasks", []))})
        return due


def current_step(run_dir: Path, manifest: dict[str, Any]) -> int:
    """What a run has already done, so an interval set now starts after it."""
    if is_training(manifest):
        steps = [item["step"] for item in ProgressNotifier(run_dir).saved_checkpoints(manifest)]
        return max(steps, default=0)
    return done_task_count(manifest)
