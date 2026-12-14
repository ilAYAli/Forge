"""Released Enyo engines under their version: ``enyo_0.1`` for ``enyo_<hash>``.

A commit is tagged after its binary was built, tested and recorded, so files,
run names and sprt.db keep the hash. The version is looked up when a name is
shown, or when one is given as input.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

REPO_ENV = "FORGE_ENYO_REPO"
DEFAULT_REPO = "~/code/chess/enyo"
CACHE_SECONDS = 60.0
HASH_NAME = re.compile(r"(?<![\w.-])enyo_([0-9a-f]{7,40})(?![\w.-]*\w)")
VERSION_NAME = re.compile(r"enyo_v?([0-9]+(?:\.[0-9]+)+)")

_cache: tuple[float, str, dict[str, str]] | None = None


def _repo() -> str:
    return os.path.expanduser(os.environ.get(REPO_ENV) or DEFAULT_REPO)


def released_versions() -> dict[str, str]:
    """Full commit hash -> version, from the ``v*`` tags of the Enyo checkout."""
    global _cache
    repo = _repo()
    now = time.monotonic()
    if _cache is not None and _cache[1] == repo and now - _cache[0] < CACHE_SECONDS:
        return _cache[2]
    try:
        result = subprocess.run(
            ["git", "-C", repo, "tag", "--list", "v[0-9]*", "--sort=version:refname",
             "--format=%(refname:strip=2) %(objectname) %(*objectname)"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        lines = result.stdout.splitlines() if result.returncode == 0 else []
    except (OSError, subprocess.SubprocessError):
        lines = []
    # An annotated tag names its commit last.
    versions = {fields[-1]: fields[0][1:] for line in lines if len(fields := line.split()) >= 2}
    _cache = (now, repo, versions)
    return versions


def with_versions(text: str) -> str:
    """``text`` with every ``enyo_<hash>`` of a released commit as ``enyo_<version>``."""
    if "enyo_" not in text:
        return text

    def version_of(match: re.Match[str]) -> str:
        for commit, version in released_versions().items():
            if commit.startswith(match.group(1)):
                return f"enyo_{version}"
        return match.group(0)

    return HASH_NAME.sub(version_of, text)


def hash_name(name: str) -> str:
    """The file name of a released engine given by version; other names as they are."""
    match = VERSION_NAME.fullmatch(name)
    if match is None:
        return name
    for commit, version in released_versions().items():
        if version == match.group(1):
            return f"enyo_{commit[:7]}"
    return name


def hash_path(path: Path) -> Path:
    name = hash_name(path.name)
    return path if name == path.name else path.with_name(name)
