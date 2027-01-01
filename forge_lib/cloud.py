"""Ephemeral cloud workers: ``--workers aws:64`` adds 64 cloud cores to a run.

A cloud pool is an entry in the coordinator's ``~/.config/forge/workers.json``::

    {
      "host": "aws",
      "cloud": {"profile": "forge", "region": "eu-north-1", "family": "c7a", "market": "on-demand"},
      "cores": 64,
      "enabled": false
    }

``--workers aws`` adds ``cores`` cloud cores to a run, ``aws:16`` sixteen and
``aws:max`` what the quota allows.  With ``"enabled": true`` every run that
uses the default workers gets ``cores`` cloud cores without asking.

Instances are reached over Tailscale (no inbound ports), join a run through
``forge worker set NAME=linux:max RUN`` once provisioned, and are terminated
when the run ends.  Each instance also powers itself off (and is thereby
terminated) after ``idle_minutes`` without Forge processes, and after
``max_hours`` regardless, so a lost coordinator never leaves one running.

Engines are built with ``-march=native``, so the coordinator's binaries may not
run on the cloud CPU.  Every ``enyo_<commit>`` an engine link points at is
built once on a cloud worker with the engine repo's ``scripts/deploy.sh``,
cached per instance family, and copied to later workers of that family.  With
``build_host`` a home worker cross-compiles them before an instance is started.
"""
from __future__ import annotations

import argparse
import calendar
import concurrent.futures
import contextlib
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import cache_dir, config_workers_path
from .core import expand_path, outliving_command, read_json, run_dir_for_name, script_path, write_json

CLOUD_TAG = "forge-cloud"
RUN_TAG = "forge-run"
POOL_TAG = "forge-pool"
SG_NAME = "forge-cloud"
READY_FILE = "/var/lib/forge-cloud-ready"
CANONICAL_OWNER = "099720109477"
# 24.04 LTS: the 26.04 EC2 images never reached instance metadata (2026-11-27).
# Enyo needs glibc >= 2.38; 24.04 ships 2.39.
UBUNTU_IMAGE = "ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"
QUOTA_CODES = {"on-demand": "L-1216C47A", "spot": "L-34B43A08"}
LIVE_STATES = "pending,running"
LIFETIME_GRACE_MINUTES = 5
# What -march=native means on an instance family, for building elsewhere.
FAMILY_ARCH = {"c7a": "znver4", "m7a": "znver4", "r7a": "znver4"}
SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "LogLevel=ERROR",
]
ENTRY_RE = re.compile(r"^(?P<pool>[A-Za-z][\w-]*)(?::(?P<cores>\d+%?|max))?$")
CLOUD_KEYS = ("profile", "region", "family", "market", "worker_profile", "user", "tailscale_key",
              "engine_repo", "engine_net", "build_host")
ENGINE_COMMANDS = ("candidate", "reference", "engine")
CLOUD_INT_KEYS = ("max_hours", "idle_minutes", "boot_timeout_seconds", "llvm_version")


@dataclass
class Pool:
    name: str
    profile: str = "forge"
    region: str = "eu-north-1"
    family: str = "c7a"
    market: str = "on-demand"
    worker_profile: str = "linux"
    max_hours: int = 12
    idle_minutes: int = 15
    boot_timeout_seconds: int = 600
    user: str = field(default_factory=lambda: os.environ.get("USER") or "forge")
    tailscale_key: str = "~/.config/forge/tailscale.key"
    sync: list[str] = field(default_factory=lambda: ["~/.cache/forge/tools"])
    engines: list[str] = field(default_factory=lambda: ["~/assets/engines/candidate", "~/assets/engines/reference"])
    engine_repo: str = "~/code/chess/enyo"
    engine_net: str = "~/assets/nets/reference.nn"
    llvm_version: int = 21
    build_host: str = ""  # home worker that builds engines before a launch
    cores: int | str | None = None  # an int, "max" (the free quota) or unset
    enabled: bool = False

    @property
    def state_dir(self) -> Path:
        return cache_dir() / "cloud"


def _words(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list):
        return [str(item) for item in value]
    return str(value).split()


def is_cloud_record(item: Any) -> bool:
    return isinstance(item, dict) and isinstance(item.get("cloud"), dict)


def pool_from_record(item: dict[str, Any]) -> Pool:
    name = str(item.get("host") or "").strip()
    if not ENTRY_RE.match(name) or ":" in name:
        raise SystemExit(f"cloud: invalid pool name {name!r}")
    raw = item["cloud"]
    provider = str(raw.get("provider") or "aws")
    if provider != "aws":
        raise SystemExit(f"cloud: {name}: unsupported provider {provider!r} (only aws)")
    pool = Pool(name=name)
    for key in CLOUD_KEYS:
        if raw.get(key) not in (None, ""):
            setattr(pool, key, str(raw[key]))
    for key in CLOUD_INT_KEYS:
        if raw.get(key) not in (None, ""):
            setattr(pool, key, int(raw[key]))
    for key in ("sync", "engines"):
        words = _words(raw.get(key))
        if words is not None:
            setattr(pool, key, words)
    if pool.market not in QUOTA_CODES:
        raise SystemExit(f"cloud: {name}: market must be on-demand or spot, got {pool.market!r}")
    if item.get("cores") is not None:
        raw_cores = str(item["cores"]).strip().lower()
        if raw_cores == "max":
            pool.cores = "max"
        elif raw_cores.isdigit():
            pool.cores = int(raw_cores)
        else:
            raise SystemExit(f"cloud: {name}: cores must be a number or \"max\", got {item['cores']!r}")
    pool.enabled = bool(item.get("enabled", True))
    return pool


def cloud_pools(path: Path | None = None) -> dict[str, Pool]:
    """Cloud pools listed in a workers file (default: the coordinator's)."""
    path = config_workers_path() if path is None else path
    try:
        payload = read_json(path)
    except (OSError, ValueError):
        return {}
    entries = payload.get("workers") if isinstance(payload, dict) else None
    pools: dict[str, Pool] = {}
    for item in entries if isinstance(entries, list) else []:
        if is_cloud_record(item):
            pool = pool_from_record(item)
            pools[pool.name] = pool
    return pools


def pool_request(pool: Pool) -> int | None:
    """The cores a bare pool name asks for; None means as many as the quota allows."""
    return None if pool.cores == "max" else int(pool.cores or 0)


def parse_cloud_entry(entry: str, pools: dict[str, Pool]) -> tuple[str, int | None] | None:
    """``aws:64`` -> ("aws", 64); ``aws:max`` -> ("aws", None); ``aws`` -> the pool's
    configured cores; other specs -> None."""
    match = ENTRY_RE.match(entry.strip())
    if not match or match["pool"] not in pools:
        return None
    cores = match["cores"]
    if cores is None:
        pool = pools[match["pool"]]
        if pool.cores is None:
            raise SystemExit(f"cloud: {pool.name}: set \"cores\" in workers.json or ask for {pool.name}:N")
        return pool.name, pool_request(pool)
    if cores.endswith("%"):
        # Host-style shares: 0% removes the pool's workers, 100% is the quota.
        percent = int(cores[:-1])
        if percent == 0:
            return match["pool"], 0
        if percent == 100:
            return match["pool"], None
        raise SystemExit(f"cloud: {entry}: give {match['pool']}:CORES, {match['pool']}:0 or {match['pool']}:max")
    return match["pool"], None if cores == "max" else int(cores)


def cloud_pool_name(entry: str, pools: dict[str, Pool]) -> str | None:
    """The pool an entry names, however malformed (aws:50x), else None."""
    name = entry.strip().split(":", 1)[0].split("=", 1)[0]
    return name if name in pools else None


def split_cloud_entries(
    value: str | None,
    pools: dict[str, Pool] | None = None,
) -> tuple[str | None, list[tuple[str, int | None]]]:
    """Separate cloud pool entries from an inline ``--workers`` list.

    Returns the remaining inline list (None when only cloud entries were given,
    meaning the default workers) and the cloud requests.
    """
    if value is None:
        return value, []
    pools = cloud_pools() if pools is None else pools
    if not pools:
        return value, []
    rest: list[str] = []
    requests: list[tuple[str, int | None]] = []
    for entry in value.split(","):
        parsed = parse_cloud_entry(entry, pools)
        if parsed is None:
            rest.append(entry)
        else:
            requests.append(parsed)
    if not requests:
        return value, []
    return (",".join(rest) if rest else None), requests


# --- AWS ---------------------------------------------------------------------

class CloudError(RuntimeError):
    pass


def aws(pool: Pool, *args: str, parse: bool = True, timeout: float = 180) -> Any:
    env = {**os.environ, "AWS_PROFILE": pool.profile, "AWS_REGION": pool.region, "AWS_PAGER": ""}
    command = ["aws", *args] + (["--output", "json"] if parse else [])
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise CloudError("the aws CLI is not installed on this host") from None
    except subprocess.TimeoutExpired:
        raise CloudError(f"aws {' '.join(args[:2])}: timed out") from None
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise CloudError(f"aws {' '.join(args[:2])}: {detail[-1] if detail else result.returncode}")
    if not parse:
        return result.stdout
    return json.loads(result.stdout) if result.stdout.strip() else None


def instance_types(pool: Pool) -> dict[str, dict[str, int]]:
    """{type: {"vcpus", "cores"}} for the pool's family, cached for a week."""
    path = pool.state_dir / f"types-{pool.region}-{pool.family}.json"
    try:
        if time.time() - path.stat().st_mtime < 7 * 86400:
            return read_json(path)["types"]
    except (OSError, KeyError, ValueError):
        pass
    data = aws(pool, "ec2", "describe-instance-types", "--filters",
               f"Name=instance-type,Values={pool.family}.*", "Name=bare-metal,Values=false")
    types = {
        item["InstanceType"]: {
            "vcpus": int(item["VCpuInfo"]["DefaultVCpus"]),
            "cores": int(item["VCpuInfo"].get("DefaultCores") or item["VCpuInfo"]["DefaultVCpus"]),
        }
        for item in data.get("InstanceTypes", [])
    }
    if not types:
        raise CloudError(f"no {pool.family} instance types in {pool.region}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"types": types})
    return types


def plan_instances(cores: int, types: dict[str, dict[str, int]]) -> list[str]:
    """Fewest instances covering ``cores``: largest sizes first, rounded up."""
    sizes = sorted(types.items(), key=lambda item: item[1]["cores"], reverse=True)
    plan: list[str] = []
    remaining = cores
    while remaining > 0:
        fitting = [name for name, info in sizes if info["cores"] <= remaining]
        if fitting:
            name = fitting[0]
        else:
            name = min(sizes, key=lambda item: item[1]["cores"])[0]
        plan.append(name)
        remaining -= types[name]["cores"]
    return plan


def free_vcpus(pool: Pool) -> int:
    """vCPUs the account may still start in this market."""
    quota = aws(pool, "service-quotas", "get-service-quota", "--service-code", "ec2",
                "--quota-code", QUOTA_CODES[pool.market])
    limit = int(float(quota["Quota"]["Value"]))
    market_filter = ["Name=instance-lifecycle,Values=spot"] if pool.market == "spot" else []
    data = aws(pool, "ec2", "describe-instances", "--filters",
               f"Name=instance-state-name,Values={LIVE_STATES}", *market_filter,
               "--query", "Reservations[].Instances[].[CpuOptions.CoreCount,CpuOptions.ThreadsPerCore,InstanceLifecycle]")
    used = 0
    for core_count, threads, lifecycle in data or []:
        if pool.market == "on-demand" and lifecycle == "spot":
            continue
        used += int(core_count or 0) * int(threads or 1)
    return max(0, limit - used)


@dataclass
class Instance:
    id: str
    name: str
    type: str
    state: str
    run: str
    lifecycle: str
    launched: str


def list_instances(pool: Pool, run: str | None = None, *, states: str = LIVE_STATES) -> list[Instance]:
    filters = [f"Name=tag-key,Values={CLOUD_TAG}", f"Name=tag:{POOL_TAG},Values={pool.name}",
               f"Name=instance-state-name,Values={states}"]
    if run is not None:
        filters.append(f"Name=tag:{RUN_TAG},Values={run}")
    data = aws(pool, "ec2", "describe-instances", "--filters", *filters,
               "--query", "Reservations[].Instances[]")
    instances = []
    for item in data or []:
        tags = {tag["Key"]: tag["Value"] for tag in item.get("Tags") or []}
        instances.append(Instance(
            id=item["InstanceId"],
            name=tags.get("Name") or instance_name(item["InstanceId"]),
            type=item["InstanceType"],
            state=item["State"]["Name"],
            run=tags.get(RUN_TAG, ""),
            lifecycle=item.get("InstanceLifecycle") or "on-demand",
            launched=item.get("LaunchTime", ""),
        ))
    return sorted(instances, key=lambda item: item.launched)


def instance_name(instance_id: str) -> str:
    # Matches the hostname the instance gives itself in user_data().
    return f"aws-{instance_id[-8:]}"


def terminate(pool: Pool, ids: list[str]) -> None:
    if ids:
        aws(pool, "ec2", "terminate-instances", "--instance-ids", *ids)
        end_costs(pool, ids)


# --- What it costs -----------------------------------------------------------

def spot_price(pool: Pool, instance_type: str, zone: str) -> float | None:
    """USD per hour now. On-demand prices need a permission forge's user lacks."""
    try:
        data = aws(pool, "ec2", "describe-spot-price-history", "--instance-types", instance_type,
                   "--availability-zone", zone, "--product-descriptions", "Linux/UNIX",
                   "--start-time", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        return float(data["SpotPriceHistory"][0]["SpotPrice"])
    except (CloudError, OSError, subprocess.SubprocessError, LookupError, TypeError, ValueError):
        return None


def cost_path(pool: Pool, instance_id: str) -> Path:
    return pool.state_dir / "costs" / f"{instance_id}.json"


def record_cost(pool: Pool, instance: Instance, cores: int, zone: str) -> None:
    """Note the machine and its price; a price is never worth losing the machine for."""
    try:
        path = cost_path(pool, instance.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {
            "name": instance.name, "run": instance.run, "type": instance.type, "cores": cores,
            "market": instance.lifecycle, "started_epoch": time.time(),
            "usd_hour": spot_price(pool, instance.type, zone) if instance.lifecycle == "spot" else None,
        })
    except OSError:
        pass


def end_costs(pool: Pool, ids: list[str]) -> None:
    for instance_id in ids:
        path = cost_path(pool, instance_id)
        try:
            item = read_json(path)
            write_json(path, {"ended_epoch": time.time(), **item})
        except (OSError, ValueError, TypeError, SystemExit):
            continue


def settle_costs(pool: Pool, run: str | None = None) -> None:
    """End the records of machines that are gone without Forge: AWS takes spot machines back."""
    ids = []
    for path in (pool.state_dir / "costs").glob("*.json"):
        try:
            item = read_json(path)
        except (OSError, ValueError, SystemExit):
            continue
        if not item.get("ended_epoch") and run in (None, item.get("run")):
            ids.append(path.stem)
    if not ids:
        return
    try:
        rows = aws(pool, "ec2", "describe-instances", "--filters", f"Name=instance-id,Values={','.join(ids)}",
                   "--query", "Reservations[].Instances[].[InstanceId,State.Name,StateTransitionReason]")
    except CloudError:
        return
    known = {row[0]: row for row in rows or []}
    for instance_id in ids:
        _id, state, reason = known.get(instance_id, (instance_id, "terminated", ""))
        if state not in {"shutting-down", "terminated"}:
            continue
        when = re.search(r"\((\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) GMT\)", reason or "")
        ended = (datetime.datetime.fromisoformat(when.group(1) + "+00:00").timestamp() if when else time.time())
        path = cost_path(pool, instance_id)
        try:
            write_json(path, {**read_json(path), "ended_epoch": ended})
        except (OSError, ValueError, SystemExit):
            continue


def machine_deadline(instance_id: str) -> float | None:
    """When ``--for`` ends this machine; None: with its run."""
    try:
        value = float((cache_dir() / "cloud" / "deadlines" / instance_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return None if value == math.inf else value


def end_text(live: list[dict[str, Any]]) -> str:
    ends = [item["until"] for item in live if item["until"] is not None]
    if not ends:
        return "until the run ends"
    some = "" if len(ends) == len(live) else "some "
    return f"{some}until {time.strftime('%H:%M', time.localtime(max(ends)))}"


def cost_records() -> list[dict[str, Any]]:
    """Every machine started, with ``usd`` so far; the estimate leaves out disk and address (under 1%)."""
    records = []
    for path in sorted((cache_dir() / "cloud" / "costs").glob("*.json")):
        try:
            item = read_json(path)
            hours = (float(item.get("ended_epoch") or time.time()) - float(item["started_epoch"])) / 3600
            price = item.get("usd_hour")
            records.append({**item, "live": not item.get("ended_epoch"), "until": machine_deadline(path.stem),
                            "usd": None if price is None else hours * float(price)})
        except (OSError, ValueError, KeyError, TypeError, AttributeError, SystemExit):
            continue
    return records


def cost_text(records: list[dict[str, Any]]) -> str:
    """``64 spot cores, about $0.68/hour, $0.12 so far``, or the total once all have ended."""
    known = [item for item in records if item["usd"] is not None]
    total = f"${sum(item['usd'] for item in known):.2f}" if known else "price unknown"
    live = [item for item in records if item["live"]]
    if not live:
        return f"about {total} in all" if known else total
    cores = f"{sum(int(item['cores']) for item in live)} {'/'.join(sorted({str(item['market']) for item in live}))} cores"
    if any(item["usd_hour"] is None for item in live):
        return f"{cores}, price unknown, {end_text(live)}"
    return f"{cores}, about ${sum(float(item['usd_hour']) for item in live):.2f}/hour, {total} so far, {end_text(live)}"


def run_cost_texts() -> dict[str, str]:
    runs: dict[str, list[dict[str, Any]]] = {}
    for item in cost_records():
        runs.setdefault(str(item.get("run") or ""), []).append(item)
    return {run: cost_text(items) for run, items in runs.items()}


COST_WINDOW_DAYS = 28
BILL_SECONDS = 86400  # every lookup costs $0.01
BILL_LAG_DAYS = 2  # until then AWS may not have a day's whole cost


def utc_day(epoch: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(epoch))


def bill_path() -> Path:
    return cache_dir() / "cloud" / "bill.json"


def read_bill() -> dict[str, Any]:
    try:
        return dict(read_json(bill_path()))
    except (OSError, ValueError, TypeError, SystemExit):
        return {}


def refresh_bill(pool: Pool) -> None:
    """Fetch what AWS charged per day, before and after credits, at most once a day."""
    old = read_bill()
    now = time.time()
    if now - float(old.get("asked_epoch") or 0) < BILL_SECONDS:
        return
    # Noted first: a lookup that fails is not repeated by every page refresh.
    bill_path().parent.mkdir(parents=True, exist_ok=True)
    write_json(bill_path(), {**old, "asked_epoch": now})
    data = aws(pool, "ce", "get-cost-and-usage", "--region", "us-east-1", "--granularity", "DAILY",
               "--time-period", f"Start={utc_day(now - (COST_WINDOW_DAYS + 1) * 86400)},End={utc_day(now + 86400)}",
               "--metrics", "UnblendedCost", "--group-by", "Type=DIMENSION,Key=RECORD_TYPE")
    days = {}
    for item in data["ResultsByTime"]:
        amounts = {group["Keys"][0]: float(group["Metrics"]["UnblendedCost"]["Amount"]) for group in item["Groups"]}
        credit = amounts.pop("Credit", 0.0)
        days[item["TimePeriod"]["Start"]] = {"usd": sum(amounts.values()), "credit": -credit}
    write_json(bill_path(), {"asked_epoch": now, "days": days})


def recent_cost() -> dict[str, Any] | None:
    """What AWS cost in the last four weeks: AWS's own number per day, Forge's estimate until it has one."""
    now = time.time()
    first = utc_day(now - COST_WINDOW_DAYS * 86400)
    known = [item for item in cost_records()
             if item["usd"] is not None and utc_day(float(item["started_epoch"])) >= first]
    billed = {day: item for day, item in (read_bill().get("days") or {}).items() if day >= first}
    estimated: dict[str, float] = {}
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for item in known:
        day = utc_day(float(item["started_epoch"]))
        estimated[day] = estimated.get(day, 0.0) + item["usd"]
        row = rows.setdefault((day, str(item.get("run") or "")),
                              {"run": str(item.get("run") or ""), "usd": 0.0, "started": float(item["started_epoch"])})
        row["usd"] += item["usd"]
        row["started"] = min(row["started"], float(item["started_epoch"]))
    total = paid = 0.0
    settled = utc_day(now - BILL_LAG_DAYS * 86400)
    for day in {*billed, *estimated}:
        item = billed.get(day) or {"usd": 0.0, "credit": 0.0}
        total += item["usd"] if day in billed and day < settled else max(item["usd"], estimated.get(day, 0.0))
        paid += item["usd"] - item["credit"]
        if day not in estimated and item["usd"] >= 0.005:
            rows[day, ""] = {"run": "", "usd": item["usd"],
                             "started": float(calendar.timegm(time.strptime(day, "%Y-%m-%d")))}
    if not rows:
        return None
    return {"usd": total, "days": COST_WINDOW_DAYS, "paid": max(0.0, paid) if billed else None,
            "billed": sum(item["usd"] for item in billed.values()),
            "runs": sorted(rows.values(), key=lambda row: row["started"], reverse=True)}


def run_usd_per_hour() -> dict[str, float]:
    """What each run's machines cost per hour now; a run with an unknown price is left out."""
    runs: dict[str, float] = {}
    unknown = set()
    for item in cost_records():
        if item["live"]:
            name = str(item.get("run") or "")
            if item.get("usd_hour") is None:
                unknown.add(name)
            else:
                runs[name] = runs.get(name, 0.0) + float(item["usd_hour"])
    return {name: usd for name, usd in runs.items() if name not in unknown}


def usual_usd_per_hour() -> float | None:
    """What a start with as many cores as the quota allows will cost per hour, going by the
    latest run that had the most cores at one time; None without a known price."""
    runs: dict[str, list[dict[str, Any]]] = {}
    for item in cost_records():
        runs.setdefault(str(item.get("run") or ""), []).append(item)
    best = None
    for items in runs.values():
        if any(item.get("usd_hour") is None for item in items):
            continue
        # A machine AWS took back and its replacement never cost money together.
        together = [[other for other in items if float(other["started_epoch"]) <= float(item["started_epoch"])
                     < float(other.get("ended_epoch") or math.inf)] for item in items]
        cores, usd = max((sum(int(one.get("cores") or 0) for one in group),
                          sum(float(one["usd_hour"]) for one in group)) for group in together)
        found = (cores, max(float(item["started_epoch"]) for item in items), usd)
        best = max(best or found, found)
    return best[2] if best else None


def run_cloud_until() -> dict[str, float | None]:
    """The runs with cloud machines now, and when the last of those ends; None: with the run."""
    runs: dict[str, float | None] = {}
    for item in cost_records():
        if item["live"]:
            name, until = str(item.get("run") or ""), item["until"]
            known = runs.get(name, 0.0)
            runs[name] = None if until is None or known is None else max(known, until)
    return runs


def run_cost_usd() -> dict[str, float]:
    runs: dict[str, float] = {}
    for item in cost_records():
        if item["usd"] is not None:
            runs[str(item.get("run") or "")] = runs.get(str(item.get("run") or ""), 0.0) + item["usd"]
    return runs


# --- Coordinator-side setup --------------------------------------------------

def ssh_conf_path() -> Path:
    return expand_path("~/.ssh/forge-cloud.conf")


def ensure_ssh_include() -> None:
    ssh_dir = expand_path("~/.ssh")
    ssh_dir.mkdir(mode=0o700, exist_ok=True)
    conf = ssh_conf_path()
    conf.touch(mode=0o600, exist_ok=True)
    main = ssh_dir / "config"
    line = f"Include {conf}"
    text = main.read_text(encoding="utf-8") if main.exists() else ""
    if line not in text.splitlines():
        # Include must precede the first Host block to apply to every host.
        tmp = main.with_suffix(".forge-tmp")
        tmp.write_text(f"{line}\n{text}", encoding="utf-8")
        tmp.chmod(0o600)
        tmp.replace(main)


_ssh_conf_lock = threading.Lock()


def set_ssh_host(name: str, ip: str | None, user: str = "") -> None:
    """Add (or with ip=None remove) a cloud host in ~/.ssh/forge-cloud.conf."""
    conf = ssh_conf_path()
    with _ssh_conf_lock:
        text = conf.read_text(encoding="utf-8") if conf.exists() else ""
        text = re.sub(rf"(?ms)^# {re.escape(name)}\n.*?^# end {re.escape(name)}\n", "", text)
        if ip is not None:
            text += (
                f"# {name}\nHost {name}\n    HostName {ip}\n    User {user}\n"
                "    StrictHostKeyChecking no\n    UserKnownHostsFile /dev/null\n    LogLevel ERROR\n"
                f"# end {name}\n"
            )
        if conf.exists() or ip is not None:
            conf.write_text(text, encoding="utf-8")


def worker_key() -> Path:
    """Key cloud workers use to reach the coordinator, accepted only from Tailscale."""
    key = expand_path("~/.ssh/forge_cloud")
    if not key.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "forge-cloud-worker", "-f", str(key)],
                       check=True)
    public = key.with_suffix(".pub").read_text(encoding="utf-8").strip()
    authorized = expand_path("~/.ssh/authorized_keys")
    current = authorized.read_text(encoding="utf-8") if authorized.exists() else ""
    if public not in current:
        with authorized.open("a", encoding="utf-8") as handle:
            if current and not current.endswith("\n"):
                handle.write("\n")
            handle.write(f'from="100.64.0.0/10" {public}\n')
        authorized.chmod(0o600)
    return key


def coordinator_public_key() -> str:
    for name in ("id_ed25519.pub", "id_rsa.pub", "id_ecdsa.pub"):
        path = expand_path(f"~/.ssh/{name}")
        if path.exists():
            return path.read_text(encoding="utf-8").strip()
    raise CloudError("no SSH public key in ~/.ssh for the coordinator")


def tailscale_status() -> dict[str, Any]:
    try:
        result = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, timeout=20)
    except FileNotFoundError:
        raise CloudError("tailscale is not installed on the coordinator") from None
    if result.returncode != 0:
        raise CloudError(f"tailscale status: {result.stderr.strip()}")
    return json.loads(result.stdout)


def tailscale_peer(name: str) -> tuple[str, bool] | None:
    for peer in (tailscale_status().get("Peer") or {}).values():
        if peer.get("HostName") == name and peer.get("TailscaleIPs"):
            return str(peer["TailscaleIPs"][0]), bool(peer.get("Online"))
    return None


def tailnet_name(status: dict[str, Any]) -> str:
    return str((status.get("CurrentTailnet") or {}).get("MagicDNSSuffix") or "")


def tailnet_id(status: dict[str, Any]) -> str:
    return str((status.get("CurrentTailnet") or {}).get("StableID") or "")


def _tailnet_record(pool: Pool) -> tuple[Path, str]:
    key = expand_path(pool.tailscale_key).read_text(encoding="utf-8").strip()
    return pool.state_dir / "tailnets.json", hashlib.sha256(key.encode()).hexdigest()[:16]


def check_tailnet(pool: Pool) -> None:
    """Refuse a launch whose instances this host could never see.

    An auth key does not say which tailnet it belongs to, so the tailnet is the
    one where an instance started with this key was last reached.
    """
    status = tailscale_status()
    state = str(status.get("BackendState") or "unknown")
    if state != "Running":
        raise CloudError(f"Tailscale on this host is not connected ({state}); run: sudo tailscale up")
    try:
        path, key = _tailnet_record(pool)
        known = read_json(path)[key]
        known_id, known_name = known["id"], known["name"]
    except (OSError, ValueError, KeyError, TypeError):
        return
    # The stable ID, not the DNS name: a tailnet can be renamed.
    current = tailnet_id(status)
    if current and known_id != current:
        raise CloudError(f"this host is on tailnet {tailnet_name(status)}, but {pool.tailscale_key} belongs to "
                         f"{known_name}; log in to {known_name} (sudo tailscale login) or replace the key")


SSHD_CONFIG = Path("/etc/ssh/sshd_config")
SSHD_DEFAULT_MAX_STARTUPS = 10
# Cores a run has worked with under sshd's default limit.
SSHD_DEFAULT_SAFE_CORES = 16


def _sshd_lines(path: Path, depth: int = 0) -> list[str]:
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        words = raw.split()
        if depth < 4 and len(words) > 1 and words[0].lower() == "include":
            for pattern in words[1:]:
                pattern = pattern if pattern.startswith("/") else f"/etc/ssh/{pattern}"
                for included in sorted(Path("/").glob(pattern.lstrip("/"))):
                    try:
                        lines += _sshd_lines(included, depth + 1)
                    except OSError:
                        pass
        else:
            lines.append(raw)
    return lines


def sshd_max_startups(path: Path = SSHD_CONFIG) -> int | None:
    """The first MaxStartups value sshd would use (it keeps the first), or None if unknown."""
    try:
        lines = _sshd_lines(path)
    except OSError:
        return None
    for line in lines:
        words = line.split()
        if len(words) > 1 and words[0].lower() == "maxstartups":
            try:
                return int(words[1].split(":")[0])
            except ValueError:
                return None
        if words and words[0].lower() == "match":
            break  # global settings end here
    return SSHD_DEFAULT_MAX_STARTUPS


def check_ssh_capacity(cores: int, path: Path = SSHD_CONFIG) -> None:
    """Refuse a launch whose workers this host's sshd would turn away.

    Every worker connects to the coordinator; past MaxStartups unauthenticated
    connections sshd drops new ones, and the workers go stale.
    """
    limit = sshd_max_startups(path)
    if limit is None or cores <= max(limit, SSHD_DEFAULT_SAFE_CORES):
        return
    raise CloudError(f"sshd on this host allows {limit} connections at once (MaxStartups), too few for "
                     f"{cores} cloud cores; add 'MaxStartups 300:30:600' to /etc/ssh/sshd_config.d/forge.conf "
                     "and run: sudo systemctl reload ssh")


def remember_tailnet(pool: Pool) -> None:
    """Record that instances started with the pool's key appear on this host's tailnet."""
    try:
        status = tailscale_status()
        current = {"id": tailnet_id(status), "name": tailnet_name(status)}
        path, key = _tailnet_record(pool)
        try:
            known = read_json(path)
        except (OSError, ValueError):
            known = {}
        if current["id"] and known.get(key) != current:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, {**known, key: current})
    except (CloudError, OSError, ValueError, AttributeError, subprocess.SubprocessError):
        pass  # only an aid for the next launch


def security_group(pool: Pool) -> str:
    data = aws(pool, "ec2", "describe-security-groups", "--filters", f"Name=group-name,Values={SG_NAME}")
    groups = data.get("SecurityGroups") or []
    if groups:
        return str(groups[0]["GroupId"])
    # No inbound rules: Tailscale only needs outbound traffic.
    created = aws(pool, "ec2", "create-security-group", "--group-name", SG_NAME,
                  "--description", "Forge cloud workers (no inbound; Tailscale)",
                  "--tag-specifications", f"ResourceType=security-group,Tags=[{{Key={CLOUD_TAG},Value=1}}]")
    return str(created["GroupId"])


def image_id(pool: Pool) -> str:
    path = pool.state_dir / f"ami-{pool.region}"
    try:
        if time.time() - path.stat().st_mtime < 7 * 86400:
            return path.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    ami = aws(pool, "ec2", "describe-images", "--owners", CANONICAL_OWNER,
              "--filters", f"Name=name,Values={UBUNTU_IMAGE}", "Name=state,Values=available",
              "--query", "sort_by(Images,&CreationDate)[-1].ImageId", timeout=300)
    if not ami:
        raise CloudError(f"no Ubuntu 24.04 image in {pool.region}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(ami), encoding="utf-8")
    return str(ami)


def user_data(pool: Pool, *, authkey: str, public_key: str, lifetime: float | None = None) -> str:
    user = shlex.quote(pool.user)
    minutes = pool.max_hours * 60
    if lifetime is not None:
        # The coordinator removes the instance on time (expire); this is for
        # when it cannot.
        minutes = min(minutes, math.ceil(lifetime / 60) + LIFETIME_GRACE_MINUTES)
    idle = max(1, pool.idle_minutes)
    return f"""#!/bin/bash
set -eux
shutdown -h +{minutes} "forge-cloud lifetime reached"
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
IID=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-id)
NAME=aws-${{IID: -8}}
hostnamectl set-hostname "$NAME"
id {user} >/dev/null 2>&1 || useradd -m -s /bin/bash {user}
echo "{pool.user} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/90-forge-cloud
chmod 440 /etc/sudoers.d/90-forge-cloud
install -d -m 700 -o {user} -g {user} /home/{user}/.ssh
echo {shlex.quote(public_key)} > /home/{user}/.ssh/authorized_keys
chown {user}:{user} /home/{user}/.ssh/authorized_keys
chmod 600 /home/{user}/.ssh/authorized_keys
# Power off (and so terminate) once the Forge user has had no processes for
# {idle} minutes; provisioning and worker processes all run as that user.
cat > /usr/local/sbin/forge-cloud-idle <<'IDLE'
#!/bin/bash
stamp=/run/forge-cloud-busy
[ -f "$stamp" ] || touch "$stamp"
if ps -u {user} -o comm= | grep -qvE '^(systemd|\\(sd-pam\\))$'; then touch "$stamp"; fi
if [ $(( $(date +%s) - $(stat -c %Y "$stamp") )) -ge {idle * 60} ]; then
    shutdown -h now "forge-cloud idle for {idle} minutes"
fi
IDLE
chmod 755 /usr/local/sbin/forge-cloud-idle
cat > /etc/systemd/system/forge-cloud-idle.service <<'UNIT'
[Service]
Type=oneshot
ExecStart=/usr/local/sbin/forge-cloud-idle
UNIT
cat > /etc/systemd/system/forge-cloud-idle.timer <<'UNIT'
[Timer]
OnBootSec=1min
OnUnitActiveSec=1min
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now forge-cloud-idle.timer
export DEBIAN_FRONTEND=noninteractive
# The region's mirror also carries the security updates; security.ubuntu.com
# has served them at 150 kB/s, longer than the boot timeout (2026-12-15).
sed -i 's|http://security.ubuntu.com/ubuntu|http://{pool.region}.ec2.archive.ubuntu.com/ubuntu|g' \
    /etc/apt/sources.list /etc/apt/sources.list.d/*.sources || true
apt-get update -q
apt-get install -yq python3 git rsync make g++
# Public repositories declared with git@github.com: URLs fetch anonymously.
git config --system url."https://github.com/".insteadOf git@github.com:
curl -fsSL https://tailscale.com/install.sh | sh
tailscale up --authkey={shlex.quote(authkey)} --hostname="$NAME" --accept-dns=true
touch {READY_FILE}
"""


def launch(pool: Pool, types: list[str], run: str, *, lifetime: float | None = None) -> list[Instance]:
    key_path = expand_path(pool.tailscale_key)
    if not key_path.exists() or not key_path.read_text(encoding="utf-8").strip():
        raise CloudError(f"missing Tailscale auth key: {key_path}")
    ensure_ssh_include()
    worker_key()
    sg = security_group(pool)
    ami = image_id(pool)
    script = user_data(pool, authkey=key_path.read_text(encoding="utf-8").strip(),
                       public_key=coordinator_public_key(), lifetime=lifetime)
    market = []
    if pool.market == "spot":
        market = ["--instance-market-options",
                  '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"one-time",'
                  '"InstanceInterruptionBehavior":"terminate"}}']
    tags = f"{{Key={CLOUD_TAG},Value=1}},{{Key={POOL_TAG},Value={pool.name}}},{{Key={RUN_TAG},Value={run}}}"
    launched: list[Instance] = []
    with tempfile.NamedTemporaryFile("w", prefix="forge-cloud-", suffix=".sh") as handle:
        handle.write(script)
        handle.flush()
        for instance_type in sorted(set(types)):
            count = types.count(instance_type)
            data = aws(
                pool, "ec2", "run-instances", "--image-id", ami, "--instance-type", instance_type,
                "--count", str(count), "--security-group-ids", sg, "--user-data", f"file://{handle.name}",
                "--instance-initiated-shutdown-behavior", "terminate",
                "--metadata-options", "HttpTokens=required",
                "--block-device-mappings",
                '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":16,"VolumeType":"gp3","DeleteOnTermination":true}}]',
                "--tag-specifications", f"ResourceType=instance,Tags=[{tags}]", f"ResourceType=volume,Tags=[{tags}]",
                *market,
            )
            for item in data.get("Instances") or []:
                instance = Instance(
                    id=item["InstanceId"], name=instance_name(item["InstanceId"]), type=instance_type,
                    state="pending", run=run, lifecycle=pool.market, launched=item.get("LaunchTime", ""),
                )
                aws(pool, "ec2", "create-tags", "--resources", instance.id, "--tags", f"Key=Name,Value={instance.name}",
                    parse=False)
                launched.append(instance)
                record_cost(pool, instance, instance_types(pool).get(instance_type, {}).get("cores", 0),
                            (item.get("Placement") or {}).get("AvailabilityZone", ""))
    return launched


# Below this a machine is not worth its own two-minute start.
FALLBACK_MIN_CORES = 16


def launch_available(pool: Pool, plan: list[str], types: dict[str, dict[str, int]], run: str, *,
                     lifetime: float | None, log: Callable[[str], None]) -> list[Instance]:
    """Start the planned instances; a size AWS has none of is replaced by smaller ones.

    Spot capacity differs by size. One launch that fails must not lose the
    instances already started: they cost money and nobody else sets them up.
    """
    launched: list[Instance] = []
    pending = sorted(plan, key=lambda name: types[name]["cores"], reverse=True)
    while pending:
        size = pending[0]
        try:
            launched.extend(launch(pool, [size], run, lifetime=lifetime))
            pending.pop(0)
            continue
        except CloudError as exc:
            problem = exc
        smaller = {name: info for name, info in types.items()
                   if FALLBACK_MIN_CORES <= info["cores"] < types[size]["cores"]}
        missing = sum(types[name]["cores"] for name in pending)
        if "InsufficientInstanceCapacity" in str(problem) and smaller and missing >= FALLBACK_MIN_CORES:
            log(f"cloud: AWS has no {pool.market} {size} free; trying smaller ones")
            # Rounded down: the quota is not to be overshot.
            pending = plan_instances(missing - missing % FALLBACK_MIN_CORES, smaller)
            continue
        if not launched:
            raise problem
        log(f"cloud: {missing} cores not started: {problem}")
        break
    return launched


# --- Worker-side provisioning ------------------------------------------------

def ssh(host: str, command: str, *, input_text: str | None = None, timeout: float = 1800,
        check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(["ssh", *SSH_OPTS, host, command], input=input_text, capture_output=True,
                            text=True, timeout=timeout)
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise CloudError(f"{host}: {detail[-1] if detail else f'ssh exit {result.returncode}'}")
    return result


def rsync(sources: list[str], destination: str, *extra: str) -> None:
    result = subprocess.run(["rsync", "-a", *extra, "-e", shlex.join(["ssh", *SSH_OPTS]), *sources, destination],
                            capture_output=True, text=True, timeout=3600)
    if result.returncode != 0:
        detail = result.stderr.strip().splitlines()
        raise CloudError(f"rsync to {destination}: {detail[-1] if detail else result.returncode}")


def wait_ready(pool: Pool, instance: Instance, *, log: Callable[[str], None]) -> str:
    deadline = time.monotonic() + pool.boot_timeout_seconds
    seen = False
    while time.monotonic() < deadline:
        peer = tailscale_peer(instance.name)
        seen = seen or peer is not None
        if peer and peer[1]:
            probe = subprocess.run(["ssh", *SSH_OPTS, f"{pool.user}@{peer[0]}", f"test -f {READY_FILE}"],
                                   capture_output=True, timeout=30)
            if probe.returncode == 0:
                remember_tailnet(pool)
                return peer[0]
        time.sleep(5)
    reason = "on the tailnet, but setup did not finish or SSH failed"
    if not seen:
        reason = (f"never appeared on this host's tailnet ({tailnet_name(tailscale_status()) or 'unknown'}); "
                  f"setup was still running, or {pool.tailscale_key} is invalid or from another tailnet")
    raise CloudError(f"not ready after {pool.boot_timeout_seconds}s: {reason}")


_engine_locks: dict[str, threading.Lock] = {}
_engine_locks_guard = threading.Lock()


def _engine_lock(key: str) -> threading.Lock:
    with _engine_locks_guard:
        return _engine_locks.setdefault(key, threading.Lock())


ENYO_NET_MAGIC = b"ENYONNUE"
NET_ARCH_ERROR = re.compile(r"is not\s+format 1 / architecture (\d+)(?:-(\d+))?")


def enyo_net_arch(path: Path) -> int | None:
    """Architecture of an Enyo net (u32 LE at offset 12), else None.

    Any format: enyo-29 nets are format 3 (version bytes 03000000), and a
    build's CMake decides which formats and architectures it accepts.
    """
    try:
        with path.open("rb") as handle:
            header = handle.read(16)
    except OSError:
        return None
    if len(header) < 16 or header[:8] != ENYO_NET_MAGIC:
        return None
    return int.from_bytes(header[12:16], "little")


def nets_for_arch(directory: Path, low: int, high: int) -> list[Path]:
    """Enyo nets in a directory with an architecture in [low, high], newest first."""
    found: dict[Path, float] = {}
    for path in directory.glob("*"):
        real = path.resolve()
        if real in found or not real.is_file():
            continue
        arch = enyo_net_arch(real)
        if arch is not None and low <= arch <= high:
            found[real] = real.stat().st_mtime
    return sorted(found, key=lambda item: found[item], reverse=True)


def build_engine(pool: Pool, name: str, family: str, base: str, cached: Path, *, log: Callable[[str], None],
                 nets: list[Path] | None = None, build: Callable[..., None] | None = None) -> None:
    """Build enyo_<commit> on a cloud worker (or with ``build``) and cache the binary.

    The build embeds a default net, which must be an architecture that
    commit supports. The coordinator's reference.nn moves on with new
    architectures, so an older commit is tried with the run's own nets first,
    then reference.nn, then the newest net in its directory that the
    commit's CMake accepts.
    """
    tried: set[Path] = set()
    queue = [path.resolve() for path in [*(nets or []), expand_path(pool.engine_net)]
             if enyo_net_arch(path.resolve()) is not None]
    error: CloudError | None = None
    while queue:
        net = queue.pop(0)
        if net in tried:
            continue
        tried.add(net)
        try:
            (build or _build_engine)(pool, name, family, base, cached, net, log=log)
            return
        except CloudError as exc:
            error = exc
            match = NET_ARCH_ERROR.search(str(exc))
            if not match:
                raise
            low = int(match.group(1))
            high = int(match.group(2) or low)
            log(f"{name}: {base} needs a net of architecture {low}-{high}; {net.name} is {enyo_net_arch(net)}")
            queue.extend(path for path in nets_for_arch(expand_path(pool.engine_net).parent, low, high)
                         if path not in tried)
    raise error or CloudError(f"{name}: no Enyo net to build {base} with")


def _build_engine(pool: Pool, name: str, family: str, base: str, cached: Path, net: Path, *,
                  log: Callable[[str], None]) -> None:
    commit, tune = enyo_commit(base)
    repo = expand_path(pool.engine_repo)
    check = subprocess.run(["git", "-C", str(repo), "rev-parse", "-q", "--verify", f"{commit}^{{commit}}"],
                           capture_output=True, text=True)
    if check.returncode != 0:
        raise CloudError(f"{base}: commit {commit} not found in {repo}")
    log(f"{name}: building {base} for {family} with {net.name} (once; cached afterwards)")
    llvm = pool.llvm_version
    ssh(name, (
        f"command -v clang++-{llvm} >/dev/null && command -v cmake >/dev/null && test -d /usr/include/c++/14 || {{ "
        "set -e; export DEBIAN_FRONTEND=noninteractive; "
        "curl -fsSL https://apt.llvm.org/llvm.sh -o /tmp/llvm.sh; "
        f"sudo bash /tmp/llvm.sh {llvm} >/tmp/llvm.log 2>&1; "
        # <print> needs GCC 14's libstdc++; 24.04 defaults to 13.
        "sudo apt-get install -yq cmake libstdc++-14-dev >/dev/null; }"
    ))
    src, home = f"build/{base}", f"build/home-{base}"
    ssh(name, f"rm -rf ~/{src} ~/{home} && mkdir -p ~/{src} ~/{home}/assets/nets")
    rsync([str(net)], f"{name}:{home}/assets/nets/reference.nn", "-L")
    # Older commits embed ~/assets/nets/reference.net instead.
    ssh(name, f"ln -sfn reference.nn ~/{home}/assets/nets/reference.net")
    archive = subprocess.Popen(["git", "-C", str(repo), "archive", "--format=tar", commit], stdout=subprocess.PIPE)
    untar = subprocess.run(["ssh", *SSH_OPTS, name, f"tar -x -C ~/{src}"], stdin=archive.stdout,
                           capture_output=True, text=True)
    archive.wait()
    if archive.returncode or untar.returncode:
        raise CloudError(f"{name}: could not send {base} sources")
    # deploy.sh wants a clean git checkout and installs into $HOME/assets/engines.
    result = ssh(name, (
        f"set -e; cd ~/{src}; "
        f"git init -q && git add -A && git -c user.name=forge -c user.email=forge@localhost commit -qm {commit}; "
        f"HOME=~/{home} CC=clang-{llvm} CXX=clang++-{llvm} LLVM_PROFDATA=llvm-profdata-{llvm} "
        f"scripts/deploy.sh --candidate > ~/{src}.log 2>&1 || {{ tail -20 ~/{src}.log >&2; exit 1; }}; "
        f"grep 'bench nodes' ~/{src}.log"
    ), check=False)
    if result.returncode != 0:
        raise CloudError(f"{name}: building {base} failed:\n{result.stderr.strip()}")
    log(f"{name}: {base} {result.stdout.strip().removeprefix('==> ')}")
    cached.parent.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_name(f".{base}.tmp")
    rsync([f"{name}:{src}/{'build-tune' if tune else 'build'}/enyo"], str(tmp))
    tmp.replace(cached)


def enyo_commit(base: str) -> tuple[str, bool]:
    """Commit of an enyo_<commit> binary, and whether it is the _tune build (SPSA)."""
    name = base.removeprefix("enyo_")
    return name.removesuffix("_tune"), name.endswith("_tune")


def engine_cache(pool: Pool, base: str, *, home_built: bool = False) -> Path:
    """Cached binary of enyo_<commit>; home-built ones are kept apart.

    They are linked differently (statically), so a run uses one kind for both
    of its engines and neither gains from how it was built.
    """
    return pool.state_dir / "engines" / (pool.family + ("-home" if home_built else "")) / base


def run_enyo_bases(run: str) -> list[str]:
    bases = [path.resolve().name for path in run_engines(run)]
    return list(dict.fromkeys(base for base in bases if base.startswith("enyo_")))


def uses_home_built(pool: Pool, run: str) -> bool:
    bases = run_enyo_bases(run)
    if not bases or all(engine_cache(pool, base).exists() for base in bases):
        return False
    return all(engine_cache(pool, base, home_built=True).exists() for base in bases)


def home_build_script(base: str, arch: str, llvm: int) -> str:
    """Build enyo_<commit> for another CPU, and natively at -O1 to know its bench.

    The compiler is wrapped because older commits only know -march=native. The
    build host may be unable to run the result, so the instance checks it
    against the native build's node count. Static: the instances' glibc is
    older than the build host's.
    """
    tune = " -DENYO_TUNE=ON" if enyo_commit(base)[1] else ""
    return f"""set -e
{{ echo 1000 > /proc/self/oom_score_adj; }} 2>/dev/null || true
cd ~/.cache/forge/cloud-build/{base}
root=$PWD
mkdir -p bin
for tool in clang clang++; do
    cat > bin/$tool <<'WRAPPER'
#!/bin/bash
args=()
for arg in "$@"; do
    case "$arg" in
        -march=native) arg=-march={arch} ;;
        -mtune=native) arg=-mtune={arch} ;;
    esac
    args+=("$arg")
done
exec "$(basename "$0")-{llvm}" "${{args[@]}}"
WRAPPER
    chmod +x bin/$tool
done
export HOME=$root/home
cd src
git init -q && git add -A && git -c user.name=forge -c user.email=forge@localhost commit -qm {base}
build() {{ nice -n 19 cmake --build "$1" -j "$(nproc)" --target enyo; }}
{{
    CC=$root/bin/clang CXX=$root/bin/clang++ LDFLAGS=-static \
        cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENYO_PGO=off{tune}
    build build
    CC=clang-{llvm} CXX=clang++-{llvm} \
        cmake -S . -B build-verify -DCMAKE_BUILD_TYPE=None -DCMAKE_CXX_FLAGS="-O1 -march=native -DNDEBUG"{tune}
    build build-verify
}} > ../build.log 2>&1 || {{ tail -30 ../build.log >&2; exit 1; }}
nodes=$(nice -n 19 ./build-verify/enyo bench | awk '/^Nodes searched:/ {{ print $3 }}')
[ -n "$nodes" ] || {{ echo "no bench result" >&2; exit 1; }}
echo "nodes=$nodes"
"""


def _build_at_home(pool: Pool, name: str, _family: str, base: str, cached: Path, net: Path, *,
                   log: Callable[[str], None]) -> None:
    commit, repo = enyo_commit(base)[0], expand_path(pool.engine_repo)
    arch = FAMILY_ARCH[pool.family]
    log(f"{name}: building {base} for {pool.family} ({arch}) with {net.name}")
    work = f".cache/forge/cloud-build/{base}"
    ssh(name, f"rm -rf ~/{work} && mkdir -p ~/{work}/src ~/{work}/home/assets/nets")
    rsync([str(net)], f"{name}:{work}/home/assets/nets/reference.nn", "-L")
    ssh(name, f"ln -sfn reference.nn ~/{work}/home/assets/nets/reference.net")
    archive = subprocess.Popen(["git", "-C", str(repo), "archive", "--format=tar", commit], stdout=subprocess.PIPE)
    untar = subprocess.run(["ssh", *SSH_OPTS, name, f"tar -x -C ~/{work}/src"], stdin=archive.stdout,
                           capture_output=True, text=True)
    archive.wait()
    if archive.returncode or untar.returncode:
        raise CloudError(f"{name}: could not send {base} sources")
    result = ssh(name, "bash -s", input_text=home_build_script(base, arch, pool.llvm_version), check=False)
    match = re.search(r"^nodes=(\d+)$", result.stdout, re.MULTILINE)
    if result.returncode != 0 or not match:
        raise CloudError(f"{name}: building {base} failed:\n{result.stderr.strip()}")
    cached.parent.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_name(f".{base}.tmp")
    rsync([f"{name}:{work}/src/build/enyo"], str(tmp))
    cached.with_name(f"{base}.nodes").write_text(match.group(1), encoding="utf-8")
    tmp.replace(cached)
    ssh(name, f"rm -rf ~/{work}", check=False)
    log(f"{name}: {base} ready (bench nodes {match.group(1)})")


def build_at_home(pool: Pool, bases: list[str], *, log: Callable[[str], None],
                  nets: list[Path] | None = None) -> bool:
    """Build the missing engines on the pool's build host; False if it cannot.

    Never raises: the instances build what is missing themselves.
    """
    from .holds import host_hold_limit, limit_is_pause

    if not pool.build_host or pool.family not in FAMILY_ARCH:
        return False
    for base in bases:
        cached = engine_cache(pool, base, home_built=True)
        lock = pool.state_dir / "locks" / f"build-{pool.family}-{base}.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("w") as handle:
            # A build started when the engine was deployed may still be running.
            fcntl.flock(handle, fcntl.LOCK_EX)
            if cached.exists():
                continue
            limit = host_hold_limit(pool.build_host)
            if limit is not None and limit_is_pause(limit):
                log(f"{pool.build_host}: paused; {base} is built on the cloud worker")
                return False
            try:
                build_engine(pool, pool.build_host, pool.family, base, cached, log=log, nets=nets,
                             build=_build_at_home)
            except (CloudError, OSError, subprocess.SubprocessError) as exc:
                log(f"{exc}\n{pool.build_host}: {base} is built on the cloud worker instead")
                return False
    return True


def wants_home_build(pool: Pool, run: str) -> bool:
    bases = run_enyo_bases(run) if pool.build_host else []
    return (any(not engine_cache(pool, base).exists() for base in bases)
            and not uses_home_built(pool, run))


def check_bench(name: str, path: Path, cached: Path) -> None:
    expected = cached.with_name(f"{cached.name}.nodes").read_text(encoding="utf-8").strip()
    result = ssh(name, f"{shlex.quote(str(path))} bench | awk '/^Nodes searched:/ {{ print $3 }}'", check=False)
    if result.stdout.strip() != expected:
        raise CloudError(f"{name}: {cached.name} from {cached.parent.name} has bench nodes "
                         f"{result.stdout.strip() or 'none'}, expected {expected}")


def install_run_engines(pool: Pool, instance: Instance, run: str, *, log: Callable[[str], None]) -> None:
    family, nets, engines = instance.type.split(".", 1)[0], run_nets(run), run_engines(run)
    if uses_home_built(pool, run):
        try:
            for engine in engines:
                install_engine(pool, instance.name, family, engine, log=log, nets=nets, home_built=True)
            return
        except (CloudError, OSError) as exc:
            log(f"{instance.name}: {exc}; building its engines here")
    for engine in engines:
        install_engine(pool, instance.name, family, engine, log=log, nets=nets)


def install_engine(pool: Pool, name: str, family: str, path: Path, *, log: Callable[[str], None],
                   nets: list[Path] | None = None, home_built: bool = False) -> None:
    """Put an engine (a link or a binary) at the same path on a cloud worker.

    ``enyo_<commit>`` binaries are rebuilt for the cloud CPU (see
    build_engine); anything else, Stockfish included, is copied as is.
    """
    target = path.resolve()
    base = target.name
    if base.startswith("enyo_"):
        cached = engine_cache(pool, base, home_built=home_built)
        with _engine_lock(f"{family}/{base}"):
            if not cached.exists() and not home_built:
                build_engine(pool, name, family, base, cached, log=log, nets=nets)
        ssh(name, f"mkdir -p {shlex.quote(str(target.parent))}")
        rsync([str(cached)], f"{name}:{target}")
        if home_built:
            check_bench(name, target, cached)
    else:
        rsync([str(target)], f"{name}:/", "--relative", "--omit-dir-times")
    if path.is_symlink():
        ssh(name, f"mkdir -p {shlex.quote(str(path.parent))} && "
                  f"ln -sfn {shlex.quote(str(target))} {shlex.quote(str(path))}")
    ssh(name, f"printf 'uci\\nquit\\n' | {shlex.quote(str(path))} | grep -q uciok")


def install_engines(pool: Pool, name: str, family: str, *, log: Callable[[str], None]) -> None:
    for raw in pool.engines:
        link = expand_path(raw)
        if not link.is_symlink():
            log(f"{name}: skip {raw} (not an engine link)")
            continue
        try:
            install_engine(pool, name, family, link, log=log)
        except CloudError as exc:
            log(f"{name}: skip {raw}: {exc}")


def run_nets(run: str) -> list[Path]:
    """Enyo nets a run uses (its inputs), to embed when building its engines."""
    try:
        manifest = read_json(run_dir_for_name(run) / "manifest.json")
    except (OSError, ValueError):
        return []
    requirements = manifest.get("requirements") if isinstance(manifest, dict) else None
    inputs = requirements.get("inputs") if isinstance(requirements, dict) else None
    nets = []
    for item in inputs if isinstance(inputs, list) else []:
        raw = item.get("path") if isinstance(item, dict) else None
        if raw and enyo_net_arch(expand_path(str(raw)).resolve()) is not None:
            nets.append(expand_path(str(raw)))
    return nets


def run_engines(run: str) -> list[Path]:
    """Engines a run's manifest requires (sprt's candidate and reference).

    A run may name engines directly (~/assets/engines/enyo_fc5052b,
    ~/assets/engines/stockfish) instead of through the pool's engine links;
    a cloud worker that lacks one fails setup and never joins.  One missing
    on the coordinator (paused when it was deployed) is still returned:
    enyo_<commit> is built from source, so only its commit is needed.
    """
    try:
        manifest = read_json(run_dir_for_name(run) / "manifest.json")
    except (OSError, ValueError):
        return []
    requirements = manifest.get("requirements") if isinstance(manifest, dict) else None
    commands = requirements.get("commands") if isinstance(requirements, dict) else None
    paths: list[Path] = []
    for item in commands if isinstance(commands, list) else []:
        if not isinstance(item, dict) or str(item.get("name")) not in ENGINE_COMMANDS or not item.get("path"):
            continue
        path = expand_path(str(item["path"]))
        if path not in paths:
            paths.append(path)
    return paths


def check_work(run: str) -> None:
    """Refuse a launch when every task of the run is already being played."""
    from .manifest import load_manifest
    from .spsa import spsa_config, spsa_fully_issued, spsa_is_async
    from .workers import run_pending_task_count

    path = run_dir_for_name(run) / "manifest.json"
    if not path.exists():
        return
    manifest = load_manifest(path)
    if manifest.get("kind") == "spsa" and spsa_is_async(spsa_config(manifest)):
        # Its shards grow with the workers until the last ticket is out.
        idle = spsa_fully_issued(path, spsa_config(manifest))
    else:
        idle = run_pending_task_count(manifest, lease_seconds=600) == 0
    if idle:
        raise CloudError("the run has no work left to hand out; its last games are being played")


def has_commit(repo: Path, commit: str) -> bool:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "-q", "--verify", f"{commit}^{{commit}}"],
                          capture_output=True).returncode == 0


def check_engines(pool: Pool, run: str) -> None:
    """Refuse a launch whose instances could not get the run's engines."""
    repo = expand_path(pool.engine_repo)
    for path in run_engines(run):
        base = path.resolve().name
        if not base.startswith("enyo_"):
            if not path.exists():
                raise CloudError(f"engine {path} is not on this host, so cloud workers cannot get it")
            continue
        commit = enyo_commit(base)[0]
        if engine_cache(pool, base).exists() or engine_cache(pool, base, home_built=True).exists() or has_commit(repo, commit):
            continue
        subprocess.run(["git", "-C", str(repo), "fetch", "-q", "origin"], capture_output=True, timeout=120,
                       stdin=subprocess.DEVNULL)
        if not has_commit(repo, commit):
            raise CloudError(f"cannot build {base} for cloud workers: commit {commit} not found in {repo}")


def provision(pool: Pool, instance: Instance, ip: str, *, log: Callable[[str], None],
              pool_engines: bool = True) -> None:
    coordinator = (tailscale_status().get("Self") or {}).get("DNSName", "").rstrip(".")
    if not coordinator:
        raise CloudError("the coordinator has no Tailscale DNS name")
    from .config import default_coordinator_host

    coord_alias = default_coordinator_host() or os.uname().nodename.split(".")[0]
    ensure_ssh_include()
    set_ssh_host(instance.name, ip, pool.user)
    key = worker_key()
    rsync([str(key)], f"{instance.name}:.ssh/id_ed25519")
    ssh(instance.name, "cat > ~/.ssh/config && chmod 600 ~/.ssh/config ~/.ssh/id_ed25519", input_text=(
        f"Host {coord_alias}\n    HostName {coordinator}\n    User {os.environ.get('USER', pool.user)}\n"
        "    IdentityFile ~/.ssh/id_ed25519\n    StrictHostKeyChecking no\n"
        "    UserKnownHostsFile /dev/null\n    LogLevel ERROR\n"
    ))
    ssh(instance.name, f"ssh -o BatchMode=yes {coord_alias} true")
    paths = [str(expand_path(item)) for item in pool.sync if expand_path(item).exists()]
    if paths:
        rsync(paths, f"{instance.name}:/", "--relative", "--omit-dir-times")
    if pool_engines:
        install_engines(pool, instance.name, instance.type.split(".", 1)[0], log=log)


# --- Scaling -----------------------------------------------------------------

def run_lock(run: str):
    path = cache_dir() / "cloud" / "locks" / f"{run}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def set_problem(run: str, pool_name: str, text: str, *, source: str = "launch") -> None:
    """Record why a run lacks cloud workers, for ``forge status``.

    ``source`` is the instance, or "launch" when none was started: each has its
    own file, so one worker joining does not hide another's failure.
    """
    path = run_dir_for_name(run) / f"cloud-problem.{pool_name}.{source}.json"
    try:
        if path.parent.is_dir():
            write_json(path, {"pool": pool_name, "problem": text, "at_epoch": time.time()})
    except OSError:
        pass


def clear_problems(run: str, pool_name: str) -> None:
    try:
        for path in run_dir_for_name(run).glob(f"cloud-problem.{pool_name}.*.json"):
            path.unlink(missing_ok=True)
    except OSError:
        pass


def short_problem(text: str) -> str:
    """An AWS error without its command, retry count and encoded details."""
    if "InsufficientInstanceCapacity" in text:
        return ("no spot machine free" if "Spot" in text else "no machine free") + " at AWS right now"
    match = re.search(r"An error occurred \((\w+)\) when calling the \w+ operation[^:]*: (.*)", text, re.S)
    if match:
        text = f"{match.group(1)}: {match.group(2).split(' Encoded authorization')[0]}"
    return text if len(text) <= 200 else text[:197] + "..."


def problem_texts(run_dir: Path) -> list[str]:
    texts = []
    for path in sorted(run_dir.glob("cloud-problem.*.json")):
        try:
            item = read_json(path)
            at = time.strftime("%H:%M", time.localtime(float(item["at_epoch"])))
            texts.append(f"{item['pool']} (cloud launch failed {at}: {short_problem(str(item['problem']))})")
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return texts


def forge_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script_path()), *args], capture_output=True, text=True,
                          stdin=subprocess.DEVNULL)


def run_is_live(run: str) -> bool:
    try:
        from .status import load_live_run_summaries, run_current

        return any(Path(item["manifest"]).parent.name == run and run_current(item)
                   for item in load_live_run_summaries(lease_seconds=600))
    except Exception:
        return run_dir_for_name(run).exists()


def symlinked_inputs(run: str) -> list[Path]:
    """Targets of a run's symlinked inputs.

    Forge copies a shared-home input link as a link: home workers already
    hold its target, a new cloud worker does not.
    """
    try:
        manifest = read_json(run_dir_for_name(run) / "manifest.json")
    except (OSError, ValueError):
        return []
    requirements = manifest.get("requirements") if isinstance(manifest, dict) else None
    inputs = requirements.get("inputs") if isinstance(requirements, dict) else None
    paths: list[Path] = []
    for item in inputs if isinstance(inputs, list) else []:
        raw = item.get("path") if isinstance(item, dict) else None
        if not raw:
            continue
        link = expand_path(str(raw))
        if link.is_symlink() and link.resolve().exists():
            paths.extend([link, link.resolve()])
    return paths


def sync_run_inputs(instance: Instance, run: str) -> None:
    paths = symlinked_inputs(run)
    if paths:
        rsync([str(path) for path in paths], f"{instance.name}:/", "--relative", "--omit-dir-times")


def failure_detail(result: subprocess.CompletedProcess[str]) -> str:
    """The line of a failed ``forge worker set`` that says what went wrong."""
    lines = [line.strip() for line in f"{result.stdout}\n{result.stderr}".splitlines() if line.strip()]
    for marker in ("command failed", "FAILED", "failed"):
        for line in lines:
            if marker in line:
                return line
    return lines[-1] if lines else f"rc={result.returncode}"


def join_lock(run: str) -> contextlib.AbstractContextManager[Any]:
    """An SPSA run takes one machine at a time.

    It gets new shards for each; the next machine would count those as free
    for itself and stand idle.
    """
    if not run.startswith("spsa-"):
        return contextlib.nullcontext()
    path = cache_dir() / "cloud" / "locks" / f"{run}.join.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def join_run(pool: Pool, instance: Instance, run: str, *, log: Callable[[str], None]) -> None:
    sync_run_inputs(instance, run)
    install_run_engines(pool, instance, run, log=log)
    detail = ""
    for attempt in range(6):
        with join_lock(run):
            result = forge_cli("worker", "set", f"{instance.name}={pool.worker_profile}:max", run, "--no-notify")
        if result.returncode == 0:
            log(f"{instance.name}: joined {run}")
            return
        detail = failure_detail(result)
        log(f"{instance.name}: worker set failed ({detail}); retrying")
        time.sleep(20)
    raise CloudError(f"could not join the run: {detail}")


def bring_up(pool: Pool, instance: Instance, run: str, *, log: Callable[[str], None]) -> bool:
    try:
        ip = wait_ready(pool, instance, log=log)
        # Only the engines the run names (join_run): the pool's candidate and
        # reference links may point at builds the run never plays.
        provision(pool, instance, ip, log=log, pool_engines=False)
        if not run_is_live(run):
            log(f"{instance.name}: {run} is no longer active; terminating")
            terminate(pool, [instance.id])
            return False
        join_run(pool, instance, run, log=log)
        return True
    except (CloudError, OSError, subprocess.SubprocessError) as exc:
        problem = str(exc)
        log(f"{instance.name}: {problem}")
    set_problem(run, pool.name, f"{instance.name}: {problem}", source=instance.name)
    log(f"{instance.name}: terminating {instance.id}")
    try:
        terminate(pool, [instance.id])
    except CloudError as exc:
        log(f"{instance.name}: terminate failed: {exc}")
    set_ssh_host(instance.name, None)
    return False


def drain(instance: Instance, run: str) -> None:
    forge_cli("worker", "set", f"{instance.name}:0", run, "--force", "--no-notify")


def _request_path(run: str, pool_name: str) -> Path:
    return run_dir_for_name(run) / f"cloud-request.{pool_name}"


def note_request(run: str, pool_name: str) -> str:
    """Mark this as the run's latest request, so that aws:0 stops one still building engines."""
    token = f"{time.time()}-{os.getpid()}"
    try:
        _request_path(run, pool_name).write_text(token, encoding="utf-8")
    except OSError:
        pass
    return token


def latest_request(run: str, pool_name: str) -> str:
    try:
        return _request_path(run, pool_name).read_text(encoding="utf-8")
    except OSError:
        return ""


def deadline_path(pool: Pool, instance_id: str) -> Path:
    return pool.state_dir / "deadlines" / instance_id


def set_deadline(pool: Pool, instances: list[Instance], deadline: float, *,
                 log: Callable[[str], None], reschedule: bool = False) -> None:
    """Note when these instances are to end; a later request replaces an earlier one.

    ``reschedule`` also moves the shutdown each running instance has set for
    itself, or it would still stop at the time it was started with.
    """
    for instance in instances:
        path = deadline_path(pool, instance.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(deadline), encoding="utf-8")
        if reschedule:
            minutes = pool.max_hours * 60
            if deadline != math.inf:
                minutes = min(minutes, max(1, math.ceil((deadline - time.time()) / 60)) + LIFETIME_GRACE_MINUTES)
            try:
                ssh(instance.name, f"sudo -n shutdown -c; sudo -n shutdown -h +{minutes}", timeout=60)
            except (CloudError, OSError, subprocess.SubprocessError) as exc:
                log(f"{instance.name}: its own shutdown was not moved, it may stop sooner: {exc}")


def clear_deadline(pool: Pool, instances: list[Instance], *, log: Callable[[str], None]) -> None:
    """Keep these instances until their run ends, whatever ``--for`` said before."""
    limited = [item for item in instances if machine_deadline(item.id) is not None]
    if limited:
        # Not deleted: the process that waits for the old deadline has to see it.
        set_deadline(pool, limited, math.inf, log=log, reschedule=True)
        log(f"cloud: {' '.join(item.name for item in limited)}: staying until the run ends")


def instance_deadline(pool: Pool, instance_id: str, default: float) -> float:
    try:
        return float(deadline_path(pool, instance_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def expire(pool: Pool, run: str, instances: list[Instance], deadline: float, *,
           log: Callable[[str], None]) -> None:
    """Remove the instances of a ``--for`` request at its deadline, unless they are gone already.

    The deadline is read again all the time: a later ``--for`` moves it.
    """
    ids = {item.id for item in instances}
    while (left := max(instance_deadline(pool, item, deadline) for item in ids) - time.time()) > 0:
        if left == math.inf and not run_is_live(run):
            return  # the end of the run removes them
        time.sleep(min(60.0, left))
    with run_lock(run):
        live = [item for item in list_instances(pool, run) if item.id in ids]
        if not live:
            return
        try:
            for instance in live:
                drain(instance, run)
        finally:
            terminate(pool, [item.id for item in live])
        for instance in live:
            set_ssh_host(instance.name, None)
            deadline_path(pool, instance.id).unlink(missing_ok=True)
        forget_hosts(run, {item.name for item in live})
    log(f"cloud: {run} {pool.name} time is up; terminated " + " ".join(item.name for item in live))


# Instances of the run before count against the quota for a minute or two after
# they were terminated.
QUOTA_ERRORS = ("MaxSpotInstanceCountExceeded", "VcpuLimitExceeded")
QUOTA_ATTEMPTS = 16
QUOTA_RETRY_SECONDS = 20


def scale(pool: Pool, run: str, cores: int | None, *, log: Callable[[str], None] = print,
          lifetime: float | None = None) -> int:
    """Bring a run's cloud capacity in this pool to ``cores`` (None: as much as the quota allows).

    Instances started with a ``lifetime`` (seconds from launch) are removed
    when it ends; this call then lasts until that is done.  Instances the
    run already has get the same deadline, later or sooner than before;
    without a ``lifetime`` they all stay until the run ends.
    ``aws:max`` starts instances only for a run that has none.
    """
    try:
        ending: list[Instance] = []
        for attempt in range(QUOTA_ATTEMPTS):
            try:
                result = _scale(pool, run, cores, log=log, lifetime=lifetime, ending=ending)
                break
            except CloudError as exc:
                if attempt + 1 == QUOTA_ATTEMPTS or not any(code in str(exc) for code in QUOTA_ERRORS):
                    raise
            # Outside the run's lock: aws:0 has to get through meanwhile.
            log(f"cloud: {run} {pool.name}: AWS still counts machines that are shutting down; asking again")
            request = latest_request(run, pool.name)
            time.sleep(QUOTA_RETRY_SECONDS)
            if latest_request(run, pool.name) != request or not run_is_live(run):
                log(f"cloud: {run} {pool.name}: the run ended or got another request meanwhile; not starting any")
                return 0
        if ending:
            # Outside the run's lock: aws:0 and a later --for have to get through.
            expire(pool, run, ending, time.time(), log=log)
        return result
    except (CloudError, OSError, subprocess.SubprocessError) as exc:
        set_problem(run, pool.name, str(exc))
        raise


def _scale(pool: Pool, run: str, cores: int | None, *, log: Callable[[str], None],
           lifetime: float | None = None, ending: list[Instance], replacing: bool = False) -> int:
    requested_zero = cores == 0
    if requested_zero:
        clear_problems(run, pool.name)
    no_quota = f"no free {pool.market} quota in {pool.region}"
    request = note_request(run, pool.name)
    # aws:max with instances running starts none, so a failed build must not
    # keep --for from ending them.
    if not requested_zero and wants_home_build(pool, run) and not (cores is None and list_instances(pool, run)):
        # Before paying for an instance, and outside the run's lock: aws:0
        # has to get through meanwhile.
        check_tailnet(pool)
        check_engines(pool, run)
        build_at_home(pool, run_enyo_bases(run), log=log, nets=run_nets(run))
        if latest_request(run, pool.name) != request or not run_is_live(run):
            log(f"cloud: {run} {pool.name}: the run ended or got another request during the build; not starting any")
            return 0
    types = instance_types(pool)
    with run_lock(run):
        current = list_instances(pool, run)
        have = sum(types.get(item.type, {"cores": 0})["cores"] for item in current)
        if cores is not None or not current:
            # This request says how many cores there are to be: machines lost
            # before it are not to be replaced on top.
            settle_lost(pool, unsettled(pool, run) - {item.id for item in current})
        if replacing:
            cores = have + (cores or 0)
        if cores is None and current:
            # aws:max allocates once. Again, it only sets the end: --for, or
            # the run's own without it. A number of cores asks for more.
            cores = have
        if cores is None:
            vcpus_per_core = max(info["vcpus"] // max(1, info["cores"]) for info in types.values())
            cores = have + free_vcpus(pool) // vcpus_per_core
        if cores < have:
            remaining = have
            removed = []
            for instance in reversed(current):  # newest first
                if remaining <= cores:
                    break
                drain(instance, run)
                removed.append(instance)
                remaining -= types.get(instance.type, {"cores": 0})["cores"]
            terminate(pool, [item.id for item in removed])
            for instance in removed:
                set_ssh_host(instance.name, None)
            forget_hosts(run, {item.name for item in removed})
            log(f"cloud: {run} {pool.name} cores={have}->{remaining}; terminated "
                + " ".join(item.name for item in removed))
            return 0
        deadline = None if lifetime is None else time.time() + lifetime
        if cores == have:
            if have == 0 and not requested_zero:  # aws:max without any free quota
                log(f"cloud: {run} {pool.name}: {no_quota}")
                set_problem(run, pool.name, no_quota)
                return 1
            log(f"cloud: {run} {pool.name} cores={have} unchanged"
                + (f"; ending {' '.join(item.name for item in current)} at "
                   f"{time.strftime('%H:%M', time.localtime(deadline))}" if deadline is not None and current else ""))
            if deadline is not None and current:
                set_deadline(pool, current, deadline, log=log, reschedule=True)
                ending.extend(current)
            elif lifetime is None and current:
                clear_deadline(pool, current, log=log)
            return 0
        vcpus_per_core = max(info["vcpus"] // max(1, info["cores"]) for info in types.values())
        available = free_vcpus(pool) // vcpus_per_core
        wanted = cores - have
        if available < wanted:
            log(f"cloud: quota allows {available} more {pool.market} cores (asked for {wanted})")
            wanted = available
        if wanted <= 0:
            set_problem(run, pool.name, no_quota)
            return 1
        plan = plan_instances(wanted, types)
        if sum(types[name]["cores"] for name in plan) > available:
            # Rounding up to the smallest size overshot the quota.
            plan.sort(key=lambda name: types[name]["cores"])
            plan.pop(0)
        if not plan:
            set_problem(run, pool.name, f"{no_quota} for the smallest {pool.family} instance")
            return 1
        check_tailnet(pool)
        check_ssh_capacity(have + sum(types[name]["cores"] for name in plan))
        check_work(run)
        check_engines(pool, run)
        launched = launch_available(pool, plan, types, run, lifetime=lifetime, log=log)
        clear_problems(run, pool.name)
        planned, got = (sum(types[name]["cores"] for name in names) for names in (plan, [i.type for i in launched]))
        if got < planned:
            set_problem(run, pool.name, f"got {got} of {planned} cores; AWS has no more {pool.market} machines free")
        log(f"cloud: {run} {pool.name} cores={have}->{have + sum(types[i.type]['cores'] for i in launched)}; "
            "starting " + " ".join(f"{i.name}({i.type})" for i in launched)
            + (f" until {time.strftime('%H:%M', time.localtime(deadline))}" if deadline is not None else ""))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(launched))) as executor:
        results = list(executor.map(lambda item: bring_up(pool, item, run, log=log), launched))
    if replacing:
        # A --for given meanwhile has set the new machine's end already.
        for item in launched:
            if deadline is not None and not deadline_path(pool, item.id).exists():
                set_deadline(pool, [item], deadline, log=log)
        if deadline is not None:
            ending.extend(launched)
    elif deadline is not None and (current or any(results)):
        set_deadline(pool, launched, deadline, log=log)
        set_deadline(pool, current, deadline, log=log, reschedule=True)
        ending.extend(current + launched)
    elif lifetime is None and current:
        clear_deadline(pool, current, log=log)
    return 0 if all(results) else 1


# --- Machines AWS takes back -------------------------------------------------

WATCH_SECONDS = 30
WATCH_RUN_SECONDS = 120
REPLACE_RETRY_SECONDS = 300
# A new machine needs a minute or two before it plays.
REPLACE_MIN_SECONDS = 300
TAKEN_BACK = "Server.SpotInstanceTermination"


def settled_path(pool: Pool, instance_id: str) -> Path:
    return pool.state_dir / "settled" / instance_id


def settle_lost(pool: Pool, ids: set[str]) -> None:
    for instance_id in ids:
        path = settled_path(pool, instance_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def unsettled(pool: Pool, run: str) -> set[str]:
    """The run's machines, running or gone, that nobody has replaced or given up."""
    ids = set()
    for path in (pool.state_dir / "costs").glob("*.json"):
        try:
            if read_json(path).get("run") == run and not settled_path(pool, path.stem).exists():
                ids.add(path.stem)
        except (OSError, ValueError, SystemExit):
            continue
    return ids


def lost_instances(pool: Pool, run: str) -> dict[str, dict[str, Any]]:
    """The cost records of the machines AWS took back from this run, by instance id."""
    ids = unsettled(pool, run)
    if not ids:
        return {}
    try:
        rows = aws(pool, "ec2", "describe-instances", "--filters", f"Name=instance-id,Values={','.join(sorted(ids))}",
                   "--query", "Reservations[].Instances[].[InstanceId,State.Name,StateReason.Code]")
    except (CloudError, OSError, subprocess.SubprocessError):
        return {}
    return {row[0]: read_json(cost_path(pool, row[0])) for row in rows or []
            if row[1] in {"shutting-down", "terminated"} and row[2] == TAKEN_BACK}


def replace_lost(pool: Pool, run: str, lost: dict[str, dict[str, Any]], *,
                 log: Callable[[str], None]) -> bool:
    """Start as many cores as AWS took back, until the time the lost machines had."""
    names = " ".join(str(item["name"]) for item in lost.values())
    settle_costs(pool, run)
    for item in lost.values():
        set_ssh_host(str(item["name"]), None)
    forget_hosts(run, {str(item["name"]) for item in lost.values()})
    ends = [machine_deadline(instance_id) for instance_id in lost]
    lifetime = None if None in ends else max(end for end in ends if end is not None) - time.time()
    if lifetime is not None and lifetime < REPLACE_MIN_SECONDS:
        log(f"cloud: AWS took back {names}; too close to the end to replace")
        settle_lost(pool, set(lost))
        return True
    log(f"cloud: AWS took back {names}; starting a replacement")
    ending: list[Instance] = []
    try:
        failed = _scale(pool, run, sum(int(item["cores"]) for item in lost.values()), log=log,
                        lifetime=lifetime, ending=ending, replacing=True)
    except (CloudError, OSError, subprocess.SubprocessError) as exc:
        set_problem(run, pool.name, str(exc))
        log(f"cloud: {run} {pool.name}: {exc}")
        failed = 1
    if ending:
        threading.Thread(target=expire, args=(pool, run, ending, time.time()), kwargs={"log": log}).start()
    if failed:
        for instance_id in lost:
            settled_path(pool, instance_id).unlink(missing_ok=True)
        return False
    return True


def watch(pool: Pool, run: str, *, log: Callable[[str], None]) -> int:
    """Replace the machines AWS takes back, until the run ends; one watcher for each run."""
    path = cache_dir() / "cloud" / "locks" / f"{run}.{pool.name}.watch.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return 0
        run_checked = retry_at = 0.0
        while True:
            if time.time() - run_checked >= WATCH_RUN_SECONDS:
                if not run_is_live(run):
                    return 0
                run_checked = time.time()
            if time.time() >= retry_at and (lost := lost_instances(pool, run)) and run_is_live(run):
                if not replace_lost(pool, run, lost, log=log):
                    retry_at = time.time() + REPLACE_RETRY_SECONDS
            time.sleep(WATCH_SECONDS)


def spawn_watch(pool_name: str, run: str) -> None:
    with cloud_log_path(run).open("a", encoding="utf-8") as handle:
        subprocess.Popen(
            outliving_command([sys.executable, str(script_path()), "cloud", "watch", pool_name, run]),
            stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
        )


def forget_hosts(run: str, names: set[str]) -> None:
    """Drop terminated cloud hosts from a run's workers snapshot (resume would try them)."""
    path = run_dir_for_name(run) / "workers.json"
    if not names or not path.exists():
        return
    try:
        payload = read_json(path)
        entries = payload.get("workers")
        if not isinstance(entries, list):
            return
        kept = [item for item in entries
                if (item.get("host") if isinstance(item, dict) else str(item).split("=", 1)[0].split(":", 1)[0])
                not in names]
        if len(kept) != len(entries):
            write_json(path, {**payload, "workers": kept})
    except (OSError, ValueError):
        pass


RELEASE_ATTEMPTS = 3


def release_run(run: str, *, log: Callable[[str], None] = print) -> int:
    """Terminate every cloud worker of a run; never raises."""
    return release_runs([run], log=log)


def release_runs(runs: list[str], *, log: Callable[[str], None] = print) -> int:
    """Terminate every cloud worker of these runs, with one query per pool; never raises."""
    if not runs:
        return 0
    try:
        pools = cloud_pools()
    except SystemExit:
        return 0
    wanted = set(runs)
    label = runs[0] if len(runs) == 1 else f"{len(runs)} runs"
    terminated = 0
    for pool in pools.values():
        for attempt in range(RELEASE_ATTEMPTS):
            try:
                instances = [item for item in list_instances(pool, runs[0] if len(runs) == 1 else None,
                                                             states="pending,running,stopping,stopped")
                             if item.run in wanted]
                terminate(pool, [item.id for item in instances])
                for name in runs:
                    settle_costs(pool, name)
                break
            except CloudError as exc:
                log(f"cloud: {label}: could not release {pool.name} workers: {exc}")
                if attempt + 1 < RELEASE_ATTEMPTS:
                    time.sleep(5)
        else:
            continue
        for item in instances:
            set_ssh_host(item.name, None)
        for run in sorted({item.run for item in instances}):
            names = [item.name for item in instances if item.run == run]
            forget_hosts(run, set(names))
            log(f"cloud: {run}: terminated " + " ".join(names))
        terminated += len(instances)
    return terminated


def cloud_requests(workers_arg: str | None, pools: dict[str, Pool]) -> list[tuple[str, int | None]]:
    """Cloud capacity a run's ``--workers`` asks for.

    Inline lists name pools explicitly (``aws``, ``aws:16``); the default
    workers and workers files bring their enabled pools with their cores.
    """
    if workers_arg is not None and not expand_path(workers_arg).exists():
        return split_cloud_entries(workers_arg, pools)[1]
    if workers_arg is not None:
        # A resolved workers file (template runs, run snapshots) carries the
        # requests it was made from.
        try:
            carried = read_json(expand_path(workers_arg)).get("cloud")
        except (OSError, ValueError, AttributeError):
            carried = None
        if isinstance(carried, list):
            return [(str(item["pool"]), None if item.get("cores") is None else int(item["cores"]))
                    for item in carried if isinstance(item, dict) and str(item.get("pool")) in pools]
    file_pools = pools if workers_arg is None else cloud_pools(expand_path(workers_arg))
    return [(pool.name, pool_request(pool)) for pool in file_pools.values()
            if pool.enabled and pool.cores and pool.name in pools]


def carry_cloud_requests(payload: dict[str, Any], workers_arg: str | None) -> dict[str, Any]:
    """Keep a run's cloud requests in a resolved workers payload written to a file."""
    try:
        requests = cloud_requests(workers_arg, cloud_pools())
    except SystemExit:
        return payload
    if not requests:
        return payload
    return {**payload, "cloud": [{"pool": pool, "cores": cores} for pool, cores in requests]}


def start_cloud_requests(workers_arg: str | None, run: str, *, log: Callable[[str], None]) -> None:
    """Start background scaling for the cloud pools a run's workers ask for."""
    try:
        pools = cloud_pools()
        requests = cloud_requests(workers_arg, pools)
    except SystemExit as exc:
        log(f"cloud: {exc}")
        return
    for pool_name, cores in requests:
        spawn_scale(pool_name, cores, run)
        log(f"cloud: {run} starting {pool_name}:{'max' if cores is None else cores} in the background "
            f"(log: {cloud_log_path(run)})")


def cloud_log_path(run: str) -> Path:
    return run_dir_for_name(run) / "cloud.log"


def spawn_scale(pool_name: str, cores: int | None, run: str, lifetime: float | None = None) -> None:
    path = cloud_log_path(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        subprocess.Popen(
            outliving_command([sys.executable, str(script_path()), "cloud", "scale",
                               f"{pool_name}:{'max' if cores is None else cores}", run,
                               *([] if lifetime is None else ["--for", f"{math.ceil(lifetime / 60)}m"])]),
            stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
        )


# --- CLI ---------------------------------------------------------------------

def _log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def _pool(name: str | None = None) -> Pool:
    pools = cloud_pools()
    if not pools:
        raise SystemExit(f"cloud: no cloud pool in {config_workers_path()} (add an entry with a \"cloud\" object)")
    if name is None:
        return next(iter(pools.values()))
    if name not in pools:
        raise SystemExit(f"cloud: unknown pool {name!r} (configured: {', '.join(pools)})")
    return pools[name]


def cmd_cloud(args: argparse.Namespace) -> int:
    try:
        return _cmd_cloud(args)
    except CloudError as exc:
        raise SystemExit(f"cloud: {exc}") from None


def _cmd_cloud(args: argparse.Namespace) -> int:
    from .holds import parse_duration

    command = args.cloud_command
    if command == "scale":
        pools = cloud_pools()
        parsed = parse_cloud_entry(args.spec, pools)
        if parsed is None:
            raise SystemExit(f"cloud: expected POOL:CORES or POOL:max, got {args.spec!r}")
        lifetime = parse_duration(args.duration) if args.duration else None
        if parsed[1] != 0 and pools[parsed[0]].market == "spot":
            spawn_watch(parsed[0], args.run)
        return scale(pools[parsed[0]], args.run, parsed[1], log=_log, lifetime=lifetime)
    if command == "watch":
        return watch(_pool(args.pool), args.run, log=_log)
    if command == "build":
        return build_command(args.commits, detach=args.detach)
    if command == "ls":
        pool = _pool()
        types = instance_types(pool)
        instances = list_instances(pool, states="pending,running,stopping,stopped,shutting-down")
        settle_costs(pool)
        month = time.strftime("%Y-%m")
        spent = [item for item in cost_records()
                 if time.strftime("%Y-%m", time.localtime(float(item["started_epoch"]))) == month]
        if spent:
            print(f"this month: {cost_text(spent)}")
        if not instances:
            print("no cloud workers")
            return 0
        for item in instances:
            cores = types.get(item.type, {}).get("cores", "?")
            print(f"{item.name:14} {item.id:20} {item.type:14} cores={cores:<4} {item.lifecycle:9} "
                  f"{item.state:13} run={item.run or '-'} launched={item.launched}")
        return 0
    if command == "down":
        pool = _pool()
        instances = list_instances(pool, states="pending,running,stopping,stopped")
        if args.names:
            instances = [item for item in instances if item.name in args.names or item.id in args.names]
        elif args.run:
            instances = [item for item in instances if item.run == args.run]
        if not instances:
            print("no matching cloud workers")
            return 0
        for item in instances:
            if item.run:
                drain(item, item.run)
        terminate(pool, [item.id for item in instances])
        for item in instances:
            set_ssh_host(item.name, None)
            if item.run:
                forget_hosts(item.run, {item.name})
        print("terminated " + " ".join(item.name for item in instances))
        return 0
    if command == "setup":
        pool = _pool()
        instances = {item.name: item for item in list_instances(pool, states="running")}
        for name in args.names:
            if name not in instances:
                raise SystemExit(f"cloud: {name}: no running instance")
            peer = tailscale_peer(name)
            if not peer:
                raise SystemExit(f"cloud: {name}: not on the tailnet")
            provision(pool, instances[name], peer[0], log=_log)
            _log(f"{name}: ready at {peer[0]}")
        return 0
    raise SystemExit(f"cloud: unknown command {command!r}")


def build_command(commits: list[str], *, detach: bool) -> int:
    """``forge cloud build``: have engines ready before a run wants cloud workers."""
    pools = [pool for pool in cloud_pools().values() if pool.build_host]
    if not pools:
        print("cloud: no pool has a build_host; engines are built on the cloud workers")
        return 0
    if detach:
        path = pools[0].state_dir / "build.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            subprocess.Popen(outliving_command([sys.executable, str(script_path()), "cloud", "build", *commits]),
                             stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                             start_new_session=True)
        print(f"cloud: building {' '.join(commits)} on {pools[0].build_host} in the background (log: {path})")
        return 0
    ok = True
    for pool in pools:
        repo = expand_path(pool.engine_repo)
        bases = []
        for commit in commits:
            commit = commit.removeprefix("enyo_")
            if not has_commit(repo, commit):
                subprocess.run(["git", "-C", str(repo), "fetch", "-q", "origin"], capture_output=True, timeout=120,
                               stdin=subprocess.DEVNULL)
            short = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", f"{commit}^{{commit}}"],
                                   capture_output=True, text=True)
            if short.returncode != 0:
                raise CloudError(f"commit {commit} not found in {repo}")
            bases.append(f"enyo_{short.stdout.strip()}")
        ok = build_at_home(pool, bases, log=_log) and ok
    return 0 if ok else 1


def add_cloud_parser(sub: Any) -> None:
    cloud = sub.add_parser(
        "cloud",
        help="Ephemeral cloud workers (--workers aws:N, forge worker set aws:N RUN).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    cloud_sub = cloud.add_subparsers(dest="cloud_command", metavar="command", required=True)
    scale_parser = cloud_sub.add_parser("scale", help="Set a run's cloud cores: POOL:CORES or POOL:max (0 removes).")
    scale_parser.add_argument("spec")
    scale_parser.add_argument("run")
    scale_parser.add_argument("--for", dest="duration",
                              help="Remove the instances this starts after this long, boot included (20m, 3h).")
    build = cloud_sub.add_parser("build", help="Build engines for the cloud CPU on the pool's build_host.")
    build.add_argument("commits", nargs="+", help="Enyo commits.")
    build.add_argument("--detach", action="store_true", help="Return at once.")
    watch_parser = cloud_sub.add_parser("watch", help="Replace a run's machines that AWS takes back (started by scale).")
    watch_parser.add_argument("pool")
    watch_parser.add_argument("run")
    cloud_sub.add_parser("ls", help="List cloud workers.")
    down = cloud_sub.add_parser("down", help="Terminate cloud workers (default: all).")
    down.add_argument("names", nargs="*", help="Worker names or instance ids.")
    down.add_argument("--run", help="Only this run's workers.")
    setup = cloud_sub.add_parser("setup", help="Re-run provisioning on running workers.")
    setup.add_argument("names", nargs="+")
    cloud.set_defaults(func=cmd_cloud)
