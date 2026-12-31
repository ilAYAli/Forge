<img width="1522" height="935" alt="image" src="https://github.com/user-attachments/assets/4ea8d4a7-7abc-46a9-89b9-45338520529a" />
<p align="center">
    <sub>Forge running two distributed tasks: labeling and SPRT.</sub>
</p>

# Forge

Forge distributes manifest-defined work across workers you control.

It keeps each job in `runs/<name>/` with the materialized manifest, workers
file, logs, state files, declared outputs, and coordinator metadata. Workers
connect out through SSH/rsync; no daemon or database is required.

## Install

```sh
git clone git@github.com:ilAYAli/Forge.git ~/code/chess/forge
~/code/chess/forge/scripts/install.sh
```

`install.sh` links `~/.local/bin/forge` to the checkout and adds `~/.local/bin`
to PATH in the shell startup file (`~/.zshenv` for zsh, `~/.bashrc` and
`~/.profile` for bash). `forge update` finds each host's checkout through that
link. To set up another host, run
`ssh HOST sh -s < scripts/install.sh`: it clones into `~/code/chess/forge`
(or `FORGE_DIR`) if the checkout is missing. Running it again is safe.


example config:
~/.config/forge/config.yml
```
coordinator_host: "worker1"
notify_command: "/home/petter/code/chess/forge/scripts/forge_event_ntfy.sh"
template_dirs:
  - "~/.config/forge/templates"
```

Default workers, used when a command is given no `--workers`. Each `host` is an
SSH-reachable hostname; see [Workers](#workers) for every key.

~/.config/forge/workers.json
```json
{
  "schema": "forge.workers.v1",
  "workers": [
    {
      "host": "gpu-box",
      "profile": "linux",
      "resources": ["cpu", "gpu"],
      "env": {"CUDA_PATH": "/usr/local/cuda"}
    },
    {
      "host": "laptop",
      "profile": "mac",
      "python": "/opt/homebrew/bin/python3",
      "cache_dir": "~/Library/Caches/forge"
    },
    "linux-box"
  ]
}
```

## Basic Commands

```sh
forge --help
forge "cd ~/repo; git pull; cmake --build build"
forge sync ~/code/chess/enyo/net/default.net
forge sync /tmp/foo ~/bar
forge sync "$PWD/.codex/agents" ~/code/chess/nnue/
forge start manifest.json --workers worker1,worker2:50%
forge stop my-run
forge resume my-run
forge retry
forge worker set worker3:50%
forge worker set worker3:max
forge del --worker worker3
forge status
watch 'forge status --verbose'
forge update
```

Use `forge <command> --help` for full options.

`forge sync SOURCE [DESTINATION]` hashes the local file or directory contents and
synchronizes them to each selected worker host. When `DESTINATION` is omitted,
Forge uses the equivalent source path on each worker; paths beneath the
coordinator's home use each worker's own `~/`. A trailing `/` on a directory
destination places the source directory beneath it; the example above writes to
`~/code/chess/nnue/agents/`. Files whose destination already has the matching
size and SHA-256 are skipped. Extra destination files are not deleted.

## One-Shot Shell Commands

Run a shell command once selected workers:

```sh
forge hostname --workers worker1,worker3,worker2
```
or multiple commands at once using the configured workers:
```
forge '
    cd ~/path/to/forge
    git pull
    cmake --build build
'
```

`sh` waits, prints grouped output per host, and does not create run history.
Each host gets one slot unless `--workers` says otherwise.
Paths beneath the coordinator's home are rewritten relative to each worker's
home, so `forge "rm $PWD/net/file.nn"` dispatches `rm ~/code/.../net/file.nn`.
This also applies when paths are separate arguments, such as `forge ls $PWD/net`.
The `sh` prefix is optional when the complete first argument does not exactly
match a Forge command or installed template name. Forge does not split a quoted
command, so `forge "sprt foo bar"` runs that shell command while
`forge sprt ...` selects the `sprt` template.

```sh
forge sh --workers worker1,worker3,worker2 "hostname; git --version"
```

Every host runs concurrently; `--jobs N` caps how many run at once.

For long commands, `--detach` starts the command in the background on each
host and returns a job id at once. Each host keeps the job's output, pid and
exit code in `~/.forge/sh/<id>/`, so the job survives the coordinator's SSH
connection dropping. `--remote-timeout-seconds` then only bounds the launch.

```sh
forge sh --detach "cd ~/repo && git pull && cmake --build build"
forge jobs                      # recent detached jobs
forge jobs last                 # per-host status: running, ok, FAILED rc=N, LOST
forge jobs last --wait          # poll until every host finishes; rc 1 on any failure
forge jobs <id> --log worker1   # full output from one host
```

`scripts/deploy_enyo.sh <commit> --reference --detach` deploys Enyo this way.
A released version (`0.1`) stands for its commit, there and in `sprt_engine.sh`;
Forge shows the engine as `enyo_0.1` but files, run names and sprt.db keep the hash.

## Start Work

```sh
forge start manifest.json --workers worker1,worker2:4
forge start manifest.json --workers workers.json --run my-run --wait
forge start manifest.json --workers worker1,worker2:4 --run my-run
forge start manifest.json --workers workers.json --merge merged.txt
forge start manifest.json --workers workers.json --replace
```

`start` materializes `runs/<run>/manifest.json` and `workers.json`, syncs inputs,
checks prerequisites, launches workers, and optionally waits/merges. Fleet runs
never share a host: timed games must not compete. A new fleet run starts at
once on its hosts that no live fleet run uses, and its wait monitor adds each
of its other hosts (kept in `runs/<run>/deferred-hosts.json`) when it is free.
A run waits only when all its hosts are in use, or behind an earlier queued
run that shares a host; queued runs are shown in status/web. A run whose
hosts are unknown waits for every other fleet run, as before. Dead queue
monitors are restarted when a new run is queued or the coordinator web server
starts.

A run whose template takes its hosts (`"take_hosts": true`, for a run pinned to
chosen hosts such as a training on one GPU host) does not wait in that queue.
It takes its hosts from the running runs: their tasks on those hosts go back to
their queue (a resumable task keeps its progress) and the hosts show as limited
by that run. When it finishes or is stopped, the other runs get the hosts back.
Two such runs wait for each other only when they want the same host.
Worker setup runs in parallel and waits for each host's real success, failure,
or `--remote-timeout-seconds`; a faster host never cancels slower setup.

## Templates

Templates expand into ordinary manifests. Use the live template metadata for
the current catalog, configured defaults, required arguments, and optional
parameters:

```sh
forge template list
forge template show NAME
forge run NAME --help
```

`forge template show NAME` prints the complete template definition, including
its parameters, task command, inputs, outputs, and scheduling policy. On the
orchestrator, user-specific defaults and policy overrides live in
`~/.config/forge/templates/NAME.defaults.json`; they are not read from
workers. For example, `sprt.defaults.json` can provide the default engines,
network files, game count, and chunking policy for that machine
([`examples/sprt.defaults.json`](examples/sprt.defaults.json): both sides on
`reference.nn`, so `forge sprt` without net flags compares two engines on the
same net).

`forge NAME ...` is shorthand for `forge run NAME ...` when `NAME` is an
installed template. Command-line values override orchestrator-local defaults
from `~/.config/forge/templates/NAME.defaults.json`. Defaults are resolved only
on the coordinator; workers receive the resolved manifest and verified inputs.

Paths beneath the coordinator's home are mapped to the corresponding `~/` path
on each worker. Declared file inputs are content-hashed, transferred on demand,
and verified.

SPRT games run at `--tc` by default. `--depth N` or `--nodes N` replaces the
clock with a fixed search limit per move (both together apply both limits), so
the match measures the quality of the moves each side plays rather than its
speed:

```sh
forge sprt --candidate ... --games 2000 --depth 8
forge sprt --candidate ... --games 2000 --nodes 20000
```

`--candidate-tc` and `--reference-tc` give one side its own clock for a
time-odds match; the other side keeps `--tc`:

```sh
forge sprt --candidate ... --reference stockfish --tc 10+0.1 --candidate-tc 60+0.6
```

Such results are recorded with both clocks (`60+0.6 vs 10+0.1`, candidate
first).

## Self-Play Games For Training Data

```sh
forge run datagen --engine ~/assets/engines/enyo_f09a730 --net ~/assets/nets/NET.nn \
    --book ~/starts.epd --openings 1000000
```

`datagen` plays one fixed-node game (`--nodes`, default 5000) from each
position of the EPD file, in file order; `--first N` continues after the N
positions an earlier run played. `selfplay` plays every opening twice with
colours swapped, which at fixed nodes and with the same engine on both sides
gives nearly the same game twice. The PGNs hold moves and result only.

## Training On A GPU Host

```sh
forge run train-gpu --training enyo-29.5.1 --workers pwa-llm
forge stop train-enyo-29.5.1-<timestamp> --force   # pause now
forge resume train-enyo-29.5.1-<timestamp>         # continue from the last checkpoint
```

`train-gpu` runs `tools/bullet/train all` for `runs/TRAINING/build.resolved.json`
in the NNUE checkout (`--nnue-repo`, default `~/code/chess/nnue`) on the one
GPU host named. It takes that host's GPU and `--threads` CPU threads (default
20); other runs keep the rest of the host. `stop --force` ends the trainer at
once and keeps its checkpoints: work since the last saved checkpoint is done
again on resume. A plain `stop` waits for the training to finish.

`--workers` must name exactly that one host. The training then stays there:
a resume or a retry never moves it to another host, where its checkpoints
are not (`state/pins/` in the run folder records the host; remove that
file to move a training on purpose).

To continue a training on another GPU host in the same run:

```sh
forge move train-enyo-32.0.2-<timestamp> pwa-llm --wait --at-checkpoint
```

`move` stops the trainer (`--at-checkpoint`: after its next checkpoint),
copies `runs/TRAINING` with only its newest checkpoint from the old host to
the new one through the coordinator, points the run at the new host and
resumes it; the trainer continues after the copied checkpoint. `--wait`
first waits, in the background, until no other run has taken the new host,
for example a training still running there (log: `move.log` in the run
folder). The training data must already be on the new host.

Before the trainer, `train-gpu` and `train-dist` (on every host) run
`tools/bullet/trainer.sh check TRAINING` in the checkout and refuse to start
when it is behind origin/main, the trainer was built from other sources, or
the checkout has no `trainer.sh`. A training that already has checkpoints only
gets a warning, so resume and move keep working. `--allow-stale-trainer 1`
also turns the errors into warnings, for trials with an uncommitted trainer.

The run only trains. Run `./nnue train` afterwards for the gates, SPRT and
result commit: it finds the training complete and goes straight on.

## Training On Several GPU Hosts

```sh
forge run train-dist --training enyo-32.0.3 --workers pwa-hak,pwa-5090
```

`train-dist` trains one net on every named GPU host at once (local SGD, see
"Distributed local-SGD training" in the NNUE repo's `tools/bullet/README.md`).
Each host runs `tools/bullet/train run` on the same `runs/TRAINING/build.json`
and `architecture.json` (`--build`, `--arch`), does its share of every
superbatch from the full data list, and the coordinator averages the weights
every `--sync-every` superbatches (default 1; the build's `save_rate` must be
a multiple). The coordinator is the first of `--workers` (`--coordinator`
picks another); it is shard 0 and exports the net when the training ends.
Learning rate, batch-size schedule and checkpoint numbers stay those of the
build, so a run can start from another run's checkpoint on the same schedule.

Each rank is pinned to its host. Every host needs the training data, the
trainer built from the NNUE checkout, and, to resume, the same newest
checkpoint under `runs/TRAINING/checkpoints` (remove a newer partial one
first). A rank that fails is not retried alone: the others would wait for it
and then stop, so the run stops; `forge resume` restarts every rank from the
newest checkpoint. Do not pause one of the hosts (`forge worker set HOST:0`)
during the training: the other ranks wait `--sync-timeout-seconds` (default 1800)
and then fail. Progress shows the group's superbatch and, from the
coordinator, the group's kpos/s.

## Status

```sh
forge status
forge status --verbose
forge status my-run --verbose
forge status --failed
forge status --done
```

Default status shows active and queued runs. `--verbose` adds pending, failed,
diagnostics, and more detail.

The web UI polls only the single live run. Completed history is loaded ten runs
at a time with `previous` and `next`; changing history pages does not affect the
live status refresh.

If a worker should read status from the coordinator by default, put a
coordinator pointer in `runs/coordinator`:

```sh
mkdir -p runs
printf '%s\n' 'coordinator.example.net:/srv/forge/runs' > runs/coordinator
```

`FORGE_RUNS_DIR` changes the local run root. `FORGE_COORDINATOR_RUNS`
overrides `runs/coordinator`.

An SPRT run's `elo`, `ci` and `llr` come from the pairs of all its shards
pooled together; one shard's LLR says little and shard LLRs do not add up.
The LLR uses the run's `--elo0`, `--elo1`, `--alpha` and `--beta` and
`--sprt-model` (`normalized`, fastchess's default, or `logistic`), and Forge
stops the run when it reaches a bound.  `--reject-at 2000,4000` also stops it
as rejected when, at those game counts, `elo + ci < 0`.
`scripts/sprt_engine.sh --gate` runs Enyo's Elo gate this way: logistic
[0, 1.5], alpha = beta = 0.1, 10000 games, `--reject-at 2000,4000`.
`--gate-neutral` is the rule for a simplification or neutral rewrite: logistic
[-2.5, 0.5], alpha = beta = 0.1, 10000 games and the same early reject.  It
says "not worse" (H1) or "worse" (H0, or rejected early); at the cap the sign
of the LLR decides.  Simulated on Enyo-vs-Enyo pair rates, a change that is
really -2.5 Elo is called not worse 11% of the time, -1 Elo 50%, 0 Elo 79%
and +0.5 Elo 88%, in about 4800-5800 games on average.  Without a gate the
bounds are so wide that a run plays to its game cap.

## Reports

Templates may declare reports alongside their run configuration. The SPRT
template provides a ranking backed by `logs/sprt.db`: the latest result per
candidate (engine and net) and reference engine, by default against
`stockfish` with reference net `nn-1a298aa575a0.nnue`. Fixed-depth,
fixed-node and time-odds results are recorded but left out of the ranking
(`--tc 'nodes=*'` or `--tc '* vs *'` shows them):

```sh
forge report sprt score
forge report sprt score --verbose                     # add each result's run name
forge report sprt score --reference-engine '*'
forge report sprt score --reference-net reference.nn --candidate-net 'enyo-*'
# Every filter matches the whole value, case-insensitively: '*' and '?' are wildcards,
# commas list alternatives and a leading '!' excludes one.
forge report sprt score --tc '10+0.1,14+0.1'
forge report sprt score --tc '*,!8+2'
forge report sprt score --reference-net 'nn-*.nnue' --engine '*'
```

The same report is available at `/reports/sprt` when `forge web` is running.
Its filters and tables load separately from status, so reports do not add work
to the normal status refresh loop. `FORGE_SPRT_DB` overrides the database path.

### Results by host

When an SPRT run finishes, Forge scores each host from the game logs. If one
host's score lies more than 3 standard errors from the other hosts, or a host
lost games on time, the result line gets a `warn=` field. The farthest host is
set aside before the rest are compared, so one bad host does not get the
others flagged too.

```sh
forge recount RUN                                        # score, sd off and time losses per host
forge recount RUN --without pwa-rce --reason "throttled" # recount without these hosts
forge recount RUN --invalid --reason "wrong book"        # leave it out of the ranking
forge recount RUN --clear                                # undo either one
```

A correction is kept in the run's row of the SPRT database, and the recorded
numbers stay as they were. The score page ranks a recount marked `*`. Status
and history show the run as `recounted` or `invalid`, with the reason on hover.
A recount needs the run's game logs, so it cannot be made once the run is
deleted.

## Stop And Resume

```sh
forge stop my-run
forge resume my-run
```

`stop` prevents new claims, terminates every local and remote worker slot,
releases incomplete active claims, and removes transient state. Completed tasks
and the materialized run are preserved. For a queued run, `stop` removes it
from the queue; use `forge del my-run --force` to delete it entirely. Templates
may retain checkpoint outputs; other incomplete task outputs are removed.
`resume` restarts incomplete non-failed work using `<run>/workers.json` when
present, otherwise `~/.config/forge/workers.json`.
Use `retry` for failed tasks.

The SPRT template preserves every completed game pair when stopped. Resume
seals those partial shards and launches new shards for only the remaining
games. If the preserved files cannot account for all recorded games, Forge
refuses to resume instead of silently restarting from zero.

Ctrl+C during setup or `--wait` performs the same cleanup before returning
status 130. Coordinator temporary files are removed, and the stopped run can be
continued with `forge resume <run>` without duplicate output.

Limit a host while you need it for something else:

```sh
forge worker set worker3:0 --force           # out of Forge now
forge worker set worker3:50% --reason lichess
forge worker set worker3:4 --for 3h          # a four-thread budget for three hours
forge worker set worker3:max                 # back to its full detected capacity
forge worker set worker3:50% my-run          # only that run
forge worker set aws                         # rent cloud cores for the active run
```

Without a run name the value is the host's limit: it applies to the active
run at once and to every run started until it is changed, `host:max` clears it,
and `--for` clears it automatically (the run's wait monitor does this). The
limit is kept on the coordinator, not in `workers.json`, and `forge status`
lists it with its `--reason`. With a run name only that run changes.

When a limit ends, is cleared or is raised, the live run adds the host, also if it
was not among the run's workers. A host that is not ready yet, for example still
building an engine it missed while paused, is tried again every two minutes for half
an hour.

A paused host (`host:0`) gets no work from any command: runs, `sh`, `sync` and
`update` skip it and say so, even when it is named; `--include-paused` uses it
anyway. `stop`, `drain`, `status`, `jobs` and `worker set` still reach it. A
command run with `sh` on a limited host finds the limit in `FORGE_HOST_LIMIT`.

`forge sh --catch-up NAME '<command>'` also runs on paused hosts, with
`FORGE_HOST_LIMIT=0`, where the command should do no more than take a note. It
runs there again, as a detached job, when the pause ends. A paused host
missing from `--workers` is included if all the others are named, and a newer
command with the same NAME replaces the waiting one. `forge status` lists what
waits. A pause that runs out by itself is noticed by the next run or
`worker set`.

A run names exact files: a link to a file beside it (`candidate` ->
`engine_v2`) is replaced by that file's name, as it is on the coordinator when
the run is planned. A link to another directory is kept, and each host follows
its own.

Changing a run resizes the host from its detected hardware (see
[Capacity](#capacity)). Missing worker processes are started. Lowering the
share drains the extra processes: they finish their current task, stop
claiming, and exit. `--force` kills them instead, and also allows a thread
count above the detected hardware. A lichess bot, say, runs
`forge worker set <host>:0 --force` when it starts and
`forge worker set <host>:max` when it exits.

Drain a worker from a run:

```sh
forge del --worker worker3
forge del --worker worker3 my-run
forge worker del worker3 my-run
```

`del --worker` drains the host: no new claims, reserved claims released, running
tasks left alone. Add `--keep-claims` to keep already reserved claims. Without
`--worker`, `del` deletes runs:

```sh
forge del my-run
forge del --done
forge del --all
```

`del --all` deletes completed, failed, stopped, and empty runs while keeping
current, queued, and stalled runs. Deletion prompts for confirmation unless
`--force` is supplied.

### Reboots

`forge resume` after a reboot or crash releases claims whose lease has expired
(their workers are gone) and replays from the start any shard whose partial
games stayed on a lost worker. `forge resume --interrupted` resumes every run
that was interrupted, never one stopped with `forge stop`, finished, queued or
deleted; [`scripts/systemd/forge-resume.service`](scripts/systemd/forge-resume.service)
runs it at boot. Paused hosts (`forge worker set host:0`) stay out. A run
resumed that way says so in its completion notice, since the pipeline that
started it died with the reboot and did not record the result.

While a run is live, its wait monitor brings back a worker whose processes
vanished (a rebooted host), except a paused one. A host that drops out three
times within an hour is given up on, with a `worker_given_up` notification.

## Retry Failed Work

```sh
forge retry
forge retry my-run
forge retry my-run --workers worker3,worker4:4
forge retry my-run --workers alternate-workers.json
```

`retry` requeues failed tasks and skips valid completed outputs.

If a dead worker left live claims behind, release that worker before retrying:

```sh
forge release --manifest runs/my-run/manifest.json --worker worker-name
```

## Workers

Inline workers are comma-separated. A `:` suffix sets the host's utilization
for that invocation: `:50%` is a share of the host, `:8` a hardware-thread
budget, `:max` the whole host, and `:0` omits the host.

```sh
forge start manifest.json --workers worker1,worker2
forge start manifest.json --workers worker1:50%,worker2:8
forge start manifest.json --workers worker1=linux:max,worker2=mac:25%
forge start manifest.json --workers worker1:0,worker2
```

Workers files as JSON:

```json
{
  "schema": "forge.workers.v1",
  "workers": [
    "worker1",
    {
      "host": "worker2",
      "profile": "linux"
    },
    {
      "host": "worker3",
      "profile": "mac",
      "python": "/opt/homebrew/bin/python3"
    },
    {
      "host": "worker4",
      "enabled": false
    },
    {
      "host": "aws",
      "cloud": {"profile": "forge", "region": "eu-north-1", "family": "c7a"},
      "cores": "max",
      "enabled": false
    }
  ]
}
```

Object workers support `host`, `profile`, `python`, `local`, `cache_dir`,
`resources`, `env`, `path_map`, and `enabled`. `path_map` maps coordinator paths
to this host's paths (`{"/home/me/assets": "/data/assets"}`), as a manifest's
`path_maps` entry for the worker's profile would. The file lists the pool's hosts and how to
reach them; it holds no capacity numbers (Forge measures each host, and
`utilization` or `slots` values in it are ignored with a warning; use
`forge worker set host:N` for a temporary limit). `resources` is a non-empty list
containing `cpu` and/or `gpu`; omitted workers are CPU-only. `env` maps shell
variable names to literal string values and is exported for every Forge command
on that worker (for example, a CUDA toolkit path). Inline entries inherit matching
worker-file defaults. An entry with a `cloud` object is a [cloud pool](#cloud-workers),
not a host.

### Disk space

A worker keeps each run's local state in `<cache>/worker-state/<run>` and the
inputs staged for labeling and conversion tasks in
`~/.cache/forge/task-inputs`.  Forge removes a run's worker-state when the run
completes or is deleted, but a worker that was unreachable then, or a run
directory removed by hand, leaves it behind.  `forge prune` lists what no run
can use any more; `forge prune --yes` removes it:

- the worker-state of a done run (its results are on the coordinator), and of
  a run this coordinator does not have that is unchanged for `--orphan-days`
  (7), unless it belongs to another coordinator;
- staged inputs only done runs name, or that no run names and are unchanged
  for `--orphan-days`.

A running, queued, stopped or failed run keeps everything, since it may be
resumed, and a directory whose lock a live worker process holds is never
removed.

## Cloud Workers

A cloud pool rents workers for a run and returns them when it ends:

```sh
forge sprt ... --workers aws                # default workers + the pool's cores
forge sprt ... --workers aws:16             # default workers + 16 cloud cores
forge sprt ... --workers pwa-llm,aws:128    # pwa-llm + 128 cloud cores
forge worker set aws                        # add the pool's cores to the active run
forge worker set aws:192 my-run             # resize a running run's cloud share
forge worker set aws:0 my-run               # back to the home workers only
forge cloud ls                              # instances, their runs and state
forge cloud down                            # terminate every cloud worker now
```

`N` in `aws:N` is physical cores (one SPRT game each); `aws:max` is whatever the
account's quota still allows, and a bare `aws` uses the pool's `cores` (a number,
or `"max"` for the whole free quota: cost barely depends on the core count, see
below). The run starts on the other workers immediately; each instance joins it
when it is ready, about two minutes after launch (`runs/<run>/cloud.log`). Forge picks the
fewest instances that cover `N` (64 cores is one `c7a.16xlarge`, 80 is a
`16xlarge` and a `4xlarge`). A pool with `"enabled": true` is added to every run
that uses the default workers, labeling included, so it is off by default.

`forge worker set aws:max --for 20m` removes the instances it starts 20 minutes
after launch, boot and engine builds included. `aws:max` starts instances only
for a run that has none. Given again it adds nothing and only sets when the
running ones end: with `--for` after that time, without it when the run ends.
`aws:N` adds cores up to `N`.
Spot machines that AWS takes back are replaced until the time they had left.

An SPSA run takes more workers while it runs, cloud or not: `worker set` adds
shards for them. The tuning and its number of games stay the same; it finishes
sooner.

Instances are terminated when their run finishes, is stopped or deleted. As a
safety net each one also powers itself off (which terminates it) after
`idle_minutes` without Forge processes and after `max_hours` in any case, so a
coordinator that goes away never leaves one running.

### Setup

The pool is reached over [Tailscale](https://tailscale.com); instances accept
no inbound traffic. On the coordinator:

1. Install the AWS CLI v2 and Tailscale (`tailscale up`).
2. Create an IAM user with `AmazonEC2FullAccess` and `ServiceQuotasFullAccess`
   and an access key, then `aws configure --profile forge`.
3. In the Tailscale admin console add `"tag:forge-cloud"` to `tagOwners` and
   create a *reusable*, *ephemeral* auth key with that tag. Save it to
   `~/.config/forge/tailscale.key` (mode 600).
4. Add the pool to `~/.config/forge/workers.json` (above) and check the quota:
   EC2 *Running On-Demand Standard instances* (or *Spot Instance Requests*) in
   the region, in vCPUs.

The coordinator must be logged in to the tailnet the key was created in;
otherwise instances boot but are never found. Forge remembers the tailnet a key
last worked in and refuses to launch from another one. A launch that fails is
shown as a `limited:` line for the run in `forge status` and the web page.

The first launch creates a `forge-cloud` security group without inbound rules,
an SSH key the instances use to reach the coordinator (`~/.ssh/forge_cloud`,
accepted only from Tailscale addresses), and an `Include` of
`~/.ssh/forge-cloud.conf` at the top of `~/.ssh/config`.

`cloud` keys (all optional):

| Key | Default | Meaning |
|---|---|---|
| `profile`, `region` | `forge`, `eu-north-1` | AWS CLI profile and region |
| `family` | `c7a` | Instance family; sizes come from AWS. c7a has one core per vCPU |
| `market` | `on-demand` | `on-demand` or `spot` |
| `idle_minutes`, `max_hours` | `15`, `12` | Self-termination limits |
| `sync` | `["~/.cache/forge/tools"]` | Paths copied to each instance |
| `engines` | candidate and reference links | Engine links to install |
| `engine_repo`, `engine_net` | `~/code/chess/enyo`, `~/assets/nets/reference.nn` | Engine sources and the net they embed |
| `build_host` | none | Worker that builds engines for the cloud CPU before an instance is started |
| `tailscale_key`, `user`, `worker_profile` | `~/.config/forge/tailscale.key`, `$USER`, `linux` | Access and the profile workers run with |

Engines built with `-march=native` on the coordinator may use instructions the
cloud CPU lacks (a Zen 5 build crashes on Zen 4). Each `enyo_<commit>` an engine
link points at is therefore built once on a cloud instance with the repo's
`scripts/deploy.sh`, cached in `~/.cache/forge/cloud/engines/<family>/`, and
copied to later instances of that family; the first build adds a few minutes.

With `build_host` that worker builds them instead, at low priority and before an
instance is started, so none is paid for while compiling. `deploy_enyo.sh` starts
this build when it deploys an engine; `forge cloud build <commit>` does it by
hand. Each instance checks the engine's bench against the build host's before it
plays. If the build host is paused or the build fails, the instance builds as
above; a run never mixes the two kinds.

Costs are per second while an instance runs, so a run costs its core-hours
whether they come from 10 cores or 100; only each instance's two-minute start
and the last shards' tail grow with the core count. As a guide, a 5k-game SPRT
at 10+0.1 is about 30 core-hours: on-demand c7a is roughly 0.05 USD per
core-hour (about 1.5 USD, some 15% more on 100 cores than on 10) and spot about
a quarter of that.

## Capacity

Forge sizes each host from its own hardware, and nothing about the hardware
goes in `workers.json`. When a run starts, every worker reports its hardware
threads, physical cores, performance cores, and memory: `lscpu`,
`/sys/devices/cpu_core/cpus` (Intel hybrid), cgroup v2 limits and
`/proc/meminfo` on Linux, `sysctl` on macOS. Results are cached for
ten minutes in `~/.cache/forge/hardware/`.

Each manifest declares what one task costs:

```json
"resources": {
  "timing": "timed",
  "threads": "{threads}*{concurrency}",
  "memory_mb": "2*({hash}+64)*{concurrency}+64"
}
```

- `timing: "timed"` (SPRT, SPSA): every engine thread needs a whole physical
  core, so on an SMT host it costs two hardware threads, and on hybrid CPUs
  (Apple Silicon, Intel Core Ultra) only performance cores count.
- `timing: "fixed"` (labeling, datagen, fixed-node selfplay): every engine
  thread costs one hardware thread. `"timed_unless": ["nodes", "depth"]`
  treats the task as fixed when either limit is set.
- `"gpu": 1` marks a task that needs a GPU: it runs only on workers whose
  `resources` list `gpu`, one task per host. Such a run takes its hosts (see
  [Start Work](#start-work)) but only what it uses: the other runs keep the host's
  remaining threads.
- `threads` and `memory_mb` are arithmetic expressions over the manifest's
  variables (`+ - * / //` and parentheses only). A manifest without
  `resources` costs one fixed thread and declares no memory.

A host's share (100% unless a run's `--workers host:…` suffix or
`forge worker set host:N my-run` says otherwise) is then turned into a slot
count: the threads or cores in that share, divided by the per-task cost, and
capped so the tasks fit in 90% of the host's memory share. A host limit
(`forge worker set host:N` without a run) caps it further. Any share above zero runs at least one task.

Example on a 12-core/24-thread Linux host and a 10P+4E Mac:

| Utilization | Labeling (fixed x1) | SPRT (timed x1) |
|---|---|---|
| Linux `100%` | 24 | 12 |
| Linux `50%` | 12 | 6 |
| Mac `100%` | 14 | 10 |

While a run is active, each worker also:

- waits before claiming a task when free memory is less than the task's
  `memory_mb` plus a reserve (5% of RAM, at least 512 MiB);
- starts every task at normal CPU priority: a lowered priority changes what a
  task measures as soon as anything else runs on the host;
- keeps fixed tasks (labeling, training, fixed-node games) and timed games off
  each other's cores: a task that does not fit beside the other kind waits;
- before claiming a timed task (SPRT/SPSA games), waits until the host's
  performance cores have room for it: CPU used by non-Forge processes (peak
  over the last minute, ignoring processes under a quarter core), plus the
  Forge games already running there, plus the new task. Playing a lichess game
  on a worker therefore shrinks Forge's share as its current games finish, and
  Forge takes the cores back when the host is idle again. Utilization stays the
  upper limit. `FORGE_CPU_GATE=0` disables the check;
- on Linux, marks every task as the OOM killer's first choice
  (`oom_score_adj` 1000), lowering the score by 10 per minute of runtime down
  to 500, so a kill hits the task with the least completed work.

## Manifests

A manifest declares prerequisites, path mappings, tasks, progress parsing, and
outputs. `forge start` materializes the template into `runs/<run>/manifest.json`
before work starts.

Minimal setup-only manifest:

```json
{
  "schema": "forge.task.v1",
  "name": "project-deploy",
  "work_dir": "~/work/project",
  "requirements": {
    "python_min": "3.11",
    "git_min": "2.38",
    "repos": [
      {
        "name": "project",
        "url": "git@example.com:owner/project.git",
        "path": "~/work/project",
        "remote": "origin",
        "commit": "REPLACE_WITH_COMMIT_SHA",
        "build": [
          "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release",
          "cmake --build build -j8"
        ],
        "probe": [
          "test -x build/project"
        ]
      }
    ]
  },
  "tasks": []
}
```

If `tasks` is empty, `start` verifies setup and stops. If workers use different
paths, add `path_maps` and use matching worker profiles. Templates should use
portable profile names such as `linux` or `macos`; machine-specific mappings
belong in the user-owned worker configuration.

For command requirements, use `requirements.commands`. For tools built from Git,
use `requirements.repos` with a pinned `commit` plus a `probe` that proves the
needed runtime behavior. Failed probes stop work before any task is assigned.

## Planning Tasks

`plan` is a manifest generator. It is useful, but it is not required if another
tool already writes manifests.

```sh
forge plan \
  --name batch-transform \
  --description 'batch transform' \
  --task-label transform \
  --shards 24 \
  --work-dir ~/work/project \
  --manifest manifest.json \
  --command 'tool --shard {index} --shards {shards} --out {output}' \
  --output-template '{output_dir}/shard.{index}.txt'
```

Add prerequisites without hand-editing JSON:

```sh
forge add-repo \
  --manifest manifest.json \
  --name tool \
  --path ~/work/tool \
  --url git@example.com:owner/tool.git \
  --remote origin \
  --commit REPLACE_WITH_COMMIT_SHA \
  --probe '~/work/tool/tool --help | grep -- "--needed-option"'

forge add-command \
  --manifest manifest.json \
  --name external-tool \
  --path ~/.local/bin/external-tool \
  --command '~/.local/bin/external-tool --version' \
  --contains 'External Tool'
```

Use `--task-label` so status can show readable task names. Use progress regex
options when long-running tools emit parseable progress.

## Notifications

`run`, `start`, `deploy`, and `wait` support `--notify-command`,
`FORGE_NOTIFY_COMMAND`, or `notify_command` in
`~/.config/forge/config.yml`. The command receives one JSON payload on stdin
and in `FORGE_EVENT_JSON`. Forge does not assume any notification service.

For long jobs, make each task write declared log outputs, add a task label, add
progress parsing when possible, and pass a notification command so completion or
failure is reported without polling.

When `wait` sees a terminal state, Forge writes `<run>/summary.json` with the
same completion payload sent to notifications, including the final status line.
Detached starts run a background wait monitor so completed runs still get that
summary even when no notification command is configured.

### Events

Every payload has an `"event"` field. Three families exist, fired from
different places and at different granularity:

| Event | Fired by | When |
| --- | --- | --- |
| `run_done` | `wait` | The run reached a terminal state with no failed tasks. |
| `run_fail` | `wait` | The run reached a terminal state with failed tasks. |
| `run_stopped` | `wait` | The run was stopped (e.g. `forge stop`). |
| `run_timeout` | `wait` | `--timeout-seconds` elapsed before the run finished. |
| `run_finalize_fail` | `wait` | Tasks finished but the manifest's `finalize` step raised. |
| `run_launch_failed` | `wait` | Workers never reached a running state. |
| `deploy_done` / `deploy_fail` | `deploy` | The `deploy` invocation itself finished (setup + launch + tasks, when not deferred to a wait monitor). |
| `phase_start` / `phase_done` | `deploy` | A coordinator-level sub-stage of `deploy` started/finished. Currently emitted once around the worker **setup** stage (source sync, dependency install/build), tagged `"phase": "setup"`, since that step can take real wall-clock time before any task runs. Suppressed when the run has no tasks, or when completion is deferred to a background wait monitor (`--launch-only` with `--start-wait-monitor`). |
| `task_done` / `task_fail` | `work` (per worker) | One shard/task finished. See [Per-task hook](#per-task-hook). |

The run- and deploy-level events fire once, from the coordinator process (or
wherever `deploy`/`wait` itself runs — see the coordinator note below).
`task_done`/`task_fail` fire once per task, from wherever that task actually
ran, which on a remote worker is that worker's own environment, not the
coordinator's.

When `coordinator_host` is configured in `~/.config/forge/config.yml`,
user-facing Forge commands run on that host, so worker selection, configuration,
run state, builds, and status all use the coordinator's view. `--help`,
`--version`, and worker-internal commands stay local. `sync` stages a local
source on the coordinator; `start` and `deploy` stage their manifest and worker
file when needed. Other file paths must be accessible from the coordinator.
Set `FORGE_DISABLE_COORDINATOR_DISPATCH=1` to run a command locally for
debugging or isolated tests.
An SSH child does not inherit the caller's shell environment, so configure
settings such as `notify_command` in the coordinator's config file or pass
supported command options explicitly.

### Per-task hook

`work` (and anything that deploys workers — `run`/`selfplay`/`start`/`resume`/
`retry`/`worker set`) also supports `--task-complete-command`,
`FORGE_TASK_COMPLETE_COMMAND`, or `task_complete_command` in
`~/.config/forge/config.yml`, which runs after *each* task/shard finishes,
not just at the end of the whole run. It gets the same
`FORGE_EVENT_JSON`/stdin payload convention as `--notify-command`, tagged
with `"event": "task_done"` or `"task_fail"`, plus `progress_data` when
available.

Task-level notifications are opt-in. `notify_command` handles run-level
events only; configure `--task-complete-command`,
`FORGE_TASK_COMPLETE_COMMAND`, or `task_complete_command` explicitly when a
consumer actually needs one event per shard.

By default this fires fire-and-forget: the worker does not wait for the
command to finish before claiming its next task, so shard throughput never
blocks on it. Pass `--task-complete-sync` to wait for it instead.

**Concurrency is your responsibility.** With dozens of parallel shards
finishing close together, fire-and-forget means multiple invocations of your
command can run at the same time. Forge makes no serialization guarantee
across them. If your command only appends to a file or otherwise doesn't
share mutable state between invocations, this is harmless. If it maintains
shared state on disk (e.g. "which shards have I already converted" tracked in
a JSON file, with output appended to a shared file), concurrent invocations
can race on that state: two invocations can both read the same "already
processed" list, each append a different new shard's data, and each write
back state that clobbers the other's update — silently dropping one shard
from tracked state while its data is already in the output (and duplicating
it on a later re-run that reprocesses the "missing" shard). Guard against
this in the consumer, not in Forge: take an exclusive file lock (e.g.
`fcntl.flock` on a lock file next to the output) around the whole
read-state → process → append → write-state sequence, and save state
incrementally rather than only once at the end, so a killed process doesn't
lose track of work it already appended. Use `--task-complete-sync` instead if
you'd rather trade shard throughput for simplicity.

**High task counts mean high event counts.** A run chunked into hundreds or
thousands of shards fires `task_done`/`task_fail` that many times when a
`task_complete_command` is explicitly configured.

### Reference hook script and filtering

`scripts/forge_event_ntfy.sh` is a working example: it renders event payloads
into short [ntfy](https://ntfy.sh) messages. Its base channel ignores
`task_done`/`task_fail` so a mistakenly configured per-task hook cannot flood
the queue.

It separately supports an opt-in `HOOK_EVENTS` environment variable that
gates a second, interruptive notification on top of the base one (e.g. to
wake a human or an agent, rather than just log). `HOOK_EVENTS` is a
comma-separated list matched against `"event"`; entries ending in `_done` or
run-level completion events also match bare `done`/`fail`; task and deploy
events require their explicit names. This mirrors the
`NNUE_HOOK_EVENTS` convention in the sibling `nnue` pipeline
(`tools/events/nnue_event_ntfy.sh`), which uses the same `phase_start`/
`phase_done`/`done`/`fail` vocabulary for its own (unrelated) training
pipeline stages.

`scripts/forge_event_tmux.sh` sends the same ntfy notification and then types
one line into the tmux pane of the agent that started the run, e.g.
`[forge] run_done <run>: elo=… ci=… los=… games=…`:

```yaml
notify_command: "~/code/chess/forge/scripts/forge_event_tmux.sh"
```

- `FORGE_NOTIFY_TARGET=host:session:window.pane`, set when the run is started,
  names the pane; `none` sends no line.
- Without it, the line goes to the tmux pane the run was started from on the
  coordinator, and only if that pane runs an agent (`FORGE_NOTIFY_AGENTS`,
  default `claude codex`). A shell or editor never gets it.
- A run started from another host through `coordinator_host` reaches the
  coordinator over SSH, which carries neither the pane nor
  `FORGE_NOTIFY_TARGET`; only the ntfy notification is sent for it.

### Progress during a run

A run can also notify during the run, through the same notify command and to
the same pane:

```sh
forge run train-gpu ... --notify-every 500      # at start
forge notify train-enyo-32.1.1-... --every 500   # later; 0 turns it off
```

- A training (`train-gpu`, `train-dist`) sends `run_checkpoint` when its trainer
  logs `Saved [native-N]` for a multiple of N, after the checkpoint is written:
  `[forge] run_checkpoint <run>: /…/checkpoints/native-1000 saved 03:01`.
- Any other run sends `run_progress` each N done tasks.
- An interval set on a running run starts after what it has already saved or
  done. Each step is sent once, also after a monitor restart or a resume.
- The setting is `runs/RUN/notify-every`; the run's wait monitor sends them.

## Updates

`update` uses `~/.config/forge/workers.json` by default.
It updates workers to the coordinator's exact current Forge commit.

```sh
forge update
forge update worker1,worker2:4
forge update workers.json
forge update --all
```

With `--all`, the coordinator fast-forwards first, then workers are matched to
the new coordinator commit.

Workers follow the coordinator's current branch unless you pass `--branch`.
A host already at the target commit is left untouched, so a host that is both
coordinator and worker keeps its uncommitted edits. A worker that needs to move
stashes its uncommitted edits first; `forge update` names each such host, and
`git stash list` on it shows them.

## Advanced Commands

Lower-level commands remain available for diagnostics and automation:

```sh
forge deploy workers.json manifest.json
forge wait --manifest runs/my-run/manifest.json
forge verify my-run
forge merge my-run --output merged.txt
forge stop my-run
forge doctor --manifest runs/my-run/manifest.json
forge sync-repos --manifest runs/my-run/manifest.json --profile worker1
forge work --coordinator host:/path/to/manifest.json --profile worker1
forge run-task --manifest runs/my-run/manifest.json --index 0
```

`deploy` materializes and starts work. `start` is the normal command because it
also wires together wait, verify, and merge.

## Security

Forge uses SSH in both directions:

- The coordinator logs into every worker to start work, update Forge and run
  commands. It can do anything a worker can, so keep it the most trusted
  machine in the pool.
- Workers log into the coordinator to fetch tasks and hand back results. By
  default they use whatever SSH key they have. If the coordinator accepts that
  key without restriction, one compromised worker gives an attacker the
  coordinator, and from there every other worker.

### Restricted worker keys

Run this on the coordinator for each worker:

```sh
forge gate add worker1
```

This gives `worker1` its own SSH key and sets both machines up so that the
coordinator accepts that key only for Forge's own work: fetching tasks,
reporting progress, and copying task inputs and results. The key cannot open
a shell, read or change other files, or forward ports. It then sends a test
request and reports whether it worked.

Day-to-day administration, on the coordinator:

```sh
forge gate list                 # restricted workers, their mode, recent refusals
forge gate log --refused        # what was refused, and when
forge gate audit worker1        # log only, refuse nothing (to troubleshoot)
forge gate enforce worker1      # refuse again (the default)
forge gate remove worker1       # the worker's key can no longer log in
```

`forge gate add worker1 --audit` starts the worker in audit mode. The worker
works exactly as before, and `forge gate log --refused` shows what enforce mode
would have blocked. Switch to `forge gate enforce` once that list stays empty.

If workers fetch Git commits directly from checkouts on the coordinator, list
those directories in the coordinator's `~/.config/forge/config.yml`. Workers
can fetch from them, but not push:

```yaml
gate_git_fetch:
  - "~/code/chess/nnue"
```

The coordinator needs rsync's `rrsync` helper with the `-absolute` option.
Check with `rrsync -h`.

The restriction only helps if a worker holds no other key that the coordinator
accepts without restriction. `forge gate add` warns when one exists. To keep
workers clean:

- Keep your personal SSH key on your own machine and the coordinator only. You
  can still log into workers from there.
- To use your personal key on a worker for one session, log in with `ssh -A`.
- Give workers read-only Git access, such as a read-only GitHub token, instead
  of your key.

Run Forge commands on the coordinator, or on your own machine. A worker with a
restricted key cannot pass commands on to the coordinator.

Cloud workers are not restricted this way yet.

### Web dashboard

`forge web` has no login. Anyone who can reach its port can stop, resume and
delete runs. By default it listens only on the machine it runs on. If you open
it up with `--host 0.0.0.0`, allow only trusted networks, for example with a
firewall or a VPN, or reach it through an SSH tunnel:

```sh
ssh -L 8080:localhost:8080 coordinator
```

## Failure Model

- A task is complete only when its `.done.json` and declared outputs exist.
- Output checksums are verified before merge.
- Failed tasks are not merged.
- Active claims prevent duplicate work.
- Stale claims can be reclaimed after their lease expires.
- Wrong Git commits, missing commands, or mismatched input checksums fail before
  a task command starts.
- Ctrl+C propagates through the coordinator, kills every detached worker
  process group, allows checkpoint files to synchronize, and resets interrupted
  tasks to pending. Checkpoint-enabled templates preserve recoverable progress;
  other partial outputs are removed.

## Examples

Example manifests live under `examples/`. They are samples only; Forge's task
model is domain-agnostic.
