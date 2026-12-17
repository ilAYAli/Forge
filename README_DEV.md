# Forge developer notes

Internals that someone changing Forge's code needs. For installing and running
Forge, see [README.md](README.md).

## Worker key gate (`forge_lib/gate.py`)

### How a request reaches the gate

`forge gate add HOST` sets up three things:

- **On the worker:** `~/.ssh/forge_worker`, an ed25519 key.
- **At the top of the worker's `~/.ssh/config`:** a `Host <coordinator>` block
  with `IdentityFile ~/.ssh/forge_worker` and `IdentitiesOnly yes`. It must
  stay above any global `IdentityFile`, because ssh offers keys in the order
  the config lists them.
- **In the coordinator's `~/.ssh/authorized_keys`:**

  ```
  restrict,command="<abs path to forge> gate-serve --worker HOST --mode enforce|audit" ssh-ed25519 ...
  ```

sshd runs `gate-serve` for every login with that key. The command the worker
asked for arrives in `SSH_ORIGINAL_COMMAND`. `decide()` classifies it and
returns a `Decision`, and `cmd_gate` then does one of two things:

- **Enforce mode:** execs the decision's own `argv`, never the raw command, or
  refuses with exit 1.
- **Audit mode:** runs the raw command through `/bin/sh -c`, as if there were
  no gate.

Entries written before `gate-serve` existed call `forge gate --worker W --mode M`.
`cmd_gate_admin` still serves them. `forge gate enforce` or `forge gate audit`
rewrite them to `gate-serve`.

`gate-serve` and `coordinator-files` are in `LOCAL_WORKER_COMMANDS`, so they
are never dispatched. `gate` (the admin command) is dispatched to the
coordinator like other admin commands.

### What is allowed

- **Forge worker requests.** The command must start exactly with
  `remote_forge_command_prefix()` (in `tasks.py`). The first argument must be
  in `WORKER_SUBCOMMANDS`. `status` needs `--json`, and a `--manifest` must be
  inside the runs directory. These run as `sys.executable forge.py ARGS`.
- **`rsync --server ...`.**
  - `--sender` (the worker reads) is checked against the read roots, otherwise
    against the write roots.
  - All paths must sit under a single root.
  - The paths are rewritten to real paths, because `~/code/chess/forge` may be
    a symlink. The rewritten command is passed to
    `rrsync -ro|-wo -absolute -no-del -no-lock ROOT`. Without `-no-lock`,
    parallel workers would serialize on rrsync's lock.
- **`git-upload-pack 'PATH'`.** Allowed when PATH (relative to `$HOME` unless
  absolute) is under a directory in the `gate_git_fetch` config key.
  `git-receive-pack` is always refused.
- **The distributed-training barrier.** The two exact shell forms from
  `training.py`, matched by regex in `BARRIER_COMMANDS`.
- **Anything else is refused,** including dispatch
  (`env FORGE_COORDINATOR_DISPATCH=1 forge ...`) and interactive logins.

### Roots

- **Read and write:** the real path of `runs_dir()`.
- **Read only:** task inputs (`source`, `inventory_source`, `path`) declared in
  any `runs/*/manifest.json`.
- **Write only:** parent directories of task outputs and checkpoint files
  declared in any `runs/*/manifest.json`.

These are computed by `declared_roots()` and cached in
`~/.cache/forge/gate-roots.json`, keyed by each manifest's size and mtime.
`root_for()` refuses paths containing `..` and compares real paths.

### Worker-side file operations

The worker never sends raw shell to a remote coordinator. File checks and
changes go through `forge coordinator-files exists|cat|mkdir|rm`, which applies
the same root checks:

- `exists` and `cat` use the read roots;
- `mkdir`, `rm` and `put` (file contents on stdin) use the write roots.

Forge's argument handling hands these commands `~/...` for paths under
`$HOME`, so they expand `~` first.

### Log

Refusals, and every request of a worker in audit mode, are JSON lines in
`~/.cache/forge/gate.log` on the coordinator (at 5 MB it becomes
`gate.log.1`), with these keys: `time`, `worker`, `mode`, `allowed`, `kind`,
`reason`, `command` (truncated) and `error`. `forge gate log` and
`forge gate list` read this file.

### Adding a worker-to-coordinator request

If you add a new worker-to-coordinator request, update the gate in the same
change, or enforce mode refuses it:

- **Forge subcommand:** add it to `WORKER_SUBCOMMANDS`.
- **New file access:** use `coordinator-files` or rsync, and make sure the
  paths fall under the runs directory or a declared input or output.
- **Never send raw shell** over SSH to the coordinator.

Add a case to `tests/test_gate.py`. Then check a real run in audit mode with
`forge gate log --refused` before enforcing.

## Runs that take their hosts (`take_hosts`)

A template with `"take_hosts": true` puts `take_hosts` in its manifest. Such a
run skips the fleet queue (`queue_blockers_for_run`: runs that take hosts and
runs that do not never block each other; two that take hosts block each other
only when their `workers.json` snapshots share a host).

A run whose task resources declare `"gpu": 1` takes its hosts too
(`manifest_takes_hosts`); `resolve_worker_records` keeps only workers with
`gpu` in their `resources` and gives each one slot.

At launch `run_deploy` calls `take_run_hosts` with `taken_host_limits`: a hold
owned by `run:<run>` on each host (lease `TAKE_HOSTS_LEASE_SECONDS`) at 0 for
`take_hosts`, or at the host's threads minus the GPU task's threads, then
`worker set host:N OTHER --force` for every other active run. The run's
`LimitFollower` renews the lease each monitor round. `release_run_hosts` ends
the holds when the run finishes (`cmd_wait`'s `finish`) or is stopped
(`cmd_stop`) and gives the hosts back to the other active runs; a run whose
monitor died loses its hosts when the lease runs out.

A run is never limited by its own hold: inside `holds.resolving_for_run(run)`
every hold lookup leaves that run's holds out. It wraps materializing the run,
`worker set HOST RUN`, the missing-worker check and the run's `LimitFollower`;
new code that resolves hosts for a known run must use it too.

A run left with no host (every one held at 0) is not redeployed by its wait
monitor (`run_has_no_hosts`): it waits for its `LimitFollower` to add a host
back when a hold ends.
