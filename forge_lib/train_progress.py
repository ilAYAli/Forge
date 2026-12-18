"""Progress lines for a distributed Bullet training: ``python3 train_progress.py TOTAL``.

The layer-stacks trainer, with its output piped, logs one line per sync
(``distributed sync: run=R superbatch=N``) and no throughput.  This filter
passes every line through and adds, after each sync, the line train-gpu's
progress regex reads::

    superbatch N/TOTAL | Xk pos/s

Only shard 0 adds the rate, which counts the whole group's positions: a superbatch is batch_size x the
group's batches per superbatch (the ``of T`` in the trainer's startup line).
Run as a script on the GPU host, so it imports nothing from Forge.
"""
from __future__ import annotations

import re
import sys
import time
from typing import Callable, Iterable, TextIO

SYNC_RE = re.compile(r"distributed sync: run=\S+ superbatch=(\d+)")
GROUP_RE = re.compile(r"distributed members=\d+ shard=(\d+) batches_per_superbatch=\d+ of (\d+)")
# A segment's start; "batch_size 65536 from superbatch 3501" can come ahead of time.
BATCH_RE = re.compile(r"\bbatch_size=(\d+) batches_per_superbatch=\d+ start_superbatch=")


def progress_lines(
    lines: Iterable[str],
    total: int,
    out: TextIO,
    *,
    batch_size: int = 0,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Copy LINES to OUT, adding a progress line after each sync.

    batch_size is the build's, used until the trainer logs its own (it halves
    at the schedule's batch_size_from).
    """
    batches = 1024
    shard = 0
    last: tuple[int, float] | None = None
    intervals = 0
    for line in lines:
        out.write(line)
        sync = SYNC_RE.search(line)
        if match := GROUP_RE.search(line):
            shard, batches = int(match.group(1)), int(match.group(2))
        elif not sync and (match := BATCH_RE.search(line)):
            batch_size = int(match.group(1))
        if sync:
            superbatch = int(sync.group(1))
            now = clock()
            rate = ""
            # Only shard 0 reports the group's rate: the run graph would add up every rank's.
            # The first interval also holds the data loaders' startup (60-90 s): no rate for it.
            if last is not None and superbatch > last[0]:
                intervals += 1
            if shard == 0 and intervals >= 2 and last is not None and superbatch > last[0] and now > last[1] and batch_size:
                kpos = (superbatch - last[0]) * batches * batch_size / (now - last[1]) / 1000
                rate = " | %.0fk pos/s" % kpos
            out.write("superbatch %d/%d%s\n" % (superbatch, total, rate))
            last = (superbatch, now)
        out.flush()


def main(argv: list[str]) -> int:
    total = int(argv[1]) if len(argv) > 1 and argv[1].isdigit() else 0
    batch_size = int(argv[2]) if len(argv) > 2 and argv[2].isdigit() else 0
    progress_lines(sys.stdin, total, sys.stdout, batch_size=batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
