#!/usr/bin/env bash
# Forge notify_command: the ntfy notification (forge_event_ntfy.sh), then a
# finished run as one line typed into the tmux pane of the agent that started it.
#
# The pane:
#   FORGE_NOTIFY_TARGET=host:session:window.pane set when the run is started
#     (host "local" or this host's name types here; none: no line), else
#   the tmux pane the run was started from on this host, if it runs an agent
#     (FORGE_NOTIFY_AGENTS, default "claude codex"), else nothing.
# A pane running anything else gets nothing: a shell would execute the line,
# an editor would take it as keystrokes.
#
# The payload is passed on stdin: in the environment it can exceed the exec limit.
set -uo pipefail

here=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
payload=${FORGE_EVENT_JSON:-$(cat)}
unset FORGE_EVENT_JSON
printf '%s' "$payload" | "$here/forge_event_ntfy.sh"
rc=$?

line=$(printf '%s' "$payload" | python3 -c '
import json, sys
e = json.load(sys.stdin)
event, run = str(e.get("event") or ""), str(e.get("run") or "")
if event == "run_checkpoint":
    where = e.get("path") or ("%s on %s" % (e.get("checkpoint"), e.get("host"))).replace(" on None", "")
    print("[forge] run_checkpoint %s: %s saved %s" % (run, where, e.get("saved_at") or ""))
elif event == "run_progress":
    print("[forge] run_progress %s: tasks=%s/%s" % (run, e.get("done"), e.get("tasks")))
elif event.startswith("run_"):
    display = e.get("display") if isinstance(e.get("display"), dict) else {}
    keep = [f for f in display.get("fields", []) if str(f).split("=")[0] in ("elo", "ci", "los", "games")]
    print(("[forge] %s %s: %s" % (event, run, " ".join(keep))).rstrip(": "))
' 2>/dev/null)
[ -n "$line" ] || exit $rc

target=${FORGE_NOTIFY_TARGET:-}
if [ -z "$target" ] && [ -n "${TMUX_PANE:-}" ]; then
    cmd=$(tmux display -p -t "$TMUX_PANE" '#{pane_current_command}' 2>/dev/null)
    for agent in ${FORGE_NOTIFY_AGENTS:-claude codex}; do
        [ "$cmd" = "$agent" ] && target="local:$TMUX_PANE"
    done
fi
case "$target" in ""|none) exit $rc ;; esac

host=${target%%:*}
pane=$(printf %q "${target#*:}")
type_line="tmux load-buffer - && tmux send-keys -t $pane C-u && tmux paste-buffer -d -p -t $pane && sleep 0.5 && tmux send-keys -t $pane Enter"
if [ "$host" = local ] || [ "$host" = "$(hostname -s)" ]; then
    printf '%s' "$line" | bash -c "$type_line" || true
else
    printf '%s' "$line" | ssh -o ConnectTimeout=10 -o BatchMode=yes "$host" "$type_line" || true
fi
exit $rc
