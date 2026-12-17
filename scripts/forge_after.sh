#!/usr/bin/env bash
# forge_after.sh RUN SESSION DIR COMMAND...
#
# When Forge run RUN is done, run COMMAND in DIR in a new window of tmux
# session SESSION (named after the run), so its output and any prompts are
# where the person expects them. A stopped run is waited for (it may be
# resumed); a failed run starts nothing. Example, the NNUE pipeline after a
# train-gpu run:
#
#   forge_after.sh train-enyo-29.5.1-... llm_cmd ~/code/chess/nnue \
#     ALLOW_STALE_TRAIN_HELPER=1 ADDONS_DIR=runs/enyo-29.5.1/addons-noforge ./nnue train
set -uo pipefail

if [ $# -lt 4 ]; then
    echo "usage: forge_after.sh RUN SESSION DIR COMMAND..." >&2
    exit 2
fi
run=$1 session=$2 dir=$3
shift 3
command="$*"
interval=${FORGE_AFTER_INTERVAL:-60}

echo "forge_after: waiting for $run, then in $session ($dir): $command"
while :; do
    state=$(forge status "$run" --json 2>/dev/null | jq -r '.state // empty' 2>/dev/null)
    case "$state" in
        done) break ;;
        failed|fail)
            echo "forge_after: $run $state; not running: $command"
            exit 1
            ;;
    esac
    sleep "$interval"
done

echo "forge_after: $run done at $(date '+%H:%M'); starting: $command"
tmux new-window -d -t "$session" -n "after-${run:0:40}" -c "$dir" "$command; echo; echo 'forge_after: finished'; exec \${SHELL:-bash}"
