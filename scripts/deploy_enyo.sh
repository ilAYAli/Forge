#!/usr/bin/env bash
# Build Enyo locally on each selected worker, then atomically install it.
# Builds in its own worktree, ~/code/chess/enyo-deploy: resetting the normal
# checkout deleted uncommitted edits and left its main on a candidate, which
# the next pull and push published.
# All hosts build concurrently. --detach returns at once with a job id; poll it
# with `forge jobs <id>` (or `forge jobs last --wait`).
# Usage: scripts/deploy_enyo.sh [<commit>] [--workers hosts] [--candidate|--reference] [--detach]
set -euo pipefail

usage() {
    echo "Usage: $0 [<commit>] [--workers hosts] [--candidate|--reference] [--detach]" >&2
    exit 1
}

HASH="HEAD"
if [[ $# -gt 0 && "$1" != --* ]]; then
    HASH="$1"
    shift
fi
[[ "$HASH" == "HEAD" || "$HASH" =~ ^[0-9a-fA-F]{4,40}$ ]] || { echo "error: '$HASH' is not a commit hash" >&2; exit 1; }

MODE="candidate"
MODE_SET=0
SH_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --workers)
            [[ $# -ge 2 ]] || usage
            SH_ARGS+=(--workers "$2")
            shift 2
            ;;
        --candidate|--reference)
            [[ "$MODE_SET" -eq 0 ]] || usage
            MODE="${1#--}"
            MODE_SET=1
            shift
            ;;
        --detach)
            SH_ARGS+=(--detach)
            shift
            ;;
        *) usage ;;
    esac
done

# Checkouts on the workers no longer follow deploys, so HEAD means this host's.
[[ "$HASH" != "HEAD" ]] || HASH=$(git -C ~/code/chess/enyo rev-parse HEAD)

CMD="set -e
cd ~/code/chess/enyo
git fetch --quiet
git worktree prune
deploy_dir=\$HOME/code/chess/enyo-deploy
[ -e \"\$deploy_dir/.git\" ] || git worktree add --quiet --detach \"\$deploy_dir\" $HASH
cd \"\$deploy_dir\"
git checkout --quiet --force --detach $HASH
git log -1 --format='==> %h %s'
engines_dir=\$HOME/assets/engines
existing=\"\$engines_dir/enyo_\$(git rev-parse --short HEAD)\"
if [ -x \"\$existing\" ]; then
    echo \"==> \$existing exists, skipping build\"
    ln -sfn \"\$existing\" \"\$engines_dir/$MODE\"
    ls -l \"\$engines_dir/$MODE\"
    exit 0
fi
if output=\$(./scripts/deploy.sh --$MODE 2>&1); then rc=0; else rc=\$?; fi
printf '%s\\n' \"\$output\"
if [ \"\$rc\" -ne 0 ]; then
    case \"\$output\" in
        *'bench nodes: train='*'Text file busy'*) test -x build/enyo ;;
        *) exit \"\$rc\" ;;
    esac
fi
resolved_hash=\$(git rev-parse --short HEAD)
mkdir -p \"\$engines_dir\"
tmp=\$(mktemp \"\$engines_dir/.enyo_\$resolved_hash.XXXXXX\")
trap 'rm -f \"\$tmp\"' EXIT
cp build/enyo \"\$tmp\"
chmod +x \"\$tmp\"
destination=\"\$engines_dir/enyo_\$resolved_hash\"
mv -f \"\$tmp\" \"\$destination\"
ln -sfn \"\$destination\" \"\$engines_dir/$MODE\"
ls -l \"\$engines_dir/$MODE\"
trap - EXIT"

exec forge sh ${SH_ARGS[@]+"${SH_ARGS[@]}"} --remote-timeout-seconds 3600 "$CMD"
