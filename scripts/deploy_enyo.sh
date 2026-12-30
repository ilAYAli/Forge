#!/usr/bin/env bash
# Build Enyo locally on each selected worker, then atomically install it.
# Builds in its own worktree, ~/code/chess/enyo-deploy: resetting the normal
# checkout deleted uncommitted edits and left its main on a candidate, which
# the next pull and push published.
# A paused host (forge worker set host:0) does not build: it only notes which
# engine the link should name, in ~/assets/engines/.<mode>.pending, so that
# sprt_engine.sh on it does not test the engine from before, and Forge builds
# it there when the pause ends. That includes a paused host left out of
# --workers, if all the others are in it. A limited host builds with no more
# threads than its limit.
# All hosts build concurrently. --detach returns at once with a job id; poll it
# with `forge jobs <id>` (or `forge jobs last --wait`).
# A released version (0.1) stands for the commit its tag v0.1 names.
# Usage: scripts/deploy_enyo.sh [<commit|version>] [--workers hosts] [--candidate|--reference] [--tune] [--detach]
# --tune also builds enyo_<hash>_tune, whose search parameters are UCI options,
# for forge spsa.
set -euo pipefail

usage() {
    echo "Usage: $0 [<commit|version>] [--workers hosts] [--candidate|--reference] [--tune] [--detach]" >&2
    exit 1
}

HASH="HEAD"
if [[ $# -gt 0 && "$1" != --* ]]; then
    HASH="$1"
    shift
fi
if [[ "$HASH" =~ ^v?([0-9]+(\.[0-9]+)+)$ ]]; then
    tag=v${BASH_REMATCH[1]}
    git -C ~/code/chess/enyo fetch -q origin "refs/tags/$tag:refs/tags/$tag" || true
    HASH=$(git -C ~/code/chess/enyo rev-parse -q --verify "refs/tags/$tag^{commit}") \
        || { echo "error: no release $tag" >&2; exit 1; }
fi
[[ "$HASH" == "HEAD" || "$HASH" =~ ^[0-9a-fA-F]{4,40}$ ]] || { echo "error: '$HASH' is not a commit hash" >&2; exit 1; }

MODE="candidate"
MODE_SET=0
TUNE=0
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
        --tune)
            TUNE=1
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
pending=\"\$engines_dir/.$MODE.pending\"
existing=\"\$engines_dir/enyo_\$(git rev-parse --short HEAD)\"
if [ -x \"\$existing\" ] && { [ $TUNE -eq 0 ] || [ -x \"\${existing}_tune\" ]; }; then
    echo \"==> \$existing exists, skipping build\"
    ln -sfn \"\$existing\" \"\$engines_dir/$MODE\"
    rm -f \"\$pending\"
    ls -l \"\$engines_dir/$MODE\"
    exit 0
fi
limit=\${FORGE_HOST_LIMIT:-100%}
case \"\$limit\" in
    0|0%)
        mkdir -p \"\$engines_dir\"
        basename \"\$existing\" > \"\$pending\"
        echo \"==> paused: not built; $MODE is to be \$(cat \"\$pending\")\"
        exit 0
        ;;
esac
threads=\$(nproc 2>/dev/null || sysctl -n hw.logicalcpu)
case \"\$limit\" in
    *%) share=\${limit%\%}; jobs=\$((threads * \${share%.*} / 100)) ;;
    *) jobs=\$limit ;;
esac
[ \"\$jobs\" -ge 1 ] || jobs=1
[ \"\$jobs\" -le \"\$threads\" ] || jobs=\$threads
# If memory runs out, the build goes before a training or a game does.
{ echo 1000 > /proc/self/oom_score_adj; } 2>/dev/null || true
# Commits from before the option always build it.
tune=
if [ $TUNE -ne 0 ] && grep -q -e --tune scripts/deploy.sh; then tune=--tune; fi
# nproc, which deploy.sh asks, honours OMP_NUM_THREADS.
if output=\$(OMP_NUM_THREADS=\$jobs nice -n 19 ./scripts/deploy.sh --$MODE \$tune 2>&1); then rc=0; else rc=\$?; fi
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
rm -f \"\$pending\"
ls -l \"\$engines_dir/$MODE\"
trap - EXIT"

# The cloud pool's build_host, if it has one, builds it for the cloud CPU too.
forge cloud build "$HASH" --detach || true

exec forge sh --catch-up "enyo-$MODE" ${SH_ARGS[@]+"${SH_ARGS[@]}"} --remote-timeout-seconds 3600 "$CMD"
