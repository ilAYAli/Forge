#!/usr/bin/env bash
# Rewords one commit's subject (for example to add an SPRT result), recreates
# every later commit of the branch on top of it with unchanged trees and
# messages, force-pushes the branch with a lease, and renames the enyo_<hash>
# binaries of all rewritten commits on every Forge worker.
#
# Run it on the Forge coordinator. It never touches a checkout: commits are
# built with commit-tree, so a deploy checkout can stay wherever it is.

set -euo pipefail

usage()
{
    cat >&2 <<'EOF'
usage: scripts/git_rename.sh -m "NEW SUBJECT" COMMIT [--branch BRANCH] [--allow-main] [--dry-run]
       scripts/git_rename.sh --rename-only|--copy-only OLD:NEW [OLD:NEW ...]

The first form rewrites COMMIT and all its descendants on origin/BRANCH (the
only remote branch containing COMMIT unless --branch is given). Rewriting main
needs --allow-main. A commit up to a released one (tag v*) is refused. --dry-run prints the hash map and stops before pushing.
A commit that is also on another remote branch keeps its binary; the new
hash gets a copy. The second form redoes the binary step for a worker that
was offline.
EOF
    exit 2
}

die()
{
    printf 'git_rename: %s\n' "$*" >&2
    exit 1
}

FORGE=${FORGE:-forge}
REMOTE=origin
SHORT=7

# Renames enyo_OLD to enyo_NEW on every worker and repoints the reference and
# candidate links that named the old binary. A host where the old binary is
# running refuses, since a rename under a live run fails its next engine start.
# With MODE copy the old binary stays: its commit is still on another branch.
rename_binaries()
{
    local mode=$1 command
    shift
    local pairs="$*"

    command="set -eu
cd \"\$HOME/assets/engines\" 2>/dev/null || { echo 'no engines directory'; exit 0; }
for pair in $pairs; do
    old=\${pair%%:*}
    new=\${pair#*:}
    src=enyo_\$old
    dst=enyo_\$new
    if test $mode = copy; then
        if test -e \"\$src\" && ! test -e \"\$dst\"; then
            cp -p \"\$src\" \"\$dst\"
            echo \"\$src copied to \$dst\"
        fi
        continue
    fi
    if pgrep -f \"engines/\$src( |\$)\" >/dev/null || pgrep -fx \"(.*/)?\$src\" >/dev/null; then
        echo \"\$src is running; not renamed\" >&2
        exit 1
    fi
    if test -e \"\$src\"; then
        if test -e \"\$dst\"; then
            cmp -s \"\$src\" \"\$dst\" || { echo \"\$dst exists and differs from \$src\" >&2; exit 1; }
            rm -f \"\$src\"
        else
            mv \"\$src\" \"\$dst\"
        fi
        echo \"\$src -> \$dst\"
    fi
    for link in reference candidate; do
        if test -L \"\$link\" && test \"\$(basename \"\$(readlink \"\$link\")\")\" = \"\$src\"; then
            ln -sfn \"\$PWD/\$dst\" \"\$link\"
            echo \"\$link -> \$dst\"
        fi
    done
done"

    "$FORGE" sh "$command" || {
        printf 'git_rename: the rename failed on at least one worker (see above); rerun when it is back:\n' >&2
        printf '  %s --%s-only %s\n' "$0" "$mode" "$pairs" >&2
        return 1
    }
}

# The SPRT history keeps naming the engines as they are now called. Only the
# coordinator's sprt.db is Forge's record; other hosts may hold stale copies.
COORDINATOR=${COORDINATOR:-pwa-llm}
rename_in_sprt_db()
{
    local pair old new sql=
    for pair in "$@"; do
        old=enyo_${pair%%:*}
        new=enyo_${pair#*:}
        sql+="UPDATE sprt SET
            engine = replace(engine, '$old', '$new'),
            candidate_engine = replace(candidate_engine, '$old', '$new'),
            reference_engine = replace(reference_engine, '$old', '$new')
            WHERE engine LIKE '%$old%' OR candidate_engine LIKE '%$old%' OR reference_engine LIKE '%$old%';
SELECT '$old -> $new: ' || changes() || ' sprt.db rows';
"
    done
    if test "$(hostname -s)" = "$COORDINATOR"; then
        sqlite3 "$HOME/code/chess/forge/logs/sprt.db" <<<"$sql"
    else
        ssh -o ConnectTimeout=15 "$COORDINATOR" 'sqlite3 ~/code/chess/forge/logs/sprt.db' <<<"$sql"
    fi || echo "git_rename: sprt.db on $COORDINATOR not updated" >&2
}

validate_pairs()
{
    local pair
    test $# -gt 0 || usage
    for pair in "$@"; do
        [[ $pair =~ ^[0-9a-f]{7,40}:[0-9a-f]{7,40}$ ]] || die "not OLD:NEW hashes: '$pair'"
    done
}

case ${1:-} in
    --rename-only)
        shift
        validate_pairs "$@"
        rename_binaries rename "$@"
        rename_in_sprt_db "$@"
        exit 0 ;;
    --copy-only)
        shift
        validate_pairs "$@"
        rename_binaries copy "$@"
        exit 0 ;;
esac

COMMIT_ARG=
SUBJECT=
SUBJECT_SET=0
BRANCH=
ALLOW_MAIN=0
DRY_RUN=0
while test $# -gt 0; do
    case $1 in
        -m) test $# -ge 2 || usage; SUBJECT=$2; SUBJECT_SET=1; shift 2 ;;
        --branch) test $# -ge 2 || usage; BRANCH=$2; shift 2 ;;
        --allow-main) ALLOW_MAIN=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -*) usage ;;
        *) test -z "$COMMIT_ARG" || usage; COMMIT_ARG=$1; shift ;;
    esac
done
test -n "$COMMIT_ARG" && test $SUBJECT_SET = 1 || usage

test -n "$SUBJECT" || die "empty subject"
[[ $SUBJECT != *$'\n'* ]] || die "the subject must be one line"
if grep -qiE 'co-authored-by|generated with|claude|codex' <<<"$SUBJECT"; then
    die "the subject carries AI attribution"
fi
command -v "$FORGE" >/dev/null || die "$FORGE not found; run this on the Forge coordinator"

cd "${ENYO:-$HOME/code/chess/enyo}"
git fetch -q "$REMOTE"

COMMIT=$(git rev-parse --verify -q "$COMMIT_ARG^{commit}") || die "unknown commit $COMMIT_ARG"
if test -z "$BRANCH"; then
    # No mapfile: macOS ships bash 3.2.
    branches=()
    while IFS= read -r b; do
        branches+=("$b")
    done < <(git branch -r --format='%(refname:short)' --contains "$COMMIT" |
        sed -n "s#^$REMOTE/##p" | grep -vx HEAD || true)
    test ${#branches[@]} -eq 1 ||
        die "$COMMIT_ARG is on ${#branches[@]} remote branches (${branches[*]:-none}); pass --branch"
    BRANCH=${branches[0]}
fi
test "$BRANCH" != main || test $ALLOW_MAIN = 1 || die "rewriting main needs --allow-main"

TIP=$(git rev-parse --verify -q "refs/remotes/$REMOTE/$BRANCH") || die "no $REMOTE/$BRANCH"
git merge-base --is-ancestor "$COMMIT" "$TIP" || die "$COMMIT_ARG is not on $REMOTE/$BRANCH"
PARENT=$(git rev-parse --verify -q "$COMMIT^") || die "$COMMIT_ARG has no parent"
test -z "$(git rev-list --merges "$PARENT..$TIP")" || die "merges after $COMMIT_ARG; only linear history is rewritten"
OLD=()
while IFS= read -r c; do
    OLD+=("$c")
done < <(git rev-list --reverse "$PARENT..$TIP")
test "${OLD[0]}" = "$COMMIT" || die "$COMMIT_ARG is not on the first-parent line of $BRANCH"

# A published tag never moves: rewriting its commit would leave the release
# outside the branch. Tags are read from the remote, the checkout may lack them.
git fetch -q "$REMOTE" 'refs/tags/v*:refs/tags/v*'
for c in "${OLD[@]}"; do
    released=$(git tag --points-at "$c" --list 'v[0-9]*' | tr '\n' ' ')
    test -z "$released" || die "${c:0:$SHORT} is released as ${released% }; it and the commits before it stay as they are"
done

# A binary must not be renamed while Forge still has games for it.
busy=
while read -r run; do
    status=$("$FORGE" status "$run" --json 2>/dev/null) || continue
    # A stopped run keeps its pending tasks but never starts them again.
    live=$(python3 -c 'import json,sys; d=json.load(sys.stdin); c=d["counts"]
busy = c.get("pending",0) or c.get("claimed",0) or c.get("running",0) or d.get("active_count",0)
print(1 if busy and d.get("state") != "stopped" else 0)' <<<"$status")
    test "$live" = 1 || continue
    for c in "${OLD[@]}"; do
        if grep -q "enyo_${c:0:$SHORT}" <<<"$status"; then
            busy+="  $run uses enyo_${c:0:$SHORT}"$'\n'
        fi
    done
done < <("$FORGE" status 2>/dev/null | sed -n 's/^run=//p')
if test -n "$busy"; then
    msg="Forge runs still use these binaries; wait for them to finish:"$'\n'"$busy"
    test $DRY_RUN = 1 || die "$msg"
    printf 'git_rename: warning: %s\n' "$msg" >&2
fi

# Trees stay the same; only the first subject changes.
message=$(mktemp)
trap 'rm -f "$message"' EXIT
parent=$PARENT
moves=()
copies=()
for c in "${OLD[@]}"; do
    if test "$c" = "$COMMIT"; then
        body=$(git show -s --format=%b "$c")
        { printf '%s\n' "$SUBJECT"; test -z "$body" || printf '\n%s\n' "$body"; } >"$message"
    else
        git show -s --format=%B "$c" >"$message"
    fi
    new=$(GIT_AUTHOR_NAME=$(git show -s --format=%an "$c") \
          GIT_AUTHOR_EMAIL=$(git show -s --format=%ae "$c") \
          GIT_AUTHOR_DATE=$(git show -s --format=%aI "$c") \
          git -c commit.gpgsign=false commit-tree "$(git rev-parse "$c^{tree}")" -p "$parent" -F "$message")
    test -n "$new" || die "commit-tree failed for $c"
    pair=${c:0:$SHORT}:${new:0:$SHORT}
    if git branch -r --format='%(refname:short)' --contains "$c" | grep -vxE "$REMOTE/($BRANCH|HEAD)|$REMOTE" | grep -q .; then
        copies+=("$pair")
        kept=" (also on another branch: binary copied)"
    else
        moves+=("$pair")
        kept=
    fi
    printf '%s -> %s  %s%s\n' "${c:0:$SHORT}" "${new:0:$SHORT}" "$(git show -s --format=%s "$new" | cut -c1-80)" "$kept"
    parent=$new
done
NEW_TIP=$parent
test "$(git rev-parse "$NEW_TIP^{tree}")" = "$(git rev-parse "$TIP^{tree}")" || die "the rewritten tip's tree differs"

if test $DRY_RUN = 1; then
    echo "dry run: nothing pushed or renamed"
    exit 0
fi

git push -q "$REMOTE" --force-with-lease="refs/heads/$BRANCH:$TIP" "$NEW_TIP:refs/heads/$BRANCH"
echo "pushed $BRANCH: ${TIP:0:$SHORT} -> ${NEW_TIP:0:$SHORT}"
git fetch -q "$REMOTE"

status=0
if test ${#moves[@]} -gt 0; then
    rename_in_sprt_db "${moves[@]}"
    rename_binaries rename "${moves[@]}" || status=1
fi
if test ${#copies[@]} -gt 0; then
    rename_binaries copy "${copies[@]}" || status=1
fi
if test ${#moves[@]} -gt 0; then
    # The hash is compiled in; the trees are unchanged, so only the label is old.
    echo "note: renamed binaries still report their old hash in 'id name' until the next deploy rebuilds them"
fi
echo "done; local checkouts of $BRANCH must be reset to $REMOTE/$BRANCH"
exit $status
