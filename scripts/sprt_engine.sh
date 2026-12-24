#! /bin/bash
set -euo pipefail

# A released engine may be given by version: 0.1 or enyo_0.1 is the binary
# of the commit its tag v0.1 names.
resolve_release() {
    local name=$1 tag hash
    if [[ "$name" =~ ^(.*/)?(enyo_)?v?([0-9]+(\.[0-9]+)+)$ ]]; then
        tag=refs/tags/v${BASH_REMATCH[3]}
        name=${BASH_REMATCH[1]}
        git -C "$ENYO" fetch -q origin "$tag:$tag" 2>/dev/null || true
        hash=$(git -C "$ENYO" rev-parse -q --verify "$tag^{commit}") \
            || { echo "Error: no release ${tag##*/}" >&2; return 1; }
        name+=enyo_$(git -C "$ENYO" rev-parse --short "$hash")
    fi
    echo "$name"
}

resolve_path() {
    local directory="$1"
    local path="$2"
    if [[ "$path" =~ ^(/|\./|\.\./) ]]; then
        echo "$path"
    else
        echo "$HOME/assets/$directory/$path"
    fi
}

# The engine a path names, links resolved. When this host was paused while
# candidate or reference was deployed, the link still names the engine from
# before and .<link>.pending the deployed one, which the workers have. A link
# changed after the note wins.
resolve_engine() {
    local path="$1" pending
    pending="$(dirname "$path")/.$(basename "$path").pending"
    if [[ -f "$pending" && -z "$(find "$path" -maxdepth 0 -newer "$pending" 2>/dev/null)" ]]; then
        path="$(dirname "$path")/$(<"$pending")"
        echo "$1 is to be $(basename "$path"); not built on this paused host" >&2
        echo "$path"
        return
    fi
    readlink -f "$path"
}

# A path as the user writes it: under $HOME it starts with ~.
tilde() {
    local path="$1"
    if [[ "$path" == "$HOME" || "$path" == "$HOME"/* ]]; then
        printf '%s\n' "~${path#"$HOME"}"
    else
        printf '%s\n' "$path"
    fi
}

# The branch an engine was built from, so the run's comment says what is
# tested; a hash on main that no branch points at is "main".
describe_engine() {
    local engine="$1" name hash repo labels=()
    name=$(basename "$engine")
    if [[ -L "$engine" ]]; then
        name=$(basename "$(readlink -f "$engine")")
    fi
    if [[ "$name" == stockfish* ]]; then
        echo "$name"
        return
    fi
    hash=${name#enyo_}
    repo=$(git -C "$ENYO" rev-parse --show-toplevel 2>/dev/null) || { echo "$name"; return; }
    if git -C "$repo" rev-parse -q --verify "$hash^{commit}" >/dev/null; then
        mapfile -t labels < <(git -C "$repo" for-each-ref --points-at "$hash" \
            --format='%(refname:lstrip=3)' refs/remotes/origin | grep -vx HEAD)
        if [[ ${#labels[@]} -eq 0 ]] && git -C "$repo" merge-base --is-ancestor "$hash" origin/main 2>/dev/null; then
            labels=(main)
        fi
    fi
    if [[ "$(basename "$(resolve_engine "$HOME/assets/engines/reference" 2>/dev/null)")" == "$name" ]]; then
        labels+=(reference)
    fi
    if [[ ${#labels[@]} -gt 0 ]]; then
        local IFS=,
        echo "$name (${labels[*]// /})"
    else
        echo "$name"
    fi
}

CANDIDATE=reference
CANDIDATE_NET=reference.nn
REFERENCE=stockfish
REFERENCE_NET=nn-1a298aa575a0.nnue
GAMES=${GAMES:-4000}
ALPHA=1e-300
BETA=1e-300
ELO0=0
ELO1=5
KEEP_LOS=95
# The Elo gate of Enyo's AGENTS.md (--gate): SPRT [0, 1.5], alpha = beta = 0.1,
# cap 10000 games, rejected early at 2000 and 4000 games if elo + ci < 0,
# kept at the cap if LOS >= 80% (50-80%: only a simplification; < 50%: rejected).
GATE=
GATE_CHECKS="2000 4000"
GATE_POLL_SECONDS=${GATE_POLL_SECONDS:-120}
# A host a running training has taken plays no games: its hold would still
# leave the match a few slots there, and they slow the training down.
EXCLUDE_WORKERS=
EXCLUDE_TRAINING_HOSTS=1
TC=10+0.1
CANDIDATE_TC=
REFERENCE_TC=
NODES=
USER_COMMENT=
ENYO=${ENYO:-$HOME/code/chess/enyo}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --reference)
            REFERENCE="$2"
            shift 2
            ;;
        --candidate)
            CANDIDATE="$2"
            shift 2
            ;;
        --candidate-net)
            CANDIDATE_NET="$2"
            shift 2
            ;;
        --reference-net)
            [[ $# -ge 2 ]] || { echo "Error: --reference-net requires a net." >&2; exit 2; }
            REFERENCE_NET="$2"
            shift 2
            ;;
        --games)
            [[ $# -ge 2 ]] || { echo "Error: --games requires a count." >&2; exit 2; }
            GAMES="$2"; GAMES_SET=1
            shift 2
            ;;
        --alpha)
            [[ $# -ge 2 ]] || { echo "Error: --alpha requires a value." >&2; exit 2; }
            ALPHA="$2"; ALPHA_SET=1
            shift 2
            ;;
        --beta)
            [[ $# -ge 2 ]] || { echo "Error: --beta requires a value." >&2; exit 2; }
            BETA="$2"; BETA_SET=1
            shift 2
            ;;
        --candidate-tc)
            [[ $# -ge 2 ]] || { echo "Error: --candidate-tc requires a time control." >&2; exit 2; }
            CANDIDATE_TC="$2"
            shift 2
            ;;
        --reference-tc)
            [[ $# -ge 2 ]] || { echo "Error: --reference-tc requires a time control." >&2; exit 2; }
            REFERENCE_TC="$2"
            shift 2
            ;;
        --nodes)
            [[ $# -ge 2 ]] || { echo "Error: --nodes requires a count." >&2; exit 2; }
            NODES="$2"
            shift 2
            ;;
        --comment)
            [[ $# -ge 2 ]] || { echo "Error: --comment requires a text." >&2; exit 2; }
            USER_COMMENT="$2"
            shift 2
            ;;
        --elo0)
            [[ $# -ge 2 ]] || { echo "Error: --elo0 requires a value." >&2; exit 2; }
            ELO0="$2"; ELO0_SET=1
            shift 2
            ;;
        --elo1)
            [[ $# -ge 2 ]] || { echo "Error: --elo1 requires a value." >&2; exit 2; }
            ELO1="$2"; ELO1_SET=1
            shift 2
            ;;
        --gate)
            GATE=1
            shift
            ;;
        --exclude-workers)
            [[ $# -ge 2 ]] || { echo "Error: --exclude-workers requires hosts." >&2; exit 2; }
            EXCLUDE_WORKERS="$2"
            shift 2
            ;;
        --include-training-hosts)
            EXCLUDE_TRAINING_HOSTS=
            shift
            ;;
        *)
            echo "Error: Invalid argument '$1'. Only --candidate, --reference, --candidate-net, --reference-net, --games, --alpha, --beta, --elo0, --elo1, --gate, --candidate-tc, --reference-tc, --nodes, --exclude-workers, --include-training-hosts and --comment flags are allowed." >&2
            exit 2
            ;;
    esac
done

# The gate's values; an option given explicitly still wins.
if [[ -n "$GATE" ]]; then
    [[ -n "${ELO0_SET:-}" ]] || ELO0=0
    [[ -n "${ELO1_SET:-}" ]] || ELO1=1.5
    [[ -n "${ALPHA_SET:-}" ]] || ALPHA=0.1
    [[ -n "${BETA_SET:-}" ]] || BETA=0.1
    [[ -n "${GAMES_SET:-}" ]] || GAMES=10000
    KEEP_LOS=80
fi

if [[ -z "$CANDIDATE" ]]; then
    echo "usage: $0 [--candidate ENGINE (default reference)] [--reference ENGINE (default stockfish)] [--candidate-net NET (default reference.nn)] [--reference-net NET (default nn-1a298aa575a0.nnue)] [--games COUNT (default 4000)] [--alpha VALUE (default 1e-300)] [--beta VALUE (default 1e-300)] [--elo0 ELO (default 0)] [--elo1 ELO (default 5)] [--gate (the Elo gate: [0, 1.5], alpha = beta = 0.1, 10000 games, early reject at 2000 and 4000)] [--candidate-tc TC] [--reference-tc TC (default 10+0.1 for both)] [--nodes N (fixed nodes per move, no clock)] [--exclude-workers HOSTS] [--include-training-hosts (let a training's host play)] [--comment TEXT (replaces the commit subject)]" >&2
    exit 2
fi
if [[ -n "$NODES" && ( -n "$CANDIDATE_TC" || -n "$REFERENCE_TC" ) ]]; then
    echo "Error: --nodes plays without a clock; it does not combine with --candidate-tc or --reference-tc." >&2
    exit 2
fi

REFERENCE=$(resolve_release "$REFERENCE")
CANDIDATE=$(resolve_release "$CANDIDATE")
REFERENCE=$(resolve_path engines "$REFERENCE")
CANDIDATE=$(resolve_path engines "$CANDIDATE")
CANDIDATE_NET=$(resolve_path nets "$CANDIDATE_NET")
if [[ "$REFERENCE_NET" != *.nn && "$REFERENCE_NET" != *.nnue ]]; then
    REFERENCE_NET+=".nn"
fi
REFERENCE_NET=$(resolve_path nets "$REFERENCE_NET")
BOOK=$HOME/assets/books/AntiDraw_V2.1/WOMP_Openings_V1/WOMP_V1_+150_+159/WOMP_V1_6mvs_big_+140_+169.epd
# Symbolic links are resolved once here, so a queued run keeps the files it was
# started with even if a link such as reference moves.
REFERENCE=$(resolve_engine "$REFERENCE")
CANDIDATE=$(resolve_engine "$CANDIDATE")
CANDIDATE_NET=$(readlink -f "$CANDIDATE_NET")
REFERENCE_NET=$(readlink -f "$REFERENCE_NET")
BOOK=$(readlink -f "$BOOK")
RUN="sprt-$(basename "$CANDIDATE")-vs-$(basename "$REFERENCE")-$(date +%Y%m%d-%H%M%S)"
timeout 30 git -C "$ENYO" fetch -q origin 2>/dev/null || true
CANDIDATE_NAME=$(basename "$CANDIDATE")
FORGE_LIMITS=()
if [[ -n "$NODES" ]]; then
    FORGE_LIMITS=(--nodes "$NODES")
else
    FORGE_LIMITS=(--tc "$TC")
    [[ -n "$CANDIDATE_TC" ]] && FORGE_LIMITS+=(--candidate-tc "$CANDIDATE_TC")
    [[ -n "$REFERENCE_TC" ]] && FORGE_LIMITS+=(--reference-tc "$REFERENCE_TC")
fi
# What the candidate changes, from its commit subject; Forge generates the header.
COMMENT=
if [[ "$CANDIDATE_NAME" == enyo_* ]]; then
    COMMENT=$(git -C "$ENYO" log -1 --format=%s "${CANDIDATE_NAME#enyo_}" 2>/dev/null || true)
fi
COMMENT=${USER_COMMENT:-$COMMENT}
printf '%s\n' \
    "--candidate $(tilde "$CANDIDATE")" \
    "--candidate-net $(tilde "$CANDIDATE_NET")" \
    "--reference $(tilde "$REFERENCE")" \
    "--reference-net $(tilde "$REFERENCE_NET")" \
    "--book $(tilde "$BOOK")" \
    "--games $GAMES" \
    "--alpha $ALPHA" \
    "--beta $BETA" \
    "--elo0 $ELO0 --elo1 $ELO1" \
    "${FORGE_LIMITS[*]}"

FORGE_WORKERS=()
[[ -n "$EXCLUDE_WORKERS" ]] && FORGE_WORKERS+=(--exclude-workers "$EXCLUDE_WORKERS")
[[ -n "$EXCLUDE_TRAINING_HOSTS" ]] && FORGE_WORKERS+=(--exclude-training-hosts)
# The gate waits itself, to reject early; otherwise Forge waits.
FORGE_WAIT=(--wait)
[[ -n "$GATE" ]] && FORGE_WAIT=()

set +x
forge sprt \
    --run "$RUN" \
    ${FORGE_WAIT[@]+"${FORGE_WAIT[@]}"} \
    ${FORGE_WORKERS[@]+"${FORGE_WORKERS[@]}"} \
    --alpha "$ALPHA" \
    --beta "$BETA" \
    --elo0 "$ELO0" \
    --elo1 "$ELO1" \
    --comment "$COMMENT" \
    --book "$BOOK" \
    --candidate "$CANDIDATE" \
    --candidate-net "$CANDIDATE_NET" \
    --concurrency 1 \
    --games "$GAMES" \
    --reference "$REFERENCE" \
    --reference-net "$REFERENCE_NET" \
    --restart on \
    "${FORGE_LIMITS[@]}" \
    --threads 1

field() {
    jq -r --arg key "$1" '.display.fields[] | select(startswith($key + "=")) | split("=")[1]' <<< "$2" | head -1
}

# The gate's early reject: at 2000 and 4000 games, a run whose elo + ci is
# below 0 can no longer be kept; it is stopped there.
early_reject=
if [[ -n "$GATE" ]]; then
    checks=($GATE_CHECKS)
    while :; do
        result=$(forge status "$RUN" --json 2>/dev/null) || { sleep "$GATE_POLL_SECONDS"; continue; }
        state=$(jq -r '.state // ""' <<< "$result")
        case "$state" in
            current|stopping|queued|stalled|"") ;;
            *) break ;;
        esac
        played=$(field games "$result"); played=${played%%/*}
        if [[ ${#checks[@]} -gt 0 && "$played" =~ ^[0-9]+$ ]] && (( played >= checks[0] )); then
            elo=$(field elo "$result"); ci=$(field ci "$result")
            checks=("${checks[@]:1}")
            if [[ -n "$elo" && -n "$ci" ]] && awk -v e="$elo" -v c="$ci" 'BEGIN { exit !(e + c < 0) }'; then
                early_reject="rejected early at $played games: elo + ci = $elo + $ci < 0"
                echo "$early_reject; stopping $RUN" >&2
                forge stop "$RUN" >/dev/null || true
                break
            fi
        fi
        sleep "$GATE_POLL_SECONDS"
    done
fi

result=$(forge status "$RUN" --json)

elo=$(jq -r '.display.fields[] | select(startswith("elo=")) | split("=")[1]' <<< "$result")

llr=$(jq -r '.display.fields[] | select(startswith("llr=")) | split("=")[1] | split("/")[0]' <<< "$result")

llr_bound=$(jq -r '.display.fields[] | select(startswith("llr=")) | split("=")[1] | split("/")[1] | split(" ")[0]' <<< "$result")
games=$(jq -r '.display.fields[] | select(startswith("games=")) | split("=")[1]' <<< "$result")
ci=$(jq -r '.display.fields[] | select(startswith("ci=")) | split("=")[1]' <<< "$result")
los=$(jq -r '.display.fields[] | select(startswith("los=")) | split("=")[1]' <<< "$result")

if [[ -z "$elo" || -z "$ci" || -z "$llr" || -z "$llr_bound" || -z "$los" || -z "$games" ]]; then
    echo "Error: Forge returned incomplete SPRT results for '$RUN'." >&2
    exit 1
fi

verdict=$(awk -v llr="$llr" -v bound="$llr_bound" -v los="${los%\%}" -v keep="$KEEP_LOS" -v gate="$GATE" 'BEGIN {
    if (llr + 0 >= bound + 0)       print "H1 accepted"
    else if (llr + 0 <= -(bound + 0)) print "H0 accepted"
    else if (los + 0 >= keep + 0)     print "inconclusive at the cap: kept (LOS >= " keep "%)"
    else if (gate != "" && los + 0 >= 50) print "inconclusive at the cap: kept only if it simplifies the code (50% <= LOS < " keep "%)"
    else                              print "inconclusive at the cap: not kept (LOS < " (gate != "" ? 50 : keep) "%)"
}')
[[ -n "$early_reject" ]] && verdict=$early_reject

printf 'elo=%s ci=%s llr=%s/%s los=%s games=%s: %s\n' \
    "$elo" "$ci" "$llr" "$llr_bound" "$los" "$games" "$verdict"
