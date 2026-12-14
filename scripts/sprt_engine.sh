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
KEEP_LOS=95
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
            GAMES="$2"
            shift 2
            ;;
        --alpha)
            [[ $# -ge 2 ]] || { echo "Error: --alpha requires a value." >&2; exit 2; }
            ALPHA="$2"
            shift 2
            ;;
        --beta)
            [[ $# -ge 2 ]] || { echo "Error: --beta requires a value." >&2; exit 2; }
            BETA="$2"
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
        *)
            echo "Error: Invalid argument '$1'. Only --candidate, --reference, --candidate-net, --reference-net, --games, --alpha, --beta, --candidate-tc, --reference-tc, --nodes and --comment flags are allowed." >&2
            exit 2
            ;;
    esac
done

if [[ -z "$CANDIDATE" ]]; then
    echo "usage: $0 [--candidate ENGINE (default reference)] [--reference ENGINE (default stockfish)] [--candidate-net NET (default reference.nn)] [--reference-net NET (default nn-1a298aa575a0.nnue)] [--games COUNT (default 4000)] [--alpha VALUE (default 1e-300)] [--beta VALUE (default 1e-300)] [--candidate-tc TC] [--reference-tc TC (default 10+0.1 for both)] [--nodes N (fixed nodes per move, no clock)] [--comment TEXT (replaces the commit subject)]" >&2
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
    "${FORGE_LIMITS[*]}"

set +x
forge sprt \
    --run "$RUN" \
    --wait \
    --alpha "$ALPHA" \
    --beta "$BETA" \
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

verdict=$(awk -v llr="$llr" -v bound="$llr_bound" -v los="${los%\%}" -v keep="$KEEP_LOS" 'BEGIN {
    if (llr + 0 >= bound + 0)       print "H1 accepted"
    else if (llr + 0 <= -(bound + 0)) print "H0 accepted"
    else if (los + 0 >= keep + 0)     print "inconclusive at the cap: kept (LOS >= " keep "%)"
    else                              print "inconclusive at the cap: not kept (LOS < " keep "%)"
}')

printf 'elo=%s ci=%s llr=%s/%s los=%s games=%s: %s\n' \
    "$elo" "$ci" "$llr" "$llr_bound" "$los" "$games" "$verdict"
