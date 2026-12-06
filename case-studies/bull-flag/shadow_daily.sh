#!/usr/bin/env bash
# The bull flag's daily shadow run, unattended, for a fresh cloud session on a checkout of main:
#
#     bash case-studies/bull-flag/shadow_daily.sh               # the latest completed session, and a backfill
#     bash case-studies/bull-flag/shadow_daily.sh --dry-run     # the same, on a scratch ledger branch
#     bash case-studies/bull-flag/shadow_daily.sh --day 2026-12-04 --branch some-scratch-branch
#
# 1. Installs the dependencies and builds the Rust engine (the Python engine runs if the build fails; the
#    summary says which ran).
# 2. Restores the ledger from the data branch (bull-flag-shadow-ledger), in a separate worktree; the first run
#    starts empty. The ledger never goes to main.
# 3. Runs `shadow.py --daily`: the latest completed NYSE session, then every session from COUNT_FROM without a
#    ledger row that Yahoo still serves, oldest first. A session already in the ledger is not run again, so a
#    second run is a no-op.
# 4. Commits the ledger's CSVs and the day's summary (shadow/summaries/YYYY-MM-DD.md) to the data branch, with a
#    plain message, and pushes, retrying network errors.
# 5. Prints a markdown summary (also in $SHADOW_SUMMARY, default /tmp/bull-flag-shadow-summary.md).
#
# Exit codes: 0 ok or not a session; 2 live != backtest (a Weir bug); 3 a network or data failure; anything else
# an unexpected error. On a failure the summary still says what failed.

set -uo pipefail

BRANCH="bull-flag-shadow-ledger"
DRY=0
DAY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --branch) BRANCH="$2"; shift ;;
    --day) DAY="$2"; shift ;;
    *) echo "unknown argument: $1" >&2; exit 4 ;;
  esac
  shift
done
if [ "$DRY" = 1 ] && [ "$BRANCH" = "bull-flag-shadow-ledger" ]; then
  BRANCH="bull-flag-shadow-ledger-dryrun"
fi

ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || { echo "not inside the weir repository" >&2; exit 4; }
cd "$ROOT" || exit 4
STUDY="case-studies/bull-flag"
SUMMARY="${SHADOW_SUMMARY:-/tmp/bull-flag-shadow-summary.md}"
WT=""

cleanup() {
  if [ -n "$WT" ] && [ -d "$WT" ]; then git worktree remove --force "$WT" >/dev/null 2>&1; fi
  git branch -D "shadow-ledger-tmp-$$" >/dev/null 2>&1 || true
}
trap cleanup EXIT

# a summary for failures outside shadow.py (it writes its own)
fail() {
  local code="$1"; shift
  {
    echo "## Bull flag shadow run: FAILED (exit $code)"
    echo
    echo "- Ledger branch: \`$BRANCH\`$( [ "$DRY" = 1 ] && echo ' (dry run)')"
    echo "- What failed: $*"
  } > "$SUMMARY"
  cat "$SUMMARY"
  exit "$code"
}

retry() {   # retry a network command 4 times, waiting 2, 4, 8, 16 s
  local n=0
  until "$@"; do
    n=$((n + 1))
    [ "$n" -ge 5 ] && return 1
    sleep $((2 ** n))
  done
}

# --- 1. dependencies and the engine -----------------------------------------------------------------------------
echo "== $(python --version 2>&1) at $(command -v python)" >&2
echo "== installing dependencies" >&2
retry python -m pip install -q --disable-pip-version-check numpy pandas requests exchange_calendars >&2 \
  || fail 3 "pip install numpy pandas requests exchange_calendars (network?)"
if python scripts/build_engine.py >&2; then
  echo "== Rust engine built" >&2
else
  echo "== the Rust engine did not build: the Python engine runs" >&2
fi

# --- 2. the ledger, from the data branch ------------------------------------------------------------------------
WT="$(mktemp -d)/ledger"
retry git ls-remote --heads origin >/dev/null 2>&1 || fail 3 "git ls-remote origin (network?)"
if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
  retry git fetch -q origin "$BRANCH" || fail 3 "git fetch origin $BRANCH"
  git worktree add -q --detach "$WT" FETCH_HEAD || fail 4 "git worktree add (ledger branch $BRANCH)"
  echo "== ledger restored from $BRANCH ($(git -C "$WT" rev-parse --short HEAD))" >&2
  NEW=0
else
  git worktree add -q --detach "$WT" HEAD || fail 4 "git worktree add"
  git -C "$WT" checkout -q --orphan "shadow-ledger-tmp-$$" && git -C "$WT" rm -rqf . >/dev/null \
    && git -C "$WT" clean -fdq || fail 4 "creating the orphan ledger branch"
  echo "== no branch $BRANCH yet: an empty ledger" >&2
  NEW=1
fi
LEDGER="$WT/$STUDY/shadow"
mkdir -p "$LEDGER/summaries"

# --- 3. the run -------------------------------------------------------------------------------------------------
rm -f "$SUMMARY" "$SUMMARY.day"
ARGS=(--daily --ledger "$LEDGER" --summary "$SUMMARY")
[ -n "$DAY" ] && ARGS+=(--day "$DAY")
python "$STUDY/shadow.py" "${ARGS[@]}" >&2
CODE=$?
[ -s "$SUMMARY" ] || fail "${CODE/#0/1}" "shadow.py --daily exited $CODE without a summary (see the log above)"

# --- 4. commit the ledger to the data branch --------------------------------------------------------------------
SHA=""
PUSHED="no changes: nothing committed"
if [ -s "$SUMMARY.day" ]; then
  read -r TARGET WROTE < "$SUMMARY.day"
  if [ "$WROTE" = 1 ]; then
    cp "$SUMMARY" "$LEDGER/summaries/$TARGET.md"
  fi
  ( shopt -s nullglob; cd "$WT" && files=("$STUDY/shadow/"*.csv "$STUDY/shadow/summaries/"*.md) \
      && { [ ${#files[@]} -eq 0 ] || git add -- "${files[@]}"; } ) || fail 4 "git add (ledger files)"
  if ! git -C "$WT" diff --cached --quiet; then
    NAME="$(git config user.name || echo 'bull flag shadow run')"
    EMAIL="$(git config user.email || echo 'shadow-run@localhost')"
    git -C "$WT" -c user.name="$NAME" -c user.email="$EMAIL" commit -q \
      -m "Bull flag shadow ledger: $TARGET" || fail 4 "git commit"
    SHA="$(git -C "$WT" rev-parse HEAD)"
    if retry git -C "$WT" push -q origin "HEAD:refs/heads/$BRANCH"; then
      PUSHED="committed $SHA to \`$BRANCH\`$( [ "$NEW" = 1 ] && echo ' (a new branch)')"
    else
      PUSHED="committed $SHA but the push to \`$BRANCH\` FAILED"
      [ "$CODE" = 0 ] && CODE=3
    fi
  fi
fi

# --- 5. the summary ---------------------------------------------------------------------------------------------
{
  echo
  echo "Ledger: $PUSHED$( [ "$DRY" = 1 ] && echo ' (dry run)')."
} >> "$SUMMARY"
cat "$SUMMARY"
exit "$CODE"
