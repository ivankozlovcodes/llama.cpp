#!/usr/bin/env bash
# unsloth_mix.sh: rebuild an Unsloth "mix" release (mainline tag + pinned PR commits) as a local git branch.
#
# Usage: unsloth_mix.sh [--dry-run] [--force] PINSET_REF [BRANCH]
#   PINSET_REF  a commit or tag in unslothai/llama.cpp whose scripts/unsloth/pr-set.json defines the mix,
#               e.g. b12651-mix-c7059d6 (a release tag) or upstream/master (the newest pin set).
#   BRANCH      local branch to create (default: unsloth-mix-<base>-<hash>). Refuses to overwrite unless --force.
#   --dry-run   only print the base tag, pin count and pin-set hash (the 7 hex chars in "<base>-mix-<hash>").
# Run inside a clone with remotes: upstream = unslothai/llama.cpp, mainline = ggml-org/llama.cpp (added if missing).
# The base tag is the release tag's prefix (b12651-mix-c7059d6 -> b12651); for a branch ref, set BASE=b#### explicitly.
#
# What it does, matching Unsloth's .github/workflows/unsloth-prebuilt.yml "resolve" step:
#   checkout mainline tag BASE; for each pin in pr-set.json order: fetch the commit (PR repo, else upstream refs/pins/<sha>),
#   `git merge --no-ff` (diff3); on conflict run Unsloth's scripts/unsloth/additive_merge.py (pure add/add only), else stop.
# Differences from their release tarball: no build-info.cmake stamping, and the tarball is slimmed (docs, models, ...).
set -euo pipefail

DRY=0; FORCE=0
while [[ ${1:-} == --* ]]; do
  case $1 in --dry-run) DRY=1 ;; --force) FORCE=1 ;; *) echo "unknown flag $1" >&2; exit 2 ;; esac; shift
done
REF=${1:?PINSET_REF required}; BRANCH=${2:-}

git remote get-url mainline >/dev/null 2>&1 || git remote add mainline https://github.com/ggml-org/llama.cpp
git fetch -q upstream --tags 2>/dev/null || true

WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
git show "$REF:scripts/unsloth/pr-set.json" > "$WORK/pr-set.json"
git show "$REF:scripts/unsloth/additive_merge.py" > "$WORK/additive_merge.py"

# pins as "repo number sha", plus the set hash exactly as the workflow computes it
python3 - "$WORK/pr-set.json" > "$WORK/pins.txt" <<'PY'
import json, re, sys
for p in json.load(open(sys.argv[1]))["prs"]:
    url = p if isinstance(p, str) else p["url"]
    m = re.match(r"https://github\.com/([^/]+/llama\.cpp)/pull/(\d+)/commits/([0-9a-f]{40})", url)
    print(m[1], m[2], m[3])
PY
HASH=$(awk '{printf "%s#%s:%s\n", $1, $2, $3}' "$WORK/pins.txt" | sha256sum | cut -c1-7)
BASE=${BASE:-${REF%%-mix-*}}
[[ $BASE =~ ^b[0-9]+$ ]] || { echo "cannot derive the base tag from '$REF'; set BASE=b####" >&2; exit 2; }
echo "base $BASE | pins $(wc -l < "$WORK/pins.txt") | pin-set hash $HASH | tag would be $BASE-mix-$HASH"
# Note: entries marked {"required": false} are skipped by the workflow once their PR is closed; this script
# includes every entry, so for such sets the hash can differ from the release tag (none exist in c7059d6).
(( DRY )) && exit 0

BRANCH=${BRANCH:-unsloth-mix-$BASE-$HASH}
if git rev-parse -q --verify "refs/heads/$BRANCH" >/dev/null && (( ! FORCE )); then
  echo "branch $BRANCH exists; pass --force to rebuild it" >&2; exit 1
fi
[[ -z $(git status --porcelain --untracked-files=no) ]] || { echo "working tree not clean" >&2; exit 1; }

git fetch -q --no-tags mainline "refs/tags/$BASE:refs/tags/$BASE"
git checkout -q -B "$BRANCH" "refs/tags/$BASE"
while read -r SRC NUM SHA; do
  git fetch -q --no-tags "https://github.com/$SRC.git" "$SHA" 2>/dev/null \
    || git fetch -q --no-tags upstream "refs/pins/$SHA" 2>/dev/null \
    || { echo "cannot fetch $SRC#$NUM @ $SHA" >&2; exit 1; }
  if git -c merge.conflictStyle=diff3 merge -q --no-ff --no-edit -m "Merge $SRC#$NUM @ $SHA" "$SHA" >/dev/null 2>&1; then
    echo "ok        $SRC#$NUM"
  elif python3 "$WORK/additive_merge.py" >/dev/null 2>&1 && [[ -z $(git diff --name-only --diff-filter=U) ]]; then
    git commit -q --no-edit; echo "additive  $SRC#$NUM"
  else
    git merge --abort; echo "CONFLICT  $SRC#$NUM: does not merge onto $BASE + the pins before it" >&2; exit 1
  fi
done < "$WORK/pins.txt"
echo "built $BRANCH at $(git rev-parse --short HEAD) (tree $(git rev-parse --short HEAD^{tree}))"
