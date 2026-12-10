#!/usr/bin/env bash
# Trial IREE upgrade: a fresh source tree at a newer IREE release, with the
# local patches that are still needed cherry-picked onto it
# (docs/future_work.md section 3, "Rebase"). Leaves build/iree/src alone.
#
#   bash compiler/scripts/try_iree_upgrade.sh            # v3.14.0
#   NEW_REV=v3.15.0 bash compiler/scripts/try_iree_upgrade.sh
#
# Output: $NEW_SRC (default build/iree-<rev>/src), a branch "sa-patches" with one
# commit per applied patch, and a log in build/iree-<rev>/upgrade.log.
# A patch that does not apply cleanly is applied with --3way: the conflicts are
# left in the tree (listed at the end), the script stops before the submodules.
# Rerun after resolving and committing: done steps are skipped.
#
# Patches made against the new release (compiler/patches/iree-v3.14/, applied
# with git am after the carried ones):
#   0006  index_castui cloneable into dispatches (a host read of the position
#         before each decode step otherwise)
# Skipped patches (already upstream in v3.14.0):
#   0001, 0002  iree-org/iree#25037, #25038
#   0005        iree-org/iree#24266, #24276 (upstream does not fold the chain)
set -euo pipefail
source "$(dirname "$0")/../env.sh"

NEW_REV="${NEW_REV:-v3.14.0}"
NEW_REV_SHORT=$(echo "$NEW_REV" | sed -E 's/^(v[0-9]+\.[0-9]+).*/\1/')   # v3.14.0 -> v3.14
OLD_REV="$IREE_REV"                       # the pin the patches were made against
NEW_ROOT="${NEW_ROOT:-$SA_REPO/build/iree-$NEW_REV}"
NEW_SRC="${NEW_SRC:-$NEW_ROOT/src}"
PATCHES=(0003 0004)                       # still carried
SKIP=(0001 0002 0005)                     # upstream in the new release
LOG="$NEW_ROOT/upgrade.log"

mkdir -p "$NEW_ROOT"
exec > >(tee -a "$LOG") 2>&1
echo "=== $(date -Is)  IREE $OLD_REV -> $NEW_REV in $NEW_SRC"

avail=$(df -BG --output=avail "$NEW_ROOT" | tail -1 | tr -dc 0-9)
if [ "$avail" -lt 10 ]; then
  echo "error: ${avail} GB free; need about 8 GB (IREE + llvm-project + torch-mlir)" >&2
  exit 1
fi

G() { git -C "$NEW_SRC" "$@"; }

# 1. the new release, shallow; the old pin as well (its blobs let --3way work)
if [ ! -d "$NEW_SRC/.git" ]; then
  mkdir -p "$NEW_SRC"
  G init -q
  G remote add origin https://github.com/iree-org/iree.git
  echo "--- fetching $NEW_REV"
  G fetch -q --depth 1 --no-recurse-submodules origin "refs/tags/$NEW_REV:refs/tags/$NEW_REV"
  G checkout -q -b sa-patches "$NEW_REV"
fi
if ! G cat-file -e "$OLD_REV^{commit}" 2>/dev/null; then
  echo "--- fetching the old pin $OLD_REV (for 3-way merges)"
  old_full=$(git -C "$IREE_SRC" rev-parse "$OLD_REV^{commit}")
  # from the local tree (fast), else from GitHub (needs the full hash)
  G fetch -q --depth 1 --no-recurse-submodules "$IREE_SRC" "$old_full" 2>/dev/null \
    || G fetch -q --depth 1 --no-recurse-submodules origin "$old_full"
fi
echo "base: $(G log -1 --format='%h %cd %s' "$NEW_REV")"

# (submodules are ignored: an interrupted step 3 leaves them at their clone's
# default branch, which step 3 corrects when rerun)
if ! G diff --quiet --ignore-submodules || ! G diff --cached --quiet --ignore-submodules; then
  echo "error: $NEW_SRC has uncommitted changes (an unresolved patch?)." >&2
  echo "Resolve, then: git -C $NEW_SRC commit -a -m '<patch subject>'; rerun." >&2
  G status --short | head -30
  exit 1
fi

# 2. the patches, one commit each
export GIT_AUTHOR_NAME="sa-upgrade" GIT_AUTHOR_EMAIL="sa-upgrade@localhost"
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
for s in "${SKIP[@]}"; do
  echo "skip $(basename "$SA_COMPILER"/patches/iree/$s-*.patch) (upstream)"
done
for n in "${PATCHES[@]}"; do
  p=$(ls "$SA_COMPILER"/patches/iree/$n-*.patch)
  name=$(basename "$p" .patch)
  subj=$(sed -n 's/^Subject: \[PATCH\] //p' "$p" | head -1)
  if G log --format=%s | grep -qxF "$name: $subj"; then
    echo "done  $name"
    continue
  fi
  if G apply --check "$p" 2>/dev/null; then
    G apply --index "$p"
    echo "clean $name"
  elif G apply --3way --index "$p"; then
    echo "3way  $name (merged without conflicts; review it)"
  else
    echo
    echo "CONFLICT $name. Files with conflicts:"
    G diff --name-only --diff-filter=U
    echo
    echo "Resolve so the behaviour stays that of the patch, then:"
    echo "  git -C $NEW_SRC add -A && git -C $NEW_SRC commit -m '$name: $subj'"
    echo "and rerun this script."
    exit 2
  fi
  G commit -q -m "$name: $subj"
done
# patches made against the new release itself (compiler/patches/iree-<rev>/,
# git format-patch output whose subject starts with the patch's name): git am
for p in "$SA_COMPILER"/patches/iree-"$NEW_REV_SHORT"/*.patch; do
  [ -e "$p" ] || continue
  name=$(basename "$p" .patch)
  if G log --format=%s | grep -q "^$name: "; then
    echo "done  $name"
    continue
  fi
  G am -q "$p" || { echo "error: $name does not apply (git -C $NEW_SRC am --abort)" >&2; exit 2; }
  echo "am    $name"
done
echo "patches: $(G log --oneline "$NEW_REV"..HEAD | wc -l) commit(s) on $NEW_REV"
G log --oneline "$NEW_REV"..HEAD

# 3. the submodules: runtime ones, then the compiler's (shallow, IREE's pins)
# Network errors (GitHub resets) are retried; a rerun resumes, as the clones
# already made are kept and only checked out at IREE's pinned commits.
retry() {
  local i
  for i in 1 2 3 4 5; do
    "$@" && return 0
    echo "  attempt $i failed; retrying in $((i * 10)) s"
    sleep $((i * 10))
  done
  echo "error: still failing after 5 attempts: $*" >&2
  echo "Rerun this script later (done steps are skipped)." >&2
  return 1
}
echo "--- runtime submodules"
retry bash -c "cd '$NEW_SRC' && bash build_tools/scripts/git/update_runtime_submodules.sh"
for sm in third_party/llvm-project third_party/torch-mlir third_party/stablehlo; do
  echo "--- $sm"
  retry G submodule update --init --depth 1 --single-branch "$sm"
done
# every submodule at the commit IREE pins ('+' = other commit, '-' = missing)
needed=$(tr -d '\r' < "$NEW_SRC/build_tools/scripts/git/runtime_submodules.txt")
needed="$needed third_party/llvm-project third_party/torch-mlir third_party/stablehlo"
# shellcheck disable=SC2086
if G submodule status $needed | grep -E '^[-+]'; then
  echo "error: the submodules above are not at IREE's pinned commits" >&2
  exit 1
fi
G submodule status third_party/llvm-project third_party/torch-mlir third_party/stablehlo

# 4. a summary for the next step
echo
echo "=== done: $(du -sh "$NEW_SRC" | cut -f1) in $NEW_SRC"
echo "Changes of the patch stack against the old patched tree (behaviour check):"
for n in "${PATCHES[@]}"; do
  p=$(ls "$SA_COMPILER"/patches/iree/$n-*.patch)
  for f in $(sed -n 's|^+++ b/||p' "$p"); do
    if [ -f "$IREE_SRC/$f" ] && [ -f "$NEW_SRC/$f" ]; then
      d=$(diff -u "$IREE_SRC/$f" "$NEW_SRC/$f" | grep -c '^[-+][^-+]' || true)
      printf '  %-80s %5s changed lines vs old tree\n' "$f" "$d"
    fi
  done
done
echo
echo "Next (configure / build, a long job: run it yourself):"
echo "  IREE_SRC=$NEW_SRC IREE_BUILD=$NEW_ROOT/build-compiler \\"
echo "  IREE_INSTALL=$NEW_ROOT/install-compiler IREE_REV=$NEW_REV \\"
echo "    SA_WITH_RISCV=1 bash compiler/scripts/build_iree_compiler.sh"
