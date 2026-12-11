#!/usr/bin/env bash
# The IREE source tree of the pin ($IREE_SRC): IREE at $IREE_TAG (cloned if
# absent; its commit must be $IREE_REV), the local patches
# (compiler/patches/iree/*.patch), and the compiler's submodules (llvm-project,
# torch-mlir), shallow, at the revisions IREE pins. stablehlo is not compiled
# (IREE_INPUT_STABLEHLO=OFF), but IREE's configure step requires every
# submodule to be initialized.
set -euo pipefail
source "$(dirname "$0")/../env.sh"

if [ ! -d "$IREE_SRC/.git" ]; then
  echo "cloning IREE $IREE_REV into $IREE_SRC"
  mkdir -p "$IREE_SRC"
  git -C "$IREE_SRC" init -q
  git -C "$IREE_SRC" remote add origin https://github.com/iree-org/iree.git
  git -C "$IREE_SRC" fetch -q --depth 1 origin "refs/tags/$IREE_TAG:refs/tags/$IREE_TAG"
  git -C "$IREE_SRC" checkout -q "$IREE_TAG"
  (cd "$IREE_SRC" && bash build_tools/scripts/git/update_runtime_submodules.sh)
fi
# the pin, or a branch on it (try_iree_upgrade.sh commits the patches: sa-patches)
have=$(git -C "$IREE_SRC" rev-parse --short=10 HEAD)
if ! git -C "$IREE_SRC" merge-base --is-ancestor "$IREE_REV" HEAD 2>/dev/null; then
  echo "error: $IREE_SRC is at $have, not $IREE_REV ($IREE_TAG) or a commit on it" >&2
  exit 1
fi

# local fixes to IREE (compiler/patches/iree/*.patch), applied once
for p in "$SA_COMPILER"/patches/iree/*.patch; do
  if git -C "$IREE_SRC" apply --check "$p" 2>/dev/null; then
    git -C "$IREE_SRC" apply "$p" && echo "applied $(basename "$p")"
  elif ! git -C "$IREE_SRC" apply --reverse --check "$p" 2>/dev/null; then
    echo "error: $(basename "$p") does not apply to $IREE_SRC" >&2
    exit 1
  fi
done

avail=$(df -BG --output=avail "$IREE_SRC" | tail -1 | tr -dc 0-9)
echo "IREE $have in $IREE_SRC; free disk ${avail} GB"
if [ "$avail" -lt 6 ]; then
  echo "error: need about 5 GB for the llvm-project and torch-mlir sources" >&2
  exit 1
fi

for sm in third_party/llvm-project third_party/torch-mlir third_party/stablehlo; do
  echo "== $sm"
  git -C "$IREE_SRC" submodule update --init --depth 1 --single-branch "$sm"
done
git -C "$IREE_SRC" submodule status third_party/llvm-project third_party/torch-mlir third_party/stablehlo
du -sh "$IREE_SRC"
