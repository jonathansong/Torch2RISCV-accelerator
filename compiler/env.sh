# Environment of the MLIR / IREE compiler work (docs/iree_compiler_plan.md).
# Source it:  source compiler/env.sh
#
# Everything large lives under build/ (git-ignored), in one directory per IREE
# release: IREE_ROOT holds the source tree (src), the compiler build
# (build-compiler), the sa runtime builds (build-sa-host, build-sa-aarch64) and
# the Python venv (venv). build/iree is the tree of the earlier pin (IREE 3.11,
# e4a3b0405d, until 2026-12); IREE_ROOT=$SA_REPO/build/iree selects it (with
# IREE_REV=e4a3b0405d and the patch stack of that time, git history).

_SA_COMPILER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SA_REPO="$(cd "$_SA_COMPILER_DIR/.." && pwd)"
export SA_COMPILER="$_SA_COMPILER_DIR"

# IREE release v3.14.0 (with compiler/patches/iree applied)
export IREE_TAG="${IREE_TAG:-v3.14.0}"
export IREE_REV="${IREE_REV:-5332c68297}"
export IREE_ROOT="${IREE_ROOT:-$SA_REPO/build/iree-v3.14.0}"
export IREE_SRC="${IREE_SRC:-$IREE_ROOT/src}"
export IREE_BUILD="${IREE_BUILD:-$IREE_ROOT/build-compiler}"
export IREE_INSTALL="${IREE_INSTALL:-$IREE_ROOT/install-compiler}"

# Python: torch, iree-turbine, iree-base-compiler / runtime 3.14 (frontend, stage C0)
export SA_VENV="${SA_VENV:-$IREE_ROOT/venv}"
export SA_PY="$SA_VENV/bin/python"

# Our plugins (compiled into iree-compile through IREE_CMAKE_PLUGIN_PATHS)
export SA_PLUGIN_PATHS="$SA_COMPILER/plugins/sa"

# Build parallelism (project convention: 4 jobs); links are memory hungry: 1 at a time
export SA_JOBS="${SA_JOBS:-4}"
export SA_LINK_JOBS="${SA_LINK_JOBS:-1}"

# The iree-compile built here, when present, comes first
if [ -x "$IREE_BUILD/tools/iree-compile" ]; then
  export PATH="$IREE_BUILD/tools:$PATH"
fi
