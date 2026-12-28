#!/usr/bin/env bash
# CI tier 2 (docs/future_work.md §3): the compiler's checks, against the iree-compile
# built from the pinned IREE with the patches and this repository's plugin.
#   compiler/scripts/ci_tier2.sh [build] [lit] [golden]     (default: lit golden)
#   build   fetch the IREE sources at the pin, apply compiler/patches/iree, build
#           iree-compile / iree-opt / FileCheck with ccache (SA_WITH_RISCV=1: the
#           corpus's release cases use --iree-sa-riscv); long when the cache is cold
#   lit     the plugin's pass tests (compiler/plugins/sa/test)
#   golden  the golden corpus (compiler/tests/golden): every dispatch compiles to the
#           recorded bytes; compared by hash unless build/golden/exp has them
# Environment: as compiler/env.sh (IREE_ROOT, IREE_BUILD, SA_VENV, SA_JOBS);
# GOLDEN_JOBS (default SA_JOBS).
set -uo pipefail
source "$(dirname "$0")/../env.sh"
cd "$SA_REPO"
steps=("$@")
[ ${#steps[@]} -gt 0 ] || steps=(lit golden)
fail=0

step_build() {
  bash compiler/scripts/fetch_iree_sources.sh || return 1
  SA_WITH_RISCV=1 bash compiler/scripts/build_iree_compiler.sh --configure || return 1
  ccache --zero-stats > /dev/null 2>&1
  cmake --build "$IREE_BUILD" -j "$SA_JOBS" --target iree-compile iree-opt FileCheck || return 1
  ccache --show-stats 2>/dev/null | head -12
}

step_lit() {
  "$IREE_BUILD/llvm-project/bin/llvm-lit" -sv compiler/plugins/sa/test
}

step_golden() {
  "$SA_PY" -u compiler/tests/golden.py -j "${GOLDEN_JOBS:-$SA_JOBS}"
}

for s in "${steps[@]}"; do
  echo "== $s"
  t0=$SECONDS
  if "step_$s"; then echo "[PASS] $s ($((SECONDS - t0)) s)"; else echo "[FAIL] $s ($((SECONDS - t0)) s)"; fail=1; fi
done
exit $fail
