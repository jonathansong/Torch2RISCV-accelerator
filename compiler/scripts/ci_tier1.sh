#!/usr/bin/env bash
# CI tier 1 (docs/future_work.md §3): checks that need no IREE build, run on every
# push by .github/workflows/ci.yml and locally the same way.
#   compiler/scripts/ci_tier1.sh [lint] [firmware] [python]     (default: all three)
#   lint      ruff with pyflakes' rules (ruff.toml) over the repository's own Python
#   firmware  every PicoRV32 firmware rebuilt from source (clang / lld 18) must equal
#             its committed .bin byte for byte; vector must build
#   python    the compressed-tensors importer on synthetic checkpoints
#             (test_ct_import.py; needs build/llm_cache/SmolLM2-135M/tokenizer.json)
# Environment: PYTHON (default python3), RUFF (default ruff).
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
PYTHON=${PYTHON:-python3}
RUFF=${RUFF:-ruff}
steps=("$@")
[ ${#steps[@]} -gt 0 ] || steps=(lint firmware python)
fail=0

step_lint() {
  "$RUFF" check --no-cache .
}

step_firmware() {
  # built in a scratch copy of the tracked sources, so the tree stays untouched
  local t rc=0
  t=$(mktemp -d)
  git archive HEAD firmware rtl/picorv32 | tar x -C "$t"
  # the working tree's changes too (a local run before a commit)
  git diff HEAD --binary -- firmware rtl/picorv32 | (cd "$t" && git apply --allow-empty 2>/dev/null || true)
  for d in rt bwtest desc_run gemm matmul matmul_insn membench; do
    local bin
    bin=$(cd "$t/firmware/$d" && ls ./*_fw.bin)
    mv "$t/firmware/$d/$bin" "$t/firmware/$d/$bin.committed"
    if ! make -s -C "$t/firmware/$d" > "$t/$d.log" 2>&1; then
      echo "firmware $d: build FAILED"; cat "$t/$d.log"; rc=1
    elif cmp -s "$t/firmware/$d/$bin" "$t/firmware/$d/$bin.committed"; then
      echo "firmware $d: $bin identical ($(stat -c %s "$t/firmware/$d/$bin") bytes)"
    else
      echo "firmware $d: $bin DIFFERS from the committed one (rebuild and commit it)"; rc=1
    fi
  done
  for d in vector; do      # (rvb needs a dispatch prepared by rv_dispatch.py: tier 2)
    if make -s -C "$t/firmware/$d" > "$t/$d.log" 2>&1; then
      echo "firmware $d: builds"
    else
      echo "firmware $d: build FAILED"; cat "$t/$d.log"; rc=1
    fi
  done
  rm -rf "$t"
  return $rc
}

step_python() {
  local out
  out=$(mktemp -d)
  "$PYTHON" -u compiler/tests/test_ct_import.py --out "$out"
  local rc=$?
  rm -rf "$out"
  return $rc
}

for s in "${steps[@]}"; do
  echo "== $s"
  t0=$SECONDS
  if "step_$s"; then echo "[PASS] $s ($((SECONDS - t0)) s)"; else echo "[FAIL] $s ($((SECONDS - t0)) s)"; fail=1; fi
done
exit $fail
