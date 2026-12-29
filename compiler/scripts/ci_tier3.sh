#!/usr/bin/env bash
# CI tier 3 (docs/future_work.md §3): the checks that need the simulator, Vivado's
# xsim and a few GB of models, on the self-hosted runner (.github/workflows/ci-sim.yml)
# or locally.
#   compiler/scripts/ci_tier3.sh [venv] [build] [lit] [golden] [rtl] [e2e] [dispatch]
#   (default: build lit golden rtl e2e dispatch)
#   venv      the Python environment $SA_VENV from compiler/requirements-main.txt with
#             $SA_CI_PYTHON (a Python 3.13), recreated when the requirements change
#   build     iree-compile as tier 2 does (ci_tier2.sh build), then the sa runtime for
#             the host (sa-llm-run, the simulator's client)
#   lit, golden   as tier 2
#   rtl       the RTL unit testbenches in xsim (rtl/sysarray: make test test16 test128
#             testhp testmr): every testbench run must print TB PASS
#   e2e       SmolLM2-135M-W8A8 exported from the HF model, compiled for the board's
#             configuration (D = 16, 4 GEMV ports, MR = 2, row pitch) and run on the
#             simulator against transformers (test_hf_generic.py: prefill + decode)
#   dispatch  every dispatch of that compile against the oracle (dispatch_check.py)
#             at T = 16, 48 and 256 (the cache's length), with dirty local memories,
#             and at position 0
# Environment: as compiler/env.sh (IREE_ROOT, SA_VENV, SA_JOBS); VIVADO_SETTINGS
# (default the 2024.1 install); SA_CI_MODELS (default build/llm_cache); SA_CI_OUT
# (default build/ci3).
set -uo pipefail
source "$(dirname "$0")/../env.sh"
cd "$SA_REPO"
steps=("$@")
[ ${#steps[@]} -gt 0 ] || steps=(build lit golden rtl e2e dispatch)
VIVADO_SETTINGS=${VIVADO_SETTINGS:-/home/jon/Projects/Vivado2024/Vivado/2024.1/settings64.sh}
MODELS=${SA_CI_MODELS:-$SA_REPO/build/llm_cache}
OUT=${SA_CI_OUT:-$SA_REPO/build/ci3}
E2E=$OUT/smollm2
fail=0

step_venv() {
  local want have
  want=$(sha256sum compiler/requirements-main.txt | cut -c1-16)
  have=$(cat "$SA_VENV/.requirements" 2>/dev/null)
  if [ "$want" = "$have" ] && [ -x "$SA_PY" ]; then
    echo "venv $SA_VENV up to date ($want)"
    return 0
  fi
  rm -rf "$SA_VENV"
  "${SA_CI_PYTHON:-python3.13}" -m venv "$SA_VENV" || return 1
  "$SA_PY" -m pip install -q --upgrade pip || return 1
  "$SA_PY" -m pip install -q -r compiler/requirements-main.txt || return 1
  echo "$want" > "$SA_VENV/.requirements"
}

step_build() {
  bash compiler/scripts/ci_tier2.sh build || return 1
  bash compiler/scripts/build_sa_runtime.sh host
}

step_lit() { bash compiler/scripts/ci_tier2.sh lit; }
step_golden() { bash compiler/scripts/ci_tier2.sh golden; }

# the testbench runs of a Makefile target (its "sim TB=" lines)
tb_count() {
  awk -v t="$1" '/^[A-Za-z0-9_]+:/ { cur = substr($1, 1, length($1) - 1) }
                 cur == t && /sim TB=/ { n++ } END { print n + 0 }' rtl/sysarray/Makefile
}

step_rtl() {
  [ -f "$VIVADO_SETTINGS" ] || { echo "no Vivado: $VIVADO_SETTINGS" >&2; return 1; }
  local t want got log rc=0
  for t in test test16 test128 testhp testmr; do
    log=$OUT/rtl_$t.log
    mkdir -p "$OUT"
    make -s -C rtl/sysarray "$t" VIVADO_SETTINGS="$VIVADO_SETTINGS" PYTHON="$SA_PY" > "$log" 2>&1
    want=$(tb_count "$t")
    got=$(grep -c "^TB PASS" "$log")
    if grep -qE "FAIL|ERROR|FATAL" "$log" || [ "$got" != "$want" ]; then
      echo "rtl $t: $got of $want testbenches passed"
      grep -E "FAIL|ERROR|FATAL" "$log" | head -5
      rc=1
    else
      echo "rtl $t: $got of $want testbenches passed"
    fi
  done
  return $rc
}

step_e2e() {
  rm -rf "$E2E"
  mkdir -p "$E2E"
  SA_D=16 SA_GEMV_PORTS=4 SA_GEMV_MR=2 SA_GEMV_RPITCH=1 \
    SA_COMPILE_FLAGS="--iree-hal-dump-executable-binaries-to=$E2E/bins" \
    "$SA_PY" -u compiler/tests/test_hf_generic.py --model "$MODELS/SmolLM2-135M-W8A8" --out "$E2E" \
    --quant --rope --attn --prefill 16 --mb 400
}

step_dispatch() {
  [ -d "$E2E/sa_sources" ] && [ -d "$E2E/bins" ] || { echo "run the e2e step first" >&2; return 1; }
  local rc=0 a
  # T is the attention length padded to a multiple of D (sa-llm-run --pad=D): the
  # dynamic-length dispatches are compiled for those only
  for a in "--t 16" "--t 48 --dirty" "--t 256 --dirty" "--t 16 --pos 0"; do
    echo "-- dispatch_check $a"
    # shellcheck disable=SC2086
    "$SA_PY" -u compiler/tests/dispatch_check.py "$E2E/sa_sources" "$E2E/bins" $a | grep -v " OK$" || rc=1
  done
  return $rc
}

for s in "${steps[@]}"; do
  echo "== $s"
  t0=$SECONDS
  if "step_$s"; then echo "[PASS] $s ($((SECONDS - t0)) s)"; else echo "[FAIL] $s ($((SECONDS - t0)) s)"; fail=1; fi
done
exit $fail
