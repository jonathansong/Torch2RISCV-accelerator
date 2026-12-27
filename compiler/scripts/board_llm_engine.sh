#!/usr/bin/env bash
# S1 on the board (integrations/llama_vllm_framework_integration.md §10.1): the
# engine (libsa_llm.so) and the sa-llm-run built on it, against a v3.14 bundle
# whose sa-llm-run predates the engine (the reference).
#   1. the CLI: the engine's sa-llm-run and the bundle's on the same prompt +
#      generation (prompt.npy, sa_args.txt), logits compared byte for byte
#   2. compiler/tests/test_llm_engine.py --board (E1-E8, E10; --near-ctx: E2 at n_ctx - 1, n_ctx)
#   3. the first model only (FAULT_ALL=1: every model): E11, test_llm_engine.py
#      --fault-hang (a list that never ends -> DEVICE_LOST), then the CLI check
#      again under a new launch (the overlay reloaded, rt_fw restarted): recovered
# Files: $ENGINE_DIR (default /home/ubuntu/llm_engine) with libsa_llm.so,
# sa-llm-run.engine (the aarch64 builds) and test_llm_engine.py; the bundles
# /home/ubuntu/deploy_hfgen_<model>c_v314 (with manifest.json).
#   sudo bash board_llm_engine.sh smollm2 [qwen3 llama gemma]     (NEAR_CTX=1: E2 near n_ctx)
# BUNDLE_TAG (default v314): the bundles deploy_hfgen_<model>c_<tag>, deploy_moe_granite24q_<tag>
set -u
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh 2>/dev/null
E=${ENGINE_DIR:-/home/ubuntu/llm_engine}
FIRST=${1:-smollm2}
rc=0

# the CLI check of bundle $B (window $MB) under its own launch
cli() {
  python3 board_launcher.py --mb "$MB" -- python3 - "$B" "$E" <<'EOF'
import os, subprocess, sys
import numpy as np
b, e = sys.argv[1], sys.argv[2]
toks = ",".join(str(int(t)) for t in np.load(f"{b}/prompt.npy"))
args = open(f"{b}/sa_args.txt").read().split()
out = {}
for name, exe in (("bundle", f"{b}/sa-llm-run"), ("engine", f"{e}/sa-llm-run.engine")):
    lf = f"/tmp/cli_{name}.f32"
    r = subprocess.run([exe, "--device=sa", f"--module={b}/sa.vmfb", f"--parameters=model={b}/sa_packed.irpa",
                        *args, f"--tokens={toks}", "--generate=8", f"--logits_out={lf}"], capture_output=True, text=True)
    if r.returncode:
        print(f"{name}: failed\n{r.stderr[-2000:]}")
        sys.exit(1)
    print(f"{name}: {next((ln for ln in r.stdout.splitlines() if ln.startswith(('prefill:', 'sa device'))), '')}")
    out[name] = (open(lf, "rb").read(), [ln for ln in r.stdout.splitlines() if ln.startswith("tokens:")][0])
    os.unlink(lf)
same = out["bundle"] == out["engine"]
print(f"{'PASS' if same else 'FAIL'} CLI: the engine's sa-llm-run as the bundle's (tokens and logits, "
      f"{len(out['engine'][0]) // 4} floats)")
sys.exit(0 if same else 1)
EOF
}

for m in "${@:-smollm2}"; do
  B=/home/ubuntu/deploy_hfgen_${m}c_${BUNDLE_TAG:-v314}
  [ "$m" = granite ] && B=/home/ubuntu/deploy_moe_granite24q_${BUNDLE_TAG:-v314}     # (decode only)
  MB=$(awk '{print $NF}' "$B/board.txt")
  LOG=$E/results_${m}.log
  cd "$B" || exit 1
  {
    echo "== $m ($B, window $MB MB) $(date -Is)"
    cli
    r1=$?
    python3 board_launcher.py --mb "$MB" -- python3 -u "$E/test_llm_engine.py" --board --bundle "$B" \
      --lib "$E/libsa_llm.so" --run "$B/sa-llm-run" ${NEAR_CTX:+--near-ctx}
    r2=$?
    r3=0
    if [ "$m" = "$FIRST" ] || [ -n "${FAULT_ALL:-}" ]; then
      python3 board_launcher.py --mb "$MB" -- python3 -u "$E/test_llm_engine.py" --board --bundle "$B" \
        --lib "$E/libsa_llm.so" --fault-hang
      r3=$?
      echo "-- after E11: a new launch, the CLI check again"
      cli || r3=1
    fi
    echo "== $m: CLI exit $r1, engine tests exit $r2, E11 exit $r3"
  } 2>&1 | tee "$LOG"
  grep -q "CLI exit 0, engine tests exit 0, E11 exit 0" "$LOG" || rc=1
done
exit $rc
