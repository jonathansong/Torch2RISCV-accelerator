#!/usr/bin/env bash
# S3 on the board (integrations/llama_vllm_framework_integration.md §10.3): the
# remote engine, sa-llm-server and libsa_llm_remote.so, both on the board (loopback).
#   1. R1: compiler/tests/test_llm_engine.py through the remote client (--serve), under the launcher
#   2. R2-R6: compiler/tests/test_remote.py, each sa-llm-server under its own launch;
#      the first model only (FAULT_ALL=1: every model) also R7 (--lost: DEVICE_LOST, a new launch)
# Files: $REMOTE_DIR (default /home/ubuntu/remote) with sa-llm-server, libsa_llm_remote.so
# (the aarch64 builds), test_llm_engine.py and test_remote.py; the bundles
# /home/ubuntu/deploy_hfgen_<model>c_v314.
#   sudo bash board_remote.sh smollm2 [qwen3 llama gemma]
# BUNDLE_TAG (default v314): the bundles deploy_hfgen_<model>c_<tag>, deploy_moe_granite24q_<tag>
set -u
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh 2>/dev/null
E=${REMOTE_DIR:-/home/ubuntu/remote}
FIRST=${1:-smollm2}
rc=0
for m in "${@:-smollm2}"; do
  B=/home/ubuntu/deploy_hfgen_${m}c_${BUNDLE_TAG:-v314}
  [ "$m" = granite ] && B=/home/ubuntu/deploy_moe_granite24q_${BUNDLE_TAG:-v314}     # (decode only)
  MB=$(awk '{print $NF}' "$B/board.txt")
  LOG=$E/results_${m}.log
  cd "$B" || exit 1
  {
    echo "== $m ($B, window $MB MB) $(date -Is)"
    python3 board_launcher.py --mb "$MB" -- python3 -u "$E/test_llm_engine.py" --board --bundle "$B" \
      --lib "$E/libsa_llm_remote.so" --serve "$E/sa-llm-server" --run "$B/sa-llm-run"
    r1=$?
    lost=""
    if [ "$m" = "$FIRST" ] || [ -n "${FAULT_ALL:-}" ]; then lost=--lost; fi
    python3 -u "$E/test_remote.py" --board --bundle "$B" --lib "$E/libsa_llm_remote.so" --serve "$E/sa-llm-server" \
      --launch "python3 $B/board_launcher.py --mb $MB --" --logs "$E/logs_$m" $lost
    r2=$?
    echo "== $m: R1 exit $r1, R2-R7 exit $r2"
  } 2>&1 | tee "$LOG"
  grep -q "R1 exit 0, R2-R7 exit 0" "$LOG" || rc=1
done
exit $rc
