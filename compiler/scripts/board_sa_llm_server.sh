#!/usr/bin/env bash
# sa-llm-server on the board on a v3.14 bundle, under board_launcher.py (the
# overlay, rt_fw), for a framework on the host (§8.2 of
# integrations/llama_vllm_framework_integration.md):
#   sudo bash board_sa_llm_server.sh [smollm2|qwen3|llama|gemma]     (Ctrl-C, or pkill -x sa-llm-server, stops it)
#   host: ssh -N -L 7070:127.0.0.1:7070 ubuntu@10.42.0.2
#         llama-server -m <vocab.gguf> --sa-endpoint tcp://127.0.0.1:7070 -np 1 --no-context-shift --fit off
# LOOP=1 starts it again after it exits (after DEVICE_LOST: a new launch restarts the firmware).
# SA_FAULT_FILE (default /tmp/sa_remote_fault) arms the fault injection (the tests).
# BUNDLE_TAG (default v314): the bundles deploy_hfgen_<model>c_<tag>, deploy_moe_granite24q_<tag>
set -u
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh 2>/dev/null
E=${REMOTE_DIR:-/home/ubuntu/remote}
m=${1:-llama}
B=/home/ubuntu/deploy_hfgen_${m}c_${BUNDLE_TAG:-v314}
[ "$m" = granite ] && B=/home/ubuntu/deploy_moe_granite24q_${BUNDLE_TAG:-v314}     # (decode only)
MB=$(awk '{print $NF}' "$B/board.txt")
export SA_FAULT_FILE=${SA_FAULT_FILE:-/tmp/sa_remote_fault}
cd "$B" || exit 1
while :; do
  python3 board_launcher.py --mb "$MB" -- "$E/sa-llm-server" --bundle "$B" --listen "${LISTEN:-127.0.0.1:7070}"
  rc=$?
  [ -n "${LOOP:-}" ] || exit $rc
  echo "board_sa_llm_server: exit $rc; starting again"
  sleep 2
done
