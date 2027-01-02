#!/usr/bin/env bash
# S2 on the board (integrations/llama_vllm_framework_integration.md §10.2): the
# L group, test_llama_sa.py, with llama-server (LLAMA_SA_ENGINE=ON, aarch64)
# on the v3.14 bundles, under board_launcher.py (the overlay and rt_fw).
# Files: $LLAMA_SA_DIR (default /home/ubuntu/llama_sa) with llama-server,
# libsa_llm.so (next to it: RUNPATH $ORIGIN), test_llama_sa.py,
# test_llm_engine.py and the vocab-only GGUFs in gguf/; the bundles
# /home/ubuntu/deploy_hfgen_<model>c_v314 (manifest.json, sa-llm-run: the references).
#   sudo bash board_llama_sa.sh smollm2 [qwen3 llama gemma]
# BUNDLE_TAG (default v314): the bundles deploy_hfgen_<model>c_<tag>, deploy_moe_granite24q_<tag>
set -u
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh 2>/dev/null
E=${LLAMA_SA_DIR:-/home/ubuntu/llama_sa}
declare -A GGUF=([smollm2]=SmolLM2-135M-W8A8 [qwen3]=Qwen3-0.6B-W8A8 [llama]=Llama-3.2-1B-Instruct-W8A8
                 [gemma]=gemma-3-270m [granite]=granite-3.1-1b-a400m-base
                 [qwen17b]=Qwen3-1.7B-W8A8)      # (BUNDLE_TAG=d3: docs/ddr_addressing_d0.md §10)
rc=0
for m in "${@:-smollm2}"; do
  B=/home/ubuntu/deploy_hfgen_${m}c_${BUNDLE_TAG:-v314}
  [ "$m" = granite ] && B=/home/ubuntu/deploy_moe_granite24q_${BUNDLE_TAG:-v314}     # (decode only)
  MB=$(awk '{print $NF}' "$B/board.txt")
  LOG=$E/results_${m}.log
  cd "$B" || exit 1
  {
    echo "== $m ($B, window $MB MB) $(date -Is)"
    python3 board_launcher.py --mb "$MB" -- python3 -u "$E/test_llama_sa.py" --board --bundle "$B" \
      --gguf "$E/gguf/${GGUF[$m]}.gguf" --server "$E/llama-server" --run "$B/sa-llm-run" --logs "$E/logs_$m"
    echo "== $m: L tests exit $?"
  } 2>&1 | tee "$LOG"
  grep -q "L tests exit 0" "$LOG" || rc=1
done
exit $rc
