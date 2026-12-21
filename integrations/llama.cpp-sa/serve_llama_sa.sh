#!/usr/bin/env bash
# llama-server on the board on a v3.14 bundle (the web UI and the OpenAI API),
# under board_launcher.py (the overlay and rt_fw). Ctrl-C stops it.
#   sudo bash serve_llama_sa.sh [llama|qwen3|smollm2|gemma] [extra llama-server args]
# From the host: ssh -L 8080:127.0.0.1:8080 ubuntu@10.42.0.2, then http://127.0.0.1:8080
# Only Llama's vocab GGUF has a chat template; for the others llama-server falls back to its default.
set -u
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh 2>/dev/null
E=${LLAMA_SA_DIR:-/home/ubuntu/llama_sa}
declare -A GGUF=([smollm2]=SmolLM2-135M-W8A8 [qwen3]=Qwen3-0.6B-W8A8 [llama]=Llama-3.2-1B-Instruct-W8A8
                 [gemma]=gemma-3-270m [granite]=granite-3.1-1b-a400m-base)
m=${1:-llama}
shift || true
B=/home/ubuntu/deploy_hfgen_${m}c_v314
[ "$m" = granite ] && B=/home/ubuntu/deploy_moe_granite24q_v314     # (decode only)
MB=$(awk '{print $NF}' "$B/board.txt")
cd "$B" || exit 1
exec python3 board_launcher.py --mb "$MB" -- "$E/llama-server" -m "$E/gguf/${GGUF[$m]}.gguf" --sa-bundle "$B" \
  -np 1 --no-context-shift --fit off --host 127.0.0.1 --port "${PORT:-8080}" "$@"
