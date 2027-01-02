#!/usr/bin/env bash
# S4: vLLM on this host, the KV260 behind it. Per model: sa-llm-server on the board
# (board_sa_llm_server.sh, LOOP=1), an SSH tunnel, then a command on this host.
#   board_vllm_sa.sh smollm2 [qwen3 llama gemma] < password      the V tests (test_vllm_sa.py)
#   CMD='...' board_vllm_sa.sh ...                               another command; $ENDPOINT $BUNDLE $MODEL $NAME are set
# The board's sudo password is read from stdin. Refuses to start while anything uses the board.
# BUNDLE_TAG (default v314): the bundles deploy_hfgen_<model>c_<tag> (here and on the board);
# REMOTE_DIR (default /home/ubuntu/remote): the board's sa-llm-server and board_sa_llm_server.sh.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BOARD=${BOARD:-ubuntu@10.42.0.2}
PORT=${PORT:-7071}
TAG=${BUNDLE_TAG:-v314} RDIR=${REMOTE_DIR:-/home/ubuntu/remote}
IFS= read -r PW
declare -A HF=([smollm2]=SmolLM2-135M-W8A8 [qwen3]=Qwen3-0.6B-W8A8 [llama]=Llama-3.2-1B-Instruct-W8A8 [gemma]=gemma-3-270m [granite]=granite-3.1-1b-a400m-base
         [qwen17b]=Qwen3-1.7B-W8A8)      # (BUNDLE_TAG=d3: docs/ddr_addressing_d0.md §10)
on() { ssh -o BatchMode=yes "$BOARD" "$@"; }
root() { printf '%s\n' "$PW" | on "sudo -S -p '' $1"; }
busy() { on "pgrep -x llama-server || pgrep -x sa-llm-server || pgrep -f '^python3 [^ ]*board_launcher[.]py'" > /dev/null; }
LOOP_PID= TUNNEL=
stop() {
  [ -n "$TUNNEL" ] && kill "$TUNNEL" 2>/dev/null
  # (the loop first, then its server: the launcher ends with it)
  [ -n "$LOOP_PID" ] && root "sh -c 'kill $LOOP_PID; pkill -x sa-llm-server'"
  for _ in $(seq 30); do busy || break; sleep 1; done
  TUNNEL= LOOP_PID=
}
trap stop EXIT
rc=0
on true || exit 1
for NAME in "$@"; do
  if busy; then echo "the board is in use" >&2; exit 1; fi
  echo "== $NAME $(date -Is)"
  L=/tmp/sa_vllm_$NAME.log
  LOOP_PID=$(root "sh -c 'rm -f /tmp/sa_remote_fault; LOOP=1 BUNDLE_TAG=$TAG REMOTE_DIR=$RDIR nohup bash $RDIR/board_sa_llm_server.sh $NAME > $L 2>&1 < /dev/null & echo \$!'")
  for _ in $(seq 150); do on "grep -q listening $L" && break; sleep 2; done
  on "grep listening $L" || { on "tail -5 $L"; exit 1; }
  ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -N -L "$PORT:127.0.0.1:7070" "$BOARD" &
  TUNNEL=$!
  # (not by connecting: the server would take that for its one client)
  for _ in $(seq 40); do ss -Hltn "sport = :$PORT" | grep -q . && break; sleep 0.5; done
  export NAME ENDPOINT=tcp://127.0.0.1:$PORT BUNDLE=$ROOT/build/deploy_hfgen_${NAME}c_$TAG MODEL=$ROOT/build/llm_cache/${HF[$NAME]}
  [ "$NAME" = granite ] && BUNDLE=$ROOT/build/deploy_moe_granite24q_$TAG
  if [ -n "${CMD:-}" ]; then
    bash -c "$CMD" < /dev/null || rc=1
  else
    "${SA_PY:-$ROOT/build/iree-v3.14.0/venv/bin/python}" -u "$ROOT/integrations/vllm_sa/test_vllm_sa.py" --bundle "$BUNDLE" \
      --model "$MODEL" --endpoint "$ENDPOINT" --lost --fault-cmd "ssh -o BatchMode=yes $BOARD 'echo {} > /tmp/sa_remote_fault'" \
      --port 18120 --logs "$ROOT/build/vllm_sa/board_${NAME}_$TAG" < /dev/null || rc=1
  fi
  stop
done
exit $rc
