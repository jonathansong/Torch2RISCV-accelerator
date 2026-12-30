#!/bin/bash
# compiler/scripts/moe_granite_l2_fused.sh: Granite-3.1-1B-A400M, 2 layers, with one dispatch per decode MoE
# layer (--iree-sa-moe-fuse-experts, compile_sa.sh's default since K3, docs/moe_small_items_design.md K1, scheduled by K2) against the split build of
# compiler/scripts/moe_granite_l2_trace.sh (run that first: build/moe/granite/l2_v314):
#   1. compile the export build/moe/granite/l2 into build/moe/granite/l2_fused, its RISC-V image;
#   2. the sim: 32 prompt tokens and 4 decode steps, the logits byte for byte against l2_v314's;
#   3. dispatch_check of the decode dispatches (T = 16, 32, 48, 64, --pos 0, --dirty, expert ids);
#   4. a sim trace for perf_model (build/perfmodel/granite_l2_fused.trace).
set -e
R=$(cd "$(dirname "$0")/../.." && pwd); cd $R
IR=${IREE_ROOT:-build/iree-v3.14.0}; P=$IR/venv/bin/python
RUN=$IR/build-sa-host/runtime/plugins/hal/drivers/sa/sa-llm-run
G=build/moe/granite; T=$G/l2_fused; B=$G/l2_v314
[ -f $B/sa.vmfb ] || { echo "run compiler/scripts/moe_granite_l2_trace.sh first ($B)"; exit 1; }
mkdir -p $T; cp --update=none $G/l2/qllama.mlir $G/l2/qllama.irpa $B/prompt.npy $B/sa_args.txt $T/
cp --update=none $G/l2/compile_flags.txt $T/ 2>/dev/null || printf -- '--iree-sa-max-dynamic=64\n--iree-flow-inline-constants-max-byte-length=1\n' > $T/compile_flags.txt
rm -rf $T/sa_binaries $T/rv_ll $T/rv; mkdir -p $T/sa_binaries $T/rv_ll
SA_D=16 SA_GEMV_PORTS=4 SA_COMPILE_FLAGS="--iree-sa-form-moe --iree-sa-codegen-report --iree-sa-emit-riscv=$T/rv_ll --iree-hal-dump-executable-binaries-to=$T/sa_binaries" \
  compiler/scripts/compile_sa.sh $T > $T/compile.log 2>&1
echo "codegen ok: $(grep -c 'sa codegen.*: ok' $T/compile.log), host: $(grep 'sa codegen' $T/compile.log | grep -c 'on the host')"
$P compiler/tests/rv_image.py $T/rv_ll --out $T/rv | tail -1
TOK=$($P -c "import numpy as np; print(','.join(map(str, np.resize(np.load('$B/prompt.npy'), 32).tolist())))")
for m in fused split; do
  D=$T; [ $m = split ] && D=$B
  S=/tmp/sa_fused_$$_$m.sock
  $P compiler/sim/sa_sim_server.py --d 16 --mb 400 --socket $S --once > $T/server_$m.log 2>&1 &
  sleep 5
  rm -f $T/logits_$m.bin
  SA_RV=$D/rv SA_RV_ONLY=rv_only SA_SIM_SOCKET=$S $RUN --device=sa --module=$D/sa.vmfb --parameters=model=$D/sa_packed.irpa \
    --tokens=$TOK --generate=4 --abi=hfv --pad=16 --valid_len=64 --prefill=16 --logits_out=$T/logits_$m.bin > $T/run_$m.log 2>&1
  wait
done
cmp $T/logits_fused.bin $T/logits_split.bin && echo "logits identical ($(stat -c %s $T/logits_fused.bin) bytes)"
N=$(grep "sa codegen: main" $T/compile.log | sed 's/.*dispatch_\([0-9]*\)_.*/\1/' | tr '\n' ' ')
for a in "--t 16 --dirty --ids 31,0,7,12,5,30,2,19" "--t 32 --ids 3,9,27,1,14,22,6,18" "--t 48 --dirty --ids 0,1,2,3,4,5,6,7" \
         "--t 64 --ids 24,25,26,27,28,29,30,31" "--t 16 --pos 0 --ids 11,4,8,15,20,23,10,13"; do
  echo "dispatch_check $a: $($P compiler/tests/dispatch_check.py $T/sa_sources $T/sa_binaries $a --rv $T/rv $N 2>&1 | tail -1)"
done
SA_RV=$T/rv SA_RV_ONLY=rv_only DEPLOY=$G MODEL=l2_fused MB=400 OUT=granite_l2_fused compiler/scripts/perf_trace.sh > /dev/null 2>&1
echo DONE
