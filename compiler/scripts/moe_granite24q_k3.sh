#!/bin/bash
# compiler/scripts/moe_granite24q_k3.sh: K3 of docs/moe_small_items_design.md. The 24-layer W8A8 Granite export of
# v3.0 / v3.1 (build/iree-v3.14.0/granite24q_v314) recompiled with one dispatch per decode MoE layer
# (--iree-sa-moe-fuse-experts, compile_sa.sh's default since K3) into build/iree-v3.14.0/granite24q_k3, no new export:
#   1. compile, the RISC-V image;
#   2. the sim: test_moe_sim.py's run A (the prompt decoded, then 4 steps; the Top-k as RISC-V code), its logits
#      byte for byte against v3.1's s6/A_decode.f32 (the board's reference, which then stays the same);
#   3. the board bundle build/deploy_moe_granite24q_k3 (deploy_moe.sh) on v3.1's overlay.
# As v3.1's (build/release_v3.1/compile/run.sh): --iree-sa-riscv, the Top-k's code in the executable (on the board
# in the core's local memory, T1).
set -e
R=$(cd "$(dirname "$0")/../.." && pwd); cd $R
IR=${IREE_ROOT:-build/iree-v3.14.0}; P=$IR/venv/bin/python
RUN=$IR/build-sa-host/runtime/plugins/hal/drivers/sa/sa-llm-run
S=$IR/granite24q_v314; T=$IR/granite24q_k3
mkdir -p $T/s6
for f in qllama.mlir qllama.irpa compile_flags.txt abi.txt; do [ -e $T/$f ] || ln $S/$f $T/$f; done
cp $S/s6/prompt.npy $S/s6/expected_tokens.npy $S/s6/expected_logits.npy $T/s6/
rm -rf $T/sa_binaries $T/rv_ll $T/rv; mkdir -p $T/sa_binaries $T/rv_ll
SA_D=16 SA_GEMV_PORTS=4 SA_COMPILE_FLAGS="--iree-sa-form-moe --iree-sa-riscv --iree-sa-emit-riscv=$T/rv_ll --iree-hal-dump-executable-binaries-to=$T/sa_binaries" \
  compiler/scripts/compile_sa.sh $T > $T/compile.log 2>&1
echo "codegen ok: $(grep -c 'sa codegen.*: ok' $T/compile.log), host: $(grep 'sa codegen' $T/compile.log | grep -c 'on the host')"
grep "fuse-moe\|moe experts" $T/compile.log | head -3 || true
$P compiler/tests/rv_image.py $T/rv_ll --out $T/rv | tail -1
TOK=$($P -c "import numpy as np; print(','.join(map(str, np.load('$T/s6/prompt.npy').tolist())))")
VL=$(grep -o -- '--iree-sa-max-dynamic=[0-9]*' $T/compile_flags.txt | cut -d= -f2)
SOCK=/tmp/sa_k3_$$.sock
$P compiler/sim/sa_sim_server.py --d 16 --mb 1500 --socket $SOCK --once > $T/s6/server.log 2>&1 &
sleep 5
SA_RV=$T/rv SA_RV_ONLY=rv_only SA_SIM_SOCKET=$SOCK SA_STATS=1 $RUN --device=sa --module=$T/sa.vmfb \
  --parameters=model=$T/sa_packed.irpa --abi=hfv --pad=16 --valid_len=$VL --tokens=$TOK --generate=4 \
  --logits_out=$T/s6/A_decode.f32 > $T/s6/A_decode.f32.run.log 2>&1
wait
cmp $T/s6/A_decode.f32 $S/s6/A_decode.f32 && echo "sim logits identical with v3.1's ($(stat -c %s $T/s6/A_decode.f32) bytes)"
grep "per step\|sa:" $T/s6/A_decode.f32.run.log | tail -2
SA_KV260_CONFIG=${SA_KV260_CONFIG:-d16_100mhz_w128_p6_gemv2_mr2_np4_m3hp0_rvhpc1_hp250_pn_lm128_pcpi_rp} \
  compiler/scripts/deploy_moe.sh $T > $T/deploy.log 2>&1 && echo "bundle: build/deploy_moe_granite24q_k3"
echo DONE
