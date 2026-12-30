#!/bin/bash
# compiler/scripts/moe_granite_l2_trace.sh: Granite-3.1-1B-A400M, 2 layers (Top-8 of 32), the export build/moe/granite/l2
# recompiled with the current compiler (split: a dispatch per expert, SA_FUSE_MOE=0), its RISC-V image and a sim trace for compiler/tests/moe_kexpert_whatif.py
# (docs/moe_small_items_design.md §2.2). Writes build/moe/granite/l2_v314 and build/perfmodel/granite_l2.trace.
set -e
R=$(cd "$(dirname "$0")/../.." && pwd); cd $R
P=${IREE_ROOT:-build/iree-v3.14.0}/venv/bin/python
G=build/moe/granite; T=$G/l2_v314
mkdir -p $T; cp --update=none $G/l2/qllama.mlir $G/l2/qllama.irpa $T/
mkdir -p $T/sa_binaries $T/rv_ll
SA_D=16 SA_GEMV_PORTS=4 SA_FUSE_MOE=0 SA_COMPILE_FLAGS="--iree-sa-form-moe --iree-sa-max-dynamic=64 --iree-sa-emit-riscv=$T/rv_ll --iree-hal-dump-executable-binaries-to=$T/sa_binaries" \
  compiler/scripts/compile_sa.sh $T > $T/compile.log 2>&1
echo "executables: $(ls $T/sa_binaries | grep -c 'sadesc$')"
$P compiler/tests/rv_image.py $T/rv_ll --out $T/rv | tail -1
$P -c "import numpy as np; np.save('$T/prompt.npy', np.array([1,415,2936,9060,285,1142,28705,28740,28723,13,1014,3075,349,264,1179,1170], dtype=np.int64))"
echo "--abi=hfv --pad=16 --valid_len=64 --prefill=16" > $T/sa_args.txt
SA_RV=$T/rv SA_RV_ONLY=rv_only DEPLOY=$G MODEL=l2_v314 MB=400 OUT=granite_l2 compiler/scripts/perf_trace.sh
echo DONE
