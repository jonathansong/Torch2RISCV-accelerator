#!/usr/bin/env python3
"""The grouping of a prefill chunk's MoE rows on the core (docs/moe_prefill_design.md
§4.3, G2), checked against the oracle's Python grouping (oracle.group_rows).

A small module per case: a router projection, its M-row Top-k and a grouping
(sa.moe.group) on the ids, the values, the i64 ids and the table returned. Compiled
for the sa target with --iree-sa-form-moe (iree-sa-form-moe-regions forms the
Top-k's region, iree-sa-group-moe-rows moves the grouping in), the export's RISC-V
code built for the host (rv_image.py), then dispatch_check.py --rv on the Top-k's
dispatch with the router scores of each pattern (--scores):
  uniform   random scores;
  same      every row on the same k experts (P = M k / 2, the fewest pairs);
  distinct  row r on experts r k .. r k + k - 1 mod E: one row per expert at M k = E;
  odd       as many odd groups as there can be (P = P_max).

    python3 compiler/tests/test_moe_group.py [--out build/moe/group_test] [--d 16]
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))

# (rows, k, experts, hidden, patterns[, wstride])
CASES = [
    (16, 8, 32, 64, ["uniform", "same", "distinct", "odd"]),     # Granite's chunk
    (4, 8, 32, 64, ["distinct", "uniform"]),                     # M k = E: one row per expert
    (5, 3, 8, 64, ["uniform", "odd", "same"]),                   # odd M k, E < M k
    # with the weight column (e * wstride, docs/moe_prefill_design.md G3): Granite's
    # packed tables' bytes per expert, and a small stride
    (16, 8, 32, 64, ["distinct", "odd"], 524288),
    (5, 3, 8, 64, ["odd", "same"], 4096),
]


def pmax(rows, k, experts):
    slots = rows * k
    odd = min(experts, slots)
    if (odd - slots) % 2:
        odd -= 1
    return (slots + odd) // 2


def module(rows, k, experts, hidden, wstride=0):
    n = 1 + 3 * pmax(rows, k, experts) + rows * k + (pmax(rows, k, experts) if wstride else 0)
    ws = f", {wstride}" if wstride else ""
    return f"""
func.func @main(%x: tensor<{rows}x{hidden}xf32>, %w: tensor<{hidden}x{experts}xf32>)
    -> (tensor<{rows}x{k}xf32>, tensor<{rows}x{k}xi64>, tensor<{n}xi32>) {{
  %zero = arith.constant 0.0 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %imax = arith.constant 2147483647 : i32
  %se = tensor.empty() : tensor<{rows}x{experts}xf32>
  %sf = linalg.fill ins(%zero : f32) outs(%se : tensor<{rows}x{experts}xf32>) -> tensor<{rows}x{experts}xf32>
  %scores = linalg.matmul ins(%x, %w : tensor<{rows}x{hidden}xf32>, tensor<{hidden}x{experts}xf32>)
      outs(%sf : tensor<{rows}x{experts}xf32>) -> tensor<{rows}x{experts}xf32>
  %ve = tensor.empty() : tensor<{rows}x{k}xf32>
  %ie = tensor.empty() : tensor<{rows}x{k}xi32>
  %vf = linalg.fill ins(%ninf : f32) outs(%ve : tensor<{rows}x{k}xf32>) -> tensor<{rows}x{k}xf32>
  %if = linalg.fill ins(%imax : i32) outs(%ie : tensor<{rows}x{k}xi32>) -> tensor<{rows}x{k}xi32>
  %t:2 = iree_linalg_ext.topk dimension(1) ins(%scores : tensor<{rows}x{experts}xf32>)
      outs(%vf, %if : tensor<{rows}x{k}xf32>, tensor<{rows}x{k}xi32>) {{
  ^bb0(%a: f32, %b: f32):
    %gt = arith.cmpf ogt, %a, %b : f32
    iree_linalg_ext.yield %gt : i1
  }} -> tensor<{rows}x{k}xf32>, tensor<{rows}x{k}xi32>
  %ids = arith.extsi %t#1 : tensor<{rows}x{k}xi32> to tensor<{rows}x{k}xi64>
  %te = tensor.empty() : tensor<{n}xi32>
  %table = linalg.generic {{indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>],
                           iterator_types = ["parallel", "reduction", "reduction"]}}
      ins(%t#1 : tensor<{rows}x{k}xi32>) outs(%te : tensor<{n}xi32>)
      attrs = {{sa.moe.group = array<i64: {rows}, {k}, {experts}, {pmax(rows, k, experts)}{ws}>}} {{
  ^bb0(%in: i32, %o: i32):
    linalg.yield %in : i32
  }} -> tensor<{n}xi32>
  return %t#0, %ids, %table : tensor<{rows}x{k}xf32>, tensor<{rows}x{k}xi64>, tensor<{n}xi32>
}}
"""


def run(cmd, log):
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        print(open(log).read()[-3000:])
        raise SystemExit(f"failed: {' '.join(cmd[:3])} ... (log {log})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(REPO, "build", "moe", "group_test"))
    ap.add_argument("--d", type=int, default=16)
    args = ap.parse_args()
    build = os.environ.get("IREE_BUILD")
    py = os.environ.get("SA_PY", sys.executable)
    if not build:
        raise SystemExit("source compiler/env.sh first")
    fails = 0
    for rows, k, experts, hidden, patterns, *ws in CASES:
        wstride = ws[0] if ws else 0
        d = os.path.join(args.out, f"m{rows}_k{k}_e{experts}" + (f"_w{wstride}" if wstride else ""))
        for sub in ("sa_sources", "sa_binaries", "rv_ll", "rv"):      # (this script's own outputs)
            shutil.rmtree(os.path.join(d, sub), ignore_errors=True)
            os.makedirs(os.path.join(d, sub))
        src = os.path.join(d, "group.mlir")
        with open(src, "w") as f:
            f.write(module(rows, k, experts, hidden, wstride))
        run([os.path.join(build, "tools", "iree-compile"), src, "--iree-hal-target-device=sa",
             f"--iree-sa-d={args.d}", "--iree-sa-form-moe", "--iree-sa-codegen-report",
             "--iree-sa-host-fallback", "--iree-hal-link-executables=false",
             f"--iree-sa-emit-riscv={d}/rv_ll", f"--iree-hal-dump-executable-sources-to={d}/sa_sources",
             f"--iree-hal-dump-executable-binaries-to={d}/sa_binaries", "-o", os.path.join(d, "group.vmfb")],
            os.path.join(d, "compile.log"))
        run([py, os.path.join(HERE, "rv_image.py"), f"{d}/rv_ll", "--out", f"{d}/rv"], os.path.join(d, "rv.log"))
        # the Top-k's dispatch: the source with the iree_linalg_ext.topk
        nums = []
        for f in sorted(os.listdir(f"{d}/sa_sources")):
            if "iree_linalg_ext.topk" in open(os.path.join(d, "sa_sources", f)).read():
                nums.append(re.findall(r"_(\d+)\.mlir$", f)[0])
        if len(nums) != 1:
            print(f"M={rows} k={k} E={experts}: {len(nums)} Top-k dispatches")
            fails += 1
            continue
        src_text = open(os.path.join(d, "sa_sources", [f for f in os.listdir(f"{d}/sa_sources")
                                                       if f.endswith(f"_{nums[0]}.mlir")][0])).read()
        if "sa.moe.group" not in src_text:
            print(f"M={rows} k={k} E={experts}: the grouping is not in the Top-k's dispatch")
            fails += 1
            continue
        for pat in patterns:
            r = subprocess.run([py, os.path.join(HERE, "dispatch_check.py"), f"{d}/sa_sources", f"{d}/sa_binaries",
                                "--rv", f"{d}/rv", "--scores", pat, "--t", "16", nums[0]],
                               capture_output=True, text=True)
            line = (r.stdout.strip().splitlines() or ["?"])[0]
            ok = r.returncode == 0
            fails += not ok
            print(f"M={rows:2d} k={k} E={experts} P_max={pmax(rows, k, experts):3d} w={wstride:<6d} {pat:8s} "
                  f"{'PASS' if ok else 'FAIL'}  {line if not ok else ''}")
    print("PASS" if not fails else f"FAIL ({fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
