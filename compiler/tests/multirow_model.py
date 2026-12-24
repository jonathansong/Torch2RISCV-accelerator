#!/usr/bin/env python3
"""G0 of the multi-row GEMV plan: where a decode step's time goes on the stage 4
overlay, and what two sequences per step would cost with the GEMV unit shared
by both rows (MR = 2), against two steps one after the other.

Input: a functional-simulator trace of a real model (compiler/scripts/perf_trace.sh,
2 prefill chunks + 2 decode steps) and the board's device cycles per decode step
(board_run.py profile --batch), used to fit the one free parameter: the GEMV unit's
effective weight bandwidth (bwtest: about 104 of 128 B / cycle). VE and front-end
costs come from an earlier calibration (--cal).

    $SA_PY compiler/tests/multirow_model.py --trace build/perfmodel/g0/qwen3_v314.trace \\
        --board-cycles 7562100 --arm-ms 4.82 --cal build/perfmodel/qwen3g_cal.json

Model of B = 2 with MR = 2 (an estimate, not the compiler's schedule):
  - a Linear GEMV (an export matvec_like_*, weights from the parameters) is one
    command for both rows: the weight stream once, the x load and the writeback twice;
  - every other command of a Linear export (activation LD, quantize VE, ST) runs
    once per sequence (a copy right after it, same banks: no overlap assumed);
  - every other export (attention, norms, elementwise) runs once per sequence.
ARM time per step: either once per step (submission of one list) or once per sequence.
"""
import argparse
import collections
import dataclasses
import json
import re

import perf_model as pm

LINEAR = re.compile(r"matvec_like_")


def short(name):
    return re.sub(r"^\w+\$async_dispatch_\d+_", "", name)


def run(arch, cmds, shared=None):
    """cycles of one list; shared: ids of GEMV commands that serve two rows"""
    if not shared:
        return pm.run_list(arch, cmds)[0]
    cost0, xload0 = pm.cost, pm.xload

    def cost(a, c, gemv=False):
        y = cost0(a, c, gemv)
        if id(c) in shared:
            y += 2 * c.steps                           # the second row's writeback
        return y

    def xload(c, xtag, d):
        y = xload0(c, xtag, d)
        return 2 * y if id(c) in shared else y          # both rows' x (same residency rule)

    pm.cost, pm.xload = cost, xload
    try:
        return pm.run_list(arch, cmds)[0]
    finally:
        pm.cost, pm.xload = cost0, xload0


def step_b2(arch, seg):
    """cycles of one step with two sequences, MR = 2"""
    tot = 0.0
    for name, cmds in seg:
        if not LINEAR.search(name):
            tot += 2 * run(arch, cmds)
            continue
        out, shared = [], set()
        for c in cmds:
            out.append(c)
            if c.op == pm.OP_LD and c.gemv:
                shared.add(id(c))
            elif c.op != pm.OP_FENCE:
                out.append(c)                          # the second sequence's copy
        tot += run(arch, out, shared)
    return tot


def breakdown(arch, seg):
    """per export kind: calls, cycles, GEMV weight bytes; and the cycles with the weight stream free"""
    rows = collections.defaultdict(lambda: [0, 0.0, 0, 0.0])
    free = dataclasses.replace(arch, gemv_wscale=0.0)
    for name, cmds in seg:
        r = rows[short(name)]
        r[0] += 1
        r[1] += run(arch, cmds)
        r[2] += sum(c.bytes for c in cmds if c.gemv)
        r[3] += run(free, cmds)
    return rows


def census(seg):
    """Linear GEMV commands: (K, strips) -> count, and whether M = 2 fits the x buffer (2 K / 16 <= 510 words)"""
    n = collections.Counter()
    for name, cmds in seg:
        if LINEAR.search(name):
            for c in cmds:
                if c.op == pm.OP_LD and c.gemv:
                    n[(c.k, c.steps)] += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", required=True)
    ap.add_argument("--board-cycles", type=float, help="device cycles per decode step on the board (needed to fit --ports)")
    ap.add_argument("--arm-ms", type=float, default=0.0, help="host time per step outside the device (board log)")
    ap.add_argument("--cal", required=True, help="VE / front-end calibration json (perf_model --save-cal)")
    ap.add_argument("--ports", type=float, help="GEMV weight bandwidth in 16-byte beats per cycle (default: fitted)")
    ap.add_argument("--perf", help="the board's perf.csv of profile --batch (engine busy check)")
    ap.add_argument("--json", help="write the numbers here")
    args = ap.parse_args()

    cal = json.load(open(args.cal))
    arch = pm.Arch(ve_a=tuple(cal["ve_a"]), ve_b=tuple(cal["ve_b"]), f_desc=cal["f_desc"], list_ovh=cal["list_ovh"])
    segs = pm.segments(pm.decode_trace(args.trace, arch))
    steps = [s for s in segs if s[0][0].startswith("main$")]
    seg = steps[-1]                                    # the last decode step

    def total(a):
        return sum(run(a, cmds) for _, cmds in seg)

    if args.ports:
        ports = args.ports
    else:                                              # bisection: model = board
        lo, hi = 2.0, 8.0
        for _ in range(30):
            mid = (lo + hi) / 2
            if total(dataclasses.replace(arch, gemv_ports=mid)) > args.board_cycles:
                lo = mid
            else:
                hi = mid
        ports = (lo + hi) / 2
    arch = dataclasses.replace(arch, gemv_ports=ports)
    t1 = total(arch)
    print(f"GEMV weight bandwidth {16 * ports:.1f} B / cycle ({'given' if args.ports else 'fitted to the board'});"
          f" model {t1 / 1e6:.3f}M cycles per step" + (f", board {args.board_cycles / 1e6:.3f}M"
          f" ({100 * (t1 / args.board_cycles - 1):+.1f}%)" if args.board_cycles else ""))
    if args.perf:                                      # engine busy against the board's counters (decode section)
        per_step, rows = pm.sections(args.perf)[1]
        b = rows[0]
        busy = [0.0] * 4
        for _, cmds in seg:
            for i, v in enumerate(pm.run_list(arch, cmds)[1]):
                busy[i] += v
        ld_bytes = sum(c.bytes for _, cmds in seg for c in cmds if c.op == pm.OP_LD)
        print("engine busy per step, model / board: " + ", ".join(
            f"{k} {m / 1e6:.3f}M / {b[c] / per_step / 1e6:.3f}M" for k, m, c in
            zip(("LD", "ST", "EX", "VE"), busy, ("c18", "c21", "c14", "c24"))) +
            f"; LD bytes {ld_bytes / 1e6:.1f} / {8 * b['c19'] / per_step / 1e6:.1f} MB")

    rows = breakdown(arch, seg)
    lin = [k for k in rows if LINEAR.search(k)]
    print(f"\n{'export':46s} {'calls':>5s} {'Mcycles':>8s} {'%':>5s} {'GEMV MB':>8s} {'stream-bound %':>14s}")
    for k, (n, cy, wb, fr) in sorted(rows.items(), key=lambda x: -x[1][1])[:14]:
        print(f"{k[:46]:46s} {n:5d} {cy / 1e6:8.3f} {100 * cy / t1:5.1f} {wb / 1e6:8.1f} {100 * (cy - fr) / max(cy, 1):13.0f}%")
    lin_cy = sum(rows[k][1] for k in lin)
    lin_wb = sum(rows[k][2] for k in lin)
    lin_stream = sum(rows[k][1] - rows[k][3] for k in lin)
    att_wb = sum(r[2] for k, r in rows.items() if not LINEAR.search(k))
    print(f"\nLinear exports: {100 * lin_cy / t1:.1f}% of the step, {lin_wb / 1e6:.1f} MB of weights;"
          f" time that goes away if the weight stream were free: {lin_stream / 1e6:.3f}M cycles"
          f" ({100 * lin_stream / t1:.1f}% of the step)")
    print(f"other GEMV bytes (attention: K / V from the cache): {att_wb / 1e6:.2f} MB per step")

    t2 = sum(step_b2(arch, [x]) for x in seg)
    arm = args.arm_ms * arch.mhz * 1e3                  # in cycles
    print(f"\nB = 2, MR = 2: {t2 / 1e6:.3f}M device cycles per step (two tokens) against {2 * t1 / 1e6:.3f}M serial")
    res = {}
    print(f"\n{'configuration':44s} {'ms / step':>9s} {'tok/s total':>11s} {'per seq':>8s} {'x total':>8s}")
    base = (t1 + arm) / arch.mhz / 1e3
    for label, ms, b in [("B1", base, 1),
                         ("B2 serial (two steps)", 2 * base, 2),
                         ("B2 shared, ARM once per sequence", (t2 + 2 * arm) / arch.mhz / 1e3, 2),
                         ("B2 shared, ARM once per step", (t2 + arm) / arch.mhz / 1e3, 2)]:
        res[label] = ms
        print(f"{label:44s} {ms:9.2f} {1000 * b / ms:11.2f} {1000 / ms:8.2f} {b * base / ms:7.2f}x")
    print("\nLinear GEMV shapes (K, strips per command) -> commands per step; M = 2 x words 2K/16 (<= 510 fits):")
    for (k, s), n in sorted(census(seg).items()):
        print(f"  K {k:5d}  strips {s}  x{n:5d}   M2 x words {2 * k // 16:4d} {'ok' if 2 * k // 16 <= 510 else 'split'}")
    if args.json:
        json.dump(dict(ports=ports, model=t1, board=args.board_cycles, linear=lin_cy, linear_stream=lin_stream,
                       linear_bytes=lin_wb, attn_bytes=att_wb, b2=t2, arm_cycles=arm, ms=res), open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
