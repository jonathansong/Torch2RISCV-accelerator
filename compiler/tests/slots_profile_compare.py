#!/usr/bin/env python3
"""Model against board for two-slot steps (docs/multirow_gemv_design.md §4.6):
the simulator's command trace of test_llm_slots.py S7 (--profile N --trace,
SA_PROFILE=1) through perf_model.py, against the board's SA_PROFILE_PERF csv
of the same S7 run (sections "main", "decode2"), per kind of export.

    SA_PROFILE=1 test_llm_slots.py --bundle B --only-profile --profile 2 --trace T     # the simulator
    board_profile.sh (pass 2)                                                          # the board csv
    slots_profile_compare.py --trace T --board CSV --steps 2 --main-lists 548 --decode2-lists 728 \\
        --cal build/perfmodel/qwen3g_cal.json --ports 8

The trace's last decode2-lists x steps lists are the decode2 phase; the main
phase is the last run of main-lists x steps lists named main$ before it.
Board counters: c18 LD busy, c24 VE busy (perf_model.compare).
"""
import argparse
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import perf_model as PM  # noqa: E402
from z1_profile import sections  # noqa: E402


def kind(name):
    return re.sub(r"\d+", "N", re.sub(r"^\w+\$async_dispatch_\d+_", "", name))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", required=True)
    ap.add_argument("--board", required=True, help="SA_PROFILE_PERF csv: section 0 main, 1 decode2")
    ap.add_argument("--steps", type=int, default=2, help="S7's --profile N")
    ap.add_argument("--main-lists", type=int, required=True, help="dispatches per main step")
    ap.add_argument("--decode2-lists", type=int, required=True, help="dispatches per decode2 step")
    ap.add_argument("--cal", required=True, help="VE / front-end calibration json (perf_model --save-cal)")
    ap.add_argument("--ports", type=float, default=8.0, help="GEMV weight bandwidth in 16-byte beats per cycle")
    ap.add_argument("--list-ovh", type=float, default=400.0, help="cycles per list (one per dispatch here)")
    args = ap.parse_args()
    cal = json.load(open(args.cal))
    arch = PM.Arch(ve_a=tuple(cal["ve_a"]), ve_b=tuple(cal["ve_b"]), f_desc=cal["f_desc"], list_ovh=args.list_ovh,
                   gemv_ports=args.ports)
    lists = PM.decode_trace(args.trace, arch)
    n = args.steps
    n1, n2 = args.main_lists * n, args.decode2_lists * n
    dec2 = lists[-n2:]
    k = len(lists) - n2
    while k >= n1 and not all(x[0].startswith("main$") for x in lists[k - n1:k]):
        k -= 1
    main_ = lists[k - n1:k]
    secs = sections(args.board)
    totals = {}
    for label, seg, si in (("main", main_, 0), ("decode2", dec2, 1)):
        per, rows = secs[si]
        b = {r["export"]: r for r in rows}
        mod = collections.defaultdict(lambda: [0, 0, 0, 0])      # cycles, LD busy, VE busy, calls
        for name, cmds in seg:
            cy, busy = PM.run_list(arch, cmds, gemv=any(c.gemv for c in cmds))
            m = mod[name]
            m[0] += cy
            m[1] += busy[0]
            m[2] += busy[3]
            m[3] += 1
        agg = collections.defaultdict(lambda: [0.0] * 7)
        for name, (cy, ld, ve, c) in mod.items():
            a = agg[kind(name)]
            a[0] += cy / n
            a[1] += ld / n
            a[2] += ve / n
            a[3] += c / n
            bb = b.get(name)
            if bb:
                a[4] += bb["cycles"] / per
                a[5] += bb["c18"] / per
                a[6] += bb["c24"] / per
        tm, tb = sum(a[0] for a in agg.values()), sum(a[4] for a in agg.values())
        totals[label] = (tm, tb)
        print(f"== {label}: model {tm / 1e6:.3f}M, board {tb / 1e6:.3f}M ({100 * (tm / tb - 1):+.1f}%) per step")
        print(f"   {'model':>8s} {'board':>8s} {'b-m':>8s}  {'LD m/b':>15s}  {'VE m/b':>15s} calls  kind")
        for kk, a in sorted(agg.items(), key=lambda kv: -kv[1][4]):
            print(f"   {a[0] / 1e3:7.0f}k {a[4] / 1e3:7.0f}k {(a[4] - a[0]) / 1e3:+7.0f}k  "
                  f"{a[1] / 1e3:6.0f}k/{a[5] / 1e3:<6.0f}k  {a[2] / 1e3:6.0f}k/{a[6] / 1e3:<6.0f}k {a[3]:5.0f}  {kk}")
    (m1, b1), (m2, b2) = totals["main"], totals["decode2"]
    print(f"decode2 / main: model {m2 / m1:.3f}, board {b2 / b1:.3f}")


if __name__ == "__main__":
    main()
