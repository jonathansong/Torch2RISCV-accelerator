#!/usr/bin/env python3
"""Estimate a decode step with MR rows from the board's MR = 2 profile
(docs/multirow_gemv_design.md §4.11).

Input: a `board_profile.sh` counter CSV (`profile_perf_*.csv`) with a `main`
(one sequence) and a `decode2` (two rows, MR = 2) section, and the wall times
per step of the two from the profile log (lists).

Per decode2 export:
- a two-row Linear GEMV export (`matmul_like_2xNx16xK_i8...`): LD busy L stays
  (the weights stream once; the x loads are small), the VE work per row scales
  (V_MR = V2 MR / 2); the time neither hides, c2 - max(L, V2), scales by 1
  (optimistic) or MR / 2 (conservative);
- another two-row export (norms, element-wise): per-row work, x (1 + MR/2) / 2
  (optimistic) or MR / 2 (conservative);
- a one-row export (each row's attention, embedding): x MR / 2.
The host time outside the device grows by its per-row increment from main to
decode2.

  mr_extrapolate.py profile_perf.csv --wall-main 120.82 --wall-decode2 139.98 [--mr 4]
"""
import argparse
import re

CLOCK_MHZ = 100.0


def load(path):
    secs, sec = {}, None
    for line in open(path):
        if line.startswith("# section"):
            sec = line.split()[3]
            secs[sec] = {}
            continue
        if line.startswith("#"):
            continue
        r = line.strip().split(",")
        if r[0] == "export" or len(r) < 30:
            continue
        v = [float(x) for x in r[1:]]
        steps = 2.0   # board_profile.sh pass 2: two steps
        # columns: calls, cycles, host_ns, c0..c31; c18 LD busy, c24 VE active
        secs[sec][r[0]] = dict(cyc=v[1] / steps, ld=v[3 + 18] / steps, ve=v[3 + 24] / steps)
    return secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--wall-main", type=float, required=True, help="ms per step, one sequence (lists)")
    ap.add_argument("--wall-decode2", type=float, required=True, help="ms per step, decode2 (lists)")
    ap.add_argument("--mr", type=int, default=4)
    a = ap.parse_args()
    s = load(a.csv)
    d, m = s["decode2"], s["main"]
    f = a.mr / 2.0
    opt = cons = 0.0
    parts = dict(linear=0.0, other=0.0, row=0.0)
    for name, x in d.items():
        two = re.search(r"_2x\d", name) is not None
        if two and re.search(r"matmul_like_2x\d+x16x\d+_i8", name):
            L, V, c = x["ld"], x["ve"], x["cyc"]
            exposed = max(c - max(L, V), 0.0)
            opt += max(L, f * V) + exposed
            cons += max(L, f * V) + f * exposed
            parts["linear"] += c
        elif two:
            opt += (1 + f) / 2 * x["cyc"]
            cons += f * x["cyc"]
            parts["other"] += x["cyc"]
        else:
            opt += f * x["cyc"]
            cons += f * x["cyc"]
            parts["row"] += x["cyc"]
    c1 = sum(x["cyc"] for x in m.values())
    c2 = sum(x["cyc"] for x in d.values())
    per_ms = CLOCK_MHZ * 1e3
    r1, r2 = a.wall_main - c1 / per_ms, a.wall_decode2 - c2 / per_ms
    r = r2 + (a.mr - 2) * (r2 - r1)
    print(f"main {c1 / 1e3:.0f}k cycles, host rest {r1:.1f} ms; decode2 {c2 / 1e3:.0f}k cycles, host rest {r2:.1f} ms")
    print("decode2: two-row Linear {linear:.0f}k, other two-row {other:.0f}k, one-row {row:.0f}k cycles".format(
        **{k: v / 1e3 for k, v in parts.items()}))
    print(f"decode2: {2 * a.wall_main / a.wall_decode2:.2f}x one sequence's tokens/s")
    for label, c in (("optimistic", opt), ("conservative", cons)):
        w = c / per_ms + r
        print(f"MR = {a.mr} {label}: device {c / 1e3:.0f}k cycles, wall {w:.1f} ms (host rest {r:.1f}), "
              f"{a.mr * a.wall_main / w:.2f}x one sequence's tokens/s")


if __name__ == "__main__":
    main()
