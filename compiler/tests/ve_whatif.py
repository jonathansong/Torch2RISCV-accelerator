#!/usr/bin/env python3
"""VE what-ifs on a two-slot S7 trace (docs/ve_pipeline_design.md §2, §5):
how VE commands depend on each other, and the model's step with
  pipe        (1: any commands; stream only: a stream-mode command after a stream-mode one)
              the VE takes the next command once the previous one's reads are
              issued, unless their address ranges conflict (perf_model ve_pipe)
  interleave  runs of VE commands made of two independent halves (the two rows'
              chains) issued alternately (a stand-in for the compiler's interleaving)
  amem        A taken from a broadcast scalar in local memory: a MUL by such a
              scalar folds into the command that produced its operand
              (identity affine, no FUNC / REDUCE, its result read by nothing else)

    SA_PROFILE=1 test_llm_slots.py --bundle B --only-profile --profile 2 --trace T     # the simulator
    ve_whatif.py --trace T --main-lists 548 --decode2-lists 728 --cal build/perfmodel/qwen3g_cal.json
"""
import argparse
import collections
import copy
import dataclasses
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import perf_model as PM  # noqa: E402

ONE, NEG0 = 0x3F800000, 0x80000000
LIN, MOD, DIV, IMM = 0, 1, 2, 3
VOP_MUL, VOP_COPY, VOP_TRANSPOSE = 2, 5, 6


def field(x, lo, n):
    return (int(x) >> lo) & ((1 << n) - 1)


class Ve:
    """the fields of a VE descriptor (SahwSerialize.cpp) that the folds need"""

    def __init__(self, r):
        w = [0] + [int(x) for x in r[3:10]]
        self.src1, self.src2, self.dst = field(w[1], 0, 32), field(w[1], 32, 32), field(w[2], 0, 32)
        self.groups = field(w[2], 32, 32)
        ob = field(w[3], 0, 8)
        self.op, self.relu = ob & 7, (ob >> 4) & 1
        types = field(w[3], 8, 6)
        self.ot = (types >> 2) & 3
        self.period = field(w[3], 16, 16)
        fl = field(w[3], 53, 11)
        self.fp, self.func, self.m1, self.m2, self.red = fl & 1, (fl >> 1) & 7, (fl >> 4) & 3, (fl >> 6) & 3, (fl >> 8) & 3
        self.A, self.B = field(w[6], 0, 32), field(w[6], 32, 32)
        self.valid, self.p1 = field(w[7], 16, 16), field(w[7], 32, 16)
        self.ident = self.A == ONE and self.B == NEG0

    def reads(self, addr):
        return self.src1 == addr or (self.op != VOP_COPY and self.m2 != IMM and self.src2 == addr)


def phases(trace, n, main_lists, dec2_lists):
    raw = np.fromfile(trace, np.uint64).reshape(-1, 10)
    lists, k = [], 0
    for run, nrow, name in (l.split() for l in open(trace + ".idx")):
        lists.append((name, raw[k:k + int(nrow)]))
        k += int(nrow)
    n1, n2 = main_lists * n, dec2_lists * n
    j = len(lists) - n2
    while j >= n1 and not all(x[0].startswith("main$") for x in lists[j - n1:j]):
        j -= 1
    return {"main": lists[j - n1:j], "decode2": lists[-n2:]}


def kind(name):
    if "xD_" in name:
        return "attention"
    if "matvec" in name or re.search(r"matmul_like_\dx\d+x16x", name):
        return "linear/ffn"
    return "other"


def amem_fold(arch, rows):
    """-> (commands with the MULs by a broadcast scalar folded, folds)"""
    cmds = [PM.decode(arch, r) for r in rows]
    vs = [Ve(r) if c.op == PM.OP_VE else None for r, c in zip(rows, cmds)]
    drop = set()
    for j, b in enumerate(vs):
        if (b is None or not b.fp or b.op != VOP_MUL or b.m2 != DIV or b.period != 0xFFFF or b.A != ONE
                or b.m1 != LIN):
            continue
        i = next((i for i in range(j - 1, -1, -1) if vs[i] is not None and vs[i].dst == b.src1), None)
        if i is None:
            continue
        a = vs[i]
        if (not a.fp or a.func or a.red or a.relu or a.valid or not a.ident or a.op == VOP_TRANSPOSE
                or a.groups != b.groups or a.ot != 3):
            continue
        other = False
        for k in list(range(i + 1, j)) + list(range(j + 1, len(vs))):
            c = vs[k]
            if c is None:
                continue
            if c.reads(a.dst):
                other = True
                break
            if k > j and c.dst == a.dst:
                break
        if other:
            continue
        ca = copy.copy(cmds[i])                       # a, with b's scalar read and b's destination
        ca.rng = ([x for x in ca.rng if not x[3]] + [x for x in cmds[j].rng if x[3]] +
                  [x for x in cmds[j].rng if not x[3] and x[1] != (b.src1 & 0xFFFF)])
        ca.r |= cmds[j].r
        ca.w = cmds[j].w
        cmds[i] = ca
        drop.add(j)
    return [c for k, c in enumerate(cmds) if k not in drop], len(drop)


def interleave(cmds):
    """runs of VE commands of two mutually independent halves, issued alternately"""
    out, run, hits = [], [], 0

    def flush():
        nonlocal hits
        h = len(run) // 2
        if len(run) >= 4 and len(run) % 2 == 0 and not any(PM.conflict(a, b) for a in run[:h] for b in run[h:]):
            for a, b in zip(run[:h], run[h:]):
                out.extend((a, b))
            hits += 1
        else:
            out.extend(run)
        run.clear()

    for c in cmds:
        if c.op == PM.OP_VE:
            run.append(c)
        else:
            flush()
            out.append(c)
    flush()
    return out, hits


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", required=True)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--main-lists", type=int, required=True)
    ap.add_argument("--decode2-lists", type=int, required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--ports", type=float, default=8.0)
    ap.add_argument("--list-ovh", type=float, default=400.0)
    args = ap.parse_args()
    cal = json.load(open(args.cal))
    arch = PM.Arch(ve_a=tuple(cal["ve_a"]), ve_b=tuple(cal["ve_b"]), f_desc=cal["f_desc"], list_ovh=args.list_ovh,
                   gemv_ports=args.ports)
    pipe = dataclasses.replace(arch, ve_pipe=1)
    pipe_s = dataclasses.replace(arch, ve_pipe=2)
    n = args.steps
    for label, lists in phases(args.trace, n, args.main_lists, args.decode2_lists).items():
        dep = collections.Counter()
        fixed = collections.Counter()
        t = collections.Counter()
        folds = 0
        for name, rows in lists:
            cmds = [PM.decode(arch, r) for r in rows]
            g = any(c.gemv for c in cmds)
            prev = None
            for c in cmds:
                if c.op != PM.OP_VE:
                    continue
                key = (kind(name), "first" if prev is None else "dependent" if PM.conflict(prev, c) else "independent")
                dep[key] += 1
                fixed[key] += arch.ve_b[c.kind]
                prev = c
            folded, nf = amem_fold(arch, rows)
            folds += nf
            t["now"] += PM.run_list(arch, cmds, gemv=g)[0]
            t["pipe"] += PM.run_list(pipe, cmds, gemv=g)[0]
            t["pipe, stream only"] += PM.run_list(pipe_s, cmds, gemv=g)[0]
            t["pipe + interleave"] += PM.run_list(pipe, interleave(cmds)[0], gemv=g)[0]
            t["amem"] += PM.run_list(arch, folded, gemv=g)[0]
            t["pipe + amem"] += PM.run_list(pipe, folded, gemv=g)[0]
            t["pipe (stream) + interleave + amem"] += PM.run_list(pipe_s, interleave(folded)[0], gemv=g)[0]
        print(f"== {label}, per step")
        print("   VE commands against the previous VE command of the list (count, fixed cost b):")
        for key in sorted(dep):
            print(f"     {key[0]:11s} {key[1]:12s} {dep[key] / n:7.0f}  {fixed[key] / n / 1e3:6.0f}k")
        print(f"   MULs by a broadcast scalar folded (amem): {folds / n:.0f}")
        for k, v in t.items():
            print(f"   {k:34s} {v / n / 1e6:.3f}M ({100 * (v / t['now'] - 1):+.1f}%)")


if __name__ == "__main__":
    main()
