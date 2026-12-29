#!/usr/bin/env python3
"""Decode attention at long context (docs/long_context_attention.md): where a
step's time goes as T grows, and what-ifs, by the command-level model.

The commands are the real ones: the fused decode attention dispatch of each
v3.1 compile (build/release_v3.1/compile/<m>c) run on the functional simulator
at T by dispatch_check.py (so also checked against the oracle) with the executed
commands captured (SA_DC_TRACE). Each list is timed by perf_model.run_list with
the stage 4 calibration (build/perfmodel/qwen3g_cal.json, 128 B / cycle GEMV).

    attn_longctx.py capture       the traces into build/attn_lc/traces (~3 min)
    attn_longctx.py report        model against the board's sweep, the cost per
                                  token by command class, the what-ifs
    attn_longctx.py packed        the implemented packed K cache (SA_K_PACKED=1, §6):
                                  its 2-layer compiles build/kp/<m>_l2_t2048 (compile_sa.sh at
                                  the board's configuration) captured the same way (the
                                  attention, the group write's transpose and store), timed
                                  against v3.1's traces at 8 and 4 GEMV ports

What-ifs (on the same commands, edited):
  no transpose   the K cache already in the array's B form: each block's LD writes
                 SPAD_B, its transpose is dropped
  no copies      the EX writes each query row's scores in place: the integer
                 copies out of its D-row result are dropped
  fast exp       the VE's fp function class (exp) at 8 instead of ~30 cycles a group
  H2             out-of-order issue (perf_model.run_list_ooo)
  K on the GEMV  q . K^T on the GEMV unit (as p . V already is): per KV head and
                 block, ceil(G / MR) GEMV commands of up to 8 strips (16 keys a
                 strip, k = head_dim) replace LD + transpose + EX + copies, the K
                 cache packed [T / 16][head_dim][16]; plus the K row's write into
                 that layout per step (read-modify-write of one group per KV head)
"""
import argparse
import copy
import dataclasses
import json
import math
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import perf_model as PM  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(REPO, "build", "attn_lc", "traces")
TS = (64, 256, 512, 1024, 2048)
# compile dir, decode attention dispatch, layers, Hq, Hk, head_dim; board decode wall ms per step at T = 64 / 2048
# (docs/results_v3.1.md §5, longctx --sweep)
MODELS = {
    "smollm2": ("smollm2c", 13, 30, 9, 3, 64, 28.2, 80.7),
    "qwen3": ("qwen3c", 14, 28, 16, 8, 128, 80.8, 239.4),
    "llama": ("llamac", 13, 16, 32, 8, 64, 120.5, 206.4),
}


def capture(args):
    os.makedirs(OUT, exist_ok=True)
    for m, (cdir, num, *_rest) in MODELS.items():
        c = os.path.join(REPO, "build", "release_v3.1", "compile", cdir)
        src = os.path.join(c, "sa_sources", f"module_main$async_dispatch_{num}.mlir")
        with tempfile.TemporaryDirectory() as tmp:
            os.symlink(src, os.path.join(tmp, os.path.basename(src)))     # (main's dispatch only, not prefill's)
            for t in TS:
                tp = os.path.join(OUT, f"{m}_T{t}.trace")
                r = subprocess.run([sys.executable, os.path.join(HERE, "dispatch_check.py"), tmp,
                                    os.path.join(c, "bins"), "--t", str(t)],
                                   env=dict(os.environ, SA_DC_TRACE=tp), capture_output=True, text=True)
                print(f"{m} T={t}: {r.stdout.strip().splitlines()[-1]}")
                if r.returncode:
                    sys.exit(r.stdout + r.stderr)


def arch_of(cal):
    c = json.load(open(cal))
    return PM.Arch(ve_a=tuple(c["ve_a"]), ve_b=tuple(c["ve_b"]), f_desc=c["f_desc"], list_ovh=0, gemv_ports=8)


def overlaps(a, b):
    return a[0] == b[0] and a[1] <= b[2] and b[1] <= a[2]


def blocks(cmds):
    """The T loop's blocks: (LD, transpose, EX, [copies]) with the transpose reading what the
    LD wrote into SPAD_B, the EX the next one, the copies the integer VEs reading its result
    before the EX after it (a software-pipelined loop puts the next transpose in between)."""
    out, last_ld = [], None
    exs = [i for i, c in enumerate(cmds) if c.op == PM.OP_EX]
    for i, c in enumerate(cmds):
        if c.op == PM.OP_LD and not c.gemv:
            last_ld = i
        elif c.op == PM.OP_VE and c.kind == 1 and last_ld is not None:
            dst = [r for r in c.rng if r[3]]
            src = [r for r in c.rng if not r[3]]
            if dst and dst[0][0] == PM.MEM_SPAD_B and any(overlaps(s, cmds[last_ld].rng[0]) for s in src):
                ex = next((j for j in exs if j > i), None)
                if ex is None:
                    continue
                nxt = next((j for j in exs if j > ex), len(cmds))
                er = [r for r in cmds[ex].rng if r[3]][0]
                cps = [j for j in range(ex + 1, nxt) if cmds[j].op == PM.OP_VE and cmds[j].kind == 0
                       and any(overlaps(s, er) for s in cmds[j].rng if not s[3])]
                out.append((last_ld, i, ex, cps))
    return out


def edit(cmds, arch, no_transpose=False, no_copies=False, k_gemv=None):
    """The what-if lists (module docstring). k_gemv = (G, head_dim, MR)."""
    cmds = [copy.copy(c) for c in cmds]
    drop, insert = set(), {}
    proto = next(c for c in cmds if c.gemv)
    for ld, tr, ex, cps in blocks(cmds):
        if k_gemv:
            g, hd, mr = k_gemv
            drop |= {ld, tr, ex, *cps}
            strips = cmds[ld].bytes // (hd * 16)
            a = [r for r in cmds[ex].rng if r[0] == PM.MEM_SPAD_A][0]
            dsts = [r for j in cps for r in cmds[j].rng if r[3]] or [r for r in cmds[ex].rng if r[3]]
            new = []
            for p in range(math.ceil(g / mr)):
                d0 = dsts[min(p * mr, len(dsts) - 1)]
                for s0 in range(0, strips, 8):
                    s = min(8, strips - s0)
                    c = copy.copy(proto)
                    c.m, c.k, c.xw = min(mr, g - p * mr), hd // 16, a[1]
                    c.bytes = s * hd * 16
                    c.beats, c.bursts, c.steps = c.bytes // 16, c.bytes // 256 + 1, c.m * s
                    c.rng = [(PM.MEM_SPAD_A, a[1], a[2], False), (PM.MEM_ACC, d0[1], d0[2], True)]
                    c.r = PM.banks(arch, PM.MEM_SPAD_A, a[1], a[2])
                    c.w = PM.banks(arch, PM.MEM_ACC, d0[1], d0[2])
                    new.append(c)
            insert[ld] = new
            continue
        if no_transpose:
            dst = [r for r in cmds[tr].rng if r[3]][0]
            cmds[ld].rng = [(dst[0], dst[1], dst[2], True)]
            cmds[ld].w = cmds[tr].w
            drop.add(tr)
        if no_copies:
            drop |= set(cps)
    out = []
    for i, c in enumerate(cmds):
        out += insert.get(i, [])
        if i not in drop:
            out.append(c)
    return out


def k_write(arch, hd, hk):
    """Cycles per layer and step to put the new K row into the packed cache without byte
    writes (the ST's strobes are 8 bytes): per KV head, LD the group's [head_dim][16] block,
    one VE to insert the column, ST it back."""
    blk = hd * 16
    ld = arch.ld_lat + max(blk / 16, arch.c_burst * (blk // 256 + 1))
    st = arch.st_lat + max(blk / 16, arch.c_burst * (blk // 256 + 1))
    ve = arch.ve_a[0] * (blk // 64) + arch.ve_b[0]
    return hk * (ld + ve + st)


def timed(arch, cmds):
    f = PM.run_list_ooo if arch.ooo else PM.run_list
    return f(arch, cmds, gemv=True)


def report(args):
    base = arch_of(args.cal)
    fast = dataclasses.replace(base, ve_a=tuple(8.0 if k == 3 else a for k, a in enumerate(base.ve_a)))
    h2 = dataclasses.replace(base, ooo=True)
    for m, (_c, _n, layers, hq, hk, hd, b64, b2048) in MODELS.items():
        g = hq // hk
        tr = {t: PM.decode_trace(os.path.join(OUT, f"{m}_T{t}.trace"), base)[0][1] for t in TS}
        bslope = (b2048 - b64) / (2048 - 64) / 1e3 / layers * base.mhz * 1e6      # cycles per token and layer
        board = {t: b64 + (b2048 - b64) * (t - 64) / (2048 - 64) for t in TS}      # ms per step (linear fit)
        print(f"== {m}: {layers} layers, Hq {hq} / Hk {hk} (G {g}), head_dim {hd}")
        cy = {t: timed(base, tr[t]) for t in TS}
        print("   T      cycles/layer   LD     EX     VE   (busy share)   board ms/step")
        for t in TS:
            c, b = cy[t]
            print(f"   {t:5d} {c / 1e3:9.1f}k  {b[0] / c:5.0%} {b[2] / c:5.0%} {b[3] / c:5.0%}            {board[t]:6.1f}")
        slope = (cy[2048][0] - cy[256][0]) / 1792
        print(f"   per token and layer: model {slope:.0f} cycles, board {bslope:.0f}")
        cls = {}
        for t in (256, 2048):
            acc = {}
            for c in tr[t]:
                if c.op == PM.OP_FENCE:
                    continue
                k = ("GEMV (p.V)" if c.gemv else "LD") if c.op == PM.OP_LD else \
                    {PM.OP_ST: "ST", PM.OP_EX: "EX"}.get(c.op) or "VE " + PM.VE_CLASSES[c.kind]
                acc[k] = acc.get(k, 0) + PM.cost(base, c, True)
            cls[t] = acc
        print("   cost per token by class (cycles, unoverlapped): " + ", ".join(
            f"{k} {(cls[2048].get(k, 0) - cls[256].get(k, 0)) / 1792:.1f}" for k in sorted(cls[2048])
            if abs(cls[2048].get(k, 0) - cls[256].get(k, 0)) > 1792 * 0.5))
        nb = len(blocks(tr[2048]))
        print(f"   T loop at 2048: {nb} blocks")
        kw = k_write(base, hd, hk)
        scen = [
            ("no transpose", base, dict(no_transpose=True), 0),
            ("no copies", base, dict(no_copies=True), 0),
            ("no transpose + no copies", base, dict(no_transpose=True, no_copies=True), 0),
            ("fast exp", fast, {}, 0),
            ("H2 (out of order)", h2, {}, 0),
            ("K on the GEMV", base, dict(k_gemv=(g, hd, 2)), kw),
            ("K on the GEMV + fast exp", fast, dict(k_gemv=(g, hd, 2)), kw),
        ]
        print(f"   what-if{'':28s} cyc/token        decode ms per step (board less the modelled saving)")
        print(f"   {'v3.1':34s} {slope:6.0f}        " + "   ".join(f"T{t} {board[t]:6.1f}" for t in (256, 1024, 2048)))
        for label, arch, kw_, extra in scen:
            c = {t: timed(arch, edit(tr[t], arch, **kw_))[0] + extra for t in TS}
            s = (c[2048] - c[256]) / 1792
            ms = {t: board[t] - (cy[t][0] - c[t]) * layers / (base.mhz * 1e3) for t in TS}
            print(f"   {label:34s} {s:6.0f} ({s / slope:.2f}x) " + "   ".join(
                f"T{t} {ms[t]:6.1f}" for t in (256, 1024, 2048)) + f"   ({board[2048] / ms[2048]:.2f}x at 2048)")
        print(f"   (K on the GEMV includes the packed K row's write, {kw / 1e3:.1f}k cycles per layer and step)")


def packed(args):
    for m, (_c, _n, layers, _hq, _hk, _hd, b64, b2048) in MODELS.items():
        c = os.path.join(REPO, "build", "kp", f"{m}_l2_t2048")
        out = os.path.join(c, "traces")
        os.makedirs(out, exist_ok=True)
        log = open(os.path.join(c, "compile.log")).read()
        num = lambda pat: int(re.search(r"main\$async_dispatch_(\d+)_" + pat, log).group(1))  # noqa: E731
        tr_n = num("transpose_16x")
        # (the group's store: the dispatch right after the transpose)
        nums = {"attn": num(r"matmul_like_\d+x\d+xDx16x\d+_i32"), "tr": tr_n, "st": tr_n + 1}
        for name, n in nums.items():
            src = os.path.join(c, "sa_sources", f"module_main$async_dispatch_{n}.mlir")
            for t in TS if name == "attn" else (64,):
                tp = os.path.join(out, f"{name}_T{t}.trace")
                if os.path.exists(tp):
                    continue
                with tempfile.TemporaryDirectory() as tmp:
                    os.symlink(os.path.abspath(src), os.path.join(tmp, os.path.basename(src)))
                    r = subprocess.run([sys.executable, os.path.join(HERE, "dispatch_check.py"), tmp,
                                        os.path.join(c, "bins"), "--t", str(t)],
                                       env=dict(os.environ, SA_DC_TRACE=tp), capture_output=True, text=True)
                    if r.returncode:
                        sys.exit(r.stdout + r.stderr)
        print(f"== {m}: dispatches {nums}")
        for ports in (8, 4):
            base = dataclasses.replace(arch_of(args.cal), gemv_ports=ports)
            tr = lambda p: PM.decode_trace(p, base)[0][1]  # noqa: E731
            w = sum(timed(base, tr(os.path.join(out, f"{n}_T64.trace")))[0] for n in ("tr", "st"))
            old = {t: timed(base, tr(os.path.join(OUT, f"{m}_T{t}.trace")))[0] for t in TS}
            new = {t: timed(base, tr(os.path.join(out, f"attn_T{t}.trace")))[0] + w for t in TS}
            so, sn = (old[2048] - old[256]) / 1792, (new[2048] - new[256]) / 1792
            ms = {t: bt - (old[t] - new[t]) * layers / (base.mhz * 1e3) for t, bt in ((64, b64), (2048, b2048))}
            print(f"   {ports} ports: per layer and step (cycles, the group write's {w / 1e3:.1f}k included) "
                  + ", ".join(f"T{t} {old[t] / 1e3:.1f}k -> {new[t] / 1e3:.1f}k" for t in (64, 2048))
                  + f" ({old[2048] / new[2048]:.2f}x); per token {so:.0f} -> {sn:.0f} ({so / sn:.2f}x); decode ms per "
                  f"step (board less the modelled saving) T64 {b64} -> {ms[64]:.1f}, T2048 {b2048} -> {ms[2048]:.1f} "
                  f"({b2048 / ms[2048]:.2f}x)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("capture", "report", "packed"))
    ap.add_argument("--cal", default=os.path.join(REPO, "build", "perfmodel", "qwen3g_cal.json"))
    args = ap.parse_args()
    {"capture": capture, "report": report, "packed": packed}[args.what](args)


if __name__ == "__main__":
    main()
