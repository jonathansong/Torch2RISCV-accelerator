#!/usr/bin/env python3
"""G0 of MoE prefill (docs/moe_prefill_design.md §6): the routing of a trained MoE
model over prefill chunks, and the grouped-pair schedule in the performance model.

  routing  per MoE layer and position, the k experts a variant of the model
           selects (quality_eval.py's variants: fp32, w8a8, sa:kch), teacher-forced
           on WikiText-2 test in windows of --window tokens; saved as .npz
           (ids [windows, layers, window, k]).
  stats    from one or more such files: per chunk of M rows (chunks aligned at
           each window's position 0, as a prompt's prefill chunks are), the pairs
           P = sum over experts of ceil(m_e / 2) and the experts touched, against
           uniform routing (each row k distinct experts of E).
  model    the cost per layer of the grouped MoE from a fused decode trace (K2,
           compiler/scripts/moe_granite_l2_fused.sh): a fused layer's dispatch
           rebuilt as pairs of rows (GEMV commands with MR = 2, the per-row VE
           work twice), then P pairs from the routing, plus the Top-k and the
           grouping on the core, the gather and the combine.

    $SA_PY compiler/tests/moe_prefill_whatif.py routing --model build/llm_cache/granite-3.1-1b-a400m-base \\
        --variant fp32 --tokens 16384 --window 256 --out build/moe/prefill_g0/routes_fp32.npz
    $SA_PY compiler/tests/moe_prefill_whatif.py stats build/moe/prefill_g0/routes_fp32.npz
    $SA_PY compiler/tests/moe_prefill_whatif.py model --trace build/perfmodel/granite_l2_fused.trace \\
        --cal build/perfmodel/qwen3g_cal.json --routes build/moe/prefill_g0/routes_fp32.npz
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def cmd_routing(args):
    import torch
    import quality_eval as QE
    torch.set_grad_enabled(False)
    QE.ROUTES = {"ids": {}, "own": {}}
    ids = QE.wikitext_tokens(args.model, args.tokens, args.skip)
    wins = [ids[i:i + args.window] for i in range(0, len(ids) - args.window + 1, args.window)]
    ns = argparse.Namespace(model=args.model, ct=None, window=args.window, kv_calib=args.kv_calib)
    f, ctx = QE.build(args.variant, ns)
    out, t0 = [], time.time()
    with ctx():
        for w, win in enumerate(wins):
            QE.ROUTES["ids"].clear()
            f(win)
            r = QE.ROUTES["ids"]
            out.append(np.stack([np.stack(r[l]) for l in sorted(r)]))      # [layers, window, k]
            print(f"window {w + 1}/{len(wins)}: {time.time() - t0:.0f} s", flush=True)
    a = np.stack(out).astype(np.int16)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, ids=a, variant=args.variant, window=args.window, skip=args.skip)
    print(f"{args.out}: ids {a.shape} ({args.variant})")


def pairs(ids, E):
    """ids [..., M, k] -> (P [...], experts touched [...], rows per touched expert [...])"""
    m = np.zeros(ids.shape[:-2] + (E,), np.int64)
    flat = ids.reshape(-1, ids.shape[-2] * ids.shape[-1])
    mf = m.reshape(-1, E)
    for i, row in enumerate(flat):
        np.add.at(mf[i], row, 1)
    P = ((m + 1) // 2).sum(-1)
    touched = (m > 0).sum(-1)
    return P, touched, m


def chunks(a, M):
    """[W, layers, L, k] -> [W, layers, L // M, M, k]"""
    W, nl, L, k = a.shape
    n = L // M
    return a[:, :, :n * M].reshape(W, nl, n, M, k)


def uniform(E, k, M, n, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([np.stack([rng.choice(E, k, replace=False) for _ in range(M)]) for _ in range(n)])


def load(paths):
    out = []
    for p in paths:
        z = np.load(p)
        out.append((os.path.basename(p), str(z["variant"]), z["ids"].astype(np.int64)))
    return out


def cmd_stats(args):
    for name, var, a in load(args.routes):
        W, nl, L, k = a.shape
        E = args.experts
        print(f"{name} ({var}): {W} windows of {L}, {nl} layers, Top-{k} of {E}")
        print(f"  {'M':>4} {'P mean':>7} {'p10':>4} {'p50':>4} {'p90':>4} {'max':>4} {'min':>4} {'touched':>8}"
              f" {'odd':>5}   uniform: {'P':>6} {'touched':>7}  floor M·k/2")
        for M in args.m:
            c = chunks(a, M)
            P, t, m = pairs(c, E)
            odd = ((m % 2) == 1).sum(-1)
            u = uniform(E, k, M, args.uniform)
            Pu, tu, _ = pairs(u, E)
            q = np.percentile(P, [10, 50, 90])
            print(f"  {M:4d} {P.mean():7.1f} {q[0]:4.0f} {q[1]:4.0f} {q[2]:4.0f} {P.max():4d} {P.min():4d}"
                  f" {t.mean():8.1f} {odd.mean():5.1f}   {'':8s}{Pu.mean():6.1f} {tu.mean():7.1f}  {M * k // 2}")
        if args.per_layer:
            M = args.m[0]
            P, t, _ = pairs(chunks(a, M), E)
            print(f"  per layer, M = {M}: P mean (touched)")
            print("   " + " ".join(f"{l}:{P[:, l].mean():.1f}({t[:, l].mean():.0f})" for l in range(nl)))
        if args.first:                    # the first chunk of each window (BOS / start of text) apart
            M = args.m[0]
            P, _, _ = pairs(chunks(a, M), E)
            print(f"  M = {M}: first chunk of a window P {P[:, :, 0].mean():.1f}, the others {P[:, :, 1:].mean():.1f}")


def cmd_model(args):
    import copy
    import json
    import perf_model as PM
    arch = PM.Arch(gemv_ports=args.gemv_ports)
    cal = json.load(open(args.cal))
    arch.ve_a, arch.ve_b, arch.f_desc, arch.list_ovh = tuple(cal["ve_a"]), tuple(cal["ve_b"]), cal["f_desc"], cal["list_ovh"]
    segs = PM.segments(PM.decode_trace(args.trace, arch))
    dec = segs[-1]
    run = lambda cmds: PM.run_list(arch, cmds)       # noqa: E731
    # the fused MoE layers: the dispatches with k experts' GEMV streams
    gemv_bytes = lambda c: sum(x.beats * 16 for x in c if x.op == PM.OP_LD and x.gemv)   # noqa: E731
    big = [(n, c) for n, c in dec if gemv_bytes(c) > args.k * 1.0e6]
    if not big:
        sys.exit("no fused MoE dispatch (k experts' weights) in the decode segment")
    name, layer = big[0]
    n_gemv = sum(1 for x in layer if x.op == PM.OP_LD and x.gemv)
    one, busy = run(layer)
    print(f"fused decode MoE layer ({name.split('dispatch_', 1)[1][:48]}): {len(layer)} commands, "
          f"{n_gemv} GEMV, {gemv_bytes(layer) / 1e6:.2f} MB, {one:.0f} cycles "
          f"(busy LD {busy[0]:.0f}, ST {busy[1]:.0f}, VE {busy[3]:.0f})")

    def as_pairs(cmds, ve_mode):
        """the same dispatch with two rows: x twice (its LDs), MR = 2 on the GEMVs,
        the VE work per row twice: 'one' = one command over both rows (groups x 2),
        'two' = each command twice (decode2's form, multirow_gemv_design.md)"""
        out = []
        for c in cmds:
            if c.op == PM.OP_LD and c.gemv:
                d = copy.copy(c)
                d.m, d.steps = 2, 2 * c.steps
                out.append(d)
            elif c.op == PM.OP_VE:
                if ve_mode == "one":
                    d = copy.copy(c)
                    d.groups = 2 * c.groups
                    out.append(d)
                else:
                    out += [c, copy.copy(c)]
            elif c.op in (PM.OP_LD, PM.OP_ST) and ((c.op == PM.OP_LD and c.w & 3) or c.bytes <= args.row_bytes):
                d = copy.copy(c)          # per-row data: x into SPAD_A, the row scalars (row scale, routing
                d.beats, d.bursts = 2 * c.beats, 2 * max(c.bursts, 1)   # weight); the weights' scales are shared
                out.append(d)
            else:
                out.append(c)
        return out

    per_pair = {}
    for mode in ("one", "two"):
        cy, b = run(as_pairs(layer, mode))
        per_pair[mode] = cy / args.k
        print(f"  as {args.k} pairs, VE {'one command per two rows' if mode == 'one' else 'per row (x2)'}: "
              f"{cy:.0f} cycles, {cy / args.k:.0f} per pair (busy LD {b[0]:.0f}, VE {b[3]:.0f})")
    print(f"  (one row: {one / args.k:.0f} per expert)")

    # per-layer overheads (§3.3): the core's Top-k of M rows and the grouping, the gather and the combine
    M = args.chunk
    topk = M * args.topk_cycles + args.group_cycles
    gather = 2 * args.pmax_guess * args.ldparam_cycles / 2
    combine = M * args.k * args.ldparam_cycles / 2
    over = topk + gather + combine
    print(f"\nper layer, chunk of {M}: Top-k {M} x {args.topk_cycles} + grouping {args.group_cycles} = {topk:.0f}, "
          f"gather ~{gather:.0f}, combine ~{combine:.0f}")
    base = args.per_row
    for path in args.routes or []:
        z = np.load(path)
        a = z["ids"].astype(np.int64)
        P, _, _ = pairs(chunks(a, M), args.experts)
        print(f"\n{os.path.basename(path)} ({z['variant']}), P per layer and chunk of {M}: mean {P.mean():.1f}, "
              f"p90 {np.percentile(P, 90):.0f}, max {P.max()}")
        for mode, pp in per_pair.items():
            g = P.mean() * pp + over
            g90 = np.percentile(P, 90) * pp + over
            print(f"  VE {mode}: grouped MoE {g / 1e6:.3f}M per layer (p90 {g90 / 1e6:.3f}M) = "
                  f"{g / base:.2f}x the per-row {base / 1e6:.2f}M  -> {'PASS' if g <= 0.6 * base else 'FAIL'} (<= 0.6x)")
            chunk = args.layers * (g + args.rest)
            print(f"           chunk of {M}, {args.layers} layers with the rest ({args.rest / 1e6:.2f}M per layer): "
                  f"{chunk / 1e6:.1f}M cycles, {M / (chunk / (arch.mhz * 1e6)):.1f} tok/s")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("routing")
    r.add_argument("--model", required=True)
    r.add_argument("--variant", default="fp32", help="quality_eval.py's: fp32, w8a8, sa:kch")
    r.add_argument("--tokens", type=int, default=4096)
    r.add_argument("--window", type=int, default=256)
    r.add_argument("--skip", type=int, default=0)
    r.add_argument("--kv-calib")
    r.add_argument("--out", required=True)
    s = sub.add_parser("stats")
    s.add_argument("routes", nargs="+")
    s.add_argument("--experts", type=int, default=32)
    s.add_argument("--m", type=int, nargs="+", default=[16, 32, 64, 128])
    s.add_argument("--uniform", type=int, default=4000, help="uniform draws per M")
    s.add_argument("--per-layer", action="store_true")
    s.add_argument("--first", action="store_true")
    m = sub.add_parser("model")
    m.add_argument("--trace", required=True, help="a fused decode build's trace (K2)")
    m.add_argument("--cal", required=True)
    m.add_argument("--gemv-ports", type=int, default=8)
    m.add_argument("--routes", nargs="*")
    m.add_argument("--experts", type=int, default=32)
    m.add_argument("--k", type=int, default=8)
    m.add_argument("--chunk", type=int, default=16)
    m.add_argument("--layers", type=int, default=24)
    m.add_argument("--row-bytes", type=int, default=32, help="LD / ST up to this size are per-row scalars")
    m.add_argument("--topk-cycles", type=float, default=8500, help="the core's Top-k per row (T1)")
    m.add_argument("--group-cycles", type=float, default=20000, help="the grouping on the core (§4.3)")
    m.add_argument("--ldparam-cycles", type=float, default=150, help="a fetch stall per LDPARAM (§7)")
    m.add_argument("--pmax-guess", type=int, default=80)
    m.add_argument("--per-row", type=float, default=3.01e6, help="today's per-row MoE + Top-k per layer (§2.2)")
    m.add_argument("--rest", type=float, default=0.82e6, help="the rest of a layer's chunk (§2.2)")
    args = ap.parse_args()
    {"routing": cmd_routing, "stats": cmd_stats, "model": cmd_model}[args.cmd](args)


if __name__ == "__main__":
    main()
