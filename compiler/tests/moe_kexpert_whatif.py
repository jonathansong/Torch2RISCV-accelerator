#!/usr/bin/env python3
"""What-if of one kernel over a decode MoE layer's k experts
(docs/moe_small_items_design.md §3), from the command-level performance model
(perf_model.py) on a sim trace of a Granite build (compiler/scripts/perf_trace.sh
with SA_RV / SA_RV_ONLY=rv_only for the Top-k).

Prints one decode step's dispatches by part, then for the first MoE layer the
experts' dispatches (k gate/up, k down, the combine):
  - separate (today);
  - one list, the id prologue once;
  - the same without any FENCE;
  - the same issued out of order (perf_model's H2: address conflicts kept, so
    the buffers that consecutive experts share still serialize them);
  - the floors: the GEMV commands back to back, the LD engine's busy time, and
    the weight stream at the GEMV width.

    python3 compiler/tests/moe_kexpert_whatif.py --trace build/perfmodel/granite_l2.trace \
        --cal build/perfmodel/qwen3g_cal.json --gemv-ports 8
"""
import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perf_model as PM  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", required=True)
    ap.add_argument("--cal", required=True, help="perf_model.py --save-cal of the overlay (VE, front end)")
    ap.add_argument("--gemv-ports", type=int, default=8, help="8: 128 B / cycle (the v3.1 overlay)")
    ap.add_argument("--k", type=int, default=8, help="experts per token")
    ap.add_argument("--layers", type=int, default=24, help="layers of the full model, to scale a layer")
    ap.add_argument("--ffn", default=r"matvec_like_32x16x1024_", help="an expert's gate / up dispatch")
    ap.add_argument("--down", default=r"matvec_like_64x16x512_", help="an expert's down dispatch")
    args = ap.parse_args()
    arch = PM.Arch(gemv_ports=args.gemv_ports)
    cal = json.load(open(args.cal))
    arch.ve_a, arch.ve_b, arch.f_desc, arch.list_ovh = tuple(cal["ve_a"]), tuple(cal["ve_b"]), cal["f_desc"], cal["list_ovh"]
    segs = PM.segments(PM.decode_trace(args.trace, arch))
    dec = segs[-1]
    run = lambda cmds: PM.run_list(arch, cmds)[0]   # noqa: E731
    kind = lambda n: n.split("dispatch_", 1)[1]     # noqa: E731
    ffn, down = re.compile(args.ffn), re.compile(args.down)

    # the experts' dispatches of each layer: k (gate / up, down) pairs, then the combine
    layers, i = [], 0
    while i < len(dec):
        if ffn.search(dec[i][0]) and i + 2 * args.k < len(dec) and all(
                (ffn if j % 2 == 0 else down).search(dec[i + j][0]) for j in range(2 * args.k)):
            layers.append((i, i + 2 * args.k + 1))
            i += 2 * args.k + 1
        else:
            i += 1
    if not layers:
        sys.exit("no MoE layer of k gate / up and down dispatches found")
    tot = sum(run(c) for _, c in dec)
    exp = sum(run(c) for a, b in layers for _, c in dec[a:b]) / len(layers)
    if len(layers) >= 2:          # one whole layer: from the end of layer 0's combine to the end of layer 1's
        layer = sum(run(c) for _, c in dec[layers[0][1]:layers[1][1]])
    else:
        layer = tot
    fixed = tot - len(layers) * layer
    print(f"decode step, {len(layers)} layers: {tot:.0f} cycles = {len(layers)} x {layer:.0f} per layer "
          f"(experts {exp:.0f}) + {fixed:.0f} (embedding, final norm, classifier)")
    print(f"scaled to {args.layers} layers: {(args.layers * layer + fixed) / 1e6:.2f} M cycles, "
          f"experts {args.layers * exp / 1e6:.2f} M")

    a, b = layers[0]
    grp = dec[a:b]
    print(f"\nlayer 0's experts, one call each ({args.gemv_ports * 16} B / cycle):")
    seen = collections.OrderedDict()
    for n, c in grp:
        k = re.sub(r"^\d+_", "", kind(n))
        if k not in seen:
            gb = sum(x.beats * 16 for x in c if x.op == PM.OP_LD and x.gemv)
            seen[k] = (run(c), gb)
    for k, (cy, gb) in seen.items():
        bound = gb / (16 * args.gemv_ports)
        print(f"  {k[:44]:44s} {cy:7.0f} cycles, {gb / 1e6:.2f} MB, stream {bound:6.0f}"
              + (f" ({100 * bound / cy:.0f}%)" if gb else ""))

    def body(c):                                    # drop the id prologue (FENCE LD VE ST FENCE)
        return c[5:] if len(c) > 5 and c[0].op == PM.OP_FENCE and c[4].op == PM.OP_FENCE else c
    one = list(grp[0][1]) + [x for _, c in grp[1:] for x in body(c)]
    rows = [("separate (today)", sum(run(c) for _, c in grp)),
            ("one list, the id prologue once", run(one)),
            ("the same, no FENCE", run([x for x in one if x.op != PM.OP_FENCE])),
            ("the same, out of order (window 64)", PM.run_list_ooo(arch, one, window=64)[0])]
    gemv = sum(PM.cost(arch, x, False) for x in one if x.op == PM.OP_LD and x.gemv)
    busy = PM.run_list(arch, one)[1]
    gb = sum(x.beats * 16 for x in one if x.op == PM.OP_LD and x.gemv)
    rows += [("floor: GEMV commands back to back", gemv),
             ("floor: the LD engine's busy time", busy[0]),
             ("floor: the weight stream", gb / (16 * args.gemv_ports))]
    sep = rows[0][1]
    print(f"\nlayer 0's experts, {len(grp)} dispatches (busy: LD {busy[0]:.0f}, ST {busy[1]:.0f}, VE {busy[3]:.0f}):")
    for name, v in rows:
        print(f"  {name:36s} {v:8.0f}  saves {sep - v:7.0f} per layer, "
              f"{args.layers * (sep - v) / arch.mhz / 1e3:5.2f} ms per step of {args.layers} layers")


if __name__ == "__main__":
    main()
