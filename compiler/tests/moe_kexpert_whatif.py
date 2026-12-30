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
    for name, batch in (("K0: scheduled, scales per chunk", False), ("K0: scheduled, scales per expert", True)):
        cmds = scheduled(grp, args.k, batch)
        rows.append((name, run(cmds)))
    sep = rows[0][1]
    print(f"\nlayer 0's experts, {len(grp)} dispatches (busy: LD {busy[0]:.0f}, ST {busy[1]:.0f}, VE {busy[3]:.0f}):")
    for name, v in rows:
        print(f"  {name:36s} {v:8.0f}  saves {sep - v:7.0f} per layer, "
              f"{args.layers * (sep - v) / arch.mhz / 1e3:5.2f} ms per step of {args.layers} layers")
    cmds = scheduled(grp, args.k, True)
    cy, busy = PM.run_list(arch, cmds)
    print(f"  (K0 per expert: {len(cmds)} commands, busy LD {busy[0]:.0f}, ST {busy[1]:.0f}, VE {busy[3]:.0f})")


# bank bits of perf_model's masks: SPAD_A halves 0, 1; SPAD_B 2, 3; ACC 4, 5
A0, A1 = 1, 2
ACC = (16, 32)


def scheduled(grp, k, batch_scales):
    """K0 (docs/moe_small_items_design.md §3.3): the command stream of one kernel
    over the layer's k experts, built from the trace's commands of today's
    dispatches (their costs), with the buffers placed so that consecutive
    experts do not conflict at the scoreboard's granularity (bank halves):

    - GEMV order G0, G1, D0, G2, D1, ..., G(k-1), D(k-2), D(k-1) (G: gate / up in
      8 chunks, D: down in 4); every chunk's accumulators in ACC half (chunk
      index & 1), G and D having even chunk counts, so a D chunk c is always in
      half c & 1 (the sum's slice c lives there);
    - x in SPAD_A half 0 for every G, h_q in half 1 (written by expert j's tail,
      read by D_j; the tail of j + 1 comes after D_j in the stream);
    - each chunk's VE work (gating, or dequantization and the term's add) issued
      after the next chunk's GEMV commands, as expandFfn does within a dispatch;
      expert j's tail (amax, int8 pieces by chunk) issued under G(j + 1)'s or
      D(j - 1)'s chunks of the other half, two pieces per chunk;
    - no h_q ST / LD, no f32 term ST, no combine dispatch: the sum stays in ACC,
      the residual added and the result stored at the end; the ids' offsets
      computed once (one prologue), 4 LDPARAMs per expert in the fetch;
    - batch_scales: the row scales in 4 loads per G (gate and up, even and odd
      chunks, a strided LD each) and 2 per D, instead of 2 per G chunk and 1 per
      D chunk."""
    import copy
    ffn, down, comb = grp[0][1], grp[1][1], grp[-1][1]
    gemv_g = [c for c in ffn if c.op == PM.OP_LD and c.gemv][0]
    gemv_d = [c for c in down if c.op == PM.OP_LD and c.gemv][0]
    scale_g = [c for c in ffn if c.op == PM.OP_LD and not c.gemv and c.beats == 16][0]
    scale_d = [c for c in down if c.op == PM.OP_LD and not c.gemv and c.beats == 64 and c.w & 48][0]
    # chunk 2's gating (a middle chunk: its 12 VE commands); the tail: the amax's
    # combination over the halves, then a (kind 3, kind 2) pair per chunk
    gi = [i for i, c in enumerate(ffn) if c.op == PM.OP_LD and c.gemv]
    gating = [c for c in ffn[gi[4] + 1:gi[5]] if c.op == PM.OP_VE]     # (chunk 1's, between chunk 2's GEMVs)
    last = gi[-1]
    tail_ve = [c for c in ffn[last + 1:] if c.op == PM.OP_VE]
    tail_amax, pairs = tail_ve[11], tail_ve[12:]
    assert len(gating) == 12 and len(pairs) == 16, (len(gating), len(pairs))
    di = [i for i, c in enumerate(down) if c.op == PM.OP_LD and c.gemv]
    dequant = [c for c in down[di[1] + 1:di[2]] if c.op == PM.OP_VE]
    add = [c for c in comb if c.op == PM.OP_VE][0]
    res_ld = [c for c in comb if c.op == PM.OP_LD][0]
    st = [c for c in comb if c.op == PM.OP_ST][0]
    out, n = [], [0]

    def emit(t, r, w, **kw):
        c = copy.copy(t)
        c.r, c.w, c.n, c.fence_before = r, w, n[0], 0
        for a, v in kw.items():
            setattr(c, a, v)
        n[0] += 1
        out.append(c)

    def ve(ts, r, w):
        for t in ts:
            emit(t, r, w)
    # prologue: the ids' offsets once (LD, VE, ST, FENCE), x, the scalars
    for c in ffn[:7]:
        emit(c, c.r, c.w)
    out[-3].fence_before = 0
    # the GEMV stream
    order = [("G", 0)]
    for j in range(1, k):
        order += [("G", j), ("D", j - 1)]
    order.append(("D", k - 1))
    pend_ve = None                      # (r, w, commands) of the previous chunk
    tails = []                          # (half, commands) of experts' tails, in order
    for what, j in order:
        n[0] += 4                       # the expert's LDPARAMs (fetch only)
        nch = 8 if what == "G" else 4
        if batch_scales:
            for h in (0, 1):
                for _ in range(2 if what == "G" else 1):
                    t = scale_g if what == "G" else scale_d
                    emit(t, 0, ACC[h], beats=t.beats * nch // 2, bursts=t.bursts * nch // 2)
        for i in range(nch):
            h = i & 1
            for m in range(2):          # gate and up / the two halves of a down chunk; the
                if what == "G":         # previous chunk's VE work between them (expandFfn's order)
                    emit(gemv_g, A0, ACC[h])
                else:
                    emit(gemv_d, A1, ACC[h])
                if m == 0 and pend_ve:
                    ve(*pend_ve)
                    pend_ve = None
            if not batch_scales:
                for _ in range(2 if what == "G" else 1):
                    emit(scale_g if what == "G" else scale_d, 0, ACC[h])
            for _ in range(2):          # two tail pieces of the other half
                q = next((x for x in tails if x[0] != h), None)
                if q:
                    tails.remove(q)
                    ve(q[1], ACC[q[0]], ACC[q[0]] | A1)
            if what == "G":
                pend_ve = (gating, ACC[h], ACC[h])
            else:                       # dequantization, then the term into the sum's slice
                out_add = copy.copy(add)
                out_add.groups = max(add.groups // 4, 1)
                pend_ve = (dequant + [out_add], ACC[h], ACC[h])
            if what == "G" and i == nch - 1:
                # expert j's tail after its last gating: the amax over both halves, then the pieces
                tails.append((None, [tail_amax]))
                for c in range(8):
                    tails.append((c & 1, pairs[2 * c:2 * c + 2]))
        # a tail entry with half None (the amax's combination) reads both halves
        while tails and tails[0][0] is None:
            q = tails.pop(0)
            ve(q[1], ACC[0] | ACC[1], ACC[0])
    if pend_ve:
        ve(*pend_ve)
    for q in tails:
        ve(q[1], ACC[q[0] or 0], ACC[q[0] or 0] | A1)
    # the residual, then the result (4 slices)
    for c in range(4):
        h = c & 1
        emit(res_ld, 0, ACC[h], beats=res_ld.beats // 4, bursts=max(res_ld.bursts // 4, 1))
        a = copy.copy(add)
        a.groups = max(add.groups // 4, 1)
        emit(a, ACC[h], ACC[h])
        emit(st, ACC[h], 0, beats=st.beats // 4, bursts=max(st.bursts // 4, 1))
    return out


if __name__ == "__main__":
    main()
