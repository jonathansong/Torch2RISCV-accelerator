#!/usr/bin/env python3
"""The allocation trace of a run (SA_ALLOC_TRACE=<file>, sa_context.c), summarized
for the two-pool layout of the DDR addressing plan (D0-B).

    compiler/tests/alloc_trace.py <trace>[:<irpa>] ... [--json out.json] [--threshold-mb 4]

(<irpa> defaults to build/<trace name>/sa_packed.irpa.) Each allocation gets a class:
  weight  a file read of an irpa weight entry lands in it (wq$packed and the rest)
  kv      a file read of the KV cache's initial value (the kc / vcN entries)
  const   a file read that is not an irpa entry (the module's own constants)
  ctl:*   the runtime's own (lists, templates, RISC-V code, scratch, rvsched tables)
  iree    the rest: the module's transients

and, from the (export, binding) uses, whether RISC-V code running on the core
(plan A, rv_only exports) was handed it ("rv"). Such allocations must stay in
the low pool: the core's loads cannot reach the high segment.
"""
import argparse
import collections
import json
import os
import re
import sys


def replay(path):
    live = {}                    # block offset -> allocation
    global outside, overrun
    outside, overrun = [], []
    allocs = []
    window = None
    used = peak = 0
    peak_seq = 0
    peak_live = None
    seq = 0
    for line in open(path):
        f = line.split()
        if not f:
            continue
        k = f[0]
        if len(f) < {"w": 4, "a": 6, "f": 3, "r": 6, "u": 8, "m": 3}.get(k, 99):
            continue                     # (a run still writing it: a cut last line)
        if k == "w":
            window = {"phys": int(f[1], 16), "heap_offset": int(f[2], 16), "heap_bytes": int(f[3])}
            continue
        seq = int(f[1])
        if k == "a":
            a = {"id": len(allocs), "seq": seq, "off": int(f[2], 16), "asked": int(f[3]), "block": int(f[4]),
                 "tag": f[5], "free": None, "reads": [], "uses": collections.Counter(), "exports": set(),
                 "rv_exports": set()}
            allocs.append(a)
            live[a["off"]] = a
            used += a["block"]
            if used > peak:
                peak, peak_seq = used, seq
                peak_live = list(live.values())
        elif k == "f":
            a = live.pop(int(f[2], 16), None)
            if a:
                a["free"] = seq
                used -= a["block"]
        elif k == "r":
            a = live.get(int(f[2], 16))
            if a:
                a["reads"].append(int(f[5], 16))          # file offsets
        elif k == "u":
            kind, name, at = f[2], f[3], int(f[5], 16)
            a = live.get(at)
            if at == 0xFFFFFFFFFFFFFFFF or not a:
                outside.append(name)             # not in a used block of the arena
            elif int(f[6], 16) + int(f[7]) > a["asked"]:
                overrun.append((name, int(f[6], 16), int(f[7]), a["asked"]))
            if a:
                a["uses"][kind] += 1
                a["exports"].add(name)
                if kind == "rv":
                    a["rv_exports"].add(name)
    return window, allocs, peak, peak_seq, peak_live or []


def irpa_keys(path):
    """file offset -> key of an irpa (IREE's parameter index)."""
    if not path or not os.path.exists(path):
        return None
    import iree.runtime as rt
    idx = rt.ParameterIndex()
    idx.load(path)
    out = {}
    for k, v in idx.items():
        if v.is_file:
            out[int(str(v).rsplit(":", 2)[1])] = k      # '<... FileHandle<...>:offset:length>'
    return out


def classify(allocs, keys):
    for a in allocs:
        a["keys"] = [keys.get(o, "?") for o in a["reads"]] if keys is not None else []
        if not a["reads"]:
            a["class"] = a["tag"]
        elif keys is None:
            a["class"] = "param"
        elif all(k == "?" for k in a["keys"]):
            a["class"] = "const"
        elif any(re.search(r"\.(kc|vc\d*|kcache|vcache)$", k) for k in a["keys"]):
            a["class"] = "kv"
        else:
            a["class"] = "weight"


def gaps(live, heap_bytes):
    """Free runs between the live blocks at one moment (below the high-water mark and after it)."""
    spans = sorted((a["off"], a["off"] + a["block"]) for a in live)
    out, at = [], 0
    for b, e in spans:
        if b > at:
            out.append(b - at)
        at = max(at, e)
    tail = heap_bytes - at if heap_bytes else 0
    return out, at, tail


def mb(x):
    return x / 1048576.0


def summarize(path, irpa, threshold):
    window, allocs, peak, peak_seq, peak_live = replay(path)
    classify(allocs, irpa_keys(irpa))
    heap = window["heap_bytes"] if window else 0

    def cls(a):
        return "ctl" if a["class"].startswith("ctl:") else a["class"]

    def group(xs):
        xs = sorted(xs, key=lambda a: -a["block"])
        return {"count": len(xs), "mb": mb(sum(a["block"] for a in xs)), "largest_mb": mb(xs[0]["block"]) if xs else 0,
                "at_or_above_threshold": sum(1 for a in xs if a["block"] >= threshold),
                "mb_at_or_above_threshold": mb(sum(a["block"] for a in xs if a["block"] >= threshold))}

    at_peak = collections.Counter()
    for a in peak_live:
        at_peak[cls(a)] += a["block"]
    g, high, tail = gaps(peak_live, heap)
    rv = [a for a in allocs if a["uses"]["rv"]]
    weights = [a for a in allocs if a["class"] == "weight"]
    return {
        "trace": os.path.basename(path),
        "heap_mb": mb(heap),
        "allocations": len(allocs),
        "peak_mb": mb(peak),
        "peak_by_class_mb": {k: mb(v) for k, v in sorted(at_peak.items())},
        "classes": {c: group([a for a in allocs if cls(a) == c]) for c in sorted({cls(a) for a in allocs})},
        "largest": [{"mb": mb(a["block"]), "class": a["class"], "keys": a["keys"][:2], "exports": len(a["exports"])}
                    for a in sorted(allocs, key=lambda a: -a["block"])[:6]],
        "weights_never_bound": sum(1 for a in weights if not a["uses"]),
        "transient_peak_mb": mb(at_peak["iree"]),
        "at_peak": {"high_water_mb": mb(high), "free_runs_below": len(g), "free_below_mb": mb(sum(g)),
                    "largest_free_below_mb": mb(max(g, default=0)), "free_above_mb": mb(tail)},
        "core_direct": {"count": len(rv), "mb": mb(sum(a["block"] for a in rv)),
                        "by_class": dict(collections.Counter(a["class"] for a in rv)),
                        "largest_mb": mb(max((a["block"] for a in rv), default=0)),
                        "exports": sorted({e for a in rv for e in a["rv_exports"]}),
                        "bindings": [{"mb": mb(a["block"]), "class": a["class"], "rv": sorted(a["rv_exports"])[:3],
                                      "desc_exports": len(a["exports"] - a["rv_exports"])} for a in rv]},
        "threshold_mb": mb(threshold),
        "bindings_outside_the_arena": len(outside),
        "bindings_past_their_allocation": len(overrun),
    }


def show(s):
    print(f"== {s['trace']}: heap {s['heap_mb']:.0f} MB, {s['allocations']} allocations, peak {s['peak_mb']:.1f} MB "
          f"(" + ", ".join(f"{k} {v:.1f}" for k, v in s["peak_by_class_mb"].items()) + ")")
    t = s["threshold_mb"]
    for c, g in s["classes"].items():
        print(f"  {c:7s} {g['count']:5d} allocations {g['mb']:8.1f} MB, largest {g['largest_mb']:7.1f} MB; "
              f">= {t:.0f} MB: {g['at_or_above_threshold']} ({g['mb_at_or_above_threshold']:.1f} MB)")
    print("  largest: " + "; ".join(f"{a['mb']:.1f} MB {a['class']} {','.join(k.split('.', 2)[-1] for k in a['keys'])}"
                                    for a in s["largest"]))
    a = s["at_peak"]
    print(f"  at the peak: high water {a['high_water_mb']:.1f} MB, {a['free_runs_below']} free runs below it "
          f"({a['free_below_mb']:.1f} MB, largest {a['largest_free_below_mb']:.1f}), {a['free_above_mb']:.1f} MB above; "
          f"weights never bound: {s['weights_never_bound']}; bindings outside the arena "
          f"{s['bindings_outside_the_arena']}, past their allocation {s['bindings_past_their_allocation']}")
    c = s["core_direct"]
    print(f"  handed to code on the core: {c['count']} allocations, {c['mb']:.3f} MB (largest {c['largest_mb']:.3f}), "
          f"{c['by_class']}, {len(c['exports'])} exports")
    for b in c["bindings"]:
        print(f"    {b['mb']:.3f} MB {b['class']}: rv {', '.join(b['rv'])}; also bound by {b['desc_exports']} list exports")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--threshold-mb", type=float, default=4.0, help="the size heuristic's cut (plan §4.3)")
    ap.add_argument("--json")
    args = ap.parse_args()
    out = []
    for t in args.traces:
        path, _, irpa = t.partition(":")
        if not irpa:
            name = os.path.basename(path).rsplit(".", 1)[0]
            irpa = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "build", name, "sa_packed.irpa")
        out.append(summarize(path, irpa, int(args.threshold_mb * 1048576)))
    for s in out:
        show(s)
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
