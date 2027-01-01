#!/usr/bin/env python3
"""Per-dispatch differential test of the sa backend (docs/iree_compiler_plan.md §6.8 H).

For every dispatch of a compiled module:
  - the source (iree-compile --iree-hal-dump-executable-sources-to) gives the
    semantics: compiler/tests/oracle.py executes it;
  - the executable (--iree-hal-dump-executable-binaries-to, sa-desc) gives the
    code: its template runs in the functional simulator (llm/sa_funcsim.py)
    with the dispatch list the driver builds (register setup included);
both on the same binding contents, and every byte the dispatch may write
(the regions of its stores) must be equal.

Inputs: push constants that are binding offsets take the first call site's
values (util.assume.int); dynamic lengths (workload ordinals) take --t;
fp32 data is normal(0, 1), int8 / int32 data int8-valued, i64 scalars
(token, position, row) --t - 3 (rows partly masked), i64 vectors distinct values
ending at --t - 3. With --ids, a binding read as indices (tensor.extract +
index_cast, or a generic's input cast to an index in its body: an MoE Top-k's
expert ids, docs/moe_native_lowering_design.md §6)
holds those values, repeated. An export with RISC-V code only (the MoE Top-2)
runs its host build from --rv DIR (compiler/tests/rv_image.py's rvcode_host.so,
the functional simulator executing its commands, loads and stores). With
--scores, a Top-k's scores follow a pattern (an MoE grouping's cases).

    python3 compiler/tests/dispatch_check.py <sources dir> <binaries dir> [--d D] [--t 16] [numbers...]

The simulator takes D and the local memory sizes from the dispatches' target configuration.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COMPILER = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(COMPILER, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(COMPILER, "runtime", "tools"))
sys.path.insert(0, os.path.join(REPO, "llm"))
import oracle as O  # noqa: E402
import sadesc  # noqa: E402
from sa_funcsim import SaError, SaFuncSim  # noqa: E402

from iree.compiler import ir  # noqa: E402

SKEW = 0                                    # --skew
DIRTY = False                               # --dirty
ELEM_BYTES = {"f32": 4, "i8": 1, "i32": 4, "i64": 8, "i16": 2, "i1": 1}


def ops_of(func):
    return [o.operation for o in func.regions[0].blocks[0].operations]


def push_constants(func, t, site=0):
    """Values of the push constants: binding offsets from util.assume.int (first
    call site), 64-bit halves (the high word 0), the rest t (lengths)."""
    loads = {}
    n = 0
    for op in ops_of(func):
        if op.name == "hal.interface.constant.load":
            ordinal = ir.IntegerAttr(op.attributes["ordinal"]).value
            loads[op.results[0]] = ordinal
            n = max(n, ordinal + 1)
    vals = [t] * n
    # a constant shifted left (the high word of a 64-bit value) is 0; in a scatter's
    # dispatch the low word is a group index (the packed K cache's first group
    # rebuilt, T / 16 - n + 1, hf_generic): ceil(t / 16) - 1
    scatter = any(op.name == "iree_linalg_ext.scatter" for op in ops_of(func))
    for op in ops_of(func):
        if op.name == "arith.shli":
            src = op.operands[0].owner
            if src.name == "arith.extui" and src.operands[0] in loads:
                vals[loads[src.operands[0]]] = 0
                lo = next((u.owner for u in op.results[0].uses if u.owner.name == "arith.ori"), None)
                if scatter and lo is not None:
                    other = lo.operands[0] if lo.operands[1] == op.results[0] else lo.operands[1]
                    if other.owner.name == "arith.extui" and other.owner.operands[0] in loads:
                        vals[loads[other.owner.operands[0]]] = max(0, -(-t // 16) - 1)
    # an fp32 push constant (a generalized executable's scale): a scale's size, not t's bits (a
    # denormal: every product 0, the results' signs all that is compared)
    for op in ops_of(func):
        if op.name == "arith.bitcast" and op.operands[0] in loads and str(op.results[0].type) == "f32":
            vals[loads[op.operands[0]]] = int(np.float32(0.0123).view(np.uint32))
    # values fixed by util.assume.int (first call site)
    bounds = {}
    for op in ops_of(func):
        if op.name != "util.assume.int":
            continue
        text = str(op)
        for i, operand in enumerate(op.operands):
            src = operand.owner
            while src.name in ("arith.index_castui", "arith.index_cast", "arith.extui") and \
                    src.operands[0] not in loads:
                src = src.operands[0].owner
            key = src.operands[0] if src.name in ("arith.index_castui", "arith.index_cast", "arith.extui") else None
            if key not in loads:
                continue
            # the i-th operand's assumption list: '%x[<umin = A, umax = A, ...>, ...]' or '%x<...>'
            m = re.findall(r"<umin = (\d+), umax = (\d+)", text.split("\n")[i + 1] if "\n" in text else text)
            if len(m) > site and m[site][0] == m[site][1]:
                vals[loads[key]] = int(m[site][0])
            elif len(m) == 1 and m[0][0] == "0":
                bounds[loads[key]] = int(m[0][1])
    # a length in groups of 16 (the packed K cache's T / 16): its bound 1/16 of another length's
    for k, u in bounds.items():
        if any(u * 16 == v for v in bounds.values()):
            vals[k] = -(-t // 16)
    return vals


def binding_regions(func, interp):
    """{binding: [(offset, nbytes, element type, is_written)]} from the subspans
    and the stores, evaluated with the interpreter (offsets, dynamic sizes)."""
    regions = {}
    written = set()
    for op in ops_of(func):
        if op.name == "iree_tensor_ext.dispatch.tensor.store":
            written.add(op.operands[1])
    for op in ops_of(func):
        # (ops on loaded data are not run: e.g. a position read from a tensor
        # and its normalization, the packed V cache's store offset)
        if op.name not in ("iree_tensor_ext.dispatch.tensor.load", "iree_tensor_ext.dispatch.tensor.store",
                           "linalg.generic", "linalg.fill", "linalg.batch_matmul", "linalg.matmul", "tensor.empty",
                           "iree_linalg_ext.scatter", "func.return") and all(v in interp.env for v in op.operands):
            interp.run_op(op)
        if op.name == "hal.interface.binding.subspan":
            _, b, off, dyn = interp.val(op.results[0])
            dims, et = interp._dispatch_type(op.results[0])
            dyn = list(dyn)
            dims = [dyn.pop(0) if x is None else x for x in dims]
            n = int(np.prod(dims)) if dims else 1
            regions.setdefault(b, []).append((off, n * ELEM_BYTES[et], et, op.results[0] in written))
    return regions


FULL_I8 = False
POS = None                                  # --pos
IDS = None                                  # --ids
RV = None                                   # --rv
SCORES = None                               # --scores


def topk_scores(pattern, rows, experts, k, rng):
    """Router scores [rows, experts] for an MoE Top-k's grouping (--scores,
    docs/moe_prefill_design.md G2): uniform (normal), same (every row the same:
    the same k experts), distinct (row r's experts r k .. r k + k - 1 mod E: one
    row per expert when M k = E), odd (as many experts as possible with an odd
    number of rows)."""
    if pattern == "uniform":
        return rng.standard_normal((rows, experts)).astype(np.float32)
    if pattern == "same":
        return np.tile(rng.standard_normal(experts).astype(np.float32), (rows, 1))
    if pattern == "distinct":
        pick = [[(r * k + j) % experts for j in range(k)] for r in range(rows)]
    elif pattern == "odd":
        # target counts: 1 each, the rest in pairs round robin (at most rows each), then
        # each row the k experts with the most rows left (ties by id)
        slots = rows * k
        n = min(experts, slots) - (min(experts, slots) - slots) % 2
        count = np.array([1] * n + [0] * (experts - n))
        left, e = slots - n, 0
        while left > 0:
            if count[e] + 2 <= rows:
                count[e] += 2
                left -= 2
            e = (e + 1) % experts
        pick = []
        for r in range(rows):
            order = sorted(range(experts), key=lambda x: (-count[x], x))[:k]
            for x in order:
                count[x] -= 1
            pick.append(order)
        assert not count.any(), "odd: no assignment"
    else:
        raise SystemExit(f"--scores {pattern}: uniform, same, distinct or odd")
    s = rng.standard_normal((rows, experts)).astype(np.float32) - 20
    for r, row in enumerate(pick):
        assert len(set(row)) == k
        for j, x in enumerate(row):
            s[r, x] = 10 - j
    return s


def run_rv(sim, name, phys, consts, scratch):
    """The export's host build (SA_RV_SIM: its commands as one-descriptor lists on
    the simulator, as sa_transport_sim.c does), at the bindings' addresses."""
    import ctypes
    lib = ctypes.CDLL(os.path.join(RV, "rvcode_host.so"))
    def cmd(p):
        sim.ddr_write(scratch, np.array([p[i] for i in range(8)] + [0x12, 0x5A] + [0] * 6, np.uint64).tobytes())
        sim.run_list(scratch)
    def load(a):
        return int(sim.ddr_read(a, 4).view("<u4")[0])
    def store(a, v):
        sim.ddr_write(a, np.array([v], "<u4").tobytes())
    CMD = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_uint64))
    LD = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_uint32)
    ST = ctypes.CFUNCTYPE(None, ctypes.c_uint32, ctypes.c_uint32)
    cbs = (CMD(cmd), LD(load), ST(store))                  # (kept alive for the call)
    lib.sa_rv_sim_init(cbs[0], cbs[1])
    lib.sa_rv_sim_init_store(cbs[2])
    fn = getattr(lib, re.sub(r"[^A-Za-z0-9]", "_", name))
    b = (ctypes.c_uint32 * 16)(*[int(x) for x in phys[:16]])
    c = (ctypes.c_uint32 * 48)(*[int(x) for x in list(consts)[:48]])
    fn(b, c)


def fill(rng, et, n, t):
    if et == "f32":
        return rng.standard_normal(n).astype(np.float32).tobytes()
    if et == "i8":                     # (--full-i8: -128 too, as imported checkpoints have (WP2); a VE int8 output saturates to +-127)
        return rng.integers(-128 if FULL_I8 else -127, 128, n, dtype=np.int8).tobytes()
    if et in ("i32", "i16"):
        return rng.integers(-127, 128, n, dtype=O.NP[et]).tobytes()      # no int64 temporary
    if et == "i64":
        # pos + 1 < T: partly masked rows; a vector (prefill's positions of a
        # chunk) distinct, ending at t - 3 (equal values hide per-row indexing)
        last = t - 3 if POS is None else POS
        return np.maximum(0, last - np.arange(n)[::-1]).astype(np.int64).tobytes()
    return bytes(n)


def index_subspans(func):
    """The subspans whose loaded tensor is read as indices: tensor.extract of
    it into an arith.index_cast (the expert ids of a dynamic slice)."""
    loads, out = {}, []
    for op in ops_of(func):
        if op.name == "iree_tensor_ext.dispatch.tensor.load":
            loads[op.results[0]] = op.operands[0]
        if op.name == "tensor.extract" and op.operands[0] in loads and \
                any(u.owner.name == "arith.index_cast" for u in op.results[0].uses):
            out.append(loads[op.operands[0]])
        # (an input of a generic whose block argument, cast to an index, indexes a
        # tensor.extract in the body, loaded from ids [rows, k] (k = len(--ids)): a
        # row gathered at each Top-k id, MoE prefill's k outputs per row,
        # docs/moe_prefill_design.md G1; prefill's positions [M] gather the same way)
        if op.name == "linalg.generic" and IDS:
            args = op.regions[0].blocks[0].arguments
            for i, v in enumerate(op.operands):
                m = re.search(r"tensor<(\d+)x(\d+)xi(?:32|64)>>", str(loads[v].type)) if v in loads else None
                if m and int(m.group(2)) == len(IDS) and i < len(args) and any(
                        u.owner.name == "arith.index_cast" and
                        any(w.owner.name == "tensor.extract" for w in u.owner.results[0].uses)
                        for u in args[i].uses):
                    out.append(loads[v])
    return out


def scaled_index_elems(func):
    """Elements of an index binding read divided by a constant C
    (arith.divui(index_cast(tensor.extract at constant indices)), the MoE
    grouping's weight column, e * the tables' bytes per expert,
    docs/moe_prefill_design.md G3): {(subspan, flat element): C}. --ids gives
    those ids * C."""
    loads, consts, out = {}, {}, {}
    for op in ops_of(func):
        if op.name == "arith.constant" and "value" in op.attributes:
            try:
                consts[op.results[0]] = int(ir.IntegerAttr(op.attributes["value"]).value)
            except (TypeError, ValueError):
                pass
        if op.name == "iree_tensor_ext.dispatch.tensor.load":
            loads[op.results[0]] = op
        if op.name != "tensor.extract" or op.operands[0] not in loads:
            continue
        idx = [consts.get(v) for v in list(op.operands)[1:]]
        ld = loads[op.operands[0]]
        if None in idx or len(idx) != 1 or len(list(ld.operands)) != 1:
            continue
        for u in op.results[0].uses:
            if u.owner.name != "arith.index_cast":
                continue
            for w in u.owner.results[0].uses:
                c = consts.get(w.owner.operands[1]) if w.owner.name == "arith.divui" else None
                if c:
                    out[(ld.operands[0], idx[0])] = c
    return out


def call_sites(func):
    """Number of call sites described by the util.assume.int lists."""
    n = 1
    for op in ops_of(func):
        if op.name == "util.assume.int":
            for line in str(op).split("\n")[1:]:
                n = max(n, len(re.findall(r"<umin = ", line)))
    return n


def check(src, blob, d, t, seed=1, verbose=False, site=0):
    keep = O.load_dispatch(src)
    func = keep[2]
    dd, _, exps = sadesc.read(blob)
    if len(exps) != 1:
        return f"{len(exps)} exports"
    name, rows, nb, nc, cyc, setup = exps[0]
    ext = sadesc.read_ext(blob)[0]
    if cyc == 0xFFFFFFFF:
        return "UNSUPPORTED"
    consts = push_constants(func, t, site)
    probe = O.Interp({}, consts, d)
    regions = binding_regions(func, probe)
    rng = np.random.default_rng(seed)
    idx_bindings = {probe.val(v)[1] for v in index_subspans(func)} if IDS else set()
    scaled = scaled_index_elems(func) if IDS else {}
    # --scores: a Top-k's input binding (the router scores) by a pattern
    score_bindings, topk_shape = set(), None
    if SCORES:
        loads = {}
        for op in ops_of(func):
            if op.name == "iree_tensor_ext.dispatch.tensor.load":
                loads[op.results[0]] = op.operands[0]
            if op.name == "iree_linalg_ext.topk" and op.operands[0] in loads:
                score_bindings.add(probe.val(loads[op.operands[0]])[1])
                st = ir.RankedTensorType(op.operands[0].type).shape
                topk_shape = (st[0], st[1], ir.RankedTensorType(op.results[1].type).shape[1])
    bufs = {}
    for b, regs in regions.items():
        size = max(o + n for o, n, _, _ in regs)
        buf = bytearray(-(-size // 64) * 64 + 64)
        for o, n, et, w in regs:
            if b in score_bindings and not w and et == "f32" and n == 4 * topk_shape[0] * topk_shape[1]:
                buf[o:o + n] = topk_scores(SCORES, *topk_shape, rng).tobytes()
            elif b in idx_bindings and not w and et in ("i32", "i64"):
                vals = np.resize(np.array(IDS, O.NP[et]), n // ELEM_BYTES[et])
                for (v, e), c in scaled.items():
                    if probe.val(v)[1] == b and e < len(vals):
                        vals[e] = IDS[e % len(IDS)] * c
                buf[o:o + n] = vals.tobytes()
            else:
                buf[o:o + n] = fill(rng, et, n // ELEM_BYTES[et], t)
        bufs[b] = buf
    want = {b: bytearray(v) for b, v in bufs.items()}
    O.run_dispatch(func, want, consts, d)
    # the template in the simulator
    base = 0x10000000
    tsize = -(-max(rows.nbytes, 0x10000) // 0x10000) * 0x10000          # the template, whole 64 KB pages
    size = max(0x800000, -(-(tsize + sum(-(-len(b) // 4096) * 4096 for b in bufs.values())) // 0x100000) * 0x100000
               + 0x800000)
    cfg = target_config(src)
    if cfg.get("d", d) != d:
        return f"compiled for D = {cfg['d']}, checked with D = {d}"
    sim = SaFuncSim(d, base, size, spad_bytes=cfg.get("spad_bytes", 131072), acc_bytes=cfg.get("acc_bytes", 262144))
    if DIRTY:
        # local memories as an earlier dispatch left them (a fresh simulator's zeros hide reads of unwritten words)
        for k, m in sim.mem.items():
            m[:] = np.random.default_rng(seed + 7).integers(0, 256, m.size, dtype=np.uint8)
    sim.ddr_write(base, rows.tobytes())
    phys, a = [0] * max(nb, max(bufs, default=0) + 1), base + tsize
    for b in sorted(bufs):
        phys[b] = a + SKEW * (b + 1)          # (--skew: bases not page aligned, as suballocated)
        sim.ddr_write(phys[b], bytes(bufs[b]))
        a += -(-(len(bufs[b]) + SKEW * (b + 1)) // 4096) * 4096
    lst = sadesc.dispatch_list(base, phys, consts, setup, ext)
    lst_addr = base + size - 0x10000
    sim.ddr_write(lst_addr, lst.array().tobytes())
    if os.environ.get("SA_DC_TRACE"):                 # (the executed commands, for perf_model: a trace file)
        sim.trace = []
    try:
        sim.run_list(lst_addr)
        if ext.get("rv_only"):
            if not RV:
                return "RISC-V only (--rv DIR: its host build)"
            run_rv(sim, name, phys, consts, lst_addr - 0x10000)   # (a free page below the list)
    except SaError as e:
        return f"device error: {e}"
    if os.environ.get("SA_DC_TRACE"):
        tp = os.environ["SA_DC_TRACE"]
        np.asarray(sim.trace, np.uint64).reshape(-1, 10).tofile(tp)
        with open(tp + ".idx", "w") as f:
            f.write(f"0 {len(sim.trace)} {name}\n")
        sim.trace = None
    # a prefill chunk's MoE pairs entered at S (the table's word 0, the grouping's
    # first used pair; docs/moe_prefill_design.md §4.5): the records of the pairs
    # below S ([2 P_max, H] f32, rows below 2 S) are not written, and not compared
    if scaled:
        pmax = len(scaled)
        tb = {probe.val(v)[1] for (v, _e) in scaled}
        if len(tb) == 1:
            tb = tb.pop()
            o0 = min(o for o, _n, et, w in regions[tb] if not w and et in ("i32", "i64"))
            s0 = int(np.frombuffer(bytes(bufs[tb][o0:o0 + 4]), np.int32)[0])
            if os.environ.get("SA_DC_VERBOSE"):
                print(f"pairs entered at S = {s0} (table b{tb}@{o0}, P_max {pmax})")
            for b, regs in regions.items():
                for o, n, et, w in regs:
                    if w and et == "f32" and n % (8 * pmax) == 0 and b != tb:
                        k = 2 * s0 * (n // (2 * pmax))
                        want[b][o:o + k] = sim.ddr_read(phys[b] + o, k).tobytes()
    bad = []
    for b, regs in regions.items():
        got = sim.ddr_read(phys[b], len(bufs[b])).tobytes()
        for o, n, et, w in regs:
            g, x = got[o:o + n], bytes(want[b][o:o + n])
            if g != x:
                if et == "f32":
                    gv, xv = np.frombuffer(g, np.float32), np.frombuffer(x, np.float32)
                    if os.environ.get("SA_DC_DUMP"):          # (the two results, to look at the differences)
                        np.savez(os.environ["SA_DC_DUMP"], got=gv, want=xv)
                    k = int(np.argmax(gv.view(np.uint32) != xv.view(np.uint32)))
                    bad.append(f"b{b}@{o} f32[{n // 4}]: {int(np.sum(gv.view(np.uint32) != xv.view(np.uint32)))} "
                               f"differ, first [{k}] {gv[k]!r} vs {xv[k]!r}")
                else:
                    gv, xv = np.frombuffer(g, O.NP[et]), np.frombuffer(x, O.NP[et])
                    k = int(np.argmax(gv != xv))
                    bad.append(f"b{b}@{o} {et}[{len(gv)}]: {int(np.sum(gv != xv))} differ, first [{k}] {gv[k]} vs {xv[k]}")
    # and nothing else: the rest of the bindings' pages as they were (a write
    # outside the stores' regions clobbers live data next to them at run time)
    for b in sorted(bufs):
        n = -(-len(bufs[b]) // 4096) * 4096
        got = np.frombuffer(sim.ddr_read(phys[b], n).tobytes(), np.uint8)
        exp = np.zeros(n, np.uint8)
        exp[:len(want[b])] = np.frombuffer(bytes(want[b]), np.uint8)
        # (a store's DMA moves whole 8-byte words: its region rounded out to 8
        # bytes is its own; IREE aligns every allocation to at least 16)
        own = np.zeros(n, bool)
        for o, m, _, w in regions.get(b, []):
            if w:
                own[o // 8 * 8:-(-(o + m) // 8) * 8] = True
        diff = np.nonzero((got != exp) & ~own)[0]
        if len(diff):
            bad.append(f"b{b}: {len(diff)} bytes written outside the stores' regions, at {diff[0]}..{diff[-1]}")
    return "; ".join(bad) if bad else "OK"


def target_config(path):
    """The integer fields of the dispatch's #hal.executable.target config (d, spad_bytes, ...)."""
    text = open(path).read()
    m = re.search(r'<"sa", "[^"]*", \{([^}]*)\}>', text)
    return {k: int(v) for k, v in re.findall(r"(\w+) = (\d+) : i64", m.group(1))} if m else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sources")
    ap.add_argument("binaries")
    ap.add_argument("--d", type=int, help="default: the D the dispatches were compiled for")
    ap.add_argument("--t", type=int, default=16)
    ap.add_argument("--pos", type=int, help="the i64 scalars (the position) and the last element of i64 vectors "
                    "(default --t - 3; 0: rows with one key unmasked)")
    ap.add_argument("--skew", type=int, default=0, help="binding k's base at a page + skew * (k + 1) bytes")
    ap.add_argument("--dirty", action="store_true", help="local memories start with garbage, not zeros")
    ap.add_argument("--full-i8", action="store_true", help="int8 data over [-128, 127] (default [-127, 127], "
                    "the range of the frontend's own quantization)")
    ap.add_argument("--ids", help="comma-separated values of the bindings read as indices (MoE expert ids)")
    ap.add_argument("--rv", help="a directory with rvcode_host.so (rv_image.py): exports with RISC-V code only")
    ap.add_argument("--scores", help="a Top-k's scores: uniform, same, distinct or odd (MoE grouping)")
    ap.add_argument("numbers", nargs="*")
    args = ap.parse_args()
    global FULL_I8, POS, IDS, RV
    IDS = [int(v) for v in args.ids.split(",")] if args.ids else None
    RV = args.rv
    global SCORES
    SCORES = args.scores
    POS = args.pos
    FULL_I8 = args.full_i8
    global SKEW, DIRTY
    SKEW, DIRTY = args.skew, args.dirty
    # module_<function>$async_dispatch_<n>.mlir: numbered per function (a module
    # with prefill and main); numbers select "n" (any function) or "function:n"
    def fn_num(p):
        m = re.search(r"module_(.*)\$async_dispatch_(\d+)\.mlir$", os.path.basename(p))
        return (m.group(1), int(m.group(2))) if m else ("", int(re.findall(r"_(\d+)\.mlir$", p)[0]))
    srcs = sorted(glob.glob(os.path.join(args.sources, "*.mlir")), key=lambda p: (fn_num(p)[0] != "main", fn_num(p)))
    counts = {}
    for p in srcs:
        fn, n = fn_num(p)
        num = str(n) if fn in ("", "main") else f"{fn}:{n}"
        if args.numbers and str(n) not in args.numbers and num not in args.numbers:
            continue
        stem = os.path.basename(p)[:-len(".mlir")]
        bins = glob.glob(os.path.join(args.binaries, glob.escape(stem) + "_*.sadesc")) + \
            glob.glob(os.path.join(args.binaries, glob.escape(stem) + ".sadesc"))
        if not bins:
            res = "no binary"
        else:
            try:
                keep = O.load_dispatch(p)
                blob = open(bins[0], "rb").read()
                res = "OK"
                for site in range(call_sites(keep[2])):      # every call site's offsets
                    r = check(p, blob, args.d or target_config(p).get("d", 8), args.t, site=site)
                    if r != "OK":
                        res = f"call site {site}: {r}"
                        break
            except NotImplementedError as e:
                res = f"oracle: {e}"
        key = "OK" if res == "OK" else "UNSUPPORTED" if res == "UNSUPPORTED" else "FAIL"
        counts[key] = counts.get(key, 0) + 1
        keep = O.load_dispatch(p)
        f = keep[2]
        print(f"#{num:>4} {str(f.attributes['sym_name']).strip(chr(34)).split('_', 3)[-1][:44]:44s} {res}")
    print(" ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0 if set(counts) <= {"OK"} else 1


if __name__ == "__main__":
    sys.exit(main())
