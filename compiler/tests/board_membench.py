#!/usr/bin/env python3
"""Core microbenchmark on the board (docs/local_memory_t0b.md; the ITCM plan's
T0b): firmware/membench runs kernels of 10 instructions per iteration with
the code in the program BRAM and in DDR, word loads and stores to both, and
PCPI instructions, and reports cycles per instruction. On the AXI core
(picorv32_axi) the BRAM is behind the AXI interconnect; on the native core
(rtl/pico/pico_native.v, overlays *_pn) it is on the router's port, and the
router's counters split each run into local accesses, AXI accesses and the
cycles spent waiting on AXI. With the router's local memory (overlays *_lm<KiB>,
the ITCM plan's T1, docs/local_memory_t1.md) five more tests run from it; the
ARM writes 64 words into it through lmemController first and checks the sum
the core computed and the words the core wrote back.

    python3 board_membench.py [--bit picorv32.bit] [--fw membench_fw.bin] [--iters 4096] [--repeat 3]
        [--json membench_board.json]
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pynq import MMIO, allocate  # noqa: E402
from pynq_matmul import MatmulOverlay  # noqa: E402

MB = 0x1F00                 # firmware/membench/membench_fw.c MB_*
MB_STATUS, MB_DDR, MB_ITERS, MB_ROUTER, MB_NTESTS = 0x00, 0x04, 0x08, 0x0C, 0x10
MB_LM_SUM, MB_LMEM, MB_LMEM_BYTES = 0x14, 0x18, 0x1C
RES = 0x1000                # program BRAM offset of the results (membench_fw.c MB_RES)
DONE = 0x600D600D
TESTS = ["ALU 32-bit, code BRAM", "ALU 32-bit, code DDR", "ALU 16-bit, code BRAM", "ALU 16-bit, code DDR",
         "load BRAM", "load DDR", "store BRAM", "store DDR", "PCPI, code BRAM", "PCPI, code DDR",
         "load DDR, code DDR", "ALU 32-bit, code LMEM", "ALU 16-bit, code LMEM", "PCPI, code LMEM",
         "load LMEM", "store LMEM"]
LM_ARM = 0x10000            # the ARM's 64 words in the local memory; the core's complements at + 0x100
PATTERN = [(0x12340000 + i * 0x01010101) & 0xFFFFFFFF for i in range(64)]


def lmem_window(bit):
    """(ARM physical address, bytes) of lmemController from the .hwh, or None."""
    try:
        hwh = open(os.path.splitext(bit)[0] + ".hwh").read()
    except OSError:
        return None
    for m in re.finditer(r'<MEMRANGE [^>]*>', hwh):
        r = m.group(0)
        if 'INSTANCE="pico_processor_0_lmemController"' in r:
            lo = int(re.search(r'BASEVALUE="(0x[0-9A-Fa-f]+)"', r).group(1), 16)
            hi = int(re.search(r'HIGHVALUE="(0x[0-9A-Fa-f]+)"', r).group(1), 16)
            return lo, hi - lo + 1
    return None


def run_once(mm, phys, iters, timeout, lm):
    mm.reset.write(1)
    for w in range(64):
        mm.bram.write(MB + 4 * w, 0)
    for w in range(80):
        mm.bram.write(RES + 4 * w, 0)
    if lm is not None:
        for i, v in enumerate(PATTERN):
            lm.write(LM_ARM + 4 * i, v)
            lm.write(LM_ARM + 0x100 + 4 * i, 0)
    mm.bram.write(MB + MB_DDR, phys)
    mm.bram.write(MB + MB_ITERS, iters)
    t0 = time.perf_counter()
    mm.reset.write(0)
    while mm.bram.read(MB + MB_STATUS) != DONE:
        if time.perf_counter() - t0 > timeout:
            mm.reset.write(1)
            raise TimeoutError(f"membench not done after {timeout} s (status {mm.bram.read(MB + MB_STATUS):#x})")
    n = mm.bram.read(MB + MB_NTESTS)
    rows = []
    for t in range(n):
        w = [mm.bram.read(RES + 20 * t + 4 * i) for i in range(5)]
        rows.append(dict(test=TESTS[t] if t < len(TESTS) else str(t), cycles=w[0], instret=w[1],
                         local=w[2], axi=w[3], axi_wait=w[4]))
    router = mm.bram.read(MB + MB_ROUTER)
    lmcheck = None
    if lm is not None:
        back = [lm.read(LM_ARM + 0x100 + 4 * i) for i in range(64)]
        lmcheck = dict(core_sum=mm.bram.read(MB + MB_LM_SUM), arm_sum=sum(PATTERN) & 0xFFFFFFFF,
                       back_bad=sum(b != (~v & 0xFFFFFFFF) for b, v in zip(back, PATTERN)),
                       lmem=mm.bram.read(MB + MB_LMEM), lmem_bytes=mm.bram.read(MB + MB_LMEM_BYTES))
    mm.reset.write(1)
    return router, rows, lmcheck


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bit", default=os.path.join(HERE, "picorv32.bit"))
    ap.add_argument("--fw", default=os.path.join(HERE, "membench_fw.bin"))
    ap.add_argument("--iters", type=int, default=4096)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--json", default=os.path.join(HERE, "membench_board.json"))
    args = ap.parse_args()
    mm = MatmulOverlay(args.bit, args.fw)
    win = lmem_window(args.bit)
    lm = MMIO(win[0], win[1]) if win else None
    buf = allocate(shape=(65536,), dtype="u1")
    try:
        runs, checks = [], []
        for _ in range(args.repeat):
            router, rows, lmcheck = run_once(mm, buf.physical_address, args.iters, args.timeout, lm)
            runs.append(rows)
            checks.append(lmcheck)
    finally:
        buf.freebuffer()
    native = (router & 0xFFFFFFF0) == 0x7C0B0000
    print(f"overlay {os.path.basename(os.path.dirname(os.path.abspath(args.bit)))}: "
          f"{'native core, router ' + hex(router) if native else 'AXI core'}; RISC-V {mm.riscv_hz / 1e6:.0f} MHz, "
          f"{args.iters} iterations x 10 instructions, {args.repeat} runs (the last shown)"
          + (f"; local memory {win[1] // 1024} KiB at ARM {win[0]:#x}" if win else ""))
    print(f"{'test':24s} {'cycles':>9s} {'instr':>7s} {'CPI':>7s}" + (f" {'local':>7s} {'AXI':>7s} {'AXI wait':>9s} {'wait/AXI':>8s}" if native else ""))
    for r in runs[-1]:
        cpi = r["cycles"] / max(r["instret"], 1)
        line = f"{r['test']:24s} {r['cycles']:9d} {r['instret']:7d} {cpi:7.2f}"
        if native:
            line += f" {r['local']:7d} {r['axi']:7d} {r['axi_wait']:9d} {r['axi_wait'] / max(r['axi'], 1):8.1f}"
        print(line)
    spread = max(abs(a["cycles"] - b["cycles"]) / max(b["cycles"], 1) for a, b in zip(runs[0], runs[-1]))
    print(f"run-to-run spread {100 * spread:.1f}%")
    lm_ok = True
    if lm is not None:
        c = checks[-1]
        lm_ok = all(c is not None and c["core_sum"] == c["arm_sum"] and c["back_bad"] == 0 and c["lmem_bytes"] == win[1]
                    for c in checks)
        print(f"local memory: core at {c['lmem']:#x}, {c['lmem_bytes']} bytes; core's sum of the ARM's words "
              f"{c['core_sum']:#010x} (expected {c['arm_sum']:#010x}), words read back wrong: {c['back_bad']} "
              f"-> {'OK' if lm_ok else 'MISMATCH'}")
    json.dump(dict(router=router, native=native, iters=args.iters, riscv_hz=mm.riscv_hz, runs=runs,
                   lmem=checks[-1], lmem_window=win), open(args.json, "w"), indent=1)
    ntests = 16 if lm is not None else 11
    ok = lm_ok and len(runs[-1]) == ntests and all(r["instret"] > 10 * args.iters for r in runs[-1])
    print(f"membench {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
