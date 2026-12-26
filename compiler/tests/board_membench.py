#!/usr/bin/env python3
"""Core microbenchmark on the board (docs/local_memory_t0b.md; the ITCM plan's
T0b): firmware/membench runs kernels of 10 instructions per iteration with
the code in the program BRAM and in DDR, word loads and stores to both, and
PCPI instructions, and reports cycles per instruction. On the AXI core
(picorv32_axi) the BRAM is behind the AXI interconnect; on the native core
(rtl/pico/pico_native.v, overlays *_pn) it is on the router's port, and the
router's counters split each run into local accesses, AXI accesses and the
cycles spent waiting on AXI.

    python3 board_membench.py [--bit picorv32.bit] [--fw membench_fw.bin] [--iters 4096] [--repeat 3]
        [--json membench_board.json]
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pynq import allocate  # noqa: E402
from pynq_matmul import MatmulOverlay  # noqa: E402

MB = 0x1F00                 # firmware/membench/membench_fw.c MB_*
MB_STATUS, MB_DDR, MB_ITERS, MB_ROUTER, MB_NTESTS, MB_RES = 0x00, 0x04, 0x08, 0x0C, 0x10, 0x20
DONE = 0x600D600D
ROUTER_ID = 0x7C0B0001
TESTS = ["ALU 32-bit, code BRAM", "ALU 32-bit, code DDR", "ALU 16-bit, code BRAM", "ALU 16-bit, code DDR",
         "load BRAM", "load DDR", "store BRAM", "store DDR", "PCPI, code BRAM", "PCPI, code DDR",
         "load DDR, code DDR"]


def run_once(mm, phys, iters, timeout):
    mm.reset.write(1)
    for w in range(64):
        mm.bram.write(MB + 4 * w, 0)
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
        w = [mm.bram.read(MB + MB_RES + 20 * t + 4 * i) for i in range(5)]
        rows.append(dict(test=TESTS[t] if t < len(TESTS) else str(t), cycles=w[0], instret=w[1],
                         local=w[2], axi=w[3], axi_wait=w[4]))
    router = mm.bram.read(MB + MB_ROUTER)
    mm.reset.write(1)
    return router, rows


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
    buf = allocate(shape=(65536,), dtype="u1")
    try:
        runs = []
        for _ in range(args.repeat):
            router, rows = run_once(mm, buf.physical_address, args.iters, args.timeout)
            runs.append(rows)
    finally:
        buf.freebuffer()
    native = router == ROUTER_ID
    print(f"overlay {os.path.basename(os.path.dirname(os.path.abspath(args.bit)))}: "
          f"{'native core, router ' + hex(router) if native else 'AXI core'}; RISC-V {mm.riscv_hz / 1e6:.0f} MHz, "
          f"{args.iters} iterations x 10 instructions, {args.repeat} runs (the last shown)")
    print(f"{'test':24s} {'cycles':>9s} {'instr':>7s} {'CPI':>7s}" + (f" {'local':>7s} {'AXI':>7s} {'AXI wait':>9s} {'wait/AXI':>8s}" if native else ""))
    for r in runs[-1]:
        cpi = r["cycles"] / max(r["instret"], 1)
        line = f"{r['test']:24s} {r['cycles']:9d} {r['instret']:7d} {cpi:7.2f}"
        if native:
            line += f" {r['local']:7d} {r['axi']:7d} {r['axi_wait']:9d} {r['axi_wait'] / max(r['axi'], 1):8.1f}"
        print(line)
    spread = max(abs(a["cycles"] - b["cycles"]) / max(b["cycles"], 1) for a, b in zip(runs[0], runs[-1]))
    print(f"run-to-run spread {100 * spread:.1f}%")
    json.dump(dict(router=router, native=native, iters=args.iters, riscv_hz=mm.riscv_hz, runs=runs),
              open(args.json, "w"), indent=1)
    ok = len(runs[-1]) == len(TESTS) and all(r["instret"] > 10 * args.iters for r in runs[-1])
    print(f"membench {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
