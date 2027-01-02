#!/usr/bin/env python3
"""The high DDR pool from the CPU side (docs/ddr_addressing_d0.md, D0-A): the two
u-dma-buf devices' physical ranges, then patterns written through /dev/udmabuf1
and read back, with a signature in /dev/udmabuf0 that must not change (no
aliasing of the high pool onto the low one from the ARM). Run as root on the
board, with nothing using the pools. A CPU test only: the PL's reads and writes
of the high DDR need the M2a overlay (D2).

    sudo python3 accel_mem_high_check.py [--mb N]     (N: MiB of the high pool to test; default all)
"""
import argparse
import mmap
import os
import sys

import numpy as np


def info(name):
    d = f"/sys/class/u-dma-buf/{name}"
    if not os.path.isdir(d):
        return None
    rd = lambda a: open(os.path.join(d, a)).read().strip() if os.path.exists(os.path.join(d, a)) else "?"
    return {"phys": int(rd("phys_addr"), 16), "size": int(rd("size")), "sync_mode": rd("sync_mode"),
            "dma_coherent": rd("dma_coherent")}


def mapped(name, size):
    fd = os.open(f"/dev/{name}", os.O_RDWR | os.O_SYNC)
    m = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    os.close(fd)
    return m, np.frombuffer(m, dtype=np.uint64)


def mem_available():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) >> 10
    return -1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mb", type=int, default=0)
    args = ap.parse_args()
    lo, hi = info("udmabuf0"), info("udmabuf1")
    print(f"MemAvailable {mem_available()} MB")
    for n, i in (("udmabuf0", lo), ("udmabuf1", hi)):
        print(f"{n}: " + ("missing" if not i else
                          f"phys {i['phys']:#x}-{i['phys'] + i['size'] - 1:#x} ({i['size'] >> 20} MiB), "
                          f"sync_mode {i['sync_mode']}, dma_coherent {i['dma_coherent']}"))
    if not lo or not hi:
        return 1
    ok = True
    if hi["phys"] < 0x800000000 or hi["phys"] + hi["size"] > 0x880000000:
        print("FAIL: udmabuf1 is not in the high DDR (0x8_0000_0000-0x8_7FFF_FFFF)")
        ok = False
    if lo["phys"] + lo["size"] > 0x80000000:
        print("FAIL: udmabuf0 is not in the low 2 GiB")
        ok = False
    # the low pool's signature: 1 MiB at its start, middle and end
    m0, w0 = mapped("udmabuf0", lo["size"])
    n1m = (1 << 20) // 8
    spots = [0, (len(w0) // 2) & ~7, len(w0) - n1m]
    rng = np.random.default_rng(2027)
    sig = [rng.integers(0, 2**63, n1m, dtype=np.uint64) for _ in spots]
    for s, v in zip(spots, sig):
        w0[s:s + n1m] = v
    size = hi["size"] if not args.mb else min(hi["size"], args.mb << 20)
    m1, w1 = mapped("udmabuf1", size)
    chunk = (64 << 20) // 8                     # (64 MiB at a time: the board has little memory left)

    def pattern(k, a, b):
        idx = np.arange(a, b, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        return idx ^ np.uint64(0x5555AAAA5555AAAA) if k == 0 else ~idx

    for k in range(2):
        for a in range(0, len(w1), chunk):       # all written first, then all read back
            w1[a:a + chunk] = pattern(k, a, min(a + chunk, len(w1)))
        bad = sum(int(np.count_nonzero(w1[a:a + chunk] != pattern(k, a, min(a + chunk, len(w1)))))
                  for a in range(0, len(w1), chunk))
        print(f"udmabuf1 pattern {k}: {size >> 20} MiB written and read back, {bad} words differ")
        ok &= bad == 0
        for s, v in zip(spots, sig):
            if not np.array_equal(w0[s:s + n1m], v):
                print(f"FAIL: udmabuf0's signature at word {s} changed after the high writes")
                ok = False
    del w0, w1
    m0.close()
    m1.close()
    print(f"MemAvailable {mem_available()} MB")
    print("high pool CPU check PASS" if ok else "high pool CPU check FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
