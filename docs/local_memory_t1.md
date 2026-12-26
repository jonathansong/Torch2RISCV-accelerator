# The control core's local memory in UltraRAM (T1)

Step T1 of the local memory plan adds an instruction and data memory for the PicoRV32 control core, behind the router of T0b (`docs/local_memory_t0b.md`).

T0b measured what such a memory is worth:
- From DDR, every instruction costs 26–27 cycles of AXI waiting.
- From a memory on the router, the core runs at its own CPI: 4.3 for a 32-bit ALU instruction, 3.8 for a 16-bit one, and 5.9 for PCPI.
- Plan A's generated code runs at 28–37 cycles per instruction from DDR (`riscv_backend_design.md` §9.12).

T1 is the hardware and its check. Loading the decode functions and calling them there is T2.

## 1. Design

```
picorv32 ── router ─┬─ 0xC000_0000  8 KiB program BRAM (port A)            1 cycle
                    ├─ 0xC000_8000  counters (16 words)
                    ├─ 0xC002_0000  local memory, 64 or 128 KiB UltraRAM    LMEM_LAT cycles (1)
                    │               (pico_lmem, port A)
                    └─ else         adapter → AXI → DDR (HPC1), CSRs
ARM ── psAxiInterconnect ─┬─ 0xA001_0000  psBramController → program BRAM port B (unchanged)
                          ├─ 0xA002_0000  interrupt controller (unchanged)
                          └─ 0xA004_0000  lmemController (axi_bram_ctrl) → local memory port B
```

- **Memory.**
  - `rtl/pico/pico_lmem.v` is an `xpm_memory_tdpram` with `MEMORY_PRIMITIVE "ultra"`, true dual port on one clock, 32-bit words and byte write enables.
  - 128 KiB takes 8 of the device's 64 UltraRAMs, because each UltraRAM holds 4K words of 32 bits as used here.
  - UltraRAM requires `no_change` write mode on both ports and at least one register stage on reads. The router does not use read data on writes.
- **One clock, no crossing.** Port A runs on the core's clock. Port B runs on the ARM side's `s_axi_aclk`, which in this overlay is the same `pl_clk0` as `riscv_clk`. UltraRAM needs a common clock, so this must stay true.
- **Router (`pico_native` version 2).**
  - Parameters `LMEM_BASE` (`0xC0020000`), `LMEM_BYTES` (0: none) and `LMEM_LAT`.
  - A read waits `LMEM_LAT` cycles; a write is answered after one.
  - Counters 8–12: base, size, local memory accesses, instruction fetches from it, and `LMEM_LAT`.
  - Firmware detects the memory with the ID `0x7C0B0002` and counter 9.
- **ARM side.**
  - `lmemController` is an `axi_bram_ctrl` (AXI4, 32-bit) on a third port of `psAxiInterconnect`.
  - The memory appears at `0xA0040000` for its full size.
  - The core's view and the ARM's view are separate address spaces: no device-visible address points into the local memory. The accelerator's DMA cannot reach it.
- **No initial contents.** UltraRAM is not initialised by the bitstream. The loader writes it before the core uses it.
- **Build.** `build_bitstream.sh ... -pico_native 1 -pico_lmem 128` (config suffix `_lm128`; 64 is also accepted).

## 2. Verification

**Simulation.** The system testbench runs the real XPM UltraRAM model (`xelab -L xpm`) with `make sim PICO_NATIVE=1 SIM_LMEM=131072 [SIM_LMEM_LAT=1|2]`.

`firmware/membench` adds five tests on the local memory:
- it copies its kernels into the memory and runs ALU 32-bit, ALU 16-bit and PCPI from there;
- it loads and stores data in the memory;
- before the run the testbench writes 64 words through port B, as the ARM does. The core sums them and writes their complements, which the testbench reads back through port B.

Cycles per instruction in the testbench (CPU DDR read latency 26):

| kernel | BRAM (router) | local memory, latency 1 | local memory, latency 2 | DDR |
|---|---|---|---|---|
| ALU, 32-bit encodings | 4.29 | 4.30 | 5.39 | 32.6 |
| ALU, 16-bit encodings | 3.80 | 3.80 | 4.40 | 19.3 |
| PCPI | 5.88 | 5.88 | 6.18 | 32.6 |
| load | 6.66 | 6.67 | 7.46 | 27.3 |

Results of these runs:
- The port B words and the core's sum and complements agree.
- With `SIM_LMEM=0` the testbench still passes, and so do `rt`, `gemm` and `rvb` with the memory present.
- With one cycle of latency, the local memory is exactly as fast as the BRAM. A second cycle costs 0.6–1.1 cycles per instruction.

**Board.** `compiler/tests/board_membench.py` on the `_lm128` overlay finds `lmemController` in the `.hwh`. It writes the 64 words through the ARM window, runs the tests and checks the sum and the words read back.

**The overlay** `d16_100mhz_w128_p6_gemv2_np4_m3hp0_rvhpc1_hp250_pn_lm128` (2026-12-26):
- timing: WNS +0.414 ns, WHS +0.010 ns;
- resources: 101,577 LUTs (+232 over `_pn`), CLB 99.32%, 138 BRAM tiles (unchanged), 8 UltraRAMs (12.5%).

**membench on the board** (100 MHz, 4096 iterations, spread 1.4%; `build/t1/membench_lm128.json`):

| kernel | program BRAM | local memory | DDR |
|---|---|---|---|
| ALU, 32-bit encodings | 4.30 | 4.30 | 31.6 |
| ALU, 16-bit encodings | 3.80 | 3.80 | 19.4 |
| PCPI | 5.90 | 5.90 | 32.7 |
| load | 6.70 | 6.70 | 26.9 |
| store | 6.70 | 6.70 | 22.7 |

- The local memory runs at exactly the BRAM's CPI, as in simulation, with no AXI access during its tests.
- The core read the 64 words the ARM wrote through `0xA0040000` (sum `0x74e7e7e0` as expected). The ARM read back all 64 complements the core wrote.

**Regression** (SmolLM2, the `_s4f` bundle on the `_lm128` overlay, `build/t1/smollm2c_results`):
- llm: 27.7 ms per step, bit-exact 17/17;
- plan A (`rvcode --embedded`, code still in DDR): 55.6 ms per step, bit-exact 17/17.

These are the `_pn` overlay's numbers (27.8 and 55.5): the router's version 2 changes nothing until code is placed in the local memory (T2).

## 3. Next: T2, the decode code in the local memory

Every generated export is position independent (`riscv_backend_design.md` §9.11 and the checks in `SahwToRiscv.cpp`): it uses no relocations, data or calls. The runtime can therefore copy each function into the local memory and call it there, unchanged.

The decode working set after kernel sharing is 20–41 KiB per model (§9.11), so it fits 64 KiB, and 128 KiB leaves room for prefill and the two-row variants.

T2 needs:
- a placement table: which exports go to the local memory, and their addresses;
- `RT_CALL` and the rvsched tables pointing at the local copies;
- a fallback to DDR when the overlay has no memory or a function does not fit;
- a test that runs the same function from two addresses and checks the results are bit-identical.
