# The control core's local memory in UltraRAM (T1)

Step T1 of the local memory plan adds an instruction and data memory for the PicoRV32 control core, behind the router of T0b (`docs/local_memory_t0b.md`).

T0b measured what such a memory is worth:
- From DDR, every instruction costs 26–27 cycles of AXI waiting.
- From a memory on the router, the core runs at its own CPI: 4.3 for a 32-bit ALU instruction, 3.8 for a 16-bit one, and 5.9 for PCPI.
- Plan A's generated code runs at 28–37 cycles per instruction from DDR (`riscv_backend_design.md` §9.12).

T1 is the hardware and its check (§1–2). T2 loads the decode functions there and calls them (§3): plan A's decode is then within 2–19% of the descriptor lists, from 20–101% with the code in DDR.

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

## 3. T2: the decode code in the local memory (2026-12-27)

Every generated export is position independent (`riscv_backend_design.md` §9.11 and the checks in `SahwToRiscv.cpp`): it uses no relocations, data or calls. The runtime copies each function into the local memory and calls it there, unchanged.

### 3.1 Runtime

- **The window.** `board_launcher.py` finds `lmemController` in the overlay's `.hwh` and passes `SA_BOARD_LMEM=<ARM address>:<bytes>:<core address>` (core address `0xC0020000`). The board transport maps it through `/dev/mem`: it is a PL window, not RAM. Overlays without the memory get no variable, and nothing changes.
- **Placement** (`sa_loader.c`, with `SA_RV=embedded`). When an executable is loaded, each export's code is copied to DDR as before. It is also written into the local memory, in word writes, while it fits. The export's code address then points there, so `RT_CALL` and plan B's tables (`RVS_CALL`) call the local copy with no other change.
- **What goes there.** Exports whose name holds `SA_RV_LMEM_SKIP` (default `prefill`) stay in DDR: decode's run every step, a prompt's once. `SA_RV_LMEM=0` turns placement off.
- **Fallback.** A function that does not fit stays in DDR. `SA_STATS` prints the split.

The decode working set, all of it in the local memory:

| | exports | bytes |
|---|---:|---:|
| SmolLM2-135M | 46 | 25,728 |
| Gemma-3-270M | 37 | 21,376 |
| Qwen3-0.6B | 45 | 34,112 |
| Llama-3.2-1B | 32 | 44,928 |

### 3.2 Board results

The `_s4f` bundles run on the `_lm128` overlay with the new `sa-llm-run` and launcher (`build/t2/<model>`). `board_run.py rvcode --embedded` runs every dispatch as generated code. It ran twice on each model: code in the local memory, then `SA_RV_LMEM=0` (code in DDR). `board_run.py llm` gives the lists on the same overlay.

All runs are bit-exact with the functional simulator in 17/17 decode steps, and the generated tokens are identical.

Decode, ms per step:

| | lists (`llm`) | plan A, code in DDR | plan A, code in the local memory | plan A / lists |
|---|---:|---:|---:|---|
| SmolLM2-135M | 27.7 | 55.6 | **33.0** | 2.01× → **1.19×** |
| Gemma-3-270M | 36.8 | 55.1 | **40.9** | 1.50× → **1.11×** |
| Qwen3-0.6B | 80.5 | 115.9 | **85.7** | 1.44× → **1.06×** |
| Llama-3.2-1B | 119.9 | 144.1 | **122.9** | 1.20× → **1.02×** |

`board_rvperf.py` (`compiler/tests/rv_perf.py`, one decode step, unit cycles in ms):

| | window, lists → plan A | gap (§9.12: code in DDR) | idle + starve added | core CPI (§9.12) | plan B loop, lists → plan A |
|---|---|---|---|---|---|
| SmolLM2-135M | 23.8 → 25.7 | +1.9 (+27.0) | +3.6 | 15.0 (29.8) | 23.7 → 25.9 |
| Qwen3-0.6B | 76.6 → 78.4 | +1.8 (+34.3) | +3.1 | 26.5 (37.5) | 78.3 → 80.4 |

- **The fetch latency was the gap.** The unit's work did not change, and neither did the instruction count (9.7–11.0 per command). The idle and starve time plan A adds fell from 31–53 ms per step to about 3.5 ms.
- **The remaining gap is about 2 ms per step.** The short commands cost the most: attention's P·V loop (`matmul_like_*xD`, +0.4–0.5 ms) and the norms and element-wise kernels (+0.1–0.2 ms each, 18–25 instructions per command). There the core still issues slower than the unit finishes a command.
- **With code in the local memory, the core is mostly waiting on the unit.** On Qwen3 it stalls 46 ms per step on a full queue and 13 ms on fences. CPI 26.5 includes those stalls; on the small kernels it is 9–13.
- **Prefill** stays in DDR: 25–45 KiB of decode leaves 85–105 KiB for prefill, but a prompt calls each of its exports once, and SmolLM2 has 845 of them.

### 3.3 Next

- **Plan B on the core with the code in the local memory** is within 3–9% of the lists (SmolLM2 25.9 against 23.7 ms, Qwen3 80.4 against 78.3) with no ARM in the decode loop. This makes the core's own decode loop (`riscv_backend_design.md` §7) a practical path.
- **Shorter commands** for the P·V loop and the norms are what is left of plan A's gap (§9.12).
- **One overlay** (2026-12-27, `multirow_gemv_design.md` §4.10): MR = 2 with the 128 KiB local memory. T2's results hold there: Llama 123.1 ms, Qwen3 86.1 ms per step with the code in the local memory.
- The other local memory uses (`docs/local_memory_planning.md`: data, the two-row variants, prefill's hot exports) are open.
