# PicoRV32 on its native interface: the router and the BRAM bypass (T0b)

Step T0b of the local memory plan (an instruction memory, or ITCM, for the control core) checks two things before any URAM is added:
- that PicoRV32 can run on its native memory interface behind an address router, with nothing else changed;
- what the AXI path itself costs the core.

Plan A on the stage 4 overlay (`riscv_backend_design.md` §9.12) motivates the plan: the core issues about one command per 300 cycles, because every instruction is fetched uncached from DDR.

## 1. Hardware

`rtl/pico/pico_native.v` replaces the `picorv32_axi` IP in the `pico_processor` hierarchy. It is a module reference that keeps the cell name `picorv32`. Build it with `build_bitstream.sh ... -pico_native 1`; the configuration suffix is `_pn`.

```
picorv32 (native mem_*) ── router ─┬─ 0xC000_0000–0xC000_1FFF  program BRAM port A (1-cycle reads)
                                   ├─ 0xC000_8000–0xC000_801F  router counters
                                   └─ everything else          picorv32_axi_adapter → mem_axi → interconnect → DDR (HPC1), CSRs
PCPI unchanged; ARM side (psBramController on port B, 0xA001_0000) unchanged.
```

- **Same core.** The core is the same `picorv32` source as the IP, with the overlay's parameters: compressed ISA, MUL, DIV, PCPI, reset at `0xC0000000`, stack at `0xC0002000`. rt_fw, the mailbox, the performance counter area and every bundle keep working unchanged.
- **No AXI path to the BRAM.**
  - `riscvBramController` is removed, and the interconnect has two master ports instead of three.
  - The program BRAM is not in `picorv32/mem_axi`'s address space any more.
- **One transaction at a time.**
  - A local access raises `bram_en` once and answers on the next cycle.
  - The adapter sees `mem_valid` only for addresses outside the local windows.
  - This handles PicoRV32's back-to-back second half-word fetch, in which `mem_valid` stays high with a new address.
- **Counters** (32 bits; read at `0xC0008000 + 4i`, any write clears them):

  | i | counter |
  |---|---|
  | 0 | local accesses |
  | 1 | local instruction fetches |
  | 2 | AXI accesses |
  | 3 | AXI instruction fetches |
  | 4 | cycles waiting on AXI |
  | 5 | cycles waiting on AXI for instruction fetches |
  | 6 | free-running cycles |
  | 7 | ID `0x7C0B0001` |

  Firmware detects the router by reading the ID. On the AXI core the address is unmapped, and the read returns something else.

  This describes the router's version 1, which is what the T0b overlay `..._pn` contains. Version 2 (ID `0x7C0B0002`) widens the counter window to 16 words and adds the local memory (`docs/local_memory_t1.md`).

## 2. Simulation

The system testbench `firmware/sim/tb_system.v` takes `PICO_NATIVE` (in a firmware directory, run `make sim PICO_NATIVE=1`). The core is then `pico_native`, and the program BRAM sits on its port with one cycle of read latency. In this mode, any BRAM access that reaches the AXI model is an error.

Every system test passes with the native core:
- `rt` (RING_TEST, rt_fw v7);
- `gemm`, `desc_run`, `bwtest`, `vector`, `matmul_insn`;
- `rvb` (RVB_TEST: a real decode dispatch over PCPI, code in BRAM or in DDR with 40 cycles of latency).

The testbench's AXI BRAM model answers in a cycle or two, so the simulated cycle counts hardly differ between the two cores. The cost of the AXI path appears only on the board.

## 3. The microbenchmark

`firmware/membench` copies its kernels (`bench.S`) to DDR and runs each one twice: from the BRAM and from that DDR copy. The kernels are position independent, like the generated code. Each iteration has 8 work instructions, an `addi` and a `bnez`. The firmware records cycles and instructions retired, plus the router's counters on the native core.

To run it on the board: `compiler/tests/board_membench.py` (the overlay, `pynq_matmul.py`, `membench_fw.bin` next to it). Results are in `build/t0b/`.

**Ablations A and B: the overlay of record (AXI core), 100 MHz, 4096 iterations.** Run-to-run spread is 0.0%. Cycles per instruction:

| kernel | code in BRAM, through AXI (B) | code in DDR, HPC1 (A) |
|---|---|---|
| 8 × ALU, 32-bit encodings | 16.0 | 31.6 |
| 8 × ALU, 16-bit encodings | 10.1 | 19.4 |
| 8 × `lw` from the BRAM | 26.5 | |
| 8 × `lw` from DDR | 38.7 | 54.5 |
| 8 × `sw` to the BRAM / to DDR | 26.4 / 34.4 | |
| 8 × PCPI (`mat_status`) | 15.7 | 32.7 |

- **About half of a DDR fetch is the AXI path itself.**
  - A 32-bit instruction costs about 16 cycles from the BRAM through the interconnect and `axi_bram_ctrl`, against about 32 from DDR.
  - With zero-wait memory, PicoRV32 takes about 4 cycles per instruction; the testbench's model gives 4.3.
  - So roughly 12 cycles of every BRAM fetch, and so of every rt_fw instruction, are AXI handshakes. A data access through AXI costs about as much.
- **16-bit encodings help when fetches are slow.** One fetch serves two compressed instructions, which cuts the fetch-bound CPI by about 40%. Most of the generated code is compressed.
- **PCPI itself is cheap.** A `mat_status` costs no more than an ALU instruction; the time goes to the fetch.

**Ablation C: the native core (overlay `d16_100mhz_w128_p6_gemv2_np4_m3hp0_rvhpc1_hp250_pn`, 2026-12-26).**

The overlay of record changes only in the processor hierarchy:
- setup WNS +0.458 ns (record: +0.474), hold WHS +0.010 ns;
- 101,345 LUTs (+930: the router, its counters and the adapter, minus `riscvBramController` and one interconnect port), 69,650 registers, CLB 98.94%;
- BRAM and URAM unchanged.

The same microbenchmark, cycles per instruction:

| kernel | A: code in DDR | B: code in BRAM, through AXI | C: code in BRAM, native | B / C |
|---|---|---|---|---|
| 8 × ALU, 32-bit encodings | 31.6 | 16.0 | **4.30** | 3.7× |
| 8 × ALU, 16-bit encodings | 19.4 | 10.1 | **3.80** | 2.7× |
| 8 × `lw` from the BRAM | | 26.5 | **6.70** | 4.0× |
| 8 × `sw` to the BRAM | | 26.4 | **6.70** | 3.9× |
| 8 × `lw` / `sw` to DDR (code in BRAM) | | 38.7 / 34.4 | 26.9 / 22.7 | |
| 8 × PCPI (`mat_status`) | 32.7 | 15.7 | **5.90** | 2.7× |

- **The native BRAM reaches the core's own CPI.**
  - From the BRAM on the router, a 32-bit ALU instruction takes 4.30 cycles, a load or store 6.7, and a PCPI instruction 5.9.
  - These are the testbench's numbers to the cycle: one cycle per local access, and the core's multi-cycle state machine does the rest.
  - The AXI path to the same BRAM cost 3–4× more.
- **The DDR path is unchanged.**
  - Code in DDR costs the same on both cores (31.6, 19.4 and 32.7 cycles), so the adapter adds nothing.
  - The router's counters show what one DDR access costs: 26–27 cycles of AXI waiting, whether it is a fetch or a load. A store waits about 21 cycles.
- **Data accesses to DDR got cheaper with the code local**, because the loop's own fetches no longer go through AXI: 38.7 → 26.9 cycles per load, and 34.4 → 22.7 per store.
- **The two cores give the same results.** The firmware and every bundle run unchanged.

**Models on the native overlay.** The `deploy_hfgen_*c_s4f` bundles were copied unchanged except for the bitstream (`*_pn` on the board). Logs and `rvperf_*` files are in `build/t0b/`. Decode, ms per step, record overlay → native overlay:

| | `llm` (lists) | plan A (`rvcode --embedded`) | plan B loop, lists | plan B loop, S4 code |
|---|---|---|---|---|
| SmolLM2-135M | 27.7 → 27.8, bit-exact | 60.2 → **55.5**, bit-exact | 24.2 → 23.8 | 50.4 → 48.3 |
| Qwen3-0.6B | 80.6 → 80.5, bit-exact | 120.4 → **115.9**, bit-exact | 79.8 → 78.3 | 113.5 → 110.4 |

- **The lists are unchanged.** The descriptor path does not use the core's memory interface.
- **Plan A gains 4–5 ms per step.**
  - The generated code is still fetched from DDR, so the gain comes from rt_fw itself.
  - rt_fw's call loop and per-dispatch setup now run from the BRAM at about 4 cycles per instruction instead of 16.
  - The per-dispatch windows of `rv_perf.py` show the same: SmolLM2's S4 window goes from 51.5 to 48.3 ms and Qwen3's from 111.5 to 108.5 ms. The core's CPI over the generated code stays at 28–37.

What this means for plan A:
- Its generated code runs at about 25–30 cycles per instruction from DDR (`riscv_backend_design.md` §9.12). From a local memory on this router it would run at about 4–6.
- That is the 5–7× that §9.10 and §9.12 assumed, now measured on the board.

## 4. What follows

- **T1 (the instruction memory):** URAM behind the same router, with ARM access through a second `axi_bram_ctrl` port.
- **T2 (loading):** the runtime copies each decode function, which is position independent (§9.11), into the instruction memory and calls it there.

Ablation C measures the fetch cost such a memory would have: a local fetch of one cycle plus the core's own CPI.
