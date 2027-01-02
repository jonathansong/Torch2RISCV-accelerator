# Future work

Status (2026-12-27). Written 2026-12-21 as a plan; items done since are marked so,
with their results. **W4A8 is not planned** (decided 2026-12-27; §1.1 is kept as the
record of the design).

Where the project stands:
- Release `v3.1-kv260` ([`results_v3.1.md`](results_v3.1.md)), on top of `v3.0-kv260`
  ([`results_v3.0.md`](results_v3.0.md): five models, all executables on the
  accelerator, bit-exact, served through llama.cpp and vLLM by `libsa_llm`):
  - **the 250 MHz read bridge and the 128 B / cycle GEMV** (§1.5, stages 1–4): decode
    ×1.36–1.80 for one sequence, logits unchanged;
  - **the multi-row GEMV** ([`multirow_gemv_design.md`](multirow_gemv_design.md)):
    two sequences per step share the weight stream, `decode2` at 1.69× one sequence's
    tokens per second for Llama-3.2-1B, 1.43× for Qwen3-0.6B;
  - **the control core's local memory** (§1.3, [`local_memory_t1.md`](local_memory_t1.md)):
    plan A's generated code within 2–19% of the descriptor lists;
  - **plan B over two sequences** ([`riscv_backend_design.md`](riscv_backend_design.md)
    §7.3): the PicoRV32 runs `decode2`'s loop; buffer copies run on the accelerator.
- Overlay of record: `d16_100mhz_w128_p6_gemv2_mr2_np4_m3hp0_rvhpc1_hp250_pn_lm128_pcpi_rp`.
  It uses 105,597 LUTs (90.2%) and 99.86% of the CLBs: there is little room for new
  hardware on this device.
- Cross-operator fusion is closed ([`fusion_design.md`](fusion_design.md) §7): what
  is left is worth a few percent at most.

With W4A8 dropped and the device nearly full, the remaining levers are the rest of
a step beyond the weight stream (per-command overhead, the VE, scheduling), serving
more than one sequence, the missing functions (MoE prefill, new model families),
and the engineering around the compiler. This note lists them with their expected
gain, cost and first step, and proposes an order (§5).

## 1. Performance

| Item | Expected gain | Effort | Basis |
|---|---|---|---|
| ~~250 MHz read bridge + 128 B / cycle GEMV~~ (§1.5) | **done 2026-12-22**: decode ×1.36–1.80 on the board (model ×1.39–1.75), logits unchanged | | §1.5 |
| ~~Multi-row GEMV (two sequences per step)~~ | **done 2026-12-27**: `decode2` 1.43–1.69× one sequence's tokens/s; MR = 4 estimated at 2.0–2.9× but does not fit the LUTs | | [`multirow_gemv_design.md`](multirow_gemv_design.md) |
| ~~W4A8 weights~~ | **not planned** (2026-12-27); was decode ×1.48 (Qwen3, model) | | §1.1 |
| ~~MoE: one kernel over a layer's k experts~~ | **done 2026-12-31** (K1–K3, on by default): with T1, Granite's decode step 77.6 → 61.3 ms on the board, bit-exact | | [`moe_small_items_design.md`](moe_small_items_design.md) §8 |
| ~~MoE: the Top-k calls~~ | **T1 done 2026-12-31** (the code in the local memory); T2 (the calls inside the batch) optional | | [`moe_small_items_design.md`](moe_small_items_design.md) §4, §8.1 |
| ~~PicoRV32 instruction memory~~ | **done 2026-12-27** (128 KiB UltraRAM): plan A within 2–19% of the lists, from 20–101% | | [`local_memory_t1.md`](local_memory_t1.md) |
| Index-carrying max reduction (argmax on the accelerator) | the core's per-row argmax scan, 1–2 ms per step in plan B, growing with the rows | days (RTL + compiler) | [`riscv_backend_design.md`](riscv_backend_design.md) §7.1, §7.3 |
| H2 / LD command pipelining | ×1.04–1.05 alone (before stage 4; rerun on its traces, §1.4) | medium | `generality_implementation_plan.md` §17.6 |
| Command scheduling and prefill tile choice in the compiler (§1.4) | not known; the H2 what-if suggests a few percent | what-if first (days) | [`k2b_gemv_design.md`](k2b_gemv_design.md) §8.1 |

### 1.1 W4A8

**Not planned (2026-12-27).** The design below is kept as a record.

Decode is weight-streaming bound, so halving the bytes per step is the only lever
close to 2×. Llama-3.2-1B's weights go from 1.24 GB to about 0.65 GB.

Order of work, each step gated on the previous one:
1. **Quality on the host.** A W4A8 checkpoint (GPTQ / AWQ-style, per-group
   scales) through `quality_eval.py` against fp32, on the same protocol as the W8A8
   tables (2 × 2048 WikiText-2 tokens, board-style KV cache). Go on only if top-1
   and KL stay close to W8A8.
2. **Numeric contract.** Int4 weights unpacked to int8 in the GEMV path. Per-group
   scales need a K split with a rescale per group, or per-channel int4 if the
   quality allows it, which is cheaper in hardware.
3. **Functional simulator, then RTL**: unpacking in `sa_ld` / `sa_gemv`.
4. **Compiler**: packing of int4 tables, the GEMV kernel's group rescale.
5. **Board**: bit-exact with the simulator; the speed against §17.6's prediction.

### 1.2 MoE kernel over k experts

At I = 512 (Granite) an expert's gate + up is only 1 MB, so each FFN's
unoverlapped tail (last-chunk gating, amax, int8 output: about 4.8K cycles) is 23%
of its stream. One kernel that streams expert i + 1's weights during expert i's tail
recovers it. It needs:
- a region shape in `FormMoeRegions` behind a flag;
- k dynamic bases in one dispatch (2 PARAMs per expert).

Acceptance: logits byte-equal with the split form.

### 1.3 Instruction memory for the control core

**Done (2026-12-27)**, as a 128 KiB UltraRAM local memory on a native-interface
router: [`local_memory_t0b.md`](local_memory_t0b.md), [`local_memory_t1.md`](local_memory_t1.md).
Plan A's decode is within 2–19% of the descriptor lists (from 20–101% with the code in
DDR), and plan B with the code there within 3–9%. The plan as written:

Plan A's gap to descriptor lists is instruction fetch from DDR, about 27 cycles per
instruction. Since executable generalization, the decode working set is 20–41 KB
per model. A 32–64 KB instruction memory, BRAM or URAM (URAM is unused today),
would let generated RISC-V code issue commands at list speed. That turns the
RISC-V path into the default and opens device-side control flow: the decode loop,
sampling, MoE routing.

### 1.4 What-if before any scheduling work

Two compiler ideas, both seen in torq-compiler (an off-by-default list scheduler for
DMA and compute, matmul tile heuristics), are to be estimated before they are built:

- **Command scheduling.** The nearest estimate is the hardware one: H2
  (out-of-order issue with address-range checks), ×1.07 prefill and ×1.05 decode
  (2026-10-12). It predates the fusions of `v2.3-kv260`, so rerun
  `perf_model.py --whatif next` on traces of the current bundles. It guides but does
  not bound a compile-time scheduler, whose window is not the model's 16 commands.
- **Prefill tile choice.** A fixed trace cannot show a changed tiling. Enumerate the
  legal chunks and K blocks of the prefill linear layers offline, where
  `linearSchedule` now takes what the capacity allows, and compare modelled cycles.
  Decode is not a candidate: its GEMV runs at 82–94% of the measured peak.

Suggested threshold: go on only above 10% of prefill or 5% of decode in the model,
because the fusions gave about half of the model's gain on the board
([`fusion_design.md`](fusion_design.md) §7).

If scheduling passes it, the place is after the kernels are expanded in `sahl` and
before addresses are assigned: `sahl-to-sahw` allocates while it lowers, so reuse of
words already orders `sahw` commands. That needs 3a (§3). Commands may be reordered
only with byte-identical results; the order within a reduction stays fixed.

### 1.5 A 250 MHz read bridge and a 128 B / cycle GEMV

**Chosen as the next hardware item** (2026-12-21), ahead of W4A8, whose host quality
check (§1.1 step 1) runs alongside. Both give the same decode gain (twice the weights
per cycle into the GEMV), but the bridge leaves the numerics alone: every model's
logits stay those of `v3.0-kv260`, no model is requantized, and the existing tests and
results are the reference. W4A8's risk is quality, and it falls on small models
(135M–1.2B), the most sensitive to 4-bit weights. W4A8 can still stack on the
bridge later (below).

**Goal.** Decode reads its weights at 64 B per cycle (4 read ports × 16 B at 100 MHz,
6.4 GB/s; m0–m3 on HP1, HP3, HP2 and HPC0, with HP0 for the PicoRV32), and Llama-3.2-1B already uses 91% of it. A GEMV that takes 128 B per
100 MHz cycle needs 12.8 GB/s. At 100 MHz that would take 8 ports of 128 bits, and
the PS has 6 (HP0–3, HPC0–1). So the HP ports move to their own 250 MHz clock
(4 × 16 B × 250 MHz = 16 GB/s at the ports), and the rest of the design stays at
100 MHz.

**What the DDR gives.** openTARS ([github.com/cruxopen-labs/openTARS](https://github.com/cruxopen-labs/openTARS),
Apache-2.0, an NPU for the same board) measured it with AXI traffic generators on
the PL (`docs/ddrbw/ddrbw_board.log` there; reads, 256 B to 4 KB bursts):

| PL clock | One HP port | HP0–3 together |
|---:|---:|---:|
| 200 MHz | 3.20 GB/s | 12.30 GB/s |
| **250 MHz** | 3.97 GB/s | **12.5–12.8 GB/s** (65–67% of DDR4-2400 ×64, 19.2 GB/s) |
| 333 MHz | | 10.7 GB/s |

- At 250 MHz, HP0 and HP3 give 3.85 GB/s each and HP1 / HP2 3.1–3.2 each: the two share
  one DDR controller port.
- The bridge is therefore DDR-bound just under the GEMV's 12.8 GB/s, and 250 MHz is
  the best point: 333 MHz is slower.
- openTARS's own design reads at this rate. Its decode of Qwen3-0.6B is 67 ms per token
  against our 126.8 (`results_v3.0.md` §2), which shows the reads are not where it loses time.
  Its position (16) and runtime differ from ours.
- These are its numbers. Its prebuilt `tgen250` overlay and `ddrbw.py` can confirm them on
  our board without a Vivado run.

**Expected gain** (`perf_model.py`, calibrated on the 4-port overlay; device time;
traces of the v2.2 bundles, before the fusions, so the gain on the v3.0 bundles is
if anything larger):

| Option, decode | SmolLM2 | Gemma | Qwen3 | Llama |
|---|---:|---:|---:|---:|
| GEMV 128 B / cycle | ×1.39 | ×1.57 | ×1.53 | ×1.75 |
| 　tok/s with v3.0's runtime overhead (v3.0) | ≈ 35 (26.5) | ≈ 26 (17.4) | ≈ 11.8 (7.89) | ≈ 8.0 (4.63) |
| GEMV 96 B / cycle (a DDR at 9.6 GB/s) | ×1.23 | ×1.32 | ×1.30 | ×1.40 |
| GEMV 128 B / cycle + H2 + pipelined LD | ×1.68 | ×1.87 | ×1.73 | ×1.94 |
| GEMV 128 B / cycle + W4A8 (256 MACs / cycle) | ×1.72 | ×2.18 | ×2.09 | ×2.79 |

- Granite, by its v2.4 split (67 ms of weight streaming, 36 ms of the rest): about
  ×1.46.
- Prefill does not change (×1.00): it is bound by the array and the VE.
- After the bridge, the rest of a step becomes a third of it (Qwen3: about 27 ms of
  device time beyond the weights, plus 4.9 ms on the ARM). So H2, LD pipelining and the
  per-list overhead (§1, §1.4) become the next items.

**Design** (taken from openTARS's `rtl/tm_kv260.sv` and `fpga/kv260/build.tcl` where
noted):

- **Clocks.** `pl_clk0` 100 MHz (the accelerator), `pl_clk1` 250 MHz (the HP read
  ports), as openTARS.
  - The fast domain holds only AR issue and R receive.
  - Each port has an asynchronous FIFO into the 100 MHz domain (openTARS `tm_hpr`:
    16 queued AR beats, 2 bursts of R data). Shallow FIFOs in LUTRAM: no BRAM.
- **Port per address, not per lane.** Physical address bits 11:10 pick the port of
  each 1 KB block (openTARS). One weight stream then spreads over the 4 ports, and the
  slower HP1 / HP2 lower the total a little instead of slowing one lane.
  - The data comes back in request order through a reorder buffer.
  - Today each port feeds its own GEMV lane (`k2b_gemv_design.md` §8.1).
- **Ports: the PicoRV32 moves to HPC1** (decided 2026-12-21). Today m0–m3 are on HP1,
  HP3, HP2 and HPC0, and HP0 serves the PicoRV32. The bridge takes HP0–3, the ports
  openTARS measured, and the PicoRV32 moves to HPC1, the one high-performance port
  (HP0–3, HPC0–1) free today.
  - HPC0 at 250 MHz (through the CCI) has no measurement, while HP0–3 do.
  - The PicoRV32 reads little: the descriptor ring and, for plan A and the MoE Top-k,
    its code. It stays at 100 MHz on HPC1, with the same non-coherent AXI attributes
    as on HP0, so the runtime's handling of the ring does not change.
  - The CCI adds latency to each of its reads, and its code is fetched from DDR (about
    27 cycles per instruction today, §1.3). The cost shows in Granite's Top-k (24 calls,
    9.1 ms per decode step in v2.4) and in `rvsched`, so both are measured before and
    after the move.
  - `kv260_bd.tcl` already places the PicoRV32 and m0–m3 from a port list
    (`k2b_gemv_design.md` §8.1, G5-1).
- **Bursts and depth.**
  - Bursts up to 1 KB, never across a 1 KB block.
  - Enough bursts in flight per port for about 1 µs of loaded latency (openTARS: about
    1.7 KB in flight at 17 GB/s).
  - Today `sa_ld` queues 8 bursts per port (`kv260_upgrade_plan.md` K2a item 3), so the
    queue deepens or the bursts lengthen.
- **Writes** stay at 100 MHz on their present path. Decode writes little, and openTARS
  keeps its writes on the core clock too.
- **GEMV at 128 B per cycle:**
  - 128 int8 MACs per cycle in DSPs (+64 DSP48E2 with two MACs each; 349 of 1248 used
    today).
  - Each lane takes two weight beats per cycle, so it reads two `x[k]` from its x
    buffer through the BRAM's second port. No new x buffers: BRAM is at 138 / 144.
  - If the packed weight layout does not deliver two beats of the same output columns
    per cycle, the packing changes. The sums are int32 additions, exact in any order,
    so the logits stay bit-exact.
- **Counters** for tuning the depth: the sum of read beats in flight per cycle
  (÷ beats = mean latency) and the cycles a burst waits for its port's AR queue
  (openTARS `RD_OCC`, `AR_WAIT`).

**Area.** The overlay uses 101,878 LUTs (87%). openTARS found the XCK26 places up to
about 108k LUTs after `opt_design`, and its 114k image did not place. That leaves
about 6k for the bridge, the reorder buffer and the GEMV's adder trees, with the
multipliers in DSPs. openTARS fit its 128 B bridge only after removing its systolic
array. We keep ours (prefill), so area is the first thing each stage reports.

**Stages**, each on the board before the next. Vivado builds are run by the user.

1. **The DDR on our board. Done 2026-12-21:** openTARS's `tgen250` overlay and
   `ddrbw.py`, with `libtmdrv.so` built on the board from its source. Log and JSON in
   `build/ddrbw_stage1/`. It confirms openTARS's numbers:
   - HP0–3 together: 12.73 / 12.88 / 12.82 GB/s of reads with 256 B / 1 KB / 4 KB
     bursts (66–67% of the peak). HP0 and HP3 give 3.90 GB/s each, HP1 and HP2 3.18–3.22
     (they share S4).
   - Three ports (HP0 + HP1 + HP3) give 11.66 GB/s; one port alone 3.97.
   - Writes on HP0–3: 9.8 GB/s. Three ports reading while HP2 writes: 12.01 GB/s in all.
   - Unloaded read latency 146 ns (36 cycles at 250 MHz). One port reaches its 3.97 GB/s
     with 8 bursts of 256 B in flight, or 2 of 2 KB.
   - Afterwards the board's own overlay ran SmolLM2 as before: 17 / 17 bit-exact,
     37.8 ms per step (38.0 in v3.0's run).

   So the GEMV at 128 B per cycle (12.8 GB/s) will be DDR-bound at about 12.8 GB/s, i.e.
   at its full rate within 1%.
2. **The ports moved, nothing else changed:** the PicoRV32 to HPC1, m3 from HPC0 to
   HP0, everything at 100 MHz.
   - Acceptance: every model's logits byte-equal with v3.0's;
   - decode within noise of v3.0;
   - Granite's Top-k time and the `rvsched` decode against v3.0's.

   **Done 2026-12-21.** Overlay `d16_100mhz_w128_p6_gemv_np4_m3hp0_rvhpc1_pcpi`
   (`build_bitstream.sh ... -nports 4 -m3_port hp0 -pico_port hpc1 -tag pcpi`, commit
   `f9e205f`): WNS +0.021 ns (`_pcpi`: +0.286), 102,008 LUTs (+13), BRAM and DSP
   unchanged. The same runs on both overlays the same day, the v3.0 bundles
   (`_v30` against copies `_s2` with only the bitstream changed):

   | | `_pcpi` (PicoRV32 on HP0) | `_rvhpc1` (on HPC1) |
   |---|---:|---:|
   | Logits vs the simulator (`llm`) | 17 / 17 for each dense model, Granite 28 / 28 | the same |
   | Device cycles per decode step: SmolLM2 / Gemma / Qwen3 / Llama | 3,287,993 / 5,341,860 / 12,186,763 / 21,312,886 | 3,287,206 / 5,341,051 / 12,184,937 / 21,311,598 |
   | Granite: device per step / Top-k (24 calls) | 10,308,428 / 890,293 cycles | 10,344,400 / 924,727 (+0.35% / +3.9%) |
   | `rvsched`, 16 steps: SmolLM2 / Qwen3, ms per step | 34.2 / 126.1 | 34.3 / 126.2 |
   | `rvsched`, 256 tokens on the core: SmolLM2 / Qwen3 | 37.2 / 135.5 | 37.3 / 135.6 |

   - The dense models' device time is the same within 0.02%: the GEMV ports' move
     from HPC0 to HP0 changes nothing at 64 B per cycle.
   - The PicoRV32's code fetch through the CCI costs 0.34 ms per Granite step (its
     Top-k, RISC-V code run from DDR) and 0.1 ms per `rvsched` step. This is the
     price of freeing HP0; §1.3's instruction memory would remove it.
   - Logs: `build/stage2/{v30,s2}/`; results: `build/deploy_*_v314/results/` and
     `build/stage2/results/`. `rvsched` needed `argmax.vmfb` in the v3.0 bundles
     (`compiler/frontend/argmax_module.py`, as `deploy_rvsched.sh` makes it), copied in
     on the board.
3. **The bridge, GEMV unchanged.** 250 MHz ports and address-interleaved ports at
   64 B per cycle.
   - Acceptance: timing closed; `bwtest` reaches at least today's 58 B per cycle;
     every model's logits byte-equal with v3.0's (E, L and `board_run.py llm`).

   **Done 2026-12-22**, simpler than planned:
   - **No reorder buffer, no ports by address.** `sa_ld` writes each beat by the
     local address its burst remembers, and `sa_gemv`'s lanes keep per-strip partial
     sums added at writeback, so any beat may arrive on any port in any order. The
     round-robin dealing already skips a port whose AR is busy or whose queue is
     full, so the slower HP1 / HP2 take fewer bursts.
   - **All five channels cross**, not only the reads: a PS slave port has one clock.
     `sa_axi_cdc` per port (`rtl/sysarray`), five `sa_afifo`s (Gray pointers, two-flop
     synchronizers, LUTRAM): AR 16, R 32, AW 16, W 32, B 16 entries; the 250 MHz side's
     reset follows `aresetn`, and while it is held R and B beats are taken and dropped.
   - `sa_unit` `HP_ASYNC` with the pin `hp_aclk` (the m0–m3 interfaces' clock);
     `build_bitstream.sh -hp_mhz 250` (suffix `_hp250`): `pl_clk1` for the DMA ports,
     the CDC constraints set after synthesis (`set_max_delay -datapath_only` and a bus
     skew per FIFO's Gray pointers, one `pl_clk1` period), `report_cdc` in the output.
   - Simulation: `make testhp` (`tb_sa_axi_cdc`: random back-pressure on every channel,
     data and order checked, 1.000 beat per 100 MHz cycle without back-pressure up to
     400 ns of latency; `tb_sa_unit HPA=1` at port clocks of 3.7, 4.0 and 13.3 ns).
   - Overlay `d16_100mhz_w128_p6_gemv_np4_m3hp0_rvhpc1_hp250_pcpi`: WNS +0.714 ns
     (`pl_clk1` +1.100, crossings +1.886 / +2.253), 103,153 LUTs (+1,145), BRAM and
     DSP unchanged; `report_cdc` no critical (CDC-15 RAM reads, CDC-6 Gray buses,
     CDC-9 the reset synchronizer). PYNQ sets `pl_clk1` from the hwh (250.0 MHz read
     back on the board).
   - Board, against stage 2 the same day: `bwtest` the same (GEMV 64 KB 57.84 B per
     cycle, 57.95 on stage 2; LD / ST 15.6–15.8); logits 17 / 17 for each dense model,
     Granite 28 / 28; device cycles per decode step +0.02% to +0.15% (the FIFOs'
     latency), decode ms per step unchanged (SmolLM2 37.7, Gemma 57.3, Qwen3 126.8,
     Llama 216.0, Granite 112.2); `rvsched` 34.3 / 126.2 ms per step, PASS. Logs in
     `build/stage3/`.
   - `bwtest`'s 90% of 64 B per cycle is per command, not the ports: 64 KB is 1024
     cycles at the peak, about 110 more are the command's start and writeback.
4. **GEMV at 128 B per cycle.** RTL (2026-12-22), `GEMV = 2` (`-gemv 2`, needs
   `-hp_mhz`; suffix `_gemv2`, CAPS bit 27):
   - each port's R FIFO shows two beats (`sa_afifo2`, below), and `sa_ld` hands a lane two
     beats of one burst per cycle (k and k + 1 of one strip, k % 16 != 15 so that
     x[k + 1] is in the same x word; otherwise one);
   - a lane multiplies both (32 int8 products), adds the pairs and accumulates once
     per cycle as before: no new x buffers, the writeback unchanged, the same int32
     sums;
   - `sa_ld` queues 16 bursts per port (8 before), and port 0's owner FIFO (LD or
     the descriptor fetch) grows to 32 entries for it;
   - simulation: `tb_sa_unit GEMV=2` passes at port clocks of 2.0 to 13.3 ns; with a
     memory without gaps at 250 MHz (`FAST=1`) a 32 KB GEMV streams at 110 B per cycle
     (59.4 with `GEMV = 1`), the rest its start and writeback.

   **Done 2026-12-22.** Overlay `d16_100mhz_w128_p6_gemv2_np4_m3hp0_rvhpc1_hp250_pcpi`
   (`... -gemv 2 -hp_mhz 250 -tag pcpi`): WNS +0.142 ns (`pl_clk1` +0.440), 109,986 LUTs
   (93.9%, +6,833: the 64 new multipliers and their adders are in LUTs, as the 64 of
   `GEMV = 1` were; DSP 349 unchanged), BRAM 138. It placed above openTARS's 108k.
   `report_cdc`: besides stage 3's kinds, 3 CDC-11 (one replica of the reset flop
   drives two ports' reset synchronizers, harmless: each port's bridge is on its own).
   Board, the same runs as stage 3 the same day (logs `build/stage4/`):

   | Decode | stage 3 (64 B / cycle) | stage 4 (128 B / cycle) | ×, ms per step (device) | predicted (device) | tok/s (v3.0) |
   |---|---:|---:|---:|---:|---:|
   | SmolLM2-135M | 37.7 ms | 27.7 ms | ×1.36 (×1.44) | ×1.39 | 36.1 (26.5) |
   | Gemma-3-270M | 57.3 | 36.9 | ×1.55 (×1.62) | ×1.57 | 27.1 (17.4) |
   | Qwen3-0.6B | 126.8 | 80.5 | ×1.58 (×1.61) | ×1.53 | 12.4 (7.89) |
   | Llama-3.2-1B | 216.0 | 119.9 | ×1.80 (×1.82) | ×1.75 | 8.34 (4.63) |
   | Granite-3.0-1B-A400M | 112.2 | 79.2 | ×1.42 (×1.47) | ≈ ×1.46 | 12.6 |

   - Logits: 17 / 17 for each dense model, Granite 28 / 28, the same as v3.0's; `rvsched`
     PASS (SmolLM2 24.2, Qwen3 79.9 ms per step, from 34.3 / 126.2).
   - `bwtest` GEMV 64 KB: 631 cycles, 103.86 B per cycle (stage 3: 1131, 57.84); about
     512 of them stream at 128 B per cycle, the rest is the command's start and
     writeback. LD / ST unchanged.
   - Granite's Top-k is unchanged (912k cycles per step); the rest of the runtime on the
     ARM too (2.8–6.5 ms).
   - **The GEMV multipliers in DSPs (2026-12-22):** `sa_gemv_mul` (`USE_DSP`), one
     DSP48E2 per product, the pair's sum in the second one. Overlay
     `..._gemv2_np4_m3hp0_rvhpc1_hp250_pcpi_dsp`: 101,593 LUTs (86.7%, -8,393 against
     the LUT version, below stage 2's 102,008), DSP 477 (+128), WNS +0.011 ns. With it
     the CDC fixes: the FIFOs' output flops `DONT_TOUCH` (a DSP had absorbed them as
     input registers, CDC-13), the two-entry read side loads only entries it holds (it
     had sampled the RAM while empty, CDC-1), one reset synchronizer for all ports
     (CDC-11); `report_cdc` has no critical. Board: the same as the LUT version (logits
     17 / 17, Granite 28 / 28; device cycles per step within 0.15%; decode 27.6 / 36.9
     / 80.5 / 119.9 / 79.2 ms; `rvsched` PASS); `bwtest` GEMV 625–657 cycles over three
     runs (627–633 for the LUT version). Logs `build/stage4d/`.
   - **The two-beat R FIFO as two FIFOs (2026-12-22).** The first version's read
     pointer moved by two entries in one cycle, so its Gray code changed in two bits at
     once: the write side's synchronizer could see the pointer one entry past its true
     value (in 32 of the 128 mixed samples of a 6-bit pointer), take the FIFO for one
     entry less full than it was, and overwrite an unread beat, silently (no RRESP).
     It needed the FIFO full and a sample inside the bits' skew; not seen on the board,
     and neither the simulation nor `report_cdc` can show it. `sa_afifo2` is two
     `sa_afifo` of 16 entries, beat i in FIFO i % 2: each pointer moves by at most
     one per cycle; the order and the capacity (32 + 2) stay. `tb_sa_afifo` (in
     `make testhp`): a scoreboard (order, no loss or duplicate, occupancy, the drain
     at an odd count, a reset mid-stream) over seven clock ratios and back-pressure
     mixes, and a check that every Gray pointer changes in at most one bit per clock;
     against the first version its scoreboard passes and that check fails 1,845 times.
     Overlay `..._gemv2_np4_m3hp0_rvhpc1_hp250_pcpi_fifo2`: 100,415 LUTs (-1,178),
     WNS +0.474 ns, `report_cdc` no critical (6 FIFOs per port constrained). Board:
     logits 17 / 17 and Granite 28 / 28, `rvsched` PASS, `bwtest` GEMV 625–631 cycles;
     device cycles per step against the one-FIFO overlay, alternated two rounds each in
     one boot: Qwen3 7,558,546–7,562,423 against 7,558,370–7,643,697, Llama
     11,705,859–11,706,981 against 11,701,106–11,701,841 (+0.04%). Logs
     `build/stage4f/`. This is the overlay of record for stage 4.
   - Next on this path: the per-command overhead and H2 (§1, §1.4), now a larger share
     of a step; the LUTs freed leave room for the page table (stage 5) or W4A8.
   - Functional simulator and `perf_model.py` with the port count as a parameter
     (`--gemv-ports 8` models it), the compiler's GEMV target, and the packing if it
     changes.
   - Acceptance: `bwtest` GEMV at least 110 B per cycle; logits byte-equal with v3.0's;
     decode against the table above.
5. **(Optional) a page table** (openTARS v4.0: 2 MB hugepages, 2,048 entries in BRAM,
   4 GB of address space). It removes the boot-time 1536 MiB pool (Granite uses
   1330 / 1362 MB) and the change to the boot configuration it needs. It lives in the
   same read path, so it goes in with stage 3 or 4 if BRAM allows (2–4 more).

**With W4A8** (not planned since 2026-12-27; kept as the record). The GEMV's MACs per cycle equal the weights delivered per cycle.
- W4A8 on today's 64 B per cycle also needs 128 MACs, so stage 4's GEMV is the common
  base of both.
- Stacked, 128 B of int4 per cycle needs 256 MACs; with only 128 the two give no more
  than either alone.
- W4 should be a mode of this GEMV (nibbles unpacked to int8 at its input), not a unit
  of its own. openTARS's separate W4A16 unit (FP16 group scales, FP epilogue) needed
  about 8k LUTs and did not fit beside its W8 path; per-channel int4 scales would add
  almost nothing here.

## 2. Functions

| Item | What it adds | Effort |
|---|---|---|
| ~~**MoE prefill (rows grouped by expert)**~~ | **done 2027-01-02** ([`moe_prefill_design.md`](moe_prefill_design.md) §9–§16): Granite's prefill on the board, bit-exact with the sim, 26.1 tok/s per 16-token chunk, the time to first token 1.62× faster than decoding the prompt | |
| **FP16 GEMV** ([`fp16_gemv_design.md`](fp16_gemv_design.md)) | unquantized FP16 checkpoints in decode (Qwen2.5-0.5B prototype, 50 MHz, two ports) | 3–4 weeks (stages F1–F6) |
| Shared experts and sigmoid routers (Qwen2-MoE, DeepSeek-style) | today `moe_rewrite` raises `NotImplementedError` | 1–2 weeks |
| New model families (Phi, Mistral, …) | the most direct measure of generality: count the frontend and compiler changes each needs | days each |
| Contexts beyond 2048, batch > 1 | long-document use; serving several requests. Two sequences per step exist in the export, the engine (`sa_llm_eval_batch`) and on the core (plan B rows, [`multirow_gemv_design.md`](multirow_gemv_design.md)); llama.cpp and vLLM serve two (2026-12-30, [`two_sequence_serving_design.md`](two_sequence_serving_design.md)); more needs MR > 2 (does not fit the LUTs) or several module calls a step | medium to large |
| Sampling without the full logits row | sampled decoding costs 6.5–26.5 ms per token over greedy when the host samples ([`results_v3.0.md`](results_v3.0.md) §3); a Top-k on the device or the board's ARM would send k values instead of 49k–262k | days to 1 week |

**MoE prefill (done).** A chunk's rows are grouped by expert on the core (the
16-row Top-k and the grouping, code in the core's local memory). One dispatch per
layer then runs the pairs of an expert's rows on the GEMV unit (MR = 2): a static
schedule of P_max positions, entered at the first used one, with each pair's down
projection after the next pair's weight stream (K2's order). On the board, a chunk
of 16 takes 58–59M cycles against the model's 57.9M. What is left:
- that order gains 18% more only with out-of-order issue (H2, §1.4;
  `moe_prefill_design.md` §15.3);
- the serving path (engine, llama.cpp, vLLM) with a MoE prefill bundle is not yet
  tested;
- models whose per-expert gating does not fit the ACC (M · I > 8192) keep the
  row-by-row form.

## 3. Compiler engineering

| Item | Why | Effort |
|---|---|---|
| **CI** | every compiler change is checked by hand today | 2–3 days |
| **Executable generalization upstream** (iree-org/iree #25059, design issue #25124) | removes patch 0003 from the local stack | depends on review |
| Patch 0004 upstream (plugin hook after region formation) | removes patch 0004; a second out-of-tree plugin needs the same kind of hook (see **Upstream** below) | depends on review |
| ~~Rebase onto a current IREE~~ | **done 2026-12**: v3.14.0 plus patches 0003, 0004, 0006 (0001, 0002, 0005 upstream); see **Rebase** below. Next: once per release | 1 week (this time) |
| Codegen decision report | says which path, tiles and K blocks a dispatch got, and why a kernel did not match | days |
| Lifetime-based local memory planning (3a / 3b) | prefill and long context; designed in [`local_memory_planning.md`](local_memory_planning.md) | 2–3 weeks |

**CI.**
- **Tier 1, every push, hosted runner** (in place: `.github/workflows/ci.yml`, locally
  `compiler/scripts/ci_tier1.sh`):
  - lint: `ruff` with pyflakes' rules (`ruff.toml`). Its first run found an
    undefined `ve_prev` in `perf_model.run_list_ooo` (`ooo` with `ve_pipe` crashed);
  - firmware: each PicoRV32 firmware rebuilt with clang / lld 18 must equal its
    committed `.bin` byte for byte;
  - Python: the compressed-tensors importer on synthetic checkpoints
    (`test_ct_import.py`).
- **Tier 2, on pushes and pull requests that touch `compiler/`, hosted runner**
  (`.github/workflows/ci-compiler.yml`, locally `compiler/scripts/ci_tier2.sh`). The
  first run (2026-12-28) passed in 2 h 01 min, 1 h 57 min of it the cold build; lit
  34 / 34 and the golden corpus identical. Precompiled headers kept 72% of the
  compiles out of ccache, so CI builds without them: the next cold build took 1 h 40
  min and left a 270 MiB cache, and a run with that cache took 8.5 min (all 5,265
  compiles hit, the build 270 s, golden 96 s):
  - fetch the pinned IREE and apply the patches;
  - build `iree-compile`, `iree-opt` and `FileCheck` (`SA_WITH_RISCV=1`) with ccache,
    cached per IREE revision and patch set, saved even when the build times out;
  - run lit and the golden corpus.

  The corpus is in the repository (`compiler/tests/golden/`: the 4,547 dispatch
  sources, `manifest.json`, and `expected.json` with the SHA-256 of each dispatch's
  bytes and of its canonical disassembly). `golden.py --record` also keeps the bytes
  in `build/golden/exp`, where the comparison stays byte by byte; CI compares hashes.
  A deliberate codegen change shows in the diff of `expected.json`.
- **Tier 3, by hand, self-hosted on the development machine**
  (`.github/workflows/ci-sim.yml`, locally `compiler/scripts/ci_tier3.sh`; the
  runner's setup in [`ci_runner.md`](ci_runner.md): its own user, IREE build,
  ccache and venv). Only `workflow_dispatch` on `main`, never on pull requests:
  the repository is public. Locally (2026-12-29) about 40 min with a built
  compiler:
  - the tier 2 build plus the host runtime, lit and the golden corpus;
  - rtl: the 47 RTL unit testbench runs in xsim (6 min);
  - e2e: SmolLM2-135M-W8A8 compiled for the board's configuration (D = 16, 4 GEMV
    ports, MR = 2, row pitch) and run on the simulator against transformers
    (`test_hf_generic.py`, prefill and decode; 14 min);
  - dispatch: its 1,534 dispatches against the oracle at T = 16, 48 and 256, with
    dirty local memories and at position 0 (13 min). The oracle learned
    `arith.maxsi` / `minsi` / `minui` / `maxui` for it (the prefill copies' bounds).
- **Board runs stay manual.**

**Codegen decision report.** `--iree-sa-codegen-report` prints only ok, failed or on
the host, with the reason for the last two. Extend it per dispatch with:
- the path taken (GEMM, GEMV, VE, host) and the target configuration;
- chunk tiles, K blocks and local memory use per bank;
- the reason a specialized kernel did not match.

`dispatch_stats.py --report` joins it with the profile. The report must not change
the generated code (checked with the golden corpus), and an unknown value is printed
as unknown, not as zero.

**Upstream.** The generalization pass is to be presented at the IREE community
meeting (2026-11-25); the level it belongs at (Flow before dedup, Stream, or region
formation) is the open question in #25124. Patch 0004, the plugin hook after
dispatch region formation, is the other candidate once there is interest.

Other out-of-tree IREE plugins need the same kind of hook, which makes the case
for an upstream proposal stronger:
- [google-coral/coralnpu-compiler](https://github.com/google-coral/coralnpu-compiler)
  carries `iree-0010-pluginapi-add-pipeline-extension-hooks.patch`. It adds
  `extendDispatchCreationPassPipeline` (at the end of dispatch creation) and
  `extendStreamPassPipeline` (at the end of the Stream pipeline). Their plugin
  uses the first to set a host or NPU affinity on each `flow.dispatch.workgroups`.
- Their hook comes too late for us: our region passes must run on
  `flow.dispatch.region` ops, before `ConvertDispatchRegionsToWorkgroups`.
- [synaptics-torq/torq-compiler](https://github.com/synaptics-torq/torq-compiler)
  avoids the problem by running `FormDispatchRegionsPass` itself, in its input
  conversion pipeline.

So one upstream design, a set of named extension points in the dispatch creation
pipeline (after region formation, at the end) and at the end of Stream, would
cover both plugins' patches. The proposal would cite both, after asking their
maintainers whether they want to join it.

**Rebase.** Torq documents the process it follows for each IREE release (3.12,
3.13.1: IREE plus 12 patches), in
[`doc/dev-manual/iree_upgrade.md`](https://github.com/synaptics-torq/torq-compiler/blob/main/doc/dev-manual/iree_upgrade.md).
We adopt it:
1. **A fresh base, not a rebase.** Check out the new IREE release tag and
   cherry-pick `0001`–`0005` onto it one by one; do not rebase the old tree.
2. **Check upstream before carrying a patch.** Search for the upstream PR and
   read `git log` of the touched file. Drop what is already in the base: 0005 is
   (#24266, #24276); 0001 / 0002 if #25037 / #25038 are in the release.
3. **Resolve conflicts so the behaviour stays the same.** A check: diff each
   resulting file against the old patched one.
4. **One commit per API change** in the plugin, the first of them moving the pin,
   so that every commit builds.
5. **Test step by step:**
   - lit;
   - the golden corpus (expect deliberate diffs only where upstream changed the
     codegen, and verify those cases);
   - `dispatch_check`;
   - end to end on the sim, byte for byte against the old build;
   - the board.
6. **Upstream the fixes found during testing.** Fixes go into new patches, each
   proposed upstream when it makes sense, since every patch carried has to be
   re-applied at the next rebase.

Rebasing once per IREE release keeps each step small; the cost of the current
pin grows with every month.

**Done: 3.11 (`e4a3b0405d`) to v3.14.0, 2026-12** (branch `iree-v3.14`,
`compiler/scripts/try_iree_upgrade.sh`). Patches: 0001, 0002, 0005 dropped
(upstream), 0003 applied cleanly, 0004 resolved by hand. What changed for the
plugin, each found by the steps above:
- whole-model compiles: reshape propagation gives gathers N-D nests
  (`sa-collapse-indexed-nests`); insert_slice chains are no longer folded into
  their store (`sa-split-insert-slice-stores` replaces 0005); a stable sort's
  comparator (`FormMoeRegions`);
- the runtime: HAL module version 7 (proactor semaphores, device lists,
  executable function ids): `sa_device.c` rewritten after the new local_sync
  device;
- end to end: the int8 quantization of prefill's last row fused into the
  dispatch of its maximum (`sahl-tile`'s two-pass flat pieces, llama); a single
  KV head's cache slice folded into the binding or reshaped before the attention
  (the kernel matcher, `sa-form-attn-regions`; gemma, which also copied its K
  cache before each attention: 310 descriptor lists for 22);
- the board: a host read of the position before each decode step
  (`index_castui` not cloned into dispatches; patch 0006).
Result: every release model bit-exact against its v2.x reference on the sim and
the board; decode within 0.3–0.6 ms per step of the 3.11 build (Granite 24:
105.6 vs 104.4 ms; dense: [`iree_compiler_plan.md`](iree_compiler_plan.md)
§8.24).

## 4. Measurements and releases

| Item | Why |
|---|---|
| ARM A53 baseline on the KV260 | a like-for-like comparison point (the same models with an int8 CPU runtime); the only one so far is from the PYNQ-Z1 |
| Power and energy per token | the board has power monitors; energy per token is the natural figure for an edge accelerator |
| ~~Release `v3.1-kv260`~~ | **done 2026-12-28** ([`results_v3.1.md`](results_v3.1.md)): the read bridge, the multi-row GEMV, the local memory |

## 5. Proposed order

Revised 2026-12-27. Done since the first version: the read bridge and the 128 B /
cycle GEMV, the instruction memory, release v3.1 (and, outside this list, the
multi-row GEMV). W4A8 is not planned.

1. **CI** (days). It protects everything after it.
2. **The codegen decision report, and the what-if of §1.4** (days each), rerun on the
   stage 4 traces: with the weights at 128 B / cycle, the rest of a step (per-command
   overhead, VE, the in-order dispatch) is a third of it. They decide whether any
   scheduling or tiling work follows.
   - Decode attention at long context analysed (2026-12-29,
     [`long_context_attention.md`](long_context_attention.md)): the K path (LD at
     16 B / cycle, a VE transpose and score copies per block) is two thirds of the
     per-token cost; out-of-order issue gives at most 4%. Proposed: q · Kᵀ on the
     GEMV unit with a packed K cache, no RTL change, modelled 1.25–1.48× at T = 2048.
     Implemented (§6.1 there), on by default since 2026-12-30 for one sequence
     (`SA_K_PACKED` auto; `--slots` > 1 keeps the unpacked K until item 4): bit-exact
     on the sim and the board for SmolLM2, Gemma, Qwen3 and Llama, E / R / L pass.
     Decode at the largest T on the board: 1.42× (SmolLM2), 1.09× (Gemma, T = 512),
     1.79× (Qwen3: 239.4 → 133.8 ms; 126.9 with MR = 2), 1.17× (Llama).
3. ~~**The MoE small items**~~: **done 2026-12-31**
   ([`moe_small_items_design.md`](moe_small_items_design.md) §8): the Top-k code in the
   core's local memory (T1), then one kernel over a layer's k experts with a pipelined
   command order (K0–K3, on by default in `compile_sa.sh`). Granite's decode step on the
   board 77.6 → 61.3 ms (16.3 tok/s), bit-exact, no hardware change. T2 is optional.
   Merging the router into the Top-k program is not pursued (§4.4 there).
4. ~~**Two sequences in serving**~~: **done 2026-12-30** (stages P1–P5 of
   [`two_sequence_serving_design.md`](two_sequence_serving_design.md): per-row
   attention lengths, packed K per slot, remote protocol 2, llama.cpp `-np 2` and
   vLLM `max_num_seqs` 2). On the board through llama-server, two requests at once
   give 1.47× (Qwen3) and 1.69× (Llama) one request's tokens per second at short
   context, 1.24× and 1.41× near 2048. Left: P6 (plan B with per-row lengths) and a
   step that runs a prefill chunk next to a decode row (§6.3 there).
5. **Device-side argmax and Top-k**: an index-carrying max reduction for plan B, and
   sampling without moving the logits row (§2). The RTL is done: REDUCE ARGMAX is in
   the D1 overlay ([`ddr_addressing_d0.md`](ddr_addressing_d0.md) §8.2). Measured on
   the board on 2027-01-03. This is the host's greedy loop (`sa-llm-run`, which now
   prints both costs), the D1 overlay, per decode step. The "ms per step" that
   `sa-llm-run` reports counts the module call only.

   | Model (vocab) | module call | logits read-back (d2h) | argmax (ARM) | the two, share of the step |
   |---|---:|---:|---:|---:|
   | SmolLM2 (49152) | 28.1 ms | 1.04 ms | 0.30 ms | 4.6% |
   | Gemma-3-270M (262144) | 37.3 | 5.73 | 1.62 | 16.5% |
   | Qwen3-0.6B (151936) | 80.5 | 3.29 | 0.94 | 5.0% |
   | Llama-3.2-1B (128256) | 120.1 | 2.74 | 0.78 | 2.8% |
   | Qwen3-1.7B (151936) | 169.1 | 3.27 | 0.94 | 2.4% |
   | Granite MoE (49155) | 56.6 | 1.03 | 0.30 | 2.3% |

   - **The read-back.** It reads the window non-cached at about 0.18 GB/s, and it is
     three quarters of the cost.
   - **The ARM's argmax** runs at 0.75 GB/s on cached memory. A microbenchmark
     (`memcpy` from the `O_SYNC` u-dma-buf mapping) gives 4.1 ms for 151936 floats,
     against the runtime's 3.3 ms.
   - **On the device.** The row would not come back: one word would. Two ways:
     - reduce the logits in DDR with REDUCE ARGMAX: about 593 KiB of LD plus 9.5k VE
       cycles, an estimated 0.4–0.5 ms;
     - fold a running argmax into lm_head's epilogue, which also saves lm_head's ST
       of the row.
   - **The gain** is largest for Gemma (up to 1.18×); 1.02–1.05× elsewhere.
   - Design: [`device_argmax_design.md`](device_argmax_design.md) (block maxima and
     their indices as a second output of the decode functions, reduced in lm_head's
     epilogue; stages A1–A6).
6. ~~**MoE prefill (M6)**~~: **done 2027-01-02** (G0–G5 of
   [`moe_prefill_design.md`](moe_prefill_design.md)): Granite's 24-layer prefill on the
   board, bit-exact, 26.1 tok/s, the time to first token 1.62× faster than decoding the
   prompt at 32 and 128 tokens.
7. **FP16 GEMV** (stages F1–F6) if FP16 workloads are wanted, on a variant overlay:
   the overlay of record has no room left.
8. **Release v3.2** once 4 and 6 are on the board (both are, since 2027-01-02).

Running alongside, as the opportunities come:
- the next IREE rebase (once per release) and the upstreaming of 0003 / 0004;
- new model families as generality tests;
- the ARM and power measurements.

## 6. Risks

- **FPGA resources.** The overlay of record uses 90.2% of LUTs, 99.86% of the CLBs
  and 138 of 144 BRAM tiles (2026-12-27). Any new unit (FP16 lanes, an index-carrying
  reduction, MR = 4) must free area elsewhere or go on a variant overlay, as for FP16.
- **The read bridge's timing and area.** 250 MHz in the port logic, and about 6k LUTs
  of room below the XCK26's placement limit (§1.5). The stages separate the clock from
  the width, as K1a / K1b and K2a-1 / K2a-2 did; openTARS shows the bridge fits on this
  device, but without a systolic array beside it.
- **W4A8 quality** (not planned since 2026-12-27). Per-group scales may be needed for acceptable quality, and they
  cost hardware (a rescale per group). The host check comes first for that reason.
- **IREE drift.** Each month on the pinned revision makes the rebase larger; the
  patches that are not upstream (0003, 0004) are the risk.
- **Bit-exactness under new numerics.** FP32 accumulation (FP16) and group rescales
  (W4A8) make the order of operations part of the semantics; each design fixes it
  explicitly so the simulator stays bit-exact (see `fp16_gemv_design.md` §4).
