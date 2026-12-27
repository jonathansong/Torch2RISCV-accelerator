# Multi-row GEMV and control-core local memory: a learning path

A guided route through two pieces of co-design work done in December 2026 on
the KV260:

- **The multi-row GEMV** (G0–G4). The GEMV unit takes two activation rows per
  weight beat (MR = 2), so two sequences decoded together pay for the weight
  stream once. This covers the model, the export, the RTL, the compiler, the
  board, and the work on the epilogue that followed.
- **The control core's local memory** (T0b, T1, T2; "ITCM" in the plan's
  wording). An UltraRAM instruction and data memory for the PicoRV32, behind a
  native-interface router, so that generated RISC-V code no longer fetches every
  instruction from DDR.

The two meet at the end. One overlay carries both, and the core runs the
two-sequence decode loop itself (plan B over `decode2`).

Like the [hardware](hardware_learning_path.md), [LLM](llm_learning_path.md),
[compiler](compiler_learning_path.md) and [MoE](moe_learning_path.md) paths,
each stage pairs reading with the files that implement the idea, a lab and
questions to check yourself. This path is narrower and later than those: it
assumes their core stages (listed in stage 0) and follows two design records
closely.

Canonical records:
- [`multirow_gemv_design.md`](multirow_gemv_design.md) ("MR §N" below);
- [`local_memory_t0b.md`](local_memory_t0b.md) ("T0b §N") and
  [`local_memory_t1.md`](local_memory_t1.md) ("T1 §N", T2 is its §3);
- [`riscv_backend_design.md`](riscv_backend_design.md) ("RV §N"): plan A (§9)
  and plan B (§7.1, over two sequences §7.3).

The history in one paragraph. **G0** (2026-12-25) modelled a decode step from
simulator traces and predicted 1.41–1.74× aggregate throughput for two sequences
sharing the weight stream. **G1** exported two KV slots and a `decode2`
function, and made it bit-exact with single-sequence decode on today's hardware
(about 1.0×, since each row still streams the weights). **G2** added the
two-row GEMV to the RTL. **G3** taught the compiler to emit it. **G4** measured
it on the board (1.26–1.36× at first). Four rounds on the per-row epilogue
(interleaving, a row pitch, merged VE stages, bank placement) took Llama-3.2-1B
to 1.69×. In parallel, **T0b** showed that plan A's generated code was bound by
instruction fetch from DDR (26–27 cycles of AXI wait per access). **T1** added
128 KiB of UltraRAM on a native router. **T2** loaded the decode functions
there: plan A went from 1.20–2.01× of the descriptor lists to 1.02–1.19×. The
two features were merged into one overlay. Plan B was then extended to two rows,
with buffer copies moved onto the accelerator, so the core runs `decode2`'s loop
(Qwen3 95.7 ms per step for two tokens, against 73.8 ms for one).

---

## How to use this path

- **Order.** Stage 0 is prerequisites.
  - Part I, the multi-row GEMV: stages 1–7.
  - Part II, the local memory: stages 8–10. It is independent of part I and can be read first.
  - Part III, both together: stages 11–12.
  - Stage 13: open problems as projects.
- **Each stage has:** *Goal* · *Read* · *In this repo* · *Lab* · *Check
  yourself*.
- **Environment.** `source compiler/env.sh`; Python is `$SA_PY`
  (`build/iree-v3.14.0/venv/bin/python`). The board's configuration is
  `SA_D=16 SA_GEMV_PORTS=4`. Two-row builds add `SA_GEMV_MR=2 SA_GEMV_RPITCH=1`
  to `compile_sa.sh`.
- **Builds that exist** (use them when a lab only reads):
  - `build/hfgen/g1_s2`: SmolLM2-135M, two slots, for the sim.
  - `build/hfgen/g4x/{qwen3,llama}_s2*`: the two-slot builds at each G4 step.
  - `build/deploy_g4lm_{qwen3,llama}`: the bundles of record (MR = 2 on the merged overlay).
  - `build/deploy_g4pb_{qwen3,llama}`: plan B over `decode2`.
  - `build/perfmodel/g0`: the G0 traces.
  - `build/t0b`, `build/t1`, `build/t2`, `build/t2lm2`: the local memory's measurements.
- **Overlays.** `..._pn` (T0b), `..._pn_lm128` (T1), `..._mr2`, `..._pcpi_rp`
  (G4) and `..._pn_lm128_pcpi_rp` (both, the overlay of record). Suffixes
  come from `boards/kv260/scripts/build_bitstream.sh` options.

## The work at a glance

| | Llama-3.2-1B | Qwen3-0.6B | where |
|---|---:|---:|---|
| one sequence (`main`), ms per step | 120.8 | 78.0 | MR §4.11 |
| `decode2` on today's unit (each row streams W) | ≈ 1.0× | ≈ 1.0× | MR §5.3 |
| `decode2`, MR = 2, first board run | 1.32× | 1.36× | MR §4.6 |
| `decode2` after the epilogue work | 142.7 ms, **1.69×** | 109.2 ms, 1.43× | MR §4.9 |
| `decode2`, device copies + the core's loop | 133.2 ms | 95.7 ms | RV §7.3 |
| MR = 4, estimated | 2.8–2.9× | 2.0–2.1× | MR §4.11 |
| plan A / lists, code in DDR | 1.20× | 1.44× | T1 §3.2 |
| plan A / lists, code in the local memory | **1.02×** | **1.06×** | T1 §3.2 |

Two lessons run through both parts:
- **A measured model, then a change.** Every step was predicted from traces
  (`perf_model.py`), checked on the board's event counters, and the model was
  corrected when it was wrong (MR §4.6).
- **Bit-exactness at every layer.** The compiler's output must match the
  functional simulator, the RTL and the board, so a speed-up can never hide a
  numerical change. Every result above is bit-exact.

---

## Stage 0 - Prerequisites from the other paths

**Goal.** Have the pieces this path builds on.

**Read.**
- Hardware path stages 4–5 (the memory hierarchy, `sa_unit`, the GEMV engine,
  SPAD_A / SPAD_B / ACC banks) and stage 2 (PicoRV32, PCPI).
- Compiler path stages 3, 5, 8–11 (descriptors and CAPS, `sahl` / `sahw`, the
  sa HAL driver, verification, the RISC-V backend).
- LLM path stages 5, 6 and 9 (one token on the board, prefill / decode, decode
  as a bandwidth problem).
- [`gemv_walkthrough.md`](gemv_walkthrough.md): one GEMV command from the
  compiler to the unit.

**Check yourself.**
- What does a GEMV command read from SPAD_A, what does it stream from DDR, and
  where do its results go?
- Why is a decode step mostly the weight stream? (LLM path stage 9.)
- What is a descriptor list, and who submits it: the ARM or the PicoRV32?

---

# Part I - The multi-row GEMV

## Stage 1 - The model first: where a step goes and what sharing buys (G0)

**Goal.** Predict the gain of decoding two sequences per step before building
anything, and know how far the prediction can be trusted.

**Read.** MR §1, §3 (the whole of it). [`perf_model.py`](../compiler/tests/perf_model.py)'s
docstring.

**In this repo.**
1. `compiler/tests/perf_model.py`: command-level timing of a simulator trace
   (each engine's busy time, the in-order dispatcher, the scoreboard), with VE
   and front-end calibrations in `build/perfmodel/*_cal.json`.
2. `compiler/tests/multirow_model.py`: from a one-sequence trace, the B = 2
   step under three assumptions (serial, shared with ARM per sequence, shared
   with ARM per step).
3. The validation table MR §3.1: device cycles within 1.2 % of the board with
   nothing fitted. This is what makes the later predictions worth reading.

**Lab.**
```sh
$SA_PY compiler/tests/multirow_model.py --trace build/perfmodel/g0/llama_v314.trace \
    --cal build/perfmodel/qwen3g_cal.json --ports 8
```
Compare its B1 / B2 rows with MR §3.3. Then rerun with `--ports 4` (64 B per
cycle) and see how much a wrong bandwidth inflates the gain (this was the error
MR §4.6 later corrected).

**Check yourself.**
- Why does Llama gain more than Qwen3 from sharing the stream? (MR §3.2: the
  share of Linear exports, and Qwen3's per-row VE work in its fused SwiGLU.)
- Why does the gain fall at long context? (MR §3.3, §3.6.)
- Why does the D16 array never win over a two-row GEMV for M ≤ 16? (MR §3.4.)

## Stage 2 - Two sequences in software, bit-exact (G1)

**Goal.** Run two sequences per step on unchanged hardware, with each row's
logits byte-equal to the sequence run alone.

**Read.** MR §5 (the survey, the experiment and the plan, including the bounds
and fixes in §5.3).

**In this repo.**
1. `compiler/frontend/hf_generic.py --slots S`: K as one slot-major buffer, V
   one buffer per layer and slot, functions `main_s` / `prefill_s` /
   `prefill_kv_s` and `decodeS` (`input_ids[1, S]`, each row masked at its own
   position, `valid` for the longest row).
2. The engine (`compiler/runtime/llm/sa_llm.h`): sessions bound to slots,
   `sa_llm_eval_batch`, `sa_llm_n_slots`.
3. The compiler fixes bit-exactness needed:
   - a chunk attention of other than D rows falls back to one decode attention
     per row (lit `sahl_attn_rows.mlir`);
   - the last writer of a reused buffer (lit `sahl_attn_reuse.mlir`);
   - the FFN's h bound in ACC (MR §5.3, "Bound").
4. `compiler/tests/test_llm_slots.py`: S1–S4 (byte-equality), S6 (timing), S7
   (profile).

**Lab.**
```sh
# the sim server must run (compiler/sim/sa_sim_server.py), as for test_llm_engine.py
$SA_PY compiler/tests/test_llm_slots.py --dir build/hfgen/g1_s2 --n-vocab 49152 --mb 512
```

**Check yourself.**
- The two-row prefill diverged by 1–2 ulp in the second chunk only. Why only
  there, and why was the Linear layer not the cause? (MR §5.2.)
- Why is `valid` one vector for both rows, and what does that cost when the two
  sequences have very different lengths? (MR §6.)
- Why is `decode2` about 1.0× on the MR = 1 unit even with every kernel fused?

## Stage 3 - The hardware: one weight beat, two rows (G2)

**Goal.** Understand the smallest change to the GEMV unit that shares the
stream, and how a bundle and an overlay agree on it.

**Read.** MR §2 (the free bits and limits checked in the code), §4.1–4.4.

**In this repo.**
1. `rtl/sysarray/sa_gemv.v`: the x buffer at 512 words, rows interleaved in the
   halves of each word (`{x1[k..k+7], x0[k..k+7]}`); a second multiplier set and
   accumulator (`am1`); writeback of row 0's strips, then row 1's.
2. `rtl/sysarray/sa_ld.v` (the two-beat pairing), `sa_sched.v` (result and x
   ranges, M > MR is a SHAPE error), `sa_cmdfetch.v` / `sa_pcpi.v` (M − 1 in
   w3[60:59] / rs2[20:19]), `sa_legacy.v` (CAPS bit 28).
3. The loader's CAPS mask (`compiler/runtime/sa/sa_loader.c`): a bundle that
   needs MR = 2 is refused on an MR = 1 overlay. Old hardware would otherwise
   ignore the bits and silently compute one row.
4. The oracle: `llm/sa_funcsim.py` (`rows`, `gemv_mr`), `llm/test_funcsim.py`.

**Lab.**
```sh
make -C rtl/sysarray testmr        # xsim, 6 configurations
$SA_PY llm/test_funcsim.py
```
Read the `testmr` target's comments: which case checks that an MR = 1 unit
refuses M = 2?

**Check yourself.**
- Why does the interleaved x layout need no new BRAM, and why is 4,080 the
  largest K? (MR §2, §4.2.)
- The resources: +128 DSPs and about +4k LUTs. Which parts of the design cost
  which? (MR §4.3, §4.4.)
- Why carry M in every command instead of a configuration register?

## Stage 4 - The compiler emits two-row commands (G3)

**Goal.** Follow a pair of rows from `sahl.gemv` to the descriptor word, and
see where pairs are and are not taken.

**Read.** MR §4.5, and the "Done" paragraph of §4.6 (pairs over several K
blocks).

**In this repo.**
1. `--iree-sa-gemv-mr=2`: `sahl.gemv` takes x `[M, K]` and acc `[M·S, D]`;
   `sahl-to-sahw` sets `gemv_rows` (lit `sahl_gemv_rows.mlir`).
2. `compiler/plugins/sa/transforms/SahlExpandKernels.cpp`:
   `expandLinearFewRows`, `expandFfnFewRows`, the pair over K blocks (each
   block's two rows in a `[2, kb]` buffer of their own).
3. What stays one row: an odd row, attention's P·V (its "weights" are each
   sequence's own V cache), a layer the pair does not cover.
4. The golden corpus (`compiler/tests/golden.py`) unchanged at MR = 1: a new
   option must not move a byte of the old output.

**Lab.**
```sh
$IREE_BUILD/llvm-project/bin/llvm-lit -v compiler/plugins/sa/test/sahl_gemv_rows.mlir
$SA_PY compiler/tests/dispatch_check.py <sources> <binaries> --t 16      # on a g4x build
```
In a two-slot build's dispatch sources, find the Llama `down_proj` pair
(K = 8192) and count its weight-stream commands (24, MR §4.6).

**Check yourself.**
- Why did `down_proj` stream its weights once per row before the K-block fix,
  and why did the fix need no hardware change?
- Why does decode attention stay per row even at MR = 2?

## Stage 5 - The board, and a model that was wrong (G4)

**Goal.** Measure, compare with the prediction, and find which side was wrong.

**Read.** MR §4.6 (the profile, the corrected model, the per-kind table).

**In this repo.**
1. A bundle's `board_slots.sh` and `board_profile.sh` (generated next to
   `test_llm_slots.py` in `build/deploy_g4*`).
   - Pass 1: the steps as in service.
   - Pass 2: one list per dispatch with the event counters.
2. `compiler/tests/slots_profile_compare.py`: the trace's model per export
   against the board's counters.
3. `build/deploy_g4_{qwen3,llama}/results`: the logs and counters.

**Lab.** With a G4 bundle's `results/` and its trace:
```sh
$SA_PY compiler/tests/slots_profile_compare.py --trace <trace> --board <perf csv> \
    --steps 2 --main-lists 548 --decode2-lists 728 --cal build/perfmodel/qwen3g_cal.json
```
Find the kinds whose `decode2 / main` ratio is far above the Linear exports'
1.41, and say what they have in common.

**Check yourself.**
- G3's model gave 1.58×, the board 1.26×. Why was the unit not at fault? (MR
  §4.6: 64 B / cycle and uncalibrated VE doubled the stream's share.)
- After the change, what doubles per step and what does not? (LD busy +5 %; VE
  2.2×; attention and norms per row.)

## Stage 6 - The per-row epilogue: in-order dispatch, a row pitch, merged VE stages

**Goal.** Make the work that does not share (each row's gating and
quantization) hide under the stream that does.

**Read.** MR §5.3 from "Why: in-order dispatch" to the end, then §4.7 and §4.8.

**In this repo.**
1. **Interleaving** (`expandFfn`, pairs only): one GEMV of the next chunk,
   then one group of this chunk's gating. The same commands in another order,
   so that the in-order dispatcher does not hold the stream behind a run of VE
   commands.
2. **The row pitch** (MR §4.7): one 16-bit field in LD w4[15:0], CAPS bit 29,
   `--iree-sa-gemv-row-pitch`. Row 1's results start at `C + P`, so each row's
   accumulator is contiguous and its epilogue is one row's operations over the
   whole chunk (lit `sahl_gemv_rpitch.mlir`; `make testmr`).
3. **Merged VE stages** (MR §4.8): `sahw-fuse-ve`'s liveness rule (a later
   write ends a live range), and an fp32 scalar as a dynamic A through LDPARAM
   (`onlyScaled` in `SahlKernels.h`; lit `sahl_to_sahw.mlir` `scaled_by_param`).
   A row's gating goes from 12 commands to 6.

**Lab.** Compare the counters per call of Llama's FFN pair across
`build/deploy_g4rp_llama/results` and `build/deploy_g4sc_llama/results`: VE
commands, VE active, `HAZ_VE`, LD busy. Which fell, and did the time fall as
much?

**Check yourself.**
- The row pitch cut VE commands 3× but the time much less. Why? (MR §4.7: the
  fp32 VE's element throughput.)
- Why are the merged commands bit-exact with the separate ones? (MR §4.8: each
  stage rounds like its operation.)
- Why may LDPARAM only read a binding the dispatch does not write?

## Stage 7 - Placement is part of the schedule

**Goal.** See a false dependence created by the memory allocator, and remove it
by placement rather than hardware.

**Read.** MR §4.9 (including the rejected first try and the co-design note).
[`local_memory_planning.md`](local_memory_planning.md) §1 (how the allocator
places buffers).

**In this repo.**
1. The scoreboard tracks hazards per bank half (`rtl/sysarray/sa_sched.v`), so
   address-disjoint work in the same half is serialized.
2. `FfnPair::hs` (h split over the banks, `sa.prefer_bank`), `FfnTail` (the
   amax in the chunks), the tapered last chunks: all in `SahlExpandKernels.cpp`.
3. `compiler/plugins/sa/transforms/SahlLocalMemory.h`: bump allocation with
   scopes, which decides which bank a temporary lands in.

**Lab.** In `perf_model.py`, `Arch(ooo=True)` selects `run_list_ooo`: a
scoreboard with range checks, and a blocked command no longer blocks later
independent ones (the "H2" scenario in `SCENARIOS`). Time the pair's commands
from the §4.8 and §4.9 traces with both `run_list` and `run_list_ooo`. The
placement fix should get almost all of what the finer hardware would: 290.3k
against 289.9k cycles per call (MR §4.9).

**Check yourself.**
- Why was the per-group gating faster in the model and slower on the board?
- What would an allocator need to know to make this placement by itself?
  (Each chunk's working set, and which bank the next chunk's GEMVs write.)

---

# Part II - The control core's local memory

## Stage 8 - Why: plan A is bound by instruction fetch (T0b)

**Goal.** Measure what the control core's memory path costs, in isolation,
before building a memory.

**Read.** RV §9.10 and §9.12 (plan A's time); T0b in full.

**In this repo.**
1. `rtl/pico/pico_native.v`: PicoRV32 on its native memory interface behind an
   address router. Program BRAM at one cycle, counters at `0xC0008000`,
   everything else through `picorv32_axi_adapter` to DDR.
2. `firmware/membench` (`bench.S`): position-independent kernels (ALU 32/16-bit,
   PCPI, loads, stores), each run from BRAM and from a DDR copy.
3. `compiler/tests/board_membench.py`, results in `build/t0b/`.

**Lab.**
```sh
cd firmware/membench && make sim PICO_NATIVE=1
```
Then read the T0b §3 table: ablations A (code in DDR), B (BRAM through AXI)
and C (BRAM on the native router).

**Check yourself.**
- About half of a DDR fetch was the AXI path itself. How do ablations B and C
  show that?
- Why do 16-bit encodings help more when fetches are slow?
- Why did plan A gain 4–5 ms on the native core although its code was still in
  DDR?

## Stage 9 - The memory: UltraRAM on the router (T1)

**Goal.** Add 128 KiB of instruction and data memory that both the core and
the ARM can reach, and check it runs at the core's own CPI.

**Read.** T1 §1–2.

**In this repo.**
1. `rtl/pico/pico_lmem.v`: `xpm_memory_tdpram`, `MEMORY_PRIMITIVE "ultra"`,
   `no_change` writes, a read register stage. UltraRAM has no initial contents
   and needs one clock on both ports.
2. The router's version 2: `LMEM_BASE` `0xC0020000`, `LMEM_LAT`, counters 8–12,
   ID `0x7C0B0002`.
3. The ARM side: `lmemController` (`axi_bram_ctrl`) at `0xA0040000`. The
   accelerator's DMA cannot reach this memory: no device-visible address points
   into it.
4. `build_bitstream.sh ... -pico_native 1 -pico_lmem 128` (suffix `_lm128`).

**Lab.**
```sh
cd firmware/membench && make sim PICO_NATIVE=1 SIM_LMEM=131072 SIM_LMEM_LAT=1
cd firmware/membench && make sim PICO_NATIVE=1 SIM_LMEM=131072 SIM_LMEM_LAT=2
```
What does a second cycle of read latency cost per instruction? (T1 §2: 0.6–1.1.)

**Check yourself.**
- Why must port B's clock be the same `pl_clk0` as the core's?
- Why can the loader, and not the bitstream, give the memory its contents?

## Stage 10 - Loading the code there (T2)

**Goal.** Put the decode functions in the local memory and call them there
unchanged, and find the gap that is left.

**Read.** RV §9.11 (one executable per kernel, position independence); T1 §3.

**In this repo.**
1. `compiler/plugins/sa/transforms/SahwToRiscv.cpp`'s checks: no relocations,
   data or calls in an export. That is what lets a copy run anywhere.
2. `compiler/runtime/test/board_launcher.py`: finds `lmemController` in the
   `.hwh` and passes `SA_BOARD_LMEM=<ARM address>:<bytes>:<core address>`.
3. `compiler/runtime/sa/sa_loader.c` (`SA_RV=embedded`): each export's code is
   copied to DDR and, while it fits, into the local memory; `RT_CALL` and plan
   B's `RVS_CALL` then call the local copy. `SA_RV_LMEM_SKIP` (default
   `prefill`), `SA_RV_LMEM=0`.
4. `compiler/tests/rv_perf.py`, `board_rvperf.py`: per-dispatch windows, the
   core's CPI, idle and starve time.
5. `compiler/tests/rv_codesize.py`: a step's working set against the memory.

**Lab.**
```sh
$SA_PY compiler/tests/rv_codesize.py <bundle>/sa.vmfb <bundle profile perf.csv>
```
Is Llama's decode working set (44,928 bytes) below 128 KiB with room for which
prefill exports?

**Check yourself.**
- With code in the local memory, plan A's idle and starve time fell from 31–53
  ms to about 3.5 ms per step. Where is the remaining 2 ms? (T1 §3.2: short
  commands where the core issues slower than the unit finishes.)
- Why does prefill stay in DDR?
- On Qwen3 the core now stalls 46 ms per step on a full queue. What does that
  say about the next bottleneck?

---

# Part III - Both together

## Stage 11 - One overlay, and the core runs `decode2`'s loop

**Goal.** Combine the two features in one bitstream and take the ARM out of the
two-sequence decode loop.

**Read.** MR §4.10; RV §7.1 (plan B), §7.3 (plan B over `decodeS`).

**In this repo.**
1. The merged overlay: `-pico_native 1 -pico_lmem 128` with the `_rp` options.
   +560 LUTs, the two features cost each other nothing (MR §4.10).
2. `firmware/include/rvsched.h` (RVS2, rt_fw v8): `RVS_T_ROWS`, `RVS_T_ROWIN`,
   the bucket from the longest row, the argmax per row, `RVS_O_STRIDE`.
3. `compiler/runtime/sa/sa_rvsched.c`: `sa_rvsched_run_rows`; the dry-mode
   recording of each bucket's lists.
4. `compiler/runtime/sa/sa_context.c` `sa_context_batch_copy`: a buffer copy as
   LD / ST through ACC in the batch, its ranges in the FENCE masks.
   `compiler/tests/host_copies.py` finds the copies in an export.
5. `sa-llm-run --slot_tokens 'a,..;b,..' [--rvsched]`
   (`compiler/runtime/tools/sa_llm_run.c`), `compiler/tests/board_rvsched_rows.py`.
6. `firmware/sim/tb_system.v` RING_TEST: rt_fw v8 on picorv32 + sa_unit.

**Lab.**
```sh
$SA_PY compiler/tests/host_copies.py <a two-slot export's stream IR>   # decode2: 4 copies
cd firmware/rt && make sim                                             # RING_TEST, rt_fw v8
```
Then on the sim, run `sa-llm-run --slot_tokens` with and without `--rvsched`
on `build/hfgen/g1_s2` (two argmax modules: `argmax_module.py --vocab V` and
`--vocab 2V --block <the one-row block>`). Both rows' tokens must equal each
sequence run alone.

**Check yourself.**
- Why did the four 2304-byte copies stop plan B, and why are they safe in ACC
  between dispatches?
- The ARM spent 12–17 ms outside the device per `decode2` step, but the core's
  loop saved only 6–9 ms. Where did the rest go?
- The core's own work per step is two argmax scans. What hardware change
  removes it?

## Stage 12 - The design space: MR = 4 and what else the budget buys

**Goal.** Estimate the next step from measurements, and weigh it against the
same budget spent another way.

**Read.** MR §4.11; [`future_work.md`](future_work.md) §1.5 (W4A8, FP16 GEMV).

**In this repo.** `compiler/tests/mr_extrapolate.py`: from the board's MR = 2
counters per export, the two-row Linear exports' stream stays, the VE work per
row doubles, the one-row exports double. At MR = 2 it returns the measured step.

**Lab.**
```sh
$SA_PY compiler/tests/mr_extrapolate.py build/deploy_g4tp_llama/results/profile_perf_20261227_030403.csv \
    --wall-main 120.82 --wall-decode2 139.98 --mr 4
```

**Check yourself.**
- Why can the multipliers not be time-shared between four rows?
- MR = 4 gives Llama 2.8–2.9× but needs about 8k LUTs on a device at 99.86 %
  CLB. What does W4A8 give for the same multipliers, for one sequence and for
  two?
- At MR = 4 the ARM's per-row work grows to 14–22 % of the step. How does
  stage 11 change that estimate?

---

## Stage 13 - Open problems as projects

Each is a co-design question: the hardware, the compiler and the runtime
together.

1. **Prefill on the two-row unit (G0b).** Chunks of 16 rows run on the array
   today. With MR = 2 they would need 8 passes at equal weight time, but the
   per-row VE work differs (MR §3.4, §6).
2. **Per-row attention lengths.** One `valid` vector wastes the shorter row's
   attention. Two dynamic dimensions in the export, and a kernel that takes
   them (MR §6).
3. **An index-carrying max reduction.** The argmax's index from the
   accelerator, so the core reads one word per row instead of scanning (RV
   §7.1, §7.3).
4. **Finer hazard tracking or a placement-aware allocator.** Range-checked
   scoreboarding against the compiler's bank placement (MR §4.9), and
   lifetime-based planning ([`local_memory_planning.md`](local_memory_planning.md)).
5. **Shorter commands for plan A.** P·V and the norms are where the core still
   issues slower than the unit (T1 §3.2).
6. **Other uses of the local memory.** Data (the VE's scalars, the argmax's
   block maxima), prefill's hot exports, the two-row variants
   (`local_memory_planning.md`, T1 §3.3).
7. **Serving two slots.** llama.cpp and vLLM through the engine's
   `sa_llm_eval_batch` and plan B rows (MR §6,
   [`../integrations/llama_vllm_framework_integration.en.md`](../integrations/llama_vllm_framework_integration.en.md)).

---

## Reading map (files by stage)

| Stage | Docs | Code and tools |
|---|---|---|
| 1 | MR §1, §3 | `compiler/tests/perf_model.py`, `multirow_model.py` |
| 2 | MR §5 | `compiler/frontend/hf_generic.py`, `compiler/runtime/llm/sa_llm.h`, `test_llm_slots.py`, lit `sahl_attn_rows.mlir`, `sahl_attn_reuse.mlir` |
| 3 | MR §2, §4.1–4.4 | `rtl/sysarray/sa_gemv.v`, `sa_ld.v`, `sa_sched.v`, `sa_cmdfetch.v`, `sa_pcpi.v`, `sa_legacy.v`, `llm/sa_funcsim.py`, `make testmr` |
| 4 | MR §4.5–4.6 | `SahlExpandKernels.cpp` (`expandLinearFewRows`, `expandFfnFewRows`), lit `sahl_gemv_rows.mlir`, `golden.py`, `dispatch_check.py` |
| 5 | MR §4.6 | `board_slots.sh`, `board_profile.sh` (in the bundles), `slots_profile_compare.py` |
| 6 | MR §5.3, §4.7–4.8 | `expandFfn`, lit `sahl_gemv_rpitch.mlir`, `sahl_to_sahw.mlir`, `SahlKernels.h` |
| 7 | MR §4.9, `local_memory_planning.md` §1 | `SahlExpandKernels.cpp` (`FfnPair::hs`, `FfnTail`), `SahlLocalMemory.h`, `sa_sched.v` |
| 8 | RV §9.10–9.12, T0b | `rtl/pico/pico_native.v`, `firmware/membench`, `board_membench.py` |
| 9 | T1 §1–2 | `rtl/pico/pico_lmem.v`, `build_bitstream.sh -pico_lmem` |
| 10 | RV §9.11, T1 §3 | `SahwToRiscv.cpp`, `sa_loader.c`, `board_launcher.py`, `rv_perf.py`, `rv_codesize.py` |
| 11 | MR §4.10, RV §7.1, §7.3 | `firmware/include/rvsched.h`, `sa_rvsched.c`, `sa_context.c`, `sa_llm_run.c`, `board_rvsched_rows.py`, `tb_system.v` |
| 12 | MR §4.11, `future_work.md` §1.5 | `mr_extrapolate.py` |
