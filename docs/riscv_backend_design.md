# C7: a RISC-V backend for the sa accelerator (design 2026-10-15, done 2026-10-16)

Status: **done 2026-10-16**. Everything below is accepted on the board for Gemma-3-270M, Qwen3-0.6B and Llama-3.2-1B (tokens identical, logits bit-exact); §0 has the overview, and the answers to the ASIC questions are in §8 and §9.10:
- plan B, the decode loop on the PicoRV32 (§7.1);
- plan A, every dispatch as generated RISC-V code, from the `.ll` (S1–S3) and embedded in `sa.vmfb` by iree-compile (S4) (§9);
- R5, an llvm-cpu kernel on the core (§5);
- the code size against a TCM / I-cache (§8) and the performance-counter breakdown (§9.10);
- one executable per kernel instead of one per layer (§9.11, on by default in `compile_sa.sh` since 2026-10-17): a decode step's rv32 code is 20–41 KB instead of 65–288 KB.

C7 is the optional stage of
[`iree_compiler_plan.md`](iree_compiler_plan.md) §8.10. Its purpose here is to
prepare a future ASIC NPU: a small programmable core next to the
accelerator that issues its commands and runs the scalar code the
accelerator cannot (control flow over data, sampling). The KV260 overlay
already has such a core (PicoRV32), so the questions an ASIC design would
ask can be measured on it before any silicon decision: how fast must the
core issue commands, where must its code live, and which parts of a model
should it run.

## 0. The paths at a glance (2026-10-16)

Two independent questions decide how a decode step reaches the accelerator: **who sequences the step** (the ARM or the PicoRV32) and **how each command is encoded** (a descriptor list the fetch unit executes, or PCPI instructions the core issues). The paths below are combinations of the two, plus the scalar code of model C.

| Path | Who sequences a step | How commands reach the unit | Switch | Status |
|---|---|---|---|---|
| **Default** (L6-IREE) | the ARM: IREE VM + sa HAL driver build one or two lists per step; `rt_fw` only `mat_submit`s ring entries | descriptor lists (templates from the descriptor backend, `SETREG` + `CALL` per dispatch) | none | the main line; every board result of the compiler plan |
| **Plan B** (§7.1, model B) | **the PicoRV32** runs the decode loop (`rt_fw` `RT_RUN_SCHED`); the ARM records each attention-length bucket's lists once, then waits | the same descriptor lists, recorded, patched per bucket | `sa-llm-run --rvsched` | **accepted on the board** 2026-10-16 (Gemma-3, Qwen3, Llama-3.2: tokens identical, logits bit-exact) |
| **Plan A** (§9, model A) | per dispatch the ARM (`RT_CALL`, S2); from S3 plan B's loop on the core | **generated RISC-V code** (sahw → LLVM IR → rv32imc) issues each command over PCPI; no descriptors | `--iree-sa-emit-riscv` (compiler), `SA_RV` (runtime) | **S1 done**, **S2 and S3 accepted on the board** 2026-10-16: the whole Qwen3-0.6B with every dispatch as generated RISC-V code (bit-exact, decode 335 ms per step with commands specialized at compile time), and inside plan B's loop (932 calls + 1 list per step, the ARM idle, 338 ms per step); Gemma-3-270M likewise (618 calls per step, bit-exact); **S4 accepted on the board** 2026-10-16: the code compiled by iree-compile itself and embedded in `sa.vmfb` (`--iree-sa-riscv`, `SA_RV=embedded`), Qwen3, Gemma-3 and Llama-3.2 bit-exact; Qwen3 decode 173 ms per step per dispatch and 163–170 ms inside plan B's loop, about twice as fast as S2/S3 (§9.3) (§9.6, §9.8, §9.9) |
| R2 / R3 first form (§6) | a test firmware (`firmware/rvb`) | straight-line C generated from a trace, over PCPI | `board_run.py rvb` | done (12 runs bit-identical on the board); a single-dispatch experiment, superseded by plan A's code generator |
| **Model C / R5** (§3, §5) | — (scalar kernels, not a scheduling path) | the core computes itself: kernels (argmax, top-k sampling) compiled by IREE's llvm-cpu for riscv32 | — | **accepted on the board** 2026-10-16 (§5): plan B's block argmax as a kernel compiled by llvm-cpu for riscv32 (362 bytes with the ABI shim and soft float), called by the core in the decode loop of Qwen3, Gemma-3 and Llama-3.2, tokens identical; a flow demonstration (about 7 µs per element) |

How they relate:

- **Plan B changes the sequencer, plan A the command encoding.** Plan B is the ASIC shape "small control core + command DMA": the core decides what runs next, the fetch unit streams the commands. Plan A removes the descriptors: the core's code is the command stream, which needs a real compiler backend (§9) and measures what an ASIC core without a command DMA would have to sustain.
- **They compose.** Plan A's S3 runs inside plan B's loop: the step table marks each dispatch "call" (plan A's function) or "list" (its recorded descriptors), so a dispatch not yet covered by plan A falls back to the list in the same step. The end state is a decode step driven entirely by the core and generated code, the ARM idle.
- **Model C is orthogonal**: it adds scalar computation on the core (today plan B's argmax is a block-max dispatch plus a scan in rt_fw, §7.1), usable from either sequencer.
- **All coexist.** Each is opt-in (the switches above); the default path's binaries, the golden corpus and every existing bundle are unchanged. Plan B and plan A use the existing `_pcpi` overlay (GEMV over PCPI, CAPS bit 26); no path needs a new bitstream. rt_fw serves the list entries, `RT_RUN_SCHED` (v3; RVS2 tables with calls v5, the R5 kernel v6) and `RT_CALL` (v4) side by side; v7 adds the core's instructions retired and the event counters on calls and schedules (§9.10).

## 1. What the KV260 overlay provides (checked 2026-10-15)

| Item | Fact | Source |
|---|---|---|
| Core | PicoRV32 rv32imc (MUL, DIV, compressed), `ENABLE_PCPI`, reset at 0xC0000000, stack at 0xC0002000; clocked by `riscv_clk` | `boards/kv260/scripts/pico_processor.tcl` |
| Program memory | 8 KB BRAM at 0xC0000000 (`link.ld`: 0x1E00 for code + data, the stack above), dual-ported to the ARM (`S_AXI_MEM`) | `firmware/common/link.ld` |
| DDR | 0x00000000–0x7FFFFFFF through `M_AXI_DDR` (HP0) on the same AXI interconnect as the BRAM: **the core can execute from DDR**, uncached (every instruction fetch is an AXI read) | `kv260_bd.tcl` address map |
| Accelerator CSRs | 0x80000000 (4 KB), `M_AXI_PERIPH` | `kv260_bd.tcl` |
| Resident firmware | `firmware/rt/rt_fw.c`, 688 bytes: serves the ARM's submission ring, one `mat_submit` per entry, completion records, `mat_notify` | `firmware/rt` |
| Command issue by the core | PCPI custom-0: funct7 = 1 matrix / DMA (`mat_cfg` keys, `mat_load`, `mat_store`, `mat_exec`, `mat_fence`, `mat_perf`, `mat_submit`, `mat_notify`), funct7 = 2 vector (`vec_cfg` keys 0–15 including the fp32 L2 fields, `vec_run`, TRANSPOSE through op 6 + S) | `docs/custom_isa_encoding.md`, `firmware/include/sysarray_intrinsics.h`, `rtl/sysarray/sa_pcpi.v` |
| Command arbitration | legacy sequencer > descriptor fetch unit > PCPI into the same in-order scheduler queue; PCPI commands are held while a list runs | `rtl/sysarray/sa_unit.v` |
| Not reachable by PCPI | **LD mode GEMV** (CAPS bit 25: "descriptors only": strips, C step and x word have no `mat_cfg` keys), and the fetch unit's own constructs (`LOOP_END`, `SETREG`, `LDPARAM`, `CALL` / `RET`, dynamic fields), which a program replaces by its own loops and registers | `sysarray_intrinsics.h` |
| Earlier measurement | M5 on the Z1: descriptor lists run front-end-bound work 1.2–4.2× faster than the same commands issued over PCPI, large GEMMs unchanged | `double_buffer_design.md` §10.5 |
| Toolchain | the system clang builds rv32imc firmware (`firmware/common.mk`); **iree-compile has neither the llvm-cpu backend nor LLVM's RISC-V target** (`IREE_TARGET_BACKEND_LLVM_CPU=OFF`, `LLVM_TARGETS_TO_BUILD=X86`) | `build/iree/build-compiler/CMakeCache.txt` |

## 2. How fast commands must be issued

The cycle model over the decode executables of a 2-layer Qwen3 (`compiler/tests/issue_rate.py build/hfgen/qwen3_l2_e2e_qf`, T = 64, unique executables, four-port overlay):

| Dispatch kind | Commands | Cycles | Cycles per command |
|---|---:|---:|---:|
| GEMV (weight streams) | 7467 | 3.00M | 402 |
| attention (q · Kᵀ, p · V) | 396 | 69.5k | 176 |
| reductions (norms, softmax) | 166 | 26.2k | 158 |
| other elementwise | 158 | 62.8k | 398 |
| all | 8187 | 3.16M | 386 |

The tightest executables need a command every **75 cycles** (p · V) to **90–140 cycles** (the softmax and norm reductions); SmolLM2 (head_dim 64) down to **64 cycles** (p · V), 400 on average; the descriptor fetch unit spends about 24 cycles per descriptor (`perf_model` `f_desc`). A command over PCPI is a few `mat_cfg` / `vec_cfg` writes plus the command itself (a load: 4 + 1 custom instructions; an fp VE: up to 8 + 1) and the address arithmetic: on PicoRV32 (no pipelining, a few cycles per instruction from BRAM, more for a PCPI handshake) that is several tens of cycles from BRAM and several hundred from DDR (each instruction an uncached AXI read). So:
- **code in BRAM** keeps up with GEMV-bound work and is close to the limit for attention and reductions;
- **code in DDR** is too slow for anything but the weight streams;
- an ASIC core needs either tightly coupled instruction memory (or an I-cache) of the size of the hot loops, or a command format the core can issue in one instruction (a descriptor pushed from registers instead of a sequence of `mat_cfg`). These estimates are to be replaced by measurements (step R1 below).

## 3. Execution models

**A. The core runs a dispatch's commands.** The compiler emits one RISC-V function per export instead of (or beside) its descriptor list: BASE / PARAM registers become function arguments and local variables, `LOOP_END` a loop, dynamic fields plain register values, `LDPARAM` a load. The ARM launches it through the ring (a new entry type "call": code address, argument block with the binding addresses and push constants); `rt_fw` calls it and writes the completion record as for a list. Strength: full control flow and no limit of two dynamic fields per command. Weakness on this overlay: issue speed (§2) and GEMV, which only descriptors reach.

**B. The core sequences descriptor lists.** The compiler still emits descriptor lists; the core runs the small control program around them: it computes dynamic values (lengths, offsets, loop counts) with full scalar code, patches or selects lists, and `mat_submit`s them. The heavy command streams keep the fetch unit's rate and GEMV; the core only adds what descriptors cannot express. This is the likely shape of an ASIC design (a scalar core plus a command DMA), and it is what `rt_fw` already does in its simplest form.

**C. The core runs general scalar code** compiled by IREE's llvm-cpu backend for riscv32 (argmax / top-k sampling, small reductions the accelerator does badly), as a host-fallback variant whose host is the PicoRV32 instead of the ARM.

The pre-research should measure A against B on the same dispatches (§5) and demonstrate C on one sampling kernel.

## 4. Mapping `sahw` to the core

| `sahw` | Descriptor path | Model A (RISC-V code) |
|---|---|---|
| `sahw.template` / `body` / `head` / `prefix` | one export's list, the driver's list scheduling | one function `void f(const uint32_t *base, const uint32_t *pc)`; prefix / head as separate functions or dropped (cross-dispatch scheduling becomes a call order) |
| `sahw.base`, `sahw.param` (setup entries: binding + f(push constant)) | patched by the runtime into BASE / PARAM | computed at function entry from the arguments (the `Lin` form: `((pc * mul) >> shift) + add`) |
| `sahw.private` | a PARAM owned by the template | a local variable |
| `sahw.ld` / `st` (LINEAR, INTERLEAVE) | LD / ST descriptor | `mat_cfg_load` / `mat_cfg_store` + `mat_load` / `mat_store`; dynamic fields as register operands |
| `sahw.ld` mode GEMV | LD descriptor (CAPS bit 25) | **not available today**: model B (a one-command list), or the proposed `gemv_run` (§4.1, hardware change) |
| `sahw.ex` | EX | `mat_cfg_exec` (repeat, B / C steps, C row) + `mat_exec` |
| `sahw.ve`, `sahw.transpose` | VE | `vec_cfg` keys 0–15 (only the changed ones: the emitter tracks the configuration state) + `vec_run` |
| `sahw.loop` (`LOOP_END`, dynamic count) | fetch-unit loop, strides added to two PARAMs | a `for` loop; strides added to the variables |
| `sahw.setreg` | SETREG | assignments |
| `sahw.ldparam` | LDPARAM (mem32 × mul + add) | a 32-bit load from DDR (uncached, coherent with the ARM's writes after its flush) |
| `sahw.fence` (mask) | FENCE | `mat_fence(mask)` |
| fence-before flags, list END | | `mat_fence(0)` before return |

### 4.1 GEMV over PCPI (`gemv_cfg` / `gemv_run`, funct7 = 3; RTL and simulation 2026-10-15; in the `_pcpi` overlay, CAPS bit 26: on the board since 2026-10-15 (§6), used by every plan A run (§9))

GEMV is LD mode 2 with three fields only the descriptor path fills (`xword`, `cstep`, `acc`: descriptor w3[58:34], `pkt_ldg` in `sa_defs.vh`); the PCPI decoder builds LDs with `pkt_ld`, so a GEMV over PCPI would go out with cstep = 0 (a shape error). The proposal gives it its own group, in the style of `mat_exec`: what changes per chunk in the two source registers, what stays per layer in sticky configuration.

| funct7 / funct3 | Mnemonic | Operands | Semantics |
|---|---|---|---|
| 3 / 0 | `gemv_cfg` | rs1 = key, rs2 = value | key 0 `KBYTES`: bytes per strip = K × 16 (a multiple of 256, ≤ 65535; reset 256); key 1 `PITCH`: DDR bytes between strips (reset 256); key 2 `XWORD`: SPAD_A word of x (reset 0); key 3 `CSTEP`: ACC words between strips' results (1 … 255, reset 1). Registers of the PCPI front end (as `mat_cfg`'s LD keys): no wait |
| 3 / 1 | `gemv_run` | rs1 = DDR address of strip 0 (16-byte aligned); rs2 = `acc << 28 \| (strips − 1) << 16 \| C` | One LD in mode GEMV: for s < strips (1 … 8), ACC word C + s · CSTEP (+)= x · W_s, x = KBYTES / 16 int8 from SPAD_A word XWORD, W_s at rs1 + s · PITCH. Same command as the descriptor's (`pkt_ldg`), so the same engine (LD), scoreboard, ports and errors; returns once queued |

- A decode GEMV chunk is then one `gemv_run` (K split: the second block's `acc` = 1 in the same register), against a `mat_cfg` per changed field plus `mat_load` with LD mode keys extended.
- **Implemented** (RTL, simulation): `sa_pcpi.v` decodes funct7 = 3 funct3 0–1 when built with `GEMV` (four configuration registers, the descriptor's `pkt_ldg`; the funct7 = 1 checks now compare the whole funct7, which bit 0 alone no longer identifies); CAPS bit 26 (`sa_legacy.v`, set with bit 25); `sysarray_intrinsics.h`: `SA_CAPS_GEMV_PCPI`, `gemv_cfg`, `gemv_cfg_all`, `gemv_run` (rv32imc output checked: funct7 = 3, funct3 0 / 1). `tb_sa_unit` (`GEN="D=16 DMA_W=128 GEMV=1"`): the descriptor cases repeated over PCPI against the same reference (3 strips C step 2, accumulate with x resident and the x words read 4 then 0, 8 strips K = 256 across the SPAD_A banks, the configuration kept between runs), errors (DDR not 16-byte aligned, K bytes not a multiple of 256: the descriptor's error codes), funct7 = 3 funct3 = 2 unclaimed; without `GEMV` funct7 = 3 is unclaimed (traps). Two GEMV chunks issue as `gemv_cfg_all` once and one `gemv_run` each (about 20 rv32 instructions for the pair, the configuration included). Logic: four registers and the decode; a new bitstream for the board (not built).
- The encodings funct7 = 3 funct3 ≥ 2 and funct7 ≥ 4 stay unclaimed (trap).

The emitter needs the same register setup the serializer has (`SahwSerialize.cpp`) and the VE / EX field packing (`DescList.h`); writing it beside the serializer keeps the two encodings consistent.

## 5. Plan (R1–R5; status 2026-10-16: R1, R2, R3 and R5 done, R4 superseded by plan B)

| Step | Content | Needs | Estimate |
|---|---|---|---|
| R1 | (done 2026-10-16: the RVB cases on the board, §6, give PCPI against the list from BRAM and from DDR, and plan A's runs give it over whole models, §9.3; the performance-counter breakdown is §9.10: about 27 cycles per instruction fetched from DDR, 9–11 instructions per command) **Measure the issue cost**: a firmware loop issuing the commands of one recorded dispatch (from a funcsim trace) over PCPI from BRAM and from DDR, against the same list through `mat_submit`; on the board with the performance counters (scheduler starvation, all-idle) | the trace, firmware, the board | 1 day |
| R2 | (first form done 2026-10-15, §6: straight-line from the trace; the full form is plan A's `sahw` → LLVM IR → rv32 code generator, §9, used instead of a C emitter) **`sahw` → C emitter** (model A) with `sysarray_intrinsics.h`, compiled by the system clang to rv32imc: no LLVM rebuild. Functional check on the host: the same C compiled for x86 with the intrinsics redirected to the functional simulator (a C shim over `sa_funcsim`), compared with the descriptor path's results | compiler plugin, a host shim | 2–3 days |
| R3 | (RTL part done 2026-10-15, §6: six dispatches bit-identical) **RTL co-simulation** of one small dispatch (a norm or the scalar index store) on `tb_system` (PicoRV32 + sa_unit), bit-identical to the descriptor path; then the board through a ring "call" entry in `rt_fw` | RTL sim, firmware | 2 days |
| R4 | (superseded by plan B, §7.1: the core submits lists recorded per attention-length bucket and patches the words that differ, instead of computing the counts and offsets) **Model B**: a control program that computes the T loop's counts and offsets and submits the list (the dynamic fields no longer needed), as a prototype of a scalar core + command DMA | firmware, runtime | 2 days |
| R5 | (**done, accepted on the board 2026-10-16**, below) **Model C**: iree-compile rebuilt with llvm-cpu and the RISC-V target (about 2 hours; the user runs it), one sampling kernel (argmax over the logits) compiled for riscv32 and run on the core | compiler rebuild | 1–2 days |

**R5 as implemented (2026-10-16; a demonstration of the flow, not a speed-up).** The kernel is plan B's block argmax: the index of the first largest of the n block maxima (`argmax.vmfb` reduces the logits to them on the accelerator), written as one `linalg.generic` (`compiler/tests/r5_kernel.py`). iree-compile's llvm-cpu backend compiles it for `riscv32-unknown-elf` (generic-rv32, `+m,+c`, ilp32, soft float) as a static library object (`--iree-llvmcpu-link-static`); one dispatch, workgroup count 1×1×1, read from the executable's export. The export's function is local in that object and the library query's tables hold absolute pointers, so the tool makes the function global (`llvm-objcopy --globalize-symbol`) and an ABI shim (`firmware/r5/r5_shim.c`) calls it directly. The shim fills the parts of IREE's local executable ABI v0 the kernel needs (`iree/hal/local/executable_library.h`: the environment, the dispatch state with binding pointers, push constants and workgroup count, one workgroup state per workgroup). `ld.lld --gc-sections --no-relax` links shim, kernel and the compiler-rt soft-float routines it calls into one blob with `r5_entry` at offset 0: 362 bytes (`r5_entry`, `memset`, the kernel, `__gtsf2`), no writable data. Linking it at a second address gives the same bytes, so the blob is position independent and the driver can place it anywhere. The same kernel compiled by llvm-cpu for x86-64 with the same shim (`r5_host.so`) is checked against numpy (23 inputs, ties included) and is what the sim calls.

rt_fw version 6 adds `RVS_T_ARGMAX` / `RVS_T_ARGMAX_ARGS` to the RVS2 table: with a kernel the core calls it through `RVS_CALL` (binding 0 the block maxima, binding 1 the result word, preset to 0xFFFFFFFF; no index written → `RVS_E_ARGMAX`) instead of its own scan, then scans the winning block as before. `SA_R5=<dir>` loads the blob (`sa_rvsched.c`, allocated after pass 1 so pass 2 records the same addresses; n checked against the logits' block maxima). Host: `compiler/tests/test_r5.sh` (2-layer SmolLM2, the ARM's loop, the core's loop and the core's loop with R5: tokens identical). Board: `compiler/scripts/deploy_r5.sh` (n from the bundle's own `argmax.vmfb`: Gemma's argmax module fell back to 1024 blocks of 256), `board_run.py rvsched --r5`. On the board, all three models with the R5 kernel in the decode loop: tokens identical to the sim's and to the ARM's loop over 256 tokens, the last step's logits bit-exact.

| Model | n | step on the core: built-in scan → R5 (16 tokens) | core time outside the lists | per block maximum |
|---|---|---|---|---|
| Qwen3-0.6B | 1187 | 136.1 → 143.9 ms | 3.0 → 10.9 ms | 6.7 µs |
| Gemma-3-270M | 1024 | 61.2 → 68.0 ms | 2.7 → 9.6 ms | 6.7 µs |
| Llama-3.2-1B | 501 | 225.1 → 228.9 ms | 1.4 → 5.2 ms | 7.4 µs |

About 670 cycles per element: a soft-float `__gtsf2` call per comparison, every instruction fetched from DDR (no cache). The point is the flow: one iree-compile produces both the accelerator's commands and a scalar kernel for the core, and the core runs that kernel in the decode loop with no hand-written argmax code.

Acceptance of the C7 stage (§10 of the compiler plan): one dispatch executed by PicoRV32 code issuing PCPI instructions, bit-identical to the descriptor path (R3), and one riscv32 dispatch compiled with IREE llvm-cpu (R5). For the ASIC pre-research the output is the measured issue cost per command kind (R1), the A / B comparison on the decode step's tightest dispatches, and the code size of the hot paths (whether a tightly coupled memory of a few KB is enough).

## 6. First results: real dispatches over PCPI in RTL simulation (2026-10-15)

**Setup.** `compiler/tests/rv_dispatch.py` takes one compiled dispatch, lays it out in the system testbench's DDR window as `dispatch_check.py` does for the functional simulator (template, bindings with generated inputs, the driver's list), runs it on the functional simulator (checked against the oracle, commands traced) and writes the DDR image, the expected image and `rvb_gen.c`: the traced commands as `sysarray_intrinsics.h` calls, configuration keys written only when their value changes (a straight-line program for the given T: the first form of R2; the structural emitter keeping loops and registers is still to do). `firmware/rvb` runs the dispatch twice on the RTL (`firmware/sim/tb_system.v`, mode `RVB_TEST`: PicoRV32 + sa_unit at D = 16 with the GEMV unit, one clock for both as on the KV260's `pl_clk0`): its descriptor list (`mat_submit`), then `rvb_gen()` over PCPI, each timed with `rdcycle`; the testbench compares the bindings with the functional simulator's after each run and restores them in between. The generated code sits in the program BRAM or, `RVB_CODE=ddr`, in DDR, fetched uncached with an extra read latency (`SIM_CPU_DDR_LAT`, cycles; the board's HP0 latency is not measured yet).

Six decode dispatches of SmolLM2-135M (2 layers, `build/hfgen/smollm2_l2_e2e_qf`, T = 64; `build/rvb/results_*.txt`), PCPI time as a multiple of the descriptor list's:

| Dispatch | Commands | Code | Descriptor list | PCPI, code in BRAM | DDR, +20 cycles | DDR, +60 cycles |
|---|---:|---:|---:|---:|---:|---:|
| RMSNorm reduction | 3 | 196 B | 1465 | 0.87 | 1.14 | 2.26 |
| quantization | 6 | 308 B | 1405 | 0.87 | 1.55 | 3.70 |
| q projection (GEMV) | 9 | 212 B | 87162 | 0.99 | 0.99 | 1.00 |
| q · Kᵀ | 54 | 1724 B | 12233 | 0.98 | 1.11 | 2.31 |
| p · V (GEMV + VE) | 57 | 1360 B | 12723 | 0.98 | 1.12 | 1.80 |
| up projection (GEMV + epilogue) | 67 | 1664 B | 241980 | 0.99 | 1.00 | 1.01 |

- **Bit-identical** in all 18 runs (descriptor list, PCPI from BRAM, PCPI from DDR at both latencies) to the functional simulator, including the GEMV chunks issued with `gemv_run` (§4.1).
- **Code in BRAM keeps up**: 0.87–0.99 of the descriptor list's time; on the smallest dispatches PCPI is even faster, the list paying its SETREG / CALL / descriptor fetches.
- **Code in DDR does not**: the issue-bound dispatches (attention, norms, quantization) lose 11–55% at 20 cycles per fetch and 1.8–3.7× at 60; the GEMV-bound ones are unaffected (the weight stream hides the issue).
- **Issue cost**: the generated code needs about 5 PCPI instructions per command for attention (q · Kᵀ: 289 for 54 commands), most of them configuration writes (a VE has up to 16 `vec_cfg` keys); a GEMV chunk is one `gemv_run`.
- **Code size**: 0.2–1.7 KB per dispatch as straight-line code at T = 64; the decode step's 30 executables of a 2-layer SmolLM2 would not fit the 7.5 KB BRAM next to the firmware, and straight-line attention grows with T: the structural emitter (loops) and a TCM / I-cache (§1) are needed beyond single dispatches.
- **Not modeled**: the board's DDR and HP0 latencies (the testbench's DMA model is idealized; the GEMV times are not the board's) and contention between the core's fetches and the unit's DMA. These are R1 on the board.
- Testbench changes kept the other system tests passing (matmul, matmul_insn, gemm, vector, desc_run, rt; desc_run at D = 16 with GEMV).

**On the board (2026-10-15, `_pcpi` overlay, `board_run.py rvb`): all 12 runs bit-identical**, the GEMV cases through `gemv_run` included. PCPI time as a multiple of the list's (rdcycle at 100 MHz):

| Dispatch | List | BRAM | DDR |
|---|---:|---:|---:|
| RMSNorm reduction | 963 | 1.41 | 2.05 |
| quantization | 763 | 2.02 | 3.56 |
| q projection (GEMV) | 5851 | 1.03 | 1.08 |
| q · Kᵀ | 8662 | 1.18 | 1.67 |
| p · V (GEMV + VE) | 3305 | 2.02 | 3.82 |
| up projection (GEMV + epilogue) | 23807 | 1.05 | 1.11 |

The board is less favorable than the testbench (0.87–0.99 from BRAM there): its DMA is faster than the testbench's model, so the lists' times shrink while the core's issue time does not. From BRAM the GEMV-bound dispatches stay within 5%, the issue-bound ones take up to twice as long; from DDR up to 3.8×. The configuration writes per command are the cost an ASIC core must avoid (a one-instruction command, §8).

**The board flow (staged as below).** The same cases relocated: `rv_dispatch.py` writes the generated code relative to the window's base (`rvb_gen(W)`, W from the mailbox) and the list's contents (`rvb_list.json`: SETREG values, BASE ones relative to the window), `board_rvb.py` allocates the window wherever pynq places it, rebuilds the list there with the driver's `DescList`, loads `fw_bram.bin` or `fw_ddr.bin` + the position-independent `code.bin` (no PC-relative references), and compares as the testbench does (`compiler/scripts/deploy_rvb.sh` → `build/deploy_rvb_<config>`, `python3 board_run.py rvb`). The relocated form passes the testbench in both code placements; the rebuilt lists are byte-identical to the simulated ones at the simulated base. `compiler/scripts/build_board_bundles.sh` stages it with the long-context bundles of the `_pcpi` overlay.

So for an ASIC: a small in-order core issuing commands from a tightly coupled memory matches a descriptor DMA's rate on these kernels; from uncached DRAM it does not. The remaining lever is the configuration traffic per command (a one-instruction command format or a few command templates in registers).

## 7. Future plans: a whole Qwen3 driven by the RISC-V core

Today a Qwen3-0.6B decode step is about 1074 dispatches, all on the accelerator, but the ARM schedules them: the IREE VM records a command buffer per step (the push constants and buffer sizes depend on T, so it is re-recorded: 6.5 µs per dispatch on the host, §13.1 of the generality plan), the sa HAL driver (`compiler/runtime/sa/sa_context.c`, `sa_command_buffer.c`) turns each dispatch into a list (SETREG of the BASE / PARAM values from the binding addresses and push constants, CALL of the export's template, END, `sadesc.dispatch_list` builds the same), `rt_fw` runs the lists, and the ARM samples the next token (`sa_llm_run.c`) and detokenizes. Two plans move that scheduling onto the PicoRV32, so that the ARM only loads the model, tokenizes and reads tokens back: plan B keeps the descriptor lists, plan A issues every command from RISC-V code. Plan B is implemented (§7.1; over two sequences per step, §7.3), plan A too (§7.2, §9).

### 7.1 Plan B: the core schedules the descriptor lists (existing bitstream)

The core becomes the per-step scheduler; the commands stay in the compiled lists (the fetch unit's rate, GEMV through descriptors). The shape of an ASIC with a small control core and a command DMA.

- **Step schedule (compile and initialization time).** The decode step's dispatch sequence is fixed: only T changes, and every buffer is allocated once (the KV cache, the activations, the parameters at fixed addresses in the pool). A tool records one step through the sa driver (the dispatches in order, each with its export's template address and its setup entries: BASE = binding address + f(push constant), PARAM = f(push constant), `Lin` = `((pc · mul) >> shift) + add`, and how each push constant depends on the step: position, T = position + 1 rounded up to 16, constants) and writes a table into DDR: per dispatch the template address, the setup entries with their resolved binding addresses, and the push constant indices; plus the step's inputs (token, position) and the logits buffer.
- **Firmware (`firmware/rvsched`, replacing `rt_fw` for the run).** Per step: write the token and position into the input buffers; for each table entry compute the register values (a multiply, a shift and an add per entry), write them with `mat_cfg` (BASE0–15, PARAM0–7) and `mat_submit` the template (or build a tiny list SETREG + CALL + END in a ring, as the driver does), fencing only where the driver's command buffer has a barrier; then sample. A few hundred bytes of code; the table is data read from DDR.
- **Sampling on the device.** Greedy argmax over the vocabulary (151936 for Qwen3): a scalar scan on the PicoRV32 is about 1.5M cycles (15 ms, 10% of a step); instead a VE max reduction over the logits (one dispatch compiled for it, or appended by the tool) and a scalar search for the index of the maximum in one block. Top-k / sampling with a temperature later (scalar code, model C's llvm-cpu, §3).
- **Prefill**: the same with the prefill function's table (chunks of 16 positions), then decode.
- **Acceptance**: on the board, the token sequence of a prompt identical to the ARM-driven run (`board_llm.py`'s 17-token check), and the logits of the first steps bit-identical (dumped on request); the per-step time against the ARM path (expected: the host part, about 7 ms per Qwen3 step, replaced by about 1–2 µs of core time per dispatch, 1–2 ms per step; the device part unchanged).
- **Effort**: about 3–5 days (the schedule tool from the driver, the firmware, sampling, the board script). **Risks**: the IREE VM's work that is not a dispatch (buffer copies, fills, transfers between allocations) must appear in the table as commands or be removed; a T-dependent buffer size must not change an address (allocations at the maximum, as today).

**Implemented (2026-10-16).** The shape above with three simplifications the code showed possible:
- **The step is recorded, not described.** With the T-loop changes a decode step is pure dispatches (no host copies or fills, `host_copies.py`; `main` has one `stream.cmd.execute`) batched into one or two lists, and the lists depend only on the attention-length bucket (T rounded up to 16, `--pad`): the token and position are data in DDR (LDPARAM). So the driver records each bucket's lists in a **dry mode** (`sa_context_t.record`: a flush copies the list it built and does not run it) while `sa-llm-run --rvsched` calls `main` (and the block maxima, below) once per bucket with throw-away inputs; the inputs' and outputs' physical addresses come from the buffer views. Two passes (`compiler/runtime/sa/sa_rvsched.c`): the first sizes the table, the table is allocated in the device window, the second records the addresses the core will use with the table in place; one more step of the first and of the last bucket must give the same lists (checked). Any host operation or host dispatch in the recorded step is an error.
- **The table** (`firmware/include/rvsched.h`): bucket 0's lists copied once; the 32-bit list words that differ between buckets (SETREG values and CALL targets that depend on T or on a T-sized buffer's address) with their value per bucket; per bucket the addresses of the token, position, valid mask, logits and block maxima. Whole Qwen3-0.6B at 2048 positions: 128 buckets, 2 lists per step (3926 descriptors), **2678 words patched at a bucket change**, a 2.0 MB table; SmolLM2 / Gemma 2-layer: 190 / 210 words.
- **The core's loop** (`rvs_run`, shared by rt_fw and the sim transport's emulation): per step write the token and position (i64) and the valid mask entry (the whole mask at a bucket change, after patching the words), submit the lists one after another (`mat_submit` + `mat_fence`), then the argmax: a second module (`compiler/frontend/argmax_module.py`, `sa_argmax.blockmax`: one f32 max reduction per block of 128–256 logits, on the accelerator; Qwen3 1187 blocks of 128) whose list is part of the step, the core scanning the block maxima and the winning block (the first position with the largest value, as the host's argmax; vocab / block + block uncached reads instead of vocab). rt_fw v3 runs it as ring entry `RT_RUN_SCHED` (1364 bytes, was 688); the ARM writes one entry and waits for the run to end.
- **Coexistence**: everything is opt-in. Without `--rvsched` the driver and rt_fw behave as before (`RT_RUN_LIST` unchanged; the board transport offers schedules only with rt_fw ≥ 3); the model's bundle is not recompiled, `compiler/scripts/deploy_rvsched.sh` adds `argmax.vmfb`, the new rt_fw and sa-llm-run, `board_rvsched.py`.

Checks: on the sim (the transport runs the same `rvs_run` C over the shared window, its lists through the functional simulator) against the host's loop: 2-layer SmolLM2 24 tokens over 2 buckets, 20 after a prefill, 200 over 13 buckets; 2-layer Gemma 40 after a prefill over 3 buckets: tokens identical, the last step's logits bit-exact. The aarch64 build under qemu against the sim: identical tokens. RTL (`firmware/rt`, `make sim`, RING_TEST): two schedules on picorv32 + sa_unit (two buckets, patched words, block maxima with negative values, a stop token) among the ring's entries, 11/11 completions. **On the board (2026-10-16, `_pcpi` overlay, the long-context bundles with `deploy_rvsched.sh`; `run_board_tests.sh` rvsched, `board_run.py rvsched`): all three PASS.** (1) The bundle's 40-token prompt, the 16 generated tokens on the core: tokens identical to the sim's, the last step's logits bit-exact. (2) 256 tokens after the prompt (17 buckets) on the ARM's loop and on the core's: tokens identical, the last logits bit-exact. Time per step of run (2):

| Model | ARM loop | RISC-V core loop | of which the lists (device) | core's own work | lists per step (descriptors) | words patched per bucket | table |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma-3-270M | 62.3 ms | 62.5 ms | 60.2 ms | 2.3 ms | 2 (2660) | 1780 | 332 KB |
| Qwen3-0.6B | 148.3 ms | **145.7 ms** | 143.2 ms | 2.5 ms | 2 (3926) | 2678 | 490 KB |
| Llama-3.2-1B | 231.7 ms | 230.6 ms | 229.3 ms | 1.3 ms | 2 (2002) | 1378 | 256 KB |

The ARM is out of the loop: it records the buckets (0.2–0.4 s for 17 buckets) and waits. The core loop is 2.6 ms per step faster than the ARM's for Qwen3, 1.1 ms for Llama, the same for Gemma: the ARM's per-step cost (the IREE VM's command buffer, the list build, the ring) is gone, and the core spends 1.3–2.5 ms of its own per step. That is almost all the argmax scan: Gemma 1024 + 256, Qwen3 1187 + 128, Llama 501 + 256 uncached 32-bit reads over HP0 at about **170–190 core cycles each** (the inputs, the valid entry and the amortized bucket patches are a few hundred accesses). The lists include the block-max dispatch (about 1 ms). For an ASIC: the control core's load latency to DRAM, not its instruction rate, bounds its scalar work; the argmax's index should come from the accelerator (an index-carrying max reduction, so the core reads one word) or the reduced values should land in core-local memory.

### 7.2 Plan A: the core issues every command (done 2026-10-16, §9; no new bitstream)

The core runs the whole step as RISC-V code issuing PCPI commands (§3 model A), on top of plan B's scheduler.

**Status (2026-10-16):** done as §9 (S1–S4), accepted on the board for Qwen3-0.6B, Gemma-3-270M and Llama-3.2-1B. It differs from the plan below in three ways. The code generator is `sahw` → LLVM IR → rv32imc inside iree-compile (§9), not a C emitter. No new bitstream was needed: the existing `_pcpi` overlay has GEMV over PCPI (§4.1). The code runs from DDR, with no TCM. Measured: with S4 in plan B's loop a decode step is 7–20% slower than the descriptor lists (Qwen3 163 against 148 ms, §9.3), better than the 30–60% estimated below. Still open: prefill inside the core's loop (today plan A's prefill is per dispatch from the ARM), and the host-fallback dispatches without a template, which keep their lists. The plan as written on 2026-10-15:

- **Prerequisites**: the structural `sahw` → C emitter (R2 in full: loops, registers and dynamic fields kept, so the code does not grow with T); GEMV over PCPI in a bitstream (§4.1, built by the user); code storage: the step's executables are an estimated 100 KB or more of code, beyond the 7.5 KB BRAM, so either fetching from DDR (§6: 1.8–3.7× slower on the issue-bound dispatches at 60 cycles a fetch) or a tightly coupled memory in URAM / an I-cache (a block design change).
- **Expected**: on this board slower than plan B (the issue-bound part of a decode step, about 20% of it, slowed by the fetch latency and the configuration traffic: an estimated 30–60% per step from DDR, close to plan B with a TCM). Its value is the measurements for an ASIC: code size per model, issue rate per command kind over a whole model, the share of configuration writes, and the effect of a one-instruction command format.
- **Effort**: weeks (the emitter, the bitstream, the code placement), after plan B.

### 7.3 Plan B over decodeS: two sequences per step (2026-12-27)

The multirow GEMV (`docs/multirow_gemv_design.md`) made `decode2` (one token of each of two sequences per step, every weight read once for both) the fastest decode on the board. Its ARM-driven loop still pays the host's per-step cost (the IREE VM's command buffer, the list build, the ring), as `main` did before §7.1, so plan B was extended to S rows.

- **The table (RVS2, rt_fw v8).** Two header words: `RVS_T_ROWS` (0 or 1 means one row, the earlier layout) and `RVS_T_ROWIN` (2S words: each row's token and position, written by the ARM at the start). Per step the core writes row r's token and position (i64) at offset 8r of the input buffers. The bucket and the valid mask come from the longest row (the largest position), because the export masks each row by its own position and `valid` gives only the length. Per row it takes the argmax over its own block maxima and logits (`argmax2.vmfb`: the block-max module over S × V logits, with the block size of the one-row module, so row r's maxima are a contiguous range). It feeds each token back and writes S tokens per step to the output (`RVS_O_STRIDE(rows)`). The run stops when every row has produced the stop token. `RVS_MAX_ROWS` is 4. rt_fw is 1960 bytes. With one row the loop runs the same steps as before.
- **The driver.** `sa_rvsched_create(..., rows)` and `sa_rvsched_run_rows(pos[], token[], ...)`, which needs rt_fw ≥ 8 for rows > 1. `sa-llm-run --slot_tokens 'a,b,..;c,d,..'` runs S prompts: each goes through its own session (`sa_llm_eval_ex`), then the decode steps are either `sa_llm_eval_batch` from the ARM, or, with `--rvsched`, `decode2`'s lists recorded per bucket and handed to the core.
- **Buffer copies on the device.** `decode2` (like `prefill`) has four `stream.cmd.copy` of 2304 B per step: the two rows' embeddings concatenated, and a residual pair. The driver ran each as a batch flush plus a memcpy on the ARM, so plan B refused the step ("4 host operations"). `sa_context_batch_copy` now adds a copy to the batch as an entry that has the copy's read and write ranges, so the FENCE masks at barriers treat it like a dispatch. The entry is an LD into ACC word 0 and an ST back, in pieces of 32 KiB. ACC is free between dispatches; SPAD_A's GEMV x and SPAD_B's early prefixes are untouched. `copy_buffer` uses this when both sides are in the device window, 8-byte aligned and not overlapping, and falls back to the host otherwise or with `SA_HOST_COPY=1`. This applies to every run, not only plan B: the step stays one list, and the ARM loop of `decode2` is also faster (below).

Checks.
- **Sim** (2-layer SmolLM2, `build/hfgen/g1_s2`): two prompts of 4 and 7 tokens, 20 decode2 steps over 2 buckets, on the core: each row's tokens identical to the row run alone and to `sa_llm_eval_batch`. The single-sequence plan B is unchanged (identical tokens), and `test_llm_slots.py` passes (all bit-exact).
- **RTL** (`firmware/rt`, `make sim`, RING_TEST): rt_fw v8 runs the one-row schedules of §7.1; PASS, 12/12 completions.
- **Board** (merged overlay `..._pn_lm128_pcpi_rp`; bundles `build/deploy_g4pb_{llama,qwen3}`, `compiler/tests/board_rvsched_rows.py`, 64 steps): all PASS. Each sequence alone on the ARM, prompt A alone on the core, and both on `decode2` from the ARM and from the core all give the same tokens per row. Prefill with device copies gives the same tokens as per-token prompts and as host copies. Time per step:

| Model | one sequence, ARM | one sequence, core | decode2, ARM | **decode2, core** | of which the lists | lists (descriptors) | words patched per bucket |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 73.8 ms | 72.3 ms | 104.3 ms | **95.7 ms (20.9 tokens/s)** | 93.6 ms | 2 (3146) | 2093 |
| Llama-3.2-1B | 117.1 ms | 116.5 ms | 139.5 ms | **133.2 ms (15.0 tokens/s)** | 132.1 ms | 2 (1687) | 1125 |

With G4's `decode2` from the ARM using host copies (109.2 / 142.7 ms, §4.10 of the multirow design) as the baseline, the device copies save 4.9 / 3.2 ms per step. The core's loop saves another 8.6 / 6.3 ms. Together that is 1.14× / 1.07×, and 2.6 / 2.3× the tokens per second of one sequence on the ARM. The core's own work is 2.2 / 1.0 ms per step (two argmax scans, where §7.1 had one). The rest of the ARM's out-of-device time (12–17 ms, the list measurement in the multirow design) was partly overlapped with the device already. For an ASIC: once every buffer operation of a step is a command, the whole decode step is one recorded program that a small control core can replay with a few hundred patched words per length bucket. The per-row argmax is the core's only per-token scalar work, and it grows with S, which again argues for an index-carrying max reduction on the accelerator.

## 8. Open questions for an ASIC NPU

- **Command format**: one-instruction issue (a descriptor written from registers, or a command FIFO the core stores to) instead of `mat_cfg` sequences; which fields must be dynamic.
- **Instruction memory**: the hot loops' size (R2 gives it per dispatch) against a TCM or I-cache; PicoRV32's BRAM is 8 KB with `rt_fw` resident.

  **Answer from plan A's code (2026-10-16, `compiler/tests/rv_codesize.py`):** the S4 code tables give each export's rv32 bytes, and a sim profile of one step gives which exports the step calls and how often (the calls do not depend on the device). Static working set, one step:

  | | all rv32 code | step: calls, exports | step working set | called every layer: exports, code, share of calls | per-layer copies merged |
  |---|---|---|---|---|---|
  | Qwen3-0.6B decode | 607 KB | 932, 140 | 288 KB | 25, 14.4 KB, 88% | 25.6 KB |
  | Gemma-3-270M decode | 656 KB | 618, 98 | 64.6 KB | 22, 10.4 KB, 85% | 14.5 KB |
  | Llama-3.2-1B decode | 627 KB | 472, 86 | 231 KB | 19, 17.2 KB, 86% | 32.9 KB |
  | Qwen3-0.6B prefill (chunk of 16) | | 6376, 1056 | 562 KB | 67, 102.7 KB, 71% | |

  Most of a decode step's working set is per-layer copies of the attention kernels: QK `batch_matmul` (5.7 KB in Qwen3, 7.2 KB in Llama), PV `matmul_like` and the KV write. Each layer has its own export, and two copies of Qwen3's PV kernel differ in 19 halfwords. The layer's KV cache offset is compiled into immediates (the commands are specialized at compile time, §9.9), so the copies cannot share code; in Qwen3 they are 244 of the 288 KB. Consequences for an ASIC:
  - **The code before §9.11 does not fit a small TCM**: no decode step fits 8–16 KB. The part called every layer (10–17 KB) does, and covers 85–88% of the calls. The per-layer copies are called once per step, so an I-cache of that size misses on them every step; they are about 12% of the calls.
  - **Code shared between layers** (implemented 2026-10-16, §9.11: Qwen3's decode step 288 → 34 KB): with the per-layer offsets passed as runtime values (a push constant or a binding offset instead of an immediate; one export per kernel shape), a decode step needs 15–33 KB for all three models. A 32–64 KB TCM then holds the whole decode step, and the core never fetches code from DRAM. This is a compiler change (keep the KV layer offset dynamic for the attention dispatches); it costs a register add per address computation.
  - **Prefill is larger**: 562 KB per chunk, 103 KB of it called every layer. It needs DRAM with an I-cache, or the same de-specialization; a decode-only TCM is the realistic target.
  - The dynamic fetch traffic is measured in §9.10 (rt_fw v7's counters: the core's instructions retired and cycles, the unit's STARVE / ALL_IDLE, per call and per schedule): every instruction comes from DDR at about 27 cycles, and a command takes 9–11 instructions, so plan A's gap to the lists is the fetch, which a TCM holding the decode step removes.
- **Core performance**: whether a simple in-order core issuing at the §2 rates is enough, or the command DMA must stay (model B).
- **Scalar work on the core**: sampling, small reductions, KV cache bookkeeping, the per-token scales (today the VE's REDUCE and SFU).

## 9. The sahw → LLVM → riscv32 backend (plan A's code generator; plan 2026-10-16)

Purpose: **feasibility**, not speed. Every dispatch the descriptor backend compiles also gets a RISC-V function that issues the same commands over PCPI; the whole model's decode must then run with every dispatch through that code, bit-exact with the descriptor path. Speed, code size and issue cost are recorded for the ASIC questions (§8), not optimized.

### 9.1 Custom instructions: no custom LLVM

The PCPI instructions are R-type instructions in the custom-0 opcode space (`docs/custom_isa_encoding.md`). LLVM's RISC-V assembler accepts any such encoding through the **`.insn` directive** (`.insn r CUSTOM_0, funct3, funct7, rd, rs1, rs2`), so they are emitted as inline assembly: `firmware/include/sysarray_intrinsics.h` already does exactly this for the firmware, and the same header serves the generated code. An unmodified LLVM (the system clang, or IREE's own once rebuilt with the RISC-V target) compiles it. What inline assembly costs: the compiler treats each instruction as opaque (`volatile`, a memory clobber), so it neither reorders nor schedules them; for issuing commands in program order that is the required semantics anyway. A custom LLVM (the instructions in TableGen, as intrinsics) would only matter for an ASIC: scheduling the configuration writes, a register-file model of the command fields, or proposing an ISA extension. Not needed here.

### 9.2 Lowering

A pass on each compiled `sahw.template` (after the descriptor serialization, which it reuses) emits one function per export:

    void <export>(const uint32_t *bindings, const uint32_t *push_constants)

- **Registers become variables.** `sahw.base` = binding address + f(push constant) and `sahw.param` = f(push constant), f(c) = add + ((c · mul) >> shift) in 64-bit arithmetic as the driver's setup table (`sa_loader.c`); `sahw.private` starts at 0. No limit of 16 BASE / 8 PARAM registers.
- **Commands become one call each**: `sa_rv_cmd(desc, base, p0, p1)` with the command's 64-byte descriptor as the serializer encodes it (a constant), the value of its BASE register and of its one or two dynamic-field PARAMs. The runtime function (`firmware/include/sa_rv_rt.h`) does what the fetch unit does with a descriptor (dynamic fields replaced or added, the DDR address relocated, FENCE_BEFORE) and issues it over PCPI (`mat_cfg` / `vec_cfg` / `gemv_cfg` keys, then `mat_load` / `mat_store` / `mat_exec` / `vec_run` / `gemv_run` / `mat_fence`: the mapping proven on the board by the R2 / R3 programs, `rv_dispatch.py`). S1 keeps this split, the encoding in one place; the configuration writes can later be specialized at compile time (static fields folded) without changing the interface.
- **Control flow is compiled**: `sahw.loop` (`LOOP_END`: the count, possibly from a PARAM, read when it is first reached; k1 += s1, k2 += s2 after every pass) becomes a loop; `sahw.setreg` assignments (with their own dynamic fields and add mask); `sahw.ldparam` a `mat_fence` (the value may come from a store just issued) and a 32-bit load from DDR, times mul plus add. The template's prefix, head and body run in order (the driver's overlap of prefixes is an optimization of the list path).
- **Output**: LLVM IR built directly with `llvm::IRBuilder` in a private `LLVMContext` (`compiler/plugins/sa/transforms/SahwToRiscv.cpp`; thread-safe inside the parallel serialization, no MLIR dialect registration), without a target triple or data layout: the IR only uses i32 / i64 and the two pointer arguments, so the same file compiles for riscv32 (the generated code) and for the host (the checks).

### 9.3 Build stages

| Stage | LLVM IR → object | Rebuild |
|---|---|---|
| S1–S3 | `iree-compile ... --iree-sa-emit-riscv=<dir>` writes one `.ll` per export; the system `clang-18 --target=riscv32 -march=rv32imc -O2` compiles it with `sa_rv_rt.h`, `ld.lld` links | none |
| S4 | in-process: iree-compile rebuilt with `LLVM_TARGETS_TO_BUILD="X86;RISCV"` (and lld) emits the riscv32 object itself into the sa-desc code section; the same rebuild with `IREE_TARGET_BACKEND_LLVM_CPU=ON` also enables R5 (scalar kernels for the core through llvm-cpu) | the user runs it (about 2 h) |

**S4 as implemented (2026-10-16; in-process compile needs the rebuild `SA_WITH_RISCV=1`):** `--iree-sa-riscv` makes `SATarget::serializeExecutable` compile all exports of an executable into one rv32imc LLVM module (`compileRiscv`, `SahwToRiscv.cpp`): the same builder as the portable `.ll`, but the PCPI primitives emitted as inline assembly (`.insn r 0x0B, funct3, funct7, ...`, `mat_exec` / `gemv_run` packing their operands as `sysarray_intrinsics.h` does), LDPARAM a fence and a volatile load, so no runtime library and no calls; `-O2`, medany, `-relax` off, no jump tables, one section per function. Each function's bytes are taken from the object as they are, which the specialized code allows (immediates and PC-relative branches only): a relocation or a data section is an error. The code goes into the sa-desc file as an optional table (header word 48: per export offset and bytes; old loaders ignore it); the loader copies it into device memory, and `SA_RV=embedded` runs each export with code as `RT_CALL` (or inside plan B's loop), no image file. The host checks and the sim keep the portable `.ll` path (`--iree-sa-emit-riscv`, `rvcode_host.so`).

**S4 on the board (2026-10-16, Qwen3-0.6B, `deploy_rvembed.sh`, overlay `d16_100mhz_w128_p6_gemv_np4_pcpi`):** 1132 exports, 621,992 bytes of rv32 code in `sa.vmfb`, the executables' descriptor parts identical to the descriptor-only compile. Logits bit-exact with the functional simulator in 17/17 steps, tokens identical, in both modes:

| Qwen3 decode, ms per step | S2/S3 (`rvcode.bin`, clang from the `.ll`) | S4 (embedded, in-process) | descriptor lists, the ARM's loop |
|---|---|---|---|
| every dispatch as `RT_CALL` (34,039 calls, prefill + decode) | 335 | **173** | 148 |
| plan B's loop on the core (932 calls + 1 list per step), 16 / 256 tokens | 325 / 338 | **163 / 170** | 148 |

All three models on the board (2026-10-16; Gemma-3-270M and Llama-3.2-1B compiled once with `--iree-sa-riscv --iree-sa-emit-riscv=<dir>`, which gives plan A's `.ll` and S4's embedded code together; Llama: rv_equiv PASS on all 710 exports). Every run bit-exact in 17/17 steps (rvcode) or with identical tokens and the last step's logits bit-exact (rvsched, 16 and 256 tokens). Decode, ms per step:

| Model | rvcode S2 | rvcode **S4** | rvsched --rv S3 (16 / 256) | rvsched --rv **S4** (16 / 256) | descriptor lists, the ARM's loop |
|---|---|---|---|---|---|
| Qwen3-0.6B | 335 | **173** | 325 / 338 | **163 / 170** | 148 |
| Gemma-3-270M | 171 | **80.3** | 168 / — | **75.8 / 76.7** | 62.3 |
| Llama-3.2-1B | 356.8 | **254.4** | 351.9 / 360.7 | **249.4 / 251.7** | 231.8 |

Prefill with every dispatch as code: 7.98 s → 3.64 s for the 40-token prompt. Both builds are `-O2`; the difference is the primitives. In S2/S3 every PCPI command is a call into `sa_rv_rt.c` (a call, a return, the argument moves), and in S4 it is one inline `.insn`. The code is half the size (RVB: about ×0.5), and the PicoRV32 fetches every instruction from DDR without a cache. Inside plan B's loop the core is now within 15% of the ARM driving descriptor lists, with the ARM idle. Bug found on the board: `SA_RV=embedded` did not allocate the call argument block (only the image path did), so the first call segfaulted on the ARM (e4e24b6).

### 9.4 Runtime (S2, S3)

- **sa-desc**: an optional code section (one entry offset per export); a loader without it ignores it, the descriptor templates stay as they are (the golden corpus compares them; the option is off by default).
- **rt_fw**: ring entry `RT_CALL` (function address, argument block: binding addresses and push constants); the code lives in DDR (speed does not matter; the 8 KB BRAM holds rt_fw).
- **Driver**: `SA_RV=<image dir>` (S2/S3: `rvcode.bin`) or `SA_RV=embedded` (S4: the code in `sa.vmfb`), optionally narrowed by `SA_RV_ONLY=<substrings>`, sends a dispatch as `RT_CALL` instead of SETREG + CALL in a list; dispatches without code fall back to the list. Plan B's step table marks each item as "call" or "list" (RVS2), so the whole decode loop runs on the core.

### 9.5 Verification

1. **Command-stream equivalence (S1, host)**: per dispatch, the `.ll` compiled for the host with the PCPI instructions replaced by a recorder (`SA_RV_HOST`) issues a sequence of PCPI operations; the descriptor template run on the functional simulator with the same bindings and push constants (`dispatch_check`'s layout, `--trace`) gives the executed commands, mapped to PCPI by the same rules. The two sequences must be identical, for every dispatch of the reference exports.
2. **riscv32 build**: every `.ll` compiles for rv32imc; code size per dispatch and per model recorded.
3. **RTL** (S2): a few dispatches on `tb_system` (PicoRV32 + sa_unit), as R3.
4. **Board** (S2 one dispatch, S3 the whole decode): tokens identical and logits bit-exact against the descriptor path.

### 9.6 S1 results (2026-10-16)

Implemented: `compiler/plugins/sa/transforms/SahwToRiscv.cpp` (the lowering, behind `--iree-sa-emit-riscv=<dir>` in `SATarget::serializeExecutable`), `firmware/include/sa_rv_rt.h` + `firmware/rv/sa_rv_rt.c` (the runtime: 1.3 KB of rv32imc), `compiler/tests/rv_equiv.py` + `rv_host_main.c` (the equivalence harness: each dispatch's descriptor path on the functional simulator against its generated function on the host, at T = 16 and 304; the LDPARAM reads replayed in order and their addresses compared, since a dispatch may load values it stored before).

| Corpus | Dispatches | PCPI streams identical | rv32imc code (generated functions) |
|---|---:|---:|---|
| Qwen3-0.6B long-context bundle (`qwen3_lc2048_pcpi`, D = 16, 4 GEMV ports, max 2048) | 1132 | **1132** | 1.45 MB in all, median 344 B, max 57 KB |
| golden corpus (all cases: D = 8 / 16, EX and GEMV paths, micro-kernels on / off, max 256–2048) | 7708 | **7682** (+ 26 the corpus records as having no template: `hf_smollm2_q`'s host-fallback dispatches, failing identically without the option) | 31.0 MB in all, median 780 B, max 301 KB |

The default build is unchanged (option off: the golden corpus byte-identical). Observations for S2 / the ASIC questions: the generated code is the descriptor stream's control flow (LLVM fully unrolls short `LOOP_END`s, e.g. the q_proj GEMV's 3 passes) plus one 64-byte constant per command, so its size follows the templates': most dispatches are under 1 KB, but straight-line prefill templates reach 300 KB (a template's descriptors are 64 bytes each, the code adds a call per command); a whole Qwen3 decode needs about 1.5 MB, so the code lives in DDR (§9.4), and specializing the configuration writes at compile time (§9.2) would replace the 64-byte constants by the few fields each command really sets.

### 9.8 S2 results (2026-10-16)

Implemented: `rv_dispatch.py --code compiled` (firmware/rvb calls an export's generated function: BRAM, or DDR position independent: `-mcmodel=medany -fno-jump-tables -mno-relax`, no unwind tables), rt_fw v4's `RT_CALL` entry, `compiler/tests/rv_image.py` (a model's functions + runtime as one position-independent `rvcode.bin` + map, and `rvcode_host.so` for the sim), the driver's `SA_RV=<dir>` (`sa_rv.c`: an export with a function is flushed out of the batch and sent as `RT_CALL` with its raw binding addresses and push constants; the sim calls the host build, each command run on the functional simulator as a one-command list), `deploy_rvcode.sh` / `board_rvcode.py`, `deploy_rvb.sh RVB_GEN=compiled`.

| Check | Result |
|---|---|
| RTL (`RVB_TEST`): the six SmolLM2 dispatches (norm reduction, quantization, q / up projections on GEMV, q · Kᵀ, p · V) as their generated functions | **bit-identical in BRAM and in DDR mode**; time against the list ×1.01–4.75 (BRAM), ×1.10–31 (DDR, 40 cycles per instruction fetch) |
| RTL (`RING_TEST`): `RT_CALL` of a function in DDR | 12/12 completions |
| sim: SmolLM2 2-layer, prefill + 12 decode steps, `SA_RV` | all 1536 dispatches as RISC-V code, logits identical to the descriptor path |
| **board** (`run_board_tests.sh rvbc`): the six dispatches, BRAM and DDR | **12/12 runs bit-identical**; time against the list ×3.4–48.9 (BRAM), ×5.6–80.9 (DDR) |

The six dispatches on the board (rdcycle at 100 MHz; list = the descriptor path, PCPI = the generated function; the trace-based straight-line C of §6 for comparison):

| Dispatch | Commands | List | Generated, BRAM | Generated, DDR | Trace C, BRAM / DDR (§6) |
|---|---:|---:|---:|---:|---:|
| smol_3 RMSNorm reduction | 3 | 948 | 7242 (×7.6) | 11599 (×12.0) | ×1.41 / ×2.05 |
| smol_6 quantization | 6 | 743 | 14551 (×19.6) | 23496 (×31.0) | ×2.02 / ×3.56 |
| smol_7 q projection (GEMV) | 9 | 5838 | 19970 (×3.4) | 32387 (×5.6) | ×1.03 / ×1.08 |
| smol_16 q · Kᵀ | 54 | 8675 | 164061 (×18.9) | 274645 (×31.8) | ×1.18 / ×1.67 |
| smol_19 p · V | 57 | 3324 | 162574 (×48.9) | 266531 (×80.9) | ×2.02 / ×3.82 |
| smol_28 up projection (GEMV) | 67 | 23870 | 160132 (×6.7) | 261746 (×11.0) | ×1.05 / ×1.11 |

The ratios are higher than in RTL (×1.01–4.75 in BRAM) because the board's accelerator is faster than the testbench's DDR model (smol_7's list: 5838 cycles on the board, 87142 in RTL) while the core is slower (every fetch, even from the BRAM, is an AXI transaction; the testbench's BRAM answers in one cycle). Per command the generated code costs the core about 2900 cycles from the BRAM and 5000 from DDR (smol_16: (164061 − 8675) / 54), against one or two hundred for the trace C, whose commands are immediates: the runtime's generic path (the 64-byte descriptor read, 64-bit field arithmetic, every key written), not the accelerator, sets the time.
| **board** (`board_rvcode.py`, Qwen3-0.6B long-context bundle): the 40-token prompt (3 prefill chunks) + 16 decode steps, `SA_RV` | **34039 dispatches as RISC-V code, 0 descriptor lists; logits bit-exact with the sim in 17/17 steps, tokens identical** |

Speed on the board (not the aim of plan A): decode 1434 ms per step against 138 ms with descriptor lists (×10.4), prefill 36.7 s for the 3 chunks against 2.6 s. Every command costs the core its 64-byte descriptor read from DDR, the dynamic fields applied in 64-bit software arithmetic, all of its configuration keys written over PCPI and the instruction fetches from uncached DDR (the 1.4 MB image cannot sit in the 8 KB BRAM); the accelerator mostly waits. These are the numbers §8 asks for: without a command DMA a control core needs local instruction memory and a command format it can issue in a few instructions; the next step on the compiler side is specializing the configuration writes at compile time (§9.2: only the fields a command really sets, static ones as immediates), which removes most of the per-command work.

### 9.9 Commands specialized at compile time, and S3 (2026-10-16)

**Specialization** (`SahwToRiscv.cpp`): instead of one generic `sa_rv_cmd(descriptor, ...)` per command, each command's descriptor words are constants in the IR with its dynamic fields applied there (the fetch unit's rule), and the command becomes the PCPI primitives it needs (`sa_rv_mat_cfg(key, value)`, `sa_rv_mat_load(ddr, laddr)`, `sa_rv_gemv_run(...)`, ...; one custom instruction each in `firmware/rv/sa_rv_rt.c`): static fields fold to immediates, and a configuration key the code already set to the same constant is not written again (the values tracked through the template; unknown at entry and at a loop's head, the body's end state after it). The 64-byte descriptor constants and the runtime's field arithmetic disappear. The equivalence check now compares the effective configuration at each command (`rv_equiv.py`'s `Canon`): Qwen3 1132 / 1132; the code shrinks from 1449 to 1257 KB.

**S3** (plan A inside plan B, §0): a recorded step is a sequence of items, descriptor lists or calls of generated code with their 64-word argument block (`sa_record_t`); the RVS2 table holds items as (address, code) pairs, rt_fw v5's `rvs_run` submits a list or calls the code (`rt_call`: f(args, args + 16 words), then all engines idle), and the argument words that change between buckets (T-dependent push constants, transients' addresses) are patched like list words. A dispatch without generated code (here the argmax module's block maxima) stays a list in the same step.

Checks: RTL RVB ×1.00–1.40 of the list in BRAM, ×1.04–9.1 from DDR (before ×1.01–4.75 / ×1.1–31); RING_TEST with a schedule calling code (12/12); sim SmolLM2 2-layer, `--rvsched` with `SA_RV`: 66 calls + 1 list per step, 24 tokens identical, last logits bit-exact; plan B without `SA_RV` unchanged on RVS2.

**On the board** (`run_board_tests.sh rvbc qwen3`, all PASS):

| Test | Result | Time |
|---|---|---|
| `rvbc`: the six dispatches, specialized | 12/12 bit-identical | ×1.19–9.06 of the list from BRAM, ×1.46–16.1 from DDR (before ×3.4–48.9 / ×5.6–80.9) |
| `qwen3.rvcode`: every dispatch as generated code (`RT_CALL` from the ARM) | 34039 calls, 17/17 bit-exact, tokens identical | decode **335 ms per step** (before 1434; descriptor lists 138), prefill 8.0 s for 3 chunks (before 36.7; lists 2.6) |
| `qwen3.rvsched`: plan B on RVS2 (regression) | tokens identical, last logits bit-exact | 146.0 ms per step (as before) |
| **`qwen3.rvsched --rv`: S3**, the core's loop calling the generated code | **932 calls + 1 list per step, the ARM idle; the prompt's 16 steps against the sim and 256 tokens against the ARM's descriptor loop: tokens identical, last logits bit-exact** | 325 ms per step (prompt), 338 ms (256 tokens; the ARM's loop on lists 148 ms) |
| `gemma.rvsched`: plan B on RVS2 (regression) | tokens identical, last logits bit-exact | 62.7 ms per step (as before) |
| `gemma.rvcode`: Gemma-3-270M, every dispatch as generated code | 20693 calls, 17/17 bit-exact, tokens identical | decode 171 ms per step (descriptor lists 60), prefill 2.4 s for 3 chunks |
| **`gemma.rvsched --rv`: S3** | **618 calls + 1 list per step, the ARM idle; 16 steps against the sim and 256 tokens against the ARM's loop: tokens identical, last logits bit-exact** | 167 ms per step (prompt), 168 ms (256 tokens; the ARM's loop on lists 62 ms) |

Host checks before the board: `rv_equiv.py` on the specialized code, Qwen3 1132 / 1132, Gemma 790 / 790, the golden corpus 7682 / 7708 (+ the 26 without a template).

The board's per-command core cost after specialization: smol_16 (54 commands) (35462 − 8673) / 54 ≈ 500 cycles from the BRAM, 1000 from DDR (before 2900 / 5000), still 3–5× the trace C (§6), whose commands are inline immediates: the primitives are calls (not inlined across the .ll and the runtime) and the configuration of a VE command is 16 keys. A whole decode step as generated code costs 2.3× the descriptor lists (338 against 146 ms on the core's loop): about 190 ms of core time for ~4000 commands from uncached DDR, ~0.5 µs each. Next levers, all on the compiler / build side: inlining the primitives (LTO, or emitting the `.insn` inline assembly directly for riscv32), and fewer VE keys per command (the 16 keys written only when they change across commands, as LD / ST already are); for an ASIC the same data argue for a core-local instruction memory and a one-instruction command format.

### 9.10 Where plan A's time goes: the performance counters (2026-10-16)

rt_fw version 7 brackets an `RT_CALL` and a whole `RT_RUN_SCHED` with the unit's event counters (`rtl/sysarray/sa_perf.v`, as it already did for descriptor lists) and reports the core's instructions retired (`rdinstret`). `compiler/tests/board_rvperf.py` runs each model four ways, `compiler/tests/rv_perf.py` splits the counts:
- the lists, one per dispatch;
- the S4 code, one call per dispatch;
- plan B's loop with lists;
- plan B's loop with the S4 code.

The unit's cycles split into:
- `ALL_IDLE`: nothing queued and no engine busy, so the unit waits for whoever issues;
- `STARVE`: an engine is busy but no command is at the head, so issue is partly hidden;
- hazard: the head command waits on a dependency while engines work;
- queue full;
- the rest.

Hazard and queue full mean the issuer is ahead; `ALL_IDLE` and `STARVE` mean it is behind. Decode step, overlay `d16_100mhz_w128_p6_gemv_np4_pcpi`, 100 MHz, ms per step:

| | plan B loop: lists → S4 | gap | of which ALL_IDLE + STARVE | hazard | commands per step | core instructions per command | core CPI while issuing | core stalled on PCPI (queue full + fences) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 136.0 → 162.8 | +26.8 | 8.2 → 44.0 (+35.8) | −7.7 | 29,792 | 11.0 | 26.7 | 73.0 of 159.8 |
| Gemma-3-270M | 61.0 → 75.6 | +14.6 | 5.1 → 23.8 (+18.7) | −3.5 | 15,967 | 11.3 | 26.2 | 24.7 of 71.8 |
| Llama-3.2-1B | 225.2 → 249.3 | +24.1 | 4.4 → 38.0 (+33.6) | −8.2 | 28,170 | 9.2 | 27.3 | 177.1 of 247.4 |

(The per-dispatch windows agree with plan B's runs within 1–3 ms: Qwen3 134.3 → 162.0.)

- **The whole gap is issue latency.** The S4 runs add 19–36 ms of `ALL_IDLE` + `STARVE` per step, in which the unit waits for the core. The hazard time drops by 3–8 ms, because a slow issuer finds the dependencies already resolved. The engines' work is the same: the same 29,792 commands, and the busy and moving cycles are unchanged.
- **The cost is the instruction fetch, not the instruction count.** The code needs 9–11 instructions per command; specialization at compile time keeps them near the minimum of building a few configuration words and issuing. Every instruction comes from DDR over the core's AXI port without a cache, so an instruction costs about 27 cycles while the core issues; this is the CPI with the PCPI stalls removed, the same in all three models. That makes one command about 250–300 cycles (2.5–3 µs). The descriptor fetch unit reads a 64-byte descriptor in a burst and needs about 3.5–8 ms of idle time per step in all.
- **Where it hurts: small commands.** The largest per-kernel losses are the attention dispatches that loop over T with little work per command: Qwen3's `reduction_16xD` (softmax) +5.5 ms, PV `matmul_like` +4.8 ms, and Llama's +5.8 / +5.0 / +4.6 ms. The weight GEMVs lose under 4% (Qwen3's 192×16×1024: 33.5 → 34.8 ms), because each GEMV command keeps the engines busy longer than the core needs to issue the next one. There the core waits on a full queue: Llama's core spends 152 ms of a step in `PCPI_QFULL`.
- **Consequence for an ASIC (§8).** With the code in a TCM or an I-cache the core's CPI drops from about 27 to PicoRV32's few cycles (single-cycle instruction memory), so the active issue time falls by 5–7×. Qwen3's 86.8 ms of active issue becomes about 13–17 ms, which the engines' work mostly hides: plan A would be about as fast as the descriptor lists. The decode step must fit that memory, which needs the per-layer code shared (15–33 KB, §8 answer). A shorter command format (fewer than 9–11 instructions per command) is the second lever, but it matters only once the fetch latency is gone.

### 9.11 One executable per kernel instead of one per layer (2026-10-16)

§8's answer found most of a decode step's code in per-layer copies of the same kernels. IREE's `DeduplicateExecutables` merges only identical executables, and these copies differ in constants:
- the layer's offset into the one-buffer K cache: a static offset of the load, or of the store;
- the layer's quantization scale: an f32 constant, in the PV dispatch and in the weight GEMVs.

IREE's own comment at the deduplication suggests generalizing executables that differ in one value; nothing implements it.

**Compiler.**
- **IREE pass `iree-flow-generalize-executables`** (`compiler/patches/iree/0003-flow-generalize-executables.patch`; pipeline flag `--iree-flow-enable-executable-generalization`, off by default in IREE; `compile_sa.sh` turns it on, see below), run just before deduplication. It groups the executables whose dispatch functions are structurally equal up to the values of index and f32 constants and of the static offsets of tensor loads and stores. In each group, every such value that differs becomes a new operand of the dispatch, passed by each call site as a constant, and deduplication then merges the group.
  - An offset is generalized only into a global's contents, traced through dispatches that update it in place, because the global's binding then has the same offset at every call site.
  - Other integer constants (a position's wrap-around and clamping in the KV write) stay part of the signature, because the backend needs them constant.
- **sa codegen for the new operands.**
  - A subview offset that is a push constant goes into the BASE register's `Lin` (`ddrOf`).
  - An f32 push constant is broadcast as the scalar gather already does: its bits go into a PARAM, then a VE copy with `DYN_VE_A` (`SahlLowerGeneric`).
  - `--iree-sa-riscv` skips an export that runs on the host instead of failing.

**Qwen3-0.6B** (`build/gen/qwen3_gen2`, also compiled with `--iree-sa-riscv`):

| | before | generalized |
|---|---|---|
| executables | 1132 | 1051 |
| decode step: exports, rv32 working set | 140, 288 KB | **59, 34.1 KB** (the 28 exports called every layer: 26.0 KB, 97% of the calls) |
| all rv32 code (S4) | 607 KB | 354 KB |
| largest generated function | 176 KB | 34 KB |

What remains per layer is the KV write (`slow_memcpy`, 28 × 0.2 KB), whose layer offset is i64 arithmetic in the dispatch.

**Checks.**
- Sim logits bit-exact with the baseline: 4 decode steps, and 32 prompt tokens through prefill plus decode.
- The packed parameters are byte-identical.
- `rv_equiv` 1051/1051 (`oracle.py` learned `arith.bitcast`).
- No dispatch on the host.
- `run_tests.sh golden` passes with the flag off.

**On the board** (bundle `qwen3g`: the Qwen3 bundle with the generalized `sa.vmfb`, `run_board_tests.sh qwen3g`), all five tests pass:
- `llm`: logits bit-exact with the functional simulator in 17/17 steps, no dispatch on the host.
- `rvcode --embedded`: 17/17 bit-exact, 179.1 ms per step (before: 173).
- `rvsched` and `rvsched --rv --embedded`: tokens identical over 256 tokens and the last logits bit-exact.

Performance counters (`board_rvperf.py`), decode, ms per step:

| plan B loop | before | generalized | commands per step | core instructions per step |
|---|---|---|---|---|
| descriptor lists | 136.0 | 136.6 (+0.4%) | 29,792 → 31,472 | — |
| S4 code | 162.8 | 166.6 (+2.4%) | 29,792 → 31,472 | 325,932 → 342,703 |

**Gemma-3-270M and Llama-3.2-1B** (bundles `gemmag`, `llamag`) likewise:
- Sim logits bit-exact with the baseline, for decode and for prefill plus decode.
- `rv_equiv` PASS, no dispatch on the host.
- On the board, all ten tests pass: `llm` 17/17 bit-exact, `rvcode --embedded` 17/17 bit-exact, and both plan B loops identical over 256 tokens.

| | executables | decode rv32 working set | plan B loop, lists (ms per step) | plan B loop, S4 code (ms per step) |
|---|---|---|---|---|
| Gemma-3-270M | 790 → 739 | 64.6 → **20.2 KB** | 61.2 → 61.2 | 75.8 → 76.4 |
| Qwen3-0.6B | 1132 → 1051 | 288 → **34.1 KB** | 136.1 → 136.7 | 163 → 166.7 |
| Llama-3.2-1B | 710 → 665 | 231 → **40.8 KB** | 225.1 → 225.7 | 249.4 → 253.5 |

All three models' decode steps now fit a 32–64 KB instruction memory.

The merged code costs a little: about 60 more commands per layer (the scales' PARAM loads and broadcasts) and 5% more core instructions, because the offsets and scales are now computed from push constants. Without an instruction memory nothing is gained, because every instruction is still fetched from DDR at about 27 cycles (§9.10). The gain is for §8: a decode step now fits a 32–64 KB TCM, which would remove that fetch cost.

**On by default (2026-10-17).** `compile_sa.sh` passes the flag unless `SA_GENERALIZE=0`.
- Long context on the board, the generalized bundles (`run_board_tests.sh qwen3g gemmag llamag`, `longctx` and `longctx --sweep`): all six pass, every list on the accelerator.
  - Qwen3 and Llama over a 2031-token prompt: PPL 14.17 (fp32 14.17) and 10.06 (fp32 9.81), top-1 vs fp32 89.2% and 93.3%.
  - Gemma over 495 tokens (its 512 window): prefill and decode logits bit-exact in 17/17 rows, PPL 35.20 (fp32 31.17).
  - Decode at T = 64 → 2048: Qwen3 138.9 → 317.8 ms per step, Llama 226.7 → 321.5; Gemma at T = 64 → 512: 60.8 → 67.2.
- Host tests (`run_tests.sh fallback hfgen ctimport gemvk gemvks longctx longctxq longctxq2k c3 c5 c5cfg smollm2 qwen3l2 synth`): all pass.
- One fix was needed on the D = 8 path without the GEMV unit: a contraction whose input stays in ACC expands only if no operation before it emits commands (`firstToEmit`, `SahlExpandKernels`). The scale's `arith.bitcast` of a push constant emits none but was not in that list, so stories15M's attention contractions failed to expand (with `SA_HOST_FALLBACK=0` the compile failed, with the fallback two dispatches went to the host). With the fix stories15M compiles with 147 executables instead of 176, all on the accelerator. The three board models' per-dispatch binaries are identical with and without the fix (2102, 1478 and 1330 files), so the board results above stand.
- `compile_sa.sh` now clears `<dir>/sa_sources` before it compiles. A source left there by an earlier compile with more executables has no binary, and `dispatch_check.py` reported it as a failure.

### 9.12 Plan A on the stage 4 overlay (2026-12-26)

These runs use the stage 4 overlay of record (`d16_100mhz_w128_p6_gemv2_np4_m3hp0_rvhpc1_hp250_pcpi_fifo2`), the bundles `deploy_hfgen_*c_s4f` and IREE v3.14. Two board tests ran on each model: `board_run.py rvcode --embedded` and `board_rvperf.py`. The logs and the `rvperf_*` files are in `build/t0a/`.

All four models pass `rvcode --embedded`: the decode logits are bit-exact in 17/17 steps, and the generated tokens are identical.

From `_pcpi` to stage 4, the descriptor path became 1.7–2.5× faster (GEMV at 128 B/cycle, a 250 MHz read path). The core's issue rate did not change. Decode, ms per step:

| | lists (`llm`) | plan A (`rvcode --embedded`) | plan A / lists | old `_pcpi` overlay: plan B loop, lists → S4 |
|---|---|---|---|---|
| SmolLM2-135M | 27.7 | 60.2 | **2.17×** | |
| Gemma-3-270M | 36.9 | 59.2 | 1.60× | 61.0 → 75.6 (1.24×) |
| Qwen3-0.6B | 80.6 | 120.4 | 1.49× | 136.0 → 162.8 (1.20×) |
| Llama-3.2-1B | 120.0 | 146.7 | 1.22× | 225.2 → 249.3 (1.11×) |

The counters come from `compiler/tests/rv_perf.py`. Each row is one decode step, with every dispatch in its own window. All times are the unit's cycles, in ms:

| | window: lists → S4 | gap | ALL_IDLE + STARVE: lists → S4 | hazard | commands | core instructions per command | core CPI | core stalled on PCPI (queue full + fences) |
|---|---|---|---|---|---|---|---|---|
| SmolLM2-135M | 24.5 → 51.5 | +27.0 | 3.5 → 41.7 (+38.3) | −6.2 | 15,296 | 11.0 | 29.8 | 0.4 + 1.8 |
| Gemma-3-270M | 34.3 → 52.2 | +17.9 | 3.0 → 38.0 (+35.1) | −13.3 | 16,255 | 9.9 | 31.7 | 0.7 + 2.9 |
| Qwen3-0.6B | 77.3 → 111.5 | +34.3 | 4.3 → 57.1 (+52.8) | −16.6 | 30,418 | 9.7 | 37.5 | 14.3 + 8.4 |
| Llama-3.2-1B | 118.0 → 141.8 | +23.8 | 2.7 → 33.9 (+31.2) | −5.3 | 23,507 | 9.3 | 64.5 | 67.5 + 8.3 |

For Gemma and Llama only the per-dispatch windows were measured. Their plan B runs need `argmax.vmfb`, which those bundles do not have. For SmolLM2 and Qwen3, the plan B loops agree with the windows within 1 ms (lists → S4: 24.2 → 50.4 and 79.8 → 113.5).

- **The gap is still issue latency, and it grew.**
  - The unit's own work is the same in both runs.
  - The S4 runs add 31–53 ms of `ALL_IDLE` + `STARVE` per step. As before, the slower issuer removes some hazard time.
  - Two figures did not change: the core's 9–11 instructions per command, and its CPI with stalls removed (about 25–31 cycles on the small kernels, as in §9.10).
  - The CPI over a whole window rises where the core waits on a full queue: Llama's is 64.5, and 87–96 on its GEMVs.
- **About 300 cycles per command, against faster engines.**
  - On `_pcpi`, the engines' work hid most of the issue time.
  - Stage 4 shortened the work but not the issue time: Qwen3's list window fell from 134 to 77 ms. The part of the issue time the work leaves uncovered doubled.
  - In the small models, most commands are short, and plan A is 1.6–2.2× slower than the lists.
- **The biggest losses: attention's PV loop and the small kernels.**
  - The decode attention kernels (`matmul_like_*xD`, the fused P·V over T) lose the most, +12 to +18 ms per step. Qwen3 goes from 16.8 to 35.1 ms and Llama from 8.6 to 26.4 ms, each with 22–25 ms of idle time.
  - The norms and elementwise kernels (`reduction_*`, `elementwise_*`, 17–25 instructions per command) come next, at +1 to +2 ms each.
  - The large weight GEMVs lose little (Llama's 512×16×2048: 45.2 → 46.1 ms), because there the core waits on a full queue.
- **Consequence for an instruction memory (§8).**
  - If an instruction takes a few cycles to fetch instead of about 27–30, the active issue time falls by about 5–8×.
  - Qwen3's idle plus starve time, about 57 ms per step, would then drop below 10 ms. The engines' work would again hide most of that.
  - The fetch latency, not the instruction count, is still the first lever: the instruction count per command is already near the minimum.
  - Shorter commands are the next lever, for the PV loop and the norms.

With the decode code in the core's local memory (T2, `docs/local_memory_t1.md` §3, 2026-12-27), plan A's gap falls from 27–34 ms to about 2 ms per step on SmolLM2 and Qwen3. Decode is then 1.02–1.19× the lists on the four models.

### 9.7 Coexistence

Every part is opt-in: the compiler option (off: identical output), the sa-desc section (absent: identical files), `SA_RV` (unset: the list path), rt_fw's new entry (as `RT_RUN_SCHED`), the `_pcpi` overlay (no new bitstream). Existing bundles and board tests are unchanged.
