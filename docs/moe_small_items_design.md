# MoE decode: the Top-k calls and one kernel over a layer's experts

Design of `future_work.md` §5 item 3, "the MoE small items", for Granite-3.1-1B-A400M
(24 layers, Top-8 of 32 experts, I = 512) on the v3.1 overlay (128 B / cycle GEMV,
128 KiB core local memory). It replaces the estimates of
[`moe_native_lowering_design.md`](moe_native_lowering_design.md) §22, which were made at
64 B / cycle.

## 1. Summary

A Granite decode step takes 77.6 ms on the board (v3.1, 12.9 tok/s). Two items
target it, and neither changes the hardware.

| Item | Today, per step | Proposal | Expected |
|---|---|---|---|
| **T: the Top-k calls** | 24 calls, 8.1 ms of device time: 33.8k cycles each, 25 cycles per instruction (the code runs from DDR) | T1: the Top-k code in the core's local memory; T2 (optional): the calls inside the step's batch | T1 about 6 ms, T2 about 1 ms |
| **K: one kernel over a layer's k experts** | 17 dispatches per layer, 163k cycles: 62% of the weight-stream rate | one dispatch per layer; the buffers alternate between experts and the command order is pipelined, so the GEMV unit streams without gaps; the combine goes into the downs | 8–10 ms (floor 12 ms) |

Together they would take the step from 77.6 ms to about 60–64 ms, a speed-up of
1.2–1.3×.

**Outcome (§8):** T1 and K1–K3 are on the board: 61.3 ms per step (16.3 tok/s),
1.27× v3.1's, bit-exact with the sim. The fused MoE layer is on by default in
`compile_sa.sh`. T2 is still open.

The name "router + Top-k in one program" in `future_work.md` assumed the router's
dispatch boundary was what cost the time. The measurements below show otherwise:
- the code fetch from DDR costs most;
- the split of the batch around each call costs about 1 ms per step;
- the router itself is 622 cycles per layer.

Merging the router into the Top-k program is therefore not pursued (§2.4).

## 2. Where a Granite decode step goes

### 2.1 On the board

The source is v3.1's `profile 40 --prompt 32 --batch`:
`build/deploy_moe_granite24q_v31/results/d967bac/.../profile_batch/perf.csv`, over
39 steps.

| Part | Per step | Wall |
|---|---|---:|
| 25 descriptor lists (the step is split at each Top-k call) | 6.18 M cycles of device time | 62.4 ms |
| 24 Top-8 calls (`main$async_dispatch_21_topk_1x32xf32`, RISC-V code) | 812k cycles: 33.8k per call; 1,364 instructions retired per call (24.8 cycles per instruction) | 8.7 ms |
| the rest of the runtime (embedding, logits, host) | | 6.5 ms |
| **step** | | **77.6 ms** |

Each list costs about 25 µs of host time beyond its device time, and each call
about 23 µs: about 1.1 ms per step for the 24 splits.

### 2.2 The model

The trace comes from 2 layers of Granite: the export `build/moe/granite/l2` (2026-10)
recompiled with today's compiler into `build/moe/granite/l2_v314`, then traced on the
sim (`build/perfmodel/granite_l2.trace`). `compiler/tests/moe_kexpert_whatif.py`
models it with `qwen3g_cal.json` and `--gemv-ports 8` (128 B / cycle).

One layer is 232.2k cycles:
- the experts, 163.1k (70%);
- attention, norms, router and softmax, 69.0k.

Scaled to 24 layers plus the embedding and classifier, the model gives 6.07 M cycles
against the board's 6.18 M (−1.8%). The model is close enough to rank the options.

The experts of one layer, one dispatch at a time:

| Dispatch (one call) | Cycles | Weights | Stream at 128 B / cycle | Rate |
|---|---:|---:|---:|---:|
| gate / up of an expert (×8) | 13,271 | 1.05 MB | 8,192 | 62% |
| down of an expert (×8) | 6,568 | 0.52 MB | 4,096 | 62% |
| combine (8 terms + residual) | 4,835 | | | |
| **layer** | **163,120** | 12.6 MB | 98,304 | 60% |

Where the 5.1k cycles of a gate / up go beyond its stream:
- **command starts**: its 16 GEMV loads of 64 KB cost 585 cycles each against 512 of
  streaming, 1,170 in all;
- **the id prologue**: LD the id, VE × N·K, ST, FENCE, LDPARAM: 218 cycles, once per
  dispatch;
- **the row scales**: two loads of 256 B per 128 KB chunk (81 cycles each), on the
  same LD engine as the weights: 1,300 cycles;
- **the tail**: after the last weight load, the gating of the last chunk, the amax
  and the int8 output: 1,900 cycles with nothing to overlap them.

A down has the same shape at half the size, and its dequantization and ST are
partly exposed per chunk. The combine is fully serial: 9 loads of 4 KB, 8 VE adds
and an ST.

At 64 B / cycle the same tails were 23% of a gate / up's stream (§22 there). At
128 B / cycle the stream halved, so the fixed costs weigh twice as much.

## 3. K: one kernel over a layer's experts

### 3.1 What the model says about the options

Layer 0's experts, per layer and per step of 24 layers:

| Schedule | Cycles per layer | Saved per step |
|---|---:|---:|
| separate dispatches (today) | 163,120 | |
| one list, the id prologue once | 158,336 | 1.2 ms |
| the same, without any FENCE | 158,262 | 1.2 ms |
| the same, issued out of order (perf_model's H2, window 64) | 149,405 | 3.3 ms |
| floor: the LD engine's busy time, today's loads | 134,754 | 6.8 ms |
| floor: the GEMV commands back to back | 112,832 | 12.1 ms |
| floor: the weight stream | 98,304 | 15.6 ms |

- **Merging the dispatches alone gives little.** One list, or even one list without
  fences, saves only the 15 extra id prologues.
- **Hardware out-of-order issue would recover only a quarter of the gap.** The H2
  model keeps today's address conflicts, and consecutive experts reuse the same
  scratchpad and ACC buffers, so they serialize anyway.

The gain comes from what the compiler decides:
- which buffer each expert uses;
- the order of the commands;
- how many loads each expert needs.

Under in-order issue, the command order is the schedule. This is a compiler and
architecture question of the kind the research priority asks for: on this
machine, a compiler schedule can do what out-of-order hardware cannot.

**Target.** The LD engine is the critical resource. Today's loads are 134.8k cycles
per layer. Two changes remove about 10k of them:
- one load of 4 KB per expert for its row scales, instead of 16 loads of 256 B;
- no combine loads, since the terms are accumulated on chip.

The VE has 60.8k cycles of work per layer, so it fits under the stream. The
target is **120–130k cycles per layer**:
- saves 33–43k per layer, 8–10 ms per step;
- the floor of back-to-back GEMV commands, 12.1 ms, bounds it.

### 3.2 Region

`FormMoeRegions` gets a mode, `--iree-sa-moe-fuse-experts` (off until accepted, like
the other fusions). From each Top-k anchor, it forms one dispatch region that holds:
- the softmax of the k selected values (today 2 dispatches, 827 cycles per layer);
- the k experts' gate / up, SwiGLU, amax and int8;
- their downs with dequantization and the weight w_j;
- the sum of the k terms and the residual.

`iree-sa-isolate-moe-experts` is not run in this mode. It exists because IREE fused
the 8 down epilogues and their sum into one dispatch of 30 bindings
(`moe_native_lowering_design.md` §23): each expert's intermediate was a separate
tensor. Inside the region the intermediates are internal, and the bindings are the
tables and vectors:

- x_q and its scale;
- the k values and k ids;
- W_gu and s_gu;
- W_d and s_d;
- the residual;
- the output.

That is about 10 of the 15 BASE registers.

### 3.3 Kernel `moe_experts`

The kernel is composed from today's pieces: `expandFfn`'s chunk loop and the linear
kernel. It differs from them in four places.

1. **Ids to offsets, once.**
   - LD the k ids. VE multiplies them by N·K for each weight table (the exact f32
     product of `moe_native_lowering_design.md` §6.2, checked at compile time).
   - ST 2k words into a scratch word area, then one FENCE.
   - Before each expert's commands, LDPARAMs load that expert's offsets into PARAM
     registers. The scales use LDPARAM's `mul` directly.
   - LDPARAM reads DDR when the descriptor is fetched, and the dynamic slots are
     applied at fetch. A PARAM can therefore be reused for the next expert as soon
     as the previous expert's commands have been fetched: no more than two experts'
     PARAMs are needed at once. To confirm in `sa_cmdfetch.v`'s test (§6).
2. **Row scales in one load per expert and table** (4 KB for gate / up), held in
   the scratchpad for the expert's chunks.
3. **The terms accumulated on chip.** Each down's epilogue adds w_j · y_j into an
   f32 vector that stays in the scratchpad, in the same order as today's combine
   (term 0 first, the residual last). The f32 sums are then the same, and the
   logits are byte-equal with the split form. There is one ST per layer.
4. **The schedule** (stage K2). In GEMV order the stream is G0, G1, D0, G2, D1, …,
   G7, D6, D7 (G: gate / up, D: down).
   - Expert j's tail (gating of its last chunk, amax, int8 h_q) is issued on the VE
     between expert j + 1's first weight loads.
   - D_j's dequantization and accumulation runs under G_{j+2}.
   - Buffers alternate by expert parity:
     - two h_q buffers;
     - the gate / up chunk outputs in alternating ACC halves;
     - two scale areas.

     Consecutive experts therefore have no address conflict.
   - The x the GEMV unit holds switches between the layer input (K = 1024) and h_q
     (K = 512) at each G / D boundary: a reload of 1 KB or 0.5 KB, small next to an
     expert.

   The schedule is first written by hand in the kernel generator for this pattern.
   A general interleaver of two command streams at `sahw` level, which the dense
   path could reuse, is left for later.

**Front end.** About 1,600 descriptors per layer at today's per-command fetch cost,
about 10% of the layer's time, issued ahead of the engines. The model checks it.

**Two sequences** (MR = 2): rows that pick different experts are out of scope here.
Each row keeps its own k experts.

## 4. T: the Top-k calls

### 4.1 Why a call costs 33.8k cycles

`buildRawTopk` (`SahwToRiscv.cpp`) costs 1,364 instructions per call for 32 scores
and k = 8:
- a load, a key and a compare per score;
- an insertion into a sorted list of 8 in the stack for each score that beats the
  8th;
- 16 output stores.

The code is an `rv_only` export with code embedded in the executable. `sa_loader.c`
copies embedded code into the local memory only when `SA_RV=embedded`. Granite runs
without `SA_RV`, so its Top-k runs from DDR at about 25 cycles per instruction.

### 4.2 T1: the code in the local memory

- **Change.** An export whose code is required (`rv_only`) is placed in the local
  memory whatever `SA_RV` says, when the overlay has one and the code fits. Granite's
  Top-k is a few hundred bytes.
- **Expected.** From the local memory, the core runs at 4.3 cycles per 32-bit
  instruction and 3.8 per 16-bit one (`local_memory_t1.md`).
  - The 1,364 instructions take about 5.5k cycles.
  - The 32 score loads and 16 stores still go to DDR through HPC1. The scores come
    from the router's ST: the cost depends on how `sa_rv_ldparam` reads on the board
    (to measure).
  - Estimate: 6–10k cycles per call against 33.8k; 5.7–6.7 ms per step.
- **Runtime only.** The dense models have no `rv_only` exports and are unchanged.

### 4.3 T2: the calls inside the batch (optional)

Today `sa_rv_call` flushes the batch, so the 24 calls split a step into 25 lists,
and each split costs the host about 48 µs.

The fix: the runtime appends the call to the step's batch as an item, and rt_fw
runs the lists and calls of one ring entry in order. rvsched's tables already hold
such items (`rvsched.h`, `RVS_CALL`); a new ring entry type would use the same item
loop without the decode loop.

- **Gain:** about 1 ms per step (25 ring entries to 1).
- **Cost:** a new rt_fw version, plus the sim transport and the runtime.
- **Decision:** after T1 and K are measured. The same mechanism is what item 5
  (device-side argmax and Top-k sampling) needs, which may decide it.

### 4.4 Router + Top-k in one program: not pursued

A program that issued the router's GEMV and then ran the Top-k would save only the
router's dispatch (622 cycles per layer). The scores still have to go from the ACC
through an ST to DDR before the core can read them. After T2 the transition from
list to call is inside one ring entry anyway.

A Top-k on the VE instead of the core would need the index-carrying max reduction of
item 5 (RTL). It is noted there.

## 5. Stages

| Stage | Content | Acceptance |
|---|---|---|
| **T1** | `rv_only` code in the local memory (`sa_loader.c`) | Board: Granite `llm --decode-only` 28 / 28 bit-exact with the sim; the Top-k cycles per call and the step (`profile 40 --prompt 32 --batch`) against v3.1's 33.8k / 77.6 ms; one dense model's `llm` unchanged |
| **K0** | The what-if of the scheduled kernel: the command stream of §3.3 built from the trace's commands, with renamed buffers, the G / D order, the combine folded and the scale loads batched, modeled | ≥ 25k cycles saved per layer (≥ 6 ms per step), else stop at K1's merge |
| **K1** | The region (§3.2) and the kernel without the schedule (experts one after another, the terms accumulated on chip, the scales in one load) | `dispatch_check` of the new executable at T = 16, 32, 48, 64 and `--pos 0`; the Granite 2-layer logits byte-equal with the split build on the sim; golden: a new case, the other cases unchanged; lit tests for the region and the kernel |
| **K2** | The schedule (§3.3 item 4) | The same bit-exactness; the model on the new trace within 5% of K0's prediction |
| **K3** | The board: `granite24q` recompiled (no new export) | 28 / 28 bit-exact with the sim; the profile against T1's; then the mode on by default |
| **T2** | Optional (§4.3) | Decided after K3 |

All of T and K are compiler and runtime work: no new export, no new bitstream.
Release v3.2 follows once item 6 (MoE prefill) is on the board too (`future_work.md` §5).

## 6. Risks and open questions

- **LDPARAM at fetch.** The plan assumes a PARAM can be overwritten as soon as its
  users have been fetched (§3.3 item 1).
  - Confirm in `sa_cmdfetch.v`'s testbench, or keep a PARAM per expert and table.
    The latter needs 4 per expert in flight, more than the 8 registers allow for
    two experts beside the loop PARAMs.
  - Each LDPARAM also stalls the fetch for one DDR read. It is hidden while the
    engines' queues are full, which the model checks.
- **ACC and scratchpad room** for two experts at once: two gate / up chunk outputs,
  two h_q (0.5 KB each), two scale areas (4 KB), and the f32 accumulator (4 KB).
  The allocation is checked at K1. If it does not fit, the scales go back to one
  load per chunk (about 1k cycles per expert).
- **Bit-exactness of the sum.** The order of the f32 adds must be today's combine's.
  If IREE's combine sums in another order (a tree), the kernel follows that order.
- **The model's accuracy.** The model is 1.8% under the board for the whole step,
  but it was never checked on a kernel scheduled like K2. K2's trace and K3's board
  run check it.
- **The local memory's room** (T1): the Top-k code competes only with code placed
  under `SA_RV=embedded`. Granite does not use that.

## 7. Reproduction

```
compiler/scripts/moe_granite_l2_trace.sh   # IREE_BUILD set: the Oct export recompiled, the RISC-V image, the sim trace
python3 compiler/tests/moe_kexpert_whatif.py --trace build/perfmodel/granite_l2.trace \
    --cal build/perfmodel/qwen3g_cal.json --gemv-ports 8
```

The board numbers of §2.1 are from
`build/deploy_moe_granite24q_v31/results/d967bac/moe_granite24q_v31/d16_100mhz_w128_p6_gemv_np4_pcpi/profile_batch/perf.csv`.

## 8. Results

### 8.1 T1: the Top-k code in the local memory (2026-12-31)

`sa_loader.c` now places the embedded code of an `rv_only` export in the core's
local memory whatever `SA_RV` says, with the same rules as under `SA_RV=embedded`:
- `SA_RV_LMEM=0` turns it off;
- `SA_RV_LMEM_SKIP` still applies;
- the code falls back to DDR when it does not fit.

On the board, with the v3.1 bundle `deploy_moe_granite24q_v31` and only `sa-llm-run`
replaced (logs in `build/deploy_moe_granite24q_v31/results/t1/`):

| | v3.1 | T1 |
|---|---:|---:|
| `llm --decode-only` | 28 / 28 bit-exact | 28 / 28 bit-exact, tokens identical |
| local memory | 0 exports | 1 export, 576 bytes |
| Top-8 call, cycles (instructions) | 33,834 (1,364) | 8,536 (1,364) |
| Top-8 calls per step | 812k cycles, 8.7 ms wall | 205k cycles, 2.6 ms wall |
| decode step (`profile 40 --prompt 32 --batch`) | 77.6 ms (12.9 tok/s) | **71.6 ms (14.0 tok/s)** |

- **The step is 6.0 ms shorter**, within the 5.7–6.7 ms of §4.2. The call now runs at
  6.3 cycles per instruction:
  - about 4.3 for the code itself;
  - the rest is its 32 score loads and 16 stores to DDR.
- **SmolLM2** (`deploy_hfgen_smollm2c_v31`, no `rv_only` export): `llm` 17 / 17
  bit-exact, 28.1 ms per step, unchanged.

### 8.2 K0: the scheduled kernel in the model (2026-12-31)

`moe_kexpert_whatif.py` now builds the command stream of §3.3 from the trace's own
commands (their costs) and models it. The memories set the rules:
- the GEMV reads x only from SPAD_A;
- the VE keeps f32 and i32 data only in the ACC;
- the scoreboard tracks hazards per bank half.

So the experts are pipelined by ACC half, as `expandFfn`'s chunks are within one
dispatch:
- **Chunk halves.** Every chunk, gate / up or down, writes the ACC half of its index
  parity. G has 8 chunks and D has 4, both even counts, so a down chunk c is always
  in half c & 1, and the sum's slice c is kept there.
- **SPAD_A.** x is in half 0 for every G, and h_q is in half 1. Expert j's tail
  writes h_q after D_{j−1} has read it and before D_j reads it.
- **Issue order.** A chunk's VE work (gating, or dequantization and the add into
  the sum) is issued between the next chunk's two GEMV commands. Expert j's tail is
  issued two pieces at a time under the next chunks of the other half: first the
  amax combined over both halves, then the int8 output per chunk.
- **Removed.** The h_q ST and LD, the f32 terms' ST, and the combine dispatch. The
  residual is added at the end, then stored.

| Layer 0's experts | Cycles per layer | Saved per step (24 layers) |
|---|---:|---:|
| today (17 dispatches) | 163,120 | |
| K0, the row scales loaded per chunk as today | 133,164 | 7.2 ms |
| **K0, the row scales in one strided load per table and half** | **129,496** | **8.1 ms** |
| floor: the LD engine's busy time in that stream | 122,460 | 9.8 ms |

- **The gate passes:** 33.6k cycles saved per layer against the 25k required.
- **The LD engine is the limit.** The stream comes within 5% of the LD engine's busy
  time, and the VE's 61k cycles are all hidden.
- **What remains on the LD engine:**
  - the 64 KB GEMV commands' starts (73 cycles each, 192 per layer);
  - x reloaded into the GEMV unit each time a tail piece writes SPAD_A: any SPAD_A
    write drops the resident x;
  - the scale loads.

  A finer resident-x tag (by address range, not the whole SPAD_A) or longer GEMV
  commands would be the hardware side of the next step. Neither is in this plan.

### 8.3 K1: one dispatch per decode MoE layer (2026-12-31)

`--iree-sa-moe-fuse-experts` (with `--iree-sa-form-moe` and the FFN fusion) puts a
decode MoE layer in one dispatch: the softmax of the k values, the k experts' FFNs,
their downs, the sum of the terms and the residual. The experts run one after
another; the schedule is K2's.

**Preprocessing** (`FuseMoeExpertsPass`, `FormMoeRegions.cpp`; before
IsolateMoeExperts, which then sees only prefill's experts):
- for each decode Top-k (k > 2), the forward set of its block's ops, and in it the
  downs that slice this layer's table (the later layers depend on the Top-k too,
  through the residual);
- a Top-k whose tables another Top-k of the block also slices (prefill's rows) is
  left as it was;
- the backward slice of the downs' common chain end, the FFN regions in it inlined,
  then one dispatch region.

**Backend:**
- `sa-unshare-fills`: the k downs share one zero fill; one copy each, so that each
  has an accumulator of its own.
- `sa-split-sum-chains`: IREE's elementwise fusion merges the dequantization, the
  terms' sum and the residual into one generic over 33 operands, whose temps
  (one 64-word buffer per operation) overflow the ACC. The pass splits it at its
  chain of partial sums: one generic per term (s_j = s_{j-1} + t_j), the rest
  last. Each element's operations and their order stay: bit-exact.
- Both run only in a fused MoE layer: an int8 contraction of an x computed in the
  function.
- `matchFfn` accepts an x that the other experts' GEMV contractions also read, and
  a scalar epilogue input that other element-wise operations read (s_x).
- `gemv_acc`, a new kernel: a GEMV of a local int8 x (the expert's h_q in SPAD_A)
  into a local int32 accumulator, with no epilogue and no store. The dequantization
  and the sum go through the generic lowering.
- Each expert's FFN is in a `sahl.scope` of its own. Its local memory is released
  after it; h_q and its amax are reserved before it. The fused layer's generics
  release their temps (`sa.release_temps`).
- The routing weights' scalar views (element j of an 8-vector, not at a word
  boundary) read the vector's broadcast copy (`bcastScalarViews`).
- The expert offsets need 3 PARAMs per expert, 24 in all. With more than 8 needed,
  each LDPARAM goes just before its offset's first use, so that
  `sahw-assign-registers` reuses the registers over the experts. A product through
  the scratch binding (a stride past 16 bits) gets an 8-byte slot per key.

**Checks:**
- The sim, 2-layer Granite, 32 prompt tokens and 4 decode steps: logits **byte for
  byte** equal with the split build (983,040 bytes).
- `dispatch_check` of all 41 decode-numbered dispatches: OK at T = 16 (`--dirty`),
  32, 48 (`--dirty`), 64 and `--pos 0`, each with another set of 8 expert ids
  (0–7, 24–31, mixed).
- Golden: the new case `moe_granite_fused`. 126 new dispatches; the 5,201 recorded
  before are unchanged.
- Lit: `sa_fuse_moe_experts.mlir` (the region), `sahl_gemv_acc.mlir` (the kernel),
  `sa_split_sum_chains.mlir` (the sum and the fills).

**The model** (`qwen3g_cal.json`, 128 B / cycle):

| Decode step, 2 layers | Dispatches | Cycles | Per layer |
|---|---:|---:|---:|
| split (`l2_v314`) | 80 | 967,079 | 232,155 |
| fused, unscheduled (K1) | 40 | 950,313 | 223,772 |

- The fused layer's dispatch alone is 156,828 cycles (1,364 commands). Out of
  order it would be 151,861. The LD engine is busy for 129,647 cycles, and the
  weight stream alone takes 98,304.
- K1 saves 8.4k cycles per layer, 2.0 ms per 24-layer step: about the "one list"
  what-if of §3.1. K2's schedule is where the rest is (K0: 129.5k for the experts).

Reproduction: `compiler/scripts/moe_granite_l2_fused.sh`, after
`compiler/scripts/moe_granite_l2_trace.sh`.

### 8.4 K2: the schedule (2026-12-31)

`sahl-expand-kernels` now reorders a fused MoE layer once its kernels are expanded
(`scheduleMoeLayer`, `SahlExpandKernels.cpp`). The GEMV stream runs in the order
G0, G1, D0, G2, D1, …, G7, D6, D7, and each expert's VE work goes into the gaps
between the GEMV commands. The model on each trace guided every step.

**Buffers.** The goal is that consecutive experts never meet in a bank half:
- **h_q.** Two h_q buffers, alternating by expert (`doubleBufferHq`), and one h per
  expert. An odd expert's int8 buffers (its x copy and its h_q) sit at the top of
  SPAD_A's bank 1 (`sa.spad_high`, a new allocation from the top down). Expert
  j + 1's G then reads a bank that expert j's tail does not write.
- **h and the amax.** h is split over the two ACC banks again. The amax's fill,
  which in the fused layer came after the kernel and blocked the split, moves
  before the kernel.
- **The amax by bank** (`amaxBanks`). The odd chunks' amax pieces go into a scalar
  of their own in bank 1, merged into the amax after the chunks. Max is exact in
  any order.
  - The merged amax is copied back into bank 1. The tail's odd int8 pieces read
    that copy, so they touch bank 1 only, and the even pieces bank 0 only.
- **The terms by chunk** (`chunkMoeTerms`). Expert j's down accumulator, its row
  scales, the partial sums and the residual are each kept as 4 chunk buffers;
  chunk c sits in bank c & 1. The element-wise operations run in 4 pieces, and
  the result is stored by chunk. Each element's operations are unchanged.

K1's expert scopes are gone: the expansion's own scopes (a chunk's, a piece's)
and `sa.release_temps` keep the ACC within its room. The operations carry
`sa.moe.part` / `sa.moe.expert` tags for the schedule instead.

**The order** (`scheduleMoeLayer`): a list schedule of the top-level operations.
- **Dependencies:**
  - SSA uses and memory conflicts;
  - placed ACC buffers alias by word range;
  - views of one buffer alias by their static element range, so the pieces of one
    output are independent.
- **The stream.** The GEMV operations, sorted by part rank:
  - G_j: 4(j−1)+2;
  - tail_j: 4(j−1)+4;
  - D_j: 4j+3;
  - T_j: 4j+5.
- **The other operations.** After stream operation m come the ready operations
  that depend on no stream operation later than m − 1. Each also waits for the
  stream operation of its own part that it followed in the expansion's order.
  - That keeps `expandFfn`'s placement of a chunk's scale loads after the next
    chunk's GEMVs. Placed earlier, a load waits on the LD engine for the epilogue
    still reading its bank.
- **Expert j's tail.** Its int8 pieces are spread two at a time over expert
  j + 1's first GEMV operations:
  - the bank-1 pieces after its first chunk's GEMVs (bank 0);
  - the bank-0 pieces after its second chunk's GEMVs (bank 1).
- **Fallback.** A cycle leaves the order as it was.

What did not help (measured, then dropped):
- loads ordered as stream operations: 150.0k;
- loads pulled in just before their first reader: 191k, because the VE then waits
  on them behind the queued GEMVs.

**Checks:**
- Sim logits byte for byte equal with the split build (983,040 bytes).
- `dispatch_check` OK 41 at T = 16 (`--dirty`), 32, 48 (`--dirty`), 64 and `--pos 0`.
- Golden: only `moe_granite_fused`'s dispatch 22 changes (re-recorded). The other
  5,352 dispatches are unchanged.
- Lit 41 / 41.

**The model:**

| One fused layer's dispatch | Cycles | LD engine busy |
|---|---:|---:|
| K1, unscheduled | 156,828 | 129,647 |
| K2 | **139,843** | 133,290 |
| K0, the scales per chunk | 133,164 | |
| K0, the scales batched | 129,496 | |

| Decode step, 2 layers | Cycles | Per layer |
|---|---:|---:|
| split (`l2_v314`) | 967,079 | 232,155 |
| K1 | 950,313 | 223,772 |
| **K2** | **916,345** | **207,388** |

- **K2 against K0.** K2 is within 5% of K0's prediction for the same scale
  loads, per chunk (139.8k against 133.2k), and 8% over the batched one.
- **Saving.** 24.8k cycles per layer against the split build, 5.9 ms per 24-layer
  step at 100 MHz.
- **The LD engine bounds the dispatch.** It is busy 95% of the time (133.3k of
  139.8k).
- **The 5.8k cycles it stands idle:**
  - the last expert's down and terms, with no next expert to hide them (1.1k);
  - D chunks waiting on the previous expert's term pieces (14 × 164);
  - loads waiting on the VE's work in their bank (1.5k), and the front end (0.8k).
- **What remains:**
  - the scale loads batched: one strided load per table and half, K0's 3.7k
    cycles;
  - the per-bank amax, the spread tail and the high SPAD_A placement are general,
    but are on only in a fused MoE layer (the dense FFN dispatches' golden is
    unchanged); they are worth trying on the dense FFNs.

Reproduction: `compiler/scripts/moe_granite_l2_fused.sh`.

### 8.5 K3: the board (2026-12-31)

`granite24q` (the 24-layer W8A8 export of v3.0 / v3.1) recompiled with one
dispatch per decode MoE layer and v3.1's options (`--iree-sa-form-moe
--iree-sa-riscv`), no new export (`compiler/scripts/moe_granite24q_k3.sh`):
- 43 executables in `main` instead of 60;
- sim logits byte for byte equal with v3.1's reference (`s6/A_decode.f32`,
  5,505,024 bytes), so the board's reference is unchanged;
- `sa_packed.irpa` is identical with v3.1's.

On the board (v3.1's overlay `..._pn_lm128_pcpi_rp`, the bundle
`build/deploy_moe_granite24q_k3`):
- `llm --decode-only`: 28 / 28 steps bit-exact with the sim, the generated tokens
  identical with the host reference; 60.5 ms per step (T1: 70.9 ms).
- `profile 40 --prompt 32 --batch`, against T1's:

| Per decode step | T1 | K3 | Change |
|---|---:|---:|---:|
| Step | 71.6 ms | **61.3 ms** | −14.4% |
| Tokens per second | 13.96 | **16.32** | +17% |
| Device | 63.85 ms | 56.97 ms | −6.88 ms |
| Lists' cycles | 6,179,691 | 5,493,558 | −686,133 |
| Top-k cycles (24 calls) | 204,854 | 203,811 | |
| FENCEs | 605 | 293 | −312 |
| Rest of the runtime | 6.64 ms | 3.14 ms | −3.50 ms |

- **The device.** The lists save 28.6k cycles per layer; the model predicted
  24.8k (§8.4). The layer has 13 FENCEs fewer, and each one drains the engines;
  the model likely undercounts that drain (not checked).
- **The host.** The runtime's own time halves with the FENCEs and dispatches
  (3.5 ms). That is as much again as the model's saving, and a gain the model
  does not count.
- The step is now 61.3 ms against v3.1's 77.6 ms (T1 and K together, −21%).

**On by default.** `compile_sa.sh` passes `--iree-sa-moe-fuse-experts` unless
`SA_FUSE_MOE=0`, like the other fusions; it acts only with `--iree-sa-form-moe`,
`SA_FUSE_FFN` and a Top-k with k > 2 (Mixtral's Top-2 is unchanged). The compiler's
own default stays off, so golden and lit are unchanged.
`moe_granite_l2_fused.sh` without the flag gives the same 196 sa-desc files byte
for byte. `moe_granite_l2_trace.sh`, the split reference, sets `SA_FUSE_MOE=0`.

**A board note.** The first run of the bundle went out with `deploy_moe.sh`'s
default overlay (v3.0's `..._gemv_np4_pcpi`): 28 / 28 bit-exact, 101.8 ms per step
(no `--iree-sa-riscv` in that compile: the Top-k ran from DDR). Afterwards every
v3.1 bundle, T1's and SmolLM2's included, failed on its first list with "batch
ended with 0 (expected 0x5a)" until the board was rebooted. Loading the v3.1
overlay over the v3.0 one did not bring it back. Those runs' result directories
are kept (`results/b91bcf5/.../llm_decode`, `llm_decode.2`, `profile_batch`; the
good ones are `llm_decode.3` and `profile_batch.2`).

Reproduction: `compiler/scripts/moe_granite24q_k3.sh`, then on the board
`board_run.py llm --decode-only` and `board_run.py profile 40 --prompt 32 --batch`
in `deploy_moe_granite24q_k3`.
