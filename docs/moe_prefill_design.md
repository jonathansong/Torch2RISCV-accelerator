# MoE prefill: a chunk's rows grouped by expert

Status (2027-01-02): **closed** (§16.7); G0 done (§9: passes, on the condition that a pair's
per-row VE work goes in one command per two rows); G1 done (§10); G2 done (§11); G3 done (§12–§14); G4 done (§15); G5 done (§16: on the board, bit-exact at 24 / 32 / 128 tokens, 26.1 tok/s prefill with the router code in local memory). Supersedes the M6 section of
[`moe_implementation_plan.md`](moe_implementation_plan.md), which was written for M5's
ABI. Item "MoE prefill" of [`future_work.md`](future_work.md) §2; release v3.2 follows
it. Model: Granite-3.1-1B-A400M (H = 1024, I = 512, 32 experts, Top-8, 24 layers) on
v3.1's overlay (128 B / cycle GEMV, MR = 2, D = 16 array).

## 1. Summary

Granite has no prefill today. Its 24-layer export with prefill rows traced past
10 GB, so the bundle is decode-only, and a prompt is decoded token by token at
61.3 ms per token (16.3 tok/s, after K3).

The proposal:
- **The export** states a prefill chunk's MoE as all experts over all rows, followed
  by a gather at the Top-k ids. The form is static, small to trace, and bit-exact
  with decode's per-row form.
- **The compiler** recognizes that form and computes only the gathered (expert,
  row) pairs, grouped by expert. Each expert's weights stream once per pair of its
  rows, on the GEMV unit with MR = 2.
- **The control flow** that depends on the routing stays on the device. The core,
  which already runs the Top-k, also builds a pair table. The grouped dispatch is
  a static schedule over the maximum number of pairs, entered at a position
  computed from the table: one LDPARAM and a JUMP whose target is patched by it.
  No host round trip, and no new hardware.

| Per 16-token chunk, 24 layers (model) | Cycles | tok/s |
|---|---:|---:|
| The prompt decoded token by token (board, K3) | | 16.3 |
| Rows one at a time (today's 2-layer form, if it exported) | 92M | 17.4 |
| **Rows grouped by expert, GEMV MR = 2** | **55–61M** | **26–29** |

The gain is 1.6–1.8× over decoding the prompt. It is capped by the hardware: the
GEMV unit takes at most two rows per weight beat, and the array reads its weights
at 16 B / cycle (§3.4).

## 2. Where Granite's prefill stands

### 2.1 The export

`QMixtralMoe.forward` (`hf_generic.py`) runs a chunk's rows one at a time, and each
row runs its k experts. Each expert's tables are selected by `index_select`, which
the tracer materializes: at 24 layers × 16 rows × 8 experts, the traced graph
passes 10 GB (`moe_native_lowering_design.md` §24). The 2-layer export
`build/moe/granite/l2` has `prefill` and `prefill_kv` in this form; it is the
baseline here.

### 2.2 The per-row chunk in the model

From `build/perfmodel/granite_l2.trace` (the split build, `--prefill 16`, 16 prompt
tokens), with `qwen3g_cal.json` and 8 ports. The first segment is one prefill chunk
of 2 layers, 847 dispatches and 7.38M cycles, or 3.69M per layer:

| Per layer, one chunk of 16 rows | Cycles |
|---|---:|
| gate and up GEMVs per row and expert (`matvec_like_32x16x1024`) | 1.70M |
| down GEMVs (`matvec_like_64x16x512`) | 0.83M |
| per-row, per-expert elementwise (`elementwise_broadcast_1024_i64xf32`) | 0.33M |
| **MoE** | **2.87M** |
| the rest: attention, q / k / v / o on the array, norms | 0.82M |
| the 16 Top-k calls on the core (T1: 8.5k each), not in the lists | 0.14M |

The MoE streams each selected expert once per row: 128 expert passes per layer.
The weight-stream floor of those passes is 1.57M cycles.

## 3. Which engine

### 3.1 Costs

An expert's three tables are W = 3 × 512 × 1024 bytes = 1.5 MiB.
- **GEMV unit**, m rows: ceil(m / MR) × W / 128 cycles. MR = 2 gives 12.3k cycles
  per pass of two rows.
- **Array** (output-stationary, D × D outputs, K streamed; weights through LD at
  16 B / cycle): about W / 16 = 98k cycles for any m ≤ 16
  (`multirow_gemv_design.md` §3.4).

The two engines meet at m = 16. Below that, the GEMV unit wins by about 16 / m.

### 3.2 Rows per expert

With uniform routing (each row picks 8 distinct experts of 32; 4,000 draws), the
weight stream per layer comes to:

| Chunk M | Pairs Σ ceil(m_e / 2) | Experts touched | Per row, MR = 1 | **Grouped, MR = 2** | Grouped, array | Grouped, MR = 4 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 72.0 (min 64) | 31.7 | 1.57M | **0.89M** | 3.11M | 0.54M |
| 32 | 136.0 | 32.0 | 3.15M | **1.67M** | 3.15M | 0.93M |
| 64 | 264.0 | 32.0 | 6.29M | **3.24M** | 4.51M | 1.72M |
| 128 | 520.0 | 32.0 | 12.58M | **6.39M** | 7.71M | 3.29M |

- At M = 16 a chunk touches almost every expert. Grouping on the array saves
  nothing over computing all 32 experts for all rows, and is 2× slower than
  today's per-row GEMVs.
- Grouping on the GEMV unit halves the stream: each expert's rows go in pairs. An
  odd group costs half a pair more, and the 32 experts add 8 pairs on average.
- Real routing is skewed: fewer experts per chunk, but as many odd groups. Granite's
  own routing gives P = 71.3 at M = 16, against 72.0 uniform (§9.1).

### 3.3 The estimate

- **A pair** is K2's expert (§8.4 of `moe_small_items_design.md`: 17.5k cycles per
  expert, the LD engine 95% busy) with two rows: the same weight stream, twice the
  per-row VE work (quantize, gating, amax, terms). Estimate: 17.5k–21k cycles.
- **Per layer:**
  - 72 pairs: 1.26M–1.51M cycles;
  - the Top-k of 16 rows and the grouping on the core: about 0.16M;
  - the gather and the combine (§4.4): about 0.05M;
  - in total 1.46M–1.71M against 2.87M + 0.14M per row: **1.8–2.1× on the MoE**.
- **Per chunk:** with the rest (0.82M per layer), 24 layers come to 55–61M cycles,
  0.55–0.61 s per 16 tokens, 26–29 tok/s. The vocabulary projection (one row, 0.46M)
  runs once per prompt.

| Prompt | Decoded token by token | Grouped prefill |
|---|---:|---:|
| 32 tokens | 1.96 s | 1.1–1.2 s |
| 128 tokens | 7.8 s | 4.4–4.9 s |

### 3.4 What the hardware caps

This design changes no hardware, but the numbers say where MoE prefill is bound.
- **MR.** Grouped MoE prefill costs at least k / MR weight passes per token. MR = 4
  would take the stream from 0.89M to 0.54M per layer at M = 16. It does not
  fit the LUT budget (`multirow_gemv_design.md` §4.11).
- **The array's weight path.** At 16 B / cycle, the array needs m ≥ 16 rows per
  expert to match MR = 2. A chunk of 16 averages m = 4. A chunk of 128 would make
  the array competitive (7.7M against 6.4M), but its attention and SPAD planning
  are built around chunks of 16.
- **A hybrid** (array for experts with m_e ≥ 16, GEMV for the others) pays off only
  at large chunks. It is left out.

## 4. Design

### 4.1 The export: all experts, then a gather

For M > 1 rows (prefill), `QMixtralMoe.forward` computes (`QMixtralMoe._all`,
`hf_generic.MOE_PREFILL`, `SA_MOE_PREFILL`: `all`, `rows` for the earlier
row-by-row form, or `auto`, the default, which takes `all` when M · I ≤ 8192,
§10.1):

```
ids     = topk(router(x), k)             # [M, k]: one Top-k over the M rows, on the core (§11.1)
w[r]    = weights(vals[r]) for each row r   # [1, k] each, decode's softmax (§11.1)
xq, xs  = quant(x)                       # [M, H] int8, [M] f32
acc_g   = xq @ gq[E·I, H]^T              # [M, E·I] int32: the whole table [E, I, H] seen as [E·I, H]
acc_u   = xq @ uq[E·I, H]^T
for e:                                   # per expert, [M, I] (§10.1)
  g_e   = (acc_g[:, e] * gs[e]) * xs     # qlinear's scalings
  u_e   = (acc_u[:, e] * us[e]) * xs
  y_e   = qlinear(act(g_e) * u_e, dq[e], ds[e])   # h quantized per row (amax over I), [M, H]
y[r]    = sum_j w[r, j] * y_all[r, ids[r, j]]     # in rank order j = 0 .. k-1, from 0, as decode
```

- **Bit-exact with decode.**
  - Every (expert, row) element goes through the same operations as decode's
    per-row form: an int32 dot product, the same f32 scalings, and an amax per
    row (max is exact in any order).
  - The sum keeps decode's order, starting from 0. That matters for −0.0:
    0 + (−0.0) = +0.0.
  - The last prompt position therefore stays byte-equal with decode
    (`test_moe_sim.py` B).
- **Small to trace.** The tables enter as the parameters they already are. The
  host computes E / k = 4× the needed products, about 0.8 GMAC per layer and
  chunk on the CPU.
- **Decode is unchanged.** M = 1 keeps the per-row form, so the decode bundle,
  K1–K3 and golden stay as they are.
- **The fallback is correct.** A compiler that does not recognize the form
  computes every expert for every row: 3.1M cycles per layer on the array (§3.2),
  slower but bit-exact (§10.2).

### 4.2 The compiler: recognize and rewrite (Flow)

A new pass, `iree-sa-group-moe-rows`, runs with `--iree-sa-form-moe` before
`PackLinearWeights`. It matches:
- a Top-k over M > 1 rows of a router projection (today's matcher takes one row);
- a chain over [E, M, ·] that is independent per (expert, row): the three
  contractions with the tables, the SwiGLU and the row quantization;
- the chain consumed only through the gather at (ids[r, j], r) and the weighted
  sum in rank order.

It rewrites the MoE into three dispatches per layer and chunk:

1. **The router** (as today): an [M, 32] projection of xq.
2. **Top-k and grouping** (an `rv_only` export on the core, §4.3). In: the scores
   [M, E]. Out: ids and weights [M, k], the pair table, the slot table and the
   combine map.
3. **The grouped experts** (descriptor lists, §4.4).

The rewrite expresses each pair's expert as decode does: a dynamic
`extract_slice` of each table at an offset loaded from the pair table (S4's form,
`moe_native_lowering_design.md` §6). So `PackLinearWeights` sees the slice forms it
already packs, and prefill shares decode's packed copy. There is no second copy
of 1.2 GB; the pool has 32 MB to spare.

### 4.3 Top-k and grouping on the core

The Top-k kernel of `SahwToRiscv.cpp` (Top-k ≤ 16 of ≤ 64 experts,
`moe_native_lowering_design.md` §23) is extended to loop over the M rows. A new
hand-built kernel follows it in the same export, the grouping:
- **Histogram and order.** count[e] over the M·k ids, an exclusive scan, and slots
  assigned in increasing (row, rank) order within each expert. The order is stable,
  so traces and results are deterministic.
- **Pairs.** Each expert's slots go two at a time.
  - An odd group's last pair gets a dummy second slot: it repeats the first row
    and writes to a dead record.
  - P = Σ ceil(m_e / 2), between M·k / 2 and M·k / 2 + E / 2 (64–80 at M = 16).
  - Pairs are numbered from S = P_max − P up to P_max − 1. Positions below S stay
    unused (§4.5).
- **The pair table.** Per pair:
  - the weight offset e × I·H (the same for the gate, up and down tables,
    I·H = H·I);
  - the scale offset e × I × 4. The down scales use twice that (H = 2I): the DMA
    field adds the same PARAM twice through its two dynamic slots.
  - The core computes these 32-bit products, so LDPARAM needs no `mul` and the
    decode path's VE multiply trick is not needed.
- **The slot table.** The byte offset of each slot's row in xq, for the gather.
- **The combine map.** For each (row, rank), the byte offset of its slot's output.
- **The entry.** The word S, from which the grouped dispatch computes its entry
  (§4.5).

The work is M·k = 128 entries, about 10–20k cycles from the local memory. The Top-k
of 16 rows is about 0.14M (T1's 8.5k per call, 16 calls in one). It is the largest
overhead (§7).

### 4.4 The grouped dispatch

Its buffers per layer and chunk are records in DDR, one per pair position (P_max =
80, about 10 KB each, 0.8 MB, transient and shared by the layers). A record holds:
- the two x rows (int8, with their scales);
- the two routing weights;
- the two output rows (f32).

The record of position p sits at a static address, so the commands need no loop
PARAM for it.

1. **Gather** (positions ≥ S). Per slot: LDPARAM of its row offset, LD of the
   row and its scale, ST into the record. It reads 2P rows of 1 KB: about 25k
   cycles, mostly fetch stalls of the LDPARAMs.
2. **Pairs.** K2's schedule (`scheduleMoeLayer`) with pairs in place of experts:
   - the order G_p, G_{p+1}, D_p, …;
   - buffers alternating between consecutive pairs;
   - the GEMV commands with MR = 2 (the two x rows of the record in SPAD_A);
   - the per-row epilogues: scales, SwiGLU, amax and int8 h, the down
     projection's scales, times the routing weight;
   - each output stored into its record.
   - Each pair's three LDPARAMs (weight and scale offsets) come before its first
     GEMV. Two pairs overlap, so 4 PARAMs are live.
3. **Combine.** Per row and rank j = 0 … k−1: LDPARAM of the slot's output
   offset, LD, and a VE add into the row's sum, which starts from 0.
   - M·k = 128 terms, a static count.
   - The residual and whatever follows it on the single-use chain go in here, as
     K1 does for decode.

### 4.5 Control flow from device data

The number of pairs P depends on the routing. The command fetcher can already
patch a descriptor field from a PARAM: two dynamic slots per descriptor, including
JUMP's target and LOOP_END's count (`sa_cmdfetch.v`). LDPARAM loads a PARAM from
DDR. Two ways to use that:

- **A static schedule, entered at a computed position (chosen).**
  - The pair section is scheduled over all P_max positions. The compiler emits
    the descriptor index where each position S can be entered, a table of
    P_max − M·k/2 + 1 = 17 entries at M = 16, into the executable's constants.
  - At run time: LDPARAM PARAM_a = 4 · S; LDPARAM PARAM_b = entry[S] (address
    patched by PARAM_a); then a relative JUMP patched by PARAM_b. The gather
    section is entered the same way.
  - **The skipped tail.** In an interleaved schedule, entering at G_S also runs
    the tail of position S − 1. A stub before the JUMP sets that position's
    expert PARAMs to 0 (SETREG). The grouping zeroes the record of position S − 1.
    Its dead commands then read expert 0's slices and a zeroed record, and write
    only that record.
  - **Size.** About 300 descriptors per pair (K2: 190 per expert, the VE doubled),
    1.5 MB for 80 pairs. Executable generalization shares it across the 24 layers:
    the runtime CALLs an executable's list (`sa_context.c`), so it is stored once.
  - Every pair sits in the global schedule, K2's interleaving included.
  - *As built (§13):* the positions are padded to one length, so the entry needs
    no table: LDPARAM PARAM = S · stride, then a relative JUMP patched by it.
- **A rolled loop with a computed count (fallback).**
  - The body is two pairs. LOOP_END's count is patched from LDPARAM(P / 2), and a
    loop PARAM steps the record and table addresses.
  - The lists are small, but the overlap stops at the body's boundary, and the
    PARAM budget is tighter: a loop PARAM plus the pairs' 4, plus any inner loop's
    2, of 8.
  - The fallback for chunks larger than 16 (P_max = 272 at M = 64: 5 MB of lists).

Neither needs the host or new hardware. A loop count of 0 is an error in the
fetcher, but P ≥ M·k / 2 ≥ 1 always.

**Plan A.** The same sahw program as RISC-V code needs:
- a load of S, then a computed branch (or a loop to P);
- the LDPARAMs as loads.

The runtime's `rv_only` / plan-A policy is unchanged.

### 4.6 What stays the same

- **Decode.** The per-row form, K1–K3, the decode bundle and golden.
- **The rest of the chunk.** Attention, the q / k / v / o projections on the
  array, the norms, and the KV writes: the dense models' prefill.
- **The runtime and the board ABI.** No new driver calls; the pair table and the
  records are ordinary transient buffers of the dispatch.

## 5. Alternatives not chosen

| Alternative | Per layer at M = 16 | Why not |
|---|---:|---|
| Rows one at a time (today's 2-layer form) | 2.87M + 0.14M | 128 expert passes; the export does not trace at 24 layers |
| Rows one at a time with K1 / K2's kernel per row | about 2.4M | simpler (static), but no shared stream; still needs §4.1's form to export |
| All experts for all rows (the fallback) | 3.1M | 4× the products; kept only as the unrecognized-form path |
| Grouped on the array | ≥ 3.11M | 16 B / cycle weight path; m_e = 4 of 16 rows used |
| Grouped GEMV, the core issuing every command (plan A only) | | the core's PCPI issue is 2–19% slower than lists (`local_memory_t1.md`); kept as plan A |
| Per-expert choice of array or GEMV | | wins only for m_e ≥ 16, i.e. chunks of about 128 |

## 6. Stages

| Stage | Content | Acceptance |
|---|---|---|
| **G0** (done, §9) | The model and the routing. Granite's routing on WikiText-2 (host, 24 layers): the distribution of P per chunk. A what-if of the pair schedule from the trace's commands (like K0) | Grouped MoE ≤ 0.6× the per-row 3.0M per layer in the model, else stop and record |
| **G1** (done, §10) | §4.1's form in `hf_generic` (M > 1) | Host: the all-experts form byte-equal with the per-row form (random and Granite inputs). The 24-layer export with `--prefill 16` traces in bounded memory (peak RSS recorded). The 2-layer export compiled without the rewrite (the fallback) passes `test_moe_sim.py` A / B / C on the sim |
| **G2** (done, §11) | `iree-sa-group-moe-rows`, the M-row Top-k and the grouping kernel (§4.2, §4.3) | Lit tests for the match and the rewrite. `dispatch_check --rv` of the core's export against a Python grouping (uniform, all rows on the same 8 experts, one row per expert, odd groups). Golden unchanged |
| **G3** (done, §12–§14) | The grouped dispatch (§4.4, §4.5): records, gather, MR = 2 pairs with the row-merged VE epilogue (§9.2), combine, the computed entry, plan A | `dispatch_check` at P = 64, 72, 80 and the skewed cases; the 2-layer prefill byte-equal with decode on the sim (B), plan A ≡ lists (C); a new golden case, the others unchanged |
| **G4** (done, §15) | K2's schedule over the pairs | The model on the new trace within 10% of G0's prediction |
| **G5** (done, §16) | The board: `granite24q` exported with prefill, then compiled | `llm` (prefill + decode) bit-exact with the sim. Prefill tok/s and the time to first token at 32 and 128 tokens against decoding the prompt. Device memory within the pool |

G1 is useful alone: Granite gets a correct prefill, bit-exact through the fallback,
before any compiler work. Effort: 2–3 weeks.

## 7. Risks and open questions

- **The pair's VE work.** Measured in G0 (§9.2): with each VE command issued once
  per row, a pair costs 23.6k cycles and the MoE 0.62× the per-row form, over the
  0.6× bound; with one command over both rows, 19.8k and 0.53×. The row-merged
  epilogue is therefore part of G3, not an option.
- **The Top-k on the core.** 16 rows at about 8.5k cycles each is about 0.14M per
  layer, 10% of the grouped MoE. Device Top-k (`future_work.md` §5) would remove it.
- **The skipped tail** (§4.5): the stub and the zeroed record must make the dead
  commands harmless on the funcsim and the board (no DMA outside the window, no fault
  from the values they compute; to check: the VE's int8 conversion of a non-finite value). G3 tests positions S = 0,
  1 and 16.
- **LDPARAM fetch stalls.** Each LDPARAM drops the prefetched descriptors: three per
  pair, about 100–200 cycles each. They are hidden while the engines' queues hold
  GEMV work; the gather and the combine are made of them (about 50k cycles per
  layer).
- **The rewrite's match.** IREE may fuse or reshape the [E, M, ·] chain before the
  pass sees it. The pass runs early (before `PackLinearWeights`), and the fallback
  stays correct if it does not match.
- **The PARAM budget** (8): the chosen design needs 4 for the pairs plus 2 for the
  entry, which `FormMoeRegions` should check at compile time.
- **The padded rows of the last chunk** route like real rows and add pairs. If the
  chunk's valid row count reaches the core's export, padded rows get no slots.
- **Device memory.** 32 MB of the pool are free with decode. Prefill adds its
  transient buffers (records 0.8 MB, activations of 16 rows) and one shared list
  per executable. G5 checks the peak.

## 8. Reproduction (baseline)

```
compiler/scripts/moe_granite_l2_trace.sh     # build/moe/granite/l2_v314, build/perfmodel/granite_l2.trace
# per segment, with qwen3g_cal.json and 8 ports: segment 0 is the per-row prefill chunk (§2.2)
```

The routing statistics of §3.2 are uniform draws (numpy, seed 0, 4,000 chunks);
§9 replaces them with Granite's own routing.

## 9. G0: the routing and the pair schedule (2026-12-31)

`compiler/tests/moe_prefill_whatif.py`: `routing` records each layer's Top-8 per
position (`quality_eval.py`'s variants, teacher-forced on WikiText-2 test, windows
of 256), `stats` counts the pairs per chunk, `model` rebuilds K2's fused decode
layer as pairs in the performance model.

### 9.1 Granite's routing

fp32, 16,384 tokens (64 windows × 24 layers × 16 chunks = 24,576 layer-chunks of
16 rows). W8A8 on 4,096 tokens gives the same numbers to 0.1 (97.8% of its experts
in common with fp32's).

| Chunk M | P mean | p10 / p50 / p90 | min / max | Experts touched | Odd groups | Uniform P | Floor M·k / 2 |
|---:|---:|---|---|---:|---:|---:|---:|
| 16 | **71.3** | 69 / 71 / 73 | 65 / 77 | 27.4 | 14.5 | 72.0 | 64 |
| 32 | 135.6 | 134 / 136 / 137 | 130 / 141 | 29.8 | 15.3 | 136.0 | 128 |
| 64 | 263.8 | 262 / 264 / 266 | 258 / 269 | 31.0 | 15.6 | 264.0 | 256 |
| 128 | 519.9 | 518 / 520 / 522 | 515 / 525 | 31.6 | 15.7 | 520.0 | 512 |

- **Skew does not help the pairs.** A chunk touches 27.4 experts instead of 31.7,
  but the odd groups stay at about E / 2, and they are what P adds over the floor.
- **Uniform across layers.** Per layer, P is 70.2 (layer 1) to 71.8 (layer 0), and
  the first chunk of a prompt (71.6) is like the others (71.2).
- **P_max = 80** (§4.4) covers every chunk observed (max 77).

### 9.2 A pair in the model

From `build/perfmodel/granite_l2_fused.trace` (K2), with `qwen3g_cal.json` and 8
ports. The fused layer's 8 experts are rebuilt as 8 pairs: the GEMV commands with
MR = 2, x and the per-row scalars loaded for two rows, the VE work for two rows; the
weight-scale loads stay once.

| One fused layer's dispatch | Cycles | Per expert or pair | LD busy | VE busy |
|---|---:|---:|---:|---:|
| K2, one row | 139,843 | 17.5k | 133.3k | 63.2k |
| pairs, VE once per row (each command twice) | 188,771 | 23.6k | 138.6k | 126.4k |
| **pairs, one VE command over both rows** | **158,681** | **19.8k** | 138.6k | 94.7k |

Half of the layer's VE time is the fixed cost of its 1,113 commands (31.8k of
63.2k cycles; each covers 1 to 16 groups). Issued per row, the VE work nearly fills
the LD engine's time; merged, it stays hidden. The VE's operand modes already have
what the merged form needs, with the two rows' outputs contiguous in the ACC (the
GEMV's row pitch, `multirow_gemv_design.md` §4.7):
- a per-channel vector repeated per row (`mo = 1`, the period);
- a per-row scalar (`mo = 2`);
- a per-row reduction (`rowlen`, the amax).

### 9.3 Per layer and chunk of 16

With P = 71.3 and the overheads of §3.3 (the core's Top-k of 16 rows and the
grouping 0.156M, the gather and the combine about 0.02M):

| Form | Grouped MoE per layer | Against the per-row 3.01M | 24 layers with the rest | tok/s |
|---|---:|---:|---:|---:|
| VE once per row | 1.86M (p90 1.90M) | 0.62× | 64.3M | 24.9 |
| **One VE command over both rows** | **1.59M** (p90 1.63M) | **0.53×** | **57.9M** | **27.7** |

The bound of §6 (0.6×) is met by the row-merged form only; break-even is 22.8k
cycles per pair. G1 follows; G3 includes the merged epilogue.

```
$SA_PY compiler/tests/moe_prefill_whatif.py routing --model build/llm_cache/granite-3.1-1b-a400m-base \
    --variant fp32 --tokens 16384 --window 256 --out build/moe/prefill_g0/routes_fp32.npz   # 2 min (w8a8, 4096: 62 min)
$SA_PY compiler/tests/moe_prefill_whatif.py stats build/moe/prefill_g0/routes_fp32.npz --per-layer --first
$SA_PY compiler/tests/moe_prefill_whatif.py model --trace build/perfmodel/granite_l2_fused.trace \
    --cal build/perfmodel/qwen3g_cal.json --routes build/moe/prefill_g0/routes_fp32.npz
```

## 10. G1: the export's all-experts form (2027-01-01)

### 10.1 The form

`QMixtralMoe._all` (`hf_generic.py`) as §4.1 now shows it. Two changes from the
first sketch, each forced by the fallback's compilation:
- **The routing row by row.** A Top-k over the [16, 32] scores of all rows is a
  sort the device does not take (its Top-k code takes one row). It ran on the host,
  and so did the softmax of the k values after it, with the host's exact exp and
  division: B differed. Row by row, each row's Top-k and softmax are decode's.
  The M-row Top-k remains G2's.
- **The scalings, the gating and h per expert.** IREE fused the dequantization
  of acc_u, the SiLU and the product with u into one [16, 16384] element-wise
  dispatch: it does not fit the ACC (`ACC full`) and ran on the host, its exp and
  division again the host's. Per expert, they fuse with h's amax into one
  [16, 512] dispatch on the device.
- **Only where an expert's gating fits.** The per-expert gating of a chunk,
  [M, I] f32 with its temporaries, must fit the ACC (256 KB). tiny-mixtral's
  I = 3584 does not ([16, 3584] alone is 229 KB): its gating went to the host
  again and B differed. `auto` therefore takes `all` when M · I ≤ 8192 (Granite:
  16 × 512) and the row-by-row form otherwise, which traces small at E = 8,
  Top-2. G2's rewrite replaces both.

### 10.2 The checks

| Check | Result |
|---|---|
| Host, synthetic Mixtral: the all-experts form against row by row | byte-equal (`test_hf_moe.py`, `check_rows`) |
| Host, Granite's 24 layers, on each layer's own hidden states (64 WikiText-2 tokens) and random rows | 2,304 rows byte-equal (`test_hf_moe.py --check-rows`) |
| The 24-layer export, `--prefill 16 --max-len 2048 --kv-channel k` | traced and saved in 496 s, peak RSS 8.16 GB (whole process, the KV scales from `build/kv_scales`); `qllama.mlir` 71.6 MB (`build/moe/granite/granite24q_p16`). Row by row it exceeded 10 GB |
| 2 layers, `compile_sa.sh --iree-sa-form-moe` | 308 executables, 1 on the host (an extension of 8 ids from i32 to i64) |
| `dispatch_check`, T = 16 (`--dirty`), 32, 48 (`--dirty`), 64, `--pos 0` | 308 / 308 at each |
| `test_moe_sim.py --layers 2`, prompts of 24 and 32 tokens | B (prefill ≡ decode) and C (plan A ≡ lists) byte-equal |
| tiny-mixtral under `auto` (the row-by-row form), `test_moe_sim.py` | B and C byte-equal, 183 executables, none on the host |
| Granite's 2-layer export under `auto` | identical to the `all` export checked above |
| lit, golden | 41 / 41; 5,353 dispatches identical |

On the sim the prefill of 24 tokens (2 chunks) takes 8.4 s, against 59.9 s with
the gate and up products on the host; sim time, not a performance figure.

### 10.3 What the compiler needed

- **Each gather its own index** (`SahlLowerGeneric.cpp`). IREE fused a row's k
  gathers into one dispatch: one generic whose body reads `y_all[r]` at k
  different i64 inputs. The lowering read every gather's index from one scalar
  input, the last one, and wrote wrong rows with no error. Each gather now
  takes the scalar its indices are computed from, and indices from two scalars
  are refused. Lit: `sahl_gather.mlir`, `@two_rows`.
- **The expert forms of a table** (`PackLinearWeights.cpp`). A linear layer of M
  rows over the whole table seen as [E·N, K], or over a static expert T[e] (a
  [1, N, K] slice collapsed), was not recognized: the int32 products stayed in
  i64 on the host. Both now read T's one packed copy `T$packed` [E, N/D, K, D],
  collapsed to [E·N/D, K, D] or sliced at e, the copy decode's slices share: no
  second copy (the 2-layer `sa_packed.irpa`, 157.7 MB, is 0.2 MB over the
  row-by-row build `l2_v314`'s). Lit:
  `sa_pack_expert_weights.mlir`, `@all_experts`.
- **The test tools.** `oracle.py` executes `linalg.matmul` over integers (a
  plain or a transposed B); `dispatch_check.py --ids` also fills a generic's
  input read from ids [rows, k] when its body gathers at it.

### 10.4 Left for G2

- The remaining host dispatch (the ids' extension to i64): done in §11.1.
- The routing of the M rows as one Top-k: done in §11.1.

```
SA_D=16 SA_GEMV_PORTS=4 $SA_PY compiler/tests/test_hf_moe.py --model build/llm_cache/granite-3.1-1b-a400m-base \
    --layers 2 --export build/moe/granite/l2_g1
SA_D=16 SA_GEMV_PORTS=4 SA_COMPILE_FLAGS="--iree-sa-form-moe --iree-sa-emit-riscv=build/moe/granite/l2_g1/rv_ll \
    --iree-hal-dump-executable-binaries-to=build/moe/granite/l2_g1/sa_binaries" compiler/scripts/compile_sa.sh build/moe/granite/l2_g1
$SA_PY compiler/tests/rv_image.py build/moe/granite/l2_g1/rv_ll --out build/moe/granite/l2_g1/rv
SA_D=16 $SA_PY compiler/tests/test_moe_sim.py --bundle build/moe/granite/l2_g1 \
    --model build/llm_cache/granite-3.1-1b-a400m-base --layers 2 --mb 400 --host-reported
$SA_PY compiler/tests/test_hf_moe.py --model build/llm_cache/granite-3.1-1b-a400m-base --tokens <64 ids> --check-rows
```

## 11. G2: the M-row Top-k and the grouping (2027-01-01)

### 11.1 The routing of a chunk as one Top-k

G1 routed the M rows one at a time: per layer and chunk, 16 router projections,
16 Top-k exports on the core and 16 softmaxes. Now:
- **The export** (`QMixtralMoe.route`): one router projection and one Top-k over
  [M, 32]; the weights still row by row, each row's `[1, k]` softmax as decode's
  (`_weights`). Over [M, k] with k = 8 < D the device has neither the column
  `vals[:, :1]` (a load of one element per row) nor a row sum in decode's order,
  which bit-exactness needs. The max of the scores (`amax`, the same value) was
  tried: IREE raises `exp(x - max) / sum` into a `linalg.softmax`, run on the
  host. `SA_MOE_ROUTE_ROWS=1` keeps G1's routing.
- **FormMoeRegions** takes a sort prefix and a Top-k over 1 to 64 rows. With
  M > 1 the ids' extension to i64 moves into the Top-k's region: left outside,
  IREE split it into one scalar dispatch per gathered id, each on the host.
- **The core.** `sahl-to-sahw` records the rows (`sa.moe.rows`) and an extension
  of the ids to i64 in the dispatch (`sa.moe.ids64`, no element-wise work); the
  RISC-V Top-k loops over the rows and writes each id as two words, the id and 0.
  Decode's Top-k (one row, i32 ids) is unchanged.

The 2-layer prefill now has no dispatch on the host (G1: one, 8 ids extended per
row), and a chunk's MoE routing is one export on the core in place of 16.

| Check | Result |
|---|---|
| Host, Granite's 24 layers (§10.2's rows) | 2,304 rows byte-equal with row by row |
| Granite's decode function in the export | identical to G1's |
| 2 layers, `compile_sa.sh --iree-sa-form-moe` | 309 executables, none on the host |
| `dispatch_check`, T = 16 (`--dirty`), 32, 48 (`--dirty`), 64, `--pos 0` | 309 / 309 at each (the 16-row Top-k against the oracle's) |
| `test_moe_sim.py --layers 2`, prompts of 24 and 32 tokens | B and C byte-equal |
| lit, golden | 42 / 42 (`sa_form_moe_regions.mlir` `@torch_sort_prefix_rows`, `sahw_moe_topk_rows.mlir`); 5,353 dispatches identical |

### 11.2 The grouping on the core

**In Flow.** `iree-sa-group-moe-rows` runs after `iree-sa-form-moe-regions`. It
matches an M-row router Top-k region (M > 1) whose i64 ids are read only by the
gathers of §4.1's form: each id is sliced out alone, cast to an index in a
generic's body, and extracted at that index from an [E, ...] tensor, and every
(r, j) is read exactly once. The match does not yet look at the experts' chain or
the weights; G3's rewrite will.

The rewrite adds the grouping to the Top-k's region: a `linalg.generic` tagged
`sa.moe.group = [M, k, E, P_max]` on the i32 ids [M, k]. Its body is a
placeholder, because the op has a meaning only on the core. `SaCodegen` rejects a
dispatch holding it rather than run it on the host, even with
`--iree-sa-host-fallback`.

Its result is the table, i32, 1 + 3·P_max + M·k words (369 at M = 16):

| Words | Content |
|---|---|
| [0] | S = P_max − P, the first pair position used |
| [1 + p] | pair p's expert (p in [S, P_max); 0 below S) |
| [1 + P_max + 2p + s] | the row of slot 2p + s. An odd group's last pair repeats its first row in the second slot (0 below 2S) |
| [1 + 3·P_max + r·k + j] | the slot of (r, j) |

- Each expert's slots are in increasing (r, j) order, two per pair, and the
  experts are in increasing order from position S.
- P_max = (M·k + o) / 2, where o is the largest number of odd groups:
  min(E, M·k), adjusted to M·k's parity.
- The table holds indices, not byte offsets. Scaling them is left to G3's LDPARAMs
  (`mem32[addr] · mul + add`, a 16-bit `mul`), so the record layout is not fixed
  here.
- One stride does not fit that `mul`: the expert weight offset e·I·H (512 KB per
  expert for Granite). G3 adds that column to the table, the core computing the
  product as §4.3 planned.

In G2 nothing reads the table, so canonicalization drops it with the op. The
compiled model is unchanged: the 2-layer build's binaries (309 executables) are
byte-identical, with all 4 prefill Top-k regions matched.

**On the backend.**
- `sahl-to-sahw` takes a `sa.moe.group` generic on a `sahl.topk`'s indices as
  written by the core. The table's address goes in as a fourth buffer of
  `sa.moe.addresses`, and the attribute is copied onto the template. A grouping
  of another shape than its Top-k is an error.
- `buildRawTopk` keeps every row's ids as bytes in the stack (M·k bytes), then
  runs the grouping (`buildGrouping`):
  - the counts per expert, the pairs and S, and each expert's first pair;
  - zeros for the words below S;
  - one pass over the ids in (r, j) order. The f-th slot of expert e goes to
    slot 2·(base[e] + f/2) + f mod 2. An even f also writes the pair's expert, and
    the row into the next slot: that is the dummy of an odd group, overwritten if
    the expert has another slot. The stores happen in program order.
- It uses integer operations only. The stack holds 2E words and M·k bytes: 384
  bytes at Granite's M = 16, within the 5.5 KB the core's firmware leaves.
- The function is marked `no-builtins`: LLVM made the zeroing loops a `memset`
  call, and this code is taken without linking.

**The check.** `compiler/tests/test_moe_group.py` builds a small module per case:
a router projection, its M-row Top-k, and a grouping given on the ids. The pass
moves that grouping into the region. The script compiles the module for the sa
target, builds the RISC-V code for the host, and runs `dispatch_check --rv` on the
Top-k's dispatch. The oracle runs `oracle.group_rows`. `--scores` sets the router
scores:

| M, k, E (P_max) | Scores | P | Result |
|---|---|---|---|
| 16, 8, 32 (80) | uniform | 72 | equal |
| | same (every row on the same 8 experts) | 64 (fewest) | equal |
| | distinct (row r on experts 8r … 8r + 7 mod 32) | 64 | equal |
| | odd (16 experts with 5 rows, 16 with 3) | 80 (P_max) | equal |
| 4, 8, 32 (32) | distinct (one row per expert) | 32 | equal |
| | uniform | 21 | equal |
| 5, 3, 8 (11) | uniform, odd, same | 9, 11, 9 | equal |

The values, the i64 ids and the table are compared byte for byte. A wrong dummy
in the oracle makes it fail (32 words differ). The other checks:
- lit 44 / 44, with `sa_group_moe_rows.mlir` (the match: gathered, ids read
  elsewhere, a row missing, an id twice; a given grouping moved in) and
  `sahw_moe_group.mlir` (the template, a mismatched shape);
- golden: 5,353 dispatches identical.

The grouping's cycles on the core are not measured: the functional simulator does
not count the core. §4.3 estimates 10–20k; G5 measures on the board.

### 11.3 Left for G3

- The rewrite of §4.2: the grouped dispatch consumes the table (§4.4, §4.5), and
  the match covers the experts' chain and the weights.
- The weight-offset column (above). When G3 fixes the record layout, it also
  zeroes the record of position S − 1 (§4.5).

## 12. G3 step 1: the grouped dispatch, every pair run (2027-01-01)

The first step of G3 consumes the table. A chunk's MoE layer becomes the Top-k
with the grouping, one gather, one dispatch of all P_max pairs, and the per-row
combines reading the pairs' records. Still to come in G3 (§12.4): the computed
entry, MR = 2 with the row-merged epilogue, and plan A's checks over P.

### 12.1 The rewrite in Flow

`iree-sa-group-moe-rows` (option `pairs`, on by default) now matches the experts'
chain between the Top-k region and the gathers (`matchExpertChains`):
- the gathers read y_all, a `tensor.concat` of E expanded y_e;
- each y_e's backward slice, cut at the packed tables' slices, is expert e's chain.
  Its seeds are the two [M, I] slices of the gate / up product over the whole
  packed table, at columns e·I;
- all E chains have the same operations and shapes. The other values a chain
  reads are the shared x_q (both products), empty or filled tensors, and x's
  scale [M, 1];
- the packed int8 tables have the same bytes per expert: wstride, 512 KB for
  Granite.

A failed match is reported with its source line, and the grouping then stays
G2's (nothing reads the table).

The rewrite:
1. **The weight column.** The attribute becomes `sa.moe.group = [M, k, E, P_max,
   wstride]`, and the table has P_max more words: e·wstride for pair p at
   1 + 3·P_max + M·k + p (449 words at M = 16). The core computes the product
   (`buildGrouping`, rv32imc has the multiply); the check (E − 1)·wstride < 2³¹
   is at compile time. The Top-k's i64 ids are no longer stored when nothing
   else reads them (their buffer is binding −1).
2. **The gather region** (`sa.moe.gather`): xg [2·P_max, H] int8, row s = x_q's
   row table[1 + P_max + s]; xsg [2·P_max, 16] f32, the row's scale repeated over
   16 words (DMA rows are 8-byte multiples, element-wise rows a multiple of D).
3. **The pairs region** (`sa.moe.pairs`): expert 0's chain cloned per pair over 2
   rows. The packed tables are sliced at ew = table[wAt + p] / wstride, the f32
   scale tables at e = table[1 + p]; x2 = xg[2p : 2p + 2], its scale a [2] vector.
   The products are [2, I/D, D], and [2, 1] values read as (d0, 0) become [2]
   vectors read as (d0), including the element-wise work on the amax. y2 goes into
   the records rec [2·P_max, H] f32 at rows 2p, 2p + 1.
4. **The combine.** The gathers' `tensor.extract` read rec; the ids' uses become
   the table's slots [M, k] as i32 (an i64 extension would be a dispatch per row).
   The weighted sum is unchanged: w·y in j order, as decode.

The records hold the unweighted y, so the combine's multiply stays where it was
and the layer stays bit-exact with decode.

### 12.2 What the backend needed

- **Expert slices at a divided id.** `expertId` takes divui(index_cast(load), C):
  the offset's stride becomes row bytes / C (1 for the weight column, so one
  LDPARAM with mul = 1), and the id's largest value (rows − 1)·C.
- **`gemv_acc` over M < D rows.** A GEMV of a local x [M, K] into acc [M, N/D, D]:
  one row per command with MR = 1, two with MR = 2 where K fits one block (and a
  row pitch if a command covers part of the strips).
- **One scope per pair.** `sahl-expand-kernels` marks each pair's FFN kernel. After
  the expansion each pair's operations, up to its y store, go into a scope of
  their own; values another pair reads (constants, views, the ids' reads, h's
  shared buffer) stay outside. The split insert chain had put every y store at
  the end, so that 80 y buffers were live at once: each store now follows its
  last writer.
- **The gather's copies.** `sahl-tile` puts each independent copy (load, identity
  copy, store) in a scope when a dispatch's local buffers together exceed the
  local memory: 160 rows of 1 KB no longer fill SPAD_A.
- **The combine's slots.** An i32 scalar read only as an index stays in DDR and is
  read through LDPARAM, as the i64 positions are.
- **No FFN region inside a region.** `iree-sa-form-ffn-regions` skips blocks
  inside a dispatch region (it had formed one per pair inside the pairs region).
- **The FFN tail.** `ffnTailAnalyze` refuses an amax read through a view.

### 12.3 The checks

| Check | Result |
|---|---|
| 2 layers, `compile_sa.sh --iree-sa-form-moe` | 215 executables (G2: 309), none on the host |
| `dispatch_check`, T = 64 `--dirty` with scores distinct and odd; T = 80 `--pos 0` with scores uniform | 215 / 215 at each |
| `--skew 64` on the Top-k, gather, pairs and a combine | 4 / 4 (`--skew 24` fails the pairs' GEMV as it fails decode's: GEMV weights need 16-byte aligned bindings) |
| `test_moe_sim.py --layers 2`, prompts of 24 and 32 tokens | B and C byte-equal |
| `test_moe_group.py` with the weight column (wstride 524288 and 4096) | pass |
| lit, golden | 44 / 44; 5,353 dispatches identical, the new case `moe_granite_g3` adds 156 |

`dispatch_check --ids` now fills the elements read through divui by C with id·C,
as the Top-k writes them. The oracle drops a generic's body values after it and
slices a load before converting it: the pairs dispatch had needed over 18 GB.

### 12.4 Left for G3

- **Every pair runs.** The pairs below S compute expert 0 on rows 0 and write
  records nothing reads. The computed entry (§4.5) skips them: done in §13.
- **MR = 2 and the row-merged epilogue** (§9.2): §14.
- **The size.** The pairs dispatch is 15,541 descriptors (995 KB) and the RISC-V
  image grew from 481 KB to 1,190 KB. Executable generalization shares the
  dispatch across layers (§4.5); plan A's code size is checked on the board in G5.

## 13. G3 step 2: the computed entry (2027-01-01)

The pairs dispatch now starts at pair S, the table's word 0 (§4.3), and skips
the pairs below it.

### 13.1 The form

- **One stride, no entry table.** The pairs are the same commands on different
  expert ids, so their lengths differ only by a few descriptors. `sahw-entries`
  (after `sahw-fuse-ve`) pads each position with `sahw.nop` to the longest and
  records that length, the stride. The entry is then two descriptors before
  pair 0:
  - `LDPARAM P = table[0] · stride` (the factor set by `sahw-entries`);
  - `JUMP rel 1`, with a dynamic slot that adds P to field 1.
  Every position can be entered, not only the first 17 (§4.5), at no cost.
- **Three sahw operations.** `sahw.entry {index}` marks a position and emits
  nothing. `sahw.jump` is a relative JUMP with its stride. `sahw.nop` is
  SETREG BASE15 += 0, which needs no PARAM.
- **What a pair may depend on.** A pair entered directly must not rely on an
  earlier pair's commands.
  - `scopePairs` moves the operations that more than one pair uses (and it keeps
    outside the pair scopes) to before pair 0.
  - It tags each pair scope `sa.moe.pair = p`. SahlToSahw emits `sahw.entry` at
    its start.
  - Per pair, SahlToSahw drops the lazily loaded PARAMs (VALID counts, f32
    scalars) that the pair loaded, as it already did for a chunk kernel's rows.
  - The late expert LDPARAMs are already per pair (their key holds the pair's
    offset in the table).
  - `sahw-fuse-ve` does not merge across an entry: it stops at any operation
    other than VE, LD, ST or TRANSPOSE.
- **Plan A.** The JUMP becomes a `switch` on P, with cases k · stride going to the
  position blocks. Each position block clears the known configuration values,
  as a loop body does. A nop emits no code.

For Granite's two layers, the padding costs 234 nops over 80 positions (stride
197). The dispatch grows from 995,008 to 1,010,112 bytes, and the RISC-V image
from 1,190 KB to 1,224 KB.

No interleaving crosses the pairs yet (that is G4), so §4.5's stub for the
skipped tail is not needed.

### 13.2 The checks

| Check | Result |
|---|---|
| `dispatch_check` of the pairs at T = 64 `--dirty` with `--ids` S = 0, 1, 5, 16 | OK at each; the records below 2S are not compared (the simulator leaves them unwritten) |
| `dispatch_check`, T = 64 `--dirty` with scores distinct and odd; T = 80 `--pos 0` with scores uniform | 215 / 215 at each |
| `test_moe_sim.py --layers 2`, prompts of 24 and 32 tokens (real routing, S > 0) | B and C byte-equal |
| lit (new `sahw_entries.mlir`), golden | 45 / 45; only the pairs dispatch of `moe_granite_g3` changed, re-recorded |

`dispatch_check` reads S from the table's word 0, where `--ids` puts its first
value. It then takes the records of the skipped pairs from the simulator's
result, so those rows are not compared.

## 14. G3 step 3: MR = 2 on the pairs (2027-01-01)

### 14.1 What it needed

- **Nothing in the expansion.** Compiled for the board's v3.1 GEMV
  (`SA_GEMV_MR=2 SA_GEMV_RPITCH=1`), `expandFfnFewRows` already takes a pair's two
  rows as one weight stream per projection (`FfnPair`). The expanded form is:
  - the gate and up GEMVs two rows a command;
  - the down projection's GEMVs with the row pitch;
  - the amax, the int8 h and the down projection's epilogue as one VE command over
    both rows (`rowlen`, and the per-row `mo = 2` and per-channel `mo = 1` source
    modes of §9.2).
  Only the gating (the scales, SwiGLU and the product, six VE commands per row
  and chunk) stays per row. It is interleaved with the next chunk's GEMVs.
  The Granite bundles of v3.1 were compiled at MR = 1. The board's overlay has
  MR = 2, so only the compile options change.
- **Plan A.** SahwToRiscv had refused a GEMV of two rows. PCPI's `gemv_run`
  takes the rows (rs2[20:19]) but not the row pitch, and the shims do not pass
  the rows. A two-row GEMV is therefore issued as two `gemv_run`s: row 1's x is
  K / D words on, and its results are at the row pitch (or after row 0's strips).
  The weights are read twice on that path only. `emitRiscvLL` and
  `compileRiscv` take D for this. `rv_equiv.py` expects the same split.
- `SA_EXPAND_STATS` now names the check of `expandFfn` that refused, where a pair
  falls back to one row at a time.

### 14.2 The checks

| Check | Result |
|---|---|
| 2 layers at MR = 2 with the row pitch (`build/moe/granite/l2_g3_mr2`, the same export) | 215 executables, none on the host; the pairs dispatch 804,352 bytes (stride 156, MR = 1: 197) |
| `dispatch_check`: T = 64 `--dirty` with scores distinct and odd; T = 80 `--pos 0` with scores uniform; the pairs at S = 0, 1, 16 | 215 / 215 at each; OK |
| `test_moe_sim.py --layers 2`, prompts of 24 and 32 tokens | B and C byte-equal; the same agreement with the host model as at MR = 1 |
| `rv_equiv.py` on decode's fused MoE layer (two-row GEMVs) | equal |
| lit, golden | 45 / 45; the corpus identical, the new case `moe_granite_g3_mr2` adds 215 |

### 14.3 The pairs dispatch in the model

`perf_model.py` with `qwen3g_cal.json`, on the pairs dispatch's trace from
`dispatch_check` (T = 64). S = 8 is 72 pairs, the mean of §9.1.

| Pairs dispatch | Commands | Cycles, 4 ports | Cycles, 8 ports | LD busy (8) | VE busy |
|---|---:|---:|---:|---:|---:|
| MR = 1, all 80 pairs (S = 0) | 15,140 | 4.83M | 2.86M | 2.53M | 0.81M |
| MR = 1, S = 8 | 13,628 | 4.34M | 2.58M | 2.27M | 0.73M |
| MR = 2, S = 0 | 11,925 | 2.63M | 1.65M | 1.31M | 0.82M |
| **MR = 2, S = 8** | **10,741** | **2.37M** | **1.49M** | 1.18M | 0.74M |

At 8 ports that is 20.6k cycles per pair, against §9.2's 19.8k (VE merged) and
23.6k (VE per row).

**The row-merged gating is not worth doing yet.** In the same model, merging the
gating's two rows into one command lowers the VE's busy time from 0.74M to
0.63M cycles. The total does not improve (1.49M to 1.50M). The dispatch is bound
by the weight stream, and the gating already hides behind the next chunk's GEMVs.
The merge would also need:
- the per-row x scale as a vector source (it is a PARAM today);
- the last product still per row, because h's rows are K apart.

The remaining 0.31M between the total and the LD's busy time is most likely at
the pairs' boundaries (not yet broken down): each pair's tail (amax, int8 h,
down) waits on its own gating, and the next pair's stream waits on that tail. That is G4's schedule across pairs
(K2's order G_p, G_{p+1}, D_p).


## 15. G4: the schedule across the pairs (2027-01-01)

### 15.1 The form

`interleavePairs` (`SahlExpandKernels.cpp`, after scopePairs has hoisted what
the pairs share) cuts each pair at two markers that the expansion now leaves:
`sa.moe.tail_start` after the FFN kernel and `sa.moe.down_start` before the
down projection. That gives three parts:
- G_p, the gate / up chunks;
- T_p, the tail (the amax and the int8 h);
- D_p, the down GEMVs, the epilogue and the record's store.

Position p's scope holds G_p, D_{p-1}, T_p (K2's order for experts), and a last
scope holds D_{P-1}. Entered at S, the position's D_{S-1} runs on whatever its
inputs hold. It writes only record S - 1, whose rows (below 2 S) nothing reads.
What the split needed:
- **Lifetimes across a scope.** T_p's results (the row scales, h_q) are function-level
  buffers reserved inside T_p, so their local memory ended with position p's scope,
  before D_p read them in the next one. They are now reserved once, before the
  first pair. A pair's own buffer used in both scopes takes the same buffer as
  pair p - 2 (none in Granite's pairs).
- **h_q in SPAD_A bank 1** (`sa.spad_high`), away from the next pair's x in bank 0.
- **The expert offsets per position.** `applyExpertBases` loads a late offset again
  in each position that uses it, since D_{S-1} may be the first thing that runs.
- **A lowering bug.** `scalarBcast` / `perElementBcast` cached a scalar's broadcast
  word across a later write of the scalar, which is what the interleaving exposed:
  D_p read T_{p-1}'s row scale. The cache is now dropped when its buffer is written
  (a generic, a load, a fill, a copy). No other dispatch of the corpus changed.

`SA_MOE_INTERLEAVE=0` keeps one scope per pair, `=2` puts a pair's three parts in
one scope (for debugging).

### 15.2 The checks

| Check | Result |
|---|---|
| 2 layers at MR = 2 (`l2_g3_mr2`, recompiled) | 215 executables, none on the host; the pairs dispatch 856,128 bytes (stride 166, was 156) |
| `dispatch_check`: T = 64 `--dirty` with scores distinct and odd; T = 80 `--pos 0`; the pairs at S = 0, 1, 16 | 215 / 215 at each; OK |
| MR = 1 (`l2_g3`), the pairs dispatch at S = 0, 1, 16 | OK (stride 207, was 197) |
| `test_moe_sim.py --layers 2`, prompts of 24 and 32 tokens | B and C byte-equal; the host agreement unchanged |
| lit, golden | 45 / 45; only the two pairs dispatches changed (re-recorded) |

### 15.3 The model: the order needs the dispatch of H2

The pairs dispatch at S = 8 (72 pairs), `qwen3g_cal.json`. H2 is `run_list_ooo`:
a command waits only for earlier commands whose address ranges conflict.

| Pairs dispatch | In order, 4 ports | In order, 8 ports | H2, 8 ports | LD busy (8) |
|---|---:|---:|---:|---:|
| G3, one scope per pair | 2.371M | 1.486M | 1.467M | 1.178M |
| **G4, G_p D_{p-1} T_p** | 2.368M | **1.480M** | **1.201M** | 1.183M |
| T_{p-1} after G_p's first chunk (h in two copies) | — | 1.744M | — | 1.193M |
| T_{p-1} spread over G_p's bank-1 chunks | — | 1.552M | 1.298M | 1.183M |

- **On the current hardware, G4 gains 0.4%.** The front end issues in order. D_{p-1}'s
  epilogue waits for D's last GEMV, and T_p's commands wait on each other across
  the VE and the transposes. While they wait, nothing after them issues, so G_{p+1}'s
  weight stream does not start. The LD idles 0.15M before each pair's first
  loads (`pm_gaps.py`: 0.21M before the down GEMVs in G3).
- **With H2 the same order reaches the weight stream's bound**: 1.201M against
  1.183M of LD busy. That is 16.7k cycles per pair, 18% below G3 (20.6k) and below
  G0's 19.8k. G3 itself gains only 1% from H2. The schedule and the dispatch pay off
  only together: a co-design result for the H2 item.
- **Moving the tail does not help either.** T_{p-1} placed under G_p's stream
  conflicts with it in the ACC, because the scoreboard tracks a bank. T reads h in
  bank 0, and half of G's chunks write bank 0. Placed only under the chunks of bank 1,
  it still does not fit: the gating keeps the VE about 80% busy there (935 of 1,186
  cycles per chunk). Both variants are slower (above) and were removed.
- **Acceptance.** G3's 20.6k per pair was already within 10% of G0's 19.8k (+4%).
  G4 keeps that (20.6k) and makes the dispatch ready for H2.

## 16. G5: the board (2027-01-01)

### 16.1 The bundle

- **The export.** `granite24q` exported again with the current `hf_generic`
  (G2 changed the routing after §10's export): `test_hf_moe.py --export-only
  --prefill 16 --max-len 2048 --kv-channel k --kv-calib wikitext-2 train:2048` into
  `build/moe/granite/g5_p16`. It took 7 min 40 s, with a peak RSS of 8.2 GB.
- **The compilation.** At v3.1's MR = 2 with the row pitch (`SA_GEMV_MR=2
  SA_GEMV_RPITCH=1`), `--iree-sa-form-moe --iree-sa-riscv`. It took 419 s: 925
  executables, none on the host; 1.56 MB of RISC-V code.
- **The sim.** `test_moe_sim.py`, 24 layers, the 24-token prompt:
  - B (prefill ≡ decode) and C (plan A ≡ lists) byte-equal;
  - A's decode logits bit-identical with v3.1's board reference (`granite24q_k3`,
    28 steps), so decode is unchanged;
  - the device memory peak is 1359 MB.
- **The board bundle.** `build/deploy_moe_g5_p16` (`deploy_moe.sh`, v3.1's overlay),
  with a window of 1392 MiB in the 1536 MiB pool.

### 16.2 On the board

| Run | Result |
|---|---|
| `board_run.py llm` (24 prompt tokens through prefill, then 4 steps) | logits bit-exact with the sim in 5 / 5 steps; PASS |
| Device memory | peak 1357.6 MB of the 1391.9 MB window |
| A prefill chunk of 16 after the first (`board_profile --batch`) | 71.0M–72.0M cycles, 710–720 ms: 22.2 tok/s |
| Of it, `reduction_449x16x8` (the grouping, §4.3, on the core) | 16.8M cycles, 0.70M per layer (23.4%) |
| Decode after the prefill | 57.6–59.4 ms per step (K3's bundle at MR = 1: 62.1–62.3 ms) |

The time to first token, the prompt through prefill against the same prompt decoded
by K3's bundle (62.1–62.3 ms per step):

| Prompt | Prefill | Decoding the prompt | Speedup |
|---:|---:|---:|---:|
| 32 tokens | 1,471 ms (21.8 tok/s) | about 1,990 ms | 1.35× |
| 128 tokens | 5,922 ms (21.6 tok/s) | about 7,950 ms | 1.34× |

(The prefill times include the first chunk's loading; the decoding times are 32 and
128 steps at the measured rate per step.)

### 16.3 Against the prediction

§9.3 predicted 57.9M cycles for a chunk of 16 over 24 layers, or 27.7 tok/s. The
board takes 72.0M cycles. Most of the 14.1M difference is the grouping on the core,
16.8M against the 3.7M in the prediction (0.156M per layer, the Top-k and the
grouping together). The grouping code is the next item, on the core or on the
accelerator. G4's schedule across the pairs would add about 18% to the pairs'
part, but only with H2's dispatch (§15.3).

Decode also improves with the bundle (57.6 against 62.3 ms per step), because it is
compiled at MR = 2: the decode MoE layer's GEMVs take two rows a command, and the
FENCEs per step drop from 293 to 63–84.

### 16.4 Where the router export's time goes (2027-01-01)

The router export of a prefill layer (`reduction_449x16x8`: the Top-k of the 16
rows, then the grouping, as RISC-V code on the core) was measured two ways.
- **An A/B of the code's place.** `SA_RV_LMEM_SKIP` defaults to `prefill`, so the
  loader keeps prefill's exports out of the core's local memory (T1: "a prompt's
  run once"). This export runs once per chunk and layer, so it executes from DDR,
  one AXI fetch per instruction. `board_profile --batch SA_RV_LMEM_SKIP=` places it.
- **Cycle stamps.** Compiled with `SA_RV_STAMPS=1` (board form only), a grouped
  Top-k adds `rdcycle` / `rdinstret` deltas to mailbox words 0xE0–0xF0: the
  Top-k's cycles, the grouping's, their instructions, the calls. A script reads
  them after the run (`build/moe/granite/g5_stamps`, the same export).

Per call (one layer, one chunk of 16), the prompt of 32 tokens, 48 calls:

| Code in | Top-k | Grouping | Sum | Chunk (24 layers) | Prefill of 32 tokens |
|---|---:|---:|---:|---:|---:|
| DDR (the default) | 535k cycles, CPI 25.4 | 156k, CPI 29.8 | 692k | 71.0M | 1,471 ms |
| the core's local memory | **130k**, CPI 6.15 | **40k**, CPI 7.56 | 170k | **58.3M** | **1,216 ms** (26.3 tok/s) |

Both parts execute the same instructions in either place: 21,079 for the Top-k
(1,317 a row) and 5,250 for the grouping.
- **The place of the code is 75% of the time.** In local memory, the chunk is
  within 1% of §9.3's prediction (57.9M).
- **The Top-k is three quarters of what is left.** Each row reads its 32 scores
  one `ldparam` at a time: a PCPI fence and an uncached DDR load, 512 a call.
  The grouping's stores go to the table in DDR. The core's own work takes about
  4 CPI.
- **Next.** Placing the router exports in local memory is a change of the
  loader's default: skip `prefill` except `rv_only` exports. Then the Top-k's reads
  can be cut: one fence per row, not per score, and the scores read as a burst (or
  a DMA into local memory). The grouping's table can be built in local memory and
  stored once.

### 16.5 The router in local memory by default (2027-01-01)

`sa_loader.c`: with `SA_RV_LMEM_SKIP` unset, the default skip of `prefill`
exports no longer applies to `rv_only` exports (MoE prefill's router). An explicit
`SA_RV_LMEM_SKIP` still applies as given. Only the runtime changed (`sa-llm-run`
rebuilt, host and aarch64); the bundle `build/deploy_moe_g5_p16` is otherwise the
same.

| On the board, default settings | Before (§16.2) | Now |
|---|---:|---:|
| `llm`: logits against the sim | bit-exact 5 / 5 | bit-exact 5 / 5 (2 exports' code in local memory) |
| The router export, 24 layers of a chunk | 16.8M cycles | 4.1M |
| A chunk of 16 after the first | 71.0M–72.0M cycles | 58.6M–59.3M |
| Prefill of 32 tokens | 1,471 ms (21.8 tok/s) | **1,220 ms (26.2 tok/s)** |
| Prefill of 128 tokens | 5,922 ms (21.6 tok/s) | **4,903 ms (26.1 tok/s)** |

The time to first token is now 1.63× (32 tokens) and 1.62× (128 tokens) faster
than decoding the prompt (about 1,990 and 7,950 ms at 62.1–62.3 ms per step), and
the chunk is within 2% of §9.3's prediction.

### 16.6 The Top-k's reads (2027-01-02)

The Top-k (decode's and the router's, `buildRawTopk`) fenced before each score,
because it read the scores through `ldparam`. It now fences once per call and then
loads each score directly (`ldword`). The scores were stored by an earlier dispatch,
and the Top-k issues no command. `SA_RV_TOPK_FENCE=1` restores the old form. The
host's form is unchanged, so the sim's results are too. In the corpus, the MoE
models' Top-k dispatches change (9).

| On the board, prompt of 32 | Before | One fence per call |
|---|---:|---:|
| Top-k per call (stamps) | 129.7k cycles, 21,079 instructions | 125.8k, 20,567 |
| The router export, 24 layers of a chunk | 4.11M | 4.01M |
| `llm` | bit-exact 5 / 5 | bit-exact 5 / 5 |
| Prefill of 32 / 128 tokens | 1,220 / 4,903 ms | 1,214 / 4,896 ms |

**The reads are not what the Top-k's time is.** The fences cost about 8 cycles each.
`SA_RV_OBJ=<file>` writes the board's object for `llvm-objdump`. In it, the
insertion is fully unrolled and the 8 keys stay in registers. A score that does
not enter the top 8 takes about 14 instructions, one of them the DDR load. Each of
the about 19 insertions per row (8 of 32) shifts about 4 places of the values and
ids arrays in the stack, about 60 instructions. An insertion therefore costs about
four scores. At about 4.5 CPI for the other instructions, the 512 DDR loads are a
quarter to a third of the Top-k's 126k cycles (an estimate, not measured apart).
The router is now 6.9% of a chunk. An unsorted top 8 with a running minimum, sorted
once per row, would save perhaps a third of the Top-k's instructions, under 2% of
a chunk. The remaining prefill gap is elsewhere (§15.3: H2's dispatch).

### 16.7 128 prompt tokens, and closing (2027-01-02)

The same bundle with a prompt of 128 tokens (the 24-token prompt repeated):
8 prefill chunks, which use more pair positions and entries than 2 chunks do.

| Check | Result |
|---|---|
| Sim, `test_moe_sim.py --prompt` (128 tokens, 4 generated; `build/moe/granite/g5_p128`) | B (prefill) byte-equal with A (decode) at the last prompt position and 4 steps; C (plan A) byte-equal with A over all 132 steps |
| Board, `board_run.py llm` with that reference | logits bit-exact in 5 / 5 steps, the generated tokens equal; prefill 4,888 ms (26.2 tok/s), decode 58.6 ms per step |

`test_moe_sim.py`'s host reference had a fixed cache of 64 positions and failed
past it (after the device checks). It is now sized by the tokens.

**MoE prefill is closed.** Granite's 24-layer prefill runs on the board bit-exact
with the sim at 24, 32 and 128 prompt tokens. It takes 26.1 tok/s per 16-token
chunk, within 2% of G0's model, and the time to first token is 1.62× faster than
decoding the prompt. Left as separate items (`future_work.md`):
- the 18% of G4's order with H2's dispatch (hardware);
- the serving path (engine, llama.cpp, vLLM) with a MoE prefill bundle;
- models whose per-expert gating does not fit the ACC (M · I > 8192), which keep
  the row-by-row form;
- the release (v3.2).
