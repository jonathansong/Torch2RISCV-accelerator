# VE command pipelining: RTL and compiler interleaving (design, not implemented)

Status (2026-12-26): a design for later. Nothing is built yet.

Measured on the two-slot SmolLM2 trace of G4 (`docs/multirow_gemv_design.md`
§4.6) with the model calibrated there. The figures are model estimates, not
board numbers.

Baseline: the stage 4 overlay with GEMV_MR = 2
(`d16_100mhz_w128_p6_gemv2_mr2_np4_m3hp0_rvhpc1_hp250_pcpi`) and
`build/hfgen/g3_mr2`.

## 1. Why

With two sequences per step the weights stream once, but the per-row VE work
doubles (§4.6 of the multi-row design):
- The Linear epilogues' VE busy time goes from 403k to 880k cycles per step.
- In decode2 the gated FFN is VE-bound: per layer the VE needs 24.4k cycles
  against 18.0k for the weight stream.

A VE command costs about `a · groups + b`. The fixed part `b` has been fitted
to the board (`build/perfmodel/qwen3g_cal.json`):

| class | b (cycles) |
|---|---:|
| fp | 24.5 |
| fp function | 42.7 |
| fp reduce | 28 |
| integer | 115 |
| TRANSPOSE | 469 |

Two-row epilogues issue many short commands: 6 to 8 groups each, against 16 to
24 groups in the one-sequence step. So `b` weighs more in decode2 (11,980
Linear / FFN VE commands per step, against 4,225 in `main`).

Today `sa_vefp` takes a command only when the previous one has fully drained:
- `cmd_ready = !active`;
- `active` clears after the last group is written.

`sa_unit` also routes a VE command only when both VE engines are idle. So `b`
is paid in full by every command, even when the next command does not depend
on it.

## 2. What the trace says

### 2.1 Dependences

`compiler/tests/ve_whatif.py`, per step. Each VE command is classified against
the previous VE command of its list, using address-range conflicts (RAW, WAR,
WAW):

| | main: dependent | main: independent | decode2: dependent | decode2: independent |
|---|---:|---:|---:|---:|
| Linear / FFN | 2,558 (73k) | 1,516 (38k) | 7,070 (227k) | 4,789 (119k) |
| decode attention | 3,750 (172k) | 750 (58k) | 5,820 (301k) | 900 (102k) |
| norms, elementwise | 561 (32k) | 33 (1k) | 1,028 (194k) | 66 (2k) |

The numbers in brackets are the fixed cost `b` of those commands.

Most VE work is a chain: each operation reads the previous one's result. For a
dependent command `b` is the pipeline's latency (P0..P15 and the write). No
overlap removes it; only fewer operations, or a shorter pipeline, would.
Overlap can hide only the `b` of independent neighbours.

### 2.2 Forms of the Linear / FFN commands (decode2, per step)

| commands | form | where |
|---:|---|---|
| 3,648 + 1,320 | `MUL` LIN (accumulator × per-column scale), 8 / 6 groups | every epilogue, per row and group |
| 2,208 + 1,320 | `MUL` by a broadcast scalar (the row's x scale), 8 / 6 groups | every epilogue, per row and group |
| 720 | `ADD` LIN, 6 groups | an epilogue's add of a chunked input |
| 720 + 630 | `COPY` with EXP (A = −1), then `COPY` with RECIP (A = 1, B = 1) | SiLU |
| 662 | `COPY` with REDUCE MAX, 1 group | amax |

The two rows' chains for one group are independent of each other. Today they
are issued one row after the other, so adjacent commands depend on each other.

## 3. Model what-ifs

`perf_model.py` gained `Arch.ve_pipe`: the VE takes the next command once the
previous one's reads are issued, unless their address ranges conflict:
- `1`: any commands;
- `2`: only a stream-mode command after a stream-mode one, as in phase 1 of §4.

`ve_whatif.py` models the other two variants:
- **interleave**: runs of VE commands made of two independent halves are issued
  alternately. This stands in for §5.
- **amem**: see §6.

Model step in cycles per step:

| | main | decode2 |
|---|---:|---:|
| now | 2.405M | 3.843M |
| pipe, any commands | 2.350M (−2.3%) | 3.702M (−3.7%) |
| pipe, stream → stream only | 2.377M (−1.2%) | 3.772M (−1.8%) |
| pipe + interleave | 2.350M (−2.3%) | 3.635M (−5.4%) |
| interleave alone | | 3.812M (−0.8%) |
| amem (§6) | 2.347M (−2.4%) | 3.675M (−4.4%) |
| pipe + amem | 2.302M (−4.3%) | 3.543M (−7.8%) |
| pipe (stream only) + interleave + amem | 2.326M (−3.3%) | 3.556M (−7.5%) |

How to read the table:
- Pipelining and interleaving need each other. Interleaving alone gives
  −0.8%, because without overlap the order does not matter.
- The interleave stand-in only finds 210 runs per step. A compiler pass (§5)
  that interleaves every pair epilogue should do better than −5.4%, but it is
  not measured.
- The stream-only restriction halves the hardware-only gain. The
  special-function commands (SiLU's EXP / RECIP) and the reductions are the
  ones left out.

## 4. RTL: two command slots in `sa_vefp`

### 4.1 Rule

A command B may enter while the previous command A drains when all of these
hold:
1. A's reads are all issued (`rg == G`).
2. B reads nothing A writes (RAW). WAR cannot happen, since A's reads are
   done. WAW is ordered by the single output FIFO.
3. Phase 1: A and B are both stream mode (FUNC NONE / ABS, no REDUCE, not
   TRANSPOSE).

Phase 2 would add the batched special functions (`bmode`, NB = 8). A's batch
must have left the sequencer before B's halves are collected; that is the
`sq_st == Q_IDLE` condition. TRANSPOSE and the sequenced mode (REDUCE) stay
exclusive.

### 4.2 State

Today the command registers are single:
- `m1 m2 md b1 b2 bd G rowlen vld P1 P2 S op relu unary it ot it2 func mo1 mo2 red swapneg seqmode bmode imm cA cB`.

The proposal splits them by who reads them:
- **Read unit** (`b1 b2 m1 m2 mo1 mo2 P1 P2 G rowlen vld rg i1c i1d i2c i2d gr row`): belongs to the
  command being issued. It is reloaded when B enters, as `cmd_valid && cmd_ready`
  does today.
- **Datapath and write fields** (`op unary swapneg it it2 imm cA cB func relu ot md`): two
  slots, `cs[0]` and `cs[1]`. The group tag built at issue (`ret_dst`,
  `ret_mask`, `ret_first`, `ret_rowlast`, carried as `p0_*` and on to the
  stages) gains one slot bit. Every stage that reads a command field indexes
  the slot by its token's bit. That is P0's i2f selection by `it` / `it2`, the
  OP and `imm`, the affine `cA` / `cB`, ABS, RELU, and the output conversion
  by `ot`.
- **Output FIFO**: `oq_m[]`, the write memory per entry (today `wmem = md` is
  global). `rd_block` compares the read memory with the head entry's memory.
- **Completion**: `ret_cnt[slot]`, the groups retired per slot. `done` pulses
  once per command, in order, when a slot's last group is written. Several
  groups may be in flight; one FIFO keeps the order.

The scheduler (`sa_sched`) needs no change:
- Its in-flight mask queue pops one entry per `done`, in order.
- Hazards between engines stay as they are.
- Hazards within the VE are new; the RAW check of §4.1 takes them.

`sa_unit` keeps the rule that an integer and an fp command never overlap. Only
`sa_vefp` overlaps with itself: `ve_r` sees `vf_ready`, now `!issuing ||
(rg == G && slot free)`, instead of `!vf_busy`.

### 4.3 RAW check

B's read ranges against A's write range `[bd, bd + nd)`. `nd` is G words, also
for REDUCE outputs, as `sa_sched`'s range check does. Per source:

| mode | words read |
|---|---|
| LIN | `[b, b + G)` |
| MOD P | `[b, b + P)` |
| DIV P | `[b, b + ⌈G / P⌉)` |
| IMM | none |

A source is compared only when it is in the same memory as A's destination.
That is two 16-bit range comparisons per source, at command entry, from the
packet's fields.

### 4.4 Cost and risks

- **Logic**: a second copy of about 150 bits of datapath fields; a slot bit
  through P0..P15 and the FIFO (about 40 flops); a 4-bit memory per FIFO entry
  (32 × 4); the comparators; and a field multiplexer per stage. My estimate is
  1–2k LUT, not synthesized.
- **Room**: the MR = 2 overlay is at 99.83% of the CLBs (105.0k LUT), so this
  may not fit beside GEMV_MR = 2. Check it out of context first, with the
  stage 4 build's settings, not the OOC defaults (§4.4 of the multi-row design:
  the OOC run misplaced).
- **Timing**: the stage multiplexers sit in front of the fp units at 100 MHz.
  The P stages already have slack (WNS 0.49 ns overall). It is not known for
  this path.
- **Semantics**: unchanged. The functional simulator and the compiler's view
  are the same; only timing changes. No CAPS bit is needed.

### 4.5 Verification

- `tb_sa_unit`: random VE streams with dependent, independent and
  same-destination neighbours, every mode and type, compared word for word
  with `llm/sa_funcsim.py`.
- A directed test per hazard: RAW through src1, src2 (MOD / DIV), the output
  memory switching between SPAD and ACC, and a REDUCE or TRANSPOSE after a
  stream command.
- `test_funcsim.py` unchanged.
- Board: G4's `board_profile.sh`. Refit `ve_b` (`perf_model --save-cal`); the
  dependent commands' `b` should stay and the independent ones' drop.

## 5. Compiler: interleave independent chains

### 5.1 Where

- The two-row epilogues of `expandLinear` and `expandFfn` (pair). They run per
  row and group; row 0's chain and row 1's chain read disjoint data.
- Also the chains of separate groups of one row: the epilogue of group g and
  of group g + 1.
- One-sequence steps have fewer such pairs. Their chains are one per chunk; the
  next chunk's chain is separated by the GEMV commands.

### 5.2 How

1. **A VE list-scheduling pass in `sahw`**, after allocation, when local
   addresses are fixed.
   - Within a straight-line region (no LOOP boundary, no FENCE), reorder only
     VE commands among themselves. Each keeps its position relative to the
     other engines' commands whenever their ranges conflict.
   - The pass is greedy: next take a ready VE command that does not conflict
     with the last emitted one, else the next in program order.
   - Dependences come from the same range rules as §4.3, which `perf_model`
     also uses (`conflict`).
   - It is general: any independent VE work benefits, not only the pairs.
2. **Temporaries.** The generic lowering gives each operation a temporary of
   one chunk slice and releases it after the generic. Row 0's and row 1's
   generics may then reuse the same words, a false dependence that forbids the
   swap.
   - The pair epilogues must keep both rows' temporaries live together: one
     scope for the pair, released after both.
   - That costs ACC space: the FFN's `fits()` check counts the gating's
     temporaries (half a bank above the scratch). It must count them twice, or
     take a smaller `nc`.
3. **Emission order** helps the pass: generate row 0's and row 1's generics of
   a group next to each other (today they are) rather than per row over all
   groups.

### 5.3 Against merging the rows into one command

Merging the two rows' epilogues into one VE command per group (2 · ncg groups)
saves the same `b` without new hardware. It also halves the descriptors
fetched. It needs both rows' data contiguous:
- the accumulator is contiguous;
- the per-row scalars use DIV mode on a two-word broadcast;
- the per-column scales use MOD mode;
- the output, though, must be one block.

For the FFN, h is a row-major [M, N] local, so the gated output of a group is
two separate pieces and the merge needs copies. The model gives about −4% for
the merge, counting the fixed cost only. Interleaving with pipelining needs no
layout change and also helps one-sequence chains of independent work.

## 6. Related: A from local memory ("amem")

3,528 commands per step in decode2 are a `MUL` by the row's x scale, a
broadcast scalar computed on the device (an amax / 127). The command before
each has the identity affine (A = 1, B = −0).

If a VE command could take A from a word in local memory, the MUL would fold
into the previous command, and the whole command, its per-group work included,
would go:
- this needs a flag bit: A = lane 0 of a word, read once at command start;
- it is bit-exact, since `OP(a, b) · s + −0` is what the two commands compute.

| | main | decode2 |
|---|---:|---:|
| amem alone | −2.4% | −4.4% |
| amem with pipelining | −4.3% | −7.8% |

- **Hardware**: one extra read before the first group, and a register for A
  per slot. It needs a CAPS bit and the descriptor field: a free FLAGS bit, the
  address in `p1`'s spare half or a new word.
- **Compiler**: a peephole in `sahl-to-sahw`. Fold a `MUL` of a temporary by a
  broadcast scalar into the command that wrote the temporary, when nothing
  else reads it.

A push constant already reaches A through a PARAM (`DYN_VE_A`, used for
generalized scales). A device-computed scalar cannot take that route: LDPARAM
reads DDR, and the scalar is local.

## 7. Order of work, if taken up

1. Pass of §5.2, without hardware. Check in the model with `ve_pipe = 1` that
   the reorder finds the pairs (decode2 target better than −5.4%). Golden: the
   order of VE commands changes but the results do not; run the per-dispatch
   oracle.
2. RTL phase 1 (stream → stream), OOC fit and timing beside GEMV_MR = 2, then
   the testbenches of §4.5.
3. Board: G4 S1–S6 bit-exact, S7 profile, refit.
4. Phase 2 (batched special functions) and amem (§6) if the board confirms
   the model.

## 8. Reproduce

```
SA_PROFILE=1 $SA_PY compiler/tests/test_llm_slots.py --bundle build/hfgen/g3_mr2/slots_bundle \
    --only-profile --profile 2 --trace build/perfmodel/g4/mr2.trace
$SA_PY compiler/tests/ve_whatif.py --trace build/perfmodel/g4/mr2.trace --main-lists 548 \
    --decode2-lists 728 --cal build/perfmodel/qwen3g_cal.json
```

The output of the second command is in `build/perfmodel/g4/ve_whatif.txt`.
