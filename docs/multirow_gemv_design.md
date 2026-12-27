# Multi-row GEMV: one weight stream for two rows

Status (2026-12-27): G0–G4 done and on the board, bit-exact.
- G0, the model (§3), 2026-12-25.
- G1, two sequences on today's hardware (§5): export `--slots 2`, `decodeS`, the engine's `sa_llm_eval_batch`.
- G2, the two-row GEMV unit (§4.1–4.4): the `_mr2` overlay.
- G3, the compiler's two-row commands (§4.5).
- G4, the board and what followed (§4.6–4.9): the row pitch (`_rp` overlay), merged gating, h split over the banks.

Overlay of record: `d16_100mhz_w128_p6_gemv2_mr2_np4_m3hp0_rvhpc1_hp250_pn_lm128_pcpi_rp` (§4.10: MR = 2 with the control core's local memory). Bundles: `build/deploy_g4lm_{qwen3,llama}`, at `4f18c47`.

Llama-3.2-1B `decode2`: 142.71 ms per step, 1.69× one sequence's tokens/s. Qwen3-0.6B: 109.24 ms. Llama's FFN pair runs within 3.6 % of its weight stream.

Open (§6):
- prefill on the two-row unit (G0b);
- per-row attention lengths;
- serving two slots through llama.cpp / vLLM;
- MR = 4: estimated at 2.8–2.9× for Llama, but it does not fit the LUT budget (§4.11).

The design text below was written before the implementation. Each section's dated results supersede it.

Baseline of the design: `main` `d1fc7ef`, the stage 4 overlay of record
`d16_100mhz_w128_p6_gemv2_np4_m3hp0_rvhpc1_hp250_pcpi_fifo2` (`future_work.md` §1.5).
Source: the plan `multirow_gemv_plan` v1.2 (2026-12-24, Chinese, not in the
repository) and its review; this document keeps what the code and the model
support and records where they differ from the plan.

## 1. Goal and scope

The GEMV unit streams a weight matrix once per decode step and multiplies it with
one activation row. Two sequences decoded together use the same weights; with the
unit taking two rows per weight beat (MR = 2), the weight stream, which is most of
a step, is paid once for both. The aim is a hardware / compiler / runtime co-design
study, not single-stream speed:

- ISA and ABI: the row count in every command, capability negotiation, loader checks;
- a memory layout chosen together by the compiler and the hardware (§4.2);
- kernel selection over three engines (D16 array, one-row GEMV, multi-row GEMV)
  with a calibrated cost model;
- runtime: per-sequence KV slots and an active-row table, later paged KV;
- cross-layer bit-exactness (compiler, functional simulator, RTL, board) and the
  model's prediction error as a reported result.

Order (changed from the plan: the software path before the RTL):

| Stage | Work | Gate |
|---|---|---|
| G0 | model of the current step and of B = 2 (this document §3) | done; ×1.41–1.74 aggregate predicted |
| G1 | B = 2 on today's hardware: export, two KV slots, Engine API, small-M lowering by serial GEMV | logits of both sequences byte-equal with two single runs; ARM time split per step / per sequence measured |
| G2 | MR = 2 RTL (§4), funcsim, ISA / CAPS / loader | unit and system tests; OOC timing |
| G3 | the compiler emits `rows = 2`; kernel selection | golden corpus unchanged for M = 1; dispatch_check |
| G4 | board: overlay, bwtest, the two-sequence models | bit-exact; measured against §3 (§4.6: bit-exact, 1.26×; the model corrected) |
| G5+ | paged KV, serving; long-context attention (§3.6) | separate designs |

## 2. Baseline facts checked in the code

| Item | Where | Fact |
|---|---|---|
| PCPI `gemv_run` | `sa_pcpi.v:170-173` | rs2 [15:0] C, [18:16] strips − 1, [28] acc; [27:19] free |
| Descriptor LD mode GEMV | `sa_cmdfetch.v:214-215` | w3 up to bit 58 used; [60:59] free |
| CAPS | `sa_legacy.v:103-104` | GEMV bits 25–27 used; 28–31 free |
| Loader check | `sa_loader.c:368` | mask `0x03E00000` (bits 21–25): a new bit must join it |
| K limit | `sa_gemv.v:84-85` | `rb = K × D` is 16 bits: K ≤ 4080 per command |
| x buffer | routed design | per lane 2 × RAMB36E2, simple dual port 512 × 72: 128 bits × 512 words, 256 used |
| Accumulators | routed design | per lane `am[0:7]` (8 × 512 bits) in LUTRAM; 2,516 LUTRAM cells in the GEMV |

## 3. G0: the model

`compiler/tests/multirow_model.py` on functional-simulator traces of the v3.0
bundles (`build/perfmodel/g0/*_v314.trace`, 32-token prompt, the second decode
step, context about 48), with `perf_model.py`'s command-level timing at the
overlay's nominal 128 B / cycle and the earlier VE / front-end calibrations.

### 3.1 Validation against the board (stage 4 overlay, `profile --batch`, per step)

| | Qwen3-0.6B model / board | Llama-3.2-1B model / board |
|---|---|---|
| device cycles | 7.654M / 7.562M (+1.2%) | 11.748M / 11.701M (+0.4%) |
| LD busy | 5.819M / 5.679M | 10.691M / 10.621M |
| EX busy | 0.425M / 0.425M | 0.193M / 0.193M |
| VE busy | 2.264M / 2.256M | 1.736M / 1.817M |
| ST busy | 0.281M / 0.166M | 0.166M / 0.115M |
| LD bytes | 607.1 / 607.1 MB | 1242.7 / 1242.7 MB |

Nothing was fitted to these totals (the GEMV bandwidth is the nominal one), so the
error is a prediction error. ST is overestimated (small).

Per export (`profile`, one list per dispatch, the board's event counters;
`build/perfmodel/g0/per_export_check.txt`): every Linear export within +0% to +3%,
decode attention −1% (Qwen3) and −8% (Llama), small norms and elementwise exports
−8% to −32% (a few thousand cycles each); totals 7.65M / 7.65M (−0.0%) and
11.75M / 11.76M (−0.1%). The board's batched step (one list) is 1.2% (Qwen3) and
0.5% (Llama) shorter than the per-dispatch one.

### 3.2 Where a step goes

| | Qwen3 | Llama |
|---|---|---|
| Linear exports (`matvec_like_*`) | 72.5% of the step | 90.3% |
| weights streamed | 596 MB | 1236 MB |
| time that goes if the weight stream were free | 55.8% | 76.9% |
| decode attention (T ≈ 48) | 21.5% | 6.7% |
| ARM time per step outside the device (board) | 4.82 ms | 2.73 ms |

Qwen3's fused SwiGLU export (`matvec_like_192x16x1024`, 22% of the step) is only
60% stream-bound: its VE work (gate, SiLU, quantize) runs per sequence.

### 3.3 Two sequences per step

Model of B = 2, MR = 2: a Linear GEMV command serves both rows (weights once, x
load and writeback twice); every other command of a Linear export, and every other
export, runs once per sequence, with no overlap between the two copies
(conservative). ARM time once per step (one list) or once per sequence.

| | Qwen3 ms / step | tok/s total | per sequence | aggregate | Llama ms / step | tok/s total | per sequence | aggregate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 81.4 | 12.29 | 12.29 | 1.00× | 120.2 | 8.32 | 8.32 | 1.00× |
| B2 serial | 162.7 | 12.29 | 6.15 | 1.00× | 240.4 | 8.32 | 4.16 | 1.00× |
| B2 shared, ARM per sequence | 115.7 | 17.29 | 8.65 | 1.41× | 141.0 | 14.19 | 7.09 | 1.71× |
| B2 shared, ARM per step | 110.8 | 18.04 | 9.02 | 1.47× | 138.2 | 14.47 | 7.23 | 1.74× |

At a longer context the gain falls, since attention runs per sequence. Qwen3 at
T ≈ 528 (a 512-token prompt, `qwen3_v314_t512.trace`, model only): the step is
10.91M cycles (attention 44.9%, Linear 50.9%), B2 shared 1.26× (ARM per sequence)
to 1.29× (per step).

The plan's estimate (1.43–1.50× for Qwen3) holds at short context; its 48.6 ms weight share has no
source, the model gives 42.7 ms of stream-bound time (55.8% of 76.5 ms). Each
sequence is slower than alone (Qwen3 9.0 against 12.3 tok/s): the gain is aggregate.
The ARM split matters less than the plan feared (±0.06×).

### 3.4 Kernel selection: the array does not win for decode

The D16 array streams its weights through LD at 16 B / cycle; a pass over W costs
about W / 16 cycles for up to 16 rows. The GEMV with MR rows costs about
ceil(M / MR) × W / 128. With MR = 2 the two meet at M = 16; for M ≤ 16 the
multi-row GEMV is never slower on weight-bound Linear layers. Prefill chunks of 16
rows (now on the array, about 8.5× a decode step) are an open question for G0b:
with MR = 2 they would need 8 passes, equal in weight time, but the per-row VE work
differs between the two lowerings.

### 3.5 Shapes (Linear GEMV commands per step)

| Model | K | commands | x words at M = 2 (2K / 16) |
|---|---:|---:|---:|
| Qwen3 | 1024 / 2048 / 3072 | 3427 / 224 / 224 | 128 / 256 / 384 |
| Llama | 32 / 2048 / 4080 | 256 / 3690 / 512 | 4 / 256 / 510 |

Llama's down projection (K = 8192) is split 4080 + 4080 + 32; the 32-wide tail
(256 commands) is a pre-existing inefficiency. Every shape fits 510 x words, so
the layout of §4.2 needs no extra K split.

### 3.6 Attention at long context is VE-bound, not DDR-bound

Qwen3 decode attention per layer (model, the same export at two contexts):

| T | cycles | LD busy | EX busy | VE busy | of which VE transpose | K / V bytes per step |
|---:|---:|---:|---:|---:|---:|---:|
| 48 | 58.7k | 13.4k | 15.2k | 45.0k | 13.1k | 2.8 MB |
| 528 | 174.9k | 58.5k | 55.6k | 140.2k | 55.9k | 30.3 MB |

The plan's G5 (one V stream for the two query heads of a GQA group) would save
about half of the V bytes: at T = 528 some 7.6 MB, about 0.06M cycles of a 10.9M
step (0.5%). The time is in the VE (transposes 40% of it) and the array, so G5 is
dropped from this line. The long-context target is the attention lowering itself,
for example a K-cache layout that removes the transpose: a compiler / memory
layout question of its own.

### 3.7 Memory

One more KV slot: Qwen3 28 layers × 2 × 2.1 MB = 118 MB at 2048 tokens, Llama 16 ×
2 × 1.06 MB = 34 MB. Qwen3's device peak is 690 MB of an 809 MB heap in a 1536 MiB
pool: a second slot fits.

## 4. Hardware (G2)

### 4.1 Semantics

`ACC[C + (m·S + s)·cstep][j] = (acc ? ACC[…] : 0) + Σ_k x_m[k] · W_s[k][j]`,
m < M ≤ MR, with x_m at SPAD_A words `xword + m·Q`, Q = K / 16 (the plan's §3.1).
M − 1 in rs2[20:19] of `gemv_run` and in w3[60:59] of the descriptor; per command,
no configuration state. CAPS bit 28 = MR ≥ 2; the loader's mask extended; a bundle
that needs MR = 2 is refused on MR = 1 hardware (old hardware ignores the bits and
would run it as M = 1).

### 4.2 x buffer: rows interleaved, no new BRAM

The x buffer has one read port (simple dual port) and 256 of its 512 words free.
At M = 2 each 128-bit word holds 8 k of both rows: `{x1[k..k+7], x0[k..k+7]}`.

- One read gives both rows' x for 8 k; 2 × 4080 / 16 = 510 words fit the 512.
- Load: SPAD_A words of row 0 and row 1 read in turn, each split into the low or
  high half of two buffer words; one read and one write per cycle, 2Q cycles.
- The two-beat pairing (`sa_ld.v:354`, `kh[3:0] != 15`) becomes `kh[2:0] != 7` at
  M = 2: no loss when aligned, at most one single beat per 8 k otherwise.
- M = 1 keeps today's layout; the residency tag gains M (layouts differ).

The plan's URAM options are not needed.

### 4.3 Cost

- Multipliers: +128 (DSP 477 → 605 of 1,248).
- Accumulators: a second `am` per lane (two writes per cycle): about +2.5k LUTRAM.
- Adders, writeback mux, control: estimate +5k–8k LUT in all (margin 16.7k).
- Writeback: 2 × M × S cycles per command, x load 2Q.
- MR = 4 does not fit the LUT margin; W4A8 would reuse the same 256 multipliers
  (`future_work.md` §1.5), a choice to make before G2.

### 4.4 Implementation (2026-12-26)

RTL (`rtl/sysarray`), sa_unit parameter `GEMV_MR` (1 or 2, default 1):

- `sa_gemv.v`: the x buffer at 512 words when MR = 2; the load alternates row 0
  and row 1 words of SPAD_A into the halves of two buffer words (§4.2); a second
  set of `sa_gemv_mul` per lane (row 1's x from the high half of the word, the
  same weight bytes) and a second accumulator `am1` sharing the touched mask; the
  writeback walks row 0's strips then row 1's. The residency tag holds the layout
  (M) and, at M = 2, Q.
- `sa_ld.v`: the two-beat pairing at `kh[2:0] != 7` for M = 2.
- `sa_sched.v`: the result range `(M·S − 1)·cstep`, x range `M·Q`; M > MR is a
  SHAPE error. `sa_cmdfetch.v`, `sa_pcpi.v`: M − 1 from w3[60:59] and rs2[20:19]
  into the LD packet's [159:158]. `sa_legacy.v`: CAPS bit 28.
- `boards/kv260/scripts/build_bitstream.sh -gemv_mr 2` (config suffix `_mr2`).

Software: `llm/sa_funcsim.py` (the oracle: `rows`, `gemv_mr`), the loader's
CAPS mask, the sim transport (MR = 2), `perf_model.py` (M in the GEMV command,
x load M·Q, the tag with M).

Verification:

- `make testmr` (xsim, 6 configurations: GEMV 1 and 2, NP 2 and 4, HP_ASYNC at
  three clock ratios, MR = 1 refusing M = 2): two rows × 3 and 8 strips, K = 64,
  256 and 2,560, accumulate with x resident, one row after two (x reloaded),
  through PCPI, the errors. `test`, `test16`, `test128`, `testhp` unchanged.
  Two rows × 8 strips × K = 256 take 335 cycles against 298 for one row.
- `llm/test_funcsim.py`: half of the random GEMV cases with two rows; errors for
  three rows, two rows on an MR = 1 unit, row 1 past SPAD_A.
- OOC (sa_unit alone, xck26, 100 MHz, GEMV = 2, NP = 4, HP_ASYNC): MR = 1 WNS
  0.359 ns. Synthesized, MR = 2 adds 2.2k LUT, 148 RAM32M16 (1.2k LUTRAM) and
  148 DSP multipliers (444 against 296). The OOC run leaves `DSP_COLS`, the
  scratchpad depths at their defaults, so its totals are above the board's; at
  MR = 2 it fails placement by 27 CLBs (9,335 of 9,308), MR = 1 just fits. The
  board's stage 4 overlay uses 100.4k LUT (85.7 %), 98.7 % of the CLBs, 477 DSP.
- Board overlay `d16_100mhz_w128_p6_gemv2_mr2_np4_m3hp0_rvhpc1_hp250_pcpi` (the
  stage 4 parameters with `-gemv_mr 2`): routed, setup WNS 0.492 ns (stage 4:
  0.474), hold WHS 0.011 ns; 105.0k LUT (89.7 %, +4.6k), 6.6k LUTRAM (+1.2k),
  605 DSP (+128, as §4.3 estimated), 99.8 % of the CLBs. It fits, with little
  room left for MR = 4 or other units on the same overlay. Board measurement: G4.

### 4.5 G3: the compiler emits two-row commands (2026-12-26)

`--iree-sa-gemv-mr=2` (`SA_GEMV_MR=2` in `compile_sa.sh`; the target config's
`gemv_mr`, required CAPS bit 28):

- `sahl.gemv` takes x [M, K] (M ≤ `gemv_mr`, contiguous in SPAD_A) and acc
  [M·S, D]; `sahl-to-sahw` sets `sahw.ld`'s `gemv_rows`, serialized into
  w3[60:59]. A unit of one row refuses it (lit `sahl_gemv_rows.mlir`).
- `expandLinearFewRows` and `expandFfnFewRows` take the rows in pairs: one x
  load [2, K], one GEMV command per group of ncg ≤ 8 strips for both rows, the
  accumulator of a chunk laid out per group as row 0's strips then row 1's; the
  epilogue (the gating) per row and group, the per-column inputs loaded once,
  each row's scalars its own. A pair is taken when K ≤ 4,080 (one K block: the
  rows contiguous, 2Q ≤ 510 buffer words) and x is int8; an odd row, or a layer
  the pair does not cover, keeps the per-row kernel.
- Unchanged at MR = 1 (golden corpus identical). decode2's attention stays per
  row: its "weights" are the sequence's own V cache.

Two-slot SmolLM2 (`build/hfgen/g3_mr2`, `--slots 2`, D = 16, 4 ports):

| | GEMV commands per step | model (cycles) | LD bytes per step | tokens/s vs one sequence |
|---|---:|---:|---:|---:|
| `main` (one sequence) | 2,034 | 2.94M | 136.9 MB | 1× |
| `decode2`, MR = 1 (§5.3) | 4,068 | 5.80M | 274.1 MB | 1.01× |
| `decode2`, MR = 2 | 2,304 | 3.71M | 138.8 MB | 1.58× |

(Per step from the sim's trace, through `perf_model.py` at `Arch`'s defaults,
4 ports of 16 B / cycle and uncalibrated VE: an error, corrected in §4.6. The GEMV commands
left at one row under MR = 2 include the attention's p · V.) Oracle: decode2's and the two-row prefill dispatches, 66,
OK at t = 16, t = 32 dirty and pos 0; S1–S4 byte-equal on the sim. The 1.58×
is in the range the plan expected (1.4–1.7×); the board measurement is §4.6.

### 4.6 G4: on the board (2026-12-26)

The `_mr2` overlay of §4.4 (`picorv32.bit` md5 `08c8f6e1ec6808c1`) with the
`SA_GEMV_MR=2` build (`build/deploy_g3_mr2`, `board_slots.sh 32`; log in its
`results/`). S1–S4 are byte-equal with slot 0's single-sequence reference, as on
the sim. S6, 32 steps each after prefills of 5 and 3 tokens:

| | ms per step | ms per token | tokens/s vs one sequence | model (cycles) |
|---|---:|---:|---:|---:|
| `main` (slot 0 alone) | 26.98 | 26.98 | 1× | 2.94M |
| `main_1` (slot 1 alone) | 26.95 | 26.95 | 1× | |
| `decode2`, MR = 2 | 42.68 | 21.34 | 1.26× | 3.71M |
| `decode2`, MR = 1, stage 4 overlay (§5.3) | 61.5 | 30.7 | 0.88× | 6.59M |

The two-row unit takes decode2 from 61.5 to 42.68 ms per step: two tokens now
cost 1.58 single steps, against the 1.26 that §4.5's model gave.

**Profile** (test_llm_slots.py S7, `board_profile.sh` in the bundle; the
simulator's trace of the same steps in `build/perfmodel/g4`;
`compiler/tests/slots_profile_compare.py`). Pass 1 submits the steps as in
service (`SA_PROFILE=batch`, 32 steps); pass 2 one list per dispatch with the
event counters (2 steps, the trace's steps):

| per step (pass 1) | wall | device | rest of the runtime | lists |
|---|---:|---:|---:|---:|
| `main` | 26.92 ms | 20.52 ms (2.052M) | 6.40 ms | 1 |
| `decode2` | 41.35 ms | 31.65 ms (3.165M) | 9.70 ms | 3 |
| ratio | 1.54 | 1.54 | 1.52 | |

The submissions (list build, ring, wait) take the device time and almost
nothing more; the rest is the runtime outside them (the module's VM, command
buffer recording of 548 or 728 dispatches, the logits). Device and host grow
alike: the gap is not one of them.

The model was wrong, not the unit. §4.5's figures used `perf_model.Arch`'s
defaults at 4 ports (64 B / cycle, uncalibrated VE), which doubles the weight
stream's time and so overstates what sharing it saves. With G0's settings
(§3: 128 B / cycle, `qwen3g_cal.json`; 400 cycles per list) against pass 2:

| per step (pass 2, one list per dispatch) | model | board | decode2 / main |
|---|---:|---:|---:|
| `main` | 2.405M | 2.122M | |
| `decode2` | 3.843M | 3.243M | model 1.60, board 1.53 |

Per kind, board main → decode2 (cycles per step; LD busy, VE busy):

| | main | decode2 | ratio | LD busy | VE busy |
|---|---:|---:|---:|---|---|
| Linear (GEMV, 181 dispatches) | 1,487k | 2,096k | 1.41 | 1,250k → 1,310k | 403k → 880k |
| decode attention (30 → 60) | 326k | 549k | 1.68 | | 270k → 435k |
| norms, elementwise, rest | 309k | 597k | 1.93 | | |

The weights stream once (LD busy +5%); what doubles is the work per row: the
Linear epilogues' VE (quantize, gating, 2.2×), attention, norms. A Linear
export is no longer bound by its stream alone: LD and VE busy add up to about
its time (2,190k against 2,096k), so the two rows' VE work runs mostly beside
the stream rather than under it. Corrected, B = 2 at short context gives
about 1.3× (board 1.30× in pass 1, 1.26× in S6), not 1.58×. The next steps
for two sequences are on that per-row work: the epilogue's VE commands for both
rows as one (half the per-command cost), overlapping them with the stream of the
next group, and the runtime's 9.7 ms (728 dispatches recorded per step, 3 lists).
The VE side was studied further in `docs/ve_pipeline_design.md` (most VE work
is dependent chains; pipelining plus interleaving about −5%, with an A operand
from local memory about −8% for decode2, model).

**Qwen3-0.6B and Llama-3.2-1B (2026-12-26).** Both were exported with `hf_generic --slots 2 --prefill 2 --max-len 256` and compiled with `SA_GEMV_MR=2`. Llama was compiled after the FFN bound of §5.3 (`69b7dab`). Bundles are `build/deploy_g4_{qwen3,llama}`, on the same `_mr2` overlay, run with `board_slots.sh 32` and `board_profile.sh`; logs and counters are in their `results/`.

S1–S4 are byte-equal on the board for both models, as on the sim. S6:

| | `main` ms per step | `decode2` ms per step | ms per token | tokens/s vs one sequence |
|---|---:|---:|---:|---:|
| SmolLM2-135M (above) | 26.98 | 42.68 | 21.34 | 1.26× |
| Qwen3-0.6B | 77.96 | 114.73 | 57.36 | 1.36× |
| Llama-3.2-1B | 121.07 | 183.47 | 91.73 | 1.32× |

Device cycles per step (pass 2) by export kind. LD busy is the weight stream; for each kind, `main` is shown first, then `decode2`:

| | Qwen3 `main` → `decode2` | LD busy | Llama `main` → `decode2` | LD busy |
|---|---|---|---|---|
| Linear (GEMV) | 5,464k → 6,663k | 5,116k → 5,250k | 10,484k → 14,738k | 10,238k → 12,744k |
| total | 6,827k → 9,240k (1.35) | | 11,437k → 16,901k (1.48) | |

The larger model gains less, against §4.5's expectation, because of one export. Llama's `down_proj` has K = 8192, more than one strip holds (K × D ≤ 65535 bytes: blocks of 4080). `expandLinear` takes a pair only with one K block, so these rows stream the weights once per row:
- `matmul_like_2x128x16x8192`: 2,315k → 4,617k cycles;
- LD busy: 2,291k → 4,582k.

Every other shape's LD busy is within 4% of `main`'s.

The unit needs no change. Row 1's x is read Q words after row 0's, so x can be laid out in SPAD_A per K block as row 0's block followed by row 1's. That makes each block one MR = 2 command, as the MR = 1 path already issues one command per block. Model: about −2.2M cycles per decode2 step (183 → about 161 ms), 1.32× → about 1.50×.

**Done (2026-12-26).** `expandLinear` takes a pair over several K blocks. Each block's two rows are loaded into a `[2, kb]` buffer of their own in SPAD_A (two loads, one per row), and the block's GEMV reads it.

Llama's two-row `down_proj` now has 24 weight-stream commands instead of 48. Checks:
- oracle at T = 16 and 64, `--dirty`, `--full-i8`;
- lit, and the golden corpus identical (it has no MR = 2 export with K blocks);
- sim slots S1–S4 byte-equal.

On the board (same overlay; S1–S4 byte-equal):

| Llama-3.2-1B | before | after |
|---|---:|---:|
| `decode2` ms per step (S6) | 183.47 | 162.67 |
| tokens/s vs one sequence | 1.32× | 1.49× |
| `down_proj` pair, cycles / LD busy per step | 4,617k / 4,582k | 2,531k / 2,456k |
| `decode2` device cycles per step (pass 1) | 16,898k | 14,813k |

Without the bound of §5.3, Llama's two-row gated FFN is unfused: the gate / up `matmul_like_2x512x16x2048`, 32 per step, add about 0.76M cycles of VE beside a shared stream. That is the second item for this model.

### 4.7 A row pitch for the GEMV results (2026-12-27)

**Why.** §5.3 left the pair's gating exposed. An MR = 2 command writes its S strips of row 0, then its S strips of row 1 (`C + (m S + s) cstep`). A chunk of nc strips therefore lays out as nc / ncg groups, each holding row 0's ncg strips followed by row 1's. Every element-wise operation of the epilogue then covers one row and one group (8 strips, 128 elements) instead of one row's chunk. Llama's FFN pair had 8 groups of about 11 VE commands per chunk, against 11 for one row: the chains through the temporaries (`HAZ_VE` 6.8M of the pair's 10.9M cycles) and the in-order dispatch behind them were what remained.

**The unit.** One more command field, the row pitch P (ACC words). Row 1's strip s goes to `C + P + s cstep`. P = 0 keeps the old layout.
- Descriptor: LD w4[15:0], a word no LD used (fetched with every descriptor). Packet bits [175:160] carry it to `sa_gemv`.
- `sa_gemv`: at the switch to row 1 the writeback address restarts from `C + P` instead of continuing. One 16-bit register and a mux, no new state.
- `sa_sched`: the result range ends at `C + P + (S − 1) cstep`; it is checked against ACC and its bank halves feed the scoreboard, which tracks hazards per bank half, so the strips between the rows add nothing.
- CAPS bit 29 (with GEMV_MR = 2); the loader refuses a bundle that needs it on an overlay without it. PCPI's `gemv_run` passes P = 0, since the RISC-V path does not emit two-row GEMVs yet.

**The compiler.** `--iree-sa-gemv-row-pitch` (`SA_GEMV_RPITCH=1`, target configuration `gemv_rpitch`).
- `sahl.gemv` takes acc as `[M, S, D]`, rows a static stride apart; `sahl-to-sahw` turns that stride into `gemv_rpitch` (lit `sahl_gemv_rpitch.mlir`). A contiguous `[M, S, D]` needs no pitch; a pitched one on a unit without it is refused.
- `expandFfn` and `expandLinear`, pairs only: the chunk's accumulator is `[2, nc, D]`. The GEMV of group g writes the view `[2, ncg, D]` at strip g, row 1 nc words after row 0. The epilogue (the gating, the linear's requantization) runs once per row over the whole chunk, as one row's does. The next chunk's GEMVs are spread before the two rows' epilogues (§5.3's interleaving, with two pieces instead of 8).

**Checks.**
- RTL: `make testmr` (6 configurations): two commands put each row's 6 results contiguous; accumulate through the pitch; a pitch below the strips' span (rows interleaved); row 1 past ACC (range error). `test`, `test16`, `test128`, `testhp` pass.
- Oracle: `llm/sa_funcsim.py` takes the field; `test_funcsim.py` gives every fourth random GEMV a pitch, plus a range error.
- Llama's FFN pair dispatch (`matmul_like_2x512x16x2048`, nc = 64): 1,359 → 272 VE commands, 128 GEMV commands with `rpitch=64`; oracle OK (T 16 and 3, dirty, full-i8).
- Two-slot Qwen3 and Llama (`build/hfgen/g4x/{qwen3,llama}_s2rp`, `SA_GEMV_RPITCH=1`): every paired dispatch takes the pitch except Qwen3's lm-head pair, a single group whose rows are contiguous anyway. Oracle OK on every paired dispatch (T 16, T 3 dirty; Llama also T 64 full-i8). The whole-model oracle's other failures are the oracle's (`arith.maxsi` in `slow_memcpy`; TRANSPOSE shape in decode attention at T 3), as in earlier runs. Lit, golden identical, sim slots S1–S4 bit-exact.

**Overlay** `d16_100mhz_w128_p6_gemv2_mr2_np4_m3hp0_rvhpc1_hp250_pcpi_rp` (`picorv32.bit` md5 `f58b92e97a8571c8`): routed, setup WNS 0.191 ns, hold WHS 0.010 ns; 105,037 LUT (89.7 %, the same as `_mr2`), 99.4 % of the CLBs.

**Board** (bundles `build/deploy_g4rp_{qwen3,llama}`; S1–S4 bit-exact on both):

| | before (interleaved, §5.3) | row pitch |
|---|---:|---:|
| Llama `decode2` ms per step (S6) | 152.28 | **149.76** |
| Llama tokens/s vs one sequence | 1.59× | **1.62×** |
| Llama `decode2` device cycles per step | 13,797k | 13,484k |
| Llama FFN pair, 32 calls: cycles / LD idle | 10.91M / 2.04M | 10.53M / 1.68M |
| Llama FFN pair: VE commands / VE active / `HAZ_VE` | / 3.85M / 6.8M | 8,704 / 3.35M / 4.38M |
| Qwen3 `decode2` ms per step (S6) | 110.34 | 110.37 |
| Qwen3 `decode2` device cycles per step | 8,876k | 8,758k |
| Qwen3 FFN pair, 56 calls: VE commands / VE active / LD idle | 25,760 / 2.39M / 0.72M | 9,128 / 2.20M / 0.67M |

The commands went down 3× and the chains (`HAZ_VE`) by a third, but the time much less. The VE's active time hardly changed: the pair's epilogue is bounded by the fp32 VE's element throughput (two rows' gating, about 0.7 of the weight stream for Qwen3), not by the commands or their dependences. Qwen3's 1.2 ms of device time per step does not show in its wall-clock step, which is within noise of before. What is left of the pair's exposed time is the VE work itself (fewer fp32 operations per element in the gating, or more VE throughput) and the tail after the stream (the last chunk's gating, the amax and int8 output pieces of `ffnRowTail`).

### 4.8 Fewer VE commands per gating element (2026-12-27)

**Why.** After §4.7 a row's gating over a chunk of Llama's FFN pair was 12 VE commands of 1,024 elements, plus a one-word broadcast:
- dequantization: `acc · col`, then `· s` (s the row's activation scale, broadcast first);
- `−g`, `exp`, `+1`, `1/x`;
- the same dequantization for up;
- `σ · g`, `· u`, a final copy into h.

A VE computes `FUNC(OP(s1, s2) · A + B)`. Merging stages into one command gives the same bits as the separate commands, because each stage rounds like its operation. `sahw-fuse-ve` already merges stages, yet half of these commands were left alone. Nothing new in the hardware was needed; both changes are in the compiler and the results stay bit-exact.

**1. `sahw-fuse-ve` liveness.** A merge needs the intermediate to have no other reader. The pass counted any later read of the same words as a reader, including a read after a later VE had overwritten them. Only a −inf mask was given the overwrite rule. In a chunked kernel the temporaries are reused two chunks later (and by the tail's pieces), so `−g → exp`, `+1 → 1/x` and the final copy only merged where an address happened not to be reused. Now a later VE that writes over the intermediate (a static length, or the same dynamic length) ends its live range for every merge. Effect: 12 → 10 commands per row and chunk; across the golden corpus, smaller dispatches only.

**2. A scalar as a dynamic A.** Before, the row's activation scale was copied into each bank (DMA, plus LDPARAM for a 4-byte offset), broadcast by a one-word REDUCE, and multiplied in a command of its own.
- `onlyScaled` (`SahlKernels.h`): an fp32 rank-0 input whose every use is a multiplication with a non-constant.
- `expandFfn` hands such an input to the gating straight from DDR, no copy.
- `sahl-to-sahw` reads such an input through LDPARAM, once per kernel (`f32Params`), and only if the dispatch does not write its binding: LDPARAM reads DDR at fetch time. Each `x · s` becomes a COPY with A taken from the PARAM (`DYN_VE_A`).
- `sahw-fuse-ve` merges a dynamic A into the producer like a constant A, within the two dynamic fields a command may carry. `acc · col · s` becomes one command.

Lit: `sahl_to_sahw.mlir` `scaled_by_param`.

**Result per row and chunk.** 6 commands, no broadcast:
- `(acc_g · col_g) · s`
- `exp(−x)`
- `1/(x + 1)`
- `(acc_u · col_u) · s`
- `σ · g`
- `· u`, written into h directly.

Llama's FFN pair dispatch went from 272 to 182 VE commands. The oracle is OK on it at T 16, T 3 dirty and T 64 full-i8.

**Checks.**
- Lit 34/34.
- Golden: 29 dispatches changed, all smaller (decode FFN, MoE experts, a few prefill element-wise ones); re-recorded. The oracle gives the same results on them as on the recorded binaries. The only failures are at T 3 and are the known decode-attention `TRANSPOSE shape` / `VE fp shape` and the MoE slice's DDR range; the recorded binaries fail the same way.
- Two-slot builds (`build/hfgen/g4x/{qwen3,llama}_s2sc`): 60 / 37 dispatches changed. Oracle OK at T 16 and T 64 full-i8; at T 3 dirty the same decode-attention failures as the §4.7 binaries. Sim slots PASS.

**Board** (bundles `build/deploy_g4sc_{qwen3,llama}`, the `_rp` overlay; S1–S4 bit-exact on both):

| | row pitch (§4.7) | merged gating |
|---|---:|---:|
| Llama `decode2` ms per step (S6) | 149.76 | **148.38** |
| Llama tokens/s vs one sequence | 1.62× | **1.63×** |
| Llama `decode2` device cycles per step | 13,484k | 13,362k |
| Llama FFN pair, 32 calls: cycles / VE commands / VE active | 10.53M / 8,704 / 3.35M | 10.32M / 5,824 / 2.95M |
| Qwen3 `decode2` ms per step (S6) | 110.37 | 109.77 |
| Qwen3 FFN pair, 56 calls: cycles / VE commands / VE active | 3.74M / 9,128 / 2.20M | 3.68M / 6,552 / 1.99M |

The pair's LD busy time is unchanged (8.84M for Llama): the weight stream is the floor. VE active fell by about 12 %, LD idle a little, `HAZ_VE` not at all. Halving the gating's commands saves much less than half of the pair's VE time. The gating is no longer what the pair waits on; what is left is the tail after the stream (the last chunk's gating, `ffnRowTail`'s amax and int8 pieces) and the chains between the remaining commands.

### 4.9 The pair's tail under the weight stream (2026-12-27)

**Where the time went.** After §4.8 the Llama pair, per call in `perf_model` (`qwen3g_cal`, 8 ports, board within 1 %), took 324.0k cycles against a weight stream (LD busy) of 280k. Two things kept it above the stream:
- the tail after the last GEMV, 25.6k: the last chunk's gating 14.2k, `ffnRowTail`'s amax 7.0k and int8 pieces 4.4k;
- about 20k of LD idle inside the stream, one gap of ~4.7k after each even chunk.

**The gaps: a bank conflict the scoreboard cannot see past.** The unit tracks hazards per bank half (SPAD_A, SPAD_B, the ACC halves) and dispatches in order. h (8,192 words for Llama) filled bank 0's area above the scratch, so the gating temporaries of the even chunks (bank 0) were placed in bank 1. The next chunk's GEMVs write bank 1. The gating's commands then wait on those GEMVs, and the GEMVs queued behind the gating wait for it to dispatch. The stream stalls although the words do not overlap.

**First try, rejected: the last chunk's gating per group** (and the amax in the chunks). The model gave the tail 25.6k → 8.0k. On the board it was slower: Llama 148.38 → 149.36 ms, Qwen3 109.77 → 110.29 ms, with twice the VE commands. The group gating reads the bank the last chunk's GEMVs are writing, the same conflict as above. The amax in the chunks alone changed nothing (modelled 325.8k).

**What was done** (`SahlExpandKernels.cpp`; bit-exact):
1. **h split over the banks** (`FfnPair::hs`): each bank reserves its half of h above its scratch (`sa.prefer_bank`). Row r's slice of chunk i lives in chunk i's bank, so a chunk's gating touches only its own bank. Each row's gating has a scope of its own, so both rows' temporaries fit in the bank. The tail's int8 pieces read the slices.
2. **The amax in the chunks** (`FfnTail`, split out of `ffnRowTail`): the amax's [M] is reserved and filled at the kernel. Each row's gating of a chunk is followed by its amax piece (`sahl.accumulate`), under the next chunk's stream. An abs-max is order-independent, so the bits stay the same.
3. **Tapered last chunks**: with a split h, the last chunks shrink (…, 4, 2, 1, 1 groups of `ncg` strips). Each chunk's gating hides under the next chunk's GEMVs, and only one group's gating is left after the stream.

Model, per call: §4.8 324.0k → h split 297.6k (no LD idle) → tapered 290.3k (tail 9.3k). The range-checked scoreboard (`run_list_ooo`) would give 289.9k for the tapered version: the bank-placement fix captures nearly all of what that hardware change would.

**Checks.**
- Oracle on the pair dispatch: OK at T 16, T 3 dirty and T 64 full-i8, for both steps.
- Lit 34/34; golden identical (the corpus has no MR = 2 pair).
- Two-slot builds (`build/hfgen/g4x/{qwen3,llama}_s2tp`): 1 dispatch changed in each model, oracle OK at T 16, T 3 dirty and T 64 full-i8. Sim slots PASS.

**Board** (bundles `build/deploy_g4hs_*` for step 1 and 2, `build/deploy_g4tp_*` with step 3; S1–S4 bit-exact):

| | §4.8 | h split | tapered |
|---|---:|---:|---:|
| Llama `decode2` ms per step (S6) | 148.38 | 143.99 | **142.71** |
| Llama tokens/s vs one sequence | 1.63× | 1.68× | **1.69×** |
| Llama FFN pair, 32 calls: cycles | 10.32M | 9.43M | 9.18M |
| Llama pair: LD busy / VE commands / `HAZ_VE` | 8.84M / 5,824 / 4.76M | 8.85M / 7,776 / 1.25M | 8.86M / 10,176 / 1.40M |
| Qwen3 `decode2` ms per step (S6) | 109.77 | 109.36 | **109.24** |
| Qwen3 FFN pair, 56 calls: cycles | 3.68M | 3.61M | 3.56M |

Llama's pair now runs within 3.6 % of its weight stream.

**Co-design note.** The scoreboard's coarse granularity (a bank half) turns address-disjoint work into false dependences. The compiler can avoid them by placement: each chunk's whole working set goes in one bank, and the next chunk's in the other. That gets most of what finer-grained (range-checked) hazard tracking would give, without the hardware. Placement is therefore part of the schedule. An allocator that only asks "is there room" can serialize a pipeline that is otherwise free of conflicts.

### 4.10 One overlay with the control core's local memory (2026-12-27)

`build_bitstream.sh` with the `_rp` overlay's options plus `-pico_native 1 -pico_lmem 128` (`docs/local_memory_t1.md`): `d16_100mhz_w128_p6_gemv2_mr2_np4_m3hp0_rvhpc1_hp250_pn_lm128_pcpi_rp`, `picorv32.bit` md5 `12d8934d5f706342`, 27 minutes.
- Timing: WNS +0.123 ns, WHS +0.010 ns.
- Resources: 105,597 LUTs (+560 over `_rp`, 90.2 %), CLB 99.86 %, 606 DSPs, 138 BRAM tiles (unchanged), 8 UltraRAMs.

Board, every result bit-exact:

| | `_rp` overlay | merged overlay |
|---|---:|---:|
| Llama `decode2` (S6, `build/deploy_g4lm_llama`) | 142.71 ms | 142.65 ms |
| Qwen3 `decode2` (S6, `build/deploy_g4lm_qwen3`) | 109.24 ms | 109.23 ms |

T2 on the merged overlay (the `_s4f` bundles with the current launcher and `sa-llm-run`; logs in `build/t2lm2`), decode ms per step:

| | lists | plan A, code in DDR | plan A, code in the local memory | `_lm128` overlay (`local_memory_t1.md` §3.2) |
|---|---:|---:|---:|---|
| Llama-3.2-1B | 120.1 | 144.3 | **123.1** | 119.9 / 144.1 / 122.9 |
| Qwen3-0.6B | 81.0 | 116.1 | **86.1** | 80.5 / 115.9 / 85.7 |

The two features cost each other nothing. This overlay replaces both `_rp` and `_lm128`: plan B with two slots (`local_memory_t1.md` §3.3) can run on it.

### 4.11 MR = 4: an estimate (2026-12-27)

**Method** (`compiler/tests/mr_extrapolate.py`). Start from the board's MR = 2 counters per export (`build/deploy_g4tp_*`, `board_profile.sh`):
- two-row Linear exports: the weight stream (LD busy) stays, the VE work per row doubles, and the time neither hides scales by 1 (optimistic) or 2 (conservative);
- other two-row exports (norms, element-wise) scale by 1.5 or 2;
- one-row exports (each row's attention and embedding) scale by 2;
- the ARM time outside the device grows by its per-row step from `main` to `decode2`.

At MR = 2 the method returns the measured step. For comparison, G0's model gave 1.74× for Llama at MR = 2 (§3.3), and the board gives 1.73× on the same basis (lists, the profile's wall).

| | `main` | `decode2` (board) | MR = 4 (estimate) |
|---|---:|---:|---:|
| Llama ms per step | 120.8 | 140.0 | 165–174 |
| Llama tokens/s vs one sequence | 1× | 1.73× | **2.8–2.9×** |
| Qwen3 ms per step | 78.0 | 103.6 | 147–159 |
| Qwen3 tokens/s vs one sequence | 1× | 1.51× | **2.0–2.1×** |
| ARM time outside the device (Llama / Qwen3) | 6.7 / 9.8 ms | 12.1 / 17.2 ms | 23 / 32 ms |

- Llama gains most: 86 % of its `decode2` is two-row Linear work, bound by the weight stream (the FFN pair reads 121 B per cycle). Even at MR = 4 the pair's VE work (about 3.1M cycles per step) stays under its stream (4.4M).
- Qwen3 gains less: attention is per row (22 % of `decode2`), and so are its norms.
- The ARM's per-row work grows to 14–22 % of the step. This is the VM, the command buffers and each row's logits.
- At a long context attention grows per row, so the gain falls, as in §3.3.
- Memory at `--max-len 256`: Llama's weights are 1.24 GB of the 1536 MiB pool, and K and V take 4 MiB per slot.

**Hardware.** Measured costs of MR = 2: +4.0k LUTs (`_pn_lm128` 101,577 → 105,597), +129 DSPs, no BRAM. MR = 4 needs:
- DSPs: two more sets of row multipliers, about +256 (862 of 1,248). They fit.
- x buffer: 4 × 4,080 / 16 = 1,020 words, against 512 today (§4.2). That is 2 more BRAM36 tiles, 140 of 144.
- LUTs: about +8k (two more accumulators, adders and writeback paths). That makes about 113.6k of 117,120 (97 %), with CLB already at 99.86 % and WNS +0.12 ns at 100 MHz.
- The multipliers cannot be time-shared between rows instead. Each row's set consumes 128 B of weights per cycle, about the stream's rate, so sharing would halve the stream.

So MR = 4 would roughly add 65 % to Llama's aggregate throughput (1.73× → 2.8–2.9×) at a short context. It does not fit this device comfortably: it needs about 8k LUTs freed elsewhere, or the same budget spent another way. W4A8 (`future_work.md` §1.5) is the alternative use: it halves the weight stream for one sequence and for two.

## 5. G1: two sequences on today's hardware (survey, 2026-12-25)

### 5.1 What exists

- Export (`compiler/frontend/hf_generic.py`): `main` (decode, `input_ids[1, 1]`),
  `prefill` / `prefill_kv` (`[1, M]`) in one module (`aot.FxPrograms`), sharing the
  parameters and the KV cache: one K and one V mutable global (`SaCache`, int8 rows
  `[layers × T, kv_heads × head_dim]`, layer l at `l × T + position`). `valid[T]`
  carries the attention length (one dynamic dimension).
- Prefill already has the shape of a two-sequence step: `_attention_rows` computes
  the M rows' q / k / v projections together, then each row's attention at its own
  scalar position (`cache.positions[m]`), then o_proj on the M rows.
- Engine (`compiler/runtime/llm/sa_llm.h`): one active session per engine;
  `sa_llm_eval` calls `main`, `prefill` or `prefill_kv`.

### 5.2 Experiment: rows = 2 through today's compiler

SmolLM2-135M W8A8 exported with `--prefill 2` (`build/hfgen/g1_smollm2_p2`): 187
executables for the accelerator and 1 for the host. The two-row dispatches are
`matmul_like_2x{12,36,96}x16x576`, `matmul_like_2x36x16x1536`, `reduction_2x576`,
`elementwise_2x576` and the chunk's attention. The two-row prefill was **not
bit-exact with decode** (0 / 5 rows; the 16-row prefill is).

Where it diverged (every ST's bytes captured in the functional simulator, decode's
stores searched in the prefill's in 32-byte pieces): a 2-token prompt (one chunk)
was bit-exact; with 4 tokens the second chunk diverged. In that chunk every int8
tensor still matched decode's, but the f32 after the o-projection differed by 1-2
ulp in about a third of the elements: the attention output's absmax scale differed.
The cause: the chunk attention kernel (`expandAttnChunkBlocked`) takes D rows
only, so with M = 2 it was left unexpanded and the whole attention dispatch was
the host executable (VMVX, another summation order). The first chunk's rows see
at most 2 keys, where the order does not matter. The Linear, norm and FFN
dispatches were not the cause: the two-row forms pass the oracle and their int8
outputs equal decode's.

Fix (2026-12-25): `matchAttnChunk` declines a chunk of other than D rows; its rows
then match one decode attention kernel each (`matchAttnLayer`), bit-exact with
decode by construction. The rows share the K / V cache's conversion (one
operation after CSE); `groupKernels` clones an operation two kernels cover into
the second. Result: 0 executables for the host, `--prefill 2` bit-exact with
decode in 5 / 5 rows (hf_generic PASS), golden corpus identical, lit
`sahl_attn_rows.mlir`. A two-row chunk now runs two decode attentions: right for
G1, where the two rows are two sequences' decode rows.

### 5.3 Plan

1. Compiler: two-row prefill bit-exact with decode. Done (§5.2): the attention
   was the cause, not the Linear layers.
2. Export (`hf_generic --slots S`). Done. K is one buffer, slot-major: slot s's
   layer l starts at row `(s × L + l) × T`, a row offset that a dispatch
   generalized over layers and slots takes as a push constant. V (packed) has one
   buffer per layer and slot: slot 0's `vc{l}` as with one slot, slot s's
   `vc{l}_s`. The functions are `main` / `prefill` / `prefill_kv` for slot 0 and
   `*_s` for slot s ≥ 1 (a static slot each), plus `decodeS`: `input_ids[1, S]`,
   row s on slot s and masked at its own position, the attention length `valid`
   (the caller's, for the longest sequence), every row's logits. With S = 1 the
   export is byte-identical to before (MLIR and parameters). Two layouts failed:
   - both slots' V in one buffer: a slot's slice became a view at a dynamic
     offset inside the generalized attention dispatch (`sahl-to-sahw`: "dynamic
     subview of a binding at a dynamic offset"), so `main` ran on the host;
   - K per slot as well: the KV copies (`slow_memcpy`) got their binding offset
     as a push constant and a `memref.load` the lowering rejects (90 dispatches
     on the host).

   The compiler fix this needed: in `decodeS`, bufferization reuses one local
   buffer for both rows' V conversion, and row 1's conversion comes after its
   scores. `KernelMatcher::operandOf` now takes the last writer of the buffer
   before the contraction (lit `sahl_attn_reuse.mlir`); before, row 1's kernel
   took row 0's load and conversion.
3. Engine. Done. `create_from_flags` finds `main_s` / `prefill_s` /
   `prefill_kv_s` and `decodeS` and binds each session to a free slot (BUSY when
   none is free). `eval` uses the session slot's functions. The new
   `sa_llm_eval_batch(sessions, n, tokens, logits)` makes one `decodeS` call when
   every slot has a token in the batch, and one `eval` per session otherwise.
   `sa_llm_n_slots(e)` reports S.
4. Checks on the sim (`compiler/tests/test_llm_slots.py`, SmolLM2-135M-W8A8,
   `--prefill 2`, S = 2, 0 host executables). Every result below is byte-equal
   with slot 0's single-sequence reference at the same history:
   - S1: slot 1 alone, 7 decode steps;
   - S2: a 5-token prefill on slot 0 and a 3-token prefill on slot 1;
   - S3: 4 `decode2` steps, both rows, sessions in either order;
   - S4: a batch of one session.

   The engine tests E still pass on the one-slot bundle.
5. Board (stage 4 overlay, `board_slots.sh` in `build/deploy_g1_s2`,
   `test_llm_slots.py --board --time 32`). S1–S4 are byte-equal with the
   single-sequence reference, as on the sim. S6 gives the wall time per step:

   | decode2 lowering | one sequence (`main`) | `decode2` (two tokens) | tokens/s vs one sequence | model (decode2) |
   |---|---:|---:|---:|---:|
   | two-row Linear on the array | 26.9 ms | 389.0 ms | 0.14× | 37.4M cycles |
   | Linear one GEMV pass per row | 26.9 ms | 61.5 ms | 0.88× | 6.59M |
   | + attention fused per row | | | | 6.21M (0.95×) |
   | + gated FFN fused per row | | | | 5.80M (1.01×) |

   - A Linear of M < D rows went to the array's generic lowering (a pass of D
     rows at 16 B of weights per cycle, §3.4): `expandLinearFewRows` now writes
     each row as decode's GEMV kernel. This also covers a two-row prefill chunk.
   - decode2's attention was left unfused: `FormAttnRegions` takes the two rows
     for a prefill chunk's rows, and rows reading different caches were left
     unfused. When no row's cache derives from another's (rows of different
     sequences), each row is now its own region, decode's fused kernel. The
     release exports are unaffected (no chunk reads different caches).
   - decode2's gated FFN was not fused (gate, up and the gating were three
     dispatches per layer, +0.4M cycles): `FormFfnRegions` now takes an x of
     M < D rows, and `expandFfnFewRows` writes each row as decode's fused FFN
     kernel (x[r], h[r], the row's scale as a scalar), the per-row amax and the
     int8 output after it left to the generic lowering. decode2 is then 5.80M
     cycles against 5.88M for two `main` steps (oracle: the 65 dispatches of
     decode2 and the two-row FFN; S1–S4 byte-equal on the sim).

     **Bound (2026-12-26).** `expandFfnFewRows` reserves h, `[M, N]` f32, whole in one ACC bank. The chunks' buffers leave about an eighth of ACC for it.

     A decode row of Llama-3.2-1B (N = 8192, 32 KiB) is exactly that much: bank 1's last 512 rows at D = 16. Two such rows failed in `sahl-to-sahw` ("ACC full"). The dispatch then ran on the host fallback, whose libm exp and division differ from the device's SFU by a rounding unit. This hit Llama's two-slot export: `decode2` and the prefill chunk of 2. Prefill was no longer bit-exact with decode only (max |Δlogit| 0.3–2.0), while the chunk of 16 rows (unfused) and Qwen3 / SmolLM2 (2 × 3072 and 2 × 1536) were.

     `FormFfnRegions` now fuses fewer than D rows only when `M · N · 4 ≤ ACC / 8` (`--iree-sa-acc-kb`). A larger h stays unfused and runs on the device. Results:
     - the golden corpus is byte-identical;
     - Llama's prefill chunk of 2 is bit-exact with decode only for 2–5 tokens.

     Fusing such rows would need the per-row amax and int8 output inside the kernel, as decode's `expandFfn` has them, so that only one row's h is live at a time.

     **The tail in pieces (2026-12-26).** The ACC that was missing was not h's. The generic lowering of the tail over the whole `[M, N]` (the amax, then the int8 output) takes a temporary of M·N / D words for each fp32 operation, beside h.

     `ffnRowTail` (`SahlExpandKernels.cpp`) now expands the tail after the rows' gating, in pieces of 128·D elements of one row, each piece a scope as in decode's chunks:
     - the amax pieces come first, filled per row and combined with `sahl.accumulate`;
     - IREE's scale work on the `[M]` amax is then copied per row into scalars, which the output pieces read. The whole op is kept for the scale's store, because DDR stores are 8-byte words. Both copies are the same operation on the same value, so they give the same bits;
     - the int8 output pieces come last.

     h is still reserved whole. Two rows of N = 8192 (64 KiB, a quarter of ACC) fit, so `FormFfnRegions`' bound is now `M · N · 4 ≤ ACC / 4`.

     The two-row fused FFN of Llama compiles and passes the oracle at T = 16 and 64, with `--dirty` and `--full-i8`. With MR = 2 it issues 128 weight-stream commands, against 256 with MR = 1.

     Two-slot exports compiled with `SA_GEMV_MR=2` (`build/deploy_g4_{qwen3,llama}`): every dispatch is on the device, and slots S1–S4 are byte-equal on the sim and on the board. Board S6:

     | | `decode2` ms per step, before → after | tokens/s vs one sequence |
     |---|---:|---:|
     | Qwen3-0.6B (already fused; only the tail changed) | 114.73 → 114.49 | 1.36× |
     | Llama-3.2-1B (unfused → fused) | 162.67 → 157.91 | 1.49× → 1.53× |

     Llama's `decode2` device time is 14,813k → 14,364k cycles per step (pass 1). The fused pair takes 6,022k cycles for its 16 calls, against 6,116k for the unfused gate / up. It also removes most of the separate amax and output dispatches (`reduction_NxN` 572k → 353k, `elementwise_NxN_fNxfNxiN` 265k → 125k).

     The pair is still 1.6M cycles over its stream (LD busy 4,428k, VE busy 1,910k).

     Moving the amax into the chunks did not help. Each row's amax piece went right after its chunk's gating, as in decode's kernel. The dispatch passed the oracle, and both models stayed bit-exact on the sim and on the board. Llama's `decode2` was 158.15 ms and 14,392k cycles, against 157.91 ms and 14,364k: the pair's 16 calls took 6,049k cycles, against 6,022k. The tail is about 1% of the dispatch. The change was not kept (2026-12-27).

     The exposed time is the gating itself. One row's gating (VE 825k for 16 calls in `main`) hides under the next chunk's stream. Two rows' gating (1,910k) is about 0.84× serialized with it, although it is only 0.43× of the stream.

     **Why: in-order dispatch (2026-12-27).** The unit hands out commands in program order, each when its engine takes it. The pair's gating is written per row and per GEMV group (8 tiles, the MR = 2 accumulator holds row 0's strips then row 1's), so a chunk has 8 groups of about 11 VE commands, 4.8× the commands of one row's 512-element operations. Behind the next chunk's GEMVs, that run of VE commands kept the GEMVs after it waiting until the VE had taken them all. Counters for the pair's 32 calls (2 steps): 12.10M cycles, LD busy 8.85M, VE active 3.85M, `DISP_FULL` 9.9M.
     - Issuing the next chunk's second projection before the gating changed nothing (12.05M): the dispatcher then waited on the LD engine for those GEMVs, with the gating behind them.
     - **Interleaving** works: one GEMV command of the next chunk, then one group of this chunk's gating, and so on (`expandFfn`, pairs only). The same commands are issued, in another order. Oracle OK (T 16 / 64, dirty, full-i8), lit, golden identical, slots S1–S4 bit-exact on the sim and the board.

     | | pair, 32 calls: cycles (LD idle) | `decode2` ms per step | tokens/s vs one sequence |
     |---|---|---:|---:|
     | Llama-3.2-1B, before | 12.05M (3.19M) | 157.87 | 1.53× |
     | Llama-3.2-1B, interleaved | 10.91M (2.04M) | **152.28** | **1.59×** |
     | Qwen3-0.6B, before | | 115.46 | 1.35× |
     | Qwen3-0.6B, interleaved | | **110.34** | **1.41×** |

     Device time per `decode2` step: Llama 14,370k → 13,797k cycles, Qwen3 9,393k → 8,876k.

     2.0M of the pair's 10.9M cycles are still exposed. Now the VE waits on hazards (`HAZ_VE` 6.8M): each group's ten commands are a chain through its temporaries. Fewer commands per group (one row's 512 elements per operation would need the accumulator's rows contiguous, a GEMV output pitch for row 1) and the VE pipelining of `docs/ve_pipeline_design.md` are what is left. The row pitch is §4.7: Llama 149.76 ms (1.62×), Qwen3 unchanged; the epilogue is now bounded by the VE's fp32 throughput.
   - On today's unit each row streams the weights again, so B = 2 is about 1.0×
     at best ("B2 serial", §3.3). The shared weight stream (G2, §4) is what gives
     the 1.4–1.7×. The software path (export, compiler, engine) is ready for it.

## 6. Open questions

- G0b: prefill on the multi-row GEMV; the attention VE work at long context (§3.6).
- Two sequences with very different lengths: one `valid` (the longer) wastes the
  shorter row's attention; per-row lengths need two dynamic dimensions.
- How llama.cpp / vLLM present two slots (after G1).
