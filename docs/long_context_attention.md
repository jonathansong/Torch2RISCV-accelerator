# Decode attention at long context: analysis and a proposal

Status: analysis (2026-12-29), [`future_work.md`](future_work.md) §5 item 2. The
proposal (§6, no RTL change) is implemented and on by default since 2026-12-30
(§6.1): for one sequence, and for two slots with `decodeS`'s length per row
([`two_sequence_serving_design.md`](two_sequence_serving_design.md) P2).

## 1. The question

v3.1 made decode 1.36–1.81× faster than v3.0 at short context, but the gain
shrinks as the context grows ([`results_v3.1.md`](results_v3.1.md) §5). At
T = 2048, decode is only 1.14× v3.0 for SmolLM2, 1.23× for Qwen3 and 1.47× for
Llama. The weights now stream at 128 B / cycle through the read bridge; the
attention over the KV cache does not. This note asks:

- where a decode step's time goes as T grows;
- what would change it;
- what is worth building.

## 2. Method

`compiler/tests/attn_longctx.py`:
- `capture` runs the fused decode attention dispatch of each v3.1 compile
  (`build/release_v3.1/compile/<m>c`, the bundles of record) on the functional
  simulator at T = 64 to 2048, through `dispatch_check.py`, so every run is also
  checked against the oracle, and keeps the executed commands.
- `report` times each list with `perf_model.run_list`, using the stage 4
  calibration (`build/perfmodel/qwen3g_cal.json`, 128 B / cycle GEMV). It then
  edits the commands for each what-if.

Only the decode attention dispatch depends on T: the cache write and every other
dispatch of a step do not. Its cycles × layers is therefore the slope of the
board's step time over T. The step times in the tables below are the board's
`longctx --sweep` fit, less the modelled saving × layers.

## 3. The model against the board

Extra cycles per token of context, per layer, at 100 MHz:

| | SmolLM2 | Qwen3 | Llama |
|---|---:|---:|---:|
| Hq / Hk / head_dim (G) | 9 / 3 / 64 (3) | 16 / 8 / 128 (2) | 32 / 8 / 64 (4) |
| Board (`longctx --sweep`, T 64 → 2048) | 88 | 285 | 271 |
| Model | 87 | 224 | 256 |

The model matches SmolLM2 and Llama within 6%. It is 22% below the board for
Qwen3, so Qwen3's what-ifs are estimates of the modelled part only.

## 4. Where the time goes

In every model the VE is busy for 73–81% of the dispatch at T = 2048, while LD
and EX are each busy for 15–38%. The dispatch is bound by the VE.

The T loop runs per KV head, in blocks of Tb keys (SmolLM2 and Llama 128,
Qwen3 64). Each block runs:

| Command | Work | SmolLM2 cycles |
|---|---|---:|
| LD | the K block (Tb × head_dim bytes) into SPAD_A, at 16 B / cycle | 577 |
| VE transpose | into the array's B form, in SPAD_B | 668 |
| EX | q · Kᵀ for the head's G query rows, one A tile | 752 |
| G × VE int | each row's block of scores copied out of the EX's D-row result | 3 × 229 |

After the loop, each query row runs the softmax over its whole length T: the
masked max, exp, p as int8, Σp. Then p · V runs on the GEMV unit, reading the
V cache, which is already packed for it, at 128 B / cycle.

Cost per token of context, by command class (cycles, not overlapped):

| | SmolLM2 | Qwen3 | Llama |
|---|---:|---:|---:|
| LD (K) | 13.5 | 72.1 | 36.1 |
| VE transpose (K) | 15.7 | 83.5 | 41.7 |
| EX (q · Kᵀ) | 17.6 | 79.0 | 47.0 |
| VE int (score copies) | 16.1 | 43.0 | 57.3 |
| VE fp function (exp) | 16.9 | 30.1 | 60.2 |
| VE fp reduce (max, Σp) | 10.3 | 18.3 | 36.6 |
| VE fp (scales, int8 p) | 4.5 | 7.2 | 10.7 |
| GEMV (p · V) | 4.5 | 16.0 | 16.0 |

The K path is everything above exp: LD, transpose, EX and the copies. It is
two thirds or more of each model's cost. It reads the K cache at 16 B / cycle
and spends VE time to reshape it, while the V half of attention streams at
128 B / cycle with no reshaping.

## 5. What-ifs

Decode ms per step (the board's, less the modelled saving), and the factor
against v3.1 at T = 2048:

| What-if | SmolLM2 T 1024 / 2048 | Qwen3 T 1024 / 2048 | Llama T 1024 / 2048 |
|---|---:|---:|---:|
| v3.1 (board) | 53.6 / 80.7 | 157.5 / 239.4 | 162.1 / 206.4 |
| K cache in the B form (no transpose) | 49.1 / 71.4 (1.13×) | 148.6 / 221.9 (1.08×) | 155.7 / 193.2 (1.07×) |
| EX writes the scores in place (no copies) | 48.6 / 70.8 (1.14×) | 155.9 / 237.8 (1.01×) | 152.7 / 187.6 (1.10×) |
| both | 47.1 / 68.5 (1.18×) | 136.3 / 197.3 (1.21×) | 150.7 / 184.7 (1.12×) |
| exp at 8 cycles a group (SFU) | 49.7 / 72.9 (1.11×) | 151.0 / 226.5 (1.06×) | 154.6 / 191.7 (1.08×) |
| H2, out-of-order issue | 51.8 / 77.3 (1.04×) | 155.7 / 236.2 (1.01×) | 162.0 / 206.3 (1.00×) |
| **q · Kᵀ on the GEMV unit** | **40.9 / 54.8 (1.47×)** | **119.8 / 162.2 (1.48×)** | **141.7 / 165.0 (1.25×)** |
| q · Kᵀ on the GEMV + exp at 8 cycles | 37.0 / 47.0 (1.72×) | 113.3 / 149.3 (1.60×) | 134.2 / 150.3 (1.37×) |

At T = 256 the GEMV form saves 2.7 / 8.0 / 4.7 ms per step. It costs nothing at
short context.

- **Scheduling (§1.4).** Out-of-order issue gives at most 4% here. A
  compile-time scheduler is not the lever for attention.
- **Removing either half of the K path's reshaping** gives 1.07–1.14×. Both
  together give 1.12–1.21×. What is left is then the in-order LD → EX chain of
  each block.
- **Moving q · Kᵀ onto the GEMV unit** halves the per-token cost or better:
  SmolLM2 87 → 44 cycles, Qwen3 224 → 86, Llama 256 → 128. The step at 2048 is
  1.25–1.48× faster.

## 6. Proposal: q · Kᵀ on the GEMV unit, with a packed K cache

v3.1 already computes p · V as a GEMV: p is the x vector, and the V cache is
stored packed as the unit's weights. The scores are the same kind of product.
For one query row q, sᵗ = Σ_d K[t, d] · q[d] is a GEMV whose weight rows are
the K rows. The output columns are keys, and the reduction runs over head_dim.

**The layout.** The unit takes weights in strips: each 16-byte beat holds one
k-row of 16 output columns. For the scores, that is 16 consecutive keys at one
d. The K cache would be stored per KV head as `[T / 16][head_dim][16]` int8.

That layout is also the word layout of SPAD_B. A packed group is exactly the
B tile of q · Kᵀ (k = head_dim, n = 16 keys), so the prefill chunk kernel could
load K blocks straight into SPAD_B and drop its per-block transpose as well.

**What it removes**, per KV head and block:
- LD, transpose, EX and the G copies become ⌈G / MR⌉ GEMV commands of up to 8
  strips each (128 keys, k = head_dim ≤ 4095), with MR = 2:
  - SmolLM2 (G 3): two passes, one with MR = 2 and one with MR = 1;
  - Qwen3 (G 2): one pass;
  - Llama (G 4): two passes.
- K is read at 128 B / cycle instead of 16 B / cycle.
- Strip s of row r lands at ACC word C + r · P + s (cstep 1, row pitch P). Each
  query row's scores are therefore contiguous over T: the copies disappear, and
  the softmax pieces read them as they do now.

**What it costs.**
- The new K row must go into the packed layout each step. The ST's write
  strobes are 8 bytes wide, so a single byte cannot be written. Without an RTL
  change, the write is a read-modify-write per KV head: LD the current group's
  `[head_dim][16]` block, one VE to insert the column, ST the block back.
  Modelled at 1.8k (SmolLM2), 7.7k (Qwen3) and 4.9k (Llama) cycles per layer and
  step; the table above includes it. It breaks even below T = 64.
- Byte strobes in `sa_st` (rows shorter than 8 bytes) would make it one ST per
  KV head, as the V row's write is now. This is optional.

**Numerics.** The scores are int32 dot products of the same int8 values. They
are exact in any order, so the build stays bit-exact with v3.1. The board's
existing checks then apply unchanged: logits against the sim, and prefill
against decode-only rows.

**Work** (frontend, compiler; no overlay):
1. `hf_generic`: export the K cache global packed. The K row's write goes into
   the packed layout, as the V cache's does since C6.5 step c.
2. The k path's cache write: the scatter into the packed layout (the
   read-modify-write above). Golden and `dispatch_check` on the scatter.
3. `AttnLayerPlan` / `expandAttnLayer`: the T loop as `sahl.gemv` over K strips
   (MR rows, row pitch), with scores straight into each row's buffer. The tiled
   and untiled forms become one form.
4. The chunk kernel (`expandAttnChunkBlocked`): K blocks LD'd into SPAD_B as
   they are, without the transpose. Prefill is modelled separately.
5. Verification as for the fusions:
   - `dispatch_check` at T = 16 to 2048, `--dirty`, `--pos 0`;
   - logits end to end on the sim, bit-identical to v3.1's;
   - golden re-recorded for the attention cases;
   - the board's `longctx --sweep`.

### 6.1 Implementation (2026-12-29)

At the export, `SA_K_PACKED`: `auto` (the default since 2026-12-30) packs the K
cache where it can and pays: one sequence (or up to 4 slots with a `valid` per
`decodeS` row, below), `max_len` a multiple of 16, the V cache
packed, and a target with the GEMV unit at D = 16 (`SA_D=16`, `SA_GEMV_PORTS` > 0,
read from the environment as `compile_sa.sh` does; at D = 8 the packed attention
would run on the host). `0` turns it off, `1` forces it. Bit-exact: on the sim,
the logits of the 2-layer SmolLM2, Gemma, Qwen3 and Llama builds are
byte-identical with and without it (decode, prefill chunks of 16, teacher-forced),
every dispatch on the accelerator. `dispatch_check` passes every dispatch at
T = 16 to 2048, `--dirty`, `--pos 0`.

**The cache write differs from the proposal.** There is no read-modify-write of one
group. The rows are still written into `kc` as before. Then whole groups are
rebuilt from `kc`'s 16 rows and written into the layer's `kp<l>`
`[Hk][⌈max_len / 128⌉ · 8 + 2][head_dim][16]`. A decode step rebuilds the last group
of the attention length T, a prefill chunk (at most 16 rows) the last two. Only
whole 16-byte words are written, so no byte strobes and no RTL change.

The write is an `index_copy_` into the layer's own buffer, viewed as rows of
head_dim · 16 bytes: rows h · G₂ + T / 16 − n + 1, as the packed V cache's. IREE
fuses the transpose into the scatter, one dispatch. The first version assigned a
slice of one `kp` buffer for all layers. IREE then copied the layer's whole kp
(2.1 MB for Qwen3) out and back around each store, as it did for V before
(`iree_compiler_plan.md` §8.22). That is 120 MB a step: on the board the first
bundle ran 146 ms a step slower than v3.1 at every T, while its slope was a third
of v3.1's. The 2-layer stream IR showed the copies (4 `stream.cmd.copy` in `main`,
0 after the fix).

A prefill chunk's rows reach the cache one at a time (`_attention_rows`), and the
chunk's attention reads the cache the last row's update returns. So only the last
row rebuilds groups, the chunk's two; the other rows rebuild none. The first
version let each row rebuild "its" group, one: eagerly the row's own (from its
position), but in the export the chunk's T / 16 for every row. A chunk starting
inside a group, after decode steps or a truncation, then left the group before
T / 16 stale. The engine tests found it (E's "cancelled between chunks", L5 and
L7 on the board, 2026-12-30). Neither the end-to-end runs nor `dispatch_check`
could: their chunks start at multiples of 16, or rewrite rows with the same values
when they overlap, and the oracle checks each dispatch, not which groups the
graph rebuilds. With several KV heads the two groups are two scatters, each a
decode step's form; with one head, one scatter of both.

The group offset comes from T, not the position: `T / 16`. That avoids a division
on the device. It is exact because the runtime pads T to a multiple of 16
(`sa_llm_attention_len`, pad = D). `kp`'s group g + 1 holds keys 16g to 16g + 15.
Group 0 is a dummy: a chunk at position 0 rebuilds it from 16 dummy rows in front of
`kc`. The spare groups at the end cover the GEMV's last pass of 8 strips.

Limits: `max_len` a multiple of 16, prefill chunks of at most 16 rows (the export
fails otherwise: `SA_K_PACKED=0`). A chunk of 2 to 15 rows puts its attention on
the host (seen with `--prefill 2`; the release exports use 16). Several slots
(`--slots 2`): each row of `decodeS` needs its own group, at its own T / 16, and
the device has no division (LDPARAM is `mem32 × mul + add`). Since 2026-12-30
`decodeS` takes a `valid` per row, so each row's T is a dimension of its own and
the group offset is formed as for one sequence; `kp<l>_s` per slot
([`two_sequence_serving_design.md`](two_sequence_serving_design.md) §3, §8.2).
With `SA_ROW_VALID=0` (one `valid` for all rows) the export keeps the unpacked K.
The runtime pads T to a multiple of 16: the export writes `attn_pad.txt`,
and `test_hf_generic.py` sets `--pad` to the least common multiple of D and 16.

One KV head (Gemma-3-270M): IREE drops the unit head dimension, so the
contraction has 4 loops, q [G, hd] · K [?, hd, 16]; the matcher takes that form as
H = 1. A decode step there also rebuilds two groups: with one index alone, IREE
made a dispatch of its own storing the i64 to DDR, instead of the index generic
fused with the scatter. The two groups' transpose is a batch, [2, 16, 256] →
[2, 256, 16], one TRANSPOSE a group.

**The compiler** (`sa` plugin):
- `linOf` reads through `min(x, c)` of a dynamic length that cannot reach c at
  `max_dynamic`, the bound IREE clamps the group offset to. `ddrOf` takes a
  subview offset of T / 2ᵏ when the stride makes it exact.
- A binding at one push constant's offset, viewed at another's, gets a tagged BASE
  with the second as a PARAM added to each DMA. This is `applyExpertBases`'
  mechanism without the id: no FENCE, no scratch.
- An int8 [D, C] → [C, D] generic (or [D, C₁, C₂] → [C₁, C₂, D]) is lowered to
  TRANSPOSE. Any other permuted result now fails. Before, `Lowerer::generic`
  ignored the result's map and lowered a permutation as a copy.
- sa-to-sahl rewrites a scatter whose row indices a generic without inputs
  computes as r · stride + x, x from push constants, into one store to a strided
  subview at x: the group write is LD, TRANSPOSE and one ST of Hk rows,
  G₂ · head_dim · 16 bytes apart.
- `matchAttnLayer` anchors on the packed contraction: q (h, g, k) · K (h, t, k, c)
  → (h, g, t, c). `expandAttnLayer`'s packed form works per KV head:
  - a LOOP_END of ⌈T / 128⌉ passes, the count from a push constant;
  - each pass ⌈G / MR⌉ GEMV commands of 8 strips over the int8 q rows (MR = 2
    with the row pitch);
  - each GEMV's DDR address and ACC address advance by the loop's strides (the
    new `sa.advance_acc`, `DYN_DMA_LADDR`);
  - the rows' int32 scores land contiguous in ACC, by the head's parity; then the
    previous head's softmax and p · V run as before.

  There are no T blocks, transposes, EX or copies.
- The chunk kernel (`expandAttnChunkBlocked`) LDs each block's Tb / 16 groups into
  SPAD_B as its K tiles, without the transpose.
- A REDUCE whose destination lies less than LEN words from ACC's end goes through
  a word in ACC bank 0, then a copy (`Lowerer::ve`). The scheduler checks a VE
  output for LEN words, a REDUCE's too, though it writes one word a row
  (`sa_sched.v`). Llama's decode kernel at MR = 1 (G = 4) put the softmax's sum at
  ACC word 3969; at T = 2048 its LEN is 128 words, and the board stopped with
  "VE range error". The 2-layer builds (MR = 2) placed it lower; golden case
  `kp_llama_full` holds the full model's two attention kernels.
- `dispatch_check` takes an ordinal whose bound is 1/16 of another's as T / 16, and
  a 64-bit push constant of a scatter's dispatch as the group index ⌈T / 16⌉ − 1.
  The oracle gained `divui`, `remui` and `shrui`.

**Speed.** `attn_longctx.py packed` times the compiled commands, the 2-layer builds
`build/kp/<m>_l2_t2048` at the board's configuration, against v3.1's traces.
Each layer and step includes the group write's dispatch: 1.1k, 3.1k and 1.9k
cycles.

| 4 GEMV ports (the board) | SmolLM2 | Qwen3 | Llama |
|---|---|---|---|
| attention per layer at T = 2048 | 202k → 116k (1.74×) | 525k → 248k (2.12×) | 595k → 392k (1.52×) |
| per token and layer | 92 → 52 (1.77×) | 240 → 108 (2.21×) | 271 → 177 (1.54×) |
| decode ms per step at T = 64 | 28.2 → 25.5 | 80.8 → 74.0 | 120.5 → 116.8 |
| decode ms per step at T = 2048 | 80.7 → 54.9 (1.47×) | 239.4 → 161.9 (1.48×) | 206.4 → 174.0 (1.19×) |

The whole step is the board's v3.1 sweep less the modelled saving, as in §5. These
are close to the §5 what-if. At 8 ports (the stage 4 calibration's 128 B / cycle)
the step gains are 1.52×, 1.51× and 1.21×.

**On the board** (2026-12-29): the full Qwen3-0.6B, v3.1's export options
(W8A8, KV scales per K channel calibrated on 2048 tokens, prefill chunks of 16),
`SA_D=16 SA_GEMV_PORTS=4`, the overlay of record. Bundles
`build/deploy_hfgen_qwen3c_kp1` (MR = 1, `--iree-sa-riscv`, as v3.1's bundle) and
`_kp2` (MR = 2 with the row pitch). Both: logits bit-exact with the functional
simulator in 17 / 17 steps, the same expected logits as v3.1's bundle. Decode ms
per step from `board_run.py longctx --sweep` (v3.1: `deploy_hfgen_qwen3c_v31`, the
same session):

| T | 64 | 256 | 512 | 1024 | 2048 | ms per token of T |
|---|---|---|---|---|---|---|
| v3.1 | 80.8 | 92.9 | 113.6 | 155.7 | 239.4 | 0.080 |
| packed K, MR = 1 | 74.4 | 79.5 | 86.8 | 102.8 | 133.8 (1.79×) | 0.030 |
| packed K, MR = 2 | 73.7 | 78.5 | 84.8 | 99.3 | 126.9 (1.89×) | 0.027 |

Prefill per chunk of 16: 632 → 1142 ms from T = 64 to 2048, v3.1 622 → 1210. The
board gains more than the model's 1.48×: the per token cost of T falls 2.7×
(the model 2.2× per layer), and v3.1's Qwen3 is 22% above its model (§8), most
likely in the K path the packed layout removes.

**By default, the four models** (2026-12-30): full exports with `SA_K_PACKED`
unset (auto chose packed for each), v3.1's export options, MR = 1 and
`--iree-sa-riscv` as v3.1's bundles; bundles `build/deploy_hfgen_<m>c_kp`, the rest
hard-linked from `_v31`. Each: logits bit-exact with the functional simulator in
17 / 17 steps; the engine, remote and llama.cpp tests (E, R, L) pass. Decode ms per
step (`longctx --sweep`; v3.1 `_v31` the same days):

| T | 64 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|
| SmolLM2-135M, v3.1 | 28.1 | 32.5 | 39.2 | 53.1 | 80.7 |
| SmolLM2-135M, packed K | 26.2 | 29.0 | 32.9 | 41.0 | 57.0 (1.42×) |
| Qwen3-0.6B, v3.1 | 80.8 | 92.9 | 113.6 | 155.7 | 239.4 |
| Qwen3-0.6B, packed K | 74.4 | 79.6 | 86.9 | 102.9 | 133.8 (1.79×) |
| Llama-3.2-1B, v3.1 | 120.5 | 127.7 | 138.6 | 161.4 | 206.4 |
| Llama-3.2-1B, packed K | 118.3 | 123.8 | 131.0 | 146.5 | 176.9 (1.17×) |

Gemma-3-270M (max_len 512; T = 64, 128, 256, 512): v3.1 37.3, 37.6, 39.4, 42.9;
packed 36.8, 37.0, 37.9, 39.4 (1.09× at 512). Prefill per chunk of 16 at the
largest T: SmolLM2 500 → 484 ms, Qwen3 1210 → 1129, Llama 1475 → 1452, Gemma
222.5 → 219.4; at T = 64 within 1% of v3.1. The first default bundles (before the
chunk rebuild fix) had Gemma's prefill 3% slower: each row rebuilt a group.
Llama's first bundle stopped at T = 2048 with the REDUCE range error above.

## 7. After that: the softmax on the VE

With K on the GEMV, the per-token cost left is mostly the per-row softmax. For
SmolLM2 that is exp 16.9, the reductions 10.3 and fp 4.5 cycles out of 44. The
GEMV's share is 11.7. Two levers:

- **A faster exp.** The SFU class costs about 30 cycles a group of 16. At
  8 cycles a group, the step at 2048 gains another 1.10–1.17×. This is a
  hardware change: pipelining the SFU in `sa_vefp` would need an RTL design.
- **Σp on the GEMV.** A row of ones appended to each V group gives Σp in the
  same pass as p · V. That removes one fp reduction per row. The prefill chunk
  kernel already does this with a tile of ones. This is a compiler change only.

The max over T stays: no online softmax, because block-local maxima would
change p's int8 rounding ([`fusion_design.md`](fusion_design.md) §6.4.4).

## 8. Limits of this analysis

- Qwen3's model is 22% below the board. Its absolute saving may be larger or
  smaller than shown; its ratio is the modelled part's.
- The GEMV what-if builds the commands from the p · V commands' fields. It
  models the bank hazards by address ranges and keeps the in-order dispatch.
- The read-modify-write of the K row was an estimate from the LD / ST / VE
  costs. The implementation rebuilds whole groups instead (§6.1), timed from its
  compiled commands. The model of the step is a saving subtracted from a board
  sweep: it saw neither the first version's whole-cache copies nor the part of
  v3.1's cost the model misses (§6.1, on the board).
- Prefill is not modelled here. Its chunk kernel reads and transposes K in
  each of its two passes, so the packed layout should help prefill too.
