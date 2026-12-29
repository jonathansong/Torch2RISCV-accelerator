# Decode attention at long context: analysis and a proposal

Status: analysis (2026-12-29), [`future_work.md`](future_work.md) §5 item 2. Nothing
here is implemented. The proposal at the end needs no RTL change.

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
- The read-modify-write of the K row is an estimate from the LD / ST / VE
  costs. It has not been compiled.
- Prefill is not modelled here. Its chunk kernel reads and transposes K in
  each of its two passes, so the packed layout should help prefill too.
