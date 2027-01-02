# Greedy decoding on the device: argmax in lm_head's epilogue

Status: design, 2027-01-03. Item 5 of [`future_work.md`](future_work.md) §5. The
hardware part, REDUCE ARGMAX, is in the D1 overlay
([`ddr_addressing_d0.md`](ddr_addressing_d0.md) §8.2).

## 1. What it is for

Each decode step of greedy decoding needs one number: the index of the largest
logit. Today the device stores the whole logits row in DDR. The host then reads
it back through a non-cached mapping and scans it. Measured on the board on
2027-01-03 (the host's loop in `sa-llm-run`, D1 overlay, per decode step):

| Model (vocab) | module call | read-back | argmax | the two, share of the step |
|---|---:|---:|---:|---:|
| SmolLM2 (49152) | 28.1 ms | 1.04 ms | 0.30 ms | 4.6% |
| Gemma-3-270M (262144) | 37.3 | 5.73 | 1.62 | 16.5% |
| Qwen3-0.6B (151936) | 80.5 | 3.29 | 0.94 | 5.0% |
| Llama-3.2-1B (128256) | 120.1 | 2.74 | 0.78 | 2.8% |
| Qwen3-1.7B (151936) | 169.1 | 3.27 | 0.94 | 2.4% |
| Granite MoE (49155) | 56.6 | 1.03 | 0.30 | 2.3% |

The read-back runs at about 0.18 GB/s and is three quarters of the cost.

- **In serving** the row also crosses the network: `sa-llm-server` sends 593 KiB
  per token to the llama.cpp or vLLM client, which then applies its own sampler.
- **Plan B** (the core's loop) already avoids the host, with a second module,
  `sa_argmax.blockmax` (`compiler/frontend/argmax_module.py`). It is a block max
  over the stored row, and the core then scans the block maxima and the winning
  block with uncached loads.

**The co-design question.** The logits are born in lm_head's epilogue, in the
unit's local memory, one word of D values per strip. An index-carrying max there
reduces the row before it reaches DDR. The host then needs only a few hundred
bytes, and the REDUCE ARGMAX of D1 finds its use.

## 2. What the pieces do today

- **lm_head.** It is one dispatch, e.g. Qwen3's
  `matvec_like_9496x16x2048_i8xi8xi32`:
  - the int8 GEMV over the packed table, 9496 strips of 16 columns;
  - then a `linalg.generic` epilogue that computes
    `f32 = sitofp(acc) · col_scale · (x_scale · c)`;
  - then a store of `tensor<9496x16xf32>`.
  - On the board it takes 2.67M cycles (26.7 ms, 16% of the 1.7B step): it streams
    297 MiB of weights.
- **Generic reductions** (`SahlLowerGeneric.cpp`). A reduction `linalg.generic`
  lowers to one VE command with `REDUCE` set, one result word per row
  (`rowlen`). Only single-result fp32 sums and maxima are taken. A second result
  fails with "multi-result reduction", and a compare and select combiner fails
  with "reduction combiner".
- **REDUCE ARGMAX** (`sa_vefp` `ARGMAX = 1`, CAPS bit 31; `llm/sa_funcsim.py`
  `RED_ARGMAX`).
  - It is the MAX reduction carrying a 20-bit element number, `(g mod ROWLEN)·D + l`.
  - The row's output word has the maximum in lane 0, the same bits as MAX. Lanes
    1.. hold the number of the first occurrence.
  - The order is numpy's argmax: a NaN is above every number, and ties (±0, two
    NaNs) go to the lower number.
  - One command takes several rows. A row is at most 2^16 groups, and in practice
    it is bounded by the local memory holding it.
- **The engine.** `sa_llm_eval_ex(..., want_logits, ...)` always transfers
  output 0 (the logits) with `iree_hal_device_transfer_d2h` into `e->scratch`.
  `sa-llm-run`, llama.cpp and vLLM pick the token from that.

## 3. Design

### 3.1 The module's interface: block maxima next to the logits

The decode functions (`main`, `decodeS`, the slot variants) gain a **second
output**: for each block of B logits, the maximum and the index of its first
occurrence within the block:

```
logits : f32[V]                  (unchanged, output 0)
bmax   : f32[NB], bidx : i32[NB]  (NB = ceil(V / B); the last block padded with -inf)
```

- **The host's combine.** The host takes the first block holding the largest
  maximum, with numpy's order, then `token = b·B + bidx[b]`. This equals
  `argmax(logits)`: blocks are in order and each block's index is its first
  occurrence. It reads NB · 8 bytes: 9.5 KB at B = 128 for Qwen3, 2.4 KB at
  B = 512.
- **Why both outputs.**
  - The logits stay. So sampling, logprobs and teacher forcing keep working, and a
    greedy caller simply does not read them. The module is still one function, and
    the ABI only grows.
  - Storing the row costs the device a ST of 593 KiB at the ports' rate: about
    0.3 ms against the host's 4.2 ms. A later variant can drop it (§3.5).
- **Why blocks rather than one index.**
  - The vocabulary does not fit one row: Qwen3's 593 KiB is more than the ACC.
  - lm_head's epilogue already runs in chunks.
  - Per-block results need no combine across chunks on the device, and no
    dynamic gather of the winner's index.
  - The host's or the core's combine over NB pairs costs microseconds.
- **B.** A multiple of D that divides the epilogue's chunk, chosen by the export
  per model. Qwen3's vocabulary has only 2^7 as its power of two, so blocks cannot
  all be full. The last block is padded with -inf, masked by REDUCE's VALID
  field: Granite's 49155 is not even a multiple of 16.

### 3.2 The export

`hf_generic.py` adds the two outputs to the decode functions behind a flag
(`--argmax-blocks B`; `SA_ARGMAX=1` in `compile_sa.sh` / `test_hf_generic.py`):

```python
pad = (-V) % B
x = torch.nn.functional.pad(logits, (0, pad), value=-inf).view(-1, B)
bmax, bidx = x.max(dim=-1)                 # torch.max: the first occurrence
return logits, bmax, bidx.to(torch.int32)
```

- **Where.** The prefill functions do not get it: their last logits come from
  `prefill`, and the engine's first token is picked there. This is one read-back
  per prompt.
- **Which overlays.** The flag is off by default until the engine uses the output.
  An overlay without ARGMAX (v3.1's) keeps the current module.

### 3.3 The compiler

**C1: a two-result argmax reduction.**
- The pattern: `linalg.generic` with a `linalg.index` of the reduced dimension and
  results `(f32, i32)`. The body is the compare and select that
  torch-mlir emits for `aten.max.dim`, or the `arith.maximumf` plus select form.
- The lowering: one VE command with `REDUCE = 3`, `ROWLEN = B / D` and VALID for
  the last block. Its row words then go through two copies: lane 0 into `bmax`,
  lane 1 into `bidx`.
- The copies are a VE copy with a lane stride, or the store of a `[NB, 2]` view.
  This is to be settled against the store paths in `SahlToSahw.cpp`.
- **The target attribute.** `argmax` (`--iree-sa-argmax`, default off). When it is
  set, the executable's descriptor header requires CAPS bit 31, the loader checks
  it (`CAPS_CHECKED`), and the manifest records it. Without it, the pattern is not
  taken. Compile fails rather than placing the dispatch on the host.
- **Bit-exactness.**
  - The functional simulator already implements REDUCE 3 with numpy's argmax.
  - torch's `max(dim)` picks the first occurrence.
  - A NaN logit is where the two may differ. torch-mlir's body can keep the old
    index while `maximumf` takes the NaN, and the hardware points at the NaN. The
    lit test pins the body, and the doc records the case.

**C2: fused into lm_head.**
- **Whether IREE fuses it.** Dispatch formation may already put the block
  reduction in lm_head's dispatch: it is a consumer of the epilogue's elementwise
  result, over the same `[NB·B/D, D]` rows. If it does not, a region former in the
  style of `FormFfnRegions.cpp` puts them together. The design does not depend on
  which.
- **Inside the dispatch.** The epilogue's f32 words of a chunk are in local memory
  before their ST. So the REDUCE reads them there: rows of B/D groups, NB_chunk
  result words. There is no second pass over DDR. The chunk size must be a
  multiple of B: the tiler (`SahlTile.cpp`) gets that constraint when the
  dispatch has the reduction.
- **The cost.** One VE pass over the row, about 9.5k group cycles at Qwen3's
  9496 strips (0.1 ms at 100 MHz), partly hidden behind the weight stream.

**C1 alone** gives a separate dispatch that reads the row back from DDR: 593 KiB of
LD, an estimated 0.4–0.5 ms. It is the first stage because it is testable on its own
(§4). C2 is the target.

### 3.4 The runtime and the frameworks

- **The engine.**
  - `sa_llm_eval_ex` gets a variant for the token only, `sa_llm_eval_greedy`, which
    returns the token.
  - When the module's decode function has the block outputs, the variant
    transfers outputs 1 and 2 only, then does the combine of §3.1. The logits are
    not read.
  - The public `sa_llm_eval` is unchanged.
- **`sa-llm-run`** uses the variant in its greedy loop when `--logits_out` is not
  given. `board_llm.py` still gets its bit-exactness check: the token streams
  must equal the reference's, and the logits go to `--logits_out` as today.
- **Remote protocol.** An EVAL flag asks for the token instead of the row, with a
  version bump and a fallback as in protocol 2. The server sends 4 bytes instead
  of 593 KiB.
- **llama.cpp.** Its sampler chain is configurable. When the chain is greedy
  only, with no logprobs, no grammar and no logit bias, the patch asks for the
  token and returns a one-hot logits row. Otherwise it reads the logits as
  today. To be decided with the patch's structure (§7 of
  `integrations/llama_vllm_framework_integration.en.md`).
- **vLLM.** `temperature == 0`, no logprobs, no structured output: the same
  token-only path in the model runner.

### 3.5 Later

- **Plan B.** The core's loop takes the module's block outputs instead of the
  `sa_argmax` module's list. It scans NB pairs (about 1.2k uncached loads at
  B = 128 for Qwen3) instead of V / 128 maxima plus 128 logits.
- **A token-only decode function** without the logits' ST: about 0.3 ms less on
  the device. It would be a second export and doubles lm_head's executables.
- **Top-k sampling on the device.** Block maxima are the first step of a Top-k:
  the k best blocks contain the k best logits. It is a separate design.

## 4. Stages

| Stage | Work | Check |
|---|---|---|
| A0 | the measurement of §1 | done 2027-01-03 (`132c786`) |
| A1 | export: `SA_ARGMAX_BLOCKS=B`, the two outputs on the decode functions (done 2027-01-03, §6) | the torch reference: combine equals `argmax(logits)` on the test prompts, and on rows with ties and padded blocks |
| A2 | compiler C1 (done 2027-01-03, §7): the two-result argmax reduction, target attribute `argmax`, CAPS bit 31 in the header and the loader | lit; golden unchanged with the flag off; `dispatch_check.py` on the new dispatch against the simulator; a module with the flag on the sim, logits byte-equal with the flag off |
| A3 | compiler C2 (done 2027-01-03, §8): the reduction in lm_head's dispatch (fusion or a region former), the chunk constraint | lit; `dispatch_check.py`; device cycles of lm_head with and without it (sim trace, then the board) |
| A4 | engine `sa_llm_eval_greedy`, `sa-llm-run`'s greedy loop | E tests on the sim; board: tokens equal to the logits path for the six bundles of §1, the step time with the read-back gone |
| A5 | remote protocol flag, llama.cpp greedy path, vLLM greedy path | R / L / V tests on the board |
| A6 | plan B on the block outputs | `board_rvsched.py` |

**The expected gain**, from §1, with the device adding about 0.1 ms:
- Gemma 44.7 → 37.4 ms per step (1.19×);
- Qwen3-0.6B 84.7 → 80.6 (1.05×);
- SmolLM2 29.4 → 28.2 (1.04×);
- 1.02–1.03× for Llama, Qwen3-1.7B and Granite.
- In serving, add the network's 593 KiB per token.

## 5. Open points

- ~~**The copies.**~~ Answered in A2 (§7): the maximum is stored from the REDUCE's
  words as a broadcast buffer (lane 0); the index is one SWAPNEG copy.
- ~~**Dispatch formation.**~~ Answered in A1 (§6): IREE does not keep lm_head
  whole. A3 needs the region former.
- **The index type.** The hardware number is a 20-bit integer in a 32-bit lane.
  `bidx` is `i32`, so the lane's bits are stored as they are, and the export
  casts torch's `int64` indices.

## 6. A1: the export (2027-01-03)

**The export.**
- `SA_ARGMAX_BLOCKS=B` (a multiple of 16; 0, the default, off) in `hf_generic.py`.
- `main` and `decodeS` return `(logits, bmax, bidx)`, computed by
  `argmax_blocks()`. The engine reads output 0 as before.
- `argmax_combine()` is the host's combine. `compiler/tests/test_argmax_blocks.py`
  checks it equal to `argmax` in 144 cases. These are vocabularies 16 to 262144
  (49155 with a padded block), B of 16, 128 and 512, ties across and inside blocks,
  ±0, and values near -FLT_MAX.

**What IREE makes of it.** A 2-layer SmolLM2 at B = 128
(`build/argmax/smollm2_l2`):
- **The split.** Dispatch formation splits lm_head:
  - `matvec_like_3072x16x576_i8xi8xi32` now stores the int32 accumulators;
  - a new `reduction_384x128_f32xf32xi64` does the dequantizing epilogue (the
    logits, stored) and the argmax (`maximumf`, `cmpf ogt`, `select` of
    `linalg.index`, i64 indices truncated to i32).
  - The block shape (384 × 128) is propagated up into the epilogue.
- **On the sim**, the new dispatch runs on the host (VMVX fallback), one per step,
  with the tokens as before. The sa backend has no two-result reduction yet (A2).
- **The consequence for A3.** Without a region former, the fused form would cost
  lm_head a ST of the int32 row and an LD of it and the column scales again:
  about 1.2 MB of extra traffic for Qwen3, still cheaper than the host's read-back
  but far from the target. So A3 keeps the GEMV, the epilogue and the reduction in
  one dispatch (a former in the style of `FormFfnRegions.cpp`), and the reduction
  reads the epilogue's words in local memory.
- **The body** is torch-mlir's `aten.max.dim`: `maximumf` for the value, `cmpf ogt`
  for the index. A NaN makes the value NaN while the index stays at the last
  larger number. The hardware's index points at the NaN (§3.3). A2's lowering
  takes this body.

## 7. A2: the two-result reduction (2027-01-03)

**The lowering** (`Lowerer::argmaxReduction`, `SahlLowerGeneric.cpp`).
- **The pattern** (`isArgmaxGeneric`): one f32 input `[R, B]`, results f32 `[R]`
  and i64 `[R]`, the inner loop reduced, the body `maximumf(x, m)`, `cmpf ogt x, m`,
  `select(index_cast(linalg.index 1), i)`. The maximum's init must be a fill of
  -inf; the index's fill emits nothing (the REDUCE writes every index).
- **The commands**, all on the VE:
  1. `REDUCE 3`, `ROWLEN = B / D`, over the `R·B` values into R words (T). Lane 0
     holds the row's maximum, lanes 1.. its index as an integer.
  2. T is the maximum's result in the broadcast layout: its store transposes the
     words and takes lane 0, as for every reduction.
  3. The index: T read as int32 (exact, where an f32 read would flush the integer
     bits as denormals), SWAPNEG with A = -1 (lane 0 = -(-x1) = x1), written as
     int32: again a broadcast-layout buffer, whose pack transposes int32 words
     (`packBcast` keeps the type of int32 words).
  4. The i64 -> i32 `trunci` consumer reads those int32 words, as it does an
     accumulator's.
- **The target attribute** `argmax` (`--iree-sa-argmax`; the pass option
  `argmax=1` for `iree-opt`): without it the pattern fails the compile, with the
  message naming the flag. The executable then requires CAPS bit 31; the loader's
  check covers it (mask `0xB3E00000`) and names `SA_ARGMAX_BLOCKS` in the error.
- **How a build gets the flag.** The export writes `--iree-sa-argmax` into
  `compile_flags.txt` when `SA_ARGMAX_BLOCKS` is set, so `compile_sa.sh` needs no
  change, and an export without the outputs never needs the CAPS bit.
- **The oracle** (`compiler/tests/oracle.py`) evaluates the two-result body in
  its own order, element by element (index where `x > m`, the maximum by
  `maximumf`).

**Checks.**
- lit: `sahl_argmax.mlir` (the commands, and the compile error without the
  attribute); 46/46. Golden unchanged (the flag is off in the corpus).
- `dispatch_check.py` on `build/argmax/smollm2_l2`: lm_head's GEMV and the new
  `reduction_384x128_f32xf32xi64` equal the oracle byte for byte.
- The 2-layer SmolLM2 on the sim without the host fallback: 9/9 tokens equal to
  the torch model, the prefill bit-exact with decode only (5/5 rows), "0 dispatches
  on the host". The engine still reads output 0 only; the block outputs' end-to-end
  check is A4's.

## 8. A3: the argmax in lm_head's dispatch (2027-01-03)

**The region** (`FormArgmaxRegions.cpp`, preprocessing, with `--iree-sa-argmax`;
`--iree-sa-argmax-fuse=false` keeps A2's separate dispatch, for comparison).
- From the two-result reduction back through element-wise generics and reshapes
  to lm_head's int8 contraction of a vector, plus the indices' i32 cast: one
  `flow.dispatch.region`.
- **The layout.** torch's logits are 1-D, so the chain is
  `acc [N/D, D] -> collapse [N] -> generics over [N] -> expand [NB, B]`. Inside a
  region formed here, no reshape propagation moves the collapse past the
  epilogue, as dispatch creation does for an unfused lm_head. The former gives
  each generic a copy over `[N/D, D]` (its `[N]` inputs expanded, scalars as
  they are). The epilogue then reads the accumulator, the form of the backend's
  linear kernel; the logits' reshape for the result moves after the region.

**The kernel** (`matchArgmax` in `SahlKernels.cpp`, `expandLinear`).
- The linear kernel takes the epilogue's result seen flat: its store and the
  reduction through an expand, the fills, the cast and the two stores.
- **Chunks** hold whole blocks, and their block count nb divides D or is a
  multiple of it (`linearSchedule`). Qwen3's nt = 9496 = 8 x 1187 leaves nc = 8:
  one block of 128 per chunk, 1187 chunks.
- **Per chunk:** REDUCE ARGMAX on the epilogue's words, in local memory, into a
  group buffer of its own ACC bank.
- **The stores.** A DMA moves 8-byte granules; one block's maximum is 4 bytes.
  So the REDUCE words are collected per group of D blocks and stored as two
  64-byte words:
  1. TRANSPOSE: word 0 holds the maxima, word 1 the indices (the REDUCE's raw
     lanes, so the indices need no conversion).
  2. With fewer than D blocks a chunk, a group spans both banks. Each bank's
     buffer is zeroed once; the other bank's slots in it stay zero (a group has
     an even number of chunks). The two transposed words are then added as
     int32, which is exact with one side zero.
- **The schedule.** The scheduler dispatches in program order, and a command
  waits for in-flight commands on a common bank. The first version lost the
  overlap: the REDUCE waited for the logits' ST, and the next chunk's GEMV
  waited behind it (SmolLM2: 5.69 ms against 5.05). So:
  - each chunk's epilogue is followed by the next chunk's GEMV, before the
    chunk's ST and REDUCE (software pipelining);
  - the REDUCE reads and writes its own bank;
  - a bank's transpose follows its last chunk of the group;
  - the cross-bank add and the group's two stores come before the next chunk's
    epilogue, which waits for that chunk's GEMV anyway.
- **The loop.** No LOOP_END with the argmax: its stores have a third DMA stride
  (LOOP_END has two), so the chunks are written out. Qwen3's lm_head is 8694
  descriptors (557 KB). Each chunk's epilogue is in a scope (its temporaries
  released).
- **Sahl-level markers** (`sa.argmax.zero`, `.max_only`, `.transpose`,
  `.merge`, `.group`) carry the commands to `sahl-to-sahw`.

**Checks.**
- lit: `sa_form_argmax_regions.mlir` (the region, the 2-D epilogue); 47/47.
  Golden unchanged.
- `dispatch_check.py`: the fused lm_head equal to the oracle byte for byte (the
  logits, the maxima, the indices), SmolLM2 (192 chunks, nb = 2) and Qwen3
  (1187 chunks, nb = 1).
- 2-layer SmolLM2 and Qwen3-0.6B on the sim: 9/9 tokens, prefill bit-exact with
  decode only, no dispatch on the host.

**Cycles** (`perf_model.py`'s rules on sim traces, lm_head only, one call):

| | no argmax | A2: separate dispatch | A3: fused |
|---|---:|---:|---:|
| SmolLM2 (`smollm2_lc2048_cal`) | 5.05 ms | 4.74 + 1.14 ms | 5.06 ms |
| Qwen3-0.6B (`qwen3g_cal`) | 27.03 ms | | 26.85 ms |

The argmax costs the device next to nothing: its VE work (Qwen3: 345k busy cycles
against 141k) hides behind the weight stream. Qwen3 gains a little from the
pipelined GEMV issue.

**Not covered.** A vocabulary that is not a multiple of B (Granite's 49155: the
export pads the last block with a `tensor.pad`) is not matched by the former. It
would stay A2's separate dispatch, whose lowering does not take the pad yet.
