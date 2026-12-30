# Two sequences in serving: per-row attention lengths, packed K per slot, the frameworks

Status (2026-12-30): P1–P3 done (§8.1–8.3); P4–P6 open. `future_work.md` §5 item 4.

The multi-row GEMV (`multirow_gemv_design.md`) gives `decode2`: one token of
each of two sequences per step, every weight read once for both. On the board it
runs at 1.4–1.7× the tokens per second of one sequence at short context. Today
that gain reaches only `sa-llm-run --slot_tokens` and the engine's
`sa_llm_eval_batch`. llama.cpp and vLLM still serve one sequence: llama.cpp refuses
`n_seq_max` > 1, vLLM's platform forces `max_num_seqs` to 1, and the remote
engine has one session.

Three things stand between `decode2` and a user:
1. **Per-row attention lengths.** `decodeS` takes one `valid[T]`, the longest
   row's. The shorter row's attention runs over the longer row's length.
2. **The packed K cache with two slots.** Without it, two sequences at long
   context are *slower* per token than one sequence with packed K (§2). The
   packed write needs each row's group offset, T / 16. The device has no
   division, and one `valid` gives one T. Item 1 gives each row its own T, and so
   its own group offset, by the same mechanism as one sequence.
3. **The serving path.** The remote protocol, llama.cpp's memory and batch
   handling, and vLLM's worker are all built for one session.

This is a co-design question as much as an engineering one: the per-row length
is the ABI that lets the compiler place each row's cache write without
arithmetic the control path lacks, and it is also what the RISC-V core's
recorded step (plan B) must patch per row instead of per step.

## 1. Where things stand (checked in the code, 2026-12-30)

| Item | Where | Fact |
|---|---|---|
| Export of S slots | `hf_generic.py` `--slots`, `SaCache` | `main_s` / `prefill_s` / `prefill_kv_s` per slot, `decodeS` (`input_ids[1, S]`, row s on slot s). K one buffer `kc`, slot s's layer l at rows `(s L + l) max_len`; V packed, one buffer per layer and slot (`vc{l}`, `vc{l}_s`). |
| `decodeS`'s mask | `sa_attention` | per row from its own position: `arange(T) <= position[m]`. `valid` only gives T, as a dynamic dimension. |
| Packed K | `k_packed_auto` | off when slots > 1 (`long_context_attention.md` §6.1). |
| Engine | `sa_llm.c` `sa_llm_eval_batch` | one `decodeS` call when the n sessions hold every slot; else one `sa_llm_eval` each. T is the longest row's (`last = max n_past`). |
| Session ↔ slot | `sa_llm_session_create` | a session binds a free slot; `BUSY` when none is free. |
| Remote | `sa_llm_remote.c`, `sa_llm_server.c`, `sa_llm_proto.h` | one client, one session; `sa_llm_n_slots` returns 1; `eval_batch` accepts n = 1 only. |
| llama.cpp | `llama.cpp-sa.patch` | `n_seq_max` must be 1; `llama_sa_memory` holds one session, `seq_id > 0` is refused. |
| vLLM | `vllm_sa/platform.py`, `worker.py` | `max_num_seqs` forced to 1; the worker holds one `req_id` and one session. |
| Plan B rows | `riscv_backend_design.md` §7.3 | `decode2`'s lists recorded per bucket of the **longest** row; per-row token, position, argmax on the core. |
| Bundles | `build/deploy_g4_{qwen3,llama}`, `build/deploy_g4pb_*` | two slots, `max_len` 256, unpacked K. |

## 2. What two sequences give at long context (model)

The board numbers give a simple model. One sequence's decode at length T is
`single(T) = single(64) + a(T)`, a(T) the attention's increase over T = 64 (the
packed-K or v3.1 sweep of 2026-12-30). `decode2` at short context is the plan B
table's ARM loop (`riscv_backend_design.md` §7.3: Qwen3 104.3 ms, Llama 139.5 ms
per step). With both rows at T, each row pays its own attention (the K and V
are different, nothing is shared):

    decode2(T) ≈ decode2(short) + 2 a(T);   ms per token = decode2(T) / 2

| | T | one sequence, packed K | `decode2`, unpacked K (today) | `decode2`, packed K |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 64 | 74.4 | 52.2 (1.43×) | 52.2 (1.43×) |
| | 512 | 86.9 | 85.0 (1.02×) | 64.7 (1.34×) |
| | 2048 | 133.8 | 210.8 (**0.63×**) | 111.6 (1.20×) |
| Llama-3.2-1B | 64 | 118.3 | 69.8 (1.70×) | 69.8 (1.70×) |
| | 512 | 131.0 | 87.9 (1.49×) | 82.5 (1.59×) |
| | 2048 | 176.9 | 155.7 (1.14×) | 128.4 (1.38×) |

(ms per token; the ratio is tokens per second against one sequence with packed K,
the default since 2026-12-30.)

- Without packed K, Qwen3's two sequences at T = 2048 give fewer tokens per
  second than one sequence: the attention, which is not shared, is two thirds of
  a v3.1 step there. Packed K for two slots is a precondition of serving two
  sequences at long context, not an extra.
- The gain shrinks with T for every model, because the weights are shared and
  the attention is not. Past some T, batching gives nothing; Qwen3 with packed K
  stays above 1.2× up to 2048.
- **Different lengths.** With one `valid`, a row at 64 next to a row at 2048 pays
  2048. Qwen3: 223.1 ms per step with one length, 163.7 ms with per-row lengths
  (1.36×).

The model ignores the prefill (§6.3) and assumes the rest of `decode2` does not
depend on T. Stage P2's board sweep checks it.

## 3. The export

### 3.1 Per-row attention lengths

`decodeS(input_ids[1, S], position_ids[S], valid_0[T_0], ..., valid_{S-1}[T_{S-1}])`:
one `valid` per row, each a dynamic dimension of its own, bounded by `max_len`.
Row s's attention reads its slot's first T_s rows. The mask stays as it is, from
the row's position. The values of `valid_s` are not read; its shape carries T_s,
exactly as one sequence's `valid` does.

In `hf_generic`:
- `_Step.forward` gets `*valid`; `cache.T` becomes per row: `cache.row_T[m]`, set
  in `_attention_rows`' loop next to `cache.slot = cache.row_slots[m]`;
- `torch.export`'s dynamic shapes: one `Dim` per `valid_s`, each with the
  multiple-of-16 form of the one-sequence export (`16 · Tg_s`);
- `sa_args.txt`: `--row_valid=1` tells the engine the form. Bundles without it
  keep the one-`valid` form (the engine accepts both).

Alternatives:
- **One `valid` and a per-row group index as a tensor.** A tensor index became an
  i64 dispatch per row and an element scatter before (`hf_generic`'s comment on
  V's write; generality plan §13.4). Rejected.
- **The group offset from the position on the device.** It needs position / 16:
  LDPARAM computes `mem32 × mul + add`, no division, and a shift there would be a
  new field in the parameter path. A hardware change for something the export can
  carry. Rejected.
- **Per-row T as push constants given by the engine.** This is what the dynamic
  dimensions become: IREE passes each dimension as a push constant to the
  dispatches that use it. Nothing new is needed below the export.

### 3.2 Packed K per slot

As V: one `kp{l}` per layer and slot (`kp{l}`, `kp{l}_s`), whole buffers, so each
row's attention reads a buffer at a binding offset, not a slice at a dynamic
offset (the failure §5.3 of the multirow design recorded for V in one buffer).
`kc` stays one slot-major buffer with its 16 dummy rows in front of each slot's
layer (the dummy group is never read: the attention reads `kp[:, 1:]`).

The write is the one-sequence write, per row: row s rebuilds the group at
`T_s / 16` of `kp{l}_s` from its slot's rows of `kc` (two groups with one KV head).
A `decodeS` row is a decode step, so `cache.chunk` stays `None` for it, as now.

`k_packed_auto`: `slots == 1` becomes "slots == 1, or `decodeS` with per-row
lengths". Prefill per slot (`prefill_s`) is the one-sequence prefill on slot s's
buffers, unchanged.

### 3.3 Memory

Per slot: `kc` + `kp` + V, each `L × max_len × Hk × hd` bytes:
- Llama-3.2-1B at 2048: about 48 MB a slot;
- Qwen3-0.6B at 2048: about 168 MB a slot.

The current single-slot windows are 1275 MB (Llama) and 866 MB (Qwen3); a second
slot keeps both under the 1536 MiB pool. Gemma-3-270M (window 512) and SmolLM2
are smaller. `mem_preflight.py` checks it at bundle time.

## 4. The compiler

Nothing new is expected; each item below is a check.
- **Two dynamic dimensions in one function.** Each row's attention dispatch is
  the same executable with its own T push constant. The generalization over
  layers and slots already makes the attention one executable with the layer's
  row offset as a push constant. Risk: IREE's dispatch deduplication or the
  `--iree-sa-max-dynamic` bound treating the two dimensions as one. A 2-layer
  SmolLM2 `--slots 2` export is the first experiment (P1).
- **The packed group write per slot.** The scatter into `kp{l}_s` at `T_s / 16`:
  the one-sequence form at another binding. `dispatch_check` on it.
- **`FormAttnRegions`** already makes each `decodeS` row its own region when the
  rows read different caches (multirow design §5.3).
- **`KernelMatcher::operandOf`'s last writer** (multirow design §5.3) for two
  rows' K conversions, now in the packed form.
- Golden: a `decodeS` case with per-row lengths and packed K.

## 5. The engine and the remote protocol

### 5.1 Engine

- `sa_llm_call` builds one `valid` view per row from each session's own
  `n_past` (`sa_llm_attention_len` per row). `e->valid` becomes S buffers.
- `sa_llm_eval_batch`: unchanged contract. With `--row_valid`, no longest-row T.
- The rule stays: one `decodeS` when the batch holds every slot, one decode step
  each otherwise. With S = 2 that means: two sessions both decoding → `decodeS`;
  one decoding and one in prefill → each alone (§6.3).
- The public API is unchanged; `SA_LLM_ABI_VERSION` stays 1.

### 5.2 Remote

One client, several sessions. The frameworks run in one process, so one
connection is enough; a second client still gets `BUSY`.
- `HELLO_OK` gains the slot count (`sa_llm_n_slots` then returns it).
- New messages `SESSION_CREATE` / `SESSION_DESTROY` with a session id; `EVAL`,
  `TRUNCATE`, `RESET` carry it.
- New `EVAL_BATCH`: n session ids, n tokens; the reply n × n_vocab logits.
- The protocol version goes to 2; the server answers a version 1 `HELLO` as
  before (one implicit session), so old clients keep working.
- A dropped client resets all its sessions.

## 6. The frameworks

### 6.1 vLLM (`vllm_sa`)

- `platform.py`: `max_num_seqs` = the bundle's slots instead of 1.
- `engine.py`: the engine opens S sessions; `Engine.eval_batch(sessions, tokens)`.
- `worker.py`: a map `req_id → session` instead of one `req_id`. In
  `execute_model`:
  - requests with more than one scheduled token (a prompt, or a chunk of one):
    `sa_llm_eval` each;
  - requests with one token: `eval_batch` together (one `decodeS` when they are
    all the slots);
  - `sample_tokens` returns one row per request, the sampler per request as now.
- A finished or aborted request resets its session, which goes back to the free
  list.

### 6.2 llama.cpp (`llama.cpp-sa.patch`)

- `n_seq_max` ≤ the bundle's slots (was: 1); `llama-server -np 2`.
- `llama_sa_memory`: one session per `seq_id`. `seq_rm`, `seq_pos_min/max`,
  `state_read/write` act on that sequence's session. There is no KV copy between
  slots: `seq_cp` of a prefix (llama-server's `n > 1` completions and child
  slots) computes the source's tokens again in the destination's session, the
  same KV bit for bit at the cost of a prefill; a range not at the start is
  refused (an error in the log).
- `decode_sa`: the batch's tokens grouped by `seq_id`. Sequences with one token
  go through `eval_batch`; the others through `eval`. Logits go to the rows the
  batch's output flags ask for.
- The startup probe (`common_context_can_seq_rm`) runs on sequence 0 as before.

### 6.3 Prefill next to decode

A prompt's prefill runs alone: while it runs, the other sequence does not decode.
At long context a chunk of 16 takes about 1.1 s for Qwen3 at T = 2048
(2026-12-30), so a 512-token prompt holds the other sequence for many seconds.
For the first version:
- the frameworks' own knobs bound a step's prefill: vLLM's chunked prefill
  (`max_num_batched_tokens`, `long_prefill_token_threshold`), llama.cpp's
  `n_batch`; the worker passes each piece to `sa_llm_eval` as it comes, and the
  decode rows of the other sequence run between pieces;
- the piece size is a measured trade-off (prompt latency against the other
  sequence's inter-token time), reported, not tuned in the code.

A step that mixes one sequence's decode row with another's prefill chunk (one
module call) would need a new export function and a chunk kernel next to a
decode row. Not in this design.

## 7. Plan B with per-row lengths (optional, after P5)

Plan B rows records `decode2`'s lists per bucket of the longest row and patches
the words that differ. With per-row lengths a step depends on (bucket_0,
bucket_1): 128 × 128 pairs at 2048 is too many to record. But each word that
differs depends on one row's T only: the row's attention dispatches and its group
write. So:
- the table holds, per row and per bucket, the words that depend on that row's
  T (found by recording with one row's bucket changed at a time);
- a bucket change of row r patches row r's words only.

That keeps the table at S × buckets, and the patch work per step bounded by one
row's words. Serving with plan B also needs the step's logits back to the host
(the framework samples): the core runs one step per request, not its own loop.
This is the "one recorded program replayed with a few hundred patched words"
of `riscv_backend_design.md` §7.3, now with the words partitioned by the
sequence they belong to: the natural shape of a control program for S
independent sequences.

## 8. Stages

| Stage | Work | Gate |
|---|---|---|
| P1 | export: per-row `valid`, unpacked K; engine with `--row_valid` | sim: `test_llm_slots.py` S1–S4 byte-equal, plus S5: rows at different lengths (64 and 300), each byte-equal with its sequence alone; `dispatch_check` on `decodeS`; 0 host executables |
| P2 | packed K per slot | sim as P1, byte-equal with unpacked; golden case; board: `decode2` sweep at T = 64–2048, rows equal and different, against §2 |
| P3 | remote protocol v2 | R: a version 1 client unchanged; two sessions over one connection, byte-equal with the local engine |
| P4 | vLLM and llama.cpp with two sequences | V / L: two concurrent greedy requests, each output identical to the request alone; finish / abort / truncate per sequence; the llama-server probe |
| P5 | board: bundles `deploy_hfgen_{qwen3,llama}c_s2` (2048, two slots, MR = 2) | E / R / L / V pass; throughput of two concurrent requests against one; prefill piece sizes (§6.3) measured |
| P6 | plan B per-row buckets (§7) | optional |

Each stage commits after its gate. P1 is the risky one (two dynamic dimensions
through IREE); it starts with the 2-layer SmolLM2 export.

### 8.1 P1: per-row lengths (2026-12-30)

- **Export.** `decodeS` takes `valid`, `valid_1`, .. (at most 4 slots), one
  `torch.export` dimension each. The example lengths differ per row (equal sizes
  would be duck-sized into one symbol). `_attention_rows` sets `cache.T` to the
  row's length next to its slot. `SA_ROW_VALID=0` exports the earlier form.
- **Compiler.** No change. The 2-layer SmolLM2 with `--slots 2`, compiled with
  `SA_GEMV_MR=2 SA_GEMV_RPITCH=1` (`build/p1/smol_s2`): 56 executables, all on
  the accelerator, as many as with one `valid`. IREE keeps the two dimensions
  apart: each row's attention is the same executable with its own T.
- **Engine.** `decode_all_rows` from `decodeS`'s calling convention (2 + S
  refs); `sa_llm_call_rows` passes one `valid` per row, each row's from its own
  `n_past`. Old bundles keep one `valid`. `sa-llm-run --rvsched` refuses the
  per-row form until §7.
- **Checks** (sim):
  - `test_llm_slots.py` now puts the rows in different lengths (X 37 tokens,
    Y 13, Y crossing 16 during S3): S1–S4 bit-exact, with per-row lengths and
    with one `valid` (`build/p1/smol_s2_one`);
  - `dispatch_check` at T = 208 `--dirty`, 16 `--pos 0`, 256 `--dirty`: OK 56;
  - E on a one-slot bundle: PASS.
- **Work saved.** Two `decode2` steps with X at T = 208 and Y at 16, the sim's
  traces through `perf_model` (128 B / cycle GEMV): 808k cycles with one `valid`,
  756k per row (−6.4%), the same commands: the short row's attention loops run
  over 16 positions instead of 208.

### 8.2 P2: packed K per slot (2026-12-30)

- **Export.** `k_packed_auto` packs K for up to 4 slots when `decodeS` has a
  `valid` per row. `kp<l>_s` per layer and slot; `decodeS`'s row s rebuilds the
  group at its own `T_s / 16` of `kp<l>_s`. No compiler change.
- **Limit found.** Packed K with a prefill chunk of 2 to 15 rows puts the
  chunk's attention on the host (`--prefill 2`: one dispatch, "a -inf mask not
  merged into its max reduction"; one slot not tried). The two-slot exports
  use chunks of 16, as the release exports do.
- **Sim** (2-layer SmolLM2, `--slots 2 --prefill 16`, MR = 2, row pitch;
  `build/p1/smol_s2kp16`): 210 executables, all on the accelerator.
  `test_llm_slots.py` S1–S4 bit-exact at prompts (37, 13), (150, 3), (5, 140),
  (200, 120); the logits byte-identical with the same export unpacked
  (`SA_K_PACKED=0`). `dispatch_check` at T = 256 / 48 / 144 `--dirty` and
  16 `--pos 0`: OK 210. Golden case `kp_smollm2_s2` (212 new dispatches, none
  of the others changed).
- **Board** (overlay of record `..._pn_lm128_pcpi_rp`; bundles
  `build/deploy_hfgen_{qwen3,llama}c_s2`: whole models, `--slots 2 --prefill 16
  --max-len 2048`, `SA_GEMV_MR=2 SA_GEMV_RPITCH=1`; windows 1260 / 1388 MB; logs in
  their `results/`). S1–S4 bit-exact for both. S8, `test_llm_slots.py --sweep`,
  16 steps a phase, ms per step; the ratio is tokens per second of `decode2`
  against the same bundle's `main` (one sequence):

  | T | Qwen3 `main` | Qwen3 `decode2` | ratio | Llama `main` | Llama `decode2` | ratio |
  |---:|---:|---:|---:|---:|---:|---:|
  | 64 | 80.5 | 107.1 | 1.51× | 123.1 | 143.1 | 1.72× |
  | 256 | 85.3 | 116.6 | 1.46× | 130.8 | 153.5 | 1.70× |
  | 512 | 91.8 | 129.5 | 1.42× | 135.0 | 166.3 | 1.62× |
  | 1024 | 107.5 | 158.4 | 1.36× | 149.4 | 194.4 | 1.54× |
  | 2048 | 136.0 | 213.6 | 1.27× | 177.6 | 249.7 | 1.42× |

  Row a at T, row b at 48 tokens (T = 64), against the mean of the two `main`
  steps:

  | T of row a | Qwen3 `decode2` | ratio | Llama `decode2` | ratio |
  |---:|---:|---:|---:|---:|
  | 256 | 112.0 | 1.48× | 148.1 | 1.70× |
  | 1024 | 132.8 | 1.41× | 168.8 | 1.61× |
  | 2048 | 160.4 | 1.34× | 196.3 | 1.53× |

- **Against §2.** The model gave Qwen3's `decode2` at 2048 as 223.1 ms
  (measured 213.6), Llama's as 256.7 (249.7), and Qwen3 with rows at 2048 and 64
  as 163.7 (160.4): within 5%, a little pessimistic. At T = 2048 Qwen3's two
  sequences give 1.27× one sequence's tokens per second, where the unpacked
  `decode2` was modelled at 0.63×. Per-row lengths take Qwen3's mixed step from
  213.6 to 160.4 ms (−25%).
- The `main` of these bundles is the two-slot export's (MR = 2), 1–2 ms off the
  single-slot packed-K bundles at MR = 1 (Qwen3 136.0 against 133.8 at 2048).

### 8.3 P3: the remote protocol, version 2 (2026-12-30)

As §5.2; the frames are in `sa_llm_proto.h`.
- **Server.** The client's sessions by id (at most the slots, `SA_LLM_MAX_SLOTS`);
  a version 1 client gets session 0 at its HELLO, as before. A refusal's
  `HELLO_OK` keeps the version 1 layout and carries the server's highest version.
  `EVAL_BATCH` checks each session's n_past, then calls `sa_llm_eval_batch`.
- **Client** (`libsa_llm_remote`). Version 2 unless the server answers a version 2
  HELLO with INCOMPATIBLE and version 1 (an older server): then version 1, one
  slot. `SA_LLM_REMOTE_PROTO=1` asks for version 1. A broken connection leaves
  every session without its server session: each one's `sa_llm_reset` connects
  again if needed and opens a new, empty one; until then its calls give
  DISCONNECTED (none goes on silently from an empty server session).
- **Checks** (sim):
  - `test_llm_slots.py --serve` (two sessions over one connection, `EVAL_BATCH`;
    2-layer SmolLM2, two slots, packed K): S1–S5 pass, the logits byte-identical
    with the local engine's;
  - R1 (`test_llm_engine.py --serve`, the E group remote): PASS;
  - `test_remote.py` R2–R6 and the new R8 with the client at version 2 and at
    version 1: PASS. R8: an `EVAL` naming no session is refused; against a
    stand-in for the version 1 server the client falls back (HELLOs 2, then 1).
- Not on the board yet: P5 runs it there with the frameworks.

### 8.4 P4: vLLM and llama.cpp (2026-12-30)

As §6.1 and §6.2.
- **vLLM** (`vllm_sa`). `max_num_seqs` = the slots: the bundle's (`main_1` .. in
  its exports) or, remote, the server's (`HELLO_OK`; one from a version 1 server
  or with `SA_LLM_REMOTE_PROTO=1`). The worker holds a request per session; a
  step runs each prompt piece with `sa_llm_eval`, then the decode tokens of all
  the requests that have one in one `sa_llm_eval_batch`. After a failed call it
  resets the sessions of that call and computes their histories again (a batch:
  one eval each); a request on another session finds out at its own next step.
- **llama.cpp** (`llama.cpp-sa.patch`). `n_seq_max` up to the slots (`-np 2`),
  `n_ctx_seq` within the compiled context; `llama_sa_memory` holds a session per
  sequence; `decode_sa` checks each sequence's positions, joins the sequences
  with one output token into one `sa_llm_eval_batch` and runs the others one
  sequence at a time, the logits in the rows of the batch's output flags.
  `seq_cp` of a prefix: §6.2. The joint steps are logged at 1, 2, 4, .. (the
  context's destructor runs after the server's log has closed).
- **sa-llm-server.** A new connection while a client is connected: the client's
  frames already sent and its end are read first (up to 100 ms), so a client
  that closes and connects again at once is not refused as a second one (seen
  with the L tests' remote references; the listener was served first before).
- **Checks** (sim, 2-layer SmolLM2, two slots, packed K: `build/p4/smol_s2`; the
  2-layer model's tokens repeat, so the checks compare log-probabilities with the
  engine's logits as well, which a swapped row would change):
  - V (remote, `sa-llm-server` with the client at version 2): V1–V9 and the new
    V10 (two requests at once, the second arriving while the first decodes: each
    one's tokens and log-probabilities as alone, 7 joint steps) and V11 (one of
    the two dropped while both decode: the other, and the next request, right):
    PASS; with `SA_LLM_REMOTE_PROTO=1`: one slot, V1–V9 PASS;
  - L (local engine): L1–L9 and the new L10 (`-np 2`: two at once as alone, 8
    joint steps, log-probabilities within 1.1e-6 of sa-llm-run's; then on each
    slot while the other decodes: the KV reused for a next turn, 5 of 21 prompt
    tokens evaluated, and truncated at an edit, 10 of 20): PASS;
  - L remote (`llama.cpp-sa-remote` against `sa-llm-server`): L1–L10 PASS;
    R2–R8 (`test_remote.py`, after the server change) PASS;
  - one slot (`deploy_hfgen_smollm2c_v314`): L1–L9 and V1–V9 PASS (no L10,
    V10, V11);
  - the sampler's unit tests (`test_sampling.py`): PASS.

### 8.5 P5: the board (2026-12-30)

Bundles `deploy_hfgen_{qwen3,llama}c_s2` (two slots, packed K per slot, per-row
lengths, prefill 16, max-len 2048, MR = 2, row pitch; built in P2), the aarch64
engine, `sa-llm-server` and llama.cpp of P4, on the board in `/home/ubuntu/p5`
(`BUNDLE_TAG=s2`; `board_sa_llm_server.sh` and `board_vllm_sa.sh` take it now, and
`REMOTE_DIR`). Results in `build/deploy_hfgen_*c_s2/results/p5`.

- **E** (`board_llm_engine.sh`: the CLI, E1–E10, E11 a hung list): PASS, both.
- **R** (`board_remote.sh`: R1–R8, R7 DEVICE_LOST and a new launch): PASS, both.
  (R8 first failed: it expected one slot; it now reads the bundle's.)
- **L** (`board_llama_sa.sh`: L1–L10): PASS, both. L10 at first: the tokens
  equal, the log-probabilities 1.1e-3 off. llama-server's
  `get_token_probabilities` sums the softmax in float32 in array order, which with
  a vocabulary of 1.3–1.5·10^5 loses the tail; the check now computes the
  reference the same way (the order of `std::partial_sort` of one, then a float32
  sum): an error of 0 on both models (1.1e-3 against float64).
- **V** (vLLM on the host, `sa-llm-server` on the board through an SSH tunnel:
  V1–V11, V9 with a hung device and a new launch): PASS, both; V10's
  log-probabilities within 1.9e-7 of the engine's logits.

**Throughput** (`integrations/llama.cpp-sa/bench_two_llama_sa.py`: llama-server
`-np 2` on the board, 48 tokens a request, greedy, the median time between a
request's tokens):

| | context | one request | two at once, each | together | gain | §2 / P2 `decode2` |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | ~56 | 82.7 ms | 111.9 ms | 17.75 tok/s | 1.47× | 1.51× |
| | ~1924 | 133.5 ms | 213.5 ms | 9.30 tok/s | 1.24× | 1.27× (2048) |
| Llama-3.2-1B | ~56 | 124.9 ms | 147.1 ms | 13.50 tok/s | 1.69× | 1.72× |
| | ~1924 | 176.8 ms | 248.6 ms | 7.98 tok/s | 1.41× | 1.42× (2048) |

The framework keeps the gain of `decode2`: within 3% of the module's own
(§8.2; the difference is not broken down).

**Prefill next to decode** (§6.3): A decodes at short context; B arrives with a
prompt of 256 tokens. llama-server puts A's token and a piece of B's prompt
(n_batch − 1 tokens) in one step, so A waits for the piece:

| n_batch | Qwen3: B's first token | A's gaps (median, max) | Llama: B's first token | A's gaps (median, max) |
|---:|---:|---:|---:|---:|
| 16 | 13.8 s | 0.78 s, 1.26 s | 20.4 s | 1.15 s, 1.95 s |
| 64 | 12.2 s | 2.69 s, 3.02 s | 18.0 s | 4.04 s, 4.36 s |
| 256 | 11.2 s | one gap of 11.0 s | 16.5 s | one gap of 16.3 s |

(A alone: 82 ms and 124 ms.) With n_batch 16 the other sequence waits about one
chunk at a time (a gap under 2 s) and the prompt takes 23–24% longer; with the
whole prompt in one step it stops for the prompt's whole time. 16 is the setting
for two users; the time per chunk grows with the context, so at long context the
gaps grow too (not measured). A piece of 15 (n_batch 16 less A's token) is one
chunk of 16 with a row of padding; a step that ran B's chunk and A's row in one
module call is §6.3's next design.

## 9. Open questions

- Does IREE keep two dynamic dimensions apart through the generalization over
  slots, or must the export bound them differently (P1 answers it)?
- At which T does Qwen3's or Llama's `decode2` stop paying off (§2: not below
  2048 with packed K)? Beyond it the engine could run the rows alone; the
  threshold would be a bundle property.
- MoE (Granite) with two slots: the expert selection per row differs, so the
  rows share fewer weights. Not in this design.
- More than two slots: MR = 4 does not fit the overlay (multirow design §4.11);
  with MR = 2, four slots would be two `decode2` pairs per step. Not in this
  design.
