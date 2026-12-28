# KV260 results v3.1 (tag `v3.1-kv260`)

The accelerator and its control core, revised together with the compiler. The
five models of [`v3.0-kv260`](results_v3.0.md) run on one new overlay:
- a 250 MHz read bridge in front of the weight stream;
- a multi-row GEMV, so that two sequences share one pass over the weights;
- a 128 KiB local memory for the PicoRV32.

Decode of one sequence is 1.36–1.81× faster than in v3.0. Two sequences per step
give 1.43–1.70× one sequence's tokens per second. Every model's logits are still
bit-exact with the simulator, and teacher-forcing PPL is unchanged to the
recorded digits. The engine, remote and llama.cpp test groups pass on the board
for all five models.

Every number was measured on the board on 2026-12-28 with the runtime of commit
`d967bac`, and comes from a log named in §7.

Since `v3.0-kv260`:

- **The read bridge and the 128 B / cycle GEMV** ([`future_work.md`](future_work.md)
  §1.5): the weight stream is read at 250 MHz through a bridge while the array
  stays at 100 MHz. Decode is weight-streaming bound, so the gain is close to the
  share of a step spent streaming weights.
- **The multi-row GEMV** ([`multirow_gemv_design.md`](multirow_gemv_design.md)):
  - MR = 2: each weight row read from DDR is applied to two activation rows;
  - the compiler emits a `decode2` entry point that advances two sequences in one
    step;
  - the engine gained slots, one per sequence.
- **The control core's local memory** ([`local_memory_t1.md`](local_memory_t1.md)):
  128 KiB of UltraRAM holds the code of plan A (every dispatch as generated RISC-V
  code). Plan A is now within 2–18% of the descriptor lists; it was 20–101%
  slower from DDR.
- **Plan B over two sequences** ([`riscv_backend_design.md`](riscv_backend_design.md)
  §7.3): `rt_fw` v8 runs `decode2`'s loop on the PicoRV32 (`RVS_T_ROWS`). Buffer
  copies between steps run on the accelerator (`sa_context_batch_copy`) instead
  of on the ARM.
- **The compiler** is v3.0's IREE v3.14.0 pin with this commit's `sa` plugin. All
  five models were recompiled from v3.0's exports:
  - 4–5 executables per dense model, and 1 of Granite's, have descriptor lists
    that differ from v3.0's; all of them were checked against the oracle (§6);
  - `sa_packed.irpa` is byte-identical to v3.0's.

## 1. Setup

| | |
|---|---|
| Board | AMD Kria KV260, Ubuntu 22.04 (kernel 5.15.0-1080-xilinx-zynqmp), PYNQ 3.0.1, u-dma-buf pool 1536 MiB at `0x1000_0000` |
| Overlay | `d16_100mhz_w128_p6_gemv2_mr2_np4_m3hp0_rvhpc1_hp250_pn_lm128_pcpi_rp` (D = 16, 4 GEMV ports, array 100 MHz, read bridge 250 MHz, MR = 2, 128 KiB core memory); `picorv32.bit` `12d8934d5f706342`, `.hwh` `0a2716df95d95c28`; 105,597 LUTs (90.2%), 99.86% of the CLBs |
| Firmware | `rt_fw.bin` v8 (`c4725e64bca1c970`) |
| Runtime | `d967bac`: `libsa_llm.so`, `sa-llm-run`, `sa-llm-server` (aarch64); `libsa_llm_remote.so` (x86-64 host) |
| Compiler | IREE v3.14.0 `5332c68297` + `compiler/patches/iree` 0003, 0004, 0006; `compile_sa.sh` defaults (fusions on) with `--iree-sa-riscv` for the dense models; Granite with `--iree-sa-form-moe` |
| Models | SmolLM2-135M, Gemma-3-270M, Qwen3-0.6B, Llama-3.2-1B (W8A8, int8 KV, 2048 positions, Gemma 512, prefill chunks of 16); Granite-3.1-1B-A400M (W8A8 MoE, 2048 positions, decode only) |

## 2. Main table

These are measured as in v3.0:
- decode is one token per step after a 32-token prompt (`profile 40 --prompt 32
  --batch`, wall time);
- prefill is one 16-token chunk at T = 64 (device time, `longctx --sweep`).

v3.0's values are in parentheses.

| | SmolLM2-135M | Gemma-3-270M | Qwen3-0.6B | Llama-3.2-1B | Granite-3.1-1B-A400M |
|---|---:|---:|---:|---:|---:|
| Executables (all on the accelerator) | 1070 (1070) | 683 (683) | 1007 (1007) | 608 (608) | 60 (60) |
| Logits vs the simulator (`llm`) | bit-exact 17 / 17 | 17 / 17 | 17 / 17 | 17 / 17 | 28 / 28 (decode) |
| Decode, ms per step | 27.8 (37.7) | 37.2 (57.3) | 80.1 (126.8) | 119.7 (216.1) | 77.6 (113.4) |
| Decode, tok/s | **36.0** (26.5) | **26.9** (17.4) | **12.5** (7.89) | **8.35** (4.63) | **12.9** (8.81) |
| 　speed-up over v3.0 | 1.36× | 1.54× | 1.58× | 1.81× | 1.46× |
| 　of which device / rest of the runtime, ms | 22.95 / 4.80 | 33.31 / 3.85 | 75.21 / 4.91 | 116.93 / 2.78 | 69.92 / 6.57 |
| Device cycles per decode step | 2,294,855 | 3,331,249 | 7,521,013 | 11,692,980 | 6,991,622 |
| Prefill, ms per chunk of 16 | 220.6 (217.4) | 200.8 (202.2) | 621.5 (617.7) | 959.9 (953.3) | — |
| Prefill, tok/s | **72.5** (73.6) | **79.7** (79.1) | **25.7** (25.9) | **16.7** (16.8) | — |
| Device memory peak / heap, MB | 155.6 / 189.9 | 270.1 / 639.9 | 689.9 / 808.9 | 1219.5 / 1258.9 | 1329.8 / 1361.9 |

- **Decode.** The device time per step fell by 30–45%, and the rest of the
  runtime is v3.0's within 0.3 ms (Granite: 1.5 ms less). The larger the model,
  the larger the share of a step spent streaming weights, and the larger the
  gain: Llama gains most, SmolLM2 least.
- **Prefill** runs at v3.0's speed, from 0.7% faster (Gemma) to 1.5% slower
  (SmolLM2). It is bound by the array, not the weight stream. The change between
  the two overlays was not isolated in this release.
- **Granite**: 11.6% of its device time is the 24 Top-8 calls, which run as RISC-V
  code on the core (`main$async_dispatch_21_topk_1x32xf32`, 812 k cycles per step).

## 3. Two sequences per step (MR = 2)

The `deploy_g4_<m>_v31` bundles hold `main` (one sequence), `main_1` (the second
slot) and `decode2` (both in one step). The tests are `test_llm_slots.py --board`
(S1–S6) and its profile, and `board_rvsched_rows.py --gen 64` (plan B rows).

| | Qwen3-0.6B | Llama-3.2-1B |
|---|---:|---:|
| One slot alone (`main` / `main_1`), ms per step | 78.1 / 78.0 | 120.9 / 120.9 |
| Both (`decode2`), ms per step | 109.3 | 142.6 |
| 　ms per token | 54.7 | 71.3 |
| 　tokens/s over one sequence | **1.43×** | **1.70×** |
| `decode2` device, cycles per step (profile) | 8,710,542 | 12.79 M |
| Plan B rows, core runs `decode2`: ms per step (tok/s) | 95.8 (20.9) | 133.2 (15.0) |
| 　the same on the ARM | 104.7 (19.1) | 139.4 (14.4) |
| 　core, one sequence | 72.4 (13.8) | 116.6 (8.58) |

- S2 and S4 (prefill on either slot, a batch of one session) give logits bit-exact
  with one sequence alone.
- In plan B rows, `decode2` on the core and on the ARM give the same tokens as
  each sequence run alone.
- With the core running the loop, two sequences give 1.51× (Qwen3) and 1.75×
  (Llama) of one sequence's tokens per second.
- MR = 4 would give an estimated 2.0–2.9×, but it does not fit the device's LUTs
  ([`multirow_gemv_design.md`](multirow_gemv_design.md)).

## 4. The control core: plans A and B

Plan A (`rvcode --embedded`): every dispatch runs as the executables' embedded
RISC-V code, from the core's local memory. Plan B (`rvsched`): the core runs the
decode loop over the recorded descriptor lists. For comparison, the descriptor
lists driven by the ARM (`llm`) take 28.1 / 37.4 / 80.5 / 120.2 ms per step.

| ms per decode step | SmolLM2 | Gemma | Qwen3 | Llama |
|---|---:|---:|---:|---:|
| Plan A, generated RISC-V code | 33.2 | 41.2 | 85.5 | 123.3 |
| 　over the lists (`llm`) | +18% | +10% | +6% | +2.6% |
| 　code in the local memory, bytes (exports) | 25,536 (46) | 21,248 (37) | 32,832 (45) | 44,800 (32) |
| Plan B, 16 steps on the core | 24.1 | 36.6 | 78.3 | 119.1 |
| Plan B, 256 steps: ARM / core | 31.1 / 26.9 | 38.8 / 38.0 | 89.5 / 87.2 | 125.1 / 123.9 |

- In both plans, logits are bit-exact with the simulator and the generated tokens
  are identical to the reference.
- No export spilled to DDR: the largest image (Llama's) uses 34% of the
  128 KiB.

## 5. Quality and long context

Teacher forcing on the board (`board_run.py teacher`): WikiText-2 test, two
windows of the compiled context. v3.0's values are in parentheses.

| | SmolLM2 | Gemma (2 × 512) | Qwen3 | Llama | Granite |
|---|---:|---:|---:|---:|---:|
| PPL | 13.791 (13.791) | 43.592 (43.592) | 18.581 (18.581) | 13.564 (13.564) | 6.528 (6.528) |

Long context: a prompt that fills the context (`longctx`; Gemma 496 tokens), then
16 generated tokens. For every dense model, the logits of prefill + decode are
bit-exact with decode only, token by token, in 17 / 17 rows. PPL and top-1
agreement over the prompt equal v3.0's.

| | SmolLM2 (2032) | Gemma (496) | Qwen3 (2032) | Llama (2032) |
|---|---:|---:|---:|---:|
| Prefill, s (v3.0) | 65.3 (63.3) | 7.28 (7.19) | 155.1 (151.6) | 187.6 (183.1) |
| Prefill, tok/s | **31.1** | **68.1** | **13.1** | **10.8** |
| PPL over the prompt (fp32) | 11.293 (11.086) | 35.202 (31.170) | 14.170 (14.171) | 10.057 (9.814) |
| Top-1 agreement with fp32 | 90.7% | 83.5% | 89.2% | 93.3% |

The sweep over T (`longctx --sweep`) gives decode wall ms per step / prefill
device ms per chunk of 16:

| T | SmolLM2 | Gemma | Qwen3 | Llama |
|---:|---:|---:|---:|---:|
| 64 | 28.2 / 220.6 | 37.3 / 200.8 | 80.8 / 621.5 | 120.5 / 959.9 |
| 256 | 32.5 / 248.6 | 39.4 / 208.3 | 92.9 / 678.5 | 127.6 / 1007.5 |
| 512 | 39.2 / 284.6 | 42.9 / 222.5 | 113.5 / 754.4 | 138.6 / 1074.0 |
| 1024 | 53.2 / 356.5 | — | 155.7 / 906.4 | 161.4 / 1207.5 |
| 2048 | 80.7 / 500.2 | — | 239.4 / 1210.2 | 206.4 / 1474.7 |

(Gemma at T = 128: 37.6 / 201.9.)

- The decode gain shrinks with T: attention over the KV cache does not use the
  read bridge's extra bandwidth as the weights do. At T = 2048, decode is 1.14×
  v3.0 for SmolLM2, 1.23× for Qwen3 and 1.47× for Llama.
- Long prefills are 1.3–3.2% slower than v3.0's, as in §2.

## 6. Tests and limits of this release

| Group | Where | SmolLM2 | Gemma | Qwen3 | Llama | Granite |
|---|---|---|---|---|---|---|
| E1–E11, engine (`test_llm_engine.py`) | board | PASS | PASS | PASS | PASS | PASS |
| R1–R7, remote (`test_remote.py`) | board | PASS | PASS | PASS | PASS | PASS |
| L1–L9, llama.cpp on the board (`test_llama_sa.py`) | board | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| `llm`, `profile`, `longctx`, sweep, `teacher` | board | PASS | PASS | PASS | PASS | `llm --decode-only`, `profile`, `teacher`: PASS |
| Plan A (`rvcode --embedded`), plan B (`rvsched`) | board | PASS | PASS | PASS | PASS | |
| Slots S1–S6, slots profile, plan B rows | board | | | PASS | PASS | |
| Changed executables against the oracle (`dispatch_check.py`) | host | 5 / 5 | 4 / 4 | 4 / 4 | 5 / 5 | 1 / 1 |

The changed executables were checked at T = 16 and at T = 64 with full int8
inputs. Granite's one changed executable was also checked at `--pos 0`, `--pos 1`
and T = 32 at position 20. At T = 3 with dirty buffers, only decode attention
fails ("VE fp shape"); v3.0's binaries fail the same way, so the failure is a
limit of the oracle, not a change.

Limits of this release:

- **Host groups not rerun.** vLLM (V), llama.cpp on the host (L remote) and the
  host-side serving bench were not repeated for v3.1. The remote library is built
  from this commit, and R passes on the board; v3.0 §3 holds the last host
  numbers.
- **Two sequences need the `g4` bundles.** The release bundles of §2 serve one
  sequence as in v3.0, and the llama.cpp and vLLM integrations still serve one.
  `decode2` is exercised through the engine's slots (§3) for Qwen3 and Llama.
- **Granite is decode only**, as in v2.4 / v3.0.
- **Results directories** are named `…/d16_100mhz_w128_p6_gemv_np4_pcpi/` after
  the `board.txt` carried over from v3.0's bundles. The overlay that ran is the one
  of §1: its `.bit` hash was checked after the upload, and the launcher logs
  report the 128 KiB local memory at `0xa0040000`.
- **The device is nearly full** (90.2% LUTs, 99.86% CLBs, 138 / 144 BRAM). Further
  hardware needs to replace something.

The board's storage failed during the preparation of this release. The 64 GB SD
card that replaced v3.0's failing card silently corrupted written files. Copies
of `sa.vmfb` that had been staged on the board read back zeroed after the first
4.3 MiB, and Granite's first run failed on them with "LD shape error". The board was
moved to a new card, flashed from the host image and repaired with `e2fsck`. All
bundles were then built on the host, uploaded, and compared file by file
(`rsync -c`, after `drop_caches`) with 0 differences before the run. The board's
Ethernet link still drops for about a second every few minutes under load. It
did not affect the run, which ran detached on the board.

## 7. Provenance

| Item | Built at | Logs (copied back) | Results |
|---|---|---|---|
| Dense bundles `build/deploy_hfgen_{smollm2,gemma,qwen3,llama}c_v31` (v3.0's files, this commit's `sa.vmfb`, `argmax.vmfb`, overlay, `rt_fw` v8, engine `sa-llm-run`, board scripts) | `d967bac`; `sa.vmfb` from `build/release_v3.1/compile/<m>c` | `build/release_v3.1/board_v31/` (`progress.txt`, `logs/<m>.*.log`, `logs/{E,R,L}.log`) | `results/d967bac/hfgen_<m>c_v31/` |
| Granite `build/deploy_moe_granite24q_v31` | `d967bac`; `sa.vmfb` from `build/release_v3.1/compile/granite24q_v314` | same, `logs/granite.*.log` | `results/d967bac/moe_granite24q_v31/` |
| Two sequences `build/deploy_g4_{qwen3,llama}_v31` (the plan B bundles plus the slots tests) | `d967bac` | same, `logs/<m>.{slots,slots_profile,rows}.log` | `results/d967bac_v31/rvsched_rows_board.json` |
| Recompile and oracle | `d967bac` | `build/release_v3.1/compile/` (`run.sh`, `cmp.py`, `changed.txt`, `oracle.sh`, `oracle.log`) | |

The run script is `build/release_v3.1/board_v31/run_v31.sh`, run as root by
`systemd-run` on the board. It uses `BUNDLE_TAG=v31` for the E, R and L groups,
then runs in each bundle:
- `board_run.py llm` (Granite: `llm --decode-only`);
- `profile 40 --prompt 32 --batch`;
- `rvcode --embedded`;
- `rvsched`;
- `longctx`;
- `longctx --sweep 64,256,512,1024,2048` (Gemma: `64,128,256,512`);
- `teacher`.

In the `g4` bundles it runs `test_llm_slots.py --board --time 32`, the same with
`SA_PROFILE=batch --only-profile --profile 32`, and `board_rvsched_rows.py --gen 64`.
