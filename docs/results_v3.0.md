# KV260 results v3.0 (tag `v3.0-kv260`)

LLM serving integration. The five models of [`v2.3-kv260`](results_v2.3.md)
and [`v2.4-kv260`](results_v2.4.md) now run behind llama.cpp's `llama-server`
and vLLM through one engine library, `libsa_llm`, on the board or from a host
over TCP. The compiler moved to IREE v3.14.0. On the board, every model's
logits are bit-exact with the simulator, decode and prefill keep v2.3's and
v2.4's speed, and teacher-forcing PPL matches the earlier releases to the
digits they recorded. The engine, remote and llama.cpp test groups pass on the
board for all five models; the vLLM group passes from the host against the
board for all five. Every number was measured on 2026-12-20/21 with the
runtime of commit `b94ef63`, and comes from a log named in §7.

Since `v2.4-kv260`:

- **The engine** ([`llama_vllm_framework_integration.en.md`](../integrations/llama_vllm_framework_integration.en.md)):
  - `libsa_llm.so`: a C API for sessions, evaluation, truncation, cancellation
    and status. Prefill is cut into the module's chunks, the KV cache stays on
    the device, and a device fault surfaces as `DEVICE_ERROR` or
    `DEVICE_LOST` instead of ending the process;
  - `sa-llm-run` is now a client of the engine (same command line, same
    outputs);
  - `sa-llm-server` and `libsa_llm_remote.so`: the same API over TCP, so a
    host process drives the board.
- **llama.cpp** (`integrations/llama.cpp-sa`): a backend that hands whole
  evaluations to the engine. `llama-server` and its web UI, chat
  completions, grammars and prompt caching work unchanged, on the board or on
  the host (remote).
- **vLLM** (`integrations/vllm_sa`): a platform plugin and model runner on the
  host, one sequence at a time, greedy and sampled decoding.
- **IREE v3.14.0** (`5332c68297`, patches 0003, 0004, 0006) replaces the 3.11
  pin `e4a3b0405d`. Every model was recompiled; all executables stay on the
  accelerator (§2).
- **Tests** for the integration: E1–E11 (the engine), R1–R7 (remote), L1–L9
  (llama.cpp), V (vLLM) and the sampler's unit tests, on the simulator and on
  the board.

## 1. Setup

| | |
|---|---|
| Board | AMD Kria KV260, Ubuntu 22.04 (kernel 5.15.0-1080-xilinx-zynqmp), PYNQ 3.0.1, u-dma-buf pool 1536 MiB at `0x1000_0000` |
| Overlay | `d16_100mhz_w128_p6_gemv_np4_pcpi` (D = 16, 4 GEMV ports, 100 MHz), as v2.2.1–v2.4 |
| Firmware | `rt_fw.bin` v7 (`8f5b5d9e21aed8cb`), as v2.3 / v2.4 |
| Runtime | `b94ef63`: `libsa_llm.so`, `sa-llm-run`, `sa-llm-server` (aarch64); `libsa_llm_remote.so` (x86-64 host) |
| Compiler | IREE v3.14.0 `5332c68297` + `compiler/patches/iree` 0003, 0004, 0006; `compile_sa.sh` defaults (fusions on), Granite with `--iree-sa-form-moe` |
| Models | SmolLM2-135M, Gemma-3-270M, Qwen3-0.6B, Llama-3.2-1B (W8A8, int8 KV, 2048 positions, Gemma 512, prefill chunks of 16); Granite-3.1-1B-A400M (W8A8 MoE, 2048 positions, decode only) |
| Host (remote, vLLM) | x86-64 Linux, Ethernet to the board; llama.cpp `build/llama.cpp-sa-remote`, vLLM in `build/vllm-venv` |

## 2. Main table

Measured as v2.3: decode is one token per step after a 32-token prompt
(`profile 40 --prompt 32 --batch`, wall time); prefill is one 16-token chunk
at T = 64 (device time, `longctx --sweep`). In parentheses: v2.3 (dense) and
v2.4 (Granite).

| | SmolLM2-135M | Gemma-3-270M | Qwen3-0.6B | Llama-3.2-1B | Granite-3.1-1B-A400M |
|---|---:|---:|---:|---:|---:|
| Executables (all on the accelerator) | 1070 (1070) | 683 (699) | 1007 (1007) | 608 (608) | 60 (60) |
| Logits vs the simulator (`llm`) | bit-exact 17 / 17 | 17 / 17 | 17 / 17 | 17 / 17 | 28 / 28 (decode) |
| Decode, ms per step | 37.7 (37.1) | 57.3 (56.9) | 126.8 (126.0) | 216.1 (215.6) | 113.4 (111.3) |
| Decode, tok/s | **26.5** (27.0) | **17.4** (17.6) | **7.89** (7.94) | **4.63** (4.64) | **8.81** (8.98) |
| 　of which device / rest of the runtime, ms | 32.87 / 4.77 | 53.43 / 3.85 | 121.86 / 4.91 | 213.18 / 2.88 | 103.00 / 8.05 |
| Device cycles per decode step | 3,287,008 | 5,342,822 | 12,185,534 | 21,318,196 | 10,299,671 |
| Prefill, ms per chunk of 16 | 217.4 (217.5) | 202.2 (202.9) | 617.7 (617.7) | 953.3 (953.4) | — |
| Prefill, tok/s | **73.6** (73.6) | **79.1** (78.9) | **25.9** (25.9) | **16.8** (16.8) | — |
| Device memory peak / heap, MB | 155.6 / 189.9 | 270.1 / 639.9 | 689.9 / 808.9 | 1219.5 / 1258.9 | 1329.8 / 1361.9 |

The device time is unchanged within 0.3%. The rest of the runtime (the
ARM's share of a step) grew by 0.4–0.6 ms for the dense models and 2.3 ms
for Granite: `sa-llm-run` now runs through the engine on IREE 3.14's runtime
(the two were not measured apart). Gemma has 16 fewer executables on IREE
3.14 than on 3.11; its logits still match the simulator bit for bit.

## 3. Serving

All rows are medians over 40 decoded tokens of one sequence, measured on the
host against the board (`test_vllm_sa.py --bench 40`, the engine through
`libsa_llm_remote.so`), so they include the TCP round trip and the host's
share of each step.

| ms per token | SmolLM2 | Gemma | Qwen3 | Llama | Granite |
|---|---:|---:|---:|---:|---:|
| Engine, remote (direct API) | 46.9 | 79.9 | 141.6 | 228.1 | 116.1 |
| vLLM, greedy | 45.6 | 80.0 | 142.0 | 228.2 | 117.0 |
| vLLM, top-p 0.9 | 52.1 | 106.5 | 156.2 | 241.5 | 124.9 |

- vLLM's greedy path costs nothing over the engine (within ±1 ms).
- Sampling costs 6.5–26.5 ms per token more: the full logits row
  (49k–262k floats) crosses the network and is processed on the host. Gemma's
  vocabulary (262,144) makes it the largest.
- On the board itself (`llama-server` with the local engine), decode is
  4–13 ms above `sa-llm-run`'s, for reading back the logits and sampling on
  the A53 (the integration document's §11 records 42.0 / 135.1 / 222.7 /
  70.1 ms for SmolLM2 / Qwen3 / Llama / Gemma, measured before this run with
  the same engine).

## 4. Quality

Teacher forcing on the board (`board_run.py teacher`), WikiText-2 test, two
windows of the compiled context. In parentheses: v2.3 / v2.4.

| | SmolLM2 | Gemma (2 × 512) | Qwen3 | Llama | Granite |
|---|---:|---:|---:|---:|---:|
| PPL | 13.791 (13.79) | 43.592 (43.59) | 18.581 (18.58) | 13.564 (13.56) | 6.528 (6.528) |

The same values to the recorded digits: the weights and the quantization
did not change, and the device's arithmetic is bit-exact.

## 5. Long context

A prompt that fills the context (`longctx`; Gemma 496 tokens), then 16
generated tokens. The logits of prefill + decode are bit-exact with decode
only, token by token, in 17 / 17 rows for every dense model.

| | SmolLM2 (2032) | Gemma (496) | Qwen3 (2032) | Llama (2032) |
|---|---:|---:|---:|---:|
| Prefill, s (v2.3) | 63.3 (62.9) | 7.19 (7.19) | 151.6 (151.2) | 183.1 (182.9) |
| Prefill, tok/s | **32.1** | **69.0** | **13.4** | **11.1** |
| PPL over the prompt (fp32) | 11.293 (11.086) | 35.202 (31.170) | 14.170 (14.171) | 10.057 (9.814) |
| Top-1 agreement with fp32 | 90.7% | 83.5% | 89.2% | 93.3% |

Against T (`longctx --sweep`; decode wall ms per step / prefill device ms per
chunk of 16):

| T | SmolLM2 | Gemma | Qwen3 | Llama |
|---:|---:|---:|---:|---:|
| 64 | 37.8 / 217.4 | 57.6 / 202.2 | 126.9 / 617.7 | 216.1 / 953.3 |
| 256 | 42.2 / 243.5 | 60.4 / 205.9 | 139.9 / 669.1 | 223.3 / 993.2 |
| 512 | 49.3 / 277.9 | 63.5 / 219.3 | 162.0 / 742.1 | 234.8 / 1055.8 |
| 1024 | 63.5 / 346.4 | — | 206.5 / 888.3 | 257.9 / 1182.7 |
| 2048 | 91.9 / 483.6 | — | 295.6 / 1181.4 | 304.2 / 1437.4 |

## 6. Tests and limits of this release

| Group | Where | SmolLM2 | Gemma | Qwen3 | Llama | Granite |
|---|---|---|---|---|---|---|
| E1–E11, engine (`test_llm_engine.py`) | board | PASS | PASS | PASS | PASS | PASS |
| R1–R7, remote (`test_remote.py`) | board | PASS | PASS | PASS | PASS | PASS |
| L1–L9, llama.cpp on the board (`test_llama_sa.py`) | board | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| L, llama.cpp on the host (remote) | host → board | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| V, vLLM (`test_vllm_sa.py --lost`) | host → board | PASS | PASS | PASS | PASS | PASS |
| golden, manifest, hfgen; E, R1–R6, L, L remote, V; sampler (9) | simulator (SmolLM2) | PASS | | | | |

- **Granite is decode only**, as in v2.4: the module has no prefill, so the
  engine runs a prompt token by token (158 ms per step on average over 2048
  positions, so a full context takes about 5.4 minutes). The test lengths around the prefill chunk use the attention pad
  (16) instead. Granite's E, R and L groups ran on the board only (its
  decode on the simulator takes about 8 s per step). Their first run found
  three faults in the harness, none in the engine: E1 compared the engine's
  last rows with every row of the decode-only reference, the CLI check
  looked for a `prefill:` line, and the bundle lacked `hf_tokenizer.py` for
  `llm`'s text. After the fixes, E, R and `llm` passed
  (`logs/granite.{E2,R2,llm2}.log`; the first run's logs are kept).
- **One sequence at a time.** vLLM's plugin and llama.cpp's backend serve one
  sequence; a second request queues (llama.cpp L3) or a second client is
  refused (R6, `BUSY`).
- **Sampling on the host.** Each sampled token moves the full logits row
  over the network (§3); on-device Top-k is future work.
- **A device fault ends the session, not the server.** A command error
  (E8, L9) resets the session; a hung list (E11, R7) gives `DEVICE_LOST`
  after 10 s and `sa-llm-server` exits with 3 for a supervisor to restart.
- **The bundles' `VERSION` files** keep an `iree e4a3b0405d` line from the
  3.11 export; the `iree-v3.14 …` lines after it record the 3.14 compile
  of `sa.vmfb` that the board ran.

The board's SD card developed read errors during the run (in desktop and
system files, not in the bundles or the tests; all bundle files read back
cleanly). The board hung once during Llama's teacher run; after a power
cycle, that run and the remaining ones were repeated with the desktop session
stopped, and passed. The hung run's log is kept
(`logs/llama.teacher.hung.log`; its first window had the same PPL, 10.030).

## 7. Provenance

| Item | Built at | Logs (copied back) | Results |
|---|---|---|---|
| Dense bundles `build/deploy_hfgen_{smollm2,gemma,qwen3,llama}c_v314` (`sa.vmfb` on IREE 3.14); on the board as `deploy_hfgen_<m>c_v30` with the engine's `sa-llm-run` | `b94ef63` runtime | `build/release_v3.0/board_v30/` (`progress.txt`, `logs/`, `llm_engine/`, `remote/`, `llama_sa/`) | `results/b94ef63/hfgen_<m>c_v30/d16_100mhz_w128_p6_gemv_np4_pcpi/` |
| Granite `build/deploy_moe_granite24q_v314` (compiled in `build/iree-v3.14.0/granite24q_v314`); on the board as `deploy_moe_granite24q_v30` | `b94ef63` runtime | `build/release_v3.0/board_v30/` (`progress_granite*.txt`, `logs/granite.*`, `granite/`) | `results/b94ef63/moe_granite24q_v30/d16_100mhz_w128_p6_gemv_np4_pcpi/` |
| Host: vLLM, llama.cpp remote, bench | `b94ef63` | `build/release_v3.0/final/host/` (`summary.txt`, `<m>.{bench,L,V}.log`) | |
| Simulator regression | `b94ef63` | `build/release_v3.0/b94ef63/sim/`, `build/release_v3.0/final/sim/`, `final/sim2/` (E after the Granite fixes) | |

Granite on IREE 3.14: 60 / 60 executables on the accelerator; plan A's
RISC-V image byte-equal to the descriptor lists' result; the simulator's
prompt, expected tokens and expected logits byte-identical to v2.4's (IREE
3.11), so the compiler move does not change the model's numerics. Its
argmax agreement with the host model (20 / 28, routing near ties) is as
v2.4 §5 explains.

Board commands, in each bundle as root after `/etc/profile.d/pynq_venv.sh`:
`python3 board_run.py llm` (Granite `llm --decode-only`), `profile 40
--prompt 32 --batch`, `longctx`, `longctx --sweep 64,256,512,1024,2048`
(Gemma `64,128,256,512`), `teacher`. Integration tests:
`compiler/scripts/board_llm_engine.sh`, `board_remote.sh`,
`integrations/llama.cpp-sa/board_llama_sa.sh` on the board;
`integrations/vllm_sa/board_vllm_sa.sh` with `test_vllm_sa.py --bench 40`,
`test_llama_sa.py --endpoint`, `test_vllm_sa.py --lost` on the host.
