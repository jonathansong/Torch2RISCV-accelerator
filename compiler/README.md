# compiler/: the MLIR / IREE compiler for the PYNQ-Z1 accelerator

This directory implements the end-to-end compiler of
[`docs/iree_compiler_plan.md`](../docs/iree_compiler_plan.md): PyTorch → iree-turbine → IREE
(with our `sa` target backend) → descriptor-list executables, run on the board by
an `sa` HAL driver through the command ring.

## Layout

| Path | What | Stage |
|---|---|---|
| `env.sh` | Paths and settings; `source compiler/env.sh` | setup |
| `scripts/fetch_iree_sources.sh` | Adds the compiler's submodules (llvm-project, torch-mlir) to the IREE source tree | setup |
| `scripts/build_iree_compiler.sh` | Builds iree-compile from source with our plugins | setup |
| `scripts/build_sa_runtime.sh` | Builds the IREE runtime with the `sa` HAL driver, `host` or `aarch64` (the KV260; about a minute) | C1 |
| `scripts/deploy_c1.sh` | Stages the C1 board test in `build/deploy_c1` | C1 |
| `scripts/deploy_c2.sh` | Runs the C2 host test and stages the board test in `build/deploy_c2` | C2 |
| `scripts/compile_sa.sh` | Compiles an exported model for the sa device (parameters imported, weights packed, packed parameters exported, dispatch sources dumped) | C3 |
| `scripts/deploy_c3.sh` | Runs the C3 host test and stages the board test in `build/deploy_c3` | C3 |
| `scripts/deploy_c55.sh` | Runs the C5.5 host test on SmolLM2-135M and stages the board test in `build/deploy_c55` | C5.5 |
| `plugins/sa/` | The `sa` HAL target plugin (C++). `dialect/`: the `sahl` (tile) and `sahw` (command) dialects. `transforms/`: the pipeline (sa-to-sahl with the kernel matching of `SahlKernels`, sahl-tile, sahl-plan-memory, sahl-schedule, sahl-expand-kernels (the micro-kernels written out in sahl), sahl-to-sahw: `SahlLower.h` with `SahlLowerGeneric`, sahw-fuse-ve, head split, register assignment), the sahw serializer, the target configuration. `target/`: the `sa` device and backend, the preprocessing passes (weight packing, cheap-producer cloning), `DescList`, `Layout`. `test/`: lit tests (iree-opt + FileCheck). `templates/reference.py`: the Python reference of the linear-layer schedule (test_c2 compares the commands) | C2–C5 |
| `frontend/` | `qllama.py` (the quantized llama, step for step `DeviceModel`), `export.py` (iree-turbine export, compile, compare, dispatch inventory, board bundle), `inventory/` (the dispatch inventories); `qhf.py` (HuggingFace Llama / Qwen3 decoders: config, safetensors, BPE tokenizer, fp32 and quantized models), `export_hf.py` (their export), `synth_hf.py` (random-weight HF models of any shape), `hf_tokenizer.py` (the BPE tokenizer, standard library only: also on the board) | C0, C5.5 |
| `runtime/` | `sa/`: the `sa` HAL driver (C; IREE external HAL driver) with `board` and `sim` transports; its own device and command buffer (C4) record a command buffer's dispatches and build one descriptor list per command buffer. `tools/`: sa-desc writer / reader (`sadesc.py`, format versions 1–3), the C1 test executable (`make_test_exec.py`). `test/`: `sa_hal_test.c` (HAL API test), `board_launcher.py` (PYNQ side on the board) | C1 |
| `sim/` | `sa_sim_server.py` (the `sim` transport's device: `llm/sa_funcsim.py` on a shared-memory DDR), `sa_board_emu.py` (rt_fw's ring emulated on the host, for the `board` transport) | C1 |
| `tests/` | `test_c2.py` / `test_c3.py` / `test_c5.py` / `test_c55.py` (host), `board_c2.py` / `board_llm.py` / `board_generate.py` (interactive, `--chat`) / `board_profile.py` / `board_teacher.py` / `board_longctx.py` / `board_run.py` (board), `stage_model_json.py` (`model.json` for `board_generate.py`); `oracle.py` (reference interpreter of dispatch IR with the device's numerics), `dispatch_check.py` (per-dispatch differential test), `summarize.py` | C2– |

## Environment

The IREE revision is fixed: **v3.14.0 (`5332c68297`)** since 2026-12, plus the
local patches `compiler/patches/iree` (0003, 0004, 0006). Everything lives under
`$IREE_ROOT`, default `build/iree-v3.14.0/` (git-ignored; `compiler/env.sh`).
`build/iree/` holds the trees of the earlier pin, e4a3b0405d (IREE 3.11.0, the
version of level L0, `iree-sa/l0`), where the release bundles up to v2.4 were
built; `IREE_ROOT=$PWD/build/iree` selects it.

| What | Where (default) | Used for |
|---|---|---|
| IREE source | `$IREE_ROOT/src` | the compiler and runtime builds (`fetch_iree_sources.sh`: IREE at the tag, the patches, llvm-project and torch-mlir) |
| Python venv | `$IREE_ROOT/venv`: torch 2.14 (CPU), iree-turbine 3.9, iree-base-compiler / runtime 3.14 | the frontend (C0), oracle, tests |
| Compiler build | `$IREE_ROOT/build-compiler` | `iree-compile` with the `sa` plugin |
| Runtime builds | `$IREE_ROOT/build-sa-host`, `$IREE_ROOT/build-sa-aarch64` | `sa-llm-run`, `sa_hal_test` (host sim, KV260) |

Host tools: cmake ≥ 3.28, ninja, clang / clang++ / lld 18, ccache, git.

### Steps

```sh
source compiler/env.sh
compiler/scripts/fetch_iree_sources.sh                 # ~2-3 GB, a few minutes
compiler/scripts/build_iree_compiler.sh --configure    # fast: checks the CMake setup and the plugin
compiler/scripts/build_iree_compiler.sh                # long (1-2 h at 4 jobs): run it in your own terminal
```

At the end the script prints `iree-compile --iree-hal-list-target-backends`,
and the list must contain `sa`.

**What the build contains, and why it is kept small.** This machine has
15 GB of RAM and little free disk, so the build is cut down:
- Release build without debug information or assertions;
- input: torch only;
- target backends: `sa` plus `vmvx`. Compile-time constant evaluation runs on
  the `local` device with its host backend, which is then `vmvx`;
- without `llvm-cpu`, neither clang nor lld is built, and LLVM builds only
  the X86 code generator;
- `-j 4`, and one link at a time.

For mixed CPU and accelerator execution, set `SA_WITH_LLVM_CPU=1`. This
enables llvm-cpu for X86 and ARM and makes the build much larger. CPU-only
compiles for the board keep using the pip `iree-compile`.

**Disk space.** The build script refuses to start with less than 20 GB free
(set `SA_FORCE=1` to override). The sources take about 3 GB and the build
directory about 10–15 GB. ccache is capped at 8 GB.

## Status

- **PYNQ-Z1 frozen** (2026-10-04, tag `v1.0-pynq-z1`, docs/iree_compiler_plan.md
  §8.21): `scripts/deploy_z1_freeze.sh` stages every board test in
  `build/deploy_z1` (bwtest, c3, c55, c6p stories / smollm2, the generic
  hfgen), `tests/board_regress.py` runs them on the board (all bit-exact),
  `tests/make_z1_baselines.py` (`pynq-z1` branch) wrote `tests/baselines/pynq-z1/` (golden
  manifest, dispatch checks, token sequences, `perf.md`, `z1_profile.md`).
  Profiling with the unit's event counters: `SA_PROFILE=1
  SA_PROFILE_PERF=<file>` (board: each list with `RT_F_PERF`, the counters
  summed per export into a CSV), `tests/z1_profile.py` splits the cycles per
  dispatch type into loads (and their floor), EX, VE / SFU, ST, fixed overhead
  and overlap. Further work goes on with the KV260 (docs/kv260_upgrade_plan.md):
  `deploy_z1_freeze.sh --board kv260` stages the same regression with the
  aarch64 runtime and a KV260 overlay (`SA_KV260_CONFIG`, into
  `build/deploy_kv260_<config>`), `tests/compare_z1_baselines.py` compares
  the board's tokens with the Z1 baselines. K1a (50 MHz) and K1b (100 MHz)
  pass with identical tokens; at 100 MHz stories15M runs at 35.4 tok/s and
  SmolLM2-135M at 4.4 tok/s (boards/kv260/README.md). With the four-port
  streaming GEMV (`--iree-sa-gemv-ports 4`, configuration
  `d16_100mhz_w128_p6_gemv_np4`, docs/k2b_gemv_design.md) decode reaches
  Qwen3-0.6B 6.28 tok/s, SmolLM2-135M 17.0 tok/s, bit-exact with the sim.
- Setup: the frontend Python environment is checked. A turbine export of a
  small torch model (matmul + softmax), compiled with the pip `iree-compile`,
  matches torch.
- **iree-compile built from source** (2026-09-27): 5,261 build steps, 2 h
  20 min at 4 jobs (533 CPU-min). The build directory is 1.8 GB; the
  object files mostly live in ccache. `--iree-hal-list-target-backends`
  shows `sa`, `vmvx`, `vmvx-inline`.
  - With `--iree-hal-target-device=sa`, the C0 module runs the whole
    pipeline and every dispatch stops in the sa backend's
    `serializeExecutable` with the intended "not implemented yet (stage C2)"
    error. So registration, the device-to-backend wiring and serialization
    all work.
- The `sa` plugin registers `#hal.device.target<"sa">` and
  `#hal.executable.target<"sa", "sa-desc-v1", {d = 8}>` (option
  `--iree-sa-d`). Since C3 it compiles every dispatch of stories15M
  (`--iree-sa-allow-unsupported` turns missing templates into warnings, for
  development).
  Rebuilding iree-compile after plugin changes: `cmake --build
  $IREE_BUILD -j 4 --target iree-compile` (a few minutes with ccache).
- **C0 done** (docs/iree_compiler_plan.md §3.5):
  - stories15M exports with a dynamic attention length and the KV cache as
    mutable globals;
  - compiled with llvm-cpu, 12 steps match eager to 4e-7 and `DeviceModel`
    argmax 12/12;
  - the armv7 build passes on the board (two single-step cases);
  - the dispatch inventory is in `frontend/inventory/`: 241 calls and 65
    executables per token.

  ```sh
  python3 compiler/frontend/export.py --out build/c0/stories15M          # (the PYNQ-Z1 board bundle, --armv7: pynq-z1 branch)
  ```
- **C1 done** (docs/iree_compiler_plan.md §5.7): the `sa` HAL driver runs
  hand-built sa-desc-v1 executables through the plain IREE HAL API,
  bit-exact on sim, on the host ring emulation and on the board; device errors
  come back as failed submissions with the decoded status.

  ```sh
  compiler/scripts/build_sa_runtime.sh host
  python3 compiler/runtime/tools/make_test_exec.py --d 8 --out build/c1/d8
  python3 compiler/sim/sa_sim_server.py --d 8 --once &            # sim transport
  $IREE_ROOT/build-sa-host/runtime/plugins/hal/drivers/sa/sa_hal_test build/c1/d8
  python3 compiler/sim/sa_board_emu.py --d 8 -- $IREE_ROOT/build-sa-host/runtime/plugins/hal/drivers/sa/sa_hal_test build/c1/d8
  compiler/scripts/deploy_c1.sh     # board: python3 board_launcher.py -- ./sa_hal_test test_d8 1000
  ```
- **C2 done** (docs/iree_compiler_plan.md §6.7): torch int8 linear layers
  compile with the sa plugin (weights packed at compile time by
  `iree-sa-pack-linear-weights` + const-eval, exported to a new parameter
  archive; templates byte-identical to the Python reference) and run with
  `iree-run-module --device=sa`, bit-exact with `DeviceModel.linear` on sim
  (D = 8, 16) and on the board.

  ```sh
  python3 compiler/tests/test_c2.py [--d 16]       # host: export, compile, check, run on sim
  compiler/scripts/deploy_c2.sh                     # board: python3 board_c2.py
  ```
- **C3 done** (docs/iree_compiler_plan.md §6.9): the whole stories15M compiled
  by IREE for the sa device; every dispatch bit-exact with its IR (oracle) and
  the logits of every step bit-exact with DeviceModel(SfuExact) on sim and on
  the board, where the generated text equals the hand-written L5 path
  (12.6 tok/s).

  ```sh
  python3 compiler/tests/test_c3.py [--generate 8]    # export, compile, per-dispatch check, sim run
  compiler/scripts/deploy_c3.sh                       # board: python3 board_llm.py
  ```
- **C4 partly done, on hold** (docs/iree_compiler_plan.md §7.1): dynamic
  attention length, aggressive fusion (200 dispatches per token), uniform
  values computed once, one descriptor list per command buffer, and a list
  scheduler in the driver (chunk-0 weight prefetch inside earlier dispatches,
  FENCE masks from DDR read/write conflicts; sa-desc v3). Board: 2.591M
  cycles per token, 17.7 tok/s, bit-exact; the hand path is 2.294M (target
  within 10%: the SiLU / quantization fusion is deferred until after C5).

  ```sh
  python3 compiler/tests/test_c3.py --skip-export --out build/c4/fuse
  compiler/scripts/deploy_c3.sh --skip-export --out build/c4/fuse
  # board: python3 board_llm.py; python3 board_profile.py 40 [--batch] [NAME=VALUE...]
  ```
  Environment: `SA_PROFILE=1` (one list per dispatch, per-export cycles),
  `SA_PROFILE=batch` (per list), `SA_NO_BATCH=1` (one list per dispatch, to
  find a failing dispatch).
- **C5 done** (docs/iree_compiler_plan.md §8): the code generator is an
  MLIR pipeline (`plugins/sa/transforms/`): IREE bufferization, `iree-sa-to-sahl`
  (explicit DDR traffic, the `sahl` dialect), `iree-sahl-to-sahw` (local
  memory, one single-stage VE per operation, reductions, gathers, masks,
  dynamic lengths, contractions), `iree-sahw-fuse-ve`, `iree-sahw-split-head`,
  `iree-sahw-assign-registers`, the `sahw` serializer. The linear layer and
  attention are micro-kernels (`--iree-sa-ukernels=all|none|linear,attention`);
  without them a generic contraction lowering compiles everything.
  **C5.0–C5.4 done**: stories15M compiles with and without micro-kernels,
  bit-exact on sim and on the board (2.589M cycles / token with, 4.396M
  without); the hardware parameters come from the executable target
  configuration.
  **C5.5**: HuggingFace decoders with no model-specific code. SmolLM2-135M
  (30 layers, GQA 9/3) compiles to 230 dispatches, all bit-exact against the
  oracle, and runs end to end on sim (argmax equal to the eager quantized
  model with the device's EXP / RECIP / RSQRT); Qwen3-0.6B truncated to 2
  layers (QK-norm, head_dim 128, GQA 16/8) likewise on sim. SmolLM2 on the
  board: bit-exact with the sim, 2.23 tok/s; both models also generate
  interactively on the board (`board_generate.py`). The device window
  is configurable (`--mb`; SmolLM2 needs 160.5 MB: parameter loads read
  straight into device memory, `sa-llm-run` prints the peak).
- **Generic frontend in progress** (docs/iree_compiler_plan.md §8.16): an
  unmodified HuggingFace decoder (transformers' modeling code) exported by
  `frontend/hf_generic.py` (a static KV cache written at the input positions;
  torch.export -> functional ATen -> iree-turbine) and run with
  `sa-llm-run --abi=hf`. The rewrites are generic (by module type and
  transformers' AttentionInterface): W8A8 (`QLinear`, `QEmbedding`), RoPE
  tables and the pair swap, RMSNorm as the device computes it, an int8 KV
  cache and the sa attention. Prefill + decode (plan §8.19): `prefill` /
  `prefill_kv` exported with decode in one module; on sim bit-exact with
  decode only for SmolLM2 and Qwen3-0.6B (2 layers, unchanged code), and
  SmolLM2 on the board bit-exact with the sim (prefill 3.18 tok/s, decode
  1.87 tok/s, ~19% slower than the hand-written path, which merges q / k / v
  and gate / up into one linear layer each; every large linear layer now
  runs on the linear micro-kernel near its weight-read bound; plan §8.19). Decode
  runs entirely on the accelerator; SmolLM2 has 794 executables on the
  accelerator and 2 on the host (prefill only); the device keeps the torch
  W8A8 model's quality (SmolLM2 34/40 teacher-forced top-1 agreement with
  plain HF fp32, as the torch W8A8 model; Qwen3's W8A8 quality is a
  quantization item of its own, C6.2). Two IREE fixes (both in
  `MergeIndexSwitchPattern`) are applied from `compiler/patches/iree/` by
  `fetch_iree_sources.sh`. Next (plan §8.17):
  micro-kernels expanded at the sahl level, memory planning with lifetimes.
  Since then (docs/generality_implementation_plan.md §13.2): Qwen3-0.6B,
  SmolLM2-135M, Llama-3.2-1B and Gemma-3-270M run whole on the board through
  this path, 100% of the dispatches on the accelerator, bit-exact with the sim;
  the attention probabilities are quantized unnormalized and renormalized by
  their int8 sum (qsum, §12.4: board KL -14..-31% at unchanged speed).
  Board (four-port overlay `d16_100mhz_w128_p6_gemv_np4`), decode / prefill
  tok/s and board teacher-forcing PPL (fp32): SmolLM2-135M 22.12 / 60.50,
  28.26 (26.98); Gemma-3-270M 14.95 / 62.62, 142.83 (123.76); Qwen3-0.6B
  6.96 / 20.79, 39.68 (39.21); Llama-3.2-1B 4.04 / 15.07, 23.20 (22.77).
  Tools of the generality plan (all under `tests/` unless noted):
  `test_hf_generic.py` (`--quant --rope --attn --prefill 16 [--prefill-all]
  --kv-channel k --kv-calib FILE:1024 [--max-len T] [--layers N]
  [--board-bundle DIR]`; needs `SA_D=16 SA_GEMV_PORTS=4`; `--skip-export`
  also skips the compile, so large models are compiled with
  `scripts/compile_sa.sh` on their own, which reads the export's
  `compile_flags.txt`, e.g. `--iree-sa-max-dynamic=<T>` for `--max-len` above
  256); `HFGEN_TAG=<tag> HFGEN_BUNDLE=<bundle> scripts/deploy_hfgen.sh`;
  `frontend/ct_import.py` (compressed-tensors W8A8 checkpoints);
  `quality_eval.py` (host quality, 2048 WikiText-2 tokens);
  `board_quality.py prep / sim / score` with `board_teacher.py` on the board
  (teacher forcing, prefill_all or `--decode` step by step when prefill_all
  does not fit, Llama-1B); `dispatch_stats.py` (per-dispatch-class time and
  MACs from a profile CSV); `mem_preflight.py [--t T] [--packed
  sa_packed.irpa]` (device memory against the 1280 MiB pool);
  `perf_model.py` (`--whatif`). Context length: decode attention goes over T
  in blocks (C6.5, docs/iree_compiler_plan.md §8.22); checked on the sim up
  to T = 512 for Gemma (its sliding window) and 2048 for Qwen3 (C6.5b: row
  pieces over dynamic-length rows; `tests/test_long_context.py`, run_tests.sh
  `longctx` / `longctxq` / `longctxq2k`; a 1104-token Qwen3 prompt end to end).
  Board check of long contexts: `scripts/deploy_longctx.sh qwen3|gemma` (the
  whole model at 2048 / 512 with teacher-forcing windows of that length), then
  on the board `board_longctx.py` (prefill vs decode only over a prompt of the
  context length, PPL by position against fp32) and `board_teacher.py` (the
  logits streamed through a FIFO).
  Interactive generation on the board for these bundles: `board_generate.py
  [--chat]` with `model.json` (`tests/stage_model_json.py`, written by
  `--board-bundle`): multi-turn chat in the model's template (Llama-3.2-1B-
  Instruct; Qwen3 with the built-in ChatML format), `/new` starts over.

  ```sh
  compiler/scripts/run_tests.sh -m 14G hfgen          # test_hf_generic.py (sim)
  compiler/scripts/run_tests.sh -m 12G '$SA_PY -u compiler/tests/test_hf_generic.py --model build/llm_cache/SmolLM2-135M --out build/hfgen/smollm2_p8 --quant --rope --attn --prefill 8 --mb 400'
  compiler/scripts/deploy_hfgen.sh                     # board bundle build/deploy_hfgen (board_llm.py)
  #   board: python3 board_generate.py --chat --max-new 128   (multi-turn chat: Llama-3.2-1B-Instruct, Qwen3; /new, q)
  compiler/scripts/deploy_longctx.sh qwen3             # long context: build/deploy_hfgen_qwen3_lc2048 (hours, MemoryMax=10G)
  #   board: python3 board_longctx.py; python3 board_teacher.py
  ```

  Every bundle carries `VERSION` (commit, overlay, compiler, run parameters).
  On the board, `python3 board_run.py llm|teacher|profile|generate [args]`
  runs the script and files its log and outputs under
  `results/<commit>/<test>/<overlay>/<mode>/` (docs/generality_implementation_plan.md §4).

- **Host fallback done** (docs/iree_compiler_plan.md §8.15): a dispatch the
  sa backend cannot compile runs on the ARM host (IREE's VMVX, no LLVM
  toolchain needed), the rest on the accelerator, in one command buffer.
  `compile_sa.sh` turns it on by default (`SA_HOST_FALLBACK=0` turns it off):
  every dispatch also gets a VMVX variant, an unsupported one a false
  condition on its sa variant. The sa driver registers IREE's VMVX loader and
  runs such dispatches on the host after the queued descriptor list;
  `SA_STATS=1` prints the split. Verified on sim: tanh (host) + exp
  (accelerator), and stories15M with every decode linear layer forced to the
  host (`--iree-sa-host-dispatches=matvec`): logits bit-exact with the
  accelerator-only build.

  ```sh
  compiler/scripts/run_tests.sh fallback             # test_fallback.py (sim)
  ```

- **Per-layer executables merged by default** (docs/riscv_backend_design.md
  §9.11): `compile_sa.sh` passes `--iree-flow-enable-executable-generalization`
  (IREE patch `compiler/patches/iree/0003`). Executables that differ only in
  constants (a layer's KV cache offset, a quantization scale) become one, with
  those values as push constants: Qwen3-0.6B 1132 → 1051 executables, a decode
  step's rv32 code 288 → 34 KB, outputs bit-exact. `SA_GENERALIZE=0` compiles
  one executable per layer as before.

- **Cross-operator fusion on by default** (docs/fusion_design.md, 2026-10-17..20,
  all accepted on the board, bit-exact): decode's SwiGLU (`--iree-sa-fuse-ffn`,
  kernel `ffn`), decode's attention (`--iree-sa-fuse-attn`, region pass
  `FormAttnRegions.cpp` after IREE's region formation, kernel `attn_layer`) and a
  prefill chunk's attention (`--iree-sa-fuse-attn-chunk`, kernel `attn_chunk`:
  16 rows a dispatch, the cache in blocks of 64 keys, two passes, an arithmetic
  causal mask). `compile_sa.sh` passes all three; `SA_FUSE_FFN=0`,
  `SA_FUSE_ATTN=0`, `SA_FUSE_ATTN_CHUNK=0` turn them off.

- **C8 done** (docs/iree_compiler_plan.md §8.14): the code generator's
  decisions are passes with lit tests, visible in the IR: `iree-sa-to-sahl`
  groups each micro-kernel / generic contraction into a `sahl.kernel` and
  marks each gather's form (`sahl.gather "row" | "scalar" | "packed" |
  "swap"`), the to_i8 chain (`sahl.to_i8`) and the KV write
  (`sahl.scatter`); `iree-sahl-tile` splits element-wise dispatches too large
  for ACC into pieces (`sahl.scope`); `iree-sahl-plan-memory` places each local
  buffer (`sa.mem`, `sa.layout`); `iree-sahl-schedule` chooses the linear
  kernels' chunks; `iree-sahl-to-sahw` only translates (541 lines, plus
  `SahlLowerGeneric.cpp` and `SahlLowerKernels.cpp`; it was 3052). Every step
  kept all 3962 corpus dispatches byte-identical. `--iree-sa-ukernels=none`
  now compiles every dispatch of all models (prefill's linear layers through
  the generic contraction, bit-exact with the oracle and on sim).

- **Micro-kernels in sahl** (docs/iree_compiler_plan.md §8.20):
  `iree-sahl-expand-kernels` writes the linear (decode, prefill rows),
  attention and generic contraction (static, dynamic K / N) kernels out as
  `sahl` operations: `sahl.strip` (A strips), `sahl.mma` (EX),
  `sahl.transpose`, `sahl.bcast`, `sahl.loop` (LOOP_END, `sa.advance`),
  `sahl.claim_spad`, `sahl.cursor_reset` (the row cursor for rows of a
  dynamic length, `sa.cursor` / `sa.cursor_step`), `sahl.scope {keep,
  spad_from}`, placed buffers (`sa.word`, `sa.bank`). The kernel lowering
  (`SahlLowerKernels.cpp`) is gone; a `sahl.kernel` left over is an error
  (the dispatch runs on the host). All 4002 corpus dispatches are the same
  (`golden.py` compares BASE / setup PARAM registers by their setup
  expressions, since the expansion creates them in another order);
  `SA_EXPAND_STATS=1` reports kernels the expansion leaves (none in the corpus).

- **C6 in progress** (docs/iree_compiler_plan.md §8.12: models of the
  Qwen3-0.6B / Llama-3.2-1B class, for larger boards; sim here). Done: the
  target configuration cross-check (`--iree-sa-spad-kb`, `--iree-sa-acc-kb`;
  the functional simulator and `dispatch_check.py` take D and the memory
  sizes from each dispatch's target; stories15M bit-exact for D = 16 and
  larger SPAD / ACC) and K blocks (a contraction whose K exceeds one bank, one
  DMA row or the strip's source range accumulates K blocks in ACC); also
  DMAs beyond 64 KB and element-wise dispatches too large for ACC (lowered in
  pieces). A random-weight model with K = 16384 is bit-exact per dispatch and
  end to end. C6.0: the embedding shared with the classifier is stored once
  (its gather reads the packed classifier weights): SmolLM2 peaks at 133.6 MB
  (window 144 MB), Qwen3 no longer carries a 155 MB copy. C6.1: Qwen3-0.6B,
  all 28 layers, with no compiler change: 276 dispatches bit-exact at
  T = 16 / 80 / 256, end to end on sim with the eager model's argmax (first
  step within 2e-6), "Once upon a time, there was a man" (587 MB of device
  memory, 24 s per token on the sim). C6.P (§8.13): a whole LLM compiled
  with prefill and decode. The module has `main` (decode), `prefill`
  (M = 8 prompt tokens per call; the linear layers run M rows on the D x D
  array, `linearRows` with the next chunk's weights prefetched) and
  `prefill_kv` (the same without the classifier, for all chunks but the
  last), sharing the packed weights and the KV cache. Both models on the
  board: prefill + decode bit-exact with the sim, a prompt token costs
  12 ms (stories15M, decode 57 ms) and 105 ms (SmolLM2, decode 456 ms).
  M = 16 is only 1.7% better (the linear layers are already near the array
  limit); what is left is the fp32 SFU latency in SiLU (a hardware option,
  P6, is written up and deferred). Next: C6.2 (quantization quality: the
  W8A8 Qwen3 agrees with fp32 on 5/8 top-1).

  ```sh
  compiler/scripts/deploy_c6p.sh stories|smollm2 [M]   # export with prefill, compile, --check, sim prefill vs decode-only, bundle build/deploy_c6p_<model>_m<M>
  # board: python3 board_llm.py [--decode-only]; python3 board_generate.py; python3 board_profile.py 66 --prompt 64
  ```

  ```sh
  compiler/scripts/run_tests.sh -m 10G qwen3export qwen3   # C6.1 (from your own terminal)
  ```

  ```sh
  compiler/scripts/run_tests.sh golden               # C8 guard: pass lit tests + the golden corpus (3962 dispatches) byte for byte, ~30 s
  python3 compiler/tests/test_c5.py                  # lit, both configurations, dispatch_check at T = 16, 80, 256
  python3 compiler/tests/test_c5.py --configs        # + other hardware (D = 16, larger SPAD / ACC: --iree-sa-d / -spad-kb / -acc-kb)
  compiler/scripts/run_tests.sh -j 1 smollm2 qwen3l2 c5cfg   # long runs: a bounded number of jobs, a log each (build/c6/logs)
  python3 compiler/frontend/export_hf.py --model build/llm_cache/SmolLM2-135M --out build/c55/smollm2
  python3 compiler/tests/test_c55.py --model build/llm_cache/SmolLM2-135M --out build/c55/smollm2 --check
  compiler/scripts/deploy_c55.sh                     # board: python3 board_llm.py (window 144 MB; the board needs cma=320M in uEnv.txt, see the plan §8.7)
  # interactive generation on the board (either bundle: deploy_c3 = stories15M, deploy_c55 = SmolLM2-135M):
  #   python3 board_generate.py [--max-new 64] [--prompt "..."]   (a prompt per line; tokens printed as they come)
  python3 compiler/frontend/export_hf.py --model build/llm_cache/Qwen3-0.6B --out build/c55/qwen3_l2 --layers 2
  python3 compiler/tests/test_c55.py --model build/llm_cache/Qwen3-0.6B --out build/c55/qwen3_l2 --check --mb 384
  # a synthetic model beyond this board's shapes (K = 16384: K blocks; 64 KB vectors: pieces)
  python3 compiler/frontend/synth_hf.py --out build/llm_cache/synth-k16k --tokenizer build/llm_cache/SmolLM2-135M
  python3 compiler/frontend/export_hf.py --model build/llm_cache/synth-k16k --out build/c6/k16k
  python3 compiler/tests/test_c55.py --model build/llm_cache/synth-k16k --out build/c6/k16k --check --mb 64
  python3 compiler/runtime/tools/sadis.py <file.sadesc>   # disassembler
  $IREE_BUILD/llvm-project/bin/llvm-lit -v compiler/plugins/sa/test
  ```
- **C7 RISC-V backend done** (2026-10-16, docs/riscv_backend_design.md; all on
  the board for Gemma-3, Qwen3 and Llama-3.2, bit-exact):
  - plan B: the decode loop on the PicoRV32 (`sa-llm-run --rvsched`);
  - plan A: every dispatch as generated rv32 code (`--iree-sa-emit-riscv=<dir>` for
    the portable `.ll`, `--iree-sa-riscv` for the code embedded in `sa.vmfb`;
    runtime `SA_RV=<dir>|embedded`);
  - R5: an llvm-cpu kernel on the core (`SA_R5`);
  - the code-size and performance-counter analysis;
  - one executable per kernel instead of one per layer (on by default, see above).

  ```sh
  compiler/scripts/build_iree_compiler.sh                # with SA_WITH_RISCV=1: llvm-cpu + the RISC-V target (S4, R5)
  python3 compiler/tests/rv_equiv.py <sa_sources> --flags=--iree-sa-max-dynamic=2048   # plan A: PCPI streams = descriptor templates
  python3 compiler/tests/rv_image.py <ll dir> --out <dir>/rv                          # S2 image (rvcode.bin, rvcode_host.so)
  compiler/scripts/deploy_rvsched.sh / deploy_rvcode.sh / deploy_rvembed.sh / deploy_r5.sh <deploy dir> ...
  compiler/tests/test_r5.sh                              # R5 on the sim: tokens identical in the ARM / core / core + R5 loops
  python3 compiler/tests/rv_codesize.py <sa.vmfb with code> <profile.csv> --layers 28   # §8: working set per step
  python3 compiler/tests/rv_perf.py <dir with rvperf_*.csv>                           # §9.10: counters (board_run.py rvperf)
  # board: python3 board_run.py rvsched [--rv [--embedded]] [--r5] | rvcode [--embedded] | rvperf
  ```
