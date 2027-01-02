# Torch2RISCV-accelerator: working rules and context

PyTorch / HuggingFace LLMs compiled by IREE with this repository's `sa` backend
plugin for a systolic-array accelerator on the AMD Kria KV260 (ARM host,
PicoRV32 control core). Start with `README.md`, then
[`docs/iree_compiler_plan.md`](docs/iree_compiler_plan.md) (the compiler) and
[`docs/fusion_design.md`](docs/fusion_design.md) (the current work).

## How to work with the user

- **Reply in Chinese.** Code, comments, commit messages and committed docs in English.
- **Vivado** (2024.1, `/home/jon/Projects/Vivado2024/Vivado/2024.1`, the default of
  `boards/kv260/scripts/build_bitstream.sh`): you may run builds yourself (allowed
  2026-12-21), one at a time, detached, with `KV260_BUILD_MEM=20G`; check first that no
  other Vivado runs. xsim / iverilog are fine.
- **Long builds** (a full IREE / LLVM build): give the command; the user runs it.
  Incremental builds you may run yourself.
- **Memory**: the machine has 32 GB of RAM; big jobs (iree-compile of a full model,
  the sim, golden, incremental builds) need no memory cap and may run directly.
  To run one detached, use
  `systemd-run --user --unit=<name> --working-directory=$PWD ...`:
  systemd-run expands `$VAR` itself (put loops in a script file); `--wait` does
  not pipe stdout (redirect to a log in the script); its environment is not the
  shell's (PATH, conda): pass what is needed with `-E NAME=value`. A unit name
  used before needs `systemctl --user reset-failed <name>`.
- **The board**: `ubuntu@10.42.0.2` (KV260), reachable by ssh key
  (`ssh -o BatchMode=yes ubuntu@10.42.0.2`): copy bundles with rsync, run the tests
  and copy the results back yourself (into `build/deploy_*/results`). sudo asks for a
  password the user gives; never write it into files. Tests as root need
  `source /etc/profile.d/pynq_venv.sh` (and `xrt_setup.sh`) first, as
  `run_board_tests.sh` does, and `/home/ubuntu` paths (`~` is `/root` under sudo).
  Ask before reboots or changes to the boot configuration.
- **Git**: commit after verification, never rewrite history, **push only when the
  user asks**. End commit messages with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Upstream PRs** (IREE: iree-org/iree #25037, #25038, #25059 from the fork
  `jonathansong/iree`, clone `/home/jon/Projects/iree-pr-work`): the DCO
  `Signed-off-by` is the user's own (`! git commit --amend -s`); you push after.
- **Docs**: `docs/*.md` in English are canonical and committed; the `*.zh.md`
  copies are local and not updated. `docs/results_v2.2.md`, `docs/results_v2.3.md`,
  `docs/results_v2.4.md`, `docs/results_v3.0.md` and `docs/results_v3.1.md` are frozen release records.
- **Leave alone**: `.vscode/`, the untracked `compiler/patches/iree-pr1/2/3`,
  `Hummingbird.pdf`; the sibling repo `../triton-kv260` (another session's project).
- **Before deleting or overwriting** anything under `build/`, check that no build
  or job is running there (`pgrep -af 'iree-compile|ninja|sa_sim_server|vivado'`),
  and use explicit absolute paths. Board results copied back live inside the
  bundle directories (`build/deploy_*/results`): do not delete them when
  rebuilding a bundle.

## Environment

- `source compiler/env.sh`; Python is `build/iree-v3.14.0/venv/bin/python` (`$SA_PY`).
- The board's configuration: `SA_D=16 SA_GEMV_PORTS=4` (test scripts default to
  D = 8 otherwise).
- IREE v3.14.0 (`5332c68297`, since 2026-12) under `IREE_ROOT=build/iree-v3.14.0`:
  sources `src` (plus `compiler/patches/iree/0003`, `0004`, `0006`, applied by
  `compiler/scripts/fetch_iree_sources.sh`; there as commits on branch
  `sa-patches`), build `build-compiler`, runtimes `build-sa-host` /
  `build-sa-aarch64`, venv `venv`. Incremental build of the compiler after a
  plugin change: `cmake --build $IREE_BUILD -j 4 --target iree-compile iree-opt`.
  `build/iree` is the earlier pin
  (3.11, `e4a3b0405d`): the release bundles up to v2.4 were built there.
- Compile a model: `compiler/scripts/compile_sa.sh <dir>` (defaults: executable
  generalization, SwiGLU, decode-attention and prefill-chunk fusion on, and with
  `--iree-sa-form-moe` one dispatch per decode MoE layer (Top-k, k > 2);
  `SA_FUSE_FFN=0`, `SA_FUSE_ATTN=0`, `SA_FUSE_ATTN_CHUNK=0`, `SA_FUSE_MOE=0`,
  `SA_GENERALIZE=0` turn them off). The chunk kernel needs an export from `hf_generic` of 2026-10-19 on
  (an earlier export's prefill rows stay unfused). The export packs the K cache by
  default at `SA_D=16` with GEMV ports, for one sequence and for `--slots` up to 4
  (`SA_K_PACKED` auto; `0` off, `1` forces it; `docs/long_context_attention.md` §6.1).
  With `--slots`, `decodeS` takes a `valid` per row (`SA_ROW_VALID=0`: one, unpacked K;
  `docs/two_sequence_serving_design.md`). The calibrated KV scales are cached in
  `build/kv_scales` (keyed by checkpoint, layers, rope, max_len, tokens, channel;
  `SA_KV_CACHE=0` recalibrates); each export also writes its `kv_scales.npy`.
  A compiler-only change needs no new export: recompile the same directory.

## Verification (before every commit that touches the compiler)

- Lit: `$IREE_BUILD/llvm-project/bin/llvm-lit compiler/plugins/sa/test/`.
- Golden guard: `compiler/scripts/run_tests.sh golden` (lit, then
  `compiler/tests/golden.py`: the recorded dispatch corpus must compile to the same
  bytes). A deliberate codegen change: check which cases change, verify them, then
  `golden.py --record -j 4`.
- Per dispatch: `compiler/tests/dispatch_check.py <sources> <binaries> --t T [--dirty] [--pos 0]`
  (the oracle against the functional simulator; test T at block boundaries and
  `--pos 0`, rows with one key unmasked).
- End to end on the sim: `sa-llm-run` against `compiler/sim/sa_sim_server.py`;
  logits compared byte for byte with the unfused build (the fusions are bit-exact).
- Speed: `compiler/tests/perf_model.py` on traces (`--trace` of the sim server),
  calibrations in `build/perfmodel/*_cal.json`.
- Board: `run_board_tests.sh <names>` on the board (copy the current
  `compiler/scripts/run_board_tests.sh` there when it changed); rerunning a bundle
  name that passed before needs `sudo REDO=1 bash run_board_tests.sh ...`.

## Where the work stands

- Releases (frozen records): `v2.2.1-kv260` (`docs/results_v2.2.md`), `v2.3-kv260`
  (`docs/results_v2.3.md`, fusions on), `v2.4-kv260` (`docs/results_v2.4.md`, Granite MoE),
  `v3.0-kv260` (`docs/results_v3.0.md`, llama.cpp / vLLM serving, IREE v3.14),
  `v3.1-kv260` (`docs/results_v3.1.md`, read bridge, MR = 2 GEMV, core local memory, overlay
  `..._pn_lm128_pcpi_rp`); branches `kv260-v2.x`, `kv260-v3.0`, `kv260-v3.1`. Board bundles of
  record (v3.1): `build/deploy_hfgen_*c_v31`, `build/deploy_moe_granite24q_v31`,
  `build/deploy_g4_{qwen3,llama}_v31` (same names on the board). v3.0:
  `build/deploy_hfgen_*c_v314`, `build/deploy_moe_granite24q_v314` (on the board as
  `*_v30`, with the engine's `sa-llm-run`); up to v2.4: `build/deploy_hfgen_*c_pcpi`,
  `build/deploy_moe_granite24{,q}`. The board's u-dma-buf pool is 1536 MiB.
- Serving: the engine `libsa_llm` (`compiler/runtime`), `sa-llm-server` /
  `libsa_llm_remote.so`, `integrations/llama.cpp-sa`, `integrations/vllm_sa`; design in
  `integrations/llama_vllm_framework_integration.en.md`. Its tests: E
  (`compiler/tests/test_llm_engine.py`), R (`test_remote.py`), L
  (`integrations/llama.cpp-sa/test_llama_sa.py`), V (`integrations/vllm_sa/test_vllm_sa.py`),
  the sampler (`pytest integrations/vllm_sa/test_sampling.py`); the board scripts
  `board_llm_engine.sh`, `board_remote.sh`, `board_llama_sa.sh`, `board_vllm_sa.sh`.
- Design records: `docs/fusion_design.md` (fusion, closed), `docs/moe_native_lowering_design.md`
  (MoE), `docs/moe_small_items_design.md` (MoE decode: T1, K0–K3 done, Granite 61.3 ms per step; T2 optional), `docs/moe_prefill_design.md` (MoE prefill, closed 2027-01-02: G0–G5 done, Granite's prefill on the board bit-exact at 24 / 32 / 128 tokens, 26.1 tok/s, TTFT 1.62× decoding the prompt; board bundle `build/deploy_moe_g5_p16`), `docs/local_memory_planning.md` (deferred), `docs/fp16_gemv_design.md` (FP16 GEMV), `docs/device_argmax_design.md` (greedy decoding on the device: argmax in lm_head's epilogue, stages A1–A6, in progress).
- MoE on the sim needs `SA_RV=<dir with rvcode_host.so> SA_RV_ONLY=rv_only` (the Top-k is
  embedded RISC-V code, run whatever `SA_RV` says on the board).
- Two sequences in serving: done (P1–P5, `docs/two_sequence_serving_design.md` §8; board
  bundles `build/deploy_hfgen_{qwen3,llama}c_s2`, on the board with `/home/ubuntu/p5`).
- High DDR addressing (the plan v1.2 of 2026-12-30, M2a + Qwen3-1.7B): D0-B done on the sim,
  `docs/ddr_addressing_d0.md` (one allocation per parameter, no splitting needed; trace with
  `SA_ALLOC_TRACE=<file>`, `compiler/tests/alloc_trace.py`); D0-C done (the bindings the core's
  RISC-V code accesses, ext word 28, checked by the loader; `SA_CORE_LIMIT` tests it); D0-A done: on the board a 768 MiB high pool
  (`udmabuf1` at 0x8_0000_0000, `accel_mem_high_dtb.sh`; Linux keeps >= 750 MB available; the previous DTB is
  `/boot/firmware/user-override.dtb.pre-d0a`); each pool size is a DTB change and a reboot: ask first. D1 built: overlay `..._lm128_hi_am_pcpi_rp` (`-hi_ddr 1`: DVA bit 31 -> 0x8_0000_0000, CAPS bit 30; `-argmax 1`: fp VE REDUCE 3 ARGMAX, CAPS bit 31; `make testd1`), on the board bit-exact and as fast as v3.1's (five bundles, `docs/ddr_addressing_d0.md` §8.5; copies `~/<bundle>_d1`); D2 done: the runtime's two pools (`SA_BOARD_HIGH=1` with the launcher: `udmabuf1` as a second arena, allocations >= `SA_HIGH_MIN` (4 MiB) high first, tagged ones always low; sim `sa_sim_server.py --hi-mb N`); bit-exact on the board; D3 done: Qwen3-1.7B W8A8 (`build/llm_cache/Qwen3-1.7B-W8A8`, bundle `build/deploy_hfgen_qwen17bc_d3`, 1821 MB over both pools; `test_hf_generic.py --hi-mb 768`, the bundle's `board_env.txt` sets `SA_BOARD_HIGH=1`) on the board bit-exact, 169.1 ms per decode step (5.91 tok/s), teacher forcing 2 x 2048 PPL 14.30 (fp32 15.12), top-1 90.4%; serving on the board: `BUNDLE_TAG=d3 board_remote.sh qwen17b` and `board_llama_sa.sh qwen17b` and `board_vllm_sa.sh qwen17b` pass (llama-server 5.67 tok/s); the launcher applies a bundle's `board_env.txt`; `SA_ALLOC_TRACE` slows runs, do not time with it.
- Next: `docs/future_work.md` §5 (CI, codegen report and what-if, MoE items, device argmax / Top-k, MoE prefill, FP16 GEMV; W4A8 is not planned).
