# Future work

Status (2026-12-21): plan, nothing here is started unless noted.

Where the project stands:
- Release `v3.0-kv260` ([`results_v3.0.md`](results_v3.0.md)): four dense models and one
  MoE model on the KV260, all executables on the accelerator, bit-exact with the
  functional simulator, compiled with IREE v3.14.0, served through llama.cpp's
  `llama-server` and vLLM by the engine `libsa_llm` (on the board, or from a host over
  TCP).
- Decode runs at about 91% of the 6.4 GB/s weight-streaming peak (Llama-3.2-1B,
  [`results_v2.3.md`](results_v2.3.md)).
- Cross-operator fusion is closed ([`fusion_design.md`](fusion_design.md) §7): what
  is left is worth a few percent at most.

The remaining levers are therefore fewer weight bytes, the hardware, the missing
functions (MoE prefill, new model families), and the engineering around the
compiler. This note lists them with their expected gain, cost and first step, and
proposes an order.

## 1. Performance

| Item | Expected gain | Effort | Basis |
|---|---|---|---|
| **W4A8 weights** | decode ×1.48 (Qwen3, performance model); upper bound by GEMV share ×1.55–1.87 | 3–5 weeks | [`generality_implementation_plan.md`](generality_implementation_plan.md) §17.6 |
| **MoE: one kernel over a layer's k experts** | up to about 18% of a Granite decode step | 1–2 weeks | [`moe_native_lowering_design.md`](moe_native_lowering_design.md) §22, §24 |
| **MoE: router + Top-k in one RISC-V program** | up to 8.8% of a Granite step (24 Top-8 calls, 0.38 ms each) | days | same, §25 |
| **PicoRV32 instruction memory (32–64 KB)** | plan A (rv32 code) on par with descriptor lists | 1–2 weeks (RTL) | [`riscv_backend_design.md`](riscv_backend_design.md) §9.10–§9.11 |
| H2 / LD command pipelining | ×1.04–1.05 alone, ×1.89 stacked with W4A8 | medium | `generality_implementation_plan.md` §17.6 |
| Command scheduling and prefill tile choice in the compiler (§1.4) | not known; the H2 what-if suggests a few percent | what-if first (days) | [`k2b_gemv_design.md`](k2b_gemv_design.md) §8.1 |
| Wider LD / GEMV | medium | large | LUT 87%, BRAM 138 / 144 on the current overlay |

### 1.1 W4A8

Decode is weight-streaming bound, so halving the bytes per step is the only lever
close to 2×. Llama-3.2-1B's weights go from 1.24 GB to about 0.65 GB.

Order of work, each step gated on the previous one:
1. **Quality on the host.** A W4A8 checkpoint (GPTQ / AWQ-style, per-group
   scales) through `quality_eval.py` against fp32, on the same protocol as the W8A8
   tables (2 × 2048 WikiText-2 tokens, board-style KV cache). Go on only if top-1
   and KL stay close to W8A8.
2. **Numeric contract.** Int4 weights unpacked to int8 in the GEMV path. Per-group
   scales need a K split with a rescale per group, or per-channel int4 if the
   quality allows it, which is cheaper in hardware.
3. **Functional simulator, then RTL**: unpacking in `sa_ld` / `sa_gemv`.
4. **Compiler**: packing of int4 tables, the GEMV kernel's group rescale.
5. **Board**: bit-exact with the simulator; the speed against §17.6's prediction.

### 1.2 MoE kernel over k experts

At I = 512 (Granite) an expert's gate + up is only 1 MB, so each FFN's
unoverlapped tail (last-chunk gating, amax, int8 output: about 4.8K cycles) is 23%
of its stream. One kernel that streams expert i + 1's weights during expert i's tail
recovers it. It needs:
- a region shape in `FormMoeRegions` behind a flag;
- k dynamic bases in one dispatch (2 PARAMs per expert).

Acceptance: logits byte-equal with the split form.

### 1.3 Instruction memory for the control core

Plan A's gap to descriptor lists is instruction fetch from DDR, about 27 cycles per
instruction. Since executable generalization, the decode working set is 20–41 KB
per model. A 32–64 KB instruction memory, BRAM or URAM (URAM is unused today),
would let generated RISC-V code issue commands at list speed. That turns the
RISC-V path into the default and opens device-side control flow: the decode loop,
sampling, MoE routing.

### 1.4 What-if before any scheduling work

Two compiler ideas, both seen in torq-compiler (an off-by-default list scheduler for
DMA and compute, matmul tile heuristics), are to be estimated before they are built:

- **Command scheduling.** The nearest estimate is the hardware one: H2
  (out-of-order issue with address-range checks), ×1.07 prefill and ×1.05 decode
  (2026-10-12). It predates the fusions of `v2.3-kv260`, so rerun
  `perf_model.py --whatif next` on traces of the current bundles. It guides but does
  not bound a compile-time scheduler, whose window is not the model's 16 commands.
- **Prefill tile choice.** A fixed trace cannot show a changed tiling. Enumerate the
  legal chunks and K blocks of the prefill linear layers offline, where
  `linearSchedule` now takes what the capacity allows, and compare modelled cycles.
  Decode is not a candidate: its GEMV runs at 82–94% of the measured peak.

Suggested threshold: go on only above 10% of prefill or 5% of decode in the model,
because the fusions gave about half of the model's gain on the board
([`fusion_design.md`](fusion_design.md) §7).

If scheduling passes it, the place is after the kernels are expanded in `sahl` and
before addresses are assigned: `sahl-to-sahw` allocates while it lowers, so reuse of
words already orders `sahw` commands. That needs 3a (§3). Commands may be reordered
only with byte-identical results; the order within a reduction stays fixed.

## 2. Functions

| Item | What it adds | Effort |
|---|---|---|
| **MoE prefill (M6: rows grouped by expert)** | Granite prefill; also fixes the export's memory (a 24-layer export with prefill rows traces past 10 GB) | 2–3 weeks |
| **FP16 GEMV** ([`fp16_gemv_design.md`](fp16_gemv_design.md)) | unquantized FP16 checkpoints in decode (Qwen2.5-0.5B prototype, 50 MHz, two ports) | 3–4 weeks (stages F1–F6) |
| Shared experts and sigmoid routers (Qwen2-MoE, DeepSeek-style) | today `moe_rewrite` raises `NotImplementedError` | 1–2 weeks |
| New model families (Phi, Mistral, …) | the most direct measure of generality: count the frontend and compiler changes each needs | days each |
| Contexts beyond 2048, batch > 1 | long-document use; serving several requests (today one sequence at a time: llama.cpp queues, a second remote client gets `BUSY`) | medium to large |
| Sampling without the full logits row | sampled decoding costs 6.5–26.5 ms per token over greedy when the host samples ([`results_v3.0.md`](results_v3.0.md) §3); a Top-k on the device or the board's ARM would send k values instead of 49k–262k | days to 1 week |

**MoE prefill.** Today a prefill chunk's rows each run their own k experts, one
row at a time. Grouping a chunk's rows by expert means:
- a device-side histogram and gather of the rows per expert;
- one GEMM per expert, on the EX path;
- a scatter-add of the weighted results.

Each expert's weights then stream once per chunk instead of once per row. Plan in
[`moe_implementation_plan.md`](moe_implementation_plan.md) §M6.

## 3. Compiler engineering

| Item | Why | Effort |
|---|---|---|
| **CI** | every compiler change is checked by hand today | 2–3 days |
| **Executable generalization upstream** (iree-org/iree #25059, design issue #25124) | removes patch 0003 from the local stack | depends on review |
| Patch 0004 upstream (plugin hook after region formation) | removes patch 0004; a second out-of-tree plugin needs the same kind of hook (see **Upstream** below) | depends on review |
| ~~Rebase onto a current IREE~~ | **done 2026-12**: v3.14.0 plus patches 0003, 0004, 0006 (0001, 0002, 0005 upstream); see **Rebase** below. Next: once per release | 1 week (this time) |
| Codegen decision report | says which path, tiles and K blocks a dispatch got, and why a kernel did not match | days |
| Lifetime-based local memory planning (3a / 3b) | prefill and long context; designed in [`local_memory_planning.md`](local_memory_planning.md) | 2–3 weeks |

**CI.**
- **Tier 1, every push, hosted runner:** Python unit tests and synthetic frontend
  tests.
- **Tier 2, every push:**
  - fetch the pinned IREE and apply the patches;
  - build `iree-compile` with ccache, cached per IREE revision and patch set;
  - run lit and the golden corpus.
  
  This needs the corpus (`build/golden`, about 15 MB) moved into the repository,
  e.g. `compiler/tests/golden/`. A deliberate codegen change then shows in the
  diff.
- **Tier 3, nightly or on demand, self-hosted on the development machine:**
  end-to-end runs on the simulator, `dispatch_check` and the RTL testbenches.
  - Only on `schedule` / `workflow_dispatch` events on `main`, never on pull
    requests: the repository is public.
  - Each job under the memory cap.
- **Board runs stay manual.**

**Codegen decision report.** `--iree-sa-codegen-report` prints only ok, failed or on
the host, with the reason for the last two. Extend it per dispatch with:
- the path taken (GEMM, GEMV, VE, host) and the target configuration;
- chunk tiles, K blocks and local memory use per bank;
- the reason a specialized kernel did not match.

`dispatch_stats.py --report` joins it with the profile. The report must not change
the generated code (checked with the golden corpus), and an unknown value is printed
as unknown, not as zero.

**Upstream.** The generalization pass is to be presented at the IREE community
meeting (2026-11-25); the level it belongs at (Flow before dedup, Stream, or region
formation) is the open question in #25124. Patch 0004, the plugin hook after
dispatch region formation, is the other candidate once there is interest.

Other out-of-tree IREE plugins need the same kind of hook, which makes the case
for an upstream proposal stronger:
- [google-coral/coralnpu-compiler](https://github.com/google-coral/coralnpu-compiler)
  carries `iree-0010-pluginapi-add-pipeline-extension-hooks.patch`. It adds
  `extendDispatchCreationPassPipeline` (at the end of dispatch creation) and
  `extendStreamPassPipeline` (at the end of the Stream pipeline). Their plugin
  uses the first to set a host or NPU affinity on each `flow.dispatch.workgroups`.
- Their hook comes too late for us: our region passes must run on
  `flow.dispatch.region` ops, before `ConvertDispatchRegionsToWorkgroups`.
- [synaptics-torq/torq-compiler](https://github.com/synaptics-torq/torq-compiler)
  avoids the problem by running `FormDispatchRegionsPass` itself, in its input
  conversion pipeline.

So one upstream design, a set of named extension points in the dispatch creation
pipeline (after region formation, at the end) and at the end of Stream, would
cover both plugins' patches. The proposal would cite both, after asking their
maintainers whether they want to join it.

**Rebase.** Torq documents the process it follows for each IREE release (3.12,
3.13.1: IREE plus 12 patches), in
[`doc/dev-manual/iree_upgrade.md`](https://github.com/synaptics-torq/torq-compiler/blob/main/doc/dev-manual/iree_upgrade.md).
We adopt it:
1. **A fresh base, not a rebase.** Check out the new IREE release tag and
   cherry-pick `0001`–`0005` onto it one by one; do not rebase the old tree.
2. **Check upstream before carrying a patch.** Search for the upstream PR and
   read `git log` of the touched file. Drop what is already in the base: 0005 is
   (#24266, #24276); 0001 / 0002 if #25037 / #25038 are in the release.
3. **Resolve conflicts so the behaviour stays the same.** A check: diff each
   resulting file against the old patched one.
4. **One commit per API change** in the plugin, the first of them moving the pin,
   so that every commit builds.
5. **Test step by step:**
   - lit;
   - the golden corpus (expect deliberate diffs only where upstream changed the
     codegen, and verify those cases);
   - `dispatch_check`;
   - end to end on the sim, byte for byte against the old build;
   - the board.
6. **Upstream the fixes found during testing.** Fixes go into new patches, each
   proposed upstream when it makes sense, since every patch carried has to be
   re-applied at the next rebase.

Rebasing once per IREE release keeps each step small; the cost of the current
pin grows with every month.

**Done: 3.11 (`e4a3b0405d`) to v3.14.0, 2026-12** (branch `iree-v3.14`,
`compiler/scripts/try_iree_upgrade.sh`). Patches: 0001, 0002, 0005 dropped
(upstream), 0003 applied cleanly, 0004 resolved by hand. What changed for the
plugin, each found by the steps above:
- whole-model compiles: reshape propagation gives gathers N-D nests
  (`sa-collapse-indexed-nests`); insert_slice chains are no longer folded into
  their store (`sa-split-insert-slice-stores` replaces 0005); a stable sort's
  comparator (`FormMoeRegions`);
- the runtime: HAL module version 7 (proactor semaphores, device lists,
  executable function ids): `sa_device.c` rewritten after the new local_sync
  device;
- end to end: the int8 quantization of prefill's last row fused into the
  dispatch of its maximum (`sahl-tile`'s two-pass flat pieces, llama); a single
  KV head's cache slice folded into the binding or reshaped before the attention
  (the kernel matcher, `sa-form-attn-regions`; gemma, which also copied its K
  cache before each attention: 310 descriptor lists for 22);
- the board: a host read of the position before each decode step
  (`index_castui` not cloned into dispatches; patch 0006).
Result: every release model bit-exact against its v2.x reference on the sim and
the board; decode within 0.3–0.6 ms per step of the 3.11 build (Granite 24:
105.6 vs 104.4 ms; dense: [`iree_compiler_plan.md`](iree_compiler_plan.md)
§8.24).

## 4. Measurements and releases

| Item | Why |
|---|---|
| ARM A53 baseline on the KV260 | a like-for-like comparison point (the same models with an int8 CPU runtime); the only one so far is from the PYNQ-Z1 |
| Power and energy per token | the board has power monitors; energy per token is the natural figure for an edge accelerator |
| Release `v3.1-kv260` | after the next result lands (W4A8, MoE prefill or FP16): a frozen `results_v3.1.md` and a tag, as for v2.2–v3.0 |

## 5. Proposed order

1. **CI** (days). It protects everything after it.
2. **The codegen decision report, and the what-if of §1.4** (days each). They decide
   whether any scheduling or tiling work follows.
3. **The MoE small items**: router + Top-k in one program, then the k-expert
   kernel. About a quarter faster for Granite, with no hardware change.
4. **One large item**, chosen by goal:
   - **performance**: W4A8 (§1.1), starting with the host quality check;
   - **FP16 workloads**: the FP16 GEMV stages F1–F3, then F4–F5.
5. **MoE prefill (M6).**
6. **Instruction memory** for the control core, then device-side control flow.
7. **Release v3.1** once 4 and 5 are on the board.

Running alongside, as the opportunities come:
- the next IREE rebase (once per release) and the upstreaming of 0003 / 0004;
- new model families as generality tests;
- the ARM and power measurements.

## 6. Risks

- **FPGA resources.** The current overlay uses 87% of LUTs and 96% of BRAM. W4A8
  unpacking is small, but wider ports, the instruction memory and FP16 lanes
  compete for the same budget; variant overlays (as for FP16) keep the main one
  intact.
- **W4A8 quality.** Per-group scales may be needed for acceptable quality, and they
  cost hardware (a rescale per group). The host check comes first for that reason.
- **IREE drift.** Each month on the pinned revision makes the rebase larger; the
  patches that are not upstream (0003, 0004) are the risk.
- **Bit-exactness under new numerics.** FP32 accumulation (FP16) and group rescales
  (W4A8) make the order of operations part of the semantics; each design fixes it
  explicitly so the simulator stays bit-exact (see `fp16_gemv_design.md` §4).
