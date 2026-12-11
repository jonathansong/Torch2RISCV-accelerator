# Local patches to IREE

Applied in order to the pinned IREE release v3.14.0 (`5332c68297`) by
`compiler/scripts/fetch_iree_sources.sh` (each once: an applied patch is skipped,
one that does not apply stops the script; `git format-patch` files, so
`git am` applies them too). Each is guarded by a test.

| Patch | What it fixes or adds | Found by | Upstream | Guard |
|---|---|---|---|---|
| `0003-flow-generalize-executables` | a pass merging executables that differ only in constants (a layer's KV cache offset, a scale) into one with those values as push constants (`--iree-flow-enable-executable-generalization`) | the RISC-V backend's code size (`riscv_backend_design.md` §9.11) | iree-org/iree#25059 (open; `compiler/patches/iree-pr3` is the PR's version) | the golden corpus, `rv_codesize.py` |
| `0004-pluginapi-dispatch-region-formation-hook` | a plugin hook after dispatch region formation (`PipelineExtensions::extendDispatchRegionFormationPassPipeline`), where the sa plugin merges the attention regions | the attention fusion (`fusion_design.md` §6.4.1) | not submitted (a plugin API addition) | `sa_form_attn_regions.mlir` |
| `0006-flow-clone-index-castui` | `isCloneableIntoDispatchOp` listed `arith.index_cast` but not `arith.index_castui`, the form IREE's integer range optimizations give a non-negative cast. The clamped offset of the KV cache write (`tensor.extract` of the position, clamped, cast) stopped at the cast: the offset became a workload operand and the extract a `flow.tensor.load`, a read of the position back to the host and a wait before each decode step (16 in each prefill chunk) | the v3.14 dense bundles on the board (stream IR of gemma's decode) | not submitted yet | IREE's `clone_producers_into_dispatch_regions.mlir` (two cases added); the dense models' decode has no `flow.tensor.load` |

## History

With the pin at `e4a3b0405d` (IREE 3.11, until 2026-12) the stack also held:

- `0001-util-merge-index-switch-same-selector` and
  `0002-util-merge-index-switch-yield-outer-values`: fixes to
  `MergeIndexSwitchPattern` (a host dispatch took the sa variant's workgroup count;
  a null operand), upstream as iree-org/iree#25037 and #25038 (merged 2026-10-20);
  guard `merge_index_switch.mlir`.
- `0005-tensorext-fold-insert-slice-store-keep-dest`: `FoldInsertSliceWithTensorStoreOp`
  folded an insert_slice chain into its store keeping only the last insert (a fused
  prefill dispatch storing one row of 16). Upstream fixed it differently
  (iree-org/iree#24266, #24276: the chain is not folded; guard
  `fold_insert_slice_store.mlir` checks that form); the sa plugin's
  `sa-split-insert-slice-stores` splits such a chain into one store per slice.

0003 and 0004 were rebased onto v3.14.0 by `compiler/scripts/try_iree_upgrade.sh`
(0004 by hand: the pass pipeline it hooks into had changed); the files here are
the rebased commits.
