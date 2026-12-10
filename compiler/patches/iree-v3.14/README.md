# Local patches made against IREE v3.14.0

Applied with `git am` by `compiler/scripts/try_iree_upgrade.sh`, after the patches
carried from `compiler/patches/iree/` (0003, 0004). `fetch_iree_sources.sh` does not
apply them: they do not apply to the current pin (`e4a3b0405d`). When the pin moves
to v3.14, they join `compiler/patches/iree/`.

| Patch | What it fixes | Found by | Upstream | Guard |
|---|---|---|---|---|
| `0006-flow-clone-index-castui` | `isCloneableIntoDispatchOp` listed `arith.index_cast` but not `arith.index_castui`, the form the integer range optimizations now give a non-negative cast. The clamped offset of the KV cache write (`tensor.extract` of the position, clamped, cast) stopped at the cast: the offset became a workload operand and the extract a `flow.tensor.load`, a read of the position back to the host and a wait before each decode step (16 in each prefill chunk) | the v3.14 dense bundles on the board (stream IR of gemma's decode) | not submitted yet | `clone_producers_into_dispatch_regions.mlir` (IREE's test, two cases added); the dense models' decode has no `flow.tensor.load` |
