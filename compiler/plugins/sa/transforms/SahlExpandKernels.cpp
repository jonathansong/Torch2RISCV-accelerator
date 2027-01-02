// sahl-expand-kernels (docs/iree_compiler_plan.md §8.17 item 2, §8.20): a
// micro-kernel's schedule written out in sahl, so that sahl-to-sahw only
// translates it (one command per operation) and the schedule is visible in
// the IR: its buffers and their places, the order of the loads (the
// prefetch), the scopes that release local memory.
//
// Prefill's linear layer (M rows of int8 x, sahl.kernel "linear" with
// chunk_tiles from sahl-schedule), as the micro-kernel of C6.P:
//   - the A strips of the row blocks (sahl.strip);
//   - the per-row and scalar epilogue inputs loaded once and put in the
//     broadcast layout (sahl.bcast);
//   - two sets of per-column input buffers and two SPAD_B banks of weight
//     tiles: chunk ci uses set / bank ci & 1, the next chunk's loads follow the
//     first row block's EX of this chunk (the prefetch);
//   - per chunk and row block, a sahl.scope (its local memory released after
//     it): the EX (sahl.mma), the epilogue as a generic over the chunk
//     [D rows, nc tiles, D] of the local buffers, the store.
//   A K beyond one tile's (rowsKBlock: SPAD_B bank, K x D <= 65535; Llama's
//   down projection, K = 8192) in equal blocks (docs/generality_implementation_plan.md
//   WP6): a strip per row block and block, the tiles of each (chunk, row
//   block, block) loaded in turn into alternating banks, one EX per block
//   (the first writes the accumulator, the others add).
// Decode's linear layer (one row of x), as the micro-kernel of C3 / C4:
//   - x loaded, then copied over the D rows into the A strip (sahl.strip of
//     a local vector), the scalar epilogue inputs put in the broadcast layout;
//   - chunk ci's accumulator, per-chunk inputs and result at fixed words of
//     ACC bank ci & 1 (sa.word: the C3 layout), its weights in SPAD_B bank
//     ci & 1, the epilogue's temps in the same ACC bank first
//     (sa.prefer_bank);
//   - with many chunks (sahl-schedule's `loop`) the first pair inside a
//     sahl.loop (LOOP_END): each DMA marked sa.advance moves on by two
//     chunks per iteration; the rest after it;
//   - chunk 0's weights in the template's prefix (sa.prefix) when the kernel
//     is the first operation that emits commands (they may then load during
//     an earlier dispatch).
// A generic contraction (sahl.kernel "contraction", static sizes: the
// micro-kernels' fallback, attention without its micro-kernel, the linear
// layers with ukernels=none), as its lowering of C5.4:
//   - per-row and scalar epilogue inputs loaded once, broadcast;
//   - SPAD_A claimed (sahl.claim_spad): the A strip at word 0, x (int8) or
//     the raw rows of a row-major matrix in bank 1 (sa.word);
//   - per batch b: x's row -> the strip (per row g when there are several
//     rows of x); per chunk of output tiles its B tiles in SPAD_B, the banks
//     alternating per load (packed: one row per tile; row-major: rows
//     transposed; K-major: rows interleaved); K blocks accumulated;
//   - per chunk and row a sahl.scope {keep}: EX, the epilogue as a 1-D
//     generic over the chunk (per-row inputs: their word for (b, g)), the
//     store; an int8-x layout's SPAD temps after x (spad_from).
// Attention (sahl.kernel "attention": decode's micro-kernel of C3, one
// query row per head, the cache's length T dynamic): SPAD_A claimed, per head
// the scores q . K^T (K's T rows into bank 1, transposed into SPAD_B, the
// query copied over the D rows, EX, times s_q and the scale into the head's
// row of T scores; the H rows stored back to back) or P . V (the H rows of p
// loaded back to back, per head p copied over the D rows, V's T rows
// interleaved into SPAD_B bank 1, EX, the scale, the head's row stored).
// Dynamic sizes are views and buffers sized by T (the fields at the bound,
// the count a dynamic field).
// The cache's T beyond one SPAD_B bank (C6.5, docs/iree_compiler_plan.md
// §8.22): a contraction whose dynamic N is T (q . K^T, K's rows transposed)
// goes over T in blocks of Tb rows (128 by default, --iree-sa-attn-block; Tb x K
// within one bank) in a sahl.loop whose
// count comes from T (ceil(T / Tb), T a multiple of D: ((T (M - 1)) >> log2(M Tb))
// + 1 within the setup entry's 15-bit shift, else T >> log2 Tb, + 1: a T that is a
// multiple of Tb then computes one block of scores past T, not stored): per block
// the rows loaded and transposed, one EX for all G rows of x (step b: the rows
// of one A tile, made before the loop; G = 1: the strip), the DMA moving on
// with the loop; then per row the epilogue over T and the store. An EX writes
// its D output rows one after the other (Tb / D words each) into a scratch of D
// slots, and a VE copy moves slot g into row g's buffer at the block's place
// (its destination moving on with the loop). Step c: the loop software-
// pipelined (iteration i: block i's LD, block i - 1's EX and copies, block i's
// transpose; the last block's EX and copies after the loop, iteration 0's
// copies into a guard block in front of each row's buffer). With more than one
// tile per block, each iteration's block is two halves whose tiles alternate
// SPAD_B banks, a half's transpose issued before the previous half's copies:
// the transposes run beside the EXs (docs/fusion_design.md §6.2.2).
// Only integer accumulations are split, so the scores are those of the
// untiled form, bit for bit. A dynamic K (p . V) with several chunks of
// output tiles walks the rows of x again per chunk (the cursor repositioned).
// The order of the operations and of the first uses of the local buffers is
// the order in which the lowering emitted the commands and allocated the
// words before, so the descriptors are the same (the golden corpus).
#include <limits>
#include <map>
#include <cstdlib>
#include <functional>
#include "SahlDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "SahlKernels.h"
#include "SahlLocalMemory.h"
#include "SahlPasses.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::iree_compiler::sa {
namespace {

struct Expander {
  OpBuilder b;
  Location loc;
  int64_t d;

  Value sub(Value v, ArrayRef<int64_t> offs, ArrayRef<int64_t> sizes) {
    SmallVector<OpFoldResult> o, s, st;
    for (int64_t x : offs) o.push_back(b.getIndexAttr(x));
    for (int64_t x : sizes) s.push_back(b.getIndexAttr(x));
    for (size_t i = 0; i < offs.size(); ++i) st.push_back(b.getIndexAttr(1));
    return memref::SubViewOp::create(b, loc, v, o, s, st);
  }
  Value alloc(ArrayRef<int64_t> shape, Type et, StringRef mem, StringRef layout) {
    auto a = memref::AllocOp::create(b, loc, MemRefType::get(shape, et));
    a->setAttr("sa.mem", b.getStringAttr(mem));
    if (!layout.empty()) a->setAttr("sa.layout", b.getStringAttr(layout));
    return a;
  }
  // a view of v whose dimensions follow loops (map: dimension -> loop):
  // per loop an offset and size (a loop in `dyn`: from 0, its size that
  // value), others whole; dimensions of the loops in `drop` and constant ones removed
  Value view(Value v, AffineMap map, const llvm::DenseMap<int, std::pair<int64_t, int64_t>> &at,
             ArrayRef<int> drop, const llvm::DenseMap<int, Value> &dyn = llvm::DenseMap<int, Value>()) {
    auto mt = cast<MemRefType>(v.getType());
    SmallVector<OpFoldResult> o, sz, st;
    SmallVector<int64_t> shape;
    for (unsigned r = 0; r < map.getNumResults(); ++r) {
      int64_t off = 0, size = mt.getDimSize(r);
      bool keep = true;
      if (auto de = dyn_cast<AffineDimExpr>(map.getResult(r))) {
        int L = int(de.getPosition());
        if (auto it = at.find(L); it != at.end()) off = it->second.first, size = it->second.second;
        keep = !llvm::is_contained(drop, L);
        if (auto it = dyn.find(L); it != dyn.end()) {
          o.push_back(b.getIndexAttr(0));
          sz.push_back(it->second);
          st.push_back(b.getIndexAttr(1));
          if (keep) shape.push_back(ShapedType::kDynamic);
          continue;
        }
      } else {
        keep = false, size = 1;
      }
      o.push_back(b.getIndexAttr(off));
      sz.push_back(b.getIndexAttr(size));
      st.push_back(b.getIndexAttr(1));
      if (keep) shape.push_back(size);
    }
    auto rt = memref::SubViewOp::inferRankReducedResultType(shape, mt, o, sz, st);
    return memref::SubViewOp::create(b, loc, cast<MemRefType>(rt), v, o, sz, st);
  }
  // the dimension of rows of a dynamic length: the one dynamic dimension,
  // only unit dimensions after it (-1: another form)
  static int64_t rowDim(MemRefType mt) {
    int64_t dd = -1;
    for (int64_t r = 0; r < mt.getRank(); ++r) {
      if (mt.isDynamicDim(r)) {
        if (dd >= 0) return -1;
        dd = r;
      } else if (dd >= 0 && mt.getDimSize(r) != 1) {
        return -1;
      }
    }
    return dd;
  }
  // row 0 of rows of a dynamic length (rowDim, `len` long) a dynamic stride
  // apart: [?] (the row cursor's view)
  Value row0(Value v, Value len) {
    auto mt = cast<MemRefType>(v.getType());
    int64_t dd = rowDim(mt);
    SmallVector<OpFoldResult> o, sz, st;
    for (int64_t r = 0; r < mt.getRank(); ++r) {
      o.push_back(b.getIndexAttr(0));
      sz.push_back(r != dd ? OpFoldResult(b.getIndexAttr(1)) : OpFoldResult(len));
      st.push_back(b.getIndexAttr(1));
    }
    auto rt = memref::SubViewOp::inferRankReducedResultType({ShapedType::kDynamic}, mt, o, sz, st);
    return memref::SubViewOp::create(b, loc, cast<MemRefType>(rt), v, o, sz, st);
  }
  // [0, len) of a local 1-D buffer
  Value prefix(Value v, Value len) {
    SmallVector<OpFoldResult> o{b.getIndexAttr(0)}, sz{len}, st{b.getIndexAttr(1)};
    auto rt = memref::SubViewOp::inferRankReducedResultType({ShapedType::kDynamic}, cast<MemRefType>(v.getType()), o, sz, st);
    return memref::SubViewOp::create(b, loc, cast<MemRefType>(rt), v, o, sz, st);
  }
  // rows [r0, r0 + D) and tiles [c0, c0 + nc) of a [M, nt, D] or [M, N] view
  Value rowsTiles(Value v, int64_t r0, int64_t c0, int64_t nc) {
    auto mt = cast<MemRefType>(v.getType());
    if (mt.getRank() == 3) return sub(v, {r0, c0, 0}, {d, nc, d});
    return sub(v, {r0, c0 * d}, {d, nc * d});
  }
};

// The kernel's operations and the buffers only they used.
// Scalar views of a local packed fp32 vector at an element not on a word
// boundary (a fused MoE layer's routing weights, one per expert's term,
// docs/moe_small_items_design.md §3.3) read the vector's broadcast copy (one
// word per element): one sahl.bcast before the first reader.
void bcastScalarViews(func::FuncOp f, int64_t d) {
  llvm::MapVector<Operation *, SmallVector<memref::SubViewOp>> views;   // alloc -> its scalar views
  f.walk([&](memref::SubViewOp sv) {
    auto a = sv.getSource().getDefiningOp<memref::AllocOp>();
    auto mt = cast<MemRefType>(sv.getType());
    if (!a || mt.getNumElements() != 1 || !a.getType().hasStaticShape() || !a.getType().getElementType().isF32())
      return;
    auto lay = a->getAttrOfType<StringAttr>("sa.layout");
    if (!lay || lay.getValue() != "packed" || a.getType().getNumElements() <= 1) return;
    views[a].push_back(sv);
  });
  for (auto &[a, svs] : views) {
    auto at = cast<MemRefType>(a->getResult(0).getType());
    int64_t n = at.getNumElements();
    SmallVector<int64_t> str;
    int64_t off;
    if (failed(at.getStridesAndOffset(str, off))) continue;
    auto elemOf = [&](memref::SubViewOp sv) -> std::optional<int64_t> {
      int64_t e = 0;
      for (auto [o, st] : llvm::zip(sv.getStaticOffsets(), str)) {
        if (ShapedType::isDynamic(o)) return std::nullopt;
        e += o * st;
      }
      return e;
    };
    if (llvm::any_of(svs, [&](memref::SubViewOp sv) { return !elemOf(sv); })) continue;
    if (llvm::all_of(svs, [&](memref::SubViewOp sv) { return *elemOf(sv) % d == 0; })) continue;
    // the first reader at the top level: the broadcast before it
    Block *blk = a->getBlock();
    Operation *first = nullptr;
    for (memref::SubViewOp sv : svs)
      for (Operation *u : sv->getUsers()) {
        Operation *t = blk->findAncestorOpInBlock(*u);
        if (t && (!first || t->isBeforeInBlock(first))) first = t;
      }
    if (!first) continue;
    OpBuilder b(first);
    Location loc = a->getLoc();
    Value src = a->getResult(0);
    if (at.getRank() != 1) {
      ReassociationIndices all;
      for (int64_t i = 0; i < at.getRank(); ++i) all.push_back(i);
      src = memref::CollapseShapeOp::create(b, loc, src, ArrayRef<ReassociationIndices>{all});
    }
    auto bc = memref::AllocOp::create(b, loc, MemRefType::get({n}, at.getElementType()));
    bc->setAttr("sa.mem", b.getStringAttr("acc"));
    bc->setAttr("sa.layout", b.getStringAttr("bcast"));
    sahl::BcastOp::create(b, loc, src, bc);
    for (memref::SubViewOp sv : svs) {
      OpBuilder &vb = b;                            // (after the broadcast: the view comes before its reader)
      int64_t e = *elemOf(sv);
      auto rt = cast<MemRefType>(sv.getType());
      SmallVector<int64_t> offs = {e}, sizes = {1}, strides = {1};
      auto vt = memref::SubViewOp::inferRankReducedResultType(rt.getShape(), bc.getType(), offs, sizes, strides);
      auto nv = memref::SubViewOp::create(vb, sv.getLoc(), cast<MemRefType>(vt), bc, ArrayRef<OpFoldResult>{vb.getIndexAttr(e)},
                                          ArrayRef<OpFoldResult>{vb.getIndexAttr(1)}, ArrayRef<OpFoldResult>{vb.getIndexAttr(1)});
      // (readers only: a write through the view would miss the packed vector)
      bool reads = llvm::all_of(sv->getUsers(), [&](Operation *u) {
        auto g = dyn_cast<linalg::GenericOp>(u);
        return g && llvm::none_of(g.getDpsInits(), [&](Value v) { return v == sv.getResult(); });
      });
      if (!reads || nv.getType() != sv.getType()) {
        nv.erase();
        continue;
      }
      sv.getResult().replaceAllUsesWith(nv.getResult());
      sv.erase();
    }
  }
}

// A fused MoE layer's terms by chunk (docs/moe_small_items_design.md §3.3, K2):
// expert j's down accumulator, its row scales, the partial sums and what
// follows them (the residual, the result) in P chunk buffers, chunk c in ACC
// half c & 1; the element-wise operations over them in P pieces (each
// element's operations unchanged: bit-exact), the result's store by chunk. A
// down chunk's term then runs in the half the next chunk's GEMVs do not write.
// Leaves the function as it is (false) when a buffer has a reader it cannot follow.
static Value rootOfView(Value v) {
  while (Operation *d = v.getDefiningOp()) {
    if (isa<memref::SubViewOp, memref::CollapseShapeOp, memref::ExpandShapeOp, memref::CastOp>(d)) v = d->getOperand(0);
    else break;
  }
  return v;
}

bool chunkMoeTerms(func::FuncOp f, ArrayRef<Value> downAcc, int64_t d) {
  Block &blk = f.getBody().front();
  constexpr int64_t P = 4;
  MLIRContext *ctx = f.getContext();
  Type i32 = IntegerType::get(ctx, 32);
  auto isView = [](Operation *u) {
    return isa<memref::SubViewOp, memref::CollapseShapeOp, memref::ExpandShapeOp, memref::CastOp>(u);
  };
  // the readers of a buffer, through views (top-level operations)
  auto usersOf = [&](Value root) {
    SmallVector<Operation *> us;
    SmallVector<Value> vs = {root};
    for (size_t i = 0; i < vs.size(); ++i)
      for (Operation *u : vs[i].getUsers()) {
        if (isView(u)) vs.push_back(u->getResult(0));
        else if (Operation *t = blk.findAncestorOpInBlock(*u)) us.push_back(t);
      }
    return us;
  };
  auto elementwise1d = [](linalg::GenericOp g, int64_t N) {
    if (g.getNumLoops() != 1 || g.getNumReductionLoops() || g.getNumDpsInits() != 1) return false;
    auto maps = g.getIndexingMapsArray();
    for (auto [v, m] : llvm::zip(g->getOperands(), maps)) {
      auto mt = cast<MemRefType>(v.getType());
      if (m.getNumResults() == 0 && mt.getRank() == 0) continue;
      if (!m.isIdentity() || mt.getRank() != 1 || mt.getDimSize(0) != N) return false;
    }
    return maps.back().isIdentity();
  };
  // the plan: each down accumulator, the generics to split (the terms and what consumes their results)
  if (downAcc.empty()) return false;
  auto at = cast<MemRefType>(downAcc[0].getType());
  if (at.getRank() != 2 || at.getDimSize(1) != d || at.getDimSize(0) % (P * 8)) return false;
  const int64_t nt = at.getDimSize(0), sc = nt / P, N = nt * d, M = N / P;
  SmallVector<linalg::GenericOp> split;
  llvm::DenseSet<Value> chunked;                   // roots that become P buffers
  SmallVector<sahl::StoreOp> stores;
  for (Value acc : downAcc) {
    if (cast<MemRefType>(acc.getType()) != at || !acc.getDefiningOp<memref::AllocOp>()) return false;
    chunked.insert(acc);
  }
  // follow the chunked roots to their readers, in block order
  bool grew = true;
  llvm::DenseSet<Operation *> seen;
  while (grew) {
    grew = false;
    for (Operation &o : blk) {
      if (seen.contains(&o)) continue;
      auto reads = [&](Value v) { return chunked.contains(rootOfView(v)); };
      if (auto g = dyn_cast<linalg::GenericOp>(&o)) {
        if (!llvm::any_of(g.getDpsInputs(), reads)) continue;
        if (!elementwise1d(g, N) || !g.getDpsInits()[0].getDefiningOp<memref::AllocOp>()) return false;
        seen.insert(&o);
        split.push_back(g);
        chunked.insert(g.getDpsInits()[0]);
        grew = true;
      } else if (auto st = dyn_cast<sahl::StoreOp>(&o)) {
        if (!reads(st.getSrc())) continue;
        auto stt = cast<MemRefType>(st.getSrc().getType());
        if (st.getSrc() != rootOfView(st.getSrc()) || stt.getRank() != 1 || stt.getDimSize(0) != N) return false;
        seen.insert(&o);
        stores.push_back(st);
      }
    }
  }
  // every reader of a chunked root: a split generic, a store, a D GEMV (the accumulators), or its own init write
  for (Value r : chunked)
    for (Operation *u : usersOf(r)) {
      if (llvm::is_contained(split, dyn_cast<linalg::GenericOp>(u)) || llvm::is_contained(stores, dyn_cast<sahl::StoreOp>(u)))
        continue;
      if (auto gv = dyn_cast<sahl::GemvOp>(u); gv && rootOfView(gv.getAcc()) == r) {
        auto sv = gv.getAcc().getDefiningOp<memref::SubViewOp>();
        if (!sv || sv.getSource() != r || llvm::any_of(sv.getStaticOffsets(), ShapedType::isDynamic) ||
            sv.getStaticOffsets()[0] % 8 || sv.getStaticSizes()[0] != 8 || sv.getStaticOffsets()[0] / sc !=
            (sv.getStaticOffsets()[0] + 7) / sc)
          return false;
        continue;
      }
      return false;
    }
  // the rewrite
  OpBuilder b(ctx);
  llvm::DenseMap<Value, SmallVector<Value>> parts;
  auto reserved = [&](Operation *before, ArrayRef<int64_t> shape, Type et, int bank) {
    b.setInsertionPoint(before);
    auto a = memref::AllocOp::create(b, before->getLoc(), MemRefType::get(shape, et));
    a->setAttr("sa.mem", b.getStringAttr("acc"));
    a->setAttr("sa.layout", b.getStringAttr("packed"));
    auto r = sahl::ReserveOp::create(b, before->getLoc(), a.getResult(), false);
    r->setAttr("sa.prefer_bank", b.getI64IntegerAttr(bank));
    for (StringRef t : {"sa.moe.part", "sa.moe.expert"})
      if (Attribute v = before->getAttr(t)) r->setAttr(t, v);
    return a.getResult();
  };
  Expander e{OpBuilder(ctx), f.getLoc(), d};
  // the accumulators: chunk c's strips [c sc, (c + 1) sc) in their own buffer
  for (Value acc : downAcc) {
    SmallVector<sahl::GemvOp> gvs;
    for (Operation *u : usersOf(acc))
      if (auto gv = dyn_cast<sahl::GemvOp>(u)) gvs.push_back(gv);
    if (gvs.empty()) return false;
    llvm::sort(gvs, [](sahl::GemvOp x, sahl::GemvOp y) { return x->isBeforeInBlock(y); });
    SmallVector<Value> cs;
    for (int64_t c = 0; c < P; ++c) cs.push_back(reserved(gvs.front(), {sc, d}, i32, int(c & 1)));
    for (sahl::GemvOp gv : gvs) {
      auto sv = gv.getAcc().getDefiningOp<memref::SubViewOp>();
      const int64_t g = sv.getStaticOffsets()[0];
      e.b.setInsertionPoint(gv);
      gv.getAccMutable().assign(e.sub(cs[g / sc], {g % sc, 0}, {8, d}));
    }
    for (int64_t c = 0; c < P; ++c) {
      e.b.setInsertionPointAfterValue(cs[c]);
      cs[c] = memref::CollapseShapeOp::create(e.b, f.getLoc(), cs[c], ArrayRef<ReassociationIndices>{{0, 1}});
    }
    parts[acc] = cs;
  }
  // a DDR-loaded input (the row scales, the residual): P loads
  auto loadedParts = [&](Value root, Operation *user) -> std::optional<SmallVector<Value>> {
    if (auto it = parts.find(root); it != parts.end()) return it->second;
    sahl::LoadOp ld;
    for (Operation *u : root.getUsers())
      if (auto l = dyn_cast<sahl::LoadOp>(u); l && l.getDst() == root) {
        if (ld) return std::nullopt;
        ld = l;
      }
    if (!ld || !root.getDefiningOp<memref::AllocOp>()) return std::nullopt;
    for (Operation *u : usersOf(root))
      if (u != ld.getOperation() && u != user) return std::nullopt;   // (one reader: the piece's generic)
    SmallVector<Value> cs;
    Type et = cast<MemRefType>(root.getType()).getElementType();
    for (int64_t c = 0; c < P; ++c) {
      Value a = reserved(ld, {M}, et, int(c & 1));
      e.b.setInsertionPoint(ld);
      auto nl = sahl::LoadOp::create(e.b, ld.getLoc(), e.sub(ld.getSrc(), {c * M}, {M}), a);
      for (StringRef t : {"sa.moe.part", "sa.moe.expert"})
        if (Attribute v = user->getAttr(t)) nl->setAttr(t, v);
      cs.push_back(a);
    }
    ld.erase();
    parts[root] = cs;
    return cs;
  };
  for (linalg::GenericOp g : split) {
    SmallVector<SmallVector<Value>> ins(P);
    for (Value v : g.getDpsInputs()) {
      auto mt = cast<MemRefType>(v.getType());
      if (mt.getRank() == 0) {
        for (int64_t c = 0; c < P; ++c) ins[c].push_back(v);
        continue;
      }
      Value r = rootOfView(v);
      std::optional<SmallVector<Value>> ps;
      if (parts.count(r)) ps = parts[r];
      else if (r == v) ps = loadedParts(r, g);
      if (ps) {
        for (int64_t c = 0; c < P; ++c) ins[c].push_back((*ps)[c]);
      } else {
        for (int64_t c = 0; c < P; ++c) {
          e.b.setInsertionPoint(g);
          ins[c].push_back(e.sub(v, {c * M}, {M}));
        }
      }
    }
    Value out = g.getDpsInits()[0];
    SmallVector<Value> outs;
    for (int64_t c = 0; c < P; ++c) outs.push_back(reserved(g, {M}, cast<MemRefType>(out.getType()).getElementType(), int(c & 1)));
    for (int64_t c = 0; c < P; ++c) {
      b.setInsertionPoint(g);
      auto pg = linalg::GenericOp::create(b, g.getLoc(), TypeRange{}, ins[c], ValueRange{outs[c]},
                                          g.getIndexingMapsArray(), g.getIteratorTypesArray());
      IRMapping map;
      g.getRegion().cloneInto(&pg.getRegion(), map);
      for (NamedAttribute a : g->getDiscardableAttrs()) pg->setAttr(a.getName(), a.getValue());
      pg->setAttr("sa.prefer_bank", b.getI64IntegerAttr(c & 1));
      pg->setAttr("sa.release_temps", b.getUnitAttr());
    }
    parts[out] = outs;
    g.erase();
  }
  for (sahl::StoreOp st : stores) {
    auto &ps = parts[st.getSrc()];
    for (int64_t c = 0; c < P; ++c) {
      e.b.setInsertionPoint(st);
      sahl::StoreOp::create(e.b, st.getLoc(), ps[c], e.sub(st.getDst(), {c * M}, {M}));
    }
    st.erase();
  }
  // the old buffers and their views, unused now
  bool erased = true;
  while (erased) {
    erased = false;
    for (Operation &o : llvm::make_early_inc_range(blk))
      if (((isa<memref::AllocOp>(o) || isView(&o)) && o.use_empty()) ||
          (isa<linalg::FillOp>(o) && chunked.contains(rootOfView(cast<linalg::FillOp>(o).getDpsInits()[0])))) {
        o.erase();
        erased = true;
      }
  }
  return true;
}

void tagMoe(Operation *o, StringRef part, int64_t j) {
  Builder b(o->getContext());
  o->setAttr("sa.moe.part", b.getStringAttr(part));
  o->setAttr("sa.moe.expert", b.getI64IntegerAttr(j));
}

// A fused MoE layer's h_q (each expert's int8 output, the x of its down): one
// buffer the bufferization shares between the experts. Every second expert's
// gets a copy, so that expert j + 1's tail can write its h_q while expert j's
// down still reads its own (docs/moe_small_items_design.md §3.3, K2).
void doubleBufferHq(func::FuncOp f, int64_t d) {
  Block &blk = f.getBody().front();
  // x of each gemv_acc kernel, in order: an int8 alloc
  llvm::MapVector<Operation *, SmallVector<sahl::KernelOp>> readers;
  for (auto k : blk.getOps<sahl::KernelOp>()) {
    if (k.getKind() != "gemv_acc") continue;
    for (Operation &o : k.getBody().front())
      if (auto g = dyn_cast<linalg::GenericOp>(&o); g && o.hasAttr("sahl.anchor"))
        if (auto a = g.getDpsInputs()[0].getDefiningOp<memref::AllocOp>()) readers[a].push_back(k);
  }
  for (auto &entry : readers) {
    Operation *a = entry.first;
    auto &ks = entry.second;
    if (ks.size() < 2) continue;
    // the writers of a at the top level (an FFN kernel's int8 output, after it)
    auto writes = [&](Operation *t) {
      bool w = false;
      t->walk([&](linalg::GenericOp g) {
        for (Value v : g.getDpsInits())
          if (v == a->getResult(0)) w = true;
      });
      return w;
    };
    // the ops of expert j: from its write of a (inclusive) to the next one (exclusive)
    SmallVector<Operation *> starts;
    for (Operation &o : blk)
      if (!isa<sahl::KernelOp>(o) || cast<sahl::KernelOp>(o).getKind() != "gemv_acc")
        if (writes(&o)) starts.push_back(&o);
    if (starts.size() != ks.size()) continue;
    for (size_t j = 1; j < starts.size(); j += 2) {
      OpBuilder b(a);
      Operation *copy = b.clone(*a);
      copy->setAttr("sa.spad_high", b.getUnitAttr());   // (SPAD_A bank 1: the even experts' x and h_q in bank 0)
      Operation *end = j + 1 < starts.size() ? starts[j + 1] : nullptr;
      llvm::DenseSet<Operation *> range;
      for (Operation *o = starts[j]; o && o != end; o = o->getNextNode()) range.insert(o);
      a->getResult(0).replaceUsesWithIf(copy->getResult(0), [&](OpOperand &u) {
        Operation *t = blk.findAncestorOpInBlock(*u.getOwner());
        return t && range.contains(t);
      });
    }
  }
  // h (each FFN kernel's f32 output): its own buffer per expert, so that expandFfn
  // splits it over the banks and moves the amax into the chunks
  llvm::MapVector<Operation *, SmallVector<Operation *>> hWriters;   // alloc -> the FFN kernels writing it
  for (auto k : blk.getOps<sahl::KernelOp>()) {
    if (k.getKind() != "ffn") continue;
    for (Operation &o : k.getBody().front())
      if (auto g = dyn_cast<linalg::GenericOp>(&o); g && !g.getNumReductionLoops() && g.getNumDpsInits() == 1)
        if (auto a = g.getDpsInits()[0].getDefiningOp<memref::AllocOp>();
            a && a->getBlock() == &blk && cast<MemRefType>(a.getType()).getElementType().isF32() &&
            (hWriters[a].empty() || hWriters[a].back() != k.getOperation()))
          hWriters[a].push_back(k.getOperation());
  }
  for (auto &entry : hWriters) {
    Operation *a = entry.first;
    auto &ws = entry.second;
    for (size_t j = 1; j < ws.size(); ++j) {
      OpBuilder b(a);
      Operation *copy = b.clone(*a);
      Operation *end = j + 1 < ws.size() ? ws[j + 1] : nullptr;
      llvm::DenseSet<Operation *> range;
      for (Operation *o = ws[j]; o && o != end; o = o->getNextNode()) range.insert(o);
      a->getResult(0).replaceUsesWithIf(copy->getResult(0), [&](OpOperand &u) {
        Operation *t = blk.findAncestorOpInBlock(*u.getOwner());
        return t && range.contains(t);
      });
    }
  }
  (void)d;
}

// The schedule of a fused MoE layer (docs/moe_small_items_design.md §3.3, K2):
// the top-level operations reordered so that the GEMV stream runs G0, G1, D0,
// G2, D1, ...: expert j + 1's gate / up chunks before expert j's down, the
// tails and the terms' VE work behind them. A list schedule: every dependency
// kept (SSA, and two operations touching the same buffer, one writing, in their
// order: local buffers by allocation, placed ones by their ACC words, DDR by
// binding); among the ready operations the one earliest in that order.
void scheduleMoeLayer(func::FuncOp f, int64_t k) {
  Block &blk = f.getBody().front();
  SmallVector<Operation *> ops;
  for (Operation &o : blk) ops.push_back(&o);
  const size_t n = ops.size();
  llvm::DenseMap<Operation *, size_t> idx;
  for (size_t i = 0; i < n; ++i) idx[ops[i]] = i;
  // rank of a tagged operation: its part's place in G0 tail0 G1 D0 tail1 T0 G2 D1 ...
  auto partRank = [&](StringRef part, int64_t j) -> double {
    if (part == "G") return j == 0 ? 0 : 4.0 * (j - 1) + 2;
    if (part == "tail") return j == 0 ? 1 : 4.0 * (j - 1) + 4;
    if (part == "D") return 4.0 * j + 3;
    if (part == "T") return j + 1 < k ? 4.0 * j + 5 : 4.0 * j + 3.5;
    return 1e9;
  };
  SmallVector<double> rank(n, -1);
  for (size_t i = 0; i < n; ++i) {
    auto part = ops[i]->getAttrOfType<StringAttr>("sa.moe.part");
    auto j = ops[i]->getAttrOfType<IntegerAttr>("sa.moe.expert");
    if (part && j) rank[i] = partRank(part.getValue(), j.getInt());
  }
  // memory: the root of a memref (through views) and whether an operation writes it
  auto rootOf = [](Value v) -> Value {
    while (Operation *d = v.getDefiningOp()) {
      if (isa<memref::SubViewOp, memref::CollapseShapeOp, memref::ExpandShapeOp, memref::CastOp>(d)) v = d->getOperand(0);
      else break;
    }
    return v;
  };
  // (an access: its root and the elements of the root it spans, from its view's
  // static layout; the whole root when not static)
  struct Access { Value root; bool write; int64_t lo, hi; };
  auto span = [](Value v) -> std::pair<int64_t, int64_t> {
    auto mt = cast<MemRefType>(v.getType());
    SmallVector<int64_t> strides;
    int64_t off;
    if (!mt.hasStaticShape() || failed(mt.getStridesAndOffset(strides, off)) || ShapedType::isDynamic(off) ||
        llvm::any_of(strides, ShapedType::isDynamic))
      return {0, INT64_MAX};
    int64_t hi = off + 1;
    for (auto [sz, st] : llvm::zip(mt.getShape(), strides)) hi += (sz - 1) * st;
    return {off, hi};
  };
  auto accesses = [&](Operation *top) {
    SmallVector<Access> as;
    top->walk([&](Operation *o) {
      auto add = [&](Value v, bool w) {
        if (!isa<MemRefType>(v.getType())) return;
        auto [lo, hi] = span(v);
        as.push_back({rootOf(v), w, lo, hi});
      };
      if (auto g = dyn_cast<linalg::GenericOp>(o)) {
        for (Value v : g.getDpsInputs()) add(v, false);
        for (Value v : g.getDpsInits()) add(v, true);
      } else if (auto l = dyn_cast<sahl::LoadOp>(o)) {
        add(l.getSrc(), false), add(l.getDst(), true);
      } else if (auto st = dyn_cast<sahl::StoreOp>(o)) {
        add(st.getSrc(), false), add(st.getDst(), true);
      } else if (auto gv = dyn_cast<sahl::GemvOp>(o)) {
        add(gv.getX(), false), add(gv.getW(), false), add(gv.getAcc(), true);
      } else if (isa<memref::AllocOp, memref::SubViewOp, memref::CollapseShapeOp, memref::ExpandShapeOp, memref::CastOp,
                     memref::DimOp, arith::ConstantOp, sahl::ScopeOp, linalg::YieldOp>(o) ||
                 o->getDialect()->getNamespace() == "arith" || o->getDialect()->getNamespace() == "math") {
      } else {
        for (Value v : o->getOperands()) add(v, true);   // (anything else: as a write of its operands)
      }
    });
    return as;
  };
  // placed ACC buffers alias by their words
  auto wordsOf = [](Value root) -> std::optional<std::pair<int64_t, int64_t>> {
    auto a = root.getDefiningOp<memref::AllocOp>();
    if (!a) return std::nullopt;
    auto w = a->getAttrOfType<IntegerAttr>("sa.word");
    auto m = a->getAttrOfType<StringAttr>("sa.mem");
    if (!w || (m && m.getValue() != "acc")) return std::nullopt;
    auto l = a->getAttrOfType<StringAttr>("sa.layout");
    int64_t el = a.getType().getNumElements(), words = l && l.getValue() == "bcast" ? el : (el + 15) / 16;
    return std::make_pair(w.getInt(), w.getInt() + std::max<int64_t>(words, 1));
  };
  auto alias = [&](Value a, Value b) {
    if (a == b) return true;
    auto wa = wordsOf(a), wb = wordsOf(b);
    return wa && wb && wa->first < wb->second && wb->first < wa->second;
  };
  SmallVector<SmallVector<Access>> acc(n);
  for (size_t i = 0; i < n; ++i) acc[i] = accesses(ops[i]);
  SmallVector<SmallVector<size_t>> preds(n);
  for (size_t i = 0; i < n; ++i) {
    llvm::SmallDenseSet<size_t, 8> ps;
    ops[i]->walk([&](Operation *x) {
      for (Value v : x->getOperands())
        if (Operation *d = v.getDefiningOp())
          if (Operation *t = blk.findAncestorOpInBlock(*d); t && t != ops[i]) ps.insert(idx[t]);
    });
    for (size_t p = 0; p < i; ++p) {
      if (ps.contains(p)) continue;
      bool conflict = false;
      for (const Access &x : acc[i])
        for (const Access &y : acc[p])
          if ((x.write || y.write) && alias(x.root, y.root) &&
              (x.root != y.root || (x.lo < y.hi && y.lo < x.hi)))
            conflict = true;
      // (the terminator, the reserves before a scope: kept in place relative to everything)
      if (conflict || ops[i]->hasTrait<OpTrait::IsTerminator>()) ps.insert(p);
    }
    preds[i].assign(ps.begin(), ps.end());
  }
  // an untagged operation: the rank of its earliest-ranked user (a definition
  // comes just before what needs it), else of the last tagged operation before it
  SmallVector<SmallVector<size_t>> succs(n);
  for (size_t i = 0; i < n; ++i)
    for (size_t p : preds[i]) succs[p].push_back(i);
  for (size_t i = n; i-- > 0;) {
    if (rank[i] >= 0) continue;
    double r = 1e18;
    for (size_t s : succs[i])
      if (rank[s] >= 0) r = std::min(r, rank[s]);
    rank[i] = r;
  }
  double lastTag = -1;
  for (size_t i = 0; i < n; ++i) {
    if (ops[i]->hasAttr("sa.moe.part")) lastTag = rank[i];
    else if (rank[i] >= 1e18) rank[i] = std::max(lastTag, 0.0) + 0.5;
  }
  // The order: the GEMV operations (the stream) by rank; after stream operation
  // m, the other ready operations that depend on no stream operation later than
  // m - 1 (the unit hands out commands in order: work behind a GEMV that waits
  // on that GEMV would hold the next one back; expandFfn's rule within a
  // dispatch); what a stream operation needs, just before it.
  SmallVector<bool> isStream(n, false);
  for (size_t i = 0; i < n; ++i)
    ops[i]->walk([&](sahl::GemvOp) { isStream[i] = true; });
  SmallVector<size_t> stream;
  for (size_t i = 0; i < n; ++i)
    if (isStream[i]) stream.push_back(i);
  llvm::stable_sort(stream, [&](size_t a, size_t b) { return rank[a] < rank[b]; });
  SmallVector<int64_t> streamAt(n, -1);
  for (size_t m = 0; m < stream.size(); ++m) streamAt[stream[m]] = int64_t(m);
  // the latest stream operation each one depends on (transitively)
  SmallVector<int64_t> dep(n, -1);
  for (size_t i = 0; i < n; ++i)
    for (size_t p : preds[i]) dep[i] = std::max(dep[i], isStream[p] ? streamAt[p] : dep[p]);
  // and the stream operation of its own part it follows in the expansion's order
  // (expandFfn places a chunk's scale loads after the next chunk's GEMVs: before
  // them, they wait on the LD engine for the epilogue reading their bank)
  SmallVector<int64_t> after(n, -1);
  {
    std::map<double, int64_t> lastOf;
    for (size_t i = 0; i < n; ++i) {
      if (isStream[i]) {
        lastOf[rank[i]] = streamAt[i];
        continue;
      }
      if (auto it = lastOf.find(rank[i]); it != lastOf.end()) after[i] = it->second;
    }
  }
  // a tail's pieces by bank (sa.moe.half), spread over the next expert's first
  // GEMV operations: bank 1's (the copy of the amax there) behind its first
  // chunk's (bank 0), bank 0's behind its second chunk's (bank 1)
  for (size_t i = 0; i < n; ++i) {
    auto h = ops[i]->getAttrOfType<IntegerAttr>("sa.moe.half");
    auto e = ops[i]->getAttrOfType<IntegerAttr>("sa.moe.expert");
    if (!h || !e) continue;
    const double gNext = double(4 * e.getInt() + 2);   // (G of expert j + 1)
    int64_t s0 = -1;
    for (size_t m = 0; m < stream.size() && s0 < 0; ++m)
      if (rank[stream[m]] == gNext) s0 = int64_t(m);
    // (two pieces after each: bank 1's after the first chunk's GEMV operations, bank 0's after the second's)
    auto pc = ops[i]->getAttrOfType<IntegerAttr>("sa.moe.piece");
    const int64_t q = pc ? pc.getInt() / 2 / 2 : 0;
    if (s0 >= 0) after[i] = std::max(after[i], s0 + (h.getInt() ? 0 : 2) + std::min<int64_t>(q, 1));
  }
  SmallVector<bool> done(n, false);
  SmallVector<size_t> order;
  std::function<bool(size_t)> emit = [&](size_t i) -> bool {
    if (done[i]) return true;
    SmallVector<size_t> ps(preds[i]);
    llvm::sort(ps, [&](size_t a, size_t b) { return rank[a] != rank[b] ? rank[a] < rank[b] : a < b; });
    for (size_t p : ps)
      if (!done[p] && (isStream[p] ? false : !emit(p))) return false;
    for (size_t p : ps)
      if (!done[p]) return false;                 // (a stream operation not yet emitted: out of rank order)
    done[i] = true;
    order.push_back(i);
    return true;
  };
  auto readyWork = [&](int64_t upTo) {
    bool any = true;
    while (any) {
      any = false;
      SmallVector<size_t> cand;
      for (size_t i = 0; i < n; ++i)
        if (!done[i] && !isStream[i] && dep[i] <= upTo && after[i] <= upTo + 1 &&
            !ops[i]->hasTrait<OpTrait::IsTerminator>() &&
            llvm::all_of(preds[i], [&](size_t p) { return done[p]; }))
          cand.push_back(i);
      llvm::sort(cand, [&](size_t a, size_t b) { return rank[a] != rank[b] ? rank[a] < rank[b] : a < b; });
      for (size_t i : cand) any |= emit(i);
    }
  };
  for (size_t m = 0; m < stream.size(); ++m) {
    if (!emit(stream[m])) return;                 // (the ranks against a dependency: left as it is)
    readyWork(int64_t(m) - 1);
  }
  readyWork(int64_t(stream.size()));
  for (size_t i = 0; i < n; ++i)
    if (!done[i] && !emit(i)) return;
  if (order.size() != n) return;
  for (size_t i : order) ops[i]->moveBefore(&blk, blk.end());
}

void eraseKernel(sahl::KernelOp k) {
  SmallVector<Operation *> allocs;
  k.walk([&](Operation *o) {
    for (Value v : o->getOperands())
      if (auto a = v.getDefiningOp<memref::AllocOp>(); a && a->getBlock() == k->getBlock()) allocs.push_back(a);
  });
  k.erase();
  for (Operation *a : allocs)
    if (a->getBlock() && a->use_empty()) a->erase();
}

// Prefill's linear layer (LinearPlan with rows): false when it has a form the
// expansion does not write out (the kernel then stays for the lowering).
bool expandLinearRows(sahl::KernelOp k, LinearPlan p, const ::sa::Layout &lay, int64_t d) {
  auto nca = k->getAttrOfType<IntegerAttr>("chunk_tiles");
  if (!nca) return false;
  auto wt = cast<MemRefType>(p.w.getType());
  const int64_t K = wt.getDimSize(1), nt = wt.getDimSize(0), M = p.rows, nb = M / d, nc = nca.getInt();
  const int64_t kc = rowsKBlock(K, lay, d);
  if (nc <= 0 || nt % nc || !kc) return false;
  const int64_t nch = nt / nc, nk = K / kc;
  if (!cast<MemRefType>(p.acc.getType()).getElementType().isInteger(32)) return false;
  linalg::GenericOp epi = p.epi;
  llvm::DenseMap<int, int> kindOf;                  // epilogue input -> 1 chunked, 2 column, 3 row, 4 scalar
  llvm::DenseMap<int, Value> srcOf;
  for (auto &[i, s] : p.chunked) kindOf[i] = 1, srcOf[i] = s;
  for (auto &[i, s] : p.cols) kindOf[i] = 2, srcOf[i] = s;
  for (auto &[i, s] : p.rowv) kindOf[i] = 3, srcOf[i] = s;
  for (auto &[i, s] : p.whole) {
    if (cast<MemRefType>(s.getType()).getRank() != 0) return false;
    kindOf[i] = 4, srcOf[i] = s;
  }
  Expander e{OpBuilder(k), k.getLoc(), d};
  MLIRContext *ctx = k.getContext();
  Type f32 = Float32Type::get(ctx), i8 = IntegerType::get(ctx, 8), i32 = IntegerType::get(ctx, 32);
  // the A strips of the row blocks (per K block)
  SmallVector<SmallVector<Value>> strips(nb);
  for (int64_t rb = 0; rb < nb; ++rb)
    for (int64_t kb = 0; kb < nk; ++kb) {
      Value s = e.alloc({d, kc}, i8, "spad_a", "strip");
      sahl::StripOp::create(e.b, e.loc, e.sub(p.x, {rb * d, kb * kc}, {d, kc}), s);
      strips[rb].push_back(s);
    }
  // per-row and scalar inputs: loaded once, in the broadcast layout
  llvm::DenseMap<int, Value> bc;
  for (auto &[i, s] : p.rowv) {
    Value v = e.alloc({M}, f32, "acc", "packed");
    sahl::LoadOp::create(e.b, e.loc, s, v);
    Value w = e.alloc({M}, f32, "acc", "bcast");
    sahl::BcastOp::create(e.b, e.loc, v, w);
    bc[i] = w;
  }
  for (auto &[i, s] : p.whole) {
    Value v = e.alloc({}, f32, "acc", "packed");
    sahl::LoadOp::create(e.b, e.loc, s, v);
    Value w = e.alloc({}, f32, "acc", "bcast");
    sahl::BcastOp::create(e.b, e.loc, v, w);
    bc[i] = w;
  }
  // two sets of per-column buffers, two banks of weight tiles
  SmallVector<SmallVector<Value>> cols(2);
  for (int set = 0; set < 2; ++set)
    for (size_t m = 0; m < p.cols.size(); ++m) {
      Value c = e.alloc({nc, d}, f32, "acc", "packed");
      sahl::ReserveOp::create(e.b, e.loc, c, false);
      cols[set].push_back(c);
    }
  Value tiles[2];
  for (int bank = 0; bank < 2; ++bank) {
    tiles[bank] = e.alloc({nc, kc, d}, i8, "spad_b", "");
    tiles[bank].getDefiningOp()->setAttr("sa.bank", e.b.getI64IntegerAttr(bank));
  }
  // K block kb of chunk ci's tiles into a bank; a chunk's first block with its per-column inputs
  auto loadTiles = [&](int64_t ci, int64_t kb, int bank, bool withCols = true) {
    int64_t c0 = ci * nc;
    sahl::LoadOp::create(e.b, e.loc, e.sub(p.w, {c0, kb * kc, 0}, {nc, kc, d}), tiles[bank]);
    if (kb == 0 && withCols)
      for (size_t m = 0; m < p.cols.size(); ++m)
        sahl::LoadOp::create(e.b, e.loc, e.sub(p.cols[m].second, {c0, 0}, {nc, d}), cols[ci & 1][m]);
  };
  // one K block: the tiles of chunk ci serve all its row blocks (bank ci & 1).
  // K blocks: the tiles of each (chunk, row block, block) in turn, the banks
  // alternating per load (the next load after the current EX), the blocks
  // accumulated (int32, |sum| <= K x 2^14)
  int bank = 0;
  loadTiles(0, 0, 0);
  Value y = p.store.getDst();
  for (int64_t ci = 0; ci < nch; ++ci) {
    const int64_t c0 = ci * nc;
    for (int64_t rb = 0; rb < nb; ++rb) {
      auto scope = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
      OpBuilder::InsertionGuard guard(e.b);
      e.b.setInsertionPointToEnd(&scope.getBody().emplaceBlock());
      Value acc = e.alloc({d, nc, d}, i32, "acc", "packed");
      if (nk == 1) {
        sahl::MmaOp::create(e.b, e.loc, strips[rb][0], tiles[ci & 1], acc, false);
        if (rb == 0 && ci + 1 < nch) loadTiles(ci + 1, 0, int((ci + 1) & 1));   // the prefetch into the other bank
      } else {
        for (int64_t kb = 0; kb < nk; ++kb) {
          sahl::MmaOp::create(e.b, e.loc, strips[rb][kb], tiles[bank], acc, kb > 0);
          bank ^= 1;
          if (kb + 1 < nk) loadTiles(ci, kb + 1, bank);
          else if (rb + 1 < nb) loadTiles(ci, 0, bank, /*withCols=*/false);   // (this chunk's, still in use)
          else if (ci + 1 < nch) loadTiles(ci + 1, 0, bank);
        }
      }
      Value ys = e.rowsTiles(y, rb * d, c0, nc);
      if (!epi) {
        sahl::StoreOp::create(e.b, e.loc, acc, ys);
        continue;
      }
      // the epilogue on the chunk: the result allocated first (as the lowering did)
      Type ot = cast<MemRefType>(epi.getDpsInits()[0].getType()).getElementType();
      Value out = e.alloc({d, nc, d}, ot, ot.isInteger(8) ? "spad_a" : "acc", "packed");
      sahl::ReserveOp::create(e.b, e.loc, out, false);
      SmallVector<Value> ins;
      int cm = 0;
      for (int in = 0; in < epi.getNumDpsInputs(); ++in) {
        if (epi.getDpsInputs()[in] == p.acc) {
          ins.push_back(acc);
          continue;
        }
        switch (kindOf.lookup(in)) {
        case 1: {
          Type et = cast<MemRefType>(epi.getDpsInputs()[in].getType()).getElementType();
          Value l = e.alloc({d, nc, d}, et, "acc", "packed");
          sahl::LoadOp::create(e.b, e.loc, e.rowsTiles(srcOf[in], rb * d, c0, nc), l);
          ins.push_back(l);
          break;
        }
        case 2: ins.push_back(cols[ci & 1][cm++]); break;
        case 3: ins.push_back(e.sub(bc[in], {rb * d}, {d})); break;
        case 4: ins.push_back(bc[in]); break;
        default: return false;
        }
      }
      auto g = linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ins, ValueRange{out}, epi.getIndexingMapsArray(),
                                         epi.getIteratorTypesArray());
      IRMapping map;
      epi.getRegion().cloneInto(&g.getRegion(), map);
      sahl::StoreOp::create(e.b, e.loc, out, ys);
    }
  }
  eraseKernel(k);
  return true;
}

// Whether nothing before op in its block emits commands (the lowering's
// template body is still empty when it reaches op).
bool firstToEmit(Operation *op) {
  static const char *quiet[] = {"arith.constant", "memref.alloc", "memref.dealloc", "memref.subview", "memref.cast",
                                "memref.dim", "memref.collapse_shape", "hal.interface.binding.subspan",
                                "hal.interface.constant.load", "iree_tensor_ext.dispatch.workload.ordinal",
                                "arith.index_cast", "arith.index_castui", "arith.extui", "arith.shli", "arith.ori", "arith.bitcast",
                                "linalg.fill"};
  if (op->getParentOp() && !isa<func::FuncOp>(op->getParentOp())) return false;
  for (Operation *o = op->getPrevNode(); o; o = o->getPrevNode()) {
    StringRef n = o->getName().getStringRef();
    if (o->getDialect() && o->getDialect()->getNamespace() == "util") continue;
    if (!llvm::is_contained(quiet, n)) return false;
  }
  return true;
}

// Decode's linear layer (LinearPlan without rows).
// (row: one row of a few-row plan, expandLinearFewRows: its output view y, the
// epilogue's maps and iterators over (t, j), the kernel left for the next row)
struct LinearRow {
  Value y;
  SmallVector<AffineMap> maps;
  SmallVector<utils::IteratorType> iters;
};

// (pair: two rows of a few-row plan in one weight stream, GEMV_MR = 2,
// docs/multirow_gemv_design.md §4.1: x the two rows [2, K] (DDR, contiguous),
// q[r] and y[r] each row's plan (its scalars, chunked inputs) and output view;
// row->maps the epilogue's. The accumulator of a chunk [2 nc, D]: per group of
// ncg strips row 0's then row 1's (one GEMV command's results); the epilogue
// per row and group. Row 1's buffers in the bank's words the GEMV path leaves
// free (the A strip's, nc to D nc). rpitch (the unit takes a GEMV row pitch,
// CAPS bit 29, §4.7): the accumulator [2, nc, D], row r's strips contiguous
// (the GEMV commands write row 1's nc words after row 0's), the epilogue per
// row over the chunk, as one row's.)
struct LinearPair {
  Value x;
  LinearPlan q[2];
  Value y[2];
  bool rpitch = false;
};

bool expandLinear(sahl::KernelOp k, LinearPlan p, const ::sa::Layout &lay, int64_t d, int64_t gemvPorts,
                  const LinearRow *row = nullptr, const LinearPair *pair = nullptr) {
  auto nca = k->getAttrOfType<IntegerAttr>("chunk_tiles");
  if (!nca) return false;
  auto wt = cast<MemRefType>(p.w.getType());
  const int64_t K = wt.getDimSize(1), nt = wt.getDimSize(0), nc = nca.getInt();
  if (nc <= 0 || nt % nc || K % d) return false;
  const int64_t nch = nt / nc, cb = lay.cbank, oSw = d * nc, oY = d * nc + nc;
  const int64_t wbytes = nc * K * d, fbytes = 4 * nc * d;
  auto la = k->getAttrOfType<BoolAttr>("loop");
  linalg::GenericOp epi = p.epi;
  // an int8 result (to_i8 into the KV cache) in SPAD_A: its DDR stride per
  // chunk (nc x D bytes) is a third one beside the weights' and the fp32
  // inputs' (LOOP_END has two), so its chunks are written out
  const bool i8Out = epi && cast<MemRefType>(epi.getDpsInits()[0].getType()).getElementType().isInteger(8);
  // the same for a block argmax's results (per chunk its blocks' maxima and indices)
  const bool useLoop = la && la.getValue() && !i8Out && !p.am;
  if (p.am && (row || pair || !epi || i8Out || (nc * d) % p.amB)) return false;
  for (auto &[i, s] : p.whole)
    if (cast<MemRefType>(s.getType()).getRank() != 0) return false;
  if (epi)                                        // every epilogue input of a form written out below
    for (int in = 0; in < epi.getNumDpsInputs(); ++in)
      if (epi.getDpsInputs()[in] != p.acc && !llvm::any_of(p.whole, [&](auto &w) { return w.first == in; }) &&
          !llvm::any_of(p.chunked, [&](auto &c) { return c.first == in; }))
        return false;
  const int R = pair ? 2 : 1;
  auto planOf = [&](int r) -> const LinearPlan & { return pair ? pair->q[r] : p; };
  // (a block argmax: the result stored flat, its destination seen as [N / D, D])
  Value yFlat;
  if (p.am) {
    auto ft = cast<MemRefType>(p.store.getDst().getType());
    if (ft.getRank() != 1 || ft.getDimSize(0) != nt * d) return false;
    OpBuilder ob(k);
    yFlat = memref::ExpandShapeOp::create(ob, k.getLoc(), SmallVector<int64_t>{nt, d}, p.store.getDst(),
                                          SmallVector<ReassociationIndices>{{0, 1}});
  }
  auto yOf = [&](int r) { return pair ? pair->y[r] : row ? row->y : yFlat ? yFlat : p.store.getDst(); };
  auto xt = cast<MemRefType>(p.x.getType());
  for (int r = 0; r < R; ++r)
    if (cast<MemRefType>(yOf(r).getType()).getRank() != 2) return false;
  if (xt.getRank() != 1) return false;
  Type xet = xt.getElementType();
  // K2b: the streaming GEMV unit (int8 x): no A strip, no SPAD_B tiles; each
  // chunk's weights stream into the unit (groups of <= 8 strips). A strip is at
  // most 65535 bytes (row_bytes, K x D): a longer K in blocks of at most 4080
  // (a multiple of D), the first writing the accumulator, the others adding to
  // it (acc; int32, |sum| <= K x 2^14, no overflow below K = 2^17); the
  // epilogue reads it after the last (docs/generality_implementation_plan.md WP6)
  const bool useGemv = gemvPorts != 0;
  const int64_t kBlock = std::min<int64_t>(K, 65535 / d / d * d);
  int64_t ncg = std::min<int64_t>(nc, 8);
  while (nc % ncg) --ncg;
  // a pair: int8 x, row 1's output and chunked inputs in the free words
  // [2 nc, D nc) of the bank. The unit reads row 1's x Q words after row 0's
  // (Q: the command's K / D), so with more than one K block (K > 4080 at D = 16:
  // Llama's down_proj) each block's two rows get a [2, kb] buffer of their own
  // in SPAD_A, one MR = 2 command per block as one row has (G4,
  // docs/multirow_gemv_design.md §4.6)
  if (pair && (!useGemv || !xet.isInteger(8) || int64_t(3 + p.chunked.size()) > d))
    return false;
  const bool hoist = firstToEmit(k) && !useGemv;
  Expander e{OpBuilder(k), k.getLoc(), d};
  MLIRContext *ctx = k.getContext();
  Type f32 = Float32Type::get(ctx), i8 = IntegerType::get(ctx, 8);
  // x -> the A strip (the strip's words first, as the lowering allocated them)
  Value strip;
  if (!useGemv) {
    strip = e.alloc({d, K}, i8, "spad_a", "strip");
    sahl::ReserveOp::create(e.b, e.loc, strip, false);
  }
  Value xl;
  SmallVector<Value> xpb;                         // (a pair over K blocks: block b's [2, kb])
  if (pair && kBlock != K) {
    for (int64_t k0 = 0; k0 < K; k0 += kBlock) {
      const int64_t kb = std::min(kBlock, K - k0);
      Value xb = e.alloc({2, kb}, xet, "spad_a", "packed");
      for (int r = 0; r < 2; ++r)
        sahl::LoadOp::create(e.b, e.loc, e.sub(pair->x, {r, k0}, {1, kb}), e.sub(xb, {r, 0}, {1, kb}));
      xpb.push_back(xb);
    }
  } else {
    xl = pair ? e.alloc({2, K}, xet, "spad_a", "packed")
              : e.alloc({K}, xet, xet.isInteger(8) ? "spad_a" : "acc", "packed");
    sahl::LoadOp::create(e.b, e.loc, pair ? pair->x : p.x, xl);
  }
  if (!useGemv) {
    sahl::StripOp::create(e.b, e.loc, xl, strip);
  } else if (!xet.isInteger(8)) {
    // int32 x (in ACC) -> int8 packed in SPAD_A for the unit (the strip's conversion, one row)
    Value xs = e.alloc({K}, i8, "spad_a", "packed");
    sahl::StripOp::create(e.b, e.loc, xl, xs)->setAttr("sa.packed", e.b.getUnitAttr());
    xl = xs;
  }
  // scalar epilogue inputs: loaded once, in the broadcast layout
  llvm::DenseMap<int, Value> bcs[2];
  for (int r = 0; r < R; ++r)
    for (auto &[i, s] : planOf(r).whole) {
      Value v = e.alloc({}, f32, "acc", "packed");
      sahl::LoadOp::create(e.b, e.loc, s, v);
      Value w = e.alloc({}, f32, "acc", "bcast");
      sahl::BcastOp::create(e.b, e.loc, v, w);
      bcs[r][i] = w;
    }
  // the chunk buffers of the two banks (C3's ACC layout) and the weight banks
  auto placed = [&](ArrayRef<int64_t> shape, Type et, int64_t word) {
    Value v = e.alloc(shape, et, "acc", "packed");
    v.getDefiningOp()->setAttr("sa.word", e.b.getI64IntegerAttr(word));
    return v;
  };
  auto slot = [&](size_t m) { return m == 0 ? oSw : oY + nc * int64_t(m); };
  Value acc[2], outs[2][2], tiles[2];
  SmallVector<Value> colss[2][2];
  // (a pair: row 1's chunked input m shared with row 0's when the same, a per-column one)
  auto shared = [&](size_t m) { return pair && pair->q[1].chunked[m].second == pair->q[0].chunked[m].second; };
  const bool rp = pair && pair->rpitch;
  for (int bank = 0; bank < 2; ++bank) {
    const int64_t c = bank * cb;
    Type aet = cast<MemRefType>(p.acc.getType()).getElementType();
    acc[bank] = rp ? placed({R, nc, d}, aet, c) : placed({R * nc, d}, aet, c);
    for (int r = 0; r < R; ++r) {
      outs[r][bank] = i8Out ? e.alloc({nc, d}, i8, "spad_a", "packed") : placed({nc, d}, f32, r ? c + 2 * nc : c + oY);
      for (size_t m = 0; m < p.chunked.size(); ++m) {
        Type et = cast<MemRefType>(epi.getDpsInputs()[p.chunked[m].first].getType()).getElementType();
        colss[r][bank].push_back(r && shared(m) ? colss[0][bank][m]
                                                : placed({nc, d}, et, r ? c + (3 + int64_t(m)) * nc : c + slot(m)));
      }
    }
    if (useGemv) continue;
    tiles[bank] = e.alloc({nc, K, d}, i8, "spad_b", "");
    tiles[bank].getDefiningOp()->setAttr("sa.bank", e.b.getI64IntegerAttr(bank));
  }
  auto adv = [&](Operation *o, bool dyn, int j) {
    if (dyn) o->setAttr("sa.advance", e.b.getI64IntegerAttr(j));
  };
  // (a block argmax: per ACC bank a group buffer of REDUCE words, one per block:
  // a chunk's REDUCE reads and writes its own bank only, so the next chunk's
  // GEMV into the other bank does not wait for it (the scheduler's bank
  // conflicts). With fewer than D blocks a chunk, a group of D blocks spans both
  // banks: each buffer zeroed once, the other bank's words of it stay zero
  // (D / nb chunks a group, even), and the group's two transposed words added as
  // integers. LEN words of room after a slot: the scheduler checks a REDUCE's
  // destination for LEN words.)
  Value amGroup[2], amT[2], amSum;
  int64_t amNb = 0, amCap = 0;
  if (p.am) {
    amNb = nc * d / p.amB;
    amCap = std::max<int64_t>(amNb, d);
    if (amNb < d ? d % amNb : amNb % d) return false;
    for (int b = 0; b < 2; ++b) {
      amGroup[b] = e.alloc({amCap + nc}, f32, "acc", "bcast");
      if (amNb < d) {
        AffineMap id1 = AffineMap::getMultiDimIdentityMap(1, ctx);
        auto z = linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ValueRange{}, ValueRange{amGroup[b]},
                                           SmallVector<AffineMap>{id1},
                                           SmallVector<utils::IteratorType>{utils::IteratorType::parallel},
                                           [&](OpBuilder &ob, Location loc, ValueRange a) {
                                             linalg::YieldOp::create(ob, loc, ValueRange{a[0]});
                                           });
        z->setAttr("sa.argmax.zero", e.b.getUnitAttr());
        z->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(b));
      }
    }
    if (amNb < d) {
      // the transposed words of each bank (zeroed: a bank without a chunk in the last
      // group) and the merge's sum, allocated here (they live across the chunks' scopes)
      for (int b = 0; b < 3; ++b) {
        Value v = b < 2 ? e.alloc({d}, f32, "acc", "bcast") : e.alloc({2 * d}, IntegerType::get(ctx, 32), "acc", "packed");
        (b < 2 ? amT[b] : amSum) = v;
        AffineMap id1 = AffineMap::getMultiDimIdentityMap(1, ctx);
        auto z = linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ValueRange{}, ValueRange{v},
                                           SmallVector<AffineMap>{id1},
                                           SmallVector<utils::IteratorType>{utils::IteratorType::parallel},
                                           [&](OpBuilder &ob, Location loc, ValueRange a) {
                                             linalg::YieldOp::create(ob, loc, ValueRange{a[0]});
                                           });
        z->setAttr("sa.argmax.zero", e.b.getUnitAttr());
        z->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(b < 2 ? b : 0));
      }
    }
  }
  auto loadChunk = [&](int64_t i, bool dyn) {
    if (!useGemv) {
      auto lw = sahl::LoadOp::create(e.b, e.loc, e.sub(p.w, {i * nc, 0, 0}, {nc, K, d}), tiles[i & 1]);
      adv(lw, dyn, 0);
      if (i == 0 && hoist) lw->setAttr("sa.prefix", e.b.getUnitAttr());
    }
    for (int r = 0; r < R; ++r)
      for (size_t m = 0; m < p.chunked.size(); ++m)
        if (!r || !shared(m))
          adv(sahl::LoadOp::create(e.b, e.loc, e.sub(planOf(r).chunked[m].second, {i * nc, 0}, {nc, d}),
                                   colss[r][i & 1][m]),
              dyn, 1);
  };
  // a block argmax's marker generic (lowered by sahl-to-sahw: SahlLowerGeneric.cpp)
  auto amOp = [&](StringRef what, ValueRange ins, ValueRange outs, int bank) {
    AffineMap id1 = AffineMap::getMultiDimIdentityMap(1, ctx);
    SmallVector<AffineMap> maps;
    for (Value v : llvm::concat<const Value>(ins, outs)) {
      auto t = cast<MemRefType>(v.getType());
      // (a buffer of k D elements: every k-th one; only the lowering reads these ops)
      maps.push_back(t.getDimSize(0) == d ? id1
                                          : AffineMap::get(1, 0, {getAffineDimExpr(0, ctx) * (t.getDimSize(0) / d)}, ctx));
    }
    const size_t nin = ins.size(), nout = outs.size();
    auto g = linalg::GenericOp::create(
        e.b, e.loc, TypeRange{}, ins, outs, maps, SmallVector<utils::IteratorType>{utils::IteratorType::parallel},
        [&](OpBuilder &b, Location loc, ValueRange a) {
          linalg::YieldOp::create(b, loc, a.drop_front(nin).take_front(nout));
        });
    g->setAttr(what, e.b.getUnitAttr());
    g->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(bank));
    return g;
  };
  // a group's merge: the two banks' transposed words added (int32) into the sum, word 0
  // the maxima and word 1 the indices, stored (the sum in bank 0: the merge comes before
  // an even chunk's epilogue, whose next GEMV writes bank 1)
  auto amMerge = [&](int64_t b0, int64_t cnt) {
    auto scope = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
    OpBuilder::InsertionGuard guard(e.b);
    e.b.setInsertionPointToEnd(&scope.getBody().emplaceBlock());
    Value rm = e.alloc({d}, f32, "acc", ""), ri = e.alloc({d}, IntegerType::get(ctx, 32), "acc", "");
    amOp("sa.argmax.merge", {amT[0], amT[1]}, {amSum, rm, ri}, 0);
    sahl::StoreOp::create(e.b, e.loc, e.sub(rm, {0}, {cnt}), e.sub(p.amMax, {b0}, {cnt}));
    sahl::StoreOp::create(e.b, e.loc, e.sub(ri, {0}, {cnt}), e.sub(p.amIdx, {b0}, {cnt}));
  };
  // chunk j's GEMV commands (or its EX) into its bank's accumulator
  auto gemvAt = [&](int64_t j, bool dyn) {
    const int bank = int(j & 1);
    const int64_t i = j;
    if (useGemv)
      for (int64_t g = 0; g < nc; g += ncg)
        for (int64_t k0 = 0; k0 < K; k0 += kBlock) {
          const int64_t kb = std::min(kBlock, K - k0);
          Value xs = !xpb.empty() ? xpb[k0 / kBlock] : kb == K ? xl : e.sub(xl, {k0}, {kb});
          Value as = R == 1 ? e.sub(acc[bank], {g, 0}, {ncg, d})
                     : rp     ? e.sub(acc[bank], {0, g, 0}, {R, ncg, d})
                              : e.sub(acc[bank], {R * g, 0}, {R * ncg, d});
          adv(sahl::GemvOp::create(e.b, e.loc, xs, e.sub(p.w, {i * nc + g, k0, 0}, {ncg, kb, d}), as, k0 > 0),
              dyn, 0);
        }
    else
      sahl::MmaOp::create(e.b, e.loc, strip, tiles[bank], acc[bank], false);
  };
  // (a block argmax: the group merge pending, emitted before the next chunk's epilogue)
  std::optional<std::pair<int64_t, int64_t>> amPending;   // (first block, blocks)
  auto chunkAt = [&](int64_t i, bool dyn, bool prefetch) {
    const int bank = int(i & 1);
    // (a block argmax: the next chunk's GEMV right after this chunk's epilogue, below,
    // so the LD engine goes on while the epilogue's store and REDUCE wait for it)
    if (!p.am || i == 0) gemvAt(i, dyn);
    if (prefetch) loadChunk(i + 1, dyn);
    if (p.am && amPending) {
      amMerge(amPending->first, amPending->second);
      amPending.reset();
    }
    // (a pair: row r's results of group g at acc words R g + r ncg ..., the epilogue per row and group;
    // with a row pitch row r's at r nc, the epilogue per row)
    auto accOf = [&](int r, int64_t g, int64_t n) -> Value {
      if (R == 1) return acc[bank];
      if (rp)
        return memref::CollapseShapeOp::create(e.b, e.loc, e.sub(acc[bank], {r, 0, 0}, {1, nc, d}),
                                               ArrayRef<ReassociationIndices>{{0, 1}, {2}});
      return e.sub(acc[bank], {R * g + r * ncg, 0}, {n, d});
    };
    const bool perRow = R == 1 || rp;             // (the epilogue over the chunk)
    for (int r = 0; r < R; ++r) {
      Value ys = e.sub(yOf(r), {i * nc, 0}, {nc, d});
      if (!epi) {
        if (perRow) adv(sahl::StoreOp::create(e.b, e.loc, accOf(r, 0, nc), ys), dyn, 1);
        else
          for (int64_t g = 0; g < nc; g += ncg)
            adv(sahl::StoreOp::create(e.b, e.loc, accOf(r, g, ncg), e.sub(yOf(r), {i * nc + g, 0}, {ncg, d})), dyn, 1);
        continue;
      }
      const int64_t gs = perRow ? nc : ncg;
      for (int64_t g = 0; g < nc; g += gs) {
        auto part = [&](Value v) { return perRow ? v : e.sub(v, {g, 0}, {gs, d}); };
        SmallVector<Value> ins;
        int cm = 0;
        for (int in = 0; in < epi.getNumDpsInputs(); ++in) {
          if (epi.getDpsInputs()[in] == p.acc) ins.push_back(accOf(r, g, gs));
          else if (bcs[r].count(in)) ins.push_back(bcs[r][in]);
          else if (cm < int(p.chunked.size()) && p.chunked[cm].first == in) ins.push_back(part(colss[r][bank][cm++]));
          else return false;
        }
        Value o = part(outs[r][bank]);
        // (the chunks written out, a block argmax's: each epilogue's temporaries released after it)
        std::optional<OpBuilder::InsertionGuard> eg;
        if (p.am) {
          auto sc = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
          eg.emplace(e.b);
          e.b.setInsertionPointToEnd(&sc.getBody().emplaceBlock());
        }
        auto gn = row ? linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ins, ValueRange{o}, row->maps, row->iters)
                      : linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ins, ValueRange{o},
                                                  epi.getIndexingMapsArray(), epi.getIteratorTypesArray());
        IRMapping map;
        epi.getRegion().cloneInto(&gn.getRegion(), map);
        gn->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(bank));
        if (p.am) {
          if (i + 1 < nch) gemvAt(i + 1, false);
          sahl::StoreOp::create(e.b, e.loc, outs[r][bank], ys);   // (in its scope: the result computed there)
        }
      }
      if (!p.am) adv(sahl::StoreOp::create(e.b, e.loc, outs[r][bank], ys), dyn, 1);
    }
    if (p.am) {
      // the chunk's blocks: REDUCE ARGMAX on the result's words into its bank's
      // group buffer (lane 0 the maximum, lane 1 the index); per group of D blocks
      // (or per chunk of more) the words transposed (word 0 the maxima, word 1 the
      // indices), the two banks' added, stored: 64 bytes, the DMA's 8-byte granule
      // whatever the blocks per chunk
      const int64_t B = p.amB, nb = amNb, cap = amCap, slot = (i * nb) % cap;
      Value flat = memref::CollapseShapeOp::create(e.b, e.loc, outs[0][bank], SmallVector<ReassociationIndices>{{0, 1}});
      Value blocks = memref::ExpandShapeOp::create(e.b, e.loc, SmallVector<int64_t>{nb, B}, flat,
                                                   SmallVector<ReassociationIndices>{{0, 1}});
      Value mx = e.sub(amGroup[bank], {slot}, {nb});
      Value ix = e.alloc({nb}, IntegerType::get(ctx, 32), "acc", "bcast");   // (not written: max_only)
      Value ninf = arith::ConstantOp::create(e.b, e.loc, e.b.getF32FloatAttr(-std::numeric_limits<float>::infinity()));
      linalg::FillOp::create(e.b, e.loc, ValueRange{ninf}, ValueRange{mx});
      auto am = linalg::GenericOp::create(
          e.b, e.loc, TypeRange{}, ValueRange{blocks}, ValueRange{mx, ix}, p.am.getIndexingMapsArray(),
          p.am.getIteratorTypesArray(), [&](OpBuilder &b, Location loc, ValueRange a) {
            Value j = linalg::IndexOp::create(b, loc, 1);
            Value j32 = arith::IndexCastOp::create(b, loc, b.getI32Type(), j);
            Value m = arith::MaximumFOp::create(b, loc, a[0], a[1]);
            Value gt = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, a[0], a[1]);
            Value s = arith::SelectOp::create(b, loc, gt, j32, a[2]);
            linalg::YieldOp::create(b, loc, ValueRange{m, s});
          });
      am->setAttr("sa.argmax.max_only", e.b.getUnitAttr());
      am->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(bank));
      if (nb >= d) {
        // a chunk of whole groups, one bank: each group transposed and stored (in the bank)
        auto scope = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
        OpBuilder::InsertionGuard guard(e.b);
        e.b.setInsertionPointToEnd(&scope.getBody().emplaceBlock());
        for (int64_t j0 = 0; j0 < nb; j0 += d) {
          Value rm = e.alloc({d}, f32, "acc", ""), ri = e.alloc({d}, IntegerType::get(ctx, 32), "acc", "");
          amOp("sa.argmax.group", {e.sub(amGroup[bank], {j0}, {d})}, {rm, ri}, bank);
          sahl::StoreOp::create(e.b, e.loc, rm, e.sub(p.amMax, {i * nb + j0}, {d}));
          sahl::StoreOp::create(e.b, e.loc, ri, e.sub(p.amIdx, {i * nb + j0}, {d}));
        }
      } else {
        // groups of D blocks over both banks: each bank's words transposed after its last
        // chunk of the group (in its bank), the two merged before the next chunk's epilogue
        const int64_t L = cap / nb, g0 = i - i % L, gEnd = std::min(g0 + L, nch) - 1;
        if (i == gEnd || (i + 1 == gEnd))
          amOp("sa.argmax.transpose", {e.sub(amGroup[bank], {0}, {d})}, {amT[bank]}, bank);
        if (i == gEnd) {
          const int64_t cnt = (gEnd - g0 + 1) * nb;
          if (i == nch - 1) amMerge(g0 * nb, cnt);
          else amPending = {g0 * nb, cnt};
        }
      }
    }
    return true;
  };
  loadChunk(0, false);
  int64_t j = 0;
  if (useLoop) {
    const int64_t pairs = (nch - 1) / 2;          // the prefetch of the last pair stays in range
    if (pairs) {
      auto lp = sahl::LoopOp::create(e.b, e.loc, pairs, ArrayRef<int64_t>{2 * wbytes, 2 * fbytes}, Value());
      OpBuilder::InsertionGuard guard(e.b);
      e.b.setInsertionPointToEnd(&lp.getBody().emplaceBlock());
      if (!chunkAt(0, true, true) || !chunkAt(1, true, true)) return false;
      j = 2 * pairs;
    }
  }
  for (int64_t jj = j; jj < nch; ++jj)
    if (!chunkAt(jj, false, jj + 1 < nch)) return false;
  if (!row) eraseKernel(k);
  return true;
}

// Rows r .. r + n - 1 of v (the first dimension n).
static Value rowsOf(OpBuilder &b, Location loc, Value v, int64_t r, int64_t n) {
  auto t = cast<MemRefType>(v.getType());
  SmallVector<OpFoldResult> o, s, st;
  for (int64_t i = 0; i < t.getRank(); ++i) {
    o.push_back(b.getIndexAttr(i == 0 ? r : 0));
    s.push_back(b.getIndexAttr(i == 0 ? n : t.getDimSize(i)));
    st.push_back(b.getIndexAttr(1));
  }
  return memref::SubViewOp::create(b, loc, v, o, s, st);
}

// Row r of v (rank-reduced: the first dimension dropped).
static Value rowOf(OpBuilder &b, Location loc, Value v, int64_t r) {
  auto t = cast<MemRefType>(v.getType());
  SmallVector<OpFoldResult> o, s, st;
  for (int64_t i = 0; i < t.getRank(); ++i) {
    o.push_back(b.getIndexAttr(i == 0 ? r : 0));
    s.push_back(b.getIndexAttr(i == 0 ? 1 : t.getDimSize(i)));
    st.push_back(b.getIndexAttr(1));
  }
  auto rt = memref::SubViewOp::inferRankReducedResultType(t.getShape().drop_front(), t, o, s, st);
  return memref::SubViewOp::create(b, loc, rt, v, o, s, st);
}

// A linear layer of M < D rows on the GEMV unit (docs/multirow_gemv_design.md
// §3.4, §5.3): each row decode's kernel (expandLinear) over its slices: x[r],
// y[r], the chunked inputs' row r, the per-column inputs as they are, a per-row
// input's element r as a scalar; the epilogue over (t, j). The weights stream
// once per row (one row per GEMV command on today's unit), the array's pass of
// D rows avoided. The rows' arithmetic is decode's (bit-exact with it).
bool expandLinearFewRows(sahl::KernelOp k, LinearPlan p, const ::sa::Layout &lay, int64_t d, int64_t gemvPorts,
                         int64_t gemvMr, bool gemvRp = false) {
  if (!gemvPorts || !p.rows || p.rows >= d) return false;
  if (cast<MemRefType>(p.store.getDst().getType()).getRank() != 3) return false;
  OpBuilder b(k);
  Location loc = k.getLoc();
  MLIRContext *ctx = k.getContext();
  // the epilogue's maps over (m, t, j) -> over (t, j): m dropped (a per-row
  // input then a scalar), t and j renumbered
  LinearRow row;
  if (p.epi) {
    for (AffineMap m : p.epi.getIndexingMapsArray()) {
      SmallVector<AffineExpr> rs;
      for (AffineExpr x : m.getResults()) {
        auto de = dyn_cast<AffineDimExpr>(x);
        if (!de) return false;
        if (de.getPosition() == 0) continue;
        rs.push_back(getAffineDimExpr(de.getPosition() - 1, ctx));
      }
      row.maps.push_back(AffineMap::get(2, 0, rs, ctx));
    }
    auto it = p.epi.getIteratorTypesArray();
    row.iters.assign(it.begin() + 1, it.end());
  }
  auto planOf = [&](int64_t r) {
    LinearPlan q = p;
    q.rows = 0;
    q.cols.clear();
    q.rowv.clear();
    q.x = rowOf(b, loc, p.x, r);
    q.chunked.clear();
    for (auto &[i, src] : p.chunked) q.chunked.push_back({i, rowOf(b, loc, src, r)});
    for (auto &[i, src] : p.cols) q.chunked.push_back({i, src});
    llvm::sort(q.chunked, [](auto &a, auto &c) { return a.first < c.first; });
    for (auto &[i, src] : p.rowv) q.whole.push_back({i, rowOf(b, loc, src, r)});
    return q;
  };
  for (int64_t r = 0; r < p.rows;) {
    // two rows in one weight stream (GEMV_MR = 2; a pair this kernel does not
    // write out: one row each)
    if (gemvMr >= 2 && r + 1 < p.rows) {
      LinearPair pr;
      pr.x = rowsOf(b, loc, p.x, r, 2);
      pr.rpitch = gemvRp;
      for (int m = 0; m < 2; ++m) {
        pr.q[m] = planOf(r + m);
        pr.y[m] = rowOf(b, loc, p.store.getDst(), r + m);
      }
      row.y = pr.y[0];
      if (expandLinear(k, pr.q[0], lay, d, gemvPorts, &row, &pr)) {
        r += 2;
        continue;
      }
    }
    LinearPlan q = planOf(r);
    row.y = rowOf(b, loc, p.store.getDst(), r);
    if (!expandLinear(k, q, lay, d, gemvPorts, &row)) return false;
    ++r;
  }
  eraseKernel(k);
  return true;
}

// Decode's gated FFN (FfnPlan, docs/fusion_design.md §4.3, §4.8): per chunk of
// nc output tiles both projections on the GEMV unit (x stays resident in it: no
// SPAD_A write in between), the accumulators side by side in the chunk's ACC
// bank (alternating per chunk), the chunk's scale slices loaded beside them,
// and the gating written straight into its slice of h (a local buffer: no
// store). The chunks overlap: chunk i's gating runs on the VE while chunk
// i + 1's weights stream (its first projection issued before the gating, its
// second after, so the in-order dispatch keeps the unit fed), about
// `kFfnChunks` chunks whatever the capacity allows (3 to 8 model within 2% of
// each other; 6 the best on the four models). Every buffer a chunk's VE work
// touches is in its bank (the scoreboard tracks hazards per bank half):
// h's slices (the even chunks' in bank 0, the odd ones' in bank 1, in the
// chunk scratch), a copy of each scalar input, the temporaries. What follows h
// (the amax, the int8 output) is the generic lowering's, in the chunks'
// pieces: the amax's piece right after each chunk's gating (combined into its
// result with sahl.accumulate), the int8 output's after the last chunk (it
// needs the whole amax). The chunks are written out (no LOOP_END: h's slice
// moves on by a local offset).
static constexpr int64_t kFfnChunks = 6;

// (row: one row of a few-row plan, expandFfnFewRows: the gating's maps and
// iterators over n; what follows h left to the lowering, h reserved by the
// caller, the kernel left for the next row)
struct FfnRow {
  SmallVector<AffineMap> maps;
  SmallVector<utils::IteratorType> iters;
};

// (pair: two rows in one weight stream per projection, GEMV_MR = 2,
// docs/multirow_gemv_design.md §4.1: x the two rows [2, K] (DDR), out[r] row
// r's h, whole[r] its scalar inputs. Each accumulator [2 nc, D]: per group of
// ncg strips row 0's then row 1's; the gating per row and group; the scales
// (per column) shared. rpitch (the unit takes a GEMV row pitch, CAPS bit 29, §4.7):
// each accumulator [2, nc, D], row r's strips contiguous, the GEMV commands
// writing row 1's a pitch of nc words after row 0's; the gating per row over
// the chunk, as one row's.)
struct FfnPair {
  Value x;
  Value out[2];
  SmallVector<std::pair<int, Value>> whole[2];
  bool rpitch = false;
  // (rpitch: a piece of row r's amax over a slice of its h, right after the row's
  // gating of a chunk; FfnTail::amaxPiece)
  std::function<void(OpBuilder &, Location, int64_t, Value, int64_t)> amax;
  // (rpitch, out: h split over the banks, row r's slice of chunk i in chunk i's
  // bank, so that a chunk's gating touches only its own bank, as the next
  // chunk's GEMVs write the other: the scoreboard tracks hazards per bank half)
  SmallVector<SmallVector<Value>> *hs = nullptr;
};

// (lastOut: the last operation of what follows h, the int8 output: a fused
// MoE layer's scope ends there)
// A reduction whose combiner is a max of the element (or its absolute value)
// and the accumulator: its partial results combine with a max, in any order.
static bool maxOnly(linalg::GenericOp red) {
  Block &b = red.getRegion().front();
  if (b.getNumArguments() != 2) return false;
  auto y = cast<linalg::YieldOp>(b.getTerminator());
  auto mx = y.getNumOperands() == 1 ? y.getOperand(0).getDefiningOp() : nullptr;
  if (!mx || !isa<arith::MaximumFOp>(mx)) return false;
  for (Operation &o : b.without_terminator())
    if (!isa<arith::MaximumFOp, math::AbsFOp>(o)) return false;
  Value acc = b.getArgument(1);
  return (mx->getOperand(0) == acc) != (mx->getOperand(1) == acc) && acc.hasOneUse();
}

// (SA_EXPAND_STATS: the check of expandFfn that refused, a pair's two rows
// falling back to one at a time)
static bool ffnRefused(int line) {
  if (getenv("SA_EXPAND_STATS")) llvm::errs() << "sa-expand: ffn refused at SahlExpandKernels.cpp:" << line << "\n";
  return false;
}

bool expandFfn(sahl::KernelOp k, FfnPlan p, const ::sa::Layout &lay, int64_t d, int64_t gemvPorts,
               const FfnRow *row = nullptr, const FfnPair *pair = nullptr, Operation **lastOut = nullptr,
               Operation **chunksOut = nullptr, bool amaxBanks = false) {
  if (!gemvPorts) return ffnRefused(__LINE__);
  auto wt = cast<MemRefType>(p.w[0].getType());
  const int64_t K = wt.getDimSize(1), nt = wt.getDimSize(0), cb = lay.cbank, scr = lay.scr;
  const int64_t nch_ = int64_t(p.chunked.size()), nw = int64_t(p.whole.size());
  if (K % d) return ffnRefused(__LINE__);
  // what follows h: an amax (a max reduction of h into a scalar) and an
  // element-wise op of h and scalars (the int8 output), both over N
  const int64_t N = nt * d;
  linalg::GenericOp red, ew;
  SmallVector<Operation *> outUsers;
  if (!row) outUsers.assign(p.out.getUsers().begin(), p.out.getUsers().end());
  for (Operation *u : outUsers) {
    auto g = dyn_cast<linalg::GenericOp>(u);
    if (!g || g == p.epi || g->getBlock() != k->getBlock() || g->isBeforeInBlock(k) || g.getNumDpsInits() != 1 ||
        g.getNumLoops() != 1)
      continue;
    // (the nearest after the kernel: h's buffer may be reused by a later kernel's,
    // a fused MoE layer's next expert)
    auto nearer = [&](linalg::GenericOp cur) { return !cur || g->isBeforeInBlock(cur); };
    if (g.getNumReductionLoops() && g.getNumDpsInputs() == 1 && cast<MemRefType>(g.getDpsInits()[0].getType()).getRank() == 0) {
      if (nearer(red)) red = g;
    } else if (!g.getNumReductionLoops() && cast<MemRefType>(g.getDpsInits()[0].getType()).getNumElements() == N &&
               llvm::all_of(g.getDpsInputs(), [&](Value v) {
                 return v == p.out || cast<MemRefType>(v.getType()).getRank() == 0;
               })) {
      if (nearer(ew)) ew = g;
    }
  }
  if (ew && red && ew->isBeforeInBlock(red)) ew = {};
  // h split over the banks when nothing else reads it, and the amax moved into
  // the chunks when nothing between the kernel and it touches h or its result
  bool split = red && ew && llvm::all_of(p.out.getUsers(), [&](Operation *u) {
                 return u == p.epi.getOperation() || u == red.getOperation() || u == ew.getOperation() ||
                        isa<memref::DeallocOp>(u);
               });
  // (the amax's own initial fill after the kernel, a fused MoE layer's: moved
  // before it when nothing between the two reads the amax's buffer)
  SmallVector<Operation *> hoist;
  for (Operation *o = k->getNextNode(); split && o && o != red.getOperation(); o = o->getNextNode()) {
    if (auto fl = dyn_cast<linalg::FillOp>(o); fl && fl.getDpsInits()[0] == red.getDpsInits()[0]) {
      Value a = red.getDpsInits()[0];
      Operation *def = a.getDefiningOp();
      // (the buffer's allocation and the fill's constant move with it when after the kernel)
      auto movable = [&](Operation *dv) {
        return !dv || dv->getBlock() != k->getBlock() || dv->isBeforeInBlock(k) ||
               (isa<memref::AllocOp, arith::ConstantOp>(dv) && !dv->getNumOperands());
      };
      Operation *cst = fl.getDpsInputs()[0].getDefiningOp();
      if (def && movable(def) && movable(cst) &&
          llvm::all_of(a.getUsers(), [&](Operation *u) {
            Operation *t = k->getBlock()->findAncestorOpInBlock(*u);
            return u == o || (t && (t == red.getOperation() || red->isBeforeInBlock(t)));
          })) {
        for (Operation *dv : {def, cst})
          if (dv && dv->getBlock() == k->getBlock() && !dv->isBeforeInBlock(k) && !llvm::is_contained(hoist, dv))
            hoist.push_back(dv);
        hoist.push_back(o);
        continue;
      }
    }
    for (Value v : o->getOperands())
      if (v == p.out || v == red.getDpsInits()[0]) split = false;
  }
  if (split)
    for (Operation *o : hoist) o->moveBefore(k);
  // a bank's scratch holds both accumulators, the chunked inputs, its half of
  // h's slices (split) and a copy of each scalar input; the gating's
  // temporaries (one of nc words per operation, the generic lowering) take at
  // most half of a bank above the scratch
  int64_t steps = 0;
  for (Operation &o : p.epi.getRegion().front().without_terminator())
    if (!isa<arith::TruncIOp, arith::SIToFPOp, arith::ExtSIOp>(o)) ++steps;
  const int64_t R = pair ? 2 : 1;
  // (a pair's h split over the banks, hs: each bank's half reserved above its scratch)
  const bool hsplit = pair && pair->rpitch && pair->hs;
  auto fits = [&](int64_t c) {
    return (2 * R + nch_) * c + (split ? (nt / c + 1) / 2 * c : 0) + R * nw <= scr;
  };
  int64_t nc = std::min<int64_t>((cb - scr) / (2 * std::max<int64_t>(steps, 1)), std::max<int64_t>(nt / kFfnChunks, 1));
  while (nc > 1 && (nt % nc || !fits(nc))) --nc;
  if (nc < 1 || !fits(nc)) return ffnRefused(__LINE__);
  int64_t ncg = std::min<int64_t>(nc, 8);
  while (nc % ncg) --ncg;
  // chunk i: strips [cs[i], cs[i] + cn[i]). nc each, but for a pair with a split h
  // (§4.9) the last ones taper (..., 4, 2, 1, 1 groups of ncg): a chunk's gating
  // (about 0.4 of its stream for Llama's pair) then hides under the next one's,
  // and only the last, one group's, is left after the weight stream
  SmallVector<int64_t> cs, cn;
  {
    SmallVector<int64_t> taper;
    int64_t tsum = 0;
    if (hsplit && nt / nc >= 2)
      for (int64_t t = ncg; t < nc && tsum + t <= nt - nc; t = taper.size() == 1 ? t : 2 * t) {
        taper.push_back(t);
        tsum += t;
      }
    const int64_t full = (nt - tsum) / nc, left = nt - tsum - full * nc;
    for (int64_t i = 0; i < full; ++i) cn.push_back(nc);
    if (left) cn.push_back(left);
    for (auto it = taper.rbegin(); it != taper.rend(); ++it) cn.push_back(*it);
    llvm::sort(cn, [](int64_t a, int64_t b) { return a > b; });
    for (int64_t c = 0, i = 0; i < int64_t(cn.size()); c += cn[i++]) cs.push_back(c);
    if (llvm::any_of(cn, [&](int64_t c) { return c % ncg; })) return ffnRefused(__LINE__);
  }
  const int64_t nch = int64_t(cn.size()), kBlock = std::min<int64_t>(K, 65535 / d / d * d), oH = (2 * R + nch_) * nc;
  const int64_t oW = oH + (split ? (nch + 1) / 2 * nc : 0);
  if (pair && (kBlock != K || split)) return ffnRefused(__LINE__);  // (a pair: one K block, x's rows contiguous)
  Expander e{OpBuilder(k), k.getLoc(), d};
  MLIRContext *ctx = k.getContext();
  Type f32 = Float32Type::get(ctx), i32 = IntegerType::get(ctx, 32);
  auto placed = [&](ArrayRef<int64_t> shape, Type et, int64_t word) {
    Value v = e.alloc(shape, et, "acc", "packed");
    v.getDefiningOp()->setAttr("sa.word", e.b.getI64IntegerAttr(word));
    return v;
  };
  if (!split && !row) sahl::ReserveOp::create(e.b, e.loc, p.out, false);   // h: kept over the chunks' scopes
  Value xl = pair ? e.alloc({2, K}, IntegerType::get(ctx, 8), "spad_a", "packed")
                  : e.alloc({K}, IntegerType::get(ctx, 8), "spad_a", "packed");
  sahl::LoadOp::create(e.b, e.loc, pair ? pair->x : p.x, xl);
  // the scalar inputs: one copy per bank (each chunk broadcasts its own; a pair:
  // per row), or, an fp32 scalar only multiplied (onlyScaled), the DDR source
  // itself: the lowering gives it to the multiplications as a dynamic A (a
  // PARAM), no copy, no broadcast, no command of its own
  llvm::DenseMap<int, Value> scs[2][2];
  Block &epiBody = p.epi.getRegion().front();
  for (int64_t r = 0; r < R; ++r) {
    const auto &wh = pair ? pair->whole[r] : p.whole;
    if (int64_t(wh.size()) != nw) return ffnRefused(__LINE__);
    for (int64_t q = 0; q < nw; ++q)
      for (int bank = 0; bank < 2; ++bank) {
        auto wt = cast<MemRefType>(wh[q].second.getType());
        if (wt.getRank() == 0 && wt.getElementType().isF32() && onlyScaled(epiBody.getArgument(wh[q].first))) {
          scs[r][bank][wh[q].first] = wh[q].second;
          continue;
        }
        Value v = placed({}, f32, bank * cb + oW + r * nw + q);
        sahl::LoadOp::create(e.b, e.loc, wh[q].second, v);
        scs[r][bank][wh[q].first] = v;
      }
  }
  const bool rp = pair && pair->rpitch;
  Value acc[2][2], hb[2];
  SmallVector<Value> cols[2];
  for (int bank = 0; bank < 2; ++bank) {
    for (int j = 0; j < 2; ++j)
      acc[bank][j] = rp ? placed({R, nc, d}, i32, bank * cb + j * R * nc) : placed({R * nc, d}, i32, bank * cb + j * R * nc);
    for (int64_t m = 0; m < nch_; ++m) cols[bank].push_back(placed({nc * d}, f32, bank * cb + (2 * R + m) * nc));
    if (split) hb[bank] = placed({(nch + 1) / 2 * nc * d}, f32, bank * cb + oH);
    if (hsplit) {
      hb[bank] = e.alloc({R * ((nch + 1) / 2) * nc * d}, f32, "acc", "packed");
      sahl::ReserveOp::create(e.b, e.loc, hb[bank], false)->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(bank));
    }
  }
  // a pair's split h: row r's slice of chunk i in chunk i's bank (the views made
  // here, at the kernel: the tail's output pieces read them after it)
  if (hsplit) {
    pair->hs->assign(R, {});
    for (int64_t r = 0; r < R; ++r)
      for (int64_t i = 0; i < nch; ++i)
        (*pair->hs)[r].push_back(e.sub(hb[i & 1], {(i / 2 * R + r) * nc * d}, {cn[i] * d}));
  }
  auto hSlice = [&](Expander &x, int64_t i) {
    return split ? x.sub(hb[i & 1], {i / 2 * nc * d}, {nc * d}) : x.sub(p.out, {i * nc * d}, {nc * d});
  };
  // group g's results: [R ncg, D] at word R g (row 1's after row 0's), or with a
  // row pitch [2, ncg, D], row r's at word r nc + g
  auto accOf = [&](int64_t i, int j, int64_t g) {
    return rp ? e.sub(acc[i & 1][j], {0, g, 0}, {R, ncg, d}) : e.sub(acc[i & 1][j], {R * g, 0}, {R * ncg, d});
  };
  auto gemvGroup = [&](int64_t i, int j, int64_t g) {
    for (int64_t k0 = 0; k0 < K; k0 += kBlock) {
      const int64_t kb = std::min(kBlock, K - k0);
      Value xs = kb == K ? xl : e.sub(xl, {k0}, {kb});
      sahl::GemvOp::create(e.b, e.loc, xs, e.sub(p.w[j], {cs[i] + g, k0, 0}, {ncg, kb, d}), accOf(i, j, g), k0 > 0);
    }
  };
  auto gemvs = [&](int64_t i, int j) {
    for (int64_t g = 0; g < cn[i]; g += ncg) gemvGroup(i, j, g);
  };
  auto scales = [&](int64_t i) {
    for (int64_t m = 0; m < nch_; ++m)
      sahl::LoadOp::create(e.b, e.loc, e.sub(p.chunked[m].second, {cs[i] * d}, {cn[i] * d}),
                           cn[i] == nc ? cols[i & 1][m] : e.sub(cols[i & 1][m], {0}, {cn[i] * d}));
  };
  // (amaxBanks, a max of h: the odd chunks' amax pieces into a scalar of their own
  // in bank 1, merged into the amax after the chunks; an odd chunk's piece then
  // writes nothing in bank 0, where the next chunk's GEMV commands write: max is
  // exact in any order)
  Value amax1, amax1v;                             // (its [1] buffer, the pieces' rank-0 view of it)
  Value amax0, amax0v, amaxFill;                   // (the amax, its [1] buffer, its initial value)
  if (split && amaxBanks && nch > 1 && maxOnly(red)) {
    amax1v = memref::AllocOp::create(e.b, e.loc, MemRefType::get({1}, f32));
    if (Operation *d0 = red.getDpsInits()[0].getDefiningOp())
      for (NamedAttribute a : d0->getDiscardableAttrs()) amax1v.getDefiningOp()->setAttr(a.getName(), a.getValue());
    amax1 = memref::SubViewOp::create(e.b, e.loc, MemRefType::get({}, f32, StridedLayoutAttr::get(ctx, 0, {})),
                                      amax1v, ArrayRef<OpFoldResult>{e.b.getIndexAttr(0)},
                                      ArrayRef<OpFoldResult>{e.b.getIndexAttr(1)},
                                      ArrayRef<OpFoldResult>{e.b.getIndexAttr(1)});
    // (its initial value: the amax's fill)
    linalg::FillOp fl;
    for (Operation *u : red.getDpsInits()[0].getUsers())
      if (auto f = dyn_cast<linalg::FillOp>(u); f && f->getBlock() == k->getBlock() && f->isBeforeInBlock(k)) fl = f;
    if (fl) {
      amaxFill = fl.getDpsInputs()[0];
      linalg::FillOp::create(e.b, e.loc, amaxFill, amax1);
      // the amax itself a view of a [1] buffer too (its copy into amax1 after the
      // merge reads it as a vector: the odd pieces of the int8 output read the copy)
      Value a0 = red.getDpsInits()[0];
      auto al = a0.getDefiningOp<memref::AllocOp>();
      if (al) {
        OpBuilder ab(al->getBlock(), std::next(al->getIterator()));
        amax0v = memref::AllocOp::create(ab, al.getLoc(), MemRefType::get({1}, f32));
        for (NamedAttribute a : al->getDiscardableAttrs()) amax0v.getDefiningOp()->setAttr(a.getName(), a.getValue());
        Value v0 = memref::SubViewOp::create(ab, al.getLoc(), cast<MemRefType>(amax1.getType()), amax0v,
                                             ArrayRef<OpFoldResult>{ab.getIndexAttr(0)},
                                             ArrayRef<OpFoldResult>{ab.getIndexAttr(1)},
                                             ArrayRef<OpFoldResult>{ab.getIndexAttr(1)});
        // (the users take the view: a rank-0 memref of a strided layout)
        a0.replaceAllUsesWith(v0);
        al.erase();
        amax0 = v0;
      }
    } else {
      amax1 = {};
    }
  }
  if (!amax0) amax0 = split ? red.getDpsInits()[0] : Value();
  // a piece of g (the amax or the int8 output) over chunk i's slice of h
  auto piece = [&](OpBuilder &ib, linalg::GenericOp g, int64_t i, bool reduce) {
    Expander pe{ib, g.getLoc(), d};
    SmallVector<Value> ins;
    for (Value v : g.getDpsInputs())
      ins.push_back(v == p.out ? hSlice(pe, i) : !reduce && amax0v && (i & 1) && v == amax0 ? amax1 : v);
    Value o = reduce ? (amax1 && (i & 1) ? amax1 : g.getDpsInits()[0])
                     : pe.sub(g.getDpsInits()[0], {i * nc * d}, {nc * d});
    auto c = linalg::GenericOp::create(ib, g.getLoc(), TypeRange{}, ins, ValueRange{o}, g.getIndexingMapsArray(),
                                       g.getIteratorTypesArray());
    IRMapping map;
    g.getRegion().cloneInto(&c.getRegion(), map);
    if (reduce && i >= (amax1 ? 2 : 1)) c->setAttr("sahl.accumulate", UnitAttr::get(ctx));
    return c;
  };
  // a pair with a row pitch: row r's gating over strips [g0, g0 + n) of chunk i
  // (its accumulators' strips, the scales' slice, row r's scalars, h[r]'s slice),
  // then the row's amax piece over it
  auto gatingRp = [&](int64_t i, int64_t r, int64_t g0, int64_t n) -> bool {
    const int bank = int(i & 1);
    SmallVector<Value> ins;
    for (int in = 0; in < p.epi.getNumDpsInputs(); ++in) {
      if (in == p.accIn[0] || in == p.accIn[1]) {
        Value a = e.sub(acc[bank][in == p.accIn[0] ? 0 : 1], {r, g0, 0}, {1, n, d});
        ins.push_back(memref::CollapseShapeOp::create(e.b, e.loc, a, ArrayRef<ReassociationIndices>{{0, 1, 2}}));
      } else if (scs[r][bank].count(in)) {
        ins.push_back(scs[r][bank][in]);
      } else {
        auto it = llvm::find_if(p.chunked, [&](auto &c) { return c.first == in; });
        if (it == p.chunked.end()) return ffnRefused(__LINE__);
        Value c = cols[bank][it - p.chunked.begin()];
        ins.push_back(n == nc ? c : e.sub(c, {g0 * d}, {n * d}));
      }
    }
    Value o = hsplit && g0 == 0 && n == cn[i] ? (*pair->hs)[r][i] : e.sub(pair->out[r], {(cs[i] + g0) * d}, {n * d});
    auto gn = linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ins, ValueRange{o}, row->maps, row->iters);
    IRMapping map;
    p.epi.getRegion().cloneInto(&gn.getRegion(), map);
    gn->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(bank));
    if (pair->amax) pair->amax(e.b, e.loc, r, o, bank);     // (the row's amax piece over its slice)
    return true;
  };
  if (split) {
    auto r0 = sahl::ReserveOp::create(e.b, e.loc, red.getDpsInits()[0], true);
    if (amax1) {
      r0->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(0));
      sahl::ReserveOp::create(e.b, e.loc, amax1v, true)->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(1));
    }
  }
  gemvs(0, 0);
  gemvs(0, 1);
  scales(0);
  for (int64_t i = 0; i < nch; ++i) {
    const int bank = int(i & 1);
    // a pair: this chunk's gating, R nc / ncg groups of element-wise commands,
    // interleaved with the next chunk's GEMV commands (one group after each).
    // The unit hands out commands in order, each when its engine takes it: a
    // run of the gating's commands (10 per group, 8 groups for Llama) behind a
    // GEMV keeps the next GEMV from the weight stream until the VE has taken
    // them all, and the stream waits on the VE (Llama decode2, the pair: LD
    // idle 3.2M of 12.1M cycles, about 0.84 of the VE's active time).
    const bool inter = pair && i + 1 < nch;
    SmallVector<std::pair<int, int64_t>> nextG;   // (projection, group) of chunk i + 1, in issue order
    if (inter) {
      for (int j = 0; j < 2; ++j)
        for (int64_t g = 0; g < cn[i + 1]; g += ncg) nextG.push_back({j, g});
    } else if (i + 1 < nch) {
      gemvs(i + 1, 0);
    }
    size_t nextAt = 0;
    auto nextGemv = [&]() {
      if (nextAt < nextG.size()) {
        gemvGroup(i + 1, nextG[nextAt].first, nextG[nextAt].second);
        ++nextAt;
      }
    };
    auto scope = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, /*spad_from=*/IntegerAttr());
    if (rp) {
      // per row: its accumulators' strips, the scales, row r's scalars, h[r]'s slice;
      // the next chunk's GEMV commands spread before the two
      OpBuilder::InsertionGuard guard(e.b);
      e.b.setInsertionPointToEnd(&scope.getBody().emplaceBlock());
      for (int64_t r = 0; r < R; ++r) {
        const size_t upTo = (nextG.size() * size_t(r + 1) + R - 1) / R;
        while (nextAt < upTo) nextGemv();
        // (a scope per row: its temps released before the next row's, so that both
        // rows' fit in the chunk's bank)
        auto rs = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, /*spad_from=*/IntegerAttr());
        OpBuilder::InsertionGuard rg(e.b);
        e.b.setInsertionPointToEnd(&rs.getBody().emplaceBlock());
        if (!gatingRp(i, r, 0, cn[i])) return ffnRefused(__LINE__);
      }
    } else if (pair) {
      // per row and group: the accumulators' rows, the scales' slice, row r's scalars, h[r]'s slice
      OpBuilder::InsertionGuard guard(e.b);
      e.b.setInsertionPointToEnd(&scope.getBody().emplaceBlock());
      for (int64_t r = 0; r < R; ++r)
        for (int64_t g = 0; g < nc; g += ncg) {
          nextGemv();
          SmallVector<Value> ins;
          for (int in = 0; in < p.epi.getNumDpsInputs(); ++in) {
            if (in == p.accIn[0] || in == p.accIn[1]) {
              Value a = e.sub(acc[bank][in == p.accIn[0] ? 0 : 1], {R * g + r * ncg, 0}, {ncg, d});
              ins.push_back(memref::CollapseShapeOp::create(e.b, e.loc, a, ArrayRef<ReassociationIndices>{{0, 1}}));
            } else if (scs[r][bank].count(in)) {
              ins.push_back(scs[r][bank][in]);
            } else {
              auto it = llvm::find_if(p.chunked, [&](auto &c) { return c.first == in; });
              if (it == p.chunked.end()) return ffnRefused(__LINE__);
              ins.push_back(e.sub(cols[bank][it - p.chunked.begin()], {g * d}, {ncg * d}));
            }
          }
          Value o = e.sub(pair->out[r], {(i * nc + g) * d}, {ncg * d});
          auto gn = linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ins, ValueRange{o}, row->maps, row->iters);
          IRMapping map;
          p.epi.getRegion().cloneInto(&gn.getRegion(), map);
          gn->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(bank));
        }
    } else {
      OpBuilder::InsertionGuard guard(e.b);
      e.b.setInsertionPointToEnd(&scope.getBody().emplaceBlock());
      SmallVector<Value> ins;
      auto &sc = scs[0];
      for (int in = 0; in < p.epi.getNumDpsInputs(); ++in) {
        if (in == p.accIn[0] || in == p.accIn[1]) {
          Value a = acc[bank][in == p.accIn[0] ? 0 : 1];
          ins.push_back(memref::CollapseShapeOp::create(e.b, e.loc, a, ArrayRef<ReassociationIndices>{{0, 1}}));
        } else if (sc[bank].count(in)) {
          ins.push_back(sc[bank][in]);
        } else {
          auto it = llvm::find_if(p.chunked, [&](auto &c) { return c.first == in; });
          if (it == p.chunked.end()) return ffnRefused(__LINE__);
          ins.push_back(cols[bank][it - p.chunked.begin()]);
        }
      }
      auto g = row ? linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ins, ValueRange{hSlice(e, i)}, row->maps,
                                               row->iters)
                   : linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ins, ValueRange{hSlice(e, i)},
                                               p.epi.getIndexingMapsArray(), p.epi.getIteratorTypesArray());
      IRMapping map;
      p.epi.getRegion().cloneInto(&g.getRegion(), map);
      g->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(bank));
      if (split) piece(e.b, red, i, true)->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(bank));
    }
    if (inter) {
      while (nextAt < nextG.size()) nextGemv();
      scales(i + 1);
    } else if (i + 1 < nch) {
      gemvs(i + 1, 1);
      scales(i + 1);
    }
  }
  if (amax1) {                                     // amax = max(amax, amax1): the amax over amax1's [1]
    auto mg = linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ValueRange{amax1v}, ValueRange{red.getDpsInits()[0]},
                                        red.getIndexingMapsArray(), red.getIteratorTypesArray());
    IRMapping map;
    red.getRegion().cloneInto(&mg.getRegion(), map);
    mg->setAttr("sahl.accumulate", UnitAttr::get(ctx));
    mg->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(0));
    if (amax0v) {                                  // amax1 = the amax (max(|amax|, fill) = amax: exact)
      linalg::FillOp::create(e.b, e.loc, amaxFill, amax1);
      auto cp = linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ValueRange{amax0v}, ValueRange{amax1},
                                          red.getIndexingMapsArray(), red.getIteratorTypesArray());
      IRMapping cmap;
      red.getRegion().cloneInto(&cp.getRegion(), cmap);
      cp->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(1));
    }
  }
  if (chunksOut) *chunksOut = k->getPrevNode();    // (the chunks' last operation)
  // the pieces after the kernel: the int8 output (and the amax when not moved into the chunks)
  Operation *lastPiece = nullptr;
  auto pieces = [&](linalg::GenericOp g, bool reduce) {
    OpBuilder pb(g);
    sahl::ReserveOp::create(pb, g.getLoc(), g.getDpsInits()[0], reduce);
    for (int64_t i = 0; i < nch; ++i) {
      auto s = sahl::ScopeOp::create(pb, g.getLoc(), /*keep=*/true, /*spad_from=*/IntegerAttr());
      OpBuilder ib = OpBuilder::atBlockEnd(&s.getBody().emplaceBlock());
      auto pg = piece(ib, g, i, reduce);
      // (amaxBanks, a fused MoE layer's: a split h's piece in its slice's bank, the
      // bank marked for the schedule: the next expert's first GEMV commands write the other)
      if (amax1 && split) {
        pg->setAttr("sa.prefer_bank", ib.getI64IntegerAttr(i & 1));
        s->setAttr("sa.moe.half", ib.getI64IntegerAttr(i & 1));
        s->setAttr("sa.moe.piece", ib.getI64IntegerAttr(i));
      }
      lastPiece = s;
    }
    g.erase();
  };
  if (split) red.erase();
  else if (red && nch > 1) pieces(red, true);
  if (lastOut) *lastOut = ew ? ew.getOperation() : nullptr;
  if (ew && (split || nch > 1)) {
    pieces(ew, false);
    if (lastOut) *lastOut = lastPiece;
  }
  if (!row) eraseKernel(k);                       // (split: h's buffer goes with it, unused)
  return true;
}

// A GEMV of a local x into a local accumulator (GemvAccPlan): the strips in
// groups of at most 8 per command, K in blocks of at most 65535 bytes per strip
// (the first writes the accumulator, the others add to it), as expandLinear's.
bool expandGemvAcc(sahl::KernelOp k, const GemvAccPlan &p, int64_t d, int64_t gemvMr, bool gemvRp) {
  auto wt = cast<MemRefType>(p.w.getType());
  const int64_t nt = wt.getDimSize(0), K = wt.getDimSize(1);
  // x packed in SPAD_A, the accumulator packed in ACC (the plan's choice, checked)
  auto placeAs = [&](Value v, StringRef mem) {
    Operation *a = v.getDefiningOp();
    auto m = a->getAttrOfType<StringAttr>("sa.mem");
    auto l = a->getAttrOfType<StringAttr>("sa.layout");
    if ((m && m.getValue() != mem) || (l && l.getValue() != "packed")) {
      if (getenv("SA_EXPAND_STATS"))
        llvm::errs() << "sa-expand: gemv_acc: " << mem << " buffer placed " << (m ? m.getValue() : "") << " / "
                     << (l ? l.getValue() : "") << "\n";
      return false;
    }
    OpBuilder b(a);
    a->setAttr("sa.mem", b.getStringAttr(mem));
    a->setAttr("sa.layout", b.getStringAttr("packed"));
    return true;
  };
  if (!placeAs(p.x, "spad_a") || !placeAs(p.acc, "acc")) return false;
  Expander e{OpBuilder(k), k.getLoc(), d};
  const int64_t kBlock = std::min<int64_t>(K, 65535 / d / d * d);
  int64_t ncg = std::min<int64_t>(nt, 8);
  while (nt % ncg) --ncg;
  auto xt = cast<MemRefType>(p.x.getType());
  if (xt.getRank() == 1) {
    for (int64_t g = 0; g < nt; g += ncg)
      for (int64_t k0 = 0; k0 < K; k0 += kBlock) {
        const int64_t kb = std::min(kBlock, K - k0);
        Value xs = kb == K ? p.x : e.sub(p.x, {k0}, {kb});
        sahl::GemvOp::create(e.b, e.loc, xs, e.sub(p.w, {g, k0, 0}, {ncg, kb, d}), e.sub(p.acc, {g, 0}, {ncg, d}), k0 > 0);
      }
    eraseKernel(k);
    return true;
  }
  // M rows: two in one weight stream where the unit takes them (GEMV_MR = 2; x's
  // rows contiguous: K in one block; the accumulator's rows a pitch apart unless
  // a command covers all strips), else one at a time
  const int64_t M = xt.getDimSize(0);
  const bool two = gemvMr >= 2 && kBlock == K && (ncg == nt || gemvRp);
  for (int64_t r = 0; r < M;) {
    const int64_t m = two && r + 1 < M ? 2 : 1;
    for (int64_t g = 0; g < nt; g += ncg)
      for (int64_t k0 = 0; k0 < K; k0 += kBlock) {
        const int64_t kb = std::min(kBlock, K - k0);
        Value xs = e.sub(p.x, {r, k0}, {m, kb});
        Value acc = e.sub(p.acc, {r, g, 0}, {m, ncg, d});
        if (m == 1) {
          // (one row: x [kb], acc [ncg, D], rank-reduced views)
          auto xT = memref::SubViewOp::inferRankReducedResultType(
              {kb}, cast<MemRefType>(p.x.getType()), {r, k0}, {1, kb}, {1, 1});
          xs = memref::SubViewOp::create(e.b, e.loc, cast<MemRefType>(xT), p.x,
                                         ArrayRef<OpFoldResult>{e.b.getIndexAttr(r), e.b.getIndexAttr(k0)},
                                         ArrayRef<OpFoldResult>{e.b.getIndexAttr(1), e.b.getIndexAttr(kb)},
                                         ArrayRef<OpFoldResult>{e.b.getIndexAttr(1), e.b.getIndexAttr(1)});
          auto aT = memref::SubViewOp::inferRankReducedResultType(
              {ncg, d}, cast<MemRefType>(p.acc.getType()), {r, g, 0}, {1, ncg, d}, {1, 1, 1});
          acc = memref::SubViewOp::create(
              e.b, e.loc, cast<MemRefType>(aT), p.acc,
              ArrayRef<OpFoldResult>{e.b.getIndexAttr(r), e.b.getIndexAttr(g), e.b.getIndexAttr(0)},
              ArrayRef<OpFoldResult>{e.b.getIndexAttr(1), e.b.getIndexAttr(ncg), e.b.getIndexAttr(d)},
              ArrayRef<OpFoldResult>{e.b.getIndexAttr(1), e.b.getIndexAttr(1), e.b.getIndexAttr(1)});
        }
        sahl::GemvOp::create(e.b, e.loc, xs, e.sub(p.w, {g, k0, 0}, {ncg, kb, d}), acc, k0 > 0);
      }
    r += m;
  }
  eraseKernel(k);
  return true;
}

// What follows h in a few-row gated FFN, the per-row amax ([M, N] -> [M]) and
// the int8 output ([M, N] of h and the amax), in pieces of a row's slice of P
// elements, each a scope, as decode's chunks have them (expandFfn's pieces): the
// amax's pieces first (combined over a row's pieces with sahl.accumulate), then
// the output's. The generic lowering of the whole [M, N] took a temporary of
// M N / D words per fp32 operation, which with h left no room in ACC for
// Llama's N = 8192 (docs/multirow_gemv_design.md §5.3). Left to the lowering
// when they have another form.
//
// early (§4.9): the amax's [M] reserved and each row's element filled at the
// kernel, so that a pair's chunks take its pieces (amaxPiece, right after a
// row's gating of the chunk, under the next chunk's weight stream); the rows
// the chunks did not cover get theirs after the kernel as before. An abs-max
// gives the same bits in any order (values >= +0).
struct FfnTail {
  linalg::GenericOp red, ew;
  SmallVector<linalg::GenericOp> mids;
  Value ident;
  linalg::FillOp fill0;
  int64_t M = 0, N = 0, P = 0;
  bool early = false;
  SmallVector<Value> ro;          // early: row r's amax element (a view made at the kernel)
  SmallVector<bool> done;         // rows whose amax pieces the chunks gave
  SmallVector<SmallVector<Value>> hs;   // a pair's split h (FfnPair::hs): the output's pieces read these

  // a piece of row r's amax over `slice` (a 1-D view of h[r]), in the current scope
  void amaxPiece(OpBuilder &b, Location loc, int64_t r, Value slice, int64_t bank) {
    MLIRContext *ctx = b.getContext();
    AffineMap id1 = AffineMap::get(1, 0, {getAffineDimExpr(0, ctx)}, ctx), sc1 = AffineMap::get(1, 0, {}, ctx);
    auto c = linalg::GenericOp::create(b, loc, TypeRange{}, ValueRange{slice}, ValueRange{ro[r]},
                                       ArrayRef<AffineMap>{id1, sc1},
                                       ArrayRef<utils::IteratorType>{utils::IteratorType::reduction});
    IRMapping map;
    red.getRegion().cloneInto(&c.getRegion(), map);
    if (done[r]) c->setAttr("sahl.accumulate", UnitAttr::get(ctx));
    c->setAttr("sa.prefer_bank", b.getI64IntegerAttr(bank));
    done[r] = true;
  }
};

// a 1-D view: row r of v (rank-reduced), elements [off, off + P) of it (a 1-D v: element r)
static Value tailRowSlice(OpBuilder &b, Location loc, Value v, int64_t r, int64_t off, int64_t P) {
  auto t = cast<MemRefType>(v.getType());
  SmallVector<OpFoldResult> o{b.getIndexAttr(r)}, sz{b.getIndexAttr(1)}, st{b.getIndexAttr(1)};
  if (t.getRank() == 2) {
    o.push_back(b.getIndexAttr(off));
    sz.push_back(b.getIndexAttr(P));
    st.push_back(b.getIndexAttr(1));
  }
  auto shape = t.getRank() == 2 ? SmallVector<int64_t>{P} : SmallVector<int64_t>{};
  auto rt = memref::SubViewOp::inferRankReducedResultType(shape, t, o, sz, st);
  return memref::SubViewOp::create(b, loc, rt, v, o, sz, st);
}

static bool ffnTailAnalyze(sahl::KernelOp k, const FfnPlan &p, int64_t d, FfnTail &t) {
  auto ht = cast<MemRefType>(p.out.getType());
  if (ht.getRank() != 2) return false;
  const int64_t M = ht.getDimSize(0), N = ht.getDimSize(1);
  MLIRContext *ctx = k.getContext();
  AffineExpr d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx);
  AffineMap idm = AffineMap::get(2, 0, {d0, d1}, ctx), rowm = AffineMap::get(2, 0, {d0}, ctx),
            scm = AffineMap::get(2, 0, {}, ctx);
  auto rowVec = [&](Value v) {
    auto ty = cast<MemRefType>(v.getType());
    return ty.getRank() == 1 && ty.getDimSize(0) == M;
  };
  linalg::GenericOp red, ew;
  for (Operation *u : p.out.getUsers()) {
    auto g = dyn_cast<linalg::GenericOp>(u);
    if (!g || g == p.epi || g->getBlock() != k->getBlock() || g->isBeforeInBlock(k) || g.getNumDpsInits() != 1 ||
        g.getNumLoops() != 2)
      continue;
    auto maps = g.getIndexingMapsArray();
    auto it = g.getIteratorTypesArray();
    bool ok = it[0] == utils::IteratorType::parallel;
    for (int i = 0; i < g.getNumDpsInputs(); ++i) {
      Value v = g.getDpsInputs()[i];
      ok &= v == p.out ? maps[i] == idm : rowVec(v) ? maps[i] == rowm : cast<MemRefType>(v.getType()).getRank() == 0 && maps[i] == scm;
    }
    Value o = g.getDpsInits()[0];
    if (ok && it[1] == utils::IteratorType::reduction && g.getNumDpsInputs() == 1 && rowVec(o) && maps.back() == rowm)
      red = g;
    else if (ok && it[1] == utils::IteratorType::parallel && maps.back() == idm &&
             cast<MemRefType>(o.getType()).getShape() == ht.getShape())
      ew = g;
  }
  if (!red || !ew || ew->isBeforeInBlock(red)) return false;
  // (the amax read through a view: a form of the scale work not written here,
  // a prefill chunk's MoE pair's [M, 1], docs/moe_prefill_design.md G3)
  for (Operation *u : red.getDpsInits()[0].getUsers())
    if (isa<memref::ExpandShapeOp, memref::CollapseShapeOp, memref::SubViewOp, memref::CastOp>(u)) return false;
  // nothing between the kernel and the output reads h but the two; the amax
  // only by element-wise work on [M] vectors and scalars (its scale, IREE's:
  // row by row, decode's scalar form, between the amax's pieces and the output's)
  SmallVector<linalg::GenericOp> mids;
  for (Operation *o = k->getNextNode(); o && o != ew.getOperation(); o = o->getNextNode()) {
    if (o == red.getOperation()) continue;
    bool readsMax = false;
    for (Value v : o->getOperands()) {
      if (v == p.out) return false;
      readsMax |= v == red.getDpsInits()[0];
    }
    if (!readsMax) continue;
    auto g = dyn_cast<linalg::GenericOp>(o);
    if (!g || g.getNumLoops() != 1 || g.getNumReductionLoops() || !llvm::all_of(o->getOperands(), [&](Value v) {
          auto ty = dyn_cast<MemRefType>(v.getType());
          return ty && (ty.getRank() == 0 || rowVec(v));
        }))
      return false;
    for (Value v : g.getDpsInits())
      if (!rowVec(v)) return false;
    mids.push_back(g);
  }
  // the amax's identity, its fill (the lowering reads a reduction's init from
  // the fill of the same value: each row's view filled again)
  Value ident;
  linalg::FillOp fill0;
  for (Operation *u : red.getDpsInits()[0].getUsers())
    if (auto fl = dyn_cast<linalg::FillOp>(u); fl && fl->getBlock() == k->getBlock() && fl->isBeforeInBlock(red))
      ident = fl.getInputs()[0], fill0 = fl;
  if (!ident || !ident.getDefiningOp<arith::ConstantOp>()) return false;
  // its other uses: the fill, the amax, then the scale work and the output
  for (Operation *u : red.getDpsInits()[0].getUsers())
    if (u != fill0.getOperation() && u->getBlock() == k->getBlock() && u->isBeforeInBlock(red)) return false;
  int64_t P = std::min<int64_t>(N, 128 * d);
  while (P > d && (N % P || P % d)) P -= d;
  if (N % P || P % d) return false;
  t.red = red;
  t.ew = ew;
  t.mids = std::move(mids);
  t.ident = ident;
  t.fill0 = fill0;
  t.M = M;
  t.N = N;
  t.P = P;
  t.done.assign(M, false);
  return true;
}

// the amax's [M] reserved (broadcast words) and each row's element filled at
// the kernel: when the [M] and the identity are defined before it
static void ffnTailEarly(sahl::KernelOp k, FfnTail &t) {
  Value mx = t.red.getDpsInits()[0];
  auto before = [&](Value v) {
    Operation *def = v.getDefiningOp();
    return !def || def->getBlock() != k->getBlock() || def->isBeforeInBlock(k);
  };
  if (!before(mx) || !before(t.ident)) return;
  OpBuilder b(k);
  Location loc = k.getLoc();
  t.fill0.erase();
  sahl::ReserveOp::create(b, loc, mx, true);
  for (int64_t r = 0; r < t.M; ++r) {
    t.ro.push_back(tailRowSlice(b, loc, mx, r, 0, t.P));
    linalg::FillOp::create(b, loc, ValueRange{t.ident}, ValueRange{t.ro.back()});
  }
  t.early = true;
}

static void ffnTailFinish(const FfnPlan &p, FfnTail &t) {
  linalg::GenericOp red = t.red, ew = t.ew;
  const int64_t M = t.M, N = t.N, P = t.P;
  MLIRContext *ctx = red.getContext();
  auto rowVec = [&](Value v) {
    auto ty = cast<MemRefType>(v.getType());
    return ty.getRank() == 1 && ty.getDimSize(0) == M;
  };
  AffineMap id1 = AffineMap::get(1, 0, {getAffineDimExpr(0, ctx)}, ctx), sc1 = AffineMap::get(1, 0, {}, ctx);
  // row r of an [M] vector: one view for all its uses (an element-wise result
  // written into a broadcast buffer gets a packed buffer of its own, which the
  // lowering binds to the value written: every later reader reads that value)
  llvm::DenseMap<std::pair<Value, int64_t>, Value> rv;
  for (int64_t r = 0; r < int64_t(t.ro.size()); ++r) rv[{red.getDpsInits()[0], r}] = t.ro[r];
  OpBuilder vb(red);
  auto rview = [&](Value v, int64_t r) {
    auto [it, fresh] = rv.try_emplace({v, r}, Value());
    if (fresh) it->second = tailRowSlice(vb, red.getLoc(), v, r, 0, P);
    return it->second;
  };
  // (the whole vector's fill allocated it before the pieces, packed: each row's
  // fill instead, the reserve allocating it one word a row)
  if (!t.early) t.fill0.erase();
  // the scale work: kept whole for its other readers (the store of the scale,
  // [M] in one piece: DDR stores are of 8-byte words), and row by row before it
  // into scalars of their own, which the output's pieces read (the same
  // operation on the same value: the same bits)
  llvm::DenseMap<std::pair<Value, int64_t>, Value> tmap;
  auto rin = [&](Value v, int64_t r) {
    auto it = tmap.find({v, r});
    return it != tmap.end() ? it->second : rview(v, r);
  };
  for (linalg::GenericOp g : t.mids) {
    OpBuilder mb(g);
    for (int64_t r = 0; r < M; ++r) {
      SmallVector<Value> ins, outs;
      for (Value v : g.getDpsInputs()) ins.push_back(rowVec(v) ? rin(v, r) : v);
      for (Value v : g.getDpsInits()) {
        auto a = memref::AllocOp::create(mb, g.getLoc(), MemRefType::get({}, cast<MemRefType>(v.getType()).getElementType()));
        a->setAttr("sa.mem", mb.getStringAttr("acc"));
        a->setAttr("sa.layout", mb.getStringAttr("packed"));
        outs.push_back(a);
      }
      SmallVector<AffineMap> maps(ins.size() + outs.size(), AffineMap::get(0, 0, {}, ctx));
      auto c = linalg::GenericOp::create(mb, g.getLoc(), TypeRange{}, ins, outs, maps,
                                         ArrayRef<utils::IteratorType>{});
      IRMapping map;
      g.getRegion().cloneInto(&c.getRegion(), map);
      for (auto [v, a] : llvm::zip(g.getDpsInits(), outs)) tmap[{v, r}] = a;
    }
  }
  auto pieces = [&](linalg::GenericOp g, bool reduce) {
    OpBuilder pb(g);
    Location loc = g.getLoc();
    if (!(reduce && t.early)) sahl::ReserveOp::create(pb, loc, g.getDpsInits()[0], reduce);
    for (int64_t r = 0; r < M; ++r) {
      Value ro;                                    // (the amax: row r's element, filled)
      if (reduce) {
        if (t.done[r]) continue;                   // (its pieces in the chunks)
        ro = rview(g.getDpsInits()[0], r);
        if (!t.early) linalg::FillOp::create(pb, loc, ValueRange{t.ident}, ValueRange{ro});
      }
      // (a split h: a piece per chunk, its slice in the chunk's bank)
      const bool fromHs = !reduce && !t.hs.empty();
      for (int64_t off = 0, pi = 0; off < N; off += fromHs ? cast<MemRefType>(t.hs[r][pi++].getType()).getNumElements() : P) {
        const int64_t Pp = fromHs ? cast<MemRefType>(t.hs[r][pi].getType()).getNumElements() : P;
        auto sc = sahl::ScopeOp::create(pb, loc, /*keep=*/true, /*spad_from=*/IntegerAttr());
        OpBuilder ib = OpBuilder::atBlockEnd(&sc.getBody().emplaceBlock());
        SmallVector<Value> ins;
        SmallVector<AffineMap> maps;
        for (Value v : g.getDpsInputs()) {
          bool whole = cast<MemRefType>(v.getType()).getRank() == 0;
          ins.push_back(whole           ? v
                        : v != p.out    ? rin(v, r)
                        : fromHs        ? t.hs[r][pi]
                                        : tailRowSlice(ib, loc, v, r, off, P));
          maps.push_back(v == p.out ? id1 : sc1);
        }
        Value o = reduce ? ro : tailRowSlice(ib, loc, g.getDpsInits()[0], r, off, Pp);
        maps.push_back(reduce ? sc1 : id1);
        auto c = linalg::GenericOp::create(
            ib, loc, TypeRange{}, ins, ValueRange{o}, maps,
            ArrayRef<utils::IteratorType>{reduce ? utils::IteratorType::reduction : utils::IteratorType::parallel});
        IRMapping map;
        g.getRegion().cloneInto(&c.getRegion(), map);
        if (reduce && off > 0) c->setAttr("sahl.accumulate", UnitAttr::get(ctx));
      }
    }
    g.erase();
  };
  pieces(red, true);
  pieces(ew, false);
}

// A gated FFN of M < D rows of x (FfnPlan::rows; decodeS's sequences, a small
// prefill chunk): each row decode's kernel over its slices (x[r], h[r], a
// per-row input's element r as a scalar, the per-column scales as they are),
// the gating over n; h, a local [M, N], reserved whole, and what follows it
// (the per-row amax, the int8 output) left to the lowering. The rows'
// arithmetic is decode's (docs/multirow_gemv_design.md §5.3).
bool expandFfnFewRows(sahl::KernelOp k, FfnPlan p, const ::sa::Layout &lay, int64_t d, int64_t gemvPorts,
                      int64_t gemvMr, bool gemvRp = false) {
  if (!gemvPorts || !p.rows || p.rows >= d) return false;
  OpBuilder b(k);
  Location loc = k.getLoc();
  MLIRContext *ctx = k.getContext();
  FfnRow row;
  for (AffineMap m : p.epi.getIndexingMapsArray()) {
    SmallVector<AffineExpr> rs;
    for (AffineExpr x : m.getResults()) {
      auto de = dyn_cast<AffineDimExpr>(x);
      if (!de) return false;
      if (de.getPosition() == 0) continue;
      rs.push_back(getAffineDimExpr(de.getPosition() - 1, ctx));
    }
    row.maps.push_back(AffineMap::get(1, 0, rs, ctx));
  }
  auto it = p.epi.getIteratorTypesArray();
  row.iters.assign(it.begin() + 1, it.end());
  auto hRes = sahl::ReserveOp::create(b, loc, p.out, false);   // h: kept over every row's chunks
  FfnTail tail;
  const bool hasTail = ffnTailAnalyze(k, p, d, tail);
  if (hasTail) ffnTailEarly(k, tail);
  auto planOf = [&](int64_t r) {
    FfnPlan q = p;
    q.rows = 0;
    q.rowv.clear();
    q.x = rowOf(b, loc, p.x, r);
    q.out = rowOf(b, loc, p.out, r);
    for (auto &[i, src] : p.rowv) q.whole.push_back({i, rowOf(b, loc, src, r)});
    llvm::sort(q.whole, [](auto &a, auto &c) { return a.first < c.first; });
    return q;
  };
  for (int64_t r = 0; r < p.rows;) {
    b.setInsertionPoint(k);
    // two rows in one weight stream per projection (GEMV_MR = 2), else one
    if (gemvMr >= 2 && r + 1 < p.rows) {
      FfnPair pr;
      pr.x = rowsOf(b, loc, p.x, r, 2);
      FfnPlan q0 = planOf(r), q1 = planOf(r + 1);
      pr.out[0] = q0.out;
      pr.out[1] = q1.out;
      pr.whole[0] = q0.whole;
      pr.whole[1] = q1.whole;
      pr.rpitch = gemvRp;
      if (hasTail && tail.early) {
        pr.amax = [&tail, r](OpBuilder &ab, Location al, int64_t pr_, Value slice, int64_t bank) {
          tail.amaxPiece(ab, al, r + pr_, slice, bank);
        };
        if (gemvRp && p.rows == 2) pr.hs = &tail.hs;     // (one pair: h split over the banks)
      }
      if (expandFfn(k, q0, lay, d, gemvPorts, &row, &pr)) {
        r += 2;
        continue;
      }
    }
    FfnPlan q = planOf(r);
    if (!expandFfn(k, q, lay, d, gemvPorts, &row)) return false;
    ++r;
  }
  if (hasTail) ffnTailFinish(p, tail);
  if (!tail.hs.empty()) hRes.erase();              // (h itself unused: its chunks' slices in the banks)
  eraseKernel(k);
  return true;
}

// A kernel left unexpanded: the check that refused it (this file's line) as
// sa.unexpanded, which sahl-to-sahw's report prints (the fallback's reason).
static bool notExpanded(sahl::KernelOp k, int line) {
  k->setAttr("sa.unexpanded", StringAttr::get(k.getContext(), "SahlExpandKernels.cpp:" + std::to_string(line)));
  return false;
}

// A generic contraction (ContractPlan): false when it has a form not written
// out here (the lowering). A dynamic K or N (the cache's T: attention's
// batch_matmuls in prefill) has one K block and one chunk; rows of x of a
// dynamic length, or results of a dynamic length, are walked with the row cursor.
bool expandContraction(sahl::KernelOp k, ContractPlan p, KernelMatcher &km, const ::sa::Layout &lay, int64_t d,
                       int64_t attnBlock, int64_t maxDyn, int64_t gemvPorts) {
  auto rr = km.loopRanges(p.op);
  if (!rr) return notExpanded(k, __LINE__);
  auto ranges = *rr;
  Range B = p.bLoop >= 0 ? ranges[p.bLoop] : Range{}, Gr = p.gLoop >= 0 ? ranges[p.gLoop] : Range{};
  Range Kr = ranges[p.kLoop], Nr = ranges[p.nLoop];
  if (B.dyn || Gr.dyn || (Kr.dyn && Nr.dyn)) return notExpanded(k, __LINE__);
  const int64_t K = Kr.size, N = Nr.size * (p.laneLoop >= 0 ? d : 1), H = B.size, G = Gr.size;
  const bool xRows = (p.bLoop >= 0 && p.x.coef[p.bLoop] < 0) || (p.gLoop >= 0 && p.x.coef[p.gLoop] < 0);
  const bool dyn = Kr.dyn || Nr.dyn;
  if (xRows != bool(Kr.dyn)) return notExpanded(k, __LINE__);          // (x of a dynamic K: its rows a dynamic stride apart)
  // p . V over the packed V cache (a dynamic K, the matrix [n, T, D] blocks): on
  // the GEMV unit, per row of x one command per 8 groups (plan §8.22)
  const bool gemvDyn = gemvPorts && Kr.dyn && !Nr.dyn && p.layout == MatLayout::Packed && p.laneLoop >= 0 &&
                       p.x.et.isInteger(8) && K * d <= 65535;
  if (dyn && !gemvDyn && (p.laneLoop >= 0 || p.layout == MatLayout::Packed)) return notExpanded(k, __LINE__);
  if (Kr.dyn && p.layout == MatLayout::RowsK) return notExpanded(k, __LINE__);
  if (Nr.dyn && p.layout != MatLayout::RowsK) return notExpanded(k, __LINE__);
  if (K % d || N % d) return notExpanded(k, __LINE__);
  const int64_t sb = lay.sbank, nt = N / d;
  Type accT = cast<MemRefType>(p.op.getDpsInits()[0].getType()).getElementType();
  if (!accT.isInteger(32) && !accT.isInteger(64)) return notExpanded(k, __LINE__);
  // which input is x (the other is the matrix), their maps; the output map
  auto maps = p.op.getIndexingMapsArray();
  auto a0 = km.operandOf(p.op, 0), a1 = km.operandOf(p.op, 1);
  if (!a0 || !a1) return notExpanded(k, __LINE__);
  const bool x0 = a0->coef == p.x.coef && a1->coef == p.m.coef, x1 = a1->coef == p.x.coef && a0->coef == p.m.coef;
  if (x0 == x1) return notExpanded(k, __LINE__);                     // (which is x must be unambiguous)
  const int ix = x0 ? 0 : 1;
  (void)ix;
  // each DDR operand's dimension -> loop map from its strides and the
  // operand's element offset per loop (the view may be permuted against the
  // contraction's operand: a transposing extension in between)
  auto viewMap = [&](Value v, ArrayRef<int64_t> coef) -> std::optional<AffineMap> {
    auto mt = cast<MemRefType>(v.getType());
    SmallVector<int64_t> st;
    int64_t off;
    if (failed(mt.getStridesAndOffset(st, off))) return std::nullopt;
    SmallVector<AffineExpr> rs;
    for (int64_t r = 0; r < mt.getRank(); ++r) {
      if (mt.getDimSize(r) == 1) {                // (index 0 whatever its stride: one KV head's batch)
        rs.push_back(getAffineConstantExpr(0, k.getContext()));
        continue;
      }
      if (ShapedType::isDynamic(st[r])) return std::nullopt;
      int found = -1;
      for (int L = 0; L < int(coef.size()); ++L)
        if (coef[L] == st[r] && (mt.isDynamicDim(r) ? bool(ranges[L].dyn) : ranges[L].size == mt.getDimSize(r))) {
          if (found >= 0) return std::nullopt;
          found = L;
        }
      if (found < 0) return std::nullopt;
      rs.push_back(getAffineDimExpr(found, k.getContext()));
    }
    return AffineMap::get(int(coef.size()), 0, rs, k.getContext());
  };
  // (rows of x a dynamic stride apart: through the row cursor, no map)
  auto xm = xRows ? std::optional<AffineMap>(AffineMap()) : viewMap(p.x.view, p.x.coef), mm = viewMap(p.m.view, p.m.coef);
  if (!xm || !mm) return notExpanded(k, __LINE__);
  AffineMap xMap = *xm, mMap = *mm, outMap = maps[2];
  if (xRows && Expander::rowDim(cast<MemRefType>(p.x.view.getType())) < 0) return notExpanded(k, __LINE__);
  // results of a dynamic length: rows back to back
  if (Nr.dyn && Expander::rowDim(cast<MemRefType>(p.store.getDst().getType())) < 0) return notExpanded(k, __LINE__);
  if (int64_t(outMap.getNumResults()) != cast<MemRefType>(p.store.getDst().getType()).getRank()) return notExpanded(k, __LINE__);
  auto outPos = [&](int L) -> int {
    if (L < 0) return -1;
    for (unsigned i = 0; i < outMap.getNumResults(); ++i)
      if (auto de = dyn_cast<AffineDimExpr>(outMap.getResult(i)); de && int(de.getPosition()) == L) return int(i);
    return -1;
  };
  int eb = outPos(p.bLoop), eg = outPos(p.gLoop), en = outPos(p.nLoop), el = outPos(p.laneLoop);
  if ((eb >= 0 && eg >= 0 && eb > eg) || (eg >= 0 && eg > en) || (eb >= 0 && eb > en)) return notExpanded(k, __LINE__);
  // epilogue inputs (the lowering's classes): 1 per element, 2 per column, 3 per (batch, row), 4 scalar
  linalg::GenericOp epi = p.epi;
  struct EpiIn {
    int kind = 0;
    Value src;
    int64_t sb = 0, sg = 0;
    AffineMap map;
  };
  llvm::DenseMap<int, EpiIn> epiIn;
  if (epi) {
    if (!epi.getRegion().front().getOps<linalg::IndexOp>().empty()) return notExpanded(k, __LINE__);
    auto emaps = epi.getIndexingMapsArray();
    for (auto &[i, src] : p.epiLoads) {
      auto mt = cast<MemRefType>(epi.getDpsInputs()[i].getType());
      AffineMap em = emaps[i];
      EpiIn e;
      e.src = src;
      e.map = em;
      if (em.isIdentity()) {
        if (Nr.dyn || !(mt.getElementType().isF32() || mt.getElementType().isInteger(32))) return notExpanded(k, __LINE__);
        e.kind = 1;
        epiIn[i] = e;
        continue;
      }
      SmallVector<int64_t> st;
      int64_t off;
      if (!mt.hasStaticShape() || failed(mt.getStridesAndOffset(st, off))) return notExpanded(k, __LINE__);
      bool onlyRow = true, onlyCol = true;
      int64_t sn = 0, sl = 0;
      for (unsigned r = 0; r < em.getNumResults(); ++r) {
        if (mt.getDimSize(r) == 1) continue;      // (index 0: a unit loop, e.g. one KV head's batch)
        if (auto de = dyn_cast<AffineDimExpr>(em.getResult(r))) {
          int pos = int(de.getPosition());
          if (pos == eb) e.sb = st[r], onlyCol = false;
          else if (pos == eg) e.sg = st[r], onlyCol = false;
          else if (pos == en) sn = st[r], onlyRow = false;
          else if (pos == el && el >= 0) sl = st[r], onlyRow = false;
          else onlyRow = onlyCol = false;
        } else if (auto c = dyn_cast<AffineConstantExpr>(em.getResult(r)); !c || c.getValue() != 0) {
          onlyRow = onlyCol = false;
        }
      }
      if (!onlyRow && onlyCol && sn == (el >= 0 ? d : 1) && (el < 0 || sl == 1) && !Nr.dyn && mt.getElementType().isF32()) {
        e.kind = 2;
        epiIn[i] = e;
        continue;
      }
      if (!onlyRow) return notExpanded(k, __LINE__);
      e.kind = (e.sb || e.sg) ? 3 : 4;
      epiIn[i] = e;
    }
    for (int i = 0; i < epi.getNumDpsInputs(); ++i)
      if (epi.getDpsInputs()[i] != p.op.getDpsInits()[0] && !epiIn.count(i)) return notExpanded(k, __LINE__);
    Type oet = cast<MemRefType>(epi.getDpsInits()[0].getType()).getElementType();
    if (!oet.isF32() && !oet.isInteger(32) && !oet.isInteger(8)) return notExpanded(k, __LINE__);
    if (oet.isInteger(8) && Nr.dyn) return notExpanded(k, __LINE__);
  } else if (Nr.dyn) {
    return notExpanded(k, __LINE__);
  }
  // x's place; K blocks (the strip of a block in one bank, its B tile in one DMA row); chunks
  const bool xI32 = p.x.et.isInteger(32), xInRaw = !xI32 && p.layout != MatLayout::RowsK;
  if (!xI32 && p.layout == MatLayout::RowsK) return notExpanded(k, __LINE__);
  if (xInRaw && K / d > sb) return notExpanded(k, __LINE__);
  // x in ACC: where the lowering will allocate it (the K blocks depend on it):
  // the allocator replayed over what comes before x, from a fresh state (the
  // kernel the first operation that emits commands; otherwise the lowering)
  int64_t xAt = sb;
  if (!xInRaw) {
    if (!firstToEmit(k)) return notExpanded(k, __LINE__);
    LocalMemory mem(lay);
    auto words = [&](int64_t n) { return uint32_t(std::max<int64_t>((n + d - 1) / d, 1)); };
    for (auto &[i, src] : p.epiLoads) {
      const EpiIn &ei = epiIn[i];
      if (ei.kind < 3) continue;
      int64_t n = cast<MemRefType>(epi.getDpsInputs()[i].getType()).getNumElements();
      if (!mem.allocAcc(words(n))) return notExpanded(k, __LINE__);                     // the values
      if (ei.kind == 4) {
        if (!mem.allocAcc(1)) return notExpanded(k, __LINE__);                           // their broadcast word
      } else {
        int64_t w = (n + d - 1) / d;
        if (!mem.allocAcc(uint32_t(w * d)) || !mem.allocAcc(uint32_t(w * d))) return notExpanded(k, __LINE__);   // replicated, transposed
      }
    }
    auto xw = mem.allocAcc(words(K));
    if (!xw) return notExpanded(k, __LINE__);
    xAt = *xw;
  }
  const int64_t xDepth = xInRaw ? 2 * sb : 2 * int64_t(lay.cbank);
  int64_t kmax = std::min<int64_t>(sb, 65535 / d / d * d);
  kmax = std::min<int64_t>(kmax, (xDepth - xAt - K / d) / d * d);
  if (kmax < d) return notExpanded(k, __LINE__);
  const int64_t kc = K > kmax ? kmax : K, nk = (K + kc - 1) / kc;
  if (nk > 1 && (G != 1 || dyn)) return notExpanded(k, __LINE__);
  int64_t nc = nt;
  if (!Nr.dyn && !gemvDyn) {
    int64_t cap = std::max<int64_t>(sb / kc, 1);
    for (nc = std::min(cap, nt); nc > 1 && nt % nc; --nc) {
    }
  }
  // C6.5: q . K^T over the cache's T in blocks (nb tiles, a power of two: the
  // block count is T >> log2(nb D) + 1)
  int64_t nb = 0;
  if (kc * nc > sb && !gemvDyn) {               // (the GEMV unit streams the matrix: no SPAD_B)
    if (!(Nr.dyn && p.layout == MatLayout::RowsK && !xRows && nk == 1 && epi)) return notExpanded(k, __LINE__);
    nb = int64_t(llvm::bit_floor(uint64_t(sb / kc)));
    // blocks of 128 rows by default (§8.22 step a: the cycle model over T = 16..2048,
    // Qwen3 and Gemma, against 32..512: short T pays for a whole block)
    const int64_t blk = attnBlock > 0 ? attnBlock : 128;
    nb = std::min(nb, std::max<int64_t>(int64_t(llvm::bit_floor(uint64_t(std::max<int64_t>(blk / d, 1)))), 1));
    if (nb < 1 || (G > 1 ? G > d || 2 * K > sb : K > sb)) return notExpanded(k, __LINE__);   // (x: one A tile at word 0; step b)
  }
  int64_t rowPitch = 0;                            // (the tiled form: bytes between the matrix's rows of T)
  if (nb) {
    SmallVector<int64_t> mst;
    int64_t moff;
    if (failed(cast<MemRefType>(p.m.view.getType()).getStridesAndOffset(mst, moff))) return notExpanded(k, __LINE__);
    for (unsigned r = 0; r < mMap.getNumResults(); ++r)
      if (auto de = dyn_cast<AffineDimExpr>(mMap.getResult(r)); de && int(de.getPosition()) == p.nLoop) rowPitch = mst[r];
    if (rowPitch <= 0 || ShapedType::isDynamic(rowPitch)) return notExpanded(k, __LINE__);
    rowPitch *= int64_t(cast<MemRefType>(p.m.view.getType()).getElementTypeBitWidth() / 8);
  }
  if (xRows && nc != nt && G > 1 && H > 1 && H * G > 64) return notExpanded(k, __LINE__);

  Expander e{OpBuilder(k), k.getLoc(), d};
  MLIRContext *ctx = k.getContext();
  Type f32 = Float32Type::get(ctx), i8 = IntegerType::get(ctx, 8);
  sahl::ClaimSpadOp::create(e.b, e.loc, 2 * sb);
  // per-row and scalar inputs: loaded once, broadcast
  llvm::DenseMap<int, Value> bc;
  for (auto &[i, src] : p.epiLoads) {
    const EpiIn &ei = epiIn[i];
    if (ei.kind < 3) continue;
    auto mt = cast<MemRefType>(epi.getDpsInputs()[i].getType());
    Value v = e.alloc(mt.getShape(), f32, "acc", "packed");
    sahl::LoadOp::create(e.b, e.loc, src, v);
    Value w = e.alloc(mt.getShape(), f32, "acc", "bcast");
    sahl::BcastOp::create(e.b, e.loc, v, w);
    bc[i] = w;
  }
  auto placedA = [&](ArrayRef<int64_t> shape, int64_t word) {
    Value v = e.alloc(shape, i8, "spad_a", "");
    v.getDefiningOp()->setAttr("sa.word", e.b.getI64IntegerAttr(word));
    return v;
  };
  Value xl;
  if (xInRaw) {
    xl = placedA({K}, sb);
  } else {
    xl = e.alloc({K}, p.x.et, xI32 ? "acc" : "spad_a", "packed");
    sahl::ReserveOp::create(e.b, e.loc, xl, false);
  }
  const int64_t nOut = nc * d;
  Value y = p.store.getDst();
  Value Kv = Kr.dyn ? Kr.val : Value(), Nv = Nr.dyn ? Nr.val : Value();
  if (xRows || Nr.dyn) sahl::CursorResetOp::create(e.b, e.loc);
  auto loadX = [&](int64_t b, int64_t g) {
    if (xRows) {                                    // row (b, g) of x at the cursor, the cursor on
      auto l = sahl::LoadOp::create(e.b, e.loc, e.row0(p.x.view, Kv), e.prefix(xl, Kv));
      l->setAttr("sa.cursor", e.b.getUnitAttr());
      l->setAttr("sa.cursor_step", e.b.getUnitAttr());
      return;
    }
    llvm::DenseMap<int, std::pair<int64_t, int64_t>> at;
    if (p.bLoop >= 0) at[p.bLoop] = {b, 1};
    if (p.gLoop >= 0) at[p.gLoop] = {g, 1};
    sahl::LoadOp::create(e.b, e.loc, e.view(p.x.view, xMap, at, {p.bLoop, p.gLoop}), xl);
  };
  auto replicate = [&](int64_t k0, int64_t kl) {
    sahl::StripOp::create(e.b, e.loc, Kv ? e.prefix(xl, Kv) : e.sub(xl, {k0}, {kl}), placedA({d, kl}, 0));
  };
  // a placed buffer of dynamic dimensions (SPAD_A word / SPAD_B bank)
  auto placedDyn = [&](ArrayRef<int64_t> shape, ValueRange dv, StringRef mem, int64_t at) -> Value {
    auto a = memref::AllocOp::create(e.b, e.loc, MemRefType::get(shape, i8), dv);
    a->setAttr("sa.mem", e.b.getStringAttr(mem));
    a->setAttr(mem == "spad_b" ? "sa.bank" : "sa.word", e.b.getI64IntegerAttr(at));
    return Value(a);
  };
  Value nTiles;
  if (Nv)
    nTiles = arith::ShRUIOp::create(e.b, e.loc, Nv,
                                    arith::ConstantIndexOp::create(e.b, e.loc, int64_t(llvm::Log2_64(uint64_t(d)))));
  int64_t step = 0;
  auto loadB = [&](int64_t b, int64_t c0, int64_t k0, int64_t kl) -> Value {
    const int64_t bank = step++ & 1;
    // the tiles: [nc, K, D] (dynamic: N / D tiles, or K rows)
    Value tiles = Nv   ? placedDyn({ShapedType::kDynamic, kl, d}, ValueRange{nTiles}, "spad_b", bank)
                  : Kv ? placedDyn({nc, ShapedType::kDynamic, d}, ValueRange{Kv}, "spad_b", bank)
                       : placedDyn({nc, kl, d}, ValueRange{}, "spad_b", bank);
    llvm::DenseMap<int, std::pair<int64_t, int64_t>> at;
    if (p.bLoop >= 0) at[p.bLoop] = {b, 1};
    at[p.kLoop] = {k0, kl};
    if (p.layout == MatLayout::Packed) {
      at[p.nLoop] = {c0, nc};
      at[p.laneLoop] = {0, d};
      sahl::LoadOp::create(e.b, e.loc, e.view(p.m.view, mMap, at, {p.bLoop}), tiles);
    } else if (p.layout == MatLayout::RowsK) {
      at[p.nLoop] = {c0 * d, nc * d};
      Value raw = Nv ? placedDyn({ShapedType::kDynamic, kl}, ValueRange{Nv}, "spad_a", sb) : placedA({nc * d, kl}, sb);
      llvm::DenseMap<int, Value> dv;
      if (Nv) dv[p.nLoop] = Nv;
      auto l = sahl::LoadOp::create(e.b, e.loc, e.view(p.m.view, mMap, at, {p.bLoop}, dv), raw);
      l->setAttr("sa.rows", e.b.getUnitAttr());
      sahl::TransposeOp::create(e.b, e.loc, raw, tiles);
    } else {
      at[p.nLoop] = {c0 * d, nc * d};
      llvm::DenseMap<int, Value> dv;
      if (Kv) dv[p.kLoop] = Kv;
      auto l = sahl::LoadOp::create(e.b, e.loc, e.view(p.m.view, mMap, at, {p.bLoop}, dv), tiles);
      l->setAttr("sa.interleave", e.b.getUnitAttr());
    }
    return tiles;
  };
  // a (b, g, chunk) view of an output-shaped DDR value
  auto outView = [&](Value v, AffineMap m, int64_t b, int64_t g, int64_t c0) {
    llvm::DenseMap<int, std::pair<int64_t, int64_t>> at;
    if (p.bLoop >= 0) at[p.bLoop] = {b, 1};
    if (p.gLoop >= 0) at[p.gLoop] = {g, 1};
    if (p.laneLoop >= 0) at[p.nLoop] = {c0, nc}, at[p.laneLoop] = {0, d};
    else at[p.nLoop] = {c0 * d, nc * d};
    return e.view(v, m, at, {p.bLoop, p.gLoop});
  };
  // a (batch, row, chunk)'s result: the epilogue over its accumulator, the store
  auto finish = [&](Value acc, int64_t b, int64_t g, int64_t c0) -> bool {
    const bool lastRow = b + 1 == H && g + 1 == G;
    Value ys = Nv ? e.row0(y, Nv) : outView(y, outMap, b, g, c0);
    if (!epi) {
      sahl::StoreOp::create(e.b, e.loc, acc, ys);
      return true;
    }
    Type oet = cast<MemRefType>(epi.getDpsInits()[0].getType()).getElementType();
    Value out = e.alloc({nOut}, oet, oet.isInteger(8) ? "spad_a" : "acc", "packed");
    sahl::ReserveOp::create(e.b, e.loc, out, false);
    SmallVector<Value> ins;
    SmallVector<AffineMap> m1;
    AffineMap id1 = AffineMap::getMultiDimIdentityMap(1, ctx), none = AffineMap::get(1, 0, ctx);
    for (int i = 0; i < epi.getNumDpsInputs(); ++i) {
      if (epi.getDpsInputs()[i] == p.op.getDpsInits()[0]) {
        ins.push_back(Nv ? e.prefix(acc, Nv) : acc), m1.push_back(id1);
        continue;
      }
      const EpiIn &ei = epiIn[i];
      if (ei.kind == 1 || ei.kind == 2) {
        Type et = cast<MemRefType>(epi.getDpsInputs()[i].getType()).getElementType();
        Value l = e.alloc({nOut}, et, "acc", "packed");
        Value src;
        if (ei.kind == 1) {
          src = outView(ei.src, outMap, b, g, c0);
        } else {
          llvm::DenseMap<int, std::pair<int64_t, int64_t>> at;
          if (p.laneLoop >= 0) at[en] = {c0, nc}, at[el] = {0, d};
          else at[en] = {c0 * d, nc * d};
          src = e.view(ei.src, ei.map, at, {});
        }
        sahl::LoadOp::create(e.b, e.loc, src, l);
        ins.push_back(l), m1.push_back(id1);
      } else if (ei.kind == 4) {
        ins.push_back(bc[i]), m1.push_back(none);
      } else {
        // this (batch, row)'s word of the broadcast values
        auto mt = cast<MemRefType>(bc[i].getType());
        int64_t w = b * ei.sb + g * ei.sg;
        SmallVector<int64_t> idx;
        int64_t rem = w;
        SmallVector<int64_t> st;
        int64_t off0;
        if (failed(mt.getStridesAndOffset(st, off0))) return false;
        for (int64_t r = 0; r < mt.getRank(); ++r) idx.push_back(rem / st[r]), rem %= st[r];
        SmallVector<OpFoldResult> o, sz, one;
        for (int64_t r = 0; r < mt.getRank(); ++r)
          o.push_back(e.b.getIndexAttr(idx[r])), sz.push_back(e.b.getIndexAttr(1)), one.push_back(e.b.getIndexAttr(1));
        auto rt = memref::SubViewOp::inferRankReducedResultType({}, mt, o, sz, one);
        ins.push_back(memref::SubViewOp::create(e.b, e.loc, cast<MemRefType>(rt), bc[i], o, sz, one));
        m1.push_back(none);
      }
    }
    m1.push_back(id1);
    Value outv = Nv ? e.prefix(out, Nv) : out;
    auto g1 = linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ins, ValueRange{outv}, m1,
                                        SmallVector<utils::IteratorType>{utils::IteratorType::parallel});
    IRMapping map;
    epi.getRegion().cloneInto(&g1.getRegion(), map);
    auto st = sahl::StoreOp::create(e.b, e.loc, outv, ys);
    if (Nv) {                                   // row (b, g) at the cursor, then the cursor on
      st->setAttr("sa.cursor", e.b.getUnitAttr());
      if (!lastRow) st->setAttr("sa.cursor_step", e.b.getUnitAttr());
    }
    return true;
  };
  for (int64_t b = 0; b < H; ++b) {
    if (gemvDyn) {
      // per row of x (its T int8 at the cursor into SPAD_A): GEMVs over the n
      // blocks of the batch's [n, T, D], at most 8 a command (Gemma's 16: two;
      // rows bytes T * D a dynamic field)
      llvm::DenseMap<int, Value> dv;
      dv[p.kLoop] = Kv;
      for (int64_t g = 0; g < G; ++g) {
        loadX(b, g);
        auto scope = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
        OpBuilder::InsertionGuard guard(e.b);
        e.b.setInsertionPointToEnd(&scope.getBody().emplaceBlock());
        Value acc = e.alloc({nOut}, accT, "acc", "packed");
        for (int64_t c0 = 0; c0 < nt; c0 += 8) {
          const int64_t ncg = std::min<int64_t>(8, nt - c0);
          llvm::DenseMap<int, std::pair<int64_t, int64_t>> at;
          if (p.bLoop >= 0) at[p.bLoop] = {b, 1};
          at[p.kLoop] = {0, K};
          at[p.nLoop] = {c0, ncg};
          at[p.laneLoop] = {0, d};
          sahl::GemvOp::create(e.b, e.loc, xl, e.view(p.m.view, mMap, at, {p.bLoop}, dv),
                               nt > 8 ? e.sub(acc, {c0 * d}, {ncg * d}) : acc, false);
        }
        if (!finish(acc, b, g, 0)) return false;
      }
      continue;
    }
    if (nb) {
      // C6.5: the strips of all rows of x (bank 0, K words each); the blocks of
      // T in a loop whose count is T >> log2(Tb) + 1; then per row its epilogue
      // (in a scope per batch: its accumulators released after it)
      auto bscope = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
      OpBuilder::InsertionGuard bguard(e.b);
      e.b.setInsertionPointToEnd(&bscope.getBody().emplaceBlock());
      // §8.22 step b: G > 1 rows of x as the rows of one A tile (one EX a block
      // for all of them, its output rows 0 .. G - 1): the G rows loaded as rows
      // (bank 1, int32 x through ACC; the tile's other rows whatever is there,
      // their outputs unused),
      // transposed into the [K, D] tile form (after them), then each D x D block
      // transposed into the A form at word 0
      const bool oneEx = G > 1;
      if (oneEx) {
        llvm::DenseMap<int, std::pair<int64_t, int64_t>> at;
        if (p.bLoop >= 0) at[p.bLoop] = {b, 1};
        at[p.gLoop] = {0, G};
        Value xv = e.view(p.x.view, xMap, at, {p.bLoop});
        if (xI32) {                                 // (int32 x: the rows into ACC, one VE copy to int8)
          Value xa = e.alloc({G, K}, p.x.et, "acc", "packed");
          sahl::LoadOp::create(e.b, e.loc, xv, xa);
          sahl::StripOp::create(e.b, e.loc, xa, placedA({G, K}, sb))->setAttr("sa.packed", e.b.getUnitAttr());
        } else {
          sahl::LoadOp::create(e.b, e.loc, xv, placedA({G, K}, sb))->setAttr("sa.rows", e.b.getUnitAttr());
        }
        Value cols = placedA({K, d}, sb + K);
        sahl::TransposeOp::create(e.b, e.loc, placedA({d, K}, sb), cols);
        sahl::TransposeOp::create(e.b, e.loc, cols, placedA({d, K}, 0));
      } else {
        for (int64_t g = 0; g < G; ++g) {
          loadX(b, g);
          sahl::StripOp::create(e.b, e.loc, e.sub(xl, {0}, {K}), placedA({d, K}, g * K));
        }
      }
      const int64_t tb = nb * d, blocks = N / tb + 1, rowElems = blocks * tb;
      auto accBuf = [&](int64_t n) {
        Value a = e.alloc({n}, accT, "acc", "packed");
        if (accT.isInteger(64)) a.getDefiningOp()->setAttr("sa.accumulator", e.b.getUnitAttr());
        sahl::ReserveOp::create(e.b, e.loc, a, false);
        return a;
      };
      Value scratch = accBuf(((oneEx ? 0 : G - 1) + d) * tb);
      // (each row's buffer one block longer in front: §8.22 step c, block i - 1's
      // copies in iteration i, iteration 0's into that guard block)
      SmallVector<Value> rowsAll, rowsAcc;
      for (int64_t g = 0; g < G; ++g) {
        rowsAll.push_back(accBuf(tb + rowElems));
        rowsAcc.push_back(e.sub(rowsAll.back(), {tb}, {rowElems}));
      }
      // the block count: T is a multiple of D (the runtime pads it), so
      // ceil(T / Tb) = ((T * (M - 1)) >> log2(M Tb)) + 1 for a power of two
      // M >= max_dynamic / D (the setup entry's shift: at most 15 bits); else
      // (T >> log2 Tb) + 1, one block past T when T is a multiple of Tb
      const int64_t lgTb = int64_t(llvm::Log2_64(uint64_t(tb)));
      const int64_t M = int64_t(llvm::bit_ceil(uint64_t(std::max<int64_t>(maxDyn / d, 2))));
      Value tv = Nv;
      int64_t sh = lgTb;
      if (lgTb + int64_t(llvm::Log2_64(uint64_t(M))) <= 15) {
        auto mul = arith::MulIOp::create(e.b, e.loc, Nv, arith::ConstantIndexOp::create(e.b, e.loc, M - 1));
        mul->setAttr("sa.index", e.b.getUnitAttr());
        tv = mul;
        sh += int64_t(llvm::Log2_64(uint64_t(M)));
      }
      Value shv = arith::ShRUIOp::create(e.b, e.loc, tv, arith::ConstantIndexOp::create(e.b, e.loc, sh));
      auto cnt = arith::AddIOp::create(e.b, e.loc, shv, arith::ConstantIndexOp::create(e.b, e.loc, 1));
      cnt->setAttr("sa.index", e.b.getUnitAttr());
      // §8.22 step c: the loop software-pipelined, iteration i = block i's LD,
      // block i - 1's EX(s) and copies, block i's transpose: with the commands
      // dispatched in order, the LD of block i runs beside the EX of block i - 1
      // (no block past T is read: the last block's EX and copies follow the
      // loop, the copies' destination at the loop PARAM's final value; iteration
      // 0's EX reads whatever SPAD_B holds, its copies go to the guard block)
      // Each iteration covers Tb rows as two halves whose tiles alternate SPAD_B
      // banks 0 / 1 (nb > 1): EX and VE conflict on any common bank, so with one
      // bank a half's transpose waits for the previous half's EX; with two it
      // runs beside it. Per half k the body issues k's LD, k - 1's EX, k's
      // transpose, then k - 1's copies (which wait for that EX): the VE
      // transposes while the EX runs. Only when a half's raw rows are at least
      // 8 KB: smaller halves pay the transpose's fixed cost twice per block for
      // less overlap (head_dim 64 at 128 rows a block: no gain at long T, a
      // loss at short T in the cycle model; --iree-sa-attn-block 256 gives them
      // halves of 128 rows, faster from T = 256, slower below). Otherwise one
      // block per iteration, as before.
      const int64_t nh = nb > 1 && (tb / 2) * K >= 8192 ? 2 : 1, hb = tb / nh, nbh = nb / nh;
      auto ex = [&](int64_t bank) {
        Value tl = placedDyn({nbh, K, d}, ValueRange{}, "spad_b", bank);
        if (oneEx)
          sahl::MmaOp::create(e.b, e.loc, placedA({d, K}, 0), tl, e.sub(scratch, {0}, {hb}), false);
        else
          for (int64_t g = 0; g < G; ++g)
            sahl::MmaOp::create(e.b, e.loc, placedA({d, K}, g * K), tl, e.sub(scratch, {g * hb}, {hb}), false);
      };
      // the copies of the half that starts at element `at` of the row buffers
      // (as of iteration 0: the loop PARAM moves them on by Tb per iteration)
      auto copies = [&](int64_t at, StringRef adv) {
        for (int64_t g = 0; g < G; ++g) {
          auto c = memref::CopyOp::create(e.b, e.loc, e.sub(scratch, {g * hb}, {hb}), e.sub(rowsAll[g], {at}, {hb}));
          c->setAttr(adv, e.b.getI64IntegerAttr(1));
        }
      };
      auto lp = sahl::LoopOp::create(e.b, e.loc, blocks, ArrayRef<int64_t>{tb * rowPitch, nb}, cnt);
      {
        OpBuilder::InsertionGuard guard(e.b);
        e.b.setInsertionPointToEnd(&lp.getBody().emplaceBlock());
        Value raw = placedA({hb, K}, sb);
        for (int64_t h = 0; h < nh; ++h) {
          llvm::DenseMap<int, std::pair<int64_t, int64_t>> at;
          if (p.bLoop >= 0) at[p.bLoop] = {b, 1};
          at[p.kLoop] = {0, K};
          at[p.nLoop] = {h * hb, hb};
          auto l = sahl::LoadOp::create(e.b, e.loc, e.view(p.m.view, mMap, at, {p.bLoop}), raw);
          l->setAttr("sa.rows", e.b.getUnitAttr());
          l->setAttr("sa.advance", e.b.getI64IntegerAttr(0));
          // the previous half: the last of the previous iteration, or this one's first
          const int64_t prev = (h + nh - 1) % nh;
          ex(prev);
          if (nh == 1) copies(0, "sa.advance");      // (one bank: the copies first, as before)
          sahl::TransposeOp::create(e.b, e.loc, raw, placedDyn({nbh, K, d}, ValueRange{}, "spad_b", h));
          if (nh > 1) copies(h == 0 ? tb - hb : tb, "sa.advance");
        }
      }
      ex(nh - 1);
      copies(tb - hb, "sa.advance_final");
      for (int64_t g = 0; g < G; ++g) {
        auto scope = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
        OpBuilder::InsertionGuard guard(e.b);
        e.b.setInsertionPointToEnd(&scope.getBody().emplaceBlock());
        if (!finish(rowsAcc[g], b, g, 0)) return false;
      }
      continue;
    }
    if (G == 1) {
      loadX(b, 0);
      if (nk == 1) replicate(0, K);
    }
    step = 0;
    for (int64_t c0 = 0; c0 < nt; c0 += nc) {
      if (xRows && G > 1 && c0 > 0) {               // the rows of x again: the cursor back to row (b, 0)
        auto r = sahl::CursorResetOp::create(e.b, e.loc);
        if (b) r->setAttr("sa.skip", e.b.getI64IntegerAttr(b * G));
      }
      Value bk = nk == 1 ? loadB(b, c0, 0, K) : Value();
      for (int64_t g = 0; g < G; ++g) {
        if (G > 1) {
          loadX(b, g);
          replicate(0, K);
        }
        auto scope = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
        if (epi && xInRaw) scope.setSpadFromAttr(e.b.getI64IntegerAttr(sb + (K + d - 1) / d));
        OpBuilder::InsertionGuard guard(e.b);
        e.b.setInsertionPointToEnd(&scope.getBody().emplaceBlock());
        Value acc = e.alloc({nOut}, accT, "acc", "packed");
        if (accT.isInteger(64)) acc.getDefiningOp()->setAttr("sa.accumulator", e.b.getUnitAttr());
        if (nk == 1) {
          sahl::MmaOp::create(e.b, e.loc, placedA({d, K}, 0), bk, acc, false);
        } else {
          for (int64_t kb = 0; kb < nk; ++kb) {
            int64_t k0 = kb * kc, kl = std::min<int64_t>(kc, K - k0);
            Value bt = loadB(b, c0, k0, kl);
            replicate(k0, kl);
            sahl::MmaOp::create(e.b, e.loc, placedA({d, kl}, 0), bt, acc, kb > 0);
          }
        }
        if (!finish(acc, b, g, c0)) return false;
      }
    }
  }
  eraseKernel(k);
  return true;
}

// Decode's attention micro-kernel (AttnPlan).
bool expandAttention(sahl::KernelOp k, AttnPlan p, const ::sa::Layout &lay, int64_t d, int64_t maxDyn) {
  const int64_t H = p.H, hs = p.hs, sb = lay.sbank, hw = hs / d, logd = int64_t(llvm::Log2_64(uint64_t(d)));
  if (maxDyn % d || hs % d || maxDyn * hw > sb) return false;
  auto sv = p.cache.getDefiningOp<memref::SubViewOp>();
  if (!sv || sv.getSizes().size() != 1) return false;
  linalg::GenericOp epi;
  Value acc = p.bmm.getDpsInits()[0];
  for (Operation *u : acc.getUsers())
    if (auto g = dyn_cast<linalg::GenericOp>(u)) epi = g;
  if (!epi) return false;
  Type accT = cast<MemRefType>(acc.getType()).getElementType();
  Expander e{OpBuilder(k), k.getLoc(), d};
  MLIRContext *ctx = k.getContext();
  Type f32 = Float32Type::get(ctx), i8 = IntegerType::get(ctx, 8);
  Value T = sv.getSizes()[0];
  auto subT = [&](Value v, ArrayRef<int64_t> offs, ArrayRef<OpFoldResult> sizes, ArrayRef<int64_t> shape) {
    auto mt = cast<MemRefType>(v.getType());
    SmallVector<OpFoldResult> o, st;
    for (int64_t x : offs) o.push_back(e.b.getIndexAttr(x)), st.push_back(e.b.getIndexAttr(1));
    auto rt = memref::SubViewOp::inferRankReducedResultType(shape, mt, o, sizes, st);
    return memref::SubViewOp::create(e.b, e.loc, cast<MemRefType>(rt), v, o, sizes, st);
  };
  auto I = [&](int64_t x) -> OpFoldResult { return e.b.getIndexAttr(x); };
  const int64_t DYN = ShapedType::kDynamic;
  auto placed = [&](ArrayRef<int64_t> shape, ValueRange dyn, StringRef mem, int64_t at) {
    auto a = memref::AllocOp::create(e.b, e.loc, MemRefType::get(shape, i8), dyn);
    a->setAttr("sa.mem", e.b.getStringAttr(mem));
    a->setAttr(mem == "spad_b" ? "sa.bank" : "sa.word", e.b.getI64IntegerAttr(at));
    return Value(a);
  };
  auto accAlloc = [&](int64_t n) {
    Value c = e.alloc({n}, accT, "acc", "packed");
    if (accT.isInteger(64)) c.getDefiningOp()->setAttr("sa.accumulator", e.b.getUnitAttr());
    sahl::ReserveOp::create(e.b, e.loc, c, false);
    return c;
  };
  // the epilogue on a head: its inputs (the accumulator view, a per-head word) -> out
  auto epilogue = [&](Value accView, Value headWord, Value out) {
    SmallVector<Value> ins;
    SmallVector<AffineMap> maps;
    AffineMap id1 = AffineMap::getMultiDimIdentityMap(1, ctx), none = AffineMap::get(1, 0, ctx);
    for (Value in : epi.getDpsInputs()) {
      if (in == acc) ins.push_back(accView), maps.push_back(id1);
      else if (headWord) ins.push_back(headWord), maps.push_back(none);
      else return false;
    }
    maps.push_back(id1);
    auto g = linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ins, ValueRange{out}, maps,
                                       SmallVector<utils::IteratorType>{utils::IteratorType::parallel});
    IRMapping map;
    epi.getRegion().cloneInto(&g.getRegion(), map);
    return true;
  };
  sahl::ClaimSpadOp::create(e.b, e.loc, 2 * sb);
  auto shift = arith::ShRUIOp::create(e.b, e.loc, T, arith::ConstantIndexOp::create(e.b, e.loc, logd));
  Value tiles = shift.getResult();
  Value y = p.store.getDst();
  if (p.scores) {
    if (epi.getNumDpsInputs() != 2) return false;
    Value sqv = e.alloc({H}, f32, "acc", "packed");
    sahl::LoadOp::create(e.b, e.loc, p.sq, sqv);
    Value sqb = e.alloc({H}, f32, "acc", "bcast");
    sahl::BcastOp::create(e.b, e.loc, sqv, sqb);
    Value srcw = e.alloc({hs}, cast<MemRefType>(p.small.getType()).getElementType(), "acc", "packed");
    sahl::ReserveOp::create(e.b, e.loc, srcw, false);
    Value c = accAlloc(d * (maxDyn / d) * d);
    auto ra = memref::AllocOp::create(e.b, e.loc, MemRefType::get({H, DYN}, f32), ValueRange{T});
    ra->setAttr("sa.mem", e.b.getStringAttr("acc"));
    ra->setAttr("sa.layout", e.b.getStringAttr("rows"));
    Value res = ra;
    sahl::ReserveOp::create(e.b, e.loc, res, false);
    for (int64_t h = 0; h < H; ++h) {
      Value kraw = placed({DYN, hs}, ValueRange{T}, "spad_a", sb);
      auto l = sahl::LoadOp::create(e.b, e.loc, subT(p.cache, {0, h, 0}, {T, I(1), I(hs)}, {DYN, hs}), kraw);
      l->setAttr("sa.rows", e.b.getUnitAttr());
      Value kt = placed({DYN, hs, d}, ValueRange{tiles}, "spad_b", 0);
      sahl::TransposeOp::create(e.b, e.loc, kraw, kt);
      sahl::LoadOp::create(e.b, e.loc, subT(p.small, {h, 0, 0}, {I(1), I(hs), I(1)}, {hs}), srcw);
      Value strip = placed({d, hs}, ValueRange{}, "spad_a", 0);
      sahl::StripOp::create(e.b, e.loc, srcw, strip);
      sahl::MmaOp::create(e.b, e.loc, strip, kt, c, false);
      Value word = subT(sqb, {h}, {I(1)}, {});
      if (!epilogue(subT(c, {0}, {T}, {DYN}), word, subT(res, {h, 0}, {I(1), T}, {DYN}))) return false;
    }
    // the H rows of T scores, back to back
    auto yt = cast<MemRefType>(y.getType());
    Value yv = y;
    if (yt.getRank() == 3 && yt.getDimSize(2) == 1) {
      SmallVector<ReassociationIndices> re = {{0}, {1, 2}};
      yv = memref::CollapseShapeOp::create(e.b, e.loc, y, re);
    }
    sahl::StoreOp::create(e.b, e.loc, res, yv);
  } else {
    if (epi.getNumDpsInputs() != 1) return false;
    auto pt = cast<MemRefType>(p.small.getType());
    auto psub = ddrRoot(p.small).getDefiningOp<IREE::HAL::InterfaceBindingSubspanOp>();
    if (!psub || psub.getDynamicDims().size() != 1 || pt.getRank() != 3 || pt.getDimSize(1) != 1) return false;
    // the H rows of p (its own length), back to back
    auto pa = memref::AllocOp::create(e.b, e.loc, MemRefType::get({H, DYN}, pt.getElementType()),
                                      ValueRange{psub.getDynamicDims()[0]});
    pa->setAttr("sa.mem", e.b.getStringAttr("acc"));
    pa->setAttr("sa.layout", e.b.getStringAttr("rows"));
    Value pl = pa;
    sahl::LoadOp::create(e.b, e.loc, p.small, pl);
    Value c = accAlloc(d * hw * d);
    Value res = e.alloc({hs}, f32, "acc", "packed");
    sahl::ReserveOp::create(e.b, e.loc, res, false);
    for (int64_t h = 0; h < H; ++h) {
      Value strip = placed({d, maxDyn}, ValueRange{}, "spad_a", 0);
      sahl::StripOp::create(e.b, e.loc, subT(pl, {h, 0}, {I(1), T}, {DYN}), strip);
      Value vb = placed({hw, DYN, d}, ValueRange{T}, "spad_b", 1);
      auto l = sahl::LoadOp::create(e.b, e.loc, subT(p.cache, {0, h, 0}, {T, I(1), I(hs)}, {DYN, hs}), vb);
      l->setAttr("sa.interleave", e.b.getUnitAttr());
      sahl::MmaOp::create(e.b, e.loc, strip, vb, c, false);
      if (!epilogue(subT(c, {0}, {I(hs)}, {hs}), Value(), res)) return false;
      sahl::StoreOp::create(e.b, e.loc, res, subT(y, {h, 0, 0}, {I(1), I(1), I(hs)}, {hs}));
    }
  }
  eraseKernel(k);
  return true;
}

// The fused decode attention's core (AttnLayerPlan, docs/fusion_design.md §6.4.2).
// Per KV head: the A tile of its G query rows from q (local), the scores by the
// T loop of expandContraction (§8.22: blocks of Tb rows, software-pipelined,
// halves in alternating SPAD_B banks), then per query row, each a 1-D piece of
// the matched generic over the row's T (the generic lowering): the scores'
// epilogue, the masked max, p (int8, SPAD_A), its sum, p . V on the GEMV unit
// (p the GEMV's x), and p . V's epilogue into the row's slice of the output.
// The intermediates stay in local memory; only the caches are read from DDR.
// All of it in one scope (its SPAD_A claim ends with it; the output reserved before).
// interleave false (SaCodegen's retry after ACC full, tile_shrink > 0): one set of the
// heads' buffers, each head's post right after its scores (in order, less ACC).
bool expandAttnLayer(sahl::KernelOp k, AttnLayerPlan p, const ::sa::Layout &lay, int64_t d, int64_t attnBlock,
                     int64_t maxDyn, bool interleave, int64_t gemvMr, bool gemvRpitch) {
  const int64_t npar = interleave ? 2 : 1;
  const int64_t H = p.H, G = p.G, K = p.hd, sb = lay.sbank, nt = K / d;
  if (K % d || G > d || 2 * K > sb) return notExpanded(k, __LINE__);
  // blocks of Tb rows (expandContraction's: nb tiles a power of two, 128 rows by default)
  int64_t nb = int64_t(llvm::bit_floor(uint64_t(sb / K)));
  const int64_t blk = attnBlock > 0 ? attnBlock : 128;
  nb = std::min(nb, std::max<int64_t>(int64_t(llvm::bit_floor(uint64_t(std::max<int64_t>(blk / d, 1)))), 1));
  SmallVector<int64_t> kst;
  int64_t koff;
  if (nb < 1 || failed(cast<MemRefType>(p.kCache.getType()).getStridesAndOffset(kst, koff)) ||
      ShapedType::isDynamic(kst[0]))
    return notExpanded(k, __LINE__);
  const int64_t rowPitch = kst[0];                 // (int8: bytes between the cache's rows of T)
  // The untiled form (§6.4.2's schedule): the whole cache of a head in one SPAD_B bank
  // (max_dynamic x head_dim), no T loop. SPAD_A bank 0: q's int8 (H G hd bytes, may be
  // there before the kernel) and the A tiles of all rows (K words each), written before
  // the loop; bank 1 (placed as is): a head's raw K rows, then p's row (or after the A
  // tiles when bank 1 is full: Gemma's head_dim 256).
  const int64_t qWords = (H * G * K + d - 1) / d, rawWords = maxDyn * K / d;
  const int64_t rowWordsU = (maxDyn + d - 1) / d;
  const bool pInBank1 = rawWords + rowWordsU <= sb;
  // (A tiles: one a head, its G rows as the tile's rows; built through staging rows
  // in bank 1 before the loop: G + D rows of K)
  // A tiles of D query rows each (all heads' rows in order; a head's G rows in one tile
  // when G divides D, else one tile a head)
  const bool shared = d % G == 0 || H * G <= d;
  const int64_t nA = shared ? (H * G + d - 1) / d : H, aRows = shared ? std::min<int64_t>(d, H * G) : G;
  const bool whole = qWords + nA * K + (pInBank1 ? 0 : rowWordsU) <= sb && rawWords <= sb && (aRows + d) * K / d <= sb;
  // (the packed K cache: the scores of 8 groups, 8 D keys, a GEMV pass; its rows that long)
  const int64_t kpPass = 8 * d, kpRow = (maxDyn + kpPass - 1) / kpPass * kpPass, kpX = H * G * K / d;
  const int64_t tb = nb * d, blocks = maxDyn / tb + 1,
                rowElems = p.kPacked ? kpRow : whole ? maxDyn : blocks * tb;
  // p's row: the untiled form as above; the tiled form in bank 0 after the A tiles (K words
  // each); the packed K cache's after the int8 q rows
  const int64_t pAt = p.kPacked ? kpX : whole ? (pInBank1 ? sb + rawWords : nA * K) : nA * K;
  if (p.kPacked && ((H * G * K) % d || kpX + kpRow / d > sb)) return notExpanded(k, __LINE__);
  if (!p.kPacked && !whole && qWords + pAt + (rowElems + d - 1) / d > sb) return notExpanded(k, __LINE__);

  Expander e{OpBuilder(k), k.getLoc(), d};
  MLIRContext *ctx = k.getContext();
  Type f32 = Float32Type::get(ctx), i8 = IntegerType::get(ctx, 8), i32 = IntegerType::get(ctx, 32);
  Type accT = cast<MemRefType>(p.bmm.getDpsInits()[0].getType()).getElementType();
  // the q path before the kernel: its generics' temps released after each (the RoPE
  // gather's broadcasts alone fill an ACC bank; unfused, each was a dispatch of its own)
  for (Operation *o = k->getPrevNode(); o; o = o->getPrevNode())
    if (isa<linalg::GenericOp>(o)) o->setAttr("sa.release_temps", UnitAttr::get(ctx));
  sahl::ReserveOp::create(e.b, e.loc, p.out, false);
  auto top = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
  OpBuilder::InsertionGuard topGuard(e.b);
  e.b.setInsertionPointToEnd(&top.getBody().emplaceBlock());
  // SPAD_A after the buffers already there (q, int8, may be one): the A tile and p's
  // row in the first bank, the staging rows and a block's raw rows from word sb on
  {
    const int64_t hbMax = nb > 1 && (tb / 2) * K >= 8192 ? tb / 2 : tb;
    auto c = sahl::ClaimSpadOp::create(
        e.b, e.loc, p.kPacked ? kpX + kpRow / d
                    : whole   ? sb + rawWords + (pInBank1 ? rowWordsU : 0)
                              : sb + std::max<int64_t>(2 * K, hbMax * K / d));
    c->setAttr("sa.relative", e.b.getUnitAttr());
  }
  auto placedA = [&](ArrayRef<int64_t> shape, int64_t word) {
    Value v = e.alloc(shape, i8, "spad_a", "");
    v.getDefiningOp()->setAttr("sa.word", e.b.getI64IntegerAttr(word));
    return v;
  };
  auto placedDyn = [&](ArrayRef<int64_t> shape, StringRef mem, int64_t at) -> Value {
    auto a = memref::AllocOp::create(e.b, e.loc, MemRefType::get(shape, i8), ValueRange{});
    a->setAttr("sa.mem", e.b.getStringAttr(mem));
    a->setAttr(mem == "spad_b" ? "sa.bank" : "sa.word", e.b.getI64IntegerAttr(at));
    return Value(a);
  };
  // a rank-reduced static view
  auto view = [&](Value v, ArrayRef<int64_t> offs, ArrayRef<OpFoldResult> sizes, ArrayRef<int64_t> shape) {
    SmallVector<OpFoldResult> o, st;
    for (int64_t x : offs) o.push_back(e.b.getIndexAttr(x)), st.push_back(e.b.getIndexAttr(1));
    auto rt = memref::SubViewOp::inferRankReducedResultType(shape, cast<MemRefType>(v.getType()), o, sizes, st);
    return Value(memref::SubViewOp::create(e.b, e.loc, cast<MemRefType>(rt), v, o, sizes, st));
  };
  auto ix = [&](int64_t x) -> OpFoldResult { return e.b.getIndexAttr(x); };
  // s_q, one word per (head, row)
  auto sqt = cast<MemRefType>(p.sq.getType());
  Value sqw = e.alloc(sqt.getShape(), f32, "acc", "bcast");
  sahl::BcastOp::create(e.b, e.loc, p.sq, sqw);
  auto sqOf = [&](int64_t b, int64_t g) {
    int64_t w = b * G + g;
    SmallVector<int64_t> offs;
    SmallVector<OpFoldResult> one;
    for (int64_t r = sqt.getRank() - 1; r >= 0; --r) offs.insert(offs.begin(), w % sqt.getDimSize(r)), w /= sqt.getDimSize(r);
    for (int64_t r = 0; r < sqt.getRank(); ++r) one.push_back(ix(1));
    return view(sqw, offs, one, {});
  };
  // the block count (expandContraction's): ceil(T / Tb) through a power of two M, else (T >> log2 Tb) + 1
  const int64_t lgTb = int64_t(llvm::Log2_64(uint64_t(tb)));
  const int64_t Mp = int64_t(llvm::bit_ceil(uint64_t(std::max<int64_t>(maxDyn / d, 2))));
  Value tv = p.tK;
  int64_t sh = lgTb;
  if (lgTb + int64_t(llvm::Log2_64(uint64_t(Mp))) <= 15) {
    auto mul = arith::MulIOp::create(e.b, e.loc, p.tK, arith::ConstantIndexOp::create(e.b, e.loc, Mp - 1));
    mul->setAttr("sa.index", e.b.getUnitAttr());
    tv = mul;
    sh += int64_t(llvm::Log2_64(uint64_t(Mp)));
  }
  Value shv = arith::ShRUIOp::create(e.b, e.loc, tv, arith::ConstantIndexOp::create(e.b, e.loc, sh));
  auto cnt = arith::AddIOp::create(e.b, e.loc, shv, arith::ConstantIndexOp::create(e.b, e.loc, 1));
  cnt->setAttr("sa.index", e.b.getUnitAttr());
  // a 1-D piece of a matched generic: its body over the given operands (loop index 1, T, becomes 0)
  AffineMap id1 = AffineMap::getMultiDimIdentityMap(1, ctx), none = AffineMap::get(1, 0, ctx);
  int64_t pieceBank = -1;                          // (post's bank for the pieces it emits)
  auto piece = [&](linalg::GenericOp g, ArrayRef<Value> ins, ArrayRef<AffineMap> inMaps, Value out, bool reduce) {
    SmallVector<AffineMap> maps(inMaps);
    maps.push_back(reduce ? none : id1);
    auto g1 = linalg::GenericOp::create(
        e.b, e.loc, TypeRange{}, ins, ValueRange{out}, maps,
        SmallVector<utils::IteratorType>{reduce ? utils::IteratorType::reduction : utils::IteratorType::parallel});
    IRMapping map;
    g.getRegion().cloneInto(&g1.getRegion(), map);
    if (pieceBank >= 0) g1->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(pieceBank));
    bool ok = true;
    g1.walk([&](linalg::IndexOp io) {
      if (io.getDim() != 1) {
        ok = false;
        return;
      }
      OpBuilder ib(io);
      io.replaceAllUsesWith(linalg::IndexOp::create(ib, io.getLoc(), 0).getResult());
      io.erase();
    });
    // x % c + (x / c) c -> x (the packed K cache's key index, [T / D, D] collapsed by IREE)
    g1.walk([&](arith::AddIOp a) {
      for (int i = 0; i < 2; ++i) {
        auto rem = a->getOperand(i).getDefiningOp<arith::RemSIOp>();
        auto mul = a->getOperand(1 - i).getDefiningOp<arith::MulIOp>();
        auto div = mul ? mul.getLhs().getDefiningOp<arith::DivSIOp>() : arith::DivSIOp();
        if (!rem || !div) continue;
        auto c0 = getConstantIntValue(rem.getRhs()), c1 = getConstantIntValue(div.getRhs()),
             c2 = getConstantIntValue(mul.getRhs());
        if (rem.getLhs() != div.getLhs() || !c0 || !c1 || !c2 || *c0 != *c1 || *c1 != *c2 || *c0 <= 0) continue;
        a.replaceAllUsesWith(rem.getLhs());
        return;
      }
    });
    return ok;
  };
  auto scalar = [&](Value init) {
    auto a = memref::AllocOp::create(e.b, e.loc, MemRefType::get({}, f32));
    linalg::FillOp::create(e.b, e.loc, init, a.getResult());
    return Value(a);
  };
  Value outFlat = memref::CollapseShapeOp::create(
      e.b, e.loc, p.out, SmallVector<ReassociationIndices>{llvm::to_vector(llvm::seq<int64_t>(0, cast<MemRefType>(p.out.getType()).getRank()))});

  // (T: the K slice's length for every piece; p's and the V slice's are equal to it, as
  // the IR's shapes require, and one length lets sahw-fuse-ve merge across the pieces)
  p.tP = p.tV = p.tK;
  // per query row (b, g), its scores' accumulator: scores, max, p, sum, p . V, its epilogue
  // (bank >= 0: its buffers and temps in that ACC bank, apart from the next head's EX)
  auto post = [&](int64_t b, int64_t g, Value rowAcc, int64_t bank = -1) -> bool {
    auto scope = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
    OpBuilder::InsertionGuard guard(e.b);
    e.b.setInsertionPointToEnd(&scope.getBody().emplaceBlock());
    auto inBank = [&](Operation *o) {
      if (bank >= 0) o->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(bank));
    };
    pieceBank = bank;
    Value srow = e.alloc({rowElems}, f32, "acc", "packed");
    inBank(sahl::ReserveOp::create(e.b, e.loc, srow, false));
    if (!piece(p.scoresEpi, {e.prefix(rowAcc, p.tK), sqOf(b, g)}, {id1, none}, e.prefix(srow, p.tK), false))
      return false;
    Value mx = scalar(p.maxInit);
    if (!piece(p.maxR, {p.pos, e.prefix(srow, p.tP)}, {none, id1}, mx, true)) return false;
    Value prow = placedA({rowElems}, pAt);
    if (!piece(p.probs, {p.pos, e.prefix(srow, p.tP), mx}, {none, id1, none}, e.prefix(prow, p.tP), false)) return false;
    Value sum = scalar(p.sumInit);
    if (!piece(p.sumR, {e.prefix(prow, p.tP)}, {id1}, sum, true)) return false;
    Value acc2 = e.alloc({K}, i32, "acc", "packed");
    inBank(sahl::ReserveOp::create(e.b, e.loc, acc2, false));
    for (int64_t c0 = 0; c0 < nt; c0 += 8) {
      const int64_t ncg = std::min<int64_t>(8, nt - c0);
      Value vv = cast<MemRefType>(p.vCache.getType()).getRank() == 4
                     ? view(p.vCache, {b, c0, 0, 0}, {ix(1), ix(ncg), OpFoldResult(p.tV), ix(d)},
                            {ncg, ShapedType::kDynamic, d})
                     : view(p.vCache, {c0, 0, 0}, {ix(ncg), OpFoldResult(p.tV), ix(d)}, {ncg, ShapedType::kDynamic, d});
      sahl::GemvOp::create(e.b, e.loc, prow, vv, nt > 8 ? e.sub(acc2, {c0 * d}, {ncg * d}) : acc2, false);
    }
    bool ok = piece(p.pvEpi, {acc2, sum}, {id1, none}, e.sub(outFlat, {(b * G + g) * K}, {K}), false);
    pieceBank = -1;
    return ok;
  };

  if (p.kPacked) {
    // q . K^T on the GEMV unit (docs/long_context_attention.md §6): x the int8 q rows (all
    // heads', SPAD_A word 0), the weight strips head b's packed groups [T / D, hd, D], 8 a
    // command (8 D keys). Per head a LOOP_END of ceil(T / 8 D) passes (the strips 8 groups on
    // in DDR, the scores 8 words on in ACC), mr rows of x a command (GEMV_MR, the rows' scores
    // a row pitch apart: CAPS bit 29); the head's G rows of int32 scores [G, T, D] by its
    // parity in ACC bank 0 / 1. Then the previous head's rows' post while the loop's commands
    // run (as the untiled form; the last pass's keys past T: whatever, masked by the post).
    const int64_t mr = std::max<int64_t>(1, std::min<int64_t>(gemvRpitch ? gemvMr : 1, G)), nS = kpRow / d;
    Value xq = placedA({H * G, K}, 0);
    const bool h1 = cast<MemRefType>(p.q.getType()).getRank() == 2;      // (one KV head: q [G, hd], K [?, hd, D])
    sahl::StripOp::create(e.b, e.loc,
                          h1 ? p.q
                             : Value(memref::CollapseShapeOp::create(e.b, e.loc, p.q,
                                                                     SmallVector<ReassociationIndices>{{0, 1}, {2}})),
                          xq)
        ->setAttr("sa.packed", e.b.getUnitAttr());
    // ceil(T / 8 D) (as the T loops' block count)
    const int64_t lgP = int64_t(llvm::Log2_64(uint64_t(kpPass)));
    if (lgP + int64_t(llvm::Log2_64(uint64_t(Mp))) > 15) return notExpanded(k, __LINE__);
    auto mulP = arith::MulIOp::create(e.b, e.loc, p.tK, arith::ConstantIndexOp::create(e.b, e.loc, Mp - 1));
    mulP->setAttr("sa.index", e.b.getUnitAttr());
    Value shP = arith::ShRUIOp::create(e.b, e.loc, mulP,
                                       arith::ConstantIndexOp::create(e.b, e.loc, lgP + int64_t(llvm::Log2_64(uint64_t(Mp)))));
    auto passes = arith::AddIOp::create(e.b, e.loc, shP, arith::ConstantIndexOp::create(e.b, e.loc, 1));
    passes->setAttr("sa.index", e.b.getUnitAttr());
    Value rows[2];
    for (int64_t par = 0; par < npar; ++par) {
      rows[par] = e.alloc({G, nS, d}, i32, "acc", "");
      sahl::ReserveOp::create(e.b, e.loc, rows[par], false)->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(par));
    }
    for (int64_t b = 0; b <= H; ++b) {
      if (b < H) {
        auto lp = sahl::LoopOp::create(e.b, e.loc, kpRow / kpPass, ArrayRef<int64_t>{8 * K * d, 8}, passes);
        OpBuilder::InsertionGuard guard(e.b);
        e.b.setInsertionPointToEnd(&lp.getBody().emplaceBlock());
        Value w = h1 ? view(p.kCache, {0, 0, 0}, {ix(8), ix(K), ix(d)}, {8, K, d})
                     : view(p.kCache, {b, 0, 0, 0}, {ix(1), ix(8), ix(K), ix(d)}, {8, K, d});
        for (int64_t g0 = 0; g0 < G; g0 += mr) {
          const int64_t n = std::min<int64_t>(mr, G - g0);
          auto gv = sahl::GemvOp::create(e.b, e.loc, e.sub(xq, {b * G + g0, 0}, {n, K}), w,
                                         e.sub(rows[b % npar], {g0, 0, 0}, {n, 8, d}), false);
          gv->setAttr("sa.advance", e.b.getI64IntegerAttr(0));
          gv->setAttr("sa.advance_acc", e.b.getI64IntegerAttr(1));
        }
      }
      const int64_t pb = interleave ? b - 1 : b;
      if (pb >= 0 && pb < H)
        for (int64_t g = 0; g < G; ++g) {
          Value row = memref::CollapseShapeOp::create(e.b, e.loc, e.sub(rows[pb % npar], {g, 0, 0}, {1, nS, d}),
                                                      SmallVector<ReassociationIndices>{{0, 1, 2}});
          if (!post(pb, g, row, interleave ? pb & 1 : -1)) return notExpanded(k, __LINE__);
        }
    }
    eraseKernel(k);
    return true;
  }
  // the A tiles (§8.22 step b): D query rows of q each (int32 in ACC: one VE copy to int8)
  // as rows of staging in bank 1, transposed into the [K, D] form after them, each D x D
  // block transposed into the A form (bank 0, K words a tile). One EX a head with its
  // rows' tile: its output rows (the head's first row's place in the tile on) are its
  // rows' scores, the others whatever (two transposes a tile, not a head: Qwen3's 16
  // rows are one tile)
  Value qRows = memref::CollapseShapeOp::create(e.b, e.loc, p.q, SmallVector<ReassociationIndices>{{0, 1}, {2}});
  auto aTile = [&](int64_t t) { return placedA({d, K}, t * K); };
  for (int64_t t = 0; t < nA; ++t) {
    const int64_t r0 = shared ? t * d : t * G, nr = shared ? std::min<int64_t>(d, H * G - r0) : G;
    sahl::StripOp::create(e.b, e.loc, view(qRows, {r0, 0}, {ix(nr), ix(K)}, {nr, K}), placedA({nr, K}, sb))
        ->setAttr("sa.packed", e.b.getUnitAttr());
    Value cols = placedA({K, d}, sb + K);
    sahl::TransposeOp::create(e.b, e.loc, placedA({d, K}, sb), cols);
    sahl::TransposeOp::create(e.b, e.loc, cols, aTile(t));
  }
  // head b's tile and the row of its first query row in it
  auto tileOf = [&](int64_t b) { return shared ? b * G / d : b; };
  auto rowIn = [&](int64_t b) { return shared ? b * G % d : 0; };
  if (whole) {
    // the EX output [D, max_dynamic] (it writes all D rows), by the head's parity in ACC bank 0 / 1
    Value rowAcc[2];
    for (int64_t par = 0; par < npar; ++par) {
      rowAcc[par] = e.alloc({d * rowElems}, accT, "acc", "packed");
      if (accT.isInteger(64)) rowAcc[par].getDefiningOp()->setAttr("sa.accumulator", e.b.getUnitAttr());
      sahl::ReserveOp::create(e.b, e.loc, rowAcc[par], false)->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(par));
    }
    Value tK = p.tK;
    Value nTiles = arith::ShRUIOp::create(e.b, e.loc, tK,
                                          arith::ConstantIndexOp::create(e.b, e.loc, int64_t(llvm::Log2_64(uint64_t(d)))));
    // head b: its T rows of K (LD, SPAD_A bank 1), transposed into SPAD_B bank b mod 2 (VE),
    // its rows' EX (EX); then the previous head's rows' post (VE, GEMV) while that EX runs
    for (int64_t b = 0; b <= H; ++b) {
      if (b < H) {
        Value kv = cast<MemRefType>(p.kCache.getType()).getRank() == 3
                       ? view(p.kCache, {0, b, 0}, {OpFoldResult(tK), ix(1), ix(K)}, {ShapedType::kDynamic, K})
                       : view(p.kCache, {0, 0}, {OpFoldResult(tK), ix(K)}, {ShapedType::kDynamic, K});
        auto raw = memref::AllocOp::create(e.b, e.loc, MemRefType::get({ShapedType::kDynamic, K}, i8), ValueRange{tK});
        raw->setAttr("sa.mem", e.b.getStringAttr("spad_a"));
        raw->setAttr("sa.word", e.b.getI64IntegerAttr(sb));
        sahl::LoadOp::create(e.b, e.loc, kv, raw)->setAttr("sa.rows", e.b.getUnitAttr());
        auto tiles = memref::AllocOp::create(e.b, e.loc, MemRefType::get({ShapedType::kDynamic, K, d}, i8), ValueRange{nTiles});
        tiles->setAttr("sa.mem", e.b.getStringAttr("spad_b"));
        tiles->setAttr("sa.bank", e.b.getI64IntegerAttr(b & 1));
        sahl::TransposeOp::create(e.b, e.loc, raw, tiles);
        sahl::MmaOp::create(e.b, e.loc, aTile(tileOf(b)), tiles, rowAcc[b % npar], false);
      }
      const int64_t pb = interleave ? b - 1 : b;
      if (pb >= 0 && pb < H)
        for (int64_t g = 0; g < G; ++g)
          if (!post(pb, g, e.sub(rowAcc[pb % npar], {(rowIn(pb) + g) * rowElems}, {rowElems}), interleave ? pb & 1 : -1))
            return notExpanded(k, __LINE__);
    }
    eraseKernel(k);
    return true;
  }
  // The tiled form (the cache of a head beyond one SPAD_B bank: long contexts), with the
  // same schedule: per head b its T loop (§8.22 steps a-c and c': blocks of Tb rows,
  // software-pipelined, halves in alternating SPAD_B banks; one EX a block with the
  // head's rows' tile), then head b - 1's rows' post while the next loop's commands run.
  // The EX output (scratch, all D rows) and the rows' buffers (one block longer in front:
  // §8.22 step c's guard block) by the head's parity in ACC bank 0 / 1.
  const int64_t nh = nb > 1 && (tb / 2) * K >= 8192 ? 2 : 1, hb = tb / nh, nbh = nb / nh;
  Value scratch[2];
  SmallVector<Value> rowsAll[2];
  for (int64_t par = 0; par < npar; ++par) {
    auto accBuf = [&](int64_t n) {
      Value a = e.alloc({n}, accT, "acc", "packed");
      if (accT.isInteger(64)) a.getDefiningOp()->setAttr("sa.accumulator", e.b.getUnitAttr());
      auto r = sahl::ReserveOp::create(e.b, e.loc, a, false);
      if (interleave) r->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(par));
      return a;
    };
    scratch[par] = accBuf(d * tb);
    for (int64_t g = 0; g < G; ++g) rowsAll[par].push_back(accBuf(tb + rowElems));
  }
  for (int64_t b = 0; b <= H; ++b) {
    if (b < H) {
      const int64_t par = b % npar, r0 = rowIn(b);
      Value aT = aTile(tileOf(b));
      auto ex = [&](int64_t bank) {
        Value tl = placedDyn({nbh, K, d}, "spad_b", bank);
        sahl::MmaOp::create(e.b, e.loc, aT, tl, e.sub(scratch[par], {0}, {hb}), false);
      };
      // (row r of the EX output at r hb: the head's rows from r0 on)
      auto copies = [&](int64_t at, StringRef adv) {
        for (int64_t g = 0; g < G; ++g) {
          auto c = memref::CopyOp::create(e.b, e.loc, e.sub(scratch[par], {(r0 + g) * hb}, {hb}),
                                          e.sub(rowsAll[par][g], {at}, {hb}));
          c->setAttr(adv, e.b.getI64IntegerAttr(1));
        }
      };
      auto lp = sahl::LoopOp::create(e.b, e.loc, blocks, ArrayRef<int64_t>{tb * rowPitch, nb}, cnt);
      {
        OpBuilder::InsertionGuard guard(e.b);
        e.b.setInsertionPointToEnd(&lp.getBody().emplaceBlock());
        Value raw = placedA({hb, K}, sb);
        for (int64_t h = 0; h < nh; ++h) {
          Value kv = cast<MemRefType>(p.kCache.getType()).getRank() == 3
                         ? view(p.kCache, {h * hb, b, 0}, {ix(hb), ix(1), ix(K)}, {hb, K})
                         : view(p.kCache, {h * hb, 0}, {ix(hb), ix(K)}, {hb, K});
          auto l = sahl::LoadOp::create(e.b, e.loc, kv, raw);
          l->setAttr("sa.rows", e.b.getUnitAttr());
          l->setAttr("sa.advance", e.b.getI64IntegerAttr(0));
          ex((h + nh - 1) % nh);
          if (nh == 1) copies(0, "sa.advance");
          sahl::TransposeOp::create(e.b, e.loc, raw, placedDyn({nbh, K, d}, "spad_b", h));
          if (nh > 1) copies(h == 0 ? tb - hb : tb, "sa.advance");
        }
      }
      ex(nh - 1);
      copies(tb - hb, "sa.advance_final");
    }
    const int64_t pb = interleave ? b - 1 : b;
    if (pb >= 0 && pb < H)
      for (int64_t g = 0; g < G; ++g)
        if (!post(pb, g, e.sub(rowsAll[pb % npar][g], {tb}, {rowElems}), interleave ? pb & 1 : -1))
          return notExpanded(k, __LINE__);
  }
  eraseKernel(k);
  return true;
}

// The chunk kernel over the cache in blocks of Tb keys (docs/fusion_design.md §6.7, the
// form for any length): per unit u = (KV head b, query head g) its D rows at once,
// each VE operation over [D rows, Tb], in two passes over the blocks (no scores of T
// kept: their maximum first, then the probabilities, as the unfused build computes them):
// - pass 1, per block: K's Tb rows of head b loaded and transposed once for its G units;
//   per unit its EX, the scores' epilogue, the mask, the block's maximum per row (REDUCE
//   per row), the running maximum;
// - pass 2, per block: K again and V's Tb rows (its packed groups, the B tiles of p . V
//   as they are) and a tile of ones after them; per unit its EX, epilogue, mask, p =
//   i8(exp(s - max) 127), p into the A form (two transposes), p . V and the sum of p
//   as one EX each (the ones tile: every lane the row's sum), accumulated over the blocks;
// - per unit after: the epilogue of p . V by the sum, each row's output stored.
// The mask is arithmetic, each row at its own position: s' = min(s, (pos - key + 1/2)
// 1e30), the keys past a row's position about -1e30 (exp gives 0, the maximum is one of
// the keys before: the same max, p and sums as the IR's select of -inf / 0), so blocks
// partly or wholly past T need no VALID and the loop's body is the same for every block.
bool expandAttnChunkBlocked(sahl::KernelOp k, AttnChunkPlan c, const ::sa::Layout &lay, int64_t d, int64_t chunkBlock,
                            int64_t maxDyn) {
  AttnLayerPlan p0 = c.rows.front();
  const int64_t M = int64_t(c.rows.size()), H = p0.H, G = p0.G, K = p0.hd, sb = lay.sbank, nc = K / d;
  const int64_t hgk = H * G * K, qRowWords = hgk / d, U = H * G, Up = (U + d - 1) / d * d;
  // (64 keys: the shortest blocks a prompt's chunks fill best, about as fast as 128 at T = 2048)
  int64_t tb = chunkBlock > 0 ? chunkBlock : 64;
  tb = std::max<int64_t>(d, std::min<int64_t>(tb, (maxDyn + d - 1) / d * d) / d * d);
  const int64_t rawWords = tb * K / d;
  if (M != d || K % d || hgk % d) return notExpanded(k, __LINE__);
  // SPAD_A: bank 0 the A tiles (K words a unit), their columns after them before the
  // loops, then p's block, its columns and its A form (Tb words each); bank 1 the
  // staging matrix before the loops, a block's raw K rows. SPAD_B: bank 0 a block's K
  // tiles, bank 1 its V tiles and the ones tile.
  if (2 * U * K > sb || U * K + 3 * tb > sb || M * qRowWords > sb || rawWords > sb || (nc + 1) * tb > sb)
    return notExpanded(k, __LINE__);
  SmallVector<int64_t> kst, vst;
  int64_t koff, voff;
  auto vt = cast<MemRefType>(p0.vCache.getType());
  if (failed(cast<MemRefType>(p0.kCache.getType()).getStridesAndOffset(kst, koff)) || ShapedType::isDynamic(kst[0]) ||
      failed(vt.getStridesAndOffset(vst, voff)) || ShapedType::isDynamic(vst[vt.getRank() - 3]))
    return notExpanded(k, __LINE__);
  // (bytes between K's rows of T; the packed K cache's groups: hd D bytes a group of D keys)
  const int64_t rowPitch = p0.kPacked ? K : kst[0];
  if (p0.kPacked && tb % d) return notExpanded(k, __LINE__);
  Expander e{OpBuilder(k), k.getLoc(), d};
  MLIRContext *ctx = k.getContext();
  Type f32 = Float32Type::get(ctx), i8 = IntegerType::get(ctx, 8), i32 = IntegerType::get(ctx, 32);
  Type accT = cast<MemRefType>(p0.bmm.getDpsInits()[0].getType()).getElementType();
  auto top = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
  OpBuilder::InsertionGuard topGuard(e.b);
  e.b.setInsertionPointToEnd(&top.getBody().emplaceBlock());
  sahl::ClaimSpadOp::create(e.b, e.loc, sb + std::max<int64_t>(M * qRowWords, rawWords))
      ->setAttr("sa.relative", e.b.getUnitAttr());
  auto placedA = [&](ArrayRef<int64_t> shape, int64_t word) {
    Value v = e.alloc(shape, i8, "spad_a", "");
    v.getDefiningOp()->setAttr("sa.word", e.b.getI64IntegerAttr(word));
    return v;
  };
  auto placedB = [&](ArrayRef<int64_t> shape, int64_t bank) {
    Value v = e.alloc(shape, i8, "spad_b", "");
    v.getDefiningOp()->setAttr("sa.bank", e.b.getI64IntegerAttr(bank));
    return v;
  };
  auto view = [&](Value v, ArrayRef<int64_t> offs, ArrayRef<OpFoldResult> sizes, ArrayRef<int64_t> shape) {
    SmallVector<OpFoldResult> o, st;
    for (int64_t x : offs) o.push_back(e.b.getIndexAttr(x)), st.push_back(e.b.getIndexAttr(1));
    auto rt = memref::SubViewOp::inferRankReducedResultType(shape, cast<MemRefType>(v.getType()), o, sizes, st);
    return Value(memref::SubViewOp::create(e.b, e.loc, cast<MemRefType>(rt), v, o, sizes, st));
  };
  auto ix = [&](int64_t x) -> OpFoldResult { return e.b.getIndexAttr(x); };
  auto reserved = [&](ArrayRef<int64_t> shape, Type et, StringRef layout, int64_t bank = -1) {
    Value v = e.alloc(shape, et, "acc", layout);
    if (et.isInteger(64)) v.getDefiningOp()->setAttr("sa.accumulator", e.b.getUnitAttr());
    auto r = sahl::ReserveOp::create(e.b, e.loc, v, layout == "bcast");
    if (bank >= 0) r->setAttr("sa.prefer_bank", e.b.getI64IntegerAttr(bank));
    return v;
  };
  // a generic with a body of its own (build: the block's arguments -> the yielded values)
  auto generic = [&](ArrayRef<Value> ins, ArrayRef<Value> outs, ArrayRef<AffineMap> maps, int nloops, bool reduce,
                     function_ref<SmallVector<Value>(OpBuilder &, ValueRange)> build) {
    SmallVector<utils::IteratorType> its(nloops, utils::IteratorType::parallel);
    if (reduce) its.back() = utils::IteratorType::reduction;
    auto g = linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ins, outs, maps, its);
    SmallVector<Type> ts;
    SmallVector<Location> ls;
    for (Value v : llvm::concat<const Value>(ins, outs)) ts.push_back(cast<MemRefType>(v.getType()).getElementType());
    ls.assign(ts.size(), e.loc);
    OpBuilder::InsertionGuard gd(e.b);
    Block *blk = e.b.createBlock(&g.getRegion(), {}, ts, ls);
    e.b.setInsertionPointToEnd(blk);
    linalg::YieldOp::create(e.b, e.loc, build(e.b, blk->getArguments()));
    return g;
  };
  MLIRContext *cx = ctx;
  AffineExpr r0 = getAffineDimExpr(0, cx), r1 = getAffineDimExpr(1, cx);
  AffineMap id2 = AffineMap::get(2, 0, {r0, r1}, cx), row2 = AffineMap::get(2, 0, {r0}, cx),
            col2 = AffineMap::get(2, 0, {r1}, cx), id1 = AffineMap::getMultiDimIdentityMap(1, cx);
  // a matched generic's body over [D rows, n] (a 1-D piece of decode's, per row now):
  // ins with their maps; its mask on the position (a select) dropped when `unmask`, the
  // position's argument (input `posArg`) removed
  auto piece2 = [&](linalg::GenericOp g, ArrayRef<Value> ins, ArrayRef<AffineMap> inMaps, Value out, bool reduce,
                    int posArg) -> bool {
    SmallVector<AffineMap> maps(inMaps);
    maps.push_back(reduce ? row2 : id2);
    SmallVector<utils::IteratorType> its = {utils::IteratorType::parallel,
                                            reduce ? utils::IteratorType::reduction : utils::IteratorType::parallel};
    auto g1 = linalg::GenericOp::create(e.b, e.loc, TypeRange{}, ins, ValueRange{out}, maps, its);
    IRMapping map;
    g.getRegion().cloneInto(&g1.getRegion(), map);
    Block &blk = g1.getRegion().front();
    if (posArg >= 0) {
      BlockArgument pa = blk.getArgument(posArg);
      // what depends on the position or an index: dropped through the selects using it
      llvm::DenseSet<Value> masked;
      masked.insert(pa);
      blk.walk([&](Operation *o) {
        if (isa<linalg::IndexOp>(o)) masked.insert(o->getResult(0));
        else if (!isa<arith::SelectOp>(o) && llvm::any_of(o->getOperands(), [&](Value v) { return masked.contains(v); }))
          for (Value r : o->getResults()) masked.insert(r);
      });
      SmallVector<arith::SelectOp> sels;
      blk.walk([&](arith::SelectOp s) {
        if (masked.contains(s.getCondition())) sels.push_back(s);
      });
      for (arith::SelectOp s : sels) {
        s.replaceAllUsesWith(s.getTrueValue());
        s.erase();
      }
      for (bool again = true; again;) {
        SmallVector<Operation *> dead;
        for (Operation &o : blk.without_terminator())
          if (o.use_empty() && isPure(&o)) dead.push_back(&o);
        for (Operation *o : dead) o->erase();
        again = !dead.empty();
      }
      if (!pa.use_empty()) return false;
      blk.eraseArgument(posArg);
    }
    return llvm::none_of(blk.getOps<linalg::IndexOp>(), [](auto) { return true; });
  };

  // ---- the rows' q paths (as the untiled kernel): q into the staging matrix, s_q into row m of sqAll [M, Up]
  Value sqAll = reserved({M * Up}, f32, "packed");
  for (int64_t m = 0; m < M; ++m) {
    auto sc = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
    sc->setAttr("sa.fresh_params", e.b.getUnitAttr());
    OpBuilder::InsertionGuard guard(e.b);
    e.b.setInsertionPointToEnd(&sc.getBody().emplaceBlock());
    for (Operation *o : c.qpath[m]) e.b.clone(*o);
    const AttnLayerPlan &p = c.rows[m];
    auto qt = cast<MemRefType>(p.q.getType());
    SmallVector<ReassociationIndices> all = {llvm::to_vector(llvm::seq<int64_t>(0, qt.getRank()))};
    Value qf = memref::CollapseShapeOp::create(e.b, e.loc, p.q, all);
    Value q2 = memref::ExpandShapeOp::create(e.b, e.loc, MemRefType::get({1, hgk}, qt.getElementType()), qf,
                                             SmallVector<ReassociationIndices>{{0, 1}});
    sahl::StripOp::create(e.b, e.loc, q2, placedA({1, hgk}, sb + m * qRowWords))->setAttr("sa.packed", e.b.getUnitAttr());
    auto sqt = cast<MemRefType>(p.sq.getType());
    SmallVector<ReassociationIndices> a1 = {llvm::to_vector(llvm::seq<int64_t>(0, sqt.getRank()))};
    Value sqf = sqt.getRank() == 1 ? p.sq : Value(memref::CollapseShapeOp::create(e.b, e.loc, p.sq, a1));
    generic({sqf}, {e.sub(sqAll, {m * Up}, {U})}, {id1, id1}, 1, false,
            [](OpBuilder &, ValueRange a) { return SmallVector<Value>{a[0]}; });
  }
  // s_q per unit: the [M, Up] matrix transposed, word u = unit u's M rows, then each in
  // the broadcast layout (a row operand of the [D, Tb] operations)
  Value sqT = reserved({Up * M}, f32, "packed");
  sahl::TransposeOp::create(e.b, e.loc,
                            memref::ExpandShapeOp::create(e.b, e.loc, MemRefType::get({M, Up}, f32), sqAll,
                                                          SmallVector<ReassociationIndices>{{0, 1}}),
                            memref::ExpandShapeOp::create(e.b, e.loc, MemRefType::get({Up, M}, f32), sqT,
                                                          SmallVector<ReassociationIndices>{{0, 1}}));
  SmallVector<Value> sqU;
  for (int64_t u = 0; u < U; ++u) {
    Value w = e.alloc({M}, f32, "acc", "bcast");
    sahl::BcastOp::create(e.b, e.loc, e.sub(sqT, {u * M}, {M}), w);
    sqU.push_back(w);
  }
  // the rows' positions, a broadcast word each; the keys' indices of a block
  Value posB = reserved({M}, f32, "bcast");
  for (int64_t m = 0; m < M; ++m) sahl::ScalarF32Op::create(e.b, e.loc, c.rows[m].pos, view(posB, {m}, {ix(1)}, {}));
  Value kidx = reserved({tb}, f32, "packed");
  // the A tiles (as the untiled kernel)
  Value cols = placedA({hgk, d}, U * K);
  sahl::TransposeOp::create(e.b, e.loc, placedA({M, hgk}, sb), cols);
  auto aTile = [&](int64_t u) { return placedA({d, K}, u * K); };
  for (int64_t u = 0; u < U; ++u)
    sahl::TransposeOp::create(e.b, e.loc, placedA({K, d}, U * K + u * K), aTile(u));
  // the ones tile after V's tiles (the sums of p by the EX)
  Value vtiles = placedB({nc + 1, tb, d}, 1);
  sahl::SplatOp::create(e.b, e.loc, e.sub(vtiles, {nc, 0, 0}, {1, tb, d}), e.b.getF32FloatAttr(1.0f));
  // per unit (a head's G at a time, in the head's scope): the running maximum, p . V's
  // accumulator [M, K] and the sums [M]
  SmallVector<Value> mrun(U), accPV(U), accS(U);
  Value scr = reserved({M * tb}, accT, "packed");
  Value pblk = placedA({M, tb}, U * K), pcols = placedA({tb, M}, U * K + tb), pa = placedA({M, tb}, U * K + 2 * tb);
  // the block count (the untiled T loop's): ceil(T / Tb)
  Value tK = p0.tK;
  const int64_t lgTb = int64_t(llvm::Log2_64(uint64_t(tb)));
  if ((int64_t(1) << lgTb) != tb) return notExpanded(k, __LINE__);
  const int64_t Mp = int64_t(llvm::bit_ceil(uint64_t(std::max<int64_t>(maxDyn / d, 2))));
  Value tv = tK;
  int64_t sh = lgTb;
  if (lgTb + int64_t(llvm::Log2_64(uint64_t(Mp))) <= 15) {
    auto mul = arith::MulIOp::create(e.b, e.loc, tK, arith::ConstantIndexOp::create(e.b, e.loc, Mp - 1));
    mul->setAttr("sa.index", e.b.getUnitAttr());
    tv = mul;
    sh += int64_t(llvm::Log2_64(uint64_t(Mp)));
  }
  Value shv = arith::ShRUIOp::create(e.b, e.loc, tv, arith::ConstantIndexOp::create(e.b, e.loc, sh));
  auto cnt = arith::AddIOp::create(e.b, e.loc, shv, arith::ConstantIndexOp::create(e.b, e.loc, 1));
  cnt->setAttr("sa.index", e.b.getUnitAttr());
  const int64_t blocks = (maxDyn + tb - 1) / tb;
  Value scr2 = memref::ExpandShapeOp::create(e.b, e.loc, MemRefType::get({M, tb}, accT), scr,
                                             SmallVector<ReassociationIndices>{{0, 1}});
  // the scores of unit u's block (in the loop's body): EX, epilogue, mask -> s' [M, Tb]
  auto scores = [&](int64_t u, Value ktiles) -> Value {
    sahl::MmaOp::create(e.b, e.loc, aTile(u), ktiles, scr, false);
    Value S = e.alloc({M, tb}, f32, "acc", "packed");
    if (!piece2(p0.scoresEpi, {scr2, sqU[u]}, {id2, row2}, S, false, -1)) return Value();
    Value Sm = e.alloc({M, tb}, f32, "acc", "packed");
    generic({S, posB, kidx}, {Sm}, {id2, row2, col2, id2}, 2, false, [&](OpBuilder &b, ValueRange a) {
      Value dlt = arith::SubFOp::create(b, e.loc, a[1], a[2]);
      Value cap = arith::AddFOp::create(b, e.loc,
                                        arith::MulFOp::create(b, e.loc, dlt, arith::ConstantOp::create(b, e.loc, b.getF32FloatAttr(1e30f))),
                                        arith::ConstantOp::create(b, e.loc, b.getF32FloatAttr(5e29f)));
      return SmallVector<Value>{arith::MinimumFOp::create(b, e.loc, a[0], cap)};
    });
    return Sm;
  };
  auto keysOn = [&]() {                                // the next block's keys
    generic({kidx}, {kidx}, {id1, id1}, 1, false, [&](OpBuilder &b, ValueRange a) {
      return SmallVector<Value>{
          arith::AddFOp::create(b, e.loc, a[0], arith::ConstantOp::create(b, e.loc, b.getF32FloatAttr(float(tb))))};
    });
  };
  auto kBlock = [&](int64_t b, int64_t adv) {          // head b's block of K rows -> its tiles (SPAD_B bank 0)
    if (p0.kPacked) {
      // the packed K cache: the block's Tb / D groups are its tiles, loaded as they are
      // (docs/long_context_attention.md §6: no transpose)
      Value kv = cast<MemRefType>(p0.kCache.getType()).getRank() == 3     // (one KV head)
                     ? view(p0.kCache, {0, 0, 0}, {ix(tb / d), ix(K), ix(d)}, {tb / d, K, d})
                     : view(p0.kCache, {b, 0, 0, 0}, {ix(1), ix(tb / d), ix(K), ix(d)}, {tb / d, K, d});
      Value kt = placedB({tb / d, K, d}, 0);
      sahl::LoadOp::create(e.b, e.loc, kv, kt)->setAttr("sa.advance", e.b.getI64IntegerAttr(adv));
      return kt;
    }
    Value kv = cast<MemRefType>(p0.kCache.getType()).getRank() == 3
                   ? view(p0.kCache, {0, b, 0}, {ix(tb), ix(1), ix(K)}, {tb, K})
                   : view(p0.kCache, {0, 0}, {ix(tb), ix(K)}, {tb, K});
    Value raw = placedA({tb, K}, sb);
    auto l = sahl::LoadOp::create(e.b, e.loc, kv, raw);
    l->setAttr("sa.rows", e.b.getUnitAttr());
    l->setAttr("sa.advance", e.b.getI64IntegerAttr(adv));
    Value kt = placedB({tb / d, K, d}, 0);
    sahl::TransposeOp::create(e.b, e.loc, raw, kt);
    return kt;
  };
  for (int64_t b = 0; b < H; ++b) {
    auto hs = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
    OpBuilder::InsertionGuard hg(e.b);
    e.b.setInsertionPointToEnd(&hs.getBody().emplaceBlock());
    for (int64_t g = 0; g < G; ++g) {
      mrun[b * G + g] = reserved({M}, f32, "bcast");   // (each block's maximum combined in: sahl.accumulate)
      accPV[b * G + g] = reserved({M * K}, i32, "packed");
      accS[b * G + g] = reserved({M * d}, i32, "packed");   // (row r: its sum in every lane)
    }
    // ---- pass 1: the maximum of each row's scores
    sahl::IotaOp::create(e.b, e.loc, kidx);
    for (int64_t g = 0; g < G; ++g) {
      sahl::SplatOp::create(e.b, e.loc, mrun[b * G + g], e.b.getF32FloatAttr(-INFINITY));
      linalg::FillOp::create(e.b, e.loc, ValueRange{p0.maxInit}, ValueRange{mrun[b * G + g]});   // (the reduction's identity)
    }
    {
      // (LOOP_END takes two strides: the second unused)
      auto lp = sahl::LoopOp::create(e.b, e.loc, blocks, ArrayRef<int64_t>{tb * rowPitch, 0}, cnt);
      OpBuilder::InsertionGuard guard(e.b);
      e.b.setInsertionPointToEnd(&lp.getBody().emplaceBlock());
      Value kt = kBlock(b, 0);
      for (int64_t g = 0; g < G; ++g) {
        const int64_t u = b * G + g;
        auto sc = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
        OpBuilder::InsertionGuard g2(e.b);
        e.b.setInsertionPointToEnd(&sc.getBody().emplaceBlock());
        Value Sm = scores(u, kt);
        if (!Sm) return notExpanded(k, __LINE__);
        if (!piece2(p0.maxR, {Sm}, {id2}, mrun[u], true, 0)) return notExpanded(k, __LINE__);
        sc.getBody().front().back().setAttr("sahl.accumulate", e.b.getUnitAttr());
      }
      keysOn();
    }
    // ---- pass 2: p, its sums and p . V
    sahl::IotaOp::create(e.b, e.loc, kidx);
    for (int64_t g = 0; g < G; ++g) {
      sahl::SplatOp::create(e.b, e.loc, accPV[b * G + g], e.b.getF32FloatAttr(0.0f));
      sahl::SplatOp::create(e.b, e.loc, accS[b * G + g], e.b.getF32FloatAttr(0.0f));
    }
    {
      // (V's groups of head b: [nc, Tb, D] at the block's rows, one row of Tb D bytes a group)
      auto lp = sahl::LoopOp::create(e.b, e.loc, blocks, ArrayRef<int64_t>{tb * rowPitch, tb * d}, cnt);
      OpBuilder::InsertionGuard guard(e.b);
      e.b.setInsertionPointToEnd(&lp.getBody().emplaceBlock());
      Value kt = kBlock(b, 0);
      Value vv = vt.getRank() == 4 ? view(p0.vCache, {b, 0, 0, 0}, {ix(1), ix(nc), ix(tb), ix(d)}, {nc, tb, d})
                                   : view(p0.vCache, {0, 0, 0}, {ix(nc), ix(tb), ix(d)}, {nc, tb, d});
      Value vrows = memref::CollapseShapeOp::create(e.b, e.loc, vv, SmallVector<ReassociationIndices>{{0}, {1, 2}});
      auto lv = sahl::LoadOp::create(e.b, e.loc, vrows,
                                     memref::CollapseShapeOp::create(e.b, e.loc, e.sub(vtiles, {0, 0, 0}, {nc, tb, d}),
                                                                     SmallVector<ReassociationIndices>{{0}, {1, 2}}));
      lv->setAttr("sa.advance", e.b.getI64IntegerAttr(1));
      for (int64_t g = 0; g < G; ++g) {
        const int64_t u = b * G + g;
        {
          auto sc = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
          OpBuilder::InsertionGuard g2(e.b);
          e.b.setInsertionPointToEnd(&sc.getBody().emplaceBlock());
          Value Sm = scores(u, kt);
          if (!Sm) return notExpanded(k, __LINE__);
          if (!piece2(p0.probs, {Sm, mrun[u]}, {id2, row2}, pblk, false, 0)) return notExpanded(k, __LINE__);
        }
        sahl::TransposeOp::create(e.b, e.loc, pblk, pcols);
        sahl::TransposeOp::create(e.b, e.loc, pcols, pa);
        sahl::MmaOp::create(e.b, e.loc, pa, e.sub(vtiles, {0, 0, 0}, {nc, tb, d}), accPV[u], true);
        sahl::MmaOp::create(e.b, e.loc, pa, e.sub(vtiles, {nc, 0, 0}, {1, tb, d}), accS[u], true);
      }
      keysOn();
    }
    // ---- per unit: p . V's epilogue by the sums, the rows' outputs stored
    for (int64_t g = 0; g < G; ++g) {
      const int64_t u = b * G + g;
      auto sc = sahl::ScopeOp::create(e.b, e.loc, /*keep=*/true, IntegerAttr());
      OpBuilder::InsertionGuard g2(e.b);
      e.b.setInsertionPointToEnd(&sc.getBody().emplaceBlock());
      // (each row's word, every lane its sum: reduced by a max, read as fp32)
      Value sumF = e.alloc({M}, f32, "acc", "bcast");
      linalg::FillOp::create(e.b, e.loc, ValueRange{arith::ConstantOp::create(e.b, e.loc, e.b.getF32FloatAttr(-INFINITY))},
                             ValueRange{sumF});
      Value accS2 = memref::ExpandShapeOp::create(e.b, e.loc, MemRefType::get({M, d}, i32), accS[u],
                                                  SmallVector<ReassociationIndices>{{0, 1}});
      generic({accS2}, {sumF}, {id2, row2}, 2, true, [&](OpBuilder &bb, ValueRange a) {
        return SmallVector<Value>{arith::MaximumFOp::create(bb, e.loc, arith::SIToFPOp::create(bb, e.loc, f32, a[0]), a[1])};
      });
      Value outT = e.alloc({M, K}, f32, "acc", "packed");
      Value acc2 = memref::ExpandShapeOp::create(e.b, e.loc, MemRefType::get({M, K}, i32), accPV[u],
                                                 SmallVector<ReassociationIndices>{{0, 1}});
      if (!piece2(p0.pvEpi, {acc2, sumF}, {id2, row2}, outT, false, -1)) return notExpanded(k, __LINE__);
      for (int64_t m = 0; m < M; ++m) {
        Value dst = c.outDdr[m];
        auto dt = cast<MemRefType>(dst.getType());
        if (dt.getNumElements() != hgk) return notExpanded(k, __LINE__);
        Value flat = memref::CollapseShapeOp::create(
            e.b, e.loc, dst, SmallVector<ReassociationIndices>{llvm::to_vector(llvm::seq<int64_t>(0, dt.getRank()))});
        sahl::StoreOp::create(e.b, e.loc, view(outT, {m, 0}, {ix(1), ix(K)}, {K}), view(flat, {u * K}, {ix(K)}, {K}));
      }
    }
  }
  eraseKernel(k);
  return true;
}

// A prefill chunk's MoE pairs (docs/moe_prefill_design.md G3: each pair's FFN
// and down over 2 rows, its y stored into the records): each pair's operations,
// up to its store, in a scope of their own (its local memory released after
// it). Operations another pair also uses (constants, views, the ids' reads)
// stay outside. False (nothing changed) if the pairs do not split so.
// The pairs across each other (docs/moe_prefill_design.md G4, K2's order for
// experts): pair p's operations in three parts, its gate / up chunks G_p (up to
// the tail's marker, after the FFN kernel), its tail T_p (the amax and the int8 h, up to the down's
// marker) and its down D_p (the GEMVs, the epilogue, the record's store).
// Position p's scope holds G_p, D_{p-1}, T_p: a pair's down follows the next
// pair's weight stream. The last pair's down follows in a scope of its own.
// Entered at position S (sahw.entry), D_{S-1} runs on whatever its inputs hold:
// it writes only record S - 1, of rows below 2 S, which nothing reads, and it
// loads its own PARAMs (the entry's caches). What links D_p to T_p, a scope
// apart: the buffers defined before the pairs (the row scales, h_q), reserved
// once before the first pair; a pair's own buffer, the same one every other
// pair; a view used by both, placed before the first pair. Anything else: not
// interleaved (false, nothing changed). On the current hardware (an in-order
// front end, a scoreboard by bank) the order gains little; with H2's dispatch
// it reaches the weight stream's bound (design §15).
// SA_MOE_INTERLEAVE=0 keeps one scope a pair, =2 a pair's parts in one scope.

// (whether o is one of the pairs' own operations)
static bool partOf0(Operation *o, ArrayRef<std::pair<SmallVector<Operation *>, Operation *>> plan) {
  for (auto &pl : plan)
    if (llvm::is_contained(pl.first, o)) return true;
  return false;
}

static bool interleavePairs(func::FuncOp f,
                            ArrayRef<std::pair<SmallVector<Operation *>, Operation *>> plan) {
  const char *mode = getenv("SA_MOE_INTERLEAVE");
  if (mode && std::string(mode) == "0") return false;
  const bool ownOrder = mode && std::string(mode) == "2";   // (debugging: G_p T_p D_p, the parts' own order)
  const bool stats = getenv("SA_EXPAND_STATS");
  Block &blk = f.getBody().front();
  // (cross: the pair's own buffers used in both scopes; crossRes their reserves)
  struct Parts { SmallVector<Operation *> g, t, d, hoisted, cross, crossRes; };
  std::vector<Parts> parts;
  auto why = [&](const char *m) {
    if (stats) llvm::errs() << "sa-expand: pairs not interleaved: " << m << "\n";
    return false;
  };
  auto isView = [](Operation *o) {
    return isa<memref::SubViewOp, memref::CollapseShapeOp, memref::ExpandShapeOp, memref::CastOp>(o);
  };
  auto root = [&](Value v) {
    while (Operation *d = v.getDefiningOp()) {
      if (!isView(d)) break;
      v = d->getOperand(0);
    }
    return v;
  };
  for (auto &pl : plan) {
    ArrayRef<Operation *> mv = pl.first;
    int64_t dAt = -1, tAt = -1;
    for (int64_t i = 0; i < int64_t(mv.size()); ++i) {
      if (mv[i]->hasAttr("sa.moe.down_start")) dAt = i;
      if (mv[i]->hasAttr("sa.moe.tail_start")) tAt = i;
    }
    if (dAt < 0 || tAt < 0 || tAt > dAt) return why("no tail or down marker");
    Parts pp;
    llvm::DenseMap<Operation *, int> partOf;
    for (int64_t i = 0; i < int64_t(mv.size()); ++i)
      if (i != dAt) partOf[mv[i]] = i < tAt ? 0 : i < dAt ? 1 : 2;
    // (an allocation, a view or a constant whose users are all in one later part:
    // in that part, e.g. the down's accumulator allocated before its marker)
    for (int64_t i = int64_t(mv.size()) - 1; i >= 0; --i) {
      Operation *o = mv[i];
      if (i == dAt || !(isa<memref::AllocOp, arith::ConstantOp>(o) || isView(o))) continue;
      int users = -1;
      bool one = true;
      for (Value r : o->getResults())
        for (Operation *u : r.getUsers()) {
          Operation *t = blk.findAncestorOpInBlock(*u);
          int q = t && partOf.count(t) ? partOf[t] : -2;
          if (users == -1) users = q;
          else if (users != q) one = false;
        }
      if (one && users > partOf[o]) partOf[o] = users;
    }
    // what two parts in different scopes use: a pure view or constant of what is
    // defined outside the pair goes before the first pair. G_p and T_p are in
    // position p's scope, D_p in the next one (SA_MOE_INTERLEAVE=2: all in one)
    auto scopeOf = [&](int q) { return ownOrder ? 0 : q == 2 ? 1 : 0; };
    // the pair's own buffers used in both scopes: pair p's those of pair p - 2
    // (two copies, reserved before the first pair for the dispatch)
    llvm::DenseMap<Operation *, unsigned> groups;
    for (Operation *o : mv)
      if (o != mv[dAt])
        o->walk([&](Operation *x) {
          for (Value w : x->getOperands())
            if (auto a = root(w).getDefiningOp<memref::AllocOp>(); a && partOf.count(a))
              groups[a] |= 1u << scopeOf(partOf[o]);
        });
    llvm::DenseSet<Operation *> crossers;
    for (Operation *o : mv)
      if (isa<memref::AllocOp>(o) && groups.lookup(o) == 3u) {
        crossers.insert(o);
        pp.cross.push_back(o);
      }
    llvm::DenseSet<Operation *> moved;
    for (Operation *o : mv) {
      if (o == mv[dAt] || crossers.contains(o)) continue;
      if (auto rs = dyn_cast<sahl::ReserveOp>(o); rs && crossers.contains(rs.getBuffer().getDefiningOp())) {
        pp.crossRes.push_back(o);
        moved.insert(o);
        continue;
      }
      bool cross = false;
      for (Value r : o->getResults())
        for (Operation *u : r.getUsers()) {
          Operation *t = blk.findAncestorOpInBlock(*u);
          if (t && partOf.count(t) && scopeOf(partOf[t]) != scopeOf(partOf[o])) cross = true;
        }
      if (!cross) continue;
      if (!isView(o) && !isa<arith::ConstantOp>(o)) {
        if (stats) llvm::errs() << "sa-expand: used by two parts: " << *o << "\n";
        return why("a local buffer or value used by two parts of a pair");
      }
      for (Value v : o->getOperands())
        if (Operation *d = v.getDefiningOp(); d && partOf.count(blk.findAncestorOpInBlock(*d)) &&
                                              !moved.contains(blk.findAncestorOpInBlock(*d)) && !crossers.contains(d)) {
          if (stats) llvm::errs() << "sa-expand: used by two parts: " << *o << "\n";
          return why("a view of a pair's own buffer used by two parts");
        }
      moved.insert(o);
      pp.hoisted.push_back(o);
    }
    for (int64_t i = 0; i < int64_t(mv.size()); ++i)
      if (i != dAt && !moved.contains(mv[i]) && !crossers.contains(mv[i])) {
        int q = partOf[mv[i]];
        (q == 0 ? pp.g : q == 1 ? pp.t : pp.d).push_back(mv[i]);
      }
    if (pp.g.empty() || pp.t.empty() || pp.d.empty()) return why("an empty part");
    parts.push_back(std::move(pp));
  }
  // the buffers defined before the pairs that D reads (T's results: the row
  // scales, h_q): reserved once, before the first pair, for the dispatch (T_{p+1}
  // writes them after D_p, in the same scope); their reserves in the pairs dropped
  auto shared = [&](Value v) -> memref::AllocOp {
    auto a = v.getDefiningOp<memref::AllocOp>();
    return a && a->getBlock() == &blk && a->hasAttr("sa.mem") && !partOf0(a, plan) ? a : memref::AllocOp();
  };
  llvm::DenseSet<Value> usedLate;                   // (by D)
  for (auto &pp : parts)
    for (auto *v : {&pp.g, &pp.t, &pp.d})
      for (Operation *o : *v)
        o->walk([&](Operation *x) {
          for (Value w : x->getOperands())
            if (Value r = root(w); shared(r) && (v == &pp.d || ownOrder)) usedLate.insert(r);
        });
  SmallVector<memref::AllocOp> bufs;                // (in the order they are defined)
  for (Value v : usedLate) bufs.push_back(shared(v));
  llvm::sort(bufs, [](memref::AllocOp x, memref::AllocOp y) { return x->isBeforeInBlock(y); });
  // (one of those kept as the model of the new one)
  llvm::DenseMap<Value, Operation *> model;
  SmallVector<Operation *> dropReserve;
  for (auto &pp : parts)
    for (auto *v : {&pp.g, &pp.t, &pp.d})
      llvm::erase_if(*v, [&](Operation *o) {
        auto rs = dyn_cast<sahl::ReserveOp>(o);
        if (!rs || !usedLate.contains(rs.getBuffer())) return false;
        model.try_emplace(rs.getBuffer(), o);
        dropReserve.push_back(o);
        return true;
      });
  // (nothing fails from here; where the scopes go, before anything is erased; a
  // placeholder before the first pair: what goes there, in order, before it)
  Operation *at = plan.back().first.back()->getNextNode();
  for (auto &pl : plan)
    for (Operation *o : pl.first)
      if (o->hasAttr("sa.moe.down_start") && o == at) at = at->getNextNode();
  OpBuilder ab0(plan.front().first.front());
  Operation *anchor = arith::ConstantIndexOp::create(ab0, f.getLoc(), 0);
  // (a pair's buffers across the scopes: one of the same kind from the pool of
  // its parity, or placed before the first pair and added to it)
  SmallVector<Operation *> pool[2];
  for (size_t p = 0; p < parts.size(); ++p) {
    SmallVector<Operation *> &pl = pool[p & 1];
    SmallVector<bool> taken(pl.size(), false);
    for (Operation *c : parts[p].cross) {
      SmallVector<Operation *> res;
      for (Operation *r : parts[p].crossRes)
        if (cast<sahl::ReserveOp>(r).getBuffer().getDefiningOp() == c) res.push_back(r);
      size_t j = 0;
      while (j < pl.size() && (taken[j] || pl[j]->getResult(0).getType() != c->getResult(0).getType() ||
                               pl[j]->getAttrs() != c->getAttrs()))
        ++j;
      if (j < pl.size()) {
        taken[j] = true;
        for (Operation *r : res) r->erase();
        c->replaceAllUsesWith(pl[j]);
        c->erase();
        continue;
      }
      c->moveBefore(anchor);
      for (Operation *r : res) r->moveBefore(anchor);
      pl.push_back(c);
      taken.push_back(true);
    }
  }
  for (auto &pp : parts)
    for (Operation *o : pp.hoisted) o->moveBefore(anchor);
  OpBuilder rb(anchor);
  for (memref::AllocOp a : bufs) {
    // h_q (int8, D's x) in SPAD_A bank 1: G_{p+1}'s x, in bank 0, then loads
    // without waiting on T_p's writes to it (the scoreboard tracks a bank)
    auto m = a->getAttrOfType<StringAttr>("sa.mem");
    if (m && m.getValue() == "spad_a" && cast<MemRefType>(a.getType()).getElementType().isInteger(8))
      a->setAttr("sa.spad_high", UnitAttr::get(f.getContext()));
    if (Operation *m = model.lookup(a.getResult())) {
      rb.clone(*m);
      continue;
    }
    auto l = a->getAttrOfType<StringAttr>("sa.layout");
    sahl::ReserveOp::create(rb, a.getLoc(), a.getResult(), l && l.getValue() == "bcast");
  }
  for (Operation *o : dropReserve) o->erase();
  anchor->erase();
  OpBuilder b(at);
  auto scope = [&](std::optional<int64_t> index) {
    auto sc = sahl::ScopeOp::create(b, f.getLoc(), /*keep=*/true, IntegerAttr());
    if (index) sc->setAttr("sa.moe.pair", b.getI64IntegerAttr(*index));
    return &sc.getBody().emplaceBlock();
  };
  auto into = [](Block *sb, ArrayRef<Operation *> v) {
    for (Operation *o : v) o->moveBefore(sb, sb->end());
  };
  const int64_t n = int64_t(parts.size());
  if (ownOrder) {
    for (int64_t p = 0; p < n; ++p) {
      Block *sb = scope(p);
      into(sb, parts[p].g), into(sb, parts[p].t), into(sb, parts[p].d);
    }
  } else {
    // position p: G_p, D_{p-1}, T_p (K2's order for the experts): D_{p-1} after
    // G_p's weight stream, T_p after it
    for (int64_t p = 0; p < n; ++p) {
      Block *sb = scope(p);
      into(sb, parts[p].g);
      if (p) into(sb, parts[p - 1].d);
      into(sb, parts[p].t);
    }
    into(scope(std::nullopt), parts[n - 1].d);
  }
  if (stats) llvm::errs() << "sa-expand: " << n << " pairs interleaved\n";
  return true;
}

static bool scopePairs(func::FuncOp f) {
  Block &blk = f.getBody().front();
  // each store of a pair's y right after the last operation using y (the
  // records' slices, stored at the end by the split insert chain: nothing in
  // the dispatch reads them)
  for (auto st : llvm::to_vector(blk.getOps<sahl::StoreOp>())) {
    auto a = st.getSrc().getDefiningOp<memref::AllocOp>();
    auto dv = st.getDst().getDefiningOp<memref::SubViewOp>();
    if (!a || !dv || !dv->hasOneUse() || !ddrRoot(dv.getSource()) || dv.getSource().getDefiningOp<memref::SubViewOp>())
      continue;
    Operation *last = a;
    for (Operation *u : a->getUsers()) {
      Operation *t = blk.findAncestorOpInBlock(*u);
      if (t && t != st.getOperation() && last->isBeforeInBlock(t)) last = t;
    }
    if (!last->isBeforeInBlock(st) || last->getNextNode() == dv.getOperation()) continue;
    if (Operation *src = dv.getSource().getDefiningOp(); src && !src->isBeforeInBlock(last)) continue;
    dv->moveAfter(last);
    st->moveAfter(dv);
  }
  // (the pairs: from each marker, placed before a pair's FFN kernel, to the next)
  SmallVector<SmallVector<Operation *>> segs;
  SmallVector<Operation *> marks;
  for (Operation &o : blk) {
    if (o.hasTrait<OpTrait::IsTerminator>()) break;
    if (o.hasAttr("sa.moe.pair_start")) {
      marks.push_back(&o);
      segs.emplace_back();
      continue;
    }
    if (!segs.empty()) segs.back().push_back(&o);
  }
  auto done = [&](bool r) {
    for (Operation *m : marks) m->erase();
    f.walk([](Operation *o) {
      if (o->hasAttr("sa.moe.down_start") || o->hasAttr("sa.moe.tail_start")) o->erase();
    });
    return r;
  };
  if (segs.size() < 2) return done(false);
  SmallVector<std::pair<SmallVector<Operation *>, Operation *>> plan;
  SmallVector<Operation *> outside;              // (kept outside the scopes: hoisted before the first pair)
  for (auto &seg : segs) {
    llvm::DenseSet<Operation *> in(seg.begin(), seg.end());
    // operations used outside the segment stay outside (and so what they use)
    llvm::DenseSet<Operation *> out;
    for (Operation *o : llvm::reverse(seg)) {
      bool keepOut = false;
      for (Value r : o->getResults())
        for (Operation *u : r.getUsers()) {
          Operation *t = blk.findAncestorOpInBlock(*u);
          if (!t || !in.contains(t) || out.contains(t)) keepOut = true;
        }
      if (keepOut) out.insert(o);
    }
    SmallVector<Operation *> mv;
    for (Operation *o : seg)
      if (!out.contains(o)) mv.push_back(o);
    // (what stays outside reads nothing that moves)
    llvm::DenseSet<Operation *> mvs(mv.begin(), mv.end());
    for (Operation *o : out)
      for (Value v : o->getOperands())
        if (Operation *d = v.getDefiningOp(); d && mvs.contains(blk.findAncestorOpInBlock(*d))) {
          if (getenv("SA_EXPAND_STATS")) llvm::errs() << "sa-expand: pairs not scoped: " << *o << "\n";
          return done(false);
        }
    if (llvm::none_of(mv, [](Operation *o) { return isa<memref::AllocOp>(o); })) return done(false);
    for (Operation *o : seg)
      if (out.contains(o)) outside.push_back(o);
    plan.push_back({mv, seg.back()});
  }
  if (plan.size() < 2) return done(false);
  // what another pair reads, before the first pair: a pair's commands then depend
  // only on its own and on those before the first (the computed entry, sahw.entry)
  Operation *anchor = plan.front().first.front();   // (pair 0's first operation)
  for (Operation *o : outside)
    if (anchor->isBeforeInBlock(o)) o->moveBefore(anchor);
  if (interleavePairs(f, plan)) return done(true);
  int64_t index = 0;
  for (auto &pl : plan) {
    SmallVector<Operation *> &mv = pl.first;
    OpBuilder b(mv.back()->getNextNode());
    auto sc = sahl::ScopeOp::create(b, f.getLoc(), /*keep=*/true, IntegerAttr());
    sc->setAttr("sa.moe.pair", b.getI64IntegerAttr(index++));
    Block *sb = &sc.getBody().emplaceBlock();
    for (Operation *o : mv) o->moveBefore(sb, sb->end());
  }
  return done(true);
}

struct SahlExpandKernelsPass : public PassWrapper<SahlExpandKernelsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SahlExpandKernelsPass)
  SahlExpandKernelsPass() = default;
  explicit SahlExpandKernelsPass(const TargetConfig &c) : cfg(c), fromOptions(false) {}
  SahlExpandKernelsPass(const SahlExpandKernelsPass &o) : PassWrapper(o), cfg(o.cfg), fromOptions(o.fromOptions) {}
  StringRef getArgument() const override { return "iree-sahl-expand-kernels"; }
  StringRef getDescription() const override {
    return "Writes the micro-kernels' schedules out in sahl (strips, EX, banks, prefetch, scopes)";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<sahl::SahlDialect, memref::MemRefDialect, linalg::LinalgDialect>();
  }

  void runOnOperation() override {
    if (fromOptions) {
      cfg.d = optD;
      cfg.spadBytes = optSpadKB * 1024;
      cfg.accBytes = optAccKB * 1024;
      cfg.gemvPorts = optGemvPorts;
      cfg.gemvMr = optGemvMr;
      cfg.gemvRpitch = optGemvRpitch;
      cfg.maxDynamic = optMaxDynamic;
      cfg.attnBlock = optAttnBlock;
    }
    func::FuncOp f = getOperation();
    SmallVector<sahl::KernelOp> ks(f.getBody().front().getOps<sahl::KernelOp>());
    // a fused MoE layer (its downs as gemv_acc kernels, more than one FFN): each
    // expert's FFN in a scope of its own (its local memory released after it)
    // (a prefill chunk's MoE pairs: their downs over rows of h_q, x [M, K]; each
    // pair in a scope after the expansion, scopePairs; the decode schedule not)
    const bool moePairs = llvm::any_of(ks, [](sahl::KernelOp k) {
      if (k.getKind() != "gemv_acc") return false;
      bool rows = false;
      for (Operation &o : k.getBody().front())
        if (auto g = dyn_cast<linalg::GenericOp>(&o); g && o.hasAttr("sahl.anchor"))
          rows = cast<MemRefType>(g.getDpsInputs()[0].getType()).getRank() == 2;
      return rows;
    });
    const bool moeLayer = !moePairs && llvm::count_if(ks, [](sahl::KernelOp k) { return k.getKind() == "ffn"; }) > 1 &&
                          llvm::any_of(ks, [](sahl::KernelOp k) { return k.getKind() == "gemv_acc"; });
    int64_t ffnIdx = 0;
    SmallVector<Value> downAcc;                    // (expert j's down accumulator)
    if (moeLayer) doubleBufferHq(f, cfg.d);
    ::sa::Layout lay(uint32_t(cfg.d), uint32_t(cfg.spadBytes), uint32_t(cfg.accBytes));
    for (sahl::KernelOp k : ks) {
      if (k.getKind() == "contraction") {
        for (Operation &o : k.getBody().front()) {
          auto c = dyn_cast<linalg::LinalgOp>(&o);
          if (!c || !o.hasAttr("sahl.anchor")) continue;
          KernelMatcher km(cfg);
          if (km.matchContraction(c)) expandContraction(k, km.contracts[c.getOperation()], km, lay, cfg.d, cfg.attnBlock, cfg.maxDynamic, cfg.gemvPorts);
          else notExpanded(k, __LINE__);
          break;
        }
        continue;
      }
      if (k.getKind() == "attention") {
        for (Operation &o : k.getBody().front()) {
          auto bm = dyn_cast<linalg::BatchMatmulOp>(&o);
          if (!bm || !o.hasAttr("sahl.anchor")) continue;
          KernelMatcher km(cfg);
          if (km.matchAttention(bm)) expandAttention(k, km.attns[bm.getOperation()], lay, cfg.d, cfg.maxDynamic);
          break;
        }
        continue;
      }
      if (k.getKind() == "attn_layer") {
        for (Operation &o : k.getBody().front()) {
          auto bm = dyn_cast<linalg::LinalgOp>(&o);
          if (!bm || !o.hasAttr("sahl.anchor")) continue;
          KernelMatcher km(cfg);
          if (!km.matchAttnLayer(bm) ||
              !expandAttnLayer(k, km.attnLayers[bm.getOperation()], lay, cfg.d, cfg.attnBlock, cfg.maxDynamic,
                               /*interleave=*/cfg.tileShrink == 0, cfg.gemvMr, cfg.gemvRpitch != 0))
            notExpanded(k, __LINE__);
          break;
        }
        continue;
      }
      if (k.getKind() == "attn_chunk") {
        KernelMatcher km(cfg);
        Block &kb = k.getBody().front();
        Operation *a = nullptr;
        for (Operation &o : kb)
          if (o.hasAttr("sahl.anchor")) a = &o;
        if (!a || !km.matchAttnChunk(kb) || !km.attnChunks.count(a) ||
            !expandAttnChunkBlocked(k, km.attnChunks[a], lay, cfg.d, cfg.chunkBlock, cfg.maxDynamic))
          notExpanded(k, __LINE__);
        continue;
      }
      if (k.getKind() == "gemv_acc") {
        if (moePairs)                            // (a pair's down: scopePairs interleaves from here)
          OpBuilder(k).create<arith::ConstantIndexOp>(k.getLoc(), 0)->setAttr("sa.moe.down_start",
                                                                              UnitAttr::get(f.getContext()));
        for (Operation &o : k.getBody().front()) {
          auto g = dyn_cast<linalg::GenericOp>(&o);
          if (!g || !o.hasAttr("sahl.anchor")) continue;
          KernelMatcher km(cfg);
          Operation *mark = OpBuilder(k).create<arith::ConstantIndexOp>(k.getLoc(), 0).getOperation();
          Operation *next = k->getNextNode();
          if (!km.matchGemvAcc(g)) {
            mark->erase();
            notExpanded(k, __LINE__);
            break;
          }
          Value acc = km.gemvAccs[g.getOperation()].acc;
          if (!expandGemvAcc(k, km.gemvAccs[g.getOperation()], cfg.d, cfg.gemvMr, cfg.gemvRpitch != 0)) {
            notExpanded(k, __LINE__);
          } else if (moeLayer) {                 // (expert j's down: its GEMVs tagged for the schedule)
            for (Operation *o = mark->getNextNode(); o && o != next; o = o->getNextNode())
              if (isa<sahl::GemvOp>(o)) tagMoe(o, "D", int64_t(downAcc.size()));
            downAcc.push_back(acc);
          }
          mark->erase();
          break;
        }
        continue;
      }
      if (k.getKind() == "ffn") {
        if (moePairs) {
          OpBuilder(k).create<arith::ConstantIndexOp>(k.getLoc(), 0)->setAttr("sa.moe.pair_start",
                                                                              UnitAttr::get(f.getContext()));
          // (after the kernel: its chunks end, its tail (the amax, the int8 h) follows)
          OpBuilder ab(k->getBlock(), std::next(k->getIterator()));
          ab.create<arith::ConstantIndexOp>(k.getLoc(), 0)->setAttr("sa.moe.tail_start", UnitAttr::get(f.getContext()));
        }
        for (Operation &o : k.getBody().front()) {
          auto g = dyn_cast<linalg::GenericOp>(&o);
          if (!g || !o.hasAttr("sahl.anchor")) continue;
          KernelMatcher km(cfg);
          if (!km.matchFfn(g)) {
            notExpanded(k, __LINE__);
          } else {
            FfnPlan &fp = km.ffns[g.getOperation()];
            Operation *last = nullptr, *chunksEnd = nullptr;
            // (a marker before the kernel: the operation before it may be an allocation the expansion erases)
            Operation *mark = moeLayer ? OpBuilder(k).create<arith::ConstantIndexOp>(k.getLoc(), 0).getOperation() : nullptr;
            if (!(fp.rows ? expandFfnFewRows(k, fp, lay, cfg.d, cfg.gemvPorts, cfg.gemvMr, cfg.gemvRpitch)
                          : expandFfn(k, fp, lay, cfg.d, cfg.gemvPorts, nullptr, nullptr, moeLayer ? &last : nullptr,
                                      moeLayer ? &chunksEnd : nullptr, moeLayer))) {
              notExpanded(k, __LINE__);
            } else if (moeLayer && last) {
              // expert j's FFN in two scopes, its chunks (G) and the tail (the amax and the
              // int8 h_q), each released after it, tagged for the schedule
              const int64_t j = ffnIdx++;
              Operation *first = mark->getNextNode();
              mark->erase();
              mark = nullptr;
              Builder tb(f.getContext());
              auto tags = [&](StringRef part) {
                return SmallVector<NamedAttribute>{tb.getNamedAttr("sa.moe.part", tb.getStringAttr(part)),
                                                   tb.getNamedAttr("sa.moe.expert", tb.getI64IntegerAttr(j))};
              };
              // (every top-level operation of the expansion: the schedule interleaves them
              // with the other experts' at this granularity; the chunks' and the pieces'
              // temps are released by their own scopes)
              bool inTail = false;
              for (Operation *o = first;; o = o->getNextNode()) {
                for (const NamedAttribute &t : tags(inTail ? "tail" : "G")) o->setAttr(t.getName(), t.getValue());
                if (o == chunksEnd) inTail = true;
                if (o == last) break;
              }
            }
            if (mark) mark->erase();
          }
          break;
        }
        continue;
      }
      if (k.getKind() != "linear") continue;
      for (Operation &o : k.getBody().front()) {
        auto g = dyn_cast<linalg::GenericOp>(&o);
        if (!g || !o.hasAttr("sahl.anchor")) continue;
        KernelMatcher km(cfg);
        if (!km.matchLinear(g)) break;
        LinearPlan p = km.linears[g.getOperation()];
        if (p.rows && p.rows % cfg.d) {
          if (!expandLinearFewRows(k, p, lay, cfg.d, cfg.gemvPorts, cfg.gemvMr, cfg.gemvRpitch)) notExpanded(k, __LINE__);
        } else if (p.rows) {
          expandLinearRows(k, p, lay, cfg.d);
        } else {
          expandLinear(k, p, lay, cfg.d, cfg.gemvPorts);
        }
        break;
      }
    }
    if (moeLayer && !downAcc.empty()) {
      // expert j's term: the top-level generics reading its down accumulator
      for (auto [j, acc] : llvm::enumerate(downAcc)) {
        SmallVector<Value> vs = {acc};
        for (size_t i = 0; i < vs.size(); ++i)
          for (Operation *u : vs[i].getUsers()) {
            if (isa<memref::SubViewOp, memref::CollapseShapeOp, memref::ExpandShapeOp, memref::CastOp>(u)) {
              vs.push_back(u->getResult(0));
              continue;
            }
            Operation *t = f.getBody().front().findAncestorOpInBlock(*u);
            if (t && isa<linalg::GenericOp>(t)) tagMoe(t, "T", int64_t(j));
          }
      }
      chunkMoeTerms(f, downAcc, cfg.d);
      // an odd expert's own int8 buffers (its x) in SPAD_A bank 1: expert j's x in the
      // bank expert j - 1's h_q is not written in (the scoreboard tracks a bank)
      for (auto a : f.getBody().front().getOps<memref::AllocOp>())
        if (auto e = a->getAttrOfType<IntegerAttr>("sa.moe.expert"); e && (e.getInt() & 1) &&
            cast<MemRefType>(a.getType()).getElementType().isInteger(8))
          a->setAttr("sa.spad_high", UnitAttr::get(f.getContext()));
      scheduleMoeLayer(f, int64_t(downAcc.size()));
    }
    if (moePairs) scopePairs(f);
    bcastScalarViews(f, cfg.d);
    // (a fused MoE layer: each element-wise operation's temps released after it,
    // the k experts' terms one at a time)
    if (moeLayer)
      for (Operation &o : f.getBody().front())
        if (isa<linalg::GenericOp>(o)) o.setAttr("sa.release_temps", UnitAttr::get(f.getContext()));
    // SA_EXPAND_STATS: the kernels left to the old lowering (to drop it once none remain)
    if (getenv("SA_EXPAND_STATS"))
      f.walk([&](sahl::KernelOp k) {
        auto why = k->getAttrOfType<StringAttr>("sa.unexpanded");
        llvm::errs() << "sa-expand: unexpanded " << k.getKind() << " kernel in " << f.getName()
                     << (why ? " (" + why.getValue().str() + ")" : std::string()) << "\n";
      });
  }

  TargetConfig cfg;
  bool fromOptions = true;
  Option<int64_t> optD{*this, "d", llvm::cl::desc("array size D"), llvm::cl::init(8)};
  Option<int64_t> optSpadKB{*this, "spad-kb", llvm::cl::desc("SPAD size (KB, two banks)"), llvm::cl::init(128)};
  Option<int64_t> optAccKB{*this, "acc-kb", llvm::cl::desc("ACC size (KB, two banks)"), llvm::cl::init(256)};
  Option<int64_t> optGemvPorts{*this, "gemv-ports", llvm::cl::desc("read ports of the GEMV unit (0: none)"),
                               llvm::cl::init(0)};
  Option<int64_t> optGemvMr{*this, "gemv-mr", llvm::cl::desc("rows of x per GEMV command (GEMV_MR)"),
                            llvm::cl::init(1)};
  Option<int64_t> optGemvRpitch{*this, "gemv-rpitch", llvm::cl::desc("the GEMV unit takes a row pitch (CAPS bit 29)"),
                                llvm::cl::init(0)};
  Option<int64_t> optMaxDynamic{*this, "max-dynamic", llvm::cl::desc("upper bound of a dynamic dimension"),
                                llvm::cl::init(256)};
  Option<int64_t> optAttnBlock{*this, "attn-block", llvm::cl::desc("rows of T per block of the tiled q . K^T (0: 128)"),
                               llvm::cl::init(0)};
};

}  // namespace

std::unique_ptr<Pass> createSahlExpandKernelsPass(const TargetConfig &config) {
  return std::make_unique<SahlExpandKernelsPass>(config);
}
void registerSahlExpandKernelsPass() { PassRegistration<SahlExpandKernelsPass>(); }

}  // namespace mlir::iree_compiler::sa
