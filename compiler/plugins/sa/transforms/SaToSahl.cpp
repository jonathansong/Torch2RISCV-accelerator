// sa-to-sahl (docs/iree_compiler_plan.md §8.4 step 5, C5.1): after
// bufferization a dispatch is linalg on memrefs that reads and writes binding
// subspans (DDR) directly. This pass makes the traffic explicit: every DDR
// operand of a linalg op is replaced by a local buffer (memref.alloc) with a
// sahl.load before (inputs, and outputs whose old value is read) and a
// sahl.store after (outputs); an identity copy into DDR becomes a sahl.store.
// Computation then only touches local buffers. Each to_i8 chain inside a
// body becomes one sahl.to_i8, a one-row scatter a sahl.scatter, each gather (a memref.load in a body) a
// sahl.gather with the form the lowering will use. Then the kernel matcher
// (SahlKernels.h) decides which operations are lowered together: each match
// (a linear layer or attention micro-kernel, a generic contraction) moves into a
// sahl.kernel at the position of its contraction (the anchor).
#include <functional>

#include "SaLin.h"
#include "SahlDialect.h"
#include "SahlKernels.h"
#include "SahlPasses.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

namespace mlir::iree_compiler::sa {

Value ddrRoot(Value v) {
  while (Operation *op = v.getDefiningOp()) {
    if (isa<IREE::HAL::InterfaceBindingSubspanOp>(op)) return v;
    if (auto s = dyn_cast<memref::SubViewOp>(op)) v = s.getSource();
    else if (auto c = dyn_cast<memref::CastOp>(op)) v = c.getSource();
    else if (auto c = dyn_cast<memref::CollapseShapeOp>(op)) v = c.getSrc();
    else if (auto c = dyn_cast<memref::ExpandShapeOp>(op)) v = c.getSrc();
    else return {};
  }
  return {};
}

// An i32 scalar input read only as an index (a slot of the MoE grouping's table,
// docs/moe_prefill_design.md G3): like an i64 position, it stays in DDR and the
// lowering reads it through LDPARAM.
bool indexScalarI32(linalg::GenericOp g, OpOperand *in) {
  auto mt = dyn_cast<MemRefType>(in->get().getType());
  if (!mt || mt.getRank() != 0 || !mt.getElementType().isInteger(32) || !g.isDpsInput(in)) return false;
  BlockArgument a = g.getMatchingBlockArgument(in);
  return !a.use_empty() && llvm::all_of(a.getUsers(), [](Operation *u) { return isa<arith::IndexCastOp>(u); });
}

namespace {

bool isIdentityCopy(linalg::GenericOp g) {
  if (g.getNumDpsInputs() != 1 || g.getNumDpsInits() != 1) return false;
  if (!llvm::all_of(g.getIndexingMapsArray(), [](AffineMap m) { return m.isIdentity(); })) return false;
  if (g.getNumReductionLoops()) return false;
  Block &b = g.getRegion().front();
  auto y = cast<linalg::YieldOp>(b.getTerminator());
  return b.getOperations().size() == 1 && y.getOperand(0) == b.getArgument(0);
}

// Whether the lowering takes this nest of three or more loops as it is: an
// element-wise nest with identity maps and no indices (one flat loop), or one
// whose loops merge into (row, inner) (the checks of Lowerer::generic).
bool loopsLowerable(linalg::GenericOp g) {
  int n = int(g.getNumLoops());
  auto iters = g.getIteratorTypesArray();
  Block &body = g.getRegion().front();
  bool noIndex = body.getOps<linalg::IndexOp>().empty();
  bool red = llvm::any_of(iters, [](utils::IteratorType t) { return t == utils::IteratorType::reduction; });
  auto maps = g.getIndexingMapsArray();
  if (llvm::all_of(maps, [](AffineMap m) { return m.isIdentity(); }) && !red && noIndex) return true;
  bool gathers = !body.getOps<memref::LoadOp>().empty();
  for (int split = n - 1; split >= 1; --split) {
    bool ok = !gathers;
    for (linalg::IndexOp ix : body.getOps<linalg::IndexOp>()) ok &= int(ix.getDim()) == n - 1 && split == n - 1;
    for (int L = 0; L < n; ++L)
      ok &= iters[L] == utils::IteratorType::parallel || (L == n - 1 && split == n - 1);
    for (AffineMap m : maps) {
      SmallVector<int64_t> dims;
      for (AffineExpr e : m.getResults()) {
        auto de = dyn_cast<AffineDimExpr>(e);
        if (!de) ok = false;
        else dims.push_back(de.getPosition());
      }
      auto seq = [&](int64_t from, int64_t to) {
        if (int64_t(dims.size()) != to - from) return false;
        for (int64_t i = 0; i < to - from; ++i)
          if (dims[i] != from + i) return false;
        return true;
      };
      ok &= seq(0, n) || seq(0, split) || seq(split, n) || dims.empty();
    }
    if (ok) return true;
  }
  return false;
}

// A slice of v at `at` along dimension `dim`, that dimension dropped.
Value rowSlice(OpBuilder &b, Location loc, Value v, int64_t dim, int64_t at) {
  auto mt = cast<MemRefType>(v.getType());
  SmallVector<OpFoldResult> offs(mt.getRank(), b.getIndexAttr(0)), sizes, strides(mt.getRank(), b.getIndexAttr(1));
  SmallVector<int64_t> shape;
  offs[dim] = b.getIndexAttr(at);
  for (int64_t i = 0; i < mt.getRank(); ++i) {
    sizes.push_back(b.getIndexAttr(i == dim ? 1 : mt.getDimSize(i)));
    if (i != dim) shape.push_back(mt.getDimSize(i));
  }
  auto rt = memref::SubViewOp::inferRankReducedResultType(shape, mt, offs, sizes, strides);
  return memref::SubViewOp::create(b, loc, cast<MemRefType>(rt), v, offs, sizes, strides);
}

// Prefill's per-token element-wise work over [M, ...] with more than two
// loops the lowering does not take (e.g. RoPE and the KV quantization of M
// rows: indices of the row, the pair-swap gather, tables per row) -> one
// generic per row over the other loops: each an operation of the decode
// form. Only an all-parallel nest whose outer loop is static (<= 16) and
// whose operands are DDR views (sliced per row), untouched by the row, or
// (the result) a local buffer copied whole into DDR right after.
void unrollOuterRows(func::FuncOp f) {
  SmallVector<linalg::GenericOp> todo;
  for (auto g : f.getBody().front().getOps<linalg::GenericOp>())
    if (g.getNumLoops() >= 3 && g.getNumReductionLoops() == 0 && g.getNumDpsInits() == 1 && !loopsLowerable(g))
      todo.push_back(g);
  MLIRContext *ctx = f.getContext();
  for (linalg::GenericOp g : todo) {
    const int n = int(g.getNumLoops());
    auto maps = g.getIndexingMapsArray();
    // each operand: the result position of loop 0 in its map (-1: none)
    SmallVector<int64_t> at;
    int64_t R = -1;
    bool ok = true;
    for (auto [i, opnd] : llvm::enumerate(g->getOperands())) {
      auto mt = dyn_cast<MemRefType>(opnd.getType());
      int64_t p = -1;
      for (auto [r, e] : llvm::enumerate(maps[i].getResults())) {
        if (!e.isFunctionOfDim(0)) continue;
        auto de = dyn_cast<AffineDimExpr>(e);
        if (!de || p >= 0) ok = false;
        p = int64_t(r);
      }
      if (p >= 0 && mt && mt.hasStaticShape()) R = mt.getDimSize(p);
      at.push_back(p);
    }
    if (!ok || R < 2 || R > 16) continue;
    // the result: a DDR view, or a local buffer whose only other use is its identity copy into DDR
    Value out = g.getDpsInits()[0];
    linalg::GenericOp copy;
    if (!ddrRoot(out)) {
      if (!out.getDefiningOp<memref::AllocOp>() || at.back() != 0) continue;
      for (Operation *u : out.getUsers()) {
        if (u == g.getOperation()) continue;
        auto c = dyn_cast<linalg::GenericOp>(u);
        if (!c || copy || !isIdentityCopy(c) || c.getDpsInputs()[0] != out || !ddrRoot(c.getDpsInits()[0])) ok = false;
        else copy = c;
      }
      if (!ok || !copy || !g->isBeforeInBlock(copy)) continue;
    }
    for (auto [i, opnd] : llvm::enumerate(g->getOperands()))
      if (at[i] >= 0 && Value(opnd) != out && !ddrRoot(opnd)) ok = false;   // inputs sliced per row: DDR only
    // the gathers (memref.load in the body): loop 0's index at most as a whole index, sliced with the row
    Block &body = g.getRegion().front();
    for (auto ld : body.getOps<memref::LoadOp>()) {
      for (Value ix : ld.getIndices()) {
        std::function<bool(Value)> uses0 = [&](Value v) -> bool {
          if (auto li = v.getDefiningOp<linalg::IndexOp>()) return li.getDim() == 0;
          Operation *o = v.getDefiningOp();
          return o && o->getBlock() == &body && llvm::any_of(o->getOperands(), uses0);
        };
        auto li = ix.getDefiningOp<linalg::IndexOp>();
        if (uses0(ix) && !(li && li.getDim() == 0)) ok = false;
      }
      if (!ddrRoot(ld.getMemRef())) ok = false;
    }
    if (!ok) continue;
    // the maps without loop 0 (loops 1.. renumbered)
    SmallVector<AffineExpr> down{getAffineConstantExpr(0, ctx)};   // d0 (appears only at at[i]), d_k -> d_(k-1)
    for (int k = 1; k < n; ++k) down.push_back(getAffineDimExpr(k - 1, ctx));
    SmallVector<AffineMap> maps2;
    for (auto [i, m] : llvm::enumerate(maps)) {
      SmallVector<AffineExpr> rs;
      for (auto [r, e] : llvm::enumerate(m.getResults()))
        if (int64_t(r) != at[i]) rs.push_back(e.replaceDims(down));
      maps2.push_back(AffineMap::get(n - 1, 0, rs, ctx));
    }
    SmallVector<utils::IteratorType> iters2(n - 1, utils::IteratorType::parallel);
    OpBuilder b(copy ? copy.getOperation() : g.getOperation());
    Location loc = g.getLoc();
    Value dst = copy ? copy.getDpsInits()[0] : out;
    for (int64_t r = 0; r < R; ++r) {
      SmallVector<Value> ins;
      for (auto [i, v] : llvm::enumerate(g.getDpsInputs()))
        ins.push_back(at[i] >= 0 ? rowSlice(b, loc, v, at[i], r) : v);
      Value o;
      if (copy) {
        auto mt = cast<MemRefType>(out.getType());
        o = memref::AllocOp::create(b, loc, MemRefType::get(mt.getShape().drop_front(), mt.getElementType()));
      } else {
        o = rowSlice(b, loc, out, at.back(), r);
      }
      auto g2 = linalg::GenericOp::create(b, loc, TypeRange{}, ins, ValueRange{o}, maps2, iters2);
      IRMapping map;
      g.getRegion().cloneInto(&g2.getRegion(), map);
      Block &nb = g2.getRegion().front();
      SmallVector<linalg::IndexOp> ixs(nb.getOps<linalg::IndexOp>());
      for (linalg::IndexOp ix : ixs) {
        OpBuilder ib(ix);
        if (ix.getDim() == 0) {
          Value c = arith::ConstantIndexOp::create(ib, ix.getLoc(), r);
          // a gather indexed by the row: its source sliced at this row
          SmallVector<memref::LoadOp> lds;
          for (Operation *u : ix->getUsers())
            if (auto ld = dyn_cast<memref::LoadOp>(u)) lds.push_back(ld);
          for (memref::LoadOp ld : lds) {
            SmallVector<Value> idx;
            int64_t dim = -1;
            for (auto [k, v] : llvm::enumerate(ld.getIndices())) {
              if (v == ix.getResult() && dim < 0) dim = int64_t(k);
              else idx.push_back(v);
            }
            OpBuilder ob(g2);
            Value src = rowSlice(ob, loc, ld.getMemRef(), dim, r);
            OpBuilder lb(ld);
            auto nl = memref::LoadOp::create(lb, ld.getLoc(), src, idx);
            ld.replaceAllUsesWith(nl.getResult());
            ld.erase();
          }
          ix.replaceAllUsesWith(c);
          ix.erase();
        } else {
          ix.setDim(ix.getDim() - 1);
        }
      }
      if (copy) {
        Value d = rowSlice(b, loc, dst, 0, r);
        SmallVector<AffineMap> idm(2, AffineMap::getMultiDimIdentityMap(n - 1, ctx));
        auto c2 = linalg::GenericOp::create(b, loc, TypeRange{}, ValueRange{o}, ValueRange{d}, idm, iters2,
                                            [](OpBuilder &bb, Location l, ValueRange a) {
                                              linalg::YieldOp::create(bb, l, a[0]);
                                            });
        (void)c2;
      }
    }
    if (copy) copy.erase();
    g.erase();
    if (copy && out.use_empty()) out.getDefiningOp()->erase();
  }
}

// An iree_linalg_ext.scatter that overwrites one row along dimension 0 (the
// KV cache update) -> sahl.scatter; others stay (the lowering rejects them).
// The rows of a scatter whose indices a generic in the dispatch computes as
// row r = r * stride + an i64 read from DDR (+ a constant): the packed V
// cache's token row, one 16-byte row per 16-channel group, (max_len + 16) rows
// apart (hf_generic: index_copy on the layer's [groups * (max_len + 16), 16]
// view; a strided slice write made IREE copy the cache out and back every
// step, iree_compiler_plan.md §8.22). The body is evaluated at rows 0 / 1 and
// two loaded values: {DDR scalar, stride, add}, or nothing.
static std::optional<std::tuple<Value, int64_t, int64_t>> stridedRows(Value idx, linalg::GenericOp &g) {
  auto alloc = idx.getDefiningOp<memref::AllocOp>();
  if (!alloc) return std::nullopt;
  g = {};
  for (Operation *u : alloc->getUsers()) {
    auto gg = dyn_cast<linalg::GenericOp>(u);
    if (gg && gg.getNumDpsInits() == 1 && gg.getDpsInitOperand(0)->get() == idx) g = gg;
  }
  if (!g || g.getNumDpsInputs() != 1 || g.getNumLoops() != 1) return std::nullopt;
  Value src = g.getDpsInputOperand(0)->get();
  auto st = dyn_cast<MemRefType>(src.getType());
  if (!st || st.getRank() != 0 || !st.getElementType().isInteger(64) || !ddrRoot(src)) return std::nullopt;
  Block &b = g.getRegion().front();
  auto eval = [&](int64_t row, int64_t in) -> std::optional<int64_t> {
    llvm::DenseMap<Value, int64_t> v;
    v[b.getArgument(0)] = in;
    for (Operation &op : b) {
      if (auto y = dyn_cast<linalg::YieldOp>(op)) {
        auto it = v.find(y.getOperand(0));
        return it == v.end() ? std::nullopt : std::optional<int64_t>(it->second);
      }
      auto get = [&](Value x) -> std::optional<int64_t> {
        if (auto it = v.find(x); it != v.end()) return it->second;
        if (auto c = getConstantIntValue(x)) return *c;
        return std::nullopt;
      };
      if (isa<linalg::IndexOp>(op)) v[op.getResult(0)] = row;
      else if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp, arith::ExtUIOp>(op)) {
        auto x = get(op.getOperand(0));
        if (!x) return std::nullopt;
        v[op.getResult(0)] = *x;
      } else if (isa<arith::AddIOp, arith::MulIOp>(op)) {
        auto x = get(op.getOperand(0)), y = get(op.getOperand(1));
        if (!x || !y) return std::nullopt;
        v[op.getResult(0)] = isa<arith::AddIOp>(op) ? *x + *y : *x * *y;
      } else if (!isa<arith::ConstantOp>(op)) {
        return std::nullopt;
      }
    }
    return std::nullopt;
  };
  auto a0 = eval(0, 5), a1 = eval(1, 5), b0 = eval(0, 9), b1 = eval(1, 9);
  if (!a0 || !a1 || !b0 || !b1) return std::nullopt;
  const int64_t stride = *a1 - *a0, add = *a0 - 5;
  if (*b0 - *a0 != 4 || *b1 - *b0 != stride || stride <= 0) return std::nullopt;   // (row * stride + in + add)
  return std::make_tuple(src, stride, add);
}

// A fused dispatch (docs/fusion_design.md §6.4) keeps its intermediates in
// local buffers, and bufferization gives a consumer of another shape an
// expand_shape view of the producer's buffer. A static local buffer seen
// through such a view is allocated in the expanded shape instead, its other
// uses through a collapse of it (a contiguous local buffer seen flat, a form
// the lowering knows); a second view of the same shape is the buffer itself.
// A fused dispatch's reductions may share one filled buffer (bufferization of
// two equal fills): a reduction then starts from a buffer something else read
// or wrote since the fill, and an identity copy of a filled buffer stands for
// another fill. Each such copy becomes a fill of its destination, and each
// reduction whose init is filled earlier with other uses in between gets a
// buffer of its own, filled just before it (later uses read that one).
void freshReductionInits(func::FuncOp f) {
  Block &blk = f.getBody().front();
  auto local = [](Value v) {                       // a local buffer, or a reshaped view of one
    while (auto c = v.getDefiningOp<memref::CollapseShapeOp>()) v = c.getSrc();
    return bool(v.getDefiningOp<memref::AllocOp>());
  };
  auto fillOf = [&](Value v, Operation *before) -> linalg::FillOp {
    linalg::FillOp last;
    for (Operation *u : v.getUsers())
      if (auto fl = dyn_cast<linalg::FillOp>(u); fl && fl->getBlock() == &blk && fl->isBeforeInBlock(before) &&
                                                 (!last || last->isBeforeInBlock(fl)))
        last = fl;
    return last;
  };
  auto between = [&](Value v, Operation *a, Operation *b, Operation *except) {
    return llvm::any_of(v.getUsers(), [&](Operation *u) {
      Operation *t = blk.findAncestorOpInBlock(*u);
      return t && t != except && a->isBeforeInBlock(t) && t->isBeforeInBlock(b);
    });
  };
  SmallVector<linalg::GenericOp> gs;
  for (Operation &op : blk)
    if (auto g = dyn_cast<linalg::GenericOp>(&op)) gs.push_back(g);
  for (linalg::GenericOp g : gs) {
    if (isIdentityCopy(g)) {
      Value src = g.getDpsInputs()[0];
      if (!local(src) || !local(g.getDpsInits()[0])) continue;
      auto fl = fillOf(src, g);
      if (!fl || between(src, fl, g, nullptr)) continue;
      OpBuilder b(g);
      linalg::FillOp::create(b, g.getLoc(), fl.getDpsInputs()[0], g.getDpsInits()[0]);
      g.erase();
      continue;
    }
    if (!g.getNumReductionLoops() || g.getNumDpsInits() != 1) continue;
    Value init = g.getDpsInits()[0];
    auto it = dyn_cast<MemRefType>(init.getType());
    if (!local(init) || !it || !it.hasStaticShape() || !it.getLayout().isIdentity()) continue;
    auto fl = fillOf(init, g);
    if (!fl || !between(init, fl, g, nullptr)) continue;
    OpBuilder b(g);
    auto na = memref::AllocOp::create(b, g.getLoc(), it);
    linalg::FillOp::create(b, g.getLoc(), fl.getDpsInputs()[0], na.getResult());
    init.replaceUsesWithIf(na.getResult(), [&](OpOperand &use) {
      Operation *t = blk.findAncestorOpInBlock(*use.getOwner());
      return t && (t == g.getOperation() || g->isBeforeInBlock(t));
    });
  }
}

void expandLocalViews(func::FuncOp f) {
  SmallVector<memref::ExpandShapeOp> exps;
  f.walk([&](memref::ExpandShapeOp e) { exps.push_back(e); });
  for (memref::ExpandShapeOp e : exps) {
    MemRefType et = e.getResultType();
    if (!et.hasStaticShape() || !et.getLayout().isIdentity()) continue;
    if (auto c = e.getSrc().getDefiningOp<memref::CollapseShapeOp>();
        c && c.getSrcType() == et && c.getReassociationIndices() == e.getReassociationIndices()) {
      e.replaceAllUsesWith(c.getSrc());
      e.erase();
      continue;
    }
    auto a = e.getSrc().getDefiningOp<memref::AllocOp>();
    if (!a || !a.getType().hasStaticShape() || !a.getType().getLayout().isIdentity() ||
        !a->getDiscardableAttrDictionary().empty())
      continue;
    OpBuilder b(a);
    auto na = memref::AllocOp::create(b, a.getLoc(), MemRefType::get(et.getShape(), et.getElementType()));
    auto c = memref::CollapseShapeOp::create(b, a.getLoc(), na, e.getReassociationIndices());
    a.replaceAllUsesWith(c.getResult());
    a.erase();
    e.replaceAllUsesWith(na.getResult());
    e.erase();
  }
}

// The rows of a scatter whose indices a generic with no inputs computes as
// row r = r * stride + x, x a value of push constants defined outside it (the
// packed K cache's groups: head h's at h G2 + T / 16 - n + 1, hf_generic):
// {x (an index), stride}, or nothing. The body is evaluated at rows 0 / 1.
static std::optional<std::pair<Value, int64_t>> pushConstRows(Value idx, linalg::GenericOp &g) {
  auto alloc = idx.getDefiningOp<memref::AllocOp>();
  if (!alloc) return std::nullopt;
  g = {};
  for (Operation *u : alloc->getUsers()) {
    auto gg = dyn_cast<linalg::GenericOp>(u);
    if (gg && gg.getNumDpsInits() == 1 && gg.getDpsInitOperand(0)->get() == idx) g = gg;
  }
  if (!g || g.getNumDpsInputs() != 0 || g.getNumLoops() != 1) return std::nullopt;
  Block &b = g.getRegion().front();
  Value x;
  auto eval = [&](int64_t row) -> std::optional<int64_t> {   // (x as 0; x only added, once)
    llvm::DenseMap<Value, int64_t> v;
    llvm::DenseSet<Value> dep;                     // (the values that include x)
    for (Operation &op : b) {
      if (auto y = dyn_cast<linalg::YieldOp>(op)) {
        auto it = v.find(y.getOperand(0));
        if (it == v.end() || !dep.contains(y.getOperand(0))) return std::nullopt;
        return it->second;
      }
      auto hasX = [&](Value a) { return dep.contains(a) || (x && a == x); };
      auto get = [&](Value a) -> std::optional<int64_t> {
        if (auto it = v.find(a); it != v.end()) return it->second;
        if (auto c = getConstantIntValue(a)) return *c;
        if (a.getParentBlock() != &b && linOf(a) && (!x || x == a)) {
          x = a;
          return 0;
        }
        return std::nullopt;
      };
      if (isa<linalg::IndexOp>(op)) v[op.getResult(0)] = row;
      else if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp, arith::ExtUIOp>(op)) {
        auto a = get(op.getOperand(0));
        if (!a) return std::nullopt;
        if (hasX(op.getOperand(0))) dep.insert(op.getResult(0));
        v[op.getResult(0)] = *a;
      } else if (isa<arith::AddIOp>(op)) {
        auto a = get(op.getOperand(0)), c = get(op.getOperand(1));
        if (!a || !c || (hasX(op.getOperand(0)) && hasX(op.getOperand(1)))) return std::nullopt;
        if (hasX(op.getOperand(0)) || hasX(op.getOperand(1))) dep.insert(op.getResult(0));
        v[op.getResult(0)] = *a + *c;
      } else if (isa<arith::MulIOp>(op)) {         // (by constants only, of values without x)
        auto a = get(op.getOperand(0)), c = get(op.getOperand(1));
        if (!a || !c || hasX(op.getOperand(0)) || hasX(op.getOperand(1)) ||
            (!getConstantIntValue(op.getOperand(0)) && !getConstantIntValue(op.getOperand(1))))
          return std::nullopt;
        v[op.getResult(0)] = *a * *c;
      } else if (!isa<arith::ConstantOp>(op)) {
        return std::nullopt;
      }
    }
    return std::nullopt;
  };
  auto r0 = eval(0), r1 = eval(1);
  if (!r0 || !r1 || !x || *r0 != 0 || *r1 <= 0) return std::nullopt;
  return std::make_pair(x, *r1);
}

void replaceScatters(func::FuncOp f) {
  SmallVector<IREE::LinalgExt::ScatterOp> scs;
  f.walk([&](IREE::LinalgExt::ScatterOp sc) { scs.push_back(sc); });
  for (auto sc : scs) {
    {                                             // R rows at r stride + a push constant: one strided store
      auto uT = dyn_cast<MemRefType>(sc.getUpdates().getType());
      auto oT = dyn_cast<MemRefType>(sc.getOriginal().getType());
      linalg::GenericOp g;
      Block &b = sc.getRegion().front();
      auto y = dyn_cast<IREE::LinalgExt::YieldOp>(b.getTerminator());
      if (uT && oT && sc.getDimensionMap() == ArrayRef<int64_t>{0} && uT.hasStaticShape() && oT.hasStaticShape() &&
          uT.getRank() == oT.getRank() && uT.getShape().drop_front() == oT.getShape().drop_front() &&
          uT.getElementType() == oT.getElementType() && y && y.getOperand(0) == b.getArgument(0)) {
        if (auto pr = pushConstRows(sc.getIndices(), g)) {
          auto [x, stride] = *pr;
          OpBuilder bld(sc);
          Value xi = x.getType().isIndex() ? x : Value(arith::IndexCastOp::create(bld, sc.getLoc(), bld.getIndexType(), x));
          SmallVector<OpFoldResult> offs{xi}, sizes{bld.getIndexAttr(uT.getDimSize(0))}, strides{bld.getIndexAttr(stride)};
          for (int64_t i = 1; i < uT.getRank(); ++i) {
            offs.push_back(bld.getIndexAttr(0));
            sizes.push_back(bld.getIndexAttr(uT.getDimSize(i)));
            strides.push_back(bld.getIndexAttr(1));
          }
          Value dst = memref::SubViewOp::create(bld, sc.getLoc(), sc.getOriginal(), offs, sizes, strides);
          sahl::StoreOp::create(bld, sc.getLoc(), sc.getUpdates(), dst);
          Value idx = sc.getIndices();
          sc.erase();
          g.erase();
          if (auto al = idx.getDefiningOp<memref::AllocOp>(); al && al->use_empty()) al.erase();
          continue;
        }
      }
    }
    {                                             // R rows at strided indices (the packed V cache)
      auto uT = dyn_cast<MemRefType>(sc.getUpdates().getType());
      auto oT = dyn_cast<MemRefType>(sc.getOriginal().getType());
      linalg::GenericOp g;
      Block &b = sc.getRegion().front();
      auto y = dyn_cast<IREE::LinalgExt::YieldOp>(b.getTerminator());
      if (uT && oT && sc.getDimensionMap() == ArrayRef<int64_t>{0} && uT.hasStaticShape() && oT.hasStaticShape() &&
          uT.getRank() == 2 && oT.getRank() == 2 && uT.getDimSize(1) == oT.getDimSize(1) &&
          uT.getElementType() == oT.getElementType() && y && y.getOperand(0) == b.getArgument(0)) {
        if (auto rs = stridedRows(sc.getIndices(), g)) {
          auto [src, stride, add] = *rs;
          OpBuilder bld(sc);
          auto ns = sahl::ScatterOp::create(bld, sc.getLoc(), sc.getUpdates(), src, sc.getOriginal());
          ns->setAttr("sa.row_stride", bld.getI64IntegerAttr(stride));
          if (add) ns->setAttr("sa.index_add", bld.getI64IntegerAttr(add));
          Value idx = sc.getIndices();
          sc.erase();
          g.erase();
          if (auto al = idx.getDefiningOp<memref::AllocOp>(); al && al->use_empty()) al.erase();
          continue;
        }
      }
    }
    auto uT = dyn_cast<MemRefType>(sc.getUpdates().getType());
    auto oT = dyn_cast<MemRefType>(sc.getOriginal().getType());
    if (!uT || !oT || sc.getDimensionMap() != ArrayRef<int64_t>{0} || uT.getDimSize(0) != 1 || !uT.hasStaticShape() ||
        !oT.hasStaticShape() || uT.getElementType() != oT.getElementType())
      continue;
    Block &b = sc.getRegion().front();
    auto y = dyn_cast<IREE::LinalgExt::YieldOp>(b.getTerminator());
    if (!y || y.getOperand(0) != b.getArgument(0)) continue;
    OpBuilder bld(sc);
    sahl::ScatterOp::create(bld, sc.getLoc(), sc.getUpdates(), sc.getIndices(), sc.getOriginal());
    sc.erase();
  }
}

// A store into a DDR view at one dynamic offset that is a function of an i64
// read from DDR -> sahl.scatter: along dimension 1 (`sa.dim`; the packed V
// cache's row written at the position: a slice [.., pos, ..] of the cache, plan
// §8.22), or one whole row along dimension 0 (the K cache's row at layer
// offset + position, generality plan §13.4). The function is torch's
// normalization of a slice start (a negative index wrapped, then clamped to
// the size) around the position plus constants: only selects, compares, adds
// and casts of the loaded value and constants. It is evaluated at two
// positions in range (hf_generic checks the position at export, so the wrap
// and the clamps are the identity): position + c with a constant c
// (`sa.index_add`, elements along the dimension), else not replaced.
void replaceDynStores(func::FuncOp f) {
  SmallVector<sahl::StoreOp> sts;
  f.walk([&](sahl::StoreOp s) { sts.push_back(s); });
  for (auto st : sts) {
    auto sv = st.getDst().getDefiningOp<memref::SubViewOp>();
    if (!sv || !ddrRoot(sv.getSource())) continue;
    int dim = -1;
    Value off;
    bool ok = true;
    for (auto [i, o] : llvm::enumerate(sv.getMixedOffsets())) {
      if (auto v = dyn_cast<Value>(o)) {
        ok &= dim < 0;
        dim = int(i), off = v;
      } else {
        ok &= getConstantIntValue(o) == 0;
      }
    }
    if (!ok || dim > 1 || dim < 0 || getConstantIntValue(sv.getMixedSizes()[dim]) != 1) continue;
    for (auto s : sv.getMixedStrides()) ok &= getConstantIntValue(s) == 1;
    if (!ok) continue;
    if (dim == 0) {                               // (whole rows of a contiguous [N, ...] view)
      auto dT = dyn_cast<MemRefType>(sv.getSource().getType());
      if (!dT || !dT.hasStaticShape() || !dT.getLayout().isIdentity()) continue;
      for (auto [i, z] : llvm::enumerate(sv.getMixedSizes()))
        if (i > 0) ok &= getConstantIntValue(z) == dT.getDimSize(i);
      if (!ok) continue;
    }
    // the offset's backward slice: one memref.load of an i64 in DDR, the rest arith on it and constants
    memref::LoadOp ld;
    SmallVector<Operation *> chain, work{off.getDefiningOp()};
    llvm::SmallPtrSet<Operation *, 16> seen;
    while (ok && !work.empty()) {
      Operation *op = work.pop_back_val();
      if (!op) { ok = false; break; }
      if (!seen.insert(op).second) continue;
      chain.push_back(op);
      if (auto l = dyn_cast<memref::LoadOp>(op)) {
        ok &= !ld && l.getIndices().empty() && ddrRoot(l.getMemRef()) && l.getType().isInteger(64);
        ld = l;
        continue;
      }
      // (MLIR's arith canonicalization folds a clamp's cmpi + select into maxsi / minsi)
      if (!isa<arith::ConstantOp, arith::SelectOp, arith::CmpIOp, arith::AddIOp, arith::IndexCastOp,
               arith::IndexCastUIOp, arith::MaxSIOp, arith::MinSIOp, arith::MaxUIOp, arith::MinUIOp>(op)) {
        ok = false;
        break;
      }
      for (Value v : op->getOperands()) work.push_back(v.getDefiningOp());
    }
    if (!ok || !ld) continue;
    // the offset at positions 3 and 5: position + c for one constant c
    auto at = [&](int64_t pos) -> std::optional<int64_t> {
      llvm::DenseMap<Value, int64_t> val;
      std::function<std::optional<int64_t>(Value)> ev = [&](Value v) -> std::optional<int64_t> {
        if (auto it = val.find(v); it != val.end()) return it->second;
        Operation *op = v.getDefiningOp();
        std::optional<int64_t> r;
        if (op == ld.getOperation()) r = pos;
        else if (auto c = getConstantIntValue(v)) r = *c;
        else if (auto a = dyn_cast<arith::AddIOp>(op)) {
          auto x = ev(a.getLhs()), y = ev(a.getRhs());
          if (x && y) r = *x + *y;
        } else if (auto sl = dyn_cast<arith::SelectOp>(op)) {
          auto c = ev(sl.getCondition());
          if (c) r = ev(*c ? sl.getTrueValue() : sl.getFalseValue());
        } else if (auto cm = dyn_cast<arith::CmpIOp>(op)) {
          auto x = ev(cm.getLhs()), y = ev(cm.getRhs());
          if (x && y) {
            using P = arith::CmpIPredicate;
            switch (cm.getPredicate()) {
              case P::eq: r = *x == *y; break;
              case P::ne: r = *x != *y; break;
              case P::slt: case P::ult: r = *x < *y; break;
              case P::sle: case P::ule: r = *x <= *y; break;
              case P::sgt: case P::ugt: r = *x > *y; break;
              case P::sge: case P::uge: r = *x >= *y; break;
            }
          }
        } else if (isa<arith::MaxSIOp, arith::MinSIOp, arith::MaxUIOp, arith::MinUIOp>(op)) {
          auto x = ev(op->getOperand(0)), y = ev(op->getOperand(1));
          if (x && y) {
            bool isMax = isa<arith::MaxSIOp, arith::MaxUIOp>(op);
            if (isa<arith::MaxSIOp, arith::MinSIOp>(op))
              r = isMax ? std::max(*x, *y) : std::min(*x, *y);
            else
              r = int64_t(isMax ? std::max(uint64_t(*x), uint64_t(*y)) : std::min(uint64_t(*x), uint64_t(*y)));
          }
        } else if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(op)) {
          r = ev(op->getOperand(0));
        }
        if (r) val[v] = *r;
        return r;
      };
      return ev(off);
    };
    auto v3 = at(3), v5 = at(5);
    if (!v3 || !v5 || *v3 - 3 != *v5 - 5) continue;
    const int64_t add = *v3 - 3;
    OpBuilder b(st);
    auto sc = sahl::ScatterOp::create(b, st.getLoc(), st.getSrc(), ld.getMemRef(), sv.getSource());
    if (dim == 1) sc->setAttr("sa.dim", b.getI64IntegerAttr(dim));
    if (add) sc->setAttr("sa.index_add", b.getI64IntegerAttr(add));
    st.erase();
    if (sv->use_empty()) sv.erase();
    // the offset's computation, now unused (users first)
    for (bool changed = true; changed;) {
      changed = false;
      for (Operation *&op : chain)
        if (op && op->use_empty()) op->erase(), op = nullptr, changed = true;
    }
  }
}

// Each to_i8 chain inside a linalg body -> one sahl.to_i8.
void replaceToI8(func::FuncOp f) {
  SmallVector<arith::FPToSIOp> fps;
  f.walk([&](arith::FPToSIOp fp) {
    if (fp->getParentOfType<linalg::GenericOp>()) fps.push_back(fp);
  });
  for (arith::FPToSIOp fp : fps) {
    SmallVector<Operation *> chain;
    Value x = matchToI8(fp, chain);
    if (!x) continue;
    OpBuilder b(fp);
    auto t = sahl::ToI8Op::create(b, fp.getLoc(), b.getI8Type(), x);
    fp.getResult().replaceAllUsesWith(t.getResult());
    fp.erase();
    chain.pop_back();                             // (the fptosi)
    for (Operation *o : chain)                    // consumers first
      if (o->use_empty()) o->erase();
  }
}

// Each memref.load inside a linalg body (a gather) -> sahl.gather with its form.
void replaceGathers(func::FuncOp f, const TargetConfig &cfg) {
  SmallVector<linalg::GenericOp> gs;
  f.walk([&](linalg::GenericOp g) { gs.push_back(g); });
  for (linalg::GenericOp g : gs) {
    Block &body = g.getRegion().front();
    SmallVector<memref::LoadOp> lds(body.getOps<memref::LoadOp>());
    if (lds.empty()) continue;
    int nloops = 0;
    auto dom = gatherDomain(g, cfg, nloops);
    bool hasScalar = false;
    for (OpOperand *in : g.getDpsInputOperands())
      if (auto mt = dyn_cast<MemRefType>(in->get().getType());
          mt && (mt.getElementType().isInteger(64) || indexScalarI32(g, in)))
        hasScalar = true;
    for (memref::LoadOp ld : lds) {
      OpBuilder b(ld);
      auto ga = sahl::GatherOp::create(b, ld.getLoc(), ld.getType(), ld.getMemRef(), ld.getIndices(), "none");
      ld.getResult().replaceAllUsesWith(ga.getResult());
      ld.erase();
      if (!dom) continue;
      SmallVector<SmallVector<int64_t>> d0 = nloops ? *dom : SmallVector<SmallVector<int64_t>>{{}};
      GatherForm gf = gatherForm(ga, d0, nloops, hasScalar, cfg.d, g.getNumLoops());
      if (!gf.kind.empty()) ga.setKind(gf.kind);
    }
  }
}

// Moves the operations of each match into a sahl.kernel at its anchor. The
// operations after the anchor move up: the definitions they use that come
// between (allocations, dims, constants, views: no commands) move before the
// kernel. The lowering emits a kernel where its anchor was, so the commands do
// not change.
LogicalResult groupKernels(func::FuncOp f, const TargetConfig &cfg) {
  KernelMatcher km(cfg);
  km.matchAll(f);
  Block &blk = f.getBody().front();
  SmallVector<std::pair<Operation *, StringRef>> anchors;
  for (Operation &op : blk) {
    if (km.ffns.count(&op)) anchors.push_back({&op, "ffn"});
    else if (km.attnChunks.count(&op)) anchors.push_back({&op, "attn_chunk"});
    else if (km.attnLayers.count(&op)) anchors.push_back({&op, "attn_layer"});
    else if (km.linears.count(&op)) anchors.push_back({&op, "linear"});
    else if (km.attns.count(&op)) anchors.push_back({&op, "attention"});
    else if (km.contracts.count(&op)) anchors.push_back({&op, "contraction"});
    else if (km.gemvAccs.count(&op)) anchors.push_back({&op, "gemv_acc"});
  }
  if (anchors.size() != km.covers.size()) return f.emitError("sa-to-sahl: a kernel anchor is not at the top level");
  // an operation two matches cover (a chunk's rows as decode attention kernels: the
  // K / V cache's conversion the rows share) is cloned for each match after the
  // first (on local buffers, no results: each copy writes the same values)
  // (a cover may list an operation more than once: a chunk's rows)
  llvm::DenseMap<Operation *, Operation *> takenBy;   // operation -> its kernel's anchor
  for (auto [a, kind] : anchors) {
    llvm::DenseMap<Operation *, Operation *> clones;
    for (Operation *&o : km.covers[a]) {
      if (auto c = clones.find(o); c != clones.end()) {
        o = c->second;
        continue;
      }
      auto [it, fresh] = takenBy.try_emplace(o, a);
      if (fresh || it->second == a) continue;
      if (o->getNumResults() || o->getBlock() != &blk)
        return o->emitError("sa-to-sahl: an operation of two kernels with results");
      OpBuilder cb(o->getContext());
      cb.setInsertionPointAfter(o);
      Operation *c = cb.clone(*o);
      clones[o] = c;
      takenBy[c] = a;
      o = c;
    }
  }
  for (auto [a, kind] : anchors) {
    SmallVector<Operation *> ops(km.covers[a]);
    llvm::sort(ops, [](Operation *x, Operation *y) { return x->isBeforeInBlock(y); });
    OpBuilder b(a);
    auto k = sahl::KernelOp::create(b, a->getLoc(), kind);
    Block *kb = &k.getBody().emplaceBlock();
    std::function<bool(Value)> hoist = [&](Value v) -> bool {
      Operation *p = v.getDefiningOp();
      if (!p || p->getBlock() != &blk || p->isBeforeInBlock(k)) return true;
      // (and index arithmetic: e.g. the packed K cache's T = 16 (T / 16), a view's size)
      if (!isa<memref::AllocOp, memref::DimOp, memref::SubViewOp, memref::CastOp, memref::ExpandShapeOp,
               memref::CollapseShapeOp, arith::ConstantOp, arith::MulIOp, arith::AddIOp, arith::ShRUIOp,
               arith::DivUIOp, arith::IndexCastOp, arith::IndexCastUIOp>(p))
        return false;
      for (Value o : p->getOperands())
        if (!hoist(o)) return false;
      p->moveBefore(k);
      return true;
    };
    for (Operation *o : ops) {
      if (o->getBlock() != &blk || o->getNumResults())
        return o->emitError("sa-to-sahl: a kernel operation not at the top level or with results");
      bool ok = true;
      o->walk([&](Operation *x) {
        for (Value v : x->getOperands()) ok &= hoist(v);
      });
      if (!ok) return o->emitError("sa-to-sahl: a kernel operation uses a value computed after the kernel");
    }
    for (Operation *o : ops) o->moveBefore(kb, kb->end());
    a->setAttr("sahl.anchor", UnitAttr::get(f.getContext()));
  }
  return success();
}

struct SaToSahlPass : public PassWrapper<SaToSahlPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SaToSahlPass)
  SaToSahlPass() = default;
  explicit SaToSahlPass(const TargetConfig &c) : cfg(c), fromOptions(false) {}
  SaToSahlPass(const SaToSahlPass &o) : PassWrapper(o), cfg(o.cfg), fromOptions(o.fromOptions) {}
  StringRef getArgument() const override { return "iree-sa-to-sahl"; }
  StringRef getDescription() const override {
    return "Makes DDR traffic explicit: linalg on local buffers, sahl.load / sahl.store to and from bindings";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<sahl::SahlDialect, memref::MemRefDialect>();
  }

  TargetConfig cfg;
  bool fromOptions = true;
  Option<int64_t> optD{*this, "d", llvm::cl::desc("array size D"), llvm::cl::init(8)};
  Option<int64_t> optSpadKB{*this, "spad-kb", llvm::cl::desc("SPAD size (KB, two banks)"), llvm::cl::init(128)};
  Option<int64_t> optAccKB{*this, "acc-kb", llvm::cl::desc("ACC size (KB, two banks)"), llvm::cl::init(256)};
  Option<std::string> optUkernels{*this, "ukernels", llvm::cl::desc("micro-kernels: all, none or a list"),
                                  llvm::cl::init("all")};
  Option<int64_t> optGemvPorts{*this, "gemv-ports", llvm::cl::desc("read ports of the GEMV unit (0: none)"),
                               llvm::cl::init(0)};

  void runOnOperation() override {
    func::FuncOp f = getOperation();
    unrollOuterRows(f);
    expandLocalViews(f);
    freshReductionInits(f);
    llvm::DenseMap<Value, Value> loaded;          // DDR view -> its local copy
    auto localFor = [&](OpBuilder &b, Location loc, Value ddr) -> Value {
      auto mt = cast<MemRefType>(ddr.getType());
      SmallVector<Value> dyn;                    // dynamic sizes: those of the DDR view
      for (int64_t i = 0; i < mt.getRank(); ++i)
        if (mt.isDynamicDim(i)) dyn.push_back(memref::DimOp::create(b, loc, ddr, i));
      return memref::AllocOp::create(b, loc, MemRefType::get(mt.getShape(), mt.getElementType()), dyn);
    };
    SmallVector<Operation *> ops;
    for (Operation &op : f.getBody().front()) ops.push_back(&op);
    for (Operation *op : ops) {
      if (auto topk = dyn_cast<IREE::LinalgExt::TopkOp>(op);
          topk && topk->hasAttr("sa.moe.experts")) {
        auto experts = topk->getAttrOfType<IntegerAttr>("sa.moe.experts");
        auto k = topk->getAttrOfType<IntegerAttr>("sa.moe.top_k");
        if (!experts || !k || !isa<MemRefType>(topk.getValues().getType()) ||
            !isa<MemRefType>(topk.getOutputValues().getType()) ||
            !isa<MemRefType>(topk.getOutputIndices().getType())) {
          topk.emitError("sa-to-sahl: MoE Top-k requires bufferized memrefs");
          return signalPassFailure();
        }
        OpBuilder b(topk);
        sahl::TopkOp::create(b, topk.getLoc(), topk.getValues(), topk.getOutputValues(),
                             topk.getOutputIndices(), experts, k);
        topk.erase();
        continue;
      }
      if (auto c = dyn_cast<memref::CopyOp>(op)) {
        OpBuilder b(c);
        bool srcDdr = bool(ddrRoot(c.getSource())), dstDdr = bool(ddrRoot(c.getTarget()));
        if (srcDdr && !dstDdr) sahl::LoadOp::create(b, c.getLoc(), c.getSource(), c.getTarget());
        else if (!srcDdr && dstDdr) sahl::StoreOp::create(b, c.getLoc(), c.getSource(), c.getTarget());
        else {
          c.emitError("sa-to-sahl: copy between two DDR or two local buffers");
          return signalPassFailure();
        }
        c.erase();
        continue;
      }
      // a copy of a buffer onto itself (the write-back of an in-place update): nothing to do
      if (auto g = dyn_cast<linalg::GenericOp>(op); g && isIdentityCopy(g) && g.getDpsInputs()[0] == g.getDpsInits()[0]) {
        g.erase();
        continue;
      }
      auto dps = dyn_cast<DestinationStyleOpInterface>(op);
      if (!dps || !isa<linalg::LinalgOp>(op)) continue;
      // attention: the batch matmul and the extension of its cache operand stay
      // as they are (lowered together, reading the cache in DDR)
      if (isa<linalg::BatchMatmulOp>(op)) continue;
      if (auto g = dyn_cast<linalg::GenericOp>(op);
          g && g.getNumDpsInits() == 1 && llvm::any_of(g.getDpsInits()[0].getUsers(), [](Operation *u) {
            return isa<linalg::BatchMatmulOp>(u);
          }))
        continue;
      if (auto g = dyn_cast<linalg::GenericOp>(op); g && isIdentityCopy(g) && ddrRoot(g.getDpsInits()[0]) &&
                                                    !ddrRoot(g.getDpsInputs()[0])) {
        OpBuilder b(g);
        sahl::StoreOp::create(b, g.getLoc(), g.getDpsInputs()[0], g.getDpsInits()[0]);
        g.erase();
        continue;
      }
      OpBuilder b(op);
      for (OpOperand *in : dps.getDpsInputOperands()) {
        Value v = in->get();
        if (!isa<MemRefType>(v.getType()) || !ddrRoot(v)) continue;
        // i64 scalars (positions) stay in DDR: the lowering reads them through LDPARAM
        if (cast<MemRefType>(v.getType()).getElementType().isInteger(64)) continue;
        if (auto lg = dyn_cast<linalg::GenericOp>(op); lg && indexScalarI32(lg, in)) continue;
        Value l = loaded.lookup(v);
        if (!l) {
          l = localFor(b, op->getLoc(), v);
          if (!l) {
            op->emitError("sa-to-sahl: DDR operand with a dynamic shape");
            return signalPassFailure();
          }
          sahl::LoadOp::create(b, op->getLoc(), v, l);
          loaded[v] = l;
        }
        in->set(l);
      }
      auto lop = cast<linalg::LinalgOp>(op);
      for (OpOperand &init : dps.getDpsInitsMutable()) {
        Value v = init.get();
        if (!ddrRoot(v)) continue;
        Value l = localFor(b, op->getLoc(), v);
        if (!l) {
          op->emitError("sa-to-sahl: DDR result with a dynamic shape");
          return signalPassFailure();
        }
        if (lop.payloadUsesValueFromOperand(&init)) sahl::LoadOp::create(b, op->getLoc(), v, l);
        init.set(l);
        OpBuilder a(op->getContext());
        a.setInsertionPointAfter(op);
        sahl::StoreOp::create(a, op->getLoc(), l, v);
        loaded.erase(v);
      }
    }
    if (fromOptions) {                         // iree-opt: the target configuration from the pass options
      cfg.d = optD;
      cfg.spadBytes = optSpadKB * 1024;
      cfg.accBytes = optAccKB * 1024;
      cfg.ukernels = optUkernels;
      cfg.gemvPorts = optGemvPorts;
    }
    replaceScatters(f);
    replaceDynStores(f);
    replaceToI8(f);
    replaceGathers(f, cfg);
    if (failed(groupKernels(f, cfg))) return signalPassFailure();
  }
};

}  // namespace

std::unique_ptr<Pass> createSaToSahlPass(const TargetConfig &config) {
  return std::make_unique<SaToSahlPass>(config);
}
void registerSaToSahlPass() { PassRegistration<SaToSahlPass>(); }

}  // namespace mlir::iree_compiler::sa
