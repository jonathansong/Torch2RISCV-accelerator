// sahw-fuse-ve and the C5 pipeline (docs/iree_compiler_plan.md §8.4).
//
// sahw-fuse-ve: sahl-to-sahw gives one single-stage VE per operation; a VE
// computes FUNC(OP(s1', s2) * A + B) (then REDUCE, then the output type
// conversion), each stage rounded like the separate operation, so a VE that
// only applies later stages to the result of an earlier VE merges into it
// (the C3 folding rules): x * c -> A, x * s -> A (s a scalar's bits in a PARAM,
// a dynamic A), x + c -> B, exp / rsqrt / 1/x / abs -> FUNC, a reduction ->
// REDUCE, to_i8 -> int8 output. The intermediate buffer must have no other
// reader before a later VE overwrites it (a kernel's next chunk reusing its
// temporaries).
#include "../target/DescList.h"
#include "SahlPasses.h"
#include "SahwPasses.h"
#include "iree/compiler/Codegen/Common/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "mlir/Dialect/Affine/ViewLikeInterfaceUtils.h"

namespace mlir::iree_compiler::sa {
namespace {

uint32_t bitsOf(const APFloat &f) { return uint32_t(f.bitcastToAPInt().getZExtValue()); }
constexpr uint32_t ONE = 0x3F800000u, NEG0 = 0x80000000u;

// [start, end) words of local memory a command reads / writes (conservative: the whole length)
struct Range {
  uint32_t mem = 0, lo = 0, hi = 0;
  bool overlaps(const Range &o) const { return mem == o.mem && lo < o.hi && o.lo < hi; }
};
Range rangeOf(int64_t la, int64_t words) {
  uint64_t a = uint64_t(la) & 0xFFFFFFFFull;
  return {uint32_t(a >> 28), uint32_t(a & 0xFFFFFFF), uint32_t(a & 0xFFFFFFF) + uint32_t(std::max<int64_t>(words, 1))};
}

// words a VE source reads: LIN the whole length; DIV by p: 1 / p of it; MOD by p: p words
int64_t srcWords(int64_t words, int64_t mode, int64_t period) {
  if (mode == 2) return period ? (words + period - 1) / period : 1;
  if (mode == 1) return period ? std::min(period, words) : words;
  return words;
}

// (exact: an EX reads ACC only when it accumulates; otherwise treated as reading everything)
void readsOf(Operation *op, int64_t d, SmallVectorImpl<Range> &out, bool exact = false) {
  if (auto v = dyn_cast<sahw::VeOp>(op)) {
    int64_t words = (v.getLength() + d - 1) / d;
    out.push_back(rangeOf(v.getSrc1(), srcWords(words, v.getM1(), v.getP1())));
    if (v.getM2() != 3 /*IMM*/ && v.getSrc2()) out.push_back(rangeOf(v.getSrc2(), srcWords(words, v.getM2(), v.getPeriod())));
  } else if (auto t = dyn_cast<sahw::TransposeOp>(op)) {
    out.push_back(rangeOf(t.getSrc(), (t.getLength() + d - 1) / d));
  } else if (auto s = dyn_cast<sahw::StOp>(op)) {
    // words of D elements: 4 * D bytes in ACC, D bytes in SPAD
    int64_t wordBytes = ((uint64_t(s.getLaddr()) >> 28) & 0xF) == 3 ? 4 * d : d;
    out.push_back(rangeOf(s.getLaddr(), (s.getRows() * s.getRowBytes() + wordBytes - 1) / wordBytes));
  } else if (auto ex = dyn_cast<sahw::ExOp>(op)) {
    if (exact) {                                              // A and B in the SPADs, C if accumulating
      out.push_back({uint32_t(::sa::MEM_SPAD_A), 0, 0xFFFFFFFFu});
      out.push_back({uint32_t(::sa::MEM_SPAD_B), 0, 0xFFFFFFFFu});
      if (ex.getAccumulate()) out.push_back({uint32_t(::sa::MEM_ACC), 0, 0xFFFFFFFFu});
    } else {
      out.push_back({0xFFFFFFFFu, 0, 0xFFFFFFFFu});          // treated as reading everything
    }
  }
}

struct SahwFuseVePass : public PassWrapper<SahwFuseVePass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SahwFuseVePass)
  StringRef getArgument() const override { return "iree-sahw-fuse-ve"; }
  StringRef getDescription() const override { return "Merges single-stage VEs into multi-stage ones"; }

  static int stageOf(sahw::VeOp v) {
    if (v.getFunc() != 0) return 3;
    if (bitsOf(v.getB()) != NEG0) return 2;
    if (bitsOf(v.getA()) != ONE) return 1;
    return 0;
  }

  // dynamic fields allowed on merged VEs: LEN (4), VALID (5) and A (9: a scalar's
  // bits through LDPARAM), not added
  static bool dynOf(sahw::VeOp v, Value &len, Value &valid, Value *dynA = nullptr) {
    auto f = v.getDynFields();
    auto a = v.getDynAdd();
    for (size_t i = 0; i < f.size(); ++i) {
      if (a[i]) return false;
      if (f[i] == 4) len = v.getDyn()[i];
      else if (f[i] == 5) valid = v.getDyn()[i];
      else if (f[i] == 9 && dynA) *dynA = v.getDyn()[i];
      else return false;
    }
    return true;
  }

  // v2 only applies stages to src1 (a COPY without index modes or SWAPNEG)
  static bool stageOnly(sahw::VeOp v) {
    Value len, valid, dynA;
    return v.getFp() && v.getOp() == 5 && v.getM1() == 0 && v.getP1() == 0 && v.getM2() == 0 && v.getSrc2() == 0 &&
           v.getValid() == 0 && !v.getSwapneg() && v.getPeriod() == 0 && dynOf(v, len, valid, &dynA) &&
           (v.getTypes() & 3) == 3 && (v.getTypes() >> 4) == 0 && !v.getFenceBefore();
  }

  bool fuseOnce(Block &blk, int64_t d) {
    SmallVector<Operation *> ops;
    for (Operation &o : blk) ops.push_back(&o);
    for (size_t j = 0; j < ops.size(); ++j) {
      auto v2 = dyn_cast<sahw::VeOp>(ops[j]);
      if (!v2 || !stageOnly(v2)) continue;
      // the producer: the nearest earlier VE writing exactly src1
      Range t = rangeOf(v2.getSrc1(), (v2.getLength() + d - 1) / d);
      sahw::VeOp v1;
      size_t i = j;
      while (i-- > 0) {
        if (auto v = dyn_cast<sahw::VeOp>(ops[i]); v && v.getDst() == v2.getSrc1()) {
          v1 = v;
          break;
        }
        if (!isa<sahw::VeOp, sahw::LdOp, sahw::StOp, sahw::TransposeOp>(ops[i])) break;   // no merging across control
      }
      Value len1, valid1, len2, valid2, dynA1, dynA2;
      if (!v1 || !v1.getFp() || v1.getLength() != v2.getLength() || v1.getReduce() != 0 || v1.getValid() != 0 ||
          ((v1.getTypes() >> 2) & 3) != 3 || !dynOf(v1, len1, valid1, &dynA1))
        continue;
      dynOf(v2, len2, valid2, &dynA2);
      if (len1 != len2) continue;
      bool usesA = bitsOf(v2.getA()) != ONE || dynA2, usesB = bitsOf(v2.getB()) != NEG0, usesF = v2.getFunc() != 0,
           usesR = v2.getReduce() != 0, usesV = bool(valid2);
      // stages: 1 A, 2 B, 3 FUNC, 4 VALID, 5 REDUCE, then the output conversion
      int need = usesA ? 1 : usesB ? 2 : usesF ? 3 : usesV ? 4 : usesR ? 5 : 6;
      int have = valid1 ? 4 : dynA1 ? std::max(stageOf(v1), 1) : stageOf(v1);
      if (have >= need) continue;
      if (v1.getDynFields().size() + (usesV ? 1 : 0) + (dynA2 ? 1 : 0) > 2) continue;   // at most two dynamic fields
      // the intermediate has no other reader; nothing between touches v2's destination
      bool ok = true;
      Range dst2 = rangeOf(v2.getDst(), (v2.getLength() + d - 1) / d);
      // (readers after the producer: earlier commands cannot see the change; only of
      // the words no later VE has overwritten since v2: e.g. a fused kernel's next
      // row or chunk reusing the buffer)
      Range live = t;                         // the intermediate's words a later command could still read
      for (size_t k = i + 1; k < ops.size() && ok; ++k) {
        ops[k]->walk([&](Operation *op) {
          if (op == v2.getOperation() || !ok) return;
          SmallVector<Range> rs;
          readsOf(op, d, rs, v1->hasAttr("sa.neginf"));
          for (const Range &r : rs)
            if (r.overlaps(live)) ok = false;
        });
        // (an overwrite of a static length, or of the same dynamic length as the
        // intermediate's: one that may write less does not count)
        // (VALID only selects the value or 0 per lane: all lanes up to the length written)
        auto sameLen = [&](sahw::VeOp v) {
          if (v.getDynFields().empty()) return true;
          Value l, vl, a;
          return dynOf(v, l, vl, &a) && (!l || l == len1);
        };
        if (auto v = dyn_cast<sahw::VeOp>(ops[k]); v && k > j && v.getReduce() == 0 && sameLen(v)) {
          // the words it writes are dead from here: the live part of the intermediate shrinks
          // (from either end; a write inside it keeps it whole), nothing left: stop
          Range w = rangeOf(v.getDst(), (v.getLength() + d - 1) / d);
          if (w.mem == live.mem && w.lo <= live.lo && live.lo < w.hi) live.lo = std::min(w.hi, live.hi);
          else if (w.mem == live.mem && w.lo < live.hi && live.hi <= w.hi) live.hi = std::max(w.lo, live.lo);
          if (live.lo >= live.hi) break;
        }
      }
      for (size_t k = i + 1; k < j && ok; ++k) {
        SmallVector<Range> rs;
        readsOf(ops[k], d, rs);
        for (const Range &r : rs)
          if (r.overlaps(dst2)) ok = false;
        if (auto v = dyn_cast<sahw::VeOp>(ops[k]); v && rangeOf(v.getDst(), 1).overlaps(dst2)) ok = false;
      }
      if (!ok) continue;
      if (usesA) v1.setAAttr(v2.getAAttr());
      if (usesB) v1.setBAttr(v2.getBAttr());
      if (usesF) v1.setFunc(v2.getFunc());
      if (usesR) {
        v1.setReduce(v2.getReduce());
        v1.setRowlen(v2.getRowlen());
        v1->removeAttr("sa.neginf");
      }
      auto addDyn = [&](Value p, int32_t field) {
        SmallVector<int32_t> f(v1.getDynFields());
        SmallVector<bool> a(v1.getDynAdd());
        v1.getDynMutable().append(p);
        f.push_back(field);
        a.push_back(false);
        v1.setDynFields(f);
        v1.setDynAdd(a);
      };
      if (dynA2) addDyn(dynA2, 9);
      if (usesV) addDyn(valid2, 5);
      v1.setTypes((v1.getTypes() & ~uint64_t(0xC)) | (v2.getTypes() & 0xC));
      v1.setDst(v2.getDst());
      v2.erase();
      return true;
    }
    return false;
  }

  void runOnOperation() override {
    getOperation()->walk([&](sahw::TemplateOp t) {
      int64_t d = 8;
      if (auto a = t->getAttrOfType<IntegerAttr>("sa.d")) d = a.getInt();
      t.walk([&](Block *blk) {
        while (fuseOnce(*blk, d)) {
        }
      });
      // a -inf mask not merged into its max reduction: its masked lanes are 0, not -inf
      t.walk([&](sahw::VeOp v) {
        if (v->hasAttr("sa.neginf")) {
          v.emitError("sahw-fuse-ve: a -inf mask not merged into its max reduction");
          signalPassFailure();
        }
      });
    });
  }
};

// sa-collapse-indexed-nests: an element-wise nest of more than two loops whose
// body reads its indices (linalg.index of a loop other than the last) or
// gathers (tensor.extract) -> one flat loop, the indices recovered by remsi /
// divsi from the innermost loop out (a unit loop's index is 0), the operands
// collapsed and the result expanded back. IREE v3.14's reshape propagation
// expands e.g. RoPE's rotate_half gather over tensor<1024xf32> into a
// 1x16x1x32x2x1 nest; sahl-lower-generic merges a nest into two loops only
// without such indices or gathers. The flat form is the one IREE gave before.
// A dispatch without such a nest is left untouched.
struct SaCollapseIndexedNestsPass : public PassWrapper<SaCollapseIndexedNestsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SaCollapseIndexedNestsPass)
  StringRef getArgument() const override { return "sa-collapse-indexed-nests"; }
  StringRef getDescription() const override {
    return "Flattens an element-wise nest of more than two loops that reads its indices or gathers";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect, tensor::TensorDialect>();
  }

  static bool candidate(linalg::GenericOp g) {
    int64_t n = g.getNumLoops();
    if (n <= 2 || g.getNumDpsInits() != 1 || g.getNumResults() != 1) return false;
    if (llvm::any_of(g.getIteratorTypesArray(), [](utils::IteratorType t) { return t != utils::IteratorType::parallel; }))
      return false;
    if (llvm::any_of(g.getIndexingMapsArray(), [](AffineMap m) { return !m.isIdentity(); })) return false;
    for (Value v : g->getOperands()) {
      auto t = dyn_cast<RankedTensorType>(v.getType());
      if (!t || !t.hasStaticShape()) return false;
    }
    Block &body = g.getRegion().front();
    bool gathers = !body.getOps<tensor::ExtractOp>().empty();
    bool innerIndex = llvm::any_of(body.getOps<linalg::IndexOp>(),
                                   [&](linalg::IndexOp ix) { return int64_t(ix.getDim()) != n - 1; });
    return gathers || innerIndex;
  }

  void runOnOperation() override {
    SmallVector<linalg::GenericOp> todo;
    getOperation().walk([&](linalg::GenericOp g) {
      if (candidate(g)) todo.push_back(g);
    });
    if (todo.empty()) return;
    for (linalg::GenericOp g : todo) {
      OpBuilder b(g);
      Location loc = g.getLoc();
      int64_t n = g.getNumLoops();
      auto outT = cast<RankedTensorType>(g.getResult(0).getType());
      ArrayRef<int64_t> shape = outT.getShape();
      SmallVector<ReassociationIndices> all{llvm::to_vector(llvm::seq<int64_t>(0, n))};
      auto flat = [&](Value v) -> Value {
        auto t = cast<RankedTensorType>(v.getType());
        auto ft = RankedTensorType::get({t.getNumElements()}, t.getElementType());
        return tensor::CollapseShapeOp::create(b, loc, ft, v, all);
      };
      SmallVector<Value> ins, outs;
      for (Value v : g.getDpsInputs()) ins.push_back(flat(v));
      outs.push_back(flat(g.getDpsInits()[0]));
      // the indices the body reads, from the innermost loop out
      Block &old = g.getRegion().front();
      int64_t outer = n;                                 // the outermost loop read
      for (linalg::IndexOp ix : old.getOps<linalg::IndexOp>()) outer = std::min<int64_t>(outer, ix.getDim());
      SmallVector<Value> consts(n);
      auto cst = [&](int64_t c) { return arith::ConstantIndexOp::create(b, loc, c).getResult(); };
      Value c0 = cst(0);
      for (int64_t d = n - 1; d >= outer; --d)
        if (shape[d] != 1) consts[d] = cst(shape[d]);
      AffineMap id1 = b.getMultiDimIdentityMap(1);
      SmallVector<AffineMap> maps(ins.size() + 1, id1);
      auto ng = linalg::GenericOp::create(
          b, loc, TypeRange{outs[0].getType()}, ins, outs, maps, SmallVector<utils::IteratorType>{utils::IteratorType::parallel},
          [&](OpBuilder &bb, Location l, ValueRange args) {
            IRMapping map;
            for (auto [a, na] : llvm::zip(old.getArguments(), args)) map.map(a, na);
            SmallVector<Value> idx(n, c0);
            if (outer < n) {
              Value cur = linalg::IndexOp::create(bb, l, 0);
              for (int64_t d = n - 1; d >= outer; --d) {
                if (shape[d] == 1) continue;
                idx[d] = arith::RemSIOp::create(bb, l, cur, consts[d]);
                bool more = false;
                for (int64_t e = d - 1; e >= outer; --e) more |= shape[e] != 1;
                if (more) cur = arith::DivSIOp::create(bb, l, cur, consts[d]);
              }
            }
            for (Operation &op : old.without_terminator()) {
              if (auto ix = dyn_cast<linalg::IndexOp>(op)) {
                map.map(ix.getResult(), idx[ix.getDim()]);
                continue;
              }
              bb.clone(op, map);
            }
            auto y = cast<linalg::YieldOp>(old.getTerminator());
            SmallVector<Value> ys;
            for (Value v : y.getValues()) ys.push_back(map.lookupOrDefault(v));
            linalg::YieldOp::create(bb, l, ys);
          });
      Value back = tensor::ExpandShapeOp::create(b, loc, outT, ng.getResult(0), all);
      g.getResult(0).replaceAllUsesWith(back);
      g.erase();
    }
    // the reshapes around the flat loop folded into their neighbours (an empty
    // init collapsed, a collapse of the expansion): the forms IREE gave before
    RewritePatternSet patterns(&getContext());
    tensor::populateReassociativeReshapeFoldingPatterns(patterns);
    tensor::populateFoldTensorEmptyPatterns(patterns);
    tensor::CollapseShapeOp::getCanonicalizationPatterns(patterns, &getContext());
    tensor::ExpandShapeOp::getCanonicalizationPatterns(patterns, &getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) signalPassFailure();
  }
};

// sa-split-insert-slice-stores: a store of a chain of insert_slices -> one
// store per slice, each slice's destination stored first unless it is undefined
// (tensor.empty), in program order. A dispatch that assembles its output from
// pieces (a prefill chunk's rows, fusion_design.md §6.7) then gives the kernel
// one store per piece. IREE folds an insert_slice into its store only into an
// undefined destination (iree-org/iree#24266, #24276) and leaves such a chain
// whole; before v3.14 the local IREE patch 0005 split it the same way.
struct SplitInsertSliceStore : OpRewritePattern<IREE::TensorExt::DispatchTensorStoreOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(IREE::TensorExt::DispatchTensorStoreOp store, PatternRewriter &rewriter) const override {
    auto ins = store.getValue().getDefiningOp<tensor::InsertSliceOp>();
    if (!ins) return failure();
    SmallVector<OpFoldResult> offsets, sizes, strides;
    if (failed(affine::mergeOffsetsSizesAndStrides(rewriter, store.getLoc(), store, ins, store.getDroppedDims(),
                                                   offsets, sizes, strides)))
      return failure();
    if (!ins.getDest().getDefiningOp<tensor::EmptyOp>())
      IREE::TensorExt::DispatchTensorStoreOp::create(rewriter, store.getLoc(), ins.getDest(), store.getTarget(),
                                                     store.getTargetDims(), store.getMixedOffsets(),
                                                     store.getMixedSizes(), store.getMixedStrides());
    rewriter.replaceOpWithNewOp<IREE::TensorExt::DispatchTensorStoreOp>(store, ins.getSource(), store.getTarget(),
                                                                        store.getTargetDims(), offsets, sizes, strides);
    return success();
  }
};

struct SaSplitInsertSliceStoresPass : public PassWrapper<SaSplitInsertSliceStoresPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SaSplitInsertSliceStoresPass)
  StringRef getArgument() const override { return "sa-split-insert-slice-stores"; }
  StringRef getDescription() const override { return "Splits a store of an insert_slice chain into one store per slice"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, arith::ArithDialect, tensor::TensorDialect>();
  }
  void runOnOperation() override {
    bool any = false;
    getOperation().walk([&](IREE::TensorExt::DispatchTensorStoreOp st) {
      any |= bool(st.getValue().getDefiningOp<tensor::InsertSliceOp>());
    });
    if (!any) return;                                   // (a dispatch without such a store is left untouched)
    RewritePatternSet patterns(&getContext());
    patterns.add<SplitInsertSliceStore>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) signalPassFailure();
  }
};

}  // namespace

std::unique_ptr<Pass> createSahwFuseVePass() { return std::make_unique<SahwFuseVePass>(); }
void registerSahwFuseVePass() { PassRegistration<SahwFuseVePass>(); }
void registerSaCollapseIndexedNestsPass() { PassRegistration<SaCollapseIndexedNestsPass>(); }
void registerSaSplitInsertSliceStoresPass() { PassRegistration<SaSplitInsertSliceStoresPass>(); }

void buildSahlPipeline(OpPassManager &pm, const TargetConfig &config) {
  pm.nest<func::FuncOp>().addPass(std::make_unique<SaSplitInsertSliceStoresPass>());
  pm.nest<func::FuncOp>().addPass(std::make_unique<SaCollapseIndexedNestsPass>());
  pm.nest<func::FuncOp>().addPass(createIREEComprehensiveBufferizePass(std::nullopt, std::nullopt));
  pm.nest<func::FuncOp>().addPass(createSaToSahlPass(config));
  pm.nest<func::FuncOp>().addPass(createSahlTilePass(config));
  pm.nest<func::FuncOp>().addPass(createSahlPlanMemoryPass());
  pm.nest<func::FuncOp>().addPass(createSahlSchedulePass(config));
  pm.nest<func::FuncOp>().addPass(createSahlExpandKernelsPass(config));
  pm.addPass(createSahlToSahwPass(config));
  pm.addPass(createSahwFuseVePass());
}

}  // namespace mlir::iree_compiler::sa
