// sa preprocessing: lm_head and greedy decoding's block argmax in one dispatch
// (docs/device_argmax_design.md §3.3 C2, A3).
//
// With hf_generic's SA_ARGMAX_BLOCKS the decode functions also return, per
// block of B logits, its maximum and the index of its first occurrence
// (torch's max(dim) over the logits reshaped to [NB, B]). Dispatch formation
// makes the two-result reduction a root of its own and fuses lm_head's
// dequantizing epilogue into it: the GEMV then stores its int32 accumulators
// and the reduction's dispatch loads them back (and stores the logits). Here
// the contraction, the element-wise generics and reshapes between it and the
// reduction, the reduction and the indices' i64 -> i32 truncation are wrapped
// in one flow.dispatch.region before dispatch creation (as FormFfnRegions
// does for the FFN), so the sa backend compiles the GEMV's chunks with the
// epilogue and the block argmax on their local words.
//
// The chain, structurally:
//   - a two-result generic over [.., B] with the last loop reduced, the body
//     maximumf, cmpf ogt, select of linalg.index (isArgmaxBody);
//   - its input reached backwards through single-result element-wise generics
//     and tensor reshapes, every other operand of those independent of the
//     chain, down to an int8 x int8 -> int32 contraction of a vector LHS;
//   - the reduction's index result consumed by one element-wise generic (the
//     i64 -> i32 cast), included.
// The region is placed at its last op; the logits (an intermediate also
// returned) become a result of the region.
// Runs only when the module targets the sa device and --iree-sa-argmax is set.
#include "SAPasses.h"

#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/Flow/Transforms/RegionOpUtils.h"
#include "llvm/ADT/SetVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::sa {

namespace {

static const bool dbg = getenv("SA_ARGMAX_DEBUG") != nullptr;

// the two-result block argmax (the same body the backend's lowering takes)
bool isArgmaxReduction(linalg::GenericOp g) {
  if (g.getNumDpsInputs() != 1 || g.getNumDpsInits() != 2 || g.getNumReductionLoops() != 1 ||
      g.getIteratorTypesArray().back() != utils::IteratorType::reduction)
    return false;
  auto et = [](Value v) { return cast<ShapedType>(v.getType()).getElementType(); };
  if (!et(g.getDpsInputs()[0]).isF32() || !et(g.getDpsInits()[0]).isF32() || !et(g.getDpsInits()[1]).isInteger(64))
    return false;
  Block &b = g.getRegion().front();
  Value x = b.getArgument(0), m = b.getArgument(1), ix = b.getArgument(2);
  auto y = cast<linalg::YieldOp>(b.getTerminator());
  auto mx = y.getOperand(0).getDefiningOp<arith::MaximumFOp>();
  auto sel = y.getOperand(1).getDefiningOp<arith::SelectOp>();
  if (!mx || !sel || sel.getFalseValue() != ix) return false;
  auto c = sel.getCondition().getDefiningOp<arith::CmpFOp>();
  if (!c || c.getPredicate() != arith::CmpFPredicate::OGT || c.getLhs() != x || c.getRhs() != m) return false;
  Value t = sel.getTrueValue();
  while (Operation *d = t.getDefiningOp())
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(d)) t = d->getOperand(0);
    else break;
  auto li = t.getDefiningOp<linalg::IndexOp>();
  return li && li.getDim() == g.getNumLoops() - 1;
}

// int8 x int8 -> int32 with one reduction loop and a vector LHS (decode's lm_head)
bool isVectorContraction(linalg::GenericOp g) {
  if (g.getNumDpsInputs() != 2 || g.getNumDpsInits() != 1 || g.getNumReductionLoops() != 1) return false;
  auto et = [](Value v) { return cast<ShapedType>(v.getType()).getElementType(); };
  if (!et(g.getDpsInputs()[0]).isInteger(8) || !et(g.getDpsInputs()[1]).isInteger(8) ||
      !et(g.getDpsInits()[0]).isInteger(32))
    return false;
  auto t = dyn_cast<RankedTensorType>(g.getDpsInputs()[0].getType());
  if (!t || !t.hasStaticShape()) return false;
  for (int64_t i = 0; i + 1 < t.getRank(); ++i)
    if (t.getDimSize(i) != 1) return false;
  return true;
}

bool isElementwise(linalg::GenericOp g) {
  return g.getNumDpsInits() == 1 && g->getNumResults() == 1 && g.getNumReductionLoops() == 0;
}

struct FormArgmaxRegionsPass : public PassWrapper<FormArgmaxRegionsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormArgmaxRegionsPass)

  FormArgmaxRegionsPass() = default;
  FormArgmaxRegionsPass(const FormArgmaxRegionsPass &other) : PassWrapper(other) {}

  StringRef getArgument() const override { return "iree-sa-form-argmax-regions"; }
  StringRef getDescription() const override {
    return "Wraps decode's lm_head (the GEMV, its epilogue) and the block argmax in one dispatch region";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<IREE::Flow::FlowDialect, linalg::LinalgDialect, tensor::TensorDialect>();
  }

  // the chain ending in the reduction am (nullopt: none)
  std::optional<SmallVector<Operation *>> chainOf(linalg::GenericOp am) {
    Block *blk = am->getBlock();
    llvm::SetVector<Operation *> s;
    s.insert(am);
    // backwards from the input: element-wise generics and reshapes down to the contraction
    Value v = am.getDpsInputs()[0];
    linalg::GenericOp con;
    for (int steps = 0; steps < 16 && !con; ++steps) {
      Operation *d = v.getDefiningOp();
      if (!d || d->getBlock() != blk) return std::nullopt;
      if (auto g = dyn_cast<linalg::GenericOp>(d)) {
        if (isVectorContraction(g)) {
          con = g;
          s.insert(g);
          break;
        }
        if (!isElementwise(g)) return std::nullopt;
        s.insert(g);
        // the chain goes through the one input of the result's shape, read element by
        // element, that a generic or a reshape computes (the others: the column
        // scales, globals; the scalars)
        Value next;
        auto outShape = cast<ShapedType>(g.getDpsInits()[0].getType()).getShape();
        for (OpOperand *in : g.getDpsInputOperands()) {
          Operation *p = in->get().getDefiningOp();
          // (a reshape of a global, the expanded column scales, is not the chain)
          bool reshapeOfChain = isa_and_nonnull<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(p) &&
                                p->getOperand(0).getDefiningOp<linalg::GenericOp>();
          bool chainy = p && p->getBlock() == blk && (isa<linalg::GenericOp>(p) || reshapeOfChain) &&
                        g.getMatchingIndexingMap(in).isIdentity() &&
                        cast<ShapedType>(in->get().getType()).getShape() == outShape;
          if (!chainy) continue;
          if (next) return std::nullopt;
          next = in->get();
        }
        if (!next) return std::nullopt;
        v = next;
      } else if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(d)) {
        s.insert(d);
        v = d->getOperand(0);
      } else {
        if (dbg) llvm::errs() << "argmax: chain stops at " << *d << "\n";
        return std::nullopt;
      }
    }
    if (!con) return std::nullopt;
    // the indices' cast
    for (Operation *u : am->getResult(1).getUsers()) {
      auto g = dyn_cast<linalg::GenericOp>(u);
      if (!g || !isElementwise(g) || g.getNumDpsInputs() != 1) return std::nullopt;
      s.insert(g);
    }
    SmallVector<Operation *> ops(s.begin(), s.end());
    llvm::sort(ops, [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
    Operation *root = ops.back();
    for (Operation *o : ops) {
      for (Value x : o->getOperands())
        if (Operation *d = x.getDefiningOp(); d && d->getBlock() == blk && !s.contains(d) && !d->isBeforeInBlock(root) &&
                                              d != root) {
          if (dbg) llvm::errs() << "argmax: operand defined after the region: " << *d << "\n";
          return std::nullopt;
        }
      for (Value r : o->getResults())
        for (Operation *u : r.getUsers()) {
          if (s.contains(u) || u->getBlock() != blk || root->isBeforeInBlock(u)) continue;
          // the logits' reshape for the function's result: moved after the region
          bool movable = isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(u) &&
                         llvm::all_of(u->getUsers(), [&](Operation *w) { return root->isBeforeInBlock(w); });
          if (!movable) {
            if (dbg) llvm::errs() << "argmax: a use before the region: " << *u << "\n";
            return std::nullopt;
          }
          toMove.insert(u);
        }
    }
    return ops;
  }

  // The epilogue in the GEMV's layout: torch's logits are 1-D, so the chain is
  //   acc [N / D, D] -> collapse [N] -> element-wise generics over [N] -> expand [NB, B]
  // and inside a region formed here no reshape propagation moves the collapse
  // past the epilogue (as dispatch creation does for an unfused lm_head, whose
  // epilogue then reads the accumulator [N / D, D]: the backend's linear
  // kernel). Here each generic gets a copy over [N / D, D] (its [N] inputs
  // expanded, its scalars as they are), the reduction reads the collapse of
  // the last one, the other users of the 1-D values their collapses.
  bool unflatten(linalg::GenericOp am) {
    auto ex = am.getDpsInputs()[0].getDefiningOp<tensor::ExpandShapeOp>();
    if (!ex || ex.getSrcType().getRank() != 1) return false;
    SmallVector<linalg::GenericOp> gs;
    Value v = ex.getSrc();
    tensor::CollapseShapeOp co;
    for (int steps = 0; steps < 16; ++steps) {
      if ((co = v.getDefiningOp<tensor::CollapseShapeOp>())) break;
      auto g = v.getDefiningOp<linalg::GenericOp>();
      if (!g || !isElementwise(g) || g.getNumLoops() != 1 || !g.getRegion().front().getOps<linalg::IndexOp>().empty())
        return false;
      Value next;
      for (OpOperand *in : g.getDpsInputOperands()) {
        AffineMap m = g.getMatchingIndexingMap(in);
        if (m.getNumResults() == 0) continue;
        if (!m.isIdentity()) return false;
        Operation *p = in->get().getDefiningOp();
        if (p && isa<linalg::GenericOp, tensor::CollapseShapeOp>(p) && p->getBlock() == am->getBlock()) {
          if (next) return false;
          next = in->get();
        }
      }
      if (!next) return false;
      gs.push_back(g);
      v = next;
    }
    if (!co || co.getSrcType().getRank() != 2 || gs.empty()) return false;
    auto con = co.getSrc().getDefiningOp<linalg::GenericOp>();
    if (!con || !isVectorContraction(con)) return false;
    auto shape2 = co.getSrcType().getShape();
    std::reverse(gs.begin(), gs.end());            // (from the contraction on)
    MLIRContext *ctx = am.getContext();
    OpBuilder b(ctx);
    b.setInsertionPointAfter(gs.back());           // (before every user of the last 1-D value)
    Location loc = ex.getLoc();
    SmallVector<ReassociationIndices> re = {{0, 1}};
    AffineMap id2 = AffineMap::getMultiDimIdentityMap(2, ctx), sc2 = AffineMap::get(2, 0, {}, ctx);
    Value cur1 = co.getResult(), cur2 = co.getSrc();
    SmallVector<std::pair<Value, Value>> flat;      // (the 1-D value, its 2-D copy)
    for (linalg::GenericOp g : gs) {
      SmallVector<Value> ins;
      SmallVector<AffineMap> maps;
      for (OpOperand *in : g.getDpsInputOperands()) {
        AffineMap m = g.getMatchingIndexingMap(in);
        if (m.getNumResults() == 0) {
          ins.push_back(in->get());
          maps.push_back(sc2);
        } else if (in->get() == cur1) {
          ins.push_back(cur2);
          maps.push_back(id2);
        } else {
          auto t = cast<RankedTensorType>(in->get().getType());
          auto t2 = RankedTensorType::get(shape2, t.getElementType());
          ins.push_back(tensor::ExpandShapeOp::create(b, loc, t2, in->get(), re));
          maps.push_back(id2);
        }
      }
      Type oet = cast<ShapedType>(g.getDpsInits()[0].getType()).getElementType();
      Value init = tensor::EmptyOp::create(b, loc, shape2, oet);
      maps.push_back(id2);
      auto g2 = linalg::GenericOp::create(b, loc, TypeRange{init.getType()}, ins, ValueRange{init}, maps,
                                          SmallVector<utils::IteratorType>(2, utils::IteratorType::parallel));
      IRMapping map;
      g.getRegion().cloneInto(&g2.getRegion(), map);
      cur1 = g->getResult(0);
      cur2 = g2->getResult(0);
      flat.push_back({cur1, cur2});
    }
    // the users outside the chain: the collapses of the copies
    for (auto [v1, v2] : flat)
      if (llvm::any_of(v1.getUsers(), [&](Operation *u) { return !llvm::is_contained(gs, u); }))
        v1.replaceUsesWithIf(tensor::CollapseShapeOp::create(b, loc, v2, re).getResult(), [&](OpOperand &u) {
          return !llvm::is_contained(gs, u.getOwner());
        });
    for (auto it = gs.rbegin(); it != gs.rend(); ++it)
      if ((*it)->use_empty()) (*it)->erase();
    if (co->use_empty()) co->erase();
    return true;
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!force && !targetsSA(module)) return;
    SmallVector<SmallVector<Operation *>> chains;
    SmallVector<linalg::GenericOp> ams;
    module.walk([&](linalg::GenericOp g) {
      if (!g->getParentOfType<IREE::Flow::DispatchRegionOp>() && isArgmaxReduction(g)) ams.push_back(g);
    });
    for (linalg::GenericOp g : ams) {
      bool un = unflatten(g);
      if (dbg) llvm::errs() << "argmax: epilogue in the GEMV's layout " << un << "\n";
      auto ch = chainOf(g);
      if (dbg) llvm::errs() << "argmax: reduction " << g.getLoc() << (ch ? " wrapped" : " left") << "\n";
      if (ch) {
        for (Operation *u : toMove) u->moveAfter(ch->back());
        chains.push_back(*ch);
      }
      toMove.clear();
    }
    IRRewriter rw(&getContext());
    for (auto &ops : chains) {
      Operation *root = ops.back();
      rw.setInsertionPoint(root);
      auto region = IREE::Flow::wrapOpInDispatchRegion(rw, root);
      if (failed(region)) return signalPassFailure();
      ops.pop_back();
      if (!ops.empty() && failed(IREE::Flow::movePrecedingOpsIntoDispatchRegion(rw, ops, *region)))
        return signalPassFailure();
    }
    if (report) llvm::errs() << "sa form-argmax-regions: " << chains.size() << " lm_head argmax chains\n";
  }

  llvm::SetVector<Operation *> toMove;            // (chainOf: uses to move after the region's place)
  Option<bool> force{*this, "force", llvm::cl::desc("Run without an sa device target (tests)"), llvm::cl::init(false)};
  Option<bool> report{*this, "report", llvm::cl::desc("Print how many chains were wrapped"), llvm::cl::init(false)};
};

}  // namespace

std::unique_ptr<Pass> createFormArgmaxRegionsPass() { return std::make_unique<FormArgmaxRegionsPass>(); }

void registerFormArgmaxRegionsPass() { PassRegistration<FormArgmaxRegionsPass>(); }

}  // namespace mlir::iree_compiler::sa
