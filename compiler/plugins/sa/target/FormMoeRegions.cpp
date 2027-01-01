// sa preprocessing: an MoE router's Top-k in a dispatch region of its own
// (docs/moe_native_lowering_design.md §5.2, §23). A Torch sort's k-element
// prefix becomes an iree_linalg_ext.topk (i32 ids; the ids read as indices, the
// expert slices' offsets, read the i32 ids: readIdsAsI32), and a descending
// f32 Top-k (k <= kMaxK) of a statically shaped router projection of
// kMinExperts..kMaxExperts experts is wrapped in a region; sa-to-sahl makes it
// sahl.topk, which runs as RISC-V code only.
// The experts' FFNs need no regions here: their slices of the packed tables
// (PackLinearWeights) stay in the consuming dispatches.
//
// iree-sa-isolate-moe-experts (after FormFfnRegions): with k > 2, IREE's
// elementwise fusion merges the k experts' down-projection epilogues (i32 to
// f32, the row scales selected by id, s_x, the routing weight) and their sum
// into one dispatch, three or more bindings per expert: beyond the 15 BASE
// registers at k = 8. A util.optimization_barrier on each expert's term (the
// end of its epilogue, before the sum) keeps the epilogue with its contraction
// (FormDispatchRegions fuses it there as a consumer) and leaves the sum one
// f32 vector per expert (docs/moe_native_lowering_design.md §23). Top-2 keeps
// the dispatches of before. The barriers carry sa.moe.isolate, and
// iree-sa-drop-moe-isolation removes them once the dispatch regions are
// formed: left to Stream, each split the command buffer (§24).
#include "SAPasses.h"

#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/Flow/Transforms/RegionOpUtils.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallBitVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include <cstdint>
#include <limits>

namespace mlir::iree_compiler::sa {
namespace {

constexpr int64_t kMinExperts = 4, kMaxExperts = 64, kMaxK = 16;
// rows of one Top-k: decode's 1, a prefill chunk's M (docs/moe_prefill_design.md G2)
constexpr int64_t kMaxRows = 64;

bool comesFromProjection(Value value, llvm::DenseSet<Operation *> &seen, unsigned depth = 0) {
  Operation *op = value.getDefiningOp();
  if (!op || depth > 8 || !seen.insert(op).second) return false;
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
    if (linalgOp.getNumReductionLoops() == 1 && linalgOp.getNumDpsInputs() >= 2) return true;
    if (linalgOp.getNumReductionLoops() != 0) return false;
    for (Value input : linalgOp.getDpsInputs())
      if (comesFromProjection(input, seen, depth + 1)) return true;
    return false;
  }
  if (!isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp, tensor::CastOp>(op)) return false;
  return comesFromProjection(op->getOperand(0), seen, depth + 1);
}

bool hasTopkInitialization(IREE::LinalgExt::TopkOp topk) {
  auto valuesFill = topk.getOutputValues().getDefiningOp<linalg::FillOp>();
  auto indicesFill = topk.getOutputIndices().getDefiningOp<linalg::FillOp>();
  if (!valuesFill || !indicesFill) return false;
  auto valuesConstant = valuesFill.getDpsInputs()[0].getDefiningOp<arith::ConstantOp>();
  auto indicesConstant = indicesFill.getDpsInputs()[0].getDefiningOp<arith::ConstantOp>();
  if (!valuesConstant || !indicesConstant) return false;
  auto value = dyn_cast<FloatAttr>(valuesConstant.getValue());
  auto index = dyn_cast<IntegerAttr>(indicesConstant.getValue());
  return value && value.getValue().isInfinity() && value.getValue().isNegative() &&
         index && index.getValue().getSExtValue() == 0x7fffffff;
}

bool isIotaIndices(Value value) {
  auto generic = value.getDefiningOp<linalg::GenericOp>();
  if (!generic)
    if (auto expand = value.getDefiningOp<tensor::ExpandShapeOp>())
      generic = expand.getSrc().getDefiningOp<linalg::GenericOp>();
  if (!generic || generic.getNumDpsInputs() || generic.getNumDpsInits() != 1 ||
      generic.getNumLoops() != generic.getNumParallelLoops() ||
      (generic.getNumLoops() != 1 && generic.getNumLoops() != 2) ||
      !generic.getIndexingMapsArray().front().isIdentity())
    return false;
  auto yield = dyn_cast<linalg::YieldOp>(generic.getRegion().front().getTerminator());
  auto cast = yield && yield.getValues().size() == 1
                  ? yield.getValues()[0].getDefiningOp<arith::IndexCastOp>() : arith::IndexCastOp();
  auto index = cast ? cast.getIn().getDefiningOp<linalg::IndexOp>() : linalg::IndexOp();
  return cast && cast.getType().isInteger(64) &&
         index && index.getDim() == generic.getNumLoops() - 1;
}

// The sorted tensor's only use, a prefix [rows, k] slice (or [k] of one row); k from it
tensor::ExtractSliceOp topkPrefixSlice(Value sorted, int64_t rows, int64_t &k) {
  if (!sorted.hasOneUse()) return {};
  auto slice = dyn_cast<tensor::ExtractSliceOp>(*sorted.user_begin());
  if (!slice || slice.getStaticOffsets() != ArrayRef<int64_t>({0, 0}) ||
      slice.getStaticSizes().size() != 2 || slice.getStaticSizes()[0] != rows ||
      slice.getStaticStrides() != ArrayRef<int64_t>({1, 1}))
    return {};
  k = slice.getStaticSizes()[1];
  auto type = dyn_cast<RankedTensorType>(slice.getType());
  return type && ((type.getRank() == 1 && rows == 1 && type.getDimSize(0) == k) ||
                  (type.getRank() == 2 && type.getShape() == ArrayRef<int64_t>({rows, k})))
             ? slice : tensor::ExtractSliceOp();
}

// The view chain from |ids64| = extsi(|ids32|) to |v| (extract_slice,
// collapse_shape, expand_shape), rebuilt on the i32 ids; null if |v| is not
// such a view.
Value rebuildOnI32(OpBuilder &b, Value v, Value ids64, Value ids32, unsigned depth = 0) {
  if (v == ids64) return ids32;
  Operation *def = v.getDefiningOp();
  if (!def || depth > 8) return {};
  auto as32 = [&](Type t) { return cast<RankedTensorType>(t).clone(b.getI32Type()); };
  if (auto sl = dyn_cast<tensor::ExtractSliceOp>(def)) {
    Value src = rebuildOnI32(b, sl.getSource(), ids64, ids32, depth + 1);
    if (!src) return {};
    b.setInsertionPointAfter(sl);
    return tensor::ExtractSliceOp::create(b, sl.getLoc(), as32(sl.getType()), src, sl.getMixedOffsets(),
                                          sl.getMixedSizes(), sl.getMixedStrides());
  }
  if (auto cs = dyn_cast<tensor::CollapseShapeOp>(def)) {
    Value src = rebuildOnI32(b, cs.getSrc(), ids64, ids32, depth + 1);
    if (!src) return {};
    b.setInsertionPointAfter(cs);
    return tensor::CollapseShapeOp::create(b, cs.getLoc(), as32(cs.getType()), src, cs.getReassociationIndices());
  }
  if (auto es = dyn_cast<tensor::ExpandShapeOp>(def)) {
    Value src = rebuildOnI32(b, es.getSrc(), ids64, ids32, depth + 1);
    if (!src || !cast<RankedTensorType>(es.getType()).hasStaticShape()) return {};
    b.setInsertionPointAfter(es);
    return tensor::ExpandShapeOp::create(b, es.getLoc(), as32(es.getType()), src, es.getReassociationIndices());
  }
  return {};
}

// The expert ids are extended back to the sort's i64 for the graph after the
// Top-k. An id read as an index (tensor.extract + index_cast: the expert
// slices, docs/moe_native_lowering_design.md §5.1) reads the i32 id instead,
// index_cast(extsi(x)) = index_cast(x): no dispatch of its own for the
// extension. Returns the number of ids so read.
unsigned readIdsAsI32(IRRewriter &rewriter, arith::ExtSIOp ext) {
  Value ids64 = ext.getResult(), ids32 = ext.getIn();
  SmallVector<tensor::ExtractOp> reads;
  SmallVector<Value> work = {ids64};
  for (unsigned i = 0; i < work.size() && i < 64; ++i)
    for (Operation *u : work[i].getUsers()) {
      if (auto ex = dyn_cast<tensor::ExtractOp>(u)) reads.push_back(ex);
      else if (isa<tensor::ExtractSliceOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp>(u))
        work.push_back(u->getResult(0));
    }
  unsigned n = 0;
  for (tensor::ExtractOp ex : reads) {
    SmallVector<arith::IndexCastOp> casts;
    for (Operation *u : ex->getUsers())
      if (auto c = dyn_cast<arith::IndexCastOp>(u)) casts.push_back(c);
    if (casts.empty()) continue;
    OpBuilder b(ex);
    Value src = rebuildOnI32(b, ex.getTensor(), ids64, ids32);
    if (!src) continue;
    b.setInsertionPoint(ex);
    Value id = tensor::ExtractOp::create(b, ex.getLoc(), src, ex.getIndices());
    for (arith::IndexCastOp c : casts) {
      rewriter.setInsertionPoint(c);
      rewriter.replaceOpWithNewOp<arith::IndexCastOp>(c, c.getType(), id);
    }
    if (ex->use_empty()) rewriter.eraseOp(ex);
    ++n;
  }
  return n;
}

// A descending sort's comparator over (score, id) pairs, in one of two forms:
//   cmpf oge %s0, %s1                                       (ties unordered)
//   %a = cmpf oge %s0, %s1; %b = cmpf oge %s1, %s0; %n = xori %a, %b;
//   %i = cmpi slt %id0, %id1; select %n, %a, %i              (stable: ties by id)
// The Top-k that replaces the sort keeps the earlier candidate on a tie (OGT),
// the stable order, which is also one of the unordered form's orders.
static bool isDescendingComparator(Block &cmp) {
  if (cmp.getNumArguments() != 4) return false;
  Value s0 = cmp.getArgument(0), s1 = cmp.getArgument(1), id0 = cmp.getArgument(2), id1 = cmp.getArgument(3);
  auto yield = dyn_cast<IREE::LinalgExt::YieldOp>(cmp.getTerminator());
  if (!yield || yield.getNumOperands() != 1) return false;
  auto isOge = [](Value v, Value l, Value r) {
    auto c = v.getDefiningOp<arith::CmpFOp>();
    return c && c.getPredicate() == arith::CmpFPredicate::OGE && c.getLhs() == l && c.getRhs() == r;
  };
  Value res = yield.getOperand(0);
  if (cmp.getOperations().size() == 2) return isOge(res, s0, s1);
  if (cmp.getOperations().size() != 6) return false;
  auto sel = res.getDefiningOp<arith::SelectOp>();
  if (!sel || !isOge(sel.getTrueValue(), s0, s1)) return false;
  auto x = sel.getCondition().getDefiningOp<arith::XOrIOp>();
  if (!x) return false;
  Value a = sel.getTrueValue();
  bool ordered = (x.getLhs() == a && isOge(x.getRhs(), s1, s0)) || (x.getRhs() == a && isOge(x.getLhs(), s1, s0));
  auto ic = sel.getFalseValue().getDefiningOp<arith::CmpIOp>();
  return ordered && ic && ic.getPredicate() == arith::CmpIPredicate::slt && ic.getLhs() == id0 && ic.getRhs() == id1;
}

bool rewriteTorchTopkSort(IREE::LinalgExt::SortOp sort, IRRewriter &rewriter) {
  if (sort.getNumResults() != 2 || sort.getDimension() != 1) return false;
  // The data to sort are the ins (since iree-org/iree#24658); the outs are
  // inits the sort overwrites whole.
  if (sort.getInputs().size() != 2 || sort.getOutputs().size() != 2) return false;
  Value scores = sort.getInputs()[0], ids = sort.getInputs()[1];
  auto scoresType = dyn_cast<RankedTensorType>(scores.getType());
  auto idsType = dyn_cast<RankedTensorType>(ids.getType());
  if (!scoresType || !idsType || !scoresType.hasStaticShape() || !idsType.hasStaticShape() ||
      scoresType.getRank() != 2 || idsType.getRank() != 2 ||
      scoresType.getDimSize(0) < 1 || scoresType.getDimSize(0) > kMaxRows ||
      idsType.getShape() != scoresType.getShape() ||
      !scoresType.getElementType().isF32() || !idsType.getElementType().isInteger(64))
    return false;
  int64_t rows = scoresType.getDimSize(0), experts = scoresType.getDimSize(1);
  if (experts < kMinExperts || experts > kMaxExperts || !isIotaIndices(ids)) return false;
  llvm::DenseSet<Operation *> seen;
  if (!comesFromProjection(scores, seen)) return false;
  int64_t k = 0, kIds = 0;
  auto valueSlice = topkPrefixSlice(sort.getResult(0), rows, k);
  auto indexSlice = topkPrefixSlice(sort.getResult(1), rows, kIds);
  if (!valueSlice || !indexSlice || k != kIds || k < 1 || k >= experts || k > kMaxK) return false;
  if (!isDescendingComparator(sort.getRegion().front())) return false;

  rewriter.setInsertionPoint(sort);
  auto loc = sort.getLoc();
  auto f32 = rewriter.getF32Type();
  auto i32 = rewriter.getI32Type();
  auto valuesType = RankedTensorType::get({rows, k}, f32);
  auto indicesType = RankedTensorType::get({rows, k}, i32);
  Value negInf = arith::ConstantFloatOp::create(rewriter, loc,
      f32, APFloat(-std::numeric_limits<float>::infinity()));
  Value maxIndex = arith::ConstantIntOp::create(rewriter, loc, INT32_MAX, 32);
  Value emptyValues = tensor::EmptyOp::create(rewriter, loc, valuesType.getShape(), f32);
  Value emptyIndices = tensor::EmptyOp::create(rewriter, loc, indicesType.getShape(), i32);
  Value initValues = linalg::FillOp::create(rewriter, loc, negInf, emptyValues).getResult(0);
  Value initIndices = linalg::FillOp::create(rewriter, loc, maxIndex, emptyIndices).getResult(0);
  auto topk = IREE::LinalgExt::TopkOp::create(rewriter, loc, TypeRange{valuesType, indicesType},
      scores, Value(), initValues, initIndices, 1);
  Block *body = rewriter.createBlock(&topk.getRegion(), {}, {f32, f32}, {loc, loc});
  rewriter.setInsertionPointToEnd(body);
  Value greater = arith::CmpFOp::create(rewriter, loc, arith::CmpFPredicate::OGT,
                                        body->getArgument(0), body->getArgument(1));
  IREE::LinalgExt::YieldOp::create(rewriter, loc, greater);
  rewriter.setInsertionPointAfter(topk);
  SmallVector<ReassociationIndices> reassociation{{0, 1}};
  Value valuesK = topk.getResult(0);
  auto indices64Type = RankedTensorType::get({rows, k}, rewriter.getI64Type());
  auto ext = arith::ExtSIOp::create(rewriter, loc, indices64Type, topk.getResult(1));
  Value idsK = ext;
  if (cast<RankedTensorType>(valueSlice.getType()).getRank() == 1)
    valuesK = tensor::CollapseShapeOp::create(rewriter, loc, valueSlice.getType(),
                                               valuesK, reassociation);
  if (cast<RankedTensorType>(indexSlice.getType()).getRank() == 1)
    idsK = tensor::CollapseShapeOp::create(rewriter, loc, indexSlice.getType(),
                                            idsK, reassociation);
  rewriter.replaceOp(valueSlice, valuesK);
  rewriter.replaceOp(indexSlice, idsK);
  rewriter.eraseOp(sort);
  readIdsAsI32(rewriter, ext);
  return true;
}

// (experts, k) of a router's Top-k
std::optional<std::pair<int64_t, int64_t>> routerExperts(IREE::LinalgExt::TopkOp topk) {
  if (topk.getIndices()) return std::nullopt;
  auto scores = dyn_cast<RankedTensorType>(topk.getValues().getType());
  auto values = dyn_cast<RankedTensorType>(topk.getOutputValues().getType());
  auto indices = dyn_cast<RankedTensorType>(topk.getOutputIndices().getType());
  if (!scores || !values || !indices || !scores.hasStaticShape() ||
      !values.hasStaticShape() || !indices.hasStaticShape() ||
      !scores.getElementType().isF32() || !values.getElementType().isF32() ||
      !indices.getElementType().isInteger(32) || scores.getRank() != 2 ||
      values.getRank() != 2 || indices.getRank() != 2 ||
      scores.getDimSize(0) < 1 || scores.getDimSize(0) > kMaxRows ||
      values.getDimSize(0) != scores.getDimSize(0) ||
      indices.getDimSize(0) != scores.getDimSize(0) || topk.getDimension() != 1 ||
      values.getDimSize(1) != indices.getDimSize(1))
    return std::nullopt;
  int64_t experts = scores.getDimSize(1), k = values.getDimSize(1);
  if (experts < kMinExperts || experts > kMaxExperts || k < 1 || k >= experts || k > kMaxK) return std::nullopt;
  // Top-K's scalar implementation reads both output buffers before inserting
  // each candidate. Only the descending sentinel initialization is safe to
  // replace with a fresh Top-k selection.
  if (!hasTopkInitialization(topk)) return std::nullopt;
  // This must be the router projection, rather than an unrelated top-k.
  llvm::DenseSet<Operation *> seen;
  if (!comesFromProjection(topk.getValues(), seen)) return std::nullopt;
  Block &comparator = topk.getRegion().front();
  if (comparator.getOperations().size() != 2) return std::nullopt;
  auto cmp = dyn_cast<arith::CmpFOp>(comparator.front());
  if (!cmp || cmp.getPredicate() != arith::CmpFPredicate::OGT ||
      cmp.getLhs() != comparator.getArgument(0) ||
      cmp.getRhs() != comparator.getArgument(1))
    return std::nullopt;
  return std::make_pair(experts, k);
}

struct FormMoeRegionsPass : public PassWrapper<FormMoeRegionsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormMoeRegionsPass)

  FormMoeRegionsPass() = default;
  explicit FormMoeRegionsPass(bool enabled) { this->enabled = enabled; }
  FormMoeRegionsPass(const FormMoeRegionsPass &other) : PassWrapper(other) {}

  StringRef getArgument() const override { return "iree-sa-form-moe-regions"; }
  StringRef getDescription() const override {
    return "Recognizes a top-k MoE router (one row or a chunk's rows) and forms its dispatch region";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<IREE::Flow::FlowDialect, IREE::LinalgExt::IREELinalgExtDialect>();
  }

  void runOnOperation() override {
    if (!enabled || (!force && !targetsSA(getOperation()))) return;
    IRRewriter rewriter(&getContext());
    SmallVector<IREE::LinalgExt::SortOp> sorts;
    getOperation()->walk([&](IREE::LinalgExt::SortOp sort) { sorts.push_back(sort); });
    unsigned convertedSorts = 0;
    for (auto sort : sorts) convertedSorts += rewriteTorchTopkSort(sort, rewriter);
    SmallVector<std::tuple<IREE::LinalgExt::TopkOp, int64_t, int64_t>> matches;
    getOperation()->walk([&](IREE::LinalgExt::TopkOp topk) {
      if (auto ek = routerExperts(topk)) matches.emplace_back(topk, ek->first, ek->second);
    });
    for (auto [topk, experts, k] : matches) {
      topk->setAttr("sa.moe.experts", rewriter.getI64IntegerAttr(experts));
      topk->setAttr("sa.moe.top_k", rewriter.getI64IntegerAttr(k));
      rewriter.setInsertionPoint(topk);
      auto region = IREE::Flow::wrapOpInDispatchRegion(rewriter, topk);
      if (failed(region)) return signalPassFailure();
      // M rows (a prefill chunk, docs/moe_prefill_design.md G2): the ids' extension
      // to i64 in the region too, the core writing them as i64: else IREE splits it
      // into scalar dispatches per gathered id, each on the host
      int64_t rows = cast<RankedTensorType>(topk.getValues().getType()).getDimSize(0);
      if (rows > 1) {
        for (Operation *u : llvm::to_vector((*region)->getResult(1).getUsers()))
          if (auto ext = dyn_cast<arith::ExtSIOp>(u); ext &&
              cast<RankedTensorType>(ext.getType()).getElementType().isInteger(64)) {
            auto moved = IREE::Flow::moveFollowingOpIntoDispatchRegion(rewriter, ext, *region);
            if (failed(moved)) return signalPassFailure();
            region = moved;
          }
      }
      (*region)->setAttr("sa.moe.experts", rewriter.getI64IntegerAttr(experts));
      (*region)->setAttr("sa.moe.top_k", rewriter.getI64IntegerAttr(k));
      (*region)->setAttr("sa.moe.kind", rewriter.getStringAttr("topk"));
    }
    if (report)
      llvm::errs() << "sa form-moe-regions: " << matches.size() << " top-k router regions ("
                   << convertedSorts << " Torch sort prefixes)\n";
  }

  Option<bool> enabled{*this, "enabled", llvm::cl::desc("Form MoE router regions"), llvm::cl::init(true)};
  Option<bool> force{*this, "force", llvm::cl::desc("Run without an sa device target (tests)"), llvm::cl::init(false)};
  Option<bool> report{*this, "report", llvm::cl::desc("Print the recognized region count"), llvm::cl::init(false)};
};

// int8 x int8 -> int32 with one reduction loop (FormFfnRegions' contractions)
bool isInt8Contraction(Operation *op) {
  auto g = dyn_cast_or_null<linalg::GenericOp>(op);
  if (!g || g.getNumDpsInputs() != 2 || g.getNumDpsInits() != 1 || g.getNumReductionLoops() != 1) return false;
  auto et = [](Value v) { return cast<ShapedType>(v.getType()).getElementType(); };
  return et(g.getDpsInputs()[0]).isInteger(8) && et(g.getDpsInputs()[1]).isInteger(8) &&
         et(g.getDpsInits()[0]).isInteger(32);
}

// an expert's weights: a slice of a packed table at a dynamic offset (the id)
bool isExpertSlice(Value w) {
  auto sl = w.getDefiningOp<tensor::ExtractSliceOp>();
  return sl && !sl.getOffsets().empty();
}

// v depends on an int8 contraction outside the dispatch regions (bounded
// search through the producers in the block; regions and other blocks end it)
bool dependsOnContraction(Value v, Block *blk, llvm::DenseSet<Operation *> &seen, unsigned depth = 0) {
  Operation *d = v.getDefiningOp();
  if (!d || d->getBlock() != blk || depth > 24 || isa<IREE::Flow::DispatchRegionOp>(d) || !seen.insert(d).second)
    return false;
  if (isInt8Contraction(d)) return true;
  for (Value o : d->getOperands())
    if (dependsOnContraction(o, blk, seen, depth + 1)) return true;
  return false;
}

struct IsolateMoeExpertsPass : public PassWrapper<IsolateMoeExpertsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(IsolateMoeExpertsPass)

  IsolateMoeExpertsPass() = default;
  IsolateMoeExpertsPass(const IsolateMoeExpertsPass &other) : PassWrapper(other) {}

  StringRef getArgument() const override { return "iree-sa-isolate-moe-experts"; }
  StringRef getDescription() const override {
    return "Keeps each MoE expert's down-projection epilogue in its own dispatch (Top-k, k > 2)";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<IREE::Util::UtilDialect>();
  }

  void runOnOperation() override {
    if (!force && !targetsSA(getOperation())) return;
    unsigned n = 0;
    getOperation()->walk([&](Block *blk) {
      bool topkOver2 = llvm::any_of(*blk, [](Operation &op) {
        auto k = op.getAttrOfType<IntegerAttr>("sa.moe.top_k");
        return isa<IREE::Flow::DispatchRegionOp>(op) && k && k.getInt() > 2;
      });
      if (!topkOver2) return;
      SmallVector<Value> ends;
      for (Operation &op : *blk) {
        if (!isInt8Contraction(&op) || !isExpertSlice(op.getOperand(1))) continue;
        Value v = op.getResult(0);
        while (v.hasOneUse()) {
          Operation *u = *v.user_begin();
          if (u->getBlock() != blk || u->getNumResults() != 1) break;
          auto g = dyn_cast<linalg::GenericOp>(u);
          if (!(g && g.getNumLoops() == g.getNumParallelLoops()) &&
              !isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(u))
            break;
          // the sum with another expert's term: the term ends before it
          bool other = llvm::any_of(u->getOperands(), [&](Value o) {
            llvm::DenseSet<Operation *> seen;
            return o != v && dependsOnContraction(o, blk, seen);
          });
          if (other) break;
          v = u->getResult(0);
        }
        if (v != op.getResult(0)) ends.push_back(v);
      }
      for (Value v : ends) {
        OpBuilder b(v.getContext());
        b.setInsertionPointAfterValue(v);
        auto barrier = IREE::Util::OptimizationBarrierOp::create(b, v.getLoc(), ValueRange{v});
        barrier->setAttr("sa.moe.isolate", b.getUnitAttr());
        v.replaceAllUsesExcept(barrier.getResult(0), barrier);
        ++n;
      }
    });
    if (report) llvm::errs() << "sa isolate-moe-experts: " << n << " expert terms\n";
  }

  Option<bool> force{*this, "force", llvm::cl::desc("Run without an sa device target (tests)"), llvm::cl::init(false)};
  Option<bool> report{*this, "report", llvm::cl::desc("Print the isolated term count"), llvm::cl::init(false)};
};

} // namespace

std::unique_ptr<Pass> createFormMoeRegionsPass(bool enabled) { return std::make_unique<FormMoeRegionsPass>(enabled); }
void registerFormMoeRegionsPass() { PassRegistration<FormMoeRegionsPass>(); }
std::unique_ptr<Pass> createIsolateMoeExpertsPass() { return std::make_unique<IsolateMoeExpertsPass>(); }
void registerIsolateMoeExpertsPass() { PassRegistration<IsolateMoeExpertsPass>(); }

namespace {
struct DropMoeIsolationPass : public PassWrapper<DropMoeIsolationPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DropMoeIsolationPass)
  StringRef getArgument() const override { return "iree-sa-drop-moe-isolation"; }
  StringRef getDescription() const override {
    return "Removes iree-sa-isolate-moe-experts' barriers once the dispatch regions are formed";
  }
  void runOnOperation() override {
    SmallVector<IREE::Util::OptimizationBarrierOp> barriers;
    getOperation()->walk([&](IREE::Util::OptimizationBarrierOp op) {
      if (op->hasAttr("sa.moe.isolate")) barriers.push_back(op);
    });
    for (auto op : barriers) {
      op->replaceAllUsesWith(op->getOperands());
      op->erase();
    }
  }
};
} // namespace

// iree-sa-fuse-moe-experts (after FormFfnRegions, before
// iree-sa-isolate-moe-experts, which then sees prefill's experts only;
// docs/moe_small_items_design.md §3.2): one
// dispatch region per decode MoE layer for everything that depends on its
// Top-k: the softmax of the k values, the k experts' FFN regions (inlined),
// their down projections with their epilogues, the sum of the terms and what
// follows it on a single-use chain (the residual). The intermediates are then
// internal to the dispatch and the bindings are the tables and vectors.
namespace {
// a zero-result generic that only asserts (the frontend's shape checks)
bool isAssertOnly(Operation *op) {
  auto g = dyn_cast<linalg::GenericOp>(op);
  return g && g->getNumResults() == 0;
}

struct FuseMoeExpertsPass : public PassWrapper<FuseMoeExpertsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseMoeExpertsPass)
  FuseMoeExpertsPass() = default;
  FuseMoeExpertsPass(const FuseMoeExpertsPass &other) : PassWrapper(other) {}
  StringRef getArgument() const override { return "iree-sa-fuse-moe-experts"; }
  StringRef getDescription() const override {
    return "Forms one dispatch region per decode MoE layer over its k experts (Top-k, k > 2)";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<IREE::Flow::FlowDialect>();
  }

  // the end of an expert's chain: through single-use parallel generics and reshapes
  static Value chainEnd(Value v, Block *blk) {
    while (v.hasOneUse()) {
      Operation *u = *v.user_begin();
      if (u->getBlock() != blk || u->getNumResults() != 1) break;
      auto g = dyn_cast<linalg::GenericOp>(u);
      if (!(g && g.getNumLoops() == g.getNumParallelLoops()) && !isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(u))
        break;
      v = u->getResult(0);
    }
    return v;
  }

  void runOnOperation() override {
    if (!force && !targetsSA(getOperation())) return;
    IRRewriter rw(&getContext());
    unsigned layers = 0;
    SmallVector<Operation *> topks;
    getOperation()->walk([&](IREE::Flow::DispatchRegionOp r) {
      auto k = r->getAttrOfType<IntegerAttr>("sa.moe.top_k");
      if (k && k.getInt() > 2 && r->getAttr("sa.moe.kind")) topks.push_back(r);
    });
    // F: the ops of a Top-k's block that depend on it; its down projections (not in a region)
    auto forward = [](Operation *topk) {
      Block *blk = topk->getBlock();
      llvm::DenseSet<Operation *> fwd;
      SmallVector<Operation *> work{topk};
      while (!work.empty()) {
        Operation *o = work.pop_back_val();
        for (Value r : o->getResults())
          for (Operation *u : r.getUsers()) {
            Operation *a = blk->findAncestorOpInBlock(*u);
            if (a && fwd.insert(a).second) work.push_back(a);
          }
      }
      return fwd;
    };
    auto downsOf = [](Operation *topk, const llvm::DenseSet<Operation *> &fwd) {
      SmallVector<Operation *> downs;
      for (Operation &op : *topk->getBlock())
        if (fwd.contains(&op) && isInt8Contraction(&op) && isExpertSlice(op.getOperand(1))) downs.push_back(&op);
      return downs;
    };
    // the table a down projection slices (a global): a prefill chunk's rows each
    // have a Top-k over the same tables, and stay as they are (decode only)
    auto tableOf = [](Operation *down) -> Operation * {
      auto sl = down->getOperand(1).getDefiningOp<tensor::ExtractSliceOp>();
      return sl ? sl.getSource().getDefiningOp() : nullptr;
    };
    llvm::DenseMap<std::pair<Block *, StringRef>, unsigned> perTable;
    llvm::DenseMap<Operation *, StringRef> tableName;
    for (Operation *topk : topks) {
      auto downs = downsOf(topk, forward(topk));
      if (downs.empty()) continue;
      auto ld = dyn_cast_or_null<IREE::Util::GlobalLoadOp>(tableOf(downs.front()));
      if (!ld) continue;
      tableName[topk] = ld.getGlobal();
      ++perTable[{topk->getBlock(), ld.getGlobal()}];
    }
    for (Operation *topk : topks) {
      Block *blk = topk->getBlock();
      int64_t k = topk->getAttrOfType<IntegerAttr>("sa.moe.top_k").getInt();
      if (!tableName.count(topk) || perTable[{blk, tableName[topk]}] != 1) continue;
      llvm::DenseSet<Operation *> fwd = forward(topk);
      SmallVector<Operation *> work;
      // (its own layer's: the later layers depend on it too, through the residual)
      SmallVector<Operation *> downs;
      for (Operation *dn : downsOf(topk, fwd))
        if (auto ld = dyn_cast_or_null<IREE::Util::GlobalLoadOp>(tableOf(dn)); ld && ld.getGlobal() == tableName[topk])
          downs.push_back(dn);
      if (int64_t(downs.size()) != k) {
        if (report) llvm::errs() << "sa fuse-moe-experts: " << downs.size() << " down projections for Top-" << k << "\n";
        continue;
      }
      Operation *root = nullptr;
      bool same = true;
      for (Operation *dn : downs) {
        Operation *e = chainEnd(dn->getResult(0), blk).getDefiningOp();
        if (root && e != root) same = false;
        root = e;
      }
      if (!same || !root) {
        if (report) llvm::errs() << "sa fuse-moe-experts: the experts' terms do not meet in one chain\n";
        continue;
      }
      // the ops the root depends on, among F (FFN regions included), in block order
      llvm::DenseSet<Operation *> back;
      work.assign({root});
      while (!work.empty()) {
        Operation *o = work.pop_back_val();
        auto visit = [&](Value v) {
          Operation *d = v.getDefiningOp();
          if (!d) return;
          Operation *a = blk->findAncestorOpInBlock(*d);
          if (a && a != topk && fwd.contains(a) && back.insert(a).second) work.push_back(a);
        };
        for (Value v : o->getOperands()) visit(v);
        o->walk([&](Operation *in) {                 // (a region's body reads values from above)
          if (in != o) for (Value v : in->getOperands()) visit(v);
        });
      }
      // inline the FFN regions among them
      SmallVector<IREE::Flow::DispatchRegionOp> inner;
      for (Operation *o : back)
        if (auto r = dyn_cast<IREE::Flow::DispatchRegionOp>(o)) inner.push_back(r);
      for (auto r : inner) {
        Block &body = r.getBody().front();
        auto ret = cast<IREE::Flow::ReturnOp>(body.getTerminator());
        SmallVector<Value> vals(ret.getOperands());
        SmallVector<Operation *> moved;
        for (Operation &o : body.without_terminator()) moved.push_back(&o);
        for (Operation *o : moved) {
          o->moveBefore(r);
          back.insert(o);
        }
        rw.replaceOp(r, vals);
        back.erase(r.getOperation());
      }
      // the asserts on values the region will own go (--iree-opt-strip-assertions drops them anyway)
      SmallVector<Operation *> asserts;
      for (Operation &op : *blk)
        if (isAssertOnly(&op) && llvm::any_of(op.getOperands(), [&](Value v) {
              Operation *d = v.getDefiningOp();
              return d && back.contains(d);
            }))
          asserts.push_back(&op);
      for (Operation *a : asserts) a->erase();
      SmallVector<Operation *> ops;
      for (Operation &op : *blk)
        if (back.contains(&op)) ops.push_back(&op);
      rw.setInsertionPoint(root);
      auto region = IREE::Flow::wrapOpInDispatchRegion(rw, root);
      if (failed(region)) return signalPassFailure();
      (*region)->setAttr("sa.moe.experts_fused", rw.getI64IntegerAttr(k));
      if (!ops.empty() && failed(IREE::Flow::movePrecedingOpsIntoDispatchRegion(rw, ops, *region)))
        return signalPassFailure();
      ++layers;
    }
    if (report) llvm::errs() << "sa fuse-moe-experts: " << layers << " MoE layers in one dispatch each\n";
  }

  Option<bool> force{*this, "force", llvm::cl::desc("Run without an sa device target (tests)"), llvm::cl::init(false)};
  Option<bool> report{*this, "report", llvm::cl::desc("Print the fused layer count"), llvm::cl::init(false)};
};
} // namespace

std::unique_ptr<Pass> createFuseMoeExpertsPass() { return std::make_unique<FuseMoeExpertsPass>(); }
void registerFuseMoeExpertsPass() { PassRegistration<FuseMoeExpertsPass>(); }

std::unique_ptr<Pass> createDropMoeIsolationPass() { return std::make_unique<DropMoeIsolationPass>(); }
void registerDropMoeIsolationPass() { PassRegistration<DropMoeIsolationPass>(); }


// iree-sa-group-moe-rows (after iree-sa-form-moe-regions; docs/moe_prefill_design.md
// §4.2, §4.3, G2): a prefill chunk's MoE in the all-experts form (§4.1) gets its
// rows grouped by expert on the core. It matches an M-row router Top-k (M > 1, the
// region of iree-sa-form-moe-regions) whose i64 ids are read only by the gathers
// at (ids[r, j], r): each id, sliced out alone, cast to an index in a generic's
// body and extracted at it from an [E, ...] tensor, every (r, j) once. The rewrite
// adds the grouping to the Top-k's region: a linalg.generic tagged
// sa.moe.group = [M, k, E, P_max] on the i32 ids [M, k], its result the table
// (i32, 1 + 3 * P_max + M * k words):
//   [0]                     S = P_max - P, the first pair position used;
//   [1 + p]                 pair p's expert (p in [S, P_max); 0 below S);
//   [1 + P_max + 2p + s]    slot 2p + s's row (an odd group's last pair: its
//                           second slot repeats the first row; 0 below 2S);
//   [1 + 3 P_max + r k + j] the slot of (r, j).
// Each expert's slots in increasing (r, j) order, two per pair, the experts in
// increasing order from S. P_max = (M k + o) / 2, o the most odd groups (min(E, M k)
// of M k's parity). The body is a placeholder: the op has its meaning only on
// the core (SahlToSahw, SahwToRiscv buildRawTopk), and the backend rejects the
// dispatch rather than run it on the host. A sa.moe.group generic already on the
// ids (a test's input) is moved into the region instead.
// G2 adds the table and nothing reads it yet: G3's grouped dispatch will.
namespace {

int64_t groupPmax(int64_t rows, int64_t k, int64_t experts) {
  int64_t slots = rows * k, odd = std::min(experts, slots);
  if ((odd - slots) % 2) --odd;
  return (slots + odd) / 2;
}

// The coordinates in |root| of the one element of |v| (a size-1 view of |root|
// through extract_slice, collapse_shape, expand_shape); empty if not such a view.
SmallVector<int64_t> elementOf(Value v, Value root, unsigned depth = 0) {
  auto type = dyn_cast<RankedTensorType>(v.getType());
  if (!type || !type.hasStaticShape() || type.getNumElements() != 1 || depth > 8) return {};
  SmallVector<int64_t> at(type.getRank(), 0);
  while (v != root) {
    Operation *d = v.getDefiningOp();
    if (!d) return {};
    if (auto sl = dyn_cast<tensor::ExtractSliceOp>(d)) {
      if (sl.getStaticStrides().size() != sl.getStaticOffsets().size() ||
          llvm::any_of(sl.getStaticStrides(), [](int64_t s) { return s != 1; }) ||
          llvm::any_of(sl.getStaticOffsets(), ShapedType::isDynamic))
        return {};
      // (a rank-reducing slice: the dropped unit dimensions at 0)
      auto srcRank = sl.getSourceType().getRank();
      SmallVector<int64_t> src;
      llvm::SmallBitVector dropped = sl.getDroppedDims();
      for (int64_t i = 0, r = 0; i < srcRank; ++i)
        src.push_back(sl.getStaticOffsets()[i] + (dropped.test(i) ? 0 : at[r++]));
      at = src;
      v = sl.getSource();
    } else if (auto cs = dyn_cast<tensor::CollapseShapeOp>(d)) {
      auto srcShape = cs.getSrcType().getShape();
      SmallVector<int64_t> src;
      for (auto [i, group] : llvm::enumerate(cs.getReassociationIndices())) {
        int64_t lin = at[i];
        SmallVector<int64_t> part(group.size());
        for (int64_t g = int64_t(group.size()) - 1; g >= 0; --g) {
          part[g] = lin % srcShape[group[g]];
          lin /= srcShape[group[g]];
        }
        src.append(part);
      }
      at = src;
      v = cs.getSrc();
    } else if (auto es = dyn_cast<tensor::ExpandShapeOp>(d)) {
      auto dstShape = es.getResultType().getShape();
      SmallVector<int64_t> src;
      for (auto group : es.getReassociationIndices()) {
        int64_t lin = 0;
        for (int64_t g : group) lin = lin * dstShape[g] + at[g];
        src.push_back(lin);
      }
      at = src;
      v = es.getSrc();
    } else {
      return {};
    }
  }
  return at;
}

// |operand| (an input of |g|) is read in the body only as an index into
// tensor.extract's first coordinate of an [experts, ...] tensor
bool gatheredAt(linalg::GenericOp g, OpOperand &operand, int64_t experts) {
  BlockArgument arg = g.getMatchingBlockArgument(&operand);
  if (arg.use_empty()) return false;
  for (Operation *u : arg.getUsers()) {
    auto c = dyn_cast<arith::IndexCastOp>(u);
    if (!c || c->use_empty()) return false;
    for (OpOperand &cu : c->getUses()) {
      auto ex = dyn_cast<tensor::ExtractOp>(cu.getOwner());
      if (!ex || cu.getOperandNumber() != 1 || ex.getTensor().getType().getDimSize(0) != experts) return false;
    }
  }
  return true;
}

// The region's i64 ids are read only by the gathers, every (r, j) once
bool idsOnlyGathered(Value ids64, int64_t rows, int64_t k, int64_t experts) {
  llvm::DenseSet<int64_t> seen;
  SmallVector<Value> work = {ids64};
  for (unsigned i = 0; i < work.size(); ++i) {
    if (work.size() > 4096) return false;
    for (OpOperand &use : work[i].getUses()) {
      Operation *u = use.getOwner();
      if (isa<tensor::ExtractSliceOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp>(u)) {
        work.push_back(u->getResult(0));
        continue;
      }
      auto g = dyn_cast<linalg::GenericOp>(u);
      if (!g || !g.isDpsInput(&use) || !gatheredAt(g, use, experts)) return false;
      SmallVector<int64_t> at = elementOf(work[i], ids64);
      if (at.size() != 2 || !seen.insert(at[0] * k + at[1]).second) return false;
    }
  }
  return int64_t(seen.size()) == rows * k;
}

// ---------------------------------------------------------------------------
// G3 (docs/moe_prefill_design.md §4.2, §4.4): the experts' chain behind the
// gathers, rewritten over the grouping's pairs.
//
// The all-experts form (§4.1): per expert e, its chain from the slices
// acc_g[:, e I : (e + 1) I] and acc_u[...] of the two products over the whole
// packed tables (contractions of xq [M, H] with a table seen as [E I / D, H, D])
// and from its static slices of the tables (gs[e], us[e], dq[e], ds[e]) to its
// y_e [M, H], the E outputs concatenated into y_all [M, E, H] that the gathers
// read. The rewrite, over the table of the grouping (FormMoeRegions' layout):
// - a gather region: xg [2 P_max, H] (xq's row of each slot) and xsg
//   [2 P_max, 16] (its scale, repeated over 16 words: DMA rows are 8-byte
//   multiples, and an element-wise result's rows a multiple of D);
// - a pairs region: per position p, expert 0's chain cloned over 2 rows, the
//   rows xg[2p, 2p + 1], the products over the table slices at the pair's
//   expert (the packed tables at its byte offset column / the slice stride,
//   the others at its expert), y2 into the records rec[2p, 2p + 1];
// - the gathers read rec at the slots of (r, j) instead of y_all at the ids.
// Positions below S compute expert 0 on row 0 into records nothing reads.
struct ExpertChains {
  int64_t rows = 0, experts = 0, I = 0, H = 0, wstride = 0;
  Operation *from = nullptr;                      // the Top-k's region: the chains after it
  tensor::ConcatOp concat;
  Value xq, xs;                                   // [M, H] i8, [M, 1] f32
  struct Seed {
    Operation *slice;                             // expert 0's [M, I] slice of the product
    linalg::GenericOp con;                        // the product over the whole table
    Value table;                                  // the packed global [E, I / D, H, D]
  };
  SmallVector<Seed> seeds;
  SmallVector<Operation *> chain;                 // expert 0's ops, in block order
  SmallVector<Operation *> tableSlices;           // expert 0's static slices of tables
  Value y0;
  SmallVector<Operation *> dead;                  // the old form's ops, for the cleanup
  SmallVector<tensor::ExtractOp> reads;           // the gathers' reads of y_all's rows
};

// v through single-input element-wise generics (casts) and collapse_shape to an
// int8 contraction over a collapsed global; the ops passed in |path|
linalg::GenericOp productOf(Value v, SmallVectorImpl<Operation *> &path) {
  for (unsigned depth = 0; depth < 8; ++depth) {
    Operation *d = v.getDefiningOp();
    if (!d) return {};
    if (isInt8Contraction(d)) {
      auto cs = d->getOperand(1).getDefiningOp<tensor::CollapseShapeOp>();
      if (!cs || !cs.getSrc().getDefiningOp<IREE::Util::GlobalLoadOp>()) return {};
      path.push_back(d);
      path.push_back(cs);
      return cast<linalg::GenericOp>(d);
    }
    path.push_back(d);
    if (auto cs = dyn_cast<tensor::CollapseShapeOp>(d)) {
      v = cs.getSrc();
      continue;
    }
    auto g = dyn_cast<linalg::GenericOp>(d);
    if (!g || g.getNumDpsInputs() != 1 || g.getNumLoops() != g.getNumParallelLoops()) return {};
    v = g.getDpsInputs()[0];
  }
  return {};
}

// a static slice of a table at row |e| of [E, ...] (through util.global.load)
bool tableSliceAt(Operation *op, int64_t e, int64_t experts) {
  auto sl = dyn_cast_or_null<tensor::ExtractSliceOp>(op);
  if (!sl || !sl.getSource().getDefiningOp<IREE::Util::GlobalLoadOp>() || !sl.getOffsets().empty() ||
      sl.getSourceType().getDimSize(0) != experts || sl.getStaticSizes()[0] != 1 ||
      llvm::any_of(sl.getStaticStrides(), [](int64_t s) { return s != 1; }))
    return false;
  auto off = sl.getStaticOffsets();
  return off[0] == e && llvm::all_of(off.drop_front(), [](int64_t o) { return o == 0; });
}

// The chain of expert e: the ops forward from its product slices and table
// slices (within the block, before the concat) that y_e depends on
bool chainOf(Block *blk, ExpertChains &c, int64_t e, Value ye, SmallVectorImpl<Operation *> &chain,
             SmallVectorImpl<Operation *> &slices, SmallVectorImpl<Operation *> &seedsOut) {
  llvm::DenseSet<Operation *> fwd;
  SmallVector<Operation *> work;
  for (Operation *it = c.from->getNextNode(); it && it != c.concat.getOperation(); it = it->getNextNode()) {
    Operation &op = *it;
    auto sl = dyn_cast<tensor::ExtractSliceOp>(op);
    if (!sl) continue;
    if (tableSliceAt(sl, e, c.experts)) {
      slices.push_back(sl);
      fwd.insert(sl);
      work.push_back(sl);
      continue;
    }
    if (!sl.getOffsets().empty() || sl.getSourceType().getRank() != 2 || sl.getType().getRank() != 2 ||
        sl.getStaticOffsets()[0] != 0 || sl.getStaticSizes()[0] != c.rows || sl.getStaticSizes()[1] != c.I ||
        sl.getStaticOffsets()[1] != e * c.I)
      continue;
    SmallVector<Operation *> path;
    if (!productOf(sl.getSource(), path)) continue;
    seedsOut.push_back(sl);
    fwd.insert(sl);
    work.push_back(sl);
  }
  while (!work.empty()) {
    Operation *o = work.pop_back_val();
    for (Value r : o->getResults())
      for (Operation *u : r.getUsers()) {
        Operation *a = blk->findAncestorOpInBlock(*u);
        if (!a || a == c.concat.getOperation() || !fwd.insert(a).second) continue;
        if (a->isBeforeInBlock(c.concat) == false) return false;
        work.push_back(a);
      }
  }
  // what y_e depends on among them
  llvm::DenseSet<Operation *> back;
  work.clear();
  if (Operation *d = ye.getDefiningOp(); d && fwd.contains(d)) {
    back.insert(d);
    work.push_back(d);
  } else {
    return false;
  }
  while (!work.empty()) {
    Operation *o = work.pop_back_val();
    for (Value v : o->getOperands())
      if (Operation *d = v.getDefiningOp(); d && fwd.contains(d) && back.insert(d).second) work.push_back(d);
  }
  // (the slices themselves: the rewrite makes them anew)
  for (Operation *o : slices) back.erase(o);
  for (Operation *o : seedsOut) back.erase(o);
  for (Operation &op : *blk)
    if (back.contains(&op)) chain.push_back(&op);
  return true;
}

// The experts' chain behind the gathers' reads |reads| of y_all's rows
std::optional<ExpertChains> matchExpertChains(Operation *from, ArrayRef<tensor::ExtractOp> reads, int64_t rows,
                                              std::string &why) {
  ExpertChains c;
  c.rows = rows;
  c.from = from;
  c.reads.assign(reads.begin(), reads.end());
  for (tensor::ExtractOp ex : reads) {
    Value v = ex.getTensor();
    for (unsigned depth = 0; depth < 6 && v; ++depth) {
      Operation *d = v.getDefiningOp();
      if (auto cat = dyn_cast_or_null<tensor::ConcatOp>(d)) {
        if (c.concat && c.concat != cat) return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
        c.concat = cat;
        break;
      }
      if (!isa_and_nonnull<tensor::ExtractSliceOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp>(d))
        return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
      c.dead.push_back(d);
      v = d->getOperand(0);
    }
    if (!c.concat) return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
  }
  auto yt = cast<RankedTensorType>(c.concat.getType());
  if (c.concat.getDim() != 1 || yt.getRank() != 3 || yt.getDimSize(0) != rows) return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
  c.experts = yt.getDimSize(1);
  c.H = yt.getDimSize(2);
  if (int64_t(c.concat.getInputs().size()) != c.experts || c.concat->getBlock() != from->getBlock() ||
      !from->isBeforeInBlock(c.concat))
    return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
  SmallVector<Value> ys;
  for (Value in : c.concat.getInputs()) {
    auto es = in.getDefiningOp<tensor::ExpandShapeOp>();
    if (!es || es.getSrcType().getShape() != ArrayRef<int64_t>({rows, c.H})) return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
    ys.push_back(es.getSrc());
    c.dead.push_back(es);
  }
  Block *blk = c.concat->getBlock();
  // I from expert 0's product slices: [M, I] at column 0 of an [M, E I] product
  for (Operation *it = from->getNextNode(); it != c.concat.getOperation(); it = it->getNextNode()) {
    auto sl = dyn_cast<tensor::ExtractSliceOp>(it);
    if (!sl || !sl.getOffsets().empty() || sl.getType().getRank() != 2 || sl.getSourceType().getRank() != 2 ||
        sl.getStaticOffsets() != ArrayRef<int64_t>({0, 0}) || sl.getStaticSizes()[0] != rows ||
        sl.getSourceType().getDimSize(1) != c.experts * sl.getStaticSizes()[1])
      continue;
    SmallVector<Operation *> path;
    if (productOf(sl.getSource(), path)) c.I = sl.getStaticSizes()[1];
  }
  if (!c.I) return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
  SmallVector<StringRef> shape0;
  for (int64_t e = 0; e < c.experts; ++e) {
    SmallVector<Operation *> chain, slices, seeds;
    if (!chainOf(blk, c, e, ys[e], chain, slices, seeds) || seeds.size() != 2 || slices.empty()) return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
    SmallVector<StringRef> shape;
    for (Operation *o : chain) shape.push_back(o->getName().getStringRef());
    if (e == 0) {
      shape0 = shape;
      c.chain = chain;
      c.tableSlices = slices;
      c.y0 = ys[0];
      for (Operation *s : seeds) {
        SmallVector<Operation *> path;
        auto con = productOf(s->getOperand(0), path);
        auto cs = con.getDpsInputs()[1].getDefiningOp<tensor::CollapseShapeOp>();
        c.seeds.push_back({s, con, cs.getSrc()});
        for (Operation *o : path) c.dead.push_back(o);
      }
    } else if (shape != shape0) {
      return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
    }
    c.dead.append(chain.begin(), chain.end());
    c.dead.append(seeds.begin(), seeds.end());
    c.dead.append(slices.begin(), slices.end());
  }
  // the products: both of xq [M, H] i8, over packed tables [E, I / D, H, D]
  c.xq = c.seeds[0].con.getDpsInputs()[0];
  auto xt = dyn_cast<RankedTensorType>(c.xq.getType());
  if (!xt || xt.getShape() != ArrayRef<int64_t>({rows, c.H}) || c.seeds[1].con.getDpsInputs()[0] != c.xq ||
      c.seeds[0].con == c.seeds[1].con)
    return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
  // the packed (int8, rank-4) tables, a product's or sliced: one byte stride per expert
  auto perExpert = [&](Value t) -> int64_t {
    auto tt = cast<RankedTensorType>(t.getType());
    if (tt.getRank() != 4 || !tt.getElementType().isInteger(8) || !tt.hasStaticShape()) return -1;
    return tt.getNumElements() / tt.getDimSize(0);
  };
  for (auto &s : c.seeds) {
    int64_t b = perExpert(s.table);
    if (b <= 0 || (c.wstride && b != c.wstride)) return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
    c.wstride = b;
    auto tt = cast<RankedTensorType>(s.table.getType());
    if (tt.getDimSize(0) != c.experts || tt.getDimSize(2) != c.H || tt.getDimSize(1) * tt.getDimSize(3) != c.I)
      return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
  }
  for (Operation *s : c.tableSlices) {
    Value src = cast<tensor::ExtractSliceOp>(s).getSource();
    int64_t b = perExpert(src);
    if (b > 0 && b != c.wstride) return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
  }
  // the chain's inputs from elsewhere with M rows: tensor.empty / fill, and xs [M, 1]
  llvm::DenseSet<Operation *> in(c.chain.begin(), c.chain.end());
  for (auto &s : c.seeds) in.insert(s.slice);
  for (Operation *s : c.tableSlices) in.insert(s);
  for (Operation *o : c.chain)
    for (Value v : o->getOperands()) {
      if (Operation *d = v.getDefiningOp(); d && in.contains(d)) continue;
      auto t = dyn_cast<RankedTensorType>(v.getType());
      if (!t || t.getRank() == 0 || t.getDimSize(0) != rows) continue;
      Operation *d = v.getDefiningOp();
      if (isa_and_nonnull<tensor::EmptyOp>(d)) continue;
      if (auto f = dyn_cast_or_null<linalg::FillOp>(d); f && f.getDpsInits()[0].getDefiningOp<tensor::EmptyOp>())
        continue;
      if (t.getShape() != ArrayRef<int64_t>({rows, 1}) || !t.getElementType().isF32() || (c.xs && c.xs != v)) {
        std::string s;
        llvm::raw_string_ostream os(s);
        os << "an input of the chain with M rows: ";
        v.print(os);
        return why = s, std::nullopt;
      }
      c.xs = v;
    }
  if (!c.xs) return why = "FormMoeRegions.cpp:" + std::to_string(__LINE__), std::nullopt;
  c.dead.push_back(c.concat);
  return c;
}

// |t| with its leading dimension |rows| replaced by |n|
RankedTensorType reRow(Type t, int64_t rows, int64_t n) {
  auto rt = cast<RankedTensorType>(t);
  if (rt.getRank() == 0 || rt.getDimSize(0) != rows) return rt;
  SmallVector<int64_t> s(rt.getShape());
  s[0] = n;
  return rt.clone(s);
}

// The gather and pairs regions after the grouping (the table |tbl|, i32)
LogicalResult rewriteOverPairs(IRRewriter &rw, ExpertChains &c, Value tbl, Value ids64, int64_t k, int64_t pmax) {
  Location loc = c.concat.getLoc();
  MLIRContext *ctx = rw.getContext();
  const int64_t M = c.rows, H = c.H, slots = 2 * pmax;
  const int64_t slotsAt = 1 + pmax, combineAt = 1 + 3 * pmax, wAt = 1 + 3 * pmax + M * k;
  rw.setInsertionPoint(c.concat);
  auto idx = [&](int64_t v) -> OpFoldResult { return rw.getIndexAttr(v); };
  auto word = [&](int64_t w) -> Value {
    Value i = arith::ConstantIndexOp::create(rw, loc, w);
    Value x = tensor::ExtractOp::create(rw, loc, tbl, ValueRange{i});
    return arith::IndexCastOp::create(rw, loc, rw.getIndexType(), x);
  };
  auto f32 = rw.getF32Type();
  // xs widened to 16 words a row: [M, 16], each word the row's scale (a broadcast)
  constexpr int64_t W = 16;
  Value xs8;
  {
    Value init = tensor::EmptyOp::create(rw, loc, ArrayRef<int64_t>{M, W}, f32);
    AffineExpr d0, d1;
    bindDims(ctx, d0, d1);
    SmallVector<AffineMap> maps = {AffineMap::get(2, 0, {d0, rw.getAffineConstantExpr(0)}, ctx),
                                   AffineMap::get(2, 0, {d0, d1}, ctx)};
    SmallVector<utils::IteratorType> iters(2, utils::IteratorType::parallel);
    xs8 = linalg::GenericOp::create(rw, loc, TypeRange{init.getType()}, ValueRange{c.xs}, ValueRange{init}, maps,
                                    iters,
                                    [](OpBuilder &b, Location l, ValueRange a) { linalg::YieldOp::create(b, l, a[0]); })
              .getResult(0);
  }
  // the gather region
  auto xgT = RankedTensorType::get({slots, H}, rw.getI8Type());
  auto xsgT = RankedTensorType::get({slots, W}, f32);
  auto gather = IREE::Flow::DispatchRegionOp::create(rw, loc, TypeRange{xgT, xsgT}, ValueRange{}, ValueRange{});
  gather->setAttr("sa.moe.gather", rw.getI64IntegerAttr(slots));
  {
    OpBuilder::InsertionGuard g(rw);
    rw.setInsertionPointToStart(&gather.getBody().emplaceBlock());
    Value xg = tensor::EmptyOp::create(rw, loc, xgT.getShape(), xgT.getElementType());
    Value xsg = tensor::EmptyOp::create(rw, loc, xsgT.getShape(), f32);
    auto rowT = RankedTensorType::get({1, H}, rw.getI8Type());
    auto sT = RankedTensorType::get({1, W}, f32);
    for (int64_t s = 0; s < slots; ++s) {
      Value r = word(slotsAt + s);
      SmallVector<OpFoldResult> off = {r, idx(0)}, at = {idx(s), idx(0)}, one = {idx(1), idx(1)};
      Value row = tensor::ExtractSliceOp::create(rw, loc, rowT, c.xq, off, {idx(1), idx(H)}, one);
      xg = tensor::InsertSliceOp::create(rw, loc, row, xg, at, {idx(1), idx(H)}, one);
      Value sc = tensor::ExtractSliceOp::create(rw, loc, sT, xs8, off, {idx(1), idx(W)}, one);
      xsg = tensor::InsertSliceOp::create(rw, loc, sc, xsg, at, {idx(1), idx(W)}, one);
    }
    IREE::Flow::ReturnOp::create(rw, loc, ValueRange{xg, xsg});
  }
  Value xg = gather->getResult(0), xsg = gather->getResult(1);
  // the pairs region
  auto recT = RankedTensorType::get({slots, H}, f32);
  auto pairs = IREE::Flow::DispatchRegionOp::create(rw, loc, TypeRange{recT}, ValueRange{}, ValueRange{});
  pairs->setAttr("sa.moe.pairs", rw.getI64IntegerAttr(pmax));
  {
    OpBuilder::InsertionGuard g(rw);
    rw.setInsertionPointToStart(&pairs.getBody().emplaceBlock());
    Value rec = tensor::EmptyOp::create(rw, loc, recT.getShape(), f32);
    llvm::DenseSet<Operation *> inChain(c.chain.begin(), c.chain.end());
    for (int64_t p = 0; p < pmax; ++p) {
      IRMapping map;
      Value e = word(1 + p);
      Value ew = arith::DivUIOp::create(rw, loc, word(wAt + p), arith::ConstantIndexOp::create(rw, loc, c.wstride));
      SmallVector<OpFoldResult> one2 = {idx(1), idx(1)};
      Value x2 = tensor::ExtractSliceOp::create(rw, loc, RankedTensorType::get({2, H}, rw.getI8Type()), xg,
                                                SmallVector<OpFoldResult>{idx(2 * p), idx(0)},
                                                SmallVector<OpFoldResult>{idx(2), idx(H)}, one2);
      Value xs2 = tensor::ExtractSliceOp::create(rw, loc, RankedTensorType::get({2, 1}, f32), xsg,
                                                 SmallVector<OpFoldResult>{idx(2 * p), idx(0)},
                                                 SmallVector<OpFoldResult>{idx(2), idx(1)}, one2);
      map.map(c.xs, xs2);
      // (the generics read it as a vector [2] of the rows: the FFN kernel's per-row scalar)
      Value xs2v = tensor::CollapseShapeOp::create(rw, loc, RankedTensorType::get({2}, f32), xs2,
                                                   SmallVector<ReassociationIndices>{{0, 1}});
      // the two products over the pair's slices of the tables
      for (auto &s : c.seeds) {
        auto tt = cast<RankedTensorType>(s.table.getType());
        auto wT = RankedTensorType::get(tt.getShape().drop_front(), tt.getElementType());
        SmallVector<OpFoldResult> off = {ew, idx(0), idx(0), idx(0)};
        SmallVector<OpFoldResult> sz = {idx(1), idx(tt.getDimSize(1)), idx(tt.getDimSize(2)), idx(tt.getDimSize(3))};
        SmallVector<OpFoldResult> st(4, idx(1));
        Value w = tensor::ExtractSliceOp::create(rw, loc, wT, s.table, off, sz, st);
        auto fill = s.con.getDpsInits()[0].getDefiningOp<linalg::FillOp>();
        if (!fill) return failure();
        // (the product over one expert's slice: [2, I / D, D])
        auto accT = RankedTensorType::get({2, tt.getDimSize(1), tt.getDimSize(3)},
                                          cast<RankedTensorType>(s.con.getResult(0).getType()).getElementType());
        Value init = tensor::EmptyOp::create(rw, loc, accT.getShape(), accT.getElementType());
        init = linalg::FillOp::create(rw, loc, fill.getDpsInputs()[0], init).getResult(0);
        IRMapping cm;
        cm.map(s.con.getDpsInputs()[0], x2);
        cm.map(s.con.getDpsInputs()[1], w);
        cm.map(s.con.getDpsInits()[0], init);
        Operation *con = rw.clone(*s.con, cm);
        con->getResult(0).setType(accT);
        // [2, I / D, D] -> [2, I], the seed's form
        auto seedT = reRow(s.slice->getResult(0).getType(), M, 2);
        Value seed = tensor::CollapseShapeOp::create(rw, loc, seedT, con->getResult(0),
                                                     SmallVector<ReassociationIndices>{{0}, {1, 2}});
        map.map(s.slice->getResult(0), seed);
      }
      // the table slices at the pair's expert (the packed ones at ew)
      for (Operation *o : c.tableSlices) {
        auto sl = cast<tensor::ExtractSliceOp>(o);
        auto st = cast<RankedTensorType>(sl.getSourceType());
        bool packed = st.getRank() == 4 && st.getElementType().isInteger(8);
        SmallVector<OpFoldResult> off = sl.getMixedOffsets();
        off[0] = packed ? ew : e;
        Value n = tensor::ExtractSliceOp::create(rw, loc, sl.getType(), sl.getSource(), off, sl.getMixedSizes(),
                                                 sl.getMixedStrides());
        map.map(sl.getResult(), n);
      }
      // expert 0's chain over 2 rows
      auto external = [&](Value v) -> Value {
        if (map.contains(v)) return map.lookup(v);
        Operation *d = v.getDefiningOp();
        auto t = dyn_cast<RankedTensorType>(v.getType());
        if (!d || !t || t.getRank() == 0 || t.getDimSize(0) != M) return v;
        auto nt = reRow(t, M, 2);
        Value r;
        if (isa<tensor::EmptyOp>(d)) {
          r = tensor::EmptyOp::create(rw, loc, nt.getShape(), nt.getElementType());
        } else if (auto f = dyn_cast<linalg::FillOp>(d)) {
          Value em = tensor::EmptyOp::create(rw, loc, nt.getShape(), nt.getElementType());
          r = linalg::FillOp::create(rw, loc, f.getDpsInputs()[0], em).getResult(0);
        } else {
          return v;
        }
        map.map(v, r);
        return r;
      };
      for (Operation *o : c.chain) {
        for (Value v : o->getOperands())
          if (Operation *d = v.getDefiningOp(); !d || !inChain.contains(d)) external(v);
        if (auto es = dyn_cast<tensor::ExpandShapeOp>(o)) {
          Value src = map.lookupOrDefault(es.getSrc());
          auto t = src.getType() == es.getSrc().getType() ? es.getType() : reRow(es.getType(), M, 2);
          Value n = tensor::ExpandShapeOp::create(rw, loc, t, src, es.getReassociationIndices());
          map.map(es.getResult(), n);
          continue;
        }
        if (auto cs = dyn_cast<tensor::CollapseShapeOp>(o)) {
          Value src = map.lookupOrDefault(cs.getSrc());
          auto t = src.getType() == cs.getSrc().getType() ? cs.getType() : reRow(cs.getType(), M, 2);
          Value n = tensor::CollapseShapeOp::create(rw, loc, t, src, cs.getReassociationIndices());
          map.map(cs.getResult(), n);
          continue;
        }
        if (isa<tensor::ExtractSliceOp>(o) && llvm::is_contained(c.tableSlices, o)) continue;
        auto lo = dyn_cast<linalg::LinalgOp>(o);
        if (!lo) return o->emitError("sa group-moe-rows: an op of the experts' chain not rewritten for pairs");
        Operation *n = rw.clone(*o, map);
        auto nl = cast<linalg::LinalgOp>(n);
        for (auto [i, r] : llvm::enumerate(n->getResults())) r.setType(nl.getDpsInits()[i].getType());
        // an element-wise generic over [2, 1] (the scale's work on the amax): over [2]
        if (auto ng = dyn_cast<linalg::GenericOp>(n);
            ng && ng.getNumLoops() == 2 && ng.getNumParallelLoops() == 2 && llvm::all_of(ng->getOperands(), [](Value v) {
              auto t = dyn_cast<RankedTensorType>(v.getType());
              return t && t.getShape() == ArrayRef<int64_t>({2, 1});
            }) && llvm::all_of(ng.getIndexingMapsArray(), [](AffineMap m) { return m.isIdentity(); })) {
          SmallVector<Value> ins, outs;
          auto vec = [&](Value v) -> Value {
            if (auto es = v.getDefiningOp<tensor::ExpandShapeOp>();
                es && cast<RankedTensorType>(es.getSrcType()).getShape() == ArrayRef<int64_t>({2}))
              return es.getSrc();
            auto et = cast<RankedTensorType>(v.getType()).getElementType();
            if (v.getDefiningOp<tensor::EmptyOp>()) return tensor::EmptyOp::create(rw, loc, ArrayRef<int64_t>{2}, et);
            return tensor::CollapseShapeOp::create(rw, loc, RankedTensorType::get({2}, et), v,
                                                   SmallVector<ReassociationIndices>{{0, 1}});
          };
          rw.setInsertionPoint(ng);
          for (Value v : ng.getDpsInputs()) ins.push_back(vec(v));
          for (Value v : ng.getDpsInits()) outs.push_back(vec(v));
          SmallVector<Type> rts;
          for (Value v : outs) rts.push_back(v.getType());
          AffineMap id1 = AffineMap::get(1, 0, {getAffineDimExpr(0, ctx)}, ctx);
          auto g1 = linalg::GenericOp::create(rw, loc, rts, ins, outs,
                                              SmallVector<AffineMap>(ins.size() + outs.size(), id1),
                                              SmallVector<utils::IteratorType>{utils::IteratorType::parallel});
          g1.getRegion().takeBody(ng.getRegion());
          for (auto [i, r] : llvm::enumerate(ng->getResults())) {
            Value ex = tensor::ExpandShapeOp::create(rw, loc, r.getType(), g1->getResult(i),
                                                     SmallVector<ReassociationIndices>{{0, 1}});
            r.replaceAllUsesWith(ex);
            for (auto &[k2, v2] : llvm::to_vector(map.getValueMap()))
              if (v2 == r) map.map(k2, ex);
          }
          ng->erase();
          rw.setInsertionPointToEnd(rw.getInsertionBlock());
          continue;
        }
        // [2, 1] operands read as (d0, 0): vectors [2] read as (d0) (the FFN kernel's
        // per-row scalar; a reduction's result a broadcast word per row)
        if (auto ng = dyn_cast<linalg::GenericOp>(n)) {
          SmallVector<AffineMap> maps = ng.getIndexingMapsArray();
          auto col0 = [](AffineMap m) {
            if (m.getNumResults() != 2 || !isa<AffineDimExpr>(m.getResult(0))) return false;
            auto c0 = dyn_cast<AffineConstantExpr>(m.getResult(1));
            return c0 && c0.getValue() == 0;
          };
          auto is21 = [](Value v) {
            auto t = dyn_cast<RankedTensorType>(v.getType());
            return t && t.getShape() == ArrayRef<int64_t>({2, 1});
          };
          auto vecOf = [&](Value v) -> Value {
            if (v == xs2) return xs2v;
            if (auto es = v.getDefiningOp<tensor::ExpandShapeOp>();
                es && cast<RankedTensorType>(es.getSrcType()).getShape() == ArrayRef<int64_t>({2}))
              return es.getSrc();
            if (v.getDefiningOp<tensor::EmptyOp>()) return tensor::EmptyOp::create(rw, loc, ArrayRef<int64_t>{2}, f32);
            OpBuilder::InsertionGuard ig(rw);
            rw.setInsertionPoint(ng);
            return tensor::CollapseShapeOp::create(rw, loc, RankedTensorType::get({2}, f32), v,
                                                   SmallVector<ReassociationIndices>{{0, 1}});
          };
          bool changed = false;
          {
            OpBuilder::InsertionGuard ig(rw);
            rw.setInsertionPoint(ng);
            for (OpOperand &op : ng->getOpOperands()) {
              AffineMap m = maps[op.getOperandNumber()];
              if (!is21(op.get()) || !col0(m) || !cast<RankedTensorType>(op.get().getType()).getElementType().isF32())
                continue;
              op.set(vecOf(op.get()));
              maps[op.getOperandNumber()] = AffineMap::get(m.getNumDims(), 0, {m.getResult(0)}, ctx);
              changed = true;
            }
          }
          if (changed) {
            ng.setIndexingMapsAttr(rw.getAffineMapArrayAttr(maps));
            // the results [2]; their [2, 1] users read an expansion
            for (auto [i, r] : llvm::enumerate(ng->getResults())) {
              Type old = r.getType(), nt = ng.getDpsInits()[i].getType();
              if (old == nt) continue;
              r.setType(nt);
              OpBuilder::InsertionGuard ig(rw);
              rw.setInsertionPointAfter(ng);
              Value ex = tensor::ExpandShapeOp::create(rw, loc, old, r, SmallVector<ReassociationIndices>{{0, 1}});
              for (auto &[k2, v2] : llvm::to_vector(map.getValueMap()))
                if (v2 == r) map.map(k2, ex);
            }
          }
        }
      }
      Value y2 = map.lookupOrNull(c.y0);
      if (!y2) return failure();
      rec = tensor::InsertSliceOp::create(rw, loc, y2, rec, SmallVector<OpFoldResult>{idx(2 * p), idx(0)},
                                          SmallVector<OpFoldResult>{idx(2), idx(H)}, one2);
    }
    IREE::Flow::ReturnOp::create(rw, loc, ValueRange{rec});
  }
  Value rec = pairs->getResult(0);
  // the gathers: rec at the slots of (r, j), i32 (the ids' views rebuilt on them;
  // an i64 extension would be a dispatch of its own per row)
  rw.setInsertionPointAfter(tbl.getDefiningOp());
  Value flat = tensor::ExtractSliceOp::create(rw, loc, RankedTensorType::get({M * k}, rw.getI32Type()), tbl,
                                              SmallVector<OpFoldResult>{idx(combineAt)},
                                              SmallVector<OpFoldResult>{idx(M * k)}, SmallVector<OpFoldResult>{idx(1)});
  Value slot32 = tensor::ExpandShapeOp::create(rw, loc, RankedTensorType::get({M, k}, rw.getI32Type()), flat,
                                               SmallVector<ReassociationIndices>{{0, 1}});
  SmallVector<std::pair<linalg::GenericOp, unsigned>> inputs;
  {
    SmallVector<Value> work = {ids64};
    for (unsigned i = 0; i < work.size(); ++i)
      for (OpOperand &use : work[i].getUses()) {
        Operation *u = use.getOwner();
        if (isa<tensor::ExtractSliceOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp>(u)) {
          work.push_back(u->getResult(0));
          continue;
        }
        auto g = dyn_cast<linalg::GenericOp>(u);
        if (!g || !g.isDpsInput(&use)) return failure();
        inputs.push_back({g, use.getOperandNumber()});
      }
  }
  for (auto [g, i] : inputs) {
    OpBuilder b(g);
    Value n = rebuildOnI32(b, g->getOperand(i), ids64, slot32);
    if (!n) return failure();
    g->setOperand(i, n);
    g.getMatchingBlockArgument(&g->getOpOperand(i)).setType(rw.getI32Type());
  }
  for (tensor::ExtractOp ex : c.reads) ex.getTensorMutable().assign(rec);
  // the old form: its asserts, then what nothing reads
  llvm::DenseSet<Operation *> old(c.dead.begin(), c.dead.end());
  Block *blk = c.concat->getBlock();
  SmallVector<Operation *> asserts;
  for (Operation &op : *blk)
    if (auto g = dyn_cast<linalg::GenericOp>(op); g && g->getNumResults() == 0 &&
                                                  llvm::any_of(op.getOperands(), [&](Value v) {
                                                    Operation *d = v.getDefiningOp();
                                                    return d && old.contains(d);
                                                  }))
      asserts.push_back(&op);
  for (Operation *a : asserts) rw.eraseOp(a);
  for (bool changed = true; changed;) {
    changed = false;
    for (Operation &op : llvm::make_early_inc_range(llvm::reverse(*blk)))
      if (old.contains(&op) && op.use_empty()) {
        old.erase(&op);
        rw.eraseOp(&op);
        changed = true;
      }
  }
  return success();
}

// The gathers' reads at the ids (tensor.extract at index_cast of an id input)
SmallVector<tensor::ExtractOp> gatherReads(Value ids64) {
  SmallVector<tensor::ExtractOp> reads;
  SmallVector<Value> work = {ids64};
  for (unsigned i = 0; i < work.size() && work.size() < 4096; ++i)
    for (OpOperand &use : work[i].getUses()) {
      Operation *u = use.getOwner();
      if (isa<tensor::ExtractSliceOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp>(u)) {
        work.push_back(u->getResult(0));
        continue;
      }
      auto g = dyn_cast<linalg::GenericOp>(u);
      if (!g || !g.isDpsInput(&use)) continue;
      for (Operation *cu : g.getMatchingBlockArgument(&use).getUsers())
        for (Operation *eu : cu->getUsers())
          if (auto ex = dyn_cast<tensor::ExtractOp>(eu)) reads.push_back(ex);
    }
  return reads;
}

struct GroupMoeRowsPass : public PassWrapper<GroupMoeRowsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GroupMoeRowsPass)
  GroupMoeRowsPass() = default;
  GroupMoeRowsPass(const GroupMoeRowsPass &other) : PassWrapper(other) {}
  StringRef getArgument() const override { return "iree-sa-group-moe-rows"; }
  StringRef getDescription() const override {
    return "Groups a prefill chunk's MoE rows by expert: the grouping on the core after its M-row Top-k";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<IREE::Flow::FlowDialect>();
  }

  void runOnOperation() override {
    if (!force && !targetsSA(getOperation())) return;
    IRRewriter rw(&getContext());
    SmallVector<IREE::Flow::DispatchRegionOp> regions;
    getOperation()->walk([&](IREE::Flow::DispatchRegionOp r) {
      auto kind = r->getAttrOfType<StringAttr>("sa.moe.kind");
      if (kind && kind.getValue() == "topk") regions.push_back(r);
    });
    unsigned grouped = 0, moved = 0, paired = 0;
    for (auto region : regions) {
      IREE::LinalgExt::TopkOp topk;
      for (Operation &op : region.getBody().front())
        if (auto t = dyn_cast<IREE::LinalgExt::TopkOp>(op)) topk = t;
      if (!topk) continue;
      auto idsType = cast<RankedTensorType>(topk.getResult(1).getType());
      int64_t rows = idsType.getDimSize(0), k = idsType.getDimSize(1);
      int64_t experts = cast<RankedTensorType>(topk.getValues().getType()).getDimSize(1);
      if (rows < 2) continue;
      auto ret = cast<IREE::Flow::ReturnOp>(region.getBody().front().getTerminator());
      Value ids32, ids64;
      for (auto [i, v] : llvm::enumerate(ret.getOperands())) {
        if (v == topk.getResult(1)) ids32 = region->getResult(i);
        if (auto ext = v.getDefiningOp<arith::ExtSIOp>(); ext && ext.getIn() == topk.getResult(1))
          ids64 = region->getResult(i);
      }
      // (each move replaces the region op: its attributes set again after)
      auto attrs = region->getDiscardableAttrDictionary();
      // a grouping already on the ids (a test's input): into the region
      linalg::GenericOp given;
      if (ids32)
        for (Operation *u : ids32.getUsers())
          if (auto g = dyn_cast<linalg::GenericOp>(u); g && g->hasAttr("sa.moe.group")) given = g;
      linalg::GenericOp group = given;
      std::optional<ExpertChains> chains;
      const int64_t pmax = groupPmax(rows, k, experts);
      if (!group) {
        if (!ids64 || !idsOnlyGathered(ids64, rows, k, experts)) continue;
        if (!ids32) continue;   // (the i32 ids are a result while only the extension reads them)
        // G3: the experts' chain behind the gathers, rewritten over the pairs
        std::string why;
        if (pairs) chains = matchExpertChains(region, gatherReads(ids64), rows, why);
        if (pairs && !chains && report)
          llvm::errs() << "sa group-moe-rows: the experts' chain not matched (" << why << ")\n";
        const int64_t wstride = chains ? chains->wstride : 0;
        auto loc = topk.getLoc();
        rw.setInsertionPointAfter(region);
        auto i32 = rw.getI32Type();
        Value init = tensor::EmptyOp::create(rw, loc, ArrayRef<int64_t>{1 + 3 * pmax + rows * k + (wstride ? pmax : 0)},
                                             i32);
        MLIRContext *ctx = &getContext();
        AffineExpr d0, d1, d2;
        bindDims(ctx, d0, d1, d2);
        SmallVector<AffineMap> maps = {AffineMap::get(3, 0, {d1, d2}, ctx), AffineMap::get(3, 0, {d0}, ctx)};
        SmallVector<utils::IteratorType> iters = {utils::IteratorType::parallel, utils::IteratorType::reduction,
                                                  utils::IteratorType::reduction};
        group = linalg::GenericOp::create(rw, loc, TypeRange{init.getType()}, ValueRange{ids32}, ValueRange{init},
                                          maps, iters, [](OpBuilder &b, Location l, ValueRange args) {
                                            linalg::YieldOp::create(b, l, args[0]);   // (a placeholder)
                                          });
        if (wstride) group->setAttr("sa.moe.group", rw.getDenseI64ArrayAttr({rows, k, experts, pmax, wstride}));
        else group->setAttr("sa.moe.group", rw.getDenseI64ArrayAttr({rows, k, experts, pmax}));
        auto r = IREE::Flow::moveFollowingOpIntoDispatchRegion(rw, init.getDefiningOp(), region);
        if (failed(r)) return signalPassFailure();
        region = *r;
      }
      if (given) {
        auto a = given->getAttrOfType<DenseI64ArrayAttr>("sa.moe.group");
        // (or [M, k, E, P_max, wstride]: the weight column, a byte stride > 0)
        if (!a || (a.size() != 4 && a.size() != 5) || a[0] != rows || a[1] != k || a[2] != experts ||
            a[3] != groupPmax(rows, k, experts) || (a.size() == 5 && a[4] <= 0)) {
          given.emitError("sa.moe.group's [M, k, E, P_max] does not match its Top-k");
          return signalPassFailure();
        }
        if (Operation *init = given.getDpsInits()[0].getDefiningOp();
            init && init->getBlock() == given->getBlock() && region->isBeforeInBlock(init)) {
          auto r = IREE::Flow::moveFollowingOpIntoDispatchRegion(rw, init, region);
          if (failed(r)) return signalPassFailure();
          region = *r;
        }
      }
      auto r = IREE::Flow::moveFollowingOpIntoDispatchRegion(rw, group, region);
      if (failed(r)) return signalPassFailure();
      (*r)->setDiscardableAttrs(attrs);
      (*r)->setAttr("sa.moe.grouped", rw.getUnitAttr());
      ++(given ? moved : grouped);
      if (!chains) continue;
      // the table (the last result: the grouping moved in last) and the i64 ids, of the new region
      region = *r;
      Value table = region->getResult(region->getNumResults() - 1), ids64n;
      auto ret2 = cast<IREE::Flow::ReturnOp>(region.getBody().front().getTerminator());
      for (auto [i, v] : llvm::enumerate(ret2.getOperands()))
        if (auto ext = v.getDefiningOp<arith::ExtSIOp>();
            ext && isa_and_nonnull<IREE::LinalgExt::TopkOp>(ext.getIn().getDefiningOp()))
          ids64n = region->getResult(i);
      if (!ids64n || failed(rewriteOverPairs(rw, *chains, table, ids64n, k, pmax))) return signalPassFailure();
      ++paired;
    }
    if (report)
      llvm::errs() << "sa group-moe-rows: " << grouped << " chunk MoE layers grouped (" << moved
                   << " groupings given), " << paired << " rewritten over pairs\n";
  }

  Option<bool> force{*this, "force", llvm::cl::desc("Run without an sa device target (tests)"), llvm::cl::init(false)};
  Option<bool> report{*this, "report", llvm::cl::desc("Print the grouped layer count"), llvm::cl::init(false)};
  Option<bool> pairs{*this, "pairs", llvm::cl::desc("Rewrite the experts' chain over the grouping's pairs (G3)"),
                     llvm::cl::init(true)};
};
} // namespace

std::unique_ptr<Pass> createGroupMoeRowsPass() { return std::make_unique<GroupMoeRowsPass>(); }
void registerGroupMoeRowsPass() { PassRegistration<GroupMoeRowsPass>(); }

} // namespace mlir::iree_compiler::sa
