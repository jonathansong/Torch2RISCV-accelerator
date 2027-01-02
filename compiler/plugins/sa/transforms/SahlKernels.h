// Kernel matching of the sa code generator (docs/iree_compiler_plan.md §8.14,
// C8 R1): which operations of a sahl function form a micro-kernel (a linear
// layer, attention) or a generic contraction, and the plan each one is lowered
// by. Shared by sa-to-sahl (which groups each match into a sahl.kernel) and
// sahl-to-sahw (which lowers the plans).
#ifndef SA_TRANSFORMS_SAHLKERNELS_H_
#define SA_TRANSFORMS_SAHLKERNELS_H_

#include <optional>
#include <string>

#include "../target/Layout.h"
#include "SaLin.h"
#include "SahlDialect.h"
#include "SahwPasses.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

namespace mlir::iree_compiler::sa {

// An fp32 constant.
std::optional<float> constF32(Value v);
// An fp32 constant with exactly these bits.
bool isF32Const(Value v, float want);
// A generic's scalar input (its block argument) only multiplied with other
// values, none a constant or the argument itself: sahl-to-sahw gives it to each
// multiplication as a dynamic A (its bits in a PARAM, LDPARAM from DDR) when
// the input is an fp32 scalar in DDR, sahw-fuse-ve merges that into the VE
// computing the other operand.
inline bool onlyScaled(Value arg) {
  if (arg.use_empty()) return false;
  for (OpOperand &u : arg.getUses()) {
    auto m = dyn_cast<arith::MulFOp>(u.getOwner());
    if (!m) return false;
    Value other = m->getOperand(1 - u.getOperandNumber());
    if (other == arg || constF32(other)) return false;
  }
  return true;
}
// qllama.to_i8 = clamp(round(nan_to_num(x)), -127, 127).to(i8) ending in fptosi:
// x and the chain's operations, consumers first (the fptosi last).
Value matchToI8(arith::FPToSIOp f, SmallVectorImpl<Operation *> &chain);
// Integer value of an index computation inside a linalg body at iteration
// point idx, with the scalar block argument(s) = sym (C3's evalInt).
std::optional<int64_t> evalInt(Value v, ArrayRef<int64_t> idx, int64_t sym);
// Every point of an iteration space (row-major); none beyond 65536 points.
SmallVector<SmallVector<int64_t>> points(ArrayRef<int64_t> ranges);

// The form of a sahl.gather over the iteration points `dom` of its body
// (nloops loops after the lowering's flattening; {{}} for none), the index
// evaluated at every point with the i64 scalar at a few values:
//   "row"     index = scalar * C + point: one row, a DMA from a PARAM address;
//   "scalar"  index = scalar * C for every point: one element (LDPARAM, DYN_VE_A);
//   "packed"  element k of row `scalar` of a packed weight Wp[r / D, k, r % D] (C6.0);
//   "swap"    no scalar: the pair swap (point ^ 1) of a small tensor (RoPE).
// kind empty: none of them (why).
struct GatherForm {
  std::string kind, why;
  int64_t rowElems = 0;                          // row / scalar: C
};
GatherForm gatherForm(sahl::GatherOp ga, ArrayRef<SmallVector<int64_t>> dom, int nloops, bool hasScalar, int64_t d,
                      int64_t genericLoops);
// The iteration points of a generic with a gather, as the lowering flattens it
// (nullopt: a form the lowering rejects anyway); nloops set.
std::optional<SmallVector<SmallVector<int64_t>>> gatherDomain(linalg::GenericOp g, const TargetConfig &cfg, int &nloops);
// The Lin of a dynamic size (a push constant, possibly through memref.dim of a binding).
std::optional<Lin> dynLin(Value size);
// The sahl.load that fills a local buffer (null if none).
// (before: of several loads into the buffer (bufferization reuses buffers), the
// last one before this op of its block)
sahl::LoadOp loadInto(Value local, Operation *before = nullptr);

// ------------------------------------------------------------ attention (C5.3)
// scores: bmm(ext(K^T), q) -> [H, T, 1], epilogue (f32(acc) * s_q[h]) * a_k;
// P V:    bmm(p, ext(V))   -> [H, 1, hs], epilogue f32(acc) * a_v;
// K / V: i8 [T, H, hs], a slice of the KV cache in DDR, through an extsi
// generic with map (t, h, j) -> (h, t, j).
struct AttnPlan {
  linalg::BatchMatmulOp bmm;
  bool scores = false;
  Value cache;                                 // the cache view (DDR)
  Lin T;                                       // its (dynamic) length
  Value small;                                 // q [H, hs, 1] or p [H, 1, T] (DDR)
  Value sq;                                    // scores: s_q [H] (DDR)
  float scale = 0;
  sahl::StoreOp store;
  int64_t H = 0, hs = 0;
};

// ------------------------------------------------------------ contractions (C5.4, generic)
// y[b, n] = sum_k x[b, k] * M[b, n, k] over int8 values (int32 accumulator),
// the result consumed by one element-wise epilogue that is stored; each operand
// followed back to DDR (see SahlToSahw.cpp, contraction()).
struct Operand {
  Value view;                                   // the DDR view
  Type et;                                      // its element type
  SmallVector<int64_t> coef;                    // element offset per contraction loop
  SmallVector<Operation *> cover;               // its load / extension
};
enum class MatLayout { Packed, RowsK, RowsN };
struct ContractPlan {
  linalg::LinalgOp op;
  linalg::GenericOp epi;
  sahl::StoreOp store;
  Operand x, m;
  int bLoop = -1, kLoop = -1, nLoop = -1, laneLoop = -1;   // laneLoop: the packed layout's lane
  int gLoop = -1;                                          // in x and the output only: rows of x (GQA's query heads)
  MatLayout layout = MatLayout::Packed;
  SmallVector<std::pair<int, Value>> epiLoads;             // epilogue inputs loaded whole: (input, DDR)
};

// the loop ranges of a linalg op: static, or a Lin (dynamic)
struct Range {
  int64_t size = 1;
  std::optional<Lin> dyn;
  Value val;                                    // (dynamic) the size's SSA value
};

// ------------------------------------------------------------ linear layers (C5.2)
// y = epilogue(sum_k x[k] * W[n, k], ...): a contraction generic with the
// packed weights (i8 [N / D, K, D]) and x (i8 or int8 values in i32), its
// int32 accumulator consumed by one element-wise epilogue whose result is
// stored (or, prefill's rows form, the accumulator stored as it is).
namespace lower {
bool isArgmaxGeneric(linalg::GenericOp g);      // (SahlLowerGeneric.cpp)
}

struct LinearPlan {
  linalg::GenericOp con, epi;
  Value x, w;                                  // DDR sources
  Value acc;                                   // the accumulator buffer
  sahl::StoreOp store;
  SmallVector<std::pair<int, Value>> chunked;  // epilogue inputs [N / D, D]: (input, DDR source)
  SmallVector<std::pair<int, Value>> whole;    // other epilogue inputs: (input, DDR source)
  // prefill's form (plan §8.13): M rows of int8 x (0: decode's vecmat); the
  // epilogue's per-column [N / D, D] and per-row [M] inputs (chunked: [M, N]).
  // M < D (a GEMV target only): each row in decode's form (expandLinearFewRows)
  int64_t rows = 0;
  SmallVector<std::pair<int, Value>> cols, rowv;
  // greedy decoding's block argmax on decode's fp32 result (lm_head,
  // docs/device_argmax_design.md §3.3 C2): the reduction over its blocks of
  // amB elements (through a collapse and an expand of the result, the result
  // then stored flat), its indices' i64 -> i32 cast, their DDR destinations
  linalg::GenericOp am, amCast;
  Value amMax, amIdx;
  int64_t amB = 0;
};

// ------------------------------------------------------------ a GEMV into a local accumulator
// A decode contraction whose x is a local int8 buffer (another kernel's
// output in SPAD_A: an MoE expert's h_q, docs/moe_small_items_design.md §3.3):
// the weight strips stream from DDR into acc [N / D, D] int32 (local), which
// what follows reads (the generic lowering); no epilogue, no store.
// (or M < D rows: x [M, K], acc [M, N / D, D]; a prefill chunk's MoE pair,
// docs/moe_prefill_design.md G3)
struct GemvAccPlan {
  linalg::GenericOp con;
  Value x;                                     // local, int8 [K] (SPAD_A, packed)
  Value w;                                     // DDR, packed [N / D, K, D]
  Value acc;                                   // local, int32 [N / D, D]
};

// ------------------------------------------------------------ decode's gated FFN (docs/fusion_design.md §4)
// A dispatch formed by iree-sa-form-ffn-regions: two GEMV contractions of the
// same x (i8 [K], one load), each accumulator [N / D, D] consumed through a
// collapse to [N] by one element-wise gating generic (1-D: identity maps and
// scalars) with fp32 [N] inputs (the scales) and scalars (s_x) from DDR; its
// result h, a local buffer, is left to what follows (the amax, the int8
// output: the generic lowering).
struct FfnPlan {
  linalg::GenericOp con[2];
  linalg::GenericOp epi;
  Value x;                                     // DDR
  Value w[2];                                  // DDR, packed [N / D, K, D]
  Value acc[2];                                // the accumulators (local)
  int accIn[2] = {-1, -1};                     // the epilogue input of each (through its collapse)
  SmallVector<std::pair<int, Value>> chunked;  // epilogue inputs fp32 [N]: (input, DDR)
  SmallVector<std::pair<int, Value>> whole;    // scalar epilogue inputs: (input, DDR)
  Value out;                                   // h: the epilogue's result (local, [N])
  // M < D rows of x (decodeS's sequences, a small prefill chunk; 0: decode's):
  // x [M, K], h [M, N], the gating over (m, n), its per-row inputs [M] (each row
  // decode's kernel, expandFfnFewRows; docs/multirow_gemv_design.md §5.3)
  int64_t rows = 0;
  SmallVector<std::pair<int, Value>> rowv;
};

// ------------------------------------------------------------ decode's attention, fused (docs/fusion_design.md §6.4.2)
// A dispatch formed by iree-sa-form-attn-regions, its core from the scores to
// p . V (the q path before it and the amax / int8 output after it are the
// generic lowering's, on local buffers):
//   scores: bmm(q [H, G, hd] i32 local, ext(K cache [T, H, hd] i8 DDR)) -> i64
//           [H, G, T], epilogue (s_q [H, G] local) -> S f32 [H, G, T] (through a
//           collapse [H G, T] for the next two);
//   max:    masked max over T of S (the position, i64 DDR) -> [H G];
//   p:      p = i8(f(S, max)) -> [H G, T] (masked, exp, x 127);
//   sum:    sum over T of p -> [H G];
//   p . V:  contraction(ext(p) [H, G, T], ext(V cache [H, nb, T, D] i8, its
//           local copy's DDR source)) -> i32 [H, G, nb, D], epilogue (the sum
//           [H, G], scalars) -> out f32 [H, G, nb, D] (local, left to what follows).
struct AttnLayerPlan {
  // the scores' contraction: a batch matmul of q and the K cache's rows [T, H, hd], or
  // (kPacked, docs/long_context_attention.md §6) a generic of q [H, G, hd] and the packed
  // K cache's groups [H, T / D, hd, D] -> [H, G, T / D, D] (q . K^T on the GEMV unit)
  linalg::LinalgOp bmm;
  bool kPacked = false;
  Value q, sq;                                 // local
  Value kCache, vCache, pos;                   // DDR
  Value tK, tP, tV;                            // the dynamic lengths (of the K slice, p, the V slice; kPacked: tK is T)
  linalg::GenericOp scoresEpi, maxR, probs, sumR, pv, pvEpi;
  Value out;                                   // pvEpi's result (local)
  Value maxInit, sumInit;                      // the reductions' fill values
  int64_t H = 0, G = 0, hd = 0;
};

// ------------------------------------------------------------ a prefill chunk's attention, fused (docs/fusion_design.md §6.7)
// A dispatch formed by iree-sa-form-attn-regions from a chunk's rows: an
// AttnLayerPlan per row, all reading the same K / V cache views; each row's q
// path (the operations of the dispatch that compute its q and s_q, block
// order; the kernel emits them row by row, each row's buffers released after
// it) and the store of its output (a local [H, G, hd] into its row of the
// dispatch's result).
struct AttnChunkPlan {
  SmallVector<AttnLayerPlan> rows;
  SmallVector<SmallVector<Operation *>> qpath;
  SmallVector<Value> outDdr;                   // per row: the store's destination
};

// The schedule of a linear micro-kernel (sahl-schedule): chunks of chunkTiles
// output tiles (the weights of a chunk in one SPAD_B bank, the next chunk's
// loaded into the other bank while this one computes); decode's form loops
// over pairs of chunks with LOOP_END when there are more than 4.
struct KernelSchedule {
  int64_t chunkTiles = 0;
  bool loop = false;
};
KernelSchedule linearSchedule(const LinearPlan &p, const ::sa::Layout &lay, int64_t d, int64_t gemvPorts = 0);
// Prefill's K block (expandLinearRows): K when one tile's K rows fit a SPAD_B
// bank and one EX (K x D <= 65535 bytes), else the largest multiple of D that
// divides K and fits (equal blocks: the tiles' buffers one shape); 0 if none.
int64_t rowsKBlock(int64_t k, const ::sa::Layout &lay, int64_t d);

class KernelMatcher {
 public:
  explicit KernelMatcher(const TargetConfig &cfg)
      : cfg(cfg), d(cfg.d), lay(uint32_t(cfg.d), uint32_t(cfg.spadBytes), uint32_t(cfg.accBytes)) {
    setLinMaxDynamic(cfg.maxDynamic);
  }

  // Every match of a function, in the lowering's order: the linear layers and
  // attention (as the target configuration's micro-kernels allow), then the
  // other contractions.
  void matchAll(func::FuncOp f);
  // Each records its plan and the operations it covers (nothing else may use its buffers).
  bool matchLinear(linalg::GenericOp con);
  // lm_head's block argmax on the epilogue's result seen flat (cs): the flat
  // result's store, the reduction through an expand to [NB, B], its results'
  // fills, the indices' cast and the two stores (their ops into `ops`)
  bool matchArgmax(LinearPlan &p, memref::CollapseShapeOp cs, SmallVectorImpl<Operation *> &ops);
  // decode's K the GEMV unit holds beyond the EX schedule's (K blocks of at most
  // 4080, expandLinear): x packed in SPAD_A, an int32 x in the ACC scratch's bank
  bool gemvHolds(int64_t k) const {
    return cfg.gemvPorts && cfg.gemvKSplit && k % d == 0 && k / d <= 2 * int64_t(lay.sbank) &&
           lay.acc0 + k / d + 2 <= lay.cbank;
  }
  bool matchAttention(linalg::BatchMatmulOp bmm);
  // a fused dispatch's attention core, anchored at the scores' batch matmul, or the
  // packed K cache's contraction (AttnLayerPlan) (plan / cover given: the plan only, not recorded)
  bool matchAttnLayer(linalg::LinalgOp bmm, AttnLayerPlan *plan = nullptr,
                      SmallVector<Operation *> *coverOut = nullptr);
  // a prefill chunk's rows (AttnChunkPlan), anchored at the first row's scores
  bool matchAttnChunk(Block &blk);
  // decode's gated FFN, anchored at the contraction that comes first (FfnPlan)
  bool matchFfn(linalg::GenericOp con);
  // a GEMV of a local x into a local accumulator (GemvAccPlan)
  bool matchGemvAcc(linalg::GenericOp con);
  bool matchContraction(linalg::LinalgOp op);

  std::optional<SmallVector<Range>> loopRanges(linalg::LinalgOp op);
  // an operand of the contraction back to DDR: its element offset per loop
  std::optional<Operand> operandOf(linalg::LinalgOp op, int input);

  llvm::DenseMap<Operation *, LinearPlan> linears;
  llvm::DenseMap<Operation *, AttnPlan> attns;
  llvm::DenseMap<Operation *, ContractPlan> contracts;
  llvm::DenseMap<Operation *, FfnPlan> ffns;
  llvm::DenseMap<Operation *, GemvAccPlan> gemvAccs;
  llvm::DenseMap<Operation *, AttnLayerPlan> attnLayers;
  llvm::DenseMap<Operation *, AttnChunkPlan> attnChunks;
  llvm::DenseSet<Operation *> owned;
  llvm::DenseMap<Operation *, SmallVector<Operation *>> covers;   // anchor -> the operations of its match

 private:
  void record(Operation *anchor, ArrayRef<Operation *> ops);
  TargetConfig cfg;
  int64_t d;
  ::sa::Layout lay;
};

}  // namespace mlir::iree_compiler::sa

#endif  // SA_TRANSFORMS_SAHLKERNELS_H_
