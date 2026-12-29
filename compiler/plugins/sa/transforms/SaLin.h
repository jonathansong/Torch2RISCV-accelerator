// Values derived from push constants (docs/iree_compiler_plan.md §6.8), shared
// by the C3/C4 code generator and the C5 passes.
#ifndef SA_TRANSFORMS_SALIN_H_
#define SA_TRANSFORMS_SALIN_H_

#include <cstdint>
#include <optional>
#include <tuple>

#include "mlir/IR/Value.h"

namespace mlir::iree_compiler::sa {

// ((C * mul) >> shift) + add, C = push constant `ord` (or none: add only).
struct Lin {
  int ord = -1;
  int64_t mul = 1;
  int shift = 0;
  int64_t add = 0;
  bool isConst() const { return ord < 0; }
  bool operator<(const Lin &o) const {
    return std::tie(ord, mul, shift, add) < std::tie(o.ord, o.mul, o.shift, o.add);
  }
  bool operator==(const Lin &o) const { return !(*this < o) && !(o < *this); }
};

// The Lin of an index / integer value (push constants through casts,
// util.assume.int, 64-bit lo | hi << 32, * and + by constants; a clamp
// min(x, c) of a dynamic length's Lin that never reaches c, see below).
std::optional<Lin> linOf(Value v);

// The target's max_dynamic: a dynamic length (a workload ordinal) is at most it,
// so min(x, c) of a Lin x of one is x when x(max_dynamic) <= c (a slice's bound
// IREE clamps an offset to, e.g. the packed K cache's group at T / 16). 0: no
// clamp is taken. The same for every dispatch of a compile (set by the lowering).
void setLinMaxDynamic(int64_t maxDynamic);

// v a dynamic length (a workload ordinal through casts and + * / >> by constants).
bool isDynamicLength(Value v);

}  // namespace mlir::iree_compiler::sa

#endif  // SA_TRANSFORMS_SALIN_H_
