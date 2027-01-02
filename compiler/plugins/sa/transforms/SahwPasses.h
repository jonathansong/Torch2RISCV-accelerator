// Passes and serialization on the sahw dialect (docs/iree_compiler_plan.md §8.4).
#ifndef SA_TRANSFORMS_SAHWPASSES_H_
#define SA_TRANSFORMS_SAHWPASSES_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "SahwDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::sa {

// One register setup entry of sa-desc version 2 (compiler/runtime/tools/sadesc.py):
// value = ((push constant * mul) >> shift) + add (constant -1: add only),
// for BASE also + the binding's physical address.
struct SetupEntry {
  enum Kind : uint8_t { BASE = 0, PARAM = 1 } kind;
  uint8_t reg, binding;
  int16_t constant;
  int32_t mul;
  uint8_t shift;
  int32_t add;
};

// The hardware parameters of an sa executable target (#hal.executable.target
// configuration; §8.9 item 1): the code generator reads them from here only.
struct TargetConfig {
  int64_t d = 8;
  int64_t spadBytes = 128 * 1024;    // per SPAD (two banks)
  int64_t accBytes = 256 * 1024;     // ACC (two banks)
  int64_t maxDynamic = 256;          // upper bound of a dynamic dimension
  int64_t dynFields = 2;             // dynamic fields per descriptor
  int64_t bases = 16, params = 8;    // BASE / PARAM registers (BASE15: prefixes)
  int64_t gemvPorts = 0;             // K2b streaming GEMV unit (LD mode GEMV) and its read ports; 0: none
  int64_t gemvMr = 1;                // rows of x per GEMV command the unit takes (GEMV_MR; docs/multirow_gemv_design.md §4)
  int64_t gemvRpitch = 0;            // the unit takes a GEMV row pitch (CAPS bit 29; docs/multirow_gemv_design.md §4.7)
  int64_t gemvKSplit = 1;            // decode's GEMV over a K beyond 4080 in K blocks (WP6; 0: such layers on EX)
  int64_t attnBlock = 0;             // C6.5: rows of T per block of the tiled q . K^T (0: 128; at most one SPAD_B bank)
  int64_t chunkBlock = 0;            // keys per block of a prefill chunk's attention kernel (0: 64; docs/fusion_design.md §6.7)
  int64_t argmax = 0;                // the unit's REDUCE ARGMAX (CAPS bit 31; docs/device_argmax_design.md)
  static TargetConfig fromAttr(DictionaryAttr config);
  // What the command encoding allows (empty if valid): D 8 or 16, the local
  // memories powers of two of at most 2^16 words (16-bit local addresses).
  std::string invalid() const;
  void addTo(Builder &b, SmallVectorImpl<NamedAttribute> &attrs) const;
  // not a hardware parameter: the micro-kernels sahl-to-sahw may use (§8.8)
  bool ukernel(StringRef name) const;
  std::string ukernels = "all";
  // not a hardware parameter: sahl-tile plans its pieces for ACC / 2^tileShrink
  // (SaCodegen retries a dispatch whose lowering ran out of ACC with 1, 2, 3)
  int64_t tileShrink = 0;
};

// Code generation of every export (SaCodegen.cpp): the C5 pipeline
// (SahlPasses.h) on a copy of the dispatch function, the sahw.template into
// the variant's inner module. A dispatch it cannot compile is an error, or
// with allowUnsupported a warning and an export that faults when run.
// report: one line per export on stderr.
std::unique_ptr<Pass> createSaDropHostVariantsPass();
std::unique_ptr<Pass> createSaCodegenPass(bool allowUnsupported, const std::string &ukernels = "all",
                                          bool report = false, bool hostFallback = false,
                                          const std::string &hostDispatches = "");
// A computed entry's positions padded to one stride (sahw.jump, sahw.entry, sahw.nop).
std::unique_ptr<Pass> createSahwEntriesPass();
// The body's leading loads -> sahw.head, for exports that do not touch SPAD_B.
std::unique_ptr<Pass> createSahwSplitHeadPass();
// BASE registers from 0, register-setup PARAMs from 0, private PARAMs from 7 down.
std::unique_ptr<Pass> createSahwAssignRegistersPass();
void registerSahwPasses();

// One export as sa-desc v3 wants it (SahwSerialize.cpp).
struct SerializedExport {
  std::string templ;                 // descriptors: prefix (+ RET), head (+ RET), body (+ RET)
  std::vector<SetupEntry> setup;
  uint32_t prefix = 0, prefixReads = 0, writes = 0, reads = 0, head = 0, flags = 0, prefixReg = 0;
  uint32_t cycles = 0;
};
LogicalResult serializeTemplate(sahw::TemplateOp t, SerializedExport &out);

// The export as LLVM IR of a function issuing its commands over PCPI from the
// PicoRV32 (SahwToRiscv.cpp, docs/riscv_backend_design.md §9), from its
// serialized descriptors; riscvSymbol: the function's name.
// d: the array's D (a GEMV of two rows of x is issued as two, x's row 1 at K / D
// words after row 0's).
LogicalResult emitRiscvLL(sahw::TemplateOp t, const SerializedExport &se, int64_t d, std::string &ll);
std::string riscvSymbol(StringRef exportName);
// The bindings the export's RISC-V code reads or writes from the core itself
// (not through the DMA), one bit each (docs/ddr_addressing_d0.md, D0-C): the
// raw Top-k's buffers, and the bindings plan A's LDPARAMs read (all of them for
// an LDPARAM without a base). The core reaches only the low DDR.
uint32_t coreAccessMask(sahw::TemplateOp t);
// S4: the exports of one executable compiled in-process to rv32imc code, one
// position-independent blob per export (no relocations, no data); an error when
// iree-compile lacks LLVM's RISCV target (SA_HAVE_RISCV).
LogicalResult compileRiscv(ArrayRef<sahw::TemplateOp> ts, ArrayRef<const SerializedExport *> ses, int64_t d,
                           std::vector<std::string> &code, Operation *where);

}  // namespace mlir::iree_compiler::sa

#endif  // SA_TRANSFORMS_SAHWPASSES_H_
