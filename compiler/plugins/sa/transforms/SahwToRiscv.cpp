// sahw.template -> LLVM IR of a function that issues the export's commands
// over PCPI from the PicoRV32 (docs/riscv_backend_design.md §9: plan A's code
// generator, S1). One function per export:
//   void <export>(const uint32_t *bindings, const uint32_t *push_constants)
// - registers become stack slots (promoted by the optimizer): sahw.base =
//   binding address + f(push constant), sahw.param = f(push constant) with
//   f(c) = add + ((c * mul) >> shift) in 64-bit arithmetic (sa_loader.c),
//   sahw.private = 0;
// - each command is specialized at compile time: its descriptor words as the
//   serializer encodes them are constants, the dynamic fields applied in the
//   IR (the fetch unit's rule), the DDR address relocated by its BASE; then
//   the PCPI operations of the command (the configuration keys it uses, then
//   the command: sa_rv_mat_cfg / sa_rv_mat_load / ..., one custom instruction
//   each in firmware/rv/sa_rv_rt.c). Static fields fold to immediates; a key
//   whose constant value the code already wrote is not written again (the
//   values tracked through the template; unknown at entry and at a loop's
//   head, the body's end state after it: the body runs at least once);
// - control flow is compiled: LOOP_END a loop (the count, possibly from a
//   PARAM, taken when it is first reached; k1 += s1, k2 += s2 after every
//   pass), SETREG assignments, LDPARAM a call sa_rv_ldparam(address) (a fence,
//   then a load) times mul plus add.
// The template's prefix, head and body run in that order. The IR has no
// target triple or data layout (i32 / i64 values and the two pointers only):
// the same file compiles for riscv32 and for the host's checks.
#include <cstring>
#include <functional>

#include "SahwPasses.h"
#include <map>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"
#ifdef SA_HAVE_RISCV
#include <mutex>

#include "llvm/IR/LegacyPassManager.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"
extern "C" {
void LLVMInitializeRISCVTargetInfo();
void LLVMInitializeRISCVTarget();
void LLVMInitializeRISCVTargetMC();
void LLVMInitializeRISCVAsmPrinter();
void LLVMInitializeRISCVAsmParser();
}
#endif

namespace mlir::iree_compiler::sa {
namespace {

constexpr uint32_t OP_LOOP_END = 0x13, OP_RET = 0x16;

struct RvEmitter {
  llvm::LLVMContext &ctx;
  llvm::Module &mod;
  // false: the PCPI primitives as calls of sa_rv_* (portable IR: the host's checks, the sim);
  // true: as riscv32 inline assembly (.insn), compiled in-process (S4)
  bool insn;
  llvm::IRBuilder<> b{ctx};
  llvm::Function *fn = nullptr, *ldparamFn = nullptr, *store32Fn = nullptr;
  llvm::StringMap<llvm::Function *> pcpi;   // sa_rv_<operation>: one PCPI instruction each
  // the configuration keys' values written so far, when constant (mat_cfg, vec_cfg, gemv_cfg)
  std::map<uint32_t, uint64_t> known[3];
  llvm::Type *i32 = nullptr, *i64 = nullptr, *ptr = nullptr;
  llvm::Value *bindArg = nullptr, *pcArg = nullptr;
  llvm::BasicBlock *entry = nullptr;
  llvm::DenseMap<Value, llvm::AllocaInst *> slots;
  std::map<int64_t, llvm::BasicBlock *> entryBlocks;   // a computed entry's positions (sahw.entry)
  const std::string &templ;
  int64_t d = 0;                              // the array's D (a GEMV's x row: K / D words)
  size_t cursor = 0, rows = 0;
  std::string err;

  RvEmitter(llvm::LLVMContext &c, llvm::Module &m, bool asInsn, const std::string &t)
      : ctx(c), mod(m), insn(asInsn), templ(t), rows(t.size() / 64) {
    i32 = llvm::Type::getInt32Ty(ctx);
    i64 = llvm::Type::getInt64Ty(ctx);
    ptr = llvm::PointerType::getUnqual(ctx);
  }

  bool fail(Operation *op, const std::string &m) {
    if (err.empty()) {
      err = m;
      if (op) op->emitError() << "sahw to riscv: " << m;
    }
    return false;
  }
  uint64_t word(size_t row, int i) const {
    uint64_t v;
    std::memcpy(&v, templ.data() + 64 * row + 8 * i, 8);
    return v;
  }
  llvm::Value *c32(uint64_t v) { return llvm::ConstantInt::get(i32, v & 0xFFFFFFFFull); }
  llvm::Value *c64(int64_t v) { return llvm::ConstantInt::get(i64, uint64_t(v)); }

  llvm::AllocaInst *newSlot(const char *name) {
    llvm::IRBuilder<> eb(entry, entry->begin());
    return eb.CreateAlloca(i32, nullptr, name);
  }
  llvm::Value *load(Operation *op, Value v) {
    auto it = slots.find(v);
    if (it == slots.end()) {
      fail(op, "a register defined outside the template");
      return c32(0);
    }
    return b.CreateLoad(i32, it->second);
  }
  void store(Operation *op, Value v, llvm::Value *x) {
    auto it = slots.find(v);
    if (it == slots.end()) {
      fail(op, "a register defined outside the template");
      return;
    }
    b.CreateStore(x, it->second);
  }
  // f(c) = add + ((c * mul) >> shift) (constant -1: add), as sa_loader.c's setup
  llvm::Value *lin(int64_t constant, int64_t mul, int64_t shift, int64_t add) {
    llvm::Value *v = c64(add);
    if (constant >= 0) {
      llvm::Value *p = b.CreateLoad(i32, b.CreateConstGEP1_32(i32, pcArg, unsigned(constant)));
      llvm::Value *x = b.CreateMul(b.CreateZExt(p, i64), c64(mul));
      v = b.CreateAdd(v, b.CreateAShr(x, c64(shift)));
    }
    return b.CreateTrunc(v, i32);
  }
  // a control descriptor's field with its dynamic slots applied (the fetch unit's rule)
  llvm::Value *dynField(Operation *op, size_t row, uint32_t field, uint64_t value, uint64_t mask, ValueRange dyn) {
    llvm::Value *v = c32(value & mask);
    uint32_t hdr = uint32_t(word(row, 0));
    for (unsigned s = 0; s < 2; ++s) {
      uint32_t slot = (hdr >> (16 + 8 * s)) & 0xFF;
      if ((slot & 0xF) != field) continue;
      if (s >= dyn.size()) {
        fail(op, "a dynamic slot without its PARAM");
        return v;
      }
      llvm::Value *p = load(op, dyn[s]);
      v = b.CreateAnd((slot & 0x80) ? b.CreateAdd(v, p) : p, c32(mask));
    }
    return v;
  }
  bool takeRow(Operation *op, size_t &row) {
    if (cursor >= rows) return fail(op, "more operations than descriptors");
    row = cursor++;
    return true;
  }
  llvm::Function *prim(const char *name, unsigned nargs) {
    auto it = pcpi.find(name);
    if (it != pcpi.end()) return it->second;
    SmallVector<llvm::Type *> args(nargs, i32);
    auto *f = llvm::Function::Create(llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), args, false),
                                     llvm::GlobalValue::ExternalLinkage, std::string("sa_rv_") + name, mod);
    pcpi[name] = f;
    return f;
  }
  // .insn r CUSTOM_0 (0x0B), funct3, funct7 (firmware/include/sysarray_intrinsics.h)
  void insnCall(unsigned f3, unsigned f7, llvm::Value *rs1, llvm::Value *rs2, bool memory) {
    auto *fty = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), {i32, i32}, false);
    std::string text = ".insn r 0x0B, " + std::to_string(f3) + ", " + std::to_string(f7) + ", x0, $0, $1";
    b.CreateCall(llvm::InlineAsm::get(fty, text, memory ? "r,r,~{memory}" : "r,r", /*hasSideEffects=*/true),
                 {rs1, rs2});
  }
  void fenceInsn(llvm::Value *mask) {
    auto *fty = llvm::FunctionType::get(i32, {i32}, false);
    b.CreateCall(llvm::InlineAsm::get(fty, ".insn r 0x0B, 4, 1, $0, $1, x0", "=r,r,~{memory}", true), {mask});
  }
  void call(const char *name, std::initializer_list<llvm::Value *> args) {
    if (!insn) {
      b.CreateCall(prim(name, unsigned(args.size())), args);
      return;
    }
    std::vector<llvm::Value *> a(args);
    std::string n(name);
    if (n == "mat_cfg") insnCall(0, 1, a[0], a[1], false);
    else if (n == "mat_load") insnCall(1, 1, a[0], a[1], true);
    else if (n == "mat_store") insnCall(2, 1, a[0], a[1], true);
    else if (n == "mat_exec")                    // rs1 = b << 16 | a, rs2 = acc << 28 | kt << 16 | c (as mat_exec)
      insnCall(3, 1, b.CreateOr(b.CreateShl(a[1], c32(16)), b.CreateAnd(a[0], c32(0xFFFF))),
               b.CreateOr(b.CreateOr(b.CreateShl(a[4], c32(28)), b.CreateShl(b.CreateAnd(a[3], c32(0xFFF)), c32(16))),
                          b.CreateAnd(a[2], c32(0xFFFF))),
               true);
    else if (n == "mat_fence") fenceInsn(a[0]);
    else if (n == "vec_cfg") insnCall(0, 2, a[0], a[1], false);
    else if (n == "vec_run") insnCall(1, 2, a[0], a[1], true);
    else if (n == "gemv_cfg") insnCall(0, 3, a[0], a[1], false);
    else if (n == "gemv_run")                    // rs2 = acc << 28 | (strips - 1) << 16 | c (as gemv_run)
      insnCall(1, 3, a[0],
               b.CreateOr(b.CreateOr(b.CreateShl(a[3], c32(28)),
                                     b.CreateShl(b.CreateAnd(b.CreateSub(a[2], c32(1)), c32(7)), c32(16))),
                          b.CreateAnd(a[1], c32(0xFFFF))),
               true);
    else fail(nullptr, "no instruction for " + n);
  }
  // LDPARAM: the word at a DDR address once the engines are idle (it may have just been stored)
  llvm::Value *ldparam(llvm::Value *addr) {
    if (!insn) {
      if (!ldparamFn)
        ldparamFn = llvm::Function::Create(llvm::FunctionType::get(i32, {i32}, false),
                                           llvm::GlobalValue::ExternalLinkage, "sa_rv_ldparam", mod);
      return b.CreateCall(ldparamFn, {addr});
    }
    fenceInsn(c32(0));
    auto *ld = b.CreateLoad(i32, b.CreateIntToPtr(addr, ptr));
    ld->setVolatile(true);
    return ld;
  }
  // a word at a DDR address, no fence (after one: the Top-k's scores, which its own
  // stores do not touch); the host's form is ldparam's
  llvm::Value *ldword(llvm::Value *addr) {
    if (!insn) return ldparam(addr);
    auto *ld = b.CreateLoad(i32, b.CreateIntToPtr(addr, ptr));
    ld->setVolatile(true);
    return ld;
  }
  // a 32-bit word stored at a DDR address (a scalar kernel's result: the MoE Top-2)
  void store32(llvm::Value *addr, llvm::Value *v) {
    if (!insn) {
      if (!store32Fn)
        store32Fn = llvm::Function::Create(llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), {i32, i32}, false),
                                           llvm::GlobalValue::ExternalLinkage, "sa_rv_store32", mod);
      b.CreateCall(store32Fn, {addr, v});
      return;
    }
    b.CreateStore(v, b.CreateIntToPtr(addr, ptr))->setVolatile(true);
  }
  // a configuration key (table 0 mat_cfg, 1 vec_cfg, 2 gemv_cfg), unless the same constant is there
  void cfg(unsigned table, uint32_t key, llvm::Value *v) {
    static const char *names[3] = {"mat_cfg", "vec_cfg", "gemv_cfg"};
    if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      auto it = known[table].find(key);
      if (it != known[table].end() && it->second == c->getZExtValue()) return;
      known[table][key] = c->getZExtValue();
    } else {
      known[table].erase(key);
    }
    call(names[table], {c32(key), v});
  }
  // bits [lo, lo + n) of a descriptor word (i64) as i32
  llvm::Value *bits(llvm::Value *w, unsigned lo, unsigned n) {
    uint64_t mask = n >= 64 ? ~0ull : ((1ull << n) - 1);
    return b.CreateTrunc(b.CreateAnd(b.CreateLShr(w, c64(lo)), c64(int64_t(mask))), i32);
  }
  // dynamic fields: field -> (word, lsb, width) per opcode (llm/sa_funcsim.py DYN_FIELDS)
  static bool dynField(uint32_t op, uint32_t f, unsigned &wd, unsigned &lsb, unsigned &width) {
    static const uint8_t DMA[6][3] = {{0, 0, 0}, {1, 0, 32}, {2, 0, 16}, {2, 32, 16}, {2, 48, 16}, {3, 0, 32}};
    static const uint8_t EX[8][3] = {{0, 0, 0}, {1, 0, 16}, {1, 16, 16}, {1, 32, 16}, {1, 48, 12},
                                     {2, 0, 12}, {2, 16, 16}, {2, 32, 16}};
    static const uint8_t VE[12][3] = {{0, 0, 0}, {1, 0, 16}, {1, 32, 16}, {2, 0, 16}, {2, 32, 32}, {7, 16, 16},
                                      {7, 0, 16}, {7, 32, 16}, {3, 16, 16}, {6, 0, 32}, {6, 32, 32}, {5, 32, 32}};
    const uint8_t(*t)[3] = op == 1 || op == 2 ? DMA : op == 3 ? EX : op == 4 ? VE : nullptr;
    unsigned n = op == 1 || op == 2 ? 6 : op == 3 ? 8 : op == 4 ? 12 : 0;
    if (!t || f == 0 || f >= n) return false;
    wd = t[f][0];
    lsb = t[f][1];
    width = t[f][2];
    return true;
  }
  bool command(Operation *op, Value base, ValueRange dyn) {
    size_t row;
    if (!takeRow(op, row)) return false;
    if (dyn.size() > 2) return fail(op, "more than two dynamic fields");
    uint32_t hdr = uint32_t(word(row, 0)), opc = hdr & 0xFF;
    llvm::Value *w[8];
    for (int i = 0; i < 8; ++i) w[i] = c64(int64_t(word(row, i)));
    for (unsigned s = 0; s < 2; ++s) {           // the dynamic fields (the fetch unit's rule)
      uint32_t slot = (hdr >> (16 + 8 * s)) & 0xFF, f = slot & 0xF;
      if (!f) continue;
      unsigned wd, lsb, width;
      if (!dynField(opc, f, wd, lsb, width)) return fail(op, "a dynamic field undefined for its command");
      if (s >= dyn.size()) return fail(op, "a dynamic slot without its PARAM");
      uint64_t mask = width >= 64 ? ~0ull : ((1ull << width) - 1);
      llvm::Value *p = b.CreateZExt(load(op, dyn[s]), i64);
      llvm::Value *old = b.CreateAnd(b.CreateLShr(w[wd], c64(lsb)), c64(int64_t(mask)));
      llvm::Value *nv = b.CreateAnd((slot & 0x80) ? b.CreateAdd(old, p) : p, c64(int64_t(mask)));
      w[wd] = b.CreateOr(b.CreateAnd(w[wd], c64(int64_t(~(mask << lsb)))), b.CreateShl(nv, c64(lsb)));
    }
    if (opc != 0x10 && ((hdr >> 11) & 1)) call("mat_fence", {c32(0)});   // FENCE_BEFORE
    llvm::Value *ddr = bits(w[1], 0, 32);
    if ((hdr >> 8) & 1) {
      if (!base) return fail(op, "a relocated command without its BASE");
      ddr = b.CreateAdd(ddr, load(op, base));
    }
    auto isGemv = [&] {
      auto *c = llvm::dyn_cast<llvm::ConstantInt>(bits(w[3], 32, 2));
      return c && c->getZExtValue() == 2;
    };
    if (opc == 0x01 && isGemv()) {
      if (((word(row, 2) >> 28) & 0xF) != 3) return fail(op, "a GEMV result outside ACC (gemv_run takes ACC words)");
      // rows of x (GEMV_MR = 2: w3[60:59] = rows - 1): one gemv_run per row. PCPI's
      // gemv_run takes the rows (rs2[20:19]) but not the row pitch (w4[15:0], row
      // 1's results; 0 on that path), and the shims do not pass the rows: row m
      // reads x from K / D words after row m - 1's and writes its results at the row
      // pitch, or after row m - 1's strips (multirow_gemv_design.md §4.7)
      const uint64_t nrows = ((word(row, 3) >> 59) & 3) + 1, rpitch = word(row, 4) & 0xFFFF;
      if (nrows > 1 && d <= 0) return fail(op, "a GEMV of two rows of x without the array's D");
      llvm::Value *kb = bits(w[2], 48, 16), *xw = bits(w[3], 34, 16), *cst = bits(w[3], 50, 8),
                  *strips = bits(w[2], 32, 16), *c = b.CreateAnd(bits(w[2], 0, 32), c32(0xFFFF));
      cfg(2, 0, kb);                            // SA_GCFG_KBYTES
      cfg(2, 1, bits(w[3], 0, 32));             // SA_GCFG_PITCH
      cfg(2, 2, xw);                            // SA_GCFG_XWORD
      cfg(2, 3, cst);                           // SA_GCFG_CSTEP
      call("gemv_run", {ddr, c, strips, bits(w[3], 58, 1)});
      for (uint64_t m = 1; m < nrows; ++m) {
        xw = b.CreateAdd(xw, b.CreateUDiv(kb, c32(uint64_t(d * d))));
        c = b.CreateAnd(b.CreateAdd(c, rpitch ? c32(rpitch) : b.CreateMul(strips, cst)), c32(0xFFFF));
        cfg(2, 2, xw);
        call("gemv_run", {ddr, c, strips, bits(w[3], 58, 1)});
      }
    } else if (opc == 0x01) {
      if (!llvm::isa<llvm::ConstantInt>(bits(w[3], 32, 2))) return fail(op, "a dynamic LD mode");
      cfg(0, 0, bits(w[2], 32, 16));            // SA_CFG_LD_ROWS
      cfg(0, 1, bits(w[2], 48, 16));            // SA_CFG_LD_ROW_BYTES
      cfg(0, 2, bits(w[3], 0, 32));             // SA_CFG_LD_PITCH
      cfg(0, 3, bits(w[3], 32, 2));             // SA_CFG_LD_MODE
      call("mat_load", {ddr, bits(w[2], 0, 32)});
    } else if (opc == 0x02) {
      cfg(0, 4, bits(w[2], 32, 16));            // SA_CFG_ST_ROWS
      cfg(0, 5, bits(w[2], 48, 16));            // SA_CFG_ST_ROW_BYTES
      cfg(0, 6, bits(w[3], 0, 32));             // SA_CFG_ST_PITCH
      call("mat_store", {ddr, bits(w[2], 0, 32)});
    } else if (opc == 0x03) {
      cfg(0, 7, bits(w[2], 0, 12));             // SA_CFG_EX_REPEAT
      cfg(0, 8, bits(w[2], 16, 16));            // SA_CFG_EX_B_STEP
      cfg(0, 9, bits(w[2], 32, 16));            // SA_CFG_EX_C_STEP
      cfg(0, 10, bits(w[2], 48, 16));           // SA_CFG_EX_C_ROW
      call("mat_exec", {bits(w[1], 0, 16), bits(w[1], 16, 16), bits(w[1], 32, 16), bits(w[1], 48, 12),
                        bits(w[1], 60, 1)});
    } else if (opc == 0x04) {
      static const unsigned K[16][3] = {{3, 0, 8},   {2, 32, 32}, {2, 0, 32},  {3, 8, 6},  {3, 16, 16}, {3, 32, 16},
                                        {3, 48, 5},  {4, 0, 32},  {4, 32, 32}, {5, 0, 32}, {3, 53, 11}, {5, 32, 32},
                                        {6, 0, 32},  {6, 32, 32}, {7, 0, 32},  {7, 32, 32}};
      for (unsigned k = 0; k < 16; ++k) cfg(1, k, bits(w[K[k][0]], K[k][1], K[k][2]));   // SA_VCFG_*
      call("vec_run", {bits(w[1], 0, 32), bits(w[1], 32, 32)});
    } else if (opc == 0x10) {
      call("mat_fence", {bits(w[1], 0, 4)});
    } else {
      return fail(op, "an unexpected command");
    }
    return err.empty();
  }

  bool emitBlock(Block &blk) {
    for (Operation &opRef : blk) {
      Operation *op = &opRef;
      if (auto o = dyn_cast<sahw::LoopOp>(op)) {
        llvm::AllocaInst *iSlot = newSlot("loop.i"), *cntSlot = newSlot("loop.count");
        b.CreateStore(c32(0), iSlot);
        b.CreateStore(c32(0), cntSlot);
        auto *body = llvm::BasicBlock::Create(ctx, "loop", fn);
        auto *exit = llvm::BasicBlock::Create(ctx, "loop.end", fn);
        b.CreateBr(body);
        b.SetInsertPoint(body);
        for (auto &k : known) k.clear();          // (reached from before and from the body's end)
        if (!emitBlock(o.getRegion().front())) return false;
        size_t row;
        if (!takeRow(op, row)) return false;
        if ((word(row, 0) & 0xFF) != OP_LOOP_END) return fail(op, "LOOP_END expected");
        llvm::Value *i = b.CreateLoad(i32, iSlot);
        llvm::Value *count = dynField(op, row, 1, uint64_t(o.getCount()), 0xFFFF, o.getDyn());
        llvm::Value *cnt = b.CreateSelect(b.CreateICmpEQ(i, c32(0)), count, b.CreateLoad(i32, cntSlot));
        b.CreateStore(cnt, cntSlot);
        store(op, o.getK1(), b.CreateAdd(load(op, o.getK1()), c32(uint64_t(o.getS1()))));
        store(op, o.getK2(), b.CreateAdd(load(op, o.getK2()), c32(uint64_t(o.getS2()))));
        llvm::Value *next = b.CreateAdd(i, c32(1));
        b.CreateStore(next, iSlot);
        b.CreateCondBr(b.CreateICmpULT(next, cnt), body, exit);
        b.SetInsertPoint(exit);
      } else if (auto o = dyn_cast<sahw::JumpOp>(op)) {
        // the computed entry: PARAM = S * stride, a switch to entry S
        size_t row;
        if (!takeRow(op, row)) return false;
        if (o.getDyn().size() != 1 || o.getStride() <= 0) return fail(op, "a jump without its entries' stride");
        llvm::Value *p = load(op, o.getDyn()[0]);
        int64_t n = 0;
        for (Operation *x = op->getNextNode(); x; x = x->getNextNode())
          if (auto e = dyn_cast<sahw::EntryOp>(x)) {
            entryBlocks[e.getIndex()] = llvm::BasicBlock::Create(ctx, "entry" + std::to_string(e.getIndex()), fn);
            ++n;
          }
        if (!n || !entryBlocks.count(0)) return fail(op, "a jump without entries");
        auto *sw = b.CreateSwitch(p, entryBlocks[0], unsigned(n));
        for (auto &[i, bb] : entryBlocks)
          if (i) sw->addCase(llvm::cast<llvm::ConstantInt>(c32(uint64_t(i * o.getStride()))), bb);
      } else if (auto o = dyn_cast<sahw::EntryOp>(op)) {
        llvm::BasicBlock *&eb = entryBlocks[o.getIndex()];
        if (!eb) eb = llvm::BasicBlock::Create(ctx, "entry" + std::to_string(o.getIndex()), fn);
        if (!b.GetInsertBlock()->hasTerminator()) b.CreateBr(eb);
        b.SetInsertPoint(eb);
        for (auto &k : known) k.clear();          // (reached from the jump and from the position before)
      } else if (isa<sahw::NopOp>(op)) {
        size_t row;
        if (!takeRow(op, row)) return false;
      } else if (auto o = dyn_cast<sahw::SetRegOp>(op)) {
        size_t row;
        if (!takeRow(op, row)) return false;
        auto vals = o.getValues();
        if (vals.size() != o.getTargets().size()) return fail(op, "SETREG values and targets differ");
        // the values with their dynamic fields first, then the assignments
        SmallVector<llvm::Value *> vs;
        for (size_t k = 0; k < vals.size(); ++k)
          vs.push_back(dynField(op, row, uint32_t(k + 1), uint64_t(vals[k]), 0xFFFFFFFFull, o.getDyn()));
        for (size_t k = 0; k < vals.size(); ++k) {
          Value t = o.getTargets()[k];
          store(op, t, ((o.getAddMask() >> k) & 1) ? b.CreateAdd(load(op, t), vs[k]) : vs[k]);
        }
      } else if (auto o = dyn_cast<sahw::LdParamOp>(op)) {
        size_t row;
        if (!takeRow(op, row)) return false;
        llvm::Value *a = dynField(op, row, 1, uint64_t(o.getAddr()), 0xFFFFFFFFull, o.getDyn());
        if (o.getBase()) a = b.CreateAdd(a, load(op, o.getBase()));
        llvm::Value *v = ldparam(a);
        v = b.CreateAdd(b.CreateMul(v, c32(uint64_t(o.getMul()) & 0xFFFF)), c32(uint64_t(o.getAdd())));
        store(op, o.getTarget(), v);
      } else if (auto o = dyn_cast<sahw::LdOp>(op)) {
        if (!command(op, o.getBase(), o.getDyn())) return false;
      } else if (auto o = dyn_cast<sahw::StOp>(op)) {
        if (!command(op, o.getBase(), o.getDyn())) return false;
      } else if (auto o = dyn_cast<sahw::ExOp>(op)) {
        if (!command(op, Value(), o.getDyn())) return false;
      } else if (auto o = dyn_cast<sahw::VeOp>(op)) {
        if (!command(op, Value(), o.getDyn())) return false;
      } else if (auto o = dyn_cast<sahw::TransposeOp>(op)) {
        if (!command(op, Value(), o.getDyn())) return false;
      } else if (isa<sahw::FenceOp>(op)) {
        if (!command(op, Value(), ValueRange())) return false;
      } else {
        return fail(op, "unexpected operation " + op->getName().getStringRef().str());
      }
      if (!err.empty()) return false;
    }
    return true;
  }
  // the RET closing a section
  bool skipRet(Operation *op) {
    if (cursor >= rows || (word(cursor, 0) & 0xFF) != OP_RET) return fail(op, "RET expected after a section");
    ++cursor;
    return true;
  }
};

}  // namespace

uint32_t coreAccessMask(sahw::TemplateOp t) {
  const int64_t n = t.getBindings();
  const uint32_t all = n >= 16 ? 0xFFFFu : (1u << n) - 1;
  uint32_t mask = 0;
  if (t->hasAttr("sa.moe.raw_topk")) {
    // buildRawTopk's buffers: [binding, constant, mul, shift, add, offset] each
    auto addresses = t->getAttrOfType<DenseI64ArrayAttr>("sa.moe.addresses");
    if (!addresses) return all;
    auto f = addresses.asArrayRef();
    for (size_t i = 0; i + 6 <= f.size(); i += 6) {
      if (f[i] >= 0 && f[i] < n) mask |= 1u << f[i];
      else if (f[i] != -1) return all;
    }
    return mask;
  }
  t.walk([&](sahw::LdParamOp o) {
    auto base = o.getBase() ? o.getBase().getDefiningOp<sahw::BaseOp>() : sahw::BaseOp();
    mask |= base && base.getBinding() >= 0 && base.getBinding() < n ? 1u << base.getBinding() : all;
  });
  return mask;
}

std::string riscvSymbol(StringRef exportName) {
  std::string s;
  for (char c : exportName) s.push_back(std::isalnum(static_cast<unsigned char>(c)) ? c : '_');
  return s;
}

namespace {
// An MoE router's Top-k (docs/moe_native_lowering_design.md §16, §23), integer
// operations only: rv32imc has no F extension, and this code table cannot
// contain calls to soft-float helpers. Each score becomes an unsigned key in
// the order of the f32 values (±0 one key: the comparison is ordered), and
// enters a descending list of k (key, value, id) in the stack only if it
// beats the k-th key: on the PicoRV32 every instruction is fetched from DDR,
// so most scores cost one load, the key and one compare. Scanning the ids in
// increasing order with a strict comparison keeps the lower id first on equal
// scores, the topk's order. A NaN score is never selected (the topk's ordered > never
// prefers it).
// for (i = from; i < to; ++i) body(i), the bounds i32 values (no pass if from >= to)
void emitLoop(RvEmitter &e, const char *name, llvm::Value *from, llvm::Value *to,
              const std::function<void(llvm::Value *)> &body) {
  auto &b = e.b;
  llvm::AllocaInst *slot = e.newSlot(name);
  b.CreateStore(from, slot);
  auto *head = llvm::BasicBlock::Create(e.ctx, std::string(name) + ".head", e.fn);
  auto *in = llvm::BasicBlock::Create(e.ctx, std::string(name) + ".body", e.fn);
  auto *out = llvm::BasicBlock::Create(e.ctx, std::string(name) + ".end", e.fn);
  b.CreateBr(head);
  b.SetInsertPoint(head);
  llvm::Value *i = b.CreateLoad(e.i32, slot);
  b.CreateCondBr(b.CreateICmpULT(i, to), in, out);
  b.SetInsertPoint(in);
  body(i);
  b.CreateStore(b.CreateAdd(b.CreateLoad(e.i32, slot), e.c32(1)), slot);
  b.CreateBr(head);
  b.SetInsertPoint(out);
}

// The grouping of a prefill chunk's M rows by expert (docs/moe_prefill_design.md
// §4.3; the table's layout: FormMoeRegions.cpp, iree-sa-group-moe-rows), from the
// M k ids the Top-k left in the stack:
// - count[e] over the ids; P = sum ceil(count[e] / 2), S = P_max - P; base[e] =
//   S + the pairs of the experts before e;
// - the words below S's pairs and slots 0, then S;
// - the ids in (r, j) order: the f-th slot of expert e (f counted per expert) is
//   slot 2 (base[e] + f / 2) + f % 2, its row r; an even f also writes the pair's
//   expert, and r into the next slot too (an odd group's dummy: a later slot of
//   the expert overwrites it, the stores in program order); the slot of (r, j);
// - with a weight stride (G3), an even f also the pair's expert * wstride, the
//   byte offset of its slice of a packed table (0 below S).
// Integer operations only; stack: 2 E words and the M k id bytes.
void buildGrouping(RvEmitter &e, int64_t rows, int64_t k, int64_t experts, int64_t pmax, int64_t wstride,
                   llvm::ArrayType *allArr, llvm::Value *allIds, llvm::Value *table) {
  auto &b = e.b;
  // (no memset for the zeroing loops: the code is taken without linking)
  e.fn->addFnAttr("no-builtins");
  auto *i8 = llvm::Type::getInt8Ty(e.ctx);
  auto *earr = llvm::ArrayType::get(e.i32, uint64_t(experts));
  llvm::Value *base, *fill;
  {
    llvm::IRBuilder<> eb(e.entry, e.entry->begin());
    base = eb.CreateAlloca(earr, nullptr, "group.base");
    fill = eb.CreateAlloca(earr, nullptr, "group.fill");
  }
  auto at = [&](llvm::Value *a, llvm::Value *j) { return b.CreateInBoundsGEP(earr, a, {e.c32(0), j}); };
  auto idAt = [&](llvm::Value *n) {
    return b.CreateZExt(b.CreateLoad(i8, b.CreateInBoundsGEP(allArr, allIds, {e.c32(0), n})), e.i32);
  };
  auto word = [&](llvm::Value *index) { return b.CreateAdd(table, b.CreateShl(index, e.c32(2))); };
  const uint32_t slotsAt = uint32_t(1 + pmax), combineAt = uint32_t(1 + 3 * pmax),
                 wAt = uint32_t(1 + 3 * pmax + rows * k);
  llvm::Value *E = e.c32(uint32_t(experts)), *MK = e.c32(uint32_t(rows * k)), *zero = e.c32(0);
  emitLoop(e, "group.zero", zero, E, [&](llvm::Value *x) {
    b.CreateStore(zero, at(base, x));
    b.CreateStore(zero, at(fill, x));
  });
  emitLoop(e, "group.count", zero, MK, [&](llvm::Value *n) {
    llvm::Value *p = at(base, idAt(n));
    b.CreateStore(b.CreateAdd(b.CreateLoad(e.i32, p), e.c32(1)), p);
  });
  // the pairs: P, then each expert's first pair from S
  llvm::AllocaInst *pSlot = e.newSlot("group.p");
  b.CreateStore(zero, pSlot);
  emitLoop(e, "group.pairs", zero, E, [&](llvm::Value *x) {
    llvm::Value *c = b.CreateLoad(e.i32, at(base, x));
    llvm::Value *p = b.CreateLoad(e.i32, pSlot);
    b.CreateStore(p, at(base, x));
    b.CreateStore(b.CreateAdd(p, b.CreateLShr(b.CreateAdd(c, e.c32(1)), e.c32(1))), pSlot);
  });
  llvm::Value *S = b.CreateSub(e.c32(uint32_t(pmax)), b.CreateLoad(e.i32, pSlot));
  llvm::AllocaInst *sSlot = e.newSlot("group.s");
  b.CreateStore(S, sSlot);
  emitLoop(e, "group.base", zero, E, [&](llvm::Value *x) {
    b.CreateStore(b.CreateAdd(b.CreateLoad(e.i32, at(base, x)), b.CreateLoad(e.i32, sSlot)), at(base, x));
  });
  e.store32(word(zero), b.CreateLoad(e.i32, sSlot));
  emitLoop(e, "group.unused", zero, b.CreateLoad(e.i32, sSlot), [&](llvm::Value *p) {
    e.store32(word(b.CreateAdd(p, e.c32(1))), zero);
    llvm::Value *sl = b.CreateAdd(b.CreateShl(p, e.c32(1)), e.c32(slotsAt));
    e.store32(word(sl), zero);
    e.store32(word(b.CreateAdd(sl, e.c32(1))), zero);
    if (wstride) e.store32(word(b.CreateAdd(p, e.c32(wAt))), zero);
  });
  emitLoop(e, "group.place", zero, MK, [&](llvm::Value *n) {
    llvm::Value *x = idAt(n);
    llvm::Value *f = b.CreateLoad(e.i32, at(fill, x));
    b.CreateStore(b.CreateAdd(f, e.c32(1)), at(fill, x));
    llvm::Value *p = b.CreateAdd(b.CreateLoad(e.i32, at(base, x)), b.CreateLShr(f, e.c32(1)));
    llvm::Value *slot = b.CreateOr(b.CreateShl(p, e.c32(1)), b.CreateAnd(f, e.c32(1)));
    llvm::Value *r = b.CreateUDiv(n, e.c32(uint32_t(k)));
    llvm::Value *slotWord = b.CreateAdd(slot, e.c32(slotsAt));
    e.store32(word(slotWord), r);
    auto *first = llvm::BasicBlock::Create(e.ctx, "group.first", e.fn);
    auto *join = llvm::BasicBlock::Create(e.ctx, "group.placed", e.fn);
    b.CreateCondBr(b.CreateICmpEQ(b.CreateAnd(f, e.c32(1)), zero), first, join);
    b.SetInsertPoint(first);
    e.store32(word(b.CreateAdd(p, e.c32(1))), x);
    e.store32(word(b.CreateAdd(slotWord, e.c32(1))), r);
    if (wstride) e.store32(word(b.CreateAdd(p, e.c32(wAt))), b.CreateMul(x, e.c32(uint32_t(wstride))));
    b.CreateBr(join);
    b.SetInsertPoint(join);
    e.store32(word(b.CreateAdd(n, e.c32(combineAt))), slot);
  });
}

LogicalResult buildRawTopk(RvEmitter &e, sahw::TemplateOp t) {
  auto expertsAttr = t->getAttrOfType<IntegerAttr>("sa.moe.raw_topk");
  auto kAttr = t->getAttrOfType<IntegerAttr>("sa.moe.top_k");
  auto addresses = t->getAttrOfType<DenseI64ArrayAttr>("sa.moe.addresses");
  // the grouping after the Top-k (docs/moe_prefill_design.md §4.3): [M, k, E, P_max], its table a 4th buffer
  auto groupAttr = t->getAttrOfType<DenseI64ArrayAttr>("sa.moe.group");
  const int nbuf = groupAttr ? 4 : 3;
  if (!expertsAttr || !kAttr || !addresses || addresses.size() != size_t(6 * nbuf))
    return t.emitError("sa riscv: invalid raw Top-k metadata");
  int64_t experts = expertsAttr.getInt(), k = kAttr.getInt();
  auto rowsAttr = t->getAttrOfType<IntegerAttr>("sa.moe.rows");
  int64_t rows = rowsAttr ? rowsAttr.getInt() : 1;
  if (rows < 1 || rows > 64) return t.emitError("sa riscv: Top-k of ") << rows << " rows not supported";
  // the ids as i64 (the dispatch's extension, M rows): the id, then its sign word 0
  const bool ids64 = t->hasAttr("sa.moe.ids64");
  const uint32_t idBytes = ids64 ? 8 : 4;
  if (experts < 2 || experts > 256 || k < 1 || k >= experts || k > 16)
    return t.emitError("sa riscv: Top-") << k << " of " << experts << " experts not supported";
  auto fields = addresses.asArrayRef();
  // the three buffers' DDR addresses (i32); the words read through sa_rv_ldparam
  // and written through sa_rv_store32, so the portable IR runs on the host's
  // sim transport too (docs/moe_native_lowering_design.md §16)
  int64_t pmax = 0, wstride = 0;
  if (groupAttr) {
    // [M, k, E, P_max] or with the weight stride (G3) [M, k, E, P_max, wstride]
    auto g = groupAttr.asArrayRef();
    pmax = g.size() >= 4 ? g[3] : 0;
    wstride = g.size() == 5 ? g[4] : 0;
    int64_t slots = rows * k, odd = std::min(experts, slots);
    if ((odd - slots) % 2) --odd;
    if ((g.size() != 4 && g.size() != 5) || g[0] != rows || g[1] != k || g[2] != experts ||
        pmax != (slots + odd) / 2 || experts > 255 || slots > 1024 || wstride < 0 ||
        (experts - 1) * wstride >= (int64_t(1) << 31))
      return t.emitError("sa riscv: an MoE grouping not supported (rows ") << rows << ", Top-" << k << ")";
  }
  llvm::Value *addrs[4] = {};
  for (int i = 0; i < nbuf; ++i) {
    auto a = fields.slice(6 * i, 6);
    // (the ids of a grouped Top-k that nothing else reads, G3: no buffer, binding -1)
    if (i == 2 && groupAttr && a[0] == -1) continue;
    if (a[0] < 0 || a[0] >= t.getBindings() || a[3] < 0 || a[3] > 63 || a[5] < 0)
      return t.emitError("sa riscv: invalid raw Top-k binding or offset");
    auto phys = e.b.CreateLoad(e.i32, e.b.CreateConstGEP1_32(e.i32, e.bindArg, unsigned(a[0])));
    addrs[i] = e.b.CreateAdd(phys, e.b.CreateAdd(e.lin(a[1], a[2], a[3], a[4]), e.c32(a[5])));
  }
  auto &b = e.b;
  auto *arr = llvm::ArrayType::get(e.i32, uint64_t(k));
  llvm::Value *keys, *vals, *ids, *allIds = nullptr;
  // (the grouping: every row's ids, one byte each, in the stack: M k bytes)
  auto *allArr = llvm::ArrayType::get(llvm::Type::getInt8Ty(e.ctx), uint64_t(rows * k));
  {
    llvm::IRBuilder<> eb(e.entry, e.entry->begin());
    keys = eb.CreateAlloca(arr, nullptr, "topk.keys");
    vals = eb.CreateAlloca(arr, nullptr, "topk.values");
    ids = eb.CreateAlloca(arr, nullptr, "topk.ids");
    if (groupAttr) allIds = eb.CreateAlloca(allArr, nullptr, "group.ids");
  }
  auto at = [&](llvm::Value *a, llvm::Value *j) { return b.CreateInBoundsGEP(arr, a, {e.c32(0), j}); };
  // the rows one after the other (a prefill chunk's M, docs/moe_prefill_design.md
  // G2): the three addresses advance by a row of each buffer
  // SA_RV_STAMPS=1 (a measurement, the board's form only): a grouped Top-k adds
  // its cycles and instructions (rdcycle, rdinstret) to mailbox words 0xE0..0xF0:
  // the Top-k's cycles, the grouping's, the Top-k's instructions, the grouping's, the calls
  const bool stamps = groupAttr && e.insn && getenv("SA_RV_STAMPS");
  auto counter = [&](const char *which) {
    auto *fty = llvm::FunctionType::get(e.i32, false);
    return b.CreateCall(llvm::InlineAsm::get(fty, std::string(which) + " $0", "=r", /*hasSideEffects=*/true));
  };
  auto accumulate = [&](uint32_t off, llvm::Value *v) {
    llvm::Value *a = b.CreateIntToPtr(e.c32(0xC0001F00u + off), e.ptr);
    auto *old = b.CreateLoad(e.i32, a);
    old->setVolatile(true);
    b.CreateStore(b.CreateAdd(old, v), a)->setVolatile(true);
  };
  llvm::Value *c0 = stamps ? counter("rdcycle") : nullptr, *n0 = stamps ? counter("rdinstret") : nullptr;
  // one fence for the call: the scores were stored by an earlier dispatch, and
  // nothing here issues a command (a fence per score was 512 a prefill chunk's
  // call, docs/moe_prefill_design.md §16.4); SA_RV_TOPK_FENCE=1: as before
  const bool fenceEach = getenv("SA_RV_TOPK_FENCE") != nullptr;
  if (e.insn && !fenceEach) e.fenceInsn(e.c32(0));
  llvm::AllocaInst *rSlot = e.newSlot("topk.row");
  b.CreateStore(e.c32(0), rSlot);
  auto *rowLoop = llvm::BasicBlock::Create(e.ctx, "topk.row", e.fn);
  b.CreateBr(rowLoop);
  b.SetInsertPoint(rowLoop);
  {
    llvm::Value *r = b.CreateLoad(e.i32, rSlot);
    addrs[0] = b.CreateAdd(addrs[0], b.CreateMul(r, e.c32(uint32_t(4 * experts))));
    addrs[1] = b.CreateAdd(addrs[1], b.CreateMul(r, e.c32(uint32_t(4 * k))));
    if (addrs[2]) addrs[2] = b.CreateAdd(addrs[2], b.CreateMul(r, e.c32(uint32_t(idBytes * k))));
  }
  // the topk's initialization: -inf and the largest id, below every key (key 0: no f32 maps to it)
  for (int64_t j = 0; j < k; ++j) {
    b.CreateStore(e.c32(0), at(keys, e.c32(j)));
    b.CreateStore(e.c32(0xFF800000), at(vals, e.c32(j)));
    b.CreateStore(e.c32(0x7FFFFFFF), at(ids, e.c32(j)));
  }
  llvm::AllocaInst *iSlot = e.newSlot("topk.i"), *jSlot = e.newSlot("topk.j");
  b.CreateStore(e.c32(0), iSlot);
  auto *loop = llvm::BasicBlock::Create(e.ctx, "topk.loop", e.fn);
  auto *insert = llvm::BasicBlock::Create(e.ctx, "topk.insert", e.fn);
  auto *test = llvm::BasicBlock::Create(e.ctx, "topk.test", e.fn);
  auto *move = llvm::BasicBlock::Create(e.ctx, "topk.move", e.fn);
  auto *place = llvm::BasicBlock::Create(e.ctx, "topk.place", e.fn);
  auto *next = llvm::BasicBlock::Create(e.ctx, "topk.next", e.fn);
  auto *done = llvm::BasicBlock::Create(e.ctx, "topk.done", e.fn);
  b.CreateBr(loop);

  b.SetInsertPoint(loop);
  llvm::Value *i = b.CreateLoad(e.i32, iSlot);
  llvm::Value *sAddr = b.CreateAdd(addrs[0], b.CreateShl(i, e.c32(2)));
  llvm::Value *x = fenceEach ? e.ldparam(sAddr) : e.ldword(sAddr);
  llvm::Value *xc = b.CreateSelect(b.CreateICmpEQ(b.CreateAnd(x, e.c32(0x7FFFFFFF)), e.c32(0)), e.c32(0), x);
  llvm::Value *key = b.CreateXor(xc, b.CreateOr(b.CreateAShr(xc, e.c32(31)), e.c32(0x80000000)));
  // NaN: key 0, never above the k-th (the topk's ordered > never takes it)
  key = b.CreateSelect(b.CreateICmpUGT(b.CreateAnd(x, e.c32(0x7FFFFFFF)), e.c32(0x7F800000)), e.c32(0), key);
  llvm::Value *kth = b.CreateLoad(e.i32, at(keys, e.c32(k - 1)));
  b.CreateCondBr(b.CreateICmpUGT(key, kth), insert, next);

  b.SetInsertPoint(insert);
  b.CreateStore(e.c32(k - 1), jSlot);
  b.CreateBr(test);

  // the entries below the new one move down one place
  b.SetInsertPoint(test);
  llvm::Value *j = b.CreateLoad(e.i32, jSlot);
  auto *cmp = llvm::BasicBlock::Create(e.ctx, "topk.cmp", e.fn);
  b.CreateCondBr(b.CreateICmpEQ(j, e.c32(0)), place, cmp);
  b.SetInsertPoint(cmp);
  llvm::Value *up = b.CreateSub(j, e.c32(1));
  llvm::Value *upKey = b.CreateLoad(e.i32, at(keys, up));
  b.CreateCondBr(b.CreateICmpUGT(key, upKey), move, place);
  b.SetInsertPoint(move);
  b.CreateStore(upKey, at(keys, j));
  b.CreateStore(b.CreateLoad(e.i32, at(vals, up)), at(vals, j));
  b.CreateStore(b.CreateLoad(e.i32, at(ids, up)), at(ids, j));
  b.CreateStore(up, jSlot);
  b.CreateBr(test);

  b.SetInsertPoint(place);
  llvm::Value *pj = b.CreateLoad(e.i32, jSlot);
  b.CreateStore(key, at(keys, pj));
  b.CreateStore(x, at(vals, pj));
  b.CreateStore(i, at(ids, pj));
  b.CreateBr(next);

  b.SetInsertPoint(next);
  llvm::Value *i1 = b.CreateAdd(b.CreateLoad(e.i32, iSlot), e.c32(1));
  b.CreateStore(i1, iSlot);
  b.CreateCondBr(b.CreateICmpULT(i1, e.c32(uint64_t(experts))), loop, done);

  b.SetInsertPoint(done);
  for (int64_t jj = 0; jj < k; ++jj) {
    e.store32(b.CreateAdd(addrs[1], e.c32(uint32_t(4 * jj))), b.CreateLoad(e.i32, at(vals, e.c32(jj))));
    if (addrs[2]) {
      e.store32(b.CreateAdd(addrs[2], e.c32(uint32_t(idBytes * jj))), b.CreateLoad(e.i32, at(ids, e.c32(jj))));
      if (ids64) e.store32(b.CreateAdd(addrs[2], e.c32(uint32_t(idBytes * jj + 4))), e.c32(0));
    }
    if (groupAttr) {
      llvm::Value *n = b.CreateAdd(b.CreateMul(b.CreateLoad(e.i32, rSlot), e.c32(uint32_t(k))), e.c32(uint32_t(jj)));
      b.CreateStore(b.CreateTrunc(b.CreateLoad(e.i32, at(ids, e.c32(jj))), llvm::Type::getInt8Ty(e.ctx)),
                    b.CreateInBoundsGEP(allArr, allIds, {e.c32(0), n}));
    }
  }
  if (rows > 1) {
    auto *allDone = llvm::BasicBlock::Create(e.ctx, "topk.rows_done", e.fn);
    llvm::Value *r1 = b.CreateAdd(b.CreateLoad(e.i32, rSlot), e.c32(1));
    b.CreateStore(r1, rSlot);
    b.CreateCondBr(b.CreateICmpULT(r1, e.c32(uint64_t(rows))), rowLoop, allDone);
    b.SetInsertPoint(allDone);
  }
  llvm::Value *c1 = stamps ? counter("rdcycle") : nullptr, *n1 = stamps ? counter("rdinstret") : nullptr;
  if (groupAttr) buildGrouping(e, rows, k, experts, pmax, wstride, allArr, allIds, addrs[3]);
  if (stamps) {
    llvm::Value *c2 = counter("rdcycle"), *n2 = counter("rdinstret");
    accumulate(0xE0, b.CreateSub(c1, c0));
    accumulate(0xE4, b.CreateSub(c2, c1));
    accumulate(0xE8, b.CreateSub(n1, n0));
    accumulate(0xEC, b.CreateSub(n2, n1));
    accumulate(0xF0, e.c32(1));
  }
  return success();
}

// The export's function into the emitter's module.
LogicalResult buildFunction(RvEmitter &e, sahw::TemplateOp t) {
  if (t.getUnsupported()) return t.emitError("sahw to riscv: an unsupported export");
  auto *voidTy = llvm::Type::getVoidTy(e.ctx);
  e.fn = llvm::Function::Create(llvm::FunctionType::get(voidTy, {e.ptr, e.ptr}, false),
                                llvm::GlobalValue::ExternalLinkage, riscvSymbol(t.getExportName()), e.mod);
  e.fn->addFnAttr(llvm::Attribute::NoUnwind);      // (no unwind tables: the code is a flat image)
  e.fn->addFnAttr("no-jump-tables", "true");        // (position independent, no data)
  e.bindArg = e.fn->getArg(0);
  e.pcArg = e.fn->getArg(1);
  e.bindArg->setName("bindings");
  e.pcArg->setName("push_constants");
  e.entry = llvm::BasicBlock::Create(e.ctx, "entry", e.fn);
  e.b.SetInsertPoint(e.entry);
  if (t->hasAttr("sa.moe.raw_topk")) {
    if (failed(buildRawTopk(e, t))) return failure();
    e.b.CreateRetVoid();
    return success();
  }
  sahw::PrefixOp prefix;
  sahw::HeadOp head;
  sahw::BodyOp body;
  for (Operation &op : t.getRegion().front()) {
    if (auto o = dyn_cast<sahw::BaseOp>(op)) {
      e.slots[o.getResult()] = e.newSlot("base");
      llvm::Value *a = e.b.CreateLoad(e.i32, e.b.CreateConstGEP1_32(e.i32, e.bindArg, unsigned(o.getBinding())));
      e.b.CreateStore(e.b.CreateAdd(a, e.lin(o.getConstant(), o.getMul(), o.getShift(), o.getAdd())),
                      e.slots[o.getResult()]);
    } else if (auto o = dyn_cast<sahw::ParamOp>(op)) {
      e.slots[o.getResult()] = e.newSlot("param");
      e.b.CreateStore(e.lin(o.getConstant(), o.getMul(), o.getShift(), o.getAdd()), e.slots[o.getResult()]);
    } else if (auto o = dyn_cast<sahw::PrivateOp>(op)) {
      e.slots[o.getResult()] = e.newSlot("private");
      e.b.CreateStore(e.c32(0), e.slots[o.getResult()]);
    } else if (auto o = dyn_cast<sahw::PrefixOp>(op)) {
      prefix = o;
    } else if (auto o = dyn_cast<sahw::HeadOp>(op)) {
      head = o;
    } else if (auto o = dyn_cast<sahw::BodyOp>(op)) {
      body = o;
    }
  }
  if (!body) return t.emitError("sahw to riscv: a template without a body");
  for (Operation *sec : {prefix.getOperation(), head.getOperation(), body.getOperation()}) {
    if (!sec) continue;
    if (!e.emitBlock(sec->getRegion(0).front()) || !e.skipRet(sec)) return failure();
  }
  if (e.cursor != e.rows) return t.emitError("sahw to riscv: descriptors left over");
  e.b.CreateRetVoid();
  return success();
}
}  // namespace

LogicalResult emitRiscvLL(sahw::TemplateOp t, const SerializedExport &se, int64_t d, std::string &ll) {
  llvm::LLVMContext ctx;
  llvm::Module mod(t.getExportName().str(), ctx);
  RvEmitter e(ctx, mod, /*insn=*/false, se.templ);
  e.d = d;
  if (failed(buildFunction(e, t))) return failure();
  std::string verr;
  llvm::raw_string_ostream vos(verr);
  if (llvm::verifyModule(mod, &vos)) {
    if (const char *dump = getenv("SA_RV_DUMP")) {   // (the module, for llvm's tools)
      std::error_code ec;
      llvm::raw_fd_ostream f(dump, ec);
      if (!ec) mod.print(f, nullptr);
    }
    return t.emitError("sahw to riscv: invalid LLVM IR: ") << verr;
  }
  ll.clear();
  llvm::raw_string_ostream os(ll);
  os << "; " << t.getExportName() << ": the sa export's commands over PCPI (docs/riscv_backend_design.md §9)\n";
  mod.print(os, nullptr);
  return success();
}

#ifdef SA_HAVE_RISCV
// S4: the exports of one executable compiled in-process for rv32imc (the PCPI
// instructions as inline assembly, -O2, medany, no linker relaxation, no jump
// tables, one section per function); each function's code taken out of the
// object as it is, which requires it to have no relocations and no data (the
// specialized code: immediates, PC-relative branches only).
LogicalResult compileRiscv(ArrayRef<sahw::TemplateOp> ts, ArrayRef<const SerializedExport *> ses, int64_t d,
                           std::vector<std::string> &code, Operation *where) {
  static std::once_flag once;
  std::call_once(once, [] {
    LLVMInitializeRISCVTargetInfo();
    LLVMInitializeRISCVTarget();
    LLVMInitializeRISCVTargetMC();
    LLVMInitializeRISCVAsmPrinter();
    LLVMInitializeRISCVAsmParser();
  });
  llvm::Triple triple("riscv32-unknown-elf");
  std::string terr;
  const llvm::Target *target = llvm::TargetRegistry::lookupTarget(triple, terr);
  if (!target) return where->emitError("sa riscv: ") << terr;
  llvm::TargetOptions opts;
  opts.FunctionSections = true;
  std::unique_ptr<llvm::TargetMachine> tm(target->createTargetMachine(
      triple, "generic-rv32", "+m,+c,-relax", opts, llvm::Reloc::Static, llvm::CodeModel::Medium,
      llvm::CodeGenOptLevel::Default));
  if (!tm) return where->emitError("sa riscv: no target machine");
  llvm::LLVMContext ctx;
  llvm::Module mod("sa_riscv", ctx);
  mod.setTargetTriple(triple);
  mod.setDataLayout(tm->createDataLayout());
  for (auto [t, se] : llvm::zip(ts, ses)) {
    if (sahw::TemplateOp(t).getUnsupported()) continue;   // (on the host: no code, the table's 0 / 0)
    RvEmitter e(ctx, mod, /*insn=*/true, se->templ);
    e.d = d;
    if (failed(buildFunction(e, t))) return failure();
  }
  std::string verr;
  llvm::raw_string_ostream vos(verr);
  if (llvm::verifyModule(mod, &vos)) return where->emitError("sa riscv: invalid LLVM IR: ") << verr;
  {                                                 // -O2 (the slots promoted, the loops simplified)
    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    llvm::PassBuilder pb(mod.getContext(), tm.get());
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);
    pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O2).run(mod, mam);
  }
  llvm::SmallVector<char, 0> obj;
  {
    llvm::raw_svector_ostream os(obj);
    llvm::legacy::PassManager pm;
    if (tm->addPassesToEmitFile(pm, os, nullptr, llvm::CodeGenFileType::ObjectFile))
      return where->emitError("sa riscv: cannot emit an object");
    pm.run(mod);
  }
  if (const char *path = getenv("SA_RV_OBJ")) {    // (the object, for llvm-objdump)
    std::error_code ec;
    llvm::raw_fd_ostream os(path, ec);
    if (!ec) os.write(obj.data(), obj.size());
  }
  auto file = llvm::object::ObjectFile::createObjectFile(
      llvm::MemoryBufferRef(llvm::StringRef(obj.data(), obj.size()), "sa_riscv.o"));
  if (!file) return where->emitError("sa riscv: ") << llvm::toString(file.takeError());
  llvm::StringMap<std::string> byName;
  for (const llvm::object::SectionRef &sec : (*file)->sections()) {
    auto name = sec.getName();
    if (!name) continue;
    if (sec.relocations().begin() != sec.relocations().end()) {
      auto target = sec.getRelocatedSection();
      std::string what = target && *target != (*file)->section_end() ? std::string(*(*target)->getName()) : "?";
      return where->emitError("sa riscv: relocations in ") << what << " (the code is taken without linking)";
    }
    bool data = name->starts_with(".rodata") || name->starts_with(".srodata") || name->starts_with(".data") ||
                name->starts_with(".sdata") || name->starts_with(".bss") || name->starts_with(".sbss");
    if (data && sec.getSize()) return where->emitError("sa riscv: data in ") << *name;
    if (name->starts_with(".text.")) {
      auto contents = sec.getContents();
      if (!contents) return where->emitError("sa riscv: ") << llvm::toString(contents.takeError());
      byName[name->drop_front(6)] = contents->str();
    }
  }
  code.clear();
  for (auto t : ts) {
    if (t.getUnsupported()) {
      code.emplace_back();
      continue;
    }
    auto it = byName.find(riscvSymbol(t.getExportName()));
    if (it == byName.end()) return t.emitError("sa riscv: no code for this export in the object");
    code.push_back(it->second);
  }
  return success();
}
#else
LogicalResult compileRiscv(ArrayRef<sahw::TemplateOp>, ArrayRef<const SerializedExport *>, int64_t,
                           std::vector<std::string> &, Operation *where) {
  return where->emitError("sa riscv: iree-compile was built without LLVM's RISCV target "
                          "(compiler/scripts/build_iree_compiler.sh with SA_WITH_RISCV=1)");
}
#endif

}  // namespace mlir::iree_compiler::sa
