// sa HAL driver: device context (docs/iree_compiler_plan.md §5).
//
// The sa device is IREE's synchronous local device with
//   - a heap allocator whose data comes from the context's arena: a window of
//     device-visible memory (the board's CMA, or the simulator's shared-memory
//     DDR), so every buffer has a physical address the accelerator can use;
//   - the sa-desc-v1 executable loader (sa_loader.c): one dispatch = one
//     descriptor list (SETREG bindings / constants, CALL the template, END)
//     submitted through the transport and waited for.
#ifndef SA_CONTEXT_H_
#define SA_CONTEXT_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/base/threading/mutex.h"
#include "iree/hal/driver_registry.h"

#ifdef __cplusplus
extern "C" {
#endif

// Completion record of one descriptor list (as rt_fw's, llm_inference_plan.md §5.1).
typedef struct sa_completion_t {
  uint32_t status;       // 0 = success, else the unit's extended status
  uint32_t cycles;       // device cycles (0 in the simulator)
  uint32_t descriptors;  // descriptors decoded (on failure: the failing one's index)
  uint32_t end;          // the END value
  uint32_t perf_n;       // board with SA_PROFILE_PERF: the unit's event counters over this list
  uint32_t perf[32];     //   (rtl/sysarray/sa_defs.vh PC_*; rt_fw's perf area), else 0
  uint32_t instret;      // board, rt_fw >= 7: the core's instructions retired over the entry (0: unknown)
} sa_completion_t;

typedef struct sa_transport_t sa_transport_t;
struct sa_transport_t {
  const char* name;       // "sim" or "board"
  uint8_t* mem;           // the device-visible window, mapped into this process
  uint32_t mem_phys;      // its physical (device) address
  uint32_t mem_size;
  uint32_t heap_offset;   // first byte the arena may use (after transport-private data)
  // The high pool (docs/ddr_addressing_d0.md §9, D2): device addresses [hi_phys, hi_phys + hi_size),
  // hi_phys >= 0x8000_0000 (the unit maps DVA bit 31 to the high DDR, CAPS bit 30). Mapped at
  // mem + (hi_phys - mem_phys), so one offset turns any device address into a pointer; the gap
  // between the windows is not mapped. hi_size 0: none.
  uint32_t hi_phys, hi_size;
  uint32_t d;             // array size of the device
  uint32_t caps;          // the unit's CAPS register (0: unknown, executables' required CAPS not checked)
  uint32_t fw_version;    // the core firmware's RT_VERSION (firmware/include/mailbox.h; the sim: the current one)
  iree_string_view_t tag; // the dispatch being run (single-dispatch lists; else empty): sim traces
  // The core's local memory (the router's UltraRAM, docs/local_memory_t1.md),
  // mapped into this process (the board with SA_BOARD_LMEM): lmem NULL when
  // none; lmem_core its address for the core; lmem_used the bytes taken (the
  // loader places the executables' RISC-V code there first, sa_loader.c);
  // lmem_exports / ddr_exports the exports placed in each (SA_STATS).
  volatile uint32_t* lmem;
  uint32_t lmem_core, lmem_size, lmem_used, lmem_exports, ddr_exports;
  // Runs the descriptor list at |list_phys| and waits for its completion.
  iree_status_t (*run)(sa_transport_t* t, uint32_t list_phys, sa_completion_t* out);
  // Runs the decode schedule (firmware/include/rvsched.h) at |table_phys| on
  // the device's RISC-V core and waits; NULL: not supported (sa_rvsched.c).
  // |out| (may be NULL): the run's cycles, instructions and (SA_PROFILE_PERF) event counters.
  iree_status_t (*run_sched)(sa_transport_t* t, uint32_t table_phys, double timeout_s, uint32_t* out_status,
                             sa_completion_t* out);
  // Calls generated RISC-V code (sa_rv.c, docs/riscv_backend_design.md §9.4) at |code_phys|
  // with the argument block at |args_phys| (16 binding addresses, then the push constants;
  // 128 bytes after it are the transport's scratch) and waits; |symbol| names the function
  // (the sim calls its host build); NULL: not supported.
  iree_status_t (*run_call)(sa_transport_t* t, uint32_t code_phys, uint32_t args_phys, const char* symbol,
                            sa_completion_t* out);
  void (*close)(sa_transport_t* t);
  void* impl;
};

// Transports (sa_transport_sim.c, sa_transport_board.c).
iree_status_t sa_transport_sim_open(iree_allocator_t host_allocator, sa_transport_t** out);
iree_status_t sa_transport_board_open(iree_allocator_t host_allocator, sa_transport_t** out);

// Board: memory and mailbox already mapped by the caller (for example a PYNQ
// launcher that loaded this library with ctypes), with rt_fw running and its
// ring at the start of |mem| (see sa_transport_board.c).
void sa_board_attach(void* mem, uint32_t mem_phys, uint32_t mem_size, void* mailbox, uint32_t ring_entries,
                     uint32_t d);

// A byte range [begin, end) of device-visible memory (host addresses).
typedef struct sa_range_t {
  uintptr_t begin, end;
} sa_range_t;

struct sa_batch_entry_t;

// Recording (docs/riscv_backend_design.md §7.1, sa_rvsched.c): while
// context->record is set, every list a flush builds and every call of
// generated RISC-V code (sa_rv.c) is copied here as an item; dry: they are not
// run (success, END 0x5A), so a step can be taken for any input without
// changing the device's memory beyond the host's writes.
typedef struct sa_record_item_t {
  uint32_t code_phys;      // 0: a descriptor list; else the function called (plan A)
  uint32_t nwords;         // the list's descriptors (16 words each), or the call's argument block (64 words)
  uint32_t* words;         // (malloc)
} sa_record_item_t;
typedef struct sa_record_t {
  bool dry;
  uint32_t count, cap;
  sa_record_item_t* items;
  uint32_t dropped;        // items not recorded (no memory)
} sa_record_t;
void sa_record_add(sa_record_t* r, uint32_t code_phys, const uint32_t* words, uint32_t nwords);
void sa_record_free(sa_record_t* r);

typedef struct sa_context_t {
  sa_transport_t* transport;
  iree_slim_mutex_t mutex;         // the arena and the list scratch
  uint8_t* heap_begin;             // the low pool's arena
  uint8_t* heap_end;
  uint64_t heap_used, heap_peak;   // arena bytes in use (with block headers), its maximum: both pools
  uint8_t* hi_begin;               // the high pool's arena (NULL: none)
  uint8_t* hi_end;
  uint64_t hi_used, hi_peak;       // its bytes in use, maximum
  uint64_t hi_min;                 // allocations of at least this many bytes go high first (SA_HIGH_MIN)
  uint64_t* list;                  // scratch for dispatch lists (64-byte aligned)
  uint32_t list_phys;
  uint32_t list_capacity;          // descriptors
  uint64_t dispatches;             // statistics
  // the batch (sa_context_batch_*): dispatches recorded, the list built at flush
  uint64_t* batch;
  uint32_t batch_phys, batch_capacity;
  struct sa_batch_entry_t* entries;
  uint32_t entry_count, entry_capacity, entry_descriptors;
  bool batch_fence;                // a barrier before the next dispatch
  struct {
    uint32_t first;                // index of its first descriptor
    const char* name;
    uint32_t name_len;
  } batch_names[1024];
  uint64_t lists;                  // lists submitted (batches or single dispatches)
  uint64_t host_dispatches;        // dispatches run on the host (the VMVX fallback)
  uint64_t host_ops;               // fills, updates and copies done by the host (sa_command_buffer.c)
  uint64_t device_copies;          // copies done by the unit's DMA (sa_context_batch_copy)
  sa_record_t* record;             // recording (sa_rvsched.c), else NULL
  uint64_t rv_calls;               // dispatches run as RISC-V code (sa_rv.c)
  // statistics: prefixes run inside an earlier dispatch / before their FENCE,
  // barriers, FENCEs emitted
  uint64_t batch_hosted, batch_hoisted, batch_barriers, batch_fences;
} sa_context_t;

// The process-wide context: the transport comes from SA_TRANSPORT (sim /
// board; default sim) or from sa_board_attach(). Created on first use and
// kept for the lifetime of the process (buffers may outlive devices).
iree_status_t sa_context_get(sa_context_t** out_context);

// iree_allocator_t over the arena (MALLOC / CALLOC / REALLOC / FREE).
iree_allocator_t sa_context_data_allocator(sa_context_t* context);

// Physical address of |ptr| inside the device-visible windows (the low pool or the high one).
iree_status_t sa_context_phys(sa_context_t* context, const void* ptr, uint32_t* out_phys);

// OK when the core's own loads and stores can reach [ptr, ptr + length): the
// device window below 2 GB (the core's map, 0x8000_0000 and up are its
// registers and local memory). SA_CORE_LIMIT=<address> lowers the limit (a test
// of the check: the bindings above it count as out of reach).
iree_status_t sa_context_core_reachable(sa_context_t* context, const void* ptr, uint64_t length);

// The allocation trace (SA_ALLOC_TRACE=<file>; docs/ddr_addressing_d0.md):
// one line per arena allocation and free, file read into device memory, and
// (export, binding, allocation) use. Off unless the variable is set.
extern const char* sa_alloc_tag;   // the owner of the next arena allocations (NULL: IREE)
#define SA_TAGGED(tag, expr) (sa_alloc_tag = (tag), (expr)); sa_alloc_tag = NULL
bool sa_trace_on(void);
void sa_trace_use(sa_context_t* context, const char* kind, iree_string_view_t name, uint32_t binding,
                  const void* ptr, uint64_t length);
void sa_trace_read(sa_context_t* context, const void* ptr, uint64_t length, uint64_t file_offset);
void sa_trace_mark(const char* what);

// SETREG register numbers: BASE n = n, PARAM n = SA_REG_PARAM + n.
#define SA_REG_PARAM 16

// One dispatch of an sa-desc export (sa_loader.c): its entry points, register
// values and the memory it reads and writes (sa-desc version 3).
typedef struct sa_dispatch_t {
  uint32_t prefix_phys;            // loads it may run early (0: none; through BASE15)
  uint32_t head_phys;              // the body's leading loads (0: none, body_phys is the whole body)
  uint32_t body_phys;              // the body (after the head, if any)
  uint32_t prefix_base;            // BASE15 for the prefix
  uint32_t count;                  // register values (at most 24)
  const uint32_t* regs;
  const uint32_t* values;
  bool spad_b;                     // it touches SPAD_B (where the prefixes load)
  const sa_range_t* reads;         // DDR it loads from (the prefix included)
  uint32_t read_count;
  const sa_range_t* writes;        // DDR it stores to
  uint32_t write_count;
  const sa_range_t* prefix_reads;  // DDR the prefix loads from
  uint32_t prefix_read_count;
  iree_string_view_t name;
  // a device copy instead (sa_context_batch_copy; body_phys 0): copy_len bytes
  // from copy_src to copy_dst (physical) by LD / ST through ACC
  uint32_t copy_src, copy_dst, copy_len;
} sa_dispatch_t;

// Runs one dispatch: SETREG of its registers (+ BASE15), CALL prefix, head,
// body, END in the scratch list; runs it and waits.
iree_status_t sa_context_dispatch(sa_context_t* context, const sa_dispatch_t* dispatch, sa_completion_t* out);

// Batches (docs/iree_compiler_plan.md §5.2, §7): the dispatches of one
// command buffer go into one descriptor list, submitted once:
//   add (records a dispatch; the arrays are copied),
//   barrier (the next dispatch depends on the previous ones through DDR),
//   flush (builds the list, END, runs it, waits; on a device error the
//   failing dispatch is named). A full batch is flushed by add.
// The list: at a barrier a FENCE only when the DDR ranges conflict (reads
// after writes: ST idle; writes after reads: LD idle; none: no FENCE). A
// prefix whose ranges no dispatch of the list writes runs inside the earliest
// dispatch after the last one that touches SPAD_B, between its head and the
// rest (so its loads overlap that dispatch's compute), else before its own
// dispatch's FENCE when possible.
iree_status_t sa_context_batch_add(sa_context_t* context, const sa_dispatch_t* dispatch);
// A copy between two buffers of the device window as part of the batch: LD
// into ACC and ST back, in pieces of 32 KiB (the unit's DMA; ACC only, so
// SPAD_A's GEMV x and SPAD_B's early prefixes stay), its ranges taking part
// in the FENCEs as a dispatch's. IREE_STATUS_UNAVAILABLE when it cannot (not
// 8-byte aligned, overlapping, outside the window): the caller copies on the
// host. SA_HOST_COPY: always the host. With one list per dispatch (SA_NO_BATCH,
// SA_PROFILE) the copy runs at once.
iree_status_t sa_context_batch_copy(sa_context_t* context, const void* src, const void* dst, uint64_t length);
void sa_context_batch_barrier(sa_context_t* context);
iree_status_t sa_context_batch_flush(sa_context_t* context);

// Profiling (SA_PROFILE=1): per export, the dispatch count, the device cycles
// (rt_fw's completion records) and the host time of the submission (list
// build, ring, wait); with SA_PROFILE_PERF=<file> on the board also the sums of
// the unit's event counters (|done|), written to <file> as CSV by each report.
void sa_context_profile_record(sa_context_t* context, iree_string_view_t name, uint32_t cycles, uint64_t host_ns,
                               const sa_completion_t* done);
// Prints the profile (sorted by device cycles) to |f| (a FILE*); per_step
// divides the totals (e.g. by the number of tokens); |label| names the section
// of the SA_PROFILE_PERF csv. No-op without SA_PROFILE. Host fallbacks are
// recorded as "host:<export>" (no cycles; host_ns their time on the CPU).
void sa_context_profile_report(void* f, double per_step, const char* label);
// SA_PROFILE_PERF: one more section |label| with the single row |name| (|count|
// calls, |done|'s cycles, counters and instructions), e.g. a whole decode
// schedule on the core (sa-llm-run --rvsched).
void sa_context_profile_append(const char* label, double per_step, const char* name, uint64_t count,
                               const sa_completion_t* done);
// Totals since the last reset: dispatches, device cycles, host ns.
void sa_context_profile_totals(uint64_t* dispatches, uint64_t* cycles, uint64_t* host_ns);
void sa_context_profile_reset(void);

// Generated RISC-V code (sa_rv.c; SA_RV=<dir>): the function of an export (0: none,
// the descriptor list then) and its symbol; a dispatch through it (the pending
// batch flushed first).
// SA_RV=embedded: the executables' own code (S4; |embedded_phys|, 0: none) instead of an image.
// |required|: an export with no descriptor form (the MoE Top-2), its code whatever SA_RV says.
iree_status_t sa_rv_lookup(sa_context_t* c, iree_string_view_t name, char* symbol, size_t cap,
                           uint32_t embedded_phys, bool required, uint32_t* out_phys);
const char* sa_rv_symbol_at(uint32_t phys);
// R5 (sa_rvsched.c, SA_R5): the host build of the core kernel at |phys| (the sim's schedule emulation calls it).
typedef void (*sa_rv_host_fn_t)(const uint32_t* args, const uint32_t* constants);
void sa_rv_set_host_kernel(uint32_t phys, sa_rv_host_fn_t fn);
sa_rv_host_fn_t sa_rv_host_kernel_at(uint32_t phys);
uint32_t sa_rv_scratch_phys(void);
iree_status_t sa_rv_call(sa_context_t* c, iree_string_view_t name, const char* symbol, uint32_t code_phys,
                         uint32_t binding_count, const uint32_t* binding_phys, uint32_t constant_count,
                         const uint32_t* constants);

// Registers the "sa" HAL driver (sa_driver_module.c).
iree_status_t iree_hal_sa_driver_module_register(iree_hal_driver_registry_t* registry);

#ifdef __cplusplus
}
#endif

#endif  // SA_CONTEXT_H_
