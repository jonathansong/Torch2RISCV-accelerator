// The engine's state and entry points for sa-llm-run (compiler/runtime/tools/
// sa_llm_run.c), which shares the engine's steps and adds what frameworks do
// not need (--rvsched, --prefill_all_out, the profile). Not part of libsa_llm's
// interface.
#ifndef SA_LLM_INTERNAL_H_
#define SA_LLM_INTERNAL_H_

#include "iree/base/api.h"
#include "iree/base/threading/mutex.h"
#include "iree/hal/api.h"
#include "iree/tooling/context_util.h"
#include "iree/vm/api.h"
#include "sa_llm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { SA_LLM_ABI_SA = 0, SA_LLM_ABI_HF, SA_LLM_ABI_HFV } sa_llm_abi_t;

// KV cache slots a module may have (hf_generic --slots: main_s / prefill_s /
// prefill_kv_s on slot s >= 1, decodeS for one token of each; docs/multirow_gemv_design.md §5.3)
#define SA_LLM_MAX_SLOTS 8

// The step interface (sa_args.txt; sa-llm-run's flags).
typedef struct {
  sa_llm_abi_t abi;
  uint32_t n_ctx;          // --valid_len
  uint32_t pad;            // --pad (0: the attention over n_ctx)
  uint32_t prefill_chunk;  // --prefill (0: none)
} sa_llm_steps_t;

struct sa_llm_engine {
  iree_slim_mutex_t mutex;
  iree_allocator_t host;
  sa_llm_steps_t steps;
  uint32_t n_vocab;         // from the manifest, else learnt from the first call (0 until then)
  uint32_t prefill_min;     // appends shorter than this are decoded token by token
  iree_vm_instance_t* instance;
  iree_tooling_module_list_t modules;
  bool modules_initialized;
  iree_vm_module_t* main_module;  // (borrowed: the last of modules)
  iree_vm_context_t* context;
  iree_hal_device_list_t* device_list;
  iree_hal_device_t* device;      // (borrowed: the first of device_list)
  iree_hal_allocator_t* allocator;
  iree_vm_function_t fn_main, fn_prefill, fn_prefill_kv;  // slot 0's
  bool has_prefill, has_prefill_kv;
  uint32_t n_slots;         // 1, or the module's KV cache slots (a session each)
  iree_vm_function_t fn_slot_main[SA_LLM_MAX_SLOTS], fn_slot_prefill[SA_LLM_MAX_SLOTS],
      fn_slot_prefill_kv[SA_LLM_MAX_SLOTS];
  iree_vm_function_t fn_decode_all;  // decodeS (n_slots > 1): row s slot s's next token
  bool has_decode_all;
  bool decode_all_rows;     // decodeS takes a valid per row (valid_s: row s's own length), not one
  float* valid;             // [n_ctx]
  int64_t* positions;       // [max(prefill_chunk, 1)]
  float* scratch;           // logits nobody asked for (prefill_kv's absent, decode steps before the last)
  iree_host_size_t scratch_count;
  int (*should_cancel)(void* user);
  void* user;
  int lock_fd;              // the device lock (-1: none)
  bool lost;                // SA_LLM_DEVICE_LOST happened
  sa_llm_session_t* sessions[SA_LLM_MAX_SLOTS];  // the active session of each slot
  char last_error[2048];
  // sa-llm-run: called after each prefill chunk (index from 0) and each decode step of an eval
  void (*on_chunk)(void* user, uint32_t index, bool prefill);
  void* on_chunk_user;
  uint32_t last_chunks;     // the last eval's prefill chunks
  uint32_t last_decodes;    // and decode steps
  double last_transfer_s;   // the last eval's time reading outputs back
  double last_invoke_s;     // and in iree_vm_invoke only (sa-llm-run's decode step time, as before the engine)
};

struct sa_llm_session {
  sa_llm_engine_t* engine;
  uint32_t slot;      // its KV cache slot
  int64_t* history;   // [n_ctx]
  uint32_t n_past;
  bool valid;
};

// sa-llm-run: an engine on the process's IREE flags (--device, --module ...,
// --parameters), already parsed; the step interface from its own flags.
sa_llm_status_t sa_llm_open_from_flags(const sa_llm_steps_t* steps, sa_llm_engine_t** out);

// One call of a module function: f(tokens[n], positions[n][, valid]) with the
// attention over the positions <= last_pos; the output (n_out floats) to
// *out (allocated when NULL, its count in *out_count).
iree_status_t sa_llm_call(sa_llm_engine_t* e, iree_vm_function_t f, const int64_t* tokens, const int64_t* positions,
                          uint32_t n, uint32_t last_pos, float** out, iree_host_size_t* out_count);
// The same with one valid per row (decodeS with per-row lengths): row r's
// attention over its positions <= row_last[r]
iree_status_t sa_llm_call_rows(sa_llm_engine_t* e, iree_vm_function_t f, const int64_t* tokens,
                               const int64_t* positions, uint32_t n, const uint32_t* row_last, uint32_t n_valid,
                               float** out, iree_host_size_t* out_count);

// The attention length for a step whose last position is last_pos.
iree_host_size_t sa_llm_attention_len(const sa_llm_engine_t* e, uint32_t last_pos);

// sa_llm_eval with the last token's logits (when want_logits) also left in
// e->scratch (e->n_vocab floats), and copied to logits when not NULL.
sa_llm_status_t sa_llm_eval_ex(sa_llm_session_t* s, const int32_t* tokens, uint32_t n, bool want_logits,
                               float* logits);

// sa-llm-run ran steps itself (prefill_all, the RISC-V schedule): the session
// now holds tokens[0..n).
void sa_llm_session_assume(sa_llm_session_t* s, const int64_t* tokens, uint32_t n);

#ifdef __cplusplus
}
#endif

#endif  // SA_LLM_INTERNAL_H_
