// libsa_llm: the step interface of a compiled model bundle for LLM frameworks
// (integrations/llama_vllm_framework_integration.md §4). One step is one
// sa_llm_eval: a whole prompt (or a conversation's new tokens), or one decode
// token. The engine keeps the token history and the KV length; the framework
// samples from the logits it gets back.
//
// One engine per process (the device context is a process singleton), one
// active session per KV cache slot of the bundle (one, or hf_generic --slots);
// calls are serialized by the engine's lock. A board
// engine holds an exclusive lock on the device for its lifetime.
#ifndef SA_LLM_H_
#define SA_LLM_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(SA_LLM_BUILD_SHARED)
#define SA_LLM_API __attribute__((visibility("default")))
#else
#define SA_LLM_API
#endif

#define SA_LLM_ABI_VERSION 1u

typedef struct sa_llm_engine sa_llm_engine_t;
typedef struct sa_llm_session sa_llm_session_t;

typedef enum {
  SA_LLM_OK = 0,
  SA_LLM_INVALID_ARG,    // bad arguments (token id out of range, n_past beyond the history, ...)
  SA_LLM_CONTEXT_FULL,   // beyond the compiled context; the session is unchanged
  SA_LLM_INCOMPATIBLE,   // the bundle, overlay or ABI does not match
  SA_LLM_DEVICE_ERROR,   // a command failed; the session is invalid until sa_llm_reset
  SA_LLM_DEVICE_LOST,    // a timeout or a broken completion ring: every later call fails; restart
  SA_LLM_DISCONNECTED,   // remote only: the connection broke, the session is invalid
  SA_LLM_CANCELLED,      // should_cancel said so; n_past unchanged, the session usable
  SA_LLM_BUSY,           // the device is held by another engine
} sa_llm_status_t;

typedef struct {
  uint32_t struct_size;               // sizeof(sa_llm_config_t)
  const char* endpoint;               // "local" or NULL (remote endpoints: S3)
  const char* bundle_dir;             // the bundle (sa.vmfb, sa_packed.irpa, sa_args.txt, manifest.json)
  int (*should_cancel)(void* user);   // may be NULL; asked between prefill chunks and decode steps
  void* user;
} sa_llm_config_t;

typedef struct {
  uint32_t struct_size;      // set by the caller: sizeof(sa_llm_info_t)
  uint32_t n_vocab;          // the length of the logits
  uint32_t n_ctx;            // the compiled context
  uint32_t prefill_chunk;    // M; 0: no prefill (every token is a decode step)
  uint32_t attention_pad;    // the attention length is rounded up to a multiple of this (0: n_ctx)
} sa_llm_info_t;

SA_LLM_API uint32_t sa_llm_abi_version(void);
SA_LLM_API sa_llm_status_t sa_llm_open(const sa_llm_config_t* cfg, sa_llm_engine_t** out);
SA_LLM_API sa_llm_status_t sa_llm_get_info(const sa_llm_engine_t* e, sa_llm_info_t* info);
SA_LLM_API void sa_llm_close(sa_llm_engine_t* e);

SA_LLM_API sa_llm_status_t sa_llm_session_create(sa_llm_engine_t* e, sa_llm_session_t** out);
SA_LLM_API void sa_llm_session_destroy(sa_llm_session_t* s);

// One step: appends tokens[0..n) at n_past. logits may be NULL; else it gets
// the n_vocab float32 logits of the last token.
SA_LLM_API sa_llm_status_t sa_llm_eval(sa_llm_session_t* s, const int32_t* tokens, uint32_t n, float* logits);

// One decode token of each of n sessions (distinct, of one engine): tokens[i]
// appended to sessions[i]; logits may be NULL, else it gets n x n_vocab float32
// (row i sessions[i]'s). When the n sessions hold all of the bundle's slots,
// one module call (decodeS) for all; else a decode step of each in turn. A
// failed call invalidates the sessions it ran (DEVICE_ERROR); a bad argument
// changes none.
SA_LLM_API sa_llm_status_t sa_llm_eval_batch(sa_llm_session_t* const* sessions, uint32_t n, const int32_t* tokens,
                                             float* logits);
// The number of KV cache slots (sessions that can be active at once).
SA_LLM_API uint32_t sa_llm_n_slots(const sa_llm_engine_t* e);

// Keeps the first n_past tokens (n_past <= the current one); no device work.
SA_LLM_API sa_llm_status_t sa_llm_truncate(sa_llm_session_t* s, uint32_t n_past);
// Empties the session; after SA_LLM_DEVICE_ERROR it is valid again.
SA_LLM_API sa_llm_status_t sa_llm_reset(sa_llm_session_t* s);
SA_LLM_API uint32_t sa_llm_n_past(const sa_llm_session_t* s);
// The message of the last failed call (valid until the next call on the engine).
SA_LLM_API const char* sa_llm_last_error(const sa_llm_engine_t* e);
SA_LLM_API const char* sa_llm_status_name(sa_llm_status_t status);

// Diagnostics (local engine; no-ops in libsa_llm_remote). With SA_PROFILE set
// in the environment the device context counts, per export, the dispatches,
// device cycles and host time of the submissions (SA_PROFILE=batch: per list).
// _reset clears the counts; _report prints them to stdout divided by per_step
// (with SA_PROFILE_PERF=<csv> also appends the raw sums as section |label|);
// _totals gives the sums since the last reset (each pointer may be NULL).
SA_LLM_API void sa_llm_profile_reset(void);
SA_LLM_API void sa_llm_profile_report(double per_step, const char* label);
SA_LLM_API void sa_llm_profile_totals(uint64_t* dispatches, uint64_t* cycles, uint64_t* host_ns);

#ifdef __cplusplus
}
#endif

#endif  // SA_LLM_H_
