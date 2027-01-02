// sa-llm-run: decode loop of an IREE-compiled llama (compiler/frontend/qllama.py)
// on any IREE device, in one process so that the module's KV cache (mutable
// globals) persists across tokens (docs/iree_compiler_plan.md §6.8 G): the
// IREE counterpart of llm/runtime.py LlamaDevice.
//
//   sa-llm-run --device=sa --module=sa.vmfb --parameters=model=sa_packed.irpa \
//       --tokens=1,9038,2501 [--generate=20] [--stop_token=2] [--valid_len=256] [--logits_out=logits.f32]
//
// Each step calls main(token: i64[1], pos: i64[1], valid: f32[valid_len]) with
// valid = 1.0 for positions 0..pos (the attention reads positions by pos; the
// sa form has a static valid_len = seq_len). The tokens are fed in order; with
// --generate the next tokens are the argmax of the logits (greedy). Every
// step's logits (float32) are appended to --logits_out. Prints the tokens and
// the time per step.
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "iree/base/api.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/api.h"
#include "iree/modules/hal/types.h"
#include "iree/tooling/context_util.h"
#include "iree/vm/api.h"
#include "sa_context.h"
#include "sa_llm_internal.h"
#include "sa_rvsched.h"

IREE_FLAG(string, tokens, "1", "Comma-separated token ids fed in order.");
IREE_FLAG(int32_t, generate, 0, "Then generate this many tokens greedily.");
IREE_FLAG(int32_t, valid_len, 256, "Length of the valid input (the static attention length).");
IREE_FLAG(int32_t, pad, 0,
          "Dynamic attention length: valid has length pos + 1 rounded up to a multiple of this (0: valid_len).");
IREE_FLAG(string, logits_out, "", "File the float32 logits of every step are appended to.");
IREE_FLAG(int32_t, stop_token, -1, "Stop generating after this token (an end-of-sequence id; -1: none).");
IREE_FLAG(string, abi, "sa",
          "Calling convention of main: \"sa\" main(token[1], pos[1], valid) (the frontend's QLlama / QModel), "
          "\"hf\" main(input_ids[1,1], position_ids[1,1]) (an unmodified HuggingFace decoder, plan §8.16), "
          "\"hfv\" main(input_ids[1,1], position_ids[1,1], valid) (the same with the attention over valid's "
          "length, --pad: hf_generic --dyn-len).");
IREE_FLAG(int32_t, prefill, 0,
          "Prefill chunk M: a prompt of >= M tokens through the module's prefill(tokens[M], positions[M], valid) "
          "in chunks at 0, M, 2M, ... and P - M, then decode (plan §8.13).");
IREE_FLAG(string, prefill_all_out, "",
          "With --prefill: every chunk through the module's prefill_all (the logits of all M positions) and the "
          "logits of every prompt position written here (float32 [P, vocab]): teacher forcing on the device "
          "(generality plan §13.1).");

IREE_FLAG(string, slot_tokens, "",
          "Several sequences at once (a module of S cache slots, hf_generic --slots S): S prompts separated by "
          "';', prompt r on slot r; each prompt runs on its own, then --generate steps of decodeS, one token of "
          "every sequence per step (with --rvsched: on the RISC-V core). --tokens is not used.");
IREE_FLAG(bool, rvsched, false,
          "Generate on the device's RISC-V core (docs/riscv_backend_design.md §7.1, plan B): after the prompt, the "
          "decode steps' lists are recorded per attention-length bucket (--pad) and the core runs the generation "
          "loop, argmax included (through the sa_argmax module's blockmax, given as an earlier --module); "
          "--logits_out then gets the last step's logits only.");

// The device clock for cycles -> ms: SA_DEVICE_HZ (the launcher passes the
// overlay's, e.g. 100 MHz on the KV260's K1b), else the PYNQ-Z1's 50 MHz.
static double sa_device_hz(void) {
  const char* e = getenv("SA_DEVICE_HZ");
  double hz = e ? atof(e) : 0.0;
  return hz > 0.0 ? hz : 50e6;
}

// --abi=hf / hfv: ids and positions as [1, n] (--rvsched's recording; the engine has its own)
static bool abi_hf_ids(void) { return strncmp(FLAG_abi, "hf", 2) == 0; }

static iree_status_t make_view(iree_hal_device_t* device, iree_hal_allocator_t* allocator, const void* data,
                               iree_host_size_t n, iree_hal_element_type_t type, iree_hal_buffer_view_t** out) {
  iree_hal_dim_t shape[2] = {n, 1};
  iree_host_size_t rank = (abi_hf_ids() && type == IREE_HAL_ELEMENT_TYPE_INT_64) ? 2 : 1;
  if (rank == 2) shape[0] = 1, shape[1] = n;
  iree_hal_buffer_params_t params = {
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
      .usage = IREE_HAL_BUFFER_USAGE_DEFAULT,
  };
  return iree_hal_buffer_view_allocate_buffer_copy(
      device, allocator, rank, shape, type, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params,
      iree_make_const_byte_span(data, n * iree_hal_element_dense_byte_count(type)), out);
}

// The physical address of a buffer view's buffer in the device window.
static iree_status_t view_phys(iree_hal_buffer_view_t* v, uint32_t* out) {
  sa_context_t* sc = NULL;
  IREE_RETURN_IF_ERROR(sa_context_get(&sc));
  iree_hal_buffer_mapping_t m = {{0}};
  IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(iree_hal_buffer_view_buffer(v), IREE_HAL_MAPPING_MODE_PERSISTENT,
                                                 IREE_HAL_MEMORY_ACCESS_ANY, 0, IREE_HAL_WHOLE_BUFFER, &m));
  return sa_context_phys(sc, m.contents.data, out);
}

// One decode step at |pos| recorded dry (main, or decodeS with |rows| > 1, then
// the block maxima of its logits) as bucket |bucket| of |s|; the inputs' data
// do not matter.
static iree_status_t rvs_record(sa_rvsched_t* s, uint32_t bucket, int pos, uint32_t rows, iree_vm_context_t* context,
                                iree_vm_function_t fmain, iree_vm_function_t fbm, iree_hal_device_t* device,
                                iree_hal_allocator_t* allocator, iree_allocator_t host, float* valid) {
  sa_context_t* sc = NULL;
  IREE_RETURN_IF_ERROR(sa_context_get(&sc));
  int64_t tok[SA_RVSCHED_MAX_ROWS] = {0}, p64[SA_RVSCHED_MAX_ROWS];
  for (uint32_t r = 0; r < SA_RVSCHED_MAX_ROWS; ++r) p64[r] = pos;
  iree_host_size_t vlen = (iree_host_size_t)((pos / FLAG_pad + 1) * FLAG_pad);
  for (int i = 0; i < (int)vlen; ++i) valid[i] = i <= pos ? 1.0f : 0.0f;
  iree_hal_buffer_view_t *bt = NULL, *bp = NULL, *bv = NULL, *lv = NULL;
  iree_vm_list_t *in = NULL, *out = NULL, *in2 = NULL, *out2 = NULL;
  sa_rvsched_io_t io = {0};
  iree_status_t status = make_view(device, allocator, tok, rows, IREE_HAL_ELEMENT_TYPE_INT_64, &bt);
  if (iree_status_is_ok(status)) status = make_view(device, allocator, p64, rows, IREE_HAL_ELEMENT_TYPE_INT_64, &bp);
  if (iree_status_is_ok(status)) status = make_view(device, allocator, valid, vlen, IREE_HAL_ELEMENT_TYPE_FLOAT_32, &bv);
  if (iree_status_is_ok(status)) status = view_phys(bt, &io.token);
  if (iree_status_is_ok(status)) status = view_phys(bp, &io.pos);
  if (iree_status_is_ok(status)) status = view_phys(bv, &io.valid);
  if (iree_status_is_ok(status)) status = iree_vm_list_create(iree_vm_make_undefined_type_def(), 3, host, &in);
  iree_hal_buffer_view_t* views[3] = {bt, bp, bv};
  for (int i = 0; i < 3 && iree_status_is_ok(status); ++i) {
    iree_vm_ref_t r = iree_hal_buffer_view_retain_ref(views[i]);
    status = iree_vm_list_push_ref_move(in, &r);
  }
  if (iree_status_is_ok(status)) status = iree_vm_list_create(iree_vm_make_undefined_type_def(), 1, host, &out);
  if (iree_status_is_ok(status)) status = iree_vm_list_create(iree_vm_make_undefined_type_def(), 1, host, &in2);
  if (iree_status_is_ok(status)) status = iree_vm_list_create(iree_vm_make_undefined_type_def(), 1, host, &out2);
  uint64_t host_ops = sc->host_ops, host_disp = sc->host_dispatches;
  if (iree_status_is_ok(status)) {
    sa_rvsched_record_begin(s);
    status = iree_vm_invoke(context, fmain, IREE_VM_INVOCATION_FLAG_NONE, NULL, in, out, host);
    iree_hal_buffer_view_t* lo = iree_status_is_ok(status) ? iree_vm_list_get_buffer_view_assign(out, 0) : NULL;
    if (iree_status_is_ok(status) && !lo) status = iree_make_status(IREE_STATUS_INTERNAL, "no output");
    if (iree_status_is_ok(status)) {
      iree_hal_dim_t n = iree_hal_buffer_view_element_count(lo);
      io.vocab = (uint32_t)n;
      status = view_phys(lo, &io.logits);
      if (iree_status_is_ok(status))
        status = iree_hal_buffer_view_create(iree_hal_buffer_view_buffer(lo), 1, &n, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
                                             IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, host, &lv);
    }
    if (iree_status_is_ok(status)) {
      iree_vm_ref_t r = iree_hal_buffer_view_retain_ref(lv);
      status = iree_vm_list_push_ref_move(in2, &r);
    }
    if (iree_status_is_ok(status)) status = iree_vm_invoke(context, fbm, IREE_VM_INVOCATION_FLAG_NONE, NULL, in2, out2, host);
    iree_hal_buffer_view_t* bo = iree_status_is_ok(status) ? iree_vm_list_get_buffer_view_assign(out2, 0) : NULL;
    if (iree_status_is_ok(status) && !bo) status = iree_make_status(IREE_STATUS_INTERNAL, "no block maxima");
    if (iree_status_is_ok(status)) {
      io.nblocks = (uint32_t)iree_hal_buffer_view_element_count(bo);
      status = view_phys(bo, &io.bmax);
    }
    if (iree_status_is_ok(status) && (sc->host_ops != host_ops || sc->host_dispatches != host_disp)) {
      status = iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                                "rvsched: a decode step has %u host operations and %u host dispatches (the core "
                                "runs descriptor lists only)",
                                (unsigned)(sc->host_ops - host_ops), (unsigned)(sc->host_dispatches - host_disp));
    }
    iree_status_t st = sa_rvsched_record_end(s, bucket, &io);
    if (iree_status_is_ok(status)) status = st; else iree_status_ignore(st);
  }
  iree_vm_list_release(in);
  iree_vm_list_release(out);
  iree_vm_list_release(in2);
  iree_vm_list_release(out2);
  iree_hal_buffer_view_release(bt);
  iree_hal_buffer_view_release(bp);
  iree_hal_buffer_view_release(bv);
  iree_hal_buffer_view_release(lv);
  return status;
}

static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

// An engine failure as an IREE status (its message, the engine's last error).
static iree_status_t engine_status(sa_llm_engine_t* e, sa_llm_status_t r) {
  iree_status_code_t code = r == SA_LLM_INVALID_ARG    ? IREE_STATUS_INVALID_ARGUMENT
                            : r == SA_LLM_CONTEXT_FULL ? IREE_STATUS_OUT_OF_RANGE
                            : r == SA_LLM_BUSY         ? IREE_STATUS_UNAVAILABLE
                            : r == SA_LLM_DEVICE_LOST  ? IREE_STATUS_DEADLINE_EXCEEDED
                                                       : IREE_STATUS_INTERNAL;
  return iree_make_status(code, "engine %s: %s", sa_llm_status_name(r), e ? sa_llm_last_error(e) : "");
}

// The engine calls this after each prefill chunk and decode step: the first
// chunk includes loading, its profile is dropped.
static void on_chunk(void* user, uint32_t index, bool prefill) {
  (void)user;
  if (prefill && index == 0) sa_context_profile_reset();
}

static iree_host_size_t argmax_f32(const float* x, iree_host_size_t n) {
  iree_host_size_t best = 0;
  for (iree_host_size_t i = 1; i < n; ++i)
    if (x[i] > x[best]) best = i;
  return best;
}

// --slot_tokens: S prompts, one on each cache slot, then --generate steps of
// decodeS (every sequence's next token in one step): by the host
// (sa_llm_eval_batch) or, with --rvsched, by the RISC-V core (plan B over
// decodeS: the step's lists recorded per bucket of the longest row).
static iree_status_t run_rows(sa_llm_engine_t* e, iree_allocator_t host) {
  enum { MAXR = SA_RVSCHED_MAX_ROWS };
  int64_t* prompt[MAXR] = {0};
  int np[MAXR] = {0}, rows = 0;
  for (const char* p = FLAG_slot_tokens; *p && rows < MAXR; ++rows) {
    int cap = 1;
    for (const char* q = p; *q && *q != ';'; ++q) cap += *q == ',';
    prompt[rows] = malloc((size_t)cap * sizeof(int64_t));
    while (*p && *p != ';' && np[rows] < cap) {
      prompt[rows][np[rows]++] = strtoll(p, (char**)&p, 10);
      while (*p == ',' || *p == ' ') ++p;
    }
    if (*p == ';') ++p;
  }
  iree_status_t status = iree_ok_status();
  if (rows < 2 || (uint32_t)rows != e->n_slots || !e->has_decode_all) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--slot_tokens: %d prompts for a module of %u slots%s", rows, e->n_slots,
                              e->has_decode_all ? "" : " without decodeS");
  }
  sa_llm_session_t* sess[MAXR] = {0};
  int32_t tok32[MAXR];
  int64_t next[MAXR];
  uint32_t pos[MAXR];
  int gen = FLAG_generate;
  for (int r = 0; r < rows && iree_status_is_ok(status); ++r) {
    sa_llm_status_t q = sa_llm_session_create(e, &sess[r]);
    if (q != SA_LLM_OK) {
      status = engine_status(e, q);
      break;
    }
    int32_t* t32 = malloc((size_t)np[r] * sizeof(int32_t));
    for (int i = 0; i < np[r]; ++i) t32[i] = (int32_t)prompt[r][i];
    q = sa_llm_eval_ex(sess[r], t32, (uint32_t)np[r], true, NULL);
    free(t32);
    if (q != SA_LLM_OK) {
      status = engine_status(e, q);
      break;
    }
    next[r] = (int64_t)argmax_f32(e->scratch, e->n_vocab);
    pos[r] = (uint32_t)np[r];
    if (np[r] + gen > FLAG_valid_len) gen = FLAG_valid_len - np[r];
  }
  uint32_t V = e->n_vocab;
  int64_t* outt = calloc((size_t)(gen > 0 ? gen : 1) * MAXR, sizeof(int64_t));   // [step][row]: the step's inputs
  int done = 0;
  double wall = 0, core = 0, dev = 0;
  sa_rvsched_info_t info = {0};
  if (iree_status_is_ok(status) && gen > 0 && !FLAG_rvsched) {
    // the host's loop: decodeS through the engine
    float* lg = malloc((size_t)rows * V * sizeof(float));
    for (int st = 0; st < gen && iree_status_is_ok(status); ++st) {
      for (int r = 0; r < rows; ++r) tok32[r] = (int32_t)(outt[st * MAXR + r] = next[r]);
      double t0 = now();
      sa_llm_status_t q = sa_llm_eval_batch(sess, (uint32_t)rows, tok32, lg);
      if (st > 0) wall += now() - t0;     // (the first step includes the function's first call)
      if (q != SA_LLM_OK) status = engine_status(e, q);
      for (int r = 0; r < rows && iree_status_is_ok(status); ++r)
        next[r] = (int64_t)argmax_f32(lg + (size_t)r * V, V);
      if (iree_status_is_ok(status)) ++done;
    }
    free(lg);
  } else if (iree_status_is_ok(status) && gen > 0) {
    // plan B: the core's loop over decodeS's recorded lists
    sa_context_t* sc = NULL;
    iree_vm_function_t fbm;
    sa_rvsched_t* s = NULL;
    float* valid = calloc((size_t)FLAG_valid_len, sizeof(float));
    uint32_t first = 0;
    for (int r = 0; r < rows; ++r)
      if (pos[r] > first) first = pos[r];
    uint32_t last = first + (uint32_t)gen - 1;
    if (FLAG_pad <= 0) status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "--rvsched needs --pad");
    // (the recorded step has one valid, the longest row's; per-row lengths need
    // the table per row: docs/two_sequence_serving_design.md §7)
    if (iree_status_is_ok(status) && e->decode_all_rows)
      status = iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                                "--rvsched: decodeS with a valid per row (export with SA_ROW_VALID=0)");
    if (iree_status_is_ok(status))
      status = iree_vm_context_resolve_function(e->context, IREE_SV("sa_argmax.blockmax"), &fbm);
    if (iree_status_is_ok(status)) status = sa_context_get(&sc);
    uint32_t b0 = first / (uint32_t)FLAG_pad, b1 = last / (uint32_t)FLAG_pad;
    if (iree_status_is_ok(status))
      status = sa_rvsched_create(sc, (uint32_t)FLAG_pad, b0, b1 - b0 + 1, (uint32_t)gen, (uint32_t)rows, &s);
    double t0 = now();
    for (int pass = 0; pass < 2 && iree_status_is_ok(status); ++pass) {
      for (uint32_t b = b0; b <= b1 && iree_status_is_ok(status); ++b)
        status = rvs_record(s, b, b == b0 ? (int)first : (int)(b * FLAG_pad), (uint32_t)rows, e->context,
                            e->fn_decode_all, fbm, e->device, e->allocator, host, valid);
      if (iree_status_is_ok(status)) status = sa_rvsched_end_pass(s);
    }
    // (the lists do not depend on the position within a bucket: checked at another one)
    if (iree_status_is_ok(status) && (first + 1) / (uint32_t)FLAG_pad == b0 && first + 1 <= last)
      status = rvs_record(s, b0, (int)first + 1, (uint32_t)rows, e->context, e->fn_decode_all, fbm, e->device,
                          e->allocator, host, valid);
    double t_rec = now() - t0;
    uint32_t* ot = calloc((size_t)gen * MAXR, sizeof(uint32_t));
    uint32_t* oc = calloc((size_t)gen, sizeof(uint32_t));
    uint32_t* od = calloc((size_t)gen, sizeof(uint32_t));
    uint32_t p32[MAXR], t32[MAXR], rd = 0;
    for (int r = 0; r < rows; ++r) p32[r] = pos[r], t32[r] = (uint32_t)next[r];
    if (iree_status_is_ok(status)) {
      sa_rvsched_info(s, &info);
      fprintf(stderr,
              "rvsched: %d rows, %u buckets of %d positions recorded in %.3f s; %u lists per step (%u descriptors), "
              "%u calls of RISC-V code, %u words patched per bucket, table %.1f KB at %#x\n",
              rows, b1 - b0 + 1, FLAG_pad, t_rec, info.lists, info.descriptors, info.calls, info.words,
              info.table_bytes / 1024.0, info.table_phys);
      t0 = now();
      status = sa_rvsched_run_rows(s, p32, t32, (uint32_t)gen, FLAG_stop_token, ot, oc, od, &rd);
      wall = now() - t0;
      if (iree_status_is_ok(status) && rd)       // SA_PROFILE_PERF: the run's counters as one section
        sa_context_profile_append("rvsched", (double)rd, getenv("SA_RV") ? "rvsched_rv" : "rvsched", rd,
                                  sa_rvsched_last_run(s));
    }
    for (uint32_t st = 0; st < rd; ++st) {
      for (int r = 0; r < rows; ++r) {
        outt[st * MAXR + r] = next[r];
        next[r] = ot[st * rows + r];
      }
      core += oc[st];
      dev += od[st];
    }
    done = (int)rd;
    free(ot);
    free(oc);
    free(od);
    free(valid);
    sa_rvsched_destroy(s);
  }
  for (int r = 0; r < rows && iree_status_is_ok(status); ++r) {
    printf("tokens[%d]:", r);
    for (int i = 0; i < np[r]; ++i) printf(" %" PRId64, prompt[r][i]);
    for (int st = 0; st < done; ++st) printf(" %" PRId64, outt[st * MAXR + r]);
    printf(" %" PRId64 "\n", next[r]);
  }
  if (iree_status_is_ok(status) && done > 0) {
    if (FLAG_rvsched) {
      double hz = sa_device_hz();
      printf("rvsched: %d decode%d steps on the RISC-V core, %.1f ms per step (%.2f tokens/s); core %.2f ms per "
             "step, its lists %.2f ms\n",
             done, rows, 1e3 * wall / done, rows * done / wall, 1e3 * core / done / hz, 1e3 * dev / done / hz);
    } else if (done > 1) {
      printf("host: %d decode%d steps, %.1f ms per step after the first (%.2f tokens/s)\n", done, rows,
             1e3 * wall / (done - 1), rows * (done - 1) / wall);
    }
  }
  free(outt);
  for (int r = 0; r < MAXR; ++r) {
    sa_llm_session_destroy(sess[r]);
    free(prompt[r]);
  }
  return status;
}

static iree_status_t run(iree_allocator_t host) {
  // the step interface from the flags; the module, parameters and device from IREE's
  sa_llm_steps_t st = {
      .abi = strcmp(FLAG_abi, "hf") == 0 ? SA_LLM_ABI_HF : strcmp(FLAG_abi, "hfv") == 0 ? SA_LLM_ABI_HFV : SA_LLM_ABI_SA,
      .n_ctx = (uint32_t)FLAG_valid_len,
      .pad = FLAG_pad > 0 ? (uint32_t)FLAG_pad : 0,
      .prefill_chunk = FLAG_prefill > 0 ? (uint32_t)FLAG_prefill : 0,
  };
  sa_llm_engine_t* e = NULL;
  sa_llm_session_t* sess = NULL;
  sa_llm_status_t r = sa_llm_open_from_flags(&st, &e);
  if (r != SA_LLM_OK) return engine_status(e, r);
  if (FLAG_slot_tokens[0]) {
    iree_status_t rs = run_rows(e, host);
    sa_llm_close(e);
    return rs;
  }
  r = sa_llm_session_create(e, &sess);
  iree_status_t status = r == SA_LLM_OK ? iree_ok_status() : engine_status(e, r);
  e->on_chunk = on_chunk;
  iree_vm_context_t* context = e->context;
  iree_hal_device_t* device = e->device;
  iree_hal_allocator_t* allocator = e->allocator;
  iree_vm_function_t function = e->fn_main;
  FILE* lf = NULL;
  if (iree_status_is_ok(status) && FLAG_logits_out[0]) {
    lf = fopen(FLAG_logits_out, "wb");
    if (!lf) status = iree_make_status(IREE_STATUS_UNAVAILABLE, "cannot open %s", FLAG_logits_out);
  }

  // the prompt tokens
  int cap = 1;
  for (const char* p = FLAG_tokens; *p; ++p) cap += *p == ',';
  int64_t* toks = malloc((size_t)cap * sizeof(int64_t));
  int32_t* toks32 = malloc((size_t)cap * sizeof(int32_t));
  int ntok = 0;
  for (const char* p = FLAG_tokens; *p && ntok < cap;) {
    toks[ntok] = strtoll(p, (char**)&p, 10);
    toks32[ntok] = (int32_t)toks[ntok];
    ++ntok;
    while (*p == ',' || *p == ' ') ++p;
  }
  int steps = ntok + FLAG_generate;
  if (steps > FLAG_valid_len) steps = FLAG_valid_len;
  float* valid = calloc((size_t)FLAG_valid_len, sizeof(float));  // (--rvsched's recording)
  float* logits = NULL;      // the last step's: the engine's scratch, or all_rows (--prefill_all_out)
  float* all_rows = NULL;
  iree_host_size_t vocab = 0;
  double total = 0;
  double readback = 0, pick = 0;   // per decode step: the logits' read-back (the engine's d2h) and the argmax
  int64_t token = toks[0];
  printf("tokens:");
  // prefill: the prompt in chunks of M (the last one at P - M), its last
  // position's logits give the first generated token
  int pos0 = 0, M = FLAG_prefill;
  double prefill_time = 0;
  int chunks = 0;
  if (iree_status_is_ok(status) && M > 0 && ntok >= M) {
    if (FLAG_prefill_all_out[0]) {
      // --prefill_all_out: prefill_all for every chunk, the new positions' rows written
      iree_vm_function_t pf;
      FILE* af = NULL;
      int written = 0;
      status = iree_vm_module_lookup_function_by_name(e->main_module, IREE_VM_FUNCTION_LINKAGE_EXPORT,
                                                      IREE_SV("prefill_all"), &pf);
      if (iree_status_is_ok(status) && !(af = fopen(FLAG_prefill_all_out, "wb")))
        status = iree_make_status(IREE_STATUS_UNAVAILABLE, "cannot open %s", FLAG_prefill_all_out);
      int64_t* pos_buf = malloc((size_t)M * sizeof(int64_t));
      for (int s0 = 0; iree_status_is_ok(status);) {
        int s = s0 + M >= ntok ? ntok - M : s0;
        for (int i = 0; i < M; ++i) pos_buf[i] = s + i;
        double t0 = now();
        status = sa_llm_call(e, pf, toks + s, pos_buf, (uint32_t)M, (uint32_t)(s + M - 1), &all_rows, &vocab);
        prefill_time += now() - t0;
        if (iree_status_is_ok(status)) {     // [M, V]: the rows not written yet; the last row stays
          iree_host_size_t V = vocab / (iree_host_size_t)M;
          for (int i = written - s; i < M; ++i) fwrite(all_rows + (iree_host_size_t)i * V, sizeof(float), V, af);
          written = s + M;
          if (s + M >= ntok) {
            memmove(all_rows, all_rows + (iree_host_size_t)(M - 1) * V, V * sizeof(float));
            vocab = V;
          }
        }
        ++chunks;
        if (chunks == 1) sa_context_profile_reset();   // the first chunk includes loading
        if (s + M >= ntok) break;
        s0 += M;
      }
      free(pos_buf);
      if (af) fclose(af);
      if (iree_status_is_ok(status)) {
        sa_llm_session_assume(sess, toks, (uint32_t)ntok);
        logits = all_rows;
      }
    } else {
      double t0 = now();
      r = sa_llm_eval_ex(sess, toks32, (uint32_t)ntok, true, NULL);
      prefill_time = now() - t0;
      chunks = (int)e->last_chunks;
      if (r != SA_LLM_OK) status = engine_status(e, r);
      logits = e->scratch;
      vocab = e->n_vocab;
    }
    if (iree_status_is_ok(status) && chunks > 1 && getenv("SA_PROFILE")) {
      uint64_t nd, cyc, ns;
      sa_context_profile_totals(&nd, &cyc, &ns);
      printf("prefill per chunk (after the first, %d chunks of %d): %.1f %s, device %.2f ms (%.0f cycles at %.1f MHz), "
             "submissions %.2f ms\n",
             chunks - 1, M, nd / (double)(chunks - 1), strcmp(getenv("SA_PROFILE"), "batch") ? "dispatches" : "lists",
             cyc / (chunks - 1) / (sa_device_hz() / 1e3), cyc / (double)(chunks - 1), sa_device_hz() / 1e6,
             ns / 1e6 / (chunks - 1));
      sa_context_profile_report(stdout, chunks - 1, "prefill");
    }
    if (iree_status_is_ok(status)) {
      if (lf) fwrite(logits, sizeof(float), vocab, lf);
      iree_host_size_t best = 0;
      for (iree_host_size_t i = 1; i < vocab; ++i)
        if (logits[i] > logits[best]) best = i;
      for (int i = 0; i < ntok; ++i) printf(" %" PRId64, toks[i]);
      fflush(stdout);
      token = (int64_t)best;
      pos0 = ntok;
      if (FLAG_stop_token >= 0 && token == FLAG_stop_token) steps = ntok;
      sa_context_profile_reset();
    }
  }
  // --rvsched: the host runs the prompt's steps, the core the rest
  int host_end = FLAG_rvsched ? (steps < ntok ? steps : ntok) : steps;
  for (int pos = pos0; pos < host_end && iree_status_is_ok(status); ++pos) {
    if (pos < ntok) token = toks[pos];
    int32_t t32 = (int32_t)token;
    r = sa_llm_eval_ex(sess, &t32, 1, true, NULL);
    double dt = e->last_invoke_s;   // (as before the engine: the module call only, not the inputs' staging
                                    // nor the logits' read-back)
    if (pos == 0) sa_context_profile_reset();      // the first step includes loading
    if (r != SA_LLM_OK) status = engine_status(e, r);
    if (iree_status_is_ok(status)) {
      logits = e->scratch;
      vocab = e->n_vocab;
      if (lf) fwrite(logits, sizeof(float), vocab, lf);
      double ta = now();
      iree_host_size_t best = 0;
      for (iree_host_size_t i = 1; i < vocab; ++i)
        if (logits[i] > logits[best]) best = i;
      if (pos > 0) total += dt;
      if (pos > 0 && pos >= pos0) readback += e->last_transfer_s, pick += now() - ta;
      printf(" %" PRId64, token);
      fflush(stdout);
      token = (int64_t)best;                 // next input when generating
      if (pos + 1 >= ntok && FLAG_stop_token >= 0 && token == FLAG_stop_token) steps = pos + 1;
    }
  }
  int start = pos0 > host_end ? pos0 : host_end;
  double rvs_wall = 0, rvs_core = 0, rvs_dev = 0;
  uint32_t rvs_done = 0;
  sa_rvsched_info_t rvs_info = {0};
  if (iree_status_is_ok(status) && FLAG_rvsched && steps > start) {
    sa_context_t* sc = NULL;
    iree_vm_function_t fbm;
    sa_rvsched_t* s = NULL;
    uint32_t n = (uint32_t)(steps - start);
    if (FLAG_pad <= 0) status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "--rvsched needs --pad");
    if (iree_status_is_ok(status))
      status = iree_vm_context_resolve_function(context, IREE_SV("sa_argmax.blockmax"), &fbm);
    if (iree_status_is_ok(status)) status = sa_context_get(&sc);
    uint32_t b0 = (uint32_t)(start / FLAG_pad), b1 = (uint32_t)((steps - 1) / FLAG_pad);
    if (iree_status_is_ok(status)) status = sa_rvsched_create(sc, (uint32_t)FLAG_pad, b0, b1 - b0 + 1, n, 1, &s);
    double t0 = now();
    for (int pass = 0; pass < 2 && iree_status_is_ok(status); ++pass) {
      for (uint32_t b = b0; b <= b1 && iree_status_is_ok(status); ++b)
        status = rvs_record(s, b, b == b0 ? start : (int)(b * FLAG_pad), 1, context, function, fbm, device, allocator,
                            host, valid);
      if (iree_status_is_ok(status)) status = sa_rvsched_end_pass(s);
    }
    // the lists do not depend on the position within a bucket: another one of the first and the last bucket
    if (iree_status_is_ok(status) && (start + 1) / FLAG_pad == (int)b0 && start + 1 < steps)
      status = rvs_record(s, b0, start + 1, 1, context, function, fbm, device, allocator, host, valid);
    if (iree_status_is_ok(status) && b1 > b0)
      status = rvs_record(s, b1, (int)((b1 + 1) * FLAG_pad - 1), 1, context, function, fbm, device, allocator, host, valid);
    double t_rec = now() - t0;
    uint32_t* toks_out = calloc(3 * (size_t)n, sizeof(uint32_t));
    if (iree_status_is_ok(status)) {
      sa_rvsched_info(s, &rvs_info);
      fprintf(stderr,
              "rvsched: %u buckets of %d positions recorded in %.3f s; %u lists per step (%u descriptors), %u calls "
              "of RISC-V code, %u words patched per bucket, table %.1f KB at %#x%s%s\n",
              b1 - b0 + 1, FLAG_pad, t_rec, rvs_info.lists, rvs_info.descriptors, rvs_info.calls, rvs_info.words,
              rvs_info.table_bytes / 1024.0, rvs_info.table_phys, rvs_info.r5_symbol ? "; block argmax by R5 kernel " : "",
              rvs_info.r5_symbol ? rvs_info.r5_symbol : "");
      t0 = now();
      if (!getenv("SA_RVSCHED_RECORD_ONLY"))          // (tests: the table without the run)
        status = sa_rvsched_run(s, (uint32_t)start, n, (uint32_t)token, FLAG_stop_token, toks_out, toks_out + n,
                                toks_out + 2 * n, &rvs_done);
      rvs_wall = now() - t0;
      if (iree_status_is_ok(status) && rvs_done)       // SA_PROFILE_PERF: the run's counters as one section
        sa_context_profile_append("rvsched", (double)rvs_done, getenv("SA_RV") ? "rvsched_rv" : "rvsched", rvs_done,
                                  sa_rvsched_last_run(s));
    }
    if (rvs_done) {
      for (uint32_t i = 0; i < rvs_done; ++i) {
        printf(" %" PRId64, token);
        token = toks_out[i];
        rvs_core += toks_out[n + i];
        rvs_dev += toks_out[2 * n + i];
      }
      fflush(stdout);
      steps = start + (int)rvs_done;
      if (lf) {
        const float* last = sa_rvsched_logits(s, (uint32_t)(steps - 1));
        if (last) fwrite(last, sizeof(float), vocab, lf);
      }
    }
    free(toks_out);
    sa_rvsched_destroy(s);
  }
  if (iree_status_is_ok(status) && FLAG_generate) printf(" %" PRId64, token);
  printf("\n");
  if (iree_status_is_ok(status) && rvs_done) {
    double hz = sa_device_hz();
    printf("rvsched: %u decode steps on the RISC-V core, %.1f ms per step (%.2f tokens/s); core %.2f ms per step, "
           "its lists %.2f ms\n",
           rvs_done, 1e3 * rvs_wall / rvs_done, rvs_done / rvs_wall, 1e3 * rvs_core / rvs_done / hz,
           1e3 * rvs_dev / rvs_done / hz);
  }
  if (iree_status_is_ok(status) && pos0 > 0) {
    printf("prefill: %d prompt tokens in %d chunks of %d, %.1f ms (%.2f tokens/s; the first chunk includes loading)",
           ntok, chunks, M, 1e3 * prefill_time, ntok / prefill_time);
    if (steps > pos0 && !rvs_done)
      printf("; %d decode steps, %.1f ms per step (%.2f tokens/s; besides: the logits' read-back %.2f ms, the "
             "argmax %.2f ms)", steps - pos0, 1e3 * total / (steps - pos0), (steps - pos0) / total,
             1e3 * readback / (steps - pos0), 1e3 * pick / (steps - pos0));
    printf("\n");
  } else if (iree_status_is_ok(status) && steps > 1 && !rvs_done) {
    printf("%d steps, %.1f ms per step after the first (%.2f tokens/s; besides: the logits' read-back %.2f ms, "
           "the argmax %.2f ms)\n", steps, 1e3 * total / (steps - 1), (steps - 1) / total,
           1e3 * readback / (steps - 1), 1e3 * pick / (steps - 1));
  }
  if (iree_status_is_ok(status)) {
    sa_context_t* sc = NULL;
    if (iree_status_is_ok(sa_context_get(&sc))) {
      printf("device memory: peak %.1f MB of the %.1f MB heap", sc->heap_peak / 1048576.0,
             (double)(sc->heap_end - sc->heap_begin + (sc->hi_end - sc->hi_begin)) / 1048576.0);
      if (sc->hi_begin)   // (the high pool: its peak, its size; docs/ddr_addressing_d0.md §9)
        printf(" (high pool: peak %.1f of %.1f MB)", sc->hi_peak / 1048576.0,
               (double)(sc->hi_end - sc->hi_begin) / 1048576.0);
      printf("\n");
    }
  }
  // the steps profiled: decode after the prefill (the profile is reset after
  // it), else every step after the first
  int np = pos0 > 0 ? steps - pos0 : steps - 1;
  if (iree_status_is_ok(status) && np > 0 && getenv("SA_PROFILE") && !rvs_done) {
    uint64_t nd, cyc, ns;
    sa_context_profile_totals(&nd, &cyc, &ns);
    printf("per step (%s): %.1f %s, device %.2f ms (%.0f cycles at %.1f MHz), "
           "submissions %.2f ms, rest of the runtime %.2f ms\n",
           pos0 > 0 ? "decode after the prefill" : "after the first", nd / (double)np,
           strcmp(getenv("SA_PROFILE"), "batch") ? "dispatches" : "lists", cyc / np / (sa_device_hz() / 1e3), cyc / (double)np, sa_device_hz() / 1e6,
           ns / 1e6 / np, 1e3 * total / np - ns / 1e6 / np);
    sa_context_t* sc = NULL;
    if (iree_status_is_ok(sa_context_get(&sc)))
      printf("per step: %.1f barriers -> %.1f FENCEs; prefixes run inside an earlier dispatch %.1f, before "
             "their FENCE %.1f\n",
             sc->batch_barriers / (double)steps, sc->batch_fences / (double)steps, sc->batch_hosted / (double)steps,
             sc->batch_hoisted / (double)steps);
    sa_context_profile_report(stdout, np, "decode");
  }
  if (lf) fclose(lf);
  free(valid);
  free(all_rows);
  free(toks);
  free(toks32);
  sa_llm_session_destroy(sess);
  sa_llm_close(e);
  return status;
}


int main(int argc, char** argv) {
  iree_flags_set_usage("sa-llm-run", "Decode loop of an IREE-compiled llama (qllama.py).\n");
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);
  iree_status_t status = run(iree_allocator_system());
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    return 1;
  }
  return 0;
}
