// libsa_llm: the local engine (the "arm" backend of
// integrations/llama_vllm_framework_integration.md §4.7): each step is run by
// the host through IREE, calling the module's main / prefill_kv / prefill.
//
// The chunking (§4.3): an eval from n_past to end = n_past + n runs prefill
// chunks of M at n_past, n_past + M, ... while a whole chunk fits before end,
// then a last chunk at end - M (overlapping positions already in the KV cache:
// prefill and decode write the same KV, E4), through prefill_kv when a later
// chunk follows or no logits are wanted. Short appends (n < prefill_min, or
// end < M) are decoded token by token instead. From n_past = 0 this is
// sa-llm-run's prefill (chunks at 0, M, 2M, ..., P - M) exactly.
#include "sa_llm.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "iree/base/tooling/flags.h"
#include "iree/modules/hal/types.h"
#include "sa_llm_internal.h"
#include "sa_context.h"

#define SA_LLM_LOCK_PATH "/tmp/sa_llm_device.lock"

static bool sa_llm_opened = false;  // one engine per process (the device context is a singleton)

uint32_t sa_llm_abi_version(void) { return SA_LLM_ABI_VERSION; }

void sa_llm_profile_reset(void) { sa_context_profile_reset(); }

void sa_llm_profile_report(double per_step, const char* label) {
  fflush(stdout);
  sa_context_profile_report(stdout, per_step, label);
  fflush(stdout);
}

void sa_llm_profile_totals(uint64_t* dispatches, uint64_t* cycles, uint64_t* host_ns) {
  uint64_t n = 0, c = 0, h = 0;
  sa_context_profile_totals(&n, &c, &h);
  if (dispatches) *dispatches = n;
  if (cycles) *cycles = c;
  if (host_ns) *host_ns = h;
}

const char* sa_llm_status_name(sa_llm_status_t s) {
  static const char* names[] = {"OK",           "INVALID_ARG", "CONTEXT_FULL", "INCOMPATIBLE", "DEVICE_ERROR",
                                "DEVICE_LOST",  "DISCONNECTED", "CANCELLED",   "BUSY"};
  return (unsigned)s < sizeof(names) / sizeof(names[0]) ? names[s] : "UNKNOWN";
}

static sa_llm_status_t fail(sa_llm_engine_t* e, sa_llm_status_t code, const char* fmt, ...)
    __attribute__((format(printf, 3, 4)));
static sa_llm_status_t fail(sa_llm_engine_t* e, sa_llm_status_t code, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(e->last_error, sizeof(e->last_error), fmt, ap);
  va_end(ap);
  return code;
}

// An IREE status (consumed) as the engine's: a timeout or a broken completion
// ring loses the device (sa_transport_board.c), anything else fails the command.
static sa_llm_status_t fail_status(sa_llm_engine_t* e, iree_status_t status, bool opening) {
  iree_status_code_t code = iree_status_code(status);
  iree_host_size_t len = 0;
  if (!iree_status_format(status, sizeof(e->last_error), e->last_error, &len))
    snprintf(e->last_error, sizeof(e->last_error), "%s", iree_status_code_string(code));
  e->last_error[sizeof(e->last_error) - 1] = 0;
  iree_status_free(status);
  if (code == IREE_STATUS_DEADLINE_EXCEEDED || code == IREE_STATUS_DATA_LOSS) {
    e->lost = true;
    return SA_LLM_DEVICE_LOST;
  }
  if (opening) return code == IREE_STATUS_UNAVAILABLE ? SA_LLM_DEVICE_LOST : SA_LLM_INCOMPATIBLE;
  return SA_LLM_DEVICE_ERROR;
}

// ---------------------------------------------------------------- the bundle

static char* read_text(const char* dir, const char* name) {
  char path[4096];
  snprintf(path, sizeof(path), "%s/%s", dir, name);
  FILE* f = fopen(path, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  char* s = malloc((size_t)n + 1);
  if (s && fread(s, 1, (size_t)n, f) != (size_t)n) {
    free(s);
    s = NULL;
  }
  if (s) s[n] = 0;
  fclose(f);
  return s;
}

// sa_args.txt: --abi=..., --valid_len=, --pad=, --prefill=
static bool parse_steps(const char* text, sa_llm_steps_t* st) {
  memset(st, 0, sizeof(*st));
  st->abi = SA_LLM_ABI_SA;
  st->n_ctx = 256;
  for (const char* p = text; p && *p;) {
    while (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r') ++p;
    const char* q = p;
    while (*q && *q != ' ' && *q != '\n' && *q != '\t' && *q != '\r') ++q;
    int len = (int)(q - p);
    if (len > 6 && !strncmp(p, "--abi=", 6)) {
      if (len == 8 && !strncmp(p + 6, "hf", 2)) st->abi = SA_LLM_ABI_HF;
      else if (len == 9 && !strncmp(p + 6, "hfv", 3)) st->abi = SA_LLM_ABI_HFV;
      else if (len == 8 && !strncmp(p + 6, "sa", 2)) st->abi = SA_LLM_ABI_SA;
      else return false;
    } else if (!strncmp(p, "--valid_len=", 12)) {
      st->n_ctx = (uint32_t)strtoul(p + 12, NULL, 10);
    } else if (!strncmp(p, "--pad=", 6)) {
      st->pad = (uint32_t)strtoul(p + 6, NULL, 10);
    } else if (!strncmp(p, "--prefill=", 10)) {
      st->prefill_chunk = (uint32_t)strtoul(p + 10, NULL, 10);
    }
    p = q;
  }
  return st->n_ctx > 0;
}

// The number after "key": in a JSON text (the manifest is flat where it matters).
static bool json_number(const char* text, const char* from, const char* key, long long* out) {
  char pat[128];
  snprintf(pat, sizeof(pat), "\"%s\":", key);
  const char* p = strstr(from ? from : text, pat);
  if (!p) return false;
  p += strlen(pat);
  while (*p == ' ' || *p == '\n') ++p;
  char* end = NULL;
  *out = strtoll(p, &end, 10);
  return end != p;
}

// The bundle against its manifest.json (the parts the engine relies on; the
// full check, hashes and the overlay included, is compiler/tests/stage_manifest.py).
static sa_llm_status_t check_bundle(sa_llm_engine_t* e, const char* dir, const sa_llm_steps_t* st) {
  char* m = read_text(dir, "manifest.json");
  if (!m) return fail(e, SA_LLM_INCOMPATIBLE, "%s/manifest.json: missing (compiler/tests/stage_manifest.py write)", dir);
  sa_llm_status_t r = SA_LLM_OK;
  long long v = 0;
  if (!json_number(m, NULL, "format_version", &v) || v != 1) {
    r = fail(e, SA_LLM_INCOMPATIBLE, "manifest.json: format_version %lld, the engine reads 1", v);
  } else if (!json_number(m, NULL, "n_vocab", &v) || v <= 0) {
    r = fail(e, SA_LLM_INCOMPATIBLE, "manifest.json: no n_vocab");
  } else {
    e->n_vocab = (uint32_t)v;
    const struct { const char* key; uint32_t want; } k[] = {
        {"n_ctx", st->n_ctx}, {"prefill_chunk", st->prefill_chunk}, {"attention_pad", st->pad}};
    for (size_t i = 0; i < 3 && r == SA_LLM_OK; ++i)
      if (!json_number(m, NULL, k[i].key, &v) || v != (long long)k[i].want)
        r = fail(e, SA_LLM_INCOMPATIBLE, "sa_args.txt: %s %u, the manifest %lld", k[i].key, k[i].want, v);
    const char* files[] = {"sa.vmfb", "sa_packed.irpa"};
    const char* section = strstr(m, "\"files\":");
    for (size_t i = 0; i < 2 && r == SA_LLM_OK; ++i) {
      char pat[64], path[4096];
      snprintf(pat, sizeof(pat), "\"%s\":", files[i]);
      const char* at = section ? strstr(section, pat) : NULL;
      struct stat sb;
      snprintf(path, sizeof(path), "%s/%s", dir, files[i]);
      if (!at || !json_number(m, at, "bytes", &v)) {
        r = fail(e, SA_LLM_INCOMPATIBLE, "manifest.json: no size of %s", files[i]);
      } else if (stat(path, &sb) != 0) {
        r = fail(e, SA_LLM_INCOMPATIBLE, "%s: missing", path);
      } else if ((long long)sb.st_size != v) {
        r = fail(e, SA_LLM_INCOMPATIBLE, "%s: %lld bytes, the manifest %lld", path, (long long)sb.st_size, v);
      }
    }
  }
  free(m);
  return r;
}

// ---------------------------------------------------------------- opening

static sa_llm_engine_t* engine_new(const sa_llm_steps_t* st) {
  sa_llm_engine_t* e = calloc(1, sizeof(*e));
  if (!e) return NULL;
  iree_slim_mutex_initialize(&e->mutex);
  e->host = iree_allocator_system();
  e->lock_fd = -1;
  if (st) e->steps = *st;
  return e;
}

// The device lock, unless only the simulator can be reached (SA_TRANSPORT=sim,
// or SA_SIM_SOCKET given): taken before the device is opened.
static sa_llm_status_t take_lock(sa_llm_engine_t* e) {
  const char* t = getenv("SA_TRANSPORT");
  if ((t && !strcmp(t, "sim")) || (!t && getenv("SA_SIM_SOCKET"))) return SA_LLM_OK;
  int fd = open(SA_LLM_LOCK_PATH, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
  if (fd < 0) return fail(e, SA_LLM_BUSY, "%s: %s", SA_LLM_LOCK_PATH, strerror(errno));
  fchmod(fd, 0666);  // (root and users share it)
  if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
    close(fd);
    return fail(e, SA_LLM_BUSY, "the device is held by another engine (%s)", SA_LLM_LOCK_PATH);
  }
  e->lock_fd = fd;
  return SA_LLM_OK;
}

static iree_status_t create_from_flags(sa_llm_engine_t* e) {
  IREE_RETURN_IF_ERROR(iree_tooling_create_instance(e->host, &e->instance));
  iree_tooling_module_list_initialize(&e->modules);
  e->modules_initialized = true;
  IREE_RETURN_IF_ERROR(iree_tooling_load_modules_from_flags(e->instance, e->host, &e->modules));
  e->main_module = iree_tooling_module_list_back(&e->modules);
  if (!e->main_module) return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "no module");
  IREE_RETURN_IF_ERROR(iree_tooling_create_context_from_flags(e->instance, e->modules.count, e->modules.values,
                                                              IREE_SV("sa"), e->host, &e->context, &e->device_list,
                                                              &e->allocator, /*out_replay_recorder=*/NULL));
  e->device = iree_hal_device_list_at(e->device_list, 0);
  if (!e->device) return iree_make_status(IREE_STATUS_FAILED_PRECONDITION, "no device created");
  IREE_RETURN_IF_ERROR(iree_vm_module_lookup_function_by_name(e->main_module, IREE_VM_FUNCTION_LINKAGE_EXPORT,
                                                              IREE_SV("main"), &e->fn_main));
  if (e->steps.prefill_chunk) {
    IREE_RETURN_IF_ERROR(iree_vm_module_lookup_function_by_name(e->main_module, IREE_VM_FUNCTION_LINKAGE_EXPORT,
                                                                IREE_SV("prefill"), &e->fn_prefill),
                         "the step interface says prefill chunks of %u", e->steps.prefill_chunk);
    e->has_prefill = true;
    iree_status_t st = iree_vm_module_lookup_function_by_name(e->main_module, IREE_VM_FUNCTION_LINKAGE_EXPORT,
                                                              IREE_SV("prefill_kv"), &e->fn_prefill_kv);
    e->has_prefill_kv = iree_status_is_ok(st);
    iree_status_ignore(st);
  }
  // KV cache slots: main_1, main_2, ... while present, each with its prefill
  // functions as slot 0 has them; then decodeS
  e->n_slots = 1;
  e->fn_slot_main[0] = e->fn_main;
  e->fn_slot_prefill[0] = e->fn_prefill;
  e->fn_slot_prefill_kv[0] = e->fn_prefill_kv;
  for (uint32_t sl = 1; sl < SA_LLM_MAX_SLOTS; ++sl) {
    char name[32];
    snprintf(name, sizeof(name), "main_%u", sl);
    iree_status_t st = iree_vm_module_lookup_function_by_name(e->main_module, IREE_VM_FUNCTION_LINKAGE_EXPORT,
                                                              iree_make_cstring_view(name), &e->fn_slot_main[sl]);
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
      break;
    }
    if (e->has_prefill) {
      snprintf(name, sizeof(name), "prefill_%u", sl);
      IREE_RETURN_IF_ERROR(iree_vm_module_lookup_function_by_name(e->main_module, IREE_VM_FUNCTION_LINKAGE_EXPORT,
                                                                  iree_make_cstring_view(name),
                                                                  &e->fn_slot_prefill[sl]));
    }
    if (e->has_prefill_kv) {
      snprintf(name, sizeof(name), "prefill_kv_%u", sl);
      IREE_RETURN_IF_ERROR(iree_vm_module_lookup_function_by_name(e->main_module, IREE_VM_FUNCTION_LINKAGE_EXPORT,
                                                                  iree_make_cstring_view(name),
                                                                  &e->fn_slot_prefill_kv[sl]));
    }
    e->n_slots = sl + 1;
  }
  if (e->n_slots > 1) {
    char name[32];
    snprintf(name, sizeof(name), "decode%u", e->n_slots);
    iree_status_t st = iree_vm_module_lookup_function_by_name(e->main_module, IREE_VM_FUNCTION_LINKAGE_EXPORT,
                                                              iree_make_cstring_view(name), &e->fn_decode_all);
    e->has_decode_all = iree_status_is_ok(st);
    iree_status_ignore(st);
    if (e->has_decode_all) {
      // (its inputs: tokens, positions, then one valid, or one per row: count
      // the refs before the results in the calling convention "0rrr_r")
      iree_vm_function_signature_t sig = iree_vm_function_signature(&e->fn_decode_all);
      uint32_t refs = 0;
      for (iree_host_size_t i = 1; i < sig.calling_convention.size && sig.calling_convention.data[i] != '_'; ++i)
        refs += sig.calling_convention.data[i] == 'r';
      e->decode_all_rows = refs == 2 + e->n_slots;
    }
  }
  e->valid = calloc(e->steps.n_ctx, sizeof(float));
  uint32_t np = e->steps.prefill_chunk > e->n_slots ? e->steps.prefill_chunk : e->n_slots;
  e->positions = calloc(np ? np : 1, sizeof(int64_t));
  if (!e->valid || !e->positions) return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "host memory");
  uint32_t M = e->steps.prefill_chunk;
  e->prefill_min = M / 4 ? M / 4 : 1;
  const char* pm = getenv("SA_LLM_PREFILL_MIN");
  if (pm && atoi(pm) > 0) e->prefill_min = (uint32_t)atoi(pm);
  return iree_ok_status();
}

static sa_llm_status_t finish_open(sa_llm_engine_t* e, sa_llm_engine_t** out) {
  iree_status_t status = create_from_flags(e);
  if (!iree_status_is_ok(status)) {
    sa_llm_status_t r = fail_status(e, status, true);
    fprintf(stderr, "sa_llm_open: %s: %s\n", sa_llm_status_name(r), e->last_error);
    sa_llm_close(e);
    return r;
  }
  sa_llm_opened = true;
  *out = e;
  return SA_LLM_OK;
}

sa_llm_status_t sa_llm_open_from_flags(const sa_llm_steps_t* steps, sa_llm_engine_t** out) {
  *out = NULL;
  if (sa_llm_opened) return SA_LLM_INCOMPATIBLE;
  sa_llm_engine_t* e = engine_new(steps);
  if (!e) return SA_LLM_INVALID_ARG;
  sa_llm_status_t r = take_lock(e);
  if (r != SA_LLM_OK) {
    fprintf(stderr, "sa_llm_open: %s: %s\n", sa_llm_status_name(r), e->last_error);
    sa_llm_close(e);
    return r;
  }
  return finish_open(e, out);
}

sa_llm_status_t sa_llm_open(const sa_llm_config_t* cfg, sa_llm_engine_t** out) {
  if (!out) return SA_LLM_INVALID_ARG;
  *out = NULL;
  if (!cfg || cfg->struct_size < sizeof(sa_llm_config_t) || !cfg->bundle_dir) return SA_LLM_INVALID_ARG;
  if (cfg->endpoint && strcmp(cfg->endpoint, "local")) return SA_LLM_INVALID_ARG;  // (remote: S3)
  if (sa_llm_opened) return SA_LLM_INCOMPATIBLE;
  sa_llm_steps_t st;
  char* args = read_text(cfg->bundle_dir, "sa_args.txt");
  bool ok = args && parse_steps(args, &st);
  free(args);
  sa_llm_engine_t* e = engine_new(ok ? &st : NULL);
  if (!e) return SA_LLM_INVALID_ARG;
  e->should_cancel = cfg->should_cancel;
  e->user = cfg->user;
  sa_llm_status_t r = ok ? check_bundle(e, cfg->bundle_dir, &st)
                         : fail(e, SA_LLM_INCOMPATIBLE, "%s/sa_args.txt: missing or unreadable", cfg->bundle_dir);
  if (r == SA_LLM_OK) r = take_lock(e);
  if (r != SA_LLM_OK) {
    fprintf(stderr, "sa_llm_open: %s: %s\n", sa_llm_status_name(r), e->last_error);
    sa_llm_close(e);
    return r;
  }
  // the module, parameters and device through IREE's tooling flags (parsed once:
  // one engine per process)
  // (writable: iree_flags_parse edits the strings in place)
  char prog[] = "libsa_llm", device[] = "--device=sa", module[4200], params[4200];
  snprintf(module, sizeof(module), "--module=%s/sa.vmfb", cfg->bundle_dir);
  snprintf(params, sizeof(params), "--parameters=model=%s/sa_packed.irpa", cfg->bundle_dir);
  char* argv_[] = {prog, device, module, params, NULL};
  char** argv = argv_;
  int argc = 4;
  iree_status_t status = iree_flags_parse(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);
  if (!iree_status_is_ok(status)) {
    r = fail_status(e, status, true);
    sa_llm_close(e);
    return r;
  }
  return finish_open(e, out);
}

sa_llm_status_t sa_llm_get_info(const sa_llm_engine_t* e, sa_llm_info_t* info) {
  if (!e || !info || info->struct_size < sizeof(*info)) return SA_LLM_INVALID_ARG;
  info->n_vocab = e->n_vocab;
  info->n_ctx = e->steps.n_ctx;
  info->prefill_chunk = e->steps.prefill_chunk;
  info->attention_pad = e->steps.pad;
  return SA_LLM_OK;
}

uint32_t sa_llm_n_slots(const sa_llm_engine_t* e) { return e ? e->n_slots : 0; }

void sa_llm_close(sa_llm_engine_t* e) {
  if (!e) return;
  for (uint32_t i = 0; i < SA_LLM_MAX_SLOTS; ++i)
    if (e->sessions[i]) e->sessions[i]->engine = NULL;
  if (e->lost) {
    // the device may still hold the timed-out work: releasing the IREE device
    // would wait for it without end. Only the lock is let go; the process is
    // expected to exit (and the firmware to be restarted).
    if (e->lock_fd >= 0) close(e->lock_fd);
    e->lock_fd = -1;
    return;
  }
  iree_vm_context_release(e->context);
  iree_hal_allocator_release(e->allocator);
  iree_hal_device_list_free(e->device_list);
  if (e->modules_initialized) iree_tooling_module_list_reset(&e->modules);
  iree_vm_instance_release(e->instance);
  free(e->valid);
  free(e->positions);
  free(e->scratch);
  if (e->lock_fd >= 0) close(e->lock_fd);
  iree_slim_mutex_deinitialize(&e->mutex);
  free(e);
}

const char* sa_llm_last_error(const sa_llm_engine_t* e) { return e ? e->last_error : "no engine"; }

// ---------------------------------------------------------------- sessions

sa_llm_status_t sa_llm_session_create(sa_llm_engine_t* e, sa_llm_session_t** out) {
  if (!e || !out) return SA_LLM_INVALID_ARG;
  *out = NULL;
  iree_slim_mutex_lock(&e->mutex);
  sa_llm_status_t r = SA_LLM_OK;
  uint32_t slot = 0;
  while (slot < e->n_slots && e->sessions[slot]) ++slot;
  if (e->lost) {
    r = SA_LLM_DEVICE_LOST;
  } else if (slot == e->n_slots) {
    r = fail(e, SA_LLM_BUSY, "one active session per KV cache slot (%u)", e->n_slots);
  } else {
    sa_llm_session_t* s = calloc(1, sizeof(*s));
    if (s) s->history = calloc(e->steps.n_ctx, sizeof(int64_t));
    if (!s || !s->history) {
      if (s) free(s);
      r = fail(e, SA_LLM_INVALID_ARG, "host memory");
    } else {
      s->engine = e;
      s->slot = slot;
      s->valid = true;
      e->sessions[slot] = s;
      *out = s;
    }
  }
  iree_slim_mutex_unlock(&e->mutex);
  return r;
}

void sa_llm_session_destroy(sa_llm_session_t* s) {
  if (!s) return;
  sa_llm_engine_t* e = s->engine;
  if (e) {
    iree_slim_mutex_lock(&e->mutex);
    if (s->slot < SA_LLM_MAX_SLOTS && e->sessions[s->slot] == s) e->sessions[s->slot] = NULL;
    iree_slim_mutex_unlock(&e->mutex);
  }
  free(s->history);
  free(s);
}

uint32_t sa_llm_n_past(const sa_llm_session_t* s) { return s ? s->n_past : 0; }

void sa_llm_session_assume(sa_llm_session_t* s, const int64_t* tokens, uint32_t n) {
  memcpy(s->history, tokens, (size_t)n * sizeof(int64_t));
  s->n_past = n;
}

sa_llm_status_t sa_llm_truncate(sa_llm_session_t* s, uint32_t n_past) {
  if (!s || !s->engine) return SA_LLM_INVALID_ARG;
  sa_llm_engine_t* e = s->engine;
  iree_slim_mutex_lock(&e->mutex);
  sa_llm_status_t r = SA_LLM_OK;
  if (e->lost) r = SA_LLM_DEVICE_LOST;
  else if (!s->valid) r = fail(e, SA_LLM_DEVICE_ERROR, "the session failed; sa_llm_reset it");
  else if (n_past > s->n_past) r = fail(e, SA_LLM_INVALID_ARG, "truncate to %u beyond n_past %u", n_past, s->n_past);
  else s->n_past = n_past;  // (the attention masks the positions after it; later steps overwrite their KV)
  iree_slim_mutex_unlock(&e->mutex);
  return r;
}

sa_llm_status_t sa_llm_reset(sa_llm_session_t* s) {
  if (!s || !s->engine) return SA_LLM_INVALID_ARG;
  sa_llm_engine_t* e = s->engine;
  iree_slim_mutex_lock(&e->mutex);
  sa_llm_status_t r = e->lost ? SA_LLM_DEVICE_LOST : SA_LLM_OK;
  if (r == SA_LLM_OK) {
    s->n_past = 0;
    s->valid = true;
  }
  iree_slim_mutex_unlock(&e->mutex);
  return r;
}

// ---------------------------------------------------------------- steps

iree_host_size_t sa_llm_attention_len(const sa_llm_engine_t* e, uint32_t last_pos) {
  uint32_t pad = e->steps.pad;
  if (!pad) return e->steps.n_ctx;
  iree_host_size_t t = (iree_host_size_t)(last_pos / pad + 1) * pad;
  return t;
}

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static iree_status_t make_view(sa_llm_engine_t* e, const void* data, iree_host_size_t n, iree_hal_element_type_t type,
                               iree_hal_buffer_view_t** out) {
  iree_hal_dim_t shape[2] = {n, 1};
  iree_host_size_t rank = 1;
  if (e->steps.abi != SA_LLM_ABI_SA && type == IREE_HAL_ELEMENT_TYPE_INT_64) rank = 2, shape[0] = 1, shape[1] = n;
  iree_hal_buffer_params_t params = {
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
      .usage = IREE_HAL_BUFFER_USAGE_DEFAULT,
  };
  return iree_hal_buffer_view_allocate_buffer_copy(
      e->device, e->allocator, rank, shape, type, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params,
      iree_make_const_byte_span(data, n * iree_hal_element_dense_byte_count(type)), out);
}

iree_status_t sa_llm_call(sa_llm_engine_t* e, iree_vm_function_t f, const int64_t* tokens, const int64_t* positions,
                          uint32_t n, uint32_t last_pos, float** out, iree_host_size_t* out_count) {
  return sa_llm_call_rows(e, f, tokens, positions, n, &last_pos, 1, out, out_count);
}

iree_status_t sa_llm_call_rows(sa_llm_engine_t* e, iree_vm_function_t f, const int64_t* tokens,
                               const int64_t* positions, uint32_t n, const uint32_t* row_last, uint32_t n_valid,
                               float** out, iree_host_size_t* out_count) {
  bool with_valid = e->steps.abi != SA_LLM_ABI_HF;
  if (!with_valid) n_valid = 0;
  if (n_valid > SA_LLM_MAX_SLOTS) return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%u valid inputs", n_valid);
  // (each valid's values: 1 up to its row's last position; only its length
  // matters to the export, the mask comes from the positions)
  iree_host_size_t nv_max = 0;
  for (uint32_t r = 0; r < n_valid; ++r) {
    iree_host_size_t nv = sa_llm_attention_len(e, row_last[r]);
    if (nv > nv_max) nv_max = nv;
  }
  for (iree_host_size_t i = 0; i < nv_max; ++i) e->valid[i] = i <= row_last[0] ? 1.0f : 0.0f;
  iree_vm_list_t *inputs = NULL, *outputs = NULL;
  iree_hal_buffer_view_t* views[2 + SA_LLM_MAX_SLOTS] = {NULL};
  uint32_t nin = 2 + n_valid;
  iree_status_t status = iree_vm_list_create(iree_vm_make_undefined_type_def(), nin, e->host, &inputs);
  if (iree_status_is_ok(status)) status = make_view(e, tokens, n, IREE_HAL_ELEMENT_TYPE_INT_64, &views[0]);
  if (iree_status_is_ok(status)) status = make_view(e, positions, n, IREE_HAL_ELEMENT_TYPE_INT_64, &views[1]);
  for (uint32_t r = 0; r < n_valid && iree_status_is_ok(status); ++r) {
    if (r) {
      for (iree_host_size_t i = 0; i < nv_max; ++i) e->valid[i] = i <= row_last[r] ? 1.0f : 0.0f;
    }
    status = make_view(e, e->valid, sa_llm_attention_len(e, row_last[r]), IREE_HAL_ELEMENT_TYPE_FLOAT_32,
                       &views[2 + r]);
  }
  for (uint32_t i = 0; i < nin && iree_status_is_ok(status); ++i) {
    iree_vm_ref_t r = iree_hal_buffer_view_move_ref(views[i]);
    views[i] = NULL;
    status = iree_vm_list_push_ref_move(inputs, &r);
  }
  for (uint32_t i = 0; i < nin; ++i) iree_hal_buffer_view_release(views[i]);
  if (iree_status_is_ok(status)) status = iree_vm_list_create(iree_vm_make_undefined_type_def(), 1, e->host, &outputs);
  if (iree_status_is_ok(status)) {
    double t0 = now_s();
    status = iree_vm_invoke(e->context, f, IREE_VM_INVOCATION_FLAG_NONE, NULL, inputs, outputs, e->host);
    e->last_invoke_s += now_s() - t0;
  }
  iree_hal_buffer_view_t* view = NULL;
  if (iree_status_is_ok(status)) {
    view = iree_vm_list_get_buffer_view_assign(outputs, 0);
    if (!view) status = iree_make_status(IREE_STATUS_INTERNAL, "no output");
  }
  if (iree_status_is_ok(status)) {
    iree_host_size_t count = iree_hal_buffer_view_element_count(view);
    if (!*out || *out_count < count) {
      free(*out);
      *out = malloc(count * sizeof(float));
      if (!*out) status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "host memory");
    }
    *out_count = count;
    double t0 = now_s();
    if (iree_status_is_ok(status))
      status = iree_hal_device_transfer_d2h(e->device, iree_hal_buffer_view_buffer(view), 0, *out,
                                            count * sizeof(float), IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,
                                            iree_infinite_timeout());
    e->last_transfer_s += now_s() - t0;
  }
  iree_vm_list_release(inputs);
  iree_vm_list_release(outputs);
  return status;
}

// One module call; the output in e->scratch.
static iree_status_t step(sa_llm_engine_t* e, iree_vm_function_t f, const int64_t* tokens, uint32_t p, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) e->positions[i] = (int64_t)(p + i);
  return sa_llm_call(e, f, tokens, e->positions, n, p + n - 1, &e->scratch, &e->scratch_count);
}

static bool cancelled(sa_llm_engine_t* e) { return e->should_cancel && e->should_cancel(e->user); }

sa_llm_status_t sa_llm_eval_ex(sa_llm_session_t* s, const int32_t* tokens, uint32_t n, bool want_logits,
                               float* logits) {
  if (!s || !s->engine || (n && !tokens)) return SA_LLM_INVALID_ARG;
  sa_llm_engine_t* e = s->engine;
  iree_slim_mutex_lock(&e->mutex);
  sa_llm_status_t r = SA_LLM_OK;
  uint32_t end = s->n_past + n, M = e->steps.prefill_chunk;
  e->last_chunks = e->last_decodes = 0;
  e->last_transfer_s = e->last_invoke_s = 0;
  if (e->lost) {
    r = SA_LLM_DEVICE_LOST;
  } else if (!s->valid) {
    r = fail(e, SA_LLM_DEVICE_ERROR, "the session failed; sa_llm_reset it");
  } else if (n == 0) {
    r = fail(e, SA_LLM_INVALID_ARG, "no tokens");
  } else if (end > e->steps.n_ctx || end < s->n_past) {
    r = fail(e, SA_LLM_CONTEXT_FULL, "%u + %u tokens beyond the compiled context %u", s->n_past, n, e->steps.n_ctx);
  } else {
    for (uint32_t i = 0; i < n && r == SA_LLM_OK; ++i)
      if (tokens[i] < 0 || (e->n_vocab && (uint32_t)tokens[i] >= e->n_vocab))
        r = fail(e, SA_LLM_INVALID_ARG, "token %d at %u outside the vocabulary (%u)", tokens[i], i, e->n_vocab);
  }
  if (r != SA_LLM_OK) {
    iree_slim_mutex_unlock(&e->mutex);
    return r;
  }
  // the new tokens after the history (beyond n_past: nothing reads them until the eval succeeds)
  int64_t* h = s->history;
  for (uint32_t i = 0; i < n; ++i) h[s->n_past + i] = tokens[i];
  iree_status_t status = iree_ok_status();
  bool have_logits = false;  // the last call returned logits (prefill_kv's output is not)
  bool use_prefill = e->has_prefill && n > 1 && end >= M && n >= e->prefill_min;
  iree_vm_function_t fn_main = e->fn_slot_main[s->slot], fn_prefill = e->fn_slot_prefill[s->slot],
                     fn_prefill_kv = e->fn_slot_prefill_kv[s->slot];
  if (use_prefill) {
    uint32_t p = s->n_past;
    for (; p + M < end && iree_status_is_ok(status); p += M) {
      if (e->last_chunks && cancelled(e)) break;
      status = step(e, e->has_prefill_kv ? fn_prefill_kv : fn_prefill, h + p, p, M);
      if (iree_status_is_ok(status) && e->on_chunk) e->on_chunk(e->on_chunk_user, e->last_chunks, true);
      ++e->last_chunks;
    }
    if (iree_status_is_ok(status) && p + M >= end) {
      if (e->last_chunks && cancelled(e)) {
        r = SA_LLM_CANCELLED;
      } else {
        uint32_t s0 = end - M;  // (may overlap positions already written)
        have_logits = want_logits || !e->has_prefill_kv;
        status = step(e, have_logits ? fn_prefill : fn_prefill_kv, h + s0, s0, M);
        if (iree_status_is_ok(status) && e->on_chunk) e->on_chunk(e->on_chunk_user, e->last_chunks, true);
        ++e->last_chunks;
      }
    } else if (iree_status_is_ok(status)) {
      r = SA_LLM_CANCELLED;
    }
  } else {
    for (uint32_t p = s->n_past; p < end && iree_status_is_ok(status); ++p) {
      if (p > s->n_past && cancelled(e)) {
        r = SA_LLM_CANCELLED;
        break;
      }
      status = step(e, fn_main, h + p, p, 1);
      have_logits = true;
      if (iree_status_is_ok(status) && e->on_chunk) e->on_chunk(e->on_chunk_user, e->last_decodes, false);
      ++e->last_decodes;
    }
  }
  if (!iree_status_is_ok(status)) {
    r = fail_status(e, status, false);
    s->valid = false;
  } else if (r == SA_LLM_CANCELLED) {
    fail(e, SA_LLM_CANCELLED, "cancelled at n_past %u", s->n_past);
  } else {
    if (have_logits && !e->n_vocab) e->n_vocab = (uint32_t)e->scratch_count;
    if (have_logits && e->scratch_count != e->n_vocab) {
      r = fail(e, SA_LLM_INCOMPATIBLE, "the module returned %zu logits, the manifest says %u",
               (size_t)e->scratch_count, e->n_vocab);
      s->valid = false;
    } else {
      if (logits && have_logits) memcpy(logits, e->scratch, (size_t)e->n_vocab * sizeof(float));
      s->n_past = end;
    }
  }
  iree_slim_mutex_unlock(&e->mutex);
  return r;
}

sa_llm_status_t sa_llm_eval(sa_llm_session_t* s, const int32_t* tokens, uint32_t n, float* logits) {
  return sa_llm_eval_ex(s, tokens, n, logits != NULL, logits);
}

sa_llm_status_t sa_llm_eval_batch(sa_llm_session_t* const* sessions, uint32_t n, const int32_t* tokens,
                                  float* logits) {
  if (!sessions || !tokens || n == 0 || n > SA_LLM_MAX_SLOTS || !sessions[0] || !sessions[0]->engine)
    return SA_LLM_INVALID_ARG;
  sa_llm_engine_t* e = sessions[0]->engine;
  iree_slim_mutex_lock(&e->mutex);
  sa_llm_status_t r = e->lost ? SA_LLM_DEVICE_LOST : SA_LLM_OK;
  uint32_t used = 0;  // (slots seen: the sessions distinct)
  for (uint32_t i = 0; i < n && r == SA_LLM_OK; ++i) {
    sa_llm_session_t* s = sessions[i];
    if (!s || s->engine != e || (used >> s->slot) & 1u) {
      r = fail(e, SA_LLM_INVALID_ARG, "batch: session %u absent, of another engine or given twice", i);
    } else if (!s->valid) {
      r = fail(e, SA_LLM_DEVICE_ERROR, "batch: session %u failed; sa_llm_reset it", i);
    } else if (s->n_past + 1 > e->steps.n_ctx) {
      r = fail(e, SA_LLM_CONTEXT_FULL, "batch: session %u at the compiled context %u", i, e->steps.n_ctx);
    } else if (tokens[i] < 0 || (e->n_vocab && (uint32_t)tokens[i] >= e->n_vocab)) {
      r = fail(e, SA_LLM_INVALID_ARG, "batch: token %d of session %u outside the vocabulary (%u)", tokens[i], i,
               e->n_vocab);
    }
    if (s) used |= 1u << s->slot;
  }
  bool together = r == SA_LLM_OK && e->has_decode_all && n == e->n_slots;
  if (r != SA_LLM_OK || !together) {
    iree_slim_mutex_unlock(&e->mutex);
    // (not all slots: each session's decode step, as sa_llm_eval)
    for (uint32_t i = 0; i < n && r == SA_LLM_OK; ++i)
      r = sa_llm_eval(sessions[i], &tokens[i], 1, logits ? logits + (size_t)i * e->n_vocab : NULL);
    return r;
  }
  e->last_chunks = 0;
  e->last_decodes = 1;
  e->last_transfer_s = e->last_invoke_s = 0;
  // row s: slot s's session; the attention length each row's own
  // (decode_all_rows), else the longest one's for all
  int64_t tok[SA_LLM_MAX_SLOTS];
  uint32_t row_of[SA_LLM_MAX_SLOTS], row_last[SA_LLM_MAX_SLOTS], last = 0;
  for (uint32_t i = 0; i < n; ++i) {
    sa_llm_session_t* s = sessions[i];
    row_of[i] = s->slot;
    tok[s->slot] = tokens[i];
    e->positions[s->slot] = (int64_t)s->n_past;
    row_last[s->slot] = s->n_past;
    if (s->n_past > last) last = s->n_past;
  }
  iree_status_t status =
      e->decode_all_rows
          ? sa_llm_call_rows(e, e->fn_decode_all, tok, e->positions, n, row_last, n, &e->scratch, &e->scratch_count)
          : sa_llm_call(e, e->fn_decode_all, tok, e->positions, n, last, &e->scratch, &e->scratch_count);
  if (!iree_status_is_ok(status)) {
    r = fail_status(e, status, false);
    for (uint32_t i = 0; i < n; ++i) sessions[i]->valid = false;
  } else {
    if (!e->n_vocab) e->n_vocab = (uint32_t)(e->scratch_count / n);
    if (e->scratch_count != (iree_host_size_t)n * e->n_vocab) {
      r = fail(e, SA_LLM_INCOMPATIBLE, "decode%u returned %zu logits, the manifest says %u a row", n,
               (size_t)e->scratch_count, e->n_vocab);
      for (uint32_t i = 0; i < n; ++i) sessions[i]->valid = false;
    } else {
      for (uint32_t i = 0; i < n; ++i) {
        sa_llm_session_t* s = sessions[i];
        s->history[s->n_past] = tokens[i];
        s->n_past += 1;
        if (logits)
          memcpy(logits + (size_t)i * e->n_vocab, e->scratch + (size_t)row_of[i] * e->n_vocab,
                 (size_t)e->n_vocab * sizeof(float));
      }
    }
  }
  iree_slim_mutex_unlock(&e->mutex);
  return r;
}
