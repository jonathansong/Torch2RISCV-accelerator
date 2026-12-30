// libsa_llm_remote: the engine API (sa_llm.h) over TCP to sa-llm-server
// (integrations/llama_vllm_framework_integration.md §8.2; the protocol:
// sa_llm_proto.h). No IREE: a framework on the host links it in place of
// libsa_llm and opens "tcp://HOST:PORT" (the bundle is the server's).
//
// One step is one round trip. A broken connection (or no frame for
// SA_LLM_REMOTE_TIMEOUT_MS, default 120000: PROGRESS frames during a long
// prefill keep it alive) gives SA_LLM_DISCONNECTED; every call on any session
// then fails the same way, except sa_llm_reset, which connects again if needed
// and gives its session an empty one on the server (the other sessions each
// need their own sa_llm_reset). An EVAL is never resent: whether it ran is not
// known. After the server's DEVICE_LOST the server exits; sa_llm_reset connects
// again too (once a new server listens).
//
// Protocol version 2 (several sessions, EVAL_BATCH) when the server speaks it,
// else 1 (one session); SA_LLM_REMOTE_PROTO=1 asks for version 1.
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "sa_llm.h"
#include "sa_llm_proto.h"

#define MAX_SESSIONS 8

struct sa_llm_engine {
  char host[256];
  char port[16];
  int fd;                    // -1: not connected
  uint32_t version;          // the protocol spoken (1 or 2)
  uint32_t n_slots;          // the server's sessions at most (1 with version 1)
  sa_llm_info_t info;
  int (*should_cancel)(void* user);
  void* user;
  sa_llm_session_t* sessions[MAX_SESSIONS];
  char* manifest;
  char last_error[2048];
};

struct sa_llm_session {
  sa_llm_engine_t* e;
  int64_t id;                // the server's session (-1: none: connect or reset first)
  uint32_t n_past;
};

static void set_error(sa_llm_engine_t* e, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(e->last_error, sizeof(e->last_error), fmt, ap);
  va_end(ap);
}

static double now_s(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

static int timeout_ms(void) {
  const char* v = getenv("SA_LLM_REMOTE_TIMEOUT_MS");
  int t = v ? atoi(v) : 0;
  return t > 0 ? t : 120000;
}

// (every session loses its server session: each needs sa_llm_reset)
static void disconnect(sa_llm_engine_t* e) {
  if (e->fd >= 0) close(e->fd);
  e->fd = -1;
  for (int i = 0; i < MAX_SESSIONS; ++i)
    if (e->sessions[i]) e->sessions[i]->id = -1, e->sessions[i]->n_past = 0;
}

static bool write_all(int fd, const void* p, size_t n) {
  const char* c = (const char*)p;
  while (n) {
    ssize_t k = send(fd, c, n, MSG_NOSIGNAL);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) return false;
    c += k;
    n -= (size_t)k;
  }
  return true;
}

static bool read_all(int fd, void* p, size_t n, int tmo) {
  char* c = (char*)p;
  while (n) {
    struct pollfd pf = {fd, POLLIN, 0};
    int r = poll(&pf, 1, tmo);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    ssize_t k = recv(fd, c, n, 0);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) return false;
    c += k;
    n -= (size_t)k;
  }
  return true;
}

static bool send_frame(sa_llm_engine_t* e, uint32_t type, const void* a, size_t na, const void* b, size_t nb) {
  sa_llm_frame_header_t h = {(uint32_t)(na + nb), type};
  return write_all(e->fd, &h, sizeof(h)) && (!na || write_all(e->fd, a, na)) && (!nb || write_all(e->fd, b, nb));
}

// Waits for the answer to the request just sent: PROGRESS frames are skipped
// (each restarts the timeout); should_cancel is asked while waiting (a CANCEL
// is sent once). Returns the frame (payload malloc'd) or false: disconnected.
static bool wait_answer(sa_llm_engine_t* e, uint32_t want_type, char** payload, uint32_t* len, bool cancellable) {
  const int tmo = timeout_ms();
  double last = now_s();
  bool cancel_sent = false;
  *payload = NULL;
  for (;;) {
    // (asked on every turn: PROGRESS frames may come faster than the poll's period)
    if (cancellable && !cancel_sent && e->should_cancel && e->should_cancel(e->user)) {
      if (!send_frame(e, SA_LLM_MSG_CANCEL, NULL, 0, NULL, 0)) {
        set_error(e, "sa_llm_remote: the connection broke (sending CANCEL)");
        return false;
      }
      cancel_sent = true;
    }
    struct pollfd pf = {e->fd, POLLIN, 0};
    int r = poll(&pf, 1, 20);
    if (r < 0 && errno == EINTR) continue;
    if (r < 0) {
      set_error(e, "sa_llm_remote: poll: %s", strerror(errno));
      return false;
    }
    if (r == 0) {
      if ((now_s() - last) * 1e3 > tmo) {
        set_error(e, "sa_llm_remote: no answer from %s:%s for %d ms", e->host, e->port, tmo);
        return false;
      }
      continue;
    }
    sa_llm_frame_header_t h;
    if (!read_all(e->fd, &h, sizeof(h), tmo) || h.length > SA_LLM_PROTO_MAX_FRAME) {
      set_error(e, "sa_llm_remote: the connection to %s:%s broke", e->host, e->port);
      return false;
    }
    char* p = h.length ? malloc(h.length) : NULL;
    if (h.length && (!p || !read_all(e->fd, p, h.length, tmo))) {
      free(p);
      set_error(e, "sa_llm_remote: the connection to %s:%s broke (in a frame)", e->host, e->port);
      return false;
    }
    last = now_s();
    if (h.type == SA_LLM_MSG_PROGRESS) {
      free(p);
      continue;
    }
    if (h.type != want_type) {
      free(p);
      set_error(e, "sa_llm_remote: frame %u, expected %u", h.type, want_type);
      return false;
    }
    *payload = p;
    *len = h.length;
    return true;
  }
}

static uint32_t u32_at(const char* p, uint32_t i) {
  uint32_t v;
  memcpy(&v, p + 4 * i, 4);
  return v;
}

// connects and says HELLO in `version`; no session on the server yet (version
// 1: the server's one session, empty)
static sa_llm_status_t connect_hello_v(sa_llm_engine_t* e, uint32_t version, uint32_t* server_version) {
  disconnect(e);
  *server_version = 0;
  struct addrinfo hints = {0}, *res = NULL;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  int g = getaddrinfo(e->host, e->port, &hints, &res);
  if (g) {
    set_error(e, "sa_llm_remote: %s: %s", e->host, gai_strerror(g));
    return SA_LLM_DISCONNECTED;
  }
  int fd = -1;
  for (struct addrinfo* a = res; a; a = a->ai_next) {
    fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
    if (fd < 0) continue;
    if (!connect(fd, a->ai_addr, a->ai_addrlen)) break;
    close(fd);
    fd = -1;
  }
  freeaddrinfo(res);
  if (fd < 0) {
    set_error(e, "sa_llm_remote: cannot connect to %s:%s: %s", e->host, e->port, strerror(errno));
    return SA_LLM_DISCONNECTED;
  }
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  e->fd = fd;
  uint32_t hello[2] = {version, SA_LLM_ABI_VERSION};
  char* p;
  uint32_t len;
  if (!send_frame(e, SA_LLM_MSG_HELLO, hello, sizeof(hello), NULL, 0) ||
      !wait_answer(e, SA_LLM_MSG_HELLO_OK, &p, &len, false)) {
    disconnect(e);
    return SA_LLM_DISCONNECTED;
  }
  sa_llm_status_t st = SA_LLM_DISCONNECTED;
  if (len >= 28) {
    st = (sa_llm_status_t)u32_at(p, 0);
    *server_version = u32_at(p, 1);
    // (n_slots only in a version 2 answer that says OK)
    uint32_t h = st == SA_LLM_OK && *server_version >= 2 ? 32 : 28;
    uint32_t nm = len >= h ? u32_at(p, h / 4 - 1) : 0;
    if (len >= h && h + (uint64_t)nm + 4 <= len) {
      uint32_t m = u32_at(p + h + nm, 0);
      if (st != SA_LLM_OK)
        set_error(e, "sa_llm_remote: %s: %.*s", sa_llm_status_name(st), (int)(m < len ? m : 0), p + h + 4 + nm);
      if (st == SA_LLM_OK) {
        e->version = *server_version;
        e->n_slots = h == 32 ? u32_at(p, 6) : 1;
        if (e->n_slots < 1) e->n_slots = 1;
        if (e->n_slots > MAX_SESSIONS) e->n_slots = MAX_SESSIONS;
        e->info.n_vocab = u32_at(p, 2);
        e->info.n_ctx = u32_at(p, 3);
        e->info.prefill_chunk = u32_at(p, 4);
        e->info.attention_pad = u32_at(p, 5);
        free(e->manifest);
        e->manifest = malloc(nm + 1);
        if (e->manifest) {
          memcpy(e->manifest, p + h, nm);
          e->manifest[nm] = 0;
        }
      }
    } else {
      st = SA_LLM_DISCONNECTED;
      set_error(e, "sa_llm_remote: a malformed HELLO_OK");
    }
  }
  free(p);
  if (st != SA_LLM_OK) disconnect(e);
  return st;
}

// version 2, or 1 with a server that speaks only 1 (or SA_LLM_REMOTE_PROTO=1)
static sa_llm_status_t connect_hello(sa_llm_engine_t* e) {
  const char* pv = getenv("SA_LLM_REMOTE_PROTO");
  uint32_t want = pv && atoi(pv) == 1 ? 1u : SA_LLM_PROTO_VERSION, sv = 0;
  sa_llm_status_t st = connect_hello_v(e, want, &sv);
  if (st == SA_LLM_INCOMPATIBLE && want > 1 && sv == 1) st = connect_hello_v(e, 1, &sv);
  return st;
}

// RESULT: status, n_past, message (and logits)
static sa_llm_status_t take_result(sa_llm_engine_t* e, sa_llm_session_t* s, const char* p, uint32_t len,
                                   float* logits) {
  if (len < 12 || 12 + (uint64_t)u32_at(p, 2) > len) {
    set_error(e, "sa_llm_remote: a malformed RESULT");
    disconnect(e);
    return SA_LLM_DISCONNECTED;
  }
  sa_llm_status_t st = (sa_llm_status_t)u32_at(p, 0);
  uint32_t m = u32_at(p, 2);
  if (s) s->n_past = u32_at(p, 1);
  if (st != SA_LLM_OK) set_error(e, "%.*s", (int)m, p + 12);
  if (st == SA_LLM_OK && logits) {
    if (len != 12 + m + 4ull * e->info.n_vocab) {
      set_error(e, "sa_llm_remote: RESULT without the logits");
      disconnect(e);
      return SA_LLM_DISCONNECTED;
    }
    memcpy(logits, p + 12 + m, 4ull * e->info.n_vocab);
  }
  if (st == SA_LLM_DEVICE_LOST) disconnect(e);  // (the server exits)
  return st;
}

SA_LLM_API uint32_t sa_llm_abi_version(void) { return SA_LLM_ABI_VERSION; }

// Diagnostics of the local engine only (sa_llm.h): no device context here.
SA_LLM_API void sa_llm_profile_reset(void) {}
SA_LLM_API void sa_llm_profile_report(double per_step, const char* label) {
  (void)per_step;
  (void)label;
}
SA_LLM_API void sa_llm_profile_totals(uint64_t* dispatches, uint64_t* cycles, uint64_t* host_ns) {
  if (dispatches) *dispatches = 0;
  if (cycles) *cycles = 0;
  if (host_ns) *host_ns = 0;
}

SA_LLM_API const char* sa_llm_status_name(sa_llm_status_t s) {
  static const char* names[] = {"OK",           "INVALID_ARG",  "CONTEXT_FULL", "INCOMPATIBLE", "DEVICE_ERROR",
                                "DEVICE_LOST",  "DISCONNECTED", "CANCELLED",    "BUSY"};
  return (unsigned)s < sizeof(names) / sizeof(names[0]) ? names[s] : "UNKNOWN";
}

SA_LLM_API sa_llm_status_t sa_llm_open(const sa_llm_config_t* cfg, sa_llm_engine_t** out) {
  if (!out) return SA_LLM_INVALID_ARG;
  *out = NULL;
  if (!cfg || cfg->struct_size < sizeof(sa_llm_config_t) || !cfg->endpoint) return SA_LLM_INVALID_ARG;
  const char* ep = cfg->endpoint;
  if (strncmp(ep, "tcp://", 6)) {
    fprintf(stderr, "sa_llm_open: libsa_llm_remote takes tcp://HOST:PORT, not '%s'\n", ep);
    return SA_LLM_INVALID_ARG;
  }
  ep += 6;
  const char* colon = strrchr(ep, ':');
  if (!colon || colon == ep || (size_t)(colon - ep) >= 256 || strlen(colon + 1) >= 16) return SA_LLM_INVALID_ARG;
  sa_llm_engine_t* e = calloc(1, sizeof(*e));
  if (!e) return SA_LLM_INVALID_ARG;
  memcpy(e->host, ep, (size_t)(colon - ep));
  if (e->host[0] == '[') {  // [v6 address]
    memmove(e->host, e->host + 1, strlen(e->host));
    char* b = strchr(e->host, ']');
    if (b) *b = 0;
  }
  strcpy(e->port, colon + 1);
  e->fd = -1;
  e->should_cancel = cfg->should_cancel;
  e->user = cfg->user;
  e->info.struct_size = sizeof(e->info);
  sa_llm_status_t r = connect_hello(e);
  if (r != SA_LLM_OK) {
    fprintf(stderr, "sa_llm_open: %s: %s\n", sa_llm_status_name(r), e->last_error);
    free(e->manifest);
    free(e);
    return r;
  }
  *out = e;
  return SA_LLM_OK;
}

SA_LLM_API sa_llm_status_t sa_llm_get_info(const sa_llm_engine_t* e, sa_llm_info_t* info) {
  if (!e || !info || info->struct_size < sizeof(sa_llm_info_t)) return SA_LLM_INVALID_ARG;
  uint32_t size = info->struct_size;
  *info = e->info;
  info->struct_size = size;
  return SA_LLM_OK;
}

SA_LLM_API void sa_llm_close(sa_llm_engine_t* e) {
  if (!e) return;
  for (int i = 0; i < MAX_SESSIONS; ++i)
    if (e->sessions[i]) e->sessions[i]->e = NULL;
  disconnect(e);
  free(e->manifest);
  free(e);
}

// (the server's answer to a request just sent: RESULT, for session s)
static sa_llm_status_t simple(sa_llm_engine_t* e, sa_llm_session_t* s, uint32_t type, const void* a, size_t na,
                              const void* b, size_t nb, float* logits, bool cancellable, char** keep,
                              uint32_t* keep_len) {
  char* p;
  uint32_t len;
  if (!send_frame(e, type, a, na, b, nb) || !wait_answer(e, SA_LLM_MSG_RESULT, &p, &len, cancellable)) {
    if (!strstr(e->last_error, "sa_llm_remote")) set_error(e, "sa_llm_remote: the connection broke (%u)", type);
    disconnect(e);
    return SA_LLM_DISCONNECTED;
  }
  sa_llm_status_t st = take_result(e, s, p, len, logits);
  if (keep && st == SA_LLM_OK) {
    *keep = p;
    *keep_len = len;
  } else {
    free(p);
  }
  return st;
}

// a session on the server for s (connected): version 2 SESSION_CREATE, version 1 the one session
static sa_llm_status_t open_server_session(sa_llm_engine_t* e, sa_llm_session_t* s) {
  if (e->version < 2) {
    for (int i = 0; i < MAX_SESSIONS; ++i)
      if (e->sessions[i] && e->sessions[i] != s && e->sessions[i]->id >= 0) {
        set_error(e, "sa_llm_remote: the server speaks protocol 1: one session");
        return SA_LLM_BUSY;
      }
    s->id = 0;
    s->n_past = 0;
    return SA_LLM_OK;
  }
  char* p = NULL;
  uint32_t len = 0;
  sa_llm_status_t st = simple(e, NULL, SA_LLM_MSG_SESSION_CREATE, NULL, 0, NULL, 0, NULL, false, &p, &len);
  if (st != SA_LLM_OK) return st;
  uint32_t m = u32_at(p, 2);
  if (len != 12 + m + 4) {
    free(p);
    set_error(e, "sa_llm_remote: a malformed SESSION_CREATE answer");
    disconnect(e);
    return SA_LLM_DISCONNECTED;
  }
  s->id = u32_at(p + 12 + m, 0);
  s->n_past = 0;
  free(p);
  return SA_LLM_OK;
}

SA_LLM_API sa_llm_status_t sa_llm_session_create(sa_llm_engine_t* e, sa_llm_session_t** out) {
  if (!e || !out) return SA_LLM_INVALID_ARG;
  *out = NULL;
  int slot = -1;
  for (int i = 0; i < MAX_SESSIONS && slot < 0; ++i)
    if (!e->sessions[i]) slot = i;
  if (slot < 0) return SA_LLM_BUSY;
  if (e->fd < 0) {
    if (!e->last_error[0]) set_error(e, "sa_llm_remote: not connected");
    return SA_LLM_DISCONNECTED;
  }
  sa_llm_session_t* s = calloc(1, sizeof(*s));
  if (!s) return SA_LLM_INVALID_ARG;
  s->e = e;
  s->id = -1;
  sa_llm_status_t st = open_server_session(e, s);
  if (st != SA_LLM_OK) {
    free(s);
    return st;
  }
  e->sessions[slot] = s;
  *out = s;
  return SA_LLM_OK;
}

SA_LLM_API void sa_llm_session_destroy(sa_llm_session_t* s) {
  if (!s) return;
  sa_llm_engine_t* e = s->e;
  if (e) {
    if (e->fd >= 0 && s->id >= 0 && e->version >= 2) {  // (best effort: the server frees the slot)
      uint32_t id = (uint32_t)s->id;
      simple(e, NULL, SA_LLM_MSG_SESSION_DESTROY, &id, 4, NULL, 0, NULL, false, NULL, NULL);
    }
    for (int i = 0; i < MAX_SESSIONS; ++i)
      if (e->sessions[i] == s) e->sessions[i] = NULL;
  }
  free(s);
}

// a request's session word (version 2) and the rest of its header
static size_t with_id(const sa_llm_session_t* s, uint32_t* buf, const uint32_t* rest, size_t nrest) {
  size_t k = 0;
  if (s->e->version >= 2) buf[k++] = (uint32_t)s->id;
  for (size_t i = 0; i < nrest; ++i) buf[k++] = rest[i];
  return 4 * k;
}

static bool usable(sa_llm_session_t* s) {
  sa_llm_engine_t* e = s->e;
  if (e->fd >= 0 && s->id >= 0) return true;
  if (e->fd >= 0 || !e->last_error[0])
    set_error(e, "sa_llm_remote: %s (sa_llm_reset connects again)", e->fd < 0 ? "not connected" : "no session on the server");
  return false;
}

SA_LLM_API sa_llm_status_t sa_llm_eval(sa_llm_session_t* s, const int32_t* tokens, uint32_t n, float* logits) {
  if (!s || !s->e || (n && !tokens)) return SA_LLM_INVALID_ARG;
  sa_llm_engine_t* e = s->e;
  if (!usable(s)) return SA_LLM_DISCONNECTED;
  uint32_t rest[3] = {s->n_past, logits ? 1u : 0u, n}, head[4];
  size_t nh = with_id(s, head, rest, 3);
  return simple(e, s, SA_LLM_MSG_EVAL, head, nh, tokens, 4ull * n, logits, true, NULL, NULL);
}

// One decode token of each of n sessions in one request (version 2); with
// version 1, a batch of one session is its step.
SA_LLM_API sa_llm_status_t sa_llm_eval_batch(sa_llm_session_t* const* sessions, uint32_t n, const int32_t* tokens,
                                             float* logits) {
  if (!sessions || !tokens || n == 0 || n > MAX_SESSIONS || !sessions[0] || !sessions[0]->e)
    return SA_LLM_INVALID_ARG;
  sa_llm_engine_t* e = sessions[0]->e;
  for (uint32_t i = 0; i < n; ++i) {
    if (!sessions[i] || sessions[i]->e != e) return SA_LLM_INVALID_ARG;
    for (uint32_t j = 0; j < i; ++j)
      if (sessions[j] == sessions[i]) {
        set_error(e, "batch: session %u given twice", i);
        return SA_LLM_INVALID_ARG;
      }
  }
  if (e->version < 2) {
    if (n != 1) {
      set_error(e, "sa_llm_remote: the server speaks protocol 1: a batch of one session");
      return SA_LLM_INVALID_ARG;
    }
    return sa_llm_eval(sessions[0], tokens, 1, logits);
  }
  for (uint32_t i = 0; i < n; ++i)
    if (!usable(sessions[i])) return SA_LLM_DISCONNECTED;
  uint32_t body[2 + 3 * MAX_SESSIONS];
  body[0] = n;
  body[1] = logits ? 1u : 0u;
  for (uint32_t i = 0; i < n; ++i) {
    body[2 + 3 * i] = (uint32_t)sessions[i]->id;
    body[3 + 3 * i] = sessions[i]->n_past;
    memcpy(&body[4 + 3 * i], &tokens[i], 4);
  }
  char* p;
  uint32_t len;
  if (!send_frame(e, SA_LLM_MSG_EVAL_BATCH, body, 4 * (2 + 3 * n), NULL, 0) ||
      !wait_answer(e, SA_LLM_MSG_BATCH_RESULT, &p, &len, true)) {
    if (!strstr(e->last_error, "sa_llm_remote")) set_error(e, "sa_llm_remote: the connection broke (EVAL_BATCH)");
    disconnect(e);
    return SA_LLM_DISCONNECTED;
  }
  sa_llm_status_t st = SA_LLM_DISCONNECTED;
  if (len >= 4 * (3 + n) && u32_at(p, 1) == n) {
    st = (sa_llm_status_t)u32_at(p, 0);
    uint32_t m = u32_at(p, 2 + n), at = 4 * (3 + n);
    if (at + (uint64_t)m > len) {
      st = SA_LLM_DISCONNECTED;
    } else {
      for (uint32_t i = 0; i < n; ++i) sessions[i]->n_past = u32_at(p, 2 + i);
      if (st != SA_LLM_OK) set_error(e, "%.*s", (int)m, p + at);
      if (st == SA_LLM_OK && logits) {
        if (len != at + m + 4ull * n * e->info.n_vocab) st = SA_LLM_DISCONNECTED;
        else memcpy(logits, p + at + m, 4ull * n * e->info.n_vocab);
      }
    }
  }
  free(p);
  if (st == SA_LLM_DISCONNECTED) {
    set_error(e, "sa_llm_remote: a malformed BATCH_RESULT");
    disconnect(e);
  }
  if (st == SA_LLM_DEVICE_LOST) disconnect(e);  // (the server exits)
  return st;
}

SA_LLM_API uint32_t sa_llm_n_slots(const sa_llm_engine_t* e) { return e ? e->n_slots : 0; }

SA_LLM_API sa_llm_status_t sa_llm_truncate(sa_llm_session_t* s, uint32_t n_past) {
  if (!s || !s->e) return SA_LLM_INVALID_ARG;
  if (!usable(s)) return SA_LLM_DISCONNECTED;
  uint32_t rest[2] = {s->n_past, n_past}, head[3];
  size_t nh = with_id(s, head, rest, 2);
  return simple(s->e, s, SA_LLM_MSG_TRUNCATE, head, nh, NULL, 0, NULL, false, NULL, NULL);
}

// Empties the session; connects again when the connection is gone, and opens
// the session on the server when it has none (after a reconnection).
SA_LLM_API sa_llm_status_t sa_llm_reset(sa_llm_session_t* s) {
  if (!s || !s->e) return SA_LLM_INVALID_ARG;
  sa_llm_engine_t* e = s->e;
  if (e->fd < 0) {
    sa_llm_status_t st = connect_hello(e);
    if (st != SA_LLM_OK) return st;
  }
  if (s->id < 0) return open_server_session(e, s);
  uint32_t head[1];
  size_t nh = with_id(s, head, NULL, 0);
  return simple(e, s, SA_LLM_MSG_RESET, head, nh, NULL, 0, NULL, false, NULL, NULL);
}

SA_LLM_API uint32_t sa_llm_n_past(const sa_llm_session_t* s) { return s && s->e ? s->n_past : 0; }

SA_LLM_API const char* sa_llm_last_error(const sa_llm_engine_t* e) { return e ? e->last_error : ""; }
