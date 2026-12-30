// sa-llm-server: the engine (libsa_llm) behind a TCP socket for a framework on
// another machine (integrations/llama_vllm_framework_integration.md §8.2; the
// protocol: sa_llm_proto.h). One client at a time; a second client is told BUSY.
// A version 1 client has one session (opened at its HELLO), a version 2 client
// opens up to the bundle's KV cache slots (docs/two_sequence_serving_design.md §5.2). Listens on the loopback address by default: reach it through an
// SSH tunnel (the protocol has no authentication).
//
//   sa-llm-server --bundle DIR [--listen 127.0.0.1:7070]
//
// On the board under board_launcher.py (the overlay, rt_fw); on the host with
// SA_SIM_SOCKET (the simulator). After DEVICE_LOST it answers, then exits with
// status 3 without releasing the device: a new launch restarts the firmware.
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "sa_llm.h"
#include "sa_llm_internal.h"
#include "sa_llm_proto.h"

typedef struct {
  sa_llm_engine_t* e;
  sa_llm_session_t* sess[SA_LLM_MAX_SLOTS];  // the client's sessions by id (NULL: free)
  sa_llm_session_t* s;                       // the request's session (NULL: none)
  uint32_t version;                          // the client's protocol version
  uint32_t n_slots;
  sa_llm_info_t info;
  char* manifest;
  size_t manifest_len;
  int listener;
  int client;          // -1: none
  bool hello;          // the client said HELLO
  bool cancel;         // a CANCEL arrived during the eval
  bool broken;         // the connection failed during the eval
  float* logits;        // [n_slots x n_vocab]
  uint32_t evals, requests;
} server_t;

static double now_s(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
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

// waits up to timeout_ms for the first byte, then reads all of it
static bool read_all(int fd, void* p, size_t n, int timeout_ms) {
  char* c = (char*)p;
  while (n) {
    struct pollfd pf = {fd, POLLIN, 0};
    int r = poll(&pf, 1, timeout_ms);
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

static bool send_frame(int fd, uint32_t type, const void* a, size_t na, const void* b, size_t nb, const void* c,
                       size_t nc) {
  sa_llm_frame_header_t h = {(uint32_t)(na + nb + nc), type};
  return write_all(fd, &h, sizeof(h)) && (!na || write_all(fd, a, na)) && (!nb || write_all(fd, b, nb)) &&
         (!nc || write_all(fd, c, nc));
}

// reads one frame; *payload is malloc'd (NULL when empty)
static bool read_frame(int fd, uint32_t* type, char** payload, uint32_t* len, int timeout_ms) {
  sa_llm_frame_header_t h;
  *payload = NULL;
  if (!read_all(fd, &h, sizeof(h), timeout_ms)) return false;
  if (h.length > SA_LLM_PROTO_MAX_FRAME) return false;
  *type = h.type;
  *len = h.length;
  if (!h.length) return true;
  *payload = malloc(h.length);
  if (!*payload) return false;
  if (!read_all(fd, *payload, h.length, 30000)) {
    free(*payload);
    *payload = NULL;
    return false;
  }
  return true;
}

static uint32_t u32_at(const char* p, uint32_t i) {
  uint32_t v;
  memcpy(&v, p + 4 * i, 4);
  return v;
}

// (n_past of the request's session; tail: bytes after the message, as logits are)
static bool send_result_tail(server_t* sv, sa_llm_status_t st, const void* tail, size_t ntail) {
  const char* msg = st == SA_LLM_OK ? "" : sa_llm_last_error(sv->e);
  if (!msg) msg = "";
  uint32_t head[3] = {(uint32_t)st, sv->s ? sa_llm_n_past(sv->s) : 0, (uint32_t)strlen(msg)};
  return send_frame(sv->client, SA_LLM_MSG_RESULT, head, sizeof(head), msg, head[2], tail, ntail);
}

static bool send_result(server_t* sv, sa_llm_status_t st, const float* logits) {
  return send_result_tail(sv, st, logits, logits ? sv->info.n_vocab * sizeof(float) : 0);
}

static bool send_refusal(server_t* sv, sa_llm_status_t st, const char* msg) {
  uint32_t head[3] = {(uint32_t)st, sv->s ? sa_llm_n_past(sv->s) : 0, (uint32_t)strlen(msg)};
  return send_frame(sv->client, SA_LLM_MSG_RESULT, head, sizeof(head), msg, head[2], NULL, 0);
}

// the client's sessions closed (a new client, or the connection gone)
static sa_llm_status_t close_sessions(server_t* sv) {
  sa_llm_status_t r = SA_LLM_OK;
  for (uint32_t i = 0; i < SA_LLM_MAX_SLOTS; ++i) {
    if (!sv->sess[i]) continue;
    sa_llm_status_t q = sa_llm_reset(sv->sess[i]);  // (DEVICE_LOST shows here)
    if (q == SA_LLM_DEVICE_LOST) r = q;
    sa_llm_session_destroy(sv->sess[i]);
    sv->sess[i] = NULL;
  }
  sv->s = NULL;
  return r;
}

static void drop_client(server_t* sv, const char* why) {
  if (sv->client < 0) return;
  close(sv->client);
  sv->client = -1;
  sv->hello = false;
  sa_llm_status_t r = close_sessions(sv);  // the sessions are discarded with the connection
  fprintf(stderr, "sa-llm-server: client dropped (%s); sessions closed: %s\n", why, sa_llm_status_name(r));
  if (r == SA_LLM_DEVICE_LOST) {
    fprintf(stderr, "sa-llm-server: the device is lost; exiting\n");
    _exit(3);
  }
}

// between prefill chunks and decode steps: a CANCEL or a broken connection ends the eval
static int server_should_cancel(void* user) {
  server_t* sv = (server_t*)user;
  if (sv->client < 0 || sv->broken) return 1;
  for (;;) {
    struct pollfd pf = {sv->client, POLLIN, 0};
    int r = poll(&pf, 1, 0);
    if (r <= 0) break;
    if (pf.revents & (POLLHUP | POLLERR)) {
      sv->broken = true;
      break;
    }
    uint32_t type, len;
    char* p;
    if (!read_frame(sv->client, &type, &p, &len, 1000)) {
      sv->broken = true;
      break;
    }
    free(p);
    if (type == SA_LLM_MSG_CANCEL) {
      sv->cancel = true;
    } else {  // (one request at a time)
      fprintf(stderr, "sa-llm-server: request %u during an eval: protocol error\n", type);
      sv->broken = true;
      break;
    }
  }
  return sv->cancel || sv->broken;
}

static void server_on_chunk(void* user, uint32_t index, bool prefill) {
  server_t* sv = (server_t*)user;
  if (sv->client < 0 || sv->broken) return;
  uint32_t body[2] = {index, prefill ? 1u : 0u};
  if (!send_frame(sv->client, SA_LLM_MSG_PROGRESS, body, sizeof(body), NULL, 0, NULL, 0)) sv->broken = true;
}

static void lost_exit(server_t* sv) {
  fprintf(stderr, "sa-llm-server: DEVICE_LOST: %s; exiting (a new launch restarts the firmware)\n",
          sa_llm_last_error(sv->e));
  _exit(3);
}

static void reject_busy(server_t* sv, int fd) {
  // (the HELLO is not waited for: the answer says BUSY whatever it was)
  uint32_t head[2 + 4 + 1] = {(uint32_t)SA_LLM_BUSY, SA_LLM_PROTO_VERSION, 0, 0, 0, 0, 0};  // (a refusal: no n_slots)
  const char* msg = "sa-llm-server: another client is connected";
  uint32_t m = (uint32_t)strlen(msg);
  sa_llm_frame_header_t h = {(uint32_t)(sizeof(head) + 4 + m), SA_LLM_MSG_HELLO_OK};
  if (write_all(fd, &h, sizeof(h)) && write_all(fd, head, sizeof(head))) {
    write_all(fd, &m, 4);
    write_all(fd, msg, m);
  }
  close(fd);
  (void)sv;
  fprintf(stderr, "sa-llm-server: a second client refused (BUSY)\n");
}

// the session a version 2 request names (its first word), or the version 1 client's
static bool take_session(server_t* sv, const char** p, uint32_t* len) {
  if (sv->version < 2) {
    sv->s = sv->sess[0];
    return sv->s != NULL;
  }
  if (*len < 4) return false;
  uint32_t id = u32_at(*p, 0);
  *p += 4;
  *len -= 4;
  sv->s = id < SA_LLM_MAX_SLOTS ? sv->sess[id] : NULL;
  return sv->s != NULL;
}

static void handle(server_t* sv, uint32_t type, const char* p, uint32_t len) {
  sv->requests++;
  sv->s = NULL;
  if (!sv->hello && type != SA_LLM_MSG_HELLO) {
    drop_client(sv, "no HELLO");
    return;
  }
  switch (type) {
    case SA_LLM_MSG_HELLO: {
      sa_llm_status_t st = SA_LLM_OK;
      char msg[160] = "";
      uint32_t v = len >= 4 ? u32_at(p, 0) : 0;
      if (len < 8 || v < 1 || v > SA_LLM_PROTO_VERSION || u32_at(p, 1) != SA_LLM_ABI_VERSION) {
        st = SA_LLM_INCOMPATIBLE;
        snprintf(msg, sizeof(msg), "protocol %u / ABI %u, the server's 1..%u / %u", v, len >= 8 ? u32_at(p, 1) : 0,
                 SA_LLM_PROTO_VERSION, SA_LLM_ABI_VERSION);
      } else {
        close_sessions(sv);  // a new client starts from empty sessions
        sv->version = v;
        if (v < 2 && (st = sa_llm_session_create(sv->e, &sv->sess[0])) != SA_LLM_OK)
          snprintf(msg, sizeof(msg), "session: %s", sa_llm_last_error(sv->e));
      }
      bool ok_v2 = st == SA_LLM_OK && v >= 2;
      uint32_t head[8] = {(uint32_t)st,           st == SA_LLM_OK ? v : SA_LLM_PROTO_VERSION,
                          sv->info.n_vocab,       sv->info.n_ctx,
                          sv->info.prefill_chunk, sv->info.attention_pad,
                          sv->n_slots,            (uint32_t)sv->manifest_len};
      if (!ok_v2) head[6] = (uint32_t)sv->manifest_len;  // (version 1 / a refusal: no n_slots)
      size_t nhead = ok_v2 ? sizeof(head) : sizeof(head) - 4;
      uint32_t m = (uint32_t)strlen(msg);
      sa_llm_frame_header_t h = {(uint32_t)(nhead + sv->manifest_len + 4 + m), SA_LLM_MSG_HELLO_OK};
      bool ok = write_all(sv->client, &h, sizeof(h)) && write_all(sv->client, head, nhead) &&
                write_all(sv->client, sv->manifest, sv->manifest_len) && write_all(sv->client, &m, 4) &&
                write_all(sv->client, msg, m);
      if (!ok || st != SA_LLM_OK) {
        if (st != SA_LLM_OK) fprintf(stderr, "sa-llm-server: client refused: %s\n", msg);
        drop_client(sv, ok ? "incompatible" : "send failed");
        return;
      }
      sv->hello = true;
      fprintf(stderr, "sa-llm-server: client connected (protocol %u)\n", v);
      return;
    }
    case SA_LLM_MSG_SESSION_CREATE: {
      if (sv->version < 2 || len) {
        drop_client(sv, "malformed SESSION_CREATE");
        return;
      }
      uint32_t id = 0;
      while (id < SA_LLM_MAX_SLOTS && sv->sess[id]) ++id;
      sa_llm_status_t st = id < SA_LLM_MAX_SLOTS ? sa_llm_session_create(sv->e, &sv->sess[id]) : SA_LLM_BUSY;
      if (st == SA_LLM_OK) sv->s = sv->sess[id];
      if (!send_result_tail(sv, st, &id, 4)) drop_client(sv, "send failed");
      return;
    }
    case SA_LLM_MSG_SESSION_DESTROY: {
      if (sv->version < 2 || len != 4) {
        drop_client(sv, "malformed SESSION_DESTROY");
        return;
      }
      uint32_t id = u32_at(p, 0);
      sa_llm_status_t st = SA_LLM_INVALID_ARG;
      if (id < SA_LLM_MAX_SLOTS && sv->sess[id]) {
        st = sa_llm_reset(sv->sess[id]);
        sa_llm_session_destroy(sv->sess[id]);
        sv->sess[id] = NULL;
        if (st == SA_LLM_DEVICE_ERROR) st = SA_LLM_OK;  // (gone either way)
      }
      if (!send_result(sv, st, NULL)) drop_client(sv, "send failed");
      if (st == SA_LLM_DEVICE_LOST) lost_exit(sv);
      return;
    }
    case SA_LLM_MSG_EVAL: {
      bool have = take_session(sv, &p, &len);
      if (len < 12 || len != 12 + 4 * u32_at(p, 2)) {
        drop_client(sv, "malformed EVAL");
        return;
      }
      if (!have) {
        if (!send_refusal(sv, SA_LLM_INVALID_ARG, "no such session")) drop_client(sv, "send failed");
        return;
      }
      uint32_t n_past = u32_at(p, 0), want = u32_at(p, 1), n = u32_at(p, 2);
      if (n_past != sa_llm_n_past(sv->s)) {
        char msg[128];
        snprintf(msg, sizeof(msg), "n_past %u, the server's %u: refused", n_past, sa_llm_n_past(sv->s));
        if (!send_refusal(sv, SA_LLM_INVALID_ARG, msg)) drop_client(sv, "send failed");
        return;
      }
      sv->cancel = sv->broken = false;
      double t0 = now_s();
      sa_llm_status_t st = sa_llm_eval(sv->s, (const int32_t*)(p + 12), n, want ? sv->logits : NULL);
      sv->evals++;
      if (getenv("SA_LLM_SERVER_VERBOSE"))
        fprintf(stderr, "sa-llm-server: eval of %u at %u: %s, %.1f ms\n", n, n_past, sa_llm_status_name(st),
                (now_s() - t0) * 1e3);
      if (sv->broken) {
        drop_client(sv, "the connection broke during an eval");
        if (st == SA_LLM_DEVICE_LOST) lost_exit(sv);
        return;
      }
      if (!send_result(sv, st, st == SA_LLM_OK && want ? sv->logits : NULL)) drop_client(sv, "send failed");
      if (st == SA_LLM_DEVICE_LOST) lost_exit(sv);
      return;
    }
    case SA_LLM_MSG_EVAL_BATCH: {
      uint32_t n = len >= 8 ? u32_at(p, 0) : 0, want = len >= 8 ? u32_at(p, 1) : 0;
      if (sv->version < 2 || len < 8 || n == 0 || n > SA_LLM_MAX_SLOTS || len != 8 + 12 * n) {
        drop_client(sv, "malformed EVAL_BATCH");
        return;
      }
      sa_llm_session_t* ss[SA_LLM_MAX_SLOTS];
      int32_t tok[SA_LLM_MAX_SLOTS];
      char msg[128] = "";
      for (uint32_t i = 0; i < n && !msg[0]; ++i) {
        uint32_t id = u32_at(p, 2 + 3 * i);
        ss[i] = id < SA_LLM_MAX_SLOTS ? sv->sess[id] : NULL;
        memcpy(&tok[i], p + 4 * (4 + 3 * i), 4);
        if (!ss[i]) snprintf(msg, sizeof(msg), "batch: no session %u", id);
        else if (u32_at(p, 3 + 3 * i) != sa_llm_n_past(ss[i]))
          snprintf(msg, sizeof(msg), "batch: session %u's n_past %u, the server's %u: refused", id,
                   u32_at(p, 3 + 3 * i), sa_llm_n_past(ss[i]));
      }
      sa_llm_status_t st = SA_LLM_INVALID_ARG;
      double t0 = now_s();
      if (!msg[0]) {
        sv->cancel = sv->broken = false;
        st = sa_llm_eval_batch(ss, n, tok, want ? sv->logits : NULL);
        sv->evals++;
        if (sv->broken) {
          drop_client(sv, "the connection broke during a batch");
          if (st == SA_LLM_DEVICE_LOST) lost_exit(sv);
          return;
        }
      }
      if (getenv("SA_LLM_SERVER_VERBOSE"))
        fprintf(stderr, "sa-llm-server: batch of %u: %s, %.1f ms\n", n, sa_llm_status_name(st), (now_s() - t0) * 1e3);
      const char* m = msg[0] ? msg : st == SA_LLM_OK ? "" : sa_llm_last_error(sv->e);
      if (!m) m = "";
      uint32_t head[2 + SA_LLM_MAX_SLOTS + 1];
      head[0] = (uint32_t)st;
      head[1] = n;
      for (uint32_t i = 0; i < n; ++i) head[2 + i] = ss[i] ? sa_llm_n_past(ss[i]) : 0;
      head[2 + n] = (uint32_t)strlen(m);
      bool lg = st == SA_LLM_OK && want;
      if (!send_frame(sv->client, SA_LLM_MSG_BATCH_RESULT, head, 4 * (3 + n), m, head[2 + n], lg ? sv->logits : NULL,
                      lg ? (size_t)n * sv->info.n_vocab * sizeof(float) : 0))
        drop_client(sv, "send failed");
      if (st == SA_LLM_DEVICE_LOST) lost_exit(sv);
      return;
    }
    case SA_LLM_MSG_TRUNCATE: {
      bool have = take_session(sv, &p, &len);
      if (len != 8) {
        drop_client(sv, "malformed TRUNCATE");
        return;
      }
      if (!have || u32_at(p, 0) != sa_llm_n_past(sv->s)) {
        char msg[128];
        if (have) snprintf(msg, sizeof(msg), "n_past %u, the server's %u: refused", u32_at(p, 0), sa_llm_n_past(sv->s));
        if (!send_refusal(sv, SA_LLM_INVALID_ARG, have ? msg : "no such session")) drop_client(sv, "send failed");
        return;
      }
      sa_llm_status_t st = sa_llm_truncate(sv->s, u32_at(p, 1));
      if (!send_result(sv, st, NULL)) drop_client(sv, "send failed");
      if (st == SA_LLM_DEVICE_LOST) lost_exit(sv);
      return;
    }
    case SA_LLM_MSG_RESET: {
      bool have = take_session(sv, &p, &len);
      if (len) {
        drop_client(sv, "malformed RESET");
        return;
      }
      if (!have) {
        if (!send_refusal(sv, SA_LLM_INVALID_ARG, "no such session")) drop_client(sv, "send failed");
        return;
      }
      sa_llm_status_t st = sa_llm_reset(sv->s);
      if (!send_result(sv, st, NULL)) drop_client(sv, "send failed");
      if (st == SA_LLM_DEVICE_LOST) lost_exit(sv);
      return;
    }
    case SA_LLM_MSG_CANCEL:
      return;  // (late: the eval had ended)
    default:
      drop_client(sv, "unknown request");
  }
}

static char* read_file(const char* path, size_t* len) {
  FILE* f = fopen(path, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  char* b = malloc(n > 0 ? (size_t)n : 1);
  *len = b && n > 0 ? fread(b, 1, (size_t)n, f) : 0;
  fclose(f);
  return b;
}

// one frame of the client (readable): handled, or the client dropped at its end
static void serve_frame(server_t* sv) {
  uint32_t type, len;
  char* p;
  if (!read_frame(sv->client, &type, &p, &len, 30000)) {
    drop_client(sv, "closed");
    return;
  }
  handle(sv, type, p, len);
  free(p);
}

int main(int argc, char** argv) {
  const char* bundle = NULL;
  const char* listen_at = "127.0.0.1:7070";
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--bundle") && i + 1 < argc) bundle = argv[++i];
    else if (!strcmp(argv[i], "--listen") && i + 1 < argc) listen_at = argv[++i];
    else {
      fprintf(stderr, "usage: %s --bundle DIR [--listen HOST:PORT]\n", argv[0]);
      return 2;
    }
  }
  if (!bundle) {
    fprintf(stderr, "sa-llm-server: --bundle DIR is needed\n");
    return 2;
  }
  signal(SIGPIPE, SIG_IGN);

  static server_t sv;
  sv.client = -1;
  char host[64] = "127.0.0.1";
  int port = 7070;
  const char* colon = strrchr(listen_at, ':');
  if (!colon || colon - listen_at >= (long)sizeof(host)) {
    fprintf(stderr, "sa-llm-server: --listen HOST:PORT\n");
    return 2;
  }
  memcpy(host, listen_at, (size_t)(colon - listen_at));
  host[colon - listen_at] = 0;
  port = atoi(colon + 1);

  sa_llm_config_t cfg = {sizeof(cfg), "local", bundle, server_should_cancel, &sv};
  double t0 = now_s();
  sa_llm_status_t r = sa_llm_open(&cfg, &sv.e);
  if (r != SA_LLM_OK) {
    fprintf(stderr, "sa-llm-server: cannot open %s: %s\n", bundle, sa_llm_status_name(r));
    return 1;
  }
  sv.info.struct_size = sizeof(sv.info);
  sa_llm_get_info(sv.e, &sv.info);
  sv.n_slots = sa_llm_n_slots(sv.e);
  sv.e->on_chunk = server_on_chunk;
  sv.e->on_chunk_user = &sv;
  sv.logits = malloc(sizeof(float) * sv.info.n_vocab * sv.n_slots);
  char path[4096];
  snprintf(path, sizeof(path), "%s/manifest.json", bundle);
  sv.manifest = read_file(path, &sv.manifest_len);
  if (!sv.manifest) sv.manifest_len = 0;

  sv.listener = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(sv.listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  struct sockaddr_in a = {0};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  if (inet_pton(AF_INET, host, &a.sin_addr) != 1 || bind(sv.listener, (struct sockaddr*)&a, sizeof(a)) ||
      listen(sv.listener, 4)) {
    fprintf(stderr, "sa-llm-server: cannot listen on %s: %s\n", listen_at, strerror(errno));
    return 1;
  }
  printf("sa-llm-server: %s (n_vocab %u, n_ctx %u, prefill chunk %u, %u slots) opened in %.1f s; listening on %s\n",
         bundle, sv.info.n_vocab, sv.info.n_ctx, sv.info.prefill_chunk, sv.n_slots, now_s() - t0, listen_at);
  fflush(stdout);

  for (;;) {
    struct pollfd pf[2] = {{sv.listener, POLLIN, 0}, {sv.client, POLLIN, 0}};
    int r2 = poll(pf, sv.client >= 0 ? 2 : 1, -1);
    if (r2 < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (sv.client >= 0 && (pf[1].revents & (POLLIN | POLLHUP | POLLERR))) serve_frame(&sv);
    if (pf[0].revents & POLLIN) {
      int fd = accept(sv.listener, NULL, NULL);
      if (fd >= 0) {
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        // a client that closed just before (a client process that reconnects at
        // once): its last frames and its end are read first, not taken for a
        // second client
        for (int k = 0; sv.client >= 0 && k < 16; ++k) {
          struct pollfd pc = {sv.client, POLLIN, 0};
          if (poll(&pc, 1, 100) <= 0) break;
          serve_frame(&sv);
        }
        if (sv.client >= 0) {
          reject_busy(&sv, fd);
        } else {
          sv.client = fd;
          sv.hello = false;
        }
      }
    }
  }
  return 0;
}
