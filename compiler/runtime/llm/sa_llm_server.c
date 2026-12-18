// sa-llm-server: the engine (libsa_llm) behind a TCP socket for a framework on
// another machine (integrations/llama_vllm_framework_integration.md §8.2; the
// protocol: sa_llm_proto.h). One client at a time, one session; a second client
// is told BUSY. Listens on the loopback address by default: reach it through an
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
  sa_llm_session_t* s;
  sa_llm_info_t info;
  char* manifest;
  size_t manifest_len;
  int listener;
  int client;          // -1: none
  bool hello;          // the client said HELLO
  bool cancel;         // a CANCEL arrived during the eval
  bool broken;         // the connection failed during the eval
  float* logits;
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

static bool send_result(server_t* sv, sa_llm_status_t st, const float* logits) {
  const char* msg = st == SA_LLM_OK ? "" : sa_llm_last_error(sv->e);
  if (!msg) msg = "";
  uint32_t head[3] = {(uint32_t)st, sa_llm_n_past(sv->s), (uint32_t)strlen(msg)};
  return send_frame(sv->client, SA_LLM_MSG_RESULT, head, sizeof(head), msg, head[2], logits,
                    logits ? sv->info.n_vocab * sizeof(float) : 0);
}

static bool send_refusal(server_t* sv, sa_llm_status_t st, const char* msg) {
  uint32_t head[3] = {(uint32_t)st, sa_llm_n_past(sv->s), (uint32_t)strlen(msg)};
  return send_frame(sv->client, SA_LLM_MSG_RESULT, head, sizeof(head), msg, head[2], NULL, 0);
}

static void drop_client(server_t* sv, const char* why) {
  if (sv->client < 0) return;
  close(sv->client);
  sv->client = -1;
  sv->hello = false;
  sa_llm_status_t r = sa_llm_reset(sv->s);  // the session is discarded with the connection
  fprintf(stderr, "sa-llm-server: client dropped (%s); session reset: %s\n", why, sa_llm_status_name(r));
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
  uint32_t head[2 + 4 + 1] = {(uint32_t)SA_LLM_BUSY, SA_LLM_PROTO_VERSION, 0, 0, 0, 0, 0};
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

static void handle(server_t* sv, uint32_t type, const char* p, uint32_t len) {
  sv->requests++;
  if (!sv->hello && type != SA_LLM_MSG_HELLO) {
    drop_client(sv, "no HELLO");
    return;
  }
  switch (type) {
    case SA_LLM_MSG_HELLO: {
      sa_llm_status_t st = SA_LLM_OK;
      char msg[160] = "";
      if (len < 8 || u32_at(p, 0) != SA_LLM_PROTO_VERSION || u32_at(p, 1) != SA_LLM_ABI_VERSION) {
        st = SA_LLM_INCOMPATIBLE;
        snprintf(msg, sizeof(msg), "protocol %u / ABI %u, the server's %u / %u", len >= 4 ? u32_at(p, 0) : 0,
                 len >= 8 ? u32_at(p, 1) : 0, SA_LLM_PROTO_VERSION, SA_LLM_ABI_VERSION);
      } else if (sa_llm_n_past(sv->s)) {
        sa_llm_reset(sv->s);  // a new client starts from an empty session
      }
      uint32_t head[7] = {(uint32_t)st,      SA_LLM_PROTO_VERSION,     sv->info.n_vocab,
                          sv->info.n_ctx,    sv->info.prefill_chunk,   sv->info.attention_pad,
                          (uint32_t)sv->manifest_len};
      uint32_t m = (uint32_t)strlen(msg);
      sa_llm_frame_header_t h = {(uint32_t)(sizeof(head) + sv->manifest_len + 4 + m), SA_LLM_MSG_HELLO_OK};
      bool ok = write_all(sv->client, &h, sizeof(h)) && write_all(sv->client, head, sizeof(head)) &&
                write_all(sv->client, sv->manifest, sv->manifest_len) && write_all(sv->client, &m, 4) &&
                write_all(sv->client, msg, m);
      if (!ok || st != SA_LLM_OK) {
        if (st != SA_LLM_OK) fprintf(stderr, "sa-llm-server: client refused: %s\n", msg);
        drop_client(sv, ok ? "incompatible" : "send failed");
        return;
      }
      sv->hello = true;
      fprintf(stderr, "sa-llm-server: client connected\n");
      return;
    }
    case SA_LLM_MSG_EVAL: {
      if (len < 12 || len != 12 + 4 * u32_at(p, 2)) {
        drop_client(sv, "malformed EVAL");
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
    case SA_LLM_MSG_TRUNCATE: {
      if (len != 8) {
        drop_client(sv, "malformed TRUNCATE");
        return;
      }
      if (u32_at(p, 0) != sa_llm_n_past(sv->s)) {
        char msg[128];
        snprintf(msg, sizeof(msg), "n_past %u, the server's %u: refused", u32_at(p, 0), sa_llm_n_past(sv->s));
        if (!send_refusal(sv, SA_LLM_INVALID_ARG, msg)) drop_client(sv, "send failed");
        return;
      }
      sa_llm_status_t st = sa_llm_truncate(sv->s, u32_at(p, 1));
      if (!send_result(sv, st, NULL)) drop_client(sv, "send failed");
      if (st == SA_LLM_DEVICE_LOST) lost_exit(sv);
      return;
    }
    case SA_LLM_MSG_RESET: {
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
  if ((r = sa_llm_session_create(sv.e, &sv.s)) != SA_LLM_OK) {
    fprintf(stderr, "sa-llm-server: session: %s\n", sa_llm_status_name(r));
    return 1;
  }
  sv.e->on_chunk = server_on_chunk;
  sv.e->on_chunk_user = &sv;
  sv.logits = malloc(sizeof(float) * sv.info.n_vocab);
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
  printf("sa-llm-server: %s (n_vocab %u, n_ctx %u, prefill chunk %u) opened in %.1f s; listening on %s\n", bundle,
         sv.info.n_vocab, sv.info.n_ctx, sv.info.prefill_chunk, now_s() - t0, listen_at);
  fflush(stdout);

  for (;;) {
    struct pollfd pf[2] = {{sv.listener, POLLIN, 0}, {sv.client, POLLIN, 0}};
    int r2 = poll(pf, sv.client >= 0 ? 2 : 1, -1);
    if (r2 < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (pf[0].revents & POLLIN) {
      int fd = accept(sv.listener, NULL, NULL);
      if (fd >= 0) {
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        if (sv.client >= 0) {
          reject_busy(&sv, fd);
        } else {
          sv.client = fd;
          sv.hello = false;
        }
      }
    }
    if (sv.client >= 0 && (pf[1].revents & (POLLIN | POLLHUP | POLLERR))) {
      uint32_t type, len;
      char* p;
      if (!read_frame(sv.client, &type, &p, &len, 30000)) {
        drop_client(&sv, "closed");
        continue;
      }
      handle(&sv, type, p, len);
      free(p);
    }
  }
  return 0;
}
