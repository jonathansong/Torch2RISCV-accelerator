// The remote engine's protocol (integrations/llama_vllm_framework_integration.md
// §8.2): sa-llm-server (the board) and libsa_llm_remote (the framework's side).
// TCP, little-endian, frames of a header {uint32 length of the payload, uint32
// type} and the payload. One request at a time; the server's answer to EVAL may
// be preceded by PROGRESS frames (one per prefill chunk).
//
//   HELLO      c->s  u32 version, u32 abi
//   HELLO_OK   s->c  u32 status, u32 version, sa_llm_info_t fields (n_vocab,
//                    n_ctx, prefill_chunk, attention_pad), u32 n, char manifest[n]
//                    (the bundle's manifest.json), u32 m, char message[m]
//   EVAL       c->s  u32 n_past (the client's), u32 want_logits, u32 n, i32 tokens[n]
//   PROGRESS   s->c  u32 index (the chunk done), u32 prefill (1) / decode (0)
//   TRUNCATE   c->s  u32 n_past (the client's), u32 target
//   RESET      c->s  (nothing)
//   RESULT     s->c  u32 status, u32 n_past, u32 m, char message[m], then for an
//                    EVAL with want_logits that succeeded: f32 logits[n_vocab]
//   CANCEL     c->s  (nothing; no answer: the EVAL in progress ends CANCELLED)
//
// A request whose n_past is not the server's is refused (INVALID_ARG) without
// running: the two ends disagree. A second client gets HELLO_OK with BUSY and
// is closed. After DEVICE_LOST the server answers, then exits (a new launch
// restarts the firmware). The server drops the session when the connection
// breaks; the client never resends an EVAL (it cannot know whether it ran).
#ifndef SA_LLM_PROTO_H_
#define SA_LLM_PROTO_H_

#include <stdint.h>

#define SA_LLM_PROTO_VERSION 1u
#define SA_LLM_PROTO_MAX_FRAME (64u << 20)   // (logits of 262144 floats: 1 MB)

enum {
  SA_LLM_MSG_HELLO = 1,
  SA_LLM_MSG_HELLO_OK = 2,
  SA_LLM_MSG_EVAL = 3,
  SA_LLM_MSG_PROGRESS = 4,
  SA_LLM_MSG_TRUNCATE = 5,
  SA_LLM_MSG_RESET = 6,
  SA_LLM_MSG_RESULT = 7,
  SA_LLM_MSG_CANCEL = 8,
};

typedef struct {
  uint32_t length;  // of the payload
  uint32_t type;
} sa_llm_frame_header_t;

#endif  // SA_LLM_PROTO_H_
