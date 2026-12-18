// S0 experiment (integrations/llama_vllm_framework_integration.md §13 item 1):
// what llama.cpp makes of a vocabulary-only GGUF (convert_hf_to_gguf.py --vocab-only).
//
//   vocab_probe <vocab.gguf> <probes>
//
// <probes>: texts separated by NUL bytes (check_vocab.py writes them from a
// bundle's manifest.json). Prints, one per line:
//   vocab n_tokens=<n> bos=<id> eos=<id> eot=<id> add_bos=<0|1> template=<0|1>
//   eog <id> <id> ...                      (every id llama_vocab_is_eog accepts)
//   probe <i> <id> <id> ...                (llama_tokenize, add_special = false, parse_special = false)
//   context vocab_only=<1|0> <ok|failed>   (llama_init_from_model on the model loaded each way)
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "llama.h"

static void quiet(ggml_log_level level, const char* text, void*) {
  if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static void try_context(const char* path, bool vocab_only) {
  llama_model_params mp = llama_model_default_params();
  mp.vocab_only = vocab_only;
  llama_model* model = llama_model_load_from_file(path, mp);
  if (!model) {
    printf("context vocab_only=%d failed (model not loaded)\n", vocab_only);
    return;
  }
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = 512;
  llama_context* ctx = llama_init_from_model(model, cp);
  printf("context vocab_only=%d %s\n", vocab_only, ctx ? "ok" : "failed (llama_init_from_model)");
  if (ctx) {
    printf("context memory=%s n_ctx=%u\n", llama_get_memory(ctx) ? "yes" : "none", llama_n_ctx(ctx));
    llama_free(ctx);
  }
  llama_model_free(model);
}

int main(int argc, char** argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s <vocab.gguf> <probes>\n", argv[0]);
    return 2;
  }
  llama_log_set(quiet, nullptr);
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.vocab_only = true;
  llama_model* model = llama_model_load_from_file(argv[1], mp);
  if (!model) {
    fprintf(stderr, "cannot load %s\n", argv[1]);
    return 1;
  }
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int n = llama_vocab_n_tokens(vocab);
  printf("vocab n_tokens=%d bos=%d eos=%d eot=%d add_bos=%d template=%d\n", n, llama_vocab_bos(vocab),
         llama_vocab_eos(vocab), llama_vocab_eot(vocab), llama_vocab_get_add_bos(vocab),
         llama_model_chat_template(model, nullptr) != nullptr);
  printf("eog");
  for (int i = 0; i < n; ++i)
    if (llama_vocab_is_eog(vocab, i)) printf(" %d", i);
  printf("\n");

  std::ifstream in(argv[2], std::ios::binary);
  std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  size_t start = 0;
  for (int i = 0; start < all.size(); ++i) {
    size_t end = all.find('\0', start);
    if (end == std::string::npos) end = all.size();
    std::string text = all.substr(start, end - start);
    start = end + 1;
    std::vector<llama_token> ids(text.size() + 16);
    int k = llama_tokenize(vocab, text.data(), (int32_t)text.size(), ids.data(), (int32_t)ids.size(), false, false);
    printf("probe %d", i);
    for (int j = 0; j < k; ++j) printf(" %d", ids[j]);
    printf("%s\n", k < 0 ? " ERROR" : "");
  }
  llama_model_free(model);

  try_context(argv[1], true);
  try_context(argv[1], false);
  llama_backend_free();
  return 0;
}
