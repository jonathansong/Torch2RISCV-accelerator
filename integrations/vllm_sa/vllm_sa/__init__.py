"""vLLM on the sa accelerator (integrations/llama_vllm_framework_integration.md §6).

vLLM keeps the API server, the tokenizer, the scheduler and the output
processing; the model (weights, KV, prefill and decode) is a compiled bundle
behind libsa_llm. Enabled by the environment:

  SA_ENDPOINT     tcp://HOST:PORT of a sa-llm-server; unset or "local": the engine in the worker process
  SA_BUNDLE       the bundle directory (required for the local engine)
  SA_LLM_LIB      libsa_llm.so / libsa_llm_remote.so (default: this repository's host build)
  SA_RECONNECT_S  remote: how long to try to reconnect after a lost connection or device (default 300: a new
                  launch of the board's server takes up to 2 minutes for a 1 B model)
"""
import os


def register():
    """The vllm.platform_plugins entry point: the platform class, or None (not this platform)."""
    if os.environ.get("SA_BUNDLE") or os.environ.get("SA_ENDPOINT"):
        return "vllm_sa.platform.SaPlatform"
    return None
