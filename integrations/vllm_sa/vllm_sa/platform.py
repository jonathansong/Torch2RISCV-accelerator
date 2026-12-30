"""SaPlatform: the configuration vLLM must run with on one sa engine."""
import logging

from vllm.platforms.cpu import CpuPlatform

from vllm_sa import engine

logger = logging.getLogger("vllm.vllm_sa")

KV_BLOCK = 16   # tokens per (virtual) KV block


def unsupported(params):
    """Why these sampling parameters cannot be served, or None."""
    checks = (
        (params.prompt_logprobs is not None or params.prompt_logprob_token_ids is not None,
         "prompt_logprobs (the engine returns the logits of the last token only)"),
        (params.thinking_token_budget is not None, "thinking_token_budget"),
        (params.trace_decode_token_ids is not None, "trace_decode_token_ids"),
        (bool(params.watermarking), "watermarking"),
    )
    return next((what for bad, what in checks if bad), None)


class SaPlatform(CpuPlatform):
    """The host side is a CPU platform: no device tensors, no attention backend, no
    kernels. The model runs behind vllm_sa.worker.SaWorker."""

    @classmethod
    def import_kernels(cls):
        pass

    @classmethod
    def update_block_size_for_backend(cls, vllm_config):
        pass

    @classmethod
    def check_max_model_len(cls, max_model_len):
        # (only asked when the user gave no --max-model-len)
        return min(max_model_len, engine.manifest()["n_ctx"])

    @classmethod
    def check_and_update_config(cls, vllm_config):
        # (called for every VllmConfig built, also without a model: idempotent)
        from vllm.config import CompilationMode

        model, sched, cache, par = (vllm_config.model_config, vllm_config.scheduler_config, vllm_config.cache_config,
                                    vllm_config.parallel_config)
        for bad, what in (
                (par.world_size > 1 or par.data_parallel_size > 1, "tensor, pipeline or data parallelism"),
                (vllm_config.speculative_config is not None, "speculative decoding"),
                (vllm_config.lora_config is not None, "LoRA"),
                (vllm_config.kv_transfer_config is not None, "KV transfer")):
            if bad:
                raise ValueError(f"the sa platform does not support {what}")
        if model is not None:
            man = engine.manifest()
            if model.runner_type != "generate":
                raise ValueError(f"the sa platform serves generation only, not --runner {model.runner_type}")
            if model.max_model_len > man["n_ctx"]:
                raise ValueError(f"--max-model-len {model.max_model_len} is beyond the compiled context "
                                 f"{man['n_ctx']} of {man['model_id']}")
            if model.get_vocab_size() != man["n_vocab"]:
                raise ValueError(f"{model.model} has a vocabulary of {model.get_vocab_size()}, the bundle "
                                 f"{man['model_id']} {man['n_vocab']}: not the same model")
            model.enforce_eager = True

        # (as many sequences at once as the bundle has KV cache slots; more wait)
        slots = engine.n_slots(engine.manifest())
        if sched.max_num_seqs > slots:
            logger.info("sa: %d sequence(s) at a time, the bundle's KV cache slots (max_num_seqs %d -> %d); "
                        "other requests wait", slots, sched.max_num_seqs, slots)
            sched.max_num_seqs = slots
        sched.async_scheduling = False
        cache.enable_prefix_caching = False
        cache.block_size = KV_BLOCK
        vllm_config.compilation_config.mode = CompilationMode.NONE
        vllm_config.compilation_config.cudagraph_capture_sizes = []
        par.distributed_executor_backend = "uni"
        if par.worker_cls == "auto":
            par.worker_cls = "vllm_sa.worker.SaWorker"

    @classmethod
    def validate_request(cls, processed_inputs, params):
        from vllm.exceptions import VLLMValidationError     # (a ValueError would be HTTP 500)
        from vllm.sampling_params import SamplingParams

        if not isinstance(params, SamplingParams):
            raise VLLMValidationError("the sa platform serves generation only")
        if processed_inputs.get("type") not in (None, "token"):
            raise VLLMValidationError(f"the sa platform takes token prompts only, not {processed_inputs.get('type')!r} inputs")
        what = unsupported(params)
        if what:
            raise VLLMValidationError(f"the sa platform does not support {what}")
        n_vocab = engine.manifest()["n_vocab"]
        for name in ("logit_bias", "allowed_token_ids", "logprob_token_ids"):
            if any(not 0 <= int(t) < n_vocab for t in getattr(params, name) or ()):
                raise VLLMValidationError(f"{name}: a token id outside the vocabulary of {n_vocab}")
