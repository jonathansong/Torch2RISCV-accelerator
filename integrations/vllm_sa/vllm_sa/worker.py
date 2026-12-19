"""SaWorker: one scheduler step = one sa_llm_eval; sampling on the host."""
import logging
import os
import time

import numpy as np
import torch

from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from vllm_sa import engine
from vllm_sa.platform import KV_BLOCK
from vllm_sa.sampling import RequestSampler, apply_grammar

logger = logging.getLogger("vllm.vllm_sa")


class SaWorker(WorkerBase):
    engine = None
    req_id = None      # the request whose tokens the session holds
    tokens = ()        # its prompt and output
    sampler = None
    pending = None     # (logits or None) between execute_model and sample_tokens

    def init_device(self):
        self.device = torch.device("cpu")
        self.rng = np.random.default_rng(self.model_config.seed)

    def load_model(self, *, load_dummy_weights=False):
        t0 = time.monotonic()
        man = engine.manifest()
        self.check_tokenizer(man)
        self.engine = engine.Engine()
        e = self.engine
        if e.n_vocab != self.vocab_size or self.model_config.max_model_len > e.n_ctx:
            raise ValueError(f"the engine has n_vocab {e.n_vocab}, n_ctx {e.n_ctx}; the configuration "
                             f"{self.vocab_size}, {self.model_config.max_model_len}")
        logger.info("sa: %s at %s opened in %.1f s (n_vocab %d, n_ctx %d, prefill chunk %d)", man["model_id"], e.ep,
                    time.monotonic() - t0, e.n_vocab, e.n_ctx, e.prefill_chunk)

    def check_tokenizer(self, man):
        """The tokenizer of --model encodes the manifest's probes as the bundle's does."""
        if self.model_config.skip_tokenizer_init:
            return
        from vllm.tokenizers import cached_tokenizer_from_config

        tok = cached_tokenizer_from_config(self.model_config)
        for probe in man.get("tokenizer_probes", []):
            ids = list(tok.encode(probe["text"], add_special_tokens=False))
            if ids != probe["ids"]:
                raise ValueError(f"the tokenizer of {self.model_config.tokenizer} is not the bundle's "
                                 f"({man['model_id']}): {probe['text']!r} gives {ids}, expected {probe['ids']}")

    def get_supported_tasks(self):
        return ("generate",)

    # The KV cache: the real one is in the compiled module. vLLM gets one virtual
    # attention layer whose blocks hold exactly one sequence of max_model_len.
    def get_kv_cache_layer_configs(self):
        spec = AttentionSpec(block_size=KV_BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
        return {"sa.virtual": FullAttentionManager.layer_config(spec)}

    def get_supported_kv_cache_layouts(self):
        return ["LBHNC"]

    def determine_available_memory(self):
        spec = self.get_kv_cache_layer_configs()["sa.virtual"].spec
        blocks = -(-self.model_config.max_model_len // KV_BLOCK) + 1     # (and vLLM's null block)
        return blocks * spec.page_size_bytes

    def initialize_from_config(self, kv_cache_config):
        pass

    def update_max_model_len(self, max_model_len):
        self.model_config.max_model_len = max_model_len

    def compile_or_warm_up_model(self):
        error = self.probe_forward()
        if error:
            raise RuntimeError(f"sa: the first eval failed: {error}")
        return CompilationTimes(language_model=0.0, encoder=0.0)

    def probe_forward(self):
        if self.req_id is not None:
            return None      # (a request is using the session: its own steps show the device's state)
        try:
            self.engine.reset()
            self.engine.eval([0])
            self.engine.reset()
        except engine.SaError as e:
            return str(e)
        return None

    def synchronize_device(self):
        pass

    def execute_model(self, so):
        if self.req_id in so.finished_req_ids:
            self.req_id, self.tokens, self.sampler = None, (), None
        if so.total_num_scheduled_tokens == 0:
            return EMPTY_MODEL_RUNNER_OUTPUT

        (req_id, n), = so.num_scheduled_tokens.items()     # (max_num_seqs is 1)
        if so.scheduled_new_reqs:
            new, = so.scheduled_new_reqs
            # (a resumed request brings its output so far in prefill_token_ids)
            self.req_id, self.tokens = new.req_id, list(new.prefill_token_ids)
            self.sampler = RequestSampler(new.sampling_params, new.prompt_len, self.rng, self.model_config.logprobs_mode)
            computed = new.num_computed_tokens
            if computed == 0:
                self.recovering(self.engine.reset)
        else:
            computed, = so.scheduled_cached_reqs.num_computed_tokens
        if req_id != self.req_id or computed != self.engine.n_past or computed + n > len(self.tokens):
            raise RuntimeError(f"sa: the scheduler wants {n} tokens of {req_id} at {computed}; the session holds "
                               f"{self.engine.n_past} of {self.req_id}'s {len(self.tokens)}")
        end = computed + n
        last = end == len(self.tokens)     # (else: a prompt sent in pieces, no token yet)
        self.pending = (self.recovering(lambda: self.engine.eval(self.tokens[self.engine.n_past:end], last)),)
        return None

    def recovering(self, step):
        """Runs `step`; after a failed command or a lost connection resets the session
        and runs it once more. An eval then starts from n_past 0, so it computes the
        request's whole history again: the same logits (prefill and decode write the
        same KV). A second failure, or a lost local device, ends the engine."""
        try:
            return step()
        except engine.SaError as e:
            retry = ("DEVICE_ERROR", "DISCONNECTED", "DEVICE_LOST") if self.engine.remote else ("DEVICE_ERROR",)
            if e.status not in retry:
                raise
            logger.warning("sa: %s; resetting and computing the request again", e)
        deadline = time.monotonic() + float(os.environ.get("SA_RECONNECT_S", 300))
        while True:
            try:
                self.engine.reset()
                break
            except engine.SaError as e:
                if not self.engine.remote or e.status not in ("DISCONNECTED", "BUSY") or time.monotonic() > deadline:
                    raise
                time.sleep(1)
        return step()

    def sample_tokens(self, grammar_output):
        if self.pending is None:
            return EMPTY_MODEL_RUNNER_OUTPUT
        (logits,), self.pending = self.pending, None
        if logits is None:
            return ModelRunnerOutput(req_ids=[self.req_id], sampled_token_ids=[[]])
        if grammar_output is not None and self.req_id in grammar_output.structured_output_request_ids:
            row = grammar_output.structured_output_request_ids.index(self.req_id)
            apply_grammar(logits, grammar_output.grammar_bitmask[row])
        token, logprobs = self.sampler.sample(logits, self.tokens)
        self.tokens.append(token)
        return ModelRunnerOutput(req_ids=[self.req_id], sampled_token_ids=[[token]], logprobs=logprobs)

    def shutdown(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None
