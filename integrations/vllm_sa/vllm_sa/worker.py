"""SaWorker: one scheduler step = an sa_llm_eval per prompt piece and one sa_llm_eval_batch
of the decode tokens; sampling on the host."""
import logging
import os
import time

import numpy as np
import torch

from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, LogprobsLists, ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from vllm_sa import engine
from vllm_sa.platform import KV_BLOCK
from vllm_sa.sampling import RequestSampler, apply_grammar

logger = logging.getLogger("vllm.vllm_sa")


class _Req:
    """A request on the engine: its session (a KV cache slot), prompt and output so far, sampler."""
    __slots__ = ("slot", "tokens", "sampler")

    def __init__(self, slot, tokens, sampler):
        self.slot, self.tokens, self.sampler = slot, tokens, sampler


class SaWorker(WorkerBase):
    """One scheduler step: each request's prompt (or piece of one) through
    sa_llm_eval on its own session, then the decode tokens of all the requests
    that have one in one sa_llm_eval_batch (one module call when they hold every
    slot: decodeS; docs/two_sequence_serving_design.md §6.1)."""
    engine = None
    reqs = None        # req_id -> _Req
    free = None        # the sessions no request holds
    pending = None     # [(req_id, logits or None)] between execute_model and sample_tokens

    def init_device(self):
        self.device = torch.device("cpu")
        self.rng = np.random.default_rng(self.model_config.seed)
        self.reqs = {}

    def load_model(self, *, load_dummy_weights=False):
        t0 = time.monotonic()
        man = engine.manifest()
        self.check_tokenizer(man)
        self.engine = engine.Engine(sessions=engine.n_slots(man))
        e = self.engine
        self.free = list(range(e.n_slots))
        if e.n_vocab != self.vocab_size or self.model_config.max_model_len > e.n_ctx:
            raise ValueError(f"the engine has n_vocab {e.n_vocab}, n_ctx {e.n_ctx}; the configuration "
                             f"{self.vocab_size}, {self.model_config.max_model_len}")
        logger.info("sa: %s at %s opened in %.1f s (n_vocab %d, n_ctx %d, prefill chunk %d, %d slot(s))",
                    man["model_id"], e.ep, time.monotonic() - t0, e.n_vocab, e.n_ctx, e.prefill_chunk, e.n_slots)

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
    # attention layer whose blocks hold exactly the slots' sequences of max_model_len.
    def get_kv_cache_layer_configs(self):
        spec = AttentionSpec(block_size=KV_BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
        return {"sa.virtual": FullAttentionManager.layer_config(spec)}

    def get_supported_kv_cache_layouts(self):
        return ["LBHNC"]

    def determine_available_memory(self):
        spec = self.get_kv_cache_layer_configs()["sa.virtual"].spec
        slots = engine.n_slots(engine.manifest())
        blocks = slots * -(-self.model_config.max_model_len // KV_BLOCK) + 1     # (and vLLM's null block)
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
        if self.reqs:
            return None      # (requests are using the sessions: their own steps show the device's state)
        try:
            self.engine.reset()
            self.engine.eval([0])
            self.engine.reset()
        except engine.SaError as e:
            return str(e)
        return None

    def synchronize_device(self):
        pass

    def _drop(self, req_id):
        r = self.reqs.pop(req_id, None)
        if r is not None:
            self.free.append(r.slot)    # (reset when the next request takes it)

    def execute_model(self, so):
        for req_id in so.finished_req_ids:
            self._drop(req_id)
        for req_id in so.preempted_req_ids or ():
            self._drop(req_id)          # (its KV is gone: it comes back as a new request)
        if so.total_num_scheduled_tokens == 0:
            return EMPTY_MODEL_RUNNER_OUTPUT

        computed = {}
        for new in so.scheduled_new_reqs:
            if not self.free:
                raise RuntimeError(f"sa: no free session for {new.req_id} ({len(self.reqs)} requests hold them)")
            slot = self.free.pop(0)
            # (a resumed request brings its output so far in prefill_token_ids)
            self.reqs[new.req_id] = _Req(slot, list(new.prefill_token_ids), RequestSampler(
                new.sampling_params, new.prompt_len, self.rng, self.model_config.logprobs_mode))
            computed[new.req_id] = new.num_computed_tokens
            if new.num_computed_tokens == 0:
                self.recovering([slot], lambda slot=slot: self.engine.reset(slot))
        cached = so.scheduled_cached_reqs
        computed.update(zip(cached.req_ids, cached.num_computed_tokens))

        order, pieces, decodes = [], [], []
        for req_id, n in so.num_scheduled_tokens.items():
            r = self.reqs.get(req_id)
            c = computed.get(req_id)
            if r is None or c != self.engine.past(r.slot) or c + n > len(r.tokens):
                raise RuntimeError(f"sa: the scheduler wants {n} tokens of {req_id} at {c}; its session holds "
                                   f"{None if r is None else self.engine.past(r.slot)} of "
                                   f"{None if r is None else len(r.tokens)}")
            end = c + n
            last = end == len(r.tokens)     # (else: a prompt sent in pieces, no token yet)
            order.append(req_id)
            (decodes if n == 1 and last else pieces).append((req_id, r, end, last))
        out = {}
        for req_id, r, end, last in pieces:
            out[req_id] = self.recovering([r.slot], lambda r=r, end=end, last=last: self.engine.eval(
                r.tokens[self.engine.past(r.slot):end], last, r.slot))
        if len(decodes) == 1:
            req_id, r, end, _ = decodes[0]
            out[req_id] = self.recovering([r.slot], lambda: self.engine.eval(
                r.tokens[self.engine.past(r.slot):end], True, r.slot))
        elif decodes:
            def one_each():     # (after a reset: each request's history again, one eval each)
                return [self.engine.eval(r.tokens[self.engine.past(r.slot):end], True, r.slot)
                        for _, r, end, _ in decodes]
            rows = self.recovering([r.slot for _, r, _, _ in decodes],
                                   lambda: self.engine.eval_batch([r.slot for _, r, _, _ in decodes],
                                                                  [r.tokens[end - 1] for _, r, end, _ in decodes]),
                                   again=one_each)
            out.update((d[0], row) for d, row in zip(decodes, rows))
        self.pending = [(req_id, out[req_id]) for req_id in order]
        return None

    def recovering(self, slots, step, again=None):
        """Runs `step`; after a failed command or a lost connection resets the sessions
        `slots` and runs it (or `again`) once more. An eval then starts from n_past 0,
        so it computes the request's whole history again: the same logits (prefill
        and decode write the same KV). A request on another session finds out at its
        own next step. A second failure, or a lost local device, ends the engine."""
        try:
            return step()
        except engine.SaError as e:
            retry = ("DEVICE_ERROR", "DISCONNECTED", "DEVICE_LOST") if self.engine.remote else ("DEVICE_ERROR",)
            if e.status not in retry:
                raise
            logger.warning("sa: %s; resetting and computing the request(s) again", e)
        deadline = time.monotonic() + float(os.environ.get("SA_RECONNECT_S", 300))
        for slot in slots:
            while True:
                try:
                    self.engine.reset(slot)
                    break
                except engine.SaError as e:
                    if not self.engine.remote or e.status not in ("DISCONNECTED", "BUSY") or time.monotonic() > deadline:
                        raise
                    time.sleep(1)
        return (again or step)()

    def sample_tokens(self, grammar_output):
        if self.pending is None:
            return EMPTY_MODEL_RUNNER_OUTPUT
        pending, self.pending = self.pending, None
        req_ids, sampled, lps = [], [], []
        for req_id, logits in pending:
            req_ids.append(req_id)
            r = self.reqs[req_id]
            if logits is None:
                sampled.append([])
                lps.append(None)
                continue
            if grammar_output is not None and req_id in grammar_output.structured_output_request_ids:
                row = grammar_output.structured_output_request_ids.index(req_id)
                apply_grammar(logits, grammar_output.grammar_bitmask[row])
            token, lp = r.sampler.sample(logits, r.tokens)
            r.tokens.append(token)
            sampled.append([token])
            lps.append(lp)
        return ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled, logprobs=_pack_logprobs(lps))

    def shutdown(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None


def _pack_logprobs(lps):
    """One row per request (the scheduler takes row i for request i): the requests'
    LogprobsLists of one row each, padded to the widest; None when none has any."""
    if all(x is None for x in lps):
        return None
    if len(lps) == 1:
        return lps[0]
    w = max(x.logprobs.shape[1] for x in lps if x is not None)
    ids = np.zeros((len(lps), w), np.int64)
    vals = np.full((len(lps), w), -np.inf, np.float32)
    ranks = np.zeros(len(lps), np.int64)
    for i, x in enumerate(lps):
        if x is not None:
            k = x.logprobs.shape[1]
            ids[i, :k], vals[i, :k], ranks[i] = x.logprob_token_ids[0], x.logprobs[0], x.sampled_token_ranks[0]
    return LogprobsLists(ids, vals, ranks, None)
