"""Sampling from the engine's full logits, one request at a time.

vLLM's own samplers need its compiled kernels (Triton or vllm._C), which this
plugin's pure-Python install does not have; this follows their order
(vllm/v1/worker/cpu/sampler.py): grammar mask, allowed ids / logit bias /
min_tokens, penalties, bad words, temperature, min-p, top-k, top-p, Gumbel-max.
The noise depends on (seed, position) only, so a request with a seed repeats;
it is not vLLM's noise (the same seed gives other tokens than on a GPU).
"""
import numpy as np
import torch

from vllm.v1.outputs import LogprobsLists
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_sa.engine import log_softmax


def apply_grammar(logits, bitmask):
    """bitmask: int32 words, bit i of word w = token 32 w + i allowed. In place."""
    bits = np.unpackbits(np.ascontiguousarray(bitmask).view(np.uint8), bitorder="little")[:len(logits)].astype(bool)
    logits[:len(bits)][~bits] = -np.inf
    logits[len(bits):] = -np.inf


class RequestSampler:
    def __init__(self, params, prompt_len, rng, logprobs_mode="raw_logprobs"):
        self.p, self.prompt_len, self.mode = params, prompt_len, logprobs_mode
        seed = params.seed if params.seed is not None else int(rng.integers(0, 2**63))
        self.seed = seed & (2**64 - 1)

    def _process(self, logits, tokens):
        """The logits the token is drawn from (a new array)."""
        p = self.p
        x = logits.copy()
        out = tokens[self.prompt_len:]
        if p.allowed_token_ids:
            keep = [t for t in p.allowed_token_ids if 0 <= t < len(x)]
            kept = x[keep]
            x[:] = -np.inf
            x[keep] = kept
        for t, bias in (p.logit_bias or {}).items():
            x[int(t)] += bias
        stops = [t for t in p.all_stop_token_ids if 0 <= t < len(x)]
        if stops and len(out) < p.min_tokens:
            masked = x.copy()
            masked[stops] = -np.inf
            # (a grammar that allows only end tokens wins over min_tokens)
            if p.structured_outputs is None or np.isfinite(masked.max()):
                x = masked
        if p.repetition_penalty != 1.0:
            seen = np.unique(np.asarray(tokens, np.int64))
            seen = seen[(seen >= 0) & (seen < len(x))]
            v = x[seen]
            x[seen] = np.where(v > 0, v / p.repetition_penalty, v * p.repetition_penalty)
        if out and (p.frequency_penalty or p.presence_penalty):
            ids, n = np.unique(np.asarray(out, np.int64), return_counts=True)
            x[ids] -= (p.frequency_penalty * n + p.presence_penalty).astype(np.float32)
        for word in p.bad_words_token_ids or ():
            prefix = list(word[:-1])
            if not prefix or out[-len(prefix):] == prefix:
                x[word[-1]] = -np.inf
        if p.temperature == 0.0:
            return x
        if p.temperature != 1.0:
            x /= p.temperature
        if p.min_p > 0.0:
            x[x < x.max() + np.log(p.min_p)] = -np.inf
        k = p.top_k if 0 < p.top_k < len(x) else None
        if k is not None or p.top_p < 1.0:
            apply_top_k_top_p_pytorch(
                torch.from_numpy(x).unsqueeze(0), torch.tensor([k], dtype=torch.int32) if k is not None else None,
                torch.tensor([p.top_p], dtype=torch.float32) if p.top_p < 1.0 else None, allow_cpu_sync=True)
        return x

    def sample(self, logits, tokens):
        """The next token after `tokens` (prompt and output so far)."""
        x = self._process(logits, tokens)
        if not np.isfinite(x.max()):
            raise RuntimeError("no token left to sample (or the logits are not finite)")
        if self.p.temperature == 0.0:
            token = int(x.argmax())
        else:
            g = np.random.Generator(np.random.Philox(key=[self.seed, len(tokens)]))
            token = int((x + g.gumbel(size=len(x))).argmax())
        return token, self._logprobs(x if self.mode.startswith("processed") else logits, token)

    def _logprobs(self, x, token):
        p = self.p
        if p.logprobs is None and not p.logprob_token_ids:
            return None
        if p.logprob_token_ids:
            ids = np.asarray(p.logprob_token_ids, np.int64)
        else:
            n = len(x) if p.logprobs == -1 else min(p.logprobs, len(x))
            ids = np.argpartition(-x, n - 1)[:n] if 0 < n < len(x) else np.arange(n)
            ids = ids[np.lexsort((ids, -x[ids]))]
        ids = np.concatenate(([token], ids)).astype(np.int64)
        values = (x if self.mode.endswith("logits") else log_softmax(x))[ids]
        return LogprobsLists(ids[None], values[None].astype(np.float32), np.array([int((x >= x[token]).sum())]), None)
