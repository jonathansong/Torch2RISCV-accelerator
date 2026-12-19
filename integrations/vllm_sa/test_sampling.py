"""vllm_sa.sampling without a device: each step against its definition.
    build/vllm-venv/bin/python -m pytest -q integrations/vllm_sa/test_sampling.py"""
import numpy as np
import pytest
import torch

from vllm import SamplingParams
from vllm_sa.sampling import RequestSampler, apply_grammar

V = 1000
LOGITS = np.random.default_rng(0).normal(0, 3, V).astype(np.float32)
ORDER = np.argsort(-LOGITS)


def sampler(prompt_len=3, mode="raw_logprobs", **kw):
    return RequestSampler(SamplingParams(**kw), prompt_len, np.random.default_rng(0), mode)


def support(tokens=(1, 2, 3), logits=LOGITS, **kw):
    return set(np.flatnonzero(np.isfinite(sampler(**kw)._process(logits, list(tokens)))))


def test_greedy_leaves_logits_alone():
    before = LOGITS.copy()
    token, lp = sampler(temperature=0).sample(LOGITS, [1, 2, 3])
    assert token == ORDER[0] and lp is None and (LOGITS == before).all()


def test_top_k_top_p_min_p():
    assert support(top_k=7) == set(ORDER[:7])
    assert support(top_k=-1) == support(top_k=V + 5) == set(range(V))
    p = torch.from_numpy(LOGITS / 0.7).double().softmax(0).numpy()[ORDER]
    want = int(np.searchsorted(np.cumsum(p), 0.8) + 1)       # the smallest set reaching 0.8
    assert support(top_p=0.8, temperature=0.7) == set(ORDER[:want])
    assert support(top_p=1e-6) == {ORDER[0]}
    q = torch.from_numpy(LOGITS).double().softmax(0).numpy()
    assert support(min_p=0.1) == set(np.flatnonzero(q >= 0.1 * q.max()))
    k3 = p[:3] / p[:3].sum()      # top-p over what top-k left
    assert support(top_k=3, top_p=float(k3[0]) - 0.01, temperature=0.7) == {ORDER[0]}


def test_penalties():
    tokens = [5, 6, 7, 8, 8, 9]   # prompt 5 6 7, output 8 8 9
    x = sampler(temperature=0, repetition_penalty=1.5, frequency_penalty=0.5, presence_penalty=0.25)._process(LOGITS, tokens)
    want = LOGITS.astype(np.float64)
    for t in (5, 6, 7, 8, 9):
        want[t] = want[t] / 1.5 if want[t] > 0 else want[t] * 1.5
    want[8] -= 2 * 0.5 + 0.25
    want[9] -= 0.5 + 0.25
    np.testing.assert_allclose(x, want, rtol=1e-5)


def test_bias_allowed_min_tokens_bad_words():
    assert sampler(temperature=0, logit_bias={17: 100.0}).sample(LOGITS, [1, 2, 3])[0] == 17
    assert support(allowed_token_ids=[4, 11]) == {4, 11}
    stop = int(ORDER[0])
    s = sampler(temperature=0, stop_token_ids=[stop], min_tokens=2)
    assert s.sample(LOGITS, [1, 2, 3, 4])[0] == ORDER[1]        # one output so far
    assert s.sample(LOGITS, [1, 2, 3, 4, 5])[0] == stop
    s = sampler(temperature=0)
    s.p._bad_words_token_ids = [[4, int(ORDER[0])], [int(ORDER[1])]]
    assert s.sample(LOGITS, [1, 2, 3, 4])[0] == ORDER[2]
    assert s.sample(LOGITS, [1, 2, 4, 3])[0] == ORDER[0]        # the prefix is not at the end


def test_grammar_mask():
    allowed = [3, 31, 32, 999]
    words = np.zeros((V + 31) // 32, np.uint32)
    for t in allowed:
        words[t // 32] |= np.uint32(1) << np.uint32(t % 32)
    x = LOGITS.copy()
    apply_grammar(x, words.view(np.int32))
    assert list(np.flatnonzero(np.isfinite(x))) == allowed
    x = LOGITS.copy()
    apply_grammar(x, words[:1].view(np.int32))                 # a mask shorter than the logits
    assert list(np.flatnonzero(np.isfinite(x))) == [3, 31]


def test_seed_and_distribution():
    few = LOGITS.copy()
    few[ORDER[4:]] = -np.inf
    a, b = sampler(seed=5), sampler(seed=5)
    histories = [[1, 2, 3] + [0] * i for i in range(4000)]
    got = [a.sample(few, h)[0] for h in histories]
    assert got == [b.sample(few, h)[0] for h in histories]
    assert got != [sampler(seed=6).sample(few, h)[0] for h in histories]
    p = torch.from_numpy(few).double().softmax(0).numpy()
    freq = np.bincount(got, minlength=V) / len(got)
    assert np.abs(freq - p).max() < 5 * 0.5 / np.sqrt(len(got))     # 5 sigma


@pytest.mark.parametrize("mode", ["raw_logprobs", "raw_logits", "processed_logprobs"])
def test_logprobs(mode):
    tok, lp = sampler(mode=mode, temperature=0.5, top_k=5, seed=1, logprobs=3).sample(LOGITS, [1, 2, 3])
    x = torch.from_numpy(LOGITS).double()
    if mode == "processed_logprobs":
        x = x / 0.5
        x[ORDER[5:]] = -torch.inf
    want = x.numpy() if mode == "raw_logits" else x.log_softmax(0).numpy()
    ids = lp.logprob_token_ids[0]
    assert ids[0] == tok and list(ids[1:]) == list(ORDER[:3])
    np.testing.assert_allclose(lp.logprobs[0], want[ids], rtol=1e-5, atol=1e-5)
    assert lp.sampled_token_ranks[0] == list(ORDER).index(tok) + 1
    _, lp = sampler(temperature=0, logprob_token_ids=[9, 4]).sample(LOGITS, [1, 2, 3])
    assert list(lp.logprob_token_ids[0]) == [ORDER[0], 9, 4]
