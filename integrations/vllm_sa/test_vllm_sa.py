#!/usr/bin/env python3
"""The vLLM tests V1-V8 (integrations/llama_vllm_framework_integration.md §10.2) and
V9 (a device error, and a sa-llm-server started again, between and during requests),
V10 (a bundle of two KV cache slots: two requests at once, each as alone, their decode
tokens in one batch; docs/two_sequence_serving_design.md §6.1), V11 (two slots: one
cancelled while both decode):
`vllm serve` with the vllm-sa plugin against the engine's own greedy generation and
logits. Prompts are pseudo-random token ids. Run it with the IREE venv's python
($SA_PY: the simulator needs it); vLLM runs in its own venv.

    test_vllm_sa.py --bundle build/deploy_hfgen_smollm2c_v314 --model build/llm_cache/SmolLM2-135M-W8A8
        sa-llm-server and the simulator are started here
    --endpoint tcp://127.0.0.1:7070 --fault-cmd "ssh ... 'echo {} > /tmp/sa_remote_fault'"
        a running sa-llm-server (the board through an SSH tunnel)
    --local   V1 only, the engine inside vLLM's process (SA_BUNDLE, the simulator)
    --bench N   no tests: the time per decoded token over N tokens, the engine called directly and through vLLM
"""
import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "compiler", "tests"), HERE]
import test_llm_engine as T  # noqa: E402
from vllm_sa.engine import Engine, log_softmax, n_slots  # noqa: E402

LIBS = os.path.dirname(T.HOST_LIB)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{'  ' + detail if detail else ''}", flush=True)
    if not ok:
        fails.append(name)


class Vllm:
    """`vllm serve` on the endpoint (or with the engine in its process)."""

    def __init__(self, args, log, extra=()):
        self.port, self.log_path, self.sim = args.port, log, None
        env = dict(os.environ, VLLM_NO_USAGE_STATS="1", HF_HUB_OFFLINE="1", VLLM_PLUGINS="sa")
        env.pop("PYTHONPATH", None)
        if args.local:
            self.sim = T.Sim(args.d, args.mb)
            env.update(SA_BUNDLE=args.bundle, SA_SIM_SOCKET=self.sim.sock)
        else:
            env["SA_ENDPOINT"] = args.endpoint
        self.log = open(log, "w")
        t0 = time.time()
        self.p = subprocess.Popen([os.path.join(args.venv, "bin/vllm"), "serve", args.model, "--host", "127.0.0.1",
                                   "--port", str(self.port), "--served-model-name", "m", *extra],
                                  stdout=self.log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        while not self.alive():
            if self.p.poll() is not None or time.time() - t0 > 900:
                self.stop()
                raise RuntimeError(f"vllm serve did not start; see {log}")
            time.sleep(1)
        self.start_s = time.time() - t0

    def alive(self):
        try:
            return urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=10).status == 200
        except OSError:
            return False

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps({"model": "m", **body}).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def complete(self, prompt, n, **kw):
        body = {"prompt": prompt, "max_tokens": n, "temperature": 0, "return_token_ids": True, **kw}
        code, text = self.post("/v1/completions", body)
        if code != 200:
            raise RuntimeError(f"HTTP {code}: {text[:500]}")
        return json.loads(text)["choices"][0]

    def stream_some(self, prompt, n, events):
        """Starts a streamed completion, reads `events` events (0: only waits 1 s), drops the connection."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3600)
        c.request("POST", "/v1/completions", json.dumps({"model": "m", "prompt": prompt, "max_tokens": n, "temperature": 0,
                                                         "ignore_eos": True, "stream": True}),
                  {"Content-Type": "application/json"})
        got = 0
        if events:
            r = c.getresponse()
            while got < events:
                got += r.readline().startswith(b"data: ")
        else:
            time.sleep(1)
        c.close()
        return got

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)
                self.p.wait()
        self.log.close()
        if self.sim:
            self.sim.done(ok=False)


class Refs:
    """Greedy generation with the logits, on the engine itself."""

    def __init__(self, args):
        self.sim = None
        if args.local:
            self.sim = T.Sim(args.d, args.mb)
            os.environ["SA_SIM_SOCKET"] = self.sim.sock
            self.e = Engine("local", args.bundle, os.path.join(LIBS, "libsa_llm.so"))
        else:
            self.e = Engine(args.endpoint, None, os.path.join(LIBS, "libsa_llm_remote.so"))

    def __call__(self, prompt, n):
        self.e.reset()
        toks, logits = [], [self.e.eval(prompt)]
        while True:
            toks.append(int(logits[-1].argmax()))
            if len(toks) == n:
                return toks, logits
            logits.append(self.e.eval([toks[-1]]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--model", required=True, help="the HuggingFace directory (configuration and tokenizer)")
    ap.add_argument("--venv", default=os.path.join(ROOT, "build/vllm-venv"))
    ap.add_argument("--serve", default=os.path.join(LIBS, "sa-llm-server"))
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--fault-cmd", default=None, help="with --endpoint: arms the server's fault ({} = the kind)")
    ap.add_argument("--lost", action="store_true", help="with --fault-cmd: also a hung device (the board's server under LOOP=1)")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--d", type=int, default=int(os.environ.get("SA_D", 16)))
    ap.add_argument("--mb", type=int, default=400)
    ap.add_argument("--port", type=int, default=18100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--logs", required=True)
    args = ap.parse_args()
    args.bundle, args.model, args.board = os.path.abspath(args.bundle), os.path.abspath(args.model), False
    os.makedirs(args.logs, exist_ok=True)
    t_start = time.time()
    served = None
    if not args.endpoint and not args.local:
        served = T.Served(args, env_extra={"SA_LLM_SERVER_VERBOSE": "1"})   # (V10 counts the batches)
        args.endpoint = served.endpoint
    try:
        run(args, served)
    finally:
        if args.served_now:
            args.served_now.stop()
    print(f"test_vllm_sa: {'FAIL ' + ', '.join(fails) if fails else 'PASS'} ({time.time() - t_start:.0f} s)", flush=True)
    return 1 if fails else 0


def batches(served):
    """The batches of two sessions the server ran (its log, SA_LLM_SERVER_VERBOSE)."""
    return sum("batch of 2: OK" in ln for ln in open(served.log)) if served else 0


def bench(args, prompt):
    e = Refs(args).e
    e.reset()
    t, x = [], e.eval(prompt)
    for _ in range(args.bench):
        tok = int(x.argmax())
        t0 = time.perf_counter()
        x = e.eval([tok])
        t.append(time.perf_counter() - t0)
    e.close()
    srv = Vllm(args, os.path.join(args.logs, "vllm_bench.log"))
    try:
        for name, kw in (("greedy", {"temperature": 0}), ("top-p 0.9", {"temperature": 1.0, "top_p": 0.9, "seed": 1})):
            c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=3600)
            c.request("POST", "/v1/completions", json.dumps({"model": "m", "prompt": prompt, "max_tokens": args.bench + 1,
                                                             "ignore_eos": True, "stream": True, "return_token_ids": True, **kw}),
                      {"Content-Type": "application/json"})
            r, at = c.getresponse(), []
            while (ln := r.readline()) and b"[DONE]" not in ln:
                if ln.startswith(b"data: ") and any(ch.get("token_ids") for ch in json.loads(ln[6:])["choices"]):
                    at.append(time.perf_counter())
            c.close()
            print(f"decode per token over {len(at) - 1}: engine {1e3 * np.median(t):.1f} ms, vLLM {name} "
                  f"{1e3 * np.median(np.diff(at)):.1f} ms (medians)", flush=True)
    finally:
        srv.stop()


def run(args, served):
    args.served_now = served
    man = json.load(open(os.path.join(args.bundle, "manifest.json")))
    V, n_ctx = man["n_vocab"], man["n_ctx"]
    X = [int(t) for t in np.random.default_rng(args.seed).integers(1000, min(V, 20000), size=64)]
    print(f"{man['model_id']}: n_vocab {V}, n_ctx {n_ctx}; logs in {args.logs}", flush=True)
    P1, P2, P3 = X[:20], X[:40], X[46:55]
    if args.bench:
        return bench(args, P1)
    t0 = time.time()
    ref = Refs(args)
    r1, l1 = ref(P1, 4)
    r2 = r3 = r2l = r3l = None
    slots = 1 if os.environ.get("SA_LLM_REMOTE_PROTO") == "1" and not args.local else n_slots(man)   # (version 1: one)
    if not args.local:
        r2, r3 = ref(P2, 3)[0], ref(P3, 3)[0]
        if slots > 1:
            r2l, r3l = ref(P2, 12), ref(P3, 8)
    ref.e.close()
    print(f"references: {time.time() - t0:.0f} s", flush=True)

    srv = Vllm(args, os.path.join(args.logs, "vllm_a.log"))
    print(f"server A ready in {srv.start_s:.0f} s", flush=True)
    try:
        c = srv.complete(P1, 4, ignore_eos=True, logprobs=5)
        check("V1 greedy as the engine", c["token_ids"] == r1, f"{c['token_ids']} vs {r1}")
        if args.local:
            return
        check("V5 max_tokens", c["finish_reason"] == "length" and len(c["token_ids"]) == 4)

        want = [log_softmax(x) for x in l1]
        lp = c["logprobs"]
        err = max(abs(got - w[t]) for got, w, t in zip(lp["token_logprobs"], want, r1))
        top = max(abs(a - b) for got, w in zip(lp["top_logprobs"], want)
                  for a, b in zip(sorted(got.values())[::-1], np.sort(w)[::-1]))
        check("V7 logprobs as computed from the engine's logits", err < 1e-5 and top < 1e-5 and
              all(len(g) >= 4 for g in lp["top_logprobs"]), f"max error {err:.1e}, top-5 {top:.1e}")

        out = {}
        th = [threading.Thread(target=lambda n=n, p=p: out.update({n: srv.complete(p, 3, ignore_eos=True)["token_ids"]}))
              for n, p in (("P2", P2), ("P3", P3))]
        [t.start() for t in th]
        [t.join() for t in th]
        check("V3 two requests at once" + (", queued" if slots == 1 else ""), out == {"P2": r2, "P3": r3},
              f"{out} vs {r2}, {r3}")
        if slots > 1:
            # two at once on two slots: the second arrives while the first decodes (its prefill
            # between the first's steps), then both decode together (sa_llm_eval_batch)
            nb = batches(served)
            out = {}
            th = [threading.Thread(target=lambda: out.update(A=srv.complete(P2, 12, ignore_eos=True, logprobs=1))),
                  threading.Thread(target=lambda: (time.sleep(0.5),
                                                   out.update(B=srv.complete(P3, 8, ignore_eos=True, logprobs=1))))]
            [t.start() for t in th]
            [t.join() for t in th]
            nb = batches(served) - nb if served else None

            def err(c, ref):     # (the log-probabilities: each row its own sequence's, which the tokens
                #                  of the 2-layer test model alone may not show)
                return max(abs(g - log_softmax(x)[t]) for g, x, t in zip(c["logprobs"]["token_logprobs"], ref[1], ref[0]))
            e = max(err(out["A"], r2l), err(out["B"], r3l))
            got = {k: c["token_ids"] for k, c in out.items()}
            check("V10 two requests on two slots: each as alone, decoded together",
                  got == {"A": r2l[0], "B": r3l[0]} and e < 1e-5 and (nb is None or nb > 0),
                  f"{got} vs {r2l[0]}, {r3l[0]}; log-prob error {e:.1e}; {nb} batches of 2")

            # one of the two dropped while both decode; the other goes on, the next request right
            out = {}
            th = threading.Thread(target=lambda: out.update(A=srv.complete(P2, 12, ignore_eos=True)["token_ids"]))
            th.start()
            time.sleep(0.5)
            n = srv.stream_some(P3, 200, events=3)
            c1 = srv.complete(P1, 4, ignore_eos=True)["token_ids"]
            th.join()
            check("V11 two slots: one cancelled while both decode, the other and the next request right",
                  n == 3 and out["A"] == r2l[0] and c1 == r1, f"{out['A']} vs {r2l[0]}, {c1} vs {r1}")

        n = srv.stream_some(P1, 200, events=2)
        a = srv.complete(P3, 3, ignore_eos=True)["token_ids"]
        srv.stream_some(P2, 200, events=0)
        b = srv.complete(P1, 4, ignore_eos=True)["token_ids"]
        check("V4 cancelled while generating and in a prefill, the next request right", n == 2 and a == r3 and b == r1,
              f"{a} vs {r3}, {b} vs {r1}")

        code, text = srv.post("/v1/completions", {"prompt": P1, "max_tokens": 4, "temperature": 0, "ignore_eos": True,
                                                  "stream": True, "return_token_ids": True})
        events = [ln[6:] for ln in text.splitlines() if ln.startswith("data: ")]
        ids = [t for e in events[:-1] for ch in json.loads(e)["choices"] for t in ch.get("token_ids") or []]
        check("V5 streamed: the same tokens, one event each", code == 200 and events[-1] == "[DONE]" and ids == r1
              and len(events) >= 5, f"{ids}, {len(events)} events")

        stop = c["logprobs"]["tokens"][2]
        s = srv.complete(P1, 4, ignore_eos=True, stop=[stop])
        cut = c["text"].find(stop)
        check("V5 stop string", s["finish_reason"] == "stop" and s["text"] == c["text"][:cut] and cut >= 0,
              f"stop {stop!r}: {s['text']!r} of {c['text']!r}")
        eos = man["eos_token_ids"][0]
        s = srv.complete(P3, 4, logit_bias={str(eos): 100})
        check("V5 EOS ends the request (and logit_bias)", s["finish_reason"] == "stop" and s["token_ids"] == [eos],
              f"{s['token_ids']}, {s['finish_reason']}")

        kw = dict(temperature=1.5, top_p=0.95, top_k=200, ignore_eos=True)
        s = [srv.complete(P3, 4, seed=k, **kw)["token_ids"] for k in (11, 11, 12)]
        check("V6 a fixed seed repeats", s[0] == s[1] and s[0] != s[2], f"{s}")

        schema = {"type": "object", "properties": {"a": {"enum": ["x", "yes"]}}, "required": ["a"],
                  "additionalProperties": False}
        s = srv.complete(P3, 24, response_format={"type": "json_schema", "json_schema": {"name": "s", "schema": schema}})
        try:
            ok = json.loads(s["text"])["a"] in ("x", "yes")
        except ValueError:     # (cut by max_tokens inside white space: valid so far)
            ok = s["finish_reason"] == "length" and s["text"].lstrip().startswith("{")
        check("structured output: JSON schema", ok, repr(s["text"]))

        bad = [("prompt_logprobs", {"prompt": P3, "prompt_logprobs": 1}),
               ("a prompt beyond the context", {"prompt": (X * (n_ctx // 64 + 1))[:n_ctx + 1]}),
               ("a token outside the vocabulary", {"prompt": P3, "logit_bias": {str(V): 1.0}})]
        codes = [(w, srv.post("/v1/completions", {"max_tokens": 1, **b})) for w, b in bad]
        after = srv.complete(P3, 3, ignore_eos=True)["token_ids"]
        check("V8 unsupported requests refused, the server goes on", all(400 <= r[0] < 500 for _, r in codes)
              and "sa platform" in codes[0][1][1] and after == r3, "; ".join(f"{w}: HTTP {r[0]} {r[1][:90]}" for w, r in codes))

        if json.load(open(os.path.join(args.model, "tokenizer_config.json"))).get("chat_template"):
            code, text = srv.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "What is the capital of France?"}],
                                                           "max_tokens": 8, "temperature": 0})
            check("chat completion", code == 200, repr(json.loads(text)["choices"][0]["message"]["content"])
                  if code == 200 else f"HTTP {code}: {text[:300]}")

        if args.fault_cmd:
            subprocess.run(args.fault_cmd.replace("{}", "error"), shell=True, check=True)
        elif served:
            served.arm_fault("error")
        if args.fault_cmd or served:
            s = srv.complete(P1, 4, ignore_eos=True)["token_ids"]
            seen = "DEVICE_ERROR" in open(args.logs + "/vllm_a.log").read()
            check("V9 a device error in a request: computed again, right", s == r1 and seen, f"{s} vs {r1}, reported {seen}")
        if args.lost:
            subprocess.run(args.fault_cmd.replace("{}", "hang"), shell=True, check=True)
            t0 = time.time()
            s = srv.complete(P1, 4, ignore_eos=True)["token_ids"]
            seen = "DEVICE_LOST" in open(args.logs + "/vllm_a.log").read()
            check("V9 the device lost, launched again: reconnected, right", s == r1 and seen,
                  f"{s} vs {r1}, reported {seen}, {time.time() - t0:.0f} s")
        if served:
            served.stop()
            args.served_now = T.Served(args, port=served.port, env_extra={"SA_LLM_SERVER_VERBOSE": "1"})
            s = srv.complete(P1, 4, ignore_eos=True)["token_ids"]
            seen = "DISCONNECTED" in open(args.logs + "/vllm_a.log").read()
            check("V9 sa-llm-server started again: reconnected, right", s == r1 and seen, f"{s} vs {r1}, reported {seen}")
        check("the server is still up", srv.alive())
    finally:
        srv.stop()

    # server B: 24 tokens per step, not a multiple of the prefill chunk
    srv = Vllm(args, os.path.join(args.logs, "vllm_b.log"), ["--max-num-batched-tokens", "24"])
    try:
        s = srv.complete(P2, 3, ignore_eos=True)["token_ids"]
        check("V2 a prompt of 40 in steps of 24: the same", s == r2, f"{s} vs {r2}")
    finally:
        srv.stop()


if __name__ == "__main__":
    sys.exit(main())
