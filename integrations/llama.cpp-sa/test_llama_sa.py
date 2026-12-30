#!/usr/bin/env python3
"""The llama.cpp tests L1-L8, L9 (a device error in a request: SA_FAULT_FILE) and, on a
bundle of two KV cache slots, L10 (-np 2: two requests at once, each as alone, their decode
tokens in one engine call; docs/two_sequence_serving_design.md §6.2)
(integrations/llama_vllm_framework_integration.md §10.2): llama-server built with LLAMA_SA_ENGINE=ON on a bundle, against the
greedy generation of sa-llm-run (prefill + decode, which the E group shows equal
to the engine's). Prompts are pseudo-random token ids (no tokenizer needed);
the server gets them as token arrays, so no BOS is added.
    test_llama_sa.py --bundle build/deploy_hfgen_smollm2c_v314 --gguf build/gguf_vocab/SmolLM2-135M-W8A8.gguf
        (the simulator, one per server or reference run, started here)
    board: under board_launcher.py, with --board --server .../llama-server --run <bundle>/sa-llm-run
The references run first: on the board the server holds the device.
Remote (S3): llama-server --sa-endpoint against sa-llm-server, started here (--serve, with the
simulator) or already running (--endpoint, e.g. the board through an SSH tunnel; --fault-cmd arms
its fault file); the references are then the remote engine's greedy generation (--remote-lib).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
for d in (os.path.join(ROOT, "compiler", "tests"), HERE):   # test_llm_engine.py (next to it on the board)
    if os.path.exists(os.path.join(d, "test_llm_engine.py")):
        sys.path.insert(0, d)
        break
import test_llm_engine as T  # noqa: E402

HOST_SERVER = os.path.join(ROOT, "build/llama.cpp-sa-host/bin/llama-server")

fails = []
EOS = set()   # the bundle's end tokens (manifest.json)


def same(got, ref):
    """The server's tokens are the reference's; it may stop early at an end token
    (the reference generates on past it)."""
    return got == ref[:len(got)] and (len(got) == len(ref) or (len(got) > 0 and got[-1] in EOS))


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{'  ' + detail if detail else ''}", flush=True)
    if not ok:
        fails.append(name)


class Server:
    """llama-server on the bundle (and its simulator unless on the board)."""

    def __init__(self, args, extra, log):
        self.args, self.log_path = args, log
        env = dict(os.environ)
        self.fault = os.path.join(os.path.dirname(log), "sa_fault")    # SA_FAULT_FILE: armed by fault()
        env["SA_FAULT_FILE"] = self.fault
        self.sim = None
        if not args.board and not args.ep:
            self.sim = T.Sim(args.d, args.mb)
            env["SA_SIM_SOCKET"] = self.sim.sock
        where = ["--sa-endpoint", args.ep] if args.ep else ["--sa-bundle", args.bundle]
        np_ = [] if "-np" in extra else ["-np", "1"]
        cmd = [args.server, "-m", args.gguf, *where, *np_, "--no-context-shift",
               "--fit", "off", "--port", str(args.port), "--host", "127.0.0.1", *extra]
        self.log = open(log, "w")
        t0 = time.time()
        self.p = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        while True:
            try:
                if json.loads(urllib.request.urlopen(self.url("/health"), timeout=5).read()).get("status") == "ok":
                    break
            except (urllib.error.URLError, ConnectionError, OSError, ValueError):
                pass
            if self.p.poll() is not None:
                raise RuntimeError(f"llama-server exited ({self.p.returncode}); see {log}")
            if time.time() - t0 > args.start_timeout:
                raise RuntimeError(f"llama-server not ready after {args.start_timeout} s; see {log}")
            time.sleep(1)
        self.start_s = time.time() - t0

    def url(self, path):
        return f"http://127.0.0.1:{self.args.port}{path}"

    def post(self, path, body, timeout=3600):
        req = urllib.request.Request(self.url(path), json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def complete(self, prompt, n, **kw):
        body = {"prompt": prompt, "n_predict": n, "temperature": 0, "return_tokens": True, "cache_prompt": True}
        body.update(kw)
        code, text = self.post("/completion", body)
        if code != 200:
            raise RuntimeError(f"/completion: HTTP {code}: {text[:500]}")
        return json.loads(text)

    def arm_fault(self, kind):
        if self.args.fault_cmd:
            subprocess.run(self.args.fault_cmd.replace("{}", kind), shell=True, check=True)
            return
        target = self.args.served.fault if self.args.served else self.fault
        with open(target, "w") as f:
            f.write(kind + "\n")

    def fault_fired(self):
        if self.args.fault_cmd:
            return True                  # (not seen from here: the error code says it)
        return not os.path.exists(self.args.served.fault if self.args.served else self.fault)

    def alive(self):
        try:
            return json.loads(urllib.request.urlopen(self.url("/health"), timeout=10).read()).get("status") == "ok"
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def stop(self):
        self.p.terminate()
        try:
            self.p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.log.close()
        if self.sim:
            self.sim.done(ok=False)
        return open(self.log_path).read()


def ref_tokens(args, prompt, n):
    """sa-llm-run: the bundle's prefill, then n greedy tokens (its tokens line: the
    prompt, then generate + 1 tokens). Remote: the remote engine's greedy generation."""
    if args.ep:
        eng = T.Engine(args.remote_lib, args.bundle, None, args.ep)
        out, logits = [], eng.eval(prompt)
        for _ in range(n):
            out.append(int(np.argmax(logits)))
            if len(out) < n:
                logits = eng.eval([out[-1]])
        eng.close()
        return out
    _, toks = T.reference(args, prompt, generate=n, prefill=True)
    return toks[len(prompt):len(prompt) + n]


def ref_logprobs(args, prompt, n):
    """The greedy generation and each token's log-probability (sa-llm-run's logits,
    a row a step; remote: the remote engine's)."""
    if args.ep:
        eng = T.Engine(args.remote_lib, args.bundle, None, args.ep)
        rows, out = [eng.eval(prompt)], []
        for _ in range(n):
            out.append(int(np.argmax(rows[-1])))
            if len(out) < n:
                rows.append(eng.eval([out[-1]]))
        eng.close()
    else:
        # (every step's logits: the last n + 1 rows give the generated tokens 0 .. n)
        got, toks = T.reference(args, prompt, generate=n, prefill=True)
        rows, out = got.reshape(-1, args.n_vocab)[-n - 1:-1], toks[len(prompt):len(prompt) + n]
        if [int(np.argmax(x)) for x in rows] != out:
            raise RuntimeError("sa-llm-run's logits rows are not its tokens'")
    return out, [server_logprob(x, t) for x, t in zip(rows, out)], [exact_logprob(x, t) for x, t in zip(rows, out)]


def exact_logprob(x, t):
    x = np.asarray(x, np.float64)
    return float(x[t] - x.max() - np.log(np.exp(x - x.max()).sum()))


def server_logprob(x, t):
    """llama-server's log-probability of token t (get_token_probabilities with
    n_probs 1): std::partial_sort of one moves each new running maximum to the
    front, then a float32 sum in that order. With a vocabulary of 10^5 the sum
    loses the tail (up to ~1e-3 in the log), so the check emulates it."""
    a = np.asarray(x, np.float32).copy()
    for i in np.flatnonzero(a[1:] > np.maximum.accumulate(a)[:-1]) + 1:
        if a[i] > a[0]:
            a[0], a[i] = a[i], a[0]
    p = np.exp(a - a[0], dtype=np.float32)
    total = np.cumsum(p, dtype=np.float32)[-1]
    return float(np.log(np.float32(np.exp(np.float32(x[t]) - a[0], dtype=np.float32) / total)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--gguf", required=True, help="the vocab-only GGUF of the model")
    ap.add_argument("--server", default=HOST_SERVER)
    ap.add_argument("--run", default=T.BASE_RUN, help="sa-llm-run for the references")
    ap.add_argument("--board", action="store_true")
    ap.add_argument("--d", type=int, default=int(os.environ.get("SA_D", 16)))
    ap.add_argument("--mb", type=int, default=400)
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--gen", type=int, default=4, help="tokens generated per request")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--start-timeout", type=int, default=900)
    ap.add_argument("--serve", default=None, help="remote: start this sa-llm-server (with the simulator unless --board)")
    ap.add_argument("--endpoint", default=None, help="remote: a running sa-llm-server, tcp://HOST:PORT")
    ap.add_argument("--remote-lib", default=os.path.join(os.path.dirname(T.HOST_LIB), "libsa_llm_remote.so"))
    ap.add_argument("--fault-cmd", default=None, help="remote: a shell command arming the server's fault ({} = the kind)")
    ap.add_argument("--logs", default=None, help="directory for the server logs (default: next to the bundle's results)")
    args = ap.parse_args()
    args.bundle = os.path.abspath(args.bundle)
    args.served, args.ep = None, args.endpoint
    if args.serve:
        args.served = T.Served(args)
        args.ep = args.served.endpoint
    logs = args.logs or os.path.join(os.environ.get("TMPDIR", "/tmp"), f"llama_sa_{os.getpid()}")
    os.makedirs(logs, exist_ok=True)
    t_start = time.time()

    man = json.load(open(os.path.join(args.bundle, "manifest.json")))
    V, n_ctx, M = man["n_vocab"], man["n_ctx"], man["prefill_chunk"]
    args.n_vocab = V
    EOS.update(man.get("eos_token_ids") or [])
    G = args.gen
    rng = np.random.default_rng(args.seed)
    X = [int(t) for t in rng.integers(1000, min(V, 20000), size=64)]
    print(f"bundle {args.bundle}: n_vocab {V}, n_ctx {n_ctx}, M {M}; logs in {logs}", flush=True)

    # the requests and their references
    P1 = X[:20]                                  # L1
    P4 = X[40:46]                                # L3 (two at once)
    P5 = X[46:55]
    P6 = X[:40]                                  # L2 (n_batch 16) and L8 (--no-warmup)
    refs = {}
    t0 = time.time()
    refs["P1"] = ref_tokens(args, P1, G)
    P2 = P1 + refs["P1"] + X[20:26]              # L4: the next turn
    refs["P2"] = ref_tokens(args, P2, G)
    P3 = P1[:10] + [X[60]] + P1[11:]             # L5: history edited at 10
    refs["P3"] = ref_tokens(args, P3, G)
    refs["P4"] = ref_tokens(args, P4, 3)
    refs["P5"] = ref_tokens(args, P5, 3)
    refs["P6"] = ref_tokens(args, P6, 3)
    print(f"references: {len(refs)} sa-llm-run generations ({time.time() - t0:.0f} s)", flush=True)

    # server A: the defaults (-b 2048, warmup and the startup probe)
    srv = Server(args, ["-c", str(n_ctx), "-b", "2048"], os.path.join(logs, "server_a.log"))
    print(f"server A ready in {srv.start_s:.0f} s", flush=True)
    try:
        r = srv.complete(P1, G)
        check("L1 greedy as sa-llm-run", same(r["tokens"], refs["P1"]),
              f"{r['tokens']} vs {refs['P1']}, prompt {r['timings']['prompt_n']}")

        r = srv.complete(P1, G)
        check("L5 regenerate: same tokens, the prompt from the cache", same(r["tokens"], refs["P1"])
              and r["timings"]["prompt_n"] <= 1, f"{r['tokens']}, prompt evaluated {r['timings']['prompt_n']}")

        r = srv.complete(P2, G)
        new = len(P2) - len(P1) - G
        check("L4 next turn reuses the KV, as the whole history recomputed", same(r["tokens"], refs["P2"])
              and r["timings"]["prompt_n"] <= new + 1,
              f"{r['tokens']} vs {refs['P2']}, prompt evaluated {r['timings']['prompt_n']} of {len(P2)}")

        r = srv.complete(P3, G)
        check("L5 edited history: truncated at the edit", same(r["tokens"], refs["P3"])
              and r["timings"]["prompt_n"] == len(P3) - 10,
              f"{r['tokens']} vs {refs['P3']}, prompt evaluated {r['timings']['prompt_n']} of {len(P3)}")

        out = {}

        def one(name, prompt):
            out[name] = srv.complete(prompt, 3, cache_prompt=False)

        th = [threading.Thread(target=one, args=(n, p)) for n, p in (("P4", P4), ("P5", P5))]
        for t in th:
            t.start()
        for t in th:
            t.join()
        check("L3 two requests at once, queued", same(out["P4"]["tokens"], refs["P4"]) and same(out["P5"]["tokens"], refs["P5"]),
              f"{out['P4']['tokens']} vs {refs['P4']}, {out['P5']['tokens']} vs {refs['P5']}")

        r = srv.complete(P1[:8], 4, grammar='root ::= ("yes" | "no") "."')
        check("L6 grammar", r["content"] in ("yes.", "no."), repr(r["content"]))

        r = srv.complete(P1[:8], 24, json_schema={"type": "object", "properties": {"a": {"type": "integer"}},
                                                  "required": ["a"]})
        try:
            ok = isinstance(json.loads(r["content"]).get("a"), int)
        except ValueError:
            ok = r["stop_type"] == "limit" and r["content"].startswith("{")   # (cut by n_predict: valid so far)
        check("L6 JSON schema", ok, repr(r["content"][:80]))

        code, text = srv.post("/completion", {"prompt": X * (n_ctx // len(X) + 1), "n_predict": 2})
        later = srv.complete(P1, G)
        check("L7 beyond the context: an error, the server goes on", code >= 400 and srv.alive()
              and same(later["tokens"], refs["P1"]), f"HTTP {code}: {text[:120]}")

        # (a prompt not seen before: no cached prompt to restore first, the fault
        # hits the request's own decode)
        srv.arm_fault("error")
        code, text = srv.post("/completion", {"prompt": X[56:64], "n_predict": 2, "temperature": 0})
        fired = srv.fault_fired()
        later = srv.complete(P1, G)
        check("L9 a device error in a request: an error, the server goes on", fired and code >= 500 and srv.alive()
              and same(later["tokens"], refs["P1"]), f"HTTP {code}: {text[:160]}; next request {later['tokens']}")

        code, text = srv.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}],
                                                        "max_tokens": 4, "temperature": 0, "stream": True})
        chunks = [ln for ln in text.splitlines() if ln.startswith("data: ")]
        check("chat completion streamed", code == 200 and chunks and chunks[-1] == "data: [DONE]",
              f"HTTP {code}, {len(chunks)} events" + ("" if code == 200 else f": {text[:600]}"))
    finally:
        log_a = srv.stop()
    probe_bad = [ln for ln in log_a.splitlines() if "not supported by this context" in ln or "llama_process() failed" in ln
                 or "does not support partial" in ln]
    check("L8 startup probe: partial removal supported", not probe_bad, "; ".join(probe_bad)[:200])
    errs = [ln for ln in log_a.splitlines() if re.search(r"\bE (llama|srv|slot|cmn)", ln) and "exceeds the available context" not in ln]
    print(f"server A log: {len(errs)} error lines{': ' + errs[0][:200] if errs else ''}", flush=True)

    # server B: n_batch 16 (the prompt in several decodes), no warmup
    srv = Server(args, ["-c", str(n_ctx), "-b", "16", "-ub", "16", "--no-warmup"], os.path.join(logs, "server_b.log"))
    try:
        r = srv.complete(P6, 3)
        check("L2 n_batch 16 < the prompt (40), L8 no warmup", same(r["tokens"], refs["P6"]),
              f"{r['tokens']} vs {refs['P6']}")
    finally:
        srv.stop()

    slots = 1
    while f"main_{slots}" in man.get("exports", []):
        slots += 1
    if slots > 1:
        # server C: two slots. B arrives while A decodes (its prefill between A's steps),
        # then both decode in one engine call; the log-probabilities show each row its
        # own sequence's (the 2-layer test model's tokens alone may not)
        A, B = X[:40], X[46:55]
        ra, rb = ref_logprobs(args, A, 12), ref_logprobs(args, B, 8)
        Q = B + rb[0] + X[56:60]                 # B's next turn (its slot's KV: B and 7 of its tokens)
        rq = ref_tokens(args, Q, G)
        srv = Server(args, ["-c", str(2 * n_ctx), "-np", "2", "-b", "2048", "-lv", "4"], os.path.join(logs, "server_c.log"))
        out = {}

        def two(name, prompt, n, wait, cache=False):
            time.sleep(wait)
            out[name] = srv.complete(prompt, n, cache_prompt=cache, n_probs=1)
        try:
            th = [threading.Thread(target=two, args=("A", A, 12, 0)), threading.Thread(target=two, args=("B", B, 8, 0.5))]
            for t in th:
                t.start()
            for t in th:
                t.join()
            later = srv.complete(P1, G)          # (A's slot, by its prefix: truncated to P1)
            # at once: Q on B's slot (its KV reused), P3 on the other (P1's, truncated at the edit)
            th = [threading.Thread(target=two, args=("Q", Q, G, 0, True)),
                  threading.Thread(target=two, args=("P3", P3, G, 0.3, True))]
            for t in th:
                t.start()
            for t in th:
                t.join()
        finally:
            log_c = srv.stop()

        def err(name, ref, k=1):
            got = [p["logprob"] for p in out[name]["completion_probabilities"]]
            return max(abs(g - w) for g, w in zip(got, ref[k])) if len(got) == len(ref[k]) else float("inf")
        m = re.findall(r"(\d+) decode steps of several sequences", log_c)     # (logged at 1, 2, 4, ..)
        nb = int(m[-1]) if m else 0
        e = max(err("A", ra), err("B", rb))
        e_exact = max(err("A", ra, 2), err("B", rb, 2))     # (against float64: llama-server's float32 sum)
        check("L10 two requests on two slots: each as alone, decoded together",
              same(out["A"]["tokens"], ra[0]) and same(out["B"]["tokens"], rb[0]) and e < 1e-5 and nb > 0
              , f"{out['A']['tokens']} vs {ra[0]}, {out['B']['tokens']} vs {rb[0]}; log-prob error {e:.1e} (as llama-server sums; {e_exact:.1e} against float64); {nb} joint steps")
        q, p3 = out["Q"], out["P3"]
        check("L10 per slot: the KV reused, truncated at an edit, while the other decodes",
              same(later["tokens"], refs["P1"]) and same(q["tokens"], rq) and q["timings"]["prompt_n"] <= len(Q) - 16
              and same(p3["tokens"], refs["P3"]) and p3["timings"]["prompt_n"] == len(P3) - 10,
              f"P1 {later['tokens']}; Q {q['tokens']} vs {rq}, prompt evaluated {q['timings']['prompt_n']} of {len(Q)}; "
              f"P3 {p3['tokens']} vs {refs['P3']}, {p3['timings']['prompt_n']} of {len(P3)}")

    if args.served:
        args.served.stop()
    print(f"test_llama_sa: {'FAIL ' + ', '.join(fails) if fails else 'PASS'} ({time.time() - t_start:.0f} s)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
