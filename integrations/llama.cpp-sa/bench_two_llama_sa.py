#!/usr/bin/env python3
"""Two sequences against one through llama-server (-np 2) on a bundle of two KV
cache slots (docs/two_sequence_serving_design.md §8, P5). Streams completions
and times each token's event.
    1. decode, short context: one request alone; two at once (both decoding):
       each one's time per token, and the tokens per second of the pair
    2. the same at long context (prompts of --long tokens; the second request
       starts once the first decodes, the pair measured once both decode)
    3. prefill next to decode (§6.3): A decodes, B arrives with a prompt of
       --piece-prompt tokens; per n_batch in --pieces (a server each): A's gaps
       while B's prompt runs (n_batch caps a step's tokens: A's one plus a piece
       of B's), and B's time to its first token
On the board under board_launcher.py (the overlay):
    python3 board_launcher.py --mb MB -- python3 bench_two_llama_sa.py --bundle B --gguf G --server llama-server
Prompts are pseudo-random token ids; ignore_eos keeps the lengths fixed.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np


class Server:
    def __init__(self, args, extra, log):
        self.args = args
        man = json.load(open(os.path.join(args.bundle, "manifest.json")))
        cmd = [args.server, "-m", args.gguf, "--sa-bundle", args.bundle, "-np", "2", "-c", str(2 * man["n_ctx"]),
               "--no-context-shift", "--fit", "off", "--port", str(args.port), "--host", "127.0.0.1", *extra]
        self.log = open(log, "w")
        self.p = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=5) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except (urllib.error.URLError, ConnectionError, OSError, ValueError):
                pass
            if self.p.poll() is not None or time.time() - t0 > 1800:
                raise RuntimeError(f"llama-server not up; see {log}")
            time.sleep(1)

    def stream(self, prompt, n, rec, done=None):
        """One streamed completion: rec gets t0, the token times, the timings
        (done set: the connection dropped after the next token)."""
        body = {"prompt": prompt, "n_predict": n, "temperature": 0, "ignore_eos": True, "stream": True,
                "cache_prompt": True}
        req = urllib.request.Request(f"http://127.0.0.1:{self.args.port}/completion", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        rec["t0"], rec["t"] = time.perf_counter(), []
        with urllib.request.urlopen(req, timeout=7200) as r:
            for ln in r:
                if not ln.startswith(b"data: "):
                    continue
                ev = json.loads(ln[6:])
                if ev.get("tokens") or ev.get("content"):
                    rec["t"].append(time.perf_counter())
                if done is not None and done.is_set():
                    break
                if ev.get("stop"):
                    rec["timings"] = ev.get("timings", {})
                    break
        return rec

    def stop(self):
        self.p.terminate()
        try:
            self.p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.log.close()


def gaps(ts, after=None, before=None):
    """ms between consecutive tokens, those ending in (after, before]."""
    return [1e3 * (b - a) for a, b in zip(ts, ts[1:]) if (after is None or b > after) and (before is None or b <= before)]


def med(x):
    return statistics.median(x) if x else float("nan")


def run_pair(srv, pa, pb, n, stagger):
    """A, then B once A has its first token (stagger) or at once; the pair's
    time per token over the steps where both decode."""
    ra, rb = {}, {}
    ta = threading.Thread(target=srv.stream, args=(pa, n, ra))
    ta.start()
    if stagger:
        while not ra.get("t"):
            time.sleep(0.05)
    tb = threading.Thread(target=srv.stream, args=(pb, n, rb))
    tb.start()
    ta.join()
    tb.join()
    both0 = max(ra["t"][0], rb["t"][0])          # (both decoding from here)
    both1 = min(ra["t"][-1], rb["t"][-1])
    ga, gb = gaps(ra["t"], both0, both1), gaps(rb["t"], both0, both1)
    toks = sum(both0 < t <= both1 for t in ra["t"] + rb["t"])
    return med(ga), med(gb), toks / (both1 - both0) if both1 > both0 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--short", type=int, default=32)
    ap.add_argument("--long", type=int, default=1024)
    ap.add_argument("--pieces", default="16,64,256")
    ap.add_argument("--piece-prompt", type=int, default=256)
    ap.add_argument("--skip", default="", help="parts to skip: 1,2,3")
    ap.add_argument("--logs", default="/tmp/bench_two")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    os.makedirs(args.logs, exist_ok=True)
    man = json.load(open(os.path.join(args.bundle, "manifest.json")))
    V = man["n_vocab"]
    rng = np.random.default_rng(args.seed)
    rnd = lambda n: [int(t) for t in rng.integers(1000, min(V, 20000), size=n)]   # noqa: E731
    skip = set(args.skip.split(","))
    print(f"{man['model_id']}: n_ctx {man['n_ctx']}, gen {args.gen}; logs in {args.logs}", flush=True)
    res = {"model": man["model_id"]}

    srv = Server(args, ["-b", "2048"], os.path.join(args.logs, "server_decode.log"))
    try:
        for part, plen, stagger in (("1", args.short, False), ("2", args.long, True)):
            if part in skip:
                continue
            pa, pb = rnd(plen), rnd(plen)
            r1 = srv.stream(pa, args.gen, {})
            one = med(gaps(r1["t"]))
            ga, gb, tps = run_pair(srv, pa, pb, args.gen, stagger)
            ctx = f"context ~{plen + args.gen // 2}"
            print(f"decode, {ctx}: alone {one:.1f} ms/token ({1e3 / one:.2f} tok/s); two at once {ga:.1f} / {gb:.1f} "
                  f"ms/token, {tps:.2f} tok/s together ({tps * one / 1e3:.2f}x)", flush=True)
            res[f"decode_{plen}"] = {"alone_ms": one, "pair_ms": [ga, gb], "pair_tok_s": tps, "gain": tps * one / 1e3}
    finally:
        srv.stop()

    if "3" not in skip:
        res["prefill_next_to_decode"] = {}
        for b in [int(x) for x in args.pieces.split(",")]:
            srv = Server(args, ["-b", str(b), "-ub", str(b)], os.path.join(args.logs, f"server_b{b}.log"))
            try:
                ra, rb = {}, {}
                done = threading.Event()
                ta = threading.Thread(target=srv.stream, args=(rnd(args.short), 10 ** 4, ra, done))
                ta.start()
                while len(ra.get("t", [])) < 5:
                    time.sleep(0.05)
                srv.stream(rnd(args.piece_prompt), 1, rb)
                b0, b1 = rb["t0"], rb["t"][0]
                during = gaps(ra["t"], b0, b1)
                before = gaps(ra["t"], None, b0)
                done.set()                  # (A dropped: the server cancels it)
                ta.join()
                print(f"n_batch {b}: B's prompt of {args.piece_prompt}: first token after {b1 - b0:.1f} s; A's gaps "
                      f"meanwhile: median {med(during):.0f} ms, max {max(during) if during else float('nan'):.0f} ms "
                      f"(alone before: {med(before):.0f} ms)", flush=True)
                res["prefill_next_to_decode"][b] = {"b_ttft_s": b1 - b0, "a_gap_median_ms": med(during),
                                                    "a_gap_max_ms": max(during) if during else None,
                                                    "a_gap_alone_ms": med(before)}
            finally:
                srv.stop()
    with open(os.path.join(args.logs, "bench_two.json"), "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
