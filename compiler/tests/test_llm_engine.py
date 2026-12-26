#!/usr/bin/env python3
"""The engine tests E1-E7, E10 (integrations/llama_vllm_framework_integration.md
§10.1) through libsa_llm.so (ctypes), on the simulator or on the board.

The reference is a decode-only run of sa-llm-run (by default the one built
before the engine, build/llm_engine/sa-llm-run.base) over a token sequence X:
its logits R[i] after X[0..i]. Prefill and decode write the same KV (E4), so
whatever the engine does (chunks, overlapping chunks, appends, truncations,
resets) the logits of a state holding X[0..k) must equal R[k-1] byte for byte.

    test_llm_engine.py --bundle build/deploy_hfgen_smollm2c_v314            # the simulator (started here)
    test_llm_engine.py --bundle DIR --lib DIR/libsa_llm.so --run DIR/sa-llm-run --board   # on the board (launched)

X: pseudo-random token ids (seeded; no tokenizer needed, as on the board).
"""
import argparse
import ctypes
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
HOST_LIB = os.path.join(ROOT, "build/iree-v3.14.0/build-sa-host/runtime/plugins/hal/drivers/sa/libsa_llm.so")
BASE_RUN = os.path.join(ROOT, "build/llm_engine/sa-llm-run.base")

STATUS = ["OK", "INVALID_ARG", "CONTEXT_FULL", "INCOMPATIBLE", "DEVICE_ERROR", "DEVICE_LOST", "DISCONNECTED",
          "CANCELLED", "BUSY"]
CANCEL_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)


class Config(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("endpoint", ctypes.c_char_p), ("bundle_dir", ctypes.c_char_p),
                ("should_cancel", CANCEL_FN), ("user", ctypes.c_void_p)]


class Info(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("n_vocab", ctypes.c_uint32), ("n_ctx", ctypes.c_uint32),
                ("prefill_chunk", ctypes.c_uint32), ("attention_pad", ctypes.c_uint32)]


class Engine:
    """libsa_llm through ctypes: one engine, one session."""

    def __init__(self, lib, bundle, cancel=None, endpoint="local"):
        self.lib = ctypes.CDLL(lib)
        L = self.lib
        L.sa_llm_open.argtypes = [ctypes.POINTER(Config), ctypes.POINTER(ctypes.c_void_p)]
        L.sa_llm_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(Info)]
        L.sa_llm_session_create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        L.sa_llm_eval.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
                                  ctypes.POINTER(ctypes.c_float)]
        L.sa_llm_truncate.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.sa_llm_reset.argtypes = [ctypes.c_void_p]
        L.sa_llm_n_past.argtypes = [ctypes.c_void_p]
        L.sa_llm_n_past.restype = ctypes.c_uint32
        L.sa_llm_last_error.argtypes = [ctypes.c_void_p]
        L.sa_llm_last_error.restype = ctypes.c_char_p
        L.sa_llm_close.argtypes = [ctypes.c_void_p]
        L.sa_llm_session_destroy.argtypes = [ctypes.c_void_p]
        self.cancel_cb = CANCEL_FN(cancel) if cancel else CANCEL_FN()
        cfg = Config(ctypes.sizeof(Config), endpoint.encode(), bundle.encode(), self.cancel_cb, None)
        self.e = ctypes.c_void_p()
        self.check("open", L.sa_llm_open(ctypes.byref(cfg), ctypes.byref(self.e)))
        info = Info(ctypes.sizeof(Info))
        self.check("info", L.sa_llm_get_info(self.e, ctypes.byref(info)))
        self.info = info
        self.s = ctypes.c_void_p()
        self.check("session", L.sa_llm_session_create(self.e, ctypes.byref(self.s)))

    def check(self, what, r, want=0):
        if r != want:
            err = self.lib.sa_llm_last_error(self.e).decode() if getattr(self, "e", None) else ""
            raise RuntimeError(f"{what}: {STATUS[r]} (wanted {STATUS[want]}): {err}")

    def eval(self, tokens, want=0, logits=True):
        arr = (ctypes.c_int32 * len(tokens))(*[int(t) for t in tokens])
        out = np.empty(self.info.n_vocab, np.float32) if logits else None
        ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if logits else None
        self.check(f"eval of {len(tokens)} at {self.n_past()}", self.lib.sa_llm_eval(self.s, arr, len(tokens), ptr), want)
        return out

    def truncate(self, n, want=0):
        self.check(f"truncate to {n}", self.lib.sa_llm_truncate(self.s, n), want)

    def reset(self):
        self.check("reset", self.lib.sa_llm_reset(self.s))

    def n_past(self):
        return self.lib.sa_llm_n_past(self.s)

    def close(self):
        self.lib.sa_llm_session_destroy(self.s)
        self.lib.sa_llm_close(self.e)


def bundle_args(bundle, prefill=True):
    a = open(os.path.join(bundle, "sa_args.txt")).read().split()
    return [x for x in a if prefill or not x.startswith("--prefill")]


class Sim:
    """A simulator server for one process (--once)."""

    def __init__(self, d, mb, extra=()):
        self.sock = os.path.join(tempfile.gettempdir(), f"sa_llm_engine_{os.getpid()}_{time.monotonic_ns()}.sock")
        self.p = subprocess.Popen([sys.executable, os.path.join(ROOT, "compiler/sim/sa_sim_server.py"), "--d", str(d),
                                   "--mb", str(mb), "--socket", self.sock, "--once", *extra],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            if os.path.exists(self.sock):
                break
            time.sleep(0.1)

    def done(self, ok=True):
        if not ok:
            self.p.kill()
        self.p.wait(timeout=300)
        # the server's DDR file (sa_sim_server's default, by its pid): a killed
        # server leaves it, 1-2 GB of /dev/shm each, which fills after a dozen runs
        # (the next simulator's writes then fail with SIGBUS)
        shm = f"/dev/shm/sa_ddr_{self.p.pid}"
        if os.path.exists(shm):
            os.remove(shm)


class Served:
    """sa-llm-server on the bundle (and its simulator unless on the board): the
    remote engine (R1: the E group through libsa_llm_remote)."""

    def __init__(self, args, port=None, env_extra=None):
        self.port = port or 17000 + os.getpid() % 2000
        self.fault = os.path.join(tempfile.gettempdir(), f"sa_llm_fault_{os.getpid()}_{self.port}")
        env = dict(os.environ, SA_FAULT_FILE=self.fault, **(env_extra or {}))
        self.sim = None
        if not args.board:
            self.sim = Sim(args.d, args.mb)
            env["SA_SIM_SOCKET"] = self.sim.sock
        self.log = os.path.join(tempfile.gettempdir(), f"sa_llm_server_{os.getpid()}_{self.port}.log")
        self.p = subprocess.Popen([args.serve, "--bundle", args.bundle, "--listen", f"127.0.0.1:{self.port}"],
                                  stdout=subprocess.PIPE, stderr=open(self.log, "w"), text=True, env=env)
        line = self.p.stdout.readline()
        if "listening" not in line:
            raise RuntimeError(f"sa-llm-server did not start: {line!r}; see {self.log}")
        self.endpoint = f"tcp://127.0.0.1:{self.port}"

    def arm_fault(self, kind):
        with open(self.fault, "w") as f:
            f.write(kind + "\n")

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        if self.sim:
            self.sim.done(ok=False)


def reference(args, tokens, generate=0, prefill=False):
    """sa-llm-run's logits (decode only, or the bundle's prefill + greedy generation)."""
    out = os.path.join(tempfile.gettempdir(), f"sa_llm_ref_{os.getpid()}.f32")
    cmd = [args.run, "--device=sa", f"--module={args.bundle}/sa.vmfb",
           f"--parameters=model={args.bundle}/sa_packed.irpa", *bundle_args(args.bundle, prefill),
           "--tokens=" + ",".join(map(str, tokens)), f"--generate={generate}", f"--logits_out={out}"]
    env = dict(os.environ)
    sim = None
    if not args.board:
        sim = Sim(args.d, args.mb)
        env["SA_SIM_SOCKET"] = sim.sock
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if sim:
        sim.done(r.returncode == 0)
    if r.returncode:
        raise RuntimeError(f"reference run failed: {r.stderr[-2000:]}")
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith("tokens:"))
    got = np.fromfile(out, np.float32)
    os.unlink(out)
    return got, [int(t) for t in line.split(":")[1].split()]


def fault_hang(args, V, M):
    """E11: SA_FAULT=hang (a JUMP to itself: the device never completes the
    list). The eval returns DEVICE_LOST after the transport's timeout; every
    later call fails at once with DEVICE_LOST. The process then exits without
    waiting for the device (the firmware is restarted by the next launch)."""
    rng = np.random.default_rng(args.seed)
    X = [int(t) for t in rng.integers(1000, min(V, 20000), size=M + 4)]
    eng = Engine(args.lib, args.bundle)
    eng.eval(X[:M + 2], logits=False)
    os.environ["SA_FAULT"] = "hang"
    t0 = time.time()
    r = eng.lib.sa_llm_eval(eng.s, (ctypes.c_int32 * 1)(X[M + 2]), 1, None)
    dt = time.time() - t0
    msg = eng.lib.sa_llm_last_error(eng.e).decode()
    fails = []
    print(f"E11 eval with a hung list: {STATUS[r]} after {dt:.1f} s: {msg[:300]}")
    if STATUS[r] != "DEVICE_LOST":
        fails.append("status")
    later = []
    t0 = time.time()
    later.append(STATUS[eng.lib.sa_llm_eval(eng.s, (ctypes.c_int32 * 1)(X[0]), 1, None)])
    later.append(STATUS[eng.lib.sa_llm_reset(eng.s)])
    later.append(STATUS[eng.lib.sa_llm_truncate(eng.s, 0)])
    dt = time.time() - t0
    print(f"E11 later calls: {later} in {dt * 1e3:.1f} ms")
    if later != ["DEVICE_LOST"] * 3 or dt > 1.0:
        fails.append("later calls")
    eng.close()                                  # (lost: no wait for the device)
    print(f"test_llm_engine --fault-hang: {'FAIL ' + ', '.join(fails) if fails else 'PASS'}", flush=True)
    os._exit(1 if fails else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", default="build/deploy_hfgen_smollm2c_v314")
    ap.add_argument("--lib", default=HOST_LIB)
    ap.add_argument("--run", default=BASE_RUN if os.path.exists(BASE_RUN) else None,
                    help="the reference sa-llm-run (default: the pre-engine build)")
    ap.add_argument("--board", action="store_true", help="on the board (the overlay loaded by the launcher)")
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--mb", type=int, default=400, help="the simulator's window")
    ap.add_argument("--len", type=int, default=40, help="the reference sequence's length")
    ap.add_argument("--near-ctx", action="store_true", help="E2 also at n_ctx - 1 and n_ctx (board: long)")
    ap.add_argument("--cycles", type=int, default=8, help="E10: session reset + eval cycles")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--serve", default=None, help="R1: sa-llm-server; the tests run through --lib = libsa_llm_remote.so")
    ap.add_argument("--fault-hang", action="store_true",
                    help="E11 only (board): a list that never ends -> DEVICE_LOST, then every call fails at once")
    args = ap.parse_args()
    args.bundle = os.path.abspath(args.bundle)
    if not args.run:
        args.run = os.path.join(os.path.dirname(args.lib), "sa-llm-run")
    import json
    man = json.load(open(os.path.join(args.bundle, "manifest.json")))
    V, M, n_ctx = man["n_vocab"], man["prefill_chunk"], man["n_ctx"]
    chunk = M                        # (a decode-only module, M = 0: the test lengths around its attention pad)
    M = M or man["attention_pad"]
    if args.fault_hang:
        return fault_hang(args, V, M)
    L = max(args.len, 2 * M + 8)
    rng = np.random.default_rng(args.seed)
    X = [int(t) for t in rng.integers(1000, min(V, 20000), size=L)]
    t0 = time.time()
    R = reference(args, X)[0].reshape(L, V)
    Y = [int(t) for t in rng.integers(1000, min(V, 20000), size=L)]       # (E6's B)
    P, G = X[:M + 4], 3
    Rg, gen = reference(args, P, generate=G, prefill=True)
    Rg = Rg.reshape(-1, V)[-(G + 1):]       # (decode only: sa-llm-run writes every prompt row too)
    print(f"references: decode-only over {L} tokens, prefill + {G} generated ({time.time() - t0:.0f} s)")

    sim = served = None
    if args.serve:
        served = Served(args)
        print(f"remote: {served.endpoint} (sa-llm-server, {os.path.basename(args.lib)})", flush=True)
    elif not args.board:
        sim = Sim(args.d, args.mb)
        os.environ["SA_SIM_SOCKET"] = sim.sock
    asked = {"n": 0, "cancel_at": -1}

    def should_cancel(_):
        asked["n"] += 1
        return 1 if asked["n"] == asked["cancel_at"] else 0
    eng = Engine(args.lib, args.bundle, should_cancel, served.endpoint if served else "local")

    def arm_fault(kind):
        if served:
            served.arm_fault(kind)
        else:
            os.environ["SA_FAULT"] = kind
    fails = []

    def expect(name, got, want_row):
        ok = got is not None and np.array_equal(got, R[want_row])
        if not ok:
            fails.append(name)
        d = "" if ok else f" (max |diff| {float(np.max(np.abs(got - R[want_row]))):.3g})"
        print(f"{'PASS' if ok else 'FAIL'} {name}{d}  [n_past {eng.n_past()}, {time.time() - t0:.0f} s]", flush=True)

    i = eng.info
    print(f"engine: n_vocab {i.n_vocab}, n_ctx {i.n_ctx}, M {i.prefill_chunk}, pad {i.attention_pad}")
    if (i.n_vocab, i.n_ctx, i.prefill_chunk) != (V, n_ctx, chunk):
        fails.append("info")

    # E1: one prompt, greedy generation, as sa-llm-run
    logits = eng.eval(P)
    rows = [logits]
    toks = []
    for _ in range(G):
        toks.append(int(np.argmax(rows[-1])))
        rows.append(eng.eval([toks[-1]]))
    ok = np.array_equal(np.stack(rows), Rg) and toks == gen[len(P):len(P) + G]
    print(f"{'PASS' if ok else 'FAIL'} E1 prompt of {len(P)} + {G} generated as sa-llm-run (tokens {toks})")
    if not ok:
        fails.append("E1")

    # E2: prompt lengths around the chunk
    lens = [1, M - 1, M, M + 1, 2 * M, 2 * M + 1]
    for n in lens:
        eng.reset()
        expect(f"E2 prompt of {n}", eng.eval(X[:n]), n - 1)

    # E3: one prompt in several evals (each eval's logits too)
    eng.reset()
    cuts = [0, 3, 3 + M + 2, 2 * M + 5, L]
    for a, b in zip(cuts, cuts[1:]):
        expect(f"E3 eval of {b - a} at {a}", eng.eval(X[a:b]), b - 1)

    # E5: truncate to n (chunk and pad boundaries, a short and a long append), go on
    for n, m in [(M, M + 5), (M - 1, 2 * M + 3), (M + 1, M + 2), (5, 2 * M), (2 * M + 1, 2 * M + 7)]:
        eng.reset()
        eng.eval(X[:2 * M + 7], logits=False)
        eng.truncate(n)
        expect(f"E5 truncate to {n}, then {m - n} more", eng.eval(X[n:m]), m - 1)
    eng.truncate(eng.n_past() + 1, want=1)          # (beyond n_past: INVALID_ARG)

    # E6: A, B (longer, other tokens), A
    eng.reset()
    a1 = eng.eval(X[:M + 3])
    eng.reset()
    eng.eval(Y[:2 * M + 5], logits=False)
    eng.reset()
    a2 = eng.eval(X[:M + 3])
    ok = np.array_equal(a1, a2) and np.array_equal(a1, R[M + 2])
    print(f"{'PASS' if ok else 'FAIL'} E6 A, B (longer), A")
    if not ok:
        fails.append("E6")

    # E7: beyond the context: refused, the session unchanged and usable
    eng.reset()
    eng.eval(X[:3], logits=False)
    eng.eval([X[0]] * (n_ctx - 2), want=2, logits=False)
    ok = eng.n_past() == 3
    expect(f"E7 beyond n_ctx refused (n_past {eng.n_past()}), then on", eng.eval(X[3:5]) if ok else None, 4)
    # an id outside the vocabulary: INVALID_ARG, unchanged
    eng.eval([V], want=1, logits=False)

    # cancellation between chunks: CANCELLED, n_past unchanged, then the same eval in full
    eng.reset()
    eng.eval(X[:2], logits=False)
    asked.update(n=0, cancel_at=1)
    eng.eval(X[2:2 * M + 4], want=7, logits=False)
    asked["cancel_at"] = -1
    ok = eng.n_past() == 2
    expect(f"cancelled between chunks (n_past {eng.n_past()}), then the eval again",
           eng.eval(X[2:2 * M + 4]) if ok else None, 2 * M + 3)

    # E8: a command fails (SA_FAULT=error: an invalid descriptor, the device's
    # fetch error): DEVICE_ERROR, the session refuses until reset, then all as before
    eng.reset()
    eng.eval(X[:M + 3], logits=False)
    arm_fault("error")
    r = eng.lib.sa_llm_eval(eng.s, (ctypes.c_int32 * 2)(*X[M + 3:M + 5]), 2, None)
    msg = eng.lib.sa_llm_last_error(eng.e).decode()
    os.environ.pop("SA_FAULT", None)
    ok = STATUS[r] == "DEVICE_ERROR"
    print(f"{'PASS' if ok else 'FAIL'} E8 injected command error: {STATUS[r]}: {msg[:300]}")
    if not ok:
        fails.append("E8 status")
    eng.eval([X[0]], want=4, logits=False)          # (the failed session refuses: DEVICE_ERROR)
    eng.truncate(1, want=4)
    eng.reset()
    expect("E8 after reset: prompt", eng.eval(X[:M + 5]), M + 4)
    expect("E8 after reset: decode", eng.eval([X[M + 5]]), M + 5)

    # E2 near the context (long: board)
    if args.near_ctx:
        Z = [int(t) for t in rng.integers(1000, min(V, 20000), size=n_ctx)]
        for n in (n_ctx - 1, n_ctx):
            eng.reset()
            got = eng.eval(Z[:n])
            print(f"E2 prompt of {n}: ok (argmax {int(np.argmax(got))})")
        eng.eval([Z[0]], want=2, logits=False)

    # E10: sessions over and over, the process's memory flat
    def rss():
        return int(next(ln for ln in open("/proc/self/status") if ln.startswith("VmRSS")).split()[1])
    eng.reset()
    eng.eval(X[:2], logits=False)
    r0 = rss()
    for _ in range(args.cycles):
        eng.reset()
        eng.eval(X[:2], logits=False)
    r1 = rss()
    ok = r1 - r0 < 1024
    print(f"{'PASS' if ok else 'FAIL'} E10 {args.cycles} cycles: RSS {r0} -> {r1} kB")
    if not ok:
        fails.append("E10")

    eng.close()
    if served:
        served.stop()
    if sim:
        sim.done(ok=False)   # (the device context outlives the engine: its connection ends with the process)
    print(f"test_llm_engine: {'FAIL ' + ', '.join(fails) if fails else 'PASS'} ({time.time() - t0:.0f} s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
