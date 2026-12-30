#!/usr/bin/env python3
"""Two sequences on one engine (docs/multirow_gemv_design.md §5.3): a module
exported with hf_generic --slots 2 (main / prefill / prefill_kv on slot 0,
main_1 / prefill_1 / prefill_kv_1 on slot 1, decode2), through libsa_llm.so
(ctypes) on the simulator.

The reference is slot 0's decode-only logits R_X[i] after X[0..i] (main, token
by token), and R_Y for a second sequence Y. Every other way to reach a state
must give the same bytes:
  S1  slot 1 alone, decode only over Y (main_1): R_Y;
  S2  prefill of X[:p] on slot 0 and of Y[:q] on slot 1 (p != q: the rows at
      different positions and attention lengths, Y's crossing a bucket in S3;
      decodeS with a valid per row: each row's own length, else the longer
      one's): R_X[p-1], R_Y[q-1];
  S3  then decode steps of both together (sa_llm_eval_batch: decode2), each
      row: R_X[p+t], R_Y[q+t];
  S4  a batch of one session (not all slots: its own decode step): R_X;
  S5  a third session: BUSY; a session given twice: INVALID_ARG;
  S6  (timing, --time N) N decode steps of each session alone (main, main_1)
      against N decode2 steps of both: the wall time per step and per token.
  S8  (--sweep L1,L2,..) decode time per step at each attention length: main,
      main_1 and decode2 (--sweep-short Q: session b at Q tokens throughout).
  S7  (profile, --profile N, run with SA_PROFILE=1 or batch in the environment)
      after fresh prefills of 5 and 3 tokens, N main steps on slot 0, then
      (slot 0 prefilled again) N decode2 steps: libsa_llm's per-export device
      profile of each (SA_PROFILE_PERF=<csv>: sections "main", "decode2"), the
      device time per step against the wall time. --only-profile skips S1-S4;
      --trace FILE (the simulator) traces the commands for perf_model.py.

    test_llm_slots.py --dir build/hfgen/g1_s2 [--steps 4]          # the simulator
    test_llm_slots.py --board --bundle DIR --lib DIR/libsa_llm.so --time 32
      (on the board, under board_launcher.py: DIR a bundle staged as by stage())
"""
import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_llm_engine as TE  # noqa: E402


def stage(src, bundle, prefill, n_ctx, pad, n_vocab):
    """A bundle the engine opens: the compiled module and parameters linked, the
    step interface, and the manifest's fields the engine reads."""
    os.makedirs(bundle, exist_ok=True)
    for f in ("sa.vmfb", "sa_packed.irpa"):
        dst = os.path.join(bundle, f)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.abspath(os.path.join(src, f)), dst)
    with open(os.path.join(bundle, "sa_args.txt"), "w") as f:
        f.write(f"--abi=hfv --pad={pad} --valid_len={n_ctx} --prefill={prefill}\n")
    files = {f: {"bytes": os.path.getsize(os.path.join(bundle, f))} for f in ("sa.vmfb", "sa_packed.irpa")}
    with open(os.path.join(bundle, "manifest.json"), "w") as f:
        json.dump({"format_version": 1, "n_vocab": n_vocab, "n_ctx": n_ctx, "prefill_chunk": prefill,
                   "attention_pad": pad, "files": files}, f, indent=1)


class Slots:
    """libsa_llm through ctypes: one engine, its sessions."""

    def __init__(self, lib, bundle, endpoint=b"local"):
        self.L = L = ctypes.CDLL(lib)
        vp = ctypes.c_void_p
        L.sa_llm_open.argtypes = [ctypes.POINTER(TE.Config), ctypes.POINTER(vp)]
        L.sa_llm_get_info.argtypes = [vp, ctypes.POINTER(TE.Info)]
        L.sa_llm_session_create.argtypes = [vp, ctypes.POINTER(vp)]
        L.sa_llm_eval.argtypes = [vp, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
        L.sa_llm_eval_batch.argtypes = [ctypes.POINTER(vp), ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32),
                                        ctypes.POINTER(ctypes.c_float)]
        L.sa_llm_reset.argtypes = [vp]
        L.sa_llm_truncate.argtypes = [vp, ctypes.c_uint32]
        L.sa_llm_n_slots.argtypes = [vp]
        L.sa_llm_n_slots.restype = ctypes.c_uint32
        L.sa_llm_last_error.argtypes = [vp]
        L.sa_llm_last_error.restype = ctypes.c_char_p
        L.sa_llm_session_destroy.argtypes = [vp]
        L.sa_llm_close.argtypes = [vp]
        self.cb = TE.CANCEL_FN()
        cfg = TE.Config(ctypes.sizeof(TE.Config), endpoint, bundle.encode(), self.cb, None)
        self.e = vp()
        self.check("open", L.sa_llm_open(ctypes.byref(cfg), ctypes.byref(self.e)))
        self.info = TE.Info(ctypes.sizeof(TE.Info))
        self.check("info", L.sa_llm_get_info(self.e, ctypes.byref(self.info)))

    def check(self, what, r, want=0):
        if r != want:
            raise RuntimeError(f"{what}: {TE.STATUS[r]} (wanted {TE.STATUS[want]}): "
                               f"{self.L.sa_llm_last_error(self.e).decode()}")

    def session(self, want=0):
        s = ctypes.c_void_p()
        self.check("session", self.L.sa_llm_session_create(self.e, ctypes.byref(s)), want)
        return s

    def eval(self, s, tokens):
        arr = (ctypes.c_int32 * len(tokens))(*[int(t) for t in tokens])
        out = np.empty(self.info.n_vocab, np.float32)
        self.check(f"eval of {len(tokens)}", self.L.sa_llm_eval(s, arr, len(tokens),
                                                                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))
        return out

    def batch(self, sessions, tokens, want=0):
        ss = (ctypes.c_void_p * len(sessions))(*[s.value for s in sessions])
        arr = (ctypes.c_int32 * len(tokens))(*[int(t) for t in tokens])
        out = np.empty((len(sessions), self.info.n_vocab), np.float32)
        self.check(f"batch of {len(sessions)}", self.L.sa_llm_eval_batch(
            ss, len(sessions), arr, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))), want)
        return out

    def reset(self, s):
        self.check("reset", self.L.sa_llm_reset(s))

    def truncate(self, s, n):
        self.check("truncate", self.L.sa_llm_truncate(s, n))


def sweep(E, a, b, lengths, n, short, rng, n_vocab):
    """S8: decode time against the attention length. Both sessions are extended
    to each length L in turn (prefill of the new tokens), then n steps of each
    alone (main, main_1) and n decode2 steps, each phase truncated back to L
    after. With short > 0 session b stays at `short` tokens (rows at different
    lengths: decodeS's valid per row)."""
    print(f"S8 sweep, {n} steps a phase{'' if not short else f', b at {short} tokens'}:")
    print("  L | main ms | main_1 ms | decode2 ms per step | ms per token | tokens/s vs one sequence")
    E.reset(a)
    E.reset(b)
    have = {0: 0, 1: 0}
    for L in lengths:
        for i, (s, want) in enumerate(((a, L), (b, short or L))):
            if want > have[i]:
                E.eval(s, [int(t) for t in rng.integers(1, n_vocab, want - have[i])])
                have[i] = want
        Z = [int(t) for t in rng.integers(1, n_vocab, n)]

        def timed(step, sessions):
            t1 = time.perf_counter()
            for i in range(n):
                step(i)
            dt = (time.perf_counter() - t1) / n
            for s, h in sessions:
                E.truncate(s, h)
            return dt
        t0 = timed(lambda i: E.eval(a, [Z[i]]), [(a, have[0])])
        t1 = timed(lambda i: E.eval(b, [Z[i]]), [(b, have[1])])
        t2 = timed(lambda i: E.batch([a, b], [Z[i], Z[i]]), [(a, have[0]), (b, have[1])])
        one = (t0 + t1) / 2
        print(f"  {L} | {1e3 * t0:.2f} | {1e3 * t1:.2f} | {1e3 * t2:.2f} | {1e3 * t2 / 2:.2f} | {2 * one / t2:.2f}x",
              flush=True)


def profile(E, a, b, xp, yq, n, rng, n_vocab):
    """S7: the device profile of n main steps and of n decode2 steps."""
    L = E.L
    L.sa_llm_profile_report.argtypes = [ctypes.c_double, ctypes.c_char_p]
    L.sa_llm_profile_totals.argtypes = [ctypes.POINTER(ctypes.c_uint64)] * 3
    mode = os.environ.get("SA_PROFILE")
    print(f"S7 profile, {n} steps each (after prefills of {len(xp)} and {len(yq)}), SA_PROFILE={mode}:")
    Z = [int(t) for t in rng.integers(1, n_vocab, 2 * n)]
    for s, t in ((a, xp), (b, yq)):
        E.reset(s)
        E.eval(s, t)

    def phase(label, step):
        L.sa_llm_profile_reset()
        t1 = time.perf_counter()
        for i in range(n):
            step(i)
        wall = (time.perf_counter() - t1) / n
        nd, cyc, ns = (ctypes.c_uint64() for _ in range(3))
        L.sa_llm_profile_totals(ctypes.byref(nd), ctypes.byref(cyc), ctypes.byref(ns))
        print(f"== {label}: wall {1e3 * wall:.2f} ms per step; {nd.value / n:.1f} "
              f"{'lists' if mode == 'batch' else 'dispatches'}, device {cyc.value / n / 1e3:.0f} k cycles, "
              f"submissions (host) {ns.value / n / 1e6:.2f} ms per step")
        L.sa_llm_profile_report(n, label.encode())

    phase("main", lambda i: E.eval(a, [Z[i]]))
    E.reset(a)
    E.eval(a, xp)
    phase("decode2", lambda i: E.batch([a, b], [Z[n + i], Z[n + i]]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", help="hf_generic --slots 2 export, compiled (sa.vmfb, sa_packed.irpa): staged "
                    "into DIR/slots_bundle")
    ap.add_argument("--bundle", help="a staged bundle (instead of --dir)")
    ap.add_argument("--board", action="store_true", help="on the board (the overlay loaded by the launcher)")
    ap.add_argument("--time", type=int, default=0, help="S6: timed decode steps (0: none)")
    ap.add_argument("--lib", default=TE.HOST_LIB)
    ap.add_argument("--serve", help="sa-llm-server: S1-S5 through it and libsa_llm_remote.so (--lib's default then "
                    "the remote library; protocol 2, several sessions over one connection)")
    ap.add_argument("--prefill", type=int, default=2, help="the export's prefill chunk")
    ap.add_argument("--n-ctx", type=int, default=256)
    ap.add_argument("--pad", type=int, default=16)
    ap.add_argument("--n-vocab", type=int, default=49152)
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--mb", type=int, default=1100)
    ap.add_argument("--steps", type=int, default=4, help="decode2 steps (S3)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--save", help="write the references and the decode2 rows (npz) here: another build's to compare")
    ap.add_argument("--p", type=int, default=37, help="X's prompt (slot 0)")
    ap.add_argument("--q", type=int, default=13, help="Y's prompt (slot 1)")
    ap.add_argument("--profile", type=int, default=0, help="S7: profiled steps of main and of decode2 (0: none)")
    ap.add_argument("--only-profile", action="store_true", help="skip S1-S4 (and S6)")
    ap.add_argument("--sweep", help="S8: comma-separated attention lengths (prompt tokens) to time decode at")
    ap.add_argument("--sweep-short", type=int, default=0, help="S8: session b stays at this many tokens")
    ap.add_argument("--sweep-steps", type=int, default=16)
    ap.add_argument("--trace", help="the simulator's command trace (sa_sim_server.py --trace)")
    args = ap.parse_args()
    if args.bundle:
        bundle = args.bundle
    else:
        bundle = os.path.join(args.dir, "slots_bundle")
        stage(args.dir, bundle, args.prefill, args.n_ctx, args.pad, args.n_vocab)
    rng = np.random.default_rng(args.seed)
    # (prompt lengths: chunks of 2 and a partial one; by default rows in different
    # attention lengths, Y crossing a bucket of 16 in S3: per-row lengths)
    p, q, k = args.p, args.q, args.steps
    X = [int(t) for t in rng.integers(1, args.n_vocab, p + k)]
    Y = [int(t) for t in rng.integers(1, args.n_vocab, q + k)]
    sim = served = None
    endpoint = b"local"
    if args.serve:
        if args.lib == TE.HOST_LIB:
            args.lib = os.path.join(os.path.dirname(TE.HOST_LIB), "libsa_llm_remote.so")
        served = TE.Served(argparse.Namespace(board=args.board, d=args.d, mb=args.mb, serve=args.serve,
                                              bundle=os.path.abspath(bundle)))
        endpoint = served.endpoint.encode()
        print(f"remote: {served.endpoint} (server log {served.log})")
    elif not args.board:
        sim = TE.Sim(args.d, args.mb, ("--trace", args.trace) if args.trace else ())
        os.environ["SA_SIM_SOCKET"] = sim.sock
    t0 = time.time()
    ok = True
    try:
        E = Slots(args.lib, bundle, endpoint)
        print(f"slots: {E.L.sa_llm_n_slots(E.e)}")
        a, b = E.session(), E.session()
        E.session(want=8)                           # S5: BUSY
        E.batch([a, a], [X[0], X[0]], want=1)       # S5: INVALID_ARG

        if not args.only_profile:
            def ref(s, seq):
                out = [E.eval(s, [t]) for t in seq]
                E.reset(s)
                return out
            RX, RY = ref(a, X), ref(a, Y)
            print(f"reference: {len(RX)} + {len(RY)} decode steps on slot 0 ({time.time() - t0:.0f} s)")

            def same(what, got, want):
                nonlocal ok
                eq = got.tobytes() == want.tobytes()
                ok &= eq
                print(f"  {what}: {'bit-exact' if eq else 'DIFFER, max |diff| %.4g' % np.abs(got - want).max()}")
            R1 = ref(b, Y)                                                  # S1
            print("S1 slot 1 alone, decode only:")
            same(f"{len(R1)} steps", np.stack(R1), np.stack(RY))
            print(f"S2 prefill (X {p} tokens on slot 0, Y {q} on slot 1):")
            same("slot 0", E.eval(a, X[:p]), RX[p - 1])
            same("slot 1", E.eval(b, Y[:q]), RY[q - 1])
            print(f"S3 decode2, {k} steps:")
            for t in range(k - 1):
                o = E.batch([a, b], [X[p + t], Y[q + t]])
                same(f"step {t}, row X", o[0], RX[p + t])
                same(f"step {t}, row Y", o[1], RY[q + t])
            # the last step with the sessions in the other order (rows follow the slots, not the argument order)
            o = E.batch([b, a], [Y[q + k - 1], X[p + k - 1]])
            same(f"step {k - 1} (sessions reversed), row Y", o[0], RY[q + k - 1])
            same(f"step {k - 1} (sessions reversed), row X", o[1], RX[p + k - 1])
            if args.save:
                np.savez(args.save, RX=np.stack(RX), RY=np.stack(RY), last=o)
            print("S4 a batch of one session:")
            E.reset(a)
            E.eval(a, X[:p])
            same("slot 0", E.batch([a], [X[p]])[0], RX[p])
            if args.time:
                n = args.time
                Z = [int(t) for t in rng.integers(1, args.n_vocab, 3 * n)]
                print(f"S6 timing, {n} steps each (after prefills of {p} and {q}):")
                E.reset(a)
                E.reset(b)
                E.eval(a, X[:p])
                E.eval(b, Y[:q])
                tm = {}
                t1 = time.perf_counter()
                for i in range(n):
                    E.eval(a, [Z[i]])
                tm["slot 0 alone (main)"] = time.perf_counter() - t1
                t1 = time.perf_counter()
                for i in range(n):
                    E.eval(b, [Z[n + i]])
                tm["slot 1 alone (main_1)"] = time.perf_counter() - t1
                t1 = time.perf_counter()
                for i in range(n):
                    E.batch([a, b], [Z[2 * n + i], Z[2 * n + i]])
                tm["both (decode2)"] = time.perf_counter() - t1
                for name, sec in tm.items():
                    toks = 2 * n if name.startswith("both") else n
                    print(f"  {name}: {1e3 * sec / n:.2f} ms per step, {1e3 * sec / toks:.2f} ms per token")
                one = (tm["slot 0 alone (main)"] + tm["slot 1 alone (main_1)"]) / (2 * n)
                two = tm["both (decode2)"] / n
                print(f"  decode2 step / single step: {two / one:.3f} (two tokens per step: "
                      f"{2 * one / two:.2f}x the tokens per second)")
        if args.profile:
            profile(E, a, b, X[:p], Y[:q], args.profile, rng, args.n_vocab)
        if args.sweep:
            sweep(E, a, b, [int(x) for x in args.sweep.split(",")], args.sweep_steps, args.sweep_short, rng,
                  args.n_vocab)
        E.L.sa_llm_session_destroy(a)
        E.L.sa_llm_session_destroy(b)
        E.L.sa_llm_close(E.e)
    finally:
        if sim:
            sim.done(False)  # (the engine keeps its simulator connection after sa_llm_close: stopped here)
        if served:
            served.stop()
    print(f"slots {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
