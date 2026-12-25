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
      different positions, the attention length the longer one's): R_X[p-1],
      R_Y[q-1];
  S3  then decode steps of both together (sa_llm_eval_batch: decode2), each
      row: R_X[p+t], R_Y[q+t];
  S4  a batch of one session (not all slots: its own decode step): R_X;
  S5  a third session: BUSY; a session given twice: INVALID_ARG;
  S6  (timing, --time N) N decode steps of each session alone (main, main_1)
      against N decode2 steps of both: the wall time per step and per token.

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

    def __init__(self, lib, bundle):
        self.L = L = ctypes.CDLL(lib)
        vp = ctypes.c_void_p
        L.sa_llm_open.argtypes = [ctypes.POINTER(TE.Config), ctypes.POINTER(vp)]
        L.sa_llm_get_info.argtypes = [vp, ctypes.POINTER(TE.Info)]
        L.sa_llm_session_create.argtypes = [vp, ctypes.POINTER(vp)]
        L.sa_llm_eval.argtypes = [vp, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
        L.sa_llm_eval_batch.argtypes = [ctypes.POINTER(vp), ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32),
                                        ctypes.POINTER(ctypes.c_float)]
        L.sa_llm_reset.argtypes = [vp]
        L.sa_llm_n_slots.argtypes = [vp]
        L.sa_llm_n_slots.restype = ctypes.c_uint32
        L.sa_llm_last_error.argtypes = [vp]
        L.sa_llm_last_error.restype = ctypes.c_char_p
        L.sa_llm_session_destroy.argtypes = [vp]
        L.sa_llm_close.argtypes = [vp]
        self.cb = TE.CANCEL_FN()
        cfg = TE.Config(ctypes.sizeof(TE.Config), b"local", bundle.encode(), self.cb, None)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", help="hf_generic --slots 2 export, compiled (sa.vmfb, sa_packed.irpa): staged "
                    "into DIR/slots_bundle")
    ap.add_argument("--bundle", help="a staged bundle (instead of --dir)")
    ap.add_argument("--board", action="store_true", help="on the board (the overlay loaded by the launcher)")
    ap.add_argument("--time", type=int, default=0, help="S6: timed decode steps (0: none)")
    ap.add_argument("--lib", default=TE.HOST_LIB)
    ap.add_argument("--prefill", type=int, default=2, help="the export's prefill chunk")
    ap.add_argument("--n-ctx", type=int, default=256)
    ap.add_argument("--pad", type=int, default=16)
    ap.add_argument("--n-vocab", type=int, default=49152)
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--mb", type=int, default=1100)
    ap.add_argument("--steps", type=int, default=4, help="decode2 steps (S3)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if args.bundle:
        bundle = args.bundle
    else:
        bundle = os.path.join(args.dir, "slots_bundle")
        stage(args.dir, bundle, args.prefill, args.n_ctx, args.pad, args.n_vocab)
    rng = np.random.default_rng(args.seed)
    p, q, k = 5, 3, args.steps                      # (prompt lengths: chunks of 2 and a partial one)
    X = [int(t) for t in rng.integers(1, args.n_vocab, p + k)]
    Y = [int(t) for t in rng.integers(1, args.n_vocab, q + k)]
    sim = None
    if not args.board:
        sim = TE.Sim(args.d, args.mb)
        os.environ["SA_SIM_SOCKET"] = sim.sock
    t0 = time.time()
    ok = True
    try:
        E = Slots(args.lib, bundle)
        print(f"slots: {E.L.sa_llm_n_slots(E.e)}")
        a, b = E.session(), E.session()
        E.session(want=8)                           # S5: BUSY
        E.batch([a, a], [X[0], X[0]], want=1)       # S5: INVALID_ARG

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
        E.L.sa_llm_session_destroy(a)
        E.L.sa_llm_session_destroy(b)
        E.L.sa_llm_close(E.e)
    finally:
        if sim:
            sim.done(False)  # (the engine keeps its simulator connection after sa_llm_close: stopped here)
    print(f"slots {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
