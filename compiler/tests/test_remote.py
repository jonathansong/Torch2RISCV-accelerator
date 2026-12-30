#!/usr/bin/env python3
"""The remote engine's tests R2-R7 (integrations/llama_vllm_framework_integration.md
§10.3; R1 is test_llm_engine.py --serve): libsa_llm_remote.so (ctypes) against
sa-llm-server. The references are the remote engine's own results in a clean
session (R1 shows them equal to the local engine's); after progress-only waits,
cancellations, broken connections and reconnections the results must equal
them byte for byte.
    R2  a long prefill with a timeout shorter than the prefill but longer than a
        chunk: the PROGRESS frames keep it alive; shorter than a chunk: DISCONNECTED
    R3  cancelled in the middle of a prefill: CANCELLED, n_past unchanged, then right
    R4  the connection cut (a proxy) in a prefill and after a decode step ran:
        DISCONNECTED, nothing resent; sa_llm_reset connects again, then right;
        the server ran each EVAL once (its log)
    R5  a wrong protocol version, a wrong n_past: refused (raw frames)
    R6  a second client: BUSY, the first goes on
    R7  (--lost, the board) DEVICE_LOST: the server exits, a new launch, the client
        connects again and is right
    R8  protocol 2 (docs/two_sequence_serving_design.md §5.2): an EVAL naming no
        session is refused; a client of this library against a server that speaks
        only protocol 1 (a stand-in answering HELLO as the version 1 server did)
        falls back to it: one slot
    (the client's protocol: 2, or SA_LLM_REMOTE_PROTO=1; two sessions over one
    connection: test_llm_slots.py --serve)
    test_remote.py --bundle build/deploy_hfgen_smollm2c_v314                 (the simulator)
    board (as root, not under the launcher): --board --lib .../libsa_llm_remote.so --serve .../sa-llm-server
        --launch "python3 board_launcher.py --mb MB --" --lost
"""
import argparse
import ctypes
import json
import os
import shlex
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_llm_engine as T  # noqa: E402

HOST_DIR = os.path.join(T.ROOT, "build/iree-v3.14.0/build-sa-host/runtime/plugins/hal/drivers/sa")

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{'  ' + detail if detail else ''}", flush=True)
    if not ok:
        fails.append(name)


class Server:
    """sa-llm-server (under --launch on the board; with its simulator otherwise),
    in its own process group."""

    def __init__(self, args, port):
        self.args, self.port = args, port
        self.fault = os.path.join(tempfile.gettempdir(), f"sa_remote_fault_{os.getpid()}")
        self.log = os.path.join(args.logs, f"server_{port}_{int(time.time() * 1000) % 10 ** 8}.log")
        env = dict(os.environ, SA_FAULT_FILE=self.fault, SA_LLM_SERVER_VERBOSE="1")
        self.sim = None
        if not args.board:
            self.sim = T.Sim(args.d, args.mb)
            env["SA_SIM_SOCKET"] = self.sim.sock
        cmd = shlex.split(args.launch or "") + [args.serve, "--bundle", args.bundle, "--listen", f"127.0.0.1:{port}"]
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=open(self.log, "w"), text=True, env=env,
                                  cwd=args.bundle, start_new_session=True)
        for _ in range(50):
            line = self.p.stdout.readline()
            if not line or "listening" in line:
                break
        if "listening" not in line:
            raise RuntimeError(f"sa-llm-server did not start; see {self.log}")
        threading.Thread(target=lambda: [None for _ in self.p.stdout], daemon=True).start()   # (drain)

    def arm_fault(self, kind):
        with open(self.fault, "w") as f:
            f.write(kind + "\n")

    def evals(self):
        return [ln for ln in open(self.log) if "sa-llm-server: eval of" in ln]

    def stop(self):
        if self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGINT)      # (the launcher and the server)
            try:
                self.p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)
                self.p.wait()
        if self.sim:
            self.sim.done(ok=False)


class Proxy:
    """TCP between the client and the server; cut() makes it close both ends when
    the next bytes come from the server (a PROGRESS in a prefill, the RESULT of a
    decode step that ran)."""

    def __init__(self, target_port):
        self.target = target_port
        self.ls = socket.socket()
        self.ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.ls.bind(("127.0.0.1", 0))
        self.ls.listen(4)
        self.port = self.ls.getsockname()[1]
        self.armed = False
        self.cuts = 0
        threading.Thread(target=self.accept, daemon=True).start()

    def cut(self):
        self.armed = True

    def accept(self):
        while True:
            c, _ = self.ls.accept()
            s = socket.create_connection(("127.0.0.1", self.target))
            pair = {"open": True}
            threading.Thread(target=self.pump, args=(c, s, False, pair), daemon=True).start()
            threading.Thread(target=self.pump, args=(s, c, True, pair), daemon=True).start()

    def pump(self, src, dst, from_server, pair):
        try:
            while pair["open"]:
                b = src.recv(65536)
                if not b:
                    break
                if from_server and self.armed:
                    self.armed = False
                    self.cuts += 1
                    break
                dst.sendall(b)
        except OSError:
            pass
        pair["open"] = False
        for x in (src, dst):
            try:
                x.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            x.close()


def status(eng, r):
    return T.STATUS[r]


def raw_eval(eng, tokens, logits=True):
    arr = (ctypes.c_int32 * len(tokens))(*tokens)
    out = np.empty(eng.info.n_vocab, np.float32) if logits else None
    r = eng.lib.sa_llm_eval(eng.s, arr, len(tokens), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if logits
                            else None)
    return T.STATUS[r], out


def frame(t, payload=b""):
    return struct.pack("<II", len(payload), t) + payload


def read_frame(sock):
    """The next frame other than PROGRESS (type 4)."""
    while True:
        t, p = read_one(sock)
        if t != 4:
            return t, p


def read_one(sock):
    h = b""
    while len(h) < 8:
        b = sock.recv(8 - len(h))
        if not b:
            return None, None
        h += b
    n, t = struct.unpack("<II", h)
    p = b""
    while len(p) < n:
        b = sock.recv(n - len(p))
        if not b:
            return None, None
        p += b
    return t, p


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", default="build/deploy_hfgen_smollm2c_v314")
    ap.add_argument("--lib", default=os.path.join(HOST_DIR, "libsa_llm_remote.so"))
    ap.add_argument("--serve", default=os.path.join(HOST_DIR, "sa-llm-server"))
    ap.add_argument("--launch", default=None, help="the board: the launcher prefix of each server run")
    ap.add_argument("--board", action="store_true")
    ap.add_argument("--lost", action="store_true", help="R7 (the board)")
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--mb", type=int, default=400)
    ap.add_argument("--chunks", type=int, default=6, help="R2: the long prefill's chunks")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--logs", default=tempfile.gettempdir())
    args = ap.parse_args()
    args.bundle = os.path.abspath(args.bundle)
    os.makedirs(args.logs, exist_ok=True)
    man = json.load(open(os.path.join(args.bundle, "manifest.json")))
    V, M = man["n_vocab"], man["prefill_chunk"]
    decode_only = M == 0                        # (no prefill: LONG runs token by token, a PROGRESS per step)
    M = M or man["attention_pad"]
    steps = args.chunks * (M if decode_only else 1)
    port = args.port or 17500 + os.getpid() % 2000
    t_start = time.time()

    srv = Server(args, port)
    proxy = Proxy(port)
    ep = f"tcp://127.0.0.1:{proxy.port}"
    flags = {"cancel_after": None, "t0": 0.0}

    def should_cancel(_):
        return 1 if flags["cancel_after"] is not None and time.time() - flags["t0"] > flags["cancel_after"] else 0
    eng = T.Engine(args.lib, args.bundle, should_cancel, ep)
    rng = np.random.default_rng(args.seed)
    X = [int(t) for t in rng.integers(1000, min(V, 20000), size=args.chunks * M + 8)]
    LONG = X[:args.chunks * M]
    SHORT = X[:20]
    sent = 0                                    # the EVALs this client sent (R4: the server ran each once)

    def ev(tokens, logits=True):
        nonlocal sent
        sent += 1
        return raw_eval(eng, tokens, logits)

    # the references (a clean session)
    t0 = time.time()
    st, ref_long = ev(LONG)
    t_long = time.time() - t0
    eng.reset()
    ev(SHORT, logits=False)
    st2, ref_dec = ev([X[20]])
    eng.reset()
    print(f"references: a prefill of {len(LONG)} ({steps} {'steps' if decode_only else 'chunks'}) in {t_long:.2f} s, a decode step: "
          f"{st}, {st2}", flush=True)
    if (st, st2) != ("OK", "OK"):
        fails.append("references")

    # R2: PROGRESS keeps a long prefill alive; a timeout shorter than a chunk does not
    tmo = int(t_long * 1000 / 3)
    os.environ["SA_LLM_REMOTE_TIMEOUT_MS"] = str(tmo)
    st, got = ev(LONG)
    check(f"R2 a prefill of {t_long:.2f} s with a timeout of {tmo} ms (no frame for that long)",
          st == "OK" and np.array_equal(got, ref_long), st)
    eng.reset()
    tmo = max(1, int(t_long * 1000 / (4 * steps)))
    os.environ["SA_LLM_REMOTE_TIMEOUT_MS"] = str(tmo)
    st, _ = ev(LONG)
    os.environ.pop("SA_LLM_REMOTE_TIMEOUT_MS")
    check(f"R2 a timeout of {tmo} ms, shorter than a chunk: DISCONNECTED", st == "DISCONNECTED", st)
    time.sleep(max(1.0, t_long))                # (the server notices at its next chunk, drops the client)
    r = eng.lib.sa_llm_reset(eng.s)
    st, got = ev(LONG)
    check("R2 then connected again, right", T.STATUS[r] == "OK" and st == "OK" and np.array_equal(got, ref_long),
          f"reset {T.STATUS[r]}, {st}")

    # R3: cancelled in the middle of a prefill
    eng.reset()
    ev(X[:2], logits=False)
    flags.update(cancel_after=t_long / 3, t0=time.time())
    st, _ = ev(X[2:len(LONG)], logits=False)
    flags["cancel_after"] = None
    n_after = eng.n_past()
    st2, got = ev(X[2:len(LONG)])
    check("R3 cancelled in a prefill: CANCELLED, n_past unchanged, then right",
          st == "CANCELLED" and n_after == 2 and st2 == "OK" and np.array_equal(got, ref_long),
          f"{st}, n_past {n_after}, then {st2}")

    # R4: the connection cut in a prefill, and after a decode step ran
    eng.reset()
    n_srv = len(srv.evals())
    n_sent = sent
    proxy.cut()
    st, _ = ev(LONG)
    st_again, _ = ev(SHORT)                     # (not resent, not reconnected: DISCONNECTED)
    sent -= 1                                   # (that one never left)
    time.sleep(max(1.0, t_long))
    r = eng.lib.sa_llm_reset(eng.s)
    st2, got = ev(LONG)
    ok = st == "DISCONNECTED" and st_again == "DISCONNECTED" and T.STATUS[r] == "OK" and st2 == "OK" \
        and np.array_equal(got, ref_long)
    check("R4 cut in a prefill: DISCONNECTED, then connected again and right", ok,
          f"{st}, {st_again}, reset {T.STATUS[r]}, {st2}")
    eng.reset()
    ev(SHORT, logits=False)
    proxy.cut()
    st, _ = ev([X[20]])                         # (it ran; its answer is lost)
    time.sleep(0.5)
    r = eng.lib.sa_llm_reset(eng.s)
    n0 = eng.n_past()
    ev(SHORT, logits=False)
    st2, got = ev([X[20]])
    check("R4 cut after a decode step ran: DISCONNECTED; again from an empty session, right",
          st == "DISCONNECTED" and T.STATUS[r] == "OK" and n0 == 0 and st2 == "OK" and np.array_equal(got, ref_dec),
          f"{st}, reset {T.STATUS[r]} (n_past {n0}), {st2}")
    ran = len(srv.evals()) - n_srv
    check("R4 the server ran each EVAL once", ran == sent - n_sent, f"{ran} run, {sent - n_sent} sent")

    # R6: a second client is refused; the first goes on
    eng2 = ctypes.c_void_p()
    cfg = T.Config(ctypes.sizeof(T.Config), ep.encode(), args.bundle.encode(), T.CANCEL_FN(), None)
    r = eng.lib.sa_llm_open(ctypes.byref(cfg), ctypes.byref(eng2))
    eng.reset()
    st, got = ev(LONG)
    check("R6 a second client: BUSY; the first goes on", T.STATUS[r] == "BUSY" and st == "OK"
          and np.array_equal(got, ref_long), f"{T.STATUS[r]}, {st}")

    # R5: refusals (raw frames; the library's client closed first)
    eng.close()
    time.sleep(0.5)
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(frame(1, struct.pack("<II", 99, 1)))
    t, p = read_frame(s)
    st = T.STATUS[struct.unpack_from("<I", p)[0]] if p else None
    closed = read_frame(s)[0] is None
    s.close()
    check("R5 protocol version 99: INCOMPATIBLE, closed", t == 2 and st == "INCOMPATIBLE" and closed, f"{st}")
    time.sleep(0.2)
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(frame(1, struct.pack("<II", 1, 1)))
    t, p = read_frame(s)
    s.sendall(frame(3, struct.pack("<III", 5, 0, 1) + struct.pack("<i", X[0])))
    t, p = read_frame(s)
    st, n_past = struct.unpack_from("<II", p)
    s.sendall(frame(3, struct.pack("<III", 0, 0, 1) + struct.pack("<i", X[0])))
    t2, p2 = read_frame(s)
    st2, n_past2 = struct.unpack_from("<II", p2)
    s.close()
    check("R5 n_past 5 against the server's 0: refused (INVALID_ARG), not run; then at 0: OK",
          T.STATUS[st] == "INVALID_ARG" and n_past == 0 and T.STATUS[st2] == "OK" and n_past2 == 1,
          f"{T.STATUS[st]} (n_past {n_past}), {T.STATUS[st2]} (n_past {n_past2})")
    time.sleep(0.5)

    # R8: protocol 2 refusals; the fallback to a version 1 server
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(frame(1, struct.pack("<II", 2, 1)))
    t, p = read_frame(s)
    st_h, ver = struct.unpack_from("<II", p)
    slots = struct.unpack_from("<I", p, 24)[0] if len(p) >= 32 else None
    s.sendall(frame(3, struct.pack("<IIII", 0, 0, 0, 1) + struct.pack("<i", X[0])))
    t, p = read_frame(s)
    st = struct.unpack_from("<I", p)[0]
    s.close()
    ex = set(json.load(open(os.path.join(args.bundle, "manifest.json"))).get("exports") or ())
    want = 1 + sum(f"main_{k}" in ex for k in range(1, 8))      # (the bundle's KV cache slots)
    check("R8 protocol 2: HELLO_OK with the slots; an EVAL of no session: refused (INVALID_ARG)",
          T.STATUS[st_h] == "OK" and ver == 2 and slots == want and T.STATUS[st] == "INVALID_ARG",
          f"{T.STATUS[st_h]} v{ver} slots {slots}, {T.STATUS[st]}")
    time.sleep(0.5)
    v1 = socket.socket()
    v1.bind(("127.0.0.1", 0))
    v1.listen(4)
    hellos = []

    def v1_server():
        # (as the version 1 server: protocol 2 refused with version 1, then version 1 accepted)
        for _ in range(2):
            c, _ = v1.accept()
            _t, hp = read_frame(c)
            want = struct.unpack_from("<I", hp)[0]
            hellos.append(want)
            ok = want == 1
            msg = b"" if ok else b"protocol 2 / ABI 1, the server's 1 / 1"
            head = struct.pack("<7I", 0 if ok else 3, 1, V, 256, M, 16, 2) + b"{}"
            c.sendall(frame(2, head + struct.pack("<I", len(msg)) + msg))
            if ok:
                time.sleep(0.5)
            c.close()
    th = threading.Thread(target=v1_server, daemon=True)
    th.start()
    L = ctypes.CDLL(args.lib)
    L.sa_llm_open.argtypes = [ctypes.POINTER(T.Config), ctypes.POINTER(ctypes.c_void_p)]
    L.sa_llm_n_slots.argtypes = [ctypes.c_void_p]
    L.sa_llm_n_slots.restype = ctypes.c_uint32
    L.sa_llm_close.argtypes = [ctypes.c_void_p]
    e1 = ctypes.c_void_p()
    cfg = T.Config(ctypes.sizeof(T.Config), f"tcp://127.0.0.1:{v1.getsockname()[1]}".encode(), args.bundle.encode(),
                   T.CANCEL_FN(), None)
    r = L.sa_llm_open(ctypes.byref(cfg), ctypes.byref(e1))
    n_sl = L.sa_llm_n_slots(e1) if T.STATUS[r] == "OK" else None
    if T.STATUS[r] == "OK":
        L.sa_llm_close(e1)
    th.join(timeout=10)
    v1.close()
    want_hellos = [1] if os.environ.get("SA_LLM_REMOTE_PROTO") == "1" else [2, 1]
    check("R8 a server of protocol 1: the client falls back to it, one slot",
          T.STATUS[r] == "OK" and n_sl == 1 and hellos[:len(want_hellos)] == want_hellos,
          f"{T.STATUS[r]}, HELLOs {hellos}, slots {n_sl}")

    # R7: DEVICE_LOST (the board): the server exits; a new launch; connected again, right
    if args.lost:
        eng = T.Engine(args.lib, args.bundle, None, ep)
        ev(SHORT, logits=False)
        srv.arm_fault("hang")
        t0 = time.time()
        st, _ = ev([X[20]])
        dt = time.time() - t0
        try:
            code = srv.p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            code = None
        check(f"R7 a hung list: DEVICE_LOST after {dt:.1f} s, the server exited ({code})",
              st == "DEVICE_LOST" and code is not None, eng.lib.sa_llm_last_error(eng.e).decode()[:200])
        srv.stop()
        srv = Server(args, port)              # (a new launch: the overlay and rt_fw again)
        t0 = time.time()
        while True:
            r = eng.lib.sa_llm_reset(eng.s)
            if T.STATUS[r] == "OK" or time.time() - t0 > 300:
                break
            time.sleep(2)
        ev(SHORT, logits=False)
        st, got = ev([X[20]])
        check("R7 a new server: connected again, right", T.STATUS[r] == "OK" and st == "OK"
              and np.array_equal(got, ref_dec), f"reset {T.STATUS[r]}, {st}")
        eng.close()

    srv.stop()
    print(f"test_remote: {'FAIL ' + ', '.join(fails) if fails else 'PASS'} ({time.time() - t_start:.0f} s)",
          flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
