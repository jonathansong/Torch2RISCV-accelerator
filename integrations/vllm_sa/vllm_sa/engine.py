"""libsa_llm through ctypes (compiler/runtime/llm/sa_llm.h), and what a bundle or a
sa-llm-server says about itself before an engine is opened. No vLLM imports."""
import ctypes
import functools
import json
import os
import socket
import struct
import time

import numpy as np

ABI_VERSION = 1
PROTO_VERSION = 2     # (sa_llm_proto.h; a server of version 1 is asked again in 1)
MSG_HELLO, MSG_HELLO_OK = 1, 2
STATUS = ("OK", "INVALID_ARG", "CONTEXT_FULL", "INCOMPATIBLE", "DEVICE_ERROR", "DEVICE_LOST", "DISCONNECTED",
          "CANCELLED", "BUSY")
_LIB_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..",
                                         "build/iree-v3.14.0/build-sa-host/runtime/plugins/hal/drivers/sa"))
_CANCEL_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)


class SaError(RuntimeError):
    def __init__(self, what, status, message=""):
        self.status = STATUS[status] if 0 <= status < len(STATUS) else str(status)
        super().__init__(f"{what}: {self.status}{': ' + message if message else ''}")


def log_softmax(x):
    x = x.astype(np.float64)
    top = x.max()
    if not np.isfinite(top):
        return x
    x = x - top
    return x - np.log(np.exp(x).sum())


class _Config(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("endpoint", ctypes.c_char_p), ("bundle_dir", ctypes.c_char_p),
                ("should_cancel", _CANCEL_FN), ("user", ctypes.c_void_p)]


class _Info(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("n_vocab", ctypes.c_uint32), ("n_ctx", ctypes.c_uint32),
                ("prefill_chunk", ctypes.c_uint32), ("attention_pad", ctypes.c_uint32)]


def endpoint():
    return os.environ.get("SA_ENDPOINT") or "local"


def is_remote(ep):
    return ep.startswith("tcp://")


def _recv(sock, n):
    b = bytearray()
    while len(b) < n:
        part = sock.recv(n - len(b))
        if not part:
            raise ConnectionError("sa-llm-server closed the connection")
        b += part
    return bytes(b)


def _hello(ep, timeout, version=None):
    """One HELLO to a sa-llm-server (sa_llm_proto.h): (status, message, manifest, slots)."""
    if version is None:     # (as libsa_llm_remote: SA_LLM_REMOTE_PROTO=1 asks for version 1)
        version = 1 if os.environ.get("SA_LLM_REMOTE_PROTO") == "1" else PROTO_VERSION
    host, port = ep.removeprefix("tcp://").rsplit(":", 1)
    with socket.create_connection((host.strip("[]"), int(port)), timeout=timeout) as s:
        s.sendall(struct.pack("<4I", 8, MSG_HELLO, version, ABI_VERSION))
        length, kind = struct.unpack("<2I", _recv(s, 8))
        if kind != MSG_HELLO_OK or not 32 <= length <= 64 << 20:
            raise ConnectionError(f"{ep} is not a sa-llm-server")
        p = _recv(s, length)
    status, ver = struct.unpack_from("<2I", p)
    if STATUS[status] == "INCOMPATIBLE" and version > 1 and ver == 1:      # (a version 1 server)
        return _hello(ep, timeout, 1)
    h = 32 if status == 0 and ver >= 2 else 28                             # (n_slots: version 2, OK)
    n = struct.unpack_from("<I", p, h - 4)[0]
    m = struct.unpack_from("<I", p, h + n)[0]
    slots = struct.unpack_from("<I", p, 24)[0] if h == 32 else 1
    return status, p[h + 4 + n:h + 4 + n + m].decode(errors="replace"), p[h:h + n], slots


@functools.cache
def manifest():
    """The manifest.json of the configured model: the bundle's, or the server's (one
    short connection, closed before the worker opens its own)."""
    ep = endpoint()
    if not is_remote(ep):
        with open(os.path.join(os.environ["SA_BUNDLE"], "manifest.json")) as f:
            return json.load(f)
    deadline = time.monotonic() + 10
    while True:
        status, message, text, slots = _hello(ep, timeout=30)
        if STATUS[status] != "BUSY" or time.monotonic() > deadline:
            break
        time.sleep(0.5)
    if status:
        raise SaError(f"sa-llm-server at {ep}", status, message)
    man = json.loads(text)
    man["_served_slots"] = slots      # (a version 1 server serves one, whatever the bundle has)
    return man


def n_slots(man):
    """The bundle's KV cache slots (sequences at once): main_1, main_2, .. beside main;
    remote: as many as the server serves."""
    if "_served_slots" in man:
        return man["_served_slots"]
    ex = set(man.get("exports") or ())
    n = 1
    while f"main_{n}" in ex:
        n += 1
    return n


class Engine:
    """One engine with its sessions (`sessions`, at most the bundle's slots; by
    default one). The methods act on session `s`, 0 by default."""

    def __init__(self, ep=None, bundle=None, lib=None, sessions=1):
        self.ep = ep or endpoint()
        self.remote = is_remote(self.ep)
        lib = lib or os.environ.get("SA_LLM_LIB") or os.path.join(
            _LIB_DIR, "libsa_llm_remote.so" if self.remote else "libsa_llm.so")
        self._e, self._s = ctypes.c_void_p(), ctypes.c_void_p()
        L = self._lib = ctypes.CDLL(lib)
        VP, U32 = ctypes.c_void_p, ctypes.c_uint32
        for name, args, res in (
                ("abi_version", [], U32), ("open", [ctypes.POINTER(_Config), ctypes.POINTER(VP)], ctypes.c_int),
                ("get_info", [VP, ctypes.POINTER(_Info)], ctypes.c_int), ("close", [VP], None),
                ("session_create", [VP, ctypes.POINTER(VP)], ctypes.c_int), ("session_destroy", [VP], None),
                ("eval", [VP, VP, U32, VP], ctypes.c_int), ("truncate", [VP, U32], ctypes.c_int),
                ("reset", [VP], ctypes.c_int), ("n_past", [VP], U32), ("last_error", [VP], ctypes.c_char_p),
                ("eval_batch", [VP, U32, VP, VP], ctypes.c_int), ("n_slots", [VP], U32)):
            f = getattr(L, "sa_llm_" + name)
            f.argtypes, f.restype = args, res
        if L.sa_llm_abi_version() != ABI_VERSION:
            raise RuntimeError(f"{lib}: ABI {L.sa_llm_abi_version()}, this plugin's {ABI_VERSION}")
        bundle = "" if self.remote else bundle or os.environ.get("SA_BUNDLE", "")
        self._no_cancel = _CANCEL_FN()
        cfg = _Config(ctypes.sizeof(_Config), self.ep.encode(), bundle.encode(), self._no_cancel, None)
        # (a server takes a moment to see that its last client, e.g. manifest()'s, has gone)
        deadline = time.monotonic() + (10 if self.remote else 0)
        while True:
            status = L.sa_llm_open(ctypes.byref(cfg), ctypes.byref(self._e))
            if status != STATUS.index("BUSY") or time.monotonic() > deadline:
                break
            time.sleep(0.5)
        self._check(f"open {bundle or self.ep}", status)
        info = _Info(ctypes.sizeof(_Info))
        self._check("get_info", L.sa_llm_get_info(self._e, ctypes.byref(info)))
        self.n_vocab, self.n_ctx, self.prefill_chunk = info.n_vocab, info.n_ctx, info.prefill_chunk
        self.n_slots = L.sa_llm_n_slots(self._e)
        if sessions > self.n_slots:
            raise SaError(f"{sessions} sessions on {self.n_slots} slots", STATUS.index("BUSY"))
        self._ss = []
        for _ in range(sessions):
            s = ctypes.c_void_p()
            self._check("session_create", L.sa_llm_session_create(self._e, ctypes.byref(s)))
            self._ss.append(s)
        self._s = self._ss[0]

    def _check(self, what, status):
        if status:
            msg = self._lib.sa_llm_last_error(self._e) if self._e else None
            raise SaError(what, status, (msg or b"").decode(errors="replace"))

    @property
    def n_past(self):
        return self._lib.sa_llm_n_past(self._s)

    def past(self, s=0):
        return self._lib.sa_llm_n_past(self._ss[s])

    def eval(self, tokens, want_logits=True, s=0):
        """Appends the tokens to session s; the last one's logits (float32 [n_vocab]) or None."""
        t = np.asarray(tokens, np.int32)
        out = np.empty(self.n_vocab, np.float32) if want_logits else None
        self._check(f"eval of {len(t)} at {self.past(s)}" + (f" (session {s})" if s else ""),
                    self._lib.sa_llm_eval(self._ss[s], t.ctypes.data, len(t), out.ctypes.data if want_logits else None))
        return out

    def eval_batch(self, sessions, tokens, want_logits=True):
        """One decode token of each of the (distinct) sessions: logits [n, n_vocab] (row i
        sessions[i]'s) or None. With all the slots, one module call (decodeS)."""
        ss = (ctypes.c_void_p * len(sessions))(*[self._ss[s].value for s in sessions])
        t = np.asarray(tokens, np.int32)
        out = np.empty((len(sessions), self.n_vocab), np.float32) if want_logits else None
        self._check(f"batch of sessions {list(sessions)}",
                    self._lib.sa_llm_eval_batch(ss, len(sessions), t.ctypes.data, out.ctypes.data if want_logits else None))
        return out

    def truncate(self, n, s=0):
        self._check(f"truncate to {n}", self._lib.sa_llm_truncate(self._ss[s], n))

    def reset(self, s=0):
        self._check("reset" + (f" (session {s})" if s else ""), self._lib.sa_llm_reset(self._ss[s]))

    def close(self):
        for s in getattr(self, "_ss", ()):
            if s:
                self._lib.sa_llm_session_destroy(s)
        if self._e:
            self._lib.sa_llm_close(self._e)
        self._e, self._s, self._ss = ctypes.c_void_p(), ctypes.c_void_p(), []
