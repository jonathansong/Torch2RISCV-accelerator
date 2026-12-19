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
PROTO_VERSION = 1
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


def _hello(ep, timeout):
    """One HELLO to a sa-llm-server (sa_llm_proto.h): (status, message, manifest)."""
    host, port = ep.removeprefix("tcp://").rsplit(":", 1)
    with socket.create_connection((host.strip("[]"), int(port)), timeout=timeout) as s:
        s.sendall(struct.pack("<4I", 8, MSG_HELLO, PROTO_VERSION, ABI_VERSION))
        length, kind = struct.unpack("<2I", _recv(s, 8))
        if kind != MSG_HELLO_OK or not 32 <= length <= 64 << 20:
            raise ConnectionError(f"{ep} is not a sa-llm-server")
        p = _recv(s, length)
    n = struct.unpack_from("<I", p, 24)[0]
    m = struct.unpack_from("<I", p, 28 + n)[0]
    return struct.unpack_from("<I", p)[0], p[32 + n:32 + n + m].decode(errors="replace"), p[28:28 + n]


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
        status, message, text = _hello(ep, timeout=30)
        if STATUS[status] != "BUSY" or time.monotonic() > deadline:
            break
        time.sleep(0.5)
    if status:
        raise SaError(f"sa-llm-server at {ep}", status, message)
    return json.loads(text)


class Engine:
    """One engine with its one session."""

    def __init__(self, ep=None, bundle=None, lib=None):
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
                ("reset", [VP], ctypes.c_int), ("n_past", [VP], U32), ("last_error", [VP], ctypes.c_char_p)):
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
        self._check("session_create", L.sa_llm_session_create(self._e, ctypes.byref(self._s)))

    def _check(self, what, status):
        if status:
            msg = self._lib.sa_llm_last_error(self._e) if self._e else None
            raise SaError(what, status, (msg or b"").decode(errors="replace"))

    @property
    def n_past(self):
        return self._lib.sa_llm_n_past(self._s)

    def eval(self, tokens, want_logits=True):
        """Appends the tokens; the last one's logits (float32 [n_vocab]) or None."""
        t = np.asarray(tokens, np.int32)
        out = np.empty(self.n_vocab, np.float32) if want_logits else None
        self._check(f"eval of {len(t)} at {self.n_past}",
                    self._lib.sa_llm_eval(self._s, t.ctypes.data, len(t), out.ctypes.data if want_logits else None))
        return out

    def truncate(self, n):
        self._check(f"truncate to {n}", self._lib.sa_llm_truncate(self._s, n))

    def reset(self):
        self._check("reset", self._lib.sa_llm_reset(self._s))

    def close(self):
        if self._s:
            self._lib.sa_llm_session_destroy(self._s)
        if self._e:
            self._lib.sa_llm_close(self._e)
        self._e, self._s = ctypes.c_void_p(), ctypes.c_void_p()
