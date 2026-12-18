#!/usr/bin/env python3
"""manifest.json of a board bundle (integrations/llama_vllm_framework_integration.md
§5): what the framework engine (libsa_llm) and its clients need to know about a
bundle, gathered from the bundle's own files, and the load-time check against it.

    stage_manifest.py write <bundle> [--model <HF dir>]
    stage_manifest.py check <bundle> [--hwh <overlay .hwh>] [--full]

write: the step interface (abi, n_ctx, prefill chunk, attention pad: sa_args.txt),
the logits width (expected_logits.npy), the module's exports (with iree.runtime),
the compile target (the attributes in sa.vmfb; the CAPS bits the executables
need, from their sa-desc-v1 headers), BOS / end tokens (model.json), the window
(board.txt), tokenizer probes (texts and their ids, by the HF tokenizers library:
the reference a framework's own tokenizer, llama.cpp's GGUF vocab included, has
to reproduce), and the files' sizes and SHA-256.

check: the bundle against its manifest; exit 0 if it may be loaded, else 1 with
the reasons. Sizes are always compared, hashes of all but sa_packed.irpa (all
with --full: it is the large one); the target against sa.vmfb and against the
overlay (--hwh, else the bundle's picorv32.hwh: D, GEMV ports, SPAD and ACC
capacity; the CAPS bits are the runtime loader's check); the tokenizer probes
re-encoded (tokenizers if importable, else compiler/frontend/hf_tokenizer.py,
which the board has). It needs only the standard library (plus numpy for the
logits width) so that it runs on the board.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile

FORMAT_VERSION = 1
FILES = ("sa.vmfb", "sa_packed.irpa", "tokenizer.json")
LARGE = ("sa_packed.irpa",)            # hashed by check only with --full
CAPS_CHECKED = 0x03E00000              # DESC, NOTIFY, FPVE, CMDX, GEMV (sa_loader.c)
TARGET_KEYS = ("d", "gemv_ports", "spad_bytes", "acc_bytes", "max_dynamic", "params", "bases", "dyn_fields")
PROBES = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "  two leading spaces,\ttab and\n\nblank line",
    "数字 12345 和中文：你好，世界。",
    "naïve café, Ünïcödé — “quotes” 🙂",
    "def f(x):\n    return x ** 2  # 0.5e-3",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sa_args(bundle):
    """sa_args.txt as the step interface: abi, n_ctx (--valid_len), M (--prefill), pad."""
    a = dict(x.lstrip("-").split("=", 1) for x in open(os.path.join(bundle, "sa_args.txt")).read().split() if "=" in x)
    return {"abi": a.get("abi"), "n_ctx": int(a.get("valid_len", 256)), "prefill_chunk": int(a.get("prefill", 0)),
            "attention_pad": int(a.get("pad", 0))}


def vmfb_target(path):
    """The sa executable target's attributes (in the module's device-target text)
    and the CAPS bits its executables need (the OR over their sa-desc-v1 headers)."""
    z = zipfile.ZipFile(path)
    m = re.search(rb'#hal\.executable\.target<"sa", "sa-desc-v1", \{([^}]*)\}>', z.read("module.fb"))
    if not m:
        raise ValueError(f"{path}: no sa-desc-v1 target")
    t = {k: int(v) for k, v in re.findall(r"(\w+) = (\d+) : i64", m.group(1).decode())}
    caps, version, n = 0, 0, 0
    for name in z.namelist():
        if name.endswith("_sa_desc_v1.bin"):
            h = z.read(name)[:20]
            if h[:8] != b"SADESC1\0":
                raise ValueError(f"{path}: {name} is not sa-desc-v1")
            v, d, c = struct.unpack("<III", h[8:20])
            if d != t.get("d"):
                raise ValueError(f"{path}: {name} has D = {d}, the target {t.get('d')}")
            caps, version, n = caps | c, max(version, v), n + 1
    out = {k: t[k] for k in TARGET_KEYS if k in t}
    out.update(caps_required=caps & CAPS_CHECKED, desc_version=version, executables=n)
    return out


def vmfb_exports(path):
    try:
        import iree.runtime as rt
    except ImportError:
        return None
    m = rt.VmModule.mmap(rt.VmInstance(), path)
    return sorted(f for f in m.function_names if "$" not in f and not f.startswith("__"))


def hwh_unit(path):
    """The sa_unit's parameters in an overlay's hardware handoff."""
    for m in ET.parse(path).getroot().iter("MODULE"):
        if m.get("MODTYPE") == "sa_unit":
            return {p.get("NAME"): p.get("VALUE") for p in m.iter("PARAMETER")}
    raise ValueError(f"{path}: no sa_unit")


def hwh_capacity(path):
    p = hwh_unit(path)
    d = int(p["D"])
    return {"d": d, "gemv": int(p.get("GEMV", 0)), "ports": int(p.get("NPORTS", 0)),
            "spad_bytes": int(p["SPAD_WORDS"]) * d, "acc_bytes": int(p["ACC_WORDS"]) * 4 * d}


def encoder(path):
    """A function text -> ids (no special tokens added) for a tokenizer.json."""
    try:
        import tokenizers
        tok = tokenizers.Tokenizer.from_file(path)
        return "tokenizers", lambda s: tok.encode(s, add_special_tokens=False).ids, tok.get_vocab_size(True)
    except ImportError:
        here = os.path.dirname(os.path.abspath(__file__))
        for d in (os.path.dirname(path), os.path.join(here, "..", "frontend")):
            if os.path.exists(os.path.join(d, "hf_tokenizer.py")):
                sys.path.insert(0, d)
                break
        from hf_tokenizer import BpeTokenizer
        tok = BpeTokenizer(os.path.dirname(path) or ".")
        return "hf_tokenizer", tok.encode, None


def model_id(bundle, model):
    if model:
        return os.path.basename(os.path.normpath(model))
    try:
        cmd = open(os.path.join(bundle, "build_info.txt")).read().split("\ncommand ", 1)[1].split()
        return os.path.basename(os.path.normpath(cmd[cmd.index("--model") + 1]))
    except (OSError, IndexError, ValueError):
        return None


def build(bundle, model=None):
    import numpy as np
    man = {"format_version": FORMAT_VERSION, "model_id": model_id(bundle, model)}
    try:
        man["source_commit"] = open(os.path.join(bundle, "build_info.txt")).readline().split(None, 1)[1].strip()
    except (OSError, IndexError):
        pass
    man.update(sa_args(bundle))
    man["n_vocab"] = int(np.load(os.path.join(bundle, "expected_logits.npy"), mmap_mode="r").shape[-1])
    vmfb = os.path.join(bundle, "sa.vmfb")
    exports = vmfb_exports(vmfb)
    if exports is not None:
        man["exports"] = exports
    man["target"] = vmfb_target(vmfb)
    mj = json.load(open(os.path.join(bundle, "model.json")))
    man["bos_token_id"] = mj.get("bos")
    man["eos_token_ids"] = mj.get("stops", [])
    man["window_mb"] = int(open(os.path.join(bundle, "board.txt")).read().split()[-1])
    how, enc, nv = encoder(os.path.join(bundle, "tokenizer.json"))
    if how != "tokenizers":
        raise SystemExit("write needs the tokenizers library (the reference encoding)")
    man["tokenizer_vocab"] = nv           # (may exceed n_vocab: gemma's tokenizer has an id beyond the logits)
    man["tokenizer_probes"] = [{"text": s, "ids": enc(s)} for s in PROBES]
    if model:
        cfg = json.load(open(os.path.join(model, "config.json")))
        cfg = cfg.get("text_config", cfg)
        if cfg.get("vocab_size") not in (None, man["n_vocab"]):
            raise SystemExit(f"{model}: vocab_size {cfg['vocab_size']}, the logits {man['n_vocab']}")
    man["files"] = {f: {"bytes": os.path.getsize(os.path.join(bundle, f)), "sha256": sha256(os.path.join(bundle, f))}
                    for f in FILES}
    return man


def check(bundle, hwh=None, full=False):
    """The reasons the bundle may not be loaded (empty: it may)."""
    bad = []
    try:
        man = json.load(open(os.path.join(bundle, "manifest.json")))
    except (OSError, ValueError) as e:
        return [f"manifest.json: {e}"]
    if man.get("format_version") != FORMAT_VERSION:
        return [f"manifest.json: format_version {man.get('format_version')}, this checker reads {FORMAT_VERSION}"]
    for f, want in man.get("files", {}).items():
        p = os.path.join(bundle, f)
        if not os.path.exists(p):
            bad.append(f"{f}: missing")
        elif os.path.getsize(p) != want["bytes"]:
            bad.append(f"{f}: {os.path.getsize(p)} bytes, the manifest {want['bytes']}")
        elif (full or f not in LARGE) and sha256(p) != want["sha256"]:
            bad.append(f"{f}: SHA-256 differs from the manifest")
    for k, v in sa_args(bundle).items():
        if man.get(k) != v:
            bad.append(f"sa_args.txt: {k} {v}, the manifest {man.get(k)}")
    t = man["target"]
    try:
        got = vmfb_target(os.path.join(bundle, "sa.vmfb"))
        for k in set(t) | set(got):
            if t.get(k) != got.get(k):
                bad.append(f"sa.vmfb: target {k} {got.get(k)}, the manifest {t.get(k)}")
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        bad.append(f"sa.vmfb: {e}")
    hwh = hwh or os.path.join(bundle, "picorv32.hwh")
    if os.path.exists(hwh):
        try:
            hw = hwh_capacity(hwh)
            if hw["d"] != t["d"]:
                bad.append(f"overlay: D = {hw['d']}, compiled for {t['d']}")
            if t.get("gemv_ports", 0) and not (hw["gemv"] and hw["ports"] == t["gemv_ports"]):
                bad.append(f"overlay: GEMV {hw['gemv']} with {hw['ports']} ports, compiled for {t['gemv_ports']} ports")
            for k in ("spad_bytes", "acc_bytes"):
                if hw[k] < t.get(k, 0):
                    bad.append(f"overlay: {k} {hw[k]}, compiled for {t[k]}")
        except (OSError, ValueError, KeyError, ET.ParseError) as e:
            bad.append(f"{hwh}: {e}")
    else:
        bad.append(f"{hwh}: missing (the overlay's capacity cannot be checked)")
    try:
        _, enc, nv = encoder(os.path.join(bundle, "tokenizer.json"))
        if nv is not None and man.get("tokenizer_vocab") not in (None, nv):
            bad.append(f"tokenizer.json: {nv} tokens, the manifest {man['tokenizer_vocab']}")
        for p in man.get("tokenizer_probes", []):
            ids = enc(p["text"])
            if ids != p["ids"]:
                bad.append(f"tokenizer.json: {p['text']!r} encodes to {ids[:8]}..., the manifest {p['ids'][:8]}...")
            elif any(i >= man["n_vocab"] for i in ids):
                bad.append(f"tokenizer probe {p['text']!r}: an id beyond n_vocab {man['n_vocab']}")
    except (OSError, ValueError, KeyError) as e:
        bad.append(f"tokenizer.json: {e}")
    try:
        mj = json.load(open(os.path.join(bundle, "model.json")))
        if mj.get("bos") != man.get("bos_token_id") or mj.get("stops", []) != man.get("eos_token_ids"):
            bad.append("model.json: BOS / end tokens differ from the manifest")
    except (OSError, ValueError) as e:
        bad.append(f"model.json: {e}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="write <bundle>/manifest.json")
    w.add_argument("bundle")
    w.add_argument("--model", help="the HF model directory (its config's vocab_size is checked against the logits)")
    c = sub.add_parser("check", help="check a bundle against its manifest.json")
    c.add_argument("bundle")
    c.add_argument("--hwh", help="the overlay's hardware handoff (default: the bundle's picorv32.hwh)")
    c.add_argument("--full", action="store_true", help="hash sa_packed.irpa too")
    args = ap.parse_args()
    if args.cmd == "write":
        man = build(args.bundle, args.model)
        with open(os.path.join(args.bundle, "manifest.json"), "w") as f:
            json.dump(man, f, indent=1, ensure_ascii=False)
            f.write("\n")
        t = man["target"]
        print(f"{args.bundle}/manifest.json: {man['model_id']}, n_vocab {man['n_vocab']}, n_ctx {man['n_ctx']}, "
              f"M {man['prefill_chunk']}, D {t['d']}, CAPS {t['caps_required']:#x}, exports {man.get('exports')}")
        return 0
    bad = check(args.bundle, args.hwh, args.full)
    for b in bad:
        print(f"REFUSE {args.bundle}: {b}")
    if not bad:
        print(f"OK {args.bundle}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
