#!/usr/bin/env python3
"""E9 (integrations/llama_vllm_framework_integration.md §10.1): a bundle whose
files, tokenizer or target do not match its manifest.json is refused.

A scratch copy of a bundle (sa_packed.irpa linked, copied only for the cases
that change it) gets a manifest, passes the check, then is broken one way at a
time; each break must be refused with the expected reason, and the original
restored passes again. Also the board's tokenizer (compiler/frontend/hf_tokenizer.py)
against the manifest's probes, the reference encoding.

    compiler/tests/test_manifest.py [--bundle build/deploy_hfgen_smollm2c_v314] [--other build/deploy_hfgen_gemmac_v314]
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "frontend"))
import stage_manifest as sm  # noqa: E402

COPY = ("sa.vmfb", "tokenizer.json", "model.json", "sa_args.txt", "board.txt", "picorv32.hwh", "build_info.txt",
        "expected_logits.npy")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", default="build/deploy_hfgen_smollm2c_v314")
    ap.add_argument("--other", default="build/deploy_hfgen_gemmac_v314", help="another model's bundle (a swapped module)")
    ap.add_argument("--keep", action="store_true", help="keep the scratch bundle")
    args = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="manifest_")
    b = os.path.join(tmp, "bundle")
    os.makedirs(b)
    for f in COPY:
        shutil.copy(os.path.join(args.bundle, f), b)
    irpa = os.path.join(b, "sa_packed.irpa")
    os.symlink(os.path.abspath(os.path.join(args.bundle, "sa_packed.irpa")), irpa)
    with open(os.path.join(b, "manifest.json"), "w") as f:
        json.dump(sm.build(b), f)
    fails = []

    def expect(name, want, full=False, hwh=None):
        bad = sm.check(b, hwh, full)
        wants = (want,) if isinstance(want, str) else want
        ok = (not bad) if want is None else any(w in r for r in bad for w in wants)
        print(f"{'PASS' if ok else 'FAIL'} {name}: {bad or 'accepted'}")
        if not ok:
            fails.append(name)

    def edit(f, fn):
        p = os.path.join(b, f)
        orig = open(p, "rb").read()
        open(p, "wb").write(fn(orig))
        return lambda: open(p, "wb").write(orig)

    expect("untouched", None)
    expect("untouched, --full", None, full=True)

    # the tokenizer: two vocabulary entries swapped (same size: the hash and the probes catch it)
    def swap(raw):
        t = json.loads(raw)
        v = t["model"]["vocab"]
        ids = sm.encoder(os.path.join(args.bundle, "tokenizer.json"))[1]("Hello")
        a = next(k for k, i in v.items() if i == ids[0])
        c = next(k for k, i in v.items() if i == ids[0] + 1)
        v[a], v[c] = v[c], v[a]
        return json.dumps(t, ensure_ascii=False).encode()
    undo = edit("tokenizer.json", swap)
    expect("tokenizer vocabulary changed", "encodes to")
    expect("tokenizer vocabulary changed (file)", ("tokenizer.json: SHA-256", "bytes, the manifest"))
    undo()

    # another model's module
    undo = edit("sa.vmfb", lambda _: open(os.path.join(args.other, "sa.vmfb"), "rb").read())
    expect("module from another bundle", "sa.vmfb:")
    undo()

    # the step interface
    undo = edit("sa_args.txt", lambda r: r.replace(b"--valid_len=", b"--valid_len=1").replace(b"--prefill=16", b"--prefill=32"))
    expect("sa_args.txt n_ctx changed", "n_ctx")
    expect("sa_args.txt prefill chunk changed", "prefill_chunk")
    undo()

    # the end tokens
    undo = edit("model.json", lambda r: json.dumps({**json.loads(r), "stops": [12345]}).encode())
    expect("model.json end tokens changed", "BOS / end tokens")
    undo()

    # the overlay: another array size, a smaller SPAD, fewer GEMV ports, none given
    hwh = os.path.join(b, "picorv32.hwh")
    raw = open(hwh, "rb").read()
    for name, a, c, want in (("overlay D = 8", b'NAME="D" VALUE="16"', b'NAME="D" VALUE="8"', "D = 8"),
                             ("overlay SPAD halved", b'NAME="SPAD_WORDS" VALUE="8192"', b'NAME="SPAD_WORDS" VALUE="4096"',
                              "spad_bytes"),
                             ("overlay 2 GEMV ports", b'NAME="NPORTS" VALUE="4"', b'NAME="NPORTS" VALUE="2"', "ports")):
        if a not in raw:
            print(f"FAIL {name}: {a!r} not in the bundle's hwh")
            fails.append(name)
            continue
        alt = os.path.join(tmp, "alt.hwh")
        open(alt, "wb").write(raw.replace(a, c))
        expect(name, want, hwh=alt)
    os.rename(hwh, hwh + ".off")
    expect("no overlay description", "missing")
    os.rename(hwh + ".off", hwh)

    # the parameters: shorter (always caught), one byte changed (caught with --full)
    os.unlink(irpa)
    with open(os.path.join(args.bundle, "sa_packed.irpa"), "rb") as src, open(irpa, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 24)
    with open(irpa, "r+b") as f:
        f.seek(os.path.getsize(irpa) // 2)
        x = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([x[0] ^ 1]))
    expect("parameters with one byte changed, sizes only", None)
    expect("parameters with one byte changed, --full", "sa_packed.irpa: SHA-256", full=True)
    with open(irpa, "r+b") as f:
        f.truncate(os.path.getsize(irpa) - 4096)
    expect("parameters truncated", "sa_packed.irpa:")

    os.rename(os.path.join(b, "manifest.json"), os.path.join(b, "manifest.off"))
    expect("no manifest", "manifest.json")
    os.rename(os.path.join(b, "manifest.off"), os.path.join(b, "manifest.json"))

    # the board's tokenizer (no tokenizers library there) reproduces the reference
    from hf_tokenizer import BpeTokenizer
    tok = BpeTokenizer(b)
    man = json.load(open(os.path.join(b, "manifest.json")))
    diff = [p["text"] for p in man["tokenizer_probes"] if tok.encode(p["text"]) != p["ids"]]
    print(f"{'PASS' if not diff else 'FAIL'} hf_tokenizer.py on the probes: {diff or 'all equal'}")
    if diff:
        fails.append("hf_tokenizer")

    if args.keep:
        print(f"kept {tmp}")
    else:
        shutil.rmtree(tmp)
    print(f"test_manifest: {'FAIL ' + ', '.join(fails) if fails else 'PASS'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
