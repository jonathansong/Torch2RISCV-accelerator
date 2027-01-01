#!/usr/bin/env python3
"""Golden corpus of the sa code generator (docs/iree_compiler_plan.md §8.14, C8 R0).

The C8 refactor must not change what the compiler emits: every dispatch of the
corpus compiles to the same sa-desc bytes as when the corpus was recorded.

A dispatch source (iree-compile --iree-hal-dump-executable-sources-to) is
self-contained (its #hal.executable.target carries the target config), and
`iree-compile --compile-mode=hal-executable` on it gives the same bytes as the
whole-model compile (--iree-hal-dump-executable-binaries-to). So the corpus is
the sources alone, copied into compiler/tests/golden/src (the models' build
directories change when they are re-exported), deduplicated by content and flags.

The repository holds the sources, manifest.json and expected.json: for each
dispatch the SHA-256 of its sa-desc bytes and of their canonical disassembly
(canonical(): equal up to the numbering of BASE / PARAM registers). --record also
keeps the bytes in build/golden/exp; where they are present the comparison is byte
by byte and names the first differing byte, otherwise (CI) it uses the hashes.

    python3 compiler/tests/golden.py --record [-j 6]   # (re)record from the cases below
    python3 compiler/tests/golden.py [-j 6] [--case rel_qwen3] [--hashes]   # compare
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
GOLDEN = os.path.join(REPO, "compiler", "tests", "golden")     # src/, manifest.json, expected.json (committed)
EXP = os.path.join(REPO, "build", "golden", "exp")             # the recorded bytes (local, optional)
IREE_BUILD = os.environ.get("IREE_BUILD", os.path.join(os.environ.get("IREE_ROOT", os.path.join(REPO, "build", "iree-v3.14.0")), "build-compiler"))
COMPILE = os.path.join(IREE_BUILD, "tools", "iree-compile")

# (case, the model's sa_sources, extra iree-compile flags)
# Every directory must exist: --record fails otherwise (it used to skip a missing
# one and drop its case from the corpus). Cases whose sources are gone (deleted
# before 2026-10-26) were removed: the hand-written frontend's stories / smollm2
# (M = 8 / 16, ukernels none), qwen3 and k16k (c6), cfg_d16 / cfg_big,
# smollm2_d16 (c55), the 4-port GEMV builds of c6p, and the 2-layer fusion builds
# (ffn_*, attn_*). The release builds below cover the GEMV, the fusions and D = 16.
CASES = [
    ("hf_smollm2_q", "build/hfgen/smollm2_q/sa_sources", []),               # generic frontend (unmodified HF, W8A8)
    # C6.5: decode attention over T in blocks (a KV cache longer than one SPAD_B bank)
    ("gemma_t512", "build/hfgen/gemma_l2_t512/sa_sources", ["--iree-sa-max-dynamic=512"]),
    ("qwen3_t1024", "build/hfgen/qwen3_l2_t1024/sa_sources", ["--iree-sa-max-dynamic=1024"]),
    # C6.5b: row-mode pieces over dynamic-length rows (the attention probabilities at T = 2048)
    ("qwen3_t2048", "build/hfgen/qwen3_l2_t2048lc/sa_sources", ["--iree-sa-max-dynamic=2048"]),
    # native MoE (docs/moe_native_lowering_design.md): tiny-mixtral, 2 layers, decode + prefill rows; expert
    # slices at device-computed offsets (S4), the Top-2 RISC-V only (S5)
    ("moe_mixtral", "build/moe/native/tm/sa_sources", ["--iree-sa-max-dynamic=64"]),
    # Top-8 of 32 experts, k > 2: the experts' down epilogues isolated (Granite-3.1-1B-A400M, 2 layers, §23)
    ("moe_granite", "build/moe/granite/l2/sa_sources", ["--iree-sa-max-dynamic=64"]),
    # v2.3 release (docs/results_v2.3.md §7, build/chunk/bundles_chunk.sh): the four models whole as on the
    # board, D = 16, 4 GEMV ports, every fusion on (SwiGLU, decode attention, prefill chunk), with plan A's
    # rv32 code (--iree-sa-riscv)
    ("rel_smollm2", "build/hfgen/smollm2_lc2048_pcpi_chunk/sa_sources", ["--iree-sa-max-dynamic=2048", "--iree-sa-riscv"]),
    ("rel_gemma", "build/hfgen/gemma_lc512_pcpi_chunk/sa_sources", ["--iree-sa-max-dynamic=512", "--iree-sa-riscv"]),
    ("rel_qwen3", "build/hfgen/qwen3_lc2048_pcpi_chunk/sa_sources", ["--iree-sa-max-dynamic=2048", "--iree-sa-riscv"]),
    ("rel_llama", "build/hfgen/llama_lc2048_pcpi_chunk/sa_sources", ["--iree-sa-max-dynamic=2048", "--iree-sa-riscv"]),
    # v2.4 release (docs/results_v2.4.md): Granite-3.1-1B-A400M, 24 layers, the speed and quality builds
    ("rel_granite24", "build/moe/granite/granite24/sa_sources", ["--iree-sa-max-dynamic=64"]),
    ("rel_granite24q", "build/moe/granite/granite24q/sa_sources", ["--iree-sa-max-dynamic=2048"]),
    # one dispatch per decode MoE layer (docs/moe_small_items_design.md K1, --iree-sa-moe-fuse-experts): the
    # k experts' FFNs, their downs as GEMVs of a local x, the terms summed one at a time; Granite, 2 layers
    ("moe_granite_fused", "build/moe/granite/l2_fused/sa_sources", ["--iree-sa-max-dynamic=64"]),
    # MoE prefill grouped by expert (docs/moe_prefill_design.md G3): the chunk's Top-k with the grouping
    # and its weight column, the gather of the slots' rows, every pair's FFN and down over 2 rows
    # (expert slices at the table's offsets, one scope a pair), the combine reading the records; Granite, 2 layers
    ("moe_granite_g3", "build/moe/granite/l2_g3/sa_sources", ["--iree-sa-max-dynamic=64"]),
    # (the same export at MR = 2 with the row pitch, the board's v3.1 GEMV: the pairs two rows a command)
    ("moe_granite_g3_mr2", "build/moe/granite/l2_g3_mr2/sa_sources", ["--iree-sa-max-dynamic=64"]),
    # the packed K cache (SA_K_PACKED, docs/long_context_attention.md §6): q . K^T on the GEMV unit,
    # the chunk kernel's K blocks without a transpose, the group write; 2 layers, D = 16, 4 ports, MR = 2,
    # row pitch; Qwen3 (G = 2, head_dim 128), SmolLM2 (G = 3, head_dim 64) and Gemma (one KV head:
    # the contraction without the head dimension, two groups a step, G = 4, head_dim 256)
    ("kp_qwen3", "build/kp/qwen3_l2_t2048/sa_sources", ["--iree-sa-max-dynamic=2048"]),
    ("kp_smollm2", "build/kp/smollm2_l2_t2048/sa_sources", ["--iree-sa-max-dynamic=2048"]),
    ("kp_gemma", "build/kp/gemma_l2_t512/sa_sources", ["--iree-sa-max-dynamic=512"]),
    # the full Llama-3.2-1B's attention kernels (decode, prefill chunk) as on the board: MR = 1, rv32 code,
    # G = 4: at T = 2048 the softmax's sum lands within LEN words of ACC's end (a REDUCE through bank 0)
    ("kp_llama_full", "build/kp/llamac_attn/sa_sources", ["--iree-sa-max-dynamic=2048", "--iree-sa-riscv"]),
    # two slots (docs/two_sequence_serving_design.md P2): SmolLM2, 2 layers, decode2 with a valid per row and
    # the packed K cache per slot (kp<l>_s), prefill chunks of 16 on either slot; MR = 2, row pitch
    ("kp_smollm2_s2", "build/kp/smollm2_l2_s2/sa_sources", []),
]


def sa_only(text):
    """The source without the host fallback's other variants (plan §8.15): the
    corpus is the sa code generator's."""
    lines, out, skip = text.split("\n"), [], None
    for l in lines:
        if skip is None and l.lstrip().startswith("hal.executable.variant") and '<"sa"' not in l:
            skip = len(l) - len(l.lstrip())           # its indentation: the variant ends at the same one
            continue
        if skip is not None:
            if l.strip() == "}" and len(l) - len(l.lstrip()) == skip:
                skip = None
            continue
        out.append(l)
    return "\n".join(out)


def canonical(data):
    """The disassembly with each BASE register named by its setup (binding and
    offset) instead of its number: two executables equal here differ only in
    the numbering of the BASE registers (the order the lowering met the DDR
    views), not in what they do."""
    import re
    sys.path.insert(0, os.path.join(REPO, "compiler", "runtime", "tools"))
    import sadesc
    import sadis
    out = []
    _, _, exps = sadesc.read(data)
    for (name, rows, nb, nc, cyc, setup), ext in zip(exps, sadesc.read_ext(data)):
        names = {s[1]: f"<b{s[2]}+c{s[3]}*{s[4]}/{s[5]}+{s[6]}>" for s in setup if s[0] == 0}
        pnames = {s[1]: f"<c{s[3]}*{s[4]}/{s[5]}+{s[6]}>" for s in setup if s[0] != 0}   # setup PARAMs
        ext = dict(ext)
        if "prefix_reg" in ext:                      # (the BASE register the prefix was generated for; unused without one)
            ext["prefix_reg"] = names.get(ext["prefix_reg"], ext["prefix_reg"]) if ext.get("prefix") else None
        out.append(f"{name} {rows.shape[0]} {nb} {nc} {ext}")
        out += sorted(f"setup {names[s[1]]}" if s[0] == 0 else f"setup PARAM {pnames[s[1]]}" for s in setup)
        for i, w in enumerate(rows):
            t = sadis.line(i, w)
            t = re.sub(r"base=(\d+)", lambda m: "base=" + names.get(int(m.group(1)), m.group(1)), t)
            t = re.sub(r"\bBASE(\d+)\b", lambda m: "BASE" + names.get(int(m.group(1)), m.group(1)), t)
            t = re.sub(r"dyn\(f(\d+),p(\d+)", lambda m: f"dyn(f{m.group(1)},p" + pnames.get(int(m.group(2)), m.group(2)), t)
            t = re.sub(r"param=(\d+)", lambda m: "param=" + pnames.get(int(m.group(1)), m.group(1)), t)
            out.append(t)
    # the embedded RISC-V code (--iree-sa-riscv, the MoE Top-k): compared by content, so that a change of the
    # generated rv32 code is a difference (it was ignored before 2026-12-10)
    import struct
    rv = struct.unpack_from("<I", data, 48)[0] if len(data) >= 52 else 0
    for i in range(len(exps) if rv else 0):
        off, size = struct.unpack_from("<II", data, rv + 8 * i)
        out.append(f"rv {exps[i][0]} {size} {hashlib.sha256(data[off:off + size]).hexdigest()[:16]}")
    return "\n".join(out)


def digests(data):
    """[SHA-256 of the bytes, SHA-256 of their canonical disassembly] (expected.json)."""
    return [hashlib.sha256(data).hexdigest(), hashlib.sha256(canonical(data).encode()).hexdigest()]


def key_of(text, flags):
    return hashlib.sha256((" ".join(flags) + "\n" + text).encode()).hexdigest()[:20]


def compile_one(src, flags, out):
    """sa-desc bytes, or None and the error's last lines."""
    r = subprocess.run([COMPILE, src, "--compile-mode=hal-executable", "--iree-hal-target-device=sa", *flags,
                        "-o", out], capture_output=True, text=True, timeout=600)
    if r.returncode:
        return None, "\n".join(r.stderr.strip().splitlines()[-3:])
    with open(out, "rb") as f:
        return f.read(), ""


def run_all(items, jobs, tmp):
    """items: {key: (src, flags)} -> {key: (bytes or None, err)}"""
    res = {}
    with cf.ThreadPoolExecutor(jobs) as ex:
        futs = {ex.submit(compile_one, src, flags, os.path.join(tmp, k + ".sadesc")): k
                for k, (src, flags) in items.items()}
        for i, fu in enumerate(cf.as_completed(futs), 1):
            res[futs[fu]] = fu.result()
            if i % 200 == 0:
                print(f"  {i}/{len(items)}", flush=True)
    return res


def record(args):
    manifest, items = {}, {}
    missing = [(c, d) for c, d, _ in CASES if not os.path.isdir(os.path.join(REPO, d))]
    if missing:                                   # (the corpus is kept: a case is never dropped silently)
        for c, d in missing:
            print(f"{c}: {d} missing", file=sys.stderr)
        print("golden: not recorded; restore the sources or remove the cases from CASES", file=sys.stderr)
        return 1
    for case, d, flags in CASES:
        d = os.path.join(REPO, d)
        entries = []
        for name in sorted(os.listdir(d)):
            text = sa_only(open(os.path.join(d, name)).read())
            k = key_of(text, flags)
            entries.append({"name": name, "key": k})
            items.setdefault(k, (name, text, flags))
        manifest[case] = {"flags": flags, "from": os.path.relpath(d, REPO), "entries": entries}
    shutil.rmtree(os.path.join(GOLDEN, "src"), ignore_errors=True)
    shutil.rmtree(EXP, ignore_errors=True)
    os.makedirs(os.path.join(GOLDEN, "src"))
    os.makedirs(EXP)
    todo = {}
    for k, (name, text, flags) in items.items():
        p = os.path.join(GOLDEN, "src", k + ".mlir")
        with open(p, "w") as f:
            f.write(text)
        todo[k] = (p, flags)
    t0 = time.time()
    res = run_all(todo, args.jobs, EXP)
    errors, expected = {}, {}
    for k, (data, err) in sorted(res.items()):
        if data is None:
            errors[k] = err.replace(REPO + os.sep, "")
        else:
            expected[k] = digests(data)
    with open(os.path.join(GOLDEN, "manifest.json"), "w") as f:
        json.dump({"cases": manifest, "errors": errors}, f, indent=1)
    with open(os.path.join(GOLDEN, "expected.json"), "w") as f:
        json.dump(expected, f, indent=0, sort_keys=True)
    n = sum(len(c["entries"]) for c in manifest.values())
    print(f"recorded {len(todo)} unique dispatches ({n} in {len(manifest)} cases, {len(errors)} fail to compile) "
          f"in {time.time() - t0:.0f} s -> {os.path.relpath(GOLDEN, REPO)}")
    return 0


def compare(args):
    mf = json.load(open(os.path.join(GOLDEN, "manifest.json")))
    expected = json.load(open(os.path.join(GOLDEN, "expected.json")))
    cases = {c: v for c, v in mf["cases"].items() if not args.case or c in args.case}
    keys = sorted({e["key"] for v in cases.values() for e in v["entries"]})
    flags = {e["key"]: v["flags"] for v in cases.values() for e in v["entries"]}
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="sa_golden_") as tmp:
        res = run_all({k: (os.path.join(GOLDEN, "src", k + ".mlir"), flags[k]) for k in keys}, args.jobs, tmp)
    bad, renamed = {}, set()
    for k in keys:
        data, err = res[k]
        if k in mf["errors"]:
            if data is not None:
                bad[k] = "compiles now (failed when recorded)"
            continue
        if data is None:
            bad[k] = "fails to compile: " + err
            continue
        exp = os.path.join(EXP, k + ".sadesc")
        if not args.hashes and os.path.exists(exp):
            with open(exp, "rb") as f:
                want = f.read()
            if digests(want) != expected[k]:
                bad[k] = f"build/golden/exp/{k}.sadesc does not match expected.json (record again)"
                continue
            if data != want:
                if canonical(data) == canonical(want):
                    renamed.add(k)
                    continue
                at = next((i for i, (a, b) in enumerate(zip(data, want)) if a != b), min(len(data), len(want)))
                bad[k] = f"differs ({len(data)} vs {len(want)} bytes, first at byte {at})"
        else:
            got = hashlib.sha256(data).hexdigest()
            if got != expected[k][0]:
                if hashlib.sha256(canonical(data).encode()).hexdigest() == expected[k][1]:
                    renamed.add(k)
                    continue
                bad[k] = f"differs ({len(data)} bytes, sha256 {got[:16]}, recorded {expected[k][0][:16]})"
    for c, v in cases.items():
        ks = [e for e in v["entries"] if e["key"] in bad]
        nr = sum(e["key"] in renamed for e in v["entries"])
        print(f"{c}: {len(v['entries']) - len(ks)}/{len(v['entries'])} identical"
              + (f" ({nr} up to the numbering of BASE / PARAM registers)" if nr else ""))
        for e in ks[:args.show]:
            print(f"  {e['name']} [{e['key']}]: {bad[e['key']]}")
        if len(ks) > args.show:
            print(f"  ... {len(ks) - args.show} more")
    print(f"{len(keys)} unique dispatches in {time.time() - t0:.0f} s: "
          + ("golden corpus IDENTICAL" if not bad else f"{len(bad)} DIFFER")
          + (f" ({len(renamed)} up to the numbering of BASE / PARAM registers)" if renamed else ""))
    print("golden PASS" if not bad else "golden FAIL")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--record", action="store_true", help="record the corpus from CASES (replaces compiler/tests/golden/src, expected.json and build/golden/exp)")
    ap.add_argument("--case", action="append", help="compare only these cases")
    ap.add_argument("-j", "--jobs", type=int, default=6)
    ap.add_argument("--show", type=int, default=10, help="differing dispatches listed per case")
    ap.add_argument("--hashes", action="store_true", help="compare with expected.json even where build/golden/exp has the bytes")
    args = ap.parse_args()
    return record(args) if args.record else compare(args)


if __name__ == "__main__":
    sys.exit(main())
