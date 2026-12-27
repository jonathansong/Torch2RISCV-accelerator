"""Plan B over two sequences on the board (docs/riscv_backend_design.md §7.3):
the PicoRV32 runs the decode loop of decodeS (one token of each of S
sequences per step, the two-row GEMV) instead of the ARM.

A bundle exported with hf_generic --slots 2 (decode2) plus argmax.vmfb (the
block maxima of one row's logits), argmax2.vmfb (of both rows'), rt_fw.bin
version 8 (RVS_T_ROWS), an sa-llm-run with --slot_tokens, board_launcher.py and
driver/pynq_matmul.py.

1. Each prompt alone on the ARM's loop (main): the references.
2. Prompt A alone on the core's loop (main, --rvsched).
3. Both prompts, decode2 steps on the ARM's loop (sa_llm_eval_batch).
4. Both prompts, decode2 steps on the core's loop (--slot_tokens --rvsched).
Every run's tokens must equal the references (decodeS is bit-exact with one
sequence at a time); the time per step of each.

    python3 board_rvsched_rows.py [--gen 64] [--a 1,2,3] [--b 4,5,6]
Writes rvsched_rows_board.json.
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import board_launcher as BL  # noqa: E402


def run(env, extra, argmax, gen, tokens=None, slot_tokens=None, rvsched=False):
    cmd = [os.path.join(HERE, "sa-llm-run"), "--device=sa", f"--module={HERE}/{argmax}", f"--module={HERE}/sa.vmfb",
           f"--parameters=model={HERE}/sa_packed.irpa", f"--generate={gen}"] + extra
    cmd += [f"--slot_tokens={slot_tokens}"] if slot_tokens else [f"--tokens={tokens}"]
    cmd += ["--rvsched"] if rvsched else []
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(env, SA_STATS="1"))
    if r.returncode:
        raise SystemExit(f"sa-llm-run failed ({r.returncode}): {' '.join(cmd[5:])}\n{r.stdout[-2000:]}\n"
                         f"{r.stderr[-3000:]}")
    out = r.stdout
    rows = {}
    for line in out.splitlines():
        m = re.match(r"tokens(?:\[(\d+)\])?:(.*)", line)
        if m:
            rows[int(m.group(1) or 0)] = [int(t) for t in m.group(2).split()]
    res = {"rows": rows, "stderr": [l for l in r.stderr.splitlines() if l.startswith(("sa:", "rvsched:"))]}
    for pat in (r"rvsched: (\d+) decode\d* steps on the RISC-V core, ([\d.]+) ms per step .*core ([\d.]+) ms per "
                r"step, its lists ([\d.]+) ms",
                r"host: (\d+) decode\d+ steps, ([\d.]+) ms per step",
                r"(\d+) steps, ([\d.]+) ms per step"):
        m = re.search(pat, out)
        if m:
            res.update(steps=int(m.group(1)), ms_per_step=float(m.group(2)))
            if m.lastindex >= 4:
                res.update(core_ms=float(m.group(3)), lists_ms=float(m.group(4)))
            break
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--a", default="1,450,6864,315,9822,374")
    ap.add_argument("--b", default="1,791,1176,315,279,1938,8106,374,8173")
    args = ap.parse_args()
    mb = int(open(os.path.join(HERE, "board.txt")).read().split()[-1])
    extra = [a for a in open(os.path.join(HERE, "sa_args.txt")).read().split() if not a.startswith("--prefill")]
    mm, buf, env = BL.start(os.path.join(HERE, "picorv32.bit"), os.path.join(HERE, "rt_fw.bin"), mb=mb, ring=16)
    out, ok = {}, True
    try:
        ref_a = run(env, extra, "argmax.vmfb", args.gen, tokens=args.a)
        ref_b = run(env, extra, "argmax.vmfb", args.gen, tokens=args.b)
        core1 = run(env, extra, "argmax.vmfb", args.gen, tokens=args.a, rvsched=True)
        arm2 = run(env, extra, "argmax2.vmfb", args.gen, slot_tokens=f"{args.a};{args.b}")
        core2 = run(env, extra, "argmax2.vmfb", args.gen, slot_tokens=f"{args.a};{args.b}", rvsched=True)
        want = [ref_a["rows"][0], ref_b["rows"][0]]
        checks = {
            "one sequence, core = ARM": core1["rows"][0] == want[0],
            "decode2 on the ARM = each alone": [arm2["rows"].get(r) for r in (0, 1)] == want,
            "decode2 on the core = each alone": [core2["rows"].get(r) for r in (0, 1)] == want,
        }
        for k, v in checks.items():
            print(f"{k}: {'identical' if v else 'DIFFERENT'}")
            ok &= v
        for name, r, n in (("ARM, one sequence (A)", ref_a, 1), ("core, one sequence (A)", core1, 1),
                           ("ARM, decode2", arm2, 2), ("core, decode2", core2, 2)):
            extra_t = f" (core {r['core_ms']} ms, its lists {r['lists_ms']} ms)" if "core_ms" in r else ""
            print(f"{name}: {r.get('steps')} steps, {r.get('ms_per_step')} ms per step, "
                  f"{n * 1e3 / r['ms_per_step'] if r.get('ms_per_step') else 0:.2f} tokens/s{extra_t}")
        for l in core2["stderr"]:
            if l.startswith("rvsched:"):
                print("   " + l)
        out = {"checks": checks, "ref_a": ref_a, "ref_b": ref_b, "core1": core1, "arm2": arm2, "core2": core2}
    finally:
        BL.stop(mm, buf)
    with open(os.path.join(HERE, "rvsched_rows_board.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("rvsched rows", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
