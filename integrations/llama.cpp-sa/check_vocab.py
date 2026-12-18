#!/usr/bin/env python3
"""S0 experiment (integrations/llama_vllm_framework_integration.md §13 item 1):
a vocabulary-only GGUF against a bundle's manifest.json, through llama.cpp
(vocab_probe): the probes' ids, the vocabulary size against the logits, BOS and
the end tokens, and whether a llama_context can be created from it.

    check_vocab.py --probe build/llama.cpp-host/vocab_probe --gguf build/gguf_vocab/X.gguf --bundle build/deploy_...
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--probe", required=True, help="the vocab_probe binary")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--bundle", required=True)
    args = ap.parse_args()
    man = json.load(open(os.path.join(args.bundle, "manifest.json")))
    with tempfile.NamedTemporaryFile("wb", suffix=".probes", delete=False) as f:
        f.write(b"\0".join(p["text"].encode() for p in man["tokenizer_probes"]))
    r = subprocess.run([args.probe, args.gguf, f.name], capture_output=True, text=True)
    os.unlink(f.name)
    if r.returncode:
        print(r.stdout, r.stderr)
        return 1
    lines = r.stdout.splitlines()
    info = dict(kv.split("=") for kv in lines[0].split()[1:])
    eog = [int(x) for x in lines[1].split()[1:]]
    probes = {int(ln.split()[1]): [int(x) for x in ln.split()[2:]] for ln in lines if ln.startswith("probe ")}
    ctx = [ln for ln in lines if ln.startswith("context ")]
    name = os.path.basename(args.bundle)
    bad = []
    for i, p in enumerate(man["tokenizer_probes"]):
        if probes.get(i) != p["ids"]:
            bad.append(f"probe {p['text']!r}: llama.cpp {probes.get(i)}, the manifest {p['ids']}")
    n = int(info["n_tokens"])
    if n != man["n_vocab"]:
        bad.append(f"vocabulary {n} tokens, the logits {man['n_vocab']} "
                   f"({'pad the logits' if n > man['n_vocab'] else 'cut the logits'} to {n})")
    if man["bos_token_id"] is not None and (int(info["bos"]) != man["bos_token_id"] or info["add_bos"] != "1"):
        bad.append(f"BOS: llama.cpp {info['bos']} (add_bos {info['add_bos']}), the manifest {man['bos_token_id']}")
    if man["bos_token_id"] is None and info["add_bos"] == "1":
        bad.append(f"llama.cpp adds BOS {info['bos']}, the HF tokenizer adds none")
    missing = [e for e in man["eos_token_ids"] if e not in eog]
    if missing:
        bad.append(f"end tokens {missing} not end-of-generation in llama.cpp (its: {eog})")
    for b in bad:
        print(f"DIFF {name}: {b}")
    print(f"{name}: {len(man['tokenizer_probes']) - sum(b.startswith('probe') for b in bad)}/"
          f"{len(man['tokenizer_probes'])} probes equal; vocab {n}, logits {man['n_vocab']}; "
          f"template {info['template']}; eog {eog}; {'; '.join(c[8:] for c in ctx)}")
    return 1 if any(b.startswith("probe") for b in bad) else 0


if __name__ == "__main__":
    sys.exit(main())
