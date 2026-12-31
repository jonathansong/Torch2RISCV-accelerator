#!/usr/bin/env python3
"""S1 of docs/moe_native_lowering_design.md: hf_generic's W8A8 Mixtral MoE block
(QMixtralMoe) against transformers' fp32 model.

  synthetic (default): a random 2-layer Mixtral (E=4, H=64, I=128):
    - block: Top-2 ids equal to HF's where the routing is clear (2nd vs 3rd
      logit apart), output within the W8A8 error; rows (prefill): the
      all-experts form byte-equal with row by row (check_rows);
    - export (hf_generic.export, decode + a 16-token prefill): no softmax op,
      the Top-2 over the padded [1, 16] scores (no sliced scores);
  --model DIR: a Mixtral-style checkpoint (build/llm_cache/TitanML-tiny-mixtral;
    Granite MoE: --layers 2 of build/llm_cache/granite-3.1-1b-a400m-base):
    decode of --tokens on the host, the W8A8 model (SaDecoder: int8 KV cache,
    sa attention, QLinear, QMixtralMoe) against HF fp32: the top token, and
    every layer's expert ids where HF's routing is clear (check_model);
    --check-rows: each layer's prefill form (all experts, then the gather)
    byte-equal with row by row, on the layer's own hidden states (HF fp32 on
    --tokens) and on random rows (docs/moe_prefill_design.md G1).

  --model DIR --export OUT: also export that W8A8 model (decode + a 16-token
    prefill) to OUT for compile_sa.sh, the KV scales calibrated on --tokens.

    python3 compiler/tests/test_hf_moe.py [--model DIR [--layers N]] [--export DIR]
"""
import argparse
import gc
import os
import re
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "frontend"))
import hf_generic as hg  # noqa: E402


def synthetic_model(seed=0):
    from transformers import MixtralConfig, MixtralForCausalLM
    torch.manual_seed(seed)
    cfg = MixtralConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, num_local_experts=4,
                        num_experts_per_tok=2, max_position_embeddings=256, tie_word_embeddings=False)
    m = MixtralForCausalLM(cfg).eval()
    with torch.no_grad():                    # routing spread out: the default init's logits are ~0
        for layer in m.model.layers:
            layer.mlp.gate.weight.normal_(0.0, 0.5)
    return m


def sa_decoder(m, max_len, calib_tokens):
    """hf_generic.load(quant, rope, attn) on a model in memory, the KV scales
    calibrated on token ids (the checkpoints here have no tokenizer)."""
    hg.rope_rewrite(m, max_len)
    hg.norm_rewrite(m)
    hg.act_rewrite(m)
    kv = hg.calibrate_kv(m, calib_tokens, max_len)
    n = hg.quantize(m)
    print(f"  quantize: {n}")
    return hg.SaDecoder(m, max_len, kv)


def moe_block(layer):
    """A decoder layer's sparse MoE block (Mixtral: mlp, Granite MoE: block_sparse_moe)."""
    return layer.mlp if hasattr(layer, "mlp") else layer.block_sparse_moe


def router_of(block):
    return block.gate if hasattr(getattr(block, "gate", None), "weight") else block.router


def router_out(router, out):
    """A router's forward output -> (logits, ids): Mixtral's (logits, weights, ids),
    Granite MoE's (ids, weights, logits)."""
    return (out[2], out[0]) if type(router).__name__ == "GraniteMoeTopKRouter" else (out[0], out[2])


def hf_router_ids(block, x):
    r = router_of(block)
    return router_out(r, r(x.reshape(-1, x.shape[-1])))[1]


def check_block():
    """QMixtralMoe against MixtralSparseMoeBlock on random rows."""
    m = synthetic_model()
    block = m.model.layers[0].mlp
    q = hg.QMixtralMoe(block)
    torch.manual_seed(1)
    x = torch.randn(64, 1, block.gate.weight.shape[1])
    clear = agree = 0
    errs = []
    with torch.no_grad():
        for r in range(x.shape[0]):
            xr = x[r]
            logits = xr @ block.gate.weight.t()
            top = torch.sort(logits[0], descending=True).values
            _, ids, w = q.route(xr)
            want = hf_router_ids(block, xr)[0]
            assert abs(float(w.sum()) - 1.0) < 1e-6
            if float(top[1] - top[2]) > 0.05 * float(top[0].abs() + 1):
                clear += 1
                agree += sorted(ids[0].tolist()) == sorted(want.tolist())
                y, ref = q(xr[None]), block(xr[None])
                errs.append(float((y - ref).norm() / ref.norm()))
        check_rows(q, x[:, 0], "synthetic block 0")
    print(f"block: ids agree with HF on {agree}/{clear} clearly routed rows, "
          f"output rel L2 vs HF fp32 mean {np.mean(errs):.4f} max {np.max(errs):.4f}")
    assert clear >= 32 and agree == clear, "Top-2 ids differ from HF's"
    assert np.max(errs) < 0.08, "W8A8 output error beyond 8%"


def rows_forms(q, x):
    """(all experts then the gather, row by row) of rows x [M, H]"""
    saved = hg.MOE_PREFILL
    try:
        out = []
        for form in ("all", "rows"):
            hg.MOE_PREFILL = form
            out.append(q(x[None])[0])
        return out
    finally:
        hg.MOE_PREFILL = saved


def check_rows(q, x, what, chunk=16):
    """The prefill form against row by row, byte for byte, on chunks of rows of x [N, H]."""
    n = 0
    for c in range(0, x.shape[0] - 1, chunk):
        a, b = rows_forms(q, x[c:c + chunk])
        assert a.dtype == b.dtype == torch.float32 and a.shape == b.shape
        if not np.array_equal(a.numpy().view(np.int32), b.numpy().view(np.int32)):
            bad = int((a.numpy().view(np.int32) != b.numpy().view(np.int32)).sum())
            raise AssertionError(f"{what}: rows {c}..: the all-experts form differs from row by row in {bad} values")
        n += a.shape[0]
    return n


def check_model_rows(model_dir, tokens, layers=None, chunk=16, seed=0):
    """--check-rows: each MoE layer's QMixtralMoe, prefill form against row by row
    (byte-equal), on its own inputs from HF fp32 on the tokens, and on random rows
    of the same RMS."""
    m = hg.hf_model(model_dir, layers)
    blocks = [moe_block(layer) for layer in m.model.layers]
    seen = {}
    hooks = [b.register_forward_pre_hook(lambda mod, a, i=i: seen.__setitem__(i, a[0].detach().reshape(-1, a[0].shape[-1])))
             for i, b in enumerate(blocks)]
    m(torch.tensor([tokens]))
    for h in hooks:
        h.remove()
    torch.manual_seed(seed)
    total = 0
    for i, b in enumerate(blocks):
        q = hg.QMixtralMoe(b)
        x = seen[i].float()
        total += check_rows(q, x, f"layer {i}", chunk)
        r = torch.randn(2 * chunk, x.shape[1]) * x.pow(2).mean().sqrt()
        total += check_rows(q, r, f"layer {i} (random)", chunk)
    print(f"rows: {len(blocks)} layers, {total} rows in chunks of {chunk}: the all-experts form byte-equal with row by row")


def check_export(out):
    """Export the synthetic model; the MoE graph has the forms the SA compiler
    takes (§11.1): no softmax op, Top-2 over [1, 16] scores."""
    m = synthetic_model()
    w = sa_decoder(m, 64, list(range(1, 33)))
    mlir, _ = hg.export(w, out, prefill=16)
    text = open(mlir).read()
    softmax = len(re.findall(r"aten\._?softmax", text))
    sorts = re.findall(r"torch\.aten\.(?:sort|topk)\b[^\n]*", text)
    # the input's type: the first after the colon
    shapes = sorted({re.search(r": !torch\.vtensor<\[([0-9,]+)\],f32>", line).group(1) for line in sorts})
    print(f"export: {mlir}: softmax ops {softmax}, Top-2 ops {len(sorts)} over f32 {shapes}")
    assert softmax == 0, "a softmax op left (linalg.softmax: host)"
    # decode: 2 layers x 1 row; prefill / prefill_kv: 2 layers, one Top-2 over the 16
    # rows in the all-experts form (docs/moe_prefill_design.md G2), 16 of one row else
    per = 1 if hg.MOE_PREFILL != "rows" and not hg.MOE_ROUTE_ROWS else 16
    want = {"1", "1" if per == 16 else "16"}
    assert len(sorts) == 2 * (1 + per + per) and {sh.split(",")[0] for sh in shapes} == want, \
        f"expected {2 * (1 + 2 * per)} Top-2 over {sorted(want)}, got {len(sorts)} over {shapes}"
    assert {sh.split(",")[1] for sh in shapes} == {str(hg.ROUTER_PAD)}, f"Top-2 not over the padded scores: {shapes}"


MARGIN = 0.05     # HF's 2nd vs 3rd router logit: closer, a W8A8 model may pick either (reported, not checked)


def check_model(model_dir, tokens, max_len=64, layers=None, hf_reported=False):
    """Top tokens equal to HF fp32's; expert ids equal where HF's routing is
    clear (MARGIN); and on the W8A8 model's own hidden states, its W8A8 router
    picks the ids an fp32 router would (the router's quantization alone). HF
    runs first: hf_generic's rewrites patch shared transformers functions."""
    torch.set_grad_enabled(False)
    ref = hg.hf_model(model_dir, layers)
    ref_logits_l = []          # [layer] -> router logits [T, E] (one call over all the tokens)
    hooks = [router_of(moe_block(layer)).register_forward_hook(
                 lambda mod, i, o: ref_logits_l.append(router_out(mod, o)[0].clone()))
             for layer in ref.model.layers]
    ref_logits = ref(torch.tensor([tokens])).logits[0]
    for h in hooks:
        h.remove()
    del ref

    m = hg.hf_model(model_dir, layers)
    fp32_router = [router_of(moe_block(layer)).weight.detach().clone() for layer in m.model.layers]
    k = router_of(moe_block(m.model.layers[0])).top_k
    w = sa_decoder(m, max_len, tokens)
    steps = []                 # per call of a block: (layer, W8A8 ids, fp32-router ids on the same x)
    for L, layer in enumerate(m.model.layers):
        mod = moe_block(layer)
        def route(x, route=mod.route, L=L):
            r = route(x)
            v, f = torch.topk((x @ fp32_router[L].t())[0], k + 1)
            steps.append((L, r[1][0].tolist(), f[:k].tolist(), float(v[k - 1] - v[k])))
            return r
        mod.route = route
    L = len(m.model.layers)
    tok_ok = ids_ok = router_ok = True
    near = []
    for p, t in enumerate(tokens):
        lg = w(torch.tensor([[t]]), torch.tensor([[p]]))[0, -1]
        r = ref_logits[p]
        tok_ok &= int(lg.argmax()) == int(r.argmax())
        line = []
        for l, got, fp, fgap in steps[-L:]:
            v, i = torch.sort(ref_logits_l[l][p], descending=True)
            want, gap = i[:k].tolist(), float(v[k - 1] - v[k])
            same = sorted(got) == sorted(want)
            if fgap > MARGIN:                  # (the fp32 router's own near ties: either way)
                router_ok &= sorted(got) == sorted(fp)
            if gap > MARGIN:
                ids_ok &= same
            elif not same:
                near.append(f"L{l} pos {p}: {got} vs HF {want} (HF gap {gap:.4f})")
            line.append(f"L{l} {got}{'' if same else ' HF ' + str(want)}")
        print(f"  pos {p} token {t}: top {int(lg.argmax())} (HF {int(r.argmax())}), "
              f"logit rel L2 {float((lg - r).norm() / r.norm()):.4f}, experts: {'; '.join(line)}")
    for n in near:
        print(f"  near tie, differs: {n}")
    # (a truncated model's logits are nearly flat: its top token is reported, not checked; with
    # --hf-reported both comparisons with HF fp32 are: a trained model's W8A8 top token differs from
    # fp32's at ~10% of positions, and its hidden states' error, largest at the first position,
    # changes the experts of deeper layers; the router's own check stays)
    assert tok_ok or layers or hf_reported, "top tokens differ from HF"
    assert ids_ok or hf_reported, f"expert ids differ from HF where its routing is clear (gap > {MARGIN})"
    assert router_ok, "the W8A8 router picks other ids than an fp32 router on the same hidden state (clear gap)"
    print(f"model: {model_dir}: {len(tokens)} steps: top tokens {'equal to HF fp32' if tok_ok else 'reported'}; "
          f"expert ids {'equal' if ids_ok else 'reported'} where "
          f"HF's gap > {MARGIN}; W8A8 router = fp32 router on the same hidden states where its gap > {MARGIN}")


def export_model(model_dir, tokens, out, max_len=64, prefill=16, layers=None, kv_channel="", kv_calib=None):
    """prefill 0: decode only (a large MoE's prefill rows, one at a time with each row's k experts,
    make a traced graph past 10 GB at Granite's 24 layers; M6 groups them). kv_calib (FILE:TOKENS) /
    kv_channel: the KV scales as the dense models' bundles (hf_generic.load: text from FILE, per
    channel K), not on the token ids (a bundle for quality, docs/moe_native_lowering_design.md §25)."""
    if kv_calib or kv_channel:
        w = hg.load(model_dir, max_len, quant=True, rope=True, attn=True, layers=layers, kv_channel=kv_channel,
                    kv_calib=hg.kv_calib_arg(kv_calib))
        hg.export(w, out, prefill=prefill)
        return
    m = hg.hf_model(model_dir, layers)
    hg.export(sa_decoder(m, max_len, tokens), out, prefill=prefill)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", help="a Mixtral checkpoint directory")
    ap.add_argument("--tokens", default="1,42,43", help="token ids for --model")
    ap.add_argument("--layers", type=int, help="--model: only its first N layers")
    ap.add_argument("--prefill", type=int, default=16, help="--export: the prefill chunk's rows (0: decode only)")
    ap.add_argument("--max-len", type=int, default=64, help="--export: the KV cache's length")
    ap.add_argument("--kv-channel", default="", help="--export: k / v / kv per cache channel (hf_generic.calibrate_kv)")
    ap.add_argument("--kv-calib", help="--export: FILE[:TOKENS] text for the KV scales (default: the --tokens ids)")
    ap.add_argument("--export-only", action="store_true", help="--model --export: no check (a large model: "
                    "the check in a process of its own, the fp32 models of both do not fit in 10 GB)")
    ap.add_argument("--hf-reported", action="store_true", help="--model: report the top tokens and expert ids "
                    "against HF fp32, do not check them (a trained model's W8A8 error, e.g. Granite's 24 layers)")
    ap.add_argument("--export", help="the export's directory (synthetic: default a temporary one)")
    ap.add_argument("--check-rows", action="store_true", help="--model: only the prefill form against row by row")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    if args.model:
        tokens = [int(t) for t in args.tokens.split(",")]
        if args.check_rows:
            check_model_rows(args.model, tokens, layers=args.layers)
            return
        if not args.export_only:
            check_model(args.model, tokens, layers=args.layers, hf_reported=args.hf_reported)
            gc.collect()           # (the check's fp32 models before the export's)
        if args.export:
            export_model(args.model, tokens, args.export, max_len=args.max_len, prefill=args.prefill, layers=args.layers,
                         kv_channel=args.kv_channel, kv_calib=args.kv_calib)
        return
    check_block()
    if args.export:
        check_export(args.export)
    else:
        with tempfile.TemporaryDirectory() as d:
            check_export(d)
    print("PASS")


if __name__ == "__main__":
    main()
