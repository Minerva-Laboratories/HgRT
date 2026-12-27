"""Where does a step from a restored state differ from the live one? (long_ctx: max |logit diff| 0.25 at 150K)

    restore_check.py MODEL_DIR BOOK.txt OUT.json [--T 8192] [--set name=value ...]

One prefill of T tokens; the state is saved as long_ctx saves it (kvstore.dump per attention layer, the Gated DeltaNet
states, the exact stores) to host memory, then four single steps with the same token at position T:
  A  live (the first start: graphs captured here)
  B  after restoring the saved state
  C  after restoring it again        (B vs C: run-to-run determinism of a restored step)
  E  B's state, CUDA graphs off       (eager reads and segments: B vs E separates graph from kernel effects)
  F  B's state, CUDA graphs on but the compressed read outside them (graph_attend off: the eager cache.attend)
     B vs F: the in-graph read (graph_attend) vs cache.attend; F vs E: graphs vs eager for the same segments
Per pair: max |logit diff|, and the first layer whose residual stream differs, with its max |diff|. The stream is
recorded at each layer's end (after its MoE front: the segment that carries moe=i), so the fused in-graph attention
segment and the eager head / tail pair are compared at the same point (2026-12-27: segment indices did not align).
Also: every cache tensor / scalar after a restore vs before step A (bitwise), and the Gated DeltaNet states."""
import argparse
import json

import numpy as np
import torch

from hgrt.moe import kvstore
from hgrt.moe.engine import MoeConfig, MoeRunner

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("book")
ap.add_argument("out")
ap.add_argument("--T", type=int, default=8192)
ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()
STR = ("cpu_kernel", "host_policy", "prefill_experts", "page_read", "glance_heads", "pf_read")
kw = {}
for s in a.set:
    k, v = s.split("=")
    kw[k] = v if k in STR else (v == "True" if v in ("True", "False") else (float(v) if "." in v else int(v)))
R = MoeRunner(a.model, MoeConfig(ctx=a.T + 2048, **kw))
ids = R.tok.encode(open(a.book).read(), add_special_tokens=False).ids[:a.T]
snap = R.prefill(ids, fill_vram=False)
saved = dict(comp={i: kvstore.dump(c) for i, c in R.comp.items()},
             lin={i: (l.conv_states[0].cpu(), l.recurrent_states[0].cpu()) for i, l in snap["lin"].layers.items()},
             stores={i: (st.k.cpu(), st.v.cpu(), st.n) for i, st in R.stores.items()})


def state(c):
    return {n: (x.clone() if isinstance(x, torch.Tensor) else x) for n, x in vars(c).items()
            if isinstance(x, (torch.Tensor, int, float, bool, str)) or x is None}


before = {i: state(c) for i, c in R.comp.items()}
R.tiers.set_vram(R.counts, R.n_vram_slots())
tok = int(snap["last_logits"].argmax())


def restore():
    from hgrt.generic.adapters import LinCache
    for i, c in R.comp.items():
        kvstore.restore(c, saved["comp"][i])
    for i, (k, v, n) in saved["stores"].items():
        R.stores[i].k.copy_(k), R.stores[i].v.copy_(v)
        R.stores[i].n = n
    lin = LinCache(R.lin_ids)
    for i, (cs, rs) in saved["lin"].items():
        lin.layers[i].conv_states[0], lin.layers[i].recurrent_states[0] = cs.cuda(), rs.cuda()
    return dict(lin=lin, T=a.T, last_logits=snap["last_logits"], kv=snap["kv"])


def traced_step(s, graph=True, graph_attend=True):
    """one step with the residual stream recorded at each layer's end (the segment with moe=i), keyed by layer"""
    R.mc.graph, ga0 = graph, R.mc.graph_attend
    R.mc.graph_attend = graph_attend
    R.start(s)
    trace = []
    lst = R._graphs_ga if (R.ga and graph) else R._graphs if graph else R.segs
    orig = list(lst)
    names = []
    for n, (fn, att, moe) in enumerate(orig):
        if moe is None:
            continue
        names.append(f"layer{moe} end ({'attention' if moe in R.attn_ids else 'GDN'})")
        lst[n] = ((lambda fn=fn: (fn(), trace.append(R.b["h"].float().clone()))), att, moe)
    try:
        lg = R.step(tok, a.T)
    finally:
        lst[:] = orig
        R.mc.graph, R.mc.graph_attend = True, ga0
    return lg, trace, names


def compare(x, y):
    (la, ta, na), (lb, tb, _) = x, y
    first = next(((na[j] if j < len(na) else j, float((p - q).abs().max())) for j, (p, q) in enumerate(zip(ta, tb))
                  if not torch.equal(p, q)), None)
    return dict(max_logit_diff=float(np.abs(la - lb).max()), first_diff_segment=first)


res = dict(T=a.T, cfg=kw)
def differing(i, now):
    out = []
    for n, x in before[i].items():
        y = now.get(n, "MISSING")
        ok = (isinstance(y, torch.Tensor) and x.shape == y.shape and torch.equal(x, y)) if isinstance(x, torch.Tensor) \
            else x == y
        if not ok:
            out.append(n)
    return out


A = traced_step(snap)
s_b = restore()
res["cache_attrs_differing_after_restore"] = {i: differing(i, state(c)) for i, c in R.comp.items()}
B = traced_step(s_b)
C = traced_step(restore())
E = traced_step(restore(), graph=False)
F = traced_step(restore(), graph_attend=False)
res["A_vs_B"], res["B_vs_C"], res["B_vs_E"], res["A_vs_E"] = compare(A, B), compare(B, C), compare(B, E), compare(A, E)
res["B_vs_F"], res["F_vs_E"] = compare(B, F), compare(F, E)
res["layer_max_abs"] = {k: [round(float((p - q).abs().max()), 4) for p, q in zip(x[1], y[1])]
                        for k, x, y in (("B_vs_F", B, F), ("F_vs_E", F, E))}
res["top2_gap"] = {k: float(np.diff(np.sort(x[0])[-2:])[0]) for k, x in (("B", B), ("E", E), ("F", F))}
res["argmax"] = {k: int(np.argmax(x[0])) for k, x in (("A", A), ("B", B), ("E", E), ("F", F))}
print(json.dumps(res, indent=1, default=str), flush=True)
json.dump(res, open(a.out, "w"), indent=1, default=str)
