"""Attention decode reads on the MoE model: exact 16-bit vs SparsePage + FoveaKV vs FoveaKV alone, on one exact prefill.

    kv_gate.py MODEL_DIR BOOK.txt OUT.json T [--host-slots 56] [--n 128] [--arms exact,sp+fkv,fkv]

The prompt is T tokens of BOOK with five planted facts at 10/30/50/70/90 %. Per arm, from the same prefill state:
  ppl:     the book's next --n tokens, teacher forced;
  needles: for each fact, the start of a sentence restating it is forced and the number is generated greedily;
  time of the attention reads and memory (the caches' stored bytes, their scratch bytes, the exact store)."""
import argparse
import json
import time

import numpy as np
import torch

from hgrt.deps import foveakv_gpu
from hgrt.moe import kvstore
from hgrt.moe.engine import MoeConfig, MoeRunner

ARMS = {"exact": (False, False), "sp+fkv": (True, True), "fkv": (False, True), "sp+fkv-old": (True, True),
        "sp+fkv-s4": (True, True), "sp+fkv-pfg": (True, True)}   # -pfg: + pf_read glance
# sp+fkv: the final Glance read (moe.glance_stack); sp+fkv-old: the older public SparsePage read (hgrt.stack)
FACTS = [("blue lantern", "48213"), ("iron orchard", "70954"), ("quiet harbor", "36180"), ("amber compass", "91527"),
         ("hollow bridge", "25469")]

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("book")
ap.add_argument("out")
ap.add_argument("T", type=int)
ap.add_argument("--host-slots", type=int, default=56)
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--cpu-threads", type=int, default=2)
ap.add_argument("--arms", default="exact,sp+fkv,fkv")
ap.add_argument("--prefill-chunk", type=int, default=512, help="tokens per expert pass in the prefill")
ap.add_argument("--set", nargs="*", default=[], help="MoeConfig name=value for every arm (e.g. prefill_span=16384)")
a = ap.parse_args()
STR = ("cpu_kernel", "host_policy", "prefill_experts", "page_read", "pf_read", "glance_heads")
kw = {k: (v if k in STR else (v == "True") if v in ("True", "False") else float(v) if "." in v else int(v))
      for k, v in (x.split("=", 1) for x in a.set)}
R = MoeRunner(a.model, MoeConfig(**dict(dict(ctx=a.T + 1024, host_slots=a.host_slots, cpu_threads=a.cpu_threads,
                                             prefill_chunk=a.prefill_chunk), **kw)))
enc = lambda s: R.tok.encode(s, add_special_tokens=False).ids
book = enc(open(a.book).read())
facts = [enc(f"\nThe secret code for the {k} is {v}.\n") for k, v in FACTS]
body = a.T - sum(map(len, facts))
ids, last = [], 0
for j, f in enumerate(facts):
    cut = int(body * (0.1 + 0.2 * j))
    ids += book[last:cut] + f
    last = cut
ids += book[last:body]
assert len(ids) == a.T
cont = book[body: body + a.n]
res = dict(T=a.T, set=a.set, arms={})
timer = [0.0]
attend = R._attend


def timed(i, cache):
    torch.cuda.synchronize()
    t = time.perf_counter()
    attend(i, cache)
    torch.cuda.synchronize()
    timer[0] += time.perf_counter() - t


R._attend = timed


def force(toks):
    """from the prefill state: decode toks -> the logits before each and after the last"""
    R.start(snap)
    R.timing = dict(gpu_s=0.0, expert_s=0.0)
    lg, out = snap["last_logits"], []
    for k, tok in enumerate(toks):
        out.append(lg)
        lg = R.step(tok, a.T + k)
    out.append(lg)
    return out


def nll(lg, tok):
    lg = lg.astype(np.float64)
    m = lg.max()
    return m + np.log(np.exp(lg - m).sum()) - lg[tok]


for arm in a.arms.split(","):
    R.mc.sparsepage, R.mc.foveakv = ARMS[arm]
    R.mc.page_read = "stack" if arm.endswith("-old") else "glance"
    R.mc.summary_bits = 4 if arm.endswith("-s4") else 32
    R.mc.pf_read = "glance" if arm.endswith("-pfg") else "dense"     # the compressed prefill's Glance read (option)
    name = R.mc.kv_read()
    R.free_kv()                                                # each read has its own prefill: codes or exact store
    kvstore.PF_STATS.update(rows=0, cand_tokens=0, kept_tokens=0, union_tokens=0)
    torch.cuda.reset_peak_memory_stats()
    base, t = torch.cuda.memory_allocated(), time.perf_counter()
    snap = R.prefill(ids)
    prefill = dict(prefill_s=round(time.perf_counter() - t, 1),
                   prefill_peak_mib=round((torch.cuda.max_memory_allocated() - base) / 2**20, 1),
                   kv_held_mib=round((torch.cuda.memory_allocated() - base) / 2**20, 1))
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    timer[0], t = 0.0, time.perf_counter()
    lgs = force(cont)
    dt = time.perf_counter() - t
    row = dict(read=name, **prefill, ppl=float(np.exp(np.mean([nll(l, tok) for l, tok in zip(lgs, cont)]))),
               top1=[int(l.argmax()) for l in lgs[:-1]], decode_tok_s=round(len(cont) / dt, 2),
               attn_ms_per_step=round(1000 * timer[0] / len(cont), 2),
               scratch_peak_mib=round((torch.cuda.max_memory_allocated() - base) / 2**20, 1))
    pf = dict(kvstore.PF_STATS)
    if pf["kept_tokens"]:
        row["pf_read"] = dict(pf, union_over_kept=round(pf["union_tokens"] / pf["kept_tokens"], 3),
                              union_over_cand=round(pf["union_tokens"] / pf["cand_tokens"], 3))
    st = R.stores[R.attn_ids[0]]
    row["exact_store_mib"] = round(len(R.attn_ids) * st.k.nbytes * 2 / 2**20, 1)
    if R.comp is not None:
        fp = [foveakv_gpu().footprint(c) for c in R.comp.values()]
        row["codes_mib"] = round(sum(f["gpu"] for f in fp) / 2**20, 1)
        row["workspace_mib"] = round(sum(f["gpu_workspace"] for f in fp) / 2**20, 1)
    hits = []
    for k, v in FACTS:
        q = enc(f"\nAs written above, the secret code for the {k} is")
        lg = force(q)[-1]
        got, pos = [], a.T + len(q)
        for _ in range(7):
            got.append(int(lg.argmax()))
            lg = R.step(got[-1], pos)
            pos += 1
        text = R.tok.decode(got)
        hits.append(dict(want=v, got=text, hit=v in text))
    row["needles"] = sum(h["hit"] for h in hits)
    row["answers"] = hits
    res["arms"][arm] = row
    if "exact" in res["arms"]:
        e = res["arms"]["exact"]["top1"]
        row["top1_as_exact"] = round(float(np.mean([x == y for x, y in zip(row["top1"], e)])), 4)
    print(arm, json.dumps({k: v for k, v in row.items() if k not in ("top1", "answers")}), [h["got"] for h in hits], flush=True)
    json.dump(res, open(a.out, "w"))
