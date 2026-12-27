"""Gate of the final Glance read (glance20) against the older read (stack<keep>) and exact through hgrt.generic (the
FoveaKV paper runner's adapters: exact chunked prefill with 8-bit weights, per-read caches via hgrt.caches.make_cache).

    FOVEAKV_MODEL_DIR=<model dir> glance_gate_generic.py BOOK.txt OUT.json T [--n 128]
                   [--arms bf16,stack20,stack10,glance20,glance20-s4]

Protocol as experiments/glance_gate.py (five planted facts at 10/30/50/70/90 %; the book's next --n tokens teacher
forced; per fact a restating sentence forced and 7 tokens greedy). Speed: hgrt.generic.generate with the piecewise
CUDA-graph decoder (graph=True; cache reads eager between segments), --n free tokens. Memory: the read's caches
(decode.cache_bytes: stored GPU + host bytes; + glance's held host windows) and the allocator peak over the decode."""
import argparse
import gc
import json
import os
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("book")
ap.add_argument("out")
ap.add_argument("T", type=int)
ap.add_argument("--arms", default="bf16,stack20,stack10,glance20,glance20-s4")
ap.add_argument("--n", type=int, default=128)
a = ap.parse_args()

from hgrt import cuda_sched                                    # noqa: E402
cuda_sched.apply()
from hgrt.deps import foveakv_gpu                              # noqa: E402
from hgrt.generic import Runner, generate                      # noqa: E402
from hgrt.generic.config import DEV                            # noqa: E402
from hgrt.generic.decode import cache_bytes                    # noqa: E402
from hgrt.generic.graph import GraphDecoder                     # noqa: E402

FACTS = [("blue lantern", "48213"), ("iron orchard", "70954"), ("quiet harbor", "36180"), ("amber compass", "91527"),
         ("hollow bridge", "25469")]
R = Runner()
enc = lambda s: R.tok(s, add_special_tokens=False)["input_ids"]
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
questions = [enc(f"\nAs written above, the secret code for the {k} is") for k, _ in FACTS]
res = json.load(open(a.out)) if os.path.exists(a.out) else dict(T=a.T, model=R.dir, n=a.n, arms={})
res["codec"] = getattr(foveakv_gpu(), "CODEC", "v1")
save = lambda: json.dump(res, open(a.out + ".tmp", "w"), indent=1) or os.replace(a.out + ".tmp", a.out)
extra = a.n + 64
t0 = time.perf_counter()
snap = R.prefill(torch.tensor(ids, device=DEV), extra=extra)
torch.cuda.synchronize()
res["prefill_s"] = round(time.perf_counter() - t0, 1)
print(f"prefill {a.T} tokens {res['prefill_s']} s", flush=True)


def logp(lg, tok):
    lg = lg.double()
    return float(torch.logsumexp(lg, -1) - lg[tok])


for arm in a.arms.split(","):
    if arm in res["arms"]:
        continue
    gc.collect()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    t = time.perf_counter()
    caches = R.build(arm, snap, extra)
    torch.cuda.synchronize()
    held = sum(x.nbytes for c in caches.values() for w in getattr(c, "win", {}).values() for x in w[:2])
    row = dict(read=arm, build_s=round(time.perf_counter() - t, 2),
               persistent_mib=round((torch.cuda.memory_allocated() - base) / 2**20, 1),
               cache_mib=round(cache_bytes(caches) / 2**20, 1), held_host_mib=round(held / 2**20, 1),
               read_bits=round(float(np.mean([c.read_bits() for c in caches.values()])), 3))
    torch.cuda.reset_peak_memory_stats()
    b2 = torch.cuda.memory_allocated()
    lin, pos, lg = snap["lin"].clone() if R.lin_ids else None, snap["T"], snap["last_logits"]
    lp, top1 = [], []
    for tok in cont:                                                        # teacher forced (eager forward)
        lp.append(logp(lg, tok))
        top1.append(int(lg.argmax()))
        h = R.forward(torch.tensor([tok], device=DEV), pos, caches, lin, prefill=False)
        pos += 1
        lg = R.logits(h[-1:])[0]
    row["ppl"] = float(np.exp(np.mean(lp)))
    row["top1"] = top1
    del caches
    caches = R.build(arm, snap, extra)                                      # free generation: speed (graph decoder,
    if getattr(R, "gd", None) is None:                                      # as hgrt.generic.generate(graph=True))
        R.gd = GraphDecoder(R)
    if R.lin_ids:
        R.gd.start(snap["lin"])
    nxt, pos = int(snap["last_logits"].argmax()), snap["T"]
    for _ in range(4):                                                      # warm-up (captures)
        nxt = R.gd.step(nxt, pos, caches)
        pos += 1
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(a.n):
        nxt = R.gd.step(nxt, pos, caches)
        pos += 1
    torch.cuda.synchronize()
    row["decode_ms_per_token"] = round(1000 * (time.perf_counter() - t) / a.n, 3)
    del caches
    hits = []
    for (k, v), q in zip(FACTS, questions):
        got = generate(R, arm, snap, suf_ids=q, max_new=7)
        text = R.tok.decode(got)
        hits.append(dict(want=v, got=text, hit=v in text))
    row["working_peak_mib"] = round((torch.cuda.max_memory_allocated() - b2) / 2**20, 1)
    row["needles"] = sum(h["hit"] for h in hits)
    row["answers"] = hits
    if arm != "bf16" and "bf16" in res["arms"]:
        e = res["arms"]["bf16"]
        row["top1_as_exact"] = round(float(np.mean([x == y for x, y in zip(top1, e["top1"])])), 4)
        row["needles_exact"] = e["needles"]
    res["arms"][arm] = row
    save()
    print(arm, json.dumps({k: v for k, v in row.items() if k not in ("top1", "answers")}), [h["got"] for h in hits],
          flush=True)
print("GLANCE_GATE_DONE", flush=True)
