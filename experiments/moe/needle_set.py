"""s32 vs s4 summaries on a larger needle set, counted against exact's own count.

Per length T and prompt (a different PG-19 book each), K facts ("The secret code for the <key> is <5 digits>.") are planted
at evenly spread depths (5 % .. 95 %). Two prefills per prompt: exact (bf16 store) and the final Glance read with fp32
summaries. Each fact's question is then answered greedily (7 tokens) under exact, under s32, and under s4 -- the s4 arm
reads the SAME prefill with mu and U_1..8 replaced by their s4 storage (glance_mla.qsym(., 4)): the prefill attention
does not read the summaries, so the codes and clustered layout are identical and only the summary precision differs.

    needle_set.py MODEL BOOKDIR OUT.json [--lengths 8192,32768,102400] [--prompts 4,4,2] [--facts 8,8,10]"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from hgrt.moe.engine import MoeConfig, MoeRunner          # noqa: E402
from hgrt import glance_mla as gm                         # noqa: E402

ADJ = ["blue", "iron", "quiet", "amber", "hollow", "silver", "crooked", "velvet", "frozen", "golden", "rusty", "silent",
       "scarlet", "copper", "distant", "gentle", "broken", "hidden", "marble", "wooden"]
NOUN = ["lantern", "orchard", "harbor", "compass", "bridge", "kettle", "meadow", "anchor", "chapel", "falcon", "ladder",
        "mirror", "garden", "tunnel", "violin", "beacon", "cellar", "fountain", "saddle", "glacier"]

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("bookdir")
ap.add_argument("out")
ap.add_argument("--lengths", default="8192,32768,102400")
ap.add_argument("--prompts", default="4,4,2")
ap.add_argument("--facts", default="8,8,10")
ap.add_argument("--rho", type=float, default=0.2)
ap.add_argument("--prefill-chunk", type=int, default=2048)
ap.add_argument("--host-slots", type=int, default=44)
ap.add_argument("--cpu-threads", type=int, default=2)
a = ap.parse_args()
lengths = [int(x) for x in a.lengths.split(",")]
nprompts = [int(x) for x in a.prompts.split(",")]
nfacts = [int(x) for x in a.facts.split(",")]
R = MoeRunner(a.model, MoeConfig(ctx=max(lengths) + 1024, host_slots=a.host_slots, cpu_threads=a.cpu_threads,
                                 prefill_chunk=a.prefill_chunk))
R.mc.keep = a.rho
enc = lambda s: R.tok.encode(s, add_special_tokens=False).ids
books = sorted(os.path.join(a.bookdir, f) for f in os.listdir(a.bookdir) if f.endswith(".txt"))


def answer(snap, T, key):
    R.start(snap)
    q = enc(f"\nAs written above, the secret code for the {key} is")
    pos = T
    for tok in q[:-1]:
        R.step(tok, pos)
        pos += 1
    lg = R.step(q[-1], pos)
    pos += 1
    got = []
    for _ in range(7):
        got.append(int(lg.argmax()))
        lg = R.step(got[-1], pos)
        pos += 1
    return R.tok.decode(got)


res = dict(rho=a.rho, runs=[], totals={})
for T, P, K in zip(lengths, nprompts, nfacts):
    tot = dict(exact=0, s32=0, s4=0, n=0, s32_vs_exact={}, s4_vs_s32={})
    for p in range(P):
        rng = random.Random(1000 * T + p)
        keys = rng.sample([f"{x} {y}" for x in ADJ for y in NOUN], K)
        codes = [str(rng.randrange(10000, 99999)) for _ in range(K)]
        facts = [enc(f"\nThe secret code for the {k} is {v}.\n") for k, v in zip(keys, codes)]
        book = enc(open(books[p % len(books)]).read())
        body = T - sum(map(len, facts))
        assert len(book) >= body, (books[p], len(book), body)
        ids, last = [], 0
        for j, f in enumerate(facts):
            cut = int(body * (0.05 + 0.9 * j / max(1, K - 1)))
            ids += book[last:cut] + f
            last = cut
        ids += book[last:body]
        assert len(ids) == T
        row = dict(T=T, prompt=p, book=os.path.basename(books[p % len(books)]), facts=[])
        hits = {}
        for arm in ("exact", "glance"):
            R.mc.sparsepage, R.mc.foveakv = (False, False) if arm == "exact" else (True, True)
            R.mc.page_read, R.mc.summary_bits = "glance", 32
            R.free_kv()
            t = time.perf_counter()
            snap = R.prefill(ids)
            row[f"prefill_s_{arm}"] = round(time.perf_counter() - t, 1)
            if arm == "exact":
                hits["exact"] = [answer(snap, T, k) for k in keys]
                continue
            hits["s32"] = [answer(snap, T, k) for k in keys]
            keep = {i: (c.smu.clone(), c.U.clone()) for i, c in R.comp.items()}
            for i, c in R.comp.items():
                c.smu.copy_(gm.qsym(keep[i][0], 4))
                c.U.copy_(gm.qsym(keep[i][1], 4))
            hits["s4"] = [answer(snap, T, k) for k in keys]
            for i, c in R.comp.items():
                c.smu.copy_(keep[i][0])
                c.U.copy_(keep[i][1])
        for j, (k, v) in enumerate(zip(keys, codes)):
            h = {arm: v in hits[arm][j] for arm in ("exact", "s32", "s4")}
            row["facts"].append(dict(key=k, want=v, **{arm: hits[arm][j] for arm in hits}, **{f"hit_{x}": y for x, y in h.items()}))
            tot["n"] += 1
            for arm in ("exact", "s32", "s4"):
                tot[arm] += h[arm]
            pair = lambda x, y, d, nx, ny: d.__setitem__("both" if h[x] and h[y] else nx if h[x] else ny if h[y] else "neither",
                                                          d.get("both" if h[x] and h[y] else nx if h[x] else ny if h[y]
                                                                else "neither", 0) + 1)
            pair("exact", "s32", tot["s32_vs_exact"], "only_exact", "only_s32")
            pair("s32", "s4", tot["s4_vs_s32"], "only_s32", "only_s4")
        res["runs"].append(row)
        res["totals"][str(T)] = tot
        print(T, p, json.dumps({x: sum(f[f"hit_{x}"] for f in row["facts"]) for x in ("exact", "s32", "s4")}),
              "of", K, json.dumps(tot), flush=True)
        json.dump(res, open(a.out, "w"))
