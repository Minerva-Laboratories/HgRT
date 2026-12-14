"""Continuation quality of a compressed read against the exact read, in one engine and one pass: NLL of each arm, the
per-token KL(exact || read), top-1 agreement.

    python experiments/mercurius05/glance_eval.py CKPT --read glance --source pg19 --T 16384 --docs 2 --out r.jsonl

Per window (fw: consecutive windows of the text; pg19: one book per window, from its start): the first P = 0.75 T
tokens are prefilled once (exact, shared by both arms); the rest is fed teacher-forced in 8-row blocks through the decode
graphs, every block twice: the exact arm (the exact cache, prompt-mode graph) and the read under test (--read glance:
Glance + FoveaKV 2+2+2; 0.3.1: HgRT 0.3.1's FoveaKV), each arm with its own GDN-2 state (identical after the prefill).
Scored: tokens P + 1 .. T - 1 (from rows P .. T - 2). Per window a JSON line; per-token arrays in <out>.<window>.npz.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from hgrt.mercurius_packed import PackedMercuriusEngine

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default=os.environ.get("HGRT_MERCURIUS05"))
ap.add_argument("--read", default="glance", choices=["glance", "0.3.1"])
ap.add_argument("--source", default="fw", choices=["fw", "pg19"])
ap.add_argument("--text", default="/media/alex/EXT_DISK/mercurius/v2-smoke/data/fw_smoke.txt")
ap.add_argument("--pg19", default="/home/alex/Desktop/FoveaKV-paper-work/data/long_texts/pg19_262144")
ap.add_argument("--T", type=int, default=16384)
ap.add_argument("--docs", type=int, default=2)
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--rows", type=int, default=8)
ap.add_argument("--fovea_read", default="designed", choices=["designed", "0.3.1"])
ap.add_argument("--prefill", default=None, choices=["compressed", "exact"], help="the read arm's prefill (default: the engine's)")
ap.add_argument("--ir", default="fp16", choices=["fp16", "fp32"])
ap.add_argument("--sbits", type=int, default=32, choices=[32, 4])
ap.add_argument("--mode", default="compute", choices=["compute", "memory"])
ap.add_argument("--depth", type=int, default=6)
ap.add_argument("--chunk", type=int, default=1024, help="prefill chunk")
ap.add_argument("--out", required=True)
a = ap.parse_args()
P = a.T * 3 // 4 // a.rows * a.rows
assert (a.T - P) % a.rows == 0

tok = AutoTokenizer.from_pretrained(a.ckpt)
if a.source == "fw":
    allids = tok(open(a.text).read(a.T * (a.first + a.docs) * 6), add_special_tokens=False).input_ids
    wins = [allids[i * a.T:(i + 1) * a.T] for i in range(a.first, a.first + a.docs)]
    names = [f"fw{i}" for i in range(a.first, a.first + a.docs)]
else:
    books = sorted(f for f in os.listdir(a.pg19) if f.endswith(".txt"))[a.first:a.first + a.docs]
    wins = [tok(open(os.path.join(a.pg19, b)).read(), add_special_tokens=False).input_ids[:a.T] for b in books]
    names = [os.path.splitext(b)[0] for b in books]
assert all(len(w) == a.T for w in wins)

gl = None
if a.read == "glance":
    gl = {"depth": a.depth, "summary_bits": a.sbits, "mode": a.mode}
e = PackedMercuriusEngine(a.ckpt, Tmax=a.T + 64, maxM=a.rows, glance=gl, fovea_read=a.fovea_read, fovea_prefill=a.prefill,
                          fovea_ir=a.ir)
comp = e.fovea_prefill == "compressed"
e.ensure_prefill(a.T)                       # the exact arm's cache holds the whole window
gdn = [d for d in e.layers if d["kind"] == "gdn2"]
e.fovea_on = False
ge = e._graph(a.rows, True)
e.fovea_on = True
gq = e._graph(a.rows, True)
e.reset()


def state():
    return [(d["conv"].clone(), d["S"].clone()) for d in gdn]


def load(s):
    for d, (cv, S) in zip(gdn, s):
        d["conv"].copy_(cv); d["S"].copy_(S)


def commit(s):
    for d, (cv, S) in zip(gdn, s):
        cv.copy_(d["conv_slots"][a.rows - 1]); S.copy_(d["S_slots"][a.rows - 1])


for w, name in zip(wins, names):
    tgt = torch.tensor(w, device="cuda")
    t0 = time.time()
    with torch.no_grad():
        e.reset()
        torch.cuda.empty_cache()            # the previous window's boundary temporaries (k-means features)
        if comp:                            # the exact arm: an exact prefill into the exact cache, its own GDN-2 state
            e.fovea_prefill = "exact"
            e.prefill(w[:P], chunk=a.chunk)
            e.free_prefill()
            se = state()
            e.reset()
            e.fovea_prefill = "compressed"
        e.prefill(w[:P], chunk=a.chunk)
        e.free_prefill()                    # prefill buffers / GEMM workspace (the exact prompt cache stays)
        e.calibrate_fovea()                 # the read's boundary step
        if not comp:
            se = state()
        sq = state()
        n = a.T - P - 1
        nll_e, nll_q, kl, top = (torch.empty(n, device="cuda") for _ in range(4))
        tq = 0.0
        for p0 in range(P, a.T, a.rows):
            e.toks[:a.rows].copy_(tgt[p0:p0 + a.rows])
            torch.arange(p0, p0 + a.rows, device="cuda", out=e.posM[:a.rows])
            load(se); e.fovea_on = False
            ge.replay()
            commit(se)
            lpe = torch.log_softmax(e.logits[:a.rows].float(), -1)
            load(sq); e.fovea_on = True
            torch.cuda.synchronize(); t1 = time.time()
            gq.replay()
            torch.cuda.synchronize(); tq += time.time() - t1
            commit(sq)
            lpq = torch.log_softmax(e.logits[:a.rows].float(), -1)
            m = min(a.rows, a.T - 1 - p0)
            sl = slice(p0 - P, p0 - P + m)
            y = tgt[p0 + 1:p0 + 1 + m, None]
            nll_e[sl] = -lpe[:m].gather(1, y)[:, 0]
            nll_q[sl] = -lpq[:m].gather(1, y)[:, 0]
            kl[sl] = (lpe[:m].exp() * (lpe[:m] - lpq[:m])).sum(-1)
            top[sl] = (lpe[:m].argmax(-1) == lpq[:m].argmax(-1)).float()
            e.pos.add_(a.rows)
    ne, nq, k_, tp = (x.cpu().numpy() for x in (nll_e, nll_q, kl, top))
    np.savez(f"{a.out}.{name}.npz", nll_exact=ne, nll_read=nq, kl=k_, top1=tp)
    d_ = nq - ne
    r = {"window": name, "read": a.read, "T": a.T, "P": P, "scored": int(n), "nll_exact": float(ne.mean()),
         "nll_read": float(nq.mean()), "dnll": float(d_.mean()), "dnll_se": float(d_.std(ddof=1) / np.sqrt(n)),
         "kl": float(k_.mean()), "kl_p99": float(np.quantile(k_, 0.99)), "top1_agree": float(tp.mean()),
         "read_graph_ms_per_block": round(1000 * tq / ((a.T - P) // a.rows), 2), "s": round(time.time() - t0, 1),
         "engine": e.config()}
    print(json.dumps(r), flush=True)
    open(a.out, "a").write(json.dumps(r) + "\n")
