"""Why does SparsePage+FoveaKV miss a planted fact?  kv_gate's prompt (T tokens of BOOK, five facts at 10/30/50/70/90 %),
prefilled with the stack read (SparsePage keep rho + FoveaKV 2+2); then for each fact the question is forced and, at the
step that generates the answer's first token, every attention layer / KV head reports where the fact's page(s) rank:

  score     the stack's own page score (SparsePage summaries: rank 2, sigma 0.5, Quest bound, max over the GQA group)
  sel       whether the kernel's actual selection (c._sel) holds the page
  oracle    the true page mass: softmax of the query over the stored keys (FoveaKV dequantised; exact window), summed
            per page; group rule max (as the score) and sum (of the per-head masses)
  paper     the paper's final score from the same stored keys: rank-8 covariance + isotropic residual, sigma 1, group
            rule sum of per-head normalised masses (Glance's GLANCE defaults; pages stay contiguous here)

A page outside the top m by score but inside by oracle = a ranking failure; outside by both = a layout failure (the
fact's mass is diluted inside its contiguous page). The answer itself is also generated (greedy, 7 tokens).

    needle_rank.py MODEL BOOK OUT.json [--T 32768] [--rho 0.2] [--prefill-chunk 2048]"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from hgrt.moe.engine import MoeConfig, MoeRunner          # noqa: E402
from hgrt.deps import foveakv_gpu                         # noqa: E402

FACTS = [("blue lantern", "48213"), ("iron orchard", "70954"), ("quiet harbor", "36180"), ("amber compass", "91527"),
         ("hollow bridge", "25469")]
BLK = 128

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("book")
ap.add_argument("out")
ap.add_argument("--T", type=int, default=32768)
ap.add_argument("--rho", type=float, default=0.2)
ap.add_argument("--prefill-chunk", type=int, default=2048)
ap.add_argument("--host-slots", type=int, default=44)
ap.add_argument("--cpu-threads", type=int, default=2)
ap.add_argument("--vram-margin", type=int, default=1600, help="MiB kept free for the diagnostic hook (engine default 700)")
a = ap.parse_args()
mc = MoeConfig(ctx=a.T + 1024, host_slots=a.host_slots, cpu_threads=a.cpu_threads, prefill_chunk=a.prefill_chunk,
               graph_attend=False, vram_margin_mib=a.vram_margin)
mc.sparsepage, mc.foveakv, mc.keep = True, True, a.rho
mc.page_read = "stack"                       # the diagnosis is of the older read (the final one is GlanceStack)
R = MoeRunner(a.model, mc)
enc = lambda s: R.tok.encode(s, add_special_tokens=False).ids
book = enc(open(a.book).read())
facts = [enc(f"\nThe secret code for the {k} is {v}.\n") for k, v in FACTS]
body = a.T - sum(map(len, facts))
ids, last, spans = [], 0, []
for j, f in enumerate(facts):
    cut = int(body * (0.1 + 0.2 * j))
    ids += book[last:cut]
    spans.append((len(ids), len(ids) + len(f)))                 # the fact's token positions
    ids += f
    last = cut
ids += book[last:body]
assert len(ids) == a.T

t = time.perf_counter()
snap = R.prefill(ids)
prefill_s = time.perf_counter() - t
print(f"prefill {prefill_s:.1f} s (chunk {a.prefill_chunk}), timing {R.timing}", flush=True)

paper_cache = {}


def dequant_keys(c, chunk=4096):
    """the stored keys (n_comp, Hkv, D) fp32 in the original domain: GainShape.dequant's key half (gs mode), in token chunks
    (dequant() builds K and V at once with int64 codes: ~1 GB transient at 32K, which OOMed next to the expert slots)"""
    n, out = c.n_comp, []
    gl = c.glut["k"].view(-1, c.glut_stride or foveakv_gpu().GAIN_NLEV)   # (not at import: MoeRunner sets G = 8 first)
    hh = torch.arange(c.Hkv, device=c.dev)[:, None] if c.glut_stride else 0
    for a0 in range(0, n, chunk):
        a1 = min(n, a0 + chunk)
        unpack = lambda p: torch.stack([(p >> (2 * i)) & 3 for i in range(4)], -1).view(c.Hkv, a1 - a0, -1).long()
        ch = unpack(c.khi[:, a0:a1].to(c.dev))
        cl = unpack(c.klo[:, a0:a1].to(c.dev)) if c.residual else torch.zeros_like(ch)
        lev = c.k16[(ch << 2) | cl] if c.bits == 4 else c.k4[ch]
        g = gl[hh, c.kg8[:, a0:a1].to(c.dev).long()][..., None]
        mu = c.kmu.float().repeat_interleave(BLK, 1)[:, a0:a1] if c.block_mean else c.kmu.float()
        out.append(((g * lev + mu) @ c.R).transpose(0, 1))
        del ch, cl, lev, g
    return torch.cat(out)


def paper_summaries(i, c, K):
    """rank-8 + isotropic summaries of the stored keys per page (Hkv, npg, ...), cached per layer"""
    if i in paper_cache:
        return paper_cache[i]
    npg = c._npg()
    x = K[:npg * BLK].view(npg, BLK, c.Hkv, -1).permute(2, 0, 1, 3)    # (Hkv, npg, BLK, D)
    mu = x.mean(2)
    xc = x - mu[:, :, None]
    D = x.shape[-1]
    lam8, U8, res = [], [], []
    for p0 in range(0, npg, 32):                                      # (Hkv, 32, D, D) covariances at a time
        xs = xc[:, p0:p0 + 32]
        lam, V = torch.linalg.eigh(xs.transpose(-1, -2) @ xs / BLK)
        lam8.append(lam[..., -8:]); U8.append(V[..., -8:])            # top 8
        res.append(((lam.sum(-1) - lam[..., -8:].sum(-1)) / (D - 8)).clamp_min(0))
        del lam, V
    lam8, U8, res = torch.cat(lam8, 1), torch.cat(U8, 1), torch.cat(res, 1)
    paper_cache[i] = (mu, lam8, U8, res)
    return paper_cache[i]


rec = None
checked = []
attend = R._attend


def hook(i, cache):
    if rec is not None:
        c = R.comp[i]
        q = R.b["q"][i][0, :, 0].float()                              # (Hq, D) post-RoPE
        Hkv, D = c.Hkv, q.shape[-1]
        G = q.shape[0] // Hkv
        npg, m = c._npg(), c.n_open()
        sc = c.page_scores(q)[:, :npg]                                # (Hkv, npg), page 0 = -inf (exact)
        K = dequant_keys(c)                                           # (n_comp, Hkv, D) original domain
        if not checked:                                               # once: equal to the codec's own dequant (first 4096)
            n0, c.n_comp = c.n_comp, 4096
            ref = c.dequant()[0]
            c.n_comp = n0
            err = float((ref - K[:4096]).abs().max())
            print(f"dequant_keys vs dequant (4096 tokens): max abs diff {err:.2e}", flush=True)
            assert err < 1e-4, err
            checked.append(1)
        K = K.float()
        kt, _ = c._tail_v2()
        qs = q.view(Hkv, G, D) * D ** -0.5
        lk = torch.einsum("hgd,thd->hgt", qs, K[:npg * BLK])          # compressed pages
        lw = torch.einsum("hgd,thd->hgt", qs, kt.float())             # exact part (page 0 + raw tail)
        lse = torch.logsumexp(torch.cat([lk, lw], -1), -1, keepdim=True)
        mass = torch.exp(lk - lse).view(Hkv, G, npg, BLK).sum(-1)     # (Hkv, G, npg)
        mass[:, :, 0] = 0                                             # page 0 is read exactly anyway
        o_max, o_sum = mass.amax(1), mass.sum(1)
        mu, lam8, U8, res = paper_summaries(i, c, K)
        z = torch.einsum("hgd,hpdr->hgpr", qs, U8)
        qn2 = (qs * qs).sum(-1)[..., None]
        est = torch.einsum("hgd,hpd->hgp", qs, mu) + 0.5 * ((lam8[:, None] * z * z).sum(-1)
                                                            + res[:, None] * (qn2 - (z * z).sum(-1)))
        est[:, :, 0] = -math.inf
        paper = torch.softmax(est, -1).sum(1)                         # sum over the group of normalised masses
        sel = c._sel[:, :m] if c._sel is not None else None
        for f, (s0, s1) in enumerate(spans):
            if f != rec["fact"]:
                continue
            for p in range(s0 // BLK, (s1 - 1) // BLK + 1):
                if p == 0 or p >= npg:
                    continue
                for h in range(Hkv):
                    rank = lambda v: int((v[h] > v[h, p]).sum())
                    rec["rows"].append(dict(layer=i, head=h, page=p, m=m, npg=npg,
                                            score_rank=rank(sc), oracle_max_rank=rank(o_max), oracle_sum_rank=rank(o_sum),
                                            paper_rank=rank(paper), page_mass=round(float(o_sum[h, p]) / G, 4),
                                            selected=None))
    attend(i, cache)
    if rec is not None:
        c = R.comp[i]
        m = c.n_open()
        for r in rec["rows"]:
            if r["layer"] == i and r["selected"] is None:
                r["selected"] = bool((c._sel[r["head"], :m] == r["page"]).any())


R._attend = hook
out = dict(T=a.T, rho=a.rho, prefill_s=round(prefill_s, 1), prefill_chunk=a.prefill_chunk, timing=R.timing, facts=[])
for f, (k, v) in enumerate(FACTS):
    R.start(snap)
    q = enc(f"\nAs written above, the secret code for the {k} is")
    pos = a.T
    for tok in q[:-1]:
        R.step(tok, pos)
        pos += 1
    rec = dict(fact=f, rows=[])
    lg = R.step(q[-1], pos)                                          # this step generates the answer's first token
    rows, rec = rec["rows"], None
    pos += 1
    got = []
    for _ in range(7):
        got.append(int(lg.argmax()))
        lg = R.step(got[-1], pos)
        pos += 1
    text = R.tok.decode(got)
    m = rows[0]["m"] if rows else 0
    summ = dict(fact=f, want=v, got=text, hit=v in text, pairs=len(rows),
                in_top_m=dict(score=sum(r["score_rank"] < m for r in rows), selected=sum(bool(r["selected"]) for r in rows),
                              oracle_max=sum(r["oracle_max_rank"] < m for r in rows),
                              oracle_sum=sum(r["oracle_sum_rank"] < m for r in rows),
                              paper=sum(r["paper_rank"] < m for r in rows)),
                rows=rows)
    out["facts"].append(summ)
    print(json.dumps({k2: v2 for k2, v2 in summ.items() if k2 != "rows"}), flush=True)
    json.dump(out, open(a.out, "w"))
