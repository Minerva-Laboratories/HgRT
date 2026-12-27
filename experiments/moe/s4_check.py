"""Is the s4 needle miss a format mismatch or a model effect?  kv_gate's prompt (T tokens of BOOK, five planted facts),
prefilled ONCE with the final Glance read (s32: fp32 summaries, clustered pages). Then, on the same codes and layout:

  per fact, at the step that generates the answer's first token, every attention layer / KV head:
    the pages holding the fact's tokens (through the clustering permutation) and their rank under
      s32   the page score with the fp32 summaries (the default)
      s4    the same score with mu and U_1..8 through glance_mla.qsym(., 4) (= the s4 storage, = HgRT GLANCE
            summary_bits 4 and FoveaKV-paper-work e2e_ppl._qsym: per vector, fp16 absmax / 7 scale, round half even,
            [-7, 7]); lamres stays fp32 in both (as in HgRT)
      oracle  the true page mass of the stored keys (sum rule over the group)
    and the top-m overlap of s32 vs s4, the est error |est_s4 - est_s32| (mean, max) and its split into the mean term
    (q . mu) and the spread term, and mu's outlier ratio absmax / rms per vector
  then the answer, generated greedily twice from the same prefill: with s32 summaries, and with s4 summaries swapped in.

    s4_check.py MODEL BOOK OUT.json [--T 8192]"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from hgrt.moe.engine import MoeConfig, MoeRunner          # noqa: E402
from hgrt import glance_mla as gm                         # noqa: E402

FACTS = [("blue lantern", "48213"), ("iron orchard", "70954"), ("quiet harbor", "36180"), ("amber compass", "91527"),
         ("hollow bridge", "25469")]
BLK = 128

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("book")
ap.add_argument("out")
ap.add_argument("--T", type=int, default=8192)
ap.add_argument("--rho", type=float, default=0.2)
ap.add_argument("--prefill-chunk", type=int, default=2048)
ap.add_argument("--host-slots", type=int, default=44)
ap.add_argument("--cpu-threads", type=int, default=2)
ap.add_argument("--vram-margin", type=int, default=1600)
a = ap.parse_args()
mc = MoeConfig(ctx=a.T + 1024, host_slots=a.host_slots, cpu_threads=a.cpu_threads, prefill_chunk=a.prefill_chunk,
               graph_attend=False, vram_margin_mib=a.vram_margin)
mc.sparsepage, mc.foveakv, mc.keep = True, True, a.rho
mc.page_read, mc.summary_bits = "glance", 32
R = MoeRunner(a.model, mc)
enc = lambda s: R.tok.encode(s, add_special_tokens=False).ids
book = enc(open(a.book).read())
facts = [enc(f"\nThe secret code for the {k} is {v}.\n") for k, v in FACTS]
body = a.T - sum(map(len, facts))
ids, last, spans = [], 0, []
for j, f in enumerate(facts):
    cut = int(body * (0.1 + 0.2 * j))
    ids += book[last:cut]
    spans.append((len(ids), len(ids) + len(f)))
    ids += f
    last = cut
ids += book[last:body]
assert len(ids) == a.T
t = time.perf_counter()
snap = R.prefill(ids)
print(f"prefill {time.perf_counter() - t:.1f} s", flush=True)

fp32 = {i: (c.smu.clone(), c.U.clone()) for i, c in R.comp.items()}
q4 = {i: (gm.qsym(c.smu, 4), gm.qsym(c.U, 4)) for i, c in R.comp.items()}


def use(which):
    for i, c in R.comp.items():
        c.smu.copy_((fp32 if which == "s32" else q4)[i][0])
        c.U.copy_((fp32 if which == "s32" else q4)[i][1])


def page_of(c):
    """(Hkv, n) stored page of each original token < raw0 (clustered segments through their permutation)"""
    n = c.raw0
    pg = (torch.arange(n) // BLK)[None].repeat(c.Hkv, 1)
    for s0, e in c.segs:
        P = c.perm[s0]                                                # stored index j holds token s0 + P[h, j]
        for h in range(c.Hkv):
            pg[h, s0 + P[h]] = (s0 + torch.arange(e - s0)) // BLK
    return pg


def dequant_keys(c):
    return torch.cat([R_keys(c, a0, min(c.n_comp, a0 + 4096)) for a0 in range(0, c.n_comp, 4096)])


def R_keys(c, a0, a1):
    unpack = lambda p: torch.stack([(p >> (2 * i)) & 3 for i in range(4)], -1).view(c.Hkv, a1 - a0, -1).long()
    ch, cl = unpack(c.khi[:, a0:a1].to(c.dev)), unpack(c.klo[:, a0:a1].to(c.dev))
    lev = c.k16[(ch << 2) | cl]
    gl = c.glut["k"].view(-1, c.glut_stride or 1024)
    hh = torch.arange(c.Hkv, device=c.dev)[:, None] if c.glut_stride else 0
    g = gl[hh, c.kg8[:, a0:a1].to(c.dev).long()][..., None]
    mu = c.kmu.float().repeat_interleave(BLK, 1)[:, a0:a1]
    return ((g * lev + mu) @ c.R).transpose(0, 1)


pages = {i: page_of(c) for i, c in R.comp.items()}
mu_stats = {}
for i, c in R.comp.items():
    npg = c._npg()
    m = c.smu[:, 1:npg]
    ratio = (m.abs().amax(-1) / m.pow(2).mean(-1).sqrt().clamp_min(1e-30))
    zero = (gm.qsym(m, 4) == 0).float().mean()
    mu_stats[i] = dict(mu_absmax_over_rms_median=round(float(ratio.median()), 2), mu_absmax_over_rms_max=round(float(ratio.max()), 2),
                       mu_frac_zero_s4=round(float(zero), 3))
print("mu", json.dumps(mu_stats), flush=True)

rec = None
attend = R._attend


def hook(i, cache):
    if rec is not None:
        c = R.comp[i]
        q = R.b["q"][i][0, :, 0].float()
        npg, m = c._npg(), c.n_open()
        G = q.shape[0] // c.Hkv
        out = {}
        for which in ("s32", "s4"):
            use(which)
            out[which] = c.page_scores(q)[:, :npg].clone()
        use("s32")
        qs = (q * c.scale).view(c.Hkv, G, -1)
        d_mean = torch.einsum("hgd,hpd->hgp", qs, (q4[i][0] - fp32[i][0])[:, :npg])[:, :, 1:].abs()
        K = dequant_keys(c).float()
        kt, _ = c._tail_v2()
        lk = torch.einsum("hgd,thd->hgt", qs, K[:npg * BLK])
        lw = torch.einsum("hgd,thd->hgt", qs, kt.float())
        lse = torch.logsumexp(torch.cat([lk, lw], -1), -1, keepdim=True)
        mass = torch.exp(lk - lse).view(c.Hkv, G, npg, BLK).sum(-1).sum(1)
        mass[:, 0] = -1
        s0, s1 = spans[rec["fact"]]
        s1 = min(s1, c.raw0)                                          # (a fact in the raw tail is read exactly)
        pg = pages[i]
        rank = lambda v, h, p: int((v[h] > v[h, p]).sum())
        for h in range(c.Hkv):
            fp = sorted(set(pg[h, s0:s1].tolist()))
            if not fp:
                continue
            top32 = set(out["s32"][h].topk(m - 1).indices.tolist())
            top4 = set(out["s4"][h].topk(m - 1).indices.tolist())
            rec["rows"].append(dict(layer=i, head=h, m=m, npg=npg, fact_pages=fp,
                                    s32_rank=[rank(out["s32"], h, p) for p in fp], s4_rank=[rank(out["s4"], h, p) for p in fp],
                                    oracle_rank=[rank(mass, h, p) for p in fp],
                                    fact_mass=round(float(sum(mass[h, p] for p in fp)) / G, 4),
                                    topm_overlap=round(len(top32 & top4) / max(1, m - 1), 3),
                                    dscore_mean=round(float((out["s4"][h, 1:] - out["s32"][h, 1:]).abs().mean()), 4),
                                    dscore_max=round(float((out["s4"][h, 1:] - out["s32"][h, 1:]).abs().max()), 4),
                                    dmean_term_mean=round(float(d_mean[h].mean()), 4),
                                    dmean_term_max=round(float(d_mean[h].max()), 4)))
        del K, lk, lw
    attend(i, cache)


R._attend = hook
res = dict(T=a.T, rho=a.rho, mu=mu_stats, facts=[])
for f, (k, v) in enumerate(FACTS):
    row = dict(fact=f, want=v)
    for which in ("s32", "s4"):
        R.start(snap)
        use(which)
        q = enc(f"\nAs written above, the secret code for the {k} is")
        pos = a.T
        for tok in q[:-1]:
            R.step(tok, pos)
            pos += 1
        if which == "s32":
            rec = dict(fact=f, rows=[])
        lg = R.step(q[-1], pos)
        if which == "s32":
            row["rows"], rec = rec["rows"], None
        pos += 1
        got = []
        for _ in range(7):
            got.append(int(lg.argmax()))
            lg = R.step(got[-1], pos)
            pos += 1
        row[which] = R.tok.decode(got)
        use("s32")
    rows = row["rows"]
    m = rows[0]["m"]
    row["summary"] = dict(
        hit_s32=v in row["s32"], hit_s4=v in row["s4"],
        fact_pages_in_top_s32=sum(any(r_ < m - 1 for r_ in r["s32_rank"]) for r in rows),
        fact_pages_in_top_s4=sum(any(r_ < m - 1 for r_ in r["s4_rank"]) for r in rows),
        in_top_oracle=sum(any(r_ < m - 1 for r_ in r["oracle_rank"]) for r in rows), pairs=len(rows),
        topm_overlap_mean=round(sum(r["topm_overlap"] for r in rows) / len(rows), 3),
        dscore_mean=round(sum(r["dscore_mean"] for r in rows) / len(rows), 4))
    print(json.dumps({k2: v2 for k2, v2 in row.items() if k2 != "rows"}), flush=True)
    res["facts"].append(row)
    json.dump(res, open(a.out, "w"))
