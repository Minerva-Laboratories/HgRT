"""Real-activation parity of the designed FoveaKV read (Mercurius-0.5, every MLA layer), as the llama.cpp v3 checkpoint
gate: a 1,331-token fw text, prompt 1,300 (compressed prefill: rows 1024..1299 read 896 coded tokens), then 30 decode
rows teacher-forced one token per step (CUDA graph). For every MLA layer the engine's attention outputs (latent, per
head) of the prompt rows >= 1024 and of the decode rows are compared with an fp64 reference of the read computed from
the same cache state (codes decoded unrotated, x_hat = M_b + s (g lev) @ R; exact rows from the ring; 1 / rms as
stored), for --ir fp16 and fp32. Reported per layer: max and median relative L2 error over rows, and with --hot 0 / 1 (where
Mercurius-Pipeline's refined count equals HgRT's) the max error against its mla_reference on the rows whose decode-rule
exact set equals the read's (decode rows, prompt rows 1024..1150).

    python experiments/mercurius05/parity_real.py CKPT --ir fp16 --out parity.json
"""
import argparse
import json
import math
import os
import sys

import torch
from tokenizers import Tokenizer

from hgrt.foveakv_mla import nested_codebook
from hgrt.mercurius_packed import PackedMercuriusEngine

FW = "/media/alex/EXT_DISK/mercurius/v2-smoke/data/fw_smoke.txt"
ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default=os.environ.get("HGRT_MERCURIUS05"))
ap.add_argument("--ir", default="fp16", choices=["fp16", "fp32"])
ap.add_argument("--prompt", type=int, default=1300)
ap.add_argument("--decode", type=int, default=30)
ap.add_argument("--hot", type=float, default=None, help="override the checkpoint's hot fraction (0 / 1: Pipeline check)")
ap.add_argument("--pipeline", default=os.path.expanduser("~/Desktop/Mercurius-Pipeline"))
ap.add_argument("--out", required=True)
a = ap.parse_args()
tok = Tokenizer.from_file(os.path.join(a.ckpt, "tokenizer.json"))
ids = tok.encode(open(FW).read(40000), add_special_tokens=False).ids[:a.prompt + a.decode + 1]
e = PackedMercuriusEngine(a.ckpt, Tmax=2048, maxM=1, fovea_ir=a.ir)
if a.hot is not None:
    e.kvc = dict(e.kvc, hot_frac=a.hot)
mla = [d for d in e.layers if d["kind"] == "mla"]
cap = {id(d): [] for d in mla}
_pf, _att = e._pf_fovea_attn, e._fovea_attend


def snap(d):
    keys = ("f_cc", "f_gc", "f_cr", "f_gr", "f_Mc", "f_Mr", "f_ir", "f_ring_c", "f_ring_r")
    return {k: d[k].clone() for k in keys}


def pf_hook(d, qr, ql, M, c0, olat):
    _pf(d, qr, ql, M, c0, olat)
    if c0 >= 1024:
        cap[id(d)].append(("prefill", qr.clone(), ql.clone(), list(range(c0, c0 + M)), olat[:M].clone(), snap(d),
                           max(0, (c0 - 128) // 128 * 128)))


def att_hook(d, q_rope, q_lat, q_rr, q_lr, M, olat):
    _att(d, q_rope, q_lat, q_rr, q_lr, M, olat)
    t = int(e.posM[0])
    cap[id(d)].append(("decode", q_rope.clone(), q_lat.clone(), [t], olat[:M].clone(), snap(d),
                       max(0, (t + 1 - 128) // 128 * 128)))


e._pf_fovea_attn, e._fovea_attend = pf_hook, att_hook
e.reset()
e.prefill(ids[:a.prompt])
e.calibrate_fovea()
e.free_prefill()
for i in range(a.prompt, a.prompt + a.decode):                 # eager decode rows (hooks run; graph == eager tested)
    e._run([ids[i]], use_graph=False)
    e.pos.add_(1)

bnd16, lut16, lut4, Df, Dc = nested_codebook()
lut16, lut4 = lut16.cuda(), lut4.cuda()
sfk, sfv, sck, scv, srf, src = e.f_shr
ref_mod = None
if a.hot in (0.0, 1.0) and os.path.isdir(os.path.join(a.pipeline, "src", "mercurius")):
    sys.path.insert(0, os.path.join(a.pipeline, "src"))
    from mercurius.quant.glance import reference as ref_mod


def decoded(S, d, n):
    """fp64 unrotated decodes of tokens [0, n): {(plane, role): (n, C)} latent, {plane: (n, 64)} k_rope."""
    def dec(codes, gains, M, cod, hd, R, lut, sel, sh):
        c = codes[:n]
        idx = torch.stack([c & 15, c >> 4], -1).view(n, -1).long()
        lev = lut.double()[sel(idx)].view(n, -1, hd)
        g = torch.exp(cod.lo.double() + (gains[:n].view(n, -1).double() + 0.5) / cod.n * cod.span.double()) / math.sqrt(hd)
        Mt = M.double()[torch.arange(n, device="cuda") // 128].view(n, -1, hd)
        return (Mt + (g.unsqueeze(-1) * lev * sh) @ R.double()).view(n, -1)
    f, co = (lambda i: i), (lambda i: i >> 2)
    Xc = {(pl, ro): dec(S["f_cc"], S["f_gc"], S["f_Mc"], d["cod_c"], 128, e.f_R, lut16 if pl == "f" else lut4,
                        f if pl == "f" else co, {"fk": sfk, "fv": sfv, "ck": sck, "cv": scv}[pl + ro])
          for pl in "fc" for ro in "kv"}
    Xr = {pl: dec(S["f_cr"], S["f_gr"], S["f_Mr"], d["cod_r"], 64, e.f_R64, lut16 if pl == "f" else lut4,
                  f if pl == "f" else co, srf if pl == "f" else src) for pl in "fc"}
    return Xc, Xr


res = []
for li, d in enumerate(e.layers):
    if d["kind"] != "mla":
        continue
    G, H, r, RW = d["G"], d["Hh"], d["r"], d["f_ring_c"].shape[0]
    grp = torch.arange(H, device="cuda") // (H // G)
    scale = d["D"] ** -0.5
    errs, perrs = [], []
    for kind, qr, ql, ts, out, S, nc in cap[id(d)]:
        tmax = ts[-1]
        Xc, Xr = decoded(S, d, nc) if nc else ({}, {})
        e_idx = torch.arange(nc, tmax + 1, device="cuda")
        xc = torch.zeros(tmax + 1, r, device="cuda", dtype=torch.float64)
        xr = torch.zeros(tmax + 1, 64, device="cuda", dtype=torch.float64)
        xc[nc:] = S["f_ring_c"][e_idx % RW].double()
        xr[nc:] = S["f_ring_r"][e_idx % RW].double()
        irh = S["f_ir"][:tmax + 1].double()[:, grp].T * scale            # (H, T)
        for j, t in enumerate(ts):
            n = t + 1
            q_r, q_l = qr[j].double(), ql[j].double()
            sx = (q_r @ xr[:n].T + q_l @ xc[:n].T) * irh[:, :n]
            if nc:
                kf = lambda X, Y: (q_r @ Y[:nc].T + q_l @ X[:nc].T) * irh[:, :nc]
                scc, scf = kf(Xc["c", "k"], Xr["c"]), kf(Xc["f", "k"], Xr["f"])
                lse = torch.logsumexp(torch.cat([scc, sx[:, nc:]], -1), -1, keepdim=True)
                lp = (scc - lse).amax(0)
                k = min(math.ceil(e.kvc["hot_frac"] * (t + 1)), nc)
                if k > 0:                                        # exactly k, ties by ascending position
                    top = lp.topk(min(k + 1, nc)).values
                    th = top[k - 1]
                    tie = lp == th
                    hotm = (lp > th) | (tie & (tie.cumsum(0) <= k - int((lp > th).sum())))
                    gap = float(top[k - 1] - top[k]) if k < nc else float("inf")   # ranking margin at the boundary
                else:
                    hotm, gap = torch.zeros(nc, dtype=torch.bool, device="cuda"), float("inf")
                S_ = torch.cat([torch.where(hotm, scf, scc), sx[:, nc:]], -1)
                V = torch.cat([torch.where(hotm[:, None], Xc["f", "v"][:nc], Xc["c", "v"][:nc]), xc[nc:n]], 0)
            else:
                S_, V, gap = sx, xc[:n], float("inf")
            ref = torch.softmax(S_, -1) @ V
            errs.append((float((out[j].double() - ref).norm() / ref.norm()), gap, t))
            if ref_mod is not None and nc:
                T = n
                cc = torch.cat([Xc["c", "k"][:nc], xc[nc:n]]) if nc else xc[:n]
                lev = ((torch.cat([Xc["c", "k"][:nc], xc[nc:n]]), torch.cat([Xc["f", "k"][:nc], xc[nc:n]]),
                        torch.cat([Xc["f", "k"][:nc], xc[nc:n]])),
                       (torch.cat([Xc["c", "v"][:nc], xc[nc:n]]), torch.cat([Xc["f", "v"][:nc], xc[nc:n]]),
                        torch.cat([Xc["f", "v"][:nc], xc[nc:n]])),
                       (torch.cat([Xr["c"][:nc], xr[nc:n]]), torch.cat([Xr["f"][:nc], xr[nc:n]]),
                        torch.cat([Xr["f"][:nc], xr[nc:n]])))
                psel = torch.ones(1, T // 128 + 1, dtype=torch.bool, device="cuda")
                # Pipeline's exact set is the decode rule at qpos: for a prompt row it is reproduced by qpos with the
                # same retired prefix (rows c0 .. c0 + 126), others are skipped
                if max(0, (t + 1 - 128) // 128 * 128) == nc:
                    o, _, _ = ref_mod.mla_reference(q_l[None], q_r[None], xc[:n], xr[:n], S["f_ir"][:n].double(),
                                                    psel[:, :max(1, T // 128)], torch.tensor([t], device="cuda"), lev,
                                                    scale, [1.0] if a.hot else [], [2] if a.hot else [], "max", sinks=0,
                                                    rule="runtime")
                    perrs.append(float((out[j].double() - o[0]).norm() / o[0].norm()))
    errs.sort()
    rec = {"layer": li, "ir": a.ir, "hot": e.kvc["hot_frac"], "rows": len(errs), "max_rel_l2": errs[-1][0],
           "median_rel_l2": errs[len(errs) // 2][0], "worst_row": errs[-1][2],
           "worst_row_rank_margin": errs[-1][1],        # fp64 lp gap between the k-th and (k+1)-th coded token
           "rows_above_1e-4": sum(x[0] > 1e-4 for x in errs)}
    if perrs:
        rec.update(pipeline_rows=len(perrs), pipeline_max_rel_l2=max(perrs))
    res.append(rec)
    print(json.dumps(rec), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
