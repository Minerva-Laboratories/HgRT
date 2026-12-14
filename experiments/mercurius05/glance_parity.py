"""Per-layer parity of the Glance + FoveaKV 2+2+2 decode read (kv read "glance") against the training student's Python
read (Mercurius-Pipeline src/mercurius/quant/glance: codec.MLAKV, selector.select, reference.mla_reference) on the same
cache and queries.

    python experiments/mercurius05/glance_parity.py CKPT --pipeline ~/Desktop/Mercurius-Pipeline/src --T 4096 --P 3072

The engine prefills the first P tokens of a text, switches to the Glance read at the boundary and is fed the next T - P
tokens teacher-forced in 8-row blocks (eager, so every MLA layer's inputs and outputs can be recorded). Per MLA layer it
records the cache rows each step writes (latent, RoPE key, 1/rms as cached), the prefill queries the clustering metric
uses, and for every --every-th block the queries, the selected page lists and the latent output. Then per layer:
  codes    the engine's CB6 planes / gain codes vs codec.MLAKV.encode of the same exact rows (tokens the engine encoded)
  layout   the engine's clustered token map vs selector.select's
  pages    per row: the engine's selected pages vs selector.select's (Jaccard; rows identical)
  output   rel. L2 per (row, head) of the engine's o_lat against reference.mla_reference (fp64) with (a) the
           reference's own selection and (b) the engine's selection; for scale, each against the exact read.
Summary start: selector._start is replaced by the runtime's rule (docs/PORT_GLANCE_FOVEAKV.md Q1: every page starts from
its complete 128-page group's slice) so both sides summarise with the same start.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default=os.environ.get("HGRT_MERCURIUS05"))
ap.add_argument("--pipeline", default=os.path.expanduser("~/Desktop/Mercurius-Pipeline/src"))
ap.add_argument("--text", default="/media/alex/EXT_DISK/mercurius/v2-smoke/data/fw_smoke.txt")
ap.add_argument("--T", type=int, default=4096)
ap.add_argument("--P", type=int, default=3072)
ap.add_argument("--rows", type=int, default=8)
ap.add_argument("--every", type=int, default=8, help="record every n-th block of rows")
ap.add_argument("--read", default="designed", choices=["designed", "0.3.1"], help="the engine's fovea_read (exact rows)")
ap.add_argument("--ir", default="fp16", choices=["fp16", "fp32"], help="the engine's fovea_ir")
ap.add_argument("--pages", default="clustered", choices=["clustered", "contiguous"])
ap.add_argument("--sbits", type=int, default=32, choices=[32, 4], help="summary storage (4: s4, the reference quantizes its summaries with qsym)")
ap.add_argument("--mode", default="compute", choices=["compute", "memory"])
ap.add_argument("--cache", type=float, default=4)
ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.pipeline)
from mercurius.quant.glance import codec as C, reference as REF, selector as SEL  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from hgrt import glance_mla as gm  # noqa: E402
from hgrt.mercurius_packed import PackedMercuriusEngine  # noqa: E402

C.ENCODE_IMPL = "torch"
tok = AutoTokenizer.from_pretrained(a.ckpt)
ids = tok(open(a.text).read(200000 if a.T <= 16384 else 2000000), add_special_tokens=False).input_ids[:a.T]
assert len(ids) == a.T
gl = {"pages": a.pages, "summary_bits": a.sbits, "mode": a.mode, "cache": a.cache}
e = PackedMercuriusEngine(a.ckpt, Tmax=a.T + 64, maxM=a.rows, glance=gl, fovea_read=a.read, fovea_prefill="exact",
                          fovea_ir=a.ir)
mla = [d for d in e.layers if d["kind"] == "mla"]
lid = {id(d): i for i, d in enumerate(mla)}
rec = [dict(rows=[], qa=[], blocks=[]) for _ in mla]
state = {"record": False}
orig_dec, orig_mom = e._glance_decode, e._glance_moments


def dec(d, M, ql, qlr, olat):
    orig_dec(d, M, ql, qlr, olat)
    R = rec[lid[id(d)]]
    pos = e.posM[:M].clone()
    RW = d["f_ring_c"].shape[0]
    R["rows"].append((d["f_ring_c"][pos % RW].clone(), d["f_ring_r"][pos % RW].clone(), d["f_ir"][pos].float()))
    if state["record"]:
        R["blocks"].append(dict(pos=pos.cpu(), qr=e.b_qr[:M].clone(), ql=ql.clone(), olat=olat.clone(),
                                plist=e.g_plist.view(e.maxM, -1)[:M].clone(), npsel=e.g_npsel[:M].clone(),
                                exactn=exact_n(M)))


def exact_n(M):
    """per row: (sets of exactly ceil(f cnt) slots?) from the engine's ranks, thresholds and tie slots"""
    ok = []
    for m in range(M):
        n, c = int(e.g_nslot[m]), int(e.g_cnt[m])
        rk = e.f_lp[m * e.Tmax:m * e.Tmax + n]
        th = e.g_thr[4 * m:4 * m + 4]
        ties = th[2:].view(torch.int32)
        s = torch.arange(n, device=rk.device)
        for lv, f in enumerate(e.g_f):
            k = math.ceil(f * c) if f > 0 else 0
            got = int(((rk > th[lv]) | ((rk == th[lv]) & (s <= int(ties[lv])))).sum()) if k else 0
            ok.append(got == k)
    return all(ok)


def mom(d, qr, ql, pos):
    orig_mom(d, qr, ql, pos)
    sel = (pos % 4 == 0).nonzero()[:, 0]
    rec[lid[id(d)]]["qa"].append(torch.cat([qr[sel], ql[sel]], -1).float().cpu())


e._glance_decode, e._glance_moments = dec, mom
tgt = torch.tensor(ids, device="cuda")
with torch.no_grad():
    e.reset()
    e.ensure_prefill(a.P)
    e.prefill(ids[:a.P])
    e.calibrate_fovea()
    e.free_prefill()
    t0 = time.time()
    for b, p0 in enumerate(range(a.P, a.T, a.rows)):
        state["record"] = b % a.every == a.every - 1
        e.toks[:a.rows].copy_(tgt[p0:p0 + a.rows])
        torch.arange(p0, p0 + a.rows, device="cuda", out=e.posM[:a.rows])
        e._rows(a.rows, True)
        for d in e.layers:
            if d["kind"] == "gdn2":
                d["conv"].copy_(d["conv_slots"][a.rows - 1]); d["S"].copy_(d["S_slots"][a.rows - 1])
        e.pos.add_(a.rows)
    torch.cuda.synchronize()
print(f"decode {time.time() - t0:.1f} s", flush=True)

real_start = SEL._start


def start_rule(B, D, rk, device):
    G = 4
    full = gm.summary_start(G, D, device)
    return full.view(G, 128, D, rk)[:, :B // G].reshape(B, D, rk)


SEL._start = start_rule
if a.sbits == 4:                                            # s4 summaries on the reference side
    _pe = SEL.page_est
    SEL.page_est = lambda qs, GS, sig: _pe(qs, dict(GS, mu=gm.qsym(GS["mu"], 4), U=gm.qsym(GS["U"], 4)), sig)
# the reference needs GPU memory: keep only what it reads (on the host), free the engine
KEEP = ("r", "G", "D", "c", "kr", "f_ir", "g_cc", "g_c2", "g_c3", "g_rc", "g_r3", "f_gc", "f_gr", "g_tmap")
cpu = lambda x: x.cpu() if torch.is_tensor(x) else x
mla = [{k_: cpu(d[k_][:a.P] if k_ in ("c", "kr") else d[k_]) for k_ in KEEP} for d in mla]
for R in rec:
    R["rows"] = [tuple(cpu(x) for x in t) for t in R["rows"]]
    R["blocks"] = [{k_: cpu(v) for k_, v in b.items()} for b in R["blocks"]]
glance_cfg, g_f, sinks, rule = e.glance, e.g_f, e.f_sinks, "runtime" if e.f_rule else "sliding"
del e
import gc
gc.collect()
torch.cuda.empty_cache()
gpu = lambda x: x.cuda() if torch.is_tensor(x) else x
P, T = a.P, a.T
out = []
for li, d in enumerate(mla):
    d = {k_: gpu(v) for k_, v in d.items()}
    R = rec[li]
    R["rows"] = [tuple(gpu(x) for x in t) for t in R["rows"]]
    R["blocks"] = [{k_: gpu(v) for k_, v in b.items()} for b in R["blocks"]]
    r, G = d["r"], d["G"]
    c = torch.cat([d["c"][:P]] + [x[0] for x in R["rows"]])
    kr = torch.cat([d["kr"][:P]] + [x[1] for x in R["rows"]])
    ir = torch.cat([d["f_ir"][:P].float()] + [x[2] for x in R["rows"]])
    assert c.shape[0] == T
    res = {"layer": li, "rank": r}
    # codes
    Tp = -(-T // 128) * 128
    pad = lambda x: torch.nn.functional.pad(x.float(), (0, 0, 0, Tp - T))
    kv = C.MLAKV.encode(pad(c), pad(kr), C.GainGrid(), P, 0, True)
    Te = T - 128                                              # tokens the engine has encoded
    nch = r // 128
    mine = lambda x, n: x[:Te].view(Te, n, -1).permute(1, 0, 2)
    eq = lambda u, v: float((u == v).float().mean())
    res["codes_equal"] = {} if a.mode == "memory" else {"c": eq(mine(d["g_cc"], nch), kv.K.X.c[:, :Te]), "p2": eq(mine(d["g_c2"], nch), kv.K.p2[:, :Te]),
                          "p3": eq(mine(d["g_c3"], nch), kv.K.p3[:, :Te]), "gain": eq(d["f_gc"][:Te].T, kv.K.X.g[:, :Te]),
                          "rope_c": eq(mine(d["g_rc"], 1), kv.KR.X.c[:, :Te]), "rope_p3": eq(mine(d["g_r3"], 1), kv.KR.p3[:, :Te]),
                          "rope_gain": eq(d["f_gr"][:Te][None], kv.KR.X.g[:, :Te])}
    # selection: the reference's own, from the same queries / keys
    B = R["blocks"]
    qpos = torch.cat([x["pos"] for x in B]).cuda()
    qr_ = torch.cat([x["qr"] for x in B]).double()
    ql_ = torch.cat([x["ql"] for x in B]).double()
    q_abs = torch.cat([qr_, ql_], -1).float().permute(1, 0, 2).contiguous()
    qa_pre = torch.cat(R["qa"]).permute(1, 0, 2).cuda() if R["qa"] else None
    psel, tmap = SEL.select(q_abs, SEL.KeyRows(kr, c), ir, qpos, P, glance_cfg["keep"], "sum", a.pages, 8,
                            glance_cfg["summary_sigma"], d["D"] ** -0.5, qa_pre=qa_pre)
    Pp = max(0, (P + 1 - 128) // 128)
    res["tmap_equal"] = (None if tmap is None else
                         float((tmap[:Pp * 128].long() == d["g_tmap"][:Pp * 128].long()).float().mean()))
    gnp = psel.shape[1]
    pe = torch.zeros_like(psel)
    rr = 0
    for x in B:
        for i in range(x["pos"].numel()):
            n_ = int(x["npsel"][i])
            pe[rr, x["plist"][i, :n_].long()] = True
            rr += 1
    pr = psel.clone()
    pr[:, 0] |= pe[:, 0]
    inter, union = (pe & pr).sum(1).float(), (pe | pr).sum(1).float().clamp_min(1)
    res["pages_jaccard_mean"] = float((inter / union).mean())
    res["pages_rows_identical"] = float(((pe == pr).all(1)).float().mean())
    res["pages_per_row"] = float(pe.sum(1).float().mean())
    res["exact_n_sets"] = all(x["exactn"] for x in B)
    # outputs
    lev = [[x[:T].double() for x in L] for L in kv.levels(0)]
    o_e = torch.cat([x["olat"] for x in B]).double()
    tm = tmap if tmap is not None else None
    tm_e = d["g_tmap"][:gnp * 128] if a.pages == "clustered" else None
    oa, ob, ox = [], [], []
    RC = max(1, 32 * 4096 // T)                              # reference rows per chunk (fp64 (rows, 16, T) tensors)
    for s0 in range(0, qpos.numel(), RC):
        s1 = min(qpos.numel(), s0 + RC)
        args = (ql_[s0:s1], qr_[s0:s1], c.double(), kr.double(), ir.double())
        common = (qpos[s0:s1], lev, d["D"] ** -0.5, g_f, (1, 2), "mean")
        oa.append(REF.mla_reference(*args, psel[s0:s1], *common, tm, sinks, rule)[0])
        ob.append(REF.mla_reference(*args, pe[s0:s1], *common, tm_e, sinks, rule)[0])
        # exact read
        lg = (torch.einsum("nhd,td->nht", ql_[s0:s1], c.double()) + torch.einsum("nhd,td->nht", qr_[s0:s1], kr.double()))
        lg = lg * d["D"] ** -0.5 * ir.double()[:, torch.arange(16, device="cuda") // (16 // G)].T[None]
        lg = lg.masked_fill(torch.arange(T, device="cuda")[None, None] > qpos[s0:s1, None, None], -math.inf)
        ox.append(torch.einsum("nht,td->nhd", lg.softmax(-1), c.double()))
    oa, ob, ox = torch.cat(oa), torch.cat(ob), torch.cat(ox)
    rel = lambda u, v: ((u - v).norm(dim=-1) / v.norm(dim=-1).clamp_min(1e-30))
    for name, (u, v) in {"engine_vs_ref_own_sel": (o_e, oa), "engine_vs_ref_engine_sel": (o_e, ob),
                         "ref_vs_exact": (oa, ox), "engine_vs_exact": (o_e, ox)}.items():
        x = rel(u, v).flatten()
        res[name] = {"median": float(x.median()), "mean": float(x.mean()), "p99": float(x.quantile(0.99)),
                     "max": float(x.max())}
    print(json.dumps(res), flush=True)
    out.append(res)
    del d, kv, lev, oa, ob, ox, c, kr, ir
    R["rows"], R["blocks"] = [], []
    torch.cuda.empty_cache()
SEL._start = real_start
json.dump({"args": vars(a), "glance": {k_: (v if not isinstance(v, dict) else {str(x): y for x, y in v.items()})
                                       for k_, v in glance_cfg.items()}, "layers": out}, open(a.out, "w"), indent=1)
