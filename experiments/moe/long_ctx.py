"""Decode speed at long filled contexts (default 32K / 64K / 100K of a PG-19 book), with the default reads.

    long_ctx.py MODEL_DIR BOOK.txt OUTDIR [--lengths 32768,65536,102400] [--ctx C] [--n 64] [--set name=value ...]

One prefill to the longest length; the state at each length is saved to OUTDIR/snap<T>.pt (the attention caches whole,
the Gated DeltaNet states, the routes so far), so a later run with the same --ctx reuses it (--reuse).  Per length:
restore that state, re-pick the VRAM set from its routes, then
  free greedy decode of --n tokens: tok/s, ms per token split into GPU / experts / lm_head, tier counts per token,
  NVMe MB per token; then 16 more steps with the attention reads timed alone (synchronised);
memory: VRAM (torch allocated, peak, nvidia-smi), host RSS / anonymous."""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import torch

from hgrt.moe import kvstore
from hgrt.moe.engine import MoeConfig, MoeRunner

BLKB = 128 * 256 // 4 * 2                        # one page's residual (lo) planes, keys + values, one KV head

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("book")
ap.add_argument("outdir")
ap.add_argument("--lengths", default="32768,65536,102400")
ap.add_argument("--ctx", type=int, default=0, help="allocated context (default: longest length + 2048)")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--reuse", action="store_true", help="load saved states instead of prefilling")
ap.add_argument("--only", default="", help="decode only these lengths (default: all)")
ap.add_argument("--set", nargs="*", default=[], help="MoeConfig overrides, name=value")
ap.add_argument("--tag", default="")
a = ap.parse_args()
L = [int(x) for x in a.lengths.split(",")]
ctx = a.ctx or max(L) + 2048
STR = ("cpu_kernel", "host_policy", "prefill_experts", "page_read", "glance_heads")


def _val(k, v):
    if k in STR:
        return v
    if v in ("True", "False"):
        return v == "True"
    return float(v) if "." in v else int(v)


kw = {k: _val(k, v) for k, v in (s.split("=") for s in a.set)}
os.makedirs(a.outdir, exist_ok=True)
out_json = os.path.join(a.outdir, f"long_ctx{a.tag}.json")


def disk():
    for line in open("/proc/diskstats"):
        f = line.split()
        if f[2] == "nvme0n1":
            return int(f[5]) * 512


def mem():
    s = dict(l.split(":", 1) for l in open("/proc/self/status"))
    v = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout)
    return dict(rss_GB=round(int(s["VmRSS"].split()[0]) / 1e6, 2), anon_GB=round(int(s["RssAnon"].split()[0]) / 1e6, 2),
                nvsmi_MiB=v, torch_alloc_MiB=round(torch.cuda.memory_allocated() / 2**20),
                torch_peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20))


t0 = time.time()
R = MoeRunner(a.model, MoeConfig(ctx=ctx, **kw))
print(f"loaded in {time.time() - t0:.0f} s, ctx {ctx}, read {R.mc.kv_read()}", mem(), flush=True)
book = R.tok.encode(open(a.book).read(), add_special_tokens=False).ids
assert len(book) >= max(L) + a.n, len(book)
path = lambda T: os.path.join(a.outdir, f"snap{T}_ctx{ctx}")


def save(T, snap):
    """one file per attention layer (host memory stays small: one layer's cache at a time)"""
    os.makedirs(path(T), exist_ok=True)
    lin = {i: (l.conv_states[0].cpu(), l.recurrent_states[0].cpu()) for i, l in snap["lin"].layers.items()}
    stores = {i: (st.k.cpu(), st.v.cpu(), st.n) for i, st in R.stores.items()}
    for i, c in (R.comp or {}).items():
        torch.save(kvstore.dump(c), os.path.join(path(T), f"cache{i}.pt"))
    torch.save(dict(T=T, lin=lin, stores=stores, counts=R.counts.copy(), last_logits=snap["last_logits"],
                    kv=snap["kv"], comp=R.comp is not None), os.path.join(path(T), "state.pt"))


def load(T):
    from hgrt.generic.adapters import LinCache
    d = torch.load(os.path.join(path(T), "state.pt"), weights_only=False)
    if R.stores is None:
        R._alloc_kv(-(-ctx // 128) * 128)
    if d["comp"]:
        for i, c in R.comp.items():
            kvstore.restore(c, torch.load(os.path.join(path(T), f"cache{i}.pt"), weights_only=False))
    for i, (k, v, n) in d["stores"].items():
        R.stores[i].k.copy_(k), R.stores[i].v.copy_(v)
        R.stores[i].n = n
    lin = LinCache(R.lin_ids)
    for i, (cs, rs) in d["lin"].items():
        lin.layers[i].conv_states[0], lin.layers[i].recurrent_states[0] = cs.cuda(), rs.cuda()
    R.counts[:] = d["counts"]
    return dict(lin=lin, T=T, last_logits=d["last_logits"], kv=d["kv"])


res = dict(ctx=ctx, cfg={k: v for k, v in R.mc.__dict__.items()}, prefill={}, decode={})
if not a.reuse:
    past, p0 = None, 0
    for T in L:
        torch.cuda.reset_peak_memory_stats()
        d0, t = disk(), time.time()
        snap = R.prefill(book[p0:T], past=past, fill_vram=False)
        dt = time.time() - t
        res["prefill"][T] = dict(s=round(dt, 1), tok_s=round((T - p0) / dt, 1), nvme_GB=round((disk() - d0) / 1e9, 1),
                                 gpu_s=round(R.timing["gpu_s"], 1), expert_s=round(R.timing["expert_s"], 1), mem=mem())
        print(f"prefill to {T}: {res['prefill'][T]}", flush=True)
        save(T, snap)
        past, p0 = dict(lin=snap["lin"], T=T), T                 # no decode in between: the caches continue as they are
        json.dump(res, open(out_json, "w"))
    # the saved state is complete: one step from the live caches == one step from the reloaded ones
    R.tiers.set_vram(R.counts, R.n_vram_slots())
    R.start(snap)
    tok = int(snap["last_logits"].argmax())
    la = R.step(tok, L[-1])
    snap2 = load(L[-1])
    R.start(snap2)
    lb = R.step(tok, L[-1])
    res["restore_check_max_abs"] = float(np.abs(la - lb).max())
    print("restore check: max |logit diff|", res["restore_check_max_abs"], flush=True)

timer = [0.0]
attend = R._attend


def timed(i, cache):
    torch.cuda.synchronize()
    t = time.perf_counter()
    attend(i, cache)
    torch.cuda.synchronize()
    timer[0] += time.perf_counter() - t


for T in [int(x) for x in a.only.split(",")] if a.only else L:
    snap = load(T)
    torch.cuda.synchronize()
    R.tiers.set_vram(R.counts, R.tiers.n_slots if R.tiers.slots else R.n_vram_slots())
    R.start(snap)
    torch.cuda.synchronize()
    R.tiers.reset_stats()
    torch.cuda.reset_peak_memory_stats()
    d0, t = disk(), time.time()
    out = R.generate(snap, a.n)
    dt, d1 = time.time() - t, disk()
    steps = len(out) - 1
    tm, st = dict(R.timing), dict(R.tiers.stats)
    row = dict(decode_tok_s=round(steps / dt, 2), ms_per_tok=round(1000 * dt / steps, 1),
               split_ms={k: round(1000 * v / steps, 1) for k, v in tm.items()},
               tiers_per_tok={k: round(v / steps, 3 if k.endswith("_s") else 2) for k, v in st.items()},
               nvme_MB_tok=round((d1 - d0) / steps / 1e6, 1), vram_slots=R.tiers.n_slots, host_slots=R.mc.host_slots,
               mem=mem(), text=R.tok.decode(out)[:200])
    row["host"] = R.host_breakdown()
    if R.ga:                                                     # SparsePage selections, step to step (64 more steps)
        sels = {i: [] for i in R.comp}
        tok, pos = out[-1], T + len(out) - 1
        for _ in range(64):
            lg = R.step(tok, pos)
            tok, pos = int(lg.argmax()), pos + 1
            for i, c in R.comp.items():
                m = c.n_open()
                sels[i].append([set(c._sel[h, :m].tolist()) for h in range(c.Hkv)])
        npg = R.comp[R.attn_ids[0]]._npg()
        ov = [len(a[h] & b[h]) / max(len(b[h]), 1) for i in sels for a, b in zip(sels[i], sels[i][1:]) for h in range(2)]
        cache = {}
        for frac in (0.25, 0.3, 0.4, 0.5):                       # LRU page cache of frac x pages per head: misses/step
            S = int(frac * npg)
            miss = 0
            for i in sels:
                for h in range(2):
                    lru = {}
                    for t, st in enumerate(sels[i]):
                        for pg in st[h]:
                            if pg not in lru:
                                if t > 0:
                                    miss += 1
                                if len(lru) >= S:
                                    del lru[min(lru, key=lru.get)]
                            lru[pg] = t
            cache[frac] = round(miss / 63, 1)
        row["sparsepage"] = dict(pages=npg, opened=R.comp[R.attn_ids[0]].n_open(),
                                 overlap_prev=round(float(np.mean(ov)), 3), lru_miss_pages_per_tok=cache,
                                 lo_plane_KB_per_page_head=round(BLKB / 1024, 1))
    row["graph_attend"] = R.ga
    # the same 16 first steps with eager reads (timed alone, synchronised) for comparison
    ga0 = R.mc.graph_attend
    R.mc.graph_attend = False
    R._attend = timed
    timer[0] = 0.0
    t = time.time()
    R.generate(snap, 17)
    row["eager_reads"] = dict(tok_s=round(16 / (time.time() - t), 2), attn_ms_per_tok=round(1000 * timer[0] / 16, 2))
    R._attend = attend
    R.mc.graph_attend = ga0
    res["decode"][T] = row
    print(f"T={T}:", json.dumps({k: v for k, v in row.items() if k != "text"}), repr(row["text"][:120]), flush=True)
    json.dump(res, open(out_json, "w"))
print("done", flush=True)
