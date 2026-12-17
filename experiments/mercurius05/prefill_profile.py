"""Where a long prefill's time goes, per chunk: wall time of each chunk, and of the MLA attention and the retirement
(encode / summaries) calls inside it (CUDA events summed over the 8 MLA layers), for one arm; optionally the torch
profiler's top kernels over whole chunks (--prof_at chunk starts). The first --L tokens of a PG-19 book.

    python experiments/mercurius05/prefill_profile.py --arm dense4-fovea --L 65536 --prof_at 64512 --out P.jsonl

arms: exact (exact_offload, segment-major), dense4-fovea, dense4-glance-{memory,compute}, compressed-fovea (fovea_offload,
the default FoveaKV arm), compressed-glance-{memory,compute}. One JSONL record: per-chunk [c0, total_ms, attn_ms, retire_ms],
totals, peaks (VRAM allocator, pinned host, RSS).
"""
import argparse
import json
import os
import resource
import time

import torch
from transformers import AutoTokenizer

from hgrt import mercurius_packed as mp

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default=os.environ.get("HGRT_MERCURIUS05"))
ap.add_argument("--arm", required=True, choices=["exact", "dense4-fovea", "dense4-glance-memory", "dense4-glance-compute",
                                                 "compressed-fovea", "compressed-glance-memory", "compressed-glance-compute"])
ap.add_argument("--L", type=int, default=65536)
ap.add_argument("--prof_at", type=int, nargs="*", default=[])
ap.add_argument("--book", default="/home/alex/Desktop/FoveaKV-paper-work/data/long_texts/pg19_1048576/pg19_00.txt")
ap.add_argument("--yarn", type=float, default=0)
ap.add_argument("--tag", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.ckpt)
ids = tok(open(a.book).read(a.L * 6), add_special_tokens=False).input_ids[:a.L]
assert len(ids) == a.L
common = dict(Tmax=a.L + 256, maxM=1, mtp=False, rope_scaling={"type": "yarn", "factor": a.yarn} if a.yarn else None)
kind, _, rest = a.arm.partition("-")
if a.arm == "exact":
    e = mp.PackedMercuriusEngine(a.ckpt, kv="exact", exact_offload=True, **common)
    attn_names, retire_names = ["_x_pf_attn"], ["_x_store"]
elif rest == "fovea":
    e = mp.PackedMercuriusEngine(a.ckpt, fovea_prefill=kind, **common)
    attn_names = ["_pf_dense4_attn" if kind == "dense4" else "_pf_fovea_attn"]
    retire_names = ["_pf_fovea_retire"]
else:
    e = mp.PackedMercuriusEngine(a.ckpt, glance={"summary_bits": 4, "mode": rest.split("-")[1], "cache": 2.0},
                                 fovea_prefill=kind, **common)
    attn_names = ["_pf_dense4_attn" if kind == "dense4" else "_glance_pf_attn"]
    retire_names = ["_glance_pf_retire"]

acc = {"attn": [], "retire": []}


def timed(name, key):
    f = getattr(e, name)

    def w(*args, **kw):
        s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s0.record()
        out = f(*args, **kw)
        s1.record()
        acc[key].append((s0, s1))
        return out
    setattr(e, name, w)


for n in attn_names:
    timed(n, "attn")
for n in retire_names:
    timed(n, "retire")
ev = lambda k: sum(s0.elapsed_time(s1) for s0, s1 in acc[k])
chunks, prof = [], {}
t_last = [None]
if a.prof_at and a.arm != "exact":
    from torch.profiler import ProfilerActivity, profile
    rows = e._pf_rows

    def prow(M):
        c0 = int(e.pf["c0"]) if "c0" in e.pf else -1
        if c0 in a.prof_at:
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                rows(M)
                torch.cuda.synchronize()
            prof[c0] = p.key_averages().table(sort_by="cuda_time_total", row_limit=20, max_name_column_width=60)
        else:
            rows(M)
    e._pf_rows = prow


def on_chunk(c0, M, hn):
    torch.cuda.synchronize()
    t = time.time()
    chunks.append([c0, round((t - t_last[0]) * 1e3, 1), round(ev("attn"), 1), round(ev("retire"), 1)])
    acc["attn"].clear(); acc["retire"].clear()
    t_last[0] = time.time()


with torch.no_grad():
    e.reset()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    t_last[0] = t0
    e.prefill(ids, on_chunk=None if a.arm == "exact" else on_chunk)
    torch.cuda.synchronize()
    t_pf = time.time() - t0
host = 0
for d in e.layers:
    for k, v in d.items():
        if isinstance(v, torch.Tensor) and not v.is_cuda and v.is_pinned():
            host += v.numel() * v.element_size()
r = {"arm": a.arm, "tag": a.tag, "L": a.L, "yarn": a.yarn, "prefill_s": round(t_pf, 2),
     "attn_s": round(sum(c[2] for c in chunks) / 1e3, 2) if chunks else round(ev("attn") / 1e3, 2),
     "retire_s": round(sum(c[3] for c in chunks) / 1e3, 2) if chunks else round(ev("retire") / 1e3, 2),
     "prefill_peak_MiB": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1), "pinned_host_MiB": round(host / 2 ** 20, 1),
     "host_peak_rss_GiB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2),
     "env": {k: v for k, v in os.environ.items() if k.startswith("HGRT_") and k not in ("HGRT_MERCURIUS05", "HGRT_BUILD_DIR")},
     "chunks": chunks}
print(json.dumps({k: v for k, v in r.items() if k != "chunks"}), flush=True)
for c0, tbl in prof.items():
    print(f"--- profile chunk c0={c0}\n{tbl}", flush=True)
open(a.out, "a").write(json.dumps(r) + "\n")
