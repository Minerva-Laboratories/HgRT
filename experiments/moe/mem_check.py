"""Glance memory mode vs compute mode on one attention layer (Qwen3.6-35B-A3B shapes: 2 KV heads, G 8, D 256), no
model: both caches get the same random keys / values (encoded through the same _encode), then decode steps with
temporally correlated queries (q_t = a q_{t-1} + noise: consecutive selections overlap, as in decode). Per length:
max |out_mem - out_compute| (must be ~0: the same pages are read, from slots), ms per call (graph replay), PCIe page bytes
per step (fetched misses), VRAM (stored) and pinned host bytes of each mode.

    mem_check.py OUT.json [--lengths 32768,153600,262144,524288] [--steps 64] [--cache 1.5] [--corr 0.95]"""
import argparse
import json
import os
import sys
import time

import torch

os.environ.setdefault("FOVEAKV_GQA_GROUP", "8")
os.environ.setdefault("FOVEAKV_HEAD_DIM", "256")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from hgrt.moe.glance_stack import GlanceStack                      # noqa: E402
from hgrt.stack import fg                                          # noqa: E402
from hgrt.moe import kvstore                                       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--lengths", default="32768,153600,262144,524288")
ap.add_argument("--steps", type=int, default=64)
ap.add_argument("--cache", type=float, default=1.5)
ap.add_argument("--corr", type=float, default=0.95)
ap.add_argument("--sbits", type=int, default=4)
a = ap.parse_args()
H, G, D = 2, 8, 256
res = []


def fill(c, T, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    for s0 in range(0, T, 8192):
        n = min(8192, T - s0)
        k = torch.randn(n, H, D, device="cuda", generator=g) * 0.5 + torch.randn(1, H, D, device="cuda", generator=g)
        v = torch.randn(n, H, D, device="cuda", generator=g)
        kvstore.append_rows(c, k.transpose(0, 1), v.transpose(0, 1))


for T in [int(x) for x in a.lengths.split(",")]:
    row = dict(T=T)
    caches = {}
    for mode in ("compute", "mem"):
        torch.cuda.empty_cache()
        m0 = torch.cuda.memory_allocated()
        c = GlanceStack(H, T + 4096, rho=0.2, cluster_win=0, sbits=a.sbits, mem=(mode == "mem"), mem_cache=a.cache)
        fill(c, T, 0)
        c.graph_setup()
        fp = fg.footprint(c)
        row[mode] = dict(vram_MiB=round((torch.cuda.memory_allocated() - m0) / 2**20, 1),
                         host_MiB=round(fp["host"] / 2**20, 1))
        caches[mode] = c
    g = torch.Generator(device="cuda").manual_seed(1)
    q = torch.randn(H * G, D, device="cuda", generator=g)
    diffs, times, pcie = [], {"compute": 0.0, "mem": 0.0}, []
    for t in range(a.steps):
        q = a.corr * q + (1 - a.corr ** 2) ** 0.5 * torch.randn(H * G, D, device="cuda", generator=g)
        k = torch.randn(1, H, D, device="cuda", generator=g)
        v = torch.randn(1, H, D, device="cuda", generator=g)
        outs = {}
        for mode, c in caches.items():
            pos = torch.tensor([c.n], device="cuda")
            c.pre_step()
            b0 = c.mem_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs[mode] = c.graph_attend(q, k, v, pos).clone()
            torch.cuda.synchronize()
            if t >= 4:
                times[mode] += time.perf_counter() - t0
            if mode == "mem" and t > 0:
                pcie.append(c.mem_stats() - b0)
        diffs.append(float((outs["mem"] - outs["compute"]).abs().max()))
    n = a.steps - 4
    row.update(max_abs_diff=max(diffs), ms_per_call={m: round(1000 * v / n, 3) for m, v in times.items()},
               pcie_MB_per_step=round(sum(pcie) / len(pcie) / 1e6, 2), timing="eager calls (graph replay is faster)",
               cache_slots_per_head=caches["mem"].C, kept_pages=caches["mem"].n_open(), pages=caches["mem"]._npg())
    print(json.dumps(row), flush=True)
    res.append(row)
    json.dump(res, open(a.out, "w"), indent=1)
    del caches
