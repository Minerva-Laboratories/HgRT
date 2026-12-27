"""Decode attention read time per token on the MoE model's attention shape (10 layers, 2 KV heads x 256, GQA 8) vs
context length: SparsePage + FoveaKV (stack20; eager and in a CUDA graph), FoveaKV alone (dyn5, eager; dyn5-graph),
exact 16-bit (where it fits).  Caches are filled with random K/V (the read's cost does not depend on the values:
SparsePage opens a fixed 20 % of the pages).  Memory: the cache's stored bytes per layer.

    attn_bench.py OUT.json [--lengths 32768,102400,262144,524288] [--reps 30]"""
import argparse
import json
import time

import os

import torch

os.environ.setdefault("FOVEAKV_HEAD_DIM", "256")          # the MoE's attention shape, before the codec loads
os.environ.setdefault("FOVEAKV_GQA_GROUP", "8")
from hgrt.caches import make_cache
from hgrt.deps import foveakv_gpu
from hgrt.generic.adapters import Dense16, Store
from hgrt.moe import kvstore

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--lengths", default="32768,102400,262144,524288")
ap.add_argument("--reps", type=int, default=30)
ap.add_argument("--arms", default="stack20,stack20-off,dyn5,dyn5-graph,bf16")
a = ap.parse_args()
Hkv, D, G, LAYERS = 2, 256, 8, 10
res = {}


def fill(c, T):
    g = torch.Generator(device="cuda").manual_seed(0)
    for s in range(0, T, 8192):
        n = min(8192, T - s)
        k = torch.randn(Hkv, n, D, device="cuda", generator=g, dtype=torch.bfloat16)
        v = torch.randn(Hkv, n, D, device="cuda", generator=g, dtype=torch.bfloat16)
        kvstore.append_rows(c, k, v)


def timeit(fn):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(a.reps):
        fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / a.reps


for T in [int(x) for x in a.lengths.split(",")]:
    res[T] = {}
    for arm in a.arms.split(","):
        c = st = None
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        q = torch.randn(Hkv * G, D, device="cuda")
        try:
            if arm == "bf16":
                st = Store(Hkv, D, T + 1024)
                st.k[:, :T].normal_(), st.v[:, :T].normal_()
                c = Dense16(st, T, G)
                ms = timeit(lambda: c.attend(q))
                row = dict(eager_ms_layer=round(ms, 3))
            else:
                c = make_cache(arm, Hkv, T + 1024)
                fill(c, T)
                row = {}
                if arm != "dyn5-graph":
                    row["eager_ms_layer"] = round(timeit(lambda: c.attend(q)), 3)
                if hasattr(c, "graph_attend"):
                    c.graph_setup()
                    k = torch.randn(1, Hkv, D, device="cuda")
                    pos = torch.tensor([T], dtype=torch.long, device="cuda")
                    c.pre_step()
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        c.graph_attend(q, k, k, pos)
                    torch.cuda.current_stream().wait_stream(s)
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr):
                        c.graph_attend(q, k, k, pos)
                    row["graph_ms_layer"] = round(timeit(gr.replay), 3)
                fp = foveakv_gpu().footprint(c) if hasattr(c, "kraw") else None
                if fp:
                    row["stored_MiB_layer"] = round((fp["gpu"]) / 2**20, 1)
            row["torch_MiB_layer"] = round((torch.cuda.memory_allocated() - base) / 2**20, 1)
            for k_ in [x for x in row if x.endswith("_ms_layer")]:
                row[k_.replace("_layer", "_10layers")] = round(10 * row[k_], 2)
        except torch.OutOfMemoryError:
            row = dict(oom=True)
        res[T][arm] = row
        print(T, arm, row, flush=True)
        c = st = None
        json.dump(res, open(a.out, "w"))
