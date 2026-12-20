"""Decode time and memory of the FoveaKV dyn step (hgrt.dyn.DynGraph, tensor-core kernels), one variant per process:
run it once from each source tree (PYTHONPATH=<tree>/src, its own HGRT_BUILD_DIR) and compare the JSON lines.
Synthetic caches (Hkv KV heads, head size FOVEAKV_HEAD_DIM), LAYERS attention layers, prompt P, one decode position.
  ms_per_token: median time of the LAYERS graph_attend calls of one step (CUDA events), eager and in one CUDA graph
  persistent_MiB: allocated after prefill + graph_setup + bucket (caches, step buffers); working_MiB: peak during the
  steps above that; out: layer 0's eager output saved to OUT (for the old / new max-difference check).
Usage: python fovea_formulation.py P [OUT.pt]   (env BENCH_HKV, BENCH_LAYERS, BENCH_ITERS)"""
import json, os, sys
import numpy as np
import torch

from hgrt.dyn import D, G, DynGraph

HKV = int(os.environ.get("BENCH_HKV", 8))
LAYERS = int(os.environ.get("BENCH_LAYERS", 8))
ITERS = int(os.environ.get("BENCH_ITERS", 50))
P = int(sys.argv[1])
OUT = sys.argv[2] if len(sys.argv) > 2 else None
torch.manual_seed(0)
caches = []
for i in range(LAYERS):
    k = (torch.randn(P + 1, HKV, D, device="cuda") * 0.8).bfloat16()
    v = torch.randn(P + 1, HKV, D, device="cuda").bfloat16()
    k[P // 3:P // 3 + 64] += 2.0
    c = DynGraph(HKV, P + 1024, k_frac=0.1)
    c.prefill(k[:P], v[:P])
    c.graph_setup()
    c.pre_step()
    caches.append((c, k[P][None].float(), v[P][None].float()))
    del k, v
q = torch.randn(HKV * G, D, device="cuda")
pos = torch.full((1,), P, dtype=torch.long, device="cuda")
torch.cuda.synchronize()
persistent = torch.cuda.memory_allocated()
torch.cuda.reset_peak_memory_stats()


def step():
    for c, kn, vn in caches:
        c.graph_attend(q, kn, vn, pos)


def timed(f):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    t = []
    for _ in range(ITERS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); f(); b.record(); torch.cuda.synchronize()
        t.append(a.elapsed_time(b))
    return float(np.median(t))


step()
out0 = caches[0][0].out_g.clone()
eager = timed(step)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    step()
graph = timed(g.replay)
torch.cuda.synchronize()
peak = torch.cuda.max_memory_allocated()
if OUT:
    torch.save({"out": out0.cpu(), "hot": caches[0][0].last_hot.cpu()}, OUT)
print(json.dumps({"P": P, "Hkv": HKV, "D": D, "layers": LAYERS, "bucket": caches[0][0].bucket,
                  "eager_ms_per_token": round(eager, 3), "graph_ms_per_token": round(graph, 3),
                  "persistent_MiB": round(persistent / 2 ** 20, 1), "working_MiB": round((peak - persistent) / 2 ** 20, 1),
                  "gpu": torch.cuda.get_device_name()}))
