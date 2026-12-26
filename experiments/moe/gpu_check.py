"""The ggml mul_mat_id expert path on the GPU (csrc/moe_ggml.cpp: ggml's own quantised CUDA kernels) against
the dequantised fp32 reference, on 8 experts of layers 0 and 39; time per call and expert upload rate.

Needs the GPU lock and gpu_watch (gpu_run.sh).  MOE_CPU=1 runs the same graph on ggml's CPU backend (check only).
"""
import os
import sys
import time

import numpy as np

from hgrt.moe import gpu
from hgrt.moe.cpu import dequant
from hgrt.moe.gguf_index import GGUF, ExpertTable

cuda = not os.environ.get("MOE_CPU")
path = os.environ.get("HGRT_MOE_GGUF", "/home/alex/models-nvme/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
table = ExpertTable(GGUF(path))
rng = np.random.default_rng(0)
f = open(path, "rb", buffering=0)
n = 8
for layer in (0, 39):
    parts = table.slices(layer, 0).parts
    recs = []
    for e in range(n):
        rec = []
        for off, nb, *_ in table.slices(layer, e).parts:
            f.seek(off)
            rec.append(np.frombuffer(f.read(nb), np.uint8).copy())
        recs.append(rec)
    slots = gpu.ExpertSlots(n, [q[2] for q in parts], cuda=cuda)
    t = time.perf_counter()
    for e in range(n):
        slots.load(e, recs[e])
    up = sum(x.nbytes for r in recs for x in r) / (time.perf_counter() - t) / 1e9
    x = rng.standard_normal(2048).astype(np.float32)
    p = np.full(n, 1 / n, np.float32)
    ref = np.zeros(2048, np.float32)
    for rec, pe in zip(recs, p):
        g_, u_, d_ = [dequant(q[2], b, q[3] * q[4]).reshape(q[3], q[4]) for b, q in zip(rec, parts)]
        g = g_ @ x
        ref += pe * (d_ @ (g / (1 + np.exp(-g)) * (u_ @ x)))
    y = slots.run(np.arange(n), p, x)
    print(f"layer {layer}: relative error {np.linalg.norm(y - ref) / np.linalg.norm(ref):.2e}", flush=True)
    ts = []
    for _ in range(100 if cuda else 3):
        t = time.perf_counter()
        slots.run(np.arange(n), p, x)
        ts.append(time.perf_counter() - t)
    where = "cuda" if cuda else "cpu"
    print(f"  {n} experts, batch 1, {where}: median {np.median(ts) * 1e3:.3f} ms; load {up:.2f} GB/s", flush=True)
    slots.close()
