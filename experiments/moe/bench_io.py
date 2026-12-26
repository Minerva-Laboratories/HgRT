"""CPU-side costs on real data: (1) the demand misses of a routing trace read by O_DIRECT at several queue
depths against mmap page faults, the same records in the same order; (2) the CPU expert kernel.

    python experiments/moe/bench_io.py TRACE_DIR [--tokens 32] [--host-slots 52]"""
import argparse
import mmap
import os
import time

import numpy as np

from hgrt.moe import cpu
from hgrt.moe.gguf_index import GGUF, ExpertTable
from hgrt.moe.policy import Slots
from hgrt.moe.reader import ExpertReader

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("--gguf", default=os.path.expanduser("~/models-nvme/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"))
ap.add_argument("--tokens", type=int, default=32)
ap.add_argument("--warmup", type=int, default=128)
ap.add_argument("--vram-slots", type=int, default=36)
ap.add_argument("--host-slots", type=int, default=52)
a = ap.parse_args()
table = ExpertTable(GGUF(a.gguf))
ids = np.stack([np.load(os.path.join(a.trace, f"layer_{l:02d}.npz"))["ids"][0] for l in range(table.n_layers)])

# demand misses per (token, layer): a fixed hot VRAM set from the warmup, then a heat-LRU host pool
batches = []
vram = [set(np.argsort(-np.bincount(ids[l, :a.warmup].ravel(), minlength=256))[:a.vram_slots]) for l in range(40)]
host = [Slots(a.host_slots, "heat") for _ in range(40)]
for t in range(a.warmup + a.tokens):
    for l in range(40):
        need = [int(e) for e in ids[l, t] if e not in vram[l]]
        miss = [e for e in need if e not in host[l]]
        for e in need:
            host[l].touch(e) if e in host[l] else host[l].insert(e, set(need))
        if t >= a.warmup and miss:
            batches.append((l, miss))
n_rec = sum(len(m) for _, m in batches)
gb = sum(table.expert_nbytes(l) * len(m) for l, m in batches) / 1e9
print(f"{a.tokens} tokens: {n_rec} records, {gb:.2f} GB ({gb / a.tokens * 1e3:.0f} MB/token), {len(batches)} layer batches")


def drop():
    fd = os.open(a.gguf, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def report(name, s):
    print(f"{name:28s} {s:6.2f} s  {gb / s:5.2f} GB/s  {s / a.tokens * 1e3:6.1f} ms/token", flush=True)


for qd in (3, 8, 16):
    drop()
    r = ExpertReader(table, queue_depth=qd)
    t, c = time.perf_counter(), time.process_time()
    for l, miss in batches:
        for rec in [r.submit(l, e) for e in miss]:
            r.release(rec.result())
    report(f"O_DIRECT, queue depth {qd}", time.perf_counter() - t)
    print(f"  CPU {time.process_time() - c:.2f} core-s")
    r.close()

for qd in (8, 16):
    drop()
    r = ExpertReader(table, queue_depth=qd)
    t = time.perf_counter()
    for i in range(0, len(batches), 16):
        for rec in [r.submit(l, e) for l, miss in batches[i:i + 16] for e in miss]:
            r.release(rec.result())
    report(f"16 layer batches, depth {qd}", time.perf_counter() - t)
    r.close()

drop()
fd = os.open(a.gguf, os.O_RDONLY)
mm = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
view = np.frombuffer(mm, np.uint8)
t = time.perf_counter()
acc = 0
for l, miss in batches:
    for e in miss:
        for off, n, *_ in table.slices(l, e).parts:
            acc += int(view[off:off + n:4096].sum())          # one touch per page, in order, one thread
report("mmap page faults, 1 thread", time.perf_counter() - t)
del view

# CPU kernel: one routed expert, one token, record already in memory
r = ExpertReader(table)
x = np.random.default_rng(0).standard_normal((1, 2048)).astype(np.float32)
y = np.zeros_like(x)
for layer in (0, 39):
    recs = [r.submit(layer, e).result() for e in range(32)]
    types = [p[2] for p in table.slices(layer, 0).parts]
    for rec in recs:
        cpu.expert(rec, types, x, [0], [1.0], y)
    c, w = time.process_time(), time.perf_counter()
    for _ in range(4):
        for rec in recs:
            cpu.expert(rec, types, x, [0], [1.0], y)
    c, w = time.process_time() - c, time.perf_counter() - w
    b = table.expert_nbytes(layer) * 128
    print(f"CPU expert, layer {layer:2d}: {c / 128 * 1e3:.3f} core-ms per expert = {b / c / 1e9:.1f} GB/s per core (wall {w:.2f} s)")
r.close()
