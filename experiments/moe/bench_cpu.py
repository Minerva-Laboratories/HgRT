"""CPU expert FFN: the ggml vec_dot path (current) against the repacked VNNI kernel, on real records.

    python bench_cpu.py THREADS... [--layers 0 20 39]

Per layer it loads 40 experts and times calls on 6 random ones (about the CPU misses of one layer), batch 1
and batch 4; records are read from memory, the 40 together (76 MB) exceed the L3 cache."""
import argparse
import mmap
import os
import time

import numpy as np

from hgrt.moe import cpu, cpu_fast
from hgrt.moe.gguf_index import GGUF, ExpertTable

ap = argparse.ArgumentParser()
ap.add_argument("threads", type=int, nargs="+")
ap.add_argument("--layers", type=int, nargs="+", default=[0, 39])
ap.add_argument("--pin", action="store_true")
ap.add_argument("--experts", type=int, default=6)
ap.add_argument("--small-pages", action="store_true")
ap.add_argument("--gaps", type=float, nargs="+", default=[1, 12], help="idle ms between calls")
a = ap.parse_args()

path = os.environ.get("HGRT_MOE_GGUF", "/home/alex/models-nvme/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
table = ExpertTable(GGUF(path))
POOL = 40
rng = np.random.default_rng(0)
data = {}


def arena(recs):
    """Copy the records into one region advised for huge pages, as the host pool would hold them."""
    size = sum((x.nbytes + 63) // 64 * 64 for r in recs for x in r)
    m = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    m.madvise(mmap.MADV_HUGEPAGE)
    base, off, out = np.frombuffer(m, np.uint8), 0, []
    for r in recs:
        out.append([])
        for x in r:
            base[off:off + x.nbytes] = x
            out[-1].append(base[off:off + x.nbytes])
            off += (x.nbytes + 63) // 64 * 64
    return out


with open(path, "rb", buffering=0) as f:
    for layer in a.layers:
        parts = table.slices(layer, 0).parts
        raw = []
        for e in range(POOL):
            rec = []
            for off, n, *_ in table.slices(layer, e).parts:
                f.seek(off)
                rec.append(np.frombuffer(f.read(n), np.uint8).copy())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            raw.append(rec)
        shapes = [(q[2], q[3], q[4]) for q in parts]
        t = time.perf_counter()
        packed = [cpu_fast.repack(r, shapes) for r in raw]
        t = (time.perf_counter() - t) / POOL
        mb = sum(x.nbytes for x in raw[0])
        dst = [np.zeros_like(x) for x in packed[0]]              # reused buffers, as pool slots are
        t2 = time.perf_counter()
        for r in raw:
            for buf, d, (ty, M, K) in zip(r, dst, shapes):
                cpu_fast.lib().moe_fast_repack(ty, buf.ctypes.data, M, K, d.ctypes.data)
        t2 = (time.perf_counter() - t2) / POOL
        print(f"layer {layer}: repack into warm buffers {t2 * 1e6:.0f} us/expert ({mb / t2 / 1e9:.1f} GB/s)")
        if not a.small_pages:
            raw, packed = arena(raw), arena(packed)
        print(f"layer {layer}: repack {t * 1e6:.0f} us/expert ({mb / t / 1e9:.1f} GB/s, 1 thread), "
              f"size {sum(x.nbytes for x in packed[0]) / mb:.3f}x", flush=True)
        data[layer] = (raw, packed, [q[2] for q in parts], mb)


def measure(fn, n=80, gap=0.001):
    """Median wall time of single calls `gap` apart.  Decode leaves the CPU about 0.5 ms between layers
    (GPU work); long gaps let the DRAM and fabric clocks drop and roughly triple the time."""
    picks = [rng.choice(POOL, a.experts, replace=False) for _ in range(n + 1)]
    fn(picks[0])
    ts = []
    for i in range(n):
        time.sleep(gap)
        t = time.perf_counter()
        fn(picks[i + 1])
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


for layer, (raw, packed, types, mb) in data.items():
    x = rng.standard_normal((1, 2048)).astype(np.float32)          # one expert again and again: in L2/L3
    p, y = np.ones((1, 1), np.float32), np.zeros_like(x)
    cpu_fast.threads(1)
    for name, fn in (("ggml", lambda: cpu.expert(raw[0], types, x, [0], p[0], y)),
                     ("moe_fast", lambda: cpu_fast.ffn([packed[0]], types, x, p, y))):
        fn()
        ts = []
        for _ in range(100):
            time.sleep(0.001)
            fn()
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        print(f"layer {layer} in cache {name} 1 thread: {np.median(ts) * 1e6:.1f} us/expert", flush=True)
    for nt in (1, 4):
        x = rng.standard_normal((nt, 2048)).astype(np.float32)
        p = np.full((a.experts, nt), 1 / a.experts, np.float32)
        y = np.zeros_like(x)
        rows = list(range(nt))

        def old(ids):
            for j, e in enumerate(ids):
                cpu.expert(raw[e], types, x, rows, p[j], y)

        def show(name, fn):
            for gap in a.gaps:
                s = measure(fn, gap=gap * 1e-3)
                print(f"layer {layer} batch {nt} gap {gap:g} ms {name}: {s / a.experts * 1e6:7.1f} us/expert, "
                      f"{mb * a.experts * nt / s / 1e9:6.1f} GB/s (weights x tokens)", flush=True)
                time.sleep(0.15)                               # let the CPU quota period pass

        if 1 in a.threads:
            show("ggml vec_dot      1 thread ", old)
        for n in a.threads:
            cpu_fast.threads(n, a.pin)
            show(f"moe_fast {'pinned ' if a.pin else ''}{n} thread(s)",
                 lambda ids: cpu_fast.ffn([packed[e] for e in ids], types, x, p, y))
        cpu_fast.threads(1)
