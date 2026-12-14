"""GPU memory accounting of the Mercurius-0.5 engine at a long context (the 128K out-of-memory investigation): device
memory after loading (by category), after capture() (CUDA graphs and their pools), during a compressed prefill (per
chunk: allocated, peak, reserved) and during decode. One JSON line per event.

    python experiments/mercurius05/mem_probe.py CKPT --T 131072 --n 32 --out mem.jsonl
"""
import argparse
import json
import os
import resource
import time

import torch
from tokenizers import Tokenizer

from hgrt.mercurius_packed import PackedMercuriusEngine

MiB = 2 ** 20
ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default=os.environ.get("HGRT_MERCURIUS05"))
ap.add_argument("--T", type=int, default=131072)
ap.add_argument("--n", type=int, default=32)
ap.add_argument("--capture", default="all", choices=["all", "none"])
ap.add_argument("--max_chunks", type=int, default=0, help="stop the prefill after this many chunks (0: all)")
ap.add_argument("--out", required=True)
a = ap.parse_args()


def emit(**r):
    free, total = torch.cuda.mem_get_info()
    r.update(alloc_mib=round(torch.cuda.memory_allocated() / MiB, 1), peak_mib=round(torch.cuda.max_memory_allocated() / MiB, 1),
             reserved_mib=round(torch.cuda.memory_reserved() / MiB, 1), device_free_mib=round(free / MiB, 1),
             device_total_mib=round(total / MiB, 1), t=round(time.time() - t0, 1),
             host_rss_mib=round(int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / MiB, 1),
             host_peak_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
    print(json.dumps(r), flush=True)
    open(a.out, "a").write(json.dumps(r) + "\n")


t0 = time.time()
emit(event="start")
tok = Tokenizer.from_file(os.path.join(a.ckpt, "tokenizer.json"))
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "hgrt")
import glob  # noqa: E402
body = tok.encode("".join(open(f).read() for f in sorted(glob.glob(src + "/**/*.py", recursive=True))),
                  add_special_tokens=False).ids
prompt = (body * (a.T // len(body) + 1))[:a.T]
e = PackedMercuriusEngine(a.ckpt, Tmax=a.T + a.n + 64)


def nbytes(x):
    if isinstance(x, torch.Tensor):
        return x.numel() * x.element_size() if x.is_cuda else 0
    if isinstance(x, dict):
        return sum(nbytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(nbytes(v) for v in x)
    if hasattr(x, "__dict__") and type(x).__module__.startswith("hgrt"):
        return sum(nbytes(v) for v in vars(x).values())
    return 0


cat = {"weights_and_layer_buffers": 0, "foveakv_store": 0, "mtp": 0, "engine_buffers": 0}
seen = set()
for d in e.layers:
    for k, v in d.items():
        if isinstance(v, torch.Tensor) and k.startswith("f_"):
            cat["foveakv_store"] += nbytes(v); seen.add(id(v))
        else:
            cat["weights_and_layer_buffers"] += nbytes(v)
mtp_kv = 0
if e.mtp is not None:
    mtp_kv = nbytes(e.mtp["K"]) + nbytes(e.mtp["Vc"])
    cat["mtp"] = sum(nbytes(v) for k, v in e.mtp.items() if k != "head")
cat["engine_buffers"] = sum(nbytes(v) for k, v in vars(e).items() if isinstance(v, torch.Tensor))
emit(event="loaded", **{k: round(v / MiB, 1) for k, v in cat.items()}, mtp_kv_cache_mib=round(mtp_kv / MiB, 1),
     head_mib=round(nbytes(e.head) / MiB, 1), config=e.config())
if a.capture == "all":
    e.capture()
    torch.cuda.synchronize()
    emit(event="captured", graphs=len(e.graphs))
torch.cuda.reset_peak_memory_stats()
state = {"n": 0}


def on_chunk(c0, M, hn):
    torch.cuda.synchronize()
    state["n"] += 1
    emit(event="chunk", c0=c0, M=M)
    torch.cuda.reset_peak_memory_stats()
    if a.max_chunks and state["n"] >= a.max_chunks:
        raise StopIteration


e.reset()
try:
    tp = time.time()
    e.prefill(prompt, on_chunk=on_chunk)
    torch.cuda.synchronize()
    emit(event="prefilled", prefill_s=round(time.time() - tp, 1))
except StopIteration:
    emit(event="stopped")
    raise SystemExit(0)
except torch.OutOfMemoryError as err:
    emit(event="oom", msg=str(err)[:300])
    raise
e.calibrate_fovea()
e.free_prefill()
e.release_prefill()
torch.cuda.synchronize()
emit(event="boundary")
torch.cuda.reset_peak_memory_stats()
x = int(e.pick[0])
td = time.time()
for _ in range(a.n):
    x = int(e.step(x).argmax())
torch.cuda.synchronize()
emit(event="decoded", ms_per_token=round((time.time() - td) / a.n * 1000, 2))
