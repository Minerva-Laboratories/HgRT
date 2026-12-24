"""FoveaKV codec v1 vs v2 in HgRT's graph reads: time of one layer's decode attention step (graph replay) and memory,
on real keys / values / queries (scripts/v2_real_kv.py, PG-19). One codec per process (HGRT_FOVEAKV_CODEC).

  HGRT_FOVEAKV_CODEC=v2 python experiments/codec_bench.py --kv FILE.pt --ctx 32768 131072 --reads dyn10-graph stack10 \
      --out results/codec_v2/bench.jsonl

Per (read, context T): the cache is prefilled with the first T tokens, set up for graph decode, one step (append token T,
attend with a real query) is captured as a CUDA graph and replayed (same position: the step is idempotent) --reps times;
time = mean of CUDA-event time over the replays (after 10 warm-up replays). Memory:
  persistent = the cache's stored tensors (FoveaKV footprint: GPU stored bytes + pinned host bytes);
  working    = GPU bytes allocated by graph setup + capture (per-step buffers, partials, graph pool) + FoveaKV's
               per-step workspace (logits);
  peak       = torch.cuda.max_memory_allocated during setup + capture + replays, minus the allocation before it.
Appends one JSON line per (read, T); finished pairs are skipped on restart."""
import argparse, json, os, sys, time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "third_party", "sparsepage", "src")]

ap = argparse.ArgumentParser()
ap.add_argument("--kv", required=True)
ap.add_argument("--ctx", type=int, nargs="+", default=[32768, 131072])
ap.add_argument("--reads", nargs="+", default=["dyn10-graph", "dyn5-graph", "stack10"])
ap.add_argument("--reps", type=int, default=100)
ap.add_argument("--tag", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()

from hgrt import cuda_sched  # noqa: E402
cuda_sched.apply()
from hgrt.deps import foveakv_gpu  # noqa: E402
from hgrt.caches import make_cache  # noqa: E402

fg = foveakv_gpu()
codec = fg.CODEC
d = torch.load(a.kv)
K, V, Q = d["k"], d["v"], d["q"]
Hkv = K.shape[1]
assert Q.shape[1] == Hkv * fg.G, (Q.shape, Hkv, fg.G)
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        r = json.loads(l)
        done.add((r["codec"], r["read"], r["T"], r.get("tag", ""), r.get("G", 4)))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)


def mib(x):
    return round(x / 2**20, 2)


for T in a.ctx:
    if T + 1 > K.shape[0]:
        print("skip T", T, "> data", K.shape[0]); continue
    for read in a.reads:
        if (codec, read, T, a.tag, fg.G) in done:
            print(codec, read, T, "done earlier"); continue
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        c = make_cache(read, Hkv, T + 1024)
        c.prefill(K[:T].cuda(), V[:T].cuda())
        torch.cuda.synchronize()
        fp = fg.footprint(c)
        m0 = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        c.graph_setup()
        q = Q[-1].float().cuda().contiguous()
        k1, v1 = K[T][None].float().cuda(), V[T][None].float().cuda()
        pos = torch.tensor([T], dtype=torch.long, device="cuda")
        c.pre_step()
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            c.graph_attend(q, k1, v1, pos)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = c.graph_attend(q, k1, v1, pos)
        torch.cuda.synchronize()
        m1 = torch.cuda.memory_allocated()
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(a.reps):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        us = e0.elapsed_time(e1) * 1000 / a.reps
        r = dict(codec=codec, read=read, T=T, tag=a.tag, Hkv=Hkv, G=fg.G, D=fg.D, us_per_step=round(us, 1),
                 persistent_gpu_mib=mib(fp["gpu"]), persistent_host_mib=mib(fp["host"]),
                 workspace_gpu_mib=mib(fp["gpu_workspace"]), working_graph_mib=mib(m1 - m0),
                 peak_over_prefilled_mib=mib(torch.cuda.max_memory_allocated() - m0),
                 prefilled_alloc_mib=mib(m0 - base), kv=os.path.basename(a.kv), gpu=torch.cuda.get_device_name(),
                 time=time.strftime("%Y-%m-%d %H:%M"))
        print(json.dumps(r), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        del c, g, out
