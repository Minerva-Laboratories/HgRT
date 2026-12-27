"""Expert-tier simulations on a trace.py routing trace (CPU, no weights): which residency / prefetch changes cut NVMe
bytes per token at equal memory.  python experiments/moe/sim_sweep.py TRACE_DIR OUT.json"""
import json
import os
import sys
import time

import numpy as np

from hgrt.moe import sim

d, out_path = sys.argv[1], sys.argv[2]
layers = [np.load(os.path.join(d, f"layer_{l:02d}.npz")) for l in range(40)]
ids = np.stack([z["ids"] for z in layers]).astype(np.int64)
pred = np.stack([np.zeros_like(layers[1]["pred_mid"])] + [z["pred_mid"] for z in layers[1:]]).astype(np.int64)
MB = 1.9136                                  # mean expert record (MB): layers 34, 38, 39 are 2.04, the rest 1.90
rows = []


def run(tag, **kw):
    t = time.time()
    a = dict(vram_slots=24, host_slots=48, vram_policy="hot", host_policy="heat", pred=pred, prefetch=8, warmup=128,
             wasted="drop")
    a.update(kw)
    r = sim.simulate(ids, MB, **a)
    r = {k: round(v, 4) for k, v in r.items()}
    r.update(tag=tag, **{k: (v if np.ndim(v) == 0 else "per-layer") for k, v in a.items() if k != "pred"})
    rows.append(r)
    print(f"{tag:34s} vram {r['vram_hit']:.3f} host {r['host_hit']:.3f} miss {r['nvme_miss']:.3f} | NVMe MB/tok "
          f"demand {r['nvme_demand_mb_tok']:6.1f} wasted {r['nvme_wasted_mb_tok']:5.1f} | covered {r['prefetch_covers']:.2f}"
          f" | PCIe up {r['pcie_upload_mb_tok']:5.1f} | {time.time() - t:.0f}s", flush=True)
    json.dump(rows, open(out_path, "w"), indent=1)


run("runtime (hot24, heat48, pf8, drop)")
run("wasted reads kept in host", wasted="host")
run("no prefetch", prefetch=0)
run("prefetch 4", prefetch=4)
run("prefetch 4, kept", prefetch=4, wasted="host")
run("VRAM heat (dynamic) 24", vram_policy="heat", wasted="host")
run("VRAM lru (dynamic) 24", vram_policy="lru", wasted="host")
run("host lru", host_policy="lru", wasted="host")
run("host lfu", host_policy="lfu", wasted="host")
# per-layer host slots at the same total, from the trace's own working set (distinct experts per 64 tokens of the
# first 128 tokens of each sequence = what a runtime sees before deciding; proportional split)
w = np.array([np.mean([len(np.unique(ids[l, s, :128])) for s in range(ids.shape[1])]) for l in range(40)])
hs = np.maximum(8, np.round(48 * 40 * w / w.sum())).astype(int)
print("per-layer host slots:", hs.tolist(), "total", int(hs.sum()))
run("host per-layer by working set", host_slots=hs, wasted="host")
for B in (2, 3):
    run(f"spec verify rows={B}", rows=B, wasted="host")
