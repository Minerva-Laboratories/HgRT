"""Tables from a trace.py directory: next-layer prediction hit rates, expert reuse, and the three-tier
simulation (hgrt.moe.sim).  Writes summary.json next to the trace."""
import json
import os
import sys

import numpy as np

from hgrt.moe import sim

d = sys.argv[1]
layers = [np.load(os.path.join(d, f"layer_{l:02d}.npz")) for l in range(40)]
ids = np.stack([z["ids"] for z in layers])                     # (L, S, T, 8)
L, S, T, K = ids.shape
POINTS = ["in", "mid", "midres", "out"]
pred = {n: np.stack([np.zeros_like(layers[1]["pred_" + n])] + [z["pred_" + n] for z in layers[1:]]) for n in POINTS}
out = dict(layers=L, sequences=S, tokens=T)


def covered(truth, guess):
    """fraction of truth's ids present in guess, per element of the leading axes"""
    return (truth[..., :, None] == guess[..., None, :]).any(-1).mean(-1)


print("== next-layer prediction: share of the true top-8 found in the predicted top-n (layers 1-39)")
out["predict"] = {}
for name in POINTS:
    row = {n: float(covered(ids[1:], pred[name][1:, ..., :n]).mean()) for n in (4, 8, 12, 16, 24)}
    per_layer = covered(ids[1:], pred[name][1:, ..., :8]).mean((1, 2))
    out["predict"][name] = dict(top=row, layer_min=float(per_layer.min()), per_layer_top8=per_layer.tolist())
    print(f"{name:7s} " + " ".join(f"n={n}: {v:.3f}" for n, v in row.items()) + f"  worst layer {per_layer.min():.3f}")
print("per sequence, mid top-8:", [round(float(covered(ids[1:, s], pred['mid'][1:, s, :, :8]).mean()), 3) for s in range(S)])

print("== reuse: share of a token's experts also routed in the previous W tokens of the same layer")
out["reuse"] = {}
# last[l, s, e] = last token that routed expert e; a token's expert is "reused within W" if t - last <= W
gap = np.full(ids.shape, T + 1, np.int32)
for l in range(L):
    for q in range(S):
        last = np.full(256, -10 * T)
        for t in range(T):
            gap[l, q, t] = t - last[ids[l, q, t]]
            last[ids[l, q, t]] = t
for W in (1, 4, 16, 64, 256):
    out["reuse"][W] = float((gap[:, :, W:] <= W).mean())
    print(f"W={W:4d}: {out['reuse'][W]:.3f}")
distinct = [len(np.unique(ids[l, s, t:t + 64])) for l in range(L) for s in range(S) for t in range(0, T - 63, 64)]
out["distinct_per_layer_64tok"] = float(np.mean(distinct))
print(f"distinct experts per layer per 64 tokens: {np.mean(distinct):.1f} of 256")

sizes = np.array([1.900544] * L)
for l in (34, 38, 39):
    sizes[l] = 2.039808
MB = float(sizes.mean())
rows = out["sim"] = []


def run(vs, hs, vp="hot", hp="heat", point=None, n=0, warmup=128):
    r = sim.simulate(ids, MB, vs, hs, vp, hp, None if point is None else pred[point], n, warmup)
    r.update(vram_slots=vs, host_slots=hs, vram_policy=vp, host_policy=hp, point=point, prefetch=n)
    rows.append(r)
    print(f"V={vs:3d} H={hs:3d} {vp:6s} {hp:5s} pf={str(point):6s} n={n:2d} | vram {r['vram_hit']:.3f} host {r['host_hit']:.3f} "
          f"nvme-miss {r['nvme_miss']:.3f} | NVMe MB/tok demand {r['nvme_demand_mb_tok']:6.1f} wasted {r['nvme_wasted_mb_tok']:6.1f} "
          f"| misses prefetched {r['prefetch_covers']:.3f} | CPU experts/tok {r['gpu_miss_experts_tok']:.0f}", flush=True)


print("== VRAM policy (no host pool)")
for vs in (24, 36, 44, 64):
    for vp in ("hot", "lru", "heat"):
        run(vs, 0, vp)
print("== host pool behind 36 hot VRAM slots")
for hs in (16, 32, 52, 80):
    for hp in ("lru", "heat"):
        run(36, hs, "hot", hp)
print("== prefetch")
for hs in (32, 52, 80):
    for point in POINTS:
        run(36, hs, point=point, n=8)
    for n in (4, 12):
        run(36, hs, point="mid", n=n)
json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=1)
