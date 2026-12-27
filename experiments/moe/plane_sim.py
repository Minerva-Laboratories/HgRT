"""Plane-split expert tiers vs full experts, on the routing trace (4 seqs x 1024 tokens, router weights p).
VRAM: the 24 most-routed experts per layer, full.  Host: lfuh (decay 0.99) pool of either full experts or coarse
planes, at an equal byte budget.  A routed expert outside VRAM:
  full mode   host hit: no read;  miss: read full (1.9 MB), insert.
  plane mode  needs refinement iff p * eps >= tol (eps: the coarse plane's relative weight error);
              coarse in host: no read, + refinement planes if needed;  miss: read coarse (+ refinement if needed),
              insert the coarse planes.
No prefetch (both modes alike).  First 128 tokens of each sequence not counted.  -> MB/token, refined share."""
import json, os, sys
import numpy as np

d = sys.argv[1]
L = [np.load(os.path.join(d, f"layer_{l:02d}.npz")) for l in range(40)]
FULL = 1900544 / 2**20
PLANES = {"c2": (983040 / 2**20, 917504 / 2**20, 0.57), "c3": (1376256 / 2**20, 524288 / 2**20, 0.26)}   # eps: measured weight errors (plane_err.py), root-sum-square over gate, up, down


class LFUH:
    def __init__(self, cap, decay=0.99):
        self.cap, self.f, self.w, self.dec, self.res = cap, {}, 1.0, decay, set()

    def tick(self):
        self.w /= self.dec

    def access(self, e):
        self.f[e] = self.f.get(e, 0.0) + self.w
        if e in self.res:
            return True
        if self.cap <= 0:
            return False
        if len(self.res) >= self.cap:
            v = min(self.res, key=self.f.__getitem__)
            self.res.discard(v)
        self.res.add(e)
        return False


def run(budget_mb, mode, tol):
    mb = refined = routed = 0.0
    ntok = 0
    for l in range(40):
        ids, p = L[l]["ids"].astype(np.int64), L[l]["p"]
        cnt = np.bincount(ids.ravel(), minlength=256)
        vram = set(np.argsort(-cnt)[:24].tolist())
        if mode == "full":
            cap = int(budget_mb // FULL)
        else:
            cs, rs, eps = PLANES[mode]
            cap = int(budget_mb // cs)
        for s in range(ids.shape[0]):
            h = LFUH(cap)
            for t in range(ids.shape[1]):
                h.tick()
                count = t >= 128
                for e, w in zip(ids[s, t], p[s, t]):
                    e = int(e)
                    if e in vram:
                        continue
                    hit = h.access(e)
                    if not count:
                        continue
                    routed += 1
                    if mode == "full":
                        mb += 0 if hit else FULL
                    else:
                        need = w * eps >= tol
                        refined += need
                        mb += (0 if hit else cs) + (rs if need else 0)
                if count and l == 0:
                    ntok += 1
    return dict(MB_tok=round(mb / ntok, 1), refined_share=round(refined / max(routed, 1), 3),
                outside_vram_per_tok=round(routed / ntok, 1))


p = L[5]["p"].ravel()
print("router weight quantiles (layer 5):", np.round(np.quantile(p, [.1, .25, .5, .75, .9]), 3), "sum/token",
      round(float(L[5]["p"].sum(-1).mean()), 3), flush=True)
rows = []
for slots in (8, 16):
    B = slots * FULL
    r = dict(budget_slots=slots, mode="full", **run(B, "full", 0)); rows.append(r); print(r, flush=True)
    for mode in ("c2", "c3"):
        for tol in (0.0, 0.02, 0.03, 0.05, 0.08, 0.12, 1.0):
            r = dict(budget_slots=slots, mode=mode, tol=tol, **run(B, mode, tol)); rows.append(r); print(r, flush=True)
json.dump(rows, open(sys.argv[2], "w"), indent=1)
