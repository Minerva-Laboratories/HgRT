"""The compressed cache (FoveaKV codes, hgrt.caches) as an attention layer's only long-term K/V storage.

Exact rows kept: the cache's first 128-token page, its tail (128..255 tokens: the page being filled and the block
before it) and, outside the cache, the engine's store of the first `exact_read` positions (reads are exact while the
context is that short).  A prefill chunk past that reads the older pages decoded from the 4-bit codes, a slice at a
time, so its memory does not grow with the context."""
import torch

BLK = 128
SLICE = 2048                      # coded tokens decoded and attended at a time


def append_rows(c, k, v):
    """k, v (Hkv, M, D): any number of rows, in pieces the cache's raw tail can hold."""
    a, M = 0, k.shape[1]
    while a < M:
        t = min(M - a, 2 * BLK - (c.n - c.raw0))
        c.append(k[:, a:a + t].transpose(0, 1).float(), v[:, a:a + t].transpose(0, 1).float())
        a += t


def reset(c):
    c.n = c.n_comp = c.raw0 = 0
    if hasattr(c, "cl_end"):                                 # glance: clustered windows / held tokens start over
        c.cl_end, c.win, c.S, c.perm, c.clustered = 0, {}, {}, {}, set()
        c.S_all = [torch.zeros_like(c.S_all[0]), 0]


def state(c):
    """what a rollback to the cache's length needs (codes and page 0 are positional; the raw tail is not)"""
    m = c.n - c.raw0
    return c.n, c.n_comp, c.raw0, c.kraw[:m].to("cpu"), c.vraw[:m].to("cpu")


class ClusteredRollback(RuntimeError):
    """a rollback below the end of a clustered window (its pages are stored in cluster order): re-prefill instead"""


def rollback_ok(c, n):
    return c.rollback_ok(n) if hasattr(c, "rollback_ok") else True


def load(c, s):
    if not rollback_ok(c, s[0]):
        raise ClusteredRollback(f"rollback to {s[0]} inside a clustered window")
    if hasattr(c, "rolled_back"):
        c.rolled_back(s[0])
    if getattr(c, "win", None):                              # held window tokens past the new length are stale
        W = c.cluster_win
        for w, e in list(c.win.items()):
            e[2] = min(e[2], max(0, s[1] - w * W))
    c.n, c.n_comp, c.raw0, k, v = s
    c.kraw[:len(k)].copy_(k)
    c.vraw[:len(v)].copy_(v)


def decode(c, name, a, b):
    """tokens [a, b) (multiples of 128) of the codes at 4 bits, fp32 (Hkv, b - a, D) in the cache's rotated domain"""
    Hkv = c.Hkv
    dev = c.kraw.device                                      # memory mode / offload: planes in pinned host memory
    hi = getattr(c, name + "hi")[:, a:b].to(dev, non_blocking=True)
    lo = getattr(c, name + "lo")[:, a:b].to(dev, non_blocking=True)
    sh = torch.arange(0, 8, 2, device=hi.device, dtype=torch.uint8)
    codes = ((((hi[..., None] >> sh) & 3) << 2) | ((lo[..., None] >> sh) & 3)).view(Hkv, b - a, -1)
    lev = (c.k16 if name == "k" else c.v16).to(hi.device)
    y = lev.index_select(0, codes.flatten().int()).view(codes.shape)
    gl = c.glut[name].view(-1, c.glut_stride or c.glut[name].shape[-1])
    h = torch.arange(Hkv, device=hi.device)[:, None] if c.glut_stride else 0
    y *= gl[h, getattr(c, name + "g8")[:, a:b].to(dev, non_blocking=True).long()][..., None]
    y += getattr(c, name + "mu")[:, a // BLK:b // BLK].float().repeat_interleave(BLK, 1)
    return y


def attend_chunk(c, q, k, v):
    """the causal attention of a chunk of M new tokens over the cache (its length = the chunk's first position) and
    the chunk itself.  q (Hkv * G, M, D), k, v (Hkv, M, D), post-RoPE -> (Hkv * G, M, D) fp32.  The caller appends
    k, v afterwards."""
    Hkv, M, D = k.shape
    G = q.shape[0] // Hkv
    with torch.autocast("cuda", enabled=False):
        qe = q.float().reshape(Hkv, G * M, D) * (D ** -0.5)
        m = torch.full((Hkv, G * M), -float("inf"), device=q.device)
        l = torch.zeros_like(m)
        acc = torch.zeros(2, Hkv, G * M, D, device=q.device)           # rotated-domain values, exact values

        def segment(Q, K, V, j, mask=None):
            """add keys K / values V to partial sum j; both partial sums are kept relative to the running max m"""
            nonlocal m, l
            s = torch.bmm(Q, K.transpose(1, 2))
            if mask is not None:
                s.masked_fill_(mask, -float("inf"))
            mn = torch.maximum(m, s.amax(-1))
            f = torch.exp(m - mn)                                       # m = -inf at the first segment -> 0
            p = s.sub_(mn[..., None]).exp_()
            l = l * f + p.sum(-1)
            m = mn
            acc.mul_(f[None, ..., None])                               # both partial sums share the running max
            acc[j].baddbmm_(p, V)

        nc0, nc1 = BLK, max(BLK, c.raw0)
        if nc1 > nc0:
            qr = qe @ c.Rt
            for a in range(nc0, nc1, SLICE):
                b = min(a + SLICE, nc1)
                segment(qr, decode(c, "k", a, b), decode(c, "v", a, b), 0)
        nt = c.n - c.raw0
        kx = [c.kraw[:nt].transpose(0, 1).float(), k.float()]
        vx = [c.vraw[:nt].transpose(0, 1).float(), v.float()]
        if c.raw0 > 0:
            kx.insert(0, c.kfirst.transpose(0, 1).float())
            vx.insert(0, c.vfirst.transpose(0, 1).float())
        kx, vx = torch.cat(kx, 1), torch.cat(vx, 1)
        row = torch.arange(M, device=q.device).repeat(G)               # query row of each (head, token) pair
        col = torch.arange(kx.shape[1], device=q.device) - (kx.shape[1] - M)
        segment(qe, kx, vx, 1, (col[None, :] > row[:, None])[None].expand(Hkv, -1, -1))
        o = acc[1] + acc[0] @ c.R
        return (o / l[..., None]).reshape(Hkv * G, M, D)


def dump(c):
    """the whole cache (every tensor and scalar attribute) in host memory: restore() makes an equal cache again"""
    out = {}
    for k, v in vars(c).items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to("cpu", copy=True)
        elif isinstance(v, (int, float, bool, str)) or v is None:
            out[k] = v
        elif isinstance(v, dict) and v and all(isinstance(x, torch.Tensor) for x in v.values()):
            out[k] = {n: x.to("cpu", copy=True) for n, x in v.items()}      # e.g. the gain tables
    return out


def restore(c, d):
    """dump() of a cache made with the same name and capacity -> c (tensors copied in place: graph addresses hold)"""
    for k, v in d.items():
        cur = getattr(c, k, None)
        if isinstance(v, dict):
            setattr(c, k, {n: x.to(c.kraw.device) for n, x in v.items()})
        elif isinstance(v, torch.Tensor) and isinstance(cur, torch.Tensor) and cur.shape == v.shape:
            cur.copy_(v)
        else:
            setattr(c, k, v.to(cur.device) if isinstance(v, torch.Tensor) and isinstance(cur, torch.Tensor) else v)
