"""Relative weight error of the coarse planes of the GGUF expert codes (Q4_K gate/up, Q5_K/Q6_K down), with the
dropped low bits reconstructed at their midpoint.  c2: top 2 bits of each quant; c3: top 3.  Per matrix,
||W_coarse - W|| / ||W|| (Frobenius), over sampled experts."""
import json, sys
import numpy as np
from hgrt.moe.gguf_index import GGUF, ExpertTable

path = sys.argv[1]
g = GGUF(path); t = ExpertTable(g)
raw = np.memmap(path, np.uint8, "r")


def scmin(sc):
    s = np.empty((sc.shape[0], 8), np.float32); m = np.empty_like(s)
    for j in range(8):
        if j < 4:
            s[:, j] = sc[:, j] & 63; m[:, j] = sc[:, j + 4] & 63
        else:
            s[:, j] = (sc[:, j + 4] & 15) | ((sc[:, j - 4] >> 6) << 4)
            m[:, j] = (sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)
    return s, m


def kq(b, typ):
    """blocks (n, bytes) -> (d, dmin, sc, m, q (n, 256) int, bits)"""
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)[:, 0]
    dm = b[:, 2:4].copy().view(np.float16).astype(np.float32)[:, 0]
    s, m = scmin(b[:, 4:16])
    q = np.empty((b.shape[0], 256), np.int32)
    if typ == 12:
        qs = b[:, 16:144]
        for i in range(4):
            q[:, 64 * i:64 * i + 32] = qs[:, 32 * i:32 * i + 32] & 15
            q[:, 64 * i + 32:64 * i + 64] = qs[:, 32 * i:32 * i + 32] >> 4
        bits = 4
    else:
        qh, qs = b[:, 16:48], b[:, 48:176]
        for i in range(4):
            q[:, 64 * i:64 * i + 32] = (qs[:, 32 * i:32 * i + 32] & 15) + (((qh >> (2 * i)) & 1) << 4)
            q[:, 64 * i + 32:64 * i + 64] = (qs[:, 32 * i:32 * i + 32] >> 4) + (((qh >> (2 * i + 1)) & 1) << 4)
        bits = 5
    return d, dm, s, m, q, bits


def deq(d, dm, s, m, q):
    sub = np.repeat(np.arange(8), 32)
    return d[:, None] * s[:, sub] * q - dm[:, None] * m[:, sub]


out = {}
for l in (0, 10, 20, 30, 38):
    for e in (0, 37, 128, 211):
        for k, (off, n, typ, a, b_) in enumerate(t.slices(l, e).parts):
            if typ not in (12, 13):
                continue
            bs = 144 if typ == 12 else 176
            blk = np.asarray(raw[off:off + n]).reshape(-1, bs)
            d, dm, s, m, q, bits = kq(blk, typ)
            W = deq(d, dm, s, m, q.astype(np.float32))
            nw = np.linalg.norm(W)
            for keep in (2, 3):
                drop = bits - keep
                qc = ((q >> drop) << drop).astype(np.float32) + (2 ** drop - 1) / 2
                err = np.linalg.norm(deq(d, dm, s, m, qc) - W) / nw
                out.setdefault(f"c{keep} {['gate','up','down'][k]} {('Q4_K','Q5_K')[typ - 12]}", []).append(float(err))
for k, v in sorted(out.items()):
    print(k, "mean", round(np.mean(v), 4), "max", round(np.max(v), 4), "n", len(v))
json.dump(out, open(sys.argv[2], "w"))
