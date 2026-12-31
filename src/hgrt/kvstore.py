"""The compressed cache (FoveaKV codes, hgrt.caches) as an attention layer's only long-term K/V storage.

Exact rows kept: the cache's first 128-token page, its tail (128..255 tokens: the page being filled and the block
before it) and, outside the cache, the engine's store of the first `exact_read` positions (reads are exact while the
context is that short).  A prefill chunk past that reads the older pages decoded at the configured maximum precision, a slice at a
time, so its memory does not grow with the context."""
import torch

from .native import NativePages

BLK = 128
SLICE = 2048                      # coded tokens decoded and attended at a time


def append_rows(c, k, v):
    """k, v (Hkv, M, D): any number of rows, in pieces the cache's raw tail can hold."""
    if isinstance(c, NativePages):
        return c.put(k, v)
    a, M = 0, k.shape[1]
    while a < M:
        t = min(M - a, 2 * BLK - (c.n - c.raw0))
        if t <= 0:
            raise RuntimeError("compressed KV append cannot advance its raw tail")
        c.append(k[:, a:a + t].transpose(0, 1).float(), v[:, a:a + t].transpose(0, 1).float())
        a += t


def reset(c):
    if isinstance(c, NativePages):
        return c.reset()
    c.n = c.n_comp = c.raw0 = 0
    if hasattr(c, "reset_glance"):                           # glance: clustered segments / held tokens start over
        c.reset_glance()
        if getattr(c, "mem", False):
            c._mem_invalidate()
            if hasattr(c, "pcie"):
                c.pcie[3].zero_()
    if getattr(c, "tier", None) is not None:                 # storage tier: every stored page is dropped
        c.tier.forget_from(0)


def state(c):
    """what a rollback to the cache's length needs (codes and page 0 are positional; the raw tail is not)"""
    if isinstance(c, NativePages):
        return c.state()
    m = c.n - c.raw0
    return c.n, c.n_comp, c.raw0, c.kraw[:m].to("cpu"), c.vraw[:m].to("cpu")


class ClusteredRollback(RuntimeError):
    """a rollback below the end of a clustered window (its pages are stored in cluster order): re-prefill instead"""


def rollback_ok(c, n):
    return c.rollback_ok(n) if hasattr(c, "rollback_ok") else True


def cut(s):
    """the position a rollback to state s cuts the compressed side at: its n_comp (pages from there on are re-encoded
    from the restored raw tail).  2026-12-27: cutting at s's length kept held rows in [n_comp, n) that were then
    encoded and held again (Glance clustering assert after a 1024-token 'length' turn was rolled back)"""
    return s[1]


def load(c, s):
    if not rollback_ok(c, cut(s)):
        raise ClusteredRollback(f"rollback to {s[0]} (compressed {s[1]}) inside a clustered window")
    if isinstance(c, NativePages):
        return c.restore(s)
    if hasattr(c, "rolled_back"):
        c.rolled_back(cut(s))
    c.n, c.n_comp, c.raw0, k, v = s
    c.kraw[:len(k)].copy_(k)
    c.vraw[:len(v)].copy_(v)


def decode(c, name, a, b):
    """tokens [a, b) (multiples of 128) of the codes at maximum precision, fp32 (Hkv, b - a, D) in the cache's rotated domain"""
    Hkv = c.Hkv
    dev = c.kraw.device                                      # memory mode / offload: planes in pinned host memory
    if getattr(c, "custom_levels", False):
        if c.kraw.is_cuda:
            from .nested_cuda import archive
            return archive(c, name, a, b-a)
        from .refinement import decode as full
        return full(c, name, torch.arange(Hkv, device=dev)[:, None], torch.arange(a, b, device=dev)[None])
    hi = getattr(c, name + "hi")[:, a:b].to(dev, non_blocking=True)
    lo = getattr(c, name + "lo")[:, a:b].to(dev, non_blocking=True)
    sh = torch.arange(0, 8, 2, device=hi.device, dtype=torch.uint8)
    codes = ((((hi[..., None] >> sh) & 3) << 2) | ((lo[..., None] >> sh) & 3)).view(Hkv, b - a, -1)
    lev = (c.k16 if name == "k" else c.v16).to(hi.device)
    y = lev.index_select(0, codes.flatten().int()).view(codes.shape)
    gl = c.glut[name].view(-1, c.glut_stride or c.glut[name].shape[-1])
    h = torch.arange(Hkv, device=hi.device)[:, None] if c.glut_stride else 0
    y *= gl[h, getattr(c, name + "g8")[:, a:b].to(dev, non_blocking=True).long()][..., None]
    y += getattr(c, name + "mu")[:, a // BLK:b // BLK].to(dev, non_blocking=True).float().repeat_interleave(BLK, 1)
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


def decode_tok(c, name, h, tok):
    """tokens tok ((n,) long, any order) of KV head h at maximum precision -> fp32 (n, D) in the cache's rotated domain: the rows
    decode() gives for them (same expression), gathered instead of a contiguous range"""
    if getattr(c, "custom_levels", False):
        if c.kraw.is_cuda:
            from .nested_cuda import archive
            return archive(c, name, 0, len(tok), head=h, ids=tok)
        from .refinement import decode as full
        return full(c, name, torch.as_tensor(h, device=c.dev), tok.to(c.dev))
    hi_t = getattr(c, name + "hi")
    dev = c.kraw.device
    t_src = tok.to(hi_t.device)
    hi = hi_t[h].index_select(0, t_src).to(dev, non_blocking=True)
    lo_t = getattr(c, name + "lo")
    lo = lo_t[h].index_select(0, t_src.to(lo_t.device)).to(dev, non_blocking=True)
    sh = torch.arange(0, 8, 2, device=dev, dtype=torch.uint8)
    codes = ((((hi[..., None] >> sh) & 3) << 2) | ((lo[..., None] >> sh) & 3)).view(len(tok), -1)
    lev = (c.k16 if name == "k" else c.v16).to(dev)
    y = lev.index_select(0, codes.flatten().int()).view(codes.shape)
    gl = c.glut[name].view(-1, c.glut_stride or c.glut[name].shape[-1])
    gains = getattr(c, name + "g8")
    g8 = gains[h].index_select(0, t_src.to(gains.device)).to(dev, non_blocking=True).long()
    y *= gl[h if c.glut_stride else 0, g8][..., None]
    mu = getattr(c, name + "mu")[h]
    y += mu.index_select(0, (tok // BLK).to(mu.device)).to(dev).float()
    return y


PF_STATS = dict(rows=0, cand_tokens=0, kept_tokens=0, union_tokens=0)   # glance prefill reads (all layers): per row
                                                                         # x KV head, tokens of candidate pages / kept
                                                                         # / decoded and multiplied (the union)


def _segment(st, Q, K, V, j, mask=None, *, page_mask=None):
    """online softmax: add keys K / values V (n, D) for queries Q (r, D) to partial sum j of st = [m, l, acc (2, r, D)].
    Rows whose keys are all masked in this segment add nothing (their running max is kept finite-safe)."""
    m, l, acc = st
    s = Q @ K.t()
    if mask is not None:
        s.masked_fill_(mask, -float("inf"))
    if page_mask is not None:
        # The CUDA fill broadcasts a single decision across all query heads and
        # 128 tokens without materializing the token mask.
        b, pages = page_mask.shape
        s.view(-1, b, pages, BLK).masked_fill_(page_mask[None, :, :, None], -float("inf"))
    mn = torch.maximum(m, s.amax(-1))
    ms = torch.where(torch.isinf(mn), torch.zeros_like(mn), mn)      # all -inf so far: subtract 0 (no NaN)
    f = torch.exp(m - ms)
    p = s.sub_(ms[:, None]).exp_()
    st[1] = l * f + p.sum(-1)
    st[0] = mn
    acc.mul_(f[None, :, None])
    acc[j].addmm_(p, V)


def attend_chunk_glance(c, q, k, v, rows=128, slice_tok=SLICE, page_slice=512, *, reuse_bytes=0):
    """The final Glance read for a prefill chunk (MoeConfig.pf_read "glance"): attend_chunk's inputs and output, but
    each (row, KV head) reads only its kept pages, selected by the decode read's own rule (GlanceStack._psc: summaries,
    sigma, 'sum' / 'max' group rule with the row's exact base lse; m = the cache's n_open()).

    Chunk-start rule (as HgRT's compressed MLA prefill): the candidate pages are 1 .. npg - 1 of the cache as it stands
    at the chunk's first position (those attend_chunk decodes); the exact part is page 0 + the cache's raw tail + the
    chunk itself (causal), read by every row. Rows are processed in blocks of `rows`; per block and KV head, the union of
    its rows' kept pages is decoded once (slice_tok tokens at a time) and the (row, page) pairs not kept are masked.
    Same online-softmax order as attend_chunk (coded slices, then the exact part), so with every page kept it reads what
    attend_chunk reads. q (Hkv * G, M, D), k, v (Hkv, M, D) post-RoPE -> (Hkv * G, M, D) fp32; the caller appends k, v."""
    from .glance_stack import RK, estimate_pages, aggregate_heads
    Hkv, M, D = k.shape
    G = q.shape[0] // Hkv
    if slice_tok <= 0 or slice_tok % BLK or reuse_bytes < 0:
        raise ValueError("prefill slices need whole pages and a nonnegative reuse budget")
    npg, mk = c._npg(), c.n_open()
    if mk == 0:
        return attend_chunk(c, q, k, v)
    P = npg - 1                                                    # candidate pages 1 .. npg - 1
    dev = q.device
    with torch.autocast("cuda", enabled=False):
        qe = q.float().reshape(Hkv, G, M, D) * (D ** -0.5)
        nt = c.n - c.raw0
        kx = [c.kraw[:nt].transpose(0, 1).float(), k.float()]
        vx = [c.vraw[:nt].transpose(0, 1).float(), v.float()]
        if c.raw0 > 0:
            kx.insert(0, c.kfirst.transpose(0, 1).float())
            vx.insert(0, c.vfirst.transpose(0, 1).float())
        kx, vx = torch.cat(kx, 1), torch.cat(vx, 1)                # (Hkv, E, D)
        E = kx.shape[1]
        col = torch.arange(E, device=dev) - (E - M)
        mu_, U_ = c._summ()
        mu_, U_ = mu_[:, 1:npg], U_[:, 1:npg]
        lam, nu = c.lamres[:, 1:npg, :RK], c.lamres[:, 1:npg, RK]
        out = torch.empty(Hkv, G, M, D, device=dev)
        st = PF_STATS
        # Local to this chunk. Reuse only if the selected union covers all
        # candidates, which fixes the same ascending order for every slice.
        reuse = {} if (q.is_cuda and M > rows and
                       2 * Hkv * P * BLK * D * 4 <= reuse_bytes) else None
        for r0 in range(0, M, rows):
            r1 = min(M, r0 + rows)
            b = r1 - r0
            qb = qe[:, :, r0:r1].reshape(Hkv, G * b, D)                         # (head, row) pairs: index g * b + r
            cmask = (col[None, :] > torch.arange(r0, r1, device=dev)[:, None]).repeat(G, 1)   # (G * b, E)
            le = torch.bmm(qb, kx.transpose(1, 2)).masked_fill_(cmask[None], -float("inf"))
            base = torch.logsumexp(le, -1).view(Hkv, G, b)                      # the row's exact part (decode: base)
            qn2 = (qb * qb).sum(-1)
            est = torch.empty(Hkv, G * b, P, device=dev)
            for p0 in range(0, P, page_slice):                                  # _psc's estimate, page slices
                p1 = min(P, p0 + page_slice)
                est[:, :, p0:p1] = estimate_pages(qb, qn2, mu_[:, p0:p1], U_[:, p0:p1],
                                                   lam[:, p0:p1], nu[:, p0:p1])
            sc = aggregate_heads(est.view(Hkv, G, b, P), c.heads, base)
            del est
            top = torch.topk(sc, mk, -1).indices
            sel = torch.zeros(Hkv, b, P, dtype=torch.bool, device=dev).scatter_(-1, top, True)
            st["rows"] += b * Hkv
            st["cand_tokens"] += b * Hkv * P * BLK
            st["kept_tokens"] += b * Hkv * mk * BLK
            for h in range(Hkv):
                qh = qb[h]
                qr = qh @ c.Rt
                s_ = [torch.full((G * b,), -float("inf"), device=dev), torch.zeros(G * b, device=dev),
                      torch.zeros(2, G * b, D, device=dev)]
                used = sel[h].any(0)
                upg = used.nonzero().view(-1)                                   # kept by some row (page - 1)
                every = mk == P
                tok = ((upg[:, None] + 1) * BLK + torch.arange(BLK, device=dev)).reshape(-1)
                st["union_tokens"] += b * len(tok)
                cacheable = reuse is not None and upg.numel() == P
                if c.kraw.is_cuda and getattr(c, "custom_levels", False):
                    tok = tok.int()  # both archive gathers consume int32
                for a in range(0, len(tok), slice_tok):
                    t = tok[a:a + slice_tok]
                    mask = page_mask = None
                    if not every:
                        pi = upg[a // BLK:(a + len(t)) // BLK]
                        dropped = ~sel[h][:, pi]
                        if q.is_cuda:
                            page_mask = dropped
                        else:
                            mask = dropped.repeat_interleave(BLK, -1).repeat(G, 1)
                    pair = reuse.get((h, a)) if cacheable else None
                    if pair is None:
                        pair = (decode_tok(c, "k", h, t), decode_tok(c, "v", h, t))
                        if cacheable and r1 < M:
                            reuse[h, a] = pair
                    _segment(s_, qr, *pair, 0, mask, page_mask=page_mask)
                    del pair
                _segment(s_, qh, kx[h], vx[h], 1, cmask)
                o = s_[2][1] + s_[2][0] @ c.R
                out[h, :, r0:r1] = (o / s_[1][:, None]).view(G, b, D)
        return out.reshape(Hkv * G, M, D)


class _T:
    """a tensor inside a container, in host memory, with the device it came from"""
    def __init__(self, t):
        self.t, self.dev = t.to("cpu", copy=True), str(t.device)


def _pack(v):
    if isinstance(v, torch.Tensor):
        return _T(v)
    if isinstance(v, (list, tuple, set)):
        return type(v)(_pack(x) for x in v)
    if isinstance(v, dict):
        return {k: _pack(x) for k, x in v.items()}
    return v


def _unpack(v):
    if isinstance(v, _T):
        return v.t.to(v.dev)
    if isinstance(v, (list, tuple, set)):
        return type(v)(_unpack(x) for x in v)
    if isinstance(v, dict):
        return {k: _unpack(x) for k, x in v.items()}
    return v


STATE_CONTAINERS = ("segs", "perm", "held", "pins", "S_all")   # GlanceStack: clustered segments and their inputs


def dump(c):
    """the whole cache (every tensor, scalar and container attribute -- e.g. the Glance segments, permutations and held
    tokens) in host memory: restore() makes an equal cache again"""
    if isinstance(c, NativePages):
        from .native_host import dump_native
        payload = dump_native(c)
        return {"native": payload, "state": _pack(c.state()), "segments": list(c.segments),
                "pinned": c.pinned, "group": c.group}
    out = {}
    for k, v in vars(c).items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to("cpu", copy=True)
        elif isinstance(v, (int, float, bool, str)) or v is None:
            out[k] = v
        elif k in STATE_CONTAINERS or (isinstance(v, dict) and v and all(isinstance(x, torch.Tensor) for x in v.values())):
            out[k] = _pack(v)                    # (other containers -- graph partials, kernel argument sets -- are
                                                 # derived from the tensors above and must keep their addresses)
    if getattr(c, "tier", None) is not None:     # storage tier: the stored page records (host copy)
        out["_tier"] = c.tier.snapshot()
    return out


def restore(c, d):
    """dump() of a cache made with the same name and capacity -> c (tensors copied in place: graph addresses hold;
    containers rebuilt with their tensors back on their devices)"""
    if isinstance(c, NativePages):
        from .native_host import restore_native
        snap = d.get("native")
        if (d.get("group") != c.group or not isinstance(snap, dict)
                or ("contract" in snap) != (c.host is not None)):
            raise ValueError("incompatible native SparsePage placement")
        return restore_native(c, snap, _unpack(d.get("state")), d.get("segments"), d.get("pinned"))
    if d.get("fine_fraction") != getattr(c, "fine_fraction", None):
        raise ValueError("incompatible FoveaKV refinement budget")
    if getattr(c, "fine_fraction", None) is not None and d.get("mem") != c.mem:
        raise ValueError("incompatible progressive cache placement")
    if d.get("plan_key") != getattr(c, "plan_key", None):
        raise ValueError("incompatible FoveaKV level plan")
    for k, v in d.items():
        if k == "_tier":
            assert getattr(c, "tier", None) is not None, "restore: a dump with a storage tier into a cache without one"
            c.tier.restore(v)
            if getattr(c, "page_slot", None) is not None:
                c._mem_invalidate()
            continue
        cur = getattr(c, k, None)
        if isinstance(v, torch.Tensor) and isinstance(cur, torch.Tensor) and cur.shape == v.shape:
            cur.copy_(v)
        elif isinstance(v, torch.Tensor):
            setattr(c, k, v.to(cur.device) if isinstance(cur, torch.Tensor) else v)
        elif isinstance(v, (list, tuple, set, dict)):
            if isinstance(v, dict) and v and all(isinstance(x, _T) for x in v.values()) and isinstance(cur, dict) \
                    and set(cur) == set(v) and all(isinstance(cur[n], torch.Tensor) and cur[n].shape == v[n].t.shape for n in v):
                for n in v:                                      # e.g. the gain tables: in place
                    cur[n].copy_(v[n].t)
            elif k == "S_all" and isinstance(cur, list) and isinstance(cur[0], torch.Tensor):
                cur[0].copy_(v[0].t)                             # in place (captured graphs never read it; tidy)
                cur[1] = v[1]
            else:
                setattr(c, k, _unpack(v))
        else:
            setattr(c, k, v)