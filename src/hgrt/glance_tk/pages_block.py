"""[HgRT vendored copy of Mercurius-Pipeline src/mercurius/quant/glance/pages_block.py at 52eec8a, unchanged.]

Block page kernels of the Glance + FoveaKV MLA read (kernels.PG_IMPL = "block"; shared pages only).

The page passes of kernels.py (pg_k / pg_dkv_k, "rows") are page-major: one program per page walks the rows that
selected it, BR rows x H heads at a time, and decodes the page's 2-bit codes again for every such row block; the output
and dq passes add each (page, row block)'s NC x (rows x heads, 128) fp32 partial to the output by atomics. Here:

  decode    blk_dec_k decodes every layout page of a segment of SEG_TOKENS tokens ONCE per pass into an fp16 scratch
            (key read [latent | RoPE] with the key shrink LUTs, value read with the value LUTs, and inv_r gathered in
            layout order): the same expression (mu + gain * lut[code]).to(fp16) as pg_k's in-register decode, so the
            same values. A segment is sized to stay in L2 while every row block reads it.
  forward   blk_k: one program per block of RB consecutive rows (x all H heads, M = RB * H (head, row) pairs) walks the
            union of the pages its rows selected (inside the segment), Q K^T and P V as tensor-core dots on the decoded
            tiles; rows that did not select a page are masked (-inf logit / zero weight). MODE 0 stats (one (m, l) slot
            per segment, online over the pages), 1 rank histogram, 2 refinement lists, 3 output, 4 dq: the same
            per-(row, token) quantities as pg_k, only the set of (row, token) pairs visited per program changes. The
            output / dq accumulators stay in registers over the block's pages and are added once per segment (the
            rows are owned by the program: no atomics).
  dkv       blk_dkv_k: one program per (page, token tile) of the segment walks the row blocks (RBD rows) whose union
            holds the page, rows that did not select it masked; one deposit per token tile, as pg_dkv_k.

Exact sinks, the recent window, page 0 and the partial region are band_k / band_dkv_k (unchanged); the refinement
kernels read the lists as before. Results equal the rows path up to fp32 rounding of the dots (other tile shapes and
summation orders; near-tie refinement ranks can move a bin, as with PG_ROWS) and the unordered list placement.
"""
import torch
import triton
import triton.language as tl

from . import kernels as K
from .kernels import PAGE_C, CA, SEM_DEF, _codes, _dec, _lv, _ldr, _zeros, _unit_rank, _unit_vec, _st_lat, _grp_sum, _dep_lat, \
    _deposit, _put_ng

SEG_TOKENS = 16384             # decoded scratch per segment (tokens); fp16 (2 DL + DR) x 2 B per token
RB = 2                         # forward: rows per program (x H heads)
BN = 64                        # forward: token tile
WARPS = 4
STAGES = 1
HOLDQ = False                  # forward: hold the block's query rows over the tiles (else re-read per tile)
RBD = 2                        # dkv: rows per row block
BND = 32                       # dkv: token tile
WARPS_D = 4
CFG = {}                       # mode -> (RB, BN, warps, stages) overrides of the forward / dq passes


# integer arguments that change from call to call (window length, pages, segment, rows) are not specialised: Triton
# would otherwise compile a variant per value class (== 1, multiple of 16) as the chunked prefix grows
@triton.jit(do_not_specialize=["s0", "S", "T", "npg"])
def blk_dec_k(lc, lg, lglut, lmu, rc, rg, rglut, rmu, tmap_ptr, ir_ptr, kd_ptr, vd_ptr, ird_ptr, s0, S, T, npg,
              K0, K1, K2, K3, V0, V1, V2, V3, R0, R1, R2, R3,
              NG: tl.constexpr, DL: tl.constexpr, DR: tl.constexpr, BT: tl.constexpr):
    """Layout slots s0 + [pid * BT, pid * BT + BT) (< S) -> scratch rows: kd [key latent | RoPE key] (DL + DR), vd value
    latent (DL) fp16, ird inv_r (NG) fp32 of the slot's token (unmasked, as pg_k reads it)."""
    NC: tl.constexpr = DL // 128
    KW: tl.constexpr = DL + DR
    sl = tl.program_id(0) * BT + tl.arange(0, BT)
    oks = (s0 + sl) < S
    tok = tl.load(tmap_ptr + s0 + sl, mask=oks, other=0)
    okt = oks & (tok < T)
    d = tl.arange(0, 128)
    for c in tl.static_range(NC):
        mu, gn, cd = _codes(lc, lg, lglut, lmu, tok, okt, T, npg, c, 128)
        k = (mu + gn * _lv(cd, K0, K1, K2, K3)).to(tl.float16)
        v = (mu + gn * _lv(cd, V0, V1, V2, V3)).to(tl.float16)
        tl.store(kd_ptr + sl[:, None] * KW + c * 128 + d[None, :], k, mask=oks[:, None])
        tl.store(vd_ptr + sl[:, None] * DL + c * 128 + d[None, :], v, mask=oks[:, None])
    kr = _dec(rc, rg, rglut, rmu, tok, okt, T, npg, 0, R0, R1, R2, R3, DR)
    dr = tl.arange(0, DR)
    tl.store(kd_ptr + sl[:, None] * KW + DL + dr[None, :], kr, mask=oks[:, None])
    g = tl.arange(0, NG)
    irv = tl.load(ir_ptr + tok[:, None] * NG + g[None, :], mask=oks[:, None], other=1.0)
    tl.store(ird_ptr + sl[:, None] * NG + g[None, :], irv, mask=oks[:, None])


@triton.jit(do_not_specialize=["n", "P", "p0", "sidx", "nseg", "MAXS", "lv1", "lv2"])
def blk_k(ql_ptr, qr_ptr, do_ptr, kd_ptr, vd_ptr, ird_ptr, sel_ptr, boff_ptr, bpage_ptr,
          lse_ptr, dd_ptr, pm_ptr, pl_ptr, hist_ptr, bnd_ptr, lptr_ptr, lfill_ptr, ltok_ptr, llev_ptr, cptr_ptr,
          cfill_ptr, ctok_ptr, cval_ptr, cpos_ptr, o_ptr, o2_ptr, tmap_ptr,
          n, P, p0, sidx, nseg, MAXS, scale, inv_w, lnrs,
          H: tl.constexpr, NG: tl.constexpr, DL: tl.constexpr, DR: tl.constexpr, RB: tl.constexpr,
          BN: tl.constexpr, MODE: tl.constexpr, RS: tl.constexpr, AGG: tl.constexpr = 0, NBC: tl.constexpr = 1024,
          z0=0, lv1=1, lv2=2, HOLDQ: tl.constexpr = False, SEM: tl.constexpr = SEM_DEF):
    """One program per block of RB rows (all H heads); its pages of segment sidx (layout pages p0 ..) are
    bpage[boff[b * nseg + sidx] : boff[b * nseg + sidx + 1]] (ascending); sel (n, P) uint8 = the rows' selection."""
    b = tl.program_id(0)
    e0 = tl.load(boff_ptr + b * nseg + sidx)
    e1 = tl.load(boff_ptr + b * nseg + sidx + 1)
    NC: tl.constexpr = DL // 128
    KW: tl.constexpr = DL + DR
    BM: tl.constexpr = RB * H
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_r = tl.arange(0, DR)
    offs_d = tl.arange(0, 128)
    hd = offs_m % H
    grp = hd // (H // NG)
    row = b * RB + offs_m // H
    ok = row < n
    rw = tl.where(ok, row, 0)
    mrow = rw * H + hd
    qq = tl.load(qr_ptr + mrow[:, None] * DR + offs_r[None, :], mask=ok[:, None], other=0.0)
    if MODE == 4:
        lse = tl.load(lse_ptr + mrow, mask=ok, other=float("inf"))
        dd = tl.load(dd_ptr + mrow, mask=ok, other=0.0)
    elif MODE != 0:
        lse = tl.load(lse_ptr + mrow, mask=ok, other=0.0)
    if MODE == 1 or MODE == 2:
        uid = _unit_vec((hd // RS) * n + rw, RS, BM)                         # (UB,) refinement unit ids
        okr = _unit_vec(ok.to(tl.int32), RS, BM) > 0
        uid = tl.where(okr, uid, 0)
    if MODE == 2:
        Bb = tl.load(bnd_ptr + uid * 2, mask=okr, other=0)[:, None]
        B2 = tl.load(bnd_ptr + uid * 2 + 1, mask=okr, other=-1)[:, None]
        lp = tl.load(lptr_ptr + uid, mask=okr, other=0)[:, None]
        cp = tl.load(cptr_ptr + uid, mask=okr, other=0)[:, None]
    m_i = tl.full([BM], -float("inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = _zeros(BM, NC)
    acc2 = tl.zeros([BM, DR], tl.float32)
    for e in range(e0, e1):
        p = tl.load(bpage_ptr + e)
        sel = (tl.load(sel_ptr + rw * P + p, mask=ok, other=0) != 0) & ok       # (BM,) rows that selected p
        sb = (p - p0) * PAGE_C
        for j in range(0, PAGE_C, BN):
            sl = sb + j + offs_n
            kr = tl.load(kd_ptr + sl[:, None] * KW + DL + offs_r[None, :])
            if HOLDQ:
                mj = mrow
            else:
                mj = mrow + z0 * j                # = mrow; loop-variant, so the NC query chunks are not all held
            raw = tl.dot(qq, tl.trans(kr))
            dp = tl.zeros([BM, BN], tl.float32)
            for c in tl.static_range(NC):
                q = _ldr(ql_ptr, mj, ok, c * 128, DL, 128)
                k = tl.load(kd_ptr + sl[:, None] * KW + c * 128 + offs_d[None, :])
                raw += tl.dot(q, tl.trans(k))
                if MODE == 4:
                    do = _ldr(do_ptr, mj, ok, c * 128, DL, 128)
                    v = tl.load(vd_ptr + sl[:, None] * DL + c * 128 + offs_d[None, :])
                    dp += tl.dot(do, tl.trans(v))
            irt = tl.load(ird_ptr + sl[None, :] * NG + grp[:, None])
            s = raw * irt * scale
            if MODE == 0:
                s = tl.where(sel[:, None], s, -float("inf"))
                m_new = tl.maximum(m_i, tl.max(s, 1))
                m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                l_i = l_i * tl.exp(m_i - m_safe) + tl.sum(tl.exp(s - m_safe[:, None]), 1)
                m_i = m_new
            if MODE == 1 or MODE == 2:
                tok = tl.load(tmap_ptr + p * PAGE_C + j + offs_n)
                selu = (_unit_vec(sel.to(tl.int32), RS, BM) > 0) & okr
                rank = _unit_rank(s - lse[:, None], lnrs, RS, AGG, BM, BN)
                bb = tl.minimum(tl.maximum((-rank * inv_w).to(tl.int32), 0), NBC - 1)
                if MODE == 1:
                    tl.atomic_add(hist_ptr + uid[:, None] * NBC + bb, 1, mask=selu[:, None], sem=SEM)
                else:
                    m2 = selu[:, None] & (bb < Bb)
                    lev = tl.where(bb < B2, lv2, lv1)
                    pos = tl.atomic_add(lfill_ptr + uid[:, None] + 0 * bb, 1, mask=m2, sem=SEM)
                    tl.store(ltok_ptr + lp + pos, tok[None, :] + 0 * bb, mask=m2)
                    tl.store(llev_ptr + lp + pos, lev.to(tl.int8), mask=m2)
                    cm = selu[:, None] & ((bb == Bb) | ((bb == B2) & (bb < Bb)))
                    cpos = tl.atomic_add(cfill_ptr + uid[:, None] + 0 * bb, 1, mask=cm, sem=SEM)
                    tl.store(ctok_ptr + cp + cpos, tok[None, :] + 0 * bb, mask=cm)
                    tl.store(cval_ptr + cp + cpos, rank, mask=cm)
                    tl.store(cpos_ptr + cp + cpos, tl.where(bb < Bb, pos, -1), mask=cm)
            if MODE == 3:
                pr = tl.where(sel[:, None], tl.exp(s - lse[:, None]), 0.0).to(tl.float16)
                new = ()
                for c in tl.static_range(NC):
                    v = tl.load(vd_ptr + sl[:, None] * DL + c * 128 + offs_d[None, :])
                    new = new + (acc[c] + tl.dot(pr, v),)
                acc = new
            if MODE == 4:
                pr = tl.exp(s - lse[:, None])
                ds = tl.where(sel[:, None], pr * (dp - dd[:, None]) * scale * irt, 0.0).to(tl.float16)
                new = ()
                for c in tl.static_range(NC):
                    k = tl.load(kd_ptr + sl[:, None] * KW + c * 128 + offs_d[None, :])
                    new = new + (acc[c] + tl.dot(ds, k),)
                acc = new
                acc2 += tl.dot(ds, kr)
    if e1 > e0:
        if MODE == 0:
            o_ = mrow * MAXS + sidx
            tl.store(pm_ptr + o_, m_i, mask=ok)
            tl.store(pl_ptr + o_, l_i, mask=ok)
        if MODE == 3 or MODE == 4:
            _st_lat(o_ptr, mrow, ok, acc, DL, NC, False, SEM_DEF)
        if MODE == 4:
            p2 = o2_ptr + mrow[:, None] * DR + offs_r[None, :]
            tl.store(p2, tl.load(p2, mask=ok[:, None], other=0.0) + acc2, mask=ok[:, None])


@triton.jit(do_not_specialize=["seg0", "Lseg", "n", "T", "P", "p0", "seed"])
def blk_dkv_k(ql_ptr, qr_ptr, do_ptr, kd_ptr, vd_ptr, ird_ptr, sel_ptr, poff_ptr, prb_ptr, tmap_ptr, lse_ptr, dd_ptr,
              ac, sc_, ar, sr_, sbc, sbr, dir_ptr, seg0, Lseg, n, T, P, p0, scale, seed,
              H: tl.constexpr, NG: tl.constexpr, DL: tl.constexpr, DR: tl.constexpr, RB: tl.constexpr,
              BN: tl.constexpr, ACC32: tl.constexpr = False, QB: tl.constexpr = 8, DROP: tl.constexpr = False,
              dscale=1.0):
    """One program per (page of the segment, token tile): dc (key path + value path), dk_rope, d inv_r of the tile's
    tokens over the row blocks prb[poff[p] : poff[p + 1]] whose union holds the page (rows not selecting it masked);
    one deposit per tile."""
    pid = tl.program_id(0)
    NT: tl.constexpr = PAGE_C // BN
    pl_ = pid // NT
    j = (pid % NT) * BN
    p = p0 + pl_
    NC: tl.constexpr = DL // 128
    KW: tl.constexpr = DL + DR
    BM: tl.constexpr = RB * H
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_r = tl.arange(0, DR)
    offs_d = tl.arange(0, 128)
    pc = tl.minimum(p, P - 1)
    e0 = tl.load(poff_ptr + pc)
    e1 = tl.where(p < P, tl.load(poff_ptr + pc + 1), e0)
    sl = pl_ * PAGE_C + j + offs_n
    tok = tl.load(tmap_ptr + pc * PAGE_C + j + offs_n)
    okt = tok < T
    hd = offs_m % H
    grp = hd // (H // NG)
    kr = tl.load(kd_ptr + sl[:, None] * KW + DL + offs_r[None, :])
    irt = tl.load(ird_ptr + sl[None, :] * NG + grp[:, None])
    dc = _zeros(BN, NC)
    dkr = tl.zeros([BN, DR], tl.float32)
    dir_ = tl.zeros([NG, BN], tl.float32)
    for e in range(e0, e1):
        b = tl.load(prb_ptr + e)
        row = b * RB + offs_m // H
        ok = row < n
        rw = tl.where(ok, row, 0)
        ok = ok & (tl.load(sel_ptr + rw * P + p, mask=ok, other=0) != 0)
        mrow = rw * H + hd
        qq = tl.load(qr_ptr + mrow[:, None] * DR + offs_r[None, :], mask=ok[:, None], other=0.0)
        lse = tl.load(lse_ptr + mrow, mask=ok, other=float("inf"))
        dd = tl.load(dd_ptr + mrow, mask=ok, other=0.0)
        raw = tl.dot(qq, tl.trans(kr))
        dp = tl.zeros([BM, BN], tl.float32)
        for c in tl.static_range(NC):
            q = _ldr(ql_ptr, mrow, ok, c * 128, DL, 128)
            do = _ldr(do_ptr, mrow, ok, c * 128, DL, 128)
            k = tl.load(kd_ptr + sl[:, None] * KW + c * 128 + offs_d[None, :])
            v = tl.load(vd_ptr + sl[:, None] * DL + c * 128 + offs_d[None, :])
            raw += tl.dot(q, tl.trans(k))
            dp += tl.dot(do, tl.trans(v))
        pr = tl.where(ok[:, None], tl.exp(raw * irt * scale - lse[:, None]), 0.0)
        dsn = pr * (dp - dd[:, None]) * scale                                # d loss / d (inv_r * raw)
        ds = (dsn * irt).to(tl.float16)
        pt = tl.trans(pr.to(tl.float16))
        dst = tl.trans(ds)
        new = ()
        for c in tl.static_range(NC):
            q = _ldr(ql_ptr, mrow, ok, c * 128, DL, 128, CA)
            do = _ldr(do_ptr, mrow, ok, c * 128, DL, 128, CA)
            new = new + (dc[c] + (tl.dot(dst, q) + tl.dot(pt, do)),)
        dc = new
        dkr += tl.dot(dst, qq)
        dir_ += _grp_sum(dsn * raw, RB, H, NG, BN)
    if e1 > e0:
        _dep_lat(ac, sc_, sbc, dc, dscale, tok, okt, seed, T, seg0, Lseg, BN, NC, ACC32, QB, DROP)
        _deposit(ar, sr_, sbr, dkr * dscale, 0, tok, okt, seed + 1, T, seg0, Lseg, DR, BN, ACC32, QB, DROP)
        _put_ng(dir_ptr, tok, okt, dir_ * dscale, NG)


# ------------------------------------------------------------------------------------------------ host side
class BlockIndex:
    """Union page lists of row blocks for the forward (RB rows) and the dkv pass (RBD rows), the selection as uint8,
    and the decoded scratch of the current segment (kept across passes when the window is one segment)."""

    def __init__(self, pu2, tmap, kv, ir, H, rb=None, rbd=None, seg_tokens=None):
        n, P = pu2.shape
        dev = pu2.device
        self.n, self.P, self.tmap, self.kv, self.ir = n, P, tmap, kv, ir
        self.rb = max(rb or RB, 16 // H)                     # tensor-core dots need M = rows x heads >= 16
        self.rbd = max(rbd or RBD, 16 // H)
        self.SP = max(1, (seg_tokens or SEG_TOKENS) // K.PAGE)
        self.nseg = max(1, triton.cdiv(P, self.SP))
        self.sel = pu2.contiguous().view(torch.uint8)
        Pp = self.nseg * self.SP
        # forward: per row block, its union pages ascending, offsets per (block, segment)
        nb = triton.cdiv(n, self.rb)
        ub = torch.zeros(nb * self.rb, Pp, dtype=torch.bool, device=dev)
        ub[:n, :P] = pu2
        ub = ub.view(nb, self.rb, Pp).any(1)
        self.nb = nb
        cnt = ub.view(nb, self.nseg, self.SP).sum(-1, dtype=torch.int32).flatten()
        self.boff = torch.zeros(nb * self.nseg + 1, dtype=torch.int32, device=dev)
        self.boff[1:] = torch.cumsum(cnt, 0, dtype=torch.int32)
        self.bpage = ub.nonzero()[:, 1].to(torch.int32).contiguous()
        self.union = int(ub.sum())
        del ub
        # dkv: per page, the row blocks (RBD rows) whose union holds it, ascending
        nbd = triton.cdiv(n, self.rbd)
        ud = torch.zeros(nbd * self.rbd, P, dtype=torch.bool, device=dev)
        ud[:n] = pu2
        ud = ud.view(nbd, self.rbd, P).any(1).t().contiguous()                 # (P, nbd)
        self.poff = torch.zeros(P + 1, dtype=torch.int32, device=dev)
        self.poff[1:] = torch.cumsum(ud.sum(-1, dtype=torch.int32), 0, dtype=torch.int32)
        self.prb = ud.nonzero()[:, 1].to(torch.int32).contiguous()
        del ud
        if self.prb.numel() == 0:
            self.prb = torch.zeros(1, dtype=torch.int32, device=dev)
        if self.bpage.numel() == 0:
            self.bpage = torch.zeros(1, dtype=torch.int32, device=dev)
        self._seg = None
        self._buf = None

    def scratch(self, s):
        """Decoded scratch of segment s (decoded now unless it is the one held)."""
        if self._seg == s:
            return self._buf
        kv = self.kv
        DL, DR, NG = kv.DL, kv.DR, self.ir.shape[1]
        S = self.P * K.PAGE
        rows = min(self.SP, self.P - s * self.SP) * K.PAGE
        if self._buf is None:
            R = min(self.SP, self.P) * K.PAGE
            dev = self.tmap.device
            self._buf = (torch.empty(R, DL + DR, dtype=torch.float16, device=dev),
                         torch.empty(R, DL, dtype=torch.float16, device=dev),
                         torch.empty(R, NG, dtype=torch.float32, device=dev))
        kd, vd, ird = self._buf
        BT = 32
        blk_dec_k[(triton.cdiv(rows, BT),)](*kv.args_c(), self.tmap, self.ir, kd, vd, ird, s * self.SP * K.PAGE, S,
                                            kv.T, kv.K.X.mu.shape[1], *kv.luts(), NG=NG, DL=DL, DR=DR, BT=BT,
                                            num_warps=4)
        self._seg = s
        return self._buf

    def release(self):
        self._buf = None
        self._seg = None

    def nbytes(self):
        b = sum(x.numel() * x.element_size() for x in (self.sel, self.boff, self.bpage, self.poff, self.prb))
        if self._buf is not None:
            b += sum(x.numel() * x.element_size() for x in self._buf)
        return b


def segments(bi, mode):
    """Segment order of a pass: the held segment first (no re-decode at a pass boundary)."""
    order = list(range(bi.nseg))
    if bi._seg is not None and bi._seg in order:
        order.remove(bi._seg)
        order.insert(0, bi._seg)
    return order


_FIT = {}                      # (kernel, DL, tile, warps) -> the largest token tile that fits the shared memory


def _launch(kern, grid_of, bn, w, args, kw):
    """Launch with token tile bn, halved (down to 16) while the compiled kernel needs more shared memory than the GPU
    has (rank 640 needs smaller tiles than 384 / 512). The tile changes the schedule only, not the values."""
    from triton.runtime.errors import OutOfResources
    key = (kern.__name__, kw["DL"], bn, w, kw.get("MODE"))
    bn = _FIT.get(key, bn)
    while True:
        try:
            kern[grid_of(bn)](*args, BN=bn, num_warps=w, **kw)
            _FIT[key] = bn
            return
        except OutOfResources:
            if bn <= 16:
                raise
            bn //= 2


def blk_pass(mode, ql, qr_, bi, n, MAXS, scale, cfg, kw, a):
    """One page pass (MODE 0..4) of all row blocks over every segment. a: kernels._named pointers."""
    _, bn, w, ns = CFG.get(mode, (bi.rb, BN, WARPS, STAGES))
    rb = bi.rb
    H, NG, DL, DR = kw["H"], kw["NG"], kw["DL"], kw["DR"]
    for s in segments(bi, mode):
        kd, vd, ird = bi.scratch(s)
        _launch(blk_k, lambda bn_: (bi.nb,), bn, w,
                (ql, qr_, a["do"], kd, vd, ird, bi.sel, bi.boff, bi.bpage, a["lse"], a["dd"], a["pm"], a["pl"],
                 a["hist"], a["bnd"], a["lptr"], a["lfill"], a["ltok"], a["llev"], a["cptr"], a["cfill"], a["ctok"],
                 a["cval"], a["cpos"], a["out"], a["out2"], bi.tmap, n, bi.P, s * bi.SP, s, bi.nseg, MAXS, scale,
                 1 / K.BIN_W, cfg["lnrs"]),
                dict(H=H, NG=NG, DL=DL, DR=DR, RB=rb, MODE=mode, RS=cfg["RS"], AGG=cfg["AGG"], lv1=cfg["lv"][0],
                     lv2=cfg["lv"][1], HOLDQ=HOLDQ, SEM=K.ATOM_SEM, num_stages=ns))


def blk_dkv(ql, qr_, dol, bi, lse, dd, accC, accR, sbc, sbr, dir_, seg0, Lseg, n, T, scale, seed, kw, common):
    H, NG, DL, DR = kw["H"], kw["NG"], kw["DL"], kw["DR"]
    for s in segments(bi, 5):
        kd, vd, ird = bi.scratch(s)
        npages = min(bi.SP, bi.P - s * bi.SP)
        _launch(blk_dkv_k, lambda bn_: (npages * (K.PAGE // bn_),), BND, WARPS_D,
                (ql, qr_, dol, kd, vd, ird, bi.sel, bi.poff, bi.prb, bi.tmap, lse, dd, accC.a, accC.s, accR.a, accR.s,
                 sbc, sbr, dir_, seg0, Lseg, n, T, bi.P, s * bi.SP, scale, seed),
                dict(H=H, NG=NG, DL=DL, DR=DR, RB=bi.rbd, num_stages=1, **common))
