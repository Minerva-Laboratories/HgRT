"""[HgRT vendored copy of Mercurius-Pipeline src/mercurius/quant/glance/selector_triton.py
at perf/glance-kernels 50afcc1, unchanged; the codec import is HgRT's shim (glance_tk/codec.py).
Never fork kernel changes here.]

Triton parts of the Glance selector's fast path (selector.IMPL == "fast"); see selector.py for the method.

Only element-wise epilogues and row reductions whose result is fixed by the ops themselves (min / argmin / ordered
top-m of a row, with the lowest index on ties as torch's CUDA argmin) live here; every product stays on the same
cuBLAS GEMM as the reference path, so the values are those of the reference op for op:

  _dist_min_k   k-means distances d = (x2 - 2 g) + c2 of a chunk of rows against the centroids, from the GEMM
                g = X C^T (the reference forms (2 X) C^T: the same GEMM, every product and partial sum scaled by an
                exact 2, so 2 g is the reference's product bit for bit), optionally with full clusters masked to +inf
                (room == 0), reduced to the row minimum and its index (M = 1) or the M smallest in ascending order
                (torch.topk(largest=False, sorted=True); equal distances in index order). The (rows, k) distance
                matrix and the (rows, D) copy 2 X of the reference are never formed.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _dist_min_k(G, x2, c2, full, ov, oi, k, sg, M: tl.constexpr, BLOCK: tl.constexpr, MASK: tl.constexpr,
                RB: tl.constexpr):
    r0 = tl.program_id(0) * RB
    cols = tl.arange(0, BLOCK)
    inb = cols < k
    c2v = tl.load(c2 + cols, mask=inb, other=0.0)
    if MASK:
        fl = tl.load(full + cols, mask=inb, other=1) != 0
    for rr in range(RB):
        r = r0 + rr
        g = tl.load(G + r.to(tl.int64) * sg + cols, mask=inb, other=0.0)
        a = tl.load(x2 + r)
        # (x2 - 2 g) + c2 in the reference's order; 2 g is exact, so a fused multiply-add rounds as the subtraction
        d = (a - 2.0 * g) + c2v
        d = tl.where(inb, d, float("inf"))
        if MASK:
            d = tl.where(fl, float("inf"), d)
        tk = cols >= k
        for j in tl.static_range(M):
            v = tl.min(d, 0)
            i = tl.min(tl.where((d == v) & ~tk, cols, BLOCK), 0)  # first index of the minimum among those not taken
            tl.store(ov + r * M + j, v)
            tl.store(oi + r * M + j, i.to(tl.int64))
            if j + 1 < M:
                tk = tk | (cols == i)
                d = tl.where(tk, float("inf"), d)


def dist_min(g, x2, c2, m=1, full=None):
    """g (R, k) fp32 = X C^T, x2 (R,) |x|^2, c2 (k,) |c|^2, full (k,) bool or None -> (values (R, m), indices (R, m))
    of d = (x2 - 2 g) + c2 (full columns +inf), ascending; m = 1: the row min and its first index."""
    R, k = g.shape
    g = g.contiguous()
    ov = torch.empty(R, m, device=g.device, dtype=torch.float32)
    oi = torch.empty(R, m, device=g.device, dtype=torch.int64)
    if R == 0:
        return ov, oi
    BLOCK = triton.next_power_of_2(k)
    RB = 1
    for rb in (8, 4, 2):
        if R % rb == 0:
            RB = rb
            break
    fl = full.to(torch.int8) if full is not None else c2
    _dist_min_k[(R // RB,)](g, x2.contiguous(), c2.contiguous(), fl, ov, oi, k, g.stride(0), M=m, BLOCK=BLOCK,
                            MASK=full is not None, RB=RB, num_warps=4 if BLOCK <= 1024 else 8)
    return ov, oi


@triton.jit
def _mul_rn(a, b, NATIVE: tl.constexpr):
    """a * b rounded on its own (no contraction into a following add), as a materialised torch product."""
    if NATIVE:
        return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True,
                                         pack=1)
    return a * b


@triton.jit
def _tree(v, BP: tl.constexpr, W: tl.constexpr, LOGW: tl.constexpr):
    """Row sums of v (BP, W) in the order of torch's CUDA reduction over a contiguous last dim of W <= 32 (W lanes
    each holding one element, the shfl-down tree: v[:h] + v[h:] halving)."""
    for i in tl.static_range(LOGW):
        e, o = tl.split(tl.permute(tl.reshape(v, [BP, 2, W >> (i + 1)]), (0, 2, 1)))
        v = e + o
    return tl.reshape(v, [BP])


@triton.jit
def _quad_k(Z, LR, QQ, OUT, P, p0, npb, e4, slr_g, slr_p, so_row, RK: tl.constexpr, LOGRK: tl.constexpr,
            BP: tl.constexpr, NATIVE: tl.constexpr):
    row = tl.program_id(0)                       # (g, r, e) flattened; g = row // e4
    pt = tl.program_id(1)
    g = row // e4
    pp = pt * BP + tl.arange(0, BP)              # page within the block
    ok = pp < npb
    kk = tl.arange(0, RK)
    m2 = ok[:, None] & (kk[None, :] < RK)
    z = tl.load(Z + row.to(tl.int64) * npb * RK + pp[:, None] * RK + kk[None, :], mask=m2, other=0.0)
    lb = LR + g * slr_g + (p0 + pp) * slr_p
    lam = tl.load(lb[:, None] + kk[None, :], mask=m2, other=0.0)
    res = tl.load(lb + RK, mask=ok, other=0.0)
    qq = tl.load(QQ + row)
    z2 = _mul_rn(z, z, NATIVE)
    a = _tree(_mul_rn(lam, z2, NATIVE), BP, RK, LOGRK)
    s = _tree(z2, BP, RK, LOGRK)
    quad = a + _mul_rn(res, qq - s, NATIVE)
    tl.store(OUT + row.to(tl.int64) * so_row + p0 + pp, quad, mask=ok)


def quad_block(z, lr, qq, out, p0):
    """page_est's quadratic term of pages p0 .. p0 + pb - 1, as the reference's
    (l[:rk] * z^2).sum(-1) + l[rk] * (qq - (z^2).sum(-1)) op for op: z (G, R, e, pb, rk) contiguous (the einsum's
    product), lr (G, P, rk + 1), qq (G, R, e) |q|^2, out (G, R, e, P) written in place."""
    G, R, e, pb, rk = z.shape
    rows = G * R * e
    BP = 64
    NATIVE = not os.environ.get("TRITON_INTERPRET")
    _quad_k[(rows, triton.cdiv(pb, BP))](z, lr, qq.contiguous(), out, out.shape[-1], p0, pb, R * e, lr.stride(0),
                                         lr.stride(1), out.shape[-1], RK=rk, LOGRK=rk.bit_length() - 1, BP=BP,
                                         NATIVE=NATIVE, num_warps=4)


# ------------------------------------------------------------------------------- summaries: per-page products
@triton.jit
def _xu_k(X, U, Y, D, RK: tl.constexpr, NP: tl.constexpr, BK: tl.constexpr, ROWS: tl.constexpr):
    """Y[b] = X[b] @ U[b]: X (B, ROWS, D), U (B, D, RK), Y (B, ROWS, RK); IEEE fp32 FMA chain over ascending d."""
    b = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, ROWS)
    j = tl.arange(0, NP)
    kk = tl.arange(0, BK)
    acc = tl.zeros((ROWS, NP), dtype=tl.float32)
    xb = X + b * ROWS * D
    ub = U + b * D * RK
    for k0 in range(0, D, BK):
        a = tl.load(xb + r[:, None] * D + (k0 + kk)[None, :])
        u = tl.load(ub + (k0 + kk)[:, None] * RK + j[None, :], mask=(j < RK)[None, :], other=0.0)
        acc = tl.dot(a, u, acc, input_precision="ieee")
    tl.store(Y + b * ROWS * RK + r[:, None] * RK + j[None, :], acc, mask=(j < RK)[None, :])


@triton.jit
def _xty_k(X, Yv, Z, D, RK: tl.constexpr, NP: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr,
           ROWS: tl.constexpr):
    """Z[b] = X[b]^T @ Y[b]: X (B, ROWS, D), Y (B, ROWS, RK), Z (B, D, RK); FMA chain over ascending rows."""
    b = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    j = tl.arange(0, NP)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BD, NP), dtype=tl.float32)
    xb = X + b * ROWS * D
    yb = Yv + b * ROWS * RK
    for k0 in tl.static_range(0, ROWS, BK):
        a = tl.load(xb + (k0 + kk)[None, :] * D + d[:, None], mask=(d < D)[:, None], other=0.0)
        y = tl.load(yb + (k0 + kk)[:, None] * RK + j[None, :], mask=(j < RK)[None, :], other=0.0)
        acc = tl.dot(a, y, acc, input_precision="ieee")
    tl.store(Z + b * D * RK + d[:, None] * RK + j[None, :], acc, mask=(d < D)[:, None] & (j < RK)[None, :])


@triton.jit
def _xtxu_k(X, U, Z, D, RK: tl.constexpr, NP: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr,
            ROWS: tl.constexpr):
    """Z[b] = X[b]^T @ (X[b] @ U[b]) in one program per page: Y = X U (ROWS, RK) stays in registers (the FMA chain of
    _xu_k), then Z by blocks of BD columns of X (the chain of _xty_k); the page is read twice (the second from L2)."""
    b = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, ROWS)
    j = tl.arange(0, NP)
    kk = tl.arange(0, BK)
    xb = X + b * ROWS * D
    ub = U + b * D * RK
    y = tl.zeros((ROWS, NP), dtype=tl.float32)
    for k0 in range(0, D, BK):
        a = tl.load(xb + r[:, None] * D + (k0 + kk)[None, :])
        u = tl.load(ub + (k0 + kk)[:, None] * RK + j[None, :], mask=(j < RK)[None, :], other=0.0)
        y = tl.dot(a, u, y, input_precision="ieee")
    dd = tl.arange(0, BD)
    for d0 in range(0, D, BD):
        a = tl.load(xb + r[None, :] * D + (d0 + dd)[:, None])
        z = tl.dot(a, y, input_precision="ieee")
        tl.store(Z + b * D * RK + (d0 + dd)[:, None] * RK + j[None, :], z, mask=(j < RK)[None, :])


def _ok(X, rk):
    """The kernels' shapes (else the caller keeps torch.bmm): batch >= 3 (cuBLAS takes another kernel for a single
    matrix: measured not bit-equal at B = 1), D a multiple of 32, rank <= 16."""
    return X.dim() == 3 and X.shape[0] >= 3 and X.shape[1] in (64, 128) and X.shape[2] % 32 == 0 and rk <= 16 \
        and X.dtype == torch.float32 and X.is_contiguous()


def page_xtxu(X, U):
    """X^T (X U) per page, bit for bit torch.bmm's (X (B, 128, D) contiguous fp32, U (B, D, rk))."""
    if not _ok(X, U.shape[-1]):
        return X.transpose(1, 2) @ (X @ U)
    B, R, D = X.shape
    rk = U.shape[-1]
    Z = torch.empty(B, D, rk, device=X.device, dtype=torch.float32)
    _xtxu_k[(B,)](X, U.contiguous(), Z, D, RK=rk, NP=16, BD=32, BK=32, ROWS=R, num_warps=4)
    return Z


def page_xu(X, U):
    if not _ok(X, U.shape[-1]):
        return X @ U
    B, R, D = X.shape
    rk = U.shape[-1]
    Y = torch.empty(B, R, rk, device=X.device, dtype=torch.float32)
    _xu_k[(B,)](X, U.contiguous(), Y, D, RK=rk, NP=max(16, triton.next_power_of_2(rk)), BK=32, ROWS=R,
                num_warps=4)
    return Y


def page_xty(X, Y):
    if not _ok(X, Y.shape[-1]):
        return X.transpose(1, 2) @ Y
    B, R, D = X.shape
    rk = Y.shape[-1]
    Z = torch.empty(B, D, rk, device=X.device, dtype=torch.float32)
    BD = 64
    _xty_k[(B, triton.cdiv(D, BD))](X, Y.contiguous(), Z, D, RK=rk, NP=max(16, triton.next_power_of_2(rk)), BD=BD,
                                    BK=32, ROWS=R, num_warps=4)
    return Z


# ------------------------------------------------------------------------- summaries: CholQR2 in torch's order
# selector._cholqr2's two reductions as torch evaluates them on CUDA (ATen Reduce.cuh; measured bit for bit):
#   gram(Y) = (Yt[:, :, None, :] * Yt[:, None, :, :]).sum(-1), Y (B, D, k): the product is laid out with D outermost,
#     so the sum is a non-fastest-dim reduction: 4 threads split D (thread t: d = t + 4 j), each with 4 accumulators
#     (j mod 4) summed in ascending j, combined ((a0 + a1) + a2) + a3, then the shared-memory tree (t0 + t2) + (t1 + t3)
#   (X[:, :, :, None] * Ri[:, None, :, :]).sum(2): the order follows Ri's layout. Ri from solve_triangular is
#     column-major, so k is the product's fastest dim: 8 lanes and the halving tree ((p0 + p4) + (p2 + p6)) +
#     ((p1 + p5) + (p3 + p7)); a row-major Ri: one thread, 4 accumulators (k mod 4) a_i = p_i + p_{i+4} combined
#     ((a0 + a1) + a2) + a3
# Every product is rounded on its own (mul.rn) as the materialised torch product.
@triton.jit
def _pick(v, idx, i):
    """v summed over the axis-0 entries where idx == i (one entry: exact)."""
    return tl.sum(tl.where(idx == i, v, 0.0), 0)


@triton.jit
def _gram_k(Y, G, D, K: tl.constexpr, NATIVE: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, 16)
    a = tl.arange(0, K)
    yb = Y + b * D * K
    acc = tl.zeros((16, K, K), dtype=tl.float32)            # [4 i + t] (j = 4 m + i, d = 16 m + 4 i + t)
    for m in range(0, D // 16):
        y = tl.load(yb + (16 * m + r)[:, None] * K + a[None, :])            # (16, K)
        p = _mul_rn(y[:, :, None], y[:, None, :], NATIVE)                     # (16, K, K)
        acc = acc + p
    r3 = r[:, None, None]
    v0 = ((_pick(acc, r3, 0) + _pick(acc, r3, 4)) + _pick(acc, r3, 8)) + _pick(acc, r3, 12)
    v1 = ((_pick(acc, r3, 1) + _pick(acc, r3, 5)) + _pick(acc, r3, 9)) + _pick(acc, r3, 13)
    v2 = ((_pick(acc, r3, 2) + _pick(acc, r3, 6)) + _pick(acc, r3, 10)) + _pick(acc, r3, 14)
    v3 = ((_pick(acc, r3, 3) + _pick(acc, r3, 7)) + _pick(acc, r3, 11)) + _pick(acc, r3, 15)
    g = (v0 + v2) + (v1 + v3)
    tl.store(G + b * K * K + a[:, None] * K + a[None, :], g)


@triton.jit
def _mulri_k(X, RI, OUT, D, s_rk, s_rc, K: tl.constexpr, BD: tl.constexpr, NATIVE: tl.constexpr,
             COLMAJOR: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    kk = tl.arange(0, K)
    ok = d < D
    x = tl.load(X + b * D * K + d[:, None] * K + kk[None, :], mask=ok[:, None], other=0.0)      # (BD, K)
    ri = tl.load(RI + b * K * K + kk[:, None] * s_rk + kk[None, :] * s_rc)                       # (K, K)
    p = _mul_rn(x[:, :, None], ri[None, :, :], NATIVE)                                           # (BD, K[k], K[c])
    pt = tl.permute(p, (1, 0, 2))                                                                # (K[k], BD, K[c])
    k3 = kk[:, None, None]
    a0 = _pick(pt, k3, 0) + _pick(pt, k3, 4)
    a1 = _pick(pt, k3, 1) + _pick(pt, k3, 5)
    a2 = _pick(pt, k3, 2) + _pick(pt, k3, 6)
    a3 = _pick(pt, k3, 3) + _pick(pt, k3, 7)
    if COLMAJOR:                    # k fastest in the product: 8 lanes, the shfl-down halving tree
        o = (a0 + a2) + (a1 + a3)
    else:                           # one thread, 4 accumulators (k mod 4), combined in order
        o = ((a0 + a1) + a2) + a3
    tl.store(OUT + b * D * K + d[:, None] * K + kk[None, :], o, mask=ok[:, None])


def chol_ok(X):
    """Shapes whose torch reduction configuration the kernels reproduce (measured): rank 8, D a multiple of 16,
    batch >= 3, contiguous fp32."""
    return X.dim() == 3 and X.shape[-1] == 8 and X.shape[1] % 16 == 0 and X.shape[1] >= 64 and X.shape[0] >= 3 \
        and X.dtype == torch.float32 and X.is_contiguous()


def gram(Y):
    B, D, K = Y.shape
    G = torch.empty(B, K, K, device=Y.device, dtype=torch.float32)
    _gram_k[(B,)](Y, G, D, K=K, NATIVE=not os.environ.get("TRITON_INTERPRET"), num_warps=4)
    return G


def mul_ri(X, Ri):
    B, D, K = X.shape
    out = torch.empty_like(X)
    BD = 64
    assert Ri.stride(0) == K * K and sorted(Ri.stride()[1:]) == [1, K]
    _mulri_k[(B, triton.cdiv(D, BD))](X, Ri, out, D, Ri.stride(1), Ri.stride(2), K=K, BD=BD,
                                      NATIVE=not os.environ.get("TRITON_INTERPRET"), COLMAJOR=Ri.stride(1) == 1,
                                      num_warps=4)
    return out


# ------------------------------------------------------------------------- clustering features on the fly
@triton.jit
def _feat_k(KR, C, IR, ROWS, QM, OUT, n, DR, Da, G, s_kr, s_c, s_ir, s_out, HAS_ROWS: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """OUT[i, g Da + j] = sum_k (x_t[k] inv_r[t, g]) QM_g[k, j], t = ROWS[i] (or t = i), x_t = [k_rope_t | c_t] as fp32
    (the 16-bit cache values, exact), the product per element rounded before the FMA chain over ascending k."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    g = tl.program_id(2)
    i = pm * BM + tl.arange(0, BM)
    ok = i < n
    if HAS_ROWS:
        t = tl.load(ROWS + i, mask=ok, other=0).to(tl.int64)
    else:
        t = i.to(tl.int64)
    j = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    w = tl.load(IR + t * s_ir + g, mask=ok, other=0.0)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    qb = QM + g.to(tl.int64) * Da * Da
    for k0 in range(0, Da, BK):
        k = k0 + kk
        isr = k < DR
        xr = tl.load(KR + t[:, None] * s_kr + k[None, :], mask=ok[:, None] & isr[None, :], other=0.0).to(tl.float32)
        xc = tl.load(C + t[:, None] * s_c + (k - DR)[None, :], mask=ok[:, None] & ~isr[None, :] & (k < Da)[None, :],
                     other=0.0).to(tl.float32)
        a = tl.where(isr[None, :], xr, xc) * w[:, None]
        b = tl.load(qb + k[:, None] * Da + j[None, :], mask=(k < Da)[:, None] & (j < Da)[None, :], other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
    tl.store(OUT + i.to(tl.int64)[:, None] * s_out + g * Da + j[None, :], acc, mask=ok[:, None] & (j < Da)[None, :])


def features(kr, c, ir, QM, rows=None, start=0, n=None, out=None):
    """Clustering features of window tokens: rows (index tensor) or start .. start + n - 1 -> (n, G Da) fp32, with
    QM (G, Da, Da) fp32 contiguous; kr (T, DR), c (T, DL) the 16-bit (or fp32) cache rows, ir (T, G) fp32."""
    G, Da, _ = QM.shape
    DR = kr.shape[1]
    if rows is not None:
        n = rows.numel()
    if out is None:
        out = torch.empty(n, G * Da, device=c.device, dtype=torch.float32)
    if n == 0:
        return out
    kr_, c_, ir_ = (kr, c, ir) if rows is not None else (kr[start:], c[start:], ir[start:])
    BM, BN, BK = 64, 64, 32
    _feat_k[(triton.cdiv(n, BM), triton.cdiv(Da, BN), G)](
        kr_, c_, ir_, rows if rows is not None else kr_, QM, out, n, DR, Da, G, kr_.stride(0), c_.stride(0),
        ir_.stride(0), out.stride(0), HAS_ROWS=rows is not None, BM=BM, BN=BN, BK=BK, num_warps=4)
    return out


# ------------------------------------------------------------------------- k-means: deterministic centroid sums
@triton.jit
def _csum_k(X, sx, PERM, START, ACC, D, BD: tl.constexpr):
    """ACC[c, d] += sum of X[PERM[i], d] over i = START[c] .. START[c + 1] - 1, one row at a time in that order, in
    fp64 (each (cluster, column block) is one program: no atomics, a fixed order)."""
    cl = tl.program_id(0)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    ok = d < D
    a = tl.load(START + cl)
    b = tl.load(START + cl + 1)
    pa = ACC + cl.to(tl.int64) * D + d
    acc = tl.load(pa, mask=ok, other=0.0)
    for i in range(a, b):
        r = tl.load(PERM + i).to(tl.int64)
        acc += tl.load(X + r * sx + d, mask=ok, other=0.0).to(tl.float64)
    tl.store(pa, acc, mask=ok)


class CentroidSums:
    """Per-cluster sums of feature rows, run to run bit-identical (selector.DETERMINISTIC): the rows of every cluster
    are added in ascending row order, one at a time, into an fp64 accumulator (k, D); the result is rounded to fp32
    once. Rows may come in chunks (add() per chunk, in row order): the sum is the same row-by-row chain, so the chunked
    (host-streamed / on-the-fly features) and the one-call paths give the same bits. Replaces index_add_, whose fp32
    atomics add a cluster's rows in arrival order (different bits run to run). Memory: the (k, D) fp64 accumulator
    plus an int64 sort of the chunk's labels."""

    def __init__(self, k, D, device):
        self.k, self.D = k, D
        self.acc = torch.zeros(k, D, dtype=torch.float64, device=device)

    def add(self, X, lab):
        n = lab.numel()
        if n == 0:
            return
        X = X if X.stride(-1) == 1 else X.contiguous()
        srt = torch.sort(lab, stable=True)
        perm = srt.indices
        start = torch.zeros(self.k + 1, dtype=torch.int64, device=lab.device)
        start[1:] = torch.cumsum(torch.bincount(lab, minlength=self.k), 0)
        BD = 256
        _csum_k[(self.k, triton.cdiv(self.D, BD))](X, X.stride(0), perm, start, self.acc, self.D, BD=BD,
                                                   num_warps=2)

    def result(self):
        return self.acc.float()
