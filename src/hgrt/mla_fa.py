"""MLA prefill attention in absorbed form: Mercurius-Pipeline's fused Triton flash kernel (src/mercurius/arch/
mla_absorbed.py at d69bbba, _scores / _fwd_k / _cfg / _prep_q / _fp16_range), vendored with two additions for HgRT's
prefill reads:

  * a separate value matrix (SEPV): the dense4 read's coded tokens have keys M_b + s_k Y and values M_b + s_v Y
    (different shrinkage); without it the values are the keys' latent part (the exact cache: V = c);
  * a non-causal slice (CAUSAL=False: every one of the n keys is read by every row), so a long context is attended
    slice by slice and the slices merged by log-sum-exp on the host.

The layer is one shared "KV head": rows m = i H + h (chunk row i, head h; the (M, H, .) layout of HgRT's q / olat),
logit(m, t) = scale ir[t, g(h)] (q_lat[m] . c[t] + q_rope[m] . k_rope[t]), every key tile read once for all heads of
the block's rows, the per-token per-group 1 / rms a column factor on the fp32 logits (no per-group key copies).
Online softmax over 64-token tiles, o_lat accumulated in fp32 in 128-channel chunks. Causal (bottom-right, as the
source): row i at relative position qoff + i reads keys 0 .. qoff + i. Queries: fp16 scaled by one power of two into
range ("fp16", the source's default; bf16 caches converted to fp16 in the kernel when they fit fp16's range) or bf16
hi (+ lo: "split").
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _scores(qh_ptr, ql_ptr, qr_ptr, mq, okm, c_ptr, kr_ptr, tok, okt, s_ct, s_krt,
            DL: tl.constexpr, DR: tl.constexpr, NC: tl.constexpr, SPLIT: tl.constexpr, PREC: tl.constexpr,
            CVT: tl.constexpr = False):
    """raw (BM, BN) = q_lat . c[tok] + q_rope . k_rope[tok] (fp32 accumulation); also the NC latent chunks of the tile."""
    offs_c = tl.arange(0, 128)
    offs_r = tl.arange(0, DR)
    kr = tl.load(kr_ptr + tok[:, None] * s_krt + offs_r[None, :], mask=okt[:, None], other=0.0)
    if CVT:
        kr = kr.to(tl.float16)
    qr = tl.load(qr_ptr + mq[:, None] * DR + offs_r[None, :], mask=okm[:, None], other=0.0)
    raw = tl.dot(qr, tl.trans(kr), input_precision=PREC)
    cs = ()
    for ch in tl.static_range(NC):
        cc = tl.load(c_ptr + tok[:, None] * s_ct + ch * 128 + offs_c[None, :], mask=okt[:, None], other=0.0)
        if CVT:
            cc = cc.to(tl.float16)
        q = tl.load(qh_ptr + mq[:, None] * DL + ch * 128 + offs_c[None, :], mask=okm[:, None], other=0.0)
        raw += tl.dot(q, tl.trans(cc), input_precision=PREC)
        if SPLIT:
            q2 = tl.load(ql_ptr + mq[:, None] * DL + ch * 128 + offs_c[None, :], mask=okm[:, None], other=0.0)
            raw += tl.dot(q2, tl.trans(cc), input_precision=PREC)
        cs = cs + (cc,)
    return raw, cs


@triton.jit
def _fwd_k(qh_ptr, ql_ptr, qr_ptr, c_ptr, kr_ptr, v_ptr, ir_ptr, o_ptr, lse_ptr,
           M, Tk, qoff, scale, s_ct, s_krt, s_vt,
           H: tl.constexpr, NG: tl.constexpr, DL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr,
           BN: tl.constexpr, SPLIT: tl.constexpr, PREC: tl.constexpr, CVT: tl.constexpr = False,
           SEPV: tl.constexpr = False, CAUSAL: tl.constexpr = True, HOIST: tl.constexpr = False, z0=0,
           LSE_ONLY: tl.constexpr = False):
    """One program per BM (row, head) pairs: online softmax over the visible tokens, o_lat (M, DL) fp32 and the
    row log-sum-exp (natural log, of the scaled logits). LSE_ONLY: the log-sum-exp alone (no P V, no o_lat; the same
    m / l arithmetic, so the same lse)."""
    NC: tl.constexpr = DL // 128
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    okm = offs_m < M
    pos = qoff + offs_m // H                               # relative position of the query row
    grp = (offs_m % H) // (H // NG)
    offs_n = tl.arange(0, BN)
    pos_lo = qoff + (pid * BM) // H                        # first row of the block: tokens < pos_lo + 1 all visible
    last = pid * BM + BM - 1
    last = last - (last >= M).to(tl.int32) * (last - M + 1)        # min(last row of the block, M - 1)
    if CAUSAL:
        pos_hi = tl.minimum(qoff + last // H, Tk - 1)      # a slice may end before the block's last row
        n_full = (tl.minimum(pos_lo + 1, Tk) // BN) * BN
    else:
        pos_hi = Tk - 1
        n_full = Tk + BN
    m_i = tl.full([BM], -float("inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = ()
    for ch in tl.static_range(NC):
        acc = acc + (tl.zeros([BM, 128], tl.float32),)
    LOG2E: tl.constexpr = 1.4426950408889634
    hi = pos_hi + 1
    offs_c = tl.arange(0, 128)
    for j in range(0, hi, BN):
        tok = j + offs_n
        okt = tok <= pos_hi
        if HOIST:
            mq = offs_m                                    # loop-invariant query loads (kept on chip where they fit)
        else:
            mq = offs_m + z0 * j                           # loop-variant: the query chunks are reloaded per tile
        raw, cs = _scores(qh_ptr, ql_ptr, qr_ptr, mq, okm, c_ptr, kr_ptr, tok, okt, s_ct, s_krt, DL, DR, NC, SPLIT,
                          PREC, CVT)
        irt = tl.load(ir_ptr + tok[None, :] * NG + grp[:, None], mask=okt[None, :], other=0.0)
        s = raw * irt * (scale * LOG2E)
        if CAUSAL:
            if j + BN > n_full:
                s = tl.where((tok[None, :] <= pos[:, None]) & okt[None, :], s, -float("inf"))
        else:
            s = tl.where(okt[None, :], s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
        if not LSE_ONLY:
            if CVT:
                pc = p.to(tl.float16)
            else:
                pc = p.to(c_ptr.dtype.element_ty)
            new = ()
            for ch in tl.static_range(NC):
                if SEPV:
                    vv = tl.load(v_ptr + tok[:, None] * s_vt + ch * 128 + offs_c[None, :], mask=okt[:, None],
                                 other=0.0)
                    if CVT:
                        vv = vv.to(tl.float16)
                    new = new + (acc[ch] * alpha[:, None] + tl.dot(pc, vv, input_precision=PREC),)
                else:
                    new = new + (acc[ch] * alpha[:, None] + tl.dot(pc, cs[ch], input_precision=PREC),)
            acc = new
    if not LSE_ONLY:
        inv_l = 1.0 / l_i
        for ch in tl.static_range(NC):
            tl.store(o_ptr + offs_m[:, None] * DL + ch * 128 + offs_c[None, :], acc[ch] * inv_l[:, None],
                     mask=okm[:, None])
    tl.store(lse_ptr + offs_m, (m_i + tl.log2(l_i)) / LOG2E, mask=okm)


CFG_OVERRIDE = None    # (BM, num_warps, num_stages) for benchmarks (BN stays 64: the softmax tiles, part of the result)


def _cfg(dtype, Tk=0):
    """(BM, BN, num_warps, num_stages): the source's forward sweep on the RTX 4050 (sm_89, 99 KB shared memory per
    block), ranks 384 / 512 / 640: 64-key tiles with 8 warps, 64-row blocks from 32K keys, 32-row blocks below."""
    if dtype == torch.float32:
        return (32, 16, 4, 1)
    return (64 if Tk >= 32768 else 32, 64, 8, 1)


def fp16_range(*ts):
    """16-bit tensors whose values all convert to fp16 in range (no overflow)."""
    for t in ts:
        lo, hi = torch.aminmax(t)
        if max(-float(lo), float(hi)) >= 65504.0:
            return False
    return True


def prep_q(qr, ql, cdt, mode="fp16"):
    """fp32 absorbed queries -> (hi, lo or None, q_rope, CVT, score multiplier). fp16: one power of two f puts
    max |q| at <= 2^14 (scores come back through 1 / f); split: bf16 hi + lo; bf16: hi only."""
    if cdt == torch.float32:                        # fp32 caches: IEEE fp32 dots (the decode kernels' precision)
        return ql.float().contiguous(), None, qr.float().contiguous(), False, 1.0
    if mode == "fp16":
        amax = float(torch.maximum(ql.abs().amax(), qr.abs().amax()))
        f = 2.0 ** math.floor(math.log2(16384.0 / amax)) if amax > 0 else 1.0
        return (ql * f).half().contiguous(), None, (qr * f).half().contiguous(), cdt == torch.bfloat16, 1.0 / f
    hi = ql.to(cdt)
    lo = (ql - hi.float()).to(cdt).contiguous() if mode == "split" else None
    return hi.contiguous(), lo, qr.to(cdt).contiguous(), False, 1.0


def mla_attn(qp, c, kr, ir, scale, H, G, qoff=0, causal=True, v=None, lse_only=False):
    """qp = prep_q(..) for M = rows x H (row m = i H + h); c (Tk, DL) latent keys, kr (Tk, DR) RoPE keys (16-bit, last
    dim contiguous), ir (Tk, G) fp32 contiguous (1 / rms per group), v (Tk, DL) values (None: c). causal: row i at
    relative position qoff + i reads keys 0 .. min(qoff + i, Tk - 1); else every key. -> (o_lat (M, DL) fp32,
    lse (M,) fp32, natural log). lse_only: (None, lse), the same lse without the P V work."""
    qh, qlo, qr, cvt, mult = qp
    M, DL = qh.shape
    DR = qr.shape[1]
    Tk = c.shape[0]
    assert DL % 128 == 0 and kr.shape[0] == Tk and ir.shape == (Tk, G) and ir.is_contiguous() and c.stride(1) == 1 \
        and kr.stride(1) == 1 and (v is None or (v.shape == c.shape and v.stride(1) == 1 and v.dtype == c.dtype))
    o = torch.empty(1 if lse_only else M, DL, dtype=torch.float32, device=qh.device)
    lse = torch.empty(M, dtype=torch.float32, device=qh.device)
    BM, BN, nw, ns = _cfg(c.dtype, Tk=Tk)
    if v is not None and DL >= 640:                 # the separate value tile: 64-row blocks exceed 99 KB at rank 640
        BM = 32
    if CFG_OVERRIDE is not None and c.dtype != torch.float32:
        BM, nw, ns = CFG_OVERRIDE
    split = qlo is not None
    prec = "ieee" if c.dtype == torch.float32 else "tf32"
    key = (DL, BM, split, cvt, v is not None, bool(causal), c.dtype, bool(lse_only))
    hoists = [False] if _NOHOIST.get(key) else [True, False]
    for hoist in hoists:                            # hoisted queries where the variant fits shared memory
        try:
            _fwd_k[(triton.cdiv(M, BM),)](qh, qlo if split else qh, qr, c, kr, c if v is None else v, ir, o, lse, M, Tk,
                                          qoff, scale * mult, c.stride(0), kr.stride(0),
                                          (c if v is None else v).stride(0), H=H, NG=G, DL=DL, DR=DR, BM=BM, BN=BN,
                                          SPLIT=split, PREC=prec, CVT=cvt, SEPV=v is not None, CAUSAL=bool(causal),
                                          HOIST=hoist, LSE_ONLY=bool(lse_only), num_warps=nw, num_stages=ns)
            break
        except triton.runtime.errors.OutOfResources:
            if not hoist:
                raise
            _NOHOIST[key] = True
    return (None if lse_only else o), lse


_NOHOIST = {}
