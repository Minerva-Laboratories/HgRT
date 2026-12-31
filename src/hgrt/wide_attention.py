"""Causal CUDA prefill for expanded MLA keys and narrower values."""
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_tile(Q, K, V, Out, scale, nq, nk, groups,
                 qb, qh, qt, kb, kh, kt, vb, vh, vt,
                 R: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    batch_group = tl.program_id(1)
    batch, group = batch_group // groups, batch_group % groups
    row = tl.arange(0, BM)
    query = tl.program_id(0) * (BM // R) + row // R
    head = group * R + row % R
    limit = nk - nq + query
    qptr = Q + batch * qb + head * qh + query * qt
    kptr = K + batch * kb + group * kh
    vptr = V + batch * vb + group * vh
    channel = tl.arange(0, DV)
    peak = tl.full((BM,), -float("inf"), tl.float32)
    total = tl.zeros((BM,), tl.float32)
    weighted = tl.zeros((BM, DV), tl.float32)
    stop = tl.minimum(nk, nk - nq + (tl.program_id(0) + 1) * (BM // R))
    for start in range(0, stop, BN):
        col = start + tl.arange(0, BN)
        dot = tl.zeros((BM, BN), tl.float32)
        for block in tl.static_range(0, (DK + BD - 1) // BD):
            d = block * BD + tl.arange(0, BD)
            left = tl.load(qptr[:, None] + d[None, :], (query[:, None] < nq) & (d[None, :] < DK), 0.)
            right = tl.load(kptr + col[:, None] * kt + d[None, :], (col[:, None] < nk) & (d[None, :] < DK), 0.)
            dot += tl.dot(left, tl.trans(right))
        logits = tl.where(col[None, :] <= limit[:, None], dot * scale, -float("inf"))
        updated = tl.maximum(peak, tl.max(logits, axis=1))
        factor = tl.exp2(peak - updated)
        weights = tl.exp2(logits - updated[:, None])
        values = tl.load(vptr + col[:, None] * vt + channel[None, :], col[:, None] < nk, 0.)
        weighted = weighted * factor[:, None] + tl.dot(weights.to(values.dtype), values)
        total = total * factor + tl.sum(weights, axis=1)
        peak = updated
    offset = ((batch * groups * R + head) * nq + query) * DV
    tl.store(Out + offset[:, None] + channel[None, :], weighted / total[:, None], query[:, None] < nq)


def wide_attention(q, k, v, scale, *, BM=64, BN=32, BD=64, num_warps=4, num_stages=1):
    """Attend from the last Q positions of K. Input layout is batch, head, token, channel."""
    b, h, nq, dk = q.shape
    groups, nk, dv = k.size(1), k.size(2), v.size(-1)
    if (not q.is_cuda or q.device != k.device or q.device != v.device or
            q.dtype != k.dtype or q.dtype != v.dtype or q.dtype not in (torch.float16, torch.bfloat16)):
        raise ValueError("Expected matching CUDA fp16 or bf16 tensors")
    if (not 0 < nq <= nk or not 0 < groups <= h or h % groups or
            k.shape != (b, groups, nk, dk) or v.shape != (b, groups, nk, dv)):
        raise ValueError("Incompatible grouped causal attention shapes")
    ratio = h // groups
    if BM % ratio or any(x < 16 or x & (x - 1) for x in (BM, BN, BD, dv)):
        raise ValueError("Use power-of-two tiles and value width >= 16, with whole groups per tile")
    q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
    out = q.new_empty(b, h, nq, dv)
    grid = (triton.cdiv(nq, BM // ratio), b * groups)
    with torch.cuda.device(q.device):
        _causal_tile[grid](q, k, v, out, scale * 1.4426950408889634, nq, nk, groups,
                           *q.stride()[:3], *k.stride()[:3], *v.stride()[:3],
                           ratio, dk, dv, BM, BN, BD, num_warps=num_warps, num_stages=num_stages)
    return out
