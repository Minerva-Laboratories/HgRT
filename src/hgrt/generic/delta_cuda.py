"""Single-token gated delta rule with the reference fp32 reduction order."""
import torch
import triton
import triton.language as tl


@triton.jit
def _decay(S, D, K, NEXT, PROD, N, KD: tl.constexpr, VD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    row = i // VD
    state = tl.load(S + i, mask, 0.) * tl.load(D + row // KD, mask, 0.)
    tl.store(NEXT + i, state, mask)
    tl.store(PROD + i, state * tl.load(K + row, mask, 0.), mask)


@triton.jit
def _correct(S, K, Q, V, MEMORY, BETA, PROD, N, KD: tl.constexpr, VD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    row = i // VD
    head = row // KD
    vi = head * VD + i % VD
    delta = (tl.load(V + vi, mask, 0.) - tl.load(MEMORY + vi, mask, 0.)) * tl.load(BETA + head, mask, 0.)
    state = tl.load(S + i, mask, 0.) + tl.load(K + row, mask, 0.) * delta
    tl.store(S + i, state, mask)
    tl.store(PROD + i, state * tl.load(Q + row, mask, 0.), mask)


def _step(q, k, v, decay, beta, state):
    """Contiguous FP32 vectors [batch, heads, width], gates [batch, heads]."""
    kd, vd = state.shape[-2:]
    n = state.numel()
    next_state = torch.empty_like(state)
    product = torch.empty_like(state)
    grid = (triton.cdiv(n, 256),)
    _decay[grid](state, decay, k, next_state, product, n, kd, vd, 256, enable_fp_fusion=False)
    memory = product.sum(-2)
    _correct[grid](next_state, k, q, v, memory, beta, product, n, kd, vd, 256, enable_fp_fusion=False)
    return product.sum(-2), next_state
