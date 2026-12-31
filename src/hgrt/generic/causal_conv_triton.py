"""CUDA depthwise causal convolution for Qwen Gated DeltaNet.

One output per lane. The single-token update also shifts the fixed-size
convolution cache in place, with no concatenation or intermediate convolution.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _prefill(X, W, Y, B: tl.constexpr, C: tl.constexpr, T: tl.constexpr,
             K: tl.constexpr, XS0: tl.constexpr, XS1: tl.constexpr, XS2: tl.constexpr,
             WS0: tl.constexpr, WS1: tl.constexpr, TIME_CONTIG: tl.constexpr,
             BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b = i // (C * T)
    if TIME_CONTIG:
        c = i // T % C
        t = i % T
    else:
        t = i // C % T
        c = i % C
    valid = b < B
    acc = tl.full((BLOCK,), 0, tl.float32)
    for k in tl.static_range(K):
        src = t + k + 1 - K
        x = tl.load(X + b * XS0 + c * XS1 + src * XS2,
                    valid & (src >= 0), other=0).to(tl.float32)
        w = tl.load(W + c * WS0 + k * WS1, valid, other=0).to(tl.float32)
        acc += x * w
    # Match the reference's convolution output rounding before SiLU.
    v = acc.to(Y.dtype.element_ty).to(tl.float32)
    tl.store(Y + i, v / (1.0 + tl.exp(-v)), valid)


@triton.jit
def _update(X, S, W, Y, B: tl.constexpr, C: tl.constexpr, K: tl.constexpr,
            XS0: tl.constexpr, XS1: tl.constexpr, SS0: tl.constexpr,
            SS1: tl.constexpr, SS2: tl.constexpr, WS0: tl.constexpr,
            WS1: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b = i // C
    c = i % C
    valid = b < B
    s = S + b * SS0 + c * SS1
    acc = tl.full((BLOCK,), 0, tl.float32)
    for k in tl.static_range(K - 1):
        # Shift left, reading each source before writing its predecessor.
        x = tl.load(s + (k + 1) * SS2, valid, other=0)
        tl.store(s + k * SS2, x, valid)
        w = tl.load(W + c * WS0 + k * WS1, valid, other=0)
        acc += x.to(tl.float32) * w.to(tl.float32)
    x = tl.load(X + b * XS0 + c * XS1, valid, other=0)
    tl.store(s + (K - 1) * SS2, x, valid)
    w = tl.load(W + c * WS0 + (K - 1) * WS1, valid, other=0)
    acc += x.to(tl.float32) * w.to(tl.float32)
    v = acc.to(Y.dtype.element_ty).to(tl.float32)
    tl.store(Y + i, v / (1.0 + tl.exp(-v)), valid)


def prefill(x, weight):
    b, c, t = x.shape
    time_contig = x.stride(2) == 1
    out = (torch.empty((b, c, t), dtype=x.dtype, device=x.device) if time_contig else
           torch.empty((b, t, c), dtype=x.dtype, device=x.device).transpose(1, 2))
    _prefill[(triton.cdiv(b * c * t, 256),)](
        x, weight, out, b, c, t, weight.shape[1], *x.stride(), *weight.stride(),
        time_contig, 256, num_warps=4, enable_fp_fusion=False)
    return out


def update(x, state, weight):
    b, c, _ = x.shape
    out = torch.empty((b, c, 1), dtype=x.dtype, device=x.device)
    _update[(triton.cdiv(b * c, 256),)](
        x, state, weight, out, b, c, weight.shape[1], *x.stride()[:2],
        *state.stride(), *weight.stride(), 256, num_warps=4, enable_fp_fusion=False)
    return out
