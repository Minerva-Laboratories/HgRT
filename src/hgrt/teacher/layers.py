"""Layer pieces of the teacher prefill, device-agnostic torch (GEMMs through cuBLAS on the GPU): RMS norm, the Gated
DeltaNet mixer with carried state, the routed-expert block. Semantics = transformers' qwen3_5_moe modeling file."""
import torch
import torch.nn.functional as F


def rms(x, w1, eps):
    """HF Qwen3_5MoeRMSNorm: fp32 norm, times (1 + weight) (w1 = 1 + weight, fp32), back to x's dtype."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w1).to(x.dtype)


def _hf_fns(device):
    """(chunk gated delta rule, is fla): on CUDA the function HF itself calls (fla's Triton kernel when fla is
    installed), on the CPU HF's torch implementation (fla's kernel cannot read CPU tensors)."""
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
    f = M.torch_chunk_gated_delta_rule
    if torch.device(device).type != "cuda":
        f = getattr(f, "__wrapped__", f)
    return f


class GDNState:
    """carried state of one Gated DeltaNet layer for one sequence: the last K - 1 conv inputs and the recurrent state."""

    def __init__(self):
        self.conv = None            # (conv_dim, K - 1)
        self.rec = None             # (1, nv, dk, dv) fp32


def gdn_mixer(h, W, st, cfg):
    """h (n, H) normed input chunk -> (n, H) mixer output; W the layer's weights, st GDNState (updated)."""
    n = h.shape[0]
    nk, nv, dk, dv = cfg["nk"], cfg["nv"], cfg["dk"], cfg["dv"]
    kd, vd = nk * dk, nv * dv
    mixed = (h @ W["qkv"].T).T                                            # (conv_dim, n)
    z = (h @ W["z"].T).view(n, nv, dv)
    b, a = h @ W["b"].T, h @ W["a"].T
    cw = W["conv"]                                                        # (conv_dim, K) fp32
    K = cw.shape[-1]
    prev = st.conv if st.conv is not None else mixed.new_zeros(mixed.shape[0], K - 1)
    xin = torch.cat([prev, mixed], 1)
    st.conv = xin[:, -(K - 1):].clone()
    mixed = F.silu(F.conv1d(xin[None].to(cw.dtype), cw[:, None], None, padding=0, groups=cw.shape[0]))[0]
    mixed = mixed.to(h.dtype).T                                           # (n, conv_dim)
    q, k, v = torch.split(mixed, [kd, kd, vd], -1)
    q, k, v = q.reshape(1, n, nk, dk), k.reshape(1, n, nk, dk), v.reshape(1, n, nv, dv)
    beta = b.sigmoid()[None]
    g = (-W["A_log"].float().exp() * F.softplus(a.float() + W["dt_bias"]))[None]
    if nv // nk > 1:
        q, k = q.repeat_interleave(nv // nk, 2), k.repeat_interleave(nv // nk, 2)
    o, st.rec = _hf_fns(h.device)(q, k, v, g=g, beta=beta, initial_state=st.rec, output_final_state=True,
                                  use_qk_l2norm_in_kernel=True)
    o = o.reshape(n, nv, dv)
    of = o.float()                                                        # HF Qwen3_5MoeRMSNormGated
    of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + cfg["eps"])
    o = (W["gn"] * of.to(h.dtype)) * F.silu(z.float())
    return o.to(h.dtype).reshape(n, vd) @ W["out"].T


def route(x, router, top_k):
    """HF Qwen3_5MoeTopKRouter: softmax in fp32, top-k, renormalised -> (idx (n, k) long, w (n, k) x.dtype)."""
    p = torch.softmax((x @ router.T).float(), -1)
    w, idx = torch.topk(p, top_k, -1)
    return idx, (w / w.sum(-1, keepdim=True)).to(x.dtype)


def experts_grouped(x, idx, w, gu, down):
    """Routed experts as grouped GEMMs: the (token, expert) pairs stably sorted by expert, inputs gathered once, one
    contiguous segment per expert (gate_up GEMM, SiLU(gate) * up, down GEMM), one index_add back.
    x (n, H); idx, w (n, k); gu (E, 2 I, H); down (E, H, I) -> (n, H)."""
    n, k = idx.shape
    E = gu.shape[0]
    fe = idx.reshape(-1)
    order = torch.argsort(fe, stable=True)
    tok = torch.div(order, k, rounding_mode="floor")
    xs = x.index_select(0, tok)
    ys = torch.empty_like(xs)
    cnt = torch.bincount(fe, minlength=E).tolist()                        # one host sync per chunk
    o = 0
    for e, c in enumerate(cnt):
        if c:
            g, u = (xs[o:o + c] @ gu[e].T).chunk(2, -1)
            ys[o:o + c] = (F.silu(g) * u) @ down[e].T
            o += c
    ys.mul_(w.reshape(-1).index_select(0, order)[:, None])
    return torch.zeros_like(x).index_add_(0, tok, ys)


def moe_block(x, W, top_k):
    """HF Qwen3_5MoeSparseMoeBlock on a chunk x (n, H)."""
    idx, w = route(x, W["router"], top_k)
    y = experts_grouped(x, idx, w, W["gu"], W["down"])
    sh = (F.silu(x @ W["sh_gate"].T) * (x @ W["sh_up"].T)) @ W["sh_down"].T
    return y + torch.sigmoid(x @ W["sh_g"].T) * sh
