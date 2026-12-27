"""The tensor-core coarse passes (csrc/dyn_kernels.cu) against FoveaKV's fp32 pass: same partials, same logits; pass A
(keys only) and pass B (values from stored logits) against the one-pass form; the fine passes against fp64."""
import math

import pytest
import torch

from hgrt.dyn import BLK, COARSE_K, COARSE_V, D, G, coarse_pass, fg

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
              pytest.mark.skipif(__import__("hgrt.deps", fromlist=["x"]).foveakv_gpu().CODEC != "v1", reason="codec v1 (HGRT_FOVEAKV_CODEC=v1)")]


def _cache(P, Hkv=4, block_mean=True, seed=0):
    torch.manual_seed(seed)
    c = fg.FoveaKV(Hkv, P + 512, "cuda", k_frac=0.1, block_mean=block_mean)
    k = (torch.randn(P, Hkv, D, device="cuda") * .8 + .3).bfloat16()
    v = (torch.randn(P, Hkv, D, device="cuda") + .2).bfloat16()
    c.prefill(k, v)
    q = torch.randn(Hkv * G, D, device="cuda") * 2
    qk = ((q * c.scale).view(Hkv, G, D) @ c.Rt).contiguous()
    return c, qk


def _run(c, qk, n, tpb, tc, pages=None, n_dev=None):
    nb = -(-n // tpb)
    part = c._partials(nb)
    logits = torch.full_like(c.logits, float("nan"))
    if tc:
        coarse_pass(c, qk, n, tpb, part, logits=logits, n_dev=n_dev, pages=pages)
    else:
        fg.run_pass(1, qk, c.Hkv, c.cap, 0, n, None, tpb, 0, part, logits=logits, n_dev=n_dev, pages=pages,
                    **c._gs_args(0, 0, c.k4, c.v4))
    o, m, l, a = fg.ext().combine_partials(*part, nb, True)
    return o, m, l, logits


@pytest.mark.parametrize("block_mean", [True, False])
@pytest.mark.parametrize("n_live", [4096, 4096 - 128 - 16 * 3])
def test_coarse_tc_matches_fp32_pass(block_mean, n_live):
    c, qk = _cache(4096, block_mean=block_mean)
    n_dev = torch.tensor([n_live], dtype=torch.int32, device="cuda")
    tpb = fg.tpb_for(4096, c.Hkv)
    ref, mr, lr, lgr = _run(c, qk, 4096, tpb, False, n_dev=n_dev)
    out, m, l, lg = _run(c, qk, 4096, tpb, True, n_dev=n_dev)
    assert torch.allclose(m, mr, atol=1e-4, rtol=0)
    assert ((l - lr).abs() / lr).max() < 1e-4
    rel = (out - ref).norm(dim=-1) / ref.norm(dim=-1)
    assert rel.max() < 1e-4, rel.max()
    lg, lgr = lg[..., :n_live], lgr[..., :n_live]
    assert (lg - lgr).abs().max() < 1e-4 * lgr.abs().max()


def test_coarse_tc_pages():
    c, qk = _cache(8192)
    pages = torch.stack([torch.randperm(8192 // BLK, device="cuda")[:12] for _ in range(c.Hkv)]).int().contiguous()
    n = 12 * BLK
    ref, *_ = _run(c, qk, n, 256, False, pages=pages)
    out, *_ = _run(c, qk, n, 256, True, pages=pages)
    assert ((out - ref).norm(dim=-1) / ref.norm(dim=-1)).max() < 1e-4


@pytest.mark.parametrize("block_mean", [True, False])
def test_pass_a_and_pass_b_match_one_pass(block_mean):
    """pass A (keys) gives the one-pass form's logits / max / normalizer; pass B over every token with those logits
    gives its output; pass B with some logits at -inf == the one pass over the other tokens (fp64 softmax)."""
    c, qk = _cache(4096, block_mean=block_mean)
    n_live = 4096 - 128 - 16 * 3
    n_dev = torch.tensor([n_live], dtype=torch.int32, device="cuda")
    tpb = fg.tpb_for(4096, c.Hkv)
    ref, mr, lr, lgr = _run(c, qk, 4096, tpb, True, n_dev=n_dev)
    nb = -(-4096 // tpb)
    pa, pb = c._partials(nb), c._partials(nb)
    lg = torch.full_like(c.logits, float("nan"))
    coarse_pass(c, qk, 4096, tpb, pa, logits=lg, n_dev=n_dev, mode=COARSE_K)
    m = pa[0].view(nb, -1).amax(0)
    l = (pa[1].view(nb, -1) * torch.exp(pa[0].view(nb, -1) - m).nan_to_num(0.0)).sum(0)
    assert torch.equal(lg[..., :n_live], lgr[..., :n_live])                   # same tiles, same arithmetic
    assert torch.allclose(m, mr, atol=0, rtol=0) and ((l - lr).abs() / lr).max() < 1e-6
    coarse_pass(c, qk, 4096, tpb, pb, logits=lg, n_dev=n_dev, mode=COARSE_V)
    out = fg.ext().combine_partials(*pb, nb, True)[0]
    assert ((out - ref).norm(dim=-1) / ref.norm(dim=-1)).max() < 1e-5
    # mask 10% of the tokens: pass B == fp64 softmax over the others with the coarse values
    drop = torch.rand(c.Hkv, n_live, device="cuda") < 0.1
    lg2 = lg.clone()
    lg2[..., :n_live] = lg2[..., :n_live].masked_fill(drop[:, None], -math.inf)
    coarse_pass(c, qk, 4096, tpb, pb, logits=lg2, n_dev=n_dev, mode=COARSE_V)
    out = fg.ext().combine_partials(*pb, nb, True)[0].view(c.Hkv, G, D)
    keep = ~drop
    Vc = _rows(c, "v", torch.arange(n_live, device="cuda").expand(c.Hkv, -1), False).double()
    s = lg[..., :n_live].double().masked_fill(~keep[:, None], -math.inf)
    o64 = torch.softmax(s, -1) @ Vc
    assert ((out.double() - o64).norm(dim=-1) / o64.norm(dim=-1)).max() < 1e-4


def _rows(c, name, t, fine):
    """rotated-domain dequantized rows (Hkv, len, D) fp32 (FoveaKV's levels, gain, block mean)."""
    from hgrt.dyn import DynGraph
    return DynGraph._ref_rows(c, name, t.contiguous(), fine)


def _fine64(c, qk, hot, mref):
    """fp64 fine partials (l, acc) of the hot list relative to mref."""
    hv = hot.long()
    kf = _rows(c, "k", hv.clamp_min(0), True).double()
    vf = _rows(c, "v", hv.clamp_min(0), True).double()
    s = (qk.double() @ kf.transpose(1, 2)).masked_fill((hv < 0)[:, None, :], -math.inf)
    p = torch.exp(s - mref.double()[..., None])
    return p.sum(-1).view(-1), (p @ vf).view(-1, D)


def _setup_fine(seed=0):
    c, qk = _cache(4096, seed=seed)
    nb = -(-4096 // 512)
    part = c._partials(nb)
    qoff = torch.zeros(c.Hkv, c.cap // BLK, G, device="cuda")
    coarse_pass(c, qk, 4096, 512, part, logits=c.logits, qoff=qoff, mode=COARSE_K)
    m1 = part[0].amax(0).contiguous()                                         # (Hkv, G)
    hot = torch.stack([torch.randperm(4096, device="cuda")[:410] for _ in range(c.Hkv)]).int()
    hot[:, -7:] = -1
    return c, qk, qoff, m1, hot.contiguous()


def _check_fine(c, hot, pl, pacc, l64, a64, nbd):
    l, a = pl.view(nbd, -1).sum(0).double(), pacc.view(nbd, -1, D).sum(0).double()
    assert ((l - l64).abs() / l64).max() < 1e-5
    assert ((a - a64).norm(dim=-1) / a64.norm(dim=-1)).max() < 1e-4
    hv = hot.long()
    mark = c.logits.gather(2, hv.clamp_min(0)[:, None, :].expand(-1, G, -1))
    assert bool((mark[(hv >= 0)[:, None, :].expand(-1, G, -1)] == -math.inf).all())      # selected: -inf
    assert int((c.logits[..., :4096] == -math.inf).sum()) == int((hv >= 0).sum()) * G     # nothing else


def test_fine_pass_matches_fp64():
    from hgrt.dyn import fine_pass
    c, qk, qoff, m1, hot = _setup_fine()
    l64, a64 = _fine64(c, qk, hot, m1)
    nbd = -(-410 // 64)
    pt = c._partials(nbd)
    fine_pass(c, qk, hot, 64, m1, qoff, c.logits, pt)
    _check_fine(c, hot, pt[1], pt[2], l64, a64, nbd)


@pytest.mark.parametrize("tpb", [64, 128, 256])
def test_fine_pass_on_tensor_cores_matches_fp64(tpb):
    from hgrt.dyn import fine_pass_tc
    c, qk, qoff, m1, hot = _setup_fine()
    l64, a64 = _fine64(c, qk, hot, m1)
    nbd = -(-410 // tpb)
    pt = c._partials(nbd)
    wsum = torch.zeros_like(qoff)
    fine_pass_tc(c, qk, hot, tpb, m1, qoff, c.logits, wsum, 4096 // BLK, pt)
    assert wsum.abs().max() == 0
    _check_fine(c, hot, pt[1], pt[2], l64, a64, nbd)
