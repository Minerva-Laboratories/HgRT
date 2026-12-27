"""FoveaKV dyn decode (hgrt.dyn.DynGraph) in the reference formulation against fp64, including the cancellation case
that broke the superseded subtract-and-add form (FoveaKV paper bench, Qwen3-4B 128K: relative errors up to 34).
1. Normal inputs: the graph step (tensor-core kernels and the torch reference path) == the fp64 softmax over the
   step's own selection (fine levels for the hot tokens, coarse for the rest, exact bf16 window).
2. Cancellation: a large-norm key whose 2-bit coarse logit overestimates its 4-bit logit by GAP nats and holds nearly
   all of the coarse mass (q solved per head: fine logit 0, coarse logit GAP). The token is selected; the step must
   match fp64; FoveaKV's eager attend() (the subtract-and-add form the old HgRT kernels implemented) is run on the
   same cache to show the case reproduces the old failure."""
import math

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
              pytest.mark.skipif(__import__("hgrt.deps", fromlist=["x"]).foveakv_gpu().CODEC != "v1",
                                 reason="codec v1 (HGRT_FOVEAKV_CODEC=v1)")]


def _step(gc, q, k, v, pos, graph):
    """one decode step; graph: an eager warm-up (the step is idempotent: pass A rewrites every live logit), capture,
    replay."""
    gc.pre_step()
    o = gc.graph_attend(q, k, v, pos).clone()
    if not graph:
        return o
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gc.graph_attend(q, k, v, pos)
    g.replay()
    torch.cuda.synchronize()
    return gc.out_g.clone()


def _ref64(gc, q):
    """fp64 softmax with the step's own hot set (fine) / coarse levels / the exact window (incl. the new token)."""
    fg = __import__("hgrt.dyn", fromlist=["fg"]).fg
    mask = torch.zeros(gc.Hkv, gc.n_comp, dtype=torch.bool, device="cuda")
    for h in range(gc.Hkv):
        t = gc.last_hot[h].long()
        mask[h, t[t >= 0]] = True
    return fg.GainShape.reference(gc, q, mask), mask


def _make(Hkv, P, K, V, kernels, Tmax=None):
    from hgrt import dyn
    gc = dyn.DynGraph(Hkv, Tmax or P + 1024, k_frac=0.1)
    gc.kernels = kernels
    gc.prefill(K[:P], V[:P])
    gc.graph_setup()
    return gc


@pytest.mark.parametrize("kernels,graph", [("tc", False), ("tc", True), ("ref", False)])
def test_step_matches_fp64(kernels, graph):
    from hgrt.dyn import D, G
    torch.manual_seed(0)
    Hkv, P = 4, 6000
    K = (torch.randn(P + 1, Hkv, D, device="cuda") * 0.8).bfloat16()
    V = torch.randn(P + 1, Hkv, D, device="cuda").bfloat16()
    K[2000:2040] += 2.0
    worst = 0.0
    for i in range(3):
        gc = _make(Hkv, P, K, V, kernels)
        q = torch.randn(Hkv * G, D, device="cuda") * (1.0 + i)
        pos = torch.full((1,), P, dtype=torch.long, device="cuda")
        o = _step(gc, q, K[P][None].float(), V[P][None].float(), pos, graph)
        r, _ = _ref64(gc, q)
        worst = max(worst, float(((o.double() - r).norm(dim=-1) / r.norm(dim=-1)).max()))
    assert worst < 1e-4, worst


@pytest.mark.parametrize("kernels,graph", [("tc", False), ("tc", True), ("ref", False)])
@pytest.mark.parametrize("gap", [13.0, 25.0])
def test_cancellation_case(kernels, graph, gap):
    from hgrt.dyn import D, G, fg
    torch.manual_seed(0)
    Hkv, P, S = 4, 4000, 465
    K = torch.randn(P + 1, Hkv, D, device="cuda") * 0.3
    K[S] = torch.randn(Hkv, D, device="cuda") * 40.0
    V = torch.randn(P + 1, Hkv, D, device="cuda")
    K, V = K.bfloat16(), V.bfloat16()
    gc = _make(Hkv, P, K, V, kernels)
    n = gc.n_comp
    Kc, _ = gc.dequant(torch.zeros(Hkv, n, dtype=torch.bool, device="cuda"))
    Kf, _ = gc.dequant(torch.ones(Hkv, n, dtype=torch.bool, device="cuda"))
    kf, d = Kf[S].double(), (Kc[S] - Kf[S]).double()
    A = torch.stack([torch.stack([(kf * kf).sum(-1), (d * kf).sum(-1)], -1),
                     torch.stack([(kf * (kf + d)).sum(-1), (d * (kf + d)).sum(-1)], -1)], 1) * gc.scale
    xy = torch.linalg.solve(A, torch.tensor([0.0, gap], dtype=torch.float64, device="cuda").expand(Hkv, 2))
    q = (xy[:, :1] * kf + xy[:, 1:] * d).float().repeat_interleave(G, 0)
    pos = torch.full((1,), P, dtype=torch.long, device="cuda")
    o = _step(gc, q, K[P][None].float(), V[P][None].float(), pos, graph)
    r, mask = _ref64(gc, q)
    assert bool(mask[:, S].all())                                              # the token is selected
    err = float((o.double() - r).norm() / r.norm())
    # the superseded form on the same cache: FoveaKV's eager attend (coarse values of all + subtract-and-add)
    old = fg.FoveaKV(Hkv, P + 1024, k_frac=0.1)
    old.prefill(K[:P], V[:P])
    old.append(K[P:P + 1], V[P:P + 1])
    o_old = old.attend(q)
    r_old = old.reference(q)
    err_old = float((o_old.double() - r_old).norm() / r_old.norm())
    print(f"gap {gap:.0f} nats ({kernels}{', graph' if graph else ''}): reference formulation rel err {err:.2e}, "
          f"old subtract-and-add {err_old:.2e}")
    assert err < 1e-4, err
    if gap >= 25:
        assert err_old > 1e-2, err_old                                         # the case reproduces the old failure
