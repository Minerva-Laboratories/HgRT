"""The stack cache: the PyTorch reference on CPU against attention over FoveaKV's own dequantized pages, and the fused
kernel path against the reference (marked gpu)."""
import pytest
import torch

from hgrt.stack import BLK, D, G, V2, StackCache, fg, make_stack

H = 2


def _kv(T, dev="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    nt = -(-T // 512)
    mu = torch.randn(nt, 1, H, D, generator=g) * 0.8
    K = mu.expand(nt, 512, H, D).reshape(-1, H, D)[:T] + 0.6 * torch.randn(T, H, D, generator=g)
    return K.to(dev), torch.randn(T, H, D, generator=g).to(dev), (1.5 * torch.randn(H * G, D, generator=g)).to(dev)


def _dense_over(c, q, K, V):
    qh = (q.float() * c.scale).view(H, G, D)
    return torch.cat([torch.softmax(qh[h] @ K[:, h].T, -1) @ V[:, h] for h in range(H)])


def test_all_pages_open_equals_attention_over_the_4bit_cache():
    K, V, q = _kv(9 * BLK + 60)
    c = StackCache(H, len(K) + 256, device="cpu", rho=1.0)
    c.use_kernel = False
    c.prefill(K, V)
    Kd, Vd = c.dequant()
    if V2:      # page 0 exact (first block), pages 1..7 at 4 bits, raw tail [8 BLK, n) exact
        kt, vt = c._tail_v2()
        ref = _dense_over(c, q, torch.cat([Kd[BLK:c.raw0], kt.float()]), torch.cat([Vd[BLK:c.raw0], vt.float()]))
        assert c.raw0 == 8 * BLK and c.n_open() == 7 and torch.allclose(c.attend(q), ref, atol=1e-5)
        return
    kt, vt = c.tail()
    ref = _dense_over(c, q, torch.cat([Kd, kt.float()]), torch.cat([Vd, vt.float()]))
    assert c.n_comp == 8 * BLK and torch.allclose(c.attend(q), ref, atol=1e-5)


@pytest.mark.skipif(not V2, reason="codec v2")
def test_v2_page0_exact_never_opened():
    K, V, q = _kv(41 * BLK)
    c = make_stack("stack10", H, len(K) + 256, device="cpu")
    c.use_kernel = False
    c.prefill(K, V)
    c.attend(q)
    sel = c.last_sel
    assert sel.shape == (H, c.n_open()) and not bool((sel == 0).any())
    assert c.n_open() == 4 and 0 < c.read_bits() < 2                    # ceil(0.1 * 40 pages before the tail)


@pytest.mark.skipif(V2, reason="codec v1 (page 0 is a candidate)")
def test_selection_opens_sink_and_top_pages():
    K, V, q = _kv(41 * BLK)
    c = make_stack("stack10", H, len(K) + 256, device="cpu")
    c.use_kernel = False
    c.prefill(K, V)
    c.attend(q)
    sel = c.last_sel
    assert sel.shape == (H, c.n_open()) and bool((sel == 0).any(-1).all())          # page 0 always opens
    assert 0 < c.read_bits() < 2


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("name,T", [("stack10", 64 * BLK + 33), ("stack20-bound", 30 * BLK), ("stack5-mean", 100 * BLK)])
def test_kernel_matches_reference(name, T):
    K, V, q = _kv(T, dev="cuda")
    c = make_stack(name, H, T + 256)
    c.prefill(K, V)
    ref = c.attend_ref(q)
    out = c.attend_kernel(q)
    torch.cuda.synchronize()
    assert float((out - ref).norm() / ref.norm()) < 1e-4
    m = c.n_open()
    for h in range(H):
        assert set(c._sel[h, :m].tolist()) == set(c.last_sel[h].tolist())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or not V2, reason="CUDA, codec v2")
def test_v2_graph_matches_eager():
    """codec v2: the graph step (pre_step + graph_attend, eager block encodes) == append + attend_kernel, over a
    generation with several page retirements; same opened pages, outputs within 1e-4 relative."""
    from hgrt import cuda_sched
    cuda_sched.apply()
    K, V, q0 = _kv(40 * BLK + 3 * BLK + 50, dev="cuda")
    P = 40 * BLK + 7
    steps = K.shape[0] - P
    qs = q0[None] + 0.3 * torch.randn(steps, *q0.shape, device="cuda")
    a = make_stack("stack10", H, K.shape[0] + 256)
    b = make_stack("stack10", H, K.shape[0] + 256)
    for c in (a, b):
        c.prefill(K[:P].bfloat16(), V[:P].bfloat16())
    b.graph_setup()
    pos = torch.zeros(1, dtype=torch.long, device="cuda")
    worst = 0.0
    for i in range(steps):
        a.append(K[P + i][None].bfloat16(), V[P + i][None].bfloat16())
        oa = a.attend_kernel(qs[i])
        b.pre_step()
        pos.fill_(P + i)
        ob = b.graph_attend(qs[i], K[P + i][None], V[P + i][None], pos).clone()
        m = a.n_open()
        for h in range(H):
            assert set(a._sel[h, :m].tolist()) == set(b._sel[h, :m].tolist()), (i, h)
        worst = max(worst, float((oa - ob).abs().max() / oa.abs().max()))
    assert a.raw0 == b.raw0 and a.n_comp == b.n_comp and int(b.npg_dev) == b.raw0 // BLK
    for name in ("khi", "klo", "vhi", "vlo", "kg8", "vg8", "kmu", "vmu", "kmx", "kmn"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    assert worst < 1e-4, worst
